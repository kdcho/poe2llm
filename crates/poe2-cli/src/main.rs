use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use poe2_cuda::GpuContext;
use poe2_engine::TransformerConfig;
use poe2_engine::bpe_train::{TrainedBpe, train_byte_bpe};
use poe2_engine::dataset::{
    ShardEpochSampler, TokenShard, build_mixed_pretraining_shards, load_corpus_documents,
    stream_parquet_texts, tokenize_documents_to_shards,
};
use poe2_engine::gguf::{GgmlType, GgufFile};
use poe2_engine::gguf_write::export_trained_gguf;
use poe2_engine::model::{GgufModel, verify_forward_kernels_on_gpu};
use poe2_engine::sampler::SamplerConfig;
use poe2_engine::sft::{SftDataset, SftExample, SftTurn, encode_sft_example};
use poe2_engine::train::{
    AdamWConfig, LrSchedule, OptimizerKind, TrainableTransformer, run_train_check, scheduled_lr,
};
use poe2_eval::{EvalCategory, benchmark_suite, evaluate_answer, full_benchmark_suite};
use poe2_ingest::{
    download_fineweb_edu_shards, ingest_ggpk, ingest_passive_tree, ingest_poe2db, ingest_wiki_deep,
};
use poe2_kb::KnowledgeBase;
use poe2_kb::hybrid::TantivyBm25;
use poe2_runtime::agent::{
    AgentOptions, retrieve_context, run_poe2_agent, run_poe2_agent_with_history,
};
use poe2_runtime::grpo::{
    build_expert_turns, build_rlvr_task_pool, compute_group_advantages, score_rlvr_rollout,
};
use poe2_runtime::sft_gen::build_poe2_sft_jsonl;

#[derive(Parser)]
#[command(
    name = "poe2-cli",
    version,
    about = "Native Rust + CUDA Path of Exile 2 LLM and knowledge engine"
)]
struct Cli {
    /// Path to the local SQLite knowledge base
    #[arg(long, default_value = "data/poe2_kb.sqlite")]
    db: PathBuf,

    /// Path to the persistent Tantivy BM25 index directory
    #[arg(long, default_value = "data/tantivy_index")]
    tantivy_dir: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify CUDA 13 + custom .cu NVRTC kernels + cuBLAS GEMM on your GPU
    GpuCheck {
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Numerically verify all forward Transformer, GGUF quantized & Qwen3.5 DeltaNet CUDA kernels vs CPU FP64
    EngineCheck {
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Numerically verify all backward CUDA kernels, end-to-end Transformer gradients, BF16 Tensor Core GEMM, and 50-step overfit
    TrainCheck {
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Train a self-contained native Rust GPT-2 byte-level BPE tokenizer from corpus files
    Tokenizer {
        #[command(subcommand)]
        action: TokenizerAction,
    },
    /// Export PoE2 KB prose and build packed binary token shards for from-scratch pretraining
    Corpus {
        #[command(subcommand)]
        action: CorpusAction,
    },
    /// Train a Llama-style Transformer from scratch (or resume/continual-pretrain) in pure Rust + CUDA (FP32 or BF16 mixed precision)
    Train {
        /// Model preset: tiny-15m, small-125m, medium-350m
        #[arg(long, default_value = "tiny-15m")]
        preset: String,
        /// Path to trained native BPE tokenizer JSON (e.g. data/corpus/poe2_bpe_32k.json)
        #[arg(long, default_value = "data/corpus/poe2_bpe_32k.json")]
        tokenizer: PathBuf,
        /// Packed training token shard (POE2TOK1)
        #[arg(long, default_value = "data/corpus/train.bin")]
        train_shard: PathBuf,
        /// Packed validation token shard (POE2TOK1)
        #[arg(long, default_value = "data/corpus/val.bin")]
        val_shard: PathBuf,
        /// Optional pure-PoE2 validation token shard to track domain perplexity separately
        #[arg(long)]
        poe2_val_shard: Option<PathBuf>,
        /// Optional periodic checkpoint save interval (0 = only at end)
        #[arg(long, default_value_t = 0)]
        save_every: u64,
        /// Optional resumable checkpoint (.bin) to continue training or run continual pretraining
        #[arg(long)]
        resume: Option<PathBuf>,
        /// When resuming, reset optimizer state (useful for continual pretraining or SFT stage)
        #[arg(long)]
        reset_opt: bool,
        /// Output path for resumable FP32 training checkpoint
        #[arg(long, default_value = "checkpoints/poe2-train-ckpt.bin")]
        save_ckpt: PathBuf,
        /// Output path for exported native GGUF v3 model (runs directly in poe2-cli generate/chat/eval)
        #[arg(long, default_value = "checkpoints/poe2-tiny-15m.gguf")]
        export_gguf: PathBuf,
        /// GGUF weight export dtype: bf16 or f32
        #[arg(long, default_value = "bf16")]
        export_dtype: String,
        /// Enable Blackwell Tensor Core BF16 mixed precision (FP32 master weights + AdamW)
        #[arg(long, default_value_t = true)]
        bf16: bool,
        /// Enable native Blackwell/Hopper/Ada FP8 (E4M3) cuBLASLt GEMMs on hidden Transformer linear layers
        #[arg(long)]
        fp8: bool,
        /// L2-resident Cut Cross-Entropy (CCE) token chunk size (`2048` default; `0` = full `[N, V]`)
        #[arg(long, default_value_t = 2048)]
        cce_chunk_rows: usize,
        /// Disable BF16 mixed precision and train in pure FP32
        #[arg(long)]
        fp32: bool,
        /// Enable learnable per-head QK-Norm (RMSNorm on Q and K before RoPE; for fresh models)
        #[arg(long)]
        qk_norm: bool,
        /// Enable Value Residuals (`v_l = (1-λ)*v_l + λ*v_0`, ResFormer; for fresh models)
        #[arg(long)]
        value_residual: bool,
        /// Optional RoPE freq_base override (e.g. `100000` or `500000` for 4096-8192 context extension)
        #[arg(long)]
        rope_theta: Option<f32>,
        #[arg(long, default_value_t = 300)]
        steps: u64,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
        #[arg(long, default_value_t = 1)]
        grad_accum: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 1e-4)]
        min_lr: f32,
        #[arg(long, default_value_t = 30)]
        warmup_steps: u64,
        #[arg(long, default_value_t = 0.1)]
        weight_decay: f32,
        /// Optimizer for hidden 2D matrices: `muon` (Polar Express) or `adamw`
        #[arg(long, default_value = "muon")]
        optimizer: String,
        /// Multiplier on top of Muon's Kimi-K2 RMS-matched LR (`0.2 * sqrt(max(M, N))`)
        #[arg(long, default_value_t = 1.0)]
        muon_lr_mult: f32,
        /// Disable Cautious Weight Decay (revert to standard unconditional weight decay)
        #[arg(long)]
        no_cautious_wd: bool,
        /// Learning rate schedule: `wsd` (Warmup-Stable-Decay) or `cosine`
        #[arg(long, default_value = "wsd")]
        lr_schedule: String,
        /// Fraction of post-warmup steps spent in WSD cooldown decay (0.0 = flat Stable phase)
        #[arg(long, default_value_t = 0.15)]
        wsd_decay_frac: f32,
        #[arg(long, default_value_t = 1.0)]
        max_grad_norm: f32,
        #[arg(long, default_value_t = 25)]
        log_every: u64,
        #[arg(long, default_value_t = 100)]
        eval_every: u64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Build ground-truth PoE2 Instruction & Tool-Calling SFT datasets and fine-tune with assistant-only (-100) loss masking
    Sft {
        #[command(subcommand)]
        action: SftAction,
    },
    /// Run DeepSeek-R1 style GRPO + RLVR reinforcement learning using deterministic Rust PoE2 verifiers
    Rl {
        #[command(subcommand)]
        action: RlAction,
    },
    /// Inspect metadata and tensor quantization histogram of a local .gguf file
    GgufInfo {
        model: PathBuf,
        #[arg(long, default_value_t = 0)]
        tensors: usize,
    },
    /// Ingest PoE2 game data from standalone Content.ggpk, Passive Tree JSON, and poe2wiki.net
    Ingest {
        #[command(subcommand)]
        source: IngestSource,
    },
    /// Build clean chunks, rebuild Tantivy BM25 index, and compute GPU dense embeddings (Qwen3-Embedding)
    Index {
        /// Optional local embedding GGUF model (e.g. checkpoints/Qwen3-Embedding-0.6B-Q8_0.gguf)
        #[arg(long)]
        embed_model: Option<PathBuf>,
        /// Maximum unembedded chunks to embed in this run
        #[arg(long, default_value_t = 1500)]
        max_embed: usize,
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Hybrid Search (Tantivy BM25 + GPU dense vectors via RRF) across the PoE2 knowledge base
    Search {
        query: String,
        #[arg(long)]
        embed_model: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Query or route shortest paths on the official PoE2 1.0 Passive Skill Tree graph
    Passive {
        #[command(subcommand)]
        action: PassiveAction,
    },
    /// Interactive multi-turn PoE2 Chat REPL keeping LLM + GPU embedder + Tantivy resident in VRAM
    Chat {
        /// Path to a local .gguf LLM (e.g. checkpoints/Qwen3.5-9B-Q4_K_M.gguf)
        #[arg(long, default_value = "checkpoints/Qwen3.5-9B-Q4_K_M.gguf")]
        model: PathBuf,
        /// Optional local embedding GGUF model for Hybrid RRF retrieval
        #[arg(long, default_value = "checkpoints/Qwen3-Embedding-0.6B-Q8_0.gguf")]
        embed_model: Option<PathBuf>,
        /// Enable multi-hop tool calling (passive_path, poe2_calc, lookup_game_row, search_passives)
        #[arg(long, default_value_t = true)]
        tools: bool,
        /// Start with Qwen3 / Qwen3.5 thinking disabled for fast direct answers
        #[arg(long, default_value_t = true)]
        no_think: bool,
        #[arg(long, default_value_t = 5)]
        rag_hits: usize,
        #[arg(long, default_value_t = 384)]
        max_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        #[arg(long, default_value_t = 0.2)]
        temp: f32,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Ask a PoE2 question using Hybrid-RAG + optional Agentic Tool Calling on our native Rust+CUDA engine
    Ask {
        /// Path to a local .gguf LLM (e.g. checkpoints/Qwen3.5-9B-Q4_K_M.gguf)
        #[arg(long)]
        model: PathBuf,
        /// Optional local embedding GGUF model for Hybrid RRF retrieval
        #[arg(long)]
        embed_model: Option<PathBuf>,
        /// Question to answer
        #[arg(long)]
        prompt: String,
        /// Enable multi-hop tool calling (DB lookup, passive tree pathing, PoE2 calculators)
        #[arg(long)]
        tools: bool,
        /// Disable Qwen3 / Qwen3.5 thinking tags for fast direct answers
        #[arg(long)]
        no_think: bool,
        #[arg(long, default_value_t = 5)]
        rag_hits: usize,
        #[arg(long, default_value_t = 320)]
        max_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        #[arg(long, default_value_t = 0.1)]
        temp: f32,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Run the automated poe2-eval benchmark suite (including PoE1-vs-PoE2 regression traps & multi-turn tests)
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        embed_model: Option<PathBuf>,
        /// Benchmark suite: `core` (13 fast smoke cases) or `full` (~165 cases incl. holdout DB, math, paths & multi-turn)
        #[arg(long, default_value = "core")]
        suite: String,
        /// Optional case-insensitive category filter (e.g. `multiturn`, `toolcalling`, `crafting`, `trap`)
        #[arg(long)]
        category: Option<String>,
        /// Suppress per-case [PASS] lines (show failures + full category summary table)
        #[arg(long)]
        quiet_pass: bool,
        #[arg(long)]
        tools: bool,
        #[arg(long)]
        no_think: bool,
        #[arg(long, default_value_t = 5)]
        rag_hits: usize,
        /// Optional limit on number of eval cases to run
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 180)]
        max_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Low-level direct GGUF generation test
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(
            long,
            default_value = "You are a concise, accurate Path of Exile 2 expert assistant. Never confuse Path of Exile 1 rules with Path of Exile 2."
        )]
        system: String,
        #[arg(long)]
        rag: bool,
        #[arg(long, default_value_t = 5)]
        rag_hits: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        no_think: bool,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq: usize,
        #[arg(long, default_value_t = 0.2)]
        temp: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 1.1)]
        repeat_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Show current local knowledge base statistics
    Stats,
    /// Quick SQLite FTS5 keyword query across ingested tables and wiki pages
    Query {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Print raw decoded JSON for a specific .datc64 row by table and name/key
    Inspect {
        table: String,
        name_or_key: String,
    },
}

#[derive(Subcommand)]
enum TokenizerAction {
    /// Train a GPT-2 byte-level BPE tokenizer from `.jsonl` / `.txt` and optional FineWeb Parquet files
    Train {
        /// One or more `.jsonl` or `.txt` input corpus files
        #[arg(long, required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        /// Optional FineWeb-Edu `.parquet` files to mix general English into the vocabulary
        #[arg(long, num_args = 0..)]
        parquet: Vec<PathBuf>,
        /// Max documents to sample across Parquet files for BPE training
        #[arg(long, default_value_t = 25_000)]
        parquet_max_docs: usize,
        /// Target vocabulary size (default 32,768 — Tensor-Core aligned)
        #[arg(long, default_value_t = 32_768)]
        vocab_size: usize,
        /// Minimum pair frequency for BPE merges
        #[arg(long, default_value_t = 2)]
        min_freq: u64,
        /// Output tokenizer JSON file
        #[arg(long, default_value = "data/corpus/poe2_bpe_32k.json")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum CorpusAction {
    /// Export clean PoE2 prose from data/poe2_kb.sqlite into a JSONL training corpus
    Export {
        #[arg(long, default_value = "data/corpus/poe2_kb.jsonl")]
        out: PathBuf,
    },
    /// Tokenize `.jsonl` / `.txt` corpus files into packed train/val `POE2TOK1` binary shards
    Tokenize {
        /// One or more `.jsonl` or `.txt` input corpus files
        #[arg(long, required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        /// Trained native Rust BPE tokenizer JSON
        #[arg(long, default_value = "data/corpus/poe2_bpe_32k.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "data/corpus/train.bin")]
        train_out: PathBuf,
        #[arg(long, default_value = "data/corpus/val.bin")]
        val_out: PathBuf,
        #[arg(long, default_value_t = 0.05)]
        val_ratio: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Build mixed FineWeb-Edu + upsampled PoE2 memory-mapped `POE2TOK1` pretraining shards (~80/20 mix)
    BuildMixed {
        #[arg(long, default_value = "data/corpus/poe2_kb.jsonl")]
        poe2_jsonl: PathBuf,
        /// One or more downloaded FineWeb-Edu `.parquet` shards
        #[arg(long, required = true, num_args = 1..)]
        fineweb_parquets: Vec<PathBuf>,
        #[arg(long, default_value = "data/corpus/poe2_bpe_32k.json")]
        tokenizer: PathBuf,
        /// Target total training tokens (default 1.5B tokens ~ 6 GB on disk)
        #[arg(long, default_value_t = 1_500_000_000)]
        target_tokens: u64,
        /// Fraction of training tokens from PoE2 KB (default 0.20 = 20% PoE2 / 80% FineWeb-Edu)
        #[arg(long, default_value_t = 0.20)]
        poe2_ratio: f64,
        #[arg(long, default_value_t = 2_000_000)]
        val_general_tokens: u64,
        #[arg(long, default_value = "data/corpus/mixed_train.bin")]
        train_out: PathBuf,
        #[arg(long, default_value = "data/corpus/mixed_val.bin")]
        mixed_val_out: PathBuf,
        #[arg(long, default_value = "data/corpus/poe2_val.bin")]
        poe2_val_out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

#[derive(Subcommand)]
enum SftAction {
    /// Generate 100% ground-truth PoE2 Instruction, RAG, Crafting & Tool-Calling SFT JSONL from data/poe2_kb.sqlite
    Build {
        #[arg(long, default_value = "data/corpus/poe2_sft.jsonl")]
        out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Fine-tune a pretrained checkpoint on SFT JSONL with exact assistant-only (-100) loss masking & export GGUF v3
    Train {
        /// Pretrained (or previous SFT) checkpoint `.bin` to fine-tune from
        #[arg(long)]
        resume: PathBuf,
        /// Path to trained native BPE tokenizer JSON
        #[arg(long, default_value = "data/corpus/poe2_mixed_bpe_32k.json")]
        tokenizer: PathBuf,
        /// Path to SFT JSONL generated by `poe2-cli sft build`
        #[arg(long, default_value = "data/corpus/poe2_sft.jsonl")]
        sft_jsonl: PathBuf,
        #[arg(long, default_value = "checkpoints/poe2-small-125m-sft-ckpt.bin")]
        save_ckpt: PathBuf,
        #[arg(long, default_value = "checkpoints/poe2-small-125m-sft.gguf")]
        export_gguf: PathBuf,
        #[arg(long, default_value = "bf16")]
        export_dtype: String,
        #[arg(long, default_value_t = true)]
        bf16: bool,
        /// Enable native Blackwell FP8 (E4M3) cuBLASLt GEMMs on hidden Transformer linear layers
        #[arg(long)]
        fp8: bool,
        /// L2-resident Cut Cross-Entropy (CCE) token chunk size (`2048` default; `0` = full `[N, V]`)
        #[arg(long, default_value_t = 2048)]
        cce_chunk_rows: usize,
        #[arg(long)]
        fp32: bool,
        #[arg(long, default_value_t = 2)]
        epochs: usize,
        /// Optional cap on optimizer steps (0 = run full `epochs`)
        #[arg(long, default_value_t = 0)]
        max_steps: u64,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,
        #[arg(long, default_value_t = 2)]
        grad_accum: usize,
        #[arg(long, default_value_t = 8e-5)]
        lr: f32,
        #[arg(long, default_value_t = 8e-6)]
        min_lr: f32,
        #[arg(long, default_value_t = 40)]
        warmup_steps: u64,
        #[arg(long, default_value_t = 0.05)]
        weight_decay: f32,
        /// Optimizer: `adamw` (default for SFT) or `muon` (Polar Express on hidden 2D matrices)
        #[arg(long, default_value = "adamw")]
        optimizer: String,
        #[arg(long, default_value_t = 1.0)]
        muon_lr_mult: f32,
        /// Disable Cautious Weight Decay
        #[arg(long)]
        no_cautious_wd: bool,
        /// Learning rate schedule: `cosine` (default for SFT) or `wsd`
        #[arg(long, default_value = "cosine")]
        lr_schedule: String,
        #[arg(long, default_value_t = 0.20)]
        wsd_decay_frac: f32,
        #[arg(long, default_value_t = 1.0)]
        max_grad_norm: f32,
        #[arg(long, default_value_t = 25)]
        log_every: u64,
        #[arg(long, default_value_t = 100)]
        eval_every: u64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
}

#[derive(Subcommand)]
enum RlAction {
    /// Optimize a fine-tuned checkpoint with GRPO + Schulman KL using live PoE2 tools & Rust verifiers
    Train {
        /// Starting SFT checkpoint `.bin` (also used as frozen KL reference policy)
        #[arg(long, default_value = "checkpoints/poe2-small-125m-sft-ckpt.bin")]
        resume: PathBuf,
        /// Matching BF16/F32 GGUF template synced GPU-to-GPU for fast KV-cached rollouts
        #[arg(long, default_value = "checkpoints/poe2-small-125m-sft.gguf")]
        rollout_gguf: PathBuf,
        /// Optional GPU embedding GGUF for real Hybrid-RAG excerpts during rollouts
        #[arg(long, default_value = "checkpoints/Qwen3-Embedding-0.6B-Q8_0.gguf")]
        embed_model: Option<PathBuf>,
        /// Trained native Rust BPE tokenizer JSON
        #[arg(long, default_value = "data/corpus/poe2_mixed_bpe_32k.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "checkpoints/poe2-small-125m-grpo-ckpt.bin")]
        save_ckpt: PathBuf,
        #[arg(long, default_value = "checkpoints/poe2-small-125m-grpo.gguf")]
        export_gguf: PathBuf,
        #[arg(long, default_value = "bf16")]
        export_dtype: String,
        #[arg(long, default_value_t = true)]
        bf16: bool,
        /// Enable native Blackwell FP8 (E4M3) cuBLASLt GEMMs on hidden Transformer linear layers
        #[arg(long)]
        fp8: bool,
        /// L2-resident Cut Cross-Entropy (CCE) token chunk size (`2048` default; `0` = full `[N, V]`)
        #[arg(long, default_value_t = 2048)]
        cce_chunk_rows: usize,
        #[arg(long)]
        fp32: bool,
        #[arg(long, default_value_t = 70)]
        steps: u64,
        #[arg(long, default_value_t = 6)]
        group_size: usize,
        #[arg(long, default_value_t = 2)]
        prompts_per_step: usize,
        #[arg(long, default_value_t = 1024)]
        seq_len: usize,
        #[arg(long, default_value_t = 160)]
        max_tokens: usize,
        #[arg(long, default_value_t = 5)]
        rag_hits: usize,
        #[arg(long, default_value_t = 0.65)]
        temp: f32,
        #[arg(long, default_value_t = 4e-6)]
        lr: f32,
        #[arg(long, default_value_t = 8e-7)]
        min_lr: f32,
        #[arg(long, default_value_t = 8)]
        warmup_steps: u64,
        #[arg(long, default_value_t = 0.25)]
        kl_beta: f32,
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        #[arg(long, default_value = "adamw")]
        optimizer: String,
        #[arg(long, default_value_t = 1.0)]
        muon_lr_mult: f32,
        #[arg(long)]
        no_cautious_wd: bool,
        #[arg(long, default_value_t = 0.5)]
        max_grad_norm: f32,
        /// Disable expert-guided fallback when 0 of G rollouts solve a hard task
        #[arg(long)]
        no_expert_hint: bool,
        /// Only trigger expert-guided fallback when best sampled reward in group is below this
        #[arg(long, default_value_t = 0.35)]
        expert_threshold: f32,
        #[arg(long, default_value_t = 5)]
        log_every: u64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
}

#[derive(Subcommand)]
enum PassiveAction {
    /// Search passive nodes by name, keystone/notable, ascendancy, or stat text
    Search {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Compute the exact shortest path (BFS) between two nodes on the PoE2 Passive Tree
    Path {
        from: String,
        to: String,
    },
}

#[derive(Subcommand)]
enum IngestSource {
    /// Extract and decode .datc64 tables directly from standalone Content.ggpk (read-only)
    Ggpk {
        #[arg(
            long,
            default_value = r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2"
        )]
        poe2_dir: PathBuf,
        #[arg(long, default_value = "data/schema.min.json")]
        schema: PathBuf,
        #[arg(long, default_value = "local-ggpk")]
        patch: String,
        #[arg(long, value_delimiter = ',')]
        tables: Option<Vec<String>>,
        #[arg(long)]
        max_rows: Option<usize>,
    },
    /// Import the official PoE2 1.0 Passive Skill Tree graph (nodes, stats, edges)
    Tree {
        #[arg(long, default_value = "data/tree_1_0.json")]
        tree_json: PathBuf,
        #[arg(long, default_value = "poe2-tree-1.0")]
        patch: String,
    },
    /// Deep crawl of poe2wiki.net English articles (all ~6,500 pages) + paginated Cargo Uniques & Gems
    Wiki {
        #[arg(long, default_value = "poe2wiki-live")]
        patch: String,
        #[arg(long, default_value_t = 7000)]
        max_articles: usize,
        #[arg(long, default_value_t = 1500)]
        cargo_uniques: usize,
        #[arg(long, default_value_t = 2000)]
        cargo_gems: usize,
    },
    /// Polite ingestion of poe2db.tw modifier pools + structured item/gem/crafting/endgame catalogs
    Poe2db {
        #[arg(long, default_value = "poe2db-live")]
        patch: String,
        #[arg(long, default_value_t = 120)]
        max_pages: usize,
        #[arg(long, default_value_t = 180)]
        delay_ms: u64,
        /// Skip structured item/gem/omen/anoint catalogs and fetch only /us/Modifiers pages
        #[arg(long)]
        no_catalogs: bool,
    },
    /// Download FineWeb-Edu `sample/10BT` Parquet shards directly from Hugging Face in pure Rust
    Fineweb {
        /// Comma-separated shard indices (each ~2.15 GB / ~900M tokens), e.g. `0,1`
        #[arg(long, value_delimiter = ',', default_values_t = vec![0usize, 1usize])]
        shards: Vec<usize>,
        #[arg(long, default_value = "data/corpus/fineweb")]
        out_dir: PathBuf,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::GpuCheck { device } => {
            println!("Initializing CUDA device {device}...");
            let gpu = GpuContext::new(device)?;
            let r = gpu.run_smoke_test()?;
            let total_gb = r.device.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let free_gb = r.device.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            println!("=== GPU Smoke Test PASSED ===");
            println!(
                "Device [{}]: {} (sm_{}{}, NVRTC arch={:?})",
                r.device.ordinal,
                r.device.name,
                r.device.compute_major,
                r.device.compute_minor,
                r.device.nvrtc_arch
            );
            println!("VRAM: {free_gb:.2} GiB free / {total_gb:.2} GiB total");
            println!(
                "1) NVRTC vec_add_f32  ({} elems): max_err={:.2e}  time={:.3} ms",
                r.vec_add_elems, r.vec_add_max_err, r.vec_add_ms
            );
            println!(
                "2) NVRTC rmsnorm_f32  ([{}x{}]): max_err={:.2e}  time={:.3} ms",
                r.rmsnorm_rows, r.rmsnorm_hidden, r.rmsnorm_max_err, r.rmsnorm_ms
            );
            println!(
                "3) cuBLAS SGEMM check (128x256x64): max_err={:.2e}",
                r.sgemm_verify_max_err
            );
            println!(
                "4) cuBLAS SGEMM bench ({0}x{0}x{0}): avg={1:.3} ms  throughput={2:.2} TFLOPS",
                r.sgemm_bench_dim, r.sgemm_bench_ms, r.sgemm_tflops
            );
        }
        Commands::EngineCheck { device } => {
            let gpu = GpuContext::new(device)?;
            println!(
                "Verifying forward.cu kernels on {} (sm_{}{})...",
                gpu.info.name, gpu.info.compute_major, gpu.info.compute_minor
            );
            let checks = verify_forward_kernels_on_gpu(&gpu)?;
            println!(
                "=== Engine Kernel Verification PASSED ({} kernels) ===",
                checks.len()
            );
            for c in checks {
                println!("  [OK] {:<22} max_abs_err={:.3e}", c.name, c.max_abs_err);
            }
        }
        Commands::TrainCheck { device } => {
            let gpu = Arc::new(GpuContext::new(device)?);
            println!(
                "Running poe2-engine backward & training verification on [{}] {} (sm_{}{})...",
                gpu.info.ordinal,
                gpu.info.name,
                gpu.info.compute_major,
                gpu.info.compute_minor
            );
            let report = run_train_check(gpu)?;
            for c in &report.checks {
                let status = if c.passed { "PASS" } else { "FAIL" };
                println!(
                    "  [{status}] {:<36} max_abs={:.3e} rel={:.3e} (tol={:.1e})",
                    c.name, c.max_abs_err, c.rel_err, c.tolerance
                );
            }
            println!(
                "BF16 Tensor Core GEMM (2048^3) : {:.2} TFLOPS (verify max_err={:.3e})",
                report.bf16_gemm_tflops, report.bf16_gemm_max_err
            );
            if report.fp8_gemm_tflops > 0.0 {
                println!(
                    "FP8 E4M3 Tensor Core  (4096^3) : {:.2} TFLOPS (verify max_err={:.3e})",
                    report.fp8_gemm_tflops, report.fp8_gemm_max_err
                );
            }
            println!(
                "BF16 50-step overfit sanity    : loss {:.4} -> {:.4} ({} steps)",
                report.overfit_initial_loss, report.overfit_final_loss, report.overfit_steps
            );
            if !report.all_passed {
                anyhow::bail!("One or more training/backward checks failed numerical verification");
            }
            println!("All {} training & gradient checks PASSED.", report.checks.len());
        }
        Commands::Tokenizer { action } => match action {
            TokenizerAction::Train {
                inputs,
                parquet,
                parquet_max_docs,
                vocab_size,
                min_freq,
                out,
            } => {
                println!(
                    "Loading corpus documents from {} text/jsonl file(s) + {} parquet file(s)...",
                    inputs.len(),
                    parquet.len()
                );
                let mut docs = load_corpus_documents(&inputs)?;
                let poe2_docs_cnt = docs.len();
                if !parquet.is_empty() && parquet_max_docs > 0 {
                    let per_file = parquet_max_docs.div_ceil(parquet.len());
                    let mut added = 0usize;
                    for pq in &parquet {
                        if added >= parquet_max_docs {
                            break;
                        }
                        let rem = (parquet_max_docs - added).min(per_file);
                        stream_parquet_texts(pq, Some(rem), |txt| {
                            docs.push(txt.to_string());
                            added += 1;
                            Ok(added < parquet_max_docs)
                        })?;
                    }
                    println!(
                        "Loaded {poe2_docs_cnt} PoE2 docs + {added} FineWeb-Edu Parquet docs = {} total docs.",
                        docs.len()
                    );
                } else {
                    println!("Loaded {} documents.", docs.len());
                }
                println!(
                    "Training native Rust byte-level BPE (vocab_size={vocab_size}, min_freq={min_freq})..."
                );
                let (bpe, stats) = train_byte_bpe(docs.iter().map(String::as_str), vocab_size, min_freq)?;
                bpe.save_json(&out)?;
                println!(
                    "Saved tokenizer to {} in {:.2}s: vocab={} (merges={}, reserved_pad={}, unique_pretokens={}, total_pretokens={})",
                    out.display(),
                    stats.elapsed_secs,
                    stats.vocab_size,
                    stats.merges_learned,
                    stats.reserved_padding_tokens,
                    stats.unique_pretokens,
                    stats.total_pretokens
                );
                let tok = bpe.to_tokenizer();
                for sample in [
                    "In Path of Exile 2, Spirit reserves permanent buffs and Chaos Inoculation sets Maximum Life to 1.",
                    "Photosynthesis is the biological process by which plants convert sunlight into chemical energy.",
                ] {
                    let ids = tok.encode(sample, false);
                    let decoded = tok.decode(&ids, true);
                    println!(
                        "Round-trip: {} chars -> {} tok ({:.2} ch/tok) exact={} | \"{}...\"",
                        sample.len(),
                        ids.len(),
                        sample.len() as f64 / ids.len().max(1) as f64,
                        decoded == sample,
                        &sample[..sample.len().min(48)]
                    );
                }
            }
        },
        Commands::Corpus { action } => match action {
            CorpusAction::Export { out } => {
                let kb = KnowledgeBase::open(&cli.db)?;
                let stats = kb.export_training_corpus_jsonl(&out)?;
                println!(
                    "Exported PoE2 corpus to {}: {} docs (wiki={}, passives={}, ggpk_dat={}), {:.2} MB text",
                    out.display(),
                    stats.total_docs,
                    stats.wiki_docs,
                    stats.passive_docs,
                    stats.dat_docs,
                    stats.total_chars as f64 / (1024.0 * 1024.0)
                );
            }
            CorpusAction::Tokenize {
                inputs,
                tokenizer,
                train_out,
                val_out,
                val_ratio,
                seed,
            } => {
                let bpe = TrainedBpe::load_json(&tokenizer)?;
                let tok = bpe.to_tokenizer();
                let docs = load_corpus_documents(&inputs)?;
                let t0 = Instant::now();
                let rep = tokenize_documents_to_shards(
                    docs,
                    &tok,
                    val_ratio,
                    seed,
                    &train_out,
                    &val_out,
                )?;
                println!(
                    "Tokenized {} docs in {:.2}s -> train: {} docs ({} tok, {}) | val: {} docs ({} tok, {})",
                    rep.total_docs,
                    t0.elapsed().as_secs_f64(),
                    rep.train_docs,
                    rep.train_tokens,
                    train_out.display(),
                    rep.val_docs,
                    rep.val_tokens,
                    val_out.display()
                );
            }
            CorpusAction::BuildMixed {
                poe2_jsonl,
                fineweb_parquets,
                tokenizer,
                target_tokens,
                poe2_ratio,
                val_general_tokens,
                train_out,
                mixed_val_out,
                poe2_val_out,
                seed,
            } => {
                let bpe = TrainedBpe::load_json(&tokenizer)?;
                let tok = bpe.to_tokenizer();
                let rep = build_mixed_pretraining_shards(
                    &poe2_jsonl,
                    &fineweb_parquets,
                    &tok,
                    target_tokens,
                    poe2_ratio,
                    val_general_tokens,
                    seed,
                    &train_out,
                    &mixed_val_out,
                    &poe2_val_out,
                )?;
                println!("=== Mixed Pretraining Shards Built in {:.1}s ===", rep.elapsed_secs);
                println!(
                    "Train shard  : {} ({:.2}M tok: FineWeb={:.2}M + PoE2={:.2}M [{:.1}%])",
                    train_out.display(),
                    rep.total_train_tokens as f64 / 1e6,
                    rep.general_train_tokens as f64 / 1e6,
                    rep.poe2_train_tokens as f64 / 1e6,
                    (rep.poe2_train_tokens as f64 / rep.total_train_tokens.max(1) as f64) * 100.0
                );
                println!(
                    "PoE2 unique  : {:.2}M unique PoE2 train tokens (~{:.1}x upsampled in mix)",
                    rep.poe2_unique_train_tokens as f64 / 1e6,
                    rep.poe2_train_tokens as f64 / rep.poe2_unique_train_tokens.max(1) as f64
                );
                println!(
                    "Mixed val    : {} ({:.2}M tok)",
                    mixed_val_out.display(),
                    rep.mixed_val_tokens as f64 / 1e6
                );
                println!(
                    "Pure PoE2 val: {} ({:.2}M tok)",
                    poe2_val_out.display(),
                    rep.poe2_val_tokens as f64 / 1e6
                );
            }
        },
        Commands::Train {
            preset,
            tokenizer,
            train_shard,
            val_shard,
            poe2_val_shard,
            save_every,
            resume,
            reset_opt,
            save_ckpt,
            export_gguf,
            export_dtype,
            bf16,
            fp8,
            cce_chunk_rows,
            fp32,
            qk_norm,
            value_residual,
            rope_theta,
            steps,
            batch_size,
            seq_len,
            grad_accum,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            optimizer,
            muon_lr_mult,
            no_cautious_wd,
            lr_schedule,
            wsd_decay_frac,
            max_grad_norm,
            log_every,
            eval_every,
            seed,
            device,
        } => {
            let _keep_awake = SleepInhibitor::acquire();
            let use_bf16 = bf16 && !fp32;
            let opt_kind = match optimizer.to_ascii_lowercase().as_str() {
                "muon" => OptimizerKind::Muon,
                _ => OptimizerKind::AdamW,
            };
            let lr_sched = match lr_schedule.to_ascii_lowercase().as_str() {
                "wsd" => LrSchedule::Wsd {
                    decay_frac: wsd_decay_frac,
                },
                _ => LrSchedule::Cosine,
            };
            let cautious_wd = !no_cautious_wd;
            let bpe = TrainedBpe::load_json(&tokenizer)?;
            let train_data = TokenShard::load(&train_shard)?;
            let val_data = TokenShard::load(&val_shard)?;
            let poe2_val_data = match poe2_val_shard {
                Some(ref p) => Some(TokenShard::load(p)?),
                None => None,
            };
            if train_data.vocab_size as usize != bpe.vocab.len() {
                anyhow::bail!(
                    "Vocab mismatch: train shard has vocab={}, tokenizer has {}",
                    train_data.vocab_size,
                    bpe.vocab.len()
                );
            }

            let gpu = Arc::new(GpuContext::new(device)?);
            let mut model = if let Some(ref ckpt_path) = resume {
                println!("Resuming training checkpoint from {}...", ckpt_path.display());
                let mut m = TrainableTransformer::load_checkpoint(gpu.clone(), ckpt_path, use_bf16, !reset_opt)?;
                if seq_len > m.cfg.max_position_embeddings {
                    m.cfg.max_position_embeddings = seq_len;
                }
                m
            } else {
                let mut cfg = TransformerConfig::from_preset(&preset, bpe.vocab.len())?;
                cfg.use_qk_norm = qk_norm;
                cfg.use_value_residual = value_residual;
                if seq_len > cfg.max_position_embeddings {
                    cfg.max_position_embeddings = seq_len;
                }
                TrainableTransformer::new(gpu.clone(), cfg, true, use_bf16, seed)?
            };
            model.set_cce_chunk_rows(cce_chunk_rows);
            if let Some(theta) = rope_theta {
                println!(
                    "Overriding RoPE freq_base (rope_theta): {:.1} -> {:.1} (max_pos={})",
                    model.cfg.rope_theta, theta, model.cfg.max_position_embeddings
                );
                model.cfg.rope_theta = theta;
            }
            if fp8 && !fp32 {
                model.enable_fp8(true)?;
            }
            model.ensure_scratch(batch_size, seq_len)?;

            let prec_label = if fp8 && !fp32 {
                "Blackwell FP8 E4M3 + BF16 LM-head + FP32 master"
            } else if use_bf16 {
                "BF16 mixed + FP32 master"
            } else {
                "FP32"
            };
            let arch_tags = match (model.cfg.use_qk_norm, model.cfg.use_value_residual) {
                (true, true) => "+QKNorm+ValRes",
                (true, false) => "+QKNorm",
                (false, true) => "+ValRes",
                (false, false) => "",
            };
            let tokens_per_step = batch_size * seq_len * grad_accum;
            println!(
                "=== poe2-engine Training ({}{} | {:.2}M params | {} | CCE={} ({:.1} MiB) | opt={:?}{} | sched={:?}) ===",
                preset,
                arch_tags,
                model.num_parameters() as f64 / 1e6,
                prec_label,
                if cce_chunk_rows > 0 { format!("chunk={cce_chunk_rows}") } else { "off".into() },
                model.lm_head_scratch_vram_bytes() as f64 / (1024.0 * 1024.0),
                opt_kind,
                if cautious_wd { "+CWD" } else { "" },
                lr_sched
            );
            println!(
                "GPU: {} | train_tok={} | val_tok={} | B={} T={} accum={} ({} tok/step) | steps={}",
                gpu.info.name,
                train_data.len(),
                val_data.len(),
                batch_size,
                seq_len,
                grad_accum,
                tokens_per_step,
                steps
            );

            let val_batches = val_data.eval_batches(batch_size, seq_len, 16);
            let poe2_val_batches = poe2_val_data
                .as_ref()
                .map(|d| d.eval_batches(batch_size, seq_len, 16))
                .unwrap_or_default();
            let start_step = model.step;
            let end_step = start_step + steps;
            let mut epoch_sampler = ShardEpochSampler::new(&train_data, seq_len, seed)?;
            if start_step > 0 {
                epoch_sampler.advance(start_step as usize * batch_size * grad_accum);
            }
            println!(
                "Epoch sampler: {} unique blocks/epoch (starting at epoch {})",
                epoch_sampler.num_blocks(),
                epoch_sampler.epoch()
            );
            let mut opt = AdamWConfig {
                optimizer: opt_kind,
                lr,
                weight_decay,
                cautious_wd,
                max_grad_norm,
                muon_lr_mult,
                ..Default::default()
            };

            let t_run = Instant::now();
            let mut interval_start = Instant::now();
            let mut interval_tokens = 0usize;
            let mut last_loss = 0.0f32;

            for s in start_step..end_step {
                let cur_lr = scheduled_lr(s - start_step, warmup_steps, steps, lr, min_lr, lr_sched);
                opt.lr = cur_lr;

                model.begin_grad_accum(batch_size, seq_len)?;
                let mut total_valid = 0usize;
                for _ in 0..grad_accum {
                    let (inp, tgt) = epoch_sampler.next_batch(&train_data, batch_size)?;
                    total_valid += model.forward_backward_accum_no_sync(
                        &inp,
                        &tgt,
                        batch_size,
                        seq_len,
                        grad_accum,
                    )?;
                }
                let gnorm = model.optimizer_step(&opt)?;
                let step_loss = model.sync_accum_loss(total_valid)?;
                last_loss = step_loss;
                interval_tokens += tokens_per_step;

                let rel_step = s - start_step + 1;
                if rel_step == 1 || rel_step % log_every == 0 || rel_step == steps {
                    gpu.stream.synchronize()?;
                    let dt = interval_start.elapsed().as_secs_f64().max(1e-6);
                    let tps = interval_tokens as f64 / dt;
                    println!(
                        "step {:>5}/{} | loss={:.4} (ppl={:.2}) | gnorm={:.3} | lr={:.2e} | {:.0} tok/s",
                        model.step,
                        end_step,
                        step_loss,
                        (step_loss as f64).min(20.0).exp(),
                        gnorm,
                        cur_lr,
                        tps
                    );
                    interval_start = Instant::now();
                    interval_tokens = 0;
                }

                if eval_every > 0 && (rel_step % eval_every == 0 || rel_step == steps) && !val_batches.is_empty() {
                    let mut vloss = 0.0f64;
                    for (vi, vt) in &val_batches {
                        vloss += model.eval_loss(vi, vt, batch_size, seq_len)? as f64;
                    }
                    vloss /= val_batches.len() as f64;
                    if !poe2_val_batches.is_empty() {
                        let mut ploss = 0.0f64;
                        for (pi, pt) in &poe2_val_batches {
                            ploss += model.eval_loss(pi, pt, batch_size, seq_len)? as f64;
                        }
                        ploss /= poe2_val_batches.len() as f64;
                        println!(
                            "  [val @ step {}] mixed_val={:.4} (ppl={:.2}) | poe2_val={:.4} (ppl={:.2})",
                            model.step,
                            vloss,
                            vloss.min(20.0).exp(),
                            ploss,
                            ploss.min(20.0).exp()
                        );
                    } else {
                        println!(
                            "  [val @ step {}] val_loss={:.4} (val_ppl={:.2}) across {} batches",
                            model.step,
                            vloss,
                            vloss.min(20.0).exp(),
                            val_batches.len()
                        );
                    }
                }

                if save_every > 0 && rel_step % save_every == 0 && rel_step < steps {
                    model.save_checkpoint(&save_ckpt)?;
                    println!("  [ckpt saved @ step {} -> {}]", model.step, save_ckpt.display());
                }
            }

            let total_secs = t_run.elapsed().as_secs_f64();
            println!(
                "Training finished in {:.1}s (final train_loss={:.4}, avg {:.0} tok/s).",
                total_secs,
                last_loss,
                (steps as usize * tokens_per_step) as f64 / total_secs.max(1e-6)
            );

            model.save_checkpoint(&save_ckpt)?;
            println!("Saved resumable checkpoint -> {}", save_ckpt.display());

            let gguf_dtype = match export_dtype.to_ascii_lowercase().as_str() {
                "f32" | "fp32" => GgmlType::F32,
                _ => GgmlType::BF16,
            };
            export_trained_gguf(
                &model,
                &bpe,
                &format!("poe2llm-{preset}"),
                gguf_dtype,
                &export_gguf,
            )?;
            println!(
                "Exported native GGUF v3 ({gguf_dtype:?}) -> {}",
                export_gguf.display()
            );
        }
        Commands::Sft { action } => match action {
            SftAction::Build { out, seed } => {
                let kb = KnowledgeBase::open(&cli.db)?;
                let t0 = Instant::now();
                let rep = build_poe2_sft_jsonl(&kb, &out, seed)?;
                println!(
                    "=== PoE2 Ground-Truth SFT Dataset Built in {:.2}s ===",
                    t0.elapsed().as_secs_f64()
                );
                println!("Output path       : {}", out.display());
                println!("Wiki / Gems / Uniq: {}", rep.wiki_qa);
                println!("Multi-chunk RAG   : {}", rep.multi_chunk_rag);
                println!("Keyword glossary  : {}", rep.keyword_glossary);
                println!("Passive tree Q&A  : {}", rep.passive_qa);
                println!("poe2db crafting   : {}", rep.poe2db_crafting);
                println!("Tool passive_path : {}", rep.tool_passive_path);
                println!("Tool poe2_calc    : {}", rep.tool_poe2_calc);
                println!("Tool dat_lookup   : {}", rep.tool_dat_lookup);
                println!("Multi-turn chat   : {}", rep.multi_turn_chat);
                println!("Total SFT examples: {}", rep.total_examples);
            }
            SftAction::Train {
                resume,
                tokenizer,
                sft_jsonl,
                save_ckpt,
                export_gguf,
                export_dtype,
                bf16,
                fp8,
                cce_chunk_rows,
                fp32,
                epochs,
                max_steps,
                batch_size,
                seq_len,
                grad_accum,
                lr,
                min_lr,
                warmup_steps,
                weight_decay,
                optimizer,
                muon_lr_mult,
                no_cautious_wd,
                lr_schedule,
                wsd_decay_frac,
                max_grad_norm,
                log_every,
                eval_every,
                seed,
                device,
            } => {
                let _keep_awake = SleepInhibitor::acquire();
                let use_bf16 = bf16 && !fp32;
                let opt_kind = match optimizer.to_ascii_lowercase().as_str() {
                    "muon" => OptimizerKind::Muon,
                    _ => OptimizerKind::AdamW,
                };
                let lr_sched = match lr_schedule.to_ascii_lowercase().as_str() {
                    "wsd" => LrSchedule::Wsd {
                        decay_frac: wsd_decay_frac,
                    },
                    _ => LrSchedule::Cosine,
                };
                let cautious_wd = !no_cautious_wd;
                let bpe = TrainedBpe::load_json(&tokenizer)?;
                let tok = bpe.to_tokenizer();
                let ds = SftDataset::load_jsonl(&sft_jsonl, &tok, seq_len, 0.05, seed)?;

                let gpu = Arc::new(GpuContext::new(device)?);
                // Reset AdamW optimizer moments for clean SFT fine-tuning
                let mut model =
                    TrainableTransformer::load_checkpoint(gpu.clone(), &resume, use_bf16, false)?;
                model.set_cce_chunk_rows(cce_chunk_rows);
                if fp8 && !fp32 {
                    model.enable_fp8(true)?;
                }

                let samples_per_step = (batch_size * grad_accum).max(1);
                let steps_per_epoch = (ds.train.len() / samples_per_step).max(1) as u64;
                let total_steps = if max_steps > 0 {
                    max_steps
                } else {
                    steps_per_epoch * (epochs.max(1) as u64)
                };

                println!(
                    "=== poe2-engine SFT ({:.2}M params | precision={} | CCE={} | opt={:?}{} | sched={:?} | -100 mask) ===",
                    model.num_parameters() as f64 / 1e6,
                    if fp8 && !fp32 {
                        "Blackwell FP8 E4M3 + BF16 LM-head + FP32 master"
                    } else if use_bf16 {
                        "BF16 mixed + FP32 master"
                    } else {
                        "FP32"
                    },
                    if cce_chunk_rows > 0 { format!("chunk={cce_chunk_rows}") } else { "off".into() },
                    opt_kind,
                    if cautious_wd { "+CWD" } else { "" },
                    lr_sched
                );
                println!(
                    "Loaded {} train / {} val SFT examples (skipped={}) | B={} T={} accum={} | steps={} ({} epochs)",
                    ds.train.len(),
                    ds.val.len(),
                    ds.skipped_long_or_empty,
                    batch_size,
                    seq_len,
                    grad_accum,
                    total_steps,
                    epochs
                );

                let mut rng = seed.max(1);
                let mut order = SftDataset::shuffled_order(ds.train.len(), &mut rng);
                let mut cursor = 0usize;

                let mut opt = AdamWConfig {
                    optimizer: opt_kind,
                    lr,
                    weight_decay,
                    cautious_wd,
                    max_grad_norm,
                    muon_lr_mult,
                    ..Default::default()
                };

                let eval_val = |m: &mut TrainableTransformer| -> Result<f64> {
                    let n_eval_batches = (ds.val.len() / batch_size).clamp(1, 16);
                    let mut sum = 0.0f64;
                    for b in 0..n_eval_batches {
                        let idxs: Vec<usize> = (0..batch_size)
                            .map(|k| (b * batch_size + k) % ds.val.len())
                            .collect();
                        let (vi, vt) = SftDataset::build_batch(&ds.val, &idxs, seq_len);
                        sum += m.eval_loss(&vi, &vt, batch_size, seq_len)? as f64;
                    }
                    Ok(sum / n_eval_batches as f64)
                };

                let init_val = eval_val(&mut model)?;
                println!(
                    "  [sft val @ step 0] val_loss={:.4} (val_ppl={:.2})",
                    init_val,
                    init_val.min(20.0).exp()
                );

                let t_run = Instant::now();
                let mut interval_start = Instant::now();
                let mut interval_samples = 0usize;
                let mut last_loss = 0.0f32;

                for step_i in 0..total_steps {
                    let cur_lr = scheduled_lr(step_i, warmup_steps, total_steps, lr, min_lr, lr_sched);
                    opt.lr = cur_lr;

                    model.begin_grad_accum(batch_size, seq_len)?;
                    let mut total_valid = 0usize;
                    for _ in 0..grad_accum {
                        if cursor + batch_size > order.len() {
                            order = SftDataset::shuffled_order(ds.train.len(), &mut rng);
                            cursor = 0;
                        }
                        let batch_idxs = &order[cursor..cursor + batch_size];
                        cursor += batch_size;
                        let (inp, tgt) = SftDataset::build_batch(&ds.train, batch_idxs, seq_len);
                        total_valid += model.forward_backward_accum_no_sync(
                            &inp,
                            &tgt,
                            batch_size,
                            seq_len,
                            grad_accum,
                        )?;
                    }
                    let gnorm = model.optimizer_step(&opt)?;
                    let step_loss = model.sync_accum_loss(total_valid)?;
                    last_loss = step_loss;
                    interval_samples += samples_per_step;

                    let done = step_i + 1;
                    if done == 1 || done % log_every == 0 || done == total_steps {
                        gpu.stream.synchronize()?;
                        let dt = interval_start.elapsed().as_secs_f64().max(1e-6);
                        let tps = (interval_samples * seq_len) as f64 / dt;
                        println!(
                            "sft step {:>5}/{} | loss={:.4} (ppl={:.2}) | gnorm={:.3} | lr={:.2e} | {:.0} tok/s",
                            done,
                            total_steps,
                            step_loss,
                            (step_loss as f64).min(20.0).exp(),
                            gnorm,
                            cur_lr,
                            tps
                        );
                        interval_start = Instant::now();
                        interval_samples = 0;
                    }

                    if eval_every > 0 && (done % eval_every == 0 || done == total_steps) {
                        let vloss = eval_val(&mut model)?;
                        println!(
                            "  [sft val @ step {}] val_loss={:.4} (val_ppl={:.2})",
                            done,
                            vloss,
                            vloss.min(20.0).exp()
                        );
                    }
                }

                println!(
                    "SFT finished in {:.1}s (final train_loss={:.4}).",
                    t_run.elapsed().as_secs_f64(),
                    last_loss
                );
                model.save_checkpoint(&save_ckpt)?;
                println!("Saved SFT checkpoint -> {}", save_ckpt.display());

                let gguf_dtype = match export_dtype.to_ascii_lowercase().as_str() {
                    "f32" | "fp32" => GgmlType::F32,
                    _ => GgmlType::BF16,
                };
                export_trained_gguf(
                    &model,
                    &bpe,
                    "poe2llm-sft",
                    gguf_dtype,
                    &export_gguf,
                )?;
                println!(
                    "Exported native SFT GGUF v3 ({gguf_dtype:?}) -> {}",
                    export_gguf.display()
                );
            }
        }
        Commands::Rl { action } => match action {
            RlAction::Train {
                resume,
                rollout_gguf,
                embed_model,
                tokenizer,
                save_ckpt,
                export_gguf,
                export_dtype,
                bf16,
                fp8,
                cce_chunk_rows,
                fp32,
                steps,
                group_size,
                prompts_per_step,
                seq_len,
                max_tokens,
                rag_hits,
                temp,
                lr,
                min_lr,
                warmup_steps,
                kl_beta,
                weight_decay,
                optimizer,
                muon_lr_mult,
                no_cautious_wd,
                max_grad_norm,
                no_expert_hint,
                expert_threshold,
                log_every,
                seed,
                device,
            } => {
                let _keep_awake = SleepInhibitor::acquire();
                let use_bf16 = bf16 && !fp32;
                let opt_kind = match optimizer.to_ascii_lowercase().as_str() {
                    "muon" => OptimizerKind::Muon,
                    _ => OptimizerKind::AdamW,
                };
                let cautious_wd = !no_cautious_wd;
                let expert_hint = !no_expert_hint;

                let kb = KnowledgeBase::open(&cli.db)?;
                let bm25 = if cli.tantivy_dir.join("meta.json").exists() {
                    Some(TantivyBm25::open_or_create(&cli.tantivy_dir)?)
                } else {
                    None
                };
                let bpe = TrainedBpe::load_json(&tokenizer)?;
                let tok = bpe.to_tokenizer();

                let task_count = (steps as usize * prompts_per_step).max(200);
                let tasks = build_rlvr_task_pool(&kb, task_count, seed)?;
                if tasks.is_empty() {
                    anyhow::bail!("RLVR task pool is empty — ingest PoE2 KB data first");
                }

                let gpu = Arc::new(GpuContext::new(device)?);
                let mut policy =
                    TrainableTransformer::load_checkpoint(gpu.clone(), &resume, use_bf16, false)?;
                let mut ref_policy =
                    TrainableTransformer::load_checkpoint(gpu.clone(), &resume, use_bf16, false)?;
                policy.set_cce_chunk_rows(cce_chunk_rows);
                ref_policy.set_cce_chunk_rows(cce_chunk_rows);
                if fp8 && !fp32 {
                    policy.enable_fp8(true)?;
                    ref_policy.enable_fp8(true)?;
                }
                let mut rollout_llm = GgufModel::load(gpu.clone(), &rollout_gguf, seq_len)?;
                let mut embedder = match embed_model {
                    Some(p) if p.exists() => Some(GgufModel::load(gpu.clone(), &p, 512)?),
                    _ => None,
                };

                println!(
                    "=== poe2-engine GRPO + RLVR ({:.2}M params | opt={:?}{} | G={} prompts/step={} | kl_beta={:.3} | expert_hint={}) ===",
                    policy.num_parameters() as f64 / 1e6,
                    opt_kind,
                    if cautious_wd { "+CWD" } else { "" },
                    group_size,
                    prompts_per_step,
                    kl_beta,
                    expert_hint
                );
                println!(
                    "Built {} verifiable PoE2 RLVR tasks (eval holdouts strictly excluded) | steps={} | T={} | temp={:.2}",
                    tasks.len(),
                    steps,
                    seq_len,
                    temp
                );

                let mut opt = AdamWConfig {
                    optimizer: opt_kind,
                    lr,
                    weight_decay,
                    cautious_wd,
                    max_grad_norm,
                    muon_lr_mult,
                    ..Default::default()
                };

                let t_run = Instant::now();
                let mut task_cursor = 0usize;
                let mut ema_reward = 0.0f64;
                let mut ema_init = false;

                for step_i in 0..steps {
                    let t_step = Instant::now();
                    // Sync live policy weights into KV-cached rollout GGUF in < 1 ms GPU-to-GPU
                    rollout_llm.sync_weights_from_trainer(&policy)?;

                    let cur_lr =
                        scheduled_lr(step_i, warmup_steps, steps, lr, min_lr, LrSchedule::Cosine);
                    opt.lr = cur_lr;

                    let mut batch_samples = Vec::new();
                    let mut step_raw_reward_sum = 0.0f64;
                    let mut step_raw_count = 0usize;
                    let mut step_best_sum = 0.0f64;
                    let mut step_tool_calls = 0usize;
                    let mut step_leaks = 0usize;
                    let mut step_expert_injects = 0usize;

                    for p_i in 0..prompts_per_step {
                        let task = &tasks[task_cursor % tasks.len()];
                        task_cursor += 1;

                        let pre_hits = if rag_hits > 0 {
                            retrieve_context(
                                &kb,
                                bm25.as_ref(),
                                embedder.as_mut(),
                                &task.question,
                                rag_hits,
                            )?
                        } else {
                            Vec::new()
                        };

                        let mut rollouts = Vec::with_capacity(group_size);
                        let mut rewards = Vec::with_capacity(group_size);
                        for g in 0..group_size {
                            let r_opts = AgentOptions {
                                enable_tools: task.enable_tools,
                                no_think: true,
                                rag_hits,
                                rag_max_tokens: None,
                                precomputed_hits: Some(pre_hits.clone()),
                                max_tokens,
                                max_tool_hops: 2,
                                sampler: SamplerConfig {
                                    temperature: temp,
                                    top_k: 40,
                                    top_p: 0.95,
                                    repeat_penalty: 1.05,
                                    seed: seed
                                        .wrapping_add(step_i * 1009)
                                        .wrapping_add((p_i as u64) * 37)
                                        .wrapping_add(g as u64 + 1),
                                },
                            };
                            let ans = run_poe2_agent(
                                &mut rollout_llm,
                                &kb,
                                bm25.as_ref(),
                                embedder.as_mut(),
                                &task.question,
                                &r_opts,
                                |_| {},
                            )?;
                            let sc = score_rlvr_rollout(task, &ans);
                            if !ans.tool_traces.is_empty() {
                                step_tool_calls += 1;
                            }
                            if sc.leaked_json {
                                step_leaks += 1;
                            }
                            step_raw_reward_sum += sc.total as f64;
                            step_raw_count += 1;
                            rewards.push(sc.total);
                            rollouts.push(ans);
                        }

                        let max_raw_r = rewards
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        step_best_sum += max_raw_r as f64;

                        let mut cand_trajs: Vec<(String, Vec<(String, String)>)> = rollouts
                            .into_iter()
                            .map(|a| (a.system_prompt, a.trajectory_turns))
                            .collect();

                        // Gentle expert-guided recovery only on genuinely unsolved prompts
                        let is_direct_rag = matches!(task.kind, poe2_runtime::grpo::RlvrTaskKind::DirectRag { .. });
                        let thresh = if is_direct_rag {
                            expert_threshold.min(0.25)
                        } else {
                            expert_threshold
                        };
                        if expert_hint
                            && max_raw_r < thresh
                            && let Some((sys0, turns0)) = cand_trajs.first()
                            && let Some((_, init_user)) = turns0.first()
                        {
                            let expert_turns = build_expert_turns(task, init_user);
                            let worst_idx = rewards
                                .iter()
                                .enumerate()
                                .min_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(i, _)| i)
                                .unwrap_or(0);
                            cand_trajs[worst_idx] = (sys0.clone(), expert_turns);
                            rewards[worst_idx] = 0.85;
                            step_expert_injects += 1;
                        }

                        let advs = compute_group_advantages(&rewards);
                        for ((sys, turns), adv) in cand_trajs.into_iter().zip(advs.into_iter()) {
                            if adv.abs() < 1e-4 {
                                continue;
                            }
                            let ex = SftExample {
                                system: sys,
                                turns: turns
                                    .into_iter()
                                    .map(|(role, content)| SftTurn { role, content })
                                    .collect(),
                                category: "grpo".into(),
                            };
                            if let Some(enc) = encode_sft_example(&tok, &ex, seq_len)? {
                                batch_samples.push((enc, adv));
                            }
                        }
                    }

                    let mean_raw_r = step_raw_reward_sum / step_raw_count.max(1) as f64;
                    let mean_best_r = step_best_sum / prompts_per_step.max(1) as f64;
                    ema_reward = if ema_init {
                        0.9 * ema_reward + 0.1 * mean_raw_r
                    } else {
                        ema_init = true;
                        mean_raw_r
                    };

                    let mut mean_kl = 0.0f64;
                    let mut gnorm = 0.0f32;
                    if !batch_samples.is_empty() {
                        policy.zero_grad()?;
                        let div = batch_samples.len();
                        for (sample, adv) in &batch_samples {
                            let ref_lps = ref_policy.eval_token_logprobs(
                                &sample.input_ids,
                                &sample.target_ids,
                                1,
                                seq_len,
                            )?;
                            let adv_vec: Vec<f32> = sample
                                .target_ids
                                .iter()
                                .map(|&t| if t >= 0 { *adv } else { 0.0 })
                                .collect();
                            let (_obj, kl) = policy.forward_backward_grpo(
                                &sample.input_ids,
                                &sample.target_ids,
                                &adv_vec,
                                &ref_lps,
                                1,
                                seq_len,
                                kl_beta,
                                div,
                            )?;
                            mean_kl += kl as f64;
                        }
                        mean_kl /= div as f64;
                        gnorm = policy.optimizer_step(&opt)?;
                    }

                    let rel = step_i + 1;
                    if rel == 1 || rel % log_every == 0 || rel == steps {
                        println!(
                            "rl step {:>4}/{} | reward={:.3} (ema={:.3}, best={:.3}) | tools={} leaks={} exp={} | kl={:.4} | gnorm={:.3} | lr={:.2e} | {:.2}s",
                            rel,
                            steps,
                            mean_raw_r,
                            ema_reward,
                            mean_best_r,
                            step_tool_calls,
                            step_leaks,
                            step_expert_injects,
                            mean_kl,
                            gnorm,
                            cur_lr,
                            t_step.elapsed().as_secs_f64()
                        );
                    }
                }

                println!(
                    "GRPO + RLVR finished in {:.1}s (final ema_reward={:.3}).",
                    t_run.elapsed().as_secs_f64(),
                    ema_reward
                );
                policy.save_checkpoint(&save_ckpt)?;
                println!("Saved GRPO checkpoint -> {}", save_ckpt.display());

                let gguf_dtype = match export_dtype.to_ascii_lowercase().as_str() {
                    "f32" | "fp32" => GgmlType::F32,
                    _ => GgmlType::BF16,
                };
                export_trained_gguf(
                    &policy,
                    &bpe,
                    "poe2llm-small-125m-grpo",
                    gguf_dtype,
                    &export_gguf,
                )?;
                println!(
                    "Exported native GRPO GGUF v3 ({gguf_dtype:?}) -> {}",
                    export_gguf.display()
                );
            }
        }
        Commands::GgufInfo { model, tensors } => {
            let gguf = GgufFile::open(&model)?;
            let (arch, rope_type, cfg) = gguf.transformer_config()?;
            println!("=== GGUF Info ===");
            println!("File         : {}", gguf.path.display());
            println!("GGUF version : {}", gguf.version);
            println!(
                "Architecture : {arch:?} (RoPE={rope_type:?}, rope_dim={})",
                cfg.rope_dim
            );
            println!(
                "Model name   : {}",
                gguf.get_str("general.name").unwrap_or("<unnamed>")
            );
            println!("Layers       : {}", cfg.num_hidden_layers);
            println!("Hidden size  : {}", cfg.hidden_size);
            println!("Intermediate : {}", cfg.intermediate_size);
            println!(
                "Heads Q / KV : {} / {} (head_dim={})",
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            );
            if let Some(dn) = &cfg.deltanet {
                println!(
                    "GatedDeltaNet: interval={}, conv={}, inner={}, state={}, k_heads={}, v_heads={}",
                    dn.full_attention_interval,
                    dn.conv_kernel,
                    dn.inner_size,
                    dn.state_size,
                    dn.num_k_heads,
                    dn.num_v_heads
                );
            }
            println!("Vocab size   : {}", cfg.vocab_size);
            println!("Context len  : {}", cfg.max_position_embeddings);
            println!("RoPE theta   : {}", cfg.rope_theta);
            println!("RMSNorm eps  : {:e}", cfg.rms_norm_eps);
            println!("Tensors      : {}", gguf.tensors.len());
            for (dtype, cnt) in gguf.dtype_histogram() {
                println!("  - {dtype}: {cnt}");
            }
            if tensors > 0 {
                println!("First {tensors} tensors:");
                for name in gguf.tensor_order.iter().take(tensors) {
                    if let Some(t) = gguf.tensors.get(name) {
                        println!("  * {:<40} {:?} {:?}", t.name, t.dims, t.dtype);
                    }
                }
            }
        }
        Commands::Ingest { source } => {
            let mut kb = KnowledgeBase::open(&cli.db)?;
            match source {
                IngestSource::Ggpk {
                    poe2_dir,
                    schema,
                    patch,
                    tables,
                    max_rows,
                } => {
                    let report = ingest_ggpk(
                        &mut kb,
                        &poe2_dir,
                        &schema,
                        &patch,
                        tables.as_deref(),
                        max_rows,
                    )?;
                    println!("=== GGPK Ingest Summary ===");
                    println!("GGPK version     : {}", report.ggpk_version);
                    println!("Bundles indexed  : {}", report.total_bundles);
                    println!("Files indexed    : {}", report.total_indexed_files);
                    println!("data/*.datc64    : {}", report.total_datc64_files);
                    println!(
                        "Stat descs (.csd): {} entries from {} files",
                        report.csd_entries_parsed, report.csd_files_parsed
                    );
                    println!("Joined GGPK cards: {} docs", report.synthesized_cards);
                    println!("Tables ingested  : {}", report.tables_ingested.len());
                    for (name, rows, actual_w, schema_w) in &report.tables_ingested {
                        let drift = if actual_w == schema_w {
                            "exact"
                        } else {
                            "width-adjusted"
                        };
                        println!(
                            "  + {name}: {rows} rows (row_width={actual_w}B, schema={schema_w}B, {drift})"
                        );
                    }
                    if !report.tables_skipped.is_empty() {
                        println!("Tables skipped   : {}", report.tables_skipped.len());
                        for (name, reason) in &report.tables_skipped {
                            println!("  - {name}: {reason}");
                        }
                    }
                }
                IngestSource::Tree { tree_json, patch } => {
                    let r = ingest_passive_tree(&mut kb, &tree_json, &patch)?;
                    println!("=== Passive Skill Tree Ingest Summary ===");
                    println!("Nodes ingested   : {}", r.nodes_ingested);
                    println!("Edges ingested   : {} (undirected pairs)", r.edges_ingested);
                    println!("Keystones        : {}", r.keystones);
                    println!("Notables         : {}", r.notables);
                    println!("Ascendancy nodes : {}", r.ascendancy_nodes);
                }
                IngestSource::Wiki {
                    patch,
                    max_articles,
                    cargo_uniques,
                    cargo_gems,
                } => {
                    let report = ingest_wiki_deep(
                        &mut kb,
                        &patch,
                        max_articles,
                        cargo_uniques,
                        cargo_gems,
                    )?;
                    println!("=== poe2wiki.net Deep Ingest Summary ===");
                    println!("Articles ingested     : {}", report.articles_ingested);
                    println!("Cargo uniques ingested: {}", report.cargo_uniques_ingested);
                    println!("Cargo gems ingested   : {}", report.cargo_gems_ingested);
                }
                IngestSource::Poe2db {
                    patch,
                    max_pages,
                    delay_ms,
                    no_catalogs,
                } => {
                    let report = ingest_poe2db(
                        &mut kb,
                        &patch,
                        max_pages,
                        delay_ms,
                        !no_catalogs,
                    )?;
                    println!("=== poe2db.tw Deep Ingest Summary ===");
                    println!("Modifier pages    : {} ingested / {} discovered", report.pages_ingested, report.pages_discovered);
                    println!("Total mods parsed : {}", report.total_mods_parsed);
                    println!("Catalog pages     : {} fetched ({} items parsed -> {} docs)", report.catalog_pages_fetched, report.catalog_cards_parsed, report.catalog_docs_ingested);
                    println!("Pages skipped     : {}", report.pages_skipped);
                }
                IngestSource::Fineweb { shards, out_dir } => {
                    let report = download_fineweb_edu_shards(&out_dir, &shards)?;
                    println!("=== FineWeb-Edu 10BT Download Summary ===");
                    println!("Shards ready     : {}", report.files.len());
                    println!("Skipped existing : {}", report.skipped_existing);
                    println!(
                        "Downloaded       : {:.2} GB",
                        report.downloaded_bytes as f64 / 1e9
                    );
                    for f in &report.files {
                        println!("  - {}", f.display());
                    }
                }
            }
        }
        Commands::Index {
            embed_model,
            max_embed,
            device,
        } => {
            let mut kb = KnowledgeBase::open(&cli.db)?;
            let t0 = Instant::now();
            let chunk_count = kb.rebuild_chunks()?;
            println!(
                "Rebuilt {chunk_count} paragraph-clean chunks in {:.2}s",
                t0.elapsed().as_secs_f64()
            );

            let t1 = Instant::now();
            let (_idx, indexed) = TantivyBm25::rebuild_from_kb(&cli.tantivy_dir, &kb)?;
            println!(
                "Rebuilt Tantivy BM25 index ({indexed} chunks) at {} in {:.2}s",
                cli.tantivy_dir.display(),
                t1.elapsed().as_secs_f64()
            );

            if let Some(emb_path) = embed_model {
                let pending = kb.unembedded_chunks(max_embed)?;
                if pending.is_empty() {
                    println!("All chunks already have GPU embeddings.");
                } else {
                    let gpu = Arc::new(GpuContext::new(device)?);
                    let mut embedder = GgufModel::load(gpu, &emb_path, 384)?;
                    let total = pending.len();
                    let t_emb = Instant::now();
                    println!(
                        "Embedding {total} chunks natively on GPU ({}, special_tokens={})...",
                        emb_path.display(),
                        embedder.tokenizer.special_tokens.len()
                    );
                    let _ = std::io::stdout().flush();

                    let mut batch: Vec<(i64, Vec<f32>)> = Vec::with_capacity(64);
                    for (i, chunk) in pending.into_iter().enumerate() {
                        let vec = embedder.embed_text(&chunk.content)?;
                        batch.push((chunk.id, vec));
                        if batch.len() >= 64 {
                            kb.store_chunk_embeddings(&batch)?;
                            batch.clear();
                            let rate = (i + 1) as f64 / t_emb.elapsed().as_secs_f64();
                            println!("  embedded {}/{total} chunks ({rate:.1} chunks/s)", i + 1);
                            let _ = std::io::stdout().flush();
                        }
                    }
                    if !batch.is_empty() {
                        kb.store_chunk_embeddings(&batch)?;
                    }
                    let elapsed = t_emb.elapsed().as_secs_f64();
                    println!(
                        "Embedded {total} chunks in {:.2}s ({:.1} chunks/s).",
                        elapsed,
                        total as f64 / elapsed.max(1e-6)
                    );
                }
            }
        }
        Commands::Search {
            query,
            embed_model,
            limit,
            device,
        } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let bm25 = if cli.tantivy_dir.join("meta.json").exists() {
                Some(TantivyBm25::open_or_create(&cli.tantivy_dir)?)
            } else {
                None
            };
            let mut embedder = match embed_model {
                Some(p) => {
                    let gpu = Arc::new(GpuContext::new(device)?);
                    Some(GgufModel::load(gpu, &p, 512)?)
                }
                None => None,
            };

            let hits = retrieve_context(&kb, bm25.as_ref(), embedder.as_mut(), &query, limit)?;
            if hits.is_empty() {
                println!("No hybrid matches found for: {query}");
            } else {
                for (i, h) in hits.iter().enumerate() {
                    let preview: String = h.content.replace('\n', " ").chars().take(180).collect();
                    println!(
                        "{}. [{} | {}] {} (rrf={:.4}, bm25={:?}, vec={:?}, cos={:?})\n   {}",
                        i + 1,
                        h.source,
                        h.category,
                        h.title,
                        h.rrf_score,
                        h.bm25_rank,
                        h.vec_rank,
                        h.cosine_sim.map(|c| format!("{c:.3}")),
                        preview
                    );
                }
            }
        }
        Commands::Passive { action } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            match action {
                PassiveAction::Search { query, limit } => {
                    let nodes = kb.search_passives(&query, limit)?;
                    if nodes.is_empty() {
                        println!("No passive nodes matching `{query}`.");
                    } else {
                        for (i, n) in nodes.iter().enumerate() {
                            let kind = if n.is_keystone {
                                "Keystone"
                            } else if n.is_notable {
                                "Notable"
                            } else {
                                "Small"
                            };
                            let asc = n
                                .ascendancy
                                .as_deref()
                                .map(|a| format!(" | {a}"))
                                .unwrap_or_default();
                            println!(
                                "{}. {} [{kind}{asc}, id={}]\n   {}",
                                i + 1,
                                n.name,
                                n.node_id,
                                n.stats.join(" | ")
                            );
                        }
                    }
                }
                PassiveAction::Path { from, to } => {
                    let path = kb.passive_shortest_path(&from, &to)?;
                    println!(
                        "Shortest path: `{}` (#{}) -> `{}` (#{}) = {} passive points",
                        path.from.name, path.from.node_id, path.to.name, path.to.node_id, path.hops
                    );
                    for (step, node) in path.nodes.iter().enumerate() {
                        let label = if node.name.is_empty() {
                            format!("#{}", node.node_id)
                        } else {
                            format!("{} (#{})", node.name, node.node_id)
                        };
                        let stat = node.stats.first().map(String::as_str).unwrap_or("");
                        println!("  {:>2}. {:<34} {}", step, label, stat);
                    }
                }
            }
        }
        Commands::Chat {
            model,
            embed_model,
            mut tools,
            mut no_think,
            rag_hits,
            max_tokens,
            max_seq,
            temp,
            device,
        } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let bm25 = if cli.tantivy_dir.join("meta.json").exists() {
                Some(TantivyBm25::open_or_create(&cli.tantivy_dir)?)
            } else {
                None
            };
            let gpu = Arc::new(GpuContext::new(device)?);
            println!("Loading LLM: {}...", model.display());
            let mut llm = GgufModel::load(gpu.clone(), &model, max_seq)?;
            let mut embedder = match embed_model {
                Some(p) if p.exists() => {
                    println!("Loading GPU embedder: {}...", p.display());
                    Some(GgufModel::load(gpu, &p, 384)?)
                }
                _ => None,
            };

            let stats = kb.stats()?;
            println!("============================================================");
            println!(" poe2llm Interactive Chat REPL (100% Local Rust + CUDA)");
            println!(
                " KB: {} DAT rows | {} wiki pages | {} passives | {}/{} GPU-embedded chunks",
                stats.dat_rows,
                stats.wiki_pages,
                stats.passive_nodes,
                stats.embedded_chunks,
                stats.total_chunks
            );
            println!(" Commands: /help /stats /search <q> /passive <q> /path <a> | <b>");
            println!("           /tools on|off /think on|off /clear /exit");
            println!("============================================================");

            let mut history: Vec<(String, String)> = Vec::new();
            let stdin = io::stdin();
            let mut stdout = io::stdout();

            loop {
                print!("\npoe2> ");
                let _ = stdout.flush();

                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("/exit") || trimmed.eq_ignore_ascii_case("/quit") {
                    break;
                }
                if trimmed.eq_ignore_ascii_case("/help") {
                    println!("  /stats              - show local KB counts");
                    println!("  /search <query>     - run Hybrid Tantivy BM25 + GPU vector RRF");
                    println!("  /passive <query>    - search PoE2 1.0 passive tree nodes");
                    println!("  /path <a> | <b>     - BFS shortest path between two passive nodes");
                    println!("  /tools on|off       - toggle agentic tool calling (currently {tools})");
                    println!("  /think on|off       - toggle Qwen3.5 thinking (currently {})", !no_think);
                    println!("  /clear              - reset multi-turn chat history");
                    println!("  /exit               - quit REPL");
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("/clear") {
                    history.clear();
                    println!("[cleared conversation history]");
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("/stats") {
                    let s = kb.stats()?;
                    println!(
                        "DAT rows={} | Wiki pages={} | Passives={} | Chunks={}/{} embedded",
                        s.dat_rows, s.wiki_pages, s.passive_nodes, s.embedded_chunks, s.total_chunks
                    );
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/tools ") {
                    tools = arg.trim().eq_ignore_ascii_case("on");
                    println!("[tools = {tools}]");
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/think ") {
                    no_think = !arg.trim().eq_ignore_ascii_case("on");
                    println!("[thinking = {}]", !no_think);
                    continue;
                }
                if let Some(q) = trimmed.strip_prefix("/search ") {
                    let hits = retrieve_context(&kb, bm25.as_ref(), embedder.as_mut(), q.trim(), 5)?;
                    for (i, h) in hits.iter().enumerate() {
                        let p: String = h.content.replace('\n', " ").chars().take(160).collect();
                        println!(
                            "{}. [{} | {}] {} (rrf={:.4}, bm25={:?}, vec={:?})\n   {}",
                            i + 1,
                            h.source,
                            h.category,
                            h.title,
                            h.rrf_score,
                            h.bm25_rank,
                            h.vec_rank,
                            p
                        );
                    }
                    continue;
                }
                if let Some(q) = trimmed.strip_prefix("/passive ") {
                    for (i, n) in kb.search_passives(q.trim(), 6)?.iter().enumerate() {
                        println!("{}. {} (#{}): {}", i + 1, n.name, n.node_id, n.stats.join(" | "));
                    }
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/path ") {
                    if let Some((a, b)) = arg.split_once('|') {
                        match kb.passive_shortest_path(a.trim(), b.trim()) {
                            Ok(path) => {
                                println!(
                                    "{} -> {} = {} passive points",
                                    path.from.name, path.to.name, path.hops
                                );
                                for (s, n) in path.nodes.iter().enumerate() {
                                    println!("  {:>2}. {} (#{})", s, n.name, n.node_id);
                                }
                            }
                            Err(e) => println!("Error: {e}"),
                        }
                    } else {
                        println!("Usage: /path Chaos Inoculation | Eldritch Battery");
                    }
                    continue;
                }

                let opts = AgentOptions {
                    enable_tools: tools,
                    no_think,
                    rag_hits,
                    max_tokens,
                    sampler: SamplerConfig {
                        temperature: temp,
                        ..Default::default()
                    },
                    ..Default::default()
                };

                let ans = run_poe2_agent_with_history(
                    &mut llm,
                    &kb,
                    bm25.as_ref(),
                    embedder.as_mut(),
                    &history,
                    trimmed,
                    &opts,
                    |piece| {
                        let _ = write!(stdout, "{piece}");
                        let _ = stdout.flush();
                    },
                )?;
                println!();
                if !ans.tool_traces.is_empty() {
                    for t in &ans.tool_traces {
                        println!("  [tool: {}({})]", t.tool_name, t.arguments);
                    }
                }
                println!(
                    "  [hits={} | tools={} | gen={} tok @ {:.1} tok/s]",
                    ans.retrieved_hits.len(),
                    ans.tool_traces.len(),
                    ans.generated_tokens,
                    ans.decode_tok_per_sec
                );
                history.push((trimmed.to_string(), ans.answer));
            }
        }
        Commands::Ask {
            model,
            embed_model,
            prompt,
            tools,
            no_think,
            rag_hits,
            max_tokens,
            max_seq,
            temp,
            device,
        } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let bm25 = if cli.tantivy_dir.join("meta.json").exists() {
                Some(TantivyBm25::open_or_create(&cli.tantivy_dir)?)
            } else {
                None
            };
            let gpu = Arc::new(GpuContext::new(device)?);
            let mut llm = GgufModel::load(gpu.clone(), &model, max_seq)?;
            let mut embedder = match embed_model {
                Some(p) => Some(GgufModel::load(gpu, &p, 512)?),
                None => None,
            };

            let opts = AgentOptions {
                enable_tools: tools,
                no_think,
                rag_hits,
                max_tokens,
                sampler: SamplerConfig {
                    temperature: temp,
                    ..Default::default()
                },
                ..Default::default()
            };

            let mut stdout = std::io::stdout();
            let ans = run_poe2_agent(
                &mut llm,
                &kb,
                bm25.as_ref(),
                embedder.as_mut(),
                &prompt,
                &opts,
                |piece| {
                    let _ = write!(stdout, "{piece}");
                    let _ = stdout.flush();
                },
            )?;
            println!();
            if !ans.tool_traces.is_empty() {
                eprintln!("\n[tools used]");
                for t in &ans.tool_traces {
                    eprintln!("  - {}({}) => {}", t.tool_name, t.arguments, t.result_preview.replace('\n', " "));
                }
            }
            eprintln!(
                "\n[poe2-runtime] hits={} | tools={} | prompt={} tok | gen={} tok ({:.1} tok/s)",
                ans.retrieved_hits.len(),
                ans.tool_traces.len(),
                ans.prompt_tokens,
                ans.generated_tokens,
                ans.decode_tok_per_sec
            );
        }
        Commands::Eval {
            model,
            embed_model,
            suite,
            category,
            quiet_pass,
            tools,
            no_think,
            rag_hits,
            limit,
            max_tokens,
            max_seq,
            device,
        } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let bm25 = if cli.tantivy_dir.join("meta.json").exists() {
                Some(TantivyBm25::open_or_create(&cli.tantivy_dir)?)
            } else {
                None
            };
            let gpu = Arc::new(GpuContext::new(device)?);
            let mut llm = GgufModel::load(gpu.clone(), &model, max_seq)?;
            let mut embedder = match embed_model {
                Some(p) => Some(GgufModel::load(gpu, &p, 512)?),
                None => None,
            };

            let mut cases = match suite.to_ascii_lowercase().as_str() {
                "full" => full_benchmark_suite(&kb)?,
                _ => benchmark_suite(),
            };
            if let Some(ref cat_filter) = category {
                let needle = cat_filter.to_ascii_lowercase();
                cases.retain(|c| format!("{:?}", c.category).to_ascii_lowercase().contains(&needle));
            }
            if let Some(n) = limit {
                cases.truncate(n);
            }

            let opts = AgentOptions {
                enable_tools: tools,
                no_think,
                rag_hits,
                max_tokens,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    repeat_penalty: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            };

            let t_eval = Instant::now();
            let mut passed = 0usize;
            let mut total_traps = 0usize;
            let mut total_tools = 0usize;
            let mut per_cat: BTreeMap<EvalCategory, (usize, usize)> = BTreeMap::new();
            let total = cases.len();
            println!("=== Running poe2-eval (suite={suite}, {total} cases, tools={tools}, max_seq={max_seq}) ===");
            for (i, case) in cases.iter().enumerate() {
                let ans = run_poe2_agent_with_history(
                    &mut llm,
                    &kb,
                    bm25.as_ref(),
                    embedder.as_mut(),
                    &case.prior_turns,
                    &case.question,
                    &opts,
                    |_| {},
                )?;
                let outcome = evaluate_answer(case, &ans.answer);
                let entry = per_cat.entry(outcome.category).or_insert((0, 0));
                entry.1 += 1;
                if outcome.passed {
                    passed += 1;
                    entry.0 += 1;
                }
                total_traps += outcome.triggered_traps.len();
                total_tools += ans.tool_traces.len();
                let badge = if outcome.passed { "PASS" } else { "FAIL" };
                if !outcome.passed || !quiet_pass {
                    println!(
                        "[{badge}] ({}/{total}) {:<32} [{:?}] facts={}/{} traps={} tools={}",
                        i + 1,
                        outcome.id,
                        outcome.category,
                        outcome.matched_groups,
                        outcome.total_groups,
                        outcome.triggered_traps.len(),
                        ans.tool_traces.len()
                    );
                }
                if !outcome.passed {
                    println!("       answer: {}", outcome.answer_preview);
                }
            }
            let pct = if total > 0 {
                (passed as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            println!("=== Category Breakdown ===");
            for (cat, (p, t)) in &per_cat {
                let cpct = if *t > 0 { (*p as f64 / *t as f64) * 100.0 } else { 0.0 };
                println!("  {:<18}: {:>3}/{:<3} ({:>5.1}%)", format!("{cat:?}"), p, t, cpct);
            }
            println!(
                "=== poe2-eval Score ({suite}): {passed}/{total} ({pct:.1}%) | traps={total_traps} | tools={total_tools} | elapsed={:.1}s ===",
                t_eval.elapsed().as_secs_f64()
            );
        }
        Commands::Generate {
            model,
            prompt,
            system,
            rag,
            rag_hits,
            raw,
            no_think,
            max_tokens,
            max_seq,
            temp,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            device,
        } => {
            let gpu = Arc::new(GpuContext::new(device)?);
            let mut engine = GgufModel::load(gpu, &model, max_seq)?;

            let user_content = if rag {
                let kb = KnowledgeBase::open(&cli.db)?;
                let hits = kb.search(&prompt, rag_hits)?;
                if hits.is_empty() {
                    prompt.clone()
                } else {
                    let mut ctx = String::from("Relevant Path of Exile 2 database & wiki excerpts:\n");
                    for (i, h) in hits.iter().enumerate() {
                        let excerpt: String = h.full_text.chars().take(700).collect();
                        ctx.push_str(&format!(
                            "[{}] ({} | {}) {}:\n{}\n\n",
                            i + 1,
                            h.source,
                            h.category,
                            h.title,
                            excerpt.replace('\n', " ")
                        ));
                    }
                    ctx.push_str("Using ONLY the Path of Exile 2 facts above, answer concisely:\n");
                    ctx.push_str(&prompt);
                    ctx
                }
            } else {
                prompt.clone()
            };

            let full_prompt = if raw {
                user_content
            } else {
                engine
                    .tokenizer
                    .format_chat_prompt_ex(engine.arch, &system, &user_content, no_think)
            };

            let sampler_cfg = SamplerConfig {
                temperature: temp,
                top_k,
                top_p,
                repeat_penalty,
                seed,
            };

            let mut stdout = std::io::stdout();
            let stats = engine.generate_streaming(&full_prompt, max_tokens, sampler_cfg, |piece| {
                let _ = write!(stdout, "{piece}");
                let _ = stdout.flush();
            })?;
            println!();
            eprintln!(
                "\n[poe2-engine] prompt={} tok ({:.1} tok/s) | generated={} tok ({:.1} tok/s)",
                stats.prompt_tokens,
                stats.prefill_tok_per_sec(),
                stats.generated_tokens,
                stats.decode_tok_per_sec()
            );
        }
        Commands::Stats => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let stats = kb.stats()?;
            println!("KB path         : {}", cli.db.display());
            println!("Patches         : {}", stats.patches);
            println!("DAT tables      : {}", stats.dat_tables);
            println!("DAT rows        : {}", stats.dat_rows);
            println!("Wiki pages      : {}", stats.wiki_pages);
            println!("Passive nodes   : {}", stats.passive_nodes);
            println!("Passive edges   : {} (directed)", stats.passive_edges);
            println!(
                "KB chunks       : {} ({} GPU-embedded)",
                stats.total_chunks, stats.embedded_chunks
            );
            for (table, cnt) in kb.list_dat_tables()? {
                println!("  - {table}: {cnt} rows");
            }
        }
        Commands::Query { query, limit } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            let hits = kb.search(&query, limit)?;
            if hits.is_empty() {
                println!("No matches found for: {query}");
            } else {
                for (i, hit) in hits.iter().enumerate() {
                    println!(
                        "{}. [{} | {} | {}] {}\n   {}",
                        i + 1,
                        hit.source,
                        hit.category,
                        hit.patch_id,
                        hit.title,
                        hit.snippet.replace('\n', " ")
                    );
                }
            }
        }
        Commands::Inspect { table, name_or_key } => {
            let kb = KnowledgeBase::open(&cli.db)?;
            match kb.get_dat_row_json(&table, &name_or_key)? {
                Some(raw) => {
                    let v: serde_json::Value = serde_json::from_str(&raw)?;
                    println!("{}", serde_json::to_string_pretty(&v)?);
                }
                None => {
                    println!("No row found in table `{table}` matching `{name_or_key}`.");
                }
            }
        }
    }

    Ok(())
}

/// RAII guard preventing automatic Windows idle sleep while long GPU training runs execute.
/// Allows the monitor to turn off and lock screen to activate normally; automatically restores
/// normal Windows sleep behavior on drop or process exit.
struct SleepInhibitor {
    #[cfg(windows)]
    active: bool,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadExecutionState(es_flags: u32) -> u32;
}

impl SleepInhibitor {
    fn acquire() -> Self {
        #[cfg(windows)]
        {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
            let prev = unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
            let active = prev != 0;
            if active {
                println!("Power guard: Windows auto-sleep disabled during training (monitor can still turn off).");
            }
            Self { active }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }
}

impl Drop for SleepInhibitor {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            unsafe {
                SetThreadExecutionState(ES_CONTINUOUS);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_inhibitor_acquires_and_drops_cleanly() {
        let guard = SleepInhibitor::acquire();
        #[cfg(windows)]
        assert!(guard.active);
        drop(guard);
    }
}
