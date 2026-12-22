# poe2llm

A 100% local, native **Rust + CUDA** Path of Exile 2 AI assistant, patch-versioned knowledge engine, and from-scratch LLM training engine — built with **zero Python, zero PyTorch, and zero `llama.cpp`** on a single Windows PC with an NVIDIA RTX 5090 (`32 GB` VRAM, Blackwell `sm_120`).

---

## The Idea

The goal was to build a Path of Exile 2 AI that could answer all kinds of PoE2 questions accurately (without confusing Path of Exile 1 rules with PoE2), while exploring two tracks on our own custom Rust + CUDA engine:

1. **Track A — Local PoE2 Assistant:** Run strong open local models (like `Qwen3.5-9B`) natively on our own Rust + CUDA inference engine, grounded in real PoE2 game files (`Content.ggpk`), Wiki, `poe2db.tw`, Passive Skill Tree pathfinding, and exact PoE2 math calculators.
2. **Track B — Train Our Own PoE2 Model From Scratch:** Build our own CUDA backward kernels, tokenizer, optimizer, and RL loop in Rust, and train a `304M`-parameter language model completely from random weights on a single RTX 5090.

---

## What We Built

### 1. Native Rust + CUDA Inference & PoE2 Knowledge Engine
- **Custom CUDA Inference (`crates/poe2-cuda`, `crates/poe2-engine`):** Loads standard GGUF v2/v3 quantized models (`Llama`, `Qwen2`, `Qwen3`, `Qwen3-Embedding`, and hybrid **`Qwen3.5-9B`** Gated DeltaNet + Full Attention) using native `sm_120` CUBIN compilation, batched cuBLAS prefill (`554.6 tok/s`), and 8-warp decode (`27.5 tok/s` on 9B, `170+ tok/s` on 304M).
- **Patch-Versioned PoE2 Data (`crates/poe2-ingest`, `crates/poe2-kb`):**
  - Read-only `Content.ggpk` extractor: **112** official English `.datc64` tables (`320,536` rows) + **`21,639`** `.csd` stat description templates (`849` files).
  - `poe2wiki.net` (`6,200` pages: `4,607` full articles + `545` Uniques + `1,048` Gems) + `poe2db.tw` (`63` modifier pools = `21,865` mods + `60` item catalogs = `10,653` items) + official PoE2 Passive Tree (`5,443` nodes, `12,904` directed edges).
  - Hybrid Search: Persistent Tantivy BM25 + GPU dense vector embeddings (`Qwen3-Embedding-0.6B`) fused via Reciprocal Rank Fusion (`43,787` indexed chunks).
- **Multi-Hop Tools & Eval (`crates/poe2-runtime`, `crates/poe2-eval`):**
  - 5 exact tools: `hybrid_search`, `lookup_game_row`, `search_passives`, `passive_path` (exact BFS shortest path), and `poe2_calc` (PoE2 `10x` Armour formula, non-double-dipping Damage Conversion, Increased/More/Crit math).
  - Automated two-tier benchmark (`--suite core` = `13` cases, `--suite full` = `140` zero-leak cases across 9 categories including PoE1-vs-PoE2 traps, held-out Uniques/Gems/Passives, tool math/paths, and multi-turn follow-ups).

### 2. Native Rust + CUDA From-Scratch Training Engine
- **Training Stack (`kernels/backward.cu`, `crates/poe2-engine/src/train.rs`, `sft.rs`, `grpo.rs`):**
  - Pure-Rust 32,768-vocab byte-level BPE trainer & pure-Rust Parquet streaming (`FineWeb-Edu`).
  - Tiled FlashAttention-2 (`head_dim=64`), native Blackwell **FP8 (`E4M3`) `cublasLt`** GEMMs, fused `amax` & single-pass dual-quantize epilogues, full micro-batch **CUDA Graph capture/replay** (`1.16e-10` numerical parity), and **Cut Cross-Entropy (`CCE`)** (-82% to -93% LM-head VRAM).
  - **Muon (Polar Express) + Cautious Weight Decay + WSD** schedule, **QK-Norm + Value Residuals**, `--rope-theta` long-context scaling (`512 → 1024 → 4096`), assistant-masked SFT, native GGUF v3 export, and **DeepSeek-R1 style GRPO + RLVR**.
  - Verified by `48 / 48` GPU gradient/kernel checks (`poe2-cli train-check`) and `33 / 33` Rust unit tests.
- **From-Scratch Model Trained (`poe2-medium-350m-4k-grpo`, `304.14M` params):**
  - Pretrained from random weights on **`1.05B` tokens** (`80%` FineWeb-Edu / `20%` PoE2) across `T=512` (peaking at **`42,834 tok/s`**), `T=1024`, and **`T=4096`** (`rope_theta = 100,000`, reaching **`mixed_val ppl = 15.14`** and **`poe2_val ppl = 4.21`**).
  - Fine-tuned with `T=2048` SFT (`17,140` zero-leak PoE2 examples) + `80`-step GRPO + RLVR (`960` live multi-hop rollouts, `ema_reward = 0.844`).

### Verified Benchmark Results (`poe2-eval`, `0` PoE1 Traps on Both!)

| Model | `--suite core` (13) | `--suite full` (140) | `ToolCalling` (30) | `ExactLookup` (50) | `Mechanics` (8) | `MultiTurn` (8) |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-9B` (Track A)** | **13 / 13 (100%)** | **102 / 140 (72.9%)** | 22 / 30 (73.3%) | 34 / 50 (68.0%) | **8 / 8 (100%)** | **7 / 8 (87.5%)** |
| **`poe2-medium-350m-4k-grpo` (304M from scratch)** | 7 / 13 (53.8%) | 77 / 140 (55.0%) | **26 / 30 (86.7%)** | 32 / 50 (64.0%) | 3 / 8 (37.5%) | 1 / 8 (12.5%) |

*(On strictly held-out tool calling, our from-scratch `304M` model actually scored **15/15 (100%)** on Passive Tree BFS paths and **5/5 (100%)** on Armour `10x` math — beating `Qwen3.5-9B` on `ToolCalling`!)*

---

## Why the From-Scratch `304M` Model Failed in Real Chat (Lessons Learned)

Even though the custom Rust + CUDA engine worked great and the `304M` model nailed structured lookups and tool benchmarks, **testing it in normal free-form chat showed clearly that it is not ready as a real PoE2 assistant**:

1. **Pretraining Scale (`1.05B` vs Trillions of Tokens):**
   Real small chat models that understand casual human phrasing (*SmolLM2-360M*, *Llama-3.2-1B*, *Qwen3*) are pretrained on **4 to 36 trillion tokens** — roughly **4,000× to 34,000× more data** than we trained on a single home GPU. At `1.05B` tokens from random weights, the model learned grammar and memorized patterns, not general conversational reasoning. Casual questions like *"which league mechanics exist?"* or *"which three main defense stats are in the game?"* caused hallucinations.
2. **Stiff Synthetic SFT Templates & Tool Reflex:**
   Our rule-based SFT generator (`sft_gen.rs`) produced repetitive question phrasings and a high ratio of tool-calling trajectories. Whenever a human asked an unexpected casual question, the `304M` model fell back on its strongest SFT habit: calling `passive_path` with nonsense words or emitting broken JSON.
3. **Fast-Changing Game Patches (New League Every 3–4 Months):**
   Path of Exile 2 rebalances skills, items, and league mechanics every few months. Trying to store exact damage numbers inside model weights is slow and quickly becomes outdated. For a living game, **patch numbers belong in the database + tools** (~5–10 minutes to refresh on patch day), while **the LLM weights should come from strong general language/reasoning pretraining** (either Track A `Qwen3.5-9B` or fine-tuning a pretrained `1B–4B` open model inside our engine).

---

## Note on Model Weights & Game Data

Trained model weights (`checkpoints/*.gguf`, `*.bin`) and extracted game/wiki corpora (`data/`) are **not committed to this repository** because they are large (`580 MB`–`7.4 GB` per file) and contain extracted game data. You can download/host GGUF weights separately (e.g., Google Drive or Hugging Face) or rebuild the local PoE2 knowledge base and models directly using the commands below.

---

## Workspace Layout

- `crates/poe2-cuda` — CUDA 13 runtime, `sm_120` NVRTC CUBIN compiler, cuBLAS & Blackwell FP8 `cublasLt`.
- `crates/poe2-engine` — GGUF inference, native BPE trainer, FP8/BF16/CUDA-Graph/CCE/Muon/WSD trainer, SFT, GGUF v3 writer.
- `crates/poe2-ingest` — Local `Content.ggpk` (`.datc64` + `.csd`), Passive Tree, `poe2wiki.net`, `poe2db.tw`, and `FineWeb-Edu` ingestors.
- `crates/poe2-kb` — SQLite + FTS5 + Passive Tree BFS graph + Tantivy BM25 + GPU vector embeddings.
- `crates/poe2-runtime` — Multi-hop RAG & tool router (`agent.rs`), PoE2 calculators (`calc.rs`), SFT builder (`sft_gen.rs`), and GRPO + RLVR (`grpo.rs`).
- `crates/poe2-eval` — `core` (13) and `full` (140) automated PoE2 accuracy, trap, tool, and multi-turn benchmarks.
- `crates/poe2-cli` — Unified CLI and interactive multi-turn chat REPL.

---

## Quick Start (Windows + NVIDIA GPU + CUDA 13 + Rust)

```powershell
# Build release binary & run unit tests
cargo test --workspace
cargo build --release --bin poe2-cli

# Verify CUDA kernels (basic, inference, and all 48 training/autograd checks)
.\target\release\poe2-cli.exe gpu-check
.\target\release\poe2-cli.exe engine-check
.\target\release\poe2-cli.exe train-check

# Build local PoE2 knowledge base (requires local PoE2 install for ggpk)
.\target\release\poe2-cli.exe ingest ggpk
.\target\release\poe2-cli.exe ingest tree
.\target\release\poe2-cli.exe ingest wiki
.\target\release\poe2-cli.exe ingest poe2db
.\target\release\poe2-cli.exe index --embed-model checkpoints\Qwen3-Embedding-0.6B-Q8_0.gguf --max-embed 60000

# Interactive PoE2 Chat (Track A — Qwen3.5-9B + Hybrid RAG + Tools)
.\target\release\poe2-cli.exe chat --tools --no-think

# Run the 140-case zero-leak PoE2 benchmark
.\target\release\poe2-cli.exe eval --suite full --quiet-pass --model checkpoints\Qwen3.5-9B-Q4_K_M.gguf --embed-model checkpoints\Qwen3-Embedding-0.6B-Q8_0.gguf --max-seq 4096 --tools --no-think
```
