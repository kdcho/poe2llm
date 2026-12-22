//! Memory-mapped binary token shards (`POE2TOK1`), pure-Rust Parquet streaming for FineWeb-Edu,
//! and mixed-domain (~80% FineWeb-Edu / ~20% PoE2) pretraining corpus builder.
//!
//! Format (`POE2TOK1`):
//! - 8 bytes magic `b"POE2TOK1"`
//! - 4 bytes `vocab_size: u32` (LE)
//! - 8 bytes `num_tokens: u64` (LE)
//! - `num_tokens * 4` bytes of `u32` token IDs (LE)

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use parquet::schema::types::Type;
use serde_json::Value;

use crate::tokenizer::Tokenizer;

const SHARD_MAGIC: &[u8; 8] = b"POE2TOK1";
const HEADER_BYTES: usize = 20;

enum TokenStorage {
    Owned(Vec<u32>),
    Mmap { mmap: Mmap, len: usize },
}

/// Memory-mapped or in-memory `u32` token stream supporting multi-billion-token shards
/// (e.g. 2.5B tokens = 10 GB on disk) with near-zero host RAM overhead.
pub struct TokenShard {
    pub vocab_size: u32,
    storage: TokenStorage,
}

impl TokenShard {
    pub fn from_vec(vocab_size: u32, tokens: Vec<u32>) -> Self {
        Self {
            vocab_size,
            storage: TokenStorage::Owned(tokens),
        }
    }

    pub fn len(&self) -> usize {
        match &self.storage {
            TokenStorage::Owned(v) => v.len(),
            TokenStorage::Mmap { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        match &self.storage {
            TokenStorage::Owned(v) => v[idx],
            TokenStorage::Mmap { mmap, .. } => {
                let off = HEADER_BYTES + idx * 4;
                u32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]])
            }
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut writer = TokenShardWriter::create(path, self.vocab_size)?;
        match &self.storage {
            TokenStorage::Owned(v) => writer.write_tokens(v)?,
            TokenStorage::Mmap { mmap, len } => {
                let end = HEADER_BYTES + len * 4;
                writer.write_raw_u32_bytes(&mmap[HEADER_BYTES..end], *len as u64)?;
            }
        }
        writer.finish()?;
        Ok(())
    }

    /// Memory-maps a `POE2TOK1` token shard directly from disk (instant load even for 10+ GB shards).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open token shard {}", path.display()))?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < HEADER_BYTES {
            bail!(
                "Token shard {} too small ({file_len} bytes)",
                path.display()
            );
        }
        // Safety: shard files are immutable once written via `TokenShardWriter::finish`.
        let mmap = unsafe {
            Mmap::map(&file)
                .with_context(|| format!("Failed to mmap token shard {}", path.display()))?
        };
        if &mmap[..8] != SHARD_MAGIC {
            bail!("Invalid token shard magic in {}", path.display());
        }
        let vocab_size = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]);
        let count = u64::from_le_bytes([
            mmap[12], mmap[13], mmap[14], mmap[15], mmap[16], mmap[17], mmap[18], mmap[19],
        ]) as usize;

        let expected_bytes = HEADER_BYTES + count * 4;
        if file_len < expected_bytes {
            bail!(
                "Truncated token shard {}: expected {expected_bytes} bytes for {count} tokens, found {file_len}",
                path.display()
            );
        }

        Ok(Self {
            vocab_size,
            storage: TokenStorage::Mmap { mmap, len: count },
        })
    }

    /// Samples a random batch of `[batch_size, seq_len]` input and shifted target token IDs.
    pub fn sample_batch(
        &self,
        rng_state: &mut u64,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let total = self.len();
        if total <= seq_len + 1 {
            bail!("Token shard too short ({total} tokens) for seq_len={seq_len}");
        }
        let max_start = total - seq_len - 1;
        let mut inputs = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size * seq_len);
        for _ in 0..batch_size {
            let start = (next_u64(rng_state) as usize) % max_start;
            for t in 0..seq_len {
                inputs.push(self.get(start + t) as i32);
                targets.push(self.get(start + t + 1) as i32);
            }
        }
        Ok((inputs, targets))
    }

    /// Returns deterministic validation batches spread evenly across the full shard.
    pub fn eval_batches(
        &self,
        batch_size: usize,
        seq_len: usize,
        max_batches: usize,
    ) -> Vec<(Vec<i32>, Vec<i32>)> {
        let total = self.len();
        let stride = batch_size * seq_len;
        if max_batches == 0 || total <= stride + 1 {
            return Vec::new();
        }
        let available = (total - 1) / stride;
        let count = available.min(max_batches);
        let max_start = total - stride - 1;
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            let pos = if count <= 1 {
                0
            } else {
                (k * max_start) / (count - 1)
            };
            let mut inputs = Vec::with_capacity(stride);
            let mut targets = Vec::with_capacity(stride);
            for b in 0..batch_size {
                let s = pos + b * seq_len;
                for t in 0..seq_len {
                    inputs.push(self.get(s + t) as i32);
                    targets.push(self.get(s + t + 1) as i32);
                }
            }
            out.push((inputs, targets));
        }
        out
    }
}

/// Deterministic shuffled non-repeating epoch sampler over fixed `seq_len` blocks of a `TokenShard`.
///
/// Unlike random sampling with replacement (which skips ~37% of unique tokens in 1 epoch),
/// `ShardEpochSampler` visits **100% of unique blocks** in a random permutation before starting
/// the next epoch (with a fresh phase offset `0..seq_len` so chunk boundaries also vary across epochs).
pub struct ShardEpochSampler {
    seq_len: usize,
    total_tokens: usize,
    num_blocks: usize,
    order: Vec<u32>,
    cursor: usize,
    epoch: u64,
    phase_offset: usize,
    rng: u64,
}

impl ShardEpochSampler {
    pub fn new(shard: &TokenShard, seq_len: usize, seed: u64) -> Result<Self> {
        let total_tokens = shard.len();
        if seq_len == 0 || total_tokens <= seq_len + 1 {
            bail!(
                "Token shard too short ({total_tokens} tokens) for seq_len={seq_len}"
            );
        }
        // Leave room for `phase_offset` in `0..seq_len` across epochs when shard has >= 2 blocks
        let usable = if total_tokens > 2 * seq_len + 1 {
            total_tokens - seq_len - 1
        } else {
            total_tokens - 1
        };
        let num_blocks = (usable / seq_len).max(1);
        let mut s = Self {
            seq_len,
            total_tokens,
            num_blocks,
            order: (0..num_blocks as u32).collect(),
            cursor: 0,
            epoch: 0,
            phase_offset: 0,
            rng: seed.max(0x9E37_79B9_7F4A_7C15),
        };
        s.shuffle_epoch();
        Ok(s)
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Fast-forwards by `num_sequences` sequences (e.g., when resuming from an earlier checkpoint
    /// so we immediately continue on unseen blocks instead of re-reading epoch 0 from the start).
    pub fn advance(&mut self, mut num_sequences: usize) {
        while num_sequences > 0 {
            let rem = self.num_blocks.saturating_sub(self.cursor);
            if num_sequences < rem {
                self.cursor += num_sequences;
                break;
            }
            num_sequences -= rem;
            self.epoch += 1;
            self.shuffle_epoch();
        }
    }

    fn shuffle_epoch(&mut self) {
        self.cursor = 0;
        let max_phase = self
            .total_tokens
            .saturating_sub(self.num_blocks * self.seq_len + 1);
        self.phase_offset = if max_phase > 0 {
            (next_u64(&mut self.rng) as usize) % (max_phase + 1)
        } else {
            0
        };
        for i in (1..self.order.len()).rev() {
            let j = (next_u64(&mut self.rng) as usize) % (i + 1);
            self.order.swap(i, j);
        }
    }

    /// Draws the next non-repeating batch of `[batch_size, seq_len]` input/target pairs.
    pub fn next_batch(
        &mut self,
        shard: &TokenShard,
        batch_size: usize,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let mut inputs = Vec::with_capacity(batch_size * self.seq_len);
        let mut targets = Vec::with_capacity(batch_size * self.seq_len);
        let max_start = shard.len() - self.seq_len - 1;
        for _ in 0..batch_size {
            if self.cursor >= self.num_blocks {
                self.epoch += 1;
                self.shuffle_epoch();
            }
            let block_idx = self.order[self.cursor] as usize;
            self.cursor += 1;
            let start = (self.phase_offset + block_idx * self.seq_len).min(max_start);
            for t in 0..self.seq_len {
                inputs.push(shard.get(start + t) as i32);
                targets.push(shard.get(start + t + 1) as i32);
            }
        }
        Ok((inputs, targets))
    }
}

/// Streaming writer for multi-gigabyte `POE2TOK1` binary token shards.
pub struct TokenShardWriter {
    writer: BufWriter<File>,
    pub count: u64,
}

impl TokenShardWriter {
    pub fn create(path: impl AsRef<Path>, vocab_size: u32) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("Failed to create token shard {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(8 << 20, file);
        writer.write_all(SHARD_MAGIC)?;
        writer.write_all(&vocab_size.to_le_bytes())?;
        writer.write_all(&0u64.to_le_bytes())?; // patched in `finish()`
        Ok(Self { writer, count: 0 })
    }

    pub fn write_tokens(&mut self, ids: &[u32]) -> Result<()> {
        for &id in ids {
            self.writer.write_all(&id.to_le_bytes())?;
        }
        self.count += ids.len() as u64;
        Ok(())
    }

    fn write_raw_u32_bytes(&mut self, bytes: &[u8], n_tokens: u64) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.count += n_tokens;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.writer.flush()?;
        let mut file = self.writer.into_inner()?;
        file.seek(SeekFrom::Start(12))?;
        file.write_all(&self.count.to_le_bytes())?;
        file.flush()?;
        Ok(self.count)
    }
}

/// Streams only the `"text"` column from a Parquet file (e.g. FineWeb-Edu `000_00000.parquet`),
/// invoking `cb(text)` for each document until `max_docs` is reached or `cb` returns `false`.
pub fn stream_parquet_texts(
    path: impl AsRef<Path>,
    max_docs: Option<usize>,
    mut cb: impl FnMut(&str) -> Result<bool>,
) -> Result<usize> {
    let path = path.as_ref();
    let file = File::open(path)
        .with_context(|| format!("Failed to open Parquet file {}", path.display()))?;
    let reader = SerializedFileReader::new(file)
        .with_context(|| format!("Failed to parse Parquet metadata in {}", path.display()))?;

    let schema = reader.metadata().file_metadata().schema_descr().root_schema();
    let text_field = schema
        .get_fields()
        .iter()
        .find(|f| f.name() == "text")
        .cloned()
        .with_context(|| format!("Parquet file {} has no `text` column", path.display()))?;

    let projection = Type::group_type_builder("schema")
        .with_fields(vec![Arc::new(text_field.as_ref().clone())])
        .build()?;

    let iter = reader.get_row_iter(Some(projection))?;
    let mut yielded = 0usize;
    for row_res in iter {
        if let Some(lim) = max_docs
            && yielded >= lim
        {
            break;
        }
        let row = row_res?;
        if let Some((_, Field::Str(s))) = row.get_column_iter().next() {
            let trimmed = s.trim();
            if trimmed.len() >= 32 {
                yielded += 1;
                if !cb(trimmed)? {
                    break;
                }
            }
        }
    }
    Ok(yielded)
}

/// Loads text documents from one or more `.jsonl` (`{"text": "..."}`) or `.txt` files.
pub fn load_corpus_documents(paths: &[impl AsRef<Path>]) -> Result<Vec<String>> {
    let mut docs = Vec::new();
    for p in paths {
        let p = p.as_ref();
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let file =
            File::open(p).with_context(|| format!("Failed to open corpus file {}", p.display()))?;
        let reader = BufReader::new(file);

        if ext == "jsonl" || ext == "ndjson" {
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed)
                    .with_context(|| format!("Invalid JSONL line in {}", p.display()))?;
                if let Some(txt) = val.get("text").and_then(Value::as_str) {
                    let t = txt.trim();
                    if !t.is_empty() {
                        docs.push(t.to_string());
                    }
                }
            }
        } else {
            let mut content = String::new();
            let mut r = reader;
            r.read_to_string(&mut content)?;
            for block in content.split("\n\n") {
                let t = block.trim();
                if !t.is_empty() {
                    docs.push(t.to_string());
                }
            }
        }
    }
    Ok(docs)
}

#[derive(Debug, Clone)]
pub struct TokenizeReport {
    pub total_docs: usize,
    pub train_docs: usize,
    pub val_docs: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
}

/// Shuffles documents deterministically, splits into train/val shards, and packs into `POE2TOK1` binary shards.
pub fn tokenize_documents_to_shards(
    mut docs: Vec<String>,
    tokenizer: &Tokenizer,
    val_ratio: f64,
    seed: u64,
    train_out: impl AsRef<Path>,
    val_out: impl AsRef<Path>,
) -> Result<TokenizeReport> {
    let total_docs = docs.len();
    if total_docs == 0 {
        bail!("No corpus documents found to tokenize");
    }

    let mut rng = seed.max(0x9E37_79B9_7F4A_7C15);
    for i in (1..docs.len()).rev() {
        let j = (next_u64(&mut rng) as usize) % (i + 1);
        docs.swap(i, j);
    }

    let val_docs = ((total_docs as f64 * val_ratio.clamp(0.01, 0.5)).round() as usize)
        .max(1)
        .min(total_docs.saturating_sub(1).max(1));
    let train_docs = total_docs - val_docs;

    let eos = tokenizer.eos_token_id.unwrap_or(1);
    let vocab_size = tokenizer.vocab.len() as u32;

    let mut tw = TokenShardWriter::create(train_out, vocab_size)?;
    for doc in &docs[..train_docs] {
        let mut ids = tokenizer.encode(doc, false);
        ids.push(eos);
        tw.write_tokens(&ids)?;
    }
    let train_tokens = tw.finish()? as usize;

    let mut vw = TokenShardWriter::create(val_out, vocab_size)?;
    for doc in &docs[train_docs..] {
        let mut ids = tokenizer.encode(doc, false);
        ids.push(eos);
        vw.write_tokens(&ids)?;
    }
    let val_tokens = vw.finish()? as usize;

    Ok(TokenizeReport {
        total_docs,
        train_docs,
        val_docs,
        train_tokens,
        val_tokens,
    })
}

#[derive(Debug, Clone)]
pub struct MixedShardReport {
    pub general_train_tokens: u64,
    pub poe2_train_tokens: u64,
    pub total_train_tokens: u64,
    pub mixed_val_tokens: u64,
    pub poe2_val_tokens: u64,
    pub poe2_unique_train_tokens: usize,
    pub elapsed_secs: f64,
}

/// Streams FineWeb-Edu Parquet shards and interleaves them with upsampled PoE2 KB documents
/// at `poe2_ratio` (e.g. `0.20` -> ~80% FineWeb-Edu + ~20% PoE2) directly into memory-mapped
/// `POE2TOK1` binary shards (`mixed_train.bin`, `mixed_val.bin`, `poe2_val.bin`).
#[allow(clippy::too_many_arguments)]
pub fn build_mixed_pretraining_shards(
    poe2_jsonl: impl AsRef<Path>,
    fineweb_parquets: &[impl AsRef<Path>],
    tokenizer: &Tokenizer,
    target_total_tokens: u64,
    poe2_ratio: f64,
    val_general_tokens: u64,
    seed: u64,
    train_out: impl AsRef<Path>,
    mixed_val_out: impl AsRef<Path>,
    poe2_val_out: impl AsRef<Path>,
) -> Result<MixedShardReport> {
    let t0 = Instant::now();
    let eos = tokenizer.eos_token_id.unwrap_or(1);
    let vocab_size = tokenizer.vocab.len() as u32;
    let ratio = poe2_ratio.clamp(0.01, 0.95);
    let target_poe2_tokens = ((target_total_tokens as f64) * ratio) as u64;
    let target_gen_tokens = target_total_tokens.saturating_sub(target_poe2_tokens);

    // 1. Load, shuffle, and split PoE2 documents (95% train / 5% pure PoE2 val)
    let mut poe2_docs = load_corpus_documents(&[poe2_jsonl])?;
    if poe2_docs.is_empty() {
        bail!("PoE2 corpus JSONL is empty");
    }
    let mut rng = seed.max(0x9E37_79B9_7F4A_7C15);
    for i in (1..poe2_docs.len()).rev() {
        let j = (next_u64(&mut rng) as usize) % (i + 1);
        poe2_docs.swap(i, j);
    }
    let poe2_val_count = ((poe2_docs.len() as f64 * 0.05).round() as usize)
        .max(1)
        .min(poe2_docs.len().saturating_sub(1).max(1));
    let poe2_train_count = poe2_docs.len() - poe2_val_count;

    // Pre-tokenize PoE2 train docs ONCE into compact Vec<Vec<u32>> (~25-40 MB) for ultra-fast interleaving
    tracing::info!(
        "Pre-tokenizing {} PoE2 train + {} PoE2 val documents...",
        poe2_train_count,
        poe2_val_count
    );
    let mut poe2_train_tokenized: Vec<Vec<u32>> = Vec::with_capacity(poe2_train_count);
    let mut poe2_unique_train_tokens = 0usize;
    for doc in &poe2_docs[..poe2_train_count] {
        let mut ids = tokenizer.encode(doc, false);
        ids.push(eos);
        poe2_unique_train_tokens += ids.len();
        poe2_train_tokenized.push(ids);
    }

    let mut poe2_val_writer = TokenShardWriter::create(poe2_val_out, vocab_size)?;
    let mut mixed_val_writer = TokenShardWriter::create(mixed_val_out, vocab_size)?;
    for doc in &poe2_docs[poe2_train_count..] {
        let mut ids = tokenizer.encode(doc, false);
        ids.push(eos);
        poe2_val_writer.write_tokens(&ids)?;
        mixed_val_writer.write_tokens(&ids)?;
    }
    let poe2_val_tokens = poe2_val_writer.finish()?;
    drop(poe2_docs);

    // 2. Stream FineWeb-Edu Parquet shards and interleave with PoE2 at exact `poe2_ratio`
    let mut train_writer = TokenShardWriter::create(train_out, vocab_size)?;
    let mut gen_train_toks = 0u64;
    let mut poe2_train_toks = 0u64;
    let mut gen_val_toks = 0u64;
    let mut poe2_cursor = 0usize;
    let mut last_log = Instant::now();

    for pq_path in fineweb_parquets {
        if gen_train_toks >= target_gen_tokens && gen_val_toks >= val_general_tokens {
            break;
        }
        let pq_ref = pq_path.as_ref();
        tracing::info!("Streaming FineWeb-Edu Parquet: {}", pq_ref.display());
        stream_parquet_texts(pq_ref, None, |text| {
            let mut ids = tokenizer.encode(text, false);
            ids.push(eos);

            // First fill held-out general validation slice (guaranteed disjoint from training docs!)
            if gen_val_toks < val_general_tokens {
                mixed_val_writer.write_tokens(&ids)?;
                gen_val_toks += ids.len() as u64;
                return Ok(true);
            }

            if gen_train_toks >= target_gen_tokens {
                return Ok(false);
            }

            train_writer.write_tokens(&ids)?;
            gen_train_toks += ids.len() as u64;

            // Interleave PoE2 documents whenever PoE2 share lags behind target `poe2_ratio`
            let desired_poe2 = ((gen_train_toks as f64) * (ratio / (1.0 - ratio))) as u64;
            while poe2_train_toks < desired_poe2 && poe2_train_toks < target_poe2_tokens {
                let doc_ids = &poe2_train_tokenized[poe2_cursor];
                train_writer.write_tokens(doc_ids)?;
                poe2_train_toks += doc_ids.len() as u64;
                poe2_cursor += 1;
                if poe2_cursor >= poe2_train_tokenized.len() {
                    poe2_cursor = 0;
                    // Re-shuffle PoE2 order on each epoch wrap
                    for i in (1..poe2_train_tokenized.len()).rev() {
                        let j = (next_u64(&mut rng) as usize) % (i + 1);
                        poe2_train_tokenized.swap(i, j);
                    }
                }
            }

            if last_log.elapsed().as_secs_f64() >= 5.0 {
                let tot = gen_train_toks + poe2_train_toks;
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                tracing::info!(
                    "  tokenized {:.2}M / {:.2}M tok (gen={:.2}M, poe2={:.2}M) @ {:.2}M tok/s",
                    tot as f64 / 1e6,
                    target_total_tokens as f64 / 1e6,
                    gen_train_toks as f64 / 1e6,
                    poe2_train_toks as f64 / 1e6,
                    (tot as f64 / 1e6) / dt
                );
                last_log = Instant::now();
            }

            Ok(gen_train_toks < target_gen_tokens)
        })?;
    }

    let total_train_tokens = train_writer.finish()?;
    let mixed_val_tokens = mixed_val_writer.finish()?;

    Ok(MixedShardReport {
        general_train_tokens: gen_train_toks,
        poe2_train_tokens: poe2_train_toks,
        total_train_tokens,
        mixed_val_tokens,
        poe2_val_tokens,
        poe2_unique_train_tokens,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn epoch_sampler_visits_every_block_exactly_once_per_epoch() {
        // 100 tokens -> at seq_len=8, usable=91 -> 11 unique non-overlapping blocks
        let tokens: Vec<u32> = (0..100).collect();
        let shard = TokenShard::from_vec(256, tokens);
        let mut sampler = ShardEpochSampler::new(&shard, 8, 12345).unwrap();
        let nb = sampler.num_blocks();
        assert_eq!(nb, 11);

        let mut seen_starts = HashSet::new();
        for _ in 0..nb {
            let (inp, tgt) = sampler.next_batch(&shard, 1).unwrap();
            assert_eq!(inp.len(), 8);
            assert_eq!(tgt.len(), 8);
            for t in 0..8 {
                assert_eq!(tgt[t], inp[t] + 1);
            }
            assert!(seen_starts.insert(inp[0]), "duplicate block in same epoch");
        }
        assert_eq!(seen_starts.len(), nb);
        assert_eq!(sampler.epoch(), 0);

        // Next draw cleanly advances into epoch 1
        let _ = sampler.next_batch(&shard, 1).unwrap();
        assert_eq!(sampler.epoch(), 1);
    }
}
