//! Native pure-Rust GPT-2 byte-level BPE tokenizer trainer.
//!
//! Uses the exact same pre-tokenizer (`pretokenize_qwen_llama`) and GPT-2 byte-to-unicode
//! bijection as `Tokenizer`, producing a 100% self-contained 32,768-vocab tokenizer that
//! embeds natively into GGUF v3 files (`tokenizer.ggml.model = "gpt2"`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::tokenizer::{Tokenizer, build_gpt2_byte_maps, pretokenize_qwen_llama};

/// Standard special control tokens reserved at IDs `0..10` for Llama-3 chat + PoE2 tool calling.
pub const DEFAULT_SPECIAL_TOKENS: &[&str] = &[
    "<|begin_of_text|>",   // 0 (BOS)
    "<|end_of_text|>",     // 1 (EOS)
    "<|start_header_id|>", // 2
    "<|end_header_id|>",   // 3
    "<|eot_id|>",          // 4 (end of turn)
    "<|pad|>",             // 5
    "<tool_call>",         // 6
    "</tool_call>",        // 7
    "<tool_response>",     // 8
    "</tool_response>",    // 9
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedBpe {
    pub model_type: String,
    pub vocab: Vec<String>,
    pub merges: Vec<String>,
    /// GGUF `tokenizer.ggml.token_type`: 1 = NORMAL, 3 = CONTROL
    pub token_types: Vec<i32>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub pad_token_id: u32,
}

impl TrainedBpe {
    pub fn to_tokenizer(&self) -> Tokenizer {
        Tokenizer::from_parts(
            self.vocab.clone(),
            self.merges.clone(),
            &self.token_types,
            Some(self.bos_token_id),
            Some(self.eos_token_id),
            false,
        )
    }

    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("Failed to create tokenizer file {}", path.display()))?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self)?;
        Ok(())
    }

    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open tokenizer file {}", path.display()))?;
        let reader = BufReader::new(file);
        let tok: Self = serde_json::from_reader(reader)?;
        Ok(tok)
    }
}

#[derive(Debug, Clone)]
pub struct BpeTrainStats {
    pub vocab_size: usize,
    pub merges_learned: usize,
    pub reserved_padding_tokens: usize,
    pub unique_pretokens: usize,
    pub total_pretokens: u64,
    pub elapsed_secs: f64,
}

struct WordEntry {
    syms: Vec<u32>,
    freq: i64,
}

/// Trains a GPT-2 byte-level BPE tokenizer from an iterator of text documents up to `target_vocab_size`.
///
/// Pads any unused slots up to `target_vocab_size` (or multiple of 64) with `<|reserved_i|>`
/// control tokens so the vocabulary size is always Tensor-Core aligned (e.g. exact 32,768).
pub fn train_byte_bpe<'a>(
    docs: impl IntoIterator<Item = &'a str>,
    target_vocab_size: usize,
    min_pair_freq: u64,
) -> Result<(TrainedBpe, BpeTrainStats)> {
    let t0 = Instant::now();
    let (byte_to_char, _) = build_gpt2_byte_maps();

    let base_count = DEFAULT_SPECIAL_TOKENS.len() + 256;
    if target_vocab_size < base_count {
        bail!(
            "target_vocab_size ({target_vocab_size}) must be at least {base_count} (special + 256 bytes)"
        );
    }

    // 1. Initialize base vocabulary: 10 special tokens (0..10) + 256 single-byte GPT-2 chars (10..266)
    let mut vocab: Vec<String> = Vec::with_capacity(target_vocab_size);
    let mut token_types: Vec<i32> = Vec::with_capacity(target_vocab_size);
    for &sp in DEFAULT_SPECIAL_TOKENS {
        vocab.push(sp.to_string());
        token_types.push(3); // CONTROL
    }
    let byte_offset = DEFAULT_SPECIAL_TOKENS.len() as u32;
    for b in 0u8..=255u8 {
        vocab.push(byte_to_char[b as usize].to_string());
        token_types.push(1); // NORMAL
    }

    // 2. Pre-tokenize all documents and build unique pre-token frequency map
    let mut word_freqs: HashMap<Vec<u8>, u64> = HashMap::with_capacity(131_072);
    let mut total_pretokens = 0u64;
    for doc in docs {
        for piece in pretokenize_qwen_llama(doc) {
            if piece.is_empty() {
                continue;
            }
            total_pretokens += 1;
            let bytes = piece.as_bytes();
            if let Some(cnt) = word_freqs.get_mut(bytes) {
                *cnt += 1;
            } else {
                word_freqs.insert(bytes.to_vec(), 1);
            }
        }
    }

    let unique_pretokens = word_freqs.len();
    let mut words: Vec<WordEntry> = Vec::with_capacity(unique_pretokens);
    let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::with_capacity(262_144);
    let mut pair_to_words: HashMap<(u32, u32), HashSet<usize>> = HashMap::with_capacity(262_144);

    // Deterministic ordering of words for reproducible tie-breaking
    let mut sorted_words: Vec<(Vec<u8>, u64)> = word_freqs.into_iter().collect();
    sorted_words.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (bytes, freq_u64) in sorted_words {
        let syms: Vec<u32> = bytes.into_iter().map(|b| byte_offset + b as u32).collect();
        let freq = freq_u64 as i64;
        let w_idx = words.len();
        if syms.len() >= 2 {
            for win in syms.windows(2) {
                let pair = (win[0], win[1]);
                *pair_counts.entry(pair).or_insert(0) += freq;
                pair_to_words.entry(pair).or_default().insert(w_idx);
            }
        }
        words.push(WordEntry { syms, freq });
    }

    // 3. Build max-heap keyed by (count, Reverse(pair)) for O(log P) merge selection
    let min_freq = min_pair_freq.max(2) as i64;
    let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> = BinaryHeap::with_capacity(pair_counts.len());
    for (&pair, &cnt) in &pair_counts {
        if cnt >= min_freq {
            heap.push((cnt, Reverse(pair)));
        }
    }

    let max_merges = target_vocab_size - vocab.len();
    let mut merges: Vec<String> = Vec::with_capacity(max_merges);

    // 4. Iteratively merge highest-frequency pair with incremental inverted-index updates
    while merges.len() < max_merges {
        let best_pair = loop {
            let Some((cnt, Reverse(pair))) = heap.pop() else {
                break None;
            };
            let current = pair_counts.get(&pair).copied().unwrap_or(0);
            if current == cnt && current >= min_freq {
                break Some(pair);
            }
        };

        let Some((a, b)) = best_pair else {
            break;
        };

        let new_id = vocab.len() as u32;
        let merged_str = format!("{}{}", vocab[a as usize], vocab[b as usize]);
        merges.push(format!("{} {}", vocab[a as usize], vocab[b as usize]));
        vocab.push(merged_str);
        token_types.push(1);

        let affected = match pair_to_words.remove(&(a, b)) {
            Some(set) => set,
            None => continue,
        };
        pair_counts.remove(&(a, b));

        let mut dirty_pairs: HashSet<(u32, u32)> = HashSet::new();

        for w_idx in affected {
            let entry = &mut words[w_idx];
            let syms = &entry.syms;
            if syms.len() < 2 {
                continue;
            }
            // Quick check if (a, b) still exists in this word
            if !syms.windows(2).any(|w| w[0] == a && w[1] == b) {
                continue;
            }

            let freq = entry.freq;
            // Subtract all current pairs in this word
            for win in syms.windows(2) {
                let p = (win[0], win[1]);
                if p != (a, b) {
                    if let Some(c) = pair_counts.get_mut(&p) {
                        *c -= freq;
                        dirty_pairs.insert(p);
                    }
                }
            }

            // Replace non-overlapping (a, b) -> new_id
            let mut next_syms = Vec::with_capacity(syms.len());
            let mut i = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    next_syms.push(new_id);
                    i += 2;
                } else {
                    next_syms.push(syms[i]);
                    i += 1;
                }
            }
            entry.syms = next_syms;

            // Add all new pairs in this word
            for win in entry.syms.windows(2) {
                let p = (win[0], win[1]);
                *pair_counts.entry(p).or_insert(0) += freq;
                pair_to_words.entry(p).or_default().insert(w_idx);
                dirty_pairs.insert(p);
            }
        }

        for p in dirty_pairs {
            let cnt = pair_counts.get(&p).copied().unwrap_or(0);
            if cnt >= min_freq {
                heap.push((cnt, Reverse(p)));
            }
        }
    }

    // Pad remaining slots (if corpus exhausted pairs >= min_freq early) so vocab == target_vocab_size
    let mut reserved_padding_tokens = 0usize;
    while vocab.len() < target_vocab_size {
        vocab.push(format!("<|reserved_{reserved_padding_tokens}|>"));
        token_types.push(3);
        reserved_padding_tokens += 1;
    }

    let bpe = TrainedBpe {
        model_type: "gpt2".into(),
        vocab,
        merges,
        token_types,
        bos_token_id: 0,
        eos_token_id: 1,
        eot_token_id: 4,
        pad_token_id: 5,
    };

    let stats = BpeTrainStats {
        vocab_size: bpe.vocab.len(),
        merges_learned: bpe.merges.len(),
        reserved_padding_tokens,
        unique_pretokens,
        total_pretokens,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };

    Ok((bpe, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_trainer_roundtrips_poe2_text_and_special_tokens() -> Result<()> {
        let corpus = [
            "In Path of Exile 2, Spirit is reserved for permanent minions and persistent buffs.",
            "Chaos Inoculation sets Maximum Life to 1 and grants immunity to Chaos damage.",
            "Support gems socket directly into Skill Gems rather than Body Armour in Path of Exile 2.",
            "In Path of Exile 2, Armour physical damage mitigation uses armour / (armour + 10 * damage).",
            "Fireball explodes and releases a ring of smaller Firebolts when consuming a Fire Infusion.",
        ];
        let (trained, stats) = train_byte_bpe(corpus.iter().copied(), 512, 2)?;
        assert_eq!(stats.vocab_size, 512);
        assert!(stats.merges_learned > 20);

        let tok = trained.to_tokenizer();
        let sample = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHow does Spirit work in Path of Exile 2? 🔥<|eot_id|>";
        let ids = tok.encode(sample, false);
        assert_eq!(ids[0], trained.bos_token_id);
        assert_eq!(*ids.last().unwrap(), trained.eot_token_id);
        // Full round-trip including multi-byte UTF-8 emoji and special tokens
        let decoded_with_special = tok.decode(&ids, false);
        assert_eq!(decoded_with_special, sample);
        let decoded_clean = tok.decode(&ids, true);
        assert_eq!(decoded_clean, "user\n\nHow does Spirit work in Path of Exile 2? 🔥");
        Ok(())
    }
}
