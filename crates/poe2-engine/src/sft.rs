//! Supervised Fine-Tuning (SFT) JSONL loader with exact assistant-only `-100` loss masking.
//!
//! Uses the exact Llama-3 chat template emitted by `Tokenizer::format_chat_prompt_ex` for
//! `ModelArch::Llama` so models fine-tuned here run natively inside `poe2-cli chat` and `poe2-cli eval`.
//!
//! Format of each `.jsonl` line:
//! ```json
//! {
//!   "system": "You are an accurate Path of Exile 2 expert assistant...",
//!   "turns": [
//!     {"role": "user", "content": "..."},
//!     {"role": "assistant", "content": "..."}
//!   ]
//! }
//! ```

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::tokenizer::Tokenizer;

pub const IGNORE_INDEX: i32 = -100;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SftTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SftExample {
    pub system: String,
    pub turns: Vec<SftTurn>,
    #[serde(default)]
    pub category: String,
}

/// Pre-tokenized SFT sample ready for causal LM training with assistant-only target masking.
#[derive(Debug, Clone)]
pub struct EncodedSftSample {
    pub input_ids: Vec<i32>,
    /// Shifted next-token targets (`IGNORE_INDEX = -100` on system, user, headers, and padding).
    pub target_ids: Vec<i32>,
    pub supervised_tokens: usize,
}

/// Tokenizes a single `SftExample` into Llama-3 chat format and masks all non-assistant tokens
/// with `IGNORE_INDEX (-100)`. Only assistant response tokens + their closing `<|eot_id|>` contribute to loss.
pub fn encode_sft_example(
    tok: &Tokenizer,
    ex: &SftExample,
    max_seq_len: usize,
) -> Result<Option<EncodedSftSample>> {
    let bos = tok.bos_token_id.unwrap_or(0);
    let eot = *tok
        .token_to_id
        .get("<|eot_id|>")
        .or(tok.eos_token_id.as_ref())
        .unwrap_or(&4);
    let pad = *tok.token_to_id.get("<|pad|>").unwrap_or(&5);

    let mut seq: Vec<u32> = Vec::with_capacity(max_seq_len + 1);
    let mut is_supervised: Vec<bool> = Vec::with_capacity(max_seq_len + 1);

    let push_unsupervised = |seq: &mut Vec<u32>, sup: &mut Vec<bool>, ids: &[u32]| {
        seq.extend_from_slice(ids);
        sup.resize(seq.len(), false);
    };
    let push_supervised = |seq: &mut Vec<u32>, sup: &mut Vec<bool>, ids: &[u32]| {
        seq.extend_from_slice(ids);
        sup.resize(seq.len(), true);
    };

    // <|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>
    seq.push(bos);
    is_supervised.push(false);
    let sys_block = format!(
        "<|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>",
        ex.system
    );
    push_unsupervised(&mut seq, &mut is_supervised, &tok.encode(&sys_block, false));

    for turn in &ex.turns {
        let header = format!("<|start_header_id|>{}<|end_header_id|>\n\n", turn.role);
        push_unsupervised(&mut seq, &mut is_supervised, &tok.encode(&header, false));

        let body_ids = tok.encode(&turn.content, false);
        if turn.role.eq_ignore_ascii_case("assistant") {
            push_supervised(&mut seq, &mut is_supervised, &body_ids);
            push_supervised(&mut seq, &mut is_supervised, &[eot]);
        } else {
            push_unsupervised(&mut seq, &mut is_supervised, &body_ids);
            push_unsupervised(&mut seq, &mut is_supervised, &[eot]);
        }
    }

    // Truncate to max_seq_len + 1 so shifted (input, target) pairs have exact length `max_seq_len`
    if seq.len() > max_seq_len + 1 {
        seq.truncate(max_seq_len + 1);
        is_supervised.truncate(max_seq_len + 1);
    }
    if seq.len() < 2 {
        return Ok(None);
    }

    let mut input_ids = vec![pad as i32; max_seq_len];
    let mut target_ids = vec![IGNORE_INDEX; max_seq_len];
    let mut supervised_tokens = 0usize;

    let valid_pairs = (seq.len() - 1).min(max_seq_len);
    for t in 0..valid_pairs {
        input_ids[t] = seq[t] as i32;
        if is_supervised[t + 1] {
            target_ids[t] = seq[t + 1] as i32;
            supervised_tokens += 1;
        }
    }

    if supervised_tokens == 0 {
        return Ok(None);
    }

    Ok(Some(EncodedSftSample {
        input_ids,
        target_ids,
        supervised_tokens,
    }))
}

pub struct SftDataset {
    pub seq_len: usize,
    pub train: Vec<EncodedSftSample>,
    pub val: Vec<EncodedSftSample>,
    pub skipped_long_or_empty: usize,
}

impl SftDataset {
    pub fn load_jsonl(
        path: impl AsRef<Path>,
        tok: &Tokenizer,
        seq_len: usize,
        val_ratio: f64,
        seed: u64,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open SFT JSONL {}", path.display()))?;
        let reader = BufReader::new(file);

        let mut samples = Vec::new();
        let mut skipped = 0usize;
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let ex: SftExample = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "Invalid SFT JSONL at {}:{}",
                    path.display(),
                    line_no + 1
                )
            })?;
            match encode_sft_example(tok, &ex, seq_len)? {
                Some(s) => samples.push(s),
                None => skipped += 1,
            }
        }

        if samples.is_empty() {
            bail!("No valid SFT examples loaded from {}", path.display());
        }

        // Deterministic shuffle before train/val split
        let mut rng = seed.max(0x9E37_79B9_7F4A_7C15);
        for i in (1..samples.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            samples.swap(i, j);
        }

        let val_cnt = ((samples.len() as f64 * val_ratio.clamp(0.01, 0.3)).round() as usize)
            .max(1)
            .min(samples.len().saturating_sub(1).max(1));
        let val = samples.split_off(samples.len() - val_cnt);

        Ok(Self {
            seq_len,
            train: samples,
            val,
            skipped_long_or_empty: skipped,
        })
    }

    pub fn build_batch(
        samples: &[EncodedSftSample],
        indices: &[usize],
        seq_len: usize,
    ) -> (Vec<i32>, Vec<i32>) {
        let mut inputs = Vec::with_capacity(indices.len() * seq_len);
        let mut targets = Vec::with_capacity(indices.len() * seq_len);
        for &idx in indices {
            let s = &samples[idx % samples.len()];
            inputs.extend_from_slice(&s.input_ids);
            targets.extend_from_slice(&s.target_ids);
        }
        (inputs, targets)
    }

    pub fn shuffled_order(len: usize, rng: &mut u64) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..len).collect();
        for i in (1..idx.len()).rev() {
            let j = (next_u64(rng) as usize) % (i + 1);
            idx.swap(i, j);
        }
        idx
    }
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
    use crate::bpe_train::train_byte_bpe;

    #[test]
    fn sft_masks_system_and_user_and_supervises_only_assistant() -> Result<()> {
        let (bpe, _) = train_byte_bpe(
            ["Path of Exile 2 uses Spirit for permanent buffs and minions."],
            512,
            2,
        )?;
        let tok = bpe.to_tokenizer();

        let ex = SftExample {
            system: "Be accurate about PoE2.".into(),
            turns: vec![
                SftTurn {
                    role: "user".into(),
                    content: "What reserves permanent buffs in PoE2?".into(),
                },
                SftTurn {
                    role: "assistant".into(),
                    content: "Spirit reserves permanent buffs.".into(),
                },
            ],
            category: "test".into(),
        };

        let sample = encode_sft_example(&tok, &ex, 128)?.expect("valid SFT sample");
        assert_eq!(sample.input_ids.len(), 128);
        assert_eq!(sample.target_ids.len(), 128);

        // Collect all supervised target token IDs and verify they decode to EXACTLY the assistant turn + <|eot_id|>
        let sup_ids: Vec<u32> = sample
            .target_ids
            .iter()
            .filter(|&&t| t != IGNORE_INDEX)
            .map(|&t| t as u32)
            .collect();
        assert_eq!(sup_ids.len(), sample.supervised_tokens);
        assert_eq!(*sup_ids.last().unwrap(), bpe.eot_token_id);
        assert_eq!(
            tok.decode(&sup_ids, true),
            "Spirit reserves permanent buffs."
        );
        // Verify prompt tokens before assistant content are all masked (-100)
        assert_eq!(sample.target_ids[0], IGNORE_INDEX);
        assert_eq!(sample.target_ids[1], IGNORE_INDEX);
        Ok(())
    }
}
