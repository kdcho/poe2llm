//! Pure-Rust tokenizer loaded directly from GGUF embedded metadata.
//!
//! Supports GPT-2 byte-level BPE (Qwen2 / Qwen2.5 / Qwen3 / Llama-3) with exact
//! special-token splitting, lookahead-aware pre-tokenization, BPE merge ranks,
//! and streaming multi-byte UTF-8 decoding.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};

use crate::gguf::{GgufFile, MetadataValue, ModelArch};

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub model_type: String,
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub special_ids: HashSet<u32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub stop_token_ids: HashSet<u32>,
    pub add_bos_token: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_type = gguf
            .get_str("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();

        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_string_array)
            .context("GGUF missing `tokenizer.ggml.tokens`")?;

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (idx, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), idx as u32);
        }

        let mut merges = HashMap::new();
        if let Some(merge_lines) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_string_array)
        {
            merges.reserve(merge_lines.len());
            for (rank, line) in merge_lines.into_iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(MetadataValue::as_i32_array);

        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();

        if let Some(types) = &token_types {
            for (idx, &tt) in types.iter().enumerate() {
                // GGUF token types: 3 = CONTROL; only include USER_DEFINED (4) if it looks like a special bracketed tag
                if let Some(tok) = vocab.get(idx)
                    && !tok.is_empty()
                    && (tt == 3 || (tt == 4 && tok.starts_with('<') && tok.ends_with('>')))
                {
                    special_tokens.push((tok.clone(), idx as u32));
                    special_ids.insert(idx as u32);
                }
            }
        }

        // Also register common chat control tokens if token_type array was omitted
        for known in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<think>",
            "</think>",
        ] {
            if let Some(&id) = token_to_id.get(known)
                && special_ids.insert(id)
            {
                special_tokens.push((known.to_string(), id));
            }
        }
        // Longest-first for unambiguous greedy special-token matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_token_id = gguf
            .get_usize("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32);
        let eos_token_id = gguf
            .get_usize("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32);
        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(MetadataValue::as_bool)
            .unwrap_or(false);

        let mut stop_token_ids = HashSet::new();
        if let Some(eos) = eos_token_id {
            stop_token_ids.insert(eos);
        }
        for stop_str in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"] {
            if let Some(&id) = token_to_id.get(stop_str) {
                stop_token_ids.insert(id);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            model_type,
            vocab,
            token_to_id,
            merges,
            special_tokens,
            special_ids,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            add_bos_token,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Builds a `Tokenizer` directly from a freshly trained native Rust BPE vocabulary.
    pub fn from_parts(
        vocab: Vec<String>,
        merge_lines: Vec<String>,
        token_types: &[i32],
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        add_bos_token: bool,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (idx, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), idx as u32);
        }

        let mut merges = HashMap::with_capacity(merge_lines.len());
        for (rank, line) in merge_lines.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        for (idx, &tt) in token_types.iter().enumerate() {
            if let Some(tok) = vocab.get(idx)
                && !tok.is_empty()
                && tt == 3
            {
                special_tokens.push((tok.clone(), idx as u32));
                special_ids.insert(idx as u32);
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut stop_token_ids = HashSet::new();
        if let Some(eos) = eos_token_id {
            stop_token_ids.insert(eos);
        }
        for stop_str in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"] {
            if let Some(&id) = token_to_id.get(stop_str) {
                stop_token_ids.insert(id);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Self {
            model_type: "gpt2".into(),
            vocab,
            token_to_id,
            merges,
            special_tokens,
            special_ids,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            add_bos_token,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    /// Formats a single-turn system+user prompt using the architecture's standard chat template.
    pub fn format_chat_prompt(&self, arch: ModelArch, system: &str, user: &str) -> String {
        self.format_chat_prompt_ex(arch, system, user, false)
    }

    pub fn format_chat_prompt_ex(
        &self,
        arch: ModelArch,
        system: &str,
        user: &str,
        no_think: bool,
    ) -> String {
        self.format_chat_messages_ex(arch, system, &[("user", user)], no_think)
    }

    /// Formats a multi-turn `(role, content)` conversation (e.g., chat history or multi-hop
    /// tool-calling turns) using the exact template expected by Llama-3, Qwen2, Qwen3, and Qwen3.5.
    ///
    /// For `ModelArch::Llama` with `<|start_header_id|>`, this matches `sft::encode_sft_example`
    /// character-for-character so fine-tuned tool-calling turns stay 100% in distribution.
    pub fn format_chat_messages_ex(
        &self,
        arch: ModelArch,
        system: &str,
        messages: &[(&str, &str)],
        no_think: bool,
    ) -> String {
        match arch {
            ModelArch::Qwen2 => {
                let mut s = format!("<|im_start|>system\n{system}<|im_end|>\n");
                for (role, content) in messages {
                    s.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                s.push_str("<|im_start|>assistant\n");
                s
            }
            ModelArch::Qwen3 | ModelArch::Qwen35 => {
                let mut s = format!("<|im_start|>system\n{system}<|im_end|>\n");
                for (role, content) in messages {
                    s.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                if no_think {
                    s.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                } else {
                    s.push_str("<|im_start|>assistant\n");
                }
                s
            }
            ModelArch::Llama => {
                if self.token_to_id.contains_key("<|start_header_id|>") {
                    let mut s = format!(
                        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                    );
                    for (role, content) in messages {
                        s.push_str(&format!(
                            "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                        ));
                    }
                    s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                    s
                } else {
                    let mut s = format!("{system}\n\n");
                    for (role, content) in messages {
                        let label = if role.eq_ignore_ascii_case("assistant") {
                            "Assistant"
                        } else {
                            "User"
                        };
                        s.push_str(&format!("{label}: {content}\n"));
                    }
                    s.push_str("Assistant:");
                    s
                }
            }
        }
    }

    /// Encodes a prompt string (recognizing embedded special tokens like `<|im_start|>`).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos
            && let Some(bos) = self.bos_token_id
            && !text.starts_with(self.vocab.get(bos as usize).map(String::as_str).unwrap_or(""))
        {
            out.push(bos);
        }

        let mut remaining = text;
        while !remaining.is_empty() {
            // Fast path: all Qwen/Llama control tokens start with '<'
            if !remaining.contains('<') {
                self.encode_plain(remaining, &mut out);
                break;
            }
            // Find earliest matching special token
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok_str, tok_id) in &self.special_tokens {
                if let Some(pos) = remaining.find(tok_str.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && tok_str.len() > best_len)
                        }
                    };
                    if replace {
                        earliest = Some((pos, tok_str.len(), *tok_id));
                    }
                }
            }

            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_plain(&remaining[..pos], &mut out);
                    }
                    out.push(id);
                    remaining = &remaining[pos + len..];
                }
                None => {
                    self.encode_plain(remaining, &mut out);
                    break;
                }
            }
        }

        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.model_type == "gpt2" || !self.merges.is_empty() {
            for piece in pretokenize_qwen_llama(text) {
                let encoded: String = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_to_char[b as usize])
                    .collect();

                // Fast path: whole pre-token is already in vocab
                if let Some(&id) = self.token_to_id.get(&encoded) {
                    out.push(id);
                    continue;
                }

                let merged = self.bpe_merge(&encoded);
                for sym in merged {
                    if let Some(&id) = self.token_to_id.get(&sym) {
                        out.push(id);
                    } else {
                        // Byte-level fallback
                        for ch in sym.chars() {
                            let s = ch.to_string();
                            if let Some(&id) = self.token_to_id.get(&s) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        } else {
            // Simple SentencePiece greedy fallback for non-GPT2 models
            let sp = text.replace(' ', "\u{2581}");
            let mut rest = sp.as_str();
            while !rest.is_empty() {
                let mut matched = false;
                for (byte_end, _) in rest.char_indices().rev() {
                    let cand = &rest[..byte_end + rest[byte_end..].chars().next().unwrap().len_utf8()];
                    if let Some(&id) = self.token_to_id.get(cand) {
                        out.push(id);
                        rest = &rest[cand.len()..];
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    let first = rest.chars().next().unwrap();
                    rest = &rest[first.len_utf8()..];
                }
            }
        }
    }

    fn bpe_merge(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.merges.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }

            let Some((first, second)) = best_pair else {
                break;
            };

            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() <= 1 {
                break;
            }
        }

        word
    }

    /// Converts a single token ID into raw UTF-8 bytes (empty for control tokens if `skip_special`).
    pub fn token_to_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        if skip_special && self.special_ids.contains(&id) {
            return Vec::new();
        }
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if self.special_ids.contains(&id) {
            return tok.as_bytes().to_vec();
        }

        if self.model_type == "gpt2" || !self.merges.is_empty() {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            bytes
        } else {
            tok.replace('\u{2581}', " ").into_bytes()
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.token_to_bytes(id, skip_special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Streaming UTF-8 decoder that buffers incomplete multi-byte sequences across tokens.
#[derive(Default)]
pub struct StreamingDecoder {
    pending: Vec<u8>,
}

impl StreamingDecoder {
    pub fn push_token(&mut self, tokenizer: &Tokenizer, id: u32, skip_special: bool) -> String {
        self.pending
            .extend_from_slice(&tokenizer.token_to_bytes(id, skip_special));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or(""),
                        );
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(error_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..error_len);
                    } else {
                        // Incomplete UTF-8 suffix; wait for the next token
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Exact OpenAI GPT-2 byte-to-unicode bijection used by Qwen2/Qwen3/Llama-3 GGUFs.
pub(crate) fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c_u32) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_u32).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }

    (byte_to_char, char_to_byte)
}

/// Exact Qwen2 / Llama-3 pre-tokenizer pattern:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub(crate) fn pretokenize_qwen_llama(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rest = &text[i..];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if let Some(clen) = match_contraction(rest) {
            chunks.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        let ch = rest.chars().next().unwrap();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if ch.is_alphabetic() {
            let mut end = i + ch.len_utf8();
            while end < len {
                let next_ch = text[end..].chars().next().unwrap();
                if next_ch.is_alphabetic() {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }
        if ch != '\r' && ch != '\n' && !ch.is_numeric() {
            let after_first = i + ch.len_utf8();
            if after_first < len {
                let second = text[after_first..].chars().next().unwrap();
                if second.is_alphabetic() {
                    let mut end = after_first + second.len_utf8();
                    while end < len {
                        let next_ch = text[end..].chars().next().unwrap();
                        if next_ch.is_alphabetic() {
                            end += next_ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // 3. Single digit: \p{N}
        if ch.is_numeric() {
            let end = i + ch.len_utf8();
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 4. Optional single space + punctuation/symbols + trailing [\r\n]*: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let start_punct = if ch == ' ' {
            let after_sp = i + 1;
            if after_sp < len && is_punct(text[after_sp..].chars().next().unwrap()) {
                Some(after_sp)
            } else {
                None
            }
        } else if is_punct(ch) {
            Some(i)
        } else {
            None
        };
        if let Some(mut end) = start_punct {
            while end < len {
                let next_ch = text[end..].chars().next().unwrap();
                if is_punct(next_ch) {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            while end < len {
                let next_ch = text[end..].chars().next().unwrap();
                if next_ch == '\r' || next_ch == '\n' {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5. Whitespace runs: `\s*[\r\n]+` or `\s+(?!\S)` or `\s+`
        if ch.is_whitespace() {
            let mut end = i;
            let mut last_newline_end: Option<usize> = None;
            while end < len {
                let next_ch = text[end..].chars().next().unwrap();
                if !next_ch.is_whitespace() {
                    break;
                }
                end += next_ch.len_utf8();
                if next_ch == '\r' || next_ch == '\n' {
                    last_newline_end = Some(end);
                }
            }

            if let Some(nl_end) = last_newline_end {
                chunks.push(&text[i..nl_end]);
                i = nl_end;
            } else if end < len {
                // `\s+(?!\S)`: leave the last whitespace char for the next token if >1 whitespace chars
                let mut prev_start = i;
                let mut scan = i;
                while scan < end {
                    let c = text[scan..].chars().next().unwrap();
                    prev_start = scan;
                    scan += c.len_utf8();
                }
                if prev_start > i {
                    chunks.push(&text[i..prev_start]);
                    i = prev_start;
                } else {
                    chunks.push(&text[i..end]);
                    i = end;
                }
            } else {
                chunks.push(&text[i..end]);
                i = end;
            }
            continue;
        }

        // Fallback: single char
        let end = i + ch.len_utf8();
        chunks.push(&text[i..end]);
        i = end;
    }

    chunks
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let b = s.as_bytes();
    if b.len() >= 3 {
        let p = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&p, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 {
        let c = b[1].to_ascii_lowercase();
        if matches!(c, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_handles_lookahead_and_contractions() {
        let chunks = pretokenize_qwen_llama("What's   Spirit in PoE2?\n");
        assert_eq!(
            chunks,
            vec!["What", "'s", "  ", " Spirit", " in", " PoE", "2", "?\n"]
        );
    }

    #[test]
    fn gpt2_byte_map_is_bijective() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        assert_eq!(c2b.len(), 256);
        for b in 0u8..=255u8 {
            assert_eq!(c2b[&b2c[b as usize]], b);
        }
    }

    #[test]
    fn format_chat_messages_matches_llama3_and_qwen35() {
        let vocab = vec![
            "<|begin_of_text|>".to_string(),
            "<|end_of_text|>".to_string(),
            "<|start_header_id|>".to_string(),
            "<|end_header_id|>".to_string(),
            "<|eot_id|>".to_string(),
        ];
        let types = vec![3, 3, 3, 3, 3];
        let tok = Tokenizer::from_parts(vocab, vec![], &types, Some(0), Some(1), false);

        let llama = tok.format_chat_messages_ex(
            ModelArch::Llama,
            "SYS",
            &[
                ("user", "Q1"),
                ("assistant", "<tool_call>{\"name\":\"x\"}</tool_call>"),
                ("user", "Tool result"),
            ],
            true,
        );
        assert_eq!(
            llama,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nQ1<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n<tool_call>{\"name\":\"x\"}</tool_call><|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nTool result<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let qwen = tok.format_chat_messages_ex(
            ModelArch::Qwen35,
            "SYS",
            &[("user", "Q1"), ("assistant", "A1"), ("user", "Q2")],
            true,
        );
        assert_eq!(
            qwen,
            "<|im_start|>system\nSYS<|im_end|>\n\
             <|im_start|>user\nQ1<|im_end|>\n\
             <|im_start|>assistant\nA1<|im_end|>\n\
             <|im_start|>user\nQ2<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }
}
