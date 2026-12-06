use std::collections::HashMap;

use crate::gguf::{GgufFile, GgufValue};

/// Fast vocabulary & BPE/Unigram tokenizer supporting GGUF metadata and built-in byte fallback.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub scores: Vec<f32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub eot_ids: Vec<u32>,
    pub is_gpt2_bpe: bool,
    pub special_tokens: Vec<(String, u32)>,
}

impl Tokenizer {
    /// Load tokenizer directly from GGUF metadata (`tokenizer.ggml.tokens`).
    pub fn from_gguf(gguf: &GgufFile) -> Option<Self> {
        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_string_array)?;
        let scores = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_f32_array)
            .unwrap_or_else(|| vec![0.0; vocab.len()]);
        let bos_id = gguf
            .meta_u64("tokenizer.ggml.bos_token_id")
            .unwrap_or(1) as u32;
        let eos_id = gguf
            .meta_u64("tokenizer.ggml.eos_token_id")
            .unwrap_or(2) as u32;
        let is_gpt2_bpe = gguf.meta_str("tokenizer.ggml.model") == Some("gpt2");

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut eot_ids = vec![eos_id];
        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            if matches!(
                tok.as_str(),
                "<|im_end|>"
                    | "<end_of_turn>"
                    | "<|endoftext|>"
                    | "<|end_of_text|>"
                    | "</s>"
                    | "<|eot_id|>"
                    | "<|user|>"
            ) && !eot_ids.contains(&id)
            {
                eot_ids.push(id);
            }
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || matches!(
                    tok.as_str(),
                    "<start_of_turn>"
                        | "<end_of_turn>"
                        | "<bos>"
                        | "<eos>"
                        | "<think>"
                        | "</think>"
                )
            {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special tokens first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        Some(Self {
            vocab,
            token_to_id,
            scores,
            bos_id,
            eos_id,
            eot_ids,
            is_gpt2_bpe,
            special_tokens,
        })
    }

    /// Minimal built-in byte-level fallback tokenizer (useful for synthetic benchmarks and tests).
    pub fn byte_fallback(vocab_size: usize) -> Self {
        let mut vocab = Vec::with_capacity(vocab_size.max(260));
        let mut token_to_id = HashMap::new();
        vocab.push("<unk>".into());
        vocab.push("<bos>".into());
        vocab.push("<eos>".into());
        vocab.push("<|im_end|>".into());
        for b in 0..=255u8 {
            let s = if b.is_ascii_graphic() || b == b' ' || b == b'\n' {
                (b as char).to_string()
            } else {
                format!("<0x{b:02X}>")
            };
            vocab.push(s);
        }
        while vocab.len() < vocab_size {
            vocab.push(format!("<tok_{}>", vocab.len()));
        }
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let scores = vec![0.0; vocab.len()];
        Self {
            vocab,
            token_to_id,
            scores,
            bos_id: 1,
            eos_id: 2,
            eot_ids: vec![2, 3],
            is_gpt2_bpe: false,
            special_tokens: vec![("<|im_end|>".into(), 3)],
        }
    }

    /// Encode text with atomic special-token matching + GPT-2 (`Ġ`/`Ċ`) & SentencePiece (`▁`) greedy BPE.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id);
        }
        let mut pos = 0usize;
        while pos < text.len() {
            // 1. Atomic special token match
            let rest = &text[pos..];
            let mut matched_special = false;
            for (st, sid) in &self.special_tokens {
                if rest.starts_with(st.as_str()) {
                    ids.push(*sid);
                    pos += st.len();
                    matched_special = true;
                    break;
                }
            }
            if matched_special {
                continue;
            }

            // Find next special token boundary so normal piece matching doesn't swallow it
            let mut seg_end = text.len();
            for (st, _) in &self.special_tokens {
                if let Some(rel) = rest.find(st.as_str()) {
                    if rel > 0 && pos + rel < seg_end {
                        seg_end = pos + rel;
                    }
                }
            }
            self.encode_plain_segment(&text[pos..seg_end], &mut ids);
            pos = seg_end;
        }
        ids
    }

    fn encode_plain_segment(&self, segment: &str, ids: &mut Vec<u32>) {
        let normalized = if self.is_gpt2_bpe {
            segment.replace(' ', "Ġ").replace('\n', "Ċ")
        } else {
            segment.replace(' ', "▁")
        };
        let bytes = normalized.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut best_len = 0usize;
            let mut best_id = None;
            let max_end = (pos + 48).min(bytes.len());
            for end in (pos + 1..=max_end).rev() {
                if !normalized.is_char_boundary(end) {
                    continue;
                }
                let slice = &normalized[pos..end];
                if let Some(&id) = self.token_to_id.get(slice) {
                    best_len = end - pos;
                    best_id = Some(id);
                    break;
                }
                if !self.is_gpt2_bpe {
                    let space_slice = slice.replace('▁', " ");
                    if let Some(&id) = self.token_to_id.get(&space_slice) {
                        best_len = end - pos;
                        best_id = Some(id);
                        break;
                    }
                    let gpt_slice = slice.replace('▁', "Ġ");
                    if let Some(&id) = self.token_to_id.get(&gpt_slice) {
                        best_len = end - pos;
                        best_id = Some(id);
                        break;
                    }
                }
            }
            if let Some(id) = best_id {
                ids.push(id);
                pos += best_len;
            } else {
                let b = bytes[pos];
                let hex = format!("<0x{b:02X}>");
                if let Some(&id) = self.token_to_id.get(&hex) {
                    ids.push(id);
                } else {
                    ids.push(0);
                }
                pos += 1;
            }
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(raw) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if raw.starts_with("<0x") && raw.ends_with('>') && raw.len() == 6 {
            if let Ok(byte) = u8::from_str_radix(&raw[3..5], 16) {
                return (byte as char).to_string();
            }
        }
        raw.replace('▁', " ").replace('Ġ', " ").replace('Ċ', "\n")
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == self.bos_id || self.eot_ids.contains(&id) {
                continue;
            }
            out.push_str(&self.decode_token(id));
        }
        out
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }
}
