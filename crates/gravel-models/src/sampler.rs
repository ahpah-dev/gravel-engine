use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// Controls reasoning/thinking token budget for thinking-capable MoE models (Flint, Qwen4, Gemma4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    /// Skip/immediately close `<think>` blocks for fastest direct answers (default budget = 0).
    Instant,
    /// Cap reasoning traces cleanly at a compact token budget (default budget = 128).
    Balanced,
    /// Extended multi-step reasoning trace (default budget = 512).
    Deep,
}

impl Default for ThinkingMode {
    fn default() -> Self {
        Self::Balanced
    }
}

impl ThinkingMode {
    pub fn default_budget(self) -> usize {
        match self {
            Self::Instant => 0,
            Self::Balanced => 128,
            Self::Deep => 512,
        }
    }
}

fn default_thinking_budget() -> usize {
    ThinkingMode::Balanced.default_budget()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    #[serde(default)]
    pub thinking_mode: ThinkingMode,
    #[serde(default = "default_thinking_budget")]
    pub thinking_budget: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.08,
            max_tokens: 512,
            seed: None,
            thinking_mode: ThinkingMode::Balanced,
            thinking_budget: ThinkingMode::Balanced.default_budget(),
        }
    }
}

impl SamplingParams {
    /// Return the effective thinking token budget (`Some(0)` for Instant so any `<think>` closes
    /// immediately; `Some(budget)` when `thinking_budget > 0`; `None` if unlimited).
    pub fn effective_thinking_budget(&self) -> Option<usize> {
        match self.thinking_mode {
            ThinkingMode::Instant => Some(0),
            ThinkingMode::Balanced | ThinkingMode::Deep => {
                if self.thinking_budget > 0 {
                    Some(self.thinking_budget)
                } else {
                    None
                }
            }
        }
    }

    /// Builder helper to set `thinking_mode` together with its matching default `thinking_budget`.
    pub fn with_thinking_mode(mut self, mode: ThinkingMode) -> Self {
        self.thinking_mode = mode;
        self.thinking_budget = mode.default_budget();
        self
    }
}

/// Detect degenerate repetition loops: any 8..=24 token n-gram cycle repeated 3× consecutively
/// at the tail of `generated_tokens`. (Also catches 1..=7 token cycles via their multiples in 8..=24.)
pub fn has_repetition_loop(generated_tokens: &[u32]) -> bool {
    let len = generated_tokens.len();
    for n in 8..=24 {
        if len >= 3 * n {
            let a = &generated_tokens[len - 3 * n..len - 2 * n];
            let b = &generated_tokens[len - 2 * n..len - n];
            let c = &generated_tokens[len - n..len];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

pub struct Sampler {
    rng: StdRng,
}

impl Sampler {
    pub fn new(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(rand::random);
        Self {
            rng: StdRng::seed_from_u64(s),
        }
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32], params: &SamplingParams) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        // Collect unique recent tokens + counts in the last 128 steps (tiny <= 128 entry table).
        // Because `repeat_penalty > 1.0` strictly decreases logits (`v > 0 => v/p < v`,
        // `v < 0 => v*p < v`), any raw logit `<= current_kth_min` can be skipped in O(1) without
        // ever consulting the penalty table or allocating a 150K-element buffer!
        let mut recent: Vec<(u32, u32)> = Vec::new();
        if params.repeat_penalty > 1.0 && !history.is_empty() {
            let start = history.len().saturating_sub(128);
            let mut ids: Vec<u32> = history[start..].to_vec();
            ids.sort_unstable();
            let mut i = 0;
            while i < ids.len() {
                let id = ids[i];
                let mut cnt = 1u32;
                while i + (cnt as usize) < ids.len() && ids[i + (cnt as usize)] == id {
                    cnt += 1;
                }
                recent.push((id, cnt));
                i += cnt as usize;
            }
        }
        let apply_penalty = |id: u32, mut v: f32| -> f32 {
            if !recent.is_empty() {
                if let Ok(pos) = recent.binary_search_by_key(&id, |&(tid, _)| tid) {
                    let cnt = recent[pos].1;
                    let factor = params.repeat_penalty.powi(cnt as i32);
                    if v > 0.0 {
                        v /= factor;
                    } else {
                        v *= factor;
                    }
                }
            }
            v
        };

        // Fast zero-allocation single-pass greedy argmax
        if params.temperature <= 1e-5 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                if raw <= best_val {
                    continue;
                }
                let v = apply_penalty(i as u32, raw);
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return best_id;
        }

        // Fast zero-alloc Top-K selection BEFORE softmax (eliminates 600 KiB + 1.2 MiB VirtualAlloc
        // AND cuts 150,144 exp() calls down to ~40 exp() calls!)
        let mut candidates: Vec<(u32, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
            let k = params.top_k;
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
            let mut min_val = f32::NEG_INFINITY;
            let mut min_idx = 0usize;
            for (i, &raw) in logits.iter().enumerate() {
                if top.len() == k && raw <= min_val {
                    continue;
                }
                let v = apply_penalty(i as u32, raw);
                if top.len() < k {
                    top.push((i as u32, v));
                    if top.len() == k {
                        min_idx = 0;
                        min_val = top[0].1;
                        for (j, &(_, val)) in top.iter().enumerate().skip(1) {
                            if val < min_val {
                                min_val = val;
                                min_idx = j;
                            }
                        }
                    }
                } else if v > min_val {
                    top[min_idx] = (i as u32, v);
                    min_idx = 0;
                    min_val = top[0].1;
                    for (j, &(_, val)) in top.iter().enumerate().skip(1) {
                        if val < min_val {
                            min_val = val;
                            min_idx = j;
                        }
                    }
                }
            }
            top
        } else {
            logits
                .iter()
                .enumerate()
                .map(|(i, &raw)| (i as u32, apply_penalty(i as u32, raw)))
                .collect()
        };

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Temperature scaling + softmax ONLY over surviving Top-K candidates!
        let inv_t = 1.0 / params.temperature;
        let max_logit = candidates[0].1 * inv_t;
        let mut sum_exp = 0.0f32;
        for (_, v) in &mut candidates {
            let p = ((*v * inv_t) - max_logit).exp();
            *v = p;
            sum_exp += p;
        }
        if sum_exp > 0.0 {
            let inv_sum = 1.0 / sum_exp;
            for (_, p) in &mut candidates {
                *p *= inv_sum;
            }
        }

        // Min-P filter (excellent for MoE coding & reasoning stability)
        if params.min_p > 0.0 && !candidates.is_empty() {
            let threshold = candidates[0].1 * params.min_p;
            let keep = candidates.iter().take_while(|(_, p)| *p >= threshold).count().max(1);
            candidates.truncate(keep);
        }

        // Top-P (nucleus) filter
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &candidates {
                cum += *p;
                keep += 1;
                if cum >= params.top_p {
                    break;
                }
            }
            candidates.truncate(keep.max(1));
        }

        let total: f32 = candidates.iter().map(|(_, p)| *p).sum();
        let mut draw = self.rng.gen::<f32>() * total;
        for (id, p) in &candidates {
            draw -= *p;
            if draw <= 0.0 {
                return *id;
            }
        }
        candidates[0].0
    }
}

/// Extracts `<think>...</think>` / `<|thought|>...<|/thought|>` reasoning spans and
/// `<tool_call>{...}</tool_call>` blocks for OpenAI & Anthropic API compatibility.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParsedAssistantOutput {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

pub fn parse_assistant_output(raw: &str) -> ParsedAssistantOutput {
    let mut reasoning = None;
    let mut rest = raw.to_string();

    for (open, close) in [("<think>", "</think>"), ("<|thought|>", "<|/thought|>")] {
        if let Some(s) = rest.find(open) {
            if let Some(e) = rest[s + open.len()..].find(close) {
                let end_idx = s + open.len() + e;
                reasoning = Some(rest[s + open.len()..end_idx].trim().to_string());
                rest = format!("{}{}", &rest[..s], &rest[end_idx + close.len()..]);
            }
        }
    }

    let mut tool_calls = Vec::new();
    let mut idx = 0usize;
    while let Some(s) = rest.find("<tool_call>") {
        let Some(e_rel) = rest[s + 11..].find("</tool_call>") else {
            break;
        };
        let body = rest[s + 11..s + 11 + e_rel].trim();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
            let name = v
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("function")
                .to_string();
            let args = v
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            idx += 1;
            tool_calls.push(ParsedToolCall {
                id: format!("call_gravel_{idx}"),
                name,
                arguments: args,
            });
        }
        rest = format!("{}{}", &rest[..s], &rest[s + 11 + e_rel + 12..]);
    }

    ParsedAssistantOutput {
        reasoning,
        content: rest.trim().to_string(),
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thinking_mode_defaults_and_serde() {
        let p = SamplingParams::default();
        assert_eq!(p.thinking_mode, ThinkingMode::Balanced);
        assert_eq!(p.thinking_budget, 128);
        assert_eq!(p.effective_thinking_budget(), Some(128));

        let inst = SamplingParams::default().with_thinking_mode(ThinkingMode::Instant);
        assert_eq!(inst.thinking_budget, 0);
        assert_eq!(inst.effective_thinking_budget(), Some(0));

        let deep = SamplingParams::default().with_thinking_mode(ThinkingMode::Deep);
        assert_eq!(deep.thinking_budget, 512);
        assert_eq!(deep.effective_thinking_budget(), Some(512));

        let json = serde_json::to_string(&ThinkingMode::Instant).unwrap();
        assert_eq!(json, "\"instant\"");
        let parsed: ThinkingMode = serde_json::from_str("\"deep\"").unwrap();
        assert_eq!(parsed, ThinkingMode::Deep);
    }

    #[test]
    fn test_repetition_loop_guard() {
        // Non-repeating sequence
        let clean: Vec<u32> = (0..100).collect();
        assert!(!has_repetition_loop(&clean));

        // Only 2x repeat of a 10-token cycle -> not yet a loop
        let cycle: Vec<u32> = (10..20).collect();
        let mut two_x = vec![1, 2, 3];
        two_x.extend_from_slice(&cycle);
        two_x.extend_from_slice(&cycle);
        assert!(!has_repetition_loop(&two_x));

        // 3x consecutive repeat of a 10-token cycle -> detected!
        let mut three_x = two_x.clone();
        three_x.extend_from_slice(&cycle);
        assert!(has_repetition_loop(&three_x));

        // 24-token cycle repeated 3x -> detected!
        let long_cycle: Vec<u32> = (100..124).collect();
        let mut long_rep = vec![5, 6];
        for _ in 0..3 {
            long_rep.extend_from_slice(&long_cycle);
        }
        assert!(has_repetition_loop(&long_rep));
    }
}
