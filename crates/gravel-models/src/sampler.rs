use gravel_core::softmax_inplace;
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
        let mut adjusted = logits.to_vec();

        // Repetition penalty over recent 128 tokens
        if params.repeat_penalty > 1.0 {
            let start = history.len().saturating_sub(128);
            for &tok in &history[start..] {
                if let Some(val) = adjusted.get_mut(tok as usize) {
                    if *val > 0.0 {
                        *val /= params.repeat_penalty;
                    } else {
                        *val *= params.repeat_penalty;
                    }
                }
            }
        }

        // Greedy decoding when temperature <= 0
        if params.temperature <= 1e-5 {
            return adjusted
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }

        let inv_t = 1.0 / params.temperature;
        for v in &mut adjusted {
            *v *= inv_t;
        }
        softmax_inplace(&mut adjusted);

        let mut indexed: Vec<(u32, f32)> = adjusted
            .into_iter()
            .enumerate()
            .map(|(i, p)| (i as u32, p))
            .collect();

        // Fast O(N) partial selection for Top-K (avoids O(N log N) sort over 150K+ vocab!)
        if params.top_k > 0 && params.top_k < indexed.len() {
            indexed.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
            indexed.truncate(params.top_k);
        }
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Min-P filter (excellent for MoE coding & reasoning stability)
        if params.min_p > 0.0 && !indexed.is_empty() {
            let threshold = indexed[0].1 * params.min_p;
            let keep = indexed.iter().take_while(|(_, p)| *p >= threshold).count().max(1);
            indexed.truncate(keep);
        }

        // Top-P (nucleus) filter
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &indexed {
                cum += *p;
                keep += 1;
                if cum >= params.top_p {
                    break;
                }
            }
            indexed.truncate(keep.max(1));
        }

        let total: f32 = indexed.iter().map(|(_, p)| *p).sum();
        let mut draw = self.rng.gen::<f32>() * total;
        for (id, p) in &indexed {
            draw -= *p;
            if draw <= 0.0 {
                return *id;
            }
        }
        indexed[0].0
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
