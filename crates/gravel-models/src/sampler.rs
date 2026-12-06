use gravel_core::softmax_inplace;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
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
        }
    }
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
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Top-K filter
        if params.top_k > 0 && params.top_k < indexed.len() {
            indexed.truncate(params.top_k);
        }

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
