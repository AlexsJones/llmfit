//! Curated per-family use-case benchmark scores (issue #150).
//!
//! Maps model families to relative task-strength scores (0-100) aggregated
//! from public leaderboards, so a strong coding model can outrank a larger
//! generalist when the user asks for a coding recommendation. The table is
//! embedded from `data/use_case_benchmarks.json` and refreshed alongside the
//! weekly model-database update; [`score`] returns `None` for models without
//! an entry, which fall back to the name heuristics in `fit.rs`.

use std::collections::HashMap;
use std::sync::OnceLock;

const TASK_BENCH_JSON: &str = include_str!("../data/use_case_benchmarks.json");

#[derive(serde::Deserialize)]
struct FamilyEntry {
    #[serde(rename = "match")]
    patterns: Vec<String>,
    scores: HashMap<String, f64>,
}

#[derive(serde::Deserialize)]
struct BenchFile {
    families: Vec<FamilyEntry>,
}

fn table() -> &'static [FamilyEntry] {
    static TABLE: OnceLock<Vec<FamilyEntry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str::<BenchFile>(TASK_BENCH_JSON)
            .expect("embedded use_case_benchmarks.json is invalid")
            .families
    })
}

/// True when `after` completes a trailing digit in a pattern into an integer or
/// decimal parameter-size token (`Qwen-4B` -> `"b"`, `TeenyTinyLlama-460m` -> `"60m"`,
/// `xglm-4.5B` -> `".5b"`), while leaving decimal model versions (`GLM-4.5`,
/// `GLM-4.5-Air`, `GLM-4.5V`) untouched.
fn is_param_size_suffix(after: &str) -> bool {
    let rest = after.trim_start_matches(|c: char| c.is_ascii_digit());
    let rest = if let Some(frac) = rest.strip_prefix('.') {
        let stripped = frac.trim_start_matches(|c: char| c.is_ascii_digit());
        if stripped.len() == frac.len() {
            return false;
        }
        stripped
    } else {
        rest
    };
    let mut chars = rest.chars();
    matches!(chars.next(), Some('b' | 'm' | 'k'))
        && !chars.next().is_some_and(|c| c.is_ascii_alphabetic())
}

/// True when `name_lower` contains `pattern` without mistaking a parameter-size
/// token (`CyberSecQwen-4B`, `medgemma-4b-it`, `paligemma-3b`, `TeenyTinyLlama-460m`)
/// or a longer dotted minor version (`Qwen3.81` vs `qwen3.8`) for a family match.
/// Alphabetic sub-variants (`Qwen3VL`, `Phi4Mini`, `Gemma4NPC`, `gemma-3n`) remain matched.
fn matches_family_pattern(name_lower: &str, pattern: &str) -> bool {
    let ends_with_digit = pattern.ends_with(|c: char| c.is_ascii_digit());
    let has_minor_sep = pattern.contains('.') || pattern.contains('_');
    let mut rest = name_lower;
    while let Some(idx) = rest.find(pattern) {
        let after = &rest[idx + pattern.len()..];
        rest = after;
        if ends_with_digit {
            if is_param_size_suffix(after) {
                continue;
            }
            if has_minor_sep && after.starts_with(|c: char| c.is_ascii_digit()) {
                continue;
            }
        }
        return true;
    }
    false
}

/// Benchmark score for a model on a task (`"coding"`, `"reasoning"`,
/// `"chat"`), or `None` if no family entry matches.
///
/// `name_lower` must already be lowercased. When several patterns match
/// (e.g. `qwen3` and `qwen3-coder`), the longest — most specific — wins.
pub fn score(name_lower: &str, task: &str) -> Option<f64> {
    let mut best: Option<(usize, f64)> = None;
    for entry in table() {
        for pattern in &entry.patterns {
            if matches_family_pattern(name_lower, pattern.as_str())
                && let Some(s) = entry.scores.get(task)
                && best.is_none_or(|(len, _)| pattern.len() > len)
            {
                best = Some((pattern.len(), *s));
            }
        }
    }
    best.map(|(_, s)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_table_parses() {
        assert!(!table().is_empty());
    }

    #[test]
    fn test_longest_pattern_wins() {
        // "qwen3.5-coder-…" matches both "qwen3.5" and "qwen3.5-coder";
        // the coder entry must win for the coding task.
        let coder = score("qwen/qwen3.5-coder-32b-instruct", "coding").unwrap();
        let base = score("qwen/qwen3.5-32b-instruct", "coding").unwrap();
        assert!(coder > base, "coder {coder} <= base {base}");
    }

    #[test]
    fn test_unknown_family_is_none() {
        assert_eq!(score("acme/customnet-7b", "coding"), None);
        assert_eq!(score("qwen/qwen3.5-32b", "nonexistent-task"), None);
    }

    #[test]
    fn test_coding_specialist_beats_generalist_at_coding_only() {
        let starcoder_code = score("bigcode/starcoder2-15b", "coding").unwrap();
        let llama_code = score("meta-llama/llama-3.3-70b", "coding").unwrap();
        assert!(starcoder_code > llama_code);

        let starcoder_chat = score("bigcode/starcoder2-15b", "chat").unwrap();
        let llama_chat = score("meta-llama/llama-3.3-70b", "chat").unwrap();
        assert!(llama_chat > starcoder_chat);
    }

    #[test]
    fn test_param_size_tokens_do_not_trigger_generation_entries() {
        // Integer and decimal parameter-size tokens (`-4b`, `-4.5b`, `-3b`, `-460m`)
        // must not match generation entries (`gemma-4`, `glm-4`, `gemma-3`, `llama-4`, `qwen3`).
        assert_eq!(score("google/medgemma-4b-it", "chat"), None);
        assert_eq!(score("facebook/xglm-4.5b", "chat"), None);
        assert_eq!(score("google/paligemma-3b-pt-224", "chat"), None);
        assert_eq!(score("nicholaskluge/teenytinyllama-460m", "chat"), None);
        assert_eq!(score("acme/tinyqwen3b-instruct", "coding"), None);

        // Direct matcher checks for hyphenated/underscored/dotted patterns.
        assert!(!matches_family_pattern(
            "athena129/cybersecqwen-4b",
            "qwen-4"
        ));
        assert!(!matches_family_pattern(
            "fritzstack/hitop-qwen4b-mlx-q4",
            "qwen4"
        ));
        assert!(!matches_family_pattern(
            "heaaaaa/story_generation_qwen3_8b_rl",
            "qwen3_8"
        ));
        assert!(!matches_family_pattern(
            "vince62s/qwen3.81-27b-nvfp4",
            "qwen3.8"
        ));
        assert!(!matches_family_pattern("acme/llama-3.30-8b", "llama-3.3"));

        // Legitimate alphabetic and decimal-versioned sub-variants still match their parent family.
        assert!(score("google/gemma-3n-e4b-it", "chat").is_some());
        assert!(score("thox-ai/thoxmini-phi4mini", "reasoning").is_some());
        assert!(score("internlm/caprl-qwen3vl-2b", "chat").is_some());
        assert!(score("zai-org/glm-4.5", "chat").is_some());
        assert!(score("zai-org/glm-4.5-air", "chat").is_some());
        assert!(score("zai-org/glm-4.5v", "chat").is_some());
    }

    #[test]
    fn test_qwen4_and_qwen3_minor_generations_outscore_older_qwen() {
        for task in ["coding", "reasoning", "chat"] {
            let q3 = score("qwen/qwen3-32b", task).unwrap();
            let q35 = score("qwen/qwen3.5-32b", task).unwrap();
            let q36 = score("qwen/qwen3.6-35b-a3b", task).unwrap();
            let q38 = score("qwen/qwen3.8-flash-next", task).unwrap();
            let q4 = score("qwen/qwen4-35b-a3b", task).unwrap();
            assert!(
                q3 < q35 && q35 < q36 && q36 <= q38 && q38 <= q4,
                "unexpected {task} progression: q3={q3}, q3.5={q35}, q3.6={q36}, q3.8={q38}, q4={q4}"
            );
            assert_eq!(score("acme/qwen-4-16b-a3b", task), Some(q4));
            assert_eq!(score("acme/qwen3_6-35b", task), Some(q36));
            assert_eq!(score("acme/qwen3_8-27b", task), Some(q38));
        }
    }
}
