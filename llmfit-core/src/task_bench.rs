//! Curated per-family use-case benchmark scores (issue #150).
//!
//! Maps model families to relative task-strength scores (0-100) aggregated
//! from public leaderboards, so a strong coding model can outrank a larger
//! generalist when the user asks for a coding recommendation. The table is
//! embedded from `data/use_case_benchmarks.json` and refreshed alongside the
//! weekly model-database update; [`score`] returns `None` for models without
//! an entry, which fall back to the name heuristics in `fit.rs`.
//!
//! [`measured`] is the per-model counterpart: results fitted from published
//! benchmarks by `scripts/build_model_benchmarks.py` (issue #1116).

use crate::models::UseCase;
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

const MODEL_BENCH_JSON: &str = include_str!("../data/model_benchmarks.json");

/// A copy's parameter count may differ from the benchmarked model's by this
/// factor before it is taken for a different model. Keeps small distillations,
/// such as `DeepSeek-R1-Distill-Qwen-7B`, from inheriting the large model's result.
const SAME_SIZE_FACTOR: f64 = 1.3;

/// Results in standard deviations from the average benchmarked model.
#[derive(serde::Deserialize)]
struct ModelEntry {
    name: String,
    params_b: f64,
    coding: Option<f64>,
    reasoning: Option<f64>,
    chat: Option<f64>,
}

#[derive(serde::Deserialize)]
struct ModelBenchFile {
    models: Vec<ModelEntry>,
}

fn model_table() -> &'static HashMap<String, ModelEntry> {
    static TABLE: OnceLock<HashMap<String, ModelEntry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str::<ModelBenchFile>(MODEL_BENCH_JSON)
            .expect("embedded model_benchmarks.json is invalid")
            .models
            .into_iter()
            .map(|m| (m.name.clone(), m))
            .collect()
    })
}

/// The benchmarked model that `name` is, or is a copy of: the longest run of
/// whole `-`-separated words that is in the table and has about the same size.
///
/// The flag is true for the model itself or the same weights repackaged, and
/// false when the name has other words in it, which makes it a fine-tune.
fn model_entry(name: &str, params_b: f64) -> Option<(&'static ModelEntry, bool)> {
    let base = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    let base = base.replace(['_', ' '], "-");
    // Pretrained checkpoints don't perform like the tuned release.
    if base.split('-').any(|word| word == "base") {
        return None;
    }
    let starts = std::iter::once(0).chain(base.match_indices('-').map(|(i, _)| i + 1));
    let ends: Vec<usize> = base
        .match_indices('-')
        .map(|(i, _)| i)
        .chain(std::iter::once(base.len()))
        .collect();
    let table = model_table();
    starts
        .flat_map(|s| ends.iter().filter(move |&&e| e > s).map(move |&e| (s, e)))
        .filter_map(|(s, e)| table.get(&base[s..e]))
        .filter(|m| {
            params_b > 0.0
                && m.params_b / params_b <= SAME_SIZE_FACTOR
                && params_b / m.params_b <= SAME_SIZE_FACTOR
        })
        .max_by_key(|m| m.name.len())
        .map(|m| {
            let rest = base.replacen(&m.name, "", 1);
            (m, rest.split(['-', '.']).all(is_packaging_word))
        })
}

/// Words a repackaged copy adds to a name: quantization, file format, run mode.
fn is_packaging_word(word: &str) -> bool {
    // Mixed-precision builds: INT4-FP8Mix.
    let word = word.strip_suffix("mix").unwrap_or(word);
    const WORDS: &[&str] = &[
        "",
        "it",
        "instruct",
        "chat",
        "hf",
        "gguf",
        "ggml",
        "mlx",
        "onnx",
        "awq",
        "gptq",
        "exl2",
        "exl3",
        "bnb",
        "autoround",
        "quantized",
        "quant",
        "qat",
        "unquantized",
        "dynamic",
        "sym",
        "asym",
        "bit",
        "k",
        "m",
        "s",
        "l",
        "xs",
        "g128",
        "g32",
        "ct",
        "dwq",
        "optiq",
        "unsloth",
    ];
    const PREFIXES: &[&str] = &[
        "fp", "bf", "nvfp", "mxfp", "int", "w4a", "w8a", "q", "iq", "ud",
    ];
    let digits_after = |p: &str| {
        word.strip_prefix(p)
            .is_some_and(|r| r.chars().all(|c| c.is_ascii_digit()))
    };
    WORDS.contains(&word)
        || PREFIXES.iter().any(|p| digits_after(p))
        || word
            .strip_suffix("bit")
            .is_some_and(|r| r.chars().all(|c| c.is_ascii_digit()))
}

/// A published result and whether it was measured on these weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// Standard deviations from the average benchmarked model.
    pub z: f64,
    /// False for a fine-tune, whose own performance nobody has published: the
    /// original's result is then evidence against a high score, not for one.
    pub same_weights: bool,
}

/// Published benchmark result for a model at a use case. Quantized copies and
/// fine-tunes get the original's result.
///
/// Coding, reasoning and chat use their own result only. General and multimodal
/// use the mean of whichever results exist. `None` when there is nothing to go on.
pub fn measured(name: &str, params_b: f64, use_case: UseCase) -> Option<Measured> {
    let (entry, same_weights) = model_entry(name, params_b)?;
    let z = match use_case {
        UseCase::Coding => entry.coding,
        UseCase::Reasoning => entry.reasoning,
        UseCase::Chat => entry.chat,
        UseCase::General | UseCase::Multimodal => {
            let all = [entry.coding, entry.reasoning, entry.chat];
            let known: Vec<f64> = all.into_iter().flatten().collect();
            (!known.is_empty()).then(|| known.iter().sum::<f64>() / known.len() as f64)
        }
        UseCase::Embedding => None,
    }?;
    Some(Measured { z, same_weights })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_results_order_models_by_benchmarks_not_family() {
        let coding = |name, params| measured(name, params, UseCase::Coding).unwrap().z;
        assert!(coding("Qwen/Qwen3.8-27B", 27.0) > coding("Qwen/Qwen3.5-4B", 4.5) + 0.5);
    }

    #[test]
    fn copies_inherit_the_originals_result() {
        let original = measured("Qwen/Qwen3.8-27B", 27.0, UseCase::Coding);
        assert!(original.is_some());
        for copy in [
            "Qwen/Qwen3.8-27B-FP8",
            "mlx-community/Qwen3.8-27B-4bit",
            "unsloth/Qwen3.8-27B-GPTQ-Int4",
            "someone/Qwen3.8-27B-AWQ-W4A16",
            "lab/Qwen3.8-27B-INT4-FP8Mix",
        ] {
            assert_eq!(measured(copy, 27.0, UseCase::Coding), original, "{copy}");
        }
        for tune in ["a/My_Qwen3.8-27B_finetune", "a/Qwen3.8-27B-Claude-Distill"] {
            let m = measured(tune, 27.0, UseCase::Coding).unwrap();
            assert!(!m.same_weights && original.unwrap().same_weights, "{tune}");
        }
    }

    #[test]
    fn other_sizes_versions_and_base_checkpoints_do_not_inherit() {
        for (name, params) in [
            ("Qwen/Qwen3.8-27B-Distill-4B", 4.0),
            ("acme/Qwen3.81-27B", 27.0),
            ("acme/MedQwen3.8-27B", 27.0),
            ("Qwen/Qwen3.8-27B-Base", 27.0),
            ("Qwen/Qwen3.8-27B", 0.0),
        ] {
            assert_eq!(measured(name, params, UseCase::Coding), None, "{name}");
        }
    }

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
}
