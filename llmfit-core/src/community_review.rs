//! Review aids for community benchmark submissions.
//!
//! The submission validator (`scripts/validate_community_benchmarks.py`)
//! checks that a file is well formed. It cannot tell whether the numbers are
//! believable, and a reviewer reading one PR's files has nothing to compare
//! them with. This module supplies that comparison for every result:
//!
//! - **Earlier runs**: the median of runs already in the repo on the same
//!   hardware (GPU name and count) for the same model tag.
//! - **Speed ceiling**: generating a token reads every active weight once, so
//!   tok/s cannot exceed memory bandwidth divided by the bytes read per token.
//!   A result above it was run on faster hardware than it names, or measured
//!   something other than single-stream generation.
//! - **VRAM**: the VRAM a discrete card reports against what that card
//!   usually has.
//!
//! Every check flags for a human; none rejects. Unknown sizes, GPUs and
//! bandwidths leave a check out rather than guess.

use crate::models::LlmModel;
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// A result this far from the median of earlier runs (either way) is flagged.
const BASELINE_RATIO: f64 = 2.0;
/// Slack over the theoretical ceiling before a result is flagged: covers
/// rounding in the bandwidth tables and tags whose quantization is lighter
/// than the bytes-per-weight assumed.
const CEILING_SLACK: f64 = 1.1;
/// Reported VRAM per card this far from the usual size is flagged.
const VRAM_TOLERANCE: f64 = 0.25;
/// Below this a discrete card's VRAM is a misdetection, not a real card.
const MIN_PLAUSIBLE_VRAM_GB: f64 = 1.0;
/// Bytes per weight assumed when a tag names no quantization: 4-bit, the
/// default for Ollama, MLX community and most GGUF downloads. Lighter
/// quantizations name themselves in the tag.
const DEFAULT_BYTES_PER_WEIGHT: f64 = 0.5;

/// One submission file: its repo path and parsed JSON.
pub struct Submission {
    pub path: String,
    pub payload: Value,
}

/// The review of one result in a submission.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultReview {
    pub model: String,
    pub provider: String,
    pub avg_tps: f64,
    /// Median avg tok/s and run count of earlier submissions on the same
    /// hardware for the same model tag.
    pub earlier: Option<(f64, usize)>,
    /// The most this hardware could generate for this model, and how it was
    /// worked out.
    pub ceiling: Option<Ceiling>,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ceiling {
    pub tps: f64,
    pub bandwidth_gbps: f64,
    pub gb_per_token: f64,
}

/// The review of one submission file.
#[derive(Debug, Clone, PartialEq)]
pub struct FileReview {
    pub path: String,
    pub hardware: String,
    pub flags: Vec<String>,
    pub results: Vec<ResultReview>,
}

impl FileReview {
    /// Every flag in the file: hardware first, then per result.
    pub fn all_flags(&self) -> Vec<String> {
        let mut out = self.flags.clone();
        for r in &self.results {
            out.extend(r.flags.iter().map(|f| format!("{}: {f}", r.model)));
        }
        out
    }
}

/// Review `new` submissions against the `earlier` ones already in the repo.
pub fn review(new: &[Submission], earlier: &[Submission], models: &[LlmModel]) -> Vec<FileReview> {
    let mut history: HashMap<String, Vec<f64>> = HashMap::new();
    for s in earlier {
        let hw = &s.payload["hardware"];
        for r in results(&s.payload) {
            if let (Some(model), Some(tps)) = (r["model"].as_str(), r["avgTps"].as_f64()) {
                history.entry(group_key(hw, model)).or_default().push(tps);
            }
        }
    }
    for runs in history.values_mut() {
        runs.sort_by(|a, b| a.partial_cmp(b).expect("tok/s values are finite"));
    }

    // Sizing a tag scans the whole catalog; a sweep repeats tags often.
    let mut sizes = HashMap::new();
    new.iter()
        .map(|s| review_file(s, &history, models, &mut sizes))
        .collect()
}

fn review_file(
    s: &Submission,
    history: &HashMap<String, Vec<f64>>,
    models: &[LlmModel],
    sizes: &mut HashMap<String, Option<f64>>,
) -> FileReview {
    let hw = &s.payload["hardware"];
    let gpu_name = hw["hardwareName"].as_str();
    let gpu_count = hw["gpuCount"].as_u64().unwrap_or(0).max(1);
    let unified = hw["unifiedMemory"].as_bool().unwrap_or(false);

    let mut flags = Vec::new();
    if let Some(flag) = vram_flag(hw) {
        flags.push(flag);
    }

    // Single-stream decode reads weights from VRAM (or the unified pool).
    // Tensor parallelism can spread that read over every card, so count them
    // all: the ceiling only has to be an upper bound.
    let bandwidth = gpu_name
        .and_then(crate::hardware::gpu_memory_bandwidth_gbps)
        .map(|bw| if unified { bw } else { bw * gpu_count as f64 });

    let results = results(&s.payload)
        .filter_map(|r| {
            let model = r["model"].as_str()?.to_string();
            let avg_tps = r["avgTps"].as_f64()?;
            let provider = r["provider"].as_str().unwrap_or("").to_string();
            let mut flags = Vec::new();

            let earlier = history
                .get(&group_key(hw, &model))
                .map(|runs| (median(runs), runs.len()));
            if let Some((median, n)) = earlier
                && median > 0.0
            {
                let ratio = avg_tps / median;
                if !(1.0 / BASELINE_RATIO..=BASELINE_RATIO).contains(&ratio) {
                    let runs = if n == 1 { "run" } else { "runs" };
                    flags.push(format!(
                        "{avg_tps:.1} tok/s is {} the median of {n} earlier {runs} \
                         on this hardware ({median:.1} tok/s)",
                        ratio_label(ratio),
                    ));
                }
            }

            let gb = *sizes
                .entry(model.clone())
                .or_insert_with(|| gb_per_token(&model, models));
            let ceiling = bandwidth.zip(gb).map(|(bw, gb)| Ceiling {
                tps: bw / gb,
                bandwidth_gbps: bw,
                gb_per_token: gb,
            });
            if let Some(c) = &ceiling
                && avg_tps > c.tps * CEILING_SLACK
            {
                // Earlier runs that agree point at the model, not this
                // submission: it reads fewer bytes than its tag suggests.
                let why = match earlier {
                    Some((median, n)) if avg_tps / median <= BASELINE_RATIO => {
                        let runs = if n == 1 { "run agrees" } else { "runs agree" };
                        format!(
                            "{n} earlier {runs}, so the model probably reads less per token \
                             than its tag suggests (MoE, or built-in speculative decoding)"
                        )
                    }
                    _ => "run on faster hardware, or not single-stream generation?".to_string(),
                };
                flags.push(format!(
                    "{avg_tps:.1} tok/s is above the {:.0} tok/s this hardware's memory allows \
                     ({:.0} GB/s, {:.2} GB of weights read per token): {why}",
                    c.tps, c.bandwidth_gbps, c.gb_per_token
                ));
            }

            Some(ResultReview {
                model,
                provider,
                avg_tps,
                earlier,
                ceiling,
                flags,
            })
        })
        .collect();

    FileReview {
        path: s.path.clone(),
        hardware: hardware_label(hw),
        flags,
        results,
    }
}

fn results(payload: &Value) -> impl Iterator<Item = &Value> {
    payload["results"].as_array().into_iter().flatten()
}

/// Runs compare when the GPU (or, without one, the CPU), the GPU count and
/// the model tag all match.
fn group_key(hw: &Value, model: &str) -> String {
    let device = hw["hardwareName"]
        .as_str()
        .or_else(|| hw["cpu"].as_str())
        .unwrap_or("")
        .to_lowercase();
    format!(
        "{device}\u{0}{}\u{0}{}",
        hw["gpuCount"].as_u64().unwrap_or(0),
        model.to_lowercase()
    )
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

fn ratio_label(ratio: f64) -> String {
    if ratio >= 1.0 {
        format!("{ratio:.1}×")
    } else {
        format!("1/{:.1} of", 1.0 / ratio)
    }
}

fn hardware_label(hw: &Value) -> String {
    let name = hw["hardwareName"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{} (CPU only)", hw["cpu"].as_str().unwrap_or("unknown CPU")));
    let count = hw["gpuCount"].as_u64().unwrap_or(0);
    let count = if count > 1 {
        format!(" ×{count}")
    } else {
        String::new()
    };
    let memory = match (hw["unifiedMemory"].as_bool(), hw["vramGb"].as_f64()) {
        (Some(true), Some(gb)) => format!(", {gb:.0} GB unified"),
        (_, Some(gb)) => format!(", {gb:.1} GB VRAM"),
        _ => String::new(),
    };
    format!("{name}{count}{memory}")
}

/// Flag a discrete card whose reported VRAM is implausible, or far from what
/// that card usually has.
fn vram_flag(hw: &Value) -> Option<String> {
    if hw["unifiedMemory"].as_bool().unwrap_or(false) {
        return None;
    }
    let name = hw["hardwareName"].as_str()?;
    let total = hw["vramGb"].as_f64()?;
    let count = hw["gpuCount"].as_u64().unwrap_or(1).max(1);
    let per_card = total / count as f64;
    if per_card < MIN_PLAUSIBLE_VRAM_GB {
        return Some(format!(
            "reports {per_card:.1} GB of VRAM per card for {name}: VRAM was probably misdetected"
        ));
    }
    // Only cards the VRAM table knows by name: a per-family guess is no
    // basis for a flag.
    let usual = crate::hardware::known_vram_from_name(name)?;
    if usual > 0.0 && ((per_card - usual) / usual).abs() > VRAM_TOLERANCE {
        let cards = if count > 1 {
            format!(" ({total:.1} GB over {count} GPUs)")
        } else {
            String::new()
        };
        return Some(format!(
            "reports {per_card:.1} GB of VRAM per card{cards}, where a {name} usually has {usual:.0} GB: \
             a variant, mixed GPUs, or misdetection?"
        ));
    }
    None
}

/// GB of weights read to generate one token, at the lightest plausible size.
///
/// The size comes from the tag (`llama3.1:8b`, `qwen3:30b-a3b`, `e4b`); a tag
/// without one (`mistral:latest`) gets no ceiling, since an alias can stand
/// for any size. A tag often hides that a model is a mixture of experts
/// (`qwen3.6:35b` is 35B-A3B), so when any catalog model of the same family
/// and size is a MoE, its active size is used. The ceiling only has to be an
/// upper bound, so every ambiguity resolves to the smaller size. `None` for
/// speculative-decoding tags, which can rightly beat single-stream
/// generation.
fn gb_per_token(tag: &str, models: &[LlmModel]) -> Option<f64> {
    if is_speculative(tag) {
        return None;
    }
    let size_b = tag_active_params_b(tag)?;
    let active_b = family_moe_active_b(tag, size_b, models).map_or(size_b, |a| a.min(size_b));
    (active_b > 0.0).then(|| active_b * bytes_per_weight(tag))
}

fn is_speculative(tag: &str) -> bool {
    let lower = tag.to_lowercase();
    ["mtp", "eagle", "medusa", "draft", "speculative", "dflash"]
        .iter()
        .any(|n| lower.contains(n))
}

/// The active size of the tag's model when the catalog says it is a MoE.
///
/// Candidates share a family word with the tag (`qwen36`, `nemotron`,
/// `ornith`) and have the tag's size in their name. Popular families carry
/// junk entries (a dense Qwen3-8B has a few "8B-A1B" merges next to it), so
/// the model counts as a MoE only when most candidates are, and the median
/// of their active sizes is used. Active sizes come from the name (`-A3B`)
/// or, failing that, the recorded active parameters.
fn family_moe_active_b(tag: &str, size_b: f64, models: &[LlmModel]) -> Option<f64> {
    let words = family_words(tag);
    if words.is_empty() {
        return None;
    }
    let mut candidates = 0usize;
    let mut moe_votes = 0usize;
    let mut actives: Vec<f64> = Vec::new();
    for m in models {
        let squashed = squash(&m.name);
        if !words.iter().any(|w| squashed.contains(w.as_str()))
            || !name_sizes_b(&m.name).any(|s| (s - size_b).abs() < 0.05)
        {
            continue;
        }
        candidates += 1;
        let from_name = active_suffix_b(&m.name);
        if m.is_moe || from_name.is_some() {
            moe_votes += 1;
        }
        let recorded = m
            .active_parameters
            .filter(|_| m.is_moe)
            .map(|p| p as f64 / 1e9);
        // A recorded figure far below the size is a scraping error (some
        // entries record thousands of parameters), not a model.
        if let Some(active) = from_name
            .or(recorded)
            .filter(|a| *a >= size_b * 0.01 && *a < size_b)
        {
            actives.push(active);
        }
    }
    if moe_votes * 2 <= candidates || actives.is_empty() {
        return None;
    }
    actives.sort_by(|a, b| a.partial_cmp(b).expect("sizes are finite"));
    Some(median(&actives))
}

/// Words that name a model family in a tag, squashed to letters and digits:
/// `deepreinforce-ai_Ornith-1.0-35B-Q4_K_M.gguf` → `deepreinforce`, `ornith`;
/// `qwen3.6:35b-mlx` → `qwen36`.
fn family_words(tag: &str) -> Vec<String> {
    const NOISE: [&str; 14] = [
        "latest",
        "instruct",
        "chat",
        "mlx",
        "gguf",
        "awq",
        "gptq",
        "base",
        "preview",
        "coder",
        "thinking",
        "reasoning",
        "uncensored",
        "abliterated",
    ];
    let lower = tag.to_lowercase();
    let last = lower.rsplit('/').next().unwrap_or(&lower);
    let last = last.trim_end_matches(".gguf");
    let size = size_regex();
    last.split([':', '_', '-', ' '])
        .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
        .filter(|w| !size.is_match(w) && !NOISE.contains(w))
        .filter(|w| bytes_per_weight(w) == DEFAULT_BYTES_PER_WEIGHT)
        .map(squash)
        .filter(|w| w.len() >= 3)
        .collect()
}

fn squash(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect()
}

fn size_regex() -> &'static Regex {
    static SIZE: OnceLock<Regex> = OnceLock::new();
    SIZE.get_or_init(|| {
        Regex::new(r"(?:^|[^a-z0-9.])e?(\d+(?:\.\d+)?)b(?:[^a-z0-9]|$)").expect("valid regex")
    })
}

/// Every size written in a model name: `Qwen3.6-35B-A3B` → 35, 3.
fn name_sizes_b(name: &str) -> impl Iterator<Item = f64> {
    let lower = name.to_lowercase();
    size_regex()
        .captures_iter(&lower)
        .filter_map(|c| c[1].parse::<f64>().ok())
        .collect::<Vec<_>>()
        .into_iter()
}

/// The active size a MoE name states: `Qwen3.6-35B-A3B` → 3.
fn active_suffix_b(name: &str) -> Option<f64> {
    static ACTIVE: OnceLock<Regex> = OnceLock::new();
    let active = ACTIVE.get_or_init(|| {
        Regex::new(r"(?:^|[^a-z0-9])a(\d+(?:\.\d+)?)b(?:[^a-z0-9]|$)").expect("valid regex")
    });
    active
        .captures(&name.to_lowercase())
        .and_then(|c| c[1].parse().ok())
}

/// Active size written in the tag itself: `qwen3:30b-a3b` → 3,
/// `llama3.1:8b` → 8, `Qwen2.5-0.5B-Instruct` → 0.5, `gemma4:e4b` → 4.
fn tag_active_params_b(tag: &str) -> Option<f64> {
    active_suffix_b(tag).or_else(|| {
        name_sizes_b(tag)
            .filter(|s| *s > 0.0)
            .min_by(|a, b| a.partial_cmp(b).expect("sizes are finite"))
    })
}

/// Bytes per weight from the quantization a tag names, else 4-bit.
fn bytes_per_weight(tag: &str) -> f64 {
    let lower = tag.to_lowercase();
    let has = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));
    if has(&["iq1", "tq1", "1bit", "1.58bit", "bitnet"]) {
        0.2
    } else if has(&["q2", "iq2", "2bit", "tq2"]) {
        0.25
    } else if has(&["q3", "iq3", "3bit"]) {
        0.375
    } else if has(&[
        "q4", "iq4", "4bit", "int4", "awq", "gptq", "fp4", "nf4", "w4a16",
    ]) {
        0.5
    } else if has(&["q5", "5bit"]) {
        0.625
    } else if has(&["q6", "6bit"]) {
        0.75
    } else if has(&["q8", "8bit", "int8", "fp8"]) {
        1.0
    } else if has(&["fp16", "f16", "bf16"]) {
        2.0
    } else {
        DEFAULT_BYTES_PER_WEIGHT
    }
}

/// The review as Markdown, for a CI job summary or a PR comment.
pub fn render_markdown(reviews: &[FileReview]) -> String {
    let total: usize = reviews.iter().map(|r| r.results.len()).sum();
    let flagged: usize = reviews.iter().map(|r| r.all_flags().len()).sum();
    let mut out = String::from("## Community benchmark review\n\n");
    if flagged == 0 {
        out.push_str(&format!(
            "No flags across {total} result{}. Each was compared with earlier runs on the same \
             hardware where there are any, and with the speed its memory bandwidth allows.\n",
            if total == 1 { "" } else { "s" }
        ));
    } else {
        out.push_str(&format!(
            "**{flagged} flag{} across {total} result{}.** Flags are for the reviewer to judge; \
             none fails the check.\n",
            if flagged == 1 { "" } else { "s" },
            if total == 1 { "" } else { "s" }
        ));
    }

    for file in reviews {
        out.push_str(&format!("\n### `{}`\n\n{}\n\n", file.path, file.hardware));
        for flag in &file.flags {
            out.push_str(&format!("> ⚠️ {flag}\n\n"));
        }
        out.push_str("| Model | Provider | tok/s | Earlier runs here | Ceiling | |\n");
        out.push_str("| --- | --- | ---: | ---: | ---: | --- |\n");
        for r in &file.results {
            let earlier = r
                .earlier
                .map(|(m, n)| format!("{m:.1} (n={n})"))
                .unwrap_or_else(|| "none".to_string());
            let ceiling = r
                .ceiling
                .as_ref()
                .map(|c| format!("{:.0}", c.tps))
                .unwrap_or_else(|| "unknown".to_string());
            let mark = if r.flags.is_empty() { "" } else { "⚠️" };
            out.push_str(&format!(
                "| `{}` | {} | {:.1} | {earlier} | {ceiling} | {mark} |\n",
                r.model.replace('|', "\\|"),
                r.provider,
                r.avg_tps
            ));
        }
        let notes: Vec<String> = file
            .results
            .iter()
            .flat_map(|r| {
                r.flags
                    .iter()
                    .map(move |f| format!("- ⚠️ `{}`: {f}", r.model))
            })
            .collect();
        if !notes.is_empty() {
            out.push('\n');
            out.push_str(&notes.join("\n"));
            out.push('\n');
        }
    }
    out.push_str(
        "\n<sub>Ceiling: memory bandwidth ÷ GB of active weights per token, at the tag's \
         quantization or 4-bit when it names none. \"unknown\" means the GPU or model size \
         is not recognized.</sub>\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn submission(path: &str, hw: Value, results: Value) -> Submission {
        Submission {
            path: path.to_string(),
            payload: json!({ "hardware": hw, "results": results }),
        }
    }

    fn rtx_3090() -> Value {
        json!({
            "cpu": "AMD Ryzen 9 5950X", "hardwareName": "NVIDIA GeForce RTX 3090",
            "gpuCount": 1, "unifiedMemory": false, "vramGb": 24.0
        })
    }

    fn run(model: &str, tps: f64) -> Value {
        json!({ "model": model, "provider": "ollama", "avgTps": tps })
    }

    #[test]
    fn a_result_far_from_earlier_runs_is_flagged() {
        let earlier = [
            submission("a.json", rtx_3090(), json!([run("llama3.1:8b", 100.0)])),
            submission("b.json", rtx_3090(), json!([run("llama3.1:8b", 110.0)])),
        ];
        let new = [submission(
            "c.json",
            rtx_3090(),
            json!([run("llama3.1:8b", 40.0), run("LLAMA3.1:8B", 104.0)]),
        )];
        let review = review(&new, &earlier, &[]);
        let rows = &review[0].results;

        assert_eq!(rows[0].earlier, Some((105.0, 2)));
        assert_eq!(rows[0].flags.len(), 1, "{:?}", rows[0].flags);
        assert!(
            rows[0].flags[0].contains("1/2.6 of the median of 2 earlier runs"),
            "{:?}",
            rows[0].flags
        );
        assert!(rows[1].flags.is_empty(), "tags compare case-insensitively");
    }

    #[test]
    fn other_hardware_and_gpu_counts_are_not_compared() {
        let mut two_cards = rtx_3090();
        two_cards["gpuCount"] = json!(2);
        two_cards["vramGb"] = json!(48.0);
        let earlier = [submission(
            "a.json",
            two_cards,
            json!([run("llama3.1:8b", 100.0)]),
        )];
        let new = [submission(
            "b.json",
            rtx_3090(),
            json!([run("llama3.1:8b", 30.0)]),
        )];

        assert_eq!(review(&new, &earlier, &[])[0].results[0].earlier, None);
    }

    #[test]
    fn a_result_above_the_bandwidth_ceiling_is_flagged() {
        // RTX 3090: 936 GB/s. An 8B model at 4-bit reads 4 GB per token, so
        // the ceiling is 234 tok/s.
        let new = [submission(
            "a.json",
            rtx_3090(),
            json!([run("llama3.1:8b", 120.0), run("llama3.1:8b", 400.0)]),
        )];
        let rows = &review(&new, &[], &[])[0].results;
        let ceiling = rows[0].ceiling.as_ref().expect("known card and size");

        assert!((ceiling.tps - 234.0).abs() < 1.0, "{ceiling:?}");
        assert!(rows[0].flags.is_empty());
        assert_eq!(rows[1].flags.len(), 1);
        assert!(
            rows[1].flags[0].contains("above the 234 tok/s"),
            "{:?}",
            rows[1].flags
        );
    }

    #[test]
    fn moe_tags_are_sized_by_their_active_parameters() {
        assert_eq!(tag_active_params_b("qwen3:30b-a3b"), Some(3.0));
        assert_eq!(tag_active_params_b("llama3.1:8b"), Some(8.0));
        assert_eq!(tag_active_params_b("Qwen2.5-0.5B-Instruct-GGUF"), Some(0.5));
        assert_eq!(tag_active_params_b("gemma4:e4b"), Some(4.0));
        assert_eq!(tag_active_params_b("mistral:latest"), None);
    }

    #[test]
    fn the_tags_quantization_sets_the_bytes_per_weight() {
        assert_eq!(bytes_per_weight("llama3.1:8b"), 0.5);
        assert_eq!(bytes_per_weight("llama3.1:8b-instruct-q8_0"), 1.0);
        assert_eq!(bytes_per_weight("Qwen3-8B-UD-Q2_K_XL.gguf"), 0.25);
        assert_eq!(bytes_per_weight("Qwen/Qwen3-8B-FP8"), 1.0);
        assert_eq!(bytes_per_weight("model-bf16"), 2.0);
    }

    #[test]
    fn unknown_gpus_and_sizes_leave_the_ceiling_out() {
        let mut cpu_only = rtx_3090();
        cpu_only["hardwareName"] = Value::Null;
        let new = [
            submission("a.json", cpu_only, json!([run("llama3.1:8b", 9999.0)])),
            submission("b.json", rtx_3090(), json!([run("mistral:latest", 9999.0)])),
        ];
        for file in review(&new, &[], &[]) {
            assert_eq!(file.results[0].ceiling, None);
            assert!(file.results[0].flags.is_empty());
        }
    }

    #[test]
    fn implausible_vram_is_flagged() {
        let mut tiny = rtx_3090();
        tiny["vramGb"] = json!(0.5);
        assert!(vram_flag(&tiny).expect("flagged").contains("misdetected"));

        let mut odd = rtx_3090();
        odd["vramGb"] = json!(12.0);
        assert!(
            vram_flag(&odd)
                .expect("flagged")
                .contains("usually has 24 GB")
        );

        let mut pair = rtx_3090();
        pair["gpuCount"] = json!(2);
        pair["vramGb"] = json!(48.0);
        assert_eq!(vram_flag(&pair), None, "VRAM is compared per card");
        assert_eq!(vram_flag(&rtx_3090()), None);

        let mut unified = rtx_3090();
        unified["unifiedMemory"] = json!(true);
        unified["vramGb"] = json!(0.5);
        assert_eq!(
            vram_flag(&unified),
            None,
            "a unified pool is RAM, not a card"
        );
    }

    fn catalog_model(name: &str, params: &str, active: Option<u64>) -> LlmModel {
        serde_json::from_value(json!({
            "name": name, "provider": "test", "parameter_count": params,
            "min_ram_gb": 1.0, "recommended_ram_gb": 2.0, "min_vram_gb": 1.0,
            "quantization": "Q4_K_M", "context_length": 4096, "use_case": "General",
            "is_moe": active.is_some(), "active_parameters": active
        }))
        .expect("test model deserializes")
    }

    #[test]
    fn a_tag_that_hides_a_moe_is_sized_by_its_family_in_the_catalog() {
        let catalog = [
            catalog_model("Qwen/Qwen3.6-35B-A3B", "35B", None),
            catalog_model("crucible-labs/Ornith-1.0-35B", "35B", Some(2_900_000_000)),
            // Garbage active counts in scraped entries are ignored.
            catalog_model("someone/Ornith-1.0-35B-junk", "35B", Some(52_983)),
            catalog_model("meta-llama/Llama-3.1-8B-Instruct", "8B", None),
        ];

        assert_eq!(gb_per_token("qwen3.6:35b-mlx", &catalog), Some(1.5));
        assert_eq!(
            gb_per_token("deepreinforce-ai_Ornith-1.0-35B-Q4_K_M.gguf", &catalog),
            Some(1.45)
        );
        assert_eq!(gb_per_token("llama3.1:8b", &catalog), Some(4.0));
        // Same family, other size: not the same model.
        assert_eq!(gb_per_token("qwen3.6:27b", &catalog), Some(13.5));
    }

    #[test]
    fn a_few_moe_merges_do_not_make_a_dense_family_a_moe() {
        let catalog = [
            catalog_model("Qwen/Qwen3-8B", "8B", None),
            catalog_model("someone/Qwen3-8B-Instruct", "8B", None),
            catalog_model("merger/LFM2-8B-A1B-Qwen3-Distill", "8B", None),
        ];
        assert_eq!(gb_per_token("qwen3:8b", &catalog), Some(4.0));
    }

    #[test]
    fn aliases_and_speculative_decoding_get_no_ceiling() {
        assert_eq!(gb_per_token("deepseek-r1:latest", &[]), None);
        assert_eq!(gb_per_token("qwen3.6:27b-mtp-q8_0", &[]), None);
        assert_eq!(gb_per_token("Qwen3.6-35B-A3B-DFlash", &[]), None);
    }

    #[test]
    fn markdown_lists_every_result_and_its_flags() {
        let new = [submission(
            "x/a.json",
            rtx_3090(),
            json!([run("llama3.1:8b", 400.0)]),
        )];
        let md = render_markdown(&review(&new, &[], &[]));

        assert!(md.contains("**1 flag across 1 result.**"), "{md}");
        assert!(md.contains("### `x/a.json`"), "{md}");
        assert!(
            md.contains("| `llama3.1:8b` | ollama | 400.0 | none | 234 | ⚠️ |"),
            "{md}"
        );
    }
}
