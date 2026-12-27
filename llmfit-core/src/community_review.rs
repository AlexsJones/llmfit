//! Review aids for community benchmark submissions.
//!
//! The submission validator (`scripts/validate_community_benchmarks.py`)
//! checks that a file is well formed. It cannot tell whether the numbers are
//! believable, and a reviewer reading one PR's files has nothing to compare
//! them with. This module supplies that comparison for every result:
//!
//! - **Earlier runs**: the median of runs already in the repo on the same
//!   hardware (GPU name and count, and for a cluster its layout) for the same
//!   model tag.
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
            if let (Some(model), Some(tps)) = (r["model"].as_str(), r["avgTps"].as_f64())
                && let Some(key) = group_key(hw, model, &r["serving"])
            {
                history.entry(key).or_default().push(tps);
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
    // Tensor parallelism can spread that read over every memory pool, so
    // count them all: the ceiling only has to be an upper bound. A discrete
    // card is its own pool; a unified machine has one however many GPUs it
    // reports, and a cluster of them has one per node.
    let pools = if unified {
        hw["cluster"]["nodeCount"].as_u64().unwrap_or(1).max(1)
    } else {
        gpu_count
    };
    let bandwidth = gpu_name
        .and_then(crate::hardware::gpu_memory_bandwidth_gbps)
        .map(|bw| bw * pools as f64);

    let results = results(&s.payload)
        .filter_map(|r| {
            let model = r["model"].as_str()?.to_string();
            let avg_tps = r["avgTps"].as_f64()?;
            let provider = r["provider"].as_str().unwrap_or("").to_string();
            let mut flags = Vec::new();

            let earlier = group_key(hw, &model, &r["serving"])
                .and_then(|key| history.get(&key))
                .map(|runs| (median(runs), runs.len()));
            if let Some((median, n)) = earlier
                && median > 0.0
            {
                let ratio = avg_tps / median;
                if !near_baseline(ratio) {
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
                // Earlier runs that are above the ceiling too point at the
                // model, not this submission: it reads fewer bytes than its
                // tag suggests.
                let why = match earlier {
                    Some((median, n)) if median > c.tps && near_baseline(avg_tps / median) => {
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
                model: printable(&model),
                provider: printable(&provider),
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

/// Whether a result is within [`BASELINE_RATIO`] of the earlier median,
/// either way.
fn near_baseline(ratio: f64) -> bool {
    (1.0 / BASELINE_RATIO..=BASELINE_RATIO).contains(&ratio)
}

/// Submitted text made safe to print on one line inside a Markdown code span.
/// A line break in a model tag would otherwise break the table, or start a
/// log line that GitHub Actions reads as a workflow command.
fn printable(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '`' => '\'',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect()
}

/// Runs compare when the GPU, the GPU count and the model tag all match. The
/// CPU stands in for a missing GPU, and joins a GPU name without a model
/// number (`AMD GPU`, `Intel(R) Graphics`), which any number of different
/// GPUs report. Cluster runs must also share the node layout (in any node
/// order) and the way the model was split over it; `None` when a cluster run
/// does not say how, since it then compares with nothing.
fn group_key(hw: &Value, model: &str, serving: &Value) -> Option<String> {
    let cpu = hw["cpu"].as_str().unwrap_or("");
    let device = match hw["hardwareName"].as_str() {
        Some(gpu) if gpu.contains(|c: char| c.is_ascii_digit()) => gpu.to_lowercase(),
        Some(gpu) => format!("{gpu}\u{0}{cpu}").to_lowercase(),
        None => cpu.to_lowercase(),
    };
    let cluster = &hw["cluster"];
    let layout = if cluster.is_object() {
        let mut per_node: Vec<u64> = cluster["gpusPerNode"]
            .as_array()?
            .iter()
            .filter_map(Value::as_u64)
            .collect();
        per_node.sort_unstable();
        format!(
            "{} nodes {per_node:?} TP={} PP={}",
            cluster["nodeCount"].as_u64()?,
            serving["tpSize"].as_u64()?,
            serving["ppSize"].as_u64()?
        )
    } else {
        String::new()
    };
    Some(format!(
        "{device}\u{0}{}\u{0}{layout}\u{0}{}",
        hw["gpuCount"].as_u64().unwrap_or(0),
        model.to_lowercase()
    ))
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
        .map(printable)
        .unwrap_or_else(|| {
            let cpu = hw["cpu"].as_str().unwrap_or("unknown CPU");
            format!("{} (CPU only)", printable(cpu))
        });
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
    let name = printable(hw["hardwareName"].as_str()?);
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
    let usual = crate::hardware::known_vram_from_name(&name)?;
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
/// (`qwen3.6:35b` is 35B-A3B), so when most catalog models of the same family
/// and size are MoE, their active size is used. A tag that states its active
/// size (`30b-a3b`) is taken at its word. `None` for
/// speculative-decoding tags, which can rightly beat single-stream
/// generation.
fn gb_per_token(tag: &str, models: &[LlmModel]) -> Option<f64> {
    if is_speculative(tag) {
        return None;
    }
    let active_b = match active_suffix_b(tag) {
        Some(active) => active,
        None => {
            let size_b = tag_size_b(tag)?;
            family_moe_active_b(tag, size_b, models).map_or(size_b, |a| a.min(size_b))
        }
    };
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
        .filter(|w| quant_bytes_per_weight(w).is_none())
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

/// Every total size written in a model name: `Qwen3.6-35B-A3B` → 35. The
/// active size is [`active_suffix_b`]'s.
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

/// Size written in the tag, the smallest when it writes several:
/// `llama3.1:8b` → 8, `Qwen2.5-0.5B-Instruct` → 0.5, `gemma4:e4b` → 4.
fn tag_size_b(tag: &str) -> Option<f64> {
    name_sizes_b(tag)
        .filter(|s| *s > 0.0)
        .min_by(|a, b| a.partial_cmp(b).expect("sizes are finite"))
}

/// Bytes per weight from the quantization a tag names, else 4-bit.
fn bytes_per_weight(tag: &str) -> f64 {
    quant_bytes_per_weight(tag).unwrap_or(DEFAULT_BYTES_PER_WEIGHT)
}

/// Bytes per weight of the quantization a tag names, if it names one.
fn quant_bytes_per_weight(tag: &str) -> Option<f64> {
    let lower = tag.to_lowercase();
    let has = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));
    let bytes = if has(&["iq1", "tq1", "1bit", "1.58bit", "bitnet"]) {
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
        return None;
    };
    Some(bytes)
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
        // The label keeps submitted text off the start of the line, where
        // Actions would read a name like `::warning::` as a command.
        out.push_str(&format!(
            "\n### `{}`\n\nHardware: {}\n\n",
            file.path, file.hardware
        ));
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
        assert_eq!(gb_per_token("qwen3:30b-a3b", &[]), Some(1.5));
        assert_eq!(tag_size_b("llama3.1:8b"), Some(8.0));
        assert_eq!(tag_size_b("Qwen2.5-0.5B-Instruct-GGUF"), Some(0.5));
        assert_eq!(tag_size_b("gemma4:e4b"), Some(4.0));
        assert_eq!(tag_size_b("mistral:latest"), None);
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
    fn a_stated_active_size_is_not_shrunk_by_the_catalog() {
        // The catalog has a smaller MoE of the family whose total size equals
        // the tag's active size.
        let catalog = [catalog_model("x/Mellum2-2.5B-A0.5B", "2.5B", None)];
        assert_eq!(
            gb_per_token("Mellum2-12B-A2.5B-Instruct-Q4_K_M.gguf", &catalog),
            Some(1.25)
        );
    }

    #[test]
    fn a_quantization_is_not_a_family_word() {
        let catalog = [catalog_model("x/LFM2-8B-A1B-4bit", "8B", None)];
        assert_eq!(
            gb_per_token("Apertus-8B-Instruct-2509-4bit", &catalog),
            Some(4.0)
        );
    }

    /// `nodes` DGX Sparks, one GPU each.
    fn gb10_cluster(nodes: u64) -> Value {
        json!({
            "cpu": "Cortex-X925", "hardwareName": "NVIDIA GB10",
            "gpuCount": nodes, "unifiedMemory": true, "vramGb": 121.0 * nodes as f64,
            "cluster": { "nodeCount": nodes, "gpusPerNode": vec![1; nodes as usize] }
        })
    }

    fn served(model: &str, tps: f64, tp: u64, pp: u64) -> Value {
        let mut r = run(model, tps);
        r["serving"] = json!({ "tpSize": tp, "ppSize": pp, "layoutSource": "declared" });
        r
    }

    #[test]
    fn a_unified_cluster_has_one_memory_pool_per_node() {
        let mut two_gpus_one_pool = gb10_cluster(1);
        two_gpus_one_pool["gpuCount"] = json!(2);
        two_gpus_one_pool["cluster"] = Value::Null;
        let new = [
            submission("a.json", gb10_cluster(4), json!([run("llama3.1:8b", 1.0)])),
            submission(
                "b.json",
                two_gpus_one_pool,
                json!([run("llama3.1:8b", 1.0)]),
            ),
        ];
        let bandwidths: Vec<f64> = review(&new, &[], &[])
            .iter()
            .map(|f| f.results[0].ceiling.as_ref().expect("known").bandwidth_gbps)
            .collect();
        assert_eq!(bandwidths, [4.0 * 273.0, 273.0]);
    }

    #[test]
    fn cluster_runs_compare_only_within_the_same_layout() {
        let mut two_per_node = gb10_cluster(4);
        two_per_node["cluster"] = json!({ "nodeCount": 2, "gpusPerNode": [2, 2] });
        let earlier = [
            submission(
                "a.json",
                gb10_cluster(4),
                json!([served("llama3.1:8b", 100.0, 4, 1)]),
            ),
            submission(
                "b.json",
                two_per_node,
                json!([served("llama3.1:8b", 50.0, 4, 1)]),
            ),
        ];
        let new = [submission(
            "c.json",
            gb10_cluster(4),
            json!([
                served("llama3.1:8b", 90.0, 4, 1),
                served("llama3.1:8b", 20.0, 1, 4)
            ]),
        )];
        let rows = &review(&new, &earlier, &[])[0].results;
        assert_eq!(rows[0].earlier, Some((100.0, 1)));
        assert_eq!(rows[1].earlier, None);
    }

    #[test]
    fn cluster_node_order_does_not_matter() {
        let nodes = |per_node: [u64; 2]| {
            let mut hw = gb10_cluster(12);
            hw["cluster"] = json!({ "nodeCount": 2, "gpusPerNode": per_node });
            hw
        };
        let run = || json!([served("llama3.1:8b", 100.0, 4, 3)]);
        let earlier = [submission("a.json", nodes([4, 8]), run())];
        let new = [submission("b.json", nodes([8, 4]), run())];
        assert_eq!(
            review(&new, &earlier, &[])[0].results[0].earlier,
            Some((100.0, 1))
        );
    }

    #[test]
    fn cluster_runs_without_a_serving_layout_are_not_compared() {
        let run = || json!([run("llama3.1:8b", 100.0)]);
        let earlier = [submission("a.json", gb10_cluster(4), run())];
        let new = [submission("b.json", gb10_cluster(4), run())];
        assert_eq!(review(&new, &earlier, &[])[0].results[0].earlier, None);
    }

    #[test]
    fn a_gpu_name_without_a_model_number_compares_only_on_the_same_cpu() {
        let generic = |cpu: &str| {
            json!({
                "cpu": cpu, "hardwareName": "AMD GPU",
                "gpuCount": 1, "unifiedMemory": false, "vramGb": 8.0
            })
        };
        let earlier = [submission(
            "a.json",
            generic("Ryzen 5 3600"),
            json!([run("llama3.1:8b", 10.0)]),
        )];
        let new = [
            submission(
                "b.json",
                generic("Ryzen 5 3600"),
                json!([run("llama3.1:8b", 10.0)]),
            ),
            submission(
                "c.json",
                generic("Ryzen 9 9950X"),
                json!([run("llama3.1:8b", 90.0)]),
            ),
        ];
        let reviews = review(&new, &earlier, &[]);
        assert_eq!(reviews[0].results[0].earlier, Some((10.0, 1)));
        assert_eq!(reviews[1].results[0].earlier, None);
    }

    #[test]
    fn earlier_runs_agree_only_when_they_are_near_and_above_the_ceiling_too() {
        // The ceiling here is 234 tok/s.
        let over_ceiling = |earlier_tps: f64, tps: f64| {
            let earlier = [submission(
                "a.json",
                rtx_3090(),
                json!([run("llama3.1:8b", earlier_tps)]),
            )];
            let new = [submission(
                "b.json",
                rtx_3090(),
                json!([run("llama3.1:8b", tps)]),
            )];
            review(&new, &earlier, &[])[0].results[0]
                .flags
                .iter()
                .find(|f| f.contains("above the 234 tok/s"))
                .expect("above the ceiling")
                .clone()
        };
        assert!(over_ceiling(390.0, 400.0).contains("1 earlier run agrees"));
        assert!(!over_ceiling(2000.0, 400.0).contains("agree"));
        assert!(!over_ceiling(210.0, 400.0).contains("agree"));
    }

    #[test]
    fn submitted_text_cannot_break_out_of_its_line() {
        let mut hw = rtx_3090();
        hw["hardwareName"] = json!("::warning::RTX 3090\n::error::x");
        let new = [submission(
            "a.json",
            hw,
            json!([run("llama3.1:8b`\n::error::y", 1.0)]),
        )];
        let md = render_markdown(&review(&new, &[], &[]));
        assert!(!md.lines().any(|l| l.starts_with("::")), "{md}");
        assert!(md.contains("| `llama3.1:8b' ::error::y` |"), "{md}");
    }

    #[test]
    fn usual_vram_covers_only_cards_with_one() {
        let card = |name: &str, vram: f64| {
            json!({
                "cpu": "x", "hardwareName": name,
                "gpuCount": 1, "unifiedMemory": false, "vramGb": vram
            })
        };
        for (name, vram) in [
            ("AMD Radeon RX 9070", 15.92),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", 15.99),
            ("AMD Radeon PRO W7900", 47.98),
            ("NVIDIA RTX A1000", 8.0),
            // An integrated GPU's carve-out is a firmware setting.
            ("AMD Radeon 890M Graphics", 4.0),
        ] {
            assert_eq!(vram_flag(&card(name, vram)), None, "{name}");
        }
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
