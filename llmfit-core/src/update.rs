//! Online model database updates via the HuggingFace Hub API.
//!
//! Fetches trending / top-downloaded text-generation models and caches them in
//! `~/.llmfit/hf_models_cache.json` (Linux/macOS) or
//! `%APPDATA%\llmfit\hf_models_cache.json` (Windows).
//!
//! The cache is automatically merged with the embedded model list each time
//! `ModelDatabase::new()` is called, so users immediately benefit from any
//! previously fetched models without needing to rebuild the binary.

use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::models::{Capability, CatalogModel, LlmModel, ModelFormat};

const HF_API: &str = "https://huggingface.co/api/models";

/// Bump this when the `LlmModel` schema changes in a breaking way, or when
/// cached entries must be fetched again to pick up a metadata fix (5: MoE
/// fields for GGUF-only repos, #1325; `llmfit update` skips cached names.
/// 6: parameter counts rounded instead of truncated, so sizes such as
/// "4.1B" are no longer cached as 4,099,999,999 and labelled "4B".
/// 7: `custom_code` and `dataset:` tags no longer make a model a coding one.
/// 8: shared experts sized from the expert width, not the dense layer width.
/// 9: context-length keyword inference matches on token boundaries).
/// A cache written by an older version will be discarded and re-fetched.
const CACHE_VERSION: u32 = 9;

const ACCEPTED_PIPELINES: &[&str] = &[
    "text-generation",
    "image-text-to-text",
    "any-to-any",
    "text-to-speech",
];
const PRIMARY_UPDATE_PIPELINE: &str = "text-generation";

/// Properties requested from the Hub's model-list endpoint.
///
/// `expand[]` switches that endpoint into projection mode: the response then
/// carries `id`, `_id`, the sort key, and *only* the properties named here.
/// Everything else is omitted rather than empty, so this list has to name
/// every field `HfApiModel` reads or those fields silently deserialize as
/// absent. Requesting `gguf` alone dropped `pipeline_tag` and `tags`, which
/// made `is_accepted_pipeline()` reject every entry and cache nothing.
///
/// `license` is deliberately absent: it is not an expandable property (the
/// API rejects it), and `catalog_model_from_hf()` already recovers it from the
/// `license:` prefix in `tags`.
const HF_LIST_EXPAND: &[&str] = &[
    "pipeline_tag",
    "tags",
    "author",
    "createdAt",
    "safetensors",
    "gguf",
    "cardData",
    "downloads",
];

fn pipeline_query_limit(limit: usize, pipeline: &str) -> usize {
    if pipeline == PRIMARY_UPDATE_PIPELINE {
        limit
    } else {
        (limit / ACCEPTED_PIPELINES.len()).max(1)
    }
}

// ── Cache helpers ─────────────────────────────────────────────────────────────

#[derive(serde::Serialize, serde::Deserialize)]
struct CacheEnvelope<T> {
    version: u32,
    models: T,
}

/// Returns the llmfit data directory.
/// Uses the platform-appropriate data directory via the `dirs` crate.
pub fn cache_dir() -> Option<PathBuf> {
    Some(dirs::data_dir()?.join("llmfit"))
}

/// Full path to the cached model list JSON file.
pub fn cache_file() -> Option<PathBuf> {
    Some(cache_dir()?.join("hf_models_cache.json"))
}

/// Load any previously cached models.
///
/// Returns an empty vec if the cache is missing, corrupt, or was written by
/// a different schema version (triggering a silent re-fetch on next update).
pub fn load_cache() -> Vec<LlmModel> {
    load_catalog_cache()
        .into_iter()
        .map(|entry| entry.model)
        .collect()
}

pub(crate) fn load_catalog_cache() -> Vec<CatalogModel> {
    let path = match cache_file() {
        Some(p) if p.exists() => p,
        _ => return vec![],
    };
    let Ok(content) = std::fs::read_to_string(&path) else {
        return vec![];
    };
    match serde_json::from_str::<CacheEnvelope<Vec<CatalogModel>>>(&content) {
        Ok(env) if env.version == CACHE_VERSION => env.models,
        // Version mismatch or old unversioned format — discard stale cache.
        _ => vec![],
    }
}

/// Persist a model list to the cache file, creating the directory if needed.
/// Retains recorded pipeline tags for models with the same exact name.
pub fn save_cache(models: &[LlmModel]) -> Result<(), String> {
    let tags: HashMap<_, _> = load_catalog_cache()
        .into_iter()
        .filter_map(|entry| Some((entry.model.name, entry.pipeline_tag?)))
        .collect();
    let entries: Vec<_> = models
        .iter()
        .map(|model| CatalogModel {
            pipeline_tag: tags.get(&model.name).cloned(),
            model: model.clone(),
        })
        .collect();
    write_cache(&entries)
}

fn write_cache(models: &[CatalogModel]) -> Result<(), String> {
    let path = cache_file().ok_or_else(|| "Cannot determine cache directory".to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Failed to create cache dir: {e}"))?;
    }
    let envelope = CacheEnvelope {
        version: CACHE_VERSION,
        models,
    };
    let json =
        serde_json::to_string_pretty(&envelope).map_err(|e| format!("Serialize error: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Failed to write cache: {e}"))?;
    Ok(())
}

/// Delete the cache file.  Returns the number of models that were removed.
pub fn clear_cache() -> Result<usize, String> {
    let path = match cache_file() {
        Some(p) if p.exists() => p,
        _ => return Ok(0),
    };
    let count = load_cache().len();
    std::fs::remove_file(&path).map_err(|e| format!("Failed to delete cache: {e}"))?;
    Ok(count)
}

// ── HuggingFace API types ─────────────────────────────────────────────────────

#[derive(Deserialize, Debug)]
struct HfApiModel {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(rename = "createdAt", default)]
    created_at: Option<String>,
    /// Exact parameter count when safetensors metadata is available.
    #[serde(default)]
    safetensors: Option<SafetensorsInfo>,
    #[serde(default)]
    license: Option<String>,
    /// GGUF metadata (parameter count, context length) for GGUF-only repos.
    #[serde(default)]
    gguf: Option<GgufInfo>,
    /// Model-card metadata, including the base model for quantized repos.
    #[serde(rename = "cardData", default)]
    card_data: Option<HfCardData>,
    /// Downloads over the last 30 days.
    #[serde(default)]
    downloads: Option<u64>,
}

#[derive(Deserialize, Debug, Default)]
struct HfCardData {
    #[serde(default)]
    base_model: Option<serde_json::Value>,
    #[serde(default)]
    language: serde_json::Value,
}

impl HfApiModel {
    fn single_base_model_id(&self) -> Option<&str> {
        let base_model = self.card_data.as_ref()?.base_model.as_ref()?;
        match base_model {
            serde_json::Value::String(id) if !id.is_empty() => Some(id),
            serde_json::Value::Array(ids) if ids.len() == 1 => {
                ids[0].as_str().filter(|id| !id.is_empty())
            }
            _ => None,
        }
    }
}

#[derive(Deserialize, Debug, Default)]
struct SafetensorsInfo {
    #[serde(default)]
    total: Option<u64>,
    /// Stored element count per dtype. Untyped so that a value that is not
    /// a count does not fail the whole listing parse.
    #[serde(default)]
    parameters: Option<serde_json::Value>,
}

/// The dtype tags the catalog schema and `scripts/scrape_hf_models.py`
/// (`WEIGHT_DTYPE_TAGS`) accept.
const WEIGHT_DTYPE_TAGS: &[&str] = &[
    "F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "I64", "I32", "I16", "I8", "U64", "U32",
    "U16", "U8", "BOOL",
];

/// Stored element count per dtype from safetensors metadata, as the scraper
/// records it: known tags with a positive count, else `None`.
fn weight_dtypes(
    safetensors: Option<&SafetensorsInfo>,
) -> Option<std::collections::BTreeMap<String, u64>> {
    let dtypes: std::collections::BTreeMap<String, u64> = safetensors?
        .parameters
        .as_ref()?
        .as_object()?
        .iter()
        .filter(|(tag, _)| WEIGHT_DTYPE_TAGS.contains(&tag.as_str()))
        .filter_map(|(tag, count)| Some((tag.clone(), count.as_u64().filter(|n| *n > 0)?)))
        .collect();
    (!dtypes.is_empty()).then_some(dtypes)
}

#[derive(Deserialize, Debug, Default)]
struct GgufInfo {
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    context_length: Option<u32>,
}

// ── Parameter extraction ──────────────────────────────────────────────────────

/// Parse "7B" → 7_000_000_000u64, "1.5B" → 1_500_000_000u64, "500M" → 500_000_000u64.
fn parse_param_str(s: &str) -> Option<u64> {
    if let Some(b) = s.strip_suffix('B') {
        let v: f64 = b.parse().ok()?;
        if (0.05..=2_000_000.0).contains(&v) {
            return Some((v * 1_000_000_000.0).round() as u64);
        }
    }
    if let Some(m) = s.strip_suffix('M') {
        let v: f64 = m.parse().ok()?;
        if (1.0..=999_999.0).contains(&v) {
            return Some((v * 1_000_000.0).round() as u64);
        }
    }
    None
}

/// Parse "16E", "128E" → Some(16), Some(128).
fn parse_expert_suffix(s: &str) -> Option<u32> {
    s.strip_suffix('E')?.parse().ok()
}

/// Derive (param_str, params_raw, is_moe, num_experts, active_experts, active_params)
/// from a model identifier string.
fn extract_model_params(
    model_id: &str,
) -> (
    String,
    Option<u64>,
    bool,
    Option<u32>,
    Option<u32>,
    Option<u64>,
) {
    let up = model_id.to_uppercase();
    // Split on typical separators but NOT on '.' so that "1.5B" stays intact.
    let tokens: Vec<&str> = up.split(['-', '/', '_', ' ', ':']).collect();

    // MoE pattern "8X7B": N experts × M params each.
    for tok in &tokens {
        if let Some(x_pos) = tok.find('X') {
            let (left, right) = tok.split_at(x_pos);
            let right = &right[1..]; // skip 'X'
            if let (Ok(n_exp), Some(per_exp)) = (left.parse::<u32>(), parse_param_str(right))
                && (2..=512).contains(&n_exp)
            {
                let total = per_exp.saturating_mul(n_exp as u64);
                let active_exp = 2u32.min(n_exp);
                let active = per_exp.saturating_mul(active_exp as u64);
                let pb = per_exp / 1_000_000_000;
                let s = if pb > 0 {
                    format!("{}x{}B", n_exp, pb)
                } else {
                    format!("{}x{}M", n_exp, per_exp / 1_000_000)
                };
                return (
                    s,
                    Some(total),
                    true,
                    Some(n_exp),
                    Some(active_exp),
                    Some(active),
                );
            }
        }
    }

    // MoE pattern "17B-16E": per-expert params + expert count.
    for window in tokens.windows(2) {
        if let (Some(pb), Some(ne)) = (parse_param_str(window[0]), parse_expert_suffix(window[1]))
            && (2..=512).contains(&ne)
        {
            let total = pb.saturating_mul(ne as u64);
            let ae = 2u32.min(ne);
            let active = pb.saturating_mul(ae as u64);
            let s = format!("{}B", pb / 1_000_000_000);
            return (s, Some(total), true, Some(ne), Some(ae), Some(active));
        }
    }

    // Standard dense model: first matching NB / NM token wins.
    for tok in &tokens {
        if let Some(raw) = parse_param_str(tok) {
            let b = raw / 1_000_000_000;
            let frac = (raw % 1_000_000_000) / 100_000_000;
            let s = if b > 0 {
                if frac > 0 {
                    format!("{}.{}B", b, frac)
                } else {
                    format!("{}B", b)
                }
            } else {
                format!("{}M", raw / 1_000_000)
            };
            return (s, Some(raw), false, None, None, None);
        }
    }

    // Could not parse param count from the model name — mark as unknown rather
    // than silently guessing 7B, which would produce misleading RAM estimates.
    ("Unknown".to_string(), None, false, None, None, None)
}

// ── Use-case inference ────────────────────────────────────────────────────────

/// Tags that contain one of the words `infer_use_case` looks for but don't say
/// what the model is for: `custom_code` means that the repo ships its own
/// Python files, and `dataset:` names what the model was trained on.
fn is_use_case_tag(tag: &str) -> bool {
    tag != "custom_code" && !tag.starts_with("dataset:")
}

fn infer_use_case(model_id: &str, tags: &[String]) -> String {
    let mut lower = model_id.to_lowercase();
    for tag in tags.iter().filter(|tag| is_use_case_tag(tag)) {
        lower.push(' ');
        lower.push_str(&tag.to_lowercase());
    }
    if lower.contains("text-to-speech") {
        "Text-to-speech".to_string()
    } else if lower.contains("embed") || lower.contains("bge") || lower.contains("-e5-") {
        "Embedding".to_string()
    } else if lower.contains("code") || lower.contains("starcoder") || lower.contains("coder") {
        "Code generation".to_string()
    } else if lower.contains("vision")
        || lower.contains("-vl")
        || lower.contains("llava")
        || lower.contains("multimodal")
    {
        "Vision & Language".to_string()
    } else if lower.contains("-r1")
        || lower.contains("reasoning")
        || lower.contains("thinking")
        || lower.contains("qwq")
    {
        "Reasoning & chain-of-thought".to_string()
    } else if lower.contains("instruct") || lower.contains("chat") || lower.contains("assistant") {
        "Chat & instruction following".to_string()
    } else {
        "General text generation".to_string()
    }
}

fn infer_capabilities(pipeline_tag: Option<&str>, use_case: &str) -> Vec<Capability> {
    if pipeline_tag == Some("text-to-speech") || use_case.eq_ignore_ascii_case("text-to-speech") {
        vec![Capability::Audio, Capability::Tts]
    } else {
        vec![]
    }
}

fn normalize_language(value: &str, explicit_field: bool) -> Option<String> {
    let mut lang = value.trim().to_lowercase().replace('_', "-");
    let mut prefixed = false;
    for prefix in ["language:", "languages:", "lang:"] {
        if let Some(stripped) = lang.strip_prefix(prefix) {
            lang = stripped.to_string();
            prefixed = true;
            break;
        }
    }

    let mut parts = lang.split('-');
    let Some(primary) = parts.next() else {
        return None;
    };
    if !primary.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    if primary.len() == 3 && !prefixed && !explicit_field {
        return None;
    }
    if primary.len() != 2 && primary.len() != 3 {
        return None;
    }
    if parts.all(|part| {
        (2..=8).contains(&part.len()) && part.chars().all(|c| c.is_ascii_alphanumeric())
    }) {
        Some(lang)
    } else {
        None
    }
}

fn infer_languages(hf: &HfApiModel) -> Vec<String> {
    let mut languages = Vec::new();
    let mut add = |value: &str, explicit_field| {
        if let Some(lang) = normalize_language(value, explicit_field)
            && !languages.contains(&lang)
        {
            languages.push(lang);
        }
    };
    for tag in &hf.tags {
        add(tag, false);
    }
    if let Some(card) = &hf.card_data {
        let values = match &card.language {
            serde_json::Value::Array(items) => items.as_slice(),
            value => std::slice::from_ref(value),
        };
        for language in values.iter().filter_map(serde_json::Value::as_str) {
            add(language, true);
        }
    }
    languages
}

// ── Context-length inference ──────────────────────────────────────────────────

fn infer_context_length(model_id: &str, params_raw: Option<u64>) -> u32 {
    let low = model_id.to_lowercase();
    let tokens: Vec<&str> = low.split(['-', '/', '_', ' ', ':']).collect();
    for (kw, ctx) in &[
        ("1m", 1_048_576u32),
        ("128k", 131_072),
        ("64k", 65_536),
        ("32k", 32_768),
        ("16k", 16_384),
        ("8k", 8_192),
    ] {
        if tokens.contains(kw) {
            return *ctx;
        }
    }
    if low.contains("llama-4") || low.contains("llama4") {
        return 1_048_576;
    }
    if low.contains("llama-3") || low.contains("llama3") {
        return 131_072;
    }
    if low.contains("qwen2") || low.contains("qwen3") || low.contains("mistral") {
        return 32_768;
    }
    if low.contains("gemma") {
        return 8_192;
    }
    match params_raw {
        Some(p) if p >= 70_000_000_000 => 32_768,
        Some(p) if p >= 13_000_000_000 => 16_384,
        Some(p) if p >= 3_000_000_000 => 8_192,
        _ => 4_096,
    }
}

// ── RAM estimation ────────────────────────────────────────────────────────────

fn estimate_ram(
    params_raw: u64,
    _is_moe: bool,
    _active_params: Option<u64>,
) -> (f64, f64, Option<f64>) {
    let total_b = params_raw as f64 / 1_000_000_000.0;
    // Q2_K bpp ≈ 0.37 → absolute floor
    let min_ram = (total_b * 0.37 + 0.5).max(1.0);
    // Q4_K_M bpp ≈ 0.58 → comfortable default
    let rec_ram = (total_b * 0.58 + 1.0).max(2.0);
    // min_vram uses total params — all MoE experts must be loaded into memory.
    // Active-params optimization only applies to throughput estimation (fit.rs).
    let min_vram = (total_b * 0.58 + 0.5).max(1.0);
    (min_ram, rec_ram, Some(min_vram))
}

// ── HF config.json fetching ───────────────────────────────────────────────────

/// Subset of fields we read from a model's `config.json`. Everything is
/// optional because configs vary wildly across architectures.
#[derive(Deserialize, Debug, Default)]
struct HfConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    num_hidden_layers: Option<u32>,
    #[serde(default)]
    num_attention_heads: Option<u32>,
    #[serde(default)]
    num_key_value_heads: Option<u32>,
    #[serde(default)]
    head_dim: Option<u32>,
    #[serde(default)]
    hidden_size: Option<u32>,
    // MoE architecture fields for bandwidth decomposition
    #[serde(default)]
    vocab_size: Option<u32>,
    #[serde(default)]
    moe_intermediate_size: Option<u32>,
    #[serde(default)]
    intermediate_size: Option<u32>,
    #[serde(default)]
    shared_expert_intermediate_size: Option<u32>,
    #[serde(default)]
    n_shared_experts: Option<u32>,
    // Expert count naming variants
    #[serde(default)]
    n_routed_experts: Option<u32>,
    #[serde(default)]
    num_local_experts: Option<u32>,
    // Untyped: some configs give one count per modality (`[64, 64]`).
    #[serde(default)]
    num_experts: Option<serde_json::Value>,
    #[serde(default)]
    moe_num_experts: Option<serde_json::Value>,
    #[serde(default)]
    num_experts_per_tok: Option<serde_json::Value>,
    #[serde(default)]
    num_experts_per_token: Option<serde_json::Value>,
    #[serde(default)]
    top_k_experts: Option<serde_json::Value>,
    #[serde(default)]
    moe_top_k: Option<serde_json::Value>,
    // Context window. `rope_scaling` stays untyped because its shape varies
    // by rope type and a mismatch must not fail the whole config parse.
    #[serde(default)]
    max_position_embeddings: Option<u64>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    // Untyped like `rope_scaling`: a value that is not a boolean must not
    // fail the whole config parse.
    #[serde(default)]
    tie_word_embeddings: Option<serde_json::Value>,
    // Multi-head Latent Attention. Untyped: configs ship `null` here
    // (DeepSeek-OCR), and a value that is not a count must not fail the parse.
    #[serde(default)]
    kv_lora_rank: Option<serde_json::Value>,
    #[serde(default)]
    qk_rope_head_dim: Option<serde_json::Value>,
    #[serde(default)]
    use_mla: Option<serde_json::Value>,
    // Nested config (Qwen3.5 vision+text models store LLM params under text_config)
    #[serde(default)]
    text_config: Option<Box<HfConfig>>,
    // DeepSeek-VL2 keeps its language model here.
    #[serde(default)]
    language_config: Option<Box<HfConfig>>,
}

/// Fetch a model's `config.json` from the HuggingFace resolve endpoint.
/// Returns `None` on any failure (missing config, network error, parse
/// error). This is best-effort metadata enrichment, not load-bearing.
fn fetch_hf_config(repo_id: &str, token: Option<&str>) -> Option<HfConfig> {
    let url = format!(
        "https://huggingface.co/{}/resolve/main/config.json",
        repo_id
    );
    let req = if let Some(t) = token {
        ureq::get(&url)
            .header("Authorization", &format!("Bearer {}", t))
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(10)))
            .build()
    } else {
        ureq::get(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(10)))
            .build()
    };
    let resp = req.call().ok()?;
    resp.into_body().read_json::<HfConfig>().ok()
}

/// Resolve the context window from a config, checking the top level and then
/// `text_config`. Mirrors `infer_context_length()` in
/// `scripts/scrape_hf_models.py`: when `rope_scaling` names
/// `original_max_position_embeddings`, `max_position_embeddings` is already
/// the scaled window; otherwise a `factor` scales the stated window. `llama3`
/// scaling never changes it: the stated window is the trained context.
fn resolve_context_length(cfg: &HfConfig) -> Option<u32> {
    let sources = [Some(cfg), cfg.text_config.as_deref()];
    for src in sources.into_iter().flatten() {
        let Some(stated) = src.max_position_embeddings.filter(|v| *v > 0) else {
            continue;
        };
        let rope = src.rope_scaling.as_ref();
        let factor = rope
            .and_then(|r| r.get("factor"))
            .and_then(|f| f.as_f64())
            .filter(|f| *f > 1.0);
        let original = rope
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(|o| o.as_u64())
            .filter(|o| *o > 0);
        let llama3 = rope
            .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
            .and_then(|t| t.as_str())
            == Some("llama3");
        let effective = match (factor, original) {
            _ if llama3 => stated,
            (Some(f), Some(o)) => stated.max((o as f64 * f) as u64),
            (Some(f), None) => (stated as f64 * f) as u64,
            _ => stated,
        };
        return Some(u32::try_from(effective).unwrap_or(u32::MAX));
    }
    None
}

/// Whether the output layer reuses the input embedding. Mirrors
/// `extract_arch_metadata()` in `scripts/scrape_hf_models.py`: a `true` at the
/// top level or in `text_config` counts as tied, the side that keeps the
/// table in the GPU estimate. `None` when neither level says.
/// `(kv_lora_rank, qk_rope_head_dim)` of an MLA config, as the scraper's
/// `extract_latent_attention` reads it: the top level, then `text_config`,
/// then `language_config`. A null or zero rank, or `use_mla: false`, is not
/// MLA. A missing or unusable `qk_rope_head_dim` counts as 0.
fn resolve_latent_attention(cfg: &HfConfig) -> Option<(u32, u32)> {
    let count = |value: &Option<serde_json::Value>| {
        value
            .as_ref()
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };
    [
        Some(cfg),
        cfg.text_config.as_deref(),
        cfg.language_config.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find_map(|src| {
        let rank = count(&src.kv_lora_rank).filter(|rank| *rank > 0)?;
        if src.use_mla.as_ref().and_then(serde_json::Value::as_bool) == Some(false) {
            return None;
        }
        Some((rank, count(&src.qk_rope_head_dim).unwrap_or(0)))
    })
}

fn resolve_tie_word_embeddings(cfg: &HfConfig) -> Option<bool> {
    let sources = [Some(cfg), cfg.text_config.as_deref()];
    sources
        .into_iter()
        .flatten()
        .filter_map(|src| src.tie_word_embeddings.as_ref()?.as_bool())
        .reduce(|a, b| a || b)
}

/// A positive count, or the first entry of a per-modality list of counts.
fn positive_count(value: Option<&serde_json::Value>) -> Option<u32> {
    let value = value?;
    let value = value.as_array().map_or(Some(value), |list| list.first())?;
    value
        .as_u64()
        .filter(|n| *n > 0)
        .and_then(|n| u32::try_from(n).ok())
}

impl HfConfig {
    fn expert_count(&self) -> Option<u32> {
        self.num_local_experts
            .filter(|n| *n > 0)
            .or_else(|| positive_count(self.num_experts.as_ref()))
            .or(self.n_routed_experts.filter(|n| *n > 0))
            .or_else(|| positive_count(self.moe_num_experts.as_ref()))
    }

    fn active_expert_count(&self) -> Option<u32> {
        [
            &self.num_experts_per_tok,
            &self.num_experts_per_token,
            &self.top_k_experts,
            &self.moe_top_k,
        ]
        .into_iter()
        .find_map(|v| positive_count(v.as_ref()))
    }
}

/// MoE fields for a model, from config.json's expert counts (top level, then
/// `text_config`), falling back to what the name says when the config does
/// not declare them. Same detection and active-parameter estimate as
/// `scripts/scrape_hf_models.py`, which reads the config first too.
///
/// The config wins even when the name already marks the model as MoE: a name
/// like `Llama-4-Scout-17B-16E` gives the expert count but not how many
/// experts run per token (one for Llama 4, not the name rule's two).
fn moe_from_config(
    from_name: (bool, Option<u32>, Option<u32>, Option<u64>),
    cfg: Option<&HfConfig>,
    total_params: Option<u64>,
) -> (bool, Option<u32>, Option<u32>, Option<u64>) {
    let Some(cfg) = cfg else {
        return from_name;
    };
    let sources = [Some(cfg), cfg.text_config.as_deref()];
    let experts = sources.iter().flatten().find_map(|c| c.expert_count());
    let active = sources
        .iter()
        .flatten()
        .find_map(|c| c.active_expert_count());
    let (Some(experts), Some(active)) = (experts, active) else {
        return from_name;
    };
    // Expert MLPs are taken as ~95% of the weights.
    let active_params = total_params
        .map(|total| {
            let shared = total / 20;
            shared + (total - shared) / u64::from(experts) * u64::from(active)
        })
        .or(from_name.3);
    (true, Some(experts), Some(active), active_params)
}

/// A config that holds only the expert counts read from a GGUF header, so
/// they go through `moe_from_config` like the counts of a `config.json`.
fn config_from_expert_counts(counts: crate::gguf_header::ExpertCounts) -> HfConfig {
    HfConfig {
        num_local_experts: Some(counts.experts),
        num_experts_per_tok: Some(serde_json::Value::from(counts.used)),
        ..HfConfig::default()
    }
}

/// Resolve a `head_dim` value from a config. Prefers the explicit field,
/// otherwise computes `hidden_size / num_attention_heads` when both are
/// available.
fn resolve_head_dim(cfg: &HfConfig) -> Option<u32> {
    if let Some(h) = cfg.head_dim {
        return Some(h);
    }
    let hidden = cfg.hidden_size?;
    let heads = cfg.num_attention_heads?;
    if heads == 0 {
        return None;
    }
    Some(hidden / heads)
}

// ── HF API fetching ───────────────────────────────────────────────────────────

/// Build the Hub model-list URL for one pipeline, requesting every property
/// in `HF_LIST_EXPAND`.
fn hf_list_url(pipeline: &str, sort: &str, limit: usize) -> String {
    let mut url = format!("{HF_API}?pipeline_tag={pipeline}&sort={sort}&limit={limit}");
    for field in HF_LIST_EXPAND {
        url.push_str("&expand[]=");
        url.push_str(field);
    }
    url
}

fn hf_get_list_for_pipeline(
    pipeline: &str,
    sort: &str,
    limit: usize,
    token: Option<&str>,
) -> Result<Vec<HfApiModel>, String> {
    let url = hf_list_url(pipeline, sort, limit);
    let resp = if let Some(t) = token {
        ureq::get(&url)
            .header("Authorization", &format!("Bearer {}", t))
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(30)))
            .build()
            .call()
    } else {
        ureq::get(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(30)))
            .build()
            .call()
    };
    match resp {
        Ok(r) => r
            .into_body()
            .read_json::<Vec<HfApiModel>>()
            .map_err(|e| format!("Failed to parse HuggingFace API response: {e}")),
        Err(e) => {
            let msg = e.to_string();
            Err(if msg.contains("401") || msg.contains("Unauthorized") {
                "HTTP 401 Unauthorized — is HF_TOKEN set and valid?".to_string()
            } else if msg.contains("403") || msg.contains("Forbidden") {
                "HTTP 403 Forbidden — token may lack read permission".to_string()
            } else if msg.contains("429") || msg.contains("Too Many") {
                "HTTP 429 Rate limited — wait a moment and retry".to_string()
            } else {
                format!("HuggingFace API error: {e}")
            })
        }
    }
}

/// True when a list entry can be characterised as one of the model kinds
/// llmfit catalogues.
///
/// Both fields come straight from the list response, so an entry fetched
/// without `pipeline_tag` and `tags` is always rejected here — see
/// `HF_LIST_EXPAND`.
fn is_accepted_pipeline(hf: &HfApiModel) -> bool {
    hf.pipeline_tag
        .as_deref()
        .is_some_and(|p| ACCEPTED_PIPELINES.contains(&p))
        || hf
            .tags
            .iter()
            .any(|t| ACCEPTED_PIPELINES.contains(&t.as_str()))
}

/// Convert a raw HF API entry into a `CatalogModel`.
/// Returns `None` for models outside the accepted pipelines and for repos
/// whose size is unknown (see [`has_param_count`]).
///
/// Also fetches `config.json` to populate the architecture metadata used by
/// the precise KV cache formula (`num_hidden_layers`, `num_attention_heads`,
/// `num_key_value_heads`, `head_dim`). The fetch is best-effort and silently
/// degrades to `None`.
fn catalog_model_from_hf(hf: HfApiModel, token: Option<&str>) -> Option<CatalogModel> {
    catalog_model_from_hf_with(
        hf,
        |repo_id| fetch_hf_config(repo_id, token),
        |repo_id| crate::gguf_header::fetch_expert_counts(repo_id, token),
    )
}

/// The metadata sources `catalog_model_from_hf` found for a repo.
#[derive(Debug, Default)]
struct ModelConfigs {
    /// The repo's own `config.json`, else that of its single base model. It
    /// feeds the expert counts, the architecture, the context window (after
    /// the GGUF one) and the attention fields.
    config: Option<HfConfig>,
    /// Only the expert counts from a GGUF header, when no config was found.
    header: Option<HfConfig>,
}

/// Find a repo's metadata in this order: its own `config.json`; for a GGUF
/// repo without one, the `config.json` of its single base model; for a GGUF
/// repo with neither, the expert counts in its GGUF header.
///
/// A config that is reachable but declares no experts means a dense model,
/// so the header is not read then. The fetchers are passed in so that tests
/// can pin this order without the network.
fn resolve_model_configs(
    hf: &HfApiModel,
    mut fetch_config: impl FnMut(&str) -> Option<HfConfig>,
    fetch_header: impl FnOnce(&str) -> Option<crate::gguf_header::ExpertCounts>,
) -> ModelConfigs {
    let is_gguf = hf.gguf.is_some();
    let config = fetch_config(&hf.id).or_else(|| {
        // GGUF-only quant repos often have no config.json of their own. Their
        // model card can identify the base repo whose config declares the
        // expert layout. Only follow a single base model to avoid mixing
        // architectures from merges.
        if is_gguf {
            fetch_config(hf.single_base_model_id()?)
        } else {
            None
        }
    });
    // No config.json at all for a GGUF-only repo (a gated base model, no
    // `base_model`, or a merge of several bases): read the expert counts from
    // the GGUF header itself.
    let header = if config.is_none() && is_gguf {
        fetch_header(&hf.id).map(config_from_expert_counts)
    } else {
        None
    };
    ModelConfigs { config, header }
}

/// True when the repo's size is known: an exact total from safetensors or
/// GGUF metadata, or a parameter count in its name. Without one every RAM
/// estimate would rest on a guessed size, so such repos are not cataloged,
/// as `scripts/scrape_hf_models.py` already drops them.
fn has_param_count(hf: &HfApiModel) -> bool {
    hf.safetensors.as_ref().and_then(|s| s.total).is_some()
        || hf.gguf.as_ref().and_then(|g| g.total).is_some()
        || extract_model_params(&hf.id).1.is_some()
}

/// `catalog_model_from_hf` with the network fetchers passed in.
fn catalog_model_from_hf_with(
    hf: HfApiModel,
    fetch_config: impl FnMut(&str) -> Option<HfConfig>,
    fetch_header: impl FnOnce(&str) -> Option<crate::gguf_header::ExpertCounts>,
) -> Option<CatalogModel> {
    if !is_accepted_pipeline(&hf) || !has_param_count(&hf) {
        return None;
    }

    // Use safetensors or GGUF metadata for an exact parameter count when
    // available, but always run name-based parsing for MoE architecture
    // hints — safetensors/GGUF only report total parameters and would cause
    // MoE models (e.g. Mixtral, DeepSeek) to lose their MoE classification
    // and receive inaccurate VRAM estimates.
    let exact_total = hf
        .safetensors
        .as_ref()
        .and_then(|s| s.total)
        .or_else(|| hf.gguf.as_ref().and_then(|g| g.total));

    let (param_str, params_raw, is_moe, num_experts, active_experts, active_params) =
        if let Some(total) = exact_total {
            let (_, _, is_moe, num_experts, active_experts, active_params) =
                extract_model_params(&hf.id);
            let b = total / 1_000_000_000;
            let frac = (total % 1_000_000_000) / 100_000_000;
            let s = if b > 0 {
                if frac > 0 {
                    format!("{}.{}B", b, frac)
                } else {
                    format!("{}B", b)
                }
            } else {
                format!("{}M", total / 1_000_000)
            };
            (
                s,
                Some(total),
                is_moe,
                num_experts,
                active_experts,
                active_params,
            )
        } else {
            extract_model_params(&hf.id)
        };

    let raw = params_raw.unwrap_or(7_000_000_000);
    let use_case = infer_use_case(&hf.id, &hf.tags);
    let capabilities = infer_capabilities(hf.pipeline_tag.as_deref(), &use_case);
    let languages = infer_languages(&hf);
    let is_tts = capabilities.contains(&Capability::Tts);
    let (min_ram, rec_ram, min_vram) = estimate_ram(raw, is_moe, active_params);

    let provider = hf
        .author
        .as_deref()
        .or_else(|| hf.id.split('/').next())
        .unwrap_or("Unknown")
        .to_string();

    let release_date = hf
        .created_at
        .as_deref()
        .map(|s| s.get(..10).unwrap_or(s).to_string());

    let license = hf.license.clone().or_else(|| {
        hf.tags
            .iter()
            .find_map(|t| t.strip_prefix("license:").map(|l| l.to_string()))
    });

    // Best-effort architecture metadata. We always try to fetch even without
    // a token because most public models allow anonymous config.json access;
    // the fetch returns None on failure and the precise KV formula falls
    // back to the linear approximation in that case.
    let ModelConfigs {
        config: cfg,
        header: header_cfg,
    } = resolve_model_configs(&hf, fetch_config, fetch_header);
    // Prefer GGUF-reported context length (authoritative), then the window
    // config.json declares, and only then the name-based heuristic.
    let context_length = hf
        .gguf
        .as_ref()
        .and_then(|g| g.context_length)
        .or_else(|| cfg.as_ref().and_then(resolve_context_length))
        .unwrap_or_else(|| infer_context_length(&hf.id, params_raw));
    let (
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        hidden_size,
        vocab_size,
        moe_intermediate_size,
        shared_expert_intermediate_size,
    ) = if let Some(c) = cfg.as_ref() {
        // Flatten nested text_config if present (Qwen3.5 vision+text models)
        let flat = c.text_config.as_deref().unwrap_or(c);
        let hidden = flat.hidden_size.or(c.hidden_size);
        let vocab = flat.vocab_size.or(c.vocab_size);
        // moe_intermediate_size: explicit field wins, else fall back to intermediate_size
        let moe_inter = flat
            .moe_intermediate_size
            .or(c.moe_intermediate_size)
            .or(flat.intermediate_size)
            .or(c.intermediate_size);
        // shared_expert_intermediate_size: explicit field wins,
        // else derive from n_shared_experts × the width of one expert
        // (DeepSeek-V2/V3, GLM-4.5). Their `intermediate_size` is the width
        // of the dense layers, several times larger.
        let shared_inter = flat
            .shared_expert_intermediate_size
            .or(c.shared_expert_intermediate_size)
            .or_else(|| {
                let n_shared = flat.n_shared_experts.or(c.n_shared_experts)?;
                Some(n_shared * moe_inter?)
            });
        (
            flat.num_hidden_layers.or(c.num_hidden_layers),
            flat.num_attention_heads.or(c.num_attention_heads),
            flat.num_key_value_heads
                .or(c.num_key_value_heads)
                .or(flat.num_attention_heads)
                .or(c.num_attention_heads),
            resolve_head_dim(flat),
            hidden,
            vocab,
            moe_inter,
            shared_inter,
        )
    } else {
        (None, None, None, None, None, None, None, None)
    };

    let architecture = cfg.as_ref().and_then(|c| c.model_type.clone());
    let (is_moe, num_experts, active_experts, active_params) = moe_from_config(
        (is_moe, num_experts, active_experts, active_params),
        cfg.as_ref().or(header_cfg.as_ref()),
        params_raw,
    );

    let latent_attention = cfg.as_ref().and_then(resolve_latent_attention);
    let model = LlmModel {
        name: hf.id.clone(),
        provider,
        parameter_count: param_str,
        parameters_raw: params_raw,
        min_ram_gb: min_ram,
        recommended_ram_gb: rec_ram,
        min_vram_gb: min_vram,
        // Q4_K_M is used as a conservative approximation for LLMs. TTS models
        // are not GGUF/llama.cpp-compatible here, so keep their HF format.
        quantization: if is_tts { "F16" } else { "Q4_K_M" }.to_string(),
        context_length,
        use_case,
        is_moe,
        num_experts,
        active_experts,
        active_parameters: active_params,
        release_date,
        gguf_sources: vec![],
        capabilities,
        languages,
        format: if is_tts {
            ModelFormat::Safetensors
        } else {
            ModelFormat::default()
        },
        num_attention_heads,
        num_key_value_heads,
        num_hidden_layers,
        head_dim,
        // Resolve name-based layout heuristics at use time so architecture and
        // attention-head metadata can reject contradictory zero-KV matches.
        attention_layout: None,
        license,
        hidden_size,
        moe_intermediate_size,
        vocab_size,
        tie_word_embeddings: cfg.as_ref().and_then(resolve_tie_word_embeddings),
        kv_lora_rank: latent_attention.map(|(rank, _)| rank),
        qk_rope_head_dim: latent_attention.map(|(_, rope)| rope),
        weight_dtypes: weight_dtypes(hf.safetensors.as_ref()),
        hf_downloads: hf.downloads,
        shared_expert_intermediate_size,
        architecture,
    };
    Some(CatalogModel {
        model,
        pipeline_tag: hf.pipeline_tag,
    })
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Options controlling the update behaviour.
#[derive(Debug, Clone)]
pub struct UpdateOptions {
    /// Number of trending models to fetch (0 = skip).
    pub trending_limit: usize,
    /// Number of top-downloaded models to fetch (0 = skip).
    pub downloads_limit: usize,
    /// Optional HuggingFace API token (raises the anonymous rate limit).
    pub token: Option<String>,
}

impl Default for UpdateOptions {
    fn default() -> Self {
        Self {
            trending_limit: 100,
            downloads_limit: 50,
            token: None,
        }
    }
}

/// Fetch new models from HuggingFace and merge them into the local cache.
///
/// Returns `Ok((new_count, total_cached))` on success, where `new_count` is
/// the number of models added in this run and `total_cached` is the size of the
/// cache file after the update.
///
/// `progress` receives human-readable status strings suitable for printing to
/// stdout or displaying in a TUI.
pub fn update_model_cache(
    opts: &UpdateOptions,
    progress: impl Fn(&str),
) -> Result<(usize, usize), String> {
    use crate::models::ModelDatabase;

    // Names already embedded in the binary — never add these to the cache.
    // Use canonical_slug for the same normalization applied in ModelDatabase::new().
    let embedded_names: HashSet<String> = ModelDatabase::embedded()
        .get_all_models()
        .iter()
        .map(|m| crate::models::canonical_slug(&m.name))
        .collect();

    // Load the existing cache so we can append to it.
    let mut cached = load_catalog_cache();
    let already_cached: HashSet<String> = cached.iter().map(CatalogModel::canonical_slug).collect();

    let token = opts.token.as_deref();
    let mut all_hf: Vec<HfApiModel> = Vec::new();

    if opts.trending_limit > 0 {
        progress(&format!(
            "Fetching {} trending models from HuggingFace...",
            opts.trending_limit
        ));
        for pipeline in ACCEPTED_PIPELINES {
            let limit = pipeline_query_limit(opts.trending_limit, pipeline);
            match hf_get_list_for_pipeline(pipeline, "trendingScore", limit, token) {
                Ok(list) => {
                    progress(&format!(
                        "  Received {} trending {} models",
                        list.len(),
                        pipeline
                    ));
                    all_hf.extend(list);
                }
                Err(e) => progress(&format!(
                    "  Warning: trending {} fetch failed — {e}",
                    pipeline
                )),
            }
        }
    }

    if opts.downloads_limit > 0 {
        progress(&format!(
            "Fetching {} top-downloaded models...",
            opts.downloads_limit
        ));
        for pipeline in ACCEPTED_PIPELINES {
            let limit = pipeline_query_limit(opts.downloads_limit, pipeline);
            match hf_get_list_for_pipeline(pipeline, "downloads", limit, token) {
                Ok(list) => {
                    progress(&format!(
                        "  Received {} download-ranked {} models",
                        list.len(),
                        pipeline
                    ));
                    all_hf.extend(list);
                }
                Err(e) => progress(&format!(
                    "  Warning: downloads {} fetch failed — {e}",
                    pipeline
                )),
            }
        }
    }

    if all_hf.is_empty() {
        return Err("No models fetched — check your internet connection".to_string());
    }

    // Deduplicate by ID (trending and downloads lists can overlap).
    let mut seen: HashSet<String> = HashSet::new();
    all_hf.retain(|m| seen.insert(m.id.clone()));

    progress(&format!(
        "Processing {} unique models (fetching config.json for KV cache metadata)...",
        all_hf.len()
    ));

    let mut new_count = 0usize;
    let mut unsized_repos: Vec<String> = Vec::new();
    for hf in all_hf {
        let id_slug = crate::models::canonical_slug(&hf.id);
        if embedded_names.contains(&id_slug) || already_cached.contains(&id_slug) {
            continue;
        }
        if is_accepted_pipeline(&hf) && !has_param_count(&hf) {
            unsized_repos.push(hf.id.clone());
        }
        if let Some(model) = catalog_model_from_hf(hf, token) {
            cached.push(model);
            new_count += 1;
        }
    }
    if !unsized_repos.is_empty() {
        progress(&format!(
            "Skipped {} models with no parameter count (no safetensors or GGUF metadata, no size in the name): {}",
            unsized_repos.len(),
            unsized_repos.join(", ")
        ));
    }

    let total = cached.len();
    progress(&format!(
        "Saving {} cached models ({} new)...",
        total, new_count
    ));
    write_cache(&cached)?;

    Ok((new_count, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn public_cache_round_trip_preserves_pipeline_tags() {
        const CHILD_DIR: &str = "LLMFIT_TEST_CACHE_ROUND_TRIP_DIR";
        if let Some(dir) = std::env::var_os(CHILD_DIR) {
            assert_eq!(cache_dir().unwrap(), PathBuf::from(dir).join("llmfit"));
            let mut models = load_cache();
            assert_eq!(models.len(), 1);
            let mut other = models[0].clone();
            other.name = "another-publisher/fixture-model".into();
            other.use_case = "Testing".into();
            models.push(other);
            save_cache(&models).unwrap();
            let db = crate::ModelDatabase::new();
            assert_eq!(
                db.pipeline_tag("fixture/fixture-model"),
                Some("translation")
            );
            assert_eq!(db.pipeline_tag("another-publisher/fixture-model"), None);
            return;
        }

        let dir =
            std::env::temp_dir().join(format!("llmfit-cache-round-trip-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let cache = dir.join("llmfit");
        std::fs::create_dir(&cache).unwrap();
        let fixture = serde_json::json!({
            "version": CACHE_VERSION,
            "models": [{
                "name": "fixture/fixture-model", "provider": "fixture", "parameter_count": "1B",
                "min_ram_gb": 1.0, "recommended_ram_gb": 2.0, "quantization": "F16",
                "context_length": 1024, "use_case": "General purpose", "pipeline_tag": "translation"
            }]
        });
        std::fs::write(cache.join("hf_models_cache.json"), fixture.to_string()).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "update::tests::public_cache_round_trip_preserves_pipeline_tags",
            ])
            .env(CHILD_DIR, &dir)
            .env("XDG_DATA_HOME", &dir)
            .env_remove("LLMFIT_CUSTOM_MODELS")
            .status()
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(status.success());
    }

    #[test]
    fn pipeline_tag_round_trips_without_invalidating_older_caches() {
        let legacy = serde_json::json!({
            "version": CACHE_VERSION,
            "models": [{
                "name": "example/model", "provider": "example", "parameter_count": "1B",
                "min_ram_gb": 1.0, "recommended_ram_gb": 2.0, "quantization": "F16",
                "context_length": 1024, "use_case": "General purpose"
            }]
        });
        let mut cache: CacheEnvelope<Vec<CatalogModel>> = serde_json::from_value(legacy).unwrap();
        assert!(cache.models[0].pipeline_tag.is_none());
        cache.models[0].pipeline_tag = Some("translation".into());
        let json = serde_json::to_value(cache).unwrap();
        assert_eq!(json["models"][0]["pipeline_tag"], "translation");
        let old_reader: CacheEnvelope<Vec<LlmModel>> =
            serde_json::from_value(json.clone()).unwrap();
        assert_eq!(old_reader.models[0].name, "example/model");
        let reloaded: CacheEnvelope<Vec<CatalogModel>> = serde_json::from_value(json).unwrap();
        assert_eq!(
            reloaded.models[0].pipeline_tag.as_deref(),
            Some("translation")
        );
    }

    #[test]
    fn test_parse_param_str_billions() {
        assert_eq!(parse_param_str("7B"), Some(7_000_000_000));
        assert_eq!(parse_param_str("70B"), Some(70_000_000_000));
        assert_eq!(parse_param_str("1.5B"), Some(1_500_000_000));
        assert_eq!(parse_param_str("405B"), Some(405_000_000_000));
    }

    #[test]
    fn test_parse_param_str_rounds_float_products() {
        // 4.1 * 1e9 is 4099999999.9999995 in f64; truncating loses a parameter
        // and the dense label drops the fraction ("4B" instead of "4.1B").
        assert_eq!(parse_param_str("4.1B"), Some(4_100_000_000));
        assert_eq!(parse_param_str("8.2B"), Some(8_200_000_000));
        assert_eq!(parse_param_str("2.01M"), Some(2_010_000));
        let (s, raw, ..) = extract_model_params("org/Model-4.1B-Instruct");
        assert_eq!(s, "4.1B");
        assert_eq!(raw, Some(4_100_000_000));
    }

    #[test]
    fn test_parse_param_str_millions() {
        assert_eq!(parse_param_str("500M"), Some(500_000_000));
        assert_eq!(parse_param_str("135M"), Some(135_000_000));
    }

    #[test]
    fn test_parse_param_str_invalid() {
        assert_eq!(parse_param_str("INSTRUCT"), None);
        assert_eq!(parse_param_str(""), None);
        assert_eq!(parse_param_str("0.001B"), None); // below 0.05 threshold
    }

    #[test]
    fn test_extract_dense_model() {
        let (s, raw, moe, ne, ae, ap) = extract_model_params("meta-llama/Llama-3.1-8B-Instruct");
        assert_eq!(s, "8B");
        assert_eq!(raw, Some(8_000_000_000));
        assert!(!moe);
        assert!(ne.is_none());
        assert!(ae.is_none());
        assert!(ap.is_none());
    }

    #[test]
    fn test_extract_moe_nx_model() {
        let (s, raw, moe, ne, ae, _ap) = extract_model_params("mistralai/Mixtral-8x7B-v0.1");
        assert!(s.contains("8x"), "Expected MoE label, got: {}", s);
        assert!(raw.is_some());
        assert!(moe);
        assert_eq!(ne, Some(8));
        assert_eq!(ae, Some(2));
    }

    #[test]
    fn test_extract_fractional_param() {
        let (s, raw, ..) = extract_model_params("Qwen/Qwen2.5-1.5B-Instruct");
        assert!(s.contains("1.5") || s.contains("1"), "got: {}", s);
        assert!(raw.is_some());
    }

    #[test]
    fn test_infer_use_case_coding() {
        let uc = infer_use_case("deepseek-ai/DeepSeek-Coder-6.7B", &[]);
        assert!(uc.to_lowercase().contains("code"), "got: {}", uc);
    }

    #[test]
    fn test_infer_use_case_ignores_tags_that_name_no_use() {
        let infer = |id: &str, tags: &[&str]| {
            infer_use_case(id, &tags.iter().map(|t| t.to_string()).collect::<Vec<_>>())
        };
        // Tags of these repos on Hugging Face, shortened.
        assert_eq!(
            infer(
                "deepseek-ai/DeepSeek-R1",
                &["deepseek_v3", "custom_code", "license:mit"]
            ),
            "Reasoning & chain-of-thought"
        );
        assert_eq!(
            infer(
                "openbmb/MiniCPM5-2B",
                &["conversational", "dataset:openbmb/UltraData-Code"]
            ),
            "General text generation"
        );
        // Tags that do name the use still count.
        for tag in ["code", "base_model:Qwen/Qwen2.5-Coder-14B"] {
            assert_eq!(
                infer("org/model-14b", &["custom_code", tag]),
                "Code generation",
                "{tag}"
            );
        }
    }

    #[test]
    fn test_infer_use_case_embedding() {
        let uc = infer_use_case("BAAI/bge-large-en-v1.5", &[]);
        assert!(uc.to_lowercase().contains("embed"), "got: {}", uc);
    }

    #[test]
    fn test_infer_use_case_tts() {
        let uc = infer_use_case("hexgrad/Kokoro-82M", &["text-to-speech".to_string()]);
        assert_eq!(uc, "Text-to-speech");
    }

    #[test]
    fn test_infer_capabilities_tts() {
        let caps = infer_capabilities(Some("text-to-speech"), "Text-to-speech");
        assert!(caps.contains(&Capability::Audio));
        assert!(caps.contains(&Capability::Tts));
    }

    #[test]
    fn test_pipeline_query_limit_preserves_primary_budget() {
        assert_eq!(pipeline_query_limit(100, "text-generation"), 100);
        assert_eq!(pipeline_query_limit(100, "text-to-speech"), 25);
        assert_eq!(pipeline_query_limit(2, "text-to-speech"), 1);
    }

    #[test]
    fn test_infer_languages_from_explicit_tags_only() {
        let tags = vec![
            "text-to-speech".to_string(),
            "language:en".to_string(),
            "language:tir".to_string(),
            "fr".to_string(),
            "tts".to_string(),
            "not-a-language".to_string(),
        ];
        let hf: HfApiModel = serde_json::from_value(serde_json::json!({
            "id": "test/model", "tags": tags
        }))
        .unwrap();
        assert_eq!(infer_languages(&hf), vec!["en", "tir", "fr"]);
    }

    #[test]
    fn card_languages_allow_iso3_without_trusting_generic_tags() {
        for (language, expected) in [
            (
                serde_json::json!(["en", "fon", "nso", "tum", "code", null]),
                vec!["en", "fon", "nso", "tum"],
            ),
            (serde_json::json!("PT_BR"), vec!["en", "pt-br"]),
        ] {
            let hf: HfApiModel = serde_json::from_value(serde_json::json!({
                "id": "test/model", "tags": ["en", "fon", "tts"],
                "cardData": {"language": language}
            }))
            .unwrap();
            assert_eq!(infer_languages(&hf), expected);
        }
    }

    #[test]
    fn test_infer_context_length_keywords() {
        assert_eq!(infer_context_length("model-128k", None), 131_072);
        assert_eq!(infer_context_length("model-32k", None), 32_768);
    }

    #[test]
    fn test_infer_context_length_requires_token_boundaries() {
        // Explicit delimited context tokens still match
        assert_eq!(
            infer_context_length("Qwen/Qwen2.5-7B-Instruct-1M", None),
            1_048_576
        );
        assert_eq!(infer_context_length("org/model_128k_chat", None), 131_072);
        assert_eq!(infer_context_length("org/model-8k", None), 8_192);

        // Parameter-count suffixes ending in 1M must not match "1m"
        assert_eq!(
            infer_context_length("org/MiniLM-21M", Some(21_000_000)),
            4_096
        );
        assert_eq!(
            infer_context_length("org/Tiny-1.1M", Some(1_100_000)),
            4_096
        );

        // Sample-rate and non-context numeric suffixes must not match "8k" / "16k"
        assert_eq!(infer_context_length("org/tts-48khz", None), 4_096);
        assert_eq!(infer_context_length("org/tts-16khz", None), 4_096);
        assert_eq!(infer_context_length("org/model-28k", None), 4_096);
    }

    #[test]
    fn test_infer_context_length_llama3() {
        // Llama-3 family defaults to 128 k context
        assert_eq!(
            infer_context_length("meta-llama/Llama-3.1-8B", None),
            131_072
        );
    }

    #[test]
    fn test_estimate_ram_dense() {
        let (min_r, rec_r, vram) = estimate_ram(7_000_000_000, false, None);
        assert!(min_r > 2.0 && min_r < 5.0, "min_ram={}", min_r);
        assert!(rec_r > min_r, "rec_ram should exceed min_ram");
        assert!(vram.is_some());
    }

    #[test]
    fn test_estimate_ram_moe() {
        // MoE: total=56B, active=14B → min_vram uses total params (all experts loaded)
        let (_, _, vram_moe) = estimate_ram(56_000_000_000, true, Some(14_000_000_000));
        let (_, _, vram_dense) = estimate_ram(56_000_000_000, false, None);
        // min_vram must reflect all parameters since all experts are loaded into memory
        assert!(
            (vram_moe.unwrap() - vram_dense.unwrap()).abs() < 0.01,
            "MoE min_vram ({}) should equal dense ({}) — all experts must be loaded",
            vram_moe.unwrap(),
            vram_dense.unwrap()
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // Hub list-query tests — an `expand[]` projection must still carry the
    // fields the entry mapping reads, or every model is discarded
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_hf_list_url_requests_every_expanded_field() {
        let url = hf_list_url("text-generation", "trendingScore", 100);
        assert!(
            url.starts_with(HF_API),
            "unexpected endpoint in list query: {url}"
        );
        assert!(url.contains("?pipeline_tag=text-generation"), "{url}");
        assert!(url.contains("&sort=trendingScore"), "{url}");
        assert!(url.contains("&limit=100"), "{url}");
        for field in HF_LIST_EXPAND {
            assert!(
                url.contains(&format!("&expand[]={field}")),
                "list query must request `{field}`: expand[] omits every property it does not name"
            );
        }
    }

    #[test]
    fn test_hf_list_url_requests_the_classification_fields() {
        // These two are what is_accepted_pipeline() reads. Dropping either
        // sends every fetched model down the `return None` path.
        assert!(HF_LIST_EXPAND.contains(&"pipeline_tag"));
        assert!(HF_LIST_EXPAND.contains(&"tags"));
    }

    #[test]
    fn test_expand_projection_without_pipeline_fields_is_rejected() {
        // Exactly what the Hub returns for `expand[]=gguf` on its own: id,
        // _id and the sort key, with no pipeline_tag and no tags.
        let json = r#"[{"_id":"1","id":"meta-llama/Llama-3.1-8B-Instruct","trendingScore":42}]"#;
        let list: Vec<HfApiModel> = serde_json::from_str(json).unwrap();
        assert_eq!(list.len(), 1);
        assert!(list[0].pipeline_tag.is_none());
        assert!(list[0].tags.is_empty());
        assert!(
            !is_accepted_pipeline(&list[0]),
            "an entry with neither pipeline_tag nor tags classifies as non-text-generation, \
             which is how `llmfit update` fetched 237 models and cached 0 of them"
        );
    }

    #[test]
    fn test_full_list_entry_is_accepted_and_keeps_its_metadata() {
        let json = r#"[{
            "_id": "1",
            "id": "meta-llama/Llama-3.1-8B-Instruct",
            "author": "meta-llama",
            "pipeline_tag": "text-generation",
            "tags": ["transformers", "safetensors", "text-generation", "license:llama3.1"],
            "createdAt": "2026-07-18T16:00:00.000Z",
            "safetensors": {"total": 8030261248},
            "downloads": 1234567
        }]"#;
        let list: Vec<HfApiModel> = serde_json::from_str(json).unwrap();
        assert!(is_accepted_pipeline(&list[0]));
        assert_eq!(list[0].downloads, Some(1_234_567));
        assert_eq!(list[0].author.as_deref(), Some("meta-llama"));
        assert_eq!(
            list[0].created_at.as_deref(),
            Some("2026-07-18T16:00:00.000Z")
        );
        assert_eq!(
            list[0].safetensors.as_ref().and_then(|s| s.total),
            Some(8_030_261_248)
        );
    }

    #[test]
    fn test_gguf_model_reads_a_single_base_model() {
        for base_model in [
            serde_json::json!("Qwen/Qwen3-30B-A3B"),
            serde_json::json!(["Qwen/Qwen3-30B-A3B"]),
        ] {
            let hf: HfApiModel = serde_json::from_value(serde_json::json!({
                "id": "unsloth/Qwen3-30B-A3B-GGUF",
                "gguf": {"total": 30_000_000_000u64},
                "cardData": {"base_model": base_model}
            }))
            .unwrap();
            assert_eq!(hf.single_base_model_id(), Some("Qwen/Qwen3-30B-A3B"));
        }

        let multiple: HfApiModel = serde_json::from_value(serde_json::json!({
            "id": "merged/model",
            "cardData": {"base_model": ["one/model", "two/model"]}
        }))
        .unwrap();
        assert_eq!(multiple.single_base_model_id(), None);
    }

    #[test]
    fn test_entry_tagged_without_a_pipeline_tag_is_accepted() {
        // Some repos carry no pipeline_tag but do tag the pipeline; that
        // fallback only works while `tags` is actually requested.
        let json = r#"[{"_id":"1","id":"a/b","tags":["gguf","text-generation"]}]"#;
        let list: Vec<HfApiModel> = serde_json::from_str(json).unwrap();
        assert!(list[0].pipeline_tag.is_none());
        assert!(is_accepted_pipeline(&list[0]));
    }

    // ────────────────────────────────────────────────────────────────────
    // Context window from config.json — the declared window beats the
    // name-based guess
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_context_length_reads_max_position_embeddings() {
        // openbmb/MiniCPM5-2B: no context keyword in the name, so the
        // heuristic said 4096 for a 131072-token model.
        let cfg: HfConfig = serde_json::from_str(r#"{"max_position_embeddings": 131072}"#).unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(131_072));
    }

    #[test]
    fn test_context_length_falls_through_to_text_config() {
        let cfg: HfConfig = serde_json::from_str(
            r#"{"model_type":"qwen3_5","text_config":{"max_position_embeddings":262144}}"#,
        )
        .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(262_144));
    }

    #[test]
    fn test_context_length_does_not_scale_yarn_twice() {
        // DeepSeek-V4: 65536 * 16 is already the stated 1048576.
        let cfg: HfConfig = serde_json::from_str(
            r#"{"max_position_embeddings":1048576,
                "rope_scaling":{"type":"yarn","factor":16,
                                "original_max_position_embeddings":65536}}"#,
        )
        .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(1_048_576));
    }

    #[test]
    fn test_context_length_keeps_the_llama3_window() {
        // Llama-3.2: 128K context, not 32 * 8192.
        let cfg: HfConfig = serde_json::from_str(
            r#"{"max_position_embeddings":131072,
                "rope_scaling":{"rope_type":"llama3","factor":32.0,
                                "original_max_position_embeddings":8192}}"#,
        )
        .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(131_072));
    }

    #[test]
    fn test_context_length_scales_a_pre_scaling_window() {
        let cfg: HfConfig = serde_json::from_str(
            r#"{"max_position_embeddings":4096,"rope_scaling":{"type":"linear","factor":4.0}}"#,
        )
        .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(16_384));
    }

    #[test]
    fn test_context_length_tolerates_odd_rope_scaling_shapes() {
        // longrope carries factor lists and no scalar `factor`; null is common.
        let cfg: HfConfig = serde_json::from_str(
            r#"{"max_position_embeddings":131072,
                "rope_scaling":{"type":"longrope","long_factor":[1.0,1.2],"short_factor":[1.0]}}"#,
        )
        .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(131_072));
        let cfg: HfConfig =
            serde_json::from_str(r#"{"max_position_embeddings":8192,"rope_scaling":null}"#)
                .unwrap();
        assert_eq!(resolve_context_length(&cfg), Some(8_192));
        let cfg: HfConfig = serde_json::from_str(r#"{"hidden_size":4096}"#).unwrap();
        assert_eq!(resolve_context_length(&cfg), None);
    }

    // ────────────────────────────────────────────────────────────────────
    // HfConfig parsing tests — validates config.json extraction for
    // MoE bandwidth decomposition fields
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_hfconfig_parses_moe_fields() {
        // OLMoE-style config: uses intermediate_size for per-expert FFN
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 1024,
            "vocab_size": 50304,
            "num_hidden_layers": 16,
            "num_attention_heads": 16,
            "num_experts": 64,
            "num_experts_per_tok": 8
        }"#;
        let cfg: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.hidden_size, Some(2048));
        assert_eq!(cfg.vocab_size, Some(50304));
        // moe_intermediate_size not present → should be None (fallback handled in extraction)
        assert_eq!(cfg.moe_intermediate_size, None);
        // But intermediate_size IS present as fallback
        assert_eq!(cfg.intermediate_size, Some(1024));
        assert_eq!(cfg.shared_expert_intermediate_size, None);
    }

    #[test]
    fn test_hfconfig_parses_shared_experts() {
        // Qwen1.5-MoE style: has both moe_intermediate_size and shared_expert_intermediate_size
        let json = r#"{
            "hidden_size": 2048,
            "moe_intermediate_size": 1408,
            "shared_expert_intermediate_size": 5632,
            "vocab_size": 151936,
            "num_hidden_layers": 24,
            "num_experts": 60,
            "num_experts_per_tok": 4
        }"#;
        let cfg: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.moe_intermediate_size, Some(1408));
        assert_eq!(cfg.shared_expert_intermediate_size, Some(5632));
        assert_eq!(cfg.vocab_size, Some(151936));
    }

    #[test]
    fn shared_expert_size_is_derived_from_the_expert_width() {
        let shared_size = |json: &str| {
            let repo = "someone/moe-model";
            let hf = gguf_repo(repo, 15_706_484_224, serde_json::Value::Null);
            let (model, _, _) = catalog_model_offline(hf, &[(repo, json)], None);
            model.shared_expert_intermediate_size
        };

        // deepseek-ai/DeepSeek-V2-Lite: `intermediate_size` is the width of
        // the dense layers. The checkpoint's shared-expert tensors are
        // 2816 x 2048, two experts of 1408.
        let v2_lite = r#"{"hidden_size":2048,"intermediate_size":10944,
            "moe_intermediate_size":1408,"n_shared_experts":2,
            "n_routed_experts":64,"num_experts_per_tok":6}"#;
        assert_eq!(shared_size(v2_lite), Some(2816));
        // The same fields under `text_config`.
        let nested = format!(r#"{{"text_config":{v2_lite}}}"#);
        assert_eq!(shared_size(&nested), Some(2816));

        // Without `moe_intermediate_size` the experts use `intermediate_size`.
        let one_width = r#"{"intermediate_size":1024,"n_shared_experts":2}"#;
        assert_eq!(shared_size(one_width), Some(2048));

        // Qwen1.5-MoE states the size, so nothing is derived.
        let stated = r#"{"moe_intermediate_size":1408,"n_shared_experts":2,
            "shared_expert_intermediate_size":5632}"#;
        assert_eq!(shared_size(stated), Some(5632));
        // A dense config has no shared expert.
        assert_eq!(shared_size(r#"{"intermediate_size":4096}"#), None);
    }

    #[test]
    fn test_hfconfig_parses_nested_text_config() {
        // Qwen3.5 style: architecture params nested under text_config
        let json = r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "num_experts": 256,
                "num_experts_per_tok": 8
            }
        }"#;
        let cfg: HfConfig = serde_json::from_str(json).unwrap();
        // Top-level fields should be None
        assert_eq!(cfg.hidden_size, None);
        assert_eq!(cfg.vocab_size, None);
        // text_config should be populated
        let tc = cfg.text_config.as_ref().unwrap();
        assert_eq!(tc.hidden_size, Some(2048));
        assert_eq!(tc.moe_intermediate_size, Some(512));
        assert_eq!(tc.shared_expert_intermediate_size, Some(512));
        assert_eq!(tc.vocab_size, Some(248320));
        assert_eq!(tc.num_hidden_layers, Some(40));
        assert_eq!(tc.num_key_value_heads, Some(2));
    }

    #[test]
    fn latent_attention_is_read_from_the_level_that_states_it() {
        let latent =
            |json: &str| resolve_latent_attention(&serde_json::from_str::<HfConfig>(json).unwrap());
        // deepseek-ai/DeepSeek-V3.2: top level.
        assert_eq!(
            latent(r#"{"kv_lora_rank":512,"qk_rope_head_dim":64}"#),
            Some((512, 64))
        );
        // moonshotai/Kimi-K3: under text_config.
        assert_eq!(
            latent(
                r#"{"model_type":"kimi_k3","text_config":{"kv_lora_rank":512,"qk_rope_head_dim":64}}"#
            ),
            Some((512, 64))
        );
        // zai-org/GLM-5.3-Flash: a rope width of 0.
        assert_eq!(
            latent(r#"{"text_config":{"kv_lora_rank":512,"qk_rope_head_dim":0}}"#),
            Some((512, 0))
        );
        assert_eq!(latent(r#"{"kv_lora_rank":512}"#), Some((512, 0)));
        // deepseek-ai/DeepSeek-OCR: null rank, use_mla false, at both levels.
        assert_eq!(
            latent(
                r#"{"kv_lora_rank":null,"qk_rope_head_dim":0,"use_mla":false,
                    "language_config":{"kv_lora_rank":null,"use_mla":false}}"#
            ),
            None
        );
        assert_eq!(latent(r#"{"kv_lora_rank":512,"use_mla":false}"#), None);
        assert_eq!(latent(r#"{"kv_lora_rank":0}"#), None);
        assert_eq!(latent(r#"{"kv_lora_rank":"512"}"#), None);
        assert_eq!(latent(r#"{"num_attention_heads":64}"#), None);
    }

    #[test]
    fn weight_dtypes_keep_known_tags_with_a_count() {
        let dtypes = |json: &str| {
            weight_dtypes(Some(
                &serde_json::from_str::<SafetensorsInfo>(json).unwrap(),
            ))
        };
        let glm = dtypes(
            r#"{"parameters":{"BF16":6926096640,"F8_E4M3":314396639232,"F32":295518},"total":321323031390}"#,
        )
        .expect("dtypes");
        assert_eq!(glm.get("F8_E4M3"), Some(&314_396_639_232));
        assert_eq!(glm.len(), 3);
        // Unknown tags, zero and non-numeric counts are dropped.
        let kept = dtypes(r#"{"parameters":{"BF16":5,"Q4":9,"F32":0,"U8":"x"}}"#).expect("dtypes");
        assert_eq!(
            kept.into_iter().collect::<Vec<_>>(),
            [("BF16".to_string(), 5)]
        );
        assert_eq!(dtypes(r#"{"total":5}"#), None);
        assert_eq!(dtypes(r#"{"parameters":{}}"#), None);
        assert_eq!(dtypes(r#"{"parameters":[1,2]}"#), None);
        assert_eq!(weight_dtypes(None), None);
    }

    #[test]
    fn test_tie_word_embeddings_reads_both_levels() {
        // #1339: a model added by `llmfit update` needs the flag for
        // the GPU plan to leave an untied input embedding in RAM.
        let tie = |json: &str| {
            resolve_tie_word_embeddings(&serde_json::from_str::<HfConfig>(json).unwrap())
        };
        assert_eq!(tie(r#"{"tie_word_embeddings":false}"#), Some(false));
        assert_eq!(
            tie(r#"{"text_config":{"tie_word_embeddings":false}}"#),
            Some(false)
        );
        // A true at either level keeps the table on the GPU side of the estimate.
        for (top, text) in [(true, false), (false, true)] {
            let json = format!(
                r#"{{"tie_word_embeddings":{top},"text_config":{{"tie_word_embeddings":{text}}}}}"#
            );
            assert_eq!(tie(&json), Some(true));
        }
        // A config that does not say must not read as untied, and a string
        // is not a flag.
        assert_eq!(tie("{}"), None);
        assert_eq!(tie(r#"{"tie_word_embeddings":"false"}"#), None);
    }

    // ────────────────────────────────────────────────────────────────────
    // MoE from config.json: the "12B-A2.5B" naming has no name rule
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_moe_from_config_classifies_a_named_dense_model() {
        // JetBrains/Mellum2.1-12B-A2.5B-Thinking: 12.1B total, 64 experts, 8 active.
        let cfg: HfConfig = serde_json::from_str(
            r#"{"model_type":"mellum","num_experts":64,"num_experts_per_tok":8}"#,
        )
        .unwrap();
        let (_, _, moe, ne, ae, ap) =
            extract_model_params("JetBrains/Mellum2.1-12B-A2.5B-Thinking");
        let (moe, ne, ae, ap) =
            moe_from_config((moe, ne, ae, ap), Some(&cfg), Some(12_149_923_072));
        assert!(moe, "config.json declares 64 experts");
        assert_eq!(ne, Some(64));
        assert_eq!(ae, Some(8));
        let active = ap.expect("active parameters");
        assert!(
            (1_500_000_000..3_000_000_000).contains(&active),
            "active {active}"
        );
    }

    #[test]
    fn test_moe_from_config_overrides_the_name_rule_active_experts() {
        // Llama 4 Scout: 108.6B total, 16 experts, 1 routed expert per token.
        // The "17B-16E" name rule assumes 2 active experts of 17B each.
        let cfg: HfConfig = serde_json::from_str(
            r#"{"model_type":"llama4","text_config":{"num_local_experts":16,"num_experts_per_tok":1}}"#,
        )
        .unwrap();
        let (_, _, moe, ne, ae, ap) =
            extract_model_params("meta-llama/Llama-4-Scout-17B-16E-Instruct");
        assert!(moe);
        let (moe, ne, ae, ap) =
            moe_from_config((moe, ne, ae, ap), Some(&cfg), Some(108_641_793_536));
        assert!(moe);
        assert_eq!(ne, Some(16));
        assert_eq!(ae, Some(1));
        // Same estimate the bundled catalog has for this model's mirrors.
        assert_eq!(ap, Some(11_882_696_167));
    }

    #[test]
    fn test_gguf_header_counts_classify_a_repo_with_a_gated_base() {
        // unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF: the base repo is gated,
        // so no config.json is reachable; the GGUF header declares 16 experts
        // and 1 used per token.
        let header = config_from_expert_counts(crate::gguf_header::ExpertCounts {
            experts: 16,
            used: 1,
        });
        let (_, _, moe, ne, ae, ap) =
            extract_model_params("unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF");
        let (moe, ne, ae, ap) =
            moe_from_config((moe, ne, ae, ap), Some(&header), Some(108_641_793_536));
        assert!(moe);
        assert_eq!(ne, Some(16));
        assert_eq!(ae, Some(1));
        // The same estimate as from the base model's own config.json.
        assert_eq!(ap, Some(11_882_696_167));

        // A name without a MoE rule is classified from the header alone.
        let header = config_from_expert_counts(crate::gguf_header::ExpertCounts {
            experts: 128,
            used: 8,
        });
        let (moe, ne, ae, ap) = moe_from_config(
            (false, None, None, None),
            Some(&header),
            Some(30_532_122_624),
        );
        assert!(moe);
        assert_eq!((ne, ae), (Some(128), Some(8)));
        assert!(ap.is_some_and(|a| a < 5_000_000_000), "active {ap:?}");
    }

    /// A GGUF-only repo entry as the list API returns it.
    fn gguf_repo(id: &str, total: u64, base_model: serde_json::Value) -> HfApiModel {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "pipeline_tag": "text-generation",
            "gguf": {"total": total, "context_length": 40960},
            "cardData": {"base_model": base_model}
        }))
        .unwrap()
    }

    /// Runs `catalog_model_from_hf_with` on fake fetchers. Returns the model,
    /// the repos whose `config.json` was asked for, in order, and the repos
    /// whose GGUF header was read.
    fn catalog_model_offline(
        hf: HfApiModel,
        configs: &[(&str, &str)],
        header: Option<crate::gguf_header::ExpertCounts>,
    ) -> (LlmModel, Vec<String>, Vec<String>) {
        let mut config_requests = Vec::new();
        let mut header_reads = Vec::new();
        let model = catalog_model_from_hf_with(
            hf,
            |repo_id| {
                config_requests.push(repo_id.to_string());
                configs
                    .iter()
                    .find(|(id, _)| *id == repo_id)
                    .map(|(_, json)| serde_json::from_str(json).unwrap())
            },
            |repo_id| {
                header_reads.push(repo_id.to_string());
                header
            },
        )
        .unwrap()
        .model;
        (model, config_requests, header_reads)
    }

    const QWEN3_MOE_CONFIG: &str = r#"{"model_type":"qwen3_moe","num_experts":128,
        "num_experts_per_tok":8,"num_hidden_layers":48,"num_attention_heads":32,
        "num_key_value_heads":4,"head_dim":128,"max_position_embeddings":32768}"#;

    #[test]
    fn test_base_model_config_wins_over_the_gguf_header() {
        let repo = "unsloth/Qwen3-30B-A3B-GGUF";
        let base = "Qwen/Qwen3-30B-A3B";
        // The header would say something else; it must not be read at all.
        let header = crate::gguf_header::ExpertCounts {
            experts: 64,
            used: 4,
        };
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(repo, 30_532_122_624, serde_json::json!(base)),
            &[(base, QWEN3_MOE_CONFIG)],
            Some(header),
        );
        assert_eq!(configs, [repo, base]);
        assert!(headers.is_empty());
        assert!(model.is_moe);
        assert_eq!(
            (model.num_experts, model.active_experts),
            (Some(128), Some(8))
        );
        // The base config also feeds the architecture and attention fields.
        assert_eq!(model.architecture.as_deref(), Some("qwen3_moe"));
        assert_eq!(model.num_key_value_heads, Some(4));
        assert_eq!(model.num_hidden_layers, Some(48));
        // The GGUF context length still comes before the config's window.
        assert_eq!(model.context_length, 40960);
    }

    #[test]
    fn test_a_reachable_dense_config_never_reads_the_gguf_header() {
        let header = Some(crate::gguf_header::ExpertCounts {
            experts: 128,
            used: 8,
        });
        let dense = r#"{"model_type":"qwen3","num_hidden_layers":36}"#;

        // The repo's own config.json.
        let repo = "someone/Qwen3-8B-GGUF";
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(repo, 8_190_735_360, serde_json::json!("Qwen/Qwen3-8B")),
            &[(repo, dense)],
            header,
        );
        assert_eq!(configs, [repo]);
        assert!(headers.is_empty());
        assert!(!model.is_moe);
        assert_eq!(model.num_experts, None);

        // The base model's config.json.
        let repo = "unsloth/Qwen3-8B-GGUF";
        let base = "Qwen/Qwen3-8B";
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(repo, 8_190_735_360, serde_json::json!([base])),
            &[(base, dense)],
            header,
        );
        assert_eq!(configs, [repo, base]);
        assert!(headers.is_empty());
        assert!(!model.is_moe);
        assert_eq!(model.architecture.as_deref(), Some("qwen3"));
    }

    #[test]
    fn test_a_gated_base_falls_through_to_the_gguf_header() {
        // meta-llama/Llama-4-Scout-17B-16E-Instruct answers 401 without a
        // token, so no config.json is reachable.
        let repo = "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF";
        let base = "meta-llama/Llama-4-Scout-17B-16E-Instruct";
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(repo, 108_641_793_536, serde_json::json!(base)),
            &[],
            Some(crate::gguf_header::ExpertCounts {
                experts: 16,
                used: 1,
            }),
        );
        assert_eq!(configs, [repo, base]);
        assert_eq!(headers, [repo]);
        assert!(model.is_moe);
        assert_eq!(
            (model.num_experts, model.active_experts),
            (Some(16), Some(1))
        );
        assert_eq!(model.active_parameters, Some(11_882_696_167));
        // The header gives only the expert counts.
        assert_eq!(model.architecture, None);
        assert_eq!(model.num_hidden_layers, None);

        // A name without a MoE rule turns from dense into MoE.
        let repo = "someone/Qwen3-30B-A3B-GGUF";
        assert!(!extract_model_params(repo).2);
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(
                repo,
                30_532_122_624,
                serde_json::json!("gated/Qwen3-30B-A3B"),
            ),
            &[],
            Some(crate::gguf_header::ExpertCounts {
                experts: 128,
                used: 8,
            }),
        );
        assert_eq!(configs, [repo, "gated/Qwen3-30B-A3B"]);
        assert_eq!(headers, [repo]);
        assert!(model.is_moe);
        assert_eq!(
            (model.num_experts, model.active_experts),
            (Some(128), Some(8))
        );
    }

    #[test]
    fn test_base_model_wiring_in_catalog_model_from_hf() {
        // The list request asks the Hub for the model card.
        assert!(HF_LIST_EXPAND.contains(&"cardData"));
        // Other counts than QWEN3_MOE_CONFIG, so the source shows.
        let header = Some(crate::gguf_header::ExpertCounts {
            experts: 64,
            used: 4,
        });

        // Several bases (a merge): no base config is fetched.
        let repo = "someone/merged-MoE-GGUF";
        let (model, configs, headers) = catalog_model_offline(
            gguf_repo(
                repo,
                30_532_122_624,
                serde_json::json!(["Qwen/Qwen3-30B-A3B", "other/model"]),
            ),
            &[("Qwen/Qwen3-30B-A3B", QWEN3_MOE_CONFIG)],
            header,
        );
        assert_eq!(configs, [repo]);
        assert_eq!(headers, [repo]);
        assert!(model.is_moe);
        assert_eq!(
            (model.num_experts, model.active_experts),
            (Some(64), Some(4))
        );
        assert_eq!(model.architecture, None);

        // No `base_model` in the card: straight to the header.
        let (_, configs, headers) = catalog_model_offline(
            gguf_repo(repo, 30_532_122_624, serde_json::Value::Null),
            &[],
            header,
        );
        assert_eq!(configs, [repo]);
        assert_eq!(headers, [repo]);

        // A repo that is not GGUF-only follows neither the base nor a header.
        let hf: HfApiModel = serde_json::from_value(serde_json::json!({
            "id": "someone/Qwen3-30B-A3B-finetune",
            "pipeline_tag": "text-generation",
            "safetensors": {"total": 30_532_122_624u64},
            "cardData": {"base_model": "Qwen/Qwen3-30B-A3B"}
        }))
        .unwrap();
        let (_, configs, headers) =
            catalog_model_offline(hf, &[("Qwen/Qwen3-30B-A3B", QWEN3_MOE_CONFIG)], header);
        assert_eq!(configs, ["someone/Qwen3-30B-A3B-finetune"]);
        assert!(headers.is_empty());
    }

    #[test]
    fn test_moe_from_config_keeps_the_name_without_config_experts() {
        let from_name = extract_model_params("mistralai/Mixtral-8x7B-Instruct-v0.1");
        let from_name = (from_name.2, from_name.3, from_name.4, from_name.5);
        let dense: HfConfig = serde_json::from_str(r#"{"model_type":"mixtral"}"#).unwrap();
        assert_eq!(
            moe_from_config(from_name, Some(&dense), Some(46_702_792_704)),
            from_name
        );
        assert_eq!(moe_from_config(from_name, None, None), from_name);
    }

    #[test]
    fn test_moe_from_config_reads_every_expert_key_and_text_config() {
        let cases = [
            r#"{"n_routed_experts":64,"num_experts_per_tok":4}"#,
            r#"{"num_local_experts":8,"num_experts_per_tok":2}"#,
            r#"{"moe_num_experts":[64,64],"moe_top_k":8}"#,
            r#"{"model_type":"qwen3_5_moe","text_config":{"num_experts":256,"num_experts_per_tok":8}}"#,
        ];
        for json in cases {
            let cfg: HfConfig = serde_json::from_str(json).unwrap();
            let (moe, ..) =
                moe_from_config((false, None, None, None), Some(&cfg), Some(30_000_000_000));
            assert!(moe, "{json}");
        }

        let dense: HfConfig = serde_json::from_str(r#"{"model_type":"qwen3"}"#).unwrap();
        let fields = moe_from_config((false, None, None, None), Some(&dense), Some(8_000_000_000));
        assert_eq!(fields, (false, None, None, None));
    }

    /// A text-generation repo as the list API returns it, with neither
    /// safetensors nor GGUF metadata (custom weight files only).
    fn repo_without_weight_metadata(id: &str) -> HfApiModel {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "pipeline_tag": "text-generation",
        }))
        .unwrap()
    }

    #[test]
    fn test_repo_with_no_parameter_count_is_not_cataloged() {
        // No safetensors total, no GGUF total and no size in the name: the
        // size would be a guess, and the RAM estimate built on it a fiction.
        // The scraper drops such repos too ("No parameter count found").
        let hf = repo_without_weight_metadata("FermionResearch/Neutrino-2");
        assert!(!has_param_count(&hf));
        assert!(catalog_model_from_hf_with(hf, |_| None, |_| None).is_none());
    }

    #[test]
    fn test_repo_sized_by_its_name_is_still_cataloged() {
        let hf = repo_without_weight_metadata("acme/Mystery-7B-Instruct");
        assert!(has_param_count(&hf));
        let model = catalog_model_from_hf_with(hf, |_| None, |_| None)
            .expect("a name-derived size is kept")
            .model;
        assert_eq!(model.parameters_raw, Some(7_000_000_000));
    }
}
