//! Picking the best variant of a model family for vLLM serving.
//!
//! A family is one base model and the repos that republish it at other
//! precisions: `zai-org/GLM-5.3`, `…/GLM-5.3-FP8`, `…/GLM-5.3-NVFP4` and so
//! on. Given a family name, this module finds its catalog entries, works out
//! the precision vLLM would serve each one at, and ranks the ones that fit:
//! highest fidelity first.
//!
//! The catalog cannot be trusted for the precision. Its scraper records
//! `Q4_K_M` for any repo whose quantization config it does not recognise,
//! which covers full-precision and FP8 safetensors repos alike, so a 2
//! bytes/param checkpoint is otherwise sized as if it were 4-bit. The repo
//! name is the evidence used here instead (see [`served_precision`]).

use crate::fit::{ClusterEngine, FitLevel, InferenceRuntime, ModelFit};
use crate::hardware::SystemSpecs;
use crate::models::{LlmModel, ModelFormat, quant_bpp};

/// The precision vLLM serves a repo's weights at, ordered from lowest to
/// highest fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ServedPrecision {
    /// The repo name does not say, and it is not the family's base repo.
    /// Sized at the catalog's quantization and ranked last.
    Unstated,
    /// 4-bit weights: NVFP4, MXFP4, AWQ, GPTQ, AutoRound, INT4, W4A16, and
    /// mixes that are mostly 4-bit.
    FourBit,
    /// 8-bit weights: FP8, INT8, W8A8, MXFP8.
    EightBit,
    /// 16-bit weights as released: BF16 or FP16.
    Full,
}

impl ServedPrecision {
    pub fn label(&self) -> &'static str {
        match self {
            ServedPrecision::Full => "16-bit",
            ServedPrecision::EightBit => "8-bit",
            ServedPrecision::FourBit => "4-bit",
            ServedPrecision::Unstated => "unstated",
        }
    }
}

/// Why a catalog entry that matched the family name is not a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// EXL2/EXL3, GGUF, MLX or ONNX weights, which vLLM does not serve.
    NotVllmFormat,
    /// A different model that shares the name (a `-Flash` sibling, a draft
    /// head): its architecture, layer count or hidden size differs from the
    /// base repo, it is under a quarter of the base repo's size, or it is
    /// named after a sibling that is.
    DifferentArchitecture,
    /// The GPU backend cannot run this repo's quantization (NVFP4 on ROCm,
    /// say), so no other ranking offers it either.
    UnsupportedOnBackend,
    /// The catalog entry is flagged as unreliable (a draft head, or a size
    /// that contradicts its name), so no ranking offers it.
    SuspectCatalogEntry,
}

impl SkipReason {
    /// Every reason, in the order the summaries print them.
    pub const ALL: [SkipReason; 4] = [
        SkipReason::NotVllmFormat,
        SkipReason::DifferentArchitecture,
        SkipReason::UnsupportedOnBackend,
        SkipReason::SuspectCatalogEntry,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            SkipReason::NotVllmFormat => "not a vLLM format (EXL, GGUF, MLX or ONNX)",
            SkipReason::DifferentArchitecture => "different architecture from the base repo",
            SkipReason::UnsupportedOnBackend => "quantization this GPU backend cannot run",
            SkipReason::SuspectCatalogEntry => "catalog entry flagged as unreliable",
        }
    }

    /// [`SkipReason::label`], naming the engine a cluster plan is for.
    ///
    /// vLLM's text matches [`SkipReason::label`] exactly. Which formats are
    /// dropped does not change: SGLang does not serve EXL, GGUF, MLX or ONNX
    /// either.
    pub fn label_for(&self, engine: ClusterEngine) -> String {
        match (self, engine) {
            (SkipReason::NotVllmFormat, ClusterEngine::Sglang) => {
                "not an SGLang format (EXL, GGUF, MLX or ONNX)".to_string()
            }
            _ => self.label().to_string(),
        }
    }
}

/// One servable variant of a family.
#[derive(Debug, Clone)]
pub struct FamilyMember {
    /// The catalog entry, with `quantization` set to the served precision
    /// when the name shows the catalog's label is wrong.
    pub model: LlmModel,
    pub precision: ServedPrecision,
    /// How the precision was decided, for the fit notes.
    pub basis: String,
    /// The repo name says the weights were changed, not just re-encoded
    /// (see [`is_modified_weights`]).
    pub modified: bool,
}

/// The catalog entries of one family.
#[derive(Debug, Clone, Default)]
pub struct FamilySelection {
    /// The base repo the others were compared against, when one was found.
    pub reference: Option<String>,
    pub members: Vec<FamilyMember>,
    pub skipped: Vec<(String, SkipReason)>,
    /// Non-empty when the name is a prefix shared by several different
    /// models and no repo is named exactly the family (`Llama-3.1` covering
    /// the 8B, 70B and 405B models). Holds the model names to choose from;
    /// `members` and `skipped` are then empty, because ranking different
    /// models as variants of one would be wrong.
    pub ambiguous: Vec<String>,
}

/// The repo part of `org/repo`.
fn basename(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// The org part of `org/repo`, lowercased; empty when there is none.
fn org(name: &str) -> String {
    name.rsplit_once('/')
        .map_or(String::new(), |(org, _)| org.to_lowercase())
}

/// Whether `family` appears in `repo` as a whole run of tokens: `glm-5.3`
/// matches `GLM-5.3-FP8` and `keys-GLM-5.3`, but not `GLM-5.30` or
/// `XGLM-5.3`. A match may not stop in the middle of a version number:
/// `MiniMax-M2` does not match `MiniMax-M2.7`. Both sides are compared
/// case-insensitively.
pub fn name_in_family(repo: &str, family: &str) -> bool {
    let repo = basename(repo).to_lowercase();
    let family = family.trim().to_lowercase();
    if family.is_empty() {
        return false;
    }
    let mut from = 0;
    while let Some(at) = repo[from..].find(&family) {
        let start = from + at;
        let end = start + family.len();
        let before_ok = repo[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let mut after = repo[end..].chars();
        let after_ok = match (after.next(), after.next()) {
            (None, _) => true,
            // `.` then a digit continues a version number.
            (Some('.'), Some(d)) if d.is_ascii_digit() => false,
            (Some(c), _) => !c.is_alphanumeric(),
        };
        if before_ok && after_ok {
            return true;
        }
        from = start + 1;
        while !repo.is_char_boundary(from) {
            from += 1;
        }
    }
    false
}

/// True for weights vLLM does not load: ExLlama, GGUF, MLX and ONNX repos.
fn is_not_vllm_format(model: &LlmModel) -> bool {
    let name = basename(&model.name).to_lowercase();
    matches!(model.format, ModelFormat::Mlx | ModelFormat::Onnx)
        || model.is_mlx_model()
        || model.is_mlx_only()
        || !model.gguf_sources.is_empty() && name.contains("gguf")
        || ["exl2", "exl3", "exlr", "gguf", "bpw", "onnx"]
            .iter()
            .any(|marker| name.contains(marker))
}

/// The precision a repo's name declares, and the quantization label to size
/// it at when that differs from the catalog's.
///
/// A stated weight width (`INT4`, `W8A8`, `NVFP4`) is checked first, so a
/// packed repo that also names its source precision (`AWQ-BF16-INT4`) is
/// read by its width. A name that states a 4-bit width is checked before one
/// that states an 8-bit width: `INT4-FP8Mix`, `MXFP4xFP8` and `W4AFP8` keep most weights at 4
/// bits and only a few layers (or the activations) at 8. `AWQ`, `GPTQ` and
/// `AutoRound` name a packing method, not a width: `GPTQ-Int8` is 8-bit, and
/// only a name with no width at all is taken as the usual 4-bit build.
/// `is_base_repo` marks the family's own repo, whose unlabelled weights are
/// the 16-bit release.
pub fn served_precision(
    name: &str,
    catalog_quant: &str,
    is_base_repo: bool,
) -> (ServedPrecision, Option<&'static str>, String) {
    let repo = basename(name).to_lowercase();
    let has = |markers: &[&'static str]| -> Option<&'static str> {
        markers.iter().find(|m| repo.contains(**m)).copied()
    };

    // A stated weight width wins over anything else in the name. A packed
    // repo often names what it was made from or what it leaves unpacked:
    // `AWQ-BF16-INT4` holds 4-bit weights, not the 16-bit release.
    if let Some(m) = has(&["nvfp4", "mxfp4", "fp4", "int4", "w4a", "4bit", "4-bit"]) {
        return (
            ServedPrecision::FourBit,
            None,
            format!("\"{m}\" in the repo name"),
        );
    }
    if let Some(m) = has(&["mxfp8", "fp8", "int8", "w8a", "8bit", "8-bit"]) {
        // Keep an 8-bit label the catalog already has (MXFP8, AWQ-8bit).
        let known_8bit = (quant_bpp(catalog_quant) - 1.0).abs() < 0.1;
        return (
            ServedPrecision::EightBit,
            (!known_8bit).then_some("FP8"),
            format!("\"{m}\" in the repo name"),
        );
    }
    // FP32 weights are served as released, at 4 bytes per parameter. They
    // rank with the 16-bit release: nothing was quantized away.
    if let Some(m) = has(&["fp32"]) {
        return (
            ServedPrecision::Full,
            Some("F32"),
            format!("\"{m}\" in the repo name"),
        );
    }
    if let Some(m) = has(&["bf16", "fp16"]) {
        return (
            ServedPrecision::Full,
            Some("BF16"),
            format!("\"{m}\" in the repo name"),
        );
    }
    if let Some(m) = has(&["awq", "gptq", "autoround"]) {
        return (
            ServedPrecision::FourBit,
            None,
            format!("\"{m}\" in the repo name, which names no width; taken as 4-bit"),
        );
    }
    match catalog_quant {
        "BF16" | "F16" | "F32" => (
            ServedPrecision::Full,
            None,
            format!("catalog quantization {catalog_quant}"),
        ),
        _ if is_base_repo => (
            ServedPrecision::Full,
            Some("BF16"),
            "assumed: the base repo names no precision, so its weights are taken as the 16-bit release".to_string(),
        ),
        _ => (
            ServedPrecision::Unstated,
            None,
            format!("the repo name does not say; sized at the catalog's {catalog_quant}"),
        ),
    }
}

/// A catalog entry's served precision, from the best evidence there is:
/// the repo name when it states one, then a full-precision label the catalog
/// carries, then the weights' own safetensors metadata, and only after all
/// three the assumption that an unlabelled base repo is the 16-bit release.
///
/// The metadata step is what reads `zai-org/GLM-5.3` as the FP8 checkpoint
/// it is: the name says nothing, and 751B of its 753B stored elements are
/// `F8_E4M3`.
fn member_precision(
    model: &LlmModel,
    is_base_repo: bool,
) -> (ServedPrecision, Option<&'static str>, String) {
    let name_states_it = served_precision(&model.name, "", false).0 != ServedPrecision::Unstated;
    let catalog_states_it = matches!(model.quantization.as_str(), "BF16" | "F16" | "F32");
    if !name_states_it
        && !catalog_states_it
        && let Some((label, share)) = model.stored_precision()
    {
        let precision = if label == "FP8" {
            ServedPrecision::EightBit
        } else {
            ServedPrecision::Full
        };
        // Keep a label the catalog already has at this width (MXFP8).
        let same_width = (quant_bpp(&model.quantization) - quant_bpp(label)).abs() < 0.1;
        return (
            precision,
            (!same_width).then_some(label),
            format!(
                "safetensors metadata: {:.1}% of the stored weights are {label}",
                share * 100.0
            ),
        );
    }
    served_precision(&model.name, &model.quantization, is_base_repo)
}

/// True when a repo name says the weights themselves were changed:
/// abliterated or otherwise "uncensored" fine-tunes, pruned or distilled
/// builds. Such a repo is not the base model at another precision, so the
/// ranking puts it after plain re-encodings of the same precision.
pub fn is_modified_weights(name: &str) -> bool {
    has_modification_marker(&basename(name).to_lowercase())
}

/// [`is_modified_weights`] for a repo of `family`, ignoring the family name
/// itself: every repo of `DeepSeek-R1-Distill-Qwen-32B` says "distill", and
/// that is the model's name, not a change to it.
fn is_modified_in_family(name: &str, family_lower: &str) -> bool {
    let repo = basename(name).to_lowercase();
    if family_lower.is_empty() {
        return has_modification_marker(&repo);
    }
    has_modification_marker(&repo.replacen(family_lower, " ", 1))
}

/// True when a repo name says its refusal behaviour was removed: abliterated,
/// Heretic, derestricted or otherwise "uncensored" builds, or when the
/// embedded catalog marks the repo as uncensored.
pub fn is_uncensored(name: &str) -> bool {
    has_uncensored_marker(&basename(name).to_lowercase())
        || crate::models::catalog_marks_uncensored(name)
}

fn has_uncensored_marker(repo: &str) -> bool {
    [
        "ablit",
        "obliterat",
        "uncensored",
        "derestricted",
        "derisked",
        "heretic",
        "heresy",
    ]
    .iter()
    .any(|marker| repo.contains(marker))
}

fn has_modification_marker(repo: &str) -> bool {
    has_uncensored_marker(repo)
        || ["pruned", "reap", "distill"]
            .iter()
            .any(|marker| repo.contains(marker))
}

/// The token that follows the family name in a repo name: `flash` for
/// `GLM-5.3-Flash-FP8` in family `GLM-5.3`. `None` when nothing follows.
fn token_after_family(name: &str, family_lower: &str) -> Option<String> {
    let repo = basename(name).to_lowercase();
    let rest = &repo[repo.find(family_lower)? + family_lower.len()..];
    rest.split(|c: char| !c.is_alphanumeric())
        .find(|t| !t.is_empty())
        .map(str::to_string)
}

/// The family's base repo: an entry whose repo name is exactly the family
/// name, the earliest-released one when several orgs publish it (the
/// original appears before its mirrors).
fn reference_model<'a>(matches: &[&'a LlmModel], family: &str) -> Option<&'a LlmModel> {
    let family = family.trim().to_lowercase();
    matches
        .iter()
        .filter(|m| basename(&m.name).to_lowercase() == family)
        .min_by(|a, b| {
            let date = |m: &LlmModel| m.release_date.clone().unwrap_or_else(|| "9999".to_string());
            date(a).cmp(&date(b)).then_with(|| a.name.cmp(&b.name))
        })
        .copied()
}

/// How many model names an ambiguous family name offers.
const AMBIGUOUS_NAMES_SHOWN: usize = 8;

/// Find the catalog entries of `family` that vLLM could serve.
pub fn select_family(models: &[LlmModel], family: &str) -> FamilySelection {
    select_family_on(models, family, None)
}

/// [`select_family`] for `system`: it also leaves out the repos no other
/// ranking would offer there, the ones the GPU backend cannot run and the
/// catalog entries flagged as unreliable (see
/// [`crate::analysis::rankable_models`]). The base repo is still found among
/// all entries, so the others are compared against it either way.
pub fn select_family_on(
    models: &[LlmModel],
    family: &str,
    system: Option<&SystemSpecs>,
) -> FamilySelection {
    let matches: Vec<&LlmModel> = models
        .iter()
        .filter(|m| name_in_family(&m.name, family))
        .collect();
    let reference = reference_model(&matches, family);
    let mut selection = FamilySelection {
        reference: reference.map(|m| m.name.clone()),
        ..Default::default()
    };
    let family_lower = family.trim().to_lowercase();
    // No repo is named exactly the family, and the matches are not one
    // network: the name is a prefix of several models. Ranking them together
    // would put a small model's BF16 repo above a large model's FP8 one.
    if reference.is_none() {
        let mut shapes: Vec<(u32, u32)> = matches
            .iter()
            .filter(|m| !is_not_vllm_format(m))
            .filter_map(|m| m.num_hidden_layers.zip(m.hidden_size))
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        if shapes.len() > 1 {
            let mut names: Vec<String> = matches
                .iter()
                .filter(|m| !is_not_vllm_format(m))
                .map(|m| basename(&m.name))
                .filter(|name| {
                    let (precision, _, _) = served_precision(name, "", false);
                    precision == ServedPrecision::Unstated
                        && !is_modified_in_family(name, &family_lower)
                })
                .map(str::to_string)
                .collect();
            // Every match may name a precision (`GPTQ-Int8` typed as the
            // family). The name is still ambiguous, so offer the repos as
            // they are named.
            if names.is_empty() {
                names = matches
                    .iter()
                    .filter(|m| !is_not_vllm_format(m))
                    .map(|m| basename(&m.name).to_string())
                    .collect();
            }
            names.sort();
            names.dedup();
            // A prefix can match hundreds of repos. Offer the plainest
            // names: the ones that start with what was typed, shortest
            // first.
            let starts = |name: &String| name.to_lowercase().starts_with(&family_lower);
            if names.iter().any(starts) {
                names.retain(starts);
            }
            names.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            names.truncate(AMBIGUOUS_NAMES_SHOWN);
            selection.ambiguous = names;
            return selection;
        }
    }
    // How small a repo may be next to the base repo and still be the same
    // network. Unpacked weights report the base repo's count. Packed ones
    // report fewer elements: 4-bit weights packed eight to an int32 come to
    // 0.11-0.22 of it in the catalog, 8-bit ones about twice that.
    let min_size_fraction = |model: &LlmModel| match served_precision(&model.name, "", false).0 {
        ServedPrecision::FourBit => 0.08,
        ServedPrecision::EightBit => 0.2,
        _ => 0.25,
    };
    // Whether the catalog shows `model` to be a different network from the
    // base repo. Unknown fields cannot show a difference.
    let differs = |model: &LlmModel| {
        reference.is_some_and(|r| {
            let differ =
                |a: Option<u32>, b: Option<u32>| matches!((a, b), (Some(a), Some(b)) if a != b);
            let arch_differs = matches!(
                (r.architecture.as_deref(), model.architecture.as_deref()),
                (Some(a), Some(b)) if !a.eq_ignore_ascii_case(b)
            );
            arch_differs
                || differ(r.num_hidden_layers, model.num_hidden_layers)
                || differ(r.hidden_size, model.hidden_size)
                // A repack reports fewer elements than the base repo, but
                // never a small fraction of what its packing explains.
                || model.params_b() < r.params_b() * min_size_fraction(model)
        })
    };
    // Whether the catalog shows `model` to be the base network: it does not
    // differ, and at least one dimension is known on both sides and equal.
    let confirmed_same = |model: &LlmModel| {
        reference.is_some_and(|r| {
            let same =
                |a: Option<u32>, b: Option<u32>| matches!((a, b), (Some(a), Some(b)) if a == b);
            !differs(model)
                && (same(r.num_hidden_layers, model.num_hidden_layers)
                    || same(r.hidden_size, model.hidden_size))
        })
    };
    let next_token = |model: &LlmModel| token_after_family(&model.name, &family_lower);
    // Tokens that follow the family name on a repo known to be the base
    // network (`Instruct` on `Llama-3.1-8B-Instruct`). Such a token describes
    // the family, so it never marks a sibling.
    let family_tokens: Vec<String> = matches
        .iter()
        .filter(|m| confirmed_same(m))
        .filter_map(|m| next_token(m))
        .collect();
    // Sibling models name themselves after the family (`GLM-5.3-Flash`). A
    // repack of a sibling whose own dimensions are missing from the catalog
    // is still that sibling, so it is recognised by the same next token.
    //
    // A repo whose name says its weights were changed (pruned, distilled)
    // differs because of that change, not because it is a sibling, so it
    // contributes no token: one pruned `…-Instruct-pruned` repo must not
    // remove every `…-Instruct` repo from the family.
    let sibling_tokens: Vec<String> = matches
        .iter()
        .filter(|m| differs(m) && !is_modified_in_family(&m.name, &family_lower))
        .filter_map(|m| next_token(m))
        .filter(|t| !is_precision_token(t) && !is_modified_weights(t))
        .filter(|t| !family_tokens.contains(t))
        .collect();
    for model in matches {
        if is_not_vllm_format(model) {
            selection
                .skipped
                .push((model.name.clone(), SkipReason::NotVllmFormat));
            continue;
        }
        let named_after_sibling = token_after_family(&model.name, &family_lower)
            .is_some_and(|t| sibling_tokens.contains(&t));
        if differs(model) || named_after_sibling {
            selection
                .skipped
                .push((model.name.clone(), SkipReason::DifferentArchitecture));
            continue;
        }
        if let Some(system) = system {
            if !crate::fit::backend_compatible(model, system) {
                selection
                    .skipped
                    .push((model.name.clone(), SkipReason::UnsupportedOnBackend));
                continue;
            }
            if model.is_sanitization_demoted() {
                selection
                    .skipped
                    .push((model.name.clone(), SkipReason::SuspectCatalogEntry));
                continue;
            }
        }
        let is_base = basename(&model.name).to_lowercase() == family_lower;
        let (precision, relabel, basis) = member_precision(model, is_base);
        let modified = is_modified_in_family(&model.name, &family_lower);
        let mut model = model.clone();
        let mut basis = basis;
        if let Some(label) = relabel {
            model.quantization = label.to_string();
        }
        // A quantized repack stores packed tensors, so the catalog's count
        // for it is elements, not parameters: a fraction of the model's
        // size. The base repo's count is the model's, and the bytes per
        // parameter of the served precision are applied to that.
        if let Some(r) = reference
            && !modified
            && matches!(
                precision,
                ServedPrecision::FourBit | ServedPrecision::EightBit
            )
            && model.params_b() < r.params_b() * 0.95
        {
            model.parameters_raw = Some((r.params_b() * 1e9) as u64);
            model.parameter_count = r.parameter_count.clone();
            basis.push_str(
                "; sized at the base repo's parameter count, because the catalog counts this repo's packed tensors",
            );
        }
        selection.members.push(FamilyMember {
            model,
            precision,
            basis,
            modified,
        });
    }
    selection
}

/// True for a name token that states a precision or packing (`fp8`,
/// `nvfp4`, `bf16`, `w4a16`, `awq`), which describes the same model and so
/// never marks a sibling.
fn is_precision_token(token: &str) -> bool {
    let (precision, _, _) = served_precision(token, "", false);
    precision != ServedPrecision::Unstated
}

/// A family's variants analysed against `system` and ranked.
pub struct FamilyRanking {
    pub selection_reference: Option<String>,
    /// Variants that fit at `min_fit` or better, best first.
    pub fits: Vec<ModelFit>,
    /// `fits[i]`'s served precision, same length and order as `fits`. Kept
    /// as a separate, additive field rather than folding into `fits` itself,
    /// so existing callers matching on `Vec<ModelFit>` (the CLI, the REST/MCP
    /// JSON, every existing test keyed on `ranking.fits[i]`) are unaffected.
    pub precisions: Vec<ServedPrecision>,
    /// Servable variants that were analysed, fitting or not.
    pub analysed: usize,
    pub skipped: Vec<(String, SkipReason)>,
    /// The models to choose from when the name covers several (see
    /// [`FamilySelection::ambiguous`]); nothing is ranked then.
    pub ambiguous: Vec<String>,
}

fn fit_rank(level: FitLevel) -> u8 {
    match level {
        FitLevel::Perfect => 3,
        FitLevel::Good => 2,
        FitLevel::Marginal => 1,
        FitLevel::TooTight => 0,
    }
}

/// Analyse every servable variant of `family` for vLLM on `system` and rank
/// the ones that fit.
///
/// Order: highest served precision first; then repos whose weights are not
/// modified (see [`is_modified_weights`]); then repos from the base repo's
/// org; then the better fit level, the higher score, and the name.
///
/// `min_fit` is the lowest fit level kept. A variant that does not fit
/// (`TooTight`) is never returned, whatever `min_fit` says; `analysed` still
/// counts it.
pub fn rank_family(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
) -> FamilyRanking {
    rank_family_for_engine(
        models,
        family,
        system,
        context_limit,
        min_fit,
        ClusterEngine::Vllm,
    )
}

/// [`rank_family`] for `engine`. SGLang uses the split rules it inherited from
/// vLLM, so the ranking and the memory figures match; the notes name the engine.
pub fn rank_family_for_engine(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    engine: ClusterEngine,
) -> FamilyRanking {
    rank_family_with(models, family, system, context_limit, min_fit, None, engine)
}

/// [`rank_family`], sizing every variant as the pipeline layout
/// `pipeline_pin` (TP, PP) when one is given instead of letting the fit
/// choose a layout.
fn rank_family_with(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    pipeline_pin: Option<(u32, u32)>,
    engine: ClusterEngine,
) -> FamilyRanking {
    let selection = select_family_on(models, family, Some(system));
    let reference_org = selection.reference.as_deref().map(org);
    let analysed = selection.members.len();

    let mut ranked: Vec<(ServedPrecision, bool, bool, ModelFit)> = selection
        .members
        .iter()
        .map(|member| {
            let mut fit = match pipeline_pin {
                Some((tp, pp)) => ModelFit::analyze_for_pipeline_engine(
                    &member.model,
                    system,
                    context_limit,
                    tp,
                    pp,
                    engine,
                ),
                None => ModelFit::analyze_with_forced_runtime_for_engine(
                    &member.model,
                    system,
                    context_limit,
                    Some(InferenceRuntime::Vllm),
                    engine,
                ),
            };
            fit.notes.push(format!(
                "Family {}: served at {} precision ({})",
                family.trim(),
                member.precision.label(),
                member.basis
            ));
            if member.modified {
                fit.notes.push(format!(
                    "Family {}: the repo name says these weights are modified (fine-tuned, pruned or distilled), so it ranks after plain re-encodings at the same precision",
                    family.trim()
                ));
            }
            let same_org = reference_org
                .as_deref()
                .is_some_and(|o| !o.is_empty() && org(&member.model.name) == o);
            (member.precision, !member.modified, same_org, fit)
        })
        .filter(|(_, _, _, fit)| fit_rank(fit.fit_level) >= fit_rank(min_fit).max(1))
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.cmp(&a.1))
            .then(b.2.cmp(&a.2))
            .then(fit_rank(b.3.fit_level).cmp(&fit_rank(a.3.fit_level)))
            .then(b.3.score.total_cmp(&a.3.score))
            .then_with(|| a.3.model.name.cmp(&b.3.model.name))
    });

    let precisions = ranked.iter().map(|(precision, ..)| *precision).collect();
    FamilyRanking {
        selection_reference: selection.reference,
        fits: ranked.into_iter().map(|(_, _, _, fit)| fit).collect(),
        precisions,
        analysed,
        skipped: selection.skipped,
        ambiguous: selection.ambiguous,
    }
}

/// Catalog repo basenames with no precision/modification token recognised by
/// [`served_precision`]/[`is_modified_weights`] — the "plain family name"
/// candidates a fuzzy lookup can suggest, deduplicated.
fn candidate_family_names(models: &[LlmModel]) -> Vec<String> {
    let mut names: Vec<String> = models
        .iter()
        .map(|m| basename(&m.name))
        .filter(|name| {
            let (precision, _, _) = served_precision(name, "", false);
            precision == ServedPrecision::Unstated && !is_modified_weights(name)
        })
        .map(str::to_string)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Character trigrams of `s` (lowercased), for a dependency-free closeness
/// score. Shorter than 3 characters yields the whole lowercased string as its
/// one "trigram", so short names still compare.
fn trigrams(s: &str) -> std::collections::HashSet<String> {
    let s = s.to_lowercase();
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 3 {
        return std::collections::HashSet::from([s]);
    }
    chars.windows(3).map(|w| w.iter().collect()).collect()
}

/// Sørensen–Dice overlap of two trigram sets: `2|A∩B| / (|A|+|B|)`, in
/// `[0.0, 1.0]`.
fn trigram_similarity(a: &str, b: &str) -> f64 {
    let (ta, tb) = (trigrams(a), trigrams(b));
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let shared = ta.intersection(&tb).count() as f64;
    2.0 * shared / (ta.len() + tb.len()) as f64
}

/// `name` with only its letters and digits, lowercased, so "glm53" finds
/// "GLM-5.3".
fn squashed(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Where the characters of `needle`, taken in order, are all found in
/// `haystack`: the index just past the last one. `None` when they are not
/// all there. A smaller end means the match sits nearer the start.
fn subsequence_end(needle: &str, haystack: &str) -> Option<usize> {
    let mut rest = haystack.chars().enumerate();
    let mut end = 0;
    for c in needle.chars() {
        end = rest.find(|(_, h)| *h == c)?.0 + 1;
    }
    Some(end)
}

/// The catalog's plain family names, prepared once so a picker can search
/// them again on every key.
#[derive(Debug, Clone, Default)]
pub struct FamilyIndex {
    /// Each name with its letters-and-digits form.
    names: Vec<(String, String)>,
    /// Every catalog repo basename, lowercased: names the list does not
    /// offer (a repo that states its precision, say) but that can be planned
    /// as typed.
    repos: std::collections::HashSet<String>,
}

impl FamilyIndex {
    /// Only formats vLLM serves are offered, so every suggestion can lead
    /// to a plan.
    pub fn new(models: &[LlmModel]) -> Self {
        let servable: Vec<LlmModel> = models
            .iter()
            .filter(|model| !is_not_vllm_format(model))
            .cloned()
            .collect();
        let mut index = Self::from_names(candidate_family_names(&servable));
        index.repos = servable
            .iter()
            .map(|model| basename(&model.name).to_lowercase())
            .collect();
        index
    }

    /// True when `text` is itself a catalog repo's name, with or without
    /// its organisation. Such text is planned as typed.
    pub fn is_repo_name(&self, text: &str) -> bool {
        self.repos.contains(&basename(text.trim()).to_lowercase())
    }

    pub fn from_names(names: Vec<String>) -> Self {
        FamilyIndex {
            repos: names.iter().map(|name| name.to_lowercase()).collect(),
            names: names
                .into_iter()
                .map(|name| {
                    let plain = squashed(&name);
                    (name, plain)
                })
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The names that match what has been typed so far, best first.
    /// Punctuation and case are ignored. An exact name comes first, then
    /// names that start with the text, names that contain it, and names that
    /// hold its characters in order (the earlier in the name, the better).
    /// When those leave room, names that are merely close (a typo after the
    /// first two characters) fill it. An empty `query` matches nothing.
    pub fn search(&self, query: &str, limit: usize) -> Vec<String> {
        let typed = squashed(query);
        if typed.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(u8, usize, usize, &String)> = self
            .names
            .iter()
            .filter_map(|(name, plain)| {
                let (tier, end) = if *plain == typed {
                    (0, 0)
                } else if plain.starts_with(&typed) {
                    (1, 0)
                } else if plain.contains(&typed) {
                    (2, 0)
                } else {
                    (3, subsequence_end(&typed, plain)?)
                };
                Some((tier, end, name.len(), name))
            })
            .collect();
        scored.sort();
        let mut found: Vec<String> = scored
            .into_iter()
            .take(limit)
            .map(|(_, _, _, name)| name.clone())
            .collect();
        // Typos: compared only against names that begin the same way, so a
        // key press never scores the whole catalog.
        if found.len() < limit && typed.chars().count() >= 4 {
            let head: String = typed.chars().take(2).collect();
            let mut close: Vec<(f64, &String)> = self
                .names
                .iter()
                .filter(|(name, plain)| plain.starts_with(&head) && !found.contains(name))
                .map(|(name, _)| (trigram_similarity(name, query.trim()), name))
                .filter(|(score, _)| *score >= 0.3)
                .collect();
            close.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
            let room = limit - found.len();
            found.extend(close.into_iter().take(room).map(|(_, name)| name.clone()));
        }
        found
    }
}

/// Catalog family names close to `query`, best first, for when nothing
/// matched it at all. No new dependency: a local trigram (character 3-gram)
/// Sørensen–Dice score, the same style of substring/term heuristic already
/// used by [`name_in_family`] and [`crate::models::ModelDatabase::find_model`]
/// elsewhere in llmfit, extended just enough to tolerate a typo.
pub fn suggest_family_names(models: &[LlmModel], query: &str, limit: usize) -> Vec<String> {
    const FLOOR: f64 = 0.2;
    let mut scored: Vec<(f64, String)> = candidate_family_names(models)
        .into_iter()
        .map(|name| (trigram_similarity(&name, query.trim()), name))
        .filter(|(score, _)| *score >= FLOOR)
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, name)| name)
        .collect()
}

/// One family variant, ranked against a cluster, with its concurrent-session
/// capacity at that variant's TP/PP-shard memory pool.
pub struct PlannedVariant {
    pub precision: ServedPrecision,
    pub fit: ModelFit,
    pub concurrency: crate::concurrency::ConcurrencyEstimate,
}

/// A family planned against one cluster/system: ranked variants, each with a
/// concurrency estimate, plus what [`rank_family`] already reports about the
/// selection.
pub struct ClusterPlan {
    pub selection_reference: Option<String>,
    pub variants: Vec<PlannedVariant>,
    pub analysed: usize,
    pub skipped: Vec<(String, SkipReason)>,
    /// Close catalog family names, non-empty only when nothing matched
    /// `family` at all (not just "matched but filtered out").
    pub suggestions: Vec<String>,
    /// The models to choose from when the name covers several (see
    /// [`FamilySelection::ambiguous`]); nothing is ranked then.
    pub ambiguous: Vec<String>,
}

/// Rank `family`'s vLLM-servable variants against `system` (as [`rank_family`]
/// already does), optionally keep only one served precision, and attach a
/// concurrent-session estimate to each surviving variant.
///
/// `contexts` and `kv` are passed to the concurrency estimate with each fit's
/// own `memory_available_gb`/`best_quant`/`run_mode`. A cluster fit scopes
/// that pool to the GPUs serving one copy, not the whole cluster: the TP
/// group for a single-stage fit
/// ([`crate::concurrency::estimate_tensor_parallel_concurrency`]), or one stage's GPUs for a
/// pipeline-parallel fit, where every stage is sized on its own
/// ([`crate::concurrency::estimate_pipeline_concurrency`]).
#[allow(clippy::too_many_arguments)]
pub fn plan_family(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    precision_pin: Option<ServedPrecision>,
    contexts: &[u32],
    kv: crate::models::KvQuant,
) -> ClusterPlan {
    plan_family_for_engine(
        models,
        family,
        system,
        context_limit,
        min_fit,
        precision_pin,
        contexts,
        kv,
        ClusterEngine::Vllm,
    )
}

/// [`plan_family`] for `engine`. The concurrency estimate is unchanged; the
/// notes name the engine.
#[allow(clippy::too_many_arguments)]
pub fn plan_family_for_engine(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    precision_pin: Option<ServedPrecision>,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    engine: ClusterEngine,
) -> ClusterPlan {
    plan_family_with(
        models,
        family,
        system,
        context_limit,
        min_fit,
        precision_pin,
        contexts,
        kv,
        None,
        engine,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_family_with(
    models: &[LlmModel],
    family: &str,
    system: &SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    precision_pin: Option<ServedPrecision>,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    pipeline_pin: Option<(u32, u32)>,
    engine: ClusterEngine,
) -> ClusterPlan {
    let ranking = rank_family_with(
        models,
        family,
        system,
        context_limit,
        min_fit,
        pipeline_pin,
        engine,
    );
    // Suggest other names only when nothing in the catalog matched. A family
    // whose repos were all skipped (GGUF only, say) did match.
    let suggestions =
        if ranking.analysed == 0 && ranking.skipped.is_empty() && ranking.ambiguous.is_empty() {
            suggest_family_names(models, family, 5)
        } else {
            Vec::new()
        };
    let variants = ranking
        .fits
        .into_iter()
        .zip(ranking.precisions)
        .filter(|(_, precision)| precision_pin.is_none_or(|pin| pin == *precision))
        .map(|(fit, precision)| {
            let concurrency = crate::concurrency::estimate_fit_concurrency(
                &fit,
                system,
                &fit.best_quant,
                kv,
                contexts,
                context_limit,
            );
            PlannedVariant {
                precision,
                fit,
                concurrency,
            }
        })
        .collect();

    ClusterPlan {
        selection_reference: ranking.selection_reference,
        variants,
        analysed: ranking.analysed,
        skipped: ranking.skipped,
        suggestions,
        ambiguous: ranking.ambiguous,
    }
}

/// What `cluster plan` was asked to lay out, beyond ranking the family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutRequest {
    /// GPUs in each replica's tensor-parallel group. `None` picks, for each
    /// variant, the narrowest group that holds it on one node, which places
    /// the most replicas.
    pub tp: Option<u32>,
    /// Pipeline stages per replica. Needs `tp`. `None` is one stage.
    pub pp: Option<u32>,
    pub replicas: crate::placement::ReplicaRequest,
}

/// One variant laid out as replicas.
pub struct LayoutVariant {
    /// The variant sized for one replica's GPUs, not the whole cluster.
    pub variant: PlannedVariant,
    /// Where its replicas go.
    pub packing: crate::placement::Packing,
    /// Why a narrower tensor-parallel group was not used, with the numbers.
    pub narrower: Option<String>,
}

/// A family laid out as replicas on a cluster.
pub struct LayoutPlan {
    pub selection_reference: Option<String>,
    /// Variants that fit one replica's GPUs, ranked as [`rank_family`] ranks
    /// them on the widest single node.
    pub variants: Vec<LayoutVariant>,
    pub analysed: usize,
    pub skipped: Vec<(String, SkipReason)>,
    pub suggestions: Vec<String>,
    pub ambiguous: Vec<String>,
}

/// Lay a family's variants out as replicas on `cluster`.
///
/// Each candidate layout is sized against the GPUs one replica would use
/// ([`ClusterConfig::replica_pool`]), with the same fit the ranking uses, so
/// a variant is offered only at a layout vLLM accepts and whose memory fits.
/// `specs_for` turns a cluster into the specs to fit against; callers apply
/// their hardware overrides there. Replicas are then placed by
/// [`crate::placement::pack`].
#[allow(clippy::too_many_arguments)]
pub fn plan_family_layout(
    models: &[LlmModel],
    family: &str,
    cluster: &crate::cluster::ClusterConfig,
    specs_for: &dyn Fn(&crate::cluster::ClusterConfig) -> SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    precision_pin: Option<ServedPrecision>,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    request: LayoutRequest,
) -> LayoutPlan {
    plan_family_layout_for_engine(
        models,
        family,
        cluster,
        specs_for,
        context_limit,
        min_fit,
        precision_pin,
        contexts,
        kv,
        request,
        ClusterEngine::Vllm,
    )
}

/// [`plan_family_layout`] for `engine`. The split rules are the ones SGLang
/// inherited from vLLM, so only the name of the plan changes.
#[allow(clippy::too_many_arguments)]
pub fn plan_family_layout_for_engine(
    models: &[LlmModel],
    family: &str,
    cluster: &crate::cluster::ClusterConfig,
    specs_for: &dyn Fn(&crate::cluster::ClusterConfig) -> SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    precision_pin: Option<ServedPrecision>,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    request: LayoutRequest,
    engine: ClusterEngine,
) -> LayoutPlan {
    use crate::placement::{NodeGpus, ReplicaShape, pack};

    let nodes: Vec<NodeGpus> = cluster
        .nodes
        .iter()
        .filter(|n| n.gpu_count > 0)
        .map(|n| NodeGpus {
            hostname: n.hostname.clone(),
            gpus: n.gpu_count,
        })
        .collect();
    let widest = nodes.iter().map(|n| n.gpus).max().unwrap_or(0);
    let plan_shape = |shape: ReplicaShape| {
        cluster.replica_pool(shape.tp, shape.pp).map(|pool| {
            plan_family_with(
                models,
                family,
                &specs_for(&pool),
                context_limit,
                min_fit,
                precision_pin,
                contexts,
                kv,
                (shape.pp > 1).then_some((shape.tp, shape.pp)),
                engine,
            )
        })
    };
    // A variant counts at a shape only when the fit settled on exactly that
    // layout: a narrower split means the stated one is invalid for the
    // model or does not fit.
    let at_shape = |fit: &ModelFit, shape: ReplicaShape| {
        fit.tp_size == Some(shape.tp) && fit.pp_size == Some(shape.pp)
    };
    let shapes: Vec<ReplicaShape> = match request.tp {
        Some(tp) => vec![ReplicaShape {
            tp,
            pp: request.pp.unwrap_or(1),
        }],
        None => (1..=widest).map(|tp| ReplicaShape { tp, pp: 1 }).collect(),
    };

    let mut meta: Option<ClusterPlan> = None;
    // Variant name -> (shape, variant), at the first (narrowest) shape that
    // holds it. `order` is the ranking on the last shape planned, which for
    // the automatic search is the widest node and so holds every variant
    // that fits anywhere.
    let mut chosen: Vec<(ReplicaShape, PlannedVariant)> = Vec::new();
    let mut order: Vec<String> = Vec::new();
    for &shape in &shapes {
        let Some(mut plan) = plan_shape(shape) else {
            continue;
        };
        order = plan
            .variants
            .iter()
            .map(|v| v.fit.model.name.clone())
            .collect();
        for variant in std::mem::take(&mut plan.variants) {
            if at_shape(&variant.fit, shape)
                && !chosen
                    .iter()
                    .any(|(_, v)| v.fit.model.name == variant.fit.model.name)
            {
                chosen.push((shape, variant));
            }
        }
        meta = Some(plan);
    }
    let rank = |name: &str| order.iter().position(|n| n == name).unwrap_or(usize::MAX);
    chosen.sort_by(|a, b| {
        rank(&a.1.fit.model.name)
            .cmp(&rank(&b.1.fit.model.name))
            .then_with(|| a.1.fit.model.name.cmp(&b.1.fit.model.name))
    });

    let per_gpu = specs_for(cluster).gpu_vram_gb.unwrap_or(0.0);
    let variants = chosen
        .into_iter()
        .map(|(shape, variant)| {
            // The next narrower split vLLM would accept, and what it needs.
            let narrower = (request.tp.is_none() && shape.tp > 1)
                .then(|| {
                    (1..shape.tp)
                        .rev()
                        .find(|&tp| {
                            crate::fit::tensor_parallel_layout(&variant.fit.model, tp)
                                == crate::fit::TpLayout::Valid
                        })
                        .and_then(|tp| {
                            let pool = cluster.replica_pool(tp, 1)?;
                            let fit = ModelFit::analyze_with_forced_runtime_for_engine(
                                &variant.fit.model,
                                &specs_for(&pool),
                                context_limit,
                                Some(InferenceRuntime::Vllm),
                                engine,
                            );
                            (fit.memory_required_gb > 0.0).then(|| {
                                let needed = fit.memory_required_gb / f64::from(tp);
                                // A split refused only by the fit ceiling
                                // needs less than the card's size, so say
                                // what the card may hold.
                                let usable = crate::fit::quant_budget(per_gpu);
                                if needed <= per_gpu {
                                    format!(
                                        "TP={tp} needs {needed:.1} GB per GPU; a {per_gpu:.0} GB GPU may be filled to {usable:.1} GB"
                                    )
                                } else {
                                    format!(
                                        "TP={tp} needs {needed:.0} GB per GPU; each GPU has {per_gpu:.0} GB"
                                    )
                                }
                            })
                        })
                })
                .flatten();
            LayoutVariant {
                packing: pack(&nodes, shape, request.replicas),
                variant,
                narrower,
            }
        })
        .collect();

    // No layout could even be sized (more stages than nodes, say). The
    // family may still be a real one, so resolve its name against the whole
    // cluster: "this layout does not run" is not "no such model".
    let meta = meta.unwrap_or_else(|| {
        let mut plan = plan_family_with(
            models,
            family,
            &specs_for(cluster),
            context_limit,
            min_fit,
            precision_pin,
            contexts,
            kv,
            None,
            engine,
        );
        plan.variants.clear();
        plan
    });
    LayoutPlan {
        selection_reference: meta.selection_reference,
        variants,
        analysed: meta.analysed,
        skipped: meta.skipped,
        suggestions: meta.suggestions,
        ambiguous: meta.ambiguous,
    }
}

/// One model to place beside others on a cluster (`cluster place`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadSpec {
    pub family: String,
    /// Keep only variants served at this precision.
    pub precision: Option<ServedPrecision>,
    /// GPUs per replica. `None` picks the narrowest group that holds the
    /// chosen variant on one node.
    pub tp: Option<u32>,
    pub replicas: crate::placement::ReplicaRequest,
}

impl WorkloadSpec {
    /// Parse `FAMILY[,precision=16bit|8bit|4bit][,tp=N][,replicas=N|max]`.
    /// Replicas default to 1. `Err` says what is wrong with the text.
    pub fn parse(raw: &str) -> Result<Self, String> {
        use crate::placement::ReplicaRequest;
        let mut parts = raw.split(',').map(str::trim);
        let family = parts.next().unwrap_or_default().to_string();
        if family.is_empty() || family.contains('=') {
            return Err("the family name comes first".to_string());
        }
        let mut spec = WorkloadSpec {
            family,
            precision: None,
            tp: None,
            replicas: ReplicaRequest::Exactly(1),
        };
        for part in parts.filter(|p| !p.is_empty()) {
            match part.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
                Some(("precision", v)) => {
                    spec.precision = Some(match v.to_lowercase().as_str() {
                        "16bit" | "bf16" | "fp16" | "full" => ServedPrecision::Full,
                        "8bit" | "fp8" => ServedPrecision::EightBit,
                        "4bit" | "int4" => ServedPrecision::FourBit,
                        _ => return Err(format!("precision '{v}' is not 16bit, 8bit or 4bit")),
                    })
                }
                Some(("tp", v)) => match v.parse::<u32>() {
                    Ok(n) if n > 0 => spec.tp = Some(n),
                    _ => return Err("tp takes a number above 0".to_string()),
                },
                Some(("replicas", v)) if v.eq_ignore_ascii_case("max") => {
                    spec.replicas = ReplicaRequest::Max
                }
                Some(("replicas", v)) => match v.parse::<u32>() {
                    Ok(n) if n > 0 => spec.replicas = ReplicaRequest::Exactly(n),
                    _ => return Err("replicas takes a number above 0 or max".to_string()),
                },
                _ => return Err(format!("'{part}' is not precision=, tp= or replicas=")),
            }
        }
        Ok(spec)
    }
}

impl WorkloadSpec {
    /// The text [`WorkloadSpec::parse`] reads back to this spec. Options at
    /// their defaults are left out.
    pub fn to_text(&self) -> String {
        use crate::placement::ReplicaRequest;
        let mut text = self.family.clone();
        if let Some(precision) = self.precision {
            text.push_str(match precision {
                ServedPrecision::Full => ",precision=16bit",
                ServedPrecision::EightBit => ",precision=8bit",
                ServedPrecision::FourBit => ",precision=4bit",
                ServedPrecision::Unstated => "",
            });
        }
        if let Some(tp) = self.tp {
            text.push_str(&format!(",tp={tp}"));
        }
        match self.replicas {
            ReplicaRequest::Max => text.push_str(",replicas=max"),
            ReplicaRequest::Exactly(1) => {}
            ReplicaRequest::Exactly(n) => text.push_str(&format!(",replicas={n}")),
        }
        text
    }
}

/// Why a workload could not be turned into something to place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkloadError {
    /// The name is a prefix of several different models; these are some.
    Ambiguous(Vec<String>),
    /// No catalog model has this name; these are close.
    NotFound(Vec<String>),
    /// The family matched, but no variant runs as a replica on one node
    /// with these settings.
    NoNodeLocalVariant,
}

/// A workload resolved to one variant and a group size.
pub struct PlannedWorkload {
    pub spec: WorkloadSpec,
    /// The best-ranked variant that runs on one node, sized for one replica.
    pub variant: PlannedVariant,
    /// GPUs per replica.
    pub tp: u32,
    /// Why a narrower group was not used.
    pub narrower: Option<String>,
}

/// Several models placed on one cluster.
pub struct PlacePlan {
    /// One per workload, in the order given.
    pub workloads: Vec<PlannedWorkload>,
    /// `packing.workloads[i]` is where `workloads[i]` went.
    pub packing: crate::placement::MultiPacking,
}

/// Resolve each workload to its best-ranked variant that fits on one node,
/// then place them all with [`crate::placement::pack_workloads`]. `Err`
/// names the first workload (by index) that could not be resolved.
///
/// Every replica sits on a single node: a model that only fits across nodes
/// is [`WorkloadError::NoNodeLocalVariant`] here, and `cluster plan --tp`
/// is the tool for it.
#[allow(clippy::too_many_arguments)]
pub fn place_workloads(
    models: &[LlmModel],
    cluster: &crate::cluster::ClusterConfig,
    specs_for: &dyn Fn(&crate::cluster::ClusterConfig) -> SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    specs: &[WorkloadSpec],
) -> Result<PlacePlan, (usize, WorkloadError)> {
    place_workloads_for_engine(
        models,
        cluster,
        specs_for,
        context_limit,
        min_fit,
        contexts,
        kv,
        specs,
        ClusterEngine::Vllm,
    )
}

/// [`place_workloads`] for `engine`. Node-local placement is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn place_workloads_for_engine(
    models: &[LlmModel],
    cluster: &crate::cluster::ClusterConfig,
    specs_for: &dyn Fn(&crate::cluster::ClusterConfig) -> SystemSpecs,
    context_limit: Option<u32>,
    min_fit: FitLevel,
    contexts: &[u32],
    kv: crate::models::KvQuant,
    specs: &[WorkloadSpec],
    engine: ClusterEngine,
) -> Result<PlacePlan, (usize, WorkloadError)> {
    use crate::placement::{NodeGpus, ReplicaRequest, WorkloadRequest, pack_workloads};

    let nodes: Vec<NodeGpus> = cluster
        .nodes
        .iter()
        .filter(|n| n.gpu_count > 0)
        .map(|n| NodeGpus {
            hostname: n.hostname.clone(),
            gpus: n.gpu_count,
        })
        .collect();
    let widest = nodes.iter().map(|n| n.gpus).max().unwrap_or(0);
    let mut workloads = Vec::new();
    for (index, spec) in specs.iter().enumerate() {
        let plan = plan_family_layout_for_engine(
            models,
            &spec.family,
            cluster,
            specs_for,
            context_limit,
            min_fit,
            spec.precision,
            contexts,
            kv,
            LayoutRequest {
                tp: spec.tp,
                pp: None,
                replicas: ReplicaRequest::Max,
            },
            engine,
        );
        if !plan.ambiguous.is_empty() {
            return Err((index, WorkloadError::Ambiguous(plan.ambiguous)));
        }
        if plan.analysed == 0 && plan.skipped.is_empty() {
            return Err((index, WorkloadError::NotFound(plan.suggestions)));
        }
        let Some(best) = plan
            .variants
            .into_iter()
            .find(|v| v.packing.shape.pp == 1 && v.packing.shape.tp <= widest)
        else {
            return Err((index, WorkloadError::NoNodeLocalVariant));
        };
        workloads.push(PlannedWorkload {
            spec: spec.clone(),
            tp: best.packing.shape.tp,
            variant: best.variant,
            narrower: best.narrower,
        });
    }
    let requests: Vec<WorkloadRequest> = workloads
        .iter()
        .map(|w| WorkloadRequest {
            tp: w.tp,
            replicas: w.spec.replicas,
        })
        .collect();
    Ok(PlacePlan {
        packing: pack_workloads(&nodes, &requests),
        workloads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{ClusterConfig, ClusterNode};
    use crate::hardware::GpuBackend;

    #[test]
    fn is_uncensored_reads_refusal_removal_markers_from_repo_name() {
        for name in [
            "huihui-ai/Huihui-Qwen3.5-9B-abliterated",
            "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
            "heretic-org/Qwen3-4B-Instruct-2507-heretic",
            "lab/GLM-5.3-ABLITERATED-FP8",
            "lab/Model-Derestricted",
            "OBLITERATUS/Gemma-4-12B-OBLITERATED",
            "sci4ai/Qwen2.5-VL-7B-Instruct-Ablit",
            "Hikari07jp/MiMo-V2.6-Distill-Qwen-9B-Ablitrated",
            "MuXodious/Maginum-Cydoms-24B-absolute-heresy",
        ] {
            assert!(is_uncensored(name), "{name} should be uncensored");
        }
        for name in [
            "Qwen/Qwen3.5-9B",
            "lab/Model-REAP-pruned",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            // The org name alone does not mark the weights.
            "abliterated-org/Plain-Model",
        ] {
            assert!(!is_uncensored(name), "{name} should not be uncensored");
        }
    }

    fn model(name: &str, params_b: f64, quant: &str, layers: u32, released: &str) -> LlmModel {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "provider": name.split('/').next().unwrap(),
            "parameter_count": format!("{params_b}B"),
            "parameters_raw": (params_b * 1e9) as u64,
            "min_ram_gb": params_b * 0.6,
            "recommended_ram_gb": params_b,
            "min_vram_gb": params_b * 0.55,
            "quantization": quant,
            "context_length": 131072,
            "use_case": "General purpose text generation",
            "release_date": released,
            "num_hidden_layers": layers,
            "hidden_size": 8192,
            "num_attention_heads": 64,
            "num_key_value_heads": 8
        }))
        .unwrap()
    }

    /// A catalog entry the scraper found no config dimensions for.
    fn unknown_dims(name: &str, params_b: f64) -> LlmModel {
        let mut m = model(name, params_b, "Q4_K_M", 0, "2026-09-12");
        m.num_hidden_layers = None;
        m.hidden_size = None;
        m
    }

    fn catalog() -> Vec<LlmModel> {
        vec![
            model("zai-org/GLM-5.3", 750.0, "Q4_K_M", 80, "2026-08-28"),
            model("mirror/GLM-5.3", 750.0, "Q4_K_M", 80, "2026-09-02"),
            model("zai-org/GLM-5.3-FP8", 750.0, "Q4_K_M", 80, "2026-08-29"),
            model("other/GLM-5.3-FP8", 750.0, "Q4_K_M", 80, "2026-08-30"),
            model("nvidia/GLM-5.3-NVFP4", 750.0, "NVFP4", 80, "2026-09-21"),
            model("lab/GLM-5.3-INT4-FP8Mix", 750.0, "Q4_K_M", 80, "2026-09-01"),
            model("lab/GLM-5.3-PTPC", 750.0, "Q4_K_M", 80, "2026-09-01"),
            model("zai-org/GLM-5.3-Flash", 300.0, "Q4_K_M", 40, "2026-09-10"),
            unknown_dims("lab/GLM-5.3-Flash-Uncensored-FP8", 300.0),
            unknown_dims("lab/GLM-5.3-speculator", 1.2),
            model(
                "lab/GLM-5.3-ABLITERATED-FP8",
                750.0,
                "Q4_K_M",
                80,
                "2026-08-29",
            ),
            model("lab/GLM-5.3-EXL3-3.0bpw", 750.0, "Q4_K_M", 80, "2026-09-01"),
            model(
                "mlx-community/GLM-5.3-4bit",
                750.0,
                "Q4_K_M",
                80,
                "2026-09-01",
            ),
            model("zai-org/GLM-5.30", 10.0, "Q4_K_M", 80, "2026-09-01"),
            model("zai-org/GLM-4.7", 185.0, "Q4_K_M", 60, "2026-01-01"),
        ]
    }

    /// `nodes` × 8 B200-class GPUs.
    /// B200 nodes with these GPU counts, as a saved cluster.
    fn b200_config(gpus: &[u32]) -> ClusterConfig {
        ClusterConfig::from_nodes(
            "10.0.0.1",
            gpus.iter()
                .enumerate()
                .map(|(i, &gpu_count)| ClusterNode {
                    hostname: format!("b200-{}", i + 1),
                    ip: format!("10.0.0.{}", i + 1),
                    gpu_name: "NVIDIA B200".to_string(),
                    gpu_vram_gb: 179.0,
                    total_ram_gb: 2015.0,
                    cpu_cores: 224,
                    gpu_count,
                    allocatable_gpu_count: Some(8),
                    unified_memory: false,
                    is_head: false,
                    backend: Some(GpuBackend::Cuda),
                })
                .collect(),
        )
    }

    fn layout(gpus: &[u32], tp: Option<u32>, pp: Option<u32>) -> LayoutPlan {
        plan_family_layout(
            &catalog(),
            "GLM-5.3",
            &b200_config(gpus),
            &|c| c.to_system_specs(),
            None,
            FitLevel::Marginal,
            None,
            &[8192],
            crate::models::KvQuant::Fp16,
            LayoutRequest {
                tp,
                pp,
                replicas: crate::placement::ReplicaRequest::Max,
            },
        )
    }

    fn names(plan: &LayoutPlan) -> Vec<&str> {
        plan.variants
            .iter()
            .map(|v| v.variant.fit.model.name.as_str())
            .collect()
    }

    /// With no layout stated, each variant gets the narrowest node-local
    /// group that holds it: FP8 needs a whole 8-GPU node, the 4-bit repos
    /// fit in 4 GPUs and so place more replicas (#1376).
    #[test]
    fn layout_picks_the_narrowest_group_that_fits_each_variant() {
        let plan = layout(&[8, 7], None, None);
        let fp8 = &plan.variants[0];
        assert_eq!(fp8.variant.fit.model.name, "zai-org/GLM-5.3-FP8");
        assert_eq!(fp8.packing.shape.label(), "TP=8");
        assert_eq!(fp8.packing.replicas.len(), 1);
        assert_eq!(fp8.packing.replicas[0].groups[0].hostname, "b200-1");
        assert_eq!(fp8.packing.free[0].hostname, "b200-2");
        assert_eq!(fp8.packing.free[0].gpus.len(), 7);
        assert_eq!(
            fp8.packing.shortfall.as_deref(),
            Some(
                "replica 2 needs 8 free GPUs on one node; the most free on any node is 7 (b200-2)"
            )
        );
        assert_eq!(
            fp8.narrower.as_deref(),
            Some("TP=4 needs 187 GB per GPU; each GPU has 179 GB")
        );
        // The fit describes one replica's GPUs, not the whole cluster.
        assert_eq!(fp8.variant.fit.memory_available_gb, 8.0 * 179.0);

        let four_bit = plan
            .variants
            .iter()
            .find(|v| v.variant.fit.model.name == "nvidia/GLM-5.3-NVFP4")
            .expect("the 4-bit repo fits");
        assert_eq!(four_bit.packing.shape.label(), "TP=4");
        assert_eq!(four_bit.packing.replicas.len(), 3);
        // Full precision needs more than one node, so it is not offered
        // as a node-local replica.
        assert!(!names(&plan).contains(&"zai-org/GLM-5.3"));
    }

    #[test]
    fn layout_honours_a_stated_tensor_parallel_size() {
        // TP=4 holds only the 4-bit repos.
        let fours = layout(&[8, 7], Some(4), None);
        assert!(!fours.variants.is_empty());
        assert!(fours.variants.iter().all(|v| {
            v.packing.shape.label() == "TP=4"
                && v.variant.fit.tp_size == Some(4)
                && v.packing.replicas.len() == 3
                && v.narrower.is_none()
        }));
        assert!(!names(&fours).contains(&"zai-org/GLM-5.3-FP8"));
        // 64 attention heads do not split 3 ways.
        assert!(layout(&[8, 7], Some(3), None).variants.is_empty());
        // 15 GPUs cannot supply a 16-wide group; 16 can, across both nodes.
        assert!(layout(&[8, 7], Some(16), None).variants.is_empty());
        let spanning = layout(&[8, 8], Some(16), None);
        assert!(names(&spanning).contains(&"zai-org/GLM-5.3"));
        assert!(spanning.variants.iter().all(|v| {
            v.packing.cross_node_tp
                && v.packing.replicas.len() == 1
                && v.packing.replicas[0].groups.len() == 2
                && v.packing.free.is_empty()
        }));
    }

    #[test]
    fn layout_sizes_a_stated_pipeline_even_when_one_stage_would_fit() {
        // FP8 fits a single TP=8 stage, so the automatic choice never
        // reports it as a pipeline; a stated TP=4 PP=2 still gets figures.
        let plan = layout(&[8, 7], Some(4), Some(2));
        let fp8 = plan
            .variants
            .iter()
            .find(|v| v.variant.fit.model.name == "zai-org/GLM-5.3-FP8")
            .expect("FP8 runs as TP=4 PP=2");
        assert_eq!(
            (fp8.variant.fit.tp_size, fp8.variant.fit.pp_size),
            (Some(4), Some(2))
        );
        assert_eq!(fp8.packing.shape.label(), "TP=4 PP=2");
        assert_eq!(fp8.packing.replicas.len(), 1);
        let hosts: Vec<&str> = fp8.packing.replicas[0]
            .groups
            .iter()
            .map(|g| g.hostname.as_str())
            .collect();
        assert_eq!(hosts, ["b200-1", "b200-2"]);
        // Two stages of 8 on 8 + 7: sized, but nowhere to put it.
        let wide = layout(&[8, 7], Some(8), Some(2));
        assert!(wide.variants.iter().all(|v| v.packing.replicas.is_empty()));
        // More stages than nodes: nothing to size, but the family is known.
        let deep = layout(&[8, 7], Some(1), Some(1_000_000_000));
        assert!(deep.variants.is_empty());
        assert!(deep.analysed > 0);
    }

    #[test]
    fn layout_is_the_same_whatever_order_the_nodes_are_saved_in() {
        let mut reversed = b200_config(&[8, 7, 4]);
        reversed.nodes.reverse();
        let request = LayoutRequest {
            tp: None,
            pp: None,
            replicas: crate::placement::ReplicaRequest::Max,
        };
        let run = |cluster: &ClusterConfig| {
            plan_family_layout(
                &catalog(),
                "GLM-5.3",
                cluster,
                &|c| c.to_system_specs(),
                None,
                FitLevel::Marginal,
                None,
                &[8192],
                crate::models::KvQuant::Fp16,
                request,
            )
            .variants
            .into_iter()
            .map(|v| (v.variant.fit.model.name, v.packing, v.narrower))
            .collect::<Vec<_>>()
        };
        assert_eq!(run(&b200_config(&[8, 7, 4])), run(&reversed));
    }

    #[test]
    fn layout_reports_an_ambiguous_or_unknown_family_like_the_ranking() {
        let run = |family: &str| {
            plan_family_layout(
                &catalog(),
                family,
                &b200_config(&[8, 7]),
                &|c| c.to_system_specs(),
                None,
                FitLevel::Marginal,
                None,
                &[8192],
                crate::models::KvQuant::Fp16,
                LayoutRequest {
                    tp: None,
                    pp: None,
                    replicas: crate::placement::ReplicaRequest::Max,
                },
            )
        };
        let unknown = run("No-Such-Model-9");
        assert!(unknown.variants.is_empty());
        assert_eq!(unknown.analysed, 0);
    }

    fn workload(family: &str, precision: Option<ServedPrecision>, replicas: u32) -> WorkloadSpec {
        WorkloadSpec {
            family: family.to_string(),
            precision,
            tp: None,
            replicas: if replicas == 0 {
                crate::placement::ReplicaRequest::Max
            } else {
                crate::placement::ReplicaRequest::Exactly(replicas)
            },
        }
    }

    fn place(gpus: &[u32], specs: &[WorkloadSpec]) -> Result<PlacePlan, (usize, WorkloadError)> {
        place_workloads(
            &catalog(),
            &b200_config(gpus),
            &|c| c.to_system_specs(),
            None,
            FitLevel::Marginal,
            &[8192],
            crate::models::KvQuant::Fp16,
            specs,
        )
    }

    /// Two models of different size on one cluster: the 8-bit 750B model
    /// needs a whole 8-GPU node, and the smaller Flash model fills the rest.
    #[test]
    fn place_puts_two_different_models_on_one_cluster() {
        let plan = place(
            &[8, 8, 4],
            &[
                workload("GLM-5.3", Some(ServedPrecision::EightBit), 1),
                workload("GLM-5.3-Flash", None, 0),
            ],
        )
        .ok()
        .expect("both resolve");
        assert_eq!(
            plan.workloads[0].variant.fit.model.name,
            "zai-org/GLM-5.3-FP8"
        );
        assert_eq!(plan.workloads[0].tp, 8);
        assert_eq!(
            plan.workloads[1].variant.fit.model.name,
            "zai-org/GLM-5.3-Flash"
        );
        let flash_tp = plan.workloads[1].tp;
        assert!(flash_tp < 8, "the smaller model takes a narrower group");
        assert_eq!(plan.packing.exact, crate::placement::ExactOutcome::Placed);
        let big = &plan.packing.workloads[0];
        assert_eq!(big.replicas.len(), 1);
        assert_eq!(big.replicas[0].gpus.len(), 8);
        // Flash takes every group left on the other 12 GPUs.
        assert_eq!(
            plan.packing.workloads[1].replicas.len() as u32,
            8 / flash_tp + 4 / flash_tp
        );
        // No GPU is shared between the two models.
        let mut seen = std::collections::BTreeSet::new();
        for w in &plan.packing.workloads {
            for r in &w.replicas {
                for g in &r.gpus {
                    assert!(seen.insert((r.hostname.clone(), *g)));
                }
            }
        }
    }

    #[test]
    fn family_search_narrows_as_text_is_typed_and_ranks_the_closest_first() {
        let index =
            |names: &[&str]| FamilyIndex::from_names(names.iter().map(|n| n.to_string()).collect());
        let names = index(&[
            "GLM-5.3",
            "GLM-5.3-Air",
            "gemma-3-27b-it",
            "Qwen3-GLM-mix",
            "Llama-3.3-70B-Instruct",
        ]);
        // Nothing typed, nothing offered.
        assert!(names.search("  ", 8).is_empty());
        // Start-of-name before contained; shorter first.
        assert_eq!(
            names.search("glm", 8),
            ["GLM-5.3", "GLM-5.3-Air", "Qwen3-GLM-mix"]
        );
        // Punctuation and case do not matter, and an exact name leads.
        assert_eq!(names.search("glm53", 8)[0], "GLM-5.3");
        assert_eq!(names.search("GLM-5.3-air", 8)[0], "GLM-5.3-Air");
        // Characters in order ("g327" → gemma-3-27b-it).
        assert_eq!(names.search("g327", 8), ["gemma-3-27b-it"]);
        // Of two in-order matches, the one nearer the start of the name wins.
        let gemmas = index(&["gemma-3-4b-it-eng-32768", "gemma-3-27b-it"]);
        assert_eq!(gemmas.search("gem327", 8)[0], "gemma-3-27b-it");
        // A typo still finds its neighbour.
        assert_eq!(names.search("gemna-3-27b", 8), ["gemma-3-27b-it"]);
        // The limit holds, and unrelated text finds nothing.
        assert_eq!(names.search("glm", 1).len(), 1);
        assert!(names.search("zzzz", 8).is_empty());
    }

    #[test]
    fn workload_spec_text_round_trips_through_parse() {
        for text in [
            "GLM-5.3",
            "GLM-5.3,precision=8bit",
            "GLM-5.3,tp=4,replicas=3",
            "gemma-3-27b-it,precision=4bit,tp=1,replicas=max",
        ] {
            let spec = WorkloadSpec::parse(text).expect("parses");
            assert_eq!(spec.to_text(), text);
            assert_eq!(WorkloadSpec::parse(&spec.to_text()).expect("parses"), spec);
        }
        // A default written out is dropped.
        let spec = WorkloadSpec::parse("GLM-5.3, replicas=1").expect("parses");
        assert_eq!(spec.to_text(), "GLM-5.3");
    }

    #[test]
    fn workload_spec_parses_its_options_and_says_what_is_wrong() {
        use crate::placement::ReplicaRequest;
        let spec = WorkloadSpec::parse(" GLM-5.3 , precision=FP8, tp=4 ,replicas=max").unwrap();
        assert_eq!(spec.family, "GLM-5.3");
        assert_eq!(spec.precision, Some(ServedPrecision::EightBit));
        assert_eq!(spec.tp, Some(4));
        assert_eq!(spec.replicas, ReplicaRequest::Max);
        assert_eq!(
            WorkloadSpec::parse("Qwen3").unwrap().replicas,
            ReplicaRequest::Exactly(1)
        );
        for bad in [
            "",
            "tp=4",
            "GLM-5.3,gpus=4",
            "GLM-5.3,tp=0",
            "GLM-5.3,replicas=0",
            "GLM-5.3,precision=2bit",
        ] {
            assert!(WorkloadSpec::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn place_names_the_workload_it_cannot_resolve() {
        let unknown = place(
            &[8, 8],
            &[
                workload("GLM-5.3-Flash", None, 1),
                workload("No-Such-Model-9", None, 1),
            ],
        );
        assert!(matches!(unknown, Err((1, WorkloadError::NotFound(_)))));
        // Full precision GLM-5.3 does not fit one node.
        let too_big = place(
            &[8, 8],
            &[workload("GLM-5.3", Some(ServedPrecision::Full), 1)],
        );
        assert!(matches!(
            too_big,
            Err((0, WorkloadError::NoNodeLocalVariant))
        ));
        // Two 8-bit replicas and one more do not fit 8 + 7.
        let short = place(
            &[8, 7],
            &[workload("GLM-5.3", Some(ServedPrecision::EightBit), 2)],
        )
        .ok()
        .expect("resolves");
        assert_eq!(
            short.packing.exact,
            crate::placement::ExactOutcome::Impossible
        );
        assert_eq!(short.packing.workloads[0].replicas.len(), 1);
    }

    #[test]
    fn rank_family_for_engine_names_sglang_without_changing_the_split() {
        use crate::fit::ClusterEngine;
        let system = b200_cluster(1);
        let models = catalog();
        let vllm = rank_family(&models, "GLM-5.3", &system, None, FitLevel::Marginal);
        let sglang = rank_family_for_engine(
            &models,
            "GLM-5.3",
            &system,
            None,
            FitLevel::Marginal,
            ClusterEngine::Sglang,
        );
        assert!(
            !vllm.fits.is_empty(),
            "the fixture ranks at least one variant"
        );
        assert_eq!(vllm.fits[0].tp_size, sglang.fits[0].tp_size);
        assert_eq!(sglang.fits[0].cluster_engine, Some(ClusterEngine::Sglang));
        assert!(
            sglang.fits[0]
                .notes
                .iter()
                .any(|note| note.contains("SGLang")),
            "SGLang plan should name the engine: {:?}",
            sglang.fits[0].notes
        );
        assert!(
            vllm.fits
                .iter()
                .all(|fit| !fit.notes.iter().any(|note| note.contains("SGLang"))),
            "the default ranking must not mention SGLang"
        );
        for reason in SkipReason::ALL {
            assert_eq!(reason.label_for(ClusterEngine::Vllm), reason.label());
        }
        assert_eq!(
            SkipReason::NotVllmFormat.label_for(ClusterEngine::Sglang),
            "not an SGLang format (EXL, GGUF, MLX or ONNX)"
        );
    }

    fn b200_cluster(nodes: usize) -> SystemSpecs {
        ClusterConfig::from_nodes(
            "10.0.0.1",
            (1..=nodes)
                .map(|i| ClusterNode {
                    hostname: format!("b200-{i}"),
                    ip: format!("10.0.0.{i}"),
                    gpu_name: "NVIDIA B200".to_string(),
                    gpu_vram_gb: 179.0,
                    total_ram_gb: 2015.0,
                    cpu_cores: 224,
                    gpu_count: 8,
                    allocatable_gpu_count: Some(8),
                    unified_memory: false,
                    is_head: false,
                    backend: Some(GpuBackend::Cuda),
                })
                .collect(),
        )
        .to_system_specs()
    }

    #[test]
    fn family_names_match_on_token_boundaries() {
        assert!(name_in_family("zai-org/GLM-5.3", "glm-5.3"));
        assert!(name_in_family("zai-org/GLM-5.3-FP8", "GLM-5.3"));
        assert!(name_in_family("x/keys-GLM-5.3-speculator", "GLM-5.3"));
        assert!(!name_in_family("zai-org/GLM-5.30", "GLM-5.3"));
        assert!(!name_in_family("zai-org/XGLM-5.3", "GLM-5.3"));
        assert!(!name_in_family("zai-org/GLM-5.2", "GLM-5.3"));
        // The org is not part of the family name.
        assert!(!name_in_family("GLM-5.3/other-model", "GLM-5.3"));
        assert!(!name_in_family("zai-org/GLM-5.3", "  "));
    }

    /// `model` with the safetensors dtype counts a scrape would record.
    fn stored(mut model: LlmModel, dtypes: &[(&str, u64)]) -> LlmModel {
        model.weight_dtypes = Some(
            dtypes
                .iter()
                .map(|(tag, count)| (tag.to_string(), *count))
                .collect(),
        );
        model
    }

    #[test]
    fn an_unlabelled_repo_takes_its_precision_from_its_stored_weights() {
        // zai-org/GLM-5.3 as HuggingFace reports it: an FP8 checkpoint whose
        // name states no precision.
        let glm = stored(
            model("zai-org/GLM-5.3", 753.3, "Q4_K_M", 78, "2026-11-01"),
            &[
                ("BF16", 2_150_000_000),
                ("F8_E4M3", 751_150_000_000),
                ("F32", 2_400_000),
            ],
        );
        let (precision, relabel, basis) = member_precision(&glm, true);
        assert_eq!(precision, ServedPrecision::EightBit);
        assert_eq!(relabel, Some("FP8"));
        assert_eq!(
            basis,
            "safetensors metadata: 99.7% of the stored weights are FP8"
        );

        // The same repo without the metadata is still the old assumption.
        let unscraped = model("zai-org/GLM-5.3", 753.3, "Q4_K_M", 78, "2026-11-01");
        let (precision, relabel, basis) = member_precision(&unscraped, true);
        assert_eq!(precision, ServedPrecision::Full);
        assert_eq!(relabel, Some("BF16"));
        assert!(basis.starts_with("assumed:"), "{basis}");

        // A 16-bit release is confirmed as one, and no longer "assumed".
        let bf16 = stored(
            model("org/Base", 100.0, "Q4_K_M", 40, "2026-01-01"),
            &[("BF16", 100_000_000_000)],
        );
        let (precision, relabel, basis) = member_precision(&bf16, true);
        assert_eq!((precision, relabel), (ServedPrecision::Full, Some("BF16")));
        assert!(basis.starts_with("safetensors metadata: 100.0%"), "{basis}");

        // A repo that is not the base one is no longer "unstated" either.
        let (precision, _, _) = member_precision(
            &stored(
                model("other/Base-Tuned", 100.0, "Q4_K_M", 40, "2026-01-01"),
                &[("F8_E4M3", 100_000_000_000)],
            ),
            false,
        );
        assert_eq!(precision, ServedPrecision::EightBit);
    }

    #[test]
    fn the_repo_name_and_a_catalog_label_still_win_over_stored_weights() {
        // A packed 4-bit repo keeps float scales beside its integer weights;
        // its name says what it is.
        let packed = stored(
            model("org/Base-NVFP4", 100.0, "Q4_K_M", 40, "2026-01-01"),
            &[("F8_E4M3", 95_000_000_000), ("U8", 5_000_000_000)],
        );
        let (precision, _, basis) = member_precision(&packed, false);
        assert_eq!(precision, ServedPrecision::FourBit);
        assert_eq!(basis, "\"nvfp4\" in the repo name");

        // A full-precision label the catalog carries is curated.
        let curated = stored(
            model("org/Base", 100.0, "BF16", 40, "2026-01-01"),
            &[("F8_E4M3", 100_000_000_000)],
        );
        let (precision, _, basis) = member_precision(&curated, true);
        assert_eq!(precision, ServedPrecision::Full);
        assert_eq!(basis, "catalog quantization BF16");

        // No single width holds 90% of the elements: the metadata does not
        // decide, and the old reading stands.
        let mixed = stored(
            model("org/Base", 100.0, "Q4_K_M", 40, "2026-01-01"),
            &[("F8_E4M3", 60_000_000_000), ("BF16", 40_000_000_000)],
        );
        assert!(mixed.stored_precision().is_none());
        let (precision, _, basis) = member_precision(&mixed, true);
        assert_eq!(precision, ServedPrecision::Full);
        assert!(basis.starts_with("assumed:"), "{basis}");

        // An 8-bit label the catalog already has is kept, not relabelled.
        let mxfp8 = stored(
            model("org/Base", 100.0, "MXFP8", 40, "2026-01-01"),
            &[("F8_E4M3", 96_000_000_000), ("U8", 3_000_000_000)],
        );
        let (precision, relabel, _) = member_precision(&mxfp8, true);
        assert_eq!((precision, relabel), (ServedPrecision::EightBit, None));
    }

    #[test]
    fn a_base_repo_stored_as_fp8_is_ranked_and_sized_as_fp8() {
        // The base repo is FP8 and a sibling is the 16-bit release. Before
        // the metadata was read, the base repo was sized as 16-bit and so
        // left out of an 8-bit ranking altogether.
        let catalog = vec![
            stored(
                model("zai-org/GLM-5.3", 753.3, "Q4_K_M", 78, "2026-11-01"),
                &[("F8_E4M3", 751_150_000_000), ("BF16", 2_150_000_000)],
            ),
            model("zai-org/GLM-5.3-BF16", 753.3, "Q4_K_M", 78, "2026-11-01"),
        ];
        let selection = select_family(&catalog, "GLM-5.3");
        let precision_of = |name: &str| {
            selection
                .members
                .iter()
                .find(|member| member.model.name == name)
                .unwrap_or_else(|| panic!("{name} in {:?}", selection.skipped))
        };
        let base = precision_of("zai-org/GLM-5.3");
        assert_eq!(base.precision, ServedPrecision::EightBit);
        assert_eq!(base.model.quantization, "FP8");
        assert_eq!(
            precision_of("zai-org/GLM-5.3-BF16").precision,
            ServedPrecision::Full
        );
    }

    #[test]
    fn precision_is_read_from_the_repo_name() {
        let p = |name: &str, quant: &str, base: bool| {
            let (precision, relabel, _) = served_precision(name, quant, base);
            (precision, relabel)
        };
        assert_eq!(
            p("zai-org/GLM-5.3-BF16", "Q4_K_M", false),
            (ServedPrecision::Full, Some("BF16"))
        );
        assert_eq!(
            p("x/GLM-5.3-FP8", "Q4_K_M", false),
            (ServedPrecision::EightBit, Some("FP8"))
        );
        // An 8-bit label the catalog already has is kept.
        assert_eq!(
            p("x/Ergo-MXFP8", "MXFP8", false),
            (ServedPrecision::EightBit, None)
        );
        // Mostly-4-bit mixes are 4-bit, whatever else the name mentions.
        for name in [
            "x/GLM-5.3-INT4-FP8Mix",
            "x/GLM-5.3-MXFP4xFP8",
            "x/GLM-5.3-W4AFP8",
            "x/GLM-5.3-NVFP4",
            "x/GLM-5.3-W4A16",
            "x/GLM-5.3-AWQ-INT4",
        ] {
            assert_eq!(
                p(name, "Q4_K_M", false),
                (ServedPrecision::FourBit, None),
                "{name}"
            );
        }
        // Only the base repo is assumed to be the 16-bit release.
        assert_eq!(
            p("zai-org/GLM-5.3", "Q4_K_M", true),
            (ServedPrecision::Full, Some("BF16"))
        );
        assert_eq!(
            p("x/GLM-5.3-PTPC", "Q4_K_M", false),
            (ServedPrecision::Unstated, None)
        );
        assert!(ServedPrecision::Full > ServedPrecision::EightBit);
        assert!(ServedPrecision::EightBit > ServedPrecision::FourBit);
        assert!(ServedPrecision::FourBit > ServedPrecision::Unstated);
    }

    #[test]
    fn selection_keeps_servable_variants_of_the_base_architecture() {
        let selection = select_family(&catalog(), "GLM-5.3");
        assert_eq!(selection.reference.as_deref(), Some("zai-org/GLM-5.3"));
        let names: Vec<&str> = selection
            .members
            .iter()
            .map(|m| m.model.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "zai-org/GLM-5.3",
                "mirror/GLM-5.3",
                "zai-org/GLM-5.3-FP8",
                "other/GLM-5.3-FP8",
                "nvidia/GLM-5.3-NVFP4",
                "lab/GLM-5.3-INT4-FP8Mix",
                "lab/GLM-5.3-PTPC",
                "lab/GLM-5.3-ABLITERATED-FP8",
            ]
        );
        assert!(selection.members[7].modified);
        assert!(!selection.members[2].modified);
        assert_eq!(selection.members[0].model.quantization, "BF16");
        assert_eq!(selection.members[2].model.quantization, "FP8");
        assert_eq!(selection.members[4].model.quantization, "NVFP4");
        assert_eq!(
            selection.skipped,
            [
                (
                    "zai-org/GLM-5.3-Flash".to_string(),
                    SkipReason::DifferentArchitecture
                ),
                (
                    "lab/GLM-5.3-Flash-Uncensored-FP8".to_string(),
                    SkipReason::DifferentArchitecture
                ),
                (
                    "lab/GLM-5.3-speculator".to_string(),
                    SkipReason::DifferentArchitecture
                ),
                (
                    "lab/GLM-5.3-EXL3-3.0bpw".to_string(),
                    SkipReason::NotVllmFormat
                ),
                (
                    "mlx-community/GLM-5.3-4bit".to_string(),
                    SkipReason::NotVllmFormat
                ),
            ]
        );
        assert!(
            select_family(&catalog(), "No-Such-Model")
                .members
                .is_empty()
        );
    }

    #[test]
    fn full_precision_wins_when_the_cluster_holds_it() {
        // 64 × 179 GB = 11.4 TB: the 1.5 TB BF16 weights fit.
        let ranking = rank_family(
            &catalog(),
            "GLM-5.3",
            &b200_cluster(8),
            None,
            FitLevel::Marginal,
        );
        assert_eq!(ranking.analysed, 8);
        let best = &ranking.fits[0];
        assert_eq!(best.model.name, "zai-org/GLM-5.3");
        assert_eq!(best.best_quant, "BF16");
        assert!(
            best.memory_required_gb > 1400.0,
            "BF16 is 2 bytes/param, got {} GB",
            best.memory_required_gb
        );
        assert!(best.tp_size.is_some());
        assert!(
            best.notes
                .iter()
                .any(|n| n.starts_with("Family GLM-5.3: served at 16-bit precision"))
        );
        // Within FP8: the base org's repo, then another org's plain
        // re-encoding, then modified weights. All of them before 4-bit.
        let order: Vec<&str> = ranking.fits.iter().map(|f| f.model.name.as_str()).collect();
        assert_eq!(
            order,
            [
                "zai-org/GLM-5.3",
                "mirror/GLM-5.3",
                "zai-org/GLM-5.3-FP8",
                "other/GLM-5.3-FP8",
                "lab/GLM-5.3-ABLITERATED-FP8",
                "lab/GLM-5.3-INT4-FP8Mix",
                "nvidia/GLM-5.3-NVFP4",
                "lab/GLM-5.3-PTPC",
            ]
        );
    }

    #[test]
    fn a_smaller_cluster_falls_back_to_the_highest_precision_that_fits() {
        // One node, 8 × 179 GB = 1432 GB: BF16 (1.5 TB) is out, FP8 is in.
        let ranking = rank_family(
            &catalog(),
            "GLM-5.3",
            &b200_cluster(1),
            None,
            FitLevel::Marginal,
        );
        let best = &ranking.fits[0];
        assert_eq!(best.model.name, "zai-org/GLM-5.3-FP8");
        assert_eq!(best.best_quant, "FP8");
        assert!(
            ranking
                .fits
                .iter()
                .all(|f| f.best_quant != "BF16" && f.fit_level != FitLevel::TooTight)
        );
    }

    #[test]
    fn packing_names_take_their_width_from_the_name() {
        let p = |name: &str, quant: &str| {
            let (precision, relabel, _) = served_precision(name, quant, false);
            (precision, relabel)
        };
        // AWQ, GPTQ and AutoRound are packing methods; the width is separate.
        for name in [
            "x/Qwen2.5-72B-Instruct-GPTQ-Int8",
            "x/Qwen2.5-72B-Instruct-AWQ-8bit",
            "x/Qwen2.5-72B-Instruct-AutoRound-W8A8",
        ] {
            assert_eq!(
                p(name, "Q4_K_M"),
                (ServedPrecision::EightBit, Some("FP8")),
                "{name}"
            );
        }
        // The catalog's own 8-bit label is kept.
        assert_eq!(
            p("x/Qwen2.5-72B-Instruct-GPTQ-Int8", "GPTQ-Int8"),
            (ServedPrecision::EightBit, None)
        );
        // No width in the name: the usual 4-bit build.
        for name in ["x/M-AWQ", "x/M-GPTQ", "x/M-AutoRound", "x/M-GPTQ-Int4"] {
            assert_eq!(
                p(name, "Q4_K_M"),
                (ServedPrecision::FourBit, None),
                "{name}"
            );
        }
    }

    #[test]
    fn a_stated_width_wins_over_a_source_precision_in_the_name() {
        let p = |name: &str, quant: &str| {
            let (precision, relabel, _) = served_precision(name, quant, false);
            (precision, relabel)
        };
        // cyankiwi/Qwen3.5-4B-AWQ-BF16-INT4 is 4-bit and keeps its label.
        assert_eq!(
            p("cyankiwi/Qwen3.5-4B-AWQ-BF16-INT4", "AWQ-4bit"),
            (ServedPrecision::FourBit, None)
        );
        assert_eq!(
            p("x/M-GPTQ-BF16-Int8", "GPTQ-Int8"),
            (ServedPrecision::EightBit, None)
        );
        // With no width, the source precision is the precision.
        assert_eq!(
            p("x/M-BF16", "Q4_K_M"),
            (ServedPrecision::Full, Some("BF16"))
        );
    }

    #[test]
    fn an_ambiguous_name_made_only_of_precision_repos_still_offers_names() {
        let models = vec![
            model("lab/Small-GPTQ-Int8", 8.0, "GPTQ-Int8", 32, "2026-01-01"),
            model("lab/Large-GPTQ-Int8", 70.0, "GPTQ-Int8", 80, "2026-01-01"),
        ];
        let selection = select_family(&models, "GPTQ-Int8");
        assert!(selection.members.is_empty());
        assert_eq!(selection.ambiguous, ["Large-GPTQ-Int8", "Small-GPTQ-Int8"]);
    }

    #[test]
    fn a_local_machine_keeps_each_variant_at_its_served_precision() {
        // `recommend --family` also runs on one CUDA machine, outside
        // cluster mode. The quant reported must be the one that was sized.
        let mut local = b200_cluster(1);
        local.cluster_mode = false;
        local.cluster_node_gpu_counts.clear();
        let ranking = rank_family(&catalog(), "GLM-5.3", &local, None, FitLevel::Marginal);
        assert!(!ranking.fits.is_empty());
        for fit in &ranking.fits {
            assert_eq!(fit.best_quant, fit.model.quantization, "{}", fit.model.name);
        }
        let fp8 = ranking
            .fits
            .iter()
            .find(|f| f.model.name == "zai-org/GLM-5.3-FP8")
            .expect("the FP8 repo fits one node's pool");
        assert_eq!(fp8.best_quant, "FP8");
    }

    #[test]
    fn fp32_repos_are_sized_at_four_bytes_per_parameter() {
        let (precision, relabel, _) = served_precision("x/GLM-5.3-FP32", "Q4_K_M", false);
        assert_eq!((precision, relabel), (ServedPrecision::Full, Some("F32")));
        assert_eq!(quant_bpp("F32"), 2.0 * quant_bpp("BF16"));
    }

    #[test]
    fn a_modified_repo_does_not_turn_a_family_token_into_a_sibling() {
        let models = vec![
            model("meta/Llama-3.1-8B", 8.0, "Q4_K_M", 32, "2026-01-01"),
            model(
                "meta/Llama-3.1-8B-Instruct",
                8.0,
                "Q4_K_M",
                32,
                "2026-01-02",
            ),
            unknown_dims("lab/Llama-3.1-8B-Instruct-FP8", 8.0),
            // Pruned: fewer layers than the base, so it differs.
            model(
                "lab/Llama-3.1-8B-Instruct-pruned",
                6.0,
                "Q4_K_M",
                24,
                "2026-02-01",
            ),
            // An adapter: a small fraction of the base repo's size.
            model(
                "lab/Llama-3.1-8B-Instruct-lora",
                0.1,
                "Q4_K_M",
                32,
                "2026-02-01",
            ),
        ];
        let selection = select_family(&models, "Llama-3.1-8B");
        let members: Vec<&str> = selection
            .members
            .iter()
            .map(|m| m.model.name.as_str())
            .collect();
        assert_eq!(
            members,
            [
                "meta/Llama-3.1-8B",
                "meta/Llama-3.1-8B-Instruct",
                "lab/Llama-3.1-8B-Instruct-FP8",
            ]
        );
        let skipped: Vec<&str> = selection.skipped.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            skipped,
            [
                "lab/Llama-3.1-8B-Instruct-pruned",
                "lab/Llama-3.1-8B-Instruct-lora",
            ]
        );
    }

    #[test]
    fn a_family_name_does_not_stop_inside_a_version_number() {
        assert!(!name_in_family("MiniMaxAI/MiniMax-M2.7", "MiniMax-M2"));
        assert!(!name_in_family("MiniMaxAI/MiniMax-M2.5-FP8", "MiniMax-M2"));
        assert!(name_in_family("MiniMaxAI/MiniMax-M2", "MiniMax-M2"));
        assert!(name_in_family("MiniMaxAI/MiniMax-M2-FP8", "MiniMax-M2"));
        // A dot that does not start a digit is an ordinary separator.
        assert!(name_in_family("x/GLM-5.3.FP8", "GLM-5.3"));
    }

    #[test]
    fn a_prefix_shared_by_different_models_is_ambiguous_not_ranked() {
        let models = vec![
            model("meta/Llama-3.1-8B", 8.0, "Q4_K_M", 32, "2026-01-01"),
            model("meta/Llama-3.1-8B-FP8", 8.0, "Q4_K_M", 32, "2026-01-01"),
            model("meta/Llama-3.1-70B", 70.0, "Q4_K_M", 80, "2026-01-01"),
            model(
                "lab/Llama-3.1-70B-abliterated",
                70.0,
                "Q4_K_M",
                80,
                "2026-01-01",
            ),
        ];
        let selection = select_family(&models, "Llama-3.1");
        assert!(selection.members.is_empty());
        assert_eq!(selection.ambiguous, ["Llama-3.1-8B", "Llama-3.1-70B"]);

        let planned = plan_family(
            &models,
            "Llama-3.1",
            &b200_cluster(1),
            None,
            FitLevel::Marginal,
            None,
            &[8192],
            crate::models::KvQuant::Fp16,
        );
        assert!(planned.variants.is_empty());
        assert_eq!(planned.ambiguous, ["Llama-3.1-8B", "Llama-3.1-70B"]);
        assert!(planned.suggestions.is_empty());

        // With no base repo but one network, the repos are still one family.
        let one = select_family(&models[..2], "Llama-3.1");
        assert!(one.ambiguous.is_empty());
        assert_eq!(one.members.len(), 2);
    }

    #[test]
    fn packed_four_bit_repos_stay_in_the_family_despite_their_element_count() {
        // int32-packed 4-bit weights report a sixth of the base repo's
        // elements (cyankiwi/MiniMax-M2.7-AWQ-4bit: 36.8B against 228.7B).
        let mut models = vec![
            model("MiniMaxAI/MiniMax-M2.7", 228.7, "Q4_K_M", 62, "2026-01-01"),
            unknown_dims("cyankiwi/MiniMax-M2.7-AWQ-4bit", 36.8),
            // The same count with no packing to explain it is another model.
            unknown_dims("lab/MiniMax-M2.7-mini", 36.8),
            // Too small even for packed 4-bit weights.
            unknown_dims("lab/MiniMax-M2.7-AWQ-draft", 5.0),
        ];
        models[1].quantization = "AWQ-4bit".to_string();
        let selection = select_family(&models, "MiniMax-M2.7");
        let members: Vec<&str> = selection
            .members
            .iter()
            .map(|m| m.model.name.as_str())
            .collect();
        assert_eq!(
            members,
            ["MiniMaxAI/MiniMax-M2.7", "cyankiwi/MiniMax-M2.7-AWQ-4bit"]
        );
        assert_eq!(selection.skipped.len(), 2);
        // The packed repo is sized as the model it holds, not as 36.8B.
        let packed = &selection.members[1];
        assert!((packed.model.params_b() - 228.7).abs() < 1e-6);
        assert!(packed.basis.contains("base repo's parameter count"));
    }

    #[test]
    fn many_matches_offer_a_short_list_of_plain_names() {
        let mut models = vec![
            model("meta/Llama-3.1-8B", 8.0, "Q4_K_M", 32, "2026-01-01"),
            model("meta/Llama-3.1-70B", 70.0, "Q4_K_M", 80, "2026-01-01"),
            model("lab/Hermes-3-Llama-3.1-8B", 8.0, "Q4_K_M", 32, "2026-01-01"),
        ];
        for i in 0..20 {
            models.push(model(
                &format!("lab/Llama-3.1-8B-tune-{i:02}"),
                8.0,
                "Q4_K_M",
                32,
                "2026-01-01",
            ));
        }
        let names = select_family(&models, "Llama-3.1").ambiguous;
        assert_eq!(names.len(), 8);
        assert_eq!(names[..2], ["Llama-3.1-8B", "Llama-3.1-70B"]);
        assert!(names.iter().all(|n| n.starts_with("Llama-3.1")));
    }

    #[test]
    fn a_family_named_after_a_modification_is_not_flagged_as_modified() {
        let models = vec![
            model(
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
                32.0,
                "Q4_K_M",
                64,
                "2026-01-01",
            ),
            model(
                "lab/DeepSeek-R1-Distill-Qwen-32B-FP8",
                32.0,
                "Q4_K_M",
                64,
                "2026-01-02",
            ),
            model(
                "lab/DeepSeek-R1-Distill-Qwen-32B-abliterated",
                32.0,
                "Q4_K_M",
                64,
                "2026-01-03",
            ),
        ];
        let selection = select_family(&models, "DeepSeek-R1-Distill-Qwen-32B");
        let modified: Vec<bool> = selection.members.iter().map(|m| m.modified).collect();
        assert_eq!(modified, [false, false, true]);
    }

    #[test]
    fn a_quantization_the_backend_cannot_run_is_left_out() {
        let mut rocm = b200_cluster(8);
        rocm.backend = GpuBackend::Rocm;
        for gpu in &mut rocm.gpus {
            gpu.backend = GpuBackend::Rocm;
        }
        let on_rocm = rank_family(&catalog(), "GLM-5.3", &rocm, None, FitLevel::Marginal);
        assert!(
            on_rocm.skipped.contains(&(
                "nvidia/GLM-5.3-NVFP4".to_string(),
                SkipReason::UnsupportedOnBackend
            )),
            "{:?}",
            on_rocm.skipped
        );
        assert!(
            on_rocm
                .fits
                .iter()
                .all(|f| f.model.name != "nvidia/GLM-5.3-NVFP4")
        );

        // CUDA runs it, so it stays a candidate there.
        let on_cuda = rank_family(
            &catalog(),
            "GLM-5.3",
            &b200_cluster(8),
            None,
            FitLevel::Marginal,
        );
        assert!(
            on_cuda
                .fits
                .iter()
                .any(|f| f.model.name == "nvidia/GLM-5.3-NVFP4")
        );
        assert!(
            on_cuda
                .skipped
                .iter()
                .all(|(_, reason)| *reason != SkipReason::UnsupportedOnBackend)
        );
    }

    #[test]
    fn a_family_with_only_unservable_repos_matched_and_gets_no_suggestions() {
        let models = vec![
            model("lab/Foo-7-GGUF", 8.0, "Q4_K_M", 32, "2026-01-01"),
            model("lab/Foo-8", 8.0, "Q4_K_M", 32, "2026-01-01"),
        ];
        let planned = plan_family(
            &models,
            "Foo-7",
            &b200_cluster(1),
            None,
            FitLevel::Marginal,
            None,
            &[8192],
            crate::models::KvQuant::Fp16,
        );
        assert_eq!(planned.analysed, 0);
        assert!(planned.variants.is_empty());
        assert_eq!(planned.skipped.len(), 1);
        assert!(planned.suggestions.is_empty(), "{:?}", planned.suggestions);
    }

    #[test]
    fn a_pipeline_parallel_variant_has_room_for_sessions() {
        // Three nodes with one 179 GB GPU each. 360 GB of FP8 weights fit no
        // two-GPU split, so the fit is a three-stage pipeline.
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            (1..=3)
                .map(|i| ClusterNode {
                    hostname: format!("b200-{i}"),
                    ip: format!("10.0.0.{i}"),
                    gpu_name: "NVIDIA B200".to_string(),
                    gpu_vram_gb: 179.0,
                    total_ram_gb: 2015.0,
                    cpu_cores: 224,
                    gpu_count: 1,
                    allocatable_gpu_count: Some(1),
                    unified_memory: false,
                    is_head: false,
                    backend: Some(GpuBackend::Cuda),
                })
                .collect(),
        )
        .to_system_specs();
        let models = vec![model("lab/Big-1-FP8", 360.0, "Q4_K_M", 80, "2026-01-01")];
        let planned = plan_family(
            &models,
            "Big-1",
            &cluster,
            None,
            FitLevel::Marginal,
            None,
            &[8192],
            crate::models::KvQuant::Fp16,
        );
        let variant = planned.variants.first().expect("the pipeline layout fits");
        assert_eq!(
            (variant.fit.tp_size, variant.fit.pp_size),
            (Some(1), Some(3))
        );
        // The estimate covers all three stages, not one stage's pool.
        assert_eq!(
            variant.concurrency.pool_gb,
            3.0 * variant.fit.memory_available_gb
        );
        assert!(variant.concurrency.kv_budget_gb > 0.0);
        assert!(
            variant.concurrency.ladder[0].max_sessions > 0,
            "{:?}",
            variant.concurrency
        );
        // One stage's pool cannot hold the whole model, which is what the
        // single-pool estimate charged against it.
        assert!(variant.concurrency.weights_resident_gb > variant.fit.memory_available_gb);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // plan_family / suggest_family_names
    // ─────────────────────────────────────────────────────────────────────────

    use crate::models::KvQuant;

    fn plan(system: &SystemSpecs, precision_pin: Option<ServedPrecision>) -> ClusterPlan {
        plan_family(
            &catalog(),
            "GLM-5.3",
            system,
            None,
            FitLevel::Marginal,
            precision_pin,
            &[8192],
            KvQuant::Fp16,
        )
    }

    #[test]
    fn plan_family_pairs_precision_with_each_fit() {
        let cluster = b200_cluster(8);
        let planned = plan(&cluster, None);
        let by_name: std::collections::HashMap<&str, ServedPrecision> = planned
            .variants
            .iter()
            .map(|v| (v.fit.model.name.as_str(), v.precision))
            .collect();
        assert_eq!(by_name["zai-org/GLM-5.3"], ServedPrecision::Full);
        assert_eq!(by_name["zai-org/GLM-5.3-FP8"], ServedPrecision::EightBit);
        assert_eq!(by_name["nvidia/GLM-5.3-NVFP4"], ServedPrecision::FourBit);
    }

    #[test]
    fn plan_family_precision_pin_filters_without_reranking() {
        let cluster = b200_cluster(8); // BF16 normally wins here.
        let planned = plan(&cluster, Some(ServedPrecision::EightBit));
        assert!(!planned.variants.is_empty());
        assert!(
            planned
                .variants
                .iter()
                .all(|v| v.precision == ServedPrecision::EightBit)
        );
        // Order is preserved from the unfiltered ranking (base org's repo,
        // then another org's plain re-encoding, then modified weights).
        let order: Vec<&str> = planned
            .variants
            .iter()
            .map(|v| v.fit.model.name.as_str())
            .collect();
        assert_eq!(
            order,
            [
                "zai-org/GLM-5.3-FP8",
                "other/GLM-5.3-FP8",
                "lab/GLM-5.3-ABLITERATED-FP8",
            ]
        );
    }

    #[test]
    fn plan_family_attaches_concurrency_scoped_to_the_chosen_shard_pool() {
        // 6 nodes = 48 GPUs: the fixture model's 64 attention heads don't
        // divide evenly into 48, so the largest valid TP is 32, not 48 — a
        // genuine partial-cluster shard to confirm concurrency is scoped to.
        let cluster = b200_cluster(6);
        let planned = plan(&cluster, None);
        assert!(!planned.variants.is_empty());
        // Every variant's concurrency pool is exactly its own fit's memory
        // pool, whatever TP/PP layout that fit picked.
        for v in &planned.variants {
            assert_eq!(v.concurrency.pool_gb, v.fit.memory_available_gb);
        }
        let best = &planned.variants[0];
        assert_eq!(best.fit.tp_size, Some(32));
        assert!(
            best.fit.memory_available_gb < cluster.total_gpu_vram_gb.unwrap(),
            "a TP=32 shard's pool must not be the whole 48-GPU cluster's pool"
        );
    }

    #[test]
    fn a_wide_tp_group_pays_for_its_kv_copies_in_the_session_count() {
        // The fixture model has 8 KV heads. Its best fit on 6 nodes is TP=32,
        // which keeps 4 copies of every session's KV cache.
        let planned = plan(&b200_cluster(6), None);
        let best = &planned.variants[0];
        assert_eq!(best.fit.tp_size, Some(32));
        let copies = crate::fit::kv_replication_copies(&best.fit.model, 32);
        assert_eq!(copies, 4.0);
        let slot = &best.concurrency.ladder[0];
        let one_copy_gb = best
            .fit
            .model
            .kv_cache_gb(slot.effective_context, KvQuant::Fp16);
        assert!((slot.per_session_kv_gb - 4.0 * one_copy_gb).abs() < 1e-9);
        let plain = crate::concurrency::estimate_concurrency(
            &best.fit.model,
            best.fit.memory_available_gb,
            &best.fit.best_quant,
            KvQuant::Fp16,
            &[8192],
            best.fit.run_mode,
            None,
        );
        assert!(slot.max_sessions < plain.ladder[0].max_sessions);
        assert!(slot.max_sessions > 0);
    }

    #[test]
    fn plan_family_reports_suggestions_only_when_nothing_matches_at_all() {
        let cluster = b200_cluster(8);
        let no_match = plan_family(
            &catalog(),
            "GLM-5.3X-nonexistent",
            &cluster,
            None,
            FitLevel::Marginal,
            None,
            &[8192],
            KvQuant::Fp16,
        );
        assert_eq!(no_match.analysed, 0);
        assert!(no_match.variants.is_empty());
        assert!(
            no_match.suggestions.iter().any(|s| s.contains("GLM-5.3")),
            "{:?}",
            no_match.suggestions
        );

        // A family that matches but is entirely filtered by min_fit is a
        // different case: no suggestions, since something *did* match.
        let filtered_out = plan_family(
            &catalog(),
            "GLM-5.3",
            // One GPU with almost no VRAM: every variant is TooTight.
            &b200_cluster(0),
            None,
            FitLevel::Perfect,
            None,
            &[8192],
            KvQuant::Fp16,
        );
        assert!(filtered_out.analysed > 0);
        assert!(filtered_out.suggestions.is_empty());
    }

    #[test]
    fn suggest_family_names_ranks_closer_names_first() {
        let suggestions = suggest_family_names(&catalog(), "GLM-53", 5);
        assert!(!suggestions.is_empty());
        assert_eq!(suggestions[0], "GLM-5.3");
    }

    #[test]
    fn suggest_family_names_returns_empty_for_unrelated_query() {
        assert!(suggest_family_names(&catalog(), "totally-unrelated-xyz", 5).is_empty());
    }
}
