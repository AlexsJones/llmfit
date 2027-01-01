use llmfit_core::bench::{self, BenchTarget};
use llmfit_core::fit::{CalcConfig, FitLevel, ModelFit, SortColumn, Tradeoff, tradeoff_front};
use llmfit_core::hardware::SystemSpecs;
use llmfit_core::models::{Capability, LlmModel, ModelDatabase, UseCase, matches_provider_filter};
use llmfit_core::plan::{PlanEstimate, PlanRequest, estimate_model_plan_with_config};
use llmfit_core::providers::{
    self, DockerModelRunnerProvider, LlamaCppProvider, LmStudioProvider, MlxProvider,
    ModelProvider, OllamaProvider, PullEvent, PullHandle, RamaLamaProvider, VllmProvider,
    command_exists,
};
use llmfit_core::quality;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::{cmp, thread};

use ratatui::widgets::TableState;
use unicode_segmentation::UnicodeSegmentation;

use crate::download_history::{DownloadHistory, DownloadRecord, DownloadResult};
use crate::filter_config::FilterConfig;
use crate::stars::StarSet;
use crate::theme::Theme;

fn floor_char_boundary(value: &str, index: usize) -> usize {
    let mut index = index.min(value.len());
    while index > 0 && !value.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn previous_grapheme_boundary(value: &str, index: usize) -> usize {
    let index = floor_char_boundary(value, index);
    value[..index]
        .grapheme_indices(true)
        .next_back()
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn next_grapheme_boundary(value: &str, index: usize) -> usize {
    let index = floor_char_boundary(value, index);
    value[index..]
        .grapheme_indices(true)
        .nth(1)
        .map(|(idx, _)| index + idx)
        .unwrap_or_else(|| value.len())
}

fn insert_ascii_graphic_input(value: &mut String, cursor: &mut usize, c: char) {
    if !c.is_ascii_graphic() {
        return;
    }

    *cursor = floor_char_boundary(value, *cursor);
    value.insert(*cursor, c);
    *cursor += c.len_utf8();
}

fn backspace_grapheme_input(value: &mut String, cursor: &mut usize) {
    if *cursor > 0 {
        let prev = previous_grapheme_boundary(value, *cursor);
        value.drain(prev..*cursor);
        *cursor = prev;
    }
}

fn delete_grapheme_input(value: &mut String, cursor: usize) {
    if cursor < value.len() {
        let cursor = floor_char_boundary(value, cursor);
        let next = next_grapheme_boundary(value, cursor);
        value.drain(cursor..next);
    }
}

/// Messages sent from background provider-detection threads back to the main TUI.
pub enum ProviderDetectionMsg {
    Ollama {
        available: bool,
        binary_available: bool,
        installed: HashSet<String>,
        installed_tag_matches: HashMap<String, HashSet<String>>,
        installed_count: usize,
        provider: OllamaProvider,
    },
    Mlx {
        available: bool,
        installed: HashSet<String>,
    },
    DockerMr {
        available: bool,
        app_installed: bool,
        installed: HashSet<String>,
        installed_count: usize,
    },
    LmStudio {
        available: bool,
        app_installed: bool,
        installed: HashSet<String>,
        installed_count: usize,
    },
    Vllm {
        available: bool,
        installed: HashSet<String>,
        installed_count: usize,
    },
    RamaLama {
        available: bool,
        installed: HashSet<String>,
        installed_count: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Normal,
    Visual,
    Select,
    Search,
    Plan,
    ProviderPopup,
    UseCasePopup,
    CapabilityPopup,
    DownloadProviderPopup,
    QuantPopup,
    RunModePopup,
    ParamsBucketPopup,
    LicensePopup,
    RuntimePopup,
    HelpPopup,
    Simulation,
    AdvancedConfig,
    DownloadManager,
    FilterPopup,
    Benchmarks,
    BenchOffer,
    ClusterPlan,
}

/// Fields in the Filter Popup modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterPopupField {
    ParamsMin,
    ParamsMax,
    MemPctMin,
    MemPctMax,
    SortDirection,
    FitFilter,
    Availability,
    Uncensored,
}

impl FilterPopupField {
    pub fn next(self) -> Self {
        match self {
            Self::ParamsMin => Self::ParamsMax,
            Self::ParamsMax => Self::MemPctMin,
            Self::MemPctMin => Self::MemPctMax,
            Self::MemPctMax => Self::SortDirection,
            Self::SortDirection => Self::FitFilter,
            Self::FitFilter => Self::Availability,
            Self::Availability => Self::Uncensored,
            Self::Uncensored => Self::ParamsMin,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::ParamsMin => Self::Uncensored,
            Self::ParamsMax => Self::ParamsMin,
            Self::MemPctMin => Self::ParamsMax,
            Self::MemPctMax => Self::MemPctMin,
            Self::SortDirection => Self::MemPctMax,
            Self::FitFilter => Self::SortDirection,
            Self::Availability => Self::FitFilter,
            Self::Uncensored => Self::Availability,
        }
    }
}

/// Snapshot of filter state captured on popup open, restored on Esc.
#[derive(Debug, Clone)]
struct FilterSnapshot {
    params_min: String,
    params_max: String,
    mem_pct_min: String,
    mem_pct_max: String,
    sort_ascending: bool,
    fit_filter: FitFilter,
    availability_filter: AvailabilityFilter,
    uncensored_filter: UncensoredFilter,
}

/// Fields in the Advanced Configuration modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvConfigField {
    Efficiency,       // Global efficiency factor
    FactorGpu,        // Run mode factor: GPU
    FactorCpuOffload, // Run mode factor: CPU offload
    FactorMoe,        // Run mode factor: MoE offload
    FactorTp,         // Run mode factor: Tensor parallel
    FactorCpuOnly,    // Run mode factor: CPU only
    ContextCap,       // Context window cap
    DdrBandwidth,     // System RAM bandwidth (GB/s) for MoE offload
}

impl AdvConfigField {
    fn next(self) -> Self {
        match self {
            AdvConfigField::Efficiency => AdvConfigField::FactorGpu,
            AdvConfigField::FactorGpu => AdvConfigField::FactorCpuOffload,
            AdvConfigField::FactorCpuOffload => AdvConfigField::FactorMoe,
            AdvConfigField::FactorMoe => AdvConfigField::FactorTp,
            AdvConfigField::FactorTp => AdvConfigField::FactorCpuOnly,
            AdvConfigField::FactorCpuOnly => AdvConfigField::ContextCap,
            AdvConfigField::ContextCap => AdvConfigField::DdrBandwidth,
            AdvConfigField::DdrBandwidth => AdvConfigField::Efficiency,
        }
    }

    fn prev(self) -> Self {
        match self {
            AdvConfigField::Efficiency => AdvConfigField::DdrBandwidth,
            AdvConfigField::DdrBandwidth => AdvConfigField::ContextCap,
            AdvConfigField::FactorGpu => AdvConfigField::Efficiency,
            AdvConfigField::FactorCpuOffload => AdvConfigField::FactorGpu,
            AdvConfigField::FactorMoe => AdvConfigField::FactorCpuOffload,
            AdvConfigField::FactorTp => AdvConfigField::FactorMoe,
            AdvConfigField::FactorCpuOnly => AdvConfigField::FactorTp,
            AdvConfigField::ContextCap => AdvConfigField::FactorCpuOnly,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulationField {
    Ram,
    Vram,
    CpuCores,
}

impl SimulationField {
    pub fn next(self) -> Self {
        match self {
            SimulationField::Ram => SimulationField::Vram,
            SimulationField::Vram => SimulationField::CpuCores,
            SimulationField::CpuCores => SimulationField::Ram,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            SimulationField::Ram => SimulationField::CpuCores,
            SimulationField::Vram => SimulationField::Ram,
            SimulationField::CpuCores => SimulationField::Vram,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct SimulationOverrides {
    ram: Option<f64>,
    vram: Option<f64>,
    cores: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadManagerFocus {
    Active,
    Config,
    History,
}

impl DownloadManagerFocus {
    pub fn next(self) -> Self {
        match self {
            Self::Active => Self::Config,
            Self::Config => Self::History,
            Self::History => Self::Active,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::Active => Self::History,
            Self::Config => Self::Active,
            Self::History => Self::Config,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanField {
    Context,
    Quant,
    KvQuant,
    TargetTps,
}

impl PlanField {
    fn next(self) -> Self {
        match self {
            PlanField::Context => PlanField::Quant,
            PlanField::Quant => PlanField::KvQuant,
            PlanField::KvQuant => PlanField::TargetTps,
            PlanField::TargetTps => PlanField::Context,
        }
    }

    fn prev(self) -> Self {
        match self {
            PlanField::Context => PlanField::TargetTps,
            PlanField::Quant => PlanField::Context,
            PlanField::KvQuant => PlanField::Quant,
            PlanField::TargetTps => PlanField::KvQuant,
        }
    }
}

/// Live-bench view mode (tab between results summary and routing matrix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchViewMode {
    Results,
    Routing,
}

/// Messages sent from the bench worker thread to the UI.
#[allow(dead_code)]
pub enum BenchMsg {
    Progress(String),
    ModelStarted(String),
    /// One test finished: its result as the cache keeps it, and the whole
    /// response, which the result only previews.
    TestDone {
        model: String,
        result: quality::QualityResult,
        response: String,
    },
    RoleDone {
        model: String,
        role: String,
        quality: f64,
        speed: f64,
        tests_in_role: usize,
    },
    ModelDone(quality::ModelQualityResult),
    /// The run was stopped (see `App::stop_bench`) before it finished.
    Stopped,
    AllDone,
}

/// What the live-bench cache on disk allows when the view opens.
#[derive(Debug, PartialEq, Eq)]
enum BenchCacheLoad {
    /// No cache, or one that can't be read.
    Unusable,
    /// Every installed model has a result.
    Complete,
    /// These installed models have no result yet: the run was stopped, the
    /// app quit before it finished, or they were installed since.
    Partial(Vec<String>),
}

/// What the bench view does once it knows which models are served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchAction {
    /// Show the cached results, or start a run when there are none.
    Open,
    /// Run every included model.
    Rerun,
    /// Run the included models without a result.
    RunPending,
}

/// The name a model has in the bench view, its cache and the routing matrix,
/// none of which have another field to tell providers apart. Ollama models
/// keep their plain tag (lowercased, `:latest` stripped), the form caches
/// have always used; the others carry their provider, so the same model
/// served by two providers makes two rows.
fn bench_target_label(target: &BenchTarget) -> String {
    let model = target.model();
    match target {
        BenchTarget::Ollama { .. } => {
            let tag = model.to_lowercase();
            tag.strip_suffix(":latest").unwrap_or(&tag).to_string()
        }
        _ => format!("{model} ({})", target.provider()),
    }
}

/// The provider and the model id a `bench_target_label` was made from. Ollama
/// tags have no spaces, so only the other labels end in ` (provider)`.
fn split_bench_label(label: &str) -> (&str, &str) {
    label
        .strip_suffix(')')
        .and_then(|l| l.rsplit_once(" ("))
        .map_or(("ollama", label), |(model, provider)| (provider, model))
}

/// How many characters of a response a bench result keeps as its preview,
/// the only part of it that is saved in the cache.
pub(crate) const BENCH_PREVIEW_CHARS: usize = 150;

/// Rows the bench detail pane shows above the tests of a model that is
/// still running: its name and how many tests are done.
pub(crate) const BENCH_LIVE_SUMMARY_ROWS: usize = 2;

/// Rows the bench detail pane shows above the tests of a finished model:
/// name, overall scores, a blank row, the header and rule of the role
/// table, then one row per role.
pub(crate) fn bench_summary_rows(roles: usize) -> usize {
    5 + roles
}

/// Two JSON values are the same but for the last digits of their numbers.
/// A number written to the cache and read back can come out a hair off, so
/// a result is compared to its saved copy with this, not with `==`. Scores
/// and timings of another run differ by far more.
fn json_same_but_for_rounding(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
            _ => x == y,
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(x, y)| json_same_but_for_rounding(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, x)| y.get(key).is_some_and(|y| json_same_but_for_rounding(x, y)))
        }
        _ => a == b,
    }
}

/// Bench `targets` one after another, reporting progress on `tx`. Every
/// finished test is sent with its whole response.
///
/// `cancel` is checked before every test. Once it is set the worker sends
/// `BenchMsg::Stopped` and returns: the model in flight is dropped, the ones
/// that already sent `ModelDone` are kept. `generate` runs one prompt
/// against one target (`target, prompt, max_tokens, temperature`).
fn run_bench_worker<G>(
    targets: &[BenchTarget],
    config: &quality::QualityConfig,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<BenchMsg>,
    generate: G,
) where
    G: Fn(&BenchTarget, &str, u32, f64) -> Result<quality::InferenceResponse, String>,
{
    for target in targets {
        let model = bench_target_label(target);
        let _ = tx.send(BenchMsg::ModelStarted(model.clone()));

        let mut all_roles = Vec::new();
        let mut all_test_results = Vec::new();

        for (role_name, role_def) in &config.roles {
            let mut role_results = Vec::new();

            for test_def in &role_def.tests {
                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(BenchMsg::Stopped);
                    return;
                }
                let max_tok = test_def.max_tokens.unwrap_or(1024);
                let temp = test_def.temperature.unwrap_or(0.3);
                let (result, response) = match generate(target, &test_def.prompt, max_tok, temp) {
                    Ok(resp) => {
                        let q = quality::evaluate_response(&resp.text, &test_def.rules);
                        let sw = test_def.speed_weight.unwrap_or(1.0);
                        let sn = (resp.tok_per_sec / 3.0).min(10.0);
                        let comp = (q * 2.0 + sn * sw) / (2.0 + sw);
                        let result = quality::QualityResult {
                            test_name: test_def.name.clone(),
                            role: role_name.clone(),
                            quality: q,
                            tok_per_sec: resp.tok_per_sec,
                            eval_tokens: resp.eval_count,
                            wall_time_sec: resp.wall_time_sec,
                            ttft_ms: resp.ttft_ms,
                            composite: comp,
                            response_preview: resp.text.chars().take(BENCH_PREVIEW_CHARS).collect(),
                            error: None,
                        };
                        (result, resp.text)
                    }
                    Err(e) => (
                        quality::QualityResult {
                            test_name: test_def.name.clone(),
                            role: role_name.clone(),
                            quality: 0.0,
                            tok_per_sec: 0.0,
                            eval_tokens: 0,
                            wall_time_sec: 0.0,
                            ttft_ms: None,
                            composite: 0.0,
                            response_preview: String::new(),
                            error: Some(e),
                        },
                        String::new(),
                    ),
                };
                let _ = tx.send(BenchMsg::TestDone {
                    model: model.clone(),
                    result: result.clone(),
                    response,
                });
                role_results.push(result);
            }

            let n = role_results.len().max(1) as f64;
            let avg_q = role_results.iter().map(|r| r.quality).sum::<f64>() / n;
            let avg_s = role_results.iter().map(|r| r.tok_per_sec).sum::<f64>() / n;
            let avg_c = role_results.iter().map(|r| r.composite).sum::<f64>() / n;
            let tests_in_role = role_results.len();

            let _ = tx.send(BenchMsg::RoleDone {
                model: model.clone(),
                role: role_name.clone(),
                quality: avg_q,
                speed: avg_s,
                tests_in_role,
            });

            all_test_results.extend(role_results);

            all_roles.push(quality::RoleScore {
                role: role_name.clone(),
                quality: (avg_q * 10.0).round() / 10.0,
                speed: (avg_s * 10.0).round() / 10.0,
                composite: (avg_c * 10.0).round() / 10.0,
                test_count: tests_in_role,
            });
        }

        let overall_q =
            all_roles.iter().map(|r| r.quality).sum::<f64>() / all_roles.len().max(1) as f64;
        let overall_s =
            all_roles.iter().map(|r| r.speed).sum::<f64>() / all_roles.len().max(1) as f64;
        let overall_c =
            all_roles.iter().map(|r| r.composite).sum::<f64>() / all_roles.len().max(1) as f64;

        let _ = tx.send(BenchMsg::ModelDone(quality::ModelQualityResult {
            model,
            provider: target.provider().to_string(),
            roles: all_roles,
            test_results: all_test_results,
            overall_quality: (overall_q * 10.0).round() / 10.0,
            overall_speed: (overall_s * 10.0).round() / 10.0,
            overall_composite: (overall_c * 10.0).round() / 10.0,
        }));
    }
    let _ = tx.send(BenchMsg::AllDone);
}

/// Messages sent from the bench-offer worker thread (benchmark of the
/// selected model, plus the optional share-as-PR flow) to the UI.
pub enum BenchOfferMsg {
    Progress(String),
    /// GitHub device-flow authorization needed: show code + URL in the modal.
    AuthCode {
        user_code: String,
        verification_uri: String,
    },
    Done {
        summary: String,
        pr_url: Option<String>,
        /// Set when the bench succeeded but the share step failed/was skipped.
        share_note: Option<String>,
    },
    Error(String),
}

/// UI state of the bench-offer modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchOfferState {
    /// Waiting for the user to confirm, toggle share, or dismiss.
    Offer,
    /// Worker thread is benchmarking (and possibly sharing).
    Running,
    /// Finished — summary (and PR URL, if shared) is displayed.
    Done,
    /// Failed — error message is displayed.
    Error,
}

/// Match a running provider's model tag against an HF-style model name,
/// reusing the same heuristics as the installed-column detection.
///
/// Two deliberately separate passes: Ollama-style candidate matching runs
/// only against the verbatim id, while file paths reported by llama-server
/// (".../gemma-3.Q8_0.gguf") get exact stem matching only — feeding a bare
/// stem into the Ollama candidate heuristics would match whole families.
fn bench_target_matches(target_model: &str, hf_name: &str) -> bool {
    llmfit_core::providers::tag_matches_model(target_model, hf_name)
}

/// Does a main-list row match the names inferred from one installed Ollama
/// tag? Matched like the Installed column, parameter count included, so a row
/// for the 671B DeepSeek-R1 doesn't take in an installed `deepseek-r1:14b`.
fn listed_row_matches_tag(model: &LlmModel, matching_names: &HashSet<String>) -> bool {
    llmfit_core::providers::is_model_installed_sized(
        &model.name,
        model.known_params_b(),
        matching_names,
    )
}

/// Body of the bench-offer worker thread: find the selected model on a running
/// provider, benchmark it, and optionally share the result as a PR. All
/// user-visible output goes through `tx` — never stdout/stderr (the TUI owns
/// the terminal).
fn bench_offer_worker(
    tx: &mpsc::Sender<BenchOfferMsg>,
    model_name: &str,
    share: bool,
    specs: &SystemSpecs,
) {
    use llmfit_core::share;

    let targets = bench::discover_all_targets();
    let target = targets.into_iter().find(|t| {
        let model = match t {
            BenchTarget::Ollama { model, .. }
            | BenchTarget::VLlm { model, .. }
            | BenchTarget::Ferrum { model, .. }
            | BenchTarget::Mlx { model, .. }
            | BenchTarget::LlamaCpp { model, .. }
            | BenchTarget::LmStudio { model, .. }
            | BenchTarget::OpenAiCompat { model, .. } => model,
        };
        bench_target_matches(model, model_name)
    });
    let Some(target) = target else {
        let _ = tx.send(BenchOfferMsg::Error(format!(
            "{} is installed but not served by any running provider",
            model_name
        )));
        return;
    };

    const RUNS: usize = 3;
    let (provider, url, tag) = match &target {
        BenchTarget::Ollama { url, model } => ("ollama", url, model),
        BenchTarget::VLlm { url, model } => ("vllm", url, model),
        BenchTarget::Ferrum { url, model } => ("ferrum", url, model),
        BenchTarget::Mlx { url, model } => ("mlx", url, model),
        BenchTarget::LlamaCpp { url, model } => ("llamacpp", url, model),
        BenchTarget::LmStudio { url, model } => ("lmstudio", url, model),
        BenchTarget::OpenAiCompat { url, model, .. } => (bench::OPENAI_COMPAT_PROVIDER, url, model),
    };

    // llama-server reports file paths as model ids — display just the stem.
    let display_tag = tag
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(tag)
        .trim_end_matches(".gguf")
        .to_string();

    // Resolve and verify GitHub credentials BEFORE the benchmark runs, so a
    // missing or expired token (or the device-flow prompt) surfaces while the
    // user is still watching — not after minutes of benching. A credential
    // problem never aborts the bench: it downgrades to save-locally.
    let mut share_note: Option<String> = None;
    let share_token: Option<String> = if share {
        let _ = tx.send(BenchOfferMsg::Progress(
            "Checking GitHub credentials...".into(),
        ));
        match tui_share_auth(tx) {
            Ok(t) => Some(t),
            Err(e) => {
                share_note = Some(format!("Share skipped: {e}"));
                None
            }
        }
    } else {
        None
    };

    let progress_tx = tx.clone();
    let tag_for_progress = display_tag.clone();
    let on_progress = move |i: usize, total: usize| {
        let msg = if i == 0 {
            format!("Warming up {}...", tag_for_progress)
        } else {
            format!("Benchmarking {} — run {}/{}", tag_for_progress, i, total)
        };
        let _ = progress_tx.send(BenchOfferMsg::Progress(msg));
    };

    let result = bench::benchmark_target(&target, RUNS, &on_progress);

    let result = match result {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(BenchOfferMsg::Error(format!(
                "benchmark via {} at {} failed: {}",
                provider, url, e
            )));
            return;
        }
    };

    let prompt_eval = result
        .summary
        .avg_ttft_ms
        .map(|v| format!("{:.0} ms prompt eval, ", v))
        .unwrap_or_default();
    let summary = format!(
        "{}: {:.1} tok/s avg ({:.1}–{:.1}), {}{} runs via {}",
        display_tag,
        result.summary.avg_tps,
        result.summary.min_tps,
        result.summary.max_tps,
        prompt_eval,
        result.summary.num_runs,
        provider,
    );

    // Always record the run locally; sharing (now or later) uploads from the
    // pending store, so declining to share never discards the result.
    let store_err = share::store_local(std::slice::from_ref(&result), specs).err();

    let Some(token) = share_token else {
        let mut note = share_note.unwrap_or_default();
        if !note.is_empty() {
            note.push(' ');
        }
        match store_err {
            None => {
                let pending = share::pending_benchmarks().len();
                note.push_str(&format!(
                    "Saved locally ({pending} pending) — share any time with \
                     `llmfit bench --share`."
                ));
            }
            Some(e) => note.push_str(&format!("Warning: could not save result locally: {e}")),
        }
        let _ = tx.send(BenchOfferMsg::Done {
            summary,
            pr_url: None,
            share_note: Some(note),
        });
        return;
    };

    // Upload the entire pending store: this run plus anything stored earlier.
    let stored = share::pending_benchmarks();
    let _ = tx.send(BenchOfferMsg::Progress(format!(
        "Opening pull request on GitHub ({} submission(s))...",
        stored.len()
    )));
    match share::submit_stored(&stored, &token) {
        Ok(outcome) => {
            share::mark_shared(&stored);
            let mut notes: Vec<String> = Vec::new();
            if outcome.reused_existing_pr {
                notes.push(format!(
                    "Added {} result(s) to your open benchmark PR.",
                    outcome.uploaded
                ));
            }
            if outcome.skipped > 0 {
                notes.push(format!(
                    "{} previously submitted result(s) skipped.",
                    outcome.skipped
                ));
            }
            if outcome.pr_url.is_none() {
                notes.push("All results were already contributed upstream.".to_string());
            }
            let _ = tx.send(BenchOfferMsg::Done {
                summary,
                pr_url: outcome.pr_url,
                share_note: (!notes.is_empty()).then(|| notes.join(" ")),
            });
        }
        Err(e) => {
            let _ = tx.send(BenchOfferMsg::Done {
                summary,
                pr_url: None,
                share_note: Some(format!(
                    "Share failed: {e}. Results remain stored locally — retry with \
                     `llmfit bench --share`."
                )),
            });
        }
    }
}

/// Resolve a *validated* GitHub token for the TUI share flow: env or cached
/// token (verified against the API), falling back to the device flow with the
/// code rendered inside the modal. Runs before the benchmark so credential
/// problems surface immediately.
fn tui_share_auth(tx: &mpsc::Sender<BenchOfferMsg>) -> Result<String, String> {
    use llmfit_core::share;

    if let Some((token, source)) = share::resolve_token_noninteractive_with_source() {
        match share::validate_token(&token) {
            Ok(Some(_login)) => return Ok(token),
            Ok(None) => match source {
                share::TokenSource::Env => {
                    return Err("GITHUB_TOKEN/GH_TOKEN is invalid or expired.".into());
                }
                // Stale cached login — drop it and fall through to a fresh
                // device-flow authorization.
                share::TokenSource::Cache => share::clear_cached_token(),
            },
            Err(e) => return Err(format!("could not reach GitHub: {e}.")),
        }
    }

    let Some(client_id) = share::oauth_client_id() else {
        return Err("no GitHub token. Set GITHUB_TOKEN or GH_TOKEN.".into());
    };
    let auth = share::device_flow_start(&client_id)?;
    let _ = tx.send(BenchOfferMsg::AuthCode {
        user_code: auth.user_code.clone(),
        verification_uri: auth.verification_uri.clone(),
    });
    let mut interval = auth.interval;
    loop {
        thread::sleep(std::time::Duration::from_secs(interval + 1));
        match share::device_flow_poll(&client_id, &auth.device_code) {
            Ok(share::DevicePoll::Token(t)) => {
                let _ = share::cache_token(&t);
                return Ok(t);
            }
            Ok(share::DevicePoll::Pending) => continue,
            Ok(share::DevicePoll::SlowDown) => {
                interval += 5;
                continue;
            }
            Ok(share::DevicePoll::Failed(e)) | Err(e) => return Err(e),
        }
    }
}

/// Per-model bench status for the live dashboard rows.
#[derive(Debug, Clone)]
pub struct BenchModelStatus {
    pub name: String,
    pub state: BenchModelState,
    pub roles_done: usize,
    pub roles_total: usize,
    pub current_role: String,
    pub last_quality: f64,
    pub last_speed: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum BenchModelState {
    Pending,
    Running,
    Complete,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitFilter {
    All,
    Perfect,
    Good,
    Marginal,
    TooTight,
    TurboQuantFit, // TooTight at fp16 but fits with TurboQuant KV compression
    Runnable,      // Perfect + Good + Marginal (excludes TooTight)
    Tradeoffs,     // Runnable models on the quality/speed/memory Pareto front
}

impl FitFilter {
    pub fn label(&self) -> &str {
        match self {
            FitFilter::All => "All",
            FitFilter::Perfect => "Perfect",
            FitFilter::Good => "Good",
            FitFilter::Marginal => "Marginal",
            FitFilter::TooTight => "Too Tight",
            FitFilter::TurboQuantFit => "TQ+ Fit",
            FitFilter::Runnable => "Runnable",
            FitFilter::Tradeoffs => "Trade-off",
        }
    }

    pub fn from_label(s: &str) -> Self {
        match s {
            "Perfect" => FitFilter::Perfect,
            "Good" => FitFilter::Good,
            "Marginal" => FitFilter::Marginal,
            "Too Tight" => FitFilter::TooTight,
            "TQ+ Fit" => FitFilter::TurboQuantFit,
            "Runnable" => FitFilter::Runnable,
            "Trade-off" => FitFilter::Tradeoffs,
            _ => FitFilter::All,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            FitFilter::All => FitFilter::Runnable,
            FitFilter::Runnable => FitFilter::Tradeoffs,
            FitFilter::Tradeoffs => FitFilter::Perfect,
            FitFilter::Perfect => FitFilter::Good,
            FitFilter::Good => FitFilter::Marginal,
            FitFilter::Marginal => FitFilter::TooTight,
            FitFilter::TooTight => FitFilter::TurboQuantFit,
            FitFilter::TurboQuantFit => FitFilter::All,
        }
    }
}

/// Filter by model availability / download readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvailabilityFilter {
    All,
    HasGguf,   // Has GGUF download sources (unsloth, bartowski, etc.)
    Installed, // Already installed in a local runtime
    Starred,   // Starred by the user as a personal shortlist
}

impl AvailabilityFilter {
    pub fn label(&self) -> &str {
        match self {
            AvailabilityFilter::All => "All",
            AvailabilityFilter::HasGguf => "GGUF Avail",
            AvailabilityFilter::Installed => "Installed",
            AvailabilityFilter::Starred => "Starred",
        }
    }

    pub fn from_label(s: &str) -> Self {
        match s {
            "GGUF Avail" => AvailabilityFilter::HasGguf,
            "Installed" => AvailabilityFilter::Installed,
            "Starred" => AvailabilityFilter::Starred,
            _ => AvailabilityFilter::All,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            AvailabilityFilter::All => AvailabilityFilter::HasGguf,
            AvailabilityFilter::HasGguf => AvailabilityFilter::Installed,
            AvailabilityFilter::Installed => AvailabilityFilter::Starred,
            AvailabilityFilter::Starred => AvailabilityFilter::All,
        }
    }
}

/// Filter by whether a model's refusals were removed (abliterated, Heretic,
/// "uncensored" builds), as its repo name or its Hugging Face tags declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UncensoredFilter {
    All,
    Only,
    Hide,
}

impl UncensoredFilter {
    pub fn label(&self) -> &str {
        match self {
            UncensoredFilter::All => "All",
            UncensoredFilter::Only => "Only",
            UncensoredFilter::Hide => "Hide",
        }
    }

    pub fn from_label(s: &str) -> Self {
        match s {
            "Only" => UncensoredFilter::Only,
            "Hide" => UncensoredFilter::Hide,
            _ => UncensoredFilter::All,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            UncensoredFilter::All => UncensoredFilter::Only,
            UncensoredFilter::Only => UncensoredFilter::Hide,
            UncensoredFilter::Hide => UncensoredFilter::All,
        }
    }

    pub fn matches(&self, model_name: &str) -> bool {
        match self {
            UncensoredFilter::All => true,
            UncensoredFilter::Only => llmfit_core::family::is_uncensored(model_name),
            UncensoredFilter::Hide => !llmfit_core::family::is_uncensored(model_name),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpFilter {
    All,
    Tp2,
    Tp3,
    Tp4,
}

impl TpFilter {
    pub fn label(&self) -> &str {
        match self {
            TpFilter::All => "All",
            TpFilter::Tp2 => "TP=2",
            TpFilter::Tp3 => "TP=3",
            TpFilter::Tp4 => "TP=4",
        }
    }

    pub fn from_label(s: &str) -> Self {
        match s {
            "TP=2" => TpFilter::Tp2,
            "TP=3" => TpFilter::Tp3,
            "TP=4" => TpFilter::Tp4,
            _ => TpFilter::All,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            TpFilter::All => TpFilter::Tp2,
            TpFilter::Tp2 => TpFilter::Tp3,
            TpFilter::Tp3 => TpFilter::Tp4,
            TpFilter::Tp4 => TpFilter::All,
        }
    }

    pub fn matches(&self, model: &llmfit_core::models::LlmModel) -> bool {
        match self {
            TpFilter::All => true,
            TpFilter::Tp2 => model.supports_tp(2),
            TpFilter::Tp3 => model.supports_tp(3),
            TpFilter::Tp4 => model.supports_tp(4),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadProvider {
    Ollama,
    Mlx,
    LlamaCpp,
    DockerModelRunner,
    LmStudio,
    Vllm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadCapability {
    Unknown,
    /// Bitfield: OLLAMA=1, LLAMACPP=2, DOCKER=4
    Known(u8),
}

pub const DL_OLLAMA: u8 = 0b0001;
pub const DL_LLAMACPP: u8 = 0b0010;
pub const DL_DOCKER: u8 = 0b0100;
pub const DL_LMSTUDIO: u8 = 0b1000;
pub const DL_VLLM: u8 = 0b1_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivePullProvider {
    Ollama,
    Mlx,
    LlamaCpp,
    DockerModelRunner,
    LmStudio,
    Vllm,
}

impl ActivePullProvider {
    fn label(self) -> &'static str {
        match self {
            ActivePullProvider::Ollama => "Ollama",
            ActivePullProvider::Mlx => "MLX",
            ActivePullProvider::LlamaCpp => "llama.cpp",
            ActivePullProvider::DockerModelRunner => "Docker",
            ActivePullProvider::LmStudio => "LM Studio",
            ActivePullProvider::Vllm => "vLLM",
        }
    }
}

fn sort_column_from_label(s: &str) -> SortColumn {
    match s {
        "Score" => SortColumn::Score,
        "tok/s" => SortColumn::Tps,
        "Params" => SortColumn::Params,
        "Mem%" => SortColumn::MemPct,
        "Ctx" => SortColumn::Ctx,
        "Date" => SortColumn::ReleaseDate,
        "Use" => SortColumn::UseCase,
        "Provider" => SortColumn::Provider,
        "Qual+" => SortColumn::QualityFirst,
        "Speed+" => SortColumn::SpeedFirst,
        "Room+" => SortColumn::Headroom,
        _ => SortColumn::Score,
    }
}

/// Case-insensitive subsequence ("fuzzy") match: returns true when every
/// character of `query` appears in `candidate` in order (not necessarily
/// contiguous). An empty query matches everything.
fn fuzzy_match(query: &str, candidate: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    let mut q = query.chars().flat_map(char::to_lowercase).peekable();
    for c in candidate.chars().flat_map(char::to_lowercase) {
        if let Some(&qc) = q.peek() {
            if c == qc {
                q.next();
            }
        } else {
            break;
        }
    }
    q.peek().is_none()
}

/// Whether `name` is one of the currently selected entries of the provider filter.
pub(crate) fn provider_selected(name: &str, providers: &[String], selected: &[bool]) -> bool {
    providers
        .iter()
        .position(|p| p == name)
        .and_then(|idx| selected.get(idx).copied())
        .unwrap_or(false)
}

/// The GGUF-source provider that got this model through the provider filter,
/// when the model's own provider is not selected.
///
/// The catalog lists base models (e.g. `Qwen/Qwen3-4B` from Alibaba) while the
/// GGUF quants are published by others (unsloth, bartowski, ...), so filtering
/// by a GGUF publisher surfaces rows whose own provider was never selected.
/// Returns `None` when the primary provider is selected (nothing to attribute)
/// or when nothing matched at all.
pub(crate) fn matched_gguf_provider<'a>(
    model: &'a LlmModel,
    providers: &[String],
    selected: &[bool],
) -> Option<&'a str> {
    if provider_selected(&model.provider, providers, selected) {
        return None;
    }
    model
        .gguf_sources
        .iter()
        .find(|gs| provider_selected(&gs.provider, providers, selected))
        .map(|gs| gs.provider.as_str())
}

/// A Cluster Plan setting that Tab can move to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterPlanField {
    Models,
    Layout,
    Tp,
    Precision,
    Nodes,
    Fit,
    Context,
    Kv,
    Users,
}

impl ClusterPlanField {
    pub const ALL: [ClusterPlanField; 9] = [
        ClusterPlanField::Models,
        ClusterPlanField::Layout,
        ClusterPlanField::Tp,
        ClusterPlanField::Precision,
        ClusterPlanField::Nodes,
        ClusterPlanField::Fit,
        ClusterPlanField::Context,
        ClusterPlanField::Kv,
        ClusterPlanField::Users,
    ];
}

/// How a key changes a setting: the letter keys cycle and wrap, the arrow
/// keys go up or down and stop at the ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Cycle,
    Up,
    Down,
}

pub struct App {
    pub should_quit: bool,
    pub input_mode: InputMode,
    pub search_query: String,
    pub cursor_position: usize,

    // Data
    pub specs: SystemSpecs,
    pub all_fits: Vec<ModelFit>,
    pub filtered_fits: Vec<usize>, // indices into all_fits
    pub providers: Vec<String>,
    pub selected_providers: Vec<bool>,
    pub use_cases: Vec<UseCase>,
    pub selected_use_cases: Vec<bool>,
    pub capabilities: Vec<Capability>,
    pub selected_capabilities: Vec<bool>,

    // Filters
    pub fit_filter: FitFilter,
    /// Trade-off standing per `all_fits` index, rebuilt by `apply_filters`.
    pub tradeoffs: Vec<Tradeoff>,
    /// `all_fits` indices passing every filter but search and the fit
    /// filter: the pool the trade-off front was computed over.
    filter_pool: Vec<usize>,
    pub availability_filter: AvailabilityFilter,
    pub uncensored_filter: UncensoredFilter,
    pub tp_filter: TpFilter,
    pub installed_first: bool,
    pub sort_column: SortColumn,
    pub sort_ascending: bool,

    // Table state
    pub selected_row: usize,
    pub table_state: TableState,
    pub table_follow_selection: bool,
    pub last_model_click: Option<(std::time::Instant, usize, u16)>,
    /// A key or click read while draining a wheel burst. It waits for the
    /// next frame, so it acts on the screen the user saw.
    pub deferred_event: Option<crossterm::event::Event>,
    // TUI-only sort columns
    pub header_sort_column: Option<usize>,

    // Detail view
    pub show_detail: bool,
    pub show_compare: bool,
    pub compare_mark_model: Option<String>,
    pub show_multi_compare: bool,
    pub compare_models: Vec<usize>, // indices into all_fits
    pub compare_scroll: usize,      // horizontal scroll for multi-compare
    pub show_plan: bool,
    plan_model_idx: Option<usize>,
    pub plan_field: PlanField,
    pub plan_context_input: String,
    pub plan_quant_input: String,
    pub plan_kv_quant_input: String,
    pub plan_target_tps_input: String,
    pub plan_cursor_position: usize,
    pub plan_estimate: Option<PlanEstimate>,
    pub plan_error: Option<String>,

    // Provider popup
    pub provider_cursor: usize,
    pub provider_search: String,
    pub provider_search_cursor_position: usize,
    pub use_case_cursor: usize,
    pub capability_cursor: usize,
    pub download_provider_cursor: usize,
    pub download_provider_options: Vec<DownloadProvider>,
    pub download_provider_model: Option<String>,

    // Provider state
    pub ollama_available: bool,
    pub ollama_binary_available: bool,
    pub installed: llmfit_core::analysis::InstalledIndex,
    /// Catalog-matchable names associated with each exact `/api/tags` name.
    ollama_bench_matches_by_tag: HashMap<String, HashSet<String>>,
    ollama: OllamaProvider,
    pub mlx_available: bool,
    mlx: MlxProvider,
    pub llamacpp_available: bool,
    pub llamacpp_detection_hint: String,
    llamacpp: LlamaCppProvider,
    pub docker_mr_available: bool,
    pub docker_desktop_installed: bool,
    docker_mr: DockerModelRunnerProvider,
    pub lmstudio_available: bool,
    pub lmstudio_app_installed: bool,
    lmstudio: LmStudioProvider,
    pub vllm_available: bool,
    vllm: VllmProvider,
    pub ramalama_available: bool,
    ramalama: RamaLamaProvider,

    // Download state
    pub pull_active: Option<PullHandle>,
    pub pull_status: Option<String>,
    pub pull_percent: Option<f64>,
    pub pull_model_name: Option<String>,
    pull_provider: Option<ActivePullProvider>,
    pub download_capabilities: HashMap<String, DownloadCapability>,
    download_capability_inflight: HashSet<String>,
    download_capability_tx: mpsc::Sender<(String, DownloadCapability)>,
    download_capability_rx: mpsc::Receiver<(String, DownloadCapability)>,
    /// Animation frame counter. Advances at most once per 50 ms of elapsed
    /// time (see `advance_tick`), so input-event bursts such as mouse
    /// movement cannot speed animations up (#1406).
    pub tick_count: u64,
    last_tick_at: Option<std::time::Instant>,
    /// When true, the next 'd' press will confirm and start the download.
    pub confirm_download: bool,

    // Download manager view
    pub show_downloads: bool,
    pub dm_focus: DownloadManagerFocus,
    pub download_history: DownloadHistory,
    pub dm_history_cursor: usize,
    pub dm_history_scroll: usize,
    pub dm_confirm_delete: bool,
    pub dm_editing_dir: bool,
    pub dm_dir_input: String,
    pub dm_dir_cursor: usize,

    // Visual mode
    pub visual_anchor: Option<usize>,

    // Select mode
    pub select_column: usize,

    // Quant filter (popup)
    pub quants: Vec<String>,
    pub selected_quants: Vec<bool>,
    pub quant_cursor: usize,

    // RunMode filter (popup)
    pub run_modes: Vec<String>,
    pub selected_run_modes: Vec<bool>,
    pub run_mode_cursor: usize,

    // Params bucket filter (popup)
    pub params_buckets: Vec<String>,
    pub selected_params_buckets: Vec<bool>,
    pub params_bucket_cursor: usize,

    // License filter (popup)
    pub licenses: Vec<String>,
    pub selected_licenses: Vec<bool>,
    pub license_cursor: usize,

    // Runtime filter (popup)
    pub runtimes: Vec<String>,
    pub selected_runtimes: Vec<bool>,
    pub runtime_cursor: usize,

    // Help popup
    pub help_scroll: usize,

    // Hardware simulation
    pub real_specs: SystemSpecs,
    /// The host, when `--profile` makes `real_specs` describe another
    /// machine. Benchmarks run here, so they are recorded against it.
    pub bench_record_specs: Option<SystemSpecs>,
    pub sim_active: bool,
    sim_overrides: SimulationOverrides,
    pub sim_field: SimulationField,
    pub sim_ram_input: String,
    pub sim_vram_input: String,
    pub sim_cpu_input: String,
    pub sim_cursor_position: usize,
    context_limit: Option<u32>,

    // Theme
    pub theme: Theme,

    // Advanced Configuration
    pub calc_config: CalcConfig,
    /// What "reset" in the advanced-config editor goes back to: the config the
    /// app was started with, so a `--profile` run resets to the profile rather
    /// than to this host's defaults (issue #969).
    calc_config_baseline: CalcConfig,
    pub adv_config_field: AdvConfigField,
    pub adv_config_cursor_position: usize,
    pub adv_config_dirty: bool,
    pub adv_config_efficiency_input: String,
    pub adv_config_eff_factor_gpu: String,
    pub adv_config_eff_factor_cpu_offload: String,
    pub adv_config_eff_factor_moe: String,
    pub adv_config_eff_factor_tp: String,
    pub adv_config_eff_factor_cpu_only: String,
    pub adv_config_context_cap_input: String,
    pub adv_config_ddr_bandwidth_input: String,

    // Filter Popup
    pub filter_field: FilterPopupField,
    pub filter_cursor_position: usize,
    pub filter_params_min_input: String,
    pub filter_params_max_input: String,
    pub filter_mem_pct_min_input: String,
    pub filter_mem_pct_max_input: String,
    pub filter_sort_ascending: bool,

    // Snapshot of filter state when popup is opened — restored on Esc.
    filter_snapshot: Option<FilterSnapshot>,

    /// How many models we silently dropped because they can't run on this
    /// hardware — shown in the system bar so users aren't left wondering
    /// why the list looks shorter than expected.
    pub backend_hidden_count: usize,

    // Benchmarks view (localmaxxing.com)
    pub show_benchmarks: bool,
    pub bench_entries: Vec<llmfit_core::benchmarks::LeaderboardEntry>,
    pub bench_cursor: usize,
    pub bench_scroll: usize,
    pub bench_loading: bool,
    pub bench_error: Option<String>,
    pub bench_total: u64,
    pub bench_api_key: Option<String>,
    /// Label for the currently selected hardware (None = auto-detected).
    pub bench_hw_label: Option<String>,
    /// Index into HardwarePreset::all() when the picker is open.
    pub bench_hw_picker_cursor: usize,
    pub bench_hw_picker_open: bool,
    /// `/` filter over the leaderboard rows (model, engine, quant, user).
    pub bench_search_query: String,
    /// True while the `/` search box is capturing keystrokes.
    pub bench_search_active: bool,

    // Live inference-bench view (llmfit bench — distinct from community benchmarks above)
    pub show_bench: bool,
    pub bench_model_status: Vec<BenchModelStatus>,
    /// Served models left out of bench runs: Space in the bench view, or
    /// `o` to keep only the ones the main list shows. Saved in the cache.
    pub bench_skipped: BTreeSet<String>,
    pub bench_results: Vec<quality::ModelQualityResult>,
    /// The model the running bench is on, empty between models.
    pub bench_live_model: String,
    /// Tests that model has finished, shown in its detail pane until
    /// `ModelDone` brings the full result.
    pub bench_live_tests: Vec<quality::QualityResult>,
    /// Whole responses of the tests run in this session, per model, in the
    /// order of the model's test results. Kept in memory only: the cache
    /// saves the preview of each result.
    pub bench_responses: HashMap<String, Vec<String>>,
    pub bench_routing: Vec<quality::RoutingRecommendation>,
    pub bench_runner_ups: Vec<quality::RoutingRecommendation>,
    pub bench_running: bool,
    pub bench_progress: String,
    pub live_bench_scroll: usize,
    pub bench_selected_row: usize,
    pub bench_table_offset: usize,
    pub bench_show_detail: bool,
    pub bench_view_mode: BenchViewMode,
    pub bench_confirm_quit: bool,
    pub bench_tests_done: usize,
    pub bench_tests_total: usize,
    /// Models the running providers served when the bench view last looked.
    bench_targets: Vec<BenchTarget>,
    /// In-flight look for those models, with what to do once they are known.
    /// It runs on a worker thread: a provider that doesn't answer takes
    /// seconds to time out.
    bench_discovery_rx: Option<(BenchAction, mpsc::Receiver<Vec<BenchTarget>>)>,
    bench_rx: Option<mpsc::Receiver<BenchMsg>>,
    /// Set to stop the running bench worker after its current test.
    bench_cancel: Option<Arc<AtomicBool>>,
    /// In-flight leaderboard fetch; the HTTP call runs on a worker thread so
    /// a slow or unreachable API can't freeze the UI.
    bench_fetch_rx:
        Option<mpsc::Receiver<Result<llmfit_core::benchmarks::LeaderboardResponse, String>>>,

    // Bench-offer modal (benchmark the selected model, optionally share as PR)
    pub bench_offer_state: BenchOfferState,
    pub bench_offer_share: bool,
    /// Locally stored submissions that a share would also upload.
    pub bench_offer_pending: usize,
    /// Why sharing cannot work right now (no token and no OAuth client id);
    /// `None` when sharing is possible. Checked when the modal opens so the
    /// user learns about missing credentials before benchmarking.
    pub bench_offer_share_unavailable: Option<String>,
    /// HF-style name of the model being offered for benchmark.
    pub bench_offer_model: String,
    /// Providers that have the model installed (display names).
    pub bench_offer_providers: Vec<&'static str>,
    pub bench_offer_progress: String,
    /// Device-flow authorization prompt: (user_code, verification_uri).
    pub bench_offer_auth: Option<(String, String)>,
    pub bench_offer_summary: Option<String>,
    pub bench_offer_pr_url: Option<String>,
    pub bench_offer_share_note: Option<String>,
    pub bench_offer_error: Option<String>,
    bench_offer_rx: Option<mpsc::Receiver<BenchOfferMsg>>,

    // Cluster plan view (`K`): rank a model family against the saved
    // cluster.toml, with a GPU grid showing the chosen TP/PP shard.
    pub show_cluster_plan: bool,
    /// The family being planned; empty until the user types one.
    pub cluster_plan_family: String,
    /// True while `cluster_plan_family` is capturing keystrokes.
    pub cluster_plan_family_active: bool,
    /// The text before the current edit, which Esc puts back.
    cluster_plan_family_before: String,
    /// Catalog family names the picker searches. Filled on the first edit.
    cluster_plan_names: llmfit_core::family::FamilyIndex,
    /// Names matching the model being typed, best first.
    cluster_plan_suggestions: Vec<String>,
    /// The highlighted suggestion. `None` keeps the text as typed.
    cluster_plan_suggestion: Option<usize>,
    /// The setting Tab has moved to; the arrow keys change it.
    pub cluster_plan_focus: ClusterPlanField,
    /// Loaded once on entry and replaced wholesale by `r` (refresh).
    cluster_plan_config: Option<llmfit_core::cluster::ClusterConfig>,
    /// The pool the last plan was made against: the saved cluster, or its
    /// first `cluster_plan_nodes` GPU nodes. The GPU grid draws this.
    cluster_plan_planned: Option<llmfit_core::cluster::ClusterConfig>,
    /// Last-computed ranking + concurrency for `cluster_plan_family`.
    cluster_plan_variants: Vec<llmfit_core::family::PlannedVariant>,
    /// The model catalog the plans are ranked from. Parsed on the first plan
    /// and kept, so a settings key does not re-parse it.
    cluster_plan_db: Option<ModelDatabase>,
    /// Per-GPU VRAM from `--memory` at launch. It stands in for a saved
    /// cluster's missing `gpu_vram_gb`, as it does for `cluster plan`.
    pub cluster_plan_gpu_memory_gb: Option<f64>,
    pub cluster_plan_cursor: usize,
    /// Set when there is no saved cluster, or the family has no match; shown
    /// in the view instead of an empty grid.
    pub cluster_plan_error: Option<String>,
    // Planning settings, the same knobs `llmfit cluster plan` takes. Each
    // defaults to what the CLI does without its flag.
    /// `None` ranks every served precision (`--precision`).
    pub cluster_plan_precision: Option<llmfit_core::family::ServedPrecision>,
    /// `None` plans against every GPU node (`--nodes`).
    pub cluster_plan_nodes: Option<usize>,
    /// Lowest fit level shown (`--min-fit`).
    pub cluster_plan_min_fit: llmfit_core::fit::FitLevel,
    /// `None` uses the default context ladder (`--context`).
    pub cluster_plan_context: Option<u32>,
    /// KV cache quantization (`--kv-quant`).
    pub cluster_plan_kv: llmfit_core::models::KvQuant,
    /// `None` shows no concurrency-for-users line (`--users`).
    pub cluster_plan_users: Option<u32>,
    /// True lays the family out as replicas (`cluster plan --replicas max`);
    /// false sizes one copy over the widest split that fits.
    pub cluster_plan_replicas: bool,
    /// The replicas' tensor-parallel size (`--tp`). `None` gives each
    /// variant the narrowest group that holds it on one node.
    pub cluster_plan_tp: Option<u32>,
    /// With `cluster_plan_replicas`: each variant's placement, in the order
    /// of `cluster_plan_variants`, and why a narrower group was not used.
    cluster_plan_packings: Vec<(llmfit_core::placement::Packing, Option<String>)>,
    /// Set when the family box names several models joined by `+`: where
    /// they all go (`cluster place`). `cluster_plan_variants` then holds one
    /// entry per model, in the order typed.
    cluster_plan_placement: Option<llmfit_core::placement::MultiPacking>,

    // Background provider detection
    provider_detection_rx: mpsc::Receiver<ProviderDetectionMsg>,
    /// True while background provider detection is still in progress.
    pub providers_loading: bool,
    /// Whether the app reads and writes the user's saved state: filters,
    /// theme, download history, bench cache, cluster config, custom models,
    /// the model update cache, stored benchmark runs, starred models, and the
    /// cached GitHub token. Disabled in unit tests so tests never read or
    /// overwrite the developer's state.
    persist_user_state: bool,
    /// User-starred model names. Loaded from `stars.json` only when
    /// `persist_user_state` is true.
    pub(crate) stars: StarSet,
    /// Last selected model name. Used so `w` can still star a model when the
    /// Starred filter has emptied the list, even if sorting has reordered
    /// `all_fits`.
    last_selected_model: Option<String>,
    /// Tests that exercise star persistence point this at a temp path.
    /// Production and [`App::for_test`] leave it `None` so they never write
    /// `~/.config/llmfit/stars.json` unless `persist_user_state` is true.
    #[cfg(test)]
    stars_save_path: Option<std::path::PathBuf>,
}

impl App {
    /// Start the TUI with the calculation parameters a `--profile` implies.
    ///
    /// `profile_config` seeds [`App::calc_config`], so the opening sweep, every
    /// rebuild, and the plan view all estimate against the profile's bandwidth
    /// and efficiency instead of this host's (issue #969). `None` keeps the
    /// estimator defaults, which is what the advanced-config editor starts from.
    pub fn with_specs_context_and_config(
        specs: SystemSpecs,
        context_limit: Option<u32>,
        profile_config: Option<CalcConfig>,
    ) -> Self {
        Self::build_with_persisted(
            specs,
            context_limit,
            profile_config,
            FilterConfig::load(),
            DownloadHistory::load(),
            Theme::load(),
            true,
        )
    }

    /// Construct an `App` for unit tests without reading or writing persisted
    /// user state (`filters.json`, `theme`, `download_history.json`,
    /// `bench-cache.json`, `cluster.toml`, custom models, the update cache,
    /// stored benchmark runs, `stars.json`, and the cached GitHub token).
    /// Models come from the embedded catalog only.
    #[cfg(test)]
    pub(crate) fn for_test(
        specs: SystemSpecs,
        context_limit: Option<u32>,
        profile_config: Option<CalcConfig>,
    ) -> Self {
        Self::build_with_persisted(
            specs,
            context_limit,
            profile_config,
            FilterConfig::default(),
            DownloadHistory::default(),
            Theme::Default,
            false,
        )
    }

    /// The model catalog. Custom models and the `llmfit update` cache are
    /// user state, so without it only the embedded catalog is loaded.
    fn model_database(persist_user_state: bool) -> ModelDatabase {
        if persist_user_state {
            ModelDatabase::new()
        } else {
            ModelDatabase::embedded()
        }
    }

    fn build_with_persisted(
        specs: SystemSpecs,
        context_limit: Option<u32>,
        profile_config: Option<CalcConfig>,
        saved: FilterConfig,
        download_history: DownloadHistory,
        theme: Theme,
        persist_user_state: bool,
    ) -> Self {
        let real_specs = specs.clone();
        let db = Self::model_database(persist_user_state);
        let stars = if persist_user_state {
            StarSet::load()
        } else {
            StarSet::default()
        };

        // Detect llama.cpp synchronously (local filesystem check, fast)
        let mut llamacpp = LlamaCppProvider::new();
        if let Some(ref dir) = saved.download_dir {
            let path = std::path::PathBuf::from(dir);
            if path.is_dir() {
                llamacpp.set_models_dir(path);
            }
        }
        let llamacpp_available = llamacpp.is_available();
        let llamacpp_detection_hint = llamacpp.detection_hint().to_string();
        let (llamacpp_installed, llamacpp_installed_count) = llamacpp.installed_models_counted();

        // Start with empty provider state — detection runs in background
        let ollama = OllamaProvider::new();
        let ollama_available = false;
        let ollama_binary_available = false;
        let mlx = MlxProvider::new();
        let mlx_available = false;
        let docker_mr = DockerModelRunnerProvider::new();
        let docker_mr_available = false;
        let docker_desktop_installed = false;
        let lmstudio = LmStudioProvider::new();
        let lmstudio_available = false;
        let lmstudio_app_installed = false;
        let vllm = VllmProvider::new();
        let vllm_available = false;
        let ramalama = RamaLamaProvider::new();
        let ramalama_available = false;
        let mut installed = llmfit_core::analysis::InstalledIndex::empty();
        installed.llamacpp = llamacpp_installed;
        installed.llamacpp_count = llamacpp_installed_count;

        // Spawn background provider detection for network-based providers
        let (provider_tx, provider_detection_rx) = mpsc::channel();
        {
            let tx = provider_tx.clone();
            thread::spawn(move || {
                let mut ollama = OllamaProvider::new();
                let (available, snapshot) = ollama.detect_with_installed_snapshot();
                let binary_available = command_exists("ollama");
                let _ = tx.send(ProviderDetectionMsg::Ollama {
                    available,
                    binary_available,
                    installed: snapshot.matching_names,
                    installed_tag_matches: snapshot.matching_names_by_tag,
                    installed_count: snapshot.count,
                    provider: ollama,
                });
            });
        }
        {
            let tx = provider_tx.clone();
            thread::spawn(move || {
                let mlx = MlxProvider::new();
                let (available, installed) = mlx.detect_with_installed();
                let _ = tx.send(ProviderDetectionMsg::Mlx {
                    available,
                    installed,
                });
            });
        }
        {
            let tx = provider_tx.clone();
            thread::spawn(move || {
                let docker_mr = DockerModelRunnerProvider::new();
                let (available, installed, installed_count) = docker_mr.detect_with_installed();
                // Distinguish "not installed" from "installed but Docker
                // Desktop isn't running" (#731).
                let app_installed = available || llmfit_core::providers::docker_desktop_installed();
                let _ = tx.send(ProviderDetectionMsg::DockerMr {
                    available,
                    app_installed,
                    installed,
                    installed_count,
                });
            });
        }
        {
            let tx = provider_tx.clone();
            thread::spawn(move || {
                let lmstudio = LmStudioProvider::new();
                let (available, installed, installed_count) = lmstudio.detect_with_installed();
                // Distinguish "not installed" from "installed but the local
                // server isn't running" (#731).
                let app_installed = available || llmfit_core::providers::lmstudio_app_installed();
                let _ = tx.send(ProviderDetectionMsg::LmStudio {
                    available,
                    app_installed,
                    installed,
                    installed_count,
                });
            });
        }
        {
            let tx = provider_tx.clone();
            thread::spawn(move || {
                let vllm = VllmProvider::new();
                let (available, installed, installed_count) = vllm.detect_with_installed();
                let _ = tx.send(ProviderDetectionMsg::Vllm {
                    available,
                    installed,
                    installed_count,
                });
            });
        }
        {
            let tx = provider_tx;
            thread::spawn(move || {
                let ramalama = RamaLamaProvider::new();
                let (available, installed, installed_count) = ramalama.detect_with_installed();
                let _ = tx.send(ProviderDetectionMsg::RamaLama {
                    available,
                    installed,
                    installed_count,
                });
            });
        }

        // Track how many we're skipping so the UI can surface it.
        let backend_hidden_count =
            llmfit_core::analysis::backend_hidden_count(db.get_all_models(), &specs);

        let calc_config = profile_config.unwrap_or_default();

        // Only analyze models that can actually run on this hardware.
        // Measured sources, most trustworthy first: your own runs, llmfit
        // community submissions with matching CPU and GPU, localmaxxing presets.
        let local_index = if persist_user_state {
            llmfit_core::share::LocalBenchIndex::load(&specs)
        } else {
            None
        };
        let community_index = llmfit_core::benchmarks::CommunityBenchIndex::for_specs(&specs);
        let measured_index = llmfit_core::benchmarks::MeasuredTpsIndex::for_specs(&specs);
        let mut all_fits: Vec<ModelFit> =
            llmfit_core::analysis::rankable_models(db.get_all_models(), &specs)
                .map(|m| {
                    let mut fit = llmfit_core::analysis::analyze_with_optional_config(
                        m,
                        &specs,
                        context_limit,
                        Some(&calc_config),
                    );
                    fit.installed = installed.is_installed(m);
                    let layout = fit.serving_layout();
                    let measured = local_index
                        .as_ref()
                        .and_then(|idx| idx.lookup(&m.name, layout))
                        .or_else(|| {
                            community_index
                                .as_ref()
                                .and_then(|idx| idx.lookup(&m.name, layout))
                        })
                        .or_else(|| {
                            measured_index
                                .as_ref()
                                .and_then(|idx| idx.lookup(&m.name, &fit.best_quant))
                        });
                    fit.set_measured_tps(measured);
                    fit
                })
                .collect();

        // Calibrate formula estimates from the user's own benchmark runs.
        llmfit_core::analysis::apply_local_calibration(&mut all_fits);

        // Sort by fit level then RAM usage
        all_fits = llmfit_core::fit::rank_models_by_fit(all_fits);

        // Extract unique providers (including GGUF source providers)
        let mut model_providers: Vec<String> = all_fits
            .iter()
            .flat_map(|f| {
                let mut providers = vec![f.model.provider.clone()];
                for gs in &f.model.gguf_sources {
                    providers.push(gs.provider.clone());
                }
                providers
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        model_providers.sort();

        let mut selected_providers = vec![true; model_providers.len()];
        let model_use_cases = [
            UseCase::General,
            UseCase::Coding,
            UseCase::Reasoning,
            UseCase::Chat,
            UseCase::Multimodal,
            UseCase::Embedding,
        ]
        .into_iter()
        .filter(|uc| all_fits.iter().any(|f| f.use_case == *uc))
        .collect::<Vec<_>>();
        let mut selected_use_cases = vec![true; model_use_cases.len()];

        let model_capabilities = Capability::all().to_vec();
        let mut selected_capabilities = vec![true; model_capabilities.len()];

        // Extract unique quantizations
        let mut model_quants: Vec<String> = all_fits
            .iter()
            .map(|f| f.best_quant.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        model_quants.sort();
        let mut selected_quants = vec![true; model_quants.len()];

        // Run modes
        let model_run_modes = vec![
            "GPU".to_string(),
            "MoE".to_string(),
            "CPU+GPU".to_string(),
            "CPU".to_string(),
            "TP".to_string(),
            "PP".to_string(),
            "TP+PP".to_string(),
        ];
        let mut selected_run_modes = vec![true; model_run_modes.len()];

        // Params buckets
        let params_buckets = vec![
            "<3B".to_string(),
            "3-7B".to_string(),
            "7-14B".to_string(),
            "14-30B".to_string(),
            "30-70B".to_string(),
            "70B+".to_string(),
        ];
        let mut selected_params_buckets = vec![true; params_buckets.len()];

        // Extract unique licenses (including "Unknown" for models without one)
        let mut model_licenses: Vec<String> = all_fits
            .iter()
            .map(|f| {
                f.model
                    .license
                    .clone()
                    .unwrap_or_else(|| "Unknown".to_string())
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        // Move "Unknown" to the end if present
        if let Some(pos) = model_licenses.iter().position(|l| l == "Unknown") {
            let unknown = model_licenses.remove(pos);
            model_licenses.push(unknown);
        }
        let mut selected_licenses = vec![true; model_licenses.len()];

        // Static runtime options — filter by compatibility, not assigned runtime
        let model_runtimes = vec![
            "llama.cpp".to_string(),
            "MLX".to_string(),
            "vLLM".to_string(),
        ];
        let mut selected_runtimes = vec![true; model_runtimes.len()];

        // ── Restore persisted filters ────────────────────────────────
        let fit_filter = saved
            .fit_filter
            .as_deref()
            .map(FitFilter::from_label)
            .unwrap_or(FitFilter::All);
        let availability_filter = saved
            .availability_filter
            .as_deref()
            .map(AvailabilityFilter::from_label)
            .unwrap_or(AvailabilityFilter::All);
        let uncensored_filter = saved
            .uncensored_filter
            .as_deref()
            .map(UncensoredFilter::from_label)
            .unwrap_or(UncensoredFilter::All);
        let tp_filter = saved
            .tp_filter
            .as_deref()
            .map(TpFilter::from_label)
            .unwrap_or(TpFilter::All);
        let sort_column = saved
            .sort_column
            .as_deref()
            .map(sort_column_from_label)
            .unwrap_or(SortColumn::Score);
        let sort_ascending = saved.sort_ascending.unwrap_or(false);
        let installed_first = saved.installed_first.unwrap_or(false);
        let search_query = saved.search_query.clone().unwrap_or_default();
        let cursor_position = search_query.len();

        if let Some(ref map) = saved.providers {
            FilterConfig::apply_map(&model_providers, &mut selected_providers, map);
        }
        if let Some(ref map) = saved.use_cases {
            let names: Vec<String> = model_use_cases
                .iter()
                .map(|uc| uc.label().to_string())
                .collect();
            FilterConfig::apply_map(&names, &mut selected_use_cases, map);
        }
        if let Some(ref map) = saved.capabilities {
            let names: Vec<String> = model_capabilities
                .iter()
                .map(|c| c.label().to_string())
                .collect();
            FilterConfig::apply_map(&names, &mut selected_capabilities, map);
        }
        if let Some(ref map) = saved.quants {
            FilterConfig::apply_map(&model_quants, &mut selected_quants, map);
        }
        if let Some(ref map) = saved.run_modes {
            FilterConfig::apply_map(&model_run_modes, &mut selected_run_modes, map);
        }
        if let Some(ref map) = saved.params_buckets {
            FilterConfig::apply_map(&params_buckets, &mut selected_params_buckets, map);
        }
        if let Some(ref map) = saved.licenses {
            FilterConfig::apply_map(&model_licenses, &mut selected_licenses, map);
        }
        if let Some(ref map) = saved.runtimes {
            FilterConfig::apply_map(&model_runtimes, &mut selected_runtimes, map);
        }

        let filtered_count = all_fits.len();

        let (download_capability_tx, download_capability_rx) = mpsc::channel();

        let mut app = App {
            should_quit: false,
            input_mode: InputMode::Normal,
            search_query,
            cursor_position,
            specs,
            all_fits,
            filtered_fits: (0..filtered_count).collect(),
            providers: model_providers,
            selected_providers,
            use_cases: model_use_cases,
            selected_use_cases,
            capabilities: model_capabilities,
            selected_capabilities,
            fit_filter,
            tradeoffs: Vec::new(),
            filter_pool: Vec::new(),
            availability_filter,
            uncensored_filter,
            tp_filter,
            installed_first,
            sort_column,
            sort_ascending,
            selected_row: 0,
            table_state: TableState::default(),
            table_follow_selection: true,
            last_model_click: None,
            deferred_event: None,
            header_sort_column: match saved.sort_column.as_deref() {
                Some("Inst") => Some(1),
                Some("Model") => Some(2),
                Some("Quant") => Some(7),
                Some("Disk") => Some(8),
                Some("Mode") => Some(9),
                Some("Fit") => Some(13),
                _ => None,
            },
            show_detail: false,
            show_compare: false,
            compare_mark_model: None,
            show_multi_compare: false,
            compare_models: Vec::new(),
            compare_scroll: 0,
            show_plan: false,
            plan_model_idx: None,
            plan_field: PlanField::Context,
            plan_context_input: String::new(),
            plan_quant_input: String::new(),
            plan_kv_quant_input: String::new(),
            plan_target_tps_input: String::new(),
            plan_cursor_position: 0,
            plan_estimate: None,
            plan_error: None,
            provider_cursor: 0,
            provider_search: String::new(),
            provider_search_cursor_position: 0,
            use_case_cursor: 0,
            capability_cursor: 0,
            download_provider_cursor: 0,
            download_provider_options: Vec::new(),
            download_provider_model: None,
            ollama_available,
            ollama_binary_available,
            installed,
            ollama_bench_matches_by_tag: HashMap::new(),
            ollama,
            mlx_available,
            mlx,
            llamacpp_available,
            llamacpp_detection_hint,
            llamacpp,
            docker_mr_available,
            docker_desktop_installed,
            docker_mr,
            lmstudio_available,
            lmstudio_app_installed,
            lmstudio,
            vllm_available,
            vllm,
            ramalama_available,
            ramalama,
            pull_active: None,
            pull_status: None,
            pull_percent: None,
            pull_model_name: None,
            pull_provider: None,
            download_capabilities: HashMap::new(),
            download_capability_inflight: HashSet::new(),
            download_capability_tx,
            download_capability_rx,
            tick_count: 0,
            last_tick_at: None,
            confirm_download: false,
            show_downloads: false,
            dm_focus: DownloadManagerFocus::History,
            download_history,
            dm_history_cursor: 0,
            dm_history_scroll: 0,
            dm_confirm_delete: false,
            dm_editing_dir: false,
            dm_dir_input: String::new(),
            dm_dir_cursor: 0,
            visual_anchor: None,
            select_column: 2, // start on Model column
            quants: model_quants,
            selected_quants,
            quant_cursor: 0,
            run_modes: model_run_modes,
            selected_run_modes,
            run_mode_cursor: 0,
            params_buckets,
            selected_params_buckets,
            params_bucket_cursor: 0,
            licenses: model_licenses,
            selected_licenses,
            license_cursor: 0,
            runtimes: model_runtimes,
            selected_runtimes,
            runtime_cursor: 0,
            help_scroll: 0,
            real_specs,
            bench_record_specs: None,
            sim_active: false,
            sim_overrides: SimulationOverrides::default(),
            sim_field: SimulationField::Ram,
            sim_ram_input: String::new(),
            sim_vram_input: String::new(),
            sim_cpu_input: String::new(),
            sim_cursor_position: 0,
            context_limit,
            theme,
            backend_hidden_count,
            // Advanced configuration: seeded from `--profile` when given,
            // otherwise the estimator defaults. The popup re-reads every input
            // from `calc_config` when it opens.
            adv_config_efficiency_input: format!("{:.2}", calc_config.efficiency),
            adv_config_eff_factor_gpu: format!("{:.2}", calc_config.run_mode_factors.gpu),
            adv_config_eff_factor_cpu_offload: format!(
                "{:.2}",
                calc_config.run_mode_factors.cpu_offload
            ),
            adv_config_eff_factor_moe: format!("{:.2}", calc_config.run_mode_factors.moe_offload),
            adv_config_eff_factor_tp: format!(
                "{:.2}",
                calc_config.run_mode_factors.tensor_parallel
            ),
            adv_config_eff_factor_cpu_only: format!("{:.2}", calc_config.run_mode_factors.cpu_only),
            adv_config_context_cap_input: match calc_config.context_cap {
                Some(cap) => cap.to_string(),
                None => String::new(),
            },
            adv_config_ddr_bandwidth_input: match calc_config.ddr_bandwidth_gbps {
                Some(bw) => format!("{bw:.0}"),
                None => String::new(),
            },
            calc_config_baseline: calc_config.clone(),
            calc_config,
            adv_config_field: AdvConfigField::Efficiency,
            adv_config_cursor_position: 0,
            adv_config_dirty: false,
            // Filter popup defaults
            filter_field: FilterPopupField::ParamsMin,
            filter_cursor_position: 0,
            filter_params_min_input: String::new(),
            filter_params_max_input: String::new(),
            filter_mem_pct_min_input: String::new(),
            filter_mem_pct_max_input: String::new(),
            filter_sort_ascending: sort_ascending,
            filter_snapshot: None,
            // Benchmarks
            show_benchmarks: false,
            bench_entries: Vec::new(),
            bench_cursor: 0,
            bench_scroll: 0,
            bench_loading: false,
            bench_error: None,
            bench_total: 0,
            bench_api_key: std::env::var("LOCALMAXXING_API_KEY").ok(),
            bench_hw_label: None,
            bench_hw_picker_cursor: 0,
            bench_hw_picker_open: false,
            bench_search_query: String::new(),
            bench_search_active: false,
            // Live inference-bench view
            show_bench: false,
            bench_model_status: Vec::new(),
            bench_skipped: BTreeSet::new(),
            bench_results: Vec::new(),
            bench_live_model: String::new(),
            bench_live_tests: Vec::new(),
            bench_responses: HashMap::new(),
            bench_routing: Vec::new(),
            bench_runner_ups: Vec::new(),
            bench_running: false,
            bench_progress: String::new(),
            live_bench_scroll: 0,
            bench_selected_row: 0,
            bench_table_offset: 0,
            bench_show_detail: false,
            bench_view_mode: BenchViewMode::Results,
            bench_confirm_quit: false,
            bench_tests_done: 0,
            bench_tests_total: 0,
            bench_targets: Vec::new(),
            bench_discovery_rx: None,
            bench_rx: None,
            bench_cancel: None,
            bench_fetch_rx: None,
            // Bench-offer modal
            bench_offer_state: BenchOfferState::Offer,
            bench_offer_share: false,
            bench_offer_pending: 0,
            bench_offer_share_unavailable: None,
            bench_offer_model: String::new(),
            bench_offer_providers: Vec::new(),
            bench_offer_progress: String::new(),
            bench_offer_auth: None,
            bench_offer_summary: None,
            bench_offer_pr_url: None,
            bench_offer_share_note: None,
            bench_offer_error: None,
            bench_offer_rx: None,
            show_cluster_plan: false,
            cluster_plan_family: String::new(),
            cluster_plan_family_active: false,
            cluster_plan_family_before: String::new(),
            cluster_plan_names: llmfit_core::family::FamilyIndex::default(),
            cluster_plan_suggestions: Vec::new(),
            cluster_plan_suggestion: None,
            cluster_plan_focus: ClusterPlanField::Models,
            cluster_plan_config: None,
            cluster_plan_planned: None,
            cluster_plan_variants: Vec::new(),
            cluster_plan_db: None,
            cluster_plan_gpu_memory_gb: None,
            cluster_plan_cursor: 0,
            cluster_plan_error: None,
            cluster_plan_precision: None,
            cluster_plan_nodes: None,
            cluster_plan_min_fit: llmfit_core::fit::FitLevel::Marginal,
            cluster_plan_context: None,
            cluster_plan_kv: llmfit_core::models::KvQuant::Fp16,
            cluster_plan_users: None,
            cluster_plan_replicas: false,
            cluster_plan_tp: None,
            cluster_plan_packings: Vec::new(),
            cluster_plan_placement: None,
            provider_detection_rx,
            providers_loading: true,
            persist_user_state,
            stars,
            last_selected_model: None,
            #[cfg(test)]
            stars_save_path: None,
        };

        // Restore persisted range filters
        if let Some(ref v) = saved.filter_params_min {
            app.filter_params_min_input = v.clone();
        }
        if let Some(ref v) = saved.filter_params_max {
            app.filter_params_max_input = v.clone();
        }
        if let Some(ref v) = saved.filter_mem_pct_min {
            app.filter_mem_pct_min_input = v.clone();
        }
        if let Some(ref v) = saved.filter_mem_pct_max {
            app.filter_mem_pct_max_input = v.clone();
        }

        app.apply_filters();
        app.re_sort();
        app.preselect_initial_best_fit();
        app.enqueue_capability_probes_for_visible(24);
        app
    }

    fn preselect_initial_best_fit(&mut self) {
        self.selected_row = Self::initial_best_fit_row(&self.filtered_fits, &self.all_fits);
        self.table_state.select(if self.filtered_fits.is_empty() {
            None
        } else {
            Some(self.selected_row)
        });
    }

    fn initial_best_fit_row(filtered_fits: &[usize], all_fits: &[ModelFit]) -> usize {
        filtered_fits
            .iter()
            .enumerate()
            .filter_map(|(row, &fit_idx)| {
                let fit = all_fits.get(fit_idx)?;
                matches!(fit.fit_level, FitLevel::Perfect | FitLevel::Good).then_some((row, fit))
            })
            .max_by(|(_, a), (_, b)| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(row, _)| row)
            .unwrap_or(0)
    }

    /// Persist the current filter state to disk.
    pub fn save_filters(&self) {
        if !self.persist_user_state {
            return;
        }
        let use_case_names: Vec<String> = self
            .use_cases
            .iter()
            .map(|uc| uc.label().to_string())
            .collect();
        let capability_names: Vec<String> = self
            .capabilities
            .iter()
            .map(|c| c.label().to_string())
            .collect();

        let config = FilterConfig {
            fit_filter: Some(self.fit_filter.label().to_string()),
            availability_filter: Some(self.availability_filter.label().to_string()),
            uncensored_filter: Some(self.uncensored_filter.label().to_string()),
            tp_filter: Some(self.tp_filter.label().to_string()),
            sort_column: Some(self.table_sort_label().to_string()),
            sort_ascending: Some(self.sort_ascending),
            installed_first: Some(self.installed_first),
            search_query: if self.search_query.is_empty() {
                None
            } else {
                Some(self.search_query.clone())
            },
            providers: Some(FilterConfig::build_map(
                &self.providers,
                &self.selected_providers,
            )),
            use_cases: Some(FilterConfig::build_map(
                &use_case_names,
                &self.selected_use_cases,
            )),
            capabilities: Some(FilterConfig::build_map(
                &capability_names,
                &self.selected_capabilities,
            )),
            quants: Some(FilterConfig::build_map(&self.quants, &self.selected_quants)),
            run_modes: Some(FilterConfig::build_map(
                &self.run_modes,
                &self.selected_run_modes,
            )),
            params_buckets: Some(FilterConfig::build_map(
                &self.params_buckets,
                &self.selected_params_buckets,
            )),
            licenses: Some(FilterConfig::build_map(
                &self.licenses,
                &self.selected_licenses,
            )),
            runtimes: Some(FilterConfig::build_map(
                &self.runtimes,
                &self.selected_runtimes,
            )),
            // Range filters
            filter_params_min: if self.filter_params_min_input.is_empty() {
                None
            } else {
                Some(self.filter_params_min_input.clone())
            },
            filter_params_max: if self.filter_params_max_input.is_empty() {
                None
            } else {
                Some(self.filter_params_max_input.clone())
            },
            filter_mem_pct_min: if self.filter_mem_pct_min_input.is_empty() {
                None
            } else {
                Some(self.filter_mem_pct_min_input.clone())
            },
            filter_mem_pct_max: if self.filter_mem_pct_max_input.is_empty() {
                None
            } else {
                Some(self.filter_mem_pct_max_input.clone())
            },
            // Preserve existing download_dir setting
            download_dir: FilterConfig::load().download_dir,
        };
        config.save();
    }

    pub fn apply_filters(&mut self) {
        self.remember_selected_model();
        // Pass 1: every filter except search and the fit filter. This is the
        // pool the trade-off front is computed over, so "best trade-offs among
        // coding models" works, and typing a search does not move the front.
        let pool: Vec<usize> = self
            .all_fits
            .iter()
            .enumerate()
            .filter(|(_, fit)| {
                // Provider filter (check primary provider and GGUF source providers)
                let matches_provider = matches_provider_filter(&fit.model, |provider| {
                    provider_selected(provider, &self.providers, &self.selected_providers)
                });
                let use_case_idx = self.use_cases.iter().position(|uc| *uc == fit.use_case);
                let matches_use_case = use_case_idx
                    .map(|idx| self.selected_use_cases[idx])
                    .unwrap_or(true);

                // Hide MLX-only models on non-Apple Silicon systems
                let is_apple_silicon = self.specs.backend
                    == llmfit_core::hardware::GpuBackend::Metal
                    && self.specs.unified_memory;
                if fit.model.is_mlx_only() && !is_apple_silicon {
                    return false;
                }

                // Availability filter
                let matches_availability = match self.availability_filter {
                    AvailabilityFilter::All => true,
                    AvailabilityFilter::HasGguf => !fit.model.gguf_sources.is_empty(),
                    AvailabilityFilter::Installed => fit.installed,
                    AvailabilityFilter::Starred => self.stars.contains(&fit.model.name),
                };

                let matches_uncensored = self.uncensored_filter.matches(&fit.model.name);

                // Capability filter
                let matches_capability = {
                    let all_selected = self.selected_capabilities.iter().all(|&s| s);
                    if all_selected {
                        true
                    } else {
                        self.capabilities
                            .iter()
                            .zip(self.selected_capabilities.iter())
                            .filter(|(_, sel)| **sel)
                            .any(|(cap, _)| fit.model.capabilities.contains(cap))
                    }
                };

                // Quant filter
                let matches_quant = {
                    let all_selected = self.selected_quants.iter().all(|&s| s);
                    if all_selected {
                        true
                    } else {
                        self.quants
                            .iter()
                            .zip(self.selected_quants.iter())
                            .any(|(q, &sel)| sel && *q == fit.best_quant)
                    }
                };

                // RunMode filter
                let matches_run_mode = {
                    let all_selected = self.selected_run_modes.iter().all(|&s| s);
                    if all_selected {
                        true
                    } else {
                        let mode_text = fit.run_mode_text();
                        self.run_modes
                            .iter()
                            .zip(self.selected_run_modes.iter())
                            .any(|(m, &sel)| sel && *m == mode_text)
                    }
                };

                // Params bucket filter
                let matches_params_bucket = {
                    let all_selected = self.selected_params_buckets.iter().all(|&s| s);
                    if all_selected {
                        true
                    } else {
                        let params = fit.model.params_b();
                        let bucket_idx = if params < 3.0 {
                            0
                        } else if params < 7.0 {
                            1
                        } else if params < 14.0 {
                            2
                        } else if params < 30.0 {
                            3
                        } else if params < 70.0 {
                            4
                        } else {
                            5
                        };
                        self.selected_params_buckets
                            .get(bucket_idx)
                            .copied()
                            .unwrap_or(true)
                    }
                };

                let matches_tp = self.tp_filter.matches(&fit.model);

                // License filter
                let matches_license = {
                    let all_selected = self.selected_licenses.iter().all(|&s| s);
                    if all_selected || self.licenses.is_empty() {
                        true
                    } else {
                        let model_lic = fit.model.license.as_deref().unwrap_or("Unknown");
                        self.licenses
                            .iter()
                            .zip(self.selected_licenses.iter())
                            .any(|(l, &sel)| sel && l == model_lic)
                    }
                };

                // Runtime filter — match by compatibility, not assigned runtime
                let matches_runtime = {
                    let all_selected = self.selected_runtimes.iter().all(|&s| s);
                    if all_selected {
                        true
                    } else {
                        let is_apple_silicon = self.specs.backend
                            == llmfit_core::hardware::GpuBackend::Metal
                            && self.specs.unified_memory;
                        // Determine which runtimes this model is compatible with
                        let compat_llamacpp =
                            !fit.model.is_mlx_only() && !fit.model.is_prequantized();
                        let compat_mlx = is_apple_silicon
                            && (fit.model.is_mlx_model()
                                || (!fit.model.is_prequantized()
                                    && !fit.model.gguf_sources.is_empty()));
                        let compat_vllm = fit.model.is_prequantized();
                        // Check if any selected runtime matches
                        self.runtimes
                            .iter()
                            .zip(self.selected_runtimes.iter())
                            .any(|(r, &sel)| {
                                sel && match r.as_str() {
                                    "llama.cpp" => compat_llamacpp,
                                    "MLX" => compat_mlx,
                                    "vLLM" => compat_vllm,
                                    _ => false,
                                }
                            })
                    }
                };

                // Params range filter
                let matches_params_range = {
                    let params_b = fit.model.params_b();
                    let min_ok = self.filter_params_min_input.is_empty()
                        || params_b >= self.filter_params_min_input.parse::<f64>().unwrap_or(0.0);
                    let max_ok = self.filter_params_max_input.is_empty()
                        || params_b
                            <= self
                                .filter_params_max_input
                                .parse::<f64>()
                                .unwrap_or(f64::MAX);
                    min_ok && max_ok
                };

                // Memory % range filter
                let matches_mem_range = {
                    let mem_pct = fit.utilization_pct;
                    let min_ok = self.filter_mem_pct_min_input.is_empty()
                        || mem_pct >= self.filter_mem_pct_min_input.parse::<f64>().unwrap_or(0.0);
                    let max_ok = self.filter_mem_pct_max_input.is_empty()
                        || mem_pct
                            <= self
                                .filter_mem_pct_max_input
                                .parse::<f64>()
                                .unwrap_or(f64::MAX);
                    min_ok && max_ok
                };

                matches_provider
                    && matches_use_case
                    && matches_availability
                    && matches_uncensored
                    && matches_capability
                    && matches_quant
                    && matches_run_mode
                    && matches_params_bucket
                    && matches_tp
                    && matches_license
                    && matches_runtime
                    && matches_params_range
                    && matches_mem_range
            })
            .map(|(i, _)| i)
            .collect();

        // Pass 2: the trade-off front over the pool, indexed by all_fits.
        let pool_fits: Vec<&ModelFit> = pool.iter().map(|&i| &self.all_fits[i]).collect();
        let mut tradeoffs = vec![Tradeoff::NotRunnable; self.all_fits.len()];
        for (k, t) in tradeoff_front(&pool_fits).into_iter().enumerate() {
            tradeoffs[pool[k]] = match t {
                Tradeoff::BeatenBy(j) => Tradeoff::BeatenBy(pool[j]),
                other => other,
            };
        }
        self.tradeoffs = tradeoffs;
        self.filter_pool = pool;

        self.apply_search_and_fit_filter();
    }

    /// Pass 3 of [`Self::apply_filters`]: search and the fit filter, over the
    /// pool and trade-off standings the last full pass left. Neither input
    /// changes the pool, so a keystroke in search or a press of `f` skips
    /// recomputing the trade-off front.
    pub fn apply_search_and_fit_filter(&mut self) {
        // The cached pool indexes all_fits; if all_fits changed without a
        // full pass, rebuild everything rather than read stale indices.
        if self.tradeoffs.len() != self.all_fits.len() {
            self.apply_filters();
            return;
        }
        self.remember_selected_model();
        let query = self.search_query.to_lowercase();
        // Split query into space-separated terms for fuzzy matching
        let terms: Vec<&str> = query.split_whitespace().collect();

        let term_matches_model = |term: &str, fit: &ModelFit| -> bool {
            if fit.model.name.to_lowercase().contains(term) {
                return true;
            }
            if fit.model.provider.to_lowercase().contains(term) {
                return true;
            }
            if fit.model.parameter_count.to_lowercase().contains(term) {
                return true;
            }
            if fit.model.use_case.to_lowercase().contains(term) {
                return true;
            }
            if fit.use_case.label().to_lowercase().contains(term) {
                return true;
            }
            if fit
                .model
                .capabilities
                .iter()
                .any(|c| c.label().to_lowercase().contains(term))
            {
                return true;
            }
            if let Some(lic) = &fit.model.license {
                if lic.to_lowercase().contains(term) {
                    return true;
                }
            }
            fit.model.gguf_sources.iter().any(|gs| {
                gs.repo.to_lowercase().contains(term) || gs.provider.to_lowercase().contains(term)
            })
        };

        self.filtered_fits = self
            .filter_pool
            .iter()
            .copied()
            .filter(|&i| {
                let fit = &self.all_fits[i];
                // Search filter: all terms must match (fuzzy/AND logic)
                let matches_search =
                    terms.is_empty() || terms.iter().all(|term| term_matches_model(term, fit));
                let matches_fit = match self.fit_filter {
                    FitFilter::All => true,
                    FitFilter::Perfect => fit.fit_level == FitLevel::Perfect,
                    FitFilter::Good => fit.fit_level == FitLevel::Good,
                    FitFilter::Marginal => fit.fit_level == FitLevel::Marginal,
                    FitFilter::TooTight => fit.fit_level == FitLevel::TooTight,
                    FitFilter::TurboQuantFit => fit.fits_with_turboquant,
                    FitFilter::Runnable => fit.fit_level != FitLevel::TooTight,
                    FitFilter::Tradeoffs => self.tradeoffs[i] == Tradeoff::Front,
                };
                matches_search && matches_fit
            })
            .collect();

        self.table_follow_selection = true;
        self.last_model_click = None;
        self.clamp_selected_row();
        self.maybe_empty_starred_status();
        self.enqueue_capability_probes_for_visible(24);
    }

    fn remember_selected_model(&mut self) {
        if let Some(&idx) = self.filtered_fits.get(self.selected_row)
            && idx < self.all_fits.len()
        {
            self.last_selected_model = Some(self.all_fits[idx].model.name.clone());
        }
    }

    fn clamp_selected_row(&mut self) {
        if self.filtered_fits.is_empty() {
            self.selected_row = 0;
        } else if self.selected_row >= self.filtered_fits.len() {
            self.selected_row = self.filtered_fits.len() - 1;
        }
        self.remember_selected_model();
    }

    fn maybe_empty_starred_status(&mut self) {
        if self.availability_filter == AvailabilityFilter::Starred && self.stars.is_empty() {
            self.pull_status =
                Some("No starred models. Press w to star the selected row.".to_string());
        }
    }

    fn star_target_fit_idx(&self) -> Option<usize> {
        if let Some(&idx) = self.filtered_fits.get(self.selected_row)
            && idx < self.all_fits.len()
        {
            return Some(idx);
        }
        if let Some(name) = &self.last_selected_model
            && let Some(idx) = self.all_fits.iter().position(|f| f.model.name == *name)
        {
            return Some(idx);
        }
        if self.all_fits.is_empty() {
            None
        } else {
            Some(0)
        }
    }

    /// Star or unstar the selected model. When the Starred filter has emptied
    /// the table, the last selected model (or row 0) is used so `w` never
    /// panics.
    pub fn toggle_star_selected(&mut self) {
        let Some(idx) = self.star_target_fit_idx() else {
            self.pull_status = Some("No model selected".to_string());
            return;
        };
        let name = self.all_fits[idx].model.name.clone();
        let starred = self.stars.toggle(&name);
        if let Err(e) = self.persist_stars() {
            // Keep the session in line with disk so a failed write is not
            // shown as a successful star.
            let _ = self.stars.toggle(&name);
            self.pull_status = Some(format!("Could not save stars: {e}"));
            return;
        }
        if self.availability_filter == AvailabilityFilter::Starred {
            self.apply_filters();
        }
        let n = self.stars.len();
        self.pull_status = Some(if starred {
            format!("Starred '{name}' ({n}). Press a for the Starred filter.")
        } else {
            format!("Unstarred '{name}' ({n}).")
        });
    }

    fn persist_stars(&self) -> std::io::Result<()> {
        #[cfg(test)]
        if let Some(path) = &self.stars_save_path {
            return self.stars.save_to(path);
        }
        if self.persist_user_state {
            self.stars.save()
        } else {
            Ok(())
        }
    }

    pub fn selected_fit(&self) -> Option<&ModelFit> {
        self.filtered_fits
            .get(self.selected_row)
            .map(|&idx| &self.all_fits[idx])
    }

    pub fn move_up(&mut self) {
        self.table_follow_selection = true;
        self.confirm_download = false;
        if self.selected_row > 0 {
            self.selected_row -= 1;
        }
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn move_down(&mut self) {
        self.table_follow_selection = true;
        self.confirm_download = false;
        if !self.filtered_fits.is_empty() && self.selected_row < self.filtered_fits.len() - 1 {
            self.selected_row += 1;
        }
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn page_up(&mut self) {
        self.table_follow_selection = true;
        self.confirm_download = false;
        self.selected_row = self.selected_row.saturating_sub(10);
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn page_down(&mut self) {
        self.table_follow_selection = true;
        self.confirm_download = false;
        if !self.filtered_fits.is_empty() {
            self.selected_row = (self.selected_row + 10).min(self.filtered_fits.len() - 1);
        }
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn half_page_up(&mut self) {
        self.table_follow_selection = true;
        self.selected_row = self.selected_row.saturating_sub(5);
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn half_page_down(&mut self) {
        self.table_follow_selection = true;
        if !self.filtered_fits.is_empty() {
            self.selected_row = (self.selected_row + 5).min(self.filtered_fits.len() - 1);
        }
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn cycle_top_bottom(&mut self) {
        self.table_follow_selection = true;
        if !self.filtered_fits.is_empty() && self.selected_row == self.filtered_fits.len() - 1 {
            self.selected_row = 0;
        } else {
            self.selected_row = self.filtered_fits.len().saturating_sub(1);
        }
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn cycle_fit_filter(&mut self) {
        self.fit_filter = self.fit_filter.next();
        self.apply_search_and_fit_filter();
    }

    pub fn cycle_availability_filter(&mut self) {
        self.availability_filter = self.availability_filter.next();
        self.apply_filters();
    }

    pub fn cycle_tp_filter(&mut self) {
        self.tp_filter = self.tp_filter.next();
        self.apply_filters();
    }

    /// Returns true when any filter beyond the fit-level filter is active
    /// (range filters, sub-selection popups, search, etc.).
    pub fn has_advanced_filters_active(&self) -> bool {
        let has_range = !self.filter_params_min_input.is_empty()
            || !self.filter_params_max_input.is_empty()
            || !self.filter_mem_pct_min_input.is_empty()
            || !self.filter_mem_pct_max_input.is_empty();
        let has_search = !self.search_query.is_empty();
        let has_provider_filter = !self.selected_providers.iter().all(|&s| s);
        let has_use_case_filter = !self.selected_use_cases.iter().all(|&s| s);
        let has_capability_filter = !self.selected_capabilities.iter().all(|&s| s);
        let has_quant_filter = !self.selected_quants.iter().all(|&s| s);
        let has_run_mode_filter = !self.selected_run_modes.iter().all(|&s| s);
        let has_params_bucket_filter = !self.selected_params_buckets.iter().all(|&s| s);
        let has_license_filter = !self.selected_licenses.iter().all(|&s| s);
        let has_runtime_filter = !self.selected_runtimes.iter().all(|&s| s);
        let has_uncensored_filter = self.uncensored_filter != UncensoredFilter::All;
        has_range
            || has_search
            || has_provider_filter
            || has_use_case_filter
            || has_capability_filter
            || has_quant_filter
            || has_run_mode_filter
            || has_params_bucket_filter
            || has_license_filter
            || has_runtime_filter
            || has_uncensored_filter
    }

    /// Human-readable labels for the active advanced filters from the `F`
    /// popup, e.g. `["≤2B", "mem≥50%", "uncens"]`. Empty when none is set.
    /// These constrain every fit category, so the UI shows them explicitly
    /// rather than as a cryptic marker.
    pub fn advanced_range_labels(&self) -> Vec<String> {
        fn range(min: &str, max: &str, prefix: &str, unit: &str) -> Option<String> {
            match (min.is_empty(), max.is_empty()) {
                (false, false) => Some(format!("{prefix}{min}–{max}{unit}")),
                (false, true) => Some(format!("{prefix}≥{min}{unit}")),
                (true, false) => Some(format!("{prefix}≤{max}{unit}")),
                (true, true) => None,
            }
        }
        [
            range(
                &self.filter_params_min_input,
                &self.filter_params_max_input,
                "",
                "B",
            ),
            range(
                &self.filter_mem_pct_min_input,
                &self.filter_mem_pct_max_input,
                "mem",
                "%",
            ),
            match self.uncensored_filter {
                UncensoredFilter::All => None,
                UncensoredFilter::Only => Some("uncens".to_string()),
                UncensoredFilter::Hide => Some("−uncens".to_string()),
            },
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    pub fn cycle_sort_column(&mut self) {
        self.header_sort_column = None;
        self.sort_column = self.sort_column.next();
        self.sort_ascending = false;
        self.re_sort();
    }

    pub fn cycle_theme(&mut self) {
        self.theme = self.theme.next();
        if self.persist_user_state {
            self.theme.save();
        }
    }

    pub fn enter_search(&mut self) {
        self.input_mode = InputMode::Search;
    }

    pub fn exit_search(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn search_input(&mut self, c: char) {
        self.search_query.insert(self.cursor_position, c);
        self.cursor_position += c.len_utf8();
        // Changing the query should snap the list back to the top so all
        // matches are visible regardless of the prior cursor position.
        self.selected_row = 0;
        self.apply_search_and_fit_filter();
    }

    pub fn search_backspace(&mut self) {
        if self.cursor_position > 0 {
            let prev = previous_grapheme_boundary(&self.search_query, self.cursor_position);
            self.search_query.drain(prev..self.cursor_position);
            self.cursor_position = prev;
            self.selected_row = 0;
            self.apply_search_and_fit_filter();
        }
    }

    pub fn search_delete(&mut self) {
        if self.cursor_position < self.search_query.len() {
            let next = next_grapheme_boundary(&self.search_query, self.cursor_position);
            self.search_query.drain(self.cursor_position..next);
            self.selected_row = 0;
            self.apply_search_and_fit_filter();
        }
    }

    pub fn search_cursor_left(&mut self) {
        if self.cursor_position > 0 {
            self.cursor_position =
                previous_grapheme_boundary(&self.search_query, self.cursor_position);
        }
    }

    pub fn search_cursor_right(&mut self) {
        if self.cursor_position < self.search_query.len() {
            self.cursor_position = next_grapheme_boundary(&self.search_query, self.cursor_position);
        }
    }

    pub fn clear_search(&mut self) {
        self.search_query.clear();
        self.cursor_position = 0;
        self.selected_row = 0;
        self.apply_search_and_fit_filter();
    }

    pub fn toggle_downloads(&mut self) {
        self.show_plan = false;
        self.show_compare = false;
        self.show_multi_compare = false;
        self.show_detail = false;
        self.show_benchmarks = false;
        self.show_downloads = !self.show_downloads;
        if self.show_downloads {
            self.input_mode = InputMode::DownloadManager;
            self.dm_focus = DownloadManagerFocus::History;
            self.dm_confirm_delete = false;
            self.dm_editing_dir = false;
        } else {
            self.input_mode = InputMode::Normal;
        }
    }

    pub fn close_downloads(&mut self) {
        self.show_downloads = false;
        self.dm_confirm_delete = false;
        self.dm_editing_dir = false;
        self.input_mode = InputMode::Normal;
    }

    pub fn llamacpp_models_dir(&self) -> &std::path::Path {
        self.llamacpp.models_dir()
    }

    pub fn start_editing_download_dir(&mut self) {
        self.dm_dir_input = self.llamacpp.models_dir().display().to_string();
        self.dm_dir_cursor = self.dm_dir_input.len();
        self.dm_editing_dir = true;
    }

    pub fn insert_dm_dir_char(&mut self, c: char) {
        self.dm_dir_cursor = floor_char_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        self.dm_dir_input.insert(self.dm_dir_cursor, c);
        self.dm_dir_cursor += c.len_utf8();
    }

    pub fn dm_dir_backspace(&mut self) {
        self.dm_dir_cursor = floor_char_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        if self.dm_dir_cursor > 0 {
            let prev = previous_grapheme_boundary(&self.dm_dir_input, self.dm_dir_cursor);
            self.dm_dir_input.drain(prev..self.dm_dir_cursor);
            self.dm_dir_cursor = prev;
        }
    }

    pub fn dm_dir_delete(&mut self) {
        self.dm_dir_cursor = floor_char_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        if self.dm_dir_cursor < self.dm_dir_input.len() {
            let next = next_grapheme_boundary(&self.dm_dir_input, self.dm_dir_cursor);
            self.dm_dir_input.drain(self.dm_dir_cursor..next);
        }
    }

    pub fn dm_dir_cursor_left(&mut self) {
        if self.dm_dir_cursor > 0 {
            self.dm_dir_cursor = previous_grapheme_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        }
    }

    pub fn dm_dir_cursor_right(&mut self) {
        self.dm_dir_cursor = floor_char_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        if self.dm_dir_cursor < self.dm_dir_input.len() {
            self.dm_dir_cursor = next_grapheme_boundary(&self.dm_dir_input, self.dm_dir_cursor);
        }
    }

    pub fn dm_dir_clear(&mut self) {
        self.dm_dir_input.clear();
        self.dm_dir_cursor = 0;
    }

    pub fn apply_download_dir(&mut self) {
        let path = std::path::PathBuf::from(&self.dm_dir_input);
        if let Err(e) = std::fs::create_dir_all(&path) {
            self.pull_status = Some(format!("Invalid path: {}", e));
            return;
        }
        self.llamacpp.set_models_dir(path);
        self.pull_status = Some(format!("Models dir set to: {}", self.dm_dir_input));
        // Persist via FilterConfig
        if self.persist_user_state {
            let mut saved = FilterConfig::load();
            saved.download_dir = Some(self.dm_dir_input.clone());
            saved.save();
        }
        self.refresh_installed();
    }

    fn record_download(&mut self, record: DownloadRecord) {
        if self.persist_user_state {
            self.download_history.add_record(record);
        } else {
            self.download_history.push_record(record);
        }
    }

    fn remove_download_record(&mut self, index: usize) {
        if self.persist_user_state {
            self.download_history.remove(index);
        } else {
            self.download_history.remove_record(index);
        }
    }

    /// Tag to send to Ollama's `/api/delete`: pulls use the mapped registry tag.
    fn ollama_delete_tag(model_name: &str) -> String {
        providers::ollama_pull_tag(model_name).unwrap_or_else(|| model_name.to_string())
    }

    pub fn delete_selected_download(&mut self) {
        let len = self.download_history.records.len();
        if len == 0 || self.dm_history_cursor >= len {
            return;
        }
        // History is displayed newest-first, so map display index to records index
        let actual_idx = len - 1 - self.dm_history_cursor;
        let record = &self.download_history.records[actual_idx];
        let provider_name = record.provider.clone();
        let model_name = record.model_name.clone();
        let file_path = record.file_path.clone();
        let was_error = matches!(record.result, DownloadResult::Error(_));

        // For failed downloads, just remove the history entry — there's nothing
        // on disk or in the provider to clean up.
        if was_error {
            self.pull_status = Some(format!("Removed {} from history", model_name));
            self.remove_download_record(actual_idx);
            self.clamp_dm_cursor();
            return;
        }

        // For successful downloads, attempt provider-level deletion
        let result = match provider_name.as_str() {
            "Ollama" => self
                .ollama
                .delete_model(&Self::ollama_delete_tag(&model_name)),
            "llama.cpp" => match file_path.as_deref() {
                // Newer history entries record the path that was pulled:
                // delete that file (and its sibling shards), not a name match.
                Some(path) => self
                    .llamacpp
                    .delete_model_by_path(std::path::Path::new(path)),
                // Older entries have no recorded path; fall back to the stem match.
                None => self.llamacpp.delete_model(&model_name),
            },
            _ => Err(format!("Deletion not supported for {}", provider_name)),
        };

        match result {
            Ok(()) => {
                self.pull_status = Some(format!("Deleted {}", model_name));
                self.remove_download_record(actual_idx);
                self.clamp_dm_cursor();
                self.refresh_installed();
            }
            Err(e) => {
                self.pull_status = Some(format!("Delete failed: {}", e));
            }
        }
    }

    fn clamp_dm_cursor(&mut self) {
        let len = self.download_history.records.len();
        if len == 0 {
            self.dm_history_cursor = 0;
        } else if self.dm_history_cursor >= len {
            self.dm_history_cursor = len - 1;
        }
    }

    pub fn toggle_detail(&mut self) {
        self.show_plan = false;
        self.show_compare = false;
        self.show_downloads = false;
        self.show_benchmarks = false;
        self.show_detail = !self.show_detail;
    }

    pub fn mark_selected_for_compare(&mut self) {
        let Some(model_name) = self.selected_fit().map(|fit| fit.model.name.clone()) else {
            self.pull_status = Some("No selected model to mark".to_string());
            return;
        };
        self.compare_mark_model = Some(model_name.clone());
        self.pull_status = Some(format!("Marked '{}' for compare", model_name));
    }

    pub fn clear_compare_mark(&mut self) {
        self.compare_mark_model = None;
        self.show_compare = false;
        self.pull_status = Some("Cleared compare mark".to_string());
    }

    pub fn copy_selected_model_name(&mut self) {
        let Some(fit) = self.selected_fit() else {
            self.pull_status = Some("No model selected".to_string());
            return;
        };
        let name = fit.model.name.clone();
        match arboard::Clipboard::new() {
            Ok(mut clipboard) => match clipboard.set_text(&name) {
                Ok(()) => self.pull_status = Some(format!("Copied '{}' to clipboard", name)),
                Err(e) => self.pull_status = Some(format!("Clipboard error: {}", e)),
            },
            Err(e) => self.pull_status = Some(format!("Clipboard error: {}", e)),
        }
    }

    /// Save the list as shown, with its filters and sort order, as CSV in the current directory.
    pub fn export_list(&mut self) {
        match std::env::current_dir() {
            Ok(dir) => self.export_list_to(&dir),
            Err(e) => self.pull_status = Some(format!("Export failed: {}", e)),
        }
    }

    fn export_list_to(&mut self, dir: &std::path::Path) {
        if self.filtered_fits.is_empty() {
            self.pull_status = Some("No models to export".to_string());
            return;
        }
        let fits = self.filtered_fits.iter().map(|&i| &self.all_fits[i]);
        self.pull_status = Some(match crate::csv_export::export_csv_fits(dir, fits) {
            Ok(path) => format!(
                "Exported {} models to {}",
                self.filtered_fits.len(),
                path.display()
            ),
            Err(e) => format!("Export failed: {}", e),
        });
    }

    pub fn selected_compare_pair(&self) -> Option<(&ModelFit, &ModelFit)> {
        let selected = self.selected_fit()?;
        let mark_name = self.compare_mark_model.as_deref()?;
        let marked = self.all_fits.iter().find(|f| f.model.name == mark_name)?;
        if marked.model.name == selected.model.name {
            return None;
        }
        Some((marked, selected))
    }

    pub fn toggle_compare_view(&mut self) {
        if self.show_compare {
            self.show_compare = false;
            return;
        }
        if self.compare_mark_model.is_none() {
            self.pull_status = Some("No marked model. Press m to mark one first".to_string());
            return;
        }
        if self.selected_compare_pair().is_none() {
            self.pull_status =
                Some("Select a different model than the marked one to compare".to_string());
            return;
        }
        self.show_detail = false;
        self.show_plan = false;
        self.show_downloads = false;
        self.show_benchmarks = false;
        self.show_compare = true;
    }

    pub fn open_plan_mode(&mut self) {
        let Some(&fit_idx) = self.filtered_fits.get(self.selected_row) else {
            return;
        };
        let fit = &self.all_fits[fit_idx];

        self.show_detail = false;
        self.show_compare = false;
        self.show_downloads = false;
        self.show_benchmarks = false;
        self.show_plan = true;
        self.input_mode = InputMode::Plan;
        self.plan_model_idx = Some(fit_idx);
        self.plan_field = PlanField::Context;
        self.plan_context_input = fit.model.context_length.min(8192).to_string();
        self.plan_quant_input = fit.model.quantization.clone();
        self.plan_kv_quant_input.clear();
        self.plan_target_tps_input.clear();
        self.plan_cursor_position = self.plan_context_input.len();
        self.refresh_plan_estimate();
    }

    pub fn close_plan_mode(&mut self) {
        self.show_plan = false;
        self.plan_model_idx = None;
        self.plan_estimate = None;
        self.plan_error = None;
        self.input_mode = InputMode::Normal;
    }

    // ── Benchmarks view ──────────────────────────────────────────────

    pub fn open_benchmarks(&mut self) {
        self.show_detail = false;
        self.show_compare = false;
        self.show_multi_compare = false;
        self.show_plan = false;
        self.show_downloads = false;
        self.show_benchmarks = true;
        self.input_mode = InputMode::Benchmarks;
        self.bench_cursor = 0;
        self.bench_scroll = 0;
        self.bench_search_query.clear();
        self.bench_search_active = false;

        // If the selected model is installed and a provider has it, offer to
        // benchmark it (with optional share-as-PR) before showing the board.
        if self.bench_offer_rx.is_none()
            && let Some(fit) = self.selected_fit()
            && fit.installed
        {
            let name = fit.model.name.clone();
            let providers = self.installed.installed_providers(&fit.model);
            if !providers.is_empty() {
                self.bench_offer_state = BenchOfferState::Offer;
                self.bench_offer_model = name;
                self.bench_offer_providers = providers;
                self.bench_offer_pending = if self.persist_user_state {
                    llmfit_core::share::pending_benchmarks().len()
                } else {
                    0
                };
                // Cheap offline check (env var + cached-token file) so the
                // modal can flag missing credentials before a bench starts.
                let has_token = self.persist_user_state
                    && llmfit_core::share::resolve_token_noninteractive().is_some();
                self.bench_offer_share_unavailable =
                    if has_token || llmfit_core::share::oauth_client_id().is_some() {
                        None
                    } else {
                        Some("no GitHub credentials (set GITHUB_TOKEN)".to_string())
                    };
                self.bench_offer_progress = String::new();
                self.bench_offer_auth = None;
                self.bench_offer_summary = None;
                self.bench_offer_pr_url = None;
                self.bench_offer_share_note = None;
                self.bench_offer_error = None;
                self.input_mode = InputMode::BenchOffer;
            }
        }

        // Fetch if we have no server data yet (pinned local rows don't count)
        let has_server_rows = self
            .bench_entries
            .iter()
            .any(|e| !e.id.starts_with("local:"));
        if !has_server_rows && !self.bench_loading {
            self.fetch_benchmarks();
        } else {
            // Cached board — still refresh the pinned local rows.
            self.merge_local_bench_rows();
        }
    }

    pub fn close_benchmarks(&mut self) {
        self.show_benchmarks = false;
        self.input_mode = InputMode::Normal;
        // Leaving the leaderboard drops any simulated card: the top bar goes
        // back to the detected GPU, and the cached preset rows are discarded
        // so the next open refetches for the real hardware.
        if self.bench_hw_label.take().is_some() {
            self.bench_entries.clear();
            self.bench_total = 0;
            self.bench_cursor = 0;
            self.bench_scroll = 0;
            self.bench_error = None;
            // Discard any in-flight preset fetch so its rows can't land after
            // the view has reset to the detected hardware.
            self.bench_fetch_rx = None;
            self.bench_loading = false;
        }
    }

    /// Toggle the "share with llmfit" checkbox in the bench-offer modal.
    /// A no-op when sharing is unavailable (the modal shows why).
    pub fn bench_offer_toggle_share(&mut self) {
        if self.bench_offer_share_unavailable.is_some() {
            self.bench_offer_share = false;
            return;
        }
        self.bench_offer_share = !self.bench_offer_share;
    }

    /// Dismiss the bench-offer modal and drop into the leaderboard view. A
    /// still-running worker is detached: its receiver is dropped and its sends
    /// fail silently.
    pub fn bench_offer_dismiss(&mut self) {
        self.bench_offer_rx = None;
        self.bench_offer_state = BenchOfferState::Offer;
        self.input_mode = InputMode::Benchmarks;
    }

    /// Start the bench(+share) worker for the offered model.
    pub fn bench_offer_confirm(&mut self) {
        if self.bench_offer_state != BenchOfferState::Offer {
            return;
        }
        let model_name = self.bench_offer_model.clone();
        let share = self.bench_offer_share;
        // Record and share the host, never simulated specs: neither the
        // simulation popup nor a `--profile`.
        let specs = self
            .bench_record_specs
            .clone()
            .unwrap_or_else(|| self.real_specs.clone());

        let (tx, rx) = mpsc::channel::<BenchOfferMsg>();
        self.bench_offer_rx = Some(rx);
        self.bench_offer_state = BenchOfferState::Running;
        self.bench_offer_progress = "Detecting providers...".to_string();

        thread::spawn(move || {
            bench_offer_worker(&tx, &model_name, share, &specs);
        });
    }

    /// Drain bench-offer worker messages (called every frame, non-blocking).
    pub fn tick_bench_offer(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.bench_offer_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    BenchOfferMsg::Progress(s) => {
                        // Any progress after the auth prompt means the device
                        // flow completed — stop showing the code.
                        self.bench_offer_auth = None;
                        self.bench_offer_progress = s;
                    }
                    BenchOfferMsg::AuthCode {
                        user_code,
                        verification_uri,
                    } => {
                        self.bench_offer_auth = Some((user_code, verification_uri));
                    }
                    BenchOfferMsg::Done {
                        summary,
                        pr_url,
                        share_note,
                    } => {
                        self.bench_offer_state = BenchOfferState::Done;
                        self.bench_offer_summary = Some(summary);
                        self.bench_offer_pr_url = pr_url;
                        self.bench_offer_share_note = share_note;
                        self.bench_offer_auth = None;
                        finished = true;
                    }
                    BenchOfferMsg::Error(e) => {
                        self.bench_offer_state = BenchOfferState::Error;
                        self.bench_offer_error = Some(e);
                        self.bench_offer_auth = None;
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.bench_offer_rx = None;
            // The worker stored (and possibly shared) a new local result —
            // refresh the local rows pinned to the leaderboard behind the
            // modal and the measured tok/s shown in the main table.
            self.merge_local_bench_rows();
            self.refresh_local_measured_tps();
        }
    }

    /// Re-annotate fit rows with the latest local benchmark measurements so
    /// the main table's tok/s column reflects a just-finished bench without a
    /// restart. Only upgrades rows a local run matches; community-measured
    /// values elsewhere are left alone. Estimate calibration is then
    /// recomputed (idempotently) from the updated anchors.
    pub fn refresh_local_measured_tps(&mut self) {
        // Same specs the fits were built with: under simulated hardware the
        // stored runs won't match, so simulated estimates stay untouched.
        let local_index = if self.persist_user_state {
            llmfit_core::share::LocalBenchIndex::load(&self.specs)
        } else {
            None
        };
        if let Some(idx) = local_index {
            for fit in &mut self.all_fits {
                if let Some(m) = idx.lookup(&fit.model.name, fit.serving_layout()) {
                    fit.set_measured_tps(Some(m));
                }
            }
        }
        llmfit_core::analysis::apply_local_calibration(&mut self.all_fits);
    }

    /// Rebuild the rows pinned at the top of the leaderboard: your stored
    /// runs (`local:` ids, "you (local)/(shared)") and llmfit community
    /// submissions with matching CPU and GPU (`community:` ids,
    /// "llmfit community"). Skipped while browsing a hardware preset other
    /// than this machine.
    pub fn merge_local_bench_rows(&mut self) {
        use llmfit_core::benchmarks::LeaderboardEntry;

        self.bench_entries
            .retain(|e| !e.id.starts_with("local:") && !e.id.starts_with("community:"));
        if self.bench_hw_label.is_some() {
            return;
        }

        let stores = if self.persist_user_state {
            [
                ("you (local)", llmfit_core::share::pending_benchmarks()),
                ("you (shared)", llmfit_core::share::shared_benchmarks()),
            ]
        } else {
            [("you (local)", Vec::new()), ("you (shared)", Vec::new())]
        };
        let mut local = local_pinned_rows(&stores, self.specs.cluster_mode);

        // Embedded community submissions with matching CPU and GPU. Place them below your
        // own rows. Your shared runs also live in the embedded data, so skip
        // community entries that duplicate a local row (same model + tok/s).
        let is_dup = |model: &str, tps: f64, rows: &[LeaderboardEntry]| {
            rows.iter()
                .any(|e| e.hf_id() == model && e.tok_s_out.is_some_and(|t| (t - tps).abs() < 0.005))
        };
        let community = llmfit_core::benchmarks::community_results_for_specs(&self.specs);
        for (i, r) in community.iter().enumerate() {
            if is_dup(&r.model, r.avg_tps, &local) {
                continue;
            }
            local.push(pinned_row(
                format!("community:{i}"),
                "llmfit community",
                &r.model,
                &r.label,
                Some(r.avg_tps),
                r.ttft_ms,
            ));
        }

        if local.is_empty() {
            return;
        }
        local.append(&mut self.bench_entries);
        self.bench_entries = local;
        let visible = self.bench_visible_indices().len();
        if self.bench_cursor >= visible {
            self.bench_cursor = visible.saturating_sub(1);
        }
    }

    pub fn fetch_benchmarks(&mut self) {
        self.bench_loading = true;
        self.bench_error = None;

        let specs = self.specs.clone();
        let key = self.bench_api_key.clone();
        let (tx, rx) = mpsc::channel();
        self.bench_fetch_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(llmfit_core::benchmarks::fetch_leaderboard(
                &specs,
                key.as_deref(),
                100,
            ));
        });
    }

    /// Drain the in-flight leaderboard fetch. Called every event tick; a no-op
    /// while the worker is still running or when no fetch is active.
    pub fn tick_bench_fetch(&mut self) {
        let Some(rx) = &self.bench_fetch_rx else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.bench_fetch_rx = None;
                self.bench_loading = false;
                return;
            }
        };
        self.bench_fetch_rx = None;
        self.bench_loading = false;
        match result {
            Ok(resp) => {
                self.bench_total = resp.total;
                self.bench_entries = resp.rows;
            }
            Err(_) => {
                // API failed — try embedded cache fallback for whichever view
                // is current (simulated preset or detected hardware).
                let cached = match &self.bench_hw_label {
                    Some(label) => llmfit_core::benchmarks::cached_leaderboard_for_preset(label),
                    None => self.find_cached_for_specs(),
                };
                if let Some(cached) = cached {
                    self.bench_total = cached.total;
                    self.bench_entries = cached.rows;
                    self.bench_error = Some("Using cached data (API unreachable)".to_string());
                } else {
                    self.bench_error =
                        Some("API unreachable and no cached data for this hardware".to_string());
                }
            }
        }
        // Local results render even when the API is unreachable.
        self.merge_local_bench_rows();
    }

    pub fn bench_move_up(&mut self) {
        if self.bench_cursor > 0 {
            self.bench_cursor -= 1;
        }
    }

    pub fn bench_move_down(&mut self) {
        let visible = self.bench_visible_indices().len();
        if visible > 0 && self.bench_cursor < visible - 1 {
            self.bench_cursor += 1;
        }
    }

    /// Indices into `bench_entries` that match the `/` search. Same semantics
    /// as the main table search: space-separated terms, all must appear
    /// (case-insensitive) somewhere in the row's searchable text.
    pub fn bench_visible_indices(&self) -> Vec<usize> {
        let query = self.bench_search_query.to_lowercase();
        let terms: Vec<&str> = query.split_whitespace().collect();
        self.bench_entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                if terms.is_empty() {
                    return true;
                }
                let haystack = format!(
                    "{} {} {} {}",
                    e.hf_id().to_lowercase(),
                    e.engine_name().to_lowercase(),
                    e.quantization().to_lowercase(),
                    e.username().to_lowercase(),
                );
                terms.iter().all(|t| haystack.contains(t))
            })
            .map(|(i, _)| i)
            .collect()
    }

    pub fn bench_search_start(&mut self) {
        self.bench_search_active = true;
    }

    /// Accept the current query and return to list navigation; the filter
    /// stays applied until cleared with Esc or the view is reopened.
    pub fn bench_search_accept(&mut self) {
        self.bench_search_active = false;
    }

    pub fn bench_search_clear(&mut self) {
        self.bench_search_active = false;
        self.bench_search_query.clear();
        self.bench_cursor = 0;
        self.bench_scroll = 0;
    }

    pub fn bench_search_input(&mut self, c: char) {
        if c.is_ascii_graphic() || c == ' ' {
            self.bench_search_query.push(c);
            self.bench_cursor = 0;
            self.bench_scroll = 0;
        }
    }

    pub fn bench_search_backspace(&mut self) {
        self.bench_search_query.pop();
        self.bench_cursor = 0;
        self.bench_scroll = 0;
    }

    pub fn bench_refresh(&mut self) {
        self.bench_entries.clear();
        self.bench_error = None;
        self.fetch_benchmarks();
    }

    // ── Cluster plan view (`K`) ─────────────────────────────────────────────

    /// Load the saved `cluster.toml`. `Ok(None)` and `Err` both clear the
    /// config and set `cluster_plan_error`; the view still opens either way
    /// so the message is visible rather than a silent empty screen. Without
    /// persisted user state (unit tests), no cluster is configured.
    fn load_cluster_plan_config(&mut self) {
        let loaded = if self.persist_user_state {
            llmfit_core::cluster::ClusterConfig::load()
        } else {
            Ok(None)
        };
        match loaded {
            Ok(Some(cfg)) => {
                self.cluster_plan_config = Some(cfg);
                self.cluster_plan_error = None;
            }
            Ok(None) => {
                self.cluster_plan_config = None;
                self.cluster_plan_error = Some(
                    "No cluster configured. Run `llmfit cluster init` to set one up, then press r to refresh."
                        .to_string(),
                );
            }
            Err(e) => {
                self.cluster_plan_config = None;
                self.cluster_plan_error = Some(format!("Invalid cluster config: {e}"));
            }
        }
    }

    /// Re-rank `cluster_plan_family` against the loaded cluster config.
    /// Clears the ranking (without an error) when there is no cluster or no
    /// family typed yet — those are blank states the view renders as such,
    /// not failures.
    fn recompute_cluster_plan(&mut self) {
        self.cluster_plan_lift_single_model_options();
        self.cluster_plan_variants.clear();
        self.cluster_plan_packings.clear();
        self.cluster_plan_placement = None;
        self.cluster_plan_cursor = 0;
        self.cluster_plan_planned = None;
        let Some(saved) = self.cluster_plan_config.clone() else {
            return; // cluster_plan_error already set by load_cluster_plan_config
        };
        // The pool to plan against: the whole saved cluster, or its first N
        // GPU nodes, the same way `cluster plan --nodes N` does it.
        let planned = match self.cluster_plan_nodes {
            None => saved.clone(),
            Some(n) => match saved.first_gpu_nodes(n) {
                Some(sub) => sub,
                None => {
                    self.cluster_plan_error = Some(format!(
                        "The saved cluster has {} GPU-bearing node{}, not {n}.",
                        saved.gpu_node_count(),
                        if saved.gpu_node_count() == 1 { "" } else { "s" }
                    ));
                    return;
                }
            },
        };
        self.cluster_plan_planned = Some(planned.clone());
        self.cluster_plan_error = None;
        if self.cluster_plan_family.trim().is_empty() {
            return;
        }
        // The checks `--cluster` and `cluster plan` make: a pool that mixes
        // backends or has no VRAM figure cannot be planned.
        let backends = planned.conflicting_backends();
        if !backends.is_empty() {
            self.cluster_plan_error = Some(format!(
                "The cluster's GPU nodes name different backends ({}); tensor parallelism cannot span them. Use one backend in cluster.toml, then press r.",
                backends.join(", ")
            ));
            return;
        }
        let unset_vram = match self.cluster_plan_gpu_memory_gb {
            Some(_) => 0,
            None => planned.zero_vram_gpu_nodes().len(),
        };
        if unset_vram > 0 {
            self.cluster_plan_error = Some(format!(
                "{unset_vram} GPU node{} in cluster.toml {} no gpu_vram_gb, so nothing can be sized. Set it per node and press r, or start llmfit with --memory <per-GPU VRAM>.",
                if unset_vram == 1 { "" } else { "s" },
                if unset_vram == 1 { "has" } else { "have" }
            ));
            return;
        }
        let mut specs = planned.to_system_specs();
        if let Some(gb) = self.cluster_plan_gpu_memory_gb {
            specs = specs.with_gpu_memory_override(gb);
        }
        if !matches!(
            specs.backend,
            llmfit_core::hardware::GpuBackend::Cuda | llmfit_core::hardware::GpuBackend::Rocm
        ) || !specs.has_gpu
        {
            self.cluster_plan_error = Some(
                "The saved cluster needs NVIDIA (CUDA) or AMD (ROCm) GPU nodes to rank vLLM variants."
                    .to_string(),
            );
            return;
        }
        // Same calls as `run_cluster_plan`: `--context` both caps the fit and
        // narrows the ladder to that one length.
        let contexts: Vec<u32> = match self.cluster_plan_context {
            Some(c) => vec![c],
            None => llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.to_vec(),
        };
        let persist_user_state = self.persist_user_state;
        let db = self
            .cluster_plan_db
            .get_or_insert_with(|| Self::model_database(persist_user_state));
        // The page's context setting, capped by the launch `--max-context`
        // as `cluster plan` caps `--context`.
        let fit_context = match (self.cluster_plan_context, self.context_limit) {
            (Some(c), Some(cap)) => Some(c.min(cap)),
            (c, cap) => c.or(cap),
        };
        if (self.cluster_plan_replicas || self.cluster_plan_family.contains('+'))
            && !planned.duplicate_gpu_hostnames().is_empty()
        {
            self.cluster_plan_error = Some(format!(
                "More than one GPU node in cluster.toml is named {}, so a placement could not say which node a GPU is on. Give each node its own hostname, then press r.",
                planned.duplicate_gpu_hostnames().join(", ")
            ));
            return;
        }
        // Several models joined by `+`: `cluster place`, one row per model.
        if self.cluster_plan_family.contains('+') {
            use llmfit_core::family::{WorkloadError, WorkloadSpec};
            let mut workloads = Vec::new();
            for part in self.cluster_plan_family.split('+') {
                match WorkloadSpec::parse(part) {
                    Ok(spec) => workloads.push(spec),
                    Err(why) => {
                        self.cluster_plan_error = Some(format!(
                            "'{}': {why}. Write each model as FAMILY[,precision=8bit][,tp=N][,replicas=N|max], joined by +.",
                            part.trim()
                        ));
                        return;
                    }
                }
            }
            let memory = self.cluster_plan_gpu_memory_gb;
            match llmfit_core::family::place_workloads(
                db.get_all_models(),
                &planned,
                &|pool| {
                    let specs = pool.to_system_specs();
                    match memory {
                        Some(gb) => specs.with_gpu_memory_override(gb),
                        None => specs,
                    }
                },
                fit_context,
                self.cluster_plan_min_fit,
                &contexts,
                self.cluster_plan_kv,
                &workloads,
            ) {
                Ok(plan) => {
                    self.cluster_plan_variants =
                        plan.workloads.into_iter().map(|w| w.variant).collect();
                    self.cluster_plan_placement = Some(plan.packing);
                }
                Err((index, error)) => {
                    let family = workloads[index].family.trim();
                    self.cluster_plan_error = Some(match error {
                        WorkloadError::Ambiguous(names) => format!(
                            "'{family}' names several different models. Name one, for example: {}.",
                            names.join(", ")
                        ),
                        WorkloadError::NotFound(close) if close.is_empty() => {
                            format!("No catalog model is named '{family}'.")
                        }
                        WorkloadError::NotFound(close) => format!(
                            "No catalog model is named '{family}'. Close names: {}.",
                            close.join(", ")
                        ),
                        WorkloadError::NoNodeLocalVariant => format!(
                            "No {family} variant runs on a single node of this pool, and placing several models keeps every replica on one node. Try another precision or tp=."
                        ),
                    });
                }
            }
            return;
        }
        let plan = if self.cluster_plan_replicas {
            // `cluster plan --replicas max [--tp N]`: each variant sized for
            // one replica's GPUs, then packed onto the nodes.
            let memory = self.cluster_plan_gpu_memory_gb;
            let layout = llmfit_core::family::plan_family_layout(
                db.get_all_models(),
                &self.cluster_plan_family,
                &planned,
                &|pool| {
                    let specs = pool.to_system_specs();
                    match memory {
                        Some(gb) => specs.with_gpu_memory_override(gb),
                        None => specs,
                    }
                },
                fit_context,
                self.cluster_plan_min_fit,
                self.cluster_plan_precision,
                &contexts,
                self.cluster_plan_kv,
                llmfit_core::family::LayoutRequest {
                    tp: self.cluster_plan_tp,
                    pp: None,
                    replicas: llmfit_core::placement::ReplicaRequest::Max,
                },
            );
            let mut variants = Vec::new();
            for v in layout.variants {
                variants.push(v.variant);
                self.cluster_plan_packings.push((v.packing, v.narrower));
            }
            llmfit_core::family::ClusterPlan {
                selection_reference: layout.selection_reference,
                variants,
                analysed: layout.analysed,
                skipped: layout.skipped,
                suggestions: layout.suggestions,
                ambiguous: layout.ambiguous,
            }
        } else {
            llmfit_core::family::plan_family(
                db.get_all_models(),
                &self.cluster_plan_family,
                &specs,
                fit_context,
                self.cluster_plan_min_fit,
                self.cluster_plan_precision,
                &contexts,
                self.cluster_plan_kv,
            )
        };
        self.cluster_plan_error = if !plan.ambiguous.is_empty() {
            Some(format!(
                "'{}' names several different models, so there is no one family to rank. Name one, for example: {}.",
                self.cluster_plan_family.trim(),
                plan.ambiguous.join(", ")
            ))
        } else if plan.variants.is_empty() && plan.analysed > 0 && self.cluster_plan_replicas {
            // The family matched, but no variant runs as a replica.
            Some(match self.cluster_plan_tp {
                Some(tp) => format!(
                    "No {} variant runs as a TP={tp} replica on this pool: the split is not one vLLM accepts for the model, the pool cannot supply the GPUs, or {tp} GPU{} do not hold it. Press t for another size or m for one copy.",
                    self.cluster_plan_family.trim(),
                    if tp == 1 { "" } else { "s" }
                ),
                None => format!(
                    "No {} variant fits on a single node of this pool, so there is no node-local replica to place. Press t to state a wider group (it will span nodes) or m for one copy over the pool.",
                    self.cluster_plan_family.trim()
                ),
            })
        } else if plan.variants.is_empty() && plan.analysed > 0 {
            // The family matched, but nothing survives the settings.
            Some(format!(
                "No {} variant fits this pool with these settings. Try another precision, a lower min fit, or more nodes.",
                self.cluster_plan_family.trim()
            ))
        } else if plan.variants.is_empty() && !plan.skipped.is_empty() {
            // The name matched, but vLLM serves none of the repos.
            let count = |reason| plan.skipped.iter().filter(|(_, r)| *r == reason).count();
            let mut left_out = Vec::new();
            for reason in llmfit_core::family::SkipReason::ALL {
                let n = count(reason);
                if n > 0 {
                    left_out.push(format!("{n} {}", reason.label()));
                }
            }
            Some(format!(
                "The catalog has no vLLM-servable {} repo. Left out: {}.",
                self.cluster_plan_family.trim(),
                left_out.join("; ")
            ))
        } else if plan.variants.is_empty() {
            Some(if plan.suggestions.is_empty() {
                format!(
                    "No catalog model is named '{}'.",
                    self.cluster_plan_family.trim()
                )
            } else {
                format!(
                    "No catalog model is named '{}'. Close names: {}.",
                    self.cluster_plan_family.trim(),
                    plan.suggestions.join(", ")
                )
            })
        } else {
            None
        };
        self.cluster_plan_variants = plan.variants;
    }

    pub fn open_cluster_plan(&mut self) {
        self.show_detail = false;
        self.show_compare = false;
        self.show_multi_compare = false;
        self.show_plan = false;
        self.show_downloads = false;
        self.show_benchmarks = false;
        self.close_bench();
        self.show_cluster_plan = true;
        self.input_mode = InputMode::ClusterPlan;
        self.cluster_plan_family_active = false;
        self.load_cluster_plan_config();
        self.recompute_cluster_plan();
    }

    pub fn close_cluster_plan(&mut self) {
        self.show_cluster_plan = false;
        self.input_mode = InputMode::Normal;
    }

    /// `r`: reload `cluster.toml` from disk and re-rank. A fast local file
    /// read, not a background kubectl re-invocation — `cluster.toml` does
    /// not record which kubeconfig/context produced it, so re-running
    /// discovery from inside the TUI isn't possible yet; re-run `llmfit
    /// cluster init` in another terminal, then press `r` here to pick it up.
    pub fn refresh_cluster_plan(&mut self) {
        self.load_cluster_plan_config();
        self.recompute_cluster_plan();
    }

    pub fn cluster_plan_move_up(&mut self) {
        if self.cluster_plan_cursor > 0 {
            self.cluster_plan_cursor -= 1;
        }
    }

    pub fn cluster_plan_move_down(&mut self) {
        if self.cluster_plan_cursor + 1 < self.cluster_plan_row_count() {
            self.cluster_plan_cursor += 1;
        }
    }

    /// `/`: edit the model text, with a list of matching catalog families.
    pub fn cluster_plan_family_start(&mut self) {
        self.cluster_plan_family_before = self.cluster_plan_family.clone();
        self.cluster_plan_family_active = true;
        self.cluster_plan_focus = ClusterPlanField::Models;
        if self.cluster_plan_names.is_empty() {
            let persist_user_state = self.persist_user_state;
            let db = self
                .cluster_plan_db
                .get_or_insert_with(|| Self::model_database(persist_user_state));
            self.cluster_plan_names = llmfit_core::family::FamilyIndex::new(db.get_all_models());
        }
        self.cluster_plan_refresh_suggestions();
    }

    /// `a`: add another model beside the ones already planned, to share the
    /// same GPUs. The first model keeps the page's precision and replica
    /// settings by having them written into its text.
    pub fn cluster_plan_add_model(&mut self) {
        let before = self.cluster_plan_family.clone();
        if before.trim().is_empty() {
            self.cluster_plan_family_start();
            return;
        }
        if !self.cluster_plan_is_several()
            && let Ok(mut spec) = llmfit_core::family::WorkloadSpec::parse(&before)
        {
            spec.precision = spec.precision.or(self.cluster_plan_precision);
            if self.cluster_plan_replicas {
                spec.tp = spec.tp.or(self.cluster_plan_tp);
                if !before.contains("replicas=") {
                    spec.replicas = llmfit_core::placement::ReplicaRequest::Max;
                }
            }
            self.cluster_plan_family = spec.to_text();
        }
        self.cluster_plan_family.push_str(" + ");
        self.cluster_plan_family_start();
        self.cluster_plan_family_before = before;
    }

    /// `x`: take the selected model out. With one model, clear it.
    pub fn cluster_plan_remove_model(&mut self) {
        let mut parts = self.cluster_plan_parts();
        if parts.len() <= 1 {
            self.cluster_plan_family_clear();
            return;
        }
        let index = self.cluster_plan_cursor.min(parts.len() - 1);
        parts.remove(index);
        self.cluster_plan_family = parts.join(" + ");
        // Back to one model: the page's settings become that model's own.
        if let [only] = parts.as_slice()
            && let Ok(spec) = llmfit_core::family::WorkloadSpec::parse(only)
        {
            self.cluster_plan_apply_single_model(spec);
        }
        self.recompute_cluster_plan_keeping_cursor();
    }

    /// Enter: take the highlighted suggestion, if any, and plan.
    pub fn cluster_plan_family_accept(&mut self) {
        self.cluster_plan_family_complete();
        self.cluster_plan_family_active = false;
        self.cluster_plan_suggestions.clear();
        self.cluster_plan_suggestion = None;
        // A model left unfinished after a `+` is dropped.
        let parts = self.cluster_plan_parts();
        self.cluster_plan_family = parts.join(" + ");
        self.recompute_cluster_plan();
        // Several models: land on the one just typed, the last.
        if self.cluster_plan_is_several() {
            self.cluster_plan_cursor = parts.len().saturating_sub(1);
        }
    }

    /// Esc: leave the edit and put back the text from before it.
    pub fn cluster_plan_family_cancel(&mut self) {
        self.cluster_plan_family_active = false;
        self.cluster_plan_suggestions.clear();
        self.cluster_plan_suggestion = None;
        self.cluster_plan_family = std::mem::take(&mut self.cluster_plan_family_before);
    }

    /// `X`: clear every model.
    pub fn cluster_plan_family_clear(&mut self) {
        self.cluster_plan_family_active = false;
        self.cluster_plan_suggestions.clear();
        self.cluster_plan_suggestion = None;
        self.cluster_plan_family.clear();
        self.recompute_cluster_plan();
    }

    pub fn cluster_plan_family_input(&mut self, c: char) {
        if c.is_ascii_graphic() || c == ' ' {
            self.cluster_plan_family.push(c);
            self.cluster_plan_refresh_suggestions();
        }
    }

    pub fn cluster_plan_family_backspace(&mut self) {
        self.cluster_plan_family.pop();
        self.cluster_plan_refresh_suggestions();
    }

    /// Where the model being typed starts: after the last `+`.
    fn cluster_plan_typing_start(&self) -> usize {
        self.cluster_plan_family.rfind('+').map_or(0, |i| i + 1)
    }

    /// Search the catalog for the model being typed. Once its options are
    /// being typed (after a comma) the name is settled and the list closes.
    fn cluster_plan_refresh_suggestions(&mut self) {
        let typing = &self.cluster_plan_family[self.cluster_plan_typing_start()..];
        self.cluster_plan_suggestions = if typing.contains(',') {
            Vec::new()
        } else {
            self.cluster_plan_names.search(typing, 8)
        };
        // The top match is highlighted, so Enter takes it. Text that is
        // already a catalog repo's own name (`GLM-5.3-FP8`) is kept unless
        // the user moves into the list.
        let typed_is_repo = self.cluster_plan_names.is_repo_name(typing)
            && self
                .cluster_plan_suggestions
                .first()
                .is_none_or(|top| !top.eq_ignore_ascii_case(typing.trim()));
        self.cluster_plan_suggestion = if self.cluster_plan_suggestions.is_empty() || typed_is_repo
        {
            None
        } else {
            Some(0)
        };
    }

    /// ↓ in the picker. From the typed text it enters the list.
    pub fn cluster_plan_suggestion_down(&mut self) {
        let last = self.cluster_plan_suggestions.len().saturating_sub(1);
        self.cluster_plan_suggestion = match self.cluster_plan_suggestion {
            _ if self.cluster_plan_suggestions.is_empty() => None,
            None => Some(0),
            Some(i) => Some((i + 1).min(last)),
        };
    }

    /// ↑ in the picker. Past the first suggestion it returns to the typed
    /// text, so Enter can plan a name the list does not offer.
    pub fn cluster_plan_suggestion_up(&mut self) {
        self.cluster_plan_suggestion = match self.cluster_plan_suggestion {
            None | Some(0) => None,
            Some(i) => Some(i - 1),
        };
    }

    /// Tab in the picker: write the highlighted suggestion into the text
    /// and keep editing, to add `,tp=2` or ` + ` and another model.
    pub fn cluster_plan_family_complete(&mut self) {
        let Some(name) = self
            .cluster_plan_suggestion
            .and_then(|i| self.cluster_plan_suggestions.get(i))
            .cloned()
        else {
            return;
        };
        let start = self.cluster_plan_typing_start();
        self.cluster_plan_family.truncate(start);
        if start > 0 {
            self.cluster_plan_family.push(' ');
        }
        self.cluster_plan_family.push_str(&name);
        self.cluster_plan_refresh_suggestions();
    }

    /// The picker's list and which entry is highlighted.
    pub fn cluster_plan_suggestions(&self) -> (&[String], Option<usize>) {
        (&self.cluster_plan_suggestions, self.cluster_plan_suggestion)
    }

    /// One model written with options (`GLM-5.3,precision=8bit`, typed, or
    /// left when the others were removed) is planned by the single-model
    /// view, whose settings line holds those options. Move them there and
    /// keep only the family name. A replica count above one turns replicas
    /// on; that view places as many as fit.
    fn cluster_plan_lift_single_model_options(&mut self) {
        if self.cluster_plan_is_several() || !self.cluster_plan_family.contains(',') {
            return;
        }
        let Ok(spec) = llmfit_core::family::WorkloadSpec::parse(&self.cluster_plan_family) else {
            return;
        };
        self.cluster_plan_apply_single_model(spec);
    }

    /// Make `spec` the one model the page plans. Precision, TP and replicas
    /// all come from it, defaults included, so nothing is left over from a
    /// model that was there before.
    fn cluster_plan_apply_single_model(&mut self, spec: llmfit_core::family::WorkloadSpec) {
        self.cluster_plan_precision = spec.precision;
        self.cluster_plan_tp = spec.tp;
        self.cluster_plan_replicas = spec.tp.is_some()
            || spec.replicas != llmfit_core::placement::ReplicaRequest::Exactly(1);
        self.cluster_plan_family = spec.family;
    }

    /// True when several models are typed, joined by `+`.
    pub fn cluster_plan_is_several(&self) -> bool {
        self.cluster_plan_family.contains('+')
    }

    /// Each model's text, in order, without the `+` between them.
    pub fn cluster_plan_parts(&self) -> Vec<String> {
        self.cluster_plan_family
            .split('+')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Rows the cursor can sit on: one per model when several are typed
    /// (even when they could not be placed), else one per ranked variant.
    fn cluster_plan_row_count(&self) -> usize {
        if self.cluster_plan_is_several() {
            self.cluster_plan_parts().len()
        } else {
            self.cluster_plan_variants.len()
        }
    }

    /// With several models: which one the cursor is on.
    pub fn cluster_plan_selected_model(&self) -> usize {
        self.cluster_plan_cursor
            .min(self.cluster_plan_parts().len().saturating_sub(1))
    }

    /// With several models: the selected model's own options.
    pub fn cluster_plan_selected_spec(&self) -> Option<llmfit_core::family::WorkloadSpec> {
        let parts = self.cluster_plan_parts();
        let part = parts.get(self.cluster_plan_selected_model())?;
        llmfit_core::family::WorkloadSpec::parse(part).ok()
    }

    /// With several models: change the selected model's options and plan
    /// again. Text that does not parse is left for the user to fix.
    fn cluster_plan_edit_selected_model(
        &mut self,
        edit: impl FnOnce(&mut llmfit_core::family::WorkloadSpec),
    ) {
        let index = self.cluster_plan_selected_model();
        let mut parts = self.cluster_plan_parts();
        let Some(mut spec) = parts
            .get(index)
            .and_then(|part| llmfit_core::family::WorkloadSpec::parse(part).ok())
        else {
            return;
        };
        edit(&mut spec);
        parts[index] = spec.to_text();
        self.cluster_plan_family = parts.join(" + ");
        self.recompute_cluster_plan_keeping_cursor();
    }

    /// Tab: move to the next setting.
    pub fn cluster_plan_focus_next(&mut self) {
        self.cluster_plan_focus =
            Self::step_option(&ClusterPlanField::ALL, self.cluster_plan_focus, Step::Cycle);
    }

    /// Shift-Tab: move to the previous setting.
    pub fn cluster_plan_focus_prev(&mut self) {
        let all = ClusterPlanField::ALL;
        let at = all
            .iter()
            .position(|field| *field == self.cluster_plan_focus)
            .unwrap_or(0);
        self.cluster_plan_focus = all[(at + all.len() - 1) % all.len()];
    }

    /// ←/→: lower or raise the setting Tab is on.
    pub fn cluster_plan_step_focused(&mut self, step: Step) {
        self.cluster_plan_step(self.cluster_plan_focus, step);
    }

    /// The pool the ranking was made against, for the view to render the GPU
    /// grid and totals from. With a node limit this is only those nodes.
    pub fn cluster_plan_cluster(&self) -> Option<&llmfit_core::cluster::ClusterConfig> {
        self.cluster_plan_planned.as_ref()
    }

    /// Step `current` through `options`. `Cycle` goes to the next entry and
    /// wraps; `Up` and `Down` stop at the ends. A value not in the list (a
    /// node count from before the cluster changed, say) goes to the first.
    fn step_option<T: Copy + PartialEq>(options: &[T], current: T, step: Step) -> T {
        let last = options.len() - 1;
        let index = match (options.iter().position(|o| *o == current), step) {
            (None, _) => 0,
            (Some(at), Step::Cycle) => (at + 1) % options.len(),
            (Some(at), Step::Up) => (at + 1).min(last),
            (Some(at), Step::Down) => at.saturating_sub(1),
        };
        options[index]
    }

    #[cfg(test)]
    fn next_in_cycle<T: Copy + PartialEq>(options: &[T], current: T) -> T {
        Self::step_option(options, current, Step::Cycle)
    }

    /// Re-rank after a setting changed, keeping the cursor on the same row
    /// position where the new list is long enough.
    fn recompute_cluster_plan_keeping_cursor(&mut self) {
        let cursor = self.cluster_plan_cursor;
        self.recompute_cluster_plan();
        let last = self.cluster_plan_row_count().saturating_sub(1);
        self.cluster_plan_cursor = cursor.min(last);
    }

    /// Replica group sizes on offer: automatic, then each power of two up
    /// to the pool's GPU count.
    fn cluster_plan_tp_options(&self) -> Vec<Option<u32>> {
        let gpus = self
            .cluster_plan_planned
            .as_ref()
            .or(self.cluster_plan_config.as_ref())
            .map_or(0, |cluster| cluster.total_gpu_count());
        let mut options: Vec<Option<u32>> = vec![None];
        let mut tp = 1u32;
        while tp as usize <= gpus {
            options.push(Some(tp));
            tp = tp.saturating_mul(2);
        }
        options
    }

    /// Change one setting. The letter keys pass `Step::Cycle`; the arrow
    /// keys pass `Up` or `Down`. With several models typed, layout, TP and
    /// precision belong to the selected model and are written into its text.
    pub fn cluster_plan_step(&mut self, field: ClusterPlanField, step: Step) {
        use llmfit_core::family::ServedPrecision::{EightBit, FourBit, Full};
        use llmfit_core::placement::ReplicaRequest;
        const PRECISIONS: [Option<llmfit_core::family::ServedPrecision>; 4] =
            [None, Some(Full), Some(EightBit), Some(FourBit)];
        let several = self.cluster_plan_is_several();
        match field {
            ClusterPlanField::Models => return,
            // Several models: the selected model's replica count, 1 up to
            // one per GPU, then "max" (whatever is left over).
            ClusterPlanField::Layout if several => {
                let gpus = self
                    .cluster_plan_planned
                    .as_ref()
                    .or(self.cluster_plan_config.as_ref())
                    .map_or(1, |cluster| cluster.total_gpu_count().max(1));
                let mut options: Vec<ReplicaRequest> =
                    (1..=gpus as u32).map(ReplicaRequest::Exactly).collect();
                options.push(ReplicaRequest::Max);
                // ← from "max" goes to one fewer than max placed, so the
                // first press frees a group of GPUs for another model.
                let placed = self
                    .cluster_plan_placement
                    .as_ref()
                    .and_then(|p| p.workloads.get(self.cluster_plan_selected_model()))
                    .map(|w| w.replicas.len() as u32);
                self.cluster_plan_edit_selected_model(|spec| {
                    spec.replicas = match (spec.replicas, step, placed) {
                        (ReplicaRequest::Max, Step::Down, Some(n)) => {
                            ReplicaRequest::Exactly(n.saturating_sub(1).max(1))
                        }
                        (now, _, _) => Self::step_option(&options, now, step),
                    };
                });
                return;
            }
            ClusterPlanField::Layout => {
                self.cluster_plan_replicas =
                    Self::step_option(&[false, true], self.cluster_plan_replicas, step);
            }
            ClusterPlanField::Tp if several => {
                let options = self.cluster_plan_tp_options();
                self.cluster_plan_edit_selected_model(|spec| {
                    spec.tp = Self::step_option(&options, spec.tp, step);
                });
                return;
            }
            // A TP size only means something for replicas, so the first
            // press turns them on.
            ClusterPlanField::Tp if !self.cluster_plan_replicas => {
                if step != Step::Down {
                    self.cluster_plan_replicas = true;
                }
            }
            ClusterPlanField::Tp => {
                let options = self.cluster_plan_tp_options();
                self.cluster_plan_tp = Self::step_option(&options, self.cluster_plan_tp, step);
            }
            ClusterPlanField::Precision if several => {
                self.cluster_plan_edit_selected_model(|spec| {
                    spec.precision = Self::step_option(&PRECISIONS, spec.precision, step);
                });
                return;
            }
            ClusterPlanField::Precision => {
                self.cluster_plan_precision =
                    Self::step_option(&PRECISIONS, self.cluster_plan_precision, step);
            }
            // The letter key goes all, 1, 2, … and wraps. The arrows count
            // nodes up and down between 1 and all of them.
            ClusterPlanField::Nodes => {
                let gpu_nodes = self
                    .cluster_plan_config
                    .as_ref()
                    .map_or(0, |cluster| cluster.gpu_node_count());
                if step == Step::Cycle {
                    let mut options: Vec<Option<usize>> = vec![None];
                    options.extend((1..=gpu_nodes).map(Some));
                    self.cluster_plan_nodes =
                        Self::step_option(&options, self.cluster_plan_nodes, step);
                } else if gpu_nodes > 0 {
                    let now = self.cluster_plan_nodes.unwrap_or(gpu_nodes).min(gpu_nodes);
                    let next = if step == Step::Up {
                        (now + 1).min(gpu_nodes)
                    } else {
                        now.saturating_sub(1).max(1)
                    };
                    self.cluster_plan_nodes = (next < gpu_nodes).then_some(next);
                }
            }
            ClusterPlanField::Fit => {
                use llmfit_core::fit::FitLevel::{Good, Marginal, Perfect};
                self.cluster_plan_min_fit =
                    Self::step_option(&[Perfect, Good, Marginal], self.cluster_plan_min_fit, step);
            }
            ClusterPlanField::Context => {
                const OPTIONS: [Option<u32>; 8] = [
                    None,
                    Some(4_096),
                    Some(8_192),
                    Some(16_384),
                    Some(32_768),
                    Some(65_536),
                    Some(131_072),
                    Some(262_144),
                ];
                self.cluster_plan_context =
                    Self::step_option(&OPTIONS, self.cluster_plan_context, step);
            }
            ClusterPlanField::Kv => {
                use llmfit_core::models::KvQuant::{Fp8, Fp16, Q4_0, Q8_0, TurboQuant};
                self.cluster_plan_kv = Self::step_option(
                    &[Fp16, Fp8, Q8_0, Q4_0, TurboQuant],
                    self.cluster_plan_kv,
                    step,
                );
            }
            // Users change only the footer line, so nothing is recomputed.
            ClusterPlanField::Users => {
                const OPTIONS: [Option<u32>; 8] = [
                    None,
                    Some(1),
                    Some(2),
                    Some(4),
                    Some(8),
                    Some(16),
                    Some(32),
                    Some(64),
                ];
                self.cluster_plan_users =
                    Self::step_option(&OPTIONS, self.cluster_plan_users, step);
                return;
            }
        }
        self.recompute_cluster_plan_keeping_cursor();
    }

    /// `p`: cycle the served precision (any, 16-bit, 8-bit, 4-bit).
    pub fn cluster_plan_cycle_precision(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Precision, Step::Cycle);
    }

    /// `n`: cycle the node count: every GPU node, then 1 up to the number of
    /// GPU nodes the saved cluster has.
    pub fn cluster_plan_cycle_nodes(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Nodes, Step::Cycle);
    }

    /// `f`: cycle the lowest fit level shown.
    pub fn cluster_plan_cycle_min_fit(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Fit, Step::Cycle);
    }

    /// `c`: cycle the context length: the default ladder, or one length.
    pub fn cluster_plan_cycle_context(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Context, Step::Cycle);
    }

    /// `v`: cycle the KV cache quantization, as `--kv-quant` takes it.
    pub fn cluster_plan_cycle_kv(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Kv, Step::Cycle);
    }

    /// `u`: cycle the concurrent-user count shown in the footer.
    pub fn cluster_plan_cycle_users(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Users, Step::Cycle);
    }

    /// Tests in other modules set the cluster the page plans against.
    #[cfg(test)]
    pub(crate) fn set_cluster_plan_config_for_test(
        &mut self,
        cluster: llmfit_core::cluster::ClusterConfig,
    ) {
        self.cluster_plan_config = Some(cluster);
    }

    /// Tests in other modules recompute the page without reloading the
    /// saved cluster from disk.
    #[cfg(test)]
    pub(crate) fn refresh_cluster_plan_for_test(&mut self) {
        self.recompute_cluster_plan();
    }

    /// `m`: switch between one copy over the widest split and replicas.
    pub fn cluster_plan_toggle_replicas(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Layout, Step::Cycle);
    }

    /// `t`: cycle the replicas' tensor-parallel size: automatic (the
    /// narrowest group that holds each variant on one node), then each power
    /// of two up to the pool's GPU count. Turns replicas on.
    pub fn cluster_plan_cycle_tp(&mut self) {
        self.cluster_plan_step(ClusterPlanField::Tp, Step::Cycle);
    }

    /// With replicas on: where the selected variant's replicas go, and why
    /// a narrower group was not used.
    pub fn cluster_plan_selected_packing(
        &self,
    ) -> Option<&(llmfit_core::placement::Packing, Option<String>)> {
        self.cluster_plan_packings.get(self.cluster_plan_cursor)
    }

    /// With several models typed: where they all go. Entry `i` of its
    /// `workloads` belongs to row `i` of the list.
    pub fn cluster_plan_placement(&self) -> Option<&llmfit_core::placement::MultiPacking> {
        self.cluster_plan_placement.as_ref()
    }

    /// With replicas on: every variant's placement, in ranking order.
    pub fn cluster_plan_packings(&self) -> &[(llmfit_core::placement::Packing, Option<String>)] {
        &self.cluster_plan_packings
    }

    /// The currently selected ranked variant, if any.
    pub fn cluster_plan_selected(&self) -> Option<&llmfit_core::family::PlannedVariant> {
        self.cluster_plan_variants.get(self.cluster_plan_cursor)
    }

    /// Every ranked variant, for the ranking list.
    pub fn cluster_plan_variants(&self) -> &[llmfit_core::family::PlannedVariant] {
        &self.cluster_plan_variants
    }

    /// Try to find cached benchmark data matching the user's detected hardware.
    fn find_cached_for_specs(&self) -> Option<llmfit_core::benchmarks::LeaderboardResponse> {
        let gpu_name = self.specs.gpu_name.as_deref().unwrap_or("");

        // Try each preset and see if the GPU name matches
        for preset in llmfit_core::benchmarks::HardwarePreset::all() {
            if let Some(hw_name) = preset.hardware_name
                && llmfit_core::benchmarks::gpu_matches_hardware_name(gpu_name, hw_name)
                && let Some(cached) =
                    llmfit_core::benchmarks::cached_leaderboard_for_preset(preset.label)
                && !cached.rows.is_empty()
            {
                return Some(cached);
            }
        }
        None
    }

    pub fn open_bench_hw_picker(&mut self) {
        self.bench_hw_picker_open = true;
        self.bench_hw_picker_cursor = 0;
    }

    pub fn close_bench_hw_picker(&mut self) {
        self.bench_hw_picker_open = false;
    }

    pub fn bench_hw_picker_up(&mut self) {
        if self.bench_hw_picker_cursor > 0 {
            self.bench_hw_picker_cursor -= 1;
        }
    }

    pub fn bench_hw_picker_down(&mut self) {
        let presets = llmfit_core::benchmarks::HardwarePreset::all();
        // +1 for the "My Hardware (auto)" entry at position 0
        let max = presets.len(); // last valid index = presets.len() (0..=presets.len())
        if self.bench_hw_picker_cursor < max {
            self.bench_hw_picker_cursor += 1;
        }
    }

    pub fn bench_hw_picker_select(&mut self) {
        let presets = llmfit_core::benchmarks::HardwarePreset::all();
        self.bench_hw_picker_open = false;

        if self.bench_hw_picker_cursor == 0 {
            // "My Hardware (auto)" — reset to detected hardware
            self.bench_hw_label = None;
            self.bench_entries.clear();
            self.fetch_benchmarks();
        } else {
            let preset = &presets[self.bench_hw_picker_cursor - 1];
            self.bench_hw_label = Some(preset.label.to_string());
            self.bench_entries.clear();
            self.bench_loading = true;
            self.bench_error = None;

            let key = self.bench_api_key.clone();
            let (tx, rx) = mpsc::channel();
            self.bench_fetch_rx = Some(rx);
            std::thread::spawn(move || {
                let _ = tx.send(llmfit_core::benchmarks::fetch_leaderboard_for_preset(
                    preset,
                    key.as_deref(),
                    100,
                ));
            });
        }

        self.bench_cursor = 0;
        self.bench_scroll = 0;
    }

    pub fn plan_next_field(&mut self) {
        self.plan_field = self.plan_field.next();
        self.plan_cursor_position = self.active_plan_input().len();
    }

    pub fn plan_prev_field(&mut self) {
        self.plan_field = self.plan_field.prev();
        self.plan_cursor_position = self.active_plan_input().len();
    }

    pub fn plan_cursor_left(&mut self) {
        if self.plan_cursor_position > 0 {
            self.plan_cursor_position -= 1;
        }
    }

    pub fn plan_cursor_right(&mut self) {
        let len = self.active_plan_input().len();
        if self.plan_cursor_position < len {
            self.plan_cursor_position += 1;
        }
    }

    pub fn plan_input(&mut self, c: char) {
        match self.plan_field {
            PlanField::Context => {
                if !c.is_ascii_digit() {
                    return;
                }
            }
            PlanField::Quant => {
                if !(c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                    return;
                }
            }
            PlanField::KvQuant => {
                if !(c.is_ascii_alphanumeric() || c == '_') {
                    return;
                }
            }
            PlanField::TargetTps => {
                if !(c.is_ascii_digit() || c == '.') {
                    return;
                }
                if c == '.' && self.plan_target_tps_input.contains('.') {
                    return;
                }
            }
        }

        let cursor = self.plan_cursor_position;
        let input = self.active_plan_input_mut();
        if cursor <= input.len() {
            input.insert(cursor, c);
            self.plan_cursor_position = cursor + 1;
            self.refresh_plan_estimate();
        }
    }

    pub fn plan_backspace(&mut self) {
        if self.plan_cursor_position == 0 {
            return;
        }
        let cursor = self.plan_cursor_position;
        let input = self.active_plan_input_mut();
        if cursor <= input.len() {
            input.remove(cursor - 1);
            self.plan_cursor_position = cursor - 1;
            self.refresh_plan_estimate();
        }
    }

    pub fn plan_delete(&mut self) {
        let cursor = self.plan_cursor_position;
        let input = self.active_plan_input_mut();
        if cursor < input.len() {
            input.remove(cursor);
            self.refresh_plan_estimate();
        }
    }

    pub fn plan_clear_field(&mut self) {
        self.active_plan_input_mut().clear();
        self.plan_cursor_position = 0;
        self.refresh_plan_estimate();
    }

    pub fn refresh_plan_estimate(&mut self) {
        let Some(model_idx) = self.plan_model_idx else {
            self.plan_estimate = None;
            self.plan_error = Some("No model selected for plan".to_string());
            return;
        };
        let Some(fit) = self.all_fits.get(model_idx) else {
            self.plan_estimate = None;
            self.plan_error = Some("Selected model is no longer available".to_string());
            return;
        };

        let context = match self.plan_context_input.trim().parse::<u32>() {
            Ok(v) if v > 0 => v,
            _ => {
                self.plan_estimate = None;
                self.plan_error = Some("Context must be a positive integer".to_string());
                return;
            }
        };

        let quant = if self.plan_quant_input.trim().is_empty() {
            None
        } else {
            Some(self.plan_quant_input.trim().to_string())
        };

        let target_tps = if self.plan_target_tps_input.trim().is_empty() {
            None
        } else {
            match self.plan_target_tps_input.trim().parse::<f64>() {
                Ok(v) if v > 0.0 => Some(v),
                _ => {
                    self.plan_estimate = None;
                    self.plan_error = Some("Target TPS must be a positive number".to_string());
                    return;
                }
            }
        };

        let kv_quant = if self.plan_kv_quant_input.trim().is_empty() {
            None
        } else {
            match llmfit_core::models::KvQuant::parse(self.plan_kv_quant_input.trim()) {
                Some(k) => Some(k),
                None => {
                    self.plan_estimate = None;
                    self.plan_error =
                        Some("KV quant must be one of fp16, fp8, q8_0, q4_0, tq".to_string());
                    return;
                }
            }
        };

        let request = PlanRequest {
            context,
            quant,
            target_tps,
            kv_quant,
        };

        // Pass the Advanced Config values so the plan panel and the fit table
        // agree on speed; `estimate_model_plan` would silently use defaults.
        match estimate_model_plan_with_config(&fit.model, &request, &self.specs, &self.calc_config)
        {
            Ok(plan) => {
                self.plan_estimate = Some(plan);
                self.plan_error = None;
            }
            Err(e) => {
                self.plan_estimate = None;
                self.plan_error = Some(e);
            }
        }
    }

    pub fn plan_model_name(&self) -> Option<&str> {
        self.plan_model_idx
            .and_then(|idx| self.all_fits.get(idx))
            .map(|fit| fit.model.name.as_str())
    }

    pub fn open_provider_popup(&mut self) {
        self.input_mode = InputMode::ProviderPopup;
        self.provider_search.clear();
        self.provider_search_cursor_position = 0;
        self.provider_cursor = 0;
    }

    pub fn close_provider_popup(&mut self) {
        self.input_mode = InputMode::Normal;
        self.provider_search.clear();
        self.provider_search_cursor_position = 0;
    }

    /// Indices into `self.providers` that match the current fuzzy search query,
    /// in display order. With an empty query this is every provider.
    pub fn provider_filtered_indices(&self) -> Vec<usize> {
        self.providers
            .iter()
            .enumerate()
            .filter(|(_, name)| fuzzy_match(&self.provider_search, name))
            .map(|(i, _)| i)
            .collect()
    }

    pub fn provider_search_input(&mut self, c: char) {
        insert_ascii_graphic_input(
            &mut self.provider_search,
            &mut self.provider_search_cursor_position,
            c,
        );
        self.clamp_provider_cursor();
    }

    pub fn provider_search_backspace(&mut self) {
        backspace_grapheme_input(
            &mut self.provider_search,
            &mut self.provider_search_cursor_position,
        );
        self.clamp_provider_cursor();
    }

    pub fn provider_search_delete(&mut self) {
        delete_grapheme_input(
            &mut self.provider_search,
            self.provider_search_cursor_position,
        );
        self.clamp_provider_cursor();
    }

    pub fn provider_search_cursor_left(&mut self) {
        if self.provider_search_cursor_position > 0 {
            self.provider_search_cursor_position = previous_grapheme_boundary(
                &self.provider_search,
                self.provider_search_cursor_position,
            );
        }
    }

    pub fn provider_search_cursor_right(&mut self) {
        if self.provider_search_cursor_position < self.provider_search.len() {
            self.provider_search_cursor_position =
                next_grapheme_boundary(&self.provider_search, self.provider_search_cursor_position);
        }
    }

    pub fn provider_search_cursor_home(&mut self) {
        self.provider_search_cursor_position = 0;
    }

    pub fn provider_search_cursor_end(&mut self) {
        self.provider_search_cursor_position = self.provider_search.len();
    }

    pub fn provider_search_clear(&mut self) {
        self.provider_search.clear();
        self.provider_search_cursor_position = 0;
        self.clamp_provider_cursor();
    }

    fn clamp_provider_cursor(&mut self) {
        let len = self.provider_filtered_indices().len();
        if len == 0 {
            self.provider_cursor = 0;
        } else if self.provider_cursor >= len {
            self.provider_cursor = len - 1;
        }
    }

    pub fn open_use_case_popup(&mut self) {
        self.input_mode = InputMode::UseCasePopup;
        // Don't reset cursor -- keep it where it was last time
    }

    pub fn close_use_case_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn provider_popup_up(&mut self, step: usize) {
        if self.provider_cursor > 0 {
            self.provider_cursor = self.provider_cursor.saturating_sub(step);
        }
    }

    pub fn provider_popup_down(&mut self, step: usize) {
        let len = self.provider_filtered_indices().len();
        if self.provider_cursor + 1 < len {
            self.provider_cursor = cmp::min(len - 1, self.provider_cursor + step);
        }
    }

    pub fn provider_popup_toggle(&mut self) {
        let filtered = self.provider_filtered_indices();
        if let Some(&idx) = filtered.get(self.provider_cursor) {
            self.selected_providers[idx] = !self.selected_providers[idx];
            self.apply_filters();
        }
    }

    /// Toggle all currently-visible (matching) providers. If they are all
    /// selected, deselect them; otherwise select them all.
    pub fn provider_popup_select_all(&mut self) {
        let filtered = self.provider_filtered_indices();
        if filtered.is_empty() {
            return;
        }
        let all_selected = filtered.iter().all(|&i| self.selected_providers[i]);
        let new_val = !all_selected;
        for &i in &filtered {
            self.selected_providers[i] = new_val;
        }
        self.apply_filters();
    }

    pub fn provider_popup_clear_all(&mut self) {
        for &i in &self.provider_filtered_indices() {
            self.selected_providers[i] = false;
        }
        self.apply_filters();
    }

    pub fn use_case_popup_up(&mut self) {
        if self.use_case_cursor > 0 {
            self.use_case_cursor -= 1;
        }
    }

    pub fn use_case_popup_down(&mut self) {
        if self.use_case_cursor + 1 < self.use_cases.len() {
            self.use_case_cursor += 1;
        }
    }

    pub fn use_case_popup_toggle(&mut self) {
        if self.use_case_cursor < self.selected_use_cases.len() {
            self.selected_use_cases[self.use_case_cursor] =
                !self.selected_use_cases[self.use_case_cursor];
            self.apply_filters();
        }
    }

    pub fn use_case_popup_select_all(&mut self) {
        let all_selected = self.selected_use_cases.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_use_cases {
            *s = new_val;
        }
        self.apply_filters();
    }

    pub fn open_capability_popup(&mut self) {
        self.input_mode = InputMode::CapabilityPopup;
    }

    pub fn close_capability_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn capability_popup_up(&mut self) {
        if self.capability_cursor > 0 {
            self.capability_cursor -= 1;
        }
    }

    pub fn capability_popup_down(&mut self) {
        if self.capability_cursor + 1 < self.capabilities.len() {
            self.capability_cursor += 1;
        }
    }

    pub fn capability_popup_toggle(&mut self) {
        if self.capability_cursor < self.selected_capabilities.len() {
            self.selected_capabilities[self.capability_cursor] =
                !self.selected_capabilities[self.capability_cursor];
            self.apply_filters();
        }
    }

    pub fn capability_popup_select_all(&mut self) {
        let all_selected = self.selected_capabilities.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_capabilities {
            *s = new_val;
        }
        self.apply_filters();
    }

    // ── Visual mode ──────────────────────────────────────────────

    pub fn enter_visual_mode(&mut self) {
        self.visual_anchor = Some(self.selected_row);
        self.input_mode = InputMode::Visual;
    }

    pub fn exit_visual_mode(&mut self) {
        self.visual_anchor = None;
        self.input_mode = InputMode::Normal;
    }

    pub fn visual_range(&self) -> Option<std::ops::RangeInclusive<usize>> {
        let anchor = self.visual_anchor?;
        let lo = anchor.min(self.selected_row);
        let hi = anchor.max(self.selected_row);
        Some(lo..=hi)
    }

    pub fn visual_selection_count(&self) -> usize {
        self.visual_range()
            .map(|r| r.end() - r.start() + 1)
            .unwrap_or(0)
    }

    /// In visual mode, compare all selected models.
    pub fn visual_compare(&mut self) {
        let Some(range) = self.visual_range() else {
            return;
        };
        let lo = *range.start();
        let hi = *range.end();
        if lo == hi {
            self.pull_status = Some("Select at least 2 models to compare".to_string());
            return;
        }
        // Collect all filtered_fits indices in the visual range
        self.compare_models = (lo..=hi)
            .filter_map(|row| self.filtered_fits.get(row).copied())
            .collect();
        self.compare_scroll = 0;
        self.exit_visual_mode();
        self.show_detail = false;
        self.show_plan = false;
        self.show_compare = false;
        self.show_downloads = false;
        self.show_benchmarks = false;
        self.show_multi_compare = true;
    }

    pub fn close_multi_compare(&mut self) {
        self.show_multi_compare = false;
        self.compare_models.clear();
    }

    pub fn multi_compare_scroll_left(&mut self) {
        if self.compare_scroll > 0 {
            self.compare_scroll -= 1;
        }
    }

    pub fn multi_compare_scroll_right(&mut self) {
        if !self.compare_models.is_empty()
            && self.compare_scroll < self.compare_models.len().saturating_sub(1)
        {
            self.compare_scroll += 1;
        }
    }

    // ── Select mode ─────────────────────────────────────────────

    pub fn enter_select_mode(&mut self) {
        self.input_mode = InputMode::Select;
    }

    pub fn exit_select_mode(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn select_column_left(&mut self) {
        if self.select_column > 1 {
            self.select_column -= 1;
        }
    }

    pub fn select_column_right(&mut self) {
        if self.select_column < 14 {
            self.select_column += 1;
        }
    }

    /// Activate the filter for the currently focused column in Select mode.
    pub fn activate_select_column_filter(&mut self) {
        match self.select_column {
            1 => self.cycle_availability_filter(), // Inst
            2 => {
                self.input_mode = InputMode::Search;
            } // Model → search
            3 => {
                self.input_mode = InputMode::ProviderPopup;
            } // Provider
            4 => {
                self.input_mode = InputMode::ParamsBucketPopup;
            } // Params
            5 => self.set_or_toggle_sort(self.score_column_sort()), // Score / Mix
            6 => self.set_or_toggle_sort(SortColumn::Tps), // tok/s
            7 => {
                self.input_mode = InputMode::QuantPopup;
            } // Quant
            8 => {}                                // Disk (no filter/sort)
            9 => {
                self.input_mode = InputMode::RunModePopup;
            } // Mode
            10 => self.set_or_toggle_sort(SortColumn::MemPct), // Mem%
            11 => self.set_or_toggle_sort(SortColumn::Ctx), // Ctx
            12 => self.set_or_toggle_sort(SortColumn::ReleaseDate), // Date
            13 => self.cycle_fit_filter(),         // Fit
            14 => {
                self.input_mode = InputMode::UseCasePopup;
            } // Use Case
            _ => {}
        }
    }

    pub fn sorted_table_column(&self) -> usize {
        self.header_sort_column.unwrap_or(match self.sort_column {
            SortColumn::Provider => 3,
            SortColumn::Params => 4,
            SortColumn::Score
            | SortColumn::QualityFirst
            | SortColumn::SpeedFirst
            | SortColumn::Headroom => 5,
            SortColumn::Tps => 6,
            SortColumn::MemPct => 10,
            SortColumn::Ctx => 11,
            SortColumn::ReleaseDate => 12,
            SortColumn::UseCase => 14,
        })
    }

    pub fn table_sort_label(&self) -> &str {
        match self.header_sort_column {
            Some(1) => "Inst",
            Some(2) => "Model",
            Some(7) => "Quant",
            Some(8) => "Disk",
            Some(9) => "Mode",
            Some(13) => "Fit",
            _ => self.sort_column.label(),
        }
    }

    pub fn table_sort_is_ascending(&self) -> bool {
        self.table_sort_direction_is_ascending(self.sort_ascending)
    }

    pub fn table_sort_direction_is_ascending(&self, reversed: bool) -> bool {
        if matches!(self.sorted_table_column(), 2 | 3 | 7 | 9 | 13 | 14) {
            !reversed // These columns default to A-Z / best fit first
        } else {
            reversed
        }
    }

    /// Mouse headers only sort; keyboard Select mode retains its filter actions
    pub fn sort_model_table_column(&mut self, column: usize) -> bool {
        let selected = self.selected_fit().map(|fit| fit.model.name.clone());
        let core_column = match column {
            3 => Some(SortColumn::Provider),
            4 => Some(SortColumn::Params),
            5 => Some(self.score_column_sort()),
            6 => Some(SortColumn::Tps),
            10 => Some(SortColumn::MemPct),
            11 => Some(SortColumn::Ctx),
            12 => Some(SortColumn::ReleaseDate),
            14 => Some(SortColumn::UseCase),
            1 | 2 | 7 | 8 | 9 | 13 => None,
            _ => return false,
        };
        if let Some(column) = core_column {
            self.set_or_toggle_sort(column);
        } else {
            self.sort_ascending = self.header_sort_column == Some(column) && !self.sort_ascending;
            self.header_sort_column = Some(column);
            self.re_sort();
        }
        if let Some(name) = selected
            && let Some(row) = self
                .filtered_fits
                .iter()
                .position(|&i| self.all_fits[i].model.name == name)
        {
            self.selected_row = row;
        }
        // Show the start of the new order without changing the selected model
        *self.table_state.offset_mut() = 0;
        self.table_follow_selection = false;
        self.enqueue_capability_probes_for_visible(24);
        true
    }

    /// Set sort column, or toggle ascending/descending if already on that column.
    /// The sort the Score column stands for: the active ranking preset while
    /// one is shown there as "Mix", otherwise the default Score. Clicking the
    /// column then reverses the preset instead of discarding it.
    fn score_column_sort(&self) -> SortColumn {
        if self.sort_column.rank_preset().is_some() {
            self.sort_column
        } else {
            SortColumn::Score
        }
    }

    fn set_or_toggle_sort(&mut self, col: SortColumn) {
        if self.header_sort_column.is_none() && self.sort_column == col {
            self.sort_ascending = !self.sort_ascending;
        } else {
            self.sort_column = col;
            self.sort_ascending = false;
        }
        self.header_sort_column = None;
        self.re_sort();
    }

    // ── Quant popup ─────────────────────────────────────────────

    pub fn close_quant_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn quant_popup_up(&mut self) {
        if self.quant_cursor > 0 {
            self.quant_cursor -= 1;
        }
    }

    pub fn quant_popup_down(&mut self) {
        if self.quant_cursor + 1 < self.quants.len() {
            self.quant_cursor += 1;
        }
    }

    pub fn quant_popup_toggle(&mut self) {
        if self.quant_cursor < self.selected_quants.len() {
            self.selected_quants[self.quant_cursor] = !self.selected_quants[self.quant_cursor];
            self.apply_filters();
        }
    }

    pub fn quant_popup_select_all(&mut self) {
        let all_selected = self.selected_quants.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_quants {
            *s = new_val;
        }
        self.apply_filters();
    }

    // ── RunMode popup ───────────────────────────────────────────

    pub fn close_run_mode_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn run_mode_popup_up(&mut self) {
        if self.run_mode_cursor > 0 {
            self.run_mode_cursor -= 1;
        }
    }

    pub fn run_mode_popup_down(&mut self) {
        if self.run_mode_cursor + 1 < self.run_modes.len() {
            self.run_mode_cursor += 1;
        }
    }

    pub fn run_mode_popup_toggle(&mut self) {
        if self.run_mode_cursor < self.selected_run_modes.len() {
            self.selected_run_modes[self.run_mode_cursor] =
                !self.selected_run_modes[self.run_mode_cursor];
            self.apply_filters();
        }
    }

    pub fn run_mode_popup_select_all(&mut self) {
        let all_selected = self.selected_run_modes.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_run_modes {
            *s = new_val;
        }
        self.apply_filters();
    }

    // ── Params bucket popup ─────────────────────────────────────

    pub fn close_params_bucket_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn params_bucket_popup_up(&mut self) {
        if self.params_bucket_cursor > 0 {
            self.params_bucket_cursor -= 1;
        }
    }

    pub fn params_bucket_popup_down(&mut self) {
        if self.params_bucket_cursor + 1 < self.params_buckets.len() {
            self.params_bucket_cursor += 1;
        }
    }

    pub fn params_bucket_popup_toggle(&mut self) {
        if self.params_bucket_cursor < self.selected_params_buckets.len() {
            self.selected_params_buckets[self.params_bucket_cursor] =
                !self.selected_params_buckets[self.params_bucket_cursor];
            self.apply_filters();
        }
    }

    pub fn params_bucket_popup_select_all(&mut self) {
        let all_selected = self.selected_params_buckets.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_params_buckets {
            *s = new_val;
        }
        self.apply_filters();
    }

    // ── License popup ───────────────────────────────────────────

    pub fn open_license_popup(&mut self) {
        self.input_mode = InputMode::LicensePopup;
    }

    pub fn close_license_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    pub fn license_popup_up(&mut self) {
        if self.license_cursor > 0 {
            self.license_cursor -= 1;
        }
    }

    pub fn license_popup_down(&mut self) {
        if self.license_cursor + 1 < self.licenses.len() {
            self.license_cursor += 1;
        }
    }

    pub fn license_popup_toggle(&mut self) {
        if self.license_cursor < self.selected_licenses.len() {
            self.selected_licenses[self.license_cursor] =
                !self.selected_licenses[self.license_cursor];
            self.apply_filters();
        }
    }

    pub fn license_popup_select_all(&mut self) {
        let all_selected = self.selected_licenses.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_licenses {
            *s = new_val;
        }
        self.apply_filters();
    }

    pub fn open_runtime_popup(&mut self) {
        self.input_mode = InputMode::RuntimePopup;
    }

    pub fn close_runtime_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    /// Close the active filter popup, if one is open.
    ///
    /// Used when a click lands outside the popup: like any modal dialog, the
    /// popup should dismiss without changing the filter it edits. Keyboard
    /// handling is unchanged, so `P`/`U`/`C` remain provider-search characters
    /// while the provider popup is open.
    pub fn close_selection_popup(&mut self) {
        match self.input_mode {
            InputMode::ProviderPopup => self.close_provider_popup(),
            InputMode::UseCasePopup => self.close_use_case_popup(),
            InputMode::CapabilityPopup => self.close_capability_popup(),
            InputMode::QuantPopup => self.close_quant_popup(),
            InputMode::RunModePopup => self.close_run_mode_popup(),
            InputMode::ParamsBucketPopup => self.close_params_bucket_popup(),
            InputMode::LicensePopup => self.close_license_popup(),
            InputMode::RuntimePopup => self.close_runtime_popup(),
            _ => {}
        }
    }

    pub fn runtime_popup_up(&mut self) {
        if self.runtime_cursor > 0 {
            self.runtime_cursor -= 1;
        }
    }

    pub fn runtime_popup_down(&mut self) {
        if self.runtime_cursor + 1 < self.runtimes.len() {
            self.runtime_cursor += 1;
        }
    }

    pub fn runtime_popup_toggle(&mut self) {
        if self.runtime_cursor < self.selected_runtimes.len() {
            self.selected_runtimes[self.runtime_cursor] =
                !self.selected_runtimes[self.runtime_cursor];
            self.apply_filters();
        }
    }

    pub fn runtime_popup_select_all(&mut self) {
        let all_selected = self.selected_runtimes.iter().all(|&s| s);
        let new_val = !all_selected;
        for s in &mut self.selected_runtimes {
            *s = new_val;
        }
        self.apply_filters();
    }

    pub fn open_help_popup(&mut self) {
        self.help_scroll = 0;
        self.input_mode = InputMode::HelpPopup;
    }

    pub fn close_help_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    // ── Hardware simulation ──────────────────────────────────────────

    fn simulation_prefill(&self) -> (String, String, String) {
        (
            format!("{:.1}", self.specs.total_ram_gb),
            format!("{:.1}", self.specs.gpu_vram_gb.unwrap_or(0.0)),
            self.specs.total_cpu_cores.to_string(),
        )
    }

    pub fn open_simulation_popup(&mut self) {
        (self.sim_ram_input, self.sim_vram_input, self.sim_cpu_input) = self.simulation_prefill();
        self.sim_field = SimulationField::Ram;
        self.sim_cursor_position = self.sim_ram_input.len();
        self.input_mode = InputMode::Simulation;
    }

    pub fn close_simulation_popup(&mut self) {
        self.input_mode = if self.show_benchmarks {
            InputMode::Benchmarks
        } else if self.show_downloads {
            InputMode::DownloadManager
        } else if self.show_plan {
            InputMode::Plan
        } else {
            InputMode::Normal
        };
    }

    pub fn apply_simulation(&mut self) {
        // Compare against the displayed values, including rounding and the
        // 0.0 placeholder for unknown VRAM. Only edits override hardware.
        let (ram, vram, cores) = self.simulation_prefill();
        let mut overrides = self.sim_overrides;
        if self.sim_ram_input != ram {
            overrides.ram = self.sim_ram_input.parse().ok();
        }
        if self.sim_vram_input != vram {
            overrides.vram = self.sim_vram_input.parse().ok();
        }
        if self.sim_cpu_input != cores {
            overrides.cores = self.sim_cpu_input.parse().ok();
        }
        self.close_simulation_popup();
        if overrides == self.sim_overrides {
            return;
        }

        let real = &self.real_specs;
        let mut specs = real.clone();
        if let Some(ram) = overrides.ram {
            specs = specs.with_ram_override(ram);
            // Preserve a separate unified VRAM pool, including launch limits.
            if real.unified_memory && real.total_gpu_vram_gb != Some(real.total_ram_gb) {
                specs.gpu_vram_gb = real.gpu_vram_gb;
                specs.total_gpu_vram_gb = real.total_gpu_vram_gb;
                specs.gpus.clone_from(&real.gpus);
            }
        }
        if let Some(vram) = overrides.vram {
            specs = specs.with_gpu_memory_override(vram);
        }
        if let Some(cores) = overrides.cores {
            specs = specs.with_cpu_core_override(cores);
        }
        self.specs = specs;
        self.sim_overrides = overrides;
        self.sim_active = overrides != SimulationOverrides::default();
        self.rebuild_fits();
    }

    pub fn reset_simulation(&mut self) {
        self.sim_overrides = SimulationOverrides::default();
        self.specs = self.real_specs.clone();
        self.sim_active = false;
        self.rebuild_fits();
    }

    /// Re-evaluate all model fits against current `self.specs` and
    /// `self.calc_config`, preserving installed status and filter selections.
    ///
    /// Always goes through `calc_config`, so a rebuild triggered by hardware
    /// simulation can't quietly drop the `--profile` or advanced-config
    /// parameters the visible numbers were built from (issue #969).
    fn rebuild_fits(&mut self) {
        let db = Self::model_database(self.persist_user_state);

        self.backend_hidden_count =
            llmfit_core::analysis::backend_hidden_count(db.get_all_models(), &self.specs);

        let measured_index = llmfit_core::benchmarks::MeasuredTpsIndex::for_specs(&self.specs);
        self.all_fits = llmfit_core::analysis::rankable_models(db.get_all_models(), &self.specs)
            .map(|m| {
                let mut fit = llmfit_core::analysis::analyze_with_optional_config(
                    m,
                    &self.specs,
                    self.context_limit,
                    Some(&self.calc_config),
                );
                fit.installed = self.installed.is_installed(m);
                let measured = measured_index
                    .as_ref()
                    .and_then(|idx| idx.lookup(&m.name, &fit.best_quant));
                fit.set_measured_tps(measured);
                fit
            })
            .collect();

        self.all_fits = llmfit_core::fit::rank_models_by_fit(self.all_fits.drain(..).collect());
        self.selected_row = 0;
        self.compare_models.clear();
        self.compare_mark_model = None;
        self.apply_filters();
    }

    fn active_sim_input(&self) -> &str {
        match self.sim_field {
            SimulationField::Ram => &self.sim_ram_input,
            SimulationField::Vram => &self.sim_vram_input,
            SimulationField::CpuCores => &self.sim_cpu_input,
        }
    }

    fn active_sim_input_mut(&mut self) -> &mut String {
        match self.sim_field {
            SimulationField::Ram => &mut self.sim_ram_input,
            SimulationField::Vram => &mut self.sim_vram_input,
            SimulationField::CpuCores => &mut self.sim_cpu_input,
        }
    }

    pub fn sim_next_field(&mut self) {
        self.sim_field = self.sim_field.next();
        self.sim_cursor_position = self.active_sim_input().len();
    }

    pub fn sim_prev_field(&mut self) {
        self.sim_field = self.sim_field.prev();
        self.sim_cursor_position = self.active_sim_input().len();
    }

    pub fn sim_input(&mut self, c: char) {
        // Only allow digits and '.' for RAM/VRAM, only digits for CPU
        let allow = match self.sim_field {
            SimulationField::Ram | SimulationField::Vram => c.is_ascii_digit() || c == '.',
            SimulationField::CpuCores => c.is_ascii_digit(),
        };
        if !allow {
            return;
        }
        let pos = self.sim_cursor_position;
        self.active_sim_input_mut().insert(pos, c);
        self.sim_cursor_position += 1;
    }

    pub fn sim_backspace(&mut self) {
        if self.sim_cursor_position > 0 {
            self.sim_cursor_position -= 1;
            let pos = self.sim_cursor_position;
            self.active_sim_input_mut().remove(pos);
        }
    }

    pub fn sim_delete(&mut self) {
        let len = self.active_sim_input().len();
        if self.sim_cursor_position < len {
            let pos = self.sim_cursor_position;
            self.active_sim_input_mut().remove(pos);
        }
    }

    pub fn sim_clear_field(&mut self) {
        self.active_sim_input_mut().clear();
        self.sim_cursor_position = 0;
    }

    pub fn sim_cursor_left(&mut self) {
        if self.sim_cursor_position > 0 {
            self.sim_cursor_position -= 1;
        }
    }

    pub fn sim_cursor_right(&mut self) {
        if self.sim_cursor_position < self.active_sim_input().len() {
            self.sim_cursor_position += 1;
        }
    }

    // ── Advanced Config Popup ──────────────────────────────────────────

    pub fn open_advanced_config_popup(&mut self) {
        self.adv_config_efficiency_input = format!("{:.2}", self.calc_config.efficiency);
        self.adv_config_eff_factor_gpu = format!("{:.2}", self.calc_config.run_mode_factors.gpu);
        self.adv_config_eff_factor_cpu_offload =
            format!("{:.2}", self.calc_config.run_mode_factors.cpu_offload);
        self.adv_config_eff_factor_moe =
            format!("{:.2}", self.calc_config.run_mode_factors.moe_offload);
        self.adv_config_eff_factor_tp =
            format!("{:.2}", self.calc_config.run_mode_factors.tensor_parallel);
        self.adv_config_eff_factor_cpu_only =
            format!("{:.2}", self.calc_config.run_mode_factors.cpu_only);
        self.adv_config_context_cap_input = match self.calc_config.context_cap {
            Some(cap) => cap.to_string(),
            None => String::new(),
        };
        self.adv_config_ddr_bandwidth_input = match self.calc_config.ddr_bandwidth_gbps {
            Some(bw) => format!("{bw:.0}"),
            None => String::new(),
        };
        self.adv_config_field = AdvConfigField::Efficiency;
        self.adv_config_cursor_position = self.adv_config_efficiency_input.len();
        self.adv_config_dirty = false;
        self.input_mode = InputMode::AdvancedConfig;
    }

    pub fn close_advanced_config_popup(&mut self) {
        self.input_mode = InputMode::Normal;
    }

    // ── Filter Popup ─────────────────────────────────────────────

    pub fn open_filter_popup(&mut self) {
        self.filter_snapshot = Some(FilterSnapshot {
            params_min: self.filter_params_min_input.clone(),
            params_max: self.filter_params_max_input.clone(),
            mem_pct_min: self.filter_mem_pct_min_input.clone(),
            mem_pct_max: self.filter_mem_pct_max_input.clone(),
            sort_ascending: self.sort_ascending,
            fit_filter: self.fit_filter,
            availability_filter: self.availability_filter,
            uncensored_filter: self.uncensored_filter,
        });
        self.filter_field = FilterPopupField::ParamsMin;
        self.filter_cursor_position = self.filter_params_min_input.len();
        self.filter_sort_ascending = self.sort_ascending;
        self.input_mode = InputMode::FilterPopup;
    }

    pub fn close_filter_popup(&mut self) {
        if let Some(snap) = self.filter_snapshot.take() {
            self.filter_params_min_input = snap.params_min;
            self.filter_params_max_input = snap.params_max;
            self.filter_mem_pct_min_input = snap.mem_pct_min;
            self.filter_mem_pct_max_input = snap.mem_pct_max;
            self.sort_ascending = snap.sort_ascending;
            self.fit_filter = snap.fit_filter;
            self.availability_filter = snap.availability_filter;
            self.uncensored_filter = snap.uncensored_filter;
        }
        self.input_mode = InputMode::Normal;
    }

    pub fn filter_next_field(&mut self) {
        self.filter_field = self.filter_field.next();
        self.filter_cursor_position = self.active_filter_input_len();
    }

    pub fn filter_prev_field(&mut self) {
        self.filter_field = self.filter_field.prev();
        self.filter_cursor_position = self.active_filter_input_len();
    }

    pub fn filter_input(&mut self, c: char) {
        match self.filter_field {
            FilterPopupField::ParamsMin => {
                if c == '.' && self.filter_params_min_input.contains('.') {
                    return;
                }
                if !c.is_ascii_digit() && c != '.' {
                    return;
                }
            }
            FilterPopupField::ParamsMax => {
                if c == '.' && self.filter_params_max_input.contains('.') {
                    return;
                }
                if !c.is_ascii_digit() && c != '.' {
                    return;
                }
            }
            FilterPopupField::MemPctMin | FilterPopupField::MemPctMax => {
                if !c.is_ascii_digit() {
                    return;
                }
            }
            _ => return,
        }
        let pos = self.filter_cursor_position;
        self.active_filter_input_mut().insert(pos, c);
        self.filter_cursor_position += 1;
    }

    pub fn filter_backspace(&mut self) {
        if self.filter_cursor_position == 0 {
            return;
        }
        self.filter_cursor_position -= 1;
        let pos = self.filter_cursor_position;
        self.active_filter_input_mut().remove(pos);
    }

    pub fn filter_delete(&mut self) {
        let len = self.active_filter_input_len();
        if self.filter_cursor_position < len {
            let pos = self.filter_cursor_position;
            self.active_filter_input_mut().remove(pos);
        }
    }

    fn active_filter_input_len(&self) -> usize {
        match self.filter_field {
            FilterPopupField::ParamsMin => self.filter_params_min_input.len(),
            FilterPopupField::ParamsMax => self.filter_params_max_input.len(),
            FilterPopupField::MemPctMin => self.filter_mem_pct_min_input.len(),
            FilterPopupField::MemPctMax => self.filter_mem_pct_max_input.len(),
            FilterPopupField::SortDirection
            | FilterPopupField::FitFilter
            | FilterPopupField::Availability
            | FilterPopupField::Uncensored => 0,
        }
    }

    fn active_filter_input_mut(&mut self) -> &mut String {
        match self.filter_field {
            FilterPopupField::ParamsMin => &mut self.filter_params_min_input,
            FilterPopupField::ParamsMax => &mut self.filter_params_max_input,
            FilterPopupField::MemPctMin => &mut self.filter_mem_pct_min_input,
            FilterPopupField::MemPctMax => &mut self.filter_mem_pct_max_input,
            FilterPopupField::SortDirection
            | FilterPopupField::FitFilter
            | FilterPopupField::Availability
            | FilterPopupField::Uncensored => {
                unreachable!("no text input for toggle fields")
            }
        }
    }

    pub fn filter_clear_active_input(&mut self) {
        self.active_filter_input_mut().clear();
        self.filter_cursor_position = 0;
    }

    pub fn filter_cursor_left(&mut self) {
        if self.filter_cursor_position > 0 {
            self.filter_cursor_position -= 1;
        }
    }

    pub fn filter_cursor_right(&mut self) {
        let len = self.active_filter_input_len();
        if self.filter_cursor_position < len {
            self.filter_cursor_position += 1;
        }
    }

    pub fn filter_toggle_sort_direction(&mut self) {
        self.filter_sort_ascending = !self.filter_sort_ascending;
    }

    pub fn cycle_filter_fit(&mut self) {
        self.fit_filter = self.fit_filter.next();
    }

    pub fn cycle_filter_availability(&mut self) {
        self.availability_filter = self.availability_filter.next();
    }

    pub fn cycle_filter_uncensored(&mut self) {
        self.uncensored_filter = self.uncensored_filter.next();
    }

    pub fn apply_filter_popup(&mut self) {
        self.filter_snapshot = None;
        self.sort_ascending = self.filter_sort_ascending;
        self.apply_filters();
        self.re_sort();
        self.save_filters();
        self.input_mode = InputMode::Normal;
    }

    fn active_adv_config_input(&self) -> &str {
        match self.adv_config_field {
            AdvConfigField::Efficiency => &self.adv_config_efficiency_input,
            AdvConfigField::FactorGpu => &self.adv_config_eff_factor_gpu,
            AdvConfigField::FactorCpuOffload => &self.adv_config_eff_factor_cpu_offload,
            AdvConfigField::FactorMoe => &self.adv_config_eff_factor_moe,
            AdvConfigField::FactorTp => &self.adv_config_eff_factor_tp,
            AdvConfigField::FactorCpuOnly => &self.adv_config_eff_factor_cpu_only,
            AdvConfigField::ContextCap => &self.adv_config_context_cap_input,
            AdvConfigField::DdrBandwidth => &self.adv_config_ddr_bandwidth_input,
        }
    }

    fn active_adv_config_input_mut(&mut self) -> &mut String {
        match self.adv_config_field {
            AdvConfigField::Efficiency => &mut self.adv_config_efficiency_input,
            AdvConfigField::FactorGpu => &mut self.adv_config_eff_factor_gpu,
            AdvConfigField::FactorCpuOffload => &mut self.adv_config_eff_factor_cpu_offload,
            AdvConfigField::FactorMoe => &mut self.adv_config_eff_factor_moe,
            AdvConfigField::FactorTp => &mut self.adv_config_eff_factor_tp,
            AdvConfigField::FactorCpuOnly => &mut self.adv_config_eff_factor_cpu_only,
            AdvConfigField::ContextCap => &mut self.adv_config_context_cap_input,
            AdvConfigField::DdrBandwidth => &mut self.adv_config_ddr_bandwidth_input,
        }
    }

    pub fn adv_config_next_field(&mut self) {
        self.adv_config_field = self.adv_config_field.next();
        self.adv_config_cursor_position = self.active_adv_config_input().len();
    }

    pub fn adv_config_prev_field(&mut self) {
        self.adv_config_field = self.adv_config_field.prev();
        self.adv_config_cursor_position = self.active_adv_config_input().len();
    }

    pub fn reset_advanced_config(&mut self) {
        self.calc_config = self.calc_config_baseline.clone();
        self.rebuild_fits_with_config();
        // Refresh input fields to show defaults
        self.open_advanced_config_popup();
    }

    pub fn adv_config_input(&mut self, c: char) {
        let allow = match self.adv_config_field {
            AdvConfigField::ContextCap => c.is_ascii_digit(),
            _ => {
                if c == '.' && self.active_adv_config_input().contains('.') {
                    false
                } else {
                    c.is_ascii_digit() || c == '.'
                }
            }
        };
        if !allow {
            return;
        }
        let pos = self.adv_config_cursor_position;
        self.active_adv_config_input_mut().insert(pos, c);
        self.adv_config_cursor_position += 1;
        self.adv_config_dirty = true;
    }

    pub fn adv_config_backspace(&mut self) {
        if self.adv_config_cursor_position > 0 {
            self.adv_config_cursor_position -= 1;
            let pos = self.adv_config_cursor_position;
            self.active_adv_config_input_mut().remove(pos);
            self.adv_config_dirty = true;
        }
    }

    pub fn adv_config_delete(&mut self) {
        let len = self.active_adv_config_input().len();
        if self.adv_config_cursor_position < len {
            let pos = self.adv_config_cursor_position;
            self.active_adv_config_input_mut().remove(pos);
            self.adv_config_dirty = true;
        }
    }

    pub fn adv_config_clear_field(&mut self) {
        self.active_adv_config_input_mut().clear();
        self.adv_config_cursor_position = 0;
        self.adv_config_dirty = true;
    }

    pub fn adv_config_cursor_left(&mut self) {
        if self.adv_config_cursor_position > 0 {
            self.adv_config_cursor_position -= 1;
        }
    }

    pub fn adv_config_cursor_right(&mut self) {
        if self.adv_config_cursor_position < self.active_adv_config_input().len() {
            self.adv_config_cursor_position += 1;
        }
    }

    pub fn apply_advanced_config(&mut self) {
        // Parse all fields with fallbacks to current values
        let efficiency: f64 = self
            .adv_config_efficiency_input
            .parse()
            .unwrap_or(self.calc_config.efficiency);
        let gpu: f64 = self
            .adv_config_eff_factor_gpu
            .parse()
            .unwrap_or(self.calc_config.run_mode_factors.gpu);
        let cpu_offload: f64 = self
            .adv_config_eff_factor_cpu_offload
            .parse()
            .unwrap_or(self.calc_config.run_mode_factors.cpu_offload);
        let moe: f64 = self
            .adv_config_eff_factor_moe
            .parse()
            .unwrap_or(self.calc_config.run_mode_factors.moe_offload);
        let tp: f64 = self
            .adv_config_eff_factor_tp
            .parse()
            .unwrap_or(self.calc_config.run_mode_factors.tensor_parallel);
        let cpu_only: f64 = self
            .adv_config_eff_factor_cpu_only
            .parse()
            .unwrap_or(self.calc_config.run_mode_factors.cpu_only);
        let context_cap: Option<u32> = if self.adv_config_context_cap_input.is_empty() {
            None
        } else {
            self.adv_config_context_cap_input.parse().ok()
        };
        // Empty = auto (env var, then measured, then 50 GB/s fallback).
        let ddr_bandwidth_gbps: Option<f64> = if self.adv_config_ddr_bandwidth_input.is_empty() {
            None
        } else {
            self.adv_config_ddr_bandwidth_input
                .parse()
                .ok()
                .filter(|bw: &f64| *bw > 0.0)
        };

        // Update the config
        self.calc_config = CalcConfig {
            efficiency,
            run_mode_factors: llmfit_core::fit::RunModeFactors {
                gpu,
                cpu_offload,
                moe_offload: moe,
                tensor_parallel: tp,
                cpu_only,
            },
            context_cap,
            ddr_bandwidth_gbps,
            ..self.calc_config
        };

        // Re-run analysis with new config
        self.rebuild_fits_with_config();
        self.input_mode = InputMode::Normal;
    }

    /// Rebuild fits after the advanced-config editor changed `calc_config`.
    fn rebuild_fits_with_config(&mut self) {
        self.rebuild_fits();
    }

    pub fn toggle_installed_first(&mut self) {
        self.installed_first = !self.installed_first;
        self.re_sort();
    }

    /// Re-sort all_fits using current sort column and installed_first preference, then refilter.
    fn re_sort(&mut self) {
        if let Some(column) = self.header_sort_column {
            let direction = self.sort_ascending;
            let installed_first = self.installed_first;
            self.all_fits.sort_by(|a, b| {
                // Keep the existing installed-first / unrunnable-last policy
                let group = if column == 1 {
                    let key = b.installed.cmp(&a.installed);
                    if direction { key.reverse() } else { key }
                } else if installed_first {
                    b.installed.cmp(&a.installed)
                } else {
                    cmp::Ordering::Equal
                };
                let group = group.then_with(|| {
                    (a.fit_level == FitLevel::TooTight).cmp(&(b.fit_level == FitLevel::TooTight))
                });
                if group != cmp::Ordering::Equal {
                    return group;
                }
                let fit_rank = |fit| match fit {
                    FitLevel::Perfect => 0,
                    FitLevel::Good => 1,
                    FitLevel::Marginal => 2,
                    FitLevel::TooTight => 3,
                };
                let key = match column {
                    2 => a
                        .model
                        .name
                        .to_lowercase()
                        .cmp(&b.model.name.to_lowercase()),
                    7 => a.best_quant.cmp(&b.best_quant),
                    8 => b
                        .model
                        .estimate_disk_gb(&b.best_quant)
                        .total_cmp(&a.model.estimate_disk_gb(&a.best_quant)),
                    9 => a.run_mode_text().cmp(b.run_mode_text()),
                    13 => fit_rank(a.fit_level).cmp(&fit_rank(b.fit_level)),
                    _ => cmp::Ordering::Equal,
                };
                let key = if direction { key.reverse() } else { key };
                key.then_with(|| b.score.total_cmp(&a.score))
                    .then_with(|| a.model.name.cmp(&b.model.name))
            });
        } else {
            let fits = std::mem::take(&mut self.all_fits);
            // Apply direction inside the core comparator to keep installed-first
            // and TooTight-last ordering in both directions
            self.all_fits = llmfit_core::fit::rank_models_by_fit_opts_col_dir(
                fits,
                self.installed_first,
                self.sort_column,
                self.sort_ascending,
            );
        }
        self.apply_filters();
    }

    /// Start pulling the currently selected model via the best available provider.
    pub fn start_download(&mut self) {
        let any_available = self.ollama_available
            || self.mlx_available
            || self.llamacpp_available
            || self.docker_mr_available
            || self.lmstudio_available
            || self.vllm_available;
        if !any_available {
            self.pull_status = Some(
                "No runtime available — install Ollama, llama.cpp, Docker, LM Studio, or vLLM"
                    .to_string(),
            );
            return;
        }
        if self.pull_active.is_some() {
            return; // already pulling
        }
        let Some(fit) = self.selected_fit() else {
            return;
        };
        if fit.installed {
            self.pull_status = Some("Already installed".to_string());
            return;
        }
        let model_name = fit.model.name.clone();
        let model_format = fit.model.format;
        let is_mlx_model = fit.model.is_mlx_model();
        let has_catalog_gguf = !fit.model.gguf_sources.is_empty();

        let download_options = self.available_download_providers(
            &model_name,
            model_format,
            is_mlx_model,
            has_catalog_gguf,
        );
        if !download_options.is_empty() {
            self.open_download_provider_popup(model_name, download_options);
        } else {
            let any_runtime = self.ollama_available
                || self.ollama_binary_available
                || self.llamacpp_available
                || self.mlx_available
                || self.docker_mr_available
                || self.lmstudio_available
                || self.vllm_available;
            self.pull_status = Some(if any_runtime {
                Self::format_no_download_message(model_format, is_mlx_model)
            } else {
                "No runtime available — install Ollama, llama.cpp, Docker, LM Studio, or vLLM"
                    .to_string()
            });
        }
    }

    /// Build a user-friendly message explaining why no download is available,
    /// based on the model's weight format.
    fn format_no_download_message(
        format: llmfit_core::models::ModelFormat,
        is_mlx_model: bool,
    ) -> String {
        use llmfit_core::models::ModelFormat;
        if is_mlx_model {
            "MLX model — requires Apple Silicon with MLX installed".to_string()
        } else {
            match format {
                ModelFormat::Awq => {
                    "AWQ model — requires vLLM or a CUDA/ROCm GPU; no GGUF conversion available"
                        .to_string()
                }
                ModelFormat::Gptq => {
                    "GPTQ model — requires vLLM or a CUDA/ROCm GPU; no GGUF conversion available"
                        .to_string()
                }
                _ => "No downloadable format found for this model".to_string(),
            }
        }
    }

    fn start_mlx_download(&mut self, model_name: String) {
        let tag = providers::mlx_pull_tag(&model_name);
        match self.mlx.start_pull(&tag) {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                let repo_display = if tag.contains('/') {
                    tag
                } else {
                    format!("mlx-community/{}", tag)
                };
                self.pull_status = Some(format!("Pulling {}...", repo_display));
                self.pull_percent = None;
                self.pull_provider = Some(ActivePullProvider::Mlx);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("MLX pull failed: {}", e));
            }
        }
    }

    fn start_download_with_provider(&mut self, model_name: String, provider: DownloadProvider) {
        match provider {
            DownloadProvider::Ollama => self.start_ollama_download(model_name),
            DownloadProvider::Mlx => self.start_mlx_download(model_name),
            DownloadProvider::LlamaCpp => self.start_llamacpp_download_for_model(model_name),
            DownloadProvider::DockerModelRunner => self.start_docker_mr_download(model_name),
            DownloadProvider::LmStudio => self.start_lmstudio_download(model_name),
            DownloadProvider::Vllm => self.start_vllm_download(model_name),
        }
    }

    fn start_ollama_download(&mut self, model_name: String) {
        let Some(tag) = providers::ollama_pull_tag(&model_name) else {
            self.pull_status = Some("Not available in Ollama registry".to_string());
            return;
        };
        match self.ollama.start_pull(&tag) {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                self.pull_status = Some(format!("Pulling {}...", tag));
                self.pull_percent = Some(0.0);
                self.pull_provider = Some(ActivePullProvider::Ollama);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("Pull failed: {}", e));
            }
        }
    }

    /// Start downloading a GGUF model via the llama.cpp provider.
    fn start_llamacpp_download_for_model(&mut self, model_name: String) {
        // Check catalog gguf_sources first (instant), then fall back to HTTP probe
        let fit = self.all_fits.iter().find(|f| f.model.name == model_name);
        let best_quant = fit.map(|f| f.best_quant.clone());
        let catalog_repo = fit
            .and_then(|f| f.model.gguf_sources.first())
            .map(|s| s.repo.clone());
        let Some(repo) = catalog_repo.or_else(|| providers::first_existing_gguf_repo(&model_name))
        else {
            self.pull_status = Some("No GGUF repo found in remote registry".to_string());
            return;
        };

        // Fetch the file for the quant the fit was rated at. A bare repo makes
        // start_pull take the largest quant (Q8_0), which may not fit.
        let files = LlamaCppProvider::list_repo_gguf_files(&repo);
        let fit_file = best_quant.and_then(|q| LlamaCppProvider::select_gguf_for_quant(&files, &q));
        let result = match fit_file {
            Some((filename, _)) => self.llamacpp.download_gguf(&repo, &filename),
            None => self.llamacpp.start_pull(&repo),
        };

        match result {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                self.pull_status = Some(format!("Downloading GGUF from {}...", repo));
                self.pull_percent = Some(0.0);
                self.pull_provider = Some(ActivePullProvider::LlamaCpp);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("GGUF download failed: {}", e));
            }
        }
    }

    fn start_docker_mr_download(&mut self, model_name: String) {
        let Some(docker_tag) = providers::docker_mr_pull_tag(&model_name) else {
            self.pull_status = Some("Not available for Docker Model Runner".to_string());
            return;
        };
        match self.docker_mr.start_pull(&docker_tag) {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                self.pull_status = Some(format!("Pulling {} via Docker...", docker_tag));
                self.pull_percent = None;
                self.pull_provider = Some(ActivePullProvider::DockerModelRunner);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("Docker pull failed: {}", e));
            }
        }
    }

    fn start_lmstudio_download(&mut self, model_name: String) {
        let Some(tag) = providers::lmstudio_pull_tag(&model_name) else {
            self.pull_status = Some("Not available for LM Studio".to_string());
            return;
        };
        match self.lmstudio.start_pull(&tag) {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                self.pull_status = Some(format!("Downloading {} via LM Studio...", tag));
                self.pull_percent = Some(0.0);
                self.pull_provider = Some(ActivePullProvider::LmStudio);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("LM Studio download failed: {}", e));
            }
        }
    }

    fn start_vllm_download(&mut self, model_name: String) {
        let Some(tag) = providers::vllm_pull_tag(&model_name) else {
            self.pull_status = Some("Not available for vLLM".to_string());
            return;
        };
        match self.vllm.start_pull(&tag) {
            Ok(handle) => {
                self.pull_model_name = Some(model_name);
                self.pull_status = Some(format!("Downloading {} via vLLM...", tag));
                self.pull_percent = Some(0.0);
                self.pull_provider = Some(ActivePullProvider::Vllm);
                self.pull_active = Some(handle);
            }
            Err(e) => {
                self.pull_status = Some(format!("vLLM: {}", e));
            }
        }
    }

    /// Advance the animation counter, throttled to the 50 ms event-poll
    /// cadence. The event loop can iterate far faster than that when input
    /// events are queued (e.g. mouse motion), and animations keyed to
    /// `tick_count` must track elapsed time, not loop iterations (#1406).
    fn advance_tick(&mut self) {
        self.advance_tick_at(std::time::Instant::now());
    }

    fn advance_tick_at(&mut self, now: std::time::Instant) {
        let due = self
            .last_tick_at
            .is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_millis(50));
        if due {
            self.last_tick_at = Some(now);
            self.tick_count = self.tick_count.wrapping_add(1);
        }
    }

    /// Poll the active pull for progress. Called each TUI tick.
    pub fn tick_pull(&mut self) {
        self.tick_provider_detection();
        self.enqueue_capability_probes_for_visible(24);
        self.tick_download_capability();
        self.advance_tick();
        let Some(handle) = &self.pull_active else {
            return;
        };
        // Drain all available events
        loop {
            match handle.receiver.try_recv() {
                Ok(PullEvent::Progress { status, percent }) => {
                    if let Some(p) = percent {
                        self.pull_percent = Some(p);
                    }
                    self.pull_status = Some(status);
                }
                Ok(PullEvent::Done) => {
                    let provider_label = self
                        .pull_provider
                        .map(|p| p.label().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    let done_msg = format!("Download complete via {}!", provider_label);
                    self.pull_status = Some(done_msg);

                    // llama.cpp writes the GGUF to `models_dir/<filename>`; record it for delete.
                    let file_path = if self.pull_provider == Some(ActivePullProvider::LlamaCpp) {
                        self.pull_active.as_ref().map(|handle| {
                            let tag = &handle.model_tag;
                            let name = tag.rsplit('/').next().unwrap_or(tag);
                            let path = self.llamacpp.models_dir().join(name);
                            path.to_string_lossy().into_owned()
                        })
                    } else {
                        None
                    };

                    // Record in download history
                    self.record_download(DownloadRecord {
                        model_name: self
                            .pull_model_name
                            .clone()
                            .unwrap_or_else(|| "unknown".to_string()),
                        provider: provider_label,
                        result: DownloadResult::Success,
                        timestamp: DownloadHistory::epoch_now(),
                        file_path,
                    });

                    self.pull_percent = None;
                    self.pull_active = None;
                    self.pull_provider = None;
                    self.refresh_installed();
                    return;
                }
                Ok(PullEvent::Error(e)) => {
                    let provider_label = self
                        .pull_provider
                        .map(|p| p.label().to_string())
                        .unwrap_or_else(|| "unknown".to_string());
                    self.pull_status = Some(format!("Error: {}", e));

                    // Record failure in download history
                    self.record_download(DownloadRecord {
                        model_name: self
                            .pull_model_name
                            .clone()
                            .unwrap_or_else(|| "unknown".to_string()),
                        provider: provider_label,
                        result: DownloadResult::Error(e),
                        timestamp: DownloadHistory::epoch_now(),
                        file_path: None,
                    });

                    self.pull_percent = None;
                    self.pull_active = None;
                    self.pull_provider = None;
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pull_status = Some("Pull ended".to_string());
                    self.pull_percent = None;
                    self.pull_active = None;
                    self.pull_provider = None;
                    self.refresh_installed();
                    return;
                }
            }
        }
    }

    fn available_download_providers(
        &self,
        model_name: &str,
        model_format: llmfit_core::models::ModelFormat,
        is_mlx_model: bool,
        has_catalog_gguf: bool,
    ) -> Vec<DownloadProvider> {
        let mut providers_for_model = Vec::new();
        if providers::has_ollama_mapping(model_name)
            && (self.ollama_available || self.ollama_binary_available)
        {
            providers_for_model.push(DownloadProvider::Ollama);
        }
        // AWQ/GPTQ/AutoRound are vLLM/CUDA formats with no MLX equivalent to
        // guess — offering MLX for them fabricates a nonexistent
        // mlx-community repo (issue #294). Scanned HF models default to
        // ModelFormat::Gguf, so the name is checked as well as the format.
        let prequantized = model_format.is_prequantized()
            || providers::is_likely_prequantized_repo(&model_name.to_lowercase());
        if self.mlx_available && (is_mlx_model || !prequantized) {
            providers_for_model.push(DownloadProvider::Mlx);
        }
        // Check catalog gguf_sources first (no HTTP probe needed), then
        // fall back to the heuristic repo lookup. Cache the result so
        // both llama.cpp and LM Studio can use it without a double probe.
        let has_gguf =
            has_catalog_gguf || providers::first_existing_gguf_repo(model_name).is_some();
        if self.llamacpp_available && has_gguf {
            providers_for_model.push(DownloadProvider::LlamaCpp);
        }
        if self.docker_mr_available && providers::has_docker_mr_mapping(model_name) {
            providers_for_model.push(DownloadProvider::DockerModelRunner);
        }
        if self.lmstudio_available && has_gguf {
            providers_for_model.push(DownloadProvider::LmStudio);
        }
        if self.vllm_available && providers::has_vllm_mapping(model_name) {
            providers_for_model.push(DownloadProvider::Vllm);
        }
        providers_for_model
    }

    fn open_download_provider_popup(&mut self, model_name: String, options: Vec<DownloadProvider>) {
        self.download_provider_model = Some(model_name);
        self.download_provider_options = options;
        self.download_provider_cursor = 0;
        self.input_mode = InputMode::DownloadProviderPopup;
        self.pull_status = Some("Choose download runtime and press Enter".to_string());
    }

    pub fn close_download_provider_popup(&mut self) {
        self.download_provider_model = None;
        self.download_provider_options.clear();
        self.download_provider_cursor = 0;
        self.input_mode = InputMode::Normal;
        self.pull_status = Some("Download cancelled".to_string());
    }

    pub fn download_provider_popup_up(&mut self) {
        if self.download_provider_cursor > 0 {
            self.download_provider_cursor -= 1;
        }
    }

    pub fn download_provider_popup_down(&mut self) {
        if self.download_provider_cursor + 1 < self.download_provider_options.len() {
            self.download_provider_cursor += 1;
        }
    }

    pub fn confirm_download_provider_selection(&mut self) {
        let Some(model_name) = self.download_provider_model.clone() else {
            self.input_mode = InputMode::Normal;
            return;
        };
        let Some(provider) = self
            .download_provider_options
            .get(self.download_provider_cursor)
            .copied()
        else {
            self.close_download_provider_popup();
            return;
        };

        self.download_provider_model = None;
        self.download_provider_options.clear();
        self.download_provider_cursor = 0;
        self.input_mode = InputMode::Normal;
        self.start_download_with_provider(model_name, provider);
    }

    /// Re-query all providers for installed models and update all_fits.
    pub fn refresh_installed(&mut self) {
        let ollama_snapshot = self.ollama.installed_snapshot();
        let ollama = ollama_snapshot.matching_names;
        let ollama_count = ollama_snapshot.count;
        self.ollama_bench_matches_by_tag = ollama_snapshot.matching_names_by_tag;
        let mlx = self.mlx.installed_models();
        let (llamacpp, llamacpp_count) = self.llamacpp.installed_models_counted();
        let (docker_mr, docker_mr_count) = self.docker_mr.installed_models_counted();
        let (lmstudio, lmstudio_count) = self.lmstudio.installed_models_counted();
        let (lmstudio_disk, lmstudio_disk_count) =
            llmfit_core::providers::scan_lmstudio_models_dir();
        let (vllm, vllm_count) = self.vllm.installed_models_counted();
        let (ramalama, ramalama_count) = self.ramalama.installed_models_counted();
        self.installed = llmfit_core::analysis::InstalledIndex {
            ollama,
            ollama_count,
            mlx,
            llamacpp,
            llamacpp_count,
            docker_mr,
            docker_mr_count,
            lmstudio,
            lmstudio_count,
            lmstudio_disk,
            lmstudio_disk_count,
            vllm,
            vllm_count,
            ramalama,
            ramalama_count,
        };
        for fit in &mut self.all_fits {
            fit.installed = self.installed.is_installed(&fit.model);
        }
        self.re_sort();
        self.enqueue_capability_probes_for_visible(24);
    }

    pub fn download_capability_for(&self, model_name: &str) -> DownloadCapability {
        self.download_capabilities
            .get(model_name)
            .copied()
            .unwrap_or(DownloadCapability::Unknown)
    }

    pub fn enqueue_capability_probes_for_visible(&mut self, window: usize) {
        if self.filtered_fits.is_empty() {
            return;
        }
        let start = if self.table_follow_selection {
            self.selected_row.saturating_sub(window / 2)
        } else {
            self.table_state.offset()
        };
        let end = (start + window).min(self.filtered_fits.len());
        for idx in start..end {
            if let Some(&fit_idx) = self.filtered_fits.get(idx) {
                let model_name = self.all_fits[fit_idx].model.name.clone();
                let has_catalog_gguf = !self.all_fits[fit_idx].model.gguf_sources.is_empty();
                self.enqueue_capability_probe(model_name, has_catalog_gguf);
            }
        }
    }

    fn enqueue_capability_probe(&mut self, model_name: String, has_catalog_gguf: bool) {
        if self.download_capabilities.contains_key(&model_name)
            || self.download_capability_inflight.contains(&model_name)
            || self.download_capability_inflight.len() >= 12
        {
            return;
        }
        self.download_capability_inflight.insert(model_name.clone());

        let tx = self.download_capability_tx.clone();
        let ollama_runtime_available = self.ollama_available || self.ollama_binary_available;
        let llamacpp_available = self.llamacpp_available;
        let docker_mr_available = self.docker_mr_available;
        let lmstudio_available = self.lmstudio_available;
        let vllm_available = self.vllm_available;
        std::thread::spawn(move || {
            let has_ollama = ollama_runtime_available && providers::has_ollama_mapping(&model_name);
            let has_llamacpp = if llamacpp_available {
                // Use catalog data when available to skip slow HTTP probes
                has_catalog_gguf || providers::first_existing_gguf_repo(&model_name).is_some()
            } else {
                false
            };
            let has_docker = docker_mr_available && providers::has_docker_mr_mapping(&model_name);
            let has_lmstudio = lmstudio_available && providers::has_lmstudio_mapping(&model_name);
            let has_vllm = vllm_available && providers::has_vllm_mapping(&model_name);

            let mut flags = 0u8;
            if has_ollama {
                flags |= DL_OLLAMA;
            }
            if has_llamacpp {
                flags |= DL_LLAMACPP;
            }
            if has_docker {
                flags |= DL_DOCKER;
            }
            if has_lmstudio {
                flags |= DL_LMSTUDIO;
            }
            if has_vllm {
                flags |= DL_VLLM;
            }
            let _ = tx.send((model_name, DownloadCapability::Known(flags)));
        });
    }

    fn tick_download_capability(&mut self) {
        loop {
            match self.download_capability_rx.try_recv() {
                Ok((name, capability)) => {
                    self.download_capability_inflight.remove(&name);
                    self.download_capabilities.insert(name, capability);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    /// Poll background provider detection threads and merge results.
    fn tick_provider_detection(&mut self) {
        let mut got_any = false;
        loop {
            match self.provider_detection_rx.try_recv() {
                Ok(msg) => {
                    got_any = true;
                    match msg {
                        ProviderDetectionMsg::Ollama {
                            available,
                            binary_available,
                            installed,
                            installed_tag_matches,
                            installed_count,
                            provider,
                        } => {
                            self.ollama_available = available;
                            self.ollama_binary_available = binary_available;
                            self.installed.ollama = installed;
                            self.installed.ollama_count = installed_count;
                            self.ollama_bench_matches_by_tag = installed_tag_matches;
                            self.ollama = provider;
                        }
                        ProviderDetectionMsg::Mlx {
                            available,
                            installed,
                        } => {
                            self.mlx_available = available;
                            self.installed.mlx = installed;
                        }
                        ProviderDetectionMsg::DockerMr {
                            available,
                            app_installed,
                            installed,
                            installed_count,
                        } => {
                            self.docker_mr_available = available;
                            self.docker_desktop_installed = app_installed;
                            self.installed.docker_mr = installed;
                            self.installed.docker_mr_count = installed_count;
                        }
                        ProviderDetectionMsg::LmStudio {
                            available,
                            app_installed,
                            installed,
                            installed_count,
                        } => {
                            self.lmstudio_available = available;
                            self.lmstudio_app_installed = app_installed;
                            self.installed.lmstudio = installed;
                            self.installed.lmstudio_count = installed_count;
                        }
                        ProviderDetectionMsg::Vllm {
                            available,
                            installed,
                            installed_count,
                        } => {
                            self.vllm_available = available;
                            self.installed.vllm = installed;
                            self.installed.vllm_count = installed_count;
                        }
                        ProviderDetectionMsg::RamaLama {
                            available,
                            installed,
                            installed_count,
                        } => {
                            self.ramalama_available = available;
                            self.installed.ramalama = installed;
                            self.installed.ramalama_count = installed_count;
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.providers_loading = false;
                    break;
                }
            }
        }
        if got_any {
            // Re-mark installed status for all models
            for fit in &mut self.all_fits {
                fit.installed = self.installed.is_installed(&fit.model);
            }
            self.re_sort();
        }
    }

    fn active_plan_input(&self) -> &String {
        match self.plan_field {
            PlanField::Context => &self.plan_context_input,
            PlanField::Quant => &self.plan_quant_input,
            PlanField::KvQuant => &self.plan_kv_quant_input,
            PlanField::TargetTps => &self.plan_target_tps_input,
        }
    }

    fn active_plan_input_mut(&mut self) -> &mut String {
        match self.plan_field {
            PlanField::Context => &mut self.plan_context_input,
            PlanField::Quant => &mut self.plan_quant_input,
            PlanField::KvQuant => &mut self.plan_kv_quant_input,
            PlanField::TargetTps => &mut self.plan_target_tps_input,
        }
    }

    // ── Live inference-bench view ─────────────────────────────────────────

    /// Open the live bench view. Once the served models are known, loads the
    /// cache if available and shows its results; with no usable cache, starts
    /// a fresh run against the included models.
    pub fn open_bench(&mut self) {
        self.show_bench = true;
        self.live_bench_scroll = 0;
        self.bench_table_offset = 0;
        self.bench_view_mode = BenchViewMode::Results;
        self.discover_bench_models(BenchAction::Open);
    }

    /// `I` in the bench view: look again at what is served, then re-run every
    /// included model.
    pub fn refresh_and_rerun_bench(&mut self) {
        self.discover_bench_models(BenchAction::Rerun);
    }

    /// `c` in the bench view: look again at what is served, then run the
    /// included models without a result.
    pub fn refresh_and_run_pending_bench(&mut self) {
        self.discover_bench_models(BenchAction::RunPending);
    }

    fn discover_bench_models(&mut self, then: BenchAction) {
        // Not Ollama's cloud models: the view measures this machine.
        self.start_bench_discovery(then, bench::discover_local_targets);
    }

    /// Run `discover` on a worker thread; `tick_bench` picks up its answer
    /// and does `then`. Does nothing during a run or another discovery.
    fn start_bench_discovery<D>(&mut self, then: BenchAction, discover: D)
    where
        D: FnOnce() -> Vec<BenchTarget> + Send + 'static,
    {
        if self.bench_running || self.bench_discovering() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.bench_discovery_rx = Some((then, rx));
        self.bench_progress = "Looking for models on the running providers...".to_string();
        std::thread::spawn(move || {
            let _ = tx.send(discover());
        });
    }

    /// The bench view is still finding out which models are served.
    pub(crate) fn bench_discovering(&self) -> bool {
        self.bench_discovery_rx.is_some()
    }

    fn tick_bench_discovery(&mut self) {
        let Some((then, rx)) = &self.bench_discovery_rx else {
            return;
        };
        let then = *then;
        let targets = match rx.try_recv() {
            Ok(targets) => targets,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Vec::new(),
        };
        self.bench_discovery_rx = None;
        let cache = self.user_bench_cache_path();
        self.apply_bench_discovery(then, targets, cache.as_deref());
    }

    /// The served models are known: do `then` with them. `cache` is the
    /// cache file, when there is a place for one.
    fn apply_bench_discovery(
        &mut self,
        then: BenchAction,
        targets: Vec<BenchTarget>,
        cache: Option<&std::path::Path>,
    ) {
        self.bench_targets = targets;

        if then == BenchAction::Open {
            let load = cache.map_or(BenchCacheLoad::Unusable, |path| self.read_bench_cache(path));
            self.show_or_start_bench(load);
        } else {
            // Nothing else saves when no run follows.
            if self.drop_removed_bench_models()
                && let Some(path) = cache
            {
                self.write_bench_cache(path);
            }
            let roles_total = quality::default_quality_config().roles.len();
            self.bench_model_status = self.bench_status_rows(roles_total);
            if then == BenchAction::Rerun {
                self.rerun_bench();
            } else {
                self.run_pending_bench();
            }
        }
        let last_row = self.bench_model_status.len().saturating_sub(1);
        self.bench_selected_row = self.bench_selected_row.min(last_row);
    }

    /// Show the cached results, or start a full run when there are none. A
    /// partial cache is only shown: `c` runs the models without a result.
    fn show_or_start_bench(&mut self, load: BenchCacheLoad) {
        match load {
            BenchCacheLoad::Complete => {}
            BenchCacheLoad::Partial(pending) => {
                self.bench_progress = format!(
                    "{} of {} models have no result{} (c to run them, {})",
                    pending.len(),
                    self.bench_included_models().len(),
                    self.bench_skipped_note(),
                    self.bench_rerun_hint()
                );
            }
            BenchCacheLoad::Unusable => self.rerun_bench(),
        }
    }

    /// Bench only the models that have no result yet, keeping the results
    /// already there.
    fn run_pending_bench(&mut self) {
        if self.bench_running {
            return;
        }
        if self.bench_targets.is_empty() {
            self.bench_progress = "No running provider serves a model".to_string();
            return;
        }
        let pending = self.bench_pending_models();
        if pending.is_empty() {
            self.bench_progress = if self.bench_included_models().is_empty() {
                "Every model is skipped (Space to include one)".to_string()
            } else if self.bench_skipped.is_empty() {
                "Every model has a result (I to re-run)".to_string()
            } else {
                "Every included model has a result (I to re-run)".to_string()
            };
        } else {
            self.start_bench(pending, true);
        }
    }

    /// Some included model in the bench view has no result yet.
    pub(crate) fn bench_has_pending(&self) -> bool {
        self.bench_model_status
            .iter()
            .any(|m| m.state != BenchModelState::Complete && !self.bench_skipped.contains(&m.name))
    }

    /// Included models in the bench view that have no result yet.
    pub(crate) fn bench_pending_models(&self) -> Vec<String> {
        self.bench_model_status
            .iter()
            .filter(|m| {
                m.state != BenchModelState::Complete && !self.bench_skipped.contains(&m.name)
            })
            .map(|m| m.name.clone())
            .collect()
    }

    /// Served models that bench runs include (not skipped).
    pub(crate) fn bench_included_models(&self) -> Vec<String> {
        self.installed_bench_models()
            .into_iter()
            .filter(|m| !self.bench_skipped.contains(m))
            .collect()
    }

    /// ", N skipped" for the status messages, empty when nothing is skipped.
    fn bench_skipped_note(&self) -> String {
        let served = self.installed_bench_models();
        match served
            .iter()
            .filter(|m| self.bench_skipped.contains(*m))
            .count()
        {
            0 => String::new(),
            n => format!(", {n} skipped"),
        }
    }

    /// What `I` does, for the status messages: it leaves skipped models out.
    fn bench_rerun_hint(&self) -> &'static str {
        if self.bench_skipped.is_empty() {
            "I to re-run all"
        } else {
            "I to re-run all included"
        }
    }

    /// Re-run every included model. Skipped models keep the result they have.
    fn rerun_bench(&mut self) {
        if self.bench_running {
            return;
        }
        let models = self.bench_included_models();
        if self.bench_targets.is_empty() {
            self.bench_progress = "No running provider serves a model".to_string();
        } else if models.is_empty() {
            self.bench_progress = "Every model is skipped (Space to include one)".to_string();
        } else {
            self.start_bench(models, false);
        }
    }

    /// Space in the bench view: leave the selected model out of runs, or
    /// include it again.
    pub fn toggle_bench_skip(&mut self) {
        if self.toggle_selected_bench_skip() {
            self.save_bench_cache();
        }
    }

    /// Toggle the selected model in the skip list; false when nothing changed
    /// (no model, or a run in progress).
    fn toggle_selected_bench_skip(&mut self) -> bool {
        if self.bench_running {
            self.bench_progress = "Stop the run to change which models are benched".to_string();
            return false;
        }
        let Some(name) = self
            .bench_model_status
            .get(self.bench_selected_row)
            .map(|m| m.name.clone())
        else {
            return false;
        };
        if !self.bench_is_served(&name) {
            self.bench_progress = format!("{name} is not running: runs leave it out already");
            return false;
        }
        let action = if self.bench_skipped.remove(&name) {
            "included"
        } else {
            self.bench_skipped.insert(name.clone());
            "skipped"
        };
        self.bench_progress = format!(
            "{name} {action}: {} of {} models included",
            self.bench_included_models().len(),
            self.installed_bench_models().len()
        );
        true
    }

    /// `x` in the bench view: forget the selected model when no provider
    /// serves it any more, with its result and its place in the routing.
    pub fn forget_bench_model(&mut self) {
        if self.forget_selected_bench_model() {
            self.save_bench_cache();
        }
    }

    /// Forget the selected model; false when nothing changed (no model, a
    /// model that is served, a run in progress, or the providers still
    /// being checked).
    fn forget_selected_bench_model(&mut self) -> bool {
        if self.bench_running {
            self.bench_progress = "Stop the run to forget a model".to_string();
            return false;
        }
        // Which models are served is not known until discovery ends; the
        // progress line already says it is looking.
        if self.bench_discovering() {
            return false;
        }
        let Some(name) = self
            .bench_model_status
            .get(self.bench_selected_row)
            .map(|m| m.name.clone())
        else {
            return false;
        };
        if self.bench_is_served(&name) {
            self.bench_progress = format!("{name} is running: x forgets a model that is not");
            return false;
        }
        self.bench_results.retain(|r| r.model != name);
        self.bench_responses.remove(&name);
        self.bench_skipped.remove(&name);
        self.bench_routing = quality::compute_routing(&self.bench_results);
        self.bench_runner_ups = quality::compute_runner_ups(&self.bench_results);
        self.bench_model_status.retain(|m| m.name != name);
        let last_row = self.bench_model_status.len().saturating_sub(1);
        self.bench_selected_row = self.bench_selected_row.min(last_row);
        self.bench_progress = format!("{name} forgotten");
        true
    }

    /// Served models the main list shows when a search or a filter
    /// narrows it, matched with the installed-column heuristics; `None` when
    /// the list shows every model.
    pub(crate) fn bench_listed_models(&self) -> Option<Vec<String>> {
        if !self.main_list_is_narrowed() {
            return None;
        }
        let listed: Vec<&LlmModel> = self
            .filtered_fits
            .iter()
            .filter_map(|&i| self.all_fits.get(i))
            .filter(|fit| fit.installed)
            .map(|fit| &fit.model)
            .collect();
        let models: BTreeSet<String> = self
            .bench_targets
            .iter()
            .filter(|target| {
                // Ollama knows the size behind each tag it had at startup.
                let matching_names = match target {
                    BenchTarget::Ollama { model, .. } => {
                        self.ollama_bench_matches_by_tag.get(&model.to_lowercase())
                    }
                    _ => None,
                };
                listed.iter().any(|model| match matching_names {
                    Some(names) => listed_row_matches_tag(model, names),
                    None => bench_target_matches(target.model(), &model.name),
                })
            })
            .map(bench_target_label)
            .collect();
        Some(models.into_iter().collect())
    }

    /// A search or a filter narrows the main list. Comparing row counts would
    /// not do: MLX-only models are hidden outside Apple Silicon without any
    /// filter.
    fn main_list_is_narrowed(&self) -> bool {
        self.has_advanced_filters_active()
            || self.fit_filter != FitFilter::All
            || self.availability_filter != AvailabilityFilter::All
            || self.tp_filter != TpFilter::All
    }

    /// `o` in the bench view: include only the installed models the main
    /// list shows and skip the others, replacing the Space choices.
    pub fn bench_only_listed_models(&mut self) {
        if self.include_only_listed_models() {
            self.save_bench_cache();
        }
    }

    /// Replace the skip list from the main list; false when nothing changed.
    fn include_only_listed_models(&mut self) -> bool {
        if self.bench_running {
            self.bench_progress = "Stop the run to change which models are benched".to_string();
            return false;
        }
        let Some(listed) = self.bench_listed_models() else {
            self.bench_progress =
                "The main list shows every model: o needs a search or a filter".to_string();
            return false;
        };
        if listed.is_empty() {
            self.bench_progress =
                "The main list shows no model a running provider serves".to_string();
            return false;
        }
        let served = self.installed_bench_models();
        let served_count = served.len();
        self.bench_skipped = served
            .into_iter()
            .filter(|name| !listed.contains(name))
            .collect();
        self.bench_progress = format!(
            "{} of {} models included, the ones the list shows (Space to change, c to run those without a result)",
            listed.len(),
            served_count
        );
        true
    }

    pub fn close_bench(&mut self) {
        self.show_bench = false;
        // Its answer must not start a run behind a closed view.
        self.bench_discovery_rx = None;
    }

    /// Ask the running bench to stop after the test in flight. Models that
    /// already finished are in the cache; `c` runs the rest later.
    pub fn stop_bench(&mut self) {
        if let Some(cancel) = &self.bench_cancel {
            cancel.store(true, Ordering::Relaxed);
            self.bench_progress = "Stopping after the current test...".to_string();
        }
    }

    /// Labels of the models the running providers serve: deduplicated,
    /// sorted.
    fn installed_bench_models(&self) -> Vec<String> {
        let models: BTreeSet<String> = self.bench_targets.iter().map(bench_target_label).collect();
        models.into_iter().collect()
    }

    /// A running provider serves this model, so it can be benched now.
    pub(crate) fn bench_is_served(&self, name: &str) -> bool {
        self.bench_targets
            .iter()
            .any(|t| bench_target_label(t) == name)
    }

    /// The model was uninstalled, so what is saved for it goes too. Only
    /// Ollama can tell: it lists every installed model, while the other
    /// providers list what is loaded right now. An Ollama that lists nothing
    /// may just not be running.
    fn bench_is_removed(&self, name: &str) -> bool {
        split_bench_label(name).0 == "ollama"
            && !self.bench_is_served(name)
            && self
                .bench_targets
                .iter()
                .any(|t| matches!(t, BenchTarget::Ollama { .. }))
    }

    /// Forget the results, responses and skip choices of removed models, and
    /// take them out of the routing; false when there was none.
    fn drop_removed_bench_models(&mut self) -> bool {
        let removed: HashSet<String> = self
            .bench_results
            .iter()
            .map(|r| &r.model)
            .chain(self.bench_responses.keys())
            .chain(&self.bench_skipped)
            .filter(|name| self.bench_is_removed(name))
            .cloned()
            .collect();
        self.bench_results.retain(|r| !removed.contains(&r.model));
        self.bench_responses.retain(|m, _| !removed.contains(m));
        self.bench_skipped.retain(|m| !removed.contains(m));
        if removed.is_empty() {
            return false;
        }
        self.bench_routing = quality::compute_routing(&self.bench_results);
        self.bench_runner_ups = quality::compute_runner_ups(&self.bench_results);
        true
    }

    /// The best model of each role by provider, as `(role, model id)`: what
    /// the routing view prints as YAML.
    pub(crate) fn bench_routing_by_provider(&self) -> BTreeMap<&str, Vec<(&str, &str)>> {
        let mut providers: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
        for rec in &self.bench_routing {
            let (provider, model) = split_bench_label(&rec.model);
            providers
                .entry(provider)
                .or_default()
                .push((&rec.role, model));
        }
        providers
    }

    /// One status row per served model, and per model that still has a
    /// result from when it was served: those with a result are complete, the
    /// others pending.
    fn bench_status_rows(&self, roles_total: usize) -> Vec<BenchModelStatus> {
        let mut names: BTreeSet<String> = self.installed_bench_models().into_iter().collect();
        names.extend(
            self.bench_results
                .iter()
                .map(|r| r.model.clone())
                .filter(|name| !self.bench_is_removed(name)),
        );
        names
            .into_iter()
            .map(|name| {
                let is_done = self.bench_results.iter().any(|r| r.model == name);
                BenchModelStatus {
                    name,
                    state: if is_done {
                        BenchModelState::Complete
                    } else {
                        BenchModelState::Pending
                    },
                    roles_done: if is_done { roles_total } else { 0 },
                    roles_total,
                    current_role: if is_done {
                        "done".to_string()
                    } else {
                        String::new()
                    },
                    last_quality: 0.0,
                    last_speed: 0.0,
                }
            })
            .collect()
    }

    fn bench_cache_path() -> Option<std::path::PathBuf> {
        dirs::home_dir().map(|h| h.join(".config").join("llmfit").join("bench-cache.json"))
    }

    /// The served-models key a cache is valid for.
    fn bench_models_hash(&self) -> String {
        format!("{:?}", self.installed_bench_models())
    }

    /// The bench cache file for this session, or `None` when the app must
    /// not touch persisted user state (unit tests).
    fn user_bench_cache_path(&self) -> Option<std::path::PathBuf> {
        if self.persist_user_state {
            Self::bench_cache_path()
        } else {
            None
        }
    }

    fn save_bench_cache(&self) {
        if let Some(path) = self.user_bench_cache_path() {
            self.write_bench_cache(&path);
        }
    }

    /// Write the results so far. Called after every finished model, so a
    /// stopped or interrupted run keeps them. The JSON goes to a temporary
    /// file that is then renamed over the cache, so a write cut short leaves
    /// the previous checkpoint in place.
    fn write_bench_cache(&self, path: &std::path::Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let cache = serde_json::json!({
            "models_hash": self.bench_models_hash(),
            "results": self.bench_results,
            "routing": self.bench_routing,
            "runner_ups": self.bench_runner_ups,
            "skipped": self.bench_skipped,
        });
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(
            &tmp,
            serde_json::to_string_pretty(&cache).unwrap_or_default(),
        )
        .is_ok()
        {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// Load cached results and report whether every served model has one.
    fn read_bench_cache(&mut self, path: &std::path::Path) -> BenchCacheLoad {
        let Ok(data) = std::fs::read_to_string(path) else {
            return BenchCacheLoad::Unusable;
        };
        let Ok(cache) = serde_json::from_str::<serde_json::Value>(&data) else {
            return BenchCacheLoad::Unusable;
        };

        // Results are per model, so a cache written for another set of
        // served models still holds for the models that are left.
        let models_changed = cache
            .get("models_hash")
            .and_then(|v| v.as_str())
            .is_none_or(|cached| cached != self.bench_models_hash());

        if let Some(results) = cache.get("results")
            && let Ok(r) =
                serde_json::from_value::<Vec<quality::ModelQualityResult>>(results.clone())
        {
            self.keep_responses_of_unchanged_results(&r);
            self.bench_results = r;
        }
        if let Some(routing) = cache.get("routing")
            && let Ok(r) =
                serde_json::from_value::<Vec<quality::RoutingRecommendation>>(routing.clone())
        {
            self.bench_routing = r;
        }
        if let Some(ru) = cache.get("runner_ups")
            && let Ok(r) = serde_json::from_value::<Vec<quality::RoutingRecommendation>>(ru.clone())
        {
            self.bench_runner_ups = r;
        }
        // A cache written before models could be skipped includes them all.
        self.bench_skipped = cache
            .get("skipped")
            .and_then(|s| serde_json::from_value::<BTreeSet<String>>(s.clone()).ok())
            .unwrap_or_default();

        if models_changed {
            self.drop_removed_bench_models();
            self.bench_routing.clear();
            self.bench_runner_ups.clear();
        }
        // A cache written before the routing was computed (after a model, a
        // stop, or a change of installed models) still has every result.
        if self.bench_routing.is_empty() && !self.bench_results.is_empty() {
            self.bench_routing = quality::compute_routing(&self.bench_results);
            self.bench_runner_ups = quality::compute_runner_ups(&self.bench_results);
        }
        if models_changed {
            // Save the merge for the current set, so a removed model's result
            // does not come back if it is installed again.
            self.write_bench_cache(path);
        }

        let roles_total = quality::default_quality_config().roles.len();
        self.bench_model_status = self.bench_status_rows(roles_total);
        self.bench_running = false;

        let pending = self.bench_pending_models();
        if pending.is_empty() {
            self.bench_progress = format!(
                "Loaded from cache{} (I to re-run)",
                self.bench_skipped_note()
            );
            BenchCacheLoad::Complete
        } else {
            BenchCacheLoad::Partial(pending)
        }
    }

    pub fn toggle_bench_view(&mut self) {
        self.bench_view_mode = match self.bench_view_mode {
            BenchViewMode::Results => BenchViewMode::Routing,
            BenchViewMode::Routing => BenchViewMode::Results,
        };
        self.live_bench_scroll = 0;
    }

    /// Bench `models`. With `resume`, results already loaded from the cache
    /// are kept and only `models` (the ones without a result) are run.
    /// Without it, every result is cleared first except those of models the
    /// run leaves out.
    fn start_bench(&mut self, models: Vec<String>, resume: bool) {
        self.bench_running = true;
        self.bench_confirm_quit = false;
        if !resume {
            self.keep_results_outside_run(&models);
        }
        self.bench_routing.clear();
        self.bench_runner_ups.clear();
        self.bench_tests_done = 0;
        if !resume {
            // A full run replaces the previous results on disk as well, so
            // stopping it and reopening the view resumes this run instead of
            // bringing the old results back.
            self.save_bench_cache();
        }

        let config = quality::default_quality_config();
        let roles_total = config.roles.len();
        self.bench_model_status = self.bench_status_rows(roles_total);
        self.bench_progress = if resume {
            format!(
                "Resuming: {} of {} models left...",
                models.len(),
                self.bench_included_models().len()
            )
        } else if self.bench_skipped.is_empty() {
            "Starting benchmarks...".to_string()
        } else {
            format!(
                "Starting benchmarks on {} of {} models...",
                models.len(),
                self.installed_bench_models().len()
            )
        };

        // Compute total tests across the models to run
        let tests_per_model: usize = config.roles.values().map(|r| r.tests.len()).sum();
        self.bench_tests_total = tests_per_model * models.len();

        let (tx, rx) = mpsc::channel();
        self.bench_rx = Some(rx);
        let cancel = Arc::new(AtomicBool::new(false));
        self.bench_cancel = Some(Arc::clone(&cancel));

        let targets: Vec<BenchTarget> = models
            .iter()
            .filter_map(|name| {
                self.bench_targets
                    .iter()
                    .find(|t| bench_target_label(t) == *name)
                    .cloned()
            })
            .collect();
        std::thread::spawn(move || {
            run_bench_worker(&targets, &config, &cancel, &tx, quality::quality_generate);
        });
    }

    /// Before a full run of `models`: keep the results of the models it
    /// leaves out, which are skipped or not served right now, and drop the
    /// rest.
    fn keep_results_outside_run(&mut self, models: &[String]) {
        self.drop_removed_bench_models();
        self.bench_results.retain(|r| !models.contains(&r.model));
        self.bench_responses.retain(|m, _| !models.contains(m));
    }

    /// Whole responses belong to the result they came with. Before `loaded`
    /// replaces the results in memory, drop the responses of every model
    /// whose result is not the same in both: another llmfit rewrote the
    /// cache, and its scores are not those of the answers kept here. The
    /// result in memory may itself have been read from the cache, so the
    /// two are compared but for the rounding of their numbers.
    fn keep_responses_of_unchanged_results(&mut self, loaded: &[quality::ModelQualityResult]) {
        let current = &self.bench_results;
        self.bench_responses.retain(|model, _| {
            let ours = current.iter().find(|r| &r.model == model);
            let theirs = loaded.iter().find(|r| &r.model == model);
            match (ours, theirs) {
                (Some(ours), Some(theirs)) => {
                    match (serde_json::to_value(ours), serde_json::to_value(theirs)) {
                        (Ok(ours), Ok(theirs)) => json_same_but_for_rounding(&ours, &theirs),
                        _ => false,
                    }
                }
                _ => false,
            }
        });
    }

    /// The whole response of test `index` of `model`, when that test ran in
    /// this session. `None` when only the saved preview is left: results
    /// loaded from the cache, or a response that does not start with
    /// `preview`.
    pub(crate) fn bench_full_response(
        &self,
        model: &str,
        index: usize,
        preview: &str,
    ) -> Option<&str> {
        let response = self.bench_responses.get(model)?.get(index)?;
        response
            .chars()
            .take(BENCH_PREVIEW_CHARS)
            .eq(preview.chars())
            .then_some(response.as_str())
    }

    /// The detail pane is open on `model`.
    fn bench_detail_shows(&self, model: &str) -> bool {
        self.show_bench
            && self.bench_show_detail
            && self.bench_view_mode == BenchViewMode::Results
            && self
                .bench_model_status
                .get(self.bench_selected_row)
                .is_some_and(|m| m.name == model)
    }

    /// A model finished: its result replaces the tests shown while it ran.
    pub(crate) fn bench_model_done(&mut self, result: quality::ModelQualityResult) {
        // The finished pane has a longer summary above the same tests. When
        // the pane is open on this model and scrolled into them, move with
        // them so the text being read stays where it is.
        if self.bench_detail_shows(&result.model)
            && self.live_bench_scroll >= BENCH_LIVE_SUMMARY_ROWS
        {
            self.live_bench_scroll +=
                bench_summary_rows(result.roles.len()) - BENCH_LIVE_SUMMARY_ROWS;
        }
        self.bench_progress = format!("Completed: {}", result.model);
        if let Some(ms) = self
            .bench_model_status
            .iter_mut()
            .find(|m| m.name == result.model)
        {
            ms.state = BenchModelState::Complete;
            ms.current_role = "done".to_string();
        }
        self.bench_live_model.clear();
        self.bench_live_tests.clear();
        self.bench_results.push(result);
    }

    pub fn tick_bench(&mut self) {
        if self.show_bench {
            self.advance_tick();
        }
        self.tick_bench_discovery();
        if self.bench_rx.is_some() {
            while let Some(msg) = self.bench_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
                match msg {
                    BenchMsg::Progress(s) => self.bench_progress = s,
                    BenchMsg::ModelStarted(name) => {
                        self.bench_progress = format!("Benchmarking {}...", name);
                        if let Some(ms) =
                            self.bench_model_status.iter_mut().find(|m| m.name == name)
                        {
                            ms.state = BenchModelState::Running;
                        }
                        // Its pane starts over from the first test.
                        if self.bench_detail_shows(&name) {
                            self.live_bench_scroll = 0;
                        }
                        self.bench_live_tests.clear();
                        self.bench_responses.insert(name.clone(), Vec::new());
                        self.bench_live_model = name;
                    }
                    BenchMsg::TestDone {
                        model,
                        result,
                        response,
                    } => {
                        self.bench_tests_done += 1;
                        self.bench_progress = format!(
                            "{}/{} tests [{} > {}]",
                            self.bench_tests_done,
                            self.bench_tests_total,
                            result.role,
                            result.test_name
                        );
                        if model == self.bench_live_model {
                            self.bench_live_tests.push(result);
                            self.bench_responses
                                .entry(model)
                                .or_default()
                                .push(response);
                        }
                    }
                    BenchMsg::RoleDone {
                        model,
                        role,
                        quality,
                        speed,
                        tests_in_role: _,
                    } => {
                        if let Some(ms) =
                            self.bench_model_status.iter_mut().find(|m| m.name == model)
                        {
                            ms.roles_done += 1;
                            ms.current_role = role;
                            ms.last_quality = quality;
                            ms.last_speed = speed;
                        }
                    }
                    BenchMsg::ModelDone(result) => {
                        self.bench_model_done(result);
                        self.save_bench_cache();
                    }
                    BenchMsg::Stopped => {
                        self.bench_running = false;
                        self.bench_cancel = None;
                        // The model in flight gets no result and is run in
                        // full later, so what it had answered goes with it.
                        let in_flight = std::mem::take(&mut self.bench_live_model);
                        if self.bench_detail_shows(&in_flight) {
                            // Its pane is back to one line: show it.
                            self.live_bench_scroll = 0;
                        }
                        self.bench_responses.remove(&in_flight);
                        self.bench_live_tests.clear();
                        for ms in &mut self.bench_model_status {
                            if ms.state == BenchModelState::Running {
                                ms.state = BenchModelState::Pending;
                                ms.roles_done = 0;
                                ms.current_role.clear();
                            }
                        }
                        self.bench_routing = quality::compute_routing(&self.bench_results);
                        self.bench_runner_ups = quality::compute_runner_ups(&self.bench_results);
                        let included = self.bench_included_models();
                        let done = included
                            .iter()
                            .filter(|m| self.bench_results.iter().any(|r| &r.model == *m))
                            .count();
                        self.bench_progress = format!(
                            "Stopped: {}/{} models done{} (c to run the rest, {})",
                            done,
                            included.len(),
                            self.bench_skipped_note(),
                            self.bench_rerun_hint()
                        );
                    }
                    BenchMsg::AllDone => {
                        self.bench_running = false;
                        self.bench_cancel = None;
                        self.bench_progress = "Benchmark complete! (I to re-run)".to_string();
                        self.bench_routing = quality::compute_routing(&self.bench_results);
                        self.bench_runner_ups = quality::compute_runner_ups(&self.bench_results);
                        self.save_bench_cache();
                    }
                }
            }
        }
    }
}

/// One row pinned above the fetched leaderboard.
fn pinned_row(
    id: String,
    who: &str,
    model: &str,
    provider: &str,
    tps: Option<f64>,
    ttft: Option<f64>,
) -> llmfit_core::benchmarks::LeaderboardEntry {
    use llmfit_core::benchmarks::{
        LeaderboardEngine, LeaderboardEntry, LeaderboardModel, LeaderboardUser,
    };
    LeaderboardEntry {
        id,
        tok_s_out: tps,
        tok_s_total: None,
        ttft_ms: ttft,
        context_length: None,
        batch_size: None,
        peak_vram_gb: None,
        notes: None,
        model: Some(LeaderboardModel {
            hf_id: model.to_string(),
            display_name: None,
            family: None,
            params: None,
            is_mo_e: None,
        }),
        hardware: None,
        engine: Some(LeaderboardEngine {
            engine_name: provider.to_string(),
            engine_version: None,
            quantization: String::new(),
            backend: None,
        }),
        engine_flags: None,
        user: Some(LeaderboardUser {
            username: Some(who.to_string()),
            verified: None,
        }),
    }
}

/// The user's stored runs as pinned leaderboard rows, newest first. A run
/// recorded against a cluster is pinned only in cluster mode, and a
/// single-machine run only outside it, so the two never share a leaderboard.
fn local_pinned_rows(
    stores: &[(&str, Vec<llmfit_core::share::StoredBenchmark>)],
    cluster_mode: bool,
) -> Vec<llmfit_core::benchmarks::LeaderboardEntry> {
    let mut local = Vec::new();
    for (who, stored) in stores {
        for s in stored {
            if s.is_cluster_run() != cluster_mode {
                continue;
            }
            let Some(results) = s.payload["results"].as_array() else {
                continue;
            };
            for (i, r) in results.iter().enumerate() {
                local.push(pinned_row(
                    format!("local:{}:{i}", s.path.display()),
                    who,
                    r["model"].as_str().unwrap_or("?"),
                    &llmfit_core::bench::result_label(r),
                    r["avgTps"].as_f64(),
                    r["avgTtftMs"].as_f64(),
                ));
            }
        }
    }
    // Newest first, pinned above the fetched leaderboard.
    local.reverse();
    local
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmfit_core::fit::{InferenceRuntime, RunMode, ScoreComponents};
    use llmfit_core::hardware::GpuBackend;
    use llmfit_core::models::{GgufSource, LlmModel, ModelFormat, UseCase};

    #[test]
    fn every_sort_label_restores_its_sort() {
        // save_filters() writes label(); a label the restore parser does not
        // know silently comes back as Score after a restart.
        let mut col = SortColumn::Score;
        loop {
            assert_eq!(sort_column_from_label(col.label()), col, "{}", col.label());
            col = col.next();
            if col == SortColumn::Score {
                break;
            }
        }
    }

    #[test]
    fn clicking_the_mix_header_reverses_the_preset() {
        let mut app = test_app();
        app.sort_column = SortColumn::QualityFirst;
        app.sort_ascending = false;
        app.header_sort_column = None;
        assert!(app.sort_model_table_column(5));
        assert_eq!(app.sort_column, SortColumn::QualityFirst);
        assert!(app.sort_ascending);

        // Without a preset the column still means the default Score.
        app.sort_column = SortColumn::Tps;
        assert!(app.sort_model_table_column(5));
        assert_eq!(app.sort_column, SortColumn::Score);
    }

    #[test]
    fn search_filters_the_trade_off_list_without_moving_the_front() {
        let mut app = test_app();
        app.search_query.clear();
        app.cursor_position = 0;
        app.fit_filter = FitFilter::Tradeoffs;
        app.apply_filters();
        let front = app.tradeoffs.clone();
        let unfiltered = app.filtered_fits.len();
        assert!(unfiltered > 0, "test catalog has a trade-off front");
        assert!(
            app.filtered_fits
                .iter()
                .all(|&i| app.tradeoffs[i] == Tradeoff::Front)
        );

        for c in "qwen".chars() {
            app.search_input(c);
        }
        assert_eq!(app.tradeoffs, front);
        assert!(app.filtered_fits.len() <= unfiltered);
        assert!(app.filtered_fits.iter().all(|&i| {
            app.tradeoffs[i] == Tradeoff::Front
                && format!("{:?}", app.all_fits[i].model)
                    .to_lowercase()
                    .contains("qwen")
        }));

        app.clear_search();
        assert_eq!(app.filtered_fits.len(), unfiltered);
    }

    #[test]
    fn export_writes_the_list_as_shown_and_keeps_earlier_exports() {
        let dir = std::env::temp_dir().join(format!("llmfit-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exported = |file: &str| -> Vec<String> {
            csv::Reader::from_path(dir.join(file))
                .unwrap()
                .records()
                .map(|row| row.unwrap()[0].to_string())
                .collect()
        };
        let shown = |app: &App| -> Vec<String> {
            let fits = app.filtered_fits.iter().map(|&i| &app.all_fits[i]);
            fits.map(|fit| fit.model.name.clone()).collect()
        };

        let mut app = test_app();
        app.search_query = "qwen".to_string();
        app.apply_filters();
        assert!(app.filtered_fits.len() < app.all_fits.len());
        app.export_list_to(&dir);
        let status = app.pull_status.clone().unwrap();
        assert!(status.starts_with("Exported "), "{status}");
        assert!(status.ends_with("llmfit-models.csv"), "{status}");
        let first = shown(&app);
        assert_eq!(exported("llmfit-models.csv"), first);

        // Another order is another file with the same models.
        app.sort_ascending = !app.sort_ascending;
        app.re_sort();
        app.export_list_to(&dir);
        assert_ne!(shown(&app), first);
        assert_eq!(exported("llmfit-models-2.csv"), shown(&app));
        assert_eq!(exported("llmfit-models.csv"), first);

        app.filtered_fits.clear();
        app.export_list_to(&dir);
        assert_eq!(app.pull_status.as_deref(), Some("No models to export"));
        assert!(!dir.join("llmfit-models-3.csv").exists());

        std::fs::remove_dir_all(&dir).unwrap();
        app.apply_filters();
        app.export_list_to(&dir);
        assert!(app.pull_status.unwrap().starts_with("Export failed: "));
    }

    fn test_app() -> App {
        App::for_test(
            SystemSpecs {
                total_ram_gb: 16.0,
                available_ram_gb: 12.0,
                total_cpu_cores: 8,
                cpu_name: "Test CPU".to_string(),
                has_gpu: false,
                gpu_vram_gb: None,
                total_gpu_vram_gb: None,
                gpu_available_gb: None,
                gpu_name: None,
                gpu_count: 0,
                unified_memory: false,
                backend: GpuBackend::CpuX86,
                gpus: Vec::new(),
                cluster_mode: false,
                cluster_node_count: 0,
                cluster_node_gpu_counts: Vec::new(),
            },
            None,
            None,
        )
    }

    /// A 128 GB unified box, so estimator assertions don't depend on whatever
    /// hardware the test happens to run on.
    fn unified_specs() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 128.0,
            available_ram_gb: 120.0,
            total_cpu_cores: 16,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(128.0),
            total_gpu_vram_gb: Some(128.0),
            gpu_available_gb: None,
            gpu_name: Some("Test Unified GPU".to_string()),
            gpu_count: 1,
            unified_memory: true,
            backend: GpuBackend::Rocm,
            gpus: Vec::new(),
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    #[test]
    fn simulation_ram_updates_unified_vram_on_each_edit() {
        let mut app = App::for_test(unified_specs(), None, None);
        for ram in [64.0, 32.0] {
            app.open_simulation_popup();
            app.sim_ram_input = ram.to_string();
            app.apply_simulation();
            assert_eq!(app.specs.total_ram_gb, ram);
            assert_eq!(app.specs.gpu_vram_gb, Some(ram));
            assert_eq!(app.specs.total_gpu_vram_gb, Some(ram));
        }
    }

    #[test]
    fn simulation_ram_preserves_unified_memory_limit() {
        let specs = unified_specs().with_gpu_memory_override(24.0);
        let mut app = App::for_test(specs, None, None);
        app.open_simulation_popup();
        app.sim_ram_input = "64".into();
        app.apply_simulation();
        assert_eq!(app.specs.total_ram_gb, 64.0);
        assert_eq!(app.specs.gpu_vram_gb, Some(24.0));
        assert_eq!(app.specs.total_gpu_vram_gb, Some(24.0));
    }

    #[test]
    fn simulation_ram_preserves_unified_memory_percent_limit() {
        let specs = unified_specs().with_gpu_memory_percent(50.0);
        let mut app = App::for_test(specs, None, None);
        app.open_simulation_popup();
        app.sim_ram_input = "96".into();
        app.apply_simulation();
        assert_eq!(app.specs.total_ram_gb, 96.0);
        assert_eq!(app.specs.gpu_vram_gb, Some(64.0));
        assert_eq!(app.specs.total_gpu_vram_gb, Some(64.0));
    }

    #[test]
    fn simulation_ram_alone_does_not_create_a_gpu() {
        let mut app = test_app();
        app.open_simulation_popup();
        app.sim_ram_input = "64".into();
        app.apply_simulation();
        assert!(app.sim_active);
        assert_eq!(app.specs.total_ram_gb, 64.0);
        assert!(!app.specs.has_gpu);
        assert!(app.specs.gpus.is_empty());
        assert_eq!(app.specs.backend, GpuBackend::CpuX86);
    }

    #[test]
    fn simulation_without_edits_only_closes_the_popup() {
        let mut app = test_app();
        app.selected_row = 3;
        app.open_simulation_popup();
        app.apply_simulation();
        assert_eq!(app.input_mode, InputMode::Normal);
        assert!(!app.sim_active);
        assert!(!app.specs.has_gpu);
        assert_eq!(app.specs.available_ram_gb, app.real_specs.available_ram_gb);
        assert_eq!(app.selected_row, 3);
    }

    #[test]
    fn simulation_explicit_vram_creates_a_gpu_until_reset() {
        let mut app = test_app();
        app.open_simulation_popup();
        app.sim_vram_input = "24".into();
        app.apply_simulation();
        assert!(app.specs.has_gpu);
        assert_eq!(app.specs.gpu_vram_gb, Some(24.0));
        assert_eq!(app.specs.available_ram_gb, app.real_specs.available_ram_gb);

        app.reset_simulation();
        assert!(!app.sim_active);
        app.open_simulation_popup();
        app.sim_cpu_input = "16".into();
        app.apply_simulation();
        assert_eq!(app.specs.total_cpu_cores, 16);
        assert!(!app.specs.has_gpu);
    }

    #[test]
    fn simulation_keeps_explicit_vram_across_unified_ram_edits() {
        let mut app = App::for_test(unified_specs(), None, None);
        app.open_simulation_popup();
        app.sim_vram_input = "24.25".into();
        app.apply_simulation();
        app.open_simulation_popup();
        app.sim_ram_input = "64".into();
        app.apply_simulation();
        assert_eq!(app.specs.total_ram_gb, 64.0);
        assert_eq!(app.specs.gpu_vram_gb, Some(24.25));
    }

    fn cached_rows_for_gpu(gpu: &str) -> Option<usize> {
        let mut specs = unified_specs();
        specs.gpu_name = Some(gpu.to_string());
        let app = App::for_test(specs, None, None);
        app.find_cached_for_specs().map(|c| c.rows.len())
    }

    #[test]
    fn cached_bench_lookup_matches_gpu_names_on_token_boundaries() {
        assert!(cached_rows_for_gpu("Tesla T4").is_some_and(|n| n > 0));
        assert!(cached_rows_for_gpu("NVIDIA GeForce RTX 4090 (x2)").is_some_and(|n| n > 0));
        assert_eq!(cached_rows_for_gpu("NVIDIA T400 4GB"), None);
        assert_eq!(cached_rows_for_gpu("NVIDIA T4G"), None);
    }

    /// The TUI builds its own sweep, so the sanitization gate has to hold here
    /// too rather than only in the CLI's `build_fits` (issue #969, problem 3).
    #[test]
    fn tui_sweep_excludes_sanitization_demoted_entries() {
        let db = ModelDatabase::embedded();
        let demoted: std::collections::HashSet<&str> = db
            .get_all_models()
            .iter()
            .filter(|m| m.is_sanitization_demoted())
            .map(|m| m.name.as_str())
            .collect();
        assert!(
            !demoted.is_empty(),
            "catalog has no demoted entries to hide"
        );

        let app = App::for_test(unified_specs(), None, None);

        assert!(!app.all_fits.is_empty(), "expected some ranked fits");
        let leaked: Vec<&str> = app
            .all_fits
            .iter()
            .map(|f| f.model.name.as_str())
            .filter(|name| demoted.contains(name))
            .collect();
        assert!(
            leaked.is_empty(),
            "demoted models reached the TUI: {leaked:?}"
        );
    }

    /// Startup under `--profile` has to seed the estimator config, not just the
    /// reported capacity, and the advanced-config reset has to return to that
    /// profile rather than to the generic defaults (issue #969).
    #[test]
    fn profile_config_seeds_the_sweep_and_the_advanced_config_reset() {
        let config = CalcConfig {
            gpu_bandwidth_gbps_override: Some(777.0),
            ..CalcConfig::default()
        };
        let mut app = App::for_test(unified_specs(), None, Some(config.clone()));

        let bandwidths: Vec<f64> = app
            .all_fits
            .iter()
            .filter_map(|f| f.estimate_basis.gpu_bandwidth_gbps)
            .collect();
        assert!(
            !bandwidths.is_empty() && bandwidths.iter().all(|bw| *bw == 777.0),
            "every GPU-path estimate should use the profile bandwidth, got {bandwidths:?}"
        );

        app.calc_config.gpu_bandwidth_gbps_override = Some(100.0);
        app.reset_advanced_config();

        assert_eq!(
            app.calc_config.gpu_bandwidth_gbps_override, config.gpu_bandwidth_gbps_override,
            "reset should return to the profile, not to CalcConfig::default()"
        );
    }

    fn test_model(name: &str) -> LlmModel {
        LlmModel {
            name: name.to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: None,
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 8192,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: Vec::new(),
            capabilities: Vec::new(),
            languages: Vec::new(),
            format: ModelFormat::Gguf,
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
            license: None,
            hidden_size: None,
            moe_intermediate_size: None,
            vocab_size: None,
            tie_word_embeddings: None,
            kv_lora_rank: None,
            qk_rope_head_dim: None,
            weight_dtypes: None,
            hf_downloads: None,
            shared_expert_intermediate_size: None,
            architecture: None,
        }
    }

    fn test_fit(name: &str, fit_level: FitLevel, score: f64) -> ModelFit {
        ModelFit {
            model: test_model(name),
            fit_level,
            run_mode: RunMode::Gpu,
            memory_required_gb: 4.0,
            memory_available_gb: 8.0,
            utilization_pct: 50.0,
            notes: Vec::new(),
            moe_offloaded_gb: None,
            score,
            score_components: ScoreComponents {
                quality: score,
                speed: score,
                fit: score,
                context: score,
            },
            estimated_tps: 10.0,
            best_quant: "Q4_K_M".to_string(),
            use_case: UseCase::General,
            runtime: InferenceRuntime::LlamaCpp,
            installed: false,
            fits_with_turboquant: false,
            effective_context_length: 8192,
            usable_context: 8192,
            estimate_basis: Default::default(),
            measured_tps: None,
            tp_size: None,
            pp_size: None,
            layout_refusal: None,
            tp_layout_invalid: false,
            estimate_confidence: llmfit_core::EstimateConfidence::Estimated,
            prefill_tps: None,
            ttft_ms: None,
        }
    }

    // ── sort direction regression ────────────────────────────────────

    #[test]
    fn score_sort_ascending_keeps_too_tight_last() {
        let mut app = test_app();
        app.all_fits = vec![
            test_fit("a-high", FitLevel::Good, 90.0),
            test_fit("b-tootight", FitLevel::TooTight, 10.0),
            test_fit("c-mid", FitLevel::Good, 60.0),
        ];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.sort_column = SortColumn::Score;
        app.sort_ascending = false;
        app.re_sort();
        let names: Vec<&str> = app
            .filtered_fits
            .iter()
            .map(|&i| app.all_fits[i].model.name.as_str())
            .collect();
        assert_eq!(names, vec!["a-high", "c-mid", "b-tootight"]);

        // Toggle to ascending: runnable models flip, TooTight must stay last.
        app.sort_ascending = true;
        app.re_sort();
        let names: Vec<&str> = app
            .filtered_fits
            .iter()
            .map(|&i| app.all_fits[i].model.name.as_str())
            .collect();
        assert_eq!(names, vec!["c-mid", "a-high", "b-tootight"]);
    }

    #[test]
    fn score_sort_keeps_installed_first_in_both_directions() {
        let mut app = test_app();
        let mut installed_high = test_fit("a-installed", FitLevel::Good, 95.0);
        installed_high.installed = true;
        let not_installed_low = test_fit("b-remote", FitLevel::Good, 40.0);
        app.all_fits = vec![not_installed_low, installed_high];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.sort_column = SortColumn::Score;
        app.installed_first = true;

        // Descending: installed stays on top even though the remote model
        // would never out-score it — but prove the pinning with the direction
        // where the raw key order would bury it.
        app.sort_ascending = true;
        app.re_sort();
        let names: Vec<&str> = app
            .filtered_fits
            .iter()
            .map(|&i| app.all_fits[i].model.name.as_str())
            .collect();
        assert_eq!(names, vec!["a-installed", "b-remote"]);
    }

    #[test]
    fn uncensored_filter_shows_only_or_hides_uncensored_models() {
        let mut app = test_app();
        app.all_fits = vec![
            test_fit("org/Model-abliterated", FitLevel::Good, 80.0),
            test_fit("org/Model", FitLevel::Good, 70.0),
        ];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        let names = |app: &App| -> Vec<String> {
            app.filtered_fits
                .iter()
                .map(|&i| app.all_fits[i].model.name.clone())
                .collect()
        };

        app.apply_filters();
        assert_eq!(names(&app).len(), 2);

        app.cycle_filter_uncensored();
        assert_eq!(app.uncensored_filter, UncensoredFilter::Only);
        app.apply_filters();
        assert_eq!(names(&app), vec!["org/Model-abliterated"]);

        app.cycle_filter_uncensored();
        assert_eq!(app.uncensored_filter, UncensoredFilter::Hide);
        app.apply_filters();
        assert_eq!(names(&app), vec!["org/Model"]);

        app.cycle_filter_uncensored();
        assert_eq!(app.uncensored_filter, UncensoredFilter::All);
    }

    #[test]
    fn uncensored_filter_counts_as_active_and_is_spelled_out() {
        let mut app = test_app();
        assert!(!app.has_advanced_filters_active());
        assert!(!app.main_list_is_narrowed());
        app.uncensored_filter = UncensoredFilter::Only;
        assert!(app.has_advanced_filters_active());
        assert!(app.main_list_is_narrowed());
        assert_eq!(app.advanced_range_labels(), vec!["uncens"]);
        app.uncensored_filter = UncensoredFilter::Hide;
        assert_eq!(app.advanced_range_labels(), vec!["−uncens"]);
    }

    #[test]
    fn uncensored_filter_label_round_trips_and_esc_restores_it() {
        for f in [
            UncensoredFilter::All,
            UncensoredFilter::Only,
            UncensoredFilter::Hide,
        ] {
            assert_eq!(UncensoredFilter::from_label(f.label()), f);
        }
        let mut app = test_app();
        app.open_filter_popup();
        app.cycle_filter_uncensored();
        app.close_filter_popup();
        assert_eq!(app.uncensored_filter, UncensoredFilter::All);
    }

    // ── matched GGUF source attribution (issue #569) ─────────────────

    /// `Qwen/Qwen3-4B`-shaped entry: base model from one provider, GGUF quants
    /// published by others.
    fn model_with_gguf_sources() -> LlmModel {
        let mut model = test_model("Qwen/Qwen3-4B");
        model.provider = "Alibaba".to_string();
        model.gguf_sources = vec![
            GgufSource {
                repo: "unsloth/Qwen3-4B-GGUF".to_string(),
                provider: "unsloth".to_string(),
                has_mmproj: None,
            },
            GgufSource {
                repo: "bartowski/Qwen3-4B-GGUF".to_string(),
                provider: "bartowski".to_string(),
                has_mmproj: None,
            },
        ];
        model
    }

    fn providers() -> Vec<String> {
        ["Alibaba", "unsloth", "bartowski"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    #[test]
    fn matched_gguf_provider_reports_the_selected_source() {
        let model = model_with_gguf_sources();
        let selected = vec![false, true, false];
        assert_eq!(
            matched_gguf_provider(&model, &providers(), &selected),
            Some("unsloth")
        );
    }

    #[test]
    fn matched_gguf_provider_is_none_when_primary_provider_selected() {
        let model = model_with_gguf_sources();
        // Both the base provider and a GGUF source are on: the row is there on
        // its own merit, so there is nothing to attribute.
        let selected = vec![true, true, false];
        assert_eq!(matched_gguf_provider(&model, &providers(), &selected), None);
    }

    #[test]
    fn matched_gguf_provider_is_none_when_nothing_selected() {
        let model = model_with_gguf_sources();
        let selected = vec![false, false, false];
        assert_eq!(matched_gguf_provider(&model, &providers(), &selected), None);
    }

    #[test]
    fn matched_gguf_provider_is_none_without_a_provider_filter() {
        // No filter is `vec![true; n]` (see `App::new`), so every row is there
        // on its own merit and the list marker must stay off.
        let model = model_with_gguf_sources();
        let selected = vec![true, true, true];
        assert_eq!(matched_gguf_provider(&model, &providers(), &selected), None);
    }

    #[test]
    fn matched_gguf_provider_returns_first_selected_source_in_catalog_order() {
        let model = model_with_gguf_sources();
        let selected = vec![false, true, true];
        assert_eq!(
            matched_gguf_provider(&model, &providers(), &selected),
            Some("unsloth")
        );
    }

    #[test]
    fn matched_gguf_provider_is_none_without_gguf_sources() {
        let mut model = test_model("some/model");
        model.provider = "Alibaba".to_string();
        let selected = vec![false, true, true];
        assert_eq!(matched_gguf_provider(&model, &providers(), &selected), None);
    }

    #[test]
    fn provider_selected_tolerates_a_short_selection_slice() {
        // The names and selection vectors are built in parallel, but never
        // index out of bounds if they ever drift.
        assert!(!provider_selected("bartowski", &providers(), &[false]));
    }

    // ── available_download_providers MLX gating (issue #294) ─────────

    fn mlx_only_app() -> App {
        let mut app = test_app();
        app.mlx_available = true;
        // Keep every other provider off so no network probe runs and the
        // returned options are exactly the MLX decision.
        app.ollama_available = false;
        app.ollama_binary_available = false;
        app.llamacpp_available = false;
        app.docker_mr_available = false;
        app.lmstudio_available = false;
        app.vllm_available = false;
        app
    }

    #[test]
    fn awq_named_model_is_not_offered_mlx_download() {
        let app = mlx_only_app();
        // The #294 model: format comes back as the Gguf default for scanned
        // HF models, so the name heuristic must catch it.
        let options = app.available_download_providers(
            "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit",
            ModelFormat::Gguf,
            false,
            true,
        );
        assert!(options.is_empty(), "got: {options:?}");
    }

    #[test]
    fn awq_format_model_is_not_offered_mlx_download() {
        let app = mlx_only_app();
        let options =
            app.available_download_providers("some/quantized-model", ModelFormat::Awq, false, true);
        assert!(options.is_empty(), "got: {options:?}");
    }

    #[test]
    fn plain_model_is_offered_mlx_download() {
        let app = mlx_only_app();
        let options = app.available_download_providers(
            "meta-llama/Llama-3.1-8B-Instruct",
            ModelFormat::Gguf,
            false,
            true,
        );
        assert_eq!(options, vec![DownloadProvider::Mlx]);
    }

    #[test]
    fn mlx_conversion_keeping_awq_in_name_is_still_offered() {
        let app = mlx_only_app();
        let options = app.available_download_providers(
            "mlx-community/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit-MLX",
            ModelFormat::Gguf,
            true,
            true,
        );
        assert_eq!(options, vec![DownloadProvider::Mlx]);
    }

    #[test]
    fn initial_best_fit_row_selects_highest_scoring_perfect_or_good_fit() {
        let fits = vec![
            test_fit("high marginal", FitLevel::Marginal, 99.0),
            test_fit("good", FitLevel::Good, 70.0),
            test_fit("perfect", FitLevel::Perfect, 65.0),
            test_fit("best good", FitLevel::Good, 95.0),
        ];

        assert_eq!(App::initial_best_fit_row(&[0, 1, 2, 3], &fits), 3);
    }

    #[test]
    fn initial_best_fit_row_falls_back_to_first_row_without_compatible_models() {
        let fits = vec![
            test_fit("marginal", FitLevel::Marginal, 80.0),
            test_fit("too tight", FitLevel::TooTight, 90.0),
        ];

        assert_eq!(App::initial_best_fit_row(&[0, 1], &fits), 0);
        assert_eq!(App::initial_best_fit_row(&[], &fits), 0);
    }

    #[test]
    fn fuzzy_match_empty_query_matches_everything() {
        assert!(fuzzy_match("", "Ollama"));
        assert!(fuzzy_match("", ""));
    }

    #[test]
    fn fuzzy_match_is_case_insensitive_subsequence() {
        // Contiguous substring
        assert!(fuzzy_match("oll", "Ollama"));
        // Non-contiguous subsequence, mixed case
        assert!(fuzzy_match("opn", "OpenAI"));
        assert!(fuzzy_match("MLX", "mlx"));
        // Order matters
        assert!(!fuzzy_match("alo", "Ollama"));
        // Char not present
        assert!(!fuzzy_match("ollamax", "Ollama"));
        assert!(!fuzzy_match("z", "Anthropic"));
    }

    #[test]
    fn ascii_graphic_input_inserts_at_cursor_and_rejects_non_ascii() {
        let mut value = "Ollma".to_string();
        let mut cursor = "Oll".len();

        insert_ascii_graphic_input(&mut value, &mut cursor, 'a');
        assert_eq!(value, "Ollama");
        assert_eq!(cursor, "Olla".len());

        insert_ascii_graphic_input(&mut value, &mut cursor, '你');
        insert_ascii_graphic_input(&mut value, &mut cursor, ' ');
        assert_eq!(value, "Ollama");
        assert_eq!(cursor, "Olla".len());
    }

    #[test]
    fn grapheme_input_backspace_and_delete_edit_at_cursor() {
        let mut value = "LLaamCpp".to_string();
        let mut cursor = "LLa".len();

        backspace_grapheme_input(&mut value, &mut cursor);
        assert_eq!(value, "LLamCpp");
        assert_eq!(cursor, "LL".len());

        delete_grapheme_input(&mut value, cursor);
        assert_eq!(value, "LLmCpp");
        assert_eq!(cursor, "LL".len());
    }

    #[test]
    fn search_grapheme_boundaries_keep_emoji_sequences_together() {
        let query = "a👩‍💻b";
        let after_a = "a".len();
        let after_emoji = after_a + "👩‍💻".len();

        assert_eq!(next_grapheme_boundary(query, after_a), after_emoji);
        assert_eq!(previous_grapheme_boundary(query, after_emoji), after_a);
    }

    #[test]
    fn search_grapheme_boundaries_handle_multibyte_text() {
        let query = "a你好";
        let after_a = "a".len();
        let after_ni = after_a + "你".len();

        assert_eq!(next_grapheme_boundary(query, after_a), after_ni);
        assert_eq!(previous_grapheme_boundary(query, after_ni), after_a);
    }

    #[test]
    fn download_dir_input_handles_multibyte_text_without_invalid_boundaries() {
        let mut app = test_app();

        app.insert_dm_dir_char('模');
        app.insert_dm_dir_char('型');
        app.insert_dm_dir_char('一');

        assert_eq!(app.dm_dir_input, "模型一");
        assert_eq!(app.dm_dir_cursor, "模型一".len());

        app.dm_dir_cursor_left();
        assert_eq!(app.dm_dir_cursor, "模型".len());

        app.insert_dm_dir_char('二');
        assert_eq!(app.dm_dir_input, "模型二一");
        assert_eq!(app.dm_dir_cursor, "模型二".len());

        app.dm_dir_backspace();
        assert_eq!(app.dm_dir_input, "模型一");
        assert_eq!(app.dm_dir_cursor, "模型".len());
    }

    #[test]
    fn download_dir_input_deletes_whole_emoji_graphemes() {
        let mut app = test_app();
        app.dm_dir_input = "a👩‍💻b".to_string();
        app.dm_dir_cursor = "a".len();

        app.dm_dir_delete();
        assert_eq!(app.dm_dir_input, "ab");
        assert_eq!(app.dm_dir_cursor, "a".len());

        app.insert_dm_dir_char('🚀');
        assert_eq!(app.dm_dir_input, "a🚀b");
        assert_eq!(app.dm_dir_cursor, "a🚀".len());

        app.dm_dir_backspace();
        assert_eq!(app.dm_dir_input, "ab");
        assert_eq!(app.dm_dir_cursor, "a".len());
    }

    #[test]
    fn download_dir_input_repairs_non_boundary_cursor_before_editing() {
        let mut app = test_app();
        app.dm_dir_input = "一a".to_string();
        app.dm_dir_cursor = 1;

        app.insert_dm_dir_char('二');
        assert_eq!(app.dm_dir_input, "二一a");
        assert_eq!(app.dm_dir_cursor, "二".len());
    }

    #[test]
    fn download_dir_backspace_repairs_non_boundary_cursor_before_editing() {
        let mut app = test_app();
        app.dm_dir_input = "一a".to_string();
        app.dm_dir_cursor = 2;

        app.dm_dir_backspace();
        assert_eq!(app.dm_dir_input, "一a");
        assert_eq!(app.dm_dir_cursor, 0);
    }

    #[test]
    fn cluster_run_modes_are_available_in_filter() {
        let app = test_app();
        for label in ["GPU", "MoE", "CPU+GPU", "CPU", "TP", "PP", "TP+PP"] {
            assert!(
                app.run_modes.iter().any(|mode| mode == label),
                "missing run-mode filter: {label}"
            );
        }
    }

    #[test]
    fn cluster_run_mode_filter_matches_each_layout_independently() {
        let mut app = test_app();
        let mut gpu = test_fit("gpu", FitLevel::Good, 90.0);
        gpu.run_mode = RunMode::Gpu;
        let mut tp = test_fit("tp", FitLevel::Good, 80.0);
        tp.run_mode = RunMode::TensorParallel;
        tp.tp_size = Some(2);
        tp.pp_size = Some(1);
        let mut pp = tp.clone();
        pp.model.name = "pp".to_string();
        pp.tp_size = Some(1);
        pp.pp_size = Some(3);
        let mut combined = pp.clone();
        combined.model.name = "combined".to_string();
        combined.tp_size = Some(2);
        app.all_fits = vec![gpu, tp, pp, combined];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.apply_filters();
        assert_eq!(app.filtered_fits.len(), 4);

        for (label, expected) in [
            ("GPU", "gpu"),
            ("TP", "tp"),
            ("PP", "pp"),
            ("TP+PP", "combined"),
        ] {
            for (mode, selected) in app.run_modes.iter().zip(&mut app.selected_run_modes) {
                *selected = mode == label;
            }
            app.apply_filters();
            let actual: Vec<&str> = app
                .filtered_fits
                .iter()
                .map(|&index| app.all_fits[index].model.name.as_str())
                .collect();
            assert_eq!(actual, [expected], "filter {label}");
        }
    }

    #[test]
    fn changing_search_query_resets_selection_to_top() {
        let mut app = test_app();
        app.all_fits = vec![
            test_fit("gemma-2b", FitLevel::Good, 90.0),
            test_fit("gemma-7b", FitLevel::Good, 80.0),
            test_fit("llama-7b", FitLevel::Good, 70.0),
        ];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.apply_filters();
        assert_eq!(app.filtered_fits.len(), 3);

        // Cursor parked deep in the full list, mimicking the user having
        // navigated far down before searching.
        app.selected_row = app.filtered_fits.len() - 1;

        // Typing a query must snap the viewport back to the top so every
        // match is visible (issue #657).
        app.search_input('g');
        assert!(!app.filtered_fits.is_empty());
        assert_eq!(app.selected_row, 0);

        // Clearing the search also resets to the top.
        app.selected_row = app.filtered_fits.len() - 1;
        app.clear_search();
        assert_eq!(app.filtered_fits.len(), 3);
        assert_eq!(app.selected_row, 0);

        // Backspacing the query resets to the top too.
        app.search_input('g');
        app.selected_row = app.filtered_fits.len() - 1;
        app.search_backspace();
        assert!(!app.filtered_fits.is_empty());
        assert_eq!(app.selected_row, 0);
    }

    #[test]
    fn search_query_with_no_matches_keeps_selection_at_zero() {
        let mut app = test_app();
        app.all_fits = vec![test_fit("gemma-2b", FitLevel::Good, 90.0)];
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.apply_filters();

        // A query that matches nothing must not panic on the clamp path and
        // leaves the selection at the top.
        app.search_input('z');
        app.search_input('z');
        app.search_input('z');
        assert!(app.filtered_fits.is_empty());
        assert_eq!(app.selected_row, 0);
    }

    /// Build an app with one installed model, primed so open_benchmarks
    /// skips the network fetch (bench_loading = true).
    fn app_with_installed_model(installed: bool) -> App {
        let mut app = test_app();
        let mut fit = test_fit("test/llama-3.1-8b", FitLevel::Perfect, 90.0);
        fit.installed = installed;
        app.all_fits = vec![fit];
        app.filtered_fits = vec![0];
        app.selected_row = 0;
        if installed {
            app.installed.ollama.insert("test/llama-3.1-8b".to_string());
        }
        app.bench_loading = true; // skip leaderboard fetch in tests
        app
    }

    #[test]
    fn tick_bench_fetch_applies_result_and_clears_loading() {
        let mut app = test_app();
        let (tx, rx) = mpsc::channel();
        app.bench_fetch_rx = Some(rx);
        app.bench_loading = true;

        // Worker still running — tick is a no-op.
        app.tick_bench_fetch();
        assert!(app.bench_loading);

        tx.send(Ok(llmfit_core::benchmarks::LeaderboardResponse {
            rows: Vec::new(),
            total: 42,
            limit: 100,
            offset: 0,
        }))
        .unwrap();
        app.tick_bench_fetch();
        assert!(!app.bench_loading);
        assert!(app.bench_fetch_rx.is_none());
        assert_eq!(app.bench_total, 42);
    }

    #[test]
    fn tick_bench_fetch_error_surfaces_without_freezing_state() {
        let mut app = test_app();
        let (tx, rx) = mpsc::channel();
        app.bench_fetch_rx = Some(rx);
        app.bench_loading = true;

        tx.send(Err("HTTP error: timeout".to_string())).unwrap();
        app.tick_bench_fetch();
        assert!(!app.bench_loading);
        assert!(app.bench_fetch_rx.is_none());
        // Either the embedded cache or an error message — never stuck loading.
        assert!(app.bench_error.is_some() || !app.bench_entries.is_empty());
    }

    #[test]
    fn tick_count_tracks_elapsed_time_not_event_bursts() {
        // #1406: mouse-motion events make the loop iterate faster than the
        // 50 ms poll timeout; the marquee must not accelerate with them.
        let mut app = test_app();
        let start = std::time::Instant::now();

        for _ in 0..100 {
            app.advance_tick_at(start);
        }
        assert_eq!(app.tick_count, 1);

        app.advance_tick_at(start + std::time::Duration::from_millis(49));
        assert_eq!(app.tick_count, 1);

        app.advance_tick_at(start + std::time::Duration::from_millis(50));
        assert_eq!(app.tick_count, 2);
    }

    #[test]
    fn open_benchmarks_offers_bench_for_installed_model() {
        let mut app = app_with_installed_model(true);
        app.open_benchmarks();
        assert_eq!(app.input_mode, InputMode::BenchOffer);
        assert_eq!(app.bench_offer_state, BenchOfferState::Offer);
        assert_eq!(app.bench_offer_model, "test/llama-3.1-8b");
        assert_eq!(app.bench_offer_providers, vec!["Ollama"]);
        assert!(app.show_benchmarks);
    }

    #[test]
    fn open_benchmarks_skips_offer_for_uninstalled_model() {
        let mut app = app_with_installed_model(false);
        app.open_benchmarks();
        assert_eq!(app.input_mode, InputMode::Benchmarks);
    }

    #[test]
    fn bench_offer_share_toggle_and_dismiss() {
        let mut app = app_with_installed_model(true);
        app.open_benchmarks();
        // open_benchmarks probes for real GitHub credentials (env token or
        // cached login), which differ between dev machines and CI runners —
        // pin the outcome so the toggle path is deterministic.
        app.bench_offer_share_unavailable = None;
        assert!(!app.bench_offer_share);
        app.bench_offer_toggle_share();
        assert!(app.bench_offer_share);
        app.bench_offer_toggle_share();
        assert!(!app.bench_offer_share);

        // Dismiss drops into the leaderboard view, not back to Normal.
        app.bench_offer_dismiss();
        assert_eq!(app.input_mode, InputMode::Benchmarks);
        assert!(app.show_benchmarks);
    }

    #[test]
    fn bench_offer_share_toggle_noop_without_credentials() {
        let mut app = app_with_installed_model(true);
        app.open_benchmarks();
        app.bench_offer_share_unavailable = Some("no GitHub credentials".to_string());
        app.bench_offer_toggle_share();
        assert!(!app.bench_offer_share);
    }

    #[test]
    fn bench_target_matching_reuses_installed_heuristics() {
        // Exact HF name (as MLX/vLLM report it)
        assert!(bench_target_matches(
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct"
        ));
        // Real Ollama tag resolved through the mapping table
        assert!(bench_target_matches("llama3.1:8b", "test/llama-3.1-8b"));
        // Variant tag reported by `ollama list` (quant suffix)
        assert!(bench_target_matches(
            "llama3.1:8b-instruct-q4_K_M",
            "test/llama-3.1-8b"
        ));
        // llama-server style: model id is a file path with quant suffix
        assert!(bench_target_matches(
            "/home/user/.cache/llmfit/models/gemma-3.Q8_0.gguf",
            "tiny-random/gemma-3"
        ));
        // Unrelated models must not match
        assert!(!bench_target_matches("qwen2.5:7b", "test/llama-3.1-8b"));
        assert!(!bench_target_matches(
            "/home/user/.cache/llmfit/models/gemma-3.Q8_0.gguf",
            "google/gemma-3-27b-it"
        ));
    }

    fn bench_entry(
        id: &str,
        model: &str,
        engine: &str,
        user: &str,
    ) -> llmfit_core::benchmarks::LeaderboardEntry {
        use llmfit_core::benchmarks::{
            LeaderboardEngine, LeaderboardEntry, LeaderboardModel, LeaderboardUser,
        };
        LeaderboardEntry {
            id: id.to_string(),
            tok_s_out: Some(10.0),
            tok_s_total: None,
            ttft_ms: None,
            context_length: None,
            batch_size: None,
            peak_vram_gb: None,
            notes: None,
            model: Some(LeaderboardModel {
                hf_id: model.to_string(),
                display_name: None,
                family: None,
                params: None,
                is_mo_e: None,
            }),
            hardware: None,
            engine: Some(LeaderboardEngine {
                engine_name: engine.to_string(),
                engine_version: None,
                quantization: "Q4_K_M".to_string(),
                backend: None,
            }),
            engine_flags: None,
            user: Some(LeaderboardUser {
                username: Some(user.to_string()),
                verified: None,
            }),
        }
    }

    #[test]
    fn leaderboard_preserves_context_and_verified_user_at_72_columns() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = test_app();
        app.show_benchmarks = true;
        app.bench_entries = [32768, 131072]
            .into_iter()
            .map(|context| {
                let mut entry = bench_entry("external", "Model", "ollama", "verified-contributor");
                entry.context_length = Some(context);
                entry.user.as_mut().unwrap().verified = Some(true);
                entry
            })
            .collect();
        let mut terminal = Terminal::new(TestBackend::new(72, 24)).unwrap();
        terminal
            .draw(|frame| crate::tui_ui::draw(frame, &mut app))
            .unwrap();
        let buffer = terminal.backend().buffer();
        let rows: Vec<String> = buffer
            .content
            .chunks(72)
            .map(|row| row.iter().map(|cell| cell.symbol()).collect())
            .collect();
        let header_y = rows.iter().position(|row| row.contains("Ctx")).unwrap();
        let header = &buffer.content[header_y * 72..(header_y + 1) * 72];
        let column = |label: &str| {
            header
                .windows(label.len())
                .position(|cells| {
                    cells
                        .iter()
                        .map(|cell| cell.symbol())
                        .eq(label.split("").filter(|s| !s.is_empty()))
                })
                .unwrap()
        };
        let ctx_x = column("Ctx");
        let user_x = column("User");
        let mut failures = Vec::new();
        for (i, expected) in ["32768", "131072"].into_iter().enumerate() {
            let y = header_y + 2 + i;
            let context: String = buffer.content[y * 72 + ctx_x..y * 72 + user_x]
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            let user: String = buffer.content[y * 72 + user_x..(y + 1) * 72 - 1]
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            if context.trim() != expected || !user.trim().ends_with(" *") {
                failures.push(format!(
                    "expected context {expected} and verified marker, got {context:?} and {user:?}"
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{}\n{}",
            failures.join("\n"),
            rows.join("\n")
        );
    }

    #[test]
    fn leaderboard_explains_prompt_eval_without_relabeling_external_values() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = test_app();
        app.show_benchmarks = true;
        let mut local = bench_entry("local:fixture", "Native", "ollama", "you");
        local.ttft_ms = Some(17.0);
        let mut external = bench_entry("external", "External", "llamacpp", "someone");
        external.ttft_ms = Some(34.0);
        external.engine.as_mut().unwrap().quantization = "UD-Q4_K_XL".to_string();
        let missing = bench_entry("external:missing", "Missing", "vllm", "sam");
        app.bench_entries = vec![local, external, missing];
        for width in [72, 80, 100, 120] {
            let mut terminal = Terminal::new(TestBackend::new(width, 24)).unwrap();
            terminal
                .draw(|frame| crate::tui_ui::draw(frame, &mut app))
                .unwrap();
            let rows: Vec<String> = terminal
                .backend()
                .buffer()
                .content
                .chunks(usize::from(width))
                .map(|row| row.iter().map(|cell| cell.symbol()).collect())
                .collect();
            let header = rows.iter().position(|row| row.contains("TTFT /")).unwrap();
            if width < 120 {
                assert!(rows[header + 1].contains("prompt eval"));
            } else {
                assert!(rows[header].contains("TTFT / prompt eval"));
            }
            for (model, value) in [("Native", "17ms"), ("External", "34ms"), ("Missing", "—")] {
                assert!(
                    rows.iter()
                        .any(|row| row.contains(model) && row.contains(value))
                );
            }
            let screen = rows.join("\n");
            assert!(screen.contains("Current Ollama: server prompt eval."));
            assert!(screen.contains("External: may be client TTFT."));
            assert!(rows.iter().filter(|row| row.contains("Q4_K_M")).count() >= 2);
            let external = rows
                .iter()
                .find(|row| row.contains("External") && row.contains("34ms"))
                .unwrap();
            assert!(external.contains("llamacpp"));
            assert!(
                external.contains(if width >= 100 {
                    "UD-Q4_K_XL"
                } else {
                    "UD-Q4…"
                }),
                "{width}: {external}"
            );
            assert!(screen.contains("Historical records may have an unknown measurement method."));
        }
    }

    #[test]
    fn leaderboard_renders_complete_numeric_cells_across_widths() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = test_app();
        app.show_benchmarks = true;
        let theme = app.theme.colors();
        let fixtures = [
            (
                Some(2048),
                Some(0.0),
                Some(0.0),
                Some(17.0),
                Some(0.0),
                ["0.0", "0.0", "17ms", "0.0G", "2048"],
            ),
            (
                Some(4096),
                Some(99.9),
                Some(100.0),
                Some(34.0),
                Some(99.9),
                ["99.9", "100.0", "34ms", "99.9G", "4096"],
            ),
            (
                Some(8192),
                Some(100.0),
                Some(999.9),
                Some(512.4),
                Some(100.0),
                ["100.0", "999.9", "512ms", "100.0G", "8192"],
            ),
            (
                Some(16384),
                Some(999.9),
                Some(1000.0),
                Some(12345678.0),
                Some(999.9),
                ["999.9", "1000.0", "12345678ms", "999.9G", "16384"],
            ),
            (
                Some(32768),
                Some(1000.0),
                Some(9999.9),
                Some(0.0),
                Some(1000.0),
                ["1000.0", "9999.9", "0ms", "1000.0G", "32768"],
            ),
            (
                Some(65536),
                None,
                None,
                None,
                None,
                ["", "", "—", "", "65536"],
            ),
            (
                Some(131072),
                Some(999.96),
                None,
                None,
                Some(9.96),
                ["1000.0", "", "—", "10.0G", "131072"],
            ),
            (
                Some(262144),
                None,
                None,
                None,
                None,
                ["", "", "—", "", "262144"],
            ),
            (
                Some(1_048_576),
                None,
                None,
                None,
                None,
                ["", "", "—", "", "1048576"],
            ),
            (
                Some(u32::MAX),
                None,
                None,
                None,
                None,
                ["", "", "—", "", "4294967295"],
            ),
            (
                None,
                Some(f64::MAX),
                None,
                None,
                None,
                ["…", "", "—", "", ""],
            ),
            (
                None,
                Some(123456.0),
                None,
                Some(1234567890.0),
                None,
                ["123456.0", "", "1234567890ms", "", ""],
            ),
            (
                None,
                Some(1234567.0),
                None,
                None,
                None,
                ["1234567.0", "", "—", "", ""],
            ),
            (
                None,
                Some(12345678.0),
                None,
                None,
                None,
                ["12345678.0", "", "—", "", ""],
            ),
        ];
        app.bench_entries = fixtures
            .iter()
            .enumerate()
            .map(|(i, &(ctx, out, total, timing, vram, _))| {
                let (id, model, engine, user, verified) = match i {
                    0 => ("local:run", "Native", "ollama", "you", true),
                    1 => (
                        "community:run",
                        "組織/模型模型模型模型模型模型模型模型模型模型",
                        "llamacpp",
                        "合作使用者很長",
                        true,
                    ),
                    2 => (
                        "external",
                        "org/Historical",
                        "vllm",
                        "ordinary-contributor",
                        false,
                    ),
                    3 => ("external", "Sized", "ollama", "exactly8", false),
                    _ => ("external", "Missing", "vllm", "", false),
                };
                let mut entry = bench_entry(id, model, engine, user);
                entry.user.as_mut().unwrap().verified = Some(verified);
                if i >= 4 {
                    entry.user = None;
                }
                if i == 4 {
                    entry.engine.as_mut().unwrap().quantization = "ＡＢＣＤ".to_owned();
                }
                entry.context_length = ctx;
                entry.tok_s_out = out;
                entry.tok_s_total = total;
                entry.ttft_ms = timing;
                entry.peak_vram_gb = vram;
                entry
            })
            .collect();

        for width in 72..=160 {
            // Keep the leaderboard's body height unchanged when the system header wraps at narrow widths.
            let header_extra =
                crate::tui_ui::app_layout(&app, ratatui::layout::Rect::new(0, 0, width, 30))[0]
                    .height
                    .saturating_sub(4);
            let mut term = Terminal::new(TestBackend::new(width, 30 + header_extra)).unwrap();
            term.draw(|frame| crate::tui_ui::draw(frame, &mut app))
                .unwrap();
            let buffer = term.backend().buffer();
            // Match each header in terminal cells, independent of the column allocator.
            let find = |row: &[ratatui::buffer::Cell], label: &str| {
                row.windows(label.len()).position(|cells| {
                    cells
                        .iter()
                        .map(|cell| cell.symbol())
                        .eq(label.split("").filter(|s| !s.is_empty()))
                })
            };
            let row_width = usize::from(width);
            let (header_y, header) = buffer
                .content
                .chunks(row_width)
                .enumerate()
                .find(|(_, row)| find(row, "Ctx").is_some() && find(row, "TTFT /").is_some())
                .unwrap_or_else(|| panic!("leaderboard header at {width} columns"));
            let starts = [
                "Model", "Eng", "Quant", "tok/s", "Tot/s", "TTFT /", "VRAM", "Ctx", "User",
            ]
            .map(|label| {
                find(header, label).unwrap_or_else(|| panic!("{label} at {width} columns"))
            });
            let first_y = header_y + if width < 120 { 2 } else { 1 };
            for (i, (_, _, _, _, _, expected)) in fixtures.iter().enumerate() {
                let y = first_y + i;
                let row = &buffer.content[y * row_width..(y + 1) * row_width];
                let cell = |column: usize| {
                    let end = starts
                        .get(column + 1)
                        .map_or(row_width - 1, |next| next - 1);
                    row[starts[column]..end]
                        .iter()
                        .map(|cell| cell.symbol())
                        .collect::<String>()
                };
                for (j, value) in expected.iter().enumerate() {
                    let value = match (i, j) {
                        (11..=13, 0) if usize::from(width) < 74 + i - 11 => "…",
                        (11, 2) if width == 72 || (74..77).contains(&width) => "…",
                        _ => *value,
                    };
                    assert_eq!(
                        cell(j + 3).trim(),
                        value,
                        "width {width}, row {i}, numeric column {j}: {}",
                        row.iter().map(|cell| cell.symbol()).collect::<String>(),
                    );
                }
                let quant = cell(2);
                if i == 4 {
                    let rendered: String = quant.chars().filter(|c| *c != ' ').collect();
                    assert_eq!(
                        rendered,
                        if width < 100 {
                            "ＡＢ…"
                        } else {
                            "ＡＢＣＤ"
                        }
                    );
                } else {
                    assert_eq!(
                        quant.trim(),
                        "Q4_K_M",
                        "quantization at width {width}, row {i}"
                    );
                }
                let name = match i {
                    0 | 3 => "ollama",
                    1 => "llamacpp",
                    _ => "vllm",
                };
                let engine_width = starts[2] - starts[1] - 1;
                let engine = cell(1);
                if name.len() <= engine_width {
                    assert_eq!(engine.trim(), name);
                } else {
                    assert_eq!(engine.trim(), format!("{}…", &name[..engine_width - 1]));
                }
                let user = cell(8);
                match i {
                    0 => {
                        assert_eq!(user.trim(), "you *");
                        assert_eq!(row[starts[8]].fg, theme.accent);
                    }
                    1 => {
                        assert!(
                            user.trim().ends_with(" *"),
                            "verified user at {width}: {user:?}"
                        );
                        assert_eq!(row[starts[8]].fg, theme.info);
                        assert!(cell(0).starts_with("組"), "wide character at {width}");
                    }
                    2 => {
                        assert!(user.starts_with("ord") && user.trim().ends_with('…'));
                        assert_eq!(row[starts[8]].fg, theme.fg);
                    }
                    3 => assert_eq!(user.trim(), "exactly8"),
                    _ => assert_eq!(user.trim(), "anon"),
                }
                assert_eq!(
                    row[row_width - 1].symbol(),
                    "│",
                    "right border at width {width}"
                );
                for &x in &starts[1..] {
                    assert_eq!(
                        row[x - 1].symbol(),
                        " ",
                        "column separator at width {width}"
                    );
                }
            }
        }
    }

    #[test]
    fn bench_search_filters_by_model_engine_and_user() {
        let mut app = test_app();
        app.bench_entries = vec![
            bench_entry("1", "meta-llama/Llama-3.1-8B", "ollama", "alice"),
            bench_entry("2", "Qwen/Qwen2.5-7B", "llama.cpp", "bob"),
            bench_entry("3", "meta-llama/Llama-3.1-70B", "vllm", "carol"),
        ];

        // Empty query shows everything
        assert_eq!(app.bench_visible_indices(), vec![0, 1, 2]);

        // Case-insensitive substring on the model id
        app.bench_search_query = "LLAMA-3.1".to_string();
        assert_eq!(app.bench_visible_indices(), vec![0, 2]);

        // AND across space-separated terms (model + engine)
        app.bench_search_query = "llama-3.1 vllm".to_string();
        assert_eq!(app.bench_visible_indices(), vec![2]);

        // Username matches too
        app.bench_search_query = "bob".to_string();
        assert_eq!(app.bench_visible_indices(), vec![1]);

        app.bench_search_query = "nomatch".to_string();
        assert!(app.bench_visible_indices().is_empty());
    }

    #[test]
    fn advanced_range_labels_spell_out_active_ranges() {
        let mut app = test_app();
        assert!(app.advanced_range_labels().is_empty());

        app.filter_params_max_input = "2".to_string();
        assert_eq!(app.advanced_range_labels(), vec!["≤2B"]);

        app.filter_params_min_input = "7".to_string();
        app.filter_params_max_input = "30".to_string();
        app.filter_mem_pct_min_input = "50".to_string();
        assert_eq!(app.advanced_range_labels(), vec!["7–30B", "mem≥50%"]);
    }

    #[test]
    fn closing_benchmarks_resets_simulated_card_and_cached_rows() {
        let mut app = test_app();
        app.bench_hw_label = Some("RTX 5080 (16 GB)".to_string());
        app.bench_entries = vec![bench_entry("1", "Qwen/Qwen3.6-35B-A3B", "llama.cpp", "bob")];
        app.bench_total = 12;
        app.bench_cursor = 1;

        app.close_benchmarks();
        assert!(app.bench_hw_label.is_none());
        assert!(app.bench_entries.is_empty());
        assert_eq!(app.bench_total, 0);
        assert_eq!(app.bench_cursor, 0);

        // Without a simulated card the cached board is kept.
        app.bench_entries = vec![bench_entry("1", "Qwen/Qwen3.6-35B-A3B", "llama.cpp", "bob")];
        app.close_benchmarks();
        assert_eq!(app.bench_entries.len(), 1);
    }

    #[test]
    fn bench_search_edits_reset_cursor_and_clear_restores() {
        let mut app = test_app();
        app.bench_entries = vec![
            bench_entry("1", "meta-llama/Llama-3.1-8B", "ollama", "alice"),
            bench_entry("2", "Qwen/Qwen2.5-7B", "llama.cpp", "bob"),
        ];
        app.bench_cursor = 1;
        app.bench_search_start();
        assert!(app.bench_search_active);

        app.bench_search_input('q');
        app.bench_search_input('w');
        assert_eq!(app.bench_cursor, 0);
        assert_eq!(app.bench_visible_indices(), vec![1]);

        // Cursor moves are bounded by the filtered list, not all entries
        app.bench_move_down();
        assert_eq!(app.bench_cursor, 0);

        app.bench_search_accept();
        assert!(!app.bench_search_active);
        assert_eq!(app.bench_search_query, "qw");

        app.bench_search_clear();
        assert!(app.bench_search_query.is_empty());
        assert_eq!(app.bench_visible_indices(), vec![0, 1]);
    }

    #[test]
    fn multi_term_search_matches_capabilities_and_gguf_sources() {
        use llmfit_core::models::{Capability, GgufSource};

        let mut app = test_app();

        let mut fit_a = test_fit("generic-model-a", FitLevel::Good, 80.0);
        fit_a.model.provider = "Meta".to_string();
        fit_a.model.capabilities = vec![Capability::Vision];
        fit_a.model.gguf_sources = vec![GgufSource {
            repo: "bartowski/model-a-GGUF".to_string(),
            provider: "HuggingFace".to_string(),
            has_mmproj: None,
        }];

        let mut fit_b = test_fit("generic-model-b", FitLevel::Good, 80.0);
        fit_b.model.provider = "Meta".to_string();
        fit_b.model.capabilities = vec![Capability::Audio];
        fit_b.model.gguf_sources = vec![];

        app.all_fits = vec![fit_a, fit_b];
        app.providers = vec!["Meta".to_string()];
        app.selected_providers = vec![true];

        // Multi-term query matching across provider, capabilities, and gguf_sources
        app.search_query = "meta vision bartowski".to_string();
        app.apply_filters();

        assert_eq!(app.filtered_fits.len(), 1);
        assert_eq!(app.filtered_fits[0], 0);

        // Multi-term query matching provider and audio capability
        app.search_query = "meta audio".to_string();
        app.apply_filters();

        assert_eq!(app.filtered_fits.len(), 1);
        assert_eq!(app.filtered_fits[0], 1);
    }

    #[test]
    #[ignore = "benchmark test for manual invocation via cargo test -- --ignored"]
    fn test_benchmark_apply_filters_performance() {
        use std::time::{Duration, Instant};
        let mut app = test_app();

        // Build 100 model fits with realistic capabilities and gguf sources
        let mut fits = Vec::with_capacity(100);
        for i in 0..100 {
            let mut fit = test_fit(
                &format!(
                    "provider_{}/model-family-{}-{}",
                    i % 5,
                    i,
                    if i % 2 == 0 { "instruct" } else { "coder" }
                ),
                FitLevel::Good,
                80.0,
            );
            fit.model.provider = format!("Provider_{}", i % 4);
            fit.model.parameter_count = format!("{}B", (i % 70) + 1);
            fit.model.license = Some(format!("License-Type-{}", i % 3));
            fit.model.gguf_sources = vec![
                llmfit_core::models::GgufSource {
                    repo: format!("TheBloke/Model-{}-GGUF", i),
                    provider: "HuggingFace".to_string(),
                    has_mmproj: None,
                },
                llmfit_core::models::GgufSource {
                    repo: format!("bartowski/Model-{}-GGUF", i),
                    provider: "HuggingFace".to_string(),
                    has_mmproj: None,
                },
            ];
            fits.push(fit);
        }
        app.all_fits = fits;
        app.providers = (0..5).map(|p| format!("Provider_{}", p)).collect();
        app.selected_providers = vec![true; 5];

        let queries = vec![
            "llama",
            "7b",
            "coder",
            "instruct",
            "license",
            "thebloke",
            "gguf",
            "provider_1",
            "model-family",
            "80b",
        ];

        let iterations = 1000;
        let start = Instant::now();
        for i in 0..iterations {
            app.search_query = queries[i % queries.len()].to_string();
            app.apply_filters();
        }
        let elapsed = start.elapsed();
        eprintln!(
            "--- BENCHMARK RESULTS --- Iterations: {}, Total Time: {:?}, Avg per pass: {:?}",
            iterations,
            elapsed,
            elapsed / iterations as u32
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "Filter performance regressed: 1,000 passes took {:?}",
            elapsed
        );
    }

    fn bench_result(model: &str) -> quality::ModelQualityResult {
        quality::ModelQualityResult {
            model: model.to_string(),
            provider: "ollama".to_string(),
            roles: vec![quality::RoleScore {
                role: "coding".to_string(),
                quality: 7.0,
                speed: 50.0,
                composite: 7.5,
                test_count: 1,
            }],
            test_results: Vec::new(),
            overall_quality: 7.0,
            overall_speed: 50.0,
            overall_composite: 7.5,
        }
    }

    fn fake_response() -> quality::InferenceResponse {
        quality::InferenceResponse {
            text: "def f():\n    return 1".to_string(),
            eval_count: 8,
            tok_per_sec: 40.0,
            ttft_ms: Some(5.0),
            wall_time_sec: 0.2,
        }
    }

    fn bench_cache_test_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "llmfit-bench-cache-{}-{}.json",
            name,
            std::process::id()
        ))
    }

    fn ollama_target(model: &str) -> BenchTarget {
        BenchTarget::Ollama {
            url: "http://localhost:11434".to_string(),
            model: model.to_string(),
        }
    }

    fn lmstudio_target(model: &str) -> BenchTarget {
        BenchTarget::LmStudio {
            url: "http://127.0.0.1:1234".to_string(),
            model: model.to_string(),
        }
    }

    fn app_with_ollama_models(models: &[&str]) -> App {
        let mut app = test_app();
        app.installed.ollama = models.iter().map(|m| m.to_string()).collect();
        app.bench_targets = models.iter().map(|m| ollama_target(m)).collect();
        app.ollama_bench_matches_by_tag = models
            .iter()
            .map(|model| {
                let tag = model.to_lowercase();
                (tag.clone(), HashSet::from([tag]))
            })
            .collect();
        app.ollama_available = true;
        app
    }

    #[test]
    fn inference_bench_uses_only_actual_ollama_tags() {
        let mut app = app_with_ollama_models(&["q38-iq2:latest", "q38-iq2:27b", "q38-iq2:27.3b"]);
        app.bench_targets = ["q38-iq2:latest", "q38-iq2", "other:3b"]
            .map(ollama_target)
            .to_vec();

        assert_eq!(app.installed_bench_models(), vec!["other:3b", "q38-iq2"]);
        let rows: Vec<String> = app
            .bench_status_rows(1)
            .into_iter()
            .map(|row| row.name)
            .collect();
        assert_eq!(rows, vec!["other:3b", "q38-iq2"]);
    }

    #[test]
    fn bench_lists_every_provider_and_keeps_equal_names_apart() {
        let mut app = test_app();
        app.bench_targets = vec![
            lmstudio_target("qwen3"),
            ollama_target("qwen3:latest"),
            BenchTarget::VLlm {
                url: "http://localhost:8000".to_string(),
                model: "Qwen/Qwen3-8B".to_string(),
            },
        ];

        assert_eq!(
            app.installed_bench_models(),
            vec!["Qwen/Qwen3-8B (vllm)", "qwen3", "qwen3 (lmstudio)"]
        );
    }

    #[test]
    fn an_ollama_tag_with_capitals_keeps_the_result_cached_under_its_lowercase_name() {
        // Before other providers were listed, the bench took its Ollama tags
        // lowercased, and wrote its cache with them.
        let path = bench_cache_test_path("mixed-case-tag");
        let old_name = "hf.co/org/model-gguf:q4_k_m";
        let cache = serde_json::json!({
            "models_hash": format!("{:?}", vec![old_name]),
            "results": [bench_result(old_name)],
            "routing": quality::compute_routing(&[bench_result(old_name)]),
            "runner_ups": [],
            "skipped": [],
        });
        std::fs::write(&path, serde_json::to_string(&cache).unwrap()).unwrap();

        let mut app = test_app();
        let target = ollama_target("hf.co/Org/Model-GGUF:Q4_K_M");
        app.bench_targets = vec![target.clone(), ollama_target("other:3b")];
        let loaded = app.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            loaded,
            BenchCacheLoad::Partial(vec!["other:3b".to_string()])
        );
        assert_eq!(result_models(&app), vec![old_name]);
        assert!(app.bench_is_served(old_name));
        // Ollama is still asked for the tag as it lists it.
        assert_eq!(target.model(), "hf.co/Org/Model-GGUF:Q4_K_M");
        assert_eq!(bench_target_label(&target), old_name);
    }

    #[test]
    fn o_finds_the_sizes_of_an_ollama_tag_with_capitals() {
        // The 14B distill is told from the 671B model by the names inferred
        // from its tag, which are kept under the lowercased tag.
        let mut app = test_app();
        app.bench_targets = vec![ollama_target("DeepSeek-R1:14b")];
        app.ollama_bench_matches_by_tag.insert(
            "deepseek-r1:14b".to_string(),
            HashSet::from(["deepseek-r1:14b".to_string()]),
        );
        let mut r1 = test_fit("deepseek-ai/DeepSeek-R1", FitLevel::Good, 90.0);
        r1.model.parameters_raw = Some(684_500_000_000);
        r1.installed = true;
        app.all_fits = vec![r1];
        app.filtered_fits = vec![0];
        app.search_query = "deepseek".to_string();

        assert_eq!(app.bench_listed_models(), Some(Vec::new()));
    }

    #[test]
    fn bench_worker_runs_each_model_on_its_own_provider() {
        let config = quality::default_quality_config();
        let (tx, rx) = mpsc::channel();
        let targets = [ollama_target("qwen3:latest"), lmstudio_target("qwen3")];
        let asked = std::sync::Mutex::new(Vec::new());

        run_bench_worker(
            &targets,
            &config,
            &AtomicBool::new(false),
            &tx,
            |target, _, _, _| {
                let mut asked = asked.lock().unwrap();
                if asked.last() != Some(target) {
                    asked.push(target.clone());
                }
                Ok(fake_response())
            },
        );

        assert_eq!(*asked.lock().unwrap(), targets);
        let done: Vec<(String, String)> = rx
            .try_iter()
            .filter_map(|m| match m {
                BenchMsg::ModelDone(r) => Some((r.model, r.provider)),
                _ => None,
            })
            .collect();
        assert_eq!(
            done,
            vec![
                ("qwen3".to_string(), "ollama".to_string()),
                ("qwen3 (lmstudio)".to_string(), "lmstudio".to_string()),
            ]
        );
    }

    #[test]
    fn unloading_an_lmstudio_model_keeps_its_result_but_does_not_run_it() {
        let path = bench_cache_test_path("lmstudio-unloaded");
        let mut writer = test_app();
        writer.bench_targets = vec![lmstudio_target("first")];
        writer.bench_results = vec![bench_result("first (lmstudio)")];
        writer.write_bench_cache(&path);

        let mut reader = test_app();
        reader.bench_targets = vec![lmstudio_target("second")];
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            loaded,
            BenchCacheLoad::Partial(vec!["second (lmstudio)".to_string()])
        );
        assert_eq!(result_models(&reader), vec!["first (lmstudio)"]);
        assert_eq!(reader.bench_routing[0].model, "first (lmstudio)");
        let rows: Vec<&str> = reader
            .bench_model_status
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(rows, vec!["first (lmstudio)", "second (lmstudio)"]);
        assert!(!reader.bench_is_served("first (lmstudio)"));

        // A full run covers what is served and leaves the other result alone.
        let included = reader.bench_included_models();
        assert_eq!(included, vec!["second (lmstudio)"]);
        reader.keep_results_outside_run(&included);
        assert_eq!(result_models(&reader), vec!["first (lmstudio)"]);

        // There is nothing to skip on a model no provider serves.
        reader.bench_selected_row = 0;
        assert!(!reader.toggle_selected_bench_skip());
        assert!(reader.bench_skipped.is_empty());
    }

    /// `first` has a result and is not served any more, `second` is served
    /// and has none. `first` is selected.
    fn app_with_a_model_that_is_not_running() -> App {
        let mut app = test_app();
        app.show_bench = true;
        app.bench_targets = vec![lmstudio_target("second")];
        app.bench_results = vec![bench_result("first (lmstudio)")];
        app.bench_responses
            .insert("first (lmstudio)".to_string(), vec!["answer".to_string()]);
        app.bench_skipped.insert("first (lmstudio)".to_string());
        app.bench_routing = quality::compute_routing(&app.bench_results);
        app.bench_runner_ups = quality::compute_runner_ups(&app.bench_results);
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_selected_row = 0;
        app
    }

    #[test]
    fn x_forgets_the_selected_model_that_is_not_running() {
        let mut app = app_with_a_model_that_is_not_running();
        assert_eq!(app.bench_routing[0].model, "first (lmstudio)");
        let keys = crate::tui_ui::bench_selection_keys(&app).expect("selection keys");
        assert!(keys.contains("x:forget"), "{keys}");
        assert!(!keys.contains("Space"), "{keys}");

        assert!(app.forget_selected_bench_model());

        assert!(app.bench_results.is_empty());
        assert!(app.bench_responses.is_empty());
        assert!(app.bench_skipped.is_empty());
        assert!(app.bench_routing.is_empty());
        assert!(app.bench_runner_ups.is_empty());
        let rows: Vec<&str> = app
            .bench_model_status
            .iter()
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(rows, vec!["second (lmstudio)"]);
        assert_eq!(app.bench_progress, "first (lmstudio) forgotten");

        // What is selected now is served: there is nothing to forget.
        let keys = crate::tui_ui::bench_selection_keys(&app).expect("selection keys");
        assert!(!keys.contains("x:forget"), "{keys}");
        assert!(!app.forget_selected_bench_model());
        assert_eq!(app.bench_model_status.len(), 1);
        assert_eq!(
            app.bench_progress,
            "second (lmstudio) is running: x forgets a model that is not"
        );
    }

    #[test]
    fn forgetting_the_last_row_selects_the_row_above() {
        let mut app = test_app();
        app.bench_targets = vec![lmstudio_target("a")];
        app.bench_results = vec![bench_result("b (lmstudio)")];
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_selected_row = 1;

        assert!(app.forget_selected_bench_model());
        assert_eq!(app.bench_selected_row, 0);
    }

    #[test]
    fn a_forgotten_model_is_not_in_the_saved_cache() {
        let path = bench_cache_test_path("forgotten");
        let mut app = app_with_a_model_that_is_not_running();
        app.write_bench_cache(&path);

        assert!(app.forget_selected_bench_model());
        app.write_bench_cache(&path);
        let mut restarted = test_app();
        restarted.bench_targets = vec![lmstudio_target("second")];
        restarted.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert!(restarted.bench_results.is_empty());
        assert!(restarted.bench_routing.is_empty());
        assert_eq!(restarted.bench_model_status.len(), 1);
    }

    #[test]
    fn nothing_is_forgotten_during_a_run() {
        let mut app = app_with_a_model_that_is_not_running();
        app.bench_running = true;

        assert!(!app.forget_selected_bench_model());
        assert_eq!(app.bench_results.len(), 1);
        assert!(app.bench_progress.starts_with("Stop the run"));
    }

    #[test]
    fn nothing_is_forgotten_while_the_providers_are_being_checked() {
        // The model was loaded again since the view last looked, so the
        // list of served models that `x` would go by is out of date.
        let mut app = app_with_a_model_that_is_not_running();
        let (release, wait) = mpsc::channel::<()>();
        app.start_bench_discovery(BenchAction::Open, move || {
            let _ = wait.recv();
            vec![lmstudio_target("first")]
        });
        assert!(app.bench_discovering());

        assert!(!app.forget_selected_bench_model());
        assert_eq!(result_models(&app), vec!["first (lmstudio)"]);
        assert!(app.bench_progress.starts_with("Looking for models"));
        drop(release);
    }

    #[test]
    fn ollama_results_survive_while_ollama_is_not_running() {
        let path = bench_cache_test_path("ollama-stopped");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a")];
        writer.bench_skipped.insert("b".to_string());
        writer.write_bench_cache(&path);

        let mut reader = test_app();
        reader.bench_targets = vec![lmstudio_target("c")];
        reader.read_bench_cache(&path);
        assert_eq!(result_models(&reader), vec!["a"]);

        let mut ollama_back = app_with_ollama_models(&["a", "b"]);
        let loaded = ollama_back.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert!(ollama_back.bench_skipped.contains("b"));
    }

    /// Tick until the discovery thread has answered.
    fn finish_bench_discovery(app: &mut App) {
        for _ in 0..500 {
            app.tick_bench();
            if !app.bench_discovering() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("bench discovery did not finish");
    }

    #[test]
    fn bench_discovery_runs_off_the_ui_thread() {
        let mut app = test_app();
        app.show_bench = true;
        app.bench_results = vec![bench_result("qwen3 (lmstudio)")];
        let (release, wait) = mpsc::channel::<()>();

        app.start_bench_discovery(BenchAction::RunPending, move || {
            let _ = wait.recv();
            vec![lmstudio_target("qwen3")]
        });
        app.tick_bench();
        assert!(app.bench_discovering());
        assert!(app.installed_bench_models().is_empty());

        release.send(()).unwrap();
        finish_bench_discovery(&mut app);
        assert_eq!(app.installed_bench_models(), vec!["qwen3 (lmstudio)"]);
        assert_eq!(app.bench_model_status.len(), 1);
        assert_eq!(app.bench_progress, "Every model has a result (I to re-run)");
    }

    #[test]
    fn c_forgets_a_removed_model_in_the_routing_and_the_cache_with_nothing_left_to_run() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.show_bench = true;
        let mut best = bench_result("a");
        best.roles[0].composite = 9.0;
        app.bench_results = vec![best, bench_result("b")];
        app.bench_routing = quality::compute_routing(&app.bench_results);
        app.bench_runner_ups = quality::compute_runner_ups(&app.bench_results);
        assert_eq!(app.bench_routing[0].model, "a");

        let path = bench_cache_test_path("removal-found-by-c");
        app.write_bench_cache(&path);

        app.apply_bench_discovery(
            BenchAction::RunPending,
            vec![ollama_target("b")],
            Some(&path),
        );
        let saved: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(!app.bench_running);
        assert_eq!(result_models(&app), vec!["b"]);
        assert_eq!(app.bench_routing[0].model, "b");
        assert!(app.bench_runner_ups.iter().all(|r| r.model != "a"));
        // The cache file forgets the model as well.
        let saved_models = |key: &str| -> Vec<String> {
            saved[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["model"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(saved_models("results"), vec!["b"]);
        assert_eq!(saved_models("routing"), vec!["b"]);
    }

    #[test]
    fn opening_the_cluster_plan_drops_the_discovery_in_flight() {
        let mut app = test_app();
        app.show_bench = true;
        // Nothing would be pending, so an answer that got through would
        // only show: this test starts no run either way.
        app.bench_results = vec![bench_result("qwen3 (lmstudio)")];
        app.start_bench_discovery(BenchAction::RunPending, || vec![lmstudio_target("qwen3")]);

        app.open_cluster_plan();
        std::thread::sleep(std::time::Duration::from_millis(50));
        app.tick_bench();

        assert!(!app.show_bench);
        assert!(!app.bench_discovering());
        assert!(app.bench_targets.is_empty());
        assert!(app.bench_model_status.is_empty());
    }

    #[test]
    fn routing_yaml_puts_each_model_id_under_its_own_provider() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut app = test_app();
        app.show_bench = true;
        app.bench_view_mode = BenchViewMode::Routing;
        let rec = |role: &str, model: &str| quality::RoutingRecommendation {
            role: role.to_string(),
            model: model.to_string(),
            quality: 7.0,
            speed: 50.0,
            composite: 7.5,
            note: None,
        };
        app.bench_routing = vec![
            rec("coding", "qwen3 (lmstudio)"),
            rec("creative", "llama3.1:8b"),
            rec("fast", "qwen3 (lmstudio)"),
        ];

        let mut terminal = Terminal::new(TestBackend::new(140, 50)).expect("terminal");
        terminal
            .draw(|frame| crate::tui_ui::draw(frame, &mut app))
            .expect("frame");
        let rows: Vec<String> = terminal
            .backend()
            .buffer()
            .content
            .chunks(140)
            .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
            .map(|row| row.trim_matches(|c| c == '│' || c == ' ').to_string())
            .collect();
        let start = rows.iter().position(|r| r == "routing:").expect("yaml");
        assert_eq!(
            rows[start + 1..start + 6],
            [
                "lmstudio:",
                "coding: qwen3",
                "fast: qwen3",
                "ollama:",
                "creative: llama3.1:8b"
            ]
        );
    }

    #[test]
    fn closing_the_bench_view_drops_the_discovery_in_flight() {
        let mut app = test_app();
        app.show_bench = true;
        app.start_bench_discovery(BenchAction::Rerun, || vec![lmstudio_target("qwen3")]);

        app.close_bench();
        std::thread::sleep(std::time::Duration::from_millis(50));
        app.tick_bench();

        assert!(!app.bench_discovering());
        assert!(!app.bench_running);
        assert!(app.bench_targets.is_empty());
    }

    #[test]
    fn without_a_served_model_the_bench_says_so_and_names_lmstudio() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut app = test_app();
        app.show_bench = true;
        app.start_bench_discovery(BenchAction::Rerun, Vec::new);
        finish_bench_discovery(&mut app);

        assert!(!app.bench_running);
        assert_eq!(app.bench_progress, "No running provider serves a model");
        let mut terminal = Terminal::new(TestBackend::new(140, 30)).expect("terminal");
        terminal
            .draw(|frame| crate::tui_ui::draw(frame, &mut app))
            .expect("frame");
        let screen: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("load one in LM Studio"), "{screen}");
        assert!(!screen.contains("No Ollama models found"), "{screen}");
    }

    #[test]
    fn o_includes_a_listed_lmstudio_model() {
        let mut app = bench_app_with_list();
        app.bench_targets.push(lmstudio_target("llama-3.1-8b"));
        app.bench_model_status = app.bench_status_rows(1);
        app.search_query = "llama".to_string();
        app.filtered_fits = vec![0];

        assert_eq!(
            app.bench_listed_models(),
            Some(vec![
                "llama-3.1-8b (lmstudio)".to_string(),
                "llama3.1:8b".to_string()
            ])
        );
    }

    #[test]
    fn bench_only_listed_models_matches_latest_install_inferred_alias() {
        let mut app = app_with_ollama_models(&["qwen3:latest"]);
        app.installed
            .ollama
            .extend(["qwen3".to_string(), "qwen3:8b".to_string()]);
        app.ollama_bench_matches_by_tag.insert(
            "qwen3:latest".to_string(),
            HashSet::from([
                "qwen3:latest".to_string(),
                "qwen3".to_string(),
                "qwen3:8b".to_string(),
                "qwen3:8.2b".to_string(),
            ]),
        );
        let mut fit = test_fit("Qwen/Qwen3-8B", FitLevel::Good, 90.0);
        fit.model.parameter_count = "8B".to_string();
        fit.installed = true;
        app.all_fits = vec![fit];
        app.filtered_fits = vec![0];
        app.fit_filter = FitFilter::Good;
        app.bench_model_status = app.bench_status_rows(1);

        assert_eq!(app.bench_listed_models(), Some(vec!["qwen3".to_string()]));
        assert!(app.include_only_listed_models());
        assert!(app.bench_skipped.is_empty());
    }

    #[test]
    fn bench_worker_stops_between_tests_and_keeps_finished_models() {
        let config = quality::default_quality_config();
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let models = vec![ollama_target("a"), ollama_target("b")];
        let calls_on_b = std::sync::atomic::AtomicUsize::new(0);

        run_bench_worker(&models, &config, &cancel, &tx, |target, _, _, _| {
            if target.model() == "b" {
                calls_on_b.fetch_add(1, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
            }
            Ok(fake_response())
        });

        let msgs: Vec<BenchMsg> = rx.try_iter().collect();
        let done: Vec<&str> = msgs
            .iter()
            .filter_map(|m| match m {
                BenchMsg::ModelDone(r) => Some(r.model.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(done, vec!["a"]);
        assert!(matches!(msgs.last(), Some(BenchMsg::Stopped)));
        assert!(!msgs.iter().any(|m| matches!(m, BenchMsg::AllDone)));
        // The flag is read before each test, so only the test in flight on
        // "b" ran.
        assert_eq!(calls_on_b.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn bench_worker_without_cancel_finishes_every_model() {
        let config = quality::default_quality_config();
        let cancel = AtomicBool::new(false);
        let (tx, rx) = mpsc::channel();
        let models = vec![ollama_target("a"), ollama_target("b")];

        run_bench_worker(&models, &config, &cancel, &tx, |_, _, _, _| {
            Ok(fake_response())
        });

        let msgs: Vec<BenchMsg> = rx.try_iter().collect();
        let done = msgs
            .iter()
            .filter(|m| matches!(m, BenchMsg::ModelDone(_)))
            .count();
        assert_eq!(done, 2);
        assert!(matches!(msgs.last(), Some(BenchMsg::AllDone)));
        assert!(!msgs.iter().any(|m| matches!(m, BenchMsg::Stopped)));
    }

    #[test]
    fn partial_bench_cache_resumes_only_models_without_a_result() {
        let path = bench_cache_test_path("partial");
        let mut writer = app_with_ollama_models(&["b", "a:latest", "c"]);
        writer.bench_results = vec![bench_result("a")];
        writer.write_bench_cache(&path);
        assert!(!path.with_extension("json.tmp").exists());

        let mut reader = app_with_ollama_models(&["a:latest", "c", "b"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            loaded,
            BenchCacheLoad::Partial(vec!["b".to_string(), "c".to_string()])
        );
        assert_eq!(reader.bench_results.len(), 1);
        let states: Vec<(&str, BenchModelState)> = reader
            .bench_model_status
            .iter()
            .map(|m| (m.name.as_str(), m.state))
            .collect();
        assert_eq!(
            states,
            vec![
                ("a", BenchModelState::Complete),
                ("b", BenchModelState::Pending),
                ("c", BenchModelState::Pending),
            ]
        );
    }

    #[test]
    fn complete_bench_cache_loads_and_fills_missing_routing() {
        let path = bench_cache_test_path("complete");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a"), bench_result("b")];
        // Saved after the last ModelDone, before AllDone computed routing.
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a", "b"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert!(!reader.bench_routing.is_empty());
        assert!(reader.bench_progress.contains("I to re-run"));
    }

    fn result_models(app: &App) -> Vec<&str> {
        app.bench_results.iter().map(|r| r.model.as_str()).collect()
    }

    #[test]
    fn installing_a_model_keeps_the_results_and_leaves_it_pending() {
        let path = bench_cache_test_path("model-added");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a"), bench_result("b")];
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a", "b", "c"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Partial(vec!["c".to_string()]));
        assert_eq!(result_models(&reader), vec!["a", "b"]);
        assert!(!reader.bench_routing.is_empty());
    }

    #[test]
    fn removing_a_model_drops_its_result_and_its_routing() {
        let path = bench_cache_test_path("model-removed");
        let mut best = bench_result("b");
        best.roles[0].composite = 9.0;
        best.overall_composite = 9.0;
        let mut writer = app_with_ollama_models(&["a", "b", "c"]);
        writer.bench_results = vec![bench_result("a"), best, bench_result("c")];
        writer.bench_routing = quality::compute_routing(&writer.bench_results);
        writer.bench_runner_ups = quality::compute_runner_ups(&writer.bench_results);
        assert_eq!(writer.bench_routing[0].model, "b");
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a", "c"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert_eq!(result_models(&reader), vec!["a", "c"]);
        assert!(!reader.bench_routing.is_empty());
        assert!(reader.bench_routing.iter().all(|r| r.model != "b"));
        assert!(reader.bench_runner_ups.iter().all(|r| r.model != "b"));
    }

    #[test]
    fn cache_drops_inferred_aliases_after_latest_tag_becomes_the_bench_set() {
        let path = bench_cache_test_path("latest-alias-removed");
        let mut reader = app_with_ollama_models(&["qwen3:latest"]);
        reader
            .installed
            .ollama
            .extend(["qwen3".to_string(), "qwen3:8b".to_string()]);

        // This is the key written by the earlier cache format, which based
        // its benchmark set on the catalog-matching names.
        let mut old_models: Vec<String> = reader
            .installed
            .ollama
            .iter()
            .map(|model| model.strip_suffix(":latest").unwrap_or(model).to_string())
            .collect();
        old_models.sort();
        let stale_result = bench_result("qwen3:8b");
        let cache = serde_json::json!({
            "models_hash": format!("{:?}", old_models),
            "results": [stale_result],
            "routing": quality::compute_routing(&[bench_result("qwen3:8b")]),
            "runner_ups": quality::compute_runner_ups(&[bench_result("qwen3:8b")]),
            "skipped": ["qwen3:8b"],
        });
        std::fs::write(&path, serde_json::to_string(&cache).unwrap()).unwrap();

        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Partial(vec!["qwen3".to_string()]));
        assert!(result_models(&reader).is_empty());
        assert!(reader.bench_routing.is_empty());
        assert!(reader.bench_runner_ups.is_empty());
        assert!(!reader.bench_skipped.contains("qwen3:8b"));
    }

    #[test]
    fn a_removed_model_installed_again_has_no_result() {
        let path = bench_cache_test_path("model-reinstalled");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a"), bench_result("b")];
        writer.write_bench_cache(&path);

        let mut without_b = app_with_ollama_models(&["a"]);
        assert_eq!(without_b.read_bench_cache(&path), BenchCacheLoad::Complete);

        let mut with_b_again = app_with_ollama_models(&["a", "b"]);
        let loaded = with_b_again.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Partial(vec!["b".to_string()]));
        assert_eq!(result_models(&with_b_again), vec!["a"]);
    }

    #[test]
    fn swapping_models_keeps_the_rest_and_leaves_the_new_one_pending() {
        let path = bench_cache_test_path("model-swapped");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a"), bench_result("b")];
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a:latest", "c"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Partial(vec!["c".to_string()]));
        assert_eq!(result_models(&reader), vec!["a"]);
    }

    #[test]
    fn missing_or_unreadable_bench_cache_is_unusable() {
        let path = bench_cache_test_path("unreadable");
        let _ = std::fs::remove_file(&path);
        let mut app = app_with_ollama_models(&["a"]);
        assert_eq!(app.read_bench_cache(&path), BenchCacheLoad::Unusable);

        std::fs::write(&path, "not json").unwrap();
        let loaded = app.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, BenchCacheLoad::Unusable);
    }

    #[test]
    fn opening_with_pending_models_shows_them_without_starting_a_run() {
        let mut app = app_with_ollama_models(&["a", "b", "c"]);
        app.bench_results = vec![bench_result("a")];
        app.bench_model_status = app.bench_status_rows(1);

        app.show_or_start_bench(BenchCacheLoad::Partial(vec!["b".into(), "c".into()]));

        assert!(!app.bench_running);
        assert!(app.bench_rx.is_none());
        assert!(
            app.bench_progress
                .starts_with("2 of 3 models have no result (c to run them")
        );
        assert_eq!(app.bench_pending_models(), vec!["b", "c"]);
        assert!(app.bench_has_pending());
    }

    #[test]
    fn run_pending_with_every_result_starts_nothing() {
        let mut app = app_with_ollama_models(&["a"]);
        app.bench_results = vec![bench_result("a")];
        app.bench_model_status = app.bench_status_rows(1);

        assert!(!app.bench_has_pending());
        app.run_pending_bench();

        assert!(!app.bench_running);
        assert!(app.bench_rx.is_none());
        assert_eq!(app.bench_progress, "Every model has a result (I to re-run)");
    }

    #[test]
    fn stop_bench_sets_the_cancel_flag_of_the_running_worker() {
        let mut app = test_app();
        let cancel = Arc::new(AtomicBool::new(false));
        app.bench_cancel = Some(Arc::clone(&cancel));
        app.bench_running = true;

        app.stop_bench();

        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn stopped_message_ends_the_run_and_resets_the_model_in_flight() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_results = vec![bench_result("a")];
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_model_status[1].state = BenchModelState::Running;
        app.bench_model_status[1].roles_done = 1;
        app.bench_running = true;
        app.bench_cancel = Some(Arc::new(AtomicBool::new(true)));
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        tx.send(BenchMsg::Stopped).unwrap();

        app.tick_bench();

        assert!(!app.bench_running);
        assert!(app.bench_cancel.is_none());
        assert_eq!(app.bench_model_status[0].state, BenchModelState::Complete);
        assert_eq!(app.bench_model_status[1].state, BenchModelState::Pending);
        assert_eq!(app.bench_model_status[1].roles_done, 0);
        assert!(app.bench_progress.starts_with("Stopped: 1/2"));
        assert!(app.bench_progress.contains("c to run the rest"));
        assert_eq!(app.bench_pending_models(), vec!["b"]);
    }

    #[test]
    fn reopening_during_a_pending_stop_does_not_restart_the_run() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_results = vec![bench_result("a")];
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_running = true;
        app.bench_cancel = Some(Arc::new(AtomicBool::new(true)));
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);

        app.open_bench();
        assert!(app.show_bench);
        tx.send(BenchMsg::Stopped).unwrap();
        app.tick_bench();

        assert!(!app.bench_running);
        assert!(app.bench_cancel.is_none());
        assert_eq!(app.bench_pending_models(), vec!["b"]);
    }

    #[test]
    fn rewriting_the_bench_cache_replaces_it_whole() {
        let path = bench_cache_test_path("rewrite");
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_results = vec![bench_result("a")];
        app.write_bench_cache(&path);
        app.bench_results.push(bench_result("b"));
        app.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a", "b"]);
        let loaded = reader.read_bench_cache(&path);
        let tmp_left = path.with_extension("json.tmp").exists();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert!(!tmp_left);
    }

    fn bench_rows_app(models: &[&str], with_results: &[&str]) -> App {
        let mut app = app_with_ollama_models(models);
        app.bench_results = with_results.iter().map(|m| bench_result(m)).collect();
        app.bench_model_status = app.bench_status_rows(1);
        app
    }

    #[test]
    fn space_skips_the_selected_model_and_c_leaves_it_out() {
        let mut app = bench_rows_app(&["a", "b", "c"], &["a"]);
        app.bench_selected_row = 1;

        assert!(app.toggle_selected_bench_skip());
        assert_eq!(app.bench_skipped, BTreeSet::from(["b".to_string()]));
        assert_eq!(app.bench_pending_models(), vec!["c"]);
        assert_eq!(app.bench_included_models(), vec!["a", "c"]);
        assert_eq!(app.bench_progress, "b skipped: 2 of 3 models included");

        assert!(app.toggle_selected_bench_skip());
        assert!(app.bench_skipped.is_empty());
        assert_eq!(app.bench_pending_models(), vec!["b", "c"]);
        assert_eq!(app.bench_progress, "b included: 3 of 3 models included");
    }

    #[test]
    fn the_selection_does_not_change_during_a_run() {
        let mut app = bench_rows_app(&["a", "b"], &[]);
        app.bench_running = true;
        app.bench_selected_row = 1;

        assert!(!app.toggle_selected_bench_skip());
        assert!(!app.include_only_listed_models());
        assert!(app.bench_skipped.is_empty());
        assert!(app.bench_progress.starts_with("Stop the run"));
    }

    #[test]
    fn rerun_runs_the_included_models_and_skipped_ones_keep_their_result() {
        let mut app = bench_rows_app(&["a", "b", "c"], &["a", "b"]);
        app.bench_skipped.insert("b".to_string());
        // A result left in memory for a model that is no longer installed,
        // and a skip entry for it, as when the cache could not be read.
        app.bench_results.push(bench_result("gone"));
        app.bench_skipped.insert("gone".to_string());

        let included = app.bench_included_models();
        assert_eq!(included, vec!["a", "c"]);
        app.keep_results_outside_run(&included);
        assert_eq!(result_models(&app), vec!["b"]);
    }

    #[test]
    fn status_messages_say_that_i_leaves_skipped_models_out() {
        let mut app = bench_rows_app(&["a", "b", "c"], &["a"]);
        app.show_or_start_bench(BenchCacheLoad::Partial(vec!["b".into(), "c".into()]));
        assert!(
            app.bench_progress
                .ends_with("(c to run them, I to re-run all)")
        );

        app.bench_skipped.insert("c".to_string());
        app.bench_model_status[1].state = BenchModelState::Running;
        app.bench_running = true;
        app.bench_cancel = Some(Arc::new(AtomicBool::new(true)));
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        tx.send(BenchMsg::Stopped).unwrap();
        app.tick_bench();
        assert_eq!(
            app.bench_progress,
            "Stopped: 1/2 models done, 1 skipped (c to run the rest, I to re-run all included)"
        );
    }

    #[test]
    fn with_every_model_skipped_nothing_runs() {
        let mut app = bench_rows_app(&["a", "b"], &[]);
        app.bench_skipped = BTreeSet::from(["a".to_string(), "b".to_string()]);

        assert!(!app.bench_has_pending());
        app.run_pending_bench();
        assert_eq!(
            app.bench_progress,
            "Every model is skipped (Space to include one)"
        );
        app.rerun_bench();
        assert!(!app.bench_running);
        assert!(app.bench_rx.is_none());
        assert_eq!(
            app.bench_progress,
            "Every model is skipped (Space to include one)"
        );
    }

    #[test]
    fn run_pending_with_every_included_result_names_the_included_models() {
        let mut app = bench_rows_app(&["a", "b"], &["a"]);
        app.bench_skipped.insert("b".to_string());

        app.run_pending_bench();
        assert!(!app.bench_running);
        assert_eq!(
            app.bench_progress,
            "Every included model has a result (I to re-run)"
        );
    }

    #[test]
    fn skipped_models_round_trip_through_the_cache() {
        let path = bench_cache_test_path("skipped");
        let mut writer = app_with_ollama_models(&["a", "b", "c"]);
        writer.bench_results = vec![bench_result("a")];
        writer.bench_skipped.insert("b".to_string());
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a", "b", "c"]);
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(reader.bench_skipped, BTreeSet::from(["b".to_string()]));
        assert_eq!(loaded, BenchCacheLoad::Partial(vec!["c".to_string()]));
        reader.show_or_start_bench(loaded);
        assert_eq!(
            reader.bench_progress,
            "1 of 2 models have no result, 1 skipped (c to run them, I to re-run all included)"
        );
    }

    #[test]
    fn a_cache_written_before_skipping_includes_every_model() {
        let path = bench_cache_test_path("no-skipped-field");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a"), bench_result("b")];
        writer.write_bench_cache(&path);
        let mut cache: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        cache.as_object_mut().unwrap().remove("skipped");
        std::fs::write(&path, cache.to_string()).unwrap();

        let mut reader = app_with_ollama_models(&["a", "b"]);
        reader.bench_skipped.insert("a".to_string());
        let loaded = reader.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert!(reader.bench_skipped.is_empty());
        assert_eq!(reader.bench_progress, "Loaded from cache (I to re-run)");
    }

    #[test]
    fn an_uninstalled_skipped_model_leaves_the_skip_list() {
        let path = bench_cache_test_path("skipped-uninstalled");
        let mut writer = app_with_ollama_models(&["a", "b"]);
        writer.bench_results = vec![bench_result("a")];
        writer.bench_skipped.insert("b".to_string());
        writer.write_bench_cache(&path);

        let mut reader = app_with_ollama_models(&["a"]);
        let loaded = reader.read_bench_cache(&path);
        let rewritten: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded, BenchCacheLoad::Complete);
        assert!(reader.bench_skipped.is_empty());
        assert_eq!(rewritten["skipped"], serde_json::json!([]));
    }

    /// Two installed Ollama models; the catalog has the llama row (installed)
    /// and an unrelated one. No search or filter is set.
    fn bench_app_with_list() -> App {
        let mut app = bench_rows_app(&["llama3.1:8b", "qwen2.5:7b"], &[]);
        let mut llama = test_fit("test/llama-3.1-8b", FitLevel::Good, 90.0);
        llama.installed = true;
        let other = test_fit("test/other-model", FitLevel::Good, 80.0);
        app.all_fits = vec![llama, other];
        app.filtered_fits = vec![0, 1];
        app
    }

    #[test]
    fn o_needs_a_search_or_a_filter() {
        let mut app = bench_app_with_list();
        // Fewer rows than the catalog without any filter, as when MLX-only
        // models are hidden outside Apple Silicon.
        app.filtered_fits = vec![0];

        assert_eq!(app.bench_listed_models(), None);
        assert!(!app.include_only_listed_models());
        assert!(app.bench_skipped.is_empty());
        assert!(app.bench_progress.contains("o needs a search or a filter"));
    }

    #[test]
    fn o_includes_only_the_installed_models_the_list_shows() {
        let mut app = bench_app_with_list();
        app.search_query = "llama".to_string();
        app.filtered_fits = vec![0];
        // A Space choice that `o` replaces.
        app.bench_skipped.insert("llama3.1:8b".to_string());

        assert_eq!(
            app.bench_listed_models(),
            Some(vec!["llama3.1:8b".to_string()])
        );
        assert!(app.include_only_listed_models());
        assert_eq!(
            app.bench_skipped,
            BTreeSet::from(["qwen2.5:7b".to_string()])
        );
        assert_eq!(app.bench_included_models(), vec!["llama3.1:8b"]);
        assert!(
            app.bench_progress
                .starts_with("1 of 2 models included, the ones the list shows")
        );
    }

    #[test]
    fn o_ignores_rows_that_are_not_installed() {
        let mut app = bench_app_with_list();
        app.all_fits[0].installed = false;
        app.fit_filter = FitFilter::Good;
        app.filtered_fits = vec![0];

        assert_eq!(app.bench_listed_models(), Some(Vec::new()));
        assert!(!app.include_only_listed_models());
        assert!(app.bench_skipped.is_empty());
        assert_eq!(
            app.bench_progress,
            "The main list shows no model a running provider serves"
        );
    }

    #[test]
    fn o_leaves_out_an_installed_size_the_list_does_not_show() {
        // `deepseek-r1` is both the 671B model's tag and the family prefix of
        // the 14B distill; the Installed column tells them apart by size.
        let mut app = bench_rows_app(&["deepseek-r1:14b", "deepseek-r1:671b"], &[]);
        let mut r1 = test_fit("deepseek-ai/DeepSeek-R1", FitLevel::Good, 90.0);
        r1.model.parameters_raw = Some(684_500_000_000);
        r1.installed = true;
        let mut distill = test_fit(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            FitLevel::Good,
            80.0,
        );
        distill.model.parameters_raw = Some(14_800_000_000);
        distill.installed = true;
        app.all_fits = vec![r1, distill];
        app.search_query = "deepseek".to_string();

        app.filtered_fits = vec![0];
        assert_eq!(
            app.bench_listed_models(),
            Some(vec!["deepseek-r1:671b".to_string()])
        );
        app.filtered_fits = vec![1];
        assert_eq!(
            app.bench_listed_models(),
            Some(vec!["deepseek-r1:14b".to_string()])
        );
    }

    #[test]
    fn the_row_above_the_key_bar_names_space_and_how_many_models_o_would_include() {
        let mut app = bench_app_with_list();
        app.show_bench = true;
        let keys = crate::tui_ui::bench_selection_keys(&app).expect("selection keys");
        assert!(keys.contains("Space:skip"), "{keys}");
        assert!(keys.contains("c:run pending"), "{keys}");
        assert!(!keys.contains("o:"), "{keys}");
        let (bar, _) = crate::tui_ui::status_keys_and_mode(&app);
        assert_eq!(bar, " j/k:select  Enter:detail  r:routing  I:rerun  q:back");

        app.search_query = "llama".to_string();
        app.filtered_fits = vec![0];
        app.bench_skipped.insert("llama3.1:8b".to_string());
        let keys = crate::tui_ui::bench_selection_keys(&app).expect("selection keys");
        assert!(keys.contains("Space:include"), "{keys}");
        assert!(keys.contains("o:only the 1 listed"), "{keys}");

        // Once only the listed model is included, `o` would change nothing.
        app.bench_skipped = BTreeSet::from(["qwen2.5:7b".to_string()]);
        let keys = crate::tui_ui::bench_selection_keys(&app).expect("selection keys");
        assert!(!keys.contains("o:"), "{keys}");

        // Not during a run, nor outside the results table.
        app.bench_running = true;
        assert_eq!(crate::tui_ui::bench_selection_keys(&app), None);
        app.bench_running = false;
        app.bench_show_detail = true;
        assert_eq!(crate::tui_ui::bench_selection_keys(&app), None);
        app.bench_show_detail = false;
        app.bench_view_mode = BenchViewMode::Routing;
        assert_eq!(crate::tui_ui::bench_selection_keys(&app), None);
        app.bench_view_mode = BenchViewMode::Results;
        app.bench_confirm_quit = true;
        assert_eq!(crate::tui_ui::bench_selection_keys(&app), None);
    }

    #[test]
    fn system_header_wraps_at_narrow_widths_and_returns_to_compact_when_wide() {
        use ratatui::{Terminal, backend::TestBackend, layout::Rect};
        let mut app = test_app();
        let render = |app: &mut App, width: u16, height: u16| -> (Vec<String>, u16) {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
            terminal
                .draw(|frame| crate::tui_ui::draw(frame, app))
                .expect("frame");
            let rows = terminal
                .backend()
                .buffer()
                .content
                .chunks(usize::from(width))
                .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
                .collect::<Vec<_>>();
            let header = crate::tui_ui::app_layout(app, Rect::new(0, 0, width, height))[0].height;
            (rows, header)
        };
        let fields = [
            "CPU:",
            "RAM:",
            "GPU:",
            "Ollama:",
            "MLX:",
            "llama.cpp:",
            "Docker:",
            "LM Studio:",
            "vLLM:",
            "RamaLama:",
        ];
        for width in [60u16, 80, 100] {
            let (rows, header) = render(&mut app, width, 30);
            assert!(header > 4, "header should wrap at {width} columns");
            for field in fields {
                assert!(
                    rows.iter().any(|row| row.contains(field)),
                    "{field} missing at {width} columns"
                );
            }
        }
        // A wide terminal keeps the compact two-row layout: hardware on one row, providers on the next.
        let (rows, header) = render(&mut app, 200, 30);
        assert_eq!(header, 4);
        assert!(
            rows[1].contains("CPU:") && rows[1].contains("RAM:") && rows[1].contains("GPU:"),
            "{}",
            rows[1]
        );
        assert!(
            rows[2].contains("Ollama:") && rows[2].contains("RamaLama:"),
            "{}",
            rows[2]
        );
        // Shrinking again wraps the header afresh.
        let (rows, header) = render(&mut app, 80, 30);
        assert!(header > 4 && rows.iter().any(|row| row.contains("RamaLama:")));
    }

    #[test]
    fn downloads_show_in_the_wide_table_and_always_in_the_detail_view() {
        use ratatui::{Terminal, backend::TestBackend};
        let mut app = test_app();
        let render = |app: &mut App, width: u16| -> String {
            let mut terminal = Terminal::new(TestBackend::new(width, 50)).expect("terminal");
            terminal
                .draw(|frame| crate::tui_ui::draw(frame, app))
                .expect("frame");
            terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect()
        };
        for fit in &mut app.all_fits {
            fit.model.hf_downloads = Some(7_654_321);
        }
        let wide = render(&mut app, 200);
        assert!(wide.contains("HF DLs") && wide.contains("7.7M"), "{wide}");
        assert!(!render(&mut app, 120).contains("HF DLs"));

        app.show_detail = true;
        let detail = render(&mut app, 120);
        assert!(
            detail.contains("Downloads:   7,654,321 (last 30 days)"),
            "{detail}"
        );
        for fit in &mut app.all_fits {
            fit.model.hf_downloads = None;
        }
        let detail = render(&mut app, 120);
        assert!(detail.contains("Downloads:   \u{2014}"), "{detail}");
    }

    #[test]
    fn the_selection_keys_show_in_full_at_80_columns_and_can_be_clicked() {
        use crossterm::event::KeyCode;
        use ratatui::{
            Terminal,
            backend::TestBackend,
            layout::{Position, Rect},
        };
        let mut app = bench_app_with_list();
        app.show_bench = true;
        app.search_query = "llama".to_string();
        app.filtered_fits = vec![0];
        // The longest line: Space:include, c:run pending and o together.
        app.bench_selected_row = 0;
        app.bench_skipped.insert("llama3.1:8b".to_string());

        let area = Rect::new(0, 0, 80, 24);
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).expect("terminal");
        terminal
            .draw(|f| crate::tui_ui::draw(f, &mut app))
            .expect("frame");
        let buffer = terminal.backend().buffer().clone();
        let find = |label: &str| -> Option<Position> {
            let cells = label.chars().count() as u16;
            (0..area.height).find_map(|y| {
                (0..=area.width - cells).find_map(|x| {
                    let text: String = (x..x + cells).map(|x| buffer[(x, y)].symbol()).collect();
                    (text == label).then_some(Position::new(x, y))
                })
            })
        };
        for label in [
            "Space:include",
            "c:run pending",
            "o:only the 1 listed",
            "Enter:detail",
            "I:rerun",
            "q:back",
        ] {
            assert!(
                find(label).is_some(),
                "{label} is not visible at 80 columns"
            );
        }

        let footer = crate::tui_ui::app_layout(&app, area)[3];
        let hint = |label: &str| {
            crate::tui_events::selection_hint_at(&app, footer, find(label).expect(label))
                .map(|key| key.code)
        };
        assert_eq!(hint("o:only the 1 listed"), Some(KeyCode::Char('o')));
        assert_eq!(hint("Space:include"), Some(KeyCode::Char(' ')));
        assert_eq!(hint("c:run pending"), Some(KeyCode::Char('c')));
        assert_eq!(hint("I:rerun"), None);
    }

    /// A response longer than the preview, with a tail the preview cuts.
    fn long_response() -> String {
        format!("{}THE-END", "word ".repeat(60))
    }

    fn test_result(role: &str, name: &str, response: &str) -> quality::QualityResult {
        quality::QualityResult {
            test_name: name.to_string(),
            role: role.to_string(),
            quality: 8.0,
            tok_per_sec: 40.0,
            composite: 8.0,
            response_preview: response.chars().take(BENCH_PREVIEW_CHARS).collect(),
            ttft_ms: None,
            wall_time_sec: 0.2,
            eval_tokens: 8,
            error: None,
        }
    }

    #[test]
    fn bench_worker_sends_each_test_with_its_whole_response() {
        let config = quality::default_quality_config();
        let tests_per_model: usize = config.roles.values().map(|r| r.tests.len()).sum();
        let cancel = AtomicBool::new(false);
        let (tx, rx) = mpsc::channel();
        let full = long_response();
        assert!(full.chars().count() > BENCH_PREVIEW_CHARS);

        run_bench_worker(
            &[ollama_target("a")],
            &config,
            &cancel,
            &tx,
            |_, _, _, _| {
                Ok(quality::InferenceResponse {
                    text: full.clone(),
                    ..fake_response()
                })
            },
        );

        let msgs: Vec<BenchMsg> = rx.try_iter().collect();
        let sent: Vec<(&quality::QualityResult, &String)> = msgs
            .iter()
            .filter_map(|m| match m {
                BenchMsg::TestDone {
                    result, response, ..
                } => Some((result, response)),
                _ => None,
            })
            .collect();
        assert_eq!(sent.len(), tests_per_model);
        for (result, response) in &sent {
            assert_eq!(**response, full);
            assert_eq!(result.response_preview.chars().count(), BENCH_PREVIEW_CHARS);
            assert!(!result.response_preview.contains("THE-END"));
        }
        // The model's result lists the same tests in the same order, still
        // with the preview only.
        let done = msgs
            .iter()
            .find_map(|m| match m {
                BenchMsg::ModelDone(r) => Some(r),
                _ => None,
            })
            .expect("model result");
        let sent_names: Vec<(&str, &str)> = sent
            .iter()
            .map(|(r, _)| (r.role.as_str(), r.test_name.as_str()))
            .collect();
        let done_names: Vec<(&str, &str)> = done
            .test_results
            .iter()
            .map(|r| (r.role.as_str(), r.test_name.as_str()))
            .collect();
        assert_eq!(sent_names, done_names);
        assert!(
            done.test_results
                .iter()
                .all(|r| !r.response_preview.contains("THE-END"))
        );
    }

    #[test]
    fn bench_worker_sends_a_failed_test_without_a_response() {
        let config = quality::default_quality_config();
        let cancel = AtomicBool::new(false);
        let (tx, rx) = mpsc::channel();

        run_bench_worker(
            &[ollama_target("a")],
            &config,
            &cancel,
            &tx,
            |_, _, _, _| Err("boom".to_string()),
        );

        let failed = rx
            .try_iter()
            .find_map(|m| match m {
                BenchMsg::TestDone {
                    result, response, ..
                } => Some((result, response)),
                _ => None,
            })
            .expect("a finished test");
        assert_eq!(failed.0.error.as_deref(), Some("boom"));
        assert!(failed.1.is_empty());
    }

    #[test]
    fn finished_tests_fill_the_model_in_flight_and_keep_their_responses() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_running = true;
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        let full = long_response();
        let first = test_result("coding", "one", &full);
        let second = test_result("coding", "two", "short answer");

        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();
        tx.send(BenchMsg::TestDone {
            model: "a".to_string(),
            result: first.clone(),
            response: full.clone(),
        })
        .unwrap();
        app.tick_bench();

        assert_eq!(app.bench_live_model, "a");
        assert_eq!(app.bench_live_tests.len(), 1);
        assert_eq!(
            app.bench_full_response("a", 0, &first.response_preview),
            Some(full.as_str())
        );
        assert_eq!(app.bench_full_response("a", 1, ""), None);
        assert_eq!(
            app.bench_full_response("b", 0, &first.response_preview),
            None
        );

        tx.send(BenchMsg::TestDone {
            model: "a".to_string(),
            result: second.clone(),
            response: "short answer".to_string(),
        })
        .unwrap();
        app.tick_bench();
        assert_eq!(app.bench_live_tests.len(), 2);

        // The model's result takes over from the live tests, and the whole
        // responses stay with it.
        let mut done = bench_result("a");
        done.test_results = vec![first.clone(), second.clone()];
        app.bench_model_done(done);
        assert!(app.bench_live_model.is_empty());
        assert!(app.bench_live_tests.is_empty());
        assert_eq!(app.bench_model_status[0].state, BenchModelState::Complete);
        assert_eq!(app.bench_results.len(), 1);
        assert_eq!(
            app.bench_full_response("a", 0, &first.response_preview),
            Some(full.as_str())
        );
        assert_eq!(
            app.bench_full_response("a", 1, &second.response_preview),
            Some("short answer")
        );
    }

    #[test]
    fn a_test_of_another_model_does_not_fill_the_model_in_flight() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_model_status = app.bench_status_rows(1);
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        tx.send(BenchMsg::ModelStarted("b".to_string())).unwrap();
        tx.send(BenchMsg::TestDone {
            model: "a".to_string(),
            result: test_result("coding", "one", "late"),
            response: "late".to_string(),
        })
        .unwrap();

        app.tick_bench();

        assert_eq!(app.bench_live_model, "b");
        assert!(app.bench_live_tests.is_empty());
        assert_eq!(app.bench_full_response("a", 0, "late"), None);
        assert_eq!(app.bench_tests_done, 1);
    }

    #[test]
    fn starting_a_model_again_drops_the_responses_of_its_last_run() {
        let mut app = app_with_ollama_models(&["a"]);
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_responses
            .insert("a".to_string(), vec!["old answer".to_string()]);
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();

        app.tick_bench();

        assert_eq!(app.bench_full_response("a", 0, "old answer"), None);
    }

    #[test]
    fn stopping_drops_the_responses_of_the_model_in_flight() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_results = vec![bench_result("a")];
        app.bench_responses
            .insert("a".to_string(), vec!["kept".to_string()]);
        app.bench_model_status = app.bench_status_rows(1);
        app.bench_running = true;
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        tx.send(BenchMsg::ModelStarted("b".to_string())).unwrap();
        tx.send(BenchMsg::TestDone {
            model: "b".to_string(),
            result: test_result("coding", "one", "partial"),
            response: "partial".to_string(),
        })
        .unwrap();
        tx.send(BenchMsg::Stopped).unwrap();

        app.tick_bench();

        assert!(app.bench_live_model.is_empty());
        assert!(app.bench_live_tests.is_empty());
        assert_eq!(app.bench_full_response("b", 0, "partial"), None);
        assert_eq!(app.bench_full_response("a", 0, "kept"), Some("kept"));
    }

    #[test]
    fn a_full_run_keeps_only_the_responses_of_skipped_models() {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_results = vec![bench_result("a"), bench_result("b")];
        for m in ["a", "b"] {
            app.bench_responses
                .insert(m.to_string(), vec![format!("answer of {m}")]);
        }
        app.bench_skipped.insert("b".to_string());

        app.keep_results_outside_run(&["a".to_string()]);

        assert_eq!(app.bench_full_response("a", 0, "answer of a"), None);
        assert_eq!(
            app.bench_full_response("b", 0, "answer of b"),
            Some("answer of b")
        );
    }

    #[test]
    fn whole_response_is_not_used_when_it_does_not_match_the_preview() {
        let mut app = app_with_ollama_models(&["a"]);
        app.bench_responses
            .insert("a".to_string(), vec![long_response()]);

        assert_eq!(app.bench_full_response("a", 0, "another answer"), None);
        let preview: String = long_response().chars().take(BENCH_PREVIEW_CHARS).collect();
        assert!(app.bench_full_response("a", 0, &preview).is_some());
    }

    #[test]
    fn bench_cache_keeps_the_preview_and_not_the_whole_response() {
        let path = bench_cache_test_path("preview-only");
        let full = long_response();
        let mut writer = app_with_ollama_models(&["a", "b"]);
        let mut result = bench_result("a");
        result.test_results = vec![test_result("coding", "one", &full)];
        writer.bench_results = vec![result, bench_result("b")];
        writer
            .bench_responses
            .insert("a".to_string(), vec![full.clone()]);
        writer
            .bench_responses
            .insert("b".to_string(), vec!["b answer".to_string()]);
        writer.write_bench_cache(&path);
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(!on_disk.contains("THE-END"));
        assert!(!on_disk.contains("b answer"));

        // Reopening the view in the same session reloads the cache: the
        // responses in memory still belong to the results it holds.
        let preview = writer.bench_results[0].test_results[0]
            .response_preview
            .clone();
        assert_eq!(writer.read_bench_cache(&path), BenchCacheLoad::Complete);
        assert_eq!(
            writer.bench_full_response("a", 0, &preview),
            Some(full.as_str())
        );

        // A restart has only the cache, and so only the preview.
        let mut restarted = app_with_ollama_models(&["a", "b"]);
        assert_eq!(restarted.read_bench_cache(&path), BenchCacheLoad::Complete);
        assert_eq!(
            restarted.bench_results[0].test_results[0].response_preview,
            preview
        );
        assert_eq!(restarted.bench_full_response("a", 0, &preview), None);

        // An uninstalled model takes its responses with it.
        writer.installed.ollama = ["a".to_string()].into_iter().collect();
        writer.bench_targets = vec![ollama_target("a")];
        let _ = writer.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);
        assert!(!writer.bench_responses.contains_key("b"));
        assert!(writer.bench_responses.contains_key("a"));
    }

    /// Two models, the bench view open with the detail pane on `selected`,
    /// scrolled down.
    fn app_with_detail_on(selected: usize) -> (App, mpsc::Sender<BenchMsg>) {
        let mut app = app_with_ollama_models(&["a", "b"]);
        app.bench_model_status = app.bench_status_rows(1);
        app.show_bench = true;
        app.bench_show_detail = true;
        app.bench_selected_row = selected;
        app.live_bench_scroll = 40;
        app.bench_running = true;
        let (tx, rx) = mpsc::channel();
        app.bench_rx = Some(rx);
        (app, tx)
    }

    #[test]
    fn a_model_that_starts_shows_its_pane_from_the_top() {
        // The pane open on the model that starts goes back to the top...
        let (mut app, tx) = app_with_detail_on(0);
        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 0);

        // ...and one open on another model is left where it is, as is the
        // scroll of a closed pane or of the routing view.
        let (mut app, tx) = app_with_detail_on(1);
        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 40);

        let (mut app, tx) = app_with_detail_on(0);
        app.bench_show_detail = false;
        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 40);

        let (mut app, tx) = app_with_detail_on(0);
        app.bench_view_mode = BenchViewMode::Routing;
        tx.send(BenchMsg::ModelStarted("a".to_string())).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 40);
    }

    #[test]
    fn stopping_shows_the_pane_of_the_model_in_flight_from_the_top() {
        let (mut app, tx) = app_with_detail_on(1);
        tx.send(BenchMsg::ModelStarted("b".to_string())).unwrap();
        app.tick_bench();
        app.live_bench_scroll = 40;
        tx.send(BenchMsg::Stopped).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 0);

        // The pane of a finished model keeps its place.
        let (mut app, tx) = app_with_detail_on(0);
        tx.send(BenchMsg::ModelStarted("b".to_string())).unwrap();
        tx.send(BenchMsg::Stopped).unwrap();
        app.tick_bench();
        assert_eq!(app.live_bench_scroll, 40);
    }

    #[test]
    fn a_cache_rewritten_elsewhere_drops_the_responses_of_changed_results() {
        let path = bench_cache_test_path("rewritten");
        let answer = long_response();
        // Another llmfit benched "a" again: same opening, so the same
        // preview, but other scores. "b" is as this session left it, and
        // "c" has no result there.
        let ours = |model: &str| {
            let mut r = bench_result(model);
            r.test_results = vec![test_result("coding", "one", &answer)];
            r
        };
        let mut theirs = ours("a");
        theirs.test_results[0].quality = 2.0;
        theirs.test_results[0].wall_time_sec = 0.9;
        assert_eq!(
            theirs.test_results[0].response_preview,
            ours("a").test_results[0].response_preview
        );
        let mut other = app_with_ollama_models(&["a", "b", "c"]);
        other.bench_results = vec![theirs, ours("b")];
        other.write_bench_cache(&path);

        let mut app = app_with_ollama_models(&["a", "b", "c"]);
        app.bench_results = vec![ours("a"), ours("b"), ours("c")];
        for m in ["a", "b", "c"] {
            app.bench_responses
                .insert(m.to_string(), vec![answer.clone()]);
        }
        let preview = app.bench_results[0].test_results[0]
            .response_preview
            .clone();

        assert_eq!(
            app.read_bench_cache(&path),
            BenchCacheLoad::Partial(vec!["c".to_string()])
        );
        let _ = std::fs::remove_file(&path);

        // The new scores of "a" show with their preview, not with the
        // answer of the run they replaced.
        assert_eq!(app.bench_results[0].test_results[0].quality, 2.0);
        assert_eq!(app.bench_full_response("a", 0, &preview), None);
        assert_eq!(
            app.bench_full_response("b", 0, &preview),
            Some(answer.as_str())
        );
        // "c" lost its result, and its answers with it.
        assert!(!app.bench_responses.contains_key("c"));
    }

    #[test]
    fn reopening_keeps_responses_when_saved_numbers_come_back_rounded() {
        let path = bench_cache_test_path("rounded");
        let answer = long_response();
        // Timings as a run gives them: not round, and of the kind that can
        // come back from the cache a last digit off.
        let numbers = [
            1.4598592875526901,
            3.4644730582369934,
            10.146605827737277,
            11.148937269885531,
            11.483048418822799,
            12.485383870302835,
        ];
        let mut result = bench_result("a");
        result.overall_speed = numbers[0];
        result.test_results = numbers
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mut t = test_result("coding", &format!("t{i}"), &answer);
                t.tok_per_sec = *n;
                t.wall_time_sec = n / 7.0;
                t.ttft_ms = Some(n * 3.0);
                t
            })
            .collect();
        let mut app = app_with_ollama_models(&["a"]);
        app.bench_results = vec![result];
        app.bench_responses
            .insert("a".to_string(), vec![answer.clone(); numbers.len()]);
        app.write_bench_cache(&path);
        let preview = app.bench_results[0].test_results[0]
            .response_preview
            .clone();

        // Reopening the view reloads the cache, as often as the view is
        // reopened: the responses stay with their results every time.
        for _ in 0..3 {
            assert_eq!(app.read_bench_cache(&path), BenchCacheLoad::Complete);
            for i in 0..numbers.len() {
                assert_eq!(
                    app.bench_full_response("a", i, &preview),
                    Some(answer.as_str()),
                    "test {i}"
                );
            }
        }
        // The cache is written again from what was read, and read again.
        app.write_bench_cache(&path);
        assert_eq!(app.read_bench_cache(&path), BenchCacheLoad::Complete);
        assert!(app.bench_full_response("a", 0, &preview).is_some());

        // A timing that really changed is another run.
        let mut other = app_with_ollama_models(&["a"]);
        other.bench_results = app.bench_results.clone();
        other.bench_results[0].test_results[2].wall_time_sec += 0.001;
        other.write_bench_cache(&path);
        let _ = app.read_bench_cache(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(app.bench_full_response("a", 0, &preview), None);
    }

    #[test]
    fn json_comparison_allows_rounding_and_nothing_else() {
        use serde_json::json;
        let a = json!({"n": 1.4598592875526901, "list": [1, 2.5, "x"], "none": null});
        let rounded = json!({"n": 1.45985928755269, "list": [1, 2.5, "x"], "none": null});
        assert!(json_same_but_for_rounding(&a, &rounded));
        assert!(json_same_but_for_rounding(&json!(0.0), &json!(0.0)));

        for other in [
            json!({"n": 1.4598593, "list": [1, 2.5, "x"], "none": null}),
            json!({"n": 1.4598592875526901, "list": [1, 2.5], "none": null}),
            json!({"n": 1.4598592875526901, "list": [1, 2.5, "y"], "none": null}),
            json!({"n": 1.4598592875526901, "list": [1, 2.5, "x"]}),
            json!({"n": 1.4598592875526901, "list": [1, 2.5, "x"], "none": 0}),
            json!({"n": 1.4598592875526901, "list": [1, 2.5, "x"], "nope": null}),
            json!({"n": "1.4598592875526901", "list": [1, 2.5, "x"], "none": null}),
        ] {
            assert!(!json_same_but_for_rounding(&a, &other), "{other}");
            assert!(!json_same_but_for_rounding(&other, &a), "{other}");
        }
    }

    #[test]
    fn cluster_plan_family_edit_appends_removes_and_clears() {
        let mut app = test_app();
        app.cluster_plan_family_start();
        assert!(app.cluster_plan_family_active);
        for c in "GLM".chars() {
            app.cluster_plan_family_input(c);
        }
        app.cluster_plan_family_backspace();
        assert_eq!(app.cluster_plan_family, "GL");
        app.cluster_plan_family_clear();
        assert!(app.cluster_plan_family.is_empty());
        assert!(!app.cluster_plan_family_active);
    }

    #[test]
    fn cluster_plan_cursor_stays_put_on_an_empty_ranking() {
        let mut app = test_app();
        app.cluster_plan_move_down();
        app.cluster_plan_move_up();
        assert_eq!(app.cluster_plan_cursor, 0);
        assert!(app.cluster_plan_selected().is_none());
    }

    #[test]
    fn close_cluster_plan_restores_normal_mode() {
        let mut app = test_app();
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        app.close_cluster_plan();
        assert!(!app.show_cluster_plan);
        assert_eq!(app.input_mode, InputMode::Normal);
    }

    #[test]
    fn cluster_plan_settings_cycle_and_wrap() {
        use llmfit_core::family::ServedPrecision;
        use llmfit_core::fit::FitLevel;
        use llmfit_core::models::KvQuant;

        let mut app = test_app();
        // No cluster is loaded, so these only move the settings and never
        // touch the disk.
        assert_eq!(app.cluster_plan_precision, None);
        app.cluster_plan_cycle_precision();
        assert_eq!(app.cluster_plan_precision, Some(ServedPrecision::Full));
        app.cluster_plan_cycle_precision();
        app.cluster_plan_cycle_precision();
        app.cluster_plan_cycle_precision();
        assert_eq!(app.cluster_plan_precision, None, "wraps back to any");

        assert_eq!(app.cluster_plan_min_fit, FitLevel::Marginal);
        app.cluster_plan_cycle_min_fit();
        assert_eq!(
            app.cluster_plan_min_fit,
            FitLevel::Perfect,
            "wraps past the end"
        );

        assert_eq!(app.cluster_plan_kv, KvQuant::Fp16);
        app.cluster_plan_cycle_kv();
        assert_eq!(app.cluster_plan_kv, KvQuant::Fp8);

        assert_eq!(app.cluster_plan_context, None);
        app.cluster_plan_cycle_context();
        assert_eq!(app.cluster_plan_context, Some(4_096));

        assert_eq!(app.cluster_plan_users, None);
        app.cluster_plan_cycle_users();
        assert_eq!(app.cluster_plan_users, Some(1));
    }

    #[test]
    fn cluster_plan_node_cycle_is_empty_without_a_cluster() {
        let mut app = test_app();
        app.cluster_plan_cycle_nodes();
        assert_eq!(app.cluster_plan_nodes, None, "no GPU nodes to step through");
    }

    /// `m` lays the family out as replicas and `t` steps the group size;
    /// both keep the page's variants and placements in step.
    #[test]
    fn cluster_plan_replicas_toggle_and_tp_cycle() {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        use llmfit_core::family::ServedPrecision;
        use llmfit_core::hardware::GpuBackend;

        let node = |host: &str, gpus: u32| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 179.06,
            total_ram_gb: 2015.5,
            cpu_cores: 224,
            gpu_count: gpus,
            allocatable_gpu_count: Some(8),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let mut app = test_app();
        app.cluster_plan_config = Some(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1", 8), node("b200-2", 7)],
        ));
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.cluster_plan_precision = Some(ServedPrecision::EightBit);
        app.recompute_cluster_plan();
        assert!(app.cluster_plan_selected_packing().is_none(), "one copy");
        assert!(!app.cluster_plan_variants().is_empty());

        app.cluster_plan_toggle_replicas();
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        assert_eq!(
            app.cluster_plan_packings().len(),
            app.cluster_plan_variants().len()
        );
        let (packing, narrower) = app.cluster_plan_selected_packing().expect("placement");
        assert_eq!(packing.shape.label(), "TP=8");
        assert_eq!(packing.replicas.len(), 1);
        assert!(narrower.is_some());
        assert_eq!(app.cluster_plan_selected().unwrap().fit.tp_size, Some(8));

        // auto -> 1: an 8-bit GLM-5.3 does not fit one GPU, and the page
        // says which keys change that.
        app.cluster_plan_cycle_tp();
        assert_eq!(app.cluster_plan_tp, Some(1));
        assert!(app.cluster_plan_packings().is_empty());
        let error = app
            .cluster_plan_error
            .clone()
            .expect("nothing runs at TP=1");
        assert!(
            error.contains("TP=1") && error.contains("Press t"),
            "{error}"
        );
        // 1 -> 2 -> 4 -> 8, then past the 15 GPUs back to auto.
        for expected in [Some(2), Some(4), Some(8), None] {
            app.cluster_plan_cycle_tp();
            assert_eq!(app.cluster_plan_tp, expected);
        }

        // `t` from one copy turns replicas on without stepping the size.
        app.cluster_plan_toggle_replicas();
        assert!(app.cluster_plan_packings().is_empty());
        app.cluster_plan_cycle_tp();
        assert!(app.cluster_plan_replicas);
        assert_eq!(app.cluster_plan_tp, None);
        assert!(!app.cluster_plan_packings().is_empty());
    }

    /// Models joined by `+` in the family box are placed together, and a
    /// bad or unplaceable entry is explained on the page.
    /// The whole flow without typing any syntax: search for a model, add a
    /// second, change the second's replicas, take it out again.
    #[test]
    fn cluster_plan_picks_adds_edits_and_removes_models() {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        use llmfit_core::hardware::GpuBackend;

        let node = |host: &str| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 179.06,
            total_ram_gb: 2015.5,
            cpu_cores: 224,
            gpu_count: 8,
            allocatable_gpu_count: Some(8),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let mut app = test_app();
        app.cluster_plan_config = Some(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1"), node("b200-2")],
        ));

        // Loose typing finds the family; Enter takes the top match.
        app.cluster_plan_family_start();
        for c in "glm53".chars() {
            app.cluster_plan_family_input(c);
        }
        let (names, highlighted) = app.cluster_plan_suggestions();
        assert_eq!(names.first().map(String::as_str), Some("GLM-5.3"));
        assert_eq!(highlighted, Some(0));
        app.cluster_plan_family_accept();
        assert_eq!(app.cluster_plan_family, "GLM-5.3");
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        assert!(!app.cluster_plan_variants.is_empty());

        // Esc puts back what was there.
        app.cluster_plan_family_start();
        app.cluster_plan_family_input('z');
        app.cluster_plan_family_cancel();
        assert_eq!(app.cluster_plan_family, "GLM-5.3");

        // ↑ past the first suggestion keeps the text as typed.
        app.cluster_plan_family_start();
        app.cluster_plan_family_input('-');
        app.cluster_plan_suggestion_up();
        assert_eq!(app.cluster_plan_suggestions().1, None);
        app.cluster_plan_family_cancel();

        // `a` with nothing typed after it changes nothing.
        app.cluster_plan_add_model();
        assert!(app.cluster_plan_family_active);
        app.cluster_plan_family_accept();
        assert_eq!(app.cluster_plan_family, "GLM-5.3");

        // `a` carries the page's precision into the first model's text.
        app.cluster_plan_precision = Some(llmfit_core::family::ServedPrecision::EightBit);
        app.cluster_plan_add_model();
        assert_eq!(app.cluster_plan_family, "GLM-5.3,precision=8bit + ");
        for c in "gemma-3-27b-it".chars() {
            app.cluster_plan_family_input(c);
        }
        app.cluster_plan_family_accept();
        assert_eq!(
            app.cluster_plan_family,
            "GLM-5.3,precision=8bit + gemma-3-27b-it"
        );
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        assert_eq!(app.cluster_plan_cursor, 1, "lands on the model just added");

        // →  on the replicas setting raises the selected model's count.
        app.cluster_plan_step(ClusterPlanField::Layout, Step::Up);
        assert_eq!(
            app.cluster_plan_family,
            "GLM-5.3,precision=8bit + gemma-3-27b-it,replicas=2"
        );
        let placed = app.cluster_plan_placement().expect("placement");
        assert_eq!(placed.workloads[1].replicas.len(), 2);
        // The first model's text is untouched, and TP edits the same way.
        app.cluster_plan_step(ClusterPlanField::Tp, Step::Up);
        app.cluster_plan_step(ClusterPlanField::Tp, Step::Up);
        assert!(
            app.cluster_plan_family
                .ends_with("gemma-3-27b-it,tp=2,replicas=2"),
            "{}",
            app.cluster_plan_family
        );

        // `x` takes the selected model out; with one left it is no longer
        // a several-model plan.
        // The model left is planned by the single-model view, with its
        // options moved to the settings line.
        app.cluster_plan_precision = None;
        app.cluster_plan_remove_model();
        assert_eq!(app.cluster_plan_family, "GLM-5.3");
        assert_eq!(
            app.cluster_plan_precision,
            Some(llmfit_core::family::ServedPrecision::EightBit)
        );
        assert!(app.cluster_plan_placement().is_none());
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        assert!(!app.cluster_plan_variants.is_empty());

        // Removing the first of two leaves the second with its own
        // settings, not the first one's.
        app.cluster_plan_family = "GLM-5.3,precision=8bit,tp=8 + gemma-3-27b-it".to_string();
        app.recompute_cluster_plan();
        app.cluster_plan_cursor = 0;
        app.cluster_plan_remove_model();
        assert_eq!(app.cluster_plan_family, "gemma-3-27b-it");
        assert_eq!(app.cluster_plan_precision, None);
        assert_eq!(app.cluster_plan_tp, None);
        assert!(!app.cluster_plan_replicas);
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );

        // Options typed for one model are lifted the same way.
        app.cluster_plan_family = "GLM-5.3,precision=4bit,tp=4,replicas=max".to_string();
        app.recompute_cluster_plan();
        assert_eq!(app.cluster_plan_family, "GLM-5.3");
        assert_eq!(app.cluster_plan_tp, Some(4));
        assert!(app.cluster_plan_replicas);
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        app.cluster_plan_tp = None;
        app.cluster_plan_replicas = false;
        app.cluster_plan_precision = None;

        // A repo's own name is planned as typed, not swapped for the top
        // match; a GGUF-only name is never offered.
        app.cluster_plan_family_start();
        app.cluster_plan_family.clear();
        for c in "GLM-5.3-FP8".chars() {
            app.cluster_plan_family_input(c);
        }
        assert_eq!(app.cluster_plan_suggestions().1, None);
        app.cluster_plan_family_accept();
        assert_eq!(app.cluster_plan_family, "GLM-5.3-FP8");
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        app.cluster_plan_family_start();
        app.cluster_plan_family.clear();
        for c in "gguf".chars() {
            app.cluster_plan_family_input(c);
        }
        assert!(
            app.cluster_plan_suggestions()
                .0
                .iter()
                .all(|name| !name.to_lowercase().contains("gguf")),
            "{:?}",
            app.cluster_plan_suggestions().0
        );
        app.cluster_plan_family_cancel();
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.recompute_cluster_plan();
        app.cluster_plan_remove_model();
        assert!(app.cluster_plan_family.is_empty());
    }

    /// Tab walks every setting and wraps; the arrows count nodes down and up
    /// between 1 and all, and stop at the ends.
    #[test]
    fn cluster_plan_tab_focus_and_arrows_change_settings() {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        use llmfit_core::hardware::GpuBackend;

        let node = |host: &str| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 179.06,
            total_ram_gb: 2015.5,
            cpu_cores: 224,
            gpu_count: 8,
            allocatable_gpu_count: Some(8),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let mut app = test_app();
        app.cluster_plan_config = Some(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("a"), node("b"), node("c")],
        ));

        assert_eq!(app.cluster_plan_focus, ClusterPlanField::Models);
        app.cluster_plan_focus_prev();
        assert_eq!(app.cluster_plan_focus, ClusterPlanField::Users);
        app.cluster_plan_focus_next();
        assert_eq!(app.cluster_plan_focus, ClusterPlanField::Models);
        for _ in 0..4 {
            app.cluster_plan_focus_next();
        }
        assert_eq!(app.cluster_plan_focus, ClusterPlanField::Nodes);

        assert_eq!(app.cluster_plan_nodes, None);
        app.cluster_plan_step_focused(Step::Up);
        assert_eq!(app.cluster_plan_nodes, None, "already every node");
        app.cluster_plan_step_focused(Step::Down);
        assert_eq!(app.cluster_plan_nodes, Some(2));
        app.cluster_plan_step_focused(Step::Down);
        app.cluster_plan_step_focused(Step::Down);
        assert_eq!(app.cluster_plan_nodes, Some(1), "stops at one node");
        app.cluster_plan_step_focused(Step::Up);
        app.cluster_plan_step_focused(Step::Up);
        assert_eq!(app.cluster_plan_nodes, None, "back to every node");

        // Other settings stop at their ends too.
        app.cluster_plan_step(ClusterPlanField::Users, Step::Down);
        assert_eq!(app.cluster_plan_users, None);
        app.cluster_plan_step(ClusterPlanField::Users, Step::Up);
        assert_eq!(app.cluster_plan_users, Some(1));
        app.cluster_plan_step(ClusterPlanField::Tp, Step::Down);
        assert!(!app.cluster_plan_replicas, "← does not turn replicas on");
        app.cluster_plan_step(ClusterPlanField::Tp, Step::Up);
        assert!(app.cluster_plan_replicas);
    }

    #[test]
    fn cluster_plan_places_several_models_typed_with_plus() {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        use llmfit_core::hardware::GpuBackend;
        use llmfit_core::placement::ExactOutcome;

        let node = |host: &str| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 179.06,
            total_ram_gb: 2015.5,
            cpu_cores: 224,
            gpu_count: 8,
            allocatable_gpu_count: Some(8),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let mut app = test_app();
        app.cluster_plan_config = Some(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1"), node("b200-2")],
        ));
        app.cluster_plan_family =
            "GLM-5.3,precision=8bit + gemma-3-27b-it,replicas=max".to_string();
        app.recompute_cluster_plan();
        assert!(
            app.cluster_plan_error.is_none(),
            "{:?}",
            app.cluster_plan_error
        );
        let placement = app.cluster_plan_placement().expect("placement");
        assert_eq!(placement.exact, ExactOutcome::Placed);
        assert_eq!(placement.workloads.len(), 2);
        assert_eq!(app.cluster_plan_variants().len(), 2, "one row per model");
        assert_eq!(placement.workloads[0].replicas.len(), 1);
        assert_eq!(placement.workloads[1].replicas.len(), 8);
        app.cluster_plan_move_down();
        assert_eq!(app.cluster_plan_cursor, 1);

        // Three whole-node replicas on two nodes: shown, and marked short.
        app.cluster_plan_family = "GLM-5.3,precision=8bit,replicas=3 + gemma-3-27b-it".to_string();
        app.recompute_cluster_plan();
        let placement = app.cluster_plan_placement().expect("placement");
        assert_eq!(placement.exact, ExactOutcome::Impossible);

        app.cluster_plan_family = "GLM-5.3,gpus=2 + gemma-3-27b-it".to_string();
        app.recompute_cluster_plan();
        assert!(app.cluster_plan_placement().is_none());
        let error = app.cluster_plan_error.clone().expect("bad option");
        assert!(
            error.contains("gpus=2") && error.contains("joined by +"),
            "{error}"
        );

        // One family again: back to the ranking.
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.recompute_cluster_plan();
        assert!(app.cluster_plan_placement().is_none());
        assert!(app.cluster_plan_variants().len() > 2);
    }

    #[test]
    fn next_in_cycle_restarts_from_the_first_entry_for_an_unknown_value() {
        assert_eq!(App::next_in_cycle(&[1u32, 2, 4], 9), 1);
        assert_eq!(App::next_in_cycle(&[1u32, 2, 4], 4), 1);
        assert_eq!(App::next_in_cycle(&[1u32, 2, 4], 1), 2);
    }

    #[test]
    fn cluster_plan_says_when_settings_leave_nothing_to_rank() {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        use llmfit_core::family::ServedPrecision;
        use llmfit_core::hardware::GpuBackend;

        let mut app = test_app();
        // One 8-GPU B200 node. The 16-bit GLM-5.3 repos need the whole
        // pool and more, so pinning 16-bit on one node leaves nothing.
        app.cluster_plan_config = Some(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![ClusterNode {
                hostname: "b200-1".to_string(),
                ip: "10.0.0.1".to_string(),
                gpu_name: "NVIDIA B200".to_string(),
                gpu_vram_gb: 179.06,
                total_ram_gb: 2015.5,
                cpu_cores: 224,
                gpu_count: 8,
                allocatable_gpu_count: Some(8),
                unified_memory: false,
                is_head: true,
                backend: Some(GpuBackend::Cuda),
            }],
        ));
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.cluster_plan_precision = Some(ServedPrecision::Full);
        app.recompute_cluster_plan();

        assert!(app.cluster_plan_variants().is_empty());
        let error = app.cluster_plan_error.clone().unwrap_or_default();
        assert!(error.contains("fits this pool"), "{error}");
        assert!(!error.contains("No catalog model"), "{error}");
    }

    /// One 8-GPU B200 node whose saved config has no per-GPU VRAM, as
    /// Kubernetes discovery leaves it when the memory label is missing.
    fn cluster_without_vram() -> llmfit_core::cluster::ClusterConfig {
        use llmfit_core::cluster::{ClusterConfig, ClusterNode};
        ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![ClusterNode {
                hostname: "b200-1".to_string(),
                ip: "10.0.0.1".to_string(),
                gpu_name: "NVIDIA B200".to_string(),
                gpu_vram_gb: 0.0,
                total_ram_gb: 2015.5,
                cpu_cores: 224,
                gpu_count: 8,
                allocatable_gpu_count: Some(8),
                unified_memory: false,
                is_head: true,
                backend: Some(llmfit_core::hardware::GpuBackend::Cuda),
            }],
        )
    }

    #[test]
    fn cluster_plan_takes_unset_vram_from_the_memory_flag() {
        let mut app = test_app();
        app.cluster_plan_config = Some(cluster_without_vram());
        app.cluster_plan_family = "GLM-5.3".to_string();

        // Without --memory there is nothing to size against.
        app.recompute_cluster_plan();
        assert!(app.cluster_plan_variants().is_empty());
        let error = app.cluster_plan_error.clone().unwrap_or_default();
        assert!(error.contains("no gpu_vram_gb"), "{error}");
        assert!(error.contains("--memory"), "{error}");

        // With it the page plans as `cluster plan --memory` does.
        app.cluster_plan_gpu_memory_gb = Some(179.0);
        app.recompute_cluster_plan();
        assert_eq!(app.cluster_plan_error, None);
        assert!(!app.cluster_plan_variants().is_empty());
    }

    #[test]
    fn cluster_plan_refuses_a_name_shared_by_different_models() {
        let mut app = test_app();
        let mut cluster = cluster_without_vram();
        cluster.nodes[0].gpu_vram_gb = 179.06;
        app.cluster_plan_config = Some(cluster);
        // No catalog repo is named exactly "Qwen3"; it prefixes many models.
        app.cluster_plan_family = "Qwen3".to_string();
        app.recompute_cluster_plan();

        assert!(app.cluster_plan_variants().is_empty());
        let error = app.cluster_plan_error.clone().unwrap_or_default();
        assert!(error.contains("names several different models"), "{error}");
    }

    // Ported from #1240 (Michael J. Jabbour).
    #[test]
    fn local_pinned_rows_keep_cluster_and_single_machine_runs_apart() {
        let stored = |name: &str, cluster: bool| {
            let mut hardware = serde_json::json!({ "cpu": "Test CPU", "gpuCount": 2 });
            if cluster {
                hardware["cluster"] = serde_json::json!({ "nodeCount": 2, "gpusPerNode": [1, 1] });
            }
            llmfit_core::share::StoredBenchmark {
                path: std::path::PathBuf::from(format!("{name}.json")),
                payload: serde_json::json!({
                    "hardware": hardware,
                    "results": [{ "model": name, "provider": "vllm", "avgTps": 10.0 }]
                }),
            }
        };
        let stores = [(
            "you (local)",
            vec![stored("single", false), stored("cluster", true)],
        )];
        let models = |cluster_mode: bool| -> Vec<String> {
            local_pinned_rows(&stores, cluster_mode)
                .iter()
                .map(|row| row.hf_id().to_string())
                .collect()
        };
        assert_eq!(models(false), vec!["single"]);
        assert_eq!(models(true), vec!["cluster"]);
    }

    #[test]
    fn for_test_starts_with_clean_defaults_and_skips_disk_persistence() {
        let mut app = test_app();
        assert_eq!(app.fit_filter, FitFilter::All);
        assert_eq!(app.availability_filter, AvailabilityFilter::All);
        assert_eq!(app.uncensored_filter, UncensoredFilter::All);
        assert_eq!(app.tp_filter, TpFilter::All);
        assert_eq!(app.sort_column, SortColumn::Score);
        assert!(!app.sort_ascending);
        assert!(!app.installed_first);
        assert!(app.search_query.is_empty());
        assert_eq!(app.theme, Theme::Default);
        assert!(app.download_history.records.is_empty());
        assert!(
            !app.filtered_fits.is_empty(),
            "clean CPU-only test app should have visible models"
        );
        assert!(!app.persist_user_state);
        assert_eq!(app.user_bench_cache_path(), None);
        assert!(app.stars.is_empty());

        // Mutations update in-memory state cleanly without persisting to disk.
        app.cycle_theme();
        assert_eq!(app.theme, Theme::Dracula);
        app.save_filters();
        app.save_bench_cache();
        let stars_path = dirs::config_dir().map(|p| p.join("llmfit").join("stars.json"));
        let stars_before = stars_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .and_then(|m| m.modified().ok());
        app.toggle_star_selected();
        assert_eq!(app.stars.len(), 1);
        let stars_after = stars_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .and_then(|m| m.modified().ok());
        assert_eq!(
            stars_before, stars_after,
            "for_test must not create or rewrite ~/.config/llmfit/stars.json"
        );
        app.record_download(DownloadRecord {
            model_name: "test/model".to_string(),
            provider: "Ollama".to_string(),
            result: DownloadResult::Success,
            timestamp: 1,
            file_path: None,
        });
        assert_eq!(app.download_history.records.len(), 1);
        app.remove_download_record(0);
        assert!(app.download_history.records.is_empty());

        // A saved cluster.toml on the developer's machine is not read.
        app.load_cluster_plan_config();
        assert!(app.cluster_plan_config.is_none());
        assert!(app.cluster_plan_error.is_some());
    }

    fn app_with_star_models(names: &[&str]) -> App {
        let mut app = test_app();
        app.all_fits = names
            .iter()
            .map(|n| test_fit(n, FitLevel::Good, 80.0))
            .collect();
        app.providers = vec!["Test".to_string()];
        app.selected_providers = vec![true];
        app.selected_row = 0;
        app.apply_filters();
        app
    }

    fn visible_names(app: &App) -> Vec<String> {
        app.filtered_fits
            .iter()
            .map(|&i| app.all_fits[i].model.name.clone())
            .collect()
    }

    #[test]
    fn starring_the_selected_row_toggles_and_is_idempotent() {
        let mut app = app_with_star_models(&["org/Alpha", "org/Beta"]);
        let name = app.selected_fit().unwrap().model.name.clone();
        assert!(!app.stars.contains(&name));

        app.toggle_star_selected();
        assert!(app.stars.contains(&name));
        assert_eq!(app.stars.len(), 1);
        assert_eq!(
            app.pull_status.as_deref(),
            Some("Starred 'org/Alpha' (1). Press a for the Starred filter.")
        );

        app.toggle_star_selected();
        assert!(!app.stars.contains(&name));
        assert!(app.stars.is_empty());
        assert_eq!(
            app.pull_status.as_deref(),
            Some("Unstarred 'org/Alpha' (0).")
        );

        app.toggle_star_selected();
        app.toggle_star_selected();
        assert!(!app.stars.contains(&name));
        assert!(app.stars.is_empty());
    }

    #[test]
    fn starred_availability_filter_hides_unstarred_models() {
        let mut app = app_with_star_models(&["org/Alpha", "org/Beta", "org/Gamma"]);
        app.toggle_star_selected();
        app.availability_filter = AvailabilityFilter::Starred;
        app.apply_filters();
        let names = visible_names(&app);
        assert_eq!(names, vec!["org/Alpha"]);
        assert!(names.iter().all(|n| app.stars.contains(n)));
        assert!(!names.iter().any(|n| n == "org/Beta" || n == "org/Gamma"));
    }

    #[test]
    fn starred_filter_composes_with_search() {
        let mut app = app_with_star_models(&["org/Alpha", "org/Beta"]);
        app.toggle_star_selected();
        app.selected_row = 1;
        app.toggle_star_selected();
        app.availability_filter = AvailabilityFilter::Starred;
        app.search_query = "alpha".to_string();
        app.apply_filters();
        assert_eq!(visible_names(&app), vec!["org/Alpha"]);
    }

    #[test]
    fn availability_cycle_includes_starred_after_installed() {
        assert_eq!(AvailabilityFilter::All.next(), AvailabilityFilter::HasGguf);
        assert_eq!(
            AvailabilityFilter::HasGguf.next(),
            AvailabilityFilter::Installed
        );
        assert_eq!(
            AvailabilityFilter::Installed.next(),
            AvailabilityFilter::Starred
        );
        assert_eq!(AvailabilityFilter::Starred.next(), AvailabilityFilter::All);
    }

    #[test]
    fn from_label_round_trips_starred() {
        assert_eq!(
            AvailabilityFilter::from_label("Starred"),
            AvailabilityFilter::Starred
        );
        assert_eq!(
            AvailabilityFilter::from_label(AvailabilityFilter::Starred.label()),
            AvailabilityFilter::Starred
        );
        assert_eq!(
            AvailabilityFilter::from_label("All"),
            AvailabilityFilter::All
        );
        assert_eq!(
            AvailabilityFilter::from_label("not-a-filter"),
            AvailabilityFilter::All
        );
        assert_eq!(AvailabilityFilter::from_label(""), AvailabilityFilter::All);
    }

    #[test]
    fn unstar_then_sort_then_w_restores_the_same_model() {
        let mut app = app_with_star_models(&["org/Alpha", "org/Beta"]);
        for fit in &mut app.all_fits {
            match fit.model.name.as_str() {
                "org/Alpha" => {
                    fit.score = 90.0;
                    fit.estimated_tps = 5.0;
                }
                "org/Beta" => {
                    fit.score = 10.0;
                    fit.estimated_tps = 50.0;
                }
                _ => {}
            }
        }
        // Score uses `score` (Alpha first). QualityFirst uses equal quality
        // components and `estimated_tps` (Beta first after one `s` press).
        app.sort_column = SortColumn::Score;
        app.sort_ascending = false;
        app.re_sort();
        assert_eq!(app.all_fits[0].model.name, "org/Alpha");
        app.selected_row = 0;
        app.toggle_star_selected();
        app.availability_filter = AvailabilityFilter::Starred;
        app.apply_filters();
        assert_eq!(visible_names(&app), vec!["org/Alpha"]);

        app.toggle_star_selected();
        assert!(app.filtered_fits.is_empty());
        assert!(app.stars.is_empty());

        app.cycle_sort_column();
        assert_eq!(app.sort_column, SortColumn::QualityFirst);
        assert_eq!(
            app.all_fits[0].model.name, "org/Beta",
            "sort must move a different model into the remembered index"
        );

        app.toggle_star_selected();
        assert!(app.stars.contains("org/Alpha"));
        assert!(!app.stars.contains("org/Beta"));
        assert_eq!(
            app.pull_status.as_deref(),
            Some("Starred 'org/Alpha' (1). Press a for the Starred filter.")
        );
    }

    #[test]
    fn failed_star_save_is_reported_and_reverted() {
        let mut app = app_with_star_models(&["org/Alpha"]);
        let dir = std::env::temp_dir().join(format!(
            "llmfit-stars-save-err-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let parent = dir.join("not-a-dir");
        std::fs::write(&parent, b"x").expect("parent as file");
        app.stars_save_path = Some(parent.join("stars.json"));

        let stars_path = dirs::config_dir().map(|p| p.join("llmfit").join("stars.json"));
        let stars_before = stars_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .and_then(|m| m.modified().ok());

        app.toggle_star_selected();
        assert!(
            app.stars.is_empty(),
            "in-memory star must revert when the write fails"
        );
        let status = app.pull_status.as_deref().unwrap_or("");
        assert!(
            status.starts_with("Could not save stars:"),
            "failed save must not look successful, got {status:?}"
        );

        let stars_after = stars_path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .and_then(|m| m.modified().ok());
        assert_eq!(
            stars_before, stars_after,
            "failed save test must not touch ~/.config/llmfit/stars.json"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unstar_while_starred_filter_is_on_clamps_the_cursor() {
        let mut app = app_with_star_models(&["org/Keep", "org/Drop"]);
        app.toggle_star_selected();
        app.selected_row = 1;
        app.toggle_star_selected();
        app.availability_filter = AvailabilityFilter::Starred;
        app.apply_filters();
        assert_eq!(visible_names(&app), vec!["org/Keep", "org/Drop"]);
        app.selected_row = 1;
        app.toggle_star_selected();
        assert!(
            app.filtered_fits.is_empty() || app.selected_row < app.filtered_fits.len(),
            "selected_row {} out of range for {} visible",
            app.selected_row,
            app.filtered_fits.len()
        );
        assert_eq!(visible_names(&app), vec!["org/Keep"]);
        assert_eq!(app.selected_row, 0);

        app.toggle_star_selected();
        assert!(app.filtered_fits.is_empty());
        assert_eq!(app.selected_row, 0);
        app.toggle_star_selected();
        assert_eq!(app.stars.len(), 1);
        assert_eq!(visible_names(&app).len(), 1);
    }

    #[test]
    fn build_with_persisted_restores_saved_filters_theme_and_history() {
        let saved = FilterConfig {
            fit_filter: Some("Perfect".to_string()),
            sort_column: Some("Mem%".to_string()),
            sort_ascending: Some(true),
            installed_first: Some(true),
            search_query: Some("qwen".to_string()),
            filter_params_min: Some("3".to_string()),
            filter_params_max: Some("14".to_string()),
            filter_mem_pct_min: Some("10".to_string()),
            filter_mem_pct_max: Some("90".to_string()),
            ..FilterConfig::default()
        };
        let history = DownloadHistory {
            records: vec![DownloadRecord {
                model_name: "Qwen/Qwen3-8B".to_string(),
                provider: "Ollama".to_string(),
                result: DownloadResult::Success,
                timestamp: 42,
                file_path: None,
            }],
        };
        let specs = SystemSpecs {
            total_ram_gb: 16.0,
            available_ram_gb: 12.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: false,
            gpu_vram_gb: None,
            total_gpu_vram_gb: None,
            gpu_available_gb: None,
            gpu_name: None,
            gpu_count: 0,
            unified_memory: false,
            backend: GpuBackend::CpuX86,
            gpus: Vec::new(),
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };

        let app = App::build_with_persisted(specs, None, None, saved, history, Theme::Nord, false);

        assert_eq!(app.fit_filter, FitFilter::Perfect);
        assert_eq!(app.sort_column, SortColumn::MemPct);
        assert!(app.sort_ascending);
        assert!(app.installed_first);
        assert_eq!(app.search_query, "qwen");
        assert_eq!(app.filter_params_min_input, "3");
        assert_eq!(app.filter_params_max_input, "14");
        assert_eq!(app.filter_mem_pct_min_input, "10");
        assert_eq!(app.filter_mem_pct_max_input, "90");
        assert_eq!(app.theme, Theme::Nord);
        assert_eq!(app.download_history.records.len(), 1);
        // CPU-only hardware caps at Good, so a persisted Perfect filter leaves
        // no visible rows — the exact failure mode that broke unit tests when
        // tests loaded the developer's filters.json.
        assert!(app.filtered_fits.is_empty());
    }

    fn temp_models_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("llmfit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create models dir");
        dir
    }

    fn start_llamacpp_done_pull(app: &mut App, model_tag: &str) {
        let (tx, rx) = mpsc::channel();
        tx.send(PullEvent::Done).expect("send done");
        app.pull_model_name = Some("Qwen/Qwen2.5-7B-Instruct".to_string());
        app.pull_provider = Some(ActivePullProvider::LlamaCpp);
        app.pull_active = Some(PullHandle {
            model_tag: model_tag.to_string(),
            receiver: rx,
        });
        app.tick_pull();
    }

    #[test]
    fn llamacpp_pull_done_records_downloaded_file_and_delete_removes_it() {
        let mut app = test_app();
        let dir = temp_models_dir("llamacpp-pull-delete");
        let gguf = dir.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        std::fs::write(&gguf, b"gguf").expect("write gguf");
        app.llamacpp.set_models_dir(dir.clone());
        start_llamacpp_done_pull(
            &mut app,
            "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        );
        let record = &app.download_history.records[0];
        assert_eq!(record.provider, "llama.cpp");
        assert_eq!(record.model_name, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(record.file_path.as_deref(), gguf.to_str());
        app.delete_selected_download();
        assert!(!gguf.exists(), "delete removes the downloaded GGUF file");
        assert!(app.download_history.records.is_empty());
        assert!(app.pull_status.as_deref() == Some("Deleted Qwen/Qwen2.5-7B-Instruct"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn llamacpp_delete_removes_all_shards_of_a_multi_part_model() {
        let mut app = test_app();
        let dir = temp_models_dir("llamacpp-shard-delete");
        let first = dir.join("Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf");
        let second = dir.join("Qwen2.5-7B-Instruct-Q4_K_M-00002-of-00002.gguf");
        std::fs::write(&first, b"shard1").expect("write first shard");
        std::fs::write(&second, b"shard2").expect("write second shard");
        app.llamacpp.set_models_dir(dir.clone());
        start_llamacpp_done_pull(
            &mut app,
            "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M-00001-of-00002.gguf",
        );
        app.delete_selected_download();
        assert!(!first.exists(), "first shard removed");
        assert!(!second.exists(), "sibling shard removed");
        assert!(app.download_history.records.is_empty());
        assert!(app.pull_status.as_deref() == Some("Deleted Qwen/Qwen2.5-7B-Instruct"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn llamacpp_delete_targets_the_recorded_file_not_a_same_named_copy() {
        let mut app = test_app();
        let dir = temp_models_dir("llamacpp-same-name");
        let recorded = dir.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        let nested = dir.join("sub").join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        std::fs::create_dir_all(nested.parent().expect("nested parent")).expect("create subdir");
        std::fs::write(&recorded, b"gguf").expect("write recorded gguf");
        std::fs::write(&nested, b"gguf").expect("write nested gguf");
        app.llamacpp.set_models_dir(dir.clone());
        start_llamacpp_done_pull(
            &mut app,
            "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        );
        app.delete_selected_download();
        assert!(!recorded.exists(), "the recorded file is removed");
        assert!(nested.exists(), "the same-named copy in a subfolder stays");
        assert!(app.download_history.records.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn llamacpp_delete_reports_not_found_instead_of_deleting_a_same_named_copy() {
        let mut app = test_app();
        let dir = temp_models_dir("llamacpp-same-name-missing");
        let nested = dir.join("sub").join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        std::fs::create_dir_all(nested.parent().expect("nested parent")).expect("create subdir");
        std::fs::write(&nested, b"gguf").expect("write nested gguf");
        app.llamacpp.set_models_dir(dir.clone());
        start_llamacpp_done_pull(
            &mut app,
            "Qwen/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        );
        app.delete_selected_download();
        assert!(nested.exists(), "the same-named copy in a subfolder stays");
        assert_eq!(app.download_history.records.len(), 1);
        assert!(
            app.pull_status
                .as_deref()
                .is_some_and(|status| status.starts_with("Delete failed:")),
            "status: {:?}",
            app.pull_status
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Serve one `/api/delete` request on loopback and report the raw request.
    fn serve_ollama_delete_once() -> (String, mpsc::Receiver<String>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept delete request");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let (mut head, mut body_len) = (String::new(), 0usize);
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).expect("read header line");
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    body_len = v.trim().parse().expect("content-length");
                }
                head.push_str(&line);
            }
            let mut body = vec![0u8; body_len];
            reader.read_exact(&mut body).expect("read body");
            let response = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            let body = String::from_utf8(body).expect("utf8 body");
            tx.send(format!("{head}\r\n{body}")).expect("send request");
        });
        (format!("http://{addr}"), rx)
    }

    #[test]
    fn ollama_delete_sends_the_pulled_registry_tag() {
        assert_eq!(
            App::ollama_delete_tag("meta-llama/Llama-3.1-8B-Instruct"),
            "llama3.1:8b"
        );
        assert_eq!(App::ollama_delete_tag("acme/Unknown-9B"), "acme/Unknown-9B");
        for (model_name, expected_body) in [
            (
                "meta-llama/Llama-3.1-8B-Instruct",
                r#"{"name":"llama3.1:8b"}"#,
            ),
            ("acme/Unknown-9B", r#"{"name":"acme/Unknown-9B"}"#),
        ] {
            let mut app = test_app();
            let (base_url, observed) = serve_ollama_delete_once();
            app.ollama = OllamaProvider::with_base_url(&base_url);
            app.download_history.records.push(DownloadRecord {
                model_name: model_name.to_string(),
                provider: "Ollama".to_string(),
                result: DownloadResult::Success,
                timestamp: 0,
                file_path: None,
            });
            app.delete_selected_download();
            let request = observed
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("observed delete request");
            let (head, body) = request.split_once("\r\n\r\n").expect("request headers");
            assert!(
                head.starts_with("DELETE /api/delete "),
                "request head: {head}"
            );
            assert_eq!(body, expected_body);
            assert!(app.download_history.records.is_empty());
            assert_eq!(
                app.pull_status.as_deref(),
                Some(format!("Deleted {model_name}").as_str())
            );
        }
    }
}
