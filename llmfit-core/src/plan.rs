use crate::fit::{
    CalcConfig, FIT_GOOD_MAX_RATIO, FIT_PERFECT_MAX_RATIO, FitLevel, InferenceRuntime, RunMode,
    ngram_table_gb, ngram_table_vram_gb, score_fit,
};
use crate::hardware::{GpuBackend, SystemSpecs};
use crate::models::{
    KvQuant, LlmModel, canonical_quant_label, is_gguf_quant_label, quant_bpp,
    quant_speed_multiplier, quant_speed_multiplier_cpu, weights_gib,
};

#[derive(Debug, Clone, serde::Serialize)]
pub struct PlanRequest {
    pub context: u32,
    pub quant: Option<String>,
    pub target_tps: Option<f64>,
    /// KV cache element representation. Defaults to fp16.
    #[serde(default)]
    pub kv_quant: Option<KvQuant>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct HardwareEstimate {
    pub vram_gb: Option<f64>,
    pub ram_gb: f64,
    pub cpu_cores: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanRunPath {
    Gpu,
    CpuOffload,
    CpuOnly,
}

impl PlanRunPath {
    pub fn label(&self) -> &'static str {
        match self {
            PlanRunPath::Gpu => "GPU",
            PlanRunPath::CpuOffload => "CPU offload",
            PlanRunPath::CpuOnly => "CPU-only",
        }
    }

    fn run_mode(self) -> RunMode {
        match self {
            PlanRunPath::Gpu => RunMode::Gpu,
            PlanRunPath::CpuOffload => RunMode::CpuOffload,
            PlanRunPath::CpuOnly => RunMode::CpuOnly,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PathEstimate {
    pub path: PlanRunPath,
    pub feasible: bool,
    pub minimum: Option<HardwareEstimate>,
    pub recommended: Option<HardwareEstimate>,
    pub estimated_tps: Option<f64>,
    /// How this path's memory requirement grades against the current machine's
    /// pool for that path — VRAM for GPU, system RAM for the CPU paths. Note
    /// `minimum`/`recommended` describe hardware you may not own, whereas this
    /// answers "would this path fit here?".
    pub fit_level: Option<FitLevel>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct UpgradeDelta {
    pub resource: String,
    pub add_gb: Option<f64>,
    pub add_cores: Option<usize>,
    pub target_fit: Option<FitLevel>,
    pub path: PlanRunPath,
    pub description: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PlanCurrentStatus {
    pub fit_level: FitLevel,
    pub run_mode: RunMode,
    pub estimated_tps: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct KvQuantAlternative {
    pub kv_quant: KvQuant,
    /// Total memory required (weights + KV + overhead) at this KV quant.
    pub memory_required_gb: f64,
    /// KV cache size only, for clarity in the UI.
    pub kv_cache_gb: f64,
    /// Savings vs the fp16 baseline, expressed as a fraction (0.0 to 1.0).
    pub savings_fraction: f64,
    /// Optional human readable note (e.g. TurboQuant compressibility caveat).
    pub note: Option<String>,
    /// True if the option is supported by the resolved runtime + backend.
    pub supported: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PlanEstimate {
    pub estimate_notice: String,
    pub model_name: String,
    pub provider: String,
    pub context: u32,
    pub quantization: String,
    /// Estimated weight storage in decimal GB at `quantization`.
    /// Excludes KV cache, runtime buffers, and download scratch space.
    pub disk_size_gb: f64,
    pub kv_quant: KvQuant,
    pub target_tps: Option<f64>,
    pub minimum: HardwareEstimate,
    pub recommended: HardwareEstimate,
    pub run_paths: Vec<PathEstimate>,
    pub current: PlanCurrentStatus,
    pub upgrade_deltas: Vec<UpgradeDelta>,
    /// "What if" rows showing each KV quant option's memory footprint and
    /// savings vs the fp16 baseline. Surfaced by phase 5.
    #[serde(default)]
    pub kv_alternatives: Vec<KvQuantAlternative>,
}

/// Canonical spelling of a `--quant` label, or `None` when the estimator
/// cannot price it.
///
/// Delegates to the model layer so the accepted set is exactly the set
/// [`quant_bpp`] sizes. Any label in that set can be asked for explicitly,
/// including the native formats a model can declare (`NVFP4`, `I2_S`, `TQ2_0`,
/// the `UD-Q*` variants). A catalog label with no sizing arm keeps the
/// pre-existing fallback pricing and stays rejected here - `AutoRound-2bit` and
/// `GPTQ-Int2` are still refused rather than priced as a different quant.
pub fn normalize_quant(quant: &str) -> Option<String> {
    canonical_quant_label(quant).map(str::to_string)
}

fn estimate_tps(
    model: &LlmModel,
    quant: &str,
    backend: GpuBackend,
    path: PlanRunPath,
    cpu_cores: usize,
    config: &CalcConfig,
) -> f64 {
    estimate_tps_with_gpu(model, quant, backend, path, cpu_cores, None, config)
}

/// Run mode to estimate speed under.
///
/// A MoE model on the CPU-offload path keeps its inactive experts in system RAM,
/// so per-token cost is bounded by DDR bandwidth. That is [`RunMode::MoeOffload`],
/// which `fit.rs` already calibrates — not the dense `CpuOffload` factor, which
/// would otherwise rank CPU offload *above* full-GPU execution.
fn speed_run_mode(path: PlanRunPath, model: &LlmModel) -> RunMode {
    match path {
        PlanRunPath::CpuOffload if model.is_moe => RunMode::MoeOffload,
        other => other.run_mode(),
    }
}

/// Bandwidth-aware tok/s estimation.
///
/// When the effective GPU bandwidth is known, this delegates to
/// [`crate::fit::estimate_tps`] so `plan` and `fit` cannot report different
/// speeds for the same model. This includes an explicit configuration override
/// from a hardware profile. Otherwise it falls back to fixed per-backend
/// constants, which is all we can do for an unrecognized GPU.
fn estimate_tps_with_gpu(
    model: &LlmModel,
    quant: &str,
    backend: GpuBackend,
    path: PlanRunPath,
    cpu_cores: usize,
    system: Option<&SystemSpecs>,
    config: &CalcConfig,
) -> f64 {
    use crate::fit::InferenceRuntime;

    let params = model
        .active_parameters
        .filter(|_| model.is_moe)
        .map(|p| (p as f64) / 1_000_000_000.0)
        .unwrap_or_else(|| model.params_b())
        .max(0.1);

    // Delegate to the shared estimator when we can resolve effective GPU
    // bandwidth. `resolve_gpu_bandwidth` first respects an explicit config
    // override, then falls back to the GPU-name table. Checking only the name
    // table here would silently discard a profile's bandwidth when its GPU name
    // is synthetic or intentionally omitted.
    //
    // This module used to reimplement the bandwidth formula as
    // `(bw / total_params_gb) * 0.55`, which ignored MoE sparsity entirely: only
    // the active experts are read per token, so a 30B-A3B model was estimated at
    // ~34 tok/s against fit.rs's ~160. Delegating keeps the MoE decomposition,
    // the VRAM cache-pressure penalty, and the run-mode factors in one place.
    //
    // `runtime` only selects fixed-constant K values inside `estimate_tps`; on
    // the bandwidth path it is unused, so LlamaCpp is a safe stand-in for a
    // subcommand that has no runtime concept of its own.
    if path != PlanRunPath::CpuOnly
        && let Some(specs) = system
        && (crate::fit::resolve_gpu_bandwidth(specs, config).is_some()
            || crate::fit::unified_ram_bandwidth_gbps(specs, config).is_some())
    {
        return crate::fit::estimate_tps(
            model,
            quant,
            specs,
            speed_run_mode(path, model),
            InferenceRuntime::LlamaCpp,
            config,
        );
    }

    // Fallback: fixed-constant approach
    let k: f64 = match backend {
        GpuBackend::Metal => 160.0,
        GpuBackend::Cuda => 220.0,
        GpuBackend::Rocm => 180.0,
        GpuBackend::Vulkan => 150.0,
        GpuBackend::Sycl => 100.0,
        GpuBackend::CpuArm => 90.0,
        GpuBackend::CpuX86 => 70.0,
        GpuBackend::Ascend => 390.0,
    };

    let mut base = (k / params) * quant_speed_multiplier(quant);

    if cpu_cores >= 8 {
        base *= 1.1;
    }

    // CPU-only should use CPU K regardless of detected GPU, matching fit.rs.
    if path == PlanRunPath::CpuOnly {
        let cpu_k = if cfg!(target_arch = "aarch64") {
            90.0
        } else {
            70.0
        };
        base = (cpu_k / params) * quant_speed_multiplier_cpu(quant);
        if cpu_cores >= 8 {
            base *= 1.1;
        }
    }

    // Run mode penalties — tunable via CalcConfig, mirroring fit.rs's fallback.
    // Previously hardcoded (0.5 for CpuOffload, nothing for CpuOnly), which both
    // ignored tuning and left CpuOnly 1/cpu_only-times faster than fit reported.
    base *= config.run_mode_factors.for_run_mode(path.run_mode());

    base.max(0.1)
}

/// VRAM the GPU path needs, given `model_mem` (weights + KV cache + overhead).
///
/// llama.cpp keeps the input embedding (`token_embd`) on the CPU whatever the
/// layer offload, so on a discrete card an untied GGUF model's vocab x hidden
/// table never reaches VRAM (#1339). A tied model's table is also its output
/// layer, which llama.cpp copies to the GPU, so it stays counted, as does any
/// model whose config does not say. Unified memory is one pool, so nothing
/// moves out of it. `fit` sizes its llama.cpp GPU-path quants with it too.
pub(crate) fn gpu_path_memory_gb(
    model: &LlmModel,
    quant: &str,
    model_mem: f64,
    system: &SystemSpecs,
) -> f64 {
    if system.unified_memory
        || !is_gguf_quant_label(quant)
        || model.tie_word_embeddings != Some(false)
    {
        return model_mem;
    }
    // Same table size and cap as the edge stage in `fit::pipeline_busiest_stage`.
    let bpp = quant_bpp(quant);
    let input_embedding_gb = match (model.vocab_size, model.hidden_size) {
        (Some(v), Some(h)) if v > 0 && h > 0 => weights_gib(f64::from(v) * f64::from(h) / 1e9, bpp)
            .min(weights_gib(model.params_b(), bpp) / 2.0),
        _ => 0.0,
    };
    model_mem - input_embedding_gb
}

/// The runtime `quant` is published for. `plan` takes a quant but no runtime,
/// and the two decide where an n-gram table is kept.
fn quant_runtime(quant: &str) -> InferenceRuntime {
    if is_gguf_quant_label(quant) {
        InferenceRuntime::LlamaCpp
    } else if quant.to_lowercase().starts_with("mlx") {
        InferenceRuntime::Mlx
    } else {
        InferenceRuntime::Vllm
    }
}

/// Grade a path's memory requirement against what the current machine actually has,
/// with the same thresholds `fit` uses.
///
/// `required_gb` and `available_gb` must describe the *same* memory pool: VRAM on
/// the GPU path, system RAM on the CPU paths. Passing `required_gb` as
/// `available_gb` makes `TooTight` and `Good` unreachable.
fn fit_level_for(path: PlanRunPath, required_gb: f64, available_gb: f64) -> FitLevel {
    match score_fit(required_gb, available_gb, path.run_mode()) {
        FitLevel::TooTight => FitLevel::TooTight,
        _ if path == PlanRunPath::CpuOnly => FitLevel::Marginal,
        level => level,
    }
}

/// Smallest core count at which `path` reaches `target_tps`, or `None` when the
/// target is out of reach.
///
/// `system` must be the same value the caller reports `estimated_tps` from.
/// Without it the GPU and CPU-offload paths are checked against the fixed
/// per-backend constants while the reported speed uses the GPU's bandwidth, so
/// a path could be rejected for a target its own reported speed exceeds.
fn minimum_cores_for_target(
    model: &LlmModel,
    quant: &str,
    backend: GpuBackend,
    path: PlanRunPath,
    target_tps: Option<f64>,
    system: Option<&SystemSpecs>,
    config: &CalcConfig,
) -> Option<usize> {
    let Some(target) = target_tps else {
        return Some(4);
    };

    for cores in 1..=64 {
        let tps = estimate_tps_with_gpu(model, quant, backend, path, cores, system, config);
        if tps >= target {
            return Some(cores);
        }
    }

    None
}

fn default_gpu_backend(system: &SystemSpecs) -> GpuBackend {
    if system.has_gpu {
        system.backend
    } else {
        GpuBackend::Cuda
    }
}

fn evaluate_current(
    model: &LlmModel,
    quant: &str,
    context: u32,
    kv_quant: KvQuant,
    target_tps: Option<f64>,
    system: &SystemSpecs,
    config: &CalcConfig,
) -> PlanCurrentStatus {
    let model_mem = model.estimate_memory_gb_with_kv(quant, context, kv_quant);
    let runtime = quant_runtime(quant);
    let ram_mem = model_mem + ngram_table_gb(model, quant, runtime);
    // Free VRAM when the backend reports it, so a card another process has
    // filled is not graded as if it were empty (#835).
    let gpu_vram = system.gpu_fit_pool_gb();

    let mut candidates: Vec<(FitLevel, PlanRunPath, f64)> = Vec::new();

    if system.has_gpu && gpu_vram > 0.0 {
        let gpu_mem = gpu_path_memory_gb(model, quant, model_mem, system)
            + ngram_table_vram_gb(model, quant, runtime, system);
        let gpu_fit = fit_level_for(PlanRunPath::Gpu, gpu_mem, gpu_vram);
        let gpu_tps = estimate_tps_with_gpu(
            model,
            quant,
            system.backend,
            PlanRunPath::Gpu,
            system.total_cpu_cores,
            Some(system),
            config,
        );
        if target_tps.is_none_or(|t| gpu_tps >= t) {
            candidates.push((gpu_fit, PlanRunPath::Gpu, gpu_tps));
        }

        if !system.unified_memory {
            let offload_fit =
                fit_level_for(PlanRunPath::CpuOffload, ram_mem, system.available_ram_gb);
            let offload_tps = estimate_tps_with_gpu(
                model,
                quant,
                system.backend,
                PlanRunPath::CpuOffload,
                system.total_cpu_cores,
                Some(system),
                config,
            );
            if target_tps.is_none_or(|t| offload_tps >= t) {
                candidates.push((offload_fit, PlanRunPath::CpuOffload, offload_tps));
            }
        }
    }

    let cpu_fit = fit_level_for(PlanRunPath::CpuOnly, ram_mem, system.available_ram_gb);
    let cpu_tps = estimate_tps(
        model,
        quant,
        system.backend,
        PlanRunPath::CpuOnly,
        system.total_cpu_cores,
        config,
    );
    if target_tps.is_none_or(|t| cpu_tps >= t) {
        candidates.push((cpu_fit, PlanRunPath::CpuOnly, cpu_tps));
    }

    candidates.sort_by(|a, b| {
        let rank = |fit: FitLevel| match fit {
            FitLevel::Perfect => 4,
            FitLevel::Good => 3,
            FitLevel::Marginal => 2,
            FitLevel::TooTight => 1,
        };
        rank(b.0).cmp(&rank(a.0)).then_with(|| {
            let p = |path: PlanRunPath| match path {
                PlanRunPath::Gpu => 3,
                PlanRunPath::CpuOffload => 2,
                PlanRunPath::CpuOnly => 1,
            };
            p(b.1).cmp(&p(a.1))
        })
    });

    if let Some((fit_level, path, tps)) = candidates.first() {
        PlanCurrentStatus {
            fit_level: *fit_level,
            run_mode: path.run_mode(),
            estimated_tps: *tps,
        }
    } else {
        PlanCurrentStatus {
            fit_level: FitLevel::TooTight,
            run_mode: RunMode::CpuOnly,
            estimated_tps: 0.0,
        }
    }
}

// One arg over clippy's limit: threading `config` is the point of this change,
// and the alternative (a params struct) would churn every call site for no gain.
#[allow(clippy::too_many_arguments)]
fn build_path_estimate(
    model: &LlmModel,
    quant: &str,
    context: u32,
    kv_quant: KvQuant,
    target_tps: Option<f64>,
    path: PlanRunPath,
    system: &SystemSpecs,
    config: &CalcConfig,
) -> PathEstimate {
    let model_mem = model.estimate_memory_gb_with_kv(quant, context, kv_quant);
    let table_ram_gb = ngram_table_gb(model, quant, quant_runtime(quant));
    let table_vram_gb = ngram_table_vram_gb(model, quant, quant_runtime(quant), system);
    let backend = default_gpu_backend(system);
    let mut notes = vec![];

    let min_cores = match minimum_cores_for_target(
        model,
        quant,
        backend,
        path,
        target_tps,
        Some(system),
        config,
    ) {
        Some(c) => c,
        None => {
            return PathEstimate {
                path,
                feasible: false,
                minimum: None,
                recommended: None,
                estimated_tps: None,
                fit_level: None,
                notes: vec![
                    "Target TPS is not reachable under current speed heuristics".to_string(),
                ],
            };
        }
    };

    let recommended_cores = min_cores.max(8);

    match path {
        PlanRunPath::Gpu => {
            let min_vram = gpu_path_memory_gb(model, quant, model_mem, system) + table_vram_gb;
            let rec_vram = model
                .recommended_ram_gb
                .max((model_mem + table_vram_gb) * 1.2);
            // A table that is not in VRAM is in system RAM.
            let min_ram = (model_mem * 0.2).max(8.0) + table_ram_gb - table_vram_gb;
            let rec_ram = (min_ram * 1.25).max(12.0);
            let tps =
                estimate_tps_with_gpu(model, quant, backend, path, min_cores, Some(system), config);

            let available_vram = system.gpu_fit_pool_gb();
            let fit = fit_level_for(path, min_vram, available_vram);
            if let Some(free) = system.gpu_available_gb
                && !system.unified_memory
                && free
                    < system
                        .total_gpu_vram_gb
                        .or(system.gpu_vram_gb)
                        .unwrap_or(0.0)
            {
                notes.push(format!(
                    "Graded against {free:.1} GB of VRAM currently free, not total capacity"
                ));
            }
            notes.push(
                "Estimated from quant/context memory and fit headroom thresholds".to_string(),
            );

            PathEstimate {
                path,
                feasible: true,
                minimum: Some(HardwareEstimate {
                    vram_gb: Some(min_vram),
                    ram_gb: min_ram,
                    cpu_cores: min_cores,
                }),
                recommended: Some(HardwareEstimate {
                    vram_gb: Some(rec_vram),
                    ram_gb: rec_ram,
                    cpu_cores: recommended_cores,
                }),
                estimated_tps: Some(tps),
                fit_level: Some(fit),
                notes,
            }
        }
        PlanRunPath::CpuOffload => {
            if system.unified_memory {
                return PathEstimate {
                    path,
                    feasible: false,
                    minimum: None,
                    recommended: None,
                    estimated_tps: None,
                    fit_level: None,
                    notes: vec!["CPU offload is skipped on unified-memory systems".to_string()],
                };
            }

            let min_vram = 2.0;
            let rec_vram = 4.0;
            let min_ram = model_mem + table_ram_gb;
            let rec_ram = min_ram * 1.2;
            let fit = fit_level_for(path, min_ram, system.available_ram_gb);
            let tps =
                estimate_tps_with_gpu(model, quant, backend, path, min_cores, Some(system), config);
            notes.push("RAM is the primary memory pool for CPU offload".to_string());

            PathEstimate {
                path,
                feasible: true,
                minimum: Some(HardwareEstimate {
                    vram_gb: Some(min_vram),
                    ram_gb: min_ram,
                    cpu_cores: min_cores,
                }),
                recommended: Some(HardwareEstimate {
                    vram_gb: Some(rec_vram),
                    ram_gb: rec_ram,
                    cpu_cores: recommended_cores,
                }),
                estimated_tps: Some(tps),
                fit_level: Some(fit),
                notes,
            }
        }
        PlanRunPath::CpuOnly => {
            let min_ram = model_mem + table_ram_gb;
            let rec_ram = min_ram * 1.2;
            let fit = fit_level_for(path, min_ram, system.available_ram_gb);
            let tps = estimate_tps(model, quant, GpuBackend::CpuX86, path, min_cores, config);
            notes.push(
                "CPU-only fit is always capped at Marginal in current heuristics".to_string(),
            );

            PathEstimate {
                path,
                feasible: true,
                minimum: Some(HardwareEstimate {
                    vram_gb: None,
                    ram_gb: min_ram,
                    cpu_cores: min_cores,
                }),
                recommended: Some(HardwareEstimate {
                    vram_gb: None,
                    ram_gb: rec_ram,
                    cpu_cores: recommended_cores,
                }),
                estimated_tps: Some(tps),
                fit_level: Some(fit),
                notes,
            }
        }
    }
}

/// Build a plan using the default calculation config.
///
/// Kept for API compatibility. Callers holding a user-tuned [`CalcConfig`] —
/// notably the TUI, whose Advanced Configuration panel can change `efficiency`
/// and `ddr_bandwidth_gbps` — should call [`estimate_model_plan_with_config`],
/// otherwise `plan` and `fit` report different speeds despite sharing the same
/// estimator.
pub fn estimate_model_plan(
    model: &LlmModel,
    request: &PlanRequest,
    system: &SystemSpecs,
) -> Result<PlanEstimate, String> {
    estimate_model_plan_with_config(model, request, system, &CalcConfig::default())
}

/// Build a plan under an explicit [`CalcConfig`], so speed estimates honour the
/// same tuning `fit` uses.
pub fn estimate_model_plan_with_config(
    model: &LlmModel,
    request: &PlanRequest,
    system: &SystemSpecs,
    config: &CalcConfig,
) -> Result<PlanEstimate, String> {
    if request.context == 0 {
        return Err("--context must be greater than 0".to_string());
    }
    if let Some(target) = request.target_tps {
        if !target.is_finite() {
            return Err("--target-tps must be finite".to_string());
        }
        if target <= 0.0 {
            return Err("--target-tps must be greater than 0".to_string());
        }
    }

    let quant = if let Some(ref q) = request.quant {
        normalize_quant(q).ok_or_else(|| format!("Unsupported quantization '{}'.", q))?
    } else if model.is_mxfp4_native() {
        // The catalog default is a K-quant label, but these weights ship as
        // MXFP4 and every GGUF of them stays that size.
        "MXFP4".to_string()
    } else {
        model.quantization.clone()
    };
    let non_native_quant_note = (model.is_mxfp4_native() && quant != "MXFP4").then(|| {
        format!(
            "{} ships MXFP4-native weights and GGUF builds keep the experts in MXFP4, \
             so a {quant} build is close to the MXFP4 size and speed; this estimate prices \
             it as a full {quant} model and is pessimistic. Use --quant MXFP4.",
            model.name
        )
    });

    let kv_quant = request.kv_quant.unwrap_or_default();

    // TurboQuant gating: only valid on vLLM + CUDA. We don't have an
    // explicit "runtime" field on PlanRequest yet, so use the system
    // backend as a proxy. The CLI passes through `force_runtime`
    // separately on `recommend`/`fit` but `plan` is single-model so we
    // gate on backend == Cuda. If the user really wants to model TQ on
    // a non-CUDA box for planning purposes they can override --memory.
    if kv_quant == KvQuant::TurboQuant && system.backend != GpuBackend::Cuda {
        return Err("TurboQuant KV cache is only supported on vLLM + CUDA. \
             It is not in upstream vLLM yet (see 0xSero/turboquant). \
             Use --kv-quant fp8 / q8_0 / q4_0 for llama.cpp backends."
            .to_string());
    }

    let context = request.context;
    // `plan --context` is explicit; use it for throughput calculations too,
    // especially dense CPU offload where KV-cache growth changes layer placement.
    let mut plan_config = config.clone();
    plan_config.context_cap = Some(context);
    let mut run_paths = vec![
        build_path_estimate(
            model,
            &quant,
            context,
            kv_quant,
            request.target_tps,
            PlanRunPath::Gpu,
            system,
            &plan_config,
        ),
        build_path_estimate(
            model,
            &quant,
            context,
            kv_quant,
            request.target_tps,
            PlanRunPath::CpuOffload,
            system,
            &plan_config,
        ),
        build_path_estimate(
            model,
            &quant,
            context,
            kv_quant,
            request.target_tps,
            PlanRunPath::CpuOnly,
            system,
            &plan_config,
        ),
    ];
    if let Some(note) = non_native_quant_note {
        for path in &mut run_paths {
            path.notes.push(note.clone());
        }
    }

    let current = evaluate_current(
        model,
        &quant,
        context,
        kv_quant,
        request.target_tps,
        system,
        &plan_config,
    );
    let kv_alternatives = compute_kv_alternatives(model, &quant, context, system);

    let preferred = run_paths
        .iter()
        .find(|p| p.path == PlanRunPath::Gpu && p.feasible)
        .or_else(|| {
            run_paths
                .iter()
                .find(|p| p.path == PlanRunPath::CpuOffload && p.feasible)
        })
        .or_else(|| {
            run_paths
                .iter()
                .find(|p| p.path == PlanRunPath::CpuOnly && p.feasible)
        })
        .ok_or_else(|| "No feasible run path found for this configuration".to_string())?;

    let minimum = preferred
        .minimum
        .clone()
        .ok_or_else(|| "Missing minimum estimate".to_string())?;
    let recommended = preferred
        .recommended
        .clone()
        .ok_or_else(|| "Missing recommended estimate".to_string())?;

    let mut upgrade_deltas = Vec::new();

    // Upgrade sizing is a capacity question, so it stays on total VRAM: what
    // another process holds right now is not something to buy around.
    let current_vram = system
        .total_gpu_vram_gb
        .or(system.gpu_vram_gb)
        .unwrap_or(0.0);
    if let Some(gpu_path) = run_paths.iter().find(|p| p.path == PlanRunPath::Gpu)
        && let Some(min_hw) = &gpu_path.minimum
    {
        // VRAM at which the requirement drops to each verdict's ratio ceiling.
        let need = min_hw.vram_gb.unwrap_or(0.0);
        let add_good = (need / FIT_GOOD_MAX_RATIO - current_vram).max(0.0);
        upgrade_deltas.push(UpgradeDelta {
            resource: "vram_gb".to_string(),
            add_gb: Some(add_good),
            add_cores: None,
            target_fit: Some(FitLevel::Good),
            path: PlanRunPath::Gpu,
            description: format!("+{add_good:.1} GB VRAM -> Good"),
        });
        let add_perfect = (need / FIT_PERFECT_MAX_RATIO - current_vram).max(0.0);
        upgrade_deltas.push(UpgradeDelta {
            resource: "vram_gb".to_string(),
            add_gb: Some(add_perfect),
            add_cores: None,
            target_fit: Some(FitLevel::Perfect),
            path: PlanRunPath::Gpu,
            description: format!("+{add_perfect:.1} GB VRAM -> Perfect"),
        });
    }

    let current_ram = system.available_ram_gb;
    if minimum.ram_gb > current_ram {
        let add_ram = minimum.ram_gb - current_ram;
        upgrade_deltas.push(UpgradeDelta {
            resource: "ram_gb".to_string(),
            add_gb: Some(add_ram),
            add_cores: None,
            target_fit: Some(FitLevel::Marginal),
            path: preferred.path,
            description: format!("+{add_ram:.1} GB RAM -> Runnable"),
        });
    }

    if minimum.cpu_cores > system.total_cpu_cores {
        let add_cores = minimum.cpu_cores - system.total_cpu_cores;
        upgrade_deltas.push(UpgradeDelta {
            resource: "cpu_cores".to_string(),
            add_gb: None,
            add_cores: Some(add_cores),
            target_fit: None,
            path: preferred.path,
            description: format!("+{add_cores} CPU cores -> Target TPS"),
        });
    }

    Ok(PlanEstimate {
        estimate_notice: "Estimate-based output using current llmfit fit/speed heuristics; not an exact benchmark."
            .to_string(),
        model_name: model.name.clone(),
        provider: model.provider.clone(),
        context,
        disk_size_gb: model.estimate_disk_gb(&quant),
        quantization: quant,
        kv_quant,
        target_tps: request.target_tps,
        minimum,
        recommended,
        run_paths,
        current,
        upgrade_deltas,
        kv_alternatives,
    })
}

/// Build the "what if" KV quant rows for the plan output. Includes every
/// option, marking unsupported ones (TurboQuant on non CUDA backends) so the
/// UI can render them with a caveat instead of hiding them.
fn compute_kv_alternatives(
    model: &LlmModel,
    quant: &str,
    context: u32,
    system: &SystemSpecs,
) -> Vec<KvQuantAlternative> {
    let baseline_kv = model.kv_cache_gb(context, KvQuant::Fp16);
    let layout = model.effective_attention_layout();
    let runtime = quant_runtime(quant);
    let table_gb = if system.has_gpu {
        ngram_table_vram_gb(model, quant, runtime, system)
    } else {
        ngram_table_gb(model, quant, runtime)
    };

    KvQuant::all()
        .iter()
        .map(|&kv| {
            let kv_gb = model.kv_cache_gb(context, kv);
            let mem = model.estimate_memory_gb_with_kv(quant, context, kv) + table_gb;
            let savings = if baseline_kv > 0.0 {
                (1.0 - kv_gb / baseline_kv).max(0.0)
            } else {
                0.0
            };

            let supported = match kv {
                KvQuant::TurboQuant => system.backend == GpuBackend::Cuda,
                _ => true,
            };

            let note = match kv {
                KvQuant::TurboQuant => {
                    let mut parts: Vec<String> = Vec::new();
                    parts.push(
                        "Experimental: not in upstream vLLM, see 0xSero/turboquant".to_string(),
                    );
                    if let Some(l) = layout {
                        parts.push(format!(
                            "applies to {} full-attention layers; {} recurrent layers use fixed state covered by runtime overhead",
                            l.full, l.linear
                        ));
                    }
                    if !supported {
                        parts.push("requires vLLM + CUDA".to_string());
                    }
                    Some(parts.join("; "))
                }
                KvQuant::Fp8 => Some("vLLM and llama.cpp builds with fp8 KV support".to_string()),
                KvQuant::Q8_0 => {
                    Some("llama.cpp --cache-type-k q8_0 --cache-type-v q8_0".to_string())
                }
                KvQuant::Q4_0 => Some(
                    "llama.cpp --cache-type-k q4_0 --cache-type-v q4_0 (quality drop)".to_string(),
                ),
                KvQuant::Fp16 => None,
            };

            KvQuantAlternative {
                kv_quant: kv,
                memory_required_gb: mem,
                kv_cache_gb: kv_gb,
                savings_fraction: savings,
                note,
                supported,
            }
        })
        .collect()
}

pub fn resolve_model_selector<'a>(
    models: &'a [LlmModel],
    selector: &str,
) -> Result<&'a LlmModel, String> {
    let needle = selector.trim().to_lowercase();
    if needle.is_empty() {
        return Err("Model selector cannot be empty".to_string());
    }

    let exact: Vec<&LlmModel> = models
        .iter()
        .filter(|m| m.name.to_lowercase() == needle)
        .collect();
    if exact.len() == 1 {
        return Ok(exact[0]);
    }

    let partial: Vec<&LlmModel> = models
        .iter()
        .filter(|m| m.name.to_lowercase().contains(&needle))
        .collect();

    match partial.len() {
        0 => Err(format!("No model found matching '{}'.", selector)),
        1 => Ok(partial[0]),
        _ => {
            let suggestions = partial
                .iter()
                .take(10)
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!(
                "Model selector '{}' is ambiguous. Matches: {}",
                selector, suggestions
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CalcConfig {
        CalcConfig::default()
    }

    fn test_model() -> LlmModel {
        LlmModel {
            name: "Qwen-Test-7B".to_string(),
            provider: "Qwen".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 6.0,
            recommended_ram_gb: 12.0,
            min_vram_gb: Some(6.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 32768,
            use_case: "Coding".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: crate::models::ModelFormat::default(),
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
            ngram_table_params: None,
            hf_downloads: None,
            shared_expert_intermediate_size: None,
            architecture: None,
        }
    }

    fn test_specs() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 24.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(12.0),
            total_gpu_vram_gb: Some(12.0),
            gpu_available_gb: None,
            gpu_name: Some("Test GPU".to_string()),
            gpu_count: 1,
            unified_memory: false,
            backend: GpuBackend::Cuda,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    #[test]
    fn test_normalize_quant() {
        assert_eq!(normalize_quant("q4_k_m"), Some("Q4_K_M".to_string()));
        assert_eq!(normalize_quant("mlx-4bit"), Some("mlx-4bit".to_string()));
        assert_eq!(normalize_quant("bad"), None);
    }

    #[test]
    fn test_normalize_quant_all_supported() {
        // Every label the estimator can size is accepted in any ASCII case, so
        // the flag never refuses a label another surface prints.
        for q in crate::models::QUANT_LABELS {
            assert_eq!(
                normalize_quant(&q.to_lowercase()),
                Some(q.to_string()),
                "lowercase '{}' should normalize",
                q
            );
            assert_eq!(
                normalize_quant(q),
                Some(q.to_string()),
                "canonical '{}' should normalize",
                q
            );
        }
    }

    #[test]
    fn test_normalize_quant_accepts_labels_plan_prints() {
        // `plan` prices a model at its catalog quantization. Labels that only
        // reach the catalog through non-K-quant repos used to print but be
        // refused as `--quant` overrides. The labels themselves were sized in
        // #1328; this follows up by letting the flag name them.
        for label in [
            "NVFP4",
            "I2_S",
            "TQ2_0",
            "TQ1_0",
            "UD-Q4_K_S",
            "AutoRound-6bit",
        ] {
            assert_eq!(normalize_quant(label), Some(label.to_string()));
            assert_eq!(
                normalize_quant(&label.to_lowercase()),
                Some(label.to_string())
            );
        }
    }

    #[test]
    fn test_normalize_quant_rejects_unpriced_labels() {
        // No `quant_bpp` arm sizes these, so accepting them would silently
        // price the model at the 0.58 bytes/param fallback.
        for label in ["Q4_K_S", "TQ3_0", "not-a-quant"] {
            assert_eq!(
                normalize_quant(label),
                None,
                "'{}' has no sizing arm",
                label
            );
        }
    }

    #[test]
    fn test_normalize_quant_whitespace_handling() {
        assert_eq!(normalize_quant("  q4_k_m  "), Some("Q4_K_M".to_string()));
        assert_eq!(normalize_quant(""), None);
        assert_eq!(normalize_quant("   "), None);
    }

    #[test]
    fn plan_cpu_offload_tps_uses_the_requested_context() {
        let mut model = test_model();
        model.name = "Qwen/Qwen3.8-27B".to_string();
        model.parameter_count = "27B".to_string();
        model.parameters_raw = Some(27_000_000_000);
        model.quantization = "Q5_K_M".to_string();
        model.context_length = 32768;
        model.architecture = Some("qwen3_5".to_string());
        model.num_hidden_layers = Some(64);
        model.num_attention_heads = Some(24);
        model.num_key_value_heads = Some(4);
        model.head_dim = Some(256);
        let layout = model
            .effective_attention_layout()
            .expect("Qwen3.8 hybrid attention layout should be inferred");
        assert_eq!(layout.full, 16);
        assert_eq!(layout.linear, 48);

        let specs = SystemSpecs {
            total_ram_gb: 64.0,
            available_ram_gb: 62.0,
            gpu_name: Some("AMD Radeon RX 7900 XT".to_string()),
            gpu_vram_gb: Some(20.0),
            total_gpu_vram_gb: Some(20.0),
            // 20 GB board with 18.5 GB currently available to the inference process.
            gpu_available_gb: Some(18.5),
            backend: GpuBackend::Rocm,
            ..test_specs()
        };
        // Pin DDR bandwidth so the context regression is independent of host speed.
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(50.0),
            ..CalcConfig::default()
        };
        let offload_tps = |context| {
            let request = PlanRequest {
                context,
                quant: Some("Q5_K_M".to_string()),
                target_tps: None,
                kv_quant: None,
            };
            let plan = estimate_model_plan_with_config(&model, &request, &specs, &config)
                .expect("plan should build");
            plan.run_paths
                .iter()
                .find(|path| path.path == PlanRunPath::CpuOffload)
                .and_then(|path| path.estimated_tps)
                .expect("CPU-offload TPS should be available")
        };

        let at_8k = offload_tps(8192);
        let at_32k = offload_tps(32768);
        assert!(
            at_32k < at_8k * 0.8,
            "32k context should account for CPU-spilled layers: 8k={at_8k:.1} tok/s, 32k={at_32k:.1} tok/s"
        );
    }

    #[test]
    fn test_estimate_model_plan() {
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q4_K_M".to_string()),
            target_tps: Some(8.0),
            kv_quant: None,
        };
        let plan =
            estimate_model_plan(&test_model(), &req, &test_specs()).expect("plan should build");
        assert_eq!(plan.quantization, "Q4_K_M");
        assert!(!plan.run_paths.is_empty());
        assert!(plan.minimum.ram_gb > 0.0);
    }

    #[test]
    fn test_plan_accepts_the_label_its_default_path_prints() {
        // The default path prices the model at its catalog quantization and
        // prints that label. Asking for the printed label explicitly must
        // select the same plan instead of failing as unsupported (NVFP4 is
        // printed as the default but `--quant NVFP4` was refused).
        let mut model = test_model();
        model.quantization = "NVFP4".to_string();
        let request = |quant: Option<&str>| PlanRequest {
            context: 8192,
            quant: quant.map(str::to_string),
            target_tps: None,
            kv_quant: None,
        };

        let default_plan =
            estimate_model_plan(&model, &request(None), &test_specs()).expect("default plan");
        let explicit_plan = estimate_model_plan(&model, &request(Some("NVFP4")), &test_specs())
            .expect("explicit plan");

        assert_eq!(default_plan.quantization, "NVFP4");
        assert_eq!(explicit_plan.quantization, default_plan.quantization);
        assert_eq!(explicit_plan.disk_size_gb, default_plan.disk_size_gb);
        assert_eq!(explicit_plan.minimum.vram_gb, default_plan.minimum.vram_gb);
    }

    #[test]
    fn plan_disk_size_uses_resolved_quant_and_total_moe_weights() {
        let mut model = test_model();
        model.parameters_raw = Some(8_000_000_000);
        model.is_moe = true;
        model.active_parameters = Some(1_000_000_000);
        for (quant, expected_quant, expected_gb) in [
            (None, "Q4_K_M", 4.64),
            (Some(" q8_0 "), "Q8_0", 8.4),
            (Some("mlx-4bit"), "mlx-4bit", 4.4),
            (Some("autoround-4bit"), "AutoRound-4bit", 4.0),
            (Some(" AUTOROUND-8BIT "), "AutoRound-8bit", 8.0),
        ] {
            let request = PlanRequest {
                context: 8192,
                quant: quant.map(str::to_string),
                target_tps: None,
                kv_quant: None,
            };
            let plan = estimate_model_plan(&model, &request, &test_specs()).expect("plan");
            let json = serde_json::to_value(plan).expect("serialize plan");
            assert_eq!(json["quantization"], expected_quant);
            let disk = json["disk_size_gb"].as_f64().expect("numeric disk size");
            assert!((disk - expected_gb).abs() < 1e-10);
        }
    }

    #[test]
    fn plan_counts_an_ngram_table_where_the_quants_runtime_keeps_it() {
        let plain = test_model();
        let model = LlmModel {
            ngram_table_params: Some(4_000_000_000),
            ..plain.clone()
        };
        let mut unified = test_specs();
        unified.unified_memory = true;
        let discrete = test_specs();
        let (mlx, vllm) = (4.0 * 0.55, 4.0 * 0.5);
        // (quant, system, extra GPU memory, extra RAM on the CPU path)
        for (quant, system, gpu_gb, ram_gb) in [
            ("Q4_K_M", &unified, 0.0, 0.0),
            ("mlx-4bit", &unified, mlx, mlx),
            ("AWQ-4bit", &unified, vllm, vllm),
            ("AWQ-4bit", &discrete, 0.0, vllm),
        ] {
            let request = PlanRequest {
                context: 8192,
                quant: Some(quant.to_string()),
                target_tps: None,
                kv_quant: None,
            };
            let plan = |model| estimate_model_plan(model, &request, system).expect("plan");
            let (with, without) = (plan(&model), plan(&plain));
            let extra = |path: PlanRunPath, size: fn(&HardwareEstimate) -> f64| {
                let of = |plan: &PlanEstimate| {
                    let found = plan.run_paths.iter().find(|p| p.path == path);
                    size(found.and_then(|p| p.minimum.as_ref()).expect("minimum"))
                };
                of(&with) - of(&without)
            };
            let close = |got: f64, want_gb: f64| (got - weights_gib(want_gb, 1.0)).abs() < 1e-9;
            let vram = extra(PlanRunPath::Gpu, |hw| hw.vram_gb.unwrap_or(0.0));
            assert!(close(vram, gpu_gb), "{quant}: {vram}");
            // What vLLM keeps out of VRAM is asked of system RAM.
            let host = extra(PlanRunPath::Gpu, |hw| hw.ram_gb);
            assert!(close(host, ram_gb - gpu_gb), "{quant}: {host}");
            let ram = extra(PlanRunPath::CpuOnly, |hw| hw.ram_gb);
            assert!(close(ram, ram_gb), "{quant}: {ram}");
            // The table is in the files whatever runs them.
            let disk = with.disk_size_gb - without.disk_size_gb;
            assert!(
                (disk - 4.0 * quant_bpp(quant)).abs() < 1e-9,
                "{quant}: {disk}"
            );
        }
    }

    #[test]
    fn plan_disk_size_is_independent_of_context_and_kv_cache() {
        let request = PlanRequest {
            context: 1024,
            quant: None,
            target_tps: None,
            kv_quant: None,
        };
        let small = estimate_model_plan(&test_model(), &request, &test_specs()).expect("plan");
        let large = estimate_model_plan(
            &test_model(),
            &PlanRequest {
                context: 32768,
                kv_quant: Some(KvQuant::Q4_0),
                ..request
            },
            &test_specs(),
        )
        .expect("plan");
        assert!(large.minimum.vram_gb > small.minimum.vram_gb);
        let small = serde_json::to_value(small).expect("serialize plan");
        let large = serde_json::to_value(large).expect("serialize plan");
        assert!(small["disk_size_gb"].is_number());
        assert_eq!(small["disk_size_gb"], large["disk_size_gb"]);
    }

    #[test]
    fn test_estimate_model_plan_zero_context_errors() {
        let req = PlanRequest {
            context: 0,
            quant: None,
            target_tps: None,
            kv_quant: None,
        };
        let result = estimate_model_plan(&test_model(), &req, &test_specs());
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .contains("--context must be greater than 0")
        );
    }

    #[test]
    fn test_estimate_model_plan_negative_tps_errors() {
        let req = PlanRequest {
            context: 4096,
            quant: None,
            target_tps: Some(-5.0),
            kv_quant: None,
        };
        let result = estimate_model_plan(&test_model(), &req, &test_specs());
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .contains("--target-tps must be greater than 0")
        );
    }

    #[test]
    fn test_estimate_model_plan_non_finite_tps_errors() {
        for target in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let req = PlanRequest {
                context: 4096,
                quant: None,
                target_tps: Some(target),
                kv_quant: None,
            };
            let err = estimate_model_plan(&test_model(), &req, &test_specs()).unwrap_err();
            assert_eq!(err, "--target-tps must be finite", "target: {target}");
        }
    }

    #[test]
    fn test_estimate_model_plan_invalid_quant_errors() {
        let req = PlanRequest {
            context: 4096,
            quant: Some("INVALID_QUANT".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let result = estimate_model_plan(&test_model(), &req, &test_specs());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unsupported quantization"));
    }

    #[test]
    fn test_estimate_model_plan_uses_model_quant_when_none() {
        let req = PlanRequest {
            context: 4096,
            quant: None,
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&test_model(), &req, &test_specs()).unwrap();
        assert_eq!(plan.quantization, "Q4_K_M"); // model default
    }

    #[test]
    fn test_estimate_model_plan_has_three_run_paths() {
        let req = PlanRequest {
            context: 4096,
            quant: None,
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&test_model(), &req, &test_specs()).unwrap();
        assert_eq!(plan.run_paths.len(), 3);
        assert_eq!(plan.run_paths[0].path, PlanRunPath::Gpu);
        assert_eq!(plan.run_paths[1].path, PlanRunPath::CpuOffload);
        assert_eq!(plan.run_paths[2].path, PlanRunPath::CpuOnly);
    }

    #[test]
    fn test_estimate_model_plan_gpu_path_feasible() {
        let req = PlanRequest {
            context: 4096,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&test_model(), &req, &test_specs()).unwrap();
        let gpu_path = &plan.run_paths[0];
        assert!(gpu_path.feasible);
        assert!(gpu_path.minimum.is_some());
        assert!(gpu_path.recommended.is_some());
        assert!(gpu_path.estimated_tps.unwrap() > 0.0);
    }

    // ── fit_level_for ────────────────────────────────────────────────

    #[test]
    fn test_fit_level_for_gpu_perfect() {
        let fit = fit_level_for(PlanRunPath::Gpu, 8.0, 24.0);
        assert_eq!(fit, FitLevel::Perfect);
    }

    #[test]
    fn test_fit_level_for_gpu_good() {
        // 8 / 10 = 80% of VRAM: past the Perfect ratio, within Good
        let fit = fit_level_for(PlanRunPath::Gpu, 8.0, 10.0);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_fit_level_for_gpu_marginal() {
        // 8 / 8.5 = 94% of VRAM: past Good, within the Marginal ceiling
        let fit = fit_level_for(PlanRunPath::Gpu, 8.0, 8.5);
        assert_eq!(fit, FitLevel::Marginal);
    }

    #[test]
    fn test_fit_level_for_too_tight() {
        let fit = fit_level_for(PlanRunPath::Gpu, 24.0, 8.0);
        assert_eq!(fit, FitLevel::TooTight);
    }

    #[test]
    fn test_fit_level_for_cpu_offload_caps_at_good() {
        let fit = fit_level_for(PlanRunPath::CpuOffload, 8.0, 24.0);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_fit_level_for_cpu_only_always_marginal() {
        let fit = fit_level_for(PlanRunPath::CpuOnly, 4.0, 64.0);
        assert_eq!(fit, FitLevel::Marginal);
    }

    // ── PlanRunPath ──────────────────────────────────────────────────

    #[test]
    fn test_plan_run_path_labels() {
        assert_eq!(PlanRunPath::Gpu.label(), "GPU");
        assert_eq!(PlanRunPath::CpuOffload.label(), "CPU offload");
        assert_eq!(PlanRunPath::CpuOnly.label(), "CPU-only");
    }

    #[test]
    fn test_plan_run_path_to_run_mode() {
        assert_eq!(PlanRunPath::Gpu.run_mode(), RunMode::Gpu);
        assert_eq!(PlanRunPath::CpuOffload.run_mode(), RunMode::CpuOffload);
        assert_eq!(PlanRunPath::CpuOnly.run_mode(), RunMode::CpuOnly);
    }

    // ── estimate_tps ─────────────────────────────────────────────────

    #[test]
    fn test_estimate_tps_gpu_faster_than_cpu() {
        let model = test_model();
        let gpu_tps = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            &cfg(),
        );
        let cpu_tps = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::CpuX86,
            PlanRunPath::CpuOnly,
            8,
            &cfg(),
        );
        assert!(gpu_tps > cpu_tps);
    }

    #[test]
    fn test_estimate_tps_cpu_offload_slower_than_gpu() {
        let model = test_model();
        let gpu_tps = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            &cfg(),
        );
        let offload_tps = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::CpuOffload,
            8,
            &cfg(),
        );
        assert!(gpu_tps > offload_tps);
    }

    #[test]
    fn test_estimate_tps_more_cores_helps() {
        let model = test_model();
        let tps_4 = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            4,
            &cfg(),
        );
        let tps_16 = estimate_tps(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            16,
            &cfg(),
        );
        assert!(tps_16 >= tps_4);
    }

    /// Specs whose GPU name resolves to a known memory bandwidth, so the
    /// bandwidth path (not the fixed-constant fallback) is exercised.
    fn test_specs_known_gpu() -> SystemSpecs {
        SystemSpecs {
            gpu_name: Some("NVIDIA GeForce RTX 4090".to_string()),
            gpu_vram_gb: Some(24.0),
            total_gpu_vram_gb: Some(24.0),
            ..test_specs()
        }
    }

    /// A sparse MoE model in the shape of Qwen3-30B-A3B: 30B total, 3.3B active.
    fn test_moe_model() -> LlmModel {
        LlmModel {
            name: "Qwen-Test-30B-A3B".to_string(),
            parameter_count: "30B".to_string(),
            parameters_raw: Some(30_000_000_000),
            is_moe: true,
            num_experts: Some(128),
            active_experts: Some(8),
            active_parameters: Some(3_300_000_000),
            ..test_model()
        }
    }

    #[test]
    fn test_estimate_tps_with_known_gpu_uses_bandwidth() {
        let model = test_model();
        let specs = test_specs_known_gpu();
        let bw_tps = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            Some(&specs),
            &cfg(),
        );
        let fallback_tps = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            None,
            &cfg(),
        );
        // Known GPU should give a different (bandwidth-based) estimate
        assert!((bw_tps - fallback_tps).abs() > 0.01);
    }

    /// A tuned `CalcConfig` must reach the estimator. Previously `plan` always
    /// used `CalcConfig::default()`, so a user who raised `efficiency` in the TUI
    /// Advanced Config panel saw `fit` and `plan` disagree despite sharing the
    /// same formula.
    #[test]
    fn test_plan_honours_calc_config_efficiency() {
        let model = test_model();
        let specs = test_specs_known_gpu();
        let tuned = CalcConfig {
            efficiency: 0.80,
            ..CalcConfig::default()
        };

        let default_tps = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            Some(&specs),
            &cfg(),
        );
        let tuned_tps = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            Some(&specs),
            &tuned,
        );

        assert!(
            tuned_tps > default_tps,
            "raising efficiency 0.55 -> 0.80 should raise the estimate: \
             default={default_tps} tuned={tuned_tps}"
        );

        // and it must still agree with `fit` under that same config
        let fit_tps = crate::fit::estimate_tps(
            &model,
            "Q4_K_M",
            &specs,
            RunMode::Gpu,
            crate::fit::InferenceRuntime::LlamaCpp,
            &tuned,
        );
        assert!(
            (tuned_tps - fit_tps).abs() < 1e-9,
            "plan={tuned_tps} fit={fit_tps} under a tuned config"
        );
    }

    /// The public wrapper must keep its default-config behaviour.
    #[test]
    fn test_estimate_model_plan_defaults_match_explicit_default_config() {
        let req = PlanRequest {
            context: 4096,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let specs = test_specs_known_gpu();

        let implicit = estimate_model_plan(&test_model(), &req, &specs).unwrap();
        let explicit =
            estimate_model_plan_with_config(&test_model(), &req, &specs, &CalcConfig::default())
                .unwrap();

        assert_eq!(
            implicit.current.estimated_tps, explicit.current.estimated_tps,
            "estimate_model_plan must equal the _with_config form under defaults"
        );
    }

    /// The CPU-only path always takes the fixed-constant fallback in both modules
    /// (each gates its bandwidth path on `!= CpuOnly`), so the two must agree
    /// there too. The fallback previously applied no run-mode factor at all,
    /// leaving `plan` faster than `fit` by `1 / cpu_only` even at defaults, and
    /// ignoring the tuned value entirely.
    #[test]
    fn test_plan_cpu_only_speed_matches_fit_and_honours_config() {
        let model = test_model();
        let specs = test_specs_known_gpu();

        for cfg_used in [
            crate::fit::CalcConfig::default(),
            crate::fit::CalcConfig {
                run_mode_factors: crate::fit::RunModeFactors {
                    cpu_only: 0.15,
                    ..Default::default()
                },
                ..crate::fit::CalcConfig::default()
            },
        ] {
            let plan_tps = estimate_tps_with_gpu(
                &model,
                "Q4_K_M",
                specs.backend,
                PlanRunPath::CpuOnly,
                specs.total_cpu_cores,
                Some(&specs),
                &cfg_used,
            );
            let fit_tps = crate::fit::estimate_tps(
                &model,
                "Q4_K_M",
                &specs,
                RunMode::CpuOnly,
                crate::fit::InferenceRuntime::LlamaCpp,
                &cfg_used,
            );
            assert!(
                (plan_tps - fit_tps).abs() < 1e-9,
                "cpu_only factor {}: plan={plan_tps} fit={fit_tps}",
                cfg_used.run_mode_factors.cpu_only
            );
        }
    }

    /// Regression test for the duplicate estimator: `plan` must not report a
    /// different speed than `fit` for the same model on the same hardware.
    /// A local reimplementation here previously diverged by ~4x on MoE models
    /// because it divided bandwidth by *total* rather than *active* params.
    #[test]
    fn test_plan_speed_matches_fit_speed() {
        let specs = test_specs_known_gpu();
        let config = crate::fit::CalcConfig::default();

        for model in [test_model(), test_moe_model()] {
            let plan_tps = estimate_tps_with_gpu(
                &model,
                "Q4_K_M",
                GpuBackend::Cuda,
                PlanRunPath::Gpu,
                8,
                Some(&specs),
                &cfg(),
            );
            let fit_tps = crate::fit::estimate_tps(
                &model,
                "Q4_K_M",
                &specs,
                RunMode::Gpu,
                crate::fit::InferenceRuntime::LlamaCpp,
                &config,
            );
            assert!(
                (plan_tps - fit_tps).abs() < 1e-9,
                "{} : plan={plan_tps} fit={fit_tps}",
                model.name
            );
        }
    }

    /// F32 reads twice the bytes of F16 per token, so on both the bandwidth
    /// path and the fixed-constant path it must come out at half F16's speed.
    #[test]
    fn test_plan_f32_runs_at_half_f16_speed() {
        let model = test_model();
        let specs = test_specs_known_gpu();
        for path in [PlanRunPath::Gpu, PlanRunPath::CpuOnly] {
            let tps = |quant| {
                estimate_tps_with_gpu(
                    &model,
                    quant,
                    GpuBackend::Cuda,
                    path,
                    8,
                    Some(&specs),
                    &cfg(),
                )
            };
            let ratio = tps("F32") / tps("F16");
            assert!((ratio - 0.5).abs() < 1e-9, "{path:?}: F32/F16 = {ratio}");
        }
    }

    /// Offloading inactive experts to system RAM can never be faster than keeping
    /// the whole model in VRAM. Estimating the offload path with the dense
    /// `CpuOffload` factor instead of `MoeOffload` used to invert this.
    ///
    /// DDR bandwidth is pinned to the 50 GB/s default: left on auto it is
    /// measured on the host, and a fast unified-memory machine (Apple Silicon)
    /// would no longer model a discrete RTX 4090 box.
    #[test]
    fn test_moe_offload_is_not_faster_than_gpu() {
        let model = test_moe_model();
        let specs = test_specs_known_gpu();
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(50.0),
            ..cfg()
        };
        let gpu = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            Some(&specs),
            &config,
        );
        let offload = estimate_tps_with_gpu(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::CpuOffload,
            8,
            Some(&specs),
            &config,
        );
        assert!(
            offload < gpu,
            "MoE offload {offload} should be slower than full GPU {gpu}"
        );
    }

    #[test]
    fn test_speed_run_mode_maps_moe_offload() {
        assert_eq!(
            speed_run_mode(PlanRunPath::CpuOffload, &test_moe_model()),
            RunMode::MoeOffload
        );
        assert_eq!(
            speed_run_mode(PlanRunPath::CpuOffload, &test_model()),
            RunMode::CpuOffload
        );
        assert_eq!(
            speed_run_mode(PlanRunPath::Gpu, &test_moe_model()),
            RunMode::Gpu
        );
    }

    /// A sparse MoE model reads only its active experts per token, so it must be
    /// estimated well above the dense-equivalent figure that total-param
    /// accounting would produce.
    #[test]
    fn test_moe_gpu_speed_uses_active_params() {
        let specs = test_specs_known_gpu();
        let moe_tps = estimate_tps_with_gpu(
            &test_moe_model(),
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            Some(&specs),
            &cfg(),
        );

        // What the old total-params formula produced: (bw / 30B*bpp) * 0.55.
        let bw = crate::hardware::gpu_memory_bandwidth_gbps("NVIDIA GeForce RTX 4090")
            .expect("RTX 4090 bandwidth is known");
        let dense_equivalent =
            (bw / (30.0 * crate::models::quant_bytes_per_param("Q4_K_M"))) * 0.55;

        assert!(
            moe_tps > dense_equivalent * 2.0,
            "MoE estimate {moe_tps} should far exceed dense-equivalent {dense_equivalent}"
        );
    }

    /// The fixed-constant fallback must preserve the same sparse-MoE parameter
    /// accounting as the known-bandwidth path.
    #[test]
    fn test_moe_fallback_speed_uses_active_params() {
        let moe = test_moe_model();
        let specs = test_specs();

        let plan_tps = estimate_tps_with_gpu(
            &moe,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            8,
            None,
            &cfg(),
        );
        let fit_tps = crate::fit::estimate_tps(
            &moe,
            "Q4_K_M",
            &specs,
            RunMode::Gpu,
            crate::fit::InferenceRuntime::LlamaCpp,
            &cfg(),
        );

        assert!(
            (plan_tps - fit_tps).abs() < 1e-9,
            "fallback MoE estimates diverged: plan={plan_tps} fit={fit_tps}"
        );
    }

    // ── minimum_cores_for_target ─────────────────────────────────────

    #[test]
    fn test_minimum_cores_no_target_returns_default() {
        let model = test_model();
        let cores = minimum_cores_for_target(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            None,
            None,
            &cfg(),
        );
        assert_eq!(cores, Some(4));
    }

    #[test]
    fn test_minimum_cores_with_reachable_target() {
        let model = test_model();
        let cores = minimum_cores_for_target(
            &model,
            "Q4_K_M",
            GpuBackend::Cuda,
            PlanRunPath::Gpu,
            Some(5.0),
            None,
            &cfg(),
        );
        assert!(cores.is_some());
        assert!(cores.unwrap() >= 1);
    }

    /// Issue #1253: the target check must use the same estimate the path
    /// reports. With a known GPU the reported speed comes from its bandwidth;
    /// checking the target against the fixed constants rejected a path whose
    /// own `estimated_tps` was above the target.
    #[test]
    fn test_target_tps_feasibility_matches_reported_speed() {
        let model = test_model();
        let specs = test_specs_known_gpu();
        for path in [PlanRunPath::Gpu, PlanRunPath::CpuOffload] {
            let reported = estimate_tps_with_gpu(
                &model,
                "Q8_0",
                GpuBackend::Cuda,
                path,
                8,
                Some(&specs),
                &cfg(),
            );
            let fallback = estimate_tps(&model, "Q8_0", GpuBackend::Cuda, path, 64, &cfg());
            assert!(
                reported > fallback,
                "fixture must report a bandwidth speed above the constants: reported={reported} fallback={fallback}"
            );

            // A target between the two: out of reach for the constants,
            // reached by the speed the path reports.
            let target = (reported + fallback) / 2.0;
            let estimate = build_path_estimate(
                &model,
                "Q8_0",
                8192,
                KvQuant::default(),
                Some(target),
                path,
                &specs,
                &cfg(),
            );
            assert!(estimate.feasible, "notes: {:?}", estimate.notes);
            let tps = estimate
                .estimated_tps
                .expect("feasible path reports a speed");
            assert!(tps >= target, "tps={tps} target={target}");

            // A target above the reported speed is still refused.
            let too_fast = build_path_estimate(
                &model,
                "Q8_0",
                8192,
                KvQuant::default(),
                Some(reported * 2.0),
                path,
                &specs,
                &cfg(),
            );
            assert!(!too_fast.feasible);
            assert_eq!(too_fast.estimated_tps, None);
        }
    }

    #[test]
    fn test_minimum_cores_unreachable_target_returns_none() {
        let model = test_model();
        let cores = minimum_cores_for_target(
            &model,
            "Q4_K_M",
            GpuBackend::CpuX86,
            PlanRunPath::CpuOnly,
            Some(999999.0),
            None,
            &cfg(),
        );
        assert!(cores.is_none());
    }

    // ── default_gpu_backend ──────────────────────────────────────────

    #[test]
    fn test_default_gpu_backend_uses_system_when_gpu() {
        let specs = test_specs();
        assert_eq!(default_gpu_backend(&specs), GpuBackend::Cuda);
    }

    #[test]
    fn test_default_gpu_backend_falls_back_to_cuda() {
        let mut specs = test_specs();
        specs.has_gpu = false;
        assert_eq!(default_gpu_backend(&specs), GpuBackend::Cuda);
    }

    // ── evaluate_current ─────────────────────────────────────────────

    #[test]
    fn test_evaluate_current_with_gpu() {
        let model = test_model();
        let specs = test_specs();
        let status = evaluate_current(&model, "Q4_K_M", 4096, KvQuant::Fp16, None, &specs, &cfg());
        assert!(status.estimated_tps > 0.0);
        // With 12GB VRAM and 7B model, GPU should be preferred
        assert_eq!(status.run_mode, RunMode::Gpu);
    }

    #[test]
    fn test_evaluate_current_no_gpu_uses_cpu() {
        let model = test_model();
        let mut specs = test_specs();
        specs.has_gpu = false;
        specs.gpu_vram_gb = None;
        specs.total_gpu_vram_gb = None;
        let status = evaluate_current(&model, "Q4_K_M", 4096, KvQuant::Fp16, None, &specs, &cfg());
        assert_eq!(status.run_mode, RunMode::CpuOnly);
        assert!(status.estimated_tps > 0.0);
    }

    #[test]
    fn test_evaluate_current_too_tight_when_no_memory() {
        let model = test_model();
        let mut specs = test_specs();
        specs.has_gpu = false;
        specs.gpu_vram_gb = None;
        specs.total_gpu_vram_gb = None;
        specs.available_ram_gb = 0.5; // too small for the model
        let status = evaluate_current(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            Some(999999.0),
            &specs,
            &cfg(),
        );
        assert_eq!(status.fit_level, FitLevel::TooTight);
    }

    // ── build_path_estimate ──────────────────────────────────────────

    #[test]
    fn test_build_path_estimate_gpu() {
        let model = test_model();
        let specs = test_specs();
        let estimate = build_path_estimate(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::Gpu,
            &specs,
            &cfg(),
        );
        assert!(estimate.feasible);
        let min = estimate.minimum.unwrap();
        assert!(min.vram_gb.unwrap() > 0.0);
        assert!(min.ram_gb > 0.0);
    }

    #[test]
    fn test_build_path_estimate_cpu_offload_on_unified_is_infeasible() {
        let model = test_model();
        let mut specs = test_specs();
        specs.unified_memory = true;
        let estimate = build_path_estimate(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::CpuOffload,
            &specs,
            &cfg(),
        );
        assert!(!estimate.feasible);
        assert!(estimate.notes.iter().any(|n| n.contains("unified-memory")));
    }

    /// A model far larger than the box's VRAM. Before real pools were passed,
    /// `required_gb == available_gb` made this arm unreachable.
    #[test]
    fn test_gpu_fit_level_reaches_too_tight_when_vram_short() {
        let big = LlmModel {
            name: "Huge-70B".to_string(),
            parameter_count: "70B".to_string(),
            parameters_raw: Some(70_000_000_000),
            ..test_model()
        };
        let specs = test_specs(); // 12 GB VRAM
        let estimate = build_path_estimate(
            &big,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::Gpu,
            &specs,
            &cfg(),
        );
        assert_eq!(
            estimate.fit_level,
            Some(FitLevel::TooTight),
            "70B on 12 GB VRAM must grade TooTight, got {:?}",
            estimate.fit_level
        );
    }

    #[test]
    fn test_gpu_fit_level_perfect_with_ample_vram() {
        let mut specs = test_specs();
        specs.gpu_vram_gb = Some(80.0);
        specs.total_gpu_vram_gb = Some(80.0);
        let estimate = build_path_estimate(
            &test_model(),
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::Gpu,
            &specs,
            &cfg(),
        );
        assert_eq!(estimate.fit_level, Some(FitLevel::Perfect));
    }

    /// The GPU arm must be graded on VRAM alone. It previously compared the VRAM
    /// requirement against `recommended_ram_gb`, a system-RAM field, which made
    /// larger models grade *better*.
    #[test]
    fn test_gpu_fit_level_is_independent_of_system_ram() {
        let model = test_model();
        let mut lean_ram = test_specs();
        lean_ram.total_ram_gb = 16.0;
        lean_ram.available_ram_gb = 8.0;
        let mut fat_ram = test_specs();
        fat_ram.total_ram_gb = 512.0;
        fat_ram.available_ram_gb = 480.0;

        let a = build_path_estimate(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::Gpu,
            &lean_ram,
            &cfg(),
        );
        let b = build_path_estimate(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::Gpu,
            &fat_ram,
            &cfg(),
        );
        assert_eq!(
            a.fit_level, b.fit_level,
            "GPU fit must not move with system RAM: {:?} vs {:?}",
            a.fit_level, b.fit_level
        );
    }

    /// The offload path is graded on system RAM too, since that is where the
    /// weights live. `unified_memory` is left false so this exercises the fit
    /// grading rather than the early infeasible return.
    #[test]
    fn test_cpu_offload_fit_level_uses_available_ram() {
        let big = LlmModel {
            name: "Huge-70B".to_string(),
            parameter_count: "70B".to_string(),
            parameters_raw: Some(70_000_000_000),
            ..test_model()
        };
        let specs = test_specs(); // 24 GB available RAM, unified_memory: false
        let estimate = build_path_estimate(
            &big,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::CpuOffload,
            &specs,
            &cfg(),
        );
        assert!(
            estimate.feasible,
            "offload is still a viable path on sufficient hardware"
        );
        assert_eq!(
            estimate.fit_level,
            Some(FitLevel::TooTight),
            "70B needs more than 24 GB of RAM, got {:?}",
            estimate.fit_level
        );
    }

    /// The CPU paths are graded on system RAM, so a model larger than available
    /// RAM must reach `TooTight` rather than the blanket `Marginal`.
    #[test]
    fn test_cpu_only_fit_level_uses_available_ram() {
        let big = LlmModel {
            name: "Huge-70B".to_string(),
            parameter_count: "70B".to_string(),
            parameters_raw: Some(70_000_000_000),
            ..test_model()
        };
        let specs = test_specs(); // 24 GB available RAM
        let estimate = build_path_estimate(
            &big,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::CpuOnly,
            &specs,
            &cfg(),
        );
        assert_eq!(estimate.fit_level, Some(FitLevel::TooTight));
    }

    #[test]
    fn test_build_path_estimate_cpu_only_no_vram() {
        let model = test_model();
        let specs = test_specs();
        let estimate = build_path_estimate(
            &model,
            "Q4_K_M",
            4096,
            KvQuant::Fp16,
            None,
            PlanRunPath::CpuOnly,
            &specs,
            &cfg(),
        );
        assert!(estimate.feasible);
        assert!(estimate.minimum.as_ref().unwrap().vram_gb.is_none());
    }

    // ── resolve_model_selector ───────────────────────────────────────

    #[test]
    fn test_resolve_model_selector() {
        let models = vec![test_model()];
        let found = resolve_model_selector(&models, "qwen-test-7b").expect("exact match");
        assert_eq!(found.name, "Qwen-Test-7B");
    }

    #[test]
    fn test_resolve_model_selector_empty_errors() {
        let models = vec![test_model()];
        let result = resolve_model_selector(&models, "");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("cannot be empty"));
    }

    #[test]
    fn test_resolve_model_selector_not_found() {
        let models = vec![test_model()];
        let result = resolve_model_selector(&models, "nonexistent-model");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No model found"));
    }

    #[test]
    fn test_resolve_model_selector_ambiguous() {
        let mut m1 = test_model();
        m1.name = "Qwen-Test-7B".to_string();
        let mut m2 = test_model();
        m2.name = "Qwen-Test-14B".to_string();
        let models = vec![m1, m2];
        let result = resolve_model_selector(&models, "qwen-test");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("ambiguous"));
    }

    #[test]
    fn test_resolve_model_selector_partial_match() {
        let models = vec![test_model()];
        let found = resolve_model_selector(&models, "test-7b").expect("partial match");
        assert_eq!(found.name, "Qwen-Test-7B");
    }

    // ── upgrade_deltas ───────────────────────────────────────────────

    #[test]
    fn test_plan_has_upgrade_deltas() {
        let model = test_model();
        let mut specs = test_specs();
        specs.gpu_vram_gb = Some(4.0); // small VRAM triggers upgrade suggestion
        specs.total_gpu_vram_gb = Some(4.0);
        let req = PlanRequest {
            context: 4096,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&model, &req, &specs).unwrap();
        assert!(!plan.upgrade_deltas.is_empty());
    }

    #[test]
    fn test_upgrade_deltas_reach_the_fit_they_name() {
        let model = test_model();
        let mut specs = test_specs();
        specs.gpu_vram_gb = Some(4.0);
        specs.total_gpu_vram_gb = Some(4.0);
        let plan = estimate_model_plan(&model, &plan_request(), &specs).unwrap();

        for delta in plan
            .upgrade_deltas
            .iter()
            .filter(|d| d.resource == "vram_gb")
        {
            let vram = 4.0 + delta.add_gb.unwrap() + 0.01;
            let mut upgraded = specs.clone();
            upgraded.gpu_vram_gb = Some(vram);
            upgraded.total_gpu_vram_gb = Some(vram);
            let after = estimate_model_plan(&model, &plan_request(), &upgraded).unwrap();
            assert_eq!(
                Some(gpu_path_fit(&after)),
                delta.target_fit,
                "{}",
                delta.description
            );
        }
    }

    // `current` and the GPU path grade with fit's thresholds, so a model that
    // fills 96% of the card is Marginal even when recommended_ram_gb fits.
    #[test]
    fn test_plan_grades_near_full_vram_like_fit() {
        let mut model = test_model();
        let mut specs = test_specs();
        let need = model.estimate_memory_gb_with_kv("Q4_K_M", 4096, KvQuant::Fp16);
        let vram = need / 0.96;
        model.recommended_ram_gb = vram - 1.0;
        specs.gpu_vram_gb = Some(vram);
        specs.total_gpu_vram_gb = Some(vram);
        specs.available_ram_gb = need;

        let plan = estimate_model_plan(&model, &plan_request(), &specs).unwrap();
        assert_eq!(gpu_path_fit(&plan), FitLevel::Marginal);
        assert_eq!(plan.current.run_mode, RunMode::Gpu);
        assert_eq!(plan.current.fit_level, FitLevel::Marginal);
    }

    // ── Native MXFP4 (#973) ──────────────────────────────────────────

    fn gpt_oss_120b() -> LlmModel {
        crate::models::ModelDatabase::embedded()
            .get_all_models()
            .iter()
            .find(|m| m.name == "openai/gpt-oss-120b")
            .expect("catalog is missing openai/gpt-oss-120b")
            .clone()
    }

    #[test]
    fn test_plan_defaults_mxfp4_native_models_to_mxfp4() {
        let req = PlanRequest {
            context: 8192,
            quant: None,
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&gpt_oss_120b(), &req, &test_specs()).unwrap();
        assert_eq!(plan.quantization, "MXFP4");
        assert!(
            plan.run_paths
                .iter()
                .all(|p| !p.notes.iter().any(|n| n.contains("pessimistic"))),
            "the native quant needs no warning"
        );
        assert_eq!(normalize_quant("mxfp4"), Some("MXFP4".to_string()));
    }

    #[test]
    fn test_plan_flags_a_non_native_quant_on_an_mxfp4_model() {
        let req = |quant: &str| PlanRequest {
            context: 8192,
            quant: Some(quant.to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let q8 = estimate_model_plan(&gpt_oss_120b(), &req("Q8_0"), &test_specs()).unwrap();
        assert_eq!(q8.quantization, "Q8_0", "an explicit request is honoured");
        assert!(q8.run_paths.iter().all(|p| {
            p.notes
                .iter()
                .any(|n| n.contains("MXFP4-native") && n.contains("--quant MXFP4"))
        }));

        // Any other model asking for Q8_0 gets no such note.
        let other = estimate_model_plan(&test_model(), &req("Q8_0"), &test_specs()).unwrap();
        assert!(
            other
                .run_paths
                .iter()
                .all(|p| !p.notes.iter().any(|n| n.contains("MXFP4")))
        );
    }

    // ── Available VRAM (#835) ────────────────────────────────────────

    fn gpu_path_fit(plan: &PlanEstimate) -> FitLevel {
        plan.run_paths
            .iter()
            .find(|p| p.path == PlanRunPath::Gpu)
            .expect("gpu path")
            .fit_level
            .expect("gpu path fit level")
    }

    fn plan_request() -> PlanRequest {
        PlanRequest {
            context: 4096,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        }
    }

    // A 24 GB card with ~1 GB free (a resident vLLM engine) must not grade
    // the GPU path as a fit, nor pick it as the current run mode.
    #[test]
    fn test_plan_grades_gpu_path_against_free_vram() {
        let model = test_model();
        let mut idle = test_specs_known_gpu();
        idle.gpu_available_gb = Some(23.5);
        let mut occupied = test_specs_known_gpu();
        occupied.gpu_available_gb = Some(1.09);

        let idle_plan = estimate_model_plan(&model, &plan_request(), &idle).unwrap();
        let occupied_plan = estimate_model_plan(&model, &plan_request(), &occupied).unwrap();

        assert_ne!(gpu_path_fit(&idle_plan), FitLevel::TooTight);
        assert_eq!(gpu_path_fit(&occupied_plan), FitLevel::TooTight);
        assert_ne!(occupied_plan.current.run_mode, RunMode::Gpu);
        let gpu = occupied_plan
            .run_paths
            .iter()
            .find(|p| p.path == PlanRunPath::Gpu)
            .unwrap();
        assert!(
            gpu.notes.iter().any(|n| n.contains("currently free")),
            "{:?}",
            gpu.notes
        );
    }

    // No free-VRAM reading (older driver, Intel, Windows, or a --gpu-vram
    // override) grades against total capacity exactly as before.
    #[test]
    fn test_plan_falls_back_to_total_vram_without_a_free_reading() {
        let model = test_model();
        let unknown = test_specs_known_gpu();
        assert_eq!(unknown.gpu_available_gb, None);
        let mut idle = test_specs_known_gpu();
        idle.gpu_available_gb = Some(24.0);

        let a = estimate_model_plan(&model, &plan_request(), &unknown).unwrap();
        let b = estimate_model_plan(&model, &plan_request(), &idle).unwrap();
        assert_eq!(gpu_path_fit(&a), gpu_path_fit(&b));
        assert_eq!(a.current.fit_level, b.current.fit_level);
        assert_eq!(a.current.run_mode, b.current.run_mode);
    }

    // On unified memory gpu_available_gb is Metal's wiring cap, not a
    // free-memory reading, so it must not change the pool; and a reading
    // above capacity is clamped to it.
    #[test]
    fn test_gpu_fit_pool_ignores_metal_cap_and_clamps_to_total() {
        let mut unified = test_specs_known_gpu();
        unified.unified_memory = true;
        unified.gpu_available_gb = Some(10.0);
        assert_eq!(unified.gpu_fit_pool_gb(), 24.0);

        let mut bogus = test_specs_known_gpu();
        bogus.gpu_available_gb = Some(99.0);
        assert_eq!(bogus.gpu_fit_pool_gb(), 24.0);
    }

    // What to buy is a capacity question: a busy card must not inflate it.
    #[test]
    fn test_upgrade_deltas_ignore_transient_vram_use() {
        let model = test_model();
        let mut idle = test_specs();
        idle.gpu_vram_gb = Some(4.0);
        idle.total_gpu_vram_gb = Some(4.0);
        let mut occupied = idle.clone();
        occupied.gpu_available_gb = Some(0.5);

        let a = estimate_model_plan(&model, &plan_request(), &idle).unwrap();
        let b = estimate_model_plan(&model, &plan_request(), &occupied).unwrap();
        let vram = |p: &PlanEstimate| -> Vec<Option<f64>> {
            p.upgrade_deltas.iter().map(|d| d.add_gb).collect()
        };
        assert_eq!(vram(&a), vram(&b));
    }

    // ── Input embedding stays on the CPU (#1339) ─────────────────────

    // Qwen3.8-27B at Q5_K_M and 8,192 tokens runs fully on the card in #1339,
    // which llmfit reads as 19.98 GB, but was graded TooTight. The model is
    // untied, so llama.cpp leaves its vocab x hidden input table in RAM. A
    // tied table is also the output layer, which goes to the GPU, so a tied or
    // unknown model keeps it. With the weights in GiB all three grade Marginal
    // on that card; 18.5 GB keeps the table's effect visible.
    #[test]
    fn test_plan_gpu_path_leaves_untied_input_embedding_on_cpu() {
        let catalog = crate::models::ModelDatabase::embedded()
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3.8-27B")
            .expect("catalog is missing Qwen/Qwen3.8-27B")
            .clone();
        let mut specs = test_specs();
        specs.gpu_vram_gb = Some(19.98);
        specs.total_gpu_vram_gb = Some(19.98);
        // Too little RAM for the offload path, so `current` reflects the GPU grade.
        specs.available_ram_gb = 16.0;
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q5_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        for tie in [Some(false), Some(true), None] {
            let model = LlmModel {
                tie_word_embeddings: tie,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                ngram_table_params: None,
                ..catalog.clone()
            };
            let plan = estimate_model_plan(&model, &req, &specs).unwrap();
            assert_eq!(gpu_path_fit(&plan), FitLevel::Marginal, "{tie:?}");
        }
        specs.gpu_vram_gb = Some(18.5);
        specs.total_gpu_vram_gb = Some(18.5);
        let plan_for = |tie_word_embeddings| {
            let model = LlmModel {
                tie_word_embeddings,
                ..catalog.clone()
            };
            estimate_model_plan(&model, &req, &specs).unwrap()
        };

        let untied = plan_for(Some(false));
        assert_eq!(gpu_path_fit(&untied), FitLevel::Marginal);
        assert_eq!(untied.current.fit_level, FitLevel::Marginal);
        for tie in [Some(true), None] {
            let plan = plan_for(tie);
            assert_eq!(gpu_path_fit(&plan), FitLevel::TooTight, "{tie:?}");
            assert_eq!(plan.current.fit_level, FitLevel::TooTight, "{tie:?}");
        }

        // `fit` sizes its llama.cpp GPU path the same way, so it recommends
        // the Q5_K_M that `plan` grades Marginal, and its usable context
        // leaves the table out too.
        let fit_for = |tie_word_embeddings| {
            let model = LlmModel {
                tie_word_embeddings,
                ..catalog.clone()
            };
            let fit = crate::fit::ModelFit::analyze_with_context_limit(&model, &specs, Some(8192));
            let gpu_gb = gpu_path_memory_gb(
                &model,
                &fit.best_quant,
                model.estimate_memory_gb(&fit.best_quant, 8192),
                &specs,
            );
            (fit, gpu_gb)
        };
        let (fit, gpu_gb) = fit_for(Some(false));
        assert_eq!(fit.best_quant, "Q5_K_M");
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.fit_level, FitLevel::Marginal);
        assert_eq!(fit.memory_required_gb, gpu_gb);
        assert!(fit.usable_context >= 8192, "{}", fit.usable_context);
        // `--concurrency` charges the weights the same way, so that Q5_K_M
        // has room for 1 session at 8,192 tokens (0 at the full size).
        let sessions = crate::concurrency::estimate_fit_concurrency(
            &fit,
            &specs,
            &fit.best_quant,
            KvQuant::Fp16,
            &[8192],
            None,
        );
        assert_eq!(sessions.ladder[0].max_sessions, 1, "{sessions:?}");
        for tie in [Some(true), None] {
            let (fit, gpu_gb) = fit_for(tie);
            assert_eq!(fit.best_quant, "Q4_K_M", "{tie:?}");
            assert_eq!(fit.memory_required_gb, gpu_gb, "{tie:?}");
        }

        // Only llama.cpp's GPU path leaves the table out. vLLM keeps it in
        // VRAM, and the offload and CPU-only paths hold it in RAM, so the
        // fit, its usable context and the session ladder all charge the full
        // size there.
        let mut cpu_only = specs.clone();
        cpu_only.has_gpu = false;
        cpu_only.gpu_vram_gb = None;
        cpu_only.total_gpu_vram_gb = None;
        cpu_only.gpu_count = 0;
        cpu_only.available_ram_gb = 18.5;
        let mut offload = specs.clone();
        offload.gpu_vram_gb = Some(8.0);
        offload.total_gpu_vram_gb = Some(8.0);
        offload.available_ram_gb = 18.5;
        let mut contexts = Vec::new();
        for tie in [Some(false), None] {
            let model = LlmModel {
                tie_word_embeddings: tie,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                ngram_table_params: None,
                ..catalog.clone()
            };
            let vllm = crate::fit::ModelFit::analyze_with_forced_runtime(
                &model,
                &specs,
                Some(8192),
                Some(crate::fit::InferenceRuntime::Vllm),
            );
            assert_eq!(vllm.run_mode, RunMode::Gpu, "{tie:?}");
            assert_eq!(vllm.best_quant, "Q4_K_M", "{tie:?}");
            let full_gb = model.estimate_memory_gb("Q4_K_M", 8192);
            assert_eq!(vllm.memory_required_gb, full_gb, "{tie:?}");
            let cpu =
                crate::fit::ModelFit::analyze_with_context_limit(&model, &cpu_only, Some(8192));
            assert_eq!(cpu.run_mode, RunMode::CpuOnly, "{tie:?}");
            assert_eq!(cpu.best_quant, "Q4_K_M", "{tie:?}");
            assert_eq!(cpu.memory_required_gb, full_gb, "{tie:?}");
            let spill =
                crate::fit::ModelFit::analyze_with_context_limit(&model, &offload, Some(8192));
            assert_eq!(spill.run_mode, RunMode::CpuOffload, "{tie:?}");
            assert_eq!(spill.best_quant, "Q4_K_M", "{tie:?}");
            assert_eq!(spill.memory_required_gb, full_gb, "{tie:?}");
            let weights_gb = model.estimate_memory_gb("Q4_K_M", 0);
            for (fit, system) in [(&vllm, &specs), (&cpu, &cpu_only), (&spill, &offload)] {
                let ladder = crate::concurrency::estimate_fit_concurrency(
                    fit,
                    system,
                    &fit.best_quant,
                    KvQuant::Fp16,
                    &[8192],
                    None,
                );
                assert_eq!(ladder.weights_resident_gb, weights_gb, "{tie:?}");
            }
            contexts.push([
                vllm.usable_context,
                cpu.usable_context,
                spill.usable_context,
            ]);
        }
        assert_eq!(contexts[0], contexts[1]);

        // Unified memory is one pool, and F16 is not read as a llama.cpp
        // label, so neither leaves the table out.
        let untied = LlmModel {
            tie_word_embeddings: Some(false),
            kv_lora_rank: None,
            qk_rope_head_dim: None,
            weight_dtypes: None,
            ngram_table_params: None,
            ..catalog.clone()
        };
        let mut unified = specs.clone();
        unified.unified_memory = true;
        assert_eq!(gpu_path_memory_gb(&untied, "Q5_K_M", 20.0, &unified), 20.0);
        assert_eq!(gpu_path_memory_gb(&untied, "F16", 60.0, &specs), 60.0);
        // The table is vocab x hidden at the quant's bytes per weight, in GiB.
        let table_gb = weights_gib(248_320.0 * 5_120.0 / 1e9, quant_bpp("Q5_K_M"));
        let gpu_gb = gpu_path_memory_gb(&untied, "Q5_K_M", 20.0, &specs);
        assert!((gpu_gb - (20.0 - table_gb)).abs() < 1e-9, "{gpu_gb}");
        // Without a vocab size there is no table to size.
        let no_vocab = LlmModel {
            vocab_size: None,
            ..untied.clone()
        };
        assert_eq!(gpu_path_memory_gb(&no_vocab, "Q5_K_M", 20.0, &specs), 20.0);
        // A table larger than half the weights is capped there, as in `fit.rs`.
        let wide = LlmModel {
            vocab_size: Some(10_000_000),
            ..untied
        };
        let half_weights = weights_gib(wide.params_b(), quant_bpp("Q5_K_M")) / 2.0;
        assert_eq!(
            gpu_path_memory_gb(&wide, "Q5_K_M", 20.0, &specs),
            20.0 - half_weights
        );
    }

    // Unsloth's `UD-Q*` labels and ggml's ternary `TQ*_0` types are GGUF
    // labels too, so they leave the untied input embedding on the CPU like
    // `Q4_K_M` does. `UD-Q4_K_M` and `Q4_K_M` are both 0.58 bytes/param, so
    // they must agree on the GPU-path VRAM.
    #[test]
    fn test_plan_gpu_path_treats_all_gguf_quant_labels_alike() {
        let catalog = crate::models::ModelDatabase::embedded()
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3.8-27B")
            .expect("catalog is missing Qwen/Qwen3.8-27B")
            .clone();
        let specs = test_specs();
        let untied = LlmModel {
            tie_word_embeddings: Some(false),
            kv_lora_rank: None,
            qk_rope_head_dim: None,
            weight_dtypes: None,
            ngram_table_params: None,
            ..catalog
        };
        let q4 = gpu_path_memory_gb(&untied, "Q4_K_M", 20.0, &specs);
        let ud_q4 = gpu_path_memory_gb(&untied, "UD-Q4_K_M", 20.0, &specs);
        assert_eq!(ud_q4, q4);
        assert!(q4 < 20.0, "the input embedding should leave VRAM: {q4}");
        for label in ["IQ4_XS", "IQ3_M", "TQ1_0", "TQ2_0"] {
            let gb = gpu_path_memory_gb(&untied, label, 20.0, &specs);
            assert!(
                gb < 20.0,
                "{label} should leave the input embedding off VRAM: {gb}"
            );
        }
    }

    #[test]
    fn test_plan_cpu_only_iquant_speed_matches_fit_and_is_slower() {
        let model = test_model();
        let mut specs = test_specs();
        specs.has_gpu = false;
        specs.gpu_name = None;
        specs.gpu_vram_gb = None;
        specs.total_gpu_vram_gb = None;
        specs.backend = GpuBackend::CpuX86;
        let config = CalcConfig::default();

        let plan_tps = |q: &str| {
            estimate_tps(
                &model,
                q,
                specs.backend,
                PlanRunPath::CpuOnly,
                specs.total_cpu_cores,
                &config,
            )
        };
        assert!(plan_tps("IQ4_XS") < plan_tps("Q4_K_M"));
        assert!(plan_tps("IQ3_M") < plan_tps("Q3_K_M"));
        assert!(plan_tps("IQ3_M") < plan_tps("Q2_K"));

        for q in ["Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_M", "Q2_K"] {
            let fit_tps = crate::fit::estimate_tps(
                &model,
                q,
                &specs,
                RunMode::CpuOnly,
                crate::fit::InferenceRuntime::LlamaCpp,
                &config,
            );
            assert!(
                (plan_tps(q) - fit_tps).abs() < 1e-9,
                "{q}: plan={:.4} vs fit={fit_tps:.4}",
                plan_tps(q)
            );
        }
    }

    #[test]
    fn test_normalize_awq_gptq_quants() {
        assert_eq!(normalize_quant("awq-4bit"), Some("AWQ-4bit".to_string()));
        assert_eq!(normalize_quant("AWQ-4BIT"), Some("AWQ-4bit".to_string()));
        assert_eq!(normalize_quant("awq-8bit"), Some("AWQ-8bit".to_string()));
        assert_eq!(normalize_quant("gptq-int4"), Some("GPTQ-Int4".to_string()));
        assert_eq!(normalize_quant("GPTQ-INT8"), Some("GPTQ-Int8".to_string()));
    }

    // ── KV quant flag ────────────────────────────────────────────────

    #[test]
    fn test_plan_includes_kv_alternatives_for_all_options() {
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let plan = estimate_model_plan(&test_model(), &req, &test_specs()).unwrap();
        // One row per KvQuant variant
        assert_eq!(plan.kv_alternatives.len(), KvQuant::all().len());
        // Default kv_quant resolves to fp16
        assert_eq!(plan.kv_quant, KvQuant::Fp16);
    }

    #[test]
    fn test_plan_with_q4_kv_reduces_total_memory() {
        let base = PlanRequest {
            context: 32_768,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None,
        };
        let mut q4 = base.clone();
        q4.kv_quant = Some(KvQuant::Q4_0);
        let plan_fp16 = estimate_model_plan(&test_model(), &base, &test_specs()).unwrap();
        let plan_q4 = estimate_model_plan(&test_model(), &q4, &test_specs()).unwrap();
        assert!(plan_q4.minimum.ram_gb <= plan_fp16.minimum.ram_gb);
    }

    #[test]
    fn test_plan_with_turboquant_on_non_cuda_errors() {
        let mut specs = test_specs();
        specs.backend = GpuBackend::Metal;
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: Some(KvQuant::TurboQuant),
        };
        let result = estimate_model_plan(&test_model(), &req, &specs);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("TurboQuant"), "got: {}", err);
        assert!(err.contains("vLLM"), "got: {}", err);
    }

    #[test]
    fn test_plan_with_turboquant_on_cuda_succeeds() {
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: Some(KvQuant::TurboQuant),
        };
        let plan = estimate_model_plan(&test_model(), &req, &test_specs())
            .expect("CUDA backend should allow TQ");
        assert_eq!(plan.kv_quant, KvQuant::TurboQuant);
    }

    #[test]
    fn test_kv_alternatives_mark_turboquant_unsupported_off_cuda() {
        let mut specs = test_specs();
        specs.backend = GpuBackend::Metal;
        let req = PlanRequest {
            context: 8192,
            quant: Some("Q4_K_M".to_string()),
            target_tps: None,
            kv_quant: None, // fp16 default, not TQ — so the request itself is fine
        };
        let plan = estimate_model_plan(&test_model(), &req, &specs).unwrap();
        let tq = plan
            .kv_alternatives
            .iter()
            .find(|a| a.kv_quant == KvQuant::TurboQuant)
            .expect("TQ row must exist");
        assert!(!tq.supported);
        assert!(
            tq.note.as_deref().unwrap_or("").contains("vLLM"),
            "expected vLLM hint in note"
        );
    }
}
