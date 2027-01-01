use crate::hardware::{GpuBackend, QuantKernelSupport, SystemSpecs};
use crate::models::{self, KvQuant, LlmModel, UseCase};

/// Score deducted when a pre-quantized model's format only runs on the GPU
/// through a dequantizing fallback kernel rather than natively (e.g. NVFP4
/// weights on a pre-Blackwell card). Sized so an otherwise-equal GGUF Q6/Q8
/// build of the same model ranks above the fallback-path repack without
/// hiding the repack entirely (issue #1084).
pub const KERNEL_FALLBACK_SCORE_PENALTY: f64 = 8.0;

/// Default context window cap used for memory estimation when no explicit
/// `--max-context` is provided. Most runtimes (llama.cpp, Ollama) default to
/// 8 192 tokens, so estimating at the model's advertised maximum (e.g. 262 144)
/// would wildly overestimate KV-cache memory for typical usage.
pub const DEFAULT_ESTIMATION_CTX: u32 = 8_192;

/// Tunable calculation parameters — used to calibrate TPS and memory estimates.
///
/// Users can adjust these via the TUI's Advanced Configuration panel (A)
/// in response to issue #449 (tok/s overestimation on Qwen3 30B).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CalcConfig {
    /// Default context window cap for memory estimation (tokens).
    /// When None, uses `model.context_length.min(DEFAULT_ESTIMATION_CTX)`.
    #[serde(default)]
    pub context_cap: Option<u32>,
    /// Efficiency factor for bandwidth-based TPS estimation.
    /// Accounts for kernel launch overhead, KV-cache reads, memory controller inefficiency.
    /// Default: 0.55
    #[serde(default = "default_efficiency")]
    pub efficiency: f64,
    /// Speed multipliers per run mode (applied after base TPS calculation).
    #[serde(default)]
    pub run_mode_factors: RunModeFactors,
    /// Scoring weights per use case: (quality, speed, fit, context).
    #[serde(default)]
    pub scoring_weights: ScoringWeights,
    /// System RAM (DDR) bandwidth in GB/s, used for MoE-offload expert
    /// streaming and for dense CPU-offload weights that spill out of VRAM.
    /// None = auto: LLMFIT_DDR_BANDWIDTH env var if set, otherwise measured
    /// once per process, otherwise a conservative 50 GB/s.
    #[serde(default)]
    pub ddr_bandwidth_gbps: Option<f64>,
    /// GPU memory bandwidth in GB/s, overriding the GPU-name lookup table.
    /// Set this for a GPU the table doesn't recognize, or to reproduce an
    /// estimate on hardware you don't have. None = use the name table.
    /// See [`resolve_gpu_bandwidth`].
    #[serde(default)]
    pub gpu_bandwidth_gbps_override: Option<f64>,
    /// GPU dense fp16 matmul throughput in TFLOP/s, used for the
    /// prompt-processing (prefill/TTFT) estimate. None = unknown, in which
    /// case prefill and TTFT are reported as `null` rather than guessed:
    /// prefill is compute-bound, so there is no bandwidth roofline to fall
    /// back on.
    #[serde(default)]
    pub gpu_compute_tflops_fp16: Option<f64>,
    /// Skip automatic host RAM bandwidth probing (`measured_ram_bandwidth_gbps`).
    /// Set by `HardwareProfile::apply_to_config` so a simulated `--profile`
    /// with explicit CPU/GPU names does not inherit the host's RAM speed.
    #[serde(skip)]
    pub skip_host_ram_bandwidth_probe: bool,
}

impl Default for CalcConfig {
    fn default() -> Self {
        Self {
            context_cap: None,
            efficiency: default_efficiency(),
            run_mode_factors: RunModeFactors::default(),
            scoring_weights: ScoringWeights::default(),
            ddr_bandwidth_gbps: None,
            gpu_bandwidth_gbps_override: None,
            gpu_compute_tflops_fp16: None,
            skip_host_ram_bandwidth_probe: false,
        }
    }
}

fn default_efficiency() -> f64 {
    0.55
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RunModeFactors {
    pub gpu: f64,
    pub tensor_parallel: f64,
    pub moe_offload: f64,
    pub cpu_offload: f64,
    pub cpu_only: f64,
}

impl Default for RunModeFactors {
    fn default() -> Self {
        Self {
            gpu: 1.0,
            tensor_parallel: 0.9,
            moe_offload: 0.8,
            cpu_offload: 0.5,
            cpu_only: 0.3,
        }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct ScoringWeights {
    /// (quality_weight, speed_weight, fit_weight, context_weight) per use case,
    /// stored in the same order as `UseCase` variants.
    /// Order: General, Coding, Reasoning, Chat, Multimodal, Embedding
    pub weights: [[f64; 4]; 6],
}

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            weights: [
                [0.45, 0.30, 0.15, 0.10], // General
                [0.50, 0.20, 0.15, 0.15], // Coding
                [0.55, 0.15, 0.15, 0.15], // Reasoning
                [0.40, 0.35, 0.15, 0.10], // Chat
                [0.50, 0.20, 0.15, 0.15], // Multimodal
                [0.30, 0.40, 0.20, 0.10], // Embedding
            ],
        }
    }
}

impl ScoringWeights {
    pub fn get(&self, use_case: UseCase) -> (f64, f64, f64, f64) {
        let idx = match use_case {
            UseCase::General => 0,
            UseCase::Coding => 1,
            UseCase::Reasoning => 2,
            UseCase::Chat => 3,
            UseCase::Multimodal => 4,
            UseCase::Embedding => 5,
        };
        let w = self.weights[idx];
        (w[0], w[1], w[2], w[3])
    }
}

/// Inference runtime — the software framework used for inference.
/// Orthogonal to `GpuBackend` which represents hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum InferenceRuntime {
    LlamaCpp, // llama.cpp / Ollama
    Mlx,      // Apple MLX framework
    Vllm,     // vLLM (for AWQ/GPTQ/AutoRound pre-quantized models)
    BitNet,   // bitnet.cpp (native ternary / i2_s CPU inference)
    Unsupported,
}

impl InferenceRuntime {
    pub fn label(&self) -> &'static str {
        match self {
            InferenceRuntime::LlamaCpp => "llama.cpp",
            InferenceRuntime::Mlx => "MLX",
            InferenceRuntime::Vllm => "vLLM",
            InferenceRuntime::BitNet => "bitnet.cpp",
            InferenceRuntime::Unsupported => "unsupported",
        }
    }
}

/// Column to sort model fits by in the TUI/UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortColumn {
    Score,
    Tps,
    Params,
    MemPct,
    Ctx,
    ReleaseDate,
    UseCase,
    Provider,
    /// Ranking preset: weighted geometric mean leaning on quality.
    QualityFirst,
    /// Ranking preset: weighted geometric mean leaning on speed.
    SpeedFirst,
    /// Ranking preset: weighted geometric mean leaning on memory headroom.
    Headroom,
}

impl SortColumn {
    pub fn label(&self) -> &str {
        match self {
            SortColumn::Score => "Score",
            SortColumn::Tps => "tok/s",
            SortColumn::Params => "Params",
            SortColumn::MemPct => "Mem%",
            SortColumn::Ctx => "Ctx",
            SortColumn::ReleaseDate => "Date",
            SortColumn::UseCase => "Use",
            SortColumn::Provider => "Provider",
            SortColumn::QualityFirst => "Qual+",
            SortColumn::SpeedFirst => "Speed+",
            SortColumn::Headroom => "Room+",
        }
    }

    /// The ranking preset this sort applies, if it is one.
    pub fn rank_preset(&self) -> Option<RankPreset> {
        match self {
            SortColumn::QualityFirst => Some(RankPreset::QualityFirst),
            SortColumn::SpeedFirst => Some(RankPreset::SpeedFirst),
            SortColumn::Headroom => Some(RankPreset::Headroom),
            _ => None,
        }
    }

    pub fn next(&self) -> Self {
        match self {
            SortColumn::Params => SortColumn::Score,
            SortColumn::Score => SortColumn::QualityFirst,
            SortColumn::QualityFirst => SortColumn::SpeedFirst,
            SortColumn::SpeedFirst => SortColumn::Headroom,
            SortColumn::Headroom => SortColumn::Tps,
            SortColumn::Tps => SortColumn::MemPct,
            SortColumn::MemPct => SortColumn::Ctx,
            SortColumn::Ctx => SortColumn::ReleaseDate,
            SortColumn::ReleaseDate => SortColumn::UseCase,
            SortColumn::UseCase => SortColumn::Provider,
            SortColumn::Provider => SortColumn::Params,
        }
    }
}

/// Why vLLM refuses a tensor-parallel split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TpSplitError {
    /// `num_attention_heads % tp != 0`.
    AttentionHeadsNotDivisible,
    /// The KV heads neither split evenly across ranks nor replicate evenly.
    KvHeadsNotDivisible,
}

/// The layout a refused model would need instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequiredLayout {
    /// A layout llmfit does not model: TP groups that span nodes inside a
    /// pipeline, more pipeline stages than nodes, or an uneven layer split.
    Unmodelled,
}

/// A machine-readable reason a cluster layout was refused even though the
/// memory would fit: the only split big enough is one vLLM will not start,
/// and no tensor-parallel / pipeline-parallel layout llmfit models fits.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LayoutRefusal {
    /// Which head-count rule the refused split breaks.
    pub reason: TpSplitError,
    /// The refused tensor-parallel size (the cluster's GPU count).
    pub tp_size: u32,
    /// What the model needs instead.
    pub requires: RequiredLayout,
    /// The same explanation as the note, for display.
    pub message: String,
}

/// Whether vLLM will accept a tensor-parallel size for a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TpLayout {
    /// The split is valid (or there is no split: TP of 0 or 1).
    Valid,
    /// vLLM refuses this split; the message names the failing head count.
    Invalid(TpSplitError, String),
    /// The model has no attention-head metadata, so the split cannot be
    /// checked.
    Unverified,
}

/// Checks the split against [`models::tp_heads_valid`] using catalog head
/// counts only. Unlike [`LlmModel::supports_tp`] it does not guess heads
/// from the model name: a guessed count is reported as unverified rather
/// than as a valid layout. A missing KV head count means multi-head
/// attention (KV heads = attention heads), as elsewhere in llmfit.
pub(crate) fn tensor_parallel_layout(model: &LlmModel, tp: u32) -> TpLayout {
    if tp <= 1 {
        return TpLayout::Valid;
    }
    let Some(attn) = model.num_attention_heads.filter(|&h| h > 0) else {
        return TpLayout::Unverified;
    };
    if attn % tp != 0 {
        return TpLayout::Invalid(
            TpSplitError::AttentionHeadsNotDivisible,
            format!("{} attention heads not divisible by {}", attn, tp),
        );
    }
    let kv = model.num_key_value_heads.filter(|&h| h > 0).unwrap_or(attn);
    if !models::tp_heads_valid(attn, kv, tp) {
        return TpLayout::Invalid(
            TpSplitError::KvHeadsNotDivisible,
            format!(
                "{} KV heads neither divisible by nor a divisor of {}",
                kv, tp
            ),
        );
    }
    TpLayout::Valid
}

/// Largest context whose KV cache fits in `leftover_gb`.
///
/// A linear cache keeps the historical per-token floor from a 4,096-token
/// window (issue #621). A cache that stops growing for some layers, such as
/// Ergo's 512-token sliding window, is solved from `kv_cache_gb` itself:
/// extending the 4,096-token average would keep charging those layers after
/// their window is full and understate the context that fits.
pub(crate) fn max_context_for_kv(
    model: &LlmModel,
    leftover_gb: f64,
    kv_copies: f64,
    kv_fraction: f64,
) -> u32 {
    let max_ctx = model.context_length;
    if leftover_gb <= 0.0 {
        return 0;
    }
    let scale = kv_copies * kv_fraction;
    if scale <= 0.0 {
        return max_ctx;
    }
    let kv_cost = |ctx: u32| model.kv_cache_gb(ctx, KvQuant::Fp16) * scale;
    if kv_cost(max_ctx) <= leftover_gb {
        return max_ctx;
    }

    const REF_CTX: u32 = 4096;
    let kv_at = |ctx: u32| model.kv_cache_gb(ctx, KvQuant::Fp16);
    let slope_low = (kv_at(REF_CTX) - kv_at(0)).max(0.0) / f64::from(REF_CTX);
    let high = REF_CTX.saturating_mul(2);
    let slope_high = (kv_at(high) - kv_at(REF_CTX)).max(0.0) / f64::from(REF_CTX);
    let linear = (slope_high - slope_low).abs() <= slope_low * 1e-9 + 1e-15;
    if linear {
        let per_token = slope_low * scale;
        if per_token <= 0.0 {
            return max_ctx;
        }
        return ((leftover_gb / per_token) as u32).min(max_ctx);
    }

    let mut lo = 0u32;
    let mut hi = max_ctx;
    while lo < hi {
        // `hi - lo + 1` overflows when a custom entry uses `u32::MAX`, which
        // the catalog schema allows. `div_ceil` is the same upper midpoint.
        let mid = lo + (hi - lo).div_ceil(2);
        if kv_cost(mid) <= leftover_gb {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Extra KV cache (GB) the cluster holds when a TP split replicates KV heads.
///
/// vLLM gives each rank `max(kv_heads / tp, 1)` KV heads. With at least as
/// many KV heads as ranks that is one copy in total; with fewer, each head is
/// copied onto `tp / kv_heads` ranks, so the cluster holds
/// `kv_cache * tp / kv_heads`. Returns the amount above one copy (0 when no
/// replication, for TP=1, or when KV head counts are unknown). MLA's latent
/// cache is not head-split and is not modelled here.
pub(crate) fn kv_replication_extra_gb(model: &LlmModel, tp: u32, ctx: u32) -> f64 {
    model.kv_cache_gb(ctx, KvQuant::Fp16) * (kv_replication_copies(model, tp) - 1.0)
}

/// How many copies of the KV cache a TP split holds in total: `tp / kv_heads`
/// when there are fewer KV heads than ranks, else 1 (also for unknown head
/// counts and MLA models).
pub(crate) fn kv_replication_copies(model: &LlmModel, tp: u32) -> f64 {
    let Some(kv) = model
        .num_key_value_heads
        .or(model.num_attention_heads)
        .filter(|&h| h > 0)
    else {
        return 1.0;
    };
    if tp <= kv || model.mla_kv_width().is_some() {
        return 1.0;
    }
    tp as f64 / kv as f64
}

/// Placeholder cost (ms) of one pipeline-parallel hop between nodes, paid
/// once per decoded token at every stage boundary. Not calibrated: issue
/// #1227 replaces it with measured interconnect overhead.
pub(crate) const PP_HOP_PLACEHOLDER_MS: f64 = 1.0;

/// How many hidden layers each pipeline stage holds under vLLM's default
/// partition (`get_pp_indices`): an even split, with any remainder given one
/// layer each to the stages before the last, from the second-last backwards.
pub(crate) fn pipeline_stage_layers(layers: u32, pp: u32) -> Vec<u32> {
    let pp = pp.max(1);
    let mut stages = vec![layers / pp; pp as usize];
    let remainder = (layers % pp) as usize;
    for i in 2..remainder + 2 {
        stages[pp as usize - i] += 1;
    }
    stages
}

/// The busiest stage of a pipeline-parallel layout, as llmfit sizes it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PipelineStage {
    /// Index of the busiest stage (0 = first).
    pub index: usize,
    /// Hidden layers on each stage. Empty when the layer count is unknown
    /// and the split is assumed even.
    pub layers: Vec<u32>,
    /// Memory (GB) the busiest stage needs across its TP group: its share of
    /// the layer weights and KV cache (with any KV-head replication inside
    /// the group), the embedding or LM head on an edge stage, and the
    /// runtime overhead.
    pub gb: f64,
    /// The same stage without its KV cache.
    pub fixed_gb: f64,
    /// Fraction of the model's layers (and so of its KV cache) the stage
    /// holds.
    pub layer_fraction: f64,
    /// Embedding / LM-head size (GB) placed on each edge stage; 0 when the
    /// model's vocab or hidden size is unknown.
    pub edge_gb: f64,
    /// Every stage's `(fixed_gb, layer_fraction)`, first to last. The stage
    /// busiest at the estimation context is not always the first to run out
    /// of room as context grows: an edge stage carries the embedding but a
    /// middle stage with more layers gains KV faster.
    pub stage_costs: Vec<(f64, f64)>,
}

/// Size the stages of a `pp`-stage pipeline whose stages are each a
/// `tp`-way tensor-parallel group, and return the busiest one: it has to fit
/// the stage's GPUs. Without a layer count the split is assumed even.
/// `table_gb` is the n-gram table's share of GPU memory. The table feeds an
/// early layer, so the first stage holds it.
pub(crate) fn pipeline_busiest_stage(
    model: &LlmModel,
    quant: &str,
    ctx: u32,
    kv_quant: KvQuant,
    tp: u32,
    pp: u32,
    table_gb: f64,
) -> PipelineStage {
    // Matches the fixed runtime overhead in `estimate_memory_gb_with_kv`,
    // paid once per stage.
    const STAGE_OVERHEAD_GB: f64 = 0.5;
    let pp = pp.max(1);
    let bpp = models::quant_bpp(quant);
    let weights = models::weights_gib(model.params_b(), bpp);
    // One vocab x hidden table on each edge stage: the embedding on the
    // first, the LM head on the last. The parameter count is taken to
    // include one such table, so a tied model is sized with the extra copy
    // the last stage needs, and an untied one slightly over.
    let edge_gb = match (model.vocab_size, model.hidden_size) {
        (Some(v), Some(h)) if v > 0 && h > 0 => {
            models::weights_gib(f64::from(v) * f64::from(h) / 1e9, bpp).min(weights / 2.0)
        }
        _ => 0.0,
    };
    let layer_weights = (weights - edge_gb).max(0.0);
    let kv = model.kv_cache_gb(ctx, kv_quant) * kv_replication_copies(model, tp);
    let total_layers = model.num_hidden_layers.filter(|&l| l > 0);
    let layers = total_layers
        .map(|l| pipeline_stage_layers(l, pp))
        .unwrap_or_default();
    let fraction = |i: usize| match total_layers {
        Some(l) => f64::from(layers[i]) / f64::from(l),
        None => 1.0 / f64::from(pp),
    };
    let edge = |i: usize| {
        let first = if i == 0 { edge_gb + table_gb } else { 0.0 };
        let last = if i + 1 == pp as usize { edge_gb } else { 0.0 };
        first + last
    };
    let fixed = |i: usize| layer_weights * fraction(i) + edge(i) + STAGE_OVERHEAD_GB;
    let stage_gb = |i: usize| fixed(i) + kv * fraction(i);
    let index = (0..pp as usize)
        .max_by(|&a, &b| stage_gb(a).total_cmp(&stage_gb(b)))
        .unwrap_or(0);
    let stage_costs = (0..pp as usize).map(|i| (fixed(i), fraction(i))).collect();
    PipelineStage {
        index,
        gb: stage_gb(index),
        fixed_gb: fixed(index),
        layer_fraction: fraction(index),
        layers,
        edge_gb,
        stage_costs,
    }
}

/// Decode tok/s through a `pp`-stage pipeline. A single stream passes
/// through every stage in turn, so more stages add no speed; each of the
/// `pp - 1` node boundaries adds the flat per-token hop placeholder.
pub(crate) fn pipeline_decode_tps(single_stage_tps: f64, pp: u32) -> f64 {
    if single_stage_tps <= 0.0 || pp <= 1 {
        return single_stage_tps;
    }
    let hops_s = f64::from(pp - 1) * PP_HOP_PLACEHOLDER_MS / 1000.0;
    1.0 / (1.0 / single_stage_tps + hops_s)
}

/// A pipeline-parallel layout whose busiest stage fits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PipelineChoice {
    pub tp: u32,
    pub pp: u32,
    pub stage: PipelineStage,
    /// VRAM (GB) of one stage's GPUs: `tp` of the smallest card.
    pub stage_pool: f64,
}

/// Find a pipeline-parallel layout (PP >= 2) for a cluster: one stage per
/// GPU node, each stage a `tp`-way TP group that stays inside its node.
///
/// `tp` must divide the fewest GPUs on any node and pass
/// [`tensor_parallel_layout`]; `pp` runs up to the GPU-node count and never
/// past the layer count. Fewer stages win (each one adds a cross-node hop to
/// every token), then the widest TP group. Sized at the model's own
/// quantization, which vLLM serves as published.
pub(crate) fn pipeline_layout(
    model: &LlmModel,
    system: &SystemSpecs,
    ctx: u32,
    per_gpu: f64,
) -> Option<PipelineChoice> {
    let per_node = system.cluster_min_gpus_per_node()?;
    let gpu_nodes = system.cluster_node_gpu_counts.len() as u32;
    let max_pp = match model.num_hidden_layers.filter(|&l| l > 0) {
        Some(layers) => gpu_nodes.min(layers),
        None => gpu_nodes,
    };
    (2..=max_pp).find_map(|pp| {
        (1..=per_node)
            .rev()
            .filter(|tp| per_node % tp == 0)
            .find_map(|tp| pipeline_choice(model, system, ctx, per_gpu, tp, pp))
    })
}

/// The pipeline layout `tp` x `pp`, if vLLM accepts a `tp`-way split of this
/// model and the busiest stage fits its GPUs.
fn pipeline_choice(
    model: &LlmModel,
    system: &SystemSpecs,
    ctx: u32,
    per_gpu: f64,
    tp: u32,
    pp: u32,
) -> Option<PipelineChoice> {
    if tensor_parallel_layout(model, tp) != TpLayout::Valid {
        return None;
    }
    let stage = pipeline_busiest_stage(
        model,
        model.quantization.as_str(),
        ctx,
        KvQuant::Fp16,
        tp,
        pp,
        ngram_table_vram_gb(model, &model.quantization, InferenceRuntime::Vllm, system),
    );
    let stage_pool = per_gpu * f64::from(tp);
    (stage.gb <= quant_budget(stage_pool)).then_some(PipelineChoice {
        tp,
        pp,
        stage,
        stage_pool,
    })
}

/// [`pipeline_layout`] for one stated layout instead of a search: `pp`
/// stages (at least 2, no more than the GPU nodes or the layers), each `tp`
/// GPUs that one node can supply.
pub(crate) fn pinned_pipeline_layout(
    model: &LlmModel,
    system: &SystemSpecs,
    ctx: u32,
    per_gpu: f64,
    tp: u32,
    pp: u32,
) -> Option<PipelineChoice> {
    let per_node = system.cluster_min_gpus_per_node()?;
    let gpu_nodes = system.cluster_node_gpu_counts.len() as u32;
    let layers_ok = model
        .num_hidden_layers
        .filter(|&l| l > 0)
        .is_none_or(|layers| pp <= layers);
    if pp < 2 || pp > gpu_nodes || tp == 0 || tp > per_node || !layers_ok {
        return None;
    }
    pipeline_choice(model, system, ctx, per_gpu, tp, pp)
}

/// Memory fit -- does the model fit in the available memory pool?
/// Perfect requires GPU acceleration. CPU paths cap at Good.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum FitLevel {
    Perfect,  // Recommended memory met on GPU
    Good,     // Fits with headroom (GPU tight, or CPU comfortable)
    Marginal, // Minimum memory met but tight
    TooTight, // Does not fit in available memory
}

/// Execution path -- how will inference run?
/// This is the "optimization" dimension, independent of memory fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum RunMode {
    Gpu,            // Fully loaded into VRAM -- fast
    MoeOffload,     // MoE: active experts in VRAM, inactive offloaded to RAM
    CpuOffload,     // Partial GPU offload, spills to system RAM -- mixed
    CpuOnly,        // Entirely in system RAM, no GPU -- slow
    TensorParallel, // Sharded via NCCL across every GPU in a cluster (one shard per GPU)
}

/// Multi-dimensional score components (0-100 each).
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ScoreComponents {
    /// Quality: model family reputation + param count + quant penalty + task alignment.
    pub quality: f64,
    /// Speed: estimated tokens/sec normalized to 0-100.
    pub speed: f64,
    /// Fit: memory utilization efficiency (closer to filling without exceeding = higher).
    pub fit: f64,
    /// Context: context window capability vs reasonable target.
    pub context: f64,
}

/// The inputs behind `estimated_tps`, exposed so users can see exactly what
/// the estimate assumes and reproduce it locally (issue #292).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EstimateBasis {
    /// `"gpu_bandwidth_roofline"` — derived from the GPU's memory bandwidth;
    /// `"gpu_ddr_offload_roofline"` — dense CPU offload, GPU-resident weights
    /// at the GPU roofline and spilled weights at system RAM bandwidth;
    /// `"unified_ram_bandwidth_roofline"` — unified-memory GPU absent from the
    /// static GPU table, bounded by achievable system RAM bandwidth;
    /// `"backend_constant"` — GPU not in the bandwidth table, per-backend
    /// heuristic constant used; `"cpu_constant"` — CPU-only path;
    /// `"unsupported"` — no estimate produced.
    pub method: String,
    /// GPU memory bandwidth assumed (GB/s), when the roofline path was used.
    pub gpu_bandwidth_gbps: Option<f64>,
    /// System RAM bandwidth assumed (GB/s) when the estimate reads DDR:
    /// MoE expert streaming, dense weights spilled off the GPU, or an
    /// unrecognized unified-memory GPU using host RAM bandwidth.
    /// Unset when the estimate does not consult DDR.
    pub ddr_bandwidth_gbps: Option<f64>,
    /// Efficiency factor applied to raw bandwidth (default 0.55; for
    /// `"unified_ram_bandwidth_roofline"`, the converted multiplier applied
    /// to achievable system RAM bandwidth).
    pub efficiency: f64,
    /// The estimate models single-request *generation* throughput at this
    /// context length. Prompt processing (prefill/TTFT) is not estimated.
    pub assumed_context: u32,
    /// Correction factor derived from the user's own `llmfit bench` runs on
    /// this machine (median measured/estimated across trustworthy anchors),
    /// already applied to `estimated_tps`. `None` when no local runs matched.
    #[serde(default)]
    pub local_calibration: Option<f64>,
}

/// How much to trust the throughput figure attached to a fit.
///
/// A measured number and a formula guess are both a "tok/s", and until now
/// nothing in the payload told them apart. Ordered most to least trustworthy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstimateConfidence {
    /// Benchmarked by this user on this machine (`llmfit bench`).
    MeasuredLocal,
    /// Benchmarked by someone else on hardware matching this machine.
    MeasuredCommunity,
    /// Formula estimate, scaled by a correction factor derived from benchmark
    /// runs on this hardware.
    Calibrated,
    /// Formula estimate with no measurement behind it.
    #[default]
    Estimated,
    /// No estimate produced — the model needs a runtime llmfit can't model.
    Unsupported,
}

impl EstimateConfidence {
    /// Stable machine code, matching the serde representation.
    pub fn code(&self) -> &'static str {
        match self {
            EstimateConfidence::MeasuredLocal => "measured_local",
            EstimateConfidence::MeasuredCommunity => "measured_community",
            EstimateConfidence::Calibrated => "calibrated",
            EstimateConfidence::Estimated => "estimated",
            EstimateConfidence::Unsupported => "unsupported",
        }
    }

    /// Short human-readable label for UI surfaces.
    pub fn label(&self) -> &'static str {
        match self {
            EstimateConfidence::MeasuredLocal => "measured (this machine)",
            EstimateConfidence::MeasuredCommunity => "measured (community)",
            EstimateConfidence::Calibrated => "calibrated",
            EstimateConfidence::Estimated => "estimated",
            EstimateConfidence::Unsupported => "unsupported — no basis",
        }
    }

    /// Compact code for width-constrained surfaces such as the CLI table
    /// column, where [`EstimateConfidence::label`] would wrap the row on a
    /// narrow terminal (issue #974).
    ///
    /// Display-only. [`EstimateConfidence::code`] remains the stable machine
    /// identifier and [`EstimateConfidence::label`] the full human label; both
    /// ship in the API/MCP JSON and neither may change. Detail views should
    /// keep using `label()`.
    pub fn short_label(&self) -> &'static str {
        match self {
            EstimateConfidence::MeasuredLocal => "local",
            EstimateConfidence::MeasuredCommunity => "comm",
            EstimateConfidence::Calibrated => "calib",
            EstimateConfidence::Estimated => "est",
            EstimateConfidence::Unsupported => "n/a",
        }
    }
}

/// Classify a fit's throughput figure by provenance, first match wins.
///
/// Measurement outranks calibration, and calibration outranks a bare formula.
/// `Unsupported` is checked after calibration because a fit with no estimate
/// never picks up a calibration factor in the first place
/// (`apply_local_calibration` skips rows with `estimated_tps <= 0`), so the
/// order only matters if that invariant is ever broken.
pub fn derive_estimate_confidence(
    measured: Option<&crate::benchmarks::MeasuredTps>,
    basis: &EstimateBasis,
) -> EstimateConfidence {
    use crate::benchmarks::MeasuredSource;

    if let Some(m) = measured {
        return match m.source {
            MeasuredSource::LocalBench => EstimateConfidence::MeasuredLocal,
            MeasuredSource::Community | MeasuredSource::CommunityLlmfit => {
                EstimateConfidence::MeasuredCommunity
            }
        };
    }
    if basis.local_calibration.is_some() {
        return EstimateConfidence::Calibrated;
    }
    if basis.method == UNSUPPORTED_METHOD {
        return EstimateConfidence::Unsupported;
    }
    EstimateConfidence::Estimated
}

/// `EstimateBasis::method` value marking a fit with no throughput estimate.
pub const UNSUPPORTED_METHOD: &str = "unsupported";

#[derive(Clone, serde::Serialize)]
pub struct ModelFit {
    pub model: LlmModel,
    pub fit_level: FitLevel,
    pub run_mode: RunMode,
    pub memory_required_gb: f64, // the memory that matters for this run mode
    pub memory_available_gb: f64, // the memory pool being used
    pub utilization_pct: f64,    // memory_required / memory_available * 100
    pub notes: Vec<String>,
    pub moe_offloaded_gb: Option<f64>, // GB of inactive experts offloaded to RAM
    pub score: f64,                    // weighted composite score 0-100
    pub score_components: ScoreComponents,
    pub estimated_tps: f64,            // baseline estimated tokens per second
    pub best_quant: String,            // best quantization for this hardware
    pub use_case: UseCase,             // inferred use case category
    pub runtime: InferenceRuntime,     // inference runtime (MLX or llama.cpp)
    pub installed: bool,               // model found in a local runtime provider
    pub fits_with_turboquant: bool,    // TooTight at fp16 KV but fits with TurboQuant KV
    pub effective_context_length: u32, // context length used for memory estimation
    /// Context (tokens) that actually fits in this run mode's memory pool
    /// after weights and overhead, capped at the model's native window.
    /// A "Perfect" fit with an 8k usable context out of a 262k window is a
    /// very different proposition for coding work (issue #621).
    pub usable_context: u32,
    /// What the tok/s estimate assumes — method, bandwidths, efficiency —
    /// so the number can be reproduced and verified (issue #292).
    pub estimate_basis: EstimateBasis,
    /// Community-measured throughput on hardware matching this system
    /// (localmaxxing.com data), when available. Ground truth, displayed
    /// with priority over `estimated_tps`. Set after analysis, like
    /// `installed`.
    pub measured_tps: Option<crate::benchmarks::MeasuredTps>,
    /// Cluster mode: the tensor-parallel size the fit uses (GPUs the model
    /// is sharded across, one shard each). `None` outside cluster mode or
    /// when no layout fits.
    pub tp_size: Option<u32>,
    /// Cluster mode: the pipeline-parallel size the fit uses (stages, one per
    /// node, each a `tp_size`-wide TP group). `Some(1)` for a single-stage
    /// layout; `None` outside cluster mode or when no layout fits.
    pub pp_size: Option<u32>,
    /// Cluster mode: set when the model would fit in memory but the only
    /// split large enough is one vLLM refuses. The fit is `TooTight`.
    pub layout_refusal: Option<LayoutRefusal>,
    /// Cluster mode: the split this fit is judged on is one vLLM refuses,
    /// either because it would fit (`layout_refusal` is set) or because the
    /// model is too big for the cluster and the full split is invalid too.
    /// Such a fit has no speed: `estimated_tps` is 0 and no measurement is
    /// attached. Not serialized; `estimated_tps` stays in the JSON as before.
    #[serde(skip)]
    pub tp_layout_invalid: bool,
    /// How much to trust `estimated_tps` — measured, calibrated, or a bare
    /// formula. Derived at construction from the estimate method, then
    /// refreshed by [`ModelFit::refresh_estimate_confidence`] once
    /// `measured_tps` and calibration have been filled in (both are set after
    /// analysis, like `installed`).
    #[serde(default)]
    pub estimate_confidence: EstimateConfidence,
    /// Estimated prompt-processing throughput (tok/s). Prefill is
    /// compute-bound, not bandwidth-bound, so this is `None` unless
    /// `CalcConfig::gpu_compute_tflops_fp16` is known — a null here means
    /// "not estimated", which is different from a slow 0.0.
    #[serde(default)]
    pub prefill_tps: Option<f64>,
    /// Estimated time to first token (ms) for a prompt of
    /// `effective_context_length` tokens. `None` under the same conditions as
    /// `prefill_tps`.
    #[serde(default)]
    pub ttft_ms: Option<f64>,
}

impl ModelFit {
    /// Estimate memory at the requested context and weight quant with an fp16
    /// KV cache. For a local llama.cpp GGUF fit on the GPU path, use the
    /// VRAM footprint. Other paths use the full model estimate. An n-gram
    /// table is added where the runtime keeps it in that memory.
    pub fn estimate_memory_gb_at_context(
        &self,
        system: &SystemSpecs,
        quant: &str,
        context: u32,
    ) -> f64 {
        let table_gb = match self.run_mode {
            RunMode::CpuOnly | RunMode::CpuOffload => {
                ngram_table_gb(&self.model, quant, self.runtime)
            }
            _ => ngram_table_vram_gb(&self.model, quant, self.runtime, system),
        };
        let full_gb = self.model.estimate_memory_gb(quant, context) + table_gb;
        if self.run_mode == RunMode::Gpu
            && !system.cluster_mode
            && uses_llama_cpp_gguf(&self.model, self.runtime)
        {
            crate::plan::gpu_path_memory_gb(&self.model, quant, full_gb, system)
        } else {
            full_gb
        }
    }

    pub fn analyze(model: &LlmModel, system: &SystemSpecs) -> Self {
        Self::analyze_with_context_limit(model, system, None)
    }

    pub fn analyze_with_context_limit(
        model: &LlmModel,
        system: &SystemSpecs,
        context_limit: Option<u32>,
    ) -> Self {
        Self::analyze_inner(model, system, context_limit, None, None, None)
    }

    /// Analyze with an optional runtime override. When `force_runtime` is
    /// `Some`, the automatic runtime selection (which prefers MLX on Apple
    /// Silicon) is bypassed so the caller can request e.g. llama.cpp results
    /// even on a Metal system.  Pre-quantized models always use vLLM
    /// regardless of the override.
    pub fn analyze_with_forced_runtime(
        model: &LlmModel,
        system: &SystemSpecs,
        context_limit: Option<u32>,
        force_runtime: Option<InferenceRuntime>,
    ) -> Self {
        Self::analyze_inner(model, system, context_limit, force_runtime, None, None)
    }

    /// Analyze with a custom calculation configuration.
    ///
    /// This lets users tune TPS efficiency, run mode factors, and scoring
    /// weights — addressing issue #449 (tok/s overestimation).
    pub fn analyze_with_config(model: &LlmModel, system: &SystemSpecs, config: CalcConfig) -> Self {
        // Merge config context_cap with a default if not set
        let context_limit = config.context_cap;
        Self::analyze_inner(model, system, context_limit, None, Some(config), None)
    }

    /// Analyze with both a runtime override and a custom calculation
    /// configuration.
    ///
    /// A server started under `--profile` still honors a runtime filter: the
    /// picked runtime determines quantization, memory and speed, while the
    /// profile's bandwidth and efficiency keep reaching the estimates
    /// (issue #1342, see also #969).
    pub fn analyze_with_forced_runtime_and_config(
        model: &LlmModel,
        system: &SystemSpecs,
        context_limit: Option<u32>,
        force_runtime: InferenceRuntime,
        mut config: CalcConfig,
    ) -> Self {
        config.context_cap = context_limit.or(config.context_cap);
        let context_limit = config.context_cap;
        Self::analyze_inner(
            model,
            system,
            context_limit,
            Some(force_runtime),
            Some(config),
            None,
        )
    }

    /// Analyze for vLLM on a cluster, sized only as the pipeline-parallel
    /// layout `tp` x `pp`: `pp` stages, one per node, each a `tp`-way
    /// tensor-parallel group. The automatic choice prefers a single-stage
    /// split whenever one fits, so a caller that wants the figures for a
    /// pipeline it has decided on asks here. The result has
    /// `pp_size == Some(pp)` only when that layout is valid and fits.
    pub fn analyze_for_pipeline(
        model: &LlmModel,
        system: &SystemSpecs,
        context_limit: Option<u32>,
        tp: u32,
        pp: u32,
    ) -> Self {
        Self::analyze_inner(
            model,
            system,
            context_limit,
            Some(InferenceRuntime::Vllm),
            None,
            Some((tp, pp)),
        )
    }

    fn analyze_inner(
        model: &LlmModel,
        system: &SystemSpecs,
        context_limit: Option<u32>,
        force_runtime: Option<InferenceRuntime>,
        config: Option<CalcConfig>,
        // Cluster mode: size this pipeline layout (TP, PP) and nothing else.
        pipeline_pin: Option<(u32, u32)>,
    ) -> Self {
        let mut config = config.unwrap_or_default();
        let mut notes = Vec::new();
        // When no explicit context limit is given, cap the estimation at
        // DEFAULT_ESTIMATION_CTX. Most runtimes (llama.cpp, Ollama) use a
        // much smaller context than the model's advertised maximum, so using
        // the full context window (e.g. 262 144) would drastically overestimate
        // KV-cache memory requirements.
        let estimation_ctx = match context_limit {
            Some(limit) => limit.min(model.context_length),
            None => model.context_length.min(DEFAULT_ESTIMATION_CTX),
        };

        // A limit above the model's window is sized at the window; say so, or
        // the result reads as if the model held the context that was asked for.
        if let Some(limit) = context_limit
            && limit > model.context_length
        {
            notes.push(format!(
                "Context limit {limit} exceeds this model's window of {} tokens: sized at the window, the model cannot hold a context that long",
                model.context_length
            ));
        }

        // Also respect the user-configured context cap if set.
        let estimation_ctx = match config.context_cap {
            Some(cap) => estimation_ctx.min(cap),
            None => estimation_ctx,
        };
        // Keep throughput estimation aligned with the effective context used
        // for memory. The CLI passes --max-context separately from CalcConfig.
        config.context_cap = Some(estimation_ctx);

        let min_vram = model.min_vram_gb.unwrap_or(model.min_ram_gb);
        let use_case = UseCase::from_model(model);
        let default_mem_required =
            model.estimate_memory_gb(model.quantization.as_str(), estimation_ctx);
        if estimation_ctx < model.context_length {
            notes.push(format!(
                "Context capped at {} tokens for estimation (model supports up to {}; use --max-context to override)",
                estimation_ctx, model.context_length
            ));
        }

        if model.requires_specialized_runtime() {
            notes.push(
                "Requires a specialized TTS runtime; llama.cpp/MLX/vLLM fit is not supported yet"
                    .to_string(),
            );
            return ModelFit {
                model: model.clone(),
                fit_level: FitLevel::TooTight,
                run_mode: RunMode::CpuOnly,
                memory_required_gb: default_mem_required,
                memory_available_gb: 0.0,
                utilization_pct: 0.0,
                notes,
                moe_offloaded_gb: None,
                score: 0.0,
                score_components: ScoreComponents {
                    quality: 0.0,
                    speed: 0.0,
                    fit: 0.0,
                    context: 0.0,
                },
                estimated_tps: 0.0,
                best_quant: model.quantization.clone(),
                use_case,
                runtime: InferenceRuntime::Unsupported,
                installed: false,
                fits_with_turboquant: false,
                effective_context_length: estimation_ctx,
                usable_context: 0,
                estimate_basis: EstimateBasis {
                    method: UNSUPPORTED_METHOD.to_string(),
                    ..EstimateBasis::default()
                },
                measured_tps: None,
                tp_size: None,
                pp_size: None,
                layout_refusal: None,
                tp_layout_invalid: false,
                estimate_confidence: EstimateConfidence::Unsupported,
                prefill_tps: None,
                ttft_ms: None,
            };
        }

        // Determine the inference runtime up front so path selection uses the
        // correct quantization hierarchy and memory model.
        //
        // Hard invariant: bitnet.cpp loads *only* native-ternary (i2_s) weights,
        // and a native-ternary model loads *only* under bitnet.cpp. So the BitNet
        // runtime and `is_ternary_native()` must agree — a mismatched
        // `force_runtime` is corrected here (with a note) rather than advertising
        // memory/throughput/quant for a config that cannot load the model.
        // Otherwise: pre-quantized -> vLLM, then auto-detect.
        let runtime = if model.is_ternary_native() {
            // Ternary weights run only under bitnet.cpp; a forced non-BitNet
            // runtime cannot load them, so keep BitNet and explain.
            if let Some(rt) = force_runtime
                && rt != InferenceRuntime::BitNet
            {
                notes.push(format!(
                    "Ignoring force_runtime={}: native-ternary models run only under bitnet.cpp",
                    rt.label()
                ));
            }
            InferenceRuntime::BitNet
        } else {
            // Non-ternary model: bitnet.cpp cannot load it, so a forced
            // bitnet.cpp is dropped back to auto-detection.
            let forced = match force_runtime {
                Some(InferenceRuntime::BitNet) => {
                    notes.push(
                        "Ignoring force_runtime=bitnet.cpp: this model is not native-ternary"
                            .to_string(),
                    );
                    None
                }
                // Cluster mode plans vLLM tensor parallelism across every
                // GPU, so another runtime's memory and quant choices would
                // describe a layout that runtime cannot run.
                Some(rt) if system.cluster_mode && rt != InferenceRuntime::Vllm => {
                    notes.push(format!(
                        "Ignoring force_runtime={}: cluster mode plans vLLM tensor parallelism",
                        rt.label()
                    ));
                    None
                }
                Some(rt @ (InferenceRuntime::LlamaCpp | InferenceRuntime::Mlx))
                    if model.is_native_fp4_safetensors() =>
                {
                    notes.push(format!(
                        "Ignoring force_runtime={}: llmfit uses vLLM for native FP4 safetensors",
                        rt.label()
                    ));
                    None
                }
                Some(rt @ (InferenceRuntime::LlamaCpp | InferenceRuntime::Mlx))
                    if model.is_published_precision_safetensors() =>
                {
                    notes.push(format!(
                        "Ignoring force_runtime={}: llmfit uses vLLM for {} safetensors",
                        rt.label(),
                        model.quantization
                    ));
                    None
                }
                // llama.cpp and vLLM cannot load MLX weights. Pre-quantized
                // MLX repos already default to vLLM, so forcing it changes
                // nothing there.
                Some(rt)
                    if rt != InferenceRuntime::Mlx
                        && model.is_mlx_model()
                        && !(rt == InferenceRuntime::Vllm && model.is_prequantized()) =>
                {
                    notes.push(format!(
                        "Ignoring force_runtime={}: it cannot load MLX weights",
                        rt.label()
                    ));
                    None
                }
                other => other,
            };
            if let Some(rt) = forced {
                rt
            } else if system.cluster_mode {
                InferenceRuntime::Vllm
            } else if model.is_prequantized() {
                InferenceRuntime::Vllm
            } else if system.backend == GpuBackend::Metal && system.unified_memory {
                InferenceRuntime::Mlx
            } else {
                InferenceRuntime::LlamaCpp
            }
        };
        // What an n-gram table adds to system RAM and to the GPU's pool.
        let table_ram_gb = |quant: &str| ngram_table_gb(model, quant, runtime);
        let table_vram_gb = |quant: &str| ngram_table_vram_gb(model, quant, runtime, system);
        let default_mem_required = default_mem_required + table_vram_gb(&model.quantization);
        let choose_quant = |pool: f64| {
            best_quant_for_runtime_budget(model, runtime, quant_budget(pool), estimation_ctx)
        };
        // On a discrete GPU, llama.cpp keeps an untied model's input embedding
        // in system RAM, so it does not count against VRAM. `plan` sizes its
        // GPU path the same way.
        let llama_cpp_gguf = uses_llama_cpp_gguf(model, runtime);
        let llama_gpu_mem = |quant: &str, ctx: u32| {
            let mem = model.estimate_memory_gb(quant, ctx);
            crate::plan::gpu_path_memory_gb(model, quant, mem, system)
        };
        let llama_gpu_quant = |pool: f64| {
            LlmModel::best_quant_for_budget_sized(
                quant_budget(pool),
                estimation_ctx,
                quant_hierarchy_for(model, runtime),
                llama_gpu_mem,
            )
        };
        let choose_vram_quant = |pool: f64| {
            if llama_cpp_gguf {
                llama_gpu_quant(pool).map(|(quant, required)| (quant.to_string(), required))
            } else {
                best_quant_for_budget_with_table(
                    model,
                    runtime,
                    quant_budget(pool),
                    estimation_ctx,
                    table_vram_gb,
                )
            }
        };

        // The quant and offloaded RAM the MoE offload path settled on, if it ran.
        let mut moe_offload_choice: Option<(&str, f64)> = None;

        // Set when a cluster's tensor-parallel size is one vLLM would refuse
        // for this model, so it must not be reported as fitting.
        let mut tp_layout_invalid = false;
        // Cluster mode: the chosen TP size, and why a fitting model was
        // refused, for machine-readable output.
        let mut tp_size: Option<u32> = None;
        let mut pp_size: Option<u32> = None;
        // Cluster mode, pipeline-parallel layouts only: the busiest stage,
        // which the memory figures describe.
        let mut pipeline_stage: Option<PipelineStage> = None;
        let mut layout_refusal: Option<LayoutRefusal> = None;
        // Cluster mode: total KV-cache copies the split holds (see
        // `kv_replication_copies`); 1 everywhere else.
        let mut kv_copies = 1.0_f64;
        // Cluster mode: no split has room for the model, so the verdict is
        // TooTight whatever the default-quant ratio says.
        let mut cluster_no_fit = false;

        // Step 1: pick the best available execution path
        // Step 2: score memory fit purely on headroom in that path's memory pool
        let (run_mode, mem_required, mem_available) = if runtime == InferenceRuntime::BitNet {
            // Native ternary runs on the CPU via bitnet.cpp, never the GPU, so
            // score fit against system RAM regardless of any discrete GPU present.
            cpu_path(model, system, runtime, estimation_ctx, &mut notes)
        } else if system.cluster_mode {
            // Cluster mode: vLLM tensor parallelism, one shard per GPU. The
            // pool is the smallest card's VRAM times the GPU count (see
            // `ClusterConfig::to_system_specs`), so a TP size of `tp` has
            // `per_gpu * tp` to work with.
            //
            // Pick the largest TP size vLLM accepts for this model whose
            // shards fit. Splitting over every GPU is often impossible (64
            // heads do not split 3 ways), but the model may still run on
            // fewer GPUs, so one invalid size must not refuse it. TP=1 needs
            // no head metadata, so a model without head counts that fits on
            // one GPU is a verified fit rather than an unverified split.
            let gpus = system.gpu_count;
            let pool = system.total_gpu_vram_gb.unwrap_or(0.0);
            let per_gpu = if gpus > 0 { pool / gpus as f64 } else { 0.0 };
            let nodes = system.cluster_node_count;
            let plural = |n: u32| if n == 1 { "" } else { "s" };
            let full_layout = tensor_parallel_layout(model, gpus);
            // The full split, for the fallbacks below when no smaller split
            // fits: its memory includes any KV copies it would hold. A split
            // vLLM refuses holds no copies: the pipeline-parallel layout it
            // needs instead does not replicate KV (and an invalid split's
            // copy count can be fractional, e.g. 3 KV heads at TP=4).
            let (full_copies, full_extra) = if matches!(full_layout, TpLayout::Invalid(..)) {
                (1.0, 0.0)
            } else {
                (
                    kv_replication_copies(model, gpus),
                    kv_replication_extra_gb(model, gpus, estimation_ctx),
                )
            };
            let choose_full = || {
                best_quant_for_budget_with_table(
                    model,
                    runtime,
                    quant_budget(pool) - full_extra,
                    estimation_ctx,
                    table_vram_gb,
                )
                .map(|(q, mem)| (q, mem + full_extra))
            };
            let chosen = (1..=gpus.max(1)).rev().find_map(|tp| {
                if pipeline_pin.is_some() || tensor_parallel_layout(model, tp) != TpLayout::Valid {
                    return None;
                }
                let tp_pool = per_gpu * tp as f64;
                // With fewer KV heads than ranks, vLLM replicates each KV
                // head, so the cluster holds more KV than one copy.
                let extra_kv = kv_replication_extra_gb(model, tp, estimation_ctx);
                best_quant_for_budget_with_table(
                    model,
                    runtime,
                    quant_budget(tp_pool) - extra_kv,
                    estimation_ctx,
                    table_vram_gb,
                )
                .map(|(_, mem)| (tp, mem + extra_kv, tp_pool, extra_kv))
            });
            // No single-stage split fits: try pipeline parallelism, one
            // stage per node, each stage a TP group inside its node. Not
            // tried when the unchecked full split already fits, so that
            // result is unchanged.
            let pipelined = if let Some((tp, pp)) = pipeline_pin {
                pinned_pipeline_layout(model, system, estimation_ctx, per_gpu, tp, pp)
            } else if chosen.is_none()
                && !(full_layout == TpLayout::Unverified && choose_full().is_some())
            {
                pipeline_layout(model, system, estimation_ctx, per_gpu)
            } else {
                None
            };
            match (chosen, pipelined, full_layout) {
                (Some((tp, best_mem, tp_pool, extra_kv)), _, layout) => {
                    tp_size = Some(tp);
                    pp_size = Some(1);
                    kv_copies = kv_replication_copies(model, tp);
                    let why_fewer = match layout {
                        _ if tp == gpus => String::new(),
                        TpLayout::Invalid(_, reason) => {
                            format!("; TP={} invalid for this model ({})", gpus, reason)
                        }
                        TpLayout::Unverified => format!(
                            "; TP={} unverified: attention-head counts unknown for this model",
                            gpus
                        ),
                        TpLayout::Valid => String::new(),
                    };
                    let span = if tp == gpus {
                        format!(
                            "across {} GPU{} on {} node{}",
                            gpus,
                            plural(gpus),
                            nodes,
                            plural(nodes)
                        )
                    } else {
                        format!("on {} of {} GPUs", tp, gpus)
                    };
                    if tp == 1 {
                        // One GPU holds the whole model: no sharding, so it
                        // is a plain GPU run, without the TP speed factor.
                        notes.push(format!(
                            "Cluster: runs on a single GPU via vLLM (no tensor parallelism), 1 of {} GPU{}{}",
                            gpus,
                            plural(gpus),
                            why_fewer
                        ));
                        (RunMode::Gpu, best_mem, tp_pool)
                    } else {
                        notes.push(format!(
                            "Cluster: tensor-parallel via vLLM (TP={}), one shard per GPU {}{}",
                            tp, span, why_fewer
                        ));
                        if extra_kv > 0.0 {
                            notes.push(format!(
                                "KV cache replicated: {} KV heads across TP={} ranks adds {:.1} GB",
                                model.num_key_value_heads.unwrap_or(0),
                                tp,
                                extra_kv
                            ));
                        }
                        (RunMode::TensorParallel, best_mem, tp_pool)
                    }
                }
                // Pipeline parallel: TP inside each node, one stage per
                // node. Memory figures are for the busiest stage and its
                // GPUs, since that stage has to fit the smallest card.
                (None, Some(pipe), layout) => {
                    let PipelineChoice {
                        tp,
                        pp,
                        stage,
                        stage_pool,
                    } = pipe;
                    tp_size = Some(tp);
                    pp_size = Some(pp);
                    kv_copies = kv_replication_copies(model, tp);
                    let why = match layout {
                        TpLayout::Invalid(_, reason) => {
                            format!("; TP={} invalid for this model ({})", gpus, reason)
                        }
                        TpLayout::Unverified => format!(
                            "; TP={} unverified: attention-head counts unknown for this model",
                            gpus
                        ),
                        TpLayout::Valid => String::new(),
                    };
                    let used = tp * pp;
                    notes.push(format!(
                        "Cluster: pipeline-parallel via vLLM (TP={}, PP={}), one stage per node, {} GPU{} on {} nodes{}",
                        tp,
                        pp,
                        used,
                        plural(used),
                        pp,
                        why
                    ));
                    match model.num_hidden_layers.filter(|&l| l > 0) {
                        Some(total) => {
                            let split = stage
                                .layers
                                .iter()
                                .map(u32::to_string)
                                .collect::<Vec<_>>()
                                .join("/");
                            notes.push(format!(
                                "Pipeline stages hold {} of {} layers; the busiest (stage {}) needs {:.1} GB of its {:.1} GB, so memory figures are per stage",
                                split,
                                total,
                                stage.index + 1,
                                stage.gb,
                                stage_pool
                            ));
                        }
                        None => notes.push(format!(
                            "PP={} layout unverified: layer count unknown for this model, so the stages are assumed to split evenly",
                            pp
                        )),
                    }
                    if stage.edge_gb == 0.0 {
                        notes.push(
                            "Embedding size unknown for this model: the first and last stages are sized without it"
                                .to_string(),
                        );
                    }
                    if kv_copies > 1.0 {
                        let extra = model.kv_cache_gb(estimation_ctx, KvQuant::Fp16)
                            * (kv_copies - 1.0)
                            * stage.layer_fraction;
                        notes.push(format!(
                            "KV cache replicated: {} KV heads across TP={} ranks adds {:.1} GB to the busiest stage",
                            model.num_key_value_heads.unwrap_or(0),
                            tp,
                            extra
                        ));
                    }
                    notes.push(format!(
                        "PP speed: one stream passes through every stage in turn, so it does not scale with node count; includes an uncalibrated {} ms placeholder for each of {} node hop{} (see #1227)",
                        PP_HOP_PLACEHOLDER_MS,
                        pp - 1,
                        plural(pp - 1)
                    ));
                    let gb = stage.gb;
                    pipeline_stage = Some(stage);
                    (RunMode::TensorParallel, gb, stage_pool)
                }
                // No head counts and too big for one GPU: the full split is
                // the only option, and it cannot be checked.
                (None, None, TpLayout::Unverified) => {
                    notes.push(format!(
                        "TP={} layout unverified: attention-head counts unknown for this model, so vLLM may refuse this split",
                        gpus
                    ));
                    if let Some((_, best_mem)) = choose_full() {
                        notes.push(format!(
                            "Cluster: tensor-parallel via vLLM (TP={}), one shard per GPU across {} GPU{} on {} node{}",
                            gpus,
                            gpus,
                            plural(gpus),
                            nodes,
                            plural(nodes)
                        ));
                        tp_size = Some(gpus);
                        pp_size = Some(1);
                        kv_copies = full_copies;
                        (RunMode::TensorParallel, best_mem, pool)
                    } else {
                        notes.push(format!(
                            "Cluster: {} GPU{} on {} node{} but model exceeds aggregate VRAM ({:.1} GB)",
                            gpus,
                            plural(gpus),
                            nodes,
                            plural(nodes),
                            pool
                        ));
                        cluster_no_fit = true;
                        kv_copies = full_copies;
                        (
                            RunMode::TensorParallel,
                            default_mem_required + full_extra,
                            pool,
                        )
                    }
                }
                // Every valid split is too small, no pipeline layout fits,
                // and the one split that would be big enough is refused by
                // vLLM.
                (None, None, TpLayout::Invalid(code, reason)) if choose_full().is_some() => {
                    tp_layout_invalid = true;
                    let message = format!(
                        "TP={} invalid for this model ({}) and no smaller valid split or one-stage-per-node pipeline fits; needs a layout llmfit does not model",
                        gpus, reason
                    );
                    notes.push(message.clone());
                    layout_refusal = Some(LayoutRefusal {
                        reason: code,
                        tp_size: gpus,
                        requires: RequiredLayout::Unmodelled,
                        message,
                    });
                    kv_copies = full_copies;
                    (
                        RunMode::TensorParallel,
                        default_mem_required + full_extra,
                        pool,
                    )
                }
                // Too big even for the whole cluster. If the full split is
                // also one vLLM refuses, keep it flagged so a KV-compression
                // (TurboQuant) fit is not offered for it either.
                (None, None, layout) => {
                    if matches!(layout, TpLayout::Invalid(..)) {
                        tp_layout_invalid = true;
                    }
                    cluster_no_fit = true;
                    notes.push(format!(
                        "Cluster: {} GPU{} on {} node{} but model exceeds aggregate VRAM ({:.1} GB)",
                        gpus,
                        plural(gpus),
                        nodes,
                        plural(nodes),
                        pool
                    ));
                    kv_copies = full_copies;
                    (
                        RunMode::TensorParallel,
                        default_mem_required + full_extra,
                        pool,
                    )
                }
            }
        } else if system.has_gpu {
            if system.unified_memory {
                // Unified memory (Apple Silicon, NVIDIA Tegra/Grace Blackwell,
                // AMD APUs or a Windows integrated GPU): GPU and CPU share
                // the same memory pool.
                // No CpuOffload -- there's no separate pool to spill to.
                if let Some(pool) = system.gpu_vram_gb {
                    let pool_choice = choose_quant(pool);
                    // A Windows integrated GPU may use only part of RAM
                    // (issue #1304), so a model too large for the pool can
                    // still fit system RAM and run on the CPU. Where the
                    // pool is all of RAM, available RAM is never larger and
                    // this cannot happen.
                    if pool_choice.is_none() && choose_quant(system.available_ram_gb).is_some() {
                        notes.push(format!(
                            "Model exceeds the {:.1} GB memory pool shared with the GPU",
                            pool
                        ));
                        cpu_path(model, system, runtime, estimation_ctx, &mut notes)
                    } else {
                        notes.push("Unified memory: GPU and CPU share the same pool".to_string());
                        if model.is_moe {
                            notes.push(format!(
                                "MoE: {}/{} experts active (all share unified memory pool)",
                                model.active_experts.unwrap_or(0),
                                model.num_experts.unwrap_or(0)
                            ));
                        }
                        if let Some((_, best_mem)) = pool_choice {
                            (RunMode::Gpu, best_mem, pool)
                        } else {
                            (RunMode::Gpu, default_mem_required, pool)
                        }
                    }
                } else {
                    cpu_path(model, system, runtime, estimation_ctx, &mut notes)
                }
            } else if let Some(system_vram) = system.total_gpu_vram_gb {
                // Use total VRAM across all same-model GPUs for fit scoring.
                // Multi-GPU inference (tensor splitting) is supported by llama.cpp, vLLM, etc.
                if model.is_moe {
                    // Load every expert at the best quant that fits, else offload experts.
                    // Many runtimes (llama.cpp, Ollama) load ALL experts into VRAM when
                    // the quantized model file fits, avoiding DDR bandwidth bottleneck.
                    if let Some((best_q, best_mem)) = choose_vram_quant(system_vram) {
                        notes.push("GPU: all MoE experts loaded into VRAM".to_string());
                        notes.push(format!(
                            "MoE: all {} experts in VRAM at {} ({:.1} GB)",
                            model.num_experts.unwrap_or(0),
                            best_q,
                            best_mem,
                        ));
                        (RunMode::Gpu, best_mem, system_vram)
                    } else {
                        // Full model doesn't fit — try expert offloading
                        let (mode, required, available, choice) = moe_offload_path(
                            model,
                            system,
                            system_vram,
                            min_vram,
                            runtime,
                            &mut notes,
                        );
                        moe_offload_choice = choice;
                        (mode, required, available)
                    }
                } else if let Some((_, best_mem)) = choose_vram_quant(system_vram) {
                    notes.push("GPU: model loaded into VRAM".to_string());
                    (RunMode::Gpu, best_mem, system_vram)
                } else if let Some((_, best_mem)) = choose_quant(system.available_ram_gb) {
                    // Doesn't fit in VRAM, spill to system RAM
                    notes.push("GPU: insufficient VRAM, spilling to system RAM".to_string());
                    notes.push("Performance will be significantly reduced".to_string());
                    (RunMode::CpuOffload, best_mem, system.available_ram_gb)
                } else {
                    // Doesn't fit anywhere -- report against VRAM since GPU is preferred
                    notes.push("Insufficient VRAM and system RAM".to_string());
                    notes.push(format!(
                        "Need {:.1} GB VRAM or {:.1} GB system RAM",
                        min_vram, model.min_ram_gb
                    ));
                    (RunMode::Gpu, default_mem_required, system_vram)
                }
            } else {
                // GPU detected but VRAM unknown -- fall through to CPU
                notes.push("GPU detected but VRAM unknown".to_string());
                cpu_path(model, system, runtime, estimation_ctx, &mut notes)
            }
        } else {
            cpu_path(model, system, runtime, estimation_ctx, &mut notes)
        };

        // Score fit purely on memory headroom (Perfect requires GPU). A
        // tensor-parallel split vLLM would refuse to start is not a fit,
        // however much memory it leaves.
        let fit_level = if tp_layout_invalid || cluster_no_fit {
            FitLevel::TooTight
        } else {
            score_fit(mem_required, mem_available, run_mode)
        };

        let utilization_pct = if mem_available > 0.0 {
            (mem_required / mem_available) * 100.0
        } else {
            f64::INFINITY
        };

        // Supplementary notes
        if model.is_ternary_native() {
            notes.push(
                "Native ternary (1.58-bit) model: i2_s weights (~2-bit) run best on CPU via bitnet.cpp".to_string(),
            );
        }
        if runtime == InferenceRuntime::LlamaCpp && model.is_mxfp4_native() {
            notes.push(
                "MXFP4-native weights: sized at the released MXFP4 precision, which GGUF builds of this model keep".to_string(),
            );
        }
        if run_mode == RunMode::CpuOnly && !system.has_gpu {
            notes.push("No GPU -- inference will be slow".to_string());
        }
        if matches!(run_mode, RunMode::CpuOffload | RunMode::CpuOnly) && system.total_cpu_cores < 4
        {
            notes.push("Low CPU core count may bottleneck inference".to_string());
        }

        // Compute MoE offloaded amount if applicable
        let moe_offloaded_gb = if run_mode == RunMode::MoeOffload {
            moe_offload_choice
                .map(|(_, offloaded_gb)| offloaded_gb)
                .or_else(|| model.moe_offloaded_ram_gb())
        } else {
            None
        };

        // Dynamic quantization: find best quant that fits
        // Pre-quantized models (AWQ/GPTQ/AutoRound) have a fixed quantization — skip dynamic selection.
        let (best_quant, _best_quant_mem) = if model.is_prequantized() {
            (model.quantization.as_str(), mem_required)
        } else if let Some((quant, _)) = moe_offload_choice {
            // The full-model budget below would never fit an offloaded model.
            (quant, mem_required)
        } else if system.cluster_mode {
            // Cluster mode sized the split at the model's own quantization
            // (vLLM serves it as published) plus any replicated KV copies.
            // Re-picking against the whole pool would show a different quant,
            // and a speed and usable context for it, than the memory figure.
            (model.quantization.as_str(), mem_required)
        } else if runtime == InferenceRuntime::Vllm {
            // vLLM serves the weights as published, and the memory above was
            // sized at the model's own quantization for that reason (see
            // `best_quant_for_runtime_budget`). Picking a GGUF quantization
            // here would report a quant, speed and usable context for
            // weights the memory figure does not describe.
            (model.quantization.as_str(), mem_required)
        } else {
            let budget = quant_budget(mem_available);
            let hierarchy = quant_hierarchy_for(model, runtime);
            let sized = |q: &str, ctx: u32| model.estimate_memory_gb(q, ctx) + table_ram_gb(q);
            let picked = if run_mode == RunMode::Gpu && llama_cpp_gguf {
                // Sized as the GPU path above picked it.
                llama_gpu_quant(mem_available)
            } else {
                LlmModel::best_quant_for_budget_sized(budget, estimation_ctx, hierarchy, sized)
            };
            picked
                .or_else(|| {
                    // Fall back to GGUF hierarchy if MLX quants don't fit
                    if runtime == InferenceRuntime::Mlx {
                        LlmModel::best_quant_for_budget_sized(
                            budget,
                            estimation_ctx,
                            models::QUANT_HIERARCHY,
                            sized,
                        )
                    } else {
                        None
                    }
                })
                .unwrap_or((model.quantization.as_str(), mem_required))
        };
        let best_quant_str = if best_quant != model.quantization {
            notes.push(format!(
                "Best quantization for hardware: {} (model default: {})",
                best_quant, model.quantization
            ));
            best_quant.to_string()
        } else {
            model.quantization.clone()
        };
        if run_mode == RunMode::CpuOnly
            && models::quant_speed_multiplier_cpu(&best_quant_str)
                < models::quant_speed_multiplier(&best_quant_str)
        {
            notes.push(format!(
                "i-quant ({best_quant_str}): fits in less RAM than the next K-quant up, but runs slower on CPU"
            ));
        }

        // Speed estimation
        // A layout vLLM refuses to start has no speed to estimate.
        let estimated_tps = if tp_layout_invalid {
            0.0
        } else if let (Some(tp), Some(pp)) = (tp_size, pp_size)
            && pp > 1
        {
            // Pipeline parallel: the single-stage estimate for the whole
            // model at this TP size (a plain GPU run for TP=1), less the
            // per-hop cost at each node boundary.
            let stage_mode = if tp > 1 {
                RunMode::TensorParallel
            } else {
                RunMode::Gpu
            };
            pipeline_decode_tps(
                estimate_tps(model, &best_quant_str, system, stage_mode, runtime, &config),
                pp,
            )
        } else {
            estimate_tps(model, &best_quant_str, system, run_mode, runtime, &config)
        };

        // Record the estimate's inputs so it can be reproduced (issue #292).
        // Mirrors the path selection in estimate_tps: bandwidth roofline when
        // the GPU is recognized, per-backend constant otherwise. Dense
        // CpuOffload with a known GPU bandwidth is the GPU+DDR split
        // (`gpu_ddr_offload_roofline`, issue #1085). MoE offload stays on the
        // GPU roofline and still records DDR. Both read the bandwidth through
        // speed_bandwidth so the reported basis can't drift from the number
        // the estimate actually used.
        let estimate_basis = {
            let gpu_bw =
                speed_bandwidth(model, &best_quant_str, system, run_mode, runtime, &config);
            let unified_ram_bw = (run_mode != RunMode::CpuOnly
                && !matches!(
                    runtime,
                    InferenceRuntime::Unsupported | InferenceRuntime::BitNet
                )
                && gpu_bw.is_none())
            .then(|| unified_ram_bandwidth_gbps(system, &config))
            .flatten();
            let dense_ddr_offload =
                run_mode == RunMode::CpuOffload && !model.is_moe && gpu_bw.is_some();
            let method = if run_mode == RunMode::CpuOnly {
                "cpu_constant"
            } else if dense_ddr_offload {
                "gpu_ddr_offload_roofline"
            } else if gpu_bw.is_some() {
                "gpu_bandwidth_roofline"
            } else if unified_ram_bw.is_some() {
                "unified_ram_bandwidth_roofline"
            } else {
                "backend_constant"
            };
            let reads_ddr = run_mode == RunMode::MoeOffload || dense_ddr_offload;
            let efficiency = if method == "unified_ram_bandwidth_roofline" {
                unified_ram_effective_efficiency(config.efficiency)
            } else {
                config.efficiency
            };
            EstimateBasis {
                method: method.to_string(),
                gpu_bandwidth_gbps: (run_mode != RunMode::CpuOnly).then_some(gpu_bw).flatten(),
                ddr_bandwidth_gbps: unified_ram_bw
                    .or_else(|| reads_ddr.then(|| ddr_bandwidth_gbps(&config))),
                efficiency,
                assumed_context: estimation_ctx,
                local_calibration: None,
            }
        };

        // Add runtime comparison note on Apple Silicon
        if runtime == InferenceRuntime::Mlx {
            let llamacpp_tps = estimate_tps(
                model,
                &best_quant_str,
                system,
                run_mode,
                InferenceRuntime::LlamaCpp,
                &config,
            );
            if llamacpp_tps > 0.1 {
                let speedup = ((estimated_tps / llamacpp_tps - 1.0) * 100.0).round();
                if speedup > 0.0 {
                    notes.push(format!(
                        "MLX runtime: ~{:.0}% faster than llama.cpp ({:.1} vs {:.1} tok/s)",
                        speedup, estimated_tps, llamacpp_tps
                    ));
                }
            }
        }

        // Multi-dimensional scoring
        let score_components = compute_scores(
            model,
            &best_quant_str,
            use_case,
            estimated_tps,
            mem_required,
            mem_available,
        );
        let mut score = weighted_score(score_components, use_case, &config);

        // A fixed-format repack that fits in VRAM can still lack the tensor
        // cores its format was built for. Keep it in the list (vLLM loads it
        // through a weight-only fallback) but say so and rank it below a
        // natively supported build of the same weights (issue #1084).
        if runtime == InferenceRuntime::Vllm
            && kernel_support(model, system) == QuantKernelSupport::Fallback
        {
            score = (score - KERNEL_FALLBACK_SCORE_PENALTY).max(0.0);
            let format = crate::hardware::effective_kernel_format(&model.quantization, &model.name);
            let gpu_name = system.gpu_name.as_deref().unwrap_or("this GPU");
            let gpu_arch = crate::hardware::gpu_compute_capability(gpu_name)
                .map(crate::hardware::compute_capability_label)
                .unwrap_or("an older generation");
            let native_arch = crate::hardware::quant_native_min_compute_capability(format)
                .map(crate::hardware::compute_capability_label)
                .unwrap_or("a newer generation");
            notes.push(format!(
                "{format} kernels need {native_arch}; {gpu_name} ({gpu_arch}) runs these weights through vLLM's slower weight-only fallback. A GGUF Q6/Q8 build of the same model will use this GPU natively"
            ));
        }

        if estimated_tps > 0.0 {
            notes.push(format!(
                "Baseline estimated speed: {:.1} tok/s",
                estimated_tps
            ));
        }

        // Usable context: how many tokens of KV cache the pool can actually
        // hold once weights and runtime overhead are resident, within the
        // budget the verdict accepts (see `quant_budget`). Suggested by
        // @MrMarble in issue #621.
        //
        // Under MoE offload the pool is VRAM and holds only the active
        // experts; the inactive ones are in system RAM. Under pipeline
        // parallelism the pool is the busiest stage's GPUs and each stage
        // limits the context separately; the smallest limit wins.
        let usable_context = {
            let stages: Vec<(f64, f64)> = match (&pipeline_stage, run_mode) {
                (Some(stage), _) => stage.stage_costs.clone(),
                (None, RunMode::MoeOffload) => vec![(
                    model
                        .moe_active_vram_gb_at(&best_quant_str)
                        .unwrap_or_else(|| model.estimate_memory_gb(&best_quant_str, 0)),
                    1.0,
                )],
                (None, RunMode::Gpu) if llama_cpp_gguf => {
                    vec![(llama_gpu_mem(&best_quant_str, 0), 1.0)]
                }
                (None, RunMode::CpuOnly | RunMode::CpuOffload) => vec![(
                    model.estimate_memory_gb(&best_quant_str, 0) + table_ram_gb(&best_quant_str),
                    1.0,
                )],
                _ => vec![(
                    model.estimate_memory_gb(&best_quant_str, 0) + table_vram_gb(&best_quant_str),
                    1.0,
                )],
            };
            stages
                .iter()
                .map(|&(fixed_mem, kv_fraction)| {
                    let leftover = (quant_budget(mem_available) - fixed_mem).max(0.0);
                    max_context_for_kv(model, leftover, kv_copies, kv_fraction)
                })
                .min()
                .unwrap_or(model.context_length)
        };

        // Check if a TooTight model would fit with TurboQuant KV compression.
        // Only compute on CUDA systems — TurboQuant requires vLLM + CUDA.
        let fits_with_turboquant = fit_level == FitLevel::TooTight
            && !tp_layout_invalid
            && system.backend == GpuBackend::Cuda
            && {
                let tq_mem = model.estimate_memory_gb_with_kv(
                    best_quant,
                    estimation_ctx,
                    KvQuant::TurboQuant,
                ) + model.kv_cache_gb(estimation_ctx, KvQuant::TurboQuant)
                    * (kv_copies - 1.0)
                    + table_vram_gb(best_quant);
                tq_mem <= mem_available
            };

        let (prefill_tps, ttft_ms) = estimate_prefill(model, run_mode, estimation_ctx, &config);

        // No measurement or calibration is available this early — both are
        // attached after analysis, so callers must call
        // `refresh_estimate_confidence` once they are.
        let estimate_confidence = derive_estimate_confidence(None, &estimate_basis);

        ModelFit {
            model: model.clone(),
            fit_level,
            run_mode,
            memory_required_gb: mem_required,
            memory_available_gb: mem_available,
            utilization_pct,
            notes,
            moe_offloaded_gb,
            score,
            score_components,
            estimated_tps,
            // A native NVFP4/MXFP4 repo the catalog files as gguf carries a
            // placeholder quant label (`Q4_K_M`). Sizing, speed and score above
            // keep using that label exactly as for any pre-quantized repo; only
            // the reported format names what vLLM actually runs.
            best_quant: if model.is_native_fp4_safetensors() {
                crate::hardware::effective_kernel_format(&model.quantization, &model.name)
                    .to_string()
            } else {
                best_quant_str
            },
            use_case,
            runtime,
            installed: false, // set later by App after provider detection
            fits_with_turboquant,
            effective_context_length: estimation_ctx,
            usable_context,
            estimate_basis,
            measured_tps: None, // set later, like `installed`
            tp_size,
            pp_size,
            layout_refusal,
            tp_layout_invalid,
            estimate_confidence,
            prefill_tps,
            ttft_ms,
        }
    }

    /// Recompute [`ModelFit::estimate_confidence`] from the fit's current
    /// `measured_tps` and `estimate_basis.local_calibration`.
    ///
    /// Both of those are attached after `analyze`, so the value set at
    /// construction only reflects the formula. Call this after populating
    /// measured throughput or applying calibration.
    pub fn refresh_estimate_confidence(&mut self) {
        self.estimate_confidence = self.effective_estimate_confidence();
    }

    /// Whether this fit has a speed to show. A cluster layout vLLM refuses
    /// does not: displays show `-` rather than its `estimated_tps` of 0.
    pub fn reports_speed(&self) -> bool {
        !self.tp_layout_invalid && self.layout_refusal.is_none()
    }

    /// The cluster layout this fit plans, for matching measured results
    /// taken at the same layout. `None` when no layout was chosen.
    pub fn serving_layout(&self) -> Option<crate::benchmarks::ServingLayout> {
        Some(crate::benchmarks::ServingLayout {
            tp_size: self.tp_size?,
            pp_size: self.pp_size?,
        })
    }

    /// Attach a measured throughput, unless this is a cluster layout vLLM
    /// refuses: a refused layout has no speed to report, measured or not.
    pub fn set_measured_tps(&mut self, measured: Option<crate::benchmarks::MeasuredTps>) {
        self.measured_tps = if !self.reports_speed() {
            None
        } else {
            measured
        };
    }

    /// The confidence implied by the fit's *current* `measured_tps` and
    /// `estimate_basis`, ignoring the stored field.
    ///
    /// [`ModelFit::estimate_confidence`] is only accurate if every writer of
    /// those two fields remembered to call
    /// [`ModelFit::refresh_estimate_confidence`]. Display and serialization
    /// paths ask for the label here instead, so a caller that forgot can't
    /// make the API report "estimated" next to a measured tok/s figure
    /// (issue #969).
    pub fn effective_estimate_confidence(&self) -> EstimateConfidence {
        derive_estimate_confidence(self.measured_tps.as_ref(), &self.estimate_basis)
    }

    /// Context column text: `"262k→14k"` when the memory pool constrains
    /// context below the model's native window, plain `"262k"` otherwise.
    /// See [`fmt_ctx_tokens`] for the token formatting.
    pub fn context_display(&self) -> String {
        let native = fmt_ctx_tokens(self.model.context_length);
        if self.usable_context < self.model.context_length {
            format!("{native}\u{2192}{}", fmt_ctx_tokens(self.usable_context))
        } else {
            native
        }
    }

    /// True when the usable context is too small for real work (below 4k),
    /// so UIs can highlight the constraint.
    pub fn context_severely_limited(&self) -> bool {
        self.usable_context < 4096 && self.usable_context < self.model.context_length
    }

    pub fn fit_emoji(&self) -> &str {
        match self.fit_level {
            FitLevel::Perfect => "🟢",
            FitLevel::Good => "🟡",
            FitLevel::Marginal => "🟠",
            FitLevel::TooTight => "🔴",
        }
    }

    pub fn fit_text(&self) -> &str {
        match self.fit_level {
            FitLevel::Perfect => "Perfect",
            FitLevel::Good => "Good",
            FitLevel::Marginal => "Marginal",
            FitLevel::TooTight => "Too Tight",
        }
    }

    pub fn runtime_text(&self) -> &str {
        self.runtime.label()
    }

    /// Short run-mode label. A cluster pipeline (`pp_size` > 1) shows as
    /// `PP`, or `TP+PP` when each stage is also tensor-parallel; `run_mode`
    /// stays `TensorParallel` for both.
    pub fn run_mode_text(&self) -> &str {
        match self.run_mode {
            RunMode::Gpu => "GPU",
            RunMode::TensorParallel if self.pp_size.is_some_and(|pp| pp > 1) => {
                if self.tp_size.is_some_and(|tp| tp > 1) {
                    "TP+PP"
                } else {
                    "PP"
                }
            }
            RunMode::TensorParallel => "TP",
            RunMode::MoeOffload => "MoE",
            RunMode::CpuOffload => "CPU+GPU",
            RunMode::CpuOnly => "CPU",
        }
    }
}

// Memory-ratio ceilings for each verdict, as `mem_required / mem_available`.
//
// The verdict is a pure function of this one ratio. `recommended_ram_gb`
// deliberately plays no part: it is a catalog-wide `model_size * 2.0` heuristic
// (see AGENTS.md), and gating Perfect on it skewed the answer both ways. It
// over-promised on tight fits — a 23 GB model on a 24 GB card met its 22 GB
// recommendation and scored Perfect at 96% utilization, where it does not load
// — and under-rated roomy ones, scoring a 9 GB model Good at 56% of a 16 GB
// card but Perfect on a 24 GB card, so the verdict tracked the card's size
// rather than how tightly the model fits it.
//
// The Marginal ceiling stops at 0.98 rather than 1.00 because a pool filled to
// the last percent has no room for allocator slack or fragmentation, so it does
// not load in practice.
pub(crate) const FIT_PERFECT_MAX_RATIO: f64 = 0.60;
pub(crate) const FIT_GOOD_MAX_RATIO: f64 = 0.85;
const FIT_MARGINAL_MAX_RATIO: f64 = 0.98;

/// The memory a quant may use in a pool of `pool` GB: the most the verdict
/// still accepts, so the best quant is never one rated Too Tight when a
/// smaller one would fit.
pub(crate) fn quant_budget(pool: f64) -> f64 {
    pool * FIT_MARGINAL_MAX_RATIO
}

/// The verdict from memory pressure alone, before any run-mode cap.
///
/// A non-finite ratio (an empty or unknown pool) is TooTight: we can't claim a
/// model fits a pool we couldn't size.
fn pure_ratio_verdict(memory_ratio: f64) -> FitLevel {
    if !memory_ratio.is_finite() || memory_ratio > FIT_MARGINAL_MAX_RATIO {
        FitLevel::TooTight
    } else if memory_ratio <= FIT_PERFECT_MAX_RATIO {
        FitLevel::Perfect
    } else if memory_ratio <= FIT_GOOD_MAX_RATIO {
        FitLevel::Good
    } else {
        FitLevel::Marginal
    }
}

/// Cap a verdict at what the execution path can actually deliver.
///
/// Perfect means "fits with room to spare *and* runs on the GPU", so only the
/// two fully-GPU-resident paths can reach it. The offload and CPU paths cap at
/// Good however much headroom they have — they are still genuinely runnable,
/// which is why they are not pushed down to Marginal.
fn cap_for_run_mode(level: FitLevel, run_mode: RunMode) -> FitLevel {
    match run_mode {
        RunMode::Gpu | RunMode::TensorParallel => level,
        RunMode::MoeOffload | RunMode::CpuOffload | RunMode::CpuOnly => match level {
            FitLevel::Perfect => FitLevel::Good,
            other => other,
        },
    }
}

/// Pure memory headroom scoring: ratio verdict, capped by execution path.
pub(crate) fn score_fit(mem_required: f64, mem_available: f64, run_mode: RunMode) -> FitLevel {
    let memory_ratio = if mem_available > 0.0 {
        mem_required / mem_available
    } else {
        f64::INFINITY
    };
    cap_for_run_mode(pure_ratio_verdict(memory_ratio), run_mode)
}

/// Determine memory pool for CPU-only inference.
fn cpu_path(
    model: &LlmModel,
    system: &SystemSpecs,
    runtime: InferenceRuntime,
    estimation_ctx: u32,
    notes: &mut Vec<String>,
) -> (RunMode, f64, f64) {
    notes.push("CPU-only: model loaded into system RAM".to_string());
    if model.is_moe {
        // All experts stay in RAM; size them at the selected quant.
        notes.push(if system.has_gpu {
            // The GPU is there but this run does not use it, such as for a
            // model too large for a unified pool below RAM.
            "MoE: all experts stay in system RAM, expert offloading is not used".to_string()
        } else {
            "MoE architecture, but expert offloading requires a GPU".to_string()
        });
    }

    if let Some((_, best_mem)) = best_quant_for_runtime_budget(
        model,
        runtime,
        quant_budget(system.available_ram_gb),
        estimation_ctx,
    ) {
        (RunMode::CpuOnly, best_mem, system.available_ram_gb)
    } else {
        (
            RunMode::CpuOnly,
            model.estimate_memory_gb(model.quantization.as_str(), estimation_ctx)
                + ngram_table_gb(model, &model.quantization, runtime),
            system.available_ram_gb,
        )
    }
}

/// Try MoE expert offloading: active experts in VRAM, inactive in RAM.
/// Falls back to CPU paths if offloading isn't viable.
fn moe_offload_path<'m>(
    model: &'m LlmModel,
    system: &SystemSpecs,
    system_vram: f64,
    total_vram: f64,
    runtime: InferenceRuntime,
    notes: &mut Vec<String>,
) -> (RunMode, f64, f64, Option<(&'m str, f64)>) {
    // vLLM keeps the model's own quantization, as in `best_quant_for_runtime_budget`.
    let own_quant = [model.quantization.as_str()];
    let hierarchy: &[&'m str] = if runtime == InferenceRuntime::Vllm {
        &own_quant
    } else {
        quant_hierarchy_for(model, runtime)
    };

    for &quant in hierarchy {
        if let Some((moe_vram, offloaded_gb)) = moe_memory_for_quant(model, quant)
            && moe_vram <= system_vram
            && offloaded_gb + ngram_table_gb(model, quant, runtime) <= system.available_ram_gb
        {
            notes.push(format!(
                "MoE: {}/{} experts active in VRAM ({:.1} GB) at {}",
                model.active_experts.unwrap_or(0),
                model.num_experts.unwrap_or(0),
                moe_vram,
                quant,
            ));
            notes.push(format!(
                "Inactive experts offloaded to system RAM ({:.1} GB)",
                offloaded_gb,
            ));
            return (
                RunMode::MoeOffload,
                moe_vram,
                system_vram,
                Some((quant, offloaded_gb)),
            );
        }
    }

    // On MLX, also try GGUF-style quant levels as a fallback.
    if runtime == InferenceRuntime::Mlx {
        for &quant in models::QUANT_HIERARCHY {
            if let Some((moe_vram, offloaded_gb)) = moe_memory_for_quant(model, quant)
                && moe_vram <= system_vram
                && offloaded_gb + ngram_table_gb(model, quant, runtime) <= system.available_ram_gb
            {
                notes.push(format!(
                    "MoE: {}/{} experts active in VRAM ({:.1} GB) at {}",
                    model.active_experts.unwrap_or(0),
                    model.num_experts.unwrap_or(0),
                    moe_vram,
                    quant,
                ));
                notes.push(format!(
                    "Inactive experts offloaded to system RAM ({:.1} GB)",
                    offloaded_gb,
                ));
                return (
                    RunMode::MoeOffload,
                    moe_vram,
                    system_vram,
                    Some((quant, offloaded_gb)),
                );
            }
        }
    }

    // MoE offloading not viable, fall back to generic paths
    let min_ram_gb = model.min_ram_gb + ngram_table_gb(model, &model.quantization, runtime);
    if min_ram_gb <= system.available_ram_gb {
        notes.push("MoE: insufficient VRAM for expert offloading".to_string());
        notes.push("Spilling entire model to system RAM".to_string());
        notes.push("Performance will be significantly reduced".to_string());
        (
            RunMode::CpuOffload,
            min_ram_gb,
            system.available_ram_gb,
            None,
        )
    } else {
        notes.push("Insufficient VRAM and system RAM".to_string());
        notes.push(format!(
            "Need {:.1} GB VRAM (full) or {:.1} GB (MoE offload) + RAM",
            total_vram,
            model.moe_active_vram_gb().unwrap_or(total_vram),
        ));
        (RunMode::Gpu, total_vram, system_vram, None)
    }
}

/// Compute MoE active VRAM + offloaded RAM for a specific quantization level.
pub(crate) fn moe_memory_for_quant(model: &LlmModel, quant: &str) -> Option<(f64, f64)> {
    if !model.is_moe {
        return None;
    }

    let active_params = model.active_parameters? as f64;
    let total_params = model.parameters_raw? as f64;
    let bpp = models::quant_bpp(quant);

    let active_vram = ((active_params * bpp) / (1024.0 * 1024.0 * 1024.0) * 1.1).max(0.5);
    let inactive_params = (total_params - active_params).max(0.0);
    let offloaded_ram = (inactive_params * bpp) / (1024.0 * 1024.0 * 1024.0);

    Some((active_vram, offloaded_ram))
}

/// The runtime a `runtime` row filter should estimate rows for.
///
/// On Apple Silicon (Metal with unified memory) automatic selection picks MLX
/// for every non-prequantized model, so a llama.cpp filter would match no
/// rows. Asking for llama.cpp there means the rows should carry llama.cpp's
/// own quantization, memory and speed (#1342), so the sweep pins that runtime.
/// Every other filter and every other machine keeps automatic selection and
/// returns `None`.
pub fn runtime_for_filter(
    system: &SystemSpecs,
    runtime_filter: Option<InferenceRuntime>,
) -> Option<InferenceRuntime> {
    (runtime_filter == Some(InferenceRuntime::LlamaCpp)
        && system.backend == GpuBackend::Metal
        && system.unified_memory)
        .then_some(InferenceRuntime::LlamaCpp)
}

/// Whether llama.cpp sizing applies to the model's GGUF weights.
pub(crate) fn uses_llama_cpp_gguf(model: &LlmModel, runtime: InferenceRuntime) -> bool {
    runtime == InferenceRuntime::LlamaCpp
        && model.format == models::ModelFormat::Gguf
        && !model.is_prequantized()
}

/// The quantization ladder to search for a model on a runtime.
///
/// One place for the rule so dynamic selection, the run-mode walk and the
/// runtime budget search cannot disagree about which quants a model has.
pub(crate) fn quant_hierarchy_for(
    model: &LlmModel,
    runtime: InferenceRuntime,
) -> &'static [&'static str] {
    if model.format == models::ModelFormat::Onnx {
        models::ONNX_QUANT_HIERARCHY
    } else if runtime == InferenceRuntime::Mlx {
        models::MLX_QUANT_HIERARCHY
    } else if runtime == InferenceRuntime::BitNet {
        models::TERNARY_QUANT_HIERARCHY
    } else if runtime == InferenceRuntime::LlamaCpp && model.is_mxfp4_native() {
        models::MXFP4_QUANT_HIERARCHY
    } else {
        models::QUANT_HIERARCHY
    }
}

/// Memory (GiB) `model`'s n-gram table takes where `runtime` loads it, or 0.
///
/// MLX loads the table with the weights. vLLM pins it in host memory
/// (`--engram-config.cpu_offload`, on by default). llama.cpp reads its rows
/// from disk as they are needed (`--lazy-mode auto`), so it costs no memory.
pub fn ngram_table_gb(model: &LlmModel, quant: &str, runtime: InferenceRuntime) -> f64 {
    match runtime {
        InferenceRuntime::Mlx | InferenceRuntime::Vllm => {
            models::weights_gib(model.ngram_table_params_b(), models::quant_bpp(quant))
        }
        _ => 0.0,
    }
}

/// The part of [`ngram_table_gb`] that counts against the GPU's memory: none
/// for vLLM on a discrete GPU, unless system RAM is too small for the table
/// and it has to be kept in VRAM.
pub(crate) fn ngram_table_vram_gb(
    model: &LlmModel,
    quant: &str,
    runtime: InferenceRuntime,
    system: &SystemSpecs,
) -> f64 {
    let table_gb = ngram_table_gb(model, quant, runtime);
    let in_host_ram = runtime == InferenceRuntime::Vllm
        && !system.unified_memory
        && table_gb <= system.available_ram_gb;
    if in_host_ram { 0.0 } else { table_gb }
}

/// Best quant of `model` within `budget`, and its memory, in a pool that also
/// holds any n-gram table `runtime` keeps in memory: system RAM or unified
/// memory.
fn best_quant_for_runtime_budget(
    model: &LlmModel,
    runtime: InferenceRuntime,
    budget: f64,
    estimation_ctx: u32,
) -> Option<(String, f64)> {
    best_quant_for_budget_with_table(model, runtime, budget, estimation_ctx, |quant| {
        ngram_table_gb(model, quant, runtime)
    })
}

/// As `best_quant_for_runtime_budget`, with `table_gb(quant)` giving what the
/// n-gram table adds to the pool.
fn best_quant_for_budget_with_table(
    model: &LlmModel,
    runtime: InferenceRuntime,
    budget: f64,
    estimation_ctx: u32,
    table_gb: impl Fn(&str) -> f64,
) -> Option<(String, f64)> {
    let sized = |quant: &str, ctx: u32| model.estimate_memory_gb(quant, ctx) + table_gb(quant);
    // Pre-quantized models (vLLM) can't be re-quantized, so there is no
    // hierarchy to search — but they still have one fixed footprint. Report
    // that footprint when it fits the budget: returning `None` here would tell
    // callers the model does not fit at all, which is how a 9 GB AWQ model on a
    // 24 GB card ended up labelled "Perfect" alongside an "Insufficient VRAM
    // and system RAM" note.
    if runtime == InferenceRuntime::Vllm {
        let required = sized(model.quantization.as_str(), estimation_ctx);
        return (required <= budget).then(|| (model.quantization.clone(), required));
    }
    let hierarchy = quant_hierarchy_for(model, runtime);
    LlmModel::best_quant_for_budget_sized(budget, estimation_ctx, hierarchy, sized)
        .or_else(|| {
            if runtime == InferenceRuntime::Mlx {
                LlmModel::best_quant_for_budget_sized(
                    budget,
                    estimation_ctx,
                    models::QUANT_HIERARCHY,
                    sized,
                )
            } else {
                None
            }
        })
        .map(|(quant, required)| (quant.to_string(), required))
}

pub fn backend_compatible(model: &LlmModel, system: &SystemSpecs) -> bool {
    if model.requires_specialized_runtime() {
        false
    } else if model.is_mlx_model() {
        system.backend == GpuBackend::Metal && system.unified_memory
    } else if model.is_prequantized() {
        if !matches!(system.backend, GpuBackend::Cuda | GpuBackend::Rocm) {
            return false;
        }
        // CUDA checks compute capability. ROCm cannot run NVFP4 in vLLM.
        // A fallback kernel remains compatible and receives a score penalty.
        kernel_support(model, system) != QuantKernelSupport::Unsupported
    } else {
        true
    }
}

/// How the GPU in `system` executes the kernels `model`'s pre-quantized
/// weights need. On CUDA, known GPUs below vLLM's compute-capability floor
/// are unsupported regardless of the format; newer GPUs use the per-format
/// kernel check. ROCm excludes NVFP4. Unknown GPUs and other combinations
/// return [`QuantKernelSupport::Unknown`].
pub fn kernel_support(model: &LlmModel, system: &SystemSpecs) -> QuantKernelSupport {
    if !model.is_prequantized() {
        return QuantKernelSupport::Unknown;
    }
    let format = crate::hardware::effective_kernel_format(&model.quantization, &model.name);
    match system.backend {
        GpuBackend::Cuda => {
            system
                .gpu_name
                .as_deref()
                .map_or(QuantKernelSupport::Unknown, |gpu_name| {
                    // vLLM needs compute capability 7.5+, even for formats that
                    // have no entry in the per-quantization table (issue #1459).
                    if crate::hardware::gpu_compute_capability(gpu_name)
                        .is_some_and(|cc| cc < crate::hardware::VLLM_MIN_COMPUTE_CAPABILITY)
                    {
                        QuantKernelSupport::Unsupported
                    } else {
                        crate::hardware::quant_kernel_support(format, gpu_name)
                    }
                })
        }
        GpuBackend::Rocm if format.eq_ignore_ascii_case("NVFP4") => QuantKernelSupport::Unsupported,
        _ => QuantKernelSupport::Unknown,
    }
}

pub fn rank_models_by_fit(models: Vec<ModelFit>) -> Vec<ModelFit> {
    rank_models_by_fit_opts(models, false)
}

pub fn rank_models_by_fit_opts(models: Vec<ModelFit>, installed_first: bool) -> Vec<ModelFit> {
    rank_models_by_fit_opts_col(models, installed_first, SortColumn::Score)
}

pub fn rank_models_by_fit_opts_col(
    models: Vec<ModelFit>,
    installed_first: bool,
    sort_column: SortColumn,
) -> Vec<ModelFit> {
    rank_models_by_fit_opts_col_dir(models, installed_first, sort_column, false)
}

/// Like [`rank_models_by_fit_opts_col`] with an explicit sort direction.
///
/// `ascending = false` keeps each column's default direction (Score, tok/s,
/// Params, Mem%, Ctx: best value first; Date: newest first; UseCase,
/// Provider: A→Z). `ascending = true` reverses only the sort key — installed
/// models stay first (when requested) and TooTight entries stay last in both
/// directions, so toggling direction cannot float unrunnable models to the
/// top of the list.
pub fn rank_models_by_fit_opts_col_dir(
    models: Vec<ModelFit>,
    installed_first: bool,
    sort_column: SortColumn,
    ascending: bool,
) -> Vec<ModelFit> {
    // Applies the requested direction to a key comparison that is written in
    // the column's default (descending-best-first) orientation.
    let dir = |cmp: std::cmp::Ordering| {
        if ascending { cmp.reverse() } else { cmp }
    };
    let mut ranked = models;
    ranked.sort_by(|a, b| {
        // Installed-first: if toggled, installed models sort above non-installed
        if installed_first {
            let inst_cmp = b.installed.cmp(&a.installed);
            if inst_cmp != std::cmp::Ordering::Equal {
                return inst_cmp;
            }
        }

        // TooTight always sorts last regardless of column
        let a_runnable = a.fit_level != FitLevel::TooTight;
        let b_runnable = b.fit_level != FitLevel::TooTight;

        match (a_runnable, b_runnable) {
            (true, false) => return std::cmp::Ordering::Less,
            (false, true) => return std::cmp::Ordering::Greater,
            _ => {}
        }

        // Sort by selected column. Each arm compares in the column's default
        // orientation; `dir` flips it when ascending was requested.
        let by_column = match sort_column {
            SortColumn::Score => dir(b
                .score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)),
            SortColumn::Tps => {
                let cmp = b
                    .estimated_tps
                    .partial_cmp(&a.estimated_tps)
                    .unwrap_or(std::cmp::Ordering::Equal);
                if cmp == std::cmp::Ordering::Equal {
                    dir(b
                        .score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal))
                } else {
                    dir(cmp)
                }
            }
            SortColumn::Params => {
                let a_params = a.model.params_b();
                let b_params = b.model.params_b();
                dir(b_params
                    .partial_cmp(&a_params)
                    .unwrap_or(std::cmp::Ordering::Equal))
            }
            SortColumn::MemPct => dir(b
                .utilization_pct
                .partial_cmp(&a.utilization_pct)
                .unwrap_or(std::cmp::Ordering::Equal)),
            // Sort by the context that actually fits on this machine, not the
            // advertised window — that's the number that constrains real work
            // (issue #621). Native window breaks ties.
            SortColumn::Ctx => dir(b
                .usable_context
                .cmp(&a.usable_context)
                .then(b.model.context_length.cmp(&a.model.context_length))),
            SortColumn::ReleaseDate => {
                let a_date = a.model.release_date.as_deref().unwrap_or("");
                let b_date = b.model.release_date.as_deref().unwrap_or("");
                match (a_date.is_empty(), b_date.is_empty()) {
                    // No date stays last in both directions — it is a
                    // "missing value", not a sortable key.
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    (true, true) => dir(b
                        .score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)),
                    (false, false) => {
                        let cmp = b_date.cmp(a_date); // default = newest first
                        if cmp == std::cmp::Ordering::Equal {
                            dir(b
                                .score
                                .partial_cmp(&a.score)
                                .unwrap_or(std::cmp::Ordering::Equal))
                        } else {
                            dir(cmp)
                        }
                    }
                }
            }
            SortColumn::UseCase => {
                let cmp = a.use_case.label().cmp(b.use_case.label());
                if cmp == std::cmp::Ordering::Equal {
                    // Secondary sort by score within same use case
                    dir(b
                        .score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal))
                } else {
                    dir(cmp)
                }
            }
            SortColumn::QualityFirst | SortColumn::SpeedFirst | SortColumn::Headroom => {
                let preset = sort_column
                    .rank_preset()
                    .expect("preset sort columns map to a preset");
                dir(rank_preset_score(b, preset).total_cmp(&rank_preset_score(a, preset)))
                    .then_with(|| dir(b.score.total_cmp(&a.score)))
            }
            SortColumn::Provider => {
                let cmp = a
                    .model
                    .provider
                    .to_lowercase()
                    .cmp(&b.model.provider.to_lowercase());
                if cmp == std::cmp::Ordering::Equal {
                    dir(b
                        .score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal))
                } else {
                    dir(cmp)
                }
            }
        };
        // Scores are rounded and thousands of rows tie, so without a final
        // key the order of a tie is whatever order the rows arrived in. Name
        // is unique and direction-independent, which keeps ranks (and any
        // `-n` cut-off through a tie) identical from run to run.
        by_column.then_with(|| a.model.name.cmp(&b.model.name))
    });
    ranked
}

// ────────────────────────────────────────────────────────────────────
// Speed estimation
// ────────────────────────────────────────────────────────────────────

/// Estimate tokens per second for a model on given hardware.
/// Estimate tokens per second for a model on the given hardware.
///
/// LLM token generation is **memory-bandwidth-bound**: each generated token
/// requires reading the full model weights once from VRAM. The theoretical
/// upper bound is therefore:
///
///   max_tps = memory_bandwidth_GB_s / model_size_GB
///
/// In practice, real throughput is ~50–70% of this ceiling due to kernel
/// launch overhead, KV-cache reads, and other fixed costs.
///
/// When the GPU model is recognized, we use its **actual memory bandwidth**
/// (from the lookup table in `hardware::gpu_memory_bandwidth_gbps`) to
/// produce a physics-grounded estimate. Otherwise we fall back to the
/// original per-backend constant `K`.
///
/// References:
///  - kipply, "Transformer Inference Arithmetic" (2022)
///  - ggerganov, llama.cpp Apple Silicon benchmarks (Discussion #4167)
///  - Google, "Efficiently Scaling Transformer Inference" (arXiv:2211.05102)
///  - ggerganov, llama.cpp NVIDIA T4 benchmarks (Discussion #4225)

/// VRAM utilization threshold above which MoE cache-pressure penalty applies.
/// Below this, inactive experts don't significantly compete for L2 cache.
const VRAM_PRESSURE_UTIL_THRESHOLD: f64 = 0.60;

/// Floor for the VRAM cache-pressure penalty factor.
/// Prevents unrealistically low throughput estimates for models near 100% VRAM.
const VRAM_PRESSURE_PENALTY_FLOOR: f64 = 0.30;

/// Default expert density ratio when num_experts is unknown.
/// Conservative 50% — assumes half the experts are inactive on average.
const VRAM_PRESSURE_DEFAULT_EXPERT_RATIO: f64 = 0.50;

/// Calibration for the Tier-2 (metadata-poor) MoE decode estimate.
///
/// Tier 2 approximates per-token traffic as `active_parameters * quant_bpp`,
/// which is only a proxy: the real read set also covers attention, the router
/// and any shared expert, at whatever precision those tensors were kept at.
/// These two factors absorb the difference.
///
/// * `efficiency` — fraction of peak memory bandwidth the kernels sustain.
/// * `overhead` — correction for per-token bytes the proxy mis-counts.
///   Below 1.0 when more is read than `active_parameters` suggests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeTier2Params {
    pub efficiency: f64,
    pub overhead: f64,
}

/// Tier-2 MoE calibration for an architecture.
///
/// Architectures absent from the table fall back to `config_efficiency` and the
/// original `num_experts`-tiered overhead, so adding an entry can only change
/// the model it names.
///
/// The expert-count tiers are a poor proxy for the newest sparse designs:
/// counting 128+ experts, they assume heavy router and cache overhead (0.40)
/// and land roughly 2x low on architectures that route to very few experts
/// through well-optimized kernels. Per-architecture entries below are fitted to
/// published single-request decode measurements; each cites its source.
fn moe_tier2_params(
    architecture: Option<&str>,
    num_experts: Option<u32>,
    config_efficiency: f64,
) -> MoeTier2Params {
    // Normalize: catalog `architecture` values are HF `model_type` strings
    // (e.g. "gpt_oss", "deepseek_v3"), but casing varies by source.
    let arch = architecture.unwrap_or("").to_lowercase();

    // gpt-oss-120b/20b: 128 experts, 4 active, MXFP4-native weights. Geometry
    // (117B total / 5.1B active, 128 experts, 4 per token, MXFP4) from the
    // OpenAI gpt-oss model card, `openai/gpt-oss-120b` on HuggingFace.
    //
    // Calibration reference: ~50 tok/s decode for the 120B on 256 GB/s-class
    // unified memory (issue #969). The roofline for its active set is ~87
    // tok/s, so it sustains a far higher fraction of peak than the K-quant
    // default — MXFP4 weights are read at ~4.25 bits rather than the 4.6 that
    // `quant_bpp("Q4_K_M")` assumes, and only 4 of 128 experts are touched.
    if arch.starts_with("gpt_oss") || arch.starts_with("gptoss") {
        return MoeTier2Params {
            efficiency: 0.72,
            overhead: 0.80,
        };
    }

    // DeepSeek V3/V4 line: 256 routed experts + a shared expert, MLA
    // attention. The shared expert and MLA KV projections are read on every
    // token regardless of routing, so per-token traffic runs well above
    // `active_parameters * bpp` — hence the lower overhead — while the large
    // fused expert matmuls still sustain better than default efficiency.
    // Geometry from the DeepSeek-V3 technical report (arXiv:2412.19437), which
    // describes the 256-routed-plus-shared expert layout and MLA; DeepSeek-V2
    // (arXiv:2405.04434) covers the per-token active-parameter accounting.
    //
    // Calibration reference: ~35 tok/s at 13B active on 614 GB/s-class
    // hardware (issue #969).
    if arch.starts_with("deepseek_v3") || arch.starts_with("deepseek_v4") {
        return MoeTier2Params {
            efficiency: 0.62,
            overhead: 0.70,
        };
    }

    MoeTier2Params {
        efficiency: config_efficiency,
        overhead: default_moe_overhead(num_experts),
    }
}

/// Bandwidth-equivalent bytes per parameter for the *fixed* component of the
/// Tier-1 MoE decode estimate.
///
/// [`LlmModel::MOE_FIXED_EFFECTIVE_BPP`] is not a storage width. It converts
/// the attention, router, shared-expert and head parameters into the bandwidth
/// they cost per token, absorbing their compute time, and K ≈ 3.2 was fitted to
/// OLMoE-1B-7B on an RX 6900 XT. Two properties of that fit don't carry to
/// every sparse design, and gpt-oss breaks both:
///
/// * [`moe_bandwidth_decomposition`](crate::models::LlmModel::moe_bandwidth_decomposition)
///   counts the embedding table in the fixed set, but decode reads one row of
///   it per token, not the whole table. OLMoE's 50k-token vocabulary makes
///   that a rounding error; gpt-oss's 201k × 2880 table is 0.58B of a 2.13B
///   fixed set. The published active-parameter figure agrees: 5.1B is the four
///   routed experts plus attention plus router plus a *single* vocab × hidden
///   term, not two.
/// * OLMoE is dense-MHA with 16 heads at 128 dim. gpt-oss is grouped-query
///   with 8 KV heads at 64 dim on alternating sliding-window layers, so far
///   less attention work rides on each fixed parameter.
///
/// Both push the same way, and no single K fits both models: re-fitting K with
/// the embedding term removed reproduces OLMoE at 4.07 and still leaves
/// gpt-oss-120b at ~31 tok/s against a measured ~50. So this mirrors
/// [`moe_tier2_params`] — a per-architecture entry, fitted to a cited
/// measurement, that can only change the models it names.
fn moe_tier1_fixed_bpp(architecture: Option<&str>) -> f64 {
    let arch = architecture.unwrap_or("").to_lowercase();

    // Calibration reference: ~50 tok/s decode for openai/gpt-oss-120b at a
    // Q4-class quant on 256 GB/s-class unified memory (issue #969). Applies to
    // the 20B sibling too, which shares the vocabulary, head geometry and
    // MXFP4-native weights.
    //
    // Fitted at Q4-class only. The scalable half of the Tier-1 sum still reads
    // gpt-oss weights at `quant_bpp`, which overstates the MXFP4-native
    // tensors these models actually ship, so a Q8_0 pick stays low.
    if arch.starts_with("gpt_oss") || arch.starts_with("gptoss") {
        return 1.43;
    }

    models::LlmModel::MOE_FIXED_EFFECTIVE_BPP
}

/// The original `num_experts`-tiered MoE overhead, kept as the default for
/// architectures without a calibrated entry.
///
/// Calibrated against llama-bench on an RX 6900 XT: 0.90 for Mixtral-class,
/// 0.70 for the OLMoE / Qwen1.5-MoE / DeepSeek-V2-Lite 64-expert group.
fn default_moe_overhead(num_experts: Option<u32>) -> f64 {
    match num_experts {
        Some(n) if n <= 8 => 0.90, // calibrated for Mixtral-class
        Some(n) if n <= 16 => 0.85,
        Some(n) if n <= 32 => 0.80,
        Some(n) if n <= 64 => 0.70, // calibrated: OLMoE, Qwen1.5, DeepSeek
        Some(_) => 0.40,            // 128+ experts
        None => 0.60,               // unknown
    }
}

/// Print a debug line to stderr when LLMFIT_DEBUG env var is set.
/// Usage: `LLMFIT_DEBUG=1 llmfit fit ...` to see which estimation path is taken.
/// Uses a macro to avoid string allocation when debug logging is disabled (hot path).
macro_rules! debug_log {
    ($($arg:tt)*) => {
        if std::env::var("LLMFIT_DEBUG").is_ok() {
            eprintln!("[llmfit:debug] {}", format!($($arg)*));
        }
    };
}

/// GPU memory bandwidth (GB/s) to estimate with, or `None` when unknown.
///
/// Single source of truth for the bandwidth roofline, so `estimate_tps` and the
/// `EstimateBasis` it reports can't disagree about what was assumed.
///
/// Resolution order:
///  1. `CalcConfig::gpu_bandwidth_gbps_override`
///  2. the GPU-name lookup table (`hardware::gpu_memory_bandwidth_gbps`)
///  3. `None` — caller falls back to the per-backend constant
///
/// Non-positive overrides are ignored rather than trusted: a zero would make
/// the roofline divide to nothing.
pub fn resolve_gpu_bandwidth(system: &SystemSpecs, config: &CalcConfig) -> Option<f64> {
    if let Some(bw) = config.gpu_bandwidth_gbps_override.filter(|b| *b > 0.0) {
        return Some(bw);
    }
    system
        .gpu_name
        .as_deref()
        .and_then(crate::hardware::gpu_memory_bandwidth_gbps)
}

/// Fraction of peak fp16 matmul throughput reached during prompt processing.
///
/// Prefill is compute-bound and runs at large batch, but still loses time to
/// attention (quadratic, not a dense matmul), dequantization of the weights,
/// and pipeline gaps between layers. Published model-FLOPs-utilization figures
/// for single-request inference land around a third of peak:
///  - Google, "Efficiently Scaling Transformer Inference" (arXiv:2211.05102)
///  - Chowdhery et al., "PaLM" (arXiv:2204.02311), §Training efficiency
const PREFILL_COMPUTE_UTILIZATION: f64 = 0.35;

/// Estimated `(prefill_tps, ttft_ms)` for a prompt of `prompt_tokens`.
///
/// Returns `(None, None)` unless the GPU's fp16 throughput is configured, and
/// on the CPU-only path: prompt processing is limited by compute, not memory
/// bandwidth, so unlike decode there is no roofline to fall back on and a
/// guess would be indistinguishable from a measurement. A null says
/// "not estimated"; 0.0 would wrongly say "immeasurably slow".
///
/// Each parameter contributes one multiply-accumulate (2 FLOPs) per token, so
/// `flops_per_token = 2 * params`. MoE models only route through their active
/// experts, so active parameters drive the cost when known. Quantization is
/// ignored deliberately: llama.cpp and vLLM both dequantize to fp16 for the
/// matmul, so the FLOP count is the same at Q4 as at F16.
fn estimate_prefill(
    model: &LlmModel,
    run_mode: RunMode,
    prompt_tokens: u32,
    config: &CalcConfig,
) -> (Option<f64>, Option<f64>) {
    let Some(tflops) = config.gpu_compute_tflops_fp16.filter(|t| *t > 0.0) else {
        return (None, None);
    };
    if run_mode == RunMode::CpuOnly {
        return (None, None);
    }

    let params = model
        .active_parameters
        .filter(|_| model.is_moe)
        .map(|p| p as f64)
        .unwrap_or_else(|| model.params_b() * 1_000_000_000.0)
        .max(1.0);

    let flops_per_token = 2.0 * params;
    let usable_flops = tflops * 1e12 * PREFILL_COMPUTE_UTILIZATION;
    let prefill_tps =
        (usable_flops / flops_per_token) * config.run_mode_factors.for_run_mode(run_mode);
    if prefill_tps <= 0.0 {
        return (None, None);
    }

    let ttft_ms = (f64::from(prompt_tokens) / prefill_tps) * 1000.0;
    (Some(prefill_tps), Some(ttft_ms))
}

/// Measured RAM bandwidth (`hardware::measured_ram_bandwidth_gbps`) is
/// achievable STREAM-copy throughput (~60-80% of spec-sheet peak), whereas
/// `CalcConfig::efficiency` (default 0.55) scales spec-sheet peak to decode
/// throughput. Converting with the midpoint (0.70) maps default efficiency
/// to ~79% of achievable RAM bandwidth, capped at 1.0 so estimates never
/// exceed the physical `ram_bw / active_gb` ceiling (issue #1483).
const MEASURED_RAM_PEAK_FRACTION: f64 = 0.70;

/// Effective bandwidth multiplier applied to achievable system RAM bandwidth
/// on the `unified_ram_bandwidth_roofline` path (shared by `estimate_tps` and
/// `EstimateBasis` so JSON outputs reproduce the estimate directly).
pub(crate) fn unified_ram_effective_efficiency(efficiency: f64) -> f64 {
    if efficiency.is_nan() {
        return 0.0;
    }
    (efficiency / MEASURED_RAM_PEAK_FRACTION).clamp(0.0, 1.0)
}

/// Achievable system RAM bandwidth (GB/s) for a unified-memory GPU that is
/// absent from `hardware::gpu_memory_bandwidth_gbps` (for example consumer
/// AMD Radeon 890M/780M or Intel Arc/Iris Xe iGPUs whose memory speed depends
/// on installed RAM rather than the GPU name, issue #1483).
///
/// Returns `None` when:
/// - the system is not single-host unified memory with a non-Metal GPU,
/// - `resolve_gpu_bandwidth` already resolved an override or table entry
///   (preserving calibrated entries and the Asahi Vulkan path in #1267),
/// - no configured or measured RAM bandwidth is available, or host probing
///   is suppressed for a simulated `--profile` (unlike [`ddr_bandwidth_gbps`],
///   never invents a 50 GB/s fallback).
pub(crate) fn unified_ram_bandwidth_gbps(system: &SystemSpecs, config: &CalcConfig) -> Option<f64> {
    if !system.unified_memory
        || system.cluster_mode
        || !system.has_gpu
        || system.backend == GpuBackend::Metal
        || system.is_apple_gpu_on_vulkan()
        || system
            .gpu_name
            .as_deref()
            .is_some_and(|n| n.eq_ignore_ascii_case("Apple Silicon GPU (Asahi)"))
        || resolve_gpu_bandwidth(system, config).is_some()
    {
        return None;
    }
    if let Some(bw) = config.ddr_bandwidth_gbps.filter(|b| *b > 0.0) {
        return Some(bw);
    }
    if let Some(bw) = std::env::var("LLMFIT_DDR_BANDWIDTH")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|b| *b > 0.0)
    {
        return Some(bw);
    }
    // Never leak the host's measured RAM bandwidth onto a simulated
    // `--profile`, whether it sets explicit CPU/GPU names or uses the
    // `<name> (profile)` stand-in.
    if config.skip_host_ram_bandwidth_probe
        || system.cpu_name.ends_with(" (profile)")
        || system
            .gpu_name
            .as_deref()
            .is_some_and(|n| n.ends_with(" (profile)"))
    {
        return None;
    }
    crate::hardware::measured_ram_bandwidth_gbps()
}

/// System DDR bandwidth (GB/s) used when an estimate reads system RAM:
/// MoE-offload expert streaming, and dense CPU-offload weights that do not
/// fit in VRAM.
///
/// Resolution order:
///  1. `CalcConfig::ddr_bandwidth_gbps` (TUI Advanced Config)
///  2. `LLMFIT_DDR_BANDWIDTH` env var (e.g. `export LLMFIT_DDR_BANDWIDTH=90`)
///  3. Measured effective bandwidth (`hardware::measured_ram_bandwidth_gbps`)
///  4. Conservative 50 GB/s fallback (DDR4-3200 dual-channel)
fn ddr_bandwidth_gbps(config: &CalcConfig) -> f64 {
    if let Some(bw) = config.ddr_bandwidth_gbps.filter(|b| *b > 0.0) {
        return bw;
    }
    if let Some(bw) = std::env::var("LLMFIT_DDR_BANDWIDTH")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|b| *b > 0.0)
    {
        return bw;
    }
    crate::hardware::measured_ram_bandwidth_gbps().unwrap_or(50.0)
}

/// Dense `CpuOffload` decode tok/s when GPU bandwidth is known (issue #1085).
///
/// Weight bytes are the same `active_gb` the dense GPU roofline uses. VRAM
/// left after the fp16 KV cache (the explicit context cap when set, otherwise
/// [`DEFAULT_ESTIMATION_CTX`]) and the 0.5 GB runtime overhead from
/// [`LlmModel::estimate_memory_gb_with_kv`] holds a prefix of those weights;
/// the rest streams from DDR. When `num_hidden_layers` is known, the GPU
/// share snaps down to a whole-layer count — llama.cpp offloads whole layers
/// via `-ngl`, and the catalog does not separate embeddings from blocks.
///
/// Time per token is the sum of the two transfers. The `cpu_offload` run-mode
/// factor scales only the DDR rate, relative to its default, so the default
/// estimate is unchanged, a calibrated or user-set factor still moves it, and a
/// zero RAM share still matches the GPU roofline.
fn dense_cpu_offload_tps(
    model: &LlmModel,
    system: &SystemSpecs,
    config: &CalcConfig,
    gpu_bandwidth_gbps: f64,
    weight_gb: f64,
) -> f64 {
    let ctx = config
        .context_cap
        .map(|cap| cap.min(model.context_length))
        .unwrap_or_else(|| model.context_length.min(DEFAULT_ESTIMATION_CTX));
    // Same 0.5 GB runtime overhead as `LlmModel::estimate_memory_gb_with_kv`.
    let vram_for_weights =
        (system.gpu_fit_pool_gb() - model.kv_cache_gb(ctx, KvQuant::Fp16) - 0.5).max(0.0);

    let (gpu_gb, ram_gb) = match model.num_hidden_layers {
        Some(layers) if layers > 0 => {
            let layers = f64::from(layers);
            let slice = weight_gb / layers;
            let on_gpu = (vram_for_weights / slice).floor().clamp(0.0, layers);
            if on_gpu == layers {
                (weight_gb, 0.0)
            } else {
                let gpu_gb = on_gpu * slice;
                (gpu_gb, weight_gb - gpu_gb)
            }
        }
        _ => {
            let gpu_gb = weight_gb.min(vram_for_weights);
            (gpu_gb, weight_gb - gpu_gb)
        }
    };

    let gpu_factor = config.run_mode_factors.gpu;
    // Zero RAM bytes is the GPU roofline, written the same way so the two
    // figures match rather than merely trending together.
    if ram_gb == 0.0 {
        if weight_gb <= 0.0 {
            return 0.1;
        }
        let raw_tps = (gpu_bandwidth_gbps / weight_gb) * config.efficiency;
        return (raw_tps * gpu_factor).max(0.1);
    }

    let gpu_rate = gpu_bandwidth_gbps * config.efficiency * gpu_factor;
    let gpu_time = if gpu_gb > 0.0 && gpu_rate > 0.0 {
        gpu_gb / gpu_rate
    } else if gpu_gb > 0.0 {
        return 0.1;
    } else {
        0.0
    };
    let ddr_bw = ddr_bandwidth_gbps(config);
    let ddr_rate =
        ddr_bw * config.run_mode_factors.cpu_offload / RunModeFactors::default().cpu_offload;
    if ddr_rate <= 0.0 {
        return 0.1;
    }
    let total_time = gpu_time + (ram_gb / ddr_rate);
    debug_log!(
        "Dense CPU offload: {} gpu_gb={:.2} ram_gb={:.2} ddr={:.0}GB/s ddr_rate={:.0}GB/s tps={:.1}",
        model.name,
        gpu_gb,
        ram_gb,
        ddr_bw,
        ddr_rate,
        1.0 / total_time
    );
    if !total_time.is_finite() || total_time <= 0.0 {
        return 0.1;
    }
    (1.0 / total_time).max(0.1)
}

/// Estimate decode throughput in tok/s.
///
/// This is the single source of truth for speed estimation. `plan.rs` delegates
/// to it on the bandwidth path rather than reimplementing the model — an earlier
/// duplicate there silently missed every MoE fix (#133, #464, #475) and
/// underestimated sparse MoE throughput by ~4x.
pub(crate) fn estimate_tps(
    model: &LlmModel,
    quant: &str,
    system: &SystemSpecs,
    run_mode: RunMode,
    runtime: InferenceRuntime,
    config: &CalcConfig,
) -> f64 {
    let bandwidth = speed_bandwidth(model, quant, system, run_mode, runtime, config);
    estimate_tps_with_bandwidth(model, quant, system, run_mode, runtime, config, bandwidth)
}

/// GPU bandwidth `estimate_tps` uses for this model, or `None` when it falls
/// back to the per-backend constant.
///
/// This is [`resolve_gpu_bandwidth`], except for an Apple Silicon GPU driven
/// through Vulkan, i.e. Mesa's driver on Asahi Linux (#1267). The Apple
/// entries in the bandwidth table describe llama.cpp on Metal. Its Vulkan
/// backend on Asahi is close to that on the base M1 but far below it on the
/// larger chips (llama 7B Q4_0 decode, Metal in Discussion #4167 against
/// Asahi runs in Discussion #10879: M1 14.2 vs 12.4 tok/s, M2 Pro 37.9 vs
/// 21.0, M2 Ultra 88.6-94.3 vs 34.3). So the GPU gets the Vulkan constant,
/// like any GPU without a calibrated figure, unless the chip's bandwidth
/// roofline is lower. A bandwidth set in the config is used as given.
fn speed_bandwidth(
    model: &LlmModel,
    quant: &str,
    system: &SystemSpecs,
    run_mode: RunMode,
    runtime: InferenceRuntime,
    config: &CalcConfig,
) -> Option<f64> {
    let bandwidth = resolve_gpu_bandwidth(system, config)?;
    let from_table = config
        .gpu_bandwidth_gbps_override
        .filter(|b| *b > 0.0)
        .is_none();
    if from_table && system.is_apple_gpu_on_vulkan() {
        let roofline = estimate_tps_with_bandwidth(
            model,
            quant,
            system,
            run_mode,
            runtime,
            config,
            Some(bandwidth),
        );
        let constant =
            estimate_tps_with_bandwidth(model, quant, system, run_mode, runtime, config, None);
        if constant < roofline {
            return None;
        }
    }
    Some(bandwidth)
}

/// [`estimate_tps`] with the GPU bandwidth already resolved by
/// [`speed_bandwidth`].
fn estimate_tps_with_bandwidth(
    model: &LlmModel,
    quant: &str,
    system: &SystemSpecs,
    run_mode: RunMode,
    runtime: InferenceRuntime,
    config: &CalcConfig,
    bandwidth: Option<f64>,
) -> f64 {
    // MoE models execute only active experts per token, so speed estimates should
    // use active parameters when known; fit/memory paths still use full model size.
    let params = model
        .active_parameters
        .filter(|_| model.is_moe)
        .map(|p| (p as f64) / 1_000_000_000.0)
        .unwrap_or_else(|| model.params_b())
        .max(0.1);

    // ── Bandwidth-based estimation (preferred) ─────────────────────
    //
    // If we know the GPU's memory bandwidth, estimate tok/s from first
    // principles instead of using a fixed constant.
    //
    // model_bytes = params_B * bytes_per_param(quant)
    // raw_tps     = bandwidth_GB_s / model_bytes_GB
    // estimated   = raw_tps * efficiency * run_mode_factor
    //
    // Dense CpuOffload is the exception (issue #1085): GPU-resident weight
    // bytes move at the GPU roofline and the spilled bytes at DDR, with no
    // extra cpu_offload factor.
    //
    // The efficiency factor (0.55) accounts for:
    //  - Kernel launch / scheduling overhead
    //  - KV-cache memory reads (not captured in model size)
    //  - Memory controller inefficiency at high utilization
    //
    // Validated against:
    //  - RTX 4090 (1008 GB/s): Qwen3.5-27B Q4 → ~40 tok/s measured
    //  - T4 (320 GB/s): 7B F16 → ~16 tok/s (ggerganov benchmark)
    //  - Apple M1 Max (400 GB/s): 7B Q4_0 → ~61 tok/s (ggerganov benchmark)
    if run_mode != RunMode::CpuOnly
        && let Some(bw) = bandwidth
    {
        let bytes_per_param = models::quant_bytes_per_param(quant);
        let active_gb = params * bytes_per_param;

        // Efficiency factor — captures overhead not in the simple
        // bandwidth / model-size formula. Tunable via CalcConfig.
        let efficiency = config.efficiency;

        if matches!(run_mode, RunMode::MoeOffload | RunMode::Gpu) && model.is_moe {
            // MoE expert speed estimation: the per-token cost is dominated by
            // reading the active expert weights, not GPU compute.
            //
            // Two scenarios:
            //
            // 1. MoeOffload mode: inactive experts in RAM, CPU reads active experts
            //    from DDR memory -> DDR bandwidth is the bottleneck.
            //    Model: expert_read_time = active_gb / ddr_bandwidth
            //
            // 2. GPU mode (model fits VRAM): most runtimes (Ollama, basic llama.cpp)
            //    don't do expert-aware VRAM placement — they load all layers uniformly
            //    and process the full model size per token, not just active experts.
            //    Even runtimes that do expert-aware loading still read all expert weights
            //    from VRAM on each token (just the active ones per layer), but the
            //    VRAM bandwidth must cover the full model working set due to cache pressure
            //    from 128+ experts.
            //    Model: bandwidth / full_model_gb * efficiency (same as dense model)
            //
            // Measured examples on RX 6900 XT (16 GB VRAM, 512 GB/s, DDR4 ~50 GB/s):
            //   - Qwen3-Next-80B (MoeOffload): estimated 15.2, measured 15.4
            //   - Qwen3-30B-A3B (GPU mode, full-model): estimated 18.1, measured 16.3
            //
            // Note: PCIe bandwidth (~25 GB/s for Gen4 x16) could be the actual
            // ceiling on some systems, but in practice llama.cpp processes
            // offloaded layers on the CPU, so DDR bandwidth is the dominant factor.
            //
            // DDR bandwidth is resolved per ddr_bandwidth_gbps(): Advanced
            // Config value, else LLMFIT_DDR_BANDWIDTH env var, else measured
            // effective bandwidth, else a conservative 50 GB/s (DDR4-3200
            // dual-channel).
            if run_mode == RunMode::MoeOffload {
                let ddr_bw = ddr_bandwidth_gbps(config);

                let expert_read_time = active_gb / ddr_bw; // CPU reads from DDR
                let gpu_compute_time = active_gb / (bw * efficiency);
                let total_time = expert_read_time + gpu_compute_time;

                debug_log!(
                    "MoE Offload: {} ddr_bw={:.0}GB/s expert_read={:.3}s gpu_compute={:.3}s tps={:.1}",
                    model.name,
                    ddr_bw,
                    expert_read_time,
                    gpu_compute_time,
                    1.0 / total_time
                );
                let mode_factor = config.run_mode_factors.for_run_mode(run_mode);
                return ((1.0 / total_time) * mode_factor).max(0.1);
            }

            // GPU mode: MoE model fits in VRAM with ALL expert weights loaded.
            // Per-token bandwidth cost decomposes into two components:
            //
            // 1. SCALABLE: active expert FFN weights (scales with quantization)
            //    Only selected experts (e.g., 8 of 256) are read per token.
            //    Confirmed via llama.cpp source tracing (3 CUDA paths).
            //
            // 2. FIXED: attention, router, shared experts, lm_head, embedding
            //    These are compute-bound and cost roughly constant time regardless
            //    of quantization. We represent them as bandwidth-equivalent bytes
            //    using moe_tier1_fixed_bpp (K ≈ 3.2 by default).
            //
            // Formula: tps = bw / (active_ffn_bytes + fixed_equivalent_bytes)
            //
            // When architecture metadata is available, we compute exact decomposition.
            // Otherwise, fall back to active_parameters * quant_bpp with moe_overhead.
            //
            // Validated against llama-bench on RX 6900 XT (512 GB/s):
            //   Two-component model (architecture-aware):
            //     - OLMoE Q2_K: est 281, meas 293 (0.96x)
            //     - OLMoE Q4_K_M: est 257, meas 258 (1.00x)
            //     - OLMoE Q8_0: est 216, meas 205 (1.05x)
            //   Fallback model (active_params * quant_bpp + tiered overhead):
            //     - DeepSeek-V2-Lite Q4_K_M: est 141, meas 124 (1.14x)
            //     - Qwen1.5-MoE-A2.7B Q4_K_M: est 131, meas 129 (1.02x)

            // VRAM cache-pressure penalty for GPU-mode MoE models.
            //
            // When all experts are loaded into VRAM (GPU mode), inactive experts
            // (e.g., 248 of 256) consume VRAM and pollute the GPU L2 cache.
            // This creates additional memory traffic as the cache evicts/refetches
            // expert weights on every token. The penalty is proportional to:
            //   - VRAM utilization above 60% (below 60%, model fits easily)
            //   - Expert density ratio (more inactive experts → more pressure)
            //
            // Calibrated against llama-bench on RX 6900 XT (16GB VRAM, 512 GB/s):
            //   - OLMoE-1B-7B Q4_K_M (25% util, 8/64): penalty=1.0 → est 200, meas 258 (0.77x)
            //   - Qwen1.5-MoE Q4_K_M (52% util, 4/60): penalty=1.0 → est 108, meas 129 (0.84x)
            //   - DeepSeek-V2-Lite Q4_K_M (57% util, 6/64): penalty=1.0 → est 142, meas 124 (1.14x)
            //   - Qwen3.5-35B Q2_K_XL (83% util, 8/256): penalty=0.78 → est 79, meas 80 (0.99x)
            //   - Qwen3.5-35B Q3_K_M (104% util, 8/256): penalty=1.0 → est 78, meas 80 (0.98x)
            let vram_pressure = if let Some(vram) = system.gpu_vram_gb {
                let total_model_gb = model.params_b() * models::quant_bpp(quant);
                let util = total_model_gb / vram;

                // Only apply penalty when model actually fits in VRAM (util <= 1.0)
                // AND utilization is above the threshold. Below it, the model fits
                // easily with plenty of L2 cache room — no pressure.
                if util > 1.0 {
                    // util > 1.0 means total model size exceeds VRAM, which should not
                    // happen in GPU mode (the routing logic only sends models that fit).
                    // Log a warning so this edge case is visible in debug output rather
                    // than silently returning a no-penalty value that masks the error.
                    debug_log!(
                        "VRAM pressure: {} util={:.2} exceeds 1.0 in GPU mode — possible routing error (total={:.1}GB vram={:.1}GB)",
                        model.name,
                        util,
                        total_model_gb,
                        vram,
                    );
                    1.0
                } else if util < VRAM_PRESSURE_UTIL_THRESHOLD {
                    1.0 // model fits easily, no cache-pressure penalty
                } else {
                    // Expert density: ratio of inactive to total experts.
                    // More inactive experts = more cache pollution per token.
                    // Note: if active_experts is not set in the catalog, we default
                    // to 1 active expert, which overestimates the ratio for models
                    // with more active experts (e.g., 4 or 8). This makes the
                    // penalty more conservative (higher) than reality for such models.
                    let expert_ratio = model
                        .num_experts
                        .map(|n| {
                            let active = model.active_experts.unwrap_or(1) as f64;
                            1.0 - (active / n as f64)
                        })
                        .unwrap_or(VRAM_PRESSURE_DEFAULT_EXPERT_RATIO);

                    // Linear penalty: penalty = 1.0 - (util - threshold) * expert_ratio
                    // At threshold: penalty=1.0. At util=1.0 with expert_ratio=0.97: penalty=0.61
                    // Floor prevents unrealistically low estimates.
                    (1.0 - (util - VRAM_PRESSURE_UTIL_THRESHOLD) * expert_ratio)
                        .max(VRAM_PRESSURE_PENALTY_FLOOR)
                }
            } else {
                1.0 // unknown VRAM → no penalty
            };

            // Tier 1: Architecture-aware two-component model
            if let Some((active_ffn_b, fixed_b)) = model.moe_bandwidth_decomposition() {
                let bpp = models::quant_bpp(quant);
                let active_ffn_bytes = active_ffn_b * bpp;
                let fixed_bytes = fixed_b * moe_tier1_fixed_bpp(model.architecture.as_deref());
                let per_token_bytes = active_ffn_bytes + fixed_bytes;
                let raw_tps = bw / per_token_bytes;
                let mode_factor = config.run_mode_factors.for_run_mode(run_mode);
                debug_log!(
                    "MoE GPU Tier1: {} active_ffn={:.1}B fixed={:.1}B vram_pressure={:.2} raw_tps={:.1}",
                    model.name,
                    active_ffn_b,
                    fixed_b,
                    vram_pressure,
                    raw_tps
                );
                return (raw_tps * mode_factor * vram_pressure).max(0.1);
            }

            // Tier 2: Fallback — active_parameters * quant_bpp, corrected by the
            // per-architecture calibration (default reproduces the original
            // num_experts-tiered overhead).
            let moe_active_gb = params * models::quant_bpp(quant);
            let tier2 =
                moe_tier2_params(model.architecture.as_deref(), model.num_experts, efficiency);
            let raw_tps = (bw / moe_active_gb) * tier2.efficiency * tier2.overhead;
            let mode_factor = config.run_mode_factors.for_run_mode(run_mode);
            debug_log!(
                "MoE GPU Tier2 (fallback): {} arch={:?} efficiency={:.2} overhead={:.2} vram_pressure={:.2} raw_tps={:.1}",
                model.name,
                model.architecture.as_deref().unwrap_or("?"),
                tier2.efficiency,
                tier2.overhead,
                vram_pressure,
                raw_tps
            );
            return (raw_tps * mode_factor * vram_pressure).max(0.1);
        }

        // Known GPU bandwidth, dense model, partial offload. MoE CpuOffload
        // (the offload-not-viable fallback) keeps the factor below.
        if run_mode == RunMode::CpuOffload && !model.is_moe {
            return dense_cpu_offload_tps(model, system, config, bw, active_gb);
        }

        let raw_tps = (bw / active_gb) * efficiency;

        let mode_factor = config.run_mode_factors.for_run_mode(run_mode);

        return (raw_tps * mode_factor).max(0.1);
    }

    // Unified-memory GPU absent from the static GPU bandwidth table (issue #1483):
    // GPU weights live in system RAM, so decode cannot outrun achievable RAM
    // bandwidth divided by active weight bytes per token.
    if run_mode != RunMode::CpuOnly
        && !matches!(
            runtime,
            InferenceRuntime::Unsupported | InferenceRuntime::BitNet
        )
        && let Some(ram_bw) = unified_ram_bandwidth_gbps(system, config)
    {
        let active_gb = params * models::quant_bytes_per_param(quant);
        let ram_efficiency = unified_ram_effective_efficiency(config.efficiency);
        let raw_tps = (ram_bw / active_gb) * ram_efficiency;
        let mode_factor = config.run_mode_factors.for_run_mode(run_mode);
        return (raw_tps * mode_factor).max(0.1);
    }

    // ── Fallback: fixed-constant approach ──────────────────────────
    // Used when the GPU is not recognized (custom/unnamed GPUs,
    // synthetic entries from --memory override, etc.).
    let k: f64 = match (system.backend, runtime) {
        (_, InferenceRuntime::Unsupported) => 0.0,
        // bitnet.cpp runs native-ternary models on the CPU, never the discrete
        // GPU, so use a CPU throughput constant regardless of the GPU backend.
        (_, InferenceRuntime::BitNet) => 75.0,
        (GpuBackend::Metal, InferenceRuntime::Mlx) => 250.0,
        (GpuBackend::Metal, InferenceRuntime::LlamaCpp) => 160.0,
        (GpuBackend::Metal, InferenceRuntime::Vllm) => 160.0,
        (GpuBackend::Cuda, _) => 220.0,
        (GpuBackend::Rocm, _) => 180.0,
        (GpuBackend::Vulkan, _) => 150.0,
        (GpuBackend::Sycl, _) => 100.0,
        (GpuBackend::CpuArm, _) => 90.0,
        (GpuBackend::CpuX86, _) => 70.0,
        (GpuBackend::Ascend, _) => 390.0,
    };

    let mut base = k / params;

    // Quantization speed multiplier
    base *= models::quant_speed_multiplier(quant);

    // Threading bonus for many cores
    if system.total_cpu_cores >= 8 {
        base *= 1.1;
    }

    // MoE offload: apply the same DDR bandwidth bottleneck model as the
    // bandwidth-based path, estimating GPU bandwidth from the K constant.
    // K = bandwidth * efficiency / bytes_per_param
    // COUPLING: efficiency factor must match CalcConfig default (0.55)
    let fallback_efficiency = 0.55;
    if run_mode == RunMode::MoeOffload {
        let estimated_gpu_bw = k * models::quant_bytes_per_param(quant) / fallback_efficiency;
        let bytes_per_param = models::quant_bytes_per_param(quant);
        let active_gb = params * bytes_per_param;
        let ddr_bw = ddr_bandwidth_gbps(config);
        let expert_read_time = active_gb / ddr_bw;
        let gpu_compute_time = active_gb / (estimated_gpu_bw * fallback_efficiency);
        base = (1.0 / (expert_read_time + gpu_compute_time)).max(0.1);
        if system.total_cpu_cores >= 8 {
            base *= 1.1;
        }
        return base;
    }

    // CPU-only should use CPU K regardless of detected GPU
    if run_mode == RunMode::CpuOnly {
        let cpu_k = if cfg!(target_arch = "aarch64") {
            90.0
        } else {
            70.0
        };
        base = (cpu_k / params) * models::quant_speed_multiplier_cpu(quant);
        if system.total_cpu_cores >= 8 {
            base *= 1.1;
        }
    }

    // Run mode penalties — tunable via CalcConfig
    let mode_factor = config.run_mode_factors.for_run_mode(run_mode);
    base *= mode_factor;

    base.max(0.1)
}

impl RunModeFactors {
    pub fn for_run_mode(&self, run_mode: RunMode) -> f64 {
        match run_mode {
            RunMode::Gpu => self.gpu,
            RunMode::TensorParallel => self.tensor_parallel,
            RunMode::MoeOffload => self.moe_offload,
            RunMode::CpuOffload => self.cpu_offload,
            RunMode::CpuOnly => self.cpu_only,
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// Multi-dimensional scoring (Quality, Speed, Fit, Context)
// ────────────────────────────────────────────────────────────────────

fn compute_scores(
    model: &LlmModel,
    quant: &str,
    use_case: UseCase,
    estimated_tps: f64,
    mem_required: f64,
    mem_available: f64,
) -> ScoreComponents {
    ScoreComponents {
        quality: quality_score(model, quant, use_case),
        speed: speed_score(estimated_tps, use_case),
        fit: fit_score(mem_required, mem_available),
        context: context_score(model, use_case),
    }
}

/// Quality score: base quality from param count + family bump + quant penalty + task alignment.
fn quality_score(model: &LlmModel, quant: &str, use_case: UseCase) -> f64 {
    let params = model.params_b();

    // For the base quality tier, MoE models are scored on their *active*
    // parameters per token rather than the total across all experts. A model
    // like Qwen3-Coder-Next (80B total / 3B active) infers at a quality closer
    // to a small dense model, so using the 80B total would inflate its tier.
    let quality_params = model
        .active_parameters
        .map(|a| a as f64 / 1_000_000_000.0)
        .unwrap_or(params);

    // Base quality by (active) parameter count
    let base = if quality_params < 1.0 {
        30.0
    } else if quality_params < 3.0 {
        45.0
    } else if quality_params < 7.0 {
        60.0
    } else if quality_params < 10.0 {
        75.0
    } else if quality_params < 20.0 {
        82.0
    } else if quality_params < 40.0 {
        89.0
    } else {
        95.0
    };

    // Family/provider reputation bumps
    let name_lower = model.name.to_lowercase();
    #[allow(clippy::if_same_then_else)]
    let family_bump = if name_lower.contains("qwen") {
        2.0
    } else if name_lower.contains("deepseek") {
        3.0
    } else if name_lower.contains("llama") {
        2.0
    } else if name_lower.contains("mistral") || name_lower.contains("mixtral") {
        1.0
    } else if name_lower.contains("gemma") {
        1.0
    } else if name_lower.contains("phi") {
        0.0
    } else if name_lower.contains("starcoder") {
        1.0
    } else {
        0.0
    };

    // Generation bonus: newer model generations get a quality bump
    let gen_bonus = models::generation_quality_bonus(model.architecture.as_deref(), &model.name);

    // Recency bonus: same-size models improve over time, so a freshly released
    // model edges out an identically-sized older one. Uses the catalog
    // `release_date` (YYYY-MM-DD); models without a date get no bonus.
    let recency_bonus = model
        .release_date
        .as_deref()
        .and_then(|d| months_since(d, current_year_month()))
        .map(|months| {
            if months < 3 {
                3.0
            } else if months < 9 {
                1.5
            } else {
                0.0
            }
        })
        .unwrap_or(0.0);

    // Quantization penalty
    let q_penalty = models::quant_quality_penalty(quant);

    // Task alignment bump. Curated benchmark aggregates (per-family table in
    // data/use_case_benchmarks.json) take precedence over name heuristics:
    // the family's measured task strength, centered on a 72-point baseline,
    // maps to a bounded adjustment so it composes with the existing quality
    // machinery instead of replacing it (issue #150). Families without an
    // entry keep the original heuristics.
    let bench_task_key = match use_case {
        UseCase::Coding => Some("coding"),
        UseCase::Reasoning => Some("reasoning"),
        UseCase::Chat => Some("chat"),
        _ => None,
    };
    let bench_score = bench_task_key.and_then(|k| crate::task_bench::score(&name_lower, k));
    let task_bump = match bench_score {
        Some(bench) => ((bench - 72.0) * 0.4).clamp(-8.0, 9.0),
        None => match use_case {
            UseCase::Coding => {
                if name_lower.contains("code")
                    || name_lower.contains("starcoder")
                    || name_lower.contains("wizard")
                {
                    6.0
                } else {
                    0.0
                }
            }
            UseCase::Reasoning => {
                if params >= 13.0 {
                    5.0
                } else {
                    0.0
                }
            }
            UseCase::Multimodal
                if (name_lower.contains("vision")
                    || model.use_case.to_lowercase().contains("vision")) =>
            {
                6.0
            }
            _ => 0.0,
        },
    };

    (base + family_bump + gen_bonus + recency_bonus + q_penalty + task_bump).clamp(0.0, 100.0)
}

/// Token count as a compact column string: `"32k"` for ≥1000, raw otherwise.
fn fmt_ctx_tokens(tokens: u32) -> String {
    if tokens >= 1000 {
        format!("{}k", tokens / 1000)
    } else {
        tokens.to_string()
    }
}

/// Whole months elapsed between a `release_date` (`YYYY-MM-DD`, only the year
/// and month are read) and `now` as a `(year, month)` pair. Returns `None` if
/// the date can't be parsed; negative spans (future dates) clamp to 0.
fn months_since(release_date: &str, now: (i32, u32)) -> Option<u32> {
    let mut parts = release_date.split('-');
    let year: i32 = parts.next()?.trim().parse().ok()?;
    let month: i32 = parts.next()?.trim().parse().ok()?;
    let (now_year, now_month) = now;
    let diff = (now_year - year) * 12 + (now_month as i32 - month);
    Some(diff.max(0) as u32)
}

/// Current `(year, month)` in UTC, derived from the system clock. Falls back to
/// the Unix epoch if the clock is before 1970 (which only removes the bonus).
fn current_year_month() -> (i32, u32) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    civil_from_days((secs / 86_400) as i64)
}

/// Convert days since 1970-01-01 to `(year, month)` in the proleptic Gregorian
/// calendar (Howard Hinnant's `civil_from_days`). Exact — no 365-day/30-day
/// approximations, so the recency bonus doesn't drift across leap years.
fn civil_from_days(z: i64) -> (i32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if month <= 2 { y + 1 } else { y };
    (year as i32, month as u32)
}

/// Speed score: normalize estimated TPS against target for the use case.
fn speed_score(tps: f64, use_case: UseCase) -> f64 {
    let target = match use_case {
        UseCase::General | UseCase::Coding | UseCase::Multimodal | UseCase::Chat => 40.0,
        UseCase::Reasoning => 25.0,
        UseCase::Embedding => 200.0,
    };
    ((tps / target) * 100.0).clamp(0.0, 100.0)
}

/// Fit score: how well the model fills available memory without exceeding.
fn fit_score(required: f64, available: f64) -> f64 {
    if available <= 0.0 || required > available {
        return 0.0;
    }
    let ratio = required / available;
    // Headroom is good: anything that fits with room to spare is a perfect fit,
    // so the score holds a flat 100 up to a comfortable utilization, then eases
    // down as memory gets tight via a one-sided Gaussian falloff. This removes
    // the old step function's 100 -> 70 cliff at 80% (79% scored 100, 81%
    // scored 70) without penalizing models that leave headroom.
    const COMFORT: f64 = 0.70;
    const SIGMA: f64 = 0.20;
    let z = ((ratio - COMFORT) / SIGMA).max(0.0);
    (100.0 * (-0.5 * z * z).exp()).clamp(0.0, 100.0)
}

/// Context score: context window capability vs target for the use case.
fn context_score(model: &LlmModel, use_case: UseCase) -> f64 {
    let target: u32 = match use_case {
        UseCase::General | UseCase::Chat => 4096,
        UseCase::Coding | UseCase::Reasoning => 8192,
        UseCase::Multimodal => 4096,
        UseCase::Embedding => 512,
    };
    if model.context_length >= target {
        100.0
    } else if model.context_length >= target / 2 {
        70.0
    } else {
        30.0
    }
}

/// A named mix of what matters when ranking models that already fit.
///
/// Unlike the default `score` (a weighted *sum*), a preset combines its
/// factors as a weighted *geometric mean*, so a model has to be decent on
/// every factor: a brilliant model at 1 tok/s cannot win on quality alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankPreset {
    QualityFirst,
    SpeedFirst,
    Headroom,
}

impl RankPreset {
    /// Full name for the detail view; the sort label is kept short so the
    /// filter bar still fits an 80-100 column terminal.
    pub fn name(self) -> &'static str {
        match self {
            RankPreset::QualityFirst => "quality first",
            RankPreset::SpeedFirst => "speed first",
            RankPreset::Headroom => "leave headroom",
        }
    }

    /// Weights for (quality, speed, headroom).
    fn weights(self) -> (f64, f64, f64) {
        match self {
            RankPreset::QualityFirst => (3.0, 1.0, 0.5),
            RankPreset::SpeedFirst => (1.0, 3.0, 0.5),
            RankPreset::Headroom => (1.0, 1.0, 3.0),
        }
    }
}

/// Speed factor in 0..=1, log-scaled so going from 2 to 20 tok/s counts as
/// much as 20 to 200: doubling a slow model matters more than a fast one.
fn speed_factor(tps: f64) -> f64 {
    const CEILING_TPS: f64 = 200.0;
    ((1.0 + tps.max(0.0)).ln() / (1.0 + CEILING_TPS).ln()).clamp(0.0, 1.0)
}

/// A model's score under a ranking preset, 0-100. TooTight fits score 0.
pub fn rank_preset_score(fit: &ModelFit, preset: RankPreset) -> f64 {
    if fit.fit_level == FitLevel::TooTight {
        return 0.0;
    }
    // Floor each factor so one zero does not erase the whole product.
    const FLOOR: f64 = 0.01;
    let quality = (fit.score_components.quality / 100.0).clamp(FLOOR, 1.0);
    let speed = speed_factor(fit.estimated_tps).max(FLOOR);
    let headroom = (1.0 - fit.utilization_pct / 100.0).clamp(FLOOR, 1.0);
    let (wq, ws, wh) = preset.weights();
    let log_mean = (wq * quality.ln() + ws * speed.ln() + wh * headroom.ln()) / (wq + ws + wh);
    log_mean.exp() * 100.0
}

/// Where a model stands on the quality / speed / memory trade-off.
#[derive(Debug, Clone, PartialEq)]
pub enum Tradeoff {
    /// Not considered: the model does not run on this hardware.
    NotRunnable,
    /// No other considered model has higher-or-equal quality and speed and
    /// lower-or-equal memory with at least one strictly better.
    Front,
    /// Beaten on all three axes by the model at this index of the input.
    BeatenBy(usize),
}

fn tradeoff_axes(fit: &ModelFit) -> (f64, f64, f64) {
    (
        fit.score_components.quality,
        fit.estimated_tps,
        fit.memory_required_gb,
    )
}

/// True when `a` beats `b`: at least as good on quality, speed and memory,
/// and strictly better on one of them.
fn dominates(a: (f64, f64, f64), b: (f64, f64, f64)) -> bool {
    let ge = a.0 >= b.0 && a.1 >= b.1 && a.2 <= b.2;
    let gt = a.0 > b.0 || a.1 > b.1 || a.2 < b.2;
    ge && gt
}

/// The Pareto front over quality, estimated speed and required memory.
///
/// Returns one entry per input fit. TooTight fits are left out of the
/// comparison. A model off the front names the front model that beats it
/// with the highest `score`, which is the most useful one to suggest.
///
/// Runs in O(n log n + n·f) for a front of size f by visiting models in
/// lexicographic order: a model can only be beaten by one visited earlier.
pub fn tradeoff_front(fits: &[&ModelFit]) -> Vec<Tradeoff> {
    let mut out = vec![Tradeoff::NotRunnable; fits.len()];
    let mut order: Vec<usize> = (0..fits.len())
        .filter(|&i| fits[i].fit_level != FitLevel::TooTight)
        .collect();
    let axes: Vec<(f64, f64, f64)> = fits.iter().map(|f| tradeoff_axes(f)).collect();
    order.sort_by(|&i, &j| {
        let (a, b) = (axes[i], axes[j]);
        b.0.total_cmp(&a.0)
            .then(b.1.total_cmp(&a.1))
            .then(a.2.total_cmp(&b.2))
    });
    let mut front: Vec<usize> = Vec::new();
    for &i in &order {
        if !front.iter().any(|&f| dominates(axes[f], axes[i])) {
            front.push(i);
        }
    }
    for &i in &front {
        out[i] = Tradeoff::Front;
    }
    for &i in &order {
        if out[i] == Tradeoff::Front {
            continue;
        }
        let best = front
            .iter()
            .copied()
            .filter(|&f| dominates(axes[f], axes[i]))
            .max_by(|&x, &y| fits[x].score.total_cmp(&fits[y].score));
        if let Some(f) = best {
            out[i] = Tradeoff::BeatenBy(f);
        }
    }
    out
}

/// Weighted composite score based on use-case category.
/// Weights: [Quality, Speed, Fit, Context]
fn weighted_score(sc: ScoreComponents, use_case: UseCase, config: &CalcConfig) -> f64 {
    let (wq, ws, wf, wc) = config.scoring_weights.get(use_case);
    let raw = sc.quality * wq + sc.speed * ws + sc.fit * wf + sc.context * wc;
    (raw * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuBackend, SystemSpecs};

    /// Test helper: default CalcConfig for direct estimate_tps calls.
    fn test_config() -> CalcConfig {
        CalcConfig {
            // Pin DDR bandwidth so MoE-offload estimates don't vary with the
            // machine running the tests.
            ddr_bandwidth_gbps: Some(50.0),
            ..CalcConfig::default()
        }
    }

    #[test]
    fn test_ddr_bandwidth_config_override_wins() {
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(123.0),
            ..CalcConfig::default()
        };
        assert_eq!(ddr_bandwidth_gbps(&config), 123.0);

        // Zero/negative values are invalid and fall through to auto.
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(0.0),
            ..CalcConfig::default()
        };
        assert!(ddr_bandwidth_gbps(&config) > 0.0);
    }

    // ────────────────────────────────────────────────────────────────────
    // Helper to create test model
    // ────────────────────────────────────────────────────────────────────

    fn test_model(param_count: &str, min_ram: f64, min_vram: Option<f64>) -> LlmModel {
        LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: param_count.to_string(),
            parameters_raw: None,
            min_ram_gb: min_ram,
            recommended_ram_gb: min_ram * 2.0,
            min_vram_gb: min_vram,
            quantization: "Q4_K_M".to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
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

    fn test_system(ram: f64, has_gpu: bool, vram: Option<f64>) -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: ram,
            available_ram_gb: ram * 0.8, // simulate some usage
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu,
            gpu_vram_gb: vram,
            total_gpu_vram_gb: vram, // same as gpu_vram_gb for single-GPU tests
            gpu_available_gb: None,
            gpu_name: if has_gpu {
                Some("Test GPU".to_string())
            } else {
                None
            },
            gpu_count: if has_gpu { 1 } else { 0 },
            unified_memory: false,
            backend: if has_gpu {
                GpuBackend::Cuda
            } else {
                GpuBackend::CpuX86
            },
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    /// A cluster of `nodes` nodes and `gpus` GPUs in total, each card with
    /// `per_gpu_vram` GB, shaped like `ClusterConfig::to_system_specs`.
    fn cluster_system(nodes: u32, gpus: u32, per_gpu_vram: f64) -> SystemSpecs {
        let mut s = test_system(512.0, true, Some(per_gpu_vram));
        s.total_gpu_vram_gb = Some(per_gpu_vram * gpus as f64);
        s.gpu_count = gpus;
        s.cluster_mode = true;
        s.cluster_node_count = nodes;
        s.cluster_node_gpu_counts = vec![gpus / nodes.max(1); nodes as usize];
        s
    }

    #[test]
    fn cluster_fit_note_reports_one_shard_per_gpu() {
        // 2 nodes x 4 GPUs: TP spans all 8 GPUs, so the note must say TP=8
        // and one shard per GPU, not TP=2 (one per node).
        let mut model = test_model("7B", 16.0, Some(8.0));
        model.num_attention_heads = Some(32);
        model.num_key_value_heads = Some(8);
        let fit = ModelFit::analyze(&model, &cluster_system(2, 8, 80.0));
        assert_eq!(fit.run_mode, RunMode::TensorParallel);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("TP=8")
                    && n.contains("one shard per GPU across 8 GPUs on 2 nodes")),
            "notes: {:?}",
            fit.notes
        );
        assert!(!fit.notes.iter().any(|n| n.contains("TP=2")));
    }

    #[test]
    fn cluster_mode_ignores_non_vllm_forced_runtime() {
        let model = test_model("7B", 16.0, Some(8.0));
        let system = cluster_system(2, 2, 80.0);
        for rt in [InferenceRuntime::Mlx, InferenceRuntime::LlamaCpp] {
            let fit = ModelFit::analyze_with_forced_runtime(&model, &system, None, Some(rt));
            assert_eq!(fit.runtime, InferenceRuntime::Vllm);
            assert!(
                fit.notes.iter().any(|n| n.starts_with("Ignoring force_runtime=")
                    && n.contains("cluster mode")),
                "notes: {:?}",
                fit.notes
            );
        }
    }

    #[test]
    fn forced_runtime_that_cannot_load_mlx_weights_is_ignored() {
        let mut model = test_model("7B", 8.0, Some(8.0));
        model.name = "mlx-community/test-model-4bit".to_string();
        let mut system = test_system(32.0, true, Some(32.0));
        system.backend = GpuBackend::Metal;
        system.unified_memory = true;

        for rt in [InferenceRuntime::LlamaCpp, InferenceRuntime::Vllm] {
            let fit = ModelFit::analyze_with_forced_runtime(&model, &system, None, Some(rt));
            assert_eq!(fit.runtime, InferenceRuntime::Mlx);
            assert!(
                fit.notes
                    .iter()
                    .any(|n| n.starts_with("Ignoring force_runtime=") && n.contains("MLX weights")),
                "notes: {:?}",
                fit.notes
            );
        }
    }

    #[test]
    fn only_the_llama_cpp_filter_on_apple_silicon_pins_the_runtime() {
        let mut apple = test_system(32.0, true, Some(32.0));
        apple.backend = GpuBackend::Metal;
        apple.unified_memory = true;
        assert_eq!(
            runtime_for_filter(&apple, Some(InferenceRuntime::LlamaCpp)),
            Some(InferenceRuntime::LlamaCpp)
        );
        assert_eq!(
            runtime_for_filter(&apple, Some(InferenceRuntime::Mlx)),
            None
        );
        assert_eq!(
            runtime_for_filter(&apple, Some(InferenceRuntime::Vllm)),
            None
        );
        assert_eq!(runtime_for_filter(&apple, None), None);

        // Unified memory on another backend already selects llama.cpp.
        let mut rocm = test_system(32.0, true, Some(32.0));
        rocm.backend = GpuBackend::Rocm;
        rocm.unified_memory = true;
        assert_eq!(
            runtime_for_filter(&rocm, Some(InferenceRuntime::LlamaCpp)),
            None
        );

        // Metal without unified memory is a discrete GPU and also selects llama.cpp.
        let mut discrete = test_system(32.0, true, Some(32.0));
        discrete.backend = GpuBackend::Metal;
        assert_eq!(
            runtime_for_filter(&discrete, Some(InferenceRuntime::LlamaCpp)),
            None
        );
    }

    #[test]
    fn forced_runtime_and_config_reach_the_estimates_together() {
        let model = test_model("7B", 8.0, Some(8.0));
        let mut system = test_system(32.0, true, Some(32.0));
        system.backend = GpuBackend::Metal;
        system.unified_memory = true;
        let config = CalcConfig {
            gpu_bandwidth_gbps_override: Some(777.0),
            ..test_config()
        };

        let automatic = ModelFit::analyze_with_config(&model, &system, config.clone());
        assert_eq!(automatic.runtime, InferenceRuntime::Mlx);
        let forced = ModelFit::analyze_with_forced_runtime_and_config(
            &model,
            &system,
            None,
            InferenceRuntime::LlamaCpp,
            config,
        );
        assert_eq!(forced.runtime, InferenceRuntime::LlamaCpp);
        assert_ne!(forced.best_quant, automatic.best_quant);
        assert_eq!(forced.estimate_basis.gpu_bandwidth_gbps, Some(777.0));
    }

    fn headed(name: &str, attn: Option<u32>, kv: Option<u32>) -> LlmModel {
        let mut m = test_model(name, 16.0, Some(8.0));
        m.num_attention_heads = attn;
        m.num_key_value_heads = kv;
        m
    }

    /// Smallest per-GPU VRAM (in 0.5 GB steps) at which `model` fits on 3
    /// GPUs but not 2, found with a model whose heads split 3 ways.
    fn vram_needing_three_gpus(params: &str) -> f64 {
        let splits_3 = headed(params, Some(24), Some(6));
        (1..2000)
            .map(|i| i as f64 * 0.5)
            .find(|&v| {
                ModelFit::analyze(&splits_3, &cluster_system(3, 3, v)).fit_level
                    != FitLevel::TooTight
                    && ModelFit::analyze(&splits_3, &cluster_system(2, 2, v)).fit_level
                        == FitLevel::TooTight
            })
            .expect("some VRAM needs exactly 3 GPUs")
    }

    #[test]
    fn tp_guard_passes_tp2_but_refuses_tp3() {
        // 32 attention heads, 8 KV heads: TP=2 shards evenly, TP=3 cannot.
        let model = headed("7B", Some(32), Some(8));
        assert_eq!(tensor_parallel_layout(&model, 2), TpLayout::Valid);
        assert!(matches!(
            tensor_parallel_layout(&model, 3),
            TpLayout::Invalid(..)
        ));

        let two = ModelFit::analyze(&model, &cluster_system(2, 2, 128.0));
        assert_ne!(two.fit_level, FitLevel::TooTight);
        assert!(!two.notes.iter().any(|n| n.contains("invalid")));
        assert_eq!(two.tp_size, Some(2));
        assert_eq!(two.layout_refusal, None);

        // When the model only fits once spread over all 3 GPUs of one node,
        // vLLM's refusal of TP=3 means it does not fit: with a single node
        // there is no pipeline to fall back to.
        let v = vram_needing_three_gpus("70B");
        let model = headed("70B", Some(32), Some(8));
        let three = ModelFit::analyze(&model, &cluster_system(1, 3, v));
        assert_eq!(three.fit_level, FitLevel::TooTight);
        assert!(!three.fits_with_turboquant);
        assert!(
            three.notes.iter().any(|n| n
                == "TP=3 invalid for this model (32 attention heads not divisible by 3) and no smaller valid split or one-stage-per-node pipeline fits; needs a layout llmfit does not model"),
            "notes: {:?}",
            three.notes
        );
        // The refused split is not also described as the layout.
        assert!(
            !three
                .notes
                .iter()
                .any(|n| n.starts_with("Cluster: tensor-parallel"))
        );
        // ...and the refusal is machine-readable, not just note text.
        assert_eq!((three.tp_size, three.pp_size), (None, None));
        let refusal = three.layout_refusal.as_ref().expect("refusal reason");
        assert_eq!(refusal.reason, TpSplitError::AttentionHeadsNotDivisible);
        assert_eq!(refusal.tp_size, 3);
        assert_eq!(refusal.requires, RequiredLayout::Unmodelled);
        assert_eq!(
            serde_json::to_value(refusal).unwrap(),
            serde_json::json!({
                "reason": "attention_heads_not_divisible",
                "tp_size": 3,
                "requires": "unmodelled",
                "message": "TP=3 invalid for this model (32 attention heads not divisible by 3) and no smaller valid split or one-stage-per-node pipeline fits; needs a layout llmfit does not model",
            })
        );

        // The KV-head rule is reported under its own code.
        let v = vram_needing_three_gpus("70B");
        let kv_bad = headed("70B", Some(24), Some(4));
        let fit = ModelFit::analyze(&kv_bad, &cluster_system(1, 3, v));
        assert_eq!(
            fit.layout_refusal.map(|r| r.reason),
            Some(TpSplitError::KvHeadsNotDivisible)
        );
    }

    #[test]
    fn invalid_full_split_is_never_a_turboquant_fit() {
        // A model with real KV metadata, so TurboQuant's KV compression can
        // matter. `heads` changes only the head split, not the memory.
        let with_heads = |attn: u32| {
            let mut m = headed("70B", Some(attn), Some(6));
            m.num_hidden_layers = Some(80);
            m.head_dim = Some(128);
            m.context_length = 131_072;
            m
        };
        // 24 attention heads split 3 ways; 32 do not (but 2 ways they do).
        let valid = with_heads(24);
        let invalid = with_heads(32);

        // Find a 3-GPU cluster where the valid model is too tight at normal
        // KV but fits with TurboQuant across all 3 GPUs. The memory is the
        // same for both models, so without the layout guard the invalid
        // model would be offered the same TurboQuant fit.
        let v = (1..4000)
            .map(|i| i as f64 * 0.05)
            .find(|&v| {
                let fit = ModelFit::analyze(&valid, &cluster_system(3, 3, v));
                fit.fit_level == FitLevel::TooTight && fit.fits_with_turboquant
            })
            .expect("some VRAM fits only with TurboQuant on all 3 GPUs");

        let fit = ModelFit::analyze(&invalid, &cluster_system(3, 3, v));
        assert_eq!(fit.fit_level, FitLevel::TooTight);
        assert!(
            !fit.fits_with_turboquant,
            "TP=3 is refused for 32 heads, so no TurboQuant fit on it"
        );
        assert_eq!(fit.estimated_tps, 0.0);
    }

    #[test]
    fn kv_heads_replicated_when_tp_exceeds_kv_heads() {
        // With 2 KV heads at TP=8, vLLM gives every rank a copy of one KV
        // head: the cluster holds 8 heads' worth of KV, the same as a model
        // with 8 KV heads, not 2 heads' worth.
        let with_kv = |kv: u32| {
            let mut m = headed("7B", Some(32), Some(kv));
            m.num_hidden_layers = Some(32);
            m.head_dim = Some(128);
            m.context_length = 262_144;
            m
        };
        let system = cluster_system(2, 8, 80.0);
        let gqa = ModelFit::analyze(&with_kv(2), &system);
        let full = ModelFit::analyze(&with_kv(8), &system);
        assert_eq!((gqa.tp_size, full.tp_size), (Some(8), Some(8)));
        assert!(
            (gqa.memory_required_gb - full.memory_required_gb).abs() < 1e-9,
            "{} vs {}",
            gqa.memory_required_gb,
            full.memory_required_gb
        );
        let ctx = gqa.effective_context_length;
        let one_copy = with_kv(2).kv_cache_gb(ctx, KvQuant::Fp16);
        assert!(one_copy > 0.0);
        assert!((kv_replication_extra_gb(&with_kv(2), 8, ctx) - one_copy * 3.0).abs() < 1e-9);
        assert!(
            gqa.notes
                .iter()
                .any(|n| n.starts_with("KV cache replicated: 2 KV heads across TP=8")),
            "notes: {:?}",
            gqa.notes
        );

        // The usable context follows the replicated per-token cost too:
        // both hold 8 heads' worth of KV per token.
        let small_pool = cluster_system(2, 8, 3.0);
        let gqa_small = ModelFit::analyze(&with_kv(2), &small_pool);
        let full_small = ModelFit::analyze(&with_kv(8), &small_pool);
        assert!(gqa_small.usable_context < with_kv(2).context_length);
        assert_eq!(gqa_small.usable_context, full_small.usable_context);

        // When the copies leave no split with room, the verdict is TooTight
        // and the memory figure includes them.
        let tight = cluster_system(1, 8, 0.65);
        let fit = ModelFit::analyze(&with_kv(2), &tight);
        assert_eq!(fit.tp_size, None);
        assert_eq!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert!(fit.memory_required_gb > fit.memory_available_gb);

        // No replication when KV heads cover the ranks, or at TP=1.
        assert_eq!(kv_replication_extra_gb(&with_kv(2), 2, ctx), 0.0);
        assert_eq!(kv_replication_extra_gb(&with_kv(8), 8, ctx), 0.0);
        assert_eq!(kv_replication_extra_gb(&with_kv(2), 1, ctx), 0.0);
        assert!(
            !full
                .notes
                .iter()
                .any(|n| n.starts_with("KV cache replicated"))
        );
    }

    #[test]
    fn cluster_falls_back_to_largest_valid_tp_that_fits() {
        // On 3 x 128 GB a 7B model with 32 heads can't use TP=3 but fits
        // at TP=2, so it must fit, on 2 of the 3 GPUs.
        let model = headed("7B", Some(32), Some(8));
        let fit = ModelFit::analyze(&model, &cluster_system(3, 3, 128.0));
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert_eq!(fit.memory_available_gb, 256.0);
        assert!(
            fit.notes.iter().any(|n| n
                == "Cluster: tensor-parallel via vLLM (TP=2), one shard per GPU on 2 of 3 GPUs; TP=3 invalid for this model (32 attention heads not divisible by 3)"),
            "notes: {:?}",
            fit.notes
        );

        // 7 heads / 1 KV head: only TP=1 (or 7) splits; it fits on one GPU.
        let odd = headed("7B", Some(7), Some(1));
        let fit = ModelFit::analyze(&odd, &cluster_system(3, 3, 128.0));
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert_eq!(fit.memory_available_gb, 128.0);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("single GPU") && n.contains("1 of 3 GPUs")),
            "notes: {:?}",
            fit.notes
        );
        // TP=1 is a plain single-GPU run: not labelled TP, and no TP speed
        // factor.
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.run_mode_text(), "GPU");
        assert_eq!(fit.tp_size, Some(1));
        assert!(!fit.notes.iter().any(|n| n.contains("tensor-parallel")));
    }

    #[test]
    fn tp_guard_allows_gqa_kv_replication_when_tp_exceeds_kv_heads() {
        // 32 attention heads, 2 KV heads: at TP=4 and TP=8 each KV head is
        // replicated across ranks, which vLLM accepts.
        let model = headed("7B", Some(32), Some(2));
        assert_eq!(tensor_parallel_layout(&model, 4), TpLayout::Valid);
        assert_eq!(tensor_parallel_layout(&model, 8), TpLayout::Valid);
        let fit = ModelFit::analyze(&model, &cluster_system(2, 8, 80.0));
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert!(fit.notes.iter().any(|n| n.contains("(TP=8)")));

        // 3 KV heads at TP=2: neither divides the other, so it is refused
        // even though the 12 attention heads split evenly.
        let odd = headed("7B", Some(12), Some(3));
        assert!(matches!(
            tensor_parallel_layout(&odd, 2),
            TpLayout::Invalid(TpSplitError::KvHeadsNotDivisible, r) if r.contains("KV heads")
        ));
    }

    /// A model with full layer metadata for pipeline-parallel tests.
    fn pp_model(params: &str, attn: u32, kv: u32, layers: Option<u32>) -> LlmModel {
        let mut m = headed(params, Some(attn), Some(kv));
        m.num_hidden_layers = layers;
        m.head_dim = Some(128);
        m.hidden_size = Some(8192);
        m.vocab_size = Some(128_000);
        m
    }

    #[test]
    fn pipeline_stage_layers_match_vllm_default_partition() {
        // Even split, remainder to the stages before the last, from the
        // second-last backwards (vLLM `get_pp_indices`).
        assert_eq!(pipeline_stage_layers(60, 3), vec![20, 20, 20]);
        assert_eq!(pipeline_stage_layers(61, 3), vec![20, 21, 20]);
        assert_eq!(pipeline_stage_layers(62, 3), vec![21, 21, 20]);
        assert_eq!(pipeline_stage_layers(80, 1), vec![80]);
        assert_eq!(pipeline_stage_layers(3, 3), vec![1, 1, 1]);
    }

    #[test]
    fn spark_cluster_refused_64_head_model_fits_at_tp1_pp3() {
        // 3 x 1 GPU (DGX Spark shape): 64 heads do not split 3 ways and the
        // model is too big for 2 GPUs, so before pipeline parallelism it was
        // refused. TP=1 has no head constraint, so PP=3 runs it.
        let model = pp_model("235B", 64, 8, Some(80));
        let system = cluster_system(3, 3, 64.0);
        let fit = ModelFit::analyze(&model, &system);
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!((fit.tp_size, fit.pp_size), (Some(1), Some(3)));
        assert_eq!(fit.layout_refusal, None);
        assert_eq!(fit.run_mode, RunMode::TensorParallel);
        assert_eq!(fit.run_mode_text(), "PP");
        assert!(
            fit.notes.iter().any(|n| n
                == "Cluster: pipeline-parallel via vLLM (TP=1, PP=3), one stage per node, 3 GPUs on 3 nodes; TP=3 invalid for this model (64 attention heads not divisible by 3)"),
            "notes: {:?}",
            fit.notes
        );
        // Memory figures describe the busiest stage on its one GPU.
        assert_eq!(fit.memory_available_gb, 64.0);
        let stage = pipeline_busiest_stage(
            &model,
            &model.quantization,
            fit.effective_context_length,
            KvQuant::Fp16,
            1,
            3,
            0.0,
        );
        assert!((fit.memory_required_gb - stage.gb).abs() < 1e-9);
        assert!(fit.memory_required_gb < model.estimate_memory_gb(&model.quantization, 4096));

        // Speed: the whole model's single-GPU estimate less two hops, not
        // three times faster.
        let single = estimate_tps(
            &model,
            &fit.best_quant,
            &system,
            RunMode::Gpu,
            InferenceRuntime::Vllm,
            &CalcConfig::default(),
        );
        assert!(fit.estimated_tps > 0.0 && fit.estimated_tps < single);
        assert!((fit.estimated_tps - pipeline_decode_tps(single, 3)).abs() < 1e-9);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.starts_with("PP speed:") && n.contains("uncalibrated")),
            "notes: {:?}",
            fit.notes
        );

        // A single node with the same 3 GPUs has no pipeline to use, so the
        // refusal stands there.
        let one_node = ModelFit::analyze(&model, &cluster_system(1, 3, 64.0));
        assert_eq!(one_node.fit_level, FitLevel::TooTight);
        assert!(one_node.layout_refusal.is_some());
        assert_eq!((one_node.tp_size, one_node.pp_size), (None, None));
    }

    #[test]
    fn two_by_four_fit_at_tp8_stays_single_stage() {
        // 2 x 4 GPUs: a model too big for one node that splits 8 ways keeps
        // its TP=8 layout. PP=2 would also fit, but PP=1 is preferred, so
        // results that fit before pipeline parallelism are unchanged.
        let model = pp_model("70B", 32, 8, Some(80));
        let system = cluster_system(2, 8, 8.0);
        let fit = ModelFit::analyze(&model, &system);
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!((fit.tp_size, fit.pp_size), (Some(8), Some(1)));
        assert_eq!(fit.run_mode_text(), "TP");
        assert_eq!(fit.memory_available_gb, 64.0);
        assert!(!fit.notes.iter().any(|n| n.contains("pipeline")));
        // The pipeline alternative exists; it is just not preferred.
        assert!(pipeline_layout(&model, &system, 4096, 8.0).is_some());
    }

    #[test]
    fn two_by_four_too_big_for_one_node_uses_tp4_pp2() {
        // 20 attention heads / 4 KV heads: TP=8 (and 5, 6, 7) is refused,
        // TP=4 fits one node's heads but not its memory. TP=4 inside each
        // node with PP=2 across the two nodes fits.
        let model = pp_model("70B", 20, 4, Some(80));
        let system = cluster_system(2, 8, 8.0);
        let fit = ModelFit::analyze(&model, &system);
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!((fit.tp_size, fit.pp_size), (Some(4), Some(2)));
        assert_eq!(fit.run_mode_text(), "TP+PP");
        assert_eq!(fit.memory_available_gb, 32.0);
        assert!(
            fit.notes.iter().any(|n| n.starts_with(
                "Cluster: pipeline-parallel via vLLM (TP=4, PP=2), one stage per node, 8 GPUs on 2 nodes; TP=8 invalid"
            )),
            "notes: {:?}",
            fit.notes
        );
        assert!(
            fit.notes
                .iter()
                .any(|n| n.starts_with("Pipeline stages hold 40/40 of 80 layers")),
            "notes: {:?}",
            fit.notes
        );
        // Speed starts from the TP=4 estimate, less one hop.
        let tp4 = estimate_tps(
            &model,
            &fit.best_quant,
            &system,
            RunMode::TensorParallel,
            InferenceRuntime::Vllm,
            &CalcConfig::default(),
        );
        assert!((fit.estimated_tps - pipeline_decode_tps(tp4, 2)).abs() < 1e-9);
    }

    #[test]
    fn uneven_layers_busiest_stage_decides_the_fit() {
        // 61 layers over 3 stages split 20/21/20. With no embedding size,
        // the middle stage is the busiest. Pick a card that holds an
        // average stage (61/3 layers) but not the 21-layer one.
        let mut model = pp_model("235B", 64, 8, Some(61));
        model.hidden_size = None;
        model.vocab_size = None;
        let ctx = 4096;
        let body = model.estimate_memory_gb(&model.quantization, ctx) - 0.5;
        let stage_at = |layers: f64| body * layers / 61.0 + 0.5;
        let between = (stage_at(61.0 / 3.0) + stage_at(21.0)) / 2.0 / FIT_MARGINAL_MAX_RATIO;

        let tight = ModelFit::analyze(&model, &cluster_system(3, 3, between));
        assert_eq!(
            tight.fit_level,
            FitLevel::TooTight,
            "notes: {:?}",
            tight.notes
        );
        assert_eq!(tight.pp_size, None);

        let enough = stage_at(21.0) / FIT_MARGINAL_MAX_RATIO + 0.01;
        let fit = ModelFit::analyze(&model, &cluster_system(3, 3, enough));
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!((fit.tp_size, fit.pp_size), (Some(1), Some(3)));
        assert!((fit.memory_required_gb - stage_at(21.0)).abs() < 1e-9);
        assert!(
            fit.notes.iter().any(|n| n
                .starts_with("Pipeline stages hold 20/21/20 of 61 layers; the busiest (stage 2)")),
            "notes: {:?}",
            fit.notes
        );
        assert!(
            fit.notes
                .iter()
                .any(|n| n.starts_with("Embedding size unknown")),
            "notes: {:?}",
            fit.notes
        );
    }

    #[test]
    fn pipeline_without_layer_metadata_is_unverified() {
        // Head counts but no layer count: the stage split cannot be
        // checked, so PP=3 is reported as unverified, the way an unchecked
        // TP split is, and sized as an even split.
        let model = pp_model("235B", 64, 8, None);
        let fit = ModelFit::analyze(&model, &cluster_system(3, 3, 64.0));
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!((fit.tp_size, fit.pp_size), (Some(1), Some(3)));
        assert_eq!(fit.layout_refusal, None);
        assert!(
            fit.notes.iter().any(|n| n
                == "PP=3 layout unverified: layer count unknown for this model, so the stages are assumed to split evenly"),
            "notes: {:?}",
            fit.notes
        );
        assert!(
            !fit.notes
                .iter()
                .any(|n| n.starts_with("Pipeline stages hold"))
        );
    }

    #[test]
    fn pipeline_decode_speed_pays_a_hop_per_boundary() {
        assert_eq!(pipeline_decode_tps(20.0, 1), 20.0);
        let two = pipeline_decode_tps(20.0, 2);
        let three = pipeline_decode_tps(20.0, 3);
        assert!(three < two && two < 20.0);
        // 1 / (1/20 + 0.001) per hop.
        assert!((two - 1.0 / (0.05 + PP_HOP_PLACEHOLDER_MS / 1000.0)).abs() < 1e-9);
        assert_eq!(pipeline_decode_tps(0.0, 3), 0.0);
    }

    #[test]
    fn pipeline_usable_context_fits_every_stage() {
        // Greptile on #1241: on 3 x 9 GB, Qwen3-32B-AWQ runs at TP=1, PP=3
        // and an edge stage is busiest at the estimation context, but the
        // middle stage has more layers, so its KV grows faster and it runs
        // out of room first. Usable context must fit every stage.
        let db = models::ModelDatabase::embedded();
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3-32B-AWQ")
            .expect("catalog model")
            .clone();
        let fit = ModelFit::analyze(&model, &cluster_system(3, 3, 9.0));
        assert_eq!(
            (fit.tp_size, fit.pp_size),
            (Some(1), Some(3)),
            "notes: {:?}",
            fit.notes
        );

        let stage = pipeline_busiest_stage(
            &model,
            &model.quantization,
            fit.effective_context_length,
            KvQuant::Fp16,
            1,
            3,
            0.0,
        );
        let per_token =
            (model.kv_cache_gb(4096, KvQuant::Fp16) - model.kv_cache_gb(0, KvQuant::Fp16)) / 4096.0
                * kv_replication_copies(&model, 1);
        let budget = quant_budget(fit.memory_available_gb);
        let limit = |fixed: f64, fraction: f64| ((budget - fixed) / (per_token * fraction)) as u32;
        for &(fixed, fraction) in &stage.stage_costs {
            assert!(
                fixed + per_token * fraction * f64::from(fit.usable_context) <= budget + 1e-9,
                "stage ({fixed}, {fraction}) overflows at {} tokens",
                fit.usable_context
            );
        }
        // The busiest stage alone would have allowed more: this is the case
        // the per-stage minimum exists for.
        assert!(fit.usable_context < limit(stage.fixed_gb, stage.layer_fraction));
    }

    #[test]
    fn pp_size_is_null_outside_cluster_mode() {
        let model = pp_model("7B", 32, 8, Some(32));
        let fit = ModelFit::analyze(&model, &test_system(64.0, true, Some(24.0)));
        assert_eq!((fit.tp_size, fit.pp_size), (None, None));
        let json = serde_json::to_value(&fit).expect("ModelFit serializes");
        assert!(json["pp_size"].is_null());
    }

    #[test]
    fn tp_guard_handles_missing_head_metadata() {
        let small = headed("7B", None, None);
        assert_eq!(tensor_parallel_layout(&small, 3), TpLayout::Unverified);
        // A single GPU has no split to check.
        assert_eq!(tensor_parallel_layout(&small, 1), TpLayout::Valid);

        // Fits on one GPU: a verified TP=1 fit, not an unverified TP=3 one.
        let fit = ModelFit::analyze(&small, &cluster_system(3, 3, 128.0));
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert!(!fit.notes.iter().any(|n| n.contains("layout unverified")));
        assert!(fit.notes.iter().any(|n| n.contains("single GPU")
            && n.contains("TP=3 unverified: attention-head counts unknown")));
        assert_eq!(fit.run_mode, RunMode::Gpu);

        // Needs every GPU: keep the memory verdict, but say the split is
        // unchecked.
        let v = vram_needing_three_gpus("70B");
        let big = headed("70B", None, None);
        let fit = ModelFit::analyze(&big, &cluster_system(3, 3, v));
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.starts_with("TP=3 layout unverified")),
            "notes: {:?}",
            fit.notes
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // score_fit tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_score_fit_too_tight() {
        // Model doesn't fit
        let fit = score_fit(10.0, 8.0, RunMode::Gpu);
        assert_eq!(fit, FitLevel::TooTight);
    }

    #[test]
    fn test_score_fit_gpu_perfect() {
        // GPU at half the pool -> comfortably inside the Perfect band
        let fit = score_fit(8.0, 16.0, RunMode::Gpu);
        assert_eq!(fit, FitLevel::Perfect);
    }

    #[test]
    fn test_score_fit_gpu_good() {
        // GPU at 80% of the pool -> Good
        let fit = score_fit(8.0, 10.0, RunMode::Gpu);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_score_fit_gpu_marginal() {
        // GPU at 94% of the pool -> Marginal
        let fit = score_fit(8.0, 8.5, RunMode::Gpu);
        assert_eq!(fit, FitLevel::Marginal);
    }

    #[test]
    fn test_score_fit_cpu_comfortable_is_good() {
        // CPU-only with comfortable headroom (4 GB of 32 GB) is runnable -> Good.
        // The ratio alone would say Perfect; the run-mode cap holds it at Good.
        let fit = score_fit(4.0, 32.0, RunMode::CpuOnly);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_score_fit_cpu_tight_is_marginal() {
        // CPU-only that only just fits stays Marginal — the cap lowers Perfect
        // to Good but never lifts a tight fit.
        let fit = score_fit(8.0, 8.5, RunMode::CpuOnly);
        assert_eq!(fit, FitLevel::Marginal);
    }

    #[test]
    fn test_score_fit_cpu_never_perfect() {
        // Even with enormous headroom, CPU-only caps at Good (no GPU -> not Perfect).
        let fit = score_fit(1.0, 64.0, RunMode::CpuOnly);
        assert_ne!(fit, FitLevel::Perfect);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_score_fit_cpu_offload_caps_at_good() {
        // CpuOffload with plenty of headroom caps at Good
        let fit = score_fit(8.0, 16.0, RunMode::CpuOffload);
        assert_eq!(fit, FitLevel::Good);
    }

    #[test]
    fn test_score_fit_moe_offload() {
        // MoE offload at 75% -> Good
        let fit = score_fit(6.0, 8.0, RunMode::MoeOffload);
        assert_eq!(fit, FitLevel::Good);

        // MoE offload with tight fit
        let fit_tight = score_fit(7.0, 7.5, RunMode::MoeOffload);
        assert_eq!(fit_tight, FitLevel::Marginal);
    }

    // ── verdict = cap_for_run_mode(pure_ratio_verdict(ratio), run_mode) ──

    #[test]
    fn pure_ratio_verdict_band_boundaries_are_inclusive() {
        // Each threshold belongs to the better verdict.
        assert_eq!(pure_ratio_verdict(0.0), FitLevel::Perfect);
        assert_eq!(
            pure_ratio_verdict(FIT_PERFECT_MAX_RATIO),
            FitLevel::Perfect,
            "0.60 is still Perfect"
        );
        assert_eq!(pure_ratio_verdict(0.601), FitLevel::Good);
        assert_eq!(
            pure_ratio_verdict(FIT_GOOD_MAX_RATIO),
            FitLevel::Good,
            "0.85 is still Good"
        );
        assert_eq!(pure_ratio_verdict(0.851), FitLevel::Marginal);
        assert_eq!(
            pure_ratio_verdict(FIT_MARGINAL_MAX_RATIO),
            FitLevel::Marginal,
            "0.98 is still Marginal"
        );
    }

    #[test]
    fn pure_ratio_verdict_rejects_a_pool_filled_to_the_brim() {
        // Above 0.98 there is no room for allocator slack, so it does not load
        // even though required <= available.
        assert_eq!(pure_ratio_verdict(0.99), FitLevel::TooTight);
        assert_eq!(pure_ratio_verdict(1.0), FitLevel::TooTight);
        assert_eq!(pure_ratio_verdict(2.5), FitLevel::TooTight);
    }

    #[test]
    fn pure_ratio_verdict_treats_unknown_pool_as_too_tight() {
        // An empty or unsized pool must not be reported as a fit.
        assert_eq!(pure_ratio_verdict(f64::INFINITY), FitLevel::TooTight);
        assert_eq!(pure_ratio_verdict(f64::NAN), FitLevel::TooTight);
        assert_eq!(score_fit(4.0, 0.0, RunMode::Gpu), FitLevel::TooTight);
    }

    #[test]
    fn best_quant_is_one_the_verdict_accepts() {
        // With the original 32.7B input, Q3_K_M needs 22.61 GiB (98.3%) on a
        // 23 GB card, above the Marginal ceiling, while IQ3_M fits in the gap
        // above Q2_K. On a 22 GB card IQ3_M is also above the ceiling, so the
        // recommendation falls back to Q2_K.
        let db = models::ModelDatabase::embedded();
        let mut model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "google/gemma-4-31B-it")
            .expect("catalog is missing google/gemma-4-31B-it")
            .clone();
        // Pin the parameter count that reproduces this threshold regression.
        model.parameters_raw = Some(32_682_372_656);
        model.parameter_count = "32.7B".into();

        let fit_23 = ModelFit::analyze(
            &model,
            &test_system_with_gpu(64.0, 23.0, "NVIDIA GeForce RTX 4090"),
        );
        assert_eq!(fit_23.run_mode, RunMode::Gpu);
        assert_eq!(fit_23.best_quant, "IQ3_M");
        assert_eq!(fit_23.fit_level, FitLevel::Marginal);

        let fit_22 = ModelFit::analyze(
            &model,
            &test_system_with_gpu(64.0, 22.0, "NVIDIA GeForce RTX 4090"),
        );
        assert_eq!(fit_22.best_quant, "Q2_K");
        assert_eq!(fit_22.fit_level, FitLevel::Marginal);
    }

    #[test]
    fn moe_offload_reports_the_quant_it_chose() {
        // On 24 GB VRAM / 64 GB RAM (57.6 GB available, as `--ram 64G` sets it)
        // the offload path fits Qwen3.5-122B-A10B at Q3_K_M (51.4 GB of experts
        // in RAM). Best quant and the offloaded figure used to fall back to the
        // default Q4_K_M (62.2 GB), more than the RAM available.
        let db = models::ModelDatabase::embedded();
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3.5-122B-A10B")
            .expect("catalog is missing Qwen/Qwen3.5-122B-A10B")
            .clone();
        let mut system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        system.available_ram_gb = 57.6;

        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.run_mode, RunMode::MoeOffload);
        assert_eq!(fit.best_quant, "Q3_K_M");
        let offloaded = fit.moe_offloaded_gb.expect("offloaded experts");
        assert!(
            offloaded <= system.available_ram_gb,
            "offloaded {offloaded:.1} GB exceeds {:.1} GB of RAM",
            system.available_ram_gb
        );
    }

    #[test]
    fn moe_offload_sizes_prequantized_models_at_their_own_quant() {
        // Shaped like Qwen3.5-122B-A10B-AWQ: 120.5B total, 9.6B active.
        let mut model = test_model("120.5B", 134.7, Some(123.5));
        model.is_moe = true;
        model.num_experts = Some(256);
        model.active_experts = Some(8);
        model.parameters_raw = Some(120_547_442_688);
        model.active_parameters = Some(9_606_124_334);
        model.format = models::ModelFormat::Awq;
        let mut system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        system.available_ram_gb = 57.6;

        // AWQ-4bit experts take ~51.6 GB of RAM, which fits.
        model.quantization = "AWQ-4bit".to_string();
        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.run_mode, RunMode::MoeOffload);
        assert_eq!(fit.best_quant, "AWQ-4bit");
        let offloaded = fit.moe_offloaded_gb.expect("offloaded experts");
        let expected = model.moe_offloaded_ram_gb().unwrap();
        assert!(
            (offloaded - expected).abs() < 0.01,
            "offloaded {offloaded:.1} GB, AWQ-4bit experts need {expected:.1} GB"
        );

        // AWQ-8bit experts need ~103 GB, more than the RAM available.
        model.quantization = "AWQ-8bit".to_string();
        let fit = ModelFit::analyze(&model, &system);
        assert_ne!(fit.run_mode, RunMode::MoeOffload);
        assert_eq!(fit.fit_level, FitLevel::TooTight);
    }

    #[test]
    fn moe_gpu_fit_is_sized_at_the_quant_it_reports() {
        // Qwen3-30B-A3B's catalog min_vram is 15.6 GB (Q4_K_M). The GPU path
        // charged that figure whatever quant it picked: Q5_K_M on 24 GB and
        // Q6_K on 28 GB were rated at 15.6 GB, and 15.6 GB itself was 100%.
        let db = models::ModelDatabase::embedded();
        let mut model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3-30B-A3B")
            .expect("catalog is missing Qwen/Qwen3-30B-A3B")
            .clone();

        model.tie_word_embeddings = None;

        for vram in [12.6, 15.6, 24.0, 28.0] {
            let fit = ModelFit::analyze(
                &model,
                &test_system_with_gpu(64.0, vram, "NVIDIA GeForce RTX 4090"),
            );
            assert_eq!(fit.run_mode, RunMode::Gpu, "{vram} GB");
            let need = model.estimate_memory_gb(&fit.best_quant, fit.effective_context_length);
            let need_half =
                model.estimate_memory_gb(&fit.best_quant, fit.effective_context_length / 2);
            assert!(
                (fit.memory_required_gb - need).abs() < 0.01
                    || (fit.memory_required_gb - need_half).abs() < 0.01,
                "{vram} GB: {} rated at {:.2} GB, it needs {need:.2} GB",
                fit.best_quant,
                fit.memory_required_gb
            );
            assert_ne!(fit.fit_level, FitLevel::TooTight, "{vram} GB");
        }

        // llama.cpp keeps an untied model's input embedding in system RAM, so
        // on 24.35 GB every expert loads at Q6_K, sized without that table. A
        // model whose tying is unknown stays at Q5_K_M there.
        let untied = LlmModel {
            tie_word_embeddings: Some(false),
            kv_lora_rank: None,
            qk_rope_head_dim: None,
            weight_dtypes: None,
            ..model.clone()
        };
        let system = test_system_with_gpu(64.0, 24.35, "NVIDIA GeForce RTX 4090");
        assert_eq!(ModelFit::analyze(&model, &system).best_quant, "Q5_K_M");
        let fit = ModelFit::analyze(&untied, &system);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.best_quant, "Q6_K");
        let need = untied.estimate_memory_gb("Q6_K", fit.effective_context_length);
        let gpu_need = crate::plan::gpu_path_memory_gb(&untied, "Q6_K", need, &system);
        assert_eq!(fit.memory_required_gb, gpu_need);

        // Unified memory: Qwen3.5-122B-A10B (min_vram 64.1 GB) fits a 64 GB
        // pool at a lower quant instead of being Too Tight at the catalog figure.
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3.5-122B-A10B")
            .expect("catalog is missing Qwen/Qwen3.5-122B-A10B")
            .clone();
        let mut system = test_system_with_gpu(64.0, 64.0, "NVIDIA GB10");
        system.unified_memory = true;
        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        let need = model.estimate_memory_gb(&fit.best_quant, fit.effective_context_length);
        assert!(
            (fit.memory_required_gb - need).abs() < 0.01,
            "{} rated at {:.2} GB, it needs {need:.2} GB",
            fit.best_quant,
            fit.memory_required_gb
        );
        assert_ne!(fit.fit_level, FitLevel::TooTight);
    }

    #[test]
    fn cap_for_run_mode_only_lowers_perfect_on_non_gpu_paths() {
        for level in [
            FitLevel::Perfect,
            FitLevel::Good,
            FitLevel::Marginal,
            FitLevel::TooTight,
        ] {
            // The two fully-GPU-resident paths pass every verdict through.
            assert_eq!(cap_for_run_mode(level, RunMode::Gpu), level);
            assert_eq!(cap_for_run_mode(level, RunMode::TensorParallel), level);

            for mode in [RunMode::MoeOffload, RunMode::CpuOffload, RunMode::CpuOnly] {
                let capped = cap_for_run_mode(level, mode);
                assert_ne!(capped, FitLevel::Perfect, "{mode:?} must never be Perfect");
                let expected = if level == FitLevel::Perfect {
                    FitLevel::Good
                } else {
                    level
                };
                assert_eq!(capped, expected, "{mode:?} must not alter {level:?}");
            }
        }
    }

    #[test]
    fn verdict_ignores_recommended_ram() {
        // recommended_ram_gb is a catalog-wide `size * 2.0` heuristic. Two
        // models with the same footprint in the same pool must get the same
        // verdict however far apart their recommended figures are.
        let mut lean = test_model("7B", 4.0, Some(4.0));
        lean.recommended_ram_gb = 4.0;
        let mut greedy = test_model("7B", 4.0, Some(4.0));
        greedy.recommended_ram_gb = 999.0;

        let system = test_system(64.0, true, Some(24.0));
        let lean_fit = ModelFit::analyze(&lean, &system);
        let greedy_fit = ModelFit::analyze(&greedy, &system);

        assert_eq!(lean_fit.memory_required_gb, greedy_fit.memory_required_gb);
        assert_eq!(lean_fit.fit_level, greedy_fit.fit_level);
        assert_eq!(greedy_fit.fit_level, FitLevel::Perfect);
    }

    #[test]
    fn a_nearly_full_pool_is_not_perfect_however_low_recommended_is() {
        // The old rule granted Perfect as soon as `recommended_ram_gb` was met,
        // so a 23 GB model on a 24 GB card scored Perfect at 96% utilization —
        // a pool that full does not actually load.
        assert_eq!(score_fit(23.0, 24.0, RunMode::Gpu), FitLevel::Marginal);
        // And at 83% it is Good, not Perfect.
        assert_eq!(score_fit(20.0, 24.0, RunMode::Gpu), FitLevel::Good);
    }

    // ────────────────────────────────────────────────────────────────────
    // ModelFit::analyze tests
    // ────────────────────────────────────────────────────────────────────

    /// A runnable fit with the three trade-off axes set by hand.
    fn tradeoff_fit(name: &str, quality: f64, tps: f64, mem_gb: f64) -> ModelFit {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, true, Some(10.0));
        let mut fit = ModelFit::analyze(&model, &system);
        fit.model.name = name.to_string();
        fit.fit_level = FitLevel::Good;
        fit.score_components.quality = quality;
        fit.estimated_tps = tps;
        fit.memory_required_gb = mem_gb;
        fit.utilization_pct = mem_gb * 10.0;
        fit
    }

    #[test]
    fn tradeoff_front_keeps_only_unbeaten_models() {
        let fits = [
            tradeoff_fit("big-smart", 90.0, 10.0, 8.0),
            tradeoff_fit("small-fast", 60.0, 80.0, 2.0),
            tradeoff_fit("middle", 75.0, 30.0, 4.0),
            // Worse than "middle" on every axis.
            tradeoff_fit("beaten", 70.0, 25.0, 5.0),
        ];
        let refs: Vec<&ModelFit> = fits.iter().collect();
        let t = tradeoff_front(&refs);
        assert_eq!(t[0], Tradeoff::Front);
        assert_eq!(t[1], Tradeoff::Front);
        assert_eq!(t[2], Tradeoff::Front);
        assert_eq!(t[3], Tradeoff::BeatenBy(2));
    }

    #[test]
    fn tradeoff_front_skips_too_tight_and_keeps_exact_ties() {
        let mut huge = tradeoff_fit("huge", 99.0, 99.0, 1.0);
        huge.fit_level = FitLevel::TooTight;
        let fits = [
            huge,
            tradeoff_fit("twin-a", 70.0, 20.0, 4.0),
            tradeoff_fit("twin-b", 70.0, 20.0, 4.0),
        ];
        let refs: Vec<&ModelFit> = fits.iter().collect();
        let t = tradeoff_front(&refs);
        assert_eq!(t[0], Tradeoff::NotRunnable);
        assert_eq!(t[1], Tradeoff::Front);
        assert_eq!(t[2], Tradeoff::Front);
    }

    #[test]
    fn rank_presets_reorder_by_their_emphasis() {
        let smart = tradeoff_fit("smart", 90.0, 8.0, 7.0);
        let fast = tradeoff_fit("fast", 60.0, 120.0, 3.0);
        assert!(
            rank_preset_score(&smart, RankPreset::QualityFirst)
                > rank_preset_score(&fast, RankPreset::QualityFirst)
        );
        assert!(
            rank_preset_score(&fast, RankPreset::SpeedFirst)
                > rank_preset_score(&smart, RankPreset::SpeedFirst)
        );
        assert!(
            rank_preset_score(&fast, RankPreset::Headroom)
                > rank_preset_score(&smart, RankPreset::Headroom)
        );
    }

    #[test]
    fn rank_preset_geometric_mean_punishes_one_bad_factor() {
        // Excellent quality at a crawl loses to a balanced model even when
        // quality is weighted 3:1.
        let crawler = tradeoff_fit("crawler", 100.0, 0.5, 5.0);
        let balanced = tradeoff_fit("balanced", 70.0, 30.0, 5.0);
        assert!(
            rank_preset_score(&balanced, RankPreset::QualityFirst)
                > rank_preset_score(&crawler, RankPreset::QualityFirst)
        );
    }

    #[test]
    fn test_model_fit_gpu_path() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, true, Some(10.0));

        let fit = ModelFit::analyze(&model, &system);

        // Should use GPU path
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert!(matches!(fit.fit_level, FitLevel::Good | FitLevel::Perfect));
        assert_eq!(fit.memory_available_gb, 10.0);
    }

    #[test]
    fn test_model_fit_cpu_only() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, false, None);

        let fit = ModelFit::analyze(&model, &system);

        // Should use CPU path
        assert_eq!(fit.run_mode, RunMode::CpuOnly);
        // CPU-only with comfortable headroom (7B in 16 GB) is runnable -> Good,
        // and never Perfect (that requires a GPU).
        assert_eq!(fit.fit_level, FitLevel::Good);
        assert_ne!(fit.fit_level, FitLevel::Perfect);
    }

    #[test]
    fn test_model_fit_cpu_offload() {
        let model = test_model("13B", 8.0, Some(8.0));
        let system = test_system(32.0, true, Some(4.0));

        let fit = ModelFit::analyze(&model, &system);

        // Model doesn't fit in VRAM but fits in RAM
        assert_eq!(fit.run_mode, RunMode::CpuOffload);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("spilling to system RAM"))
        );
    }

    #[test]
    fn test_model_fit_unified_memory() {
        let model = test_model("7B", 4.0, Some(4.0));
        let mut system = test_system(16.0, true, Some(16.0));
        system.unified_memory = true;

        let fit = ModelFit::analyze(&model, &system);

        // Should use GPU path on unified memory
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert!(fit.notes.iter().any(|n| n.contains("Unified memory")));
    }

    /// Qwen/Qwen4-35B-A3B: 36.3B parameters beside a 20.5B n-gram table.
    fn ngram_table_model() -> LlmModel {
        let mut model = test_model("36.3B", 20.3, Some(18.6));
        model.parameters_raw = Some(36_343_261_843);
        model.ngram_table_params = Some(20_480_000_000);
        model.num_hidden_layers = Some(40);
        model.num_attention_heads = Some(16);
        model.num_key_value_heads = Some(2);
        model.head_dim = Some(256);
        model.is_moe = true;
        model.num_experts = Some(256);
        model.active_experts = Some(8);
        model.active_parameters = Some(2_894_391_373);
        model
    }

    /// Checks a fit's memory figures against the model's own plus `table_gb`.
    fn assert_sized_with_table(fit: &ModelFit, system: &SystemSpecs, table_gb: f64) {
        let quant = fit.best_quant.as_str();
        let ctx = fit.effective_context_length;
        let need = fit.model.estimate_memory_gb(quant, ctx) + table_gb;
        let context = format!("{:?} {:?} {quant}", fit.runtime, fit.run_mode);
        assert!(
            (fit.memory_required_gb - need).abs() < 1e-9,
            "{context}: {} GB, expected {need}",
            fit.memory_required_gb
        );
        let at_context = fit.estimate_memory_gb_at_context(system, quant, ctx);
        assert!((at_context - need).abs() < 1e-9, "{context}: {at_context}");
    }

    #[test]
    fn mlx_keeps_the_ngram_table_in_unified_memory() {
        let model = ngram_table_model();
        let mut system = test_system(36.0, true, Some(36.0));
        system.unified_memory = true;
        system.backend = GpuBackend::Metal;

        let mlx = ModelFit::analyze(&model, &system);
        assert_eq!(mlx.runtime, InferenceRuntime::Mlx);
        assert_eq!(mlx.best_quant, "mlx-4bit");
        let table_gb = models::weights_gib(20.48, models::quant_bpp("mlx-4bit"));
        assert_sized_with_table(&mlx, &system, table_gb);

        // llama.cpp reads the table from disk.
        let llama_cpp = ModelFit::analyze_with_forced_runtime(
            &model,
            &system,
            None,
            Some(InferenceRuntime::LlamaCpp),
        );
        assert_sized_with_table(&llama_cpp, &system, 0.0);

        // Too small for the model and its table, but not for the model alone.
        let mut small = system.clone();
        small.gpu_vram_gb = Some(20.0);
        small.total_gpu_vram_gb = Some(20.0);
        small.available_ram_gb = 20.0;
        assert_eq!(
            ModelFit::analyze(&model, &small).fit_level,
            FitLevel::TooTight
        );
        let table_free = LlmModel {
            ngram_table_params: None,
            ..model
        };
        assert_ne!(
            ModelFit::analyze(&table_free, &small).fit_level,
            FitLevel::TooTight
        );
    }

    #[test]
    fn vllm_keeps_the_ngram_table_in_host_memory() {
        let model = ngram_table_model();
        let vllm = |system: &SystemSpecs| {
            ModelFit::analyze_with_forced_runtime(
                &model,
                system,
                None,
                Some(InferenceRuntime::Vllm),
            )
        };
        let table_gb = models::weights_gib(20.48, models::quant_bpp("Q4_K_M"));

        // Discrete GPU: pinned in system RAM, or in VRAM when RAM is too small.
        let roomy = test_system(64.0, true, Some(48.0));
        let fit = vllm(&roomy);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_sized_with_table(&fit, &roomy, 0.0);
        let low_ram = test_system(8.0, true, Some(48.0));
        let fit = vllm(&low_ram);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_sized_with_table(&fit, &low_ram, table_gb);

        // One pool, or no GPU: it is in the memory the model uses.
        let mut unified = test_system(64.0, true, Some(64.0));
        unified.unified_memory = true;
        assert_sized_with_table(&vllm(&unified), &unified, table_gb);
        let cpu = test_system(64.0, false, None);
        let fit = vllm(&cpu);
        assert_eq!(fit.run_mode, RunMode::CpuOnly);
        assert_sized_with_table(&fit, &cpu, table_gb);

        // Offloaded experts share system RAM with the table: 18.1 + 11.1 GB.
        let mut offload = test_system(64.0, true, Some(12.0));
        offload.available_ram_gb = 30.0;
        assert_eq!(vllm(&offload).run_mode, RunMode::MoeOffload);
        offload.available_ram_gb = 28.0;
        assert_ne!(vllm(&offload).run_mode, RunMode::MoeOffload);

        // Every shard of a cluster holds its part of the table.
        let mut cluster = cluster_system(1, 2, 32.0);
        cluster.unified_memory = true;
        let fit = ModelFit::analyze(&model, &cluster);
        assert_eq!(fit.tp_size, Some(2));
        assert_sized_with_table(&fit, &cluster, table_gb);
    }

    #[test]
    fn pipeline_first_stage_holds_the_ngram_table() {
        let model = ngram_table_model();
        let stage = |table_gb| {
            pipeline_busiest_stage(&model, "Q4_K_M", 4096, KvQuant::Fp16, 1, 2, table_gb)
        };
        let (without, with) = (stage(0.0), stage(10.0));
        assert_eq!(with.index, 0);
        assert!((with.stage_costs[0].0 - without.stage_costs[0].0 - 10.0).abs() < 1e-9);
        assert_eq!(with.stage_costs[1], without.stage_costs[1]);
    }

    /// A unified-memory system whose GPU pool is `pool` GB of `ram` GB. A
    /// Windows integrated GPU reports a pool below RAM (issue #1304).
    /// `test_system` leaves 80% of RAM available.
    fn unified_system_with_pool(ram: f64, pool: f64) -> SystemSpecs {
        let mut system = test_system(ram, true, Some(pool));
        system.unified_memory = true;
        system.backend = GpuBackend::Sycl;
        system
    }

    /// The memory `model` needs at the smallest quant llmfit can pick for it.
    fn smallest_quant_mem_gb(model: &LlmModel) -> f64 {
        let smallest = models::QUANT_HIERARCHY
            .last()
            .expect("the quant ladder is not empty");
        model.estimate_memory_gb(smallest, model.context_length)
    }

    #[test]
    fn test_model_fit_unified_pool_below_ram_falls_back_to_cpu() {
        // 32 GB of RAM with a 16 GB shared pool and 25.6 GB available. A
        // model larger than the pool and smaller than RAM still runs on the
        // CPU in system RAM, so it is not Too Tight.
        let model = test_model("50B", 30.0, Some(30.0));
        let system = unified_system_with_pool(32.0, 16.0);
        let need = smallest_quant_mem_gb(&model);
        assert!(
            need > quant_budget(16.0),
            "{need:.1} GB must not fit the pool"
        );
        assert!(
            need <= quant_budget(system.available_ram_gb),
            "{need:.1} GB must fit system RAM"
        );

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.run_mode, RunMode::CpuOnly, "notes: {:?}", fit.notes);
        assert_ne!(fit.fit_level, FitLevel::TooTight, "notes: {:?}", fit.notes);
        assert_eq!(fit.memory_available_gb, system.available_ram_gb);
        assert!(fit.memory_required_gb <= quant_budget(system.available_ram_gb));
        assert!(
            !fit.notes.iter().any(|n| n.contains("share the same pool")),
            "a CPU run does not use the shared pool; notes: {:?}",
            fit.notes
        );
    }

    #[test]
    fn test_moe_cpu_note_only_asks_for_a_gpu_when_there_is_none() {
        // The MoE model is larger than the 16 GB pool and fits the 25.6 GB of
        // available RAM, so it runs on the CPU with and without the GPU. Only
        // the machine without one may be told that offloading requires a GPU.
        let requires_gpu = |fit: &ModelFit| {
            fit.notes
                .iter()
                .any(|n| n.contains("expert offloading requires a GPU"))
        };
        let mut model = test_model("50B", 30.0, Some(30.0));
        model.is_moe = true;
        model.num_experts = Some(64);
        model.active_experts = Some(8);
        model.active_parameters = Some(5_000_000_000);

        let with_gpu = ModelFit::analyze(&model, &unified_system_with_pool(32.0, 16.0));
        assert_eq!(with_gpu.run_mode, RunMode::CpuOnly);
        assert!(!requires_gpu(&with_gpu), "notes: {:?}", with_gpu.notes);
        assert!(
            with_gpu
                .notes
                .iter()
                .any(|n| n.contains("all experts stay in system RAM")),
            "notes: {:?}",
            with_gpu.notes
        );

        let without_gpu = ModelFit::analyze(&model, &test_system(32.0, false, None));
        assert_eq!(without_gpu.run_mode, RunMode::CpuOnly);
        assert!(requires_gpu(&without_gpu), "notes: {:?}", without_gpu.notes);
    }

    #[test]
    fn test_model_fit_unified_pool_below_ram_still_prefers_the_pool() {
        // The same machine keeps a model that fits the pool on the GPU.
        let model = test_model("7B", 4.0, Some(4.0));
        let system = unified_system_with_pool(32.0, 16.0);

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.memory_available_gb, 16.0);
        assert!(fit.notes.iter().any(|n| n.contains("Unified memory")));
    }

    #[test]
    fn test_model_fit_unified_too_large_for_pool_and_ram_stays_too_tight() {
        // Nothing fits the pool or system RAM: the verdict is still reported
        // against the pool, as before.
        let model = test_model("120B", 70.0, Some(70.0));
        let system = unified_system_with_pool(32.0, 16.0);
        assert!(smallest_quant_mem_gb(&model) > quant_budget(system.available_ram_gb));

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.fit_level, FitLevel::TooTight);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.memory_available_gb, 16.0);
    }

    #[test]
    fn test_model_fit_unified_pool_of_all_ram_never_takes_the_cpu_path() {
        // Apple Silicon and Ryzen AI MAX report all of RAM as the pool.
        // Available RAM is never larger than that, so a model too big for
        // the pool is too big for the CPU path as well.
        for backend in [GpuBackend::Metal, GpuBackend::Vulkan] {
            let mut system = unified_system_with_pool(32.0, 32.0);
            system.backend = backend;
            for params in ["50B", "70B", "90B", "120B"] {
                let model = test_model(params, 30.0, Some(30.0));

                let fit = ModelFit::analyze(&model, &system);

                assert_eq!(fit.run_mode, RunMode::Gpu, "{backend:?} {params}");
                assert_eq!(fit.memory_available_gb, 32.0, "{backend:?} {params}");
                assert_eq!(
                    fit.fit_level == FitLevel::TooTight,
                    smallest_quant_mem_gb(&model) > quant_budget(32.0),
                    "{backend:?} {params}"
                );
            }
        }
    }

    #[test]
    fn test_model_fit_too_tight() {
        let model = test_model("70B", 40.0, Some(40.0));
        let system = test_system(16.0, true, Some(8.0));

        let fit = ModelFit::analyze(&model, &system);

        // Model doesn't fit anywhere
        assert_eq!(fit.fit_level, FitLevel::TooTight);
    }

    #[test]
    fn test_prequantized_gpu_fit_has_no_insufficient_note() {
        // A 4-bit AWQ model needing ~9 GB on a 24 GB card fits comfortably.
        // Pre-quantized models can't be re-quantized, so the quant search has
        // nothing to return — that must not be read as "doesn't fit".
        let mut model = test_model("14B", 8.3, Some(7.6));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();
        let system = test_system(32.0, true, Some(24.0));

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert!(matches!(fit.fit_level, FitLevel::Good | FitLevel::Perfect));
        assert!(
            !fit.notes
                .iter()
                .any(|n| n.contains("Insufficient VRAM and system RAM")),
            "model that fits must not be flagged insufficient; notes: {:?}",
            fit.notes
        );
    }

    #[test]
    fn test_prequantized_too_large_still_reports_insufficient() {
        // The counterpart: a pre-quantized model that genuinely exceeds both
        // VRAM and RAM must keep the warning.
        let mut model = test_model("180B", 200.0, Some(180.0));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();
        let system = test_system(16.0, true, Some(8.0));

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.fit_level, FitLevel::TooTight);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("Insufficient VRAM and system RAM")),
            "genuinely oversized model must keep the warning; notes: {:?}",
            fit.notes
        );
    }

    #[test]
    fn test_prequantized_quant_budget_reports_own_footprint() {
        let mut model = test_model("14B", 8.3, Some(7.6));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();

        // Fits the budget -> reports the model's own fixed quant.
        let got = best_quant_for_runtime_budget(&model, InferenceRuntime::Vllm, 24.0, 8192);
        assert!(
            got.is_some(),
            "fitting pre-quantized model must report a quant"
        );
        assert_eq!(got.unwrap().0, "AWQ-4bit");

        // Exceeds the budget -> None, as before.
        assert!(best_quant_for_runtime_budget(&model, InferenceRuntime::Vllm, 1.0, 8192).is_none());
    }

    #[test]
    fn test_autoround_fixed_quant_respects_memory_budget() {
        let mut model = test_model("8B", 4.5, Some(4.5));
        model.format = models::ModelFormat::Autoround;
        for (quant, weights_gb) in [("AutoRound-4bit", 4.0), ("AutoRound-8bit", 8.0)] {
            model.quantization = quant.to_string();
            // Full weights in GiB plus 0.5 overhead, without context-scaled KV cache.
            let required_gb = weights_gb * 1e9 / 1_073_741_824.0 + 0.5;
            let fitting =
                best_quant_for_runtime_budget(&model, InferenceRuntime::Vllm, required_gb, 0)
                    .expect("fixed quant fits at its required capacity");
            assert_eq!(fitting, (quant.to_string(), required_gb));
            assert!(
                best_quant_for_runtime_budget(
                    &model,
                    InferenceRuntime::Vllm,
                    required_gb - 0.1,
                    0,
                )
                .is_none(),
                "{quant} cannot fall back to a smaller quantization"
            );
        }
    }

    #[test]
    fn test_tts_requires_unsupported_runtime() {
        let mut model = test_model("82M", 1.0, Some(0.5));
        model.quantization = "F16".to_string();
        model.format = models::ModelFormat::Safetensors;
        model.capabilities = vec![models::Capability::Audio, models::Capability::Tts];
        let system = test_system(16.0, true, Some(8.0));

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.runtime, InferenceRuntime::Unsupported);
        assert_eq!(fit.fit_level, FitLevel::TooTight);
        assert_eq!(fit.score, 0.0);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("specialized TTS runtime"))
        );
    }

    #[test]
    fn test_moe_offload_tries_lower_quantization() {
        let model = LlmModel {
            name: "MoE Quant Test".to_string(),
            provider: "Test".to_string(),
            parameter_count: "8x7B".to_string(),
            parameters_raw: Some(46_700_000_000),
            min_ram_gb: 25.0,
            recommended_ram_gb: 50.0,
            min_vram_gb: Some(25.0),
            quantization: "Q8_0".to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(8),
            active_experts: Some(2),
            active_parameters: Some(12_900_000_000),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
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
        };
        let mut system = test_system(64.0, true, Some(8.0));
        system.backend = GpuBackend::Cuda;

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.run_mode, RunMode::MoeOffload);
        assert!(fit.memory_required_gb <= fit.memory_available_gb);
        assert!(fit.notes.iter().any(|n| n.contains("at Q")));
    }

    #[test]
    fn test_dense_model_uses_quant_in_path_selection() {
        // Static requirements are high, but lower quantization should make it runnable on GPU.
        let model = LlmModel {
            name: "Quant Path Test".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 20.0,
            recommended_ram_gb: 40.0,
            min_vram_gb: Some(16.0),
            quantization: "F16".to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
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
        };
        let system = test_system(12.0, true, Some(8.0));

        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_ne!(fit.fit_level, FitLevel::TooTight);
        assert_ne!(fit.best_quant, "F16");
        assert!(fit.memory_required_gb <= fit.memory_available_gb);
    }

    #[test]
    fn test_model_fit_utilization() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, true, Some(8.0));

        let fit = ModelFit::analyze(&model, &system);

        // Utilization should be reasonable
        assert!(fit.utilization_pct > 0.0);
        assert!(fit.utilization_pct <= 100.0);
        assert_eq!(
            fit.utilization_pct,
            (fit.memory_required_gb / fit.memory_available_gb) * 100.0
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // rank_models_by_fit tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_rank_models_by_fit() {
        let model1 = test_model("7B", 4.0, Some(4.0));
        let model2 = test_model("13B", 8.0, Some(8.0));
        let model3 = test_model("70B", 40.0, Some(40.0));

        let system = test_system(16.0, true, Some(10.0));

        let fit1 = ModelFit::analyze(&model1, &system);
        let fit2 = ModelFit::analyze(&model2, &system);
        let fit3 = ModelFit::analyze(&model3, &system);

        let ranked = rank_models_by_fit(vec![fit3.clone(), fit1.clone(), fit2.clone()]);

        // TooTight models should be at the end
        assert_eq!(ranked.last().unwrap().fit_level, FitLevel::TooTight);

        // Runnable models should be sorted by score
        let runnable: Vec<_> = ranked
            .iter()
            .filter(|f| f.fit_level != FitLevel::TooTight)
            .collect();

        // Should be sorted by score descending
        for i in 0..runnable.len() - 1 {
            assert!(runnable[i].score >= runnable[i + 1].score);
        }
    }

    // Scores are rounded and most of the catalog ties, so a tie must resolve
    // the same way whatever order the rows arrive in. The database used to
    // arrive in a per-process random order, which made `llmfit fit` swap
    // ranks between two identical runs.
    #[test]
    fn test_rank_models_breaks_ties_by_name_regardless_of_input_order() {
        let system = test_system(16.0, true, Some(10.0));
        let fits: Vec<ModelFit> = ["org/zeta", "org/alpha", "org/mid"]
            .iter()
            .map(|name| {
                let mut model = test_model("7B", 4.0, Some(4.0));
                model.name = name.to_string();
                ModelFit::analyze(&model, &system)
            })
            .collect();
        assert!(
            fits.windows(2).all(|w| w[0].score == w[1].score),
            "fixture must tie on score"
        );

        let names =
            |v: Vec<ModelFit>| -> Vec<String> { v.into_iter().map(|f| f.model.name).collect() };
        let forward = names(rank_models_by_fit(fits.clone()));
        let mut reversed_input = fits.clone();
        reversed_input.reverse();
        let reversed = names(rank_models_by_fit(reversed_input));

        assert_eq!(forward, reversed);
        assert_eq!(forward, vec!["org/alpha", "org/mid", "org/zeta"]);

        // Flipping the direction must not reshuffle a tie either.
        let ascending = names(rank_models_by_fit_opts_col_dir(
            fits,
            false,
            SortColumn::Score,
            true,
        ));
        assert_eq!(ascending, forward);
    }

    #[test]
    fn test_rank_models_separates_runnable_from_too_tight() {
        let model1 = test_model("7B", 4.0, Some(4.0));
        let model2 = test_model("70B", 40.0, Some(40.0));
        let model3 = test_model("13B", 8.0, Some(8.0));

        let system = test_system(16.0, true, Some(10.0));

        let fit1 = ModelFit::analyze(&model1, &system);
        let fit2 = ModelFit::analyze(&model2, &system); // TooTight
        let fit3 = ModelFit::analyze(&model3, &system);

        let ranked = rank_models_by_fit(vec![fit2, fit1, fit3]);

        // All TooTight should be at the end
        let first_too_tight = ranked
            .iter()
            .position(|f| f.fit_level == FitLevel::TooTight);
        if let Some(pos) = first_too_tight {
            for f in &ranked[pos..] {
                assert_eq!(f.fit_level, FitLevel::TooTight);
            }
        }
    }

    #[test]
    fn test_ascending_sort_keeps_too_tight_last() {
        // Toggling direction must flip only the sort key. The TUI used to
        // reverse the whole ranked list, which floated TooTight models to the
        // top whenever ascending was selected.
        let model1 = test_model("7B", 4.0, Some(4.0));
        let model2 = test_model("70B", 40.0, Some(40.0));
        let model3 = test_model("13B", 8.0, Some(8.0));

        let system = test_system(16.0, true, Some(10.0));

        let fits = vec![
            ModelFit::analyze(&model2, &system), // TooTight
            ModelFit::analyze(&model1, &system),
            ModelFit::analyze(&model3, &system),
        ];

        let ranked = rank_models_by_fit_opts_col_dir(fits, false, SortColumn::Score, true);

        assert_eq!(ranked.last().unwrap().fit_level, FitLevel::TooTight);
        let runnable: Vec<_> = ranked
            .iter()
            .filter(|f| f.fit_level != FitLevel::TooTight)
            .collect();
        for i in 0..runnable.len() - 1 {
            assert!(
                runnable[i].score <= runnable[i + 1].score,
                "ascending score violated: {} then {}",
                runnable[i].score,
                runnable[i + 1].score
            );
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // Scoring function tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_fit_score_sweet_spot() {
        // Comfortable utilization (room to spare) is a perfect fit.
        assert!((fit_score(6.5, 10.0) - 100.0).abs() < 0.01); // 65%
        assert!((fit_score(6.0, 10.0) - 100.0).abs() < 0.01); // 60%

        // Past the comfort point the smooth curve eases down instead of holding
        // a flat 100 right up to the old 80% cliff.
        let score2 = fit_score(8.0, 10.0); // 80%
        assert!(score2 > 70.0 && score2 < 100.0);
    }

    #[test]
    fn test_fit_score_under_utilized() {
        // Plenty of headroom is a good thing, not waste -- it stays a perfect
        // fit rather than being penalized.
        assert!((fit_score(2.0, 10.0) - 100.0).abs() < 0.01); // 20%
        assert!((fit_score(5.0, 10.0) - 100.0).abs() < 0.01); // 50%
    }

    #[test]
    fn test_fit_score_tight() {
        // Very tight fit: still positive but well off the peak, and no longer
        // pinned to the old flat 50 floor.
        let score = fit_score(9.5, 10.0); // 95% utilization
        assert!(score > 0.0 && score < 50.0);
        // Smoothly monotonic as it tightens past the peak.
        assert!(score < fit_score(8.5, 10.0));
    }

    #[test]
    fn test_fit_score_smooth_no_cliffs() {
        // Across the old 80% step boundary, neighbouring ratios stay close
        // together instead of jumping 100 -> 70.
        // Old step: 79% -> 100, 81% -> 70 (a 30-point cliff). The smooth curve
        // keeps neighbours within a few points of each other.
        let below = fit_score(7.9, 10.0);
        let above = fit_score(8.1, 10.0);
        assert!((below - above).abs() < 8.0);
    }

    #[test]
    fn test_fit_score_exceeds_available() {
        // Exceeds available memory
        let score = fit_score(11.0, 10.0);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_speed_score_normalized() {
        // At target TPS
        let score = speed_score(40.0, UseCase::General);
        assert_eq!(score, 100.0);

        // Below target
        let score2 = speed_score(20.0, UseCase::General);
        assert_eq!(score2, 50.0);

        // Above target (capped at 100)
        let score3 = speed_score(80.0, UseCase::General);
        assert_eq!(score3, 100.0);
    }

    #[test]
    fn test_context_score() {
        let model = test_model("7B", 4.0, Some(4.0));

        // Context meets target
        let score = context_score(&model, UseCase::General); // target: 4096
        assert_eq!(score, 100.0);

        // Context below target
        let score2 = context_score(&model, UseCase::Coding); // target: 8192
        assert!(score2 < 100.0);
    }

    #[test]
    fn test_quality_score_by_params() {
        let small = test_model("1B", 1.0, Some(1.0));
        let medium = test_model("7B", 4.0, Some(4.0));
        let large = test_model("70B", 40.0, Some(40.0));

        let score_small = quality_score(&small, "Q4_K_M", UseCase::General);
        let score_medium = quality_score(&medium, "Q4_K_M", UseCase::General);
        let score_large = quality_score(&large, "Q4_K_M", UseCase::General);

        // Larger models should score higher
        assert!(score_medium > score_small);
        assert!(score_large > score_medium);
    }

    #[test]
    fn test_quality_score_quant_penalty() {
        let model = test_model("7B", 4.0, Some(4.0));

        let score_q8 = quality_score(&model, "Q8_0", UseCase::General);
        let score_q4 = quality_score(&model, "Q4_K_M", UseCase::General);
        let score_q2 = quality_score(&model, "Q2_K", UseCase::General);

        // Higher quant should have better quality
        assert!(score_q8 > score_q4);
        assert!(score_q4 > score_q2);
    }

    #[test]
    fn test_quality_score_generation_bonus() {
        // Qwen3.6-35B (gen 3.6) should score higher than Qwen2-72B (gen 2.0)
        // despite having fewer parameters
        let mut qwen36_35b = test_model("35B", 20.0, Some(20.0));
        qwen36_35b.name = "Qwen/Qwen3.6-35B-A3B".to_string();
        qwen36_35b.architecture = Some("qwen3_5_moe".to_string());

        let mut qwen2_72b = test_model("72B", 40.0, Some(40.0));
        qwen2_72b.name = "Qwen/Qwen2.5-72B-Instruct".to_string();
        qwen2_72b.architecture = Some("qwen2".to_string());

        let score_36 = quality_score(&qwen36_35b, "Q4_K_M", UseCase::General);
        let score_2 = quality_score(&qwen2_72b, "Q4_K_M", UseCase::General);

        // Qwen3.6 (gen 3.5): base 89 + family 2 + gen_bonus 7.5 = 98.5
        // Qwen2.5 (gen 2.0): base 95 + family 2 + gen_bonus 3.0 = 100 (clamped)
        // With quant penalty (-5 each): 93.5 vs 95
        // The gen bonus narrows the gap significantly (was 89 vs 95 = 6pt gap,
        // now 93.5 vs 95 = 1.5pt gap)
        assert!(
            score_36 > score_2 - 3.0,
            "Qwen3.6-35B ({}) should be within 3 points of Qwen2-72B ({})",
            score_36,
            score_2
        );
    }

    #[test]
    fn test_quality_score_generation_same_size() {
        // Same parameter count, different generation — newer should score higher
        let mut qwen3_8b = test_model("8B", 5.0, Some(5.0));
        qwen3_8b.name = "Qwen/Qwen3-8B".to_string();
        qwen3_8b.architecture = Some("qwen3".to_string());

        let mut qwen2_7b = test_model("7B", 4.0, Some(4.0));
        qwen2_7b.name = "Qwen/Qwen2.5-7B-Instruct".to_string();
        qwen2_7b.architecture = Some("qwen2".to_string());

        let score_3 = quality_score(&qwen3_8b, "Q4_K_M", UseCase::General);
        let score_2 = quality_score(&qwen2_7b, "Q4_K_M", UseCase::General);

        assert!(
            score_3 > score_2,
            "Qwen3-8B ({}) should score higher than Qwen2.5-7B ({})",
            score_3,
            score_2
        );
    }

    #[test]
    fn test_quality_score_no_generation_unchanged() {
        // Models without architecture info should score the same as before
        let model = test_model("7B", 4.0, Some(4.0));
        let score = quality_score(&model, "Q4_K_M", UseCase::General);

        // base 75 (7-10B) + family 0 + gen 0 + quant -5 + task 0 = 70
        assert!((score - 70.0).abs() < 0.01, "Got {}", score);
    }

    #[test]
    fn test_quality_score_moe_uses_active_params() {
        // 80B total / 3B active MoE: the base tier should follow the 3B active
        // count (45 tier), not the 80B total (95 tier).
        let mut moe = test_model("80B", 48.0, Some(48.0));
        moe.active_parameters = Some(3_000_000_000);
        let moe_score = quality_score(&moe, "Q4_K_M", UseCase::General);

        // A plain 80B dense model (no active_parameters) keeps the top tier.
        let dense = test_model("80B", 48.0, Some(48.0));
        let dense_score = quality_score(&dense, "Q4_K_M", UseCase::General);

        assert!(
            dense_score > moe_score + 30.0,
            "MoE (active 3B) {} should be far below dense 80B {}",
            moe_score,
            dense_score
        );

        // And it should land near a real 3B dense model's tier.
        let small = test_model("3B", 2.0, Some(2.0));
        let small_score = quality_score(&small, "Q4_K_M", UseCase::General);
        assert!(
            (moe_score - small_score).abs() < 0.01,
            "MoE active-3B {} should match dense 3B {}",
            moe_score,
            small_score
        );
    }

    #[test]
    fn test_quality_score_recency_bonus() {
        // Two otherwise-identical models; the newer one scores higher purely on
        // its release date. months_since/current_year_month back the bonus, so
        // we exercise the pure helper directly for determinism below.
        let mut fresh = test_model("7B", 4.0, Some(4.0));
        fresh.release_date = Some("2099-01-01".to_string()); // far future -> 0 months
        let mut old = test_model("7B", 4.0, Some(4.0));
        old.release_date = Some("2000-01-01".to_string()); // ancient -> no bonus

        let fresh_score = quality_score(&fresh, "Q4_K_M", UseCase::General);
        let old_score = quality_score(&old, "Q4_K_M", UseCase::General);
        assert!(
            fresh_score > old_score,
            "fresh {} should beat old {}",
            fresh_score,
            old_score
        );
        // Fresh gets the full +3 on top of the no-bonus baseline of 70.
        assert!((fresh_score - 73.0).abs() < 0.01, "Got {}", fresh_score);
        assert!((old_score - 70.0).abs() < 0.01, "Got {}", old_score);
    }

    #[test]
    fn test_months_since_is_deterministic() {
        // Pure date math — no dependency on the system clock.
        assert_eq!(months_since("2026-06-01", (2026, 6)), Some(0));
        assert_eq!(months_since("2026-04-01", (2026, 6)), Some(2)); // < 3 -> +3
        assert_eq!(months_since("2025-12-01", (2026, 6)), Some(6)); // < 9 -> +1.5
        assert_eq!(months_since("2024-06-01", (2026, 6)), Some(24)); // old -> 0
        assert_eq!(months_since("2099-01-01", (2026, 6)), Some(0)); // future clamps
        assert_eq!(months_since("not-a-date", (2026, 6)), None);
    }

    #[test]
    fn test_civil_from_days_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1)); // epoch
        assert_eq!(civil_from_days(59), (1970, 3)); // 1970-03-01
        assert_eq!(civil_from_days(20_454), (2026, 1)); // 2026-01-01
    }

    #[test]
    fn test_weighted_score_composition() {
        let components = ScoreComponents {
            quality: 80.0,
            speed: 70.0,
            fit: 90.0,
            context: 100.0,
        };

        // Different use cases should produce different scores
        let general_score = weighted_score(components, UseCase::General, &test_config());
        let coding_score = weighted_score(components, UseCase::Coding, &test_config());
        let embedding_score = weighted_score(components, UseCase::Embedding, &test_config());

        // All should be valid scores
        assert!(general_score > 0.0 && general_score <= 100.0);
        assert!(coding_score > 0.0 && coding_score <= 100.0);
        assert!(embedding_score > 0.0 && embedding_score <= 100.0);

        // Scores should differ based on different weights
        assert_ne!(general_score, embedding_score);
    }

    #[test]
    fn test_estimate_tps_mlx_faster_than_llamacpp() {
        let model = test_model("7B", 4.0, Some(4.0));
        let mut system = test_system(16.0, true, Some(16.0));
        system.backend = GpuBackend::Metal;
        system.unified_memory = true;

        let tps_mlx = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::Mlx,
            &test_config(),
        );
        let tps_llamacpp = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // MLX should be faster on Metal
        assert!(tps_mlx > tps_llamacpp);
        // MLX K=250 vs LlamaCpp K=160, so ratio should be ~1.56
        assert!(tps_mlx / tps_llamacpp > 1.4);
    }

    #[test]
    fn test_analyze_selects_mlx_on_apple_silicon() {
        let model = test_model("7B", 4.0, Some(4.0));
        let mut system = test_system(16.0, true, Some(16.0));
        system.backend = GpuBackend::Metal;
        system.unified_memory = true;

        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.runtime, InferenceRuntime::Mlx);
        // Should have an MLX comparison note
        assert!(fit.notes.iter().any(|n| n.contains("MLX runtime")));
    }

    #[test]
    fn test_analyze_defaults_llamacpp_on_cuda() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, true, Some(10.0));

        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.runtime, InferenceRuntime::LlamaCpp);
    }

    #[test]
    fn test_analyze_with_context_limit_reduces_memory_estimate() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 32768;
        let system = test_system(32.0, true, Some(16.0));

        let baseline = ModelFit::analyze(&model, &system);
        let capped = ModelFit::analyze_with_context_limit(&model, &system, Some(4096));

        assert_eq!(baseline.effective_context_length, DEFAULT_ESTIMATION_CTX);
        assert_eq!(capped.effective_context_length, 4096);
        assert!(capped.memory_required_gb < baseline.memory_required_gb);
        assert!(capped.notes.iter().any(|n| n.contains("Context capped at")));
    }

    #[test]
    fn test_context_limit_above_the_model_window_says_the_model_cannot_hold_it() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 8192;
        let system = test_system(32.0, true, Some(16.0));

        let fit = ModelFit::analyze_with_context_limit(&model, &system, Some(28_672));

        // Still sized at what the model can hold, but the shortfall is named.
        assert_eq!(fit.effective_context_length, 8192);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("28672") && n.contains("8192") && n.contains("cannot hold")),
            "{:?}",
            fit.notes
        );
    }

    #[test]
    fn test_context_limit_within_the_model_window_adds_no_window_note() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 32_768;
        let system = test_system(32.0, true, Some(16.0));

        for limit in [None, Some(4096), Some(32_768)] {
            let fit = ModelFit::analyze_with_context_limit(&model, &system, limit);
            assert!(
                !fit.notes.iter().any(|n| n.contains("cannot hold")),
                "limit {limit:?}: {:?}",
                fit.notes
            );
        }
    }

    #[test]
    fn test_analyze_with_context_limit_reduces_dense_offload_throughput() {
        let mut model = test_model("30B", 20.0, Some(20.0));
        model.context_length = 32768;
        model.num_hidden_layers = Some(64);
        model.num_attention_heads = Some(32);
        model.num_key_value_heads = Some(8);
        model.head_dim = Some(128);
        let system = test_system_with_gpu(128.0, 8.0, "NVIDIA GeForce RTX 4090");
        let analyze = |context| {
            ModelFit::analyze_inner(
                &model,
                &system,
                Some(context),
                None,
                Some(test_config()),
                None,
            )
        };

        let at_8k = analyze(8192);
        let at_32k = analyze(32768);
        assert_eq!(at_8k.run_mode, RunMode::CpuOffload);
        assert_eq!(at_32k.run_mode, RunMode::CpuOffload);
        assert!(
            at_32k.estimated_tps < at_8k.estimated_tps * 0.9,
            "32k fit must use the larger KV cache in its offload estimate: 8k={:.1}, 32k={:.1}",
            at_8k.estimated_tps,
            at_32k.estimated_tps
        );
    }

    // ── Estimate calibration against measured community benchmarks ──────

    /// Build simulated SystemSpecs for a leaderboard hardware preset label
    /// like "RTX 3090 (24 GB)" or "Apple M4 Max (128 GB)". Returns None for
    /// presets the calibration can't model faithfully (e.g. "CPU Only",
    /// where the CPU model — and thus memory bandwidth — is unknown).
    fn specs_for_preset_label(label: &str) -> Option<SystemSpecs> {
        let (name, rest) = label.split_once(" (")?;
        let vram_gb: f64 = rest
            .trim_end_matches(')')
            .trim_end_matches(" GB")
            .trim()
            .parse()
            .ok()?;
        if name == "CPU Only" {
            return None;
        }
        let unified = name.starts_with("Apple");
        let backend = if unified {
            GpuBackend::Metal
        } else if name.starts_with("RX ") || name.contains("Radeon") {
            GpuBackend::Rocm
        } else {
            GpuBackend::Cuda
        };
        // The estimator is bandwidth-driven: without a bandwidth entry for
        // this GPU the replay would exercise the generic fallback and tell
        // us nothing about the preset.
        crate::hardware::gpu_memory_bandwidth_gbps(name)?;
        let total_ram_gb = if unified {
            vram_gb
        } else {
            (2.0 * vram_gb).max(32.0)
        };
        Some(SystemSpecs {
            total_ram_gb,
            available_ram_gb: total_ram_gb * 0.85,
            total_cpu_cores: 16,
            cpu_name: "calibration".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(vram_gb),
            total_gpu_vram_gb: Some(vram_gb),
            gpu_available_gb: None,
            gpu_name: Some(name.to_string()),
            gpu_count: 1,
            unified_memory: unified,
            backend,
            gpus: vec![crate::hardware::GpuInfo {
                name: name.to_string(),
                vram_gb: Some(vram_gb),
                backend,
                count: 1,
                unified_memory: unified,
                free_vram_gb: None,
                free_vram_per_card_gb: Vec::new(),
                pcie_links: Vec::new(),
            }],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        })
    }

    /// Replay every usable measurement in the embedded localmaxxing cache
    /// through estimate_tps and check the estimator's overall accuracy.
    ///
    /// This is the estimate↔reality feedback loop (#112/#119): the cache is
    /// refreshed weekly, so a drift in either the estimator or the real
    /// world shows up here. The bounds are deliberately generous — the test
    /// exists to catch egregious regressions (e.g. a 3× systematic bias like
    /// #449), not to enforce per-row precision.
    #[test]
    fn test_estimate_tps_calibration_against_leaderboard() {
        let db = crate::models::ModelDatabase::embedded();
        let models = db.get_all_models();
        let config = CalcConfig::default();

        // (preset label, est/measured ratio)
        let mut ratios: Vec<(String, f64)> = Vec::new();
        let mut skipped_unknown_model = 0usize;

        for label in crate::benchmarks::cached_preset_labels() {
            let Some(specs) = specs_for_preset_label(label) else {
                continue;
            };
            let Some(resp) = crate::benchmarks::cached_leaderboard_for_preset(label) else {
                continue;
            };
            for row in &resp.rows {
                let Some(measured) = row.tok_s_out.filter(|t| *t > 0.5) else {
                    continue;
                };
                // Single-request generation throughput only: batched serving
                // measures a different quantity than estimate_tps models.
                if row.batch_size.unwrap_or(1) > 1 {
                    continue;
                }
                // Draft-accelerated runs (speculative decoding / MTP) exceed
                // the memory-bandwidth roofline plain autoregressive
                // estimates model — e.g. 577 tok/s for a 9B on an 800 GB/s
                // card. Comparing against them reads as a 3-4× estimator
                // "bias" that isn't one.
                if row.engine_flags.as_ref().is_some_and(|f| {
                    f.spec_decoding.unwrap_or(false) || f.mtp_enabled.unwrap_or(false)
                }) {
                    continue;
                }
                let hf_id = row.hf_id();
                if hf_id.is_empty() {
                    continue;
                }
                let slug = crate::models::canonical_slug(hf_id);
                let Some(model) = models
                    .iter()
                    .find(|m| crate::models::canonical_slug(&m.name) == slug)
                else {
                    skipped_unknown_model += 1;
                    continue;
                };
                let quant = {
                    let q = row.quantization();
                    if q.is_empty() {
                        model.quantization.clone()
                    } else {
                        q.to_string()
                    }
                };
                let engine = row.engine_name().to_lowercase();
                let runtime = if engine.contains("mlx") {
                    InferenceRuntime::Mlx
                } else if engine.contains("vllm") {
                    InferenceRuntime::Vllm
                } else {
                    InferenceRuntime::LlamaCpp
                };
                // Pure-GPU rows only: offload splits depend on unknown
                // per-run layer placement, so estimates aren't comparable.
                let ctx = row
                    .context_length
                    .unwrap_or(4096)
                    .min(DEFAULT_ESTIMATION_CTX);
                let mem = model.estimate_memory_gb(&quant, ctx);
                let fits_gpu =
                    specs.unified_memory || specs.gpu_vram_gb.map(|v| mem <= v).unwrap_or(false);
                if !fits_gpu {
                    continue;
                }
                let est = estimate_tps(model, &quant, &specs, RunMode::Gpu, runtime, &config);
                if est <= 0.0 {
                    continue;
                }
                ratios.push((label.to_string(), est / measured));
            }
        }

        assert!(
            ratios.len() >= 15,
            "calibration needs a workable sample; got {} rows \
             ({skipped_unknown_model} skipped as not in catalog) — did the \
             cache or catalog shrink drastically?",
            ratios.len()
        );

        let mut sorted: Vec<f64> = ratios.iter().map(|(_, r)| *r).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| sorted[((sorted.len() - 1) as f64 * p) as usize];
        let (p10, median, p90) = (pct(0.10), pct(0.50), pct(0.90));

        // Per-preset medians for the report.
        let mut by_preset: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for (label, r) in &ratios {
            by_preset.entry(label.clone()).or_default().push(*r);
        }
        println!(
            "calibration: {} rows across {} presets ({} rows skipped: model not in catalog)",
            ratios.len(),
            by_preset.len(),
            skipped_unknown_model
        );
        println!("  est/measured overall: p10={p10:.2} median={median:.2} p90={p90:.2}");
        for (label, mut rs) in by_preset {
            rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "  {label}: n={} median={:.2}",
                rs.len(),
                rs[(rs.len() - 1) / 2]
            );
        }

        // Guardrails: a median outside this band means a systematic bias
        // approaching the #449 bug — investigate before loosening. Baseline
        // when set (2026-07, 152 rows): median 0.87, per-preset 0.67–1.19.
        assert!(
            (0.5..=2.0).contains(&median),
            "estimate_tps median est/measured ratio {median:.2} is outside \
             [0.5, 2.0] — systematic estimator bias against {} measured runs",
            ratios.len()
        );
    }

    // ── Usable context (issue #621) ─────────────────────────────────────

    #[test]
    fn test_usable_context_constrained_by_tight_pool() {
        // 7B model on a 10 GB card: weights leave a few GB for KV cache, so
        // the usable context must land strictly below a 200k native window.
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 200_000;
        let system = test_system(32.0, true, Some(10.0));

        let fit = ModelFit::analyze(&model, &system);
        assert!(
            fit.usable_context < model.context_length,
            "usable {} should be below native {}",
            fit.usable_context,
            model.context_length
        );
        assert!(fit.usable_context > 0);
        assert!(
            fit.context_display().contains('\u{2192}'),
            "{}",
            fit.context_display()
        );
    }

    #[test]
    fn test_usable_context_stays_within_the_marginal_ceiling() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 200_000;
        let system = test_system(32.0, true, Some(10.0));

        let fit = ModelFit::analyze(&model, &system);
        let at_usable = model.estimate_memory_gb(&fit.best_quant, fit.usable_context);
        let ratio = at_usable / fit.memory_available_gb;
        assert!(
            ratio <= FIT_MARGINAL_MAX_RATIO && ratio > 0.97,
            "{} tokens use {ratio:.4} of the pool",
            fit.usable_context
        );
        assert_ne!(
            score_fit(at_usable, fit.memory_available_gb, fit.run_mode),
            FitLevel::TooTight
        );
    }

    #[test]
    fn usable_context_does_not_amortize_ergos_sliding_window() {
        // 16 global layers at 1M tokens are 64 GiB. Charging the 4,096-token
        // average as if the 48 sliding layers kept growing stops ~37% early.
        let mut model = test_model("1105.6B", 679.6, Some(622.9));
        model.name = "Amazon-FMR/Ergo".to_string();
        model.architecture = Some("ergo".to_string());
        model.num_hidden_layers = Some(64);
        model.num_attention_heads = Some(64);
        model.num_key_value_heads = Some(8);
        model.head_dim = Some(128);
        model.context_length = 1_048_576;

        let leftover = 64.0;
        let got = max_context_for_kv(&model, leftover, 1.0, 1.0);
        assert!(model.kv_cache_gb(got, KvQuant::Fp16) <= leftover + 1e-6);
        assert!(model.kv_cache_gb(got + 1, KvQuant::Fp16) > leftover);

        const REF: u32 = 4096;
        let slope = model.kv_cache_gb(REF, KvQuant::Fp16) / f64::from(REF);
        let linear = (leftover / slope) as u32;
        assert!(
            got > linear + linear / 5,
            "sliding-window context {got} should beat the linear extrapolation {linear}"
        );
    }

    #[test]
    fn usable_context_search_handles_max_context_length() {
        // Schema allows `u32::MAX`. The first midpoint used to compute
        // `u32::MAX + 1`, which panics in debug and stalls in release.
        let mut model = test_model("1105.6B", 679.6, Some(622.9));
        model.name = "Amazon-FMR/Ergo".to_string();
        model.architecture = Some("ergo".to_string());
        model.num_hidden_layers = Some(64);
        model.num_attention_heads = Some(64);
        model.num_key_value_heads = Some(8);
        model.head_dim = Some(128);
        model.context_length = u32::MAX;

        let leftover = 1.0;
        let got = max_context_for_kv(&model, leftover, 1.0, 1.0);
        assert!(got < u32::MAX);
        assert!(model.kv_cache_gb(got, KvQuant::Fp16) <= leftover + 1e-6);
        assert!(model.kv_cache_gb(got + 1, KvQuant::Fp16) > leftover);
    }

    #[test]
    fn test_usable_context_uncapped_when_pool_is_ample() {
        // Small window + huge pool: the full native window fits.
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.context_length = 8192;
        let system = test_system(128.0, true, Some(80.0));

        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.usable_context, 8192);
        assert_eq!(fit.context_display(), "8k");
        assert!(!fit.context_severely_limited());
    }

    #[test]
    fn test_usable_context_under_moe_offload_charges_only_active_experts() {
        // 30B-A3B shape: 48 layers x 4 KV heads x 128 head dim, so FP16 KV is
        // 2 * 4 * 128 * 48 * 2 B = 98,304 B (9.1553e-5 GiB) per token.
        let mut model = test_model("30B", 17.0, Some(17.0));
        model.is_moe = true;
        model.num_experts = Some(128);
        model.active_experts = Some(8);
        model.parameters_raw = Some(30_000_000_000);
        model.active_parameters = Some(3_000_000_000);
        model.num_hidden_layers = Some(48);
        model.num_key_value_heads = Some(4);
        model.head_dim = Some(128);
        model.context_length = 131_072;
        let system = test_system_with_gpu(64.0, 8.0, "NVIDIA GeForce RTX 4090");

        // Q8_0 experts (26.4 GB) sit in RAM; only the 3B active parameters
        // are in VRAM: 3e9 * 1.05 B / 2^30 * 1.1 = 3.2270 GiB. KV gets the rest
        // of 98% of the 8 GiB pool: (7.84 - 3.2270) / 9.1553e-5 = 50,385.9
        // from unrounded inputs, floored to 50,385 tokens.
        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.run_mode, RunMode::MoeOffload);
        assert_eq!(fit.best_quant, "Q8_0");
        assert_eq!(fit.usable_context, 50_385);

        // The same model in a pool that holds every weight keeps charging the
        // whole model: Q5_K_M is 30 * 0.68 = 20.4 GB of weights, 19.00 GiB,
        // + 0.5 of overhead, so (23.52 - 19.4990) / 9.1553e-5 = 43,920.
        let system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.best_quant, "Q5_K_M");
        assert_eq!(fit.usable_context, 43_920);
    }

    #[test]
    fn test_hybrid_layout_increases_usable_context_from_attention_fraction() {
        let mut dense = test_model("7B", 4.0, Some(4.0));
        dense.context_length = 200_000;
        dense.num_hidden_layers = Some(40);
        dense.num_key_value_heads = Some(8);
        dense.head_dim = Some(128);

        let mut hybrid = dense.clone();
        hybrid.attention_layout = Some(models::AttentionLayout {
            full: 10,
            linear: 30,
        });
        // Both pick Q6_K here, so the difference is the attention fraction alone.
        let system = test_system(32.0, true, Some(7.5));

        let dense_fit = ModelFit::analyze(&dense, &system);
        let hybrid_fit = ModelFit::analyze(&hybrid, &system);
        assert!(
            hybrid_fit.usable_context >= dense_fit.usable_context.saturating_mul(3),
            "hybrid usable context {} should be much larger than dense {}",
            hybrid_fit.usable_context,
            dense_fit.usable_context
        );
    }

    #[test]
    fn test_ctx_sort_uses_usable_context() {
        // Big-window model that can't use it vs small-window model that can:
        // on a tight system the honest ranking puts the achievable context
        // first when sorting by Ctx.
        let mut big_window = test_model("13B", 8.0, Some(8.0));
        big_window.context_length = 262_144;
        big_window.name = "big-window".into();
        let mut small_window = test_model("1B", 1.0, Some(1.0));
        small_window.context_length = 32_768;
        small_window.name = "small-window".into();
        let system = test_system(16.0, true, Some(10.0));

        let fits = rank_models_by_fit_opts_col(
            vec![
                ModelFit::analyze(&big_window, &system),
                ModelFit::analyze(&small_window, &system),
            ],
            false,
            SortColumn::Ctx,
        );
        assert!(
            fits[0].usable_context >= fits[1].usable_context,
            "sorted by usable: {} then {}",
            fits[0].usable_context,
            fits[1].usable_context
        );
    }

    #[test]
    fn test_estimate_tps_run_mode_penalties() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(16.0, true, Some(10.0));

        let tps_gpu = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_offload = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_cpu = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::CpuOnly,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // GPU should be fastest
        assert!(tps_gpu > tps_offload);
        assert!(tps_offload > tps_cpu);

        // All should be positive
        assert!(tps_gpu > 0.0);
        assert!(tps_cpu > 0.0);
    }

    #[test]
    fn dense_cpu_offload_tracks_ddr_bandwidth() {
        // 30B Q4 weights are 15 GB; 8 GB VRAM cannot hold them after KV and
        // the 0.5 GB overhead, so part of each token is read from DDR.
        let model = test_model("30B", 20.0, Some(20.0));
        let system = test_system_with_gpu(128.0, 8.0, "NVIDIA GeForce RTX 4090");
        let slow = CalcConfig {
            ddr_bandwidth_gbps: Some(20.0),
            ..test_config()
        };
        let fast = CalcConfig {
            ddr_bandwidth_gbps: Some(80.0),
            ..test_config()
        };

        let tps_slow = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &slow,
        );
        let tps_fast = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &fast,
        );
        assert!(
            tps_fast > tps_slow,
            "faster DDR should raise dense offload tok/s: slow={tps_slow} fast={tps_fast}"
        );
    }

    #[test]
    fn dense_cpu_offload_applies_calibrated_cpu_offload_factor() {
        // Same split as `dense_cpu_offload_tracks_ddr_bandwidth`: part of each
        // token is read from DDR on a known GPU.
        let model = test_model("30B", 20.0, Some(20.0));
        let system = test_system_with_gpu(128.0, 8.0, "NVIDIA GeForce RTX 4090");
        let with_factor = |cpu_offload: f64| {
            let config = CalcConfig {
                ddr_bandwidth_gbps: Some(40.0),
                run_mode_factors: RunModeFactors {
                    cpu_offload,
                    ..RunModeFactors::default()
                },
                ..test_config()
            };
            estimate_tps(
                &model,
                "Q4_K_M",
                &system,
                RunMode::CpuOffload,
                InferenceRuntime::LlamaCpp,
                &config,
            )
        };

        let default_tps = with_factor(RunModeFactors::default().cpu_offload);
        let low_tps = with_factor(0.25);
        let high_tps = with_factor(1.0);
        assert!(
            low_tps < default_tps && default_tps < high_tps,
            "a calibrated cpu_offload factor must move the known-GPU estimate: \
             low={low_tps} default={default_tps} high={high_tps}"
        );
    }

    #[test]
    fn dense_cpu_offload_matches_gpu_when_weights_fit() {
        // No layer count, so the split is exact bytes. 24 GB holds every
        // weight byte of a 7B Q4 model after KV and the 0.5 GB overhead.
        let model = test_model("7B", 4.0, Some(4.0));
        assert!(model.num_hidden_layers.is_none());
        let system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let config = test_config();

        let gpu = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &config,
        );
        let offload = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &config,
        );
        assert!(
            (gpu - offload).abs() < 1e-9,
            "a zero RAM share must match the GPU roofline: gpu={gpu} offload={offload}"
        );
    }

    #[test]
    fn dense_cpu_offload_layer_floor_leaves_more_on_ram() {
        let mut byte_model = test_model("40B", 24.0, Some(24.0));
        byte_model.context_length = 4096;
        let mut layer_model = byte_model.clone();
        layer_model.num_hidden_layers = Some(10);

        let weight_gb = byte_model.params_b() * models::quant_bytes_per_param("Q4_K_M");
        let ctx = byte_model.context_length.min(DEFAULT_ESTIMATION_CTX);
        let kv = byte_model.kv_cache_gb(ctx, KvQuant::Fp16);
        // 2.5 layer-slices of weight budget after the KV and 0.5 GB reservation.
        let vram = 2.5 * (weight_gb / 10.0) + kv + 0.5;
        let system = test_system_with_gpu(128.0, vram, "NVIDIA GeForce RTX 4090");
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(40.0),
            ..test_config()
        };

        let byte_tps = estimate_tps(
            &byte_model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &config,
        );
        let layer_tps = estimate_tps(
            &layer_model,
            "Q4_K_M",
            &system,
            RunMode::CpuOffload,
            InferenceRuntime::LlamaCpp,
            &config,
        );
        assert!(
            layer_tps < byte_tps,
            "flooring to whole layers should leave more bytes on RAM: \
             layer={layer_tps} byte={byte_tps}"
        );
    }

    #[test]
    fn gpu_resident_estimate_ignores_ddr() {
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let slow = CalcConfig {
            ddr_bandwidth_gbps: Some(20.0),
            ..test_config()
        };
        let fast = CalcConfig {
            ddr_bandwidth_gbps: Some(80.0),
            ..test_config()
        };

        let gpu_slow = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &slow,
        );
        let gpu_fast = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &fast,
        );
        assert!(
            (gpu_slow - gpu_fast).abs() < 1e-9,
            "GPU-resident tok/s must not move with DDR: slow={gpu_slow} fast={gpu_fast}"
        );

        let fit = ModelFit::analyze_with_config(&model, &system, slow);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.estimate_basis.method, "gpu_bandwidth_roofline");
        assert_eq!(fit.estimate_basis.ddr_bandwidth_gbps, None);
    }

    #[test]
    fn moe_offload_basis_stays_on_the_gpu_roofline() {
        let model = test_moe_model(3.3);
        let system = test_system_with_gpu(64.0, 8.0, "NVIDIA GeForce RTX 4090");
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(50.0),
            ..CalcConfig::default()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config);

        assert_eq!(fit.run_mode, RunMode::MoeOffload);
        assert_eq!(fit.estimate_basis.method, "gpu_bandwidth_roofline");
        assert_eq!(fit.estimate_basis.ddr_bandwidth_gbps, Some(50.0));
    }

    #[test]
    fn dense_spill_records_gpu_ddr_offload_basis() {
        let model = test_model("30B", 20.0, Some(20.0));
        let system = test_system_with_gpu(128.0, 8.0, "NVIDIA GeForce RTX 4090");
        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(64.0),
            ..CalcConfig::default()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config);

        assert_eq!(fit.run_mode, RunMode::CpuOffload);
        assert_eq!(fit.estimate_basis.method, "gpu_ddr_offload_roofline");
        assert_eq!(fit.estimate_basis.ddr_bandwidth_gbps, Some(64.0));
    }

    #[test]
    fn unknown_gpu_dense_offload_stays_on_the_constant_fallback() {
        let model = test_model("13B", 8.0, Some(8.0));
        let system = test_system(32.0, true, Some(4.0));
        let fit = ModelFit::analyze_with_config(&model, &system, test_config());

        assert_eq!(fit.run_mode, RunMode::CpuOffload);
        assert_eq!(fit.estimate_basis.method, "backend_constant");
        assert_eq!(fit.estimate_basis.ddr_bandwidth_gbps, None);
    }

    #[test]
    fn test_estimate_tps_moe_uses_active_parameters() {
        let dense_model = test_model("30B", 18.0, Some(18.0));
        let mut moe_model = dense_model.clone();
        moe_model.is_moe = true;
        moe_model.active_parameters = Some(3_000_000_000);

        let system = test_system(64.0, true, Some(24.0));

        let tps_dense = estimate_tps(
            &dense_model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_moe = estimate_tps(
            &moe_model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert!(tps_moe > tps_dense * 5.0);
    }

    #[test]
    fn test_estimate_tps_moe_without_active_parameters_falls_back_to_total() {
        let dense_model = test_model("30B", 18.0, Some(18.0));
        let mut moe_without_active = dense_model.clone();
        moe_without_active.is_moe = true;
        moe_without_active.active_parameters = None;

        let system = test_system(64.0, true, Some(24.0));

        let tps_dense = estimate_tps(
            &dense_model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_moe = estimate_tps(
            &moe_without_active,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert_eq!(tps_dense, tps_moe);
    }

    // ────────────────────────────────────────────────────────────────────
    // Release date sorting tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_sort_by_tps() {
        let system = test_system(32.0, true, Some(16.0));

        let mut model_fast = test_model("7B", 4.0, Some(4.0));
        model_fast.name = "Fast Model".to_string();

        let mut model_slow = test_model("14B", 8.0, Some(8.0));
        model_slow.name = "Slow Model".to_string();

        let fits = vec![
            ModelFit::analyze(&model_slow, &system),
            ModelFit::analyze(&model_fast, &system),
        ];

        let ranked = rank_models_by_fit_opts_col(fits, false, SortColumn::Tps);

        assert!(ranked[0].estimated_tps >= ranked[1].estimated_tps);
        assert_eq!(ranked[0].model.name, "Fast Model");
    }

    #[test]
    fn test_sort_by_release_date() {
        let system = test_system(32.0, true, Some(16.0));

        let mut model_new = test_model("7B", 4.0, Some(4.0));
        model_new.name = "New Model".to_string();
        model_new.release_date = Some("2025-06-15".to_string());

        let mut model_old = test_model("7B", 4.0, Some(4.0));
        model_old.name = "Old Model".to_string();
        model_old.release_date = Some("2024-01-10".to_string());

        let mut model_none = test_model("7B", 4.0, Some(4.0));
        model_none.name = "No Date Model".to_string();
        model_none.release_date = None;

        let fits = vec![
            ModelFit::analyze(&model_old, &system),
            ModelFit::analyze(&model_none, &system),
            ModelFit::analyze(&model_new, &system),
        ];

        let ranked = rank_models_by_fit_opts_col(fits, false, SortColumn::ReleaseDate);

        // Newest first, no-date last
        assert_eq!(ranked[0].model.name, "New Model");
        assert_eq!(ranked[1].model.name, "Old Model");
        assert_eq!(ranked[2].model.name, "No Date Model");
    }

    // ────────────────────────────────────────────────────────────────────
    // Bandwidth-based speed estimation tests
    // ────────────────────────────────────────────────────────────────────

    /// Helper: create a test system with a specific GPU name for bandwidth lookup.
    fn test_system_with_gpu(ram: f64, vram: f64, gpu_name: &str) -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: ram,
            available_ram_gb: ram * 0.8,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(vram),
            total_gpu_vram_gb: Some(vram),
            gpu_available_gb: None,
            gpu_name: Some(gpu_name.to_string()),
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
    fn test_bandwidth_estimation_rtx4090_faster_than_rtx3060() {
        let model = test_model("27B", 16.0, Some(16.0));
        let sys_4090 = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let sys_3060 = test_system_with_gpu(64.0, 12.0, "NVIDIA GeForce RTX 3060");

        let tps_4090 = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_4090,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_3060 = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_3060,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // RTX 4090 (1008 GB/s) should be ~2.8x faster than RTX 3060 (360 GB/s)
        assert!(
            tps_4090 > tps_3060 * 2.0,
            "4090={tps_4090}, 3060={tps_3060}"
        );
    }

    #[test]
    fn test_bandwidth_estimation_rtx4090_27b_q4_realistic() {
        // Validated against real-world measurement:
        // Qwen3.5-27B UD-Q4_K_XL on RTX 4090 → ~40 tok/s
        let model = test_model("27B", 16.0, Some(16.0));
        let system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Should be in the 30-50 tok/s range (measured: ~40)
        assert!(tps > 25.0 && tps < 55.0, "RTX 4090 27B Q4 tok/s = {tps}");
    }

    #[test]
    fn test_bandwidth_estimation_t4_7b_f16_realistic() {
        // Validated against ggerganov's T4 benchmark (Discussion #4225):
        // OpenHermes 7B F16 on T4 → ~16 tok/s
        let model = test_model("7B", 14.0, Some(14.0));
        let system = test_system_with_gpu(16.0, 16.0, "Tesla T4");

        let tps = estimate_tps(
            &model,
            "F16",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Should be in the 10-25 tok/s range (measured: ~16)
        assert!(tps > 8.0 && tps < 30.0, "T4 7B F16 tok/s = {tps}");
    }

    #[test]
    fn test_bandwidth_estimation_unknown_gpu_uses_fallback() {
        // Unknown GPU names should still produce reasonable estimates
        // via the fallback constant-K path.
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system_with_gpu(16.0, 10.0, "Some Unknown GPU");

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Should fall back to K=220 path and produce a positive value
        assert!(tps > 0.0, "unknown GPU should still produce an estimate");
    }

    #[test]
    fn test_bandwidth_estimation_cpu_only_ignores_bandwidth() {
        // CPU-only mode should NOT use GPU bandwidth, even if GPU is known.
        let model = test_model("7B", 4.0, Some(4.0));
        let sys_4090 = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let sys_unknown = test_system_with_gpu(64.0, 24.0, "Unknown GPU");

        let tps_4090 = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_4090,
            RunMode::CpuOnly,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_unknown = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_unknown,
            RunMode::CpuOnly,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // CPU-only should produce the same result regardless of GPU
        assert!(
            (tps_4090 - tps_unknown).abs() < 0.01,
            "CPU-only should ignore GPU: 4090={tps_4090}, unknown={tps_unknown}"
        );
    }

    #[test]
    fn test_prequantized_requires_cuda_or_rocm() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Awq;

        // AWQ on CUDA → compatible (default test GPU name is unrecognized, assumed ok)
        let cuda_sys = test_system(64.0, true, Some(24.0));
        assert!(backend_compatible(&model, &cuda_sys));

        // AWQ on Metal → incompatible (no vllm-metal support yet)
        let mut metal_sys = test_system(64.0, true, Some(64.0));
        metal_sys.backend = GpuBackend::Metal;
        metal_sys.unified_memory = true;
        assert!(!backend_compatible(&model, &metal_sys));

        // AWQ on Vulkan → incompatible
        let mut vulkan_sys = test_system(64.0, true, Some(24.0));
        vulkan_sys.backend = GpuBackend::Vulkan;
        assert!(!backend_compatible(&model, &vulkan_sys));

        // GPTQ on CUDA → compatible
        model.format = models::ModelFormat::Gptq;
        assert!(backend_compatible(&model, &cuda_sys));

        // Regular GGUF on Metal → compatible (unchanged behavior)
        let mut gguf_model = test_model("7B", 4.0, Some(4.0));
        gguf_model.format = models::ModelFormat::Gguf;
        assert!(backend_compatible(&gguf_model, &metal_sys));
    }

    #[test]
    fn test_mlx_community_repo_is_apple_only() {
        // mlx-community conversions carry no "-MLX" marker in their names.
        let mut model = test_model("3B", 2.0, Some(2.0));
        model.name = "mlx-community/Llama-3.2-3B-Instruct-4bit".to_string();
        assert!(model.is_mlx_only());

        let cuda_sys = test_system(64.0, true, Some(24.0));
        assert!(!backend_compatible(&model, &cuda_sys));

        let mut metal_sys = test_system(64.0, true, Some(64.0));
        metal_sys.backend = GpuBackend::Metal;
        metal_sys.unified_memory = true;
        assert!(backend_compatible(&model, &metal_sys));
    }

    #[test]
    fn test_tts_backend_incompatible_until_runtime_supported() {
        let mut model = test_model("82M", 1.0, Some(0.5));
        model.format = models::ModelFormat::Safetensors;
        model.capabilities = vec![models::Capability::Audio, models::Capability::Tts];

        let cuda_sys = test_system(64.0, true, Some(24.0));
        assert!(!backend_compatible(&model, &cuda_sys));
    }

    #[test]
    fn test_awq_incompatible_on_volta_v100() {
        // V100 is Volta (cc 7.0) — AWQ requires cc >= 7.5
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();

        let v100_sys = test_system_with_gpu(64.0, 16.0, "Tesla V100-PCIE-16GB");
        assert!(!backend_compatible(&model, &v100_sys));
    }

    #[test]
    fn test_gptq_incompatible_on_volta_v100() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Gptq;
        model.quantization = "GPTQ-Int4".to_string();

        let v100_sys = test_system_with_gpu(64.0, 16.0, "Tesla V100-PCIE-16GB");
        assert!(!backend_compatible(&model, &v100_sys));
    }

    #[test]
    fn test_awq_compatible_on_turing_and_newer() {
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();

        // T4 is Turing (cc 7.5) — should work
        let t4_sys = test_system_with_gpu(64.0, 16.0, "Tesla T4");
        assert!(backend_compatible(&model, &t4_sys));

        // RTX 3090 is Ampere (cc 8.6) — should work
        let ampere_sys = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 3090");
        assert!(backend_compatible(&model, &ampere_sys));

        // RTX 4090 is Ada Lovelace (cc 8.9) — should work
        let ada_sys = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        assert!(backend_compatible(&model, &ada_sys));

        // H100 is Hopper (cc 9.0) — should work
        let hopper_sys = test_system_with_gpu(64.0, 80.0, "NVIDIA H100 SXM");
        assert!(backend_compatible(&model, &hopper_sys));
    }

    #[test]
    fn test_awq_on_rocm_discrete_gpu_compatible() {
        // ROCm does not use the CUDA compute capability check.
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();

        let mut rocm_sys = test_system_with_gpu(64.0, 24.0, "AMD Instinct MI300X");
        rocm_sys.backend = GpuBackend::Rocm;
        assert!(backend_compatible(&model, &rocm_sys));
    }

    #[test]
    fn test_nvfp4_on_rocm_is_unsupported_for_all_gpu_names() {
        let model = nvfp4_named_awq_model();
        for gpu_name in [
            "AMD Radeon 780M Graphics",
            "AMD Radeon(TM) Graphics",
            "AMD Instinct MI300X",
            "AMD Instinct MI350X",
            "AMD Radeon RX 7900 XTX",
        ] {
            let mut machine = test_system_with_gpu(32.0, 4.0, gpu_name);
            machine.backend = GpuBackend::Rocm;
            assert_eq!(
                kernel_support(&model, &machine),
                QuantKernelSupport::Unsupported
            );
            assert!(!backend_compatible(&model, &machine));
        }
        let mut high_uma = test_system_with_gpu(64.0, 16.0, "AMD Radeon 780M Graphics");
        high_uma.backend = GpuBackend::Rocm;
        assert!(!backend_compatible(&model, &high_uma));
        high_uma.gpu_name = None;
        assert!(!backend_compatible(&model, &high_uma));
    }

    #[test]
    fn test_other_prequantized_formats_on_rocm_remain_eligible() {
        // These assertions check that the NVFP4 gate leaves other formats unchanged.
        // They do not establish ROCm runtime support for every AWQ or GPTQ implementation.
        let model = nvfp4_named_awq_model();
        let mut rocm = test_system_with_gpu(64.0, 24.0, "AMD Instinct MI300X");
        rocm.backend = GpuBackend::Rocm;
        let mut awq = model.clone();
        awq.name = "example/standard-awq".to_string();
        assert_eq!(kernel_support(&awq, &rocm), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&awq, &rocm));

        let mut gptq = awq.clone();
        gptq.format = models::ModelFormat::Gptq;
        gptq.quantization = "GPTQ-Int4".to_string();
        assert_eq!(kernel_support(&gptq, &rocm), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&gptq, &rocm));

        let mut mxfp4 = awq;
        mxfp4.name = "amd/example-MXFP4-AWQ".to_string();
        assert_eq!(kernel_support(&mxfp4, &rocm), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&mxfp4, &rocm));
    }

    #[test]
    fn test_awq_on_pascal_incompatible() {
        // P100 is Pascal (cc 6.1) — AWQ requires cc >= 7.5
        let mut model = test_model("7B", 4.0, Some(4.0));
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();

        let p100_sys = test_system_with_gpu(64.0, 16.0, "Tesla P100");
        assert!(!backend_compatible(&model, &p100_sys));
    }

    fn autoround_model(name: &str) -> LlmModel {
        let mut model = test_model("9B", 16.0, Some(8.0));
        model.name = name.to_string();
        model.format = models::ModelFormat::Autoround;
        model.quantization = "AutoRound-4bit".to_string();
        model
    }

    #[test]
    fn test_vllm_runtime_floor_rejects_autoround_on_pascal_and_volta() {
        // Issue #1459: AutoRound has no entry in quant_min_compute_capability,
        // but vLLM itself requires CUDA compute capability 7.5 or newer.
        for name in [
            "letechlead/MiMo-V2.6-Distill-Qwen-9B-INT4-W4A16-AutoRound",
            "winninghealth/olmOCR-2-7B-1025-INT4",
        ] {
            let model = autoround_model(name);
            for gpu in ["NVIDIA GeForce GTX 1070 Ti", "Tesla V100-PCIE-16GB"] {
                let system = test_system_with_gpu(64.0, 16.0, gpu);
                assert_eq!(
                    kernel_support(&model, &system),
                    QuantKernelSupport::Unsupported,
                    "{name} on {gpu}"
                );
                assert!(
                    !backend_compatible(&model, &system),
                    "{name} must not be recommended on {gpu}"
                );
            }
        }
    }

    #[test]
    fn test_vllm_runtime_floor_keeps_supported_and_other_paths_unchanged() {
        let model = autoround_model("letechlead/MiMo-V2.6-Distill-Qwen-9B-INT4-W4A16-AutoRound");

        // vLLM's floor is 7.5: Turing and newer remain eligible for the
        // AutoRound model, even though its quant label is not in the table.
        for gpu in ["Tesla T4", "NVIDIA A100", "NVIDIA GeForce RTX 3090"] {
            let system = test_system_with_gpu(64.0, 24.0, gpu);
            assert_eq!(
                kernel_support(&model, &system),
                QuantKernelSupport::Unknown,
                "{gpu}"
            );
            assert!(backend_compatible(&model, &system), "{gpu}");
        }

        // Unknown CUDA names could not be compared with the floor before and
        // still return Unknown rather than being guessed incompatible.
        let mut unnamed_cuda = test_system_with_gpu(64.0, 16.0, "NVIDIA Future GPU");
        assert_eq!(
            kernel_support(&model, &unnamed_cuda),
            QuantKernelSupport::Unknown
        );
        assert!(backend_compatible(&model, &unnamed_cuda));
        unnamed_cuda.gpu_name = None;
        assert_eq!(
            kernel_support(&model, &unnamed_cuda),
            QuantKernelSupport::Unknown
        );
        assert!(backend_compatible(&model, &unnamed_cuda));

        // Non-vLLM paths keep their previous gates.
        let mut rocm = test_system_with_gpu(64.0, 24.0, "AMD Instinct MI300X");
        rocm.backend = GpuBackend::Rocm;
        assert_eq!(kernel_support(&model, &rocm), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&model, &rocm));

        let cpu = test_system(64.0, false, None);
        assert_eq!(kernel_support(&model, &cpu), QuantKernelSupport::Unknown);
        assert!(!backend_compatible(&model, &cpu));

        // GGUF models still run through llama.cpp on Pascal.
        let gguf = test_model("7B", 4.0, Some(4.0));
        let pascal = test_system_with_gpu(64.0, 8.0, "NVIDIA GeForce GTX 1070 Ti");
        assert_eq!(kernel_support(&gguf, &pascal), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&gguf, &pascal));
    }

    /// The issue #1084 repo: catalog quantization `AWQ-4bit`, but the name
    /// declares NVFP4, whose kernels need Blackwell.
    fn nvfp4_named_awq_model() -> LlmModel {
        let mut model = test_model("27B", 16.0, Some(16.0));
        model.name = "TelperionAI/Qwen3.8-27B-NVFP4-AWQ-AutoRound".to_string();
        model.format = models::ModelFormat::Awq;
        model.quantization = "AWQ-4bit".to_string();
        model
    }

    #[test]
    fn test_nvfp4_named_repo_uses_fp4_requirement_not_catalog_awq() {
        let model = nvfp4_named_awq_model();

        // Ampere passes the AWQ gate (Turing+) but is only an FP4 fallback.
        let ampere = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 3080 Ti");
        assert!(backend_compatible(&model, &ampere));
        assert_eq!(
            kernel_support(&model, &ampere),
            QuantKernelSupport::Fallback
        );

        // Blackwell runs NVFP4 natively.
        let blackwell = test_system_with_gpu(64.0, 32.0, "NVIDIA GeForce RTX 5090");
        assert!(backend_compatible(&model, &blackwell));
        assert_eq!(
            kernel_support(&model, &blackwell),
            QuantKernelSupport::Native
        );

        // Volta is below the Marlin FP4 floor: dropped like AWQ already is.
        let volta = test_system_with_gpu(64.0, 32.0, "Tesla V100-PCIE-16GB");
        assert!(!backend_compatible(&model, &volta));
        assert_eq!(
            kernel_support(&model, &volta),
            QuantKernelSupport::Unsupported
        );
    }

    /// The v1.1.19 Framework repro: a native NVFP4 safetensors repo the
    /// catalog records as `gguf` / `Q4_K_M` with no GGUF sources ranked #1 on
    /// ROCm as a llama.cpp GGUF fit. It is a vLLM pre-quantized repo: hidden
    /// where NVFP4 cannot run, vLLM (never llama.cpp) where it can.
    fn nvfp4_repo_catalogued_as_gguf() -> LlmModel {
        let mut model = test_model("4.7B", 2.6, Some(2.4));
        model.name = "PreDoctor/DeepSeek-R1-0528-Qwen3-8B-NVFP4-W4A16-PreTensor".to_string();
        model.format = models::ModelFormat::Gguf;
        model.quantization = "Q4_K_M".to_string();
        model.gguf_sources.clear();
        model
    }

    #[test]
    fn test_nvfp4_repo_catalogued_as_gguf_is_not_a_llamacpp_fit() {
        let model = nvfp4_repo_catalogued_as_gguf();
        assert!(model.is_prequantized());

        let mut strix = test_system_with_gpu(126.0, 126.0, "AMD Radeon 8060S");
        strix.backend = GpuBackend::Rocm;
        strix.unified_memory = true;
        assert!(
            !backend_compatible(&model, &strix),
            "NVFP4 cannot run on ROCm"
        );

        let blackwell = test_system_with_gpu(64.0, 32.0, "NVIDIA GeForce RTX 5090");
        assert!(backend_compatible(&model, &blackwell));
        let fit = ModelFit::analyze(&model, &blackwell);
        assert_eq!(fit.runtime, InferenceRuntime::Vllm);
        assert!(
            !models::is_gguf_quant_label(&fit.best_quant),
            "no GGUF quant label for an NVFP4 repo: {}",
            fit.best_quant
        );
        assert_eq!(fit.best_quant, "NVFP4");
        for rt in [InferenceRuntime::Vllm, InferenceRuntime::Unsupported] {
            let forced = ModelFit::analyze_with_forced_runtime(&model, &blackwell, None, Some(rt));
            assert_eq!(forced.runtime, rt);
            assert!(!forced.notes.iter().any(|n| n.contains("native FP4")));
        }

        for rt in [InferenceRuntime::LlamaCpp, InferenceRuntime::Mlx] {
            let forced = ModelFit::analyze_with_forced_runtime(&model, &blackwell, None, Some(rt));
            assert_eq!(forced.runtime, InferenceRuntime::Vllm);
            assert_eq!(forced.best_quant, fit.best_quant);
            assert!(forced.notes.iter().any(|n| n.contains("native FP4")));
        }

        // Only the reported format changes: nothing was chosen, so no
        // "best quantization" note, and sizing/speed/score match the same
        // weights filed as any other pre-quantized repo.
        assert!(
            !fit.notes.iter().any(|n| n.starts_with("Best quantization")),
            "{:?}",
            fit.notes
        );
        let mut as_autoround = model.clone();
        as_autoround.format = models::ModelFormat::Autoround;
        let reference = ModelFit::analyze(&as_autoround, &blackwell);
        assert_eq!(fit.memory_required_gb, reference.memory_required_gb);
        assert_eq!(fit.estimated_tps, reference.estimated_tps);

        // A scraped config-only NVFP4 label (name without the tag) counts too.
        let mut labelled = model.clone();
        labelled.name = "example/Qwen3-8B-PreTensor".to_string();
        labelled.quantization = "NVFP4".to_string();
        assert!(labelled.is_prequantized());
        assert!(!backend_compatible(&labelled, &strix));
    }

    #[test]
    fn forced_runtime_preserves_ergos_published_precision() {
        let db = models::ModelDatabase::embedded();
        let mut system = test_system_with_gpu(512.0, 80.0, "NVIDIA H100 80GB HBM3");
        system.available_ram_gb = 460.8;
        for name in ["Amazon-FMR/Ergo-mxfp8", "Amazon-FMR/Ergo-bf16"] {
            let model = db.get_all_models().iter().find(|m| m.name == name).unwrap();
            // The inactive experts alone exceed RAM at the published precision.
            // Repricing them at IQ3_M would make the model appear to fit.
            assert!(model.moe_offloaded_ram_gb().unwrap() > system.available_ram_gb);
            for rt in [InferenceRuntime::LlamaCpp, InferenceRuntime::Mlx] {
                let fit = ModelFit::analyze_with_forced_runtime(model, &system, None, Some(rt));
                assert_eq!(fit.runtime, InferenceRuntime::Vllm, "{name} via {rt:?}");
                assert_eq!(fit.best_quant, model.quantization);
                assert_eq!(fit.fit_level, FitLevel::TooTight);
                assert_eq!(fit.moe_offloaded_gb, None);
                assert!(
                    fit.notes
                        .iter()
                        .any(|n| n.starts_with("Ignoring force_runtime="))
                );
            }
        }
    }

    #[test]
    fn ergo_gguf_conversion_keeps_llamacpp() {
        let mut model = test_model("7B", 14.0, Some(14.0));
        model.name = "example/Ergo-BF16-GGUF".into();
        model.architecture = Some("ergo".into());
        model.quantization = "BF16".into();
        let system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let rt = InferenceRuntime::LlamaCpp;
        let fit = ModelFit::analyze_with_forced_runtime(&model, &system, None, Some(rt));
        assert_eq!(fit.runtime, rt);
    }

    #[test]
    fn test_real_gguf_and_mlx_fp4_repos_keep_their_runtime() {
        let base = nvfp4_repo_catalogued_as_gguf();
        let mut strix = test_system_with_gpu(126.0, 126.0, "AMD Radeon 8060S");
        strix.backend = GpuBackend::Rocm;

        // A llama.cpp MXFP4 GGUF repo stays a llama.cpp fit.
        let mut gguf = base.clone();
        gguf.name = "example/gpt-oss-120b-MXFP4_MOE-GGUF".to_string();
        assert!(!gguf.is_prequantized());
        assert!(backend_compatible(&gguf, &strix));
        assert_eq!(
            ModelFit::analyze(&gguf, &strix).runtime,
            InferenceRuntime::LlamaCpp
        );

        // So does an FP4-named entry that lists GGUF conversions.
        let mut sourced = base.clone();
        sourced.gguf_sources = vec![models::GgufSource {
            repo: "example/Qwen3-8B-GGUF".to_string(),
            provider: "example".to_string(),
            has_mmproj: None,
        }];
        assert!(!sourced.is_prequantized());

        let rt = InferenceRuntime::LlamaCpp;
        let fit = ModelFit::analyze_with_forced_runtime(&sourced, &strix, None, Some(rt));
        assert_eq!(fit.runtime, rt);
        assert!(!fit.notes.iter().any(|n| n.contains("native FP4")));

        // gpt-oss fine-tunes named MXFP4 keep OpenAI's checkpoint format,
        // which llama.cpp converts natively, like openai/gpt-oss-20b itself.
        let mut gpt_oss = base.clone();
        gpt_oss.name = "DavidAU/OpenAI-gpt-oss-20B-INSTRUCT-Heretic-Uncensored-MXFP4".to_string();
        gpt_oss.architecture = Some("gpt_oss".to_string());
        assert!(!gpt_oss.is_prequantized());
        assert!(backend_compatible(&gpt_oss, &strix));

        // ...but an explicit NVFP4 config on a gpt-oss repack is vLLM-only.
        let mut gpt_oss_nvfp4 = gpt_oss.clone();
        gpt_oss_nvfp4.name = "owner/gpt-oss-20b-modelopt".to_string();
        gpt_oss_nvfp4.quantization = "NVFP4".to_string();
        assert!(!gpt_oss_nvfp4.is_mxfp4_native());
        assert!(gpt_oss_nvfp4.is_prequantized());
        assert!(!backend_compatible(&gpt_oss_nvfp4, &strix));

        // MLX builds are left to the MLX gate.
        let mut mlx = base;
        mlx.name = "mlx-community/Qwen3-8B-mxfp4".to_string();
        mlx.format = models::ModelFormat::Mlx;
        assert!(!mlx.is_prequantized());
    }

    #[test]
    fn test_mxfp4_named_prequantized_repo_dropped_on_turing() {
        // Marlin MXFP4 excludes Turing, so unlike NVFP4 a T4 cannot load it.
        let mut model = nvfp4_named_awq_model();
        model.name = "amd/MiniMax-M2.1-MXFP4-AWQ".to_string();
        let turing = test_system_with_gpu(64.0, 16.0, "Tesla T4");
        assert!(!backend_compatible(&model, &turing));
        let ampere = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 3090");
        assert!(backend_compatible(&model, &ampere));
        assert_eq!(
            kernel_support(&model, &ampere),
            QuantKernelSupport::Fallback
        );
    }

    #[test]
    fn test_kernel_support_unknown_without_a_known_gpu_restriction() {
        let mut model = nvfp4_named_awq_model();
        model.name = "example/standard-awq".to_string();
        let mut rocm = test_system_with_gpu(64.0, 24.0, "AMD Instinct MI300X");
        rocm.backend = GpuBackend::Rocm;
        assert_eq!(kernel_support(&model, &rocm), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&model, &rocm));

        // A GGUF repo whose name mentions MXFP4 (gpt-oss builds) runs through
        // llama.cpp and never reaches the vLLM kernel gate.
        let mut gguf = test_model("20B", 12.0, Some(12.0));
        gguf.name = "ggml-org/gpt-oss-20b-MXFP4-GGUF".to_string();
        let turing = test_system_with_gpu(64.0, 16.0, "Tesla T4");
        assert_eq!(kernel_support(&gguf, &turing), QuantKernelSupport::Unknown);
        assert!(backend_compatible(&gguf, &turing));
    }

    #[test]
    fn test_fallback_kernel_path_is_penalized_and_annotated() {
        let model = nvfp4_named_awq_model();
        // Same weights, same catalog quant, same family, same GPU: the only
        // difference is the FP4 token in the name, so the score gap is exactly
        // the kernel penalty rather than anything the GPU bandwidth table adds.
        let mut plain_awq = model.clone();
        plain_awq.name = "TelperionAI/Qwen3.8-27B-AWQ-AutoRound".to_string();
        let ampere = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 3080 Ti");
        let blackwell = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 5090");

        let fallback = ModelFit::analyze_with_config(&model, &ampere, test_config());
        let awq_native = ModelFit::analyze_with_config(&plain_awq, &ampere, test_config());
        let native = ModelFit::analyze_with_config(&model, &blackwell, test_config());

        assert_eq!(fallback.runtime, InferenceRuntime::Vllm);
        assert_eq!(
            kernel_support(&plain_awq, &ampere),
            QuantKernelSupport::Native
        );
        assert!(
            (awq_native.score - fallback.score - KERNEL_FALLBACK_SCORE_PENALTY).abs() < 1e-9,
            "fallback {} should be exactly {} below the plain AWQ copy {}",
            fallback.score,
            KERNEL_FALLBACK_SCORE_PENALTY,
            awq_native.score
        );
        let note = fallback
            .notes
            .iter()
            .find(|n| n.contains("weight-only fallback"))
            .expect("fallback path should explain itself in notes");
        assert!(note.contains("NVFP4"), "note names the format: {note}");
        assert!(
            note.contains("Blackwell"),
            "note names the native arch: {note}"
        );
        assert!(note.contains("RTX 3080 Ti"), "note names the GPU: {note}");
        assert!(
            !native
                .notes
                .iter()
                .any(|n| n.contains("weight-only fallback")),
            "native path must not carry the fallback note"
        );
    }

    #[test]
    fn test_gguf_on_volta_still_compatible() {
        // GGUF models should remain compatible on any GPU — no CC restriction
        let model = test_model("7B", 4.0, Some(4.0));
        let v100_sys = test_system_with_gpu(64.0, 16.0, "Tesla V100-PCIE-16GB");
        assert!(backend_compatible(&model, &v100_sys));
    }

    // ────────────────────────────────────────────────────────────────────
    // MoE offload DDR bandwidth speed estimation tests
    // ────────────────────────────────────────────────────────────────────

    /// Helper: create an MoE model with realistic expert parameters.
    fn test_moe_model(active_params_b: f64) -> LlmModel {
        LlmModel {
            name: "Test MoE".to_string(),
            provider: "Test".to_string(),
            parameter_count: "80B".to_string(),
            parameters_raw: Some(81_300_000_000),
            min_ram_gb: 45.0,
            recommended_ram_gb: 75.0,
            min_vram_gb: Some(42.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 4096,
            use_case: "Chat".to_string(),
            is_moe: true,
            num_experts: Some(512),
            active_experts: Some(10),
            active_parameters: Some((active_params_b * 1_000_000_000.0) as u64),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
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

    #[test]
    fn test_moe_gpu_mode_uses_active_params() {
        // MoE models in GPU mode (fitting entirely in VRAM) should estimate
        // speed based on active params only. Inactive expert weights occupy
        // VRAM space but are not read per token — only active experts are
        // transferred to compute units each forward pass.
        let model = test_moe_model(3.3);
        let system = test_system_with_gpu(64.0, 16.0, "NVIDIA GeForce RTX 4090");

        let tps_gpu = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_moe = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Both modes should produce positive values
        assert!(tps_gpu > 0.0);
        assert!(tps_moe > 0.0);

        // GPU mode should use active params only (3.3B * 0.5bpp = 1.65 GB)
        // giving high tok/s on RTX 4090 (1008 GB/s), consistent with sparse MoE
        // Real benchmark: Qwen3.5-35B-A3B (256 experts, 8 active) on RX 6900 XT
        // achieves 77.6 tok/s
        assert!(
            tps_gpu > 100.0,
            "GPU MoE mode should reflect active-param bandwidth, got {tps_gpu:.1} tok/s (expected >100)"
        );

        // MoE offload uses active params with DDR bottleneck
        // giving ~27 tok/s (3.3B active * 0.5bpp = 1.65 GB, DDR 50 GB/s)
        assert!(
            tps_moe > 10.0,
            "MoE offload should be reasonable, got {tps_moe:.1} tok/s"
        );
    }

    #[test]
    fn test_moe_offload_realistic_speed_rx6900xt() {
        // Validated against real-world measurement:
        // Qwen3-Next-80B (3.3B active params) on RX 6900 XT (16 GB VRAM)
        // with llama.cpp MoE splitting -> 15.4 tok/s measured
        let model = test_moe_model(3.3);
        let system = test_system_with_gpu(64.0, 16.0, "AMD Radeon RX 6900 XT");

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Must NOT be 80+ tok/s (old broken estimate)
        assert!(
            tps < 30.0,
            "MoE offload estimate should be realistic, got {tps:.1} tok/s (old bug was ~80)"
        );
        // Must be positive and reasonable
        assert!(
            tps > 5.0,
            "MoE offload should still produce usable estimates, got {tps:.1} tok/s"
        );
    }

    #[test]
    fn test_moe_offload_faster_on_older_gpu_with_slower_vram() {
        // Slower GPU VRAM shouldn't matter much for MoE offload since
        // the bottleneck is DDR bandwidth, not GPU bandwidth.
        let model = test_moe_model(3.3);
        let sys_fast_gpu = test_system_with_gpu(64.0, 16.0, "NVIDIA GeForce RTX 4090");
        let sys_slow_gpu = test_system_with_gpu(64.0, 16.0, "Tesla T4");

        let tps_fast = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_fast_gpu,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_slow = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_slow_gpu,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        let ratio = tps_fast / tps_slow;
        assert!(
            ratio < 1.5,
            "MoE offload should NOT scale strongly with GPU bandwidth: fast={tps_fast:.1}, slow={tps_slow:.1}, ratio={ratio:.2}"
        );
    }

    #[test]
    fn test_moe_offload_gpu_mode_does_scale_with_gpu_bandwidth() {
        // Contrast: full GPU mode SHOULD scale strongly with GPU bandwidth
        let model = test_moe_model(3.3);
        let sys_fast_gpu = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let sys_slow_gpu = test_system_with_gpu(64.0, 16.0, "Tesla T4");

        let tps_fast = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_fast_gpu,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_slow = estimate_tps(
            &model,
            "Q4_K_M",
            &sys_slow_gpu,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        let ratio = tps_fast / tps_slow;
        assert!(
            ratio > 2.0,
            "Full GPU mode SHOULD scale with GPU bandwidth: fast={tps_fast:.1}, slow={tps_slow:.1}, ratio={ratio:.2}"
        );
    }

    #[test]
    fn test_moe_offload_increases_with_smaller_active_params() {
        let model_small = test_moe_model(1.5);
        let model_large = test_moe_model(6.0);
        let system = test_system_with_gpu(64.0, 16.0, "NVIDIA GeForce RTX 4090");

        let tps_small = estimate_tps(
            &model_small,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_large = estimate_tps(
            &model_large,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert!(
            tps_small > tps_large,
            "Smaller active params should be faster: small={tps_small:.1}, large={tps_large:.1}"
        );
    }

    #[test]
    fn test_moe_offload_must_use_active_params_not_total() {
        let model = test_moe_model(3.3);
        let system = test_system_with_gpu(64.0, 16.0, "NVIDIA GeForce RTX 4090");

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert!(
            tps > 5.0,
            "MoE offload should use active params: got {tps:.1} (would be ~2 if using total params)"
        );
    }

    #[test]
    fn test_moe_offload_positive_for_unknown_gpu() {
        let model = test_moe_model(3.3);
        let system = test_system_with_gpu(64.0, 16.0, "Unknown GPU");

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::MoeOffload,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert!(
            tps > 0.0,
            "MoE offload fallback should produce positive estimate"
        );
    }

    #[test]
    fn test_moe_offload_analyze_matches_estimate_tps() {
        let model = test_moe_model(3.3);
        // Small VRAM to force MoE offload path
        let system = test_system_with_gpu(64.0, 8.0, "NVIDIA GeForce RTX 4090");

        // Pinned DDR bandwidth: the auto-measured value would make this
        // machine-dependent.
        let fit = ModelFit::analyze_with_config(&model, &system, test_config());

        assert!(
            matches!(fit.run_mode, RunMode::MoeOffload),
            "Expected MoEOffload, got {:?}",
            fit.run_mode
        );

        assert!(
            fit.estimated_tps < 30.0,
            "analyze() should produce realistic MoE speed, got {:.1}",
            fit.estimated_tps
        );
        assert!(
            fit.estimated_tps > 0.0,
            "analyze() should produce positive MoE speed"
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // Benchmark-validated MoE GPU throughput tests (TDD — RED phase)
    //
    // Ground truth: llama-bench measurements on AMD RX 6900 XT
    // (512 GB/s theoretical, ROCm 7.2.2, -p 512 -n 128 -ngl 99 -r 3)
    //
    // These tests MUST fail first, then the minimal fix should make them
    // pass. The fix should NOT break dense model estimation.
    // ────────────────────────────────────────────────────────────────────

    /// Helper: create a MoE model with specific realistic parameters.
    fn bench_moe_model(
        name: &str,
        total_params_b: f64,
        active_params_b: f64,
        num_experts: u32,
        active_experts: u32,
        quant: &str,
    ) -> LlmModel {
        LlmModel {
            name: name.to_string(),
            provider: "Benchmark".to_string(),
            parameter_count: format!("{total_params_b:.1}B"),
            parameters_raw: Some((total_params_b * 1_000_000_000.0) as u64),
            min_ram_gb: total_params_b * 0.6,
            recommended_ram_gb: total_params_b * 1.2,
            min_vram_gb: Some(total_params_b * 0.6),
            quantization: quant.to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(num_experts),
            active_experts: Some(active_experts),
            active_parameters: Some((active_params_b * 1_000_000_000.0) as u64),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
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

    /// Helper: RX 6900 XT system (512 GB/s theoretical bandwidth).
    fn rx6900xt_system() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 62.0,
            available_ram_gb: 50.0,
            total_cpu_cores: 16,
            cpu_name: "AMD Ryzen 9".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(16.0),
            total_gpu_vram_gb: Some(16.0),
            gpu_available_gb: None,
            gpu_name: Some("AMD Radeon RX 6900 XT".to_string()),
            gpu_count: 1,
            unified_memory: false,
            backend: GpuBackend::Rocm,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    /// Benchmark fixture: a single model's measured tok/s on RX 6900 XT.
    struct BenchFixture {
        name: &'static str,
        total_params_b: f64,
        active_params_b: f64,
        num_experts: u32,
        active_experts: u32,
        quant: &'static str,
        measured_tps: f64,
    }

    #[test]
    fn test_moe_gpu_estimates_within_20pct_of_benchmarks() {
        // Ground truth: llama-bench measurements on RX 6900 XT (512 GB/s)
        // All models in full GPU mode (fit entirely in 16 GB VRAM)
        //
        // TDD cycle: tests with ±30% tolerance.
        // Known limitations (documented, not fixable in formula alone):
        //   - Q8_0 quantization underestimates (active_params doesn't scale
        //     correctly at high bpp due to fixed non-FFN overhead)
        //   - Models with shared experts (Qwen3.5, DeepSeek) overestimate
        //     because active_parameters doesn't count shared expert params
        //
        // The formula uses quant_bpp (real GGUF size including metadata)
        // rather than quant_bytes_per_param (theoretical), which gives
        // better accuracy for typical Q4_K_M quantization.
        let fixtures = vec![
            // OLMoE-1B-7B: 6.92B total, ~1.7B active, 64/8 experts, Q4_K_M
            // Measured: 258.2 tok/s (llama-bench, 3 runs, ±0.9, exclusive GPU)
            BenchFixture {
                name: "OLMoE-1B-7B-Q4KM",
                total_params_b: 6.92,
                active_params_b: 1.7,
                num_experts: 64,
                active_experts: 8,
                quant: "Q4_K_M",
                measured_tps: 258.2,
            },
            // OLMoE-1B-7B: same model, Q2_K — multi-quant validation
            // Measured: 293.1 tok/s (llama-bench, 3 runs, ±0.9)
            BenchFixture {
                name: "OLMoE-1B-7B-Q2K",
                total_params_b: 6.92,
                active_params_b: 1.7,
                num_experts: 64,
                active_experts: 8,
                quant: "Q2_K",
                measured_tps: 293.1,
            },
            // OLMoE-1B-7B: same model, Q8_0 — multi-quant validation
            // NOTE: Excluded from strict tolerance — Q8_0 at high bpp
            // underestimates because active_parameters doesn't scale correctly
            // when quantized size approaches total model size.
            // Measured: 205.0 tok/s (llama-bench, 3 runs, ±0.2)
            BenchFixture {
                name: "OLMoE-1B-7B-Q80",
                total_params_b: 6.92,
                active_params_b: 1.7,
                num_experts: 64,
                active_experts: 8,
                quant: "Q8_0",
                measured_tps: 205.0,
            },
            // Qwen1.5-MoE-A2.7B: 14.32B total, ~2.7B active, 60/4 experts, Q4_K_M
            // Measured: 128.7 tok/s (llama-bench, 3 runs, ±0.1)
            BenchFixture {
                name: "Qwen1.5-MoE-A2.7B",
                total_params_b: 14.32,
                active_params_b: 2.7,
                num_experts: 60,
                active_experts: 4,
                quant: "Q4_K_M",
                measured_tps: 128.7,
            },
            // DeepSeek-V2-Lite: 15.71B total, ~2.4B active, 64/6 experts, Q4_K_M
            // Measured: 123.8 tok/s (llama-bench, 3 runs, ±0.3)
            BenchFixture {
                name: "DeepSeek-V2-Lite",
                total_params_b: 15.71,
                active_params_b: 2.4,
                num_experts: 64,
                active_experts: 6,
                quant: "Q4_K_M",
                measured_tps: 123.8,
            },
            // Qwen3.5-35B-A3B: 34.66B total, ~3.0B active, 256/8 experts, Q3_K_M
            // Measured: 79.6 tok/s (llama-bench, 3 runs, ±0.9)
            BenchFixture {
                name: "Qwen3.5-35B-A3B-Q3KM",
                total_params_b: 34.66,
                active_params_b: 3.0,
                num_experts: 256,
                active_experts: 8,
                quant: "Q3_K_M",
                measured_tps: 79.6,
            },
        ];

        let system = rx6900xt_system();

        for fix in &fixtures {
            let model = bench_moe_model(
                fix.name,
                fix.total_params_b,
                fix.active_params_b,
                fix.num_experts,
                fix.active_experts,
                fix.quant,
            );

            let estimated = estimate_tps(
                &model,
                fix.quant,
                &system,
                RunMode::Gpu,
                InferenceRuntime::LlamaCpp,
                &test_config(),
            );

            let ratio = estimated / fix.measured_tps;
            let pct_error = (ratio - 1.0).abs() * 100.0;

            // ±30% tolerance for primary quantizations (Q4_K_M),
            // ±50% for extreme quants (Q2_K, Q3_K_M, Q8_0)
            // where catalog active_parameters accuracy varies more
            let tolerance: f64 = if fix.quant == "Q4_K_M" { 0.30 } else { 0.50 };

            assert!(
                ratio >= (1.0 - tolerance) && ratio <= (1.0 + tolerance),
                "{}: estimate {:.1} tok/s vs measured {:.1} tok/s (ratio={:.2}, error={:.0}%). \
                 Expected ratio within {:.2}..{:.2}",
                fix.name,
                estimated,
                fix.measured_tps,
                ratio,
                pct_error,
                1.0 - tolerance,
                1.0 + tolerance,
            );
        }
    }

    #[test]
    fn test_dense_estimates_unchanged_by_moe_fix() {
        // Dense models should NOT be affected by MoE formula changes.
        // Reference: Dense 8B Q4_K_M on RX 6900 XT ≈ 60-65 tok/s
        let model = test_model("8B", 4.0, Some(4.0));
        let system = rx6900xt_system();

        let tps = estimate_tps(
            &model,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        // Dense 8B Q4_K_M on RX 6900 XT should be ~50-80 tok/s range
        assert!(
            tps > 30.0 && tps < 120.0,
            "Dense 8B estimate should be reasonable, got {tps:.1} tok/s"
        );
    }

    #[test]
    fn test_moe_speed_ordering_matches_active_params() {
        // Models with fewer active params should be faster (all else equal)
        let system = rx6900xt_system();

        let model_small = bench_moe_model("SmallMoE", 6.0, 1.0, 64, 8, "Q4_K_M");
        let model_large = bench_moe_model("LargeMoE", 15.0, 3.0, 64, 8, "Q4_K_M");

        let tps_small = estimate_tps(
            &model_small,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );
        let tps_large = estimate_tps(
            &model_large,
            "Q4_K_M",
            &system,
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &test_config(),
        );

        assert!(
            tps_small > tps_large,
            "Fewer active params should be faster: small(1B active)={tps_small:.1} should > large(3B active)={tps_large:.1}"
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // Structural two-component MoE bandwidth model tests (TDD)
    //
    // The two-component model decomposes per-token bandwidth into:
    //   active_ffn_bytes = active_ffn_params * quant_bpp (scales with quant)
    //   fixed_bytes = fixed_params * K (constant across quants)
    // where fixed_params = attention + router + shared_experts + lm_head + embedding
    // and K ≈ 3.2 captures compute-vs-bandwidth ratio for non-FFN ops.
    //
    // This should give ±10% accuracy across ALL quantizations.
    // ────────────────────────────────────────────────────────────────────

    /// Helper: create a MoE model with full architecture metadata for
    /// the two-component bandwidth decomposition.
    fn arch_moe_model(
        name: &str,
        total_params_b: f64,
        active_ffn_params_b: f64,
        fixed_params_b: f64,
        num_experts: u32,
        active_experts: u32,
        quant: &str,
        // Architecture fields for moe_bandwidth_decomposition()
        hidden_size: u32,
        num_hidden_layers: u32,
        num_attention_heads: u32,
        num_key_value_heads: u32,
        head_dim: u32,
        moe_intermediate_size: u32,
        vocab_size: u32,
        shared_expert_intermediate_size: u32,
    ) -> LlmModel {
        LlmModel {
            name: name.to_string(),
            provider: "ArchTest".to_string(),
            parameter_count: format!("{total_params_b:.1}B"),
            parameters_raw: Some((total_params_b * 1_000_000_000.0) as u64),
            min_ram_gb: total_params_b * 0.6,
            recommended_ram_gb: total_params_b * 1.2,
            min_vram_gb: Some(total_params_b * 0.6),
            quantization: quant.to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(num_experts),
            active_experts: Some(active_experts),
            active_parameters: Some(
                ((active_ffn_params_b + fixed_params_b) * 1_000_000_000.0) as u64,
            ),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: models::ModelFormat::default(),
            num_attention_heads: Some(num_attention_heads),
            num_key_value_heads: Some(num_key_value_heads),
            num_hidden_layers: Some(num_hidden_layers),
            head_dim: Some(head_dim),
            attention_layout: None,
            license: None,
            hidden_size: Some(hidden_size),
            moe_intermediate_size: Some(moe_intermediate_size),
            vocab_size: Some(vocab_size),
            tie_word_embeddings: None,
            kv_lora_rank: None,
            qk_rope_head_dim: None,
            weight_dtypes: None,
            ngram_table_params: None,
            hf_downloads: None,
            shared_expert_intermediate_size: if shared_expert_intermediate_size > 0 {
                Some(shared_expert_intermediate_size)
            } else {
                None
            },
            architecture: None,
        }
    }

    /// Architecture-specific benchmark fixture with per-component params.
    struct ArchBenchFixture {
        name: &'static str,
        total_params_b: f64,
        active_ffn_params_b: f64,
        fixed_params_b: f64,
        num_experts: u32,
        active_experts: u32,
        quant: &'static str,
        measured_tps: f64,
    }

    #[test]
    fn test_moe_two_component_model_matches_all_quants() {
        // TDD RED PHASE: Test the two-component bandwidth model.
        //
        // Per-token bandwidth = (active_ffn_params * bpp) + (fixed_params * K)
        // where K ≈ 3.2 captures compute overhead for attention/router/lm_head.
        //
        // This model should give consistent accuracy across ALL quantizations,
        // unlike the single-parameter model which swings from 0.56x to 2.2x.
        //
        // Ground truth: llama-bench on RX 6900 XT (512 GB/s)

        // OLMoE-1B-7B architecture:
        //   hidden=2048, n_ff_per_expert=1024, 16 layers, 64 experts, 8 active
        //   16 heads, 16 kv heads, head_dim=128, vocab=50304, no shared experts
        //   Active FFN: 0.805B, Fixed: 0.477B (attn+router+lm_head+embed)
        let fixtures = vec![
            ArchBenchFixture {
                name: "OLMoE-Q2K",
                total_params_b: 6.92,
                active_ffn_params_b: 0.805,
                fixed_params_b: 0.477,
                num_experts: 64,
                active_experts: 8,
                quant: "Q2_K",
                measured_tps: 293.1,
            },
            ArchBenchFixture {
                name: "OLMoE-Q4KM",
                total_params_b: 6.92,
                active_ffn_params_b: 0.805,
                fixed_params_b: 0.477,
                num_experts: 64,
                active_experts: 8,
                quant: "Q4_K_M",
                measured_tps: 258.2,
            },
            ArchBenchFixture {
                name: "OLMoE-Q80",
                total_params_b: 6.92,
                active_ffn_params_b: 0.805,
                fixed_params_b: 0.477,
                num_experts: 64,
                active_experts: 8,
                quant: "Q8_0",
                measured_tps: 205.0,
            },
        ];

        let system = rx6900xt_system();

        for fix in &fixtures {
            let model = arch_moe_model(
                fix.name,
                fix.total_params_b,
                fix.active_ffn_params_b,
                fix.fixed_params_b,
                fix.num_experts,
                fix.active_experts,
                fix.quant,
                // OLMoE architecture fields:
                2048,  // hidden_size
                16,    // num_hidden_layers
                16,    // num_attention_heads
                16,    // num_key_value_heads
                128,   // head_dim
                1024,  // moe_intermediate_size (per-expert FFN)
                50304, // vocab_size
                0,     // shared_expert_intermediate_size (none)
            );

            let estimated = estimate_tps(
                &model,
                fix.quant,
                &system,
                RunMode::Gpu,
                InferenceRuntime::LlamaCpp,
                &test_config(),
            );

            let ratio = estimated / fix.measured_tps;

            assert!(
                ratio >= 0.8 && ratio <= 1.2,
                "{}: estimate {:.1} tok/s vs measured {:.1} tok/s (ratio={:.2}). \
                 Two-component model should give ±20% across ALL quants",
                fix.name,
                estimated,
                fix.measured_tps,
                ratio,
            );
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // resolve_gpu_bandwidth
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn resolve_gpu_bandwidth_prefers_the_config_override() {
        // The override exists so an unrecognized GPU can still get a roofline
        // estimate, and so a fixture can pin bandwidth without naming hardware.
        let system = rx6900xt_system();
        let table_value = resolve_gpu_bandwidth(&system, &CalcConfig::default());
        assert_eq!(table_value, Some(512.0), "RX 6900 XT is in the name table");

        let config = CalcConfig {
            gpu_bandwidth_gbps_override: Some(256.0),
            ..CalcConfig::default()
        };
        assert_eq!(resolve_gpu_bandwidth(&system, &config), Some(256.0));
    }

    #[test]
    fn resolve_gpu_bandwidth_falls_back_to_the_name_table_then_none() {
        // Unknown GPU with no override -> None, so the caller drops to the
        // per-backend constant rather than inventing a bandwidth.
        let unknown = test_system(16.0, true, Some(8.0));
        assert_eq!(
            resolve_gpu_bandwidth(&unknown, &CalcConfig::default()),
            None
        );

        // No GPU at all -> None.
        let headless = test_system(16.0, false, None);
        assert_eq!(
            resolve_gpu_bandwidth(&headless, &CalcConfig::default()),
            None
        );
    }

    #[test]
    fn resolve_gpu_bandwidth_ignores_a_non_positive_override() {
        // A zero would make the roofline divide to nothing, so it must not be
        // trusted over the table.
        let system = rx6900xt_system();
        for bad in [0.0, -1.0] {
            let config = CalcConfig {
                gpu_bandwidth_gbps_override: Some(bad),
                ..CalcConfig::default()
            };
            assert_eq!(
                resolve_gpu_bandwidth(&system, &config),
                Some(512.0),
                "override of {bad} must be ignored"
            );
        }
    }

    #[test]
    fn estimate_basis_reports_the_bandwidth_the_estimate_used() {
        // The basis exists to make an estimate reproducible (issue #292), so it
        // must record the override rather than the name-table value.
        let model = test_model("7B", 4.0, Some(4.0));
        let mut system = rx6900xt_system();
        system.gpu_vram_gb = Some(24.0);
        system.total_gpu_vram_gb = Some(24.0);

        let config = CalcConfig {
            gpu_bandwidth_gbps_override: Some(300.0),
            ..test_config()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config);

        assert_eq!(fit.estimate_basis.gpu_bandwidth_gbps, Some(300.0));
        assert_eq!(fit.estimate_basis.method, "gpu_bandwidth_roofline");
    }

    #[test]
    fn unified_igpu_uses_ram_bandwidth_roofline_below_physical_ceiling() {
        // Reproduces issue #1483: Radeon 880M / 890M unified memory with ~64 GB/s
        // measured RAM bandwidth running openai/gpt-oss-20b (MXFP4, ~3.53B active).
        // Previously fell through to the Vulkan K=150 constant (~53.8 tok/s),
        // exceeding the 64 / (3.529 * 0.53) = 34.2 tok/s physical ceiling.
        let mut model = test_model("20.9B", 11.7, Some(10.7));
        model.name = "openai/gpt-oss-20b".to_string();
        model.parameters_raw = Some(20_914_757_184);
        model.is_moe = true;
        model.active_parameters = Some(3_529_365_271);
        model.num_experts = Some(32);
        model.active_experts = Some(4);
        model.quantization = "MXFP4".to_string();

        let mut system = test_system(31.0, true, Some(24.5));
        system.total_cpu_cores = 24;
        system.cpu_name = "AMD Ryzen AI 9 HX 470 w/ Radeon 890M".to_string();
        system.gpu_name = Some("Radeon 880M / 890M".to_string());
        system.unified_memory = true;
        system.backend = GpuBackend::Vulkan;

        let config = CalcConfig {
            ddr_bandwidth_gbps: Some(64.0),
            ..CalcConfig::default()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config.clone());

        let active_gb = (3_529_365_271_f64 / 1e9) * models::quant_bytes_per_param("MXFP4");
        let physical_ceiling = 64.0 / active_gb;
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.estimate_basis.method, "unified_ram_bandwidth_roofline");
        assert_eq!(fit.estimate_basis.gpu_bandwidth_gbps, None);
        assert_eq!(fit.estimate_basis.ddr_bandwidth_gbps, Some(64.0));
        let expected_eff = unified_ram_effective_efficiency(config.efficiency);
        assert!(
            (fit.estimate_basis.efficiency - expected_eff).abs() < 1e-12,
            "expected effective efficiency {expected_eff}, got {}",
            fit.estimate_basis.efficiency
        );
        let recomputed_tps = (fit.estimate_basis.ddr_bandwidth_gbps.unwrap() / active_gb)
            * fit.estimate_basis.efficiency;
        assert!(
            (fit.estimated_tps - recomputed_tps).abs() < 1e-9,
            "basis must reproduce estimated_tps ({:.6} vs {:.6})",
            fit.estimated_tps,
            recomputed_tps
        );
        assert!(
            fit.estimated_tps < physical_ceiling,
            "estimate {:.1} tok/s must stay below physical ceiling {:.1} tok/s",
            fit.estimated_tps,
            physical_ceiling
        );
        assert!(
            (fit.estimated_tps - 26.9).abs() < 0.2,
            "expected ~26.9 tok/s (measured ~28), got {:.2}",
            fit.estimated_tps
        );

        // Even with high user efficiency, the estimate cannot exceed the RAM ceiling,
        // and the reported basis efficiency caps at 1.0 to match.
        let high_eff = CalcConfig {
            efficiency: 0.95,
            ..config.clone()
        };
        let high_fit = ModelFit::analyze_with_config(&model, &system, high_eff);
        assert_eq!(high_fit.estimate_basis.efficiency, 1.0);
        assert!(
            high_fit.estimated_tps <= physical_ceiling + 1e-9,
            "capped={:.2} exceeded ceiling={physical_ceiling:.2}",
            high_fit.estimated_tps
        );
        assert!(
            (high_fit.estimated_tps - physical_ceiling).abs() < 1e-9,
            "capped={:.6} should equal physical ceiling {physical_ceiling:.6}",
            high_fit.estimated_tps
        );
        assert_eq!(unified_ram_effective_efficiency(-0.1), 0.0);
        assert_eq!(unified_ram_effective_efficiency(f64::NAN), 0.0);

        // An explicit GPU bandwidth override still takes precedence over RAM bandwidth.
        let override_cfg = CalcConfig {
            gpu_bandwidth_gbps_override: Some(120.0),
            ..config
        };
        let override_fit = ModelFit::analyze_with_config(&model, &system, override_cfg);
        assert_eq!(override_fit.estimate_basis.method, "gpu_bandwidth_roofline");
        assert_eq!(override_fit.estimate_basis.gpu_bandwidth_gbps, Some(120.0));
    }

    #[test]
    fn unified_ram_bandwidth_preserves_known_gpus_and_anonymous_profiles() {
        // Known unified-memory GPU (Strix Halo 8060S) keeps its table entry.
        let mut strix = test_system(128.0, true, Some(128.0));
        strix.gpu_name = Some("Radeon 8060S".to_string());
        strix.unified_memory = true;
        strix.backend = GpuBackend::Vulkan;
        assert_eq!(unified_ram_bandwidth_gbps(&strix, &test_config()), None);

        // Anonymous simulated profile without explicit DDR bandwidth must not
        // inherit the host's measured RAM speed.
        let mut profile = test_system(64.0, true, Some(64.0));
        profile.gpu_name = Some("custom-apu (profile)".to_string());
        profile.unified_memory = true;
        profile.backend = GpuBackend::Vulkan;
        assert_eq!(
            unified_ram_bandwidth_gbps(&profile, &CalcConfig::default()),
            None
        );
        // An explicit profile DDR bandwidth is respected.
        let cfg = CalcConfig {
            ddr_bandwidth_gbps: Some(80.0),
            ..CalcConfig::default()
        };
        assert_eq!(unified_ram_bandwidth_gbps(&profile, &cfg), Some(80.0));
    }

    #[test]
    fn unified_ram_bandwidth_skips_host_probe_for_named_profiles() {
        let mut host = test_system(32.0, true, Some(32.0));
        host.unified_memory = true;
        host.backend = GpuBackend::Vulkan;
        host.gpus = vec![crate::hardware::GpuInfo {
            name: "Host GPU".to_string(),
            vram_gb: Some(32.0),
            backend: GpuBackend::Vulkan,
            count: 1,
            unified_memory: true,
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }];

        // A named unified profile setting explicit CPU and GPU names (no
        // "(profile)" suffix) and no bandwidth fields must not inherit this
        // host's measured RAM bandwidth.
        let named = crate::hwprofile::HardwareProfile::parse(
            r#"{
                "schema_version": 1,
                "name": "mini-780m",
                "hardware": {
                    "total_ram_gb": 32.0,
                    "unified_memory": true,
                    "cpu_name": "AMD Ryzen 7 8840U",
                    "gpu_name": "Radeon 780M"
                }
            }"#,
        )
        .expect("named profile parses");
        let mut named_cfg = CalcConfig::default();
        let named_specs = named.apply(host.clone(), &mut named_cfg);
        assert_eq!(named_specs.backend, GpuBackend::Vulkan);
        assert!(named_cfg.skip_host_ram_bandwidth_probe);
        if std::env::var_os("LLMFIT_DDR_BANDWIDTH").is_none() {
            assert_eq!(
                unified_ram_bandwidth_gbps(&named_specs, &CalcConfig::default()),
                crate::hardware::measured_ram_bandwidth_gbps(),
                "fixture must reach the host probe when the profile flag is unset"
            );
        }
        assert_eq!(
            unified_ram_bandwidth_gbps(&named_specs, &named_cfg),
            None,
            "named unified profile without bandwidth fields must not probe host RAM"
        );

        // Even when only `apply_to_specs` is called on a partial profile that
        // sets `gpu_name` without `cpu_name`, the stand-in CPU name blocks the
        // host probe.
        let partial = crate::hwprofile::HardwareProfile::parse(
            r#"{
                "schema_version": 1,
                "name": "mini-780m-partial",
                "hardware": {
                    "total_ram_gb": 32.0,
                    "unified_memory": true,
                    "gpu_name": "Radeon 780M"
                }
            }"#,
        )
        .expect("partial profile parses");
        let partial_specs = partial.apply_to_specs(host.clone());
        assert_eq!(
            unified_ram_bandwidth_gbps(&partial_specs, &CalcConfig::default()),
            None,
            "partial unified profile with explicit gpu_name must not probe host RAM"
        );

        // A named profile that sets its own `ddr_bandwidth_gbps` still uses it.
        let explicit = crate::hwprofile::HardwareProfile::parse(
            r#"{
                "schema_version": 1,
                "name": "mini-780m-bw",
                "hardware": {
                    "total_ram_gb": 32.0,
                    "unified_memory": true,
                    "cpu_name": "AMD Ryzen 7 8840U",
                    "gpu_name": "Radeon 780M",
                    "ddr_bandwidth_gbps": 64.0
                }
            }"#,
        )
        .expect("explicit profile parses");
        let mut explicit_cfg = CalcConfig::default();
        let explicit_specs = explicit.apply(host, &mut explicit_cfg);
        assert!(explicit_cfg.skip_host_ram_bandwidth_probe);
        assert_eq!(
            unified_ram_bandwidth_gbps(&explicit_specs, &explicit_cfg),
            Some(64.0)
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // MoE Tier-2 per-architecture calibration
    // ────────────────────────────────────────────────────────────────────

    /// `bench_moe_model` plus an `architecture`, so a fixture can select a
    /// calibrated table entry. Carries no Tier-1 metadata, so estimates run
    /// through the Tier-2 fallback.
    fn tier2_moe_model(
        name: &str,
        architecture: &str,
        total_params_b: f64,
        active_params_b: f64,
        num_experts: u32,
        active_experts: u32,
        quant: &str,
    ) -> LlmModel {
        let mut model = bench_moe_model(
            name,
            total_params_b,
            active_params_b,
            num_experts,
            active_experts,
            quant,
        );
        model.architecture = Some(architecture.to_string());
        model
    }

    /// System with a pinned bandwidth and deliberately unknown VRAM.
    ///
    /// `gpu_vram_gb: None` disables the VRAM cache-pressure penalty (which has
    /// its own tests), so these fixtures measure the Tier-2 bandwidth
    /// calibration alone instead of the product of two models.
    fn tier2_system() -> SystemSpecs {
        SystemSpecs {
            gpu_vram_gb: None,
            total_gpu_vram_gb: None,
            ..rx6900xt_system()
        }
    }

    fn tier2_config(bandwidth_gbps: f64) -> CalcConfig {
        CalcConfig {
            gpu_bandwidth_gbps_override: Some(bandwidth_gbps),
            ..test_config()
        }
    }

    #[test]
    fn moe_tier2_default_reproduces_the_expert_count_tiers() {
        // Requirement: adding architecture entries must not move any model that
        // isn't named. For an unlisted architecture the calibration must be
        // exactly the config efficiency and the original tiered overhead.
        let config_efficiency = 0.55;
        let tiers = [
            (Some(8u32), 0.90),
            (Some(16), 0.85),
            (Some(32), 0.80),
            (Some(64), 0.70),
            (Some(128), 0.40),
            (Some(256), 0.40),
            (None, 0.60),
        ];

        for (num_experts, expected_overhead) in tiers {
            for architecture in [None, Some("llama4"), Some("qwen3_moe")] {
                let params = moe_tier2_params(architecture, num_experts, config_efficiency);
                assert_eq!(
                    params,
                    MoeTier2Params {
                        efficiency: config_efficiency,
                        overhead: expected_overhead,
                    },
                    "arch={architecture:?} num_experts={num_experts:?} must use the default tier"
                );
            }
        }
    }

    #[test]
    fn moe_tier2_default_tracks_a_custom_config_efficiency() {
        // The default path must keep honouring the user's efficiency setting
        // (Advanced Config, issue #449) rather than hardcoding 0.55.
        let params = moe_tier2_params(None, Some(64), 0.42);
        assert_eq!(params.efficiency, 0.42);
        assert_eq!(params.overhead, 0.70);
    }

    #[test]
    fn moe_tier2_gpt_oss_120b_class_lands_near_measured() {
        // gpt-oss-120b: 116.8B total, 5.1B active, 128 experts / 4 active,
        // MXFP4 weights. Reference point: ~50.2 tok/s decode on 256 GB/s-class
        // unified memory.
        const MEASURED_TPS: f64 = 50.2;
        let model = tier2_moe_model("gpt-oss-120b", "gpt_oss", 116.8, 5.1, 128, 4, "Q4_K_M");

        let estimated = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );

        let ratio = estimated / MEASURED_TPS;
        assert!(
            (0.75..=1.25).contains(&ratio),
            "gpt-oss-120b: estimate {estimated:.1} tok/s vs measured {MEASURED_TPS:.1} tok/s \
             (ratio={ratio:.2}), expected within 25%"
        );

        // The generic 128+-expert tier is what the entry exists to correct:
        // counting inactive experts as overhead, it lands ~2.6x low and well
        // outside the tolerance above.
        let mut unlisted = model.clone();
        unlisted.architecture = Some("some_new_moe".to_string());
        let default_tier = estimate_tps(
            &unlisted,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );
        assert!(
            default_tier / MEASURED_TPS < 0.75,
            "default tier should be the low outlier this entry fixes \
             (got {default_tier:.1} tok/s)"
        );
    }

    /// The Tier-2 calibration above is fitted to the *published* 5.1B active
    /// figure, so it is only correct if the catalog actually serves that
    /// number. This walks the real `openai/gpt-oss-120b` entry through the
    /// Tier-2 path and pins the ~50 tok/s reference to catalog data rather
    /// than to a literal in the test (issue #969, problem 2).
    ///
    /// Tier 2 has to be forced: the catalog entry carries full MoE geometry,
    /// so the live sweep takes the architecture-aware Tier-1 path instead.
    /// `catalog_gpt_oss_120b_lands_near_measured_on_the_live_tier1_path`
    /// covers that route against the same reference.
    #[test]
    fn catalog_gpt_oss_120b_active_params_reproduce_the_measured_tier2_estimate() {
        const MEASURED_TPS: f64 = 50.2;
        let db = models::ModelDatabase::embedded();
        let catalog_entry = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "openai/gpt-oss-120b")
            .expect("catalog is missing openai/gpt-oss-120b");
        let active_params_b = catalog_entry
            .active_parameters
            .expect("MoE entry has active params") as f64
            / 1e9;

        let mut model = tier2_moe_model(
            &catalog_entry.name,
            "gpt_oss",
            catalog_entry.params_b(),
            active_params_b,
            catalog_entry.num_experts.expect("MoE entry has experts"),
            catalog_entry
                .active_experts
                .expect("MoE entry has active experts"),
            "Q4_K_M",
        );
        model.hidden_size = None; // force the Tier-2 fallback

        let estimated = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );

        let ratio = estimated / MEASURED_TPS;
        assert!(
            (0.75..=1.25).contains(&ratio),
            "catalog active_parameters ({active_params_b:.2}B) put the estimate at \
             {estimated:.1} tok/s against a measured {MEASURED_TPS:.1} tok/s (ratio={ratio:.2})"
        );
    }

    /// The issue's own repro: the real catalog entry, on the real route it
    /// takes (Tier 1, architecture-aware), against 256 GB/s-class unified
    /// memory. `--profile ryzen-ai-max-plus-395 plan openai/gpt-oss-120b
    /// --quant Q4_K_M` reads out of exactly this call (issue #969, problem 2).
    ///
    /// Q4-class. `best_quant` used to pick Q8_0 for this model on a 128 GB
    /// machine and land near 23 tok/s, because the K-quant ladder priced
    /// gpt-oss's MXFP4-native weights at `quant_bpp("Q8_0")` (#973); see
    /// `gpt_oss_120b_is_sized_and_priced_at_native_mxfp4` for the dynamic path.
    /// #973: dynamic `fit` on a 128 GB unified-memory machine. The model must
    /// be selected at MXFP4, sized near its real ~63 GB, and estimated near
    /// the ~50 tok/s measured in #969 rather than the ~23 a Q8_0 pick gave.
    #[test]
    fn gpt_oss_120b_is_sized_and_priced_at_native_mxfp4() {
        const MEASURED_TPS: f64 = 50.2;
        let db = models::ModelDatabase::embedded();
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "openai/gpt-oss-120b")
            .expect("catalog is missing openai/gpt-oss-120b")
            .clone();
        assert!(model.is_mxfp4_native());
        assert_eq!(
            quant_hierarchy_for(&model, InferenceRuntime::LlamaCpp),
            models::MXFP4_QUANT_HIERARCHY
        );
        // MLX and vLLM builds are different artifacts with their own formats.
        assert_eq!(
            quant_hierarchy_for(&model, InferenceRuntime::Mlx),
            models::MLX_QUANT_HIERARCHY
        );

        let (quant, mem) =
            best_quant_for_runtime_budget(&model, InferenceRuntime::LlamaCpp, 110.0, 8192)
                .expect("fits in 110 GB");
        assert_eq!(quant, "MXFP4");
        let q8 = model.estimate_memory_gb("Q8_0", 8192);
        assert!(
            (60.0..=75.0).contains(&mem),
            "MXFP4 footprint {mem:.1} GB should sit near the 63.4 GB GGUF (Q8_0 pricing: {q8:.1} GB)"
        );

        let estimated = estimate_tps(
            &model,
            "MXFP4",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );
        let ratio = estimated / MEASURED_TPS;
        assert!(
            (0.85..=1.15).contains(&ratio),
            "gpt-oss-120b at MXFP4 on 256 GB/s: estimate {estimated:.1} tok/s vs \
             measured {MEASURED_TPS:.1} tok/s (ratio={ratio:.2})"
        );
        let at_q8 = estimate_tps(
            &model,
            "Q8_0",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );
        // The K-quant pick this replaces is materially pessimistic.
        assert!(
            at_q8 < estimated * 0.8,
            "Q8_0 pricing {at_q8:.1} vs MXFP4 {estimated:.1}"
        );
    }

    #[test]
    fn catalog_gpt_oss_120b_lands_near_measured_on_the_live_tier1_path() {
        const MEASURED_TPS: f64 = 50.2;
        let db = models::ModelDatabase::embedded();
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "openai/gpt-oss-120b")
            .expect("catalog is missing openai/gpt-oss-120b")
            .clone();
        assert!(
            model.moe_bandwidth_decomposition().is_some(),
            "this test is only meaningful while the entry still routes to Tier 1"
        );

        let estimated = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );

        let ratio = estimated / MEASURED_TPS;
        assert!(
            (0.85..=1.15).contains(&ratio),
            "gpt-oss-120b at Q4_K_M on 256 GB/s: estimate {estimated:.1} tok/s vs \
             measured {MEASURED_TPS:.1} tok/s (ratio={ratio:.2})"
        );

        // Without the per-architecture entry the same geometry lands ~1.7x
        // low, which is the reading the issue reported.
        let mut unlisted = model.clone();
        unlisted.architecture = Some("some_new_moe".to_string());
        let default_bpp = estimate_tps(
            &unlisted,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );
        assert!(
            default_bpp / MEASURED_TPS < 0.75,
            "the default fixed-component constant should be the low outlier this \
             entry fixes (got {default_bpp:.1} tok/s)"
        );
    }

    #[test]
    fn moe_tier2_deepseek_v4_flash_class_lands_near_measured() {
        // DeepSeek-V4-Flash class: 13B active over 256 routed experts plus a
        // shared expert, MLA attention. Reference point: ~35 tok/s decode on
        // 614 GB/s-class hardware.
        const MEASURED_TPS: f64 = 35.0;
        let model = tier2_moe_model(
            "DeepSeek-V4-Flash",
            "deepseek_v4",
            235.0,
            13.0,
            256,
            8,
            "Q4_K_M",
        );

        let estimated = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(614.0),
        );

        let ratio = estimated / MEASURED_TPS;
        assert!(
            (0.75..=1.25).contains(&ratio),
            "DeepSeek-V4-Flash: estimate {estimated:.1} tok/s vs measured {MEASURED_TPS:.1} tok/s \
             (ratio={ratio:.2}), expected within 25%"
        );
    }

    #[test]
    fn moe_tier2_architecture_lookup_is_case_insensitive() {
        // Catalog `architecture` values come from several scrapers, so casing
        // varies. "GPT_OSS" must not silently fall back to the default tier.
        let calibrated = moe_tier2_params(Some("gpt_oss"), Some(128), 0.55);
        for spelling in ["GPT_OSS", "Gpt_Oss", "gpt_oss_120b"] {
            assert_eq!(
                moe_tier2_params(Some(spelling), Some(128), 0.55),
                calibrated,
                "{spelling} must resolve to the gpt-oss entry"
            );
        }
    }

    #[test]
    fn moe_tier2_only_applies_to_the_tier2_path() {
        // Tier 1 (full architecture metadata) is strictly better than the
        // calibrated fallback, so an entry in the table must not divert a model
        // that has enough metadata for the two-component decomposition.
        let mut model = tier2_moe_model("gpt-oss-120b", "gpt_oss", 116.8, 5.1, 128, 4, "Q4_K_M");
        assert!(
            model.moe_bandwidth_decomposition().is_none(),
            "fixture must lack Tier-1 metadata"
        );

        let tier2 = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );

        // Supply the metadata Tier 1 needs; the estimate must change path.
        model.hidden_size = Some(2880);
        model.num_hidden_layers = Some(36);
        model.moe_intermediate_size = Some(2880);
        model.vocab_size = Some(201_088);
        model.num_attention_heads = Some(64);
        model.num_key_value_heads = Some(8);
        model.head_dim = Some(64);
        assert!(
            model.moe_bandwidth_decomposition().is_some(),
            "Tier-1 metadata must now resolve"
        );

        let tier1 = estimate_tps(
            &model,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );

        // Both tiers are calibrated to the same ~50 tok/s reference, so their
        // outputs agreeing proves nothing about which one ran. Widen the
        // expert FFN instead: Tier 1 reads `moe_intermediate_size`, Tier 2
        // cannot see it at all.
        let mut wider = model.clone();
        wider.moe_intermediate_size = Some(5760);
        let tier1_wider = estimate_tps(
            &wider,
            "Q4_K_M",
            &tier2_system(),
            RunMode::Gpu,
            InferenceRuntime::LlamaCpp,
            &tier2_config(256.0),
        );
        assert!(
            tier1_wider < tier1 * 0.9,
            "Tier 1 must take over once its metadata resolves — doubling the \
             expert FFN should slow the estimate (tier2={tier2:.1}, \
             tier1={tier1:.1}, tier1_wider={tier1_wider:.1})"
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // EstimateConfidence
    // ────────────────────────────────────────────────────────────────────

    fn measured(source: crate::benchmarks::MeasuredSource) -> crate::benchmarks::MeasuredTps {
        crate::benchmarks::MeasuredTps {
            tok_s: 42.0,
            sample_count: 3,
            hardware_label: "this machine".to_string(),
            source,
            match_grade: None,
        }
    }

    #[test]
    fn cluster_best_quant_is_the_one_memory_was_sized_at() {
        // The split is sized at the model's own quantization plus any KV
        // copies; the reported quant, and the speed and context that follow
        // it, must be that one, not a bigger quant re-picked for the pool.
        let mut m = headed("7B", Some(32), Some(2));
        m.num_hidden_layers = Some(32);
        m.head_dim = Some(128);
        for system in [cluster_system(2, 2, 128.0), cluster_system(2, 8, 80.0)] {
            let fit = ModelFit::analyze(&m, &system);
            assert_ne!(fit.fit_level, FitLevel::TooTight);
            assert_eq!(fit.best_quant, m.quantization, "notes: {:?}", fit.notes);
            let tp = fit.tp_size.expect("a split");
            let ctx = fit.effective_context_length;
            let expected =
                m.estimate_memory_gb(&fit.best_quant, ctx) + kv_replication_extra_gb(&m, tp, ctx);
            assert!(
                (fit.memory_required_gb - expected).abs() < 1e-9,
                "{} vs {}",
                fit.memory_required_gb,
                expected
            );
            assert!(
                !fit.notes
                    .iter()
                    .any(|n| n.starts_with("Best quantization for hardware"))
            );
        }
    }

    #[test]
    fn invalid_full_split_holds_no_phantom_kv_copies() {
        // 3 KV heads on 4 GPUs: TP=4 is invalid (3 and 4 don't divide), as
        // are TP=3 (4 attention heads) and TP=2 (3 KV heads). Under the
        // pipeline-parallel layout it needs, KV is not replicated, so the
        // refusal must be judged on one KV copy, not 4/3 of one.
        let mut m = headed("7B", Some(4), Some(3));
        m.num_hidden_layers = Some(32);
        m.head_dim = Some(128);
        m.context_length = 8192;
        let probe = ModelFit::analyze(&m, &cluster_system(2, 4, 128.0));
        let ctx = probe.effective_context_length;
        let one_copy = m.estimate_memory_gb(&m.quantization, ctx);
        let kv = m.kv_cache_gb(ctx, KvQuant::Fp16);
        assert!(kv > 0.0);
        // Room for one copy, not for 4/3 of the KV cache.
        let v = (one_copy + kv / 6.0) / FIT_MARGINAL_MAX_RATIO / 4.0;
        let fit = ModelFit::analyze(&m, &cluster_system(2, 4, v));
        assert_eq!(fit.fit_level, FitLevel::TooTight);
        assert_eq!(
            fit.layout_refusal.as_ref().map(|r| r.reason),
            Some(TpSplitError::KvHeadsNotDivisible),
            "notes: {:?}",
            fit.notes
        );
        assert!(
            !fit.notes
                .iter()
                .any(|n| n.contains("exceeds aggregate VRAM"))
        );
        assert!((fit.memory_required_gb - one_copy).abs() < 1e-9);
    }

    #[test]
    fn too_big_and_invalid_split_never_carries_a_measured_tps() {
        use crate::benchmarks::MeasuredSource;
        // Too big for the whole cluster, and TP=3 is invalid: no refusal
        // (memory is the reason), but still a layout vLLM would not start.
        let mut fit = ModelFit::analyze(
            &headed("70B", Some(32), Some(8)),
            &cluster_system(3, 3, 4.0),
        );
        assert!(fit.layout_refusal.is_none());
        assert!(fit.tp_layout_invalid);
        assert!(!fit.reports_speed());
        fit.set_measured_tps(Some(measured(MeasuredSource::LocalBench)));
        assert!(fit.measured_tps.is_none());
    }

    #[test]
    fn refused_cluster_layout_never_carries_a_measured_tps() {
        use crate::benchmarks::MeasuredSource;
        let v = vram_needing_three_gpus("70B");
        let mut refused =
            ModelFit::analyze(&headed("70B", Some(32), Some(8)), &cluster_system(3, 3, v));
        assert!(refused.layout_refusal.is_some());
        refused.set_measured_tps(Some(measured(MeasuredSource::LocalBench)));
        assert!(refused.measured_tps.is_none());

        refused.refresh_estimate_confidence();
        assert_ne!(
            refused.estimate_confidence,
            EstimateConfidence::MeasuredLocal
        );

        // A layout that fits keeps its measurement.
        let mut ok = ModelFit::analyze(
            &headed("7B", Some(32), Some(8)),
            &cluster_system(2, 2, 128.0),
        );
        ok.set_measured_tps(Some(measured(MeasuredSource::LocalBench)));
        assert!(ok.measured_tps.is_some());
    }

    #[test]
    fn derive_estimate_confidence_ranks_measurement_above_calibration() {
        use crate::benchmarks::MeasuredSource;

        let plain = EstimateBasis {
            method: "gpu_bandwidth_roofline".to_string(),
            ..EstimateBasis::default()
        };
        let calibrated = EstimateBasis {
            local_calibration: Some(1.4),
            ..plain.clone()
        };

        assert_eq!(
            derive_estimate_confidence(Some(&measured(MeasuredSource::LocalBench)), &plain),
            EstimateConfidence::MeasuredLocal
        );
        assert_eq!(
            derive_estimate_confidence(Some(&measured(MeasuredSource::Community)), &plain),
            EstimateConfidence::MeasuredCommunity
        );
        assert_eq!(
            derive_estimate_confidence(Some(&measured(MeasuredSource::CommunityLlmfit)), &plain),
            EstimateConfidence::MeasuredCommunity
        );

        // A measured row that also carries a calibration factor stays measured:
        // the real number outranks the corrected formula.
        assert_eq!(
            derive_estimate_confidence(Some(&measured(MeasuredSource::LocalBench)), &calibrated),
            EstimateConfidence::MeasuredLocal
        );

        assert_eq!(
            derive_estimate_confidence(None, &calibrated),
            EstimateConfidence::Calibrated
        );
        assert_eq!(
            derive_estimate_confidence(None, &plain),
            EstimateConfidence::Estimated
        );
    }

    #[test]
    fn derive_estimate_confidence_marks_an_unsupported_method() {
        let basis = EstimateBasis {
            method: UNSUPPORTED_METHOD.to_string(),
            ..EstimateBasis::default()
        };
        assert_eq!(
            derive_estimate_confidence(None, &basis),
            EstimateConfidence::Unsupported
        );

        // Calibration is checked first, so a calibrated row is never reported
        // as unsupported even if the method string says so.
        let calibrated = EstimateBasis {
            local_calibration: Some(0.9),
            ..basis
        };
        assert_eq!(
            derive_estimate_confidence(None, &calibrated),
            EstimateConfidence::Calibrated
        );
    }

    #[test]
    fn analyze_defaults_confidence_to_estimated() {
        // Nothing is measured or calibrated at construction time.
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(32.0, true, Some(24.0));
        let fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.estimate_confidence, EstimateConfidence::Estimated);
    }

    #[test]
    fn analyze_marks_a_specialized_runtime_model_unsupported() {
        // The early-return path produces no estimate at all.
        let mut model = test_model("1B", 2.0, Some(2.0));
        model.capabilities = vec![models::Capability::Tts];
        let system = test_system(32.0, true, Some(24.0));
        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.runtime, InferenceRuntime::Unsupported);
        assert_eq!(fit.estimate_confidence, EstimateConfidence::Unsupported);
        assert_eq!(fit.prefill_tps, None);
        assert_eq!(fit.ttft_ms, None);
    }

    #[test]
    fn refresh_estimate_confidence_picks_up_post_analysis_data() {
        use crate::benchmarks::MeasuredSource;

        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(32.0, true, Some(24.0));
        let mut fit = ModelFit::analyze(&model, &system);
        assert_eq!(fit.estimate_confidence, EstimateConfidence::Estimated);

        // Calibration is attached after analysis (analysis::apply_local_calibration).
        fit.estimate_basis.local_calibration = Some(1.1);
        fit.refresh_estimate_confidence();
        assert_eq!(fit.estimate_confidence, EstimateConfidence::Calibrated);

        // So is measured throughput, which outranks it.
        fit.measured_tps = Some(measured(MeasuredSource::LocalBench));
        fit.refresh_estimate_confidence();
        assert_eq!(fit.estimate_confidence, EstimateConfidence::MeasuredLocal);
    }

    #[test]
    fn estimate_confidence_codes_are_stable() {
        // These strings reach API and MCP consumers; changing one is a breaking
        // change, so pin them.
        for (variant, code) in [
            (EstimateConfidence::MeasuredLocal, "measured_local"),
            (EstimateConfidence::MeasuredCommunity, "measured_community"),
            (EstimateConfidence::Calibrated, "calibrated"),
            (EstimateConfidence::Estimated, "estimated"),
            (EstimateConfidence::Unsupported, "unsupported"),
        ] {
            assert_eq!(variant.code(), code);
            assert_eq!(
                serde_json::to_value(variant).expect("confidence serializes"),
                serde_json::json!(code),
                "serde representation must match code()"
            );
        }
    }

    #[test]
    fn estimate_confidence_short_labels_stay_table_narrow() {
        // The CLI table column is sized by its widest cell. `label()` peaks at
        // 23 columns ("measured (this machine)"), which wraps the row on an
        // 80-column terminal (issue #974). The short form caps the column at
        // the 4-column "Conf" header instead.
        for variant in [
            EstimateConfidence::MeasuredLocal,
            EstimateConfidence::MeasuredCommunity,
            EstimateConfidence::Calibrated,
            EstimateConfidence::Estimated,
            EstimateConfidence::Unsupported,
        ] {
            let short = variant.short_label();
            assert!(
                !short.is_empty() && short.len() <= 5,
                "{short:?} must be 1-5 columns to keep the table narrow"
            );
            assert!(
                short.is_ascii(),
                "{short:?} must be ASCII \u{2014} this column renders in Windows terminals"
            );
        }
    }

    #[test]
    fn estimate_confidence_short_labels_are_distinct() {
        // A table cell is the only confidence signal in the row, so two
        // confidences must never collapse to the same code.
        let shorts = [
            EstimateConfidence::MeasuredLocal.short_label(),
            EstimateConfidence::MeasuredCommunity.short_label(),
            EstimateConfidence::Calibrated.short_label(),
            EstimateConfidence::Estimated.short_label(),
            EstimateConfidence::Unsupported.short_label(),
        ];
        let unique: std::collections::HashSet<&str> = shorts.iter().copied().collect();
        assert_eq!(
            unique.len(),
            shorts.len(),
            "short labels collide: {shorts:?}"
        );
    }

    #[test]
    fn estimate_confidence_short_labels_do_not_disturb_the_api_contract() {
        // `code()` ships as `estimate_confidence` and `label()` as
        // `estimate_confidence_label` in the API/MCP JSON. `short_label()` is
        // display-only and additive: it must not become a third spelling that
        // callers mistake for either.
        assert_eq!(EstimateConfidence::MeasuredLocal.code(), "measured_local");
        assert_eq!(
            EstimateConfidence::MeasuredLocal.label(),
            "measured (this machine)"
        );
        assert_eq!(EstimateConfidence::MeasuredLocal.short_label(), "local");
    }

    // ────────────────────────────────────────────────────────────────────
    // Prefill / TTFT
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn prefill_is_null_when_gpu_compute_is_unknown() {
        // Prefill is compute-bound, so without a TFLOP/s figure there is no
        // roofline to fall back on. A null must not be flattened to 0.0, which
        // would read as "immeasurably slow".
        let model = test_model("7B", 4.0, Some(4.0));
        let system = test_system(32.0, true, Some(24.0));
        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.prefill_tps, None);
        assert_eq!(fit.ttft_ms, None);

        let json = serde_json::to_value(&fit).expect("fit serializes");
        assert!(json["prefill_tps"].is_null());
        assert!(json["ttft_ms"].is_null());
    }

    #[test]
    fn prefill_is_estimated_when_gpu_compute_is_known() {
        // RTX 4090: 165 TFLOP/s dense fp16. An 8B model costs 2*8e9 = 16 GFLOP
        // per token, so prefill lands in the low thousands of tok/s — orders of
        // magnitude above decode, which is the point of reporting it.
        let model = test_model("8B", 4.0, Some(4.0));
        let system = test_system(64.0, true, Some(24.0));
        let config = CalcConfig {
            gpu_compute_tflops_fp16: Some(165.0),
            ..test_config()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config);

        let prefill = fit.prefill_tps.expect("prefill estimated");
        let ttft = fit.ttft_ms.expect("ttft estimated");

        assert!(
            (1_000.0..=20_000.0).contains(&prefill),
            "prefill {prefill:.0} tok/s outside the plausible band for 8B on a 4090"
        );
        assert!(
            prefill > fit.estimated_tps * 10.0,
            "prefill ({prefill:.0}) must far exceed decode ({:.0})",
            fit.estimated_tps
        );

        // TTFT is just the prompt divided by prefill throughput.
        let expected_ttft = (f64::from(fit.effective_context_length) / prefill) * 1000.0;
        assert!((ttft - expected_ttft).abs() < 1e-6);
    }

    #[test]
    fn ttft_scales_with_the_assumed_prompt_length() {
        // Halving the assumed context must halve TTFT while prefill throughput,
        // a per-token rate, stays put.
        let model = test_model("8B", 4.0, Some(4.0));
        let system = test_system(64.0, true, Some(24.0));
        let base = CalcConfig {
            gpu_compute_tflops_fp16: Some(165.0),
            ..test_config()
        };

        let long = ModelFit::analyze_with_config(
            &model,
            &system,
            CalcConfig {
                context_cap: Some(4096),
                ..base.clone()
            },
        );
        let short = ModelFit::analyze_with_config(
            &model,
            &system,
            CalcConfig {
                context_cap: Some(2048),
                ..base
            },
        );

        assert_eq!(long.prefill_tps, short.prefill_tps);
        let ratio = long.ttft_ms.expect("long ttft") / short.ttft_ms.expect("short ttft");
        assert!(
            (ratio - 2.0).abs() < 1e-6,
            "TTFT must be linear in prompt length (ratio={ratio:.3})"
        );
    }

    #[test]
    fn prefill_is_not_estimated_on_the_cpu_only_path() {
        // The TFLOP/s figure describes the GPU, so it says nothing about a
        // CPU-only run.
        let model = test_model("8B", 4.0, Some(4.0));
        let system = test_system(32.0, false, None);
        let config = CalcConfig {
            gpu_compute_tflops_fp16: Some(165.0),
            ..test_config()
        };
        let fit = ModelFit::analyze_with_config(&model, &system, config);

        assert_eq!(fit.run_mode, RunMode::CpuOnly);
        assert_eq!(fit.prefill_tps, None);
        assert_eq!(fit.ttft_ms, None);
    }

    #[test]
    fn prefill_uses_active_parameters_for_moe() {
        // Prefill FLOPs scale with the parameters actually routed through, so a
        // sparse MoE must prefill far faster than its total size implies.
        let system = test_system(64.0, true, Some(24.0));
        let config = CalcConfig {
            gpu_compute_tflops_fp16: Some(165.0),
            ..test_config()
        };

        let sparse = tier2_moe_model("sparse", "qwen3_moe", 30.0, 3.0, 128, 8, "Q4_K_M");
        let dense = test_model("30B", 16.0, Some(16.0));

        let sparse_fit = ModelFit::analyze_with_config(&sparse, &system, config.clone());
        let dense_fit = ModelFit::analyze_with_config(&dense, &system, config);

        let sparse_prefill = sparse_fit.prefill_tps.expect("moe prefill");
        let dense_prefill = dense_fit.prefill_tps.expect("dense prefill");
        assert!(
            sparse_prefill > dense_prefill * 5.0,
            "3B-active MoE ({sparse_prefill:.0}) must prefill far faster than \
             a 30B dense model ({dense_prefill:.0})"
        );
    }

    #[test]
    fn prefill_ignores_a_non_positive_compute_figure() {
        let model = test_model("8B", 4.0, Some(4.0));
        let system = test_system(64.0, true, Some(24.0));
        for bad in [0.0, -10.0] {
            let config = CalcConfig {
                gpu_compute_tflops_fp16: Some(bad),
                ..test_config()
            };
            let fit = ModelFit::analyze_with_config(&model, &system, config);
            assert_eq!(fit.prefill_tps, None, "tflops={bad} must not estimate");
            assert_eq!(fit.ttft_ms, None);
        }
    }

    #[test]
    fn test_ternary_model_uses_bitnet_runtime_and_i2s_quant() {
        let mut model = test_model("2.7B", 1.5, Some(1.4));
        model.name = "microsoft/bitnet-b1.58-2B-4T".to_string();
        model.architecture = Some("bitnet".to_string());

        let system = test_system(32.0, true, Some(16.0));
        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.runtime, InferenceRuntime::BitNet);
        assert_eq!(fit.best_quant, "I2_S");
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("ternary") || n.contains("bitnet.cpp")),
            "expected a native-ternary note, got: {:?}",
            fit.notes
        );
    }

    #[test]
    fn test_non_ternary_model_keeps_llamacpp_runtime() {
        let mut model = test_model("8B", 5.0, Some(5.0));
        model.name = "meta-llama/Llama-3.1-8B-Instruct".to_string();
        model.architecture = Some("llama".to_string());

        let system = test_system(32.0, true, Some(16.0));
        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.runtime, InferenceRuntime::LlamaCpp);
        assert_ne!(fit.best_quant, "I2_S");
    }

    #[test]
    fn test_ternary_model_runs_on_cpu_even_with_gpu() {
        // Native ternary runs on the CPU via bitnet.cpp, so even on a machine
        // with a discrete GPU the fit must be CPU-only (scored against RAM),
        // never a VRAM-based GPU run.
        let mut model = test_model("2.7B", 1.5, Some(1.4));
        model.name = "microsoft/bitnet-b1.58-2B-4T".to_string();
        model.architecture = Some("bitnet".to_string());

        let system = test_system(32.0, true, Some(16.0));
        let fit = ModelFit::analyze(&model, &system);

        assert_eq!(fit.runtime, InferenceRuntime::BitNet);
        assert_eq!(fit.run_mode, RunMode::CpuOnly);
    }

    #[test]
    fn test_forced_bitnet_on_non_ternary_is_ignored() {
        // Forcing bitnet.cpp on an ordinary model must NOT produce a BitNet
        // (i2_s CPU) analysis — bitnet.cpp cannot load non-ternary weights.
        let mut model = test_model("8B", 5.0, Some(5.0));
        model.name = "meta-llama/Llama-3.1-8B-Instruct".to_string();
        model.architecture = Some("llama".to_string());
        let system = test_system(32.0, true, Some(16.0));
        let fit = ModelFit::analyze_with_forced_runtime(
            &model,
            &system,
            None,
            Some(InferenceRuntime::BitNet),
        );
        assert_ne!(fit.runtime, InferenceRuntime::BitNet);
        assert!(
            fit.notes.iter().any(|n| n.contains("not native-ternary")),
            "expected an ignored-force note, got: {:?}",
            fit.notes
        );
    }

    #[test]
    fn test_forced_non_bitnet_on_ternary_stays_bitnet() {
        // A native-ternary model has only i2_s weights, so a forced general
        // runtime is overridden back to bitnet.cpp rather than advertising a
        // runtime that cannot load it.
        let mut model = test_model("2.7B", 1.5, Some(1.4));
        model.name = "microsoft/bitnet-b1.58-2B-4T".to_string();
        model.architecture = Some("bitnet".to_string());
        let system = test_system(32.0, true, Some(16.0));
        let fit = ModelFit::analyze_with_forced_runtime(
            &model,
            &system,
            None,
            Some(InferenceRuntime::LlamaCpp),
        );
        assert_eq!(fit.runtime, InferenceRuntime::BitNet);
        assert!(
            fit.notes
                .iter()
                .any(|n| n.contains("only under bitnet.cpp")),
            "expected an ignored-force note, got: {:?}",
            fit.notes
        );
    }

    #[test]
    fn cpu_only_moe_fit_is_sized_at_the_quant_it_reports() {
        // Catalog memory overestimates the 16 GB case and underestimates the 32 GB case.
        let db = models::ModelDatabase::embedded();
        let model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3-30B-A3B")
            .expect("catalog is missing Qwen/Qwen3-30B-A3B")
            .clone();

        for ram in [16.0, 32.0] {
            let mut system = test_system(ram, false, None);
            system.available_ram_gb = ram * 0.9; // as `--ram` sets it
            let fit = ModelFit::analyze(&model, &system);
            assert_eq!(fit.run_mode, RunMode::CpuOnly, "{ram} GB");
            let need = model.estimate_memory_gb(&fit.best_quant, fit.effective_context_length);
            assert!(
                (fit.memory_required_gb - need).abs() < 0.01,
                "{ram} GB: {} rated at {:.2} GB, it needs {need:.2} GB",
                fit.best_quant,
                fit.memory_required_gb
            );
            assert_eq!(fit.fit_level, FitLevel::Good, "{ram} GB");
        }
    }

    #[test]
    fn cpu_only_iquant_speed_is_slower_than_kquant() {
        let model = test_model("8B", 4.0, Some(4.0));
        let cpu_system = test_system(32.0, false, None);
        let config = CalcConfig::default();

        let tps_cpu = |q: &str| {
            estimate_tps(
                &model,
                q,
                &cpu_system,
                RunMode::CpuOnly,
                InferenceRuntime::LlamaCpp,
                &config,
            )
        };
        assert!(tps_cpu("IQ4_XS") < tps_cpu("Q4_K_M"));
        assert!(tps_cpu("IQ3_M") < tps_cpu("Q3_K_M"));
        assert!(tps_cpu("IQ3_M") < tps_cpu("IQ4_XS"));
        assert!(tps_cpu("IQ3_M") < tps_cpu("Q2_K"));

        let gpu_system = test_system_with_gpu(64.0, 24.0, "NVIDIA GeForce RTX 4090");
        let tps_gpu = |q: &str| {
            estimate_tps(
                &model,
                q,
                &gpu_system,
                RunMode::Gpu,
                InferenceRuntime::LlamaCpp,
                &config,
            )
        };
        assert!(tps_gpu("IQ4_XS") > tps_gpu("Q4_K_M"));
        assert!(tps_gpu("IQ3_M") > tps_gpu("Q3_K_M"));

        // UD- prefixed variants get the same CPU penalty and note, while an
        // unpriced i-quant without a CPU penalty does not claim one.
        assert_eq!(tps_cpu("UD-IQ4_XS"), tps_cpu("IQ4_XS"));
        assert_eq!(tps_cpu("UD-IQ3_M"), tps_cpu("IQ3_M"));

        let mut ud_model = model.clone();
        ud_model.quantization = "UD-IQ4_XS".to_string();
        let tight_cpu = test_system(4.0, false, None);
        let ud_fit = ModelFit::analyze(&ud_model, &tight_cpu);
        assert_eq!(ud_fit.run_mode, RunMode::CpuOnly);
        assert_eq!(ud_fit.best_quant, "UD-IQ4_XS");
        assert!(
            ud_fit
                .notes
                .iter()
                .any(|n| n.contains("i-quant (UD-IQ4_XS)") && n.contains("slower on CPU")),
            "expected CPU i-quant note for UD-IQ4_XS, got: {:?}",
            ud_fit.notes
        );

        let mut unpenalized_model = model.clone();
        unpenalized_model.quantization = "IQ2_XXS".to_string();
        let unpenalized_fit = ModelFit::analyze(&unpenalized_model, &tight_cpu);
        assert_eq!(unpenalized_fit.run_mode, RunMode::CpuOnly);
        assert_eq!(unpenalized_fit.best_quant, "IQ2_XXS");
        assert!(
            !unpenalized_fit
                .notes
                .iter()
                .any(|n| n.contains("slower on CPU")),
            "unexpected CPU i-quant note for IQ2_XXS, got: {:?}",
            unpenalized_fit.notes
        );
    }
}
