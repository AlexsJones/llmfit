//! Concurrent-session capacity estimation (issue #140).
//!
//! Answers "how many simultaneous inference sessions of this model fit in the
//! memory pool at a given context length" — the server-planning counterpart to
//! [`crate::fit::ModelFit::usable_context`], which solves the same memory
//! balance for tokens instead of sessions. Model weights and the fixed runtime
//! overhead are resident once; each concurrent session adds one KV cache at the
//! chosen context:
//!
//! ```text
//! sessions(ctx) = floor( (pool - weights_resident) / kv_cache(ctx) )
//! ```
//!
//! `kv_cache(ctx)` is GQA- and layout-aware via
//! [`crate::models::LlmModel::kv_cache_gb`]; `weights_resident` is the weight
//! actually held in the pool for the run mode: the full model
//! ([`crate::models::LlmModel::estimate_memory_gb`] at context 0, weights plus
//! one-time overhead, no KV) for a resident model, or only the active experts
//! under MoE offload. [`estimate_fit_concurrency`] also accounts for an untied
//! input embedding kept in system RAM on llama.cpp's discrete-GPU path.
//! This is a memory-capacity ceiling: it says how many sessions can be
//! *resident*, not how fast they run under concurrent load.
//!
//! [`estimate_instances`] answers the other question (issue #542): how many
//! separate instances fit side by side, each with its own weights, runtime
//! overhead and KV cache, for setups that run one process per user or tenant.
//! Instances pack per card on discrete GPUs, each card keeping the 2% headroom
//! `fit` keeps on any pool (a pool filled past 98% does not load):
//!
//! ```text
//! instances = sum over cards of floor( 0.98 * card / per_instance )
//! ```
//!
//! An instance that fits no single card falls back to the cards' combined VRAM,
//! split across them the way `fit` assumes for a multi-GPU model, and is
//! flagged as `pooled`.

use serde::Serialize;

use crate::fit::{
    InferenceRuntime, ModelFit, RunMode, moe_memory_for_quant, ngram_table_gb, ngram_table_vram_gb,
    uses_llama_cpp_gguf,
};
use crate::hardware::SystemSpecs;
use crate::models::{KvQuant, LlmModel};

/// Default context ladder reported when no explicit context is given: 4k to
/// 256k, doubling. Makes the memory-versus-context trade-off visible at a
/// glance (a model that hosts many sessions at 8k but only one at 128k is the
/// common real case).
pub const DEFAULT_CONTEXT_LADDER: [u32; 7] =
    [4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144];

/// Concurrency at one context length.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConcurrencySlot {
    /// Context requested for this rung.
    pub requested_context: u32,
    /// Context actually used, clamped to the effective ceiling (the native
    /// window, or the smaller `--max-context` cap).
    pub effective_context: u32,
    /// True when `requested_context` exceeded the effective ceiling (the native
    /// window, or the smaller `--max-context` cap) and was clamped down.
    pub clamped: bool,
    /// KV cache size for a single session at `effective_context`, in GB.
    pub per_session_kv_gb: f64,
    /// Maximum concurrent sessions that fit alongside the resident weights.
    pub max_sessions: u32,
}

/// Full concurrency estimate for one model against one memory pool.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConcurrencyEstimate {
    /// Memory pool the sessions share, in GB.
    pub pool_gb: f64,
    /// Resident weight held in the pool, in GB: the full model plus one-time
    /// runtime overhead, or only the active experts under MoE offload. On
    /// llama.cpp's discrete-GPU path, an untied model's input embedding is
    /// left out, as [`estimate_fit_concurrency`] charges it.
    pub weights_resident_gb: f64,
    /// Pool left for KV caches after the resident weights, in GB.
    pub kv_budget_gb: f64,
    /// Coarse per-session recurrent-state estimate (GB) for hybrid SSM models,
    /// added to each session on top of its KV cache. Zero for pure attention
    /// models. See [`crate::models::LlmModel::recurrent_state_estimate_gb`].
    pub per_session_recurrent_gb: f64,
    /// Weight quantization the estimate assumes.
    pub quant: String,
    /// KV cache element representation the estimate assumes.
    pub kv_quant: KvQuant,
    /// Model's native context window.
    pub native_context: u32,
    /// One entry per requested context length.
    pub ladder: Vec<ConcurrencySlot>,
}

impl ConcurrencyEstimate {
    /// Largest ladder rung (by effective context) that still fits at least
    /// `users` concurrent sessions, if any.
    pub fn max_context_for(&self, users: u32) -> Option<u32> {
        self.ladder
            .iter()
            .filter(|s| s.max_sessions >= users)
            .map(|s| s.effective_context)
            .max()
    }
}

/// Estimate concurrent-session capacity for `model` sharing a `pool_gb` memory
/// pool, at each context length in `contexts`.
///
/// `pool_gb` is the pool the model actually runs from (for a GPU-resident model
/// this is [`crate::fit::ModelFit::memory_available_gb`]); `quant` is the weight
/// quantization; `kv` the KV cache representation; `run_mode` selects how the
/// resident weight is charged (full weight, or only the active experts under MoE
/// offload). Contexts above the effective ceiling (the native window, further
/// capped by `context_cap` / `--max-context` when set) are clamped down to it,
/// while `requested_context` keeps the asked value, mirroring `usable_context`.
///
/// For a [`crate::fit::ModelFit`], use [`estimate_fit_concurrency`], which
/// charges the weights the way `fit` sized them.
pub fn estimate_concurrency(
    model: &LlmModel,
    pool_gb: f64,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    run_mode: RunMode,
    context_cap: Option<u32>,
) -> ConcurrencyEstimate {
    estimate_tensor_parallel_concurrency(
        model,
        pool_gb,
        quant,
        kv,
        contexts,
        run_mode,
        context_cap,
        1,
    )
}

/// [`estimate_concurrency`] for a `tp`-way tensor-parallel group sharing
/// `pool_gb`.
///
/// A TP group with more ranks than the model has KV heads keeps a copy of
/// each KV head on several ranks, so every session's KV cache costs that many
/// copies. The fit charges them (see `fit.rs`); without them the session
/// count is overstated. `per_session_kv_gb` in the result includes the
/// copies. `tp` of 1 is the plain estimate.
#[allow(clippy::too_many_arguments)]
pub fn estimate_tensor_parallel_concurrency(
    model: &LlmModel,
    pool_gb: f64,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    run_mode: RunMode,
    context_cap: Option<u32>,
    tp: u32,
) -> ConcurrencyEstimate {
    tensor_parallel_concurrency(
        model,
        pool_gb,
        quant,
        kv,
        contexts,
        run_mode,
        context_cap,
        tp,
        0.0,
    )
}

/// [`estimate_tensor_parallel_concurrency`] with `table_gb` of the pool taken
/// by the model's n-gram table.
#[allow(clippy::too_many_arguments)]
fn tensor_parallel_concurrency(
    model: &LlmModel,
    pool_gb: f64,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    run_mode: RunMode,
    context_cap: Option<u32>,
    tp: u32,
    table_gb: f64,
) -> ConcurrencyEstimate {
    let kv_copies = crate::fit::kv_replication_copies(model, tp.max(1));
    // Weights and fixed runtime overhead are resident once (KV at context 0 is
    // zero). A fully-resident model charges its full weight to the pool, but
    // under MoE offload only the active experts sit in the VRAM pool (inactive
    // experts are offloaded to system RAM), so charging the full weight there
    // wrongly zeroes the KV budget and reports zero sessions (issue #999). Each
    // session then adds one kv_cache_gb(ctx) on top.
    let weights_resident_gb = match run_mode {
        RunMode::MoeOffload => model
            .moe_active_vram_gb_at(quant)
            .unwrap_or_else(|| model.estimate_memory_gb(quant, 0)),
        _ => model.estimate_memory_gb(quant, 0) + table_gb,
    };
    estimate_with_weights(
        model,
        (pool_gb, weights_resident_gb),
        quant,
        kv,
        contexts,
        context_cap,
        kv_copies,
    )
}

/// [`estimate_concurrency`] for `fit`'s model in the pool and run mode `fit`
/// chose on `system`, with the weights charged as `fit` sized them. On
/// llama.cpp's discrete-GPU path an untied model's input embedding stays in
/// system RAM, so it is not charged to VRAM.
pub fn estimate_fit_concurrency(
    fit: &ModelFit,
    system: &SystemSpecs,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    context_cap: Option<u32>,
) -> ConcurrencyEstimate {
    // With no cluster layout, memory_available_gb is the aggregate VRAM,
    // which may require a split the model cannot use. A shorter context or
    // smaller KV cache can still fit. Place just the requested weights once
    // and let the ladder below charge each session against that layout.
    let resident;
    let fit = if system.cluster_mode
        && fit.run_mode == RunMode::TensorParallel
        && fit.tp_size.is_none()
    {
        let mut model = fit.model.clone();
        quant.clone_into(&mut model.quantization);
        resident = ModelFit::analyze_with_context_limit(&model, system, Some(0));
        if resident.tp_size.is_none() {
            // Even the weights have no serving pool.
            return estimate_concurrency(
                &model,
                0.0,
                quant,
                kv,
                contexts,
                fit.run_mode,
                context_cap,
            );
        }
        &resident
    } else {
        fit
    };
    let model = &fit.model;
    // A quant override can leave the active experts fitting in VRAM but the
    // inactive experts too large for host RAM. No context can serve that split.
    let pool_gb = if fit.run_mode == RunMode::MoeOffload
        && moe_memory_for_quant(model, quant).is_some_and(|(_, inactive_gb)| {
            inactive_gb + ngram_table_gb(model, quant, fit.runtime) > system.available_ram_gb
        }) {
        0.0
    } else {
        fit.memory_available_gb
    };
    if fit.run_mode == RunMode::Gpu && uses_llama_cpp_gguf(model, fit.runtime) {
        let full_gb = model.estimate_memory_gb(quant, 0);
        let weights_gb = crate::plan::gpu_path_memory_gb(model, quant, full_gb, system);
        return estimate_with_weights(
            model,
            (pool_gb, weights_gb),
            quant,
            kv,
            contexts,
            context_cap,
            1.0,
        );
    }
    let tp = fit.tp_size.unwrap_or(1);
    let table_gb = match fit.run_mode {
        RunMode::CpuOnly | RunMode::CpuOffload => ngram_table_gb(model, quant, fit.runtime),
        _ => ngram_table_vram_gb(model, quant, fit.runtime, system),
    };
    // A pipeline fit reports the memory pool of one stage.
    if let Some(pp) = fit.pp_size.filter(|&pp| pp > 1) {
        return pipeline_concurrency(
            model,
            pool_gb,
            quant,
            kv,
            contexts,
            context_cap,
            tp,
            pp,
            table_gb,
        );
    }
    tensor_parallel_concurrency(
        model,
        pool_gb,
        quant,
        kv,
        contexts,
        fit.run_mode,
        context_cap,
        tp,
        table_gb,
    )
}

fn estimate_with_weights(
    model: &LlmModel,
    (pool_gb, weights_resident_gb): (f64, f64),
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    context_cap: Option<u32>,
    kv_copies: f64,
) -> ConcurrencyEstimate {
    let kv_budget_gb = (pool_gb - weights_resident_gb).max(0.0);
    let native_context = model.context_length;
    // Requested contexts are clamped to the effective ceiling: the native window,
    // further capped by context_cap (--max-context) when set. requested_context
    // keeps the asked value and `clamped` marks any rung the ceiling reduced, so
    // JSON consumers keep the requested-vs-effective distinction (issue #999).
    let effective_ceiling = context_cap.map_or(native_context, |cap| cap.min(native_context));
    // Hybrid SSM / linear-attention models keep a fixed-size recurrent state per
    // sequence, so each concurrent session costs its KV cache plus this
    // (context-independent) estimate. Zero for pure attention models.
    let per_session_recurrent_gb = model.recurrent_state_estimate_gb();

    let ladder = contexts
        .iter()
        .map(|&requested| {
            let effective_context = requested.min(effective_ceiling);
            let per_session_kv_gb = model.kv_cache_gb(effective_context, kv) * kv_copies;
            let per_session_total_gb = per_session_kv_gb + per_session_recurrent_gb;
            let max_sessions = if per_session_total_gb > f64::EPSILON {
                // Clamp before the cast: a near-zero per-session cost (a
                // degenerate tiny model) could otherwise overflow u32.
                (kv_budget_gb / per_session_total_gb)
                    .floor()
                    .min(f64::from(u32::MAX)) as u32
            } else {
                0
            };
            ConcurrencySlot {
                requested_context: requested,
                effective_context,
                clamped: requested > effective_ceiling,
                per_session_kv_gb,
                max_sessions,
            }
        })
        .collect();

    ConcurrencyEstimate {
        pool_gb,
        weights_resident_gb,
        kv_budget_gb,
        per_session_recurrent_gb,
        quant: quant.to_string(),
        kv_quant: kv,
        native_context,
        ladder,
    }
}

/// Estimate concurrent-session capacity for a pipeline-parallel layout:
/// `pp` stages, each a `tp`-way tensor-parallel group with `stage_pool_gb` of
/// VRAM.
///
/// Each stage holds only its share of the layers, and so of the weights and
/// of every session's KV cache. A session needs room on every stage, so the
/// stage that fills first sets the count. The stages are sized the way the
/// fit sizes them (see `fit.rs`), including the KV copies a TP group makes
/// when it has more ranks than the model has KV heads.
///
/// In the result `pool_gb`, `weights_resident_gb` and `kv_budget_gb` are
/// totals over all stages, and `per_session_kv_gb` is one session's KV cache
/// over all stages.
#[allow(clippy::too_many_arguments)]
pub fn estimate_pipeline_concurrency(
    model: &LlmModel,
    stage_pool_gb: f64,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    context_cap: Option<u32>,
    tp: u32,
    pp: u32,
) -> ConcurrencyEstimate {
    pipeline_concurrency(
        model,
        stage_pool_gb,
        quant,
        kv,
        contexts,
        context_cap,
        tp,
        pp,
        0.0,
    )
}

/// [`estimate_pipeline_concurrency`] with `table_gb` of the first stage's pool
/// taken by the model's n-gram table.
#[allow(clippy::too_many_arguments)]
fn pipeline_concurrency(
    model: &LlmModel,
    stage_pool_gb: f64,
    quant: &str,
    kv: KvQuant,
    contexts: &[u32],
    context_cap: Option<u32>,
    tp: u32,
    pp: u32,
    table_gb: f64,
) -> ConcurrencyEstimate {
    let pp = pp.max(1);
    // Context 0: the fixed cost of each stage, with no KV cache.
    let stages =
        crate::fit::pipeline_busiest_stage(model, quant, 0, kv, tp, pp, table_gb).stage_costs;
    let kv_copies = crate::fit::kv_replication_copies(model, tp);
    let stage_budget = |fixed_gb: f64| (stage_pool_gb - fixed_gb).max(0.0);
    let native_context = model.context_length;
    let effective_ceiling = context_cap.map_or(native_context, |cap| cap.min(native_context));
    let per_session_recurrent_gb = model.recurrent_state_estimate_gb();

    let ladder = contexts
        .iter()
        .map(|&requested| {
            let effective_context = requested.min(effective_ceiling);
            let per_session_kv_gb = model.kv_cache_gb(effective_context, kv) * kv_copies;
            let per_session_total_gb = per_session_kv_gb + per_session_recurrent_gb;
            let max_sessions = stages
                .iter()
                .map(|&(fixed_gb, layer_fraction)| {
                    let per_session_stage_gb = per_session_total_gb * layer_fraction;
                    if per_session_stage_gb > f64::EPSILON {
                        (stage_budget(fixed_gb) / per_session_stage_gb)
                            .floor()
                            .min(f64::from(u32::MAX)) as u32
                    } else {
                        0
                    }
                })
                .min()
                .unwrap_or(0);
            ConcurrencySlot {
                requested_context: requested,
                effective_context,
                clamped: requested > effective_ceiling,
                per_session_kv_gb,
                max_sessions,
            }
        })
        .collect();

    ConcurrencyEstimate {
        pool_gb: stage_pool_gb * f64::from(pp),
        weights_resident_gb: stages.iter().map(|&(fixed_gb, _)| fixed_gb).sum(),
        kv_budget_gb: stages
            .iter()
            .map(|&(fixed_gb, _)| stage_budget(fixed_gb))
            .sum(),
        per_session_recurrent_gb,
        quant: quant.to_string(),
        kv_quant: kv,
        native_context,
        ladder,
    }
}

/// Context `--instances` uses when none is given: the first rung of the
/// session ladder.
pub const DEFAULT_INSTANCES_CONTEXT: u32 = DEFAULT_CONTEXT_LADDER[0];

/// What the instance pools are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InstancePoolKind {
    /// Discrete GPUs, one pool per card.
    GpuCards,
    /// Unified memory shared by the CPU and the GPU (one pool per machine).
    UnifiedMemory,
    /// Available system RAM: no GPU with a known size, or `fit` runs the
    /// model on the CPU only.
    SystemRam,
}

/// Whether the pool sizes are what is free right now or total capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InstancePoolBasis {
    /// Free right now: per-card free VRAM, or available RAM.
    Free,
    /// Total capacity, when free memory is not known for every card (or after
    /// a hardware override, which describes empty hardware).
    Capacity,
}

/// The memory pools separate instances are placed in.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstancePools {
    pub kind: InstancePoolKind,
    pub basis: InstancePoolBasis,
    /// Size of each pool in GB: one entry per GPU for `GpuCards` (and for a
    /// unified-memory cluster), a single entry otherwise.
    pub pools_gb: Vec<f64>,
    /// Whether an instance that fits no single pool may be counted against
    /// their sum, split across GPUs. True on one machine, where `fit` splits
    /// a model over its cards the same way; false in cluster mode, where a
    /// split must be a tensor-parallel layout `fit` checks per model.
    pub pooled_fallback: bool,
}

/// Pools separate instances of a model can be placed in on `specs`, for the
/// runtime and run mode `fit` picked.
///
/// Mirrors where `fit` places the model:
/// - When `fit` runs the model on the CPU only, the pool is available system
///   RAM whatever GPU is present: bitnet.cpp, which never uses the GPU, or a
///   unified-memory GPU whose pool is smaller than RAM (a Windows integrated
///   GPU) when no quantization fits that pool but one fits RAM.
/// - Cluster mode gives one pool per GPU at its capacity (cluster nodes report
///   no free memory) and no pooled fallback: an instance on one GPU needs no
///   tensor-parallel layout, a split would.
/// - On one machine with unified memory, the single pool `fit` grades
///   against (`gpu_vram_gb`).
/// - Discrete GPUs give one pool per card, across every detected GPU model,
///   each at its free VRAM when every card reports it and at its capacity
///   otherwise, the all-or-nothing rule [`SystemSpecs::gpu_fit_pool_gb`]
///   applies to the pooled figure.
/// - With no GPU, or none with a known size, available system RAM, as on
///   `fit`'s CPU path.
pub fn instance_pools(
    specs: &SystemSpecs,
    runtime: InferenceRuntime,
    run_mode: RunMode,
) -> InstancePools {
    let system_ram = InstancePools {
        kind: InstancePoolKind::SystemRam,
        basis: InstancePoolBasis::Free,
        pools_gb: vec![specs.available_ram_gb.max(0.0)],
        pooled_fallback: false,
    };
    if runtime == InferenceRuntime::BitNet || run_mode == RunMode::CpuOnly || !specs.has_gpu {
        return system_ram;
    }
    let sized: Vec<_> = specs
        .gpus
        .iter()
        .filter(|g| g.vram_gb.is_some_and(|v| v > 0.0))
        .collect();
    let per_card = |g: &crate::hardware::GpuInfo| {
        std::iter::repeat_n(g.vram_gb.unwrap_or(0.0), g.count.max(1) as usize)
    };
    let kind = if specs.unified_memory {
        InstancePoolKind::UnifiedMemory
    } else {
        InstancePoolKind::GpuCards
    };

    if specs.cluster_mode {
        if sized.is_empty() {
            return system_ram;
        }
        return InstancePools {
            kind,
            basis: InstancePoolBasis::Capacity,
            pools_gb: sized.iter().flat_map(|g| per_card(g)).collect(),
            pooled_fallback: false,
        };
    }

    if specs.unified_memory {
        // A unified `--profile` on a multi-GPU host marks every GPU unified
        // with the whole RAM as its size; that is still one shared pool.
        return match specs.gpu_vram_gb.filter(|&v| v > 0.0) {
            Some(pool) => InstancePools {
                kind,
                basis: InstancePoolBasis::Capacity,
                pools_gb: vec![pool],
                pooled_fallback: false,
            },
            None => system_ram,
        };
    }

    let cards: Vec<_> = sized.into_iter().filter(|g| !g.unified_memory).collect();
    if cards.is_empty() {
        return system_ram;
    }
    let every_card_reports_free = cards
        .iter()
        .all(|g| g.free_vram_per_card_gb.len() == g.count.max(1) as usize);
    let pools_gb: Vec<f64> = if every_card_reports_free {
        cards
            .iter()
            .flat_map(|g| {
                let capacity = g.vram_gb.unwrap_or(0.0);
                g.free_vram_per_card_gb
                    .iter()
                    .map(move |free| free.clamp(0.0, capacity))
            })
            .collect()
    } else {
        cards.iter().flat_map(|g| per_card(g)).collect()
    };
    InstancePools {
        kind,
        basis: if every_card_reports_free {
            InstancePoolBasis::Free
        } else {
            InstancePoolBasis::Capacity
        },
        pooled_fallback: pools_gb.len() > 1,
        pools_gb,
    }
}

/// Context the instance rows are sized at: `requested` clamped to the native
/// window, further capped by `context_cap` when set.
pub fn instances_context(model: &LlmModel, requested: u32, context_cap: Option<u32>) -> u32 {
    let native_context = model.context_length;
    requested.min(context_cap.map_or(native_context, |cap| cap.min(native_context)))
}

/// [`instance_pools`] for the run mode `fit` picks when it sizes `model` at
/// `context`, the context the rows use. Whether a model fits a pool depends
/// on its KV cache, so the run mode at `fit`'s default estimation context
/// could place the rows in a pool they do not fit at `context`.
pub fn instance_pools_at(model: &LlmModel, specs: &SystemSpecs, context: u32) -> InstancePools {
    let fit = crate::fit::ModelFit::analyze_with_context_limit(model, specs, Some(context));
    instance_pools(specs, fit.runtime, fit.run_mode)
}

/// Quantizations `--instances` reports for `model`, picked the way `fit`
/// picks them: the model's own quantization when it cannot be re-quantized
/// (a pre-quantized checkpoint, or the vLLM runtime) and in cluster mode,
/// where `fit` sizes the split at the published quantization; otherwise the
/// ladder `fit` searches for `runtime`.
pub fn instance_quants(
    model: &LlmModel,
    runtime: InferenceRuntime,
    cluster_mode: bool,
) -> Vec<String> {
    if model.is_prequantized() || runtime == InferenceRuntime::Vllm || cluster_mode {
        return vec![model.quantization.clone()];
    }
    crate::fit::quant_hierarchy_for(model, runtime)
        .iter()
        .map(|q| q.to_string())
        .collect()
}

/// Separate-instance capacity at one quantization.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstanceRow {
    /// Weight quantization of this row.
    pub quant: String,
    /// Memory one instance holds, in GB: weights, fixed runtime overhead and
    /// one KV cache at the effective context, as `fit` and `plan` size it
    /// ([`LlmModel::estimate_memory_gb_with_kv`]). An instance serves one
    /// sequence, whose recurrent state on hybrid models sits in that fixed
    /// overhead, so the per-session recurrent term `estimate_concurrency` adds
    /// for each extra session does not apply. The whole model is resident: MoE
    /// expert offload and CPU offload are not modelled here. With
    /// [`estimate_fit_instances`], an untied GGUF input embedding that stays in
    /// RAM on llama.cpp's discrete-GPU path is omitted from the VRAM figure.
    pub per_instance_gb: f64,
    /// Full instances that fit side by side.
    pub instances: u32,
    /// Instances on each pool, in `pools_gb` order. Empty when `pooled`.
    pub per_pool: Vec<u32>,
    /// True when an instance fits no single card, so the count is taken
    /// against the cards' combined VRAM, each instance split across cards.
    pub pooled: bool,
    /// Memory left over once the instances are placed, in GB, summed over the
    /// pools.
    pub left_over_gb: f64,
}

/// Separate-instance capacity for one model, one row per quantization.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstancesEstimate {
    /// Context requested.
    pub requested_context: u32,
    /// Context used, clamped to the effective ceiling (the native window, or
    /// the smaller `--max-context` cap).
    pub effective_context: u32,
    /// True when `requested_context` was above the ceiling and clamped.
    pub clamped: bool,
    /// Model's native context window.
    pub native_context: u32,
    /// KV cache element representation the estimate assumes.
    pub kv_quant: KvQuant,
    pub pool_kind: InstancePoolKind,
    pub pool_basis: InstancePoolBasis,
    /// Size of each pool in GB (one per card on discrete GPUs).
    pub pools_gb: Vec<f64>,
    /// Whether rows may fall back to the pools' sum (see [`InstancePools`]).
    pub pooled_fallback: bool,
    /// One row per quantization, in the order given.
    pub rows: Vec<InstanceRow>,
}

/// Estimate how many separate instances of `model` fit side by side in
/// `pools`, at each quantization in `quants`, at `requested_context` (clamped
/// like [`estimate_concurrency`]: to the native window, further capped by
/// `context_cap` when set). Use [`estimate_fit_instances`] to size against
/// the run mode and runtime that `fit` selects at that context.
pub fn estimate_instances(
    model: &LlmModel,
    pools: &InstancePools,
    quants: &[String],
    kv: KvQuant,
    requested_context: u32,
    context_cap: Option<u32>,
) -> InstancesEstimate {
    estimate_instances_sized(
        model,
        pools,
        quants,
        kv,
        requested_context,
        context_cap,
        |full, _| full,
    )
}

/// Estimate separate instances in the pools selected by fitting `model` at
/// the effective context. A fully GPU-resident llama.cpp GGUF run on discrete
/// GPUs charges the same footprint as `fit`.
pub fn estimate_fit_instances(
    model: &LlmModel,
    specs: &SystemSpecs,
    quants: &[String],
    kv: KvQuant,
    requested_context: u32,
    context_cap: Option<u32>,
) -> InstancesEstimate {
    let effective = instances_context(model, requested_context, context_cap);
    let fit = ModelFit::analyze_with_context_limit(model, specs, Some(effective));
    let pools = instance_pools(specs, fit.runtime, fit.run_mode);
    // A card row models a complete GPU instance with its own quant and KV
    // cache, even when the fit's default KV cache selected an offload path.
    let size_gpu_path = pools.kind == InstancePoolKind::GpuCards
        && !specs.cluster_mode
        && uses_llama_cpp_gguf(model, fit.runtime);
    estimate_instances_sized(
        model,
        &pools,
        quants,
        kv,
        requested_context,
        context_cap,
        |full, quant| {
            if size_gpu_path {
                crate::plan::gpu_path_memory_gb(model, quant, full, specs)
            } else if pools.kind == InstancePoolKind::GpuCards {
                full + ngram_table_vram_gb(model, quant, fit.runtime, specs)
            } else {
                full + ngram_table_gb(model, quant, fit.runtime)
            }
        },
    )
}

fn estimate_instances_sized(
    model: &LlmModel,
    pools: &InstancePools,
    quants: &[String],
    kv: KvQuant,
    requested_context: u32,
    context_cap: Option<u32>,
    size: impl Fn(f64, &str) -> f64,
) -> InstancesEstimate {
    let native_context = model.context_length;
    let effective_ceiling = context_cap.map_or(native_context, |cap| cap.min(native_context));
    let effective_context = instances_context(model, requested_context, context_cap);
    let rows = quants
        .iter()
        .map(|quant| {
            let full_gb = model.estimate_memory_gb_with_kv(quant, effective_context, kv);
            let per_instance_gb = size(full_gb, quant);
            let packed = pack_instances(&pools.pools_gb, per_instance_gb, pools.pooled_fallback);
            InstanceRow {
                quant: quant.clone(),
                per_instance_gb,
                instances: packed.instances,
                per_pool: packed.per_pool,
                pooled: packed.pooled,
                left_over_gb: packed.left_over_gb,
            }
        })
        .collect();
    InstancesEstimate {
        requested_context,
        effective_context,
        clamped: requested_context > effective_ceiling,
        native_context,
        kv_quant: kv,
        pool_kind: pools.kind,
        pool_basis: pools.basis,
        pools_gb: pools.pools_gb.clone(),
        pooled_fallback: pools.pooled_fallback,
        rows,
    }
}

struct Packed {
    instances: u32,
    per_pool: Vec<u32>,
    pooled: bool,
    left_over_gb: f64,
}

/// Place instances of `per_instance_gb` in `pools_gb`: per pool first; if no
/// single pool holds one and `pooled_fallback` allows it, against their sum.
/// Each pool
/// only takes what `fit` would accept on it ([`crate::fit::quant_budget`], 98%
/// of the pool); `left_over_gb` is what remains of the whole pool.
fn pack_instances(pools_gb: &[f64], per_instance_gb: f64, pooled_fallback: bool) -> Packed {
    let total_gb: f64 = pools_gb.iter().map(|p| p.max(0.0)).sum();
    // Clamp before the cast so a near-zero footprint cannot overflow u32.
    let fit_in = |gb: f64| -> u32 {
        (crate::fit::quant_budget(gb.max(0.0)) / per_instance_gb)
            .floor()
            .min(f64::from(u32::MAX)) as u32
    };
    if per_instance_gb <= f64::EPSILON {
        return Packed {
            instances: 0,
            per_pool: vec![0; pools_gb.len()],
            pooled: false,
            left_over_gb: total_gb,
        };
    }
    let per_pool: Vec<u32> = pools_gb.iter().map(|&gb| fit_in(gb)).collect();
    let instances = per_pool.iter().fold(0u32, |acc, &n| acc.saturating_add(n));
    if instances == 0 && pooled_fallback && pools_gb.len() > 1 {
        let pooled_instances = fit_in(total_gb);
        if pooled_instances > 0 {
            return Packed {
                instances: pooled_instances,
                per_pool: Vec::new(),
                pooled: true,
                left_over_gb: (total_gb - f64::from(pooled_instances) * per_instance_gb).max(0.0),
            };
        }
    }
    let left_over_gb = pools_gb
        .iter()
        .zip(&per_pool)
        .map(|(&gb, &n)| (gb.max(0.0) - f64::from(n) * per_instance_gb).max(0.0))
        .sum();
    Packed {
        instances,
        per_pool,
        pooled: false,
        left_over_gb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::RunMode;
    use crate::hardware::{GpuBackend, GpuInfo};
    use crate::models::{self, LlmModel};

    /// Synthetic MoE model: 30B total, 3B active, so full weight and active-
    /// expert weight differ enough to expose the run-mode accounting without
    /// owning the hardware.
    fn moe_offload_model() -> LlmModel {
        let mut m = calibrated_model(262_144);
        m.is_moe = true;
        m.num_experts = Some(128);
        m.active_experts = Some(8);
        m.parameters_raw = Some(30_000_000_000);
        m.active_parameters = Some(3_000_000_000);
        m
    }

    #[test]
    fn moe_offload_charges_active_experts_not_full_weights() {
        let m = moe_offload_model();
        let quant = "Q4_K_M";
        let full = m.estimate_memory_gb(quant, 0);
        let active = m.moe_active_vram_gb_at(quant).unwrap();
        assert!(
            active < full,
            "active-expert weight must be below full weight"
        );
        // Pool between the two: fits under offload, not if the full weight is
        // charged to the VRAM pool.
        let pool = (active + full) / 2.0;
        let gpu =
            estimate_concurrency(&m, pool, quant, KvQuant::Fp16, &[8_192], RunMode::Gpu, None);
        let off = estimate_concurrency(
            &m,
            pool,
            quant,
            KvQuant::Fp16,
            &[8_192],
            RunMode::MoeOffload,
            None,
        );
        assert_eq!(gpu.weights_resident_gb, full);
        assert_eq!(off.weights_resident_gb, active);
        // Full-weight charge zeroes the budget and reports no sessions...
        assert_eq!(gpu.kv_budget_gb, 0.0);
        assert_eq!(gpu.ladder[0].max_sessions, 0);
        // ...active-expert charge leaves budget for real sessions.
        assert!(off.kv_budget_gb > 0.0);
        assert!(off.ladder[0].max_sessions > 0);
    }

    #[test]
    fn moe_offload_checks_host_ram_at_the_requested_quant() {
        let mut model = moe_offload_model();
        model.quantization = "Q8_0".to_string();
        let inactive = model.moe_offloaded_ram_gb().unwrap();
        let mut specs = test_specs(vec![test_gpu(8.0, 1, &[])], false);
        let estimate = |specs: &SystemSpecs, quant: Option<&str>| {
            let fit = ModelFit::analyze_with_context_limit(&model, specs, Some(4096));
            assert_eq!(fit.run_mode, RunMode::MoeOffload);
            estimate_fit_concurrency(
                &fit,
                specs,
                quant.unwrap_or(&fit.best_quant),
                KvQuant::Fp8,
                &[512, 4096],
                None,
            )
        };

        // Active experts fit in VRAM either way. Only a smaller quant fits in RAM.
        specs.available_ram_gb = inactive - 1.0;
        assert_eq!(estimate(&specs, None).max_context_for(1), Some(4096));
        let blocked = estimate(&specs, Some("Q8_0"));
        assert!(blocked.ladder.iter().all(|slot| slot.max_sessions == 0));
        assert_eq!(blocked.max_context_for(1), None);

        // Inactive experts are shared by all sessions and do not consume VRAM.
        specs.available_ram_gb = inactive;
        let fits = estimate(&specs, Some("Q8_0"));
        assert_eq!(fits.max_context_for(2), Some(4096));
        assert_eq!(fits.weights_resident_gb, blocked.weights_resident_gb);
    }

    #[test]
    fn context_cap_clamps_effective_but_preserves_requested() {
        let m = calibrated_model(262_144);
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            Some(8_192),
        );
        // No rung reports a context above the cap.
        assert!(est.ladder.iter().all(|s| s.effective_context <= 8_192));
        // The requested value is preserved and the over-cap rung is marked.
        let top = est
            .ladder
            .iter()
            .find(|s| s.requested_context == 262_144)
            .expect("ladder keeps the 256k request");
        assert_eq!(top.effective_context, 8_192);
        assert!(top.clamped);
    }

    /// Model with a precise-path KV cache calibrated so that fp16 KV at an 8192
    /// context is exactly 1 GiB: 2 * 8 kv_heads * 128 head_dim * 2 bytes * 32
    /// layers = 131072 bytes/token, * 8192 = 1_073_741_824 bytes = 1 GiB.
    fn calibrated_model(context_length: u32) -> LlmModel {
        LlmModel {
            name: "Calibrated".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length,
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
            num_attention_heads: Some(32),
            num_key_value_heads: Some(8),
            num_hidden_layers: Some(32),
            head_dim: Some(128),
            attention_layout: None,
            license: None,
            hidden_size: Some(4096),
            moe_intermediate_size: None,
            vocab_size: Some(32000),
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

    /// Hybrid SSM model: 64 layers, 16 full attention + 48 linear, hidden 5120,
    /// matching the measured Qwen3.5 hybrid used to fit the recurrent estimate.
    fn hybrid_ssm_model() -> LlmModel {
        let mut m = calibrated_model(262_144);
        m.num_hidden_layers = Some(64);
        m.hidden_size = Some(5120);
        m.attention_layout = Some(models::AttentionLayout {
            full: 16,
            linear: 48,
        });
        m
    }

    #[test]
    fn recurrent_estimate_calibrated_to_measured_hybrid() {
        let mib = hybrid_ssm_model().recurrent_state_estimate_gb() * 1024.0;
        assert!(
            (mib - 150.0).abs() < 10.0,
            "recurrent state should be ~150 MiB, got {mib} MiB"
        );
        // Pure attention model (no linear layers) pays no recurrent state.
        assert_eq!(calibrated_model(262_144).recurrent_state_estimate_gb(), 0.0);
    }

    #[test]
    fn recurrent_state_reduces_hybrid_sessions() {
        let hyb = hybrid_ssm_model();
        let mut hyb_no_rec = hyb.clone();
        hyb_no_rec.hidden_size = None; // forces recurrent estimate to 0, KV unchanged
        let est = estimate_concurrency(
            &hyb,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &[8_192],
            RunMode::Gpu,
            None,
        );
        let est0 = estimate_concurrency(
            &hyb_no_rec,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &[8_192],
            RunMode::Gpu,
            None,
        );
        assert!(est.per_session_recurrent_gb > 0.0);
        assert_eq!(est0.per_session_recurrent_gb, 0.0);
        assert!(
            est.ladder[0].max_sessions < est0.ladder[0].max_sessions,
            "recurrent state must reduce concurrency: {} vs {}",
            est.ladder[0].max_sessions,
            est0.ladder[0].max_sessions
        );
    }

    #[test]
    fn kv_cache_is_calibrated_to_one_gib_at_8k() {
        let m = calibrated_model(262_144);
        assert!((m.kv_cache_gb(8_192, KvQuant::Fp16) - 1.0).abs() < 1e-9);
        assert!((m.kv_cache_gb(16_384, KvQuant::Fp16) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn budget_and_weights_are_consistent() {
        let m = calibrated_model(262_144);
        let pool = 100.0;
        let est = estimate_concurrency(
            &m,
            pool,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        assert_eq!(est.weights_resident_gb, m.estimate_memory_gb("Q4_K_M", 0));
        assert!((est.kv_budget_gb - (pool - est.weights_resident_gb)).abs() < 1e-9);
        assert_eq!(est.ladder.len(), DEFAULT_CONTEXT_LADDER.len());
    }

    #[test]
    fn sessions_match_budget_over_per_session_kv() {
        let m = calibrated_model(262_144);
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        let slot_8k = est
            .ladder
            .iter()
            .find(|s| s.effective_context == 8_192)
            .unwrap();
        assert!((slot_8k.per_session_kv_gb - 1.0).abs() < 1e-9);
        assert_eq!(slot_8k.max_sessions, est.kv_budget_gb.floor() as u32);
    }

    #[test]
    fn more_context_never_fits_more_sessions() {
        let m = calibrated_model(262_144);
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        for w in est.ladder.windows(2) {
            assert!(
                w[1].max_sessions <= w[0].max_sessions,
                "sessions must not grow as context grows: {} then {}",
                w[0].max_sessions,
                w[1].max_sessions
            );
        }
    }

    #[test]
    fn contexts_above_native_window_are_clamped() {
        let m = calibrated_model(16_384);
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        let over = est
            .ladder
            .iter()
            .find(|s| s.requested_context == 262_144)
            .unwrap();
        assert!(over.clamped);
        assert_eq!(over.effective_context, 16_384);
        let under = est
            .ladder
            .iter()
            .find(|s| s.requested_context == 8_192)
            .unwrap();
        assert!(!under.clamped);
        let native_rung = est
            .ladder
            .iter()
            .find(|s| s.requested_context == 16_384)
            .unwrap();
        assert_eq!(over.max_sessions, native_rung.max_sessions);
    }

    #[test]
    fn tiny_pool_yields_zero_sessions() {
        let m = calibrated_model(262_144);
        let est = estimate_concurrency(
            &m,
            0.1,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        assert_eq!(est.kv_budget_gb, 0.0);
        assert!(est.ladder.iter().all(|s| s.max_sessions == 0));
    }

    #[test]
    fn max_context_for_users_picks_largest_fitting_rung() {
        let m = calibrated_model(262_144);
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        let c1 = est.max_context_for(1).unwrap();
        if let Some(c_many) = est.max_context_for(8) {
            assert!(c_many <= c1);
        }
    }

    #[test]
    fn coarse_fallback_without_arch_metadata_still_estimates() {
        let mut m = calibrated_model(262_144);
        m.num_hidden_layers = None;
        m.head_dim = None;
        m.num_key_value_heads = None;
        m.num_attention_heads = None;
        let est = estimate_concurrency(
            &m,
            100.0,
            "Q4_K_M",
            KvQuant::Fp16,
            &DEFAULT_CONTEXT_LADDER,
            RunMode::Gpu,
            None,
        );
        assert!(est.ladder.iter().any(|s| s.max_sessions > 0));
        for w in est.ladder.windows(2) {
            assert!(w[1].max_sessions <= w[0].max_sessions);
        }
    }

    // ── separate instances (issue #542) ──────────────────────────────────

    /// `calibrated_model` at Q4_K_M, 4k, fp16 KV: 7 * 0.58 GB of weights
    /// (3.78 GiB), 0.5 GiB of KV cache and 0.5 GiB of runtime overhead =
    /// 4.78 GiB.
    const CALIBRATED_PER_INSTANCE_GB: f64 = 7.0 * 0.58 * 1e9 / 1_073_741_824.0 + 1.0;

    fn card_pools(cards: &[f64]) -> InstancePools {
        InstancePools {
            kind: InstancePoolKind::GpuCards,
            basis: InstancePoolBasis::Capacity,
            pools_gb: cards.to_vec(),
            pooled_fallback: cards.len() > 1,
        }
    }

    fn q4() -> Vec<String> {
        vec!["Q4_K_M".to_string()]
    }

    fn instances_on(cards: &[f64]) -> InstanceRow {
        let m = calibrated_model(262_144);
        let est = estimate_instances(&m, &card_pools(cards), &q4(), KvQuant::Fp16, 4_096, None);
        est.rows[0].clone()
    }

    #[test]
    fn per_instance_is_the_fit_memory_estimate() {
        let m = calibrated_model(262_144);
        let row = instances_on(&[24.0]);
        assert_eq!(
            row.per_instance_gb,
            m.estimate_memory_gb_with_kv("Q4_K_M", 4_096, KvQuant::Fp16)
        );
        assert!((row.per_instance_gb - CALIBRATED_PER_INSTANCE_GB).abs() < 1e-9);
    }

    #[test]
    fn instances_pack_per_card() {
        // Two 4.78 GiB instances on each 12 GB card, none on the 4 GB one.
        let row = instances_on(&[12.0, 12.0, 4.0]);
        assert_eq!(row.per_pool, vec![2, 2, 0]);
        assert_eq!(row.instances, 4);
        assert!(!row.pooled);
        let expected_left = 28.0 - 4.0 * CALIBRATED_PER_INSTANCE_GB;
        assert!((row.left_over_gb - expected_left).abs() < 1e-9);
    }

    #[test]
    fn a_card_keeps_the_fit_headroom() {
        // 4.78 / 4.85 = 0.986 of the card: above the 0.98 ceiling `fit`
        // applies, so it does not load there. 4.78 / 4.90 = 0.976 does.
        let tight = instances_on(&[4.85]);
        assert_eq!(tight.instances, 0);
        assert!((tight.left_over_gb - 4.85).abs() < 1e-9);
        assert_eq!(instances_on(&[4.90]).instances, 1);
        // Same rule for two instances on one card: 9.56 / 9.7 = 0.986.
        assert_eq!(instances_on(&[9.7]).instances, 1);
        assert_eq!(instances_on(&[9.8]).instances, 2);
    }

    #[test]
    fn per_card_packing_does_not_split_an_instance_across_cards() {
        // 2 x 8 GB: one instance per card. The pooled 16 GB would say 3 by
        // splitting the third across both cards.
        let row = instances_on(&[8.0, 8.0]);
        assert_eq!(row.instances, 2);
        assert_eq!(row.per_pool, vec![1, 1]);
        assert!(!row.pooled);
    }

    #[test]
    fn instance_too_big_for_any_card_falls_back_to_pooled_vram() {
        // 4.78 GiB fits neither 4 GB card, but fits the 8 GB they hold together.
        let row = instances_on(&[4.0, 4.0]);
        assert!(row.pooled);
        assert_eq!(row.instances, 1);
        assert!(row.per_pool.is_empty());
        assert!((row.left_over_gb - (8.0 - CALIBRATED_PER_INSTANCE_GB)).abs() < 1e-9);
    }

    #[test]
    fn nothing_fits_reports_zero_without_pooled_flag() {
        let single = instances_on(&[4.0]);
        assert_eq!(single.instances, 0);
        assert!(!single.pooled);
        assert_eq!(single.per_pool, vec![0]);
        assert!((single.left_over_gb - 4.0).abs() < 1e-9);

        let both = instances_on(&[2.0, 2.0]);
        assert_eq!(both.instances, 0);
        assert!(!both.pooled);
        assert_eq!(both.per_pool, vec![0, 0]);
        assert!((both.left_over_gb - 4.0).abs() < 1e-9);
    }

    #[test]
    fn rows_follow_the_quantizations_given() {
        let m = calibrated_model(262_144);
        let quants: Vec<String> = ["Q8_0", "Q4_K_M", "Q2_K"]
            .iter()
            .map(|q| q.to_string())
            .collect();
        let est = estimate_instances(
            &m,
            &card_pools(&[24.0]),
            &quants,
            KvQuant::Fp16,
            4_096,
            None,
        );
        let got: Vec<&str> = est.rows.iter().map(|r| r.quant.as_str()).collect();
        assert_eq!(got, vec!["Q8_0", "Q4_K_M", "Q2_K"]);
        for w in est.rows.windows(2) {
            assert!(w[1].per_instance_gb < w[0].per_instance_gb);
            assert!(w[1].instances >= w[0].instances);
        }
    }

    #[test]
    fn instances_context_is_clamped_like_sessions() {
        let m = calibrated_model(16_384);
        let pools = card_pools(&[24.0]);
        let over = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, 32_768, None);
        assert_eq!(over.requested_context, 32_768);
        assert_eq!(over.effective_context, 16_384);
        assert!(over.clamped);
        assert_eq!(
            over.rows[0].per_instance_gb,
            m.estimate_memory_gb_with_kv("Q4_K_M", 16_384, KvQuant::Fp16)
        );

        let capped = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, 8_192, Some(4_096));
        assert_eq!(capped.effective_context, 4_096);
        assert!(capped.clamped);

        let within = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, 8_192, None);
        assert_eq!(within.effective_context, 8_192);
        assert!(!within.clamped);
    }

    #[test]
    fn instance_quants_follow_the_fit_ladder() {
        let m = calibrated_model(262_144);
        let ladder: Vec<String> = models::QUANT_HIERARCHY
            .iter()
            .map(|q| q.to_string())
            .collect();
        assert_eq!(
            instance_quants(&m, InferenceRuntime::LlamaCpp, false),
            ladder
        );
        let own = vec![m.quantization.clone()];
        // vLLM serves the model as published, and so does a cluster split.
        assert_eq!(instance_quants(&m, InferenceRuntime::Vllm, false), own);
        assert_eq!(instance_quants(&m, InferenceRuntime::LlamaCpp, true), own);
        // A pre-quantized checkpoint cannot be re-quantized on any runtime.
        let mut awq = calibrated_model(262_144);
        awq.format = models::ModelFormat::Awq;
        awq.quantization = "AWQ-4bit".to_string();
        assert_eq!(
            instance_quants(&awq, InferenceRuntime::LlamaCpp, false),
            vec!["AWQ-4bit".to_string()]
        );
    }

    fn test_gpu(vram_gb: f64, count: u32, free_per_card: &[f64]) -> GpuInfo {
        GpuInfo {
            name: "Test GPU".to_string(),
            vram_gb: Some(vram_gb),
            backend: GpuBackend::Vulkan,
            count,
            unified_memory: false,
            free_vram_gb: (!free_per_card.is_empty()).then(|| free_per_card.iter().sum()),
            free_vram_per_card_gb: free_per_card.to_vec(),
            pcie_links: Vec::new(),
        }
    }

    fn test_specs(gpus: Vec<GpuInfo>, unified_memory: bool) -> SystemSpecs {
        let total: f64 = gpus
            .iter()
            .filter_map(|g| g.vram_gb.map(|v| v * f64::from(g.count)))
            .sum();
        SystemSpecs {
            total_ram_gb: 64.0,
            available_ram_gb: 40.0,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".to_string(),
            has_gpu: !gpus.is_empty(),
            gpu_vram_gb: gpus.first().and_then(|g| g.vram_gb),
            total_gpu_vram_gb: (total > 0.0).then_some(total),
            gpu_available_gb: None,
            gpu_name: gpus.first().map(|g| g.name.clone()),
            gpu_count: gpus.iter().map(|g| g.count).sum(),
            unified_memory,
            backend: if gpus.is_empty() {
                GpuBackend::CpuX86
            } else {
                GpuBackend::Vulkan
            },
            gpus,
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    #[test]
    fn cluster_without_a_layout_cannot_count_a_refused_split() {
        let model = calibrated_model(32_768);
        let weights = model.estimate_memory_gb(&model.quantization, 0);
        // Three GPUs have room, but 32 heads cannot split three ways. One
        // node rules out a pipeline. Vary what the valid TP=2 can hold.
        for (two_cards, expected) in [(weights - 0.5, 0), (weights + 0.75, 1)] {
            let specs = SystemSpecs {
                cluster_mode: true,
                cluster_node_count: 1,
                cluster_node_gpu_counts: vec![3],
                ..test_specs(vec![test_gpu(two_cards / 2.0, 3, &[])], false)
            };
            let fit = ModelFit::analyze(&model, &specs);
            assert!(fit.layout_refusal.is_some());
            let est = estimate_fit_concurrency(
                &fit,
                &specs,
                &fit.best_quant,
                KvQuant::Fp16,
                &[4096, 8192],
                None,
            );
            assert_eq!(est.ladder[0].max_sessions, expected);
            assert_eq!(est.ladder[1].max_sessions, 0);
            assert_eq!(est.max_context_for(1), (expected == 1).then_some(4096));
        }
    }

    #[test]
    fn cluster_without_a_layout_still_charges_kv_replication() {
        let mut model = calibrated_model(32_768);
        model.num_key_value_heads = Some(1);
        let weights = model.estimate_memory_gb(&model.quantization, 0);
        // One KV head on four ranks costs 0.5 GiB at 8K and 0.25 at 4K.
        let specs = SystemSpecs {
            cluster_mode: true,
            cluster_node_count: 1,
            cluster_node_gpu_counts: vec![4],
            ..test_specs(vec![test_gpu((weights + 0.375) / 4.0, 4, &[])], false)
        };
        let fit = ModelFit::analyze(&model, &specs);
        assert!(fit.tp_size.is_none());
        assert!(!fit.tp_layout_invalid);
        let est = estimate_fit_concurrency(
            &fit,
            &specs,
            &fit.best_quant,
            KvQuant::Fp16,
            &[4096, 8192],
            None,
        );
        assert_eq!(est.ladder[0].per_session_kv_gb, 0.25);
        assert_eq!(est.ladder[0].max_sessions, 1);
        assert_eq!(est.max_context_for(1), Some(4096));
    }

    #[test]
    fn an_ngram_table_is_resident_once_per_server() {
        let mut model = calibrated_model(8192);
        model.ngram_table_params = Some(10_000_000_000);
        let mut specs = test_specs(vec![test_gpu(64.0, 1, &[])], true);
        specs.backend = GpuBackend::Metal;
        let resident = |runtime| {
            let fit = ModelFit::analyze_with_forced_runtime(&model, &specs, None, Some(runtime));
            let quant = "mlx-4bit";
            estimate_fit_concurrency(&fit, &specs, quant, KvQuant::Fp16, &[8192], None)
                .weights_resident_gb
                - model.estimate_memory_gb(quant, 0)
        };
        assert_eq!(resident(InferenceRuntime::LlamaCpp), 0.0);
        let table_gb = crate::models::weights_gib(10.0, 0.55);
        assert!((resident(InferenceRuntime::Mlx) - table_gb).abs() < 1e-9);

        // Separate instances each load their own copy.
        let quants = ["mlx-4bit".to_string()];
        let rows = estimate_fit_instances(&model, &specs, &quants, KvQuant::Fp16, 8192, None).rows;
        let need = model.estimate_memory_gb("mlx-4bit", 8192) + table_gb;
        assert!((rows[0].per_instance_gb - need).abs() < 1e-9);
    }

    #[test]
    fn instances_use_fit_gpu_memory_for_untied_gguf() {
        let db = models::ModelDatabase::embedded();
        let mut model = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3.8-27B")
            .expect("catalog is missing Qwen/Qwen3.8-27B")
            .clone();
        model.tie_word_embeddings = Some(false);
        // 18.5 GB holds the untied Q5_K_M instance but not the full-size one.
        let specs = test_specs(vec![test_gpu(18.5, 1, &[])], false);
        let quant = ["Q5_K_M".to_string()];
        let fit = ModelFit::analyze_with_context_limit(&model, &specs, Some(8192));
        let pools = instance_pools_at(&model, &specs, 8192);
        let old = estimate_instances(&model, &pools, &quant, KvQuant::Fp16, 8192, None);
        let new = estimate_fit_instances(&model, &specs, &quant, KvQuant::Fp16, 8192, None);
        assert_eq!(new.pool_kind, InstancePoolKind::GpuCards);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(new.rows[0].per_instance_gb, fit.memory_required_gb);
        assert_eq!(new.rows[0].instances, 1);
        assert_eq!(old.rows[0].instances, 0);

        // The instance can fit with a smaller KV cache even when the
        // fp16 fit, including its half-context retry, selects CPU offload.
        let q2 = ["Q2_K".to_string()];
        let gpu_gb = |context, kv| {
            let full = model.estimate_memory_gb_with_kv(&q2[0], context, kv);
            crate::plan::gpu_path_memory_gb(&model, &q2[0], full, &specs)
        };
        let reduced = gpu_gb(8192, KvQuant::Q4_0);
        let half_fp16 = gpu_gb(4096, KvQuant::Fp16);
        assert!(reduced < half_fp16);
        let budget = (reduced + half_fp16) / 2.0;
        let vram = budget / crate::fit::quant_budget(1.0);
        let narrow = test_specs(vec![test_gpu(vram, 1, &[])], false);
        let offload = ModelFit::analyze_with_context_limit(&model, &narrow, Some(8192));
        assert_eq!(offload.run_mode, RunMode::CpuOffload);
        let smaller_kv = estimate_fit_instances(&model, &narrow, &q2, KvQuant::Q4_0, 8192, None);
        assert_eq!(smaller_kv.pool_kind, InstancePoolKind::GpuCards);
        assert_eq!(smaller_kv.rows[0].per_instance_gb, reduced);
        assert_eq!(smaller_kv.rows[0].instances, 1);

        // ONNX also searches Q labels under the default discrete-GPU runtime.
        // It must keep the full input embedding in all three estimates.
        model.format = models::ModelFormat::Onnx;
        let fit = ModelFit::analyze_with_context_limit(&model, &specs, Some(8192));
        assert_eq!(fit.runtime, InferenceRuntime::LlamaCpp);
        assert_eq!(fit.run_mode, RunMode::Gpu);
        let quant = [fit.best_quant.clone()];
        assert_eq!(
            fit.memory_required_gb,
            model.estimate_memory_gb(&quant[0], 8192)
        );
        let sessions =
            estimate_fit_concurrency(&fit, &specs, &quant[0], KvQuant::Fp16, &[8192], None);
        assert_eq!(
            sessions.weights_resident_gb,
            model.estimate_memory_gb(&quant[0], 0)
        );
        let new = estimate_fit_instances(&model, &specs, &quant, KvQuant::Fp16, 8192, None);
        assert_eq!(new.rows[0].per_instance_gb, fit.memory_required_gb);
    }

    #[test]
    fn pools_use_free_vram_per_card_when_every_card_reports_it() {
        let pools = instance_pools(
            &test_specs(vec![test_gpu(20.0, 2, &[18.0, 4.0])], false),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(pools.kind, InstancePoolKind::GpuCards);
        assert_eq!(pools.basis, InstancePoolBasis::Free);
        assert_eq!(pools.pools_gb, vec![18.0, 4.0]);
        assert!(pools.pooled_fallback);
    }

    #[test]
    fn pools_cover_every_gpu_model() {
        let pools = instance_pools(
            &test_specs(
                vec![test_gpu(24.0, 1, &[20.0]), test_gpu(16.0, 2, &[15.0, 9.0])],
                false,
            ),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(pools.basis, InstancePoolBasis::Free);
        assert_eq!(pools.pools_gb, vec![20.0, 15.0, 9.0]);
    }

    #[test]
    fn pools_fall_back_to_capacity_unless_every_card_reports_free_vram() {
        let none = instance_pools(
            &test_specs(vec![test_gpu(20.0, 4, &[])], false),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(none.basis, InstancePoolBasis::Capacity);
        assert_eq!(none.pools_gb, vec![20.0; 4]);

        // One GPU model reports, the other does not: capacity for all, as
        // `gpu_fit_pool_gb` does for the pooled figure.
        let partial = instance_pools(
            &test_specs(
                vec![test_gpu(24.0, 1, &[20.0]), test_gpu(8.0, 1, &[])],
                false,
            ),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(partial.basis, InstancePoolBasis::Capacity);
        assert_eq!(partial.pools_gb, vec![24.0, 8.0]);
    }

    #[test]
    fn memory_override_counts_each_card_at_the_override() {
        let specs = test_specs(vec![test_gpu(20.0, 4, &[19.0, 5.0, 0.5, 19.0])], false)
            .with_gpu_memory_override(5.0);
        let pools = instance_pools(&specs, InferenceRuntime::LlamaCpp, RunMode::Gpu);
        assert_eq!(pools.basis, InstancePoolBasis::Capacity);
        assert_eq!(pools.pools_gb, vec![5.0; 4]);
    }

    #[test]
    fn free_vram_is_clamped_to_card_capacity() {
        let pools = instance_pools(
            &test_specs(vec![test_gpu(20.0, 1, &[25.0])], false),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(pools.pools_gb, vec![20.0]);
    }

    #[test]
    fn unified_memory_and_cpu_only_use_one_pool() {
        let mut apple = test_gpu(64.0, 1, &[]);
        apple.unified_memory = true;
        let unified = instance_pools(
            &test_specs(vec![apple], true),
            InferenceRuntime::Mlx,
            RunMode::Gpu,
        );
        assert_eq!(unified.kind, InstancePoolKind::UnifiedMemory);
        assert_eq!(unified.pools_gb, vec![64.0]);

        let cpu = instance_pools(
            &test_specs(Vec::new(), false),
            InferenceRuntime::LlamaCpp,
            RunMode::CpuOnly,
        );
        assert_eq!(cpu.kind, InstancePoolKind::SystemRam);
        assert_eq!(cpu.basis, InstancePoolBasis::Free);
        assert_eq!(cpu.pools_gb, vec![40.0]);
    }

    #[test]
    fn unified_profile_on_a_multi_gpu_host_is_one_pool() {
        // A unified `--profile` marks every detected GPU unified with the
        // whole RAM as its size; `fit` still grades one pool, `gpu_vram_gb`.
        let mut gpus = test_gpu(128.0, 2, &[]);
        gpus.unified_memory = true;
        let pools = instance_pools(
            &test_specs(vec![gpus], true),
            InferenceRuntime::LlamaCpp,
            RunMode::Gpu,
        );
        assert_eq!(pools.kind, InstancePoolKind::UnifiedMemory);
        assert_eq!(pools.pools_gb, vec![128.0]);
        assert!(!pools.pooled_fallback);
    }

    #[test]
    fn cluster_counts_one_instance_per_gpu_without_pooled_fallback() {
        // Three 4 GB GPUs: 5.06 GB fits none of them. Their 11.76 GB budget
        // would hold one if split, but in cluster mode a split is a
        // tensor-parallel layout `fit` checks per model, so none is reported.
        let mut specs = test_specs(vec![test_gpu(4.0, 3, &[])], false);
        specs.cluster_mode = true;
        let pools = instance_pools(&specs, InferenceRuntime::Vllm, RunMode::TensorParallel);
        assert_eq!(pools.pools_gb, vec![4.0; 3]);
        assert_eq!(pools.basis, InstancePoolBasis::Capacity);
        assert!(!pools.pooled_fallback);
        let m = calibrated_model(262_144);
        let est = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, 4_096, None);
        assert_eq!(est.rows[0].instances, 0);
        assert!(!est.rows[0].pooled);
        assert!(!est.pooled_fallback);

        // A GPU that holds one still counts, one per GPU.
        let mut roomy = test_specs(vec![test_gpu(12.0, 2, &[])], false);
        roomy.cluster_mode = true;
        let pools = instance_pools(&roomy, InferenceRuntime::Vllm, RunMode::TensorParallel);
        let est = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, 4_096, None);
        assert_eq!(est.rows[0].per_pool, vec![2, 2]);
    }

    #[test]
    fn bitnet_instances_use_system_ram_even_with_a_gpu() {
        // bitnet.cpp runs on the CPU only, as `fit` sizes it.
        let specs = test_specs(vec![test_gpu(24.0, 2, &[20.0, 20.0])], false);
        let pools = instance_pools(&specs, InferenceRuntime::BitNet, RunMode::CpuOnly);
        assert_eq!(pools.kind, InstancePoolKind::SystemRam);
        assert_eq!(pools.pools_gb, vec![40.0]);
        assert!(!pools.pooled_fallback);
    }

    #[test]
    fn gpu_without_a_known_size_falls_back_to_system_ram() {
        let mut unknown = test_gpu(8.0, 1, &[]);
        unknown.vram_gb = None;
        // `fit` takes its CPU path here; the pools follow from either input.
        for run_mode in [RunMode::CpuOnly, RunMode::Gpu] {
            let pools = instance_pools(
                &test_specs(vec![unknown.clone()], false),
                InferenceRuntime::LlamaCpp,
                run_mode,
            );
            assert_eq!(pools.kind, InstancePoolKind::SystemRam, "{run_mode:?}");
            assert_eq!(pools.pools_gb, vec![40.0], "{run_mode:?}");
        }
    }

    /// A unified-memory GPU whose pool is smaller than RAM, as Windows reports
    /// an integrated GPU: a 16 GB shared pool on 64 GB, 40 GB available.
    fn shared_pool_specs() -> SystemSpecs {
        let mut igpu = test_gpu(16.0, 1, &[]);
        igpu.unified_memory = true;
        test_specs(vec![igpu], true)
    }

    #[test]
    fn unified_pool_follows_fit_to_system_ram_on_its_cpu_path() {
        let specs = shared_pool_specs();
        let gpu = instance_pools(&specs, InferenceRuntime::LlamaCpp, RunMode::Gpu);
        assert_eq!(gpu.kind, InstancePoolKind::UnifiedMemory);
        assert_eq!(gpu.pools_gb, vec![16.0]);

        // `fit` runs a model too large for the shared pool on the CPU when it
        // fits system RAM, so its instances go to available RAM.
        let cpu = instance_pools(&specs, InferenceRuntime::LlamaCpp, RunMode::CpuOnly);
        assert_eq!(cpu.kind, InstancePoolKind::SystemRam);
        assert_eq!(cpu.basis, InstancePoolBasis::Free);
        assert_eq!(cpu.pools_gb, vec![40.0]);
        assert!(!cpu.pooled_fallback);
    }

    /// `calibrated_model` resized to `params_b` billion parameters; its KV
    /// cache is 0.5 GiB at 4k, 1 GiB at 8k and 4 GiB at 32k.
    fn sized_model(params_b: u64) -> LlmModel {
        let mut m = calibrated_model(262_144);
        m.parameter_count = format!("{params_b}B");
        m.parameters_raw = Some(params_b * 1_000_000_000);
        m
    }

    #[test]
    fn single_pool_is_the_one_fit_grades_against_at_the_rows_context() {
        use crate::fit::{ModelFit, quant_budget};

        let smallest = models::QUANT_HIERARCHY.last().expect("ladder");
        // On the 16 GB shared pool with 40 GB of RAM available: 7B fits the
        // pool at every context below; 50B fits only RAM. 40B fits the pool
        // up to 8k but not at 16k, so at 32k (where `fit` also tries half the
        // context) it runs on the CPU, while at 4k it stays on the pool: the
        // run mode must come from the rows' context, not `fit`'s default 8k.
        let small = calibrated_model(262_144);
        let mid = sized_model(40);
        let large = sized_model(50);
        assert!(mid.estimate_memory_gb(smallest, 8_192) <= quant_budget(16.0));
        assert!(mid.estimate_memory_gb(smallest, 16_384) > quant_budget(16.0));
        assert!(mid.estimate_memory_gb("Q4_K_M", 32_768) <= quant_budget(40.0));
        assert!(large.estimate_memory_gb(smallest, 4_096) > quant_budget(16.0));
        assert!(large.estimate_memory_gb("Q4_K_M", 8_192) <= quant_budget(40.0));

        let mut apple = test_gpu(64.0, 1, &[]);
        apple.unified_memory = true;
        let systems = [
            ("shared pool", shared_pool_specs()),
            ("unified", test_specs(vec![apple], true)),
            ("no GPU", test_specs(Vec::new(), false)),
        ];
        for (label, specs) in &systems {
            for model in [&small, &mid, &large] {
                for context in [4_096, 32_768] {
                    let fit = ModelFit::analyze_with_context_limit(model, specs, Some(context));
                    let pools = instance_pools_at(model, specs, context);
                    let case = format!("{label} {} {context}", model.parameter_count);
                    assert_eq!(
                        pools.pools_gb,
                        vec![fit.memory_available_gb],
                        "{case}: {:?} {:?}",
                        fit.run_mode,
                        fit.notes
                    );
                    assert_eq!(
                        pools.kind == InstancePoolKind::SystemRam,
                        fit.run_mode == RunMode::CpuOnly,
                        "{case}"
                    );
                }
            }
        }
    }

    #[test]
    fn instances_context_clamps_like_the_rows() {
        let m = calibrated_model(32_768);
        assert_eq!(instances_context(&m, 4_096, None), 4_096);
        assert_eq!(instances_context(&m, 65_536, None), 32_768);
        assert_eq!(instances_context(&m, 65_536, Some(8_192)), 8_192);
        let pools = card_pools(&[24.0]);
        for (requested, cap) in [(4_096, None), (65_536, None), (65_536, Some(8_192))] {
            let est = estimate_instances(&m, &pools, &q4(), KvQuant::Fp16, requested, cap);
            assert_eq!(est.effective_context, instances_context(&m, requested, cap));
        }
    }
}
