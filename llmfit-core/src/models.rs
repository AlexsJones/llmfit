use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::OnceLock;

/// Quantization levels ordered from best quality to most compressed.
/// Used for dynamic quantization selection: try the best that fits.
pub const QUANT_HIERARCHY: &[&str] = &[
    "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_M", "Q2_K",
];

/// MLX-native quantization hierarchy (best quality to most compressed).
pub const MLX_QUANT_HIERARCHY: &[&str] = &["mlx-8bit", "mlx-4bit"];

/// Native ternary (1.58-bit) hierarchy. BitNet-style models ship a single
/// i2_s quantization rather than a range of k-quants.
pub const TERNARY_QUANT_HIERARCHY: &[&str] = &["I2_S"];

/// Native MXFP4 hierarchy. gpt-oss was post-trained in MXFP4 and every GGUF
/// of it keeps the expert tensors (the bulk of the weights) in that format,
/// so a "Q8_0" or "Q4_K_M" build is within ~2% of the MXFP4 one on disk.
/// Walking the K-quant ladder would price weights that do not exist.
pub const MXFP4_QUANT_HIERARCHY: &[&str] = &["MXFP4"];

/// ONNX catalog quantization hierarchy (best quality to most compressed).
pub const ONNX_QUANT_HIERARCHY: &[&str] = &["Q8_0", "Q4_0"];

/// Bytes per parameter for each quantization level.
pub fn quant_bpp(quant: &str) -> f64 {
    match quant {
        "F32" => 4.0,
        "F16" | "BF16" => 2.0,
        "Q8_0" => 1.05,
        "Q6_K" => 0.80,
        "Q5_K_M" => 0.68,
        "Q4_K_M" | "Q4_0" => 0.58,
        // Importance-matrix quants, calibrated from released GGUFs
        // (e.g. Qwen3-Coder-30B-A3B: IQ4_XS ~0.54 B/param, IQ3_M ~0.46;
        // Qwen3-14B: IQ4_XS ~0.55, IQ3_M ~0.47; Qwen3-8B: IQ4_XS ~0.56, IQ3_M ~0.48).
        "IQ4_XS" => 0.54,
        "Q3_K_M" => 0.48,
        "IQ3_M" => 0.47,
        "Q2_K" => 0.37,
        // Native ternary (1.58-bit): i2_s / ggml TQ1_0/TQ2_0. Whole-model
        // bytes/param derived from released GGUFs (BitNet-2B-4T ~1.2 GB,
        // Falcon3-10B-1.58bit ~4.0 GB) — f16 embeddings dominate the ~2-bit linears.
        "I2_S" | "TQ2_0" | "TQ1_0" => 0.42,
        // Native MXFP4: 4.25 bits/weight on the experts, higher-precision
        // attention and embeddings. Whole-model bytes/param from the released
        // GGUFs: gpt-oss-120b 63.4 GB / 116.8B = 0.54, gpt-oss-20b 12.1 GB /
        // 20.9B = 0.58. The 120B is the one whose fit is in question.
        "MXFP4" => 0.55,
        // MXFP8: 8-bit weights plus one scale byte per 32. Ergo's checkpoint
        // (attention, shared expert, and embeddings left in BF16/FP32) is
        // 1,167,159,588,888 bytes / 1,105,550,933,760 params = 1.06.
        "MXFP8" => 1.06,
        // FP8 safetensors as vLLM serves them (llm-compressor `FP8-dynamic`
        // and the like): one byte per weight. Set by the family ranking,
        // which reads it from the repo name; the catalog never carries it.
        "FP8" => 1.0,
        "UD-Q2_K_XL" | "UD-Q2_K_L" | "UD-Q2_K_M" | "UD-Q2_K_S" => 0.37,
        "UD-Q3_K_XL" | "UD-Q3_K_L" | "UD-Q3_K_M" | "UD-Q3_K_S" => 0.48,
        "UD-Q4_K_XL" | "UD-Q4_K_L" | "UD-Q4_K_M" | "UD-Q4_K_S" => 0.58,
        "UD-Q5_K_XL" | "UD-Q5_K_L" | "UD-Q5_K_M" | "UD-Q5_K_S" => 0.68,
        "UD-Q6_K_XL" | "UD-Q6_K_L" | "UD-Q6_K_M" | "UD-Q6_K_S" => 0.80,
        "UD-Q8_K_XL" | "UD-Q8_K_L" | "UD-Q8_K_M" | "UD-Q8_K_S" => 1.05,
        "mlx-4bit" => 0.55,
        "mlx-8bit" => 1.0,
        "AWQ-4bit" => 0.5,
        "AWQ-8bit" => 1.0,
        "GPTQ-Int4" => 0.5,
        "GPTQ-Int8" => 1.0,
        "AutoRound-4bit" => 0.5,
        "AutoRound-8bit" => 1.0,
        "AutoRound-6bit" => 0.75,
        "NVFP4" => 0.58,
        _ => 0.58,
    }
}

/// Bytes in one GiB.
const BYTES_PER_GIB: f64 = 1_073_741_824.0;

/// Memory, in GiB, that `params_b` billion weights take at `bpp` bytes each.
///
/// `params_b * bpp` alone is in 10^9 bytes, the unit of a file on disk
/// (`estimate_disk_gb`). The VRAM and RAM pools a requirement is graded
/// against, and the KV cache, are in GiB, as are the MoE expert terms.
pub fn weights_gib(params_b: f64, bpp: f64) -> f64 {
    params_b * bpp * 1e9 / BYTES_PER_GIB
}

/// True for importance-matrix GGUF quantization labels (`IQ4_XS`, `IQ3_M`,
/// `UD-IQ4_XS`, ...). Their codebook/grid dequantization runs slower than
/// K-quants on CPU-only inference.
pub fn is_iquant(quant: &str) -> bool {
    let upper = quant.to_uppercase();
    let base = upper.strip_prefix("UD-").unwrap_or(&upper);
    base.starts_with("IQ") && base.chars().nth(2).is_some_and(|c| c.is_ascii_digit())
}

/// True for GGUF-style quant labels (`Q8_0`, `Q4_K_M`, `IQ4_XS`, `UD-Q4_K_M`,
/// `TQ2_0`, ...), as opposed to native formats (`mlx-4bit`, `AWQ-4bit`,
/// `nvfp4`, ...). Used to catch a `best_quant` that leaked llama.cpp's naming
/// onto a model that isn't GGUF (issue #969, problem 3).
pub fn is_gguf_quant_label(quant: &str) -> bool {
    let upper = quant.to_uppercase();
    let base = upper.strip_prefix("UD-").unwrap_or(&upper);
    let q_quant = base.starts_with('Q') && base.chars().nth(1).is_some_and(|c| c.is_ascii_digit());
    q_quant || is_iquant(base) || matches!(base, "TQ1_0" | "TQ2_0")
}

/// Speed multiplier for quantization (lower quant = faster inference).
///
/// For CPU-only inference, use [`quant_speed_multiplier_cpu`], which accounts
/// for i-quants' slower lookup-table dequantization on CPU.
pub fn quant_speed_multiplier(quant: &str) -> f64 {
    match quant {
        // Twice F16's bytes per token, so half its speed.
        "F32" => 0.3,
        "F16" | "BF16" => 0.6,
        "Q8_0" => 0.8,
        "Q6_K" => 0.95,
        "Q5_K_M" => 1.0,
        "Q4_K_M" | "Q4_0" => 1.15,
        "IQ4_XS" => 1.18,
        "Q3_K_M" => 1.25,
        "IQ3_M" => 1.28,
        "Q2_K" => 1.35,
        "I2_S" | "TQ2_0" | "TQ1_0" => 1.3,
        "MXFP4" => 1.15,
        "MXFP8" => 0.8,
        "FP8" => 0.85,
        "UD-Q2_K_XL" | "UD-Q2_K_L" | "UD-Q2_K_M" | "UD-Q2_K_S" => 1.35,
        "UD-Q3_K_XL" | "UD-Q3_K_L" | "UD-Q3_K_M" | "UD-Q3_K_S" => 1.25,
        "UD-Q4_K_XL" | "UD-Q4_K_L" | "UD-Q4_K_M" | "UD-Q4_K_S" => 1.15,
        "UD-Q5_K_XL" | "UD-Q5_K_L" | "UD-Q5_K_M" | "UD-Q5_K_S" => 1.0,
        "UD-Q6_K_XL" | "UD-Q6_K_L" | "UD-Q6_K_M" | "UD-Q6_K_S" => 0.95,
        "UD-Q8_K_XL" | "UD-Q8_K_L" | "UD-Q8_K_M" | "UD-Q8_K_S" => 0.8,
        "mlx-4bit" => 1.15,
        "mlx-8bit" => 0.85,
        "AWQ-4bit" | "GPTQ-Int4" | "AutoRound-4bit" => 1.2,
        "AWQ-8bit" | "GPTQ-Int8" | "AutoRound-8bit" => 0.85,
        "NVFP4" => 1.15,
        _ => 1.0,
    }
}

/// Speed multiplier for CPU-only inference.
///
/// Importance-matrix quants (`IQ4_XS`, `IQ3_M`) rely on codebook/grid lookup
/// dequantization instead of the integer dot-product kernels used by K-quants,
/// so they run slower than the adjacent K-quants on CPU despite fewer bytes.
pub fn quant_speed_multiplier_cpu(quant: &str) -> f64 {
    let upper = quant.to_ascii_uppercase();
    let base = upper.strip_prefix("UD-").unwrap_or(&upper);
    match base {
        "IQ4_XS" => 0.95,
        "IQ3_M" => 0.85,
        _ => quant_speed_multiplier(quant),
    }
}

/// Bytes per parameter for a given quantization format.
/// Used by the bandwidth-based tok/s estimator to compute model size in GB.
pub fn quant_bytes_per_param(quant: &str) -> f64 {
    match quant {
        "F32" => 4.0,
        "F16" | "BF16" => 2.0,
        "Q8_0" => 1.0,
        "Q6_K" => 0.75,
        "Q5_K_M" => 0.625,
        "Q4_K_M" | "Q4_0" => 0.5,
        "IQ4_XS" => 0.45,
        "Q3_K_M" => 0.375,
        "IQ3_M" => 0.35,
        "Q2_K" => 0.25,
        "I2_S" | "TQ2_0" | "TQ1_0" => 0.40,
        // 4.25 bits/weight: 4-bit values plus one shared 8-bit scale per 32.
        "MXFP4" => 0.53,
        // 8-bit values plus one 8-bit scale per 32 weights.
        "MXFP8" => 1.03,
        "FP8" => 1.0,
        "UD-Q2_K_XL" | "UD-Q2_K_L" | "UD-Q2_K_M" | "UD-Q2_K_S" => 0.25,
        "UD-Q3_K_XL" | "UD-Q3_K_L" | "UD-Q3_K_M" | "UD-Q3_K_S" => 0.375,
        "UD-Q4_K_XL" | "UD-Q4_K_L" | "UD-Q4_K_M" | "UD-Q4_K_S" => 0.5,
        "UD-Q5_K_XL" | "UD-Q5_K_L" | "UD-Q5_K_M" | "UD-Q5_K_S" => 0.625,
        "UD-Q6_K_XL" | "UD-Q6_K_L" | "UD-Q6_K_M" | "UD-Q6_K_S" => 0.75,
        "UD-Q8_K_XL" | "UD-Q8_K_L" | "UD-Q8_K_M" | "UD-Q8_K_S" => 1.0,
        "mlx-4bit" => 0.5,
        "mlx-8bit" => 1.0,
        "AWQ-4bit" | "GPTQ-Int4" | "AutoRound-4bit" => 0.5,
        "AWQ-8bit" | "GPTQ-Int8" | "AutoRound-8bit" => 1.0,
        "AutoRound-6bit" => 0.75,
        "NVFP4" => 0.56,
        _ => 0.5, // default to ~4-bit
    }
}

/// Every quantization label [`quant_bpp`] sizes exactly, in canonical spelling.
///
/// This is the single source of truth for "a label the estimator can price".
/// [`quant_is_recognized`] (case-sensitive, for catalog values) and
/// `canonical_quant_label` (case-insensitive, for user-supplied `--quant`)
/// both read it, so any label in this table can be asked for by name in any
/// case. Catalog labels that deliberately keep the fallback sizing
/// (`AutoRound-2bit`, `GPTQ-Int2`) are not in the table and stay rejected.
pub(crate) const QUANT_LABELS: &[&str] = &[
    "F32",
    "F16",
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "Q4_0",
    "IQ4_XS",
    "Q3_K_M",
    "IQ3_M",
    "Q2_K",
    "I2_S",
    "TQ2_0",
    "TQ1_0",
    "MXFP4",
    "MXFP8",
    "FP8",
    "UD-Q2_K_XL",
    "UD-Q2_K_L",
    "UD-Q2_K_M",
    "UD-Q2_K_S",
    "UD-Q3_K_XL",
    "UD-Q3_K_L",
    "UD-Q3_K_M",
    "UD-Q3_K_S",
    "UD-Q4_K_XL",
    "UD-Q4_K_L",
    "UD-Q4_K_M",
    "UD-Q4_K_S",
    "UD-Q5_K_XL",
    "UD-Q5_K_L",
    "UD-Q5_K_M",
    "UD-Q5_K_S",
    "UD-Q6_K_XL",
    "UD-Q6_K_L",
    "UD-Q6_K_M",
    "UD-Q6_K_S",
    "UD-Q8_K_XL",
    "UD-Q8_K_L",
    "UD-Q8_K_M",
    "UD-Q8_K_S",
    "mlx-4bit",
    "mlx-8bit",
    "AWQ-4bit",
    "AWQ-8bit",
    "GPTQ-Int4",
    "GPTQ-Int8",
    "AutoRound-4bit",
    "AutoRound-8bit",
    "AutoRound-6bit",
    "NVFP4",
];

/// True when `quant` is a quantization label the memory-sizing path recognises
/// exactly (case-sensitive). An unrecognised label silently takes the 0.58
/// bytes/param fallback in [`quant_bpp`], which [`LlmModel::estimate_memory_gb`]
/// and [`LlmModel::moe_active_vram_gb_at`] use for resident weights, so a caller
/// that accepts a user-supplied quant should reject anything this returns false
/// for rather than mis-sizing the model.
pub fn quant_is_recognized(quant: &str) -> bool {
    QUANT_LABELS.contains(&quant)
}

/// Canonical spelling of a user-supplied quantization label, or `None` when no
/// [`quant_bpp`] arm sizes it (it would silently take the fallback
/// bytes/param). Matching ignores ASCII case so `q4_k_m`, `Q4_K_M` and
/// `MLX-8BIT` all resolve to the label the catalog and the estimator use.
pub(crate) fn canonical_quant_label(quant: &str) -> Option<&'static str> {
    let trimmed = quant.trim();
    if trimmed.is_empty() {
        return None;
    }
    QUANT_LABELS
        .iter()
        .find(|label| label.eq_ignore_ascii_case(trimmed))
        .copied()
}

/// Quality penalty for quantization (lower quant = lower quality).
pub fn quant_quality_penalty(quant: &str) -> f64 {
    match quant {
        "F32" | "F16" | "BF16" => 0.0,
        "Q8_0" => 0.0,
        "Q6_K" => -1.0,
        "Q5_K_M" => -2.0,
        "Q4_K_M" | "Q4_0" => -5.0,
        "IQ4_XS" => -6.0,
        "Q3_K_M" => -8.0,
        "IQ3_M" => -9.0,
        "Q2_K" => -12.0,
        // Native-trained ternary retains far more quality than naive 2-bit PTQ.
        "I2_S" | "TQ2_0" | "TQ1_0" => -6.0,
        // The precision the model was trained and released in, so there is
        // no quantization loss to charge.
        "MXFP4" => 0.0,
        "MXFP8" => 0.0,
        "FP8" => 0.0,
        "UD-Q2_K_XL" | "UD-Q2_K_L" | "UD-Q2_K_M" | "UD-Q2_K_S" => -12.0,
        "UD-Q3_K_XL" | "UD-Q3_K_L" | "UD-Q3_K_M" | "UD-Q3_K_S" => -8.0,
        "UD-Q4_K_XL" | "UD-Q4_K_L" | "UD-Q4_K_M" | "UD-Q4_K_S" => -5.0,
        "UD-Q5_K_XL" | "UD-Q5_K_L" | "UD-Q5_K_M" | "UD-Q5_K_S" => -2.0,
        "UD-Q6_K_XL" | "UD-Q6_K_L" | "UD-Q6_K_M" | "UD-Q6_K_S" => -1.0,
        "UD-Q8_K_XL" | "UD-Q8_K_L" | "UD-Q8_K_M" | "UD-Q8_K_S" => 0.0,
        "mlx-4bit" => -4.0,
        "mlx-8bit" => 0.0,
        "AWQ-4bit" => -3.0,
        "AWQ-8bit" => 0.0,
        "GPTQ-Int4" => -3.0,
        "GPTQ-Int8" => 0.0,
        "AutoRound-4bit" => -3.0,
        "AutoRound-8bit" => 0.0,
        "AutoRound-6bit" => -1.0,
        "AutoRound-2bit" | "GPTQ-Int2" => -12.0,
        "NVFP4" => -3.0,
        _ => -5.0,
    }
}

/// Explicit Qwen minor version spelled out in a repo name (`Qwen3.8-27B` → 3.8).
///
/// Only matches names that carry the minor version. A bare `Qwen3` returns
/// `None` so callers can fall back to the architecture string, which is what
/// distinguishes variants like `qwen3_next`.
fn qwen_minor_generation_from_name(name_lower: &str) -> Option<f64> {
    const VERSIONS: &[(&str, &str, f64)] = &[
        ("qwen3.8", "qwen3_8", 3.8),
        ("qwen3.6", "qwen3_6", 3.6),
        ("qwen3.5", "qwen3_5", 3.5),
        ("qwen2.5", "qwen2_5", 2.5),
    ];
    VERSIONS
        .iter()
        .find(|(dotted, underscored, _)| {
            name_lower.contains(dotted) || name_lower.contains(underscored)
        })
        .map(|(_, _, generation)| *generation)
}

/// True when a lowercased model name names Qwen generation 4 (`Qwen4-35B-A3B`,
/// `mini-qwen4-moe-160m`, `qwen-4-...`) rather than a 4B parameter-size token
/// (`qwen4b`, `CyberSecQwen-4B`).
fn has_qwen4_name_token(name_lower: &str) -> bool {
    for needle in ["qwen4", "qwen-4"] {
        let mut rest = name_lower;
        while let Some(idx) = rest.find(needle) {
            let after = &rest[idx + needle.len()..];
            rest = after;
            let mut chars = after.chars();
            if chars.next() == Some('b') && !chars.next().is_some_and(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            return true;
        }
    }
    false
}

/// True for models whose released weights are MXFP4-native (gpt-oss), so
/// llama.cpp should be sized at MXFP4 rather than along the K-quant ladder.
///
/// Repacks that are no longer MXFP4 are excluded: a full-precision master
/// ("bf16"), an Apple-MLX build, or a repo re-quantized to AWQ/GPTQ/NVFP4,
/// whose own format decides its size.
pub fn is_mxfp4_native(architecture: Option<&str>, name: &str) -> bool {
    let arch = architecture.unwrap_or("").to_lowercase();
    if !(arch.starts_with("gpt_oss") || arch.starts_with("gptoss")) {
        return false;
    }
    let n = name.to_lowercase();
    !(n.contains("bf16")
        || n.contains("-mlx")
        || n.contains("mlx-community")
        || n.contains("awq")
        || n.contains("gptq")
        || n.contains("nvfp4")
        || n.contains("autoround"))
}

/// Returns true for natively-ternary (1.58-bit) models — BitNet and similar
/// architectures whose linear weights are trained as {-1, 0, +1} and run via
/// i2_s / bitnet.cpp rather than standard GGUF k-quants. Detection is based on
/// the HuggingFace `architecture` field and repo-name conventions.
///
/// Variants whose name marks them as a non-native-i2_s artifact are excluded —
/// a full-precision master ("-bf16"/"unpacked"), an Apple-MLX repack, or a
/// repack re-quantized to a standard format ("-prequantized", e.g.
/// `tiiuae/Falcon3-10B-Base-1.58bit-prequantized` which ships Q4_K_M, or an
/// `mlx-community` N-bit build). bitnet.cpp cannot load those, so a "1.58bit"
/// name alone must not select them.
pub fn is_ternary_native(architecture: Option<&str>, name: &str) -> bool {
    let n = name.to_lowercase();
    if n.contains("bf16")
        || n.contains("unpacked")
        || n.contains("-mlx-")
        || n.ends_with("-mlx")
        || n.contains("mlx-community")
        || n.contains("prequantized")
    {
        return false;
    }
    if architecture.is_some_and(|a| a.eq_ignore_ascii_case("bitnet")) {
        return true;
    }
    n.contains("bitnet")
        || n.contains("ternary")
        || n.contains("1.58b")
        || n.contains("-1.58")
        || n.contains("b1.58")
        || n.contains("b1_58")
}

/// Parse model generation from architecture string and model name.
///
/// Returns a generation number (e.g. 2.0 for "qwen2", 3.5 for "qwen3_5_moe",
/// 4.0 for "llama4"). Returns `None` if generation cannot be determined.
pub fn parse_generation(architecture: Option<&str>, name: &str) -> Option<f64> {
    // Try architecture string first (most reliable)
    if let Some(arch) = architecture {
        let arch_lower = arch.to_lowercase();
        // DeepSeek: deepseek_v2, deepseek_v3, deepseek_v4, deepseek_vl_v2
        if arch_lower.starts_with("deepseek") {
            if arch_lower.contains("v4") {
                return Some(4.0);
            } else if arch_lower.contains("v3") {
                return Some(3.0);
            } else if arch_lower.contains("v2") {
                return Some(2.0);
            }
            return Some(1.0);
        }
        // Qwen: qwen2, qwen3, qwen3_moe, qwen3_5, qwen3_5_moe, qwen3_next, qwen4, qwen4_moe
        if let Some(suffix) = arch_lower.strip_prefix("qwen") {
            let name_lower = name.to_lowercase();
            // Qwen3.6 and Qwen3.8 ship under `qwen3_5` / `qwen4_exp` architecture
            // strings, so an explicit minor version in the repo name wins over arch.
            if let Some(generation) = qwen_minor_generation_from_name(&name_lower) {
                return Some(generation);
            }
            if suffix.starts_with("4_exp") && !has_qwen4_name_token(&name_lower) {
                return Some(3.8);
            }
            if suffix.starts_with('4') {
                return Some(4.0);
            }
            if suffix.starts_with("3_5") || suffix.starts_with("3.5") {
                return Some(3.5);
            }
            if suffix.starts_with("3_next") || suffix.starts_with("3next") {
                return Some(3.8);
            }
            if suffix.starts_with('3') {
                return Some(3.0);
            }
            if suffix.starts_with('2') {
                return Some(2.0);
            }
            if suffix.starts_with("1") {
                return Some(1.0);
            }
            return Some(1.0);
        }
        // Llama: llama, llama4
        if let Some(suffix) = arch_lower.strip_prefix("llama") {
            if suffix.starts_with('4') {
                return Some(4.0);
            }
            // Architecture is just "llama" — fall through to name-based parsing
        }
        // Gemma: gemma, gemma2, gemma3, gemma4
        if let Some(suffix) = arch_lower.strip_prefix("gemma") {
            if suffix.starts_with('4') {
                return Some(4.0);
            }
            if suffix.starts_with('3') {
                return Some(3.0);
            }
            if suffix.starts_with('2') {
                return Some(2.0);
            }
            return Some(1.0);
        }
        // Phi: phi, phi3, phimoe
        if let Some(suffix) = arch_lower.strip_prefix("phi") {
            if suffix.starts_with('4') {
                return Some(4.0);
            }
            if suffix.starts_with('3') || suffix.starts_with("moe") {
                return Some(3.0);
            }
            if suffix.starts_with('2') {
                return Some(2.0);
            }
            return Some(1.0);
        }
        // Mistral/Mixtral: mistral, mixtral
        if arch_lower.starts_with("mistral") || arch_lower.starts_with("mixtral") {
            return Some(1.0);
        }
        // Cohere: cohere, cohere2
        if let Some(suffix) = arch_lower.strip_prefix("cohere") {
            if suffix.starts_with('2') {
                return Some(2.0);
            }
            return Some(1.0);
        }
        // Falcon: falcon, falcon3
        if let Some(suffix) = arch_lower.strip_prefix("falcon") {
            if suffix.starts_with('3') {
                return Some(3.0);
            }
            return Some(1.0);
        }
        // Granite: granite, granite4
        if let Some(suffix) = arch_lower.strip_prefix("granite") {
            if suffix.starts_with('4') {
                return Some(4.0);
            }
            if suffix.starts_with("moe") {
                return Some(1.0);
            }
            return Some(1.0);
        }
    }

    // Fallback: parse generation from model name
    let name_lower = name.to_lowercase();

    // Qwen4, Qwen3.8, Qwen3.6, Qwen3.5, Qwen3, Qwen2.5, Qwen2
    if let Some(generation) = qwen_minor_generation_from_name(&name_lower) {
        return Some(generation);
    }
    if has_qwen4_name_token(&name_lower) {
        return Some(4.0);
    }
    if name_lower.contains("qwen3") {
        return Some(3.0);
    }
    if name_lower.contains("qwen2") {
        return Some(2.0);
    }

    // Llama versions from name
    if name_lower.contains("llama-4") || name_lower.contains("llama4") {
        return Some(4.0);
    }
    if name_lower.contains("llama-3.3") || name_lower.contains("llama3.3") {
        return Some(3.3);
    }
    if name_lower.contains("llama-3.2") || name_lower.contains("llama3.2") {
        return Some(3.2);
    }
    if name_lower.contains("llama-3.1") || name_lower.contains("llama3.1") {
        return Some(3.1);
    }
    if name_lower.contains("llama-3") || name_lower.contains("llama3") {
        return Some(3.0);
    }
    if name_lower.contains("llama-2") || name_lower.contains("llama2") {
        return Some(2.0);
    }

    // Gemma from name
    if name_lower.contains("gemma-4") || name_lower.contains("gemma4") {
        return Some(4.0);
    }
    if name_lower.contains("gemma-3") || name_lower.contains("gemma3") {
        return Some(3.0);
    }
    if name_lower.contains("gemma-2") || name_lower.contains("gemma2") {
        return Some(2.0);
    }

    // DeepSeek from name
    if name_lower.contains("deepseek-v4") || name_lower.contains("deepseekv4") {
        return Some(4.0);
    }
    if name_lower.contains("deepseek-v3") || name_lower.contains("deepseekv3") {
        return Some(3.0);
    }
    if name_lower.contains("deepseek-v2") || name_lower.contains("deepseekv2") {
        return Some(2.0);
    }

    // Phi from name
    if name_lower.contains("phi-4") || name_lower.contains("phi4") {
        return Some(4.0);
    }
    if name_lower.contains("phi-3") || name_lower.contains("phi3") {
        return Some(3.0);
    }

    None
}

/// Compute a generation-based quality bonus.
///
/// Each full generation above 1.0 adds a bonus to quality scoring.
/// This reflects the empirical observation that newer generations achieve
/// better quality-per-parameter than older ones.
///
/// Returns an additive bonus (0.0 if generation is unknown or <= 1.0).
pub fn generation_quality_bonus(architecture: Option<&str>, name: &str) -> f64 {
    let generation = match parse_generation(architecture, name) {
        Some(g) => g,
        None => return 0.0,
    };

    // Each full generation above 1.0 adds +3 points.
    // Capped at +9 (gen 4.0) to avoid runaway scores.
    ((generation - 1.0) * 3.0).clamp(0.0, 9.0)
}

/// Whether a model is an embedding, reranker, guard/classifier, speech (TTS/ASR) or
/// base (non-chat) checkpoint, none of which can be served for tool calls.
/// Takes the lowercased repo id and use case.
fn is_non_chat_model(name: &str, use_case: &str) -> bool {
    if [
        "embedding",
        "rerank",
        "text-to-speech",
        "transcription",
        "classification",
    ]
    .iter()
    .any(|marker| use_case.contains(marker))
    {
        return true;
    }
    let repo = name.rsplit('/').next().unwrap_or(name);
    if repo.contains("embedding") || repo.contains("reranker") || repo.contains("qwen3guard") {
        return true;
    }
    repo.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| {
            matches!(
                token,
                "base" | "embed" | "guard" | "tts" | "asr" | "classifier"
            )
        })
}

/// Model capability flags (orthogonal to UseCase).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Vision,
    ToolUse,
    Audio,
    Tts,
}

impl Capability {
    pub fn label(&self) -> &'static str {
        match self {
            Capability::Vision => "Vision",
            Capability::ToolUse => "Tool Use",
            Capability::Audio => "Audio",
            Capability::Tts => "Text-to-Speech",
        }
    }

    pub fn all() -> &'static [Capability] {
        &[
            Capability::Vision,
            Capability::ToolUse,
            Capability::Audio,
            Capability::Tts,
        ]
    }

    /// Infer capabilities from model metadata when not explicitly set in JSON.
    pub fn infer(model: &LlmModel) -> Vec<Capability> {
        let mut caps = model.capabilities.clone();
        let name = model.name.to_lowercase();
        let use_case = model.use_case.to_lowercase();

        // Vision detection
        if !caps.contains(&Capability::Vision)
            && (name.contains("vision")
                || name.contains("-vl-")
                || name.ends_with("-vl")
                || name.contains("llava")
                || name.contains("onevision")
                || name.contains("pixtral")
                || use_case.contains("vision")
                || use_case.contains("multimodal"))
        {
            caps.push(Capability::Vision);
        }

        // Tool use detection (known model families)
        let non_chat = is_non_chat_model(&name, &use_case);
        if non_chat {
            // Embedding, reranker, guard/classifier, TTS and base checkpoints
            // never return tool calls. The catalog's `tool_use` flags come
            // from the same family-name heuristic, so drop them too (#1165).
            caps.retain(|c| *c != Capability::ToolUse);
        } else if !caps.contains(&Capability::ToolUse)
            && (use_case.contains("tool")
                || use_case.contains("function call")
                || name.contains("qwen3")
                || (name.contains("qwen2.5") && name.contains("instruct"))
                || name.contains("command-r")
                || (name.contains("llama-3") && name.contains("instruct"))
                || (name.contains("mistral") && name.contains("instruct"))
                || name.contains("hermes")
                || (name.contains("gemma-3") && name.ends_with("-it"))
                || (name.contains("gemma-4") && name.ends_with("-it"))
                || name.contains("amazon-fmr/ergo"))
        {
            caps.push(Capability::ToolUse);
        }

        // Audio (speech-to-text) detection — Whisper / distil-whisper family.
        // The scraper does not set capabilities=["audio"] for new ASR models,
        // so infer it from the architecture / name / use_case the way Vision and
        // ToolUse are inferred above.
        let architecture = model.architecture.as_deref().unwrap_or("").to_lowercase();
        if !caps.contains(&Capability::Audio)
            && (architecture.contains("whisper")
                || name.contains("whisper")
                || use_case.contains("text-to-speech")
                || use_case.contains("transcription")
                || use_case.contains("speech")
                || use_case.contains("audio"))
        {
            caps.push(Capability::Audio);
        }

        if !caps.contains(&Capability::Tts) && use_case.contains("text-to-speech") {
            caps.push(Capability::Tts);
        }

        caps
    }
}

/// Model weight format — determines which inference runtime to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum ModelFormat {
    #[default]
    Gguf,
    Awq,
    Gptq,
    Autoround,
    Mlx,
    Safetensors,
    Onnx,
}

impl ModelFormat {
    /// Returns true for formats that are pre-quantized at a fixed bit width
    /// and cannot be dynamically re-quantized (AWQ, GPTQ, AutoRound).
    pub fn is_prequantized(&self) -> bool {
        matches!(
            self,
            ModelFormat::Awq | ModelFormat::Gptq | ModelFormat::Autoround
        )
    }
}

/// Use-case category for scoring weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum UseCase {
    General,
    Coding,
    Reasoning,
    Chat,
    Multimodal,
    Embedding,
}

impl UseCase {
    pub fn label(&self) -> &'static str {
        match self {
            UseCase::General => "General",
            UseCase::Coding => "Coding",
            UseCase::Reasoning => "Reasoning",
            UseCase::Chat => "Chat",
            UseCase::Multimodal => "Multimodal",
            UseCase::Embedding => "Embedding",
        }
    }

    /// Infer use-case from the model's use_case field and name.
    pub fn from_model(model: &LlmModel) -> Self {
        let name = model.name.to_lowercase();
        let use_case = model.use_case.to_lowercase();

        if use_case.contains("embedding") || name.contains("embed") || name.contains("bge") {
            UseCase::Embedding
        } else if name.contains("code") || use_case.contains("code") {
            UseCase::Coding
        } else if use_case.contains("vision") || use_case.contains("multimodal") {
            UseCase::Multimodal
        } else if use_case.contains("reason")
            || use_case.contains("chain-of-thought")
            || name.contains("deepseek-r1")
        {
            UseCase::Reasoning
        } else if use_case.contains("chat") || use_case.contains("instruction") {
            UseCase::Chat
        } else {
            UseCase::General
        }
    }
}

/// Architectures read as Multi-head Latent Attention, with the KV width
/// (`kv_lora_rank + qk_rope_head_dim`) their config.json states. Used for
/// catalog entries that do not carry the two fields themselves.
///
/// Each was checked against the config.json of the repo named beside it.
pub(crate) const LATENT_KV_WIDTH: &[(&str, u32)] = &[
    ("deepseek_v2", 576),   // deepseek-ai/DeepSeek-V2-Lite
    ("deepseek_v3", 576),   // deepseek-ai/DeepSeek-V3
    ("deepseek_v32", 576),  // deepseek-ai/DeepSeek-V3.2
    ("kimi_k2", 576),       // moonshotai/Kimi-K2-Instruct
    ("kimi_k25", 576),      // moonshotai/Kimi-K2.5
    ("kimi_k3", 576),       // moonshotai/Kimi-K3 (text_config)
    ("kimi_k31", 576),      // moonshotai/Kimi-K3.1-Pro (text_config)
    ("kimi_linear", 576),   // moonshotai/Kimi-Linear-48B-A3B-Instruct
    ("kimi_vl", 576),       // moonshotai/Kimi-VL-A3B-Instruct
    ("glm4_moe_lite", 576), // zai-org/GLM-4.7-Flash
    ("glm_moe_dsa", 576),   // zai-org/GLM-5.3
    ("glm5v", 576),         // baseten/GLM-5.2-Vision-FP8 (text_config)
    ("glm5_next", 512),     // zai-org/GLM-5.3-Flash: qk_rope_head_dim is 0
];

/// Architectures that share a name stem with the MLA families above and
/// were checked not to be MLA, so [`unclassified_latent_architectures`]
/// does not ask about them again.
pub(crate) const REVIEWED_STANDARD_ATTENTION: &[&str] = &[
    // deepseek-ai/DeepSeek-V4-Flash, DeepSeek-V4.1-Flash: no `kv_lora_rank`;
    // one 512-wide KV head. Their per-layer `compress_ratios` shrink the
    // cache further and are not modelled, so these are sized high.
    "deepseek_v4",
    "deepseek_v41",
    // deepseek-ai/DeepSeek-OCR: `use_mla` false, `kv_lora_rank` null.
    "deepseek_vl_v2",
    // zai-org/GLM-4.5: grouped-query attention, 8 KV heads of 128.
    "glm4_moe",
    // zai-org/GLM-4-9B-0414, GLM-4.1V-9B-Thinking: grouped-query attention,
    // 2 KV heads of 128, as their catalog entries record.
    "glm4",
    "glm4v",
];

/// Name stems of the model lines that have shipped MLA. A new architecture
/// under one of them is the likeliest place for the next mis-sized KV cache.
const LATENT_FAMILY_STEMS: &[&str] = &["deepseek_v", "kimi_", "glm"];

/// An architecture needs this many catalog entries before its name alone
/// asks for a review, so a one-off community `model_type` does not.
const LATENT_REVIEW_MIN_ENTRIES: usize = 10;

/// At least this share of a repo's stored elements must be one float width
/// for [`LlmModel::stored_precision`] to name it.
pub const STORED_PRECISION_MIN_SHARE: f64 = 0.9;

/// Architectures whose KV cache llmfit may be sizing wrongly, each with why.
/// Empty when every one is accounted for; the catalog test fails otherwise.
///
/// Only architectures with at least [`LATENT_REVIEW_MIN_ENTRIES`] catalog
/// entries are looked at, so a one-off community `model_type` never fails
/// the weekly refresh. An entry that states `kv_lora_rank` is sized from
/// its own config whatever this finds; what is at stake is its siblings
/// without the field (GGUF and MLX repacks, entries not yet re-scraped).
///
/// For each such architecture, from the catalog alone:
/// - Its entries state `kv_lora_rank`, so the models' own configs say MLA,
///   and [`LATENT_KV_WIDTH`] does not have it, has another width than most
///   of them state, or [`REVIEWED_STANDARD_ATTENTION`] says it is not MLA.
/// - None of its entries states one, it is named like an MLA family, and it
///   is in neither table.
pub fn unclassified_latent_architectures(models: &[LlmModel]) -> Vec<(String, String)> {
    use std::collections::BTreeMap;
    let listed = |arch: &str| {
        LATENT_KV_WIDTH
            .iter()
            .find(|(name, _)| *name == arch)
            .map(|(_, width)| *width)
    };
    // Per architecture: entry count, and per stated width how many entries
    // state it and the first repo that does.
    type Stated = BTreeMap<u32, (usize, String)>;
    let mut seen: BTreeMap<String, (usize, Stated)> = BTreeMap::new();
    for model in models {
        let Some(arch) = model.architecture.as_deref() else {
            continue;
        };
        let entry = seen.entry(arch.to_lowercase()).or_default();
        entry.0 += 1;
        if let Some(rank) = model.kv_lora_rank.filter(|rank| *rank > 0) {
            let width = rank + model.qk_rope_head_dim.unwrap_or(0);
            entry
                .1
                .entry(width)
                .or_insert_with(|| (0, model.name.clone()))
                .0 += 1;
        }
    }
    let mut out = Vec::new();
    for (arch, (entries, stated)) in seen {
        if entries < LATENT_REVIEW_MIN_ENTRIES {
            continue;
        }
        let reviewed_standard = REVIEWED_STANDARD_ATTENTION.contains(&arch.as_str());
        // The width most entries state; ties go to the smaller width.
        let usual = stated
            .iter()
            .max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.0.cmp(a.0)))
            .map(|(width, (count, repo))| (*width, *count, repo));
        match (usual, listed(&arch)) {
            (Some((width, _, _)), Some(known)) if width == known => {}
            (Some((width, count, repo)), Some(known)) => out.push((
                arch.clone(),
                format!(
                    "{count} of {entries} entries state a KV width of {width} ({repo}), but LATENT_KV_WIDTH has {known}"
                ),
            )),
            (Some((width, count, repo)), None) if reviewed_standard => out.push((
                arch.clone(),
                format!(
                    "{count} of {entries} entries state kv_lora_rank (KV width {width}, {repo}), but REVIEWED_STANDARD_ATTENTION says it is not MLA"
                ),
            )),
            (Some((width, count, repo)), None) => out.push((
                arch.clone(),
                format!(
                    "{count} of {entries} entries state kv_lora_rank ({repo}); add (\"{arch}\", {width}) to LATENT_KV_WIDTH"
                ),
            )),
            (None, None)
                if !reviewed_standard
                    && LATENT_FAMILY_STEMS
                        .iter()
                        .any(|stem| arch.starts_with(stem)) =>
            {
                out.push((
                    arch.clone(),
                    format!(
                        "{entries} entries under an MLA family name and none states kv_lora_rank; read a config.json, then add it to LATENT_KV_WIDTH or REVIEWED_STANDARD_ATTENTION"
                    ),
                ))
            }
            _ => {}
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmModel {
    pub name: String,
    pub provider: String,
    pub parameter_count: String,
    #[serde(default)]
    pub parameters_raw: Option<u64>,
    pub min_ram_gb: f64,
    pub recommended_ram_gb: f64,
    pub min_vram_gb: Option<f64>,
    pub quantization: String,
    pub context_length: u32,
    pub use_case: String,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub num_experts: Option<u32>,
    #[serde(default)]
    pub active_experts: Option<u32>,
    #[serde(default)]
    pub active_parameters: Option<u64>,
    #[serde(default)]
    pub release_date: Option<String>,
    /// Known GGUF download sources (e.g. unsloth, bartowski repos on HuggingFace)
    #[serde(default)]
    pub gguf_sources: Vec<GgufSource>,
    /// Model capabilities (vision, tool use, etc.)
    #[serde(default)]
    pub capabilities: Vec<Capability>,
    /// Explicitly declared supported languages from HuggingFace metadata.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
    /// Model weight format (gguf, awq, gptq, autoround, mlx, safetensors, onnx)
    #[serde(default)]
    pub format: ModelFormat,
    /// Number of attention heads (for tensor-parallelism compatibility checks).
    #[serde(default)]
    pub num_attention_heads: Option<u32>,
    /// Number of key-value heads for GQA (defaults to num_attention_heads if None).
    #[serde(default)]
    pub num_key_value_heads: Option<u32>,
    /// Total number of transformer layers. Used by the precise KV cache formula.
    #[serde(default)]
    pub num_hidden_layers: Option<u32>,
    /// Per-head dimension. Used by the precise KV cache formula. When absent,
    /// derived as `hidden_size / num_attention_heads` if both are known, or
    /// a name based heuristic otherwise.
    #[serde(default)]
    pub head_dim: Option<u32>,
    /// Attention layer composition for hybrid models (full attention + linear /
    /// Mamba style layers). When None, all layers are assumed to be full
    /// attention. Only full attention layers have a context-scaled KV cache;
    /// linear / recurrent layers keep fixed-size state instead.
    #[serde(default)]
    pub attention_layout: Option<AttentionLayout>,
    /// Model license (e.g. "apache-2.0", "mit", "llama3.1")
    #[serde(default)]
    pub license: Option<String>,
    /// Hidden dimension size (d_model). Used for MoE bandwidth decomposition.
    #[serde(default)]
    pub hidden_size: Option<u32>,
    /// Per-expert FFN intermediate size. Used for MoE bandwidth decomposition.
    #[serde(default)]
    pub moe_intermediate_size: Option<u32>,
    /// Vocabulary size. Used for lm_head + embedding bandwidth estimation.
    #[serde(default)]
    pub vocab_size: Option<u32>,
    /// `tie_word_embeddings` from config.json: whether the output layer reuses
    /// the input embedding table. `None` when the config does not say.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// `kv_lora_rank` from config.json: set only for Multi-head Latent
    /// Attention models, which cache one latent of this rank (plus
    /// `qk_rope_head_dim`) per token and layer instead of per-head K and V.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_lora_rank: Option<u32>,
    /// `qk_rope_head_dim` from config.json, beside `kv_lora_rank`. May be 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_rope_head_dim: Option<u32>,
    /// Stored element count per safetensors dtype (`BF16`, `F8_E4M3`, ...),
    /// from the repo's own metadata: what the weights are, whatever the repo
    /// name says. `None` for a repo without safetensors metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_dtypes: Option<std::collections::BTreeMap<String, u64>>,
    /// Elements of the n-gram embedding table stored beside the model (Qwen4),
    /// which `parameters_raw` leaves out. It is on disk with the weights, and
    /// in memory only on some runtimes: see [`crate::fit::ngram_table_gb`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_table_params: Option<u64>,
    /// HuggingFace downloads over the last 30 days, as of the catalog refresh.
    /// `None` when the count is not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_downloads: Option<u64>,
    /// Shared expert FFN intermediate size (0 if no shared experts).
    /// Present in Qwen1.5-MoE, DeepSeek-V2, Qwen3.5-MoE.
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<u32>,
    /// Model architecture string from HuggingFace config (e.g. "qwen2", "llama4",
    /// "deepseek_v3"). Used to infer model generation for quality scoring.
    #[serde(default)]
    pub architecture: Option<String>,
}

/// Composition of attention layers in a hybrid model.
///
/// Some recent architectures (Qwen3-Next, Jamba, Mamba style hybrids) mix
/// full attention layers with cheaper linear / state-space layers. Only the
/// full-attention fraction has a context-scaled KV cache, so we track the
/// split to avoid charging recurrent layers per token.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttentionLayout {
    /// Number of full self-attention layers with context-scaled KV state.
    pub full: u32,
    /// Number of linear / state-space layers with fixed-size recurrent state.
    pub linear: u32,
}

impl AttentionLayout {
    pub fn total(&self) -> u32 {
        self.full.saturating_add(self.linear)
    }

    /// Fraction of layers that are full attention and carry context-scaled KV.
    /// Returns 1.0 for an all-full model.
    pub fn compressible_fraction(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            1.0
        } else {
            self.full as f64 / total as f64
        }
    }

    /// Scale a ratio-style layout to a concrete model layer count.
    ///
    /// Name-based fallbacks describe a family ratio (for example 1 full
    /// attention layer per 4 layers for Qwen3.5). Model variants can have
    /// different layer counts, so a 16/48 template must become 6/18 on a
    /// 24-layer model rather than being clamped to 16/8.
    pub fn normalized_for_layers(&self, n_layers: u32) -> Self {
        let total = self.total();
        if total == 0 {
            return Self {
                full: n_layers,
                linear: 0,
            };
        }
        if total == n_layers {
            return *self;
        }

        let scaled_full =
            (u64::from(n_layers) * u64::from(self.full) + u64::from(total) / 2) / u64::from(total);
        let full = u32::try_from(scaled_full).unwrap_or(n_layers).min(n_layers);
        Self {
            full,
            linear: n_layers.saturating_sub(full),
        }
    }
}

/// KV cache element representation. Controls bytes per element for the
/// precise KV cache formula and (for TurboQuant) gates on runtime support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum KvQuant {
    /// fp16 / bf16, the inference default for most runtimes.
    #[default]
    #[serde(rename = "fp16")]
    Fp16,
    /// fp8 KV cache (vLLM, llama.cpp via --cache-type-k fp8 on supported builds).
    #[serde(rename = "fp8")]
    Fp8,
    /// 8 bit integer KV cache (llama.cpp `q8_0`, vLLM int8).
    #[serde(rename = "q8_0")]
    Q8_0,
    /// 4 bit integer KV cache (llama.cpp `q4_0`, vLLM int4).
    #[serde(rename = "q4_0")]
    Q4_0,
    /// TurboQuant (3 bit keys + 2 bit values + Pi/S overhead). Research
    /// integration, vLLM + CUDA only, not in upstream vLLM yet. Compression
    /// only applies to full-attention KV; recurrent state is unaffected.
    /// See https://github.com/0xSero/turboquant
    #[serde(rename = "tq")]
    TurboQuant,
}

impl KvQuant {
    pub fn label(&self) -> &'static str {
        match self {
            KvQuant::Fp16 => "fp16",
            KvQuant::Fp8 => "fp8",
            KvQuant::Q8_0 => "q8_0",
            KvQuant::Q4_0 => "q4_0",
            KvQuant::TurboQuant => "tq",
        }
    }

    /// Bytes per KV element for non-TurboQuant variants. TurboQuant is handled
    /// per layer because it only affects the full-attention slice.
    pub fn bytes_per_element(&self) -> f64 {
        match self {
            KvQuant::Fp16 => 2.0,
            KvQuant::Fp8 => 1.0,
            // ggml block_q8_0: an fp16 scale + 32 int8 per 32 elements.
            KvQuant::Q8_0 => 34.0 / 32.0,
            // ggml block_q4_0: an fp16 scale + 16 bytes of nibbles per 32 elements.
            KvQuant::Q4_0 => 18.0 / 32.0,
            // For the bookkeeping path that doesn't know about layout, assume
            // ~2.7 bits per element on the full-attention slice. The real
            // computation in `kv_cache_gb` handles the layout split.
            KvQuant::TurboQuant => 0.34,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "fp16" | "f16" | "bf16" | "default" => Some(KvQuant::Fp16),
            "fp8" | "f8" => Some(KvQuant::Fp8),
            "q8" | "q8_0" | "int8" => Some(KvQuant::Q8_0),
            "q4" | "q4_0" | "int4" => Some(KvQuant::Q4_0),
            "tq" | "turboquant" => Some(KvQuant::TurboQuant),
            _ => None,
        }
    }

    /// All KV quant options llmfit knows how to estimate. Order is best
    /// quality (fp16) to most compressed.
    pub fn all() -> &'static [KvQuant] {
        &[
            KvQuant::Fp16,
            KvQuant::Fp8,
            KvQuant::Q8_0,
            KvQuant::Q4_0,
            KvQuant::TurboQuant,
        ]
    }
}

impl std::fmt::Display for KvQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Returns true if a model's license matches any in the comma-separated filter string.
/// Models without a license never match.
pub fn matches_license_filter(license: &Option<String>, filter: &str) -> bool {
    let allowed: Vec<String> = filter
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    license
        .as_ref()
        .map(|licenses| {
            licenses
                .split(',')
                .map(|s| s.trim().to_lowercase())
                .any(|license| allowed.contains(&license))
        })
        .unwrap_or(false)
}

/// A known GGUF download source for a model on HuggingFace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufSource {
    /// HuggingFace repo ID (e.g. "unsloth/Llama-3.1-8B-Instruct-GGUF")
    pub repo: String,
    /// Provider who published the GGUF (e.g. "unsloth", "bartowski")
    pub provider: String,
    /// Whether this repo lists a vision projector GGUF. None if unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_mmproj: Option<bool>,
}

/// Returns whether a model's canonical provider or any GGUF publisher matches.
///
/// The caller supplies the matching rule so interactive filters can retain
/// exact selection semantics while CLI filters can be case-insensitive.
pub fn matches_provider_filter(model: &LlmModel, mut matches: impl FnMut(&str) -> bool) -> bool {
    matches(&model.provider)
        || model
            .gguf_sources
            .iter()
            .any(|source| matches(&source.provider))
}

/// Why a catalog entry is excluded from ranked fits (issue #969, problem 3).
///
/// The model stays in [`ModelDatabase`] either way — sanitization only
/// gates `build_model_fits`, so a demoted row must stay inspectable rather
/// than silently vanishing from the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SanitizationReason {
    /// A speculative-decoding draft head (EAGLE/DFlash/DSpark) cataloged as
    /// if it were a standalone model.
    SpecDecodeDraft,
    /// The parameter count implied by the model's own name diverges from
    /// the catalog's declared size by 4x or more.
    SizeNameDivergence,
    /// The declared `min_ram_gb` implies an implausible bits-per-parameter
    /// figure for the declared parameter count (outside `[1.0, 33.0]`).
    ImplausibleFootprint,
}

impl SanitizationReason {
    /// Stable machine code for JSON/CLI consumers.
    pub fn code(&self) -> &'static str {
        match self {
            SanitizationReason::SpecDecodeDraft => "spec_decode_draft",
            SanitizationReason::SizeNameDivergence => "size_name_divergence",
            SanitizationReason::ImplausibleFootprint => "implausible_footprint",
        }
    }
}

/// True if any hyphen/underscore/dot-delimited token in `basename` marks it
/// as a speculative-decoding draft head rather than a standalone model.
///
/// Matches per-token against `^(eagle|dflash|dspark)\d*$` (case
/// insensitive) so it never fires inside a larger word (e.g. it does not
/// match "heretic" or "flashattention"). Deliberately excludes MTP: an
/// `-MTP-` token alone is not a draft signal here, and this pattern must
/// never be broadened to match it.
fn is_speculative_decoding_draft_token(basename: &str) -> bool {
    static DRAFT_TOKEN: OnceLock<Regex> = OnceLock::new();
    let re = DRAFT_TOKEN
        .get_or_init(|| Regex::new(r"(?i)^(eagle|dflash|dspark)\d*$").expect("valid regex"));
    basename
        .split(['-', '_', '.'])
        .any(|token| !token.is_empty() && re.is_match(token))
}

/// Largest standalone `<number>B` parameter-count token found in `basename`,
/// or `None` if the name carries no such token.
///
/// Ignores MoE active-expert markers (`A3B` in `Qwen3-30B-A3B`, meaning "3B
/// active", not the model's total size) so those don't get compared against
/// the total parameter count as if they were a competing size claim.
fn name_derived_params_b(basename: &str) -> Option<f64> {
    static SIZE_TOKEN: OnceLock<Regex> = OnceLock::new();
    static ACTIVE_TOKEN: OnceLock<Regex> = OnceLock::new();
    let size_re =
        SIZE_TOKEN.get_or_init(|| Regex::new(r"(?i)^(\d+(?:\.\d+)?)b$").expect("valid regex"));
    let active_re =
        ACTIVE_TOKEN.get_or_init(|| Regex::new(r"(?i)^a\d+(?:\.\d+)?b$").expect("valid regex"));

    // Split on '.' only inside tokens that aren't already a size, so a
    // decimal like `1.7B` reaches the regex intact (issue #1101) while
    // `7B.gguf` still yields `7B`. A digits-only part followed by a size
    // part is rejoined, so a file name like `1.7B.gguf` still reads `1.7B`.
    basename
        .split(['-', '_', ' '])
        .flat_map(|token| {
            if size_re.is_match(token) {
                return vec![token.to_string()];
            }
            let parts: Vec<&str> = token.split('.').collect();
            let mut out = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len()
                    && !parts[i].is_empty()
                    && parts[i].bytes().all(|b| b.is_ascii_digit())
                {
                    let joined = format!("{}.{}", parts[i], parts[i + 1]);
                    if size_re.is_match(&joined) {
                        out.push(joined);
                        i += 2;
                        continue;
                    }
                }
                out.push(parts[i].to_string());
                i += 1;
            }
            out
        })
        .filter(|token| !active_re.is_match(token))
        .filter_map(|token| {
            size_re
                .captures(&token)
                .and_then(|c| c[1].parse::<f64>().ok())
        })
        .fold(None, |acc, v| Some(acc.map_or(v, |a: f64| a.max(v))))
}

/// `scripts/scrape_hf_models.py` floors `min_ram_gb` at this value, so for
/// small models (under ~260M params) a floored figure overstates the real
/// footprint and says nothing about bits/param on the high side.
const SCRAPED_MIN_RAM_FLOOR_GB: f64 = 1.0;

impl LlmModel {
    /// If this catalog entry should be excluded from ranked fits, the
    /// reason and a human-readable explanation. `None` for a clean entry.
    ///
    /// The model itself is never dropped from the catalog by this check —
    /// callers that rank fits (`build_model_fits`) filter on
    /// [`LlmModel::is_sanitization_demoted`] instead, so the row stays
    /// inspectable (issue #969, problem 3).
    pub fn sanitization_issue(&self) -> Option<(SanitizationReason, String)> {
        let basename = self.name.rsplit('/').next().unwrap_or(&self.name);

        if is_speculative_decoding_draft_token(basename) {
            return Some((
                SanitizationReason::SpecDecodeDraft,
                format!(
                    "'{}' looks like a speculative-decoding draft head (EAGLE/DFlash/DSpark \
                     naming), not a standalone model — excluded from ranked fits",
                    self.name
                ),
            ));
        }

        if let (Some(named_b), Some(actual_b)) =
            (name_derived_params_b(basename), self.known_params_b())
            && named_b > 0.0
            && actual_b > 0.0
        {
            let ratio = (named_b / actual_b).max(actual_b / named_b);
            if ratio >= 4.0 {
                return Some((
                    SanitizationReason::SizeNameDivergence,
                    format!(
                        "name implies ~{named_b:.1}B params but the catalog declares {actual_b:.1}B \
                         ({ratio:.1}x divergence) — excluded from ranked fits"
                    ),
                ));
            }
        }

        // A floored min_ram_gb can still prove a footprint too small (the
        // #969 case), but not too large: skip the upper bound at the floor.
        let at_scrape_floor = self.min_ram_gb <= SCRAPED_MIN_RAM_FLOOR_GB;
        if let Some(bpp) = self.implied_bits_per_param()
            && (bpp < 1.0 || (bpp > 33.0 && !at_scrape_floor))
        {
            return Some((
                SanitizationReason::ImplausibleFootprint,
                format!(
                    "declared min_ram_gb ({:.2} GB) implies {bpp:.2} bits/param at {:.1}B params, \
                     outside the plausible [1, 33] range — excluded from ranked fits",
                    self.min_ram_gb,
                    self.params_b()
                ),
            ));
        }

        None
    }

    /// Convenience predicate over [`LlmModel::sanitization_issue`].
    pub fn is_sanitization_demoted(&self) -> bool {
        self.sanitization_issue().is_some()
    }

    /// Bits per declared parameter implied by `min_ram_gb`, or `None` when
    /// the catalog doesn't record a trustworthy parameter count. A cheap
    /// forward guard against entries like "117B model at 1.2GB" (issue
    /// #969): real weights, at any quantization llmfit knows about, land
    /// well inside `[1.0, 33.0]` bits/param.
    fn implied_bits_per_param(&self) -> Option<f64> {
        let params_b = self.known_params_b()?;
        if params_b <= 0.0 {
            return None;
        }
        let bytes = self.min_ram_gb * 1024.0_f64.powi(3);
        Some(bytes * 8.0 / (params_b * 1_000_000_000.0))
    }

    /// True when the model's own repo name signals a native low-precision
    /// format (NVFP4, MXFP4) rather than GGUF. These repos ship a single
    /// upstream quantization in that format — a llama.cpp/GGUF quant
    /// hierarchy entry like `Q8_0` never applies to them (issue #969,
    /// problem 3).
    pub fn is_native_low_precision_named(&self) -> bool {
        let lower = self.name.to_lowercase();
        lower.contains("nvfp4") || lower.contains("mxfp4")
    }

    /// MLX models are Apple-only — they won't run on NVIDIA/AMD/Intel hardware.
    /// We detect them by the `-MLX-` suffix that's standard on HuggingFace
    /// (e.g. `Qwen3-8B-MLX-4bit`, `LFM2-1.2B-MLX-8bit`), or by the
    /// `mlx-community` org, whose repos don't carry it.
    pub fn is_mlx_model(&self) -> bool {
        let name_lower = self.name.to_lowercase();
        name_lower.contains("-mlx-")
            || name_lower.ends_with("-mlx")
            || name_lower.starts_with("mlx-community/")
    }

    /// Returns true if this is a natively-ternary (1.58-bit / BitNet) model.
    /// See the module-level [`is_ternary_native`] for detection rules.
    pub fn is_ternary_native(&self) -> bool {
        is_ternary_native(self.architecture.as_deref(), &self.name)
    }

    /// See the module-level [`is_mxfp4_native`] for detection rules.
    /// A gpt-oss repo whose quantization label says NVFP4 (an explicit
    /// ModelOpt/compressed-tensors NVFP4 config, whatever the name) is not.
    pub fn is_mxfp4_native(&self) -> bool {
        is_mxfp4_native(self.architecture.as_deref(), &self.name)
            && !self.quantization.eq_ignore_ascii_case("NVFP4")
    }

    /// Returns true if this model uses a fixed checkpoint (AWQ/GPTQ/
    /// AutoRound, a native NVFP4/MXFP4 safetensors repo, or a published
    /// MXFP8/BF16 checkpoint) that cannot be dynamically re-quantized.
    pub fn is_prequantized(&self) -> bool {
        self.format.is_prequantized()
            || self.is_native_fp4_safetensors()
            || self.is_published_precision_safetensors()
    }

    /// True for Ergo's MXFP8 or BF16 safetensors checkpoint, which the catalog
    /// records as `gguf` because the schema has no format for those
    /// precisions. vLLM serves that file as published. A BF16 GGUF of any
    /// other model keeps llama.cpp: `BF16` is a normal weight dtype, and the
    /// name not containing `gguf` is not evidence that the file is safetensors.
    pub fn is_published_precision_safetensors(&self) -> bool {
        let published = matches!(self.quantization.as_str(), "MXFP8" | "BF16");
        let name = self.name.to_lowercase();
        let ergo = self
            .architecture
            .as_deref()
            .is_some_and(|arch| arch.eq_ignore_ascii_case("ergo"))
            || name.contains("amazon-fmr/ergo");
        self.format == ModelFormat::Gguf
            && published
            && ergo
            && self.gguf_sources.is_empty()
            && !name.contains("gguf")
            && !name.contains("mlx")
    }

    /// True for a native NVFP4/MXFP4 repo the catalog records as `gguf`
    /// (the scraper's default for quantization configs it does not
    /// recognise). Such a repo ships packed FP4 safetensors for vLLM, not a
    /// GGUF llama.cpp can load, so it must not be scored as a llama.cpp
    /// GGUF fit. Repos with GGUF sources, GGUF repos named `…MXFP4…-GGUF`,
    /// and MLX builds keep their own paths.
    pub fn is_native_fp4_safetensors(&self) -> bool {
        let fp4 = self.is_native_low_precision_named()
            || matches!(self.quantization.to_uppercase().as_str(), "NVFP4" | "MXFP4");
        self.format == ModelFormat::Gguf
            && fp4
            && self.gguf_sources.is_empty()
            && !self.name.to_lowercase().contains("gguf")
            && !self.name.to_lowercase().contains("mlx")
            // gpt-oss fine-tunes keep OpenAI's MXFP4 checkpoint format, which
            // llama.cpp converts natively (see `is_mxfp4_native`).
            && !self.is_mxfp4_native()
    }

    /// Returns true for catalog entries that need a task-specific runtime not
    /// yet modeled by llmfit's llama.cpp/MLX/vLLM fit paths.
    pub fn requires_specialized_runtime(&self) -> bool {
        self.capabilities.contains(&Capability::Tts)
    }

    /// Returns true if vLLM can split the model's heads across `tp_size`
    /// devices (see [`tp_heads_valid`]). Falls back to name heuristics when
    /// the catalog has no head counts. TP=1 always returns true.
    pub fn supports_tp(&self, tp_size: u32) -> bool {
        if tp_size <= 1 {
            return true;
        }
        let (attn, kv) = self.infer_head_counts();
        tp_heads_valid(attn, kv, tp_size)
    }

    /// Returns all valid TP degrees in [1..=8] for this model.
    pub fn valid_tp_sizes(&self) -> Vec<u32> {
        (1..=8).filter(|&tp| self.supports_tp(tp)).collect()
    }

    /// Infer attention and KV head counts from metadata or model name heuristics.
    fn infer_head_counts(&self) -> (u32, u32) {
        if let (Some(attn), Some(kv)) = (self.num_attention_heads, self.num_key_value_heads) {
            return (attn, kv);
        }
        if let Some(attn) = self.num_attention_heads {
            return (attn, attn);
        }
        // Heuristic: infer from model name
        infer_heads_from_name(&self.name, self.params_b())
    }

    /// Bytes-per-parameter for the model's quantization level.
    fn quant_bpp(&self) -> f64 {
        quant_bpp(&self.quantization)
    }

    /// Parameter count in billions, or `None` when neither the catalog nor
    /// the model name records one.
    ///
    /// Sources, in order: the catalog fields, then the size declared by the
    /// model name when the catalog figure is implausible (see [`params_b`]
    /// for why repacked quant repos need that). Unlike [`params_b`] this
    /// still never falls back to a default: callers that use the size to
    /// *reject* a match need to tell "unknown" apart from a stand-in value,
    /// or an unsized entry gets discarded on a made-up number.
    pub fn known_params_b(&self) -> Option<f64> {
        // Deliberately the catalog's own claim and nothing else. Applying the
        // name override here too would blind `sanitization_issue`, which
        // detects a bad entry precisely by comparing what the *name* says
        // against what the *catalog* says: fold the name into both sides and
        // the ratio collapses to 1.0 and the divergence disappears.
        self.params_b_scraped()
    }

    /// Parameter count in billions as declared by the model *name*.
    ///
    /// Repackaged quantization repos (NVFP4, MXFP8, AWQ, GPTQ...) often
    /// report a `safetensors` element count for the *packed* tensors, which
    /// can be a fraction of the real parameter count. Since token generation
    /// is bandwidth-bound, an undercount inflates the tok/s estimate by
    /// roughly the same factor. The name is authoritative for these repos:
    /// `Qwen3.8-27B-NVFP4` is a 27B model whatever its tensor headers say.
    ///
    /// Returns `None` when the name carries no unambiguous size token, so
    /// callers keep the scraped value instead of substituting a guess.
    fn params_b_from_name(name: &str) -> Option<f64> {
        let chars: Vec<char> = name.to_lowercase().chars().collect();
        let mut best: Option<f64> = None;

        for (i, &c) in chars.iter().enumerate() {
            if c != 'b' {
                continue;
            }
            // The token must end here: "27b-nvfp4" ends at '-', "8b" at EOL.
            if chars.get(i + 1).is_some_and(|n| n.is_alphanumeric()) {
                continue;
            }
            // Walk back over the digits and at most one decimal point. Some
            // repos write the point as an underscore (`stablelm-2-1_6b` is
            // 1.6B), so accept `_` as a decimal separator too — but only
            // between digits, so a plain separator as in `internlm2_5-7b`
            // still ends the token.
            let mut start = i;
            let mut seen_dot = false;
            while start > 0 {
                let p = chars[start - 1];
                if p.is_ascii_digit() {
                    start -= 1;
                } else if (p == '.' || p == '_')
                    && !seen_dot
                    && start >= 2
                    && chars[start - 2].is_ascii_digit()
                {
                    seen_dot = true;
                    start -= 1;
                } else {
                    break;
                }
            }
            if start == i {
                continue; // bare "b", no number
            }
            // What precedes the number decides whether this is a real total:
            //   "-27b"  -> yes, a size token
            //   "a3b"   -> no, that is the MoE *active* count
            //   "8x7b"  -> no, experts x per-expert, not a total
            if start > 0 {
                let prev = chars[start - 1];
                if prev == 'x' || prev.is_alphanumeric() {
                    continue;
                }
            }
            // "17b-16e" -> no, the expert count that follows marks the number
            // in front of it as the *active* count.
            if Self::followed_by_expert_count(&chars, i) {
                continue;
            }
            let token: String = chars[start..i]
                .iter()
                .map(|c| if *c == '_' { '.' } else { *c })
                .collect();
            if let Ok(v) = token.parse::<f64>() {
                if v > 0.0 && best.is_none_or(|b| v > b) {
                    best = Some(v);
                }
            }
        }
        best
    }

    /// True when the size token ending at `b_index` is immediately followed by
    /// an expert count, as in `17B-16E`.
    ///
    /// Llama 4 names lead with the *active* parameter count and then the
    /// number of experts: `Llama-4-Scout-17B-16E` is 17B active across 16
    /// experts but 109B in total, so reading that `17B` as a total understates
    /// the model six-fold — the same reason `8x7B` is declined above.
    ///
    /// Adjacency is what carries the meaning, and testing the whole name
    /// instead is too blunt. `DeepSeek-V4-Flash-0731-120B-REAM-104E` states a
    /// genuine 120B total and an expert count separately; vetoing its name
    /// would leave the NVFP4 repack of it at the 61.3B its packed tensors
    /// report, which is the very defect this override exists to correct.
    /// Adjacency also keeps learning-rate suffixes clear, since `-2e-5` in
    /// `Qwen3-4B-SFT-science-2e-5` never sits against the size token.
    fn followed_by_expert_count(chars: &[char], b_index: usize) -> bool {
        let mut j = b_index + 1;
        if chars.get(j).is_none_or(|c| !matches!(c, '-' | '_' | '.')) {
            return false;
        }
        j += 1;
        let digits_start = j;
        while chars.get(j).is_some_and(|c| c.is_ascii_digit()) {
            j += 1;
        }
        if j == digits_start || chars.get(j) != Some(&'e') {
            return false;
        }
        chars.get(j + 1).is_none_or(|c| !c.is_alphanumeric())
    }

    /// Parameter count in billions taken from the catalog fields alone.
    fn params_b_scraped(&self) -> Option<f64> {
        if let Some(raw) = self.parameters_raw {
            return Some(raw as f64 / 1_000_000_000.0);
        }
        // Parse from string like "7B", "1.1B", "137M"
        let s = self.parameter_count.trim().to_uppercase();
        if let Some(num_str) = s.strip_suffix('B') {
            num_str.parse::<f64>().ok()
        } else if let Some(num_str) = s.strip_suffix('M') {
            num_str.parse::<f64>().ok().map(|v| v / 1000.0)
        } else {
            None
        }
    }

    /// Relative shortfall beyond which a scraped count is treated as
    /// implausible and the name-declared size wins. Legitimate rounding
    /// ("8B" recorded as 8.03B) stays well inside this; packed-tensor
    /// undercounts observed in the wild sit at 44% to 71% off.
    const PARAM_NAME_OVERRIDE_TOLERANCE: f64 = 0.25;

    /// Tensor-packing markers that identify a *requantized repack* of another
    /// model, as opposed to a derivative that merely inherits its parent's
    /// name.
    ///
    /// This distinction is what makes the override safe. A repack keeps the
    /// parent architecture and changes only how the weights are encoded, so
    /// the parent's size in the name still holds however the packed tensor
    /// headers count. A pruned, distilled or draft derivative keeps the name
    /// but genuinely is a different size — `gpt-oss-120b-reap-48` really is
    /// 45.1B, and `gpt-oss-120b-Eagle3-short-context` really is 0.8B. Sizing
    /// either from its name would be as wrong as the undercount this override
    /// exists to correct, only in the opposite direction.
    const REPACK_MARKERS: [&'static str; 9] = [
        "nvfp4", "mxfp4", "mxfp8", "awq", "gptq", "int4", "int8", "w4a16", "w8a16",
    ];

    fn is_quant_repack(name: &str) -> bool {
        let lower = name.to_lowercase();
        Self::REPACK_MARKERS
            .iter()
            .any(|marker| lower.contains(marker))
    }

    pub fn params_b(&self) -> f64 {
        let scraped = self.params_b_scraped();
        // A packing marker proves the weights were re-encoded, not that the
        // name still describes the artifact: draft heads get repacked too and
        // keep the parent's size token, so
        // `Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash` scrapes 663M and would
        // be sized 30B. `is_speculative_decoding_draft_token` is the project's
        // existing definition of a draft head, already used by
        // `sanitization_issue`; reusing it keeps one definition instead of two
        // that can drift apart. It deliberately does not match `MTP`, which is
        // a head bundled inside the parent rather than a standalone draft, so
        // a repacked MTP build is still corrected.
        let basename = self.name.rsplit('/').next().unwrap_or(&self.name);
        let named = if Self::is_quant_repack(&self.name)
            && !is_speculative_decoding_draft_token(basename)
        {
            Self::params_b_from_name(&self.name)
        } else {
            None
        };
        match (scraped, named) {
            // The override is deliberately one-directional. The defect it
            // corrects — a repacked repo counting packed tensors — can only
            // ever report *fewer* parameters than the model has, so a scraped
            // figure that is larger than the name is evidence about something
            // else and must be kept. Firing on the absolute gap instead sized
            // `Llama-4-Scout-17B-16E` (109B, name states the active count) as
            // 17B, which would have the fit checker recommend a model that
            // cannot load — a worse failure than the undercount.
            (Some(s), Some(n)) if n - s > n * Self::PARAM_NAME_OVERRIDE_TOLERANCE => n,
            (Some(s), _) => s,
            (None, Some(n)) => n,
            (None, None) => 7.0,
        }
    }

    /// Approximate on-disk size (GB) for a given quantization level.
    /// This is just the stored weights: (params_b + n-gram table) * bytes_per_param.
    pub fn estimate_disk_gb(&self, quant: &str) -> f64 {
        (self.params_b() + self.ngram_table_params_b()) * quant_bpp(quant)
    }

    /// `ngram_table_params` in billions, 0 for a model without a table.
    pub(crate) fn ngram_table_params_b(&self) -> f64 {
        self.ngram_table_params.unwrap_or(0) as f64 / 1e9
    }

    /// Effective bytes-per-param for the compute-bound fixed component of MoE
    /// per-token bandwidth. Captures the ratio of compute time to weight-read
    /// time for attention-sized matrix operations.
    /// Calibrated to K=3.2 from RX 6900 XT benchmarks across Q2_K, Q4_K_M, Q8_0.
    /// The default for architectures without a fitted entry — see
    /// `moe_tier1_fixed_bpp` in `fit.rs`.
    pub const MOE_FIXED_EFFECTIVE_BPP: f64 = 3.2;

    /// Decompose MoE per-token bandwidth into scalable (FFN) and fixed components.
    ///
    /// Returns (active_ffn_params_billions, fixed_params_billions) or None if
    /// insufficient architecture metadata is available.
    ///
    /// The fixed component includes: attention layers (Q,K,V,O), MoE router,
    /// shared experts (if any), output head (lm_head), and embedding table.
    /// These are compute-bound and don't scale with quantization, so we use
    /// MOE_FIXED_EFFECTIVE_BPP to convert them to bandwidth-equivalent bytes.
    pub fn moe_bandwidth_decomposition(&self) -> Option<(f64, f64)> {
        if !self.is_moe {
            return None;
        }

        let hidden = self.hidden_size? as f64;
        let layers = self.num_hidden_layers? as f64;
        let active_exp = self.active_experts? as f64;
        let expert_inter = self.moe_intermediate_size? as f64;
        let vocab = self.vocab_size? as f64;
        let n_experts = self.num_experts.unwrap_or(8) as f64;

        // Head dimensions: prefer explicit head_dim, derive from hidden/heads
        let n_heads = self.num_attention_heads.unwrap_or(1) as f64;
        let n_kv = self
            .num_key_value_heads
            .unwrap_or(self.num_attention_heads.unwrap_or(1)) as f64;
        let hd = self
            .head_dim
            .map(|h| h as f64)
            .unwrap_or_else(|| hidden / n_heads);

        // Active routed expert FFN params (SwiGLU: 3 projections per expert)
        let active_ffn = layers * active_exp * 3.0 * hidden * expert_inter;

        // Attention params per layer: Q + K + V + O
        let attn_per_layer = 2.0 * n_heads * hd * hidden + 2.0 * n_kv * hd * hidden;
        let attn_total = layers * attn_per_layer;

        // Shared expert FFN (Qwen1.5-MoE, DeepSeek-V2, Qwen3.5)
        let shared_inter = self.shared_expert_intermediate_size.unwrap_or(0) as f64;
        let shared_ffn = layers * 3.0 * hidden * shared_inter;

        // Router: one gate projection per layer
        let router = layers * n_experts * hidden;

        // Output head + embedding (both are hidden × vocab)
        let lm_head = vocab * hidden;
        let embedding = vocab * hidden;

        let fixed = attn_total + shared_ffn + router + lm_head + embedding;

        Some((active_ffn / 1_000_000_000.0, fixed / 1_000_000_000.0))
    }

    /// Estimate memory required (GB) at a given quantization and context length.
    /// Defaults to fp16 KV cache. Use `estimate_memory_gb_with_kv` to override.
    pub fn estimate_memory_gb(&self, quant: &str, ctx: u32) -> f64 {
        self.estimate_memory_gb_with_kv(quant, ctx, KvQuant::Fp16)
    }

    /// Estimate memory required (GB) with an explicit KV cache quantization.
    /// Formula: model_weights + KV_cache + runtime_overhead, in GiB like the
    /// pools it is graded against (`weights_gib`).
    pub fn estimate_memory_gb_with_kv(&self, quant: &str, ctx: u32, kv: KvQuant) -> f64 {
        let bpp = quant_bpp(quant);
        let params = self.params_b();
        let model_mem = weights_gib(params, bpp);
        let kv_cache = self.kv_cache_gb(ctx, kv);
        // Runtime overhead (CUDA/Metal context, buffers, and fixed recurrent
        // state for hybrid models). Recurrent state is not context-scaled KV.
        let overhead = 0.5;
        model_mem + kv_cache + overhead
    }

    /// KV cache size in GB at the given context length and KV quant.
    ///
    /// Uses the precise per layer formula when `num_hidden_layers`,
    /// `num_key_value_heads`, and `head_dim` are known:
    ///
    /// `kv_bytes = 2 * n_layers * n_kv_heads * head_dim * ctx * dtype_bytes`
    ///
    /// Falls back to a coarse `params * ctx` approximation when the metadata
    /// is missing so older catalog entries don't regress.
    ///
    /// Only full attention layers (per `attention_layout`) contribute to the
    /// context-scaled cache. Linear / state-space layers keep fixed-size
    /// recurrent state, which is not a KV cache and is covered by the fixed
    /// runtime-overhead allowance in memory estimates.
    pub fn kv_cache_gb(&self, ctx: u32, kv: KvQuant) -> f64 {
        let params = self.params_b();
        let layout = self.effective_attention_layout();

        // Ergo mixes 16 global layers with 48 sliding-window layers (window
        // 512). Those local layers are attention, not recurrent state: their
        // cache is the window, on top of the global layers' full context.
        if let Some((full_layers, sliding_layers, window)) = self.ergo_sliding_attention()
            && let Some(head_dim) = self.head_dim
        {
            let n_kv_heads = self
                .num_key_value_heads
                .or(self.num_attention_heads)
                .unwrap_or(8);
            let bpe = kv.bytes_per_element();
            let layer_bytes = |tokens: f64| -> f64 {
                2.0 * f64::from(n_kv_heads) * f64::from(head_dim) * tokens * bpe
            };
            let full = layer_bytes(f64::from(ctx)) * f64::from(full_layers);
            let slide = layer_bytes(f64::from(ctx.min(window))) * f64::from(sliding_layers);
            return (full + slide) / 1_073_741_824.0;
        }

        // MLA caches one compressed latent per token and layer, not K and V per head.
        if let (Some(n_layers), Some(width)) = (self.num_hidden_layers, self.mla_kv_width()) {
            let full_layers = layout.map(|l| l.full).unwrap_or(n_layers);
            let total_bytes =
                width as f64 * ctx as f64 * kv.bytes_per_element() * f64::from(full_layers);
            return total_bytes / 1_073_741_824.0;
        }

        // Precise path: requires layer count, KV head count, head dim.
        if let (Some(n_layers), Some(head_dim)) = (self.num_hidden_layers, self.head_dim) {
            let n_kv_heads = self
                .num_key_value_heads
                .or(self.num_attention_heads)
                .unwrap_or(8);

            let bytes_per_layer =
                |bpe: f64| -> f64 { 2.0 * n_kv_heads as f64 * head_dim as f64 * ctx as f64 * bpe };

            let full_layers = layout.map(|l| l.full).unwrap_or(n_layers);
            let total_bytes = bytes_per_layer(kv.bytes_per_element()) * f64::from(full_layers);

            return total_bytes / 1_073_741_824.0;
        }

        // Fallback: coarse linear approximation, scaled by KV quant ratio.
        // Historical formula was 0.000008 * params_b * ctx (assumes fp16).
        let baseline_fp16 = 0.000008 * params * ctx as f64;
        let attention_fraction = layout.map(|l| l.compressible_fraction()).unwrap_or(1.0);
        let scale = attention_fraction * kv.bytes_per_element() / 2.0;
        baseline_fp16 * scale
    }

    /// Ergo's split: every 4th layer attends to the whole context, and the
    /// rest attend to the last 512 tokens (`global_attention_every_n_layers`
    /// and `local_attention_window` in config.json).
    ///
    /// Returns `(global_layers, sliding_layers, window_tokens)`.
    fn ergo_sliding_attention(&self) -> Option<(u32, u32, u32)> {
        let arch = self.architecture.as_deref().unwrap_or("").to_lowercase();
        let name = self.name.to_lowercase();
        if arch != "ergo" && !name.contains("amazon-fmr/ergo") {
            return None;
        }
        let layers = self.num_hidden_layers?;
        let full = layers / 4;
        Some((full, layers.saturating_sub(full), 512))
    }

    /// Per-token, per-layer KV cache width for Multi-head Latent Attention
    /// models: `kv_lora_rank + qk_rope_head_dim`. llama.cpp and vLLM cache
    /// only this latent.
    ///
    /// The model's own config wins: a catalog entry scraped with
    /// `kv_lora_rank` is MLA whatever its architecture is called. Entries
    /// without it (scraped before the field existed, or a repo with no
    /// config.json of its own) fall back to [`LATENT_KV_WIDTH`].
    ///
    /// A sparse-attention indexer on top (`glm_moe_dsa`, `deepseek_v32`,
    /// `kimi_k31`, `glm5_next`) keeps its own per-token keys, which are not
    /// counted.
    pub(crate) fn mla_kv_width(&self) -> Option<u32> {
        if let Some(rank) = self.kv_lora_rank.filter(|rank| *rank > 0) {
            return Some(rank + self.qk_rope_head_dim.unwrap_or(0));
        }
        let arch = self.architecture.as_deref()?.to_lowercase();
        LATENT_KV_WIDTH
            .iter()
            .find(|(name, _)| *name == arch)
            .map(|(_, width)| *width)
    }

    /// The precision most of this repo's weights are stored at, read from
    /// its safetensors metadata: `("FP8" | "BF16" | "F32", share)`.
    ///
    /// `None` unless one float width holds at least
    /// [`STORED_PRECISION_MIN_SHARE`] of the stored elements. Packed 4-bit
    /// checkpoints keep their weights in integer tensors beside float scales
    /// and unpacked layers, so their metadata does not name one width and
    /// they are left to the repo name.
    pub fn stored_precision(&self) -> Option<(&'static str, f64)> {
        let dtypes = self.weight_dtypes.as_ref()?;
        let total: u64 = dtypes.values().sum();
        if total == 0 {
            return None;
        }
        let count = |tags: &[&str]| -> u64 { tags.iter().filter_map(|tag| dtypes.get(*tag)).sum() };
        [
            ("FP8", count(&["F8_E4M3", "F8_E5M2"])),
            ("BF16", count(&["BF16", "F16"])),
            ("F32", count(&["F32"])),
        ]
        .into_iter()
        .map(|(label, n)| (label, n as f64 / total as f64))
        .find(|(_, share)| *share >= STORED_PRECISION_MIN_SHARE)
    }

    /// Coarse per-session recurrent-state estimate (GB) for hybrid SSM /
    /// linear-attention models (Qwen3.5, Jamba, Mamba hybrids). The linear
    /// layers keep a fixed-size state per sequence, independent of context, so
    /// each concurrent session pays it on top of its KV cache. This is a
    /// deliberately rough estimate for capacity planning, not an exact
    /// accounting: linear_layers * hidden_size * C, with C fitted to a measured
    /// Qwen3.5 hybrid (48 linear layers, hidden 5120 -> ~150 MiB per sequence).
    /// Zero for pure attention models and when hidden_size is unknown.
    pub fn recurrent_state_estimate_gb(&self) -> f64 {
        let hidden = match self.hidden_size {
            Some(h) => f64::from(h),
            None => return 0.0,
        };
        let linear = self
            .effective_attention_layout()
            .map(|l| l.linear)
            .unwrap_or(0);
        if linear == 0 {
            return 0.0;
        }
        // ~640 bytes per (linear layer x hidden unit), fitted to the measured
        // hybrid above. Approximate by design.
        const BYTES_PER_LAYER_HIDDEN: f64 = 640.0;
        f64::from(linear) * hidden * BYTES_PER_LAYER_HIDDEN / 1_073_741_824.0
    }

    /// Select the best quantization level that fits within a memory budget.
    /// Returns the quant name and estimated memory in GB, or None if nothing fits.
    pub fn best_quant_for_budget(&self, budget_gb: f64, ctx: u32) -> Option<(&'static str, f64)> {
        self.best_quant_for_budget_with(budget_gb, ctx, QUANT_HIERARCHY)
    }

    /// Select the best quantization from a custom hierarchy that fits within a memory budget.
    pub fn best_quant_for_budget_with(
        &self,
        budget_gb: f64,
        ctx: u32,
        hierarchy: &[&'static str],
    ) -> Option<(&'static str, f64)> {
        Self::best_quant_for_budget_sized(budget_gb, ctx, hierarchy, |q, ctx| {
            self.estimate_memory_gb(q, ctx)
        })
    }

    /// As `best_quant_for_budget_with`, with `size(quant, ctx)` giving each
    /// candidate's memory in the pool the budget describes.
    pub(crate) fn best_quant_for_budget_sized(
        budget_gb: f64,
        ctx: u32,
        hierarchy: &[&'static str],
        size: impl Fn(&str, u32) -> f64,
    ) -> Option<(&'static str, f64)> {
        // Try best quality first
        for &q in hierarchy {
            let mem = size(q, ctx);
            if mem <= budget_gb {
                return Some((q, mem));
            }
        }
        // Try halving context once
        let half_ctx = ctx / 2;
        if half_ctx >= 1024 {
            for &q in hierarchy {
                let mem = size(q, half_ctx);
                if mem <= budget_gb {
                    return Some((q, mem));
                }
            }
        }
        None
    }

    /// Resolved attention layout: explicit metadata if present, otherwise a
    /// best effort heuristic based on the model name. Returns `None` for
    /// plain dense transformers (which the KV estimator treats as all-full).
    pub fn effective_attention_layout(&self) -> Option<AttentionLayout> {
        let layout = self
            .attention_layout
            .or_else(|| infer_attention_layout_from_name(&self.name))?;

        // A broad name match must not erase known attention KV. Repositories
        // such as `CobraMamba/mamba-gpt-*` are Llama/Mistral models, while
        // other hybrids carry explicit attention-head metadata despite having
        // "mamba" or "rwkv" in their names. In contradictory cases, fall back
        // to the conservative all-full behavior (`None`). This also protects
        // caches written by older versions that persisted the name heuristic
        // into `attention_layout` as though it were explicit metadata.
        if layout.full == 0 && !self.zero_attention_layout_is_plausible() {
            return None;
        }

        Some(match self.num_hidden_layers {
            Some(n_layers) => layout.normalized_for_layers(n_layers),
            None => layout,
        })
    }

    fn zero_attention_layout_is_plausible(&self) -> bool {
        if self.num_attention_heads.is_some() || self.num_key_value_heads.is_some() {
            return false;
        }

        let Some(architecture) = self.architecture.as_deref() else {
            return true;
        };
        let architecture = architecture.to_lowercase();
        let recurrent = architecture.contains("mamba") || architecture.starts_with("rwkv");
        let hybrid_or_attention = architecture.contains("hybrid")
            || architecture.contains("llama")
            || architecture.contains("mistral")
            || architecture.contains("qwen")
            || architecture.contains("gemma");
        recurrent && !hybrid_or_attention
    }

    /// For MoE models, compute estimated VRAM for active experts only.
    /// Returns None for dense models.
    pub fn moe_active_vram_gb(&self) -> Option<f64> {
        self.moe_active_vram_gb_at(&self.quantization)
    }

    /// Active-expert VRAM at a specific quantization, for MoE models. Like
    /// [`Self::moe_active_vram_gb`] but at `quant` rather than the model's own
    /// quantization, which the concurrency estimator needs since it picks its
    /// own quant. Returns None for dense models.
    pub fn moe_active_vram_gb_at(&self, quant: &str) -> Option<f64> {
        if !self.is_moe {
            return None;
        }
        let active_params = self.active_parameters? as f64;
        let bpp = quant_bpp(quant);
        let size_gb = (active_params * bpp) / (1024.0 * 1024.0 * 1024.0);
        Some((size_gb * 1.1).max(0.5))
    }

    /// Returns true if this model is MLX-specific (Apple Silicon only).
    /// MLX models are identified by having "-MLX" in their name, or by
    /// coming from the `mlx-community` org.
    pub fn is_mlx_only(&self) -> bool {
        let name_upper = self.name.to_uppercase();
        name_upper.contains("-MLX") || name_upper.starts_with("MLX-COMMUNITY/")
    }

    /// For MoE models, compute RAM needed for offloaded (inactive) experts.
    /// Returns None for dense models.
    pub fn moe_offloaded_ram_gb(&self) -> Option<f64> {
        if !self.is_moe {
            return None;
        }
        let active = self.active_parameters? as f64;
        let total = self.parameters_raw? as f64;
        let inactive = total - active;
        if inactive <= 0.0 {
            return Some(0.0);
        }
        let bpp = self.quant_bpp();
        Some((inactive * bpp) / (1024.0 * 1024.0 * 1024.0))
    }
}

/// Intermediate struct matching the JSON schema from the scraper.
/// Extra fields are ignored when mapping to LlmModel.
#[derive(Debug, Clone, Deserialize)]
struct HfModelEntry {
    name: String,
    provider: String,
    parameter_count: String,
    #[serde(default)]
    parameters_raw: Option<u64>,
    min_ram_gb: f64,
    recommended_ram_gb: f64,
    min_vram_gb: Option<f64>,
    quantization: String,
    context_length: u32,
    use_case: String,
    #[serde(default)]
    is_moe: bool,
    #[serde(default)]
    num_experts: Option<u32>,
    #[serde(default)]
    active_experts: Option<u32>,
    #[serde(default)]
    active_parameters: Option<u64>,
    #[serde(default)]
    release_date: Option<String>,
    #[serde(default)]
    gguf_sources: Vec<GgufSource>,
    #[serde(default)]
    capabilities: Vec<Capability>,
    #[serde(default)]
    languages: Vec<String>,
    #[serde(default)]
    format: ModelFormat,
    #[serde(default)]
    hf_downloads: u64,
    #[serde(default)]
    hf_likes: u64,
    #[serde(default)]
    num_attention_heads: Option<u32>,
    #[serde(default)]
    num_key_value_heads: Option<u32>,
    #[serde(default)]
    num_hidden_layers: Option<u32>,
    #[serde(default)]
    head_dim: Option<u32>,
    #[serde(default)]
    hidden_size: Option<u32>,
    #[serde(default)]
    vocab_size: Option<u32>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    kv_lora_rank: Option<u32>,
    #[serde(default)]
    qk_rope_head_dim: Option<u32>,
    #[serde(default)]
    weight_dtypes: Option<std::collections::BTreeMap<String, u64>>,
    #[serde(default)]
    ngram_table_params: Option<u64>,
    #[serde(default)]
    moe_intermediate_size: Option<u32>,
    #[serde(default)]
    shared_expert_intermediate_size: Option<u32>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    pipeline_tag: Option<String>,
}

const HF_MODELS_JSON: &str = include_str!("../data/hf_models.json");
const ONNX_MODELS_JSON: &str = include_str!("../data/onnx_models.json");

/// Repo IDs (lowercased) the embedded catalog marks as uncensored, built
/// lazily once from `hf_models.json`. A model whose name is in this set is
/// uncensored even when its repo name carries no refusal-removal marker.
static UNCENSORED_NAMES: OnceLock<HashSet<String>> = OnceLock::new();

/// Deserialize the embedded catalog and collect the lowercased names of
/// entries whose `uncensored` flag is true.
fn uncensored_names(json: &str) -> HashSet<String> {
    #[derive(Deserialize)]
    struct Entry {
        name: String,
        #[serde(default)]
        uncensored: bool,
    }
    let entries: Vec<Entry> =
        serde_json::from_str(json).expect("Failed to parse embedded hf_models.json");
    entries
        .into_iter()
        .filter(|e| e.uncensored)
        .map(|e| e.name.to_lowercase())
        .collect()
}

/// True when the embedded catalog marks `name` (a full repo id, compared
/// case-insensitively) as uncensored.
pub(crate) fn catalog_marks_uncensored(name: &str) -> bool {
    UNCENSORED_NAMES
        .get_or_init(|| uncensored_names(HF_MODELS_JSON))
        .contains(&name.to_lowercase())
}

/// Intermediate struct matching the ONNX seed catalog.
///
/// The source catalog keeps ONNX-specific file sizes. This converter projects
/// those entries into the common LlmModel shape consumed by fit scoring and UI.
#[derive(Debug, Clone, Deserialize)]
struct OnnxModelEntry {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    parameters: Option<String>,
    #[serde(default)]
    parameter_count: Option<String>,
    #[serde(default)]
    parameters_raw: Option<u64>,
    #[serde(default)]
    min_ram_gb: Option<f64>,
    #[serde(default)]
    recommended_ram_gb: Option<f64>,
    #[serde(default)]
    min_vram_gb: Option<f64>,
    #[serde(default)]
    quantization: Option<String>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    use_case: Option<String>,
    #[serde(default)]
    capabilities: Vec<Capability>,
    format: ModelFormat,
    #[serde(default)]
    license: Option<String>,
    onnx_files: std::collections::BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CatalogModel {
    #[serde(flatten)]
    pub model: LlmModel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pipeline_tag: Option<String>,
}

impl CatalogModel {
    pub(crate) fn canonical_slug(&self) -> String {
        canonical_slug(&self.model.name)
    }
}

pub struct ModelDatabase {
    models: Vec<LlmModel>,
    pipeline_tags: std::collections::HashMap<String, String>,
}

impl Default for ModelDatabase {
    fn default() -> Self {
        Self::new()
    }
}

/// Normalize a model name/ID to a canonical slug for deduplication.
///
/// Strips the `org/` prefix, lowercases, and collapses `-`/`_`/`.` so that
/// `meta-llama/Llama-3.1-8B` and `meta-llama/llama-3.1-8b` compare equal.
pub(crate) fn canonical_slug(name: &str) -> String {
    let slug = name.split('/').next_back().unwrap_or(name);
    slug.to_lowercase().replace(['-', '_', '.'], "")
}

/// The original metadata of the repo that supplies a duplicate group's identity.
struct HfIdentityMetadata {
    /// Raw count, formatted count, and the n-gram table left out of both.
    parameters: Option<(Option<u64>, String, Option<u64>)>,
    release_date: Option<String>,
}

impl HfIdentityMetadata {
    fn from_entry(entry: &HfModelEntry) -> Self {
        // The catalog requires positive raw counts. Older entries can supply
        // only the formatted count, which the model can already read.
        let has_parameters = entry
            .parameters_raw
            .or_else(|| parse_parameter_count_raw(&entry.parameter_count))
            .is_some_and(|count| count > 0);
        Self {
            parameters: has_parameters.then(|| {
                (
                    entry.parameters_raw,
                    entry.parameter_count.clone(),
                    entry.ngram_table_params,
                )
            }),
            release_date: entry
                .release_date
                .as_ref()
                .filter(|date| !date.trim().is_empty())
                .cloned(),
        }
    }

    fn apply_to(self, entry: &mut HfModelEntry) {
        if let Some((raw, count, ngram_table)) = self.parameters {
            entry.parameters_raw = raw;
            entry.parameter_count = count;
            entry.ngram_table_params = ngram_table;
        }
        if let Some(date) = self.release_date {
            entry.release_date = Some(date);
        }
    }
}

/// Deduplicate a list of [`HfModelEntry`] records by canonical name slug, merging duplicates.
///
/// Uses [`canonical_slug`] as the deduplication key so that entries differing
/// only in org-prefix casing (e.g. `Meta/Llama-3` vs `meta-llama/Llama-3`)
/// are collapsed into a single record.  The merge strategy keeps the "best"
/// value for every field:
///
/// - Identity (`name`, `provider`, `format`, `quantization`, `architecture`,
///   `use_case`): taken from the most-downloaded duplicate, i.e. the upstream
///   repo rather than a re-upload; ties keep the first-seen record.
/// - Parameter count and release date: the identity record's value when known,
///   with the highest raw parameter count or latest date as independent fallbacks.
/// - RAM, VRAM, context: higher wins.
/// - MoE info: if either entry is MoE the result is MoE.
/// - `capabilities`, `languages`, `gguf_sources`: union (no duplicates).
/// - `hf_downloads`, `hf_likes`: maximum.
/// - Architecture fields (`num_attention_heads`, etc.): the identity record's
///   value, falling back to the first non-`None` duplicate.
fn dedupe_hf_entries(entries: Vec<HfModelEntry>) -> Vec<HfModelEntry> {
    let mut map: std::collections::HashMap<String, (HfModelEntry, Option<HfIdentityMetadata>)> =
        std::collections::HashMap::new();
    // First-seen order of each key. HashMap iteration order is randomly
    // seeded per process, so returning `into_values()` shuffled the whole
    // database on every run, and every stable sort downstream inherited it.
    let mut order: Vec<String> = Vec::new();

    for entry in entries {
        let key = canonical_slug(&entry.name);
        if !map.contains_key(&key) {
            order.push(key.clone());
        }
        match map.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert((entry, None));
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let (existing, identity_metadata) = slot.get_mut();
                let mut entry = entry;
                // The most-downloaded duplicate is the canonical upstream repo
                // and supplies the record's identity (name, provider,
                // format, architecture). First-seen used to win, so whenever
                // the scraper happened to emit a re-upload first (e.g.
                // `mobilint/Qwen2.5-7B-Instruct`, 12k downloads) it replaced
                // `Qwen/Qwen2.5-7B-Instruct` (5.7M downloads) in the catalog.
                if entry.hf_downloads > existing.hf_downloads {
                    std::mem::swap(existing, &mut entry);
                    *identity_metadata = None;
                }

                // Capture the winner before merging. The aggregate must keep
                // its max/latest values in case the next identity has a gap.
                identity_metadata.get_or_insert_with(|| HfIdentityMetadata::from_entry(existing));
                merge_duplicate_entry(existing, entry);
            }
        }
    }

    order
        .into_iter()
        .filter_map(|key| {
            let (mut entry, identity_metadata) = map.remove(&key)?;
            if let Some(metadata) = identity_metadata {
                metadata.apply_to(&mut entry);
            }
            Some(entry)
        })
        .collect()
}

/// Fold a duplicate into the aggregate. Identity metadata is applied after the fold.
fn merge_duplicate_entry(existing: &mut HfModelEntry, entry: HfModelEntry) {
    // Accumulate the fallback parameter count with the higher raw value, and
    // the n-gram table it leaves out: another duplicate may still count it.
    if entry.parameters_raw.unwrap_or(0) > existing.parameters_raw.unwrap_or(0) {
        existing.parameter_count = entry.parameter_count.clone();
        existing.parameters_raw = entry.parameters_raw;
        existing.ngram_table_params = entry.ngram_table_params;
    }
    // Keep the higher memory requirements.
    if entry.min_ram_gb > existing.min_ram_gb {
        existing.min_ram_gb = entry.min_ram_gb;
    }
    if entry.recommended_ram_gb > existing.recommended_ram_gb {
        existing.recommended_ram_gb = entry.recommended_ram_gb;
    }
    if entry.min_vram_gb.unwrap_or(0.0) > existing.min_vram_gb.unwrap_or(0.0) {
        existing.min_vram_gb = entry.min_vram_gb;
    }
    // Keep the larger context length.
    if entry.context_length > existing.context_length {
        existing.context_length = entry.context_length;
    }
    // Merge MoE fields: if either is MoE, keep MoE info.
    if entry.is_moe && !existing.is_moe {
        existing.is_moe = true;
        existing.num_experts = entry.num_experts;
        existing.active_experts = entry.active_experts;
        existing.active_parameters = entry.active_parameters;
    }
    // Accumulate the latest fallback release date.
    if entry.release_date > existing.release_date {
        existing.release_date = entry.release_date.clone();
    }
    // Merge capabilities (union, no duplicates).
    for cap in &entry.capabilities {
        if !existing.capabilities.contains(cap) {
            existing.capabilities.push(*cap);
        }
    }
    // Merge languages (union, no duplicates).
    for lang in &entry.languages {
        if !existing.languages.contains(lang) {
            existing.languages.push(lang.clone());
        }
    }
    // Merge gguf_sources (union by repo).
    for src in &entry.gguf_sources {
        if let Some(known) = existing
            .gguf_sources
            .iter_mut()
            .find(|s| s.repo == src.repo)
        {
            known.has_mmproj = known.has_mmproj.or(src.has_mmproj);
        } else {
            existing.gguf_sources.push(src.clone());
        }
    }
    // Popularity: keep maximum across duplicates.
    if entry.hf_downloads > existing.hf_downloads {
        existing.hf_downloads = entry.hf_downloads;
    }
    if entry.hf_likes > existing.hf_likes {
        existing.hf_likes = entry.hf_likes;
    }
    // Architecture fields: keep first non-None value (these are
    // architectural facts that should be identical across duplicates;
    // if they differ, the first-seen wins as a conservative default).
    if existing.num_attention_heads.is_none() {
        existing.num_attention_heads = entry.num_attention_heads;
    }
    if existing.num_key_value_heads.is_none() {
        existing.num_key_value_heads = entry.num_key_value_heads;
    }
    if existing.num_hidden_layers.is_none() {
        existing.num_hidden_layers = entry.num_hidden_layers;
    }
    if existing.head_dim.is_none() {
        existing.head_dim = entry.head_dim;
    }
    if existing.license.is_none() {
        existing.license = entry.license.clone();
    }
    // The identity record can come from a later duplicate (see
    // dedupe_hf_entries), so fill every remaining architecture field from
    // the other record too; MoE bandwidth estimates need these.
    if existing.hidden_size.is_none() {
        existing.hidden_size = entry.hidden_size;
    }
    if existing.vocab_size.is_none() {
        existing.vocab_size = entry.vocab_size;
    }
    if existing.moe_intermediate_size.is_none() {
        existing.moe_intermediate_size = entry.moe_intermediate_size;
    }
    if existing.shared_expert_intermediate_size.is_none() {
        existing.shared_expert_intermediate_size = entry.shared_expert_intermediate_size;
    }
    if existing.tie_word_embeddings.is_none() {
        existing.tie_word_embeddings = entry.tie_word_embeddings;
    }
    // The two MLA fields describe one config, so they move together.
    if existing.kv_lora_rank.is_none() && entry.kv_lora_rank.is_some() {
        existing.kv_lora_rank = entry.kv_lora_rank;
        existing.qk_rope_head_dim = entry.qk_rope_head_dim;
    }
    // weight_dtypes is not merged: it describes how one repo stores its
    // weights, and duplicates span owners (an FP8 original and a BF16
    // mirror share a slug), so it stays with the record's identity repo.
    if existing.architecture.is_none() {
        existing.architecture = entry.architecture;
    }
}

/// Map a JSON catalog entry to a [`CatalogModel`], inferring capabilities while
/// leaving attention-layout heuristics to `effective_attention_layout` so
/// they can be validated against architecture metadata.
fn catalog_model_from_entry(e: HfModelEntry) -> CatalogModel {
    let mut model = LlmModel {
        name: e.name,
        provider: e.provider,
        parameter_count: e.parameter_count,
        parameters_raw: e.parameters_raw,
        min_ram_gb: e.min_ram_gb,
        recommended_ram_gb: e.recommended_ram_gb,
        min_vram_gb: e.min_vram_gb,
        quantization: e.quantization,
        context_length: e.context_length,
        use_case: e.use_case,
        is_moe: e.is_moe,
        num_experts: e.num_experts,
        active_experts: e.active_experts,
        active_parameters: e.active_parameters,
        release_date: e.release_date,
        gguf_sources: e.gguf_sources,
        capabilities: e.capabilities,
        languages: e.languages,
        format: e.format,
        num_attention_heads: e.num_attention_heads,
        num_key_value_heads: e.num_key_value_heads,
        num_hidden_layers: e.num_hidden_layers,
        head_dim: e.head_dim,
        attention_layout: None,
        hidden_size: e.hidden_size,
        moe_intermediate_size: e.moe_intermediate_size,
        vocab_size: e.vocab_size,
        tie_word_embeddings: e.tie_word_embeddings,
        kv_lora_rank: e.kv_lora_rank,
        qk_rope_head_dim: e.qk_rope_head_dim,
        weight_dtypes: e.weight_dtypes,
        ngram_table_params: e.ngram_table_params,
        // The scraper also writes 0 when the count is missing.
        hf_downloads: (e.hf_downloads > 0).then_some(e.hf_downloads),
        shared_expert_intermediate_size: e.shared_expert_intermediate_size,
        license: e.license,
        architecture: e.architecture,
    };
    model.capabilities = Capability::infer(&model);
    // Embedding, classification and speech pipelines never return tool calls,
    // whatever the family-name heuristic baked into the catalog (#1165).
    if e.pipeline_tag.as_deref().is_some_and(|tag| {
        matches!(
            tag,
            "feature-extraction"
                | "sentence-similarity"
                | "text-classification"
                | "automatic-speech-recognition"
                | "text-to-speech"
                | "audio-to-audio"
        )
    }) {
        model.capabilities.retain(|c| *c != Capability::ToolUse);
    }
    CatalogModel {
        model,
        pipeline_tag: e.pipeline_tag,
    }
}

fn parse_parameter_count_raw(parameter_count: &str) -> Option<u64> {
    let trimmed = parameter_count.trim().to_uppercase();
    let (number, multiplier) = if let Some(number) = trimmed.strip_suffix('B') {
        (number, 1_000_000_000.0)
    } else if let Some(number) = trimmed.strip_suffix('M') {
        (number, 1_000_000.0)
    } else {
        return None;
    };

    number
        .parse::<f64>()
        .ok()
        .map(|value| (value * multiplier).round() as u64)
}

fn normalize_onnx_quantization(quant: &str) -> String {
    match quant.trim().to_lowercase().as_str() {
        "fp32" | "f32" => "F32".to_string(),
        "fp16" | "f16" | "bf16" => "F16".to_string(),
        "q8" | "int8" | "uint8" | "q8_0" => "Q8_0".to_string(),
        "q4" | "q4f16" | "bnb4" | "int4" | "q4_0" => "Q4_0".to_string(),
        other => other.to_string(),
    }
}

fn select_onnx_quantization(
    onnx_files: &std::collections::BTreeMap<String, u64>,
) -> Option<(&str, u64)> {
    for preferred in ["q4", "q4f16", "bnb4", "q8", "int8", "uint8", "fp16", "fp32"] {
        if let Some(bytes) = onnx_files.get(preferred) {
            return Some((preferred, *bytes));
        }
    }

    onnx_files
        .iter()
        .min_by_key(|(_, bytes)| *bytes)
        .map(|(quant, bytes)| (quant.as_str(), *bytes))
}

fn infer_onnx_context_length(id: &str, display_name: Option<&str>) -> u32 {
    let text = match display_name {
        Some(name) => format!("{id} {name}").to_lowercase(),
        None => id.to_lowercase(),
    };

    if text.contains("32k") || text.contains("qwen2.5") {
        32_768
    } else if text.contains("8k") || text.contains("smollm") {
        8_192
    } else {
        4_096
    }
}

fn infer_onnx_use_case(id: &str, display_name: Option<&str>) -> String {
    let text = match display_name {
        Some(name) => format!("{id} {name}").to_lowercase(),
        None => id.to_lowercase(),
    };

    if text.contains("instruct") || text.contains("chat") || text.contains("-it") {
        "Instruction-following chat".to_string()
    } else {
        "General purpose text generation".to_string()
    }
}

impl OnnxModelEntry {
    fn into_model(self) -> LlmModel {
        assert_eq!(
            self.format,
            ModelFormat::Onnx,
            "onnx_models.json entries must use format = \"onnx\""
        );

        let (selected_quant, selected_bytes) = select_onnx_quantization(&self.onnx_files)
            .expect("onnx_models.json entries must include at least one ONNX file size");
        let weights_gib = selected_bytes as f64 / 1_073_741_824.0;
        let min_ram_gb = self.min_ram_gb.unwrap_or((weights_gib * 1.2).max(0.5));
        let recommended_ram_gb = self
            .recommended_ram_gb
            .unwrap_or((weights_gib * 2.0).max(min_ram_gb));
        let min_vram_gb = self.min_vram_gb.or(Some((weights_gib * 1.1).max(0.5)));
        let parameter_count = self
            .parameter_count
            .or(self.parameters)
            .unwrap_or_else(|| "Unknown".to_string());
        let display_name = self.name.as_deref();
        let provider = self
            .provider
            .unwrap_or_else(|| self.id.split('/').next().unwrap_or("unknown").to_string());
        let quantization = self
            .quantization
            .as_deref()
            .map(normalize_onnx_quantization)
            .unwrap_or_else(|| normalize_onnx_quantization(selected_quant));

        let mut model = LlmModel {
            name: self.id.clone(),
            provider,
            parameter_count: parameter_count.clone(),
            parameters_raw: self
                .parameters_raw
                .or_else(|| parse_parameter_count_raw(&parameter_count)),
            min_ram_gb,
            recommended_ram_gb,
            min_vram_gb,
            quantization,
            context_length: self
                .context_length
                .unwrap_or_else(|| infer_onnx_context_length(&self.id, display_name)),
            use_case: self
                .use_case
                .unwrap_or_else(|| infer_onnx_use_case(&self.id, display_name)),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: self.capabilities,
            languages: vec![],
            format: ModelFormat::Onnx,
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: self.license,
            architecture: None,
        };
        model.capabilities = Capability::infer(&model);
        model
    }
}

/// Parse the compile-time embedded JSON into a flat `Vec<CatalogModel>`.
fn load_embedded() -> Vec<CatalogModel> {
    let entries: Vec<HfModelEntry> =
        serde_json::from_str(HF_MODELS_JSON).expect("Failed to parse embedded hf_models.json");
    // Deduplicate before mapping: ensures downstream code never sees two rows
    // for the same model slug with conflicting metadata.
    let mut models: Vec<CatalogModel> = dedupe_hf_entries(entries)
        .into_iter()
        .map(catalog_model_from_entry)
        .collect();

    let onnx_entries: Vec<OnnxModelEntry> =
        serde_json::from_str(ONNX_MODELS_JSON).expect("Failed to parse embedded onnx_models.json");
    let onnx_models: Vec<LlmModel> = onnx_entries
        .into_iter()
        .map(OnnxModelEntry::into_model)
        .collect();
    let onnx_names: std::collections::HashSet<&str> = onnx_models
        .iter()
        .map(|model| model.name.as_str())
        .collect();
    models.retain(|entry| !onnx_names.contains(entry.model.name.as_str()));
    models.extend(onnx_models.into_iter().map(|model| CatalogModel {
        model,
        pipeline_tag: None,
    }));
    models
}

/// A published per-token active-parameter count, used to overrule a catalog
/// figure that contradicts it.
///
/// `hf_models.json` derives `active_parameters` from each repo's
/// `config.json`, and for the gpt-oss 120B geometry that derivation
/// double-counts the SwiGLU expert projections: it records 9.31B where the
/// model card publishes 5.1B. Active parameters are what the MoE decode
/// estimate divides bandwidth by, so a 1.8x error there is a ~2x throughput
/// error (issue #969, problem 2).
///
/// Matched on architecture plus expert geometry rather than repo name, so the
/// dozens of gpt-oss-120b re-uploads and fine-tunes in the catalog are
/// corrected alongside `openai/gpt-oss-120b` itself.
struct PublishedMoeActive {
    /// Lowercased HF `model_type` prefix the entry must carry.
    architecture_prefix: &'static str,
    num_experts: u32,
    active_experts: u32,
    /// Total parameters of the published model. An entry qualifies only if
    /// its own total is within [`ACTIVE_PARAMS_TOTAL_TOLERANCE`] of this.
    total_params: f64,
    /// Active parameters per token, from the model card.
    active_params: f64,
}

/// Published MoE active-parameter counts. Deliberately tiny: every entry
/// overrules catalog data, so each one needs a citable source and a geometry
/// specific enough that it cannot match a different model.
const PUBLISHED_MOE_ACTIVE: &[PublishedMoeActive] = &[
    // openai/gpt-oss-120b model card: 116.8B total, 5.1B active per token,
    // 128 experts with 4 routed per token.
    // https://huggingface.co/openai/gpt-oss-120b
    //
    // The 20B sibling (32 experts, 3.53B recorded vs 3.6B published) is
    // within noise and deliberately has no entry here.
    PublishedMoeActive {
        architecture_prefix: "gpt_oss",
        num_experts: 128,
        active_experts: 4,
        total_params: 116.8e9,
        active_params: 5.1e9,
    },
];

/// How far an entry's total parameter count may sit from the published
/// figure and still count as the same model. Wide enough to cover re-uploads
/// that round differently or add a few hundred million parameters
/// (`gpt-oss-safeguard-120b`, 120.4B), narrow enough to leave pruned
/// derivatives (`gpt-oss-120b-reap-48`, 45B) alone.
const ACTIVE_PARAMS_TOTAL_TOLERANCE: f64 = 0.10;

/// Below this ratio the catalog figure is treated as agreeing with the
/// published one and left untouched, so the table only ever fires on entries
/// that are actually wrong.
const ACTIVE_PARAMS_DIVERGENCE: f64 = 1.2;

/// Overrule `active_parameters` on entries whose catalog figure contradicts a
/// published one. A no-op for every model not named by
/// [`PUBLISHED_MOE_ACTIVE`].
fn apply_published_moe_active(models: &mut [LlmModel]) {
    for model in models.iter_mut() {
        let Some(architecture) = model.architecture.as_deref() else {
            continue;
        };
        let architecture = architecture.to_lowercase();
        let (Some(num_experts), Some(active_experts), Some(current)) = (
            model.num_experts,
            model.active_experts,
            model.active_parameters,
        ) else {
            continue;
        };
        let total = model.params_b() * 1e9;

        for known in PUBLISHED_MOE_ACTIVE {
            if !architecture.starts_with(known.architecture_prefix)
                || num_experts != known.num_experts
                || active_experts != known.active_experts
            {
                continue;
            }
            if (total - known.total_params).abs()
                > known.total_params * ACTIVE_PARAMS_TOTAL_TOLERANCE
            {
                continue;
            }
            let current = current as f64;
            let divergence = (current / known.active_params).max(known.active_params / current);
            if divergence >= ACTIVE_PARAMS_DIVERGENCE {
                model.active_parameters = Some(known.active_params as u64);
            }
            break;
        }
    }
}

/// Full path to the user's custom model overlay file, alongside the update
/// cache (e.g. `~/.local/share/llmfit/custom_models.json` on Linux).
/// The `LLMFIT_CUSTOM_MODELS` env var overrides the location.
pub fn custom_models_file() -> Option<std::path::PathBuf> {
    if let Ok(path) = std::env::var("LLMFIT_CUSTOM_MODELS") {
        return Some(std::path::PathBuf::from(path));
    }
    Some(crate::update::cache_dir()?.join("custom_models.json"))
}

/// Load user-defined models from a JSON file using the same entry schema as
/// the embedded catalog (`hf_models.json`). Returns an error string for a
/// present-but-invalid file so callers can warn instead of silently dropping
/// hand-written entries; a missing file is `Ok(vec![])`.
fn load_custom_models_from(path: &std::path::Path) -> Result<Vec<CatalogModel>, String> {
    if !path.exists() {
        return Ok(vec![]);
    }
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let entries: Vec<HfModelEntry> = serde_json::from_str(&content)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    Ok(dedupe_hf_entries(entries)
        .into_iter()
        .map(catalog_model_from_entry)
        .collect())
}

fn overlay_custom_models(models: &mut Vec<CatalogModel>, custom: Vec<CatalogModel>) {
    let custom_keys: std::collections::HashSet<String> =
        custom.iter().map(CatalogModel::canonical_slug).collect();
    models.retain(|m| !custom_keys.contains(&m.canonical_slug()));
    models.extend(custom);
}

impl ModelDatabase {
    /// Load only the compile-time embedded model list (no cache).
    /// Used internally by the updater to determine which models are already known.
    pub fn embedded() -> Self {
        Self::from_catalog(load_embedded())
    }

    /// Load the embedded model list **and** merge user custom models and any
    /// locally cached models.
    ///
    /// Precedence: custom models (see [`custom_models_file`]) replace embedded
    /// entries with the same canonical slug; cached models (from
    /// `llmfit update`) are appended only for slugs not already present.
    /// A missing cache/custom file is ignored; a *corrupt* custom file prints
    /// a warning to stderr so hand-written entries don't vanish silently.
    pub fn new() -> Self {
        let mut models = load_embedded();

        // Overlay user-defined models: same slug replaces the embedded entry,
        // new slugs are appended.
        if let Some(path) = custom_models_file() {
            match load_custom_models_from(&path) {
                Ok(custom) if !custom.is_empty() => overlay_custom_models(&mut models, custom),
                Ok(_) => {}
                Err(e) => eprintln!("Warning: skipping custom models: {e}"),
            }
        }

        // Merge cached models (from `llmfit update`) without duplicating.
        // canonical_slug normalizes org/ prefix, case, and separators so that
        // e.g. `meta-llama/Llama-3.1-8B` and `meta-llama/llama-3.1-8b` are
        // treated as the same model.
        let existing_keys: std::collections::HashSet<String> =
            models.iter().map(CatalogModel::canonical_slug).collect();

        for cached in crate::update::load_catalog_cache() {
            if !existing_keys.contains(&cached.canonical_slug()) {
                models.push(cached);
            }
        }

        Self::from_catalog(models)
    }

    fn from_catalog(entries: Vec<CatalogModel>) -> Self {
        let mut pipeline_tags = std::collections::HashMap::new();
        let mut models: Vec<_> = entries
            .into_iter()
            .map(|entry| {
                if let Some(tag) = entry
                    .pipeline_tag
                    .as_deref()
                    .map(str::trim)
                    .filter(|tag| !tag.is_empty() && *tag != "unknown")
                {
                    pipeline_tags.insert(entry.model.name.clone(), tag.to_owned());
                }
                entry.model
            })
            .collect();
        // Last, so it also covers the custom overlay and the update cache —
        // both carry the same derived `active_parameters` the embedded
        // catalog does.
        apply_published_moe_active(&mut models);

        ModelDatabase {
            models,
            pipeline_tags,
        }
    }

    /// Primary pipeline recorded for an exact catalog name (`LlmModel::name`).
    /// Returns `None` for an unknown name or unspecified task. Tags are open-ended
    /// and do not guarantee that a particular runtime supports the task.
    pub fn pipeline_tag(&self, name: &str) -> Option<&str> {
        self.pipeline_tags.get(name).map(String::as_str)
    }

    pub fn get_all_models(&self) -> &Vec<LlmModel> {
        &self.models
    }

    pub fn find_model(&self, query: &str) -> Vec<&LlmModel> {
        let query_lower = query.to_lowercase();
        // Space-separated terms must all match, like the TUI search.
        let terms: Vec<&str> = query_lower.split_whitespace().collect();
        self.models
            .iter()
            .filter(|m| {
                let name = m.name.to_lowercase();
                let provider = m.provider.to_lowercase();
                let size = m.parameter_count.to_lowercase();
                terms
                    .iter()
                    .all(|t| name.contains(t) || provider.contains(t) || size.contains(t))
            })
            .collect()
    }

    pub fn models_fitting_system(
        &self,
        available_ram_gb: f64,
        has_gpu: bool,
        vram_gb: Option<f64>,
    ) -> Vec<&LlmModel> {
        self.models
            .iter()
            .filter(|m| {
                // Check RAM requirement
                let ram_ok = m.min_ram_gb <= available_ram_gb;

                // If model requires GPU and system has GPU, check VRAM
                if let Some(min_vram) = m.min_vram_gb {
                    if has_gpu {
                        if let Some(system_vram) = vram_gb {
                            ram_ok && min_vram <= system_vram
                        } else {
                            // GPU detected but VRAM unknown, allow but warn
                            ram_ok
                        }
                    } else {
                        // Model prefers GPU but can run on CPU with enough RAM
                        ram_ok && available_ram_gb >= m.recommended_ram_gb
                    }
                } else {
                    ram_ok
                }
            })
            .collect()
    }
}

/// Infer an attention layout from the model name for known hybrid families.
/// Returns `None` for plain dense / all-full transformers (which is the safe
/// default for the KV cache estimator: assume all layers are full attention).
///
/// The numbers here come from the published configs of each family as of
/// 2026 Q1. They're a best effort starting point and should be replaced
/// with values scraped from `config.json` whenever the metadata is available.
pub fn infer_attention_layout_from_name(name: &str) -> Option<AttentionLayout> {
    let lower = name.to_lowercase();

    // Qwen3-Next series: roughly 1 full attention layer per 4 layers,
    // remainder are linear / gated DeltaNet style. The A3B (35B total)
    // variant ships with 10 full out of 40 according to the TurboQuant
    // benchmark in 0xSero/turboquant.
    if lower.contains("qwen3-next") || lower.contains("qwen3.5-next") {
        return Some(AttentionLayout {
            full: 10,
            linear: 30,
        });
    }

    // Qwen3.5 / Qwen3.6 / Qwen3.8 hybrid models use 1 full attention per 4
    // layers (`full_attention_interval: 4` in their configs). These values
    // are ratio templates; `effective_attention_layout` scales them to the
    // model's actual `num_hidden_layers`.
    // The dense 27B variants have 64 layers → 16 full + 48 linear.
    // The MoE A3B variants have 40 layers → 10 full + 30 linear.
    // Qwen3.8-2.4T-A95B has 92 layers → 23 full + 69 linear.
    if lower.contains("qwen3.5-") || lower.contains("qwen3.6-") || lower.contains("qwen3.8-") {
        if lower.contains("-a95b") {
            return Some(AttentionLayout {
                full: 23,
                linear: 69,
            });
        }
        if lower.contains("-a3b") || lower.contains("-a10b") || lower.contains("-a17b") {
            return Some(AttentionLayout {
                full: 10,
                linear: 30,
            });
        }
        // Dense variants share the same 1:3 ratio; 16/48 is the 27B template.
        return Some(AttentionLayout {
            full: 16,
            linear: 48,
        });
    }

    // Jamba (Mamba + Transformer hybrid). Jamba 1.5 Mini and Large both
    // use a 1:7 attention to mamba ratio in their 32 layer blocks.
    if lower.contains("jamba") {
        return Some(AttentionLayout {
            full: 4,
            linear: 28,
        });
    }

    // Zamba2 (Mamba2 + shared attention). Zamba2-7B has 2 shared attention
    // blocks and 54 mamba layers per the model card.
    if lower.contains("zamba") {
        return Some(AttentionLayout {
            full: 2,
            linear: 54,
        });
    }

    // RWKV / Mamba pure SSM models: no full attention at all. We still
    // report them so the KV estimator can short circuit. Compressible
    // fraction is 0, so KV quant savings will correctly show as zero.
    if lower.contains("mamba") || lower.contains("rwkv") {
        return Some(AttentionLayout { full: 0, linear: 1 });
    }

    None
}

/// vLLM's tensor-parallel head rule: attention heads must split evenly
/// (`attn % tp == 0`), and KV heads must either split evenly
/// (`kv % tp == 0`) or, for GQA/MQA models with fewer KV heads than ranks,
/// be replicated (`tp % kv == 0`).
pub fn tp_heads_valid(attn: u32, kv: u32, tp: u32) -> bool {
    if tp <= 1 {
        return true;
    }
    attn > 0 && kv > 0 && attn % tp == 0 && (kv % tp == 0 || tp % kv == 0)
}

/// Infer attention and KV head counts from the model name and parameter count.
/// Used as a fallback when explicit head counts are not available in the model metadata.
fn infer_heads_from_name(name: &str, params_b: f64) -> (u32, u32) {
    let name_lower = name.to_lowercase();

    // Qwen family
    if name_lower.contains("qwen") {
        if params_b > 100.0 {
            return (128, 16);
        } else if params_b > 50.0 {
            return (64, 8);
        } else if params_b > 25.0 {
            return (40, 8);
        } else if params_b > 10.0 {
            return (40, 8);
        } else if params_b > 5.0 {
            return (32, 8);
        } else {
            return (16, 4);
        }
    }

    // Llama family
    if name_lower.contains("llama") {
        if name_lower.contains("scout") || name_lower.contains("maverick") {
            return (64, 8);
        } else if params_b > 60.0 {
            return (64, 8);
        } else if params_b > 20.0 {
            return (48, 8);
        } else if params_b > 5.0 {
            return (32, 8);
        } else {
            return (16, 8);
        }
    }

    // DeepSeek family
    if name_lower.contains("deepseek") {
        if params_b > 200.0 {
            return (128, 16);
        } else if params_b > 50.0 {
            return (64, 8);
        } else if params_b > 25.0 {
            return (40, 8);
        } else if params_b > 10.0 {
            return (40, 8);
        } else {
            return (32, 8);
        }
    }

    // Mistral/Mixtral
    if name_lower.contains("mistral") || name_lower.contains("mixtral") {
        if params_b > 100.0 {
            return (96, 8);
        } else if params_b > 20.0 {
            return (32, 8);
        } else {
            return (32, 8);
        }
    }

    // Gemma
    if name_lower.contains("gemma") {
        if params_b > 20.0 {
            return (32, 16);
        } else if params_b > 5.0 {
            return (16, 8);
        } else {
            return (8, 4);
        }
    }

    // Phi
    if name_lower.contains("phi") {
        if params_b > 10.0 {
            return (40, 10);
        } else {
            return (32, 8);
        }
    }

    // MiniMax
    if name_lower.contains("minimax") {
        return (48, 8);
    }

    // Default: common pattern based on param count
    if params_b > 100.0 {
        (128, 16)
    } else if params_b > 50.0 {
        (64, 8)
    } else if params_b > 20.0 {
        (32, 8)
    } else if params_b > 5.0 {
        (32, 8)
    } else {
        (16, 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncensored_names_collects_lowercased_names_with_uncensored_flag() {
        let json = r#"[
            {"name": "org/Uncensored-Model", "uncensored": true},
            {"name": "org/Plain-Model"},
            {"name": "org/Also-Uncensored", "uncensored": true}
        ]"#;
        let names = uncensored_names(json);
        assert!(names.contains("org/uncensored-model"));
        assert!(names.contains("org/also-uncensored"));
        assert!(!names.contains("org/plain-model"));
    }

    #[test]
    fn quant_is_recognized_matches_quant_bpp_labels() {
        // Accepted: labels quant_bpp sizes without the fallback.
        assert!(quant_is_recognized("Q8_0"));
        assert!(quant_is_recognized("Q4_K_M"));
        assert!(quant_is_recognized("IQ4_XS"));
        assert!(quant_is_recognized("IQ3_M"));
        assert!(!quant_is_recognized("iq4_xs"));
        assert!(!quant_is_recognized("iq3_m"));
        assert!(quant_is_recognized("F32"));
        assert!(quant_is_recognized("mlx-4bit"));
        assert!(quant_is_recognized("AWQ-8bit"));
        assert!(quant_is_recognized("GPTQ-Int4"));
        assert!(quant_is_recognized("MXFP4"));
        assert!(quant_is_recognized("MXFP8"));
        // Wrong case must not pass: sizing matches exact labels.
        assert!(!quant_is_recognized("q8_0"));
        assert!(!quant_is_recognized("bogus_quant"));
        // AutoRound is sized by quant_bpp at the AWQ/GPTQ scale, so it is
        // accepted rather than falling through to the 0.58 default.
        assert!(quant_is_recognized("AutoRound-4bit"));
        assert!(quant_is_recognized("AutoRound-8bit"));
        // Native ternary labels have their own quant_bpp arm.
        assert!(quant_is_recognized("I2_S"));
        assert!(quant_is_recognized("TQ2_0"));
        assert!(quant_is_recognized("TQ1_0"));
        assert!(quant_is_recognized("AutoRound-6bit"));
        assert!(quant_is_recognized("NVFP4"));
        assert!(!quant_is_recognized("nvfp4"));
        assert!(!quant_is_recognized("AutoRound-3bit"));
    }

    #[test]
    fn quant_sizes_autoround_6bit_and_nvfp4() {
        assert_eq!(quant_bpp("AutoRound-6bit"), 0.75);
        assert_eq!(quant_bytes_per_param("AutoRound-6bit"), 0.75);
        assert_eq!(quant_bytes_per_param("NVFP4"), 0.56);
        assert_eq!(quant_speed_multiplier("NVFP4"), 1.15);
        assert_eq!(quant_bpp("NVFP4"), 0.58);
        assert!(quant_bpp("AutoRound-4bit") < quant_bpp("AutoRound-6bit"));
        assert!(quant_bpp("AutoRound-6bit") < quant_bpp("AutoRound-8bit"));
        assert!(quant_bpp("AutoRound-6bit") < quant_bpp("Q6_K"));
        assert!(quant_bytes_per_param("AutoRound-4bit") < quant_bytes_per_param("AutoRound-6bit"));
        assert!(quant_bytes_per_param("AutoRound-6bit") < quant_bytes_per_param("AutoRound-8bit"));
        assert!(quant_bytes_per_param("NVFP4") > quant_bytes_per_param("MXFP4"));
        assert!(quant_bytes_per_param("NVFP4") > quant_bytes_per_param("Q4_K_M"));
        assert!(quant_bytes_per_param("NVFP4") < quant_bytes_per_param("Q5_K_M"));
        assert_eq!(
            quant_speed_multiplier("NVFP4"),
            quant_speed_multiplier("MXFP4")
        );
    }

    #[test]
    fn quant_quality_penalty_covers_catalog_labels() {
        assert_eq!(quant_quality_penalty("AutoRound-6bit"), -1.0);
        assert_eq!(
            quant_quality_penalty("AutoRound-6bit"),
            quant_quality_penalty("Q6_K")
        );
        assert!(quant_quality_penalty("AutoRound-6bit") >= quant_quality_penalty("AutoRound-4bit"));
        assert!(quant_quality_penalty("AutoRound-6bit") <= quant_quality_penalty("AutoRound-8bit"));
        assert_eq!(quant_quality_penalty("AutoRound-2bit"), -12.0);
        assert_eq!(quant_quality_penalty("GPTQ-Int2"), -12.0);
        assert_eq!(
            quant_quality_penalty("AutoRound-2bit"),
            quant_quality_penalty("Q2_K")
        );
        assert!(quant_quality_penalty("GPTQ-Int2") < quant_quality_penalty("GPTQ-Int4"));
        assert_eq!(quant_quality_penalty("NVFP4"), -3.0);
        assert_eq!(
            quant_quality_penalty("NVFP4"),
            quant_quality_penalty("AWQ-4bit")
        );
        assert!(quant_quality_penalty("NVFP4") < quant_quality_penalty("MXFP4"));
    }

    #[test]
    fn two_bit_catalog_labels_keep_the_fallback_sizing() {
        for label in ["AutoRound-2bit", "GPTQ-Int2"] {
            assert!(!quant_is_recognized(label), "{label}");
            assert_eq!(quant_bpp(label), 0.58, "{label}");
            assert_eq!(quant_bytes_per_param(label), 0.5, "{label}");
            assert_eq!(quant_speed_multiplier(label), 1.0, "{label}");
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // Custom model overlay tests
    // ────────────────────────────────────────────────────────────────────

    const CUSTOM_ENTRY_JSON: &str = r#"[{
        "name": "acme/CustomNet-7B",
        "provider": "acme",
        "parameter_count": "7B",
        "min_ram_gb": 5.0,
        "recommended_ram_gb": 8.0,
        "min_vram_gb": 5.0,
        "quantization": "Q4_K_M",
        "context_length": 32768,
        "use_case": "Testing"
    }]"#;

    fn write_temp_json(name: &str, content: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("llmfit-test-{}-{name}", std::process::id()));
        std::fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn embedded_pipeline_tags_distinguish_specialists() {
        let db = ModelDatabase::embedded();
        for (name, tag) in [
            ("LiquidAI/LFM2-350M-ENJP-MT", "translation"),
            ("nomic-ai/nomic-embed-text-v1.5", "sentence-similarity"),
            (
                "openai/whisper-large-v3-turbo",
                "automatic-speech-recognition",
            ),
            ("hexgrad/Kokoro-82M", "text-to-speech"),
            ("zai-org/GLM-OCR", "image-to-text"),
        ] {
            assert_eq!(db.pipeline_tag(name), Some(tag), "{name}");
        }
        assert_eq!(
            db.pipeline_tag("onnx-community/Phi-3-mini-4k-instruct"),
            None
        );
        assert_eq!(db.pipeline_tag("not-in-catalog"), None);
    }

    #[test]
    fn catalog_pipeline_tags_are_optional_and_open_ended() {
        for (tag, expected) in [
            (None, None),
            (Some("  "), None),
            (Some("unknown"), None),
            (Some("future-pipeline"), Some("future-pipeline")),
        ] {
            let mut rows: Vec<HfModelEntry> = serde_json::from_str(CUSTOM_ENTRY_JSON).unwrap();
            rows[0].pipeline_tag = tag.map(str::to_owned);
            let db = ModelDatabase::from_catalog(
                rows.into_iter().map(catalog_model_from_entry).collect(),
            );
            assert_eq!(db.pipeline_tag("acme/CustomNet-7B"), expected);
        }
    }

    #[test]
    fn test_load_custom_models_missing_file_is_empty() {
        let path = std::path::Path::new("/nonexistent/llmfit-custom-models.json");
        assert_eq!(load_custom_models_from(path).unwrap().len(), 0);
    }

    #[test]
    fn test_load_custom_models_parses_minimal_entry() {
        let path = write_temp_json("minimal.json", CUSTOM_ENTRY_JSON);
        let models = load_custom_models_from(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(models.len(), 1);
        let m = &models[0].model;
        assert_eq!(m.name, "acme/CustomNet-7B");
        assert_eq!(m.context_length, 32768);
        assert_eq!(m.quantization, "Q4_K_M");
        assert_eq!(m.tie_word_embeddings, None);

        // An untied flag in a custom model file reaches the model.
        let untied = CUSTOM_ENTRY_JSON.replace(
            r#""use_case""#,
            r#""tie_word_embeddings": false, "use_case""#,
        );
        let path = write_temp_json("untied.json", &untied);
        let models = load_custom_models_from(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(models[0].model.tie_word_embeddings, Some(false));
    }

    #[test]
    fn test_load_custom_models_invalid_json_is_error_not_empty() {
        let path = write_temp_json("broken.json", "[{\"name\": ");
        let result = load_custom_models_from(&path);
        std::fs::remove_file(&path).ok();

        let err = result.unwrap_err();
        assert!(err.contains("invalid JSON"), "unexpected error: {err}");
    }

    #[test]
    fn test_custom_overlay_replaces_embedded_entry_by_slug() {
        // Exercise the overlay step in ModelDatabase::new() against the real
        // embedded catalog: a custom entry whose slug matches an embedded
        // model must replace it rather than duplicate it.
        let mut models = load_embedded();
        let original_len = models.len();
        let victim = "LiquidAI/LFM2-350M-ENJP-MT";

        let json = CUSTOM_ENTRY_JSON.replace("acme/CustomNet-7B", victim);
        let path = write_temp_json("override.json", &json);
        let custom = load_custom_models_from(&path).unwrap();
        std::fs::remove_file(&path).ok();

        overlay_custom_models(&mut models, custom);

        assert_eq!(models.len(), original_len, "override must not duplicate");
        let db = ModelDatabase::from_catalog(models);
        assert_eq!(db.pipeline_tag(victim), None);
        let replaced = db.models.iter().find(|m| m.name == victim).unwrap();
        assert_eq!(replaced.use_case, "Testing");
    }

    #[test]
    fn test_matches_license_filter_handles_comma_separated_model_licenses() {
        let license = Some("apache-2.0,mit".to_string());

        assert!(matches_license_filter(&license, "apache-2.0"));
        assert!(matches_license_filter(&license, "mit"));
        assert!(matches_license_filter(&license, "bsd-3-clause,mit"));
        assert!(!matches_license_filter(&license, "cc-by-nc-4.0"));
        assert!(!matches_license_filter(&None, "mit"));
    }

    // ────────────────────────────────────────────────────────────────────
    // Sanitization tests (issue #969, problem 3)
    // ────────────────────────────────────────────────────────────────────

    /// Minimal `LlmModel` builder for sanitization tests: only `name`,
    /// `parameter_count`/`parameters_raw`, and `min_ram_gb` vary per case.
    fn sanitization_test_model(
        name: &str,
        parameter_count: &str,
        parameters_raw: Option<u64>,
        min_ram_gb: f64,
    ) -> LlmModel {
        LlmModel {
            name: name.to_string(),
            provider: "test".to_string(),
            parameter_count: parameter_count.to_string(),
            parameters_raw,
            min_ram_gb,
            recommended_ram_gb: min_ram_gb * 1.5,
            min_vram_gb: Some(min_ram_gb),
            quantization: "Q4_K_M".to_string(),
            context_length: 8192,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        }
    }

    #[test]
    fn sanitization_flags_eagle_dflash_dspark_draft_tokens() {
        // Real catalog examples (issue #969): tiny draft heads named after
        // the much larger target model they speculate for.
        for name in [
            "yuhuili/EAGLE-LLaMA3-Instruct-70B",
            "RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3",
            "zenosai/MonkeyOCRv2-B-Parsing-DFlash",
            "LiquidAI/LFM2.5-1.2B-Instruct-DSpark",
            "z-lab/Qwen3.8-27B-DFlash2-MLXFast-Q4",
        ] {
            let model = sanitization_test_model(name, "3B", Some(3_000_000_000), 2.0);
            let issue = model.sanitization_issue();
            assert_eq!(
                issue.map(|(reason, _)| reason),
                Some(SanitizationReason::SpecDecodeDraft),
                "expected '{name}' to be flagged as a spec-decode draft"
            );
            assert!(model.is_sanitization_demoted());
        }
    }

    #[test]
    fn sanitization_never_flags_mtp_alone() {
        // MTP (multi-token-prediction head) is fused into the base
        // checkpoint, not a standalone draft — must never match. Declared
        // size matches the name-derived token so only the MTP token itself
        // is under test, isolated from the size-divergence check.
        for (name, parameter_count, parameters_raw, min_ram_gb) in [
            (
                "SC117/Ornith-1.0-35B-Heretic-MTP",
                "35B",
                35_000_000_000u64,
                20.0,
            ),
            (
                "crucible-labs/Ornith-1.0-35B-MTP",
                "35B",
                35_000_000_000,
                20.0,
            ),
            (
                "mlx-community/Qwen3.5-4B-MTP-4bit",
                "4B",
                4_000_000_000,
                2.5,
            ),
        ] {
            let model =
                sanitization_test_model(name, parameter_count, Some(parameters_raw), min_ram_gb);
            assert_eq!(
                model.sanitization_issue().map(|(reason, _)| reason),
                None,
                "'{name}' must not be flagged by the MTP token alone"
            );
        }
    }

    #[test]
    fn sanitization_flags_size_name_divergence_without_draft_tokens() {
        // No eagle/dflash/dspark token, but the name still claims a size
        // 4x+ off from the catalog's declared parameter count.
        let model = sanitization_test_model(
            "acme/Llama-Clone-70B-Instruct",
            "3.2B",
            Some(3_200_000_000),
            2.0,
        );
        assert_eq!(
            model.sanitization_issue().map(|(reason, _)| reason),
            Some(SanitizationReason::SizeNameDivergence)
        );
    }

    #[test]
    fn sanitization_ignores_moe_active_expert_marker() {
        // "A3B" means 3B active experts, not a competing total-size claim —
        // must not be compared against the declared 30.5B total.
        let mut model =
            sanitization_test_model("Qwen/Qwen3-30B-A3B", "30.5B", Some(30_500_000_000), 18.0);
        model.is_moe = true;
        model.num_experts = Some(128);
        model.active_experts = Some(8);
        assert_eq!(model.sanitization_issue(), None);
    }

    #[test]
    fn sanitization_allows_close_size_match() {
        // A name mentioning "8B" for an 8.2B model is normal rounding, not
        // divergence.
        let model = sanitization_test_model("Qwen/Qwen3-8B", "8.2B", Some(8_200_000_000), 5.0);
        assert_eq!(model.sanitization_issue(), None);
    }

    #[test]
    fn sanitization_flags_implausible_bits_per_param_footprint() {
        // issue #969 example: a 117B model claiming 1.2 GB on disk
        // (~0.08 bits/param) — physically impossible at any known quant.
        let model =
            sanitization_test_model("acme/impossible-117b", "117B", Some(117_000_000_000), 1.2);
        assert_eq!(
            model.sanitization_issue().map(|(reason, _)| reason),
            Some(SanitizationReason::ImplausibleFootprint)
        );
    }

    #[test]
    fn sanitization_allows_sub_260m_model_at_scraped_ram_floor() {
        // issue #1101: the scraper floors min_ram_gb at 1.0 GB, which reads
        // as ~64 bits/param for a 135M model. That says nothing about the
        // real footprint, so the model must stay rankable.
        let model = sanitization_test_model(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "134.5M",
            Some(134_515_008),
            1.0,
        );
        assert_eq!(model.sanitization_issue(), None);
    }

    #[test]
    fn sanitization_still_flags_too_small_footprint_at_scraped_ram_floor() {
        // The floor only excuses the upper bound: a 117B model at 1.0 GB is
        // still the #969 impossibility.
        let model =
            sanitization_test_model("acme/impossible-117b", "117B", Some(117_000_000_000), 1.0);
        assert_eq!(
            model.sanitization_issue().map(|(reason, _)| reason),
            Some(SanitizationReason::ImplausibleFootprint)
        );
    }

    #[test]
    fn sanitization_reads_decimal_sizes_in_names() {
        // issue #1101: splitting on '.' read `1.7B` as `7B` (a 4.09x
        // "divergence"). Decimal sizes must reach the size regex intact.
        let model = sanitization_test_model(
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "1.7B",
            Some(1_711_376_384),
            1.2,
        );
        assert_eq!(model.sanitization_issue(), None);
        assert_eq!(name_derived_params_b("SmolLM2-1.7B"), Some(1.7));
        assert_eq!(name_derived_params_b("Qwen3.5-0.8B"), Some(0.8));
        assert_eq!(name_derived_params_b("acme-7B.gguf"), Some(7.0));
        // A decimal size followed by a file extension must not split into
        // `1` and `7B` (Greptile on #1104).
        assert_eq!(name_derived_params_b("SmolLM2-1.7B.gguf"), Some(1.7));
        assert_eq!(name_derived_params_b("Qwen3.5-0.8B.Q4_K_M.gguf"), Some(0.8));
    }

    #[test]
    fn sanitization_allows_plausible_footprint_across_quant_range() {
        // 7B params at Q4_K_M (~0.58 bytes/param = ~4.6 bits/param) and at
        // F16 (~2 bytes/param = 16 bits/param) both land inside [1, 33].
        let q4 = sanitization_test_model("acme/plausible-7b-q4", "7B", Some(7_000_000_000), 4.5);
        let f16 = sanitization_test_model("acme/plausible-7b-f16", "7B", Some(7_000_000_000), 14.0);
        assert_eq!(q4.sanitization_issue(), None);
        assert_eq!(f16.sanitization_issue(), None);
    }

    #[test]
    fn sanitization_skips_divergence_and_footprint_checks_without_known_size() {
        // No parameters_raw and an unparseable parameter_count: nothing to
        // compare against, so neither check can fire.
        let model = sanitization_test_model("acme/mystery-model", "Unknown", None, 4.0);
        assert_eq!(model.known_params_b(), None);
        assert_eq!(model.sanitization_issue(), None);
    }

    #[test]
    fn sanitization_reason_codes_are_stable() {
        assert_eq!(
            SanitizationReason::SpecDecodeDraft.code(),
            "spec_decode_draft"
        );
        assert_eq!(
            SanitizationReason::SizeNameDivergence.code(),
            "size_name_divergence"
        );
        assert_eq!(
            SanitizationReason::ImplausibleFootprint.code(),
            "implausible_footprint"
        );
    }

    #[test]
    fn is_native_low_precision_named_matches_nvfp4_and_mxfp4() {
        let nvfp4 =
            sanitization_test_model("nvidia/Qwen3-8B-NVFP4", "8B", Some(8_000_000_000), 5.0);
        let mxfp4 =
            sanitization_test_model("amd/MiniMax-M2.1-MXFP4", "10B", Some(10_000_000_000), 6.0);
        let gguf = sanitization_test_model("acme/plain-7b", "7B", Some(7_000_000_000), 4.5);

        assert!(nvfp4.is_native_low_precision_named());
        assert!(mxfp4.is_native_low_precision_named());
        assert!(!gguf.is_native_low_precision_named());
    }

    #[test]
    fn is_gguf_quant_label_distinguishes_gguf_from_native_formats() {
        assert!(is_gguf_quant_label("Q8_0"));
        assert!(is_gguf_quant_label("Q4_K_M"));
        assert!(is_gguf_quant_label("IQ4_XS"));
        assert!(is_gguf_quant_label("IQ3_M"));
        assert!(is_gguf_quant_label("UD-Q4_K_M"));
        assert!(is_gguf_quant_label("UD-IQ4_XS"));
        assert!(is_gguf_quant_label("TQ1_0"));
        assert!(is_gguf_quant_label("TQ2_0"));
        assert!(!is_gguf_quant_label("mlx-4bit"));
        assert!(!is_gguf_quant_label("AWQ-4bit"));
        assert!(!is_gguf_quant_label("nvfp4"));
    }

    #[test]
    fn is_iquant_matches_only_importance_matrix_labels() {
        assert!(is_iquant("IQ4_XS"));
        assert!(is_iquant("IQ3_M"));
        assert!(is_iquant("iq4_xs"));
        assert!(is_iquant("UD-IQ3_M"));
        assert!(!is_iquant("Q4_K_M"));
        assert!(!is_iquant("I2_S"));
        assert!(!is_iquant("mlx-4bit"));
        assert!(!is_iquant("AWQ-4bit"));
    }

    // ────────────────────────────────────────────────────────────────────
    // Quantization function tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_mlx_quant_bpp_values() {
        assert_eq!(quant_bpp("mlx-4bit"), 0.55);
        assert_eq!(quant_bpp("mlx-8bit"), 1.0);
        assert_eq!(quant_speed_multiplier("mlx-4bit"), 1.15);
        assert_eq!(quant_speed_multiplier("mlx-8bit"), 0.85);
        assert_eq!(quant_quality_penalty("mlx-4bit"), -4.0);
        assert_eq!(quant_quality_penalty("mlx-8bit"), 0.0);
    }

    #[test]
    fn test_ud_quant_mappings() {
        // UD-Q2_K_XL should match Q2_K values (not hit the default fallback)
        assert_eq!(quant_bpp("UD-Q2_K_XL"), quant_bpp("Q2_K"));
        assert_eq!(
            quant_bytes_per_param("UD-Q2_K_XL"),
            quant_bytes_per_param("Q2_K")
        );
        assert_eq!(
            quant_speed_multiplier("UD-Q2_K_XL"),
            quant_speed_multiplier("Q2_K")
        );
        assert_eq!(
            quant_quality_penalty("UD-Q2_K_XL"),
            quant_quality_penalty("Q2_K")
        );

        // UD-Q4_K_M should match Q4_K_M values
        assert_eq!(quant_bpp("UD-Q4_K_M"), quant_bpp("Q4_K_M"));
        assert_eq!(
            quant_bytes_per_param("UD-Q4_K_M"),
            quant_bytes_per_param("Q4_K_M")
        );

        // UD-Q8_K_S should match Q8_0 values (bpp table)
        assert_eq!(quant_bpp("UD-Q8_K_S"), quant_bpp("Q8_0"));
        assert_eq!(
            quant_bytes_per_param("UD-Q8_K_S"),
            quant_bytes_per_param("Q8_0")
        );

        // Verify no longer hitting defaults
        assert!(
            quant_bpp("UD-Q2_K_XL") < 0.5,
            "UD-Q2_K_XL bpp should be 0.37, not default 0.58"
        );
        assert!(
            quant_bytes_per_param("UD-Q2_K_XL") < 0.4,
            "UD-Q2_K_XL bytes should be 0.25, not default 0.5"
        );
    }

    #[test]
    fn test_best_quant_with_mlx_hierarchy() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };

        // Large budget should return mlx-8bit (best in MLX hierarchy)
        let result = model.best_quant_for_budget_with(10.0, 4096, MLX_QUANT_HIERARCHY);
        assert!(result.is_some());
        let (quant, _) = result.unwrap();
        assert_eq!(quant, "mlx-8bit");

        // Tighter budget should fall to mlx-4bit
        let result = model.best_quant_for_budget_with(5.0, 4096, MLX_QUANT_HIERARCHY);
        assert!(result.is_some());
        let (quant, _) = result.unwrap();
        assert_eq!(quant, "mlx-4bit");
    }

    #[test]
    fn test_quant_bpp() {
        assert_eq!(quant_bpp("F32"), 4.0);
        assert_eq!(quant_bpp("F16"), 2.0);
        assert_eq!(quant_bpp("Q8_0"), 1.05);
        assert_eq!(quant_bpp("Q4_K_M"), 0.58);
        assert_eq!(quant_bpp("Q2_K"), 0.37);
        // Unknown quant defaults to Q4_K_M
        assert_eq!(quant_bpp("UNKNOWN"), 0.58);
    }

    #[test]
    fn test_quant_speed_multiplier() {
        assert_eq!(quant_speed_multiplier("F16"), 0.6);
        assert_eq!(quant_speed_multiplier("Q5_K_M"), 1.0);
        assert_eq!(quant_speed_multiplier("Q4_K_M"), 1.15);
        assert_eq!(quant_speed_multiplier("Q2_K"), 1.35);
        // Lower quant = faster inference
        assert!(quant_speed_multiplier("Q2_K") > quant_speed_multiplier("Q8_0"));
    }

    #[test]
    fn test_quant_quality_penalty() {
        assert_eq!(quant_quality_penalty("F32"), 0.0);
        assert_eq!(quant_quality_penalty("F16"), 0.0);
        assert_eq!(quant_quality_penalty("Q8_0"), 0.0);
        assert_eq!(quant_quality_penalty("Q4_K_M"), -5.0);
        assert_eq!(quant_quality_penalty("Q2_K"), -12.0);
        // Lower quant = higher quality penalty
        assert!(quant_quality_penalty("Q2_K") < quant_quality_penalty("Q8_0"));
    }

    #[test]
    fn test_iquant_rungs_and_cpu_speed() {
        let pos = |q: &str| QUANT_HIERARCHY.iter().position(|&item| item == q).unwrap();
        assert!(pos("Q4_K_M") < pos("IQ4_XS"));
        assert!(pos("IQ4_XS") < pos("Q3_K_M"));
        assert!(pos("Q3_K_M") < pos("IQ3_M"));
        assert!(pos("IQ3_M") < pos("Q2_K"));

        assert!(quant_bpp("Q4_K_M") > quant_bpp("IQ4_XS"));
        assert!(quant_bpp("IQ4_XS") > quant_bpp("Q3_K_M"));
        assert!(quant_bpp("Q3_K_M") > quant_bpp("IQ3_M"));
        assert!(quant_bpp("IQ3_M") > quant_bpp("Q2_K"));

        assert!(quant_bytes_per_param("Q4_K_M") > quant_bytes_per_param("IQ4_XS"));
        assert!(quant_bytes_per_param("IQ4_XS") > quant_bytes_per_param("Q3_K_M"));
        assert!(quant_bytes_per_param("Q3_K_M") > quant_bytes_per_param("IQ3_M"));
        assert!(quant_bytes_per_param("IQ3_M") > quant_bytes_per_param("Q2_K"));

        assert!(quant_quality_penalty("Q4_K_M") > quant_quality_penalty("IQ4_XS"));
        assert!(quant_quality_penalty("IQ4_XS") > quant_quality_penalty("Q3_K_M"));
        assert!(quant_quality_penalty("Q3_K_M") > quant_quality_penalty("IQ3_M"));
        assert!(quant_quality_penalty("IQ3_M") > quant_quality_penalty("Q2_K"));

        assert!(quant_speed_multiplier("IQ4_XS") > quant_speed_multiplier("Q4_K_M"));
        assert!(quant_speed_multiplier("IQ3_M") > quant_speed_multiplier("Q3_K_M"));

        assert!(quant_speed_multiplier_cpu("IQ4_XS") < quant_speed_multiplier_cpu("Q4_K_M"));
        assert!(quant_speed_multiplier_cpu("IQ3_M") < quant_speed_multiplier_cpu("Q3_K_M"));
        assert!(quant_speed_multiplier_cpu("IQ3_M") < quant_speed_multiplier_cpu("IQ4_XS"));
        assert!(quant_speed_multiplier_cpu("IQ3_M") < quant_speed_multiplier_cpu("Q2_K"));
        assert_eq!(quant_speed_multiplier_cpu("UD-IQ4_XS"), 0.95);
        assert_eq!(quant_speed_multiplier_cpu("UD-IQ3_M"), 0.85);
        assert_eq!(quant_speed_multiplier_cpu("iq4_xs"), 0.95);
        assert_eq!(quant_speed_multiplier_cpu("ud-iq3_m"), 0.85);
        assert_eq!(
            quant_speed_multiplier_cpu("IQ2_XXS"),
            quant_speed_multiplier("IQ2_XXS")
        );
        assert_eq!(
            quant_speed_multiplier_cpu("Q4_K_M"),
            quant_speed_multiplier("Q4_K_M")
        );
        assert_eq!(
            quant_speed_multiplier_cpu("Q3_K_M"),
            quant_speed_multiplier("Q3_K_M")
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // LlmModel tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_params_b_from_raw() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(model.params_b(), 7.0);
    }

    #[test]
    fn test_params_b_from_string() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "13B".to_string(),
            parameters_raw: None,
            min_ram_gb: 8.0,
            recommended_ram_gb: 16.0,
            min_vram_gb: Some(8.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(model.params_b(), 13.0);
    }

    #[test]
    fn test_params_b_from_millions() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "500M".to_string(),
            parameters_raw: None,
            min_ram_gb: 1.0,
            recommended_ram_gb: 2.0,
            min_vram_gb: Some(1.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 2048,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(model.params_b(), 0.5);
    }

    #[test]
    fn test_estimate_memory_gb() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };

        let mem = model.estimate_memory_gb("Q4_K_M", 4096);
        // 7B params * 0.58 bytes = 4.06 GB + KV cache + overhead
        assert!(mem > 4.0);
        assert!(mem < 6.0);

        // Q8_0 should require more memory
        let mem_q8 = model.estimate_memory_gb("Q8_0", 4096);
        assert!(mem_q8 > mem);
    }

    #[test]
    fn test_best_quant_for_budget() {
        let model = LlmModel {
            name: "Test Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };

        // Large budget should return best quant
        let result = model.best_quant_for_budget(10.0, 4096);
        assert!(result.is_some());
        let (quant, _) = result.unwrap();
        assert_eq!(quant, "Q8_0");

        // Medium budget should find acceptable quant
        let result = model.best_quant_for_budget(5.0, 4096);
        assert!(result.is_some());

        // Tiny budget should return None
        let result = model.best_quant_for_budget(1.0, 4096);
        assert!(result.is_none());
    }

    #[test]
    fn test_moe_active_vram_gb() {
        // Dense model should return None
        let dense_model = LlmModel {
            name: "Dense Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert!(dense_model.moe_active_vram_gb().is_none());

        // MoE model should calculate active VRAM
        let moe_model = LlmModel {
            name: "MoE Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "8x7B".to_string(),
            parameters_raw: Some(46_700_000_000),
            min_ram_gb: 25.0,
            recommended_ram_gb: 50.0,
            min_vram_gb: Some(25.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 32768,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(8),
            active_experts: Some(2),
            active_parameters: Some(12_900_000_000),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let vram = moe_model.moe_active_vram_gb();
        assert!(vram.is_some());
        let vram_val = vram.unwrap();
        // Should be significantly less than full model
        assert!(vram_val > 0.0);
        assert!(vram_val < 15.0);
    }

    #[test]
    fn test_moe_offloaded_ram_gb() {
        // Dense model should return None
        let dense_model = LlmModel {
            name: "Dense Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert!(dense_model.moe_offloaded_ram_gb().is_none());

        // MoE model should calculate offloaded RAM
        let moe_model = LlmModel {
            name: "MoE Model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "8x7B".to_string(),
            parameters_raw: Some(46_700_000_000),
            min_ram_gb: 25.0,
            recommended_ram_gb: 50.0,
            min_vram_gb: Some(25.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 32768,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(8),
            active_experts: Some(2),
            active_parameters: Some(12_900_000_000),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let offloaded = moe_model.moe_offloaded_ram_gb();
        assert!(offloaded.is_some());
        let offloaded_val = offloaded.unwrap();
        // Should be substantial
        assert!(offloaded_val > 10.0);
    }

    // ────────────────────────────────────────────────────────────────────
    // UseCase tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_use_case_from_model_coding() {
        let model = LlmModel {
            name: "codellama-7b".to_string(),
            provider: "Meta".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 4096,
            use_case: "Coding".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(UseCase::from_model(&model), UseCase::Coding);
    }

    #[test]
    fn test_use_case_from_model_embedding() {
        let model = LlmModel {
            name: "bge-large".to_string(),
            provider: "BAAI".to_string(),
            parameter_count: "335M".to_string(),
            parameters_raw: Some(335_000_000),
            min_ram_gb: 1.0,
            recommended_ram_gb: 2.0,
            min_vram_gb: Some(1.0),
            quantization: "F16".to_string(),
            context_length: 512,
            use_case: "Embedding".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(UseCase::from_model(&model), UseCase::Embedding);
    }

    #[test]
    fn test_use_case_from_model_reasoning() {
        let model = LlmModel {
            name: "deepseek-r1-7b".to_string(),
            provider: "DeepSeek".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 8192,
            use_case: "Reasoning".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        assert_eq!(UseCase::from_model(&model), UseCase::Reasoning);
    }

    // ────────────────────────────────────────────────────────────────────
    // ModelDatabase tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_model_database_new() {
        let db = ModelDatabase::new();
        let models = db.get_all_models();
        // Should have loaded models from embedded JSON
        assert!(!models.is_empty());
    }

    // HashMap iteration is randomly seeded per process; returning its values
    // shuffled the database on every run.
    #[test]
    fn test_dedupe_hf_entries_keeps_first_seen_catalog_order() {
        let parse = || -> Vec<HfModelEntry> {
            serde_json::from_str(HF_MODELS_JSON).expect("embedded catalog parses")
        };
        let mut seen = std::collections::HashSet::new();
        let expected: Vec<String> = parse()
            .iter()
            .map(|e| canonical_slug(&e.name))
            .filter(|key| seen.insert(key.clone()))
            .collect();
        let got: Vec<String> = dedupe_hf_entries(parse())
            .iter()
            .map(|e| canonical_slug(&e.name))
            .collect();
        assert_eq!(got.len(), expected.len());
        assert!(got == expected, "dedupe must preserve first-seen order");
    }

    // Regression for the 2026-10-19 weekly refresh (#1159): the scraper emitted
    // `mobilint/Qwen2.5-7B-Instruct` before `Qwen/Qwen2.5-7B-Instruct`, so the
    // first-seen re-upload took over the official model's name.
    #[test]
    fn test_dedupe_hf_entries_keeps_most_downloaded_identity() {
        let entry = |name: &str, provider: &str, downloads: u64, arch: &str| -> HfModelEntry {
            serde_json::from_value(serde_json::json!({
                "name": name,
                "provider": provider,
                "parameter_count": "7.6B",
                "parameters_raw": 7_615_616_512_u64,
                "min_ram_gb": 4.3,
                "recommended_ram_gb": 7.1,
                "min_vram_gb": 3.9,
                "quantization": "Q4_K_M",
                "context_length": 16384,
                "use_case": "Instruction following, chat",
                "hf_downloads": downloads,
                "architecture": arch,
            }))
            .expect("fixture entry")
        };
        for reversed in [false, true] {
            let mut entries = vec![
                entry(
                    "mobilint/Qwen2.5-7B-Instruct",
                    "mobilint",
                    11_993,
                    "mobilint-qwen2",
                ),
                entry("Qwen/Qwen2.5-7B-Instruct", "Alibaba", 5_732_337, "qwen2"),
                entry("unsloth/Qwen2.5-7B-Instruct", "unsloth", 151_643, "qwen2"),
            ];
            entries[0].pipeline_tag = Some("feature-extraction".into());
            entries[1].pipeline_tag = Some("text-generation".into());
            if reversed {
                entries.reverse();
            }
            let deduped = dedupe_hf_entries(entries);
            assert_eq!(deduped.len(), 1);
            let m = &deduped[0];
            assert_eq!(m.name, "Qwen/Qwen2.5-7B-Instruct", "reversed={reversed}");
            assert_eq!(m.provider, "Alibaba");
            assert_eq!(m.pipeline_tag.as_deref(), Some("text-generation"));
            assert_eq!(m.architecture.as_deref(), Some("qwen2"));
            assert_eq!(m.hf_downloads, 5_732_337);
        }

        // Architecture fields only the less-downloaded duplicate has must
        // survive the identity swap.
        let mut sparse = entry("Qwen/Qwen2.5-7B-Instruct", "Alibaba", 5_732_337, "qwen2");
        sparse.architecture = None;
        let mut detailed = entry("mobilint/Qwen2.5-7B-Instruct", "mobilint", 11_993, "qwen2");
        detailed.hidden_size = Some(3584);
        detailed.vocab_size = Some(152_064);
        detailed.moe_intermediate_size = Some(18_944);
        detailed.shared_expert_intermediate_size = Some(2048);
        detailed.tie_word_embeddings = Some(false);
        let m = &dedupe_hf_entries(vec![detailed, sparse])[0];
        assert_eq!(m.name, "Qwen/Qwen2.5-7B-Instruct");
        assert_eq!(m.hidden_size, Some(3584));
        assert_eq!(m.vocab_size, Some(152_064));
        assert_eq!(m.moe_intermediate_size, Some(18_944));
        assert_eq!(m.shared_expert_intermediate_size, Some(2048));
        assert_eq!(m.tie_word_embeddings, Some(false));
        assert_eq!(m.architecture.as_deref(), Some("qwen2"));

        // A value the kept record already has is not overwritten.
        let mut tied = entry("Qwen/Qwen2.5-7B-Instruct", "Alibaba", 5_732_337, "qwen2");
        tied.tie_word_embeddings = Some(true);
        let mut untied = entry("mobilint/Qwen2.5-7B-Instruct", "mobilint", 11_993, "qwen2");
        untied.tie_word_embeddings = Some(false);
        let m = &dedupe_hf_entries(vec![untied, tied])[0];
        assert_eq!(m.tie_word_embeddings, Some(true));

        // Stored precision belongs to one repo: an FP8 original that has not
        // been re-scraped yet must not take a BF16 mirror's counts.
        let original = entry("zai-org/GLM-5.3", "Zhipu AI", 500_000, "glm_moe_dsa");
        let mut mirror = entry("someone/GLM-5.3", "someone", 1_000, "glm_moe_dsa");
        mirror.weight_dtypes = Some(std::collections::BTreeMap::from([(
            "BF16".to_string(),
            1_000,
        )]));
        let m = &dedupe_hf_entries(vec![mirror, original])[0];
        assert_eq!(m.name, "zai-org/GLM-5.3");
        assert_eq!(m.weight_dtypes, None);
    }

    #[test]
    fn catalog_downloads_reach_the_model_and_zero_is_unknown() {
        for (field, expected) in [
            (r#","hf_downloads":1234567"#, Some(1_234_567)),
            (r#","hf_downloads":0"#, None),
            ("", None),
        ] {
            let entry: HfModelEntry = serde_json::from_str(&format!(
                r#"{{"name":"acme/Net-7B","provider":"acme","parameter_count":"7B",
                "min_ram_gb":4.0,"recommended_ram_gb":8.0,"min_vram_gb":4.0,
                "quantization":"Q4_K_M","context_length":4096,"use_case":"chat"{field}}}"#
            ))
            .expect("fixture entry");
            let model = catalog_model_from_entry(entry).model;
            assert_eq!(model.hf_downloads, expected, "{field:?}");
        }
    }

    #[test]
    fn test_dedupe_hf_entries_keeps_the_ngram_table_with_its_count() {
        let entry = |name: &str, downloads: u64, count: Option<u64>, table: Option<u64>| {
            serde_json::from_value::<HfModelEntry>(serde_json::json!({
                "name": name, "provider": "Test",
                "parameter_count": if count.is_some() { "1B" } else { "" },
                "parameters_raw": count, "ngram_table_params": table,
                "min_ram_gb": 1.0, "recommended_ram_gb": 2.0, "min_vram_gb": 1.0,
                "quantization": "Q4_K_M", "context_length": 4096, "use_case": "General",
                "hf_downloads": downloads,
            }))
            .expect("entry")
        };
        let (full, network, table) = (56_823_261_843, 36_343_261_843, 20_480_000_000);
        for (top, mirror, expected) in [
            // The mirror's higher count still includes the table.
            (
                (Some(network), Some(table)),
                (Some(full), None),
                (Some(network), Some(table)),
            ),
            (
                (Some(full), None),
                (Some(network), Some(table)),
                (Some(full), None),
            ),
            // Without a count of its own, the top repo takes both.
            (
                (None, None),
                (Some(network), Some(table)),
                (Some(network), Some(table)),
            ),
        ] {
            let top = entry("Org/Table-1B", 9, top.0, top.1);
            let mirror = entry("org/table-1b", 1, mirror.0, mirror.1);
            for order in [[top.clone(), mirror.clone()], [mirror, top]] {
                let merged = dedupe_hf_entries(order.to_vec());
                assert_eq!(merged.len(), 1);
                assert_eq!(
                    (merged[0].parameters_raw, merged[0].ngram_table_params),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_dedupe_hf_entries_merges_duplicate_metadata() {
        let deduped = dedupe_hf_entries(vec![
            // Entry 1: lower params, lower context, Vision capability, no MoE
            HfModelEntry {
                name: "Test/ModelA".to_string(),
                provider: "Test".to_string(),
                parameter_count: "18B".to_string(),
                parameters_raw: Some(18_000_000_000),
                min_ram_gb: 10.0,
                recommended_ram_gb: 18.0,
                min_vram_gb: Some(8.0),
                quantization: "Q4_K_M".to_string(),
                context_length: 32_768,
                use_case: "General".to_string(),
                is_moe: false,
                num_experts: None,
                active_experts: None,
                active_parameters: None,
                release_date: Some("2026-01-01".to_string()),
                gguf_sources: vec![GgufSource {
                    repo: "test/model-a-gguf".to_string(),
                    provider: "test".to_string(),
                    has_mmproj: None,
                }],
                capabilities: vec![Capability::Vision],
                languages: vec!["en".to_string()],
                format: ModelFormat::Safetensors,
                hf_downloads: 10_000,
                hf_likes: 500,
                num_attention_heads: Some(32),
                num_key_value_heads: None,
                num_hidden_layers: Some(48),
                head_dim: None,
                hidden_size: None,
                vocab_size: None,
                moe_intermediate_size: None,
                tie_word_embeddings: None,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                ngram_table_params: None,
                shared_expert_intermediate_size: None,
                architecture: None,
                license: Some("apache-2.0".to_string()),
                pipeline_tag: None,
            },
            // Entry 2: higher params, higher context, ToolUse capability, MoE
            HfModelEntry {
                name: "Test/ModelA".to_string(),
                provider: "Test".to_string(),
                parameter_count: "20B".to_string(),
                parameters_raw: Some(20_000_000_000),
                min_ram_gb: 12.0,
                recommended_ram_gb: 24.0,
                min_vram_gb: Some(10.0),
                quantization: "Q4_K_M".to_string(),
                context_length: 65_536,
                use_case: "General".to_string(),
                is_moe: true,
                num_experts: Some(64),
                active_experts: Some(8),
                active_parameters: Some(3_000_000_000),
                release_date: Some("2026-02-01".to_string()),
                gguf_sources: vec![
                    GgufSource {
                        repo: "unsloth/model-a-gguf".to_string(),
                        provider: "unsloth".to_string(),
                        has_mmproj: Some(false),
                    },
                    GgufSource {
                        repo: "test/model-a-gguf".to_string(),
                        provider: "test".to_string(),
                        has_mmproj: Some(true),
                    },
                ],
                capabilities: vec![Capability::ToolUse],
                languages: vec!["de".to_string()],
                format: ModelFormat::Gguf,
                hf_downloads: 100,
                hf_likes: 10,
                num_attention_heads: None,
                num_key_value_heads: Some(8),
                num_hidden_layers: None,
                head_dim: Some(128),
                hidden_size: None,
                vocab_size: None,
                moe_intermediate_size: None,
                tie_word_embeddings: None,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                ngram_table_params: None,
                shared_expert_intermediate_size: None,
                architecture: None,
                license: None,
                pipeline_tag: None,
            },
        ]);

        assert_eq!(
            deduped.len(),
            1,
            "two entries with the same name should be collapsed to one"
        );
        let m = &deduped[0];

        // Parameter count: use the most-downloaded record's pair.
        assert_eq!(m.parameter_count, "18B");
        assert_eq!(m.parameters_raw, Some(18_000_000_000));

        // Memory: higher wins
        assert_eq!(m.min_ram_gb, 12.0);
        assert_eq!(m.recommended_ram_gb, 24.0);
        assert_eq!(m.min_vram_gb, Some(10.0));

        // Context: larger wins
        assert_eq!(m.context_length, 65_536);

        // MoE: second entry is MoE, first isn't → result is MoE
        assert!(m.is_moe);
        assert_eq!(m.num_experts, Some(64));
        assert_eq!(m.active_experts, Some(8));
        assert_eq!(m.active_parameters, Some(3_000_000_000));

        // Release date: use the most-downloaded record's date.
        assert_eq!(m.release_date.as_deref(), Some("2026-01-01"));

        // Capabilities: union of both entries
        assert!(m.capabilities.contains(&Capability::Vision));
        assert!(m.capabilities.contains(&Capability::ToolUse));

        // Languages: union of explicit metadata
        assert_eq!(m.languages, vec!["en", "de"]);

        // GGUF sources: both repos present
        assert_eq!(m.gguf_sources.len(), 2);
        for source in &m.gguf_sources {
            assert_eq!(source.has_mmproj, Some(source.provider == "test"));
        }
        assert!(m.gguf_sources.iter().any(|s| s.repo == "test/model-a-gguf"));
        assert!(
            m.gguf_sources
                .iter()
                .any(|s| s.repo == "unsloth/model-a-gguf")
        );

        // Popularity: max from either entry
        assert_eq!(m.hf_downloads, 10_000);
        assert_eq!(m.hf_likes, 500);

        // Architecture: first non-None wins per field
        assert_eq!(m.num_attention_heads, Some(32)); // from entry 1
        assert_eq!(m.num_key_value_heads, Some(8)); // from entry 2 (entry 1 was None)
        assert_eq!(m.num_hidden_layers, Some(48)); // from entry 1
        assert_eq!(m.head_dim, Some(128)); // from entry 2 (entry 1 was None)

        // License: first non-None wins
        assert_eq!(m.license.as_deref(), Some("apache-2.0"));
    }

    #[test]
    fn test_find_model() {
        let db = ModelDatabase::new();

        // Search by name substring (case insensitive)
        let results = db.find_model("llama");
        assert!(!results.is_empty());
        assert!(
            results
                .iter()
                .any(|m| m.name.to_lowercase().contains("llama"))
        );

        // Search should be case insensitive
        let results_upper = db.find_model("LLAMA");
        assert_eq!(results.len(), results_upper.len());

        // Every space-separated term must match one of name, provider or size
        let small = ModelDatabase {
            pipeline_tags: Default::default(),
            models: vec![
                sanitization_test_model("acme/Zork-Llama", "8B", Some(8_000_000_000), 6.0),
                sanitization_test_model("acme/Zork-Llama", "1B", Some(1_000_000_000), 1.0),
            ],
        };
        for query in ["llama 8b", "8B LLAMA"] {
            let results = small.find_model(query);
            assert_eq!(results.len(), 1, "{query:?}");
            assert_eq!(results[0].parameter_count, "8B");
        }
    }

    #[test]
    fn test_models_fitting_system() {
        let db = ModelDatabase::new();

        // Large system should fit many models
        let fitting = db.models_fitting_system(32.0, true, Some(24.0));
        assert!(!fitting.is_empty());

        // Very small system should fit fewer or no models
        let fitting_small = db.models_fitting_system(2.0, false, None);
        assert!(fitting_small.len() < fitting.len());

        // All fitting models should meet RAM requirements
        for model in fitting_small {
            assert!(model.min_ram_gb <= 2.0);
        }
    }

    // ────────────────────────────────────────────────────────────────────
    // Capability tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_minimax_m3_infers_vision_capability() {
        let database = ModelDatabase::embedded();
        let model = database
            .get_all_models()
            .iter()
            .find(|model| model.name == "MiniMaxAI/MiniMax-M3")
            .expect("MiniMax-M3 model");

        assert!(model.capabilities.contains(&Capability::Vision));
    }

    #[test]
    fn test_capability_infer_vision() {
        let model = LlmModel {
            name: "meta-llama/Llama-3.2-11B-Vision-Instruct".to_string(),
            provider: "Meta".to_string(),
            parameter_count: "11B".to_string(),
            parameters_raw: Some(11_000_000_000),
            min_ram_gb: 6.0,
            recommended_ram_gb: 10.0,
            min_vram_gb: Some(6.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 131072,
            use_case: "Multimodal, vision and text".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let caps = Capability::infer(&model);
        assert!(caps.contains(&Capability::Vision));
        // Also gets ToolUse because "llama-3" + "instruct"
        assert!(caps.contains(&Capability::ToolUse));
    }

    #[test]
    fn test_capability_infer_tool_use() {
        let model = LlmModel {
            name: "Qwen/Qwen3-8B".to_string(),
            provider: "Qwen".to_string(),
            parameter_count: "8B".to_string(),
            parameters_raw: Some(8_000_000_000),
            min_ram_gb: 4.5,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 32768,
            use_case: "General purpose text generation".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let caps = Capability::infer(&model);
        assert!(caps.contains(&Capability::ToolUse));
        assert!(!caps.contains(&Capability::Vision));
    }

    #[test]
    fn test_capability_infer_none() {
        let model = LlmModel {
            name: "BAAI/bge-large-en-v1.5".to_string(),
            provider: "BAAI".to_string(),
            parameter_count: "335M".to_string(),
            parameters_raw: Some(335_000_000),
            min_ram_gb: 1.0,
            recommended_ram_gb: 2.0,
            min_vram_gb: Some(1.0),
            quantization: "F16".to_string(),
            context_length: 512,
            use_case: "Text embeddings for RAG".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let caps = Capability::infer(&model);
        assert!(caps.is_empty());
    }

    // #1165: the family-name heuristic flagged embeddings, rerankers, guards,
    // TTS and base checkpoints as tool-capable, and the scraper baked the same
    // flags into the catalog.
    #[test]
    fn test_capability_tool_use_skips_non_chat_models() {
        let model = |name: &str, use_case: &str, capabilities: Vec<Capability>| {
            let mut m: LlmModel = serde_json::from_value(serde_json::json!({
                "name": name,
                "provider": "Test",
                "parameter_count": "1B",
                "min_ram_gb": 1.0,
                "recommended_ram_gb": 2.0,
                "quantization": "Q4_K_M",
                "context_length": 32768,
                "use_case": use_case,
            }))
            .expect("fixture model");
            m.capabilities = capabilities;
            m
        };
        for (name, use_case) in [
            ("Qwen/Qwen3-Embedding-0.6B", "Text embeddings for RAG"),
            (
                "drawais/Qwen3-Reranker-4B-AWQ-INT4",
                "General purpose text generation",
            ),
            ("Qwen/Qwen3Guard-Gen-8B", "General purpose text generation"),
            ("Qwen/Qwen3-0.6B-Base", "General purpose text generation"),
            ("erkamk/qwen3-tts-tiny-tr", "Text-to-speech"),
            ("bezzam/Qwen3-ASR-0.6B", "General purpose"),
        ] {
            for baked in [vec![], vec![Capability::ToolUse]] {
                let caps = Capability::infer(&model(name, use_case, baked));
                assert!(!caps.contains(&Capability::ToolUse), "{name}");
            }
        }
        // Qwen2.5 base checkpoints carry no marker; the heuristic now needs
        // "instruct" for the Qwen2.5 family.
        for name in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-Coder-0.5B"] {
            let caps = Capability::infer(&model(name, "General purpose text generation", vec![]));
            assert!(!caps.contains(&Capability::ToolUse), "{name}");
        }
        for name in [
            "Qwen/Qwen3-8B",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "mlx-community/Qwen3-8B-4bit",
        ] {
            let caps = Capability::infer(&model(name, "General purpose text generation", vec![]));
            assert!(caps.contains(&Capability::ToolUse), "{name}");
        }
    }

    // #1165: embedded-catalog entries from non-generative pipelines lose the
    // baked `tool_use` flag at load, as do name-matched non-chat models.
    #[test]
    fn test_catalog_non_chat_models_are_not_tool_capable() {
        let db = ModelDatabase::new();
        // Lookups are optional so a weekly catalog refresh that drops one of
        // these repos doesn't fail CI; at least one must still be checked.
        let mut checked = 0;
        for name in [
            "intfloat/e5-mistral-7b-instruct",
            "Qwen/Qwen3-Embedding-0.6B",
            "bezzam/Qwen3-ASR-0.6B",
        ] {
            if let Some(m) = db.get_all_models().iter().find(|m| m.name == name) {
                assert!(!m.capabilities.contains(&Capability::ToolUse), "{name}");
                checked += 1;
            }
        }
        assert!(checked > 0, "no non-chat fixture left in the catalog");
        let qwen3 = db
            .get_all_models()
            .iter()
            .find(|m| m.name == "Qwen/Qwen3-8B")
            .expect("Qwen/Qwen3-8B in catalog");
        assert!(qwen3.capabilities.contains(&Capability::ToolUse));
    }

    #[test]
    fn test_capability_preserves_explicit() {
        let model = LlmModel {
            name: "some-model".to_string(),
            provider: "Test".to_string(),
            parameter_count: "7B".to_string(),
            parameters_raw: Some(7_000_000_000),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
            quantization: "Q4_K_M".to_string(),
            context_length: 4096,
            use_case: "General".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![Capability::Vision],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };
        let caps = Capability::infer(&model);
        // Should keep the explicit Vision and not duplicate it
        assert_eq!(caps.iter().filter(|c| **c == Capability::Vision).count(), 1);
    }

    #[test]
    fn test_awq_gptq_quant_values() {
        // AWQ
        assert_eq!(quant_bpp("AWQ-4bit"), 0.5);
        assert_eq!(quant_bpp("AWQ-8bit"), 1.0);
        assert_eq!(quant_speed_multiplier("AWQ-4bit"), 1.2);
        assert_eq!(quant_speed_multiplier("AWQ-8bit"), 0.85);
        assert_eq!(quant_quality_penalty("AWQ-4bit"), -3.0);
        assert_eq!(quant_quality_penalty("AWQ-8bit"), 0.0);
        // GPTQ
        assert_eq!(quant_bpp("GPTQ-Int4"), 0.5);
        assert_eq!(quant_bpp("GPTQ-Int8"), 1.0);
        assert_eq!(quant_speed_multiplier("GPTQ-Int4"), 1.2);
        assert_eq!(quant_speed_multiplier("GPTQ-Int8"), 0.85);
        assert_eq!(quant_quality_penalty("GPTQ-Int4"), -3.0);
        assert_eq!(quant_quality_penalty("GPTQ-Int8"), 0.0);
        assert_eq!(quant_bpp("AutoRound-4bit"), 0.5);
        assert_eq!(quant_bpp("AutoRound-8bit"), 1.0);
        assert_eq!(quant_quality_penalty("AutoRound-4bit"), -3.0);
        assert_eq!(quant_quality_penalty("AutoRound-8bit"), 0.0);
    }

    #[test]
    fn test_autoround_weight_and_memory_estimates() {
        let mut model =
            sanitization_test_model("test/AutoRound-8B", "8B", Some(8_000_000_000), 4.5);
        model.format = ModelFormat::Autoround;
        model.is_moe = true;
        model.active_parameters = Some(2_000_000_000);

        // Eight billion stored parameters occupy 4 GB at four bits and 8 GB
        // at eight bits on disk, regardless of how many experts are active.
        for (quant, weights_gb, active_bytes, inactive_bytes) in [
            ("AutoRound-4bit", 4.0, 1_000_000_000.0, 3_000_000_000.0),
            ("AutoRound-8bit", 8.0, 2_000_000_000.0, 6_000_000_000.0),
        ] {
            model.quantization = quant.to_string();
            assert_eq!(model.estimate_disk_gb(quant), weights_gb);
            // Context zero removes KV cache; the fixed runtime overhead is 0.5 GB.
            // In memory the weights are GiB, like the pools they are graded against.
            assert_eq!(
                model.estimate_memory_gb(quant, 0),
                weights_gb * 1e9 / 1_073_741_824.0 + 0.5
            );
            let active_vram = model.moe_active_vram_gb().expect("active MoE weights");
            let offloaded_ram = model.moe_offloaded_ram_gb().expect("inactive MoE weights");
            assert!((active_vram - active_bytes / 1_073_741_824.0 * 1.1).abs() < 1e-9);
            assert!((offloaded_ram - inactive_bytes / 1_073_741_824.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_model_format_prequantized() {
        assert!(ModelFormat::Awq.is_prequantized());
        assert!(ModelFormat::Gptq.is_prequantized());
        assert!(ModelFormat::Autoround.is_prequantized());
        assert!(!ModelFormat::Gguf.is_prequantized());
        assert!(!ModelFormat::Mlx.is_prequantized());
        assert!(!ModelFormat::Safetensors.is_prequantized());
        assert!(!ModelFormat::Onnx.is_prequantized());
    }

    // ────────────────────────────────────────────────────────────────────
    // GGUF source catalog tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_gguf_source_deserialization() {
        let json = r#"{"repo": "unsloth/Llama-3.1-8B-Instruct-GGUF", "provider": "unsloth"}"#;
        let source: GgufSource = serde_json::from_str(json).unwrap();
        assert_eq!(source.repo, "unsloth/Llama-3.1-8B-Instruct-GGUF");
        assert_eq!(source.provider, "unsloth");
    }

    #[test]
    fn test_gguf_source_projector_round_trip() {
        for value in [
            serde_json::json!({"repo":"org/a", "provider":"org"}),
            serde_json::json!({"repo":"org/b", "provider":"org", "has_mmproj":false}),
            serde_json::json!({"repo":"org/c", "provider":"org", "has_mmproj":true}),
        ] {
            let source: GgufSource = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(source.has_mmproj, value["has_mmproj"].as_bool());
            assert_eq!(serde_json::to_value(source).unwrap(), value);
        }
    }

    #[test]
    fn test_gguf_sources_default_to_empty() {
        let json = r#"{
            "name": "test/model",
            "provider": "Test",
            "parameter_count": "7B",
            "parameters_raw": 7000000000,
            "min_ram_gb": 4.0,
            "recommended_ram_gb": 8.0,
            "quantization": "Q4_K_M",
            "context_length": 4096,
            "use_case": "General"
        }"#;
        let entry: HfModelEntry = serde_json::from_str(json).unwrap();
        assert!(entry.gguf_sources.is_empty());
        assert!(entry.languages.is_empty());
    }

    #[test]
    fn test_capability_infer_tts_adds_audio_and_tts() {
        let model = LlmModel {
            name: "hexgrad/Kokoro-82M".to_string(),
            provider: "hexgrad".to_string(),
            parameter_count: "82M".to_string(),
            parameters_raw: Some(82_000_000),
            min_ram_gb: 1.0,
            recommended_ram_gb: 2.0,
            min_vram_gb: Some(0.5),
            quantization: "Q4_K_M".to_string(),
            context_length: 4096,
            use_case: "Text-to-speech".to_string(),
            is_moe: false,
            num_experts: None,
            active_experts: None,
            active_parameters: None,
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: None,
            num_key_value_heads: None,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        };

        let caps = Capability::infer(&model);
        assert!(caps.contains(&Capability::Audio));
        assert!(caps.contains(&Capability::Tts));
    }

    #[test]
    fn test_catalog_popular_models_have_gguf_sources() {
        let db = ModelDatabase::new();
        // These popular models should have gguf_sources populated in the catalog
        let expected_with_gguf = [
            "meta-llama/Llama-3.3-70B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
        ];
        for name in &expected_with_gguf {
            let model = db.get_all_models().iter().find(|m| m.name == *name);
            assert!(model.is_some(), "Model {} should exist in catalog", name);
            let model = model.unwrap();
            assert!(
                !model.gguf_sources.is_empty(),
                "Model {} should have gguf_sources but has none",
                name
            );
        }
    }

    #[test]
    fn test_catalog_gguf_sources_have_valid_repos() {
        let db = ModelDatabase::new();
        for model in db.get_all_models() {
            for source in &model.gguf_sources {
                assert!(
                    source.repo.contains('/'),
                    "GGUF source repo '{}' for model '{}' should be owner/repo format",
                    source.repo,
                    model.name
                );
                assert!(
                    !source.provider.is_empty(),
                    "GGUF source provider for model '{}' should not be empty",
                    model.name
                );
                assert!(
                    source.repo.to_uppercase().contains("GGUF"),
                    "GGUF source repo '{}' for model '{}' should contain 'GGUF'",
                    source.repo,
                    model.name
                );
            }
        }
    }

    #[test]
    #[ignore] // Requires network access to populate GGUF sources at build time
    fn test_catalog_has_significant_gguf_coverage() {
        let db = ModelDatabase::new();
        let total = db.get_all_models().len();
        let with_gguf = db
            .get_all_models()
            .iter()
            .filter(|m| !m.gguf_sources.is_empty())
            .count();
        // We should have at least 25% coverage after enrichment
        let coverage_pct = (with_gguf as f64 / total as f64) * 100.0;
        assert!(
            coverage_pct >= 25.0,
            "GGUF source coverage is only {:.1}% ({}/{}), expected at least 25%",
            coverage_pct,
            with_gguf,
            total
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // Tensor parallelism tests
    // ────────────────────────────────────────────────────────────────────

    fn tp_test_model(
        name: &str,
        params_b: f64,
        attn_heads: Option<u32>,
        kv_heads: Option<u32>,
    ) -> LlmModel {
        LlmModel {
            name: name.to_string(),
            provider: "Test".to_string(),
            parameter_count: format!("{:.0}B", params_b),
            parameters_raw: Some((params_b * 1_000_000_000.0) as u64),
            min_ram_gb: 4.0,
            recommended_ram_gb: 8.0,
            min_vram_gb: Some(4.0),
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
            format: ModelFormat::default(),
            num_attention_heads: attn_heads,
            num_key_value_heads: kv_heads,
            num_hidden_layers: None,
            head_dim: None,
            attention_layout: None,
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
            license: None,
        }
    }

    #[test]
    fn provider_filter_matches_canonical_and_gguf_providers() {
        let mut model = tp_test_model("Test-8B", 8.0, Some(32), Some(8));
        model.provider = "Alibaba".to_string();
        model.gguf_sources = vec![GgufSource {
            repo: "bartowski/Test-8B-GGUF".to_string(),
            provider: "bartowski".to_string(),
            has_mmproj: None,
        }];

        assert!(matches_provider_filter(&model, |name| name.eq_ignore_ascii_case("ALIBABA")));
        assert!(matches_provider_filter(&model, |name| name.eq_ignore_ascii_case("BARTOWSKI")));
        assert!(!matches_provider_filter(&model, |name| name.eq_ignore_ascii_case("unsloth")));
    }

    #[test]
    fn test_supports_tp_with_explicit_heads() {
        let model = tp_test_model("Test-8B", 8.0, Some(32), Some(8));
        assert!(model.supports_tp(1));
        assert!(model.supports_tp(2));
        assert!(model.supports_tp(4));
        assert!(model.supports_tp(8));
        assert!(!model.supports_tp(3)); // 32 % 3 != 0
        assert!(!model.supports_tp(5));
    }

    /// GQA with fewer KV heads than ranks: vLLM replicates each KV head.
    #[test]
    fn test_supports_tp_replicates_kv_heads_below_tp() {
        let model = tp_test_model("Test-GQA", 8.0, Some(32), Some(2));
        assert!(model.supports_tp(2));
        assert!(model.supports_tp(4)); // 4 % 2 == 0: each KV head on 2 ranks
        assert!(model.supports_tp(8));
        assert!(!model.supports_tp(3));
        // 12 attention heads, 3 KV heads: TP=2 splits attention but neither
        // splits nor replicates KV evenly.
        let odd = tp_test_model("Test-Odd", 8.0, Some(12), Some(3));
        assert!(!odd.supports_tp(2));
        assert!(odd.supports_tp(3));
        assert!(odd.supports_tp(6));
    }

    #[test]
    fn test_supports_tp_always_true_for_1() {
        let model = tp_test_model("Tiny", 1.0, None, None);
        assert!(model.supports_tp(1));
    }

    #[test]
    fn test_valid_tp_sizes_32_8() {
        let model = tp_test_model("Test", 8.0, Some(32), Some(8));
        let sizes = model.valid_tp_sizes();
        assert!(sizes.contains(&1));
        assert!(sizes.contains(&2));
        assert!(sizes.contains(&4));
        assert!(sizes.contains(&8));
        assert!(!sizes.contains(&3));
    }

    #[test]
    fn test_valid_tp_sizes_48_heads() {
        // 48 attn heads, 8 kv heads — TP must divide both
        let model = tp_test_model("Llama-32B", 32.0, Some(48), Some(8));
        assert!(model.supports_tp(2)); // 48%2==0, 8%2==0
        assert!(!model.supports_tp(3)); // 48%3==0 but 8%3!=0
        assert!(model.supports_tp(4)); // 48%4==0, 8%4==0
        assert!(model.supports_tp(8)); // 48%8==0, 8%8==0
    }

    #[test]
    fn test_infer_heads_from_name_qwen() {
        let (attn, kv) = infer_heads_from_name("Qwen2.5-72B-Instruct", 72.0);
        assert_eq!(attn, 64);
        assert_eq!(kv, 8);
    }

    #[test]
    fn test_infer_heads_from_name_llama() {
        let (attn, kv) = infer_heads_from_name("Llama-3.1-8B", 8.0);
        assert_eq!(attn, 32);
        assert_eq!(kv, 8);
    }

    #[test]
    fn test_infer_heads_from_name_deepseek() {
        let (attn, kv) = infer_heads_from_name("DeepSeek-V3", 671.0);
        assert_eq!(attn, 128);
        assert_eq!(kv, 16);
    }

    #[test]
    fn test_supports_tp_with_inferred_heads() {
        // No explicit heads — should infer from name
        let model = tp_test_model("Llama-3.1-70B", 70.0, None, None);
        assert!(model.supports_tp(2));
        assert!(model.supports_tp(4));
        assert!(model.supports_tp(8));
    }

    // ────────────────────────────────────────────────────────────────────
    // KV cache formula + KvQuant + AttentionLayout
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_params_b_prefers_name_when_scraped_count_is_implausible() {
        // Repackaged quant repos (NVFP4, MXFP8, AWQ...) report a
        // safetensors element count that reflects the *packed* tensors, so
        // the scraped figure can be a fraction of the real parameter count.
        // Observed on llmfit 1.1.10: Qwen3.8-27B repacks were listed as
        // 15.2B and 7.9B, which then fed a tok/s estimate ~50x above what
        // the model actually achieves. The model name states 27B and is
        // authoritative here.
        let mut m = kv_test_model("gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090");
        m.parameter_count = "15.2B".to_string();
        m.parameters_raw = Some(15_200_000_000);
        assert_eq!(
            m.params_b(),
            27.0,
            "name says 27B; a scraped 15.2B is implausible and must not win"
        );

        let mut m2 = kv_test_model("OsaurusAI/Qwen3.8-27B-MXFP8");
        m2.parameter_count = "7.9B".to_string();
        m2.parameters_raw = Some(7_900_000_000);
        assert_eq!(m2.params_b(), 27.0);

        // MoE names carry both total and active, and the total wins — but
        // only once a repack marker establishes that the name still describes
        // this artifact.
        let mut m3 = kv_test_model("Qwen/Qwen3.6-35B-A3B-AWQ");
        m3.parameters_raw = Some(9_000_000_000);
        assert_eq!(m3.params_b(), 35.0);

        // The same name without a repack marker keeps the catalog's figure.
        // A bare name that disagrees with the catalog is a divergence for
        // `sanitization_issue` to report, not a licence to prefer the name:
        // `gpt-oss-120b-reap-48` and `gpt-oss-120b-Eagle3-short-context`
        // genuinely are 45.1B and 0.8B despite what they are called.
        let mut bare = kv_test_model("Qwen/Qwen3.6-35B-A3B");
        bare.parameters_raw = Some(9_000_000_000);
        assert_eq!(
            bare.params_b(),
            9.0,
            "without a repack marker the name cannot outrank the catalog"
        );

        // Negative controls: a plausible scraped count must be kept, so the
        // override cannot quietly replace good data with a name guess.
        let mut ok = kv_test_model("meta-llama/Llama-3.1-8B-Instruct");
        ok.parameters_raw = Some(8_030_000_000);
        assert!(
            (ok.params_b() - 8.03).abs() < 0.01,
            "scraped 8.03B agrees with the name's 8B and must be preserved"
        );

        // A name with no size token must leave the scraped value alone.
        let mut noname = kv_test_model("moonshotai/Kimi-K2.7-Code");
        noname.parameters_raw = Some(9_000_000_000);
        assert!((noname.params_b() - 9.0).abs() < 0.01);

        // Mixtral-style "8x7B" is not a plain total; do not try to read it.
        let mut mix = kv_test_model("mistralai/Mixtral-8x7B-Instruct-v0.1");
        mix.parameters_raw = Some(46_700_000_000);
        assert!((mix.params_b() - 46.7).abs() < 0.01);

        // Some repos write the decimal point as an underscore. Reading
        // `1_6b` as 6B would invert this fix, turning a 1.6B model into a
        // 6B one on the strength of its name.
        let mut us = kv_test_model("stabilityai/stablelm-2-1_6b");
        us.parameters_raw = Some(1_600_000_000);
        assert!(
            (us.params_b() - 1.6).abs() < 0.01,
            "stablelm-2-1_6b is 1.6B, not 6B"
        );

        // But an underscore that is a plain separator must still end the
        // token, so this stays 7B rather than becoming 2.5 or 25.
        let mut sep = kv_test_model("internlm/internlm2_5-7b-chat");
        sep.parameters_raw = Some(7_700_000_000);
        assert!((sep.params_b() - 7.7).abs() < 0.01);
    }

    #[test]
    fn test_params_b_declines_the_name_for_repacked_draft_heads() {
        // A packing marker proves the weights were re-encoded, not that the
        // name still describes the artifact. Draft heads get repacked too, and
        // they keep the parent's size token: sizing one by its name turns a
        // 663M draft into a 30B model, a 45x overcount in the direction that
        // makes a fit checker unsafe.
        //
        // The project already defines what a draft head is, in
        // `is_speculative_decoding_draft_token`, which `sanitization_issue`
        // uses. Reusing it keeps one definition rather than two that can drift.
        for (name, raw, expected) in [
            (
                "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash",
                663_000_000_u64,
                0.663,
            ),
            (
                "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark",
                764_000_000,
                0.764,
            ),
            (
                "pablogrant/ORNITH-1.0_35B_AEON_PABLOG-OPTIMIZED_UNCENSORED_DSPARK-DRAFT_NVFP4",
                829_000_000,
                0.829,
            ),
        ] {
            let mut m = kv_test_model(name);
            m.parameters_raw = Some(raw);
            assert!(
                (m.params_b() - expected).abs() < 0.01,
                "'{name}' is a draft head at {expected}B; the parent's size token must not win"
            );
        }

        // MTP is not a draft head — it is a head bundled *inside* the parent —
        // so a repacked MTP build is exactly the undercount this override
        // exists for and must still be corrected.
        let mut mtp = kv_test_model("sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP");
        mtp.parameters_raw = Some(16_667_000_000);
        assert!(
            (mtp.params_b() - 27.0).abs() < 0.01,
            "an MTP repack is a genuine packed undercount and must still be corrected"
        );
    }

    #[test]
    fn test_params_b_keeps_scraped_count_when_it_exceeds_the_name() {
        // Llama 4 names lead with the *active* count: "17B-16E" is 17B active
        // across 16 experts, and the real total is 109B. An override keyed on
        // the absolute gap fires here and sizes a 109B model as 17B, which is
        // worse than the undercount this patch set out to fix: the fit checker
        // would recommend a model that cannot load.
        //
        // The packed-tensor defect only ever *under*counts, so the name may win
        // only when the scraped figure is the smaller of the two.
        let mut scout = kv_test_model("meta-llama/Llama-4-Scout-17B-16E-Instruct");
        scout.parameter_count = "108.6B".to_string();
        scout.parameters_raw = Some(108_600_000_000);
        assert!(
            (scout.params_b() - 108.6).abs() < 0.01,
            "17B is the active count; a scraped 108.6B is larger and must be kept"
        );

        // The same name repacked, where the scraped figure is itself an
        // undercount of 109B. It must still not collapse to the active 17B.
        let mut repack = kv_test_model("RedHatAI/Llama-4-Scout-17B-16E-Instruct-NVFP4");
        repack.parameter_count = "63.7B".to_string();
        repack.parameters_raw = Some(63_700_000_000);
        assert!(
            (repack.params_b() - 63.7).abs() < 0.01,
            "a repacked undercount is still far closer to the truth than 17B"
        );

        // An expert token only disqualifies the size token it sits directly
        // behind. `120B-REAM-104E` states a real 120B total and an expert
        // count separately, and the NVFP4 repack of it is the packed
        // undercount this whole change exists to correct: the unpacked BF16
        // sibling of the same model scrapes 119.8B. Declining the name on the
        // strength of a non-adjacent `104E` would leave it at 61.3B, half its
        // real size, reintroducing the defect through the guard against it.
        let mut ream = kv_test_model("Baekpica/DeepSeek-V4-Flash-0731-120B-REAM-104E-NVFP4");
        ream.parameter_count = "61.3B".to_string();
        ream.parameters_raw = Some(61_345_929_367);
        assert!(
            (ream.params_b() - 120.0).abs() < 0.01,
            "120B is a total, not an active count; the distant 104E must not veto it"
        );

        // An expert-count token is not a size token, the same way "8x7B" is
        // not. Reading the name alone must yield nothing rather than the
        // active count, so no caller can mistake one for a total.
        assert_eq!(
            LlmModel::params_b_from_name("meta-llama/Llama-4-Maverick-17B-128E-Instruct"),
            None,
            "a name declaring experts states an active count, not a total"
        );
        assert_eq!(
            LlmModel::params_b_from_name("meta-llama/Llama-4-Scout-17B-16E-Instruct"),
            None
        );

        // Guard the guard: a plain size token must survive, so the expert rule
        // cannot quietly disable the original fix. The names below all contain
        // an 'e' that a looser rule would misread — inside a word, after the
        // letter of "MoE", or trailing a version suffix.
        // The last two are real catalog names whose `1e-0` and `2e-5` are
        // learning rates, not expert counts. They sit far from the size token,
        // so adjacency leaves them alone.
        for (name, expected) in [
            ("Qwen/Qwen3.8-27B-NVFP4", Some(27.0)),
            ("google/gemma-4-26B-A4B-it", Some(26.0)),
            ("Qwen/Qwen3.6-35B-A3B", Some(35.0)),
            ("microsoft/Phi-3.5-MoE-instruct", None),
            ("meta-llama/Llama-3.1-70B-Instruct-v2e", Some(70.0)),
            ("HCY123902/llama-3-8b-dpo-tw15-beta-1e-0", Some(8.0)),
            ("graf/Qwen3-4B-SFT-science-2e-5", Some(4.0)),
        ] {
            assert_eq!(
                LlmModel::params_b_from_name(name),
                expected,
                "the expert-token rule must not swallow ordinary size tokens: {name}"
            );
        }
    }

    fn kv_test_model(name: &str) -> LlmModel {
        // Roughly modelled on Llama-3.1-8B: 32 layers, 32 heads, 8 KV heads,
        // head_dim 128.
        LlmModel {
            name: name.to_string(),
            provider: "Test".to_string(),
            parameter_count: "8B".to_string(),
            parameters_raw: Some(8_000_000_000),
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
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
            num_attention_heads: Some(32),
            num_key_value_heads: Some(8),
            num_hidden_layers: Some(32),
            head_dim: Some(128),
            attention_layout: None,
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
            license: None,
        }
    }

    #[test]
    fn test_kv_quant_from_str_round_trip() {
        for kv in KvQuant::all() {
            let parsed = KvQuant::parse(kv.label()).expect("label should parse");
            assert_eq!(parsed, *kv);
        }
        assert_eq!(KvQuant::parse("FP16"), Some(KvQuant::Fp16));
        assert_eq!(KvQuant::parse("Q4_0"), Some(KvQuant::Q4_0));
        assert_eq!(KvQuant::parse("turboquant"), Some(KvQuant::TurboQuant));
        assert_eq!(KvQuant::parse("nope"), None);
    }

    #[test]
    fn test_kv_cache_precise_formula_matches_hand_calc() {
        // 32 layers * 2 (K+V) * 8 KV heads * 128 head_dim * 8192 ctx * 2 (fp16)
        // = 1_073_741_824 bytes ≈ 1.0 GB
        let model = kv_test_model("Llama-3.1-8B");
        let kv = model.kv_cache_gb(8192, KvQuant::Fp16);
        assert!((kv - 1.0).abs() < 0.05, "expected ~1.0 GB, got {:.4}", kv);
    }

    #[test]
    fn test_kv_cache_scales_with_quant() {
        let model = kv_test_model("test");
        let fp16 = model.kv_cache_gb(8192, KvQuant::Fp16);
        let q8 = model.kv_cache_gb(8192, KvQuant::Q8_0);
        let q4 = model.kv_cache_gb(8192, KvQuant::Q4_0);
        // q8_0 is ~half fp16 and q4_0 ~a quarter, plus one fp16 scale per
        // 32-element block: 34/64 and 18/64.
        assert!((q8 / fp16 - 0.53125).abs() < 0.01);
        assert!((q4 / fp16 - 0.28125).abs() < 0.01);
    }

    #[test]
    fn test_kv_cache_q8_0_q4_0_include_ggml_block_scales() {
        // llama.cpp stores --cache-type q8_0 as ggml block_q8_0 (an fp16
        // scale + 32 int8 = 34 bytes per 32 elements) and q4_0 as block_q4_0
        // (an fp16 scale + 16 bytes of nibbles = 18 bytes per 32 elements).
        let model = kv_test_model("Llama-3.1-8B");
        let fp16 = model.kv_cache_gb(131_072, KvQuant::Fp16);
        let q8 = model.kv_cache_gb(131_072, KvQuant::Q8_0);
        let q4 = model.kv_cache_gb(131_072, KvQuant::Q4_0);
        assert!((fp16 - 16.0).abs() < 1e-9, "fp16 KV {fp16}");
        assert!(
            (q8 - 8.5).abs() < 1e-9,
            "q8_0 KV {q8} GiB, ggml allocates 8.5"
        );
        assert!(
            (q4 - 4.5).abs() < 1e-9,
            "q4_0 KV {q4} GiB, ggml allocates 4.5"
        );
    }

    #[test]
    fn test_kv_cache_fallback_when_metadata_missing() {
        // No layer/head_dim metadata: should fall back to the linear approx
        // and still scale with KvQuant.
        let mut model = kv_test_model("nameless");
        model.num_hidden_layers = None;
        model.head_dim = None;
        let fp16 = model.kv_cache_gb(8192, KvQuant::Fp16);
        let q4 = model.kv_cache_gb(8192, KvQuant::Q4_0);
        assert!(fp16 > 0.0);
        assert!(q4 < fp16);
    }

    #[test]
    fn test_turboquant_full_attention_uses_compressed_rate() {
        // Pure dense (no layout): TQ should compress every layer.
        let model = kv_test_model("dense");
        let fp16 = model.kv_cache_gb(8192, KvQuant::Fp16);
        let tq = model.kv_cache_gb(8192, KvQuant::TurboQuant);
        let ratio = tq / fp16;
        // ~0.34 / 2.0 = 0.17 of fp16
        assert!(
            (0.10..=0.25).contains(&ratio),
            "TQ ratio on dense should be ~0.17, got {:.3}",
            ratio
        );
    }

    #[test]
    fn test_hybrid_kv_cache_only_counts_full_attention_layers() {
        // 10 full + 30 linear layers (Qwen3.5-A3B style).
        let mut model = kv_test_model("hybrid");
        model.num_hidden_layers = Some(40);
        model.attention_layout = Some(AttentionLayout {
            full: 10,
            linear: 30,
        });
        let fp16 = model.kv_cache_gb(8192, KvQuant::Fp16);
        let fp8 = model.kv_cache_gb(8192, KvQuant::Fp8);
        let q8 = model.kv_cache_gb(8192, KvQuant::Q8_0);
        let q4 = model.kv_cache_gb(8192, KvQuant::Q4_0);
        let tq = model.kv_cache_gb(8192, KvQuant::TurboQuant);
        let mut dense = kv_test_model("dense");
        dense.num_hidden_layers = Some(40);
        let dense_fp16 = dense.kv_cache_gb(8192, KvQuant::Fp16);

        // Only 10/40 layers have context-scaled KV. Recurrent state is fixed
        // size and intentionally excluded from this function.
        assert!((fp16 / dense_fp16 - 0.25).abs() < 0.01);
        assert!((fp8 / fp16 - 0.5).abs() < 0.01);
        assert!((q8 / fp16 - 0.53125).abs() < 0.01);
        assert!((q4 / fp16 - 0.28125).abs() < 0.01);
        assert!((tq / fp16 - 0.17).abs() < 0.01);
    }

    #[test]
    fn test_hybrid_kv_cache_fallback_scales_attention_fraction_for_all_dtypes() {
        let mut model = kv_test_model("hybrid");
        model.num_hidden_layers = None;
        model.head_dim = None;
        model.attention_layout = Some(AttentionLayout {
            full: 10,
            linear: 30,
        });

        let mut dense = model.clone();
        dense.attention_layout = None;
        let hybrid_fp16 = model.kv_cache_gb(8192, KvQuant::Fp16);
        let dense_fp16 = dense.kv_cache_gb(8192, KvQuant::Fp16);
        assert!((hybrid_fp16 / dense_fp16 - 0.25).abs() < 0.01);
        assert!((model.kv_cache_gb(8192, KvQuant::Q4_0) / hybrid_fp16 - 0.28125).abs() < 0.01);
        assert!((model.kv_cache_gb(8192, KvQuant::TurboQuant) / hybrid_fp16 - 0.17).abs() < 0.01);
    }

    #[test]
    fn test_pure_recurrent_model_has_no_context_scaled_kv_cache() {
        let mut model = kv_test_model("Mamba-2.8B");
        model.architecture = Some("mamba".to_string());
        model.num_attention_heads = None;
        model.num_key_value_heads = None;
        model.attention_layout = Some(AttentionLayout {
            full: 0,
            linear: 32,
        });

        for &kv in KvQuant::all() {
            assert_eq!(model.kv_cache_gb(8192, kv), 0.0);
        }
    }

    #[test]
    fn test_attention_layout_compressible_fraction() {
        let dense = AttentionLayout {
            full: 32,
            linear: 0,
        };
        assert!((dense.compressible_fraction() - 1.0).abs() < 0.0001);

        let hybrid = AttentionLayout {
            full: 10,
            linear: 30,
        };
        assert!((hybrid.compressible_fraction() - 0.25).abs() < 0.0001);

        let pure_ssm = AttentionLayout {
            full: 0,
            linear: 64,
        };
        assert!((pure_ssm.compressible_fraction() - 0.0).abs() < 0.0001);
    }

    #[test]
    fn test_attention_layout_normalizes_family_ratio_to_model_layers() {
        let template = AttentionLayout {
            full: 16,
            linear: 48,
        };
        assert_eq!(
            template.normalized_for_layers(24),
            AttentionLayout {
                full: 6,
                linear: 18,
            }
        );
        assert_eq!(
            template.normalized_for_layers(32),
            AttentionLayout {
                full: 8,
                linear: 24,
            }
        );
        assert_eq!(template.normalized_for_layers(64), template);
    }

    #[test]
    fn test_infer_attention_layout_qwen3_next() {
        let layout = infer_attention_layout_from_name("Qwen/Qwen3-Next-80B-A3B");
        assert!(layout.is_some());
        let layout = layout.unwrap();
        assert!(layout.full > 0 && layout.linear > 0);
        assert!(layout.compressible_fraction() < 0.5);
    }

    /// Layer counts here come from the published `config.json` for each repo:
    /// Qwen3.8-27B is 64 layers (16 full), Qwen3.8-2.4T-A95B is 92 (23 full).
    #[test]
    fn test_infer_attention_layout_qwen3_8() {
        let dense = infer_attention_layout_from_name("Qwen/Qwen3.8-27B").unwrap();
        assert_eq!(dense.full, 16);
        assert_eq!(dense.linear, 48);

        let moe = infer_attention_layout_from_name("Qwen/Qwen3.8-2.4T-A95B").unwrap();
        assert_eq!(moe.full, 23);
        assert_eq!(moe.linear, 69);
    }

    #[test]
    fn test_infer_attention_layout_dense_returns_none() {
        assert!(infer_attention_layout_from_name("meta-llama/Llama-3.1-8B").is_none());
        assert!(infer_attention_layout_from_name("Qwen/Qwen2.5-7B").is_none());
    }

    #[test]
    fn test_effective_attention_layout_prefers_explicit() {
        let mut model = kv_test_model("Qwen/Qwen3-Next-80B");
        model.num_hidden_layers = Some(40);
        // Explicit metadata should override the heuristic
        model.attention_layout = Some(AttentionLayout {
            full: 5,
            linear: 35,
        });
        let resolved = model.effective_attention_layout().unwrap();
        assert_eq!(resolved.full, 5);
        assert_eq!(resolved.linear, 35);
    }

    #[test]
    fn test_effective_attention_layout_scales_qwen_small_variant() {
        let mut model = kv_test_model("Qwen/Qwen3.5-0.8B");
        model.num_hidden_layers = Some(24);
        let resolved = model.effective_attention_layout().unwrap();
        assert_eq!(resolved.full, 6);
        assert_eq!(resolved.linear, 18);
    }

    #[test]
    fn test_embedded_qwen35_27b_long_context_kv_regression() {
        let models = ModelDatabase::embedded().models;
        let model = models
            .iter()
            .find(|model| model.name == "Qwen/Qwen3.5-27B")
            .expect("embedded Qwen3.5-27B model");

        let layout = model.effective_attention_layout().unwrap();
        assert_eq!(
            layout,
            AttentionLayout {
                full: 16,
                linear: 48
            }
        );
        assert!((model.kv_cache_gb(262_144, KvQuant::Fp16) - 16.0).abs() < 0.01);
        assert!((model.kv_cache_gb(262_144, KvQuant::TurboQuant) - 2.72).abs() < 0.01);
    }

    /// A catalog entry with just enough set to size a KV cache.
    fn attention_model(name: &str, arch: &str) -> LlmModel {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "provider": "test",
            "parameter_count": "10B",
            "parameters_raw": 10_000_000_000u64,
            "min_ram_gb": 6.0,
            "recommended_ram_gb": 10.0,
            "quantization": "Q4_K_M",
            "context_length": 131072,
            "use_case": "General purpose text generation",
            "architecture": arch,
            "num_hidden_layers": 40,
            "hidden_size": 4096,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "head_dim": 64
        }))
        .expect("test model")
    }

    #[test]
    fn kv_width_comes_from_the_models_own_config_before_its_name() {
        // An architecture llmfit has never heard of, whose config is MLA.
        let mut unknown = attention_model("lab/NewModel", "brand_new_arch");
        assert_eq!(unknown.mla_kv_width(), None);
        let per_head = unknown.kv_cache_gb(131_072, KvQuant::Fp16);
        unknown.kv_lora_rank = Some(512);
        unknown.qk_rope_head_dim = Some(64);
        assert_eq!(unknown.mla_kv_width(), Some(576));
        let latent = unknown.kv_cache_gb(131_072, KvQuant::Fp16);
        // 40 layers * 576 * 131072 ctx * 2 bytes, against 64 heads * 64 * 2.
        assert!((latent - 40.0 * 576.0 * 131_072.0 * 2.0 / 1_073_741_824.0).abs() < 1e-9);
        assert!((per_head / latent - 8192.0 / 576.0).abs() < 1e-9);

        // `qk_rope_head_dim` may be 0 (GLM-5.3-Flash) or missing.
        unknown.qk_rope_head_dim = Some(0);
        assert_eq!(unknown.mla_kv_width(), Some(512));
        unknown.qk_rope_head_dim = None;
        assert_eq!(unknown.mla_kv_width(), Some(512));

        // The stated width wins over the table's for the same architecture.
        let mut stated = attention_model("lab/Variant", "glm_moe_dsa");
        assert_eq!(stated.mla_kv_width(), Some(576));
        stated.kv_lora_rank = Some(256);
        stated.qk_rope_head_dim = Some(32);
        assert_eq!(stated.mla_kv_width(), Some(288));

        // A zero rank is not MLA; the table still answers.
        stated.kv_lora_rank = Some(0);
        assert_eq!(stated.mla_kv_width(), Some(576));
    }

    #[test]
    fn the_latent_table_covers_what_its_configs_state() {
        let width = |arch: &str| attention_model("x/y", arch).mla_kv_width();
        for arch in [
            "deepseek_v32",
            "kimi_k3",
            "kimi_k31",
            "kimi_linear",
            "glm5v",
        ] {
            assert_eq!(width(arch), Some(576), "{arch}");
        }
        // GLM-5.3-Flash: kv_lora_rank 512, qk_rope_head_dim 0.
        assert_eq!(width("glm5_next"), Some(512));
        assert_eq!(width("GLM5_Next"), Some(512));
        // Checked and not MLA.
        for arch in REVIEWED_STANDARD_ATTENTION {
            assert_eq!(width(arch), None, "{arch}");
        }
        // No architecture is in both tables.
        for (arch, _) in LATENT_KV_WIDTH {
            assert!(!REVIEWED_STANDARD_ATTENTION.contains(arch), "{arch}");
        }
    }

    #[test]
    fn every_catalog_architecture_under_an_mla_family_name_is_classified() {
        let models = ModelDatabase::embedded().models;
        let unclassified = unclassified_latent_architectures(&models);
        assert!(
            unclassified.is_empty(),
            "architectures whose KV cache may be sized wrongly:\n{}",
            unclassified
                .iter()
                .map(|(arch, why)| format!("  {arch}: {why}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[test]
    fn an_unclassified_latent_architecture_is_reported() {
        let many = |arch: &str, n: usize| -> Vec<LlmModel> {
            (0..n)
                .map(|i| attention_model(&format!("org/{arch}-{i}"), arch))
                .collect()
        };
        let state = |models: &mut [LlmModel], which: std::ops::Range<usize>, rank: u32| {
            for model in &mut models[which] {
                model.kv_lora_rank = Some(rank);
                model.qk_rope_head_dim = Some(64);
            }
        };
        let report = |models: &[LlmModel]| unclassified_latent_architectures(models);
        let archs = |models: &[LlmModel]| -> Vec<String> {
            report(models).into_iter().map(|(arch, _)| arch).collect()
        };

        // A new architecture under a family name, with enough entries.
        assert_eq!(archs(&many("glm6_moe", 10)), ["glm6_moe"]);
        assert_eq!(archs(&many("kimi_k4", 12)), ["kimi_k4"]);
        // A one-off community name, a reviewed one, an unrelated one and a
        // listed one.
        assert!(archs(&many("glm6_moe", 9)).is_empty());
        assert!(archs(&many("deepseek_v4", 50)).is_empty());
        assert!(archs(&many("qwen3_moe", 50)).is_empty());
        assert!(archs(&many("glm5_next", 50)).is_empty());

        // The models' own configs say MLA, whatever the architecture is
        // called: one stating entry among enough siblings is reported.
        let mut stated = many("brand_new_arch", 10);
        state(&mut stated, 1..2, 512);
        let found = report(&stated);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, "brand_new_arch");
        assert_eq!(
            found[0].1,
            "1 of 10 entries state kv_lora_rank (org/brand_new_arch-1); add (\"brand_new_arch\", 576) to LATENT_KV_WIDTH"
        );
        // Under the entry floor it is not: those entries size themselves.
        let mut few = many("brand_new_arch", 3);
        state(&mut few, 0..3, 512);
        assert!(report(&few).is_empty());

        // A listed architecture is checked against what most entries state,
        // so one variant with a narrower latent does not fail the refresh.
        let mut listed = many("glm_moe_dsa", 12);
        state(&mut listed, 0..6, 512);
        state(&mut listed, 6..7, 256);
        assert!(report(&listed).is_empty());
        // Most entries disagreeing with the table does.
        state(&mut listed, 0..6, 256);
        let found = report(&listed);
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].1,
            "7 of 12 entries state a KV width of 320 (org/glm_moe_dsa-0), but LATENT_KV_WIDTH has 576"
        );

        // A reviewed-as-standard architecture whose entries turn out MLA.
        let mut reviewed = many("glm4_moe", 10);
        state(&mut reviewed, 0..4, 512);
        let found = report(&reviewed);
        assert_eq!(found.len(), 1);
        assert!(
            found[0]
                .1
                .ends_with("but REVIEWED_STANDARD_ATTENTION says it is not MLA"),
            "{}",
            found[0].1
        );
    }

    #[test]
    fn stored_precision_names_the_width_most_weights_are_kept_at() {
        let with = |dtypes: &[(&str, u64)]| {
            let mut model = attention_model("x/y", "any");
            model.weight_dtypes = Some(
                dtypes
                    .iter()
                    .map(|(tag, count)| (tag.to_string(), *count))
                    .collect(),
            );
            model.stored_precision()
        };
        assert_eq!(attention_model("x/y", "any").stored_precision(), None);
        assert_eq!(with(&[]), None);

        // zai-org/GLM-5.3-Flash, as HuggingFace reports it.
        let (label, share) = with(&[
            ("BF16", 6_926_096_640),
            ("F8_E4M3", 314_396_639_232),
            ("F32", 295_518),
        ])
        .expect("FP8");
        assert_eq!(label, "FP8");
        assert!((share - 0.9784).abs() < 0.0001, "{share}");

        assert_eq!(with(&[("BF16", 100)]).map(|p| p.0), Some("BF16"));
        assert_eq!(with(&[("F16", 95), ("F32", 5)]).map(|p| p.0), Some("BF16"));
        assert_eq!(with(&[("F32", 100)]).map(|p| p.0), Some("F32"));
        assert_eq!(
            with(&[("F8_E5M2", 99), ("U8", 1)]).map(|p| p.0),
            Some("FP8")
        );
        // Under 90% in any one float width, or integer weights: undecided.
        assert_eq!(with(&[("F8_E4M3", 89), ("BF16", 11)]), None);
        assert_eq!(with(&[("I32", 90), ("BF16", 10)]), None);
        assert_eq!(with(&[("U8", 100)]), None);
    }

    #[test]
    fn the_new_catalog_fields_load_and_stay_out_of_entries_without_them() {
        let entry = |extra: &str| {
            format!(
                r#"[{{"name":"org/M","provider":"org","parameter_count":"1B","min_ram_gb":1.0,
                "recommended_ram_gb":2.0,"quantization":"Q4_K_M","context_length":4096,
                "use_case":"General"{extra}}}]"#
            )
        };
        let load = |json: &str| -> LlmModel {
            let mut entries: Vec<HfModelEntry> = serde_json::from_str(json).expect("entries");
            catalog_model_from_entry(entries.remove(0)).model
        };
        let with = load(&entry(
            r#","kv_lora_rank":512,"qk_rope_head_dim":0,"weight_dtypes":{"BF16":7,"F8_E4M3":993}"#,
        ));
        assert_eq!(with.mla_kv_width(), Some(512));
        assert_eq!(with.stored_precision().map(|p| p.0), Some("FP8"));
        let json = serde_json::to_string(&with).expect("json");
        assert!(
            json.contains(r#""weight_dtypes":{"BF16":7,"F8_E4M3":993}"#),
            "{json}"
        );

        let without = load(&entry(""));
        assert_eq!(without.kv_lora_rank, None);
        assert_eq!(without.weight_dtypes, None);
        let json = serde_json::to_string(&without).expect("json");
        for key in ["kv_lora_rank", "qk_rope_head_dim", "weight_dtypes"] {
            assert!(!json.contains(key), "{key} in {json}");
        }
        // A null, as the scraper's older output style would write it.
        let nulls = load(&entry(r#","kv_lora_rank":null,"weight_dtypes":null"#));
        assert_eq!(nulls.mla_kv_width(), None);
    }

    #[test]
    fn test_embedded_mla_models_cache_only_the_latent() {
        let models = ModelDatabase::embedded().models;
        let find = |name: &str| {
            models
                .iter()
                .find(|model| model.name == name)
                .unwrap_or_else(|| panic!("embedded {name}"))
        };

        // 47 layers * (kv_lora_rank 512 + qk_rope_head_dim 64) * 202752 ctx * 2 bytes
        let glm = find("zai-org/GLM-4.7-Flash");
        let kv = glm.kv_cache_gb(202_752, KvQuant::Fp16);
        assert!((kv - 10.22).abs() < 0.01, "GLM-4.7-Flash KV {kv:.2} GB");
        assert!((glm.kv_cache_gb(202_752, KvQuant::Q8_0) - kv * 34.0 / 64.0).abs() < 1e-9);

        // GLM-5.x (`glm_moe_dsa`) is MLA too: 78 layers * 576 * 131072 ctx * 2 bytes.
        // As per-head K and V (64 heads * 192) it would be 42.7 times that.
        let glm5 = find("zai-org/GLM-5.3");
        assert_eq!(glm5.architecture.as_deref(), Some("glm_moe_dsa"));
        let kv = glm5.kv_cache_gb(131_072, KvQuant::Fp16);
        let expected = 78.0 * 576.0 * 131_072.0 * 2.0 / 1_073_741_824.0;
        assert!((kv - expected).abs() < 1e-9, "GLM-5.3 KV {kv:.2} GB");
        assert!((kv - 10.97).abs() < 0.01, "GLM-5.3 KV {kv:.2} GB");

        // 27 layers * 576 * 32768 ctx * 2 bytes
        let lite = find("deepseek-ai/DeepSeek-V2-Lite");
        let kv = lite.kv_cache_gb(32_768, KvQuant::Fp16);
        assert!((kv - 0.95).abs() < 0.01, "DeepSeek-V2-Lite KV {kv:.2} GB");

        // Not MLA: per-head K and V, unchanged.
        let vl2 = find("deepseek-ai/DeepSeek-OCR");
        let expected = 2.0 * 10.0 * 128.0 * 12.0 * 8192.0 * 2.0 / 1_073_741_824.0;
        assert!((vl2.kv_cache_gb(8192, KvQuant::Fp16) - expected).abs() < 1e-9);
    }

    #[test]
    fn test_mamba_name_does_not_erase_llama_architecture_kv() {
        let models = ModelDatabase::embedded().models;
        let model = models
            .iter()
            .find(|model| model.name == "CobraMamba/mamba-gpt-3b-v4")
            .expect("embedded CobraMamba model");

        assert_eq!(model.architecture.as_deref(), Some("llama"));
        assert_eq!(model.effective_attention_layout(), None);
        assert!(model.kv_cache_gb(4096, KvQuant::Fp16) > 0.0);
    }

    #[test]
    fn test_mamba_name_does_not_erase_hybrid_attention_head_kv() {
        let models = ModelDatabase::embedded().models;
        let model = models
            .iter()
            .find(|model| model.name == "QwerkyAI/Qwerky-Optimized-Llama3.2-Mamba-0.2-3B-Instruct")
            .expect("embedded Qwerky hybrid model");

        assert!(model.num_attention_heads.is_some());
        assert_eq!(model.effective_attention_layout(), None);
        assert!(model.kv_cache_gb(4096, KvQuant::Fp16) > 0.0);
    }

    #[test]
    fn test_estimate_memory_with_kv_q8_smaller_than_fp16() {
        let model = kv_test_model("Llama-3.1-8B");
        let fp16_total = model.estimate_memory_gb_with_kv("Q4_K_M", 32_768, KvQuant::Fp16);
        let q8_total = model.estimate_memory_gb_with_kv("Q4_K_M", 32_768, KvQuant::Q8_0);
        let q4_total = model.estimate_memory_gb_with_kv("Q4_K_M", 32_768, KvQuant::Q4_0);
        assert!(q8_total < fp16_total);
        assert!(q4_total < q8_total);
    }

    // ────────────────────────────────────────────────────────────────────
    // Generation parsing tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_parse_generation_from_architecture() {
        // Qwen family
        assert_eq!(parse_generation(Some("qwen2"), ""), Some(2.0));
        assert_eq!(parse_generation(Some("qwen3"), ""), Some(3.0));
        assert_eq!(parse_generation(Some("qwen3_moe"), ""), Some(3.0));
        assert_eq!(parse_generation(Some("qwen3_5_moe"), ""), Some(3.5));
        assert_eq!(parse_generation(Some("qwen3_5"), ""), Some(3.5));
        assert_eq!(parse_generation(Some("qwen3_next"), ""), Some(3.8));
        assert_eq!(parse_generation(Some("qwen4_exp"), ""), Some(3.8));
        assert_eq!(parse_generation(Some("qwen4"), ""), Some(4.0));
        assert_eq!(parse_generation(Some("qwen4_moe"), ""), Some(4.0));

        // DeepSeek family
        assert_eq!(parse_generation(Some("deepseek"), ""), Some(1.0));
        assert_eq!(parse_generation(Some("deepseek_v2"), ""), Some(2.0));
        assert_eq!(parse_generation(Some("deepseek_v3"), ""), Some(3.0));
        assert_eq!(parse_generation(Some("deepseek_v4"), ""), Some(4.0));

        // Llama family
        assert_eq!(parse_generation(Some("llama4"), ""), Some(4.0));

        // Gemma family
        assert_eq!(parse_generation(Some("gemma"), ""), Some(1.0));
        assert_eq!(parse_generation(Some("gemma2"), ""), Some(2.0));
        assert_eq!(parse_generation(Some("gemma3"), ""), Some(3.0));
        assert_eq!(parse_generation(Some("gemma4"), ""), Some(4.0));

        // Phi family
        assert_eq!(parse_generation(Some("phi"), ""), Some(1.0));
        assert_eq!(parse_generation(Some("phi3"), ""), Some(3.0));

        // Unknown architecture
        assert_eq!(parse_generation(Some("unknown_arch"), ""), None);
    }

    #[test]
    fn test_parse_generation_from_name_fallback() {
        // Llama (architecture is just "llama" so falls through to name)
        assert_eq!(
            parse_generation(Some("llama"), "meta-llama/Llama-3.1-8B"),
            Some(3.1)
        );
        assert_eq!(
            parse_generation(Some("llama"), "meta-llama/Llama-2-7B"),
            Some(2.0)
        );

        // Name-only (no architecture)
        assert_eq!(parse_generation(None, "Qwen/Qwen4-35B-A3B"), Some(4.0));
        assert_eq!(parse_generation(None, "example/qwen4b-sft"), None);
        assert_eq!(parse_generation(None, "example/CyberSecQwen-4B"), None);
        assert_eq!(parse_generation(None, "Qwen/Qwen3.6-35B-A3B"), Some(3.6));
        assert_eq!(parse_generation(None, "Qwen/Qwen3.8-27B"), Some(3.8));
        assert_eq!(parse_generation(None, "Qwen/Qwen2.5-72B"), Some(2.5));
        assert_eq!(
            parse_generation(None, "deepseek-ai/DeepSeek-V4-Flash"),
            Some(4.0)
        );
        assert_eq!(parse_generation(None, "google/gemma-3-12b-it"), Some(3.0));
    }

    /// Qwen3.6 and Qwen3.8 both ship under the `qwen3_5` architecture string,
    /// so the minor version in the repo name has to win over the arch.
    #[test]
    fn test_parse_generation_name_beats_qwen_architecture() {
        assert_eq!(
            parse_generation(Some("qwen3_5"), "Qwen/Qwen3.8-27B"),
            Some(3.8)
        );
        assert_eq!(
            parse_generation(Some("qwen3_5_moe"), "Qwen/Qwen3.8-2.4T-A95B"),
            Some(3.8)
        );
        assert_eq!(
            parse_generation(Some("qwen3_5"), "Qwen/Qwen3.6-27B"),
            Some(3.6)
        );
        // A bare Qwen3 name must not override the more specific arch string.
        assert_eq!(
            parse_generation(Some("qwen3_next"), "Qwen/Qwen3-Next-80B-A3B"),
            Some(3.8)
        );
        assert_eq!(
            parse_generation(Some("qwen3_5"), "Qwen/Qwen3.5-27B"),
            Some(3.5)
        );
    }

    #[test]
    fn test_generation_quality_bonus_values() {
        // Gen 1.0: bonus = 0
        assert_eq!(generation_quality_bonus(Some("deepseek"), ""), 0.0);
        // Gen 2.0: bonus = 3
        assert_eq!(generation_quality_bonus(Some("qwen2"), ""), 3.0);
        // Gen 3.0: bonus = 6
        assert_eq!(generation_quality_bonus(Some("qwen3"), ""), 6.0);
        // Gen 3.5: bonus = 7.5
        assert_eq!(generation_quality_bonus(Some("qwen3_5_moe"), ""), 7.5);
        // Gen 4.0: bonus = 9 (capped)
        assert_eq!(generation_quality_bonus(Some("deepseek_v4"), ""), 9.0);
        assert_eq!(generation_quality_bonus(Some("qwen4_moe"), ""), 9.0);
        // No architecture: bonus = 0
        assert_eq!(generation_quality_bonus(None, "some-unknown-model"), 0.0);
    }

    #[test]
    fn test_embedded_qwen4_catalog_entries_receive_generation_bonus() {
        let db = ModelDatabase::embedded();
        for (repo, expected_gen, expected_bonus) in [
            ("Qwen/Qwen4-35B-A3B", 4.0, 9.0),
            ("Qwen/Qwen4-35B-A3B-FP8", 4.0, 9.0),
            ("fzkun/mini-qwen4-moe-160m", 4.0, 9.0),
            ("Qwen/Qwen3.8-Flash-Next", 3.8, 8.4),
            ("Qwen/Qwen3.8-Flash-Next-FP8", 3.8, 8.4),
        ] {
            let model = db
                .get_all_models()
                .iter()
                .find(|m| m.name == repo)
                .unwrap_or_else(|| panic!("embedded database missing {repo}"));
            assert_eq!(
                parse_generation(model.architecture.as_deref(), &model.name),
                Some(expected_gen),
                "{repo} should parse as Qwen generation {expected_gen}"
            );
            let bonus = generation_quality_bonus(model.architecture.as_deref(), &model.name);
            assert!(
                (bonus - expected_bonus).abs() < 1e-9,
                "{repo} should receive +{expected_bonus} generation bonus, got {bonus}"
            );
        }

        // Every qwen4* architecture entry in the embedded catalog must score >= 3.8
        // rather than falling through to generation 1.0 (+0 bonus).
        let qwen4_arch_models: Vec<_> = db
            .get_all_models()
            .iter()
            .filter(|m| {
                m.architecture
                    .as_deref()
                    .is_some_and(|a| a.to_ascii_lowercase().starts_with("qwen4"))
            })
            .collect();
        assert!(
            !qwen4_arch_models.is_empty(),
            "expected qwen4* models in embedded database"
        );
        for model in qwen4_arch_models {
            let generation = parse_generation(model.architecture.as_deref(), &model.name);
            assert!(
                generation.is_some_and(|g| g >= 3.8),
                "{} ({:?}) unexpectedly parsed as {:?}",
                model.name,
                model.architecture,
                generation
            );
        }
    }

    #[test]
    fn test_generation_coverage_on_embedded_database() {
        let db = ModelDatabase::new();
        let models = db.get_all_models();

        let mut has_gen = 0;
        let mut total_known_family = 0;

        for model in models {
            let name_lower = model.name.to_lowercase();
            let is_known_family = ["qwen", "llama", "deepseek", "gemma", "phi", "mistral"]
                .iter()
                .any(|f| name_lower.contains(f));

            if is_known_family {
                total_known_family += 1;
                let generation = parse_generation(model.architecture.as_deref(), &model.name);
                if generation.is_some() {
                    has_gen += 1;
                }
            }
        }

        // At least 80% of known-family models should have parseable generation
        let coverage = has_gen as f64 / total_known_family as f64;
        assert!(
            coverage > 0.80,
            "Generation coverage for known families is only {:.1}% ({}/{})",
            coverage * 100.0,
            has_gen,
            total_known_family
        );
    }

    #[test]
    fn test_embedded_database_includes_whisper_audio_models() {
        // Regression guard for PR #603: the audio/ASR entries must live in the
        // *embedded* data file (llmfit-core/data/hf_models.json). Editing only
        // the repo-root copy is a silent no-op because the binary embeds the
        // core copy via include_str! — this test would catch that (whisper
        // count: 0) at `cargo test` time.
        let db = ModelDatabase::embedded();
        let whisper: Vec<_> = db
            .get_all_models()
            .iter()
            .filter(|m| m.name.to_lowercase().contains("whisper"))
            .collect();

        assert!(
            !whisper.is_empty(),
            "embedded database has no Whisper models — audio entries are \
             missing from llmfit-core/data/hf_models.json"
        );
        // Each Whisper entry must carry the Audio capability (set explicitly in
        // JSON and re-derived by Capability::infer).
        for m in &whisper {
            assert!(
                m.capabilities.contains(&Capability::Audio),
                "Whisper model {:?} is missing Capability::Audio",
                m.name
            );
        }
    }

    #[test]
    fn test_embedded_database_includes_tts_models() {
        let db = ModelDatabase::embedded();
        let tts: Vec<_> = db
            .get_all_models()
            .iter()
            .filter(|m| m.capabilities.contains(&Capability::Tts))
            .collect();

        assert!(
            !tts.is_empty(),
            "embedded database has no TTS models with Capability::Tts"
        );
        for m in &tts {
            assert!(
                m.capabilities.contains(&Capability::Audio),
                "TTS model {:?} is missing broad Capability::Audio",
                m.name
            );
        }
    }

    #[test]
    fn test_ternary_quant_tier() {
        // i2_s sits below Q4_K_M in size but keeps more quality than naive 2-bit.
        assert!(quant_bytes_per_param("I2_S") < quant_bytes_per_param("Q4_K_M"));
        assert!(quant_bpp("I2_S") < quant_bpp("Q4_K_M"));
        assert!(quant_quality_penalty("I2_S") > quant_quality_penalty("Q2_K"));
        // ggml ternary type names resolve to the same tier.
        assert!((quant_bytes_per_param("TQ2_0") - quant_bytes_per_param("I2_S")).abs() < 1e-9);
        assert!((quant_bytes_per_param("TQ1_0") - quant_bytes_per_param("I2_S")).abs() < 1e-9);
        // Unknown quant still falls back to the ~4-bit default.
        assert!((quant_bytes_per_param("nonexistent") - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_is_mxfp4_native_detection() {
        assert!(is_mxfp4_native(Some("gpt_oss"), "openai/gpt-oss-120b"));
        assert!(is_mxfp4_native(Some("GPT_OSS"), "openai/gpt-oss-20b"));
        assert!(is_mxfp4_native(Some("gpt_oss"), "unsloth/gpt-oss-20b-GGUF"));
        // Repacks that are no longer MXFP4 size by their own format.
        assert!(!is_mxfp4_native(
            Some("gpt_oss"),
            "unsloth/gpt-oss-20b-BF16"
        ));
        assert!(!is_mxfp4_native(
            Some("gpt_oss"),
            "mlx-community/gpt-oss-20b-4bit"
        ));
        assert!(!is_mxfp4_native(
            Some("gpt_oss"),
            "someone/gpt-oss-120b-AWQ"
        ));
        // A name is not enough, and neither is an MXFP4 requant of another model.
        assert!(!is_mxfp4_native(Some("llama"), "someone/gpt-oss-style-8b"));
        assert!(!is_mxfp4_native(
            Some("minimax_m2"),
            "amd/MiniMax-M2.1-MXFP4"
        ));
        assert!(!is_mxfp4_native(None, "openai/gpt-oss-120b"));
    }

    #[test]
    fn test_mxfp4_quant_tables() {
        assert_eq!(quant_bpp("MXFP4"), 0.55);
        assert!(quant_bpp("MXFP4") < quant_bpp("Q4_K_M"));
        assert_eq!(quant_bytes_per_param("MXFP4"), 0.53);
        assert_eq!(quant_quality_penalty("MXFP4"), 0.0);
        assert_eq!(
            quant_speed_multiplier("MXFP4"),
            quant_speed_multiplier("Q4_K_M")
        );
    }

    #[test]
    fn test_mxfp8_quant_tables() {
        // Whole-checkpoint bytes/param from Amazon-FMR/Ergo-mxfp8, not the
        // 0.58 fallback an unrecognised label would take.
        assert_eq!(quant_bpp("MXFP8"), 1.06);
        assert_eq!(quant_bytes_per_param("MXFP8"), 1.03);
        assert_eq!(quant_quality_penalty("MXFP8"), 0.0);
        assert_eq!(
            quant_speed_multiplier("MXFP8"),
            quant_speed_multiplier("Q8_0")
        );
    }

    #[test]
    fn test_published_precision_checkpoints_stay_fixed() {
        // Name alone does not lock an older MXFP8 sibling off the quant ladder.
        let mut named = kv_test_model("MiniMaxAI/MiniMax-M3-MXFP8");
        assert!(!named.is_prequantized());
        named.quantization = "MXFP8".to_string();
        assert!(
            !named.is_prequantized(),
            "MXFP8 on a non-Ergo repo stays on the quant ladder"
        );

        let mut ergo = kv_test_model("Amazon-FMR/Ergo-mxfp8");
        ergo.quantization = "MXFP8".to_string();
        ergo.architecture = Some("ergo".to_string());
        assert!(ergo.is_prequantized());

        let mut gguf = ergo.clone();
        gguf.name = "someone/Ergo-MXFP8-GGUF".to_string();
        gguf.architecture = None;
        assert!(!gguf.is_prequantized());

        // A custom BF16 GGUF keeps llama.cpp, CPU, and Metal.
        let mut custom_bf16 = kv_test_model("someone/custom-model");
        custom_bf16.quantization = "BF16".to_string();
        assert!(!custom_bf16.is_prequantized());

        let mut ergo_bf16 = kv_test_model("Amazon-FMR/Ergo-bf16");
        ergo_bf16.quantization = "BF16".to_string();
        ergo_bf16.architecture = Some("ergo".to_string());
        assert!(ergo_bf16.is_prequantized());

        // F16 stays a normal weight dtype; thousands of catalog entries use it.
        let mut f16 = kv_test_model("org/model");
        f16.quantization = "F16".to_string();
        assert!(!f16.is_prequantized());
    }

    #[test]
    fn test_ergo_sliding_window_cache_is_not_recurrent_state() {
        let mut model = kv_test_model("Amazon-FMR/Ergo");
        model.architecture = Some("ergo".to_string());
        model.num_hidden_layers = Some(64);
        model.num_key_value_heads = Some(8);
        model.head_dim = Some(128);
        model.hidden_size = Some(8192);
        // Not a linear-attention hybrid, so no Qwen-style recurrent charge.
        assert!(model.effective_attention_layout().is_none());
        assert_eq!(model.recurrent_state_estimate_gb(), 0.0);

        // 48 sliding layers at a 512-token window, fp16:
        // 2 * 8 * 128 * 512 * 2 * 48 = 96 MiB, independent of a longer prompt.
        let sliding_gib = 96.0 / 1024.0;
        // 16 global layers at 1,048,576 tokens: 64 GiB.
        let long = model.kv_cache_gb(1_048_576, KvQuant::Fp16);
        assert!((long - (64.0 + sliding_gib)).abs() < 1e-6, "{long}");
        // Below the window, every layer uses the real context. One global
        // layer at 1M tokens is 4 GiB, so 64 layers at 256 tokens are 0.0625 GiB.
        let short = model.kv_cache_gb(256, KvQuant::Fp16);
        assert!((short - 0.0625).abs() < 1e-9, "{short}");
    }

    #[test]
    fn test_is_ternary_native_detection() {
        // Positive: bitnet architecture and 1.58-bit / bitnet / ternary names.
        assert!(is_ternary_native(
            Some("bitnet"),
            "microsoft/bitnet-b1.58-2B-4T"
        ));
        assert!(is_ternary_native(
            None,
            "tiiuae/Falcon3-10B-Instruct-1.58bit"
        ));
        assert!(is_ternary_native(
            None,
            "HF1BitLLM/Llama3-8B-1.58-100B-tokens"
        ));
        assert!(is_ternary_native(None, "1bitLLM/bitnet_b1_58-3B"));
        assert!(is_ternary_native(None, "kgrabko/JiRackTernary_1b"));
        // Negative: full-precision master, unpacked, and Apple-MLX repacks.
        assert!(!is_ternary_native(
            Some("bitnet"),
            "microsoft/bitnet-b1.58-2B-4T-bf16"
        ));
        assert!(!is_ternary_native(
            None,
            "prism-ml/Ternary-Bonsai-8B-unpacked"
        ));
        assert!(!is_ternary_native(
            None,
            "prism-ml/Ternary-Bonsai-8B-mlx-2bit"
        ));
        // Negative: standard-quant / MLX repacks of a 1.58-bit model — the repo
        // name says "1.58bit" but the artifact is a k-quant or MLX build that
        // bitnet.cpp cannot load (Falcon3-1.58bit-prequantized ships Q4_K_M).
        assert!(!is_ternary_native(
            Some("llama"),
            "tiiuae/Falcon3-10B-Base-1.58bit-prequantized"
        ));
        assert!(!is_ternary_native(
            None,
            "mlx-community/Falcon3-7B-Instruct-1.58bit-4bit"
        ));
        // Negative: ordinary models.
        assert!(!is_ternary_native(
            Some("llama"),
            "meta-llama/Llama-3.1-8B-Instruct"
        ));
        assert!(!is_ternary_native(
            Some("qwen2"),
            "Qwen/Qwen2.5-7B-Instruct"
        ));
    }

    #[test]
    fn test_catalogue_ternary_classification_respects_declared_artifact() {
        // Regression (maintainer review): a catalogue repo whose name says
        // "1.58bit" but whose GGUF is a standard k-quant repack must NOT be
        // classified as a native bitnet.cpp / i2_s model, while a genuine i2_s
        // model must be. (Both entries declare quantization "Q4_K_M" in the
        // scraped catalogue, so the classification keys off the name artifact,
        // not the quant field.)
        let db = ModelDatabase::embedded();
        let models = db.get_all_models();
        let find = |name: &str| {
            models
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("catalogue is missing {name}"))
        };
        assert!(
            !find("tiiuae/Falcon3-10B-Base-1.58bit-prequantized").is_ternary_native(),
            "a -prequantized (Q4_K_M) repack must not be treated as native ternary"
        );
        assert!(
            find("microsoft/bitnet-b1.58-2B-4T").is_ternary_native(),
            "a genuine i2_s bitnet model must still be treated as native ternary"
        );
    }

    /// The catalog derives 9.31B active parameters for the gpt-oss 120B
    /// geometry where the model card publishes 5.1B; the derived figure is
    /// what the MoE decode estimate divides bandwidth by, so it has to be
    /// overruled at load (issue #969, problem 2).
    #[test]
    fn published_active_params_overrule_the_gpt_oss_120b_catalog_figure() {
        let db = ModelDatabase::embedded();
        let models = db.get_all_models();
        let find = |name: &str| {
            models
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("catalog is missing {name}"))
        };

        assert_eq!(
            find("openai/gpt-oss-120b").active_parameters,
            Some(5_100_000_000),
            "the published 5.1B active figure must replace the derived one"
        );
        // Re-uploads and same-geometry siblings carry the same wrong figure,
        // so the correction matches on geometry rather than repo name.
        assert_eq!(
            find("openai/gpt-oss-safeguard-120b").active_parameters,
            Some(5_100_000_000)
        );

        // The 20B sibling's derived 3.53B already agrees with its published
        // 3.6B, so nothing should touch it.
        assert_eq!(
            find("openai/gpt-oss-20b").active_parameters,
            Some(3_529_365_271),
            "a catalog figure that already agrees must be left alone"
        );
    }

    /// The correction is keyed on expert geometry *and* total size, so a
    /// pruned derivative — a genuinely different model that happens to share
    /// the family name — keeps its own figure.
    #[test]
    fn published_active_params_leave_differently_sized_derivatives_alone() {
        let mut models = vec![LlmModel {
            name: "acme/gpt-oss-120b-reap-48".to_string(),
            provider: "acme".to_string(),
            parameter_count: "45.1B".to_string(),
            parameters_raw: Some(45_132_360_192),
            min_ram_gb: 25.2,
            recommended_ram_gb: 42.0,
            min_vram_gb: Some(25.2),
            quantization: "Q4_K_M".to_string(),
            context_length: 131_072,
            use_case: "General".to_string(),
            is_moe: true,
            num_experts: Some(128),
            active_experts: Some(4),
            active_parameters: Some(3_600_000_000),
            release_date: None,
            gguf_sources: vec![],
            capabilities: vec![],
            languages: vec![],
            format: ModelFormat::default(),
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
            architecture: Some("gpt_oss".to_string()),
        }];

        apply_published_moe_active(&mut models);

        assert_eq!(models[0].active_parameters, Some(3_600_000_000));
    }
}

#[cfg(test)]
mod catalog_metadata_tests;
