//! Image generation domain support (Phase 1 non-LLM domain).
//!
//! Provides an embedded catalog of open-weight image generation models
//! (Flux, SD3.5, SDXL, SD1.5, DiT), resolution-aware VRAM + GPU compute
//! fit scoring, and local provider metadata (ComfyUI, Automatic1111, Forge,
//! Diffusers).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::fit::FitLevel;
use crate::hardware::{GpuBackend, SystemSpecs};

const IMAGE_MODELS_JSON: &str = include_str!("../data/image_models.json");

/// Supported pixel resolution (width x height) for image generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageResolution {
    pub width: u32,
    pub height: u32,
}

impl ImageResolution {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        if width < 64 || height < 64 || width > 8192 || height > 8192 {
            return Err(format!(
                "resolution {width}x{height} out of supported range (64..=8192)"
            ));
        }
        Ok(Self { width, height })
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (w_str, h_str) = trimmed
            .split_once('x')
            .or_else(|| trimmed.split_once('X'))
            .ok_or_else(|| {
                format!("invalid resolution '{trimmed}': expected WxH (e.g. 1024x1024)")
            })?;
        let width: u32 = w_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid width in resolution '{trimmed}'"))?;
        let height: u32 = h_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid height in resolution '{trimmed}'"))?;
        Self::new(width, height)
    }

    pub fn pixels(&self) -> f64 {
        (self.width as f64) * (self.height as f64)
    }

    /// Relative pixel count compared to `base` (clamped to a safe floor).
    pub fn scale_relative_to(&self, base: ImageResolution) -> f64 {
        let base_px = base.pixels().max(1.0);
        (self.pixels() / base_px).max(0.1)
    }
}

impl fmt::Display for ImageResolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width, self.height)
    }
}

/// Precision / offload tier selected for running an image model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImagePrecision {
    Fp16,
    Fp8,
    Q4,
    CpuOffload,
    CpuOnly,
}

impl ImagePrecision {
    pub fn label(&self) -> &'static str {
        match self {
            ImagePrecision::Fp16 => "FP16",
            ImagePrecision::Fp8 => "FP8",
            ImagePrecision::Q4 => "Q4/NF4",
            ImagePrecision::CpuOffload => "FP16+Offload",
            ImagePrecision::CpuOnly => "CPU",
        }
    }
}

/// Execution mode for image generation inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageRunMode {
    GpuFp16,
    GpuFp8,
    GpuQuantized,
    CpuOffload,
    CpuOnly,
}

impl ImageRunMode {
    pub fn label(&self) -> &'static str {
        match self {
            ImageRunMode::GpuFp16 => "GPU (FP16)",
            ImageRunMode::GpuFp8 => "GPU (FP8)",
            ImageRunMode::GpuQuantized => "GPU (Q4)",
            ImageRunMode::CpuOffload => "CPU Offload",
            ImageRunMode::CpuOnly => "CPU Only",
        }
    }
}

/// Metadata entry for an image generation model from `image_models.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageModel {
    pub name: String,
    pub provider: String,
    pub architecture: String,
    pub parameter_count: String,
    pub parameters_b: f64,
    pub vram_fp16_gb: f64,
    pub vram_fp8_gb: Option<f64>,
    pub vram_q4_gb: Option<f64>,
    pub ram_offload_gb: f64,
    pub default_resolution: String,
    pub default_steps: u32,
    pub tflops_per_step_1024: f64,
    pub providers: Vec<String>,
    pub license: String,
    pub use_case: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub release_date: Option<String>,
}

impl ImageModel {
    pub fn parsed_default_resolution(&self) -> ImageResolution {
        ImageResolution::parse(&self.default_resolution).unwrap_or(ImageResolution {
            width: 1024,
            height: 1024,
        })
    }
}

/// Embedded database of image generation models.
#[derive(Debug, Clone)]
pub struct ImageDatabase {
    models: Vec<ImageModel>,
}

impl ImageDatabase {
    pub fn new() -> Self {
        let models: Vec<ImageModel> = serde_json::from_str(IMAGE_MODELS_JSON)
            .expect("embedded image_models.json must be valid JSON");
        Self { models }
    }

    pub fn all(&self) -> &[ImageModel] {
        &self.models
    }
}

impl Default for ImageDatabase {
    fn default() -> Self {
        Self::new()
    }
}

/// Options for filtering and analyzing image generation models.
#[derive(Debug, Clone, Default)]
pub struct ImageFitOptions {
    pub resolution: Option<ImageResolution>,
    pub gpu_tflops_override: Option<f64>,
    pub architecture: Option<String>,
    pub provider: Option<String>,
    pub search: Option<String>,
}

/// Fit analysis result for a single image generation model against local hardware.
#[derive(Debug, Clone, Serialize)]
pub struct ImageModelFit {
    pub model: ImageModel,
    pub fit_level: FitLevel,
    pub precision: ImagePrecision,
    pub run_mode: ImageRunMode,
    pub vram_required_gb: f64,
    pub vram_available_gb: f64,
    pub ram_required_gb: f64,
    pub utilization_pct: f64,
    pub resolution: ImageResolution,
    pub estimated_sec_per_image: Option<f64>,
    pub gpu_tflops_fp16: Option<f64>,
    pub score: f64,
    pub notes: Vec<String>,
}

/// Effective single-GPU VRAM budget for image generation.
///
/// Image pipelines run on the primary GPU rather than pooling across cards,
/// and unified-memory systems (Apple Silicon) are capped by Metal's
/// `recommendedMaxWorkingSetSize` (`gpu_available_gb`) when reported.
pub fn effective_single_gpu_vram_gb(specs: &SystemSpecs) -> f64 {
    if !specs.has_gpu {
        return 0.0;
    }
    if specs.unified_memory {
        let base = specs
            .gpus
            .first()
            .and_then(|g| g.vram_gb)
            .or(specs.gpu_vram_gb)
            .unwrap_or(specs.total_ram_gb);
        return match specs.gpu_available_gb {
            Some(limit) => base.min(limit),
            None => base,
        };
    }
    if let Some(primary) = specs.gpus.first() {
        let total = primary.vram_gb.or(specs.gpu_vram_gb).unwrap_or(0.0);
        return match primary.free_vram_gb {
            Some(free) => free.min(total),
            None => total,
        };
    }
    let total = specs.gpu_vram_gb.unwrap_or(0.0);
    match specs.gpu_available_gb {
        Some(free) if specs.gpu_count <= 1 => free.min(total),
        _ => total,
    }
}

/// Estimate dense FP16 GPU compute (TFLOP/s) for the selected primary GPU.
pub fn estimate_gpu_fp16_tflops(specs: &SystemSpecs, override_tflops: Option<f64>) -> Option<f64> {
    if let Some(t) = override_tflops.filter(|t| *t > 0.0) {
        return Some(t);
    }
    if !specs.has_gpu {
        return None;
    }

    let name = specs
        .gpus
        .first()
        .map(|g| g.name.as_str())
        .or(specs.gpu_name.as_deref())
        .unwrap_or("")
        .to_lowercase();

    let per_gpu = if name.contains("5090") {
        209.0
    } else if name.contains("5080") {
        112.0
    } else if name.contains("5070 ti") {
        88.0
    } else if name.contains("5070") {
        61.0
    } else if name.contains("4090") {
        165.0
    } else if name.contains("4080") {
        97.0
    } else if name.contains("4070 ti") {
        80.0
    } else if name.contains("4070") {
        58.0
    } else if name.contains("4060 ti") {
        44.0
    } else if name.contains("4060") {
        30.0
    } else if name.contains("3090") {
        71.0
    } else if name.contains("3080") {
        59.0
    } else if name.contains("3070") {
        40.0
    } else if name.contains("3060") {
        25.0
    } else if name.contains("h100") {
        989.0
    } else if name.contains("a100") {
        312.0
    } else if name.contains("l40") {
        362.0
    } else if name.contains("a6000") {
        154.0
    } else if name.contains("9070 xt") {
        97.0
    } else if name.contains("7900 xtx") {
        123.0
    } else if name.contains("7900 xt") {
        103.0
    } else if name.contains("7800 xt") {
        74.0
    } else if name.contains("m4 max") {
        54.0
    } else if name.contains("m4 pro") {
        27.0
    } else if name.contains("m4") {
        14.0
    } else if name.contains("m3 ultra") {
        80.0
    } else if name.contains("m3 max") {
        40.0
    } else if name.contains("m3 pro") {
        18.0
    } else if name.contains("m3") {
        11.0
    } else if name.contains("m2 ultra") {
        54.0
    } else if name.contains("m2 max") {
        27.0
    } else if name.contains("m2 pro") {
        13.5
    } else if name.contains("m2") {
        7.0
    } else if name.contains("m1 ultra") {
        42.0
    } else if name.contains("m1 max") {
        21.0
    } else if name.contains("m1 pro") {
        10.5
    } else if name.contains("m1") {
        5.2
    } else {
        // Conservative fallback by backend and single-GPU VRAM
        let vram = effective_single_gpu_vram_gb(specs);
        match specs.backend {
            GpuBackend::Metal => (vram * 0.6).clamp(5.0, 60.0),
            GpuBackend::Cuda | GpuBackend::Rocm => (vram * 3.0).clamp(15.0, 150.0),
            _ => 12.0,
        }
    };

    Some(per_gpu)
}

/// Scale model VRAM for a target resolution.
/// Weight memory is fixed; latent/attention activation buffer scales with pixels.
fn scale_vram_for_resolution(
    base_vram_gb: f64,
    model: &ImageModel,
    target: ImageResolution,
) -> f64 {
    let default_res = model.parsed_default_resolution();
    let ratio = target.scale_relative_to(default_res);
    // Roughly 15% of base VRAM at default resolution is resolution-dependent activation/latent memory.
    let activation_base = (base_vram_gb * 0.15).max(0.5);
    let weight_part = (base_vram_gb - activation_base).max(0.5);
    weight_part + activation_base * ratio
}

/// Scale offload/CPU RAM requirement for a target resolution.
fn scale_ram_offload_for_resolution(model: &ImageModel, target: ImageResolution) -> f64 {
    let default_res = model.parsed_default_resolution();
    let ratio = target.scale_relative_to(default_res);
    let activation_base = (model.ram_offload_gb * 0.15).max(0.5);
    let weight_part = (model.ram_offload_gb - activation_base).max(0.5);
    weight_part + activation_base * ratio
}

/// Analyze a single image generation model against local hardware.
pub fn analyze_image_model(
    model: &ImageModel,
    specs: &SystemSpecs,
    options: &ImageFitOptions,
) -> ImageModelFit {
    let resolution = options
        .resolution
        .unwrap_or_else(|| model.parsed_default_resolution());
    let compute_res_scale = resolution.scale_relative_to(ImageResolution {
        width: 1024,
        height: 1024,
    });

    let vram_pool = effective_single_gpu_vram_gb(specs);
    let ram_pool = specs.available_ram_gb;
    let gpu_tflops = estimate_gpu_fp16_tflops(specs, options.gpu_tflops_override);

    let fp16_vram = scale_vram_for_resolution(model.vram_fp16_gb, model, resolution);
    let fp8_vram = model
        .vram_fp8_gb
        .map(|v| scale_vram_for_resolution(v, model, resolution));
    let q4_vram = model
        .vram_q4_gb
        .map(|v| scale_vram_for_resolution(v, model, resolution));
    let offload_ram = scale_ram_offload_for_resolution(model, resolution);
    // Sequential CPU offload keeps only the active layer + resolution-scaled activation buffer in VRAM.
    let offload_vram = 4.0 + fp16_vram * 0.15;
    let gpu_host_ram = model.ram_offload_gb * 0.5;

    let mut notes = Vec::new();
    let (fit_level, precision, run_mode, vram_req, ram_req) =
        if specs.has_gpu && vram_pool >= fp16_vram {
            let headroom = (vram_pool - fp16_vram) / vram_pool.max(0.1);
            let level = if headroom >= 0.12 {
                FitLevel::Perfect
            } else {
                FitLevel::Good
            };
            if ram_pool < gpu_host_ram {
                notes.push(format!(
                    "Low free system RAM ({:.1} GB < {:.1} GB recommended for host buffers)",
                    ram_pool, gpu_host_ram
                ));
            }
            (
                level,
                ImagePrecision::Fp16,
                ImageRunMode::GpuFp16,
                fp16_vram,
                gpu_host_ram,
            )
        } else if specs.has_gpu && fp8_vram.is_some_and(|v| vram_pool >= v) {
            let req = fp8_vram.unwrap_or(fp16_vram);
            notes.push("Uses FP8 quantization to fit in VRAM".to_string());
            if ram_pool < gpu_host_ram {
                notes.push(format!(
                    "Low free system RAM ({:.1} GB < {:.1} GB recommended for host buffers)",
                    ram_pool, gpu_host_ram
                ));
            }
            (
                FitLevel::Good,
                ImagePrecision::Fp8,
                ImageRunMode::GpuFp8,
                req,
                gpu_host_ram,
            )
        } else if specs.has_gpu && q4_vram.is_some_and(|v| vram_pool >= v) {
            let req = q4_vram.unwrap_or(fp16_vram);
            notes.push("Uses Q4/NF4 quantization to fit in VRAM".to_string());
            if ram_pool < gpu_host_ram {
                notes.push(format!(
                    "Low free system RAM ({:.1} GB < {:.1} GB recommended for host buffers)",
                    ram_pool, gpu_host_ram
                ));
            }
            (
                FitLevel::Good,
                ImagePrecision::Q4,
                ImageRunMode::GpuQuantized,
                req,
                gpu_host_ram,
            )
        } else if specs.has_gpu
            && !specs.unified_memory
            && vram_pool >= offload_vram
            && ram_pool >= offload_ram
        {
            notes.push("Offloads text encoders/layers to system RAM (slower)".to_string());
            (
                FitLevel::Marginal,
                ImagePrecision::CpuOffload,
                ImageRunMode::CpuOffload,
                offload_vram,
                offload_ram,
            )
        } else if ram_pool >= offload_ram {
            notes.push("No sufficient GPU VRAM; CPU-only inference is very slow".to_string());
            (
                FitLevel::Marginal,
                ImagePrecision::CpuOnly,
                ImageRunMode::CpuOnly,
                0.0,
                offload_ram,
            )
        } else {
            notes.push(format!(
                "Needs {:.1} GB VRAM (FP16) or {:.1} GB RAM for offload",
                fp16_vram, offload_ram
            ));
            (
                FitLevel::TooTight,
                ImagePrecision::Fp16,
                ImageRunMode::GpuFp16,
                fp16_vram,
                offload_ram,
            )
        };

    let utilization_pct = if vram_pool > 0.0 && vram_req > 0.0 {
        (vram_req / vram_pool) * 100.0
    } else if ram_pool > 0.0 && ram_req > 0.0 {
        (ram_req / ram_pool) * 100.0
    } else {
        100.0
    };

    // Estimate generation time (seconds per image) from GPU compute TFLOPs.
    // Effective utilization ~0.35 for diffusion UNet/DiT kernels + VAE decode.
    let estimated_sec_per_image = match (run_mode, gpu_tflops) {
        (ImageRunMode::CpuOnly, _) => {
            let total_tflops =
                model.tflops_per_step_1024 * compute_res_scale * (model.default_steps as f64);
            let cpu_tflops = (specs.total_cpu_cores.max(1) as f64) * 0.08;
            Some((total_tflops / cpu_tflops) + 2.0)
        }
        (mode, Some(tflops)) if tflops > 0.0 => {
            let total_tflops =
                model.tflops_per_step_1024 * compute_res_scale * (model.default_steps as f64);
            let mode_speed_factor = match mode {
                ImageRunMode::GpuFp16 => 1.0,
                ImageRunMode::GpuFp8 => 1.35,
                ImageRunMode::GpuQuantized => 0.85,
                ImageRunMode::CpuOffload => 0.25,
                ImageRunMode::CpuOnly => 0.03,
            };
            let effective_tflops = tflops * 0.35 * mode_speed_factor;
            // Add small fixed overhead for text encoding + VAE decode
            let overhead_s = if model.parameters_b >= 8.0 { 1.5 } else { 0.6 };
            Some((total_tflops / effective_tflops.max(0.1)) + overhead_s)
        }
        _ => None,
    };

    // Compute composite score (0-100) balancing VRAM fit, compute speed, and precision.
    let fit_score = match fit_level {
        FitLevel::Perfect => 95.0 - (utilization_pct * 0.1).min(15.0),
        FitLevel::Good => 80.0 - (utilization_pct * 0.1).min(15.0),
        FitLevel::Marginal => 50.0,
        FitLevel::TooTight => 15.0,
    };
    let precision_score = match precision {
        ImagePrecision::Fp16 => 100.0,
        ImagePrecision::Fp8 => 92.0,
        ImagePrecision::Q4 => 80.0,
        ImagePrecision::CpuOffload => 55.0,
        ImagePrecision::CpuOnly => 25.0,
    };
    let speed_score = match estimated_sec_per_image {
        Some(sec) if sec <= 3.0 => 100.0,
        Some(sec) if sec <= 10.0 => 88.0,
        Some(sec) if sec <= 25.0 => 72.0,
        Some(sec) if sec <= 60.0 => 50.0,
        Some(_) => 25.0,
        None => 40.0,
    };
    let score = (fit_score * 0.45 + speed_score * 0.35 + precision_score * 0.20).clamp(0.0, 100.0);

    ImageModelFit {
        model: model.clone(),
        fit_level,
        precision,
        run_mode,
        vram_required_gb: vram_req,
        vram_available_gb: vram_pool,
        ram_required_gb: ram_req,
        utilization_pct,
        resolution,
        estimated_sec_per_image,
        gpu_tflops_fp16: gpu_tflops,
        score,
        notes,
    }
}

/// Analyze and rank all matching image generation models for the given hardware.
pub fn build_image_fits(
    db: &ImageDatabase,
    specs: &SystemSpecs,
    options: &ImageFitOptions,
) -> Vec<ImageModelFit> {
    let arch_filter = options.architecture.as_deref().map(|s| s.to_lowercase());
    let prov_filter = options.provider.as_deref().map(|s| s.to_lowercase());
    let search_filter = options.search.as_deref().map(|s| s.to_lowercase());

    let mut fits: Vec<ImageModelFit> = db
        .all()
        .iter()
        .filter(|m| {
            if let Some(ref arch) = arch_filter
                && !m.architecture.to_lowercase().contains(arch)
            {
                return false;
            }
            if let Some(ref prov) = prov_filter
                && !m.providers.iter().any(|p| p.to_lowercase().contains(prov))
            {
                return false;
            }
            if let Some(ref q) = search_filter {
                let hay = format!(
                    "{} {} {} {}",
                    m.name, m.architecture, m.use_case, m.provider
                )
                .to_lowercase();
                if !hay.contains(q) {
                    return false;
                }
            }
            true
        })
        .map(|m| analyze_image_model(m, specs, options))
        .collect();

    let fit_rank = |level: FitLevel| -> u8 {
        match level {
            FitLevel::Perfect => 0,
            FitLevel::Good => 1,
            FitLevel::Marginal => 2,
            FitLevel::TooTight => 3,
        }
    };

    fits.sort_by(|a, b| {
        fit_rank(a.fit_level)
            .cmp(&fit_rank(b.fit_level))
            .then_with(|| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    fits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuInfo;

    fn mock_specs(vram_gb: f64, ram_gb: f64, gpu_name: Option<&str>, unified: bool) -> SystemSpecs {
        let has_gpu = gpu_name.is_some() && vram_gb > 0.0;
        let backend = if unified {
            GpuBackend::Metal
        } else if has_gpu {
            GpuBackend::Cuda
        } else {
            GpuBackend::CpuX86
        };
        SystemSpecs {
            total_ram_gb: ram_gb,
            available_ram_gb: ram_gb,
            total_cpu_cores: 16,
            cpu_name: "Test CPU".to_string(),
            has_gpu,
            gpu_vram_gb: if has_gpu { Some(vram_gb) } else { None },
            total_gpu_vram_gb: if has_gpu { Some(vram_gb) } else { None },
            gpu_available_gb: if has_gpu && !unified {
                Some(vram_gb)
            } else {
                None
            },
            gpu_name: gpu_name.map(str::to_string),
            gpu_count: if has_gpu { 1 } else { 0 },
            unified_memory: unified,
            backend,
            gpus: if has_gpu {
                vec![GpuInfo {
                    name: gpu_name.unwrap_or("GPU").to_string(),
                    vram_gb: Some(vram_gb),
                    backend,
                    count: 1,
                    unified_memory: unified,
                    free_vram_gb: if unified { None } else { Some(vram_gb) },
                    free_vram_per_card_gb: vec![],
                    pcie_links: vec![],
                }]
            } else {
                vec![]
            },
            cluster_mode: false,
            cluster_node_count: 1,
            cluster_node_gpu_counts: vec![],
        }
    }

    #[test]
    fn test_image_database_loads() {
        let db = ImageDatabase::new();
        assert!(db.all().len() >= 10);
        assert!(db.all().iter().any(|m| m.name.contains("FLUX.1-schnell")));
        assert!(
            db.all()
                .iter()
                .any(|m| m.name.contains("stable-diffusion-xl"))
        );
    }

    #[test]
    fn test_resolution_parsing() {
        let r = ImageResolution::parse("1024x1024").expect("valid resolution");
        assert_eq!(r.width, 1024);
        assert_eq!(r.height, 1024);
        assert!(ImageResolution::parse("invalid").is_err());
        assert!(ImageResolution::parse("16x16").is_err());
    }

    #[test]
    fn test_high_vram_gpu_fits_flux_fp16() {
        let db = ImageDatabase::new();
        let specs = mock_specs(24.0, 64.0, Some("NVIDIA GeForce RTX 4090"), false);
        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-schnell"))
            .expect("flux present");
        let fit = analyze_image_model(flux, &specs, &ImageFitOptions::default());
        assert_eq!(fit.precision, ImagePrecision::Fp8);
        assert!(matches!(fit.fit_level, FitLevel::Good | FitLevel::Perfect));
        let sec = fit.estimated_sec_per_image.expect("time estimate");
        assert!(sec > 0.5 && sec < 15.0);
    }

    #[test]
    fn test_8gb_gpu_sdxl_and_flux_q4_or_offload() {
        let db = ImageDatabase::new();
        let specs = mock_specs(8.0, 32.0, Some("NVIDIA GeForce RTX 4060"), false);
        let sdxl = db
            .all()
            .iter()
            .find(|m| m.name.contains("stable-diffusion-xl-base"))
            .expect("sdxl present");
        let sdxl_fit = analyze_image_model(sdxl, &specs, &ImageFitOptions::default());
        assert_eq!(sdxl_fit.precision, ImagePrecision::Fp16);

        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-dev"))
            .expect("flux dev present");
        let flux_fit = analyze_image_model(flux, &specs, &ImageFitOptions::default());
        assert_eq!(flux_fit.precision, ImagePrecision::CpuOffload);
        assert_eq!(flux_fit.fit_level, FitLevel::Marginal);
    }

    #[test]
    fn test_unified_memory_skips_cpu_offload() {
        let db = ImageDatabase::new();
        let specs = mock_specs(12.0, 32.0, Some("Apple M3 Pro"), true);
        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-dev"))
            .expect("flux dev present");
        let fit = analyze_image_model(flux, &specs, &ImageFitOptions::default());
        assert_ne!(fit.run_mode, ImageRunMode::CpuOffload);
        assert_eq!(fit.precision, ImagePrecision::Q4);
    }

    #[test]
    fn test_resolution_scaling_increases_vram_and_time() {
        let db = ImageDatabase::new();
        let specs = mock_specs(24.0, 64.0, Some("NVIDIA GeForce RTX 4090"), false);
        let sdxl = db
            .all()
            .iter()
            .find(|m| m.name.contains("stable-diffusion-xl-base"))
            .expect("sdxl present");
        let fit_1024 = analyze_image_model(
            sdxl,
            &specs,
            &ImageFitOptions {
                resolution: Some(ImageResolution::new(1024, 1024).expect("valid")),
                ..Default::default()
            },
        );
        let fit_1536 = analyze_image_model(
            sdxl,
            &specs,
            &ImageFitOptions {
                resolution: Some(ImageResolution::new(1536, 1536).expect("valid")),
                ..Default::default()
            },
        );
        assert!(fit_1536.vram_required_gb > fit_1024.vram_required_gb);
        assert!(
            fit_1536.estimated_sec_per_image.expect("time")
                > fit_1024.estimated_sec_per_image.expect("time")
        );
    }

    #[test]
    fn test_multi_gpu_does_not_pool_single_gpu_vram() {
        let db = ImageDatabase::new();
        let mut specs = mock_specs(8.0, 32.0, Some("NVIDIA GeForce RTX 4060"), false);
        specs.total_gpu_vram_gb = Some(16.0);
        specs.gpu_count = 2;
        specs.gpus[0].count = 2;

        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-schnell"))
            .expect("flux present");
        let fit = analyze_image_model(flux, &specs, &ImageFitOptions::default());
        assert_ne!(fit.precision, ImagePrecision::Fp8);
        assert_eq!(fit.precision, ImagePrecision::CpuOffload);
    }

    #[test]
    fn test_metal_limit_caps_unified_memory_vram() {
        let db = ImageDatabase::new();
        let mut specs = mock_specs(32.0, 32.0, Some("Apple M3 Max"), true);
        specs.gpu_available_gb = Some(24.0);

        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-dev"))
            .expect("flux dev present");
        let fit = analyze_image_model(flux, &specs, &ImageFitOptions::default());
        assert_eq!(fit.vram_available_gb, 24.0);
        assert_eq!(fit.precision, ImagePrecision::Fp8);
    }

    #[test]
    fn test_large_4096_image_rejected_when_exceeding_memory() {
        let db = ImageDatabase::new();
        let specs = mock_specs(24.0, 28.0, Some("NVIDIA GeForce RTX 4090"), false);
        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-dev"))
            .expect("flux dev present");
        let fit = analyze_image_model(
            flux,
            &specs,
            &ImageFitOptions {
                resolution: Some(ImageResolution::new(4096, 4096).expect("valid")),
                ..Default::default()
            },
        );
        assert_eq!(fit.fit_level, FitLevel::TooTight);
    }

    #[test]
    fn test_unused_small_gpu_does_not_lower_cpu_fit_and_ram_not_clamped() {
        let db = ImageDatabase::new();
        let specs_small_gpu = mock_specs(2.0, 32.0, Some("NVIDIA GeForce GT 1030"), false);
        let flux = db
            .all()
            .iter()
            .find(|m| m.name.contains("FLUX.1-dev"))
            .expect("flux dev present");
        let fit = analyze_image_model(flux, &specs_small_gpu, &ImageFitOptions::default());
        assert_eq!(fit.run_mode, ImageRunMode::CpuOnly);
        assert_eq!(fit.fit_level, FitLevel::Marginal);

        let specs_low_ram = mock_specs(24.0, 1.0, Some("NVIDIA GeForce RTX 4090"), false);
        let gpu_fit = analyze_image_model(flux, &specs_low_ram, &ImageFitOptions::default());
        assert_eq!(gpu_fit.ram_required_gb, flux.ram_offload_gb * 0.5);
    }
}
