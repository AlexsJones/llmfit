// Rust baseline #3: HardwareProfile parse/validate/catalog/apply + custom CalcConfig fits
use llmfit_core::analysis::{build_model_fits_with_config, InstalledIndex};
use llmfit_core::fit::CalcConfig;
use llmfit_core::hardware::SystemSpecs;
use llmfit_core::hwprofile::{catalog, HardwareProfile};
use llmfit_core::models::ModelDatabase;

const DISCRETE_JSON: &str = r#"{
  "schema_version": 1,
  "name": "dual-rtx4090-box",
  "match": { "gpu_name_contains": "RTX 4090" },
  "hardware": {
    "total_ram_gb": 128.0, "unified_memory": false,
    "cpu_name": "AMD Ryzen 9 7950X", "gpu_name": "NVIDIA GeForce RTX 4090",
    "gpu_vram_gb": 24.0, "gpu_count": 2,
    "gpu_memory_bandwidth_gbps": 1008.0, "ddr_bandwidth_gbps": 80.0,
    "gpu_compute_tflops_fp16": 82.6
  },
  "estimation": { "efficiency": 0.7, "run_mode_factors": { "cpu_only": 0.25, "gpu": 1.0 } },
  "calibration": [
    { "model": "openai/gpt-oss-120b", "quant": "MXFP4", "run_mode": "gpu", "measured_tps": 50.0, "source": "issue #969" }
  ]
}"#;
const UNIFIED_JSON: &str = r#"{
  "schema_version": 1, "name": "unified-128-box",
  "hardware": { "total_ram_gb": 128.0, "unified_memory": true,
    "gpu_memory_bandwidth_gbps": 256.0, "ddr_bandwidth_gbps": 250.0, "gpu_compute_tflops_fp16": 29.7 },
  "estimation": { "efficiency": 0.7, "run_mode_factors": { "cpu_only": 0.25 } },
  "calibration": [ { "model": "openai/gpt-oss-120b", "quant": "MXFP4", "run_mode": "gpu", "measured_tps": 50.0, "source": "issue #969" } ]
}"#;

fn main() {
    let host = SystemSpecs::detect();
    let mut config = CalcConfig::default();
    println!("CFG_DEFAULT eff={} cap={:?} gpu_factor={}", config.efficiency, config.context_cap, config.run_mode_factors.gpu);
    let prof = HardwareProfile::parse(DISCRETE_JSON).expect("parse discrete");
    prof.validate().expect("validate discrete");
    println!("PROFILE name={} schema={} ram={} vram={:?} gpus={:?} bw={:?} calib={}", prof.name, prof.schema_version, prof.hardware.total_ram_gb, prof.hardware.gpu_vram_gb, prof.hardware.gpu_count, prof.hardware.gpu_memory_bandwidth_gbps, prof.calibration.len());
    assert_eq!(prof.calibration.len(), 1);
    assert!((prof.calibration[0].measured_tps - 50.0).abs() < 1e-9);
    let specs = prof.apply(host.clone(), &mut config);
    println!("APPLIED specs ram={:.1} avail={:.1} gpu={:?} vram={:?} total_vram={:?} count={} unified={} cpu={} backend={:?}",
        specs.total_ram_gb, specs.available_ram_gb, specs.gpu_name, specs.gpu_vram_gb, specs.total_gpu_vram_gb, specs.gpu_count, specs.unified_memory, specs.cpu_name, specs.backend);
    println!("APPLIED cfg eff={} gpu_bw={:?} ddr={:?} tflops={:?}", config.efficiency, config.gpu_bandwidth_gbps_override, config.ddr_bandwidth_gbps, config.gpu_compute_tflops_fp16);
    assert!((config.efficiency - 0.7).abs() < 1e-12);
    assert_eq!(specs.gpu_count, 2);
    assert!((specs.total_gpu_vram_gb.unwrap_or(0.0) - 48.0).abs() < 1e-9);

    let db = ModelDatabase::embedded();
    let fits = build_model_fits_with_config(&db, &specs, &InstalledIndex::empty(), Some(8192), config.clone());
    let q = fits.iter().find(|f| f.model.name.to_lowercase().contains("qwen2.5-7b")).expect("qwen fit");
    println!("PROFILE_FIT {} level={:?} tps={:.2} quant={} score={:.1}", q.model.name, q.fit_level, q.estimated_tps, q.best_quant, q.score);

    // custom CalcConfig: cap context + raise efficiency -> tps must not decrease vs default on same specs
    let mut custom = CalcConfig::default(); custom.efficiency = 0.9; custom.context_cap = Some(4096);
    let fits2 = build_model_fits_with_config(&db, &specs, &InstalledIndex::empty(), Some(4096), custom);
    let q2 = fits2.iter().find(|f| f.model.name == q.model.name).expect("qwen fit2");
    println!("CUSTOM_FIT {} tps={:.2} eff_ctx={}", q2.model.name, q2.estimated_tps, q2.effective_context_length);
    assert!(q2.effective_context_length <= 4096);

    // Unified profile: capacity from RAM pool.
    let uprof = HardwareProfile::parse(UNIFIED_JSON).expect("parse unified");
    uprof.validate().expect("validate unified");
    let mut ucfg = CalcConfig::default();
    let uspecs = uprof.apply(host, &mut ucfg);
    println!("UNIFIED ram={:.1} vram={:?} unified={} eff={}", uspecs.total_ram_gb, uspecs.gpu_vram_gb, uspecs.unified_memory, ucfg.efficiency);
    assert!(uspecs.unified_memory);

    // Embedded catalog: list + apply first embedded profile.
    let cat = catalog();
    println!("CATALOG profiles={} errors={}", cat.profiles.len(), cat.errors.len());
    for p in cat.profiles.iter().take(5) { println!("  EMBEDDED {} origin={}", p.profile.name, p.origin.label()); }
    assert!(!cat.profiles.is_empty());
    let first = &cat.profiles[0].profile;
    let mut c2 = CalcConfig::default();
    let s2 = first.apply(SystemSpecs::detect(), &mut c2);
    println!("CATALOG_APPLIED {} -> ram={:.1} cpu={}", first.name, s2.total_ram_gb, s2.cpu_name);
    println!("EXAMPLE3_OK profiles={}", cat.profiles.len());
}
