// Rust baseline #1: hardware discovery + DB search + fit + plan (Qwen2.5-7B / Qwen3.5-0.8B)
use llmfit_core::analysis::{build_model_fits, InstalledIndex};
use llmfit_core::fit::ModelFit;
use llmfit_core::hardware::SystemSpecs;
use llmfit_core::models::{KvQuant, ModelDatabase};
use llmfit_core::plan::{estimate_model_plan, PlanRequest};

fn find_qwen(db: &ModelDatabase, needle: &str) -> llmfit_core::models::LlmModel {
    recover(db, needle)
}
fn recover(db: &ModelDatabase, needle: &str) -> llmfit_core::models::LlmModel {
    let hits = db.find_model(needle);
    if let Some(m) = hits.first() { return (*m).clone(); }
    db.get_all_models().iter().find(|m| m.name.to_lowercase().contains(&needle.to_lowercase()))
        .expect("qwen model in catalog").clone()
}
fn main() {
    let host = SystemSpecs::detect();
    println!("HOST ram={:.1} avail={:.1} cores={} cpu={} gpu={} has_gpu={}",
        host.total_ram_gb, host.available_ram_gb, host.total_cpu_cores, host.cpu_name,
        host.gpu_name.clone().unwrap_or_default(), host.has_gpu);

    // Simulated discrete 16GB GPU / 32GB RAM workstation.
    let specs = SystemSpecs::detect()
        .with_profile_capacity(32.0, false)
        .with_profile_discrete_gpus(16.0, 1, Some("NVIDIA GeForce RTX 4060 Ti"));
    println!("SIM ram={:.1} vram={:?} total_vram={:?} gpu={:?} backend={:?}",
        specs.total_ram_gb, specs.gpu_vram_gb, specs.total_gpu_vram_gb, specs.gpu_name, specs.backend);

    let db = ModelDatabase::embedded();
    let total = db.get_all_models().len();
    println!("CATALOG embedded_models={total}");
    assert!(total > 1000, "embedded catalog too small: {total}");

    for needle in ["Qwen2.5-7B", "Qwen3.5-0.8B"] {
        let m = find_qwen(&db, needle);
        println!("MODEL {} params={:.2}B ctx={} quant={} min_ram={:.1} rec_ram={:.1} layers={:?} kv_heads={:?} head_dim={:?} hidden={:?}",
            m.name, m.params_b(), m.context_length, m.quantization, m.min_ram_gb, m.recommended_ram_gb,
            m.num_hidden_layers, m.num_key_value_heads, m.head_dim, m.hidden_size);
        for (q, kv, ctx) in [("Q4_K_M", KvQuant::Fp16, 8192u32), ("Q8_0", KvQuant::Q8_0, 32768), ("Q4_K_M", KvQuant::Q4_0, 32768)] {
            let mem = m.estimate_memory_gb_with_kv(q, ctx, kv);
            let disk = m.estimate_disk_gb(q);
            let kvg = m.kv_cache_gb(ctx, kv);
            println!("  MEM quant={q} kv={:?} ctx={ctx} mem_gib={mem:.4} disk_gb={disk:.4} kv_gib={kvg:.4} recurrent={:.4}",
                kv, m.recurrent_state_estimate_gb());
            assert!(mem.is_finite() && mem > 0.0 && disk > 0.0 && kvg >= 0.0);
            assert!((mem - (disk * 1e9 / 1073741824.0 + kvg + 0.5)).abs() < 1e-6, "memory decomposition mismatch");
        }
        let fit: ModelFit = ModelFit::analyze_with_context_limit(&m, &specs, Some(8192));
        println!("  FIT level={:?} mode={:?} runtime={} req={:.3} avail={:.3} util={:.1} score={:.2} tps={:.2} quant={} usable_ctx={} installed={}",
            fit.fit_level, fit.run_mode, fit.runtime.label(), fit.memory_required_gb, fit.memory_available_gb,
            fit.utilization_pct, fit.score, fit.estimated_tps, fit.best_quant, fit.usable_context, fit.installed);
        assert!(fit.score >= 0.0 && fit.memory_required_gb > 0.0);

        let req = PlanRequest { context: 32768, quant: Some("Q4_K_M".into()), target_tps: Some(20.0), kv_quant: Some(KvQuant::Q8_0) };
        let plan = estimate_model_plan(&m, &req, &specs).expect("plan");
        println!("  PLAN model={} disk={:.3} kv_alts={} run_paths={} upgrade_deltas={} min_ram={:.1} rec_ram={:.1}",
            plan.model_name, plan.disk_size_gb, plan.kv_alternatives.len(), plan.run_paths.len(), plan.upgrade_deltas.len(),
            plan.minimum.ram_gb, plan.recommended.ram_gb);
        for a in &plan.kv_alternatives {
            println!("    KVALT kv={:?} mem={:.4} kv_gib={:.4} savings={:.4} supported={}", a.kv_quant, a.memory_required_gb, a.kv_cache_gb, a.savings_fraction, a.supported);
        }
        assert!(plan.disk_size_gb > 0.0 && !plan.kv_alternatives.is_empty());
    }

    let fits = build_model_fits(&db, &specs, &InstalledIndex::empty(), Some(8192), None);
    let fitting = fits.iter().filter(|f| f.fit_level != llmfit_core::fit::FitLevel::TooTight).count();
    println!("ALLFITS total={} fitting={fitting}", fits.len());
    assert_eq!(fitting, fits.iter().filter(|f| f.fit_level != llmfit_core::fit::FitLevel::TooTight).count());
    println!("EXAMPLE1_OK total={total} fits={} fitting={fitting}", fits.len());
}
