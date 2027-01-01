// Rust baseline #2: full-catalog fits + storage sizing + concurrency ladder + instances
use llmfit_core::analysis::{build_model_fits, InstalledIndex};
use llmfit_core::concurrency::{estimate_concurrency, estimate_fit_concurrency, estimate_fit_instances};
use llmfit_core::hardware::SystemSpecs;
use llmfit_core::models::{KvQuant, ModelDatabase};
use llmfit_core::fit::RunMode;
use llmfit_core::storage::{estimate_storage, ScratchPolicy, StorageRequest, StorageSelection};

fn qwen(db: &ModelDatabase, needle: &str) -> llmfit_core::models::LlmModel {
    if let Some(m) = db.find_model(needle).first() { return (**m).clone(); }
    db.get_all_models().iter().find(|m| m.name.to_lowercase().contains(&needle.to_lowercase())).expect(needle).clone()
}
fn main() {
    let specs = SystemSpecs::detect()
        .with_profile_capacity(64.0, false)
        .with_profile_discrete_gpus(24.0, 2, Some("NVIDIA GeForce RTX 4090"));
    let db = ModelDatabase::embedded();
    let fits = build_model_fits(&db, &specs, &InstalledIndex::empty(), Some(8192), None);
    println!("FITS total={} fitting={}", fits.len(), fits.iter().filter(|f| f.fit_level != llmfit_core::fit::FitLevel::TooTight).count());

    for sel in [StorageSelection::Score, StorageSelection::Largest] {
        for (keep, scratch, headroom, perfect) in [(3usize, ScratchPolicy::Auto, 15u8, false), (5, ScratchPolicy::Fixed(10.0), 20, true)] {
            let req = StorageRequest { keep, selection: sel, os_reserve_gb: 100.0, scratch, headroom_percent: headroom, perfect };
            let est = estimate_storage(fits.clone(), &req).expect("storage");
            println!("STORAGE sel={sel:?} keep={keep} perfect={perfect} eligible={} selected={} library={:.3} scratch={:.3} need={:.3} target={:.3} min_ssd={:?} sugg_ssd={:?} warnings={}",
                est.eligible_count, est.selected_count, est.library_gb, est.download_scratch_gb, est.need_gb, est.target_capacity_gb, est.minimum_ssd_gb, est.suggested_ssd_gb, est.warnings.len());
            for m in &est.models { println!("  LIB {} quant={} disk={:.3} score={:.1} fit={:?}", m.name, m.best_quant, m.disk_size_gb, m.score, m.fit_level); }
            assert!(est.need_gb >= est.library_gb && est.target_capacity_gb >= est.need_gb);
            let expect_scratch = match scratch { ScratchPolicy::Auto => est.models.iter().map(|m| m.disk_size_gb).fold(0.0, f64::max), ScratchPolicy::Fixed(g) => if est.models.is_empty() {0.0} else {g} };
            assert!((est.download_scratch_gb - expect_scratch).abs() < 1e-9);
        }
    }

    let m = qwen(&db, "Qwen2.5-7B");
    let pool = specs.total_gpu_vram_gb.unwrap_or(24.0);
    let conc = estimate_concurrency(&m, pool, "Q4_K_M", KvQuant::Fp16, &[4096, 8192, 32768, 262144], RunMode::Gpu, Some(32768));
    println!("CONC pool={:.2} weights={:.4} kv_budget={:.4} recurrent={:.4} native={}", conc.pool_gb, conc.weights_resident_gb, conc.kv_budget_gb, conc.per_session_recurrent_gb, conc.native_context);
    for s in &conc.ladder {
        println!("  SLOT req={} eff={} clamped={} per_kv={:.4} sessions={}", s.requested_context, s.effective_context, s.clamped, s.per_session_kv_gb, s.max_sessions);
        assert_eq!(s.effective_context, s.requested_context.min(32768).min(m.context_length));
        assert_eq!(s.clamped, s.requested_context > s.effective_context);
    }
    let fit = fits.iter().find(|f| f.model.name == m.name).cloned().expect("fit");
    let fc = estimate_fit_concurrency(&fit, &specs, "Q4_K_M", KvQuant::Q8_0, &[8192, 32768], Some(32768));
    println!("FITCONC pool={:.2} weights={:.4} kv_budget={:.4} slots={}", fc.pool_gb, fc.weights_resident_gb, fc.kv_budget_gb, fc.ladder.len());
    for s in &fc.ladder { println!("  FSLOT req={} eff={} per_kv={:.4} sessions={}", s.requested_context, s.effective_context, s.per_session_kv_gb, s.max_sessions); }

    for desc in ["Qwen2.5-7B", "Qwen3.5-0.8B"] {
        let mm = qwen(&db, desc);
        let inst = estimate_fit_instances(&mm, &specs, &["Q8_0".into(), "Q4_K_M".into(), "Q2_K".into()], KvQuant::Q8_0, 131072, Some(32768));
        println!("INST {} req={} eff={} clamped={} native={} pools={:?} fallback={} rows={}", mm.name, inst.requested_context, inst.effective_context, inst.clamped, inst.native_context, inst.pools_gb, inst.pooled_fallback, inst.rows.len());
        for r in &inst.rows { println!("  ROW quant={} per_instance={:.4} instances={} pooled={} leftover={:.3} per_pool={:?}", r.quant, r.per_instance_gb, r.instances, r.pooled, r.left_over_gb, r.per_pool); assert!(r.per_instance_gb > 0.0); }
    }
    println!("EXAMPLE2_OK");
}
