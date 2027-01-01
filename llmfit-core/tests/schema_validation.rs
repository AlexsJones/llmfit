use jsonschema::Validator;
use serde_json::Value;
use std::path::Path;

fn load_schema() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/schema.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse schema JSON: {e}"))
}

fn validate_file(schema: &Validator, rel_path: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);

    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let data: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()));

    let errors: Vec<String> = schema
        .iter_errors(&data)
        .take(30)
        .map(|e| format!("  [{}]  {}", e.instance_path(), e))
        .collect();

    assert!(
        errors.is_empty(),
        "{rel_path}: {} schema violation(s):\n{}",
        errors.len(),
        errors.join("\n")
    );

    let count = data.as_array().map(|a| a.len()).unwrap_or(0);
    println!("✓ {rel_path}  ({count} models)");
}

#[test]
fn hf_models_match_schema() {
    let schema_value = load_schema();
    let schema = jsonschema::validator_for(&schema_value)
        .expect("schema itself is invalid — check llmfit-core/data/schema.json");

    validate_file(&schema, "data/hf_models.json");
}

#[test]
fn hf_models_context_length_matches_u32_boundary() {
    let schema_value = load_schema();
    let schema = jsonschema::validator_for(&schema_value).expect("valid model schema");
    let mut data = serde_json::json!([{
        "name": "test/model",
        "provider": "test",
        "parameter_count": "1B",
        "min_ram_gb": 1,
        "recommended_ram_gb": 2,
        "quantization": "Q4_K_M",
        "context_length": u32::MAX,
        "use_case": "test"
    }]);
    assert!(schema.is_valid(&data), "u32::MAX should be valid");
    data[0]["context_length"] = serde_json::json!(u64::from(u32::MAX) + 1);
    assert!(!schema.is_valid(&data), "u32::MAX + 1 should be invalid");
}

#[test]
fn hf_models_keep_known_hybrid_attention_heads() {
    // Regression for the 2026-08-28 weekly scrape: a missed config.json fetch
    // nullified architecture fields, and "mamba" in the name then erased KV.
    // Weekly CI runs `hf_models_*`; keep this name so it gates the refresh PR.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/hf_models.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let data: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()));
    let models = data.as_array().expect("hf_models.json is an array");
    let required = [
        (
            "QwerkyAI/Qwerky-Optimized-Llama3.2-Mamba-0.2-3B-Instruct",
            24u64,
            8u64,
        ),
        // Backfilled from config.json after v1.1.19 cluster mode could not
        // check their tensor-parallel splits (gated 405B: public mirror config).
        ("meta-llama/Llama-3.1-405B", 128, 8),
        ("meta-llama/Llama-3.1-405B-Instruct", 128, 8),
        ("meta-llama/Llama-3.1-405B-FP8", 128, 8),
        ("MiniMaxAI/MiniMax-M1-80k", 64, 8),
    ];
    for (name, attn, kv) in required {
        let model = models
            .iter()
            .find(|m| m.get("name").and_then(|v| v.as_str()) == Some(name))
            .unwrap_or_else(|| panic!("missing {name} in embedded catalog"));
        assert_eq!(
            model.get("num_attention_heads").and_then(|v| v.as_u64()),
            Some(attn),
            "{name} lost num_attention_heads"
        );
        assert_eq!(
            model.get("num_key_value_heads").and_then(|v| v.as_u64()),
            Some(kv),
            "{name} lost num_key_value_heads"
        );
    }
}

#[test]
fn hf_models_backfilled_heads_make_cluster_tp_checks_real() {
    // v1.1.19 on a 3-node cluster: Llama-3.1-405B had null heads, so the TP=3
    // split was only "unverified". With real heads (128/8) it is refused, and
    // MiniMax-M1 keeps its MoE shape instead of being sized as dense.
    let db = llmfit_core::ModelDatabase::new();
    let find = |name: &str| {
        db.get_all_models()
            .iter()
            .find(|m| m.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    let llama = find("meta-llama/Llama-3.1-405B-Instruct");
    assert!(
        !llama.supports_tp(3),
        "128 heads / 8 KV heads cannot split 3 ways"
    );
    assert!(llama.supports_tp(2) && llama.supports_tp(4) && llama.supports_tp(8));
    assert_eq!(llama.context_length, 131072);

    let minimax = find("MiniMaxAI/MiniMax-M1-80k");
    assert!(minimax.is_moe, "MiniMax-M1 is a 32-expert MoE");
    assert_eq!(minimax.num_experts, Some(32));
    assert_eq!(minimax.active_experts, Some(2));
    assert_eq!(minimax.active_parameters, Some(45_900_000_000));
    assert_eq!(minimax.context_length, 1_000_000);
}

#[test]
fn hf_models_include_amazon_ergo() {
    // Amazon Ergo is one 1.1T / 55B MoE shipped as three checkpoints. The
    // primary repo's name does not say MXFP4; the label has to come from the
    // card or cluster planning sizes all three like a Q4 GGUF.
    let db = llmfit_core::ModelDatabase::embedded();
    let find = |name: &str| {
        db.get_all_models()
            .iter()
            .find(|m| m.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    let expected = [
        ("Amazon-FMR/Ergo", "MXFP4"),
        ("Amazon-FMR/Ergo-mxfp8", "MXFP8"),
        ("Amazon-FMR/Ergo-bf16", "BF16"),
    ];
    for (name, quant) in expected {
        let model = find(name);
        assert_eq!(model.provider, "Amazon");
        assert_eq!(model.parameter_count, "1105.6B");
        assert_eq!(model.parameters_raw, Some(1_105_550_933_760));
        assert!(model.is_moe);
        assert_eq!(model.num_experts, Some(256));
        assert_eq!(model.active_experts, Some(8));
        assert_eq!(model.active_parameters, Some(55_000_000_000));
        assert_eq!(model.context_length, 1_048_576);
        assert_eq!(model.quantization, quant);
        assert_eq!(model.num_hidden_layers, Some(64));
        assert_eq!(model.num_attention_heads, Some(64));
        assert_eq!(model.num_key_value_heads, Some(8));
        assert_eq!(model.head_dim, Some(128));
        assert_eq!(model.hidden_size, Some(8192));
        assert_eq!(model.moe_intermediate_size, Some(4096));
        assert_eq!(model.shared_expert_intermediate_size, Some(8192));
        assert_eq!(
            model.license.as_deref(),
            Some("amazon-ergo-open-weight-license")
        );
        assert!(model.is_prequantized(), "{name} is a published checkpoint");
        assert!(model.supports_tp(4) && model.supports_tp(8));
        // Sliding-window layers are attention with a 512-token cache, not
        // recurrent state. 16 global layers at 1M tokens are 64 GiB; the 48
        // local layers add 96 MiB.
        assert!(model.effective_attention_layout().is_none());
        assert_eq!(model.recurrent_state_estimate_gb(), 0.0);
        let kv = model.kv_cache_gb(1_048_576, llmfit_core::models::KvQuant::Fp16);
        assert!(
            (kv - (64.0 + 96.0 / 1024.0)).abs() < 1e-6,
            "{name} kv cache {kv}"
        );
        assert!(
            model
                .capabilities
                .contains(&llmfit_core::models::Capability::ToolUse)
        );
    }
}

#[test]
fn hf_models_schema_takes_the_weight_and_latent_attention_fields() {
    let schema_value = load_schema();
    let schema = jsonschema::validator_for(&schema_value).expect("valid model schema");
    let entry = |extra: serde_json::Value| {
        let mut data = serde_json::json!({
            "name": "test/model",
            "provider": "test",
            "parameter_count": "1B",
            "min_ram_gb": 1,
            "recommended_ram_gb": 2,
            "quantization": "Q4_K_M",
            "context_length": 4096,
            "use_case": "test"
        });
        for (key, value) in extra.as_object().expect("object") {
            data[key] = value.clone();
        }
        serde_json::json!([data])
    };
    // zai-org/GLM-5.3-Flash as the scraper records it.
    assert!(schema.is_valid(&entry(serde_json::json!({
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 0,
        "weight_dtypes": {"BF16": 6926096640u64, "F8_E4M3": 314396639232u64, "F32": 295518}
    }))));
    assert!(schema.is_valid(&entry(
        serde_json::json!({"ngram_table_params": 20_480_000_000u64})
    )));
    assert!(schema.is_valid(&entry(serde_json::json!({
        "kv_lora_rank": null, "qk_rope_head_dim": null, "weight_dtypes": null
    }))));
    for bad in [
        serde_json::json!({"kv_lora_rank": 0}),
        serde_json::json!({"ngram_table_params": 0}),
        serde_json::json!({"qk_rope_head_dim": -1}),
        serde_json::json!({"weight_dtypes": {}}),
        serde_json::json!({"weight_dtypes": {"Q4_K_M": 5}}),
        serde_json::json!({"weight_dtypes": {"BF16": 0}}),
        serde_json::json!({"weight_dtypes": {"BF16": "many"}}),
    ] {
        assert!(
            !schema.is_valid(&entry(bad.clone())),
            "{bad} should be invalid"
        );
    }
}

#[test]
fn hf_models_latent_attention_architectures_are_classified() {
    // Gates the weekly refresh (it runs `hf_models_*`): a new architecture
    // whose config states `kv_lora_rank`, or a new one under an MLA family
    // name, has to be classified before its catalog entries ship. Until then
    // its KV cache is sized as per-head K and V, 8 to 43 times high
    // for the families found so far.
    let catalog = llmfit_core::ModelDatabase::embedded();
    let unclassified =
        llmfit_core::models::unclassified_latent_architectures(catalog.get_all_models());
    assert!(
        unclassified.is_empty(),
        "classify these in llmfit-core/src/models.rs (LATENT_KV_WIDTH or REVIEWED_STANDARD_ATTENTION):\n{}",
        unclassified
            .iter()
            .map(|(arch, why)| format!("  {arch}: {why}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn schema_accepts_the_uncensored_flag() {
    let schema = jsonschema::validator_for(&load_schema()).expect("valid model schema");
    let data = serde_json::json!([{
        "name": "test/model",
        "provider": "test",
        "parameter_count": "1B",
        "min_ram_gb": 1,
        "recommended_ram_gb": 2,
        "quantization": "Q4_K_M",
        "context_length": 4096,
        "use_case": "test",
        "uncensored": true
    }]);
    assert!(schema.is_valid(&data));
}
