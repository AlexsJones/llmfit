use assert_cmd::Command;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn run_json_command(args: &[&str]) -> Value {
    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .env_remove("LLAMA_CPP_PATH")
        .args(args)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    serde_json::from_slice(&output).expect("command did not emit valid JSON")
}

fn run_json_failure(args: &[&str]) -> (i32, Value) {
    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(args)
        .output()
        .expect("failed to run llmfit");

    let code = output
        .status
        .code()
        .expect("process was terminated by a signal");
    let json = serde_json::from_slice(&output.stdout).expect("command did not emit valid JSON");
    (code, json)
}

fn models_array(json: &Value) -> &[Value] {
    json.get("models")
        .and_then(Value::as_array)
        .expect("JSON output missing models array")
}

fn unique_temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("llmfit-{name}-{}-{nanos}", std::process::id()))
}

fn create_fake_llama_cpp_bin_dir(name: &str) -> PathBuf {
    let dir = unique_temp_dir(name);
    fs::create_dir_all(&dir).expect("failed to create fake llama.cpp bin dir");
    for binary in ["llama-cli", "llama-server"] {
        let path = dir.join(binary);
        fs::write(&path, "#!/bin/sh\nexit 0\n").expect("failed to write fake llama.cpp binary");
        make_executable(&path);
    }
    dir
}

fn make_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mut permissions = fs::metadata(path)
            .expect("failed to stat fake llama.cpp binary")
            .permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions)
            .expect("failed to mark fake llama.cpp binary executable");
    }

    #[cfg(not(unix))]
    let _ = path;
}

#[test]
fn help_includes_project_description() {
    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .arg("--help")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let text = String::from_utf8(output).expect("--help output was not UTF-8");
    assert!(text.contains("Right-size LLM models to your system's hardware"));
}

#[test]
fn version_matches_package_version() {
    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .arg("--version")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let text = String::from_utf8(output).expect("--version output was not UTF-8");
    assert!(text.contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn plan_autoround_disk_size_uses_all_eight_bit_weights() {
    let plan = run_json_command(&[
        "plan",
        "Minachist/Qwen3.6-35B-A3B-INT8-AutoRound",
        "--context",
        "8192",
        "--json",
    ]);
    assert_eq!(plan["quantization"], "AutoRound-8bit");
    let disk = plan["disk_size_gb"].as_f64().expect("numeric disk size");
    assert!((disk - 34.1311488).abs() < 1e-9);
}

#[test]
fn plan_disk_size_matches_fit_at_the_same_quant() {
    let info = run_json_command(&[
        "--no-dashboard",
        "info",
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--json",
    ]);
    let model = &models_array(&info)[0];
    let quant = model["best_quant"].as_str().expect("selected quant");
    let plan = run_json_command(&[
        "--no-dashboard",
        "plan",
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "--context",
        "8192",
        "--quant",
        quant,
        "--json",
    ]);
    let disk = plan["disk_size_gb"].as_f64().expect("numeric disk size");
    let fit_disk = model["disk_size_gb"].as_f64().expect("fit disk size");
    assert!(
        (disk - fit_disk).abs() <= 0.005,
        "fit JSON rounds to two decimals"
    );
    assert_eq!(plan["quantization"], quant);

    let output = Command::cargo_bin("llmfit")
        .expect("binary")
        .args([
            "--no-dashboard",
            "plan",
            "Qwen/Qwen2.5-Coder-0.5B-Instruct",
            "--context",
            "8192",
            "--quant",
            quant,
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    assert!(
        String::from_utf8(output)
            .expect("text")
            .contains("Disk (est):")
    );
}

#[test]
fn system_json_has_expected_shape() {
    let json = run_json_command(&["--no-dashboard", "--json", "system"]);
    let system = json
        .get("system")
        .and_then(Value::as_object)
        .expect("system key missing or not an object");

    assert!(system.contains_key("available_ram_gb"));
    assert!(system.contains_key("cpu_cores"));
    assert!(system.contains_key("backend"));
}

/// `system --json` reports the same `system` object as the other JSON outputs,
/// free VRAM and memory bandwidth included. `--memory` gives a machine without
/// a GPU one entry, so the per-GPU keys are checked everywhere.
#[test]
fn system_json_reports_free_vram_and_memory_bandwidth() {
    let json = run_json_command(&["--no-dashboard", "--json", "--memory", "8G", "system"]);
    let system = &json["system"];

    assert!(
        system.get("gpu_available_gb").is_some(),
        "gpu_available_gb missing: {system}"
    );
    let gpus = system["gpus"].as_array().expect("gpus is not an array");
    assert!(!gpus.is_empty(), "no GPU entry under --memory 8G: {system}");
    for gpu in gpus {
        for field in ["free_vram_gb", "memory_bandwidth_gbps"] {
            assert!(gpu.get(field).is_some(), "{field} missing: {gpu}");
        }
    }
}

fn system_gb(args: &[&str], field: &str) -> Option<f64> {
    let mut full = vec!["--no-dashboard", "--json"];
    full.extend_from_slice(args);
    full.push("system");
    run_json_command(&full)
        .get("system")
        .and_then(|system| system.get(field))
        .and_then(Value::as_f64)
}

#[test]
fn ram_percent_scales_detected_ram() {
    let detected = system_gb(&[], "total_ram_gb").expect("total_ram_gb missing");
    let limited =
        system_gb(&["--ram-percent", "50"], "total_ram_gb").expect("total_ram_gb missing");
    assert!(
        (limited - detected / 2.0).abs() < 0.01,
        "50% of {detected} GB should be {}, got {limited}",
        detected / 2.0
    );
}

#[test]
fn global_sizing_flags_are_accepted_after_the_subcommand() {
    for flags in [
        vec!["--ram", "8G"],
        vec!["--ram-percent", "50"],
        vec!["--memory", "8G"],
        vec!["--cpu-cores", "2"],
        vec!["--max-context", "4096"],
        vec!["--profile", "nvidia-rtx-4090"],
    ] {
        let mut before = vec!["--no-dashboard", "--json"];
        before.extend_from_slice(&flags);
        before.push("system");
        let mut after = vec!["--no-dashboard", "--json", "system"];
        after.extend_from_slice(&flags);
        // Free RAM and free VRAM move between two runs; everything else must match.
        let system = |args: &[&str]| {
            let mut system = run_json_command(args)["system"].clone();
            for gpu in system["gpus"].as_array_mut().expect("gpus is an array") {
                gpu.as_object_mut()
                    .expect("gpu is an object")
                    .remove("free_vram_gb");
            }
            let object = system.as_object_mut().expect("system is an object");
            object.remove("available_ram_gb");
            object.remove("gpu_available_gb");
            system
        };
        assert_eq!(
            system(&before),
            system(&after),
            "{flags:?} must mean the same before and after the subcommand"
        );
    }
}

#[test]
fn conflicting_sizing_flags_are_refused_across_the_subcommand() {
    for (before, after) in [
        (["--memory", "8G"], ["--memory-percent", "50"]),
        (["--ram", "8G"], ["--ram-percent", "50"]),
        (["--profile", "nvidia-rtx-4090"], ["--ram", "8G"]),
        (["--ram", "8G"], ["--profile", "nvidia-rtx-4090"]),
    ] {
        let mut args = vec!["--no-dashboard", "--json"];
        args.extend_from_slice(&before);
        args.push("system");
        args.extend_from_slice(&after);
        let out = Command::cargo_bin("llmfit")
            .expect("llmfit binary")
            .args(&args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(2), "{args:?} must be refused");
    }
}

#[test]
fn memory_percent_scales_detected_vram_or_explains_why_it_cannot() {
    match system_gb(&[], "gpu_vram_gb") {
        Some(detected) => {
            let limited =
                system_gb(&["--memory-percent", "50"], "gpu_vram_gb").expect("gpu_vram_gb missing");
            assert!((limited - detected / 2.0).abs() < 0.01);
        }
        None => {
            let output = Command::cargo_bin("llmfit")
                .expect("failed to locate llmfit test binary")
                .args([
                    "--no-dashboard",
                    "--json",
                    "--memory-percent",
                    "50",
                    "system",
                ])
                .assert()
                .failure()
                .get_output()
                .stderr
                .clone();
            let stderr = String::from_utf8(output).expect("error output was not UTF-8");
            assert!(stderr.contains("--memory-percent requires detected GPU VRAM"));
        }
    }
}

#[test]
fn percent_flags_reject_out_of_range_values_and_absolute_counterparts() {
    for args in [
        vec!["--memory-percent", "0"],
        vec!["--memory-percent", "100.5"],
        vec!["--ram-percent=-10"],
        vec!["--ram-percent", "abc"],
        vec!["--memory", "12G", "--memory-percent", "90"],
        vec!["--ram", "64G", "--ram-percent", "80"],
    ] {
        Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .arg("--no-dashboard")
            .args(&args)
            .args(["--json", "system"])
            .assert()
            .failure();
    }
}

#[test]
fn download_budget_rejects_non_finite_and_non_positive_values() {
    // NaN and negative budgets used to reach quant selection, which cast them
    // to a 0-byte budget and downloaded the smallest file; inf allowed any size.
    for budget in ["nan", "inf", "-inf", "-8", "0", "abc"] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args(["--no-dashboard", "download", "some/repo", "--list"])
            .arg(format!("--budget={budget}"))
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(2), "budget {budget}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("for '--budget <GB>'"),
            "budget {budget}: {stderr}"
        );
    }
}

#[test]
fn size_flags_reject_unparseable_values() {
    for args in [
        vec!["--memory", "24G."],
        vec!["--memory", "1e3G"],
        vec!["--ram", "64x"],
        vec!["--ram", ""],
    ] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .arg("--no-dashboard")
            .args(&args)
            .args(["--json", "system"])
            .assert()
            .failure()
            .get_output()
            .stderr
            .clone();
        let stderr = String::from_utf8(output).expect("error output was not UTF-8");
        assert!(
            stderr.contains("expected a size like 32G"),
            "{args:?}: unexpected stderr {stderr}"
        );
    }
}

#[test]
fn llama_cpp_path_flag_rejects_missing_directory() {
    let missing = unique_temp_dir("missing-llama-cpp-path");
    let missing_str = missing.to_str().expect("temp dir path was not UTF-8");

    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args([
            "--no-dashboard",
            "--llama-cpp-path",
            missing_str,
            "--json",
            "system",
        ])
        .assert()
        .failure()
        .get_output()
        .stderr
        .clone();
    let stderr = String::from_utf8(output).expect("error output was not UTF-8");
    assert_eq!(
        stderr.trim(),
        format!(
            "Error: --llama-cpp-path '{}' does not exist or is not a directory.",
            missing.display()
        )
    );
}

#[test]
fn list_json_returns_non_empty_catalog() {
    let json = run_json_command(&["--no-dashboard", "--json", "list"]);
    let models = json
        .as_array()
        .expect("list --json output should be an array");

    assert!(!models.is_empty(), "model catalog should not be empty");
    let first = models[0]
        .as_object()
        .expect("first model entry should be a JSON object");
    assert!(first.contains_key("name"));
    assert!(first.contains_key("provider"));
}

#[test]
fn search_json_returns_matching_models() {
    let json = run_json_command(&["--no-dashboard", "--json", "search", "qwen"]);
    let models = json
        .as_array()
        .expect("search --json output should be an array");

    assert!(!models.is_empty(), "qwen should match catalog models");
    assert!(models.iter().all(|model| {
        model
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| name.to_lowercase().contains("qwen"))
            || model
                .get("provider")
                .and_then(Value::as_str)
                .is_some_and(|provider| provider.to_lowercase().contains("qwen"))
    }));
}

#[test]
fn search_json_matches_every_word_of_a_multi_word_query() {
    let json = run_json_command(&["--no-dashboard", "--json", "search", "llama 8b"]);
    let models = json
        .as_array()
        .expect("search --json output should be an array");

    assert!(!models.is_empty(), "llama 8b should match catalog models");
    assert!(models.iter().all(|model| {
        ["llama", "8b"].iter().all(|word| {
            ["name", "provider", "parameter_count"].iter().any(|field| {
                model
                    .get(*field)
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.to_lowercase().contains(word))
            })
        })
    }));
}

#[test]
fn search_json_without_local_matches_returns_empty_array() {
    let json = run_json_command(&["--no-dashboard", "--json", "search", "does-not-exist-xyz"]);

    assert_eq!(json, Value::Array(Vec::new()));
}

#[test]
fn fit_json_obeys_limit_and_contains_models_field() {
    let json = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
        "fit",
        "--limit",
        "3",
    ]);

    let models = json
        .get("models")
        .and_then(Value::as_array)
        .expect("fit --json output missing models array");

    assert!(models.len() <= 3, "fit output exceeded requested limit");

    if let Some(first) = models.first() {
        let first = first
            .as_object()
            .expect("fit model entry should be a JSON object");
        assert!(first.contains_key("fit_level"));
        assert!(first.contains_key("run_mode"));
        assert!(first.contains_key("score"));
    }
}

#[test]
fn fit_provider_filter_accepts_commas_case_insensitively_and_matches_gguf_sources() {
    let json = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
        "fit",
        "--providers",
        "not-a-provider,BaRtOwSkI",
        "--limit",
        "3",
    ]);
    let models = models_array(&json);

    assert!(
        !models.is_empty(),
        "GGUF-source provider should match models"
    );
    assert!(
        models.len() <= 3,
        "provider filter should apply before the limit"
    );
    assert!(models.iter().all(|model| {
        model
            .get("provider")
            .and_then(Value::as_str)
            .is_some_and(|provider| !provider.eq_ignore_ascii_case("bartowski"))
    }));
}

#[test]
fn recommend_capability_filter_does_not_ignore_unknown_or_tts() {
    let tts_json = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
        "recommend",
        "--capability",
        "tts",
        "-n",
        "5",
    ]);
    assert!(models_array(&tts_json).iter().all(|model| {
        model
            .get("capability_ids")
            .and_then(Value::as_array)
            .is_some_and(|caps| caps.iter().any(|cap| cap.as_str() == Some("tts")))
    }));

    let unknown_json = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
        "recommend",
        "--capability",
        "not_a_capability",
        "-n",
        "5",
    ]);
    assert!(
        models_array(&unknown_json).is_empty(),
        "unknown capability should not match every model"
    );
}

#[test]
fn recommend_rejects_unknown_filter_values() {
    for (flag, value) in [
        ("--use-case", "not_a_use_case"),
        ("--min-fit", "not_a_fit"),
        ("--runtime", "not_a_runtime"),
    ] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args([
                "--no-dashboard",
                "--memory",
                "8G",
                "--ram",
                "16G",
                "--cpu-cores",
                "4",
                "recommend",
                flag,
                value,
            ])
            .output()
            .expect("failed to run llmfit");

        assert_eq!(output.status.code(), Some(1), "{flag} {value} should fail");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!("Unknown {flag} '{value}'")),
            "unexpected stderr for {flag}: {stderr}"
        );
    }
}

#[test]
fn fit_json_returns_empty_models_when_no_perfect_matches() {
    let json = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--memory",
        "1M",
        "--ram",
        "1M",
        "--cpu-cores",
        "1",
        "fit",
        "--perfect",
    ]);

    let models = json
        .get("models")
        .and_then(Value::as_array)
        .expect("fit --json output missing models array");

    assert!(
        models.is_empty(),
        "expected no perfect matches on extremely constrained hardware"
    );
}

#[test]
fn fit_show_incompatible_includes_non_runnable_models() {
    let mut args = vec![
        "--no-dashboard",
        "--json",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
        "fit",
    ];
    let default = run_json_command(&args);
    args.push("--show-incompatible");
    let expanded = run_json_command(&args);
    let db = llmfit_core::models::ModelDatabase::new();
    let specialized = db
        .get_all_models()
        .iter()
        .find(|model| model.requires_specialized_runtime() && !model.is_sanitization_demoted())
        .expect("catalog should contain a specialized-runtime model");
    assert!(
        models_array(&default)
            .iter()
            .all(|model| model["name"] != specialized.name)
    );
    let row = models_array(&expanded)
        .iter()
        .find(|model| model["name"] == specialized.name)
        .expect("--show-incompatible should expose the hidden specialized-runtime model");
    assert_eq!(row["runnable"], false);
    assert_eq!(row["runtime"], "unsupported");
    assert_eq!(row["estimated_tps"], 0.0);
    assert_eq!(row["estimate_confidence"], "unsupported");
    assert_eq!(row["usable_context"], 0);
    assert!(row["measured_tps"].is_null());
    assert!(row["verify_command"].is_null());
    for model in models_array(&default) {
        let same = models_array(&expanded)
            .iter()
            .find(|row| row["name"] == model["name"]);
        let same = same.expect("compatible model should remain in the expanded output");
        // Live RAM bandwidth is measured separately by each invocation, so
        // throughput and score need not be bit-for-bit equal.
        for key in [
            "fit_level",
            "runtime",
            "best_quant",
            "memory_required_gb",
            "memory_available_gb",
            "runnable",
        ] {
            assert_eq!(same[key], model[key], "compatible model's {key} changed");
        }
    }
    assert!(models_array(&expanded).iter().all(|row| {
        !db.get_all_models()
            .iter()
            .any(|model| model.name == row["name"] && model.is_sanitization_demoted())
    }));
    args.push("--perfect");
    let perfect = run_json_command(&args);
    assert!(
        models_array(&perfect)
            .iter()
            .all(|row| row["runnable"] == true)
    );
}

#[test]
fn fit_show_incompatible_labels_table_and_csv_rows() {
    let db = llmfit_core::models::ModelDatabase::new();
    let model = db
        .get_all_models()
        .iter()
        .find(|model| model.requires_specialized_runtime() && !model.is_sanitization_demoted())
        .expect("catalog should contain a specialized-runtime model");
    let args = [
        "--no-dashboard",
        "fit",
        "--show-incompatible",
        "--providers",
        model.provider.as_str(),
    ];
    let table = Command::cargo_bin("llmfit")
        .expect("binary")
        .args(args)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(table).expect("UTF-8 table");
    assert!(text.contains("backend-incompatible (non-runnable)"));
    assert!(
        text.lines()
            .any(|line| line.contains(&model.name) && line.contains("Non-runnable"))
    );

    let output = Command::cargo_bin("llmfit")
        .expect("binary")
        .args(args)
        .arg("--csv")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let mut reader = csv::Reader::from_reader(output.as_slice());
    let headers = reader.headers().expect("CSV headers").clone();
    let column = |name| {
        headers
            .iter()
            .position(|header| header == name)
            .expect("CSV column")
    };
    let row = reader
        .records()
        .map(|record| record.expect("CSV row"))
        .find(|row| row.get(column("name")) == Some(model.name.as_str()))
        .expect("incompatible CSV row");
    assert_eq!(row.get(column("runnable")), Some("false"));
    assert_eq!(row.get(column("runtime")), Some("unsupported"));
    assert_eq!(row.get(column("estimated_tps")), Some("0.0"));
}

#[test]
fn cpu_cores_parser_rejects_zero() {
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["--cpu-cores", "0", "--json", "system"])
        .assert()
        .failure();
}

#[test]
fn info_json_model_not_found_is_structured_and_fails() {
    let (code, json) =
        run_json_failure(&["--no-dashboard", "--json", "info", "does-not-exist-xyz"]);

    assert_eq!(code, 1);
    assert_eq!(json["error"]["kind"], "model_not_found");
    assert_eq!(
        json["error"]["message"],
        "No model found matching 'does-not-exist-xyz'"
    );
}

#[test]
fn diff_named_models_ignore_the_fit_filter() {
    // A 405B model is Too Tight on 8 GB, which the default `--fit runnable`
    // excludes; naming it must still compare it. A model that cannot run
    // never heads the diff (the baseline column), whichever order the models
    // are named in.
    for (a, b) in [
        ("meta-llama/Llama-3.1-405B", "Qwen/Qwen2.5-0.5B"),
        ("Qwen/Qwen2.5-0.5B", "meta-llama/Llama-3.1-405B"),
    ] {
        let json = run_json_command(&["--no-dashboard", "--memory", "8G", "--json", "diff", a, b]);

        let models = json["models"].as_array().expect("models missing");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["model"]["name"], "Qwen/Qwen2.5-0.5B");
        assert_ne!(models[0]["fit_level"], "TooTight");
        assert_eq!(models[1]["model"]["name"], "meta-llama/Llama-3.1-405B");
        assert_eq!(models[1]["fit_level"], "TooTight");
    }
}

#[test]
fn plan_concurrency_claim_json_errors_are_structured_and_fail() {
    for (args, kind) in [
        (
            vec!["plan", "does-not-exist-xyz", "--context", "4096"],
            "model_not_found",
        ),
        (vec!["concurrency", "does-not-exist-xyz"], "model_not_found"),
        (vec!["claim", "does-not-exist-xyz"], "model_not_found"),
        (vec!["concurrency", "qwen"], "invalid_selector"),
        (
            vec![
                "plan",
                "Qwen/Qwen2.5-0.5B",
                "--context",
                "4096",
                "--kv-quant",
                "nope",
            ],
            "plan",
        ),
    ] {
        let mut full = vec!["--no-dashboard", "--json"];
        full.extend(&args);
        let (code, json) = run_json_failure(&full);

        assert_eq!(code, 1, "{args:?}");
        assert_eq!(json["error"]["kind"], kind, "{args:?}");
        assert!(json["error"]["message"].is_string(), "{args:?}");
    }
}

#[test]
fn diff_json_model_not_found_is_structured_and_fails() {
    let (code, json) = run_json_failure(&[
        "--no-dashboard",
        "--json",
        "diff",
        "does-not-exist-xyz",
        "also-not-real",
    ]);

    assert_eq!(code, 1);
    assert_eq!(json["error"]["kind"], "model_not_found");
    assert_eq!(
        json["error"]["message"],
        "No model found matching 'does-not-exist-xyz'"
    );
}
#[test]
fn llama_cpp_path_flag_makes_provider_available() {
    let dir = create_fake_llama_cpp_bin_dir("llama-cpp-path");
    let dir_str = dir.to_str().expect("temp dir path was not UTF-8");

    let json = run_json_command(&[
        "--no-dashboard",
        "--llama-cpp-path",
        dir_str,
        "--json",
        "system",
    ]);
    let llama_cpp = json
        .pointer("/providers/llama.cpp")
        .and_then(Value::as_object)
        .expect("llama.cpp provider status missing");

    assert_eq!(
        llama_cpp.get("available").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        llama_cpp.get("llama_cli_path").and_then(Value::as_str),
        Some(
            dir.join("llama-cli")
                .to_str()
                .expect("binary path was not UTF-8")
        )
    );
    assert_eq!(
        llama_cpp.get("llama_server_path").and_then(Value::as_str),
        Some(
            dir.join("llama-server")
                .to_str()
                .expect("binary path was not UTF-8")
        )
    );

    let _ = fs::remove_dir_all(dir);
}
#[test]
fn llama_cpp_path_flag_overrides_env_var() {
    let env_dir = create_fake_llama_cpp_bin_dir("llama-cpp-env");
    let flag_dir = create_fake_llama_cpp_bin_dir("llama-cpp-flag");
    let flag_dir_str = flag_dir.to_str().expect("temp dir path was not UTF-8");

    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .env("LLAMA_CPP_PATH", &env_dir)
        .args([
            "--no-dashboard",
            "--llama-cpp-path",
            flag_dir_str,
            "--json",
            "system",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let json: Value = serde_json::from_slice(&output).expect("command did not emit valid JSON");
    let llama_cpp = json
        .pointer("/providers/llama.cpp")
        .and_then(Value::as_object)
        .expect("llama.cpp provider status missing");

    assert_eq!(
        llama_cpp.get("llama_cli_path").and_then(Value::as_str),
        Some(
            flag_dir
                .join("llama-cli")
                .to_str()
                .expect("binary path was not UTF-8")
        )
    );

    let _ = fs::remove_dir_all(env_dir);
    let _ = fs::remove_dir_all(flag_dir);
}
#[test]
fn llama_cpp_path_flag_works_with_help() {
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["--llama-cpp-path", "/tmp/x", "--help"])
        .assert()
        .success();
}

#[test]
fn concurrency_users_parser_rejects_zero() {
    // Regression for PR #999 review: --users must be rejected at the CLI
    // boundary when zero, not treated as a target that any context satisfies.
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["concurrency", "llama-3.1-8b", "--users", "0"])
        .assert()
        .failure();
}

#[test]
fn concurrency_context_parser_rejects_zero() {
    // Regression for PR #999 review: --context must be rejected at the CLI
    // boundary when zero, not emitted as a zero-context ladder row.
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["concurrency", "llama-3.1-8b", "--context", "0"])
        .assert()
        .failure();
}

#[test]
fn concurrency_rejects_unrecognized_quant() {
    // Greptile P1: an unknown or mis-cased --quant must be rejected, not sized
    // silently as Q4 with the requested label echoed back.
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["concurrency", "any-model", "--quant", "q8_0"])
        .assert()
        .failure();
}

#[test]
fn concurrency_honors_global_context_cap() {
    // Greptile P1: --max-context must clamp the concurrency ladder, not only the
    // preliminary fit analysis.
    let v = run_json_command(&[
        "--memory",
        "24",
        "--max-context",
        "8192",
        "concurrency",
        "Qwen/Qwen3-8B",
        "--json",
    ]);
    let ladder = v["estimate"]["ladder"]
        .as_array()
        .expect("JSON output missing estimate.ladder");
    assert!(!ladder.is_empty());
    for slot in ladder {
        let eff = slot["effective_context"]
            .as_u64()
            .expect("effective_context");
        assert!(
            eff <= 8192,
            "ladder reports context {eff} above the 8192 cap"
        );
    }
    // Requested values are preserved and over-cap rungs are marked clamped, so
    // the cap does not corrupt the structured requested-vs-effective metadata.
    assert!(
        ladder
            .iter()
            .any(|s| s["requested_context"].as_u64().unwrap_or(0) > 8192
                && s["clamped"].as_bool().unwrap_or(false)),
        "expected an over-cap rung kept as requested and marked clamped"
    );
}

#[cfg(unix)]
#[test]
fn list_into_a_closed_pipe_exits_without_a_panic() {
    assert_quiet_on_closed_pipe(&["list"], &[]);
}

/// With no subcommand, `--cli`, `--json` and `--csv` print the fit table
/// instead of opening the TUI, so they must end quietly on a closed pipe too.
#[cfg(unix)]
#[test]
fn classic_table_into_a_closed_pipe_exits_without_a_panic() {
    for flag in ["--cli", "--json", "--csv"] {
        assert_quiet_on_closed_pipe(&["--no-dashboard", flag], &[]);
    }
}

/// The classic table only prints, so it must not start the dashboard: a
/// closed pipe ends the process before the dashboard could be stopped,
/// leaving `serve` running and `dashboard.pid` behind.
/// Linux-only: the data directory is redirected with XDG_DATA_HOME.
#[cfg(target_os = "linux")]
#[test]
fn classic_table_does_not_start_the_dashboard() {
    let data = std::env::temp_dir().join(format!("llmfit-no-dashboard-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let pid_file = data.join("llmfit").join("dashboard.pid");
    for flag in ["--cli", "--csv"] {
        assert_quiet_on_closed_pipe(
            &[flag],
            &[
                ("XDG_DATA_HOME", data.to_str().unwrap()),
                ("LLMFIT_DASHBOARD_HOST", "127.0.0.1"),
                ("LLMFIT_DASHBOARD_PORT", &port),
            ],
        );
        let started = std::fs::read_to_string(&pid_file).ok();
        if let Some(pid) = &started {
            // Stop the orphaned server before failing.
            let _ = std::process::Command::new("kill").arg(pid.trim()).status();
            let _ = std::fs::remove_file(&pid_file);
        }
        assert_eq!(started, None, "{flag} started the dashboard");
    }
    let _ = std::fs::remove_dir_all(&data);
}

#[cfg(unix)]
fn assert_quiet_on_closed_pipe(args: &[&str], envs: &[(&str, &str)]) {
    use std::io::{BufRead, BufReader};
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_llmfit"))
        .args(args)
        .envs(envs.iter().copied())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start llmfit");
    let mut first = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut first)
        .expect("failed to read the first line");
    // The reader is dropped here, like `head -1` exiting.
    let output = child.wait_with_output().expect("failed to wait for llmfit");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("panicked"),
        "{args:?}: llmfit panicked: {stderr}"
    );
    assert_eq!(output.status.signal(), Some(libc::SIGPIPE), "{args:?}");
}

/// `--cluster` with `--json` (or under `recommend`, which prints JSON by
/// default) must refuse with a JSON error document, not stderr text.
/// Linux-only: the config directory is redirected with XDG_CONFIG_HOME.
#[cfg(target_os = "linux")]
#[test]
fn cluster_refusals_are_json_under_json_output() {
    let empty = std::env::temp_dir().join(format!("llmfit-no-cluster-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    for args in [
        vec!["--no-dashboard", "--cluster", "--json", "fit"],
        vec!["--no-dashboard", "--cluster", "recommend"],
        vec!["--json", "cluster", "status"],
        vec!["--json", "cluster", "init"],
    ] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .env("XDG_CONFIG_HOME", &empty)
            .args(&args)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        let json: Value = serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|e| panic!("{args:?} did not emit JSON ({e})"));
        assert!(
            json["error"]["kind"]
                .as_str()
                .is_some_and(|k| k.starts_with("cluster") || k == "ray_url_required"),
            "{args:?}: {json}"
        );
    }
    let _ = std::fs::remove_dir_all(&empty);
}

// Windows resolves the config directory from a known folder, not HOME.
#[cfg(not(windows))]
#[test]
fn cluster_init_manual_fallback_keeps_custom_ray_port() {
    let home = unique_temp_dir("cluster-init-port");
    fs::create_dir_all(&home).expect("failed to create temp HOME");
    let llmfit = || {
        let mut cmd = Command::cargo_bin("llmfit").expect("failed to locate llmfit test binary");
        cmd.env("HOME", &home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env_remove("RAY_AUTH_TOKEN")
            // A missing token file fails Ray discovery before any request,
            // so init falls back to asking for the nodes by hand.
            .env("RAY_AUTH_TOKEN_PATH", home.join("missing-token"));
        cmd
    };

    // Head IP, a non-default dashboard port, node count, VRAM per GPU,
    // GPU name, RAM, CPU cores, GPUs per node.
    llmfit()
        .args(["cluster", "init"])
        .write_stdin("127.0.0.1\n18265\n1\n80\nH100\n512\n64\n1\n")
        .assert()
        .success();
    let output = llmfit()
        .args(["--json", "cluster", "status"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let _ = fs::remove_dir_all(&home);

    let json: Value = serde_json::from_slice(&output).expect("command did not emit valid JSON");
    assert_eq!(json["cluster"]["ray_port"], 18265);
}

/// `cluster init --kubeconfig` reads GPU nodes through kubectl, records only
/// the GPUs no pod holds, and `recommend --family` then picks a variant for
/// that pool. kubectl is a shell script serving canned JSON.
#[cfg(unix)]
#[test]
fn cluster_init_from_kubernetes_feeds_the_family_recommendation() {
    let home = unique_temp_dir("cluster-init-kube");
    fs::create_dir_all(&home).expect("failed to create temp HOME");

    let node = |i: u32| {
        serde_json::json!({
            "metadata": {"name": format!("b200-{i}"), "labels": {
                "nvidia.com/gpu.product": "NVIDIA-B200",
                "nvidia.com/gpu.memory": "183359"
            }},
            "status": {
                "capacity": {"cpu": "224", "memory": "2113411232Ki", "nvidia.com/gpu": "8"},
                "allocatable": {"cpu": "223", "memory": "2100000000Ki", "nvidia.com/gpu": "8"},
                "addresses": [{"type": "InternalIP", "address": format!("10.20.0.{i}")}],
                "conditions": [{"type": "Ready", "status": "True"}]
            }
        })
    };
    let nodes = serde_json::json!({"items": (1..=8).map(node).collect::<Vec<_>>()});
    // One pod holds every GPU on b200-8.
    let pods = serde_json::json!({"items": [{
        "spec": {"nodeName": "b200-8", "containers": [
            {"resources": {"limits": {"nvidia.com/gpu": "8"}}}
        ]},
        "status": {"phase": "Running"}
    }]});
    fs::write(home.join("nodes.json"), nodes.to_string()).unwrap();
    fs::write(home.join("pods.json"), pods.to_string()).unwrap();
    let kubectl = home.join("kubectl");
    fs::write(
        &kubectl,
        format!(
            "#!/bin/sh\ncase \"$*\" in\n  *'--kubeconfig /tmp/kc.yaml'*'get nodes'*) cat '{0}/nodes.json';;\n  *'get pods --all-namespaces'*) cat '{0}/pods.json';;\n  *'config current-context'*) echo test-ctx;;\n  *) echo \"unexpected: $*\" >&2; exit 2;;\nesac\n",
            home.display()
        ),
    )
    .unwrap();
    make_executable(&kubectl);

    let llmfit = || {
        let mut cmd = Command::cargo_bin("llmfit").expect("failed to locate llmfit test binary");
        cmd.env("HOME", &home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("LLMFIT_KUBECTL", &kubectl);
        cmd
    };
    let stdout = |cmd: &mut Command| -> Value {
        let out = cmd.assert().success().get_output().stdout.clone();
        serde_json::from_slice(&out).expect("command did not emit valid JSON")
    };

    let init = stdout(llmfit().args(["--json", "cluster", "init", "--kubeconfig", "/tmp/kc.yaml"]));
    let cluster = &init["cluster"];
    assert_eq!(cluster["name"], "kubernetes:test-ctx (free GPUs at init)");
    assert_eq!(cluster["node_count"], 7, "b200-8 has no free GPU");
    assert_eq!(cluster["total_gpus"], 56);
    assert_eq!(cluster["nodes"][0]["gpu"], "NVIDIA B200");
    assert_eq!(cluster["nodes"][0]["backend"], "CUDA");
    assert!(init["warnings"].as_array().unwrap().is_empty());
    assert!(
        init["notes"][0]
            .as_str()
            .unwrap()
            .starts_with("56 of 64 allocatable GPUs are free on 7 nodes")
    );

    let picks = stdout(llmfit().args([
        "--no-dashboard",
        "--cluster",
        "recommend",
        "--family",
        "GLM-5.3",
        "-n",
        "50",
    ]));
    let models = models_array(&picks);
    let _ = fs::remove_dir_all(&home);

    assert!(!models.is_empty());
    // 56 × 179 GB holds the 16-bit weights, so that precision ranks first,
    // sized at 2 bytes per parameter and not the catalog's 4-bit default.
    assert_eq!(models[0]["best_quant"], "BF16");
    assert!(models[0]["memory_required_gb"].as_f64().unwrap() > 1000.0);
    assert!(models[0]["tp_size"].as_u64().is_some());
    for m in models {
        let name = m["name"].as_str().unwrap().to_lowercase();
        assert!(name.contains("glm-5.3"), "{name}");
        assert!(!name.contains("flash"), "a sibling model: {name}");
        assert!(!name.contains("exl3") && !name.contains("mlx"), "{name}");
    }
    // Precision never improves further down the list.
    let rank = |q: &str| match q {
        "BF16" => 2,
        "FP8" | "MXFP8" => 1,
        _ => 0,
    };
    let ranks: Vec<i32> = models
        .iter()
        .map(|m| rank(m["best_quant"].as_str().unwrap()))
        .collect();
    assert!(ranks.windows(2).all(|w| w[0] >= w[1]), "{ranks:?}");
}

#[test]
fn fit_json_codes_flag_switches_to_machine_codes() {
    // Two separate runs: a fixed profile pins bandwidth too, so both rank the
    // same model first.
    let base = [
        "--no-dashboard",
        "--json",
        "--profile",
        "nvidia-rtx-4090",
        "fit",
        "--limit",
        "1",
    ];
    let display = run_json_command(&base);
    let mut with_codes = base.to_vec();
    with_codes.push("--codes");
    let codes = run_json_command(&with_codes);

    let display = &models_array(&display)[0];
    let codes = &models_array(&codes)[0];
    assert_eq!(display["name"], codes["name"]);

    // Default: display strings stay on the legacy keys (#803 deprecation window).
    assert_eq!(display["fit_level"], display["fit_label"]);
    assert_eq!(display["runtime"], display["runtime_label"]);

    // --codes: machine codes, display text under the *_label keys.
    let fit_code = codes["fit_level"].as_str().expect("fit_level");
    assert!(
        ["perfect", "good", "marginal", "too_tight"].contains(&fit_code),
        "unexpected fit_level code {fit_code}"
    );
    assert_eq!(codes["fit_label"], display["fit_level"]);
    assert_eq!(codes["run_mode_label"], display["run_mode"]);
    assert_eq!(codes["runtime_label"], display["runtime"]);
    assert_eq!(codes["capabilities"], codes["capability_ids"]);
}

#[test]
fn codes_flag_covers_every_command_that_prints_the_fit_envelope() {
    let hw = [
        "--no-dashboard",
        "--memory",
        "8G",
        "--ram",
        "16G",
        "--cpu-cores",
        "4",
    ];
    let fit = run_json_command(&[&hw[..], &["--json", "fit", "-n", "1"]].concat());
    let name = models_array(&fit)[0]["name"]
        .as_str()
        .expect("name")
        .to_string();
    for args in [
        // flag before the subcommand, and the bare default path
        vec!["--codes", "--json", "fit", "-n", "1"],
        vec!["--json", "--codes", "-n", "1"],
        // recommend prints JSON without --json
        vec!["recommend", "--limit", "1", "--codes"],
        vec!["recommend", "--limit", "1", "--output-llamacpp", "--codes"],
        vec!["--json", "info", name.as_str(), "--codes"],
    ] {
        let json = run_json_command(&[&hw[..], &args[..]].concat());
        let model = &models_array(&json)[0];
        assert_eq!(
            model["fit_level"].as_str().map(str::to_lowercase),
            model["fit_level"].as_str().map(String::from),
            "{args:?}"
        );
        assert_ne!(model["fit_level"], model["fit_label"], "{args:?}");
    }
}

#[test]
fn concurrency_json_codes_flag_matches_the_fit_envelope() {
    let model = "meta-llama/Llama-3.1-8B-Instruct";
    let base = [
        "--no-dashboard",
        "--profile",
        "nvidia-rtx-4090",
        "--json",
        "concurrency",
        model,
        "--context",
        "8192",
    ];
    let display = run_json_command(&base);
    let codes = run_json_command(&[&base[..], &["--codes"]].concat());

    // Default: Rust variant names stay during the deprecation window (#1302).
    // The values depend on the host (a profile adds no GPU to a runner that
    // has none), so map whatever the run printed.
    let variant_to_code = [
        ("Perfect", "perfect"),
        ("Good", "good"),
        ("Marginal", "marginal"),
        ("TooTight", "too_tight"),
        ("Gpu", "gpu"),
        ("TensorParallel", "tensor_parallel"),
        ("MoeOffload", "moe_offload"),
        ("CpuOffload", "cpu_offload"),
        ("CpuOnly", "cpu_only"),
    ];
    let code_of = |key: &str| {
        let variant = display[key].as_str().expect("variant name");
        variant_to_code
            .iter()
            .find(|(v, _)| *v == variant)
            .map(|(_, c)| *c)
            .unwrap_or_else(|| panic!("{key}: unexpected variant {variant}"))
    };
    assert!(display.get("fit_label").is_none());
    assert!(display.get("run_mode_label").is_none());

    // --codes: the same codes and labels as the fit envelope of `info`.
    let info = run_json_command(&[
        "--no-dashboard",
        "--profile",
        "nvidia-rtx-4090",
        "--json",
        "info",
        model,
        "--codes",
    ]);
    let info = &models_array(&info)[0];
    for key in ["fit_level", "fit_label", "run_mode", "run_mode_label"] {
        assert_eq!(codes[key], info[key], "{key}");
    }
    assert_eq!(codes["fit_level"], code_of("fit_level"));
    assert_eq!(codes["run_mode"], code_of("run_mode"));
    assert_eq!(codes["estimate"], display["estimate"]);
}

#[test]
fn plan_json_codes_flag_recodes_all_enum_fields_with_labels() {
    let fit_map = [
        ("Perfect", "perfect", "Perfect"),
        ("Good", "good", "Good"),
        ("Marginal", "marginal", "Marginal"),
        ("TooTight", "too_tight", "Too Tight"),
    ];
    let mode_map = [
        ("Gpu", "gpu", "GPU"),
        ("TensorParallel", "tensor_parallel", "TP"),
        ("MoeOffload", "moe_offload", "MoE"),
        ("CpuOffload", "cpu_offload", "CPU+GPU"),
        ("CpuOnly", "cpu_only", "CPU"),
    ];
    let map_fit = |variant: &str| {
        fit_map
            .iter()
            .find(|(v, _, _)| *v == variant)
            .map(|(_, code, label)| (*code, *label))
            .unwrap_or_else(|| panic!("unexpected FitLevel variant: {variant}"))
    };
    let map_mode = |variant: &str| {
        mode_map
            .iter()
            .find(|(v, _, _)| *v == variant)
            .map(|(_, code, label)| (*code, *label))
            .unwrap_or_else(|| panic!("unexpected RunMode variant: {variant}"))
    };

    // Case 1: TooTight current + cpu_cores upgrade delta (target_fit == null).
    let tight_base = [
        "--no-dashboard",
        "--memory",
        "4G",
        "--ram",
        "8G",
        "--cpu-cores",
        "2",
        "plan",
        "Qwen/Qwen3-32B",
        "--context",
        "4096",
        "--json",
    ];
    let tight_display = run_json_command(&tight_base);
    let tight_codes = run_json_command(&[&tight_base[..], &["--codes"]].concat());

    // Default keeps Rust variant names and no companion *_label keys (#1444).
    assert_eq!(tight_display["current"]["fit_level"], "TooTight");
    assert!(tight_display["current"].get("fit_label").is_none());
    assert!(tight_display["current"].get("run_mode_label").is_none());

    // With --codes: current recodes fit_level and run_mode with *_label.
    let (expected_mode_code, expected_mode_label) = map_mode(
        tight_display["current"]["run_mode"]
            .as_str()
            .expect("current.run_mode variant"),
    );
    assert_eq!(tight_codes["current"]["fit_level"], "too_tight");
    assert_eq!(tight_codes["current"]["fit_label"], "Too Tight");
    assert_eq!(tight_codes["current"]["run_mode"], expected_mode_code);
    assert_eq!(
        tight_codes["current"]["run_mode_label"],
        expected_mode_label
    );
    assert_eq!(
        tight_codes["current"]["estimated_tps"],
        tight_display["current"]["estimated_tps"]
    );

    // Every upgrade_deltas[] row has target_fit and target_fit_label (including null).
    let display_deltas = tight_display["upgrade_deltas"]
        .as_array()
        .expect("display upgrade_deltas");
    let codes_deltas = tight_codes["upgrade_deltas"]
        .as_array()
        .expect("codes upgrade_deltas");
    assert_eq!(display_deltas.len(), codes_deltas.len());
    assert!(
        display_deltas.iter().any(|d| d["target_fit"].is_null()),
        "expected a null target_fit (cpu_cores) delta: {display_deltas:?}"
    );
    assert!(
        display_deltas.iter().any(|d| d["target_fit"].is_string()),
        "expected a non-null target_fit delta: {display_deltas:?}"
    );
    for (d_row, c_row) in display_deltas.iter().zip(codes_deltas) {
        assert!(d_row.get("target_fit_label").is_none());
        assert!(c_row.get("target_fit_label").is_some());
        match d_row["target_fit"].as_str() {
            Some(variant) => {
                let (code, label) = map_fit(variant);
                assert_eq!(c_row["target_fit"], code);
                assert_eq!(c_row["target_fit_label"], label);
            }
            None => {
                assert!(c_row["target_fit"].is_null());
                assert!(c_row["target_fit_label"].is_null());
            }
        }
        assert_eq!(c_row["resource"], d_row["resource"]);
        assert_eq!(c_row["path"], d_row["path"]);
        assert_eq!(c_row["description"], d_row["description"]);
    }

    // Non-recoded fields stay identical.
    for key in [
        "model_name",
        "provider",
        "context",
        "quantization",
        "disk_size_gb",
        "kv_quant",
        "target_tps",
        "minimum",
        "recommended",
        "kv_alternatives",
        "estimate_notice",
    ] {
        assert_eq!(tight_codes[key], tight_display[key], "{key}");
    }

    // Case 2: Unified-memory profile guarantees a null run_paths[].fit_level
    // (cpu_offload is infeasible on unified memory) across all OSes.
    let unified_base = [
        "--no-dashboard",
        "--profile",
        "ryzen-ai-max-plus-395",
        "plan",
        "Qwen/Qwen3-32B",
        "--context",
        "4096",
        "--json",
    ];
    let unified_display = run_json_command(&unified_base);
    let unified_codes = run_json_command(&[&unified_base[..], &["--codes"]].concat());

    let display_paths = unified_display["run_paths"]
        .as_array()
        .expect("display run_paths");
    let codes_paths = unified_codes["run_paths"]
        .as_array()
        .expect("codes run_paths");
    assert_eq!(display_paths.len(), codes_paths.len());
    assert!(
        display_paths.iter().any(|p| p["fit_level"].is_null()),
        "expected a null run_paths[].fit_level on unified memory: {display_paths:?}"
    );
    assert!(
        display_paths.iter().any(|p| p["fit_level"].is_string()),
        "expected a non-null run_paths[].fit_level: {display_paths:?}"
    );
    for (d_row, c_row) in display_paths.iter().zip(codes_paths) {
        assert!(d_row.get("fit_label").is_none());
        assert!(c_row.get("fit_label").is_some());
        match d_row["fit_level"].as_str() {
            Some(variant) => {
                let (code, label) = map_fit(variant);
                assert_eq!(c_row["fit_level"], code);
                assert_eq!(c_row["fit_label"], label);
            }
            None => {
                assert!(c_row["fit_level"].is_null());
                assert!(c_row["fit_label"].is_null());
            }
        }
        assert_eq!(c_row["path"], d_row["path"]);
        assert_eq!(c_row["feasible"], d_row["feasible"]);
    }
}

#[test]
fn storage_json_codes_flag_recodes_models_with_labels() {
    let fit_map = [
        ("Perfect", "perfect", "Perfect"),
        ("Good", "good", "Good"),
        ("Marginal", "marginal", "Marginal"),
        ("TooTight", "too_tight", "Too Tight"),
    ];
    let runtime_map = [
        ("LlamaCpp", "llamacpp", "llama.cpp"),
        ("Mlx", "mlx", "MLX"),
        ("Vllm", "vllm", "vLLM"),
        ("BitNet", "bitnetcpp", "bitnet.cpp"),
        ("Unsupported", "unsupported", "unsupported"),
    ];
    let base = [
        "--no-dashboard",
        "--profile",
        "nvidia-rtx-4090",
        "storage",
        "--keep",
        "3",
        "--json",
    ];
    let display = run_json_command(&base);
    let codes = run_json_command(&[&base[..], &["--codes"]].concat());

    // `--profile nvidia-rtx-4090` is non-unified and leaves detected per-GPU
    // `free_vram_gb` intact, so exclude that live reading when comparing two
    // separate runs.
    let without_live_vram = |mut system: Value| -> Value {
        if let Some(gpus) = system.get_mut("gpus").and_then(Value::as_array_mut) {
            for gpu in gpus {
                if let Some(slot) = gpu.get_mut("free_vram_gb") {
                    *slot = Value::Null;
                }
            }
        }
        system
    };
    assert_eq!(
        without_live_vram(codes["system"].clone()),
        without_live_vram(display["system"].clone())
    );
    let d_models = display["storage"]["models"]
        .as_array()
        .expect("display storage.models");
    let c_models = codes["storage"]["models"]
        .as_array()
        .expect("codes storage.models");
    assert!(!d_models.is_empty());
    assert_eq!(d_models.len(), c_models.len());

    for (d_row, c_row) in d_models.iter().zip(c_models) {
        assert!(d_row.get("fit_label").is_none());
        assert!(d_row.get("runtime_label").is_none());

        let fit_variant = d_row["fit_level"].as_str().expect("fit_level variant");
        let (fit_code, fit_label) = fit_map
            .iter()
            .find(|(v, _, _)| *v == fit_variant)
            .map(|(_, c, l)| (*c, *l))
            .unwrap_or_else(|| panic!("unexpected FitLevel variant: {fit_variant}"));
        assert_eq!(c_row["fit_level"], fit_code);
        assert_eq!(c_row["fit_label"], fit_label);

        let rt_variant = d_row["runtime"].as_str().expect("runtime variant");
        let (rt_code, rt_label) = runtime_map
            .iter()
            .find(|(v, _, _)| *v == rt_variant)
            .map(|(_, c, l)| (*c, *l))
            .unwrap_or_else(|| panic!("unexpected InferenceRuntime variant: {rt_variant}"));
        assert_eq!(c_row["runtime"], rt_code);
        assert_eq!(c_row["runtime_label"], rt_label);

        for key in [
            "name",
            "best_quant",
            "score",
            "disk_size_gb",
            "effective_context_length",
        ] {
            assert_eq!(c_row[key], d_row[key], "{key}");
        }
    }

    for key in [
        "selection",
        "keep_requested",
        "selected_count",
        "eligible_count",
        "perfect",
        "library_gb",
        "os_reserve_gb",
        "scratch_policy",
        "download_scratch_gb",
        "headroom_percent",
        "need_gb",
        "target_capacity_gb",
        "minimum_ssd_gb",
        "suggested_ssd_gb",
        "estimate_notice",
        "warnings",
    ] {
        assert_eq!(codes["storage"][key], display["storage"][key], "{key}");
    }
}

#[test]
fn codes_flag_is_refused_where_it_would_do_nothing() {
    for args in [
        vec!["--no-dashboard", "fit", "--codes"],
        vec!["--no-dashboard", "concurrency", "some-model", "--codes"],
        vec![
            "--no-dashboard",
            "plan",
            "some-model",
            "--context",
            "4096",
            "--codes",
        ],
        vec!["--no-dashboard", "storage", "--codes"],
        vec!["--no-dashboard", "storage", "--csv", "--codes"],
        // The instances document has no fit_level or run_mode (#542).
        vec![
            "--no-dashboard",
            "--json",
            "concurrency",
            "some-model",
            "--instances",
            "--codes",
        ],
        vec!["--no-dashboard", "--json", "system", "--codes"],
        vec!["--no-dashboard", "recommend", "--csv", "--codes"],
    ] {
        let out = Command::cargo_bin("llmfit")
            .expect("llmfit binary")
            .args(&args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(2), "{args:?} must be refused");
    }
}

#[test]
fn csv_flag_is_refused_where_it_would_print_text() {
    for args in [
        vec!["--no-dashboard", "--csv", "system"],
        vec!["--no-dashboard", "--csv", "list"],
        vec!["--no-dashboard", "--csv", "search", "qwen"],
        vec!["--no-dashboard", "--csv", "info", "some-model"],
        vec!["--no-dashboard", "--csv", "diff"],
        vec![
            "--no-dashboard",
            "plan",
            "some-model",
            "--context",
            "4096",
            "--csv",
        ],
        vec!["--no-dashboard", "concurrency", "some-model", "--csv"],
        vec!["--no-dashboard", "--csv", "cluster", "status"],
    ] {
        let out = Command::cargo_bin("llmfit")
            .expect("llmfit binary")
            .args(&args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(2), "{args:?} must be refused");
        assert!(
            out.stdout.is_empty(),
            "{args:?} printed to stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--csv applies only to fit, recommend and cluster plan"),
            "{args:?}: {stderr}"
        );
    }
}

#[test]
fn json_flag_is_refused_where_it_would_print_text() {
    for args in [
        vec!["--no-dashboard", "--json", "doctor"],
        vec!["--no-dashboard", "update", "--status", "--json"],
        vec!["--no-dashboard", "--json", "update", "--clear"],
        vec!["--no-dashboard", "hf-search", "qwen", "--json"],
        vec![
            "--no-dashboard",
            "--json",
            "download",
            "some-model",
            "--list",
        ],
        vec!["--no-dashboard", "--json", "run", "some-model"],
        vec!["--no-dashboard", "serve", "--json"],
    ] {
        let out = Command::cargo_bin("llmfit")
            .expect("llmfit binary")
            .args(&args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(2), "{args:?} must be refused");
        assert!(
            out.stdout.is_empty(),
            "{args:?} printed to stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(
                "--json is not supported by doctor, download, hf-search, run, serve or update"
            ),
            "{args:?}: {stderr}"
        );
    }
}

/// Writes a kubectl stand-in serving eight B200 nodes with every GPU free,
/// saves a cluster from it with `cluster init --kubeconfig`, and returns the
/// temp HOME and the kubectl path. Every `cluster plan` test starts here.
#[cfg(unix)]
fn saved_b200_cluster(tag: &str) -> (PathBuf, PathBuf) {
    let home = unique_temp_dir(tag);
    fs::create_dir_all(&home).expect("failed to create temp HOME");
    let node = |i: u32| {
        serde_json::json!({
            "metadata": {"name": format!("b200-{i}"), "labels": {
                "nvidia.com/gpu.product": "NVIDIA-B200",
                "nvidia.com/gpu.memory": "183359"
            }},
            "status": {
                "capacity": {"cpu": "224", "memory": "2113411232Ki", "nvidia.com/gpu": "8"},
                "allocatable": {"cpu": "223", "memory": "2100000000Ki", "nvidia.com/gpu": "8"},
                "addresses": [{"type": "InternalIP", "address": format!("10.20.0.{i}")}],
                "conditions": [{"type": "Ready", "status": "True"}]
            }
        })
    };
    let nodes = serde_json::json!({"items": (1..=8).map(node).collect::<Vec<_>>()});
    fs::write(home.join("nodes.json"), nodes.to_string()).unwrap();
    fs::write(home.join("pods.json"), r#"{"items":[]}"#).unwrap();
    let kubectl = home.join("kubectl");
    fs::write(
        &kubectl,
        format!(
            "#!/bin/sh\ncase \"$*\" in\n  *'get nodes'*) cat '{0}/nodes.json';;\n  *'get pods --all-namespaces'*) cat '{0}/pods.json';;\n  *'config current-context'*) echo test-ctx;;\n  *) echo \"unexpected: $*\" >&2; exit 2;;\nesac\n",
            home.display()
        ),
    )
    .unwrap();
    make_executable(&kubectl);
    llmfit_with_home(&home, &kubectl)
        .args(["--json", "cluster", "init", "--kubeconfig", "/tmp/kc.yaml"])
        .assert()
        .success();
    (home, kubectl)
}

#[cfg(unix)]
fn llmfit_with_home(home: &Path, kubectl: &Path) -> Command {
    let mut cmd = Command::cargo_bin("llmfit").expect("failed to locate llmfit test binary");
    cmd.env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("LLMFIT_KUBECTL", kubectl);
    cmd
}

/// Runs a command that must succeed and parses its stdout as JSON.
#[cfg(unix)]
fn json_stdout(cmd: &mut Command) -> Value {
    let out = cmd.assert().success().get_output().stdout.clone();
    serde_json::from_slice(&out).expect("command did not emit valid JSON")
}

/// `cluster plan` merges the saved cluster, the system, and per-variant
/// concurrency into one JSON document.
#[cfg(unix)]
#[test]
fn cluster_plan_json_merges_cluster_system_and_models() {
    let (home, kubectl) = saved_b200_cluster("plan-json");
    let json = json_stdout(
        llmfit_with_home(&home, &kubectl).args(["--json", "cluster", "plan", "GLM-5.3", "-n", "2"]),
    );
    let _ = fs::remove_dir_all(&home);

    assert_eq!(json["cluster"]["node_count"], 8);
    assert_eq!(json["cluster"]["total_gpus"], 64);
    assert!(json["system"].is_object());
    let models = json["models"].as_array().expect("models array");
    assert_eq!(models.len(), 2, "-n 2 caps the list");
    assert!(models[0]["precision"].is_string());
    assert!(
        !models[0]["concurrency"]["ladder"]
            .as_array()
            .expect("concurrency ladder")
            .is_empty()
    );
}

/// `--nodes 1` plans against one node's pool, so the full-precision variant
/// no longer fits and the 8-bit variant ranks first.
#[cfg(unix)]
#[test]
fn cluster_plan_nodes_override_restricts_the_pool() {
    let (home, kubectl) = saved_b200_cluster("plan-nodes");
    let json = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json", "cluster", "plan", "GLM-5.3", "--nodes", "1", "-n", "3",
    ]));
    let _ = fs::remove_dir_all(&home);

    assert_eq!(json["cluster"]["node_count"], 1);
    assert_eq!(json["cluster"]["total_gpus"], 8);
    assert_eq!(json["models"][0]["precision"], "8-bit");
}

/// `--replicas max` packs node-local replicas: on eight 8-GPU B200 nodes the
/// 8-bit repo needs a whole node each, so eight replicas and nothing free.
#[cfg(unix)]
#[test]
fn cluster_plan_replicas_reports_where_each_replica_goes() {
    let (home, kubectl) = saved_b200_cluster("plan-replicas");
    let json = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "plan",
        "GLM-5.3",
        "--precision",
        "8bit",
        "--replicas",
        "max",
        "-n",
        "1",
    ]));
    // Two named nodes hold two replicas; the cluster identity is kept.
    let named = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "plan",
        "GLM-5.3",
        "--precision",
        "8bit",
        "--replicas",
        "2",
        "--nodes",
        "b200-3,b200-1",
        "-n",
        "1",
    ]));
    // A group wider than a node spans nodes and says so.
    let wide = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "plan",
        "GLM-5.3",
        "--precision",
        "8bit",
        "--tp",
        "16",
        "-n",
        "1",
    ]));
    let _ = fs::remove_dir_all(&home);

    assert_eq!(json["layout"]["replicas"], "max");
    let replicas = &json["models"][0]["replicas"];
    assert_eq!(replicas["tp"], 8);
    assert_eq!(replicas["pp"], 1);
    assert_eq!(replicas["placed"], 8);
    assert_eq!(replicas["free_gpus"], 0);
    assert_eq!(replicas["cross_node_tp"], false);
    assert_eq!(replicas["placements"][0]["groups"][0]["hostname"], "b200-1");
    assert_eq!(
        replicas["placements"][0]["groups"][0]["gpus"],
        serde_json::json!([0, 1, 2, 3, 4, 5, 6, 7])
    );
    // The fit is one replica's GPUs, not the 64-GPU cluster.
    assert_eq!(json["models"][0]["tp_size"], 8);

    assert_eq!(named["cluster"]["node_count"], 2);
    assert_eq!(named["models"][0]["replicas"]["requested"], 2);
    assert_eq!(named["models"][0]["replicas"]["placed"], 2);
    assert!(named["models"][0]["replicas"]["shortfall"].is_null());

    assert_eq!(wide["models"][0]["replicas"]["tp"], 16);
    assert_eq!(wide["models"][0]["replicas"]["cross_node_tp"], true);
    assert_eq!(wide["models"][0]["replicas"]["placed"], 4);
    assert_eq!(
        wide["models"][0]["replicas"]["placements"][0]["groups"]
            .as_array()
            .expect("groups")
            .len(),
        2
    );
}

/// With an exact count, a variant that meets it is listed before a
/// higher-ranked one that does not, so `-n 1` still shows a working choice.
/// Nine replicas: the 8-bit repos need a node each and place eight; the
/// 4-bit repos fit two to a node.
#[cfg(unix)]
#[test]
fn cluster_plan_exact_replicas_lists_a_variant_that_meets_the_count_first() {
    let (home, kubectl) = saved_b200_cluster("plan-replicas-order");
    let args = ["--json", "cluster", "plan", "GLM-5.3", "--precision"];
    let eight = json_stdout(llmfit_with_home(&home, &kubectl).args(args).args([
        "8bit",
        "--replicas",
        "max",
        "-n",
        "1",
    ]));
    let any = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "plan",
        "GLM-5.3",
        "--replicas",
        "9",
        "-n",
        "1",
    ]));
    let _ = fs::remove_dir_all(&home);

    assert_eq!(eight["models"][0]["replicas"]["placed"], 8);
    let shown = &any["models"][0]["replicas"];
    assert_eq!(shown["requested"], 9);
    assert_eq!(shown["placed"], 9, "the one model shown meets the count");
    assert!(shown["shortfall"].is_null());
}

/// Layout requests that cannot be met fail with exit 1 and a stable kind;
/// malformed flags are clap rejections (exit 2).
#[cfg(unix)]
#[test]
fn cluster_plan_layout_refusals_are_structured() {
    let (home, kubectl) = saved_b200_cluster("plan-layout-errors");
    let kind = |args: &[&str]| {
        let out = llmfit_with_home(&home, &kubectl)
            .args(["--json", "cluster", "plan", "GLM-5.3"])
            .args(args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(1), "{args:?} must exit 1");
        let v: Value = serde_json::from_slice(&out.stdout).expect("error JSON on stdout");
        (
            v["error"]["kind"].as_str().unwrap_or_default().to_string(),
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        )
    };
    let (k, message) = kind(&["--precision", "8bit", "--replicas", "9"]);
    assert_eq!(k, "cluster_plan_replicas_infeasible");
    assert!(
        message.contains("places 8") && message.contains("replica 9 needs 8 free GPUs on one node"),
        "{message}"
    );
    assert_eq!(
        kind(&["--nodes", "b200-1,nope", "--replicas", "max"]).0,
        "cluster_plan_unknown_nodes"
    );
    assert_eq!(kind(&["--replicas", "lots"]).0, "replicas_invalid");
    assert_eq!(
        kind(&["--tp", "8", "--csv"]).0,
        "layout_needs_table_or_json"
    );
    // 128 GPUs do not exist on this cluster.
    assert_eq!(kind(&["--tp", "128"]).0, "cluster_plan_layout_unfit");
    // More stages than nodes is refused at once, however large the number.
    assert_eq!(
        kind(&["--tp", "1", "--pp", "4000000000"]).0,
        "cluster_plan_layout_unfit"
    );
    for args in [&["--pp", "2"][..], &["--tp", "0"][..]] {
        let out = llmfit_with_home(&home, &kubectl)
            .args(["cluster", "plan", "GLM-5.3"])
            .args(args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(2), "{args:?} is a clap rejection");
    }
    let _ = fs::remove_dir_all(&home);
}

/// `cluster place` puts different models on one cluster: an exact count is
/// placed first, a `max` workload fills the rest, and no GPU is used twice.
#[cfg(unix)]
#[test]
fn cluster_place_packs_two_different_models_without_sharing_gpus() {
    let (home, kubectl) = saved_b200_cluster("place-two");
    let json = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "place",
        "-w",
        "DeepSeek-V4-Flash,replicas=max",
        "-w",
        "GLM-5.3,precision=8bit,replicas=2",
        "--nodes",
        "3",
    ]));
    let _ = fs::remove_dir_all(&home);

    let workloads = json["workloads"].as_array().expect("workloads");
    assert_eq!(workloads.len(), 2);
    // The exact request is met although it was given second.
    assert_eq!(workloads[1]["family"], "GLM-5.3");
    assert_eq!(workloads[1]["precision"], "8-bit");
    assert_eq!(workloads[1]["tp"], 8);
    assert_eq!(workloads[1]["placed"], 2);
    assert!(workloads[1]["shortfall"].is_null());
    // The other model fills the third node with narrower groups.
    let flash_tp = workloads[0]["tp"].as_u64().expect("tp");
    assert!(flash_tp < 8);
    assert_eq!(workloads[0]["placed"].as_u64(), Some(8 / flash_tp));
    assert!(workloads[0]["requested"].is_null());
    assert!(workloads[0]["model"]["name"].is_string());
    assert_eq!(json["free_gpus"].as_u64(), Some(8 % flash_tp));

    let mut seen = std::collections::BTreeSet::new();
    for w in workloads {
        for replica in w["placements"].as_array().expect("placements") {
            for gpu in replica["gpus"].as_array().expect("gpus") {
                assert!(
                    seen.insert((replica["hostname"].to_string(), gpu.as_u64())),
                    "a GPU is used twice"
                );
            }
        }
    }
    assert_eq!(seen.len() as u64, 16 + 8 - 8 % flash_tp);
}

/// `cluster place` refusals: exit 1 with a stable kind.
#[cfg(unix)]
#[test]
fn cluster_place_refusals_are_structured() {
    let (home, kubectl) = saved_b200_cluster("place-errors");
    let kind = |args: &[&str]| {
        let out = llmfit_with_home(&home, &kubectl)
            .args(["--json", "cluster", "place"])
            .args(args)
            .output()
            .expect("run llmfit");
        assert_eq!(out.status.code(), Some(1), "{args:?} must exit 1");
        let v: Value = serde_json::from_slice(&out.stdout).expect("error JSON on stdout");
        (
            v["error"]["kind"].as_str().unwrap_or_default().to_string(),
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        )
    };
    // Nine whole-node replicas on eight nodes.
    let (k, message) = kind(&["-w", "GLM-5.3,precision=8bit,replicas=9"]);
    assert_eq!(k, "cluster_place_infeasible");
    assert!(
        message.contains("no assignment exists") && message.contains("places 8 of 9"),
        "{message}"
    );
    // Full precision needs more than one node.
    assert_eq!(
        kind(&["-w", "GLM-5.3,precision=16bit"]).0,
        "cluster_place_no_node_local_variant"
    );
    assert_eq!(kind(&["-w", "Glm-53"]).0, "family_not_found");
    assert_eq!(kind(&["-w", "Qwen3"]).0, "family_ambiguous");
    assert_eq!(kind(&["-w", "GLM-5.3,gpus=4"]).0, "workload_invalid");
    assert_eq!(kind(&["-w", "GLM-5.3,replicas=0"]).0, "workload_invalid");
    // No workload at all is a clap rejection.
    let out = llmfit_with_home(&home, &kubectl)
        .args(["cluster", "place"])
        .output()
        .expect("run llmfit");
    assert_eq!(out.status.code(), Some(2));
    let _ = fs::remove_dir_all(&home);
}

/// `--precision` keeps only variants served at that precision.
#[cfg(unix)]
#[test]
fn cluster_plan_precision_pin_json_only_returns_that_precision() {
    let (home, kubectl) = saved_b200_cluster("plan-precision");
    let json = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "cluster",
        "plan",
        "GLM-5.3",
        "--precision",
        "8bit",
        "-n",
        "10",
    ]));
    let _ = fs::remove_dir_all(&home);

    let models = json["models"].as_array().expect("models array");
    assert!(!models.is_empty());
    assert!(models.iter().all(|m| m["precision"] == "8-bit"));
}

/// Without a saved cluster, `cluster plan` refuses with a structured error.
#[cfg(unix)]
#[test]
fn cluster_plan_without_saved_cluster_fails_structured() {
    let home = unique_temp_dir("plan-no-cluster");
    fs::create_dir_all(&home).expect("failed to create temp HOME");
    let kubectl = home.join("unused-kubectl");
    let output = llmfit_with_home(&home, &kubectl)
        .args(["--json", "cluster", "plan", "GLM-5.3"])
        .output()
        .expect("run llmfit");
    let _ = fs::remove_dir_all(&home);

    assert_eq!(output.status.code(), Some(1));
    let json: Value = serde_json::from_slice(&output.stdout).expect("JSON error document");
    assert_eq!(json["error"]["kind"], "cluster_not_configured");
}

/// A family name that matches nothing gets close catalog names in the error.
#[cfg(unix)]
#[test]
fn cluster_plan_unknown_family_suggests_close_names() {
    let (home, kubectl) = saved_b200_cluster("plan-typo");
    let output = llmfit_with_home(&home, &kubectl)
        .args(["--json", "cluster", "plan", "Glm-53"])
        .output()
        .expect("run llmfit");
    let _ = fs::remove_dir_all(&home);

    assert_eq!(output.status.code(), Some(1));
    let json: Value = serde_json::from_slice(&output.stdout).expect("JSON error document");
    assert_eq!(json["error"]["kind"], "family_not_found");
    assert!(
        json["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("GLM-5.3")),
        "{json}"
    );
}

#[cfg(unix)]
#[test]
fn cluster_concurrency_counts_replicated_kv_heads() {
    let (home, kubectl) = saved_b200_cluster("concurrency-tp");
    let result = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "--cluster",
        "concurrency",
        "Qwen/Qwen3-32B",
        "--context",
        "4096",
    ]));
    let _ = fs::remove_dir_all(&home);

    // TP=64 gives each rank one of 8 KV heads: 8 copies of the 1 GiB cache.
    assert_eq!(result["estimate"]["ladder"][0]["per_session_kv_gb"], 8.0);
}

/// `--nodes` narrows the pool but it is still the saved cluster: the JSON
/// keeps its name and Ray port.
#[cfg(unix)]
#[test]
fn cluster_plan_nodes_keeps_the_saved_cluster_identity() {
    let (home, kubectl) = saved_b200_cluster("plan-identity");
    let whole = json_stdout(
        llmfit_with_home(&home, &kubectl).args(["--json", "cluster", "plan", "GLM-5.3", "-n", "1"]),
    );
    let narrowed = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json", "cluster", "plan", "GLM-5.3", "--nodes", "2", "-n", "1",
    ]));
    let _ = fs::remove_dir_all(&home);

    assert_eq!(narrowed["cluster"]["node_count"], 2);
    assert!(whole["cluster"]["name"].is_string(), "{whole}");
    assert_eq!(narrowed["cluster"]["name"], whole["cluster"]["name"]);
    assert_eq!(
        narrowed["cluster"]["ray_port"],
        whole["cluster"]["ray_port"]
    );
}

/// A prefix that covers several different models is refused with names to
/// choose from, by `cluster plan` and by `recommend --family` alike.
#[cfg(unix)]
#[test]
fn a_family_name_shared_by_different_models_is_refused() {
    let (home, kubectl) = saved_b200_cluster("plan-ambiguous");
    let run = |args: &[&str]| {
        let output = llmfit_with_home(&home, &kubectl)
            .args(args)
            .output()
            .expect("run llmfit");
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        serde_json::from_slice::<Value>(&output.stdout).expect("JSON error document")
    };
    let planned = run(&["--json", "cluster", "plan", "Qwen3"]);
    let recommended = run(&["--json", "--cluster", "recommend", "--family", "Qwen3"]);
    let _ = fs::remove_dir_all(&home);

    for json in [planned, recommended] {
        assert_eq!(json["error"]["kind"], "family_ambiguous", "{json}");
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("Qwen3-")),
            "{json}"
        );
    }
}

/// `--users` reaches the JSON as `max_context_for_target`, and is refused
/// with `--csv`, which has no column for it.
#[cfg(unix)]
#[test]
fn cluster_plan_users_is_answered_in_json_and_refused_with_csv() {
    let (home, kubectl) = saved_b200_cluster("plan-users");
    let with_users = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json", "cluster", "plan", "GLM-5.3", "--users", "8", "-n", "1",
    ]));
    let without = json_stdout(
        llmfit_with_home(&home, &kubectl).args(["--json", "cluster", "plan", "GLM-5.3", "-n", "1"]),
    );
    let csv = llmfit_with_home(&home, &kubectl)
        .args(["cluster", "plan", "GLM-5.3", "--users", "8", "--csv"])
        .output()
        .expect("run llmfit");
    let _ = fs::remove_dir_all(&home);

    assert!(
        with_users["models"][0]["max_context_for_target"].is_u64(),
        "{with_users}"
    );
    assert!(without["models"][0]["max_context_for_target"].is_null());
    assert_eq!(csv.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&csv.stderr).contains("--users cannot be combined with --csv"));
}

/// The global `--max-context` caps the fit in `cluster plan` as it does in
/// `recommend --family`, so the two size a variant the same.
#[cfg(unix)]
#[test]
fn cluster_plan_honours_the_global_max_context() {
    let (home, kubectl) = saved_b200_cluster("plan-max-context");
    let mem = |args: &[&str]| {
        json_stdout(llmfit_with_home(&home, &kubectl).args(args))["models"][0]["memory_required_gb"]
            .as_f64()
            .expect("memory_required_gb")
    };
    let plain = mem(&["--json", "cluster", "plan", "GLM-5.3", "-n", "1"]);
    let capped = mem(&[
        "--json",
        "--max-context",
        "131072",
        "cluster",
        "plan",
        "GLM-5.3",
        "-n",
        "1",
    ]);
    let recommended = mem(&[
        "--json",
        "--max-context",
        "131072",
        "--cluster",
        "recommend",
        "--family",
        "GLM-5.3",
        "-n",
        "1",
    ]);
    let _ = fs::remove_dir_all(&home);

    assert_ne!(plain, capped, "--max-context must change the sizing");
    assert_eq!(capped, recommended);
}

/// `--max-context` also caps an explicit `--context`: the ladder keeps the
/// requested length and reports the capped one beside it.
#[cfg(unix)]
#[test]
fn cluster_plan_context_is_capped_by_the_global_max_context() {
    let (home, kubectl) = saved_b200_cluster("plan-context-cap");
    let json = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json",
        "--max-context",
        "4096",
        "cluster",
        "plan",
        "GLM-5.3",
        "--context",
        "8192",
        "-n",
        "1",
    ]));
    let _ = fs::remove_dir_all(&home);

    let slot = &json["models"][0]["concurrency"]["ladder"][0];
    assert_eq!(slot["requested_context"], 8192);
    assert_eq!(slot["effective_context"], 4096);
    assert_eq!(slot["clamped"], true);
}

/// A saved cluster with no per-GPU VRAM cannot be planned: `cluster plan`
/// refuses it the way `--cluster` does, and `--memory` supplies the figure.
#[cfg(unix)]
#[test]
fn cluster_plan_refuses_unset_vram_until_memory_is_given() {
    let (home, kubectl) = saved_b200_cluster("plan-vram-unset");
    // Where the CLI saved it: the platform's config directory under HOME.
    let config = if cfg!(target_os = "macos") {
        home.join("Library/Application Support/llmfit/cluster.toml")
    } else {
        home.join(".config/llmfit/cluster.toml")
    };
    let saved = fs::read_to_string(&config).expect("saved cluster.toml");
    let zeroed: String = saved
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("gpu_vram_gb") {
                "gpu_vram_gb = 0.0"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_ne!(zeroed, saved, "the fixture must have gpu_vram_gb lines");
    fs::write(&config, zeroed).unwrap();

    let refused = llmfit_with_home(&home, &kubectl)
        .args(["--json", "cluster", "plan", "GLM-5.3"])
        .output()
        .expect("run llmfit");
    let planned = json_stdout(llmfit_with_home(&home, &kubectl).args([
        "--json", "--memory", "179G", "cluster", "plan", "GLM-5.3", "-n", "1",
    ]));
    let _ = fs::remove_dir_all(&home);

    assert_eq!(refused.status.code(), Some(1));
    let error: Value = serde_json::from_slice(&refused.stdout).expect("JSON error document");
    assert_eq!(error["error"]["kind"], "cluster_vram_unset");
    assert_eq!(
        planned["models"].as_array().map(Vec::len),
        Some(1),
        "--memory makes the pool plannable: {planned}"
    );
}

#[test]
fn concurrency_instances_json_has_one_row_per_quant_and_one_pool_per_card() {
    // Issue #542. --memory sizes every card at 24 GB whatever the host has, so
    // the pools are capacity. A unified-memory host keeps one pool per machine.
    let v = run_json_command(&[
        "--no-dashboard",
        "--memory",
        "24G",
        "--json",
        "concurrency",
        "Qwen/Qwen3-8B",
        "--instances",
        "--context",
        "8192",
    ]);
    assert_eq!(v["mode"], "instances");
    assert!(v.get("fit_level").is_none());
    let est = &v["instances"];
    let kind = est["pool_kind"].as_str().expect("pool_kind");
    assert!(
        ["gpu_cards", "unified_memory"].contains(&kind),
        "unexpected pool_kind {kind}"
    );
    assert_eq!(est["pool_basis"], "capacity");
    assert_eq!(est["effective_context"], 8192);
    let pools: Vec<f64> = est["pools_gb"]
        .as_array()
        .expect("pools_gb")
        .iter()
        .map(|p| p.as_f64().expect("pool size"))
        .collect();
    assert!(!pools.is_empty());
    assert!(pools.iter().all(|p| (p - 24.0).abs() < 1e-9), "{pools:?}");
    let rows = est["rows"].as_array().expect("rows");
    assert!(rows.len() > 1, "expected one row per quantization");
    for row in rows {
        let instances = row["instances"].as_u64().expect("instances");
        let per_pool: Vec<u64> = row["per_pool"]
            .as_array()
            .expect("per_pool")
            .iter()
            .map(|n| n.as_u64().expect("count"))
            .collect();
        if row["pooled"].as_bool().expect("pooled") {
            assert!(per_pool.is_empty());
        } else {
            assert_eq!(per_pool.len(), pools.len());
            assert_eq!(per_pool.iter().sum::<u64>(), instances);
        }
        assert!(row["left_over_gb"].as_f64().expect("left_over_gb") >= 0.0);
    }
}

#[test]
fn concurrency_instances_text_lists_each_quant() {
    // The rows follow the runtime `fit` picks (GGUF quants with llama.cpp,
    // mlx-* on Apple Silicon), so take the expected labels from the JSON of
    // the same run instead of naming them.
    let args = [
        "--no-dashboard",
        "--memory",
        "24G",
        "concurrency",
        "Qwen/Qwen3-8B",
        "--instances",
    ];
    let json = run_json_command(&[&args[..], &["--json"]].concat());
    let quants: Vec<String> = json["instances"]["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| r["quant"].as_str().expect("quant").to_string())
        .collect();
    assert!(!quants.is_empty());
    let out = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(args)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(out).expect("utf-8 output");
    assert!(text.contains("Separate-instance capacity - Qwen/Qwen3-8B"));
    assert!(text.contains("per instance"));
    for quant in &quants {
        assert!(
            text.lines()
                .any(|l| l.split_whitespace().next() == Some(quant.as_str())),
            "no row for {quant}"
        );
    }
}

#[test]
fn concurrency_instances_rejects_users_and_unrecognized_quant() {
    for extra in [vec!["--users", "2"], vec!["--quant", "q8_0"]] {
        Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args(["concurrency", "Qwen/Qwen3-8B", "--instances"])
            .args(&extra)
            .assert()
            .failure();
    }
}

#[test]
fn concurrency_instances_honors_global_context_cap() {
    let v = run_json_command(&[
        "--memory",
        "24",
        "--max-context",
        "8192",
        "concurrency",
        "Qwen/Qwen3-8B",
        "--instances",
        "--context",
        "32768",
        "--json",
    ]);
    let est = &v["instances"];
    assert_eq!(est["requested_context"], 32768);
    assert_eq!(est["effective_context"], 8192);
    assert_eq!(est["clamped"], true);
}

/// `--tp`, `--pp` and `--interconnect` describe how a cluster serves a model,
/// so `bench` refuses them without `--cluster` instead of dropping them.
#[test]
fn bench_refuses_cluster_layout_flags_without_cluster() {
    for flags in [&["--tp", "4"][..], &["--interconnect", "400GbE RoCE"][..]] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args(["bench", "some-model"])
            .args(flags)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(1), "{flags:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("llmfit --cluster bench"), "{stderr}");
    }
    // With no model the flags must not fall through to the bench TUI.
    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["bench", "--tp", "4"])
        .output()
        .expect("failed to run llmfit");
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("llmfit --cluster bench"));
    // --pp says nothing without --tp, a layout is per model, and neither
    // the layout does not apply to the quality or tool-call modes.
    for args in [
        &["bench", "m", "--pp", "2"][..],
        &["bench", "--all", "--tp", "4"][..],
        &["bench", "m", "--quality", "--tp", "4"][..],
        &["bench", "m", "--tool-calls", "--tp", "4"][..],
    ] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args(args)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
    }
}

/// Ported from #1240 (Michael J. Jabbour). Ollama serves from one machine,
/// so `--cluster bench` refuses it, and does so before `--share` starts
/// GitHub authentication or any endpoint is contacted.
#[cfg(unix)]
#[test]
fn cluster_bench_refuses_ollama_before_share_auth() {
    let (home, kubectl) = saved_b200_cluster("bench-ollama");
    for extra in [&[][..], &["--share"][..]] {
        let output = llmfit_with_home(&home, &kubectl)
            .env_remove("GITHUB_TOKEN")
            .env_remove("GH_TOKEN")
            .args(["--cluster", "bench", "some-model", "--provider", "ollama"])
            .args(extra)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(1), "{extra:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Ollama serves from one machine"),
            "{extra:?}: {stderr}"
        );
        assert!(!stderr.contains("--share:"), "{extra:?}: {stderr}");
    }
    let _ = fs::remove_dir_all(&home);
}

/// Ported from #1240 (Michael J. Jabbour). A layout or interconnect the
/// community validator would refuse stops the run before any endpoint is
/// contacted, instead of being cut short or rejected after sharing.
#[cfg(unix)]
#[test]
fn cluster_bench_refuses_bad_layout_flags_before_it_runs() {
    // Eight nodes of eight GPUs: 64 GPUs.
    let (home, kubectl) = saved_b200_cluster("bench-layout-flags");
    let overlong = "x".repeat(81);
    for (flags, expected) in [
        (
            &["--interconnect", "  "][..],
            "--interconnect must not be empty",
        ),
        (
            &["--interconnect", overlong.as_str()][..],
            "--interconnect must be at most 80 characters",
        ),
        (
            &["--tp", "128"][..],
            "needs 128 GPUs but the cluster has 64",
        ),
        (
            &["--tp", "8", "--pp", "9"][..],
            "needs 72 GPUs but the cluster has 64",
        ),
    ] {
        let output = llmfit_with_home(&home, &kubectl)
            // Nothing listens here: reaching the endpoint would fail differently.
            .args(["--cluster", "bench", "some-model", "--provider", "vllm"])
            .args(["--url", "http://127.0.0.1:9"])
            .args(flags)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(output.status.code(), Some(1), "{flags:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{flags:?}: {stderr}");
    }
    let _ = fs::remove_dir_all(&home);
}

/// A fixed profile small enough that the first catalogue model is too tight
/// for it, so the TooTight path can be asserted on any machine.
const TIGHT_PROFILE: &str = r#"{
  "schema_version": 1,
  "name": "test-tight",
  "hardware": {
    "total_ram_gb": 4.0,
    "unified_memory": true,
    "gpu_memory_bandwidth_gbps": 100.0,
    "gpu_compute_tflops_fp16": 10.0
  },
  "estimation": { "efficiency": 0.5 }
}"#;

/// Run `recommend` against a fixed bundled profile, so the ranking does not
/// depend on the machine running the tests.
fn recommend_on_rtx_4090(extra: &[&str]) -> Vec<u8> {
    Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .env_remove("LLAMA_CPP_PATH")
        .args(["--no-dashboard", "--json", "--profile", "nvidia-rtx-4090"])
        .args(extra)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone()
}

#[test]
fn recommend_models_ranks_only_the_listed_models() {
    // Take the top names from an unfiltered run so the test survives catalogue
    // updates, then ask for more of them than the default `-n 5`.
    let baseline = run_json_command(&[
        "--no-dashboard",
        "--json",
        "--profile",
        "nvidia-rtx-4090",
        "recommend",
        "-n",
        "8",
    ]);
    let listed: Vec<String> = models_array(&baseline)
        .iter()
        .filter_map(|model| model.get("name").and_then(Value::as_str))
        .map(str::to_string)
        .collect();
    assert!(
        listed.len() > 5,
        "expected more than the default page of models, got {listed:?}"
    );

    let json = recommend_on_rtx_4090(&["recommend", "--models", &listed.join(",")]);
    let json: Value = serde_json::from_slice(&json).expect("recommend --models did not emit JSON");
    let mut returned: Vec<String> = models_array(&json)
        .iter()
        .filter_map(|model| model.get("name").and_then(Value::as_str))
        .map(str::to_string)
        .collect();
    returned.sort();
    let mut expected = listed.clone();
    expected.sort();
    assert_eq!(
        returned, expected,
        "every listed model should come back and nothing else"
    );
}

#[test]
fn recommend_models_rejects_an_unknown_name_and_ignores_duplicates() {
    let baseline = recommend_on_rtx_4090(&["recommend", "-n", "1"]);
    let baseline: Value = serde_json::from_slice(&baseline).expect("recommend did not emit JSON");
    let known = models_array(&baseline)[0]["name"]
        .as_str()
        .expect("recommend output missing a model name")
        .to_string();

    let output = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args([
            "--no-dashboard",
            "--json",
            "--profile",
            "nvidia-rtx-4090",
            "recommend",
            "--models",
        ])
        .arg(format!("{known},definitely-not-a-model-xyz"))
        .output()
        .expect("failed to run llmfit");
    assert_eq!(output.status.code(), Some(1), "an unknown name must fail");
    let error: Value =
        serde_json::from_slice(&output.stdout).expect("error path did not emit JSON");
    assert_eq!(error["error"]["kind"], "unknown_model");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("definitely-not-a-model-xyz")),
        "the error should name the model it could not resolve: {error}"
    );

    let duplicated = recommend_on_rtx_4090(&["recommend", "--models", &format!("{known},{known}")]);
    let duplicated: Value =
        serde_json::from_slice(&duplicated).expect("recommend --models did not emit JSON");
    assert_eq!(
        models_array(&duplicated).len(),
        1,
        "a duplicate is not an error and must not be ranked twice"
    );
}

#[test]
fn recommend_models_rejects_a_list_with_no_names() {
    for empty in ["", ",", " , "] {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .args([
                "--no-dashboard",
                "--json",
                "--profile",
                "nvidia-rtx-4090",
                "recommend",
                "--models",
            ])
            .arg(empty)
            .output()
            .expect("failed to run llmfit");
        assert_eq!(
            output.status.code(),
            Some(1),
            "--models {empty:?} must fail instead of ranking the whole catalog"
        );
        let error: Value =
            serde_json::from_slice(&output.stdout).expect("error path did not emit JSON");
        assert_eq!(error["error"]["kind"], "empty_model_list");
        assert!(
            error["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("--models")),
            "the error should name the flag it rejected: {error}"
        );
    }
}

#[test]
fn recommend_models_shows_a_too_tight_model_unless_min_fit_is_given() {
    // A GGUF model, because the tight profile below runs on the host's
    // backend: the RTX 4090 profile ranks CUDA-only formats (AWQ, GPTQ) first,
    // and Metal on a macOS runner cannot run those at all.
    let baseline = recommend_on_rtx_4090(&["recommend", "-n", "30"]);
    let baseline: Value = serde_json::from_slice(&baseline).expect("recommend did not emit JSON");
    let known = models_array(&baseline)
        .iter()
        .find(|m| m["format"] == "gguf")
        .and_then(|m| m["name"].as_str())
        .expect("recommend on an RTX 4090 found no GGUF model in its top 30")
        .to_string();

    let profiles = unique_temp_dir("tight-profile");
    fs::create_dir_all(&profiles).expect("create profile scratch dir");
    let profile_path = profiles.join("test-tight.json");
    fs::write(&profile_path, TIGHT_PROFILE).expect("write tight profile");

    let run = |extra: &[&str]| -> Value {
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .env("LLMFIT_HARDWARE_PROFILES", &profiles)
            .args([
                "--no-dashboard",
                "--json",
                "--codes",
                "--profile",
                "test-tight",
                "recommend",
                "--models",
            ])
            .arg(known.clone())
            .args(extra)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        serde_json::from_slice(&output).expect("recommend did not emit JSON")
    };

    let defaulted = run(&[]);
    let models = models_array(&defaulted);
    assert_eq!(
        models.len(),
        1,
        "a listed model is shown even when it is too tight: {defaulted}"
    );
    assert_eq!(models[0]["name"], known.as_str());
    assert_eq!(
        models[0]["fit_level"], "too_tight",
        "the profile should make this model too tight: {defaulted}"
    );

    let filtered = run(&["--min-fit", "marginal"]);
    assert!(
        models_array(&filtered).is_empty(),
        "an explicit --min-fit still drops the too-tight model: {filtered}"
    );
}

/// `--engine sglang` names the cluster fit. The split and the memory figures
/// stay on the vLLM rules SGLang inherited, so they match a plan with no flag.
/// Linux-only: the config directory is redirected with XDG_CONFIG_HOME.
#[cfg(target_os = "linux")]
#[test]
fn cluster_engine_names_sglang_and_defaults_to_vllm() {
    let root = unique_temp_dir("cluster-engine");
    let config_dir = root.join("llmfit");
    fs::create_dir_all(&config_dir).expect("config dir");
    fs::write(
        config_dir.join("cluster.toml"),
        r#"version = 1
name = "test"
head_ip = "10.0.0.1"
ray_port = 8265

[[nodes]]
hostname = "a"
ip = "10.0.0.1"
gpu_name = "H100"
gpu_vram_gb = 80.0
total_ram_gb = 512.0
cpu_cores = 64
gpu_count = 1
backend = "cuda"
"#,
    )
    .expect("cluster.toml");

    let info = |engine: Option<&str>| {
        let mut args = vec!["--no-dashboard", "--cluster", "--json"];
        if let Some(engine) = engine {
            args.extend(["--engine", engine]);
        }
        args.extend(["info", "meta-llama/Llama-3.1-8B-Instruct"]);
        let output = Command::cargo_bin("llmfit")
            .expect("failed to locate llmfit test binary")
            .env("XDG_CONFIG_HOME", &root)
            .env("HOME", &root)
            .args(&args)
            .output()
            .expect("run llmfit");
        assert!(
            output.status.success(),
            "{args:?} failed ({:?}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).expect("info did not emit JSON")
    };

    let sglang = info(Some("sglang"));
    let vllm = info(None);
    let unknown = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["--engine", "no-such"])
        .output()
        .expect("run llmfit");
    let refused = Command::cargo_bin("llmfit")
        .expect("failed to locate llmfit test binary")
        .args(["--engine", "sglang", "info", "m"])
        .output()
        .expect("run llmfit");
    let _ = fs::remove_dir_all(&root);

    let sglang_model = &sglang["models"][0];
    let vllm_model = &vllm["models"][0];
    assert_eq!(sglang_model["cluster_engine"], "sglang");
    assert!(
        sglang_model["notes"].to_string().contains("SGLang"),
        "notes should name SGLang: {}",
        sglang_model["notes"]
    );
    assert_eq!(vllm_model["cluster_engine"], "vllm");
    let vllm_notes = vllm_model["notes"].to_string();
    assert!(
        vllm_notes.contains("vLLM"),
        "a default cluster fit still names vLLM: {vllm_notes}"
    );
    assert!(
        !vllm_notes.contains("SGLang"),
        "a default cluster fit must not name SGLang: {vllm_notes}"
    );
    assert_eq!(sglang_model["tp_size"], vllm_model["tp_size"]);
    assert_eq!(sglang_model["pp_size"], vllm_model["pp_size"]);
    assert_eq!(
        sglang_model["memory_required_gb"], vllm_model["memory_required_gb"],
        "SGLang reuses the vLLM split, so the memory figure does not change"
    );

    assert!(
        !unknown.status.success(),
        "an unknown engine is a clap error"
    );
    assert!(
        String::from_utf8_lossy(&unknown.stderr).contains("unknown engine"),
        "{}",
        String::from_utf8_lossy(&unknown.stderr)
    );
    assert!(
        !refused.status.success(),
        "--engine without a cluster fit is an error"
    );
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("cluster plan and cluster place"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
}
