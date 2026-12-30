use llmfit_core::fit::{
    CalcConfig, FitLevel, InferenceRuntime, ModelFit, SortColumn, rank_models_by_fit_opts_col,
};
use llmfit_core::hardware::{GpuBackend, SystemSpecs};
use llmfit_core::models::{KvQuant, LlmModel, ModelDatabase, UseCase};
use llmfit_core::plan::{PlanRequest, estimate_model_plan_with_config};
use llmfit_core::providers::{
    DockerModelRunnerProvider, LlamaCppProvider, LmStudioProvider, MlxProvider, ModelProvider,
    OllamaProvider, RamaLamaProvider, VllmProvider,
};
use rmcp::handler::server::{router::tool::ToolRouter, wrapper::Parameters};
use rmcp::{ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::serve_shared;

// --- Tool input schemas ---

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct RecommendModelsParams {
    /// Maximum number of models to return (default: 10)
    pub limit: Option<usize>,
    /// Filter by use case: general, coding, reasoning, chat, multimodal, embedding
    pub use_case: Option<String>,
    /// Minimum fit level: perfect, good, marginal
    pub min_fit: Option<String>,
    /// Filter by runtime: mlx, llamacpp, vllm, bitnetcpp
    pub runtime: Option<String>,
    /// Filter by license string
    pub license: Option<String>,
    /// Sort by: score, tps, params, mem, ctx, date
    pub sort: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct SearchModelsParams {
    /// Search query (matches model name, provider, parameters, use case)
    pub query: String,
    /// Maximum number of results to return (default: 10)
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct PlanHardwareParams {
    /// Model name to plan for
    pub model: String,
    /// Context window size (default: 8192)
    pub context: Option<u32>,
    /// Quantization level (e.g. Q4_K_M, Q8_0)
    pub quant: Option<String>,
    /// Target tokens per second
    pub target_tps: Option<f64>,
    /// KV cache quantization: fp16, fp8, q8_0, q4_0, tq (default: fp16)
    pub kv_quant: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct EstimateConcurrencyParams {
    /// Model name to estimate for
    pub model: String,
    /// Quantization level (default: the best quant that fits)
    pub quant: Option<String>,
    /// KV cache quantization: fp16, fp8, q8_0, q4_0, tq (default: fp16)
    pub kv_quant: Option<String>,
    /// Context length per session (default: a ladder of common lengths)
    pub context: Option<u32>,
    /// Number of concurrent users to find the largest context for
    pub users: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct EstimateStorageParams {
    /// Number of distinct runnable models to keep (default: 3)
    pub keep: Option<usize>,
    /// Which models to keep: score (highest-ranked, default) or largest
    pub selection: Option<String>,
    /// Space for OS, apps and other files, e.g. 100G or 1TiB (default: 100G)
    pub os_reserve: Option<String>,
    /// Extra download space: auto (the largest selected model, default) or a size; 0 disables it
    pub scratch: Option<String>,
    /// Percentage of the suggested SSD capacity to keep free, 0-99 (default: 15)
    pub headroom: Option<u8>,
    /// Select only Perfect fits (default: Perfect, Good and Marginal)
    pub perfect: Option<bool>,
    /// Only models whose name, provider or parameter size match every word
    pub search: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub struct GetModelInfoParams {
    /// Model name, or a part of it that matches only one model
    pub model: String,
}

// --- Tool output types ---

#[derive(Serialize)]
struct RuntimeInfo {
    name: &'static str,
    installed: bool,
}

#[derive(Serialize)]
struct InstalledModel {
    name: String,
    runtime: String,
}

// --- MCP Server ---

#[derive(Clone)]
pub struct LlmfitMcpServer {
    specs: SystemSpecs,
    models: Vec<LlmModel>,
    context_limit: Option<u32>,
    /// Calculation parameters implied by `--profile`, or `None` when the
    /// server describes the machine it runs on (issue #969).
    calc_config: Option<CalcConfig>,
    node_name: String,
    tool_router: ToolRouter<Self>,
}

#[tool_handler]
impl ServerHandler for LlmfitMcpServer {}

#[tool_router]
impl LlmfitMcpServer {
    pub fn new(
        specs: SystemSpecs,
        models: Vec<LlmModel>,
        context_limit: Option<u32>,
        calc_config: Option<CalcConfig>,
        node_name: String,
    ) -> Self {
        Self {
            specs,
            models,
            context_limit,
            calc_config,
            node_name,
            tool_router: Self::tool_router(),
        }
    }

    /// Get this node's hardware specifications including RAM, GPU, CPU details
    #[tool(
        name = "get_system_specs",
        description = "Get hardware specs for this node (RAM, GPU, CPU)"
    )]
    async fn get_system_specs(&self) -> String {
        let result = serde_json::json!({
            "node": self.node_name,
            "system": serve_shared::system_json(&self.specs),
        });
        serde_json::to_string_pretty(&result).unwrap_or_default()
    }

    /// Recommend LLM models that fit this system's hardware
    #[tool(
        name = "recommend_models",
        description = "Recommend LLM models that fit this system's hardware, with optional filtering by use case, fit level, runtime, and license"
    )]
    async fn recommend_models(
        &self,
        params: Parameters<RecommendModelsParams>,
    ) -> Result<String, String> {
        let params = params.0;
        let error = |message: String| serde_json::json!({ "error": message }).to_string();
        let limit = params.limit.unwrap_or(10);
        let sort_column = parse_sort(params.sort.as_deref()).map_err(error)?;
        let min_fit = parse_min_fit(params.min_fit.as_deref()).map_err(error)?;
        let runtime_filter = parse_runtime(params.runtime.as_deref()).map_err(error)?;
        let use_case_filter = parse_use_case(params.use_case.as_deref()).map_err(error)?;

        // On Apple Silicon automatic selection is MLX, so a llama.cpp runtime
        // filter would match nothing. Pin llama.cpp for that filter so its
        // rows carry llama.cpp's own estimates (#1342).
        let pinned_rt = llmfit_core::fit::runtime_for_filter(&self.specs, runtime_filter);
        let mut fits = self.analyze_all_with(pinned_rt);

        if let Some(min) = min_fit {
            fits.retain(|f| fit_at_least(f.fit_level, min));
        } else {
            fits.retain(|f| f.fit_level != FitLevel::TooTight);
        }

        if let Some(rt) = runtime_filter {
            fits.retain(|f| f.runtime == rt);
            if pinned_rt.is_some() {
                fits.retain(|f| f.model.format == llmfit_core::models::ModelFormat::Gguf);
            }
        }

        if let Some(uc) = use_case_filter {
            let weights = self
                .calc_config
                .as_ref()
                .map(|c| c.scoring_weights)
                .unwrap_or_default();
            llmfit_core::fit::retain_use_case(&mut fits, uc, &self.specs, &weights);
        }

        if let Some(ref lic) = params.license {
            fits.retain(|f| llmfit_core::models::matches_license_filter(&f.model.license, lic));
        }

        let total = fits.len();
        let mut ranked = rank_models_by_fit_opts_col(fits, false, sort_column);
        ranked.truncate(limit);

        let result = serde_json::json!({
            "total_models": total,
            "returned_models": ranked.len(),
            "models": ranked.iter().map(serve_shared::fit_to_json).collect::<Vec<_>>(),
        });
        Ok(serde_json::to_string_pretty(&result).unwrap_or_default())
    }

    /// Search for models by name, provider, or use case
    #[tool(
        name = "search_models",
        description = "Search for LLM models by name, provider, or use case"
    )]
    async fn search_models(&self, params: Parameters<SearchModelsParams>) -> String {
        let params = params.0;
        let limit = params.limit.unwrap_or(10);
        let search_lower = params.query.to_lowercase();
        let terms: Vec<&str> = search_lower.split_whitespace().collect();

        let mut fits = self.analyze_all();
        fits.retain(|f| {
            let name = f.model.name.to_lowercase();
            let provider = f.model.provider.to_lowercase();
            let size = f.model.parameter_count.to_lowercase();
            let use_case = f.model.use_case.to_lowercase();
            let label = f.use_case.label().to_lowercase();
            terms.iter().all(|t| {
                name.contains(t)
                    || provider.contains(t)
                    || size.contains(t)
                    || use_case.contains(t)
                    || label.contains(t)
            })
        });
        fits.retain(|f| f.fit_level != FitLevel::TooTight);

        let total = fits.len();
        let mut ranked = rank_models_by_fit_opts_col(fits, false, SortColumn::Score);
        ranked.truncate(limit);

        let result = serde_json::json!({
            "query": params.query,
            "total_matches": total,
            "returned_models": ranked.len(),
            "models": ranked.iter().map(serve_shared::fit_to_json).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&result).unwrap_or_default()
    }

    /// Plan hardware requirements for running a specific model
    #[tool(
        name = "plan_hardware",
        description = "Plan hardware requirements for running a specific model at a given context window size"
    )]
    async fn plan_hardware(
        &self,
        params: Parameters<PlanHardwareParams>,
    ) -> Result<String, String> {
        let params = params.0;
        let model = self
            .models
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(&params.model));

        // An Err is sent as a tool error (isError: true), so the client does
        // not take the error object for a plan.
        let Some(model) = model else {
            return Err(serde_json::json!({
                "error": format!("model '{}' not found", params.model),
            })
            .to_string());
        };

        let kv_quant = match params.kv_quant.as_deref() {
            Some(s) => Some(KvQuant::parse(s).ok_or_else(|| {
                serde_json::json!({
                    "error": format!("Unsupported kv_quant '{s}'. Valid: fp16, fp8, q8_0, q4_0, tq")
                })
                .to_string()
            })?),
            None => None,
        };

        let request = PlanRequest {
            context: params.context.unwrap_or(8192),
            quant: params.quant,
            target_tps: params.target_tps,
            kv_quant,
        };

        let config = self.calc_config.clone().unwrap_or_default();
        match estimate_model_plan_with_config(model, &request, &self.specs, &config) {
            Ok(estimate) => serve_shared::plan_to_json(&estimate)
                .and_then(|plan| serde_json::to_string_pretty(&plan))
                .map_err(|e| serde_json::json!({ "error": e.to_string() }).to_string()),
            Err(e) => Err(serde_json::json!({ "error": e }).to_string()),
        }
    }

    /// Estimate how many concurrent sessions a model can serve on this hardware
    #[tool(
        name = "estimate_concurrency",
        description = "Estimate how many concurrent sessions of a model fit on this hardware at each context length, or the largest context for a number of users"
    )]
    async fn estimate_concurrency(
        &self,
        params: Parameters<EstimateConcurrencyParams>,
    ) -> Result<String, String> {
        let params = params.0;
        let error = |message: String| serde_json::json!({ "error": message }).to_string();
        if let Some(q) = params.quant.as_deref()
            && !llmfit_core::models::quant_is_recognized(q)
        {
            return Err(error(format!(
                "unrecognized quant '{q}': expected a known label such as Q4_K_M, Q6_K, Q8_0, or mlx-4bit"
            )));
        }
        if params.context == Some(0) || params.users == Some(0) {
            return Err(error(
                "context and users must be positive integers".to_string(),
            ));
        }
        let kv = match params.kv_quant.as_deref() {
            Some(s) => KvQuant::parse(s).ok_or_else(|| {
                error(format!(
                    "Unsupported kv_quant '{s}'. Valid: fp16, fp8, q8_0, q4_0, tq"
                ))
            })?,
            None => KvQuant::Fp16,
        };
        let Some(model) = self
            .models
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(&params.model))
        else {
            return Err(error(format!("model '{}' not found", params.model)));
        };

        let fit = llmfit_core::analysis::analyze_with_optional_config(
            model,
            &self.specs,
            self.context_limit,
            self.calc_config.as_ref(),
        );
        let quant = params.quant.unwrap_or_else(|| fit.best_quant.clone());
        let contexts: Vec<u32> = match params.context {
            Some(c) => vec![c],
            None => llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.to_vec(),
        };
        let estimate = llmfit_core::concurrency::estimate_fit_concurrency(
            &fit,
            &self.specs,
            &quant,
            kv,
            &contexts,
            self.context_limit,
        );

        let result = serde_json::json!({
            "model": fit.model.name,
            "run_mode": serve_shared::run_mode_code(fit.run_mode),
            "fit_level": serve_shared::fit_level_code(fit.fit_level),
            "target_users": params.users,
            "max_context_for_target": params.users.and_then(|u| estimate.max_context_for(u)),
            "estimate": estimate,
        });
        Ok(serde_json::to_string_pretty(&result).unwrap_or_default())
    }

    /// Estimate the disk needed to keep a library of runnable models
    #[tool(
        name = "estimate_storage",
        description = "Estimate the SSD size needed to keep a library of models that run on this hardware, at their selected quants"
    )]
    async fn estimate_storage(
        &self,
        params: Parameters<EstimateStorageParams>,
    ) -> Result<String, String> {
        let params = params.0;
        let error = |message: String| serde_json::json!({ "error": message }).to_string();
        let request = serve_shared::storage_request(
            params.keep,
            params.selection.as_deref(),
            params.os_reserve.as_deref(),
            params.scratch.as_deref(),
            params.headroom,
            params.perfect,
        )
        .map_err(error)?;
        let mut fits = self.analyze_all();
        match params.search.as_deref().map(str::trim) {
            Some("") => return Err(error("search must not be empty".to_string())),
            Some(search) => serve_shared::retain_catalog_search(&mut fits, search),
            None => {}
        }
        let estimate = llmfit_core::storage::estimate_storage(fits, &request).map_err(error)?;
        let storage = serve_shared::storage_to_json(&estimate).map_err(|e| error(e.to_string()))?;

        let result = serde_json::json!({
            "system": serve_shared::system_json(&self.specs),
            "storage": storage,
        });
        Ok(serde_json::to_string_pretty(&result).unwrap_or_default())
    }

    /// Get one model's details and how it fits this hardware
    #[tool(
        name = "get_model_info",
        description = "Get one model's details and how it fits this hardware (memory, best quant, run mode, speed, score), by name or a part of it that matches only one model"
    )]
    async fn get_model_info(
        &self,
        params: Parameters<GetModelInfoParams>,
    ) -> Result<String, String> {
        let mut fits = self.analyze_all();
        let idx = crate::find_fit_index_by_selector(&fits, &params.0.model)
            .map_err(|e| serde_json::json!({ "error": e }).to_string())?;
        let result = serde_json::json!({
            "system": serve_shared::system_json(&self.specs),
            "models": [serve_shared::fit_to_json(&fits.swap_remove(idx))],
        });
        Ok(serde_json::to_string_pretty(&result).unwrap_or_default())
    }

    /// Check which inference runtimes are installed and available
    #[tool(
        name = "get_runtimes",
        description = "Check which local inference runtimes (Ollama, MLX, llama.cpp, vLLM, etc.) are installed"
    )]
    async fn get_runtimes(&self) -> String {
        let mut set = tokio::task::JoinSet::new();
        set.spawn_blocking(|| RuntimeInfo {
            name: "ollama",
            installed: OllamaProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "mlx",
            installed: MlxProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "llamacpp",
            installed: LlamaCppProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "docker_model_runner",
            installed: DockerModelRunnerProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "lmstudio",
            installed: LmStudioProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "vllm",
            installed: VllmProvider::new().is_available(),
        });
        set.spawn_blocking(|| RuntimeInfo {
            name: "ramalama",
            installed: RamaLamaProvider::new().detect_with_installed().0,
        });

        let mut runtimes = Vec::new();
        while let Some(result) = set.join_next().await {
            if let Ok(info) = result {
                runtimes.push(info);
            }
        }

        let result = serde_json::json!({ "runtimes": runtimes });
        serde_json::to_string_pretty(&result).unwrap_or_default()
    }

    /// List models currently installed in local inference runtimes
    #[tool(
        name = "get_installed_models",
        description = "List models currently installed in local inference runtimes (Ollama, MLX, llama.cpp, etc.)"
    )]
    async fn get_installed_models(&self) -> String {
        let mut set = tokio::task::JoinSet::new();
        set.spawn_blocking(|| {
            let p = OllamaProvider::new();
            ("ollama", p.is_available(), p.installed_models())
        });
        set.spawn_blocking(|| {
            let p = MlxProvider::new();
            ("mlx", p.is_available(), p.installed_models())
        });
        set.spawn_blocking(|| {
            let p = LlamaCppProvider::new();
            ("llamacpp", p.is_available(), p.installed_models())
        });
        set.spawn_blocking(|| {
            let p = DockerModelRunnerProvider::new();
            (
                "docker_model_runner",
                p.is_available(),
                p.installed_models(),
            )
        });
        set.spawn_blocking(|| {
            let p = LmStudioProvider::new();
            ("lmstudio", p.is_available(), p.installed_models())
        });
        set.spawn_blocking(|| {
            let p = VllmProvider::new();
            ("vllm", p.is_available(), p.installed_models())
        });
        set.spawn_blocking(|| {
            let p = RamaLamaProvider::new();
            let (available, installed, _) = p.detect_with_installed();
            ("ramalama", available, installed)
        });

        let mut detected = Vec::new();
        while let Some(result) = set.join_next().await {
            if let Ok((name, available, installed)) = result
                && available
            {
                detected.push((name, installed));
            }
        }

        let models = installed_models_from_results(detected);
        let result = serde_json::json!({ "models": models });
        serde_json::to_string_pretty(&result).unwrap_or_default()
    }
}

impl LlmfitMcpServer {
    fn analyze_all(&self) -> Vec<ModelFit> {
        self.analyze_all_with(None)
    }

    fn analyze_all_with(&self, forced_runtime: Option<InferenceRuntime>) -> Vec<ModelFit> {
        let is_apple_silicon = self.specs.backend == GpuBackend::Metal && self.specs.unified_memory;
        let mut fits: Vec<ModelFit> =
            llmfit_core::analysis::rankable_models(&self.models, &self.specs)
                .map(|m| {
                    llmfit_core::analysis::analyze_with_optional_config_and_runtime(
                        m,
                        &self.specs,
                        self.context_limit,
                        self.calc_config.as_ref(),
                        forced_runtime,
                    )
                })
                .collect();
        llmfit_core::analysis::annotate_measured(&mut fits, &self.specs);

        if !is_apple_silicon {
            fits.retain(|f| !f.model.is_mlx_only());
        }

        fits
    }
}

fn installed_models_from_results(
    results: Vec<(&'static str, std::collections::HashSet<String>)>,
) -> Vec<InstalledModel> {
    results
        .into_iter()
        .flat_map(|(runtime, models)| {
            models.into_iter().map(move |name| InstalledModel {
                name,
                runtime: runtime.to_string(),
            })
        })
        .collect()
}

// --- Entry point ---

pub fn run_mcp_server(
    overrides: &super::HardwareOverrides,
    context_limit: Option<u32>,
) -> Result<(), String> {
    let (specs, calc_config) = super::detect_specs_and_config(overrides);
    let db = ModelDatabase::new();
    let models = db.get_all_models().clone();
    let node_name = std::env::var("HOSTNAME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "unknown-node".to_string());

    let server = LlmfitMcpServer::new(specs, models, context_limit, calc_config, node_name);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start tokio runtime: {e}"))?;

    runtime.block_on(async move {
        let transport = rmcp::transport::io::stdio();
        let service = server
            .serve(transport)
            .await
            .map_err(|e| format!("MCP server error: {e}"))?;
        service
            .waiting()
            .await
            .map_err(|e| format!("MCP server terminated: {e}"))?;
        Ok(())
    })
}

// --- Helper parsers ---

fn parse_sort(raw: Option<&str>) -> Result<SortColumn, String> {
    let Some(raw) = raw else {
        return Ok(SortColumn::Score);
    };
    match raw.trim().to_lowercase().as_str() {
        "score" => Ok(SortColumn::Score),
        "tps" | "tokens" | "throughput" => Ok(SortColumn::Tps),
        "params" | "parameters" => Ok(SortColumn::Params),
        "mem" | "memory" | "mem_pct" => Ok(SortColumn::MemPct),
        "ctx" | "context" => Ok(SortColumn::Ctx),
        "date" | "release" => Ok(SortColumn::ReleaseDate),
        "use" | "use_case" => Ok(SortColumn::UseCase),
        _ => Err(format!(
            "invalid sort '{raw}': use score, tps, params, mem, ctx, date or use_case"
        )),
    }
}

fn parse_min_fit(raw: Option<&str>) -> Result<Option<FitLevel>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw.trim().to_lowercase().as_str() {
        "perfect" => Ok(Some(FitLevel::Perfect)),
        "good" => Ok(Some(FitLevel::Good)),
        "marginal" => Ok(Some(FitLevel::Marginal)),
        _ => Err(format!(
            "invalid min_fit '{raw}': use perfect, good or marginal"
        )),
    }
}

fn parse_runtime(raw: Option<&str>) -> Result<Option<InferenceRuntime>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw.trim().to_lowercase().as_str() {
        "mlx" => Ok(Some(InferenceRuntime::Mlx)),
        "llamacpp" | "llama.cpp" | "llama_cpp" => Ok(Some(InferenceRuntime::LlamaCpp)),
        "vllm" => Ok(Some(InferenceRuntime::Vllm)),
        "bitnetcpp" | "bitnet.cpp" | "bitnet" => Ok(Some(InferenceRuntime::BitNet)),
        _ => Err(format!(
            "invalid runtime '{raw}': use mlx, llamacpp, vllm or bitnetcpp"
        )),
    }
}

fn parse_use_case(raw: Option<&str>) -> Result<Option<UseCase>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    match raw.trim().to_lowercase().as_str() {
        "coding" | "code" => Ok(Some(UseCase::Coding)),
        "reasoning" | "reason" => Ok(Some(UseCase::Reasoning)),
        "chat" => Ok(Some(UseCase::Chat)),
        "multimodal" | "vision" => Ok(Some(UseCase::Multimodal)),
        "embedding" | "embed" => Ok(Some(UseCase::Embedding)),
        "general" => Ok(Some(UseCase::General)),
        _ => Err(format!(
            "invalid use_case '{raw}': use general, coding, reasoning, chat, multimodal or embedding"
        )),
    }
}

fn fit_at_least(actual: FitLevel, minimum: FitLevel) -> bool {
    let rank = |fit: FitLevel| match fit {
        FitLevel::Perfect => 3,
        FitLevel::Good => 2,
        FitLevel::Marginal => 1,
        FitLevel::TooTight => 0,
    };
    rank(actual) >= rank(minimum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::handler::server::tool::IntoCallToolResult;
    use rmcp::model::CallToolResponse;
    use serde_json::Value;

    fn test_server() -> LlmfitMcpServer {
        server_with(SystemSpecs::detect(), None)
    }

    #[test]
    fn plan_json_reports_disk_size_at_the_requested_quant() {
        let server = server_with(unified_specs(), None);
        let expected = server
            .models
            .iter()
            .find(|m| m.name == "openai/gpt-oss-120b")
            .expect("fixture model")
            .estimate_disk_gb("Q8_0");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let output = runtime.block_on(server.plan_hardware(Parameters(PlanHardwareParams {
            model: "openai/gpt-oss-120b".to_string(),
            context: Some(8192),
            quant: Some("q8_0".to_string()),
            target_tps: None,
            kv_quant: None,
        })));
        let json: Value = serde_json::from_str(&output.expect("plan")).expect("plan JSON");
        assert_eq!(json["quantization"], "Q8_0");
        // serde_json parses floats fast, not exactly: without its
        // `float_roundtrip` feature a value can come back one ULP off
        // (126.43295434560001 parses as 126.4329543456), so compare with a
        // tolerance rather than bit-for-bit.
        let disk = json["disk_size_gb"].as_f64().expect("numeric disk size");
        assert!(
            (disk - expected).abs() <= 1e-9 * expected.abs(),
            "disk_size_gb {disk} != {expected}"
        );
    }

    #[test]
    fn plan_errors_are_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let plan = |model: &str, context: Option<u32>, quant: Option<&str>| {
            runtime.block_on(server.plan_hardware(Parameters(PlanHardwareParams {
                model: model.to_string(),
                context,
                quant: quant.map(str::to_string),
                target_tps: None,
                kv_quant: None,
            })))
        };
        for result in [
            plan("no/such-model", None, None),
            plan("openai/gpt-oss-120b", None, Some("bogus")),
            plan("openai/gpt-oss-120b", Some(0), None),
        ] {
            let err = result.clone().expect_err("plan should fail");
            let json: Value = serde_json::from_str(&err).expect("error JSON");
            assert!(json["error"].is_string(), "{json}");
            let call = result.into_call_tool_result().expect("tool result");
            assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
        }
    }

    #[test]
    fn plan_hardware_accepts_kv_quant_and_reports_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let plan = |kv_quant: Option<&str>| {
            runtime.block_on(server.plan_hardware(Parameters(PlanHardwareParams {
                model: "openai/gpt-oss-120b".to_string(),
                context: Some(8192),
                quant: Some("q8_0".to_string()),
                target_tps: None,
                kv_quant: kv_quant.map(str::to_string),
            })))
        };

        let default_json: Value =
            serde_json::from_str(&plan(None).expect("default plan")).expect("plan JSON");
        let q8_json: Value =
            serde_json::from_str(&plan(Some("q8_0")).expect("q8_0 plan")).expect("plan JSON");
        assert_eq!(q8_json["kv_quant"], "q8_0");
        assert_eq!(q8_json["current"]["run_mode"], "gpu");
        assert_eq!(q8_json["current"]["run_mode_label"], "GPU");
        let cpu_path = &q8_json["run_paths"][2];
        assert_eq!(cpu_path["path"], "cpu_only");
        // The verdict sits near a threshold, so accept either side of it.
        let verdict = (&cpu_path["fit_level"], &cpu_path["fit_label"]);
        assert!(
            verdict == (&"marginal".into(), &"Marginal".into())
                || verdict == (&"too_tight".into(), &"Too Tight".into()),
            "{cpu_path}"
        );
        let default_ram = default_json["minimum"]["ram_gb"]
            .as_f64()
            .expect("numeric default ram");
        let q8_ram = q8_json["minimum"]["ram_gb"]
            .as_f64()
            .expect("numeric q8_0 ram");
        assert!(
            q8_ram < default_ram,
            "q8_0 ram {q8_ram} should be smaller than fp16 ram {default_ram}"
        );

        let result = plan(Some("bogus"));
        let err = result.clone().expect_err("bogus kv_quant should fail");
        let json: Value = serde_json::from_str(&err).expect("error JSON");
        assert!(
            json["error"].as_str().is_some_and(|e| e.contains("bogus")),
            "{json}"
        );
        let call = result.into_call_tool_result().expect("tool result");
        assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
    }

    #[test]
    fn recommend_rejects_unknown_filters_as_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let recommend = |field: &str, value: &str| {
            let mut params = RecommendModelsParams {
                limit: None,
                use_case: None,
                min_fit: None,
                runtime: None,
                license: None,
                sort: None,
            };
            let slot = match field {
                "use_case" => &mut params.use_case,
                "min_fit" => &mut params.min_fit,
                "runtime" => &mut params.runtime,
                _ => &mut params.sort,
            };
            *slot = Some(value.to_string());
            runtime.block_on(server.recommend_models(Parameters(params)))
        };
        for (field, value) in [
            ("use_case", "cooking"),
            ("min_fit", "excellent"),
            ("runtime", "ollama"),
            ("sort", "name"),
        ] {
            let result = recommend(field, value);
            let err = result.clone().expect_err(field);
            let json: Value = serde_json::from_str(&err).expect("error JSON");
            assert!(
                json["error"].as_str().is_some_and(|e| e.contains(value)),
                "{json}"
            );
            let call = result.into_call_tool_result().expect("tool result");
            assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
        }
        for (field, value) in [
            ("use_case", "Coding"),
            ("min_fit", "good"),
            ("runtime", "llama.cpp"),
            ("sort", "tps"),
        ] {
            recommend(field, value).expect(field);
        }
    }

    #[test]
    fn estimate_storage_matches_the_storage_estimate_and_reports_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let estimate = |keep: Option<usize>,
                        selection: Option<&str>,
                        os_reserve: Option<&str>,
                        search: Option<&str>| {
            runtime.block_on(server.estimate_storage(Parameters(EstimateStorageParams {
                keep,
                selection: selection.map(str::to_string),
                os_reserve: os_reserve.map(str::to_string),
                scratch: Some("0".to_string()),
                headroom: Some(10),
                perfect: None,
                search: search.map(str::to_string),
            })))
        };

        let output = estimate(Some(2), None, Some("50G"), None).expect("estimate");
        let json: Value = serde_json::from_str(&output).expect("estimate JSON");
        let request =
            serve_shared::storage_request(Some(2), None, Some("50G"), Some("0"), Some(10), None)
                .expect("request");
        let expected =
            llmfit_core::storage::estimate_storage(server.analyze_all(), &request).expect("core");
        // Parse both sides so floats take the same JSON round trip.
        let expected_json = serve_shared::storage_to_json(&expected)
            .expect("storage JSON")
            .to_string();
        let expected: Value = serde_json::from_str(&expected_json).expect("core JSON");
        assert_eq!(json["storage"], expected);
        assert_eq!(json["storage"]["keep_requested"], 2);
        assert_eq!(json["storage"]["os_reserve_gb"], 50.0);
        assert!(json["system"].is_object());

        for result in [
            estimate(Some(0), None, None, None),
            estimate(None, Some("smallest"), None, None),
            estimate(None, None, Some("lots"), None),
            estimate(None, None, None, Some("  ")),
        ] {
            let call = result.into_call_tool_result().expect("tool result");
            assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
        }
    }

    fn server_with(specs: SystemSpecs, calc_config: Option<CalcConfig>) -> LlmfitMcpServer {
        LlmfitMcpServer::new(
            specs,
            ModelDatabase::new().get_all_models().clone(),
            None,
            calc_config,
            "test-node".to_string(),
        )
    }

    /// A fixed 128 GB unified-memory box, so estimator assertions don't depend
    /// on whatever hardware the test happens to run on.
    fn unified_specs() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 128.0,
            available_ram_gb: 120.0,
            total_cpu_cores: 16,
            cpu_name: "Test CPU".to_string(),
            has_gpu: true,
            gpu_vram_gb: Some(128.0),
            total_gpu_vram_gb: Some(128.0),
            gpu_available_gb: None,
            gpu_name: Some("Test Unified GPU".to_string()),
            gpu_count: 1,
            unified_memory: true,
            backend: GpuBackend::Rocm,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        }
    }

    /// The M2 Max / 32 GB from #1342, so the Apple Silicon runtime filter can
    /// be exercised without a Mac.
    fn apple_silicon_specs() -> SystemSpecs {
        SystemSpecs {
            total_ram_gb: 32.0,
            available_ram_gb: 28.32,
            total_cpu_cores: 12,
            cpu_name: "Apple M2 Max".to_string(),
            gpu_vram_gb: Some(32.0),
            total_gpu_vram_gb: Some(32.0),
            gpu_available_gb: Some(24.96),
            gpu_name: Some("Apple M2 Max".to_string()),
            unified_memory: true,
            backend: GpuBackend::Metal,
            ..unified_specs()
        }
    }

    /// On Apple Silicon, `recommend_models` with runtime=llamacpp must return
    /// GGUF rows estimated for llama.cpp instead of an empty list (#1342).
    #[test]
    fn recommend_models_llamacpp_runtime_filter_works_on_apple_silicon() {
        let server = server_with(apple_silicon_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let output = runtime
            .block_on(server.recommend_models(Parameters(RecommendModelsParams {
                limit: Some(100000),
                use_case: None,
                min_fit: None,
                runtime: Some("llamacpp".to_string()),
                license: None,
                sort: None,
            })))
            .expect("recommend");
        let json: Value = serde_json::from_str(&output).expect("recommend JSON");
        let models = json["models"].as_array().expect("models");
        assert!(
            !models.is_empty(),
            "runtime=llamacpp returned no models on Apple Silicon"
        );
        for model in models {
            assert_eq!(model["runtime"], "llamacpp", "{model}");
            assert_eq!(model["format"], "gguf", "{model}");
            let quant = model["best_quant"].as_str().unwrap_or_default();
            assert!(!quant.starts_with("mlx-"), "{model}");
        }
        assert!(
            models.iter().any(|m| m["name"] == "Qwen/Qwen3-8B"),
            "Qwen/Qwen3-8B missing from the llama.cpp recommendations"
        );
    }

    /// MCP clients rank from `analyze_all`, so the sanitization gate has to
    /// hold here too — an agent must not be handed a speculative-decoding
    /// draft head that the CLI hides (issue #969, problem 3).
    #[test]
    fn analyze_all_excludes_sanitization_demoted_entries() {
        let db = ModelDatabase::new();
        let demoted: std::collections::HashSet<&str> = db
            .get_all_models()
            .iter()
            .filter(|m| m.is_sanitization_demoted())
            .map(|m| m.name.as_str())
            .collect();
        assert!(
            !demoted.is_empty(),
            "catalog has no demoted entries to hide"
        );

        let fits = server_with(unified_specs(), None).analyze_all();

        assert!(!fits.is_empty(), "expected some ranked fits");
        let leaked: Vec<&str> = fits
            .iter()
            .map(|f| f.model.name.as_str())
            .filter(|name| demoted.contains(name))
            .collect();
        assert!(leaked.is_empty(), "demoted models reached MCP: {leaked:?}");
    }

    /// A profile's bandwidth has to reach the estimator, not just the reported
    /// capacity, or MCP publishes this host's speeds under the profile's name.
    #[test]
    fn analyze_all_estimates_from_the_profile_config() {
        let config = CalcConfig {
            gpu_bandwidth_gbps_override: Some(777.0),
            ..CalcConfig::default()
        };

        let bandwidths: Vec<f64> = server_with(unified_specs(), Some(config))
            .analyze_all()
            .iter()
            .filter_map(|f| f.estimate_basis.gpu_bandwidth_gbps)
            .collect();

        assert!(
            !bandwidths.is_empty() && bandwidths.iter().all(|bw| *bw == 777.0),
            "every GPU-path estimate should use the profile bandwidth, got {bandwidths:?}"
        );
    }

    #[test]
    fn runtime_discovery_includes_ramalama() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime should build");
        let output = runtime.block_on(test_server().get_runtimes());
        let value: Value = serde_json::from_str(&output).expect("runtime output should be JSON");
        let runtimes = value
            .get("runtimes")
            .and_then(Value::as_array)
            .expect("runtime output should contain an array");

        assert!(
            runtimes
                .iter()
                .any(|runtime| { runtime.get("name").and_then(Value::as_str) == Some("ramalama") })
        );
    }

    #[test]
    fn installed_model_discovery_returns_json_when_providers_are_unavailable() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime should build");
        let output = runtime.block_on(test_server().get_installed_models());
        let value: Value =
            serde_json::from_str(&output).expect("installed model output should be JSON");
        let models = value
            .get("models")
            .and_then(Value::as_array)
            .expect("installed model output should contain an array");

        assert!(models.iter().all(|model| {
            model.get("name").and_then(Value::as_str).is_some()
                && model.get("runtime").and_then(Value::as_str).is_some()
        }));
    }

    #[test]
    fn installed_model_discovery_preserves_ramalama_model_identity() {
        let models = installed_models_from_results(vec![(
            "ramalama",
            std::collections::HashSet::from(["model-x".to_string()]),
        )]);

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].runtime, "ramalama");
        assert_eq!(models[0].name, "model-x");
    }

    #[tokio::test]
    async fn cluster_concurrency_includes_kv_copies_in_the_user_limit() {
        let specs = SystemSpecs {
            cluster_mode: true,
            cluster_node_count: 1,
            cluster_node_gpu_counts: vec![4],
            gpu_count: 4,
            gpu_vram_gb: Some(24.0),
            total_gpu_vram_gb: Some(96.0),
            unified_memory: false,
            ..unified_specs()
        };
        let output = server_with(specs, None)
            .estimate_concurrency(Parameters(EstimateConcurrencyParams {
                model: "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4".to_string(),
                quant: None,
                kv_quant: None,
                context: None,
                users: Some(40),
            }))
            .await
            .expect("estimate");
        let json: Value = serde_json::from_str(&output).unwrap();
        // Two KV heads on four ranks cost 2.5 GiB per session, not 1.25.
        let ladder = json["estimate"]["ladder"].as_array().unwrap();
        let slot = ladder
            .iter()
            .find(|s| s["requested_context"] == 65536)
            .unwrap();
        assert_eq!(slot["per_session_kv_gb"], 2.5);
        assert_eq!(json["max_context_for_target"], 32768);
    }

    #[test]
    fn estimate_concurrency_reports_the_ladder_and_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let estimate = |model: &str, kv_quant: Option<&str>, context: Option<u32>| {
            runtime.block_on(
                server.estimate_concurrency(Parameters(EstimateConcurrencyParams {
                    model: model.to_string(),
                    quant: None,
                    kv_quant: kv_quant.map(str::to_string),
                    context,
                    users: Some(4),
                })),
            )
        };

        let output = estimate("openai/gpt-oss-120b", None, None).expect("estimate");
        let json: Value = serde_json::from_str(&output).expect("estimate JSON");
        assert_eq!(json["model"], "openai/gpt-oss-120b");
        assert_eq!(json["target_users"], 4);
        assert!(json["run_mode"].is_string());
        let ladder = json["estimate"]["ladder"].as_array().expect("ladder");
        assert_eq!(
            ladder.len(),
            llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.len()
        );
        let best_for_four = ladder
            .iter()
            .filter(|s| s["max_sessions"].as_u64().unwrap() >= 4)
            .filter_map(|s| s["effective_context"].as_u64())
            .max()
            .expect("a context that fits 4 users");
        assert_eq!(json["max_context_for_target"], best_for_four);

        for result in [
            estimate("no/such-model", None, None),
            estimate("openai/gpt-oss-120b", Some("int3"), None),
            estimate("openai/gpt-oss-120b", None, Some(0)),
        ] {
            let call = result.into_call_tool_result().expect("tool result");
            assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
        }
    }

    #[test]
    fn search_models_matches_every_word() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let output = runtime.block_on(server.search_models(Parameters(SearchModelsParams {
            query: "qwen 7b".to_string(),
            limit: Some(50),
        })));
        let json: Value = serde_json::from_str(&output).expect("search JSON");
        let models = json["models"].as_array().expect("models");
        assert!(!models.is_empty(), "no models for \"qwen 7b\": {json}");
        for m in models {
            let fields =
                format!("{} {} {}", m["name"], m["provider"], m["parameter_count"]).to_lowercase();
            assert!(fields.contains("qwen") && fields.contains("7b"), "{fields}");
        }
    }

    #[test]
    fn get_model_info_returns_the_ranked_fit_and_reports_tool_errors() {
        let server = server_with(unified_specs(), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let info = |model: &str| {
            runtime.block_on(server.get_model_info(Parameters(GetModelInfoParams {
                model: model.to_string(),
            })))
        };

        let expected = server
            .analyze_all()
            .into_iter()
            .find(|f| f.model.name == "openai/gpt-oss-120b")
            .expect("fixture model");
        let json: Value =
            serde_json::from_str(&info("OpenAI/GPT-OSS-120B").expect("info")).expect("info JSON");
        assert_eq!(
            json["models"],
            serde_json::json!([serve_shared::fit_to_json(&expected)])
        );
        assert_eq!(json["system"], serve_shared::system_json(&server.specs));

        for result in [info("no/such-model"), info("qwen"), info(" ")] {
            let call = result.into_call_tool_result().expect("tool result");
            assert!(matches!(call, CallToolResponse::Complete(r) if r.is_error == Some(true)));
        }
    }
}
