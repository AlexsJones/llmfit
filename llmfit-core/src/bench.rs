//! LLM inference benchmarking against Ollama and OpenAI-compatible endpoints.
//!
//! Measures tokens per second (TPS), total latency, and Ollama prompt eval
//! duration using real inference requests.

use std::time::{Duration, Instant};

use crate::providers::{
    OpenAiEndpointIdentity, fetch_openai_model_list, lmstudio_api_key, lmstudio_loaded_models,
    lmstudio_native_models, lmstudio_url, openai_model_ids,
};

/// Results from a single benchmark run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchRun {
    /// Legacy JSON field for Ollama prompt eval duration in milliseconds.
    /// OpenAI-compatible providers return `None`.
    pub ttft_ms: Option<f64>,
    /// Output tokens per second.
    pub tps: f64,
    /// Total request latency in milliseconds.
    pub total_ms: f64,
    /// Number of prompt tokens processed.
    pub prompt_tokens: u32,
    /// Number of output tokens generated.
    pub output_tokens: u32,
}

/// Aggregated benchmark results across multiple runs.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchResult {
    pub model: String,
    pub provider: String,
    /// The engine the user declared, for the `openai_compat` provider only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<DeclaredEngine>,
    pub runs: Vec<BenchRun>,
    pub summary: BenchSummary,
}

/// Statistical summary of benchmark runs.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BenchSummary {
    pub num_runs: usize,
    /// Mean prompt eval duration. The legacy JSON key is retained for compatibility.
    pub avg_ttft_ms: Option<f64>,
    pub avg_tps: f64,
    pub min_tps: f64,
    pub max_tps: f64,
    pub avg_total_ms: f64,
    pub avg_output_tokens: f64,
}

/// Upper bound for a plausible measured decode rate. Local inference runs far
/// below this; higher values come from degenerate timings, e.g. one token with
/// a `eval_duration` of a few microseconds (#1038).
pub const MAX_PLAUSIBLE_TPS: f64 = 10_000.0;

/// Whether a tok/s value can be used as a measurement.
pub fn is_plausible_tps(tps: f64) -> bool {
    tps.is_finite() && tps > 0.0 && tps <= MAX_PLAUSIBLE_TPS
}

// ── Declared engines (`--provider openai_compat`) ──────────────────

/// Provider value for an OpenAI-compatible server that llmfit does not
/// detect. The user declares the engine, and its results are labelled
/// `name version` on the leaderboard.
pub const OPENAI_COMPAT_PROVIDER: &str = "openai_compat";

/// Names a declared engine cannot take: every provider value of the
/// community schema, and the other spellings `--provider` accepts for them.
/// A runtime llmfit knows is benchmarked under its own provider.
const RESERVED_ENGINE_NAMES: &[&str] = &[
    "ollama",
    "vllm",
    "ferrum",
    "lmstudio",
    "lm-studio",
    "mlx",
    "llamacpp",
    "llama.cpp",
    "llama-server",
    OPENAI_COMPAT_PROVIDER,
];

/// Longest engine name or version a result may carry (the community schema
/// enforces the same bound).
const MAX_ENGINE_FIELD_CHARS: usize = 64;

/// Longest repository URL a result may carry (the community schema enforces
/// the same bound).
const MAX_ENGINE_REPOSITORY_CHARS: usize = 200;

/// An engine the user declared for an `openai_compat` benchmark.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DeclaredEngine {
    pub name: String,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repository: Option<String>,
}

impl DeclaredEngine {
    /// Check and trim what the user declared.
    pub fn new(name: &str, version: &str, repository: Option<&str>) -> Result<Self, String> {
        let name = name.trim();
        let version = version.trim();
        if engine_name_key(name).is_empty() {
            return Err("--engine-name must contain a letter or a digit".to_string());
        }
        if version.is_empty() {
            return Err("--engine-version must not be empty".to_string());
        }
        if name.chars().count() > MAX_ENGINE_FIELD_CHARS
            || version.chars().count() > MAX_ENGINE_FIELD_CHARS
        {
            return Err(format!(
                "--engine-name and --engine-version take at most {MAX_ENGINE_FIELD_CHARS} characters"
            ));
        }
        if is_reserved_engine_name(name) {
            return Err(format!(
                "--engine-name '{name}' names a provider llmfit already benchmarks; \
                 use --provider for it instead of openai_compat"
            ));
        }
        let repository = repository.map(str::trim).filter(|r| !r.is_empty());
        if let Some(repo) = repository {
            if !(repo.starts_with("https://") || repo.starts_with("http://")) {
                return Err(format!("--engine-repo '{repo}' must be an http(s) URL"));
            }
            if repo.chars().count() > MAX_ENGINE_REPOSITORY_CHARS {
                return Err(format!(
                    "--engine-repo takes at most {MAX_ENGINE_REPOSITORY_CHARS} characters"
                ));
            }
        }
        Ok(Self {
            name: name.to_string(),
            version: version.to_string(),
            repository: repository.map(str::to_string),
        })
    }

    /// Leaderboard label: `name version`.
    pub fn label(&self) -> String {
        format!("{} {}", self.name, self.version)
    }
}

/// Names compare without case and punctuation, so `LLaMA.cpp` and
/// `llama-cpp` both meet `llamacpp`.
fn engine_name_key(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Whether `name` is taken by a provider llmfit knows.
pub fn is_reserved_engine_name(name: &str) -> bool {
    let key = engine_name_key(name);
    RESERVED_ENGINE_NAMES
        .iter()
        .any(|reserved| engine_name_key(reserved) == key)
}

/// Leaderboard label of a stored or community result: the declared engine
/// (`name version`) for `openai_compat`, the provider value otherwise.
pub fn result_label(result: &serde_json::Value) -> String {
    let provider = result["provider"].as_str().unwrap_or("");
    if provider == OPENAI_COMPAT_PROVIDER
        && let Some(name) = result["engine"]["name"].as_str()
    {
        let version = result["engine"]["version"].as_str().unwrap_or("");
        return format!("{name} {version}").trim_end().to_string();
    }
    provider.to_string()
}

/// Whether a result may become a measured value or a calibration anchor in
/// the fit table. Declared engines are leaderboard-only: what an engine with
/// its own speculative decoding or expert offload measures says nothing
/// about the runtimes the fit model estimates.
pub fn feeds_fit_estimates(provider: &str) -> bool {
    provider != OPENAI_COMPAT_PROVIDER
}

fn format_run_row(index: usize, run: &BenchRun) -> String {
    let prompt_eval = run
        .ttft_ms
        .map(|value| format!("{value:.0} ms"))
        .unwrap_or_else(|| "n/a".to_string());
    format!(
        "  {index:>3}  {tps:>6.1}   {prompt_eval:>11}  {latency:>5.0} ms  {tokens:>5}",
        tps = run.tps,
        latency = run.total_ms,
        tokens = run.output_tokens,
    )
}

impl BenchSummary {
    fn from_runs(runs: &[BenchRun]) -> Self {
        let n = runs.len() as f64;
        if runs.is_empty() {
            return BenchSummary {
                num_runs: 0,
                avg_ttft_ms: None,
                avg_tps: 0.0,
                min_tps: 0.0,
                max_tps: 0.0,
                avg_total_ms: 0.0,
                avg_output_tokens: 0.0,
            };
        }
        // Average only runs that reported prompt eval duration.
        let ttft_values: Vec<f64> = runs.iter().filter_map(|r| r.ttft_ms).collect();
        let avg_ttft_ms = if ttft_values.is_empty() {
            None
        } else {
            Some(ttft_values.iter().sum::<f64>() / ttft_values.len() as f64)
        };
        // Leave implausible rates out of the tok/s statistics so a single
        // degenerate run can't dominate the average.
        let tps_values: Vec<f64> = runs
            .iter()
            .map(|r| r.tps)
            .filter(|tps| is_plausible_tps(*tps))
            .collect();
        let (avg_tps, min_tps, max_tps) = if tps_values.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            (
                tps_values.iter().sum::<f64>() / tps_values.len() as f64,
                tps_values.iter().copied().fold(f64::INFINITY, f64::min),
                tps_values.iter().copied().fold(0.0_f64, f64::max),
            )
        };
        BenchSummary {
            num_runs: runs.len(),
            avg_ttft_ms,
            avg_tps,
            min_tps,
            max_tps,
            avg_total_ms: runs.iter().map(|r| r.total_ms).sum::<f64>() / n,
            avg_output_tokens: runs.iter().map(|r| r.output_tokens as f64).sum::<f64>() / n,
        }
    }
}

/// Test prompts of varying lengths for benchmarking.
const BENCH_PROMPTS: &[&str] = &[
    "Explain what a hash table is in 2 sentences.",
    "Write a Python function that checks if a string is a palindrome. Include a docstring.",
    "Compare and contrast TCP and UDP protocols. Cover reliability, ordering, speed, and common use cases. Be concise.",
    "You are a senior software engineer. Review this code and suggest improvements:\n\n```python\ndef fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n```",
];

// ── Ollama benchmarking ────────────────────────────────────────────

/// Ollama /api/generate response fields we care about.
/// Shared with `quality.rs` — both modules talk to the same endpoints.
#[derive(serde::Deserialize, Default)]
#[allow(dead_code)]
pub(crate) struct OllamaGenResponse {
    #[serde(default)]
    pub(crate) response: String,
    #[serde(default)]
    pub(crate) eval_count: Option<u64>,
    #[serde(default)]
    pub(crate) eval_duration: Option<u64>, // nanoseconds
    #[serde(default)]
    pub(crate) prompt_eval_count: Option<u64>,
    #[serde(default)]
    pub(crate) prompt_eval_duration: Option<u64>, // nanoseconds
    #[serde(default)]
    pub(crate) total_duration: Option<u64>, // nanoseconds
}

/// Benchmark a model via Ollama's /api/generate endpoint.
pub fn bench_ollama(
    base_url: &str,
    model: &str,
    num_runs: usize,
    on_progress: &dyn Fn(usize, usize),
) -> Result<BenchResult, String> {
    let url = format!("{}/api/generate", base_url.trim_end_matches('/'));
    let mut runs = Vec::with_capacity(num_runs);

    // Warmup request (don't count it)
    on_progress(0, num_runs);
    if let Err(e) = ollama_generate(&url, model, "Say hello.", 300) {
        return Err(format!(
            "Warmup request failed (is the model loaded?): {}",
            e
        ));
    }

    for i in 0..num_runs {
        on_progress(i + 1, num_runs);
        let prompt = BENCH_PROMPTS[i % BENCH_PROMPTS.len()];
        let run = ollama_generate(&url, model, prompt, 300)?;
        runs.push(run);
    }

    let summary = BenchSummary::from_runs(&runs);
    Ok(BenchResult {
        model: model.to_string(),
        provider: "ollama".to_string(),
        engine: None,
        runs,
        summary,
    })
}

fn ollama_generate(
    url: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<BenchRun, String> {
    let body = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "options": {
            "num_predict": max_tokens,
        }
    });

    let start = Instant::now();
    let resp = ureq::post(url)
        .config()
        .timeout_global(Some(Duration::from_secs(300)))
        .build()
        .send_json(&body)
        .map_err(|e| format!("Ollama request failed: {}", e))?;

    let resp_body: OllamaGenResponse = resp
        .into_body()
        .read_json()
        .map_err(|e| format!("Ollama JSON parse error: {}", e))?;

    // Stop the clock after the body is consumed: send_json returns at
    // headers, so stopping earlier excludes generation time (#1028).
    let total_wall = start.elapsed();

    // Ollama provides native timing in nanoseconds
    let prompt_tokens = resp_body.prompt_eval_count.unwrap_or(0) as u32;
    let output_tokens = resp_body.eval_count.unwrap_or(0) as u32;

    let ttft_ms = resp_body
        .prompt_eval_duration
        .map(|ns| ns as f64 / 1_000_000.0);

    let tps = ollama_tps(resp_body.eval_count, resp_body.eval_duration, total_wall);

    let total_ms = resp_body
        .total_duration
        .map(|ns| ns as f64 / 1_000_000.0)
        .unwrap_or(total_wall.as_secs_f64() * 1000.0);

    Ok(BenchRun {
        ttft_ms,
        tps,
        total_ms,
        prompt_tokens,
        output_tokens,
    })
}

/// Decode rate from Ollama's native timing, falling back to the wall clock.
///
/// A single token has no decode interval to time, and a near-zero
/// `eval_duration` divides into an impossible rate (#1038), so both use the
/// wall clock instead.
fn ollama_tps(eval_count: Option<u64>, eval_duration: Option<u64>, total_wall: Duration) -> f64 {
    if let (Some(count), Some(duration_ns)) = (eval_count, eval_duration)
        && count >= 2
        && duration_ns > 0
    {
        let tps = count as f64 / (duration_ns as f64 / 1_000_000_000.0);
        if tps <= MAX_PLAUSIBLE_TPS {
            return tps;
        }
    }

    let output_tokens = eval_count.unwrap_or(0);
    let wall_secs = total_wall.as_secs_f64();
    if output_tokens > 0 && wall_secs > 0.0 {
        output_tokens as f64 / wall_secs
    } else {
        0.0
    }
}

// ── OpenAI-compatible benchmarking (vLLM, MLX) ────────────────────

/// OpenAI-compatible chat completion response fields we care about.
/// Shared with `quality.rs` — both modules talk to the same endpoints.
#[derive(serde::Deserialize)]
#[allow(dead_code)]
pub(crate) struct ChatCompletionResponse {
    #[serde(default)]
    pub(crate) choices: Vec<ChatChoice>,
    #[serde(default)]
    pub(crate) usage: Option<ChatUsage>,
}

#[derive(serde::Deserialize)]
#[allow(dead_code)]
pub(crate) struct ChatChoice {
    #[serde(default)]
    pub(crate) finish_reason: Option<String>,
    #[serde(default)]
    pub(crate) message: Option<ChatMessage>,
}

#[derive(serde::Deserialize)]
#[allow(dead_code)]
pub(crate) struct ChatMessage {
    #[serde(default)]
    pub(crate) content: Option<String>,
}

#[derive(serde::Deserialize)]
pub(crate) struct ChatUsage {
    #[serde(default)]
    pub(crate) prompt_tokens: u32,
    #[serde(default)]
    pub(crate) completion_tokens: u32,
}

/// Benchmark a model via OpenAI-compatible /v1/chat/completions.
pub fn bench_openai_compat(
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    provider_name: &str,
    num_runs: usize,
    on_progress: &dyn Fn(usize, usize),
) -> Result<BenchResult, String> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let mut runs = Vec::with_capacity(num_runs);

    // Warmup
    on_progress(0, num_runs);
    if let Err(e) = openai_chat(&url, api_key, model, "Say hello.", 100) {
        return Err(format!(
            "Warmup request failed (is the endpoint reachable?): {}",
            e
        ));
    }

    for i in 0..num_runs {
        on_progress(i + 1, num_runs);
        let prompt = BENCH_PROMPTS[i % BENCH_PROMPTS.len()];
        let run = openai_chat(&url, api_key, model, prompt, 300)?;
        runs.push(run);
    }

    let summary = BenchSummary::from_runs(&runs);
    Ok(BenchResult {
        model: model.to_string(),
        provider: provider_name.to_string(),
        engine: None,
        runs,
        summary,
    })
}

fn openai_chat(
    url: &str,
    api_key: Option<&str>,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<BenchRun, String> {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": false,
    });

    let start = Instant::now();

    let mut req = ureq::post(url)
        .config()
        .timeout_global(Some(Duration::from_secs(300)))
        .build();
    if let Some(key) = api_key {
        req = req.header("Authorization", &format!("Bearer {}", key));
    }
    let resp = req
        .send_json(&body)
        .map_err(|e| format!("{} request failed: {}", url, e))?;

    let completion: ChatCompletionResponse = resp
        .into_body()
        .read_json()
        .map_err(|e| format!("JSON parse error: {}", e))?;

    // Stop the clock after the body is consumed: send_json returns at
    // headers, so stopping earlier excludes generation time (#1028).
    let total_wall = start.elapsed();

    let usage = completion.usage.unwrap_or(ChatUsage {
        prompt_tokens: 0,
        completion_tokens: 0,
    });

    let output_tokens = usage.completion_tokens;
    let prompt_tokens = usage.prompt_tokens;

    // This path does not provide a prompt eval duration.
    let total_ms = total_wall.as_secs_f64() * 1000.0;

    let tps = if output_tokens > 0 && total_wall.as_secs_f64() > 0.0 {
        output_tokens as f64 / total_wall.as_secs_f64()
    } else {
        0.0
    };

    Ok(BenchRun {
        ttft_ms: None,
        tps,
        total_ms,
        prompt_tokens,
        output_tokens,
    })
}

// ── Auto-detect and benchmark ──────────────────────────────────────

/// Which provider to benchmark against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchTarget {
    Ollama {
        url: String,
        model: String,
    },
    VLlm {
        url: String,
        model: String,
    },
    Ferrum {
        url: String,
        model: String,
    },
    Mlx {
        url: String,
        model: String,
    },
    LlamaCpp {
        url: String,
        model: String,
    },
    LmStudio {
        url: String,
        model: String,
    },
    /// An OpenAI-compatible server llmfit does not detect, named by the user.
    OpenAiCompat {
        url: String,
        model: String,
        engine: DeclaredEngine,
    },
}

impl BenchTarget {
    /// Provider label, as stored in benchmark results.
    pub fn provider(&self) -> &'static str {
        match self {
            BenchTarget::Ollama { .. } => "ollama",
            BenchTarget::VLlm { .. } => "vllm",
            BenchTarget::Ferrum { .. } => "ferrum",
            BenchTarget::Mlx { .. } => "mlx",
            BenchTarget::LlamaCpp { .. } => "llamacpp",
            BenchTarget::LmStudio { .. } => "lmstudio",
            BenchTarget::OpenAiCompat { .. } => OPENAI_COMPAT_PROVIDER,
        }
    }

    /// Model id, as the provider reports it.
    pub fn model(&self) -> &str {
        match self {
            BenchTarget::Ollama { model, .. }
            | BenchTarget::VLlm { model, .. }
            | BenchTarget::Ferrum { model, .. }
            | BenchTarget::Mlx { model, .. }
            | BenchTarget::LlamaCpp { model, .. }
            | BenchTarget::LmStudio { model, .. }
            | BenchTarget::OpenAiCompat { model, .. } => model,
        }
    }
}

/// Benchmark a discovered target while preserving its provider attribution.
pub fn benchmark_target(
    target: &BenchTarget,
    num_runs: usize,
    on_progress: &dyn Fn(usize, usize),
) -> Result<BenchResult, String> {
    match target {
        BenchTarget::Ollama { url, model } => bench_ollama(url, model, num_runs, on_progress),
        BenchTarget::VLlm { url, model } => {
            bench_openai_compat(url, None, model, "vllm", num_runs, on_progress)
        }
        BenchTarget::Ferrum { url, model } => {
            bench_openai_compat(url, None, model, "ferrum", num_runs, on_progress)
        }
        BenchTarget::Mlx { url, model } => {
            bench_openai_compat(url, None, model, "mlx", num_runs, on_progress)
        }
        BenchTarget::LlamaCpp { url, model } => {
            bench_openai_compat(url, None, model, "llamacpp", num_runs, on_progress)
        }
        BenchTarget::LmStudio { url, model } => bench_openai_compat(
            url,
            lmstudio_api_key().as_deref(),
            model,
            "lmstudio",
            num_runs,
            on_progress,
        ),
        BenchTarget::OpenAiCompat { url, model, engine } => {
            let mut result = bench_openai_compat(
                url,
                None,
                model,
                OPENAI_COMPAT_PROVIDER,
                num_runs,
                on_progress,
            )?;
            result.engine = Some(engine.clone());
            Ok(result)
        }
    }
}

/// Base URL for a running Ferrum server.
/// `FERRUM_HOST` is a full URL and defaults to Ferrum's default listen port.
pub fn ferrum_url() -> String {
    std::env::var("FERRUM_HOST")
        .ok()
        .filter(|host| !host.trim().is_empty())
        .map(|host| host.trim().trim_end_matches('/').to_string())
        .unwrap_or_else(|| "http://localhost:8000".to_string())
}

/// Base URL for a running llama-server instance.
/// `LLAMA_SERVER_HOST` (full URL) wins; otherwise localhost with
/// `LLAMA_SERVER_PORT` (default 8080, llama-server's own default).
pub fn llamacpp_url() -> String {
    if let Ok(host) = std::env::var("LLAMA_SERVER_HOST")
        && !host.trim().is_empty()
    {
        return host.trim().trim_end_matches('/').to_string();
    }
    let port = std::env::var("LLAMA_SERVER_PORT").unwrap_or_else(|_| "8080".to_string());
    format!("http://localhost:{}", port)
}

/// Positively identify a llama-server instance via its `/props` endpoint.
/// llama.cpp serves it; MLX and vLLM return 404, which disambiguates
/// llama-server from `mlx_lm.server` on the shared default port 8080.
pub fn probe_llamacpp(base_url: &str) -> bool {
    ureq::get(&format!("{}/props", base_url.trim_end_matches('/')))
        .config()
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .call()
        .is_ok()
}

#[derive(Debug, PartialEq, Eq)]
struct EndpointKey {
    scheme: String,
    host: String,
    port: Option<u16>,
    path: String,
    query: Option<String>,
}

/// Build a comparison-only endpoint identity without resolving DNS. Loopback
/// spellings are equivalent; schemes, non-default ports, paths, and queries
/// remain significant.
fn endpoint_key(raw_url: &str) -> Option<EndpointKey> {
    let uri = raw_url.trim().parse::<http::Uri>().ok()?;
    let scheme = uri.scheme_str()?.to_ascii_lowercase();
    let authority = uri.authority()?;
    // `http::Uri` accepts userinfo and syntactically present ports that do not
    // fit in a u16. Keep those URLs distinct rather than canonicalizing away
    // authentication or treating an invalid port as the scheme default.
    let authority_text = authority.as_str();
    if authority_text.contains('@') {
        return None;
    }
    let raw_host = authority.host();
    let port = match authority_text.strip_prefix(raw_host)? {
        "" => match scheme.as_str() {
            "http" => Some(80),
            "https" => Some(443),
            _ => None,
        },
        suffix => Some(suffix.strip_prefix(':')?.parse::<u16>().ok()?),
    };
    let host = raw_host.trim_matches(['[', ']']);
    let is_loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .ok()
            .is_some_and(|address| address.is_loopback());
    let host = if is_loopback {
        "loopback".to_string()
    } else {
        host.to_ascii_lowercase()
    };
    let path = uri.path().trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path }.to_string();

    Some(EndpointKey {
        scheme,
        host,
        port,
        path,
        query: uri.query().map(str::to_owned),
    })
}

fn endpoint_urls_match(left: &str, right: &str) -> bool {
    match (endpoint_key(left), endpoint_key(right)) {
        (Some(left), Some(right)) => left == right,
        _ => left.trim().trim_end_matches('/') == right.trim().trim_end_matches('/'),
    }
}

fn push_unique_endpoint_url(urls: &mut Vec<String>, candidate: String) {
    if !urls
        .iter()
        .any(|existing| endpoint_urls_match(existing, &candidate))
    {
        urls.push(candidate);
    }
}

fn openai_bench_urls() -> Vec<String> {
    let mut urls = vec![crate::providers::vllm_url()];
    push_unique_endpoint_url(&mut urls, ferrum_url());
    urls
}

fn identified_openai_models(
    base_url: &str,
    timeout: Duration,
) -> Result<(OpenAiEndpointIdentity, Vec<String>), String> {
    let (list, identity) = fetch_openai_model_list(base_url, timeout)
        .ok_or_else(|| format!("Cannot read {}/v1/models", base_url.trim_end_matches('/')))?;
    let models = openai_model_ids(&list).map(str::to_owned).collect();
    Ok((identity, models))
}

fn choose_model(models: &[String], hint: Option<&str>) -> Result<String, String> {
    if models.is_empty() {
        return Err("No models loaded".to_string());
    }

    let Some(hint) = hint else {
        return Ok(models[0].clone());
    };

    // Prefer an exact tag over a substring match, and never fall back to an
    // unrelated model: results would be attributed to the wrong model.
    let hint_lower = hint.to_lowercase();
    models
        .iter()
        .find(|model| model.to_lowercase() == hint_lower)
        .or_else(|| {
            models
                .iter()
                .find(|model| model.to_lowercase().contains(&hint_lower))
        })
        .cloned()
        .ok_or_else(|| {
            format!(
                "Model '{}' not found. Available models: {}",
                hint,
                models.join(", ")
            )
        })
}

fn target_for_identity(
    identity: OpenAiEndpointIdentity,
    url: String,
    model: String,
) -> Option<BenchTarget> {
    match identity {
        OpenAiEndpointIdentity::Vllm => Some(BenchTarget::VLlm { url, model }),
        OpenAiEndpointIdentity::Ferrum => Some(BenchTarget::Ferrum { url, model }),
        _ => None,
    }
}

fn auto_detect_openai_target(urls: &[String], hint: Option<&str>) -> Option<BenchTarget> {
    urls.iter().find_map(|url| {
        let (identity, models) = identified_openai_models(url, Duration::from_secs(5)).ok()?;
        let model = choose_model(&models, hint).ok()?;
        target_for_identity(identity, url.clone(), model)
    })
}

fn discover_openai_targets(urls: &[String]) -> Vec<BenchTarget> {
    let mut targets = Vec::new();
    let mut probed_urls: Vec<&str> = Vec::new();
    for url in urls {
        if probed_urls
            .iter()
            .any(|probed| endpoint_urls_match(probed, url))
        {
            continue;
        }
        probed_urls.push(url);
        let Ok((identity, models)) = identified_openai_models(url, Duration::from_secs(3)) else {
            continue;
        };
        for model in models {
            if let Some(target) = target_for_identity(identity, url.clone(), model) {
                targets.push(target);
            }
        }
    }
    targets
}

/// Auto-detect available providers and pick the best one to benchmark.
pub fn auto_detect_target(model_hint: Option<&str>) -> Result<BenchTarget, String> {
    // vLLM and Ferrum share port 8000 by default, so classify the endpoint
    // from positive `owned_by` evidence instead of assigning it by port.
    if let Some(target) = auto_detect_openai_target(&openai_bench_urls(), model_hint) {
        return Ok(target);
    }

    // Check Ollama
    let ollama_url = crate::providers::ollama_bench_url();
    // Errors from running providers, reported if no provider has the model.
    let mut provider_errors = Vec::new();
    if ureq::get(&format!("{}/api/tags", ollama_url))
        .config()
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .call()
        .is_ok()
    {
        match detect_ollama_model(&ollama_url, model_hint) {
            Ok(model_name) => {
                return Ok(BenchTarget::Ollama {
                    url: ollama_url,
                    model: model_name,
                });
            }
            Err(error) => provider_errors.push(format!("Ollama: {error}")),
        }
    }

    let lmstudio_url = lmstudio_url();
    if let Some(models) = list_lmstudio_models(&lmstudio_url) {
        match choose_model(&models, model_hint) {
            Ok(model_name) => {
                return Ok(BenchTarget::LmStudio {
                    url: lmstudio_url,
                    model: model_name,
                });
            }
            Err(error) => provider_errors.push(format!("LM Studio: {error}")),
        }
    }

    // Check llama-server before MLX: both default to port 8080, but only
    // llama.cpp answers /props, so it can be identified positively.
    let llama_url = llamacpp_url();
    if probe_llamacpp(&llama_url) {
        match list_openai_models(&llama_url).and_then(|models| choose_model(&models, model_hint)) {
            Ok(model_name) => {
                return Ok(BenchTarget::LlamaCpp {
                    url: llama_url,
                    model: normalize_llamacpp_model_id(&model_name),
                });
            }
            Err(error) => provider_errors.push(format!("llama-server: {error}")),
        }
    }

    // Check MLX
    let mlx_url =
        std::env::var("MLX_LM_HOST").unwrap_or_else(|_| "http://localhost:8080".to_string());
    if ureq::get(&format!("{}/v1/models", mlx_url))
        .config()
        .timeout_global(Some(Duration::from_secs(2)))
        .build()
        .call()
        .is_ok()
    {
        match list_openai_models(&mlx_url).and_then(|models| choose_model(&models, model_hint)) {
            Ok(model_name) => {
                return Ok(BenchTarget::Mlx {
                    url: mlx_url,
                    model: model_name,
                });
            }
            Err(error) => provider_errors.push(format!("MLX: {error}")),
        }
    }

    if provider_errors.is_empty() {
        Err(
            "No inference provider found. Start Ollama, vLLM, Ferrum, LM Studio, MLX, or llama-server first."
                .to_string(),
        )
    } else {
        Err(provider_errors.join("; "))
    }
}

/// Discover all available models across all providers.
pub fn discover_all_targets() -> Vec<BenchTarget> {
    discover_targets(true)
}

/// Discover the models that run on this machine: `discover_all_targets`
/// without Ollama's cloud-hosted models, which say nothing about the local
/// hardware.
pub fn discover_local_targets() -> Vec<BenchTarget> {
    discover_targets(false)
}

fn discover_targets(ollama_cloud: bool) -> Vec<BenchTarget> {
    let ollama_url = crate::providers::ollama_bench_url();
    let llama_url = llamacpp_url();
    let mlx_url =
        std::env::var("MLX_LM_HOST").unwrap_or_else(|_| "http://localhost:8080".to_string());
    discover_targets_at(
        &openai_bench_urls(),
        &ollama_url,
        &lmstudio_url(),
        &llama_url,
        &mlx_url,
        ollama_cloud,
    )
}

fn identified_openai_claims_url(targets: &[BenchTarget], candidate_url: &str) -> bool {
    targets.iter().any(|target| match target {
        BenchTarget::VLlm { url, .. }
        | BenchTarget::Ferrum { url, .. }
        | BenchTarget::LmStudio { url, .. } => endpoint_urls_match(url, candidate_url),
        _ => false,
    })
}

fn discover_targets_at(
    openai_urls: &[String],
    ollama_url: &str,
    lmstudio_url: &str,
    llama_url: &str,
    mlx_url: &str,
    ollama_cloud: bool,
) -> Vec<BenchTarget> {
    let mut targets = discover_openai_targets(openai_urls);

    // Check Ollama
    if let Ok(models) = list_ollama_models(ollama_url, ollama_cloud) {
        for model in models {
            targets.push(BenchTarget::Ollama {
                url: ollama_url.to_string(),
                model,
            });
        }
    }

    if !identified_openai_claims_url(&targets, lmstudio_url)
        && let Some(models) = list_lmstudio_models(lmstudio_url)
    {
        for model in models {
            targets.push(BenchTarget::LmStudio {
                url: lmstudio_url.to_string(),
                model,
            });
        }
    }

    // Check llama-server before MLX: both default to port 8080, but only
    // llama.cpp answers /props, so it can be identified positively. Do not
    // probe a URL already claimed by vLLM, Ferrum, or LM Studio.
    let llamacpp_found =
        !identified_openai_claims_url(&targets, llama_url) && probe_llamacpp(llama_url);
    if llamacpp_found && let Ok(models) = list_llamacpp_models(llama_url) {
        for model in models {
            targets.push(BenchTarget::LlamaCpp {
                url: llama_url.to_string(),
                model,
            });
        }
    }

    // Check MLX (skip if the llama-server probe already claimed this URL,
    // e.g. both on the default port 8080)
    if !identified_openai_claims_url(&targets, mlx_url)
        && !(llamacpp_found && endpoint_urls_match(mlx_url, llama_url))
        && let Ok(models) = list_openai_models(mlx_url)
    {
        for model in models {
            targets.push(BenchTarget::Mlx {
                url: mlx_url.to_string(),
                model,
            });
        }
    }

    targets
}

fn list_openai_models(base_url: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/v1/models", base_url);
    let resp = ureq::get(&url)
        .config()
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .call()
        .map_err(|e| format!("{}", e))?;

    let body: serde_json::Value = resp.into_body().read_json().map_err(|e| format!("{}", e))?;
    let models = body
        .get("data")
        .and_then(|d: &serde_json::Value| d.as_array())
        .ok_or("no data")?;

    Ok(models
        .iter()
        .filter_map(|m| {
            m.get("id")
                .and_then(|i: &serde_json::Value| i.as_str())
                .map(|s| s.to_string())
        })
        .collect())
}

/// List models reported by llama.cpp, removing local GGUF paths from IDs.
fn list_llamacpp_models(base_url: &str) -> Result<Vec<String>, String> {
    list_openai_models(base_url).map(|models| {
        models
            .into_iter()
            .map(|model| normalize_llamacpp_model_id(&model))
            .collect()
    })
}

fn list_lmstudio_models(base_url: &str) -> Option<Vec<String>> {
    lmstudio_native_models(
        base_url,
        lmstudio_api_key().as_deref(),
        Duration::from_secs(3),
    )
    .map(lmstudio_loaded_models)
}

/// Tags Ollama lists; `include_cloud` keeps its cloud-hosted models.
fn list_ollama_models(base_url: &str, include_cloud: bool) -> Result<Vec<String>, String> {
    let url = format!("{}/api/tags", base_url);
    let resp = ureq::get(&url)
        .config()
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .call()
        .map_err(|e| format!("{}", e))?;

    #[derive(serde::Deserialize)]
    struct Tags {
        models: Vec<M>,
    }
    #[derive(serde::Deserialize)]
    struct M {
        name: String,
        #[serde(default)]
        size: u64,
    }

    let tags: Tags = resp.into_body().read_json().map_err(|e| format!("{}", e))?;
    Ok(tags
        .models
        .into_iter()
        .filter(|m| include_cloud || !crate::providers::is_ollama_cloud_model(&m.name, m.size))
        .map(|m| m.name)
        .collect())
}

/// Detect model from a given base URL (OpenAI-compatible /v1/models).
pub fn detect_model_from_url(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    detect_openai_model(base_url, hint)
}

/// Model served by a declared OpenAI-compatible engine: an exact name wins
/// over a partial one, and a name the server does not list is an error rather
/// than a benchmark of some other model.
pub fn detect_openai_compat_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    let base = base_url.trim_end_matches('/');
    let models =
        list_openai_models(base).map_err(|e| format!("Cannot read {base}/v1/models: {e}"))?;
    choose_model(&models, hint)
}

/// Detect a model only after the endpoint positively identifies as vLLM.
pub fn detect_vllm_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    detect_identified_openai_model(base_url, hint, OpenAiEndpointIdentity::Vllm, "vLLM")
}

/// Detect a model only after the endpoint positively identifies as Ferrum.
pub fn detect_ferrum_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    detect_identified_openai_model(base_url, hint, OpenAiEndpointIdentity::Ferrum, "Ferrum")
}

pub fn detect_lmstudio_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    let models = list_lmstudio_models(base_url).ok_or_else(|| {
        format!(
            "Endpoint at {} did not identify as LM Studio",
            base_url.trim_end_matches('/')
        )
    })?;
    choose_model(&models, hint)
}

fn detect_identified_openai_model(
    base_url: &str,
    hint: Option<&str>,
    expected: OpenAiEndpointIdentity,
    provider: &str,
) -> Result<String, String> {
    let (identity, models) = identified_openai_models(base_url, Duration::from_secs(5))?;
    if identity != expected {
        return Err(format!(
            "Endpoint at {} did not identify as {}",
            base_url.trim_end_matches('/'),
            provider
        ));
    }
    choose_model(&models, hint)
}

/// llama-server reports the value passed to `--model` as its OpenAI model ID.
/// When that value is a local GGUF path, retain only its filename so benchmark
/// results do not expose local filesystem details or fragment model grouping.
fn normalize_llamacpp_model_id(model_id: &str) -> String {
    let is_gguf = model_id.to_ascii_lowercase().ends_with(".gguf");
    let has_separator = model_id.contains(std::path::MAIN_SEPARATOR)
        || (std::path::MAIN_SEPARATOR != '/' && model_id.contains('/'))
        || (std::path::MAIN_SEPARATOR != '\\' && model_id.contains('\\'));

    if is_gguf && has_separator {
        model_id
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(model_id)
            .to_string()
    } else {
        model_id.to_string()
    }
}

fn detect_openai_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    let url = format!("{}/v1/models", base_url);
    let resp = ureq::get(&url)
        .config()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .call()
        .map_err(|e| format!("Cannot reach {}: {}", url, e))?;

    let body: serde_json::Value = resp
        .into_body()
        .read_json()
        .map_err(|e| format!("JSON error: {}", e))?;

    let models = body
        .get("data")
        .and_then(|d: &serde_json::Value| d.as_array())
        .ok_or("No models found")?;

    if models.is_empty() {
        return Err("No models loaded".to_string());
    }

    // If hint provided, find matching model
    if let Some(hint) = hint {
        let hint_lower = hint.to_lowercase();
        for m in models {
            if let Some(id) = m.get("id").and_then(|i: &serde_json::Value| i.as_str())
                && id.to_lowercase().contains(&hint_lower)
            {
                return Ok(id.to_string());
            }
        }
    }

    // Return first model
    models[0]
        .get("id")
        .and_then(|i: &serde_json::Value| i.as_str())
        .map(|s| s.to_string())
        .ok_or("Model has no id".to_string())
}

fn detect_ollama_model(base_url: &str, hint: Option<&str>) -> Result<String, String> {
    let url = format!("{}/api/tags", base_url);
    let resp = ureq::get(&url)
        .config()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .call()
        .map_err(|e| format!("Cannot reach Ollama: {}", e))?;

    #[derive(serde::Deserialize)]
    struct Tags {
        models: Vec<Model>,
    }
    #[derive(serde::Deserialize)]
    struct Model {
        name: String,
    }

    let tags: Tags = resp
        .into_body()
        .read_json()
        .map_err(|e| format!("JSON error: {}", e))?;

    if tags.models.is_empty() {
        return Err("No models installed in Ollama".to_string());
    }

    let names: Vec<String> = tags.models.into_iter().map(|m| m.name).collect();
    choose_model(&names, hint)
}

// ── Display helpers ────────────────────────────────────────────────

impl BenchResult {
    pub fn display(&self) {
        println!();
        println!("  === Benchmark Results ===");
        println!("  Model:    {}", self.model);
        match &self.engine {
            Some(engine) => println!("  Provider: {} ({})", self.provider, engine.label()),
            None => println!("  Provider: {}", self.provider),
        }
        println!("  Runs:     {}", self.summary.num_runs);
        println!();
        println!(
            "  TPS:      {:.1} avg  ({:.1} min / {:.1} max)",
            self.summary.avg_tps, self.summary.min_tps, self.summary.max_tps
        );
        if let Some(prompt_eval) = self.summary.avg_ttft_ms {
            println!("  prompt eval: {:.0} ms avg", prompt_eval);
        } else {
            println!("  prompt eval: n/a");
        }
        println!("  Latency:  {:.0} ms avg", self.summary.avg_total_ms);
        println!(
            "  Output:   {:.0} tokens avg",
            self.summary.avg_output_tokens
        );
        println!();

        // Per-run breakdown
        println!("  Run  TPS      prompt eval  Latency  Tokens");
        println!("  ───  ───────  ───────────  ───────  ──────");
        for (i, run) in self.runs.iter().enumerate() {
            println!("{}", format_run_row(i + 1, run));
        }
        println!();
    }

    pub fn display_json(&self) {
        let json = serde_json::json!({
            "benchmark": {
                "model": self.model,
                "provider": self.provider,
                "summary": self.summary,
                "runs": self.runs,
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).expect("JSON serialization failed")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FERRUM_MODELS_FIXTURE: &str = r#"{"data":[{"id":"ferrum","owned_by":"ferrum"}]}"#;
    const VLLM_MODELS_FIXTURE: &str = r#"{"object":"list","data":[{"id":"facebook/opt-125m","object":"model","created":1788290125,"owned_by":"vllm","root":"facebook/opt-125m","parent":null,"max_model_len":512}]}"#;
    const UNKNOWN_MODELS_FIXTURE: &str = r#"{"data":[{"id":"foreign-model"}]}"#;
    /// `/api/v0/models` shape; the first entry is a captured LM Studio 0.4.23 response.
    /// The not-loaded and embeddings entries were added by hand and not checked live.
    const LM_STUDIO_MODELS_FIXTURE: &str = r#"{"data":[{"id":"qwen3-1.7b-mlx","object":"model","type":"llm","publisher":"lmstudio-community","arch":"qwen3","compatibility_type":"mlx","quantization":"4bit","state":"loaded","max_context_length":40960},{"id":"google/gemma-3-4b","object":"model","type":"vlm","publisher":"lmstudio-community","arch":"gemma3","compatibility_type":"gguf","quantization":"Q4_K_M","state":"not-loaded","max_context_length":131072},{"id":"text-embedding-nomic-embed-text-v1.5","object":"model","type":"embeddings","publisher":"nomic-ai","arch":"nomic-bert","compatibility_type":"gguf","quantization":"Q4_K_M","state":"loaded","max_context_length":2048}],"object":"list"}"#;
    const CHAT_COMPLETION_FIXTURE: &str = r#"{"choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#;

    fn read_fixture_request(reader: impl std::io::Read) -> std::io::Result<Vec<u8>> {
        use std::io::{BufRead, BufReader, Error, ErrorKind, Read};

        let mut reader = BufReader::new(reader);
        let mut request = Vec::new();
        let mut content_length = 0;
        loop {
            let start = request.len();
            if reader.read_until(b'\n', &mut request)? == 0 {
                return Err(Error::from(ErrorKind::UnexpectedEof));
            }
            let line = std::str::from_utf8(&request[start..])
                .map_err(|error| Error::new(ErrorKind::InvalidData, error))?;
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value
                        .trim()
                        .parse::<usize>()
                        .map_err(|error| Error::new(ErrorKind::InvalidData, error))?;
                } else if name.eq_ignore_ascii_case("transfer-encoding") {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "fixture expects Content-Length, as sent by ureq::send_json",
                    ));
                }
            }
        }
        // A TCP read can end within either the headers or the body. Closing
        // with unread POST bytes can abort the client's connection on Windows.
        let body_start = request.len();
        let request_length = body_start
            .checked_add(content_length)
            .ok_or_else(|| Error::from(ErrorKind::InvalidData))?;
        request.resize(request_length, 0);
        reader.read_exact(&mut request[body_start..])?;
        Ok(request)
    }

    #[test]
    fn fixture_reads_complete_request_across_short_reads() {
        use std::io::Read;

        struct ShortReads<'a>(&'a [u8]);
        impl Read for ShortReads<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let count = buffer.len().min(3);
                self.0.read(&mut buffer[..count])
            }
        }

        let body = serde_json::json!({ "content": "hello".repeat(512) }).to_string();
        let requests = [
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_string(),
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\ncontent-length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        ];
        for request in requests {
            let actual = read_fixture_request(ShortReads(request.as_bytes()))
                .expect("read the complete fixture request");
            assert_eq!(actual, request.as_bytes());
        }
    }

    #[test]
    fn fixture_rejects_incomplete_request_headers_and_body() {
        for request in [
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\n{}",
        ] {
            let error = read_fixture_request(request.as_bytes())
                .expect_err("do not respond before consuming the complete request");
            assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
        }
    }

    /// Serve JSON responses on an ephemeral loopback port.
    fn serve_fixture(body: &'static str) -> String {
        serve_recording_fixture(body).0
    }

    fn serve_recording_fixture(body: &'static str) -> (String, std::sync::mpsc::Receiver<Vec<u8>>) {
        use std::io::Write;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("set fixture read timeout");
                stream
                    .set_write_timeout(Some(Duration::from_secs(5)))
                    .expect("set fixture write timeout");
                let request = read_fixture_request(&mut stream).expect("read fixture request");
                let _ = tx.send(request);
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write fixture response");
            }
        });
        (format!("http://{}", addr), rx)
    }

    /// Serve headers immediately but delay the body, so a wall timer that
    /// stops at headers measures near zero (regression cover for #1028).
    fn serve_fixture_with_body_delay(body: &'static str, delay: Duration) -> String {
        use std::io::Write;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("set fixture read timeout");
                stream
                    .set_write_timeout(Some(Duration::from_secs(5)))
                    .expect("set fixture write timeout");
                read_fixture_request(&mut stream).expect("read fixture request");
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len(),
                );
                stream
                    .write_all(headers.as_bytes())
                    .expect("write fixture headers");
                stream.flush().expect("flush fixture headers");
                std::thread::sleep(delay);
                stream
                    .write_all(body.as_bytes())
                    .expect("write fixture body");
            }
        });
        format!("http://{}", addr)
    }

    #[test]
    fn openai_wall_clock_spans_body_read() {
        let url =
            serve_fixture_with_body_delay(CHAT_COMPLETION_FIXTURE, Duration::from_millis(500));
        let run = openai_chat(&url, None, "test-model", "Say hello.", 100)
            .expect("fixture chat should succeed");
        assert!(
            run.total_ms >= 400.0,
            "wall clock must include the body read, got {} ms",
            run.total_ms
        );
    }

    #[test]
    fn auto_detects_ferrum_from_positive_identity() {
        let url = serve_fixture(FERRUM_MODELS_FIXTURE);
        let target = auto_detect_openai_target(std::slice::from_ref(&url), None)
            .expect("Ferrum endpoint should be detected");
        assert_eq!(
            target,
            BenchTarget::Ferrum {
                url,
                model: "ferrum".to_string(),
            }
        );
    }

    #[test]
    fn choose_model_prefers_exact_match_and_rejects_unknown_hint() {
        let models = vec![
            "llama3.1:8b".to_string(),
            "llama3:latest".to_string(),
            "qwen2.5-coder:latest".to_string(),
        ];
        assert_eq!(choose_model(&models, None).unwrap(), "llama3.1:8b");
        assert_eq!(
            choose_model(&models, Some("LLAMA3:latest")).unwrap(),
            "llama3:latest"
        );
        assert_eq!(
            choose_model(&models, Some("qwen2.5")).unwrap(),
            "qwen2.5-coder:latest"
        );
        let error = choose_model(&models, Some("qwen3.6:latest")).unwrap_err();
        assert!(error.contains("'qwen3.6:latest' not found"), "{error}");
        assert!(error.contains("qwen2.5-coder:latest"), "{error}");
    }

    #[test]
    fn ollama_detection_does_not_substitute_uninstalled_model() {
        let url = serve_fixture(
            r#"{"models":[{"name":"deepseek-r1:7b"},{"name":"qwen2.5-coder:latest"}]}"#,
        );
        assert_eq!(
            detect_ollama_model(&url, Some("qwen2.5-coder")).unwrap(),
            "qwen2.5-coder:latest"
        );
        let error = detect_ollama_model(&url, Some("qwen3.6:latest")).unwrap_err();
        assert!(error.contains("'qwen3.6:latest' not found"), "{error}");
    }

    #[test]
    fn endpoint_identity_normalizes_loopback_defaults_and_trailing_slashes() {
        let port_8000 = endpoint_key("http://localhost:8000/").expect("valid endpoint");
        assert_eq!(
            port_8000,
            endpoint_key("http://127.0.0.1:8000").expect("valid IPv4 endpoint")
        );
        assert_eq!(
            port_8000,
            endpoint_key("http://[::1]:8000///").expect("valid IPv6 endpoint")
        );
        assert_eq!(
            endpoint_key("http://localhost").expect("valid HTTP endpoint"),
            endpoint_key("http://127.0.0.1:80/").expect("valid explicit HTTP endpoint")
        );
        assert_eq!(
            endpoint_key("https://localhost/").expect("valid HTTPS endpoint"),
            endpoint_key("https://[::1]:443").expect("valid explicit HTTPS endpoint")
        );
        assert_ne!(
            port_8000,
            endpoint_key("http://127.0.0.1:8001").expect("valid distinct port")
        );
        assert_ne!(
            endpoint_key("http://localhost:8000/api").expect("valid path endpoint"),
            endpoint_key("http://127.0.0.1:8000/other").expect("valid distinct path")
        );
    }

    #[test]
    fn endpoint_identity_rejects_malformed_explicit_ports_and_userinfo() {
        let default_http = "http://127.0.0.1:80";
        for malformed in [
            "http://localhost:abc",
            "http://localhost:",
            "http://localhost:65536",
            "http://[::1]:abc",
            "http://[::1]:",
            "http://[::1]:65536",
            "http://user@localhost",
            "http://user:password@localhost:80",
        ] {
            assert!(
                endpoint_key(malformed).is_none(),
                "{malformed} must not have a canonical endpoint identity"
            );
            assert!(
                !endpoint_urls_match(malformed, default_http),
                "{malformed} must not match the default HTTP endpoint"
            );

            let mut urls = vec![malformed.to_string()];
            push_unique_endpoint_url(&mut urls, default_http.to_string());
            assert_eq!(
                urls.len(),
                2,
                "{malformed} must not swallow a valid default-port endpoint"
            );
        }
    }

    #[test]
    fn openai_candidate_urls_deduplicate_loopback_aliases() {
        let mut urls = Vec::new();
        for url in [
            "http://localhost:8000/",
            "http://127.0.0.1:8000",
            "http://[::1]:8000///",
        ] {
            push_unique_endpoint_url(&mut urls, url.to_string());
        }
        assert_eq!(urls, vec!["http://localhost:8000/".to_string()]);

        push_unique_endpoint_url(&mut urls, "http://localhost".to_string());
        push_unique_endpoint_url(&mut urls, "http://127.0.0.1:80/".to_string());
        assert_eq!(urls.len(), 2, "default HTTP port should deduplicate");
    }

    #[test]
    fn discovery_includes_only_identified_vllm_and_ferrum_targets() {
        let ferrum_url = serve_fixture(FERRUM_MODELS_FIXTURE);
        let vllm_url = serve_fixture(VLLM_MODELS_FIXTURE);
        let unknown_url = serve_fixture(UNKNOWN_MODELS_FIXTURE);

        let targets =
            discover_openai_targets(&[ferrum_url.clone(), vllm_url.clone(), unknown_url.clone()]);

        assert_eq!(
            targets,
            vec![
                BenchTarget::Ferrum {
                    url: ferrum_url,
                    model: "ferrum".to_string(),
                },
                BenchTarget::VLlm {
                    url: vllm_url,
                    model: "facebook/opt-125m".to_string(),
                },
            ]
        );
        assert!(auto_detect_openai_target(&[unknown_url], None).is_none());
    }

    #[test]
    fn discover_all_does_not_reclassify_claimed_loopback_aliases() {
        let ferrum_url = serve_fixture(FERRUM_MODELS_FIXTURE);
        let port = ferrum_url
            .rsplit(':')
            .next()
            .expect("fixture URL has a port");
        let localhost_url = format!("http://localhost:{port}/");
        let ipv6_url = format!("http://[::1]:{port}");
        let openai_urls = vec![ferrum_url.clone(), localhost_url.clone(), ipv6_url.clone()];
        let expected = vec![BenchTarget::Ferrum {
            url: ferrum_url.clone(),
            model: "ferrum".to_string(),
        }];

        assert_eq!(
            discover_targets_at(
                &openai_urls,
                &ferrum_url,
                &ferrum_url,
                &localhost_url,
                &ipv6_url,
                true
            ),
            expected
        );
        assert_eq!(
            discover_targets_at(
                &openai_urls,
                &ferrum_url,
                &ferrum_url,
                &ipv6_url,
                &localhost_url,
                true
            ),
            expected
        );
    }

    #[test]
    fn local_discovery_leaves_out_ollama_cloud_models() {
        // A cloud model has a `-cloud` tag or no size on disk.
        let url = serve_fixture(
            r#"{"models":[
                {"name":"llama3.1:8b","size":4700000000},
                {"name":"qwen3-coder:480b-cloud","size":0},
                {"name":"mystery:latest","size":0}
            ]}"#,
        );
        let none = "http://127.0.0.1:1";
        let ollama = |model: &str| BenchTarget::Ollama {
            url: url.clone(),
            model: model.to_string(),
        };

        assert_eq!(
            discover_targets_at(&[], &url, none, none, none, false),
            vec![ollama("llama3.1:8b")]
        );
        // `llmfit bench --all` still lists them.
        assert_eq!(
            discover_targets_at(&[], &url, none, none, none, true),
            vec![
                ollama("llama3.1:8b"),
                ollama("qwen3-coder:480b-cloud"),
                ollama("mystery:latest")
            ]
        );
    }

    #[test]
    fn discovery_includes_only_loaded_lmstudio_chat_models() {
        let url = serve_fixture(LM_STUDIO_MODELS_FIXTURE);

        assert_eq!(
            discover_targets_at(&[], &url, &url, &url, &url, true),
            vec![BenchTarget::LmStudio {
                url: url.clone(),
                model: "qwen3-1.7b-mlx".to_string(),
            }]
        );
        assert_eq!(
            detect_lmstudio_model(&url, Some("qwen3")).expect("loaded model should match"),
            "qwen3-1.7b-mlx"
        );
        assert!(detect_lmstudio_model(&url, Some("gemma-3")).is_err());
        assert!(detect_lmstudio_model(&serve_fixture(VLLM_MODELS_FIXTURE), None).is_err());
    }

    #[test]
    fn lmstudio_target_sends_api_key_and_keeps_provider_attribution() {
        let (url, requests) = serve_recording_fixture(CHAT_COMPLETION_FIXTURE);

        let result = bench_openai_compat(
            &url,
            Some("lm-secret"),
            "qwen3-1.7b-mlx",
            "lmstudio",
            1,
            &|_, _| {},
        )
        .expect("LM Studio OpenAI-compatible benchmark should succeed");

        assert_eq!(result.provider, "lmstudio");
        let requests: Vec<String> = requests
            .try_iter()
            .map(|r| String::from_utf8_lossy(&r).to_lowercase())
            .collect();
        assert_eq!(requests.len(), 2);
        for request in requests {
            assert!(request.contains("authorization: bearer lm-secret"));
        }
    }

    #[test]
    fn explicit_vllm_and_ferrum_detection_rejects_foreign_endpoints() {
        let vllm_url = serve_fixture(VLLM_MODELS_FIXTURE);
        let ferrum_url = serve_fixture(FERRUM_MODELS_FIXTURE);
        let unknown_url = serve_fixture(UNKNOWN_MODELS_FIXTURE);

        assert_eq!(
            detect_vllm_model(&vllm_url, None).expect("vLLM identity should match"),
            "facebook/opt-125m"
        );
        assert_eq!(
            detect_ferrum_model(&ferrum_url, None).expect("Ferrum identity should match"),
            "ferrum"
        );
        assert!(detect_vllm_model(&ferrum_url, Some("ferrum")).is_err());
        assert!(detect_ferrum_model(&vllm_url, Some("opt-125m")).is_err());
        assert!(detect_vllm_model(&unknown_url, Some("foreign-model")).is_err());
    }

    #[test]
    fn ferrum_target_keeps_json_provider_attribution() {
        let url = serve_fixture(CHAT_COMPLETION_FIXTURE);
        let result = benchmark_target(
            &BenchTarget::Ferrum {
                url,
                model: "ferrum".to_string(),
            },
            1,
            &|_, _| {},
        )
        .expect("Ferrum OpenAI-compatible benchmark should succeed");

        assert_eq!(result.provider, "ferrum");
        let json = serde_json::json!({ "result": result });
        assert_eq!(json["result"]["provider"], "ferrum");
    }

    #[test]
    fn normalizes_llamacpp_gguf_paths_to_filenames() {
        assert_eq!(
            normalize_llamacpp_model_id("/home/llmfit/gguf/arcee-ai_AFM-4.5B-Q4_K_M.gguf"),
            "arcee-ai_AFM-4.5B-Q4_K_M.gguf"
        );
        assert_eq!(
            normalize_llamacpp_model_id(r"C:\\models\\arcee-ai_AFM-4.5B-Q4_K_M.gguf"),
            "arcee-ai_AFM-4.5B-Q4_K_M.gguf"
        );
    }

    #[test]
    fn preserves_non_path_or_non_gguf_llamacpp_ids() {
        assert_eq!(normalize_llamacpp_model_id("llama-3.2:3b"), "llama-3.2:3b");
        assert_eq!(
            normalize_llamacpp_model_id("/models/config.json"),
            "/models/config.json"
        );
    }

    fn make_run(ttft_ms: f64, tps: f64, total_ms: f64, output_tokens: u32) -> BenchRun {
        BenchRun {
            ttft_ms: Some(ttft_ms),
            tps,
            total_ms,
            prompt_tokens: 10,
            output_tokens,
        }
    }

    #[test]
    fn formats_missing_and_present_latency_units_consistently() {
        let missing = BenchRun {
            ttft_ms: None,
            tps: 1.3,
            total_ms: 222_367.0,
            prompt_tokens: 10,
            output_tokens: 300,
        };
        let present = BenchRun {
            ttft_ms: Some(41.0),
            tps: 1.5,
            total_ms: 206_647.0,
            prompt_tokens: 10,
            output_tokens: 300,
        };

        assert_eq!(
            format_run_row(1, &missing),
            "    1     1.3           n/a  222367 ms    300"
        );
        assert_eq!(
            format_run_row(2, &present),
            "    2     1.5         41 ms  206647 ms    300"
        );
    }

    // ──────────────────────────────────────────────────────────────────
    // BenchSummary::from_runs
    // ──────────────────────────────────────────────────────────────────

    #[test]
    fn ollama_prompt_eval_keeps_legacy_json_fields() {
        let response = r#"{
            "response":"synthetic output", "done":true,
            "load_duration":700000000, "prompt_eval_count":8,
            "prompt_eval_duration":17000000, "eval_count":10,
            "eval_duration":250000000, "total_duration":1300000000
        }"#;
        let (base, requests) = serve_recording_fixture(response);
        let run = ollama_generate(&format!("{base}/api/generate"), "fixture", "test", 30)
            .expect("synthetic Ollama response");
        let request = requests.recv_timeout(Duration::from_secs(1)).unwrap();
        let request = std::str::from_utf8(&request).unwrap();
        let (_, body) = request.split_once("\r\n\r\n").unwrap();
        let body: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(body["stream"], false);
        assert_eq!(run.tps, 40.0);
        assert_eq!(run.total_ms, 1300.0);
        assert_eq!(serde_json::to_value(&run).unwrap()["ttft_ms"], 17.0);

        let no_duration = BenchRun {
            ttft_ms: None,
            ..run.clone()
        };
        let zero_duration = BenchRun {
            ttft_ms: Some(0.0),
            ..run.clone()
        };
        let summary = BenchSummary::from_runs(&[no_duration, zero_duration, run]);
        assert_eq!(serde_json::to_value(summary).unwrap()["avg_ttft_ms"], 8.5);
    }

    #[test]
    fn quality_generate_uses_the_api_of_the_target() {
        let request_line = |target: &dyn Fn(String) -> BenchTarget, response| {
            let (base, requests) = serve_recording_fixture(response);
            let answer = crate::quality::quality_generate(&target(base), "hi", 8, 0.0)
                .expect("synthetic response");
            let request = requests.recv_timeout(Duration::from_secs(1)).unwrap();
            let request = String::from_utf8(request).unwrap();
            (request.lines().next().unwrap().to_string(), answer.text)
        };

        let (line, _) = request_line(
            &|url| BenchTarget::LmStudio {
                url,
                model: "fixture".to_string(),
            },
            CHAT_COMPLETION_FIXTURE,
        );
        assert_eq!(line, "POST /v1/chat/completions HTTP/1.1");

        let (line, text) = request_line(
            &|url| BenchTarget::Ollama {
                url,
                model: "fixture".to_string(),
            },
            r#"{"response":"hello","done":true,"eval_count":1,"eval_duration":1000000}"#,
        );
        assert_eq!(line, "POST /api/generate HTTP/1.1");
        assert_eq!(text, "hello");
    }

    #[test]
    fn quality_generate_asks_only_llamacpp_for_non_thinking_answers() {
        let request_body = |target: &dyn Fn(String) -> BenchTarget| {
            let (base, requests) = serve_recording_fixture(CHAT_COMPLETION_FIXTURE);
            crate::quality::quality_generate(&target(base), "hi", 8, 0.0)
                .expect("synthetic response");
            let request = requests.recv_timeout(Duration::from_secs(1)).unwrap();
            let request = String::from_utf8(request).unwrap();
            let (_, body) = request.split_once("\r\n\r\n").unwrap();
            serde_json::from_str::<serde_json::Value>(body).unwrap()
        };

        let body = request_body(&|url| BenchTarget::LlamaCpp {
            url,
            model: "fixture".to_string(),
        });
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);

        let body = request_body(&|url| BenchTarget::LmStudio {
            url,
            model: "fixture".to_string(),
        });
        assert!(body.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn openai_compatible_prompt_eval_is_still_null() {
        let base = serve_fixture(CHAT_COMPLETION_FIXTURE);
        let run = openai_chat(&base, None, "fixture", "test", 30).expect("synthetic chat response");
        let json = serde_json::to_value(&run).unwrap();
        assert_eq!(json.get("ttft_ms"), Some(&serde_json::Value::Null));
        let summary = BenchSummary::from_runs(&[run]);
        let json = serde_json::to_value(summary).unwrap();
        assert_eq!(json.get("avg_ttft_ms"), Some(&serde_json::Value::Null));
    }

    #[test]
    fn ollama_tps_ignores_degenerate_native_timing() {
        let wall = Duration::from_secs(2);
        // 100 tokens in 4 s of decode time.
        assert_eq!(ollama_tps(Some(100), Some(4_000_000_000), wall), 25.0);
        // One token reported with a 1000 ns eval_duration (#1038).
        assert_eq!(ollama_tps(Some(1), Some(1000), wall), 0.5);
        // Many tokens with an impossibly short duration.
        assert_eq!(ollama_tps(Some(64), Some(1000), wall), 32.0);
        assert_eq!(ollama_tps(Some(10), Some(0), wall), 5.0);
        assert_eq!(ollama_tps(None, None, wall), 0.0);
    }

    #[test]
    fn test_summary_excludes_implausible_tps() {
        let runs = vec![
            make_run(100.0, 4.75, 1000.0, 50),
            make_run(100.0, 1_000_000.0, 1000.0, 1),
            make_run(100.0, 0.0, 1000.0, 0),
            make_run(100.0, f64::NAN, 1000.0, 1),
        ];
        let summary = BenchSummary::from_runs(&runs);
        assert_eq!(summary.num_runs, 4);
        assert_eq!(summary.avg_tps, 4.75);
        assert_eq!(summary.min_tps, 4.75);
        assert_eq!(summary.max_tps, 4.75);
    }

    #[test]
    fn test_summary_multiple_runs() {
        let runs = vec![
            make_run(100.0, 20.0, 500.0, 50),
            make_run(150.0, 30.0, 600.0, 60),
            make_run(200.0, 10.0, 700.0, 70),
        ];
        let s = BenchSummary::from_runs(&runs);

        assert_eq!(s.num_runs, 3);
        assert!((s.avg_ttft_ms.unwrap() - 150.0).abs() < 0.01);
        assert!((s.avg_tps - 20.0).abs() < 0.01);
        assert!((s.min_tps - 10.0).abs() < 0.01);
        assert!((s.max_tps - 30.0).abs() < 0.01);
        assert!((s.avg_total_ms - 600.0).abs() < 0.01);
        assert!((s.avg_output_tokens - 60.0).abs() < 0.01);
    }

    #[test]
    fn test_summary_single_run() {
        let runs = vec![make_run(100.0, 25.0, 500.0, 50)];
        let s = BenchSummary::from_runs(&runs);

        assert_eq!(s.num_runs, 1);
        assert!((s.avg_ttft_ms.unwrap() - 100.0).abs() < 0.01);
        assert!((s.avg_tps - 25.0).abs() < 0.01);
        // min == max == avg for a single run
        assert!((s.min_tps - 25.0).abs() < 0.01);
        assert!((s.max_tps - 25.0).abs() < 0.01);
        assert!((s.avg_total_ms - 500.0).abs() < 0.01);
        assert!((s.avg_output_tokens - 50.0).abs() < 0.01);
    }

    #[test]
    fn test_summary_empty_runs() {
        let runs: Vec<BenchRun> = vec![];
        let s = BenchSummary::from_runs(&runs);

        assert_eq!(s.num_runs, 0);
        assert_eq!(s.avg_tps, 0.0);
        assert_eq!(s.min_tps, 0.0);
        assert_eq!(s.max_tps, 0.0);
        assert_eq!(s.avg_ttft_ms, None);
        assert_eq!(s.avg_total_ms, 0.0);
        assert_eq!(s.avg_output_tokens, 0.0);
    }

    #[test]
    fn test_summary_min_max_correctness() {
        let runs = vec![
            make_run(50.0, 5.0, 200.0, 20),
            make_run(60.0, 50.0, 300.0, 30),
            make_run(70.0, 25.0, 400.0, 40),
            make_run(80.0, 100.0, 500.0, 50),
            make_run(90.0, 1.0, 600.0, 60),
        ];
        let s = BenchSummary::from_runs(&runs);

        assert_eq!(s.num_runs, 5);
        assert!((s.min_tps - 1.0).abs() < 0.01);
        assert!((s.max_tps - 100.0).abs() < 0.01);
        // avg_tps = (5+50+25+100+1)/5 = 36.2
        assert!((s.avg_tps - 36.2).abs() < 0.01);
    }

    #[test]
    fn test_summary_identical_runs() {
        let runs = vec![
            make_run(100.0, 20.0, 500.0, 50),
            make_run(100.0, 20.0, 500.0, 50),
            make_run(100.0, 20.0, 500.0, 50),
        ];
        let s = BenchSummary::from_runs(&runs);

        assert_eq!(s.num_runs, 3);
        assert!((s.avg_tps - 20.0).abs() < 0.01);
        assert!((s.min_tps - 20.0).abs() < 0.01);
        assert!((s.max_tps - 20.0).abs() < 0.01);
        assert!((s.avg_ttft_ms.unwrap() - 100.0).abs() < 0.01);
    }

    #[test]
    fn declared_engine_rejects_known_provider_names() {
        for name in [
            "vllm",
            "vLLM",
            "Ollama",
            "llama.cpp",
            "llama-cpp",
            "LLAMACPP",
            "llama-server",
            "LM Studio",
            "lm-studio",
            "MLX",
            "ferrum",
            "openai_compat",
            "openai-compat",
        ] {
            let error = DeclaredEngine::new(name, "1.0", None).unwrap_err();
            assert!(error.contains("names a provider"), "{name}: {error}");
        }
    }

    #[test]
    fn every_schema_provider_is_a_reserved_engine_name() {
        let schema_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/community/schema.json");
        let schema: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&schema_path).unwrap()).unwrap();
        let providers = schema["properties"]["results"]["items"]["properties"]["provider"]["enum"]
            .as_array()
            .expect("provider enum");
        assert!(providers.iter().any(|p| p == OPENAI_COMPAT_PROVIDER));
        for provider in providers {
            let provider = provider.as_str().expect("provider values are strings");
            assert!(
                is_reserved_engine_name(provider),
                "schema provider '{provider}' must be reserved"
            );
        }
    }

    #[test]
    fn declared_engine_trims_and_labels() {
        let engine = DeclaredEngine::new(
            "  capy-flash ",
            " 0.16.0",
            Some(" https://github.com/ValerioDolci/capy-flash "),
        )
        .unwrap();
        assert_eq!(engine.name, "capy-flash");
        assert_eq!(engine.version, "0.16.0");
        assert_eq!(
            engine.repository.as_deref(),
            Some("https://github.com/ValerioDolci/capy-flash")
        );
        assert_eq!(engine.label(), "capy-flash 0.16.0");
        assert_eq!(
            DeclaredEngine::new("strata", "0.3", Some("  "))
                .unwrap()
                .repository,
            None
        );
    }

    #[test]
    fn declared_engine_rejects_bad_fields() {
        assert!(DeclaredEngine::new(" -- ", "1", None).is_err());
        assert!(DeclaredEngine::new("capy-flash", " ", None).is_err());
        assert!(DeclaredEngine::new(&"x".repeat(65), "1", None).is_err());
        assert!(DeclaredEngine::new("capy-flash", "1", Some("github.com/x/y")).is_err());
        let at_limit = format!("https://example.com/{}", "r".repeat(200 - 20));
        assert_eq!(at_limit.chars().count(), 200);
        assert!(DeclaredEngine::new("capy-flash", "1", Some(&at_limit)).is_ok());
        let over_limit = format!("{at_limit}r");
        assert!(DeclaredEngine::new("capy-flash", "1", Some(&over_limit)).is_err());
    }

    #[test]
    fn declared_engine_model_prefers_exact_name_and_rejects_unknown_one() {
        let url =
            serve_fixture(r#"{"data":[{"id":"qwen27b-q3"},{"id":"qwen27b"},{"id":"flashnext"}]}"#);
        assert_eq!(
            detect_openai_compat_model(&url, Some("qwen27b")).unwrap(),
            "qwen27b"
        );
        assert_eq!(
            detect_openai_compat_model(&format!("{url}/"), Some("flash")).unwrap(),
            "flashnext"
        );
        assert_eq!(
            detect_openai_compat_model(&url, None).unwrap(),
            "qwen27b-q3"
        );
        let error = detect_openai_compat_model(&url, Some("gemma31b")).unwrap_err();
        assert!(error.contains("'gemma31b' not found"), "{error}");
    }

    #[test]
    fn result_label_names_the_declared_engine() {
        let declared = serde_json::json!({
            "provider": "openai_compat",
            "engine": { "name": "capy-flash", "version": "0.16.0" },
        });
        assert_eq!(result_label(&declared), "capy-flash 0.16.0");
        let known = serde_json::json!({ "provider": "vllm" });
        assert_eq!(result_label(&known), "vllm");
        assert!(feeds_fit_estimates("vllm"));
        assert!(!feeds_fit_estimates(OPENAI_COMPAT_PROVIDER));
    }
}
