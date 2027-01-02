//! Runtime model providers (Ollama, llama.cpp, MLX, Docker Model Runner, LM Studio, vLLM).
//!
//! Each provider can list locally installed models and pull new ones.

use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Provider trait
// ---------------------------------------------------------------------------

/// A runtime provider that can serve LLM models locally.
pub trait ModelProvider {
    /// Human-readable name shown in the UI.
    fn name(&self) -> &str;

    /// Whether the provider service is reachable right now.
    fn is_available(&self) -> bool;

    /// Return the set of model name stems that are currently installed.
    /// Names are normalised lowercase, e.g. "llama3.1:8b".
    fn installed_models(&self) -> HashSet<String>;

    /// Start pulling a model. Returns immediately; progress is polled
    /// via `pull_progress()`.
    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String>;
}

/// Handle returned by `start_pull`. The TUI polls this in a background
/// thread and reads status/progress.
pub struct PullHandle {
    pub model_tag: String,
    pub receiver: std::sync::mpsc::Receiver<PullEvent>,
}

#[derive(Debug, Clone)]
pub enum PullEvent {
    Progress {
        status: String,
        percent: Option<f64>,
    },
    Done,
    Error(String),
}

// ---------------------------------------------------------------------------
// Ollama provider
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct OllamaProvider {
    base_url: String,
    /// Fallback URL to try when `base_url` is unreachable.
    /// Set when using the default `localhost` address so that systems where
    /// `localhost` resolves to `::1` (IPv6) can fall back to `127.0.0.1`.
    fallback_url: Option<String>,
}

/// The port Ollama uses when `OLLAMA_HOST` does not name one.
const OLLAMA_DEFAULT_PORT: u16 = 11434;

fn normalize_ollama_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() {
        return None;
    }

    if host.starts_with("http://") || host.starts_with("https://") {
        return Some(host.to_string());
    }

    if host.contains("://") {
        // Unsupported scheme (e.g. ftp://)
        return None;
    }

    let (address, path) = host.split_at(host.find('/').unwrap_or(host.len()));
    Some(format!("http://{}{path}", with_ollama_port(address)))
}

/// Add Ollama's own port to an address without one. Ollama does this only
/// when the value has no scheme: `http://host` means port 80 there.
fn with_ollama_port(address: &str) -> String {
    if address.parse::<std::net::Ipv6Addr>().is_ok() {
        return format!("[{address}]:{OLLAMA_DEFAULT_PORT}");
    }
    let after_ipv6 = address.rfind(']').map_or(0, |i| i + 1);
    if address[after_ipv6..].contains(':') {
        address.to_string()
    } else {
        format!("{address}:{OLLAMA_DEFAULT_PORT}")
    }
}

/// The Ollama base URL for one-shot clients (bench): `OLLAMA_HOST` read the
/// way [`OllamaProvider`] reads it, else `http://localhost:11434`.
pub fn ollama_bench_url() -> String {
    ollama_url_from(std::env::var("OLLAMA_HOST").ok().as_deref())
}

fn ollama_url_from(raw: Option<&str>) -> String {
    explicit_ollama_host(raw).unwrap_or_else(|| "http://localhost:11434".to_string())
}

static OLLAMA_HOST_WARNING: std::sync::Once = std::sync::Once::new();
static LMSTUDIO_HOST_WARNING: std::sync::Once = std::sync::Once::new();
static LLAMA_SERVER_HOST_WARNING: std::sync::Once = std::sync::Once::new();
static LLAMA_SERVER_PORT_WARNING: std::sync::Once = std::sync::Once::new();

const LLAMA_SERVER_DEFAULT_PORT: u16 = 8080;

/// Print a configuration warning the first time only. The TUI resolves these
/// URLs again each time its bench view looks for models, and a line on stderr
/// then lands on top of the screen.
fn warn_once(once: &std::sync::Once, message: &str) {
    once.call_once(|| eprintln!("{message}"));
}

/// `OLLAMA_HOST` as a client base URL: the scheme and port added when
/// missing. `None` (with a warning) when it cannot be used: an unsupported
/// scheme, or a plain HTTP wildcard bind address on the default port with no
/// path prefix. A wildcard with HTTPS, a non-default port, or a path prefix
/// is rewritten to `127.0.0.1` while preserving scheme, port, and path.
fn explicit_ollama_host(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let Some(normalized) = normalize_ollama_host(raw) else {
        warn_once(
            &OLLAMA_HOST_WARNING,
            &format!(
                "Warning: could not parse OLLAMA_HOST='{raw}'. Expected host:port or http(s)://host:port"
            ),
        );
        return None;
    };
    if is_wildcard_bind_address(&normalized) {
        warn_once(
            &OLLAMA_HOST_WARNING,
            &format!(
                "Warning: OLLAMA_HOST='{raw}' is a wildcard bind address; falling back to localhost."
            ),
        );
        let (scheme, rest) = normalized.split_once("://")?;
        let split_idx = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (host_port, suffix) = rest.split_at(split_idx);
        let after_ipv6 = host_port.rfind(']').map_or(0, |i| i + 1);
        let has_explicit_port = host_port[after_ipv6..].contains(':');
        let port = url_port(&normalized);
        if has_explicit_port && port.is_none() {
            return None;
        }
        let trimmed_suffix = suffix.trim_end_matches('/');
        if scheme == "http"
            && port.is_none_or(|p| p == OLLAMA_DEFAULT_PORT)
            && trimmed_suffix.is_empty()
        {
            return None;
        }
        return Some(match port {
            Some(p) => format!("{scheme}://127.0.0.1:{p}{trimmed_suffix}"),
            None => format!("{scheme}://127.0.0.1{trimmed_suffix}"),
        });
    }
    Some(normalized)
}

/// The port written in a URL, if any.
fn url_port(url: &str) -> Option<u16> {
    let host_port = url.split("://").last()?.split(['/', '?', '#']).next()?;
    host_port.rsplit_once(':')?.1.parse().ok()
}

/// Returns true if the URL's host is a wildcard bind address — `0.0.0.0`
/// (IPv4), `[::]` (IPv6) or none at all (`:8080`). Servers listen on these to accept traffic on
/// every interface, but they are never valid as a connect target. When
/// Ollama is started with `OLLAMA_HOST=0.0.0.0`, that value leaks into the
/// environment and we must not pass it to a client.
fn is_wildcard_bind_address(url: &str) -> bool {
    let after_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let host_port = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);

    if let Some(rest) = host_port.strip_prefix('[') {
        if let Some(end_idx) = rest.find(']') {
            let host = &rest[..end_idx];
            return host == "::" || host == "0:0:0:0:0:0:0:0";
        }
        return false;
    }

    let host = host_port.split(':').next().unwrap_or("");
    host.is_empty() || host == "0.0.0.0"
}

impl Default for OllamaProvider {
    fn default() -> Self {
        let explicit = explicit_ollama_host(std::env::var("OLLAMA_HOST").ok().as_deref());

        if let Some(base_url) = explicit {
            // User supplied an explicit host — use it as-is, no fallback.
            Self {
                base_url,
                fallback_url: None,
            }
        } else {
            // Default: try `localhost` first; fall back to `127.0.0.1` for
            // systems where `localhost` resolves to the IPv6 loopback `::1`
            // while Ollama is only listening on the IPv4 `127.0.0.1`.
            Self {
                base_url: "http://localhost:11434".to_string(),
                fallback_url: Some("http://127.0.0.1:11434".to_string()),
            }
        }
    }
}

impl OllamaProvider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Point this provider at an explicit base URL, with no fallback.
    pub fn with_base_url(url: &str) -> Self {
        Self {
            base_url: url.to_string(),
            fallback_url: None,
        }
    }

    /// Build the full API URL for a given endpoint path.
    fn api_url(&self, path: &str) -> String {
        format!("{}/api/{}", self.base_url.trim_end_matches('/'), path)
    }

    fn fetch_tags(base_url: &str, timeout: std::time::Duration) -> Option<TagsResponse> {
        let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
        let resp = ureq::get(&url)
            .config()
            .timeout_global(Some(timeout))
            .build()
            .call()
            .ok()?;
        let tags: TagsResponse = resp.into_body().read_json().ok()?;
        tags.models
            .iter()
            .all(|model| !model.name.trim().is_empty())
            .then_some(tags)
    }

    fn available_base_url(&self, timeout: std::time::Duration) -> Option<&str> {
        if Self::fetch_tags(&self.base_url, timeout).is_some() {
            return Some(&self.base_url);
        }
        self.fallback_url
            .as_deref()
            .filter(|url| Self::fetch_tags(url, timeout).is_some())
    }

    /// Delete a model from Ollama via its API.
    pub fn delete_model(&self, model_tag: &str) -> Result<(), String> {
        // Ollama DELETE /api/delete requires a JSON body.
        // ureq v3's delete() doesn't support request bodies, so we build a
        // raw http::Request and pass it to the agent's `run()` method.
        let body = serde_json::json!({ "name": model_tag }).to_string();
        let url = self.api_url("delete");
        let request = http::Request::builder()
            .method("DELETE")
            .uri(&url)
            .header("content-type", "application/json")
            .body(body)
            .map_err(|e| format!("Failed to build request: {}", e))?;
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(10)))
            .build()
            .into();
        let resp = agent
            .run(request)
            .map_err(|e| format!("Ollama delete request failed: {}", e))?;
        if resp.status() == 200 {
            Ok(())
        } else {
            Err(format!("Ollama returned status {}", resp.status()))
        }
    }

    /// Probe each `/api/tags` endpoint at most once during startup. Adopt the
    /// fallback only if it returns a valid list, then build both the runnable
    /// tags and the catalog-matching names from the same response.
    pub fn detect_with_installed_snapshot(&mut self) -> (bool, OllamaInstalledSnapshot) {
        let timeout = std::time::Duration::from_millis(800);
        let tags = if let Some(tags) = Self::fetch_tags(&self.base_url, timeout) {
            tags
        } else {
            let Some(fallback) = self.fallback_url.as_deref() else {
                return (false, OllamaInstalledSnapshot::default());
            };
            let Some(tags) = Self::fetch_tags(fallback, timeout) else {
                return (false, OllamaInstalledSnapshot::default());
            };
            self.base_url = fallback.to_string();
            self.fallback_url = None;
            tags
        };
        (true, build_installed_snapshot(tags.models))
    }

    /// Compatibility helper for callers that use installed names only for
    /// catalog matching. Inferred size aliases remain available here.
    pub fn detect_with_installed(&mut self) -> (bool, HashSet<String>, usize) {
        let (available, snapshot) = self.detect_with_installed_snapshot();
        (available, snapshot.matching_names, snapshot.count)
    }

    /// Read actual Ollama tags and their catalog-matching names from the
    /// first endpoint that returns a valid model list.
    pub fn installed_snapshot(&self) -> OllamaInstalledSnapshot {
        let timeout = std::time::Duration::from_secs(5);
        let tags = Self::fetch_tags(&self.base_url, timeout).or_else(|| {
            self.fallback_url
                .as_deref()
                .and_then(|url| Self::fetch_tags(url, timeout))
        });
        let Some(tags) = tags else {
            return OllamaInstalledSnapshot::default();
        };
        build_installed_snapshot(tags.models)
    }

    /// Return only real locally installed Ollama tags and their count.
    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let snapshot = self.installed_snapshot();
        (snapshot.tags, snapshot.count)
    }

    /// Best-effort check that a tag exists in Ollama's remote registry.
    /// Uses the local Ollama daemon's `/api/show` resolution path.
    pub fn has_remote_tag(&self, model_tag: &str) -> bool {
        let body = serde_json::json!({ "model": model_tag });
        ureq::post(&self.api_url("show"))
            .config()
            .timeout_global(Some(std::time::Duration::from_millis(1200)))
            .build()
            .send_json(&body)
            .is_ok()
    }
}

// -- JSON response types for Ollama API --

#[derive(serde::Deserialize)]
struct TagsResponse {
    models: Vec<OllamaModel>,
}

#[derive(serde::Deserialize, Default)]
struct OllamaModel {
    /// e.g. "llama3.1:8b-instruct-q4_K_M"
    name: String,
    /// On-disk size in bytes. Cloud-hosted models are served remotely and
    /// report `0` because nothing is stored locally.
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: OllamaModelDetails,
}

#[derive(serde::Deserialize, Default)]
struct OllamaModelDetails {
    /// Parameter count of the resolved weights as Ollama reports it, e.g.
    /// "8.2B" for `qwen3:latest`. Empty when the daemon omits it.
    #[serde(default)]
    parameter_size: String,
}

/// Actual Ollama tags plus the broader names used to match catalog entries.
/// `tags` is safe to send back to Ollama; `matching_names` also contains
/// inferred aliases and must not be treated as runnable tags.
#[derive(Debug, Default)]
pub struct OllamaInstalledSnapshot {
    pub tags: HashSet<String>,
    pub matching_names: HashSet<String>,
    /// Names inferred from each actual tag, keyed by the exact `/api/tags`
    /// name. This lets callers match a runnable tag to catalog entries without
    /// mixing aliases from unrelated installed models.
    pub matching_names_by_tag: HashMap<String, HashSet<String>>,
    pub count: usize,
}

impl OllamaModel {
    /// Whether this entry is a cloud-hosted model rather than a local install.
    fn is_cloud(&self) -> bool {
        is_ollama_cloud_model(&self.name, self.size)
    }
}

/// Whether an `/api/tags` entry is a cloud-hosted model. Ollama surfaces
/// cloud models with a `-cloud` tag suffix (e.g. `qwen3-coder:480b-cloud`)
/// and a zero on-disk size.
pub(crate) fn is_ollama_cloud_model(name: &str, size: u64) -> bool {
    let tag = name.rsplit(':').next().unwrap_or("");
    tag.ends_with("-cloud") || size == 0
}

/// The tag Ollama resolves when a model is pulled without one.
const OLLAMA_DEFAULT_TAG: &str = "latest";

/// Ollama-style size tokens implied by the parameter count Ollama reports,
/// e.g. "8.2B" → `["8b", "8.2b"]`.
///
/// Most tags carry the marketing size rather than the true count (`qwen2.5:14b`
/// reports "14.8B"), hence the truncated form. Families tagged with a decimal
/// (`qwen3:1.7b`, `solar:10.7b`) need the verbatim form as well. Counts below
/// 1B are reported in "M" — `qwen3:0.6b` reports "596.05M" — and have no
/// reliable tag form, so they yield nothing rather than a bogus `0b`.
fn size_tokens_from_parameter_size(parameter_size: &str) -> Vec<String> {
    let raw = parameter_size.trim().to_lowercase();
    let Some(value) = raw
        .strip_suffix('b')
        .and_then(|digits| digits.parse::<f64>().ok())
        .filter(|v| *v >= 1.0)
    else {
        return Vec::new();
    };

    let mut tokens = vec![format!("{}b", value.trunc() as u64)];
    if tokens[0] != raw {
        tokens.push(raw);
    }
    tokens
}

/// Build the set of installed model name stems from Ollama's tag list, plus the
/// count of locally-installed models. Cloud-hosted models are skipped entirely:
/// they are not installed locally, and inserting their family stem (e.g.
/// `qwen3-coder` from `qwen3-coder:480b-cloud`) would falsely mark unrelated
/// models as installed (#619).
///
/// A **sized** install (`qwen3:8b`) contributes its tag and nothing else: the
/// tag already says exactly which weights are on disk, and adding the bare
/// family stem made every catalog entry in that family look installed — one
/// `qwen3:8b` marked 238 of 9,250 models, `Qwen3-235B-A22B` among them (#861).
/// Only an untagged / `:latest` install, where the size genuinely is unknown,
/// contributes a family stem — plus the sized alias its parameter count implies,
/// so `qwen3:latest` still matches `Qwen/Qwen3-8B` specifically.
fn build_installed_snapshot(models: Vec<OllamaModel>) -> OllamaInstalledSnapshot {
    let mut tags = HashSet::new();
    let mut matching_names = HashSet::new();
    let mut matching_names_by_tag = HashMap::new();
    let mut count = 0;
    for m in models {
        if m.is_cloud() {
            continue;
        }
        count += 1;
        let lower = m.name.to_lowercase();
        tags.insert(lower.clone());
        let mut tag_matching_names = HashSet::from([lower.clone()]);

        let (family, tag) = lower
            .split_once(':')
            .unwrap_or((lower.as_str(), OLLAMA_DEFAULT_TAG));
        if tag == OLLAMA_DEFAULT_TAG {
            tag_matching_names.insert(family.to_string());
            for size in size_tokens_from_parameter_size(&m.details.parameter_size) {
                tag_matching_names.insert(format!("{family}:{size}"));
            }
        }
        matching_names.extend(tag_matching_names.iter().cloned());
        matching_names_by_tag.insert(lower, tag_matching_names);
    }
    OllamaInstalledSnapshot {
        tags,
        matching_names,
        matching_names_by_tag,
        count,
    }
}

#[cfg(test)]
fn build_installed_set(models: Vec<OllamaModel>) -> (HashSet<String>, usize) {
    let snapshot = build_installed_snapshot(models);
    (snapshot.matching_names, snapshot.count)
}

#[derive(serde::Deserialize)]
struct PullStreamLine {
    #[serde(default)]
    status: String,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    completed: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

impl ModelProvider for OllamaProvider {
    fn name(&self) -> &str {
        "Ollama"
    }

    fn is_available(&self) -> bool {
        let timeout = std::time::Duration::from_secs(2);
        self.available_base_url(timeout).is_some()
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String> {
        let provider = self.clone();
        let tag = model_tag.to_string();
        let (tx, rx) = std::sync::mpsc::channel();

        let body = serde_json::json!({
            "model": tag,
            "stream": true,
        });

        std::thread::spawn(move || {
            let Some(base_url) = provider.available_base_url(std::time::Duration::from_secs(2))
            else {
                let _ = tx.send(PullEvent::Error(
                    "No valid Ollama endpoint is available".to_string(),
                ));
                return;
            };
            let url = format!("{}/api/pull", base_url.trim_end_matches('/'));
            let resp = ureq::post(&url)
                .config()
                .timeout_global(Some(std::time::Duration::from_secs(3600)))
                .build()
                .send_json(&body);

            match resp {
                Ok(resp) => {
                    let reader = std::io::BufReader::new(resp.into_body().into_reader());
                    use std::io::BufRead;
                    for line in reader.lines() {
                        let Ok(line) = line else { break };
                        if line.is_empty() {
                            continue;
                        }
                        if let Ok(parsed) = serde_json::from_str::<PullStreamLine>(&line) {
                            // Check for error responses from Ollama
                            if let Some(ref err) = parsed.error {
                                let _ = tx.send(PullEvent::Error(err.clone()));
                                return;
                            }
                            let percent = match (parsed.completed, parsed.total) {
                                (Some(c), Some(t)) if t > 0 => Some(c as f64 / t as f64 * 100.0),
                                _ => None,
                            };
                            let _ = tx.send(PullEvent::Progress {
                                status: parsed.status.clone(),
                                percent,
                            });
                            if parsed.status == "success" {
                                let _ = tx.send(PullEvent::Done);
                                return;
                            }
                        }
                    }
                    // Stream ended without "success" — treat as error
                    let _ = tx.send(PullEvent::Error(
                        "Pull ended without success (model may not exist in Ollama registry)"
                            .to_string(),
                    ));
                }
                Err(e) => {
                    let _ = tx.send(PullEvent::Error(format!("{e}")));
                }
            }
        });

        Ok(PullHandle {
            model_tag: model_tag.to_string(),
            receiver: rx,
        })
    }
}

// ---------------------------------------------------------------------------
// OpenAI-compatible provider helpers
// ---------------------------------------------------------------------------

#[derive(serde::Deserialize)]
pub(crate) struct OpenAiModelList {
    data: Vec<OpenAiModel>,
}

#[derive(serde::Deserialize)]
struct OpenAiModel {
    /// Model id, e.g. "meta-llama/Llama-3.1-8B-Instruct".
    id: String,
    /// OpenAI-compatible providers may include an owner string. oMLX uses
    /// `owned_by: "omlx"` and Rapid-MLX uses `owned_by: "rapid-mlx"`, which
    /// lets us disambiguate them from vLLM.
    owned_by: Option<String>,
}

fn openai_models_url(base_url: &str) -> String {
    format!("{}/v1/models", base_url.trim_end_matches('/'))
}

/// Identity of an OpenAI-compatible endpoint, read from the `/v1/models`
/// response itself so a server is recognized before any of its model ids
/// are imported (#791, #790).
///
/// Measured against live servers (2026-08-23): llama-server stamps
/// `Server: llama.cpp` on every response and lists models with
/// `owned_by: "llamacpp"`; llama-swap lists models with
/// `owned_by: "llama-swap"`; mlx_lm.server (0.31.3) sends a Python
/// `BaseHTTP` Server header and no `owned_by` field at all. vLLM and Docker
/// Model Runner were measured 2026-09-01 (see the variants below); Ferrum was
/// captured 2026-09-02 in #992. LM Studio is identified out-of-band via its
/// native /api/v0 API (`lmstudio_native_models`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenAiEndpointIdentity {
    /// llama.cpp serving directly.
    LlamaCpp,
    /// A llama-swap proxy fronting llama.cpp instances.
    LlamaSwap,
    /// vLLM's OpenAI server (measured 2026-09-01: owned_by "vllm").
    Vllm,
    /// Ferrum's OpenAI-compatible server (owned_by "ferrum").
    Ferrum,
    /// Docker Model Runner (measured 2026-09-01: owned_by "docker").
    DockerModelRunner,
    /// No foreign marker recognized.
    Unrecognized,
}

fn classify_openai_endpoint(
    server_header: Option<&str>,
    list: &OpenAiModelList,
) -> OpenAiEndpointIdentity {
    let owned_by = |name: &str| {
        list.data.iter().any(|model| {
            model
                .owned_by
                .as_deref()
                .is_some_and(|owner| owner.eq_ignore_ascii_case(name))
        })
    };
    // vLLM stamps owned_by "vllm". Its Server: uvicorn header is shared by any
    // FastAPI app, so the owner string is the discriminator. Measured 2026-09-01.
    if owned_by("vllm") {
        return OpenAiEndpointIdentity::Vllm;
    }
    if owned_by("ferrum") {
        return OpenAiEndpointIdentity::Ferrum;
    }
    // Docker Model Runner stamps owned_by "docker" (plus a per-model `dmr`
    // object) and sends no Server header. Measured 2026-09-01.
    if owned_by("docker") {
        return OpenAiEndpointIdentity::DockerModelRunner;
    }
    if owned_by("llama-swap") {
        return OpenAiEndpointIdentity::LlamaSwap;
    }
    if owned_by("llamacpp") || server_header.is_some_and(|s| s.eq_ignore_ascii_case("llama.cpp")) {
        return OpenAiEndpointIdentity::LlamaCpp;
    }
    OpenAiEndpointIdentity::Unrecognized
}

pub(crate) fn fetch_openai_model_list(
    base_url: &str,
    timeout: std::time::Duration,
) -> Option<(OpenAiModelList, OpenAiEndpointIdentity)> {
    let resp = ureq::get(&openai_models_url(base_url))
        .config()
        .timeout_global(Some(timeout))
        .build()
        .call()
        .ok()?;
    let server_header = resp
        .headers()
        .get("server")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let list = resp.into_body().read_json::<OpenAiModelList>().ok()?;
    let identity = classify_openai_endpoint(server_header.as_deref(), &list);
    Some((list, identity))
}

fn openai_model_list_owned_by(list: &OpenAiModelList, owner_name: &str) -> bool {
    list.data.iter().any(|model| {
        model
            .owned_by
            .as_deref()
            .is_some_and(|owner| owner.eq_ignore_ascii_case(owner_name))
    })
}

fn openai_model_list_is_omlx(list: &OpenAiModelList) -> bool {
    openai_model_list_owned_by(list, "omlx")
}

/// Rapid-MLX (`rapid-mlx serve <model> --port 8000`) lists every model with
/// `owned_by: "rapid-mlx"`: the `mlx-community/*` repo id plus any short alias
/// it was served under. Measured 2026-12-17.
fn openai_model_list_is_rapid_mlx(list: &OpenAiModelList) -> bool {
    openai_model_list_owned_by(list, "rapid-mlx")
}

pub(crate) fn openai_model_ids(list: &OpenAiModelList) -> impl Iterator<Item = &str> {
    list.data.iter().map(|model| model.id.as_str())
}

fn is_omlx_status_payload(json: &serde_json::Value) -> bool {
    json.get("status").and_then(|v| v.as_str()) == Some("ok")
        && json.get("version").and_then(|v| v.as_str()).is_some()
        && (json.get("models_discovered").is_some()
            || json.get("model_memory_max").is_some()
            || json.get("cache_efficiency").is_some())
}

fn endpoint_has_omlx_status(base_url: &str, timeout: std::time::Duration) -> bool {
    let url = format!("{}/api/status", base_url.trim_end_matches('/'));
    let Ok(resp) = ureq::get(&url)
        .config()
        .timeout_global(Some(timeout))
        .build()
        .call()
    else {
        return false;
    };
    let Ok(json) = resp.into_body().read_json::<serde_json::Value>() else {
        return false;
    };
    is_omlx_status_payload(&json)
}

/// One entry of LM Studio's native `/api/v0/models` response. `compatibility_type`
/// and `state` are LM Studio-specific fields, absent from the OpenAI `/v1/models`
/// schema, which lets us positively identify the runtime.
#[derive(serde::Deserialize)]
pub(crate) struct LmStudioNativeModel {
    id: String,
    #[serde(default, rename = "type")]
    model_type: Option<String>,
    #[serde(default)]
    compatibility_type: Option<String>,
    #[serde(default)]
    state: Option<String>,
}

#[derive(serde::Deserialize)]
struct LmStudioNativeList {
    data: Vec<LmStudioNativeModel>,
}

/// Models listed when the endpoint answers LM Studio's native `/api/v0/models` route
/// with LM Studio's native schema. A generic OpenAI-compatible server (even
/// one behind Express) does not serve this LM Studio-specific route, so this
/// is the evidence that identifies LM Studio rather than the framework-wide
/// `X-Powered-By` header (#790). Measured 2026-09-01 against LM Studio 0.4.23:
/// the route lists every model on disk (loaded or not) with the native
/// `compatibility_type`/`state` fields, an unauthenticated `Authorization`
/// header is tolerated when the API key requirement is off, and unknown paths
/// answer a JSON `error` object rather than a model list.
pub(crate) fn lmstudio_native_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: std::time::Duration,
) -> Option<Vec<LmStudioNativeModel>> {
    let url = format!("{}/api/v0/models", base_url.trim_end_matches('/'));
    let mut req = ureq::get(&url)
        .config()
        .timeout_global(Some(timeout))
        .build();
    // Honor a configured key, like the /v1/models fetch: with LM Studio's
    // "Require API Key" enabled the native route needs it too, and sending it
    // when the requirement is off is accepted (measured).
    if let Some(key) = api_key {
        req = req.header("Authorization", &format!("Bearer {}", key));
    }
    let list = req
        .call()
        .ok()?
        .into_body()
        .read_json::<LmStudioNativeList>()
        .ok()?;
    // Identify only on an entry carrying LM Studio-native fields. An empty
    // `data` array carries no evidence, so it stays unidentified: since the
    // native route lists on-disk models, a server with no downloaded models
    // has nothing to import anyway.
    list.data
        .iter()
        .any(|m| m.compatibility_type.is_some() || m.state.is_some())
        .then_some(list.data)
}

/// Ids of the chat models LM Studio currently holds in memory. Benchmarking a
/// model that is only on disk would trigger a load.
pub(crate) fn lmstudio_loaded_models(models: Vec<LmStudioNativeModel>) -> Vec<String> {
    models
        .into_iter()
        .filter(|m| m.state.as_deref() == Some("loaded"))
        .filter(|m| m.model_type.as_deref() != Some("embeddings"))
        .map(|m| m.id)
        .collect()
}

/// True when the endpoint's root answers with Docker Model Runner's banner.
/// A runner with no models yet returns an empty `/v1/models` list that carries
/// no `owned_by` marker, so identity falls back to this probe. Measured
/// 2026-09-01: `GET /` answers `Docker Model Runner is running` as plain text.
fn endpoint_is_docker_model_runner_root(base_url: &str, timeout: std::time::Duration) -> bool {
    let url = format!("{}/", base_url.trim_end_matches('/'));
    let Ok(resp) = ureq::get(&url)
        .config()
        .timeout_global(Some(timeout))
        .build()
        .call()
    else {
        return false;
    };
    let Ok(body) = resp.into_body().read_to_string() else {
        return false;
    };
    body.trim() == "Docker Model Runner is running"
}

// ---------------------------------------------------------------------------
// MLX provider (Apple MLX framework via HuggingFace cache)
// ---------------------------------------------------------------------------

const MLX_DEFAULT_SERVER_URL: &str = "http://localhost:8080";
const OMLX_DEFAULT_SERVER_URL: &str = "http://127.0.0.1:8000";

struct MlxServerCandidate<'a> {
    base_url: &'a str,
    require_omlx_identity: bool,
}

pub struct MlxProvider {
    server_url: String,
    server_url_explicit: bool,
}

impl Default for MlxProvider {
    fn default() -> Self {
        let explicit = std::env::var("MLX_LM_HOST").ok().and_then(|url| {
            if url.starts_with("http://") || url.starts_with("https://") {
                Some(url)
            } else {
                eprintln!(
                    "Warning: MLX_LM_HOST must start with http:// or https://, ignoring: {}",
                    url
                );
                None
            }
        });
        let server_url_explicit = explicit.is_some();
        let server_url = explicit.unwrap_or_else(|| MLX_DEFAULT_SERVER_URL.to_string());
        Self {
            server_url,
            server_url_explicit,
        }
    }
}

impl MlxProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_server_url(url: &str) -> Self {
        Self {
            server_url: url.to_string(),
            server_url_explicit: true,
        }
    }

    fn server_candidates(&self) -> Vec<MlxServerCandidate<'_>> {
        let mut candidates = vec![MlxServerCandidate {
            base_url: self.server_url.as_str(),
            require_omlx_identity: false,
        }];
        if !self.server_url_explicit && self.server_url != OMLX_DEFAULT_SERVER_URL {
            candidates.push(MlxServerCandidate {
                base_url: OMLX_DEFAULT_SERVER_URL,
                require_omlx_identity: true,
            });
        }
        candidates
    }

    fn fetch_candidate_models(
        candidate: &MlxServerCandidate<'_>,
        timeout: std::time::Duration,
    ) -> Option<OpenAiModelList> {
        let has_omlx_status = candidate.require_omlx_identity
            && endpoint_has_omlx_status(candidate.base_url, timeout);
        let (list, identity) = fetch_openai_model_list(candidate.base_url, timeout)?;
        // Shared identity gate (#791): a llama.cpp server or a llama-swap
        // proxy answering on this port is not an MLX runtime, so its model
        // list must not be imported as MLX models.
        if identity != OpenAiEndpointIdentity::Unrecognized {
            return None;
        }
        // The port-8000 candidate is shared with vLLM and other servers, so
        // only a known MLX server (oMLX or Rapid-MLX) is accepted there.
        if candidate.require_omlx_identity
            && !has_omlx_status
            && !openai_model_list_is_omlx(&list)
            && !openai_model_list_is_rapid_mlx(&list)
        {
            return None;
        }
        Some(list)
    }

    /// Single-pass startup probe for MLX.
    /// On non-macOS, skips network checks and reports `available=false`.
    pub fn detect_with_installed(&self) -> (bool, HashSet<String>) {
        let mut set = scan_hf_cache_for_mlx();
        if !cfg!(target_os = "macos") {
            return (false, set);
        }

        for candidate in self.server_candidates() {
            if let Some(list) =
                Self::fetch_candidate_models(&candidate, std::time::Duration::from_millis(800))
            {
                for id in openai_model_ids(&list) {
                    set.insert(id.to_lowercase());
                }
                return (true, set);
            }
        }

        (check_mlx_python(), set)
    }
}

/// Cache whether mlx_lm Python package is importable.
static MLX_PYTHON_AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn check_mlx_python() -> bool {
    *MLX_PYTHON_AVAILABLE.get_or_init(|| {
        std::process::Command::new("python3")
            .args(["-c", "import mlx_lm"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

fn is_likely_mlx_repo(owner: &str, repo: &str) -> bool {
    let owner_lower = owner.to_lowercase();
    let repo_lower = repo.to_lowercase();
    // Exclude GGUF repos — they belong to llama.cpp, not MLX
    if is_likely_gguf_repo(&repo_lower) {
        return false;
    }
    owner_lower == "mlx-community"
        || repo_lower.contains("-mlx-")
        || repo_lower.ends_with("-mlx")
        || repo_lower.contains("mlx-")
        || repo_lower.ends_with("mlx")
}

fn is_likely_gguf_repo(repo_lower: &str) -> bool {
    repo_lower.contains("-gguf") || repo_lower.ends_with("gguf")
}

/// Detect repos whose name marks a pre-quantized non-MLX format (AWQ, GPTQ,
/// AutoRound). These are vLLM/CUDA formats: guessing an `mlx-community`
/// equivalent for them almost always fabricates a repo that does not exist
/// (issue #294). A name that also carries an MLX marker (e.g. an
/// mlx-community conversion that keeps "AWQ" in its name) is not excluded —
/// callers check MLX markers first.
pub fn is_likely_prequantized_repo(repo_lower: &str) -> bool {
    ["awq", "gptq", "autoround", "auto-round"]
        .iter()
        .any(|marker| repo_lower.contains(marker))
}

/// Scan HuggingFace cache directories for MLX model directories.
fn scan_hf_cache_for_mlx() -> HashSet<String> {
    scan_hf_cache_for_mlx_in(&dirs_hf_cache_all())
}

fn scan_hf_cache_for_mlx_in(cache_dirs: &[PathBuf]) -> HashSet<String> {
    let mut set = HashSet::new();
    for cache_dir in cache_dirs {
        let Ok(entries) = std::fs::read_dir(cache_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Some(rest) = name_str.strip_prefix("models--") else {
                continue;
            };
            let mut parts = rest.splitn(2, "--");
            let Some(owner) = parts.next() else {
                continue;
            };
            let Some(repo) = parts.next() else {
                continue;
            };

            if !is_likely_mlx_repo(owner, repo) || !hf_repo_has_mlx_weights(&entry.path()) {
                continue;
            }

            let owner_lower = owner.to_lowercase();
            let repo_lower = repo.to_lowercase();
            set.insert(format!("{}/{}", owner_lower, repo_lower));
            set.insert(repo_lower);
        }
    }
    set
}

fn hf_repo_has_mlx_weights(repo_dir: &Path) -> bool {
    let Ok(snapshots) = std::fs::read_dir(repo_dir.join("snapshots")) else {
        return false;
    };
    snapshots.flatten().any(|snapshot| {
        let Ok(files) = std::fs::read_dir(snapshot.path()) else {
            return false;
        };
        files.flatten().any(|file| {
            let path = file.path();
            matches!(
                path.extension().and_then(|extension| extension.to_str()),
                Some("safetensors" | "npz")
            ) && path
                .metadata()
                .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
        })
    })
}

/// Scan HuggingFace cache directories for GGUF model directories.
fn scan_hf_cache_for_gguf() -> (HashSet<String>, usize) {
    let mut set = HashSet::new();
    let mut count = 0usize;
    for cache_dir in dirs_hf_cache_all() {
        let Ok(entries) = std::fs::read_dir(&cache_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Some(rest) = name_str.strip_prefix("models--") else {
                continue;
            };
            let mut parts = rest.splitn(2, "--");
            let Some(owner) = parts.next() else {
                continue;
            };
            let Some(repo) = parts.next() else {
                continue;
            };

            if !is_likely_gguf_repo(&repo.to_lowercase()) {
                continue;
            }

            count += 1;
            let owner_lower = owner.to_lowercase();
            let repo_lower = repo.to_lowercase();
            set.insert(format!("{}/{}", owner_lower, repo_lower));
            set.insert(repo_lower);
        }
    }
    (set, count)
}

/// Return all candidate HuggingFace cache directories.
///
/// Follows the order in which `huggingface_hub`, and so `hf download`,
/// resolves its cache: `HF_HUB_CACHE`, the legacy `HUGGINGFACE_HUB_CACHE`,
/// `$HF_HOME/hub`, then `$XDG_CACHE_HOME/huggingface/hub`. Without those the
/// HF CLI uses `~/.cache/huggingface/hub` (XDG-style) regardless of platform,
/// but `dirs::cache_dir()` returns `~/Library/Caches` on macOS. We check both
/// to handle either location.
fn dirs_hf_cache_all() -> Vec<std::path::PathBuf> {
    hf_cache_dirs_for(
        |name| std::env::var(name).ok(),
        dirs::cache_dir(),
        dirs::home_dir(),
    )
}

/// Candidate HuggingFace cache directories. Pure so tests can cover every
/// variable without touching the process environment.
fn hf_cache_dirs_for(
    env: impl Fn(&str) -> Option<String>,
    platform_cache_dir: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    // An explicit hub cache is the only place the HF CLI stores models.
    if let Some(cache) = env("HF_HUB_CACHE").or_else(|| env("HUGGINGFACE_HUB_CACHE")) {
        dirs.push(PathBuf::from(cache));
        return dirs;
    }

    if let Some(cache) = env("HF_HOME") {
        dirs.push(PathBuf::from(cache).join("hub"));
        return dirs;
    }

    // $XDG_CACHE_HOME replaces ~/.cache for the HF CLI on every platform.
    if let Some(cache) = env("XDG_CACHE_HOME") {
        dirs.push(PathBuf::from(cache).join("huggingface").join("hub"));
    }

    // Platform-native cache dir (e.g. ~/Library/Caches on macOS)
    if let Some(cache) = platform_cache_dir {
        let native = cache.join("huggingface").join("hub");
        if !dirs.iter().any(|d| d == &native) {
            dirs.push(native);
        }
    }

    // XDG-style ~/.cache (what the HF CLI actually uses on all platforms)
    if let Some(home) = home {
        let xdg = home.join(".cache").join("huggingface").join("hub");
        if !dirs.iter().any(|d| d == &xdg) {
            dirs.push(xdg);
        }
    }

    if dirs.is_empty() {
        dirs.push(PathBuf::from("/tmp/.cache/huggingface/hub"));
    }
    dirs
}

impl ModelProvider for MlxProvider {
    fn name(&self) -> &str {
        "MLX"
    }

    fn is_available(&self) -> bool {
        if !cfg!(target_os = "macos") {
            return false;
        }
        // Try MLX-compatible servers first.
        for candidate in self.server_candidates() {
            if Self::fetch_candidate_models(&candidate, std::time::Duration::from_secs(2)).is_some()
            {
                return true;
            }
        }
        // Fall back to checking if mlx_lm is installed
        check_mlx_python()
    }

    fn installed_models(&self) -> HashSet<String> {
        let mut set = scan_hf_cache_for_mlx();
        if !cfg!(target_os = "macos") {
            return set;
        }
        // Also try querying MLX-compatible servers if running.
        for candidate in self.server_candidates() {
            if let Some(list) =
                Self::fetch_candidate_models(&candidate, std::time::Duration::from_secs(2))
            {
                for id in openai_model_ids(&list) {
                    set.insert(id.to_lowercase());
                }
                break;
            }
        }
        set
    }

    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String> {
        let repo_id = resolve_mlx_fallback_repo(model_tag, &hf_repo_exists)?;
        let repo_for_thread = repo_id.clone();
        let (tx, rx) = std::sync::mpsc::channel();

        // Resolve the hf binary path before spawning the thread so we can
        // give a clear "not found" error instead of a confusing OS error.
        let hf_bin = find_binary("hf").ok_or_else(|| {
            "hf not found in PATH. Install it with: uv tool install 'huggingface_hub[cli]'"
                .to_string()
        })?;

        std::thread::spawn(move || {
            let _ = tx.send(PullEvent::Progress {
                status: format!("Downloading {}...", repo_for_thread),
                percent: None,
            });

            // Download from Hugging Face using their CLI tool.
            // `--` terminates option parsing so a repo id beginning with `-`
            // (reachable via the unauthenticated localhost /api/v1/download
            // endpoint) cannot be misinterpreted as a flag like --local-dir.
            let result = std::process::Command::new(&hf_bin)
                .args(["download", "--", &repo_for_thread])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .output();

            match result {
                Ok(output) if output.status.success() => {
                    let _ = tx.send(PullEvent::Done);
                }
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let _ = tx.send(PullEvent::Error(format!(
                        "hf download failed (exit {}): {}",
                        output.status.code().unwrap_or(-1),
                        stderr.trim()
                    )));
                }
                Err(e) => {
                    let _ = tx.send(PullEvent::Error(format!("failed to run hf: {e}")));
                }
            }
        });

        Ok(PullHandle {
            model_tag: repo_id,
            receiver: rx,
        })
    }
}

// ---------------------------------------------------------------------------
// llama.cpp provider (direct GGUF download from HuggingFace)
// ---------------------------------------------------------------------------

/// How a detected llama.cpp installation is invoked.
///
/// Classic builds install two binaries (`llama-cli`, `llama-server`). Newer
/// builds ship a single `llama` binary that exposes the same tools as
/// subcommands (`llama cli`, `llama serve`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaCppBinaryStyle {
    /// Classic separate `llama-cli` / `llama-server` binaries.
    Separate,
    /// Single `llama` binary; CLI and server modes are `llama cli` /
    /// `llama serve`.
    Omnibus,
}

impl LlamaCppBinaryStyle {
    /// argv tokens selecting CLI mode for the detected binary.
    pub fn cli_args(self) -> &'static [&'static str] {
        match self {
            Self::Separate => &[],
            Self::Omnibus => &["cli"],
        }
    }

    /// argv tokens selecting server mode for the detected binary.
    pub fn server_args(self) -> &'static [&'static str] {
        match self {
            Self::Separate => &[],
            Self::Omnibus => &["serve"],
        }
    }

    /// Command name for CLI mode as a user would type it: `llama-cli` or
    /// `llama cli`.
    pub fn cli_command(self) -> &'static str {
        match self {
            Self::Separate => "llama-cli",
            Self::Omnibus => "llama cli",
        }
    }

    /// Short stable label used in JSON output.
    pub fn label(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Omnibus => "omnibus",
        }
    }
}

/// Pick the llama.cpp binaries to use and how to invoke them.
///
/// Classic names (`llama-cli` / `llama-server`) win when present so existing
/// installs keep working unchanged; the single `llama` binary only fills in
/// when no classic binary was found, and is then used for both modes.
fn resolve_llamacpp_binaries(
    legacy_cli: Option<String>,
    legacy_server: Option<String>,
    omnibus: Option<String>,
) -> (Option<String>, Option<String>, LlamaCppBinaryStyle) {
    if legacy_cli.is_some() || legacy_server.is_some() {
        (legacy_cli, legacy_server, LlamaCppBinaryStyle::Separate)
    } else {
        match omnibus {
            Some(bin) => (Some(bin.clone()), Some(bin), LlamaCppBinaryStyle::Omnibus),
            None => (None, None, LlamaCppBinaryStyle::Separate),
        }
    }
}

/// Detect the llama.cpp binaries and their invocation style without probing
/// for a running server.
///
/// The single `llama` binary is only looked up when no classic binary exists,
/// and is only accepted if `llama cli --help` succeeds: other tools install a
/// `llama` command too (e.g. Meta's llama-stack), and they reject `cli`.
pub fn detect_llamacpp_binaries() -> (Option<String>, Option<String>, LlamaCppBinaryStyle) {
    let legacy_cli = find_binary("llama-cli");
    let legacy_server = find_binary("llama-server");
    let omnibus = if legacy_cli.is_none() && legacy_server.is_none() {
        find_binary("llama").filter(|bin| is_llamacpp_omnibus(bin))
    } else {
        None
    };
    resolve_llamacpp_binaries(legacy_cli, legacy_server, omnibus)
}

/// Whether `bin` is a llama.cpp omnibus build, i.e. accepts the `cli`
/// subcommand.
fn is_llamacpp_omnibus(bin: &str) -> bool {
    is_llamacpp_omnibus_within(bin, std::time::Duration::from_secs(5))
}

/// [`is_llamacpp_omnibus`] with an explicit time limit. A `llama` command
/// that has not exited by then is killed and treated as not llama.cpp, so a
/// stuck or unrelated binary cannot stall startup.
fn is_llamacpp_omnibus_within(bin: &str, timeout: std::time::Duration) -> bool {
    let Ok(mut child) = std::process::Command::new(bin)
        .args(["cli", "--help"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    else {
        return false;
    };

    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// A provider that downloads GGUF model files directly from HuggingFace
/// and uses llama.cpp binaries to run them — either the classic
/// `llama-cli` / `llama-server` pair or a single `llama` binary with
/// `cli` / `serve` subcommands.
///
/// Unlike Ollama, this doesn't require a running daemon — it downloads
/// GGUF files to a local cache directory and invokes llama.cpp directly.
pub struct LlamaCppProvider {
    /// Directory where GGUF models are stored.
    models_dir: PathBuf,
    /// Path to the binary used for CLI mode, if found.
    llama_cli: Option<String>,
    /// Path to the binary used for server mode, if found.
    llama_server: Option<String>,
    /// How the detected binaries must be invoked.
    style: LlamaCppBinaryStyle,
    /// Whether a running llama-server was detected via health probe.
    server_running: bool,
}

fn normalize_llama_server_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() || host.chars().any(char::is_whitespace) || host.contains(['?', '#']) {
        return None;
    }

    let normalized = if let Some((scheme, rest)) = host.split_once("://") {
        let scheme_lower = scheme.to_ascii_lowercase();
        if scheme_lower != "http" && scheme_lower != "https" {
            return None;
        }
        let rest = rest.trim_end_matches('/');
        if rest.is_empty() || rest.starts_with(['/', ':']) {
            return None;
        }
        format!("{scheme_lower}://{rest}")
    } else {
        let host = host.trim_end_matches('/');
        if host.is_empty() || host.starts_with(['/', ':']) {
            return None;
        }
        format!("http://{host}")
    };

    let uri = normalized.parse::<http::Uri>().ok()?;
    let authority = uri.authority()?;
    let authority_text = authority.as_str();
    let uri_host = authority.host();
    if uri_host.is_empty() || authority_text.contains('@') {
        return None;
    }

    if let Some(ipv6) = uri_host.strip_prefix('[') {
        let ipv6 = ipv6.strip_suffix(']')?;
        ipv6.parse::<std::net::Ipv6Addr>().ok()?;
    }

    match authority_text.strip_prefix(uri_host)? {
        "" => {}
        suffix => {
            let port_str = suffix.strip_prefix(':')?;
            if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let port = port_str.parse::<u16>().ok()?;
            if port == 0 {
                return None;
            }
        }
    }

    Some(normalized)
}

fn parse_llama_server_port(raw: &str) -> Option<u16> {
    raw.trim().parse::<u16>().ok().filter(|&p| p > 0)
}

/// Base URL of a running `llama-server` instance: `LLAMA_SERVER_HOST` when set
/// to a valid host or `http(s)://` URL, otherwise `http://localhost:$LLAMA_SERVER_PORT`
/// (default port 8080). Shared by [`LlamaCppProvider`] and `bench` so provider
/// detection and benchmarking always target the same server.
pub fn llamacpp_server_url() -> String {
    llamacpp_server_url_from(
        std::env::var("LLAMA_SERVER_HOST").ok().as_deref(),
        std::env::var("LLAMA_SERVER_PORT").ok().as_deref(),
    )
}

fn llamacpp_server_url_from(host: Option<&str>, port: Option<&str>) -> String {
    if let Some(raw) = host
        && !raw.trim().is_empty()
    {
        if let Some(url) = normalize_llama_server_host(raw) {
            return url;
        }
        warn_once(
            &LLAMA_SERVER_HOST_WARNING,
            &format!(
                "Warning: could not parse LLAMA_SERVER_HOST='{raw}'. \
                 Expected host:port or http(s)://host:port"
            ),
        );
    }

    let port = match port {
        Some(raw) if !raw.trim().is_empty() => match parse_llama_server_port(raw) {
            Some(p) => p,
            None => {
                warn_once(
                    &LLAMA_SERVER_PORT_WARNING,
                    &format!(
                        "Warning: could not parse LLAMA_SERVER_PORT='{raw}'. \
                         Expected a TCP port in 1..=65535; using {LLAMA_SERVER_DEFAULT_PORT}"
                    ),
                );
                LLAMA_SERVER_DEFAULT_PORT
            }
        },
        _ => LLAMA_SERVER_DEFAULT_PORT,
    };

    format!("http://localhost:{port}")
}

fn detect_running_llama_server(has_binaries: bool, host: Option<&str>, port: Option<&str>) -> bool {
    if has_binaries {
        return false;
    }
    probe_llama_server(&llamacpp_server_url_from(host, port))
}

impl Default for LlamaCppProvider {
    fn default() -> Self {
        let models_dir = llamacpp_models_dir();
        let (llama_cli, llama_server, style) = detect_llamacpp_binaries();

        // If no binaries found, check if a server is already running
        let server_running = detect_running_llama_server(
            llama_cli.is_some() || llama_server.is_some(),
            std::env::var("LLAMA_SERVER_HOST").ok().as_deref(),
            std::env::var("LLAMA_SERVER_PORT").ok().as_deref(),
        );

        Self {
            models_dir,
            llama_cli,
            llama_server,
            style,
            server_running,
        }
    }
}

/// Build the HuggingFace Hub query used to search GGUF repositories.
///
/// The `sort` key must be a field name the Hub actually exposes:
/// `sort=trending` is rejected with HTTP 400 (`Invalid sort parameter:
/// trending`), which `search_hf_gguf` would silently turn into "no results".
/// The trending rank lives in `trendingScore`, which is what
/// `update::hf_get_list_for_pipeline` already sorts on.
fn hf_gguf_search_url(query: &str) -> String {
    format!(
        "https://huggingface.co/api/models?library=gguf&search={}&sort=trendingScore&limit=20",
        urlencoding::encode(query)
    )
}

impl LlamaCppProvider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Like `installed_models`, but also returns the true GGUF file count.
    /// The HashSet may have fewer entries than 2*count due to deduplication
    /// when stripping quantization suffixes, so `len() / 2` is unreliable.
    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let mut set = HashSet::new();
        let mut count = 0usize;
        for path in self.list_gguf_files() {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                count += 1;
                let lower = stem.to_lowercase();
                set.insert(lower.clone());
                if let Some(base) = strip_gguf_quant_suffix(&lower) {
                    set.insert(base);
                }
            }
        }
        // Also scan the HuggingFace cache for GGUF repos downloaded via `hf download`
        let (hf_set, hf_count) = scan_hf_cache_for_gguf();
        count += hf_count;
        set.extend(hf_set);
        (set, count)
    }

    /// Return the directory where GGUF models are cached.
    pub fn models_dir(&self) -> &std::path::Path {
        &self.models_dir
    }

    /// Override the models directory at runtime.
    pub fn set_models_dir(&mut self, dir: PathBuf) {
        self.models_dir = dir;
    }

    /// Delete a GGUF model by tag (file stem match). A multi-part shard set
    /// is deleted as a whole so no unusable sibling shards remain.
    pub fn delete_model(&self, model_tag: &str) -> Result<(), String> {
        let tag_lower = model_tag.to_lowercase();
        let matched = self
            .list_gguf_files()
            .into_iter()
            .find(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem.to_lowercase() == tag_lower)
            })
            .ok_or_else(|| format!("Model file not found for '{}'", model_tag))?;
        self.delete_model_by_path(&matched)
    }

    /// Delete a GGUF model by the path recorded on its download. Only that
    /// file and its sibling shards are removed; a missing path is reported
    /// as not found instead of falling back to a name match, so a same-named
    /// file elsewhere in the tree cannot be deleted in its place.
    pub fn delete_model_by_path(&self, path: &Path) -> Result<(), String> {
        if !path.is_file() {
            return Err(format!("Model file not found for '{}'", path.display()));
        }
        let mut targets = vec![path.to_path_buf()];
        // `shard_group` keys on the full path prefix, so siblings share the
        // directory as well as the `-NNNNN-of-MMMMM.gguf` naming rule.
        if let (Some(group), Some(dir)) = (path.to_str().and_then(shard_group), path.parent())
            && let Ok(entries) = std::fs::read_dir(dir)
        {
            for entry in entries.flatten() {
                let sibling = entry.path();
                if sibling.as_path() != path
                    && sibling.is_file()
                    && sibling.to_str().and_then(shard_group) == Some(group)
                {
                    targets.push(sibling);
                }
            }
        }
        for target in targets {
            std::fs::remove_file(&target)
                .map_err(|e| format!("Failed to delete {}: {}", target.display(), e))?;
        }
        Ok(())
    }

    /// Path to the binary used for CLI mode (`llama-cli`, or `llama` for
    /// omnibus installs). Invoke it with [`Self::binary_style`]'s `cli_args`
    /// prepended.
    pub fn llama_cli_path(&self) -> Option<&str> {
        self.llama_cli.as_deref()
    }

    /// Path to the binary used for server mode (`llama-server`, or `llama`
    /// for omnibus installs). Invoke it with [`Self::binary_style`]'s
    /// `server_args` prepended.
    pub fn llama_server_path(&self) -> Option<&str> {
        self.llama_server.as_deref()
    }

    /// How the detected binaries must be invoked: classic separate
    /// `llama-cli` / `llama-server`, or a single `llama` binary with
    /// `cli` / `serve` subcommands.
    pub fn binary_style(&self) -> LlamaCppBinaryStyle {
        self.style
    }

    /// Whether a running llama-server was detected via health probe.
    pub fn server_running(&self) -> bool {
        self.server_running
    }

    /// Return a short status hint describing how llama.cpp was (or wasn't) detected.
    pub fn detection_hint(&self) -> &'static str {
        if self.llama_cli.is_some() || self.llama_server.is_some() {
            ""
        } else if self.server_running {
            "server detected"
        } else {
            "not in PATH, set LLAMA_CPP_PATH"
        }
    }

    /// List all `.gguf` files in the cache directory, descending into
    /// subdirectories up to [`GGUF_SCAN_MAX_DEPTH`].
    pub fn list_gguf_files(&self) -> Vec<PathBuf> {
        collect_gguf_files(&self.models_dir, GGUF_SCAN_MAX_DEPTH)
    }

    /// Search HuggingFace for GGUF repositories matching a query.
    /// Returns a list of (repo_id, description) tuples.
    pub fn search_hf_gguf(query: &str) -> Vec<(String, String)> {
        let url = hf_gguf_search_url(query);
        let Ok(resp) = ureq::get(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(15)))
            .build()
            .call()
        else {
            return Vec::new();
        };
        let Ok(models) = resp.into_body().read_json::<Vec<serde_json::Value>>() else {
            return Vec::new();
        };
        models
            .into_iter()
            .filter_map(|m| {
                let id = m.get("id")?.as_str()?.to_string();
                let desc = m
                    .get("pipeline_tag")
                    .and_then(|v| v.as_str())
                    .unwrap_or("model")
                    .to_string();
                Some((id, desc))
            })
            .collect()
    }

    /// List GGUF files available in a HuggingFace repository.
    /// Returns a list of (filename, size_bytes) tuples.
    pub fn list_repo_gguf_files(repo_id: &str) -> Vec<(String, u64)> {
        let url = format!(
            "https://huggingface.co/api/models/{}/tree/main?recursive=true",
            repo_id
        );
        let Ok(resp) = ureq::get(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(15)))
            .build()
            .call()
        else {
            return Vec::new();
        };
        let Ok(entries) = resp.into_body().read_json::<Vec<serde_json::Value>>() else {
            return Vec::new();
        };
        parse_repo_gguf_entries(entries)
    }

    /// Select the best GGUF file from a repo that fits within a memory budget.
    /// Prefers higher quality quantizations (Q8 > Q6 > Q5 > Q4 > Q3 > Q2).
    /// `budget_gb` is the available memory in gigabytes.
    ///
    /// Sharded models (e.g. `model-00001-of-00003.gguf`) are treated as a
    /// single candidate: the returned path is the first shard and the
    /// returned size is the sum of all shards in the set. The download path
    /// expands the first shard back into the full set.
    pub fn select_best_gguf(files: &[(String, u64)], budget_gb: f64) -> Option<(String, u64)> {
        // Quant preference order (best quality first)
        // The `_L`/`_XL` variants keep the embedding and output tensors at a
        // higher precision, so each one ranks just above the variant it
        // extends. `Q6_K_L` must come before `Q6_K`, which is a substring of it.
        let quant_order = [
            "Q8_0", "q8_0", "Q6_K_L", "q6_k_l", "Q6_K", "q6_k", "Q5_K_L", "q5_k_l", "Q5_K_M",
            "q5_k_m", "Q5_K_S", "q5_k_s", "Q4_K_L", "q4_k_l", "Q4_K_M", "q4_k_m", "Q4_K_S",
            "q4_k_s", "Q4_0", "q4_0", "IQ4_NL", "iq4_nl", "IQ4_XS", "iq4_xs", "Q3_K_XL", "q3_k_xl",
            "Q3_K_L", "q3_k_l", "Q3_K_M", "q3_k_m", "IQ3_M", "iq3_m", "Q3_K_S", "q3_k_s", "Q2_K",
            "q2_k", "IQ2_M", "iq2_m", "IQ1_M", "iq1_m",
        ];
        let budget_bytes = (budget_gb * 1024.0 * 1024.0 * 1024.0) as u64;
        let candidates = build_gguf_candidates(files);

        // Try each quant level in preference order
        for quant in &quant_order {
            for (filename, size) in &candidates {
                if *size > 0 && *size <= budget_bytes && filename.contains(quant) {
                    return Some((filename.clone(), *size));
                }
            }
        }

        // Fallback: largest candidate that still fits
        let mut fitting: Vec<_> = candidates
            .iter()
            .filter(|(_, s)| *s > 0 && *s <= budget_bytes)
            .collect();
        fitting.sort_by_key(|(_, s)| *s);
        fitting.last().map(|(f, s)| (f.clone(), *s))
    }

    /// Find the GGUF file for one quantization label, such as the `Q4_K_M`
    /// a fit was rated at. Case is ignored and the label must stand alone in
    /// the path, so `Q2_K` does not match `Q2_K_L` and `F16` does not match
    /// `BF16`. Projectors and shards are handled as in `select_best_gguf`.
    pub fn select_gguf_for_quant(files: &[(String, u64)], quant: &str) -> Option<(String, u64)> {
        let q = quant.to_lowercase();
        build_gguf_candidates(files).into_iter().find(|(f, _)| {
            let name = f.to_lowercase();
            name.match_indices(&q).any(|(i, _)| {
                let before = name[..i].chars().next_back();
                let after = name[i + q.len()..].chars().next();
                !before.is_some_and(|c| c.is_ascii_alphanumeric())
                    && !after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
            })
        })
    }

    /// Pick the smallest model for the CLI's over-budget fallback.
    /// As in `select_best_gguf`, size zero means unknown.
    pub fn select_smallest_gguf(files: &[(String, u64)]) -> Option<(String, u64)> {
        build_gguf_candidates(files)
            .into_iter()
            .filter(|(_, size)| *size > 0)
            .min_by_key(|(_, size)| *size)
    }

    /// Native-ternary GGUF quant tags (i2_s / TQ1_0 / TQ2_0), in bitnet.cpp
    /// preference order.
    const TERNARY_GGUF_QUANTS: [&'static str; 3] = ["i2_s", "tq1_0", "tq2_0"];

    /// True if a GGUF filename names a native-ternary artifact the bitnet.cpp
    /// runtime can load (i2_s / TQ), as opposed to an ordinary k-quant.
    fn is_ternary_gguf_filename(filename: &str) -> bool {
        let f = filename.to_lowercase();
        Self::TERNARY_GGUF_QUANTS.iter().any(|q| f.contains(q))
    }

    /// Select a native-ternary GGUF artifact (`i2_s` / `TQ1_0` / `TQ2_0`) for
    /// bitnet.cpp. Returns `None` when the repo has no ternary artifact, so the
    /// caller fails clearly instead of silently pulling an incompatible k-quant.
    pub fn select_best_ternary_gguf(files: &[(String, u64)]) -> Option<(String, u64)> {
        // Preference: i2_s (packed 2-bit ternary) first, then the TQ variants.
        let candidates = build_gguf_candidates(files);
        for quant in &Self::TERNARY_GGUF_QUANTS {
            for (filename, size) in &candidates {
                if *size > 0 && filename.to_lowercase().contains(quant) {
                    return Some((filename.clone(), *size));
                }
            }
        }
        None
    }

    /// Pull a native-ternary GGUF (`i2_s` / `TQ`) for bitnet.cpp. Unlike
    /// `start_pull`, this selects only ternary artifacts and errors clearly when
    /// a repository has none, so a repo that also ships ordinary k-quants never
    /// silently resolves to a file the bitnet.cpp runtime cannot load.
    pub fn start_pull_ternary(&self, model_tag: &str) -> Result<PullHandle, String> {
        // Explicit repo/file — honour the caller's choice, but only if the named
        // artifact is actually ternary (never let a k-quant through by name).
        if model_tag.matches('/').count() >= 2 && model_tag.ends_with(".gguf") {
            let parts: Vec<&str> = model_tag.splitn(3, '/').collect();
            if parts.len() == 3 {
                let repo = format!("{}/{}", parts[0], parts[1]);
                let filename = parts[2];
                if !Self::is_ternary_gguf_filename(filename) {
                    return Err(format!(
                        "'{}' is not a native-ternary (i2_s/TQ) GGUF; bitnet.cpp requires a ternary artifact",
                        filename
                    ));
                }
                return self.download_gguf(&repo, filename);
            }
        }

        let repo_id: String = if model_tag.contains('/') {
            model_tag.to_string()
        } else {
            let results = Self::search_hf_gguf(model_tag);
            results
                .first()
                .map(|(r, _)| r.clone())
                .ok_or_else(|| format!("No GGUF models found on HuggingFace for '{}'", model_tag))?
        };

        let files = Self::list_repo_gguf_files(&repo_id);
        if files.is_empty() {
            return Err(format!("No GGUF files found in repository '{}'", repo_id));
        }
        match Self::select_best_ternary_gguf(&files) {
            Some((filename, _)) => self.download_gguf(&repo_id, &filename),
            None => Err(format!(
                "No native-ternary (i2_s/TQ) GGUF found in '{}'; bitnet.cpp requires a ternary artifact",
                repo_id
            )),
        }
    }

    /// Download a GGUF file from a HuggingFace repository.
    /// `repo_id` is e.g. "bartowski/Llama-3.1-8B-Instruct-GGUF"
    /// `filename` is e.g. "Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    ///
    /// If `filename` is one shard of a multi-part model
    /// (e.g. `...-00001-of-00003.gguf`), all sibling shards are fetched from
    /// the repo tree and downloaded sequentially.
    pub fn download_gguf(&self, repo_id: &str, filename: &str) -> Result<PullHandle, String> {
        // Validate the repo path (may include subdirectories like "Q4_K_M/model.gguf")
        validate_gguf_repo_path(filename)?;

        // If this looks like a shard, expand to the full set by listing the
        // repo tree. Fall through to a single-file download otherwise (or if
        // expansion fails, e.g. the listing is empty).
        let paths: Vec<String> = if parse_shard_info(filename).is_some() {
            let listing = Self::list_repo_gguf_files(repo_id);
            match collect_shard_set(&listing, filename) {
                Some(shards) if !shards.is_empty() => shards.into_iter().map(|(f, _)| f).collect(),
                _ => vec![filename.to_string()],
            }
        } else {
            vec![filename.to_string()]
        };

        self.download_gguf_paths(repo_id, paths)
    }

    /// Download one or more GGUF files from the same HuggingFace repository
    /// into the local cache. Used by `download_gguf` to handle shard sets.
    fn download_gguf_paths(&self, repo_id: &str, paths: Vec<String>) -> Result<PullHandle, String> {
        if paths.is_empty() {
            return Err("download_gguf_paths called with no paths".to_string());
        }

        let models_dir = self.models_dir.clone();

        // Validate every path and pre-compute (url, dest_path) pairs.
        let mut jobs: Vec<(String, PathBuf)> = Vec::with_capacity(paths.len());
        for path in &paths {
            validate_gguf_repo_path(path)?;
            let local_filename = std::path::Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| format!("Invalid filename in path: {}", path))?;
            validate_gguf_filename(local_filename)?;
            let dest_path = models_dir.join(local_filename);

            // Final safety check: ensure resolved path stays within models_dir
            if let (Ok(canonical_dir), Ok(canonical_dest)) = (
                std::fs::create_dir_all(&models_dir).and_then(|_| models_dir.canonicalize()),
                dest_path
                    .parent()
                    .ok_or_else(|| std::io::Error::other("no parent"))
                    .and_then(|p| {
                        std::fs::create_dir_all(p)?;
                        p.canonicalize()
                    }),
            ) && !canonical_dest.starts_with(&canonical_dir)
            {
                return Err(format!(
                    "Security: download path escapes cache directory: {}",
                    dest_path.display()
                ));
            }

            let url = format!("https://huggingface.co/{}/resolve/main/{}", repo_id, path);
            jobs.push((url, dest_path));
        }

        let tag = format!("{}/{}", repo_id, paths[0]);
        let total_parts = jobs.len();
        let (tx, rx) = std::sync::mpsc::channel();

        std::thread::spawn(move || {
            for (idx, (url, dest_path)) in jobs.into_iter().enumerate() {
                let part_num = idx + 1;
                let part_label = if total_parts > 1 {
                    format!("[{}/{}] ", part_num, total_parts)
                } else {
                    String::new()
                };
                let display_name = dest_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();

                let _ = tx.send(PullEvent::Progress {
                    status: format!("{}Connecting to {}...", part_label, display_name),
                    percent: Some(0.0),
                });

                let resp = ureq::get(&url)
                    .config()
                    .timeout_global(Some(std::time::Duration::from_secs(7200)))
                    .build()
                    .call();

                let resp = match resp {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(PullEvent::Error(format!(
                            "{}Download failed: {}",
                            part_label, e
                        )));
                        return;
                    }
                };

                let total_size = resp
                    .headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);

                let _ = tx.send(PullEvent::Progress {
                    status: format!(
                        "{}Downloading {} ({:.1} GB)...",
                        part_label,
                        display_name,
                        total_size as f64 / 1_073_741_824.0
                    ),
                    percent: Some(0.0),
                });

                // Write to a temp file, then rename to avoid partial files.
                // Remove any pre-existing entry and open with create_new
                // (O_EXCL) so a planted symlink at tmp_path cannot redirect
                // the write outside models_dir.
                let tmp_path = dest_path.with_extension("gguf.part");
                let _ = std::fs::remove_file(&tmp_path);
                let file = match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = tx.send(PullEvent::Error(format!("Failed to create file: {}", e)));
                        return;
                    }
                };

                let mut writer = std::io::BufWriter::new(file);
                let mut reader = resp.into_body().into_reader();
                let mut downloaded: u64 = 0;
                let mut buf = [0u8; 128 * 1024]; // 128 KB buffer
                let mut last_report = std::time::Instant::now();

                loop {
                    match std::io::Read::read(&mut reader, &mut buf) {
                        Ok(0) => break, // EOF
                        Ok(n) => {
                            if let Err(e) = std::io::Write::write_all(&mut writer, &buf[..n]) {
                                let _ = tx.send(PullEvent::Error(format!("Write error: {}", e)));
                                let _ = std::fs::remove_file(&tmp_path);
                                return;
                            }
                            downloaded += n as u64;

                            if last_report.elapsed() >= std::time::Duration::from_millis(200) {
                                // Per-part percent (kept simple; aggregate progress
                                // across shards is shown via the [i/N] label).
                                let pct = if total_size > 0 {
                                    downloaded as f64 / total_size as f64 * 100.0
                                } else {
                                    0.0
                                };
                                let dl_gb = downloaded as f64 / 1_073_741_824.0;
                                let total_gb = total_size as f64 / 1_073_741_824.0;
                                let _ = tx.send(PullEvent::Progress {
                                    status: format!(
                                        "{}Downloading {:.1}/{:.1} GB",
                                        part_label, dl_gb, total_gb
                                    ),
                                    percent: Some(pct),
                                });
                                last_report = std::time::Instant::now();
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(PullEvent::Error(format!("Download error: {}", e)));
                            let _ = std::fs::remove_file(&tmp_path);
                            return;
                        }
                    }
                }

                if let Err(e) = std::io::Write::flush(&mut writer) {
                    let _ = tx.send(PullEvent::Error(format!("Flush error: {}", e)));
                    let _ = std::fs::remove_file(&tmp_path);
                    return;
                }
                drop(writer);

                // Sanity check: refuse to keep an obviously bogus tiny file
                // when content-length advertised something larger. This
                // catches truncated transfers and HTML error responses.
                if total_size > 0 && downloaded < total_size {
                    let _ = std::fs::remove_file(&tmp_path);
                    let _ = tx.send(PullEvent::Error(format!(
                        "{}Truncated download: got {} bytes, expected {}",
                        part_label, downloaded, total_size
                    )));
                    return;
                }

                if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
                    let _ = tx.send(PullEvent::Error(format!(
                        "Failed to finalize download: {}",
                        e
                    )));
                    let _ = std::fs::remove_file(&tmp_path);
                    return;
                }

                let _ = tx.send(PullEvent::Progress {
                    status: format!("{}Saved {}", part_label, display_name),
                    percent: Some(100.0),
                });
            }

            let _ = tx.send(PullEvent::Progress {
                status: "Download complete!".to_string(),
                percent: Some(100.0),
            });
            let _ = tx.send(PullEvent::Done);
        });

        Ok(PullHandle {
            model_tag: tag,
            receiver: rx,
        })
    }
}

/// Validate a GGUF filename used for local cache writes.
fn validate_gguf_filename(filename: &str) -> Result<(), String> {
    if filename.is_empty() {
        return Err("GGUF filename must not be empty".to_string());
    }

    if filename.contains('/') || filename.contains('\\') {
        return Err(format!(
            "Security: path separators not allowed in GGUF filename: {}",
            filename
        ));
    }

    let path = std::path::Path::new(filename);

    if path.is_absolute() {
        return Err(format!(
            "Security: absolute paths not allowed in GGUF filename: {}",
            filename
        ));
    }

    if !filename.ends_with(".gguf") {
        return Err(format!(
            "GGUF filename must end in .gguf, got: {}",
            filename
        ));
    }

    if path.file_name().and_then(|n| n.to_str()) != Some(filename) {
        return Err(format!(
            "Security: GGUF filename must be a basename without path components: {}",
            filename
        ));
    }

    Ok(())
}

/// If `filename` ends with `-NNNNN-of-MMMMM.gguf`, return `(index, total)`.
/// Both numbers must be ASCII digits, `index >= 1`, and `index <= total`.
fn parse_shard_info(filename: &str) -> Option<(u32, u32)> {
    let stem = filename.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let total: u32 = total_str.parse().ok()?;
    let before = &stem[..of_pos];
    let dash_pos = before.rfind('-')?;
    let index_str = &before[dash_pos + 1..];
    if index_str.is_empty() || !index_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let index: u32 = index_str.parse().ok()?;
    if index == 0 || index > total {
        return None;
    }
    Some((index, total))
}

/// The shard set a shard path belongs to: everything before its index (with
/// the trailing '-') and its `-of-MMMMM.gguf` tail. Two shards are siblings
/// only when both parts are equal, so `m-Q8_0-00001-of-00002.gguf` is not in
/// the `m-…-of-00002.gguf` set. `None` if `path` isn't a shard.
fn shard_group(path: &str) -> Option<(&str, &str)> {
    parse_shard_info(path)?;
    let stem = path.strip_suffix(".gguf")?;
    let of_pos = stem.rfind("-of-")?;
    let dash_pos = stem[..of_pos].rfind('-')?;
    // Positions in `path` and `stem` align: `stem` is `path` minus ".gguf".
    Some((&path[..=dash_pos], &path[of_pos..]))
}

/// Given a shard path and a listing of repo files, return all sibling shards
/// in the same set, sorted by index. Returns `None` if `path` isn't a shard.
/// The returned vec is empty only if no matching siblings exist (which
/// shouldn't normally happen since the path itself is a shard).
pub fn collect_shard_set(files: &[(String, u64)], path: &str) -> Option<Vec<(String, u64)>> {
    let group = shard_group(path)?;

    let mut matches: Vec<(u32, String, u64)> = files
        .iter()
        .filter_map(|(f, s)| {
            if shard_group(f)? != group {
                return None;
            }
            let (idx, _) = parse_shard_info(f)?;
            Some((idx, f.clone(), *s))
        })
        .collect();
    matches.sort_by_key(|(i, _, _)| *i);
    if matches.is_empty() {
        return None;
    }
    Some(matches.into_iter().map(|(_, f, s)| (f, s)).collect())
}

/// True if a GGUF path names a vision projector (`mmproj` anywhere in the
/// basename, ignoring case), e.g. `mmproj-model-F16.gguf` or
/// `llava-v1.5-7b-mmproj-Q4_0.gguf`. Projectors are not runnable models.
fn is_mmproj_gguf(path: &str) -> bool {
    let basename = path.rsplit('/').next().unwrap_or(path);
    basename.to_ascii_lowercase().contains("mmproj")
}

/// Convert a flat repo file listing into selection candidates. Each shard
/// group is collapsed to a single entry whose path is the first shard and
/// whose size is the sum of all shards. Non-shard files are passed through
/// unchanged. Vision projectors are excluded. Order is preserved relative to
/// the first occurrence.
fn build_gguf_candidates(files: &[(String, u64)]) -> Vec<(String, u64)> {
    let mut seen_groups: HashSet<(&str, &str)> = HashSet::new();
    let mut out: Vec<(String, u64)> = Vec::new();
    for (f, s) in files {
        if is_mmproj_gguf(f) {
            continue;
        }
        if let Some(group) = shard_group(f) {
            if !seen_groups.insert(group) {
                continue;
            }
            if let Some(shards) = collect_shard_set(files, f) {
                let total: u64 = shards.iter().map(|(_, sz)| *sz).sum();
                let rep = shards[0].0.clone();
                out.push((rep, total));
            }
        } else {
            out.push((f.clone(), *s));
        }
    }
    out
}

/// Validate a GGUF path returned from the HuggingFace API.
/// Unlike `validate_gguf_filename`, this allows subdirectory paths (e.g.
/// `Q4_K_M/model.gguf`) but still rejects path traversal and non-GGUF files.
fn validate_gguf_repo_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("GGUF path must not be empty".to_string());
    }

    // Reject path-traversal components
    for component in path.split('/') {
        if component == ".." || component == "." {
            return Err(format!(
                "Security: path traversal not allowed in GGUF path: {}",
                path
            ));
        }
    }

    // Reject backslashes (Windows-style paths)
    if path.contains('\\') {
        return Err(format!(
            "Security: backslash not allowed in GGUF path: {}",
            path
        ));
    }

    // Reject absolute paths
    if path.starts_with('/') {
        return Err(format!(
            "Security: absolute paths not allowed in GGUF path: {}",
            path
        ));
    }

    if !path.ends_with(".gguf") {
        return Err(format!("GGUF path must end in .gguf, got: {}", path));
    }

    Ok(())
}

fn parse_repo_gguf_entries(entries: Vec<serde_json::Value>) -> Vec<(String, u64)> {
    entries
        .into_iter()
        .filter_map(|e| {
            let path = e.get("path")?.as_str()?.to_string();
            if validate_gguf_repo_path(&path).is_err() {
                return None;
            }
            let size = e.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            // Skip split files (e.g., model-00001-of-00003.gguf) but not the
            // primary file. We look for files that look like quantized models.
            Some((path, size))
        })
        .collect()
}

/// Default directory for llama.cpp GGUF model cache.
/// How far below a models root to look for `.gguf` files.
///
/// A flat scan is not enough: LM Studio stores `publisher/repo/model.gguf`,
/// and anyone pointing `LLMFIT_MODELS_DIR` at a tree with that shape hits the
/// same wall. Three levels covers those layouts while keeping the walk
/// bounded, so a large library does not turn into a full crawl.
pub const GGUF_SCAN_MAX_DEPTH: usize = 3;

/// Collect `.gguf` files under `root`, descending at most `max_depth`
/// directory levels (the root itself is level one).
///
/// The name is tested for the extension before anything asks the filesystem
/// about the entry, so only directories cost a `file_type` call. Unreadable
/// directories are skipped rather than aborting the walk.
fn collect_gguf_files(root: &Path, max_depth: usize) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if max_depth == 0 {
        return files;
    }
    let mut pending = vec![(root.to_path_buf(), 1usize)];

    while let Some((dir, depth)) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let looks_like_model = name.to_string_lossy().to_lowercase().ends_with(".gguf");
            let path = entry.path();

            // Only names that already look like models are resolved, so the
            // extension test is still what does the filtering. `metadata`
            // rather than `DirEntry::file_type` because the latter describes
            // the symlink instead of its target, and a symlinked model in
            // `LLMFIT_MODELS_DIR` is still a model.
            let resolved = looks_like_model
                .then(|| path.metadata())
                .and_then(Result::ok);
            if let Some(meta) = &resolved
                && meta.is_file()
            {
                files.push(path);
                continue;
            }

            if depth >= max_depth {
                continue;
            }
            // Descend into real directories only, which includes one named
            // `foo.gguf`: that is not a model, but what is inside it may be.
            //
            // Directory symlinks are deliberately not followed. Doing so lets
            // the walk leave the models root entirely, or alias a subtree back
            // into itself and count the same model twice, and callers act on
            // the paths returned here. Symlinked model *files* are still
            // resolved above, which is the case that actually came up.
            if entry.file_type().is_ok_and(|file_type| file_type.is_dir()) {
                pending.push((path, depth + 1));
            }
        }
    }
    dedupe_by_target(files)
}

/// Collapse paths that resolve to the same file.
///
/// A symlink and the model it points at both look like models, so a tree
/// holding both would report the same weights twice and inflate the count the
/// TUI shows. Resolution is per collected model rather than per directory
/// entry, so this stays proportional to the number of models found.
///
/// Where a target and an alias both appear, the target wins, so the path
/// handed to callers is the stable one.
fn dedupe_by_target(files: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut chosen: Vec<(PathBuf, bool)> = Vec::with_capacity(files.len());
    let mut seen: HashMap<PathBuf, usize> = HashMap::new();

    for path in files {
        let target = path.canonicalize().unwrap_or_else(|_| path.clone());
        // Ask whether this entry is a link, rather than comparing it to its
        // canonical form. Those differ whenever any parent directory is a
        // symlink, in which case neither the model nor its alias matches the
        // target and the survivor would come down to directory order. Callers
        // look the model up by stem, so the wrong survivor means a model that
        // cannot be found by its real name.
        let is_alias = std::fs::symlink_metadata(&path)
            .map(|meta| meta.file_type().is_symlink())
            .unwrap_or(false);

        match seen.get(&target) {
            Some(&index) => {
                if chosen[index].1 && !is_alias {
                    chosen[index] = (path, false);
                }
            }
            None => {
                seen.insert(target, chosen.len());
                chosen.push((path, is_alias));
            }
        }
    }
    chosen.into_iter().map(|(path, _)| path).collect()
}

pub fn llamacpp_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("LLMFIT_MODELS_DIR") {
        PathBuf::from(dir)
    } else if let Some(cache) = dirs::cache_dir() {
        cache.join("llmfit").join("models")
    } else {
        PathBuf::from(".llmfit").join("models")
    }
}

/// Check whether a binary is available on the system PATH.
/// Cross-platform: uses the `which` crate rather than shelling out to a
/// Unix-only `which` command, so it works on Windows too.
pub fn command_exists(name: &str) -> bool {
    which::which(name).is_ok()
}

/// Directory holding the llama.cpp binaries, when the caller supplied one
/// explicitly (the `--llama-cpp-path` CLI flag). Set once, before any provider
/// detection runs, so lookups stay consistent for the life of the process.
static LLAMA_CPP_PATH_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// Point llama.cpp binary discovery at `dir` for the rest of this process.
///
/// Takes precedence over `LLAMA_CPP_PATH`. Only the first call has an effect,
/// which keeps discovery from changing shape midway through a run. This exists
/// so a caller can override the location without mutating the process
/// environment, which is `unsafe` and racy once other threads are running.
pub fn set_llama_cpp_path_override(dir: PathBuf) -> bool {
    LLAMA_CPP_PATH_OVERRIDE.set(dir).is_ok()
}

/// `name` as an executable file directly inside `dir`: `name.exe` on Windows.
fn find_binary_in(dir: &Path, name: &str) -> Option<String> {
    let candidate = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    candidate
        .is_file()
        .then(|| candidate.to_string_lossy().to_string())
}

/// Find a binary by checking the explicit override, the `LLAMA_CPP_PATH` env
/// var, common install locations, and finally the system PATH via `which`.
fn find_binary(name: &str) -> Option<String> {
    // 1. An explicit override from the caller wins over the environment.
    if let Some(found) = LLAMA_CPP_PATH_OVERRIDE
        .get()
        .and_then(|dir| find_binary_in(dir, name))
    {
        return Some(found);
    }

    // 2. Check LLAMA_CPP_PATH env var next
    if let Ok(dir) = std::env::var("LLAMA_CPP_PATH")
        && let Some(found) = find_binary_in(Path::new(&dir), name)
    {
        return Some(found);
    }

    // 3. Check common install locations
    let mut common_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/usr/local/bin"),
        PathBuf::from("/opt/llama.cpp/build/bin"),
    ];
    if let Some(home) = dirs::home_dir() {
        common_dirs.push(home.join(".local").join("bin"));
    }
    if let Some(found) = common_dirs.iter().find_map(|dir| find_binary_in(dir, name)) {
        return Some(found);
    }

    // 4. Fall back to PATH lookup
    which::which(name)
        .ok()
        .map(|p| p.to_string_lossy().to_string())
}

/// Check if a llama-server is reachable at the given URL by probing its
/// health endpoint. Returns `true` if the server responds with a 2xx status.
fn probe_llama_server(base_url: &str) -> bool {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    ureq::get(&url)
        .config()
        .timeout_global(Some(std::time::Duration::from_secs(2)))
        .build()
        .call()
        .map(|resp| resp.status().is_success())
        .unwrap_or(false)
}

/// Simple percent-encoding for URL query parameters.
mod urlencoding {
    pub fn encode(s: &str) -> String {
        let mut result = String::with_capacity(s.len() * 3);
        for byte in s.bytes() {
            match byte {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    result.push(byte as char);
                }
                _ => {
                    result.push('%');
                    result.push_str(&format!("{:02X}", byte));
                }
            }
        }
        result
    }
}

impl ModelProvider for LlamaCppProvider {
    fn name(&self) -> &str {
        "llama.cpp"
    }

    fn is_available(&self) -> bool {
        self.llama_cli.is_some() || self.llama_server.is_some() || self.server_running
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String> {
        // model_tag can be:
        // 1. A HuggingFace repo ID like "bartowski/Llama-3.1-8B-Instruct-GGUF"
        // 2. A repo_id/filename like "bartowski/Llama-3.1-8B-Instruct-GGUF/Q4_K_M.gguf"
        // 3. A short search term like "llama-3.1-8b"

        // If it contains a slash and ends with .gguf, treat as repo/file
        if model_tag.matches('/').count() >= 2 && model_tag.ends_with(".gguf") {
            let parts: Vec<&str> = model_tag.splitn(3, '/').collect();
            if parts.len() == 3 {
                let repo = format!("{}/{}", parts[0], parts[1]);
                let filename = parts[2];
                return self.download_gguf(&repo, filename);
            }
        }

        // If it looks like a repo (org/name), list files and pick the best
        if model_tag.contains('/') {
            let files = Self::list_repo_gguf_files(model_tag);
            if files.is_empty() {
                return Err(format!("No GGUF files found in repository '{}'", model_tag));
            }
            // Pick a reasonable default (Q4_K_M or similar)
            if let Some((filename, _)) = Self::select_best_gguf(&files, 999.0) {
                return self.download_gguf(model_tag, &filename);
            }
            // Fallback: the first file that is not a vision projector
            let Some((filename, _)) = files.iter().find(|(f, _)| !is_mmproj_gguf(f)) else {
                return Err(format!(
                    "Repository '{}' only contains vision projector (mmproj) GGUF files",
                    model_tag
                ));
            };
            return self.download_gguf(model_tag, filename);
        }

        // Otherwise, search HuggingFace for GGUF repos
        let results = Self::search_hf_gguf(model_tag);
        if results.is_empty() {
            return Err(format!(
                "No GGUF models found on HuggingFace for '{}'",
                model_tag
            ));
        }
        // Use the first result
        let (repo_id, _) = &results[0];
        let files = Self::list_repo_gguf_files(repo_id);
        if files.is_empty() {
            return Err(format!("No GGUF files found in repository '{}'", repo_id));
        }
        if let Some((filename, _)) = Self::select_best_gguf(&files, 999.0) {
            return self.download_gguf(repo_id, &filename);
        }
        let Some((filename, _)) = files.iter().find(|(f, _)| !is_mmproj_gguf(f)) else {
            return Err(format!(
                "Repository '{}' only contains vision projector (mmproj) GGUF files",
                repo_id
            ));
        };
        self.download_gguf(repo_id, filename)
    }
}

// ---------------------------------------------------------------------------
// Docker Model Runner provider
// ---------------------------------------------------------------------------

/// Docker Model Runner — Docker Desktop's built-in model serving feature.
///
/// Exposes an OpenAI-compatible API at `http://localhost:12434` by default.
/// Models are listed via `GET /engines` and pulled via `docker model pull`.
pub struct DockerModelRunnerProvider {
    base_url: String,
}

/// Check if Docker Desktop is running on Linux by looking for its socket or process.
/// Returns `true` if Docker Desktop appears to be active, `false` otherwise.
/// This avoids a slow HTTP timeout on Linux systems without Docker Desktop.
fn is_docker_desktop_running() -> bool {
    // Docker Desktop on Linux creates a specific socket path
    if std::path::Path::new("/run/docker-desktop/docker.sock").exists()
        || std::path::Path::new(
            &std::env::var("HOME")
                .map(|h| format!("{h}/.docker/desktop/docker.sock"))
                .unwrap_or_default(),
        )
        .exists()
    {
        return true;
    }
    // Fall back to checking if the DOCKER_MODEL_RUNNER_HOST env var is explicitly set
    // to a non-empty value (an empty string means the user hasn't configured it).
    std::env::var("DOCKER_MODEL_RUNNER_HOST")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

/// Check whether the Docker Desktop application is installed, regardless of
/// whether it is currently running (#731). The Model Runner API probe only
/// succeeds while Docker Desktop is up, so this is what lets the UI say
/// "installed (not running)" instead of "not detected".
pub fn docker_desktop_installed() -> bool {
    docker_desktop_install_candidates(
        std::env::var("ProgramFiles").ok().as_deref(),
        dirs::home_dir().as_deref(),
    )
    .iter()
    .any(|p| p.exists())
}

/// Filesystem locations that identify a Docker Desktop (or docker-model
/// plugin) install. Pure so tests can cover the per-OS layouts; `exists()`
/// checks happen in [`docker_desktop_installed`].
fn docker_desktop_install_candidates(
    program_files: Option<&str>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(pf) = program_files {
        let docker = Path::new(pf).join("Docker").join("Docker");
        // Classic layout, and the frontend/ layout used by newer releases
        // (e.g. C:\Program Files\Docker\Docker\frontend\Docker Desktop.exe).
        candidates.push(docker.join("Docker Desktop.exe"));
        candidates.push(docker.join("frontend").join("Docker Desktop.exe"));
        candidates.push(Path::new(pf).join("Docker").join("cli-plugins"));
    }
    candidates.push(PathBuf::from("/Applications/Docker.app"));
    candidates.push(PathBuf::from("/opt/docker-desktop"));
    if let Some(home) = home {
        candidates.push(home.join("Applications").join("Docker.app"));
        candidates.push(home.join(".docker").join("desktop"));
        // Standalone Model Runner plugin (docker-model), installable
        // without Docker Desktop on Docker CE.
        let plugins = home.join(".docker").join("cli-plugins");
        candidates.push(plugins.join("docker-model"));
        candidates.push(plugins.join("docker-model.exe"));
    }
    candidates
}

fn normalize_docker_mr_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() {
        return None;
    }

    if host.starts_with("http://") || host.starts_with("https://") {
        return Some(host.to_string());
    }

    if host.contains("://") {
        return None;
    }

    Some(format!("http://{host}"))
}

impl Default for DockerModelRunnerProvider {
    fn default() -> Self {
        let base_url = std::env::var("DOCKER_MODEL_RUNNER_HOST")
            .ok()
            .and_then(|raw| {
                let normalized = normalize_docker_mr_host(&raw);
                if normalized.is_none() {
                    eprintln!(
                        "Warning: could not parse DOCKER_MODEL_RUNNER_HOST='{}'. \
                         Expected host:port or http(s)://host:port",
                        raw
                    );
                }
                normalized
            })
            .unwrap_or_else(|| "http://localhost:12434".to_string());
        Self { base_url }
    }
}

impl DockerModelRunnerProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_base_url(url: &str) -> Self {
        Self {
            base_url: url.to_string(),
        }
    }

    fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url.trim_end_matches('/'))
    }

    /// Single-pass startup probe.
    /// Returns `(available, installed_models, count)`.
    pub fn detect_with_installed(&self) -> (bool, HashSet<String>, usize) {
        self.detect_with_desktop_check(is_docker_desktop_running)
    }

    fn detect_with_desktop_check(
        &self,
        desktop_running: impl FnOnce() -> bool,
    ) -> (bool, HashSet<String>, usize) {
        // Docker Model Runner is a Docker Desktop feature. On Linux, Docker Desktop
        // is uncommon. Skip the HTTP probe if Docker Desktop is not running to avoid
        // a ~800ms timeout on every startup.
        if cfg!(target_os = "linux") && !desktop_running() {
            return (false, HashSet::new(), 0);
        }

        let mut set = HashSet::new();
        let Ok(resp) = ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_millis(800)))
            .build()
            .call()
        else {
            return (false, set, 0);
        };

        let server_header = resp
            .headers()
            .get("server")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return (false, set, 0);
        };
        // Identity gate (#791, #790): import only when the endpoint positively
        // identifies as Docker Model Runner, so a foreign OpenAI server on the
        // port is not imported. Measured 2026-09-01: a live docker/model-runner
        // lists models with owned_by "docker" (plus a per-model `dmr` object)
        // and sends no Server header. A runner with no models yet returns an
        // empty list with no marker, so that case falls back to the root
        // banner probe.
        let identity = classify_openai_endpoint(server_header.as_deref(), &list);
        let identified = identity == OpenAiEndpointIdentity::DockerModelRunner
            || (list.data.is_empty()
                && identity == OpenAiEndpointIdentity::Unrecognized
                && endpoint_is_docker_model_runner_root(
                    &self.base_url,
                    std::time::Duration::from_millis(800),
                ));
        if !identified {
            return (false, HashSet::new(), 0);
        }
        let engines = list.data;
        let count = engines.len();
        for e in engines {
            let lower = e.id.to_lowercase();
            set.insert(lower.clone());
            // Also insert the model part after the namespace (e.g. "ai/llama3.1" → "llama3.1")
            if let Some(name) = lower.split('/').next_back()
                && name != lower
            {
                set.insert(name.to_string());
            }
            // Strip quantization tag if present (e.g. "llama3.1:8B-Q4_K_M" → "llama3.1:8b")
            if let Some(base) = lower.split(':').next() {
                set.insert(base.to_string());
            }
        }
        (true, set, count)
    }

    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let (_, set, count) = self.detect_with_installed();
        (set, count)
    }
}

impl ModelProvider for DockerModelRunnerProvider {
    fn name(&self) -> &str {
        "Docker Model Runner"
    }

    fn is_available(&self) -> bool {
        let Ok(resp) = ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(2)))
            .build()
            .call()
        else {
            return false;
        };
        let server_header = resp
            .headers()
            .get("server")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return false;
        };
        // Report available only when the endpoint identifies as Docker Model
        // Runner, matching the identity gate used for model import. An empty
        // model list carries no marker, so it falls back to the root banner.
        let identity = classify_openai_endpoint(server_header.as_deref(), &list);
        identity == OpenAiEndpointIdentity::DockerModelRunner
            || (list.data.is_empty()
                && identity == OpenAiEndpointIdentity::Unrecognized
                && endpoint_is_docker_model_runner_root(
                    &self.base_url,
                    std::time::Duration::from_secs(2),
                ))
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String> {
        let tag = model_tag.to_string();
        let (tx, rx) = std::sync::mpsc::channel();

        std::thread::spawn(move || {
            let _ = tx.send(PullEvent::Progress {
                status: format!("Pulling {} via docker model pull...", tag),
                percent: None,
            });

            // `--` terminates option parsing so a tag beginning with `-`
            // cannot inject docker CLI flags.
            let result = std::process::Command::new("docker")
                .args(["model", "pull", "--", &tag])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .output();

            match result {
                Ok(output) if output.status.success() => {
                    let _ = tx.send(PullEvent::Done);
                }
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let _ = tx.send(PullEvent::Error(format!(
                        "docker model pull failed: {}",
                        stderr.trim()
                    )));
                }
                Err(e) => {
                    let _ = tx.send(PullEvent::Error(format!("Failed to run docker: {e}")));
                }
            }
        });

        Ok(PullHandle {
            model_tag: model_tag.to_string(),
            receiver: rx,
        })
    }
}

// ---------------------------------------------------------------------------
// LM Studio provider
// ---------------------------------------------------------------------------

/// LM Studio — local model server with REST API for model management.
///
/// Exposes an OpenAI-compatible API plus management endpoints at
/// `http://127.0.0.1:1234` by default. Models are downloaded via
/// `POST /api/v1/models/download` and listed via `GET /v1/models`.
pub struct LmStudioProvider {
    base_url: String,
    api_key: Option<String>,
}

/// Check whether the LM Studio application is installed, regardless of
/// whether its local server is running (#731). LM Studio's REST API is off
/// until the user starts the server (or `lms server start`), so the HTTP
/// probe alone reports installed-but-idle copies as missing.
pub fn lmstudio_app_installed() -> bool {
    if command_exists("lms") {
        return true;
    }
    lmstudio_install_candidates(
        std::env::var("ProgramFiles").ok().as_deref(),
        std::env::var("LOCALAPPDATA").ok().as_deref(),
        dirs::home_dir().as_deref(),
    )
    .iter()
    .any(|p| p.exists())
}

/// Filesystem locations that identify an LM Studio install. Pure so tests
/// can cover the per-OS layouts; `exists()` checks happen in
/// [`lmstudio_app_installed`].
fn lmstudio_install_candidates(
    program_files: Option<&str>,
    local_app_data: Option<&str>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    // Windows per-machine install (e.g. C:\Program Files\LM Studio\LM Studio.exe).
    if let Some(pf) = program_files {
        candidates.push(Path::new(pf).join("LM Studio").join("LM Studio.exe"));
    }
    // Windows per-user install (the installer default).
    if let Some(lad) = local_app_data {
        candidates.push(
            Path::new(lad)
                .join("Programs")
                .join("LM Studio")
                .join("LM Studio.exe"),
        );
    }
    candidates.push(PathBuf::from("/Applications/LM Studio.app"));
    if let Some(home) = home {
        candidates.push(home.join("Applications").join("LM Studio.app"));
        // ~/.lmstudio is created on first run on every OS (models, lms CLI).
        candidates.push(home.join(".lmstudio"));
    }
    candidates
}

/// Where LM Studio keeps downloaded models. Pure so tests can cover it
/// without a home directory, mirroring [`lmstudio_install_candidates`].
fn lmstudio_models_dir_for(home: Option<&Path>) -> Option<PathBuf> {
    Some(home?.join(".lmstudio").join("models"))
}

fn lmstudio_models_dir() -> Option<PathBuf> {
    lmstudio_models_dir_for(dirs::home_dir().as_deref())
}

/// Identifiers for every model in LM Studio's models directory.
///
/// The HTTP API only advertises models that are currently *loaded*, so a
/// library of thirteen with one loaded is reported as one. The download is
/// what makes a model installed, not whether it happens to be resident, so
/// the directory is the only complete picture.
///
/// Layout is `<models>/<publisher>/<repo>/<file>.gguf`. These names are
/// matched by equality (see [`is_model_installed_lmstudio_disk`]) rather than
/// the substring rule used for API ids, so only canonical forms go in:
/// feeding loose stems to a substring matcher makes `llama` match
/// `meta-llama-3.1-8b-instruct`.
///
/// Returns `(names, model_count)`. `mmproj-*` files are vision projectors
/// shipped beside a model rather than models of their own, so they are not
/// counted.
pub fn scan_lmstudio_models_dir() -> (HashSet<String>, usize) {
    scan_lmstudio_models_dir_at(lmstudio_models_dir().as_deref())
}

fn scan_lmstudio_models_dir_at(root: Option<&Path>) -> (HashSet<String>, usize) {
    let mut set = HashSet::new();
    let mut repos = HashSet::new();
    let Some(root) = root else {
        return (set, 0);
    };

    for path in collect_gguf_files(root, GGUF_SCAN_MAX_DEPTH) {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let stem = stem.to_lowercase();
        if stem.starts_with("mmproj-") {
            continue;
        }

        set.insert(stem.clone());
        if let Some(base) = strip_gguf_quant_suffix(&stem) {
            set.insert(base);
        }

        let repo = path
            .parent()
            .and_then(|d| d.file_name())
            .map(|n| n.to_string_lossy().to_lowercase());
        let publisher = path
            .parent()
            .and_then(|d| d.parent())
            .and_then(|d| d.file_name())
            .map(|n| n.to_string_lossy().to_lowercase());

        if let Some(repo) = repo {
            repos.insert(repo.clone());
            // LM Studio appends `-GGUF` to the repo it downloaded from; the
            // catalog id does not carry it.
            let trimmed = repo.trim_end_matches("-gguf").to_string();
            if let Some(publisher) = publisher {
                set.insert(format!("{publisher}/{repo}"));
                set.insert(format!("{publisher}/{trimmed}"));
            }
            set.insert(trimmed);
            set.insert(repo);
        }
    }

    let count = repos.len();
    (set, count)
}

/// Candidate ids for the equality-matched disk path.
///
/// Deliberately not [`hf_name_to_lmstudio_candidates`], which also offers a
/// form with `-instruct`, `-chat`, `-hf` and `-it` removed. Widening the net
/// that way is reasonable for a substring search, but under equality it
/// collides: it reduces the distinct `gemma-4-12b-it` entry to `gemma-4-12b`,
/// so an installed base model would mark the IT variant installed too.
fn hf_name_to_lmstudio_disk_candidates(hf_name: &str) -> Vec<String> {
    let full = hf_name.to_lowercase();
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    if repo == full {
        vec![full]
    } else {
        vec![full, repo]
    }
}

/// Is this catalog model present in LM Studio's models directory?
///
/// Deliberately equality rather than the substring test used for API ids:
/// these names come from directory and file names, which are numerous enough
/// that a substring rule starts matching unrelated catalog entries.
pub fn is_model_installed_lmstudio_disk(hf_name: &str, on_disk: &HashSet<String>) -> bool {
    hf_name_to_lmstudio_disk_candidates(hf_name)
        .iter()
        .any(|candidate| on_disk.contains(candidate))
}

fn normalize_lmstudio_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() {
        return None;
    }

    if host.starts_with("http://") || host.starts_with("https://") {
        return Some(host.to_string());
    }

    if host.contains("://") {
        return None;
    }

    Some(format!("http://{host}"))
}

/// Base URL of the LM Studio server: `LMSTUDIO_HOST` or the default port.
pub fn lmstudio_url() -> String {
    std::env::var("LMSTUDIO_HOST")
        .ok()
        .and_then(|raw| {
            let normalized = normalize_lmstudio_host(&raw);
            if normalized.is_none() {
                warn_once(
                    &LMSTUDIO_HOST_WARNING,
                    &format!(
                        "Warning: could not parse LMSTUDIO_HOST='{raw}'. \
                         Expected host:port or http(s)://host:port"
                    ),
                );
            }
            normalized
        })
        .unwrap_or_else(|| "http://127.0.0.1:1234".to_string())
}

pub fn lmstudio_api_key() -> Option<String> {
    std::env::var("LMSTUDIO_API_KEY")
        .ok()
        .filter(|k| !k.is_empty())
}

impl Default for LmStudioProvider {
    fn default() -> Self {
        Self {
            base_url: lmstudio_url(),
            api_key: lmstudio_api_key(),
        }
    }
}

impl LmStudioProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_base_url(url: &str) -> Self {
        Self {
            base_url: url.to_string(),
            api_key: None,
        }
    }

    fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url.trim_end_matches('/'))
    }

    fn download_url(&self) -> String {
        format!(
            "{}/api/v1/models/download",
            self.base_url.trim_end_matches('/')
        )
    }

    /// Single-pass startup probe.
    /// Returns `(available, installed_models, count)`.
    pub fn detect_with_installed(&self) -> (bool, HashSet<String>, usize) {
        let mut set = HashSet::new();
        let Ok(resp) = ({
            let mut req = ureq::get(&self.models_url())
                .config()
                .timeout_global(Some(std::time::Duration::from_millis(800)))
                .build();
            if let Some(ref key) = self.api_key {
                req = req.header("Authorization", &format!("Bearer {}", key));
            }
            req.call()
        }) else {
            return (false, set, 0);
        };

        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return (false, set, 0);
        };
        // Identity gate (#791, #790): LM Studio is identified by its native
        // /api/v0 API, not by the OpenAI-compatible /v1 shape (a generic Express
        // server would share the framework header). Import only when the
        // endpoint answers /api/v0/models with LM Studio's native schema.
        // Measured 2026-09-01 against LM Studio 0.4.23.
        if lmstudio_native_models(
            &self.base_url,
            self.api_key.as_deref(),
            std::time::Duration::from_millis(800),
        )
        .is_none()
        {
            return (false, set, 0);
        }
        let models = list.data;
        let count = models.len();
        for m in models {
            let lower = m.id.to_lowercase();
            set.insert(lower.clone());
            // Also insert the model part after the publisher (e.g. "lmstudio-community/Qwen3-1.7B-MLX-4bit" → "qwen3-1.7b-mlx-4bit")
            if let Some(name) = lower.split('/').next_back()
                && name != lower
            {
                set.insert(name.to_string());
            }
        }
        (true, set, count)
    }

    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let (_, set, count) = self.detect_with_installed();
        (set, count)
    }
}

#[derive(serde::Deserialize)]
struct LmStudioModelList {
    data: Vec<LmStudioModel>,
}

#[derive(serde::Deserialize)]
struct LmStudioModel {
    /// Model id, e.g. "lmstudio-community/Qwen3-1.7B-MLX-4bit"
    id: String,
}

fn lmstudio_download_status_url(base_url: &str, job_id: &str) -> String {
    format!(
        "{}/api/v1/models/download/status/{job_id}",
        base_url.trim_end_matches('/')
    )
}

#[derive(serde::Deserialize)]
struct LmStudioDownloadResponse {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    status: String,
    #[serde(default)]
    #[allow(dead_code)]
    total_size_bytes: Option<u64>,
}

fn lmstudio_response_job_id(resp: &LmStudioDownloadResponse) -> Option<&str> {
    resp.job_id.as_deref().filter(|job_id| !job_id.is_empty())
}

#[derive(serde::Deserialize)]
struct LmStudioDownloadStatus {
    #[serde(default)]
    status: String,
    #[serde(default)]
    progress: Option<f64>,
    #[serde(default)]
    downloaded_bytes: Option<u64>,
    #[serde(default)]
    total_size_bytes: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
enum LmStudioDownloadTerminalStatus {
    Done,
    Failed,
}

fn lmstudio_download_status_percent(st: &LmStudioDownloadStatus) -> Option<f64> {
    st.progress
        .map(|p| p * 100.0)
        .or_else(|| match (st.downloaded_bytes, st.total_size_bytes) {
            (Some(dl), Some(total)) if total > 0 => Some(dl as f64 / total as f64 * 100.0),
            _ => None,
        })
}

fn lmstudio_download_terminal_status(status: &str) -> Option<LmStudioDownloadTerminalStatus> {
    match status {
        "completed" | "already_downloaded" => Some(LmStudioDownloadTerminalStatus::Done),
        "failed" => Some(LmStudioDownloadTerminalStatus::Failed),
        _ => None,
    }
}

fn lmstudio_empty_status_limit_reached(status: &str, empty_statuses: &mut usize) -> bool {
    if status.is_empty() {
        *empty_statuses += 1;
    } else {
        *empty_statuses = 0;
    }
    *empty_statuses >= 3
}

#[derive(Debug, PartialEq, Eq)]
enum LmStudioStatusPollResult {
    Finished,
    Fallback,
}

fn poll_lmstudio_download_status(
    status_url: &str,
    api_key: Option<&str>,
    tx: &std::sync::mpsc::Sender<PullEvent>,
    poll_interval: std::time::Duration,
    poll_budget: &mut usize,
) -> LmStudioStatusPollResult {
    let _ = tx.send(PullEvent::Progress {
        status: "Downloading via LM Studio (tracking status)...".to_string(),
        percent: None,
    });

    let mut empty_statuses = 0;
    while *poll_budget > 0 {
        *poll_budget -= 1;
        std::thread::sleep(poll_interval);

        let mut req = ureq::get(status_url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(5)))
            .build();
        if let Some(key) = api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }
        let Ok(resp) = req.call() else {
            return LmStudioStatusPollResult::Fallback;
        };

        let Ok(st) = resp.into_body().read_json::<LmStudioDownloadStatus>() else {
            return LmStudioStatusPollResult::Fallback;
        };

        if lmstudio_empty_status_limit_reached(&st.status, &mut empty_statuses) {
            return LmStudioStatusPollResult::Fallback;
        }

        match lmstudio_download_terminal_status(&st.status) {
            Some(LmStudioDownloadTerminalStatus::Done) => {
                let _ = tx.send(PullEvent::Progress {
                    status: "Download complete".to_string(),
                    percent: Some(100.0),
                });
                let _ = tx.send(PullEvent::Done);
                return LmStudioStatusPollResult::Finished;
            }
            Some(LmStudioDownloadTerminalStatus::Failed) => {
                let _ = tx.send(PullEvent::Error("LM Studio download failed".to_string()));
                return LmStudioStatusPollResult::Finished;
            }
            None => {
                let _ = tx.send(PullEvent::Progress {
                    status: "Downloading via LM Studio...".to_string(),
                    percent: lmstudio_download_status_percent(&st),
                });
            }
        }
    }

    let _ = tx.send(PullEvent::Error("LM Studio download timed out".to_string()));
    LmStudioStatusPollResult::Finished
}

fn poll_lmstudio_installed_models(
    models_url: &str,
    api_key: Option<&str>,
    model_tag: &str,
    tx: &std::sync::mpsc::Sender<PullEvent>,
    poll_interval: std::time::Duration,
    max_polls: usize,
) {
    let candidates = hf_name_to_lmstudio_candidates(model_tag);

    let _ = tx.send(PullEvent::Progress {
        status: "Downloading via LM Studio (tracking)...".to_string(),
        percent: None,
    });

    for poll_num in 0..max_polls {
        std::thread::sleep(poll_interval);

        let mut req = ureq::get(models_url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(5)))
            .build();
        if let Some(key) = api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }
        let Ok(resp) = req.call() else {
            continue;
        };

        let Ok(list) = resp.into_body().read_json::<LmStudioModelList>() else {
            continue;
        };

        let installed: HashSet<String> =
            list.data.into_iter().map(|m| m.id.to_lowercase()).collect();

        for candidate in &candidates {
            if installed.contains(candidate.as_str()) {
                let _ = tx.send(PullEvent::Progress {
                    status: "Download complete".to_string(),
                    percent: Some(100.0),
                });
                let _ = tx.send(PullEvent::Done);
                return;
            }
        }

        // Send periodic progress so the UI knows we're still tracking the
        // background download.
        if poll_num % 10 == 9 {
            let elapsed_secs = (poll_num + 1) as u64 * poll_interval.as_secs();
            let _ = tx.send(PullEvent::Progress {
                status: format!("Downloading via LM Studio ({}s elapsed)...", elapsed_secs),
                percent: None,
            });
        }
    }

    let _ = tx.send(PullEvent::Error("LM Studio download timed out".to_string()));
}

impl ModelProvider for LmStudioProvider {
    fn name(&self) -> &str {
        "LM Studio"
    }

    fn is_available(&self) -> bool {
        // Report available only when the native /api/v0 API confirms LM Studio,
        // matching the identity gate used for model import.
        lmstudio_native_models(
            &self.base_url,
            self.api_key.as_deref(),
            std::time::Duration::from_secs(2),
        )
        .is_some()
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, model_tag: &str) -> Result<PullHandle, String> {
        let download_url = self.download_url();
        let models_url = self.models_url();
        let base_url = self.base_url.clone();
        let api_key = self.api_key.clone();
        let tag = match lmstudio_pull_tag(model_tag) {
            Some(t) => t,
            None => {
                return Err(format!(
                    "Could not find a GGUF file for '{model_tag}'. \
                     LM Studio downloads need a HuggingFace repo that contains \
                     GGUF weights (e.g. bartowski/ or ggml-org/ variants)."
                ));
            }
        };
        let model_tag_owned = model_tag.to_string();
        let (tx, rx) = std::sync::mpsc::channel();

        let body = serde_json::json!({
            "model": tag,
        });

        std::thread::spawn(move || {
            // LM Studio may stream download progress as newline-delimited JSON
            // from the POST response, or it may acknowledge the request and
            // close the stream while the download proceeds in the background.
            // In the latter case we poll the per-job status endpoint when a
            // job id is available, falling back to the installed models list.
            let mut req = ureq::post(&download_url)
                .config()
                .timeout_global(Some(std::time::Duration::from_secs(3600)))
                .build();
            if let Some(ref key) = api_key {
                req = req.header("Authorization", &format!("Bearer {}", key));
            }
            let resp = req.send_json(&body);

            match resp {
                Ok(resp) => {
                    use std::io::Read;
                    let mut body = String::new();
                    let _ = resp.into_body().into_reader().read_to_string(&mut body);

                    // LM Studio 0.4.20 answers the POST with a single
                    // pretty-printed JSON object spanning multiple lines;
                    // older/streaming variants emit NDJSON or SSE lines.
                    // Parse the whole body as one JSON document first so the
                    // job_id is not lost, then fall back to per-line parsing.
                    let chunks: Vec<String> =
                        if serde_json::from_str::<serde_json::Value>(body.trim()).is_ok() {
                            vec![body.trim().to_string()]
                        } else {
                            body.lines().map(str::to_string).collect()
                        };

                    let mut saw_completion = false;
                    let mut job_id: Option<String> = None;
                    for line in chunks {
                        if line.is_empty() {
                            continue;
                        }

                        // Handle SSE "data: {json}" or plain JSON lines
                        let json_str = line.strip_prefix("data: ").unwrap_or(&line);

                        if let Ok(dl_resp) =
                            serde_json::from_str::<LmStudioDownloadResponse>(json_str)
                            && let Some(id) = lmstudio_response_job_id(&dl_resp)
                        {
                            job_id = Some(id.to_string());
                        }

                        // Try single status object, then first element of an array
                        let status_opt: Option<LmStudioDownloadStatus> =
                            serde_json::from_str(json_str).ok().or_else(|| {
                                serde_json::from_str::<Vec<LmStudioDownloadStatus>>(json_str)
                                    .ok()
                                    .and_then(|v| v.into_iter().next())
                            });

                        // Also try the initial response format.
                        if status_opt.is_none() {
                            if let Ok(dl_resp) =
                                serde_json::from_str::<LmStudioDownloadResponse>(json_str)
                            {
                                if dl_resp.status == "already_downloaded" {
                                    let _ = tx.send(PullEvent::Progress {
                                        status: "Already downloaded".to_string(),
                                        percent: Some(100.0),
                                    });
                                    let _ = tx.send(PullEvent::Done);
                                    return;
                                }
                                if dl_resp.status == "failed" {
                                    let _ = tx.send(PullEvent::Error(
                                        "LM Studio download failed".to_string(),
                                    ));
                                    return;
                                }

                                let _ = tx.send(PullEvent::Progress {
                                    status: format!(
                                        "Downloading via LM Studio ({})",
                                        dl_resp.status
                                    ),
                                    percent: Some(0.0),
                                });
                                continue;
                            }
                            continue;
                        }

                        let st = status_opt.unwrap();

                        match lmstudio_download_terminal_status(&st.status) {
                            Some(LmStudioDownloadTerminalStatus::Done) => {
                                let _ = tx.send(PullEvent::Progress {
                                    status: "Download complete".to_string(),
                                    percent: Some(100.0),
                                });
                                let _ = tx.send(PullEvent::Done);
                                saw_completion = true;
                                break;
                            }
                            Some(LmStudioDownloadTerminalStatus::Failed) => {
                                let _ = tx.send(PullEvent::Error(
                                    "LM Studio download failed".to_string(),
                                ));
                                return;
                            }
                            None => {}
                        }

                        let _ = tx.send(PullEvent::Progress {
                            status: "Downloading via LM Studio...".to_string(),
                            percent: lmstudio_download_status_percent(&st),
                        });
                    }

                    if !saw_completion {
                        // Stream ended without a completion event. The POST
                        // succeeded so LM Studio accepted the request — it
                        // is likely downloading in the background. Poll
                        // per-job status when possible; otherwise fall back
                        // to the installed models list to detect completion.
                        let poll_interval = std::time::Duration::from_secs(3);
                        let mut poll_budget = 600; // 30 minutes max

                        if let Some(ref job_id) = job_id {
                            let status_url = lmstudio_download_status_url(&base_url, job_id);
                            if poll_lmstudio_download_status(
                                &status_url,
                                api_key.as_deref(),
                                &tx,
                                poll_interval,
                                &mut poll_budget,
                            ) == LmStudioStatusPollResult::Finished
                            {
                                return;
                            }
                        }

                        poll_lmstudio_installed_models(
                            &models_url,
                            api_key.as_deref(),
                            &model_tag_owned,
                            &tx,
                            poll_interval,
                            poll_budget,
                        );
                    }
                }
                Err(e) => {
                    let _ = tx.send(PullEvent::Error(format!("LM Studio download error: {e}")));
                }
            }
        });

        Ok(PullHandle {
            model_tag: model_tag.to_string(),
            receiver: rx,
        })
    }
}

// ---------------------------------------------------------------------------
// LM Studio name-matching helpers
// ---------------------------------------------------------------------------

/// LM Studio uses HuggingFace model names directly. We match against the
/// model's GGUF sources and common naming patterns.
pub fn hf_name_to_lmstudio_candidates(hf_name: &str) -> Vec<String> {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    let mut candidates = vec![hf_name.to_lowercase()];
    if repo != hf_name.to_lowercase() {
        candidates.push(repo.clone());
    }
    // Strip common suffixes for matching
    let stripped = repo
        .replace("-instruct", "")
        .replace("-chat", "")
        .replace("-hf", "")
        .replace("-it", "");
    if stripped != repo {
        candidates.push(stripped);
    }
    candidates
}

/// Check if any LM Studio candidates for an HF model appear in the installed set.
pub fn is_model_installed_lmstudio(hf_name: &str, installed: &HashSet<String>) -> bool {
    let candidates = hf_name_to_lmstudio_candidates(hf_name);
    candidates.iter().any(|candidate| {
        installed
            .iter()
            .any(|installed_name| installed_name.contains(candidate))
    })
}

/// Returns `true` when we can reasonably expect LM Studio to download this
/// model. LM Studio requires a direct `.gguf` file link, so we check for
/// known GGUF repos or heuristic candidates. Catalog short names (no slash)
/// and full URLs are always accepted.
pub fn has_lmstudio_mapping(hf_name: &str) -> bool {
    if hf_name.is_empty() {
        return false;
    }
    // Full URLs and catalog short names are always accepted
    if hf_name.starts_with("http://") || hf_name.starts_with("https://") || !hf_name.contains('/') {
        return true;
    }
    // Check for known GGUF repo mapping (local, no network)
    if lookup_gguf_repo(hf_name).is_some() {
        return true;
    }
    // Heuristic: check if any candidate GGUF repo exists (may probe network)
    first_existing_gguf_repo(hf_name).is_some()
}

/// Build a HuggingFace resolve URL for a specific GGUF file.
fn lmstudio_gguf_resolve_url(repo_id: &str, filename: &str) -> String {
    format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id, filename
    )
}

fn lmstudio_memory_info() -> sysinfo::System {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys
}

/// Try to find a direct GGUF file URL for an HF model name.
///
/// Used to verify a repo actually ships llama.cpp-compatible GGUF weights
/// before we hand LM Studio its repo URL (LM Studio 404s on repos without
/// downloadable artifacts). This function looks up known GGUF repos, lists
/// their files, selects the best quantization that fits in system RAM, and
/// returns a resolve URL; `lmstudio_pull_tag` converts it back to the repo
/// URL form the download API accepts.
///
/// Returns `None` if no GGUF files are found or the network is unavailable.
fn lmstudio_find_gguf_url(hf_name: &str) -> Option<String> {
    let sys = lmstudio_memory_info();
    let system_ram_gb = sys.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    // Leave headroom for OS and overhead
    let budget_gb = system_ram_gb * 0.85;

    // Try known mappings first
    if let Some(repo) = lookup_gguf_repo(hf_name)
        && let Some(url) = try_gguf_repo(repo, budget_gb)
    {
        return Some(url);
    }

    // Try heuristic candidates (bartowski/, ggml-org/, TheBloke/)
    for candidate in hf_name_to_gguf_candidates(hf_name) {
        if let Some(url) = try_gguf_repo(&candidate, budget_gb) {
            return Some(url);
        }
    }

    // Try the base repo itself (some repos host GGUF directly)
    if hf_name.contains('/')
        && let Some(url) = try_gguf_repo(hf_name, budget_gb)
    {
        return Some(url);
    }

    None
}

/// Try to find a GGUF file in a specific repo.
fn try_gguf_repo(repo_id: &str, budget_gb: f64) -> Option<String> {
    let files = LlamaCppProvider::list_repo_gguf_files(repo_id);
    if files.is_empty() {
        return None;
    }
    let (filename, _) = LlamaCppProvider::select_best_gguf(&files, budget_gb)?;
    Some(lmstudio_gguf_resolve_url(repo_id, &filename))
}

/// Given an HF model name, return the model identifier to use for LM Studio download.
///
/// LM Studio's `POST /api/v1/models/download` accepts the HuggingFace repo
/// URL form (`https://huggingface.co/{owner}/{repo}`) and selects the
/// quantization itself. Verified against LM Studio 0.4.20: a direct link to
/// a `.gguf` file is rejected with HTTP 400 "Invalid HuggingFace model URL
/// format", and a bare `owner/repo` id is rejected for community artifacts.
/// We still resolve a concrete GGUF file first so we only hand LM Studio
/// repos that actually ship llama.cpp-compatible weights, then convert the
/// resolve URL back to the repo URL form the API accepts.
///
/// Full HTTP(S) URLs are passed through unchanged. Bare short names (no slash)
/// are assumed to be LM Studio first-party catalog entries.
pub fn lmstudio_pull_tag(hf_name: &str) -> Option<String> {
    if hf_name.is_empty() {
        return None;
    }

    // Pass through existing URLs and catalog short names
    if hf_name.starts_with("https://") || hf_name.starts_with("http://") || !hf_name.contains('/') {
        return Some(hf_name.to_string());
    }

    // Verify the repo ships GGUF weights, then send the repo URL form.
    if let Some(url) = lmstudio_find_gguf_url(hf_name) {
        return Some(lmstudio_repo_url_from_gguf_url(&url));
    }

    // No GGUF file found — return None so the caller can produce a
    // helpful error instead of sending a bare repo URL that LM Studio
    // will reject with HTTP 404.
    None
}

/// Convert a GGUF resolve URL (`https://huggingface.co/{repo}/resolve/main/{file}`)
/// into the repo URL form LM Studio's download API accepts.
fn lmstudio_repo_url_from_gguf_url(url: &str) -> String {
    match url.split_once("/resolve/") {
        Some((repo_url, _)) => repo_url.to_string(),
        None => url.to_string(),
    }
}

// ---------------------------------------------------------------------------
// vLLM provider
// ---------------------------------------------------------------------------

/// vLLM — high-throughput inference server with an OpenAI-compatible API.
///
/// Exposes `GET /v1/models` to list loaded models at
/// `http://localhost:8000` by default. Override with `VLLM_HOST`, or the
/// port alone with `VLLM_PORT`.
///
/// vLLM does not have a pull/download endpoint — models are loaded at
/// server start via HuggingFace. The `start_pull` implementation
/// returns an informational error directing users to restart vLLM with
/// the desired model.
pub struct VllmProvider {
    base_url: String,
}

fn normalize_vllm_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() {
        return None;
    }

    if host.starts_with("http://") || host.starts_with("https://") {
        return Some(host.to_string());
    }

    if host.contains("://") {
        return None;
    }

    Some(format!("http://{host}"))
}

/// Base URL of the vLLM server: `VLLM_HOST`, else `http://localhost:$VLLM_PORT`
/// (default port 8000). The provider and bench both resolve it here so they
/// talk to the same server.
pub fn vllm_url() -> String {
    vllm_url_from(
        std::env::var("VLLM_HOST").ok().as_deref(),
        std::env::var("VLLM_PORT").ok().as_deref(),
    )
}

fn vllm_url_from(host: Option<&str>, port: Option<&str>) -> String {
    if let Some(raw) = host {
        if let Some(url) = normalize_vllm_host(raw) {
            return url;
        }
        eprintln!(
            "Warning: could not parse VLLM_HOST='{}'. \
             Expected host:port or http(s)://host:port",
            raw
        );
    }
    format!("http://localhost:{}", port.unwrap_or("8000"))
}

impl Default for VllmProvider {
    fn default() -> Self {
        Self {
            base_url: vllm_url(),
        }
    }
}

impl VllmProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_base_url(url: &str) -> Self {
        Self {
            base_url: url.to_string(),
        }
    }

    fn models_url(&self) -> String {
        openai_models_url(&self.base_url)
    }

    /// Single-pass startup probe.
    /// Returns `(available, installed_models, count)`.
    pub fn detect_with_installed(&self) -> (bool, HashSet<String>, usize) {
        let mut set = HashSet::new();
        let Ok(resp) = ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_millis(800)))
            .build()
            .call()
        else {
            return (false, set, 0);
        };

        let server_header = resp
            .headers()
            .get("server")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return (false, set, 0);
        };
        if openai_model_list_is_omlx(&list)
            || (list.data.is_empty()
                && endpoint_has_omlx_status(&self.base_url, std::time::Duration::from_millis(800)))
        {
            return (false, set, 0);
        }
        // Identity gate (#791, #790): import only when the endpoint positively
        // identifies as vLLM. Measured 2026-09-01: vLLM 0.28.0 lists models with
        // owned_by "vllm" (Server: uvicorn is shared by any FastAPI app, so
        // owned_by is the discriminator). An empty list never comes from vLLM
        // itself: vllm serve refuses to start without a model to serve.
        if classify_openai_endpoint(server_header.as_deref(), &list) != OpenAiEndpointIdentity::Vllm
        {
            return (false, set, 0);
        }
        let models = list.data;
        let count = models.len();
        for m in models {
            let lower = m.id.to_lowercase();
            set.insert(lower.clone());
            // Also insert the model part after the publisher
            // e.g. "meta-llama/Llama-3.1-8B-Instruct" → "llama-3.1-8b-instruct"
            if let Some(name) = lower.split('/').next_back()
                && name != lower
            {
                set.insert(name.to_string());
            }
        }
        (true, set, count)
    }

    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let (_, set, count) = self.detect_with_installed();
        (set, count)
    }
}

impl ModelProvider for VllmProvider {
    fn name(&self) -> &str {
        "vLLM"
    }

    fn is_available(&self) -> bool {
        let Ok(resp) = ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(2)))
            .build()
            .call()
        else {
            return false;
        };
        let server_header = resp
            .headers()
            .get("server")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return false;
        };
        // Report available only when the endpoint identifies as vLLM, matching
        // the identity gate used for model import (a foreign OpenAI server on
        // the port is neither available nor imported).
        classify_openai_endpoint(server_header.as_deref(), &list) == OpenAiEndpointIdentity::Vllm
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, _model_tag: &str) -> Result<PullHandle, String> {
        Err("vLLM does not support downloading models at runtime. \
             Restart the vLLM server with the desired model \
             (e.g. `vllm serve <model>`)."
            .to_string())
    }
}

// ---------------------------------------------------------------------------
// vLLM name-matching helpers
// ---------------------------------------------------------------------------

/// vLLM uses HuggingFace model names directly. We match against the
/// model's full HF name and common naming patterns.
pub fn hf_name_to_vllm_candidates(hf_name: &str) -> Vec<String> {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    let mut candidates = vec![hf_name.to_lowercase()];
    if repo != hf_name.to_lowercase() {
        candidates.push(repo.clone());
    }
    // Strip common suffixes for matching
    let stripped = repo
        .replace("-instruct", "")
        .replace("-chat", "")
        .replace("-hf", "")
        .replace("-it", "");
    if stripped != repo {
        candidates.push(stripped);
    }
    candidates
}

/// Check if any vLLM candidates for an HF model appear in the installed set.
pub fn is_model_installed_vllm(hf_name: &str, installed: &HashSet<String>) -> bool {
    let candidates = hf_name_to_vllm_candidates(hf_name);
    candidates.iter().any(|candidate| {
        installed
            .iter()
            .any(|installed_name| installed_name.contains(candidate))
    })
}

/// vLLM can serve any HuggingFace model, so we always return true.
pub fn has_vllm_mapping(hf_name: &str) -> bool {
    !hf_name.is_empty()
}

/// Given an HF model name, return the model identifier to use for vLLM.
/// vLLM accepts HF model names directly.
pub fn vllm_pull_tag(hf_name: &str) -> Option<String> {
    if hf_name.is_empty() {
        return None;
    }
    Some(hf_name.to_string())
}

// ---------------------------------------------------------------------------
// RamaLama provider
// ---------------------------------------------------------------------------

/// RamaLama — container-based model runner with an OpenAI-compatible API.
///
/// Exposes `GET /v1/models` to list served models at
/// `http://localhost:8080` by default. Override with `RAMALAMA_HOST`.
///
/// Like vLLM, RamaLama has no runtime pull endpoint — models are served
/// via `ramalama serve <model>`. The `start_pull` implementation returns
/// an informational error directing users to serve the desired model.
pub struct RamaLamaProvider {
    base_url: String,
}

fn normalize_ramalama_host(raw: &str) -> Option<String> {
    let host = raw.trim();
    if host.is_empty() {
        return None;
    }

    if host.starts_with("http://") || host.starts_with("https://") {
        return Some(host.to_string());
    }

    if host.contains("://") {
        return None;
    }

    Some(format!("http://{host}"))
}

impl Default for RamaLamaProvider {
    fn default() -> Self {
        let base_url = std::env::var("RAMALAMA_HOST")
            .ok()
            .and_then(|raw| {
                let normalized = normalize_ramalama_host(&raw);
                if normalized.is_none() {
                    eprintln!(
                        "Warning: could not parse RAMALAMA_HOST='{}'. \
                         Expected host:port or http(s)://host:port",
                        raw
                    );
                }
                normalized
            })
            .unwrap_or_else(|| "http://localhost:8080".to_string());
        Self { base_url }
    }
}

impl RamaLamaProvider {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    fn with_base_url(url: &str) -> Self {
        Self {
            base_url: url.to_string(),
        }
    }

    fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url.trim_end_matches('/'))
    }

    /// Single-pass startup probe.
    ///
    /// Prefers the running server's `/v1/models`. When that is unreachable,
    /// falls back to the local store via `ramalama ls --json`, so installed
    /// models are still detected without a served endpoint (mirrors how Docker
    /// Model Runner is recognized while "installed but not running").
    /// Returns `(available, installed_models, count)`.
    pub fn detect_with_installed(&self) -> (bool, HashSet<String>, usize) {
        self.detect_with_installed_using_store(Self::installed_from_store)
    }

    fn detect_with_installed_using_store(
        &self,
        store: impl Fn() -> Option<(HashSet<String>, usize)>,
    ) -> (bool, HashSet<String>, usize) {
        let Ok(resp) = ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_millis(800)))
            .build()
            .call()
        else {
            // Server not reachable — fall back to the on-disk store.
            return match store() {
                Some((set, count)) => (true, set, count),
                None => (false, HashSet::new(), 0),
            };
        };

        let server_header = resp
            .headers()
            .get("server")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let Ok(list) = resp.into_body().read_json::<OpenAiModelList>() else {
            return match store() {
                Some((set, count)) => (true, set, count),
                None => (false, HashSet::new(), 0),
            };
        };
        // Shared identity gate (#791, #790): a llama-swap proxy answering on
        // this port is not RamaLama, so treat it like no server at all and
        // fall back to the on-disk store. A plain llama.cpp identity is not
        // rejected on this path: `ramalama serve` drives llama-server inside
        // its container, so a genuine endpoint may present it.
        if matches!(
            classify_openai_endpoint(server_header.as_deref(), &list),
            OpenAiEndpointIdentity::LlamaSwap
                | OpenAiEndpointIdentity::Vllm
                | OpenAiEndpointIdentity::Ferrum
                | OpenAiEndpointIdentity::DockerModelRunner
        ) {
            return match store() {
                Some((set, count)) => (true, set, count),
                None => (false, HashSet::new(), 0),
            };
        }
        let count = list.data.len();
        let mut set = HashSet::new();
        for m in list.data {
            insert_ramalama_name(&mut set, &m.id);
        }
        (true, set, count)
    }

    /// Detect installed models from the local RamaLama store using the CLI,
    /// so detection works without a running server. Returns `None` when the
    /// `ramalama` binary is absent or the command fails.
    fn installed_from_store() -> Option<(HashSet<String>, usize)> {
        let mut child = std::process::Command::new("ramalama")
            .args(["ls", "--json"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;
        let mut stdout = child.stdout.take()?;
        let reader = std::thread::spawn(move || {
            let mut output = Vec::new();
            std::io::Read::read_to_end(&mut stdout, &mut output).map(|_| output)
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if !status.success() {
                        let _ = reader.join();
                        return None;
                    }
                    let output = reader.join().ok()?.ok()?;
                    return parse_ramalama_store(&output);
                }
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return None;
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return None;
                }
            }
        }
    }

    pub fn installed_models_counted(&self) -> (HashSet<String>, usize) {
        let (_, set, count) = self.detect_with_installed();
        (set, count)
    }
}

/// A row from `ramalama ls --json`. Extra fields (modified, size) are ignored.
#[derive(serde::Deserialize)]
struct RamaLamaStoreModel {
    /// Transport-qualified name, e.g. "huggingface://meta-llama/Llama-3.1-8B-Instruct".
    name: String,
    /// Optional friendly alias from shortnames.conf; empty when unset.
    #[serde(default)]
    shortname: String,
}

/// Insert a RamaLama model identifier into the installed set: the full
/// lowercased identifier plus its trailing path component, so both
/// "huggingface://meta-llama/llama-3.1-8b-instruct" and "llama-3.1-8b-instruct"
/// match. Matching against these is substring-based (see
/// `is_model_installed_ramalama`).
fn insert_ramalama_name(set: &mut HashSet<String>, raw: &str) {
    let lower = raw.to_lowercase();
    if let Some(name) = lower.split('/').next_back()
        && name != lower
    {
        set.insert(name.to_string());
    }
    set.insert(lower);
}

/// Parse `ramalama ls --json` output into `(installed_set, count)`.
fn parse_ramalama_store(json: &[u8]) -> Option<(HashSet<String>, usize)> {
    let models: Vec<RamaLamaStoreModel> = serde_json::from_slice(json).ok()?;
    let count = models.len();
    let mut set = HashSet::new();
    for m in &models {
        insert_ramalama_name(&mut set, &m.name);
        if !m.shortname.is_empty() {
            insert_ramalama_name(&mut set, &m.shortname);
        }
    }
    Some((set, count))
}

fn resolve_ramalama_detection(
    server_models: Option<(HashSet<String>, usize)>,
    store_models: Option<(HashSet<String>, usize)>,
) -> (bool, HashSet<String>, usize) {
    if let Some((set, count)) = server_models {
        return (true, set, count);
    }
    match store_models {
        Some((set, count)) => (true, set, count),
        None => (false, HashSet::new(), 0),
    }
}

impl ModelProvider for RamaLamaProvider {
    fn name(&self) -> &str {
        "RamaLama"
    }

    fn is_available(&self) -> bool {
        ureq::get(&self.models_url())
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(2)))
            .build()
            .call()
            .is_ok()
    }

    fn installed_models(&self) -> HashSet<String> {
        let (set, _) = self.installed_models_counted();
        set
    }

    fn start_pull(&self, _model_tag: &str) -> Result<PullHandle, String> {
        Err("RamaLama does not support downloading models at runtime. \
             Serve the desired model with `ramalama serve <model>`."
            .to_string())
    }
}

#[cfg(test)]
mod ramalama_detection_tests {
    use super::{insert_ramalama_name, parse_ramalama_store, resolve_ramalama_detection};
    use std::collections::HashSet;

    #[test]
    fn unavailable_server_uses_local_store_model() {
        let json = br#"[{"name":"huggingface://org/model-x","shortname":""}]"#;
        let store_models = parse_ramalama_store(json).expect("store data should parse");
        let (available, installed, count) = resolve_ramalama_detection(None, Some(store_models));

        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("model-x"));
    }

    #[test]
    fn server_models_take_precedence_over_local_store() {
        let mut server = HashSet::new();
        insert_ramalama_name(&mut server, "org/server-model");
        let mut store = HashSet::new();
        insert_ramalama_name(&mut store, "org/local-model");

        let (_, installed, count) = resolve_ramalama_detection(Some((server, 1)), Some((store, 1)));

        assert_eq!(count, 1);
        assert!(installed.contains("server-model"));
        assert!(!installed.contains("local-model"));
    }
}

// ---------------------------------------------------------------------------
// RamaLama name-matching helpers
// ---------------------------------------------------------------------------

/// RamaLama serves HuggingFace/OCI model names directly. We match against the
/// model's full HF name and common naming patterns.
pub fn hf_name_to_ramalama_candidates(hf_name: &str) -> Vec<String> {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    let mut candidates = vec![hf_name.to_lowercase()];
    if repo != hf_name.to_lowercase() {
        candidates.push(repo.clone());
    }
    // Strip common suffixes for matching
    let stripped = repo
        .replace("-instruct", "")
        .replace("-chat", "")
        .replace("-hf", "")
        .replace("-it", "");
    if stripped != repo {
        candidates.push(stripped);
    }
    candidates
}

/// Check if any RamaLama candidates for an HF model appear in the installed set.
pub fn is_model_installed_ramalama(hf_name: &str, installed: &HashSet<String>) -> bool {
    let candidates = hf_name_to_ramalama_candidates(hf_name);
    candidates.iter().any(|candidate| {
        installed
            .iter()
            .any(|installed_name| installed_name.contains(candidate))
    })
}

/// RamaLama can serve any HuggingFace model, so we always return true.
pub fn has_ramalama_mapping(hf_name: &str) -> bool {
    !hf_name.is_empty()
}

/// Given an HF model name, return the model identifier to use for RamaLama.
/// RamaLama accepts HF model names directly.
pub fn ramalama_pull_tag(hf_name: &str) -> Option<String> {
    if hf_name.is_empty() {
        return None;
    }
    Some(hf_name.to_string())
}

// ---------------------------------------------------------------------------
// Docker Model Runner name-matching helpers
// ---------------------------------------------------------------------------

/// Embedded catalog of HF models confirmed to exist in Docker Hub's ai/ namespace.
/// Generated by `scripts/scrape_docker_models.py` and refreshed alongside the model DB.
const DOCKER_MODELS_JSON: &str = include_str!("../data/docker_models.json");

#[derive(serde::Deserialize)]
struct DockerModelCatalog {
    models: Vec<DockerModelEntry>,
}

#[derive(serde::Deserialize)]
struct DockerModelEntry {
    hf_name: String,
    docker_tag: String,
}

/// Lazily parsed Docker Model Runner catalog.
fn docker_mr_catalog() -> &'static [(String, String)] {
    use std::sync::OnceLock;
    static CATALOG: OnceLock<Vec<(String, String)>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let Ok(catalog) = serde_json::from_str::<DockerModelCatalog>(DOCKER_MODELS_JSON) else {
            return Vec::new();
        };
        catalog
            .models
            .into_iter()
            .map(|e| (e.hf_name.to_lowercase(), e.docker_tag))
            .collect()
    })
}

/// Returns `true` if this HF model has a confirmed Docker Model Runner image.
pub fn has_docker_mr_mapping(hf_name: &str) -> bool {
    docker_mr_pull_tag(hf_name).is_some()
}

/// Given an HF model name, return the Docker Model Runner tag to use for pulling.
/// Returns `None` if the model has no confirmed Docker image.
pub fn docker_mr_pull_tag(hf_name: &str) -> Option<String> {
    let lower = hf_name.to_lowercase();
    docker_mr_catalog()
        .iter()
        .find(|(name, _)| *name == lower)
        .map(|(_, tag)| tag.clone())
}

/// Docker Model Runner uses the Ollama naming convention (e.g. "ai/llama3.1:8b").
/// We generate candidates from the confirmed catalog, plus base-name variants for
/// matching against locally installed models.
pub fn hf_name_to_docker_mr_candidates(hf_name: &str) -> Vec<String> {
    let Some(tag) = docker_mr_pull_tag(hf_name) else {
        return Vec::new();
    };
    let mut candidates = vec![tag.clone()];
    // Also add without "ai/" prefix for matching installed models
    if let Some(stripped) = tag.strip_prefix("ai/") {
        candidates.push(stripped.to_string());
    }
    // Add base repo name (without size tag) e.g. "ai/llama3.1"
    if let Some(base) = tag.split(':').next() {
        candidates.push(base.to_string());
    }
    candidates
}

/// Check if any of the Docker Model Runner candidates for an HF model
/// appear in the installed set.
pub fn is_model_installed_docker_mr(hf_name: &str, installed: &HashSet<String>) -> bool {
    let candidates = hf_name_to_docker_mr_candidates(hf_name);
    candidates.iter().any(|candidate| {
        installed
            .iter()
            .any(|installed_name| docker_mr_installed_matches(installed_name, candidate))
    })
}

fn docker_mr_installed_matches(installed_name: &str, candidate: &str) -> bool {
    if installed_name == candidate {
        return true;
    }
    // Allow variant tags, e.g. candidate "ai/llama3.1:8b" matching
    // installed "ai/llama3.1:8b-q4_k_m"
    if candidate.contains(':') {
        return installed_name.starts_with(&format!("{candidate}-"));
    }
    false
}

/// Strip quantization suffix from a GGUF file stem.
/// "llama-3.1-8b-instruct-q4_k_m" → "llama-3.1-8b-instruct"
pub fn strip_gguf_quant_suffix(stem: &str) -> Option<String> {
    // Matched on the quant *family* stem rather than each published variant:
    // K-quants as `-qN_k` and I-quants as `-iqN_`, so `_S`/`_M`/`_L`/`_XL`
    // and `_NL`/`_XS`/`_XXS` all reduce to the same base. Enumerating the
    // variants instead left whole publishers unmatched — bartowski `_L` files
    // and Unsloth Dynamic `_XL`/`IQ4_NL` files never reached the catalog id,
    // so they read as neither installed nor served.
    // Most publishers put a dash before the quant, mradermacher a dot.
    let quants = [
        "q8_0", "q8_k", "q6_k", "q5_k", "q4_k", "q4_0", "q3_k", "q2_k", "iq4_", "iq3_", "iq2_",
        "iq1_", "f16", "f32", "bf16", "mxfp4",
    ];
    for sep in ['-', '.'] {
        for quant in &quants {
            if let Some(pos) = stem.rfind(&format!("{sep}{quant}")) {
                let base = &stem[..pos];
                // Unsloth "Dynamic" GGUFs embed a `-ud` marker between the model
                // name and the quant (e.g. `qwen3.6-35b-a3b-ud-q4_k_m`), and
                // mradermacher's imatrix files a `.i1` one. Neither is part of
                // the canonical model name, so strip it too — otherwise the
                // stem never reduces to the catalog id and the file reads as
                // neither installed nor served.
                let base = base
                    .strip_suffix("-ud")
                    .or_else(|| base.strip_suffix(".i1"))
                    .unwrap_or(base);
                return Some(base.to_string());
            }
        }
    }
    None
}

/// Strip an MLX quantization suffix from a lowercased model stem, so
/// mlx-community basenames reduce to catalog slugs (#854, #869).
/// "llama-3.2-1b-instruct-4bit" → "llama-3.2-1b-instruct"
///
/// End-anchored, unlike the GGUF list above: mlx-community always places the
/// quant scheme last, and dtype-like fragments can occur inside genuine model
/// names. Strips, in order: the quant scheme (`-<N>bit` or `-mxfp4`, each
/// with optional trailing variant markers such as `-4bit-dwq`, date-stamped
/// `-4bit-dwq-05082025`, `-mxfp4-q8`, `-mxfp4-bf16`, or a plain `-fp16`),
/// then a trailing `-mlx` marker (`...-instruct-mlx-8bit` → `...-instruct`).
///
/// Returns `None` when nothing was stripped, so lookup callers can tell "no
/// MLX suffix present" apart from "already reduced".
pub fn strip_mlx_quant_suffix(stem: &str) -> Option<String> {
    static MLX_QUANT_SUFFIX: OnceLock<Regex> = OnceLock::new();
    let re = MLX_QUANT_SUFFIX.get_or_init(|| {
        Regex::new(r"-(?:\d+bit(?:-[a-z0-9]+)*|mxfp4(?:-[a-z0-9]+)*|fp16)$")
            .expect("valid MLX suffix regex")
    });
    let without_quant = match re.find(stem) {
        Some(m) if m.start() > 0 => &stem[..m.start()],
        _ => stem,
    };
    let base = match without_quant.strip_suffix("-mlx") {
        Some(b) if !b.is_empty() => b,
        _ => without_quant,
    };
    if base.len() == stem.len() {
        return None;
    }
    let base = base.trim_matches('-');
    if base.is_empty() {
        return None;
    }
    Some(base.to_string())
}

// ---------------------------------------------------------------------------
// llama.cpp name-matching helpers
// ---------------------------------------------------------------------------

/// Authoritative mapping from HF repo names to known GGUF repository IDs on HuggingFace.
/// Models not in this table fall back to a heuristic search.
const LLAMACPP_GGUF_MAPPINGS: &[(&str, &str)] = &[
    // Meta Llama
    (
        "llama-3.3-70b-instruct",
        "bartowski/Llama-3.3-70B-Instruct-GGUF",
    ),
    (
        "llama-3.2-3b-instruct",
        "bartowski/Llama-3.2-3B-Instruct-GGUF",
    ),
    (
        "llama-3.2-1b-instruct",
        "bartowski/Llama-3.2-1B-Instruct-GGUF",
    ),
    (
        "llama-3.1-8b-instruct",
        "bartowski/Llama-3.1-8B-Instruct-GGUF",
    ),
    (
        "llama-3.1-70b-instruct",
        "bartowski/Llama-3.1-70B-Instruct-GGUF",
    ),
    (
        "llama-3.1-405b-instruct",
        "bartowski/Meta-Llama-3.1-405B-Instruct-GGUF",
    ),
    (
        "meta-llama-3-8b-instruct",
        "bartowski/Meta-Llama-3-8B-Instruct-GGUF",
    ),
    // Qwen
    (
        "qwen2.5-72b-instruct",
        "bartowski/Qwen2.5-72B-Instruct-GGUF",
    ),
    (
        "qwen2.5-32b-instruct",
        "bartowski/Qwen2.5-32B-Instruct-GGUF",
    ),
    (
        "qwen2.5-14b-instruct",
        "bartowski/Qwen2.5-14B-Instruct-GGUF",
    ),
    ("qwen2.5-7b-instruct", "bartowski/Qwen2.5-7B-Instruct-GGUF"),
    ("qwen2.5-3b-instruct", "bartowski/Qwen2.5-3B-Instruct-GGUF"),
    (
        "qwen2.5-1.5b-instruct",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
    ),
    (
        "qwen2.5-0.5b-instruct",
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
    ),
    (
        "qwen2.5-coder-32b-instruct",
        "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF",
    ),
    (
        "qwen2.5-coder-14b-instruct",
        "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF",
    ),
    (
        "qwen2.5-coder-7b-instruct",
        "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
    ),
    ("qwen3-32b", "bartowski/Qwen3-32B-GGUF"),
    ("qwen3-14b", "bartowski/Qwen3-14B-GGUF"),
    ("qwen3-8b", "bartowski/Qwen3-8B-GGUF"),
    ("qwen3-4b", "bartowski/Qwen3-4B-GGUF"),
    ("qwen3-0.6b", "bartowski/Qwen3-0.6B-GGUF"),
    // Mistral
    (
        "mistral-7b-instruct-v0.3",
        "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
    ),
    (
        "mistral-small-24b-instruct-2501",
        "bartowski/Mistral-Small-24B-Instruct-2501-GGUF",
    ),
    (
        "mixtral-8x7b-instruct-v0.1",
        "bartowski/Mixtral-8x7B-Instruct-v0.1-GGUF",
    ),
    // Google Gemma
    ("gemma-4-e2b-it", "bartowski/google_gemma-4-E2B-it-GGUF"),
    ("gemma-4-e4b-it", "bartowski/google_gemma-4-E4B-it-GGUF"),
    (
        "gemma-4-26b-a4b-it",
        "bartowski/google_gemma-4-26B-A4B-it-GGUF",
    ),
    ("gemma-4-31b-it", "bartowski/google_gemma-4-31B-it-GGUF"),
    ("gemma-3-12b-it", "bartowski/gemma-3-12b-it-GGUF"),
    ("gemma-2-27b-it", "bartowski/gemma-2-27b-it-GGUF"),
    ("gemma-2-9b-it", "bartowski/gemma-2-9b-it-GGUF"),
    ("gemma-2-2b-it", "bartowski/gemma-2-2b-it-GGUF"),
    // Microsoft Phi
    ("phi-4", "bartowski/phi-4-GGUF"),
    ("phi-4-mini-instruct", "bartowski/phi-4-mini-instruct-GGUF"),
    (
        "phi-3.5-mini-instruct",
        "bartowski/Phi-3.5-mini-instruct-GGUF",
    ),
    (
        "phi-3-mini-4k-instruct",
        "bartowski/Phi-3-mini-4k-instruct-GGUF",
    ),
    // DeepSeek
    ("deepseek-r1", "bartowski/DeepSeek-R1-GGUF"),
    (
        "deepseek-r1-distill-qwen-32b",
        "bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
    ),
    (
        "deepseek-r1-distill-qwen-14b",
        "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
    ),
    (
        "deepseek-r1-distill-qwen-7b",
        "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
    ),
    ("deepseek-v3", "bartowski/DeepSeek-V3-GGUF"),
    // Community
    (
        "tinyllama-1.1b-chat-v1.0",
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    ),
    ("falcon-7b-instruct", "TheBloke/falcon-7b-instruct-GGUF"),
    (
        "smollm2-135m-instruct",
        "bartowski/SmolLM2-135M-Instruct-GGUF",
    ),
];

/// Look up a known GGUF repo for an HF model name.
fn lookup_gguf_repo(hf_name: &str) -> Option<&'static str> {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    LLAMACPP_GGUF_MAPPINGS
        .iter()
        .find(|&&(hf_suffix, _)| repo == hf_suffix)
        .map(|&(_, gguf_repo)| gguf_repo)
}

/// Map a HuggingFace model name to candidate GGUF repo IDs.
pub fn hf_name_to_gguf_candidates(hf_name: &str) -> Vec<String> {
    if let Some(repo) = lookup_gguf_repo(hf_name) {
        return vec![repo.to_string()];
    }

    // Heuristic: try common GGUF repo naming patterns
    let base = hf_name.split('/').next_back().unwrap_or(hf_name);

    vec![
        format!("bartowski/{}-GGUF", base),
        format!("ggml-org/{}-GGUF", base),
        format!("TheBloke/{}-GGUF", base),
    ]
}

/// Returns `true` if this HF model has a known GGUF mapping.
pub fn has_gguf_mapping(hf_name: &str) -> bool {
    lookup_gguf_repo(hf_name).is_some()
}

/// Check if a model is installed in the llama.cpp cache.
pub fn is_model_installed_llamacpp(hf_name: &str, installed: &HashSet<String>) -> bool {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();

    // Direct match on model name stem. The installed set already contains
    // both raw file stems and quant-suffix-stripped bases (see
    // `installed_models_counted`), so exact lookups cover files like
    // "qwen2.5-7b-instruct-q4_k_m.gguf" matched against the plain repo name.
    if installed.contains(&repo) {
        return true;
    }

    // Also accept a match with common variant suffixes stripped.
    //
    // Deliberately no substring matching here: a single "gemma-3.gguf" on
    // disk must not mark every gemma-3-* model in the database as installed
    // (`repo.contains("gemma-3")` is true for all of them).
    let stripped = repo
        .replace("-instruct", "")
        .replace("-chat", "")
        .replace("-hf", "")
        .replace("-it", "");
    installed.contains(&stripped)
}

/// Given an HF model name, return the best GGUF repo to pull from.
pub fn gguf_pull_tag(hf_name: &str) -> Option<String> {
    lookup_gguf_repo(hf_name).map(|s| s.to_string())
}

/// Best-effort check that a Hugging Face model repository exists.
pub fn hf_repo_exists(repo_id: &str) -> bool {
    let url = format!("https://huggingface.co/api/models/{}", repo_id);
    ureq::get(&url)
        .config()
        .timeout_global(Some(std::time::Duration::from_millis(1200)))
        .build()
        .call()
        .is_ok()
}

/// Resolve the first GGUF repo that appears to exist remotely.
pub fn first_existing_gguf_repo(hf_name: &str) -> Option<String> {
    if let Some(repo) = gguf_pull_tag(hf_name)
        && hf_repo_exists(&repo)
    {
        return Some(repo);
    }
    let candidates = hf_name_to_gguf_candidates(hf_name);
    candidates.into_iter().find(|repo| hf_repo_exists(repo))
}

// ---------------------------------------------------------------------------
// MLX name-matching helpers
// ---------------------------------------------------------------------------

fn push_unique_candidate(candidates: &mut Vec<String>, candidate: String) {
    if !candidate.is_empty() && !candidates.iter().any(|c| c == &candidate) {
        candidates.push(candidate);
    }
}

/// Normalize an MLX repo basename to its catalog base: thin wrapper over
/// [`strip_mlx_quant_suffix`] for callers that want the input back (dashes
/// trimmed) when no MLX suffix is present (#869).
fn normalize_mlx_repo_base(repo_lower: &str) -> String {
    strip_mlx_quant_suffix(repo_lower).unwrap_or_else(|| repo_lower.trim_matches('-').to_string())
}

fn strip_trailing_common_model_suffixes(name: &str) -> String {
    let mut out = name.to_string();
    loop {
        let mut changed = false;
        for suffix in ["-instruct", "-chat", "-hf", "-it", "-base"] {
            if let Some(stripped) = out.strip_suffix(suffix) {
                out = stripped.trim_end_matches('-').to_string();
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    out
}

fn explicit_mlx_repo_id(hf_name: &str) -> Option<String> {
    if hf_name.matches('/').count() != 1 {
        return None;
    }
    let mut parts = hf_name.splitn(2, '/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || !is_likely_mlx_repo(owner, repo) {
        return None;
    }
    Some(format!("{}/{}", owner.to_lowercase(), repo.to_lowercase()))
}

/// Map a HuggingFace model name to mlx-community repo name candidates.
/// Pattern: mlx-community/{RepoName}-{quant}bit
pub fn hf_name_to_mlx_candidates(hf_name: &str) -> Vec<String> {
    let mut candidates = Vec::new();

    if let Some(repo_id) = explicit_mlx_repo_id(hf_name) {
        push_unique_candidate(&mut candidates, repo_id.clone());
        if let Some(repo_name) = repo_id.split('/').next_back() {
            push_unique_candidate(&mut candidates, repo_name.to_string());
        }
    }

    let repo = hf_name.split('/').next_back().unwrap_or(hf_name);
    let repo_lower = repo.to_lowercase();
    push_unique_candidate(&mut candidates, repo_lower.clone());

    let normalized_repo = normalize_mlx_repo_base(&repo_lower);

    // Explicit mappings: HF repo suffix → mlx-community repo name (without quant suffix)
    let mappings: &[(&str, &str)] = &[
        // Meta Llama
        ("Llama-3.3-70B-Instruct", "Llama-3.3-70B-Instruct"),
        ("Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
        ("Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct"),
        ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct"),
        ("Llama-3.1-70B-Instruct", "Llama-3.1-70B-Instruct"),
        // Qwen
        ("Qwen2.5-72B-Instruct", "Qwen2.5-72B-Instruct"),
        ("Qwen2.5-32B-Instruct", "Qwen2.5-32B-Instruct"),
        ("Qwen2.5-14B-Instruct", "Qwen2.5-14B-Instruct"),
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"),
        ("Qwen2.5-Coder-32B-Instruct", "Qwen2.5-Coder-32B-Instruct"),
        ("Qwen2.5-Coder-14B-Instruct", "Qwen2.5-Coder-14B-Instruct"),
        ("Qwen2.5-Coder-7B-Instruct", "Qwen2.5-Coder-7B-Instruct"),
        ("Qwen3-32B", "Qwen3-32B"),
        ("Qwen3-14B", "Qwen3-14B"),
        ("Qwen3-8B", "Qwen3-8B"),
        ("Qwen3-4B", "Qwen3-4B"),
        ("Qwen3-1.7B", "Qwen3-1.7B"),
        ("Qwen3-0.6B", "Qwen3-0.6B"),
        ("Qwen3-30B-A3B", "Qwen3-30B-A3B"),
        ("Qwen3-235B-A22B", "Qwen3-235B-A22B"),
        // Qwen3.5
        ("Qwen3.5-0.6B", "Qwen3.5-0.6B"),
        ("Qwen3.5-1.7B", "Qwen3.5-1.7B"),
        ("Qwen3.5-4B", "Qwen3.5-4B"),
        ("Qwen3.5-8B", "Qwen3.5-8B"),
        ("Qwen3.5-9B", "Qwen3.5-9B"),
        ("Qwen3.5-14B", "Qwen3.5-14B"),
        ("Qwen3.5-27B", "Qwen3.5-27B"),
        ("Qwen3.5-32B", "Qwen3.5-32B"),
        ("Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B"),
        ("Qwen3.5-72B", "Qwen3.5-72B"),
        ("Qwen3.5-122B-A10B", "Qwen3.5-122B-A10B"),
        ("Qwen3.5-397B-A17B", "Qwen3.5-397B-A17B"),
        // Mistral
        ("Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3"),
        (
            "Mistral-Small-24B-Instruct-2501",
            "Mistral-Small-24B-Instruct-2501",
        ),
        ("Mixtral-8x7B-Instruct-v0.1", "Mixtral-8x7B-Instruct-v0.1"),
        (
            "Mistral-Small-3.1-24B-Instruct-2503",
            "Mistral-Small-3.1-24B-Instruct-2503",
        ),
        ("Ministral-8B-Instruct-2410", "Ministral-8B-Instruct-2410"),
        ("Mistral-Nemo-Instruct-2407", "Mistral-Nemo-Instruct-2407"),
        // DeepSeek
        (
            "DeepSeek-R1-Distill-Qwen-32B",
            "DeepSeek-R1-Distill-Qwen-32B",
        ),
        ("DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Qwen-7B"),
        (
            "DeepSeek-R1-Distill-Qwen-14B",
            "DeepSeek-R1-Distill-Qwen-14B",
        ),
        (
            "DeepSeek-R1-Distill-Llama-8B",
            "DeepSeek-R1-Distill-Llama-8B",
        ),
        (
            "DeepSeek-R1-Distill-Llama-70B",
            "DeepSeek-R1-Distill-Llama-70B",
        ),
        // Gemma
        ("gemma-3-12b-it", "gemma-3-12b-it"),
        ("gemma-2-27b-it", "gemma-2-27b-it"),
        ("gemma-2-9b-it", "gemma-2-9b-it"),
        ("gemma-2-2b-it", "gemma-2-2b-it"),
        ("gemma-3-1b-it", "gemma-3-1b-it"),
        ("gemma-3-4b-it", "gemma-3-4b-it"),
        ("gemma-3-27b-it", "gemma-3-27b-it"),
        ("gemma-3n-E4B-it", "gemma-3n-E4B-it"),
        ("gemma-3n-E2B-it", "gemma-3n-E2B-it"),
        // Phi
        ("Phi-4", "Phi-4"),
        ("Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct"),
        ("Phi-3-mini-4k-instruct", "Phi-3-mini-4k-instruct"),
        ("Phi-4-mini-instruct", "Phi-4-mini-instruct"),
        ("Phi-4-reasoning", "Phi-4-reasoning"),
        ("Phi-4-mini-reasoning", "Phi-4-mini-reasoning"),
        // Llama 4
        (
            "Llama-4-Scout-17B-16E-Instruct",
            "Llama-4-Scout-17B-16E-Instruct",
        ),
        (
            "Llama-4-Maverick-17B-128E-Instruct",
            "Llama-4-Maverick-17B-128E-Instruct",
        ),
    ];

    for &(hf_suffix, mlx_base) in mappings {
        let mapped_suffix = hf_suffix.to_lowercase();
        if repo_lower == mapped_suffix || normalized_repo == mapped_suffix {
            let base_lower = mlx_base.to_lowercase();
            push_unique_candidate(&mut candidates, format!("{}-4bit", base_lower));
            push_unique_candidate(&mut candidates, format!("{}-8bit", base_lower));
            push_unique_candidate(&mut candidates, base_lower);
            return candidates;
        }
    }

    // Fallback heuristic: normalize explicit MLX names and try common variants.
    if !normalized_repo.is_empty() {
        push_unique_candidate(&mut candidates, format!("{}-4bit", normalized_repo));
        push_unique_candidate(&mut candidates, format!("{}-8bit", normalized_repo));
        // Some mlx-community repos use a -MLX- infix (e.g. Model-MLX-4bit)
        push_unique_candidate(&mut candidates, format!("{}-mlx-4bit", normalized_repo));
        push_unique_candidate(&mut candidates, format!("{}-mlx-8bit", normalized_repo));
        push_unique_candidate(&mut candidates, normalized_repo.clone());
    }

    let stripped = strip_trailing_common_model_suffixes(&normalized_repo);
    if !stripped.is_empty() && stripped != normalized_repo {
        push_unique_candidate(&mut candidates, format!("{}-4bit", stripped));
        push_unique_candidate(&mut candidates, format!("{}-8bit", stripped));
        push_unique_candidate(&mut candidates, format!("{}-mlx-4bit", stripped));
        push_unique_candidate(&mut candidates, format!("{}-mlx-8bit", stripped));
        push_unique_candidate(&mut candidates, stripped);
    }

    candidates
}

/// Check if any MLX candidates for an HF model appear in the installed set.
pub fn is_model_installed_mlx(hf_name: &str, installed: &HashSet<String>) -> bool {
    // Quick check: installed set may contain the full HF name (lowercased)
    if installed.contains(&hf_name.to_lowercase()) {
        return true;
    }

    if let Some((owner, repo)) = hf_name.split_once('/')
        && !owner.is_empty()
        && !repo.contains('/')
        && (is_likely_mlx_repo(owner, repo)
            || strip_mlx_quant_suffix(&repo.to_lowercase()).is_some())
    {
        // A specific conversion only matches its own repo. Servers such as
        // oMLX report ownerless ids (`qwen2.5-0.5b-instruct-4bit`), so a bare
        // repo name still counts, unless the HF cache scan put it there for a
        // different owner: the scan always inserts `owner/repo` next to the
        // bare name, which is what made `Chungulus/...` match an installed
        // `mlx-community/...` conversion (#1103).
        let repo_lower = repo.to_lowercase();
        let suffix = format!("/{repo_lower}");
        return installed.contains(&repo_lower)
            && !installed.iter().any(|id| id.ends_with(&suffix));
    }

    let candidates = hf_name_to_mlx_candidates(hf_name);
    candidates.iter().any(|c| installed.contains(c))
}

/// Given an HF model name, return the best MLX tag to use for pulling.
pub fn mlx_pull_tag(hf_name: &str) -> String {
    if let Some(repo_id) = explicit_mlx_repo_id(hf_name) {
        return repo_id;
    }
    let candidates = hf_name_to_mlx_candidates(hf_name);
    // Prefer 4bit (smaller download) for pulling
    candidates
        .iter()
        .find(|c| c.ends_with("-4bit"))
        .cloned()
        .unwrap_or_else(|| {
            candidates.into_iter().next().unwrap_or_else(|| {
                hf_name
                    .split('/')
                    .next_back()
                    .unwrap_or(hf_name)
                    .to_lowercase()
            })
        })
}

/// Resolve the repo id an MLX pull should download, guarding the
/// `mlx-community/{tag}` fallback (issue #294).
///
/// An explicit `owner/name` tag is trusted as typed. A bare tag is a guess:
/// llmfit assumes an `mlx-community` equivalent exists. Before that guess is
/// handed to `hf download` we (a) refuse names that mark a pre-quantized
/// non-MLX format (AWQ/GPTQ/AutoRound have no fabricated MLX twin), and
/// (b) verify the guessed repo actually exists, so the user gets a clear
/// error instead of a "Model not found" pull failure against a repo llmfit
/// invented.
///
/// `repo_exists` is injected so tests don't hit the network.
fn resolve_mlx_fallback_repo(
    model_tag: &str,
    repo_exists: &dyn Fn(&str) -> bool,
) -> Result<String, String> {
    if model_tag.contains('/') {
        return Ok(model_tag.to_string());
    }

    let tag_lower = model_tag.to_lowercase();
    let has_mlx_marker = tag_lower.contains("mlx");
    if !has_mlx_marker && is_likely_prequantized_repo(&tag_lower) {
        return Err(format!(
            "{model_tag} looks like a pre-quantized AWQ/GPTQ repo — that's a vLLM/CUDA \
             format, not MLX, and there is no mlx-community equivalent to guess. If an \
             MLX build of this model exists, pass its full repo id (owner/name)."
        ));
    }

    let candidate = format!("mlx-community/{model_tag}");
    if !repo_exists(&candidate) {
        return Err(format!(
            "No MLX build found: {candidate} does not exist on Hugging Face (or could not \
             be reached). If an MLX build exists under a different name, pass its full \
             repo id (owner/name)."
        ));
    }
    Ok(candidate)
}

// ---------------------------------------------------------------------------
// Ollama name-matching helpers
// ---------------------------------------------------------------------------

/// Authoritative mapping from HF repo name (lowercased, after slash) to Ollama tag.
/// Only models with a known Ollama registry entry are listed here.
/// If a model is not in this table, it cannot be pulled from Ollama.
const OLLAMA_MAPPINGS: &[(&str, &str)] = &[
    // Meta Llama family
    ("llama-3.3-70b-instruct", "llama3.3:70b"),
    ("llama-3.2-11b-vision-instruct", "llama3.2-vision:11b"),
    ("llama-3.2-3b-instruct", "llama3.2:3b"),
    ("llama-3.2-3b", "llama3.2:3b"),
    ("llama-3.2-1b-instruct", "llama3.2:1b"),
    ("llama-3.2-1b", "llama3.2:1b"),
    ("llama-3.1-405b-instruct", "llama3.1:405b"),
    ("llama-3.1-405b", "llama3.1:405b"),
    ("llama-3.1-70b-instruct", "llama3.1:70b"),
    ("llama-3.1-8b-instruct", "llama3.1:8b"),
    ("llama-3.1-8b", "llama3.1:8b"),
    ("meta-llama-3-8b-instruct", "llama3:8b"),
    ("meta-llama-3-8b", "llama3:8b"),
    ("llama-2-7b-hf", "llama2:7b"),
    ("codellama-34b-instruct-hf", "codellama:34b"),
    ("codellama-13b-instruct-hf", "codellama:13b"),
    ("codellama-7b-instruct-hf", "codellama:7b"),
    // Google Gemma
    ("gemma-4-31b-it", "gemma4:31b"),
    ("gemma-4-26b-a4b-it", "gemma4:26b"),
    ("gemma-4-12b-it", "gemma4:12b"),
    ("gemma-4-e4b-it", "gemma4:e4b"),
    ("gemma-4-e2b-it", "gemma4:e2b"),
    ("gemma-3-27b-it", "gemma3:27b"),
    ("gemma-3-12b-it", "gemma3:12b"),
    ("gemma-3-4b-it", "gemma3:4b"),
    ("gemma-3-1b-it", "gemma3:1b"),
    ("gemma-2-27b-it", "gemma2:27b"),
    ("gemma-2-9b-it", "gemma2:9b"),
    ("gemma-2-2b-it", "gemma2:2b"),
    // Microsoft Phi
    ("phi-4", "phi4"),
    ("phi-4-mini-instruct", "phi4-mini"),
    ("phi-3.5-mini-instruct", "phi3.5"),
    ("phi-3-mini-4k-instruct", "phi3"),
    ("phi-3-medium-14b-instruct", "phi3:14b"),
    ("phi-2", "phi"),
    ("orca-2-7b", "orca2:7b"),
    ("orca-2-13b", "orca2:13b"),
    // Mistral
    ("mistral-7b-instruct-v0.3", "mistral:7b"),
    ("mistral-7b-instruct-v0.2", "mistral:7b"),
    ("mistral-nemo-instruct-2407", "mistral-nemo"),
    ("mistral-small-24b-instruct-2501", "mistral-small:24b"),
    ("mistral-small-3.1-24b-instruct-2503", "mistral-small3.1"),
    ("mistral-large-instruct-2407", "mistral-large"),
    ("devstral-small-2505", "devstral"),
    ("devstral-small-2-24b-instruct-2512", "devstral-small-2:24b"),
    ("mistral-medium-3.5-128b", "mistral-medium-3.5:128b"),
    // IBM Granite
    ("granite-4.2-30b", "granite4.2:30b"),
    ("granite-4.2-8b", "granite4.2:8b"),
    ("granite-4.2-3b", "granite4.2:3b"),
    ("mixtral-8x7b-instruct-v0.1", "mixtral:8x7b"),
    ("mixtral-8x22b-instruct-v0.1", "mixtral:8x22b"),
    // Qwen 2 / 2.5
    ("qwen2-1.5b-instruct", "qwen2:1.5b"),
    ("qwen2.5-72b-instruct", "qwen2.5:72b"),
    ("qwen2.5-32b-instruct", "qwen2.5:32b"),
    ("qwen2.5-14b-instruct", "qwen2.5:14b"),
    ("qwen2.5-7b-instruct", "qwen2.5:7b"),
    ("qwen2.5-7b", "qwen2.5:7b"),
    ("qwen2.5-3b-instruct", "qwen2.5:3b"),
    ("qwen2.5-1.5b-instruct", "qwen2.5:1.5b"),
    ("qwen2.5-1.5b", "qwen2.5:1.5b"),
    ("qwen2.5-0.5b-instruct", "qwen2.5:0.5b"),
    ("qwen2.5-0.5b", "qwen2.5:0.5b"),
    ("qwen2.5-coder-32b-instruct", "qwen2.5-coder:32b"),
    ("qwen2.5-coder-14b-instruct", "qwen2.5-coder:14b"),
    ("qwen2.5-coder-7b-instruct", "qwen2.5-coder:7b"),
    ("qwen2.5-coder-1.5b-instruct", "qwen2.5-coder:1.5b"),
    ("qwen2.5-coder-0.5b-instruct", "qwen2.5-coder:0.5b"),
    ("qwen2.5-vl-72b-instruct", "qwen2.5vl:72b"),
    ("qwen2.5-vl-7b-instruct", "qwen2.5vl:7b"),
    ("qwen2.5-vl-3b-instruct", "qwen2.5vl:3b"),
    ("qwq-32b", "qwq"),
    // Qwen 3
    ("qwen3-235b-a22b", "qwen3:235b"),
    ("qwen3-32b", "qwen3:32b"),
    ("qwen3-30b-a3b", "qwen3:30b-a3b"),
    ("qwen3-30b-a3b-instruct-2507", "qwen3:30b-a3b"),
    ("qwen3-14b", "qwen3:14b"),
    ("qwen3-8b", "qwen3:8b"),
    ("qwen3-4b", "qwen3:4b"),
    ("qwen3-4b-instruct-2507", "qwen3:4b"),
    ("qwen3-1.7b-base", "qwen3:1.7b"),
    ("qwen3-0.6b", "qwen3:0.6b"),
    ("qwen3-coder-30b-a3b-instruct", "qwen3-coder"),
    // Qwen 3.5
    ("qwen3.5-27b", "qwen3.5"),
    ("qwen3.5-35b-a3b", "qwen3.5:35b"),
    ("qwen3.5-122b-a10b", "qwen3.5:122b"),
    // Qwen 3.8 — 27B is the only size Ollama publishes; the 2.4T-A95B MoE
    // has no library entry.
    ("qwen3.8-27b", "qwen3.8:27b"),
    // Qwen3-Coder-Next
    ("qwen3-coder-next", "qwen3-coder-next"),
    // DeepSeek
    ("deepseek-v3", "deepseek-v3"),
    ("deepseek-v3.2", "deepseek-v3"),
    ("deepseek-r1", "deepseek-r1"),
    ("deepseek-r1-0528", "deepseek-r1"),
    ("deepseek-r1-distill-qwen-32b", "deepseek-r1:32b"),
    ("deepseek-r1-distill-qwen-14b", "deepseek-r1:14b"),
    ("deepseek-r1-distill-qwen-7b", "deepseek-r1:7b"),
    ("deepseek-r1-distill-qwen-1.5b", "deepseek-r1:1.5b"),
    ("deepseek-r1-distill-llama-70b", "deepseek-r1:70b"),
    ("deepseek-r1-distill-llama-8b", "deepseek-r1:8b"),
    ("deepseek-coder-v2-lite-instruct", "deepseek-coder-v2:16b"),
    // Community / other
    ("tinyllama-1.1b-chat-v1.0", "tinyllama"),
    ("stablelm-2-1_6b-chat", "stablelm2:1.6b"),
    ("yi-6b-chat", "yi:6b"),
    ("yi-34b-chat", "yi:34b"),
    ("starcoder2-7b", "starcoder2:7b"),
    ("starcoder2-15b", "starcoder2:15b"),
    ("falcon-7b-instruct", "falcon:7b"),
    ("falcon-40b-instruct", "falcon:40b"),
    ("falcon-180b-chat", "falcon:180b"),
    ("falcon3-1b-instruct", "falcon3:1b"),
    ("falcon3-3b-instruct", "falcon3:3b"),
    ("falcon3-7b-instruct", "falcon3:7b"),
    ("openchat-3.5-0106", "openchat:7b"),
    ("vicuna-7b-v1.5", "vicuna:7b"),
    ("vicuna-13b-v1.5", "vicuna:13b"),
    ("glm-4-9b-chat", "glm4:9b"),
    ("solar-10.7b-instruct-v1.0", "solar:10.7b"),
    ("zephyr-7b-beta", "zephyr:7b"),
    ("c4ai-command-r-v01", "command-r"),
    ("c4ai-command-r-plus-08-2024", "command-r-plus"),
    ("c4ai-command-a-03-2025", "command-a"),
    (
        "nous-hermes-2-mixtral-8x7b-dpo",
        "nous-hermes2-mixtral:8x7b",
    ),
    ("hermes-3-llama-3.1-8b", "hermes3:8b"),
    ("nomic-embed-text-v1.5", "nomic-embed-text"),
    ("bge-large-en-v1.5", "bge-large"),
    ("smollm2-1.7b-instruct", "smollm2:1.7b"),
    ("smollm2-135m-instruct", "smollm2:135m"),
    ("smollm2-135m", "smollm2:135m"),
    // Google Gemma 3n
    ("gemma-3n-e4b-it", "gemma3n:e4b"),
    ("gemma-3n-e2b-it", "gemma3n:e2b"),
    // Microsoft Phi-4 reasoning
    ("phi-4-reasoning", "phi4-reasoning"),
    ("phi-4-mini-reasoning", "phi4-mini-reasoning"),
    // NVIDIA Nemotron
    ("llama-3.1-nemotron-70b-instruct-hf", "nemotron:70b"),
    ("llama-3.3-nemotron-super-49b-v1", "nemotron:49b"),
    // EXAONE Deep reasoning
    ("exaone-deep-2.4b", "exaone-deep:2.4b"),
    ("exaone-deep-7.8b", "exaone-deep:7.8b"),
    ("exaone-deep-32b", "exaone-deep:32b"),
    // OLMo 2
    ("olmo-2-1124-7b-instruct", "olmo2:7b"),
    ("olmo-2-1124-13b-instruct", "olmo2:13b"),
    ("olmo-2-0325-32b-instruct", "olmo2:32b"),
    // DeepSeek V3.2 Speciale (no local Ollama tag yet, maps to v3)
    ("deepseek-v3.2-speciale", "deepseek-v3"),
    // Liquid AI LFM2
    ("lfm2-350m", "lfm2:350m"),
    ("lfm2-700m", "lfm2:700m"),
    ("lfm2-1.2b", "lfm2:1.2b"),
    ("lfm2-2.6b", "lfm2:2.6b"),
    ("lfm2-2.6b-exp", "lfm2:2.6b"),
    ("lfm2-8b-a1b", "lfm2:8b-a1b"),
    ("lfm2-24b-a2b", "lfm2:24b"),
    // Liquid AI LFM2.5
    ("lfm2.5-1.2b-instruct", "lfm2.5:1.2b"),
    ("lfm2.5-1.2b-thinking", "lfm2.5-thinking:1.2b"),
];

/// Split a lowercased model name into (family_name, size_tag) by finding
/// the rightmost segment that looks like a parameter size (e.g. "7b", "70b",
/// "30b-a3b" for MoE).  Returns `None` if no size-like segment is found.
///
/// Examples:
///   "qwen2.5-coder-14b"       → Some(("qwen2.5-coder", "14b"))
///   "deepseek-r1-distill-qwen-32b" → Some(("deepseek-r1-distill-qwen", "32b"))
///   "qwen3-coder-30b-a3b"     → Some(("qwen3-coder", "30b-a3b"))
///   "phi-4"                    → None (no "b" suffix — "4" isn't a size tag)
fn split_name_and_size(name: &str) -> Option<(&str, &str)> {
    // Walk segments from the right looking for one that matches a size
    // pattern like "7b", "70b", "1.7b", "30b-a3b" (MoE active params).
    let segments: Vec<&str> = name.split('-').collect();
    for i in (0..segments.len()).rev() {
        let seg = segments[i];
        // Check for a segment ending in 'b' with digits (e.g. "7b", "70b", "1.7b")
        if seg.ends_with('b') && seg.len() > 1 {
            let before_b = &seg[..seg.len() - 1];
            if before_b.chars().all(|c| c.is_ascii_digit() || c == '.') {
                // Include any trailing MoE segment like "-a3b"
                let size_start = segments[..i]
                    .iter()
                    .map(|s| s.len() + 1) // +1 for the '-'
                    .sum::<usize>();
                if size_start == 0 || size_start > name.len() {
                    return None;
                }
                let family = &name[..size_start - 1]; // trim trailing '-'
                let size = &name[size_start..];
                if !family.is_empty() && !size.is_empty() {
                    return Some((family, size));
                }
            }
        }
    }
    None
}

/// Look up the Ollama tag for an HF repo name. Returns the first match
/// from `OLLAMA_MAPPINGS`, or `None` if the model has no known Ollama equivalent.
fn lookup_ollama_tag(hf_name: &str) -> Option<&'static str> {
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();
    OLLAMA_MAPPINGS
        .iter()
        .find(|&&(hf_suffix, _)| repo == hf_suffix)
        .map(|&(_, tag)| tag)
}

/// Map a HuggingFace model name to Ollama candidate tags for install checking.
/// Tries the authoritative mapping table first, then falls back to heuristic
/// candidate generation so models without explicit mappings can still be
/// detected as installed.
pub fn hf_name_to_ollama_candidates(hf_name: &str) -> Vec<String> {
    if let Some(tag) = lookup_ollama_tag(hf_name) {
        return vec![tag.to_string()];
    }

    // Fallback: generate candidates from the HF repo name convention.
    // e.g. "Qwen/Qwen3-Coder-30B-A3B-Instruct" → ["qwen3-coder-30b-a3b", "qwen3-coder:30b-a3b", ...]
    let repo = hf_name
        .split('/')
        .next_back()
        .unwrap_or(hf_name)
        .to_lowercase();

    let base = strip_trailing_common_model_suffixes(&repo);

    let mut candidates = Vec::new();

    // Try to split off the size tag (e.g. "qwen3-coder-30b-a3b" → ("qwen3-coder", "30b-a3b"))
    // Ollama uses "name:size" format, so we look for a size-like segment.
    if let Some((name, size)) = split_name_and_size(&base) {
        // "name:size" is the primary Ollama format. Deliberately *not* the bare
        // family name: this model announces its size, so an install of a
        // different size in the same family is a different model. Adding the
        // stem here is what let one `qwen3:8b` mark every `Qwen3-*` entry in
        // the catalog installed (#861).
        candidates.push(format!("{}:{}", name, size));
    }

    // Also try the full lowered name and stripped name as-is
    candidates.push(base.clone());
    if base != repo {
        candidates.push(repo);
    }

    candidates.dedup();
    candidates
}

/// Returns `true` if this HF model has a known Ollama registry entry
/// and can be pulled.
pub fn has_ollama_mapping(hf_name: &str) -> bool {
    lookup_ollama_tag(hf_name).is_some()
}

/// Largest ratio between a catalog entry's parameter count and an installed
/// tag's size before the two are treated as different models. Deliberately
/// loose: Ollama tags round (`phi4:14b` for a 14.7B model), so the check is
/// only meant to catch mismatches of a different order, like a 14B tag
/// standing in for a 684B model.
const OLLAMA_SIZE_MISMATCH_RATIO: f64 = 2.0;

/// Parse the size out of an Ollama tag: `deepseek-r1:14b` -> `14.0`,
/// `qwen2.5-coder:7b-instruct-q4_K_M` -> `7.0`. Returns `None` for tags with
/// no parseable size, including `8x7b`-style MoE tags and bare family stems.
fn ollama_tag_size_b(installed_name: &str) -> Option<f64> {
    let size = installed_name.split(':').nth(1)?;
    let head = size.split('-').next()?;
    head.strip_suffix('b')?.parse::<f64>().ok()
}

/// Does an installed tag's size agree with the catalog entry's parameter
/// count? Unknown on either side means "no opinion", which keeps the previous
/// permissive behaviour rather than dropping a real install.
fn ollama_size_is_compatible(installed_name: &str, catalog_params_b: Option<f64>) -> bool {
    let (Some(catalog), Some(tag)) = (catalog_params_b, ollama_tag_size_b(installed_name)) else {
        return true;
    };
    if catalog <= 0.0 || tag <= 0.0 {
        return true;
    }
    let ratio = if catalog > tag {
        catalog / tag
    } else {
        tag / catalog
    };
    ratio <= OLLAMA_SIZE_MISMATCH_RATIO
}

fn ollama_installed_matches_candidate(
    installed_name: &str,
    candidate: &str,
    catalog_params_b: Option<f64>,
) -> bool {
    if installed_name == candidate {
        return true;
    }

    // Allow variant tags reported by `ollama list`, e.g.
    // candidate: "qwen2.5-coder:7b"
    // installed: "qwen2.5-coder:7b-instruct-q4_K_M"
    if candidate.contains(':') {
        return installed_name.starts_with(&format!("{candidate}-"));
    }

    // A size-less candidate is family-level by construction — either an
    // `OLLAMA_MAPPINGS` entry whose tag carries no size (`phi-4` → `phi4`,
    // `qwq-32b` → `qwq`) or an HF name with no size to parse. Any tag of that
    // family is *usually* the model in question, so match `phi4:14b` too.
    //
    // "Usually" is why the size check is here. Some families publish one bare
    // tag for wildly different models: `deepseek-r1` covers both the 684B
    // original and the 14B Qwen distill, so `deepseek-r1:14b` would otherwise
    // mark the 397 GB entry installed. Candidates derived from a *sized* HF
    // name never reach here (see `hf_name_to_ollama_candidates`).
    installed_name.starts_with(&format!("{candidate}:"))
        && ollama_size_is_compatible(installed_name, catalog_params_b)
}

/// Check if any of the Ollama candidates for an HF model appear in the
/// installed set.
pub fn is_model_installed(hf_name: &str, installed: &HashSet<String>) -> bool {
    is_model_installed_sized(hf_name, None, installed)
}

/// Like [`is_model_installed`], but takes the catalog entry's parameter count
/// so a family-level tag match can be rejected when the sizes disagree. Pass
/// `None` when the size is unknown; the match is then as permissive as before.
pub fn is_model_installed_sized(
    hf_name: &str,
    catalog_params_b: Option<f64>,
    installed: &HashSet<String>,
) -> bool {
    // Quick check: the installed set may contain the full HF name (lowercased)
    // from providers that report it verbatim (e.g. MLX server, /api/v1/installed).
    if installed.contains(&hf_name.to_lowercase()) {
        return true;
    }

    let candidates = hf_name_to_ollama_candidates(hf_name);
    candidates.iter().any(|candidate| {
        installed.iter().any(|installed_name| {
            ollama_installed_matches_candidate(installed_name, candidate, catalog_params_b)
        })
    })
}

/// Given an HF model name, return the Ollama tag to use for pulling.
/// Returns `None` if the model has no known Ollama mapping.
pub fn ollama_pull_tag(hf_name: &str) -> Option<String> {
    lookup_ollama_tag(hf_name).map(|s| s.to_string())
}

/// Match a running provider's model tag (an Ollama-style id, or a GGUF file
/// path/stem as reported by llama-server) against an HF-style model name,
/// reusing the installed-column heuristics.
///
/// Two deliberately separate passes: Ollama-style candidate matching runs
/// only against the verbatim id, while file paths (".../gemma-3.Q8_0.gguf")
/// get exact stem matching only — feeding a bare stem into the Ollama
/// candidate heuristics would match whole families.
pub fn tag_matches_model(tag: &str, hf_name: &str) -> bool {
    let lower = tag.to_lowercase();

    let mut tag_set = HashSet::new();
    tag_set.insert(lower.clone());
    if is_model_installed(hf_name, &tag_set) {
        return true;
    }

    let stem = lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&lower)
        .trim_end_matches(".gguf")
        .to_string();
    let mut stem_set = HashSet::new();
    if let Some(base) = strip_gguf_quant_suffix(&stem) {
        stem_set.insert(base);
    }
    // Third arm: MLX community tags carry mlx-community basenames
    // (`llama-3.2-1b-instruct-4bit`); strip the quant tail so they reduce to
    // catalog slugs through the same exact-stem path as GGUF stems (#854).
    if let Some(base) = strip_mlx_quant_suffix(&stem) {
        stem_set.insert(base);
    }
    stem_set.insert(stem);
    is_model_installed_llamacpp(hf_name, &stem_set)
}

#[cfg(test)]
mod llamacpp_binary_tests {
    use super::{LlamaCppBinaryStyle, resolve_llamacpp_binaries};

    fn s(path: &str) -> Option<String> {
        Some(path.to_string())
    }

    #[test]
    fn classic_binaries_win_and_keep_separate_style() {
        let (cli, server, style) = resolve_llamacpp_binaries(
            s("/usr/local/bin/llama-cli"),
            s("/usr/local/bin/llama-server"),
            s("/home/u/.local/bin/llama"),
        );

        assert_eq!(cli.as_deref(), Some("/usr/local/bin/llama-cli"));
        assert_eq!(server.as_deref(), Some("/usr/local/bin/llama-server"));
        assert_eq!(style, LlamaCppBinaryStyle::Separate);
        assert!(style.cli_args().is_empty());
        assert!(style.server_args().is_empty());
    }

    #[test]
    fn any_classic_binary_ignores_the_omnibus_one() {
        // A mixed install resolves to the classic names only; the single
        // `llama` binary is never invoked without its subcommands.
        let (cli, server, style) = resolve_llamacpp_binaries(
            s("/usr/local/bin/llama-cli"),
            None,
            s("/home/u/.local/bin/llama"),
        );

        assert_eq!(cli.as_deref(), Some("/usr/local/bin/llama-cli"));
        assert_eq!(server, None);
        assert_eq!(style, LlamaCppBinaryStyle::Separate);
    }

    #[test]
    fn omnibus_binary_fills_both_modes_with_subcommands() {
        let (cli, server, style) =
            resolve_llamacpp_binaries(None, None, s("/home/u/.local/bin/llama"));

        assert_eq!(cli.as_deref(), Some("/home/u/.local/bin/llama"));
        assert_eq!(server.as_deref(), Some("/home/u/.local/bin/llama"));
        assert_eq!(style, LlamaCppBinaryStyle::Omnibus);
        assert_eq!(style.cli_args(), &["cli"]);
        assert_eq!(style.server_args(), &["serve"]);
    }

    #[test]
    fn nothing_found_reports_separate_unavailable() {
        let (cli, server, style) = resolve_llamacpp_binaries(None, None, None);

        assert_eq!(cli, None);
        assert_eq!(server, None);
        assert_eq!(style, LlamaCppBinaryStyle::Separate);
    }

    #[test]
    fn style_labels_are_stable() {
        assert_eq!(LlamaCppBinaryStyle::Separate.label(), "separate");
        assert_eq!(LlamaCppBinaryStyle::Omnibus.label(), "omnibus");
        assert_eq!(LlamaCppBinaryStyle::Separate.cli_command(), "llama-cli");
        assert_eq!(LlamaCppBinaryStyle::Omnibus.cli_command(), "llama cli");
    }

    /// Fake `llama` commands for the `llama cli --help` check.
    #[cfg(unix)]
    mod omnibus_check {
        use super::super::is_llamacpp_omnibus_within;
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;
        use std::time::{Duration, Instant};

        /// Writes an executable shell script named `llama` into a fresh
        /// per-test directory and returns its path.
        fn fake_llama(test: &str, body: &str) -> PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "llmfit-fake-llama-{}-{}",
                std::process::id(),
                test
            ));
            std::fs::create_dir_all(&dir).expect("create fake llama dir");
            let path = dir.join("llama");
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write fake llama");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("make fake llama executable");
            path
        }

        fn check(path: &std::path::Path, timeout: Duration) -> bool {
            is_llamacpp_omnibus_within(path.to_str().expect("utf-8 temp path"), timeout)
        }

        #[test]
        fn accepts_binary_that_answers_cli_help() {
            // Only succeeds for exactly `llama cli --help`.
            let llama = fake_llama(
                "accepts",
                r#"[ "$#" -eq 2 ] && [ "$1" = cli ] && [ "$2" = --help ]"#,
            );
            assert!(check(&llama, Duration::from_secs(5)));
        }

        #[test]
        fn rejects_unrelated_llama_command() {
            // Like llama-stack: an unknown `cli` subcommand is an error.
            let llama = fake_llama("rejects", "echo \"unknown command: $1\" >&2; exit 2");
            assert!(!check(&llama, Duration::from_secs(5)));
        }

        #[test]
        fn hung_binary_times_out_as_not_llamacpp() {
            let llama = fake_llama("hangs", "exec sleep 30");
            let started = Instant::now();
            assert!(!check(&llama, Duration::from_millis(200)));
            assert!(started.elapsed() < Duration::from_secs(5));
        }

        #[test]
        fn missing_binary_is_not_llamacpp() {
            let missing = std::env::temp_dir().join("llmfit-no-such-llama-binary");
            assert!(!check(&missing, Duration::from_secs(5)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lmstudio_memory_detection_does_not_collect_processes() {
        let sys = lmstudio_memory_info();

        assert!(sys.processes().is_empty());
        assert!(sys.cpus().is_empty());
        if sysinfo::IS_SUPPORTED_SYSTEM {
            assert!(sys.total_memory() > 0);
        }
    }

    // Install layouts from issue #731 (Windows, LM Studio + Docker Desktop
    // installed but their servers not running) must be recognized. Expected
    // paths are built with join() so separators stay portable across the
    // 3-OS CI matrix.
    #[test]
    fn test_lmstudio_install_candidates_windows_layouts() {
        let pf = Path::new(r"C:\Program Files");
        let lad = Path::new(r"C:\Users\ben\AppData\Local");
        let home = Path::new(r"C:\Users\ben");
        let candidates = lmstudio_install_candidates(pf.to_str(), lad.to_str(), Some(home));
        // Reporter's per-machine install.
        assert!(candidates.contains(&pf.join("LM Studio").join("LM Studio.exe")));
        // Installer's per-user default.
        assert!(candidates.contains(&lad.join("Programs").join("LM Studio").join("LM Studio.exe")));
        // First-run data dir (any OS).
        assert!(candidates.contains(&home.join(".lmstudio")));
    }

    #[test]
    fn test_lmstudio_install_candidates_unix_layouts() {
        let home = Path::new("/home/ben");
        let candidates = lmstudio_install_candidates(None, None, Some(home));
        assert!(candidates.contains(&PathBuf::from("/Applications/LM Studio.app")));
        assert!(candidates.contains(&home.join("Applications").join("LM Studio.app")));
        assert!(candidates.contains(&home.join(".lmstudio")));
    }

    fn fake_env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    // `hf download` writes wherever huggingface_hub resolves its cache:
    // HF_HUB_CACHE, then the legacy HUGGINGFACE_HUB_CACHE, then $HF_HOME/hub,
    // then $XDG_CACHE_HOME/huggingface/hub, then ~/.cache/huggingface/hub.
    #[test]
    fn test_hf_cache_dirs_prefer_hf_hub_cache() {
        let home = PathBuf::from("/home/ben");
        let dirs = hf_cache_dirs_for(
            fake_env(&[
                ("HF_HUB_CACHE", "/data/hub"),
                ("HUGGINGFACE_HUB_CACHE", "/data/legacy-hub"),
                ("HF_HOME", "/data/hf"),
                ("XDG_CACHE_HOME", "/data/xdg"),
            ]),
            Some(home.join(".cache")),
            Some(home),
        );
        assert_eq!(dirs, vec![PathBuf::from("/data/hub")]);
    }

    #[test]
    fn test_hf_cache_dirs_accept_legacy_huggingface_hub_cache() {
        let home = PathBuf::from("/home/ben");
        let dirs = hf_cache_dirs_for(
            fake_env(&[
                ("HUGGINGFACE_HUB_CACHE", "/data/legacy-hub"),
                ("HF_HOME", "/data/hf"),
            ]),
            Some(home.join(".cache")),
            Some(home),
        );
        assert_eq!(dirs, vec![PathBuf::from("/data/legacy-hub")]);
    }

    #[test]
    fn test_hf_cache_dirs_use_hf_home_before_xdg_cache_home() {
        let dirs = hf_cache_dirs_for(
            fake_env(&[("HF_HOME", "/data/hf"), ("XDG_CACHE_HOME", "/data/xdg")]),
            None,
            None,
        );
        assert_eq!(dirs, vec![PathBuf::from("/data/hf").join("hub")]);
    }

    #[test]
    fn test_hf_cache_dirs_include_xdg_cache_home_on_macos() {
        let home = PathBuf::from("/Users/ben");
        let caches = home.join("Library").join("Caches");
        let dirs = hf_cache_dirs_for(
            fake_env(&[("XDG_CACHE_HOME", "/Users/ben/xdg")]),
            Some(caches.clone()),
            Some(home.clone()),
        );
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/Users/ben/xdg")
                    .join("huggingface")
                    .join("hub"),
                caches.join("huggingface").join("hub"),
                home.join(".cache").join("huggingface").join("hub"),
            ]
        );
    }

    #[test]
    fn test_hf_cache_dirs_list_xdg_cache_home_once_on_linux() {
        // On Linux dirs::cache_dir() already is $XDG_CACHE_HOME.
        let home = PathBuf::from("/home/ben");
        let xdg = home.join("xdg");
        let dirs = hf_cache_dirs_for(
            fake_env(&[("XDG_CACHE_HOME", "/home/ben/xdg")]),
            Some(xdg.clone()),
            Some(home.clone()),
        );
        assert_eq!(
            dirs,
            vec![
                xdg.join("huggingface").join("hub"),
                home.join(".cache").join("huggingface").join("hub"),
            ]
        );
    }

    #[test]
    fn test_hf_cache_dirs_default_to_platform_and_home_cache() {
        let home = PathBuf::from("/home/ben");
        let dirs = hf_cache_dirs_for(fake_env(&[]), Some(home.join(".cache")), Some(home.clone()));
        assert_eq!(
            dirs,
            vec![home.join(".cache").join("huggingface").join("hub")]
        );
    }

    #[test]
    fn test_docker_desktop_install_candidates_windows_layouts() {
        let pf = Path::new(r"C:\Program Files");
        let home = Path::new(r"C:\Users\ben");
        let candidates = docker_desktop_install_candidates(pf.to_str(), Some(home));
        let docker = pf.join("Docker").join("Docker");
        // Classic exe location.
        assert!(candidates.contains(&docker.join("Docker Desktop.exe")));
        // Reporter's frontend\ layout from newer Docker Desktop releases.
        assert!(candidates.contains(&docker.join("frontend").join("Docker Desktop.exe")));
        assert!(
            candidates.contains(
                &home
                    .join(".docker")
                    .join("cli-plugins")
                    .join("docker-model.exe")
            )
        );
    }

    #[test]
    fn test_docker_desktop_install_candidates_unix_layouts() {
        let home = Path::new("/home/ben");
        let candidates = docker_desktop_install_candidates(None, Some(home));
        assert!(candidates.contains(&PathBuf::from("/Applications/Docker.app")));
        assert!(candidates.contains(&PathBuf::from("/opt/docker-desktop")));
        assert!(candidates.contains(&home.join(".docker").join("desktop")));
        assert!(
            candidates.contains(
                &home
                    .join(".docker")
                    .join("cli-plugins")
                    .join("docker-model")
            )
        );
    }

    #[test]
    fn test_hf_name_to_mlx_candidates() {
        let candidates = hf_name_to_mlx_candidates("meta-llama/Llama-3.1-8B-Instruct");
        assert!(
            candidates
                .iter()
                .any(|c| c.contains("llama-3.1-8b-instruct"))
        );
        assert!(candidates.iter().any(|c| c.ends_with("-4bit")));
        assert!(candidates.iter().any(|c| c.ends_with("-8bit")));

        let qwen = hf_name_to_mlx_candidates("Qwen/Qwen2.5-Coder-14B-Instruct");
        assert!(
            qwen.iter()
                .any(|c| c.contains("qwen2.5-coder-14b-instruct"))
        );
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_qwen35() {
        let candidates = hf_name_to_mlx_candidates("Qwen/Qwen3.5-9B");
        assert!(candidates.iter().any(|c| c == "qwen3.5-9b-4bit"));
        assert!(candidates.iter().any(|c| c == "qwen3.5-9b-8bit"));
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_llama4() {
        let candidates = hf_name_to_mlx_candidates("meta-llama/Llama-4-Scout-17B-16E-Instruct");
        assert!(candidates.iter().any(|c| c.contains("llama-4-scout")));
        assert!(candidates.iter().any(|c| c.ends_with("-4bit")));
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_gemma3() {
        let candidates = hf_name_to_mlx_candidates("google/gemma-3-27b-it");
        assert!(candidates.iter().any(|c| c == "gemma-3-27b-it-4bit"));
        assert!(candidates.iter().any(|c| c == "gemma-3-27b-it-8bit"));
    }

    #[test]
    fn test_hf_name_to_mlx_fallback_generates_mlx_infix_candidates() {
        // For models not in the explicit mapping, the fallback should also
        // generate candidates with the -mlx- infix pattern
        let candidates = hf_name_to_mlx_candidates("SomeOrg/SomeNewModel-7B");
        assert!(candidates.iter().any(|c| c == "somenewmodel-7b-mlx-4bit"));
        assert!(candidates.iter().any(|c| c == "somenewmodel-7b-mlx-8bit"));
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_normalizes_explicit_mlx_repo() {
        let candidates =
            hf_name_to_mlx_candidates("lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-8bit");

        assert!(
            candidates
                .contains(&"lmstudio-community/qwen3-coder-30b-a3b-instruct-mlx-8bit".to_string())
        );
        assert!(candidates.contains(&"qwen3-coder-30b-a3b-instruct-4bit".to_string()));
        assert!(candidates.contains(&"qwen3-coder-30b-a3b-instruct-8bit".to_string()));
        assert!(!candidates.iter().any(|c| c.contains("-8bit-4bit")));
        assert!(!candidates.iter().any(|c| c.contains("-8bit-8bit")));
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_normalizes_dwq_repo() {
        // #869: a DWQ repo id must generate candidates from its catalog
        // base, not carry the unstripped quant tail into every variant.
        let candidates = hf_name_to_mlx_candidates("mlx-community/Qwen3-8B-4bit-DWQ");

        assert!(candidates.contains(&"qwen3-8b-4bit".to_string()));
        assert!(candidates.contains(&"qwen3-8b".to_string()));
        assert!(!candidates.iter().any(|c| c.contains("-dwq-4bit")));
        assert!(!candidates.iter().any(|c| c.contains("-dwq-8bit")));
        assert!(!candidates.iter().any(|c| c.contains("-dwq-mlx")));
    }

    #[test]
    fn test_mlx_pull_tag_prefers_explicit_repo_id() {
        let tag = mlx_pull_tag("lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-8bit");
        assert_eq!(
            tag,
            "lmstudio-community/qwen3-coder-30b-a3b-instruct-mlx-8bit"
        );
    }

    #[test]
    fn test_mlx_cache_scan_parsing() {
        // Test that the candidate matching works with cache-style names
        let mut installed = HashSet::new();
        installed.insert("llama-3.1-8b-instruct-4bit".to_string());

        assert!(is_model_installed_mlx(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
        // Should not match unrelated model
        assert!(!is_model_installed_mlx(
            "Qwen/Qwen2.5-7B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_is_model_installed_mlx() {
        let mut installed = HashSet::new();
        installed.insert("qwen2.5-coder-14b-instruct-8bit".to_string());

        assert!(is_model_installed_mlx(
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            &installed
        ));
        assert!(!is_model_installed_mlx(
            "Qwen/Qwen2.5-14B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_mlx_installed_conversion_requires_exact_repo() {
        let installed = HashSet::from([
            "mlx-community/qwen3.8-27b-4bit".to_string(),
            "qwen3.8-27b-4bit".to_string(),
        ]);

        assert!(is_model_installed_mlx(
            "MLX-Community/Qwen3.8-27B-4bit",
            &installed
        ));
        assert!(is_model_installed_mlx("Qwen/Qwen3.8-27B", &installed));
        for absent in [
            "mlx-community/Qwen3.8-27B-8bit",
            "mlx-community/Qwen3.8-27B-4bit-DWQ",
            "Chungulus/Qwen3.8-27B-4bit",
            "Chungulus/Qwen3.8-27B-MLX-8bit-Group32",
            "NexVeridian/Qwen3.8-27B-5bit",
        ] {
            assert!(!is_model_installed_mlx(absent, &installed), "{absent}");
        }
    }

    // oMLX reports ownerless ids (see test_openai_model_list_detects_omlx_owner);
    // an exact repo-name match must still mark the conversion installed.
    #[test]
    fn test_mlx_installed_conversion_accepts_ownerless_server_id() {
        let installed = HashSet::from(["qwen2.5-0.5b-instruct-4bit".to_string()]);

        assert!(is_model_installed_mlx(
            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            &installed
        ));
        assert!(is_model_installed_mlx(
            "Qwen/Qwen2.5-0.5B-Instruct",
            &installed
        ));
        assert!(!is_model_installed_mlx(
            "mlx-community/Qwen2.5-0.5B-Instruct-8bit",
            &installed
        ));
    }

    // The cache scan inserts `owner/repo` and the bare repo name; the bare
    // name must not let another owner's conversion of the same name match.
    #[test]
    fn test_mlx_installed_conversion_rejects_bare_name_from_other_owner() {
        let installed = HashSet::from([
            "mlx-community/qwen3.8-27b-4bit".to_string(),
            "qwen3.8-27b-4bit".to_string(),
        ]);

        assert!(is_model_installed_mlx(
            "mlx-community/Qwen3.8-27B-4bit",
            &installed
        ));
        assert!(!is_model_installed_mlx(
            "Chungulus/Qwen3.8-27B-4bit",
            &installed
        ));
    }

    #[test]
    fn test_lmstudio_pull_tag_resolves_gguf_url() {
        // HF repo IDs resolve through GGUF verification but must come back
        // as the repo URL form: LM Studio 0.4.20 rejects direct .gguf links
        // with HTTP 400 "Invalid HuggingFace model URL format".
        // Returns None when no GGUF file can be found (no fallback to bare repo URL).
        if let Some(tag) = lmstudio_pull_tag("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct") {
            assert!(
                tag.starts_with("https://huggingface.co/")
                    && !tag.contains("/resolve/")
                    && !tag.ends_with(".gguf")
            );
        }
    }

    #[test]
    fn test_hf_gguf_search_url_sorts_on_a_valid_hub_field() {
        let url = hf_gguf_search_url("qwen3");
        // `sort=trending` is not a Hub field: it answers HTTP 400 and
        // search_hf_gguf then reports "no GGUF models found" for every query.
        assert!(
            url.contains("sort=trendingScore"),
            "unexpected sort parameter in {url}"
        );
        assert!(!url.contains("sort=trending&"));
        assert!(url.contains("library=gguf"));
        assert!(url.contains("search=qwen3"));
    }

    #[test]
    fn test_hf_gguf_search_url_encodes_the_query() {
        assert!(hf_gguf_search_url("qwen 3/coder").contains("search=qwen%203%2Fcoder"));
    }

    #[test]
    fn test_lmstudio_repo_url_from_gguf_url() {
        assert_eq!(
            lmstudio_repo_url_from_gguf_url(
                "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
            ),
            "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF"
        );
        // URLs without a /resolve/ segment pass through unchanged.
        assert_eq!(
            lmstudio_repo_url_from_gguf_url("https://huggingface.co/org/repo"),
            "https://huggingface.co/org/repo"
        );
    }

    #[test]
    fn test_lmstudio_pull_tag_no_gguf_returns_none() {
        // A repo with no GGUF files should return None, not a bare HF URL
        // that LM Studio would reject with 404.
        let result = lmstudio_pull_tag("some-org/safetensors-only-model");
        assert!(
            result.is_none(),
            "expected None for repo without GGUF files, got: {:?}",
            result
        );
    }

    #[test]
    fn test_lmstudio_pull_tag_passes_through_full_url() {
        let url = "https://huggingface.co/lmstudio-community/deepseek-coder-v2-lite-instruct-gguf";
        assert_eq!(lmstudio_pull_tag(url).unwrap(), url);

        let http = "http://example.com/some/model";
        assert_eq!(lmstudio_pull_tag(http).unwrap(), http);
    }

    #[test]
    fn test_lmstudio_pull_tag_leaves_catalog_short_name_unchanged() {
        // No slash → assumed to be an LM Studio first-party catalog entry.
        assert_eq!(lmstudio_pull_tag("llama-3.1-8b").unwrap(), "llama-3.1-8b");
    }

    #[test]
    fn test_lmstudio_pull_tag_empty_returns_none() {
        assert!(lmstudio_pull_tag("").is_none());
    }

    #[test]
    fn test_lmstudio_pull_tag_is_idempotent() {
        // A resolved URL must be safe to apply twice — start_pull and the TUI
        // both route through the same resolver.
        if let Some(once) = lmstudio_pull_tag("Qwen/Qwen2.5-7B-Instruct") {
            let twice = lmstudio_pull_tag(&once).unwrap();
            assert_eq!(once, twice);
        }
        // Catalog short names are always idempotent
        let once = lmstudio_pull_tag("llama-3.1-8b").unwrap();
        let twice = lmstudio_pull_tag(&once).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn test_lmstudio_gguf_resolve_url_format() {
        let url = lmstudio_gguf_resolve_url(
            "lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
            "DeepSeek-Coder-V2-Lite-Instruct-Q6_K.gguf",
        );
        assert_eq!(
            url,
            "https://huggingface.co/lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF/resolve/main/DeepSeek-Coder-V2-Lite-Instruct-Q6_K.gguf"
        );
    }

    #[test]
    fn test_hf_name_to_lmstudio_candidates_full_repo() {
        let candidates = hf_name_to_lmstudio_candidates("lmstudio-community/Qwen3-1.7B-GGUF");
        assert!(candidates.contains(&"lmstudio-community/qwen3-1.7b-gguf".to_string()));
        assert!(candidates.contains(&"qwen3-1.7b-gguf".to_string()));
    }

    #[test]
    fn test_hf_name_to_lmstudio_candidates_strips_suffixes() {
        let candidates = hf_name_to_lmstudio_candidates("meta-llama/Llama-3-8B-Instruct");
        assert!(candidates.contains(&"meta-llama/llama-3-8b-instruct".to_string()));
        assert!(candidates.contains(&"llama-3-8b-instruct".to_string()));
        // Stripped variant (without -instruct)
        assert!(candidates.contains(&"llama-3-8b".to_string()));
    }

    #[test]
    fn test_hf_name_to_lmstudio_candidates_bare_name() {
        let candidates = hf_name_to_lmstudio_candidates("qwen3");
        assert!(candidates.contains(&"qwen3".to_string()));
        // No slash, so repo == full name — no duplicate
        assert_eq!(candidates.len(), 1);
    }

    #[test]
    fn test_lmstudio_api_key_filtering() {
        // Test the api_key filtering logic without mutating the process
        // environment. LmStudioProvider::default() applies
        // `.filter(|k| !k.is_empty())` to the env var value.
        fn filter_key(val: Option<&str>) -> Option<String> {
            val.map(String::from).filter(|k| !k.is_empty())
        }

        // Missing env var → None
        assert!(filter_key(None).is_none());
        // Real value → Some
        assert_eq!(
            filter_key(Some("my-secret-key")),
            Some("my-secret-key".to_string())
        );
        // Empty string → None (must not produce Some(""))
        assert!(filter_key(Some("")).is_none());
    }

    #[test]
    fn test_lmstudio_download_status_url_formats_base_urls() {
        assert_eq!(
            lmstudio_download_status_url("http://127.0.0.1:1234", "abc123"),
            "http://127.0.0.1:1234/api/v1/models/download/status/abc123"
        );

        assert_eq!(
            lmstudio_download_status_url("http://lmstudio.example.test:4321/", "job-42"),
            "http://lmstudio.example.test:4321/api/v1/models/download/status/job-42"
        );
    }

    #[test]
    fn test_lmstudio_download_response_parses_optional_job_id() {
        let with_job: LmStudioDownloadResponse =
            serde_json::from_str(r#"{"job_id":"abc123","status":"download_started"}"#).unwrap();
        assert_eq!(lmstudio_response_job_id(&with_job), Some("abc123"));

        let without_job: LmStudioDownloadResponse =
            serde_json::from_str(r#"{"status":"download_started"}"#).unwrap();
        assert_eq!(lmstudio_response_job_id(&without_job), None);
    }

    #[test]
    fn test_lmstudio_download_status_percent_and_terminal_mapping() {
        let progress: LmStudioDownloadStatus =
            serde_json::from_str(r#"{"status":"downloading","progress":0.42}"#).unwrap();
        assert_eq!(lmstudio_download_status_percent(&progress), Some(42.0));
        assert_eq!(lmstudio_download_terminal_status(&progress.status), None);

        assert_eq!(
            lmstudio_download_terminal_status("completed"),
            Some(LmStudioDownloadTerminalStatus::Done)
        );
        assert_eq!(
            lmstudio_download_terminal_status("already_downloaded"),
            Some(LmStudioDownloadTerminalStatus::Done)
        );
        assert_eq!(
            lmstudio_download_terminal_status("failed"),
            Some(LmStudioDownloadTerminalStatus::Failed)
        );

        let mut empty_statuses = 0;
        for expected in [false, false, true] {
            assert_eq!(
                lmstudio_empty_status_limit_reached("", &mut empty_statuses),
                expected
            );
        }
    }

    #[test]
    fn test_lmstudio_status_poll_error_falls_back_without_error() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut poll_budget = 1;
        let result = poll_lmstudio_download_status(
            "http://127.0.0.1:1/api/v1/models/download/status/abc123",
            None,
            &tx,
            std::time::Duration::from_millis(0),
            &mut poll_budget,
        );

        assert_eq!(result, LmStudioStatusPollResult::Fallback);
        assert_eq!(poll_budget, 0);
        assert!(
            !rx.try_iter()
                .any(|event| matches!(event, PullEvent::Error(_))),
            "status polling errors must fall back instead of emitting an error"
        );
    }

    #[test]
    fn test_is_model_installed_mlx_with_owner_prefixed_repo_id() {
        let mut installed = HashSet::new();
        installed.insert("lmstudio-community/qwen3-coder-30b-a3b-instruct-mlx-8bit".to_string());

        assert!(is_model_installed_mlx(
            "lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-8bit",
            &installed
        ));
    }

    #[test]
    fn test_qwen_coder_14b_matches_coder_entry() {
        // "qwen2.5-coder:14b" from `ollama list` should match
        // the HF entry "Qwen/Qwen2.5-Coder-14B-Instruct", NOT
        // the base "Qwen/Qwen2.5-14B-Instruct".
        let mut installed = HashSet::new();
        installed.insert("qwen2.5-coder:14b".to_string());
        installed.insert("qwen2.5-coder".to_string());

        assert!(is_model_installed(
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            &installed
        ));
        // Must NOT match the non-coder model
        assert!(!is_model_installed("Qwen/Qwen2.5-14B-Instruct", &installed));
    }

    #[test]
    fn test_qwen_base_does_not_match_coder() {
        // "qwen2.5:14b" from `ollama list` should match the base model,
        // not the coder variant.
        let mut installed = HashSet::new();
        installed.insert("qwen2.5:14b".to_string());
        installed.insert("qwen2.5".to_string());

        assert!(is_model_installed("Qwen/Qwen2.5-14B-Instruct", &installed));
        assert!(!is_model_installed(
            "Qwen/Qwen2.5-Coder-14B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_installed_variant_suffix_matches_ollama_candidate() {
        // Real-world `ollama list` may include variant suffixes that still map
        // to the canonical pull tag in OLLAMA_MAPPINGS.
        let mut installed = HashSet::new();
        installed.insert("qwen2.5-coder:7b-instruct".to_string());

        assert!(is_model_installed(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_candidates_for_coder_model() {
        let candidates = hf_name_to_ollama_candidates("Qwen/Qwen2.5-Coder-14B-Instruct");
        assert!(candidates.contains(&"qwen2.5-coder:14b".to_string()));
    }

    #[test]
    fn test_candidates_for_base_model() {
        let candidates = hf_name_to_ollama_candidates("Qwen/Qwen2.5-14B-Instruct");
        assert!(candidates.contains(&"qwen2.5:14b".to_string()));
    }

    #[test]
    fn test_qwen3_8_resolves_to_its_ollama_tag() {
        assert_eq!(
            hf_name_to_ollama_candidates("Qwen/Qwen3.8-27B"),
            vec!["qwen3.8:27b".to_string()]
        );
    }

    // Regression for #866: every gemma3 size Ollama ships must resolve
    // through the explicit mapping, so an `ollama pull gemma3:4b` install
    // is detected and the model stays pullable. Only the 12B was mapped.
    #[test]
    fn test_gemma3_family_resolves_to_its_ollama_tags() {
        for (hf_name, tag) in [
            ("google/gemma-3-1b-it", "gemma3:1b"),
            ("google/gemma-3-4b-it", "gemma3:4b"),
            ("google/gemma-3-12b-it", "gemma3:12b"),
            ("google/gemma-3-27b-it", "gemma3:27b"),
        ] {
            assert_eq!(
                hf_name_to_ollama_candidates(hf_name),
                vec![tag.to_string()],
                "candidates for {hf_name}"
            );
            assert!(has_ollama_mapping(hf_name), "mapping for {hf_name}");
            let installed = HashSet::from([tag.to_string()]);
            assert!(
                is_model_installed(hf_name, &installed),
                "install of {tag} must mark {hf_name} installed"
            );
        }
    }

    #[test]
    fn test_llama_mapping() {
        let candidates = hf_name_to_ollama_candidates("meta-llama/Llama-3.1-8B-Instruct");
        assert!(candidates.contains(&"llama3.1:8b".to_string()));
    }

    #[test]
    fn test_deepseek_coder_mapping() {
        let candidates =
            hf_name_to_ollama_candidates("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct");
        assert!(candidates.contains(&"deepseek-coder-v2:16b".to_string()));
    }

    #[test]
    fn test_normalize_ollama_host_with_scheme() {
        assert_eq!(
            normalize_ollama_host("https://ollama.example.com:11434"),
            Some("https://ollama.example.com:11434".to_string())
        );
    }

    #[test]
    fn test_normalize_ollama_host_without_scheme() {
        assert_eq!(
            normalize_ollama_host("ollama.example.com:11434"),
            Some("http://ollama.example.com:11434".to_string())
        );
    }

    #[test]
    fn vllm_url_defaults_to_localhost_8000() {
        assert_eq!(vllm_url_from(None, None), "http://localhost:8000");
    }

    #[test]
    fn vllm_url_uses_vllm_port_without_vllm_host() {
        assert_eq!(vllm_url_from(None, Some("8001")), "http://localhost:8001");
    }

    #[test]
    fn vllm_url_prefers_vllm_host_over_vllm_port() {
        assert_eq!(
            vllm_url_from(Some("gpu-box:8000"), Some("8001")),
            "http://gpu-box:8000"
        );
        assert_eq!(
            vllm_url_from(Some("https://vllm.example.com"), None),
            "https://vllm.example.com"
        );
    }

    #[test]
    fn vllm_url_ignores_an_unparsable_vllm_host() {
        assert_eq!(
            vllm_url_from(Some("ftp://gpu-box"), Some("8001")),
            "http://localhost:8001"
        );
    }

    #[test]
    fn ollama_url_without_ollama_host_is_localhost() {
        assert_eq!(ollama_url_from(None), "http://localhost:11434");
    }

    #[test]
    fn ollama_url_adds_the_scheme_ollama_host_omits() {
        // `127.0.0.1:11434` is the form Ollama itself documents.
        assert_eq!(
            ollama_url_from(Some("127.0.0.1:11434")),
            "http://127.0.0.1:11434"
        );
    }

    #[test]
    fn ollama_url_keeps_an_explicit_scheme() {
        assert_eq!(
            ollama_url_from(Some("https://ollama.example.com:11434")),
            "https://ollama.example.com:11434"
        );
    }

    #[test]
    fn ollama_url_replaces_a_wildcard_bind_address_with_localhost() {
        assert_eq!(
            ollama_url_from(Some("0.0.0.0:11434")),
            "http://localhost:11434"
        );
    }

    // The expected values are those of Ollama's own `TestHost`.
    #[test]
    fn ollama_url_adds_the_port_ollama_host_omits() {
        for (raw, expected) in [
            ("1.2.3.4", "http://1.2.3.4:11434"),
            ("example.com", "http://example.com:11434"),
            ("example.com/ollama", "http://example.com:11434/ollama"),
            ("[::1]", "http://[::1]:11434"),
            ("::1", "http://[::1]:11434"),
            ("[::1]:1337", "http://[::1]:1337"),
            // With a scheme, no port means the port of that scheme.
            ("http://1.2.3.4", "http://1.2.3.4"),
            ("https://example.com/ollama", "https://example.com/ollama"),
        ] {
            assert_eq!(ollama_url_from(Some(raw)), expected, "{raw}");
        }
    }

    #[test]
    fn ollama_url_keeps_the_port_of_a_wildcard_bind_address() {
        for raw in ["0.0.0.0:8080", "[::]:8080", ":8080", "http://0.0.0.0:8080"] {
            assert_eq!(ollama_url_from(Some(raw)), "http://127.0.0.1:8080", "{raw}");
        }
        for raw in ["0.0.0.0", "[::]", "::", ":11434", "http://0.0.0.0"] {
            assert_eq!(
                ollama_url_from(Some(raw)),
                "http://localhost:11434",
                "{raw}"
            );
        }
    }

    #[test]
    fn ollama_url_preserves_scheme_and_path_for_wildcard_bind_addresses() {
        for (raw, expected) in [
            ("https://0.0.0.0:11434", "https://127.0.0.1:11434"),
            ("https://0.0.0.0", "https://127.0.0.1"),
            (
                "https://0.0.0.0:11434/ollama",
                "https://127.0.0.1:11434/ollama",
            ),
            ("https://[::]:8443/ollama", "https://127.0.0.1:8443/ollama"),
            ("http://0.0.0.0:8080/ollama", "http://127.0.0.1:8080/ollama"),
            ("0.0.0.0:11434/ollama", "http://127.0.0.1:11434/ollama"),
            ("0.0.0.0/ollama", "http://127.0.0.1:11434/ollama"),
            ("http://0.0.0.0/ollama", "http://127.0.0.1/ollama"),
            ("http://0.0.0.0:8080/", "http://127.0.0.1:8080"),
            (
                "http://0.0.0.0:8080/ollama/",
                "http://127.0.0.1:8080/ollama",
            ),
            ("https://0.0.0.0:11434/", "https://127.0.0.1:11434"),
            ("http://0.0.0.0:11434/", "http://localhost:11434"),
            ("http://0.0.0.0:badport/ollama", "http://localhost:11434"),
        ] {
            assert_eq!(ollama_url_from(Some(raw)), expected, "{raw}");
        }
    }

    #[test]
    fn ollama_url_falls_back_to_localhost_for_an_unsupported_scheme() {
        assert_eq!(
            ollama_url_from(Some("ftp://ollama.example.com:11434")),
            "http://localhost:11434"
        );
    }

    #[test]
    fn test_normalize_ollama_host_rejects_unsupported_scheme() {
        assert_eq!(
            normalize_ollama_host("ftp://ollama.example.com:11434"),
            None
        );
    }

    #[test]
    fn test_is_wildcard_bind_address_ipv4() {
        assert!(is_wildcard_bind_address("0.0.0.0"));
        assert!(is_wildcard_bind_address("0.0.0.0:11434"));
        assert!(is_wildcard_bind_address("http://0.0.0.0"));
        assert!(is_wildcard_bind_address("http://0.0.0.0:11434"));
        assert!(is_wildcard_bind_address("https://0.0.0.0:11434"));
        assert!(is_wildcard_bind_address("http://0.0.0.0:11434/api/tags"));
    }

    #[test]
    fn test_is_wildcard_bind_address_ipv6() {
        assert!(is_wildcard_bind_address("[::]"));
        assert!(is_wildcard_bind_address("[::]:11434"));
        assert!(is_wildcard_bind_address("http://[::]:11434"));
        assert!(is_wildcard_bind_address("http://[0:0:0:0:0:0:0:0]:11434"));
    }

    #[test]
    fn test_is_wildcard_bind_address_rejects_routable_hosts() {
        assert!(!is_wildcard_bind_address("localhost"));
        assert!(!is_wildcard_bind_address("http://localhost:11434"));
        assert!(!is_wildcard_bind_address("127.0.0.1"));
        assert!(!is_wildcard_bind_address("http://127.0.0.1:11434"));
        assert!(!is_wildcard_bind_address("http://[::1]:11434"));
        assert!(!is_wildcard_bind_address("http://ollama.example.com:11434"));
        // Hostnames or IPs that merely contain "0.0.0.0" as a substring must not match.
        assert!(!is_wildcard_bind_address("http://10.0.0.0.example.com"));
        assert!(!is_wildcard_bind_address("http://10.0.0.1:11434"));
    }

    #[test]
    fn test_validate_gguf_filename_valid() {
        assert!(validate_gguf_filename("Llama-3.1-8B-Q4_K_M.gguf").is_ok());
        assert!(validate_gguf_filename("model.gguf").is_ok());
    }

    #[test]
    fn test_validate_gguf_filename_traversal() {
        assert!(validate_gguf_filename("../../outside.gguf").is_err());
        assert!(validate_gguf_filename("../evil.gguf").is_err());
        assert!(validate_gguf_filename("foo/../bar.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_filename_absolute() {
        assert!(validate_gguf_filename("/etc/passwd").is_err());
        assert!(validate_gguf_filename("/tmp/model.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_filename_bad_extension() {
        assert!(validate_gguf_filename("malware.exe").is_err());
        assert!(validate_gguf_filename("script.sh").is_err());
        assert!(validate_gguf_filename("./model.guuf").is_err());
    }

    #[test]
    fn test_validate_gguf_filename_empty() {
        assert!(validate_gguf_filename("").is_err());
    }

    #[test]
    fn test_validate_gguf_filename_subdirectory() {
        assert!(validate_gguf_filename("subdir/model.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_filename_rejects_non_basename_forms() {
        assert!(validate_gguf_filename("./model.gguf").is_err());
        assert!(validate_gguf_filename("model.gguf/").is_err());
        assert!(validate_gguf_filename(".\\model.gguf").is_err());
        assert!(validate_gguf_filename("C:/models/model.gguf").is_err());
        assert!(validate_gguf_filename("C:\\models\\model.gguf").is_err());
    }

    // ── validate_gguf_repo_path ────────────────────────────────────

    #[test]
    fn test_validate_gguf_repo_path_valid() {
        assert!(validate_gguf_repo_path("model.gguf").is_ok());
        assert!(validate_gguf_repo_path("Q4_K_M/model.gguf").is_ok());
        assert!(validate_gguf_repo_path("deep/nested/model.gguf").is_ok());
    }

    #[test]
    fn test_validate_gguf_repo_path_rejects_traversal() {
        assert!(validate_gguf_repo_path("../escape.gguf").is_err());
        assert!(validate_gguf_repo_path("foo/../bar.gguf").is_err());
        assert!(validate_gguf_repo_path("./model.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_repo_path_rejects_absolute() {
        assert!(validate_gguf_repo_path("/etc/passwd").is_err());
        assert!(validate_gguf_repo_path("/tmp/model.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_repo_path_rejects_backslash() {
        assert!(validate_gguf_repo_path("dir\\model.gguf").is_err());
        assert!(validate_gguf_repo_path("C:\\models\\model.gguf").is_err());
    }

    #[test]
    fn test_validate_gguf_repo_path_rejects_non_gguf() {
        assert!(validate_gguf_repo_path("malware.exe").is_err());
        assert!(validate_gguf_repo_path("subdir/readme.md").is_err());
    }

    #[test]
    fn test_validate_gguf_repo_path_rejects_empty() {
        assert!(validate_gguf_repo_path("").is_err());
    }

    #[test]
    fn test_parse_repo_gguf_entries_filters_unsafe_paths() {
        let entries = vec![
            serde_json::json!({"path": "good.gguf", "size": 123u64}),
            serde_json::json!({"path": "../escape.gguf", "size": 456u64}),
            serde_json::json!({"path": "nested/model.gguf", "size": 789u64}),
            serde_json::json!({"path": "./model.gguf", "size": 99u64}),
            serde_json::json!({"path": "readme.md", "size": 12u64}),
        ];

        let files = parse_repo_gguf_entries(entries);
        assert_eq!(
            files,
            vec![
                ("good.gguf".to_string(), 123u64),
                ("nested/model.gguf".to_string(), 789u64),
            ]
        );
    }

    // ────────────────────────────────────────────────────────────────────
    // GGUF candidate generation tests
    // ────────────────────────────────────────────────────────────────────

    #[test]
    fn test_hf_name_to_gguf_candidates_generates_common_patterns() {
        // Use a model without a hardcoded mapping to test heuristic generation
        let candidates = hf_name_to_gguf_candidates("SomeOrg/Cool-Model-7B");
        assert!(
            candidates
                .iter()
                .any(|c| c == "bartowski/Cool-Model-7B-GGUF"),
            "Should generate bartowski candidate, got: {:?}",
            candidates
        );
        assert!(
            candidates
                .iter()
                .any(|c| c == "ggml-org/Cool-Model-7B-GGUF"),
            "Should generate ggml-org candidate, got: {:?}",
            candidates
        );
        assert!(
            candidates
                .iter()
                .any(|c| c == "TheBloke/Cool-Model-7B-GGUF"),
            "Should generate TheBloke candidate, got: {:?}",
            candidates
        );
    }

    #[test]
    fn test_hf_name_to_gguf_candidates_strips_owner() {
        // Should use the model name part, not the full "owner/name"
        let candidates = hf_name_to_gguf_candidates("Qwen/Qwen2.5-7B-Instruct");
        for c in &candidates {
            assert!(
                !c.contains("Qwen/Qwen"),
                "Candidate should not contain original owner prefix: {}",
                c
            );
        }
    }

    #[test]
    fn test_lookup_gguf_repo_known_mappings() {
        // Models with hardcoded mappings should be found
        assert!(lookup_gguf_repo("meta-llama/Llama-3.1-8B-Instruct").is_some());
        assert!(lookup_gguf_repo("deepseek-r1").is_some());
    }

    #[test]
    fn test_lookup_gguf_repo_gemma4_bartowski_mappings() {
        // The four Gemma 4 instruct models resolve to the Bartowski GGUF
        // repos (issue #332). Bartowski publishes these under owner-prefixed
        // names ("google_..."), which the heuristic candidates never produce,
        // so the explicit mappings are load-bearing. The scraper-provided
        // gguf_sources in the model database are untouched and remain
        // available as fallbacks.
        assert_eq!(
            lookup_gguf_repo("google/gemma-4-E2B-it"),
            Some("bartowski/google_gemma-4-E2B-it-GGUF")
        );
        assert_eq!(
            lookup_gguf_repo("google/gemma-4-E4B-it"),
            Some("bartowski/google_gemma-4-E4B-it-GGUF")
        );
        assert_eq!(
            lookup_gguf_repo("google/gemma-4-26B-A4B-it"),
            Some("bartowski/google_gemma-4-26B-A4B-it-GGUF")
        );
        assert_eq!(
            lookup_gguf_repo("google/gemma-4-31B-it"),
            Some("bartowski/google_gemma-4-31B-it-GGUF")
        );
    }

    #[test]
    fn test_lookup_gguf_repo_unknown_returns_none() {
        assert!(lookup_gguf_repo("totally-unknown/model-xyz").is_none());
    }

    #[test]
    fn test_has_gguf_mapping_matches_known_models() {
        assert!(has_gguf_mapping("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(!has_gguf_mapping("some-random/UnknownModel"));
    }

    #[test]
    fn test_gguf_candidates_fallback_covers_major_providers() {
        // For a model without a hardcoded mapping, candidates should cover
        // the major GGUF providers
        let candidates = hf_name_to_gguf_candidates("SomeOrg/NewModel-7B");
        assert!(candidates.iter().any(|c| c.starts_with("bartowski/")));
        assert!(candidates.iter().any(|c| c.starts_with("ggml-org/")));
        assert!(candidates.iter().any(|c| c.starts_with("TheBloke/")));
        assert!(candidates.iter().all(|c| c.ends_with("-GGUF")));
    }

    #[test]
    fn test_gguf_candidates_known_mapping_returns_single() {
        // Models with a hardcoded mapping should return just that repo
        let candidates = hf_name_to_gguf_candidates("meta-llama/Llama-3.1-8B-Instruct");
        assert_eq!(candidates.len(), 1);
        assert!(candidates[0].contains("GGUF"));
    }

    // ── select_best_gguf ─────────────────────────────────────────────

    #[test]
    fn test_select_best_gguf_prefers_higher_quality() {
        let files = vec![
            ("model-Q2_K.gguf".to_string(), 2_000_000_000u64),
            ("model-Q4_K_M.gguf".to_string(), 4_000_000_000u64),
            ("model-Q8_0.gguf".to_string(), 8_000_000_000u64),
        ];
        let result = LlamaCppProvider::select_best_gguf(&files, 10.0);
        assert!(result.is_some());
        let (name, _) = result.unwrap();
        assert!(name.contains("Q8_0"), "should prefer Q8, got: {}", name);
    }

    #[test]
    fn test_select_best_gguf_skips_higher_quant_projector() {
        let files = vec![
            ("vision-Q4_K_M.gguf".to_string(), 4 * 1024 * 1024 * 1024),
            (
                "vision/mmproj-vision-Q8_0.gguf".to_string(),
                512 * 1024 * 1024,
            ),
        ];
        assert_eq!(
            LlamaCppProvider::select_best_gguf(&files, 8.0),
            Some(files[0].clone())
        );
    }

    #[test]
    fn test_select_best_gguf_fallback_skips_larger_projector() {
        // A small F16 language model can be smaller than its vision projector.
        let files = vec![
            (
                "mmproj-assets/vision-F16.gguf".to_string(),
                512 * 1024 * 1024,
            ),
            ("vision/MMProj-F16.gguf".to_string(), 1024 * 1024 * 1024),
        ];
        assert_eq!(
            LlamaCppProvider::select_best_gguf(&files, 8.0),
            Some(files[0].clone())
        );
    }

    #[test]
    fn test_select_best_gguf_only_projectors() {
        for filename in [
            "mmproj-model-Q8_0.gguf",
            "vision/MMPROJ-F16.gguf",
            "llava-v1.5-7b-mmproj-Q4_0.gguf",
        ] {
            let files = vec![(filename.to_string(), 512 * 1024 * 1024)];
            assert!(LlamaCppProvider::select_best_gguf(&files, 8.0).is_none());
        }
    }

    #[test]
    fn test_select_best_gguf_skips_model_first_projector_name() {
        let files = vec![
            (
                "llava-v1.5-7b-mmproj-Q8_0.gguf".to_string(),
                600 * 1024 * 1024,
            ),
            (
                "llava-v1.5-7b-Q4_K_M.gguf".to_string(),
                4 * 1024 * 1024 * 1024,
            ),
        ];
        assert_eq!(
            LlamaCppProvider::select_best_gguf(&files, 8.0),
            Some(files[1].clone())
        );
    }

    #[test]
    fn test_is_mmproj_gguf() {
        assert!(is_mmproj_gguf("mmproj-model-F16.gguf"));
        assert!(is_mmproj_gguf("vision/MMProj-F16.gguf"));
        assert!(is_mmproj_gguf("llava-v1.5-7b-mmproj-Q4_0.gguf"));
        assert!(!is_mmproj_gguf("mmproj-assets/vision-F16.gguf"));
        assert!(!is_mmproj_gguf("model-Q4_K_M.gguf"));
    }

    #[test]
    fn test_select_best_ternary_gguf_skips_projectors() {
        let files = vec![
            ("vision/MMProj-i2_s.gguf".to_string(), 512 * 1024 * 1024),
            ("vision-TQ1_0.gguf".to_string(), 1024 * 1024 * 1024),
        ];
        assert_eq!(
            LlamaCppProvider::select_best_ternary_gguf(&files),
            Some(files[1].clone())
        );
        assert!(LlamaCppProvider::select_best_ternary_gguf(&files[..1]).is_none());
    }

    #[test]
    fn test_select_best_ternary_gguf_prefers_i2s_and_rejects_kquant() {
        // A repo shipping both an ordinary k-quant and a ternary artifact must
        // resolve to the ternary file for the bitnet.cpp runtime.
        let mixed = vec![
            ("model-Q4_K_M.gguf".to_string(), 4_000_000_000u64),
            ("model-i2_s.gguf".to_string(), 1_200_000_000u64),
        ];
        let picked = LlamaCppProvider::select_best_ternary_gguf(&mixed);
        assert_eq!(picked.map(|(f, _)| f), Some("model-i2_s.gguf".to_string()));

        // A k-quant-only repo has no ternary artifact — return None so the
        // caller errors instead of pulling an incompatible file.
        let kquant_only = vec![("model-Q4_K_M.gguf".to_string(), 4_000_000_000u64)];
        assert!(LlamaCppProvider::select_best_ternary_gguf(&kquant_only).is_none());
    }

    #[test]
    fn test_is_ternary_gguf_filename_accepts_only_ternary() {
        assert!(LlamaCppProvider::is_ternary_gguf_filename(
            "model-i2_s.gguf"
        ));
        assert!(LlamaCppProvider::is_ternary_gguf_filename(
            "BitNet-b1.58-TQ1_0.gguf"
        ));
        assert!(LlamaCppProvider::is_ternary_gguf_filename("m-tq2_0.gguf"));
        // An explicit k-quant must be rejected so bitnet.cpp never receives it.
        assert!(!LlamaCppProvider::is_ternary_gguf_filename(
            "model-Q4_K_M.gguf"
        ));
        assert!(!LlamaCppProvider::is_ternary_gguf_filename(
            "model-Q8_0.gguf"
        ));
    }

    #[test]
    fn test_select_best_gguf_respects_budget() {
        let files = vec![
            ("model-Q2_K.gguf".to_string(), 2_000_000_000u64),
            ("model-Q4_K_M.gguf".to_string(), 4_000_000_000u64),
            ("model-Q8_0.gguf".to_string(), 8_000_000_000u64),
        ];
        // Budget ~3.7GB → Q2_K fits
        let result = LlamaCppProvider::select_best_gguf(&files, 3.7);
        assert!(result.is_some());
        let (name, _) = result.unwrap();
        assert!(
            name.contains("Q2_K"),
            "should select Q2_K for 3.7GB budget, got: {}",
            name
        );
    }

    #[test]
    fn test_select_best_gguf_prefers_iq4_xs_over_3bit_and_2bit() {
        // File sizes from unsloth/Qwen3-14B-GGUF. At a 7.7 GiB budget Q4_K_S
        // (7.98 GiB) does not fit, IQ4_XS (7.58 GiB) does: the 4-bit i-quant
        // should win over the 3- and 2-bit k-quants that also fit.
        let gib = |g: f64| (g * 1024.0 * 1024.0 * 1024.0) as u64;
        let files = vec![
            ("Qwen3-14B-Q2_K.gguf".to_string(), gib(5.36)),
            ("Qwen3-14B-Q3_K_S.gguf".to_string(), gib(6.20)),
            ("Qwen3-14B-Q3_K_M.gguf".to_string(), gib(6.82)),
            ("Qwen3-14B-IQ4_XS.gguf".to_string(), gib(7.58)),
            ("Qwen3-14B-Q4_K_S.gguf".to_string(), gib(7.98)),
            ("Qwen3-14B-Q4_K_M.gguf".to_string(), gib(8.38)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 7.7).unwrap();
        assert_eq!(name, "Qwen3-14B-IQ4_XS.gguf");

        // IQ3_M (~3.7 bpw) sits between Q3_K_M and Q3_K_S.
        let files = vec![
            ("model-Q2_K.gguf".to_string(), gib(5.0)),
            ("model-Q3_K_S.gguf".to_string(), gib(6.0)),
            ("model-IQ3_M.gguf".to_string(), gib(6.4)),
            ("model-Q3_K_M.gguf".to_string(), gib(6.8)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 6.5).unwrap();
        assert_eq!(name, "model-IQ3_M.gguf");
    }

    #[test]
    fn test_select_best_gguf_prefers_large_variants_that_fit() {
        let gib = |g: f64| (g * 1024.0 * 1024.0 * 1024.0) as u64;
        // A Q5_K_L that fits beats the smaller Q5_K_M.
        let files = vec![
            ("model-Q4_K_M.gguf".to_string(), gib(4.7)),
            ("model-Q5_K_M.gguf".to_string(), gib(5.4)),
            ("model-Q5_K_L.gguf".to_string(), gib(5.7)),
            ("model-Q6_K.gguf".to_string(), gib(6.3)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 6.0).unwrap();
        assert_eq!(name, "model-Q5_K_L.gguf");

        // Q3_K_L used to be passed over for Q3_K_M (and IQ4_NL for Q3 quants).
        let files = vec![
            ("model-Q2_K.gguf".to_string(), gib(3.0)),
            ("model-Q3_K_M.gguf".to_string(), gib(3.8)),
            ("model-Q3_K_L.gguf".to_string(), gib(4.1)),
            ("model-Q4_K_M.gguf".to_string(), gib(4.7)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 4.2).unwrap();
        assert_eq!(name, "model-Q3_K_L.gguf");
        let files = vec![
            ("model-Q3_K_M.gguf".to_string(), gib(3.8)),
            ("model-IQ4_NL.gguf".to_string(), gib(4.4)),
            ("model-Q4_K_M.gguf".to_string(), gib(4.7)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 4.5).unwrap();
        assert_eq!(name, "model-IQ4_NL.gguf");

        // Q6_K_L wins over Q6_K whatever order the repo lists them in.
        let files = vec![
            ("model-Q6_K.gguf".to_string(), gib(6.3)),
            ("model-Q6_K_L.gguf".to_string(), gib(6.6)),
        ];
        let (name, _) = LlamaCppProvider::select_best_gguf(&files, 7.0).unwrap();
        assert_eq!(name, "model-Q6_K_L.gguf");
    }

    #[test]
    fn test_select_gguf_for_quant_matches_the_fit_quant() {
        // Part of the unsloth/Qwen3-14B-GGUF listing. A 12 GB GPU fit rates
        // this model at Q5_K_M, which is the file the download should fetch.
        let gib = |g: f64| (g * 1024.0 * 1024.0 * 1024.0) as u64;
        let files = vec![
            ("Qwen3-14B-BF16.gguf".to_string(), gib(27.51)),
            ("Qwen3-14B-Q2_K_L.gguf".to_string(), gib(5.53)),
            ("Qwen3-14B-Q2_K.gguf".to_string(), gib(5.36)),
            ("Qwen3-14B-Q4_K_M.gguf".to_string(), gib(8.38)),
            ("Qwen3-14B-Q5_K_M.gguf".to_string(), gib(9.79)),
            ("Qwen3-14B-Q6_K.gguf".to_string(), gib(11.29)),
            ("Qwen3-14B-Q8_0.gguf".to_string(), gib(14.62)),
            ("Qwen3-14B-UD-Q4_K_XL.gguf".to_string(), gib(8.53)),
        ];
        let pick = |q: &str| LlamaCppProvider::select_gguf_for_quant(&files, q).map(|(f, _)| f);
        assert_eq!(pick("Q5_K_M").as_deref(), Some("Qwen3-14B-Q5_K_M.gguf"));
        assert_eq!(pick("q4_k_m").as_deref(), Some("Qwen3-14B-Q4_K_M.gguf"));
        // `Q2_K` must not pick the `Q2_K_L` listed before it.
        assert_eq!(pick("Q2_K").as_deref(), Some("Qwen3-14B-Q2_K.gguf"));
        // `F16` is not `BF16`, and labels the repo lacks give no match.
        assert_eq!(pick("F16"), None);
        assert_eq!(pick("Q3_K_M"), None);
        assert_eq!(pick("mlx-4bit"), None);
        assert_eq!(pick(""), None);

        // Projectors are skipped and a shard set comes back as its first
        // shard with the total size.
        let files = vec![
            ("mmproj-Q8_0.gguf".to_string(), gib(0.6)),
            ("Q8_0/model-Q8_0-00002-of-00002.gguf".to_string(), gib(3.0)),
            ("Q8_0/model-Q8_0-00001-of-00002.gguf".to_string(), gib(4.0)),
        ];
        assert_eq!(
            LlamaCppProvider::select_gguf_for_quant(&files, "Q8_0"),
            Some((
                "Q8_0/model-Q8_0-00001-of-00002.gguf".to_string(),
                gib(3.0) + gib(4.0)
            ))
        );
    }

    #[test]
    fn test_select_best_gguf_nothing_fits() {
        let files = vec![("model-Q2_K.gguf".to_string(), 8_000_000_000u64)];
        let result = LlamaCppProvider::select_best_gguf(&files, 1.0);
        assert!(result.is_none());
    }

    #[test]
    fn test_select_smallest_gguf_compares_total_sizes() {
        let files = vec![
            ("model-Q5_K_M-00001-of-00002.gguf".to_string(), 40),
            ("model-Q5_K_M-00002-of-00002.gguf".to_string(), 2),
            ("model-Q4_K_M.gguf".to_string(), 35),
        ];
        assert_eq!(
            LlamaCppProvider::select_smallest_gguf(&files),
            Some(files[2].clone())
        );
    }

    #[test]
    fn test_select_smallest_gguf_returns_first_shard_and_total() {
        let files = vec![
            ("model-Q8_0.gguf".to_string(), 60),
            ("model-Q5_K_M-00002-of-00002.gguf".to_string(), 2),
            ("model-Q5_K_M-00001-of-00002.gguf".to_string(), 40),
        ];
        assert_eq!(
            LlamaCppProvider::select_smallest_gguf(&files),
            Some((files[2].0.clone(), 42))
        );
    }

    #[test]
    fn test_select_smallest_gguf_skips_projectors_and_unknown_sizes() {
        let files = vec![
            ("mmproj-F16.gguf".to_string(), 1),
            ("model-F16.gguf".to_string(), 0),
            ("model-Q4_K_M.gguf".to_string(), 35),
        ];
        assert_eq!(
            LlamaCppProvider::select_smallest_gguf(&files),
            Some(files[2].clone())
        );
        assert!(LlamaCppProvider::select_smallest_gguf(&files[..2]).is_none());
        assert!(LlamaCppProvider::select_smallest_gguf(&files[..1]).is_none());
    }

    #[test]
    fn test_select_best_gguf_prefers_shard_group_over_lower_quant() {
        // A complete Q4_K_M shard set should beat a non-shard Q2_K when both
        // fit in the budget (Q4 > Q2 in the preference order).
        let files = vec![
            (
                "model-Q4_K_M-00001-of-00003.gguf".to_string(),
                4_000_000_000u64,
            ),
            (
                "model-Q4_K_M-00002-of-00003.gguf".to_string(),
                4_000_000_000u64,
            ),
            (
                "model-Q4_K_M-00003-of-00003.gguf".to_string(),
                4_000_000_000u64,
            ),
            ("model-Q2_K.gguf".to_string(), 2_000_000_000u64),
        ];
        let (name, size) = LlamaCppProvider::select_best_gguf(&files, 16.0).unwrap();
        assert!(name.contains("Q4_K_M-00001-of-00003"), "got: {}", name);
        assert_eq!(size, 12_000_000_000u64);
    }

    #[test]
    fn test_select_best_gguf_empty_list() {
        let result = LlamaCppProvider::select_best_gguf(&[], 10.0);
        assert!(result.is_none());
    }

    // ── parse_shard_info smoke checks ────────────────────────────────

    #[test]
    fn test_parse_shard_info_smoke() {
        assert!(parse_shard_info("model-00001-of-00003.gguf").is_some());
        assert!(parse_shard_info("model-Q4_K_M.gguf").is_none());
        assert!(parse_shard_info("model.gguf").is_none());
    }

    // ── parse_shard_info ─────────────────────────────────────────────

    #[test]
    fn test_parse_shard_info_basic() {
        assert_eq!(
            parse_shard_info("Qwen3-Coder-Next-Q5_K_M-00001-of-00003.gguf"),
            Some((1, 3))
        );
        assert_eq!(
            parse_shard_info("Q5_K_M/Qwen3-Coder-Next-Q5_K_M-00003-of-00003.gguf"),
            Some((3, 3))
        );
    }

    #[test]
    fn test_parse_shard_info_rejects_non_shards() {
        assert_eq!(parse_shard_info("model.gguf"), None);
        assert_eq!(parse_shard_info("model-Q4_K_M.gguf"), None);
        // "of" without trailing digits
        assert_eq!(parse_shard_info("model-of-tea.gguf"), None);
        // wrong extension
        assert_eq!(parse_shard_info("model-00001-of-00003.bin"), None);
        // index out of range
        assert_eq!(parse_shard_info("model-00004-of-00003.gguf"), None);
        // index zero
        assert_eq!(parse_shard_info("model-00000-of-00003.gguf"), None);
    }

    // ── collect_shard_set ────────────────────────────────────────────

    #[test]
    fn test_collect_shard_set_returns_all_shards_sorted() {
        let files = vec![
            (
                "Q5_K_M/Qwen3-Coder-Next-Q5_K_M-00002-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/Qwen3-Coder-Next-Q5_K_M-00001-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/Qwen3-Coder-Next-Q5_K_M-00003-of-00003.gguf".to_string(),
                2_500_000_000u64,
            ),
            // Unrelated file in the same listing
            (
                "Q4_K_M/Qwen3-Coder-Next-Q4_K_M.gguf".to_string(),
                4_000_000_000u64,
            ),
        ];
        let shards =
            collect_shard_set(&files, "Q5_K_M/Qwen3-Coder-Next-Q5_K_M-00001-of-00003.gguf")
                .expect("should detect shard set");
        assert_eq!(shards.len(), 3);
        assert!(shards[0].0.contains("00001-of-00003"));
        assert!(shards[1].0.contains("00002-of-00003"));
        assert!(shards[2].0.contains("00003-of-00003"));
    }

    #[test]
    fn test_collect_shard_set_returns_none_for_non_shard() {
        let files = vec![("model-Q4_K_M.gguf".to_string(), 4_000_000_000u64)];
        assert!(collect_shard_set(&files, "model-Q4_K_M.gguf").is_none());
    }

    #[test]
    fn test_collect_shard_set_does_not_mix_groups() {
        // Two distinct shard groups in the same repo (different quants).
        let files = vec![
            ("Q4_K_M/m-Q4_K_M-00001-of-00002.gguf".to_string(), 1_000),
            ("Q4_K_M/m-Q4_K_M-00002-of-00002.gguf".to_string(), 1_000),
            ("Q5_K_M/m-Q5_K_M-00001-of-00003.gguf".to_string(), 2_000),
            ("Q5_K_M/m-Q5_K_M-00002-of-00003.gguf".to_string(), 2_000),
            ("Q5_K_M/m-Q5_K_M-00003-of-00003.gguf".to_string(), 2_000),
        ];
        let q4 = collect_shard_set(&files, "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf").unwrap();
        assert_eq!(q4.len(), 2);
        let q5 = collect_shard_set(&files, "Q5_K_M/m-Q5_K_M-00002-of-00003.gguf").unwrap();
        assert_eq!(q5.len(), 3);
    }

    #[test]
    fn test_collect_shard_set_skips_groups_that_extend_its_prefix() {
        // An untagged shard set next to a tagged one with the same part count:
        // `m-Q8_0-…` starts with `m-` and ends with `-of-00002.gguf`, but it is
        // a different group and must not be pulled into the `m-` set.
        let files = vec![
            ("m-00001-of-00002.gguf".to_string(), 10_000),
            ("m-00002-of-00002.gguf".to_string(), 10_000),
            ("m-Q8_0-00001-of-00002.gguf".to_string(), 5_000),
            ("m-Q8_0-00002-of-00002.gguf".to_string(), 5_000),
        ];
        let plain = collect_shard_set(&files, "m-00001-of-00002.gguf").unwrap();
        let names: Vec<&str> = plain.iter().map(|(f, _)| f.as_str()).collect();
        assert_eq!(names, ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]);

        let q8 = collect_shard_set(&files, "m-Q8_0-00001-of-00002.gguf").unwrap();
        assert_eq!(q8.len(), 2);

        // Each group is one candidate with its own summed size.
        let mut candidates = build_gguf_candidates(&files);
        candidates.sort();
        assert_eq!(
            candidates,
            [
                ("m-00001-of-00002.gguf".to_string(), 20_000),
                ("m-Q8_0-00001-of-00002.gguf".to_string(), 10_000),
            ]
        );
    }

    // ── select_best_gguf shard awareness ─────────────────────────────

    #[test]
    fn test_select_best_gguf_picks_shard_group() {
        // Repo only has a Q5_K_M shard set; it should be selected (and the
        // returned size should be the sum of all shards).
        let files = vec![
            (
                "Q5_K_M/m-Q5_K_M-00001-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/m-Q5_K_M-00002-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/m-Q5_K_M-00003-of-00003.gguf".to_string(),
                2_000_000_000u64,
            ),
        ];
        let (path, size) = LlamaCppProvider::select_best_gguf(&files, 16.0)
            .expect("shard group should be selectable");
        assert!(path.contains("00001-of-00003"), "got: {}", path);
        assert_eq!(size, 8_000_000_000u64);
    }

    #[test]
    fn test_select_best_gguf_shard_group_respects_budget() {
        let files = vec![
            (
                "Q5_K_M/m-Q5_K_M-00001-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/m-Q5_K_M-00002-of-00003.gguf".to_string(),
                3_000_000_000u64,
            ),
            (
                "Q5_K_M/m-Q5_K_M-00003-of-00003.gguf".to_string(),
                2_000_000_000u64,
            ),
            ("Q2_K/m-Q2_K.gguf".to_string(), 1_500_000_000u64),
        ];
        // 4GB budget: shard group (8GB) doesn't fit, Q2_K does.
        let (path, _) = LlamaCppProvider::select_best_gguf(&files, 4.0).unwrap();
        assert!(path.contains("Q2_K") && !path.contains("-of-"));
    }

    #[test]
    fn test_llamacpp_delete_model_removes_whole_shard_set_or_single_file() {
        let tree = TempTree::new("llamacpp-delete");
        tree.touch("m-00001-of-00002.gguf");
        tree.touch("m-00002-of-00002.gguf");
        tree.touch("single-Q4_K_M.gguf");
        let mut provider = LlamaCppProvider::new();
        provider.set_models_dir(tree.path().to_path_buf());
        provider.delete_model("m-00001-of-00002").expect("delete");
        provider.delete_model("single-q4_k_m").expect("delete");
        assert!(provider.list_gguf_files().is_empty());
        assert_eq!(
            provider.delete_model("missing").unwrap_err(),
            "Model file not found for 'missing'"
        );
    }

    #[test]
    fn test_llamacpp_delete_model_by_path_only_touches_the_recorded_file() {
        let tree = TempTree::new("llamacpp-delete-by-path");
        tree.touch("model-Q4_K_M.gguf");
        tree.touch("sub/model-Q4_K_M.gguf");
        let mut provider = LlamaCppProvider::new();
        provider.set_models_dir(tree.path().to_path_buf());
        let recorded = tree.path().join("model-Q4_K_M.gguf");

        provider.delete_model_by_path(&recorded).expect("delete");
        assert!(!recorded.exists());
        assert!(
            tree.path().join("sub/model-Q4_K_M.gguf").exists(),
            "the same-named copy in a subfolder is left alone"
        );
        // Once the recorded file is gone, a same-named copy elsewhere must
        // not be deleted in its place.
        assert_eq!(
            provider.delete_model_by_path(&recorded).unwrap_err(),
            format!("Model file not found for '{}'", recorded.display())
        );
        assert!(tree.path().join("sub/model-Q4_K_M.gguf").exists());
    }

    #[test]
    fn test_llamacpp_delete_model_by_path_removes_sibling_shards_only() {
        let tree = TempTree::new("llamacpp-delete-by-path-shards");
        tree.touch("m-00001-of-00002.gguf");
        tree.touch("m-00002-of-00002.gguf");
        tree.touch("sub/m-00001-of-00002.gguf");
        tree.touch("sub/m-00002-of-00002.gguf");
        let mut provider = LlamaCppProvider::new();
        provider.set_models_dir(tree.path().to_path_buf());

        provider
            .delete_model_by_path(&tree.path().join("m-00001-of-00002.gguf"))
            .expect("delete recorded shard");
        assert!(!tree.path().join("m-00001-of-00002.gguf").exists());
        assert!(!tree.path().join("m-00002-of-00002.gguf").exists());
        assert!(tree.path().join("sub/m-00001-of-00002.gguf").exists());
        assert!(tree.path().join("sub/m-00002-of-00002.gguf").exists());
    }

    // ── urlencoding ──────────────────────────────────────────────────

    #[test]
    fn test_urlencoding_ascii() {
        assert_eq!(urlencoding::encode("hello"), "hello");
        assert_eq!(urlencoding::encode("test-model_v1.0"), "test-model_v1.0");
    }

    #[test]
    fn test_urlencoding_special_chars() {
        assert_eq!(urlencoding::encode("hello world"), "hello%20world");
        assert_eq!(urlencoding::encode("a+b"), "a%2Bb");
        assert_eq!(urlencoding::encode("foo/bar"), "foo%2Fbar");
    }

    #[test]
    fn test_urlencoding_empty() {
        assert_eq!(urlencoding::encode(""), "");
    }

    // ── is_model_installed_llamacpp ──────────────────────────────────

    #[test]
    fn test_is_model_installed_llamacpp_exact() {
        let mut installed = HashSet::new();
        installed.insert("llama-3.1-8b-instruct".to_string());
        assert!(is_model_installed_llamacpp(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_is_model_installed_llamacpp_stripped_suffixes() {
        let mut installed = HashSet::new();
        installed.insert("llama-3.1-8b".to_string());
        assert!(is_model_installed_llamacpp(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_strip_gguf_quant_suffix_unsloth_ud_marker() {
        // Unsloth "Dynamic" GGUFs carry a `-ud` marker before the quant; it
        // must be stripped alongside the quant so the stem reduces to the
        // canonical model name.
        assert_eq!(
            strip_gguf_quant_suffix("qwen3.6-35b-a3b-ud-q4_k_m").as_deref(),
            Some("qwen3.6-35b-a3b")
        );
        // Non-Unsloth files are unaffected.
        assert_eq!(
            strip_gguf_quant_suffix("qwen2.5-7b-instruct-q4_k_m").as_deref(),
            Some("qwen2.5-7b-instruct")
        );
    }

    #[test]
    fn test_strip_gguf_quant_suffix_covers_every_k_and_i_variant() {
        // Publishers ship far more variants than Q4_K_M: bartowski `_L`,
        // Unsloth Dynamic `_XL`, and the IQ family's `_NL`/`_XS`/`_XXS`.
        // Every one must reduce to the same base name.
        for stem in [
            "mymodel-q3_k_l",
            "mymodel-q4_k_l",
            "mymodel-q4_k_xl",
            "mymodel-q5_k_xl",
            "mymodel-q6_k_l",
            "mymodel-q8_k_xl",
            "mymodel-iq4_nl",
            "mymodel-iq4_xs",
            "mymodel-iq3_xxs",
            "mymodel-iq2_m",
            // Same set behind the Unsloth `-ud` marker.
            "mymodel-ud-q4_k_xl",
            "mymodel-ud-iq4_nl",
        ] {
            assert_eq!(
                strip_gguf_quant_suffix(stem).as_deref(),
                Some("mymodel"),
                "failed to strip quant from {stem}"
            );
        }
    }

    #[test]
    fn test_strip_gguf_quant_suffix_covers_publisher_file_names() {
        // mradermacher, the publisher of most `gguf_sources` in the catalog,
        // puts a dot before the quant, and `.i1-` in its imatrix repos.
        // `-mxfp4` is the native gpt-oss file.
        for stem in [
            "mymodel.q4_k_s",
            "mymodel.q8_0",
            "mymodel.iq4_xs",
            "mymodel.f16",
            "mymodel.i1-q4_k_m",
            "mymodel.i1-iq3_xxs",
            "mymodel-mxfp4",
        ] {
            assert_eq!(
                strip_gguf_quant_suffix(stem).as_deref(),
                Some("mymodel"),
                "failed to strip quant from {stem}"
            );
        }
        assert!(tag_matches_model(
            "Qwen3-4B-abliterated.i1-Q4_K_M.gguf",
            "mlabonne/Qwen3-4B-abliterated"
        ));
        // A version that only looks like the start of a quant stays.
        assert_eq!(strip_gguf_quant_suffix("mymodel-v1.1"), None);
    }

    #[test]
    fn test_tag_matches_model_unsloth_dynamic_quants() {
        // Community submissions record the on-disk file name verbatim. These
        // three tags from the NVIDIA GB10 set (#872) were silently dropped
        // during lookup because their quants had no matching pattern.
        assert!(tag_matches_model(
            "Step-3.7-Flash-UD-IQ4_NL.gguf",
            "stepfun-ai/Step-3.7-Flash"
        ));
        assert!(tag_matches_model(
            "Qwen-AgentWorld-35B-A3B-UD-Q4_K_XL.gguf",
            "Qwen/Qwen-AgentWorld-35B-A3B"
        ));
        assert!(tag_matches_model(
            "LFM2.5-8B-A1B-UD-Q4_K_XL.gguf",
            "LiquidAI/LFM2.5-8B-A1B"
        ));
    }

    #[test]
    fn test_is_model_installed_llamacpp_unsloth_ud() {
        // `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` on disk yields these set entries
        // (see `installed_models_counted`) and must mark the catalog model as
        // installed despite the embedded `-ud` marker.
        let installed: HashSet<String> = ["qwen3.6-35b-a3b-ud-q4_k_m", "qwen3.6-35b-a3b"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(is_model_installed_llamacpp(
            "Qwen/Qwen3.6-35B-A3B",
            &installed
        ));
    }

    #[test]
    fn test_tag_matches_model_unsloth_ud_gguf() {
        // End-to-end: a llama-server serving an Unsloth UD GGUF reports the
        // file name as the model id; it must match the catalog HF name so the
        // model is benchmarkable (regression: `-ud` broke the exact stem match).
        assert!(tag_matches_model(
            "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
            "Qwen/Qwen3.6-35B-A3B"
        ));
    }

    #[test]
    fn test_strip_mlx_quant_suffix_patterns() {
        // Plain bit-widths.
        assert_eq!(
            strip_mlx_quant_suffix("llama-3.2-1b-instruct-4bit").as_deref(),
            Some("llama-3.2-1b-instruct")
        );
        assert_eq!(
            strip_mlx_quant_suffix("internlm2_5-20b-chat-8bit").as_deref(),
            Some("internlm2_5-20b-chat")
        );
        assert_eq!(
            strip_mlx_quant_suffix("phi-4-2bit").as_deref(),
            Some("phi-4")
        );
        assert_eq!(
            strip_mlx_quant_suffix("gemma-2-2b-it-6bit").as_deref(),
            Some("gemma-2-2b-it")
        );
        // Variant markers after the bit-width, including date-stamped DWQ.
        assert_eq!(
            strip_mlx_quant_suffix("meta-llama-3.1-8b-instruct-4bit-dwq").as_deref(),
            Some("meta-llama-3.1-8b-instruct")
        );
        assert_eq!(
            strip_mlx_quant_suffix("qwen3-8b-4bit-dwq-05082025").as_deref(),
            Some("qwen3-8b")
        );
        // Compound schemes stripped as whole units.
        assert_eq!(
            strip_mlx_quant_suffix("gpt-oss-20b-mxfp4-q4").as_deref(),
            Some("gpt-oss-20b")
        );
        assert_eq!(
            strip_mlx_quant_suffix("mistral-7b-v0.1-fp16").as_deref(),
            Some("mistral-7b-v0.1")
        );
        // #869: odd bit-widths and mxfp4 variant markers.
        assert_eq!(
            strip_mlx_quant_suffix("minimax-m2.1-3bit").as_deref(),
            Some("minimax-m2.1")
        );
        assert_eq!(
            strip_mlx_quant_suffix("glm-5.2-mxfp4").as_deref(),
            Some("glm-5.2")
        );
        assert_eq!(
            strip_mlx_quant_suffix("gpt-oss-20b-mxfp4-q8").as_deref(),
            Some("gpt-oss-20b")
        );
        assert_eq!(
            strip_mlx_quant_suffix("gpt-oss-120b-mxfp4-bf16").as_deref(),
            Some("gpt-oss-120b")
        );
        // #869: trailing -mlx marker stripped once the quant is gone.
        assert_eq!(
            strip_mlx_quant_suffix("qwen3-coder-30b-a3b-instruct-mlx-8bit").as_deref(),
            Some("qwen3-coder-30b-a3b-instruct")
        );
        assert_eq!(
            strip_mlx_quant_suffix("bge-m3-mlx-fp16").as_deref(),
            Some("bge-m3")
        );
        assert_eq!(
            strip_mlx_quant_suffix("bge-m3-mlx").as_deref(),
            Some("bge-m3")
        );
        // Mid-name fragments and bare widths are not suffixes.
        assert_eq!(strip_mlx_quant_suffix("some-4bitish-model"), None);
        assert_eq!(strip_mlx_quant_suffix("4bit"), None);
        assert_eq!(strip_mlx_quant_suffix("-4bit"), None);
    }

    #[test]
    fn test_tag_matches_model_mlx_community_tags() {
        // End-to-end: verbatim `model` tags from the apple-m4-pro MLX
        // community submissions (#853) must resolve to their catalog HF
        // names, exactly like GGUF stems do (#854).
        assert!(tag_matches_model(
            "Llama-3.2-1B-Instruct-4bit",
            "meta-llama/Llama-3.2-1B-Instruct"
        ));
        assert!(tag_matches_model("Qwen3-14B-4bit", "Qwen/Qwen3-14B"));
        assert!(tag_matches_model(
            "gpt-oss-20b-MXFP4-Q4",
            "openai/gpt-oss-20b"
        ));
        // #869: compound mxfp4 markers and the -mlx infix now resolve too.
        assert!(tag_matches_model(
            "gpt-oss-20b-MXFP4-Q8",
            "openai/gpt-oss-20b"
        ));
        assert!(tag_matches_model(
            "Qwen3-Coder-30B-A3B-Instruct-MLX-8bit",
            "Qwen/Qwen3-Coder-30B-A3B-Instruct"
        ));
        // One model's basename must not match another model.
        assert!(!tag_matches_model(
            "Qwen3-8B-4bit",
            "meta-llama/Llama-3.2-1B-Instruct"
        ));
    }

    #[test]
    fn test_is_model_installed_llamacpp_not_installed() {
        let installed = HashSet::new();
        assert!(!is_model_installed_llamacpp(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_is_model_installed_llamacpp_no_family_false_positives() {
        // A single "gemma-3.Q8_0.gguf" on disk yields these stems — it must
        // mark ONLY repos actually named "gemma-3" as installed, not the
        // whole gemma-3 family (regression: substring matching ticked every
        // gemma-3-* model in the table).
        let installed: HashSet<String> = ["gemma-3.q8_0", "gemma-3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(is_model_installed_llamacpp(
            "tiny-random/gemma-3",
            &installed
        ));
        assert!(!is_model_installed_llamacpp(
            "google/gemma-3-27b-it",
            &installed
        ));
        assert!(!is_model_installed_llamacpp(
            "google/gemma-3-4b-it",
            &installed
        ));
        assert!(!is_model_installed_llamacpp(
            "unsloth/gemma-3-270m-it",
            &installed
        ));
    }

    // ── gguf_pull_tag ────────────────────────────────────────────────

    #[test]
    fn test_gguf_pull_tag_known() {
        let tag = gguf_pull_tag("meta-llama/Llama-3.1-8B-Instruct");
        assert!(tag.is_some());
        assert!(tag.unwrap().contains("GGUF"));
    }

    #[test]
    fn test_gguf_pull_tag_unknown() {
        assert!(gguf_pull_tag("totally-unknown/model-xyz").is_none());
    }

    // ── has_ollama_mapping ───────────────────────────────────────────

    #[test]
    fn test_has_ollama_mapping_known() {
        assert!(has_ollama_mapping("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(has_ollama_mapping("Qwen/Qwen2.5-7B-Instruct"));
    }

    #[test]
    fn test_ollama_mappings_gemma4() {
        for (hf_name, tag) in [
            ("google/gemma-4-31B-it", "gemma4:31b"),
            ("google/gemma-4-26B-A4B-it", "gemma4:26b"),
            ("google/gemma-4-12B-it", "gemma4:12b"),
            ("google/gemma-4-E4B-it", "gemma4:e4b"),
            ("google/gemma-4-E2B-it", "gemma4:e2b"),
        ] {
            assert_eq!(hf_name_to_ollama_candidates(hf_name), vec![tag.to_string()]);
        }
        // Base (non-instruct) checkpoints are not what the Ollama tags ship.
        assert!(!has_ollama_mapping("google/gemma-4-31B"));

        // `ollama pull gemma4:31b` (#1024).
        let installed: HashSet<String> = ["gemma4:31b".to_string(), "gemma4".to_string()].into();
        assert!(is_model_installed("google/gemma-4-31B-it", &installed));
        assert!(!is_model_installed("google/gemma-4-26B-A4B-it", &installed));
    }

    #[test]
    fn test_ollama_mappings_sept_2026_catalog_additions() {
        for (hf_name, tag) in [
            ("ibm-granite/granite-4.2-3b", "granite4.2:3b"),
            ("ibm-granite/granite-4.2-8b", "granite4.2:8b"),
            ("ibm-granite/granite-4.2-30b", "granite4.2:30b"),
            (
                "mistralai/Mistral-Medium-3.5-128B",
                "mistral-medium-3.5:128b",
            ),
            (
                "mistralai/Devstral-Small-2-24B-Instruct-2512",
                "devstral-small-2:24b",
            ),
        ] {
            assert_eq!(hf_name_to_ollama_candidates(hf_name), vec![tag.to_string()]);
        }
        // The 2505 Devstral keeps its own tag.
        assert_eq!(
            hf_name_to_ollama_candidates("mistralai/Devstral-Small-2505"),
            vec!["devstral".to_string()]
        );

        // `ollama pull gemma4:12b` (#1024).
        let installed: HashSet<String> = ["gemma4:12b".to_string(), "gemma4".to_string()].into();
        assert!(is_model_installed("google/gemma-4-12B-it", &installed));
        assert!(!is_model_installed("google/gemma-4-31B-it", &installed));
    }

    #[test]
    fn test_has_ollama_mapping_unknown() {
        assert!(!has_ollama_mapping("totally-unknown/model-xyz"));
    }

    // ── ollama_pull_tag ──────────────────────────────────────────────

    #[test]
    fn test_ollama_pull_tag_known() {
        let tag = ollama_pull_tag("meta-llama/Llama-3.1-8B-Instruct");
        assert_eq!(tag, Some("llama3.1:8b".to_string()));
    }

    #[test]
    fn test_ollama_pull_tag_unknown() {
        assert!(ollama_pull_tag("totally-unknown/model-xyz").is_none());
    }

    // ── mlx_pull_tag ─────────────────────────────────────────────────

    #[test]
    fn test_mlx_pull_tag_prefers_4bit() {
        let tag = mlx_pull_tag("meta-llama/Llama-3.1-8B-Instruct");
        assert!(tag.ends_with("-4bit"), "should prefer 4bit, got: {}", tag);
    }

    #[test]
    fn test_mlx_pull_tag_fallback() {
        let tag = mlx_pull_tag("SomeUnknown/Model-7B");
        assert!(!tag.is_empty());
    }

    // ── resolve_mlx_fallback_repo (issue #294) ───────────────────────

    #[test]
    fn test_resolve_mlx_explicit_repo_passes_through_unverified() {
        // An explicit owner/name is trusted as typed — no existence probe.
        let repo = resolve_mlx_fallback_repo("mlx-community/Qwen3-8B-4bit", &|_: &str| {
            panic!("explicit repo ids must not be probed")
        });
        assert_eq!(repo.unwrap(), "mlx-community/Qwen3-8B-4bit");
    }

    #[test]
    fn test_resolve_mlx_fallback_verified_when_repo_exists() {
        let repo = resolve_mlx_fallback_repo("qwen3-8b-4bit", &|r: &str| {
            r == "mlx-community/qwen3-8b-4bit"
        });
        assert_eq!(repo.unwrap(), "mlx-community/qwen3-8b-4bit");
    }

    #[test]
    fn test_resolve_mlx_fallback_errors_when_repo_missing() {
        let err = resolve_mlx_fallback_repo("qwen3-30b-a3b-instruct-2507-4bit", &|_: &str| false)
            .unwrap_err();
        assert!(
            err.contains("mlx-community/qwen3-30b-a3b-instruct-2507-4bit"),
            "error should name the guessed repo, got: {err}"
        );
    }

    #[test]
    fn test_resolve_mlx_fallback_refuses_awq_tag() {
        // The #294 shape: an AWQ repo name with no MLX marker must be
        // refused before any network probe or download starts.
        let err = resolve_mlx_fallback_repo("qwen3-30b-a3b-instruct-2507-awq-4bit", &|_: &str| {
            panic!("prequantized tags must be refused before probing")
        })
        .unwrap_err();
        assert!(err.contains("AWQ/GPTQ"), "got: {err}");
    }

    #[test]
    fn test_resolve_mlx_fallback_allows_awq_named_mlx_conversion() {
        // mlx-community conversions sometimes keep "AWQ" in the name; an MLX
        // marker wins over the prequantized marker (existence still checked).
        let repo = resolve_mlx_fallback_repo("qwen3-8b-awq-mlx-4bit", &|_: &str| true);
        assert_eq!(repo.unwrap(), "mlx-community/qwen3-8b-awq-mlx-4bit");
    }

    #[test]
    fn test_is_likely_prequantized_repo() {
        assert!(is_likely_prequantized_repo(
            "qwen3-30b-a3b-instruct-2507-awq-4bit"
        ));
        assert!(is_likely_prequantized_repo("model-gptq-int4"));
        assert!(is_likely_prequantized_repo("model-autoround-4bit"));
        assert!(!is_likely_prequantized_repo("qwen3-8b-4bit"));
        assert!(!is_likely_prequantized_repo("llama-3.1-8b-instruct"));
    }

    // ── ollama_installed_matches_candidate ────────────────────────────

    #[test]
    fn test_ollama_installed_matches_exact() {
        assert!(ollama_installed_matches_candidate(
            "llama3.1:8b",
            "llama3.1:8b",
            None
        ));
    }

    #[test]
    fn test_ollama_installed_matches_variant_suffix() {
        assert!(ollama_installed_matches_candidate(
            "llama3.1:8b-instruct-q4_K_M",
            "llama3.1:8b",
            None
        ));
    }

    #[test]
    fn test_ollama_installed_no_match() {
        assert!(!ollama_installed_matches_candidate(
            "qwen2.5:7b",
            "llama3.1:8b",
            None
        ));
    }

    // ── size-aware family matching ───────────────────────────────────

    fn deepseek_14b_installed() -> HashSet<String> {
        let mut installed = HashSet::new();
        installed.insert("deepseek-r1:14b".to_string());
        installed
    }

    #[test]
    fn test_ollama_tag_size_parsing() {
        assert_eq!(ollama_tag_size_b("deepseek-r1:14b"), Some(14.0));
        assert_eq!(ollama_tag_size_b("deepseek-r1:1.5b"), Some(1.5));
        assert_eq!(
            ollama_tag_size_b("qwen2.5-coder:7b-instruct-q4_K_M"),
            Some(7.0)
        );
        // No size to read: bare family stem, MoE-style tag, or a plain name.
        assert_eq!(ollama_tag_size_b("glm-4.7-flash"), None);
        assert_eq!(ollama_tag_size_b("mixtral:8x7b"), None);
        assert_eq!(ollama_tag_size_b("deepseek-r1:latest"), None);
    }

    #[test]
    fn test_sized_family_tag_does_not_mark_much_larger_model_installed() {
        // `deepseek-r1` is the mapped tag for the 684B original *and* the
        // family prefix of the 14B distill. Having the distill must not claim
        // the 397 GB model is on disk.
        let installed = deepseek_14b_installed();
        assert!(!is_model_installed_sized(
            "deepseek-ai/DeepSeek-R1",
            Some(684.5),
            &installed
        ));
        assert!(!is_model_installed_sized(
            "deepseek-ai/DeepSeek-R1-0528",
            Some(684.5),
            &installed
        ));
    }

    #[test]
    fn test_sized_family_tag_still_matches_the_model_it_belongs_to() {
        let installed = deepseek_14b_installed();
        // The distill maps to `deepseek-r1:14b` outright.
        assert!(is_model_installed_sized(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            Some(14.8),
            &installed
        ));
        // And the real 684B model is matched by a tag of its own size.
        let mut big = HashSet::new();
        big.insert("deepseek-r1:671b".to_string());
        assert!(is_model_installed_sized(
            "deepseek-ai/DeepSeek-R1",
            Some(684.5),
            &big
        ));
    }

    #[test]
    fn test_size_rounding_in_tags_still_matches() {
        // Ollama tags round: phi4:14b is a 14.7B model, qwq:32b is 32.8B.
        let mut installed = HashSet::new();
        installed.insert("phi4:14b".to_string());
        installed.insert("qwq:32b".to_string());
        assert!(is_model_installed_sized(
            "microsoft/phi-4",
            Some(14.7),
            &installed
        ));
        assert!(is_model_installed_sized(
            "Qwen/QwQ-32B",
            Some(32.8),
            &installed
        ));
    }

    #[test]
    fn test_unknown_catalog_size_stays_permissive() {
        // With no parameter count recorded there is nothing to compare, so
        // behaviour must be exactly what it was before the size check.
        let installed = deepseek_14b_installed();
        assert!(is_model_installed_sized(
            "deepseek-ai/DeepSeek-R1",
            None,
            &installed
        ));
        assert!(is_model_installed("deepseek-ai/DeepSeek-R1", &installed));
    }

    // ── recursive gguf scan / LM Studio models directory ─────────────

    /// Minimal scratch directory that removes itself. Avoids a `tempfile`
    /// dev-dependency for the handful of tests that need a real tree.
    struct TempTree(PathBuf);

    impl TempTree {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "llmfit-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::SeqCst)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp tree");
            Self(dir)
        }

        fn touch(&self, rel: &str) {
            let path = self.0.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create parents");
            }
            std::fs::write(&path, b"").expect("write file");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn names_of(paths: &[PathBuf]) -> Vec<String> {
        let mut names: Vec<String> = paths
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn test_mlx_cache_scan_requires_snapshot_weights() {
        let tree = TempTree::new("mlx-cache");
        for relative in [
            "models--mlx-community--RefsOnly-4bit/refs/main",
            "models--mlx-community--ReadmeOnly-4bit/snapshots/revision/README.md",
            "models--mlx-community--ConfigOnly-4bit/snapshots/revision/config.json",
            "models--mlx-community--EmptyWeights-4bit/snapshots/revision/model.safetensors",
            "models--mlx-community--Incomplete-4bit/snapshots/revision/model.safetensors.incomplete",
            "models--mlx-community--BlobsOnly-4bit/blobs/model.safetensors",
        ] {
            tree.touch(relative);
        }
        for relative in [
            "models--mlx-community--Qwen3.8-27B-4bit/snapshots/revision/model-00001-of-00002.safetensors",
            "models--other--Legacy-MLX/snapshots/revision/weights.npz",
            "models--other--Standard-7B/snapshots/revision/model.safetensors",
            "models--mlx-community--Model-GGUF/snapshots/revision/model.safetensors",
            "models--mlx-community--BlobsOnly-4bit/blobs/model.safetensors",
        ] {
            tree.touch(relative);
            std::fs::write(tree.path().join(relative), b"weights").expect("write weights");
        }

        let installed = scan_hf_cache_for_mlx_in(&[tree.path().to_path_buf()]);
        assert_eq!(
            installed,
            HashSet::from([
                "mlx-community/qwen3.8-27b-4bit".to_string(),
                "qwen3.8-27b-4bit".to_string(),
                "other/legacy-mlx".to_string(),
                "legacy-mlx".to_string(),
            ])
        );
        assert!(is_model_installed_mlx("Qwen/Qwen3.8-27B", &installed));
        assert!(!is_model_installed_mlx(
            "Chungulus/Qwen3.8-27B-MLX-8bit-Group32",
            &installed
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_mlx_cache_scan_resolves_weight_symlinks() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new("mlx-cache-symlinks");
        for model in ["Present", "Missing"] {
            let repo = tree
                .path()
                .join(format!("models--mlx-community--{model}-4bit"));
            std::fs::create_dir_all(repo.join("snapshots/revision")).expect("create snapshot");
            std::fs::create_dir_all(repo.join("blobs")).expect("create blobs");
            if model == "Present" {
                std::fs::write(repo.join("blobs/hash"), b"weights").expect("write blob");
            }
            symlink(
                "../../blobs/hash",
                repo.join("snapshots/revision/model.safetensors"),
            )
            .expect("link weights");
        }

        let installed = scan_hf_cache_for_mlx_in(&[tree.path().to_path_buf()]);
        assert!(installed.contains("mlx-community/present-4bit"));
        assert!(!installed.contains("mlx-community/missing-4bit"));
    }

    #[test]
    fn test_collect_gguf_files_descends_and_caps_depth() {
        let tree = TempTree::new("scan");
        tree.touch("root.gguf");
        tree.touch("publisher/mid.gguf");
        tree.touch("publisher/repo/leaf.gguf");
        tree.touch("publisher/repo/notes.txt");
        // One level past the cap.
        tree.touch("publisher/repo/nested/toodeep.gguf");

        let found = names_of(&collect_gguf_files(tree.path(), GGUF_SCAN_MAX_DEPTH));
        assert_eq!(found, vec!["leaf.gguf", "mid.gguf", "root.gguf"]);
    }

    #[test]
    fn test_collect_gguf_files_flat_when_depth_is_one() {
        let tree = TempTree::new("flat");
        tree.touch("root.gguf");
        tree.touch("publisher/mid.gguf");

        assert_eq!(
            names_of(&collect_gguf_files(tree.path(), 1)),
            vec!["root.gguf"]
        );
        assert!(collect_gguf_files(tree.path(), 0).is_empty());
    }

    #[test]
    fn test_collect_gguf_files_missing_root_is_empty() {
        let missing = std::env::temp_dir().join("llmfit-does-not-exist-9f3c1a");
        assert!(collect_gguf_files(&missing, GGUF_SCAN_MAX_DEPTH).is_empty());
    }

    #[cfg(unix)]
    fn symlink_file(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(target, link)
    }

    #[cfg(windows)]
    fn symlink_file(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_file(target, link)
    }

    #[test]
    fn test_collect_gguf_files_follows_symlinked_models() {
        // `DirEntry::file_type` describes the link rather than its target, so
        // a type check that does not resolve silently drops symlinked models.
        // Creating a symlink needs elevation on Windows, so skip there when
        // it is not permitted rather than failing the run.
        // The target sits outside the scanned tree, so the link is the only
        // way in and there is no alias for the dedupe pass to collapse.
        let store = TempTree::new("symlink-store");
        store.touch("real-model.gguf");

        let tree = TempTree::new("symlink");
        tree.touch("plain-model.gguf");
        let link = tree.path().join("linked-model.gguf");
        if symlink_file(&store.path().join("real-model.gguf"), &link).is_err() {
            return;
        }

        let found = names_of(&collect_gguf_files(tree.path(), GGUF_SCAN_MAX_DEPTH));
        assert_eq!(found, vec!["linked-model.gguf", "plain-model.gguf"]);
    }

    #[cfg(unix)]
    fn symlink_dir(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(target, link)
    }

    #[cfg(windows)]
    fn symlink_dir(target: &Path, link: &Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_dir(target, link)
    }

    #[test]
    fn test_collect_gguf_files_does_not_follow_directory_symlinks() {
        // A directory symlink can point anywhere, including outside the tree
        // being scanned. Following one would pull unrelated files into
        // installed detection and put them in front of callers that act on
        // the returned paths.
        let outside = TempTree::new("outside");
        outside.touch("secret-model.gguf");

        let tree = TempTree::new("escape");
        tree.touch("inside.gguf");
        if symlink_dir(outside.path(), &tree.path().join("escape-hatch")).is_err() {
            return;
        }

        let found = names_of(&collect_gguf_files(tree.path(), GGUF_SCAN_MAX_DEPTH));
        assert_eq!(found, vec!["inside.gguf"]);
    }

    #[test]
    fn test_collect_gguf_files_collapses_symlink_aliases() {
        // A symlink beside the file it points at is one model, not two.
        let tree = TempTree::new("alias");
        tree.touch("real-model.gguf");
        if symlink_file(
            &tree.path().join("real-model.gguf"),
            &tree.path().join("alias-model.gguf"),
        )
        .is_err()
        {
            return;
        }

        let found = collect_gguf_files(tree.path(), GGUF_SCAN_MAX_DEPTH);
        assert_eq!(found.len(), 1, "expected one model, got {found:?}");
        assert_eq!(names_of(&found), vec!["real-model.gguf"]);
    }

    #[test]
    fn test_dedupe_prefers_target_even_when_alias_is_seen_first() {
        // Under a symlinked root neither path equals its canonical form, so a
        // tie-break based on path equality silently never fires and the
        // survivor comes down to directory order. `dedupe_by_target` is called
        // directly with the alias first so the ordering is not left to the
        // filesystem: whichever order they arrive in, the real file must win,
        // because callers look models up by stem.
        let store = TempTree::new("realroot");
        store.touch("model.gguf");
        if symlink_file(
            &store.path().join("model.gguf"),
            &store.path().join("alias.gguf"),
        )
        .is_err()
        {
            return;
        }

        let links = TempTree::new("linkroot");
        let root_link = links.path().join("root");
        if symlink_dir(store.path(), &root_link).is_err() {
            return;
        }

        let alias_first = vec![root_link.join("alias.gguf"), root_link.join("model.gguf")];
        let kept = dedupe_by_target(alias_first);
        assert_eq!(kept.len(), 1, "expected one model, got {kept:?}");
        assert_eq!(names_of(&kept), vec!["model.gguf"]);

        let target_first = vec![root_link.join("model.gguf"), root_link.join("alias.gguf")];
        assert_eq!(
            names_of(&dedupe_by_target(target_first)),
            vec!["model.gguf"]
        );
    }

    #[test]
    fn test_lmstudio_models_dir_layout() {
        let home = PathBuf::from("/home/someone");
        assert_eq!(
            lmstudio_models_dir_for(Some(&home)),
            Some(home.join(".lmstudio").join("models"))
        );
        assert_eq!(lmstudio_models_dir_for(None), None);
    }

    fn lmstudio_tree() -> TempTree {
        let tree = TempTree::new("lms");
        tree.touch(
            "lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        );
        tree.touch("lmstudio-community/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q8_0.gguf");
        tree.touch("lmstudio-community/gemma-4-12B-it-GGUF/mmproj-gemma-4-12B-it-BF16.gguf");
        tree
    }

    #[test]
    fn test_scan_lmstudio_models_dir_names_and_projector_handling() {
        let tree = lmstudio_tree();
        let (set, count) = scan_lmstudio_models_dir_at(Some(tree.path()));

        // Two models, not three: the mmproj file is a projector, not a model.
        assert_eq!(count, 2);
        assert!(set.contains("lmstudio-community/meta-llama-3.1-8b-instruct-gguf"));
        assert!(set.contains("meta-llama-3.1-8b-instruct"));
        assert!(set.contains("gemma-4-12b-it"));
        assert!(!set.iter().any(|n| n.starts_with("mmproj-")));
    }

    #[test]
    fn test_lmstudio_disk_match_is_exact_not_substring() {
        let tree = lmstudio_tree();
        let (set, _) = scan_lmstudio_models_dir_at(Some(tree.path()));

        assert!(is_model_installed_lmstudio_disk(
            "unsloth/Meta-Llama-3.1-8B-Instruct",
            &set
        ));
        assert!(is_model_installed_lmstudio_disk(
            "google/gemma-4-12B-it",
            &set
        ));

        // A catalog entry literally named "llama" is a substring of
        // "meta-llama-3.1-8b-instruct". Equality is what keeps it out.
        assert!(!is_model_installed_lmstudio_disk(
            "Resilient-Coders/llama",
            &set
        ));
        // The base model is a different model from the Instruct one.
        assert!(!is_model_installed_lmstudio_disk(
            "meta-llama/Llama-3.1-8B",
            &set
        ));
    }

    #[test]
    fn test_lmstudio_disk_base_model_does_not_claim_variants() {
        // Only the base model is on disk. The `-it`, `-instruct` and `-chat`
        // entries are distinct catalog models and must stay uninstalled.
        let tree = TempTree::new("variant");
        tree.touch("unsloth/gemma-4-12b-GGUF/gemma-4-12b-Q8_0.gguf");
        let (set, _) = scan_lmstudio_models_dir_at(Some(tree.path()));

        assert!(is_model_installed_lmstudio_disk(
            "unsloth/gemma-4-12b",
            &set
        ));
        assert!(!is_model_installed_lmstudio_disk(
            "google/gemma-4-12B-it",
            &set
        ));
        assert!(!is_model_installed_lmstudio_disk(
            "google/gemma-4-12B-instruct",
            &set
        ));
        assert!(!is_model_installed_lmstudio_disk(
            "google/gemma-4-12B-chat",
            &set
        ));
    }

    #[test]
    fn test_collect_gguf_files_ignores_directories_named_like_models() {
        // A directory called `something.gguf` is not a model, and whatever is
        // inside it still needs scanning.
        let tree = TempTree::new("ggufdir");
        tree.touch("decoy.gguf/real.gguf");

        let found = collect_gguf_files(tree.path(), GGUF_SCAN_MAX_DEPTH);
        assert_eq!(names_of(&found), vec!["real.gguf"]);
        assert!(found.iter().all(|p| p.is_file()));
    }

    #[test]
    fn test_scan_lmstudio_models_dir_without_home_is_empty() {
        let (set, count) = scan_lmstudio_models_dir_at(None);
        assert!(set.is_empty());
        assert_eq!(count, 0);
    }

    // ── parse_repo_gguf_entries ──────────────────────────────────────

    #[test]
    fn test_parse_repo_gguf_entries_valid() {
        let entries = vec![
            serde_json::json!({"path": "model-Q4_K_M.gguf", "size": 4_000_000_000u64}),
            serde_json::json!({"path": "model-Q8_0.gguf", "size": 8_000_000_000u64}),
        ];
        let files = parse_repo_gguf_entries(entries);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].0, "model-Q4_K_M.gguf");
        assert_eq!(files[1].0, "model-Q8_0.gguf");
    }

    #[test]
    fn test_parse_repo_gguf_entries_missing_size_defaults_to_zero() {
        let entries = vec![serde_json::json!({"path": "model.gguf"})];
        let files = parse_repo_gguf_entries(entries);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].1, 0);
    }

    #[test]
    fn test_parse_repo_gguf_entries_skips_non_gguf() {
        let entries = vec![
            serde_json::json!({"path": "README.md", "size": 1000u64}),
            serde_json::json!({"path": "config.json", "size": 500u64}),
            serde_json::json!({"path": "model.gguf", "size": 4_000_000_000u64}),
        ];
        let files = parse_repo_gguf_entries(entries);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].0, "model.gguf");
    }

    // ── hf_name_to_mlx_candidates edge cases ─────────────────────────

    #[test]
    fn test_hf_name_to_mlx_candidates_bare_model_name() {
        let candidates = hf_name_to_mlx_candidates("Phi-4");
        assert!(candidates.iter().any(|c| c.contains("phi-4")));
        assert!(candidates.iter().any(|c| c.ends_with("-4bit")));
    }

    #[test]
    fn test_hf_name_to_mlx_candidates_no_duplicates() {
        let candidates = hf_name_to_mlx_candidates("meta-llama/Llama-3.1-8B-Instruct");
        let unique: HashSet<_> = candidates.iter().collect();
        assert_eq!(
            unique.len(),
            candidates.len(),
            "candidates should have no duplicates: {:?}",
            candidates
        );
    }

    // ── hf_name_to_ollama_candidates edge cases ──────────────────────

    #[test]
    fn test_hf_name_to_ollama_candidates_unknown_generates_fallback() {
        // Models without an explicit mapping should still generate
        // heuristic candidates so installed detection has something to match.
        let candidates = hf_name_to_ollama_candidates("totally-unknown/model-xyz");
        assert!(
            !candidates.is_empty(),
            "fallback candidate generation should produce at least one entry"
        );
        // All candidates should be lowercased
        for c in &candidates {
            assert_eq!(c, &c.to_lowercase(), "candidate should be lowercase: {c}");
        }
    }

    #[test]
    fn test_hf_name_to_ollama_candidates_multiple_models() {
        // Test a variety of known models
        assert!(!hf_name_to_ollama_candidates("meta-llama/Llama-3.1-8B-Instruct").is_empty());
        assert!(!hf_name_to_ollama_candidates("Qwen/Qwen2.5-Coder-7B-Instruct").is_empty());
        assert!(!hf_name_to_ollama_candidates("google/gemma-2-9b-it").is_empty());
    }

    // ── split_name_and_size ───────────────────────────────────────

    #[test]
    fn test_split_name_and_size_basic() {
        assert_eq!(
            split_name_and_size("qwen2.5-coder-14b"),
            Some(("qwen2.5-coder", "14b"))
        );
    }

    #[test]
    fn test_split_name_and_size_moe() {
        assert_eq!(
            split_name_and_size("qwen3-coder-30b-a3b"),
            Some(("qwen3-coder", "30b-a3b"))
        );
    }

    #[test]
    fn test_split_name_and_size_no_size() {
        // "phi-4" has no "b" suffix — "4" is not a size tag
        assert_eq!(split_name_and_size("phi-4"), None);
    }

    #[test]
    fn test_split_name_and_size_deepseek() {
        assert_eq!(
            split_name_and_size("deepseek-r1-distill-qwen-32b"),
            Some(("deepseek-r1-distill-qwen", "32b"))
        );
    }

    #[test]
    fn test_split_name_and_size_fractional() {
        assert_eq!(split_name_and_size("qwen3-1.7b"), Some(("qwen3", "1.7b")));
    }

    // ── fallback ollama candidate matching ──────────────────────────

    #[test]
    fn test_fallback_ollama_candidates_match_installed() {
        // Simulate a model NOT in OLLAMA_MAPPINGS but running in Ollama
        let candidates = hf_name_to_ollama_candidates("SomeOrg/CoolModel-13B-Instruct");
        // Should generate "coolmodel:13b" as a candidate
        assert!(
            candidates.contains(&"coolmodel:13b".to_string()),
            "expected 'coolmodel:13b' in candidates: {:?}",
            candidates
        );

        // Verify it matches against an installed set
        let mut installed = HashSet::new();
        installed.insert("coolmodel:13b".to_string());
        installed.insert("coolmodel".to_string());
        assert!(is_model_installed(
            "SomeOrg/CoolModel-13B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_fallback_ollama_moe_candidate() {
        // Use a fictitious MoE model that is NOT in OLLAMA_MAPPINGS
        let candidates = hf_name_to_ollama_candidates("FakeOrg/FakeModel-30B-A3B-Instruct");
        assert!(
            candidates.contains(&"fakemodel:30b-a3b".to_string()),
            "expected 'fakemodel:30b-a3b' in candidates: {:?}",
            candidates
        );
    }

    #[test]
    fn test_installed_hf_name_direct_match() {
        // /api/v1/installed returns the full HF name lowercased
        let mut installed = HashSet::new();
        installed.insert("deepseek-ai/deepseek-r1-distill-qwen-32b".to_string());
        assert!(is_model_installed(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
            &installed
        ));
    }

    // ── Docker Model Runner ─────────────────────────────────────────

    #[test]
    fn test_docker_mr_catalog_parses() {
        // The embedded catalog should parse without errors
        let catalog = docker_mr_catalog();
        assert!(!catalog.is_empty(), "Docker MR catalog should not be empty");
    }

    #[test]
    fn test_has_docker_mr_mapping_known() {
        // Llama 3.1 70B is in both our HF database and Docker Hub ai/ namespace
        assert!(has_docker_mr_mapping("meta-llama/Llama-3.1-70B-Instruct"));
    }

    #[test]
    fn test_has_docker_mr_mapping_unknown() {
        assert!(!has_docker_mr_mapping("totally-unknown/model-xyz"));
    }

    #[test]
    fn test_docker_mr_pull_tag_returns_ai_prefixed() {
        let tag = docker_mr_pull_tag("meta-llama/Llama-3.1-70B-Instruct");
        assert!(tag.is_some());
        assert!(tag.unwrap().starts_with("ai/"));
    }

    #[test]
    fn test_docker_mr_candidates_includes_ai_prefix() {
        let candidates = hf_name_to_docker_mr_candidates("meta-llama/Llama-3.1-70B-Instruct");
        assert!(candidates.iter().any(|c| c.starts_with("ai/")));
    }

    #[test]
    fn test_docker_mr_candidates_unknown_returns_empty() {
        let candidates = hf_name_to_docker_mr_candidates("totally-unknown/model-xyz");
        assert!(candidates.is_empty());
    }

    #[test]
    fn test_is_model_installed_docker_mr_exact() {
        let mut installed = HashSet::new();
        installed.insert("ai/llama3.1:70b".to_string());
        installed.insert("llama3.1:70b".to_string());
        installed.insert("llama3.1".to_string());
        assert!(is_model_installed_docker_mr(
            "meta-llama/Llama-3.1-70B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_is_model_installed_docker_mr_variant_suffix() {
        let mut installed = HashSet::new();
        installed.insert("ai/llama3.1:70b-q4_k_m".to_string());
        assert!(is_model_installed_docker_mr(
            "meta-llama/Llama-3.1-70B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_is_model_installed_docker_mr_not_installed() {
        let installed = HashSet::new();
        assert!(!is_model_installed_docker_mr(
            "meta-llama/Llama-3.1-70B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_normalize_docker_mr_host_with_scheme() {
        assert_eq!(
            normalize_docker_mr_host("https://docker.example.com:12434"),
            Some("https://docker.example.com:12434".to_string())
        );
    }

    #[test]
    fn test_normalize_docker_mr_host_without_scheme() {
        assert_eq!(
            normalize_docker_mr_host("docker.example.com:12434"),
            Some("http://docker.example.com:12434".to_string())
        );
    }

    #[test]
    fn test_normalize_docker_mr_host_rejects_unsupported_scheme() {
        assert_eq!(
            normalize_docker_mr_host("ftp://docker.example.com:12434"),
            None
        );
    }

    // ── OpenAI-compatible identity disambiguation ─────────────────────

    #[test]
    fn test_omlx_status_payload_detected() {
        let payload = serde_json::json!({
            "status": "ok",
            "version": "0.4.4",
            "models_discovered": 1,
            "model_memory_max": 12_649_259_752u64,
            "cache_efficiency": 0.0
        });

        assert!(is_omlx_status_payload(&payload));
    }

    #[test]
    fn test_omlx_status_payload_rejects_generic_status() {
        let payload = serde_json::json!({
            "status": "ok",
            "version": "1.0.0"
        });

        assert!(!is_omlx_status_payload(&payload));
    }

    #[test]
    fn test_openai_model_list_detects_omlx_owner() {
        let list: OpenAiModelList = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "Qwen2.5-0.5B-Instruct-4bit",
                    "object": "model",
                    "owned_by": "omlx",
                    "max_model_len": 32768
                }
            ]
        }))
        .expect("test payload should parse");

        assert!(openai_model_list_is_omlx(&list));
    }

    #[test]
    fn test_openai_model_list_keeps_regular_vllm_available() {
        let list: OpenAiModelList = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "meta-llama/Llama-3.1-8B-Instruct",
                    "object": "model",
                    "owned_by": "vllm"
                }
            ]
        }))
        .expect("test payload should parse");

        assert!(!openai_model_list_is_omlx(&list));
    }

    /// Verbatim `/v1/models` body captured from llama-swap v251 (4ec3175)
    /// on 2026-08-23. The regression tests below feed it to both providers.
    const LLAMA_SWAP_MODELS_FIXTURE: &str = r#"{"data":[{"id":"llama-3.2-1b-instruct","object":"model","created":1787482072,"owned_by":"llama-swap","meta":{"llamaswap":{"type":"model"}},"status":{"value":"unloaded"}}],"object":"list"}"#;

    /// Verbatim `/v1/models` body captured from llama-server build 10520
    /// (cd644c395) on 2026-08-23.
    const LLAMA_SERVER_MODELS_FIXTURE: &str = r#"{"models":[{"name":"models/Llama-3.2-1B-Instruct-Q4_K_M.gguf","model":"models/Llama-3.2-1B-Instruct-Q4_K_M.gguf","modified_at":"","size":"","digest":"","type":"model","description":"","tags":[""],"capabilities":["completion"],"parameters":"","details":{"parent_model":"","format":"gguf","family":"","families":[""],"parameter_size":"","quantization_level":""}}],"object":"list","data":[{"id":"models/Llama-3.2-1B-Instruct-Q4_K_M.gguf","aliases":["models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"],"tags":[],"object":"model","created":1787482072,"owned_by":"llamacpp","meta":{"vocab_type":2,"n_vocab":128256,"n_ctx":131072,"n_ctx_train":131072,"n_embd":2048,"n_params":1235814432,"size":799862912,"ftype":"Q4_K - Medium"}}]}"#;

    /// Verbatim `/v1/models` body captured from mlx_lm.server 0.31.3 on
    /// 2026-08-23: no `owned_by` field at all.
    const MLX_LM_MODELS_FIXTURE: &str = r#"{"object": "list", "data": [{"id": "mlx-community/Llama-3.2-1B-Instruct-4bit", "object": "model", "created": 1787482072}]}"#;

    /// Verbatim `/v1/models` body captured from vLLM 0.28.0 on 2026-09-01.
    const VLLM_MODELS_FIXTURE: &str = r#"{"object":"list","data":[{"id":"facebook/opt-125m","object":"model","created":1788290125,"owned_by":"vllm","root":"facebook/opt-125m","parent":null,"max_model_len":512}]}"#;
    const FERRUM_MODELS_FIXTURE: &str = r#"{"data":[{"id":"ferrum","owned_by":"ferrum"}]}"#;

    /// Verbatim `/v1/models` body captured from Docker Model Runner on
    /// 2026-09-01: owned_by "docker" plus a per-model `dmr` object.
    const DOCKER_MR_MODELS_FIXTURE: &str = r#"{"object":"list","data":[{"id":"docker.io/ai/smollm2:360M-Q4_K_M","object":"model","created":1742816981,"owned_by":"docker","dmr":{"architecture":"llama","parameters":"361.82 M","quantization":"IQ2_XXS/Q4_K_M","size":"256.35 MiB"}}]}"#;

    /// Verbatim `/api/v0/models` body captured from LM Studio 0.4.23 on
    /// 2026-09-01. The `compatibility_type`/`state` fields are LM Studio-native
    /// and absent from the OpenAI schema, which is how the runtime is identified.
    const LM_STUDIO_MODELS_FIXTURE: &str = r#"{"data":[{"id":"text-embedding-nomic-embed-text-v1.5","object":"model","type":"embeddings","publisher":"nomic-ai","arch":"nomic-bert","compatibility_type":"gguf","quantization":"Q4_K_M","state":"loaded","max_context_length":2048}],"object":"list"}"#;

    #[test]
    fn test_classify_openai_endpoint_measured_payloads() {
        let swap: OpenAiModelList =
            serde_json::from_str(LLAMA_SWAP_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(None, &swap),
            OpenAiEndpointIdentity::LlamaSwap
        );

        let llamacpp: OpenAiModelList =
            serde_json::from_str(LLAMA_SERVER_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(Some("llama.cpp"), &llamacpp),
            OpenAiEndpointIdentity::LlamaCpp
        );
        // The body alone is enough: the entry carries `owned_by: "llamacpp"`.
        assert_eq!(
            classify_openai_endpoint(None, &llamacpp),
            OpenAiEndpointIdentity::LlamaCpp
        );

        let mlx: OpenAiModelList =
            serde_json::from_str(MLX_LM_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(Some("BaseHTTP/0.6 Python/3.14.7"), &mlx),
            OpenAiEndpointIdentity::Unrecognized
        );
        // A llama.cpp Server header marks the endpoint even when the body
        // carries no owner, as during model load.
        let empty: OpenAiModelList = serde_json::from_str(r#"{"object":"list","data":[]}"#)
            .expect("empty list should parse");
        assert_eq!(
            classify_openai_endpoint(Some("llama.cpp"), &empty),
            OpenAiEndpointIdentity::LlamaCpp
        );
        assert_eq!(
            classify_openai_endpoint(None, &empty),
            OpenAiEndpointIdentity::Unrecognized
        );

        // Follow-up providers, measured 2026-09-01.
        let vllm: OpenAiModelList =
            serde_json::from_str(VLLM_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(Some("uvicorn"), &vllm),
            OpenAiEndpointIdentity::Vllm
        );

        let ferrum: OpenAiModelList =
            serde_json::from_str(FERRUM_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(None, &ferrum),
            OpenAiEndpointIdentity::Ferrum
        );

        let docker: OpenAiModelList =
            serde_json::from_str(DOCKER_MR_MODELS_FIXTURE).expect("fixture should parse");
        assert_eq!(
            classify_openai_endpoint(None, &docker),
            OpenAiEndpointIdentity::DockerModelRunner
        );
    }

    /// Serve one HTTP response carrying the given body on an ephemeral
    /// loopback port, and return its base URL.
    fn serve_fixture(body: &'static str) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        std::thread::spawn(move || {
            // Serve every connection: LM Studio detection probes both
            // /v1/models and the native /api/v0/models on the same base URL.
            while let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{}", addr)
    }

    fn serve_ollama_pull_fixture() -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                // Read the whole request, body included. Closing a socket
                // with unread bytes makes Windows reset the connection, and
                // the client then sees an error instead of the response.
                let mut request = Vec::new();
                let mut chunk = [0u8; 1024];
                loop {
                    let count = stream.read(&mut chunk).expect("read test request");
                    request.extend_from_slice(&chunk[..count]);
                    let text = String::from_utf8_lossy(&request);
                    let Some(head_end) = text.find("\r\n\r\n") else {
                        if count == 0 {
                            break;
                        }
                        continue;
                    };
                    let body_len = text[..head_end]
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    if count == 0 || request.len() >= head_end + 4 + body_len {
                        break;
                    }
                }
                let body = if request.starts_with(b"GET /api/tags ") {
                    r#"{"models":[]}"#
                } else {
                    assert!(request.starts_with(b"POST /api/pull "));
                    "{\"status\":\"success\"}\n"
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write test response");
            }
        });
        format!("http://{}", addr)
    }

    fn serve_blocked_ollama_tags_fixture() -> (
        String,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept tags request");
            let mut request = [0u8; 1024];
            let count = stream.read(&mut request).expect("read tags request");
            assert!(request[..count].starts_with(b"GET /api/tags "));
            entered_tx.send(()).expect("signal tags request");
            release_rx.recv().expect("release tags response");
            let body = r#"{"models":[]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(response.as_bytes())
                .expect("write tags response");
        });
        (format!("http://{}", addr), entered_rx, release_tx)
    }

    const OLLAMA_TAGS_FIXTURE: &str = r#"{"models":[{"name":"qwen3:8b","size":123456789}]}"#;

    #[test]
    fn test_ollama_uses_valid_fallback_after_malformed_primary() {
        let primary = serve_fixture("<html>not Ollama</html>");
        let fallback = serve_fixture(OLLAMA_TAGS_FIXTURE);
        let mut provider = OllamaProvider {
            base_url: primary,
            fallback_url: Some(fallback.clone()),
        };

        assert!(provider.is_available());
        assert_eq!(provider.installed_models_counted().1, 1);
        let (available, installed, count) = provider.detect_with_installed();
        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("qwen3:8b"));
        assert_eq!(provider.base_url, fallback);
        assert_eq!(provider.fallback_url, None);
    }

    #[test]
    fn test_ollama_validated_fallback_keeps_inferred_aliases_out_of_installed_tags() {
        let primary = serve_fixture(r#"{"models":[{"name":"stale:7b","size":1},{"name":" "}]}"#);
        let fallback = serve_fixture(
            r#"{"models":[{"name":"qwen3:latest","size":1,"details":{"parameter_size":"8.2B"}}]}"#,
        );
        let mut provider = OllamaProvider {
            base_url: primary,
            fallback_url: Some(fallback.clone()),
        };

        let tags = HashSet::from(["qwen3:latest".to_string()]);
        assert_eq!(provider.installed_models(), tags);
        let (available, snapshot) = provider.detect_with_installed_snapshot();
        assert!(available);
        assert_eq!(provider.base_url, fallback);
        assert_eq!(snapshot.count, 1);
        assert_eq!(snapshot.tags, tags);
        assert!(snapshot.matching_names.contains("qwen3:8b"));
        assert_eq!(
            snapshot.matching_names_by_tag["qwen3:latest"],
            snapshot.matching_names
        );
    }

    #[test]
    fn test_ollama_pull_uses_available_fallback() {
        let provider = OllamaProvider {
            base_url: serve_fixture("<html>not Ollama</html>"),
            fallback_url: Some(serve_ollama_pull_fixture()),
        };

        assert!(provider.is_available());
        let handle = provider.start_pull("qwen3:8b").expect("start pull");
        let event = handle
            .receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("receive pull event");
        assert!(matches!(event, PullEvent::Progress { .. }));
        let event = handle
            .receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("receive pull completion");
        assert!(matches!(event, PullEvent::Done));
    }

    #[test]
    fn test_ollama_pull_returns_before_tags_probe_finishes() {
        let (base_url, entered_rx, release_tx) = serve_blocked_ollama_tags_fixture();
        let provider = OllamaProvider {
            base_url,
            fallback_url: None,
        };
        let (handle_tx, handle_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            handle_tx
                .send(provider.start_pull("qwen3:8b"))
                .expect("send pull handle");
        });

        entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("receive tags request");
        let result = handle_rx.recv_timeout(std::time::Duration::from_millis(250));
        release_tx.send(()).expect("release tags response");
        let _handle = result
            .expect("pull returned before tags response")
            .expect("start pull");
    }

    #[test]
    fn test_ollama_pull_reports_invalid_endpoints_as_event() {
        let provider = OllamaProvider {
            base_url: serve_fixture("<html>not Ollama</html>"),
            fallback_url: Some(serve_fixture(r#"{"models":null}"#)),
        };

        let handle = provider.start_pull("qwen3:8b").expect("start pull");
        let event = handle
            .receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("receive pull error");
        assert!(
            matches!(event, PullEvent::Error(message) if message == "No valid Ollama endpoint is available")
        );
    }

    #[test]
    fn test_ollama_rejects_malformed_fallback_without_changing_urls() {
        let primary = "http://127.0.0.1:0".to_string();
        let fallback = serve_fixture("<html>not Ollama</html>");
        let mut provider = OllamaProvider {
            base_url: primary.clone(),
            fallback_url: Some(fallback.clone()),
        };

        assert!(!provider.is_available());
        assert_eq!(provider.installed_models_counted(), (HashSet::new(), 0));
        assert_eq!(provider.detect_with_installed(), (false, HashSet::new(), 0));
        assert_eq!(provider.base_url, primary);
        assert_eq!(provider.fallback_url.as_deref(), Some(fallback.as_str()));
    }

    #[test]
    fn test_ollama_rejects_invalid_tag_shapes() {
        for body in [
            "<html>not Ollama</html>",
            "{invalid json",
            r#"{}"#,
            r#"{"models":null}"#,
            r#"{"models":[{}]}"#,
            r#"{"models":[{"name":""}]}"#,
            r#"{"models":[{"name":"  "}]}"#,
        ] {
            let base_url = serve_fixture(body);
            let mut provider = OllamaProvider {
                base_url,
                fallback_url: None,
            };
            assert!(!provider.is_available(), "{body}");
            assert_eq!(provider.installed_models_counted(), (HashSet::new(), 0));
            assert_eq!(provider.detect_with_installed(), (false, HashSet::new(), 0));
        }
    }

    #[test]
    fn test_ollama_keeps_valid_primary_url() {
        let primary = serve_fixture(OLLAMA_TAGS_FIXTURE);
        let fallback = serve_fixture("<html>not Ollama</html>");
        let mut provider = OllamaProvider {
            base_url: primary.clone(),
            fallback_url: Some(fallback.clone()),
        };

        assert_eq!(provider.detect_with_installed().2, 1);
        assert_eq!(provider.base_url, primary);
        assert_eq!(provider.fallback_url.as_deref(), Some(fallback.as_str()));
    }

    #[test]
    fn test_ollama_accepts_empty_model_list() {
        let primary = serve_fixture(r#"{"models":[]}"#);
        let mut provider = OllamaProvider {
            base_url: primary.clone(),
            fallback_url: None,
        };

        assert!(provider.is_available());
        assert_eq!(provider.installed_models_counted(), (HashSet::new(), 0));
        assert_eq!(provider.detect_with_installed(), (true, HashSet::new(), 0));
        assert_eq!(provider.base_url, primary);
    }

    #[test]
    fn test_model_list_probe_rejects_invalid_responses() {
        let invalid = [
            "<html>not a model list</html>",
            "{invalid json",
            r#"{"object":"list","data":{"id":"model"}}"#,
            r#"{}"#,
            r#"{"data":null}"#,
            r#"{"data":[{}]}"#,
        ];
        for body in invalid {
            let base = serve_fixture(body);
            let docker = DockerModelRunnerProvider::with_base_url(&base);
            let lmstudio = LmStudioProvider::with_base_url(&base);
            let vllm = VllmProvider::with_base_url(&base);
            for (name, result) in [
                ("docker", docker.detect_with_desktop_check(|| true)),
                ("lmstudio", lmstudio.detect_with_installed()),
                ("vllm", vllm.detect_with_installed()),
            ] {
                assert_eq!(result, (false, HashSet::new(), 0), "{name}: {body}");
            }
            let ramalama = RamaLamaProvider::with_base_url(&base);
            assert_eq!(
                ramalama.detect_with_installed_using_store(|| None),
                (false, HashSet::new(), 0),
                "ramalama: {body}"
            );
        }
    }

    #[test]
    fn test_model_list_probe_rejects_foreign_provider() {
        for (body, expected) in [
            (VLLM_MODELS_FIXTURE, "vllm"),
            (DOCKER_MR_MODELS_FIXTURE, "docker"),
            (FERRUM_MODELS_FIXTURE, "ferrum"),
        ] {
            let base = serve_fixture(body);
            let docker = DockerModelRunnerProvider::with_base_url(&base);
            let lmstudio = LmStudioProvider::with_base_url(&base);
            let vllm = VllmProvider::with_base_url(&base);
            if expected != "docker" {
                assert!(!docker.detect_with_desktop_check(|| true).0);
            }
            assert!(!lmstudio.detect_with_installed().0);
            if expected != "vllm" {
                assert!(!vllm.detect_with_installed().0);
            }
            let ramalama = RamaLamaProvider::with_base_url(&base);
            assert!(!ramalama.detect_with_installed_using_store(|| None).0);
        }
    }

    #[test]
    fn test_ramalama_uses_local_store_after_invalid_response() {
        let provider = RamaLamaProvider::with_base_url(&serve_fixture("<html>not a list</html>"));
        let mut stored = HashSet::new();
        stored.insert("local-model".to_string());
        let result = provider.detect_with_installed_using_store(|| Some((stored.clone(), 1)));
        assert_eq!(result, (true, stored, 1));
    }

    #[test]
    fn test_model_list_probe_accepts_identified_providers() {
        let docker =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(DOCKER_MR_MODELS_FIXTURE));
        assert!(docker.detect_with_desktop_check(|| true).0);
        let lmstudio = LmStudioProvider::with_base_url(&serve_fixture(LM_STUDIO_MODELS_FIXTURE));
        assert!(lmstudio.detect_with_installed().0);
        let vllm = VllmProvider::with_base_url(&serve_fixture(VLLM_MODELS_FIXTURE));
        assert!(vllm.detect_with_installed().0);
        let ramalama = RamaLamaProvider::with_base_url(&serve_fixture(LLAMA_SERVER_MODELS_FIXTURE));
        assert!(ramalama.detect_with_installed_using_store(|| None).0);
    }

    // Regression for #791: a llama-swap response on the probed port must not
    // be imported as MLX models. Goes through the real probe, which applies
    // classify_openai_endpoint, the same gate the RamaLama path uses below.
    // On non-macOS the MLX probe skips the network path entirely, which
    // satisfies the same assertion.
    #[test]
    fn test_llama_swap_endpoint_not_imported_as_mlx() {
        let provider = MlxProvider::with_server_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        let (_, installed) = provider.detect_with_installed();
        assert!(!installed.contains("llama-3.2-1b-instruct"));
    }

    // Regression for #790: the same llama-swap response must not mark the
    // RamaLama provider as serving models. Same gate as the MLX path above.
    #[test]
    fn test_llama_swap_endpoint_not_imported_as_ramalama() {
        let provider = RamaLamaProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        let (_, installed, _count) = provider.detect_with_installed();
        assert!(!installed.contains("llama-3.2-1b-instruct"));
    }

    // Control: the same harness with a payload carrying no foreign marker IS
    // imported, so the rejection above comes from the identity gate and not
    // from a failed fetch.
    #[test]
    fn test_unmarked_endpoint_still_imported_as_ramalama() {
        let provider = RamaLamaProvider::with_base_url(&serve_fixture(MLX_LM_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("mlx-community/llama-3.2-1b-instruct-4bit"));
    }

    // #790 follow-up, vLLM. Positive identification: only an endpoint that
    // identifies as vLLM is imported, so both a llama-swap proxy and a plain
    // llama.cpp server answering on the port are rejected.
    #[test]
    fn test_llama_swap_endpoint_not_imported_as_vllm() {
        let provider = VllmProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
        assert!(!installed.contains("llama-3.2-1b-instruct"));
    }

    #[test]
    fn test_llama_cpp_endpoint_not_imported_as_vllm() {
        let provider = VllmProvider::with_base_url(&serve_fixture(LLAMA_SERVER_MODELS_FIXTURE));
        let (available, _installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
    }

    // Control: an unmarked OpenAI payload is NOT imported. Under positive
    // identification, vLLM imports only an endpoint that identifies as vLLM,
    // so a foreign server on the port is rejected rather than trusted.
    #[test]
    fn test_unmarked_endpoint_not_imported_as_vllm() {
        let provider = VllmProvider::with_base_url(&serve_fixture(MLX_LM_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
        assert!(!installed.contains("mlx-community/llama-3.2-1b-instruct-4bit"));
    }

    // A genuine vLLM endpoint (owned_by "vllm", measured 2026-09-01) IS
    // imported.
    #[test]
    fn test_vllm_endpoint_imported_as_vllm() {
        let provider = VllmProvider::with_base_url(&serve_fixture(VLLM_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("facebook/opt-125m"));
    }

    // Availability must match the identity gate, not mere reachability:
    // a foreign OpenAI server on the port is not "available".
    #[test]
    fn test_vllm_not_available_for_foreign_endpoint() {
        let provider = VllmProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        assert!(!provider.is_available());
    }

    #[test]
    fn test_vllm_available_for_vllm_endpoint() {
        let provider = VllmProvider::with_base_url(&serve_fixture(VLLM_MODELS_FIXTURE));
        assert!(provider.is_available());
    }

    #[test]
    fn test_lmstudio_not_available_for_foreign_endpoint() {
        let provider = LmStudioProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        assert!(!provider.is_available());
    }

    #[test]
    fn test_lmstudio_available_for_lmstudio_endpoint() {
        let provider = LmStudioProvider::with_base_url(&serve_fixture(LM_STUDIO_MODELS_FIXTURE));
        assert!(provider.is_available());
    }

    // An empty `data` array on /api/v0/models carries no native field, so a
    // foreign service exposing that path with an empty list is not identified
    // as LM Studio.
    #[test]
    fn test_empty_native_list_not_identified_as_lmstudio() {
        let provider =
            LmStudioProvider::with_base_url(&serve_fixture(r#"{"object":"list","data":[]}"#));
        assert!(!provider.is_available());
        let (available, _installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
    }

    // #790 follow-up, LM Studio. Positive identification via the native
    // /api/v0 API: only an endpoint that identifies as LM Studio is imported.
    #[test]
    fn test_llama_swap_endpoint_not_imported_as_lmstudio() {
        let provider = LmStudioProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
        assert!(!installed.contains("llama-3.2-1b-instruct"));
    }

    #[test]
    fn test_unmarked_endpoint_not_imported_as_lmstudio() {
        let provider = LmStudioProvider::with_base_url(&serve_fixture(MLX_LM_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(!available);
        assert_eq!(count, 0);
        assert!(!installed.contains("mlx-community/llama-3.2-1b-instruct-4bit"));
    }

    // A genuine LM Studio endpoint is identified by its native /api/v0/models
    // route (measured 2026-09-01) and IS imported.
    #[test]
    fn test_lmstudio_endpoint_imported_as_lmstudio() {
        // Same body served on /v1/models (for ids) and the native /api/v0/models
        // probe (for identity); the native fields make lmstudio_native_models identify it.
        let provider = LmStudioProvider::with_base_url(&serve_fixture(LM_STUDIO_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_installed();
        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("text-embedding-nomic-embed-text-v1.5"));
    }

    // #790 follow-up, Docker Model Runner. Positive identification: only an
    // endpoint that identifies as Docker Model Runner (owned_by "docker") is
    // imported. Tests pass a successful desktop check to reach the HTTP probe.
    #[test]
    fn test_llama_swap_endpoint_not_imported_as_docker_mr() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_desktop_check(|| true);
        assert!(!available);
        assert_eq!(count, 0);
        assert!(!installed.contains("llama-3.2-1b-instruct"));
    }

    #[test]
    fn test_llama_cpp_endpoint_not_imported_as_docker_mr() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(LLAMA_SERVER_MODELS_FIXTURE));
        let (available, _installed, count) = provider.detect_with_desktop_check(|| true);
        assert!(!available);
        assert_eq!(count, 0);
    }

    // A genuine Docker Model Runner endpoint (owned_by "docker", measured
    // 2026-09-01) IS imported.
    #[test]
    fn test_docker_mr_endpoint_imported_as_docker_mr() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(DOCKER_MR_MODELS_FIXTURE));
        let (available, installed, count) = provider.detect_with_desktop_check(|| true);
        assert!(available);
        assert_eq!(count, 1);
        assert!(installed.contains("docker.io/ai/smollm2:360m-q4_k_m"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_docker_mr_skips_http_when_desktop_is_stopped() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(DOCKER_MR_MODELS_FIXTURE));
        assert_eq!(
            provider.detect_with_desktop_check(|| false),
            (false, HashSet::new(), 0)
        );
    }

    #[test]
    fn test_docker_mr_not_available_for_foreign_endpoint() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(LLAMA_SWAP_MODELS_FIXTURE));
        assert!(!provider.is_available());
    }

    #[test]
    fn test_docker_mr_available_for_docker_mr_endpoint() {
        let provider =
            DockerModelRunnerProvider::with_base_url(&serve_fixture(DOCKER_MR_MODELS_FIXTURE));
        assert!(provider.is_available());
    }

    /// Serve different bodies per path prefix on an ephemeral loopback port,
    /// so a probe hitting both `/v1/models` and `/` can be exercised.
    fn serve_routes(routes: &'static [(&'static str, &'static str, &'static str)]) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test listener");
        let addr = listener.local_addr().expect("test listener addr");
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
                let (_, content_type, body) = routes
                    .iter()
                    .find(|(prefix, _, _)| path.starts_with(prefix))
                    .or_else(|| routes.last())
                    .expect("routes not empty");
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    content_type,
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{}", addr)
    }

    // A running Docker Model Runner with no models yet returns an empty
    // /v1/models list with no owned_by marker; the root banner identifies it,
    // so the provider stays visible (measured root body, 2026-09-01).
    #[test]
    fn test_empty_docker_mr_endpoint_still_available() {
        let base = serve_routes(&[
            (
                "/v1/models",
                "application/json",
                r#"{"object":"list","data":[]}"#,
            ),
            ("/", "text/plain", "Docker Model Runner is running"),
        ]);
        let provider = DockerModelRunnerProvider::with_base_url(&base);
        assert!(provider.is_available());
        let (available, installed, count) = provider.detect_with_desktop_check(|| true);
        assert!(available);
        assert_eq!(count, 0);
        assert!(installed.is_empty());
    }

    // An empty model list on a server whose root does NOT carry the banner
    // stays unidentified: reachability alone is not evidence.
    #[test]
    fn test_empty_unmarked_endpoint_not_available_as_docker_mr() {
        let base = serve_routes(&[
            (
                "/v1/models",
                "application/json",
                r#"{"object":"list","data":[]}"#,
            ),
            ("/", "text/plain", "some other server"),
        ]);
        let provider = DockerModelRunnerProvider::with_base_url(&base);
        assert!(!provider.is_available());
        let (available, _installed, count) = provider.detect_with_desktop_check(|| true);
        assert!(!available);
        assert_eq!(count, 0);
    }

    /// `/v1/models` body shape served by Rapid-MLX, captured 2026-12-17.
    const RAPID_MLX_MODELS_FIXTURE: &str = r#"{"object":"list","data":[{"id":"mlx-community/Qwen3.5-4B-MLX-4bit","object":"model","created":1797495847,"owned_by":"rapid-mlx"}]}"#;

    #[test]
    fn test_openai_model_list_detects_rapid_mlx_owner() {
        let list: OpenAiModelList =
            serde_json::from_str(RAPID_MLX_MODELS_FIXTURE).expect("test payload should parse");
        assert!(openai_model_list_is_rapid_mlx(&list));
        assert!(!openai_model_list_is_omlx(&list));
    }

    // The port-8000 MLX candidate imports a Rapid-MLX server's models but
    // still rejects an unmarked OpenAI-compatible server on the same port.
    #[test]
    fn test_mlx_identity_candidate_accepts_rapid_mlx() {
        let base = serve_routes(&[("/v1/models", "application/json", RAPID_MLX_MODELS_FIXTURE)]);
        let candidate = MlxServerCandidate {
            base_url: &base,
            require_omlx_identity: true,
        };
        let list =
            MlxProvider::fetch_candidate_models(&candidate, std::time::Duration::from_secs(2))
                .expect("Rapid-MLX endpoint should be accepted");
        assert_eq!(
            openai_model_ids(&list).collect::<Vec<_>>(),
            vec!["mlx-community/Qwen3.5-4B-MLX-4bit"]
        );

        let unmarked = serve_routes(&[(
            "/",
            "application/json",
            r#"{"object":"list","data":[{"id":"some-model","object":"model"}]}"#,
        )]);
        let candidate = MlxServerCandidate {
            base_url: &unmarked,
            require_omlx_identity: true,
        };
        assert!(
            MlxProvider::fetch_candidate_models(&candidate, std::time::Duration::from_secs(2))
                .is_none()
        );
    }

    #[test]
    fn test_openai_model_list_without_owner_is_not_omlx() {
        let list: OpenAiModelList = serde_json::from_value(serde_json::json!({
            "object": "list",
            "data": [
                {
                    "id": "meta-llama/Llama-3.1-8B-Instruct",
                    "object": "model"
                }
            ]
        }))
        .expect("test payload should parse");

        assert!(!openai_model_list_is_omlx(&list));
    }

    // ── vLLM ──────────────────────────────────────────────────────────

    #[test]
    fn test_hf_name_to_vllm_candidates() {
        let candidates = hf_name_to_vllm_candidates("meta-llama/Llama-3.1-8B-Instruct");
        assert!(
            candidates
                .iter()
                .any(|c| c == "meta-llama/llama-3.1-8b-instruct")
        );
        assert!(candidates.iter().any(|c| c == "llama-3.1-8b-instruct"));
        // stripped variant (without -instruct)
        assert!(candidates.iter().any(|c| c == "llama-3.1-8b"));
    }

    #[test]
    fn test_is_model_installed_vllm() {
        let mut installed = HashSet::new();
        installed.insert("meta-llama/llama-3.1-8b-instruct".to_string());
        assert!(is_model_installed_vllm(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
        assert!(!is_model_installed_vllm(
            "meta-llama/Llama-3.1-70B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_has_vllm_mapping() {
        assert!(has_vllm_mapping("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(!has_vllm_mapping(""));
    }

    #[test]
    fn test_vllm_pull_tag() {
        assert_eq!(
            vllm_pull_tag("meta-llama/Llama-3.1-8B-Instruct"),
            Some("meta-llama/Llama-3.1-8B-Instruct".to_string())
        );
        assert_eq!(vllm_pull_tag(""), None);
    }

    #[test]
    fn test_normalize_vllm_host_with_scheme() {
        assert_eq!(
            normalize_vllm_host("http://myhost:8000"),
            Some("http://myhost:8000".to_string())
        );
    }

    #[test]
    fn test_normalize_vllm_host_without_scheme() {
        assert_eq!(
            normalize_vllm_host("myhost:8000"),
            Some("http://myhost:8000".to_string())
        );
    }

    #[test]
    fn test_normalize_vllm_host_rejects_unsupported_scheme() {
        assert_eq!(normalize_vllm_host("ftp://myhost:8000"), None);
    }

    #[test]
    fn test_normalize_vllm_host_empty() {
        assert_eq!(normalize_vllm_host(""), None);
        assert_eq!(normalize_vllm_host("  "), None);
    }

    #[test]
    fn test_hf_name_to_ramalama_candidates() {
        let candidates = hf_name_to_ramalama_candidates("meta-llama/Llama-3.1-8B-Instruct");
        assert!(
            candidates
                .iter()
                .any(|c| c == "meta-llama/llama-3.1-8b-instruct")
        );
        assert!(candidates.iter().any(|c| c == "llama-3.1-8b-instruct"));
        // stripped variant (without -instruct)
        assert!(candidates.iter().any(|c| c == "llama-3.1-8b"));
    }

    #[test]
    fn test_is_model_installed_ramalama() {
        let mut installed = HashSet::new();
        installed.insert("meta-llama/llama-3.1-8b-instruct".to_string());
        assert!(is_model_installed_ramalama(
            "meta-llama/Llama-3.1-8B-Instruct",
            &installed
        ));
        assert!(!is_model_installed_ramalama(
            "meta-llama/Llama-3.1-70B-Instruct",
            &installed
        ));
    }

    #[test]
    fn test_has_ramalama_mapping() {
        assert!(has_ramalama_mapping("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(!has_ramalama_mapping(""));
    }

    #[test]
    fn test_ramalama_pull_tag() {
        assert_eq!(
            ramalama_pull_tag("meta-llama/Llama-3.1-8B-Instruct"),
            Some("meta-llama/Llama-3.1-8B-Instruct".to_string())
        );
        assert_eq!(ramalama_pull_tag(""), None);
    }

    #[test]
    fn test_parse_ramalama_store_extracts_names() {
        let json = br#"[
            {"shortname":"granite","name":"ollama://granite-code:8b","modified":"2026-01-01","size":123},
            {"shortname":"","name":"huggingface://meta-llama/Llama-3.1-8B-Instruct","modified":"2026-01-01","size":456}
        ]"#;
        let (set, count) = parse_ramalama_store(json).expect("valid json parses");
        assert_eq!(count, 2);
        // Full transport-qualified names, lowercased.
        assert!(set.contains("ollama://granite-code:8b"));
        assert!(set.contains("huggingface://meta-llama/llama-3.1-8b-instruct"));
        // Trailing path components, for substring matching.
        assert!(set.contains("granite-code:8b"));
        assert!(set.contains("llama-3.1-8b-instruct"));
        // Shortname included when present.
        assert!(set.contains("granite"));
    }

    #[test]
    fn test_parse_ramalama_store_matches_hf_model() {
        let json = br#"[{"shortname":"","name":"huggingface://meta-llama/Llama-3.1-8B-Instruct","modified":"x","size":1}]"#;
        let (set, _) = parse_ramalama_store(json).expect("valid json parses");
        // Store-detected models resolve through the same matcher as the server path.
        assert!(is_model_installed_ramalama(
            "meta-llama/Llama-3.1-8B-Instruct",
            &set
        ));
    }

    #[test]
    fn test_parse_ramalama_store_empty_and_invalid() {
        let (set, count) = parse_ramalama_store(b"[]").expect("empty array parses");
        assert_eq!(count, 0);
        assert!(set.is_empty());
        assert!(parse_ramalama_store(b"not json").is_none());
    }

    #[test]
    fn test_normalize_ramalama_host_with_scheme() {
        assert_eq!(
            normalize_ramalama_host("http://myhost:8080"),
            Some("http://myhost:8080".to_string())
        );
    }

    #[test]
    fn test_normalize_ramalama_host_without_scheme() {
        assert_eq!(
            normalize_ramalama_host("myhost:8080"),
            Some("http://myhost:8080".to_string())
        );
    }

    #[test]
    fn test_normalize_ramalama_host_rejects_unsupported_scheme() {
        assert_eq!(normalize_ramalama_host("ftp://myhost:8080"), None);
    }

    #[test]
    fn test_normalize_ramalama_host_empty() {
        assert_eq!(normalize_ramalama_host(""), None);
        assert_eq!(normalize_ramalama_host("  "), None);
    }

    #[test]
    fn test_docker_model_runner_host_filtering() {
        // Test the DOCKER_MODEL_RUNNER_HOST filtering logic without mutating the
        // process environment. is_docker_desktop_running() applies
        // `!v.trim().is_empty()` to the env var value.
        fn host_is_set(val: Option<&str>) -> bool {
            val.map(|v| !v.trim().is_empty()).unwrap_or(false)
        }

        // Non-empty value should count as set
        assert!(host_is_set(Some("localhost:12434")));
        // Empty string should NOT count
        assert!(!host_is_set(Some("")));
        // Whitespace-only should NOT count
        assert!(!host_is_set(Some("   ")));
        // Missing env var should NOT count
        assert!(!host_is_set(None));
    }

    #[test]
    fn test_ollama_build_installed_set_skips_cloud_models() {
        let models = vec![
            ollama_entry("qwen3-coder:480b-cloud", 0), // cloud: -cloud suffix + size 0
            ollama_entry("gpt-oss:120b-cloud", 0),     // cloud
            ollama_entry("llama3.1:8b-instruct-q4_K_M", 4_700_000_000), // local
        ];

        let (set, count) = build_installed_set(models);

        // Only the local model is counted and inserted.
        assert_eq!(count, 1, "cloud models must not count as installed");
        assert!(set.contains("llama3.1:8b-instruct-q4_k_m"));
        // The tag is sized, so no family stem — see #861.
        assert!(!set.contains("llama3.1"));

        // The cloud family stem must NOT leak in — that was the #619 false positive.
        assert!(
            !set.contains("qwen3-coder"),
            "cloud family stem must not mark unrelated models installed"
        );
        assert!(!set.contains("gpt-oss"));
        assert!(!set.contains("qwen3-coder:480b-cloud"));
    }

    #[test]
    fn test_ollama_is_cloud_detection() {
        assert!(ollama_entry("qwen3-coder:480b-cloud", 0).is_cloud());

        // A local model with a real on-disk size is not cloud.
        assert!(!ollama_entry("llama3.1:8b", 4_700_000_000).is_cloud());

        // Defensive: a zero-size entry is treated as not-local even without the suffix.
        assert!(ollama_entry("mystery:latest", 0).is_cloud());
    }

    // ── installed-set breadth (#861) ─────────────────────────────────

    fn ollama_entry(name: &str, size: u64) -> OllamaModel {
        OllamaModel {
            name: name.to_string(),
            size,
            ..Default::default()
        }
    }

    fn ollama_entry_sized(name: &str, parameter_size: &str) -> OllamaModel {
        OllamaModel {
            name: name.to_string(),
            size: 4_700_000_000,
            details: OllamaModelDetails {
                parameter_size: parameter_size.to_string(),
            },
        }
    }

    #[test]
    fn sized_install_does_not_mark_the_family_installed() {
        // The #861 report: three models installed, dozens shown as installed.
        let (installed, _) = build_installed_set(vec![ollama_entry_sized("qwen3:8b", "8.2B")]);

        assert!(is_model_installed("Qwen/Qwen3-8B", &installed));
        for sibling in [
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-235B-A22B-Instruct-2507",
            "unsloth/Qwen3-30B-A3B-GGUF",
        ] {
            assert!(
                !is_model_installed(sibling, &installed),
                "{sibling} must not look installed because qwen3:8b is"
            );
        }
    }

    #[test]
    fn latest_install_resolves_to_its_parameter_size() {
        // `ollama pull qwen3` leaves a `:latest` tag whose size only the
        // reported parameter count reveals.
        let (installed, _) = build_installed_set(vec![ollama_entry_sized("qwen3:latest", "8.2B")]);

        assert!(installed.contains("qwen3:8b"));
        assert!(is_model_installed("Qwen/Qwen3-8B", &installed));
        assert!(!is_model_installed("Qwen/Qwen3-32B", &installed));
    }

    #[test]
    fn latest_install_keeps_inferred_names_linked_to_its_real_tag() {
        let snapshot = build_installed_snapshot(vec![ollama_entry_sized("qwen3:latest", "8.2B")]);
        let names = snapshot.matching_names_by_tag.get("qwen3:latest").unwrap();

        assert!(names.contains("qwen3:latest"));
        assert!(names.contains("qwen3"));
        assert!(names.contains("qwen3:8b"));
        assert!(names.contains("qwen3:8.2b"));
        assert!(!names.contains("qwen3:32b"));
    }

    #[test]
    fn latest_install_without_a_parameter_size_stays_family_level() {
        // No parameter count to work with: the family stem is all we have, and
        // it only matches catalog entries that carry no size of their own.
        let (installed, _) = build_installed_set(vec![ollama_entry("qwq:latest", 4_700_000_000)]);

        assert!(is_model_installed("Qwen/QwQ-32B", &installed));
    }

    #[test]
    fn sizeless_mapping_still_matches_a_sized_install() {
        // `OLLAMA_MAPPINGS` resolves microsoft/phi-4 to the size-less tag
        // `phi4`, which Ollama stores as `phi4:14b`.
        let (installed, _) = build_installed_set(vec![ollama_entry_sized("phi4:14b", "14.7B")]);

        assert!(is_model_installed("microsoft/phi-4", &installed));
    }

    #[test]
    fn every_mapped_model_is_still_detected_from_its_own_tag() {
        // Narrowing what counts as installed must not cost us any model in the
        // authoritative table: pulling exactly the tag a model maps to has to
        // mark that model, and only that model, installed.
        for (hf_suffix, tag) in OLLAMA_MAPPINGS {
            let (installed, _) = build_installed_set(vec![ollama_entry(tag, 4_700_000_000)]);
            assert!(
                is_model_installed(hf_suffix, &installed),
                "{hf_suffix} not detected from its own tag {tag}"
            );
        }
    }

    #[test]
    fn parameter_size_yields_marketing_and_verbatim_tags() {
        // Most tags carry the marketing size: qwen2.5:14b reports "14.8B".
        assert_eq!(size_tokens_from_parameter_size("14.8B"), ["14b", "14.8b"]);
        assert_eq!(size_tokens_from_parameter_size("8.2B"), ["8b", "8.2b"]);
        // Decimal-tagged families (solar:10.7b) need the verbatim form.
        assert_eq!(size_tokens_from_parameter_size("10.7B"), ["10b", "10.7b"]);
        // A whole number yields one token, not a duplicate.
        assert_eq!(size_tokens_from_parameter_size("8B"), ["8b"]);
        // Sub-1B counts are reported in M and have no usable tag form.
        assert!(size_tokens_from_parameter_size("596.05M").is_empty());
        assert!(size_tokens_from_parameter_size("").is_empty());
    }

    #[test]
    fn latest_install_of_a_decimal_tagged_family_is_detected() {
        // `solar:latest` is `solar:10.7b`; the truncated "10b" alias alone
        // would miss it.
        let (installed, _) = build_installed_set(vec![ollama_entry_sized("solar:latest", "10.7B")]);

        assert!(is_model_installed(
            "upstage/SOLAR-10.7B-Instruct-v1.0",
            &installed
        ));
    }

    #[test]
    fn normalize_llama_server_host_accepts_valid_urls_and_bare_hosts() {
        assert_eq!(
            normalize_llama_server_host("http://127.0.0.1:8080"),
            Some("http://127.0.0.1:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("http://192.168.1.50:8080"),
            Some("http://192.168.1.50:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("  https://gpu-box:8443/llama/  "),
            Some("https://gpu-box:8443/llama".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("HTTP://GPU-BOX:8080/"),
            Some("http://GPU-BOX:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("localhost:8080"),
            Some("http://localhost:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("gpu-box:8080/"),
            Some("http://gpu-box:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("http://[::1]:8080"),
            Some("http://[::1]:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("[::1]:8080"),
            Some("http://[::1]:8080".to_string())
        );
        assert_eq!(
            normalize_llama_server_host("http://[::1]"),
            Some("http://[::1]".to_string())
        );
    }

    #[test]
    fn normalize_llama_server_host_rejects_malformed_inputs() {
        for raw in [
            "",
            "   ",
            "http://",
            "https:///",
            "http:///health",
            "ftp://gpu-box:8080",
            "://gpu-box:8080",
            "http://bad host:8080",
            "gpu box:8080",
            "/",
            ":8080",
            "http://:8080",
            "http://gpu-box:8080?x=1",
            "http://gpu-box:8080#frag",
            "http://localhost:abc",
            "http://localhost:65536",
            "http://localhost:0",
            "http://localhost:",
            "localhost:abc",
            "localhost:65536",
            "localhost:",
            "http://[::1",
            "[::1",
            "http://[::1]:",
            "http://[::1]:65536",
            "http://[not-ipv6]:8080",
            "http://user@localhost:8080",
        ] {
            assert_eq!(
                normalize_llama_server_host(raw),
                None,
                "expected '{raw}' to be rejected"
            );
        }
    }

    #[test]
    fn llamacpp_server_url_from_prefers_host_and_validates_port() {
        assert_eq!(
            llamacpp_server_url_from(None, None),
            "http://localhost:8080"
        );
        assert_eq!(
            llamacpp_server_url_from(None, Some("9090")),
            "http://localhost:9090"
        );
        assert_eq!(
            llamacpp_server_url_from(None, Some(" 9090 ")),
            "http://localhost:9090"
        );
        for bad_port in ["", "   ", "0", "65536", "-1", "abc", "8080/foo"] {
            assert_eq!(
                llamacpp_server_url_from(None, Some(bad_port)),
                "http://localhost:8080",
                "bad port '{bad_port}' should fall back to 8080"
            );
        }

        // LLAMA_SERVER_HOST takes precedence over LLAMA_SERVER_PORT.
        assert_eq!(
            llamacpp_server_url_from(Some("http://gpu-box:9000/"), Some("9090")),
            "http://gpu-box:9000"
        );
        assert_eq!(
            llamacpp_server_url_from(Some("gpu-box:9000"), Some("9090")),
            "http://gpu-box:9000"
        );

        // Blank or invalid LLAMA_SERVER_HOST falls back to LLAMA_SERVER_PORT.
        for bad_host in [
            "   ",
            "ftp://gpu-box:9000",
            "http://localhost:abc",
            "http://localhost:65536",
            "http://localhost:",
            "http://[::1",
        ] {
            assert_eq!(
                llamacpp_server_url_from(Some(bad_host), Some("9090")),
                "http://localhost:9090",
                "bad host '{bad_host}' should fall back to LLAMA_SERVER_PORT"
            );
        }
        assert_eq!(
            llamacpp_server_url_from(Some("http://"), Some("not-a-port")),
            "http://localhost:8080"
        );
    }

    fn serve_health_status(status_line: &'static str, body: &'static str) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind health listener");
        let addr = listener.local_addr().expect("health listener addr");
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                let mut req = Vec::new();
                let mut buf = [0u8; 1024];
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            req.extend_from_slice(&buf[..n]);
                            if req.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                    }
                }
                let is_health = req.starts_with(b"GET /health ");
                let (line, payload) = if is_health {
                    (status_line, body)
                } else {
                    ("404 Not Found", "")
                };
                let response = format!(
                    "HTTP/1.1 {line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn probe_llama_server_checks_health_endpoint_via_http() {
        let healthy = serve_health_status("200 OK", r#"{"status":"ok"}"#);
        assert!(probe_llama_server(&healthy));
        assert!(probe_llama_server(&format!("{healthy}/")));

        let loading = serve_health_status("503 Service Unavailable", r#"{"error":{"code":503}}"#);
        assert!(!probe_llama_server(&loading));

        let missing = serve_health_status("404 Not Found", "");
        assert!(!probe_llama_server(&missing));
    }

    #[test]
    fn detect_running_llama_server_uses_llama_server_host_when_binaries_absent() {
        let healthy = serve_health_status("200 OK", r#"{"status":"ok"}"#);
        let bare = healthy
            .strip_prefix("http://")
            .expect("test server uses http");

        // Uses LLAMA_SERVER_HOST (with or without scheme) instead of localhost:LLAMA_SERVER_PORT.
        assert!(detect_running_llama_server(
            false,
            Some(&healthy),
            Some("1")
        ));
        assert!(detect_running_llama_server(false, Some(bare), Some("1")));

        // Does not probe when local binaries were already found.
        assert!(!detect_running_llama_server(
            true,
            Some(&healthy),
            Some("1")
        ));
    }
}
