//! Remote GPU cluster detection and resource aggregation.
//!
//! Supports any multi-node GPU cluster (NVIDIA DGX, Lambda, RunPod,
//! bare-metal, etc.) by letting users specify node IPs and hardware
//! specs, or auto-discover them via the Ray Dashboard API.
//!
//! Config is persisted to the platform-appropriate config directory:
//! - macOS: `~/Library/Application Support/llmfit/cluster.toml`
//! - Linux: `$XDG_CONFIG_HOME/llmfit/cluster.toml` (default: `~/.config/llmfit/cluster.toml`)
//! - Windows: `%APPDATA%/llmfit/cluster.toml`

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::hardware::{GpuBackend, GpuInfo, SystemSpecs, gpu_compute_capability};

/// What the name of a config saved by Kubernetes discovery starts with.
pub const KUBERNETES_NAME_PREFIX: &str = "kubernetes:";

/// Conservative fraction of total cluster RAM assumed available for inference,
/// accounting for OS/orchestrator overhead.
const CLUSTER_AVAILABLE_RAM_FACTOR: f64 = 0.85;

/// The `cluster.toml` schema version this build reads and writes. Files
/// written before versioning have no `version` key and load as version 1.
/// Bump this when the schema changes incompatibly (for example when split
/// settings are added), so older builds refuse newer files instead of
/// misreading them.
pub const CLUSTER_CONFIG_VERSION: u32 = 1;

/// Serde helpers for `Option<GpuBackend>` using lowercase string representation.
///
/// Accepted values: `"cuda"`, `"metal"`, `"rocm"`, `"vulkan"`, `"sycl"`,
/// `"cpu_arm"`, `"cpu_x86"`, `"ascend"`, `"hailo"`.
///
/// Omit the field (or leave it out of the TOML) to let llmfit auto-detect; a
/// warning will be emitted when the backend cannot be determined unambiguously.
mod gpu_backend_opt {
    use super::GpuBackend;
    use serde::{Deserialize, Deserializer, Serializer};

    /// The name a backend is written as in `cluster.toml`.
    pub fn key(b: GpuBackend) -> &'static str {
        match b {
            GpuBackend::Cuda => "cuda",
            GpuBackend::Metal => "metal",
            GpuBackend::Rocm => "rocm",
            GpuBackend::Vulkan => "vulkan",
            GpuBackend::Sycl => "sycl",
            GpuBackend::CpuArm => "cpu_arm",
            GpuBackend::CpuX86 => "cpu_x86",
            GpuBackend::Ascend => "ascend",
            GpuBackend::Hailo => "hailo",
        }
    }

    pub fn serialize<S: Serializer>(val: &Option<GpuBackend>, s: S) -> Result<S::Ok, S::Error> {
        match val {
            None => s.serialize_none(),
            Some(b) => s.serialize_some(key(*b)),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<GpuBackend>, D::Error> {
        let s: Option<String> = Option::deserialize(d)?;
        Ok(match s.as_deref() {
            None | Some("") => None,
            Some(raw) => Some(match raw.to_lowercase().as_str() {
                "cuda" | "nvidia" => GpuBackend::Cuda,
                "metal" => GpuBackend::Metal,
                "rocm" | "amd" => GpuBackend::Rocm,
                "vulkan" => GpuBackend::Vulkan,
                "sycl" | "intel" => GpuBackend::Sycl,
                "cpu_arm" | "arm" => GpuBackend::CpuArm,
                "cpu_x86" | "x86" | "cpu" => GpuBackend::CpuX86,
                "ascend" => GpuBackend::Ascend,
                "hailo" => GpuBackend::Hailo,
                other => {
                    return Err(serde::de::Error::custom(format!(
                        "unknown GPU backend '{}'; expected one of: \
                         cuda, metal, rocm, vulkan, sycl, cpu_arm, cpu_x86, ascend, hailo",
                        other
                    )));
                }
            }),
        })
    }
}

/// Per-node hardware specs in the cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterNode {
    pub hostname: String,
    pub ip: String,
    pub gpu_name: String,
    /// VRAM per GPU on this node (NOT total for the whole node).
    /// Multiply by `gpu_count` to get total VRAM contributed by this node.
    pub gpu_vram_gb: f64,
    pub total_ram_gb: f64,
    pub cpu_cores: usize,
    #[serde(default = "default_gpu_count")]
    pub gpu_count: u32,
    /// Allocatable GPUs on this node, before subtracting what running pods
    /// hold. `None` when the source doesn't report it (Ray discovery, manual
    /// entry): `gpu_count` is then the only figure available, and a GPU grid
    /// cannot distinguish "free" from "occupied by something else" for this
    /// node. Set by Kubernetes discovery (`kube::cluster_from_kube`), where
    /// `gpu_count` holds the free count and this holds the allocatable total.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocatable_gpu_count: Option<u32>,
    #[serde(default)]
    pub unified_memory: bool,
    #[serde(default)]
    pub is_head: bool,
    /// GPU acceleration backend for this node.
    ///
    /// If unspecified or heterogeneous across nodes, CUDA is used with a warning.
    /// Set `backend = "cuda"|"rocm"|"metal"|"vulkan"` per node in your cluster
    /// TOML to suppress that warning.
    #[serde(
        default,
        with = "gpu_backend_opt",
        skip_serializing_if = "Option::is_none"
    )]
    pub backend: Option<GpuBackend>,
}

/// Aggregated cluster specifications.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterConfig {
    /// Schema version; see [`CLUSTER_CONFIG_VERSION`]. Missing means 1.
    #[serde(default = "default_config_version")]
    pub version: u32,
    pub name: String,
    pub nodes: Vec<ClusterNode>,
    pub head_ip: String,
    #[serde(default = "default_ray_port")]
    pub ray_port: u16,
}

fn default_config_version() -> u32 {
    CLUSTER_CONFIG_VERSION
}

fn default_gpu_count() -> u32 {
    1
}

fn default_ray_port() -> u16 {
    8265
}

impl ClusterConfig {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn total_gpu_count(&self) -> usize {
        self.nodes.iter().map(|n| n.gpu_count as usize).sum()
    }

    pub fn total_ram_gb(&self) -> f64 {
        self.nodes.iter().map(|n| n.total_ram_gb).sum()
    }

    /// Sum of (VRAM per GPU × GPU count) across all nodes.
    ///
    /// Note: `ClusterNode::gpu_vram_gb` is **per-GPU**, not per-node total.
    pub fn total_vram_gb(&self) -> f64 {
        self.nodes
            .iter()
            .map(|n| n.gpu_vram_gb * n.gpu_count as f64)
            .sum()
    }

    pub fn total_cpu_cores(&self) -> usize {
        self.nodes.iter().map(|n| n.cpu_cores).sum()
    }

    /// Nodes that report GPUs, in config order; all nodes when none do.
    fn gpu_nodes(&self) -> Vec<&ClusterNode> {
        let with_gpus: Vec<&ClusterNode> = self.nodes.iter().filter(|n| n.gpu_count > 0).collect();
        if with_gpus.is_empty() {
            self.nodes.iter().collect()
        } else {
            with_gpus
        }
    }

    /// True when Kubernetes discovery wrote this config, going by the name
    /// it gives one (`kubernetes:<context> (...)`).
    pub fn is_from_kubernetes(&self) -> bool {
        self.name.starts_with(KUBERNETES_NAME_PREFIX)
    }

    /// Indices of nodes that declare GPUs but have no per-GPU VRAM recorded.
    /// Ray discovery reads VRAM from the dashboard's per-GPU stats when the
    /// node reports them; otherwise a config saved via `cluster init
    /// --ray-url` has `gpu_vram_gb = 0.0` until the user fills it in.
    pub fn zero_vram_gpu_nodes(&self) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.gpu_count > 0 && n.gpu_vram_gb <= 0.0)
            .map(|(i, _)| i)
            .collect()
    }

    /// Convert cluster config into an aggregated `SystemSpecs` so the existing
    /// fit analysis pipeline works unmodified. The cluster's GPUs are presented
    /// as a single tensor-parallel pool sized by the smallest card, so on a
    /// mixed cluster `total_gpu_vram_gb` is below [`Self::total_vram_gb`].
    ///
    /// Simulation semantics (TUI Hardware Simulation, `S` key) on these
    /// aggregate specs: the VRAM field is per-GPU and applies uniformly to
    /// every GPU across all nodes, while RAM and CPU cores are cluster-wide
    /// totals. Fit and tokens/second estimates do not model interconnect
    /// overhead between nodes, so simulated multi-node throughput is
    /// optimistic. Confirming the simulation popup without edits applies the
    /// simulation availability model (90% of total RAM) rather than this
    /// aggregation's default 85% reservation.
    pub fn to_system_specs(&self) -> SystemSpecs {
        let total_ram: f64 = self.total_ram_gb();
        let total_cores: usize = self.total_cpu_cores();
        let node_count = self.nodes.len() as u32;
        let total_gpus = self.total_gpu_count() as u32;

        // GPU fields come from nodes that actually have GPUs. A CPU-only node
        // (commonly the Ray head, sorted first) must not supply the per-GPU
        // VRAM, name, backend or memory model. Fall back to all nodes only
        // when none report GPUs.
        let gpu_nodes = self.gpu_nodes();
        // Every shard runs on every GPU, so the oldest architecture decides
        // which quantization kernels the cluster can run. Report that GPU's
        // name, since kernel checks read the compute capability from it.
        let weakest = gpu_nodes
            .iter()
            // `None` sorts first: a GPU llmfit cannot identify might be the
            // oldest, so its kernel support is reported as unknown rather
            // than borrowed from a newer card.
            .min_by_key(|n| gpu_compute_capability(&n.gpu_name))
            .copied();
        let gpu_name = weakest
            .map(|n| n.gpu_name.clone())
            .unwrap_or_else(|| "Unknown".into());
        let mixed = gpu_nodes.iter().any(|n| n.gpu_name != gpu_name);
        // Tensor parallelism shards the model evenly across every GPU, so the
        // smallest card bounds what each shard can hold. Summing mixed cards
        // (2x 80 GB + 2x 24 GB = 208 GB) would overstate a pool that really
        // holds 4x 24 GB.
        let per_gpu_vram = gpu_nodes
            .iter()
            .map(|n| n.gpu_vram_gb)
            .reduce(f64::min)
            .unwrap_or(0.0);
        let usable_vram = per_gpu_vram * total_gpus as f64;

        // unified_memory is true only when ALL GPU nodes have unified memory
        // (e.g. Apple Silicon or DGX GB10 clusters where every node is
        // a system-on-chip with shared DRAM/VRAM).
        let unified_memory = !gpu_nodes.is_empty() && gpu_nodes.iter().all(|n| n.unified_memory);

        let backend = derive_cluster_backend(&gpu_nodes);

        let gpus = vec![GpuInfo {
            name: gpu_name.clone(),
            vram_gb: Some(per_gpu_vram),
            backend,
            count: total_gpus,
            unified_memory,
            // Cluster nodes report only total VRAM, not live free memory; no
            // backend to poll for a cluster-aggregated value.
            free_vram_gb: None,
            free_vram_per_card_gb: Vec::new(),
            pcie_links: Vec::new(),
        }];

        SystemSpecs {
            total_ram_gb: total_ram,
            // Use a conservative fraction — cluster OS/orchestrator (Ray, Slurm, etc.)
            // reserves meaningful overhead.
            available_ram_gb: total_ram * CLUSTER_AVAILABLE_RAM_FACTOR,
            total_cpu_cores: total_cores,
            cpu_name: format!("Cluster (×{})", nodes_label(node_count as usize)),
            // A config with no GPU nodes must not claim one; callers decide
            // whether a GPU-less cluster is usable.
            has_gpu: total_gpus > 0,
            gpu_vram_gb: Some(per_gpu_vram),
            total_gpu_vram_gb: Some(usable_vram),
            gpu_available_gb: None,
            gpu_name: Some(if mixed {
                format!("{} (×{}, mixed)", gpu_name, total_gpus)
            } else {
                format!("{} (×{})", gpu_name, total_gpus)
            }),
            gpu_count: total_gpus,
            unified_memory,
            backend,
            gpus,
            cluster_mode: true,
            cluster_node_count: node_count,
            cluster_node_gpu_counts: self
                .nodes
                .iter()
                .map(|n| n.gpu_count)
                .filter(|&n| n > 0)
                .collect(),
        }
    }

    /// The distinct backends named by GPU nodes, in config order, when there
    /// is more than one. Tensor parallelism cannot span CUDA and Metal (or any
    /// other mix), so such a cluster has no single pool to fit against. Nodes
    /// that leave `backend` unset are not counted; they fall back to CUDA with
    /// [`Self::backend_warning`].
    pub fn conflicting_backends(&self) -> Vec<&'static str> {
        let mut named: Vec<&'static str> = Vec::new();
        for backend in self.gpu_nodes().iter().filter_map(|n| n.backend) {
            let key = gpu_backend_opt::key(backend);
            if !named.contains(&key) {
                named.push(key);
            }
        }
        if named.len() > 1 { named } else { Vec::new() }
    }

    /// Hostnames of GPU nodes with no `backend` set. Ray discovery leaves it
    /// unset when the dashboard does not say which vendor the GPUs are.
    pub fn unset_backend_gpu_nodes(&self) -> Vec<&str> {
        self.nodes
            .iter()
            .filter(|n| n.gpu_count > 0 && n.backend.is_none())
            .map(|n| n.hostname.as_str())
            .collect()
    }

    /// Warning to show when the GPU nodes do not all name the same backend,
    /// in which case [`Self::to_system_specs`] assumes CUDA.
    pub fn backend_warning(&self) -> Option<String> {
        let gpu_nodes = self.gpu_nodes();
        if gpu_nodes.is_empty() || uniform_backend(&gpu_nodes).is_some() {
            return None;
        }
        Some(
            "Cluster nodes have heterogeneous or unspecified GPU backends; defaulting to CUDA. \
             Set `backend = \"cuda\"|\"rocm\"|\"metal\"|\"vulkan\"` per node in your cluster TOML to suppress this warning."
                .to_string(),
        )
    }

    // ── Config file persistence ────────────────────────────────────────────────

    /// Default config path via the platform's config directory.
    ///
    /// - macOS: `~/Library/Application Support/llmfit/cluster.toml`
    /// - Linux: `$XDG_CONFIG_HOME/llmfit/cluster.toml` (default: `~/.config/llmfit/cluster.toml`)
    /// - Windows: `%APPDATA%/llmfit/cluster.toml`
    pub fn config_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("llmfit").join("cluster.toml"))
    }

    /// Load the saved cluster config. `Ok(None)` means none is saved; an
    /// unreadable or malformed file is an error naming the file and, for
    /// TOML errors, the offending line, since users edit it by hand.
    pub fn load() -> Result<Option<Self>, String> {
        let Some(path) = Self::config_path() else {
            return Ok(None);
        };
        let content = match std::fs::read_to_string(&path) {
            Ok(content) => content,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("Failed to read {}: {}", path.display(), e)),
        };
        Self::from_toml(&content)
            .map(Some)
            .map_err(|e| format!("Invalid cluster config {}: {}", path.display(), e))
    }

    /// Parse a cluster config from TOML text.
    ///
    /// Unknown keys are rejected, so a typo such as `gpu_cout = 8` is an error
    /// instead of quietly meaning one GPU. The one exception is the top-level
    /// `interconnect` key, which older versions wrote and nothing reads.
    ///
    /// A file without `version` loads as version 1. A version this build does
    /// not know is refused before the rest of the file is read, so a newer
    /// schema is reported as such rather than as a pile of unknown keys.
    pub fn from_toml(content: &str) -> Result<Self, String> {
        let mut table: toml::Table = toml::from_str(content).map_err(|e| e.to_string())?;
        if let Some(v) = table.get("version") {
            match v.as_integer() {
                Some(n) if n == CLUSTER_CONFIG_VERSION as i64 => {}
                Some(n) if n > CLUSTER_CONFIG_VERSION as i64 => {
                    return Err(format!(
                        "cluster config version {} is newer than this llmfit supports \
                         (version {}); upgrade llmfit or re-create it with `llmfit cluster init`",
                        n, CLUSTER_CONFIG_VERSION
                    ));
                }
                _ => {
                    return Err(format!(
                        "invalid cluster config version {}; expected {}",
                        v, CLUSTER_CONFIG_VERSION
                    ));
                }
            }
        }
        if table.remove("interconnect").is_none() {
            // Parse the original text so errors keep their line and column.
            return toml::from_str(content).map_err(|e| e.to_string());
        }
        table.try_into().map_err(|e: toml::de::Error| e.to_string())
    }

    /// Save cluster config to disk.
    pub fn save(&self) -> Result<(), String> {
        let path = Self::config_path().ok_or("Could not determine config directory")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create config dir: {}", e))?;
        }
        let content =
            toml::to_string_pretty(self).map_err(|e| format!("TOML serialize error: {}", e))?;
        std::fs::write(&path, content).map_err(|e| format!("Failed to write config: {}", e))?;
        Ok(())
    }

    /// Remove saved cluster config.
    pub fn remove_config() -> Result<(), String> {
        if let Some(path) = Self::config_path()
            && path.exists()
        {
            std::fs::remove_file(&path).map_err(|e| format!("Failed to remove config: {}", e))?;
        }
        Ok(())
    }

    // ── Discovery ─────────────────────────────────────────────────────────────

    /// Try to discover cluster from Ray Dashboard API at the given head node,
    /// over plain HTTP.
    pub fn discover_from_ray(head_ip: &str, ray_port: u16) -> Result<Self, String> {
        Self::discover_from_endpoint(&RayEndpoint {
            https: false,
            host: head_ip.to_string(),
            port: ray_port,
        })
    }

    /// Discover a cluster from a Ray Dashboard URL such as
    /// `https://ray.example.com:8265`, keeping its scheme.
    pub fn discover_from_ray_url(url: &str) -> Result<Self, String> {
        Self::discover_from_endpoint(&RayEndpoint::parse(url)?)
    }

    fn discover_from_endpoint(endpoint: &RayEndpoint) -> Result<Self, String> {
        Self::discover_with_token(endpoint, ray_auth_token()?)
    }

    fn discover_with_token(endpoint: &RayEndpoint, token: Option<String>) -> Result<Self, String> {
        let head_ip = endpoint.host.as_str();
        let ray_port = endpoint.port;
        let url = format!("{}/nodes?view=summary", endpoint.base_url());

        let mut req = ureq::get(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(5)))
            .build();
        if let Some(token) = &token {
            // Ray's HTTP token auth. The token is only ever put in this
            // header: never in errors, logs or the saved config.
            req = req.header("Authorization", &format!("Bearer {}", token));
        }
        let resp = req.call().map_err(|e| match e {
            ureq::Error::StatusCode(401) => format!(
                "Ray API request to {} was rejected (401): the dashboard requires a token; \
                 set RAY_AUTH_TOKEN or RAY_AUTH_TOKEN_PATH, or run `ray get-auth-token`",
                url
            ),
            ureq::Error::StatusCode(403) => format!(
                "Ray API request to {} was rejected (403): the Ray auth token{} is not valid for this cluster",
                url,
                if token.is_some() { "" } else { " (none sent)" }
            ),
            e => format!("Ray API request to {} failed: {}", url, e),
        })?;

        let body: serde_json::Value = resp
            .into_body()
            .read_json()
            .map_err(|e| format!("Ray API JSON parse error: {}", e))?;

        // Ray /nodes?view=summary returns { "data": { "summary": [...] } }
        let nodes_data = body
            .get("data")
            .and_then(|d: &serde_json::Value| d.get("summary"))
            .and_then(|s: &serde_json::Value| s.as_array())
            .ok_or("Unexpected Ray API response format")?;

        if nodes_data.is_empty() {
            return Err("No nodes found in Ray cluster".to_string());
        }

        let nodes = parse_ray_nodes(nodes_data, head_ip);
        if nodes.is_empty() {
            return Err(no_usable_nodes_error(nodes_data));
        }

        Ok(ClusterConfig {
            version: CLUSTER_CONFIG_VERSION,
            name: format!("{}-node cluster", nodes.len()),
            head_ip: head_ip.to_string(),
            ray_port,
            nodes,
        })
    }

    /// Create a cluster config from manual node list.
    pub fn from_nodes(head_ip: &str, nodes: Vec<ClusterNode>) -> Self {
        ClusterConfig {
            version: CLUSTER_CONFIG_VERSION,
            name: format!("{}-node cluster", nodes.len()),
            head_ip: head_ip.to_string(),
            ray_port: 8265,
            nodes,
        }
    }

    /// How many nodes have at least one GPU to plan with.
    pub fn gpu_node_count(&self) -> usize {
        self.nodes.iter().filter(|node| node.gpu_count > 0).count()
    }

    /// The first `n` GPU-bearing nodes, in saved order, as a sub-cluster.
    /// `None` when `n` is zero or the cluster has fewer than `n` such nodes.
    /// Shared by `cluster plan --nodes` and the TUI's Cluster Plan page.
    /// Hostnames that more than one GPU-bearing node carries. A placement
    /// names GPUs by hostname and index, so these would be ambiguous.
    pub fn duplicate_gpu_hostnames(&self) -> Vec<String> {
        let mut seen = std::collections::BTreeSet::new();
        let mut repeated = std::collections::BTreeSet::new();
        for node in self.nodes.iter().filter(|n| n.gpu_count > 0) {
            if !seen.insert(node.hostname.as_str()) {
                repeated.insert(node.hostname.clone());
            }
        }
        repeated.into_iter().collect()
    }

    /// The GPU-bearing nodes with these hostnames, in the saved order. `Err`
    /// names the hostnames that are not GPU nodes of this cluster.
    pub fn gpu_nodes_named(&self, hostnames: &[String]) -> Result<Self, Vec<String>> {
        let unknown: Vec<String> = hostnames
            .iter()
            .filter(|h| {
                !self
                    .nodes
                    .iter()
                    .any(|n| n.gpu_count > 0 && &n.hostname == *h)
            })
            .cloned()
            .collect();
        if !unknown.is_empty() || hostnames.is_empty() {
            return Err(unknown);
        }
        let mut sub = self.clone();
        sub.nodes
            .retain(|n| n.gpu_count > 0 && hostnames.contains(&n.hostname));
        Ok(sub)
    }

    /// The pool one replica of a `tp` x `pp` layout runs on, as a cluster of
    /// its own, so the fit sizes that replica and not the whole cluster.
    ///
    /// - `pp` > 1: `pp` nodes of `tp` GPUs, one per pipeline stage.
    /// - `pp` == 1 and some node has `tp` GPUs: one node of `tp` GPUs.
    /// - otherwise the group spans nodes: the nodes with the most GPUs, as
    ///   many as it takes to supply `tp`.
    ///
    /// A replica may land on any node, so every GPU in the pool is the
    /// cluster's worst case, as in [`Self::to_system_specs`]: the smallest
    /// per-GPU VRAM, and the name of the GPU with the oldest architecture,
    /// which decides the quantization kernels every node can run.
    /// `None` when the cluster has no GPU nodes, `tp` or `pp` is 0, or `pp`
    /// asks for more stages than there are GPU nodes.
    pub fn replica_pool(&self, tp: u32, pp: u32) -> Option<Self> {
        if tp == 0 || pp == 0 {
            return None;
        }
        let gpu_nodes: Vec<&ClusterNode> = self.nodes.iter().filter(|n| n.gpu_count > 0).collect();
        // One stage per node: more stages than nodes cannot be placed, and
        // the count is unbounded input, so refuse before building anything.
        if pp > 1 && pp as usize > gpu_nodes.len() {
            return None;
        }
        let smallest = gpu_nodes
            .iter()
            .copied()
            .min_by(|a, b| a.gpu_vram_gb.total_cmp(&b.gpu_vram_gb))?;
        // `None` (a GPU llmfit cannot identify) sorts first, as in
        // `to_system_specs`: its kernel support is unknown, not borrowed.
        let weakest = gpu_nodes
            .iter()
            .copied()
            .min_by_key(|n| gpu_compute_capability(&n.gpu_name))?;
        let unified_memory = gpu_nodes.iter().all(|n| n.unified_memory);
        let node = |source: &ClusterNode, gpus: u32| ClusterNode {
            gpu_count: gpus,
            gpu_vram_gb: smallest.gpu_vram_gb,
            gpu_name: weakest.gpu_name.clone(),
            unified_memory,
            allocatable_gpu_count: None,
            ..source.clone()
        };
        let widest = gpu_nodes.iter().map(|n| n.gpu_count).max().unwrap_or(0);
        let nodes: Vec<ClusterNode> = if pp > 1 {
            (0..pp).map(|_| node(smallest, tp)).collect()
        } else if tp <= widest {
            vec![node(smallest, tp)]
        } else {
            let mut by_size = gpu_nodes.clone();
            by_size.sort_by(|a, b| {
                b.gpu_count
                    .cmp(&a.gpu_count)
                    .then_with(|| a.hostname.cmp(&b.hostname))
            });
            let mut need = tp;
            let mut spanned = Vec::new();
            for n in by_size {
                if need == 0 {
                    break;
                }
                let take = n.gpu_count.min(need);
                spanned.push(node(n, take));
                need -= take;
            }
            spanned
        };
        let mut pool = self.clone();
        pool.nodes = nodes;
        Some(pool)
    }

    pub fn first_gpu_nodes(&self, n: usize) -> Option<Self> {
        if n == 0 || self.gpu_node_count() < n {
            return None;
        }
        // Keep the saved name, head and Ray port: this is the same cluster
        // with fewer nodes, not a new one.
        let mut sub = self.clone();
        sub.nodes.retain(|node| node.gpu_count > 0);
        sub.nodes.truncate(n);
        Some(sub)
    }
}

// ── Module-level helpers ───────────────────────────────────────────────────────

/// A Ray Dashboard address parsed from user input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RayEndpoint {
    pub https: bool,
    /// Host or IP, without IPv6 brackets, so it can be compared with the
    /// `nodeManagerAddress` Ray reports.
    pub host: String,
    pub port: u16,
}

impl RayEndpoint {
    /// Parse `http://10.0.0.1:8265`, `https://ray.example.com`, a bare
    /// `10.0.0.1:9000`, or `[fd00::1]:8265`. The scheme defaults to HTTP. The
    /// port defaults to 443 for `https://` and to the Ray Dashboard port 8265
    /// otherwise; any path is ignored.
    pub fn parse(input: &str) -> Result<Self, String> {
        let raw = input.trim();
        if raw.is_empty() {
            return Err("Ray Dashboard URL is empty".to_string());
        }
        let (https, rest) = if let Some(rest) = raw.strip_prefix("https://") {
            (true, rest)
        } else {
            (false, raw.strip_prefix("http://").unwrap_or(raw))
        };
        // An explicit https:// URL without a port is almost always a TLS
        // proxy in front of the dashboard, so it gets HTTPS's port; plain
        // HTTP and bare hosts get the Ray Dashboard port.
        let default_port = if https { 443 } else { default_ray_port() };
        let authority = rest.split('/').next().unwrap_or(rest);
        let invalid = || format!("Invalid Ray Dashboard URL '{}'", input);
        let bad_port = || format!("Invalid port in Ray Dashboard URL '{}'", input);
        let parse_port = |p: &str| match p.parse::<u16>() {
            Ok(port) if port != 0 => Ok(port),
            _ => Err(bad_port()),
        };

        let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
            let (host, after) = v6.split_once(']').ok_or_else(invalid)?;
            let port = match after {
                "" => default_port,
                _ => parse_port(after.strip_prefix(':').ok_or_else(invalid)?)?,
            };
            (host, port)
        } else {
            match authority.rsplit_once(':') {
                // An unbracketed IPv6 address has several colons and no
                // unambiguous port.
                Some((host, _)) if host.contains(':') => return Err(invalid()),
                Some((host, port)) => (host, parse_port(port)?),
                None => (authority, default_port),
            }
        };
        if host.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            https,
            host: host.to_string(),
            port,
        })
    }

    /// A warning when discovery would use plain HTTP to anything but this
    /// machine. Ray's dashboard accepts job submissions, and a Ray auth token
    /// would be sent in the clear.
    pub fn insecure_warning(&self) -> Option<String> {
        if self.https || is_loopback_host(&self.host) {
            return None;
        }
        Some(format!(
            "Ray Dashboard at {} uses plain HTTP to a non-local host. The dashboard accepts job \
             submissions and any Ray auth token is sent unencrypted; prefer https://, an SSH \
             tunnel (`ray dashboard`) or a private network.",
            self.base_url()
        ))
    }

    /// `scheme://host:port`, bracketing IPv6 hosts.
    pub fn base_url(&self) -> String {
        let scheme = if self.https { "https" } else { "http" };
        if self.host.contains(':') {
            format!("{}://[{}]:{}", scheme, self.host, self.port)
        } else {
            format!("{}://{}:{}", scheme, self.host, self.port)
        }
    }
}

/// `localhost`, `127.0.0.0/8` or `::1`.
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// The Ray auth token, looked up the way Ray does: `RAY_AUTH_TOKEN`, then the
/// file named by `RAY_AUTH_TOKEN_PATH`, then `~/.ray/auth_token`.
fn ray_auth_token() -> Result<Option<String>, String> {
    resolve_ray_auth_token(
        std::env::var("RAY_AUTH_TOKEN").ok(),
        std::env::var_os("RAY_AUTH_TOKEN_PATH").map(PathBuf::from),
        dirs::home_dir().map(|h| h.join(".ray").join("auth_token")),
    )
}

/// Token precedence, split out for tests. Like Ray, an unreadable or empty
/// `RAY_AUTH_TOKEN_PATH` is an error rather than a silent fallback, while a
/// missing default file just means no token. Whitespace is trimmed. Errors
/// name the file, never its contents.
fn resolve_ray_auth_token(
    env_token: Option<String>,
    env_path: Option<PathBuf>,
    default_path: Option<PathBuf>,
) -> Result<Option<String>, String> {
    if let Some(t) = env_token.map(|t| t.trim().to_string())
        && !t.is_empty()
    {
        return Ok(Some(t));
    }
    if let Some(path) = env_path {
        let t = std::fs::read_to_string(&path)
            .map_err(|e| format!("RAY_AUTH_TOKEN_PATH {}: {}", path.display(), e))?;
        let t = t.trim();
        if t.is_empty() {
            return Err(format!("RAY_AUTH_TOKEN_PATH {} is empty", path.display()));
        }
        return Ok(Some(t.to_string()));
    }
    Ok(default_path
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty()))
}

/// GPU model and per-GPU VRAM from a node's dashboard `gpus` stats (Ray's
/// reporter `GpuUtilizationInfo`: `name`, and `memoryTotal` in MiB): the
/// oldest card's name and the smallest card's VRAM. A node whose cards
/// report a name but no memory total gets the name with 0 GB.
/// `None` when the node reports no GPU stats at all.
fn ray_node_gpu_stats(node: &serde_json::Value) -> Option<(String, f64)> {
    let gpus: Vec<(String, f64)> = node
        .get("gpus")?
        .as_array()?
        .iter()
        .filter_map(|g| {
            let name = g.get("name")?.as_str()?.trim();
            let mib = g
                .get("memoryTotal")
                .or_else(|| g.get("memory_total"))
                .and_then(|m| m.as_f64())
                .unwrap_or(0.0);
            (!name.is_empty()).then(|| (name.to_string(), mib.max(0.0) / 1024.0))
        })
        .collect();
    // A node records one GPU name and one per-GPU VRAM, so on a node with
    // mixed cards take each from the weakest card: the oldest architecture
    // (an unrecognised card counts as oldest, as for the whole cluster)
    // bounds kernel support, and the smallest reported memory bounds each
    // shard. A card that reports only its name (some unified-memory parts)
    // still names the GPU, with VRAM left 0.
    let name = gpus
        .iter()
        .min_by_key(|g| gpu_compute_capability(&g.0))?
        .0
        .clone();
    let vram = gpus
        .iter()
        .map(|g| g.1)
        .filter(|&v| v > 0.0)
        .reduce(f64::min)
        .unwrap_or(0.0);
    Some((name, vram))
}

/// A node's logical resources. The dashboard nests them under
/// `raylet.resourcesTotal` (from `GcsNodeInfo`); a top-level `resources`
/// map is accepted too.
fn ray_node_resource(node: &serde_json::Value, key: &str) -> Option<f64> {
    node.get("raylet")
        .and_then(|r| r.get("resourcesTotal"))
        .or_else(|| node.get("resources"))
        .and_then(|r| r.get(key))
        .and_then(|v| v.as_f64())
}

/// The node's address: Ray's `raylet.nodeManagerAddress`, else the
/// dashboard agent's top-level `ip`.
fn ray_node_ip(node: &serde_json::Value) -> Option<String> {
    node.get("raylet")
        .and_then(|r| r.get("nodeManagerAddress"))
        .or_else(|| node.get("ip"))
        .and_then(|a| a.as_str())
        .filter(|a| !a.is_empty())
        .map(str::to_string)
}

/// Whether a summary entry is a live node. Ray keeps DEAD nodes in the
/// summary until they age out. An entry with no `raylet.state` (older Ray,
/// or hand-built input) counts as live; otherwise the state must be the
/// string `ALIVE`, so a null or non-string state is not live.
fn ray_node_is_alive(node: &serde_json::Value) -> bool {
    match node.get("raylet").and_then(|r| r.get("state")) {
        None => true,
        Some(state) => state
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("ALIVE")),
    }
}

/// The error for a summary that yielded no usable nodes: say whether the
/// nodes were all dead or were live but reported no address.
fn no_usable_nodes_error(nodes_data: &[serde_json::Value]) -> String {
    let live = nodes_data.iter().filter(|n| ray_node_is_alive(n)).count();
    if live == 0 {
        "No live nodes found in Ray cluster".to_string()
    } else {
        format!(
            "Ray reports {} live node{} but none has an address (raylet.nodeManagerAddress or ip)",
            live,
            if live == 1 { "" } else { "s" }
        )
    }
}

/// Turn Ray `/nodes?view=summary` entries into cluster nodes, head first.
///
/// Ray lists a `GPU` resource only on nodes that have GPUs, so a missing key
/// means zero GPUs (a CPU-only head node is common). The GPU model and
/// per-GPU VRAM come from the node's `gpus` stats when present; otherwise
/// `gpu_vram_gb` is left at 0.0 for the caller to fill in. RAM is the
/// physical total (`mem[0]`, bytes) when reported, since Ray's logical
/// `memory` resource is only the share it schedules tasks against.
fn parse_ray_nodes(nodes_data: &[serde_json::Value], head_ip: &str) -> Vec<ClusterNode> {
    let node_ip = ray_node_ip;
    // Only live nodes contribute resources. An entry with no address at all
    // cannot be told apart from the head, so it is dropped rather than given
    // the head's IP.
    let nodes_data: Vec<&serde_json::Value> = nodes_data
        .iter()
        .filter(|n| ray_node_is_alive(n))
        .filter(|n| node_ip(n).is_some())
        .collect();
    // Head is the node whose address matches `head_ip`, else the one Ray
    // flags as head (a hostname or proxy URL won't match an IP). Ray does
    // not order nodes, so fall back to the first entry only when neither
    // matches.
    let head_index = nodes_data
        .iter()
        .position(|n| node_ip(n).as_deref() == Some(head_ip))
        .or_else(|| {
            nodes_data.iter().position(|n| {
                n.get("raylet")
                    .and_then(|r| r.get("isHeadNode"))
                    .and_then(|h| h.as_bool())
                    == Some(true)
            })
        })
        .unwrap_or(0);

    let mut nodes = Vec::new();

    for (i, node) in nodes_data.iter().enumerate() {
        let default_hostname = format!("node-{}", i + 1);

        let ip = node_ip(node).expect("filtered to nodes with an address");

        let hostname = node
            .get("hostname")
            .and_then(|h: &serde_json::Value| h.as_str())
            .unwrap_or(&default_hostname)
            .to_string();

        let gpu_count = ray_node_resource(node, "GPU").unwrap_or(0.0);

        let memory_bytes = node
            .get("mem")
            .and_then(|m| m.get(0))
            .and_then(|m| m.as_f64())
            .filter(|&b| b > 0.0)
            .or_else(|| ray_node_resource(node, "memory"))
            .unwrap_or(0.0);

        let total_ram = if memory_bytes > 0.0 {
            memory_bytes / (1024.0 * 1024.0 * 1024.0)
        } else {
            0.0
        };

        // The machine's real core count from the summary's `cpus`
        // ([logical, physical]; the logical count honours cgroup limits).
        // Ray's `CPU` resource is only what it schedules on (`ray start --num-cpus 4` reports 4 on a
        // 32-thread box). Logical matches what local detection reports.
        let cpu_cores = ray_node_logical_cpus(node)
            .or_else(|| ray_node_resource(node, "CPU").map(|c| c as usize))
            .unwrap_or(0);

        let is_head = i == head_index;

        let gpu_count_u32 = gpu_count as u32;
        // Only nodes Ray schedules GPUs on take the stats; without them the
        // VRAM stays 0.0 and the caller asks for it.
        let (gpu_name, gpu_vram_gb) = ray_node_gpu_stats(node)
            .filter(|_| gpu_count_u32 > 0)
            .unwrap_or_else(|| ("GPU".to_string(), 0.0));
        nodes.push(ClusterNode {
            hostname,
            ip,
            gpu_name,
            gpu_vram_gb,
            total_ram_gb: total_ram,
            cpu_cores,
            gpu_count: gpu_count_u32,
            // Ray's dashboard has no allocatable-vs-free distinction.
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head,
            // Ray has no backend field; infer it from the GPU stats or
            // accelerator type when they name a vendor, else leave it unset
            // so `cluster init` asks the user to fill it in.
            backend: (gpu_count_u32 > 0)
                .then(|| infer_ray_node_backend(node))
                .flatten(),
        });
    }

    // Sort: head first, then by hostname
    nodes.sort_by(|a, b| b.is_head.cmp(&a.is_head).then(a.hostname.cmp(&b.hostname)));
    nodes
}

/// The node's logical CPU count from the summary's `cpus` field
/// (`[logical, physical]`), when reported and positive.
fn ray_node_logical_cpus(node: &serde_json::Value) -> Option<usize> {
    node.get("cpus")
        .and_then(|c| c.get(0))
        .and_then(|c| c.as_u64())
        .filter(|&c| c > 0)
        .map(|c| c as usize)
}

/// Which GPU vendor a name or Ray accelerator type names, if any.
fn backend_from_gpu_label(label: &str) -> Option<GpuBackend> {
    let l = label.to_lowercase();
    const AMD: [&str; 3] = ["amd", "radeon", "instinct"];
    const NVIDIA: [&str; 8] = [
        "nvidia", "tesla", "geforce", "quadro", "rtx", "gb10", "gh200", "dgx",
    ];
    if AMD.iter().any(|k| l.contains(k)) {
        Some(GpuBackend::Rocm)
    } else if NVIDIA.iter().any(|k| l.contains(k)) {
        Some(GpuBackend::Cuda)
    } else {
        None
    }
}

/// NVIDIA accelerator types as Ray's `ray.util.accelerators` spells them in
/// `accelerator_type:<type>` resources (without a vendor prefix).
const RAY_NVIDIA_ACCELERATOR_TYPES: &[&str] = &[
    "V100", "P100", "T4", "P4", "K80", "A10G", "A10", "A30", "A40", "A100", "A800", "L4", "L20",
    "L40", "L40S", "H20", "H100", "H200", "H800", "B100", "B200", "B300", "GB200", "GB300",
];

/// Infer a node's GPU backend from what Ray reports: the per-GPU stat names
/// (`gpus[].name`, from NVML or AMD SMI) and `accelerator_type:*` resource
/// keys. Returns `None` when they are absent or name no known vendor, or
/// when they disagree, rather than guessing CUDA.
fn infer_ray_node_backend(node: &serde_json::Value) -> Option<GpuBackend> {
    let mut labels: Vec<String> = node
        .get("gpus")
        .and_then(|g| g.as_array())
        .into_iter()
        .flatten()
        .filter_map(|g| g.get("name")?.as_str().map(str::to_string))
        .collect();
    let resources = node
        .get("raylet")
        .and_then(|r| r.get("resourcesTotal"))
        .or_else(|| node.get("resources"))
        .and_then(|r| r.as_object());
    if let Some(resources) = resources {
        labels.extend(
            resources
                .keys()
                .filter_map(|k| k.strip_prefix("accelerator_type:"))
                .map(|t| {
                    // Ray names NVIDIA types without the vendor ("A100",
                    // "H100", "A100-80G"); AMD and Intel types carry it.
                    let model = t.split('-').next().unwrap_or(t);
                    if RAY_NVIDIA_ACCELERATOR_TYPES.contains(&model) {
                        format!("NVIDIA {t}")
                    } else {
                        t.to_string()
                    }
                }),
        );
    }
    let mut found: Option<GpuBackend> = None;
    for backend in labels.iter().filter_map(|l| backend_from_gpu_label(l)) {
        match found {
            None => found = Some(backend),
            Some(b) if b == backend => {}
            Some(_) => return None,
        }
    }
    found
}

/// "1 node" / "3 nodes".
pub fn nodes_label(count: usize) -> String {
    format!("{} node{}", count, if count == 1 { "" } else { "s" })
}

/// One node's GPU usage for a chosen TP/PP layout, for the Cluster TUI's GPU
/// grid. Pure function over the already-loaded node list; no fit/model
/// knowledge, so it is cheap enough to call fresh on every frame redraw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeGpuUsage {
    pub hostname: String,
    pub gpu_count: u32,
    pub allocatable_gpu_count: Option<u32>,
    /// GPUs on this node the layout would occupy.
    pub used: u32,
}

/// Which GPUs on each node a tensor-parallel (`tp_size`) / pipeline-parallel
/// (`pp_size`) layout would occupy, walking `nodes` in their existing
/// (hostname-sorted) order.
///
/// `pp_size <= 1`: a single TP group spans the flat pool of every GPU in the
/// cluster, the way the TP-only branch of `ModelFit::analyze_inner`'s cluster
/// path already models it (no node-boundary awareness; it treats
/// `system.gpu_count` as one pool — see `fit.rs`'s cluster branch). GPUs are
/// consumed from nodes in order until `tp_size` are assigned.
///
/// `pp_size > 1`: one pipeline stage per node, each stage a `tp_size`-wide TP
/// group confined to its own node (mirrors `pipeline_layout`'s node-local TP
/// assumption, which requires `tp_size` to divide evenly into a node's GPU
/// count). The first `pp_size` GPU-bearing nodes each get `used = tp_size`;
/// later nodes get `used = 0`.
pub fn node_gpu_usage(nodes: &[ClusterNode], tp_size: u32, pp_size: u32) -> Vec<NodeGpuUsage> {
    let mut remaining_tp = tp_size.max(1);
    let mut remaining_stages = pp_size.max(1);
    nodes
        .iter()
        .map(|n| {
            let used = if pp_size > 1 {
                if n.gpu_count > 0 && remaining_stages > 0 {
                    remaining_stages -= 1;
                    tp_size.min(n.gpu_count)
                } else {
                    0
                }
            } else {
                let used = remaining_tp.min(n.gpu_count);
                remaining_tp -= used;
                used
            };
            NodeGpuUsage {
                hostname: n.hostname.clone(),
                gpu_count: n.gpu_count,
                allocatable_gpu_count: n.allocatable_gpu_count,
                used,
            }
        })
        .collect()
}

/// The backend every node names, or `None` when any node leaves it unset or
/// two nodes disagree.
fn uniform_backend(nodes: &[&ClusterNode]) -> Option<GpuBackend> {
    let first = nodes.first()?.backend?;
    nodes
        .iter()
        .all(|n| n.backend == Some(first))
        .then_some(first)
}

/// Derive the GPU backend for the whole cluster from per-node `backend` fields:
/// the shared backend when all nodes agree, otherwise CUDA. Callers surface
/// the fallback through [`ClusterConfig::backend_warning`].
pub(crate) fn derive_cluster_backend(nodes: &[&ClusterNode]) -> GpuBackend {
    uniform_backend(nodes).unwrap_or(GpuBackend::Cuda)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool_node(hostname: &str, gpu_count: u32, gpu_vram_gb: f64) -> ClusterNode {
        ClusterNode {
            hostname: hostname.to_string(),
            ip: hostname.to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb,
            total_ram_gb: 512.0,
            cpu_cores: 64,
            gpu_count,
            allocatable_gpu_count: Some(8),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        }
    }

    /// A replica's pool is just the GPUs that replica would use, each at
    /// the smallest per-GPU VRAM in the cluster.
    #[test]
    fn replica_pool_is_shaped_like_one_replica() {
        let cluster = ClusterConfig::from_nodes(
            "h",
            vec![
                pool_node("head", 0, 0.0),
                pool_node("a", 8, 179.0),
                pool_node("b", 7, 160.0),
            ],
        );
        let shape = |tp, pp| {
            cluster
                .replica_pool(tp, pp)
                .expect("pool")
                .nodes
                .iter()
                .map(|n| (n.gpu_count, n.gpu_vram_gb))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(4, 1), vec![(4, 160.0)]);
        assert_eq!(shape(4, 2), vec![(4, 160.0), (4, 160.0)]);
        // Wider than any node: the largest nodes, trimmed to the group.
        assert_eq!(shape(12, 1), vec![(8, 160.0), (4, 160.0)]);
        let specs = cluster.replica_pool(4, 2).unwrap().to_system_specs();
        assert_eq!(
            (specs.gpu_count, specs.cluster_node_gpu_counts.clone()),
            (8, vec![4, 4])
        );
        assert!(cluster.replica_pool(0, 1).is_none());
        // More stages than GPU nodes, however many: refused, nothing built.
        assert!(cluster.replica_pool(1, 3).is_none());
        assert!(cluster.replica_pool(1, u32::MAX).is_none());
        assert!(
            ClusterConfig::from_nodes("h", vec![pool_node("head", 0, 0.0)])
                .replica_pool(1, 1)
                .is_none()
        );
    }

    /// A replica can land on any node, so its pool carries the oldest GPU's
    /// name (which decides kernel support) as well as the smallest VRAM,
    /// even when those belong to different nodes.
    #[test]
    fn replica_pool_reports_the_weakest_gpu_of_a_mixed_cluster() {
        let mut t4 = pool_node("old", 4, 16.0);
        t4.gpu_name = "Tesla T4".to_string();
        let mut v100 = pool_node("older", 4, 32.0);
        v100.gpu_name = "Tesla V100".to_string();
        let cluster = ClusterConfig::from_nodes("h", vec![t4, v100]);
        let whole = cluster.to_system_specs();
        for (tp, pp) in [(1, 1), (4, 1), (2, 2), (8, 1)] {
            let pool = cluster
                .replica_pool(tp, pp)
                .expect("pool")
                .to_system_specs();
            assert_eq!(pool.gpus[0].name, whole.gpus[0].name, "tp={tp} pp={pp}");
            assert_eq!(pool.gpu_vram_gb, whole.gpu_vram_gb, "tp={tp} pp={pp}");
        }
        assert_eq!(whole.gpus[0].name, "Tesla V100");
        assert_eq!(whole.gpu_vram_gb, Some(16.0));
    }

    #[test]
    fn duplicate_gpu_hostnames_are_named_once_each() {
        let cluster = ClusterConfig::from_nodes(
            "h",
            vec![
                pool_node("worker", 8, 179.0),
                pool_node("worker", 8, 179.0),
                pool_node("worker", 8, 179.0),
                pool_node("other", 8, 179.0),
                pool_node("head", 0, 0.0),
                pool_node("head", 0, 0.0),
            ],
        );
        assert_eq!(
            cluster.duplicate_gpu_hostnames(),
            vec!["worker".to_string()]
        );
        assert!(
            ClusterConfig::from_nodes("h", vec![pool_node("a", 8, 179.0)])
                .duplicate_gpu_hostnames()
                .is_empty()
        );
    }

    #[test]
    fn gpu_nodes_named_keeps_saved_order_and_names_strangers() {
        let cluster = ClusterConfig::from_nodes(
            "h",
            vec![
                pool_node("head", 0, 0.0),
                pool_node("a", 8, 179.0),
                pool_node("b", 7, 179.0),
            ],
        );
        let picked = cluster
            .gpu_nodes_named(&["b".to_string(), "a".to_string()])
            .expect("both are GPU nodes");
        let hosts: Vec<&str> = picked.nodes.iter().map(|n| n.hostname.as_str()).collect();
        assert_eq!(hosts, ["a", "b"]);
        // A CPU-only node and an unknown name are both refused, by name.
        assert_eq!(
            cluster
                .gpu_nodes_named(&["a".to_string(), "head".to_string(), "zz".to_string()])
                .unwrap_err(),
            vec!["head".to_string(), "zz".to_string()]
        );
        assert!(cluster.gpu_nodes_named(&[]).is_err());
    }

    // ─────────────────────────────────────────────────────────────────────────
    // ClusterConfig — totals and spec conversion
    // ─────────────────────────────────────────────────────────────────────────

    fn make_test_cluster() -> ClusterConfig {
        ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                ClusterNode {
                    hostname: "node-1".to_string(),
                    ip: "10.0.0.1".to_string(),
                    gpu_name: "A100".to_string(),
                    gpu_vram_gb: 80.0,
                    total_ram_gb: 256.0,
                    cpu_cores: 64,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: false,
                    is_head: true,
                    backend: None,
                },
                ClusterNode {
                    hostname: "node-2".to_string(),
                    ip: "10.0.0.2".to_string(),
                    gpu_name: "A100".to_string(),
                    gpu_vram_gb: 80.0,
                    total_ram_gb: 256.0,
                    cpu_cores: 64,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: false,
                    is_head: false,
                    backend: None,
                },
            ],
        )
    }

    #[test]
    fn test_cluster_totals() {
        let cluster = make_test_cluster();
        assert_eq!(cluster.node_count(), 2);
        assert_eq!(cluster.total_gpu_count(), 2);
        assert!((cluster.total_vram_gb() - 160.0).abs() < 0.01);
        assert!((cluster.total_ram_gb() - 512.0).abs() < 0.01);
        assert_eq!(cluster.total_cpu_cores(), 128);
    }

    #[test]
    fn test_cluster_to_system_specs() {
        let cluster = make_test_cluster();
        let specs = cluster.to_system_specs();
        assert!(specs.cluster_mode);
        assert_eq!(specs.cluster_node_count, 2);
        assert!(specs.has_gpu);
        assert!((specs.total_gpu_vram_gb.unwrap() - 160.0).abs() < 0.01);
        assert_eq!(specs.gpu_count, 2);
        assert_eq!(specs.cluster_node_gpu_counts, vec![1, 1]);
        assert_eq!(specs.cluster_min_gpus_per_node(), Some(1));
    }

    /// A CPU-only node (such as a Ray head) holds no pipeline stage, so it
    /// is left out of the per-node GPU counts; mixed nodes use the minimum.
    #[test]
    fn test_cluster_per_node_gpu_counts_skip_cpu_only_nodes() {
        let mut cluster = make_test_cluster();
        cluster.nodes[0].gpu_count = 4;
        let mut head = cluster.nodes[1].clone();
        head.gpu_count = 0;
        head.gpu_vram_gb = 0.0;
        cluster.nodes.insert(0, head);
        let specs = cluster.to_system_specs();
        assert_eq!(specs.cluster_node_count, 3);
        assert_eq!(specs.cluster_node_gpu_counts, vec![4, 1]);
        assert_eq!(specs.cluster_min_gpus_per_node(), Some(1));
    }

    #[test]
    fn test_cluster_serialization_roundtrip() {
        let cluster = make_test_cluster();
        let toml_str = toml::to_string_pretty(&cluster).unwrap();
        let loaded: ClusterConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(loaded.node_count(), cluster.node_count());
        assert!((loaded.total_vram_gb() - cluster.total_vram_gb()).abs() < 0.01);
    }

    /// `total_vram_gb()` multiplies per-GPU VRAM by each node's `gpu_count`;
    /// summing `gpu_vram_gb` alone would count one GPU per node.
    #[test]
    fn test_total_vram_counts_all_gpus_per_node() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![ClusterNode {
                hostname: "dgx".to_string(),
                ip: "10.0.0.1".to_string(),
                gpu_name: "H100".to_string(),
                gpu_vram_gb: 80.0,
                total_ram_gb: 2000.0,
                cpu_cores: 128,
                gpu_count: 8, // 8 × 80 GB = 640 GB
                allocatable_gpu_count: None,
                unified_memory: false,
                is_head: true,
                backend: None,
            }],
        );
        assert!(
            (cluster.total_vram_gb() - 640.0).abs() < 0.01,
            "expected 8 × 80 = 640 GB, got {}",
            cluster.total_vram_gb()
        );
        let specs = cluster.to_system_specs();
        assert!(
            (specs.total_gpu_vram_gb.unwrap() - 640.0).abs() < 0.01,
            "SystemSpecs total_gpu_vram_gb should reflect gpu_count multiplier"
        );
    }

    /// unified_memory: true only when ALL nodes have unified_memory = true.
    #[test]
    fn test_unified_memory_all_nodes() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                ClusterNode {
                    hostname: "m4-1".to_string(),
                    ip: "10.0.0.1".to_string(),
                    gpu_name: "Apple M4 Max".to_string(),
                    gpu_vram_gb: 128.0,
                    total_ram_gb: 128.0,
                    cpu_cores: 16,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: true,
                    is_head: true,
                    backend: None,
                },
                ClusterNode {
                    hostname: "m4-2".to_string(),
                    ip: "10.0.0.2".to_string(),
                    gpu_name: "Apple M4 Max".to_string(),
                    gpu_vram_gb: 128.0,
                    total_ram_gb: 128.0,
                    cpu_cores: 16,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: true,
                    is_head: false,
                    backend: None,
                },
            ],
        );
        let specs = cluster.to_system_specs();
        assert!(
            specs.unified_memory,
            "all-unified cluster should report unified_memory: true"
        );
    }

    /// unified_memory: false when even one node lacks unified memory.
    #[test]
    fn test_mixed_unified_memory() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                ClusterNode {
                    hostname: "mac".to_string(),
                    ip: "10.0.0.1".to_string(),
                    gpu_name: "Apple M4".to_string(),
                    gpu_vram_gb: 128.0,
                    total_ram_gb: 128.0,
                    cpu_cores: 16,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: true,
                    is_head: true,
                    backend: None,
                },
                ClusterNode {
                    hostname: "dgx".to_string(),
                    ip: "10.0.0.2".to_string(),
                    gpu_name: "H100".to_string(),
                    gpu_vram_gb: 80.0,
                    total_ram_gb: 512.0,
                    cpu_cores: 64,
                    gpu_count: 1,
                    allocatable_gpu_count: None,
                    unified_memory: false,
                    is_head: false,
                    backend: None,
                },
            ],
        );
        let specs = cluster.to_system_specs();
        assert!(
            !specs.unified_memory,
            "mixed-unified cluster should NOT report unified_memory: true"
        );
    }

    /// Serde roundtrip for ClusterNode.backend (new optional field).
    #[test]
    fn test_backend_serde_roundtrip() {
        let mut cluster = make_test_cluster();
        cluster.nodes[0].backend = Some(GpuBackend::Rocm);
        // Serialized TOML should include the backend field for node-1 only
        let toml_str = toml::to_string_pretty(&cluster).unwrap();
        assert!(
            toml_str.contains("backend"),
            "serialized TOML should include backend field when set"
        );
        let loaded: ClusterConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(
            loaded.nodes[0].backend,
            Some(GpuBackend::Rocm),
            "ROCm backend should survive TOML roundtrip"
        );
        assert_eq!(
            loaded.nodes[1].backend, None,
            "node without backend should deserialize as None"
        );
    }

    /// The Hailo NPU backend must be accepted in `cluster.toml` and survive
    /// a round trip (issue #154).
    #[test]
    fn test_backend_hailo_roundtrip() {
        let mut cluster = make_test_cluster();
        cluster.nodes[0].backend = Some(GpuBackend::Hailo);
        let toml_str = toml::to_string_pretty(&cluster).unwrap();
        assert!(
            toml_str.contains("hailo"),
            "serialized TOML should name the hailo backend"
        );
        let loaded: ClusterConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(
            loaded.nodes[0].backend,
            Some(GpuBackend::Hailo),
            "Hailo backend should survive TOML roundtrip"
        );
    }

    /// Existing TOML without a backend field should parse cleanly (backward compat).
    #[test]
    fn test_backend_missing_in_toml_is_none() {
        let toml_str = r#"
name = "2-node cluster"
head_ip = "10.0.0.1"
ray_port = 8265
interconnect = "ethernet"

[[nodes]]
hostname = "node-1"
ip = "10.0.0.1"
gpu_name = "A100"
gpu_vram_gb = 80.0
total_ram_gb = 256.0
cpu_cores = 64
gpu_count = 1
is_head = true
"#;
        let cluster: ClusterConfig =
            ClusterConfig::from_toml(toml_str).expect("should parse without backend field");
        assert_eq!(cluster.nodes[0].backend, None);
    }

    const ONE_NODE_BODY: &str = r#"
name = "1-node cluster"
head_ip = "10.0.0.1"

[[nodes]]
hostname = "node-1"
ip = "10.0.0.1"
gpu_name = "H100"
gpu_vram_gb = 80.0
total_ram_gb = 512.0
cpu_cores = 64
"#;

    /// Files written before versioning load as version 1, and saved files
    /// carry `version = 1` at the top.
    #[test]
    fn test_unversioned_config_loads_as_v1_and_saves_version() {
        let cluster = ClusterConfig::from_toml(ONE_NODE_BODY).expect("unversioned file loads");
        assert_eq!(cluster.version, 1);
        let out = toml::to_string_pretty(&cluster).unwrap();
        assert!(out.starts_with("version = 1\n"), "got:\n{}", out);
        let round = ClusterConfig::from_toml(&out).expect("round-trips");
        assert_eq!(round.version, 1);
    }

    #[test]
    fn test_explicit_v1_config_loads() {
        let toml_str = format!("version = 1\n{}", ONE_NODE_BODY);
        assert_eq!(ClusterConfig::from_toml(&toml_str).unwrap().version, 1);
    }

    /// A newer schema is refused with a clear message, even when it also has
    /// keys this build does not know.
    #[test]
    fn test_future_config_version_is_refused_clearly() {
        let toml_str = format!("version = 2\nsplit = \"pp\"\n{}", ONE_NODE_BODY);
        let err = ClusterConfig::from_toml(&toml_str).unwrap_err();
        assert!(err.contains("version 2 is newer"), "got: {}", err);
        assert!(err.contains("upgrade llmfit"), "got: {}", err);
    }

    #[test]
    fn test_invalid_config_version_is_refused() {
        for bad in ["version = 0", "version = \"one\""] {
            let toml_str = format!("{}\n{}", bad, ONE_NODE_BODY);
            let err = ClusterConfig::from_toml(&toml_str).unwrap_err();
            assert!(
                err.contains("invalid cluster config version"),
                "got: {}",
                err
            );
        }
    }

    /// Versioning does not loosen unknown-key rejection.
    #[test]
    fn test_versioned_config_still_rejects_unknown_keys() {
        let toml_str = format!("version = 1\ngpu_cout = 8\n{}", ONE_NODE_BODY);
        assert!(ClusterConfig::from_toml(&toml_str).is_err());
    }

    /// Serve one canned HTTP response on a loopback port and hand back the
    /// raw request that arrived, so discovery can be tested end to end.
    fn serve_once(status: &str, body: &str) -> (RayEndpoint, std::thread::JoinHandle<String>) {
        serve_once_within(status, body, std::time::Duration::from_secs(10))
    }

    /// [`serve_once`] with an explicit bound on how long the server waits
    /// for the client to connect and send its request.
    fn serve_once_within(
        status: &str,
        body: &str,
        timeout: std::time::Duration,
    ) -> (RayEndpoint, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let response = format!(
            "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            status,
            body.len(),
            body
        );
        let handle = std::thread::spawn(move || {
            // Bounded waits: a client bug that never connects or never
            // finishes its request fails the test instead of hanging it.
            listener.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + timeout;
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "mock Ray server: no client connected within {:?}",
                            timeout
                        );
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(e) => panic!("mock Ray server accept failed: {}", e),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream.set_read_timeout(Some(timeout)).unwrap();
            stream.set_write_timeout(Some(timeout)).unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            stream.write_all(response.as_bytes()).unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        });
        let endpoint = RayEndpoint {
            https: false,
            host: "127.0.0.1".to_string(),
            port,
        };
        (endpoint, handle)
    }

    #[test]
    fn discovery_sends_bearer_token_and_parses_the_summary() {
        let body = include_str!("../tests/fixtures/ray/nodes_summary.json");
        let (ep, server) = serve_once("200 OK", body);
        let cfg = ClusterConfig::discover_with_token(&ep, Some("s3cret-tok".into())).unwrap();
        let request = server.join().unwrap();
        assert!(
            request.starts_with("GET /nodes?view=summary "),
            "{}",
            request
        );
        assert!(
            request
                .lines()
                .any(|l| l.eq_ignore_ascii_case("authorization: Bearer s3cret-tok")),
            "{}",
            request
        );
        assert_eq!(cfg.node_count(), 3);
        // The token is only in the request, never in the saved config.
        assert!(!toml::to_string(&cfg).unwrap().contains("s3cret-tok"));
    }

    #[test]
    fn discovery_without_token_sends_no_auth_header() {
        let body = include_str!("../tests/fixtures/ray/nodes_summary.json");
        let (ep, server) = serve_once("200 OK", body);
        ClusterConfig::discover_with_token(&ep, None).unwrap();
        let request = server.join().unwrap();
        assert!(
            !request.to_lowercase().contains("authorization:"),
            "{}",
            request
        );
    }

    #[test]
    fn discovery_explains_401_and_403_without_leaking_the_token() {
        let (ep, server) = serve_once("401 Unauthorized", "");
        let err = ClusterConfig::discover_with_token(&ep, None).unwrap_err();
        server.join().unwrap();
        assert!(
            err.contains("(401)") && err.contains("RAY_AUTH_TOKEN"),
            "{}",
            err
        );

        let (ep, server) = serve_once("403 Forbidden", "");
        let err = ClusterConfig::discover_with_token(&ep, Some("s3cret-tok".into())).unwrap_err();
        server.join().unwrap();
        assert!(
            err.contains("(403)") && err.contains("not valid"),
            "{}",
            err
        );
        assert!(!err.contains("s3cret-tok"), "{}", err);

        let (ep, server) = serve_once("403 Forbidden", "");
        let err = ClusterConfig::discover_with_token(&ep, None).unwrap_err();
        server.join().unwrap();
        assert!(err.contains("(none sent)"), "{}", err);
    }

    #[test]
    fn mock_server_fails_instead_of_hanging_when_no_client_connects() {
        let (_ep, server) =
            serve_once_within("200 OK", "{}", std::time::Duration::from_millis(100));
        assert!(server.join().is_err(), "the mock server should give up");
    }

    #[test]
    fn discovery_tells_dead_nodes_apart_from_nodes_without_an_address() {
        let dead = r#"{"data":{"summary":[
            {"hostname":"a","raylet":{"state":"DEAD","nodeManagerAddress":"10.0.0.2"}}
        ]}}"#;
        let (ep, server) = serve_once("200 OK", dead);
        let err = ClusterConfig::discover_with_token(&ep, None).unwrap_err();
        server.join().unwrap();
        assert_eq!(err, "No live nodes found in Ray cluster");

        let no_addr = r#"{"data":{"summary":[
            {"hostname":"a","raylet":{"state":"ALIVE"}},
            {"hostname":"b","raylet":{"state":"ALIVE","nodeManagerAddress":""}}
        ]}}"#;
        let (ep, server) = serve_once("200 OK", no_addr);
        let err = ClusterConfig::discover_with_token(&ep, None).unwrap_err();
        server.join().unwrap();
        assert!(
            err.contains("2 live nodes") && err.contains("none has an address"),
            "{}",
            err
        );
    }

    #[test]
    fn only_alive_or_missing_raylet_state_counts_as_live() {
        let summary = serde_json::json!([
            { "hostname": "alive", "raylet": { "state": "ALIVE", "nodeManagerAddress": "10.0.0.1" } },
            { "hostname": "no-state", "raylet": { "nodeManagerAddress": "10.0.0.2" } },
            { "hostname": "dead", "raylet": { "state": "DEAD", "nodeManagerAddress": "10.0.0.3" } },
            { "hostname": "numeric", "raylet": { "state": 1, "nodeManagerAddress": "10.0.0.4" } },
            { "hostname": "bool", "raylet": { "state": true, "nodeManagerAddress": "10.0.0.5" } },
            { "hostname": "null", "raylet": { "state": null, "nodeManagerAddress": "10.0.0.6" } }
        ]);
        let nodes = parse_ray_nodes(summary.as_array().unwrap(), "10.0.0.1");
        let mut names: Vec<&str> = nodes.iter().map(|n| n.hostname.as_str()).collect();
        names.sort();
        assert_eq!(names, ["alive", "no-state"]);
    }

    fn temp_token_file(name: &str, contents: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("llmfit-ray-token-{}-{}", std::process::id(), name));
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn ray_token_follows_ray_precedence() {
        let env_file = temp_token_file("env", "from-path\n");
        let default_file = temp_token_file("default", "  from-default  \n");

        // RAY_AUTH_TOKEN wins over both files.
        assert_eq!(
            resolve_ray_auth_token(
                Some("from-env".into()),
                Some(env_file.clone()),
                Some(default_file.clone())
            )
            .unwrap()
            .as_deref(),
            Some("from-env")
        );
        // An empty RAY_AUTH_TOKEN falls through to RAY_AUTH_TOKEN_PATH.
        assert_eq!(
            resolve_ray_auth_token(
                Some("  ".into()),
                Some(env_file.clone()),
                Some(default_file.clone())
            )
            .unwrap()
            .as_deref(),
            Some("from-path")
        );
        // Then ~/.ray/auth_token, trimmed.
        assert_eq!(
            resolve_ray_auth_token(None, None, Some(default_file.clone()))
                .unwrap()
                .as_deref(),
            Some("from-default")
        );
        // A missing default file means no token, not an error.
        let missing = std::env::temp_dir().join("llmfit-ray-token-does-not-exist");
        assert_eq!(
            resolve_ray_auth_token(None, None, Some(missing.clone())),
            Ok(None)
        );

        // An unreadable or empty RAY_AUTH_TOKEN_PATH is an error, like Ray,
        // and the message never contains a token.
        let err = resolve_ray_auth_token(None, Some(missing), None).unwrap_err();
        assert!(err.starts_with("RAY_AUTH_TOKEN_PATH"), "got: {}", err);
        let empty = temp_token_file("empty", "\n");
        let err = resolve_ray_auth_token(None, Some(empty.clone()), None).unwrap_err();
        assert!(err.contains("is empty"), "got: {}", err);

        for f in [env_file, default_file, empty] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[test]
    fn insecure_warning_only_for_plain_http_to_non_loopback_hosts() {
        let warns = |url: &str| {
            RayEndpoint::parse(url)
                .unwrap()
                .insecure_warning()
                .is_some()
        };
        assert!(warns("http://10.0.0.1:8265"));
        assert!(warns("ray.example.com"));
        assert!(warns("http://[fd00::1]:8265"));
        assert!(!warns("https://ray.example.com"));
        assert!(!warns("http://127.0.0.1:8265"));
        assert!(!warns("http://localhost:8265"));
        assert!(!warns("http://[::1]:8265"));
    }

    /// A real capture: Ray 2.59 single head on an AMD Ryzen AI Max+ 395
    /// (Radeon 8060S), `ray start --head --num-gpus 1` with token auth.
    /// Ray's GPU stats are empty for this APU, so the GPU name, VRAM and
    /// backend are unknown; the real core count comes from `cpus`, and the
    /// physical RAM (the OS-visible part, without the BIOS carve-out) from
    /// `mem[0]`. IPs and paths are sanitised.
    #[test]
    fn test_parse_real_ray_259_single_amd_node_capture() {
        let body: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/ray/nodes_summary_ray259_single_amd.json"
        ))
        .unwrap();
        let summary = body["data"]["summary"].as_array().unwrap();
        let nodes = parse_ray_nodes(summary, "127.0.0.1");
        assert_eq!(nodes.len(), 1);
        let n = &nodes[0];
        assert!(
            n.is_head,
            "isHeadNode picks the head when the URL is loopback"
        );
        assert_eq!(n.hostname, "amd-node-1");
        assert_eq!(n.ip, "192.0.2.10");
        assert_eq!(n.gpu_count, 1);
        assert_eq!(n.gpu_name, "GPU");
        assert_eq!(n.gpu_vram_gb, 0.0);
        assert_eq!(n.cpu_cores, 32, "cpus[0], not Ray's CPU resource");
        assert!((n.total_ram_gb - 62.57).abs() < 0.01, "{}", n.total_ram_gb);
        assert_eq!(
            n.backend, None,
            "no GPU stats: backend stays unknown, not CUDA"
        );
        let cfg = ClusterConfig::from_nodes("127.0.0.1", nodes);
        assert_eq!(cfg.unset_backend_gpu_nodes(), vec!["amd-node-1"]);
        assert_eq!(cfg.zero_vram_gpu_nodes(), vec![0]);
    }

    /// Ray's `CPU` resource is what it schedules on; `ray start --num-cpus 4`
    /// on a 32-thread machine must still record 32 cores.
    #[test]
    fn ray_cpu_cores_prefer_the_summary_core_count() {
        let node = |cpus: serde_json::Value| {
            serde_json::json!({
                "hostname": "h", "cpus": cpus,
                "raylet": { "nodeManagerAddress": "10.0.0.1", "resourcesTotal": { "CPU": 4.0 } }
            })
        };
        let cores = |v| parse_ray_nodes(&[node(v)], "10.0.0.1")[0].cpu_cores;
        assert_eq!(cores(serde_json::json!([32, 16])), 32);
        // Missing or zero counts fall back to the CPU resource.
        assert_eq!(cores(serde_json::Value::Null), 4);
        assert_eq!(cores(serde_json::json!([0, 0])), 4);
    }

    #[test]
    fn ray_discovery_infers_the_gpu_backend_from_vendor_names() {
        let node = |gpus: serde_json::Value, res: serde_json::Value| {
            serde_json::json!({
                "hostname": "h", "gpus": gpus,
                "raylet": { "nodeManagerAddress": "10.0.0.1", "resourcesTotal": res }
            })
        };
        let backend = |gpus, res| parse_ray_nodes(&[node(gpus, res)], "10.0.0.1")[0].backend;
        let gpu1 = serde_json::json!({ "GPU": 1.0 });
        assert_eq!(
            backend(
                serde_json::json!([{ "name": "AMD Instinct MI300X" }]),
                gpu1.clone()
            ),
            Some(GpuBackend::Rocm)
        );
        assert_eq!(
            backend(
                serde_json::json!([{ "name": "NVIDIA H100 80GB HBM3" }]),
                gpu1.clone()
            ),
            Some(GpuBackend::Cuda)
        );
        assert_eq!(
            backend(
                serde_json::json!([]),
                serde_json::json!({ "GPU": 8.0, "accelerator_type:AMD-Instinct-MI300X-OAM": 1.0 })
            ),
            Some(GpuBackend::Rocm)
        );
        assert_eq!(
            backend(
                serde_json::json!([]),
                serde_json::json!({ "GPU": 1.0, "accelerator_type:A100": 1.0 })
            ),
            Some(GpuBackend::Cuda),
            "Ray spells NVIDIA types without the vendor"
        );
        assert_eq!(
            backend(
                serde_json::json!([]),
                serde_json::json!({ "GPU": 1.0, "accelerator_type:Mystery-9000": 1.0 })
            ),
            None,
            "an unknown type is not guessed"
        );
        // No stats, or vendors that disagree: unknown, never CUDA by default.
        assert_eq!(backend(serde_json::json!([]), gpu1.clone()), None);
        assert_eq!(
            backend(
                serde_json::json!([{ "name": "NVIDIA A100" }, { "name": "AMD Radeon PRO W7900" }]),
                gpu1
            ),
            None
        );
        // A CPU-only node never gets a backend.
        assert_eq!(
            backend(
                serde_json::json!([{ "name": "NVIDIA A100" }]),
                serde_json::json!({})
            ),
            None
        );
    }

    #[test]
    fn node_counts_are_pluralised() {
        assert_eq!(nodes_label(1), "1 node");
        assert_eq!(nodes_label(3), "3 nodes");
        let one = ClusterConfig::from_nodes("10.0.0.1", vec![make_test_cluster().nodes[0].clone()]);
        assert_eq!(one.to_system_specs().cpu_name, "Cluster (×1 node)");
    }

    /// A `/nodes?view=summary` response in the dashboard's real shape:
    /// resources under `raylet.resourcesTotal`, physical RAM in `mem`, and
    /// per-GPU stats (`name`, `memoryTotal` in MiB) in `gpus`.
    #[test]
    fn test_parse_ray_dashboard_summary_fixture() {
        let body: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/ray/nodes_summary.json")).unwrap();
        let summary = body["data"]["summary"].as_array().unwrap();
        // The URL host is a DNS name, so the head comes from `isHeadNode`.
        let nodes = parse_ray_nodes(summary, "ray.internal");
        assert_eq!(nodes.len(), 3);

        let head = &nodes[0];
        assert!(head.is_head);
        assert_eq!(head.hostname, "ray-head");
        assert_eq!(head.gpu_count, 0);
        assert_eq!(head.gpu_name, "GPU");
        assert_eq!(head.gpu_vram_gb, 0.0);
        assert_eq!(head.cpu_cores, 8);
        assert_eq!(head.total_ram_gb, 32.0);

        // GPU stats fill the name and per-GPU VRAM (81920 MiB = 80 GB).
        let a100 = nodes.iter().find(|n| n.hostname == "gpu-a").unwrap();
        assert_eq!(a100.gpu_count, 2);
        assert_eq!(a100.gpu_name, "NVIDIA A100-SXM4-80GB");
        assert_eq!(a100.gpu_vram_gb, 80.0);
        assert_eq!(a100.cpu_cores, 64);
        assert_eq!(a100.total_ram_gb, 512.0);
        assert_eq!(a100.ip, "10.0.0.2");

        // Mixed cards on one node: the older V100 names the node (kernel
        // checks), the smaller 4090 sets the per-GPU VRAM.
        let mixed = serde_json::json!({
            "hostname": "mixed",
            "gpus": [
                { "index": 0, "name": "NVIDIA GeForce RTX 4090", "memoryTotal": 24576 },
                { "index": 1, "name": "Tesla V100-SXM2-32GB", "memoryTotal": 32768 }
            ],
            "raylet": { "nodeManagerAddress": "10.0.0.8", "resourcesTotal": { "GPU": 2.0 } }
        });
        let n = &parse_ray_nodes(std::slice::from_ref(&mixed), "10.0.0.8")[0];
        assert_eq!(
            (n.gpu_name.as_str(), n.gpu_vram_gb),
            ("Tesla V100-SXM2-32GB", 24.0)
        );

        // A card that reports a name but no memory keeps the name, 0 GB.
        let named = serde_json::json!({
            "hostname": "spark",
            "gpus": [{ "index": 0, "name": "NVIDIA GB10" }],
            "raylet": { "nodeManagerAddress": "10.0.0.9", "resourcesTotal": { "GPU": 1.0 } }
        });
        let n = &parse_ray_nodes(std::slice::from_ref(&named), "10.0.0.9")[0];
        assert_eq!((n.gpu_name.as_str(), n.gpu_vram_gb), ("NVIDIA GB10", 0.0));

        // A GPU node with no stats keeps the manual fallback.
        let bare = nodes.iter().find(|n| n.hostname == "gpu-b").unwrap();
        assert_eq!(bare.gpu_count, 1);
        assert_eq!(bare.gpu_name, "GPU");
        assert_eq!(bare.gpu_vram_gb, 0.0);

        // The DEAD node in the fixture contributes nothing.
        assert!(!nodes.iter().any(|n| n.hostname == "gpu-dead"));

        // An entry with no address is dropped instead of taking the head's IP;
        // one with only the agent's top-level `ip` keeps that address.
        let partial = serde_json::json!([
            { "hostname": "ghost", "resources": { "GPU": 8.0 } },
            { "hostname": "agent-only", "ip": "10.0.0.7", "resources": { "GPU": 1.0 } }
        ]);
        let p = parse_ray_nodes(partial.as_array().unwrap(), "10.0.0.1");
        assert_eq!(p.len(), 1);
        assert_eq!(
            (p[0].hostname.as_str(), p[0].ip.as_str()),
            ("agent-only", "10.0.0.7")
        );

        let cfg = ClusterConfig::from_nodes("ray.internal", nodes);
        assert_eq!(cfg.total_gpu_count(), 3);
        assert_eq!(cfg.zero_vram_gpu_nodes().len(), 1);
    }

    /// Configs saved before `interconnect` was removed still load: the key is
    /// ignored rather than rejected.
    #[test]
    fn test_legacy_interconnect_key_is_ignored() {
        let toml_str = r#"
name = "1-node cluster"
head_ip = "10.0.0.1"
interconnect = "nvlink"

[[nodes]]
hostname = "node-1"
ip = "10.0.0.1"
gpu_name = "H100"
gpu_vram_gb = 80.0
total_ram_gb = 512.0
cpu_cores = 64
"#;
        let cluster: ClusterConfig =
            ClusterConfig::from_toml(toml_str).expect("legacy interconnect key should be ignored");
        assert_eq!(cluster.node_count(), 1);
        assert!(!toml::to_string(&cluster).unwrap().contains("interconnect"));
    }

    /// derive_cluster_backend returns Cuda when all backends are unspecified.
    #[test]
    fn test_derive_backend_unspecified() {
        let nodes = [ClusterNode {
            hostname: "n".to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "A100".to_string(),
            gpu_vram_gb: 80.0,
            total_ram_gb: 256.0,
            cpu_cores: 64,
            gpu_count: 1,
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head: true,
            backend: None,
        }];
        // Defaults to Cuda; the warning is covered by backend_warning tests.
        let backend = derive_cluster_backend(&nodes.iter().collect::<Vec<_>>());
        assert_eq!(backend, GpuBackend::Cuda);
    }

    /// derive_cluster_backend propagates a uniform explicit backend.
    #[test]
    fn test_derive_backend_uniform_rocm() {
        let nodes = [
            ClusterNode {
                hostname: "n1".to_string(),
                ip: "10.0.0.1".to_string(),
                gpu_name: "MI300X".to_string(),
                gpu_vram_gb: 192.0,
                total_ram_gb: 512.0,
                cpu_cores: 96,
                gpu_count: 8,
                allocatable_gpu_count: None,
                unified_memory: false,
                is_head: true,
                backend: Some(GpuBackend::Rocm),
            },
            ClusterNode {
                hostname: "n2".to_string(),
                ip: "10.0.0.2".to_string(),
                gpu_name: "MI300X".to_string(),
                gpu_vram_gb: 192.0,
                total_ram_gb: 512.0,
                cpu_cores: 96,
                gpu_count: 8,
                allocatable_gpu_count: None,
                unified_memory: false,
                is_head: false,
                backend: Some(GpuBackend::Rocm),
            },
        ];
        assert_eq!(
            derive_cluster_backend(&nodes.iter().collect::<Vec<_>>()),
            GpuBackend::Rocm
        );
    }

    /// Dashboard URLs in the shapes people paste, with their default ports.
    #[test]
    fn ray_endpoint_accepts_common_shapes() {
        let ep = |https, host: &str, port| RayEndpoint {
            https,
            host: host.to_string(),
            port,
        };
        assert_eq!(
            RayEndpoint::parse("http://10.0.0.1:8265"),
            Ok(ep(false, "10.0.0.1", 8265))
        );
        assert_eq!(
            RayEndpoint::parse("10.0.0.1:9000"),
            Ok(ep(false, "10.0.0.1", 9000))
        );
        assert_eq!(
            RayEndpoint::parse("https://ray.example.com/nodes"),
            Ok(ep(true, "ray.example.com", 443))
        );
        assert_eq!(
            RayEndpoint::parse(" ray-head.local "),
            Ok(ep(false, "ray-head.local", 8265))
        );
        assert_eq!(
            RayEndpoint::parse("http://[fd00::1]:9000"),
            Ok(ep(false, "fd00::1", 9000))
        );
        assert_eq!(
            RayEndpoint::parse("[fd00::1]"),
            Ok(ep(false, "fd00::1", 8265))
        );
        // https:// without a port means HTTPS's port, not the dashboard's.
        assert_eq!(
            RayEndpoint::parse("https://[fd00::1]"),
            Ok(ep(true, "fd00::1", 443))
        );
        assert_eq!(
            RayEndpoint::parse("https://ray.example.com:8265"),
            Ok(ep(true, "ray.example.com", 8265))
        );
    }

    #[test]
    fn ray_endpoint_rejects_malformed_input() {
        for bad in [
            "",
            "   ",
            "http://",
            "10.0.0.1:abc",
            "10.0.0.1:0",
            "/8265",
            "fd00::1",
            "[fd00::1",
            "[fd00::1]x",
        ] {
            assert!(
                RayEndpoint::parse(bad).is_err(),
                "expected parse error for {:?}",
                bad
            );
        }
    }

    /// An `https://` dashboard URL must be requested over HTTPS, not
    /// rewritten to plain HTTP.
    #[test]
    fn ray_endpoint_base_url_keeps_scheme() {
        let url = |s| RayEndpoint::parse(s).map(|e| e.base_url());
        assert_eq!(
            url("https://ray.example.com:443"),
            Ok("https://ray.example.com:443".to_string())
        );
        assert_eq!(url("10.0.0.1"), Ok("http://10.0.0.1:8265".to_string()));
        assert_eq!(
            url("[fd00::1]:9000"),
            Ok("http://[fd00::1]:9000".to_string())
        );
    }

    #[test]
    fn test_system_specs_without_gpus_report_no_gpu() {
        let mut cfg = make_test_cluster();
        for node in &mut cfg.nodes {
            node.gpu_count = 0;
        }
        let specs = cfg.to_system_specs();
        assert!(!specs.has_gpu);
        assert_eq!(specs.gpu_count, 0);
        assert_eq!(specs.total_gpu_vram_gb, Some(0.0));
    }

    /// Kernel checks read the compute capability from `gpu_name`, so a mixed
    /// cluster must report its oldest GPU, wherever it sits in the config.
    #[test]
    fn test_system_specs_report_the_oldest_gpu_architecture() {
        let node = |host: &str, gpu: &str| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: gpu.to_string(),
            gpu_vram_gb: 80.0,
            total_ram_gb: 256.0,
            cpu_cores: 32,
            gpu_count: 4,
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let cfg = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                node("a", "NVIDIA A100-SXM4-80GB"),
                node("b", "Tesla V100-SXM2-32GB"),
            ],
        );
        let specs = cfg.to_system_specs();
        let name = specs.gpu_name.expect("cluster reports a GPU name");
        assert!(name.starts_with("Tesla V100"), "{name}");
        assert!(name.ends_with("(×8, mixed)"), "{name}");
        // V100 (7.0) cannot run AWQ (needs 7.5), so neither can the cluster.
        assert_eq!(
            crate::hardware::quant_kernel_support("AWQ-4bit", &name),
            crate::hardware::QuantKernelSupport::Unsupported
        );

        // A card llmfit cannot identify (Ray's generic "GPU") might be the
        // oldest, so the cluster must not claim the A100's kernel support.
        let unknown = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("a", "NVIDIA A100-SXM4-80GB"), node("b", "GPU")],
        );
        let name = unknown
            .to_system_specs()
            .gpu_name
            .expect("cluster reports a GPU name");
        assert_eq!(name, "GPU (×8, mixed)");
        assert_eq!(
            crate::hardware::quant_kernel_support("AWQ-4bit", &name),
            crate::hardware::QuantKernelSupport::Unknown
        );

        let uniform = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                node("a", "NVIDIA A100-SXM4-80GB"),
                node("b", "NVIDIA A100-SXM4-80GB"),
            ],
        );
        assert_eq!(
            uniform.to_system_specs().gpu_name.as_deref(),
            Some("NVIDIA A100-SXM4-80GB (×8)")
        );
    }

    /// On a mixed cluster, every GPU holds an equal tensor-parallel shard, so
    /// the pool is the smallest card times the GPU count.
    #[test]
    fn test_system_specs_pool_bounded_by_smallest_gpu() {
        let node = |host: &str, vram: f64| ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "GPU".to_string(),
            gpu_vram_gb: vram,
            total_ram_gb: 256.0,
            cpu_cores: 32,
            gpu_count: 2,
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        };
        let cfg = ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 80.0), node("b", 24.0)]);
        assert_eq!(cfg.total_vram_gb(), 208.0);

        let specs = cfg.to_system_specs();
        assert_eq!(specs.gpu_vram_gb, Some(24.0));
        assert_eq!(specs.total_gpu_vram_gb, Some(96.0));
        assert_eq!(specs.gpu_count, 4);
    }

    #[test]
    fn conflicting_backends_ignores_unset_and_cpu_only_nodes() {
        let mut cfg = make_test_cluster();
        for node in &mut cfg.nodes {
            node.backend = Some(GpuBackend::Cuda);
        }
        assert!(cfg.conflicting_backends().is_empty());

        // Unset backends are a warning, not a conflict.
        cfg.nodes[1].backend = None;
        assert!(cfg.conflicting_backends().is_empty());

        cfg.nodes[1].backend = Some(GpuBackend::Metal);
        assert_eq!(cfg.conflicting_backends(), vec!["cuda", "metal"]);

        // A CPU-only node's backend takes no part in the GPU pool.
        cfg.nodes[1].gpu_count = 0;
        assert!(cfg.conflicting_backends().is_empty());
    }

    /// `--ram` on a unified-memory cluster is the cluster-wide total, so each
    /// GPU's VRAM is its share, not the whole pool.
    #[test]
    fn ram_override_splits_unified_pool_across_cluster_gpus() {
        let mut cfg = make_test_cluster();
        for node in &mut cfg.nodes {
            node.unified_memory = true;
            node.gpu_count = 1;
            node.gpu_vram_gb = 128.0;
            node.total_ram_gb = 128.0;
        }
        let gpus = cfg.total_gpu_count() as f64;
        let specs = cfg.to_system_specs();
        assert!(specs.unified_memory);

        let over = specs.clone().with_ram_override(64.0 * gpus);
        assert_eq!(over.gpu_vram_gb, Some(64.0));
        assert_eq!(over.total_gpu_vram_gb, Some(64.0 * gpus));
        assert_eq!(over.gpus[0].vram_gb, Some(64.0));

        let half = specs.with_ram_percent(50.0);
        assert_eq!(half.gpu_vram_gb, Some(64.0));
        assert_eq!(half.total_gpu_vram_gb, Some(64.0 * gpus));
        assert_eq!(half.gpus[0].vram_gb, Some(64.0));
    }

    #[test]
    fn backend_warning_only_when_backends_disagree_or_are_missing() {
        let mut cfg = make_test_cluster();
        for node in &mut cfg.nodes {
            node.backend = Some(GpuBackend::Rocm);
        }
        assert_eq!(cfg.backend_warning(), None);

        cfg.nodes[0].backend = Some(GpuBackend::Cuda);
        assert!(cfg.backend_warning().is_some());
        assert_eq!(cfg.to_system_specs().backend, GpuBackend::Cuda);

        cfg.nodes[0].backend = None;
        assert!(cfg.backend_warning().is_some());
    }

    /// A misspelled key must be an error, not a silently applied default:
    /// `gpu_cout = 8` would otherwise mean one GPU.
    #[test]
    fn from_toml_rejects_unknown_keys() {
        let node = |extra: &str| {
            format!(
                "name = \"c\"\nhead_ip = \"10.0.0.1\"\n{extra}\n[[nodes]]\nhostname = \"a\"\nip = \"10.0.0.1\"\ngpu_name = \"H100\"\ngpu_vram_gb = 80.0\ntotal_ram_gb = 512.0\ncpu_cores = 64\n"
            )
        };
        let typo = node("") + "gpu_cout = 8\n";
        let err = ClusterConfig::from_toml(&typo).expect_err("typo must be rejected");
        assert!(err.contains("gpu_cout"), "{err}");

        let err = ClusterConfig::from_toml(&node("raay_port = 1"))
            .expect_err("top-level typo must be rejected");
        assert!(err.contains("raay_port"), "{err}");

        // The legacy key is still accepted, and real errors still surface
        // alongside it.
        assert!(ClusterConfig::from_toml(&node("interconnect = \"qsfp\"")).is_ok());
        let err = ClusterConfig::from_toml(&(node("interconnect = \"qsfp\"") + "gpu_cout = 8\n"))
            .expect_err("typo next to legacy key must be rejected");
        assert!(err.contains("gpu_cout"), "{err}");
    }

    /// Hand-edited configs are the common case, so a parse error must say
    /// where the problem is.
    #[test]
    fn from_toml_reports_location_of_errors() {
        let err = ClusterConfig::from_toml("name = \"x\"\nhead_ip = \nnodes = []\n")
            .expect_err("missing value must not parse");
        assert!(err.contains("line 2"), "error should name the line: {err}");
    }

    /// Ray lists a `GPU` resource only on nodes that have GPUs. A CPU-only
    /// head node must come back with zero GPUs, not one phantom card.
    #[test]
    fn test_parse_ray_nodes_cpu_only_head_has_no_gpus() {
        let summary = serde_json::json!([
            {
                "hostname": "worker-1",
                "raylet": { "nodeManagerAddress": "10.0.0.2" },
                "resources": { "CPU": 64.0, "GPU": 8.0, "memory": 549_755_813_888.0_f64 }
            },
            {
                "hostname": "head",
                "raylet": { "nodeManagerAddress": "10.0.0.1" },
                "resources": { "CPU": 16.0, "memory": 68_719_476_736.0_f64 }
            }
        ]);
        let nodes = parse_ray_nodes(summary.as_array().unwrap(), "10.0.0.1");

        assert_eq!(nodes.len(), 2);
        let head = &nodes[0];
        assert!(head.is_head);
        assert_eq!(head.hostname, "head");
        assert_eq!(head.gpu_count, 0);
        assert_eq!(head.cpu_cores, 16);
        assert_eq!(head.total_ram_gb, 64.0);

        let worker = &nodes[1];
        assert!(!worker.is_head);
        assert_eq!(worker.gpu_count, 8);
        assert_eq!(worker.gpu_vram_gb, 0.0);
        assert_eq!(worker.total_ram_gb, 512.0);

        // Once VRAM is filled in for GPU nodes, totals count only real cards.
        let mut cfg = ClusterConfig::from_nodes("10.0.0.1", nodes);
        for n in cfg.nodes.iter_mut().filter(|n| n.gpu_count > 0) {
            n.gpu_vram_gb = 80.0;
        }
        assert_eq!(cfg.total_gpu_count(), 8);
        assert_eq!(cfg.total_vram_gb(), 640.0);
    }

    /// A CPU-only head sorts first but must not supply the per-GPU fields:
    /// per-GPU VRAM, GPU name, backend and memory model come from GPU nodes.
    #[test]
    fn test_system_specs_ignore_cpu_only_head() {
        let mut cfg = make_test_cluster();
        // node-1 becomes a CPU-only head with no backend and 0 GB.
        cfg.nodes[0].gpu_count = 0;
        cfg.nodes[0].gpu_vram_gb = 0.0;
        cfg.nodes[0].gpu_name = "GPU".to_string();
        cfg.nodes[0].backend = None;
        // node-2 is the only GPU worker: 8x MI300X with an explicit backend.
        cfg.nodes[1].gpu_count = 8;
        cfg.nodes[1].gpu_vram_gb = 192.0;
        cfg.nodes[1].gpu_name = "MI300X".to_string();
        cfg.nodes[1].backend = Some(GpuBackend::Rocm);
        assert!(cfg.nodes[0].is_head);

        let specs = cfg.to_system_specs();
        assert_eq!(specs.gpu_vram_gb, Some(192.0));
        assert_eq!(specs.gpus[0].vram_gb, Some(192.0));
        assert_eq!(specs.total_gpu_vram_gb, Some(1536.0));
        assert_eq!(specs.gpu_count, 8);
        assert_eq!(specs.gpu_name.as_deref(), Some("MI300X (×8)"));
        assert_eq!(specs.backend, GpuBackend::Rocm);
        // RAM and cores still aggregate over every node, head included.
        assert_eq!(specs.total_ram_gb, 512.0);
        assert_eq!(specs.total_cpu_cores, 128);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // node_gpu_usage
    // ─────────────────────────────────────────────────────────────────────────

    fn gpu_node(hostname: &str, gpu_count: u32) -> ClusterNode {
        ClusterNode {
            hostname: hostname.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 179.0,
            total_ram_gb: 2015.0,
            cpu_cores: 224,
            gpu_count,
            allocatable_gpu_count: Some(gpu_count),
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        }
    }

    #[test]
    fn node_gpu_usage_tp_one_fills_only_the_first_node_with_free_gpus() {
        let nodes = vec![gpu_node("a", 8), gpu_node("b", 8)];
        let usage = node_gpu_usage(&nodes, 1, 1);
        assert_eq!(usage[0].used, 1);
        assert_eq!(usage[1].used, 0);
    }

    #[test]
    fn node_gpu_usage_tp_spanning_uneven_nodes_consumes_the_remainder() {
        let nodes = vec![gpu_node("a", 8), gpu_node("b", 4), gpu_node("c", 8)];
        let usage = node_gpu_usage(&nodes, 10, 1);
        assert_eq!(usage[0].used, 8);
        assert_eq!(usage[1].used, 2, "only 2 more needed to reach TP=10");
        assert_eq!(usage[2].used, 0);
    }

    #[test]
    fn node_gpu_usage_pipeline_assigns_one_stage_per_node() {
        let nodes = vec![gpu_node("a", 8), gpu_node("b", 8), gpu_node("c", 8)];
        let usage = node_gpu_usage(&nodes, 4, 2);
        assert_eq!(usage[0].used, 4);
        assert_eq!(usage[1].used, 4);
        assert_eq!(usage[2].used, 0, "only 2 pipeline stages needed");
    }

    #[test]
    fn node_gpu_usage_with_no_allocatable_count_does_not_panic() {
        let mut a = gpu_node("a", 8);
        a.allocatable_gpu_count = None;
        let usage = node_gpu_usage(&[a], 1, 1);
        assert_eq!(usage[0].allocatable_gpu_count, None);
        assert_eq!(usage[0].used, 1);
    }
}

#[cfg(test)]
mod first_gpu_nodes_tests {
    use super::*;
    use crate::hardware::GpuBackend;

    fn node(host: &str, gpu_count: u32) -> ClusterNode {
        ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            gpu_vram_gb: 180.0,
            total_ram_gb: 1024.0,
            cpu_cores: 224,
            gpu_count,
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        }
    }

    #[test]
    fn first_gpu_nodes_skips_cpu_only_nodes_and_keeps_saved_order() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                node("cpu-a", 0),
                node("gpu-b", 8),
                node("gpu-c", 8),
                node("gpu-d", 8),
            ],
        );
        assert_eq!(cluster.gpu_node_count(), 3);
        let sub = cluster.first_gpu_nodes(2).expect("two GPU nodes exist");
        let names: Vec<&str> = sub.nodes.iter().map(|n| n.hostname.as_str()).collect();
        assert_eq!(names, vec!["gpu-b", "gpu-c"]);
        assert_eq!(sub.head_ip, "10.0.0.1");
    }

    #[test]
    fn first_gpu_nodes_keeps_the_saved_name_and_ray_port() {
        let mut cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 4), node("b", 4)]);
        cluster.name = "kubernetes:prod".to_string();
        cluster.ray_port = 18265;
        let sub = cluster.first_gpu_nodes(1).expect("one GPU node exists");
        assert_eq!(sub.name, "kubernetes:prod");
        assert_eq!(sub.ray_port, 18265);
        assert_eq!(sub.nodes.len(), 1);
    }

    #[test]
    fn first_gpu_nodes_is_none_when_too_few_or_zero() {
        let cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("gpu-a", 8)]);
        assert!(cluster.first_gpu_nodes(0).is_none());
        assert!(cluster.first_gpu_nodes(2).is_none());
        assert!(cluster.first_gpu_nodes(1).is_some());
    }
}
