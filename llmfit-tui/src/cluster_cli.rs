//! `llmfit cluster` subcommands: interactive setup, status output, and clearing
//! the saved config. Cluster data and discovery live in `llmfit_core::cluster`;
//! this module owns the terminal prompts and printing.

use clap::Subcommand;
use std::io::{self, BufRead, Write};

use llmfit_core::cluster::{ClusterConfig, ClusterNode, RayEndpoint};
use llmfit_core::kube::KubeOptions;

/// Sub-commands for `llmfit cluster`.
#[derive(Subcommand, Debug)]
pub(crate) enum ClusterAction {
    /// Initialize cluster configuration interactively, from a Ray Dashboard,
    /// or from a Kubernetes cluster
    #[command(long_about = "\
Initialize cluster configuration interactively, from a Ray Dashboard, or from
a Kubernetes cluster.

With no flags, prompts for the nodes. With --ray-url, reads them from a Ray
Dashboard. With --kubeconfig or --kubernetes, reads GPU nodes through kubectl
and records the GPUs that are free right now (allocatable GPUs minus those
requested by pods that have not finished).

PRECONDITIONS:
  Kubernetes discovery needs kubectl on PATH (or LLMFIT_KUBECTL), permission
  to list nodes and, unless --total-capacity is given, to list pods in every
  namespace. GPU model and memory come from the node labels the NVIDIA GPU
  operator (GPU Feature Discovery) or the AMD GPU operator sets.

SIDE EFFECTS:
  Writes cluster.toml in the llmfit config directory. Only reads from the
  cluster: `kubectl get nodes` and `kubectl get pods`.

EXAMPLES:
  llmfit cluster init --ray-url http://10.0.0.1:8265
  llmfit cluster init --kubeconfig ~/.kube/nscale.yaml
  llmfit cluster init --kubernetes --context gpu-prod \\
      --selector nvidia.com/gpu.product=NVIDIA-B200
  llmfit cluster init --kubeconfig ~/.kube/nscale.yaml --total-capacity")]
    Init {
        /// Ray Dashboard URL to auto-discover from (e.g. http://10.0.0.1:8265)
        #[arg(long, conflicts_with_all = ["kubeconfig", "kubernetes", "context", "selector", "total_capacity"])]
        ray_url: Option<String>,

        /// Discover GPU nodes from the Kubernetes cluster this kubeconfig
        /// points at (implies --kubernetes)
        #[arg(long, value_name = "PATH")]
        kubeconfig: Option<std::path::PathBuf>,

        /// Discover GPU nodes from Kubernetes using kubectl's own kubeconfig
        /// lookup (KUBECONFIG, then ~/.kube/config)
        #[arg(long, visible_alias = "k8s")]
        kubernetes: bool,

        /// Kubeconfig context to use (default: the current context;
        /// implies --kubernetes)
        #[arg(long, value_name = "NAME")]
        context: Option<String>,

        /// Only read nodes matching this label selector, e.g.
        /// nvidia.com/gpu.product=NVIDIA-B200 (implies --kubernetes)
        #[arg(long, short = 'l', value_name = "LABELS")]
        selector: Option<String>,

        /// Count every allocatable GPU instead of only the free ones. Needs
        /// no permission to list pods (implies --kubernetes)
        #[arg(long)]
        total_capacity: bool,
    },
    /// Rank one model family's vLLM-servable variants against the saved
    /// cluster, with a concurrency estimate for each
    #[command(long_about = "\
Rank one model family's vLLM-servable variants against the saved cluster,
like `recommend --family`, but always against the saved `cluster.toml` (no
--cluster flag needed) and with planning overrides plus a per-variant
concurrent-session estimate.

PRECONDITIONS:
  A cluster must already be configured (`llmfit cluster init`). The cluster
  needs NVIDIA (CUDA) or AMD (ROCm) GPUs, since the ranking sizes repos the
  way vLLM would serve them.

SIDE EFFECTS:
  None — read-only.

EXAMPLES:
  llmfit cluster plan GLM-5.3
  llmfit cluster plan GLM-5.3 --nodes 4 --precision 8bit --users 8
  llmfit cluster plan GLM-5.3 --precision 8bit --replicas max
  llmfit cluster plan GLM-5.3 --tp 4 --replicas 2 --nodes b200-1,b200-2
  llmfit cluster plan GLM-5.3 --json")]
    Plan {
        /// Model family to rank, e.g. GLM-5.3
        family: String,
        /// Report a single context instead of the 4k-256k ladder (tokens)
        #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
        context: Option<u32>,
        /// KV cache element representation (fp16, fp8, q8_0, q4_0, tq). Defaults to fp16
        #[arg(long, value_name = "KV")]
        kv_quant: Option<String>,
        /// Also report the largest context that fits this many concurrent sessions
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
        users: Option<u32>,
        /// Keep only one served precision: 16bit|bf16|fp16|full, 8bit|fp8, or 4bit|int4
        #[arg(long, value_name = "PRECISION")]
        precision: Option<String>,
        /// Plan against only some GPU-bearing nodes of the saved cluster:
        /// a number N for the first N, or a comma-separated list of
        /// hostnames
        #[arg(long, value_name = "N|HOSTS")]
        nodes: Option<String>,
        /// Lay out replicas with this tensor-parallel size each, instead of
        /// one copy over the widest valid split. A size no single node can
        /// supply spans nodes (with a warning)
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
        tp: Option<u32>,
        /// Pipeline stages per replica, one per node, each a --tp group
        #[arg(long, value_name = "N", requires = "tp", value_parser = clap::value_parser!(u32).range(1..))]
        pp: Option<u32>,
        /// Replicas to place: a number, or `max` for as many as fit. Without
        /// --tp, each variant uses the narrowest group that holds it on one
        /// node. Reports which GPUs each replica takes and which stay free
        #[arg(long, value_name = "N|max")]
        replicas: Option<String>,
        /// Minimum fit level to keep: perfect, good, or marginal (default)
        #[arg(long, default_value = "marginal")]
        min_fit: String,
        /// Maximum number of ranked variants to show
        #[arg(long, short = 'n', default_value_t = 10)]
        limit: usize,
        /// Output as CSV instead of a table or JSON
        #[arg(long)]
        csv: bool,
    },
    /// Place several different models on the saved cluster at once
    #[command(after_long_help = "\
PRECONDITIONS:
  A cluster must already be configured (`llmfit cluster init`), with NVIDIA
  (CUDA) or AMD (ROCm) GPUs.

WORKLOADS:
  Each --workload is FAMILY[,precision=16bit|8bit|4bit][,tp=N][,replicas=N|max].
  Replicas default to 1. For each one llmfit takes the best-ranked variant
  that fits on a single node, at the narrowest tensor-parallel group that
  holds it unless tp= states one. Workloads with a replica count are placed
  first, together; `replicas=max` workloads then fill what is left, in the
  order given. Every replica sits on one node and no GPU is used twice.

SIDE EFFECTS:
  None — read-only. It assumes every GPU of the chosen nodes is free.

EXAMPLES:
  llmfit cluster place -w GLM-5.3,precision=8bit,replicas=2 -w DeepSeek-V4-Flash,replicas=max
  llmfit cluster place -w GLM-5.3,precision=4bit,tp=4,replicas=3 -w Qwen3-Coder-480B --nodes 4
  llmfit cluster place -w GLM-5.3,precision=8bit -w DeepSeek-V4-Flash --json")]
    Place {
        /// A model to place: FAMILY[,precision=..][,tp=N][,replicas=N|max].
        /// Repeat for each model
        #[arg(long, short = 'w', value_name = "SPEC", required = true)]
        workload: Vec<String>,
        /// Use only some GPU-bearing nodes: a number N for the first N, or a
        /// comma-separated list of hostnames
        #[arg(long, value_name = "N|HOSTS")]
        nodes: Option<String>,
        /// Context length to size each model at
        #[arg(long, value_name = "TOKENS")]
        context: Option<u32>,
        /// KV cache quantization for the concurrency estimate (fp16, fp8,
        /// q8_0, q4_0, tq). Defaults to fp16.
        #[arg(long, value_name = "QUANT")]
        kv_quant: Option<String>,
        /// Minimum fit level a variant needs: perfect, good, or marginal
        /// (default)
        #[arg(long, default_value = "marginal")]
        min_fit: String,
    },
    /// Show current cluster configuration
    Status,
    /// Remove saved cluster configuration
    Clear,
}

/// Print an error for `llmfit cluster` and exit 1: a `{"error": ...}`
/// document on stdout under `--json`, plain text on stderr otherwise.
fn fail(json: bool, kind: &str, message: &str) -> ! {
    if json {
        crate::display::display_json_error(kind, message);
    } else {
        eprintln!("Error: {}", message);
    }
    std::process::exit(1);
}

/// Where `cluster init` got its nodes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InitSource {
    Ray,
    Kubernetes,
    Interactive,
}

/// What a Kubernetes-discovered config still needs before `--cluster` gives
/// a meaningful answer. Discovery always sets the backend and never saves a
/// node without GPUs, so the only gap is a missing per-GPU memory label.
fn kube_warnings(cluster: &ClusterConfig) -> Vec<String> {
    if cluster.zero_vram_gpu_nodes().is_empty() {
        return Vec::new();
    }
    let shown_path = ClusterConfig::config_path().map_or_else(
        || "the cluster config".to_string(),
        |p| p.display().to_string(),
    );
    vec![format!(
        "Some GPU nodes carry no per-GPU memory label (nvidia.com/gpu.memory or amd.com/gpu.vram); the saved config has gpu_vram_gb = 0 for them. \
         Pass --memory <per-GPU VRAM> with `--cluster`, or set gpu_vram_gb per node in {}.",
        shown_path
    )]
}

/// The follow-up warnings for a config just discovered from Ray: what the
/// user still has to fill in before `--cluster` gives a meaningful answer.
fn discovery_warnings(cluster: &ClusterConfig) -> Vec<String> {
    let mut warnings = Vec::new();
    let shown_path = ClusterConfig::config_path().map_or_else(
        || "the cluster config".to_string(),
        |p| p.display().to_string(),
    );
    if cluster.total_gpu_count() == 0 {
        warnings.push(
            "Ray reports no GPUs on any node; `--cluster` needs GPU nodes and will refuse this config. \
             If Ray did not detect your GPUs, restart it with `ray start --num-gpus <N>` or set gpu_count per node."
                .to_string(),
        );
        return warnings;
    }
    if !cluster.zero_vram_gpu_nodes().is_empty() {
        warnings.push(format!(
            "Ray did not report per-GPU VRAM for some GPU nodes; the saved config has gpu_vram_gb = 0 for them. \
             Pass --memory <per-GPU VRAM> with `--cluster`, set gpu_vram_gb per node in {}, or re-run `llmfit cluster init` interactively.",
            shown_path
        ));
    }
    warnings.extend(backend_warning(cluster));
    warnings
}

/// Warnings `cluster init` prints after saving: everything discovery left
/// unset for `--ray-url` or Kubernetes, and the missing backend for
/// interactive setup.
fn init_warnings(cluster: &ClusterConfig, source: InitSource) -> Vec<String> {
    match source {
        InitSource::Ray => discovery_warnings(cluster),
        InitSource::Kubernetes => kube_warnings(cluster),
        InitSource::Interactive => backend_warning(cluster).into_iter().collect(),
    }
}

/// Names the GPU nodes with no `backend`, which `--cluster` would otherwise
/// score as CUDA. Ray discovery and interactive setup both can leave it unset.
fn backend_warning(cluster: &ClusterConfig) -> Option<String> {
    let unset = cluster.unset_backend_gpu_nodes();
    if unset.is_empty() {
        return None;
    }
    let shown_path = ClusterConfig::config_path().map_or_else(
        || "the cluster config".to_string(),
        |p| p.display().to_string(),
    );
    Some(format!(
        "Ray did not say which GPU vendor {} use{}; set `backend = \"cuda\"|\"rocm\"|\"metal\"|\"vulkan\"` per node in {}. \
         Until then `--cluster` assumes CUDA, which is wrong for AMD GPUs.",
        unset.join(", "),
        if unset.len() == 1 { "s" } else { "" },
        shown_path
    ))
}

/// The `cluster init --json` success document: the saved cluster plus the
/// warnings a terminal user would see.
fn init_json(cluster: &ClusterConfig, warnings: &[String], notes: &[String]) -> serde_json::Value {
    let mut doc = cluster_json(cluster);
    doc["warnings"] = serde_json::json!(warnings);
    // Kubernetes discovery only: what the snapshot covers and leaves out.
    if !notes.is_empty() {
        doc["notes"] = serde_json::json!(notes);
    }
    doc
}

/// "Cluster configured: 1 node, 0 GB total VRAM".
fn configured_line(cluster: &ClusterConfig) -> String {
    format!(
        "Cluster configured: {}, {:.0} GB total VRAM",
        llmfit_core::cluster::nodes_label(cluster.node_count()),
        cluster.total_vram_gb()
    )
}

/// Run a `llmfit cluster` subcommand. Exits the process with status 1 on error.
pub(crate) fn run(
    action: ClusterAction,
    json: bool,
    overrides: &crate::HardwareOverrides,
    context_limit: Option<u32>,
    engine: llmfit_core::ClusterEngine,
) {
    match action {
        ClusterAction::Init {
            ray_url,
            kubeconfig,
            kubernetes,
            context,
            selector,
            total_capacity,
        } => {
            let use_kube = kubernetes
                || kubeconfig.is_some()
                || context.is_some()
                || selector.is_some()
                || total_capacity;
            let source = if ray_url.is_some() {
                InitSource::Ray
            } else if use_kube {
                InitSource::Kubernetes
            } else {
                InitSource::Interactive
            };
            // Kubernetes discovery only: what the snapshot covers.
            let mut notes: Vec<String> = Vec::new();
            let cluster = match ray_url {
                // Non-interactive path: a --ray-url was supplied, so discover
                // the cluster straight from the Ray Dashboard API. Never drop
                // into interactive prompts here — fail loudly instead.
                Some(url) => {
                    warn_if_insecure(RayEndpoint::parse(&url).ok().as_ref());
                    let cluster = ClusterConfig::discover_from_ray_url(&url).unwrap_or_else(|e| {
                        fail(
                            json,
                            "cluster_discovery_failed",
                            &format!(
                                "could not initialize cluster from --ray-url '{}': {}",
                                url, e
                            ),
                        )
                    });
                    if let Err(e) = cluster.save() {
                        fail(json, "cluster_config_write_failed", &e);
                    }
                    cluster
                }
                // Non-interactive too: read the nodes through kubectl.
                None if use_kube => {
                    let opts = KubeOptions {
                        kubeconfig,
                        context,
                        selector,
                        total_capacity,
                    };
                    let found = llmfit_core::kube::discover(&opts).unwrap_or_else(|e| {
                        fail(
                            json,
                            "cluster_discovery_failed",
                            &format!("could not initialize cluster from Kubernetes: {}", e),
                        )
                    });
                    if let Err(e) = found.cluster.save() {
                        fail(json, "cluster_config_write_failed", &e);
                    }
                    notes = found.notes;
                    found.cluster
                }
                // The interactive prompts write to stdout, which would corrupt
                // a JSON document; `--json` needs a non-interactive path.
                None if json => fail(
                    json,
                    "ray_url_required",
                    "`cluster init --json` needs --ray-url <dashboard URL> or --kubeconfig <path> (or --kubernetes); run `llmfit cluster init` without --json to enter nodes interactively",
                ),
                None => {
                    interactive_init().unwrap_or_else(|e| fail(json, "cluster_init_failed", &e))
                }
            };
            // Discovery leaves fields for the user to fill in. The
            // interactive prompts ask for GPU count and VRAM, but not the
            // backend, which its Ray discovery can still leave unset.
            let warnings = init_warnings(&cluster, source);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&init_json(&cluster, &warnings, &notes))
                        .expect("JSON serialization failed")
                );
            } else {
                println!("{}", configured_line(&cluster));
                for n in &notes {
                    eprintln!("ℹ️  {}", n);
                }
                for w in &warnings {
                    eprintln!("⚠️  {}", w);
                }
            }
        }
        ClusterAction::Plan {
            family,
            context,
            kv_quant,
            users,
            precision,
            nodes,
            tp,
            pp,
            replicas,
            min_fit,
            limit,
            csv,
        } => run_cluster_plan(
            &family,
            context,
            kv_quant,
            users,
            precision,
            nodes,
            LayoutFlags { tp, pp, replicas },
            &min_fit,
            limit,
            csv,
            json,
            overrides,
            context_limit,
            engine,
        ),
        ClusterAction::Place {
            workload,
            nodes,
            context,
            kv_quant,
            min_fit,
        } => run_cluster_place(
            &workload,
            nodes,
            context,
            kv_quant,
            &min_fit,
            json,
            overrides,
            context_limit,
            engine,
        ),
        ClusterAction::Status => match ClusterConfig::load() {
            Ok(Some(cluster)) if json => println!(
                "{}",
                serde_json::to_string_pretty(&cluster_json(&cluster))
                    .expect("JSON serialization failed")
            ),
            Ok(Some(cluster)) => print_cluster(&cluster),
            Ok(None) => fail(
                json,
                "cluster_not_configured",
                "No cluster configured. Run `llmfit cluster init` to set up.",
            ),
            Err(e) => fail(json, "cluster_config_invalid", &e),
        },
        ClusterAction::Clear => match ClusterConfig::remove_config() {
            Ok(()) if json => println!("{}", serde_json::json!({ "removed": true })),
            Ok(()) => println!("Cluster config removed."),
            Err(e) => fail(json, "cluster_config_remove_failed", &e),
        },
    }
}

/// Warn on stderr before discovery talks plain HTTP to a non-local host.
fn warn_if_insecure(endpoint: Option<&RayEndpoint>) {
    if let Some(w) = endpoint.and_then(RayEndpoint::insecure_warning) {
        eprintln!("⚠️  {}", w);
    }
}

/// Print cluster info to stdout.
fn print_cluster(cluster: &ClusterConfig) {
    println!();
    println!("  Cluster: {}", cluster.name);
    println!("  Nodes:   {}", cluster.node_count());
    println!();
    for node in &cluster.nodes {
        let role = if node.is_head { "HEAD" } else { "WORKER" };
        println!(
            "    {} ({}) — {} | {} | {}× GPU | {:.0} GB VRAM | {:.0} GB RAM | {} cores",
            node.hostname,
            role,
            node.ip,
            node.gpu_name,
            node.gpu_count,
            node.gpu_vram_gb,
            node.total_ram_gb,
            node.cpu_cores
        );
    }
    println!();
    println!("  Totals:");
    println!("    GPUs:     {}", cluster.total_gpu_count());
    println!("    VRAM:     {:.0} GB", cluster.total_vram_gb());
    println!("    RAM:      {:.0} GB", cluster.total_ram_gb());
    println!("    CPUs:     {} cores", cluster.total_cpu_cores());
    println!();
}

/// The cluster fields shared by `cluster status --json` and `cluster plan
/// --json`'s merged document.
fn cluster_json_fragment(cluster: &ClusterConfig) -> serde_json::Value {
    serde_json::json!({
        "name": cluster.name,
        "node_count": cluster.node_count(),
        "head_ip": cluster.head_ip,
        "ray_port": cluster.ray_port,
        "total_gpus": cluster.total_gpu_count(),
        "total_ram_gb": cluster.total_ram_gb(),
        "total_vram_gb": cluster.total_vram_gb(),
        "total_cpu_cores": cluster.total_cpu_cores(),
        "nodes": cluster.nodes.iter().map(|n| serde_json::json!({
            "hostname": n.hostname,
            "ip": n.ip,
            "gpu": n.gpu_name,
            "gpu_count": n.gpu_count,
            "allocatable_gpu_count": n.allocatable_gpu_count,
            "vram_gb": n.gpu_vram_gb,
            "ram_gb": n.total_ram_gb,
            "cpu_cores": n.cpu_cores,
            "is_head": n.is_head,
            "backend": n.backend.map(|b| b.label()),
        })).collect::<Vec<_>>(),
    })
}

/// The `cluster status --json` document.
fn cluster_json(cluster: &ClusterConfig) -> serde_json::Value {
    serde_json::json!({ "cluster": cluster_json_fragment(cluster) })
}

/// Parse `--precision` into the `ServedPrecision` it pins, or fail.
fn parse_precision_pin(raw: &str, json: bool) -> llmfit_core::family::ServedPrecision {
    use llmfit_core::family::ServedPrecision;
    match raw.trim().to_lowercase().as_str() {
        "16bit" | "bf16" | "fp16" | "full" => ServedPrecision::Full,
        "8bit" | "fp8" => ServedPrecision::EightBit,
        "4bit" | "int4" => ServedPrecision::FourBit,
        other => fail(
            json,
            "precision_invalid",
            &format!(
                "Unknown --precision '{}'. Valid options: 16bit, 8bit, 4bit.",
                other
            ),
        ),
    }
}

/// What `--nodes` was given: a count of leading GPU nodes, or hostnames.
#[derive(Debug, PartialEq, Eq)]
enum NodesFlag {
    First(usize),
    Named(Vec<String>),
}

fn parse_nodes_flag(raw: &str) -> NodesFlag {
    match raw.trim().parse::<usize>() {
        Ok(n) => NodesFlag::First(n),
        Err(_) => NodesFlag::Named(
            raw.split(',')
                .map(str::trim)
                .filter(|h| !h.is_empty())
                .map(str::to_string)
                .collect(),
        ),
    }
}

/// `cluster plan`'s layout flags as given.
struct LayoutFlags {
    tp: Option<u32>,
    pp: Option<u32>,
    replicas: Option<String>,
}

impl LayoutFlags {
    /// The layout to plan, or `None` when no layout flag was given and the
    /// plan stays one copy over the widest valid split.
    fn request(&self, json: bool) -> Option<llmfit_core::family::LayoutRequest> {
        use llmfit_core::placement::ReplicaRequest;
        if self.tp.is_none() && self.pp.is_none() && self.replicas.is_none() {
            return None;
        }
        let replicas = self
            .replicas
            .as_deref()
            .map_or(ReplicaRequest::Max, |r| parse_replicas(r, json));
        Some(llmfit_core::family::LayoutRequest {
            tp: self.tp,
            pp: self.pp,
            replicas,
        })
    }
}

/// A placement names GPUs by hostname and index, so two GPU nodes with one
/// hostname cannot be told apart in it.
fn refuse_duplicate_hostnames(json: bool, cluster: &ClusterConfig) {
    let repeated = cluster.duplicate_gpu_hostnames();
    if !repeated.is_empty() {
        fail(
            json,
            "cluster_duplicate_hostnames",
            &format!(
                "More than one GPU node in the cluster config is named {}, so a placement could not say which node a GPU is on. Give each node its own hostname in cluster.toml.",
                repeated.join(", ")
            ),
        );
    }
}

/// Fail for a family name that is ambiguous or matched nothing at all. A
/// family whose repos were all left out did match, and is not an error.
fn refuse_unresolved_family(
    json: bool,
    family: &str,
    ambiguous: &[String],
    nothing_matched: bool,
    suggestions: &[String],
) {
    if !ambiguous.is_empty() {
        fail(
            json,
            "family_ambiguous",
            &format!(
                "'{}' names several different models, so there is no one family to rank. Name one, for example: {}.",
                family.trim(),
                ambiguous.join(", ")
            ),
        );
    }
    // Not found only when no catalog name matched. A family whose repos were
    // all left out (GGUF only, say) did match, and the summary below says why
    // none of them is servable.
    if nothing_matched {
        let message = if suggestions.is_empty() {
            format!(
                "No catalog model is named '{}'. Try `llmfit search {}` to see what the catalog calls it.",
                family.trim(),
                family.trim()
            )
        } else {
            format!(
                "No catalog model is named '{}'. Close catalog names: {}.",
                family.trim(),
                suggestions.join(", ")
            )
        };
        fail(json, "family_not_found", &message);
    }
}

/// The saved cluster narrowed by `--nodes`, with the checks every planning
/// command makes, and the specs to fit against (hardware overrides applied).
fn load_planning_cluster(
    json: bool,
    nodes: Option<&str>,
    overrides: &crate::HardwareOverrides,
    engine: llmfit_core::ClusterEngine,
) -> (ClusterConfig, llmfit_core::hardware::SystemSpecs) {
    let cluster = match ClusterConfig::load() {
        Ok(Some(cluster)) => cluster,
        Ok(None) => fail(
            json,
            "cluster_not_configured",
            "No cluster configured. Run `llmfit cluster init` to set up.",
        ),
        Err(e) => fail(json, "cluster_config_invalid", &e),
    };

    let sub_cluster = match nodes.map(parse_nodes_flag) {
        None => cluster.clone(),
        Some(NodesFlag::Named(hostnames)) => {
            cluster
                .gpu_nodes_named(&hostnames)
                .unwrap_or_else(|unknown| {
                    let known: Vec<&str> = cluster
                        .nodes
                        .iter()
                        .filter(|n| n.gpu_count > 0)
                        .map(|n| n.hostname.as_str())
                        .collect();
                    fail(
                        json,
                        "cluster_plan_unknown_nodes",
                        &format!(
                            "--nodes names {}, which {} of the saved cluster. GPU nodes: {}.",
                            if unknown.is_empty() {
                                "no hostnames".to_string()
                            } else {
                                unknown.join(", ")
                            },
                            if unknown.len() == 1 {
                                "is not a GPU-bearing node"
                            } else {
                                "are not GPU-bearing nodes"
                            },
                            known.join(", ")
                        ),
                    )
                })
        }
        Some(NodesFlag::First(0)) => fail(
            json,
            "cluster_plan_not_enough_nodes",
            "--nodes must be at least 1.",
        ),
        Some(NodesFlag::First(n)) => {
            let available = cluster.gpu_node_count();
            cluster.first_gpu_nodes(n).unwrap_or_else(|| {
                fail(
                    json,
                    "cluster_plan_not_enough_nodes",
                    &format!(
                        "--nodes {} was given, but the saved cluster only has {} GPU-bearing node{}.",
                        n,
                        available,
                        if available == 1 { "" } else { "s" }
                    ),
                )
            })
        }
    };
    // The same checks `--cluster` makes before it fits against a cluster: a
    // pool that mixes backends or has no VRAM figure cannot be planned.
    let backends = sub_cluster.conflicting_backends();
    if !backends.is_empty() {
        fail(
            json,
            "cluster_mixed_backends",
            &format!(
                "Cluster GPU nodes name different backends ({}); tensor parallelism cannot span them. Use one backend per cluster in cluster.toml.",
                backends.join(", ")
            ),
        );
    }
    let unset_vram = crate::unresolved_cluster_vram(&sub_cluster, overrides);
    if !unset_vram.is_empty() {
        fail(
            json,
            "cluster_vram_unset",
            &format!(
                "The cluster config declares GPUs on {} node(s) but gpu_vram_gb is unset (0.0), so nothing can be sized. Pass --memory <per-GPU VRAM>, or set gpu_vram_gb per node in cluster.toml.",
                unset_vram.len()
            ),
        );
    }
    if let Some(warning) = sub_cluster.backend_warning() {
        eprintln!("⚠️  {}", warning);
    }
    // `--memory` and the other hardware flags apply here as they do with
    // `--cluster`.
    let specs = crate::apply_hardware_overrides(sub_cluster.to_system_specs(), overrides);

    // The ranking sizes safetensors repos the way vLLM serves them, which
    // describes nothing on a backend vLLM does not run on.
    if !matches!(
        specs.backend,
        llmfit_core::hardware::GpuBackend::Cuda | llmfit_core::hardware::GpuBackend::Rocm
    ) || !specs.has_gpu
    {
        fail(
            json,
            "family_needs_vllm_hardware",
            &format!(
                "cluster plan ranks variants for {} serving, which needs a saved cluster with NVIDIA (CUDA) or AMD (ROCm) GPU nodes",
                engine.label()
            ),
        );
    }
    (sub_cluster, specs)
}

fn parse_kv_quant(raw: Option<String>, json: bool) -> llmfit_core::models::KvQuant {
    match raw {
        Some(s) => llmfit_core::models::KvQuant::parse(&s).unwrap_or_else(|| {
            fail(
                json,
                "kv_quant_invalid",
                &format!(
                    "Unsupported --kv-quant '{}'. Valid: fp16, fp8, q8_0, q4_0, tq",
                    s
                ),
            )
        }),
        None => llmfit_core::models::KvQuant::Fp16,
    }
}

fn parse_min_fit(raw: &str, json: bool) -> llmfit_core::fit::FitLevel {
    match raw.to_lowercase().as_str() {
        "perfect" => llmfit_core::fit::FitLevel::Perfect,
        "good" => llmfit_core::fit::FitLevel::Good,
        "marginal" => llmfit_core::fit::FitLevel::Marginal,
        other => fail(
            json,
            "min_fit_invalid",
            &format!(
                "Unknown --min-fit '{}'. Valid options: perfect, good, marginal",
                other
            ),
        ),
    }
}

/// `--replicas` / `replicas=`: a number above 0, or `max`.
fn parse_replicas(raw: &str, json: bool) -> llmfit_core::placement::ReplicaRequest {
    use llmfit_core::placement::ReplicaRequest;
    let r = raw.trim();
    if r.eq_ignore_ascii_case("max") {
        return ReplicaRequest::Max;
    }
    match r.parse::<u32>() {
        Ok(n) if n > 0 => ReplicaRequest::Exactly(n),
        _ => fail(
            json,
            "replicas_invalid",
            &format!("--replicas takes a number above 0 or `max`, not '{r}'."),
        ),
    }
}

/// One `--workload`: `FAMILY[,precision=8bit][,tp=4][,replicas=2|max]`.
fn parse_workload(raw: &str, json: bool) -> llmfit_core::family::WorkloadSpec {
    llmfit_core::family::WorkloadSpec::parse(raw).unwrap_or_else(|why| {
        fail(
            json,
            "workload_invalid",
            &format!(
                "--workload '{raw}': {why}. Write FAMILY[,precision=16bit|8bit|4bit][,tp=N][,replicas=N|max]."
            ),
        )
    })
}

/// `cluster plan <family>`: rank a family against the saved cluster (or the
/// first `--nodes N` of it), optionally pinned to one served precision, with
/// a concurrency estimate attached to each surviving variant.
#[allow(clippy::too_many_arguments)]
fn run_cluster_plan(
    family: &str,
    context: Option<u32>,
    kv_quant: Option<String>,
    users: Option<u32>,
    precision: Option<String>,
    nodes: Option<String>,
    layout: LayoutFlags,
    min_fit: &str,
    limit: usize,
    csv: bool,
    json: bool,
    overrides: &crate::HardwareOverrides,
    context_limit: Option<u32>,
    engine: llmfit_core::ClusterEngine,
) {
    let layout = layout.request(json);
    if csv && layout.is_some() {
        fail(
            json,
            "layout_needs_table_or_json",
            "--tp, --pp and --replicas cannot be combined with --csv; use the table or --json",
        );
    }
    // CSV rows are the fit table and have no column for the answer.
    if csv && users.is_some() {
        fail(
            json,
            "users_needs_table_or_json",
            "--users cannot be combined with --csv; use the table or --json",
        );
    }
    let (sub_cluster, specs) = load_planning_cluster(json, nodes.as_deref(), overrides, engine);

    let precision_pin = precision.as_deref().map(|p| parse_precision_pin(p, json));
    let kv = parse_kv_quant(kv_quant, json);
    let min_level = parse_min_fit(min_fit, json);
    let contexts: Vec<u32> = match context {
        Some(c) => vec![c],
        None => llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.to_vec(),
    };

    let db = llmfit_core::models::ModelDatabase::new();
    // `--context` sizes the fit at that length, and the global
    // `--max-context` (or OLLAMA_CONTEXT_LENGTH) caps it either way, as
    // it does for `recommend --family`. The ladder keeps the requested
    // length and marks it clamped.
    let fit_context = match (context, context_limit) {
        (Some(c), Some(cap)) => Some(c.min(cap)),
        (c, cap) => c.or(cap),
    };
    if let Some(request) = layout {
        refuse_duplicate_hostnames(json, &sub_cluster);
        let plan = llmfit_core::family::plan_family_layout_for_engine(
            db.get_all_models(),
            family,
            &sub_cluster,
            &|pool| crate::apply_hardware_overrides(pool.to_system_specs(), overrides),
            fit_context,
            min_level,
            precision_pin,
            &contexts,
            kv,
            request,
            engine,
        );
        refuse_unresolved_family(
            json,
            family,
            &plan.ambiguous,
            plan.analysed == 0 && plan.skipped.is_empty(),
            &plan.suggestions,
        );
        print_layout_plan(
            family,
            plan,
            request,
            &sub_cluster,
            &specs,
            users,
            limit,
            json,
            engine,
        );
        return;
    }
    let plan = llmfit_core::family::plan_family_for_engine(
        db.get_all_models(),
        family,
        &specs,
        fit_context,
        min_level,
        precision_pin,
        &contexts,
        kv,
        engine,
    );
    refuse_unresolved_family(
        json,
        family,
        &plan.ambiguous,
        plan.analysed == 0 && plan.skipped.is_empty(),
        &plan.suggestions,
    );

    let fitting = plan.variants.len();
    eprintln!(
        "Family {}: {} {}-servable variant{} in the catalog, {} fit{} across {}, {} GPUs{}",
        family.trim(),
        plan.analysed,
        engine.label(),
        if plan.analysed == 1 { "" } else { "s" },
        fitting,
        if fitting == 1 { "s" } else { "" },
        llmfit_core::cluster::nodes_label(sub_cluster.node_count()),
        sub_cluster.total_gpu_count(),
        plan.selection_reference
            .as_deref()
            .map_or(String::new(), |r| format!("; base repo {r}")),
    );
    for reason in llmfit_core::family::SkipReason::ALL {
        let n = plan.skipped.iter().filter(|(_, r)| *r == reason).count();
        if n > 0 {
            eprintln!("  left out {}: {}", n, reason.label_for(engine));
        }
    }

    let mut variants = plan.variants;
    variants.truncate(limit);
    let fits: Vec<llmfit_core::fit::ModelFit> = variants.iter().map(|v| v.fit.clone()).collect();

    if csv {
        crate::display::display_csv_fits(&fits);
        return;
    }
    if json {
        let mut doc = serde_json::json!({
            "cluster": cluster_json_fragment(&sub_cluster),
            "system": crate::serve_shared::system_json(&specs),
        });
        let models: Vec<serde_json::Value> = variants
            .iter()
            .map(|v| {
                let mut m = crate::serve_shared::fit_to_json(&v.fit);
                if let Some(obj) = m.as_object_mut() {
                    obj.insert(
                        "precision".to_string(),
                        serde_json::json!(v.precision.label()),
                    );
                    obj.insert("concurrency".to_string(), serde_json::json!(v.concurrency));
                    // The answer to `--users N`, under the key `concurrency
                    // --json` uses; null without the flag or when no context
                    // on the ladder holds that many sessions.
                    obj.insert(
                        "max_context_for_target".to_string(),
                        serde_json::json!(users.and_then(|u| v.concurrency.max_context_for(u))),
                    );
                }
                m
            })
            .collect();
        doc["models"] = serde_json::json!(models);
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).expect("JSON serialization failed")
        );
        return;
    }

    if !fits.is_empty() {
        specs.display();
    }
    crate::display::display_model_fits(&fits);
    if let Some(top) = variants.first() {
        println!();
        println!(
            "Concurrent-session capacity - {} ({})",
            top.fit.model.name,
            top.precision.label()
        );
        println!(
            "  pool {:.1} GB | weights+overhead {:.1} GB resident | {:.1} GB for KV | quant {} | KV {}",
            top.concurrency.pool_gb,
            top.concurrency.weights_resident_gb,
            top.concurrency.kv_budget_gb,
            top.concurrency.quant,
            top.concurrency.kv_quant.label()
        );
        for slot in &top.concurrency.ladder {
            println!(
                "  {:>9}  {:>13}  {:>8} sessions",
                crate::fmt_context_short(slot.effective_context),
                crate::fmt_gb_per_session(slot.per_session_kv_gb),
                slot.max_sessions
            );
        }
        if let Some(u) = users {
            match top.concurrency.max_context_for(u) {
                Some(c) => println!(
                    "  {} concurrent sessions fit up to a {} context.",
                    u,
                    crate::fmt_context_short(c)
                ),
                None => println!(
                    "  {} concurrent sessions do not fit at any listed context.",
                    u
                ),
            }
        }
        for other in variants.iter().skip(1) {
            if let Some(slot) = other.concurrency.ladder.first() {
                println!(
                    "  {} ({}): {} sessions @ {}",
                    other.fit.model.name,
                    other.precision.label(),
                    slot.max_sessions,
                    crate::fmt_context_short(slot.effective_context)
                );
            }
        }
    }
}

/// `b200-1 GPUs 0-7`, or `stage 1 b200-1 GPUs 0-3 | stage 2 b200-2 GPUs 0-3`
/// for a pipeline, or the nodes joined with `+` for a group that spans them.
fn replica_line(
    replica: &llmfit_core::placement::ReplicaPlacement,
    shape: llmfit_core::placement::ReplicaShape,
) -> String {
    let group = |g: &llmfit_core::placement::NodeAllocation| {
        format!(
            "{} GPU{} {}",
            g.hostname,
            if g.gpus.len() == 1 { "" } else { "s" },
            llmfit_core::placement::gpu_ranges(&g.gpus)
        )
    };
    if shape.pp > 1 {
        replica
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| format!("stage {} {}", i + 1, group(g)))
            .collect::<Vec<_>>()
            .join(" | ")
    } else {
        replica
            .groups
            .iter()
            .map(group)
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

/// `1 of 2 requested`, or `1 (max)`.
fn placed_label(packing: &llmfit_core::placement::Packing) -> String {
    match packing.requested {
        Some(n) => format!("{} of {} requested", packing.replicas.len(), n),
        None => format!("{} (the most that fit)", packing.replicas.len()),
    }
}

fn free_gpu_count(packing: &llmfit_core::placement::Packing) -> usize {
    packing.free.iter().map(|g| g.gpus.len()).sum()
}

fn layout_json(v: &llmfit_core::family::LayoutVariant) -> serde_json::Value {
    serde_json::json!({
        "tp": v.packing.shape.tp,
        "pp": v.packing.shape.pp,
        "gpus_per_replica": v.packing.shape.gpus(),
        "requested": v.packing.requested,
        "placed": v.packing.replicas.len(),
        "cross_node_tp": v.packing.cross_node_tp,
        "placements": v.packing.replicas,
        "free": v.packing.free,
        "free_gpus": free_gpu_count(&v.packing),
        "shortfall": v.packing.shortfall,
        "narrower": v.narrower,
    })
}

/// Print a family laid out as replicas (`cluster plan --tp/--pp/--replicas`).
/// Each variant's fit and session estimate describe one replica.
#[allow(clippy::too_many_arguments)]
fn print_layout_plan(
    family: &str,
    plan: llmfit_core::family::LayoutPlan,
    request: llmfit_core::family::LayoutRequest,
    cluster: &ClusterConfig,
    specs: &llmfit_core::hardware::SystemSpecs,
    users: Option<u32>,
    limit: usize,
    json: bool,
    engine: llmfit_core::ClusterEngine,
) {
    let stated = request.tp.map(|tp| llmfit_core::placement::ReplicaShape {
        tp,
        pp: request.pp.unwrap_or(1),
    });
    if plan.variants.is_empty() && plan.analysed > 0 {
        let message = match stated {
            Some(shape) => format!(
                "No {} variant runs as {} on this cluster: the split is not one {} accepts for the model, the cluster cannot supply the GPUs, or a replica's GPUs do not hold it. Run `llmfit cluster plan {}` to see the layout llmfit picks.",
                family.trim(),
                shape.label(),
                engine.label(),
                family.trim()
            ),
            None => format!(
                "No {} variant fits on a single node of this cluster, so there is no node-local replica to place. Pass --tp N to state a wider group (it will span nodes), or run `llmfit cluster plan {}` for one copy over the whole cluster.",
                family.trim(),
                family.trim()
            ),
        };
        fail(json, "cluster_plan_layout_unfit", &message);
    }
    // An exact replica count nobody can meet is a refusal, with the numbers
    // for the best-ranked variant.
    if let Some(best) = plan.variants.first()
        && plan.variants.iter().all(|v| v.packing.is_short())
    {
        let mut message = format!(
            "{} replicas of {} do not fit: {} at {} places {}",
            best.packing.requested.unwrap_or(0),
            family.trim(),
            best.variant.fit.model.name,
            best.packing.shape.label(),
            best.packing.replicas.len()
        );
        if let Some(why) = &best.packing.shortfall {
            message.push_str(&format!("; {why}"));
        }
        if let Some(narrower) = &best.narrower {
            message.push_str(&format!(". {narrower}"));
        }
        message.push('.');
        fail(json, "cluster_plan_replicas_infeasible", &message);
    }

    let fitting = plan.variants.len();
    let mut variants = plan.variants;
    // With an exact count, variants that meet it come first (each group in
    // ranking order), so `-n` cannot hide every working choice behind a
    // higher-ranked variant that places fewer.
    variants.sort_by_key(|v| v.packing.is_short());
    eprintln!(
        "Family {}: {} {}-servable variant{} in the catalog, {} fit{} a replica's GPUs on {}, {} GPUs{}",
        family.trim(),
        plan.analysed,
        engine.label(),
        if plan.analysed == 1 { "" } else { "s" },
        fitting,
        if fitting == 1 { "s" } else { "" },
        llmfit_core::cluster::nodes_label(cluster.node_count()),
        cluster.total_gpu_count(),
        plan.selection_reference
            .as_deref()
            .map_or(String::new(), |r| format!("; base repo {r}")),
    );
    for reason in llmfit_core::family::SkipReason::ALL {
        let n = plan.skipped.iter().filter(|(_, r)| *r == reason).count();
        if n > 0 {
            eprintln!("  left out {}: {}", n, reason.label_for(engine));
        }
    }
    variants.truncate(limit);
    if let Some(v) = variants.iter().find(|v| v.packing.cross_node_tp) {
        eprintln!(
            "⚠️  {} is wider than any node, so each replica's tensor-parallel group spans nodes: every token crosses the interconnect, which the speed estimate does not model.",
            v.packing.shape.label()
        );
    }

    if json {
        let mut doc = serde_json::json!({
            "cluster": cluster_json_fragment(cluster),
            "system": crate::serve_shared::system_json(specs),
            "layout": {
                "tp": request.tp,
                "pp": request.pp,
                "replicas": match request.replicas {
                    llmfit_core::placement::ReplicaRequest::Max => serde_json::json!("max"),
                    llmfit_core::placement::ReplicaRequest::Exactly(n) => serde_json::json!(n),
                },
            },
        });
        let models: Vec<serde_json::Value> = variants
            .iter()
            .map(|v| {
                let mut m = crate::serve_shared::fit_to_json(&v.variant.fit);
                if let Some(obj) = m.as_object_mut() {
                    obj.insert(
                        "precision".to_string(),
                        serde_json::json!(v.variant.precision.label()),
                    );
                    obj.insert(
                        "concurrency".to_string(),
                        serde_json::json!(v.variant.concurrency),
                    );
                    obj.insert(
                        "max_context_for_target".to_string(),
                        serde_json::json!(
                            users.and_then(|u| v.variant.concurrency.max_context_for(u))
                        ),
                    );
                    obj.insert("replicas".to_string(), layout_json(v));
                }
                m
            })
            .collect();
        doc["models"] = serde_json::json!(models);
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).expect("JSON serialization failed")
        );
        return;
    }

    let fits: Vec<llmfit_core::fit::ModelFit> =
        variants.iter().map(|v| v.variant.fit.clone()).collect();
    if !fits.is_empty() {
        specs.display();
        println!("Each row is one replica: its memory and speed are for that replica's GPUs.");
    }
    crate::display::display_model_fits(&fits);
    let Some(top) = variants.first() else {
        return;
    };
    let shape = top.packing.shape;
    println!();
    println!(
        "Replicas - {} ({}) at {}, {} GPU{} each",
        top.variant.fit.model.name,
        top.variant.precision.label(),
        shape.label(),
        shape.gpus(),
        if shape.gpus() == 1 { "" } else { "s" }
    );
    println!("  placed: {}", placed_label(&top.packing));
    for (i, replica) in top.packing.replicas.iter().enumerate() {
        println!("  replica {}: {}", i + 1, replica_line(replica, shape));
    }
    if top.packing.free.is_empty() {
        println!("  free: none");
    } else {
        println!(
            "  free: {} ({} GPU{})",
            top.packing
                .free
                .iter()
                .map(|g| format!(
                    "{} GPU{} {}",
                    g.hostname,
                    if g.gpus.len() == 1 { "" } else { "s" },
                    llmfit_core::placement::gpu_ranges(&g.gpus)
                ))
                .collect::<Vec<_>>()
                .join(", "),
            free_gpu_count(&top.packing),
            if free_gpu_count(&top.packing) == 1 {
                ""
            } else {
                "s"
            }
        );
    }
    if let Some(why) = &top.packing.shortfall {
        println!("  not placed: {why}");
    }
    if let Some(narrower) = &top.narrower {
        println!("  {narrower}");
    }
    let placed = top.packing.replicas.len() as u64;
    println!(
        "  per replica: pool {:.1} GB | weights+overhead {:.1} GB resident | {:.1} GB for KV | quant {} | KV {}",
        top.variant.concurrency.pool_gb,
        top.variant.concurrency.weights_resident_gb,
        top.variant.concurrency.kv_budget_gb,
        top.variant.concurrency.quant,
        top.variant.concurrency.kv_quant.label()
    );
    for slot in &top.variant.concurrency.ladder {
        println!(
            "  {:>9}  {:>13}  {:>8} sessions per replica  {:>8} across {} replica{}",
            crate::fmt_context_short(slot.effective_context),
            crate::fmt_gb_per_session(slot.per_session_kv_gb),
            slot.max_sessions,
            u64::from(slot.max_sessions) * placed,
            placed,
            if placed == 1 { "" } else { "s" }
        );
    }
    if let Some(u) = users {
        match top.variant.concurrency.max_context_for(u) {
            Some(c) => println!(
                "  {} concurrent sessions per replica fit up to a {} context.",
                u,
                crate::fmt_context_short(c)
            ),
            None => println!(
                "  {} concurrent sessions per replica do not fit at any listed context.",
                u
            ),
        }
    }
    for other in variants.iter().skip(1) {
        println!(
            "  {} ({}): {}, placed {}, {} GPU{} free",
            other.variant.fit.model.name,
            other.variant.precision.label(),
            other.packing.shape.label(),
            placed_label(&other.packing),
            free_gpu_count(&other.packing),
            if free_gpu_count(&other.packing) == 1 {
                ""
            } else {
                "s"
            }
        );
    }
}

/// The letter a workload is drawn with in the node map: A, B, C, ...
fn workload_letter(index: usize) -> char {
    char::from(b'A' + (index % 26) as u8)
}

/// Paint `text` as workload `index`: its colour as the background when
/// `block`, else as the text colour. Plain when output is not a terminal.
fn workload_paint(index: usize, text: &str, block: bool) -> colored::ColoredString {
    use colored::{Color, Colorize};
    const COLORS: [Color; 8] = [
        Color::Cyan,
        Color::Magenta,
        Color::Yellow,
        Color::Blue,
        Color::BrightRed,
        Color::Green,
        Color::BrightBlue,
        Color::BrightMagenta,
    ];
    let color = COLORS[index % COLORS.len()];
    if block {
        text.color(Color::Black).on_color(color).bold()
    } else {
        text.color(color).bold()
    }
}

/// The error kind for exact replica counts that were not all placed. A
/// search that stopped at its limit proves nothing, so it has its own kind:
/// `cluster_place_infeasible` always means no assignment exists.
fn place_failure_kind(outcome: llmfit_core::placement::ExactOutcome) -> &'static str {
    match outcome {
        llmfit_core::placement::ExactOutcome::NotFound => "cluster_place_search_limit",
        _ => "cluster_place_infeasible",
    }
}

/// Place several models on the saved cluster (`cluster place`).
#[allow(clippy::too_many_arguments)]
fn run_cluster_place(
    workloads: &[String],
    nodes: Option<String>,
    context: Option<u32>,
    kv_quant: Option<String>,
    min_fit: &str,
    json: bool,
    overrides: &crate::HardwareOverrides,
    context_limit: Option<u32>,
    engine: llmfit_core::ClusterEngine,
) {
    use llmfit_core::family::WorkloadError;
    use llmfit_core::placement::ExactOutcome;

    let specs_in: Vec<llmfit_core::family::WorkloadSpec> =
        workloads.iter().map(|w| parse_workload(w, json)).collect();
    let (cluster, specs) = load_planning_cluster(json, nodes.as_deref(), overrides, engine);
    refuse_duplicate_hostnames(json, &cluster);
    let kv = parse_kv_quant(kv_quant, json);
    let min_level = parse_min_fit(min_fit, json);
    let contexts: Vec<u32> = match context {
        Some(c) => vec![c],
        None => llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.to_vec(),
    };
    let fit_context = match (context, context_limit) {
        (Some(c), Some(cap)) => Some(c.min(cap)),
        (c, cap) => c.or(cap),
    };
    let db = llmfit_core::models::ModelDatabase::new();
    let plan = match llmfit_core::family::place_workloads_for_engine(
        db.get_all_models(),
        &cluster,
        &|pool| crate::apply_hardware_overrides(pool.to_system_specs(), overrides),
        fit_context,
        min_level,
        &contexts,
        kv,
        &specs_in,
        engine,
    ) {
        Ok(plan) => plan,
        Err((index, error)) => {
            let family = specs_in[index].family.trim();
            match error {
                WorkloadError::Ambiguous(names) => {
                    refuse_unresolved_family(json, family, &names, false, &[])
                }
                WorkloadError::NotFound(close) => {
                    refuse_unresolved_family(json, family, &[], true, &close)
                }
                WorkloadError::NoNodeLocalVariant => {}
            }
            fail(
                json,
                "cluster_place_no_node_local_variant",
                &format!(
                    "No {family} variant runs on a single node of this cluster with these settings, and `cluster place` keeps every replica on one node. Try another precision or tp=, or see `llmfit cluster plan {family}` for a layout across nodes."
                ),
            )
        }
    };

    let label = |i: usize| {
        let w = &plan.workloads[i];
        format!(
            "{} ({}) at TP={}",
            w.variant.fit.model.name,
            w.variant.precision.label(),
            w.tp
        )
    };
    if plan.packing.exact != ExactOutcome::Placed {
        let short: Vec<String> = plan
            .packing
            .workloads
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let n = p.requested?;
                ((p.replicas.len() as u64) < u64::from(n))
                    .then(|| format!("{} places {} of {}", label(i), p.replicas.len(), n))
            })
            .collect();
        let total: u32 = cluster.nodes.iter().map(|n| n.gpu_count).sum();
        let wanted: u64 = plan
            .packing
            .workloads
            .iter()
            .filter_map(|p| p.requested.map(|n| u64::from(n) * u64::from(p.tp)))
            .sum();
        let message = format!(
            "The requested replicas do not all fit on {} with {} GPUs: they need {} GPUs in whole groups on single nodes, and {}. Placing the largest groups first: {}.",
            llmfit_core::cluster::nodes_label(cluster.node_count()),
            total,
            wanted,
            match plan.packing.exact {
                ExactOutcome::Impossible => "no assignment exists (every one was tried)",
                _ => "none was found within the search limit",
            },
            short.join("; ")
        );
        fail(json, place_failure_kind(plan.packing.exact), &message);
    }

    let free_gpus: usize = plan.packing.free.iter().map(|g| g.gpus.len()).sum();
    if json {
        let workloads_json: Vec<serde_json::Value> = plan
            .workloads
            .iter()
            .zip(&plan.packing.workloads)
            .map(|(w, p)| {
                serde_json::json!({
                    "family": w.spec.family.trim(),
                    "precision": w.variant.precision.label(),
                    "tp": w.tp,
                    "requested": p.requested,
                    "placed": p.replicas.len(),
                    "placements": p.replicas,
                    "shortfall": p.shortfall,
                    "narrower": w.narrower,
                    "model": crate::serve_shared::fit_to_json(&w.variant.fit),
                    "concurrency": w.variant.concurrency,
                })
            })
            .collect();
        let doc = serde_json::json!({
            "cluster": cluster_json_fragment(&cluster),
            "system": crate::serve_shared::system_json(&specs),
            "workloads": workloads_json,
            "free": plan.packing.free,
            "free_gpus": free_gpus,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&doc).expect("JSON serialization failed")
        );
        return;
    }

    println!(
        "Placement on {}, {} GPUs",
        llmfit_core::cluster::nodes_label(cluster.node_count()),
        cluster.total_gpu_count()
    );
    println!();
    // One line per model: what was chosen, how many, and what one replica
    // gives. Columns are padded before colouring so they line up.
    let rows: Vec<[String; 5]> = plan
        .workloads
        .iter()
        .zip(&plan.packing.workloads)
        .map(|(w, p)| {
            let conc = &w.variant.concurrency;
            [
                w.variant.fit.model.name.clone(),
                w.variant.precision.label().to_string(),
                format!("TP={}", w.tp),
                match p.requested {
                    Some(n) => format!("{} of {}", p.replicas.len(), n),
                    None => format!("{} (max)", p.replicas.len()),
                },
                format!(
                    "{:.0} GB · ~{:.0} tok/s{}",
                    conc.pool_gb,
                    w.variant.fit.estimated_tps,
                    conc.ladder.first().map_or(String::new(), |slot| format!(
                        " · {} sessions @ {}",
                        slot.max_sessions,
                        crate::fmt_context_short(slot.effective_context)
                    ))
                ),
            ]
        })
        .collect();
    let headers = ["Model", "Served", "Layout", "Replicas", "Each replica"];
    let widths: Vec<usize> = (0..5)
        .map(|col| {
            rows.iter()
                .map(|r| r[col].chars().count())
                .chain([headers[col].chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |cells: &[String; 5]| {
        (0..5)
            .map(|col| format!("{:<width$}", cells[col], width = widths[col]))
            .collect::<Vec<_>>()
            .join("  ")
    };
    {
        use colored::Colorize;
        println!("    {}", line(&headers.map(str::to_string)).dimmed());
    }
    for (i, row) in rows.iter().enumerate() {
        println!(
            " {}  {}",
            workload_paint(i, &workload_letter(i).to_string(), false),
            line(row).trim_end()
        );
    }
    for (i, p) in plan.packing.workloads.iter().enumerate() {
        // With nothing free there is nothing to explain.
        if let (None, Some(why), true) = (p.requested, &p.shortfall, free_gpus > 0) {
            println!("    {}: {why}", workload_letter(i));
        }
    }

    // One row per node, one cell per GPU: the model's letter and which of
    // its replicas the GPU belongs to.
    println!();
    let width = cluster
        .nodes
        .iter()
        .map(|n| n.hostname.chars().count())
        .max()
        .unwrap_or(0);
    for node in cluster.nodes.iter().filter(|n| n.gpu_count > 0) {
        let mut cells: Vec<Option<(usize, usize)>> = vec![None; node.gpu_count as usize];
        for (i, p) in plan.packing.workloads.iter().enumerate() {
            for (r, replica) in p.replicas.iter().enumerate() {
                if replica.hostname != node.hostname {
                    continue;
                }
                for &gpu in &replica.gpus {
                    if let Some(cell) = cells.get_mut(gpu as usize) {
                        *cell = Some((i, r + 1));
                    }
                }
            }
        }
        println!(
            " {:<width$}  {}",
            node.hostname,
            cells
                .iter()
                .map(|cell| match cell {
                    Some((i, r)) =>
                        workload_paint(*i, &format!(" {}{:<2}", workload_letter(*i), r), true)
                            .to_string(),
                    None => " ·  ".to_string(),
                })
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    println!();
    println!(
        " Each cell is one GPU: the model's letter and its replica number. {} GPU{} free (·).",
        free_gpus,
        if free_gpus == 1 { "" } else { "s" }
    );
}

// ── Prompt helpers ─────────────────────────────────────────────────────────────

/// Print `prompt` (no newline), then read one line from stdin, trimmed.
fn read_line(prompt: &str) -> Result<String, String> {
    print!("{}", prompt);
    io::stdout().flush().ok();
    let mut input = String::new();
    io::stdin()
        .lock()
        .read_line(&mut input)
        .map_err(|e| format!("Read error: {}", e))?;
    Ok(input.trim().to_string())
}

/// Prompt for a `u32` value with a default, warning on invalid non-empty input.
///
/// Empty input (pressing Enter) silently accepts the default.
/// A zero value for prompts where > 0 is required will warn and use the default.
fn prompt_u32(label: &str, default: u32) -> u32 {
    let input = read_line(&format!("  {} [{}]: ", label, default)).unwrap_or_default();
    match input.parse::<u32>() {
        Ok(n) if n > 0 => n,
        Ok(_) => {
            eprintln!("⚠️  Value must be > 0; using default {}", default);
            default
        }
        Err(_) if input.is_empty() => default,
        Err(_) => {
            eprintln!("⚠️  Invalid number '{}', using default {}", input, default);
            default
        }
    }
}

/// Prompt for a `f64` value with a default, warning on invalid non-empty input.
///
/// Empty input (pressing Enter) silently accepts the default.
/// Values < 0 warn and use the default.
fn prompt_f64(label: &str, default: f64) -> f64 {
    let input = read_line(&format!("  {} [{}]: ", label, default)).unwrap_or_default();
    if input.is_empty() {
        return default;
    }
    match input.parse::<f64>() {
        Ok(v) if v >= 0.0 => v,
        Ok(_) => {
            eprintln!("⚠️  Value must be >= 0; using default {}", default);
            default
        }
        Err(_) => {
            eprintln!("⚠️  Invalid number '{}', using default {}", input, default);
            default
        }
    }
}

/// Increment the last octet of an IPv4 address.
fn increment_ip(ip: &str, offset: u8) -> Result<String, String> {
    let parts: Vec<&str> = ip.rsplitn(2, '.').collect();
    if parts.len() == 2
        && let Ok(last_octet) = parts[0].parse::<u8>()
    {
        if let Some(new_octet) = last_octet.checked_add(offset) {
            return Ok(format!("{}.{}", parts[1], new_octet));
        } else {
            return Err(format!(
                "IP octet overflow: {}.{} + {} exceeds 255",
                parts[1], last_octet, offset
            ));
        }
    }
    Err(format!("Invalid IP address: {}", ip))
}

/// Validate an IP address or hostname string.
fn validate_ip_or_hostname(input: &str) -> Result<(), String> {
    if input.is_empty() || input.contains(' ') {
        return Err(format!("Invalid IP or hostname: '{}'", input));
    }
    // If it looks like an IP, validate each octet
    if input.chars().all(|c| c.is_ascii_digit() || c == '.') {
        let octets: Vec<&str> = input.split('.').collect();
        if octets.len() != 4 || octets.iter().any(|o| o.parse::<u8>().is_err()) {
            return Err(format!("Invalid IPv4 address: '{}'", input));
        }
    } else if !input
        .chars()
        .all(|c| c.is_alphanumeric() || c == '-' || c == '.')
    {
        return Err(format!("Invalid hostname: '{}'", input));
    }
    Ok(())
}

// ── Interactive cluster init ───────────────────────────────────────────────────

/// Save the config, then print where it went.
fn save_and_report(cluster: &ClusterConfig) -> Result<(), String> {
    cluster.save()?;
    if let Some(path) = ClusterConfig::config_path() {
        println!("  Saved to {}", path.display());
    }
    println!();
    Ok(())
}

/// Run the interactive cluster initialization flow.
/// Returns the created/updated `ClusterConfig`.
fn interactive_init() -> Result<ClusterConfig, String> {
    const DEFAULT_RAY_PORT: u16 = 8265;

    println!();
    println!("  === Remote GPU Cluster Setup ===");
    println!();

    // Step 1: Get head node IP
    // Interactive discovery talks plain HTTP to host:port. For an https://
    // dashboard (e.g. behind a TLS proxy) use `cluster init --ray-url`.
    println!(
        "  (Ray Dashboard over HTTPS? Use `llmfit cluster init --ray-url https://…` instead.)"
    );
    let head_ip = read_line("  Head node IP or hostname: ")?;
    if head_ip.is_empty() {
        return Err("Head node IP is required".to_string());
    }
    validate_ip_or_hostname(&head_ip)?;

    // Step 2: Try Ray Dashboard API
    let port_input = read_line(&format!("  Ray Dashboard port [{}]: ", DEFAULT_RAY_PORT))?;
    let ray_port: u16 = if port_input.is_empty() {
        DEFAULT_RAY_PORT
    } else {
        match port_input.parse::<u16>() {
            Ok(p) => p,
            Err(_) => {
                eprintln!(
                    "⚠️  Invalid port '{}', using default {}",
                    port_input, DEFAULT_RAY_PORT
                );
                DEFAULT_RAY_PORT
            }
        }
    };

    println!();
    println!(
        "  Connecting to Ray Dashboard at {}:{}...",
        head_ip, ray_port
    );

    warn_if_insecure(Some(&RayEndpoint {
        https: false,
        host: head_ip.clone(),
        port: ray_port,
    }));
    match ClusterConfig::discover_from_ray(&head_ip, ray_port) {
        Ok(mut cluster) => {
            println!("  Found {} node(s) via Ray API.", cluster.node_count());

            // Ray reports the GPU model and VRAM when the node's dashboard
            // agent can read GPU stats. Prompt once for the GPU nodes it
            // could not; CPU-only nodes (e.g. a head node) keep 0 GPUs / 0 GB.
            let gpu_nodes = cluster.nodes.iter().filter(|n| n.gpu_count > 0).count();
            let missing = cluster.zero_vram_gpu_nodes();
            if gpu_nodes > 0 {
                if missing.is_empty() {
                    println!("  Ray reported GPU model and VRAM for every GPU node.");
                } else {
                    // 0 would save a config `--cluster` then refuses.
                    let vram = Some(prompt_f64(
                        &format!(
                            "GPU VRAM per GPU for {} GPU node(s) Ray reported no VRAM for (GB)",
                            missing.len()
                        ),
                        80.0,
                    ))
                    .filter(|v| *v > 0.0)
                    .ok_or("GPU VRAM per GPU must be greater than 0")?;
                    for i in missing {
                        cluster.nodes[i].gpu_vram_gb = vram;
                    }
                }
                if cluster.nodes.len() > gpu_nodes {
                    println!(
                        "  {} node(s) report no GPUs and are counted for RAM/CPU only.",
                        cluster.nodes.len() - gpu_nodes
                    );
                }
                println!("  Mixed GPU types? Edit gpu_vram_gb per node in the saved config.");
            } else {
                println!("  Ray reports no GPUs on any node.");
            }

            print_cluster(&cluster);
            save_and_report(&cluster)?;
            Ok(cluster)
        }
        Err(e) => {
            println!("  Could not reach Ray Dashboard: {}", e);
            println!();

            // Fallback: manual config
            let count_input = read_line("  How many GPU nodes? ")?;
            let node_count: usize = match count_input.parse() {
                Ok(n) if n >= 1 => n,
                Ok(_) => {
                    return Err("Node count must be at least 1".to_string());
                }
                Err(_) => {
                    return Err(format!("'{}' is not a valid number", count_input));
                }
            };

            // VRAM is required — reject empty/non-numeric with an actionable error.
            let vram_input = read_line("  GPU VRAM per GPU (GB): ")?;
            let vram_gb: f64 = vram_input
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    format!(
                        "Invalid VRAM value '{}' — expected a positive number like 80",
                        vram_input
                    )
                })?;

            let gpu_name = read_line("  GPU name [GPU]: ")?;
            let gpu_name = if gpu_name.is_empty() {
                "GPU".to_string()
            } else {
                gpu_name
            };

            // RAM and CPU cores: 0 means "unknown" — use prompt helpers that accept 0.
            let ram_gb = prompt_f64("RAM per node (GB) [0 = unknown]", 0.0);

            let cpu_cores: usize = {
                let t = read_line("  CPU cores per node [0 = unknown]: ").unwrap_or_default();
                if t.is_empty() {
                    0
                } else {
                    match t.parse::<usize>() {
                        Ok(n) => n,
                        Err(_) => {
                            eprintln!("⚠️  Invalid number '{}', using 0", t);
                            0
                        }
                    }
                }
            };

            let gpus_per_node = prompt_u32("GPUs per node", 1);

            // Build nodes
            let mut nodes = Vec::with_capacity(node_count);
            for i in 0..node_count {
                let is_head = i == 0;
                let ip = if is_head {
                    head_ip.clone()
                } else {
                    // u8::try_from guards against > 256 node clusters silently wrapping.
                    let default_ip = match u8::try_from(i) {
                        Ok(offset) => {
                            increment_ip(&head_ip, offset).unwrap_or_else(|_| head_ip.clone())
                        }
                        Err(_) => {
                            eprintln!(
                                "⚠️  Cannot auto-increment IP for node {} (max 256 nodes); \
                                 using head IP as placeholder — enter the correct IP below.",
                                i + 1
                            );
                            head_ip.clone()
                        }
                    };
                    let ip = read_line(&format!("  Node {} IP [{}]: ", i + 1, default_ip))?;
                    if ip.is_empty() {
                        default_ip
                    } else {
                        validate_ip_or_hostname(&ip)?;
                        ip
                    }
                };

                nodes.push(ClusterNode {
                    hostname: format!("node-{}", i + 1),
                    ip,
                    gpu_name: gpu_name.clone(),
                    gpu_vram_gb: vram_gb,
                    total_ram_gb: ram_gb,
                    cpu_cores,
                    gpu_count: gpus_per_node,
                    // Interactive entry has no allocatable-vs-free notion.
                    allocatable_gpu_count: None,
                    unified_memory: false,
                    is_head,
                    backend: None,
                });
            }

            let mut cluster = ClusterConfig::from_nodes(&head_ip, nodes);
            cluster.ray_port = ray_port;

            println!();
            print_cluster(&cluster);
            save_and_report(&cluster)?;

            Ok(cluster)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a completed search may claim that nothing fits.
    #[test]
    fn a_search_cut_short_is_not_reported_as_infeasible() {
        use llmfit_core::placement::ExactOutcome;
        assert_eq!(
            place_failure_kind(ExactOutcome::Impossible),
            "cluster_place_infeasible"
        );
        assert_eq!(
            place_failure_kind(ExactOutcome::NotFound),
            "cluster_place_search_limit"
        );
    }

    fn node(hostname: &str, gpu_count: u32, is_head: bool) -> ClusterNode {
        ClusterNode {
            hostname: hostname.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "H100".to_string(),
            gpu_vram_gb: 80.0,
            total_ram_gb: 512.0,
            cpu_cores: 64,
            gpu_count,
            allocatable_gpu_count: None,
            unified_memory: false,
            is_head,
            backend: None,
        }
    }

    #[test]
    fn discovery_asks_for_the_backend_instead_of_silently_assuming_cuda() {
        let mut cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("framework", 1, true)]);
        let warnings = discovery_warnings(&cluster);
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("framework") && w.contains("backend = ")),
            "{warnings:?}"
        );
        cluster.nodes[0].backend = Some(llmfit_core::hardware::GpuBackend::Rocm);
        assert!(discovery_warnings(&cluster).is_empty());
        // The JSON document carries the same warnings and the node backend.
        cluster.nodes[0].backend = None;
        let doc = init_json(&cluster, &discovery_warnings(&cluster), &[]);
        assert_eq!(doc["warnings"].as_array().unwrap().len(), 1);
        assert!(doc["cluster"]["nodes"][0]["backend"].is_null());
    }

    #[test]
    fn interactive_init_also_names_nodes_without_a_backend() {
        let mut cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("framework", 1, true)]);
        let warnings = init_warnings(&cluster, InitSource::Interactive);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("framework") && warnings[0].contains("backend = "));
        cluster.nodes[0].backend = Some(llmfit_core::hardware::GpuBackend::Rocm);
        assert!(init_warnings(&cluster, InitSource::Interactive).is_empty());
    }

    #[test]
    fn kubernetes_init_warns_only_about_missing_gpu_memory() {
        // No backend set, which Ray discovery would warn about: Kubernetes
        // discovery always sets it, so only missing VRAM is reported.
        let mut cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("b200-1", 8, false)]);
        assert!(init_warnings(&cluster, InitSource::Kubernetes).is_empty());
        cluster.nodes[0].gpu_vram_gb = 0.0;
        let warnings = init_warnings(&cluster, InitSource::Kubernetes);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("nvidia.com/gpu.memory") && warnings[0].contains("--memory"));
        // Snapshot notes are a separate JSON key, present only when there are any.
        let notes = ["8 of 8 allocatable GPUs are free on 1 node".to_string()];
        let doc = init_json(&cluster, &warnings, &notes);
        assert_eq!(doc["notes"].as_array().unwrap().len(), 1);
        assert!(init_json(&cluster, &warnings, &[]).get("notes").is_none());
    }

    #[test]
    fn configured_line_pluralises_nodes() {
        let one = ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 1, true)]);
        assert_eq!(
            configured_line(&one),
            "Cluster configured: 1 node, 80 GB total VRAM"
        );
        let two =
            ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 1, true), node("b", 1, false)]);
        assert_eq!(
            configured_line(&two),
            "Cluster configured: 2 nodes, 160 GB total VRAM"
        );
    }

    #[test]
    fn cluster_json_reports_totals_and_nodes() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("head", 0, true), node("worker", 8, false)],
        );
        let json = cluster_json(&cluster);
        let c = &json["cluster"];
        assert_eq!(c["node_count"], 2);
        assert_eq!(c["head_ip"], "10.0.0.1");
        assert_eq!(c["total_gpus"], 8);
        assert_eq!(c["total_vram_gb"], 640.0);
        assert_eq!(c["total_ram_gb"], 1024.0);
        assert_eq!(c["total_cpu_cores"], 128);
        let nodes = c["nodes"].as_array().expect("nodes array");
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0]["hostname"], "head");
        assert_eq!(nodes[0]["is_head"], true);
        assert_eq!(nodes[1]["gpu_count"], 8);
        assert_eq!(nodes[1]["vram_gb"], 80.0);
    }

    // ─────────────────────────────────────────────────────────────────────────
    // increment_ip edge cases
    // ─────────────────────────────────────────────────────────────────────────

    #[test]
    fn test_increment_ip_normal() {
        assert_eq!(increment_ip("192.168.0.1", 1).unwrap(), "192.168.0.2");
    }

    #[test]
    fn test_increment_ip_no_change() {
        assert_eq!(increment_ip("192.168.0.0", 0).unwrap(), "192.168.0.0");
    }

    #[test]
    fn test_increment_ip_larger_offset() {
        assert_eq!(increment_ip("10.0.0.1", 10).unwrap(), "10.0.0.11");
    }

    #[test]
    fn test_increment_ip_max_valid() {
        assert_eq!(increment_ip("10.0.0.0", 255).unwrap(), "10.0.0.255");
    }

    #[test]
    fn test_increment_ip_boundary_255_plus_0() {
        assert_eq!(increment_ip("192.168.0.255", 0).unwrap(), "192.168.0.255");
    }

    #[test]
    fn test_increment_ip_overflow() {
        let result = increment_ip("192.168.0.254", 2);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("overflow"));
    }

    #[test]
    fn test_increment_ip_invalid_no_dots() {
        let result = increment_ip("invalid", 1);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid IP"));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // IP / hostname validation
    // ─────────────────────────────────────────────────────────────────────────

    #[test]
    fn test_validate_valid_ip() {
        assert!(validate_ip_or_hostname("192.168.1.1").is_ok());
        assert!(validate_ip_or_hostname("10.0.0.1").is_ok());
    }

    #[test]
    fn test_validate_valid_hostname() {
        assert!(validate_ip_or_hostname("gpu-node-1").is_ok());
        assert!(validate_ip_or_hostname("my.cluster.local").is_ok());
    }

    #[test]
    fn test_validate_invalid_empty() {
        assert!(validate_ip_or_hostname("").is_err());
    }

    #[test]
    fn test_validate_invalid_spaces() {
        assert!(validate_ip_or_hostname("10.0.0 .1").is_err());
    }

    #[test]
    fn test_validate_invalid_ip_too_few_octets() {
        assert!(validate_ip_or_hostname("10.0.1").is_err());
    }

    #[test]
    fn test_validate_invalid_ip_octet_overflow() {
        assert!(validate_ip_or_hostname("10.0.0.256").is_err());
    }
}
