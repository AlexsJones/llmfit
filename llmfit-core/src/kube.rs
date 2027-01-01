//! Kubernetes discovery for cluster mode.
//!
//! Builds a [`ClusterConfig`] from what `kubectl` reports: GPU nodes from
//! `get nodes`, and (unless total capacity is asked for) the GPUs running
//! pods already hold from `get pods`, so the config describes the GPUs that
//! are free to schedule on right now.
//!
//! llmfit shells out to `kubectl` instead of linking a Kubernetes client, so
//! whatever authentication the kubeconfig uses (exec plugins, OIDC, client
//! certificates) works the way it does for the user. Parsing is separate from
//! fetching: [`cluster_from_kube`] is a pure function over the two JSON
//! documents.
//!
//! Nothing here writes to the cluster. Both calls are read-only `get`s.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use crate::cluster::{CLUSTER_CONFIG_VERSION, ClusterConfig, ClusterNode};
use crate::hardware::GpuBackend;

/// Environment variable naming the `kubectl` binary to run (for example
/// `oc`, or a wrapper). Defaults to `kubectl` on `PATH`.
pub const KUBECTL_ENV: &str = "LLMFIT_KUBECTL";

/// How one vendor's GPUs appear on a node: the extended resource pods
/// request, and the node labels that describe the cards.
struct GpuVendor {
    /// Extended resource name, e.g. `nvidia.com/gpu`.
    resource: &'static str,
    backend: GpuBackend,
    /// Label holding the GPU model.
    product_label: &'static str,
    /// Label holding per-GPU memory.
    memory_label: &'static str,
    /// Unit of a bare number in `memory_label`.
    memory_unit: MemoryUnit,
    /// Prefixed to a product name that does not name the vendor itself.
    vendor_prefix: &'static str,
    /// Words that show a product name already names the vendor.
    vendor_words: &'static [&'static str],
}

#[derive(Clone, Copy)]
enum MemoryUnit {
    Mib,
    Gib,
}

/// NVIDIA labels come from GPU Feature Discovery (`nvidia.com/gpu.product`,
/// and `nvidia.com/gpu.memory` in MiB). AMD labels come from the AMD GPU
/// operator's node labeller (`amd.com/gpu.product-name`, and
/// `amd.com/gpu.vram` such as `192G`).
const GPU_VENDORS: &[GpuVendor] = &[
    GpuVendor {
        resource: "nvidia.com/gpu",
        backend: GpuBackend::Cuda,
        product_label: "nvidia.com/gpu.product",
        memory_label: "nvidia.com/gpu.memory",
        memory_unit: MemoryUnit::Mib,
        vendor_prefix: "NVIDIA",
        vendor_words: &["nvidia", "tesla", "geforce", "quadro"],
    },
    GpuVendor {
        resource: "amd.com/gpu",
        backend: GpuBackend::Rocm,
        product_label: "amd.com/gpu.product-name",
        memory_label: "amd.com/gpu.vram",
        memory_unit: MemoryUnit::Gib,
        vendor_prefix: "AMD",
        vendor_words: &["amd", "radeon", "instinct"],
    },
];

/// Where and how to read the cluster.
#[derive(Debug, Clone, Default)]
pub struct KubeOptions {
    /// `--kubeconfig` for kubectl. `None` leaves kubectl's own lookup
    /// (`KUBECONFIG`, then `~/.kube/config`).
    pub kubeconfig: Option<PathBuf>,
    /// `--context` for kubectl. `None` uses the kubeconfig's current context.
    pub context: Option<String>,
    /// Label selector limiting which nodes are read, e.g.
    /// `nvidia.com/gpu.product=NVIDIA-B200`.
    pub selector: Option<String>,
    /// Count every allocatable GPU instead of only the free ones. Skips the
    /// pod listing, so it needs only permission to read nodes.
    pub total_capacity: bool,
}

/// A discovered cluster and what discovery left out of it.
#[derive(Debug, Clone)]
pub struct KubeDiscovery {
    pub cluster: ClusterConfig,
    /// Human-readable facts about the snapshot: GPUs in use, nodes skipped.
    pub notes: Vec<String>,
}

/// Parse a Kubernetes resource quantity (`"8"`, `"1500m"`, `"2113411232Ki"`,
/// `"1.5Gi"`, `"2G"`, `"1e3"`) into its base value: bytes for memory, a count
/// for everything else. `None` for an empty or malformed quantity.
pub fn parse_quantity(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    const SUFFIXES: &[(&str, f64)] = &[
        ("Ki", 1024.0),
        ("Mi", 1024.0 * 1024.0),
        ("Gi", 1024.0 * 1024.0 * 1024.0),
        ("Ti", 1024.0 * 1024.0 * 1024.0 * 1024.0),
        ("Pi", 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0),
        ("Ei", 1152921504606846976.0),
        ("n", 1e-9),
        ("u", 1e-6),
        ("m", 1e-3),
        ("k", 1e3),
        ("M", 1e6),
        ("G", 1e9),
        ("T", 1e12),
        ("P", 1e15),
        ("E", 1e18),
    ];
    let (number, scale) = SUFFIXES
        .iter()
        .find_map(|(suffix, scale)| s.strip_suffix(suffix).map(|n| (n, *scale)))
        .unwrap_or((s, 1.0));
    let value = number.parse::<f64>().ok()? * scale;
    (value.is_finite() && value >= 0.0).then_some(value)
}

/// A whole number of devices from a quantity. Extended resources are
/// integers; anything else (or a negative or fractional value) is 0.
fn device_count(raw: Option<&serde_json::Value>) -> u32 {
    raw.and_then(quantity_value)
        .filter(|v| v.fract() == 0.0 && *v <= u32::MAX as f64)
        .map_or(0, |v| v as u32)
}

/// A quantity that kubectl may print as a string (`"8"`) or a bare number.
fn quantity_value(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::String(s) => parse_quantity(s),
        serde_json::Value::Number(n) => n.as_f64().filter(|v| *v >= 0.0),
        _ => None,
    }
}

/// The items of a `kubectl get ... -o json` list, or the document itself
/// when it is a single object.
fn list_items(doc: &serde_json::Value) -> Vec<&serde_json::Value> {
    match doc.get("items").and_then(|i| i.as_array()) {
        Some(items) => items.iter().collect(),
        None if doc.get("metadata").is_some() => vec![doc],
        None => Vec::new(),
    }
}

/// One pod's effective request for an extended resource: the larger of the
/// sum over its app containers (plus sidecar init containers, which keep
/// running) and the largest ordinary init container, as the scheduler
/// counts it.
fn pod_gpu_request(pod: &serde_json::Value, resource: &str) -> u32 {
    let request = |c: &serde_json::Value| {
        let res = c.get("resources");
        device_count(
            res.and_then(|r| r.get("requests"))
                .and_then(|r| r.get(resource))
                .or_else(|| {
                    res.and_then(|r| r.get("limits"))
                        .and_then(|r| r.get(resource))
                }),
        )
    };
    let containers = |key: &str| {
        pod.pointer(&format!("/spec/{key}"))
            .and_then(|c| c.as_array())
            .map(|c| c.iter().collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let is_sidecar =
        |c: &serde_json::Value| c.get("restartPolicy").and_then(|p| p.as_str()) == Some("Always");
    // Init containers start in order. A sidecar (restartable init
    // container) keeps running once started, so an ordinary init
    // container runs beside every sidecar listed before it.
    let mut sidecars: u32 = 0;
    let mut init_peak: u32 = 0;
    for c in containers("initContainers") {
        if is_sidecar(c) {
            sidecars += request(c);
        } else {
            init_peak = init_peak.max(sidecars + request(c));
        }
    }
    let running: u32 = containers("containers")
        .iter()
        .map(|c| request(c))
        .sum::<u32>()
        + sidecars;
    running.max(init_peak)
}

/// Whether a pod has finished and so holds and asks for nothing.
fn pod_has_finished(pod: &serde_json::Value) -> bool {
    matches!(
        pod.pointer("/status/phase").and_then(|p| p.as_str()),
        Some("Succeeded" | "Failed")
    )
}

/// The node a pod is bound to, if the scheduler has placed it.
fn pod_node(pod: &serde_json::Value) -> Option<&str> {
    pod.pointer("/spec/nodeName")
        .and_then(|n| n.as_str())
        .filter(|n| !n.is_empty())
}

/// GPUs each node's pods hold, per extended resource name.
///
/// Pods that have finished (`Succeeded`, `Failed`) and pods not yet bound
/// to a node hold nothing; see [`unbound_gpu_demand`] for the latter.
fn gpu_requests_by_node(pods: &serde_json::Value) -> HashMap<String, HashMap<&'static str, u32>> {
    let mut held: HashMap<String, HashMap<&'static str, u32>> = HashMap::new();
    for pod in list_items(pods) {
        if pod_has_finished(pod) {
            continue;
        }
        let Some(node) = pod_node(pod) else {
            continue;
        };
        for vendor in GPU_VENDORS {
            let gpus = pod_gpu_request(pod, vendor.resource);
            if gpus > 0 {
                *held
                    .entry(node.to_string())
                    .or_default()
                    .entry(vendor.resource)
                    .or_insert(0) += gpus;
            }
        }
    }
    held
}

/// GPU pods the scheduler has not placed: how many, and the GPUs they ask
/// for. They hold nothing yet, so they are not taken off any node's free
/// count, but the scheduler will give them the next GPUs that come free.
fn unbound_gpu_demand(pods: &serde_json::Value) -> (usize, u32) {
    let mut waiting = 0usize;
    let mut gpus = 0u32;
    for pod in list_items(pods) {
        if pod_has_finished(pod) || pod_node(pod).is_some() {
            continue;
        }
        let asked: u32 = GPU_VENDORS
            .iter()
            .map(|v| pod_gpu_request(pod, v.resource))
            .sum();
        if asked > 0 {
            waiting += 1;
            gpus += asked;
        }
    }
    (waiting, gpus)
}

/// The keys of a node's taints that keep ordinary pods off it
/// (`NoSchedule` or `NoExecute`), in the order the node lists them.
fn blocking_taints(node: &serde_json::Value) -> Vec<String> {
    node.pointer("/spec/taints")
        .and_then(|t| t.as_array())
        .map(|taints| {
            taints
                .iter()
                .filter(|t| {
                    matches!(
                        t.get("effect").and_then(|e| e.as_str()),
                        Some("NoSchedule" | "NoExecute")
                    )
                })
                .filter_map(|t| t.get("key").and_then(|k| k.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Whether a node can take new pods: not cordoned, and reporting `Ready`.
/// A node with no conditions at all (hand-built input) counts as ready.
fn node_is_schedulable(node: &serde_json::Value) -> bool {
    if node
        .pointer("/spec/unschedulable")
        .and_then(|u| u.as_bool())
        == Some(true)
    {
        return false;
    }
    match node
        .pointer("/status/conditions")
        .and_then(|c| c.as_array())
    {
        None => true,
        Some(conditions) => conditions
            .iter()
            .find(|c| c.get("type").and_then(|t| t.as_str()) == Some("Ready"))
            .is_none_or(|c| c.get("status").and_then(|s| s.as_str()) == Some("True")),
    }
}

/// A GPU model from a product label, as llmfit's GPU tables spell it:
/// `NVIDIA-B200` becomes `NVIDIA B200`, `Tesla-T4-SHARED` becomes `Tesla T4`,
/// `H100-80GB-HBM3` becomes `NVIDIA H100 80GB HBM3`. A missing label gives
/// the bare vendor name with `GPU`.
fn gpu_name(label: Option<&str>, vendor: &GpuVendor) -> String {
    let cleaned = label
        .unwrap_or("")
        .replace(['-', '_'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    // GPU Feature Discovery appends this when time-slicing or MPS is on.
    let cleaned = cleaned
        .strip_suffix(" SHARED")
        .unwrap_or(&cleaned)
        .to_string();
    if cleaned.is_empty() {
        return format!("{} GPU", vendor.vendor_prefix);
    }
    let lower = cleaned.to_lowercase();
    if vendor.vendor_words.iter().any(|w| lower.contains(w)) {
        cleaned
    } else {
        format!("{} {}", vendor.vendor_prefix, cleaned)
    }
}

/// Allocatable resources NVIDIA's device plugin names after a MIG profile
/// under the `mixed` strategy, e.g. `nvidia.com/mig-3g.20gb`.
const NVIDIA_MIG_RESOURCE_PREFIX: &str = "nvidia.com/mig-";

/// Why a node's `nvidia.com/gpu` devices are not whole GPUs, from the labels
/// GPU Feature Discovery sets; `None` when they are whole.
///
/// llmfit plans whole GPUs. Under MIG's `single` strategy every
/// `nvidia.com/gpu` is one slice (and a process can use only one slice, so
/// no TP group can be built from them). Under time-slicing or MPS the
/// resource count is physical GPUs times replicas, and a replica has no
/// memory of its own. Either way the count is not a number of GPUs.
///
/// MIG is read from the product label, which describes the devices the
/// plugin advertises, and not from the `nvidia.com/mig.*` labels:
/// - `mig.strategy` is the configured strategy. It reads `single` on every
///   node of a cluster with MIG switched off.
/// - `mig.config` is the layout asked of the MIG manager. Its names come
///   from a ConfigMap the operator can rewrite (`all-disabled` is only the
///   default), it can be pending or failed, and it is absent when MIG was
///   set up without the manager.
fn nvidia_partitioning(label: &dyn Fn(&str) -> Option<String>) -> Option<Partitioning> {
    let product = label("nvidia.com/gpu.product").unwrap_or_default();
    let upper = product.to_ascii_uppercase();
    if let Some(at) = upper.rfind("-MIG-") {
        // `A100-SXM4-40GB-MIG-1g.5gb`: the profile follows the marker. A
        // product that merely has a `MIG` segment in its name is not sliced.
        let tail_start = at + "-MIG-".len();
        let raw_tail = &product[tail_start..];
        let upper_tail = &upper[tail_start..];
        let profile = &raw_tail[..upper_tail.trim_end_matches("-SHARED").len()];
        if is_mig_profile(profile) {
            return Some(Partitioning::Mig(profile.to_string()));
        }
    }
    let strategy = label("nvidia.com/gpu.sharing-strategy")
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty() && s != "none");
    let replicas = label("nvidia.com/gpu.replicas")
        .and_then(|r| r.trim().parse::<u32>().ok())
        .filter(|r| *r > 1);
    if strategy.is_none() && replicas.is_none() && !upper.ends_with("-SHARED") {
        return None;
    }
    let how = strategy.unwrap_or_else(|| "shared".to_string());
    Some(Partitioning::Shared(match replicas {
        Some(n) => format!("{how}, {n} replicas per GPU"),
        None => how,
    }))
}

/// Whether `text` is a MIG profile name: GPU slices and memory, optionally
/// led by compute slices and followed by attributes (`1g.5gb`, `3g.20gb`,
/// `1c.3g.20gb`, `1g.5gb+me`, `1g.24gb.gfx`).
fn is_mig_profile(text: &str) -> bool {
    let lower = text.to_lowercase();
    let name = lower.split('+').next().unwrap_or("");
    // NVIDIA's device plugin replaces '+' with '.' in GPU Feature Discovery
    // labels and keeps '-me' intact. Only strip known label suffixes.
    let name = [".me", ".me.all", ".gfx", "-me"]
        .into_iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    let number_then = |part: &str, unit: &str| {
        part.strip_suffix(unit)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let parts: Vec<&str> = name.split('.').collect();
    match parts.as_slice() {
        [gpu, memory] => number_then(gpu, "g") && number_then(memory, "gb"),
        [compute, gpu, memory] => {
            number_then(compute, "c") && number_then(gpu, "g") && number_then(memory, "gb")
        }
        _ => false,
    }
}

/// How a node's GPUs are divided up when they are not handed out whole.
#[derive(Debug, PartialEq)]
enum Partitioning {
    /// MIG slices of this profile (`1g.5gb`).
    Mig(String),
    /// Time-slicing or MPS, described for the note.
    Shared(String),
}

/// MIG devices a node advertises under their own resource names (the `mixed`
/// strategy), as `2 × mig-3g.20gb` items in name order.
fn mig_resources(allocatable: Option<&serde_json::Value>) -> Vec<String> {
    let Some(map) = allocatable.and_then(|a| a.as_object()) else {
        return Vec::new();
    };
    let mut found: Vec<String> = map
        .iter()
        .filter_map(|(key, value)| {
            let profile = key.strip_prefix(NVIDIA_MIG_RESOURCE_PREFIX)?;
            let count = device_count(Some(value));
            (count > 0).then(|| format!("{count} × mig-{profile}"))
        })
        .collect();
    found.sort();
    found
}

/// Per-GPU memory in GB from a memory label, or 0.0 when it is missing or
/// unreadable. A bare number is in the vendor's unit (`183359` MiB for
/// NVIDIA); a suffixed one (`192G`, `192Gi`) is read as that many GB, the
/// way the AMD labeller writes it.
fn gpu_vram_gb(label: Option<&str>, vendor: &GpuVendor) -> f64 {
    let Some(raw) = label.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0.0;
    };
    let digits_end = raw
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(raw.len());
    let Ok(value) = raw[..digits_end].parse::<f64>() else {
        return 0.0;
    };
    let gb = match raw[digits_end..].trim().to_lowercase().as_str() {
        "" => match vendor.memory_unit {
            MemoryUnit::Mib => value / 1024.0,
            MemoryUnit::Gib => value,
        },
        "m" | "mi" | "mb" | "mib" => value / 1024.0,
        "g" | "gi" | "gb" | "gib" => value,
        _ => 0.0,
    };
    if gb.is_finite() && gb > 0.0 { gb } else { 0.0 }
}

/// Build a cluster config from `kubectl get nodes -o json` and, for free
/// capacity, `kubectl get pods --all-namespaces -o json`.
///
/// Only nodes that can take a GPU pod are kept: schedulable, `Ready`, and
/// with at least one GPU to give. With `pods`, a node's GPU count is its
/// allocatable GPUs minus those its pods hold; with `None` it is every
/// allocatable GPU. RAM and CPU are the node's capacity either way. Nodes
/// left out are counted in the returned notes.
///
/// `context` names the cluster in the saved config.
pub fn cluster_from_kube(
    nodes: &serde_json::Value,
    pods: Option<&serde_json::Value>,
    context: &str,
) -> Result<KubeDiscovery, String> {
    cluster_from_kube_rerun(nodes, pods, context, "llmfit cluster init --kubernetes")
}

/// [`cluster_from_kube`], with the command the free-GPU snapshot note tells
/// the user to re-run.
fn cluster_from_kube_rerun(
    nodes: &serde_json::Value,
    pods: Option<&serde_json::Value>,
    context: &str,
    rerun: &str,
) -> Result<KubeDiscovery, String> {
    let items = list_items(nodes);
    if items.is_empty() {
        return Err("kubectl returned no nodes".to_string());
    }
    let held = pods.map(gpu_requests_by_node);

    let mut found: Vec<ClusterNode> = Vec::new();
    let mut gpu_node_count = 0usize;
    let mut allocatable_total = 0u32;
    let mut unschedulable: Vec<String> = Vec::new();
    let mut busy: Vec<String> = Vec::new();
    // Nodes left out because their GPUs are not handed out whole, and nodes
    // kept whose MIG devices (beside whole GPUs) are not planned.
    let mut mig_sliced: Vec<String> = Vec::new();
    let mut shared: Vec<String> = Vec::new();
    let mut mig_ignored: Vec<String> = Vec::new();
    // Nodes GPU Feature Discovery labels as holding GPUs that offer none as
    // an extended resource, and nodes kept that carry a blocking taint.
    let mut unadvertised: Vec<String> = Vec::new();
    let mut tainted: Vec<String> = Vec::new();

    for node in items {
        let name = node
            .pointer("/metadata/name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .to_string();
        if name.is_empty() {
            continue;
        }
        let status = |section: &str, key: &str| {
            node.pointer(&format!("/status/{section}"))
                .and_then(|s| s.get(key))
        };
        // What the scheduler can hand out; `capacity` only when a node
        // reports no allocatable figure at all.
        let allocatable_section = node
            .pointer("/status/allocatable")
            .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
            .or_else(|| node.pointer("/status/capacity"));
        let allocatable = |key: &str| allocatable_section.and_then(|s| s.get(key));
        let mig_devices = mig_resources(allocatable_section);
        let Some((vendor, gpus)) = GPU_VENDORS
            .iter()
            .map(|v| (v, device_count(allocatable(v.resource))))
            .find(|(_, n)| *n > 0)
        else {
            // MIG `mixed` with every GPU sliced: no `nvidia.com/gpu` at all.
            if !mig_devices.is_empty() {
                gpu_node_count += 1;
                if node_is_schedulable(node) {
                    mig_sliced.push(format!("{name} ({})", mig_devices.join(", ")));
                } else {
                    unschedulable.push(name);
                }
            } else if GPU_VENDORS.iter().any(|v| {
                node.pointer("/metadata/labels")
                    .and_then(|l| l.get(v.product_label))
                    .is_some()
            }) {
                unadvertised.push(name);
            }
            continue;
        };
        gpu_node_count += 1;
        if !node_is_schedulable(node) {
            unschedulable.push(name);
            continue;
        }
        if vendor.resource == "nvidia.com/gpu" {
            let node_label = |key: &str| {
                node.pointer("/metadata/labels")
                    .and_then(|l| l.get(key))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            };
            match nvidia_partitioning(&node_label) {
                Some(Partitioning::Mig(profile)) => {
                    mig_sliced.push(format!("{name} ({gpus} × {profile})"));
                    continue;
                }
                Some(Partitioning::Shared(how)) => {
                    shared.push(format!("{name} ({how})"));
                    continue;
                }
                None => {}
            }
        }
        if !mig_devices.is_empty() {
            mig_ignored.push(format!("{name} ({})", mig_devices.join(", ")));
        }
        allocatable_total += gpus;
        let in_use = held
            .as_ref()
            .and_then(|h| h.get(&name))
            .and_then(|r| r.get(vendor.resource))
            .copied()
            .unwrap_or(0);
        let free = gpus.saturating_sub(in_use);
        if free == 0 {
            busy.push(name);
            continue;
        }

        let taints = blocking_taints(node);
        if !taints.is_empty() {
            tainted.push(format!("{name} ({})", taints.join(", ")));
        }

        let label = |key: &str| {
            node.pointer("/metadata/labels")
                .and_then(|l| l.get(key))
                .and_then(|v| v.as_str())
        };
        let ip = node
            .pointer("/status/addresses")
            .and_then(|a| a.as_array())
            .and_then(|addresses| {
                addresses
                    .iter()
                    .find(|a| a.get("type").and_then(|t| t.as_str()) == Some("InternalIP"))
            })
            .and_then(|a| a.get("address"))
            .and_then(|a| a.as_str())
            .filter(|a| !a.is_empty())
            .unwrap_or(&name)
            .to_string();
        let total_ram_gb = status("capacity", "memory")
            .and_then(quantity_value)
            .map_or(0.0, |bytes| bytes / (1024.0 * 1024.0 * 1024.0));
        let cpu_cores = status("capacity", "cpu")
            .and_then(quantity_value)
            .map_or(0, |c| c.floor() as usize);

        found.push(ClusterNode {
            hostname: name,
            ip,
            gpu_name: gpu_name(label(vendor.product_label), vendor),
            gpu_vram_gb: gpu_vram_gb(label(vendor.memory_label), vendor),
            total_ram_gb,
            cpu_cores,
            gpu_count: free,
            allocatable_gpu_count: Some(gpus),
            unified_memory: false,
            // Kubernetes has no head node: any node can hold any shard.
            is_head: false,
            backend: Some(vendor.backend),
        });
    }

    let not_whole = mig_sliced.len() + shared.len();
    // Said in both errors below as well as in the notes: a cluster whose
    // GPUs are all handed out through DRA has nothing else to report.
    let unadvertised_detail = if unadvertised.is_empty() {
        String::new()
    } else {
        format!(
            "{} {} a GPU model label but no GPU offered as an extended resource ({}); the GPUs may be handed out through DRA claims, which llmfit does not read, or the device plugin is not running",
            crate::cluster::nodes_label(unadvertised.len()),
            if unadvertised.len() == 1 {
                "has"
            } else {
                "have"
            },
            unadvertised.join(", ")
        )
    };
    if gpu_node_count == 0 {
        let resources = GPU_VENDORS
            .iter()
            .map(|v| v.resource)
            .collect::<Vec<_>>()
            .join(" or ");
        return Err(if unadvertised.is_empty() {
            format!(
                "no node advertises GPUs ({resources}); check that the GPU operator's device plugin is running, or widen --selector"
            )
        } else {
            format!(
                "no node advertises GPUs ({resources}): {unadvertised_detail}; a hand-written cluster.toml can describe these nodes"
            )
        });
    }
    if found.is_empty() {
        let waiting = match pods.map(unbound_gpu_demand) {
            Some((waiting, gpus)) if waiting > 0 => format!(
                ", and {waiting} pending {} already waiting for {gpus} {}",
                if waiting == 1 { "pod is" } else { "pods are" },
                if gpus == 1 { "GPU" } else { "GPUs" },
            ),
            _ => String::new(),
        };
        return Err(format!(
            "no GPU node has a GPU to give: {} fully allocated, {} cordoned or not Ready{waiting}{}{}{}",
            busy.len(),
            unschedulable.len(),
            if unadvertised.is_empty() {
                String::new()
            } else {
                format!("; {unadvertised_detail}")
            },
            if not_whole > 0 {
                format!(
                    ", {not_whole} with GPUs split by MIG, time-slicing or MPS (llmfit plans whole GPUs only: {})",
                    mig_sliced
                        .iter()
                        .chain(&shared)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                String::new()
            },
            if pods.is_some() && !busy.is_empty() {
                "; pass --total-capacity to size against the hardware instead of what is free"
            } else {
                ""
            }
        ));
    }
    found.sort_by(|a, b| a.hostname.cmp(&b.hostname));

    let free_total: u32 = found.iter().map(|n| n.gpu_count).sum();
    let mut notes = Vec::new();
    if pods.is_some() {
        notes.push(format!(
            "{} of {} allocatable GPUs are free on {}; the saved config is a snapshot of this moment, so re-run `{}` before relying on it later",
            free_total,
            allocatable_total,
            crate::cluster::nodes_label(found.len()),
            rerun,
        ));
    }
    if !busy.is_empty() {
        notes.push(format!(
            "Left out {} with every GPU allocated: {}",
            crate::cluster::nodes_label(busy.len()),
            busy.join(", ")
        ));
    }
    if !unschedulable.is_empty() {
        notes.push(format!(
            "Left out {} that are cordoned or not Ready: {}",
            crate::cluster::nodes_label(unschedulable.len()),
            unschedulable.join(", ")
        ));
    }
    if !mig_sliced.is_empty() {
        notes.push(format!(
            "Left out {} whose GPUs are MIG slices; llmfit plans whole GPUs only: {}",
            crate::cluster::nodes_label(mig_sliced.len()),
            mig_sliced.join(", ")
        ));
    }
    if !shared.is_empty() {
        notes.push(format!(
            "Left out {} whose GPUs are shared by time-slicing or MPS, so the GPU count is replicas and no pod has a GPU's memory to itself: {}",
            crate::cluster::nodes_label(shared.len()),
            shared.join(", ")
        ));
    }
    if !mig_ignored.is_empty() {
        notes.push(format!(
            "Ignored the MIG devices on {}; only its whole GPUs are planned: {}",
            crate::cluster::nodes_label(mig_ignored.len()),
            mig_ignored.join(", ")
        ));
    }
    if !unadvertised.is_empty() {
        notes.push(format!(
            "Left out {} with a GPU model label but no GPU offered as an extended resource; the GPUs may be handed out through DRA claims, which llmfit does not read, or the device plugin is not running: {}",
            crate::cluster::nodes_label(unadvertised.len()),
            unadvertised.join(", ")
        ));
    }
    if !tainted.is_empty() {
        notes.push(format!(
            "Kept {} with a NoSchedule or NoExecute taint; only pods that tolerate the taint can use their GPUs: {}",
            crate::cluster::nodes_label(tainted.len()),
            tainted.join(", ")
        ));
    }
    if let Some((waiting, gpus)) = pods.map(unbound_gpu_demand)
        && waiting > 0
    {
        notes.push(format!(
            "{waiting} pending {} not yet placed on a node {} for {gpus} {}; the scheduler will give them GPUs counted as free here, or the next that come free",
            if waiting == 1 { "pod" } else { "pods" },
            if waiting == 1 { "asks" } else { "ask" },
            if gpus == 1 { "GPU" } else { "GPUs" },
        ));
    }
    let counts: Vec<u32> = found.iter().map(|n| n.gpu_count).collect();
    if counts.iter().any(|c| c != &counts[0]) {
        notes.push(format!(
            "Nodes have different numbers of {} GPUs ({}); pipeline layouts are sized by the node with the fewest",
            if pods.is_some() { "free" } else { "allocatable" },
            counts
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("/")
        ));
    }

    let head_ip = found[0].ip.clone();
    Ok(KubeDiscovery {
        cluster: ClusterConfig {
            version: CLUSTER_CONFIG_VERSION,
            name: format!(
                "{}{} ({})",
                crate::cluster::KUBERNETES_NAME_PREFIX,
                context,
                if pods.is_some() {
                    "free GPUs at init"
                } else {
                    "total capacity"
                }
            ),
            nodes: found,
            head_ip,
            ray_port: 8265,
        },
        notes,
    })
}

/// The kubectl arguments that select the cluster, before the verb.
fn base_args(opts: &KubeOptions) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(path) = &opts.kubeconfig {
        args.push("--kubeconfig".to_string());
        args.push(path.display().to_string());
    }
    if let Some(context) = &opts.context {
        args.push("--context".to_string());
        args.push(context.clone());
    }
    args
}

/// The quoting a suggested command needs, by the shell that will read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShellStyle {
    /// sh, bash, zsh, fish: single quotes.
    Posix,
    /// Command Prompt and PowerShell: double quotes, which both accept.
    /// Command Prompt passes single quotes through as part of the argument.
    Windows,
}

impl ShellStyle {
    /// The style of the platform llmfit was built for.
    fn native() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::Posix
        }
    }
}

/// One argument as a shell of `style` would need it typed.
fn shell_word(arg: &str, style: ShellStyle) -> String {
    // A backslash is a path separator on Windows and an escape in POSIX
    // shells. `,` and `@` are operators in PowerShell.
    let safe = match style {
        ShellStyle::Posix => "-_./=:,@+~",
        ShellStyle::Windows => "-_./\\=:+~",
    };
    let plain = !arg.is_empty()
        && arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || safe.contains(c));
    if plain {
        return arg.to_string();
    }
    match style {
        ShellStyle::Posix => format!("'{}'", arg.replace('\'', "'\\''")),
        ShellStyle::Windows => windows_quoted(arg),
    }
}

/// `arg` in double quotes, as the Windows argument parser reads them: a
/// backslash is literal unless it comes before a double quote, so only the
/// backslashes before an inner quote or the closing quote are doubled.
fn windows_quoted(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0;
    for c in arg.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                out.push_str(&"\\".repeat(backslashes + 1));
                backslashes = 0;
            }
            _ => backslashes = 0,
        }
        out.push(c);
    }
    out.push_str(&"\\".repeat(backslashes));
    out.push('"');
    out
}

/// The `llmfit cluster init` command that repeats this discovery: the
/// kubeconfig, context and selector in `opts`, or `--kubernetes` when
/// kubectl's own kubeconfig lookup was used. Quoted for this platform's shell.
fn init_command(opts: &KubeOptions) -> String {
    init_command_for(opts, ShellStyle::native())
}

/// [`init_command`] quoted for a shell of `style`.
fn init_command_for(opts: &KubeOptions, style: ShellStyle) -> String {
    let mut words = vec!["llmfit cluster init".to_string()];
    match &opts.kubeconfig {
        Some(path) => {
            words.push("--kubeconfig".to_string());
            words.push(shell_word(&path.display().to_string(), style));
        }
        None => words.push("--kubernetes".to_string()),
    }
    if let Some(context) = &opts.context {
        words.push("--context".to_string());
        words.push(shell_word(context, style));
    }
    if let Some(selector) = opts.selector.as_deref().filter(|s| !s.trim().is_empty()) {
        words.push("-l".to_string());
        words.push(shell_word(selector, style));
    }
    if opts.total_capacity {
        words.push("--total-capacity".to_string());
    }
    words.join(" ")
}

/// The arguments for the node listing.
fn node_args(opts: &KubeOptions) -> Vec<String> {
    let mut args = base_args(opts);
    args.extend(["get", "nodes", "-o", "json"].map(String::from));
    if let Some(selector) = opts.selector.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("-l".to_string());
        args.push(selector.to_string());
    }
    args
}

/// The arguments for the pod listing: every namespace, finished pods left
/// out server-side.
fn pod_args(opts: &KubeOptions) -> Vec<String> {
    let mut args = base_args(opts);
    args.extend(
        [
            "get",
            "pods",
            "--all-namespaces",
            "-o",
            "json",
            "--field-selector=status.phase!=Succeeded,status.phase!=Failed",
        ]
        .map(String::from),
    );
    args
}

fn kubectl_binary() -> String {
    std::env::var(KUBECTL_ENV)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "kubectl".to_string())
}

/// How long kubectl may run before what it writes to stderr is shown as it
/// arrives. A failing call ends well inside this and reports its message in
/// the error; a call still running may be waiting for the user.
const KUBECTL_QUIET: std::time::Duration = std::time::Duration::from_secs(3);

/// Run kubectl and return its stdout. Errors carry kubectl's own message.
fn run_kubectl(binary: &str, args: &[String]) -> Result<String, String> {
    run_kubectl_showing(binary, args, KUBECTL_QUIET, Box::new(std::io::stderr()))
}

/// [`run_kubectl`] with the quiet period and the place prompts go.
///
/// kubectl keeps the terminal's stdin, and once it has run for `quiet` its
/// stderr is copied to `prompts` as it arrives. A sign-in that needs the
/// user (an exec plugin printing a device code, say) is then visible, where
/// capturing everything until exit would leave llmfit silent and stuck.
fn run_kubectl_showing(
    binary: &str,
    args: &[String],
    quiet: std::time::Duration,
    prompts: Box<dyn std::io::Write + Send>,
) -> Result<String, String> {
    use std::io::Read;
    use std::process::Stdio;
    use std::sync::{Arc, Mutex};

    let mut child = Command::new(binary)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!(
                    "`{binary}` was not found on PATH; install kubectl, or set {KUBECTL_ENV} to the binary to use"
                )
            } else {
                format!("could not run `{binary}`: {e}")
            }
        })?;
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let mut stderr = child.stderr.take().expect("stderr is piped");

    let stdout_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    // Everything kubectl wrote to stderr, whether to show it live, and where.
    struct Stderr {
        captured: Vec<u8>,
        live: bool,
        prompts: Box<dyn std::io::Write + Send>,
    }
    let shared = Arc::new(Mutex::new(Stderr {
        captured: Vec::new(),
        live: false,
        prompts,
    }));
    let stderr_reader = {
        let shared = Arc::clone(&shared);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut state = shared.lock().unwrap_or_else(|e| e.into_inner());
                        state.captured.extend_from_slice(&chunk[..n]);
                        if state.live {
                            let _ = state.prompts.write_all(&chunk[..n]);
                            let _ = state.prompts.flush();
                        }
                    }
                }
            }
        })
    };

    let started = std::time::Instant::now();
    let mut live = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if !live && started.elapsed() >= quiet {
                    live = true;
                    let mut state = shared.lock().unwrap_or_else(|e| e.into_inner());
                    state.live = true;
                    let so_far = state.captured.clone();
                    let _ = state.prompts.write_all(&so_far);
                    let _ = state.prompts.flush();
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(e) => return Err(format!("could not wait for `{binary}`: {e}")),
        }
    };
    let stdout = stdout_reader.join().unwrap_or_default();
    let _ = stderr_reader.join();
    let stderr = std::mem::take(&mut shared.lock().unwrap_or_else(|e| e.into_inner()).captured);

    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr);
        let reason = stderr.trim();
        return Err(format!(
            "`{} {}` failed: {}",
            binary,
            args.join(" "),
            if reason.is_empty() {
                format!("exit status {}", status)
            } else {
                reason.to_string()
            }
        ));
    }
    String::from_utf8(stdout).map_err(|_| format!("`{binary}` printed non-UTF-8 output"))
}

fn kubectl_json(binary: &str, args: &[String]) -> Result<serde_json::Value, String> {
    let stdout = run_kubectl(binary, args)?;
    serde_json::from_str(&stdout)
        .map_err(|e| format!("`{} {}` did not print JSON: {}", binary, args.join(" "), e))
}

/// Discover a cluster by running kubectl against the kubeconfig in `opts`.
pub fn discover(opts: &KubeOptions) -> Result<KubeDiscovery, String> {
    let binary = kubectl_binary();
    let nodes = kubectl_json(&binary, &node_args(opts))?;
    let pods = if opts.total_capacity {
        None
    } else {
        Some(kubectl_json(&binary, &pod_args(opts)).map_err(|e| {
            format!(
                "{e}\nFree GPUs are worked out from the pods on each node, which needs permission to list pods in every namespace. \
                 Pass --total-capacity to size against the hardware instead."
            )
        })?)
    };
    let context = match &opts.context {
        Some(context) => context.clone(),
        None => {
            let mut args = base_args(opts);
            args.extend(["config", "current-context"].map(String::from));
            run_kubectl(&binary, &args)
                .map(|s| s.trim().to_string())
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "default".to_string())
        }
    };
    cluster_from_kube_rerun(&nodes, pods.as_ref(), &context, &init_command(opts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The snapshot note names the flags the discovery was run with, not a
    /// fixed `--kubeconfig` (#1365).
    #[test]
    fn init_command_repeats_the_flags_used() {
        assert_eq!(
            init_command(&KubeOptions::default()),
            "llmfit cluster init --kubernetes"
        );
        assert_eq!(
            init_command(&KubeOptions {
                context: Some("prod".to_string()),
                selector: Some("nvidia.com/gpu.product=NVIDIA-B200".to_string()),
                ..Default::default()
            }),
            "llmfit cluster init --kubernetes --context prod -l nvidia.com/gpu.product=NVIDIA-B200"
        );
        assert_eq!(
            init_command_for(
                &KubeOptions {
                    kubeconfig: Some(PathBuf::from("/home/me/my kube/config")),
                    selector: Some("pool in (a, b)".to_string()),
                    total_capacity: true,
                    ..Default::default()
                },
                ShellStyle::Posix
            ),
            "llmfit cluster init --kubeconfig '/home/me/my kube/config' -l 'pool in (a, b)' --total-capacity"
        );

        let nodes = list(vec![b200_node("b200-1", "10.0.0.1")]);
        let pods = list(vec![]);
        let note = |rerun: &str| {
            cluster_from_kube_rerun(&nodes, Some(&pods), "ctx", rerun)
                .unwrap()
                .notes
                .remove(0)
        };
        assert!(
            note("llmfit cluster init --kubernetes --context prod")
                .ends_with("re-run `llmfit cluster init --kubernetes --context prod` before relying on it later")
        );
        let default_note = cluster_from_kube(&nodes, Some(&pods), "ctx")
            .unwrap()
            .notes
            .remove(0);
        assert!(!default_note.contains("--kubeconfig"), "{default_note}");
    }

    /// Command Prompt passes single quotes through to kubectl, so a Windows
    /// command is quoted with double quotes, and only when it has to be.
    #[test]
    fn init_command_quotes_for_windows_shells() {
        let windows = |kubeconfig: &str, selector: Option<&str>| {
            init_command_for(
                &KubeOptions {
                    kubeconfig: Some(PathBuf::from(kubeconfig)),
                    selector: selector.map(str::to_string),
                    ..Default::default()
                },
                ShellStyle::Windows,
            )
        };
        assert_eq!(
            windows(r"C:\Users\me\.kube\config", None),
            r"llmfit cluster init --kubeconfig C:\Users\me\.kube\config"
        );
        assert_eq!(
            windows(r"C:\Users\Jane Doe\.kube\config", Some("pool in (a, b)")),
            r#"llmfit cluster init --kubeconfig "C:\Users\Jane Doe\.kube\config" -l "pool in (a, b)""#
        );
        // PowerShell reads a bare comma as its array operator.
        assert_eq!(
            windows(r"C:\kube\config", Some("pool=a,tier=gpu")),
            r#"llmfit cluster init --kubeconfig C:\kube\config -l "pool=a,tier=gpu""#
        );

        assert_eq!(
            shell_word(r"C:\my dir\", ShellStyle::Windows),
            r#""C:\my dir\\""#
        );
        assert_eq!(shell_word(r#"a "b""#, ShellStyle::Windows), r#""a \"b\"""#);
        assert_eq!(shell_word("", ShellStyle::Windows), r#""""#);
        // A POSIX shell would drop an unquoted backslash.
        assert_eq!(shell_word(r"a\b", ShellStyle::Posix), r"'a\b'");
        assert_eq!(shell_word("it's", ShellStyle::Posix), r"'it'\''s'");
    }

    /// An NVIDIA GPU node as GPU Feature Discovery labels it.
    fn b200_node(name: &str, ip: &str) -> serde_json::Value {
        json!({
            "metadata": {
                "name": name,
                "labels": {
                    "nvidia.com/gpu.product": "NVIDIA-B200",
                    "nvidia.com/gpu.memory": "183359",
                    "nvidia.com/gpu.count": "8"
                }
            },
            "spec": {},
            "status": {
                "capacity": {"cpu": "224", "memory": "2113411232Ki", "nvidia.com/gpu": "8"},
                "allocatable": {"cpu": "223500m", "memory": "2103411232Ki", "nvidia.com/gpu": "8"},
                "addresses": [
                    {"type": "Hostname", "address": name},
                    {"type": "InternalIP", "address": ip}
                ],
                "conditions": [{"type": "Ready", "status": "True"}]
            }
        })
    }

    fn cpu_node(name: &str) -> serde_json::Value {
        json!({
            "metadata": {"name": name, "labels": {}},
            "status": {
                "capacity": {"cpu": "32", "memory": "131072Mi"},
                "allocatable": {"cpu": "32", "memory": "131072Mi"},
                "conditions": [{"type": "Ready", "status": "True"}]
            }
        })
    }

    fn gpu_pod(node: &str, phase: &str, gpus: u32) -> serde_json::Value {
        json!({
            "metadata": {"name": format!("pod-on-{node}"), "namespace": "serving"},
            "spec": {
                "nodeName": node,
                "containers": [{"name": "vllm", "resources": {
                    "requests": {"nvidia.com/gpu": gpus.to_string()},
                    "limits": {"nvidia.com/gpu": gpus.to_string()}
                }}]
            },
            "status": {"phase": phase}
        })
    }

    fn list(items: Vec<serde_json::Value>) -> serde_json::Value {
        json!({"apiVersion": "v1", "kind": "List", "items": items})
    }

    #[test]
    fn quantities_parse_binary_decimal_and_milli() {
        assert_eq!(parse_quantity("8"), Some(8.0));
        assert_eq!(parse_quantity("1500m"), Some(1.5));
        assert_eq!(parse_quantity("2Ki"), Some(2048.0));
        assert_eq!(
            parse_quantity("1.5Gi"),
            Some(1.5 * 1024.0 * 1024.0 * 1024.0)
        );
        assert_eq!(parse_quantity("2G"), Some(2e9));
        assert_eq!(parse_quantity("1e3"), Some(1000.0));
        assert_eq!(parse_quantity("3k"), Some(3000.0));
        assert_eq!(parse_quantity(""), None);
        assert_eq!(parse_quantity("lots"), None);
        assert_eq!(parse_quantity("-4"), None);
    }

    #[test]
    fn eight_b200_nodes_are_read_from_gfd_labels() {
        let nodes = list(
            (1..=8)
                .map(|i| b200_node(&format!("b200-{i}"), &format!("10.0.0.{i}")))
                .chain([cpu_node("control-plane-1")])
                .collect(),
        );
        let found = cluster_from_kube(&nodes, Some(&list(vec![])), "nscale-test").unwrap();
        let cluster = &found.cluster;
        assert_eq!(cluster.nodes.len(), 8, "the CPU-only node holds no shard");
        assert_eq!(cluster.total_gpu_count(), 64);
        let first = &cluster.nodes[0];
        assert_eq!(first.hostname, "b200-1");
        assert_eq!(first.ip, "10.0.0.1");
        assert_eq!(first.gpu_name, "NVIDIA B200");
        assert!((first.gpu_vram_gb - 183359.0 / 1024.0).abs() < 1e-9);
        assert_eq!(first.gpu_count, 8);
        assert_eq!(first.allocatable_gpu_count, Some(8));
        assert_eq!(first.cpu_cores, 224, "capacity, not allocatable");
        assert!((first.total_ram_gb - 2113411232.0 / (1024.0 * 1024.0)).abs() < 1e-6);
        assert_eq!(first.backend, Some(GpuBackend::Cuda));
        assert!(!first.is_head);
        assert_eq!(cluster.name, "kubernetes:nscale-test (free GPUs at init)");
        assert!(cluster.zero_vram_gpu_nodes().is_empty());
        assert!(cluster.unset_backend_gpu_nodes().is_empty());
        assert!(found.notes[0].starts_with("64 of 64 allocatable GPUs are free on 8 nodes"));
        // The saved file must load again.
        let toml = toml::to_string_pretty(cluster).unwrap();
        assert_eq!(ClusterConfig::from_toml(&toml).unwrap().nodes.len(), 8);
    }

    #[test]
    fn gpus_held_by_running_pods_are_not_free() {
        let nodes = list(vec![
            b200_node("b200-1", "10.0.0.1"),
            b200_node("b200-2", "10.0.0.2"),
            b200_node("b200-3", "10.0.0.3"),
        ]);
        let pods = list(vec![
            gpu_pod("b200-1", "Running", 6),
            // Bound but still starting: it already holds its GPUs.
            gpu_pod("b200-1", "Pending", 1),
            // Finished pods hold nothing.
            gpu_pod("b200-2", "Succeeded", 8),
            gpu_pod("b200-2", "Failed", 8),
            gpu_pod("b200-3", "Running", 8),
        ]);
        let found = cluster_from_kube(&nodes, Some(&pods), "ctx").unwrap();
        let free: Vec<(&str, u32)> = found
            .cluster
            .nodes
            .iter()
            .map(|n| (n.hostname.as_str(), n.gpu_count))
            .collect();
        assert_eq!(free, vec![("b200-1", 1), ("b200-2", 8)]);
        // Free, not allocatable: a GPU grid can tell "free" from "held by
        // someone else" from this gap.
        assert_eq!(found.cluster.nodes[0].allocatable_gpu_count, Some(8));
        assert_eq!(found.cluster.nodes[1].allocatable_gpu_count, Some(8));
        assert!(found.notes[0].starts_with("9 of 24 allocatable GPUs are free on 2 nodes"));
        assert!(
            found
                .notes
                .iter()
                .any(|n| n.contains("every GPU allocated: b200-3"))
        );
        assert!(found.notes.iter().any(|n| n.contains("(1/8)")));
    }

    #[test]
    fn total_capacity_ignores_pods() {
        let nodes = list(vec![b200_node("b200-1", "10.0.0.1")]);
        let found = cluster_from_kube(&nodes, None, "ctx").unwrap();
        assert_eq!(found.cluster.nodes[0].gpu_count, 8);
        assert_eq!(found.cluster.name, "kubernetes:ctx (total capacity)");
        assert!(found.notes.is_empty());
    }

    #[test]
    fn init_containers_count_by_their_peak_and_unbound_pods_hold_nothing() {
        let nodes = list(vec![b200_node("b200-1", "10.0.0.1")]);
        let pods = list(vec![
            json!({
                "spec": {
                    "nodeName": "b200-1",
                    "initContainers": [
                        {"resources": {"limits": {"nvidia.com/gpu": "4"}}},
                        {"restartPolicy": "Always", "resources": {"limits": {"nvidia.com/gpu": "1"}}}
                    ],
                    "containers": [
                        {"resources": {"limits": {"nvidia.com/gpu": "1"}}},
                        {"resources": {}}
                    ]
                },
                "status": {"phase": "Running"}
            }),
            json!({
                "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "8"}}}]},
                "status": {"phase": "Pending"}
            }),
        ]);
        let found = cluster_from_kube(&nodes, Some(&pods), "ctx").unwrap();
        // max(1 app + 1 sidecar, 4 init) = 4 held, so 4 free.
        assert_eq!(found.cluster.nodes[0].gpu_count, 4);
    }

    #[test]
    fn pending_gpu_pods_tainted_nodes_and_unadvertised_gpus_are_noted() {
        let mut tainted = b200_node("b200-2", "10.0.0.2");
        tainted["spec"]["taints"] = json!([
            {"key": "dedicated", "value": "ea", "effect": "NoSchedule"},
            {"key": "soft", "effect": "PreferNoSchedule"}
        ]);
        // Labelled by GPU Feature Discovery, but no `nvidia.com/gpu` resource:
        // a DRA driver hands the GPUs out, or the device plugin is down.
        let mut dra = b200_node("b200-3", "10.0.0.3");
        for section in ["capacity", "allocatable"] {
            dra["status"][section]
                .as_object_mut()
                .expect("status section")
                .remove("nvidia.com/gpu");
        }
        let nodes = list(vec![
            b200_node("b200-1", "10.0.0.1"),
            tainted,
            dra,
            cpu_node("cpu-1"),
        ]);
        let mut pending = gpu_pod("", "Pending", 8);
        pending["spec"]
            .as_object_mut()
            .expect("pod spec")
            .remove("nodeName");
        let pods = list(vec![gpu_pod("b200-1", "Running", 2), pending]);

        let found = cluster_from_kube(&nodes, Some(&pods), "ctx").unwrap();
        let hosts: Vec<&str> = found
            .cluster
            .nodes
            .iter()
            .map(|n| n.hostname.as_str())
            .collect();
        // The tainted node stays in the plan, with a note; the pending pod
        // holds nothing.
        assert_eq!(hosts, ["b200-1", "b200-2"]);
        assert_eq!(found.cluster.nodes[0].gpu_count, 6);
        let note = |needle: &str| {
            found
                .notes
                .iter()
                .find(|n| n.contains(needle))
                .unwrap_or_else(|| panic!("no note with {needle:?} in {:?}", found.notes))
        };
        assert!(note("no GPU offered as an extended resource").ends_with(": b200-3"));
        assert!(note("NoSchedule or NoExecute taint").ends_with(": b200-2 (dedicated)"));
        assert!(
            note("not yet placed")
                .starts_with("1 pending pod not yet placed on a node asks for 8 GPUs")
        );

        // None of the three notes on a plain cluster; a CPU-only node is
        // never reported as a GPU node without GPUs.
        let plain = cluster_from_kube(
            &list(vec![b200_node("b200-1", "10.0.0.1"), cpu_node("cpu-1")]),
            Some(&list(vec![gpu_pod("b200-1", "Running", 2)])),
            "ctx",
        )
        .unwrap();
        assert_eq!(plain.notes.len(), 1, "{:?}", plain.notes);

        // A full cluster with a pod already queued says so in its error.
        let mut queued = gpu_pod("", "Pending", 8);
        queued["spec"]
            .as_object_mut()
            .expect("pod spec")
            .remove("nodeName");
        let full = cluster_from_kube(
            &list(vec![b200_node("b200-1", "10.0.0.1")]),
            Some(&list(vec![gpu_pod("b200-1", "Running", 8), queued])),
            "ctx",
        )
        .unwrap_err();
        assert!(
            full.contains("1 fully allocated, 0 cordoned or not Ready, and 1 pending pod is already waiting for 8 GPUs; pass --total-capacity"),
            "{full}"
        );

        // The same detail is in both errors, where there are no notes to
        // carry it: a DRA-only cluster, and DRA nodes beside full ones.
        let dra_node = |name: &str| {
            let mut node = b200_node(name, "10.0.0.9");
            for section in ["capacity", "allocatable"] {
                node["status"][section]
                    .as_object_mut()
                    .expect("status section")
                    .remove("nvidia.com/gpu");
            }
            node
        };
        let dra_only = cluster_from_kube(
            &list(vec![
                dra_node("dra-1"),
                dra_node("dra-2"),
                cpu_node("cpu-1"),
            ]),
            Some(&list(vec![])),
            "ctx",
        )
        .unwrap_err();
        assert!(
            dra_only.starts_with("no node advertises GPUs (nvidia.com/gpu or amd.com/gpu): 2 nodes have a GPU model label but no GPU offered as an extended resource (dra-1, dra-2); the GPUs may be handed out through DRA claims"),
            "{dra_only}"
        );
        assert!(!dra_only.contains("widen --selector"), "{dra_only}");
        let dra_and_full = cluster_from_kube(
            &list(vec![b200_node("b200-1", "10.0.0.1"), dra_node("dra-1")]),
            Some(&list(vec![gpu_pod("b200-1", "Running", 8)])),
            "ctx",
        )
        .unwrap_err();
        assert!(
            dra_and_full.contains("1 fully allocated, 0 cordoned or not Ready; 1 node has a GPU model label but no GPU offered as an extended resource (dra-1); the GPUs may be handed out through DRA claims, which llmfit does not read, or the device plugin is not running; pass --total-capacity"),
            "{dra_and_full}"
        );
        // No GPU label and no GPU resource is still the plain error.
        let cpu_only = cluster_from_kube(&list(vec![cpu_node("cpu-1")]), None, "ctx").unwrap_err();
        assert!(cpu_only.ends_with("or widen --selector"), "{cpu_only}");

        // --total-capacity reads no pods, so it cannot see pending ones.
        let total =
            cluster_from_kube(&list(vec![b200_node("b200-1", "10.0.0.1")]), None, "ctx").unwrap();
        assert!(total.notes.is_empty(), "{:?}", total.notes);
    }

    /// A writer the test can read back after the kubectl call.
    #[cfg(unix)]
    #[derive(Clone, Default)]
    struct Shown(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    #[cfg(unix)]
    impl std::io::Write for Shown {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[cfg(unix)]
    fn script(name: &str, body: &str) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "llmfit-kubectl-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kubectl");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn a_kubectl_that_waits_for_the_user_shows_its_prompt() {
        // An exec plugin prints a device code on stderr and waits.
        let kubectl = script(
            "prompt",
            "echo 'open https://example.test/device and enter code ABCD' >&2\nsleep 1\necho '{}'",
        );
        let shown = Shown::default();
        let out = run_kubectl_showing(
            kubectl.to_str().unwrap(),
            &[],
            std::time::Duration::from_millis(100),
            Box::new(shown.clone()),
        );
        let _ = std::fs::remove_dir_all(kubectl.parent().unwrap());
        assert_eq!(out.as_deref().map(str::trim), Ok("{}"));
        let shown = String::from_utf8(shown.0.lock().unwrap().clone()).unwrap();
        assert!(shown.contains("enter code ABCD"), "{shown:?}");
    }

    #[cfg(unix)]
    #[test]
    fn a_kubectl_that_fails_at_once_reports_its_message_only_in_the_error() {
        let kubectl = script(
            "forbidden",
            "echo 'Error from server (Forbidden)' >&2\nexit 1",
        );
        let shown = Shown::default();
        let out = run_kubectl_showing(
            kubectl.to_str().unwrap(),
            &["get".to_string(), "nodes".to_string()],
            std::time::Duration::from_secs(30),
            Box::new(shown.clone()),
        );
        let _ = std::fs::remove_dir_all(kubectl.parent().unwrap());
        let err = out.unwrap_err();
        assert!(
            err.ends_with("get nodes` failed: Error from server (Forbidden)"),
            "{err}"
        );
        assert!(shown.0.lock().unwrap().is_empty());
    }

    #[test]
    fn an_init_container_runs_beside_the_sidecars_started_before_it() {
        let nodes = list(vec![b200_node("b200-1", "10.0.0.1")]);
        let pods = list(vec![json!({
            "spec": {
                "nodeName": "b200-1",
                "initContainers": [
                    {"restartPolicy": "Always", "resources": {"limits": {"nvidia.com/gpu": "1"}}},
                    {"resources": {"limits": {"nvidia.com/gpu": "4"}}}
                ],
                "containers": [{"resources": {"limits": {"nvidia.com/gpu": "1"}}}]
            },
            "status": {"phase": "Running"}
        })]);
        let found = cluster_from_kube(&nodes, Some(&pods), "ctx").unwrap();
        // max(1 app + 1 sidecar, 1 sidecar + 4 init) = 5 held, so 3 free.
        assert_eq!(found.cluster.nodes[0].gpu_count, 3);
    }

    #[test]
    fn cordoned_and_not_ready_nodes_are_left_out() {
        let mut cordoned = b200_node("b200-2", "10.0.0.2");
        cordoned["spec"]["unschedulable"] = json!(true);
        let mut not_ready = b200_node("b200-3", "10.0.0.3");
        not_ready["status"]["conditions"] = json!([{"type": "Ready", "status": "Unknown"}]);
        let nodes = list(vec![b200_node("b200-1", "10.0.0.1"), cordoned, not_ready]);
        let found = cluster_from_kube(&nodes, None, "ctx").unwrap();
        assert_eq!(found.cluster.nodes.len(), 1);
        assert!(
            found
                .notes
                .iter()
                .any(|n| n.contains("cordoned or not Ready: b200-2, b200-3"))
        );
    }

    #[test]
    fn amd_nodes_use_the_amd_labels_and_rocm() {
        let nodes = list(vec![json!({
            "metadata": {"name": "mi300-1", "labels": {
                "amd.com/gpu.product-name": "AMD_Instinct_MI300X_OAM",
                "amd.com/gpu.vram": "192G"
            }},
            "status": {
                "capacity": {"cpu": "192", "memory": "2Ti", "amd.com/gpu": "8"},
                "allocatable": {"cpu": "192", "memory": "2Ti", "amd.com/gpu": "8"}
            }
        })]);
        let found = cluster_from_kube(&nodes, None, "ctx").unwrap();
        let node = &found.cluster.nodes[0];
        assert_eq!(node.gpu_name, "AMD Instinct MI300X OAM");
        assert_eq!(node.gpu_vram_gb, 192.0);
        assert_eq!(node.backend, Some(GpuBackend::Rocm));
        assert_eq!(node.total_ram_gb, 2048.0);
        // No address reported: the node name stands in.
        assert_eq!(node.ip, "mi300-1");
    }

    #[test]
    fn product_names_are_normalised() {
        let nvidia = &GPU_VENDORS[0];
        assert_eq!(gpu_name(Some("NVIDIA-B200"), nvidia), "NVIDIA B200");
        assert_eq!(gpu_name(Some("Tesla-T4-SHARED"), nvidia), "Tesla T4");
        assert_eq!(
            gpu_name(Some("H100-80GB-HBM3"), nvidia),
            "NVIDIA H100 80GB HBM3"
        );
        assert_eq!(gpu_name(None, nvidia), "NVIDIA GPU");
        assert_eq!(gpu_vram_gb(Some("81559"), nvidia), 81559.0 / 1024.0);
        assert_eq!(gpu_vram_gb(Some("junk"), nvidia), 0.0);
        assert_eq!(gpu_vram_gb(None, nvidia), 0.0);
    }

    #[test]
    fn missing_memory_label_leaves_vram_for_the_user() {
        let mut node = b200_node("b200-1", "10.0.0.1");
        node["metadata"]["labels"] = json!({});
        let found = cluster_from_kube(&list(vec![node]), None, "ctx").unwrap();
        assert_eq!(found.cluster.nodes[0].gpu_name, "NVIDIA GPU");
        assert_eq!(found.cluster.zero_vram_gpu_nodes(), vec![0]);
    }

    /// An A100 node under MIG's `single` strategy: every `nvidia.com/gpu` is
    /// one slice, and GPU Feature Discovery names the profile in the product.
    fn mig_single_node(name: &str) -> serde_json::Value {
        let mut node = b200_node(name, "10.0.1.1");
        node["metadata"]["labels"] = json!({
            "nvidia.com/gpu.product": "A100-SXM4-40GB-MIG-1g.5gb",
            "nvidia.com/gpu.memory": "4864",
            "nvidia.com/gpu.count": "56",
            "nvidia.com/mig.strategy": "single"
        });
        node["status"]["allocatable"]["nvidia.com/gpu"] = json!("56");
        node
    }

    #[test]
    fn mig_slices_are_not_counted_as_gpus() {
        // 56 slices of 5 GB would otherwise plan as 56 GPUs and a TP group
        // across slices, which one process cannot use.
        let nodes = list(vec![
            b200_node("b200-1", "10.0.0.1"),
            mig_single_node("a100-mig"),
        ]);
        let found = cluster_from_kube(&nodes, Some(&list(vec![])), "ctx").unwrap();
        assert_eq!(found.cluster.nodes.len(), 1);
        assert_eq!(found.cluster.total_gpu_count(), 8);
        assert!(
            found.notes[0].starts_with("8 of 8 allocatable GPUs"),
            "slices are not in the total: {:?}",
            found.notes
        );
        assert!(
            found
                .notes
                .iter()
                .any(|n| n.contains("MIG slices") && n.contains("a100-mig (56 × 1g.5gb)")),
            "{:?}",
            found.notes
        );

        // Only MIG nodes: an error that says why, without the
        // --total-capacity hint (it would not help).
        let err =
            cluster_from_kube(&list(vec![mig_single_node("a100-mig")]), None, "ctx").unwrap_err();
        assert!(err.contains("1 with GPUs split by MIG"), "{err}");
        assert!(err.contains("a100-mig (56 × 1g.5gb)"), "{err}");
        let err = cluster_from_kube(
            &list(vec![mig_single_node("a100-mig")]),
            Some(&list(vec![])),
            "ctx",
        )
        .unwrap_err();
        assert!(!err.contains("--total-capacity"), "{err}");
    }

    /// What GPU Feature Discovery puts on a MIG-capable node with MIG off,
    /// as seen on real B200 pools (GPU Operator v26.7.0): the configured
    /// strategy is reported whether or not any GPU is sliced.
    #[test]
    fn mig_capable_nodes_with_mig_disabled_are_planned() {
        let mut node = b200_node("b200-1", "10.0.0.1");
        for (key, value) in [
            ("nvidia.com/gpu.sharing-strategy", "none"),
            ("nvidia.com/gpu.replicas", "1"),
            ("nvidia.com/mig.capable", "true"),
            ("nvidia.com/mig.config", "all-disabled"),
            ("nvidia.com/mig.config.state", "success"),
            ("nvidia.com/mig.strategy", "single"),
            ("nvidia.com/mps.capable", "false"),
        ] {
            node["metadata"]["labels"][key] = json!(value);
        }
        let found = cluster_from_kube(&list(vec![node]), None, "ctx").unwrap();
        assert_eq!(found.cluster.total_gpu_count(), 8);
        assert!(
            !found.notes.iter().any(|n| n.contains("MIG")),
            "{:?}",
            found.notes
        );
    }

    #[test]
    fn only_a_mig_profile_after_the_marker_means_slices() {
        for profile in [
            "1g.5gb",
            "3g.20gb",
            "7g.80gb",
            "1c.3g.20gb",
            "1g.5gb+me",
            "1g.5gb.me",
            "1g.24gb.me.all",
            "1c.2g.48gb.gfx",
            "1g.24gb-me",
            "2G.45GB",
        ] {
            assert!(is_mig_profile(profile), "{profile}");
        }
        for other in [
            "", "80GB", "g.5gb", "1g", "1g.5", "1g.5gb.x", "HBM3", "x.1g.5gb",
        ] {
            assert!(!is_mig_profile(other), "{other}");
        }
        let product = |name: &str| {
            let name = name.to_string();
            nvidia_partitioning(&move |key: &str| {
                (key == "nvidia.com/gpu.product").then(|| name.clone())
            })
        };
        assert_eq!(
            product("A100-SXM4-40GB-MIG-1g.5gb"),
            Some(Partitioning::Mig("1g.5gb".to_string()))
        );
        assert_eq!(
            product("H100-80GB-MIG-1g.10gb-SHARED"),
            Some(Partitioning::Mig("1g.10gb".to_string()))
        );
        assert_eq!(
            product("H100-80GB-MIG-1g.10gb-shared"),
            Some(Partitioning::Mig("1g.10gb".to_string()))
        );
        // Characters whose UTF-8 byte length shrinks (`ﬁ`: 3 -> 2 bytes) or
        // expands (`ΐ`: 2 -> 6 bytes) under full Unicode `to_uppercase()` must
        // neither shift the slice nor panic on out-of-bounds indices.
        assert_eq!(
            product("ﬁ-MIG-1g.5gb"),
            Some(Partitioning::Mig("1g.5gb".to_string()))
        );
        assert_eq!(
            product("ΐΐΐ-MIG-1g.5gb"),
            Some(Partitioning::Mig("1g.5gb".to_string()))
        );
        assert_eq!(
            product("A100-MIG-ﬁ-SHARED"),
            Some(Partitioning::Shared("shared".to_string()))
        );
        assert_eq!(
            product("NVIDIA-RTX-PRO-6000-Blackwell-MIG-1g.24gb.gfx"),
            Some(Partitioning::Mig("1g.24gb.gfx".to_string()))
        );
        // A name with a MIG segment that is not a profile: whole GPUs.
        assert_eq!(product("NVIDIA-X-MIG-EDITION"), None);
        assert_eq!(product("NVIDIA-B200"), None);
    }

    #[test]
    fn mixed_strategy_mig_devices_are_reported_not_planned() {
        // Whole GPUs beside MIG devices: the whole ones are planned.
        let mut both = b200_node("mix-1", "10.0.0.1");
        both["status"]["allocatable"]["nvidia.com/gpu"] = json!("6");
        both["status"]["allocatable"]["nvidia.com/mig-3g.90gb"] = json!("4");
        both["status"]["allocatable"]["nvidia.com/mig-1g.23gb"] = json!("0");
        // Every GPU sliced: the node advertises no `nvidia.com/gpu`.
        let mut sliced = b200_node("mix-2", "10.0.0.2");
        sliced["status"]["capacity"]
            .as_object_mut()
            .unwrap()
            .remove("nvidia.com/gpu");
        sliced["status"]["allocatable"]
            .as_object_mut()
            .unwrap()
            .remove("nvidia.com/gpu");
        sliced["status"]["allocatable"]["nvidia.com/mig-3g.90gb"] = json!("16");

        // When status.allocatable is present without nvidia.com/gpu, a stale
        // status.capacity nvidia.com/gpu entry must not be planned as whole GPUs.
        let mut capacity_only_gpu = b200_node("mix-3", "10.0.0.3");
        capacity_only_gpu["status"]["allocatable"]
            .as_object_mut()
            .unwrap()
            .remove("nvidia.com/gpu");
        capacity_only_gpu["status"]["allocatable"]["nvidia.com/mig-3g.90gb"] = json!("16");

        let found = cluster_from_kube(
            &list(vec![both, sliced.clone(), capacity_only_gpu]),
            None,
            "ctx",
        )
        .unwrap();
        assert_eq!(found.cluster.nodes.len(), 1);
        assert_eq!(found.cluster.nodes[0].gpu_count, 6);
        assert!(
            found
                .notes
                .iter()
                .any(|n| n.starts_with("Ignored the MIG devices on 1 node")
                    && n.contains("mix-1 (4 × mig-3g.90gb)")),
            "{:?}",
            found.notes
        );
        assert!(
            found.notes.iter().any(|n| n.contains("MIG slices")
                && n.contains("mix-2 (16 × mig-3g.90gb)")
                && n.contains("mix-3 (16 × mig-3g.90gb)")),
            "{:?}",
            found.notes
        );

        // A node with no status.allocatable (or an empty object) still falls back to status.capacity.
        let mut capacity_only_node = b200_node("cap-only", "10.0.0.4");
        capacity_only_node["status"]
            .as_object_mut()
            .unwrap()
            .remove("allocatable");
        let fallback = cluster_from_kube(&list(vec![capacity_only_node]), None, "ctx").unwrap();
        assert_eq!(fallback.cluster.total_gpu_count(), 8);

        let mut empty_allocatable = b200_node("empty-alloc", "10.0.0.5");
        empty_allocatable["status"]["allocatable"] = json!({});
        let empty_fallback =
            cluster_from_kube(&list(vec![empty_allocatable]), None, "ctx").unwrap();
        assert_eq!(empty_fallback.cluster.total_gpu_count(), 8);

        // A MIG-only cluster is "nothing to plan", not "no GPU operator".
        let err = cluster_from_kube(&list(vec![sliced]), None, "ctx").unwrap_err();
        assert!(err.contains("split by MIG"), "{err}");
        assert!(!err.contains("no node advertises GPUs"), "{err}");
    }

    #[test]
    fn time_sliced_and_mps_nodes_are_left_out() {
        // 2 T4s at 4 replicas advertise 8 `nvidia.com/gpu`, each with the
        // whole card's memory label: 8 GPUs that do not exist.
        let mut sliced = b200_node("t4-1", "10.0.0.2");
        sliced["metadata"]["labels"] = json!({
            "nvidia.com/gpu.product": "Tesla-T4-SHARED",
            "nvidia.com/gpu.memory": "15360",
            "nvidia.com/gpu.count": "2",
            "nvidia.com/gpu.replicas": "4",
            "nvidia.com/gpu.sharing-strategy": "time-slicing"
        });
        let mut mps = b200_node("t4-2", "10.0.0.3");
        mps["metadata"]["labels"]["nvidia.com/gpu.sharing-strategy"] = json!("mps");
        // Unshared nodes carry these labels too.
        let mut whole = b200_node("b200-1", "10.0.0.1");
        whole["metadata"]["labels"]["nvidia.com/gpu.replicas"] = json!("1");
        whole["metadata"]["labels"]["nvidia.com/gpu.sharing-strategy"] = json!("none");

        let found = cluster_from_kube(&list(vec![whole, sliced, mps]), None, "ctx").unwrap();
        assert_eq!(found.cluster.nodes.len(), 1);
        assert_eq!(found.cluster.nodes[0].hostname, "b200-1");
        let note = found
            .notes
            .iter()
            .find(|n| n.contains("time-slicing or MPS"))
            .unwrap_or_else(|| panic!("{:?}", found.notes));
        assert!(note.starts_with("Left out 2 nodes"), "{note}");
        assert!(
            note.contains("t4-1 (time-slicing, 4 replicas per GPU)"),
            "{note}"
        );
        assert!(note.contains("t4-2 (mps)"), "{note}");
    }

    /// Each sharing signal is enough alone: a cluster may carry only one of
    /// them, depending on the GPU Feature Discovery version and its config.
    #[test]
    fn each_sharing_signal_alone_marks_a_node_as_shared() {
        let only = |key: &'static str, value: &'static str| {
            nvidia_partitioning(&move |k: &str| (k == key).then(|| value.to_string()))
        };
        let shared = |how: &str| Some(Partitioning::Shared(how.to_string()));
        assert_eq!(
            only("nvidia.com/gpu.replicas", "4"),
            shared("shared, 4 replicas per GPU")
        );
        assert_eq!(
            only("nvidia.com/gpu.product", "Tesla-T4-SHARED"),
            shared("shared")
        );
        assert_eq!(
            only("nvidia.com/gpu.sharing-strategy", "time-slicing"),
            shared("time-slicing")
        );
        assert_eq!(
            only("nvidia.com/gpu.sharing-strategy", "mps"),
            shared("mps")
        );
        // The values an unshared node carries.
        assert_eq!(only("nvidia.com/gpu.replicas", "1"), None);
        assert_eq!(only("nvidia.com/gpu.replicas", "0"), None);
        assert_eq!(only("nvidia.com/gpu.sharing-strategy", "none"), None);
        assert_eq!(only("nvidia.com/gpu.product", "Tesla-T4"), None);

        // Through discovery, with nothing but the one signal on the node.
        let mut by_replicas = b200_node("t4-1", "10.0.0.1");
        by_replicas["metadata"]["labels"]["nvidia.com/gpu.replicas"] = json!("4");
        let mut by_product = b200_node("t4-2", "10.0.0.2");
        by_product["metadata"]["labels"]["nvidia.com/gpu.product"] = json!("Tesla-T4-SHARED");
        let nodes = list(vec![
            b200_node("b200-1", "10.0.0.3"),
            by_replicas,
            by_product,
        ]);
        let found = cluster_from_kube(&nodes, None, "ctx").unwrap();
        assert_eq!(found.cluster.nodes.len(), 1);
        assert_eq!(found.cluster.nodes[0].hostname, "b200-1");
        let note = found
            .notes
            .iter()
            .find(|n| n.contains("time-slicing or MPS"))
            .unwrap_or_else(|| panic!("{:?}", found.notes));
        assert!(note.contains("t4-1 (shared, 4 replicas per GPU)"), "{note}");
        assert!(note.contains("t4-2 (shared)"), "{note}");
    }

    #[test]
    fn clusters_without_usable_gpus_are_errors() {
        let err = cluster_from_kube(&list(vec![cpu_node("cp-1")]), None, "ctx").unwrap_err();
        assert!(err.contains("no node advertises GPUs"), "{err}");

        let nodes = list(vec![b200_node("b200-1", "10.0.0.1")]);
        let pods = list(vec![gpu_pod("b200-1", "Running", 8)]);
        let err = cluster_from_kube(&nodes, Some(&pods), "ctx").unwrap_err();
        assert!(err.contains("1 fully allocated"), "{err}");
        assert!(err.contains("--total-capacity"), "{err}");

        let err = cluster_from_kube(&list(vec![]), None, "ctx").unwrap_err();
        assert_eq!(err, "kubectl returned no nodes");
    }

    #[test]
    fn kubectl_arguments_carry_the_kubeconfig_context_and_selector() {
        let opts = KubeOptions {
            kubeconfig: Some(PathBuf::from("/tmp/kc.yaml")),
            context: Some("nscale".to_string()),
            selector: Some("nvidia.com/gpu.product=NVIDIA-B200".to_string()),
            total_capacity: false,
        };
        assert_eq!(
            node_args(&opts),
            [
                "--kubeconfig",
                "/tmp/kc.yaml",
                "--context",
                "nscale",
                "get",
                "nodes",
                "-o",
                "json",
                "-l",
                "nvidia.com/gpu.product=NVIDIA-B200"
            ]
        );
        let pods = pod_args(&opts);
        assert!(pods.contains(&"--all-namespaces".to_string()));
        assert!(
            !pods.contains(&"-l".to_string()),
            "the selector is for nodes"
        );
        assert_eq!(
            node_args(&KubeOptions::default()),
            ["get", "nodes", "-o", "json"]
        );
    }
}
