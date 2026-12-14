//! Packing replicas of one serving layout onto a cluster's GPUs.
//!
//! This module is a pure function over small integers: nodes are a hostname
//! and a GPU count, a replica is a number of GPUs per stage and a number of
//! stages. It knows nothing about models, memory or hardware, and imports
//! nothing from `fit`, `models` or `hardware`; whether a layout is valid for
//! a model is decided before it gets here (see `family::plan_family_layout`).
//! That is what lets the tests check it over every small cluster instead of
//! a sample.
//!
//! The same input always gives the same output. Input node order does not
//! matter: nodes are ordered by hostname first, and every tie is broken by
//! hostname and then GPU index.

use serde::Serialize;

/// A node's GPUs that replicas may be placed on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeGpus {
    pub hostname: String,
    /// GPUs available for placement, indexed `0..gpus`.
    pub gpus: u32,
}

/// The GPUs one replica needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReplicaShape {
    /// GPUs in each tensor-parallel group.
    pub tp: u32,
    /// Pipeline stages. Each stage is one `tp`-wide group on its own node.
    pub pp: u32,
}

impl ReplicaShape {
    /// GPUs one replica uses.
    pub fn gpus(&self) -> u32 {
        self.tp.saturating_mul(self.pp)
    }

    /// `TP=8`, or `TP=4 PP=2` for a pipeline.
    pub fn label(&self) -> String {
        if self.pp > 1 {
            format!("TP={} PP={}", self.tp, self.pp)
        } else {
            format!("TP={}", self.tp)
        }
    }
}

/// How many replicas were asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicaRequest {
    /// As many as fit.
    Max,
    /// This many; fewer is a shortfall.
    Exactly(u32),
}

/// GPUs on one node, by index, in ascending order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NodeAllocation {
    pub hostname: String,
    pub gpus: Vec<u32>,
}

/// One replica's GPUs. A node-local replica has one group; a pipeline has
/// one group per stage, in stage order; a tensor-parallel group wider than
/// any node has one group per node it spans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplicaPlacement {
    pub groups: Vec<NodeAllocation>,
}

/// Where the replicas went and what is left.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Packing {
    pub shape: ReplicaShape,
    /// `None` for [`ReplicaRequest::Max`].
    pub requested: Option<u32>,
    pub replicas: Vec<ReplicaPlacement>,
    /// GPUs no replica uses, by node. Nodes with none are left out.
    pub free: Vec<NodeAllocation>,
    /// True when a single tensor-parallel group spans nodes, because no
    /// node has `tp` GPUs. Every token then crosses the interconnect.
    pub cross_node_tp: bool,
    /// Why one more replica does not fit, with the numbers. `None` when an
    /// exact request was met in full.
    pub shortfall: Option<String>,
}

impl Packing {
    /// True when an exact request placed fewer replicas than asked.
    pub fn is_short(&self) -> bool {
        self.requested
            .is_some_and(|n| (self.replicas.len() as u64) < u64::from(n))
    }
}

/// Free GPU indices per node while packing, kept ordered by hostname.
struct Pool {
    nodes: Vec<(String, Vec<u32>)>,
}

impl Pool {
    fn new(nodes: &[NodeGpus]) -> Self {
        let mut nodes: Vec<(String, Vec<u32>)> = nodes
            .iter()
            .map(|n| (n.hostname.clone(), (0..n.gpus).collect()))
            .collect();
        nodes.sort_by(|a, b| a.0.cmp(&b.0));
        Self { nodes }
    }

    fn free(&self, node: usize) -> u32 {
        self.nodes[node].1.len() as u32
    }

    /// Take the `count` lowest free GPU indices of `node`.
    fn take(&mut self, node: usize, count: u32) -> NodeAllocation {
        let (hostname, free) = &mut self.nodes[node];
        NodeAllocation {
            hostname: hostname.clone(),
            gpus: free.drain(..count as usize).collect(),
        }
    }

    /// Node indices ordered by free GPUs, most first when `most_first`,
    /// hostname order on a tie (the pool is already in hostname order and
    /// the sort is stable).
    fn by_free(&self, most_first: bool) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by_key(|&i| {
            let free = self.free(i);
            if most_first { u32::MAX - free } else { free }
        });
        order
    }

    fn largest(&self) -> Option<(&str, u32)> {
        self.by_free(true)
            .first()
            .map(|&i| (self.nodes[i].0.as_str(), self.free(i)))
    }

    /// One more replica of `shape`, or `None` when it does not fit.
    fn place(&mut self, shape: ReplicaShape, cross_node_tp: bool) -> Option<ReplicaPlacement> {
        if shape.pp > 1 {
            // One stage per node. Taking from the nodes with the most free
            // GPUs keeps the most nodes able to hold a stage, which is what
            // places the most replicas.
            let picked: Vec<usize> = self
                .by_free(true)
                .into_iter()
                .filter(|&i| self.free(i) >= shape.tp)
                .take(shape.pp as usize)
                .collect();
            if (picked.len() as u32) < shape.pp {
                return None;
            }
            // Stages in hostname order, so the layout reads the same way
            // whichever node happened to have the most free.
            let mut picked = picked;
            picked.sort_unstable();
            return Some(ReplicaPlacement {
                groups: picked.into_iter().map(|i| self.take(i, shape.tp)).collect(),
            });
        }
        if cross_node_tp {
            let total: u32 = (0..self.nodes.len()).map(|i| self.free(i)).sum();
            if total < shape.tp {
                return None;
            }
            // Fewest nodes spanned: fill from the nodes with the most free.
            let mut need = shape.tp;
            let mut spans: Vec<(usize, u32)> = Vec::new();
            for i in self.by_free(true) {
                if need == 0 {
                    break;
                }
                let take = self.free(i).min(need);
                if take > 0 {
                    spans.push((i, take));
                    need -= take;
                }
            }
            spans.sort_unstable();
            return Some(ReplicaPlacement {
                groups: spans.into_iter().map(|(i, n)| self.take(i, n)).collect(),
            });
        }
        // Node-local: the fullest node that still holds the group, so the
        // emptier nodes stay whole for something larger.
        let node = self
            .by_free(false)
            .into_iter()
            .find(|&i| self.free(i) >= shape.tp)?;
        Some(ReplicaPlacement {
            groups: vec![self.take(node, shape.tp)],
        })
    }

    fn shortfall(&self, shape: ReplicaShape, cross_node_tp: bool, placed: usize) -> String {
        let next = placed + 1;
        let plural = |n: u32| if n == 1 { "" } else { "s" };
        if shape.pp > 1 {
            let able = (0..self.nodes.len())
                .filter(|&i| self.free(i) >= shape.tp)
                .count();
            return format!(
                "replica {next} needs {} nodes with {} free GPU{} each; {able} {}",
                shape.pp,
                shape.tp,
                plural(shape.tp),
                if able == 1 { "node has" } else { "nodes have" }
            );
        }
        if cross_node_tp {
            let total: u32 = (0..self.nodes.len()).map(|i| self.free(i)).sum();
            return format!(
                "replica {next} needs {} free GPU{}; the cluster has {total} free",
                shape.tp,
                plural(shape.tp)
            );
        }
        match self.largest() {
            Some((hostname, free)) => format!(
                "replica {next} needs {} free GPU{} on one node; the most free on any node is {free} ({hostname})",
                shape.tp,
                plural(shape.tp)
            ),
            None => format!(
                "replica {next} needs {} GPUs; the cluster has no GPU nodes",
                shape.tp
            ),
        }
    }
}

/// Place replicas of `shape` on `nodes`.
///
/// - A single-stage replica (`pp == 1`) sits on one node whenever some node
///   has `tp` GPUs in total. If none does, the tensor-parallel group spans
///   nodes and [`Packing::cross_node_tp`] is set.
/// - A pipeline replica (`pp > 1`) takes `tp` GPUs on each of `pp` different
///   nodes.
/// - No GPU is used twice, and replicas are placed one at a time until the
///   request is met or the next one does not fit.
///
/// For node-local and pipeline shapes the number placed under
/// [`ReplicaRequest::Max`] is the most any assignment can place.
pub fn pack(nodes: &[NodeGpus], shape: ReplicaShape, request: ReplicaRequest) -> Packing {
    let mut pool = Pool::new(nodes);
    let widest = nodes.iter().map(|n| n.gpus).max().unwrap_or(0);
    let cross_node_tp = shape.pp <= 1 && shape.tp > widest;
    let limit = match request {
        ReplicaRequest::Max => usize::MAX,
        ReplicaRequest::Exactly(n) => n as usize,
    };
    let mut replicas = Vec::new();
    if shape.tp > 0 && shape.pp > 0 {
        while replicas.len() < limit {
            match pool.place(shape, cross_node_tp) {
                Some(replica) => replicas.push(replica),
                None => break,
            }
        }
    }
    let shortfall = (replicas.len() < limit).then(|| {
        if shape.tp == 0 || shape.pp == 0 {
            "a replica needs at least one GPU and one stage".to_string()
        } else {
            pool.shortfall(shape, cross_node_tp, replicas.len())
        }
    });
    Packing {
        shape,
        requested: match request {
            ReplicaRequest::Max => None,
            ReplicaRequest::Exactly(n) => Some(n),
        },
        // A group that fits one node is only "cross-node" if it was placed.
        cross_node_tp: cross_node_tp && !replicas.is_empty(),
        replicas,
        free: pool
            .nodes
            .into_iter()
            .filter(|(_, gpus)| !gpus.is_empty())
            .map(|(hostname, gpus)| NodeAllocation { hostname, gpus })
            .collect(),
        shortfall,
    }
}

/// One workload to place beside others: replicas that each take `tp` GPUs
/// on a single node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadRequest {
    /// GPUs per replica, all on one node.
    pub tp: u32,
    pub replicas: ReplicaRequest,
}

/// Where one workload's replicas went.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkloadPlacement {
    pub tp: u32,
    /// `None` for [`ReplicaRequest::Max`].
    pub requested: Option<u32>,
    /// One entry per replica: its node and GPU indices.
    pub replicas: Vec<NodeAllocation>,
    /// Why one more replica does not fit. `None` when an exact request was
    /// met in full.
    pub shortfall: Option<String>,
}

/// Whether every exact replica count was placed, and how sure that is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExactOutcome {
    /// Every exact count is placed.
    Placed,
    /// No assignment of the exact counts exists: every one was tried.
    Impossible,
    /// None was found within [`SEARCH_STEP_LIMIT`] steps; one may exist.
    NotFound,
}

/// Several workloads placed on one cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MultiPacking {
    /// One per request, in request order.
    pub workloads: Vec<WorkloadPlacement>,
    /// GPUs nothing uses, by node. Nodes with none are left out.
    pub free: Vec<NodeAllocation>,
    pub exact: ExactOutcome,
}

/// Steps the exact search may take before it gives up. Far above what a
/// cluster of a few dozen 8-GPU nodes needs; it bounds the worst case.
pub const SEARCH_STEP_LIMIT: u64 = 2_000_000;

/// Assign every group size in `items` (largest first) to a node with that
/// much free, or prove none exists. `free` is updated on success. Depth-first
/// with best-fit ordering, so the first answer is the best-fit-decreasing one
/// whenever that works.
fn assign_groups(
    free: &mut [u32],
    items: &[u32],
    out: &mut Vec<usize>,
    steps: &mut u64,
    limit: u64,
) -> Option<bool> {
    let Some((&size, rest)) = items.split_first() else {
        return Some(true);
    };
    // Whole groups cannot use what is left over on a node, but a quick
    // total check prunes hopeless branches early.
    if items.iter().map(|&i| u64::from(i)).sum::<u64>()
        > free.iter().map(|&f| u64::from(f)).sum::<u64>()
    {
        return Some(false);
    }
    let mut order: Vec<usize> = (0..free.len()).filter(|&i| free[i] >= size).collect();
    order.sort_by_key(|&i| free[i]);
    let mut tried: Vec<u32> = Vec::new();
    for node in order {
        // Two nodes with the same free count are interchangeable here.
        if tried.contains(&free[node]) {
            continue;
        }
        tried.push(free[node]);
        *steps += 1;
        if *steps > limit {
            return None;
        }
        free[node] -= size;
        out.push(node);
        match assign_groups(free, rest, out, steps, limit) {
            Some(true) => return Some(true),
            None => return None,
            Some(false) => {}
        }
        out.pop();
        free[node] += size;
    }
    Some(false)
}

/// Place several workloads on `nodes`, every replica on a single node.
///
/// 1. Workloads with an exact replica count go first, all together: their
///    groups are assigned largest first, each to the fullest node that holds
///    it. If that runs out of room, every other assignment is tried, so
///    "does not fit" means no assignment exists ([`ExactOutcome::Impossible`]).
/// 2. If the exact counts cannot all be placed, as many groups as fit are
///    placed, largest first, and each workload says what it is short of.
/// 3. Workloads asking for `Max` then fill what is left, in request order.
///
/// A group wider than every node is never placed: this function does not
/// span nodes. The same input gives the same output, whatever order the
/// nodes are in.
pub fn pack_workloads(nodes: &[NodeGpus], requests: &[WorkloadRequest]) -> MultiPacking {
    pack_workloads_within(nodes, requests, SEARCH_STEP_LIMIT)
}

/// [`pack_workloads`] with the search's step limit stated.
fn pack_workloads_within(
    nodes: &[NodeGpus],
    requests: &[WorkloadRequest],
    step_limit: u64,
) -> MultiPacking {
    let mut pool = Pool::new(nodes);
    let mut free: Vec<u32> = (0..pool.nodes.len()).map(|i| pool.free(i)).collect();
    let total: u64 = free.iter().map(|&f| u64::from(f)).sum();
    // Replica counts are unbounded input. If the exact requests need more
    // GPUs than exist, or a zero-GPU group, nothing can place them all, and
    // no list of that size is ever built: each workload is cut to the most
    // groups the whole cluster could hold.
    let wanted: u64 = requests
        .iter()
        .map(|r| match r.replicas {
            ReplicaRequest::Exactly(n) => u64::from(n).saturating_mul(u64::from(r.tp)),
            ReplicaRequest::Max => 0,
        })
        .fold(0, u64::saturating_add);
    let hopeless = wanted > total
        || requests
            .iter()
            .any(|r| r.tp == 0 && matches!(r.replicas, ReplicaRequest::Exactly(n) if n > 0));

    // Every exact replica as (group size, workload), largest group first,
    // then request order.
    let mut items: Vec<(u32, usize)> = Vec::new();
    for (w, request) in requests.iter().enumerate() {
        if let ReplicaRequest::Exactly(n) = request.replicas
            && request.tp > 0
        {
            let most = total / u64::from(request.tp);
            items.extend((0..u64::from(n).min(most)).map(|_| (request.tp, w)));
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let sizes: Vec<u32> = items.iter().map(|i| i.0).collect();
    let mut chosen: Vec<usize> = Vec::new();
    let mut steps = 0u64;
    let searched = if hopeless {
        Some(false)
    } else {
        assign_groups(&mut free, &sizes, &mut chosen, &mut steps, step_limit)
    };
    let exact = match searched {
        Some(true) => ExactOutcome::Placed,
        Some(false) => ExactOutcome::Impossible,
        None => ExactOutcome::NotFound,
    };
    // (workload, node) for every group placed, in placement order.
    let mut placed: Vec<(usize, usize, u32)> = Vec::new();
    if exact == ExactOutcome::Placed {
        placed.extend(
            items
                .iter()
                .zip(&chosen)
                .map(|(&(tp, w), &node)| (w, node, tp)),
        );
    } else {
        // Best effort: largest first, each on the fullest node that holds it.
        free = (0..pool.nodes.len()).map(|i| pool.free(i)).collect();
        for &(tp, w) in &items {
            let node = (0..free.len())
                .filter(|&i| tp > 0 && free[i] >= tp)
                .min_by_key(|&i| free[i]);
            if let Some(node) = node {
                free[node] -= tp;
                placed.push((w, node, tp));
            }
        }
    }
    for (w, request) in requests.iter().enumerate() {
        if request.replicas != ReplicaRequest::Max || request.tp == 0 {
            continue;
        }
        while let Some(node) = (0..free.len())
            .filter(|&i| free[i] >= request.tp)
            .min_by_key(|&i| free[i])
        {
            free[node] -= request.tp;
            placed.push((w, node, request.tp));
        }
    }

    // GPU indices are handed out in workload order, so a workload's replicas
    // sit together on a node and the lowest indices go to the first request.
    let mut replicas: Vec<Vec<NodeAllocation>> = vec![Vec::new(); requests.len()];
    placed.sort_by_key(|&(w, node, _)| (w, node));
    for (w, node, tp) in placed {
        replicas[w].push(pool.take(node, tp));
    }
    let widest = nodes.iter().map(|n| n.gpus).max().unwrap_or(0);
    let workloads = requests
        .iter()
        .zip(replicas)
        .map(|(request, replicas)| {
            let requested = match request.replicas {
                ReplicaRequest::Max => None,
                ReplicaRequest::Exactly(n) => Some(n),
            };
            let short = requested.is_none_or(|n| (replicas.len() as u64) < u64::from(n));
            let shortfall = short.then(|| {
                let next = replicas.len() + 1;
                let s = if request.tp == 1 { "" } else { "s" };
                if request.tp == 0 {
                    "a replica needs at least one GPU".to_string()
                } else if request.tp > widest {
                    format!(
                        "a replica needs {} GPU{s} on one node; the largest node has {widest}",
                        request.tp
                    )
                } else {
                    match pool.largest() {
                        Some((hostname, most)) => format!(
                            "replica {next} needs {} free GPU{s} on one node; the most free on any node is {most} ({hostname})",
                            request.tp
                        ),
                        None => format!("replica {next} needs {} GPU{s}; there are no GPU nodes", request.tp),
                    }
                }
            });
            WorkloadPlacement {
                tp: request.tp,
                requested,
                replicas,
                shortfall,
            }
        })
        .collect();
    MultiPacking {
        workloads,
        free: pool
            .nodes
            .into_iter()
            .filter(|(_, gpus)| !gpus.is_empty())
            .map(|(hostname, gpus)| NodeAllocation { hostname, gpus })
            .collect(),
        exact,
    }
}

/// `0-7`, `0-2,5`, or `3` for a list of GPU indices in ascending order.
pub fn gpu_ranges(gpus: &[u32]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < gpus.len() {
        let start = gpus[i];
        let mut end = start;
        while i + 1 < gpus.len() && gpus[i + 1] == end + 1 {
            i += 1;
            end = gpus[i];
        }
        parts.push(if start == end {
            start.to_string()
        } else {
            format!("{start}-{end}")
        });
        i += 1;
    }
    parts.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn nodes(counts: &[u32]) -> Vec<NodeGpus> {
        counts
            .iter()
            .enumerate()
            .map(|(i, &gpus)| NodeGpus {
                hostname: format!("n{i}"),
                gpus,
            })
            .collect()
    }

    fn shape(tp: u32, pp: u32) -> ReplicaShape {
        ReplicaShape { tp, pp }
    }

    /// Every rule the planner promises, checked on one result.
    fn check_invariants(nodes: &[NodeGpus], packing: &Packing) {
        let capacity: BTreeMap<&str, u32> = nodes
            .iter()
            .map(|n| (n.hostname.as_str(), n.gpus))
            .collect();
        let mut used: BTreeSet<(&str, u32)> = BTreeSet::new();
        let s = packing.shape;
        for replica in &packing.replicas {
            let total: usize = replica.groups.iter().map(|g| g.gpus.len()).sum();
            assert_eq!(total as u32, s.gpus(), "replica uses the shape's GPUs");
            let hosts: BTreeSet<&str> =
                replica.groups.iter().map(|g| g.hostname.as_str()).collect();
            assert_eq!(hosts.len(), replica.groups.len(), "one group per node");
            if s.pp > 1 {
                assert_eq!(replica.groups.len() as u32, s.pp, "one stage per node");
                assert!(replica.groups.iter().all(|g| g.gpus.len() as u32 == s.tp));
            } else if !packing.cross_node_tp {
                assert_eq!(
                    replica.groups.len(),
                    1,
                    "a node-local replica is on one node"
                );
            }
            for group in &replica.groups {
                assert!(!group.gpus.is_empty());
                assert!(group.gpus.windows(2).all(|w| w[0] < w[1]), "indices ascend");
                for &gpu in &group.gpus {
                    assert!(
                        gpu < capacity[group.hostname.as_str()],
                        "index exists on the node"
                    );
                    assert!(
                        used.insert((group.hostname.as_str(), gpu)),
                        "no GPU used twice"
                    );
                }
            }
        }
        // Free plus placed is exactly every GPU of every node.
        let mut free: BTreeSet<(&str, u32)> = BTreeSet::new();
        for group in &packing.free {
            assert!(!group.gpus.is_empty());
            for &gpu in &group.gpus {
                assert!(gpu < capacity[group.hostname.as_str()]);
                assert!(free.insert((group.hostname.as_str(), gpu)));
            }
        }
        assert!(used.is_disjoint(&free));
        let all: u32 = nodes.iter().map(|n| n.gpus).sum();
        assert_eq!(
            (used.len() + free.len()) as u32,
            all,
            "every GPU is placed or free"
        );
        // Never more than asked; a shortfall is stated exactly when short
        // of an exact request, and always for `Max`.
        match packing.requested {
            Some(n) => {
                assert!(packing.replicas.len() as u32 <= n);
                assert_eq!(packing.shortfall.is_some(), packing.is_short());
            }
            None => assert!(packing.shortfall.is_some()),
        }
        // A stated shortfall is true: one more replica really does not fit
        // in what is free.
        if packing.shortfall.is_some() && s.tp > 0 && s.pp > 0 {
            let free_nodes: Vec<NodeGpus> = nodes
                .iter()
                .map(|n| NodeGpus {
                    hostname: n.hostname.clone(),
                    gpus: packing
                        .free
                        .iter()
                        .find(|g| g.hostname == n.hostname)
                        .map_or(0, |g| g.gpus.len() as u32),
                })
                .collect();
            let fits_one_more = if s.pp > 1 {
                free_nodes.iter().filter(|n| n.gpus >= s.tp).count() as u32 >= s.pp
            } else if packing.cross_node_tp || nodes.iter().all(|n| n.gpus < s.tp) {
                free_nodes.iter().map(|n| n.gpus).sum::<u32>() >= s.tp
            } else {
                free_nodes.iter().any(|n| n.gpus >= s.tp)
            };
            assert!(
                !fits_one_more,
                "shortfall claimed but one more replica fits"
            );
        }
    }

    /// The most pipeline replicas any assignment can place: the largest `r`
    /// for which the nodes can supply `r * pp` stages with no node giving
    /// more than `r` (a replica takes at most one stage from a node).
    fn pipeline_optimum(counts: &[u32], tp: u32, pp: u32) -> u32 {
        let slots: Vec<u32> = counts.iter().map(|g| g / tp).collect();
        let most = slots.iter().sum::<u32>() / pp;
        (0..=most)
            .rev()
            .find(|&r| slots.iter().map(|&c| c.min(r)).sum::<u32>() >= r * pp)
            .unwrap_or(0)
    }

    /// Every cluster of up to 4 nodes with 0 to 8 GPUs each.
    fn every_small_cluster() -> Vec<Vec<u32>> {
        let mut out = vec![vec![]];
        let mut frontier: Vec<Vec<u32>> = vec![vec![]];
        for _ in 0..4 {
            let mut next = Vec::new();
            for base in &frontier {
                for gpus in 0..=8 {
                    let mut c = base.clone();
                    c.push(gpus);
                    next.push(c);
                }
            }
            out.extend(next.iter().cloned());
            frontier = next;
        }
        out
    }

    #[test]
    fn node_local_packing_is_valid_and_optimal_on_every_small_cluster() {
        let mut cases = 0u32;
        for counts in every_small_cluster() {
            let cluster = nodes(&counts);
            let widest = counts.iter().copied().max().unwrap_or(0);
            for tp in 1..=8 {
                let packing = pack(&cluster, shape(tp, 1), ReplicaRequest::Max);
                check_invariants(&cluster, &packing);
                if tp <= widest {
                    // Node-local: no assignment beats floor(gpus / tp) per node.
                    let optimum: u32 = counts.iter().map(|g| g / tp).sum();
                    assert_eq!(packing.replicas.len() as u32, optimum, "{counts:?} tp={tp}");
                    assert!(!packing.cross_node_tp);
                } else {
                    // Wider than every node: groups span nodes.
                    let total: u32 = counts.iter().sum();
                    assert_eq!(
                        packing.replicas.len() as u32,
                        total / tp,
                        "{counts:?} tp={tp}"
                    );
                    assert_eq!(packing.cross_node_tp, total >= tp);
                }
                cases += 1;
            }
        }
        assert_eq!(cases, (1 + 9 + 81 + 729 + 6561) * 8);
    }

    #[test]
    fn pipeline_packing_is_valid_and_optimal_on_every_small_cluster() {
        for counts in every_small_cluster() {
            let cluster = nodes(&counts);
            for tp in 1..=8 {
                for pp in 2..=4 {
                    let packing = pack(&cluster, shape(tp, pp), ReplicaRequest::Max);
                    check_invariants(&cluster, &packing);
                    assert_eq!(
                        packing.replicas.len() as u32,
                        pipeline_optimum(&counts, tp, pp),
                        "{counts:?} tp={tp} pp={pp}"
                    );
                    assert!(!packing.cross_node_tp);
                }
            }
        }
    }

    #[test]
    fn exact_requests_place_no_more_and_say_when_short() {
        for counts in [vec![8, 7], vec![8, 8, 8], vec![4, 2, 0, 7], vec![]] {
            let cluster = nodes(&counts);
            for tp in [1, 2, 4, 8] {
                let most = pack(&cluster, shape(tp, 1), ReplicaRequest::Max)
                    .replicas
                    .len() as u32;
                for want in 0..=most + 2 {
                    let packing = pack(&cluster, shape(tp, 1), ReplicaRequest::Exactly(want));
                    check_invariants(&cluster, &packing);
                    assert_eq!(packing.replicas.len() as u32, want.min(most));
                    assert_eq!(packing.is_short(), want > most);
                }
            }
        }
    }

    #[test]
    fn output_does_not_depend_on_input_node_order() {
        let forward = vec![
            NodeGpus {
                hostname: "b".into(),
                gpus: 7,
            },
            NodeGpus {
                hostname: "a".into(),
                gpus: 8,
            },
            NodeGpus {
                hostname: "c".into(),
                gpus: 4,
            },
        ];
        let mut backward = forward.clone();
        backward.reverse();
        for (tp, pp) in [(4, 1), (8, 1), (3, 1), (2, 2), (4, 3), (16, 1)] {
            let a = pack(&forward, shape(tp, pp), ReplicaRequest::Max);
            let b = pack(&backward, shape(tp, pp), ReplicaRequest::Max);
            assert_eq!(a, b, "tp={tp} pp={pp}");
            assert_eq!(a, pack(&forward, shape(tp, pp), ReplicaRequest::Max));
            assert_eq!(
                serde_json::to_string(&a).unwrap(),
                serde_json::to_string(&b).unwrap()
            );
        }
    }

    /// The 8 + 7 B200 pool from the ticket.
    #[test]
    fn eight_plus_seven_holds_one_tp8_replica_and_says_why_not_two() {
        let cluster = vec![
            NodeGpus {
                hostname: "b200-1".into(),
                gpus: 8,
            },
            NodeGpus {
                hostname: "b200-2".into(),
                gpus: 7,
            },
        ];
        let packing = pack(&cluster, shape(8, 1), ReplicaRequest::Exactly(2));
        assert_eq!(packing.replicas.len(), 1);
        assert_eq!(
            packing.replicas[0].groups,
            vec![NodeAllocation {
                hostname: "b200-1".into(),
                gpus: (0..8).collect()
            }]
        );
        assert_eq!(
            packing.free,
            vec![NodeAllocation {
                hostname: "b200-2".into(),
                gpus: (0..7).collect()
            }]
        );
        assert_eq!(
            packing.shortfall.as_deref(),
            Some(
                "replica 2 needs 8 free GPUs on one node; the most free on any node is 7 (b200-2)"
            )
        );
        assert!(packing.is_short());

        // TP=4 groups: the fuller node is used first, so the 8-GPU node
        // stays whole for as long as possible.
        let fours = pack(&cluster, shape(4, 1), ReplicaRequest::Max);
        assert_eq!(fours.replicas.len(), 3);
        assert_eq!(fours.replicas[0].groups[0].hostname, "b200-2");
        assert_eq!(
            fours.free,
            vec![NodeAllocation {
                hostname: "b200-2".into(),
                gpus: vec![4, 5, 6]
            }]
        );
    }

    #[test]
    fn a_group_wider_than_any_node_spans_the_fewest_nodes() {
        let cluster = nodes(&[8, 8, 4]);
        let packing = pack(&cluster, shape(16, 1), ReplicaRequest::Max);
        check_invariants(&cluster, &packing);
        assert!(packing.cross_node_tp);
        assert_eq!(packing.replicas.len(), 1);
        let hosts: Vec<&str> = packing.replicas[0]
            .groups
            .iter()
            .map(|g| g.hostname.as_str())
            .collect();
        assert_eq!(hosts, ["n0", "n1"]);
        assert_eq!(
            packing.shortfall.as_deref(),
            Some("replica 2 needs 16 free GPUs; the cluster has 4 free")
        );
        // Not cross-node when nothing was placed.
        assert!(!pack(&nodes(&[2, 2]), shape(8, 1), ReplicaRequest::Max).cross_node_tp);
    }

    #[test]
    fn pipeline_replicas_take_one_stage_per_node() {
        let cluster = nodes(&[8, 8, 4]);
        let packing = pack(&cluster, shape(4, 2), ReplicaRequest::Max);
        check_invariants(&cluster, &packing);
        // Slots are 2/2/1: two replicas of two stages, with one slot over.
        assert_eq!(packing.replicas.len(), 2);
        assert_eq!(
            packing.shortfall.as_deref(),
            Some("replica 3 needs 2 nodes with 4 free GPUs each; 1 node has")
        );
        assert_eq!(shape(4, 2).label(), "TP=4 PP=2");
        assert_eq!(shape(8, 1).label(), "TP=8");
    }

    #[test]
    fn degenerate_shapes_place_nothing() {
        let cluster = nodes(&[8]);
        for s in [shape(0, 1), shape(4, 0)] {
            let packing = pack(&cluster, s, ReplicaRequest::Max);
            assert!(packing.replicas.is_empty());
            assert_eq!(packing.free[0].gpus.len(), 8);
            assert!(packing.shortfall.is_some());
        }
        assert!(
            pack(&cluster, shape(4, 1), ReplicaRequest::Exactly(0))
                .shortfall
                .is_none()
        );
    }

    fn exactly(tp: u32, n: u32) -> WorkloadRequest {
        WorkloadRequest {
            tp,
            replicas: ReplicaRequest::Exactly(n),
        }
    }

    /// Every rule `pack_workloads` promises, checked on one result.
    fn check_multi(nodes: &[NodeGpus], requests: &[WorkloadRequest], packing: &MultiPacking) {
        let capacity: BTreeMap<&str, u32> = nodes
            .iter()
            .map(|n| (n.hostname.as_str(), n.gpus))
            .collect();
        let mut used: BTreeSet<(&str, u32)> = BTreeSet::new();
        assert_eq!(packing.workloads.len(), requests.len());
        for (request, placed) in requests.iter().zip(&packing.workloads) {
            assert_eq!(placed.tp, request.tp);
            for replica in &placed.replicas {
                assert_eq!(replica.gpus.len() as u32, request.tp, "one node, tp GPUs");
                assert!(replica.gpus.windows(2).all(|w| w[0] < w[1]));
                for &gpu in &replica.gpus {
                    assert!(gpu < capacity[replica.hostname.as_str()]);
                    assert!(
                        used.insert((replica.hostname.as_str(), gpu)),
                        "no GPU used twice"
                    );
                }
            }
            match request.replicas {
                ReplicaRequest::Exactly(n) => {
                    assert!(placed.replicas.len() as u32 <= n);
                    assert_eq!(
                        placed.shortfall.is_some(),
                        (placed.replicas.len() as u32) < n
                    );
                }
                ReplicaRequest::Max => assert!(placed.shortfall.is_some()),
            }
        }
        let free: usize = packing.free.iter().map(|g| g.gpus.len()).sum();
        let all: u32 = nodes.iter().map(|n| n.gpus).sum();
        assert_eq!(
            (used.len() + free) as u32,
            all,
            "every GPU is placed or free"
        );
        for group in &packing.free {
            for &gpu in &group.gpus {
                assert!(!used.contains(&(group.hostname.as_str(), gpu)));
            }
        }
        let all_exact_met =
            requests
                .iter()
                .zip(&packing.workloads)
                .all(|(r, p)| match r.replicas {
                    ReplicaRequest::Exactly(n) => p.replicas.len() as u32 == n,
                    ReplicaRequest::Max => true,
                });
        assert_eq!(packing.exact == ExactOutcome::Placed, all_exact_met);
        // After everything, no `Max` workload has room for one more.
        for (request, _) in requests.iter().zip(&packing.workloads) {
            if request.replicas == ReplicaRequest::Max && request.tp > 0 {
                assert!(
                    packing
                        .free
                        .iter()
                        .all(|g| (g.gpus.len() as u32) < request.tp)
                );
            }
        }
    }

    /// Whether the group sizes can all be given a node, by trying every
    /// assignment with no ordering or pruning: the reference the solver's
    /// search is compared against.
    fn brute_force_fits(free: &mut Vec<u32>, items: &[u32]) -> bool {
        let Some((&size, rest)) = items.split_first() else {
            return true;
        };
        for i in 0..free.len() {
            if free[i] >= size {
                free[i] -= size;
                let ok = brute_force_fits(free, rest);
                free[i] += size;
                if ok {
                    return true;
                }
            }
        }
        false
    }

    /// Two and three workloads of different group sizes on every cluster of
    /// up to 3 nodes: the solver places all exact counts exactly when some
    /// assignment exists, and never reports `NotFound`.
    #[test]
    fn mixed_exact_workloads_are_placed_exactly_when_an_assignment_exists() {
        let clusters: Vec<Vec<u32>> = every_small_cluster()
            .into_iter()
            .filter(|c| c.len() <= 3)
            .collect();
        let mut feasible = 0u32;
        let mut infeasible = 0u32;
        for counts in &clusters {
            let cluster = nodes(counts);
            for (a, b, c) in [(8, 4, 2), (5, 3, 2), (4, 3, 1), (7, 2, 2), (6, 4, 3)] {
                for (na, nb, nc) in [
                    (1, 1, 0),
                    (1, 2, 1),
                    (2, 1, 3),
                    (0, 3, 2),
                    (1, 0, 4),
                    (2, 2, 2),
                ] {
                    let requests = [exactly(a, na), exactly(b, nb), exactly(c, nc)];
                    let packing = pack_workloads(&cluster, &requests);
                    check_multi(&cluster, &requests, &packing);
                    let mut items: Vec<u32> = Vec::new();
                    for r in &requests {
                        if let ReplicaRequest::Exactly(n) = r.replicas {
                            items.extend((0..n).map(|_| r.tp));
                        }
                    }
                    let fits = brute_force_fits(&mut counts.clone(), &items);
                    let expected = if fits {
                        feasible += 1;
                        ExactOutcome::Placed
                    } else {
                        infeasible += 1;
                        ExactOutcome::Impossible
                    };
                    assert_eq!(packing.exact, expected, "{counts:?} {requests:?}");
                }
            }
        }
        // Both answers are exercised, not just one.
        assert!(
            feasible > 1000 && infeasible > 1000,
            "{feasible} {infeasible}"
        );
    }

    /// Largest-first best-fit alone fails here: 5+4 and 4+3+2 strand the
    /// last 2. The search finds 5+3+2 and 4+4+2.
    #[test]
    fn search_finds_an_assignment_the_greedy_pass_misses() {
        let cluster = nodes(&[10, 10]);
        let requests = [exactly(5, 1), exactly(4, 2), exactly(3, 1), exactly(2, 2)];
        let packing = pack_workloads(&cluster, &requests);
        check_multi(&cluster, &requests, &packing);
        assert_eq!(packing.exact, ExactOutcome::Placed);
        assert!(packing.free.is_empty());
    }

    /// A search cut short says so: `NotFound` is not `Impossible`.
    #[test]
    fn a_search_that_hits_its_limit_reports_not_found_not_impossible() {
        let cluster = nodes(&[10, 10]);
        let requests = [exactly(5, 1), exactly(4, 2), exactly(3, 1), exactly(2, 2)];
        // The assignment exists (see the test above) but needs backtracking.
        let cut = pack_workloads_within(&cluster, &requests, 3);
        check_multi(&cluster, &requests, &cut);
        assert_eq!(cut.exact, ExactOutcome::NotFound);
        // What it shows is still a valid partial placement.
        assert!(cut.workloads.iter().any(|w| w.shortfall.is_some()));
        // Something that truly cannot fit is `Impossible` at any limit.
        let none = pack_workloads_within(&cluster, &[exactly(6, 4)], 3);
        assert_eq!(none.exact, ExactOutcome::Impossible);
    }

    /// Replica counts far beyond the cluster are refused without building a
    /// list that long, and what fits is still placed.
    #[test]
    fn enormous_replica_counts_are_refused_without_being_expanded() {
        let cluster = nodes(&[8, 8]);
        let requests = [
            exactly(8, u32::MAX),
            exactly(4, 4_000_000_000),
            exactly(0, u32::MAX),
        ];
        let packing = pack_workloads(&cluster, &requests);
        check_multi(&cluster, &requests, &packing);
        assert_eq!(packing.exact, ExactOutcome::Impossible);
        assert_eq!(packing.workloads[0].replicas.len(), 2);
        assert!(packing.workloads[1].replicas.is_empty());
        assert_eq!(
            packing.workloads[2].shortfall.as_deref(),
            Some("a replica needs at least one GPU")
        );
    }

    #[test]
    fn max_workloads_fill_what_exact_ones_leave_in_request_order() {
        // Two different models on 8 + 8 + 4: one TP=8 replica, then as many
        // TP=4 as fit, then TP=1 takes nothing because nothing is left.
        let cluster = nodes(&[8, 8, 4]);
        let requests = [
            WorkloadRequest {
                tp: 4,
                replicas: ReplicaRequest::Max,
            },
            exactly(8, 1),
            WorkloadRequest {
                tp: 1,
                replicas: ReplicaRequest::Max,
            },
        ];
        let packing = pack_workloads(&cluster, &requests);
        check_multi(&cluster, &requests, &packing);
        assert_eq!(packing.exact, ExactOutcome::Placed);
        assert_eq!(packing.workloads[1].replicas.len(), 1);
        assert_eq!(packing.workloads[0].replicas.len(), 3);
        assert!(packing.workloads[2].replicas.is_empty());
        assert!(packing.free.is_empty());
        // The exact TP=8 replica took a whole node, not the 4-GPU one.
        assert_eq!(packing.workloads[1].replicas[0].gpus.len(), 8);
    }

    #[test]
    fn an_impossible_exact_request_places_what_fits_and_says_what_is_short() {
        let cluster = vec![
            NodeGpus {
                hostname: "b200-1".into(),
                gpus: 8,
            },
            NodeGpus {
                hostname: "b200-2".into(),
                gpus: 7,
            },
        ];
        let requests = [exactly(8, 2), exactly(4, 1)];
        let packing = pack_workloads(&cluster, &requests);
        check_multi(&cluster, &requests, &packing);
        assert_eq!(packing.exact, ExactOutcome::Impossible);
        assert_eq!(packing.workloads[0].replicas.len(), 1);
        assert_eq!(packing.workloads[1].replicas.len(), 1);
        assert_eq!(
            packing.workloads[0].shortfall.as_deref(),
            Some(
                "replica 2 needs 8 free GPUs on one node; the most free on any node is 3 (b200-2)"
            )
        );
        // Wider than any node is refused outright: this never spans nodes.
        let wide = pack_workloads(&cluster, &[exactly(16, 1)]);
        assert_eq!(wide.exact, ExactOutcome::Impossible);
        assert_eq!(
            wide.workloads[0].shortfall.as_deref(),
            Some("a replica needs 16 GPUs on one node; the largest node has 8")
        );
    }

    #[test]
    fn multi_packing_does_not_depend_on_input_node_order() {
        let forward = vec![
            NodeGpus {
                hostname: "c".into(),
                gpus: 4,
            },
            NodeGpus {
                hostname: "a".into(),
                gpus: 8,
            },
            NodeGpus {
                hostname: "b".into(),
                gpus: 7,
            },
        ];
        let mut backward = forward.clone();
        backward.reverse();
        let requests = [
            exactly(4, 2),
            WorkloadRequest {
                tp: 2,
                replicas: ReplicaRequest::Max,
            },
            exactly(3, 1),
        ];
        assert_eq!(
            pack_workloads(&forward, &requests),
            pack_workloads(&backward, &requests)
        );
    }

    #[test]
    fn gpu_ranges_collapse_runs() {
        assert_eq!(gpu_ranges(&[0, 1, 2, 3, 4, 5, 6, 7]), "0-7");
        assert_eq!(gpu_ranges(&[0, 1, 2, 5]), "0-2,5");
        assert_eq!(gpu_ranges(&[3]), "3");
        assert_eq!(gpu_ranges(&[]), "");
    }
}
