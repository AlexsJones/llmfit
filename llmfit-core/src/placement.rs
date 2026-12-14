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

    #[test]
    fn gpu_ranges_collapse_runs() {
        assert_eq!(gpu_ranges(&[0, 1, 2, 3, 4, 5, 6, 7]), "0-7");
        assert_eq!(gpu_ranges(&[0, 1, 2, 5]), "0-2,5");
        assert_eq!(gpu_ranges(&[3]), "3");
        assert_eq!(gpu_ranges(&[]), "");
    }
}
