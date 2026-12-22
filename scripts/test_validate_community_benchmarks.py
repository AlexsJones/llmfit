#!/usr/bin/env python3
"""Tests for validate_community_benchmarks.py: cluster fields.

Run with: python3 scripts/test_validate_community_benchmarks.py
"""

import copy
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jsonschema  # noqa: E402

import validate_community_benchmarks as vcb  # noqa: E402

VALIDATOR = jsonschema.Draft7Validator(json.loads(vcb.SCHEMA_PATH.read_text(encoding="utf-8")))


def cluster_payload() -> dict:
    """A 2 x 8 B200 cluster submission, as `llmfit --cluster bench` writes it."""
    return {
        "schemaVersion": 1,
        "submittedAtUnix": int(time.time()) - 60,
        "tool": {"name": "llmfit", "version": "1.1.23"},
        "hardware": {
            "hwClass": "DISCRETE_GPU",
            "hardwareName": "NVIDIA B200",
            "memTierGb": 256,
            "vramGb": 2864.0,
            "gpuCount": 16,
            "unifiedMemory": False,
            "cpu": "Cluster (\u00d72 nodes)",
            "cpuCores": 384,
            "ramGb": 4032.0,
            "os": "linux",
            "cluster": {
                "nodeCount": 2,
                "gpusPerNode": [8, 8],
                "interconnect": "400GbE RoCE",
                "discovery": "kubernetes",
            },
        },
        "results": [
            {
                "model": "Qwen/Qwen3-32B",
                "provider": "vllm",
                "numRuns": 3,
                "avgTps": 90.0,
                "minTps": 85.0,
                "maxTps": 95.0,
                "avgTtftMs": None,
                "avgTotalMs": 3000.0,
                "avgOutputTokens": 270.0,
                "serving": {"tpSize": 16, "ppSize": 1, "layoutSource": "declared"},
            }
        ],
    }


def problems_for(payload: dict) -> list[str]:
    """Validate `payload` as a submission file under a stand-in community dir."""
    with tempfile.TemporaryDirectory() as tmp:
        community = Path(tmp).resolve()
        path = community / "nvidia-b200" / "1790000000-0123abcd.json"
        path.parent.mkdir()
        path.write_text(json.dumps(payload), encoding="utf-8")
        real = vcb.COMMUNITY_DIR
        vcb.COMMUNITY_DIR = community
        try:
            return vcb.check_file(path, VALIDATOR)
        finally:
            vcb.COMMUNITY_DIR = real


def changed(edit) -> dict:
    payload = copy.deepcopy(cluster_payload())
    edit(payload)
    return payload


def assert_rejected(payload: dict, needle: str) -> None:
    problems = problems_for(payload)
    assert any(needle in p for p in problems), f"expected {needle!r} in {problems}"


def test_cluster_submission_is_valid():
    # 2864 GB of VRAM is over the single-machine cap; two nodes allow it.
    assert problems_for(cluster_payload()) == []


def test_single_machine_caps_still_apply():
    def edit(p):
        del p["hardware"]["cluster"]
        del p["results"][0]["serving"]

    assert_rejected(changed(edit), "vramGb 2864.0 exceeds sanity cap 2048")


def test_gpus_per_node_must_add_up():
    def edit(p):
        p["hardware"]["cluster"]["gpusPerNode"] = [8, 4]

    assert_rejected(changed(edit), "gpusPerNode sums to 12 but gpuCount is 16")

    def more_nodes(p):
        p["hardware"]["cluster"]["gpusPerNode"] = [8, 4, 4]

    assert_rejected(changed(more_nodes), "lists 3 nodes but nodeCount is 2")

    # The per-machine GPU cap holds for each node, not only for the total.
    def lopsided(p):
        p["hardware"]["cluster"]["gpusPerNode"] = [127, 1]
        p["hardware"]["gpuCount"] = 128

    # The schema carries the per-node cap, so it refuses this first.
    assert_rejected(changed(lopsided), "schema violation at hardware/cluster/gpusPerNode/0")


def test_serving_layout_needs_a_cluster_and_enough_gpus():
    def no_cluster(p):
        del p["hardware"]["cluster"]
        p["hardware"]["vramGb"] = 1024.0

    assert_rejected(changed(no_cluster), "serving layout without hardware.cluster")

    def too_wide(p):
        p["results"][0]["serving"] = {"tpSize": 16, "ppSize": 2, "layoutSource": "planned"}

    assert_rejected(changed(too_wide), "needs more GPUs than the cluster's 16")


def test_unknown_cluster_fields_are_schema_errors():
    def edit(p):
        p["hardware"]["cluster"]["hostnames"] = ["b200-1"]

    assert_rejected(changed(edit), "schema violation at hardware/cluster")


def test_declared_engine_needs_its_own_name():
    def declare(name):
        def edit(p):
            p["results"][0]["provider"] = "openai_compat"
            p["results"][0]["engine"] = {"name": name, "version": "1.0"}

        return changed(edit)

    assert problems_for(declare("capy-flash")) == []
    # A provider's name, or another spelling `--provider` accepts for one.
    assert_rejected(declare("vLLM"), "is a known provider")
    assert_rejected(declare("LLaMA.cpp"), "is a known provider")

    def no_engine(p):
        p["results"][0]["provider"] = "openai_compat"

    assert_rejected(changed(no_engine), "schema violation at results/0")


if __name__ == "__main__":
    tests = [
        test_cluster_submission_is_valid,
        test_single_machine_caps_still_apply,
        test_gpus_per_node_must_add_up,
        test_serving_layout_needs_a_cluster_and_enough_gpus,
        test_unknown_cluster_fields_are_schema_errors,
        test_declared_engine_needs_its_own_name,
    ]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
