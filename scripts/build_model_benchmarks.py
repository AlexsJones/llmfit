#!/usr/bin/env python3
"""
Turn data/benchmark_evidence.json into one measured score per model and task.

Models publish different benchmarks, so averages are not comparable: a model
that reports only easy tests would look strong. Each published score is instead
modelled as ability(model) - difficulty(benchmark) on a logit scale and both are
fitted together. Coding, reasoning and chat are fitted separately, and written
as standard deviations above or below the average benchmarked model.

Usage:
  python3 scripts/build_model_benchmarks.py

Output:
  llmfit-core/data/model_benchmarks.json  (compiled into the binary)
"""

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "data" / "benchmark_evidence.json"
CATALOG = ROOT / "llmfit-core" / "data" / "hf_models.json"
OUTPUT = ROOT / "llmfit-core" / "data" / "model_benchmarks.json"

# Benchmarks reported widely enough to compare models, by task. Versions that
# test different questions stay separate. Patterns match the whole name after
# lowercasing and dropping punctuation and bracketed notes.
BENCHMARKS = {
    "coding": {
        "livecodebench": r"(livecodebench|lcb)( v\d+| \d{4} \d{4})?",
        "swe-verified": r"swe( bench)? verified",
        "swe-pro": r"swe( bench)? pro",
        "humaneval": r"human ?eval",
        "mbpp": r"mbpp",
        "terminal-bench-2": r"terminal bench 2(\.\d)?",
    },
    "reasoning": {
        "gpqa": r"gpqa( d| diamond)?",
        "mmlu-pro": r"mmlu ?pro",
        "math": r"math",
        "math-500": r"math ?500",
        "aime-2024": r"aime ?(20)?24",
        "aime-2025": r"aime ?(20)?25",
        "aime-2026": r"aime ?(20)?26",
        "hle": r"hle|humanity s last exam",
    },
    "chat": {
        "ifeval": r"ifeval( strict prompt)?",
        "ifbench": r"ifbench",
        "arena-hard": r"arena ?hard( v2)?",
        "mt-bench": r"mt ?bench",
    },
}
OUT_OF_TEN = {"mt-bench"}

# Notes that mean the score covers part of a benchmark, or a changed version of it.
PARTIAL = re.compile(r"(?i)subset|sub-|split|multilingual|translated|corrected|modified|\blite\b|\bmini\b|\bhard\)")

RIDGE = 0.3  # Pulls models with few scores toward the average.
MIN_MODELS = 8  # A benchmark needs this many models to fit its difficulty.


def flatten(text):
    text = re.sub(r"\(.*?\)", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text))


def logit(percent):
    p = min(max(percent / 100, 0.01), 0.99)
    return math.log(p / (1 - p))


def model_key(name):
    """Name used to look a model up: no organisation, no instruct or chat suffix."""
    key = re.sub(r"[_\s]+", "-", name.split("/")[-1].lower())
    return re.sub(r"-(it|instruct|chat)$", "", key)


def observations(evidence, tuned_keys=frozenset()):
    """{task: {(model key, benchmark): logit score}}"""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in evidence:
        setting = (row.get("setting") or "").lower()
        key = model_key(row["model"])
        tuned = key != re.sub(r"[_\s]+", "-", row["model"].split("/")[-1].lower())
        # A base checkpoint must not stand in for the tuned release of the same name.
        if "base model" in setting or (not tuned and key in tuned_keys):
            continue
        if PARTIAL.search(row["benchmark"]):
            continue
        name = flatten(row["benchmark"])
        for task, benchmarks in BENCHMARKS.items():
            for benchmark, pattern in benchmarks.items():
                if not re.fullmatch(pattern, name):
                    continue
                score = row["score"] * (10 if benchmark in OUT_OF_TEN else 1)
                # Fractions and other scales can't be told apart from very low scores.
                if 1 < score <= 100:
                    grouped[task, key, benchmark][row["source_url"]].append(score)
    result = defaultdict(dict)
    for (task, key, benchmark), sources in grouped.items():
        # Best mode within a source, then the middle source.
        result[task][key, benchmark] = logit(statistics.median(max(s) for s in sources.values()))
    return result


def fit(obs, rounds=200):
    """Alternating least squares for obs = ability - difficulty. Returns both."""
    counts = defaultdict(int)
    for _, benchmark in obs:
        counts[benchmark] += 1
    obs = {k: v for k, v in obs.items() if counts[k[1]] >= MIN_MODELS}
    by_model, by_benchmark = defaultdict(list), defaultdict(list)
    for (model, benchmark), value in obs.items():
        by_model[model].append((benchmark, value))
        by_benchmark[benchmark].append((model, value))
    ability = dict.fromkeys(by_model, 0.0)
    difficulty = {}
    for _ in range(rounds):
        for b, rows in by_benchmark.items():
            difficulty[b] = sum(ability[m] - v for m, v in rows) / len(rows)
        for m, rows in by_model.items():
            ability[m] = sum(v + difficulty[b] for b, v in rows) / (len(rows) + RIDGE)
    return ability, difficulty


def tuned_model_keys(catalog):
    return frozenset(
        model_key(m["name"]) for m in catalog if re.search(r"(?i)[-_](it|instruct|chat)$", m["name"])
    )


def main():
    evidence = json.loads(EVIDENCE.read_text())["evidence"]
    catalog = json.loads(CATALOG.read_text())
    published = {r["model"] for r in evidence}
    sizes = {}
    # The publisher's own entry decides the size; copies can be mislabelled.
    for m in sorted(catalog, key=lambda m: m["name"] not in published):
        if m.get("parameters_raw"):
            sizes.setdefault(model_key(m["name"]), m["parameters_raw"] / 1e9)
    models = defaultdict(dict)
    for task, obs in observations(evidence, tuned_model_keys(catalog)).items():
        ability, _ = fit(obs)
        mean, spread = statistics.mean(ability.values()), statistics.pstdev(ability.values())
        for key, value in ability.items():
            if key in sizes:
                models[key][task] = round((value - mean) / spread, 2)
    rows = [
        json.dumps({"name": k, "params_b": round(sizes[k], 2), **models[k]}) for k in sorted(models)
    ]
    OUTPUT.write_text('{"models": [\n' + ",\n".join(rows) + "\n]}\n")
    print(f"{len(rows)} models")


if __name__ == "__main__":
    main()
