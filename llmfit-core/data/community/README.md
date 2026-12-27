# Community benchmarks

This directory collects benchmark results contributed by llmfit users via:

```sh
llmfit bench --all --share
```

`--share` runs a benchmark sweep, shows you the exact JSON payloads, asks for
confirmation, then opens a pull request adding the files here — **without
needing the `gh` CLI**. Authentication uses the GitHub OAuth *device flow* (the
same mechanism `gh auth login` uses); a `GITHUB_TOKEN` / `GH_TOKEN` env var is
used automatically when present (e.g. in CI).

Bench runs made **without** `--share` are kept in a local store on the user's
machine; a later `llmfit bench --share` (with nothing else to bench) uploads
that stored backlog in one PR, so declining to share never discards data.

Preview what would be submitted without contacting GitHub:

```sh
llmfit bench --all --share --dry-run
```

## Layout

```
community/
  <hardware-slug>/
    <unix-timestamp>-<hash>.json
```

Files are namespaced by hardware and carry a content hash so concurrent
submissions never collide. Each file name mirrors the contributor's local
store entry, which makes submissions idempotent: if a contributor already has
an open benchmark PR, new results are appended to it (instead of opening
another PR), and a retry after a partial failure skips files that already
landed rather than duplicating them.

## What happens after merge

Submissions are aggregated by `llmfit-core/build.rs` and **embedded into the
binary**, so every merged submission ships in the next release. Users on
matching CPU and GPU names then get:

- your runs on their **benchmark page**, attributed `llmfit community`
- **measured ✓ tok/s** in the fit table for the models you benched
  (below their own local runs, above localmaxxing medians and estimates)
- **calibrated estimates** for every other model, anchored on your runs —
  a fresh install benefits before its user ever benchmarks anything

Results with `"provider": "openai_compat"` (engines llmfit does not detect,
declared with `llmfit bench --provider openai_compat --engine-name …
--engine-version …`) only get the first: a benchmark-page row labelled
`engine.name engine.version`. They never become measured values or
calibration anchors.

## Validation

Every PR touching this directory runs the **Community Benchmarks** workflow
(`scripts/validate_community_benchmarks.py`): schema conformance against
[`schema.json`](./schema.json), path/naming conventions, and cross-field
sanity checks (tps ordering, plausible hardware bounds, submission
timestamps). Hand-crafted submissions are welcome as long as they pass the
same checks the generated ones do.

A second job, **Compare with earlier runs**, puts each new result next to
what the repo already knows and flags anything a reviewer should look at:

- a result more than 2× away from the median of earlier runs on the same
  hardware (GPU name and count, and for a cluster its node and serving
  layout) for the same model tag;
- a result faster than the hardware's memory bandwidth allows: generating a
  token reads every active weight once, so tok/s cannot exceed bandwidth ÷
  GB read per token;
- a discrete card whose VRAM is implausible (under 1 GB) or far from what
  that card usually has.

The table appears in the job summary, and flagged files are annotated in the
PR's diff. Flags never fail the check: a new model can be faster than its tag
suggests, and a card can come in variants. Run it locally with:

```sh
cargo run -p llmfit-core --example review_community_benchmarks -- FILE...
```

## Format

Each file conforms to [`schema.json`](./schema.json). Example:

`hardware.pcieLinks` records one link per detected card. The field is absent
when detection cannot provide every card's link width. Matching compares the
width of each card. It ignores the current generation because it can fall at
idle. The matcher compares widths when both records have complete widths.
If one side lacks widths, the matcher uses CPU and GPU names.
The matcher rejects invalid `pcieLinks` values.
Old records remain valid under schema version 1.
A result whose `provider` is `openai_compat` carries an `engine` object
(`name`, `version`, optional `repository`); no other result may carry one, and
the validator rejects an `engine.name` that is a provider llmfit already knows.
The result marks exact PCIe matches and CPU/GPU fallback matches separately.
The index prefers exact PCIe runs for each model when both grades exist.
Mixed GPU models keep the old matching rule until the payload identifies each GPU.

A run recorded with `llmfit --cluster bench` describes a cluster, not one
machine. `hardware.cluster` carries `nodeCount`, `gpusPerNode` (one count per
node), and optionally `interconnect` (free text, e.g. `"400GbE RoCE"`) and
`discovery`. Each of its results carries `serving`: `tpSize`, `ppSize` and
`layoutSource`, which is `declared` when the user passed `--tp`/`--pp` and
`planned` when llmfit recorded the layout it plans for the model. All of
these are absent on single-machine runs.
A cluster result is used only for a cluster with the same GPUs per node and
a plan with the same `tpSize` and `ppSize`.
Cluster results and single-machine results never stand in for each other.
A cluster result with no `serving`, or one that cannot be read, is used for
nothing.
Ollama serves from one machine, so `--cluster bench` does not record it.

```json
{
  "schemaVersion": 1,
  "submittedAtUnix": 1752127200,
  "tool": { "name": "llmfit", "version": "1.0.0" },
  "hardware": {
    "hwClass": "DISCRETE_GPU",
    "hardwareName": "NVIDIA GeForce RTX 4090",
    "memTierGb": 24,
    "vramGb": 24.0,
    "gpuCount": 1,
    "unifiedMemory": false,
    "cpu": "AMD Ryzen 9 7950X",
    "cpuCores": 32,
    "ramGb": 64.0,
    "os": "linux"
  },
  "results": [
    {
      "model": "llama3.1:8b",
      "provider": "ollama",
      "numRuns": 3,
      "avgTps": 128.4,
      "minTps": 121.0,
      "maxTps": 133.7,
      "avgTtftMs": 41.2,
      "avgTotalMs": 812.5,
      "avgOutputTokens": 104.0
    }
  ]
}
```

Submissions are validated against the schema and sanity-checked (measurements
within physical limits for the reported hardware) before merge.
