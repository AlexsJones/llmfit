# CLI & Automation

Classic table output, the REST API for cluster scheduling, hardware overrides, context caps, and JSON output for scripts and agents.

[← Back to README](../README.md)

### CLI mode

Use `--cli` or any subcommand to get classic table output:

```sh
# Table of all models ranked by fit
llmfit --cli

# Only perfectly fitting models, top 5
llmfit fit --perfect -n 5

# Only uncensored builds, top 10: abliterated, Heretic and "uncensored" repo names,
# plus models Hugging Face tags as uncensored or abliterated.
# In the TUI the same filter is the "Uncensored" row of the Filter popup (F).
llmfit fit --uncensored -n 10

# Show detected system specs
llmfit system

# Hardware diagnostic report for bug reports (raw nvidia-smi/rocm-smi/sysfs
# output + what llmfit detected) — paste into a GitHub issue. It also shows
# the latest release, and how to upgrade when it is newer than this build.
llmfit doctor

# The same report without the request to github.com for the latest release
llmfit doctor --no-update-check

# List all models in the database
llmfit list

# Search by name, provider, or size
llmfit search "llama 8b"

# Detailed view of a single model
llmfit info "Mistral-7B"

# Top 5 recommendations (JSON, for agent/script consumption)
llmfit recommend --json --limit 5

# Recommendations filtered by use case
llmfit recommend --json --use-case coding --limit 3

# Rank only the models you are allowed to use
llmfit recommend --json --models 'Qwen/Qwen3-8B,meta-llama/Llama-3.1-8B'

# Force a specific runtime (bypass automatic MLX selection on Apple Silicon)
llmfit recommend --force-runtime llamacpp
llmfit recommend --force-runtime llamacpp --use-case coding --limit 3

# On Apple Silicon, filter to GGUF models estimated for llama.cpp
llmfit recommend --runtime llamacpp

# Plan required hardware for a specific model configuration
llmfit plan "Qwen/Qwen3-4B-MLX-4bit" --context 8192
llmfit plan "Qwen/Qwen3-4B-MLX-4bit" --context 8192 --quant mlx-4bit
llmfit plan "Qwen/Qwen3-4B-MLX-4bit" --context 8192 --target-tps 25 --json

# Run as a node-level REST API (for cluster schedulers / aggregators)
llmfit serve --host 0.0.0.0 --port 8787
```

`recommend` prints JSON by default. The fields, types, exit codes, and
stability rules for that document and for `llmfit bench --json` are in
[JSON output contract](json-output.md).

### REST API (`llmfit serve`)

`llmfit serve` starts an HTTP API that exposes the same fit/scoring data used by TUI/CLI, including filtering and top-model selection for a node.

```sh
# Liveness
curl http://localhost:8787/health

# Node hardware info
curl http://localhost:8787/api/v1/system

# Full fit list with filters
curl "http://localhost:8787/api/v1/models?min_fit=marginal&runtime=llamacpp&sort=score&limit=20"

# Key scheduling endpoint: top runnable models for this node
curl "http://localhost:8787/api/v1/models/top?limit=5&min_fit=good&use_case=coding"

# Search by model name/provider text
curl "http://localhost:8787/api/v1/models/Mistral?runtime=any"
```

Supported query params for `models`/`models/top`:

- `limit` (or `n`): max number of rows returned
- `perfect`: `true|false` (forces perfect-only when `true`)
- `min_fit`: `perfect|good|marginal|too_tight`
- `runtime`: `any|mlx|llamacpp|vllm|bitnetcpp`. On Apple Silicon, `llamacpp`
  returns GGUF rows estimated for llama.cpp (llama.cpp quantization, memory and
  throughput), not the MLX defaults
- `use_case`: `general|coding|reasoning|chat|multimodal|embedding`
- `provider`: provider text filter (substring)
- `search`: free-text filter across name/provider/size/use-case
- `sort`: `score|tps|params|mem|ctx|date|use_case`
- `include_too_tight`: include non-runnable rows (default `false` on `/top`, `true` on `/models`)
- `max_context`: per-request context cap for memory estimation
- `force_runtime`: `mlx|llamacpp|vllm|bitnetcpp` — override automatic runtime selection during analysis

Validate API behavior locally:

```sh
# spawn server automatically and run endpoint/schema/filter assertions
python3 scripts/test_api.py --spawn

# or test an already-running server
python3 scripts/test_api.py --base-url http://127.0.0.1:8787
```

### Contributing benchmarks (`bench --share`)

`llmfit bench` measures inference performance against a running provider
(Ollama, vLLM, Ferrum, LM Studio, MLX, or llama-server). Add `--json` for
the machine-readable document described in
[JSON output contract](json-output.md). vLLM and Ferrum are
distinguished by the `owned_by` identity in `/v1/models`; set `FERRUM_HOST` to
override Ferrum's default `http://localhost:8000` endpoint. LM Studio is
identified by its native `/api/v0/models` route, and only models it reports as
loaded are benchmarked (`LMSTUDIO_HOST`, `LMSTUDIO_API_KEY`). llama-server is
auto-detected on port 8080 via its `/props` endpoint (override with
`LLAMA_SERVER_HOST` for a full URL, or `LLAMA_SERVER_PORT`), or select it
explicitly with `--provider llamacpp`. Add `--share` to contribute your results
back to the project as a pull request — **no `gh` CLI and no account on a
third-party service required**:

```sh
# Benchmark every discovered model and open a PR with the results
llmfit bench --all --share

# Preview the exact JSON payloads without contacting GitHub
llmfit bench --all --share --dry-run

# Skip the confirmation prompt (e.g. for automation)
llmfit bench --all --share --yes

# Upload previously stored local benchmarks without benchmarking again
llmfit bench --share

# Benchmark what a cluster is serving, recording how it was laid out
llmfit --cluster bench some-model --provider vllm --tp 16 --interconnect "400GbE RoCE"
```

The cluster flags are described in
[Benchmarking a cluster](cluster.md#5-benchmarking-a-cluster).

**Every successful bench run is also saved locally** (under
`~/.local/share/llmfit/benchmarks/pending/` on Linux; override the location
with `LLMFIT_BENCH_STORE`), so skipping `--share` never discards data. These
local results appear at the top of the TUI leaderboard as “you (local)”, and
they feed back into the fit table: a model you benched shows your measured
tok/s instead of the estimate, and runs on trustworthy models (≥ 1B params,
dense) calibrate the formula estimates for **every other model** on the same
hardware (shown as “Calibrated ×N from your own llmfit bench run(s)” in the
estimate basis). Runs recorded on a different CPU/GPU configuration are
ignored.
Sharing later — `llmfit bench --share` on its own, or the share toggle in the
TUI — offers to contribute **all** stored benchmarks in a single PR; uploaded
files move to `.../benchmarks/shared/` so they are kept as history but never
submitted twice.

**Merged submissions ship in the next release.** Community files are embedded
into the binary at build time, so anyone on identical hardware (same CPU +
GPU) sees them on the benchmark page as `llmfit community` rows, gets
measured ✓ tok/s for those models, and gets calibrated estimates everywhere
else — a fresh install benefits before its user ever runs a benchmark. Trust
order everywhere: your own runs > llmfit community on identical hardware >
localmaxxing medians on matching presets > formula estimate.

#### Engines llmfit does not detect (`--provider openai_compat`)

Any other OpenAI-compatible server can be benchmarked by declaring what it is:

```sh
llmfit bench --provider openai_compat --url http://127.0.0.1:8080 \
  --engine-name my-engine --engine-version 1.0.0 \
  --engine-repo https://github.com/you/my-engine
```

`--url` is the base URL (llmfit adds `/v1/models` and `/v1/chat/completions`);
the model is picked from `/v1/models`, or by name if you pass one. The results
are labelled `name version` (e.g. `my-engine 1.0.0`) on the benchmark page,
one row per result, never averaged with other rows. They stay **out of the fit
table**: a declared engine never becomes a measured ✓ value or a calibration
anchor, locally or for the community, because its speed says nothing about the
runtimes llmfit estimates. The engine name cannot be one llmfit already knows
(`vllm`, `llama.cpp`, `LM Studio`, … compared without case or punctuation):
benchmark those with their own `--provider`.

Authentication uses the GitHub **device flow** (the same mechanism
`gh auth login` uses): llmfit prints a short code and a URL, you approve it in
your browser once, and the token is cached under `~/.config/llmfit/` for next
time. If a `GITHUB_TOKEN` or `GH_TOKEN` environment variable is set (or you use
CI), that token is used automatically and no browser step is needed. With
`--share`, credentials are resolved and verified **before** any benchmark
starts, so a missing or expired token fails fast instead of after minutes of
benching.

`--share` then forks the repo, commits one result file per stored submission
under `llmfit-core/data/community/<hardware>/`, and opens a pull request — or,
if you already have an open benchmark PR, **appends the new results to it**
instead of opening another. Submissions are idempotent: file names mirror your
local store, so retrying after a partial failure skips anything that already
landed. Nothing is submitted until you confirm, and `--dry-run` never touches
the network.

> Interactive login ships enabled — the public OAuth App client id is baked
> into the binary (the device flow needs no client secret, so this is safe by
> design). `LLMFIT_GH_CLIENT_ID` overrides it (e.g. when running a fork
> against your own OAuth App); set it to an empty string to disable
> interactive login entirely and rely on `GITHUB_TOKEN` / `GH_TOKEN`.

### Hardware overrides

Hardware autodetection can fail on some systems (e.g. broken `nvidia-smi`, VMs, passthrough setups), or you may want to evaluate model fit against different target hardware. Use `--memory`, `--ram`, and `--cpu-cores` to override detected values:

```sh
# Override GPU VRAM
llmfit --memory=32G

# Override system RAM
llmfit --ram=128G

# Override CPU core count
llmfit --cpu-cores=16

# Combine overrides to simulate target hardware
llmfit --memory=24G --ram=64G --cpu-cores=8 fit
llmfit --memory=24G --ram=64G system --json

# Works with all modes: TUI, CLI, and subcommands
llmfit --memory=24G --cli
llmfit --memory=24G fit --perfect -n 5
llmfit --ram=64G recommend --json
```

Accepted suffixes for `--memory` and `--ram`: `G`/`GB`/`GiB` (gigabytes), `M`/`MB`/`MiB` (megabytes), `T`/`TB`/`TiB` (terabytes). Case-insensitive. If no GPU was detected, `--memory` creates a synthetic GPU entry so models are scored for GPU inference. On unified-memory systems (Apple Silicon), `--ram` also updates VRAM; use `--memory` to override VRAM independently.

To reserve headroom instead of hardcoding a size, `--memory-percent` and `--ram-percent` take a percentage of the detected capacity (greater than 0, at most 100, fractions allowed):

```sh
# Leave 10% of VRAM for the desktop and runtime overhead
llmfit --memory-percent=90 recommend --json

# 90% of VRAM and 75% of system RAM
llmfit --memory-percent=90 --ram-percent=75 fit
```

`--memory-percent` scales every detected GPU by the same factor, so the multi-GPU total scales with it, and it errors if no VRAM was detected (use `--memory` there). Unlike the absolute overrides, the percentage flags describe this machine, so free VRAM and available RAM are kept and capped at the reduced capacity. On unified-memory systems `--ram-percent` also caps VRAM at the reduced shared pool, while `--memory-percent` leaves RAM alone. Each conflicts with its absolute counterpart.

### Hardware profiles

`--memory` / `--ram` / `--cpu-cores` fix capacity. They cannot answer “how fast on *that* box?” — tok/s needs memory bandwidth (and optionally fp16 TFLOPS). A **hardware profile** is a small JSON file that describes a whole machine. Pass it with `--profile` and every analysis command scores against that machine instead of the host you are sitting on.

#### Try a bundled profile (30 seconds)

```sh
llmfit hardware list
llmfit hardware show ryzen-ai-max-plus-395

llmfit --profile ryzen-ai-max-plus-395 fit -n 10
llmfit --profile ryzen-ai-max-plus-395 plan openai/gpt-oss-120b
llmfit --profile nvidia-rtx-4090 recommend --json
llmfit --profile apple-m3-max-128gb info "Qwen/Qwen3-4B-MLX-4bit"
```

#### Snapshot this machine

The usual way to create a user profile is to capture the box you are sitting on, including the bandwidth figures tok/s needs:

```sh
llmfit hardware save my-box
# Wrote ~/.local/share/llmfit/hardware/my-box.json
# Score models against it with: llmfit --profile my-box fit

llmfit hardware show my-box
llmfit --profile my-box fit -n 5
llmfit hardware list   # my-box origin is that path, not "bundled"
```

`--force` overwrites an existing user file, or writes a user file that shadows a bundled name. `--stdout` prints the profile JSON and does not write. `--profile` and `--cluster` are refused: save captures this machine, not a simulation or a cluster. `--memory` / `--ram` / `--cpu-cores` / percent flags **are** applied (corrected detection). On unified-memory hosts, VRAM is `total_ram_gb` and `gpu_vram_gb` is omitted, so `--memory` does not appear as discrete VRAM.

`--json` prints `{ path, written, shadows_bundled, warnings, profile }`. Combined with `--stdout`, `written` is `false` and no file is created.

#### Simulate unreleased (or any) hardware

You do not need the machine in front of you. For a hypothetical SKU that is not this host, write a profile by hand, validate it, then score models against it.

**1. See where user profiles live**

```sh
llmfit hardware path
# e.g. ~/.local/share/llmfit/hardware
# override with: LLMFIT_HARDWARE_PROFILES=/tmp/my-hw
```

**2. Write a profile** (file stem must match `"name"`; prefer `hardware save` for this machine)

```sh
mkdir -p "$(llmfit hardware path)"
cat > "$(llmfit hardware path)/m5ultra512.json" <<'EOF'
{
  "schema_version": 1,
  "name": "m5ultra512",
  "match": { "gpu_name_contains": "M5 Ultra" },
  "hardware": {
    "total_ram_gb": 512.0,
    "unified_memory": true,
    "gpu_memory_bandwidth_gbps": 1200.0,
    "ddr_bandwidth_gbps": 1200.0
  }
}
EOF
```

Or keep a one-off file and pass the path — no install needed:

```sh
llmfit --profile ./m5ultra512.json fit --json
```

**3. Validate, list, inspect**

```sh
llmfit hardware validate "$(llmfit hardware path)/m5ultra512.json"
llmfit hardware list
llmfit hardware show m5ultra512
```

**4. Score as if you owned that box**

```sh
llmfit --profile m5ultra512 fit -n 20
llmfit --profile m5ultra512 plan --quant Q4_K_M openai/gpt-oss-120b
llmfit --profile m5ultra512 recommend --json
```

| Field | Effect |
| --- | --- |
| `total_ram_gb` | Capacity (and VRAM when `unified_memory` is true) |
| `unified_memory` | Shared pool (Apple / APU) vs discrete GPU |
| `gpu_vram_gb` | VRAM of one discrete card; omit → the host's detected VRAM |
| `gpu_count` | Identical discrete cards (default 1) |
| `cpu_name`, `gpu_name` | The names llmfit reports on that machine; see below |
| `total_cpu_cores` | Logical CPU cores; omit → the host's detected count |
| `gpu_memory_bandwidth_gbps` | Decode / estimated tok/s |
| `ddr_bandwidth_gbps` | CPU / offload path |
| `gpu_compute_tflops_fp16` | Prefill / TTFT; omit → honest `null` |

A discrete-GPU profile should set `gpu_vram_gb`: without it the host's own VRAM is used, so the result describes neither machine. A 2× RTX 3090 workstation is:

```json
"hardware": {
  "total_ram_gb": 128.0,
  "unified_memory": false,
  "gpu_name": "NVIDIA GeForce RTX 3090",
  "gpu_vram_gb": 24.0,
  "gpu_count": 2,
  "gpu_memory_bandwidth_gbps": 936.0
}
```

**Measured speeds under a profile.** llmfit matches benchmark runs (your own and community submissions) to a machine by its CPU and GPU names. A profile replaces both, so runs measured on the host never calibrate the machine you are simulating. Set `cpu_name` and `gpu_name` to exactly what `llmfit system` prints on the profiled machine and community runs from it apply; leave them unset and the profile's name stands in, so estimates come from the profile's figures alone.

#### Managing profiles

```sh
llmfit hardware save <name>   # snapshot this machine (primary create path)
llmfit hardware save <name> --force
llmfit hardware save <name> --stdout
llmfit hardware list          # bundled + user
llmfit hardware list --json
llmfit hardware show <NAME>   # fields + what would change on this host
llmfit hardware validate <file>
llmfit hardware path
```

Bundled profiles are embedded in the binary. Your own live under `llmfit hardware path` (or `LLMFIT_HARDWARE_PROFILES`). Same `name` → user file wins. `list` / `show` / `validate` / `path` stay read-only; only `save` writes.

Loading **tolerates** unknown keys (forward-compatible). `hardware validate` **rejects** them so typos do not silently no-op:

```console
$ llmfit hardware validate ./my-workstation.json
FAIL  ./my-workstation.json: unknown key(s): hardware.gpu_bandwith_gbps
```

`--profile` conflicts with `--memory` / `--memory-percent` / `--ram` / `--ram-percent` / `--cpu-cores` (whole machine vs one field). An unresolvable profile is a hard error.

Full field list and bundled provenance: [`llmfit-core/data/hardware/README.md`](../llmfit-core/data/hardware/README.md).

Limitations today:

- `calibration[]` is stored for review but **not** applied to estimates (schema v1).
- `--profile` cannot combine with `--force-runtime` yet.
- `doctor` rejects `--profile` (it diagnoses *this* host). Use `hardware show` instead.
- `hardware save` rejects `--profile` and `--cluster` (it snapshots *this* host as a single-machine profile).

### Context-length cap for estimation

Use `--max-context` to cap context length used for memory estimation (without changing each model's advertised maximum context):

```sh
# Estimate memory fit at 4K context
llmfit --max-context 4096 --cli

# Works with subcommands
llmfit --max-context 8192 fit --perfect -n 5
llmfit --max-context 16384 recommend --json --limit 5
```

If `--max-context` is not set, llmfit will use `OLLAMA_CONTEXT_LENGTH` when available.

### Agent workload

A chat fit assumes the context you declare is roughly the context you use. A coding agent does not: every tool call appends the call and its result to the transcript, so the KV cache keeps growing while the weights stay put. A model that fits at the first prompt can run out of memory a few tool turns later.

Use `--agent-turns` and `--agent-turn-tokens` to size memory for the context the loop ends with. Both are required together and neither has a default, because they depend on the agent and the task:

```sh
# 10 tool turns, each adding about 2048 tokens (call plus result)
llmfit --agent-turns 10 --agent-turn-tokens 2048 fit --perfect -n 5
llmfit --agent-turns 10 --agent-turn-tokens 2048 recommend --json --limit 5
```

The context estimated is the default base (8192 tokens) plus `turns x tokens`, here 28672, and llmfit prints that assumption on stderr. It is a sizing assumption, not a measurement: `llmfit bench <model> --tool-calls` checks that a served model returns tool calls at all. The flags cannot be combined with `--max-context`, and they replace `OLLAMA_CONTEXT_LENGTH`. Either flag may sit before or after the subcommand. Subcommands that make no memory estimate (`plan`, `system`, ...) refuse them; `plan` takes its own `--context`. A model whose own window is shorter than the sized context gets a note saying so.

### Model library storage

Use `storage` to estimate SSD capacity for models you keep on disk and switch
between. It selects runnable models using the shared hardware fit analysis.
Each full catalog ID counts once; different repositories or format variants
remain distinct library entries.

```sh
# Top three models by fit score, with default storage allowances
llmfit storage --keep 3

# Conservative sizing: the largest three fitting models
llmfit --memory 128G --ram 128G --cpu-cores 18 \
  storage --keep 3 --selection largest --json

# Apply a hardware profile, context cap, and model search
llmfit --profile ryzen-ai-max-plus-395 --max-context 8192 \
  storage --search qwen --perfect --keep 3 --json

# Explicit allowances: 150 GB for OS/apps, 200 GB scratch, 20% free space
llmfit storage --keep 5 --os-reserve 150GB --scratch 200GB --headroom 20
```

Hardware flags (`--memory`, `--ram`, `--cpu-cores`, `--profile`) and
`--max-context` go **before** the subcommand. Capacity overrides retain the
host's backend and bandwidth; profiles apply their existing topology and
calculation settings. `OLLAMA_CONTEXT_LENGTH` supplies the context cap when
`--max-context` is absent.

| Option | Default | Meaning |
|---|---|---|
| `--keep N` | `3` | Maximum distinct catalog models to retain; must be positive |
| `--selection score\|largest` | `score` | Existing fit score ranking, or descending weight storage |
| `--os-reserve SIZE` | `100G` | Allowance for OS, apps, and other files |
| `--scratch auto\|SIZE` | `auto` | One largest-selected-model download; a size replaces this allowance |
| `--headroom PERCENT` | `15` | Percentage of suggested SSD capacity to leave free, 0–99 |
| `--perfect` | off | Only Perfect models; normally Good and Marginal also qualify |
| `--search QUERY` | none | Case-insensitive name, provider, or parameter-size filter |
| `--json` | off | Structured output; text is the default, CSV is unsupported |

The calculation uses each model's selected `best_quant`:

```text
library_gb          = sum(selected disk_size_gb)
download_scratch_gb = largest selected disk_size_gb, or the explicit allowance
need_gb             = os_reserve_gb + library_gb + download_scratch_gb
target_capacity_gb  = need_gb / (1 - headroom_percent / 100)
```

`minimum_ssd_gb` rounds `need_gb` up to the first suitable tier;
`suggested_ssd_gb` rounds `target_capacity_gb` up. The generic tiers are
256, 512, 1000, 2000, 4000, 8000, and 16000 **decimal GB**. For example, a
500 GB requirement fits a 512 GB minimum, but 15% free headroom increases
the suggested capacity to 1000 GB. These tiers are capacity categories;
availability depends on the device. The reserve and headroom are adjustable
planning policies, not measured requirements.

Storage sizes use decimal `M`/`MB`, `G`/`GB`, and `T`/`TB`; bare numbers are
GB. Explicit `MiB`, `GiB`, and `TiB` suffixes use binary bytes converted to
decimal GB: `1TB` is 1000 GB, `1TiB` is approximately 1099.51 GB. Suffixes
are case-insensitive. This storage parser intentionally differs from the
legacy hardware memory parser. Zero reserve and zero explicit scratch are
allowed. Calculations keep full precision before selecting a tier.

JSON contains `system` (the usual hardware summary) and `storage`, including
the selected `models`, `selection`, `keep_requested`, `selected_count`,
`eligible_count`, the numeric fields above, `minimum_ssd_gb`,
`suggested_ssd_gb`, `perfect`, `estimate_notice`, and `warnings`.
`scratch_policy` is `{"mode":"auto"}` or `{"mode":"fixed","size_gb":200.0}`.
Each model includes `name`, `best_quant`, `fit_level`, `runtime`, `score`,
`disk_size_gb`, and `effective_context_length`. By default, `fit_level` and
`runtime` use the core enum names (`Good`, `Mlx`, `LlamaCpp`, `Vllm`); pass
`--codes` with `--json` to get machine codes with `fit_label` and
`runtime_label` instead.

When fewer than N models qualify, the report includes the available models
and a warning. When none qualify, weights and scratch are zero, `need_gb`
contains only the reserve, and both SSD recommendations are null. When a
requirement exceeds the largest tier, the affected recommendation is null
with a warning; an undersized drive is never recommended. These reports exit
successfully. Invalid storage sizes, selection data, or output options exit
1 and use the usual JSON error envelope when `--json` is set; malformed CLI
syntax exits 2. Hardware/profile errors retain the existing CLI behavior.

Weights are approximate and include all MoE experts. Existing catalog
quantization estimates are reused; actual downloaded artifacts, auxiliary
files, and runtime caches may differ. Installed models still count toward
the total. The command models one library copy with sequential model use;
it does not scan free disk space, download files, estimate concurrent
serving capacity, or calculate storage replicated across cluster nodes.
Automatic scratch covers one comparable extra download; use an explicit
allowance for larger future models or conversion caches.

### JSON output

Add `--json` to any subcommand for machine-readable output:

```sh
llmfit --json system     # Hardware specs as JSON
llmfit --json fit -n 10  # Top 10 fits as JSON
llmfit recommend --json  # Top 5 recommendations (JSON is default for recommend)
llmfit plan "Qwen/Qwen2.5-Coder-0.5B-Instruct" --context 8192 --json
```

`fit`, `recommend`, and `info` print `fit_level`, `run_mode`, `runtime`, and
`capabilities` as display strings (`Good`, `GPU`). The REST API and MCP use
machine codes (`good`, `gpu`) on those keys. Add `--codes` to get the codes
from the CLI too; the display text stays under `fit_label`, `run_mode_label`,
and `runtime_label`. The display strings are deprecated: the next major
release prints the codes by default. See
[JSON output contract](json-output.md#cli-display-strings).

```sh
llmfit --json fit -n 10 --codes
```

`concurrency --json`, `plan --json`, and `storage --json` print `fit_level`,
`run_mode`, `target_fit`, and `runtime` as Rust variant names (`TooTight`,
`Gpu`, `LlamaCpp`), a third vocabulary. These are deprecated too. Add `--codes`
to get the same machine codes and companion `*_label` keys as `fit` (see
[JSON output contract](json-output.md#cli-display-strings)).

`plan` JSON includes stable fields for:
- request (`context`, `quantization`, `target_tps`)
- `disk_size_gb`: estimated weight storage in decimal GB at the planned quantization
- estimated minimum/recommended hardware
- per-path feasibility (`gpu`, `cpu_offload`, `cpu_only`)
- upgrade deltas

`disk_size_gb` excludes KV cache, inference buffers, and download scratch.
MoE models include all stored experts. `fit`, `recommend`, and `info` report
disk size at their selected `best_quant`; `plan` uses `--quant` or the model's
catalog default. `--quant` accepts any label the estimator has a sizing rule
for — the K-quant ladder, the `mlx-*`, `AWQ-*`, `GPTQ-*` and `AutoRound-*`
families, plus native formats such as `NVFP4`, `I2_S`, `TQ2_0` and the `UD-Q*`
variants. A label without a sizing rule is rejected rather than silently priced
as a default 4-bit; that includes the catalog labels `AutoRound-2bit` and
`GPTQ-Int2`, which keep their existing fallback sizing in every surface.
Compare the same quantization when comparing these outputs. The estimate uses
the existing parameter-count and quantization formula, so actual downloaded
files and auxiliary assets can differ.

---
