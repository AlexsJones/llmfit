# llmfit REST API Guide

This document is for agent/client builders integrating with `llmfit serve`.

## Purpose

`llmfit serve` exposes node-local model fit analysis (same core data used by TUI/CLI) over HTTP and serves a local web dashboard.

Primary use case:
- Query each node in a cluster for top runnable models.
- Aggregate externally (scheduler/controller/UI) for placement decisions.

## Start the server

```sh
llmfit serve --port 8787
```

Global flags still apply:

```sh
llmfit --memory 24G --ram 64G --cpu-cores 16 --max-context 8192 serve --port 8787
```

Hardware overrides (`--memory`, `--ram`, `--cpu-cores`) are reflected in API responses, making the server report the overridden values instead of the detected hardware.

## Base URL

Default local base URL:

```text
http://127.0.0.1:8787
```

To expose outside localhost, pass `--host 0.0.0.0`.

### Unix domain socket

For same-host consumers that should not touch the network at all (e.g. a
sidecar in a `hostNetwork` Kubernetes pod, where a TCP bind would land on the
node's loopback), listen on a Unix socket instead:

```sh
llmfit serve --unix-socket /run/llmfit/llmfit.sock
```

The socket is created with mode `0660`; a stale socket file from a previous
instance is replaced automatically. All HTTP endpoints are identical:

```sh
curl --unix-socket /run/llmfit/llmfit.sock http://localhost/api/v1/system
```

`--unix-socket` conflicts with `--host`/`--port` and is unix-platforms only.

If you are building from source and want the dashboard embedded in `llmfit`, build web assets first:

```sh
cd llmfit-web && npm ci && npm run build
```

## Endpoints

### `GET /`
Web dashboard entrypoint (same-origin UI for fit exploration).

### `GET /health`
Liveness probe.

Example response:

```json
{
  "status": "ok",
  "node": {
    "name": "worker-1",
    "os": "linux"
  }
}
```

---

### `GET /api/v1/system`
Returns node identity + detected hardware.

Example response shape:

```json
{
  "node": {
    "name": "worker-1",
    "os": "linux"
  },
  "system": {
    "total_ram_gb": 62.23,
    "available_ram_gb": 41.08,
    "cpu_cores": 14,
    "cpu_name": "Intel(R) Core(TM) Ultra 7 165U",
    "has_gpu": false,
    "gpu_vram_gb": null,
    "gpu_available_gb": null,
    "gpu_name": null,
    "gpu_count": 0,
    "unified_memory": false,
    "backend": "CPU (x86)",
    "gpus": []
  },
  "profile": null
}
```

`profile` is the name of the hardware profile the server was started with (`llmfit serve --profile <name>`), or `null` when it describes the machine it runs on.

`gpu_available_gb` is the VRAM free right now, pooled across discrete GPUs (from `nvidia-smi memory.free` and amdgpu's `mem_info_vram_used`); each `gpus[]` entry carries its own `free_vram_gb`. Both are `null` when a backend does not report it (Intel, Windows, older drivers) or after a hardware override. On Apple Silicon `gpu_available_gb` is instead Metal's wiring cap for the unified pool. `plan` grades GPU run paths against the free figure when it is known and against total VRAM otherwise.

Each `gpus[]` entry also has `pcie_links`, one per card: its `nvidia-smi` `index`, the negotiated `generation` and `width`, and the card's `max_generation` and `max_width`. NVIDIA links come from `nvidia-smi`; AMD and discrete Intel links come from Linux sysfs, with the width only and no `index`. It is empty when not detected (Intel integrated GPUs, other platforms, older drivers). GPUs lower the generation at idle, so only a `width` below `max_width` means a narrow link.

---

### `GET /api/v1/models`
Returns filtered/sorted model-fit rows for this node.

Envelope shape:

```json
{
  "node": { "name": "worker-1", "os": "linux" },
  "system": { "...": "..." },
  "total_models": 23,
  "returned_models": 10,
  "filters": { "...": "echo of query state" },
  "models": [
    {
      "name": "Qwen/Qwen2.5-Coder-7B-Instruct",
      "provider": "Qwen",
      "parameter_count": "7B",
      "params_b": 7.0,
      "context_length": 32768,
      "usable_context": 32768,
      "effective_context_length": 8192,
      "use_case": "Coding",
      "category": "Coding",
      "release_date": "2025-03-14",
      "is_moe": false,
      "fit_level": "good",
      "fit_label": "Good",
      "run_mode": "gpu",
      "run_mode_label": "GPU",
      "score": 86.5,
      "score_components": {
        "quality": 87.0,
        "speed": 81.2,
        "fit": 90.1,
        "context": 88.0
      },
      "estimated_tps": 42.5,
      "estimate_confidence": "estimated",
      "estimate_confidence_label": "estimated",
      "prefill_tps": 812.3,
      "ttft_ms": 10.1,
      "runtime": "llamacpp",
      "runtime_label": "llama.cpp",
      "best_quant": "Q5_K_M",
      "memory_required_gb": 5.8,
      "memory_available_gb": 12.0,
      "utilization_pct": 48.3,
      "notes": [],
      "gguf_sources": [],
      "capabilities": ["tool_use"],
      "capability_ids": ["tool_use"],
      "license": "apache-2.0",
      "supports_tp": [1, 2, 4],
      "installed": false,
      "disk_size_gb": 5.1,
      "ollama_name": "qwen2.5-coder:7b-instruct",
      "estimate_basis": {
        "method": "roofline",
        "gpu_bandwidth_gbps": 320.0,
        "ddr_bandwidth_gbps": null,
        "local_calibration": null,
        "efficiency": 0.85,
        "assumed_context": 8192
      },
      "verify_command": "llama-bench -m <path-to-Q5_K_M-gguf> -ngl 99 -p 512 -n 128",
      "measured_tps": null
    }
  ]
}
```

The three context fields answer different questions:

- `context_length` — the model's native window, as advertised upstream.
- `usable_context` — how much of that window actually fits in this node's
  available memory alongside the weights. Use this one to pick a runtime `-c`.
- `effective_context_length` — the context the `memory_required_gb` and
  `estimated_tps` figures on this row were computed at. Defaults to
  `min(context_length, 8192)`; set by `max_context` when supplied.

The envelope also carries these fields, now at parity with `llmfit fit --json`
(both frontends serialize through one shared function):

- `installed` — whether the model was found in a local runtime provider. `llmfit serve` probes providers in the background (at startup, after a finished download, and when a request finds the result older than 30 seconds), so a model pulled or removed outside the server shows up within one refresh after that; it is `false` everywhere until the first probe finishes.
- `disk_size_gb` — estimated on-disk size at `best_quant`.
- `capability_ids` — machine-readable capability ids (snake_case); mirrors
  `capabilities` here. Note `llmfit fit --json` overloads its `capabilities`
  key with human labels (e.g. `"Tool Use"`) — that overload is CLI-only and
  slated for deprecation.
- `ollama_name` — the `ollama pull` tag for this model, when derivable.
- `estimate_basis` — how `memory_required_gb`/`estimated_tps` were derived
  (bandwidths, efficiency, assumed context), for reproducibility.
- `estimate_confidence` / `estimate_confidence_label` — how much to trust
  `estimated_tps`, most to least trustworthy: `measured_local` (your own
  `llmfit bench` runs), `measured_community` (llmfit community submissions
  or localmaxxing.com data on matching hardware), `calibrated` (a formula
  estimate scaled by a correction factor from benchmark runs on this exact
  hardware), `estimated` (a bare formula estimate), `unsupported` (no
  estimate — the model needs a runtime llmfit can't model). See
  `measured_tps`/`estimate_basis.local_calibration` for the data each level
  is derived from.
- `prefill_tps` / `ttft_ms` — estimated prompt-processing throughput
  (tok/s) and time-to-first-token (ms) for a prompt of
  `effective_context_length` tokens. Prefill is compute-bound, not
  bandwidth-bound, so both are `null` — not `0.0` — unless the system's GPU
  compute throughput is known. A `null` here means "not estimated", never
  "instant" or "stalled".
- `verify_command` — a `llama-bench` invocation measuring the same throughput
  this row estimates (llama.cpp GPU / CPU-only runs; `null` otherwise).
- `measured_tps` — a recorded benchmark result if one exists, else `null`.

Note on vocabulary: `fit_level`, `run_mode`, and `runtime` here are stable
machine codes (e.g. `"good"`, `"gpu"`, `"llamacpp"`), with the human string
under the paired `*_label` key. `llmfit fit --json` emits the human string
directly under those same keys — a CLI-only legacy overload.
`estimate_confidence` follows the same convention (machine code, paired
`estimate_confidence_label`) in both frontends.

### A note on `best_quant`

`best_quant` is normally the llama.cpp/GGUF quant llmfit picked for this
hardware (e.g. `"Q5_K_M"`). It is `null` when the model's own repo name
declares a native low-precision format (NVFP4/MXFP4) that a GGUF quant
label doesn't apply to — the row's `notes` array carries the explanation
in that case. It's never a GGUF label misattributed to a non-GGUF repo.

---

### Catalog sanitization

`/api/v1/models` never returns speculative-decoding draft heads
(EAGLE/DFlash/DSpark naming), entries whose name implies a wildly different
parameter count than their declared size, or other catalog rows llmfit
can't score honestly — they're demoted out of fit ranking, not deleted, so
this is invisible unless you were expecting a specific draft-head repo to
show up as a standalone model. If you maintain your own filtering on top of
`llmfit fit --json` output today, you can likely delete that workaround.

---

### `GET /api/v1/models/top`
Key scheduling endpoint. Same schema as `/api/v1/models`, but defaults to top 5 runnable entries.

Important behavior:
- Defaults `limit=5`.
- Excludes `too_tight` rows unless explicitly overridden (and top endpoint still keeps runnable semantics).

---

### `GET /api/v1/models/{name}`
Path-constrained search. Equivalent to a text search scoped by `{name}`.

Useful for:
- Client-side drilldown after selecting a model family.

---

### `GET /api/v1/concurrency`
Concurrent-session capacity for one model: the same estimate as
`llmfit concurrency <model> --json`. It is a memory-capacity ceiling (how many
sessions fit resident at once), not a throughput figure under load.

Query parameters:
- `model` (required): exact catalog name, case-insensitive.
- `quant`: weight quantization (e.g. `Q4_K_M`); defaults to the model's best fit.
- `kv_quant`: `fp16|fp8|q8_0|q4_0|tq` (default `fp16`).
- `context`: report one context instead of the 4k-256k ladder (tokens).
- `users`: also report the largest context that fits this many sessions.
- `ram_gb`, `vram_gb`, `cpu_cores`: hardware overrides, as on `/api/v1/system`.

```json
{
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "run_mode": "gpu",
  "fit_level": "perfect",
  "target_users": 8,
  "max_context_for_target": 32768,
  "estimate": {
    "pool_gb": 24.0,
    "weights_resident_gb": 5.1,
    "kv_budget_gb": 18.9,
    "quant": "Q4_K_M",
    "kv_quant": "fp16",
    "native_context": 32768,
    "ladder": [
      { "requested_context": 4096, "effective_context": 4096, "clamped": false, "per_session_kv_gb": 0.22, "max_sessions": 85 }
    ]
  }
}
```

`run_mode` and `fit_level` use the same codes as `/api/v1/models`.

---

### `GET /api/v1/storage`
Disk needed to keep a library of runnable models, used one at a time: the same
estimate as `llmfit storage --json --codes`, returned as `{ "system": ..., "storage": ... }`.

Query parameters (defaults match the CLI):
- `keep`: number of distinct runnable models to keep (default `3`).
- `selection`: `score` (highest-ranked, default) or `largest` (largest weight storage).
- `os_reserve`: space for the OS, apps and other files (default `100G`; decimal GB, `GiB`/`TiB` are binary).
- `scratch`: `auto` (default, the largest selected model) or a size; `0` disables it.
- `headroom`: percent of the suggested SSD to keep free, `0`-`99` (default `15`).
- `perfect`: `true` to select only Perfect fits (otherwise Perfect, Good and Marginal).
- `search`: narrow the candidates by name, provider or parameter size.
- `max_context`, `ram_gb`, `vram_gb`, `cpu_cores`: as on `/api/v1/models`.

The `storage` object carries `models` (name, best quant, fit level, runtime,
score, disk size, context), `library_gb`, `download_scratch_gb`, `need_gb`,
`target_capacity_gb`, `minimum_ssd_gb`, `suggested_ssd_gb` and `warnings`.
`fit_level` and `runtime` use the same codes as `/api/v1/models`, with the
display text under `fit_label` and `runtime_label`.

## Query parameters

Supported on `/api/v1/models` and `/api/v1/models/top` (also `/api/v1/models/{name}`):

- `limit` (or alias `n`): max rows returned.
- `perfect`: `true|false` (when `true`, only perfect fits).
- `min_fit`: `perfect|good|marginal|too_tight`.
- `runtime`: `any|mlx|llamacpp|vllm|bitnetcpp`. On Apple Silicon (Metal with
  unified memory), `llamacpp` returns GGUF rows estimated for llama.cpp —
  `best_quant`, memory and throughput are the llama.cpp figures — while MLX-only
  rows stay under `mlx`.
- `use_case`: `general|coding|reasoning|chat|multimodal|embedding`.
- `provider`: provider substring filter.
- `license` accepts a comma-separated list such as `mit,apache-2.0`. A model matches if any listed license matches, ignoring case. Models with no license are excluded when this filter is set.
- `search`: free-text filter (name/provider/params/use-case/category).
- `sort`: `score|tps|params|mem|ctx|date|use_case`.
- `include_too_tight`: `true` includes unrunnable (`too_tight`) rows even when `min_fit` is not given; `false` drops them even with `min_fit=too_tight`. With neither parameter, `/models` returns rows from `marginal` up; `/models/top` never returns `too_tight` rows.
- `max_context`: per-request context cap used by memory estimation.
- `force_runtime`: `mlx|llamacpp|vllm|bitnetcpp` — override automatic runtime selection during analysis (e.g. get llama.cpp recommendations on Apple Silicon instead of MLX).

## Error handling

Invalid filter values return HTTP 400:

```json
{
  "error": "invalid min_fit value: use perfect|good|marginal|too_tight"
}
```

Server errors return HTTP 500 with `{"error": "..."}`.

## Client integration recommendations

### 1) Polling pattern for schedulers
For each node agent:
1. Call `/health`.
2. Call `/api/v1/system`.
3. Call `/api/v1/models/top?limit=K&min_fit=good`.
4. Attach node metadata and forward to your central scheduler.

### 2) Conservative placement defaults
For production placement, prefer:

```text
min_fit=good
include_too_tight=false
sort=score
limit=5..20
```

### 3) Per-workload targeting
Examples:
- Coding workloads: `use_case=coding`
- Embedding workloads: `use_case=embedding`
- Runtime constrained to llama.cpp fleet: `runtime=llamacpp`

### 4) Stable parsing
Treat unknown fields as forward-compatible additions:
- Parse required fields you depend on.
- Ignore unknown fields.

## Curl examples

```sh
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/api/v1/system
curl "http://127.0.0.1:8787/api/v1/models?limit=20&min_fit=marginal&sort=score"
curl "http://127.0.0.1:8787/api/v1/models/top?limit=5&min_fit=good&use_case=coding"
curl "http://127.0.0.1:8787/api/v1/models/Mistral?runtime=any"
curl "http://127.0.0.1:8787/api/v1/concurrency?model=Qwen/Qwen2.5-7B-Instruct&users=8"
curl "http://127.0.0.1:8787/api/v1/storage?keep=5&selection=largest&os_reserve=200G"
```

---

## MCP Server Mode

llmfit can run as an MCP (Model Context Protocol) server over stdio, making it discoverable by AI agents (Claude, Cursor, etc.).

### Start the MCP server

```sh
llmfit serve --mcp
```

Global hardware overrides still apply:

```sh
llmfit --memory 24G --ram 64G serve --mcp
```

### MCP client configuration

Add to your MCP client config (e.g. `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "llmfit": {
      "command": "llmfit",
      "args": ["serve", "--mcp"]
    }
  }
}
```

### Available tools

| Tool | Description | Parameters |
|------|-------------|------------|
| `get_system_specs` | Node hardware info (RAM, GPU, CPU) | None |
| `recommend_models` | Top models for this hardware | `limit?`, `use_case?`, `min_fit?`, `runtime?`, `license?`, `sort?` |
| `search_models` | Free-text model search | `query`, `limit?` |
| `plan_hardware` | Hardware requirements for a model | `model`, `context?`, `quant?`, `target_tps?`, `kv_quant?` |
| `estimate_storage` | SSD size for a library of runnable models, same as `GET /api/v1/storage` | `keep?`, `selection?`, `os_reserve?`, `scratch?`, `headroom?`, `perfect?`, `search?` |
| `get_runtimes` | Installed inference runtimes | None |
| `get_installed_models` | Models in local runtimes | None |
| `estimate_concurrency` | Sessions that fit per context length, or the largest context for a user count | `model`, `quant?`, `kv_quant?`, `context?`, `users?` |
| `get_model_info` | One model's details and fit, by name or a part of it that matches one model | `model` |

`plan_hardware` and `POST /api/v1/plan` return the shared plan estimate,
including `disk_size_gb`: estimated weight storage in decimal GB at the
resolved `quantization`. This excludes KV cache, inference buffers, and
download scratch. `fit_level`, `run_mode` and `target_fit` are machine codes
(`too_tight`, `cpu_offload`), with the display text under `fit_label`,
`run_mode_label` and `target_fit_label`. `llmfit plan --json --codes` returns
the same document. Earlier releases sent Rust variant names here and in the
storage estimate (`TooTight`, `CpuOffload`, `LlamaCpp`).

---

## NATS Event Publishing

When built with the `nats` feature, llmfit can publish hardware and model events to NATS for integration with coordination systems (e.g. Sympozium membrane).

### Build with NATS support

```sh
cargo build --features nats
```

### Enable event publishing

```sh
llmfit serve --send-events --nats-url nats://localhost:4222
llmfit serve --mcp --send-events  # also works with MCP mode
```

The `NATS_URL` environment variable is also supported.

### Event subjects

Events are published to `llmfit.{event_type}.{hostname}`:

| Subject | Trigger | Payload |
|---------|---------|---------|
| `llmfit.system.{hostname}` | Startup + every 60s | System hardware specs |
| `llmfit.fit.{hostname}` | After fit analysis | Model fit summary |
| `llmfit.plan.{hostname}` | After plan estimate | Plan estimate |
| `llmfit.runtimes.{hostname}` | Startup + on query | Runtime availability |
| `llmfit.installed.{hostname}` | Startup + on query | Installed models |

### Event envelope

All events are wrapped in a common envelope:

```json
{
  "timestamp": "1747058400",
  "hostname": "worker-1",
  "event_type": "system",
  "version": "1",
  "data": { ... }
}
```

### Subscribe to events

```sh
nats sub 'llmfit.>'                    # all events from all nodes
nats sub 'llmfit.system.>'             # system specs from all nodes
nats sub 'llmfit.system.worker-1'      # system specs from specific node
```

---

## Versioning notes

Current API prefix is `v1`.

If you build long-lived clients, pin to `/api/v1/...` and validate behavior with the local test script in `scripts/test_api.py`.
