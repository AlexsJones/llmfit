# Cluster mode

Check which models fit across several machines before you launch anything: a homelab of DGX Sparks, a few multi-GPU servers running Ray and vLLM, or the GPU nodes of a Kubernetes cluster.

[← Back to README](../README.md) · [CLI & automation](cli.md) · [How it works](how-it-works.md)

> **Preview.** Cluster mode is new. If you run Ray, please help by [opening an issue](https://github.com/AlexsJones/llmfit/issues/new) with the output of `curl <dashboard>/nodes?view=summary` (add `-H "Authorization: Bearer $RAY_AUTH_TOKEN"` if your dashboard needs a token, and redact hostnames or IPs you'd rather not share).

> **Whole GPUs only, for now.** Cluster planning gives each model, replica and shard whole GPUs. It does not plan fractions of a GPU (MIG slices, time-slicing or MPS replicas) and never puts two models on the same GPU. See [Limits today](#limits-today).

## Why this is useful

- **Know before you launch.** Find out whether a model fits across your machines before you spend an hour starting vLLM on them.
- **Catch splits vLLM would refuse.** Most models can't be split 3 ways. On 3 × DGX Spark, llmfit tells you how many GPUs each model can actually use, and when a model needs every node it plans tensor parallelism inside each node and pipeline parallelism across nodes, the way vLLM runs it, instead of you finding out from a vLLM startup crash.
- **One file you can review.** Ray discovery writes a single `cluster.toml` with every node's GPUs, VRAM, RAM and cores, so you don't have to tally them up by hand.
- **Works with what you already run, and changes nothing.** llmfit reads Ray's dashboard or your Kubernetes nodes once, at setup, and plans a fit. vLLM is the default; `--engine sglang` names SGLang. It never launches, schedules or changes anything on the cluster.

## Contents

1. [Homelab: 3 × DGX Spark discovered through Ray](#1-homelab-3--dgx-spark-discovered-through-ray)
2. [A hand-written cluster.toml, without Ray](#2-a-hand-written-clustertoml-without-ray)
3. [Kubernetes: the GPUs that are free right now](#3-kubernetes-the-gpus-that-are-free-right-now)
4. [Switching cluster mode on and off](#4-switching-cluster-mode-on-and-off)
5. [Benchmarking a cluster](#5-benchmarking-a-cluster)
6. [Reference](#reference)
7. [Limits today](#limits-today)

> **About the output below.** Every block was captured from a real `llmfit` build. Ray discovery was run against a mock Ray Dashboard that serves a `/nodes?view=summary` response in Ray's format and requires a token, so the hostnames, IPs and the `120 GB` VRAM value are example inputs, not measurements. Config paths are shortened to `~`. The tok/s lines are llmfit's own estimates, not benchmarks. Long output is trimmed where marked with `…`.

---

## 1. Homelab: 3 × DGX Spark discovered through Ray

### Discover the cluster

**What you run.** Point `cluster init` at the Ray Dashboard (port 8265 by default). If your cluster uses Ray token authentication, llmfit picks the token up the same way Ray does: `RAY_AUTH_TOKEN`, then the file in `RAY_AUTH_TOKEN_PATH`, then `~/.ray/auth_token`.

```
$ llmfit cluster init --ray-url http://172.30.0.2:18265
⚠️  Ray Dashboard at http://172.30.0.2:18265 uses plain HTTP to a non-local host. The dashboard accepts job submissions and any Ray auth token is sent unencrypted; prefer https://, an SSH tunnel (`ray dashboard`) or a private network.
Error: could not initialize cluster from --ray-url 'http://172.30.0.2:18265': Ray API request to http://172.30.0.2:18265/nodes?view=summary was rejected (401): the dashboard requires a token; set RAY_AUTH_TOKEN or RAY_AUTH_TOKEN_PATH, or run `ray get-auth-token`
```

The dashboard needs a token, so provide one and run it again:

```
$ export RAY_AUTH_TOKEN_PATH=~/.ray/auth_token   # or set RAY_AUTH_TOKEN directly
$ llmfit cluster init --ray-url http://172.30.0.2:18265
⚠️  Ray Dashboard at http://172.30.0.2:18265 uses plain HTTP to a non-local host. …
Cluster configured: 3 nodes, 0 GB total VRAM
⚠️  Ray did not report per-GPU VRAM for some GPU nodes; the saved config has gpu_vram_gb = 0 for them.
   Pass --memory <per-GPU VRAM> with `--cluster`, set gpu_vram_gb per node in the cluster config, or re-run `llmfit cluster init` interactively.
```

`ray get-auth-token` prints the token Ray uses on the machine you run it on (see Ray's [token authentication guide](https://docs.ray.io/en/latest/ray-security/token-auth.html)), so run it where the cluster's token lives. The token is only sent in the request's `Authorization` header. It is never written to `cluster.toml` or printed. The plain-HTTP warning appears whenever discovery uses `http://` to anything other than localhost.

**What you see.** A `cluster.toml` in your config directory (`~/.config/llmfit/cluster.toml` on Linux, `~/Library/Application Support/llmfit/cluster.toml` on macOS, `%APPDATA%\llmfit\cluster.toml` on Windows):

```toml
version = 1
name = "3-node cluster"
head_ip = "172.30.0.2"
ray_port = 18265

[[nodes]]
hostname = "spark-1"
ip = "172.30.0.2"
gpu_name = "NVIDIA GB10"
gpu_vram_gb = 0.0
total_ram_gb = 128.0
cpu_cores = 20
gpu_count = 1
unified_memory = false
is_head = true

[[nodes]]
hostname = "spark-2"
# … spark-2 and spark-3 look the same
```

Ray reports each node's GPU count, CPU cores, RAM and, from its per-GPU stats, the GPU model. When a card also reports its total memory (most discrete NVIDIA GPUs do), llmfit fills in `gpu_vram_gb` too. In this mock the GB10s report a name but no memory total, as a unified-memory part may, so VRAM is left at 0 for you to fill in.

**How it helps.** You get one file listing what Ray sees, and you can correct it before trusting any result. For the Sparks, set the VRAM you want vLLM to use per GPU and mark the memory as unified:

```toml
gpu_vram_gb = 120.0        # your choice per GPU; example value
unified_memory = true
backend = "cuda"           # silences the "unspecified backend" warning
```

```
$ llmfit cluster status

  Cluster: 3-node cluster
  Nodes:   3

    spark-1 (HEAD) — 172.30.0.2 | NVIDIA GB10 | 1× GPU | 120 GB VRAM | 128 GB RAM | 20 cores
    spark-2 (WORKER) — 172.30.0.12 | NVIDIA GB10 | 1× GPU | 120 GB VRAM | 128 GB RAM | 20 cores
    spark-3 (WORKER) — 172.30.0.13 | NVIDIA GB10 | 1× GPU | 120 GB VRAM | 128 GB RAM | 20 cores

  Totals:
    GPUs:     3
    VRAM:     360 GB
    RAM:      384 GB
    CPUs:     60 cores
```

### Check what fits

**What you run.** Add `--cluster` to `fit`, `info` or the other analysis commands. To look at one model, use `info`.

**What you see.** For each model, llmfit picks the largest tensor-parallel size vLLM will accept whose shards fit: TP=3 across all three Sparks if it can, otherwise TP=2 or TP=1. vLLM shards attention heads evenly across ranks, so 64 heads can't be split 3 ways. Qwen3-32B therefore runs on 2 of the 3 GPUs:

```
$ llmfit --cluster info Qwen/Qwen3-32B
📡 Using cluster config: 3 nodes, 360 GB total VRAM
…
Fit Analysis:
  Status: 🟢 Perfect
  Run Mode: TP
  Memory Utilization: 9.0% (21.5 / 240.0 GB)
Notes:
  Context capped at 8192 tokens for estimation (model supports up to 40960; use --max-context to override)
  Cluster: tensor-parallel via vLLM (TP=2), one shard per GPU on 2 of 3 GPUs; TP=3 invalid for this model (64 attention heads not divisible by 3)
…
```

A model whose heads do split 3 ways uses every GPU:

```
$ llmfit --cluster info zai-org/glm-edge-4b-chat
…
Notes:
  Cluster: tensor-parallel via vLLM (TP=3), one shard per GPU across 3 GPUs on 3 nodes
…
```

A model that only fits once it's spread over all three Sparks, but can't be split 3 ways, runs as a pipeline instead: each Spark holds a third of the layers (TP=1, PP=3), so the head count no longer matters. Layers are split the way vLLM does by default, and the busiest stage, which also holds the embedding or the LM head, has to fit one card. The memory figures are for that stage:

```
$ llmfit --cluster info Qwen/Qwen3-Coder-480B-A35B-Instruct
📡 Using cluster config: 3 nodes, 360 GB total VRAM
…
  Baseline Est. Speed: 7.8 tok/s
…
Fit Analysis:
  Status: 🟡 Good
  Run Mode: PP
  Memory Utilization: 79.9% (95.8 / 120.0 GB)
…
Notes:
  Context capped at 8192 tokens for estimation (model supports up to 262144; use --max-context to override)
  Cluster: pipeline-parallel via vLLM (TP=1, PP=3), one stage per node, 3 GPUs on 3 nodes; TP=3 invalid for this model (8 KV heads neither divisible by nor a divisor of 3)
  Pipeline stages hold 21/21/20 of 62 layers; the busiest (stage 1) needs 95.8 GB of its 120.0 GB, so memory figures are per stage
  PP speed: one stream passes through every stage in turn, so it does not scale with node count; includes an uncalibrated 1 ms placeholder for each of 2 node hops (see #1227)
  Baseline estimated speed: 7.8 tok/s
```

A pipeline doesn't make one stream faster: each token still passes through every stage in turn, and every node boundary adds a hop. The tok/s is the single-GPU estimate for the whole model minus a flat per-hop cost. That cost is a placeholder until it is measured (#1227).

A model is refused only when no layout llmfit models fits: here the TP=3 split vLLM refuses would hold it, but the busiest pipeline stage is larger than one card:

```
$ llmfit --cluster info QuantTrio/DeepSeek-V3.1-AWQ-Lite
📡 Using cluster config: 3 nodes, 360 GB total VRAM
…
  Baseline Est. Speed: - (layout refused)
…
Fit Analysis:
  Status: 🔴 Too Tight
  Run Mode: TP
  Memory Utilization: 95.4% (343.3 / 360.0 GB)
…
Notes:
  Context capped at 8192 tokens for estimation (model supports up to 163840; use --max-context to override)
  TP=3 invalid for this model (128 attention heads not divisible by 3) and no smaller valid split or one-stage-per-node pipeline fits; needs a layout llmfit does not model
…
```

With `--json`, every cluster fit carries `tp_size` and `pp_size` (the split it uses; `pp_size` is `1` for a single-stage layout and `null` outside cluster mode), and a refused one carries a `layout_refusal` you can script against instead of parsing the note. `reason` is `attention_heads_not_divisible` or `kv_heads_not_divisible`, and `requires` is `unmodelled`. Earlier releases emitted `pipeline_parallel` for `layout_refusal.requires`. A refused layout has no speed: the `fit` table and `info` show `-` instead of a tok/s figure, no measured tok/s is attached, and in JSON `estimated_tps` stays a number, `0.0`, with `measured_tps` set to `null`:

```
$ llmfit --cluster --json info Qwen/Qwen3-Coder-480B-A35B-Instruct | jq '.models[0] | {name, fit_level, tp_size, pp_size, layout_refusal}'
{
  "name": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
  "fit_level": "Good",
  "tp_size": 1,
  "pp_size": 3,
  "layout_refusal": null
}
$ llmfit --cluster --json info QuantTrio/DeepSeek-V3.1-AWQ-Lite | jq '.models[0] | {name, fit_level, tp_size, pp_size, layout_refusal}'
{
  "name": "QuantTrio/DeepSeek-V3.1-AWQ-Lite",
  "fit_level": "Too Tight",
  "tp_size": null,
  "pp_size": null,
  "layout_refusal": {
    "message": "TP=3 invalid for this model (128 attention heads not divisible by 3) and no smaller valid split or one-stage-per-node pipeline fits; needs a layout llmfit does not model",
    "reason": "attention_heads_not_divisible",
    "requires": "unmodelled",
    "tp_size": 3
  }
}
$ llmfit --cluster --json info Qwen/Qwen3-32B | jq '.models[0] | {name, fit_level, tp_size, pp_size, layout_refusal}'
{
  "name": "Qwen/Qwen3-32B",
  "fit_level": "Perfect",
  "tp_size": 2,
  "pp_size": 1,
  "layout_refusal": null
}
```

If a model has head counts but no layer count, llmfit still plans the pipeline but adds `PP=3 layout unverified: layer count unknown for this model, so the stages are assumed to split evenly`.

Some catalog entries have no head counts. If such a model fits on one GPU, that single-GPU fit is still valid, and the note says the larger split wasn't checked. A model on one GPU isn't sharded, so it's shown as a plain GPU run (`tp_size` is `1` in JSON) and isn't given the tensor-parallel speed penalty:

```
$ llmfit --cluster info huihui-ai/DeepSeek-R1-0528-Qwen3-8B-abliterated
…
Fit Analysis:
  Status: 🟢 Perfect
  Run Mode: GPU
  Memory Utilization: 4.6% (5.5 / 120.0 GB)
Notes:
  Cluster: runs on a single GPU via vLLM (no tensor parallelism), 1 of 3 GPUs; TP=3 unverified: attention-head counts unknown for this model
…
```

If it needs every GPU, llmfit keeps the memory verdict and adds `TP=3 layout unverified: attention-head counts unknown for this model, so vLLM may refuse this split`.

**How it helps.** You see up front how many GPUs each model would actually use, and which TP and PP sizes to start vLLM with, before you copy weights to three machines, not from a vLLM startup error.

---

## 2. A hand-written cluster.toml, without Ray

**What you run.** No Ray, or the dashboard isn't reachable? Write the file yourself, or run `llmfit cluster init` with no flags to be prompted for the same fields. `gpu_vram_gb` is **per GPU**, and `gpu_count` is GPUs on that node:

```toml
version = 1
name = "a100-pair"
head_ip = "10.0.0.1"

[[nodes]]
hostname = "gpu-1"
ip = "10.0.0.1"
gpu_name = "NVIDIA A100-SXM4-80GB"
gpu_vram_gb = 80.0
gpu_count = 4
total_ram_gb = 512.0
cpu_cores = 64
backend = "cuda"
is_head = true

[[nodes]]
hostname = "gpu-2"
ip = "10.0.0.2"
gpu_name = "NVIDIA A100-SXM4-80GB"
gpu_vram_gb = 80.0
gpu_count = 4
total_ram_gb = 512.0
cpu_cores = 64
backend = "cuda"
```

```
$ llmfit cluster status

  Cluster: a100-pair
  Nodes:   2

    gpu-1 (HEAD) — 10.0.0.1 | NVIDIA A100-SXM4-80GB | 4× GPU | 80 GB VRAM | 512 GB RAM | 64 cores
    gpu-2 (WORKER) — 10.0.0.2 | NVIDIA A100-SXM4-80GB | 4× GPU | 80 GB VRAM | 512 GB RAM | 64 cores

  Totals:
    GPUs:     8
    VRAM:     640 GB
    RAM:      1024 GB
    CPUs:     128 cores
```

**What you see.** The same model that couldn't split 3 ways splits cleanly 8 ways, one shard per GPU:

```
$ llmfit --cluster info Qwen/Qwen3-32B
📡 Using cluster config: 2 nodes, 640 GB total VRAM
…
Fit Analysis:
  Status: 🟢 Perfect
  Run Mode: TP
  Memory Utilization: 3.4% (21.5 / 640.0 GB)
Notes:
  Context capped at 8192 tokens for estimation (model supports up to 40960; use --max-context to override)
  Cluster: tensor-parallel via vLLM (TP=8), one shard per GPU across 8 GPUs on 2 nodes
…
```

A model with fewer KV heads than GPUs in the split still runs, but vLLM gives every GPU a copy of a KV head, so the cluster holds more KV cache than one copy. llmfit counts the copies and says how much they add:

```
$ llmfit --cluster info Qwen/Qwen3-235B-A22B-GPTQ-Int4
📡 Using cluster config: 2 nodes, 640 GB total VRAM
…
Notes:
  Context capped at 8192 tokens for estimation (model supports up to 40960; use --max-context to override)
  Cluster: tensor-parallel via vLLM (TP=8), one shard per GPU across 8 GPUs on 2 nodes
  KV cache replicated: 4 KV heads across TP=8 ranks adds 1.5 GB
…
```

With several GPUs per node, a model too big for any single split vLLM accepts uses TP inside each node and PP across nodes. On three nodes with two A100s each (the same node entries as above, with `gpu_count = 2` and a third node), 64 heads can't split 6 ways, so each node runs a TP=2 stage:

```
$ llmfit --cluster info skt/A.X-K1
📡 Using cluster config: 3 nodes, 480 GB total VRAM
…
Fit Analysis:
  Status: 🟡 Good
  Run Mode: TP+PP
  Memory Utilization: 67.8% (108.5 / 160.0 GB)

Notes:
  Context capped at 8192 tokens for estimation (model supports up to 131072; use --max-context to override)
  Cluster: pipeline-parallel via vLLM (TP=2, PP=3), one stage per node, 6 GPUs on 3 nodes; TP=6 invalid for this model (64 attention heads not divisible by 6)
  Pipeline stages hold 20/21/20 of 61 layers; the busiest (stage 2) needs 108.5 GB of its 160.0 GB, so memory figures are per stage
  PP speed: one stream passes through every stage in turn, so it does not scale with node count; includes an uncalibrated 1 ms placeholder for each of 2 node hops (see #1227)
  Baseline estimated speed: 31.1 tok/s
```

**How it helps.** Typos fail loudly instead of quietly changing the answer. A misspelt key is rejected with its line:

```
$ llmfit cluster status
Error: Invalid cluster config ~/.config/llmfit/cluster.toml: TOML parse error at line 10, column 1
   |
10 | gpu_cout = 4
   | ^^^^^^^^
unknown field `gpu_cout`, expected one of `hostname`, `ip`, `gpu_name`, `gpu_vram_gb`, `total_ram_gb`, `cpu_cores`, `gpu_count`, `unified_memory`, `is_head`, `backend`
```

A file written by a newer llmfit is refused rather than misread:

```
$ llmfit cluster status
Error: Invalid cluster config ~/.config/llmfit/cluster.toml: cluster config version 2 is newer than this llmfit supports (version 1); upgrade llmfit or re-create it with `llmfit cluster init`
```

---

## 3. Kubernetes: the GPUs that are free right now

> **About the output below.** Captured from a real `llmfit` build run against a stand-in `kubectl` that serves canned `get nodes` and `get pods` JSON for eight 8-GPU B200 nodes, so the node names, IPs and context name are example inputs.

### Discover the cluster

**What you run.** Point `cluster init` at a kubeconfig. llmfit runs `kubectl` for you, so whatever sign-in the kubeconfig uses (OIDC, exec plugins, client certificates) works as it does in your shell. kubectl keeps the terminal, and if it is still running after three seconds llmfit shows what it prints, so a sign-in that needs you (a device code, a browser prompt) is visible. Use `--kubernetes` instead of `--kubeconfig <path>` to let kubectl find the kubeconfig itself (`KUBECONFIG`, then `~/.kube/config`).

```
$ llmfit cluster init --kubeconfig ~/.kube/nscale.yaml
Cluster configured: 8 nodes, 11460 GB total VRAM
ℹ️  64 of 64 allocatable GPUs are free on 8 nodes; the saved config is a snapshot of this moment, so re-run `llmfit cluster init --kubeconfig ~/.kube/nscale.yaml` before relying on it later
```

**What you see.** The same `cluster.toml` as the other sources, one entry per GPU node:

```
$ llmfit cluster status

  Cluster: kubernetes:nscale-b200-test (free GPUs at init)
  Nodes:   8

    b200-1 (WORKER) — 10.20.0.1 | NVIDIA B200 | 8× GPU | 179 GB VRAM | 2016 GB RAM | 224 cores
    b200-2 (WORKER) — 10.20.0.2 | NVIDIA B200 | 8× GPU | 179 GB VRAM | 2016 GB RAM | 224 cores
    … b200-3 to b200-8 look the same

  Totals:
    GPUs:     64
    VRAM:     11460 GB
    RAM:      16124 GB
    CPUs:     1792 cores
```

Where each field comes from:

| Field | Source |
|---|---|
| GPU model | `nvidia.com/gpu.product` (GPU Feature Discovery) or `amd.com/gpu.product-name` |
| VRAM per GPU | `nvidia.com/gpu.memory` (MiB) or `amd.com/gpu.vram` |
| GPU count | allocatable `nvidia.com/gpu` or `amd.com/gpu`, minus the GPUs requested by pods on the node that have not finished |
| RAM, CPU cores | the node's `capacity` |
| Backend | `cuda` for `nvidia.com/gpu`, `rocm` for `amd.com/gpu` |

**How it helps.** The config describes what you could schedule on now, not what the hardware holds in total. When some GPUs are taken, the nodes with none left are dropped and named:

```
$ llmfit cluster init --kubernetes --context prod -l nvidia.com/gpu.product=NVIDIA-B200
Cluster configured: 6 nodes, 7879 GB total VRAM
ℹ️  44 of 64 allocatable GPUs are free on 6 nodes; the saved config is a snapshot of this moment, so re-run `llmfit cluster init --kubernetes --context prod -l nvidia.com/gpu.product=NVIDIA-B200` before relying on it later
ℹ️  Left out 2 nodes with every GPU allocated: b200-7, b200-8
ℹ️  Nodes have different numbers of free GPUs (8/8/8/8/8/4); pipeline layouts are sized by the node with the fewest
```

Cordoned and `NotReady` nodes are left out the same way. CPU-only nodes are never saved, since they hold no shard.

Counting free GPUs needs permission to list pods in every namespace. Without it, the error says so, and `--total-capacity` sizes against every allocatable GPU using the node list alone:

```
$ llmfit cluster init --kubernetes
Error: could not initialize cluster from Kubernetes: `kubectl get pods --all-namespaces -o json --field-selector=status.phase!=Succeeded,status.phase!=Failed` failed: Error from server (Forbidden): pods is forbidden: User "alex" cannot list resource "pods" at the cluster scope
Free GPUs are worked out from the pods on each node, which needs permission to list pods in every namespace. Pass --total-capacity to size against the hardware instead.
$ llmfit cluster init --kubernetes --total-capacity
Cluster configured: 8 nodes, 11460 GB total VRAM
```

### Pick the best variant of a model family

**What you run.** `recommend --family` ranks one family's repos for vLLM on the cluster, highest fidelity first:

```
$ llmfit --cluster recommend --family GLM-5.3 -n 2 | jq -r '.models[] | [.name, .best_quant, .fit_level, "TP=\(.tp_size)", "\(.memory_required_gb | round) GB"] | @tsv'
📡 Using cluster config: 8 nodes, 11460 GB total VRAM
Family GLM-5.3: 42 vLLM-servable variants in the catalog, 42 fit; base repo zai-org/GLM-5.3
  left out 65: not a vLLM format (EXL, GGUF, MLX or ONNX)
  left out 55: different architecture from the base repo
zai-org/GLM-5.3                              BF16  Perfect  TP=64  1536 GB
zai-org/GLM-5.3-BF16                         BF16  Perfect  TP=64  1536 GB
```

**What you see.** The 16-bit repos come first here because 64 free B200s hold them; FP8 repos (783 GB) and then 4-bit ones follow further down the list. Each repo is sized at the precision its name declares, not the catalog's label. The catalog records `Q4_K_M` for any repo whose quantization it could not read, which includes full-precision and FP8 safetensors, so `llmfit --cluster info zai-org/GLM-5.3` sizes the 753B model at 467 GB while its 16-bit weights are 1,536 GB. Every fit carries a note saying which precision was used and why:

```
Family GLM-5.3: served at 16-bit precision (assumed: the base repo names no precision, so its weights are taken as the 16-bit release)
```

How the family is put together and ranked:

- **Members:** catalog repos whose name contains the family name as whole tokens (`GLM-5.3` does not match `GLM-5.30`).
- **Left out:** EXL2/EXL3, GGUF, MLX and ONNX repos, which neither vLLM nor SGLang serves (`--engine sglang` only changes that line's wording to `not an SGLang format (EXL, GGUF, MLX or ONNX)`); and sibling models that share the name (`GLM-5.3-Flash`, draft heads), recognised by a different architecture, layer count or hidden size from the base repo, by being too small to be the same network, or by being named after such a sibling. "Too small" allows for packing: a plain repo under a quarter of the base repo's parameter count is left out, while a 4-bit repack may report as little as 8% of it and an 8-bit one 20%, because the catalog counts their packed tensors. A repack that stays in is sized at the base repo's parameter count. Also left out are repos no other ranking offers on this hardware: a quantization the GPU backend cannot run (NVFP4 on ROCm), and catalog entries flagged as unreliable. A repo whose name says its weights were changed (pruned, distilled, abliterated) is left out on its own when it differs; it does not mark the repos named like it as siblings.
- **Precision:** a stated weight width is read first, so `AWQ-BF16-INT4` is 4-bit. Otherwise `BF16`/`FP16` in the name is 16-bit, and `FP32` ranks with it but is sized at 4 bytes per parameter; `NVFP4`, `MXFP4`, `INT4`, `W4A…` are 4-bit, including mixes such as `INT4-FP8Mix`; `FP8`, `INT8`, `W8A…` are 8-bit (1 byte per parameter). `AWQ`, `GPTQ` and `AutoRound` name a packing method, so the width comes from the rest of the name (`GPTQ-Int8` is 8-bit) and is 4-bit when the name gives none. When the name states no width, the repo's own safetensors metadata decides: if at least 90% of its stored weights are one float width, that is its precision, and the fit note says `safetensors metadata: 99.7% of the stored weights are FP8`. This is how an FP8 checkpoint published under the plain model name is read as 8-bit. Catalog entries scraped before this was recorded carry no metadata yet; for those the base repo is still taken as 16-bit (the note says `assumed`), and any other repo that names no precision is sized at the catalog's label and ranked last.
- **Order:** highest precision that fits; then repos whose name does not say the weights were modified (abliterated, uncensored, pruned, distilled); then the base repo's org; then fit level and score.

On a single 8-GPU node (1,432 GB) the 16-bit weights no longer fit, so the first pick becomes an FP8 repo.

**How it helps.** You get the highest-fidelity build of a model that the free GPUs hold, with the TP and PP sizes to start vLLM with, without reading forty repo names.


### Plan a family across the cluster (with overrides)

![Cluster Plan in the TUI: searching for a family, changing settings with Tab and the arrows, replicas, then adding more models](../assets/cluster.gif)

![The Cluster Plan page, with the selected layout highlighted in the GPU grid](../assets/cluster-plan.png)

**What you run.** `cluster plan` ranks a family the same way `recommend --family` does, but reads the saved `cluster.toml` itself, so there is no `--cluster` flag to remember. It also estimates how many concurrent sessions the chosen pool holds for each variant, and takes two planning overrides: `--nodes` plans against the first N GPU-bearing nodes in the saved order (`--nodes 2`) or against named ones (`--nodes b200-1,b200-3`), and `--precision` keeps only one served precision (`16bit`/`bf16`, `8bit`/`fp8` or `4bit`/`int4`).

```
$ llmfit cluster plan GLM-5.3 --nodes 1 --precision 8bit -n 2
Family GLM-5.3: 35 vLLM-servable variants in the catalog, 5 fit across 1 node, 8 GPUs; base repo zai-org/GLM-5.3
  left out 65: not a vLLM format (EXL, GGUF, MLX or ONNX)
  left out 62: different architecture from the base repo
…
╭────────────┬────────────────────────────────┬───────────┬────────┬───────┬────────────┬───────┬──────┬─────────┬──────┬───────┬────────────┬─────────────╮
│ Status     │ Model                          │ Provider  │ Size   │ Score │ tok/s est. │ Quant │ Conf │ Runtime │ Mode │ Mem % │ Context    │ Added to HF │
├────────────┼────────────────────────────────┼───────────┼────────┼───────┼────────────┼───────┼──────┼─────────┼──────┼───────┼────────────┼─────────────┤
│ 🟢 Perfect │ destr8803/GLM-5.3-224E-FP8-MAN │ destr8803 │ 661.5B │ 71    │ 3.3        │ FP8   │ est  │ vLLM    │ TP   │ 48.3% │ 1048k→207k │ 2026-09-05  │
│ 🟢 Perfect │ JANGQ-AI/GLM-5.3-FP8           │ jangq-ai  │ 753.3B │ 71    │ 3.1        │ FP8   │ est  │ vLLM    │ TP   │ 54.7% │ 1048k→182k │ 2026-08-29  │
╰────────────┴────────────────────────────────┴───────────┴────────┴───────┴────────────┴───────┴──────┴─────────┴──────┴───────┴────────────┴─────────────╯
…
Concurrent-session capacity - destr8803/GLM-5.3-224E-FP8-MAN (8-bit)
  pool 1432.5 GB | weights+overhead 662.0 GB resident | 770.5 GB for KV | quant FP8 | KV fp16
         4k       14.62 GB        52 sessions
         8k       29.25 GB        26 sessions
        16k       58.50 GB        13 sessions
        32k      117.00 GB         6 sessions
        64k      234.00 GB         3 sessions
       128k      468.00 GB         1 sessions
       256k      936.00 GB         0 sessions
  JANGQ-AI/GLM-5.3-FP8 (8-bit): 46 sessions @ 4k
```

**What you see.** The table and the summary are the ones `recommend --family` prints. `--nodes 1` shrinks the pool to 1,432 GB, so the 16-bit repos drop out and the 8-bit repos rank first. The concurrency ladder is for the top variant only; the other variants get a one-line summary. The pool is the memory the variant's TP/PP shard spans, not the whole cluster, so a variant that shards over fewer GPUs reports a smaller pool.

**What the overrides do not do** (CLI and TUI alike). `--nodes` restricts the pool; on its own it does not pack replicas, so one copy still spreads over the largest valid TP (see [Replicas and a stated layout](#replicas-and-a-stated-layout) for `--tp`, `--pp` and `--replicas`). A hostname that is not a GPU-bearing node of the saved cluster fails with `cluster_plan_unknown_nodes`. `--precision` filters the ranked list and does not re-rank it. A family name that matches nothing in the catalog fails with close names (`family_not_found`). A name that is only a prefix of several different models (`Llama-3.1`, `Qwen3`) is refused with model names to choose from (`family_ambiguous`), and a name never matches part of a version number, so `MiniMax-M2` does not take in `MiniMax-M2.7`. `--profile` cannot be combined with `--family` (`family_profile_unsupported`). Beyond that, a family whose repos are all left out (GGUF only, say) is not an error and prints the "left out" lines with no variants. A saved cluster with no `gpu_vram_gb` is refused (`cluster_vram_unset`) unless `--memory <per-GPU VRAM>` supplies it, and one that mixes GPU backends is refused (`cluster_mixed_backends`), as with `--cluster`. A pipeline-parallel variant's session count is sized stage by stage, and its concurrency pool is the total over all stages; a tensor-parallel group wider than the model's KV heads pays for its extra KV copies in the session count. The global `--max-context` caps the fit as it does for `recommend --family`, with or without `--context`; the ladder keeps the requested length and marks it clamped. `--users N` adds `max_context_for_target` to each model in the JSON and cannot be combined with `--csv`. On the TUI page, `--memory` at launch supplies the per-GPU VRAM the same way. Lastly, `--json` prints one document with `cluster`, `system` and `models`, where each model carries its `precision` and `concurrency`.

**In the TUI.** Press `K` for the Cluster Plan page: the ranked variants on the left, one row per node on the right with each GPU drawn as a block. Blocks held by the selected variant's shard are highlighted, so moving through the list shows where each layout lands. `/` opens the model box: type a few characters and a list of matching catalog families opens under it, narrowing on every key. Case and punctuation do not matter (`glm53` finds `GLM-5.3`). `↑`/`↓` choose, `Tab` completes, `Enter` plans, and `Esc` puts back the text from before. `r` reloads the saved cluster, so a `cluster init` run in another terminal shows up without restarting llmfit.

![The model box with its list of matching catalog families](../assets/cluster-plan-picker.png)

The page takes the same planning settings as the CLI. `Tab` and `Shift-Tab` move along the settings line, the setting in focus shows `‹ ›` around its value, and `←`/`→` lower and raise it, stopping at the ends. Each setting also has its own key that steps through its values and wraps: `p` precision (any, 16-bit, 8-bit, 4-bit), `n` nodes (all, then 1 up to the GPU-node count), `f` min fit (perfect, good, marginal), `c` context (ladder, or one length), `v` KV quantization, and `u` users, which adds how far the context goes with that many sessions at once. `m` switches between one copy and replicas, and `t` steps the replicas' TP size (see [Replicas and a stated layout](#replicas-and-a-stated-layout)). The settings line under the model shows the current values.

---

### Replicas and a stated layout

Plain `cluster plan` sizes one copy over the widest split that fits. Three flags lay out replicas instead:

- `--replicas N|max` places N replicas, or as many as fit. Without `--tp`, each variant uses the narrowest tensor-parallel group that holds it on one node, which places the most replicas.
- `--tp N` states the group size. If no node has N GPUs, the group spans nodes, and llmfit warns that every token then crosses the interconnect, which the speed estimate does not model.
- `--pp N` (with `--tp`) states a pipeline: N stages, one per node, each a `--tp` group.

```sh
$ llmfit cluster plan GLM-5.3 --precision 8bit --replicas max -n 1
...
Replicas - JANGQ-AI/GLM-5.3-FP8 (8-bit) at TP=8, 8 GPUs each
  placed: 1 (the most that fit)
  replica 1: b200-1 GPUs 0-7
  free: b200-2 GPUs 0-6 (7 GPUs)
  not placed: replica 2 needs 8 free GPUs on one node; the most free on any node is 7 (b200-2)
  TP=4 needs 196 GB per GPU; each GPU has 179 GB
  per replica: pool 1432.0 GB | weights+overhead 753.8 GB resident | 678.2 GB for KV | quant FP8 | KV fp16
         4k       14.62 GB        46 sessions per replica        46 across 1 replica
```

![Replicas on the Cluster Plan page: each replica numbered on its own GPUs](../assets/cluster-replicas.png)

**In the TUI.** On the Cluster Plan page (`K`), `m` switches the layout between one copy and replicas, which is `--replicas max`. `t` steps the TP size: `auto` (the narrowest group that holds each variant on one node), then 1, 2, 4 and so on up to the pool's GPU count, which is `--tp`. The ranking's last column becomes the replica count. In the grid every replica's GPUs carry its number on its own colour, free GPUs are light and GPUs held by other pods are dim. Under the grid are the count placed, the reason the next replica does not fit, and why a narrower group was not used. The footer gives sessions per replica and across all replicas. A 4-bit repo that fits 4 GPUs packs more replicas onto the same nodes:

![A 4-bit variant at TP=4: more replicas on the same nodes](../assets/cluster-replicas-4bit.png)

The page has no key for `--pp` or for an exact replica count; use the CLI for those.

The CLI example above is a cluster of one 8-GPU and one 7-GPU B200 node. The table rows, the memory figures and the session ladder all describe one replica's GPUs, not the whole cluster. Every GPU on a node is given the smallest per-GPU VRAM in the cluster, as the rest of cluster mode does.

The placement is a fixed procedure, so the same cluster and flags always give the same answer, whatever order the nodes are saved in:

1. Nodes are taken in hostname order; a replica takes the lowest free GPU indices on its node.
2. A node-local replica goes on the node with the fewest free GPUs that still holds it, so emptier nodes stay whole.
3. A pipeline replica takes one stage on each of the nodes with the most free GPUs.
4. A group wider than any node fills from the nodes with the most free GPUs, so it spans as few as possible.
5. No GPU is used twice. Placement stops when the request is met or the next replica does not fit, and the reason is printed with its numbers.

For node-local and pipeline layouts, `--replicas max` is the most replicas any assignment could place. The solver (`llmfit-core/src/placement.rs`) is tested against every cluster of up to four nodes with up to eight GPUs each.

A layout is only offered if the fit accepts it: the split must be one vLLM takes for the model (the attention heads must divide by it) and the replica's GPUs must hold the weights. If no variant runs at a stated layout, the command fails with `cluster_plan_layout_unfit`. If `--replicas N` cannot be met by any variant, it fails with `cluster_plan_replicas_infeasible` and says how many fit and why the next does not; `--replicas max` never fails for that reason. `--csv` cannot be combined with these flags (`layout_needs_table_or_json`).

With `--json`, the document gains a top-level `layout` (`tp`, `pp`, `replicas` as asked) and each model gains `replicas`: `tp`, `pp`, `gpus_per_replica`, `requested` (null for `max`), `placed`, `cross_node_tp`, `placements` (per replica, `groups` of `hostname` and `gpus` indices: one group for a node-local replica, one per stage for a pipeline, one per node for a spanning group), `free` (same shape), `free_gpus`, `shortfall` and `narrower` (why the next narrower split was not used). GPU indices count a node's GPUs from 0; they are not device IDs, and llmfit does not know which GPUs are in use.

### Several different models on one cluster

`cluster plan` lays out one family. `cluster place` takes several models and packs them onto the same cluster, so you can see whether a mix fits before you start anything.

```sh
$ llmfit cluster place \
    -w GLM-5.3,precision=8bit,replicas=2 \
    -w DeepSeek-V4-Flash,replicas=3 \
    -w Qwen3-Coder-480B,replicas=max
```

![cluster place: three different models packed onto one cluster](../assets/cluster-place.png)

The cluster is the demo pool in `assets/cluster-demo.toml`: six nodes with 8 free B200 GPUs, one with 4 free and one with none. The 8-bit GLM-5.3 needs a whole node per replica; the other two fit in 4 GPUs. The two GLM-5.3 replicas take two nodes, the three DeepSeek replicas take a node and the half-free one, and Qwen3-Coder fills the three nodes that are left. The table has one line per model: the repo chosen, its group size, replicas placed, and what one replica gives. In the map each cell is one GPU, marked with the model's letter and the number of the replica it belongs to.

With every GPU free on the same eight nodes, seven models of different sizes share the fleet, and smaller ones share nodes:

![cluster place: seven models sharing an eight-node B200 fleet](../assets/cluster-place-fleet.png)

Each `-w`/`--workload` is `FAMILY[,precision=16bit|8bit|4bit][,tp=N][,replicas=N|max]`. Replicas default to 1. The steps are fixed, so the same cluster and workloads always give the same answer:

1. Each workload is resolved to its best-ranked variant that fits on one node, by the same ranking `cluster plan` uses, at the narrowest tensor-parallel group that holds it unless `tp=` states one.
2. Workloads with a replica count are placed first, all together, largest groups first, each on the node with the fewest free GPUs that still holds it.
3. If that runs out of room, every other assignment is tried. So when the command says the replicas do not fit (`cluster_place_infeasible`, exit 1), no assignment exists; it is not that the first attempt was unlucky. The message gives the GPUs needed and how far it got. The search has a step limit (2 million) that clusters of a few dozen nodes do not reach. If it is ever reached, the error is `cluster_place_search_limit` instead, which claims nothing about whether an assignment exists.
4. `replicas=max` workloads then fill what is left, in the order given. The first one takes all it can, so order matters between two `max` workloads.

Every replica sits on a single node and no GPU is used twice. The solver is compared against a brute-force search on every cluster of up to three nodes with up to eight GPUs each, for mixes of two and three group sizes.

What it does not do:

- It does not span nodes or build pipelines. A model that only fits across nodes fails with `cluster_place_no_node_local_variant`; use `cluster plan --tp` for that model on its own.
- It does not choose the mix for you or weigh one model against another. You state the counts, and `max` only fills leftovers.
- When an exact count is met, the choice among valid assignments is the first one found, which is not tuned to leave the most room for the `max` workloads.
- Like `cluster plan`, it treats every GPU of the chosen nodes as free at the count saved by `cluster init`.

**In the TUI.** On the Cluster Plan page (`K`), plan one model, then press `a` to add another beside it: the model box opens again with the same search list, and `Enter` places both. Repeat for more. The first model keeps the page's precision, and if replicas were on it keeps its TP and takes `replicas=max`. The header tags each model with a letter (`A`, `B`, …) in the colour its GPUs have in the grid.

`↑`/`↓` select a model. The first three settings then belong to that model and carry its letter: `Tab` to `B replicas`, `B tp` or `B precision` and press `←`/`→` (or `m`, `t`, `p`). `←` from `max` asks for one fewer than were placed, which frees a group of GPUs for the next model. `x` takes the selected model out and `X` clears them all. When one model is left, its options move back to the settings line. The list offers only models in a format vLLM serves, and a repo's own name such as `GLM-5.3-FP8` is planned as typed. `n`, `f`, `c` and `v` apply to every model.

![Three models added one at a time, with the third model's replicas in focus](../assets/cluster-plan-several.png)

You can still type it all at once: press `/` and write the models joined by `+`, each as a `-w` value, for example `GLM-5.3,precision=8bit,replicas=2 + DeepSeek-V4-Flash,replicas=3 + gemma-3-27b-it,replicas=max`. The list shows one row per model, and every GPU in the grid carries its model's letter and replica number. The footer gives the selected model's sessions per replica and across its replicas.

![Seven models typed at once on the Cluster Plan page](../assets/cluster-place-tui.png)

`--nodes`, `--context`, `--kv-quant` and `--min-fit` work as they do for `cluster plan`. `--json` prints `cluster`, `system`, `free`, `free_gpus` and `workloads`, where each workload has `family`, `precision`, `tp`, `requested` (null for `max`), `placed`, `placements` (per replica, `hostname` and `gpus`), `shortfall`, `narrower`, `model` (the fit for one replica) and `concurrency`. Other errors: `workload_invalid`, `family_not_found`, `family_ambiguous`, `cluster_duplicate_hostnames`.

## 4. Switching cluster mode on and off

Cluster mode is opt-in. A saved config never changes the results for the machine you're on until you pass `--cluster`:

```
$ llmfit fit
ℹ️  Cluster config detected. Pass --cluster to use it, or --no-cluster to suppress this message.
…
$ llmfit --no-cluster fit      # same results for this machine, no hint
$ llmfit --cluster fit         # score against the cluster
$ llmfit cluster clear
Cluster config removed.
```

### Which engine the plan is for

vLLM is the default. `--engine sglang` names SGLang. Names are case-insensitive. SGLang inherited vLLM's tensor-parallel head rule and even pipeline split, so the split, the memory figures, and `tp_size` / `pp_size` do not change. The notes say `via SGLang` instead of `via vLLM`. A family summary says `SGLang-servable` instead of `vLLM-servable`, and the format skip line says `not an SGLang format (EXL, GGUF, MLX or ONNX)`. The captured output in this guide is the vLLM default.

JSON `cluster_engine` is `vllm` or `sglang` ([JSON output](json-output.md)). Omitting the flag is the same as `--engine vllm`. The runtime column stays `vLLM` either way: both engines are scored with the vLLM memory model, and the engine only names the plan. `--engine` does not print a launch command.

The flag is accepted with `--cluster` on `fit`, `info`, `recommend`, `diff`, `concurrency` or `storage`, and on `cluster plan` and `cluster place` (those two read the saved config themselves, so they do not need `--cluster`). A listing with no subcommand is accepted too, when you pass `--cluster` and `--cli`, `--json` or `--csv`. Elsewhere, including the TUI, it is an error. An unknown name is rejected: `unknown engine '…'. Valid options: vllm, sglang`.

---


## 5. Benchmarking a cluster

`llmfit --cluster bench` measures a model your cluster is already serving and stores the result against the saved cluster config, not against the machine you run llmfit on. llmfit does not start the model: point it at the vLLM endpoint you launched.

```
$ llmfit --cluster bench Qwen/Qwen3-32B --provider vllm --url http://10.0.0.1:8000 \
    --tp 16 --interconnect "400GbE RoCE"
```

A tok/s figure from a pool of GPUs means little without knowing how the model was spread over it, so each cluster result records that context:

| Recorded | Where it comes from |
|---|---|
| Node count and GPUs per node | The saved cluster config |
| GPU model, total VRAM, GPU count | The saved cluster config |
| `interconnect` | `--interconnect <text>`; nothing reports it, so it is free text |
| `discovery` | `kubernetes` when the config came from `cluster init --kubernetes` / `--kubeconfig` |
| `tpSize`, `ppSize` | `--tp` / `--pp` (`--pp` defaults to 1), or else the layout llmfit plans for the model |
| `layoutSource` | `declared` when you passed `--tp`, `planned` when llmfit assumed its own plan |

vLLM does not report its tensor-parallel or pipeline size, so llmfit cannot read the real layout back from the endpoint. Pass `--tp` (and `--pp`) whenever the endpoint was started with anything other than the layout `llmfit --cluster info <model>` shows. Without them the result is marked `planned`.

**How results are used.** A cluster result replaces the estimate only for a plan on the same GPU model, the same GPUs per node and the same TP/PP layout. A result with no layout (the model is not in the catalog and no `--tp` was given) is stored but calibrates nothing. Single-machine results never apply to a cluster, and cluster results never apply to a single machine. `--tp`, `--pp` and `--interconnect` are refused without `--cluster`.

**`info` shows it too.** `llmfit --cluster info <model>` now reports your own and community measured results for the planned layout, as `fit` and the TUI do.

**What it refuses, before it contacts anything.** These stop the run with an error instead of storing a result the community validator would reject:

- An Ollama target. Ollama serves from one machine, so its result cannot be recorded against the cluster; run `llmfit bench` without `--cluster` on that machine. With `--all`, Ollama models are skipped.
- A declared layout that needs more GPUs than the cluster has (`--tp` × `--pp`).
- An empty `--interconnect`, or one longer than 80 characters.

Submissions accept up to 64 nodes of up to 64 GPUs each.

## Reference

| Command / setting | What it does |
|---|---|
| `llmfit cluster init` | Interactive setup. It tries the Ray Dashboard over plain HTTP first and falls back to manual entry. For HTTPS, use `--ray-url https://…`. |
| `llmfit cluster init --ray-url <url>` | Non-interactive discovery from a Ray Dashboard URL (`http://`, `https://`, `host:port` or `[ipv6]:port`). The port defaults to 443 for `https://` and to 8265 otherwise. Only ALIVE nodes (or entries with no state) are counted, and nodes without an address are skipped. Writes `cluster.toml`. |
| `llmfit cluster init --kubeconfig <path>` | Non-interactive discovery of GPU nodes through `kubectl`, recording the GPUs no unfinished pod has requested. `--kubernetes` (alias `--k8s`) uses kubectl's own kubeconfig lookup. `--context <name>` picks a context, `--selector`/`-l <labels>` limits the nodes read, and `--total-capacity` counts every allocatable GPU without listing pods. Cordoned, `NotReady`, fully allocated and CPU-only nodes are left out. Writes `cluster.toml`. |
| `LLMFIT_KUBECTL` | The binary to run instead of `kubectl` on `PATH` (for example `oc`). |
| `recommend --family <name>` | Ranks one model family's vLLM-servable repos, each sized at the precision its name declares, highest precision that fits first. Needs CUDA or ROCm GPUs, so it is normally used with `--cluster`. Cannot be combined with `--use-case`, `--force-runtime`, `--capability` or `--output-llamacpp`. |
| `llmfit cluster plan <family>` | Ranks a family's vLLM-servable repos against the saved cluster, like `recommend --family`, and adds a concurrent-session estimate per variant. Flags: `--nodes N` (first N GPU-bearing nodes) or `--nodes a,b` (named nodes), `--tp N`, `--pp N` and `--replicas N\|max` (lay out replicas), `--precision 16bit\|8bit\|4bit`, `--context`, `--kv-quant`, `--users`, `--min-fit`, `-n`/`--limit`, `--csv`. `--json` prints `cluster`, `system` and `models`. Errors include `cluster_not_configured` and `family_not_found` (with close names). |
| `llmfit cluster place -w <spec> ...` | Packs several different models onto the saved cluster, every replica on one node. Each `-w` is `FAMILY[,precision=..][,tp=N][,replicas=N\|max]`. Flags: `--nodes`, `--context`, `--kv-quant`, `--min-fit`. `--json` prints `cluster`, `system`, `workloads`, `free` and `free_gpus`. Errors include `cluster_place_infeasible` and `cluster_place_no_node_local_variant`. |
| `llmfit cluster status` | Prints the saved cluster. Add `--json` for machine-readable output. |
| `llmfit cluster clear` | Deletes the saved cluster config. |
| `--cluster` / `--no-cluster` | Score against the saved cluster, or skip it and hide the hint. |
| `--engine vllm\|sglang` | Names the engine a cluster fit is planned for. Default `vllm`, including when the flag is omitted. SGLang uses the same split and memory figures; the notes and family summaries name it. Accepted with `--cluster` on `fit`, `info`, `recommend`, `diff`, `concurrency` or `storage`, on `cluster plan` and `cluster place`, and on a bare `--cluster` listing with `--cli`, `--json` or `--csv`. An error elsewhere, including the TUI. Does not print a launch command. |
| `--memory <size>` with `--cluster` | Overrides per-GPU VRAM for every GPU, for example when Ray reported none. The banner then shows the pool actually used, e.g. `📡 Using cluster config: 2 nodes, 100 GB usable VRAM (VRAM override; config says 253 GB)`. |
| `--json` | `cluster init --json --ray-url <url>` prints the discovered cluster plus a `warnings` array (Kubernetes discovery adds a `notes` array describing the snapshot); with neither `--ray-url` nor a Kubernetes flag it refuses (`ray_url_required`), since the interactive prompts can't share stdout with JSON. `cluster clear --json` prints `{"removed": true}`. Errors from `cluster init`, `cluster status`, `cluster clear` and `--cluster --json` (and `--cluster recommend`, which prints JSON by default) are a JSON error document (`{"error": {"kind", "message"}}`) on stdout with exit code 1, as other `--json` commands do. |
| `RAY_AUTH_TOKEN`, `RAY_AUTH_TOKEN_PATH`, `~/.ray/auth_token` | Ray auth token, checked in that order and sent as `Authorization: Bearer`. An unreadable or empty `RAY_AUTH_TOKEN_PATH` is an error. |
| `cluster.toml` `version` | Schema version. Files without it load as `1`. Unknown keys are rejected. |

How llmfit sizes a cluster:

- **Memory pool:** the smallest card's VRAM × the total GPU count.
- **Split size:** the largest TP size (up to the total GPU count) that vLLM accepts for the model and whose shards fit, one shard per GPU. It's reported in the note and as `tp_size` in JSON (with `pp_size` `1`). TP=1 is reported as a plain GPU run.
- **Pipeline parallelism:** only when no single-stage split fits, so a model that fits that way is never moved to a pipeline. Each stage is a TP group inside one node: TP must divide the fewest GPUs on any node and be a size vLLM accepts. PP runs from 2 up to the number of GPU nodes (CPU-only nodes such as a Ray head hold no stage) and never past the layer count. Fewer stages win, then the widest TP. Layers are split as vLLM does by default (evenly, with the remainder on the stages before the last). The busiest stage, with its share of the weights and KV cache plus the embedding or LM head on the first and last stage, must fit its GPUs; KV replication is counted within each TP group. Reported as `tp_size` and `pp_size` in JSON and as `PP` or `TP+PP` in the run-mode column. Speed is the single-stage estimate less a flat placeholder per node hop.
- **KV replication:** when the split is larger than the model's KV-head count, each extra KV copy is added to the memory needed.
- **Quantization support:** set by the oldest GPU.
- **RAM:** the sum across nodes, minus 15%.
- **Refused setups:** clusters that mix backends (for example CUDA and Metal) are refused.
- **Backend from Ray:** discovery sets `backend` per GPU node from the GPU vendor Ray reports (AMD/Radeon/Instinct → `rocm`, NVIDIA names and accelerator types → `cuda`). When Ray does not say, `cluster init` leaves it unset and prints which nodes need `backend = ...` in `cluster.toml`; until then `--cluster` assumes CUDA.
- **CPU cores:** taken from the core count in Ray's node summary, not the Ray `CPU` resource (which `ray start --num-cpus` can set to anything).

## Limits today

- **Whole GPUs only.** Every layout is counted in whole GPUs: a TP group, a pipeline stage and a replica each take entire cards, and `cluster place` never puts two models on one GPU. A model that needs 20 GB of an 180 GB card still takes the card. Fractional GPUs (MIG slices, time-slicing or MPS replicas) are not planned, and several small models are not packed onto one GPU. On Kubernetes, a GPU with any unfinished pod requesting it counts as taken. The Cluster Plan page shows this as `gpu entire` at the end of its settings row.
- **One pipeline shape.** Pipelines are one stage per node with an even layer split. TP groups that span nodes inside a pipeline, more stages than nodes, and uneven or memory-weighted splits (`VLLM_PP_LAYER_PARTITION`) aren't modelled; a model that would need one shows as `… needs a layout llmfit does not model`. Mixed nodes are sized by the fewest GPUs per node and the smallest card.
- **Speed is a ceiling.** Multi-node tok/s uses a flat interconnect factor and, for pipelines, an uncalibrated per-hop placeholder (#1227). Neither has been measured. Treat it as an upper bound, unless a measured result for the same cluster shape and layout replaces it (see [Benchmarking a cluster](#5-benchmarking-a-cluster)).
- **Memory is optimistic.** Per-GPU runtime overhead and per-architecture KV-cache layouts aren't counted yet. KV replication is counted for standard attention; MLA models cache one latent per token and layer and aren't adjusted for replication. A model is MLA when its `config.json` has a `kv_lora_rank`, which the catalog records; entries without the field are matched by architecture name (DeepSeek V2/V3/V3.2, Kimi K2/K2.5/K3/K3.1/Linear, GLM-4.7-Flash, GLM-5.x and GLM-5.3-Flash). A sparse-attention indexer's own cache (GLM-5.x, DeepSeek V3.2, Kimi K3.1) isn't counted. DeepSeek V4 and V4.1 compress their cache per layer, which isn't modelled, so they are sized high.
- **SGLang is named, not remodelled.** `--engine sglang` uses the same tensor-parallel head rule and even pipeline split as vLLM, so the sizes do not change. Expert parallelism (`--ep`), data-parallel attention (`--dp`), a separate attention TP and MoE TP, and a prefill/decode split are not modelled. Those are first-class layouts in SGLang and are absent here.
- **Planned, not here yet:** measured pipeline hop costs (#1227), placing models that span nodes beside others (#1377), and an `--emit vllm` launch command.
- **Kubernetes free capacity is a snapshot.** The free-GPU count is taken once, at `cluster init`, and goes stale as pods start and stop. It counts whole-GPU requests for `nvidia.com/gpu` and `amd.com/gpu` only: GPUs handed out through DRA claims and renamed resources (such as `nvidia.com/gpu.shared`) are not understood. RAM and CPU are node capacity, not what is free. Pending pods that ask for GPUs hold none yet, so they are not taken off the free count; `cluster init` says how many are waiting and for how many GPUs. A node with a `NoSchedule` or `NoExecute` taint stays in the plan and is named in a note, because GPU nodes are often tainted on purpose and llmfit does not know your pods' tolerations. A node that GPU Feature Discovery labels with a GPU model but that offers no `nvidia.com/gpu` or `amd.com/gpu` is left out and named. Quotas are not checked.
- **MIG and shared GPUs are detected, not planned.** `cluster init` leaves out a node whose `nvidia.com/gpu` devices are MIG slices (GPU Feature Discovery names the profile in `nvidia.com/gpu.product`, such as `A100-SXM4-40GB-MIG-1g.5gb`) or are shared by time-slicing or MPS (`nvidia.com/gpu.sharing-strategy`, `nvidia.com/gpu.replicas` above 1, or a `-SHARED` product). On those nodes the resource count is slices or replicas, not GPUs. A node that advertises MIG devices under their own names (`nvidia.com/mig-3g.20gb`, the `mixed` strategy) keeps its whole GPUs and the MIG devices are ignored. Each case is listed in the notes `cluster init` prints, and in `notes` with `--json`. The `nvidia.com/mig.strategy` and `nvidia.com/mig.config` labels are not read: the strategy label says `single` on every node of a cluster with MIG switched off, and the config label is a request with operator-defined names. A MIG-capable node with MIG disabled is planned as whole GPUs. A hand-written `cluster.toml` and Ray discovery are not checked.
- **Family ranking reads names first.** "Modified weights" come from the repo name. Precision comes from the name, then from the repo's safetensors metadata when the catalog has it; a repo with neither is sized at the catalog's label. Packed 4-bit repos are read by name only, because their metadata mixes integer weights with float scales. Repacked 4-bit repos keep the catalog's parameter count, which for some is the packed tensor count, so their memory can be understated.
- **One big split unless you ask for replicas.** On a cluster with room to spare, plain `cluster plan`, `--cluster` and the TUI's default layout still spread one copy over the largest valid TP (TP=64 above). `cluster plan --replicas`, `--tp` and `--pp`, or `m` on the TUI page, lay out replicas of one model instead. `cluster place` packs several different models, with every replica on one node. Nothing reads which GPUs are busy: the layout assumes every GPU of the chosen nodes is free.
- **No orchestration, ever.** llmfit reads Ray or Kubernetes once, at setup. It never launches, schedules or changes anything on the cluster.
