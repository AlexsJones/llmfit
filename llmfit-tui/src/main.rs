mod cluster_cli;
mod display;
mod download_history;
#[cfg(feature = "nats")]
mod events;
mod filter_config;
mod mcp_server;
mod serve_api;
mod serve_shared;
mod theme;
mod tui_app;
mod tui_events;
mod tui_ui;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::Stdio;
use std::thread;
use std::time::Duration;

use llmfit_core::bench;
use llmfit_core::cluster::ClusterConfig;
use llmfit_core::fit::{CalcConfig, ClusterEngine, ModelFit, SortColumn};
use llmfit_core::hardware::SystemSpecs;
use llmfit_core::hwprofile::HardwareProfile;
use llmfit_core::models::{ModelDatabase, matches_provider_filter};
use llmfit_core::plan::{PlanRequest, estimate_model_plan_with_config, resolve_model_selector};
use llmfit_core::quality;
use llmfit_core::share;
use llmfit_core::storage::{
    ScratchPolicy, StorageRequest, StorageSelection, estimate_storage, parse_storage_size,
};

fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|_| format!("invalid positive integer: {value}"))?;
    if parsed == 0 {
        return Err("value must be at least 1".to_string());
    }
    Ok(parsed)
}

fn parse_memory_arg(value: &str) -> Result<String, String> {
    llmfit_core::hardware::parse_memory_size(value)
        .map(|_| value.to_string())
        .ok_or_else(|| "expected a size like 32G, 32000M or 1.5T".to_string())
}

fn parse_percent(value: &str) -> Result<f64, String> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| format!("invalid percentage: {value}"))?;
    if !(parsed > 0.0 && parsed <= 100.0) {
        return Err("percentage must be greater than 0 and at most 100".to_string());
    }
    Ok(parsed)
}

fn parse_budget_gb(value: &str) -> Result<f64, String> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| format!("invalid memory budget: {value}"))?;
    if !(parsed.is_finite() && parsed > 0.0) {
        return Err("memory budget must be a finite number of GB greater than 0".to_string());
    }
    Ok(parsed)
}

const DEFAULT_DASHBOARD_HOST: &str = "127.0.0.1";
const DEFAULT_DASHBOARD_PORT: u16 = 8787;

#[derive(clap::ValueEnum, Clone, Copy, Debug)]
enum SortArg {
    /// Composite ranking score (default)
    Score,
    /// Estimated tokens/second
    #[value(alias = "tokens", alias = "toks", alias = "throughput")]
    Tps,
    /// Model parameter count
    Params,
    /// Memory utilization percentage
    #[value(alias = "memory", alias = "mem_pct", alias = "utilization")]
    Mem,
    /// Context window length
    #[value(alias = "context")]
    Ctx,
    /// Release date (newest first)
    #[value(alias = "release", alias = "released")]
    Date,
    /// Use-case grouping
    #[value(alias = "use_case", alias = "usecase")]
    Use,
    /// Model provider
    #[value(alias = "prov", alias = "vendor")]
    Provider,
}

impl From<SortArg> for SortColumn {
    fn from(value: SortArg) -> Self {
        match value {
            SortArg::Score => SortColumn::Score,
            SortArg::Tps => SortColumn::Tps,
            SortArg::Params => SortColumn::Params,
            SortArg::Mem => SortColumn::MemPct,
            SortArg::Ctx => SortColumn::Ctx,
            SortArg::Date => SortColumn::ReleaseDate,
            SortArg::Use => SortColumn::UseCase,
            SortArg::Provider => SortColumn::Provider,
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug)]
enum FitArg {
    All,
    Perfect,
    Good,
    Marginal,
    Tight,
    Runnable,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug)]
enum StorageSelectionArg {
    /// Highest-ranked runnable models, using the existing fit score
    Score,
    /// Largest runnable models by estimated weight storage
    Largest,
}

#[derive(clap::Args)]
struct StorageArgs {
    /// Number of distinct runnable models to keep
    #[arg(long, default_value_t = 3, value_parser = parse_positive_usize)]
    keep: usize,
    #[arg(long, value_enum, default_value_t = StorageSelectionArg::Score)]
    selection: StorageSelectionArg,
    /// Space for OS, apps, and other files (decimal GB; GiB/TiB explicitly binary)
    #[arg(long, default_value = "100G", value_name = "SIZE")]
    os_reserve: String,
    /// Extra download space: auto uses the largest selected model; 0 disables it
    #[arg(long, default_value = "auto", value_name = "auto|SIZE")]
    scratch: String,
    /// Percentage of suggested SSD capacity to keep free (0-99)
    #[arg(long, default_value_t = 15, value_parser = clap::value_parser!(u8).range(..=99))]
    headroom: u8,
    /// Select only Perfect fits (otherwise Perfect, Good, and Marginal)
    #[arg(long)]
    perfect: bool,
    /// Filter by model name, provider, or parameter size (case-insensitive)
    #[arg(long, value_name = "QUERY")]
    search: Option<String>,
}

#[derive(Parser)]
#[command(name = "llmfit")]
#[command(about = "Right-size LLM models to your system's hardware")]
#[command(long_about = "\
Right-size LLM models to your system's hardware.

llmfit detects your system's RAM, CPU, and GPU (NVIDIA, AMD, Apple Silicon),
then scores every model in its database for fit, speed, and quality. It can
recommend models, compare them side-by-side, plan hardware upgrades, download
GGUF weights, and launch inference — all from a single binary.

GLOBAL FLAGS:
  --json             Output structured JSON (for tool/agent integration).
                     Always exits 0 on success, 1 on error. doctor, download,
                     hf-search, run, serve and update print text only and
                     refuse it.
  --codes            With --json on fit, recommend, info, concurrency, plan or
                     storage: print machine codes (good, gpu, mlx) for
                     fit_level, run_mode, runtime and capabilities. The display
                     strings and Rust variant names are deprecated; codes
                     become the default in the next major release.
  --memory <SIZE>    Override GPU VRAM (e.g. \"32G\", \"32000M\", \"1.5T\").
  --memory-percent <PERCENT>
                     Use this percentage of detected GPU VRAM (e.g. 90, 87.5).
  --ram <SIZE>       Override system RAM (e.g. \"64G\", \"128000M\").
  --ram-percent <PERCENT>
                     Use this percentage of detected system RAM.
  --cpu-cores <N>    Override detected CPU core count.
  --profile <NAME>   Score against a whole hardware profile (name or path to a
                     profile JSON) instead of this machine. Sets capacity,
                     unified memory, and the bandwidth/compute figures the
                     throughput estimate needs. Conflicts with --memory,
                     --memory-percent, --ram, --ram-percent, and --cpu-cores.
                     See `llmfit hardware list`.
  --llama-cpp-path <PATH>
                     Directory containing llama.cpp binaries. Overrides
                     LLAMA_CPP_PATH for this invocation when the directory exists.
  --max-context N    Cap context length for memory estimation (tokens).
                     Falls back to OLLAMA_CONTEXT_LENGTH env var if unset.

EXIT CODES:
  0  Success
  1  Any error (hardware detection failure, model not found, network error, etc.)

ENVIRONMENT VARIABLES:
  OLLAMA_CONTEXT_LENGTH  Default context-length cap when --max-context is not set.")]
#[command(after_long_help = "For a compact summary, use -h instead of --help.")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Show only models that perfectly match recommended specs
    #[arg(short, long)]
    perfect: bool,

    /// Default fit view: append a concurrent-session estimate per model (issue #140)
    #[arg(long)]
    concurrency: bool,

    /// Show only models with tool/function-call capability
    #[arg(long)]
    tool_use: bool,

    /// Show only uncensored models (abliterated, Heretic, "uncensored" repos,
    /// or tagged uncensored/abliterated on Hugging Face)
    #[arg(long)]
    uncensored: bool,

    /// Limit number of results
    #[arg(short = 'n', long)]
    limit: Option<usize>,

    /// Sort column for CLI fit output
    #[arg(long, value_enum, default_value_t = SortArg::Score)]
    sort: SortArg,

    /// Use classic CLI table output instead of TUI
    #[arg(long)]
    cli: bool,

    /// Output results as JSON (for tool integration). doctor, download,
    /// hf-search, run, serve and update refuse it. On fit, recommend,
    /// info, concurrency, plan and storage, the display strings and Rust
    /// variant names in fit_level, run_mode, runtime and capabilities are
    /// deprecated: see --codes.
    #[arg(long, global = true)]
    json: bool,

    /// With JSON output from fit, recommend, info, concurrency, plan or
    /// storage, print machine codes for fit_level, run_mode, runtime and
    /// capabilities, as the REST API and MCP do. The display text stays under
    /// fit_label, run_mode_label, target_fit_label and runtime_label. Codes
    /// become the default in the next major release.
    #[arg(long, global = true)]
    codes: bool,

    /// Output results as CSV (for spreadsheet / data analysis). Applies to
    /// fit, recommend and cluster plan; other commands refuse it.
    #[arg(long, global = true)]
    csv: bool,

    /// Override GPU VRAM size (e.g. "32G", "32000M", "1.5T").
    /// Useful when GPU memory autodetection fails.
    #[arg(long, value_name = "SIZE", value_parser = parse_memory_arg, global = true)]
    memory: Option<String>,

    /// Use this percentage of detected GPU VRAM (e.g. "90", "87.5").
    /// Applies to every detected GPU. Requires detected VRAM.
    #[arg(long, value_name = "PERCENT", value_parser = parse_percent, conflicts_with = "memory", global = true)]
    memory_percent: Option<f64>,

    /// Override system RAM (e.g. "64G", "128000M", "1T").
    /// Useful for evaluating model fit against target hardware.
    #[arg(long, value_name = "SIZE", value_parser = parse_memory_arg, global = true)]
    ram: Option<String>,

    /// Use this percentage of detected system RAM (e.g. "80", "87.5").
    /// On unified-memory systems this also caps GPU VRAM.
    #[arg(long, value_name = "PERCENT", value_parser = parse_percent, conflicts_with = "ram", global = true)]
    ram_percent: Option<f64>,

    /// Override detected CPU core count.
    /// Useful for evaluating model fit against target hardware.
    #[arg(long, value_name = "CORES", value_parser = parse_positive_usize, global = true)]
    cpu_cores: Option<usize>,

    /// Score models against a hardware profile instead of this machine:
    /// a profile name (see `llmfit hardware list`) or a path to a profile
    /// JSON file. A profile describes a whole machine — capacity, unified
    /// memory, memory bandwidth, fp16 throughput — so it replaces the
    /// single-field overrides rather than combining with them.
    /// Rejected by `doctor`, which reports this machine's own detection.
    /// Also rejected with `--cluster`: a single-machine profile applied to
    /// aggregate cluster specs describes hardware that does not exist.
    #[arg(long, value_name = "NAME|PATH", conflicts_with_all = ["memory", "memory_percent", "ram", "ram_percent", "cpu_cores", "cluster"], global = true)]
    profile: Option<String>,
    /// Directory containing llama.cpp binaries (`llama-cli`, `llama-server`).
    /// Overrides LLAMA_CPP_PATH for this invocation when the directory exists.
    #[arg(long, value_name = "PATH", global = true)]
    llama_cpp_path: Option<std::path::PathBuf>,

    /// Cap context length used for memory estimation (tokens).
    /// Falls back to OLLAMA_CONTEXT_LENGTH if not set.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..), global = true)]
    max_context: Option<u32>,

    /// Size memory for an agent loop: the number of tool turns the transcript
    /// is expected to absorb. Every turn appends a call and its result, so the
    /// KV cache grows while the weights stay put. Use with
    /// `--agent-turn-tokens`; the context estimated is the default base plus
    /// turns x tokens, and the assumption is printed on stderr.
    /// Cannot be combined with `--max-context`.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..), global = true)]
    agent_turns: Option<u32>,

    /// Tokens one agent tool turn appends to the transcript (the call plus its
    /// result). Use with `--agent-turns`.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..), global = true)]
    agent_turn_tokens: Option<u32>,

    /// Force the interactive TUI, ignoring any subcommand or output flags.
    /// Useful in Docker where a baked-in CMD would otherwise run a subcommand:
    /// docker run --rm -it ghcr.io/alexsjones/llmfit --tui
    #[arg(long, global = true)]
    tui: bool,

    /// Do not auto-start the background dashboard server
    #[arg(long, global = true)]
    no_dashboard: bool,

    /// localmaxxing.com API key for community benchmark data.
    /// Falls back to LOCALMAXXING_API_KEY env var.
    #[arg(long, value_name = "KEY", env = "LOCALMAXXING_API_KEY")]
    api_key: Option<String>,

    /// Use cluster configuration for memory/GPU detection.
    /// Overrides local hardware detection with aggregated cluster resources.
    #[arg(long, global = true, conflicts_with = "no_cluster")]
    cluster: bool,

    /// Skip cluster detection even if a cluster config exists.
    /// Suppresses the "cluster config detected" hint message.
    #[arg(long, global = true, conflicts_with = "cluster")]
    no_cluster: bool,

    /// Engine a cluster fit is planned for (`vllm` or `sglang`).
    ///
    /// vLLM is the default. SGLang uses the tensor-parallel and pipeline rules
    /// it inherited from vLLM, so the split and the memory figures do not
    /// change; the notes name the engine. Use with `--cluster` on fit, info,
    /// recommend, diff, concurrency or storage, or with `cluster plan` and
    /// `cluster place`.
    #[arg(long, global = true, value_name = "ENGINE", value_parser = parse_cluster_engine)]
    engine: Option<ClusterEngine>,
}

fn parse_cluster_engine(s: &str) -> Result<ClusterEngine, String> {
    ClusterEngine::parse(s)
        .ok_or_else(|| format!("unknown engine '{s}'. Valid options: vllm, sglang"))
}

#[derive(Subcommand)]
enum Commands {
    /// Show system hardware specifications
    #[command(long_about = "\
Show system hardware specifications.

Detects RAM, CPU, and GPU (NVIDIA via nvidia-smi, AMD via rocm-smi/sysfs,
Apple Silicon via system_profiler). On unified-memory systems (Apple Silicon),
VRAM is reported as system RAM.

PRECONDITIONS:
  None. GPU detection is best-effort and fails silently if tools are missing.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success

AGENT USAGE:
  llmfit system --json

  JSON output fields: { system: { cpu, ram_gb, gpu_name, gpu_vram_gb,
  gpu_backend, unified_memory, os } }")]
    System,

    /// List, inspect, and validate hardware profiles
    #[command(long_about = "\
List, inspect, and validate hardware profiles.

A hardware profile names a whole machine — memory capacity, unified-memory
topology, memory bandwidth, and fp16 matmul throughput — so `--profile` can
score models against hardware you don't have without a pile of single-field
overrides. Bundled profiles are embedded in the binary; user profiles live in
the directory printed by `llmfit hardware path` and shadow a bundled profile
of the same name.

PRECONDITIONS:
  None. `show` also reports what the profile would change on this machine,
  which runs hardware detection.

SIDE EFFECTS:
  None — read-only. No directory is created.

EXIT CODES:
  0  Success
  1  Unknown profile, unreadable file, or a validation failure

AGENT USAGE:
  llmfit hardware list --json
  llmfit hardware show ryzen-ai-max-plus-395 --json
  llmfit hardware validate ./my-box.json --json
  llmfit hardware path --json

  `list --json` fields: { profiles: [{ name, origin, total_ram_gb,
  unified_memory, gpu_memory_bandwidth_gbps, ddr_bandwidth_gbps,
  gpu_compute_tflops_fp16, calibration_entries }], errors: [{ path, error }] }")]
    Hardware {
        #[command(subcommand)]
        action: HardwareAction,
    },

    /// Print a hardware diagnostic report for bug reports
    #[command(long_about = "\
Print a hardware diagnostic report for GitHub bug reports.

Captures the raw output of every external tool GPU detection shells out to
(nvidia-smi, rocm-smi, sysfs, lspci, system_profiler, WMI, vulkaninfo,
npu-smi) alongside what llmfit actually detected, so detection bugs can be
reproduced — and turned into regression tests — from the report alone.

It also shows the latest llmfit release and, when it is newer than this
build, the upgrade command for the way llmfit was installed. llmfit never
upgrades itself.

PRECONDITIONS:
  None. Missing tools are reported as unavailable, which is itself useful.
  --profile is rejected: this report describes the machine it runs on. Use
  `llmfit hardware show <NAME>` to inspect a profile.

SIDE EFFECTS:
  One HTTPS request to github.com, to read the latest release tag. Skip it
  with --no-update-check. Offline, the latest release shows as unknown.
  Nothing is written. Output contains hardware model names and driver info
  only; no hostnames, usernames, or serial numbers.

EXIT CODES:
  0  Success

AGENT USAGE:
  llmfit doctor > llmfit-doctor.md

  Output is Markdown; attach or paste it into a GitHub issue.")]
    Doctor {
        /// Do not ask github.com for the latest release
        #[arg(long)]
        no_update_check: bool,
    },

    /// Generate a Kubernetes DRA ResourceClaim encoding the model's fit
    #[command(long_about = "\
Generate a Kubernetes DRA ResourceClaim (or ResourceClaimTemplate) whose CEL
selector encodes the model's fit inequality against attributes published by
the llmfit.ai DRA driver (llmfit-dra). Constants (weights size, memory floor,
bandwidth floor) are resolved from the model database and inlined; the YAML
is printed on stdout with provenance comments.

PRECONDITIONS:
  None locally. Applying the output requires a cluster running llmfit-dra
  (Kubernetes >= 1.34) with its shipped DeviceClasses.

SIDE EFFECTS:
  None — prints YAML; pipe to kubectl to apply.

EXIT CODES:
  0  Success
  1  Unknown/ambiguous model, or invalid bounds

AGENT USAGE:
  llmfit claim qwen2.5-32b --min-tps 20 | kubectl apply -f -
  llmfit claim mistral-7b --template > claim-template.yaml")]
    Claim {
        /// Model name (exact or unambiguous partial match)
        model: String,
        /// Minimum acceptable decode speed, tokens/second
        #[arg(long, default_value_t = 20.0)]
        min_tps: f64,
        /// Override the database entry's quantization (e.g. Q4_K_M, Q8_0)
        #[arg(long)]
        quant: Option<String>,
        /// Backend efficiency percentage used in the fit inequality
        #[arg(long, default_value_t = 55)]
        efficiency: u32,
        /// DeviceClass the claim requests against
        #[arg(long, default_value = "llmfit.ai")]
        device_class: String,
        /// Emit a ResourceClaimTemplate (for pod templates) instead of a ResourceClaim
        #[arg(long)]
        template: bool,
        /// metadata.name for the generated object (default: derived from the model name)
        #[arg(long)]
        name: Option<String>,
    },

    /// List all available LLM models
    #[command(long_about = "\
List all available LLM models.

Prints every model in the embedded database with name, provider, parameter
count, quantization, and context length. No hardware analysis is performed.

PRECONDITIONS:
  None.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success

AGENT USAGE:
  llmfit list --json

  JSON output: array of model objects with fields: name, provider,
  parameter_count, min_ram_gb, recommended_ram_gb, min_vram_gb,
  quantization, context_length, use_case, capabilities.")]
    List {
        /// Sort models by column: date, params, ctx, mem
        #[arg(long, value_enum, default_value_t = SortArg::Date)]
        sort: SortArg,
    },

    /// Find models that fit your system (classic table output)
    #[command(long_about = "\
Find models that fit your system (classic table output).

Detects hardware, scores every model for fit/speed/quality, and prints a
ranked table. Models incompatible with the detected backend are hidden
unless --show-incompatible is set; those rows are marked as non-runnable.

PRECONDITIONS:
  Requires hardware detection (GPU via nvidia-smi/rocm-smi/system_profiler).
  Use --memory to override GPU VRAM if autodetection fails.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success
  1  Hardware detection or internal error

AGENT USAGE:
  llmfit fit --json
  llmfit fit --json --perfect -n 5
  llmfit fit --json --providers unsloth,bartowski
  llmfit fit --json --sort tps

  JSON output fields: { system: {...}, models: [{ name, provider,
  parameter_count, fit_level, run_mode, score, score_components,
  estimated_tps, disk_size_gb, memory_required_gb,
  memory_available_gb, utilization_pct, best_quant, use_case,
  runtime }] }

  fit_level, run_mode, runtime and capabilities carry display strings
  (deprecated). Add --codes for the machine codes; the next major release
  makes them the default.")]
    Fit {
        /// Include backend-incompatible models, marked as non-runnable
        #[arg(long)]
        show_incompatible: bool,

        /// Show only models that perfectly match recommended specs
        #[arg(short, long)]
        perfect: bool,

        /// Show only models with tool/function-call capability
        #[arg(long)]
        tool_use: bool,

        /// Show only uncensored models (abliterated, Heretic, "uncensored" repos,
        /// or tagged uncensored/abliterated on Hugging Face)
        #[arg(long)]
        uncensored: bool,

        /// Filter by canonical or GGUF providers (comma-separated, case-insensitive)
        #[arg(long, value_delimiter = ',', value_name = "PROVIDER")]
        providers: Vec<String>,

        /// Limit number of results
        #[arg(short = 'n', long)]
        limit: Option<usize>,

        /// Sort column for fit output
        #[arg(long, value_enum, default_value_t = SortArg::Score)]
        sort: SortArg,

        /// Append a concurrent-session estimate per model at its usable context (issue #140)
        #[arg(long)]
        concurrency: bool,
    },

    /// Search for specific models
    #[command(long_about = "\
Search for specific models.

Searches the embedded model database by name, provider, or parameter size.
No hardware analysis is performed.

PRECONDITIONS:
  None.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success (even if no matches found)

AGENT USAGE:
  llmfit search \"qwen\" --json

  JSON output: array of matching model objects, same fields as
  'llmfit list --json'. An empty array when nothing matches locally; the
  HuggingFace fallback is skipped.")]
    Search {
        /// Search query (model name, provider, or size)
        query: String,
    },

    /// Show detailed information about a specific model
    #[command(long_about = "\
Show detailed information about a specific model.

Looks up a model by name (or partial name) and displays full specs plus a
hardware fit analysis against the current system.

PRECONDITIONS:
  None. Hardware detection runs automatically for fit analysis.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success
  1  No model found, or ambiguous partial match

AGENT USAGE:
  llmfit info \"llama-3.1-8b\" --json

  JSON output fields: { system: {...}, models: [{ <single model with full
  fit analysis: name, fit_level, run_mode, score, score_components,
  estimated_tps, memory_required_gb, utilization_pct, ... > }] }

  fit_level, run_mode, runtime and capabilities carry display strings
  (deprecated). Add --codes for the machine codes; the next major release
  makes them the default.")]
    Info {
        /// Model name or partial name to look up
        model: String,
    },

    /// Compare two models side-by-side, or auto-compare top N filtered models
    #[command(long_about = "\
Compare two models side-by-side, or auto-compare top N filtered models.

When two model selectors are given, compares those two models. When none are
given, picks the top N models (default 2) after applying fit-level and sort
filters, and compares them.

PRECONDITIONS:
  Requires hardware detection for fit analysis. At least 2 models must pass
  the filter for auto-compare mode.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success
  1  Model not found, ambiguous selector, fewer than 2 candidates, or
     both selectors resolve to the same model

AGENT USAGE:
  llmfit diff --json
  llmfit diff \"llama-8b\" \"qwen-7b\" --json
  llmfit diff --json --fit good --sort tps -n 3

  JSON output fields: { system: {...}, models: [{ name, fit_level,
  run_mode, score, estimated_tps, memory_required_gb, ... }] }")]
    Diff {
        /// First model selector (name or unique partial name)
        model_a: Option<String>,

        /// Second model selector (name or unique partial name)
        model_b: Option<String>,

        /// Sort column before selecting candidates
        #[arg(long, value_enum, default_value_t = SortArg::Score)]
        sort: SortArg,

        /// Fit-level filter before candidate selection
        #[arg(long, value_enum, default_value_t = FitArg::Runnable)]
        fit: FitArg,

        /// Number of top models to include when model names are omitted
        #[arg(short = 'n', long, default_value_t = 2)]
        limit: usize,
    },

    /// Estimate concurrent-session capacity for a model (issue #140)
    #[command(long_about = "\
Estimate how many concurrent inference sessions of a model fit in the memory
pool at a range of context lengths.

Model weights and fixed runtime overhead are resident once; each concurrent
session adds one KV cache at the chosen context, so:
  sessions(ctx) = floor((pool - weights_resident) / kv_cache(ctx))
The KV term is GQA- and layout-aware. This is a memory-capacity ceiling
(sessions resident), not a throughput figure under concurrent load.

INSTANCES MODE (--instances):
  Counts separate instances instead, each with its own weights, runtime
  overhead and KV cache, for setups that run one process per user or tenant.
  One row per quantization llmfit considers for the model, or only --quant,
  at --context. Without --context, use the agent workload when supplied,
  otherwise 4k. On discrete GPUs instances pack per card, against each
  card's free VRAM when every card reports it and its capacity
  otherwise; an instance that fits no single card falls back to the pooled
  VRAM and is flagged. In cluster mode each instance stays on one GPU, with
  no pooled fallback. Unified memory is one pool per machine; without a GPU,
  and for bitnet.cpp, the pool is available RAM. Every pool keeps the 2%
  headroom fit keeps. --users does not apply.

JSON OUTPUT (--json):
  fit_level and run_mode carry Rust variant names (TooTight, Gpu), which are
  deprecated. Add --codes for the machine codes (too_tight, gpu), with the
  display text under fit_label and run_mode_label; the next major release
  makes them the default. With --instances the document carries the rows
  under the instances key, without fit_level or run_mode, so --codes is
  refused there.

PRECONDITIONS:
  Requires hardware detection. Use --memory / --profile to model other hardware.

SIDE EFFECTS:
  None -- read-only.

EXIT CODES:
  0  Success
  1  Unknown/ambiguous model or bad argument

AGENT USAGE:
  llmfit concurrency qwen2.5-32b --json
  llmfit concurrency llama-3.1-8b --context 32768
  llmfit concurrency mistral-7b --users 16
  llmfit concurrency qwen2.5-32b --instances --context 8192 --json")]
    Concurrency {
        /// Model selector (name or unique partial name)
        model: String,
        /// Weight quantization override (e.g. Q4_K_M, Q8_0). Defaults to the best fit.
        #[arg(long)]
        quant: Option<String>,
        /// KV cache element representation (fp16, fp8, q8_0, q4_0, tq). Defaults to fp16.
        #[arg(long, value_name = "KV")]
        kv_quant: Option<String>,
        /// Report a single context instead of the 4k-256k ladder (tokens).
        #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
        context: Option<u32>,
        /// Also report the largest context that fits this many concurrent sessions.
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
        users: Option<u32>,
        /// Count separate instances, each with its own weights and KV cache,
        /// per quantization instead of sessions sharing one copy (issue #542).
        #[arg(long, conflicts_with = "users")]
        instances: bool,
    },

    /// Plan hardware requirements for a specific model configuration
    #[command(long_about = "\
Plan hardware requirements for a specific model configuration.

Estimates VRAM/RAM requirements, expected throughput, and recommended hardware
for running a model at a given context length and quantization. Useful for
capacity planning and hardware purchasing decisions.

PRECONDITIONS:
  Model must exist in the embedded database (use 'llmfit search' to verify).

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success
  1  Model not found or invalid configuration

AGENT USAGE:
  llmfit plan \"llama-3.1-70b\" --context 8192 --json
  llmfit plan \"qwen-72b\" --context 4096 --quant Q4_K_M --target-tps 15 --json

  JSON output: PlanEstimate object with fields: model_name, provider, context,
  quantization, disk_size_gb, kv_quant, target_tps, minimum, recommended,
  run_paths, current, upgrade_deltas, kv_alternatives, estimate_notice.
  disk_size_gb estimates weight storage at the planned quant; it excludes
  KV cache, runtime buffers, and download scratch.

  current.fit_level, current.run_mode, run_paths[].fit_level and
  upgrade_deltas[].target_fit carry Rust variant names (TooTight, CpuOffload),
  which are deprecated. Add --codes for the machine codes (too_tight,
  cpu_offload), with the display text under fit_label, run_mode_label and
  target_fit_label; the next major release makes them the default.")]
    Plan {
        /// Model selector (name or unique partial name)
        model: String,

        /// Context length for estimation (tokens)
        #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
        context: u32,

        /// Quantization override (e.g. Q4_K_M, Q8_0, mlx-4bit)
        #[arg(long)]
        quant: Option<String>,

        /// KV cache element representation (fp16, fp8, q8_0, q4_0, tq).
        /// Defaults to fp16. `tq` is TurboQuant, vLLM + CUDA only and
        /// experimental (not in upstream vLLM yet).
        #[arg(long, value_name = "KV")]
        kv_quant: Option<String>,

        /// Target decode speed in tokens/sec
        #[arg(long, value_name = "TOK_S")]
        target_tps: Option<f64>,
    },

    /// Estimate SSD capacity for a library of runnable models
    #[command(long_about = "\
Estimate SSD capacity for a library of models used sequentially.

Select up to --keep runnable models, then add their estimated weight sizes,
an OS/apps reserve, and download scratch. Suggest a decimal SSD capacity
with the requested free headroom. Models already installed still count.
Use --selection largest for conservative sizing within the matching models.

SIZE UNITS:
  G/GB, M/MB and T/TB are decimal; GiB/MiB/TiB are explicitly binary.
  Bare numbers are GB. These differ from the legacy hardware memory parser.

SIDE EFFECTS:
  None — reads the catalog and hardware; no downloads or disk-usage scan.

EXIT CODES:
  0  Report produced (warnings explain empty/partial results or no SSD tier)
  1  Invalid configuration or data; --csv is not supported
  2  Invalid command-line syntax

AGENT USAGE:
  llmfit --memory 128G --ram 128G --cpu-cores 18 storage --keep 3 --json
  llmfit --profile ryzen-ai-max-plus-395 storage --selection largest --json

  JSON: { system: {...}, storage: { models, selection, keep_requested,
  selected_count, eligible_count, library_gb, os_reserve_gb,
  download_scratch_gb, scratch_policy, headroom_percent, need_gb,
  target_capacity_gb, minimum_ssd_gb, suggested_ssd_gb, warnings, ... } }
  SSD recommendations are null if no models match or no tier is large enough.

  storage.models[].fit_level and runtime carry Rust variant names (Good,
  LlamaCpp), which are deprecated. Add --codes for the machine codes (good,
  llamacpp), with the display text under fit_label and runtime_label; the next
  major release makes them the default.")]
    Storage(StorageArgs),

    /// Recommend top models for your hardware (JSON-friendly)
    #[command(long_about = "\
Recommend top models for your hardware (JSON-friendly).

Analyzes all models against detected hardware and returns the top N ranked
recommendations. Supports filtering by use case, fit level, inference runtime,
model capabilities, and license. JSON output is enabled by default.

PRECONDITIONS:
  Requires hardware detection. Use --memory to override GPU VRAM if needed.

SIDE EFFECTS:
  None — read-only.

EXIT CODES:
  0  Success
  1  Hardware detection or internal error

AGENT USAGE:
  llmfit recommend
  llmfit recommend -n 3 --use-case coding --min-fit good
  llmfit recommend --runtime mlx --capability vision
  llmfit recommend --force-runtime llamacpp  # get llama.cpp results on Apple Silicon
  llmfit recommend --license apache-2.0,mit
  llmfit recommend --models 'Qwen/Qwen3-8B,meta-llama/Llama-3.1-8B'  # only an approved list
  llmfit recommend --output-llamacpp  # include llama.cpp commands in output
  llmfit --cluster recommend --family GLM-5.3  # best GLM-5.3 variant for the cluster

  JSON output is the default. Fields: { system: {...}, models: [{ name,
  provider, parameter_count, fit_level, run_mode, score, score_components
  { quality, speed, fit, context }, estimated_tps, disk_size_gb,
  memory_required_gb, memory_available_gb, utilization_pct, best_quant,
  effective_context_length, use_case, license, runtime, capabilities,
  llamacpp_command (when --output-llamacpp) }] }

  fit_level, run_mode, runtime and capabilities carry display strings
  (deprecated). Add --codes for the machine codes; the next major release
  makes them the default.")]
    Recommend {
        /// Limit number of recommendations (default 5; every listed model
        /// when --models is given)
        #[arg(short = 'n', long)]
        limit: Option<usize>,

        /// Filter by use case: general, coding, reasoning, chat, multimodal, embedding
        #[arg(long, value_name = "CATEGORY")]
        use_case: Option<String>,

        /// Restrict the ranking to a comma-separated list of model names.
        /// Every listed model is shown unless you pass --min-fit yourself
        #[arg(long, value_name = "MODELS", conflicts_with = "family")]
        models: Option<String>,

        /// Filter by minimum fit level: perfect, good, marginal
        /// (default marginal, or none with --models)
        #[arg(long)]
        min_fit: Option<String>,

        /// Filter by inference runtime: mlx, llamacpp, vllm, bitnetcpp, any.
        /// On Apple Silicon, llamacpp returns GGUF models estimated for llama.cpp
        #[arg(long, default_value = "any")]
        runtime: String,

        /// Force a specific runtime override, bypassing automatic selection
        /// (e.g. get llama.cpp recommendations on Apple Silicon instead of MLX)
        #[arg(long, value_name = "RUNTIME")]
        force_runtime: Option<String>,

        /// Filter by capability: vision, tool_use, audio, tts (comma-separated)
        #[arg(long, value_name = "CAPS")]
        capability: Option<String>,

        /// Filter by license (comma-separated, e.g. "apache-2.0,mit")
        #[arg(long, value_name = "LICENSE")]
        license: Option<String>,

        /// Output as JSON (default for recommend)
        #[arg(long, default_value = "true")]
        json: bool,

        /// Include suggested llama.cpp commands in output for llama.cpp-compatible models
        #[arg(long)]
        output_llamacpp: bool,

        /// Rank the variants of one model family for vLLM serving instead
        /// of the whole catalog, e.g. `--family GLM-5.3`. Each repo is sized
        /// at the precision its name declares (BF16, FP8, 4-bit) and the
        /// highest-fidelity variant that fits comes first. Formats vLLM does
        /// not serve (EXL, GGUF, MLX) are left out. Best with `--cluster`
        #[arg(long, value_name = "NAME", conflicts_with_all = ["use_case", "force_runtime", "output_llamacpp"])]
        family: Option<String>,
    },

    /// Download a GGUF model from HuggingFace for use with llama.cpp
    #[command(long_about = "\
Download a GGUF model from HuggingFace for use with llama.cpp.

Accepts a HuggingFace repo ID, a search query, or a known model name.
Automatically selects the best quantization that fits your hardware unless
--quant is specified. Use --list to browse available files without downloading.

PRECONDITIONS:
  Network access to huggingface.co. Hardware detection runs for auto quant
  selection (override with --budget or --quant).

SIDE EFFECTS:
  Downloads a GGUF file to the local model cache directory
  (~/.cache/llmfit/models/ or platform equivalent).
  Pass --output-dir to write to a different location (e.g. a shared NFS volume).

EXIT CODES:
  0  Success
  1  Model/repo not found, no GGUF files available, network error, or
     download failure

AGENT USAGE:
  No --json support. Parse stdout for progress and completion messages.
  Use --list to enumerate available quantizations before downloading.")]
    Download {
        /// Model to download. Can be:
        ///   - HuggingFace repo (e.g. "bartowski/Llama-3.1-8B-Instruct-GGUF")
        ///   - Search query (e.g. "llama 8b")
        ///   - Known model name (e.g. "llama-3.1-8b-instruct")
        model: String,

        /// Specific GGUF quantization to download (e.g. "Q4_K_M", "Q8_0").
        /// If omitted, selects the best quantization that fits your hardware.
        #[arg(short, long)]
        quant: Option<String>,

        /// Maximum memory budget in GB for quantization selection
        #[arg(long, value_name = "GB", value_parser = parse_budget_gb)]
        budget: Option<f64>,

        /// List available GGUF files in the repo without downloading
        #[arg(long)]
        list: bool,

        /// Override the destination directory for the downloaded GGUF file.
        /// Defaults to the platform-specific models cache
        /// (~/.cache/llmfit/models/ or equivalent).
        #[arg(long, value_name = "PATH")]
        output_dir: Option<std::path::PathBuf>,
    },

    /// Search HuggingFace for GGUF models compatible with llama.cpp
    #[command(long_about = "\
Search HuggingFace for GGUF models compatible with llama.cpp.

Queries the HuggingFace Hub API for repositories containing GGUF model files.
Results include the repository ID and model type.

PRECONDITIONS:
  Network access to huggingface.co.

SIDE EFFECTS:
  None — read-only (network query only).

EXIT CODES:
  0  Success (even if no results found)

AGENT USAGE:
  No --json support. Parse the tabular stdout output, or use the llmfit
  REST API ('llmfit serve') for programmatic access.")]
    HfSearch {
        /// Search query (model name, architecture, etc.)
        query: String,

        /// Maximum number of results
        #[arg(short = 'n', long, default_value = "10")]
        limit: usize,
    },

    /// Fetch the latest LLM models from HuggingFace and update the local cache.
    ///
    /// Models are saved to ~/.llmfit/hf_models_cache.json and automatically
    /// included the next time you run llmfit (no rebuild required).
    Update {
        /// Number of trending models to fetch
        #[arg(long, default_value = "100")]
        trending: usize,

        /// Number of top-downloaded models to fetch (0 to skip)
        #[arg(long, default_value = "50")]
        downloads: usize,

        /// HuggingFace API token for higher rate limits.
        /// Can also be supplied via the HF_TOKEN environment variable.
        #[arg(long)]
        token: Option<String>,

        /// Show cache status without fetching any new models
        #[arg(long)]
        status: bool,

        /// Delete all cached models (resets to the embedded list)
        #[arg(long)]
        clear: bool,
    },

    /// Run a downloaded GGUF model with llama-cli or llama-server
    #[command(long_about = "\
Run a downloaded GGUF model with llama-cli or llama-server.

Launches an interactive chat session (default) or an OpenAI-compatible API
server (--server). The model can be specified as a file path or a name to
search in the local cache.

PRECONDITIONS:
  llama-cli (or llama-server with --server) must be installed and in PATH.
  A GGUF model file must exist locally (use 'llmfit download' first).

SIDE EFFECTS:
  Launches an external llama.cpp process. In server mode, binds to the
  specified port.

EXIT CODES:
  0  Clean exit from llama.cpp
  1  llama-cli/llama-server not found, model not found, or process error
  *  Other codes are proxied from the llama.cpp process

AGENT USAGE:
  No --json support. For API server mode, use:
    llmfit run <model> --server --port 8080
  Then interact via the OpenAI-compatible API at http://localhost:8080.")]
    Run {
        /// Model file or name to run. If a name is given, searches the local cache.
        model: String,

        /// Run as an OpenAI-compatible API server instead of interactive chat
        #[arg(long)]
        server: bool,

        /// Port for the API server (default: 8080)
        #[arg(long, default_value = "8080")]
        port: u16,

        /// Number of GPU layers to offload (-1 = all)
        #[arg(long, short = 'g', default_value = "-1")]
        ngl: i32,

        /// Context size in tokens
        #[arg(long, short = 'c', default_value = "4096")]
        ctx_size: u32,
    },

    /// Start llmfit REST API server for cluster/node scheduling workflows
    #[command(long_about = "\
Start llmfit REST API server for cluster/node scheduling workflows.

Exposes llmfit's hardware detection and model fitting as a REST API. Useful
for multi-node clusters, CI pipelines, and orchestration systems that need
to query hardware capabilities and model recommendations programmatically.

PRECONDITIONS:
  The specified host:port must be available for binding.

SIDE EFFECTS:
  Binds an HTTP server on the specified host and port (default 127.0.0.1:8787).
  Also serves the local web dashboard at `/` on the same host/port.
  Runs until terminated.

EXIT CODES:
  0  Clean shutdown
  1  Port binding failure or runtime error

AGENT USAGE:
  llmfit serve --port 8787
  llmfit serve --host 0.0.0.0 --port 8787  # expose to other machines
  All endpoints return JSON. See API.md for the full endpoint reference.")]
    Serve {
        /// Host interface to bind
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Port to listen on
        #[arg(long, default_value = "8787")]
        port: u16,

        /// Listen on a Unix domain socket instead of TCP (unix platforms
        /// only). Any stale socket file is replaced; the socket is created
        /// with mode 0660. Intended for same-host/same-pod consumers (e.g.
        /// the llmfit-dra DRA driver sidecar) where a TCP port on the host
        /// network is undesirable.
        #[arg(long, value_name = "PATH", conflicts_with_all = ["host", "port"])]
        unix_socket: Option<std::path::PathBuf>,

        /// Run as MCP server on stdio instead of HTTP
        #[arg(long)]
        mcp: bool,

        /// Publish events to NATS (requires nats feature)
        #[arg(long)]
        send_events: bool,

        /// NATS server URL
        #[arg(long, env = "NATS_URL", default_value = "nats://localhost:4222")]
        nats_url: String,
    },

    /// Benchmark inference performance against running providers
    Bench {
        /// Model name to benchmark (auto-detects provider if omitted)
        model: Option<String>,

        /// Provider to benchmark (auto, ollama, vllm, ferrum, lmstudio, mlx, llamacpp,
        /// openai_compat). `openai_compat` is any other OpenAI-compatible server:
        /// give its --url, --engine-name and --engine-version
        #[arg(long, default_value = "auto")]
        provider: String,

        /// Override provider endpoint URL
        #[arg(long)]
        url: Option<String>,

        /// Number of benchmark runs
        #[arg(long, default_value = "3")]
        runs: u32,

        /// Benchmark all discovered models across all running providers
        #[arg(long)]
        all: bool,

        /// Output results as JSON
        #[arg(long)]
        json: bool,

        /// Run quality benchmarks (role-based scoring for routing)
        #[arg(long)]
        quality: bool,

        /// Output routing matrix after quality benchmarks
        #[arg(long)]
        routing: bool,

        /// Probe whether the model really returns OpenAI-style tool calls
        /// (one `write` tool, --runs attempts): ok, flaky or broken.
        /// Probes one model, so it cannot be combined with --all.
        #[arg(long, conflicts_with = "all")]
        tool_calls: bool,

        /// Only test specific roles (comma-separated)
        #[arg(long)]
        roles: Option<String>,

        /// Custom quality benchmark config file (YAML)
        #[arg(long)]
        quality_config: Option<String>,

        /// Skip specific models by name substring (comma-separated)
        #[arg(long)]
        skip: Option<String>,

        /// Contribute results back to the project as a GitHub pull request
        /// (no `gh` CLI required; authenticates via the GitHub device flow).
        /// Shares all locally stored benchmarks; alone (no model, no --all)
        /// it uploads the stored backlog without benchmarking
        #[arg(long)]
        share: bool,

        /// With --share, print the submission payload and exit without contacting GitHub
        #[arg(long)]
        dry_run: bool,

        /// With --share, skip the confirmation prompt
        #[arg(long)]
        yes: bool,

        /// With --provider openai_compat: the engine's name, shown on the
        /// leaderboard. It cannot be the name of a provider llmfit knows
        #[arg(long)]
        engine_name: Option<String>,

        /// With --provider openai_compat: the engine's version
        #[arg(long)]
        engine_version: Option<String>,

        /// With --provider openai_compat: the engine's source repository (optional)
        #[arg(long)]
        engine_repo: Option<String>,

        /// With --cluster: the tensor-parallel size the endpoint was
        /// started with. vLLM does not report it, so without this the
        /// result records the layout llmfit plans for the model.
        #[arg(long, value_name = "N", conflicts_with_all = ["all", "quality", "routing", "tool_calls"], value_parser = clap::value_parser!(u32).range(1..))]
        tp: Option<u32>,

        /// With --cluster: the pipeline-parallel size the endpoint was
        /// started with (default 1 when --tp is given)
        #[arg(long, value_name = "N", requires = "tp", value_parser = clap::value_parser!(u32).range(1..))]
        pp: Option<u32>,

        /// With --cluster: what links the nodes, recorded with the result
        /// (e.g. "400GbE RoCE")
        #[arg(long, value_name = "TEXT", conflicts_with_all = ["quality", "routing", "tool_calls"])]
        interconnect: Option<String>,
    },

    /// Manage remote GPU cluster configuration
    Cluster {
        #[command(subcommand)]
        action: cluster_cli::ClusterAction,
    },
}

#[derive(Subcommand)]
enum HardwareAction {
    /// List every selectable profile (bundled and user)
    List,

    /// Show one profile's fields and what it would change on this machine
    Show {
        /// Profile name or path to a profile JSON file
        #[arg(id = "profile_name", value_name = "NAME|PATH")]
        profile: String,
    },

    /// Strictly validate profile files (unknown keys are errors)
    Validate {
        /// Profile JSON files to check
        #[arg(value_name = "PATH", required = true, num_args = 1..)]
        paths: Vec<std::path::PathBuf>,
    },

    /// Print the directory scanned for user profiles
    Path,
}

/// Bundled hardware override options from CLI flags.
pub(crate) struct HardwareOverrides {
    pub memory: Option<String>,
    pub memory_percent: Option<f64>,
    pub ram: Option<String>,
    pub ram_percent: Option<f64>,
    pub cpu_cores: Option<usize>,
    /// Raw `--profile` selector (name or path), resolved by [`detect_specs`].
    pub profile: Option<String>,
    /// `--cluster`: load and use the saved cluster config instead of local hardware detection.
    pub use_cluster: bool,
    /// `--no-cluster`: skip cluster detection entirely, even if a config exists.
    pub no_cluster: bool,
    /// `--json`: report a refused `--cluster` config as a JSON error document.
    pub json: bool,
}

impl HardwareOverrides {
    /// No overrides — hardware exactly as detected.
    pub(crate) fn none() -> Self {
        Self {
            memory: None,
            memory_percent: None,
            ram: None,
            ram_percent: None,
            cpu_cores: None,
            profile: None,
            use_cluster: false,
            no_cluster: false,
            json: false,
        }
    }

    /// The machine llmfit is running on: these overrides without
    /// `--profile`. Benchmarks are measured here, so they are recorded here;
    /// recorded under a profile's names they would pass for runs on the
    /// profiled hardware and calibrate it. `--profile` conflicts with every
    /// other capacity override and with `--cluster`, so only it is dropped.
    pub(crate) fn measured_machine(&self) -> Self {
        Self {
            memory: self.memory.clone(),
            memory_percent: self.memory_percent,
            ram: self.ram.clone(),
            ram_percent: self.ram_percent,
            cpu_cores: self.cpu_cores,
            profile: None,
            use_cluster: self.use_cluster,
            no_cluster: self.no_cluster,
            json: self.json,
        }
    }
}

/// Result of deciding whether to use the saved cluster config for detection.
#[derive(Debug)]
enum ClusterBase {
    /// Cluster config loaded successfully; derive the base specs from it.
    Use(ClusterConfig),
    /// `--cluster` was passed but no config is saved.
    Missing,
    /// `--cluster` was passed but the saved config could not be read or parsed.
    Invalid(String),
    /// Not requested; fall back to local single-node detection.
    Local,
}

/// Decide the base specs source from the `--cluster` flag.
///
/// Pure decision with no I/O, so it can be unit-tested with a stub loader: the
/// caller passes `ClusterConfig::load` and performs the side effects (printing,
/// exiting, probing) implied by the returned variant. The config is only read
/// when `--cluster` asks for it; a forced `--cluster` that cannot be loaded
/// must hard-fail rather than silently fall back to local detection.
fn decide_cluster_base(
    use_cluster: bool,
    load: impl FnOnce() -> Result<Option<ClusterConfig>, String>,
) -> ClusterBase {
    if !use_cluster {
        return ClusterBase::Local;
    }
    match load() {
        Ok(Some(cfg)) => ClusterBase::Use(cfg),
        Ok(None) => ClusterBase::Missing,
        Err(e) => ClusterBase::Invalid(e),
    }
}

/// What the "Using cluster config" banner reports, captured from the saved
/// config so it can be printed once the hardware overrides are applied.
#[derive(Debug, Clone, Copy)]
struct ClusterBanner {
    node_count: usize,
    /// Sum of every GPU's VRAM as the config states it.
    config_vram_gb: f64,
}

/// The "Using cluster config" line, describing the VRAM pool the fit
/// actually uses: `usable_vram_gb` is the tensor-parallel pool after
/// `--memory` / `--memory-percent` (smallest card × GPU count).
fn cluster_banner_line(
    banner: ClusterBanner,
    usable_vram_gb: f64,
    vram_overridden: bool,
) -> String {
    let nodes = llmfit_core::cluster::nodes_label(banner.node_count);
    if vram_overridden {
        let stated = if banner.config_vram_gb > 0.0 {
            format!("config says {:.0} GB", banner.config_vram_gb)
        } else {
            "config has no VRAM".to_string()
        };
        format!(
            "📡 Using cluster config: {}, {:.0} GB usable VRAM (VRAM override; {})",
            nodes, usable_vram_gb, stated
        )
    } else if usable_vram_gb + 0.05 < banner.config_vram_gb {
        format!(
            "📡 Using cluster config: {}, {:.0} GB total VRAM ({:.0} GB usable: tensor parallelism is bounded by the smallest GPU)",
            nodes, banner.config_vram_gb, usable_vram_gb
        )
    } else {
        format!(
            "📡 Using cluster config: {}, {:.0} GB total VRAM",
            nodes, banner.config_vram_gb
        )
    }
}

/// Refuse a `--cluster` run: a JSON error document on stdout under
/// `--json`, otherwise the `❌` line and its hint on stderr. Exits 1.
/// One sentence-separated message for the JSON error document.
fn join_problem_and_hint(problem: &str, hint: &str) -> String {
    let problem = problem.trim_end();
    if hint.is_empty() {
        return problem.to_string();
    }
    let sep = if problem.ends_with(['.', '!', '?', ':']) {
        " "
    } else {
        ". "
    };
    format!("{problem}{sep}{hint}")
}

fn refuse_cluster(json: bool, kind: &str, problem: &str, hint: &str) -> ! {
    if json {
        let message = join_problem_and_hint(problem, hint);
        display::display_json_error(kind, &message);
    } else {
        eprintln!("❌ {}", problem);
        if !hint.is_empty() {
            eprintln!("   {}", hint);
        }
    }
    std::process::exit(1);
}

/// Determine the BASE system specs (before `--ram` / `--memory` /
/// `--cpu-cores` overrides and before `--profile`), honoring `--cluster` /
/// `--no-cluster`.
///
/// Returns the banner facts when the base came from a cluster config, so
/// [`detect_specs_and_config`] can print the banner against the pool the
/// overrides leave, and decide whether to print the "overrides applied to
/// cluster profile" notice.
fn detect_base_specs(overrides: &HardwareOverrides) -> (SystemSpecs, Option<ClusterBanner>) {
    if overrides.no_cluster {
        return (SystemSpecs::detect(), None);
    }

    let cluster_path = ClusterConfig::config_path();
    let shown_path = cluster_path.as_deref().map_or_else(
        || "the cluster config".to_string(),
        |p| p.display().to_string(),
    );
    let json = overrides.json;

    match decide_cluster_base(overrides.use_cluster, ClusterConfig::load) {
        ClusterBase::Use(cfg) => {
            if cfg.total_gpu_count() == 0 {
                refuse_cluster(
                    json,
                    "cluster_no_gpus",
                    "Cluster config reports no GPUs on any node; cluster mode models tensor-parallel GPU inference only.",
                    &format!(
                        "Set gpu_count and gpu_vram_gb per node in {}, or drop --cluster to fit against this machine.",
                        shown_path
                    ),
                );
            }
            let backends = cfg.conflicting_backends();
            if !backends.is_empty() {
                refuse_cluster(
                    json,
                    "cluster_mixed_backends",
                    &format!(
                        "Cluster GPU nodes name different backends ({}); tensor parallelism cannot span them.",
                        backends.join(", ")
                    ),
                    &format!(
                        "Use one backend per cluster in {}, or drop --cluster to fit against this machine.",
                        shown_path
                    ),
                );
            }
            let unset_vram = unresolved_cluster_vram(&cfg, overrides);
            if !unset_vram.is_empty() {
                refuse_cluster(
                    json,
                    "cluster_vram_unset",
                    &format!(
                        "Cluster config declares GPUs on {} node(s) but gpu_vram_gb is unset (0.0); fit analysis would be meaningless.",
                        unset_vram.len()
                    ),
                    &cluster_vram_unset_hint(cfg.is_from_kubernetes(), &shown_path),
                );
            }
            if let Some(warning) = cfg.backend_warning() {
                eprintln!("⚠️  {}", warning);
            }
            let banner = ClusterBanner {
                node_count: cfg.node_count(),
                config_vram_gb: cfg.total_vram_gb(),
            };
            (cfg.to_system_specs(), Some(banner))
        }
        ClusterBase::Missing => refuse_cluster(
            json,
            "cluster_not_configured",
            &format!(
                "--cluster specified but no cluster config found at {}",
                shown_path
            ),
            "Run `llmfit cluster init` to create one.",
        ),
        ClusterBase::Invalid(e) => refuse_cluster(
            json,
            "cluster_config_invalid",
            &format!(
                "Failed to load cluster config requested by --cluster: {}",
                e
            ),
            "",
        ),
        ClusterBase::Local => {
            // Friendly hint: config exists but flag wasn't passed. `exists()`
            // is a cheap stat; the TOML is only parsed under --cluster.
            if cluster_path.as_ref().is_some_and(|p| p.exists()) {
                eprintln!(
                    "ℹ️  Cluster config detected. Pass --cluster to use it, or --no-cluster to suppress this message."
                );
            }
            (SystemSpecs::detect(), None)
        }
    }
}

/// Detect system specs with optional hardware overrides.
///
/// See [`detect_specs_and_config`] when the caller runs fit analysis: a
/// hardware profile also carries the bandwidth and efficiency figures the
/// throughput estimate needs, and those live on `CalcConfig`, not on specs.
pub(crate) fn detect_specs(overrides: &HardwareOverrides) -> SystemSpecs {
    detect_specs_and_config(overrides).0
}

/// Detect system specs, plus the calculation parameters `--profile` implies.
///
/// Cluster detection is checked first (before local hardware probing or a
/// `--profile` selector) so that `--cluster` short-circuits local hardware
/// probing; the cluster/local BASE spec then has `--ram` / `--memory` /
/// `--cpu-cores` overrides applied uniformly on top of it.
///
/// The config is `None` unless a profile was given (and no cluster config was
/// used), so callers without one keep the estimator defaults.
///
/// RAM override is applied before GPU VRAM so that `--memory` takes precedence
/// on unified-memory systems where `--ram` would also update VRAM. Percentage
/// overrides follow, VRAM first, so `--ram-percent` can cap VRAM to the shared
/// pool on unified-memory systems. A profile is
/// applied last; it conflicts with the single-field overrides, so it never
/// competes with them.
///
/// An unresolvable `--profile` exits, like an unparseable size override: a
/// profile that quietly failed to load would score every model against the
/// wrong machine, and the numbers would look perfectly plausible.
pub(crate) fn detect_specs_and_config(
    overrides: &HardwareOverrides,
) -> (SystemSpecs, Option<CalcConfig>) {
    let (base, cluster_banner) = detect_base_specs(overrides);

    let has_cli_overrides = overrides.ram.is_some()
        || overrides.memory.is_some()
        || overrides.memory_percent.is_some()
        || overrides.ram_percent.is_some()
        || overrides.cpu_cores.is_some();

    let mut specs = apply_hardware_overrides(base, overrides);

    if let Some(banner) = cluster_banner {
        // Printed after the overrides so it states the pool the fit uses,
        // not the config's raw total (which is 0 for a Ray config Ray gave
        // no VRAM for).
        let vram_overridden = overrides.memory.is_some() || overrides.memory_percent.is_some();
        eprintln!(
            "{}",
            cluster_banner_line(
                banner,
                specs.total_gpu_vram_gb.unwrap_or(0.0),
                vram_overridden
            )
        );
        if has_cli_overrides {
            eprintln!("ℹ️  Hardware overrides applied to cluster profile.");
        }
    }

    let Some(selector) = overrides.profile.as_deref() else {
        return (specs, None);
    };

    let loaded = match llmfit_core::hwprofile::resolve(selector) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("Error: {}", err);
            std::process::exit(1);
        }
    };
    let mut config = CalcConfig::default();
    specs = loaded.profile.apply(specs, &mut config);
    (specs, Some(config))
}

/// Apply the explicit `--ram` / `--memory` / `--memory-percent` / `--ram-percent`
/// / `--cpu-cores` overrides on top of a base `SystemSpecs` (local or
/// cluster-derived).
fn apply_hardware_overrides(mut specs: SystemSpecs, overrides: &HardwareOverrides) -> SystemSpecs {
    // clap's value_parser has already rejected sizes that do not parse.
    if let Some(gb) = overrides
        .ram
        .as_deref()
        .and_then(llmfit_core::hardware::parse_memory_size)
    {
        specs = specs.with_ram_override(gb);
    }

    if let Some(gb) = overrides
        .memory
        .as_deref()
        .and_then(llmfit_core::hardware::parse_memory_size)
    {
        specs = specs.with_gpu_memory_override(gb);
    }

    if let Some(percent) = overrides.memory_percent {
        if specs.total_gpu_vram_gb.or(specs.gpu_vram_gb).is_none() {
            eprintln!(
                "Error: --memory-percent requires detected GPU VRAM; use --memory <SIZE> when VRAM detection is unavailable"
            );
            std::process::exit(1);
        }
        specs = specs.with_gpu_memory_percent(percent);
    }

    if let Some(percent) = overrides.ram_percent {
        if specs.total_ram_gb <= 0.0 {
            eprintln!(
                "Error: --ram-percent requires detected system RAM; use --ram <SIZE> when RAM detection is unavailable"
            );
            std::process::exit(1);
        }
        specs = specs.with_ram_percent(percent);
    }

    if let Some(cores) = overrides.cpu_cores {
        specs = specs.with_cpu_core_override(cores);
    }

    specs
}

/// What to do about a cluster config whose GPU nodes have no VRAM figure,
/// worded for where the config came from: Kubernetes discovery reads it
/// from a node label, Ray discovery from the dashboard's GPU stats.
fn cluster_vram_unset_hint(from_kubernetes: bool, shown_path: &str) -> String {
    if from_kubernetes {
        format!(
            "Pass --memory <per-GPU VRAM>, or set gpu_vram_gb per node in {} (these nodes carry no nvidia.com/gpu.memory or amd.com/gpu.vram label).",
            shown_path
        )
    } else {
        format!(
            "Pass --memory <per-GPU VRAM>, set gpu_vram_gb per node in {} (Ray reported no VRAM for these nodes), or re-run `llmfit cluster init` interactively.",
            shown_path
        )
    }
}

/// Zero-VRAM GPU nodes that the CLI overrides do not resolve. A parseable
/// `--memory` supplies per-GPU VRAM for the whole cluster (it is applied after
/// this check), so it makes a Ray-discovered config usable.
fn unresolved_cluster_vram(cfg: &ClusterConfig, overrides: &HardwareOverrides) -> Vec<usize> {
    let memory_supplied = overrides
        .memory
        .as_deref()
        .and_then(llmfit_core::hardware::parse_memory_size)
        .is_some_and(|gb| gb > 0.0);
    if memory_supplied {
        Vec::new()
    } else {
        cfg.zero_vram_gpu_nodes()
    }
}

/// The agent workload the `--agent-*` flags describe; `agent_flag_error`
/// has already refused one without the other.
fn agent_workload(cli: &Cli) -> Option<llmfit_core::agent_workload::AgentWorkload> {
    Some(llmfit_core::agent_workload::AgentWorkload {
        turns: cli.agent_turns?,
        turn_tokens: cli.agent_turn_tokens?,
    })
}

fn resolve_context_limit(
    max_context: Option<u32>,
    agent: Option<llmfit_core::agent_workload::AgentWorkload>,
) -> Option<u32> {
    if let Some(agent) = agent {
        return Some(agent.context_tokens());
    }
    if max_context.is_some() {
        return max_context;
    }

    let Ok(raw) = std::env::var("OLLAMA_CONTEXT_LENGTH") else {
        return None;
    };
    match raw.trim().parse::<u32>() {
        Ok(v) if v > 0 => Some(v),
        _ => {
            eprintln!(
                "Warning: could not parse OLLAMA_CONTEXT_LENGTH='{}'. Expected a positive integer.",
                raw
            );
            None
        }
    }
}

fn configure_llama_cpp_path(path: Option<&Path>) {
    let Some(path) = path else {
        return;
    };

    if path.is_dir() {
        // Set an explicit override rather than mutating the process
        // environment: `set_var` is `unsafe` and the repo forbids `unsafe`.
        llmfit_core::providers::set_llama_cpp_path_override(path.to_path_buf());
        return;
    }

    eprintln!(
        "Error: --llama-cpp-path '{}' does not exist or is not a directory.",
        path.display()
    );
    std::process::exit(1);
}

/// `llmfit system --json`: the `system` object every other JSON output
/// reports, plus the `providers` block that only this command adds.
fn display_json_system_with_providers(specs: &SystemSpecs) {
    use llmfit_core::providers::{LlamaCppProvider, ModelProvider};

    let llama_cpp = LlamaCppProvider::new();
    let output = serde_json::json!({
        "system": serve_shared::system_json(specs),
        "providers": {
            "llama.cpp": {
                "available": llama_cpp.is_available(),
                "llama_cli_path": llama_cpp.llama_cli_path(),
                "llama_server_path": llama_cpp.llama_server_path(),
                "server_running": llama_cpp.server_running(),
                "binary_style": llama_cpp.binary_style().label(),
                "detection_hint": llama_cpp.detection_hint(),
            }
        }
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&output).expect("JSON serialization failed")
    );
}

fn dashboard_pid_path() -> Option<std::path::PathBuf> {
    llmfit_core::update::cache_dir().map(|d| d.join("dashboard.pid"))
}

fn write_dashboard_pid(pid: u32) {
    let Some(path) = dashboard_pid_path() else {
        return;
    };
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(path, pid.to_string());
}

struct DashboardGuard {
    child: std::process::Child,
}

impl Drop for DashboardGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        if let Some(path) = dashboard_pid_path() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Rust ignores SIGPIPE, so `llmfit list | head` panics with "failed printing
/// to stdout" once `head` exits. The read-only commands only print, so let
/// them die quietly like other command-line tools. `serve` and the TUI keep
/// the Rust default.
fn restore_default_sigpipe() {
    #[cfg(unix)]
    // SAFETY: called at the start of main, before any other thread exists.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

fn is_readonly_subcommand(command: &Commands) -> bool {
    matches!(
        command,
        Commands::System
            | Commands::Doctor { .. }
            | Commands::Hardware { .. }
            | Commands::Info { .. }
            | Commands::Diff { .. }
            | Commands::Plan { .. }
            | Commands::Storage(..)
            | Commands::Recommend { .. }
            | Commands::Fit { .. }
            | Commands::Concurrency { .. }
            | Commands::Search { .. }
            | Commands::HfSearch { .. }
            | Commands::List { .. }
            | Commands::Claim { .. }
            | Commands::Bench { .. }
    )
}

fn dashboard_target_from_env() -> (String, u16) {
    let host = std::env::var("LLMFIT_DASHBOARD_HOST")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_DASHBOARD_HOST.to_string());

    let port = std::env::var("LLMFIT_DASHBOARD_PORT")
        .ok()
        .and_then(|raw| match raw.trim().parse::<u16>() {
            Ok(value) => Some(value),
            Err(_) => {
                eprintln!(
                    "Warning: invalid LLMFIT_DASHBOARD_PORT='{}'. Using {}.",
                    raw, DEFAULT_DASHBOARD_PORT
                );
                None
            }
        })
        .unwrap_or(DEFAULT_DASHBOARD_PORT);

    (host, port)
}

fn dashboard_reachable(host: &str, port: u16) -> bool {
    let Ok(addrs) = (host, port).to_socket_addrs() else {
        return false;
    };
    any_address_reachable(addrs)
}

/// Tries each resolved address in order, so a host such as `localhost` that
/// resolves to both `::1` and `127.0.0.1` is reachable when only one of them
/// is listening.
fn any_address_reachable(addrs: impl IntoIterator<Item = std::net::SocketAddr>) -> bool {
    addrs
        .into_iter()
        .any(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok())
}

fn ensure_dashboard_available(
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
) -> Option<DashboardGuard> {
    let (host, port) = dashboard_target_from_env();
    let _url = format!("http://{}:{}/", host, port);

    if dashboard_reachable(&host, port) {
        return None;
    }

    let exe = match std::env::current_exe() {
        Ok(path) => path,
        Err(err) => {
            eprintln!("Warning: could not resolve llmfit executable for dashboard launch: {err}");
            return None;
        }
    };

    let mut command = std::process::Command::new(exe);
    command.arg("--no-dashboard");
    if let Some(memory) = &overrides.memory {
        command.arg("--memory").arg(memory);
    }
    if let Some(percent) = overrides.memory_percent {
        command.arg("--memory-percent").arg(percent.to_string());
    }
    if let Some(ram) = &overrides.ram {
        command.arg("--ram").arg(ram);
    }
    if let Some(percent) = overrides.ram_percent {
        command.arg("--ram-percent").arg(percent.to_string());
    }
    if let Some(cores) = overrides.cpu_cores {
        command.arg("--cpu-cores").arg(cores.to_string());
    }
    if let Some(profile) = &overrides.profile {
        command.arg("--profile").arg(profile);
    }
    if overrides.use_cluster {
        command.arg("--cluster");
    }
    if overrides.no_cluster {
        command.arg("--no-cluster");
    }
    if let Some(ctx) = context_limit {
        command.arg("--max-context").arg(ctx.to_string());
    }

    command
        .arg("serve")
        .arg("--host")
        .arg(&host)
        .arg("--port")
        .arg(port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            eprintln!("Warning: could not start dashboard server: {err}");
            return None;
        }
    };

    write_dashboard_pid(child.id());

    for _ in 0..20 {
        if dashboard_reachable(&host, port) {
            return Some(DashboardGuard { child });
        }

        match child.try_wait() {
            Ok(Some(status)) => {
                eprintln!(
                    "Warning: dashboard server exited early (status: {}). Run `llmfit serve` to inspect logs.",
                    status
                );
                return None;
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!("Warning: could not check dashboard server status: {err}");
                return None;
            }
        }

        thread::sleep(Duration::from_millis(100));
    }

    Some(DashboardGuard { child })
}

// ── hardware profiles ──────────────────────────────────────────────────────

/// Validate one profile file the way `llmfit hardware validate` should:
/// strictly. Loading tolerates unknown keys so a profile written for a newer
/// llmfit still works, which means a typo'd key silently does nothing — this is
/// where the user finds out.
fn validate_profile_file(path: &std::path::Path) -> Result<HardwareProfile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let profile = HardwareProfile::parse(&text)?;
    profile.validate_strict()?;
    profile.check_name_matches_stem(path)?;
    Ok(profile)
}

fn format_gb(value: f64) -> String {
    format!("{:.0} GB", value)
}

fn profile_row_json(loaded: &llmfit_core::hwprofile::LoadedProfile) -> serde_json::Value {
    let hw = &loaded.profile.hardware;
    serde_json::json!({
        "name": loaded.profile.name,
        "origin": loaded.origin.label(),
        "total_ram_gb": hw.total_ram_gb,
        "unified_memory": hw.unified_memory,
        "gpu_memory_bandwidth_gbps": hw.gpu_memory_bandwidth_gbps,
        "ddr_bandwidth_gbps": hw.ddr_bandwidth_gbps,
        "gpu_compute_tflops_fp16": hw.gpu_compute_tflops_fp16,
        "calibration_entries": loaded.profile.calibration.len(),
    })
}

fn run_hardware(action: HardwareAction, json: bool) -> Result<(), String> {
    match action {
        HardwareAction::List => {
            let catalog = llmfit_core::hwprofile::catalog();
            if json {
                let payload = serde_json::json!({
                    "profiles": catalog.profiles.iter().map(profile_row_json).collect::<Vec<_>>(),
                    "errors": catalog
                        .errors
                        .iter()
                        .map(|(path, error)| serde_json::json!({
                            "path": path.display().to_string(),
                            "error": error,
                        }))
                        .collect::<Vec<_>>(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload)
                        .map_err(|e| format!("JSON serialization failed: {e}"))?
                );
                return Ok(());
            }

            println!("\n=== Hardware profiles ===");
            println!(
                "{:<26} {:>9} {:>8} {:>11} {:>13}  {}",
                "NAME", "RAM", "UNIFIED", "GPU BW", "FP16 TFLOP/S", "SOURCE"
            );
            for loaded in &catalog.profiles {
                let hw = &loaded.profile.hardware;
                println!(
                    "{:<26} {:>9} {:>8} {:>11} {:>13}  {}",
                    loaded.profile.name,
                    format_gb(hw.total_ram_gb),
                    if hw.unified_memory { "yes" } else { "no" },
                    hw.gpu_memory_bandwidth_gbps
                        .map(|b| format!("{b:.0} GB/s"))
                        .unwrap_or_else(|| "-".to_string()),
                    hw.gpu_compute_tflops_fp16
                        .map(|t| format!("{t:.1}"))
                        .unwrap_or_else(|| "-".to_string()),
                    loaded.origin.label(),
                );
            }
            if catalog.profiles.is_empty() {
                println!("(none)");
            }
            for (path, error) in &catalog.errors {
                eprintln!("Warning: ignoring {}: {}", path.display(), error);
            }
            println!("\nScore models against one with: llmfit --profile <NAME> fit");
            Ok(())
        }

        HardwareAction::Show { profile } => {
            let loaded = llmfit_core::hwprofile::resolve(&profile)?;
            let hw = &loaded.profile.hardware;

            // What the profile means on this host. The bandwidth actually used
            // goes through the same resolution order the estimator uses, so an
            // unset profile field reads as the lookup result, not zero.
            let mut config = CalcConfig::default();
            let specs = loaded
                .profile
                .apply(detect_specs(&HardwareOverrides::none()), &mut config);
            let effective_bandwidth = llmfit_core::fit::resolve_gpu_bandwidth(&specs, &config);

            if json {
                let payload = serde_json::json!({
                    "profile": loaded.profile,
                    "origin": loaded.origin.label(),
                    "effective": {
                        "total_ram_gb": specs.total_ram_gb,
                        "unified_memory": specs.unified_memory,
                        "gpu_vram_gb": specs.total_gpu_vram_gb,
                        "gpu_count": specs.gpu_count,
                        "cpu_name": specs.cpu_name,
                        "gpu_name": specs.gpu_name,
                        "gpu_bandwidth_gbps": effective_bandwidth,
                        "efficiency": config.efficiency,
                    },
                    "calibration_applied": false,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload)
                        .map_err(|e| format!("JSON serialization failed: {e}"))?
                );
                return Ok(());
            }

            println!("\n=== Hardware profile: {} ===", loaded.profile.name);
            println!("Source:                {}", loaded.origin.label());
            println!("Schema version:        {}", loaded.profile.schema_version);
            if let Some(matcher) = &loaded.profile.matcher {
                println!(
                    "Describes GPU:         {} (provenance only — profiles are never auto-selected)",
                    matcher.gpu_name_contains
                );
            }

            println!("\nHardware");
            println!("  Total RAM:           {:.2} GB", hw.total_ram_gb);
            println!(
                "  Unified memory:      {}",
                if hw.unified_memory { "yes" } else { "no" }
            );
            if !hw.unified_memory {
                match hw.gpu_vram_gb {
                    Some(vram) => println!(
                        "  GPU VRAM:            {vram:.0} GB x {}",
                        hw.gpu_count.unwrap_or(1)
                    ),
                    None => println!("  GPU VRAM:            not set (detected VRAM is used)"),
                }
            }
            let stand_in = format!("{} (profile)", loaded.profile.name);
            println!(
                "  CPU name:            {}",
                hw.cpu_name.as_deref().unwrap_or(&stand_in)
            );
            println!(
                "  GPU name:            {}",
                hw.gpu_name.as_deref().unwrap_or(&stand_in)
            );
            match hw.gpu_memory_bandwidth_gbps {
                Some(bw) => println!("  GPU bandwidth:       {bw:.0} GB/s"),
                None => println!(
                    "  GPU bandwidth:       not set (looked up from gpu_name, else the backend default)"
                ),
            }
            match hw.ddr_bandwidth_gbps {
                Some(bw) => println!("  DDR bandwidth:       {bw:.0} GB/s"),
                None => println!("  DDR bandwidth:       not set (measured or 50 GB/s fallback)"),
            }
            match hw.gpu_compute_tflops_fp16 {
                Some(tflops) => println!("  GPU fp16 throughput: {tflops:.1} TFLOP/s"),
                None => {
                    println!("  GPU fp16 throughput: not set (prefill and TTFT report null)")
                }
            }

            if let Some(est) = &loaded.profile.estimation {
                println!("\nEstimation");
                if let Some(efficiency) = est.efficiency {
                    println!("  Bandwidth efficiency: {efficiency:.2}");
                }
                if let Some(factors) = &est.run_mode_factors {
                    for (label, value) in [
                        ("gpu", factors.gpu),
                        ("tensor_parallel", factors.tensor_parallel),
                        ("moe_offload", factors.moe_offload),
                        ("cpu_offload", factors.cpu_offload),
                        ("cpu_only", factors.cpu_only),
                    ] {
                        if let Some(value) = value {
                            println!("  Run mode {label:<16} x{value:.2}");
                        }
                    }
                }
            }

            if !loaded.profile.calibration.is_empty() {
                println!(
                    "\nCalibration ({} entr{}, recorded but not applied in schema version {})",
                    loaded.profile.calibration.len(),
                    if loaded.profile.calibration.len() == 1 {
                        "y"
                    } else {
                        "ies"
                    },
                    llmfit_core::hwprofile::SCHEMA_VERSION
                );
                for entry in &loaded.profile.calibration {
                    println!(
                        "  {} {} {} — {:.1} tok/s{}",
                        entry.model,
                        entry.quant.as_deref().unwrap_or("-"),
                        entry.run_mode.as_deref().unwrap_or("-"),
                        entry.measured_tps,
                        entry
                            .source
                            .as_deref()
                            .map(|s| format!(" ({s})"))
                            .unwrap_or_default(),
                    );
                }
            }

            println!("\nOn this machine");
            println!("  RAM:                 {:.2} GB", specs.total_ram_gb);
            match specs.total_gpu_vram_gb {
                Some(vram) => println!("  VRAM pool:           {vram:.2} GB"),
                None => println!("  VRAM pool:           none detected"),
            }
            match effective_bandwidth {
                Some(bw) => println!("  GPU bandwidth used:  {bw:.0} GB/s"),
                None => println!("  GPU bandwidth used:  unknown (per-backend fallback)"),
            }
            if !hw.unified_memory {
                println!("  Note: profiles carry no VRAM figure, so VRAM stays as detected here.");
            }
            println!();
            Ok(())
        }

        HardwareAction::Validate { paths } => {
            let results: Vec<(std::path::PathBuf, Result<HardwareProfile, String>)> = paths
                .into_iter()
                .map(|path| {
                    let result = validate_profile_file(&path);
                    (path, result)
                })
                .collect();
            let failed = results.iter().filter(|(_, r)| r.is_err()).count();

            if json {
                let payload = serde_json::json!({
                    "ok": failed == 0,
                    "results": results
                        .iter()
                        .map(|(path, result)| match result {
                            Ok(profile) => serde_json::json!({
                                "path": path.display().to_string(),
                                "ok": true,
                                "name": profile.name,
                            }),
                            Err(error) => serde_json::json!({
                                "path": path.display().to_string(),
                                "ok": false,
                                "error": error,
                            }),
                        })
                        .collect::<Vec<_>>(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload)
                        .map_err(|e| format!("JSON serialization failed: {e}"))?
                );
            } else {
                for (path, result) in &results {
                    match result {
                        Ok(profile) => println!("ok    {} ({})", path.display(), profile.name),
                        Err(error) => println!("FAIL  {}: {}", path.display(), error),
                    }
                }
            }

            if failed > 0 {
                return Err(format!(
                    "{failed} of {} profile file(s) failed validation",
                    results.len()
                ));
            }
            Ok(())
        }

        HardwareAction::Path => {
            let dir = llmfit_core::hwprofile::user_profile_dir()
                .ok_or_else(|| "cannot determine the user profile directory".to_string())?;
            let exists = dir.is_dir();
            if json {
                let payload = serde_json::json!({
                    "path": dir.display().to_string(),
                    "exists": exists,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload)
                        .map_err(|e| format!("JSON serialization failed: {e}"))?
                );
            } else {
                println!("{}", dir.display());
                if !exists {
                    eprintln!(
                        "(directory does not exist yet — create it and drop <name>.json profiles in)"
                    );
                }
            }
            Ok(())
        }
    }
}

fn run_fit(
    perfect: bool,
    show_incompatible: bool,
    tool_use: bool,
    uncensored: bool,
    providers: &[String],
    limit: Option<usize>,
    sort: SortColumn,
    json: bool,
    codes: bool,
    csv: bool,
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    concurrency: bool,
    engine: ClusterEngine,
) {
    let (specs, config) = detect_specs_and_config(overrides);
    let db = ModelDatabase::new();

    if !json && !csv {
        specs.display();
    }

    let installed = llmfit_core::analysis::InstalledIndex::detect_all();

    let hidden = llmfit_core::analysis::backend_hidden_count(db.get_all_models(), &specs);
    let incompatible_context = context_limit.or(config.as_ref().and_then(|c| c.context_cap));

    let mut fits = match config {
        Some(config) => llmfit_core::analysis::build_model_fits_with_config(
            &db,
            &specs,
            &installed,
            context_limit,
            config,
        ),
        None => llmfit_core::analysis::build_model_fits_for_engine(
            &db,
            &specs,
            &installed,
            context_limit,
            None,
            engine,
        ),
    };

    if show_incompatible {
        fits.extend(
            db.get_all_models()
                .iter()
                .filter(|model| {
                    !model.is_sanitization_demoted()
                        && !llmfit_core::fit::backend_compatible(model, &specs)
                })
                .map(|model| {
                    let mut fit = backend_incompatible_fit(model, &specs, incompatible_context);
                    fit.installed = installed.is_installed(model);
                    fit
                }),
        );
    }

    if perfect {
        fits.retain(|f| f.fit_level == llmfit_core::fit::FitLevel::Perfect);
    }

    if tool_use {
        fits.retain(|f| {
            f.model
                .capabilities
                .contains(&llmfit_core::models::Capability::ToolUse)
        });
    }

    if uncensored {
        fits.retain(|f| llmfit_core::family::is_uncensored(&f.model.name));
    }

    if !providers.is_empty() {
        fits.retain(|fit| {
            matches_provider_filter(&fit.model, |candidate| {
                providers
                    .iter()
                    .any(|provider| candidate.eq_ignore_ascii_case(provider.trim()))
            })
        });
    }

    fits = llmfit_core::fit::rank_models_by_fit_opts_col(fits, false, sort);

    if let Some(n) = limit {
        fits.truncate(n);
    }

    if csv {
        display::display_csv_fits(&fits);
    } else if json {
        display::display_json_fits(&specs, &fits, codes);
    } else {
        if hidden > 0 && !show_incompatible {
            eprintln!(
                "({} model{} hidden — incompatible backend)",
                hidden,
                if hidden == 1 { "" } else { "s" }
            );
        }
        display::display_model_fits(&fits);
        if concurrency {
            print_concurrency_section(&fits, &specs, context_limit);
        }
    }
}

/// Catalog information for an incompatible backend, without hypothetical
/// execution paths or throughput being presented as runnable results.
fn backend_incompatible_fit(
    model: &llmfit_core::models::LlmModel,
    specs: &SystemSpecs,
    context_limit: Option<u32>,
) -> ModelFit {
    use llmfit_core::fit::{
        EstimateBasis, EstimateConfidence, FitLevel, InferenceRuntime, RunMode, ScoreComponents,
        UNSUPPORTED_METHOD,
    };

    let mut fit = ModelFit::analyze_with_context_limit(model, specs, context_limit);
    let reason = if model.requires_specialized_runtime() {
        "Requires a specialized TTS runtime; llama.cpp/MLX/vLLM fit is not supported yet"
            .to_string()
    } else if model.is_mlx_model() {
        "Requires MLX on Apple Silicon with Metal and unified memory".to_string()
    } else {
        format!(
            "{} requires a supported CUDA/ROCm quantization kernel",
            model.quantization
        )
    };
    fit.notes = vec![format!("Not runnable on this hardware: {reason}")];
    fit.fit_level = FitLevel::TooTight;
    fit.runtime = InferenceRuntime::Unsupported;
    fit.run_mode = RunMode::CpuOnly;
    fit.memory_required_gb =
        model.estimate_memory_gb(&model.quantization, fit.effective_context_length);
    fit.memory_available_gb = 0.0;
    fit.utilization_pct = 0.0;
    fit.moe_offloaded_gb = None;
    fit.score = 0.0;
    fit.score_components = ScoreComponents {
        quality: 0.0,
        speed: 0.0,
        fit: 0.0,
        context: 0.0,
    };
    fit.estimated_tps = 0.0;
    fit.best_quant = model.quantization.clone();
    fit.usable_context = 0;
    fit.fits_with_turboquant = false;
    fit.estimate_basis = EstimateBasis {
        method: UNSUPPORTED_METHOD.to_string(),
        ..EstimateBasis::default()
    };
    fit.measured_tps = None;
    fit.estimate_confidence = EstimateConfidence::Unsupported;
    fit.prefill_tps = None;
    fit.ttft_ms = None;
    fit
}

fn fit_matches_filter(fit: &ModelFit, filter: FitArg) -> bool {
    match filter {
        FitArg::All => true,
        FitArg::Perfect => fit.fit_level == llmfit_core::fit::FitLevel::Perfect,
        FitArg::Good => fit.fit_level == llmfit_core::fit::FitLevel::Good,
        FitArg::Marginal => fit.fit_level == llmfit_core::fit::FitLevel::Marginal,
        FitArg::Tight => fit.fit_level == llmfit_core::fit::FitLevel::TooTight,
        FitArg::Runnable => fit.fit_level != llmfit_core::fit::FitLevel::TooTight,
    }
}

fn find_name_index_by_selector<T>(
    items: &[T],
    selector: &str,
    get_name: impl Fn(&T) -> &str,
) -> Result<usize, String> {
    let needle = selector.trim().to_lowercase();
    if needle.is_empty() {
        return Err("Model selector cannot be empty".to_string());
    }

    if let Some((idx, _)) = items
        .iter()
        .enumerate()
        .find(|(_, item)| get_name(item).to_lowercase() == needle)
    {
        return Ok(idx);
    }

    let matches: Vec<(usize, String)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            let name = get_name(item);
            if name.to_lowercase().contains(&needle) {
                Some((i, name.to_string()))
            } else {
                None
            }
        })
        .collect();

    match matches.as_slice() {
        [] => Err(format!("No model found matching '{}'", selector)),
        [(idx, _)] => Ok(*idx),
        _ => {
            let names = matches
                .iter()
                .take(8)
                .map(|(_, name)| format!("  - {}", name))
                .collect::<Vec<_>>()
                .join("\n");
            Err(format!(
                "Multiple models match '{}'. Please be more specific:\n{}",
                selector, names
            ))
        }
    }
}

fn find_fit_index_by_selector(fits: &[ModelFit], selector: &str) -> Result<usize, String> {
    find_name_index_by_selector(fits, selector, |fit| fit.model.name.as_str())
}

fn selector_error_kind(message: &str) -> &'static str {
    if message.starts_with("No model found") {
        "model_not_found"
    } else {
        "invalid_selector"
    }
}

/// JSON error kind for a command that resolves one model: selector errors keep
/// their own kinds, anything else is reported under the command's name.
fn command_error_kind(command: &'static str, message: &str) -> &'static str {
    if message.starts_with("No model found") || message.starts_with("Model selector") {
        selector_error_kind(message)
    } else {
        command
    }
}

fn run_diff(
    model_a: Option<String>,
    model_b: Option<String>,
    fit_filter: FitArg,
    sort: SortColumn,
    limit: usize,
    json: bool,
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    engine: ClusterEngine,
) {
    if limit < 2 {
        eprintln!("Error: --limit must be at least 2 for diff");
        std::process::exit(1);
    }

    if (model_a.is_some() && model_b.is_none()) || (model_a.is_none() && model_b.is_some()) {
        eprintln!("Error: provide both model selectors, or neither to auto-compare top N");
        std::process::exit(1);
    }

    let (specs, config) = detect_specs_and_config(overrides);
    let db = ModelDatabase::new();

    let mut fits: Vec<ModelFit> =
        llmfit_core::analysis::rankable_models(db.get_all_models(), &specs)
            .map(|m| {
                if specs.cluster_mode {
                    ModelFit::analyze_for_engine(m, &specs, context_limit, engine)
                } else {
                    llmfit_core::analysis::analyze_with_optional_config(
                        m,
                        &specs,
                        context_limit,
                        config.as_ref(),
                    )
                }
            })
            .collect();

    // The fit filter only picks candidates for auto-compare; named models are
    // compared whatever their fit, like `info` shows them.
    if model_a.is_none() {
        fits.retain(|f| fit_matches_filter(f, fit_filter));
    }
    fits = llmfit_core::fit::rank_models_by_fit_opts_col(fits, false, sort);

    let selected: Vec<ModelFit> =
        if let (Some(a), Some(b)) = (model_a.as_deref(), model_b.as_deref()) {
            let a_idx = match find_fit_index_by_selector(&fits, a) {
                Ok(i) => i,
                Err(e) => {
                    if json {
                        display::display_json_error(selector_error_kind(&e), &e);
                    } else {
                        eprintln!("Error: {}", e);
                    }
                    std::process::exit(1);
                }
            };
            let b_idx = match find_fit_index_by_selector(&fits, b) {
                Ok(i) => i,
                Err(e) => {
                    if json {
                        display::display_json_error(selector_error_kind(&e), &e);
                    } else {
                        eprintln!("Error: {}", e);
                    }
                    std::process::exit(1);
                }
            };

            if a_idx == b_idx {
                eprintln!("Error: both selectors resolved to the same model");
                std::process::exit(1);
            }

            named_pair_for_diff(&fits, a_idx, b_idx)
        } else {
            if fits.len() < 2 {
                eprintln!("Error: need at least 2 models after filtering to compare");
                std::process::exit(1);
            }
            fits.into_iter().take(limit).collect()
        };

    if json {
        display::display_json_diff_fits(&specs, &selected);
    } else {
        specs.display();
        let named = model_a.is_some() && model_b.is_some();
        display::display_model_diff(&selected, &display::diff_order_label(named, sort.label()));
    }
}

/// The two named `diff` models, in the order they were named, except that a
/// model that cannot run (Too Tight, including refused cluster layouts) never
/// heads the table over one that can: the first column is the baseline the
/// other model's deltas are measured against.
fn named_pair_for_diff(fits: &[ModelFit], a_idx: usize, b_idx: usize) -> Vec<ModelFit> {
    let runs = |i: usize| fits[i].fit_level != llmfit_core::fit::FitLevel::TooTight;
    let (first, second) = if !runs(a_idx) && runs(b_idx) {
        (b_idx, a_idx)
    } else {
        (a_idx, b_idx)
    };
    vec![fits[first].clone(), fits[second].clone()]
}

fn run_tui(
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    api_key: Option<String>,
) -> std::io::Result<()> {
    run_tui_inner(overrides, context_limit, api_key, false)
}

/// Launch the TUI with the live-bench view pre-opened.
fn run_tui_bench(
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    api_key: Option<String>,
) -> std::io::Result<()> {
    run_tui_inner(overrides, context_limit, api_key, true)
}

fn run_tui_inner(
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    api_key: Option<String>,
    open_bench: bool,
) -> std::io::Result<()> {
    // Setup terminal
    crossterm::terminal::enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    crossterm::execute!(
        stdout,
        crossterm::terminal::EnterAlternateScreen,
        crossterm::event::EnableMouseCapture
    )?;

    let backend = ratatui::backend::CrosstermBackend::new(stdout);
    let mut terminal = ratatui::Terminal::new(backend)?;

    draw_boot_screen(&mut terminal, "Detecting system hardware...")?;

    // Create app state (provider detection runs in background threads)
    let (specs, config) = detect_specs_and_config(overrides);
    let mut app = tui_app::App::with_specs_context_and_config(specs, context_limit, config);
    if overrides.profile.is_some() {
        app.bench_record_specs = Some(detect_specs(&overrides.measured_machine()));
    }
    // `--memory` gives the Cluster Plan page a per-GPU VRAM figure, as it
    // does for `cluster plan`.
    app.cluster_plan_gpu_memory_gb = overrides
        .memory
        .as_deref()
        .and_then(llmfit_core::hardware::parse_memory_size)
        .filter(|gb| *gb > 0.0);
    if api_key.is_some() {
        app.bench_api_key = api_key;
    }

    if open_bench {
        app.open_bench();
    }

    // Force a full clear AFTER the first drawn frame (the boot screen), not
    // before it: on some terminals (notably Windows Terminal, #732) a clear
    // issued before any draw is a no-op, so clearing here — after the backend
    // has drawn once — is what actually removes the previous shell content
    // that EnterAlternateScreen leaves visible under sparse frames.
    clear_tui_after_boot(&mut terminal)?;

    let size = terminal.size()?;
    tui_events::update_model_viewport(
        &mut app,
        ratatui::layout::Rect::new(0, 0, size.width, size.height),
    );

    // Main loop
    loop {
        terminal.draw(|frame| {
            tui_ui::draw(frame, &mut app);
        })?;

        tui_events::handle_events(&mut app)?;

        if app.should_quit {
            break;
        }
    }

    // Restore terminal
    crossterm::terminal::disable_raw_mode()?;
    crossterm::execute!(
        terminal.backend_mut(),
        crossterm::terminal::LeaveAlternateScreen,
        crossterm::event::DisableMouseCapture
    )?;
    terminal.show_cursor()?;

    Ok(())
}

/// Clear the fullscreen TUI after the boot frame without querying the cursor.
///
/// `Terminal::clear` snapshots the cursor first, which makes crossterm issue a
/// device-status request (`ESC[6n`). Some headless PTY emulators do not relay
/// the terminal's response. Resizing to the backend's current size uses
/// Ratatui's cursor-independent fullscreen clear path and resets its comparison
/// buffer, so the next draw still repaints the entire screen.
fn clear_tui_after_boot<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
) -> Result<(), B::Error> {
    let area = terminal.size()?.into();
    terminal.resize(area)
}

fn draw_boot_screen(
    terminal: &mut ratatui::Terminal<ratatui::backend::CrosstermBackend<std::io::Stdout>>,
    message: &str,
) -> std::io::Result<()> {
    use ratatui::layout::{Constraint, Direction, Layout};
    use ratatui::style::{Modifier, Style};
    use ratatui::text::{Line, Span};
    use ratatui::widgets::{Block, Borders, Paragraph};

    terminal.draw(|frame| {
        let area = frame.area();
        let layout = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Percentage(45),
                Constraint::Length(3),
                Constraint::Percentage(52),
            ])
            .split(area);

        let block = Block::default()
            .borders(Borders::ALL)
            .title(" llmfit ")
            .title_style(Style::default().add_modifier(Modifier::BOLD));
        let line = Line::from(vec![
            Span::raw(" "),
            Span::styled("Loading: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(message),
        ]);
        frame.render_widget(Paragraph::new(line).block(block), layout[1]);
    })?;
    Ok(())
}

/// Split a `--models a,b,c` value. Empty entries are dropped so a trailing
/// comma or stray spaces are not an error.
fn split_model_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect()
}

/// Parse `recommend --runtime`: `Ok(None)` is `any`.
fn parse_recommend_runtime_filter(
    raw: &str,
) -> Result<Option<llmfit_core::fit::InferenceRuntime>, String> {
    match raw.to_lowercase().as_str() {
        "mlx" => Ok(Some(llmfit_core::fit::InferenceRuntime::Mlx)),
        "llamacpp" | "llama.cpp" | "llama_cpp" => {
            Ok(Some(llmfit_core::fit::InferenceRuntime::LlamaCpp))
        }
        "vllm" => Ok(Some(llmfit_core::fit::InferenceRuntime::Vllm)),
        "bitnetcpp" | "bitnet.cpp" | "bitnet" => {
            Ok(Some(llmfit_core::fit::InferenceRuntime::BitNet))
        }
        "any" => Ok(None),
        other => Err(format!(
            "Unknown --runtime '{}'. Valid options: mlx, llamacpp, vllm, bitnetcpp, any",
            other
        )),
    }
}

fn run_recommend(
    limit: Option<usize>,
    use_case: Option<String>,
    models: Option<String>,
    min_fit: Option<String>,
    runtime_filter: String,
    force_runtime: Option<String>,
    capability: Option<String>,
    license: Option<String>,
    json: bool,
    codes: bool,
    csv: bool,
    output_llamacpp: bool,
    family: Option<String>,
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    engine: ClusterEngine,
) {
    let (specs, config) = detect_specs_and_config(overrides);
    let db = ModelDatabase::new();

    // `--models` narrows the run to a caller-supplied list, so resolve the
    // names against the catalog up front: an unknown name has to fail loudly
    // rather than quietly rank nothing.
    let mut listed: Vec<String> = Vec::new();
    for name in models.as_deref().map(split_model_list).unwrap_or_default() {
        match llmfit_core::plan::resolve_model_selector(db.get_all_models(), &name) {
            Ok(model) => {
                // A duplicate is not an error: rank each model once.
                if !listed.iter().any(|seen| *seen == model.name) {
                    listed.push(model.name.clone());
                }
            }
            Err(message) => {
                if json && !csv {
                    display::display_json_error("unknown_model", &message);
                } else {
                    eprintln!("Error: {}", message);
                }
                std::process::exit(1);
            }
        }
    }

    // An explicit `--models` that names nothing (`--models ''`, `--models ','`)
    // is a caller mistake, not an omitted flag: treating it as "no filter"
    // would rank the whole catalog for a caller who meant to restrict it.
    if models.is_some() && listed.is_empty() {
        let message = "--models needs at least one model name";
        if json && !csv {
            display::display_json_error("empty_model_list", message);
        } else {
            eprintln!("Error: {}", message);
        }
        std::process::exit(1);
    }

    if let Some(family) = family {
        // The family ranking sizes every repo for vLLM and takes no profile
        // config, so refuse the pair rather than print default-config numbers
        // under a profile's name (the same rule as --force-runtime below).
        if config.is_some() {
            let message = "--profile cannot be combined with --family yet";
            if json && !csv {
                display::display_json_error("family_profile_unsupported", message);
            } else {
                eprintln!("Error: {}", message);
            }
            std::process::exit(1);
        }
        run_recommend_family(
            &family,
            limit.unwrap_or(5),
            min_fit.as_deref().unwrap_or("marginal"),
            &runtime_filter,
            capability.as_deref(),
            license.as_deref(),
            json,
            codes,
            csv,
            &specs,
            &db,
            context_limit,
            engine,
        );
        return;
    }

    // Parse --force-runtime into an InferenceRuntime if provided
    let forced_rt = force_runtime
        .as_deref()
        .map(|rt| match rt.to_lowercase().as_str() {
            "mlx" => llmfit_core::fit::InferenceRuntime::Mlx,
            "llamacpp" | "llama.cpp" | "llama_cpp" => llmfit_core::fit::InferenceRuntime::LlamaCpp,
            "vllm" => llmfit_core::fit::InferenceRuntime::Vllm,
            "bitnetcpp" | "bitnet.cpp" | "bitnet" => llmfit_core::fit::InferenceRuntime::BitNet,
            other => {
                eprintln!(
                    "Unknown runtime '{}'. Valid options: mlx, llamacpp, vllm, bitnetcpp",
                    other
                );
                std::process::exit(1);
            }
        });

    let runtime_filter = match parse_recommend_runtime_filter(&runtime_filter) {
        Ok(filter) => filter,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(1);
        }
    };

    let installed = llmfit_core::analysis::InstalledIndex::detect_all();

    // Keep refusing an explicit --force-runtime together with --profile
    // (issue #969). The implicit pin from --runtime reaches the profile's
    // CalcConfig through the combined analysis entry point below.
    if config.is_some() && forced_rt.is_some() {
        eprintln!("Error: --profile cannot be combined with --force-runtime yet");
        std::process::exit(1);
    }

    // A runtime filter asks for that runtime's estimates. On Apple Silicon
    // automatic selection is MLX, so `--runtime llamacpp` would match no
    // rows; pin llama.cpp for the sweep (#1342). An explicit --force-runtime
    // still wins.
    let pinned_rt = llmfit_core::fit::runtime_for_filter(&specs, runtime_filter);
    let effective_forced_rt = forced_rt.or(pinned_rt);

    let mut fits = match config {
        Some(config) => match pinned_rt {
            Some(runtime) => llmfit_core::analysis::build_model_fits_with_config_and_runtime(
                &db,
                &specs,
                &installed,
                context_limit,
                config,
                Some(runtime),
            ),
            None => llmfit_core::analysis::build_model_fits_with_config(
                &db,
                &specs,
                &installed,
                context_limit,
                config,
            ),
        },
        None => llmfit_core::analysis::build_model_fits_for_engine(
            &db,
            &specs,
            &installed,
            context_limit,
            effective_forced_rt,
            engine,
        ),
    };

    // Filter by minimum fit level. `--min-fit` defaults to `marginal`, but a
    // caller who listed models explicitly gets to see them even when they are
    // too tight, so the default only applies without `--models`.
    let min_level = match min_fit.as_deref().map(str::to_lowercase) {
        None if listed.is_empty() => Some(llmfit_core::fit::FitLevel::Marginal),
        None => None,
        Some(value) => Some(match value.as_str() {
            "perfect" => llmfit_core::fit::FitLevel::Perfect,
            "good" => llmfit_core::fit::FitLevel::Good,
            "marginal" => llmfit_core::fit::FitLevel::Marginal,
            other => {
                eprintln!(
                    "Unknown --min-fit '{}'. Valid options: perfect, good, marginal",
                    other
                );
                std::process::exit(1);
            }
        }),
    };
    if let Some(min_level) = min_level {
        fits.retain(|f| match (min_level, f.fit_level) {
            (llmfit_core::fit::FitLevel::Marginal, llmfit_core::fit::FitLevel::TooTight) => false,
            (
                llmfit_core::fit::FitLevel::Good,
                llmfit_core::fit::FitLevel::TooTight | llmfit_core::fit::FitLevel::Marginal,
            ) => false,
            (llmfit_core::fit::FitLevel::Perfect, llmfit_core::fit::FitLevel::Perfect) => true,
            (llmfit_core::fit::FitLevel::Perfect, _) => false,
            _ => true,
        });
    }

    // Hide MLX-only models on non-Apple Silicon systems
    let is_apple_silicon =
        specs.backend == llmfit_core::hardware::GpuBackend::Metal && specs.unified_memory;
    if !is_apple_silicon {
        fits.retain(|f| !f.model.is_mlx_only());
    }

    // Filter by runtime
    if let Some(rt) = runtime_filter {
        fits.retain(|f| f.runtime == rt);
        // Only GGUF rows run on llama.cpp. MLX rows never match; safetensors
        // entries must not be relabelled into the filter by the pin.
        if pinned_rt.is_some() && forced_rt.is_none() {
            fits.retain(|f| f.model.format == llmfit_core::models::ModelFormat::Gguf);
        }
    }

    // Filter by use case if specified
    if let Some(ref uc) = use_case {
        let target = match uc.to_lowercase().as_str() {
            "coding" | "code" => llmfit_core::models::UseCase::Coding,
            "reasoning" | "reason" => llmfit_core::models::UseCase::Reasoning,
            "chat" => llmfit_core::models::UseCase::Chat,
            "multimodal" | "vision" => llmfit_core::models::UseCase::Multimodal,
            "embedding" | "embed" => llmfit_core::models::UseCase::Embedding,
            "general" => llmfit_core::models::UseCase::General,
            other => {
                eprintln!(
                    "Unknown --use-case '{}'. Valid options: general, coding, reasoning, chat, multimodal, embedding",
                    other
                );
                std::process::exit(1);
            }
        };
        fits.retain(|f| f.use_case == target);
    }

    // Filter by capability if specified
    if let Some(ref caps_str) = capability {
        let requested: Vec<String> = caps_str
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !requested.is_empty() {
            fits.retain(|f| {
                requested.iter().all(|req| match req.as_str() {
                    "vision" => f
                        .model
                        .capabilities
                        .contains(&llmfit_core::models::Capability::Vision),
                    "tool_use" | "tools" | "tool-use" | "function_calling" => f
                        .model
                        .capabilities
                        .contains(&llmfit_core::models::Capability::ToolUse),
                    "audio" => f
                        .model
                        .capabilities
                        .contains(&llmfit_core::models::Capability::Audio),
                    "tts" | "text-to-speech" | "text_to_speech" => f
                        .model
                        .capabilities
                        .contains(&llmfit_core::models::Capability::Tts),
                    _ => false,
                })
            });
        }
    }

    // Filter by license if specified
    if let Some(ref lic_str) = license {
        fits.retain(|f| llmfit_core::models::matches_license_filter(&f.model.license, lic_str));
    }

    // Rank within the listed set: every listed model survives unless `-n` or
    // `--min-fit` asked for less.
    if !listed.is_empty() {
        fits.retain(|f| listed.iter().any(|name| *name == f.model.name));
    }

    fits = llmfit_core::fit::rank_models_by_fit(fits);
    fits.truncate(limit.unwrap_or(if listed.is_empty() { 5 } else { usize::MAX }));

    if csv {
        display::display_csv_fits(&fits);
    } else if json {
        if output_llamacpp {
            display::display_json_fits_with_llamacpp(&specs, &fits, codes);
        } else {
            display::display_json_fits(&specs, &fits, codes);
        }
    } else {
        if !fits.is_empty() {
            specs.display();
        }
        display::display_model_fits(&fits);
    }
}

/// `recommend --family`: rank one model family's variants for `engine` on
/// `specs`, highest served precision first. Without `--cluster` the engine
/// is vLLM, so the text stays as it was.
#[allow(clippy::too_many_arguments)]
fn run_recommend_family(
    family: &str,
    limit: usize,
    min_fit: &str,
    runtime_filter: &str,
    capability: Option<&str>,
    license: Option<&str>,
    json: bool,
    codes: bool,
    csv: bool,
    specs: &SystemSpecs,
    db: &ModelDatabase,
    context_limit: Option<u32>,
    engine: ClusterEngine,
) {
    let fail = |kind: &str, message: &str| -> ! {
        if json && !csv {
            display::display_json_error(kind, message);
        } else {
            eprintln!("Error: {}", message);
        }
        std::process::exit(1);
    };
    if family.trim().is_empty() {
        fail(
            "family_invalid",
            "--family needs a model family name, e.g. GLM-5.3",
        );
    }
    // The ranking sizes safetensors repos the way vLLM serves them, which
    // describes nothing on a backend vLLM does not run on.
    if !matches!(
        specs.backend,
        llmfit_core::hardware::GpuBackend::Cuda | llmfit_core::hardware::GpuBackend::Rocm
    ) || !specs.has_gpu
    {
        fail(
            "family_needs_vllm_hardware",
            &format!(
                "--family ranks variants for {} serving, which needs NVIDIA (CUDA) or AMD (ROCm) GPUs; use it with --cluster, or on a machine with such a GPU",
                engine.label()
            ),
        );
    }
    if !matches!(runtime_filter.to_lowercase().as_str(), "any" | "vllm") {
        fail(
            "family_runtime_unsupported",
            "--family ranks variants for vLLM serving; drop --runtime or pass --runtime vllm",
        );
    }
    if capability.is_some() {
        fail(
            "family_filter_unsupported",
            "--family cannot be combined with --capability: every variant of a family shares the base model's capabilities",
        );
    }
    let min_level = match min_fit.to_lowercase().as_str() {
        "perfect" => llmfit_core::fit::FitLevel::Perfect,
        "good" => llmfit_core::fit::FitLevel::Good,
        "marginal" => llmfit_core::fit::FitLevel::Marginal,
        other => fail(
            "min_fit_invalid",
            &format!(
                "Unknown --min-fit '{}'. Valid options: perfect, good, marginal",
                other
            ),
        ),
    };

    let mut ranking = llmfit_core::family::rank_family_for_engine(
        db.get_all_models(),
        family,
        specs,
        context_limit,
        min_level,
        engine,
    );
    if !ranking.ambiguous.is_empty() {
        fail(
            "family_ambiguous",
            &format!(
                "'{}' names several different models, so there is no one family to rank. Name one, for example: {}.",
                family.trim(),
                ranking.ambiguous.join(", ")
            ),
        );
    }
    if ranking.analysed == 0 && ranking.skipped.is_empty() {
        fail(
            "family_not_found",
            &format!(
                "No catalog model is named '{}'. Try `llmfit search {}` to see what the catalog calls it.",
                family.trim(),
                family.trim()
            ),
        );
    }
    if let Some(lic) = license {
        ranking
            .fits
            .retain(|f| llmfit_core::models::matches_license_filter(&f.model.license, lic));
    }

    // What the ranking covered, on stderr so stdout stays one document.
    let fitting = ranking.fits.len();
    eprintln!(
        "Family {}: {} {}-servable variant{} in the catalog, {} fit{}{}",
        family.trim(),
        ranking.analysed,
        engine.label(),
        if ranking.analysed == 1 { "" } else { "s" },
        fitting,
        if fitting == 1 { "s" } else { "" },
        ranking
            .selection_reference
            .as_deref()
            .map_or(String::new(), |r| format!("; base repo {r}")),
    );
    for reason in llmfit_core::family::SkipReason::ALL {
        let n = ranking.skipped.iter().filter(|(_, r)| *r == reason).count();
        if n > 0 {
            eprintln!("  left out {}: {}", n, reason.label_for(engine));
        }
    }

    let mut fits = ranking.fits;
    fits.truncate(limit);
    if csv {
        display::display_csv_fits(&fits);
    } else if json {
        display::display_json_fits(specs, &fits, codes);
    } else {
        if !fits.is_empty() {
            specs.display();
        }
        display::display_model_fits(&fits);
    }
}

fn run_download(
    model: &str,
    quant: Option<&str>,
    budget: Option<f64>,
    list_only: bool,
    output_dir: Option<&std::path::Path>,
    overrides: &HardwareOverrides,
) {
    use llmfit_core::providers::LlamaCppProvider;

    let mut provider = LlamaCppProvider::new();
    if let Some(dir) = output_dir {
        if !dir.exists() {
            eprintln!(
                "Error: --output-dir '{}' does not exist. Create it first or pass an existing directory.",
                dir.display()
            );
            std::process::exit(1);
        }
        if !dir.is_dir() {
            eprintln!(
                "Error: --output-dir '{}' is not a directory.",
                dir.display()
            );
            std::process::exit(1);
        }
        provider.set_models_dir(dir.to_path_buf());
    }

    // Resolve repo ID: try known mapping, then treat as repo, then search
    let repo_id = if model.contains('/') {
        model.to_string()
    } else if let Some(repo) = llmfit_core::providers::gguf_pull_tag(model) {
        repo
    } else {
        // Search HuggingFace
        println!(
            "Searching HuggingFace for GGUF models matching '{}'...",
            model
        );
        let results = LlamaCppProvider::search_hf_gguf(model);
        if results.is_empty() {
            eprintln!(
                "No GGUF models found for '{}'. Try a different search term.",
                model
            );
            eprintln!("Tip: use 'llmfit hf-search <query>' to browse available models.");
            std::process::exit(1);
        }
        if results.len() > 1 && !list_only {
            println!("\nFound {} repositories:", results.len());
            for (i, (id, desc)) in results.iter().enumerate().take(10) {
                println!("  {}. {} ({})", i + 1, id, desc);
            }
            println!("\nUsing first result: {}", results[0].0);
        }
        results[0].0.clone()
    };

    // List available GGUF files
    println!("Fetching available files from {}...", repo_id);
    let files = LlamaCppProvider::list_repo_gguf_files(&repo_id);
    if files.is_empty() {
        eprintln!("No GGUF files found in repository '{}'.", repo_id);
        eprintln!("Make sure this is a valid GGUF repository on HuggingFace.");
        std::process::exit(1);
    }

    if list_only {
        println!("\nAvailable GGUF files in {}:", repo_id);
        println!("{:<60} {:>10}", "Filename", "Size");
        println!("{}", "-".repeat(72));
        for (filename, size) in &files {
            let size_str = if *size > 1_073_741_824 {
                format!("{:.1} GB", *size as f64 / 1_073_741_824.0)
            } else {
                format!("{:.0} MB", *size as f64 / 1_048_576.0)
            };
            println!("{:<60} {:>10}", filename, size_str);
        }
        return;
    }

    // Select the file to download
    let (filename, file_size) = if let Some(q) = quant {
        // User specified a quantization
        let q_lower = q.to_lowercase();
        if let Some((f, s)) = files
            .iter()
            .find(|(f, _)| f.to_lowercase().contains(&q_lower))
        {
            (f.clone(), *s)
        } else {
            eprintln!(
                "No GGUF file found matching quantization '{}' in {}.",
                q, repo_id
            );
            eprintln!("\nAvailable files:");
            for (f, s) in &files {
                let size_str = format!("{:.1} GB", *s as f64 / 1_073_741_824.0);
                eprintln!("  {} ({})", f, size_str);
            }
            std::process::exit(1);
        }
    } else {
        // Auto-select based on hardware budget
        let mem_budget = if let Some(b) = budget {
            b
        } else {
            let specs = detect_specs(overrides);
            specs
                .total_gpu_vram_gb
                .or(Some(specs.available_ram_gb))
                .unwrap_or(16.0)
        };
        if let Some(result) = LlamaCppProvider::select_best_gguf(&files, mem_budget) {
            println!(
                "Selected {} ({:.1} GB) for {:.0} GB memory budget",
                result.0,
                result.1 as f64 / 1_073_741_824.0,
                mem_budget
            );
            result
        } else {
            let Some((f, s)) = LlamaCppProvider::select_smallest_gguf(&files) else {
                eprintln!("No GGUF model with a known size found in {}.", repo_id);
                std::process::exit(1);
            };
            println!(
                "Warning: No quantization fits within {:.0} GB. Downloading smallest: {} ({:.1} GB)",
                mem_budget,
                f,
                s as f64 / 1_073_741_824.0
            );
            (f, s)
        }
    };

    // If the selected file is one shard of a multi-part model, expand it
    // here so we can show the user the full size and part count up front.
    // The actual download is still driven by `download_gguf`, which performs
    // the same expansion internally.
    let shard_set = llmfit_core::providers::collect_shard_set(&files, &filename);
    let (display_name, display_size) = if let Some(ref shards) = shard_set {
        let total: u64 = shards.iter().map(|(_, s)| *s).sum();
        let first = shards[0].0.clone();
        println!(
            "\nDetected sharded model: {} parts (total {:.1} GB)",
            shards.len(),
            total as f64 / 1_073_741_824.0
        );
        for (i, (f, s)) in shards.iter().enumerate() {
            println!(
                "  [{}/{}] {} ({:.1} GB)",
                i + 1,
                shards.len(),
                f,
                *s as f64 / 1_073_741_824.0
            );
        }
        (first, total)
    } else {
        (filename.clone(), file_size)
    };

    println!(
        "\nDownloading {} ({:.1} GB) to {}",
        display_name,
        display_size as f64 / 1_073_741_824.0,
        provider.models_dir().display()
    );

    match provider.download_gguf(&repo_id, &filename) {
        Ok(handle) => {
            // Poll for progress
            loop {
                match handle.receiver.recv() {
                    Ok(llmfit_core::providers::PullEvent::Progress { status, percent }) => {
                        if let Some(p) = percent {
                            print!("\r\x1b[K  {:.1}% - {}", p, status);
                            use std::io::Write;
                            let _ = std::io::stdout().flush();
                        } else {
                            println!("  {}", status);
                        }
                    }
                    Ok(llmfit_core::providers::PullEvent::Done) => {
                        println!("\n\n✓ Download complete!");
                        // For sharded models, point at the first shard;
                        // llama.cpp auto-loads the rest from the same dir.
                        let primary = if let Some(ref shards) = shard_set {
                            shards[0].0.clone()
                        } else {
                            filename.clone()
                        };
                        let local_name = std::path::Path::new(&primary)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&primary);
                        let dest = provider.models_dir().join(local_name);
                        if let Some(ref shards) = shard_set {
                            println!(
                                "  Saved {} shards to: {}",
                                shards.len(),
                                provider.models_dir().display()
                            );
                            for (f, _) in shards {
                                let n = std::path::Path::new(f)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(f);
                                println!("    {}", n);
                            }
                        } else {
                            println!("  Saved to: {}", dest.display());
                        }
                        if provider.llama_cli_path().is_some() {
                            println!(
                                "\n  Run with: llmfit run {}",
                                local_name.trim_end_matches(".gguf")
                            );
                            println!(
                                "  Or directly: {} -m {} -cnv",
                                provider.binary_style().cli_command(),
                                dest.display()
                            );
                        } else {
                            println!("\n  Install llama.cpp to run this model:");
                            println!("    brew install llama.cpp");
                            println!("    # or build from source:");
                            println!(
                                "    git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp"
                            );
                            println!("    cmake -B build && cmake --build build --config Release");
                            println!("\n  Then run: llama-cli -m {} -cnv", dest.display());
                        }
                        break;
                    }
                    Ok(llmfit_core::providers::PullEvent::Error(e)) => {
                        eprintln!("\n\n✗ Download failed: {}", e);
                        std::process::exit(1);
                    }
                    Err(_) => {
                        eprintln!("\n\n✗ Download channel closed unexpectedly");
                        std::process::exit(1);
                    }
                }
            }
        }
        Err(e) => {
            eprintln!("Failed to start download: {}", e);
            std::process::exit(1);
        }
    }
}

fn run_update(trending: usize, downloads: usize, token: Option<String>, status: bool, clear: bool) {
    use llmfit_core::update;

    // ── --status ──────────────────────────────────────────────────────────
    if status {
        match update::cache_file() {
            Some(path) => {
                if path.exists() {
                    let models = update::load_cache();
                    let modified = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| std::time::SystemTime::now().duration_since(t).ok())
                        .map(|d| {
                            let days = d.as_secs() / 86_400;
                            if days == 0 {
                                "today".to_string()
                            } else if days == 1 {
                                "yesterday".to_string()
                            } else {
                                format!("{} days ago", days)
                            }
                        })
                        .unwrap_or_else(|| "unknown".to_string());
                    println!("Cache file : {}", path.display());
                    println!("Models     : {}", models.len());
                    println!("Last update: {}", modified);
                } else {
                    println!("No cache found at {}", path.display());
                    println!("Run 'llmfit update' to fetch the latest models.");
                }
            }
            None => eprintln!("Cannot determine cache directory."),
        }
        return;
    }

    // ── --clear ───────────────────────────────────────────────────────────
    if clear {
        match update::clear_cache() {
            Ok(0) => println!("Cache is already empty."),
            Ok(n) => println!("Cleared {} cached model(s).", n),
            Err(e) => eprintln!("Error: {}", e),
        }
        return;
    }

    // ── fetch ─────────────────────────────────────────────────────────────
    // Resolve HF token: CLI flag wins, then environment variables.
    let resolved_token = token
        .or_else(|| std::env::var("HF_TOKEN").ok())
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok());

    let opts = update::UpdateOptions {
        trending_limit: trending,
        downloads_limit: downloads,
        token: resolved_token,
    };

    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  llmfit — Model Database Update");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    match update::update_model_cache(&opts, |msg| println!("{}", msg)) {
        Ok((new_count, total)) => {
            println!();
            println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            if new_count > 0 {
                println!("  Added {} new model(s) to the cache.", new_count);
            } else {
                println!("  No new models found — cache is up to date.");
            }
            println!("  Total cached: {}", total);
            if let Some(p) = update::cache_file() {
                println!("  Cache file  : {}", p.display());
            }
            println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            println!();
            println!("Run 'llmfit' or 'llmfit fit' to see results with the updated list.");
        }
        Err(e) => {
            eprintln!("Update failed: {}", e);
            std::process::exit(1);
        }
    }
}

fn run_hf_search(query: &str, limit: usize) {
    use llmfit_core::providers::LlamaCppProvider;

    println!(
        "Searching HuggingFace for GGUF models matching '{}'...\n",
        query
    );
    let results = LlamaCppProvider::search_hf_gguf(query);

    if results.is_empty() {
        println!("No GGUF models found. Try a different search term.");
        return;
    }

    println!("{:<50} Type", "Repository");
    println!("{}", "-".repeat(65));
    for (id, desc) in results.iter().take(limit) {
        println!("{:<50} {}", id, desc);
    }

    println!("\nTo download: llmfit download <repository>");
    println!("To list files: llmfit download <repository> --list");
}

fn run_model(model: &str, server: bool, port: u16, ngl: i32, ctx_size: u32) {
    use llmfit_core::providers::LlamaCppProvider;

    let provider = LlamaCppProvider::new();

    // Find the model file
    let model_path = if std::path::Path::new(model).exists() {
        std::path::PathBuf::from(model)
    } else {
        // Search in cache directory
        let gguf_files = provider.list_gguf_files();
        let search = model.to_lowercase();
        let found = gguf_files.into_iter().find(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_lowercase().contains(&search))
                .unwrap_or(false)
        });
        match found {
            Some(p) => p,
            None => {
                eprintln!("Model '{}' not found.", model);
                eprintln!("\nAvailable models in {}:", provider.models_dir().display());
                for f in provider.list_gguf_files() {
                    eprintln!("  {}", f.file_name().unwrap_or_default().to_string_lossy());
                }
                eprintln!("\nUse 'llmfit download <model>' to download a model first.");
                std::process::exit(1);
            }
        }
    };

    if server {
        let Some(bin) = provider.llama_server_path() else {
            eprintln!("llama-server not found in PATH.");
            eprintln!("Install llama.cpp: brew install llama.cpp");
            eprintln!("Or build from source: https://github.com/ggml-org/llama.cpp");
            std::process::exit(1);
        };

        println!(
            "Starting llama-server on port {} with {}...",
            port,
            model_path.display()
        );
        let status = std::process::Command::new(bin)
            .args(provider.binary_style().server_args())
            .args([
                "-m",
                model_path.to_str().unwrap_or(""),
                "--port",
                &port.to_string(),
                "-ngl",
                &ngl.to_string(),
                "-c",
                &ctx_size.to_string(),
            ])
            .status();

        match status {
            Ok(s) if !s.success() => {
                std::process::exit(s.code().unwrap_or(1));
            }
            Err(e) => {
                eprintln!("Failed to run llama-server: {}", e);
                std::process::exit(1);
            }
            _ => {}
        }
    } else {
        let Some(bin) = provider.llama_cli_path() else {
            eprintln!("llama-cli not found in PATH.");
            eprintln!("Install llama.cpp: brew install llama.cpp");
            eprintln!("Or build from source: https://github.com/ggml-org/llama.cpp");
            std::process::exit(1);
        };

        println!("Running {} with llama-cli...\n", model_path.display());
        let status = std::process::Command::new(bin)
            .args(provider.binary_style().cli_args())
            .args([
                "-m",
                model_path.to_str().unwrap_or(""),
                "-ngl",
                &ngl.to_string(),
                "-c",
                &ctx_size.to_string(),
                "-cnv",
            ])
            .status();

        match status {
            Ok(s) if !s.success() => {
                std::process::exit(s.code().unwrap_or(1));
            }
            Err(e) => {
                eprintln!("Failed to run llama-cli: {}", e);
                std::process::exit(1);
            }
            _ => {}
        }
    }
}

fn run_storage(
    args: StorageArgs,
    json: bool,
    codes: bool,
    csv: bool,
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    engine: ClusterEngine,
) -> Result<(), String> {
    if csv {
        return Err("storage supports text or --json output; --csv is not supported".to_string());
    }
    let search = args.search.as_deref().map(str::trim);
    if search == Some("") {
        return Err("--search must not be empty".to_string());
    }
    let request = StorageRequest {
        keep: args.keep,
        selection: match args.selection {
            StorageSelectionArg::Score => StorageSelection::Score,
            StorageSelectionArg::Largest => StorageSelection::Largest,
        },
        os_reserve_gb: parse_storage_size(&args.os_reserve)?,
        scratch: if args.scratch.trim().eq_ignore_ascii_case("auto") {
            ScratchPolicy::Auto
        } else {
            ScratchPolicy::Fixed(parse_storage_size(&args.scratch)?)
        },
        headroom_percent: args.headroom,
        perfect: args.perfect,
    };
    let db = ModelDatabase::new();
    let (specs, config) = detect_specs_and_config(overrides);
    let installed = llmfit_core::analysis::InstalledIndex::empty();
    let mut fits = match config {
        Some(config) => llmfit_core::analysis::build_model_fits_with_config(
            &db,
            &specs,
            &installed,
            context_limit,
            config,
        ),
        None => llmfit_core::analysis::build_model_fits_for_engine(
            &db,
            &specs,
            &installed,
            context_limit,
            None,
            engine,
        ),
    };
    if let Some(search) = search {
        let names: std::collections::HashSet<&str> = db
            .find_model(search)
            .into_iter()
            .map(|m| m.name.as_str())
            .collect();
        fits.retain(|fit| names.contains(fit.model.name.as_str()));
    }
    let estimate = estimate_storage(fits, &request)?;
    if json {
        display::display_json_storage(&specs, &estimate, codes)?;
    } else {
        display::display_storage(&estimate);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_plan(
    model_selector: &str,
    context: u32,
    quant: Option<String>,
    kv_quant: Option<String>,
    target_tps: Option<f64>,
    json: bool,
    codes: bool,
    overrides: &HardwareOverrides,
) -> Result<(), String> {
    let db = ModelDatabase::new();
    let (specs, config) = detect_specs_and_config(overrides);
    let model = resolve_model_selector(db.get_all_models(), model_selector)?;

    let kv_quant = match kv_quant {
        Some(s) => Some(llmfit_core::models::KvQuant::parse(&s).ok_or_else(|| {
            format!(
                "Unsupported --kv-quant '{}'. Valid: fp16, fp8, q8_0, q4_0, tq",
                s
            )
        })?),
        None => None,
    };

    if kv_quant == Some(llmfit_core::models::KvQuant::TurboQuant) {
        eprintln!(
            "warning: TurboQuant is experimental, not in upstream vLLM yet. \
             See https://github.com/0xSero/turboquant for the research integration. \
             Numbers below assume the documented compression ratio applied only to \
             full attention layers."
        );
    }

    let request = PlanRequest {
        context,
        quant,
        target_tps,
        kv_quant,
    };
    // A profile's bandwidth and efficiency are what separate one machine's
    // plan from another's; the default config would report this host's
    // numbers under the profile's name (issue #969).
    let plan = estimate_model_plan_with_config(
        model,
        &request,
        &specs,
        &config.unwrap_or_else(CalcConfig::default),
    )?;

    if json {
        display::display_json_plan(&plan, codes);
    } else {
        specs.display();
        display::display_model_plan(&plan);
    }

    Ok(())
}

pub(crate) fn fmt_context_short(tokens: u32) -> String {
    if tokens % 1024 == 0 {
        format!("{}k", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

/// Format a per-session memory figure for the capacity tables. Uses GB at two
/// decimals at or above 0.01 GB, and MiB below that, so a sub-10-MiB KV cache
/// (tiny models or short contexts) does not render as "0.00 GB" beside a large
/// session count.
pub(crate) fn fmt_gb_per_session(gb: f64) -> String {
    if gb >= 0.01 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.1} MiB", gb * 1024.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_concurrency(
    model_selector: &str,
    quant: Option<String>,
    kv_quant: Option<String>,
    context: Option<u32>,
    users: Option<u32>,
    instances: bool,
    json: bool,
    codes: bool,
    overrides: &HardwareOverrides,
    context_limit: Option<u32>,
    engine: ClusterEngine,
) -> Result<(), String> {
    if let Some(q) = quant.as_deref()
        && !llmfit_core::models::quant_is_recognized(q)
    {
        return Err(format!(
            "Unrecognized --quant '{q}'. Expected a known label such as Q4_K_M, Q6_K, Q8_0, or mlx-4bit (case-sensitive)."
        ));
    }
    let db = ModelDatabase::new();
    let (specs, _config) = detect_specs_and_config(overrides);
    let model = resolve_model_selector(db.get_all_models(), model_selector)?;

    let kv = match kv_quant {
        Some(s) => llmfit_core::models::KvQuant::parse(&s).ok_or_else(|| {
            format!(
                "Unsupported --kv-quant '{}'. Valid: fp16, fp8, q8_0, q4_0, tq",
                s
            )
        })?,
        None => llmfit_core::models::KvQuant::Fp16,
    };

    let fit = if specs.cluster_mode {
        ModelFit::analyze_for_engine(model, &specs, context_limit, engine)
    } else {
        ModelFit::analyze_with_context_limit(model, &specs, context_limit)
    };
    if instances {
        return run_instances(&fit, &specs, quant, kv, context, json, context_limit);
    }
    let quant = quant.unwrap_or_else(|| fit.best_quant.clone());

    // Requested contexts stay as asked; estimate_concurrency clamps each to the
    // effective ceiling (native window, and context_limit if set) while keeping
    // the requested value and marking clamped rungs, so a global cap does not
    // corrupt the structured requested-vs-effective metadata.
    let contexts: Vec<u32> = match context {
        Some(c) => vec![c],
        None => llmfit_core::concurrency::DEFAULT_CONTEXT_LADDER.to_vec(),
    };

    let est = llmfit_core::concurrency::estimate_fit_concurrency(
        &fit,
        &specs,
        &quant,
        kv,
        &contexts,
        context_limit,
    );

    if json {
        let mut payload = serde_json::json!({
            "model": fit.model.name,
            "run_mode": format!("{:?}", fit.run_mode),
            "fit_level": format!("{:?}", fit.fit_level),
            "target_users": users,
            "max_context_for_target": users.and_then(|u| est.max_context_for(u)),
            "estimate": est,
        });
        // Default: Rust variant names (`TooTight`, `Gpu`), deprecated (#1302).
        // With --codes: the fit envelope's codes and labels.
        if codes {
            let obj = payload.as_object_mut().expect("payload is an object");
            obj.insert(
                "fit_level".to_string(),
                serde_json::json!(serve_shared::fit_level_code(fit.fit_level)),
            );
            obj.insert("fit_label".to_string(), serde_json::json!(fit.fit_text()));
            obj.insert(
                "run_mode".to_string(),
                serde_json::json!(serve_shared::run_mode_code(fit.run_mode)),
            );
            obj.insert(
                "run_mode_label".to_string(),
                serde_json::json!(fit.run_mode_text()),
            );
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    specs.display();
    println!();
    println!("Concurrent-session capacity - {}", fit.model.name);
    println!(
        "  pool {:.1} GB | weights+overhead {:.1} GB resident | {:.1} GB for KV | quant {} | KV {}",
        est.pool_gb,
        est.weights_resident_gb,
        est.kv_budget_gb,
        est.quant,
        est.kv_quant.label()
    );
    println!("  native context {}", fmt_context_short(est.native_context));
    println!();
    println!(
        "  {:>9}  {:>5}  {:>13}  {:>8}",
        "context", "clamp", "KV/session", "sessions"
    );
    let mut last_shown: Option<(u32, u32)> = None;
    for slot in &est.ladder {
        // Rungs above the native window all clamp to it and repeat the same
        // row; print each distinct (context, sessions) pair once.
        let key = (slot.effective_context, slot.max_sessions);
        if last_shown == Some(key) {
            continue;
        }
        last_shown = Some(key);
        println!(
            "  {:>9}  {:>5}  {:>13}  {:>8}",
            fmt_context_short(slot.effective_context),
            if slot.clamped { "clamp" } else { "" },
            fmt_gb_per_session(slot.per_session_kv_gb),
            slot.max_sessions
        );
    }
    if let Some(u) = users {
        println!();
        match est.max_context_for(u) {
            Some(c) => println!(
                "  {} concurrent sessions fit up to a {} context.",
                u,
                fmt_context_short(c)
            ),
            None => println!(
                "  {} concurrent sessions do not fit at any listed context.",
                u
            ),
        }
    }
    println!();
    println!("  Memory-capacity ceiling (sessions resident), not a throughput figure under load.");

    Ok(())
}

/// `concurrency --instances` (issue #542): separate instances, each with its
/// own weights and KV cache, one row per quantization.
fn run_instances(
    fit: &ModelFit,
    specs: &SystemSpecs,
    quant: Option<String>,
    kv: llmfit_core::models::KvQuant,
    context: Option<u32>,
    json: bool,
    context_limit: Option<u32>,
) -> Result<(), String> {
    use llmfit_core::concurrency::{self, InstancePoolBasis, InstancePoolKind};

    let quants = match quant {
        Some(q) => vec![q],
        None => concurrency::instance_quants(&fit.model, fit.runtime, specs.cluster_mode),
    };
    let requested = context.unwrap_or(concurrency::DEFAULT_INSTANCES_CONTEXT);
    let est = concurrency::estimate_fit_instances(
        &fit.model,
        specs,
        &quants,
        kv,
        requested,
        context_limit,
    );

    if json {
        let payload = serde_json::json!({
            "model": fit.model.name,
            "mode": "instances",
            "instances": est,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let gb_list = |pools: &[f64]| {
        pools
            .iter()
            .map(|gb| format!("{gb:.1}"))
            .collect::<Vec<_>>()
            .join(" / ")
    };
    let pool_line = match est.pool_kind {
        InstancePoolKind::GpuCards => format!(
            "{} GPU card{}, {} {} GB",
            est.pools_gb.len(),
            if est.pools_gb.len() == 1 { "" } else { "s" },
            match est.pool_basis {
                InstancePoolBasis::Free => "free VRAM",
                InstancePoolBasis::Capacity => "VRAM capacity",
            },
            gb_list(&est.pools_gb)
        ),
        InstancePoolKind::UnifiedMemory => {
            format!("unified memory {} GB", gb_list(&est.pools_gb))
        }
        InstancePoolKind::SystemRam => {
            format!("system RAM, {} GB available", gb_list(&est.pools_gb))
        }
    };
    let context_label = if est.clamped {
        format!(
            "{} (clamped from {})",
            fmt_context_short(est.effective_context),
            fmt_context_short(est.requested_context)
        )
    } else {
        fmt_context_short(est.effective_context)
    };
    // Several pools: GPU cards, or the machines of a unified-memory cluster.
    let show_pools = est.pools_gb.len() > 1;
    let pool_word = if est.pool_kind == InstancePoolKind::GpuCards {
        "card"
    } else {
        "pool"
    };
    let pool_header = format!("per {pool_word}");
    let placement = |row: &concurrency::InstanceRow| {
        if row.pooled {
            "pooled".to_string()
        } else {
            row.per_pool
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join("+")
        }
    };
    let pool_width = est
        .rows
        .iter()
        .map(|r| placement(r).len())
        .max()
        .unwrap_or(0)
        .max(pool_header.len());
    let quant_width = est
        .rows
        .iter()
        .map(|r| r.quant.len())
        .max()
        .unwrap_or(0)
        .max("quant".len());

    specs.display();
    println!();
    println!("Separate-instance capacity - {}", fit.model.name);
    println!(
        "  context {} | KV {} | {}",
        context_label,
        est.kv_quant.label(),
        pool_line
    );
    println!();
    if show_pools {
        println!(
            "  {:<quant_width$}  {:>12}  {:>9}  {:<pool_width$}  {:>10}",
            "quant", "per instance", "instances", pool_header, "left over"
        );
    } else {
        println!(
            "  {:<quant_width$}  {:>12}  {:>9}  {:>10}",
            "quant", "per instance", "instances", "left over"
        );
    }
    for row in &est.rows {
        let left = format!("{:.2} GB", row.left_over_gb);
        if show_pools {
            println!(
                "  {:<quant_width$}  {:>12}  {:>9}  {:<pool_width$}  {:>10}",
                row.quant,
                fmt_gb_per_session(row.per_instance_gb),
                row.instances,
                placement(row),
                left
            );
        } else {
            println!(
                "  {:<quant_width$}  {:>12}  {:>9}  {:>10}",
                row.quant,
                fmt_gb_per_session(row.per_instance_gb),
                row.instances,
                left
            );
        }
    }
    println!();
    if est.rows.iter().any(|r| r.pooled) {
        println!(
            "  pooled: no single {pool_word} holds one instance, so it is split across them, as fit assumes."
        );
    }
    if est.pool_kind == InstancePoolKind::SystemRam && specs.has_gpu && !specs.cluster_mode {
        println!(
            "  system RAM: fit runs this model on the CPU here, so instances are placed in RAM."
        );
    }
    if show_pools && !est.pooled_fallback {
        println!(
            "  cluster: each instance stays on one GPU; a split would need a tensor-parallel layout."
        );
    }
    println!(
        "  Memory-capacity ceiling: each instance holds its own weights, runtime overhead and KV cache."
    );

    Ok(())
}

fn print_concurrency_section(fits: &[ModelFit], specs: &SystemSpecs, context_limit: Option<u32>) {
    if fits.is_empty() {
        return;
    }
    println!();
    // Clamp the reference context to a global cap so the density view never
    // reports a context above --max-context / OLLAMA_CONTEXT_LENGTH.
    let ref_ctx = context_limit.map_or(llmfit_core::fit::DEFAULT_ESTIMATION_CTX, |c| {
        c.min(llmfit_core::fit::DEFAULT_ESTIMATION_CTX)
    });
    println!(
        "Concurrent sessions at a {} context (fp16 KV, memory ceiling):",
        fmt_context_short(ref_ctx)
    );
    for f in fits {
        let est = llmfit_core::concurrency::estimate_fit_concurrency(
            f,
            specs,
            &f.best_quant,
            llmfit_core::models::KvQuant::Fp16,
            &[ref_ctx],
            None,
        );
        let slot = &est.ladder[0];
        println!(
            "  {:<40} {:>4} @ {:>7}  ({}, {}/session)",
            truncate_str(&f.model.name, 40),
            slot.max_sessions,
            fmt_context_short(slot.effective_context),
            f.best_quant,
            fmt_gb_per_session(slot.per_session_kv_gb)
        );
    }
}

// ── bench helpers ──────────────────────────────────────────────────────────

fn target_info(target: &bench::BenchTarget) -> (&str, &str, &str) {
    match target {
        bench::BenchTarget::Ollama { url, model } => ("Ollama", url.as_str(), model.as_str()),
        bench::BenchTarget::VLlm { url, model } => ("vLLM", url.as_str(), model.as_str()),
        bench::BenchTarget::Ferrum { url, model } => ("Ferrum", url.as_str(), model.as_str()),
        bench::BenchTarget::Mlx { url, model } => ("MLX", url.as_str(), model.as_str()),
        bench::BenchTarget::LlamaCpp { url, model } => ("llama.cpp", url.as_str(), model.as_str()),
        bench::BenchTarget::LmStudio { url, model } => ("LM Studio", url.as_str(), model.as_str()),
        bench::BenchTarget::OpenAiCompat { url, model, engine } => {
            (engine.name.as_str(), url.as_str(), model.as_str())
        }
    }
}

/// The engine declared for `--provider openai_compat`, checked against the
/// rest of the bench flags. `None` for every other provider.
fn declared_engine(
    provider: &str,
    url: Option<&str>,
    all: bool,
    name: Option<&str>,
    version: Option<&str>,
    repository: Option<&str>,
) -> Result<Option<bench::DeclaredEngine>, String> {
    if !is_openai_compat_provider(provider) {
        if name.is_some() || version.is_some() || repository.is_some() {
            return Err(
                "--engine-name, --engine-version and --engine-repo need --provider openai_compat"
                    .to_string(),
            );
        }
        return Ok(None);
    }
    if all {
        return Err(
            "--provider openai_compat benchmarks the one server at --url; it cannot be combined with --all"
                .to_string(),
        );
    }
    if url.is_none() {
        return Err("--provider openai_compat needs the server's --url".to_string());
    }
    let (Some(name), Some(version)) = (name, version) else {
        return Err(
            "--provider openai_compat needs --engine-name and --engine-version".to_string(),
        );
    };
    bench::DeclaredEngine::new(name, version, repository).map(Some)
}

fn is_openai_compat_provider(provider: &str) -> bool {
    matches!(
        provider.to_lowercase().as_str(),
        "openai_compat" | "openai-compat"
    )
}

/// Returns at most `max` characters of `s`, appending `…` if truncated.
/// Uses char-aware slicing to avoid panics on multi-byte UTF-8 characters
/// (e.g. CJK ideographs, emoji) that appear in HuggingFace model names.
fn truncate_str(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// What `llmfit --cluster bench` was told about how the endpoint is served.
#[derive(Debug, Clone, Default)]
struct ClusterBenchArgs {
    /// `--tp` and `--pp` (1 when only `--tp` was given).
    layout: Option<llmfit_core::benchmarks::ServingLayout>,
    interconnect: Option<String>,
}

impl ClusterBenchArgs {
    fn is_empty(&self) -> bool {
        self.layout.is_none() && self.interconnect.is_none()
    }

    /// Check what the user typed, so a bad value stops the run before any
    /// endpoint or GitHub is contacted instead of being dropped or cut short
    /// when the result is stored.
    fn validate(&self) -> Result<(), String> {
        if let Some(label) = &self.interconnect {
            let len = label.trim().chars().count();
            if len == 0 {
                return Err("--interconnect must not be empty".to_string());
            }
            if len > share::MAX_INTERCONNECT_LEN {
                return Err(format!(
                    "--interconnect must be at most {} characters",
                    share::MAX_INTERCONNECT_LEN
                ));
            }
        }
        Ok(())
    }

    /// A declared layout places one model on `tp x pp` GPUs, so it cannot
    /// ask for more than the cluster has. The community validator refuses
    /// such a result; say so before benchmarking instead of after sharing.
    fn check_against(&self, specs: &SystemSpecs) -> Result<(), String> {
        let Some(layout) = self.layout else {
            return Ok(());
        };
        let needed = u64::from(layout.tp_size) * u64::from(layout.pp_size);
        if needed > u64::from(specs.gpu_count) {
            return Err(format!(
                "{} needs {needed} GPUs but the cluster has {}",
                layout.label(),
                specs.gpu_count
            ));
        }
        Ok(())
    }
}

/// A cluster result describes a model served across the cluster's GPUs.
/// Ollama serves from one machine, so a run against it cannot be recorded
/// against the cluster.
const CLUSTER_NOT_OLLAMA: &str = "`llmfit --cluster bench` records results against the cluster, and Ollama serves from one machine. Run `llmfit bench` without --cluster on that machine instead.";

/// The layout `--cluster` plans for the catalog model a provider tag names.
/// `None` when the tag matches no catalog model or the model gets no layout.
fn planned_layout(
    model_tag: &str,
    models: &[llmfit_core::models::LlmModel],
    specs: &SystemSpecs,
) -> Option<llmfit_core::benchmarks::ServingLayout> {
    models
        .iter()
        .find(|m| llmfit_core::providers::tag_matches_model(model_tag, &m.name))
        .and_then(|m| ModelFit::analyze(m, specs).serving_layout())
}

/// The context stored with results benchmarked against a cluster: the layout
/// the user declared, or else the one llmfit plans for each model.
fn cluster_bench_context(
    results: &[bench::BenchResult],
    specs: &SystemSpecs,
    args: &ClusterBenchArgs,
    from_kubernetes: bool,
) -> share::BenchContext {
    let db = (args.layout.is_none()).then(ModelDatabase::new);
    share::BenchContext {
        interconnect: args.interconnect.clone(),
        discovery: from_kubernetes.then(|| "kubernetes".to_string()),
        layouts: results
            .iter()
            .map(|r| match args.layout {
                Some(layout) => Some((layout, share::LayoutSource::Declared)),
                None => db
                    .as_ref()
                    .and_then(|db| planned_layout(&r.model, db.get_all_models(), specs))
                    .map(|layout| (layout, share::LayoutSource::Planned)),
            })
            .collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    model: Option<String>,
    provider: &str,
    url_override: Option<String>,
    runs: u32,
    all: bool,
    json: bool,
    share_opts: Option<share::ShareOptions>,
    overrides: &HardwareOverrides,
    engine: Option<bench::DeclaredEngine>,
    cluster_args: &ClusterBenchArgs,
) {
    let runs = runs as usize;

    if !cluster_args.is_empty() && !overrides.use_cluster {
        eprintln!(
            "Error: --tp, --pp and --interconnect describe a cluster; run `llmfit --cluster bench ...` to record results against the saved cluster config."
        );
        std::process::exit(1);
    }
    if let Err(e) = cluster_args.validate() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
    // An explicit `--provider ollama` is refused here, before `--share`
    // starts GitHub authentication; an auto-detected one after the target
    // is resolved.
    if overrides.use_cluster && provider.eq_ignore_ascii_case("ollama") {
        eprintln!("Error: {CLUSTER_NOT_OLLAMA}");
        std::process::exit(1);
    }
    if cluster_args.layout.is_some()
        && let Err(e) = cluster_args.check_against(&detect_specs(overrides))
    {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }

    // With --share, resolve and verify GitHub credentials up front so a
    // missing or expired token surfaces before minutes of benchmarking.
    let share_token = match &share_opts {
        Some(opts) if !opts.dry_run => match share::preflight_auth() {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("Error: --share: {e}");
                std::process::exit(1);
            }
        },
        _ => None,
    };

    // --all mode: discover and bench every available model
    if all {
        let mut targets = bench::discover_all_targets();
        if overrides.use_cluster {
            let found = targets.len();
            targets.retain(|t| !matches!(t, bench::BenchTarget::Ollama { .. }));
            let skipped = found - targets.len();
            if skipped > 0 {
                eprintln!(
                    "  Skipping {skipped} Ollama model(s): Ollama serves from one machine, so its results cannot be recorded against the cluster."
                );
            }
        }
        if targets.is_empty() {
            eprintln!(
                "No providers or models found. Start Ollama, vLLM, Ferrum, LM Studio, MLX, or llama-server first."
            );
            std::process::exit(1);
        }

        if !json {
            println!();
            println!("  Found {} model(s) across all providers:", targets.len());
            for t in &targets {
                let (prov, _, mdl) = target_info(t);
                println!("    - {} ({})", mdl, prov);
            }
            println!();
        }

        let mut results = Vec::new();
        for target in &targets {
            let (provider_name, _url, model_name) = target_info(target);
            if !json {
                println!("  ─── {} via {} ───", model_name, provider_name);
            }
            let progress = |i: usize, total: usize| {
                if !json {
                    if i == 0 {
                        eprint!("  Warming up...");
                    } else {
                        eprint!("\r  Run {}/{}...", i, total);
                    }
                }
            };

            let result = bench::benchmark_target(target, runs, &progress);

            if !json {
                eprintln!();
            }

            match result {
                Ok(r) => {
                    if !json {
                        r.display();
                    }
                    results.push(r);
                }
                Err(e) => {
                    if !json {
                        eprintln!("  Error: {}\n", e);
                    }
                }
            }
        }

        if json {
            let json_out = serde_json::json!({
                "results": results,
            });
            println!("{}", serde_json::to_string_pretty(&json_out).unwrap());
        }
        store_bench_results(
            &results,
            &detect_specs(&overrides.measured_machine()),
            share_opts.is_none(),
            cluster_args,
        );
        if let Some(opts) = share_opts {
            share_pending_cli(&opts, share_token);
        }
        return;
    }

    // Single-target mode
    let target = resolve_bench_target(
        model,
        provider,
        url_override,
        &format!("{} bench", provider.to_lowercase()),
        engine,
    );
    if overrides.use_cluster && matches!(target, bench::BenchTarget::Ollama { .. }) {
        eprintln!("Error: {CLUSTER_NOT_OLLAMA}");
        std::process::exit(1);
    }

    if !json {
        println!();
    }

    let progress = |i: usize, total: usize| {
        if !json {
            if i == 0 {
                eprint!("  Warming up...");
            } else {
                eprint!("\r  Run {}/{}...", i, total);
            }
        }
    };

    let result = bench::benchmark_target(&target, runs, &progress);

    if !json {
        eprintln!();
    }

    match result {
        Ok(r) => {
            if !json {
                r.display();
            }
            let specs = detect_specs(&overrides.measured_machine());
            if json {
                let json_out = serde_json::json!({ "result": r });
                println!("{}", serde_json::to_string_pretty(&json_out).unwrap());
            }
            store_bench_results(
                std::slice::from_ref(&r),
                &specs,
                share_opts.is_none(),
                cluster_args,
            );
            if let Some(opts) = share_opts {
                share_pending_cli(&opts, share_token);
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    }
}

/// Record successful benchmark results in the local store. With `hint`, tells
/// the user where they went and how to contribute them later.
fn store_bench_results(
    results: &[bench::BenchResult],
    specs: &SystemSpecs,
    hint: bool,
    cluster_args: &ClusterBenchArgs,
) {
    if results.is_empty() {
        return;
    }
    let context = if specs.cluster_mode {
        let from_kubernetes = ClusterConfig::load()
            .ok()
            .flatten()
            .is_some_and(|cfg| cfg.is_from_kubernetes());
        let context = cluster_bench_context(results, specs, cluster_args, from_kubernetes);
        if hint {
            for (r, layout) in results.iter().zip(&context.layouts) {
                match layout {
                    Some((layout, share::LayoutSource::Declared)) => {
                        eprintln!("  {}: recorded at {}.", r.model, layout.label())
                    }
                    Some((layout, share::LayoutSource::Planned)) => eprintln!(
                        "  {}: recorded at {}, the layout llmfit plans for it. vLLM does not report its layout; pass --tp/--pp if the endpoint was started differently.",
                        r.model,
                        layout.label()
                    ),
                    None => eprintln!(
                        "  {}: no layout recorded (not a catalog model llmfit can plan), so this result will not calibrate cluster estimates. Pass --tp/--pp to record one.",
                        r.model
                    ),
                }
            }
        }
        context
    } else {
        share::BenchContext::default()
    };
    match share::store_local_with_context(results, specs, &context) {
        Ok(_) => {
            if hint {
                let pending = share::pending_benchmarks().len();
                eprintln!(
                    "\n  Results saved locally ({pending} submission(s) pending). \
                     Contribute them any time with `llmfit bench --share`."
                );
            }
        }
        Err(e) => eprintln!("  Warning: could not save results locally: {e}"),
    }
}

/// Contribute everything in the local pending store as a single PR.
fn share_pending_cli(opts: &share::ShareOptions, token: Option<String>) {
    match share::share_all_pending(opts, token) {
        Ok(Some(outcome)) => {
            if outcome.skipped > 0 {
                eprintln!(
                    "\n  {} previously submitted result(s) were skipped.",
                    outcome.skipped
                );
            }
            match (&outcome.pr_url, outcome.reused_existing_pr) {
                (Some(url), true) => println!(
                    "\n  Added {} submission(s) to your open pull request: {url}",
                    outcome.uploaded
                ),
                (Some(url), false) => println!("\n  Pull request opened: {url}"),
                (None, _) => println!(
                    "\n  All stored results were already contributed upstream — nothing new to submit."
                ),
            }
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("  Share failed: {e}");
            if !share::pending_benchmarks().is_empty() {
                eprintln!(
                    "  Your results remain stored locally; retry with `llmfit bench --share`."
                );
            }
            std::process::exit(1);
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// `llmfit bench <model> --tool-calls`: does the served model return tool
/// calls? Exits 1 when the endpoint cannot be probed.
fn run_tool_probe(
    model: Option<String>,
    provider: &str,
    url_override: Option<String>,
    runs: u32,
    json_output: bool,
    engine: Option<bench::DeclaredEngine>,
) {
    let target = resolve_bench_target(model, provider, url_override, "this bench", engine);
    let (provider_name, url, model_name) = target_info(&target);
    let api_key = match target {
        bench::BenchTarget::LmStudio { .. } => llmfit_core::providers::lmstudio_api_key(),
        _ => None,
    };
    let result = match llmfit_core::tool_probe::probe_openai_compat(
        url,
        api_key.as_deref(),
        model_name,
        provider_name,
        runs as usize,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&result).expect("probe result serializes")
        );
    } else {
        let verdict = serde_json::to_value(result.verdict).expect("verdict serializes");
        println!(
            "  {} ({}): tool calls {} — {}/{} attempts returned a usable call",
            result.model,
            result.provider,
            verdict.as_str().unwrap_or_default(),
            result.passed,
            result.attempts.len()
        );
    }
}

/// The one target a bench names: an explicit provider, or auto-detection.
///
/// `bench` names the bench in the error raised when the provider needs a model
/// and none was given.
fn resolve_bench_target(
    model: Option<String>,
    provider: &str,
    url_override: Option<String>,
    bench: &str,
    engine: Option<bench::DeclaredEngine>,
) -> bench::BenchTarget {
    if let Some(engine) = engine {
        // `declared_engine` has already required --url.
        let url = url_override.unwrap_or_default();
        return match bench::detect_openai_compat_model(&url, model.as_deref()) {
            Ok(model_name) => bench::BenchTarget::OpenAiCompat {
                url,
                model: model_name,
                engine,
            },
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        };
    }
    match provider.to_lowercase().as_str() {
        "ollama" => {
            let url = url_override
                .clone()
                .unwrap_or_else(llmfit_core::providers::ollama_bench_url);
            let model_name = model.unwrap_or_else(|| {
                eprintln!("Error: model name required for {bench}");
                std::process::exit(1);
            });
            bench::BenchTarget::Ollama {
                url,
                model: model_name,
            }
        }
        "vllm" => {
            let url = url_override
                .clone()
                .unwrap_or_else(llmfit_core::providers::vllm_url);
            match bench::detect_vllm_model(&url, model.as_deref()) {
                Ok(model_name) => bench::BenchTarget::VLlm {
                    url,
                    model: model_name,
                },
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "ferrum" => {
            let url = url_override.clone().unwrap_or_else(bench::ferrum_url);
            match bench::detect_ferrum_model(&url, model.as_deref()) {
                Ok(model_name) => bench::BenchTarget::Ferrum {
                    url,
                    model: model_name,
                },
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "lmstudio" | "lm-studio" => {
            let url = url_override
                .clone()
                .unwrap_or_else(llmfit_core::providers::lmstudio_url);
            let model_name =
                bench::detect_lmstudio_model(&url, model.as_deref()).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                });
            bench::BenchTarget::LmStudio {
                url,
                model: model_name,
            }
        }
        "mlx" => {
            let url = url_override.clone().unwrap_or_else(|| {
                std::env::var("MLX_LM_HOST").unwrap_or_else(|_| "http://localhost:8080".to_string())
            });
            let model_name = model.unwrap_or_else(|| {
                eprintln!("Error: model name required for {bench}");
                std::process::exit(1);
            });
            bench::BenchTarget::Mlx {
                url,
                model: model_name,
            }
        }
        "llamacpp" | "llama.cpp" | "llama-server" => {
            let url = url_override.clone().unwrap_or_else(bench::llamacpp_url);
            match bench::detect_model_from_url(&url, model.as_deref()) {
                Ok(model_name) => bench::BenchTarget::LlamaCpp {
                    url,
                    model: model_name,
                },
                Err(_) => {
                    let model_name = model.unwrap_or_else(|| {
                        eprintln!(
                            "Error: could not detect model from llama-server at {}. Use --model",
                            url
                        );
                        std::process::exit(1);
                    });
                    bench::BenchTarget::LlamaCpp {
                        url,
                        model: model_name,
                    }
                }
            }
        }
        _ => match bench::auto_detect_target(model.as_deref()) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn run_quality_bench(
    model: Option<String>,
    provider: &str,
    url_override: Option<String>,
    all: bool,
    json_output: bool,
    show_routing: bool,
    roles_filter: Option<String>,
    quality_config_path: Option<String>,
    skip_filter: Option<String>,
    engine: Option<bench::DeclaredEngine>,
) {
    // Load quality config
    let mut config = match quality_config_path {
        Some(ref path) => {
            let yaml = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Error reading quality config '{}': {}", path, e);
                    std::process::exit(1);
                }
            };
            match quality::load_quality_config(&yaml) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Error parsing quality config '{}': {}", path, e);
                    std::process::exit(1);
                }
            }
        }
        None => quality::default_quality_config(),
    };

    // Apply role filter
    if let Some(ref roles_csv) = roles_filter {
        let keep: Vec<String> = roles_csv
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !keep.is_empty() {
            config
                .roles
                .retain(|name, _| keep.contains(&name.to_lowercase()));
            if config.roles.is_empty() {
                eprintln!("Error: --roles filter matched no roles in the config.");
                std::process::exit(1);
            }
        }
    }

    let role_filter: Option<Vec<String>> = roles_filter.map(|csv| {
        csv.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let skip_patterns: Vec<String> = skip_filter
        .map(|s| {
            s.split(',')
                .map(|p| p.trim().to_lowercase())
                .filter(|p| !p.is_empty())
                .collect()
        })
        .unwrap_or_default();

    // Discover targets
    let targets: Vec<bench::BenchTarget> = if all {
        let all_targets = bench::discover_all_targets();
        if all_targets.is_empty() {
            eprintln!(
                "No providers or models found. Start Ollama, vLLM, Ferrum, LM Studio, MLX, or llama-server first."
            );
            std::process::exit(1);
        }
        if skip_patterns.is_empty() {
            all_targets
        } else {
            all_targets
                .into_iter()
                .filter(|t| {
                    let (_, _, mdl) = target_info(t);
                    let mdl_lower = mdl.to_lowercase();
                    !skip_patterns.iter().any(|p| mdl_lower.contains(p))
                })
                .collect()
        }
    } else {
        let target = resolve_bench_target(model, provider, url_override, "this bench", engine);
        vec![target]
    };

    if targets.is_empty() {
        eprintln!("No models remaining after applying --skip filter.");
        std::process::exit(1);
    }

    if !json_output {
        println!();
        println!("  Quality benchmarking {} model(s)...", targets.len());
        println!();
    }

    let mut all_results: Vec<quality::ModelQualityResult> = Vec::new();

    for target in &targets {
        let (provider_name, _url, model_name) = target_info(target);

        if !json_output {
            println!("  === Model: {} ({}) ===", model_name, provider_name);
            println!();
        }

        let rf = role_filter.as_deref();

        let result = match target {
            bench::BenchTarget::Ollama { url, model } => {
                quality::bench_quality_ollama(url, model, &config, rf)
            }
            bench::BenchTarget::VLlm { url, model }
            | bench::BenchTarget::Ferrum { url, model }
            | bench::BenchTarget::Mlx { url, model }
            | bench::BenchTarget::LlamaCpp { url, model }
            | bench::BenchTarget::OpenAiCompat { url, model, .. } => {
                quality::bench_quality_openai_compat(url, None, model, provider_name, &config, rf)
            }
            bench::BenchTarget::LmStudio { url, model } => {
                let api_key = llmfit_core::providers::lmstudio_api_key();
                quality::bench_quality_openai_compat(
                    url,
                    api_key.as_deref(),
                    model,
                    provider_name,
                    &config,
                    rf,
                )
            }
        };

        if !json_output {
            eprintln!();
        }

        match result {
            Ok(r) => {
                if !json_output && !show_routing {
                    display_quality_result(&r);
                }
                all_results.push(r);
            }
            Err(e) => {
                if !json_output {
                    eprintln!("  Error benchmarking {}: {}", model_name, e);
                    eprintln!();
                }
            }
        }
    }

    if all_results.is_empty() {
        eprintln!("No quality benchmark results collected.");
        std::process::exit(1);
    }

    if show_routing {
        let routing = quality::compute_routing(&all_results);
        let runner_ups = quality::compute_runner_ups(&all_results);

        if json_output {
            let json_out = serde_json::json!({
                "quality_results": all_results,
                "routing": routing,
                "runner_ups": runner_ups,
            });
            println!("{}", serde_json::to_string_pretty(&json_out).unwrap());
        } else {
            display_routing_matrix_full(&all_results, &routing, &runner_ups, config.rubric_version);
        }
    } else if json_output {
        let json_out = serde_json::json!({
            "quality_results": all_results,
        });
        println!("{}", serde_json::to_string_pretty(&json_out).unwrap());
    }
}

fn display_quality_result(result: &quality::ModelQualityResult) {
    println!(
        "  {:20} {:>7}  {:>10}  {:>9}",
        "Role", "Quality", "Speed", "Composite"
    );
    println!("  {}", "─".repeat(52));
    for rs in &result.roles {
        let speed_str = format!("{:.1} t/s", rs.speed);
        println!(
            "  {:20} {:>5.1}    {:>10}  {:>7.1}",
            truncate_str(&rs.role, 20),
            rs.quality,
            &speed_str,
            rs.composite,
        );
    }
    println!();
    println!(
        "  Overall: Q:{:.1}  S:{:.1} t/s  C:{:.1}",
        result.overall_quality, result.overall_speed, result.overall_composite,
    );
    println!();
}

fn display_routing_matrix_full(
    results: &[quality::ModelQualityResult],
    routing: &[quality::RoutingRecommendation],
    _runner_ups: &[quality::RoutingRecommendation],
    rubric_version: u32,
) {
    let provider_label = if !results.is_empty() {
        &results[0].provider
    } else {
        "Unknown"
    };

    let num_models = results.len();
    let num_roles = routing.len();
    let total_tests: usize = results.iter().map(|r| r.roles.len()).sum();

    println!();
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║                MODEL ROUTING MATRIX                  ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!(
        "Provider: {} • Models: {} • Roles: {} • Tests: {}",
        provider_label, num_models, num_roles, total_tests
    );
    println!();

    println!("┌──────────────────┬──────────────────────────┬─────────┬─────────┬───────────┐");
    println!(
        "│ {:16} │ {:24} │ {:>7} │ {:>7} │ {:>9} │",
        "Role", "Best Model", "Quality", "Speed", "Composite"
    );
    println!("├──────────────────┼──────────────────────────┼─────────┼─────────┼───────────┤");

    for rec in routing {
        let speed_str = format!("{:.1} t/s", rec.speed);
        println!(
            "│ {:16} │ {:24} │ {:>5.1}   │ {:>7} │ {:>7.1}   │",
            truncate_str(&rec.role, 16),
            truncate_str(&rec.model, 24),
            rec.quality,
            speed_str,
            rec.composite,
        );
    }

    println!("└──────────────────┴──────────────────────────┴─────────┴─────────┴───────────┘");

    println!();
    println!("── Amplifier Settings (paste into ~/.amplifier/settings.yaml) ──");
    println!();
    println!("routing:");
    println!("  {}:", provider_label.to_lowercase());
    for rec in routing {
        println!("    {}: {}", rec.role, rec.model);
    }

    let baselines = quality::load_baselines(rubric_version);
    if !baselines.is_empty() && !results.is_empty() {
        println!();
        println!("── vs Frontier Models ──");
        println!();
        println!(
            "  {:16} {:>6} {:>12} {:>8} {:>6}",
            "Role", "Local", "Frontier", "Best @", "% of"
        );
        println!("  {}", "─".repeat(52));

        if let Some(best_local) = results.iter().max_by(|a, b| {
            a.overall_composite
                .partial_cmp(&b.overall_composite)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let comparisons = quality::compare_to_baselines(best_local, &baselines);
            for (role, local_c, baseline_model, baseline_c, pct) in &comparisons {
                let indicator = if *pct >= 90.0 {
                    "✓"
                } else if *pct >= 70.0 {
                    "~"
                } else {
                    "✗"
                };
                println!(
                    "  {:16} {:>5.1}  {:>5.1} ({:<6}) {:>5.0}% {}",
                    truncate_str(role, 16),
                    local_c,
                    baseline_c,
                    truncate_str(baseline_model, 6),
                    pct,
                    indicator,
                );
            }
            let avg_pct = if comparisons.is_empty() {
                0.0
            } else {
                comparisons.iter().map(|c| c.4).sum::<f64>() / comparisons.len() as f64
            };
            println!("  {}", "─".repeat(52));
            println!(
                "  {:16} Overall: {:.0}% of frontier  (best local: {})",
                "", avg_pct, best_local.model
            );
        }
    }
    println!();
}

// ── main ───────────────────────────────────────────────────────────────────

/// clap checks `conflicts_with` within one level only. With the sizing flags
/// global, a pair split across the subcommand (`--memory 8G system
/// --memory-percent 50`) would pass, so the same rules are checked again on
/// the merged values.
fn sizing_conflict(cli: &Cli) -> Option<(&'static str, &'static str)> {
    let given = [
        ("--memory", cli.memory.is_some()),
        ("--memory-percent", cli.memory_percent.is_some()),
        ("--ram", cli.ram.is_some()),
        ("--ram-percent", cli.ram_percent.is_some()),
        ("--cpu-cores", cli.cpu_cores.is_some()),
    ];
    for (a, b) in [(1, 0), (3, 2)] {
        if given[a].1 && given[b].1 {
            return Some((given[a].0, given[b].0));
        }
    }
    if cli.profile.is_some()
        && let Some((name, _)) = given.iter().find(|(_, set)| *set)
    {
        return Some(("--profile", name));
    }
    None
}

/// Subcommands that size memory from the context limit. Any other would
/// accept `--agent-*` and ignore it, or report a context it does not use.
fn estimates_memory(command: Option<&Commands>, bare_bench: bool) -> bool {
    match command {
        // Only the bare `bench` TUI reads the context limit; every other form
        // benchmarks a running model and sizes nothing.
        Some(Commands::Bench { .. }) => bare_bench,
        command => matches!(
            command,
            None | Some(
                Commands::Fit { .. }
                    | Commands::Info { .. }
                    | Commands::Diff { .. }
                    | Commands::Concurrency { .. }
                    | Commands::Storage(_)
                    | Commands::Recommend { .. }
                    | Commands::Serve { .. }
            )
        ),
    }
}

/// The bench TUI must not swallow explicit target or run flags, even if their
/// values match the CLI defaults. Use one decision for dispatch and context sizing.
fn bench_is_bare(matches: &clap::ArgMatches) -> bool {
    matches.subcommand_matches("bench").is_some_and(|bench| {
        ![
            "model",
            "provider",
            "url",
            "runs",
            "all",
            "json",
            "quality",
            "routing",
            "tool_calls",
            "share",
            "tp",
            "interconnect",
            "engine_name",
            "engine_version",
            "engine_repo",
        ]
        .iter()
        .any(|id| bench.value_source(id) == Some(clap::parser::ValueSource::CommandLine))
    })
}

/// Refusal for `--agent-*` flags, checked on the merged values: clap's own
/// `requires` and `conflicts_with` do not see a global flag given on the other
/// side of the subcommand.
fn agent_flag_error(cli: &Cli, bare_bench: bool) -> Option<String> {
    match (cli.agent_turns, cli.agent_turn_tokens) {
        (None, None) => return None,
        (Some(_), None) => {
            return Some("--agent-turns needs --agent-turn-tokens".to_string());
        }
        (None, Some(_)) => {
            return Some("--agent-turn-tokens needs --agent-turns".to_string());
        }
        (Some(_), Some(_)) => {}
    }
    if cli.max_context.is_some() {
        return Some(
            "the argument '--agent-turns' cannot be used with '--max-context'".to_string(),
        );
    }
    if !estimates_memory(cli.command.as_ref(), bare_bench) {
        return Some(
            "--agent-turns sizes a memory estimate, which this subcommand does not make \
             (`plan` takes its own --context; only the bare `bench` TUI sizes memory)"
                .to_string(),
        );
    }
    None
}

/// `--codes` only changes the JSON that `fit`, `recommend`, `info`,
/// `concurrency`, `plan` and `storage` print. Anywhere else it would do
/// nothing, so it is an error there.
fn codes_misuse(cli: &Cli) -> Option<&'static str> {
    if !cli.codes {
        return None;
    }
    let json = match &cli.command {
        // The instances document has no fit_level or run_mode to recode.
        Some(Commands::Concurrency {
            instances: true, ..
        }) => return Some("--codes does not apply to concurrency --instances"),
        None
        | Some(Commands::Fit { .. })
        | Some(Commands::Info { .. })
        | Some(Commands::Concurrency { .. })
        | Some(Commands::Plan { .. })
        | Some(Commands::Storage(..)) => cli.json,
        Some(Commands::Recommend { json, .. }) => *json,
        Some(_) => {
            return Some(
                "--codes applies only to fit, recommend, info, concurrency, plan and storage",
            );
        }
    };
    if cli.csv {
        return Some("--codes cannot be used with --csv");
    }
    if !json {
        return Some("--codes requires --json");
    }
    None
}

/// Whether the TUI owns the terminal for this invocation, so a line on stderr
/// would draw over it.
fn opens_tui(cli: &Cli) -> bool {
    cli.tui
        || matches!(cli.command, Some(Commands::Bench { .. }))
        || (cli.command.is_none() && !(cli.cli || cli.json || cli.csv))
}

/// `--csv` prints model rows from `fit`, `recommend`, `cluster plan` and the
/// classic table with no subcommand. `storage` refuses it with its own
/// documented error. Every other command would print its usual text and
/// exit 0, which a script reading CSV cannot tell apart from a result, so it
/// is an error there. `--tui` ignores the subcommand and output flags, so it
/// is never refused.
fn csv_misuse(cli: &Cli) -> Option<&'static str> {
    if !cli.csv || cli.tui {
        return None;
    }
    match &cli.command {
        None
        | Some(Commands::Fit { .. })
        | Some(Commands::Recommend { .. })
        | Some(Commands::Storage(..))
        | Some(Commands::Cluster {
            action: cluster_cli::ClusterAction::Plan { .. },
        }) => None,
        Some(_) => Some("--csv applies only to fit, recommend and cluster plan"),
    }
}

/// `doctor`, `download`, `hf-search`, `run`, `serve` and `update` only ever
/// print text. With `--json` they would print it anyway and exit 0, which a
/// script parsing JSON cannot tell apart from a result, so it is an error
/// there. `--tui` ignores the subcommand and output flags, so it is never
/// refused.
fn json_misuse(cli: &Cli) -> Option<&'static str> {
    if !cli.json || cli.tui {
        return None;
    }
    match &cli.command {
        Some(Commands::Doctor { .. })
        | Some(Commands::Download { .. })
        | Some(Commands::HfSearch { .. })
        | Some(Commands::Run { .. })
        | Some(Commands::Serve { .. })
        | Some(Commands::Update { .. }) => {
            Some("--json is not supported by doctor, download, hf-search, run, serve or update")
        }
        _ => None,
    }
}

/// `--engine` names the engine a cluster fit is planned for. It does nothing
/// on a single-machine fit, on a command that does not analyze, or in the TUI,
/// so those are an error rather than a silent ignore. `--tui` is refused too:
/// it does not get the exception `--csv` and `--json` have.
fn engine_applies(cli: &Cli) -> bool {
    if opens_tui(cli) {
        return false;
    }
    match &cli.command {
        Some(Commands::Cluster { action }) => matches!(
            action,
            cluster_cli::ClusterAction::Plan { .. } | cluster_cli::ClusterAction::Place { .. }
        ),
        Some(
            Commands::Fit { .. }
            | Commands::Info { .. }
            | Commands::Recommend { .. }
            | Commands::Diff { .. }
            | Commands::Concurrency { .. }
            | Commands::Storage(..),
        ) => cli.cluster,
        None => cli.cluster && (cli.cli || cli.json || cli.csv),
        _ => false,
    }
}

fn engine_misuse(cli: &Cli) -> Option<&'static str> {
    if cli.engine.is_some() && !engine_applies(cli) {
        Some(
            "--engine names the engine a cluster fit is planned for. Use it with --cluster on fit, info, recommend, diff, concurrency or storage, or with cluster plan and cluster place",
        )
    } else {
        None
    }
}

fn main() {
    let matches = Cli::command().get_matches();
    let bare_bench = bench_is_bare(&matches);
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if let Some(message) = agent_flag_error(&cli, bare_bench) {
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    if let Some((a, b)) = sizing_conflict(&cli) {
        <Cli as clap::CommandFactory>::command()
            .error(
                clap::error::ErrorKind::ArgumentConflict,
                format!("the argument '{a}' cannot be used with '{b}'"),
            )
            .exit();
    }
    if let Some(message) = codes_misuse(&cli) {
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    if let Some(message) = csv_misuse(&cli) {
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    if let Some(message) = json_misuse(&cli) {
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    if let Some(message) = engine_misuse(&cli) {
        <Cli as clap::CommandFactory>::command()
            .error(clap::error::ErrorKind::ArgumentConflict, message)
            .exit();
    }
    // Absent and explicit `--engine vllm` are the same plan. Resolved once,
    // after the refusal, so a command that does not analyze never sees it.
    let engine = cli.engine.unwrap_or(ClusterEngine::Vllm);
    let prints_only = match &cli.command {
        Some(command) => is_readonly_subcommand(command),
        // With no subcommand, --cli, --json and --csv print the fit table.
        None => cli.cli || cli.json || cli.csv,
    };
    if !cli.tui && prints_only {
        restore_default_sigpipe();
    }
    configure_llama_cpp_path(cli.llama_cpp_path.as_deref());

    let agent = agent_workload(&cli);
    if let Some(agent) = agent
        && !opens_tui(&cli)
    {
        eprintln!("{}", agent.describe());
    }
    let context_limit = resolve_context_limit(cli.max_context, agent);
    let overrides = HardwareOverrides {
        memory: cli.memory,
        memory_percent: cli.memory_percent,
        ram: cli.ram,
        ram_percent: cli.ram_percent,
        cpu_cores: cli.cpu_cores,
        profile: cli.profile,
        use_cluster: cli.cluster,
        no_cluster: cli.no_cluster,
        // `recommend` prints JSON unless told otherwise, so its `--cluster`
        // refusals must be JSON too.
        json: cli.json
            || matches!(
                cli.command.as_ref(),
                Some(Commands::Recommend { json: true, .. })
            ),
    };
    // Output that only prints must not start the dashboard: it would be
    // killed as soon as the table is printed, and with the default SIGPIPE
    // a closed pipe ends the process before `DashboardGuard` can clean up.
    let auto_dashboard = !cli.no_dashboard
        && (cli.tui
            || (!cli.json
                && !matches!(cli.command.as_ref(), Some(Commands::Serve { .. }))
                && !prints_only))
        && !matches!(cli.command.as_ref(), Some(Commands::Cluster { .. }));

    let _dashboard_guard = if auto_dashboard {
        ensure_dashboard_available(&overrides, context_limit)
    } else {
        None
    };

    // --tui forces the interactive TUI regardless of any subcommand or
    // output flags, so a Docker image with a baked-in CMD can still launch
    // the TUI: docker run --rm -it ghcr.io/alexsjones/llmfit --tui
    if cli.tui {
        if let Err(e) = run_tui(&overrides, context_limit, cli.api_key) {
            eprintln!("Error running TUI: {}", e);
            std::process::exit(1);
        }
        return;
    }

    // If a subcommand is given, use classic CLI mode
    if let Some(command) = cli.command {
        match command {
            Commands::System => {
                let specs = detect_specs(&overrides);
                if cli.json {
                    display_json_system_with_providers(&specs);
                } else {
                    specs.display();
                }
            }

            Commands::Doctor { no_update_check } => {
                // A diagnostic report is only useful if it describes the
                // machine it was collected on, so a profile can't be honoured
                // here — refuse instead of printing this host's detection under
                // the profile's name (issue #969).
                if overrides.profile.is_some() {
                    eprintln!(
                        "Error: --profile cannot be used with `doctor`; it reports what this \
                         machine detects. Use `llmfit hardware show <NAME>` to inspect a profile."
                    );
                    std::process::exit(1);
                }
                let version = env!("CARGO_PKG_VERSION");
                let release = llmfit_core::release_check::release_status(version, no_update_check);
                print!(
                    "{}",
                    llmfit_core::doctor::collect_diagnostics(version, &release)
                );
            }

            Commands::Hardware { action } => {
                if let Err(err) = run_hardware(action, cli.json) {
                    eprintln!("Error: {}", err);
                    std::process::exit(1);
                }
            }

            Commands::Claim {
                model,
                min_tps,
                quant,
                efficiency,
                device_class,
                template,
                name,
            } => {
                let db = ModelDatabase::new();
                let target = llmfit_core::claim::ClaimTarget {
                    min_tps,
                    efficiency_pct: efficiency,
                    device_class,
                    template,
                    quant,
                    name,
                };
                let rendered = resolve_model_selector(db.get_all_models(), &model).and_then(|m| {
                    if cli.json {
                        llmfit_core::claim::render_json(m, &target, env!("CARGO_PKG_VERSION"))
                    } else {
                        llmfit_core::claim::render(m, &target)
                    }
                });
                match rendered {
                    Ok(out) => {
                        if cli.json {
                            println!("{}", out)
                        } else {
                            print!("{}", out)
                        }
                    }
                    Err(err) => {
                        if cli.json {
                            display::display_json_error(command_error_kind("claim", &err), &err);
                        } else {
                            eprintln!("Error: {}", err);
                        }
                        std::process::exit(1);
                    }
                }
            }

            Commands::List { sort } => {
                let db = ModelDatabase::new();
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(db.get_all_models())
                            .expect("JSON serialization failed")
                    );
                } else {
                    display::display_all_models(db.get_all_models(), sort.into());
                }
            }

            Commands::Fit {
                perfect,
                show_incompatible,
                tool_use,
                uncensored,
                providers,
                limit,
                sort,
                concurrency,
            } => {
                run_fit(
                    perfect,
                    show_incompatible,
                    tool_use,
                    uncensored,
                    &providers,
                    limit,
                    sort.into(),
                    cli.json,
                    cli.codes,
                    cli.csv,
                    &overrides,
                    context_limit,
                    concurrency,
                    engine,
                );
            }

            Commands::Search { query } => {
                let db = ModelDatabase::new();
                let results = db.find_model(&query);
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&results).expect("JSON serialization failed")
                    );
                } else if results.is_empty() {
                    // Fallback: search HuggingFace directly for GGUF models
                    use llmfit_core::providers::LlamaCppProvider;
                    println!(
                        "\nNo local models found matching '{}'. Searching HuggingFace...\n",
                        query
                    );
                    let hf_results = LlamaCppProvider::search_hf_gguf(&query);
                    if hf_results.is_empty() {
                        println!("No models found matching '{}'.", query);
                    } else {
                        println!("{:<50} Type", "Repository");
                        println!("{}", "-".repeat(65));
                        for (id, desc) in hf_results.iter().take(20) {
                            println!("{:<50} {}", id, desc);
                        }
                        println!("\nTo download: llmfit download <repository>");
                        println!(
                            "Tip: run 'llmfit update' to add trending models to the local index."
                        );
                    }
                } else {
                    display::display_search_results(&results, &query);
                }
            }

            Commands::Info { model } => {
                let db = ModelDatabase::new();
                let (specs, config) = detect_specs_and_config(&overrides);
                let models = db.get_all_models();

                let idx = match find_name_index_by_selector(models, &model, |m| m.name.as_str()) {
                    Ok(i) => i,
                    Err(err) => {
                        if cli.json {
                            display::display_json_error(selector_error_kind(&err), &err);
                        } else {
                            println!("\n{}", err);
                        }
                        std::process::exit(1);
                    }
                };

                let mut fit = if specs.cluster_mode {
                    ModelFit::analyze_for_engine(&models[idx], &specs, context_limit, engine)
                } else {
                    llmfit_core::analysis::analyze_with_optional_config(
                        &models[idx],
                        &specs,
                        context_limit,
                        config.as_ref(),
                    )
                };
                // Your own runs, then community runs, then presets, as the
                // fit table reports them.
                let measured = llmfit_core::analysis::measured_for_fit(&fit, &specs);
                fit.set_measured_tps(measured);
                fit.refresh_estimate_confidence();
                if cli.json {
                    display::display_json_fits(&specs, &[fit], cli.codes);
                } else {
                    display::display_model_detail(&fit);
                }
            }

            Commands::Diff {
                model_a,
                model_b,
                sort,
                fit,
                limit,
            } => {
                run_diff(
                    model_a,
                    model_b,
                    fit,
                    sort.into(),
                    limit,
                    cli.json,
                    &overrides,
                    context_limit,
                    engine,
                );
            }

            Commands::Concurrency {
                model,
                quant,
                kv_quant,
                context,
                users,
                instances,
            } => {
                // A workload describes the KV cache each instance needs. A
                // plain --max-context is only a ceiling on the 4k default.
                let context = match (context, instances, agent) {
                    (None, true, Some(workload)) => Some(workload.context_tokens()),
                    _ => context,
                };
                if let Err(err) = run_concurrency(
                    &model,
                    quant,
                    kv_quant,
                    context,
                    users,
                    instances,
                    cli.json,
                    cli.codes,
                    &overrides,
                    context_limit,
                    engine,
                ) {
                    if cli.json {
                        display::display_json_error(command_error_kind("concurrency", &err), &err);
                    } else {
                        eprintln!("Error: {}", err);
                    }
                    std::process::exit(1);
                }
            }

            Commands::Plan {
                model,
                context,
                quant,
                kv_quant,
                target_tps,
            } => {
                if let Err(err) = run_plan(
                    &model, context, quant, kv_quant, target_tps, cli.json, cli.codes, &overrides,
                ) {
                    if cli.json {
                        display::display_json_error(command_error_kind("plan", &err), &err);
                    } else {
                        eprintln!("Error: {}", err);
                    }
                    std::process::exit(1);
                }
            }

            Commands::Storage(args) => {
                if let Err(err) = run_storage(
                    args,
                    cli.json,
                    cli.codes,
                    cli.csv,
                    &overrides,
                    context_limit,
                    engine,
                ) {
                    if cli.json {
                        display::display_json_error("storage", &err);
                    } else {
                        eprintln!("Error: {err}");
                    }
                    std::process::exit(1);
                }
            }

            Commands::Recommend {
                limit,
                use_case,
                models,
                min_fit,
                runtime,
                force_runtime,
                capability,
                license,
                json,
                output_llamacpp,
                family,
            } => {
                run_recommend(
                    limit,
                    use_case,
                    models,
                    min_fit,
                    runtime,
                    force_runtime,
                    capability,
                    license,
                    json,
                    cli.codes,
                    cli.csv,
                    output_llamacpp,
                    family,
                    &overrides,
                    context_limit,
                    engine,
                );
            }

            Commands::Download {
                model,
                quant,
                budget,
                list,
                output_dir,
            } => {
                run_download(
                    &model,
                    quant.as_deref(),
                    budget,
                    list,
                    output_dir.as_deref(),
                    &overrides,
                );
            }

            Commands::HfSearch { query, limit } => {
                run_hf_search(&query, limit);
            }

            Commands::Update {
                trending,
                downloads,
                token,
                status,
                clear,
            } => {
                run_update(trending, downloads, token, status, clear);
            }

            Commands::Run {
                model,
                server,
                port,
                ngl,
                ctx_size,
            } => {
                run_model(&model, server, port, ngl, ctx_size);
            }

            Commands::Serve {
                host,
                port,
                unix_socket,
                mcp,
                send_events,
                nats_url,
            } => {
                #[cfg(not(feature = "nats"))]
                if send_events {
                    eprintln!(
                        "Error: --send-events requires the 'nats' feature. Rebuild with: cargo build --features nats"
                    );
                    std::process::exit(1);
                }
                #[cfg(not(feature = "nats"))]
                let _ = (&send_events, &nats_url);

                if mcp {
                    if let Err(err) = mcp_server::run_mcp_server(&overrides, context_limit) {
                        eprintln!("Error: {}", err);
                        std::process::exit(1);
                    }
                } else {
                    #[cfg(feature = "nats")]
                    if send_events {
                        eprintln!("NATS events enabled, publishing to {}", nats_url);
                    }

                    if let Err(err) = serve_api::run_serve(
                        &host,
                        port,
                        unix_socket.as_deref(),
                        &overrides,
                        context_limit,
                    ) {
                        eprintln!("Error: {}", err);
                        std::process::exit(1);
                    }
                }
            }

            Commands::Bench {
                model,
                provider,
                url,
                runs,
                all,
                json,
                quality,
                routing,
                tool_calls,
                roles,
                quality_config,
                skip,
                share,
                dry_run,
                yes,
                engine_name,
                engine_version,
                engine_repo,
                tp,
                pp,
                interconnect,
            } => {
                let engine = match declared_engine(
                    &provider,
                    url.as_deref(),
                    all,
                    engine_name.as_deref(),
                    engine_version.as_deref(),
                    engine_repo.as_deref(),
                ) {
                    Ok(engine) => engine,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        std::process::exit(1);
                    }
                };
                if bare_bench {
                    if let Err(e) = run_tui_bench(&overrides, context_limit, cli.api_key) {
                        eprintln!("Error running bench TUI: {}", e);
                        std::process::exit(1);
                    }
                } else if tool_calls {
                    run_tool_probe(model, &provider, url, runs, json, engine);
                } else if quality || routing {
                    run_quality_bench(
                        model,
                        &provider,
                        url,
                        all,
                        json,
                        routing,
                        roles,
                        quality_config,
                        skip,
                        engine,
                    );
                } else if share && model.is_none() && !all && provider == "auto" && url.is_none() {
                    // `llmfit bench --share` with nothing to bench: contribute
                    // previously stored local benchmarks.
                    share_pending_cli(
                        &share::ShareOptions {
                            dry_run,
                            assume_yes: yes,
                        },
                        None,
                    );
                } else {
                    let share_opts = share.then_some(share::ShareOptions {
                        dry_run,
                        assume_yes: yes,
                    });
                    run_bench(
                        model,
                        &provider,
                        url,
                        runs,
                        all,
                        json,
                        share_opts,
                        &overrides,
                        engine,
                        &ClusterBenchArgs {
                            layout: tp.map(|tp_size| llmfit_core::benchmarks::ServingLayout {
                                tp_size,
                                pp_size: pp.unwrap_or(1),
                            }),
                            interconnect,
                        },
                    );
                }
            }

            Commands::Cluster { action } => {
                cluster_cli::run(action, cli.json, &overrides, context_limit, engine)
            }
        }
        return;
    }

    // If --cli, --json, or --csv flag, use classic fit output
    if cli.cli || cli.json || cli.csv {
        run_fit(
            cli.perfect,
            false,
            cli.tool_use,
            cli.uncensored,
            &[],
            cli.limit,
            cli.sort.into(),
            cli.json,
            cli.codes,
            cli.csv,
            &overrides,
            context_limit,
            cli.concurrency,
            engine,
        );
        return;
    }

    // Default: launch TUI
    if let Err(e) = run_tui(&overrides, context_limit, cli.api_key) {
        eprintln!("Error running TUI: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn benchmarks_are_recorded_against_the_host_not_the_profile() {
        let mut overrides = HardwareOverrides::none();
        overrides.profile = Some("nvidia-rtx-4090".to_string());
        overrides.no_cluster = true;
        overrides.json = true;

        let host = overrides.measured_machine();
        assert_eq!(host.profile, None);
        assert!(host.no_cluster && host.json, "other flags are kept");

        let mut corrected = HardwareOverrides::none();
        corrected.memory = Some("24G".to_string());
        assert_eq!(
            corrected.measured_machine().memory.as_deref(),
            Some("24G"),
            "--memory corrects detection of the host, so it stays"
        );
    }
    #[test]
    fn explicit_bench_targets_and_runs_are_not_bare() {
        let classify = |args: &[&str]| {
            let matches = Cli::command()
                .try_get_matches_from(args)
                .expect("parse bench");
            bench_is_bare(&matches)
        };
        assert!(classify(&["llmfit", "bench"]));
        assert!(!classify(&["llmfit", "bench", "--provider", "ollama"]));
        assert!(!classify(&["llmfit", "bench", "--provider", "auto"]));
        assert!(!classify(&["llmfit", "bench", "--runs", "3"]));
        assert!(!classify(&[
            "llmfit",
            "bench",
            "--url",
            "http://127.0.0.1:9"
        ]));
        assert!(!classify(&["llmfit", "bench", "model"]));
        assert!(!classify(&["llmfit", "bench", "--json"]));
        assert!(!classify(&["llmfit", "system"]));
    }

    /// A Kubernetes-discovered config is not told that Ray reported no
    /// VRAM (#1365).
    #[test]
    fn cluster_vram_unset_hint_names_the_discovery_source() {
        let kube = super::cluster_vram_unset_hint(true, "cluster.toml");
        assert!(!kube.contains("Ray"), "{kube}");
        assert!(kube.contains("nvidia.com/gpu.memory") && kube.contains("--memory"));
        let ray = super::cluster_vram_unset_hint(false, "cluster.toml");
        assert!(ray.contains("Ray reported no VRAM"), "{ray}");
    }

    use super::*;

    /// A declared layout is recorded for the result as given; nothing is
    /// planned and the catalog is not consulted.
    #[test]
    fn cluster_bench_context_records_a_declared_layout() {
        let layout = llmfit_core::benchmarks::ServingLayout {
            tp_size: 8,
            pp_size: 2,
        };
        let result = bench::BenchResult {
            model: "not-in-any-catalog".to_string(),
            provider: "vllm".to_string(),
            engine: None,
            runs: vec![],
            summary: bench::BenchSummary {
                num_runs: 1,
                avg_ttft_ms: None,
                avg_tps: 10.0,
                min_tps: 10.0,
                max_tps: 10.0,
                avg_total_ms: 1.0,
                avg_output_tokens: 1.0,
            },
        };
        let specs = ClusterConfig::from_nodes("10.0.0.1", Vec::new()).to_system_specs();
        let declared = cluster_bench_context(
            std::slice::from_ref(&result),
            &specs,
            &ClusterBenchArgs {
                layout: Some(layout),
                interconnect: Some("400GbE".to_string()),
            },
            true,
        );
        assert_eq!(
            declared.layouts,
            vec![Some((layout, share::LayoutSource::Declared))]
        );
        assert_eq!(declared.discovery.as_deref(), Some("kubernetes"));
        assert_eq!(declared.interconnect.as_deref(), Some("400GbE"));

        // With no declared layout, a model llmfit cannot plan records none.
        let planned = cluster_bench_context(&[result], &specs, &ClusterBenchArgs::default(), false);
        assert_eq!(planned.layouts, vec![None]);
        assert_eq!(planned.discovery, None);
    }
    use llmfit_core::fit::{FitLevel, InferenceRuntime, RunMode, ScoreComponents};
    use llmfit_core::models::LlmModel;
    use ratatui::backend::{Backend, ClearType, TestBackend, WindowSize};
    use ratatui::buffer::Cell;
    use ratatui::layout::{Position, Size};

    /// Test backend that treats any cursor-position query as a regression.
    struct NoCursorPositionBackend {
        inner: TestBackend,
        full_clears: usize,
    }

    impl NoCursorPositionBackend {
        fn new(width: u16, height: u16) -> Self {
            Self {
                inner: TestBackend::new(width, height),
                full_clears: 0,
            }
        }
    }

    impl Backend for NoCursorPositionBackend {
        type Error = std::convert::Infallible;

        fn draw<'a, I>(&mut self, content: I) -> Result<(), Self::Error>
        where
            I: Iterator<Item = (u16, u16, &'a Cell)>,
        {
            self.inner.draw(content)
        }

        fn hide_cursor(&mut self) -> Result<(), Self::Error> {
            self.inner.hide_cursor()
        }

        fn show_cursor(&mut self) -> Result<(), Self::Error> {
            self.inner.show_cursor()
        }

        fn get_cursor_position(&mut self) -> Result<Position, Self::Error> {
            panic!("startup clear must not query the terminal cursor position")
        }

        fn set_cursor_position<P: Into<Position>>(
            &mut self,
            position: P,
        ) -> Result<(), Self::Error> {
            self.inner.set_cursor_position(position)
        }

        fn clear(&mut self) -> Result<(), Self::Error> {
            self.full_clears += 1;
            self.inner.clear()
        }

        fn clear_region(&mut self, clear_type: ClearType) -> Result<(), Self::Error> {
            if clear_type == ClearType::All {
                self.full_clears += 1;
            }
            self.inner.clear_region(clear_type)
        }

        fn size(&self) -> Result<Size, Self::Error> {
            self.inner.size()
        }

        fn window_size(&mut self) -> Result<WindowSize, Self::Error> {
            self.inner.window_size()
        }

        fn flush(&mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
    }

    #[test]
    fn startup_clear_avoids_cursor_query_and_forces_full_redraw() {
        let backend = NoCursorPositionBackend::new(5, 2);
        let mut terminal =
            ratatui::Terminal::new(backend).expect("test terminal should initialize");

        terminal
            .draw(|frame| frame.render_widget("xxxxx", frame.area()))
            .expect("boot frame should draw");
        clear_tui_after_boot(&mut terminal).expect("startup clear should succeed without CPR");

        terminal
            .backend()
            .inner
            .assert_buffer_lines(["     ", "     "]);
        assert_eq!(terminal.backend().full_clears, 1);

        // Drawing identical content proves the startup clear also reset
        // Ratatui's previous buffer; otherwise the diff would be empty and the
        // cleared backend would stay blank.
        terminal
            .draw(|frame| frame.render_widget("xxxxx", frame.area()))
            .expect("main frame should redraw after startup clear");
        terminal
            .backend()
            .inner
            .assert_buffer_lines(["xxxxx", "     "]);
    }

    // ── Cluster spec detection and overrides ────

    fn make_test_cluster_config() -> ClusterConfig {
        let make_node =
            |hostname: &str, ip: &str, is_head: bool| llmfit_core::cluster::ClusterNode {
                hostname: hostname.to_string(),
                ip: ip.to_string(),
                gpu_name: "A100-80GB".to_string(),
                gpu_vram_gb: 80.0,
                total_ram_gb: 512.0,
                cpu_cores: 64,
                gpu_count: 4,
                allocatable_gpu_count: Some(4),
                unified_memory: false,
                is_head,
                backend: Some(llmfit_core::hardware::GpuBackend::Cuda),
            };
        ClusterConfig {
            version: llmfit_core::cluster::CLUSTER_CONFIG_VERSION,
            name: "test-cluster".to_string(),
            nodes: vec![
                make_node("node-1", "10.0.0.1", true),
                make_node("node-2", "10.0.0.2", false),
            ],
            head_ip: "10.0.0.1".to_string(),
            ray_port: 8265,
        }
    }

    /// The v1.1.19 repro: `llmfit --cluster diff <refused> <fitting>` on
    /// 3 x DGX Spark listed the refused Qwen3-Coder-480B first under
    /// "sorted by Score". Named pairs follow the ranked order.
    #[test]
    fn named_diff_heading_does_not_claim_a_sort() {
        assert_eq!(display::diff_order_label(false, "Score"), "sorted by Score");
        let named = display::diff_order_label(true, "Score");
        assert!(!named.contains("sorted"), "{named}");
    }

    #[test]
    fn named_diff_never_puts_a_refused_model_first() {
        // Three 120 GB GPUs in one node: TP=3 is the only split big enough
        // for Qwen3-Coder-480B and vLLM refuses it. (On 3 x DGX Spark, one
        // GPU per node, it now runs as a TP=1, PP=3 pipeline instead; a
        // single node has no pipeline to fall back to.)
        let mut cfg = make_test_cluster_config();
        cfg.nodes = vec![llmfit_core::cluster::ClusterNode {
            hostname: "gpu-0".to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA GB10".to_string(),
            gpu_vram_gb: 120.0,
            total_ram_gb: 384.0,
            cpu_cores: 60,
            gpu_count: 3,
            allocatable_gpu_count: Some(3),
            unified_memory: true,
            is_head: true,
            backend: Some(llmfit_core::hardware::GpuBackend::Cuda),
        }];
        let specs = cfg.to_system_specs();
        let db = ModelDatabase::new();
        let fits: Vec<ModelFit> = db
            .get_all_models()
            .iter()
            .filter(|m| {
                m.name == "Qwen/Qwen3-Coder-480B-A35B-Instruct"
                    || m.name == "Qwen/Qwen3-32B"
                    || m.name == "Qwen/Qwen3-8B"
            })
            .map(|m| ModelFit::analyze(m, &specs))
            .collect();
        let fits = llmfit_core::fit::rank_models_by_fit_opts_col(fits, false, SortColumn::Score);
        let refused = fits
            .iter()
            .position(|f| f.layout_refusal.is_some())
            .expect("Qwen3-Coder-480B is refused on 3 GPUs");
        let fitting = fits
            .iter()
            .position(|f| f.model.name == "Qwen/Qwen3-32B")
            .expect("Qwen3-32B in catalog");
        assert_ne!(fits[fitting].fit_level, FitLevel::TooTight);
        // The refused model scores higher, but must not head the table.
        assert!(fits[refused].score > fits[fitting].score);
        for (a, b) in [(refused, fitting), (fitting, refused)] {
            let pair = named_pair_for_diff(&fits, a, b);
            assert_eq!(pair[0].model.name, "Qwen/Qwen3-32B");
            assert!(pair[1].layout_refusal.is_some());
        }
        // Two runnable models keep the order they were named in.
        let small = fits
            .iter()
            .position(|f| f.model.name == "Qwen/Qwen3-8B")
            .expect("Qwen3-8B in catalog");
        for (a, b) in [(small, fitting), (fitting, small)] {
            let pair = named_pair_for_diff(&fits, a, b);
            assert_eq!(pair[0].model.name, fits[a].model.name);
            assert_eq!(pair[1].model.name, fits[b].model.name);
        }
    }

    /// An explicit `--cluster` with no config on disk must hard-fail,
    /// never silently fall back to local hardware detection.
    #[test]
    fn cluster_base_hard_fails_when_forced_and_missing() {
        assert!(matches!(
            decide_cluster_base(true, || Ok(None)),
            ClusterBase::Missing
        ));
    }

    /// An explicit `--cluster` with an unreadable/malformed config must
    /// hard-fail as well, and keep the loader's reason for the user.
    #[test]
    fn cluster_base_hard_fails_when_forced_and_unparseable() {
        match decide_cluster_base(true, || Err("line 3: expected `=`".to_string())) {
            ClusterBase::Invalid(e) => assert!(e.contains("line 3")),
            other => panic!("expected ClusterBase::Invalid, got {other:?}"),
        }
    }

    /// Happy path: forced `--cluster` uses the loaded config as the base.
    #[test]
    fn cluster_base_uses_loaded_config_when_forced() {
        match decide_cluster_base(true, || Ok(Some(make_test_cluster_config()))) {
            ClusterBase::Use(cfg) => {
                assert_eq!(cfg.node_count(), 2);
                assert_eq!(cfg.total_vram_gb(), 640.0);
            }
            _ => panic!("expected ClusterBase::Use"),
        }
    }

    /// Without `--cluster`, cluster config must not even be loaded: default
    /// stays local single-node detection.
    #[test]
    fn cluster_base_stays_local_without_forced_flag() {
        let loader_not_called: fn() -> Result<Option<ClusterConfig>, String> =
            || unreachable!("loader must not run without --cluster");
        assert!(matches!(
            decide_cluster_base(false, loader_not_called),
            ClusterBase::Local
        ));
    }

    /// --memory / --ram / --cpu-cores must apply to cluster-derived
    /// specs exactly as they do to locally detected specs, and must preserve
    /// cluster provenance metadata.
    #[test]
    fn hardware_overrides_apply_to_cluster_derived_specs() {
        let specs = make_test_cluster_config().to_system_specs();
        assert_eq!(specs.total_gpu_vram_gb, Some(640.0));
        assert_eq!(specs.total_ram_gb, 1024.0);
        assert!(specs.cluster_mode);
        assert_eq!(specs.cluster_node_count, 2);

        let overrides = HardwareOverrides {
            memory: Some("100G".to_string()),
            memory_percent: None,
            ram: Some("2048G".to_string()),
            ram_percent: None,
            cpu_cores: Some(128),
            profile: None,
            use_cluster: true,
            no_cluster: false,
            json: false,
        };
        let out = apply_hardware_overrides(specs, &overrides);

        // --memory is per-GPU: 100G across the aggregate count (2 nodes x 4 GPUs).
        assert_eq!(out.gpu_vram_gb, Some(100.0));
        assert_eq!(out.total_gpu_vram_gb, Some(800.0));
        // --ram replaces the cluster-wide totals (90% OS-reservation model).
        assert_eq!(out.total_ram_gb, 2048.0);
        assert_eq!(out.available_ram_gb, 2048.0 * 0.9);
        // --cpu-cores replaces the aggregate core count.
        assert_eq!(out.total_cpu_cores, 128);
        // Cluster provenance survives the overrides.
        assert!(out.cluster_mode);
        assert_eq!(out.cluster_node_count, 2);
    }

    /// The banner states the pool the fit uses, after `--memory`, not the
    /// config's raw total (issue: "253 GB" while 100 GB was used, and
    /// "0 GB total VRAM" for a Ray config).
    #[test]
    fn cluster_json_errors_read_as_sentences() {
        assert_eq!(
            join_problem_and_hint(
                "no cluster config found at /x/cluster.toml",
                "Run `llmfit cluster init`."
            ),
            "no cluster config found at /x/cluster.toml. Run `llmfit cluster init`."
        );
        assert_eq!(join_problem_and_hint("Bad.", "Fix it."), "Bad. Fix it.");
        assert_eq!(join_problem_and_hint("Bad", ""), "Bad");
    }

    #[test]
    fn cluster_banner_reports_the_pool_after_overrides() {
        let pair = ClusterBanner {
            node_count: 2,
            config_vram_gb: 253.14,
        };
        assert_eq!(
            cluster_banner_line(pair, 253.14, false),
            "📡 Using cluster config: 2 nodes, 253 GB total VRAM"
        );
        assert_eq!(
            cluster_banner_line(pair, 100.0, true),
            "📡 Using cluster config: 2 nodes, 100 GB usable VRAM (VRAM override; config says 253 GB)"
        );
        let ray = ClusterBanner {
            node_count: 1,
            config_vram_gb: 0.0,
        };
        assert_eq!(
            cluster_banner_line(ray, 96.0, true),
            "📡 Using cluster config: 1 node, 96 GB usable VRAM (VRAM override; config has no VRAM)"
        );
        // Mixed cards without an override keep the smallest-GPU note.
        let mixed = ClusterBanner {
            node_count: 2,
            config_vram_gb: 208.0,
        };
        assert!(cluster_banner_line(mixed, 96.0, false).contains("96 GB usable"));
    }

    /// Configs saved via `cluster init --ray-url` when Ray reports no GPU
    /// stats are flagged so `detect_specs` can refuse to analyze them
    /// instead of producing meaningless zero-VRAM recommendations.
    #[test]
    fn zero_vram_gpu_nodes_flags_ray_discovered_configs() {
        let mut cfg = make_test_cluster_config();
        assert!(cfg.zero_vram_gpu_nodes().is_empty());

        // Freshly discovered config: Ray reports GPU counts, never VRAM.
        for node in &mut cfg.nodes {
            node.gpu_vram_gb = 0.0;
        }
        assert_eq!(cfg.zero_vram_gpu_nodes(), vec![0, 1]);

        // Head-only nodes without GPUs are not flagged.
        cfg.nodes[1].gpu_count = 0;
        assert_eq!(cfg.zero_vram_gpu_nodes(), vec![0]);

        // Filling in per-GPU VRAM clears the flag.
        cfg.nodes[0].gpu_vram_gb = 80.0;
        assert!(cfg.zero_vram_gpu_nodes().is_empty());
    }

    /// `fit --cluster --memory 80G` must be able to rescue a Ray-discovered
    /// (zero-VRAM) config: the check has to account for `--memory`.
    #[test]
    fn memory_override_resolves_zero_vram_cluster() {
        let mut cfg = make_test_cluster_config();
        for node in &mut cfg.nodes {
            node.gpu_vram_gb = 0.0;
        }
        let mut overrides = HardwareOverrides {
            memory: None,
            memory_percent: None,
            ram: None,
            ram_percent: None,
            cpu_cores: None,
            profile: None,
            use_cluster: true,
            no_cluster: false,
            json: false,
        };
        assert_eq!(unresolved_cluster_vram(&cfg, &overrides), vec![0, 1]);

        overrides.memory = Some("not-a-size".to_string());
        assert_eq!(unresolved_cluster_vram(&cfg, &overrides), vec![0, 1]);

        overrides.memory = Some("80G".to_string());
        assert!(unresolved_cluster_vram(&cfg, &overrides).is_empty());

        // And the resulting specs carry real VRAM.
        let out = apply_hardware_overrides(cfg.to_system_specs(), &overrides);
        assert_eq!(out.gpu_vram_gb, Some(80.0));
    }

    /// `--engine` names a cluster plan. An unknown name is a clap error.
    /// A known name on a command that does not plan a cluster fit, including
    /// `--tui`, is refused rather than ignored.
    #[test]
    fn engine_flag_names_a_cluster_plan_and_is_refused_elsewhere() {
        use clap::Parser;
        let expected = "--engine names the engine a cluster fit is planned for. Use it with --cluster on fit, info, recommend, diff, concurrency or storage, or with cluster plan and cluster place";

        assert!(
            Cli::try_parse_from(["llmfit", "--engine", "no-such", "info", "m"]).is_err(),
            "an unknown engine is a clap error"
        );

        let bare = Cli::try_parse_from(["llmfit", "--engine", "SGLang", "info", "m"]).unwrap();
        assert_eq!(bare.engine, Some(ClusterEngine::Sglang));
        assert_eq!(engine_misuse(&bare), Some(expected));

        let tui = Cli::try_parse_from(["llmfit", "--tui", "--engine", "sglang"]).unwrap();
        assert_eq!(engine_misuse(&tui), Some(expected));
        let tui_fit =
            Cli::try_parse_from(["llmfit", "--tui", "--cluster", "--engine", "sglang", "fit"])
                .unwrap();
        assert_eq!(
            engine_misuse(&tui_fit),
            Some(expected),
            "--tui is refused, not ignored the way --csv is"
        );

        let info = Cli::try_parse_from(["llmfit", "--cluster", "--engine", "sglang", "info", "m"])
            .unwrap();
        assert_eq!(engine_misuse(&info), None);
        let plan =
            Cli::try_parse_from(["llmfit", "cluster", "plan", "--engine", "sglang", "GLM-5.3"])
                .unwrap();
        assert_eq!(engine_misuse(&plan), None);
        let place = Cli::try_parse_from([
            "llmfit", "--engine", "sglang", "cluster", "place", "-w", "GLM-5.3",
        ])
        .unwrap();
        assert_eq!(engine_misuse(&place), None);

        let status =
            Cli::try_parse_from(["llmfit", "--engine", "sglang", "cluster", "status"]).unwrap();
        assert_eq!(engine_misuse(&status), Some(expected));
        let system =
            Cli::try_parse_from(["llmfit", "--cluster", "--engine", "vllm", "system"]).unwrap();
        assert_eq!(system.engine, Some(ClusterEngine::Vllm));
        assert_eq!(engine_misuse(&system), Some(expected));
    }

    /// A hardware profile is a whole single machine; combining it with
    /// aggregate cluster specs yields a hybrid that exists nowhere.
    #[test]
    fn profile_conflicts_with_cluster() {
        use clap::Parser;
        assert!(Cli::try_parse_from(["llmfit", "--profile", "x", "--cluster"]).is_err());
        assert!(Cli::try_parse_from(["llmfit", "--profile", "x", "--no-cluster"]).is_ok());
    }

    /// `--tui` opens the interactive view whatever subcommand or output flag
    /// a baked-in Docker CMD carries, so the `--csv` and `--json` refusals
    /// must not stop it.
    #[test]
    fn forced_tui_ignores_unsupported_output_flags() {
        use clap::Parser;
        let csv = Cli::try_parse_from(["llmfit", "--tui", "--csv", "system"]).unwrap();
        assert_eq!(csv_misuse(&csv), None);
        let json = Cli::try_parse_from(["llmfit", "--tui", "--json", "doctor"]).unwrap();
        assert_eq!(json_misuse(&json), None);
        let csv = Cli::try_parse_from(["llmfit", "--csv", "system"]).unwrap();
        assert!(csv_misuse(&csv).is_some());
        let json = Cli::try_parse_from(["llmfit", "--json", "doctor"]).unwrap();
        assert!(json_misuse(&json).is_some());
    }

    /// `doctor --no-update-check` keeps the report offline (#930), and
    /// `--json` stays refused with it.
    #[test]
    fn doctor_takes_no_update_check() {
        use clap::Parser;
        let cli = Cli::try_parse_from(["llmfit", "doctor", "--no-update-check"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::Doctor {
                no_update_check: true
            })
        ));
        let cli = Cli::try_parse_from(["llmfit", "doctor"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::Doctor {
                no_update_check: false
            })
        ));
        let json =
            Cli::try_parse_from(["llmfit", "--json", "doctor", "--no-update-check"]).unwrap();
        assert!(json_misuse(&json).is_some());
    }

    /// `--users` asks for sessions sharing one copy of the weights, which
    /// `--instances` does not count (issue #542).
    #[test]
    fn concurrency_instances_rejects_users() {
        use clap::Parser;
        let ok = Cli::try_parse_from([
            "llmfit",
            "concurrency",
            "qwen",
            "--instances",
            "--context",
            "8192",
        ])
        .expect("--instances parses");
        assert!(matches!(
            ok.command,
            Some(Commands::Concurrency {
                instances: true,
                context: Some(8192),
                ..
            })
        ));
        assert!(
            Cli::try_parse_from([
                "llmfit",
                "concurrency",
                "qwen",
                "--instances",
                "--users",
                "4"
            ])
            .is_err()
        );
    }

    fn mock_fit(name: &str, fit_level: FitLevel) -> ModelFit {
        ModelFit {
            model: LlmModel {
                name: name.to_string(),
                provider: "test".to_string(),
                parameter_count: "7B".to_string(),
                parameters_raw: None,
                min_ram_gb: 4.0,
                recommended_ram_gb: 8.0,
                min_vram_gb: Some(4.0),
                quantization: "Q4_K_M".to_string(),
                context_length: 8192,
                use_case: "general".to_string(),
                is_moe: false,
                num_experts: None,
                active_experts: None,
                active_parameters: None,
                release_date: Some("2025-01-01".to_string()),
                gguf_sources: vec![],
                capabilities: vec![],
                languages: vec![],
                format: llmfit_core::models::ModelFormat::default(),
                num_attention_heads: None,
                num_key_value_heads: None,
                num_hidden_layers: None,
                head_dim: None,
                attention_layout: None,
                license: None,
                hidden_size: None,
                moe_intermediate_size: None,
                vocab_size: None,
                tie_word_embeddings: None,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                shared_expert_intermediate_size: None,
                architecture: None,
            },
            fit_level,
            run_mode: RunMode::Gpu,
            memory_required_gb: 4.0,
            memory_available_gb: 8.0,
            utilization_pct: 50.0,
            notes: vec![],
            moe_offloaded_gb: None,
            score: 80.0,
            score_components: ScoreComponents {
                quality: 80.0,
                speed: 80.0,
                fit: 80.0,
                context: 80.0,
            },
            estimated_tps: 30.0,
            best_quant: "Q4_K_M".to_string(),
            use_case: llmfit_core::models::UseCase::General,
            runtime: InferenceRuntime::LlamaCpp,
            installed: false,
            fits_with_turboquant: false,
            effective_context_length: 8192,
            usable_context: 8192,
            estimate_basis: Default::default(),
            measured_tps: None,
            tp_size: None,
            pp_size: None,
            layout_refusal: None,
            tp_layout_invalid: false,
            estimate_confidence: llmfit_core::fit::EstimateConfidence::Estimated,
            prefill_tps: None,
            ttft_ms: None,
            cluster_engine: None,
        }
    }

    #[test]
    fn incompatible_backend_rows_have_no_execution_estimates() {
        use llmfit_core::hardware::GpuBackend;
        use llmfit_core::models::{Capability, ModelFormat};

        let specs = SystemSpecs {
            total_ram_gb: 64.0,
            available_ram_gb: 64.0,
            total_cpu_cores: 16,
            cpu_name: "Test CPU".to_string(),
            has_gpu: false,
            gpu_vram_gb: None,
            total_gpu_vram_gb: None,
            gpu_available_gb: None,
            gpu_name: None,
            gpu_count: 0,
            unified_memory: false,
            backend: GpuBackend::CpuX86,
            gpus: vec![],
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };
        let base = mock_fit("test/model", FitLevel::Good).model;
        let mut mlx = base.clone();
        mlx.name = "mlx-community/model-7B".to_string();
        mlx.quantization = "mlx-4bit".to_string();
        let mut awq = base.clone();
        awq.format = ModelFormat::Awq;
        awq.quantization = "AWQ-4bit".to_string();
        let mut gptq = base.clone();
        gptq.format = ModelFormat::Gptq;
        gptq.quantization = "GPTQ-Int4".to_string();
        let mut tts = base;
        tts.capabilities.push(Capability::Tts);

        for model in [mlx, awq, gptq, tts] {
            assert!(!llmfit_core::fit::backend_compatible(&model, &specs));
            let fit = backend_incompatible_fit(&model, &specs, Some(1024));
            assert_eq!(fit.fit_level, FitLevel::TooTight);
            assert_eq!(fit.runtime, InferenceRuntime::Unsupported);
            assert_eq!(fit.estimated_tps, 0.0);
            assert_eq!(fit.score, 0.0);
            assert_eq!(fit.usable_context, 0);
            assert_eq!(fit.effective_context_length, 1024);
            assert!(fit.measured_tps.is_none());
            assert!(fit.prefill_tps.is_none());
            assert!(fit.ttft_ms.is_none());
            assert!(fit.estimate_basis.local_calibration.is_none());
            assert!(!fit.fits_with_turboquant);
            assert_eq!(
                fit.effective_estimate_confidence(),
                llmfit_core::fit::EstimateConfidence::Unsupported
            );
            assert!(fit.notes.iter().any(|note| note.contains("Not runnable")));
        }
    }

    #[test]
    fn fit_filter_runnable_excludes_too_tight() {
        let runnable = mock_fit("alpha/model", FitLevel::Good);
        let tight = mock_fit("beta/model", FitLevel::TooTight);
        assert!(fit_matches_filter(&runnable, FitArg::Runnable));
        assert!(!fit_matches_filter(&tight, FitArg::Runnable));
    }

    #[test]
    fn selector_prefers_exact_match() {
        let fits = vec![
            mock_fit("org/model-a", FitLevel::Perfect),
            mock_fit("org/model-a-instruct", FitLevel::Perfect),
        ];
        let idx = find_fit_index_by_selector(&fits, "org/model-a").expect("should resolve");
        assert_eq!(idx, 0);
    }

    #[test]
    fn selector_errors_on_ambiguous_partial() {
        let fits = vec![
            mock_fit("org/model-a", FitLevel::Perfect),
            mock_fit("org/model-a-instruct", FitLevel::Perfect),
        ];
        let err = find_fit_index_by_selector(&fits, "model-a").expect_err("should be ambiguous");
        assert!(err.contains("Multiple models match"));
    }

    #[test]
    fn generic_selector_prefers_exact_match_for_models() {
        let models = vec![
            LlmModel {
                name: "Qwen/Qwen3-Coder-Next-FP8".to_string(),
                provider: "Qwen".to_string(),
                parameter_count: "7B".to_string(),
                parameters_raw: None,
                min_ram_gb: 4.0,
                recommended_ram_gb: 8.0,
                min_vram_gb: Some(4.0),
                quantization: "Q4_K_M".to_string(),
                context_length: 8192,
                use_case: "general".to_string(),
                is_moe: false,
                num_experts: None,
                active_experts: None,
                active_parameters: None,
                release_date: None,
                gguf_sources: vec![],
                capabilities: vec![],
                languages: vec![],
                format: llmfit_core::models::ModelFormat::default(),
                num_attention_heads: None,
                num_key_value_heads: None,
                num_hidden_layers: None,
                head_dim: None,
                attention_layout: None,
                license: None,
                hidden_size: None,
                moe_intermediate_size: None,
                vocab_size: None,
                tie_word_embeddings: None,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                shared_expert_intermediate_size: None,
                architecture: None,
            },
            LlmModel {
                name: "Qwen/Qwen3-Coder-Next".to_string(),
                provider: "Qwen".to_string(),
                parameter_count: "7B".to_string(),
                parameters_raw: None,
                min_ram_gb: 4.0,
                recommended_ram_gb: 8.0,
                min_vram_gb: Some(4.0),
                quantization: "Q4_K_M".to_string(),
                context_length: 8192,
                use_case: "general".to_string(),
                is_moe: false,
                num_experts: None,
                active_experts: None,
                active_parameters: None,
                release_date: None,
                gguf_sources: vec![],
                capabilities: vec![],
                languages: vec![],
                format: llmfit_core::models::ModelFormat::default(),
                num_attention_heads: None,
                num_key_value_heads: None,
                num_hidden_layers: None,
                head_dim: None,
                attention_layout: None,
                license: None,
                hidden_size: None,
                moe_intermediate_size: None,
                vocab_size: None,
                tie_word_embeddings: None,
                kv_lora_rank: None,
                qk_rope_head_dim: None,
                weight_dtypes: None,
                shared_expert_intermediate_size: None,
                architecture: None,
            },
        ];

        let idx =
            find_name_index_by_selector(&models, "Qwen/Qwen3-Coder-Next", |m| m.name.as_str())
                .expect("should resolve exact model");
        assert_eq!(idx, 1);
    }

    #[test]
    fn truncate_str_handles_multibyte_utf8() {
        // ASCII — no truncation needed
        assert_eq!(truncate_str("hello", 10), "hello");
        // ASCII — truncation
        assert_eq!(truncate_str("hello world", 5), "hell…");
        // CJK ideographs (3-byte UTF-8 each) — must not panic
        assert_eq!(truncate_str("こんにちは世界", 4), "こんに…");
        // Single emoji (4-byte UTF-8) — must not panic on byte boundary
        assert_eq!(truncate_str("🚀 hello", 4), "🚀 h…");
        // Exact max length — no truncation
        assert_eq!(truncate_str("abc", 3), "abc");
    }

    #[test]
    fn fmt_gb_per_session_keeps_small_values_visible() {
        assert_eq!(fmt_gb_per_session(1.5), "1.50 GB");
        assert_eq!(fmt_gb_per_session(0.01), "0.01 GB");
        // Sub-10-MiB values must stay visible, not collapse to "0.00 GB".
        assert_eq!(fmt_gb_per_session(0.0006), "0.6 MiB");
        assert_eq!(fmt_gb_per_session(0.0), "0.0 MiB");
    }

    #[test]
    fn readonly_subcommands_never_autostart_dashboard() {
        let storage = Cli::try_parse_from(["llmfit", "storage"]).expect("storage command");
        assert!(is_readonly_subcommand(
            storage.command.as_ref().expect("subcommand")
        ));
        // Read-only informational commands must not spawn the background
        // dashboard server, so a failing run cannot orphan a `serve` child
        // (regression for #837).
        assert!(is_readonly_subcommand(&Commands::Plan {
            model: "qwen".into(),
            context: 32768,
            quant: None,
            kv_quant: None,
            target_tps: None,
        }));
        assert!(is_readonly_subcommand(&Commands::System));
        assert!(is_readonly_subcommand(&Commands::Info {
            model: "qwen".into()
        }));
        // Commands that may meaningfully want a dashboard or mutate state.
        assert!(!is_readonly_subcommand(&Commands::Serve {
            host: "127.0.0.1".into(),
            port: 8787,
            unix_socket: None,
            mcp: false,
            send_events: false,
            nats_url: "nats://localhost:4222".into(),
        }));
        assert!(!is_readonly_subcommand(&Commands::Download {
            model: "qwen".into(),
            quant: None,
            budget: None,
            list: false,
            output_dir: None,
        }));
        assert!(!is_readonly_subcommand(&Commands::Run {
            model: "qwen".into(),
            server: false,
            port: 8080,
            ngl: -1,
            ctx_size: 4096,
        }));
    }

    /// An address on 127.0.0.1 that refuses connections: bind a port, then
    /// release it.
    fn refused_addr() -> std::net::SocketAddr {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    }

    #[test]
    fn any_address_reachable_tries_later_addresses() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let live = listener.local_addr().unwrap();

        // The first address refuses and the second accepts, so this fails
        // if only the first resolved address is tried, whatever order the
        // host's resolver returns.
        assert!(any_address_reachable([refused_addr(), live]));
    }

    #[test]
    fn any_address_reachable_is_false_when_nothing_listens() {
        assert!(!any_address_reachable([refused_addr()]));
        assert!(!any_address_reachable(Vec::new()));
    }

    #[test]
    fn recommend_runtime_filter_parses_aliases_and_rejects_unknown() {
        use llmfit_core::fit::InferenceRuntime;

        assert_eq!(parse_recommend_runtime_filter("any"), Ok(None));
        for alias in ["llamacpp", "llama.cpp", "llama_cpp", "LLAMACPP"] {
            assert_eq!(
                parse_recommend_runtime_filter(alias),
                Ok(Some(InferenceRuntime::LlamaCpp)),
                "{alias}"
            );
        }
        assert_eq!(
            parse_recommend_runtime_filter("mlx"),
            Ok(Some(InferenceRuntime::Mlx))
        );
        assert_eq!(
            parse_recommend_runtime_filter("vllm"),
            Ok(Some(InferenceRuntime::Vllm))
        );
        assert_eq!(
            parse_recommend_runtime_filter("bitnet.cpp"),
            Ok(Some(InferenceRuntime::BitNet))
        );
        assert!(
            parse_recommend_runtime_filter("ollama")
                .is_err_and(|message| message.contains("Unknown --runtime 'ollama'"))
        );
    }
}
