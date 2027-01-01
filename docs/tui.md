# TUI Guide

Everything about llmfit's interactive terminal UI: navigation, planning, simulation, configuration, downloads, the community leaderboard, benchmarking, themes, and the web dashboard.

[← Back to README](../README.md)

### TUI (default)

```sh
llmfit
```

Launches the interactive terminal UI. Your system specs (CPU, RAM, GPU name, VRAM, backend) are shown at the top. Models are listed in a scrollable table sorted by composite score. Each row shows the model's score, estimated tok/s, best quantization for your hardware, run mode, memory usage, and use-case category.

The search and filter bar uses compact labels in narrow terminals. When only search fits, filter shortcuts remain available in Normal mode. Widen the terminal to restore the filter boxes.

| Key                        | Action                                                                |
|----------------------------|-----------------------------------------------------------------------|
| `Up` / `Down` or `j` / `k` | Navigate models                                                       |
| `/`                        | Enter search mode (partial match on name, provider, params, use case) |
| `Esc` or `Enter`           | Exit search mode                                                      |
| `Ctrl-U`                   | Clear search                                                          |
| `f`                        | Cycle fit filter: All, Runnable, Trade-off, Perfect, Good, Marginal   |
| `a`                        | Cycle availability filter: All, GGUF Avail, Installed, Starred        |
| `w`                        | Star or unstar the selected model (persisted shortlist)               |
| `s`                        | Cycle sort: Score, Qual+, Speed+, Room+, tok/s, Mem%, Ctx, Date, …    |
| `v`                        | Enter Visual mode (select multiple models)                            |
| `V`                        | Enter Select mode (column-based filtering)                            |
| `t`                        | Cycle color theme (saved automatically)                               |
| `p`                        | Open Plan mode for selected model (hardware planning)                 |
| `P`                        | Open provider filter popup (type to fuzzy-filter providers)          |
| `U`                        | Open use-case filter popup                                            |
| `C`                        | Open capability filter popup                                          |
| `L`                        | Open license filter popup                                             |
| `R`                        | Open runtime/backend filter popup (llama.cpp, MLX, vLLM)             |
| `S`                        | Open hardware simulation popup (override RAM/VRAM/CPU)                |
| `A`                        | Open advanced configuration popup (tune efficiency, run mode factors) |
| `b`                        | Open community leaderboard view (measured community results)          |
| `I`                        | Open inference bench view (local quality scoring against your models) |
| `h`                        | Open help popup (all key bindings)                                    |
| `m`                        | Mark selected model for compare                                       |
| `c`                        | Open compare view (marked vs selected)                                |
| `x`                        | Clear compare mark                                                    |
| `E`                        | Export the shown list (filters and sort order) as CSV                 |
| `i`                        | Toggle installed-first sorting (any detected runtime provider)        |
| `d`                        | Download selected model (provider picker when multiple are available) |
| `D`                        | Open Download Manager (history, deletion, config)                     |
| `r`                        | Refresh installed models from runtime providers                       |
| `Enter`                    | Toggle detail view for selected model                                 |
| `PgUp` / `PgDn`            | Scroll by 10                                                          |
| `g` / `G`                  | Jump to top / bottom                                                  |
| `q`                        | Quit                                                                  |

**Starred models.** Press `w` on a selected row (table or detail) to star or unstar it. A `★` appears in the Inst column (`★✓` when the model is also installed). Stars persist in `~/.config/llmfit/stars.json` and reload on the next TUI start. Cycle `a` to **Starred** to show only that shortlist; it still combines with search, fit, provider, and the other filters. An empty Starred list leaves the table empty — press `w` to star the last selected model.

### Mouse navigation

Click a model row to select it; double-click to open details. Use the mouse wheel or scrollbar to scroll without changing selection. Keyboard navigation brings the selected row back into view. Click a column header to sort; click again to reverse direction. Search/filter boxes, hotkey hints, checkbox options and editable fields also accept clicks. Click a different visible filter box (Providers, Use Case, or Caps) to switch lists in one click. Click the same box or the table outside the list to dismiss it without changing your selection. Footer shortcuts remain active.

### Vim-like modes

The TUI uses Vim-inspired modes shown in the bottom-left status bar. The current mode determines which keys are active.

#### Normal mode

The default mode. Navigate, search, filter, and open views. All keys in the table above apply here.

#### Visual mode (`v`)

Select a contiguous range of models for bulk comparison. Press `v` to anchor at the current row, then navigate with `j`/`k` or arrow keys to extend the selection. Selected rows are highlighted.

| Key                 | Action                                                 |
|---------------------|--------------------------------------------------------|
| `j` / `k` or arrows | Extend selection up/down                               |
| `c`                 | Compare all selected models (opens multi-compare view) |
| `m`                 | Mark current model for two-model compare               |
| `Esc` or `v`        | Exit Visual mode                                       |

The multi-compare view displays a table where rows are attributes (Score, tok/s, Fit, Mem%, Params, Mode, Context, Quant, etc.) and columns are models. Best values are highlighted. Use `h`/`l` or arrow keys to scroll horizontally if more models are selected than fit on screen.

#### Select mode (`V`)

Column-based actions. Press `V` (shift-v) to enter Select mode, then use `h`/`l` or arrow keys to move between column headers. The active column is visually highlighted. Press `Enter` or `Space` to trigger that column's current action.

| Column                        | Filter action                                                             |
|-------------------------------|---------------------------------------------------------------------------|
| Inst                          | Cycle availability filter                                                 |
| Model                         | Enter search mode                                                         |
| Provider                      | Open provider popup                                                       |
| Params                        | Open parameter-size bucket popup (<3B, 3-7B, 7-14B, 14-30B, 30-70B, 70B+) |
| Score, tok/s, Mem%, Ctx, Date | Sort by that column                                                       |
| Quant                         | Open quantization popup                                                   |
| Mode                          | Open run-mode popup (GPU, MoE, CPU+GPU, CPU)                              |
| Fit                           | Cycle fit filter                                                          |
| Use Case                      | Open use-case popup                                                       |

Row navigation still works in Select mode so you can see the effect of actions as you apply them: `j`/`k`, arrow keys, `Ctrl-U`, `Ctrl-D`, `PageUp`, `PageDown`, `Home`, and `End`. Press `Esc` to return to Normal mode.

### TUI Plan mode (`p`)

Plan mode inverts normal fit analysis: instead of asking "what fits my hardware?", it estimates "what hardware is needed for this model config?".

Use `p` on a selected row, then:

| Key                    | Action                                                    |
|------------------------|-----------------------------------------------------------|
| `Tab` / `j` / `k`      | Move between editable fields (Context, Quant, Target TPS) |
| `Left` / `Right`       | Move cursor in current field                              |
| Type                   | Edit current field                                        |
| `Backspace` / `Delete` | Remove characters                                         |
| `Ctrl-U`               | Clear current field                                       |
| `Esc` or `q`           | Exit Plan mode                                            |

Plan mode shows estimates for:
- minimum and recommended VRAM/RAM/CPU cores
- feasible run paths (GPU, CPU offload, CPU-only)
- upgrade deltas to reach better fit targets

### Downloads (`HF DLs`)

The last column shows how often a model was downloaded from Hugging Face in the last 30 days, as of the catalog refresh (for example `337`, `34K` or `1.2M`). The detail view (`Enter`) shows the full number. `—` means the count is not known. Downloads do not affect the score or the ranking.

The column needs a terminal at least 156 columns wide; on a narrower one it is hidden.

### Best trade-offs (`◆`)

A model marked `◆` in the Score column is a best trade-off: no other model in the list has higher or equal quality, higher or equal speed and lower or equal memory, while beating it on at least one of the three. Every other runnable model is beaten on all three by at least one `◆` model.

- Press `f` until the fit filter reads **Trade-off** to list only these models. On a typical machine this leaves a few dozen out of thousands.
- The front is computed over the models your other filters leave (provider, use case, capability, runtime and so on), so "best trade-offs among coding models" works. Search does not change it, and it is recalculated when you simulate other hardware with `S`.
- Models that do not run on this hardware are left out.
- The detail view (`Enter`) shows a **Trade-off** line: either that the model is a best trade-off, or which model beats it and by how much, for example `beaten by Qwen3-8B: quality +4, 2.1× faster, 1.4 GB less memory`.

The three axes are the quality score component (shown in the detail view's Score Breakdown), the estimated tok/s, and the memory the model needs. Context length is not one of them.

### Ranking presets (`s`)

Besides the columns, the `s` cycle includes three ranking presets for choosing among models that already fit:

| Preset   | Leans on                                   | Weights (quality : speed : headroom) |
|----------|--------------------------------------------|--------------------------------------|
| `Qual+`  | The smartest model that still runs well    | 3 : 1 : 0.5                          |
| `Speed+` | The fastest model that is still good       | 1 : 3 : 0.5                          |
| `Room+`  | Leaving memory free for other models/apps  | 1 : 1 : 3                            |

While a preset is active, the Score column is renamed **Mix** and shows the preset's score (0-100), and the detail view adds a **Mix** line.

A preset combines its factors as a weighted geometric mean rather than the weighted sum behind the default Score, so a model has to be decent on every factor: an excellent model at 1 tok/s cannot win on quality alone. Speed is log-scaled, so going from 2 to 20 tok/s counts as much as 20 to 200. Headroom is the share of the memory pool the model leaves free. The default Score and its per-use-case weights (tunable in Advanced Configuration, `A`) are unchanged.

### Hardware Simulation (`S`)

Press `S` to open the hardware simulation popup. Override RAM, VRAM, and CPU core count to see which models would fit on different target hardware. All model scores, fit levels, and speed estimates are recalculated instantly against the simulated specs.

![Hardware Simulation](../assets/simulation.png)

| Key                    | Action                                  |
|------------------------|-----------------------------------------|
| `Tab` / `j` / `k`      | Switch between RAM, VRAM, CPU fields    |
| Type digits            | Edit the selected field                 |
| `Enter`               | Apply simulation                        |
| `Ctrl-R`              | Reset to real detected hardware         |
| `Esc`                 | Cancel and close                        |

Only edited fields override the current hardware. Pressing `Enter` without edits closes the popup and keeps any previous overrides. On unified-memory systems, VRAM follows simulated RAM only if total VRAM matched total RAM at startup and no VRAM override is active in the popup. Separate GPU memory limits set with `--memory` or `--memory-percent` stay in effect when you edit RAM alone.

When simulation is active, a `SIM` badge appears in the system bar and status bar. The entire model table reflects the simulated hardware until you reset.

**Cluster mode (`--cluster`):** Simulation operates on the cluster's aggregate specs. The VRAM field is per-GPU and applies uniformly to every GPU across all nodes; RAM and CPU cores are cluster-wide totals. Fit and tokens/second estimates do not model interconnect overhead between nodes, so simulated multi-node throughput is optimistic. Overriding RAM changes the available share from the cluster default of 85% to 90% of the simulated total.

### Advanced Configuration (`A`)

Press `A` to open the Advanced Configuration popup. This panel lets you tune the parameters behind TPS estimation, run mode penalties, and composite scoring — addressing [issue #449](https://github.com/AlexsJones/llmfit/issues/449) where tok/s was overestimated for certain models (e.g., Qwen3 30B).

All changes are applied immediately and the model table is recalculated. Close with `Esc` to accept or `Ctrl-R` to reset to defaults.

| Field              | Description                                                             | Default |
|--------------------|-------------------------------------------------------------------------|---------|
| **Efficiency**     | Global efficiency factor for bandwidth-based TPS. Accounts for overhead | `0.55`  |
| **GPU factor**     | Speed multiplier for pure GPU inference                                 | `1.0`   |
| **CPU Offload**    | Speed multiplier when weights spill to system RAM                       | `0.5`   |
| **MoE Offload**    | Speed multiplier for Mixture-of-Experts expert switching                | `0.8`   |
| **Tensor Par**     | Speed multiplier for tensor-parallel inference                          | `0.9`   |
| **CPU Only**       | Speed multiplier for CPU-only execution                                 | `0.3`   |
| **Context cap**    | Max context length used for memory estimation (leave blank for default) | `auto`  |

| Key                    | Action                                  |
|------------------------|-----------------------------------------|
| `Tab` / `j` / `k`      | Switch between fields                   |
| Type digits / `.`      | Edit the selected field                 |
| `Left` / `Right`       | Move cursor within the field            |
| `Backspace` / `Delete` | Remove characters                       |
| `Ctrl-U`               | Clear the current field                 |
| `Enter`                | Apply changes and recalculate all scores|
| `Esc` / `q`            | Close without applying                  |

### Download Manager (`D`)

Press `D` to open the Download Manager view. This full-screen view replaces the main model table and provides three sections:

- **Active Download** — shows the current download in progress with a progress bar, model name, and status message.
- **Config** — displays (and allows editing) the GGUF models directory. The configured path persists across sessions.
- **History** — a navigable list of past downloads (newest first) with model name, provider, status, and date. Failed downloads can be removed from history, and successful downloads can be deleted from the provider.

Use `Tab` / `Shift-Tab` to cycle focus between sections.

| Key                    | Action                                           |
|------------------------|--------------------------------------------------|
| `Tab` / `Shift-Tab`   | Cycle focus: Active → Config → History           |
| `j` / `k` or arrows   | Navigate the history list (when History focused)  |
| `x`                   | Delete selected model (prompts for confirmation)  |
| `y` / `n`             | Confirm or cancel deletion                        |
| `e`                   | Edit download directory (when Config focused)     |
| `Enter`               | Confirm directory edit                            |
| `Esc` / `D` / `q`    | Close and return to the model table               |

For failed downloads (e.g. 404 errors), `x` removes the entry from history. For successful downloads, it deletes the model from the provider (supported for Ollama and llama.cpp).

### Community Leaderboard (`b`)

Press `b` to open the Community Leaderboard view. Instead of relying solely on llmfit's theoretical speed estimates, this view shows **real-world performance data** from other users with the same hardware — measured tok/s, available timing, and peak VRAM usage.

![Community Leaderboard](../assets/benchmark.jpeg)

Results come primarily from the **llmfit community**: benchmarks contributed via [`bench --share`](benchmarking.md) are merged into the repo and embedded into each release, so they show up as `llmfit community` rows for anyone on identical hardware — alongside your own runs (`you (local)` / `you (shared)`). This data is supplemented with results from [localmaxxing.com](https://localmaxxing.com), a public benchmark database. When you open the view, llmfit auto-detects your hardware (GPU model, VRAM tier, Apple Silicon chip family, OS) and shows matching results.

Where numbers disagree, llmfit trusts: your own runs > llmfit community on identical hardware > localmaxxing medians > formula estimates.

| Column       | Description                                              |
|--------------|----------------------------------------------------------|
| **Model**    | HuggingFace model ID                                     |
| **Engine**   | Inference runtime used (llama.cpp, vLLM, Ollama, MLX...) |
| **Quant**    | Quantization format (Q4_K_M, Q8_0, etc.)                |
| **tok/s**    | Measured output token generation speed                   |
| **Total t/s**| Total throughput (prompt + generation)                   |
| **TTFT / prompt eval**   | Milliseconds. Current standard Ollama runs report server prompt eval. External sources may report client-observed TTFT. Historical measurement methods may be unknown. |
| **VRAM**     | Peak memory usage during inference                       |
| **Ctx**      | Context length used in the benchmark                     |
| **User**     | Submitter (verified users marked with `*`)               |

| Key                    | Action                                  |
|------------------------|-----------------------------------------|
| `j` / `k` or arrows   | Navigate results                        |
| `H`                    | Open hardware picker (browse any GPU)   |
| `r`                    | Refresh / re-fetch from API             |
| `b` / `q` / `Esc`     | Close and return to model table         |

Press `H` to open the hardware picker — a scrollable list of 27 popular GPUs and chips (RTX 5090 through CPU-only, plus Apple Silicon M1–M4 variants, AMD RX/MI series, and NVIDIA datacenter cards). Select one to instantly load benchmarks for that hardware, even if it's not what you're running on. Select "My Hardware (auto-detect)" to go back to your own system.

#### Benchmark this model

If the selected model is installed and its runtime provider is live when you press `b`, llmfit first offers to benchmark it — measuring tok/s and, for Ollama, prompt eval with three live inference runs, with an optional share-as-PR step. See the [step-by-step benchmarking guide](benchmarking.md) for the full journey with screenshots.

| Key | Action |
|-----|--------|
| `Enter` | Start the benchmark |
| `Space` / `s` | Toggle sharing results as a GitHub PR |
| `Esc` / `n` | Skip and go straight to the leaderboard |
| `Esc` (while running) | Continue the benchmark in the background |

#### localmaxxing API key (optional)

Community and local results need no account or authentication. The supplemental localmaxxing.com data works unauthenticated too; for full access to it, provide an API key:

```sh
# Via environment variable (recommended)
export LOCALMAXXING_API_KEY="bhk_your_key_here"
llmfit

# Or via CLI flag
llmfit --api-key "bhk_your_key_here"
```

| Variable | Description |
|---|---|
| `LOCALMAXXING_API_KEY` | Bearer token for localmaxxing.com API |

### Inference Bench (`I`)

Press `I` (uppercase) to open the Inference Bench view. This runs **live inference benchmarks against your locally running providers** — Ollama, vLLM, Ferrum, LM Studio, MLX, and llama-server — measuring time-to-first-token (TTFT), tokens per second (TPS), and total latency with real inference requests.

Unlike the Community Leaderboard (which shows crowd-sourced data from other users), Inference Bench measures your actual hardware with your actual models.

#### TUI usage

| Key | Action |
|-----|--------|
| `I` | Open inference bench (auto-detects provider and runs benchmarks) |
| `I` (again) | Rerun the included models from within the bench view (skipped models keep their results) |
| `c` | Run only the included models that have no result yet |
| `Space` | Skip the selected model in runs, or include it again |
| `x` | Forget the selected model when it is `not running`: its row, its result and its place in the routing matrix |
| `o` | When a search or filter narrows the main list, include only the installed models it shows and skip the others (the line above the key bar shows how many) |
| `j` / `k` or arrows | Navigate model results |
| `Enter` | Open detail view for selected model (during a run, the model in progress fills in test by test) |
| `r` | Switch to routing matrix view |
| `q` / `Esc` | Close bench view (during a run, `q` again stops it; finished models are kept) |

Results are cached to `~/.config/llmfit/bench-cache.json` after each model and loaded instantly on subsequent opens. Installing or removing models keeps the results of the models still installed. `I` and `c` look again at which models are served before they run. When some models have no result yet (a run was stopped, llmfit quit before it finished, or models were installed since), reopening the view shows the results so far and `c` runs the rest. A model re-pulled under the same name keeps its old numbers until `I` re-runs it. Ollama's cloud-hosted models are left out, since they don't run on your hardware. Models from providers other than Ollama show their provider, as in `qwen3 (lmstudio)`, so the same model served by two providers gets two rows. Those providers only report what they serve right now (for LM Studio, the loaded models), so a model you unload keeps its row and its result, marked `not running`, and still counts in the routing matrix: load your LM Studio models one at a time and press `c` after each to compare them. Press `x` on such a row to forget its result. The models you skip are saved in the same cache; a skipped model keeps the result it has, and one that is uninstalled leaves the list.

The detail view shows what the model answered to each test. Tests run since llmfit started show the whole response; the cache only keeps the first 150 characters of each one, so results loaded from it after a restart show a `Preview:` that ends with `…` until `I` re-runs the model.

#### CLI usage

```sh
# Auto-detect provider and benchmark
llmfit bench

# Benchmark all discovered models across all running providers
llmfit bench --all

# Benchmark a specific model via Ollama
llmfit bench --provider ollama llama3.2

# Override endpoint URL
llmfit bench --provider ollama --url http://my-server:11434 llama3.2

# Override vLLM endpoint
llmfit bench --provider vllm --url http://localhost:8000

# Benchmark Ferrum (uses FERRUM_HOST or http://localhost:8000)
llmfit bench --provider ferrum

# Benchmark the model loaded in LM Studio (uses LMSTUDIO_HOST or http://127.0.0.1:1234)
llmfit bench --provider lmstudio

# Output as JSON (for scripting)
llmfit bench --json

# Run quality benchmarks (role-based scoring for routing)
llmfit bench --quality

# Output routing matrix
llmfit bench --quality --routing
```

#### Environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API base URL |
| `VLLM_HOST` | unset | vLLM API base URL; takes precedence over `VLLM_PORT` |
| `VLLM_PORT` | `8000` | vLLM server port (used as `http://localhost:$VLLM_PORT`) |
| `FERRUM_HOST` | `http://localhost:8000` | Ferrum API base URL |
| `LMSTUDIO_HOST` | `http://127.0.0.1:1234` | LM Studio API base URL |
| `LMSTUDIO_API_KEY` | unset | Bearer token for LM Studio when "Require API Key" is on |

### Themes

Press `t` to cycle through 10 built-in color themes. Your selection is saved automatically to `~/.config/llmfit/theme` and restored on next launch.

| Theme                    | Description                                       |
|--------------------------|---------------------------------------------------|
| **Default**              | Original llmfit colors                            |
| **Dracula**              | Dark purple background with pastel accents        |
| **Solarized**            | Ethan Schoonover's Solarized Dark palette         |
| **Nord**                 | Arctic, cool blue-gray tones                      |
| **Monokai**              | Monokai Pro warm syntax colors                    |
| **Gruvbox**              | Retro groove palette with warm earth tones        |
| **Catppuccin Latte**     | 🌻 Light theme — harmonious pastel inversion      |
| **Catppuccin Frappé**    | 🪴 Low-contrast dark — muted, subdued aesthetic   |
| **Catppuccin Macchiato** | 🌺 Medium-contrast dark — gentle, soothing tones  |
| **Catppuccin Mocha**     | 🌿 Darkest variant — cozy with color-rich accents |

### Web dashboard

When you run `llmfit` in non-JSON mode, it automatically starts a background web dashboard on `0.0.0.0:8787`. Open it in any browser on the same network:

```
http://<your-machine-ip>:8787
```

Override the host or port with environment variables:

```sh
LLMFIT_DASHBOARD_HOST=0.0.0.0 LLMFIT_DASHBOARD_PORT=9000 llmfit
```

| Variable | Default | Description |
|---|---|---|
| `LLMFIT_DASHBOARD_HOST` | `0.0.0.0` | Interface to bind the dashboard server |
| `LLMFIT_DASHBOARD_PORT` | `8787` | Port to bind the dashboard server |

To disable the auto-started dashboard, pass `--no-dashboard`:

```sh
llmfit --no-dashboard
```
