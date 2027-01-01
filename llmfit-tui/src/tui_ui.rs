use ratatui::{
    Frame,
    layout::{Constraint, Direction, Flex, Layout, Margin, Position, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{
        Block, Borders, Cell, Clear, Paragraph, Row, Scrollbar, ScrollbarOrientation,
        ScrollbarState, Table, TableState, Wrap,
    },
};

use crate::download_history::DownloadResult;
use crate::theme::ThemeColors;
use crate::tui_app::{
    AdvConfigField, App, AvailabilityFilter, BenchOfferState, BenchViewMode, DL_DOCKER,
    DL_LLAMACPP, DL_LMSTUDIO, DL_OLLAMA, DL_VLLM, DownloadCapability, DownloadManagerFocus,
    DownloadProvider, FitFilter, InputMode, PlanField, SimulationField, matched_gguf_provider,
    provider_selected,
};
use llmfit_core::fit::{FitLevel, ModelFit, Tradeoff, rank_preset_score};
use llmfit_core::hardware::{SystemSpecs, is_running_in_wsl};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const DM_MODELS_DIR_LABEL: &str = "  Models dir:  ";

pub(crate) fn centered_popup(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(4));
    let height = height.min(area.height.saturating_sub(4));
    Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    )
}

/// Mouse bounds, list length and cursor, matching the existing popup layouts
pub(crate) fn selection_popup(
    app: &App,
    mode: InputMode,
    area: Rect,
) -> Option<(Rect, usize, usize)> {
    let (width, count, cursor) = match mode {
        InputMode::ProviderPopup => {
            let count = app.provider_filtered_indices().len();
            let width = app.providers.iter().map(|s| s.len()).max().unwrap_or(10) + 10;
            let height = (count.max(1) as u16).min(area.height.saturating_sub(6)) + 3;
            return Some((
                centered_popup(area, (width as u16).max(28), height),
                count,
                app.provider_cursor,
            ));
        }
        InputMode::UseCasePopup => (
            app.use_cases
                .iter()
                .map(|v| v.label().len())
                .max()
                .unwrap_or(10),
            app.use_cases.len(),
            app.use_case_cursor,
        ),
        InputMode::CapabilityPopup => (
            app.capabilities
                .iter()
                .map(|v| v.label().len())
                .max()
                .unwrap_or(10),
            app.capabilities.len(),
            app.capability_cursor,
        ),
        InputMode::QuantPopup => (
            app.quants.iter().map(|v| v.len()).max().unwrap_or(10),
            app.quants.len(),
            app.quant_cursor,
        ),
        InputMode::RunModePopup => (
            app.run_modes.iter().map(|v| v.len()).max().unwrap_or(10),
            app.run_modes.len(),
            app.run_mode_cursor,
        ),
        InputMode::ParamsBucketPopup => (
            app.params_buckets
                .iter()
                .map(|v| v.len())
                .max()
                .unwrap_or(10),
            app.params_buckets.len(),
            app.params_bucket_cursor,
        ),
        InputMode::LicensePopup => (
            app.licenses.iter().map(|v| v.len()).max().unwrap_or(10),
            app.licenses.len(),
            app.license_cursor,
        ),
        InputMode::RuntimePopup => (
            app.runtimes.iter().map(|v| v.len()).max().unwrap_or(10),
            app.runtimes.len(),
            app.runtime_cursor,
        ),
        _ => return None,
    };
    Some((
        centered_popup(area, width as u16 + 10, count as u16 + 2),
        count,
        cursor,
    ))
}

/// Shared geometry for drawing and event-driven viewport updates.
pub(crate) fn main_layout_with_header(area: Rect, header_height: u16) -> [Rect; 4] {
    Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_height), // system info bar, wrapped to the terminal width
            Constraint::Length(3),             // search + filters
            Constraint::Min(10),               // main table
            Constraint::Length(2),             // status bar (model name + keybindings)
        ])
        .areas(area)
}

/// The layout of a frame: the system header grows with the rows its wrapped content needs.
pub(crate) fn app_layout(app: &App, area: Rect) -> [Rect; 4] {
    // The cluster plan page is dense and has to keep its summary on short terminals, so it keeps the compact header.
    let wanted = if app.show_cluster_plan {
        4
    } else {
        system_bar_height(app, area.width)
    };
    // Keep room for the search row, the table and the footer on short terminals.
    let header_height = wanted.min(area.height.saturating_sub(5).max(4));
    main_layout_with_header(area, header_height)
}

/// Shared geometry for the inference-bench results table and detail pane.
pub(crate) fn bench_results_layout(area: Rect, show_detail: bool) -> (Rect, Option<Rect>) {
    let inner = Block::default().borders(Borders::ALL).inner(area);
    let progress_height = 1.min(inner.height);
    let remaining = Rect {
        x: inner.x,
        y: inner.y.saturating_add(progress_height),
        width: inner.width,
        height: inner.height.saturating_sub(progress_height),
    };
    if show_detail {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
            .split(remaining);
        (chunks[0], Some(chunks[1]))
    } else {
        (remaining, None)
    }
}

pub fn draw(frame: &mut Frame, app: &mut App) {
    let tc = app.theme.colors();

    // Fill background if theme specifies one
    if tc.bg != Color::Reset {
        let bg_block = Block::default().style(Style::default().bg(tc.bg));
        frame.render_widget(bg_block, frame.area());
    }

    let outer = app_layout(app, frame.area());

    draw_system_bar(frame, app, outer[0], &tc);

    // The Cluster Plan page has its own family input. The global search and
    // filter row would look editable there but isn't, so the page takes that
    // row's space as well.
    if app.show_cluster_plan {
        let page = Rect {
            x: outer[1].x,
            y: outer[1].y,
            width: outer[1].width,
            height: outer[1].height + outer[2].height,
        };
        draw_cluster_plan(frame, app, page, &tc);
    } else {
        draw_search_and_filters(frame, app, outer[1], &tc);
    }

    if app.show_cluster_plan {
        // Drawn above.
    } else if app.show_bench {
        draw_bench(frame, app, outer[2], &tc);
    } else if app.show_benchmarks {
        draw_benchmarks(frame, app, outer[2], &tc);
    } else if app.show_downloads {
        draw_downloads(frame, app, outer[2], &tc);
    } else if app.show_plan {
        draw_plan(frame, app, outer[2], &tc);
    } else if app.show_multi_compare {
        draw_multi_compare(frame, app, outer[2], &tc);
    } else if app.show_compare {
        draw_compare(frame, app, outer[2], &tc);
    } else if app.show_detail {
        draw_detail(frame, app, outer[2], &tc);
    } else {
        draw_table(frame, app, outer[2], &tc);
    }

    draw_status_bar(frame, app, outer[3], &tc);

    // Draw popup overlays on top if active
    if app.input_mode == InputMode::ProviderPopup {
        draw_provider_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::UseCasePopup {
        draw_use_case_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::CapabilityPopup {
        draw_capability_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::DownloadProviderPopup {
        draw_download_provider_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::QuantPopup {
        draw_quant_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::RunModePopup {
        draw_run_mode_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::ParamsBucketPopup {
        draw_params_bucket_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::LicensePopup {
        draw_license_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::RuntimePopup {
        draw_runtime_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::HelpPopup {
        draw_help_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::Simulation {
        draw_simulation_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::AdvancedConfig {
        draw_advanced_config_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::FilterPopup {
        draw_filter_popup(frame, app, &tc);
    } else if app.input_mode == InputMode::BenchOffer {
        draw_bench_offer_popup(frame, app, &tc);
    }
}

const SYSTEM_BAR_SEPARATOR: &str = "  │  ";
const MAX_SYSTEM_BAR_CONTENT_ROWS: usize = 6;

type SystemBarItem = (Vec<Span<'static>>, usize);

fn bar_item(spans: Vec<Span<'static>>, text: &str) -> SystemBarItem {
    (spans, UnicodeWidthStr::width(text))
}

/// The hardware and runtime-provider items of the system bar, each kept whole (label with its value).
fn system_bar_items(app: &App, tc: &ThemeColors) -> (Vec<SystemBarItem>, Vec<SystemBarItem>) {
    // Browsing another card's leaderboard: temporarily stand in for the real
    // GPU string so the bar can't be mistaken for the board being shown.
    // Session-only state — never persisted, so it always resets on restart.
    let gpu_info = if let Some(ref label) = app.bench_hw_label {
        format!("GPU: [SIMULATED] {}", label)
    } else if app.specs.gpus.is_empty() {
        format!("GPU: none ({})", app.specs.backend.label())
    } else {
        let primary = &app.specs.gpus[0];
        let backend = primary.backend.label();
        let primary_str = if primary.unified_memory {
            let shared = primary.vram_gb.unwrap_or(0.0);
            match app.specs.gpu_available_gb {
                Some(available) => format!(
                    "{} ({:.1} GB GPU-available / {:.1} GB shared, {})",
                    primary.name, available, shared, backend
                ),
                None => format!("{} ({:.1} GB shared, {})", primary.name, shared, backend),
            }
        } else {
            match primary.vram_gb {
                Some(vram) if vram > 0.0 => {
                    if primary.count > 1 {
                        let total_vram = vram * primary.count as f64;
                        format!(
                            "{} x{} ({:.1} GB each = {:.0} GB total, {})",
                            primary.name, primary.count, vram, total_vram, backend
                        )
                    } else {
                        format!("{} ({:.1} GB, {})", primary.name, vram, backend)
                    }
                }
                Some(_) => format!("{} (shared, {})", primary.name, backend),
                None => format!("{} ({})", primary.name, backend),
            }
        };
        let extra = app.specs.gpus.len() - 1;
        if extra > 0 {
            format!("GPU: {} +{} more", primary_str, extra)
        } else {
            format!("GPU: {}", primary_str)
        }
    };

    let ollama_info = if app.ollama_available {
        format!("Ollama: ✓ ({} installed)", app.installed.ollama_count)
    } else if app.ollama_binary_available {
        "Ollama: installed (not running)".to_string()
    } else {
        "Ollama: ✗".to_string()
    };
    let ollama_color = if app.ollama_available {
        tc.good
    } else if app.ollama_binary_available {
        tc.warning
    } else {
        tc.muted
    };

    let mlx_info = if app.mlx_available {
        format!("MLX: ✓ ({} installed)", app.installed.mlx.len())
    } else if !app.installed.mlx.is_empty() {
        format!("MLX: ({} cached)", app.installed.mlx.len())
    } else {
        "MLX: ✗".to_string()
    };
    let mlx_color = if app.mlx_available {
        tc.good
    } else if !app.installed.mlx.is_empty() {
        tc.warning
    } else {
        tc.muted
    };

    let llamacpp_info = if app.llamacpp_available {
        if app.llamacpp_detection_hint.is_empty() {
            format!("llama.cpp: ✓ ({} models)", app.installed.llamacpp_count)
        } else {
            format!("llama.cpp: ✓ ({})", app.llamacpp_detection_hint)
        }
    } else if !app.installed.llamacpp.is_empty() {
        format!("llama.cpp: ({} cached)", app.installed.llamacpp_count)
    } else {
        format!("llama.cpp: ✗ ({})", app.llamacpp_detection_hint)
    };
    let llamacpp_color = if app.llamacpp_available {
        tc.good
    } else if !app.installed.llamacpp.is_empty() {
        tc.warning
    } else {
        tc.muted
    };

    let docker_mr_info = if app.docker_mr_available {
        format!("Docker: ✓ ({} models)", app.installed.docker_mr_count)
    } else if app.docker_desktop_installed {
        "Docker: installed (not running)".to_string()
    } else {
        "Docker: ✗".to_string()
    };
    let docker_mr_color = if app.docker_mr_available {
        tc.good
    } else if app.docker_desktop_installed {
        tc.warning
    } else {
        tc.muted
    };

    let lmstudio_info = if app.lmstudio_available {
        format!("LM Studio: ✓ ({} models)", app.installed.lmstudio_count)
    } else if app.lmstudio_app_installed {
        "LM Studio: installed (server off)".to_string()
    } else {
        "LM Studio: ✗".to_string()
    };
    let lmstudio_color = if app.lmstudio_available {
        tc.good
    } else if app.lmstudio_app_installed {
        tc.warning
    } else {
        tc.muted
    };

    let vllm_info = if app.vllm_available {
        format!("vLLM: ✓ ({} models)", app.installed.vllm_count)
    } else {
        "vLLM: ✗".to_string()
    };
    let vllm_color = if app.vllm_available {
        tc.good
    } else {
        tc.muted
    };

    let ramalama_info = if app.ramalama_available {
        format!("RamaLama: ✓ ({} models)", app.installed.ramalama_count)
    } else {
        "RamaLama: ✗".to_string()
    };
    let ramalama_color = if app.ramalama_available {
        tc.good
    } else {
        tc.muted
    };

    let mut hardware = Vec::new();
    if app.sim_active {
        hardware.push(bar_item(
            vec![Span::styled(
                " SIM ",
                Style::default().fg(tc.bg).bg(tc.warning).bold(),
            )],
            " SIM ",
        ));
    }
    let cpu_value = format!(
        "{} ({} cores)",
        app.specs.cpu_name, app.specs.total_cpu_cores
    );
    let cpu_text = format!(" CPU: {}", cpu_value);
    hardware.push(bar_item(
        vec![
            Span::styled(" CPU: ", Style::default().fg(tc.muted)),
            Span::styled(cpu_value, Style::default().fg(tc.fg)),
        ],
        &cpu_text,
    ));
    let ram_value = format!(
        "{:.1} GB avail / {:.1} GB total{}",
        app.specs.available_ram_gb,
        app.specs.total_ram_gb,
        if is_running_in_wsl() { " (WSL)" } else { "" }
    );
    let ram_text = format!("RAM: {}", ram_value);
    hardware.push(bar_item(
        vec![
            Span::styled("RAM: ", Style::default().fg(tc.muted)),
            Span::styled(ram_value, Style::default().fg(tc.accent)),
        ],
        &ram_text,
    ));
    let gpu_style = if app.bench_hw_label.is_some() {
        Style::default().fg(tc.warning).bold()
    } else {
        Style::default().fg(tc.accent_secondary)
    };
    hardware.push(bar_item(
        vec![Span::styled(gpu_info.clone(), gpu_style)],
        &gpu_info,
    ));

    let mut providers = Vec::new();
    for (info, color) in [
        (ollama_info, ollama_color),
        (mlx_info, mlx_color),
        (llamacpp_info, llamacpp_color),
        (docker_mr_info, docker_mr_color),
        (lmstudio_info, lmstudio_color),
        (vllm_info, vllm_color),
        (ramalama_info, ramalama_color),
    ] {
        providers.push(bar_item(
            vec![Span::styled(info.clone(), Style::default().fg(color))],
            &info,
        ));
    }
    if app.backend_hidden_count > 0 {
        let hidden = format!(
            "{} model{} hidden (incompatible backend)",
            app.backend_hidden_count,
            if app.backend_hidden_count == 1 {
                ""
            } else {
                "s"
            }
        );
        providers.push(bar_item(
            vec![Span::styled(hidden.clone(), Style::default().fg(tc.muted))],
            &hidden,
        ));
    }
    (hardware, providers)
}

/// Packs items into rows of at most `width` columns, breaking only between items and never splitting one.
fn wrap_system_bar_items(
    items: &[SystemBarItem],
    width: usize,
    separator_style: Style,
    indent: Option<&Span<'static>>,
) -> Vec<Vec<Span<'static>>> {
    let sep_width = UnicodeWidthStr::width(SYSTEM_BAR_SEPARATOR);
    let indent_width = indent.map_or(0, |span| UnicodeWidthStr::width(span.content.as_ref()));
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut row: Vec<Span<'static>> = Vec::new();
    let mut row_width = 0usize;
    if let Some(span) = indent {
        row.push(span.clone());
        row_width = indent_width;
    }
    let mut items_in_row = 0usize;
    for (spans, item_width) in items {
        if items_in_row > 0 && row_width + sep_width + item_width > width {
            rows.push(std::mem::take(&mut row));
            row_width = 0;
            if let Some(span) = indent {
                row.push(span.clone());
                row_width = indent_width;
            }
            items_in_row = 0;
        }
        if items_in_row > 0 {
            row.push(Span::styled(SYSTEM_BAR_SEPARATOR, separator_style));
            row_width += sep_width;
        }
        row.extend(spans.iter().cloned());
        row_width += item_width;
        items_in_row += 1;
    }
    if items_in_row > 0 {
        rows.push(row);
    }
    rows
}

fn system_bar_lines(app: &App, tc: &ThemeColors, inner_width: usize) -> Vec<Line<'static>> {
    let (hardware, providers) = system_bar_items(app, tc);
    let separator_style = Style::default().fg(tc.muted);
    let mut lines: Vec<Line<'static>> = Vec::new();
    for row in wrap_system_bar_items(&hardware, inner_width, separator_style, None) {
        lines.push(Line::from(row));
    }
    let indent = Span::raw(" ");
    for row in wrap_system_bar_items(&providers, inner_width, separator_style, Some(&indent)) {
        lines.push(Line::from(row));
    }
    lines
}

fn system_bar_height(app: &App, width: u16) -> u16 {
    let tc = app.theme.colors();
    let inner_width = width.saturating_sub(2) as usize;
    let rows = system_bar_lines(app, &tc, inner_width)
        .len()
        .clamp(2, MAX_SYSTEM_BAR_CONTENT_ROWS);
    rows as u16 + 2
}

fn draw_system_bar(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let inner_width = area.width.saturating_sub(2) as usize;
    let mut lines = system_bar_lines(app, tc, inner_width);
    lines.truncate(area.height.saturating_sub(2) as usize);
    let text = Text::from(lines);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(" llmfit ")
        .title_style(Style::default().fg(tc.title).add_modifier(Modifier::BOLD));

    let paragraph = Paragraph::new(text).block(block);
    frame.render_widget(paragraph, area);
}

fn visible_search_query(query: &str, cursor_position: usize, width: usize) -> (String, u16) {
    if width == 0 {
        return (String::new(), 0);
    }

    let cursor_position = cursor_position.min(query.len());
    let cursor_position = floor_grapheme_boundary(query, cursor_position);
    let text_width = width.saturating_sub(1);

    if text_width == 0 {
        return (String::new(), 0);
    }

    if UnicodeWidthStr::width(query) <= text_width {
        return (
            query.to_string(),
            UnicodeWidthStr::width(&query[..cursor_position]).min(width.saturating_sub(1)) as u16,
        );
    }

    let graphemes: Vec<(usize, &str, usize)> = query
        .grapheme_indices(true)
        .map(|(idx, grapheme)| (idx, grapheme, UnicodeWidthStr::width(grapheme)))
        .collect();

    let cursor_grapheme = graphemes
        .iter()
        .take_while(|(idx, _, _)| *idx < cursor_position)
        .count();

    let mut start = cursor_grapheme;
    let mut cells_before_cursor = 0;
    while start > 0 {
        let previous_width = graphemes[start - 1].2;
        if cells_before_cursor + previous_width > text_width {
            break;
        }
        cells_before_cursor += previous_width;
        start -= 1;
    }

    let start_byte = graphemes.get(start).map_or(query.len(), |(idx, _, _)| *idx);
    let mut end = start;
    let mut visible_cells = 0;
    while let Some((_, _, grapheme_width)) = graphemes.get(end) {
        if visible_cells + grapheme_width > text_width {
            break;
        }
        visible_cells += grapheme_width;
        end += 1;
    }

    let end_byte = graphemes
        .get(end)
        .map(|(idx, _, _)| *idx)
        .unwrap_or_else(|| query.len());
    let visible = query[start_byte..end_byte].to_string();
    let cursor_offset = UnicodeWidthStr::width(&query[start_byte..cursor_position])
        .min(width.saturating_sub(1)) as u16;

    (visible, cursor_offset)
}

fn visible_dm_dir_input(input: &str, cursor: usize, inner_width: u16) -> (String, u16) {
    let label_width = UnicodeWidthStr::width(DM_MODELS_DIR_LABEL) as u16;
    let input_width = inner_width.saturating_sub(label_width) as usize;
    visible_search_query(input, cursor, input_width)
}

pub(crate) fn search_cursor_at(query: &str, cursor: usize, width: usize, column: usize) -> usize {
    let (visible, offset) = visible_search_query(query, cursor, width);
    let byte_at = |cell: usize| {
        let mut cells = 0;
        for (byte, grapheme) in visible.grapheme_indices(true) {
            cells += UnicodeWidthStr::width(grapheme);
            if cells > cell {
                return byte;
            }
        }
        visible.len()
    };
    let start = floor_grapheme_boundary(query, cursor).saturating_sub(byte_at(usize::from(offset)));
    start + byte_at(column)
}

fn floor_grapheme_boundary(value: &str, index: usize) -> usize {
    let mut index = index.min(value.len());
    while index > 0 && !value.is_char_boundary(index) {
        index -= 1;
    }
    if index == value.len() {
        return index;
    }

    for (start, grapheme) in value.grapheme_indices(true) {
        if start + grapheme.len() > index {
            return start;
        }
    }

    index
}

const SEARCH_HINT: &str = "Press / to search...";
const COMPACT_SEARCH_HINT: &str = "/ search";
const RANGE_ACTIVE_LABEL: &str = " F:on";
const ADVANCED_FILTER_TITLE: &str = "Filter[F]";
const FULL_FILTER_TITLES: [&str; 9] = [
    " Search ",
    " Providers (P) ",
    " Use Case (U) ",
    " Caps (C) ",
    " Sort [s] ",
    " Fit[f] Filter[F] ",
    " Avail [a] ",
    " TP [T] ",
    " Theme [t] ",
];
const COMPACT_FILTER_TITLES: [&str; 9] = [
    "Search",
    "Prov(P)",
    "Use Case(U)",
    "Caps(C)",
    "Sort[s]",
    "Fit[f] Filter[F]",
    "Avail[a]",
    "TP[T]",
    "Theme[t]",
];
const SHORT_FILTER_SPACE_HINT: &str = "Widen";
const FILTER_SPACE_HINTS: [&str; 4] = [
    "Not enough space for filters. Widen the terminal.",
    "Widen terminal for filters.",
    "Widen for filters",
    SHORT_FILTER_SPACE_HINT,
];

pub(crate) struct SearchAndFilterLayout {
    areas: [Rect; 9],
    titles: [&'static str; 9],
    advanced_filter: Rect,
    compact: bool,
    notice: Option<(Rect, &'static str)>,
}

impl SearchAndFilterLayout {
    fn search_boxed(&self) -> bool {
        let area = self.areas[0];
        area.height >= 3 && usize::from(area.width.saturating_sub(2)) >= self.titles[0].width()
    }

    pub(crate) fn search_input(&self) -> Rect {
        let area = self.areas[0];
        if self.search_boxed() {
            area.inner(Margin::new(1, 1))
        } else {
            Rect::new(
                area.x,
                area.y + area.height / 2,
                area.width,
                area.height.min(1),
            )
        }
    }

    pub(crate) fn key_at(&self, position: Position) -> Option<char> {
        if self.search_input().contains(position)
            || (self.search_boxed() && self.areas[0].contains(position))
        {
            return Some('/');
        }
        let index = self.areas[1..]
            .iter()
            .position(|area| area.contains(position))?;
        if self.advanced_filter.contains(position) {
            return Some('F');
        }
        Some(['P', 'U', 'C', 's', 'f', 'a', 'T', 't'][index])
    }

    fn search_only(area: Rect, search_minimum: u16, narrow: bool) -> Self {
        let mut areas = [Rect::default(); 9];
        areas[0] = area;
        let mut notice = None;
        if narrow && area.height > 0 {
            // Prefer room for the bordered search box. At smaller sizes keep
            // at least two input cells and a cursor cell next to the hint.
            let minimum = if area.width > search_minimum + SHORT_FILTER_SPACE_HINT.width() as u16 {
                search_minimum
            } else {
                3
            };
            if let Some((text, width)) = FILTER_SPACE_HINTS
                .into_iter()
                .map(|text| (text, text.width() as u16))
                .find(|&(_, width)| minimum + 1 + width <= area.width)
            {
                areas[0].width -= width + 1;
                let line = Rect::new(areas[0].right() + 1, area.y + area.height / 2, width, 1);
                notice = Some((line, text));
            }
        }
        Self {
            areas,
            titles: COMPACT_FILTER_TITLES,
            advanced_filter: Rect::default(),
            compact: true,
            notice,
        }
    }
}

pub(crate) fn search_and_filter_layout(app: &App, area: Rect) -> SearchAndFilterLayout {
    let cells = |text: &str| UnicodeWidthStr::width(text) as u16;
    let theme_width = cells(app.theme.label());
    let preferred_widths = [0, 18, 18, 16, 18, 20, 20, 14, (theme_width + 3).max(16)];
    let filter_width: u16 = preferred_widths[1..].iter().sum();
    let search_width = area.width.saturating_sub(filter_width);
    let full_search_width = cells(SEARCH_HINT) + 2;
    let compact = search_width < full_search_width;
    let mut titles = FULL_FILTER_TITLES;
    let mut widths = preferred_widths;
    if compact {
        // Allow the widest n/total count for each list, even when it displays All.
        let count_width = |total: usize| cells(&total.to_string()) * 2 + 1;
        let value_widths = [
            cells(COMPACT_SEARCH_HINT),
            count_width(app.providers.len()),
            count_width(app.use_cases.len()),
            count_width(app.capabilities.len()),
            cells(app.table_sort_label()) + cells(" ↑"),
            cells(app.fit_filter.label()) + cells(RANGE_ACTIVE_LABEL),
            cells(app.availability_filter.label()),
            cells(app.tp_filter.label()),
            theme_width,
        ];
        titles = COMPACT_FILTER_TITLES;
        widths = std::array::from_fn(|index| cells(titles[index]).max(value_widths[index]) + 2);
        let minimum: u16 = widths.iter().sum();
        if area.width < minimum || area.height < 3 {
            return SearchAndFilterLayout::search_only(area, widths[0], area.width < minimum);
        }
        let mut remaining = area.width - minimum;
        // Restore the unpadded full title wherever it fits before adding spare
        // columns to search or padding the filter boxes.
        for index in 1..titles.len() {
            let full = FULL_FILTER_TITLES[index].trim();
            let extra = (cells(full) + 2).saturating_sub(widths[index]);
            if extra <= remaining {
                titles[index] = full;
                widths[index] += extra;
                remaining -= extra;
            }
        }
        for (index, width) in widths.iter_mut().enumerate() {
            let preferred = if index == 0 {
                full_search_width
            } else {
                preferred_widths[index]
            };
            let extra = preferred.saturating_sub(*width).min(remaining);
            *width += extra;
            remaining -= extra;
        }
    } else {
        if area.height < 3 {
            return SearchAndFilterLayout::search_only(area, 0, false);
        }
        widths[0] = search_width;
    }

    let areas: [Rect; 9] = Layout::horizontal(widths.map(Constraint::Length)).areas(area);
    let fit = areas[5];
    let advanced_filter =
        titles[5]
            .split_once(ADVANCED_FILTER_TITLE)
            .map_or(Rect::default(), |(prefix, _)| {
                let x = fit.x.saturating_add(1 + cells(prefix));
                Rect::new(x, fit.y, fit.right().saturating_sub(x), 1)
            });
    SearchAndFilterLayout {
        areas,
        titles,
        advanced_filter,
        compact,
        notice: None,
    }
}

fn draw_search_and_filters(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let layout = search_and_filter_layout(app, area);
    let chunks = layout.areas;
    let titles = layout.titles;
    let padding = if layout.compact { "" } else { " " };

    // Search box — in the leaderboard view it shows the `/` benchmark search
    let bench_search = app.input_mode == InputMode::Benchmarks
        && (app.bench_search_active || !app.bench_search_query.is_empty());
    let search_style = if bench_search && app.bench_search_active {
        Style::default().fg(tc.accent_secondary)
    } else {
        match app.input_mode {
            InputMode::Search => Style::default().fg(tc.accent_secondary),
            InputMode::Normal
            | InputMode::Plan
            | InputMode::ProviderPopup
            | InputMode::UseCasePopup
            | InputMode::CapabilityPopup
            | InputMode::DownloadProviderPopup
            | InputMode::Visual
            | InputMode::Select
            | InputMode::QuantPopup
            | InputMode::RunModePopup
            | InputMode::ParamsBucketPopup
            | InputMode::LicensePopup
            | InputMode::RuntimePopup
            | InputMode::HelpPopup
            | InputMode::Simulation
            | InputMode::AdvancedConfig
            | InputMode::DownloadManager
            | InputMode::FilterPopup
            | InputMode::Benchmarks
            | InputMode::BenchOffer
            | InputMode::ClusterPlan => Style::default().fg(tc.muted),
        }
    };

    let (query, query_cursor) = if bench_search {
        (&app.bench_search_query, app.bench_search_query.len())
    } else {
        (&app.search_query, app.cursor_position)
    };
    let search_input = layout.search_input();
    let search_inner_width = usize::from(search_input.width);
    let (visible_query, cursor_offset) =
        visible_search_query(query, query_cursor, search_inner_width);

    let search_boxed = layout.search_boxed();
    let search_active =
        app.input_mode == InputMode::Search || (bench_search && app.bench_search_active);
    let search_text = if query.is_empty()
        && (app.input_mode == InputMode::Normal || (!search_boxed && !search_active))
    {
        Line::from(Span::styled(
            if search_inner_width >= SEARCH_HINT.width() {
                SEARCH_HINT
            } else if search_inner_width >= COMPACT_SEARCH_HINT.width() {
                COMPACT_SEARCH_HINT
            } else {
                "/"
            },
            Style::default().fg(tc.muted),
        ))
    } else {
        Line::from(Span::styled(visible_query, Style::default().fg(tc.fg)))
    };

    let search_block = Block::default()
        .borders(Borders::ALL)
        .border_style(search_style)
        .title(titles[0])
        .title_style(search_style);

    let search = Paragraph::new(search_text);
    if search_boxed {
        frame.render_widget(search.block(search_block), chunks[0]);
    } else {
        frame.render_widget(search, search_input);
    }

    if !search_input.is_empty() && search_active {
        frame.set_cursor_position((search_input.x + cursor_offset, search_input.y));
    }

    if chunks[1].is_empty() {
        if let Some((area, notice)) = layout.notice {
            frame.render_widget(
                Paragraph::new(notice).style(Style::default().fg(tc.muted)),
                area,
            );
        }
        return;
    }

    // Provider filter summary
    let active_count = app.selected_providers.iter().filter(|&&s| s).count();
    let total_count = app.providers.len();
    let provider_text = if active_count == total_count {
        "All".to_string()
    } else {
        format!("{}/{}", active_count, total_count)
    };
    let provider_color = if active_count == total_count {
        tc.good
    } else if active_count == 0 {
        tc.error
    } else {
        tc.warning
    };

    let provider_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[1])
        .title_style(Style::default().fg(tc.muted));

    let providers = Paragraph::new(Line::from(Span::styled(
        format!("{padding}{provider_text}"),
        Style::default().fg(provider_color),
    )))
    .block(provider_block);
    frame.render_widget(providers, chunks[1]);

    // Use-case filter summary
    let active_count = app.selected_use_cases.iter().filter(|&&s| s).count();
    let total_count = app.use_cases.len();
    let use_case_text = if active_count == total_count {
        "All".to_string()
    } else {
        format!("{}/{}", active_count, total_count)
    };
    let use_case_color = if active_count == total_count {
        tc.good
    } else if active_count == 0 {
        tc.error
    } else {
        tc.warning
    };

    let use_case_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[2])
        .title_style(Style::default().fg(tc.muted));

    let use_cases = Paragraph::new(Line::from(Span::styled(
        format!("{padding}{use_case_text}"),
        Style::default().fg(use_case_color),
    )))
    .block(use_case_block);
    frame.render_widget(use_cases, chunks[2]);

    // Capability filter summary
    let active_cap_count = app.selected_capabilities.iter().filter(|&&s| s).count();
    let total_cap_count = app.capabilities.len();
    let cap_text = if active_cap_count == total_cap_count {
        "All".to_string()
    } else {
        format!("{}/{}", active_cap_count, total_cap_count)
    };
    let cap_color = if active_cap_count == total_cap_count {
        tc.good
    } else if active_cap_count == 0 {
        tc.error
    } else {
        tc.warning
    };

    let cap_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[3])
        .title_style(Style::default().fg(tc.muted));

    let caps = Paragraph::new(Line::from(Span::styled(
        format!("{padding}{cap_text}"),
        Style::default().fg(cap_color),
    )))
    .block(cap_block);
    frame.render_widget(caps, chunks[3]);

    // Sort column
    let sort_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[4])
        .title_style(Style::default().fg(tc.muted));

    let sort_text = Paragraph::new(Line::from(Span::styled(
        format!(
            "{padding}{} {}",
            app.table_sort_label(),
            if app.table_sort_is_ascending() {
                "↑"
            } else {
                "↓"
            }
        ),
        Style::default().fg(tc.accent),
    )))
    .block(sort_block);
    frame.render_widget(sort_text, chunks[4]);

    // Fit + Filter indicator [f/F]
    let range_labels = app.advanced_range_labels();
    let has_range_filters = !range_labels.is_empty();

    let fit_color = if has_range_filters || app.fit_filter != FitFilter::All {
        match app.fit_filter {
            FitFilter::All => tc.accent,
            FitFilter::Runnable | FitFilter::Perfect | FitFilter::TurboQuantFit => tc.good,
            FitFilter::Good => tc.warning,
            FitFilter::Marginal => tc.fit_marginal,
            FitFilter::TooTight => tc.error,
            FitFilter::Tradeoffs => tc.accent,
        }
    } else {
        tc.fg
    };

    let fit_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[5])
        .title_style(Style::default().fg(tc.muted));

    // Fit level label, then any active range filters spelled out (e.g.
    // "≤2B") — a range from the F popup silently constrains every fit
    // category, so it must be readable at a glance.
    let mut fit_spans = vec![Span::styled(
        app.fit_filter.label(),
        Style::default().fg(fit_color),
    )];
    let range_style = Style::default().fg(tc.warning).bold();
    let fit_width = UnicodeWidthStr::width(app.fit_filter.label())
        + range_labels
            .iter()
            .map(|label| 1 + UnicodeWidthStr::width(label.as_str()))
            .sum::<usize>();
    if !range_labels.is_empty() && fit_width > usize::from(chunks[5].width.saturating_sub(2)) {
        fit_spans.push(Span::styled(RANGE_ACTIVE_LABEL, range_style));
    } else {
        fit_spans.extend(
            range_labels
                .iter()
                .map(|label| Span::styled(format!(" {label}"), range_style)),
        );
    }
    let fit_text = Paragraph::new(Line::from(fit_spans)).block(fit_block);
    frame.render_widget(fit_text, chunks[5]);

    // Availability filter
    let avail_style = match app.availability_filter {
        AvailabilityFilter::All => Style::default().fg(tc.fg),
        AvailabilityFilter::HasGguf => Style::default().fg(tc.info),
        AvailabilityFilter::Installed => Style::default().fg(tc.good),
        AvailabilityFilter::Starred => Style::default().fg(tc.accent),
    };

    let avail_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[6])
        .title_style(Style::default().fg(tc.muted));

    let avail_text = Paragraph::new(Line::from(Span::styled(
        app.availability_filter.label(),
        avail_style,
    )))
    .block(avail_block);
    frame.render_widget(avail_text, chunks[6]);

    // TP filter
    use crate::tui_app::TpFilter;
    let tp_style = match app.tp_filter {
        TpFilter::All => Style::default().fg(tc.fg),
        _ => Style::default().fg(tc.accent),
    };
    let tp_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[7])
        .title_style(Style::default().fg(tc.muted));
    let tp_text =
        Paragraph::new(Line::from(Span::styled(app.tp_filter.label(), tp_style))).block(tp_block);
    frame.render_widget(tp_text, chunks[7]);

    // Theme indicator
    let theme_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(titles[8])
        .title_style(Style::default().fg(tc.muted));

    let theme_text = Paragraph::new(Line::from(Span::styled(
        format!("{padding}{}", app.theme.label()),
        Style::default().fg(tc.info),
    )))
    .block(theme_block);
    frame.render_widget(theme_text, chunks[8]);
}

fn fit_color(level: FitLevel, tc: &ThemeColors) -> Color {
    match level {
        FitLevel::Perfect => tc.fit_perfect,
        FitLevel::Good => tc.fit_good,
        FitLevel::Marginal => tc.fit_marginal,
        FitLevel::TooTight => tc.fit_tight,
    }
}

fn fit_indicator(level: FitLevel) -> &'static str {
    match level {
        FitLevel::Perfect => "●",
        FitLevel::Good => "●",
        FitLevel::Marginal => "●",
        FitLevel::TooTight => "●",
    }
}

/// Build a compact animated download indicator for the "Inst" column.
fn pull_indicator(percent: Option<f64>, tick: u64) -> String {
    const SPINNER: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
    let spin = SPINNER[(tick as usize / 3) % SPINNER.len()];

    match percent {
        Some(pct) => {
            const BLOCKS: &[char] = &[' ', '░', '▒', '▓', '█'];
            let filled = pct / 100.0 * 3.0;
            let mut bar = String::with_capacity(5);
            bar.push(spin);
            for i in 0..3 {
                let level = (filled - i as f64).clamp(0.0, 1.0);
                let idx = (level * 4.0).round() as usize;
                bar.push(BLOCKS[idx]);
            }
            bar
        }
        None => format!(" {} ", spin),
    }
}

/// Inst-column glyph. Column width stays 5; a star replaces the leading space
/// so installed is `★✓` and not-installed is `★`. While a transfer is running
/// the download indicator stays visible; a star is prefixed when it fits.
fn inst_column_text(
    installed: bool,
    starred: bool,
    is_pulling: bool,
    pull_percent: Option<f64>,
    tick_count: u64,
    capability: DownloadCapability,
) -> String {
    if is_pulling {
        let indicator = pull_indicator(pull_percent, tick_count);
        if starred {
            return prefix_star_in_inst_column(&indicator);
        }
        return indicator;
    }
    if starred {
        return if installed {
            "★✓".to_string()
        } else {
            "★".to_string()
        };
    }
    if installed {
        " ✓".to_string()
    } else {
        match capability {
            DownloadCapability::Unknown => " …".to_string(),
            DownloadCapability::Known(flags) => {
                if flags == 0 {
                    " —".to_string()
                } else {
                    let mut s = String::new();
                    if flags & DL_OLLAMA != 0 {
                        s.push('O');
                    }
                    if flags & DL_LLAMACPP != 0 {
                        s.push('L');
                    }
                    if flags & DL_DOCKER != 0 {
                        s.push('D');
                    }
                    if flags & DL_LMSTUDIO != 0 {
                        s.push('S');
                    }
                    if flags & DL_VLLM != 0 {
                        s.push('V');
                    }
                    format!("{:>2}", s)
                }
            }
        }
    }
}

const INST_COL_WIDTH: usize = 5;

fn prefix_star_in_inst_column(indicator: &str) -> String {
    let mut out = String::from("★");
    let mut used = '★'.width().unwrap_or(1);
    for ch in indicator.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w > INST_COL_WIDTH {
            break;
        }
        out.push(ch);
        used += w;
    }
    out
}

fn truncate_with_ellipsis(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let head: String = chars.into_iter().take(max_chars - 1).collect();
    format!("{}…", head)
}

/// Display width of the Provider column in the model table.
const PROVIDER_COL_WIDTH: usize = 12;

/// Whether this GGUF source is one of the reasons the row is in the list: the
/// row came in through a publisher rather than its own provider, and this
/// source's publisher is selected. Several sources qualify at once when several
/// publishers are selected, so this asks per source instead of comparing
/// against the single first match.
fn gguf_source_attributed(
    matched_gguf: Option<&str>,
    src_provider: &str,
    providers: &[String],
    selected: &[bool],
) -> bool {
    matched_gguf.is_some() && provider_selected(src_provider, providers, selected)
}

/// The Provider cell: the model's own provider, plus a `*` when the row is only
/// in the list because one of its GGUF publishers is selected (issue #569).
///
/// Catalog provider names run up to 30 chars while the column is 12, so a
/// marked name is truncated to leave the marker its own column. Appending to
/// the raw name would let the terminal clip the `*` away on the very rows it
/// explains. Unmarked cells are returned untouched.
fn provider_cell(provider: &str, matched_gguf: Option<&str>, width: usize) -> String {
    match matched_gguf {
        None => provider.to_string(),
        Some(_) => format!(
            "{}{GGUF_MARKER}",
            truncate_with_ellipsis(provider, width.saturating_sub(1))
        ),
    }
}

/// Marks a row, and its source in the detail pane, that is in the list only
/// because one of its GGUF publishers is selected (issue #569). One symbol in
/// both places, so the list and the pane read as the same thing.
const GGUF_MARKER: char = '*';

/// Bottom title of the model table while a marked row is on screen: the list
/// view gives no other hint of what the marker means.
/// Marks a model no other visible model beats on quality, speed and memory.
const TRADEOFF_MARKER: &str = "\u{25c6}";

fn gguf_marker_legend() -> String {
    format!(" {GGUF_MARKER} in list via a GGUF publisher \u{b7} Enter: details ")
}

/// A GGUF source line in the detail pane, marked like the list row.
fn gguf_source_label(provider: &str, is_match: bool) -> String {
    let marker = if is_match { GGUF_MARKER } else { ' ' };
    format!("{marker} \u{1f4e6} {provider:<12}")
}

/// Detail pane "Best Quant" text. When the row is in the list through a GGUF
/// publisher but the fit is estimated for MLX, the quant is an MLX precision,
/// not a file that publisher ships. Say so instead of letting it read as one.
fn best_quant_text(
    best_quant: &str,
    runtime: llmfit_core::fit::InferenceRuntime,
    matched_gguf: Option<&str>,
) -> String {
    match matched_gguf {
        Some(publisher) if runtime == llmfit_core::fit::InferenceRuntime::Mlx => {
            format!(" {best_quant} (MLX estimate; {publisher} publishes GGUF for llama.cpp)")
        }
        _ => format!(" {best_quant} (for this hardware)"),
    }
}

fn marquee_text(text: &str, window_chars: usize, tick: u64) -> String {
    if window_chars == 0 {
        return String::new();
    }

    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= window_chars {
        return text.to_string();
    }

    let pad = [' ', ' ', ' '];
    let mut ring: Vec<char> = Vec::with_capacity(chars.len() * 2 + pad.len());
    ring.extend(chars.iter().copied());
    ring.extend(pad);
    ring.extend(chars.iter().copied());

    let cycle = chars.len() + pad.len();
    let start = ((tick / 4) as usize) % cycle; // animate every x ticks, adjust speed as needed, default is 4
    ring[start..start + window_chars].iter().collect()
}

fn model_col_text_width(area: Rect, widths: [Constraint; 14]) -> usize {
    let inner = Rect {
        x: 0,
        y: 0,
        width: area.width.saturating_sub(2), // account for table borders
        height: 1,
    };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints(widths)
        .split(inner);

    cols.get(2)
        .map(|r| r.width.saturating_sub(1) as usize)
        .unwrap_or(0)
}

static MODEL_TABLE_WIDTHS: [Constraint; 16] = [
    Constraint::Length(2),                         // indicator
    Constraint::Length(5),                         // installed / pull %
    Constraint::Min(20),                           // model name
    Constraint::Length(PROVIDER_COL_WIDTH as u16), // provider
    Constraint::Length(8),                         // params
    Constraint::Length(8),                         // score
    Constraint::Length(8),                         // tok/s
    Constraint::Length(10),                        // quant
    Constraint::Length(6),                         // disk
    Constraint::Length(7),                         // mode
    Constraint::Length(7),                         // mem %
    Constraint::Length(10),                        // ctx
    Constraint::Length(8),                         // date
    Constraint::Length(10),                        // fit
    Constraint::Min(10),                           // use case
    Constraint::Length(6),                         // HF downloads
];

/// Narrowest table that holds every column at its full width: the widths above,
/// one space between columns, the highlight symbol, and the borders.
const DOWNLOADS_MIN_TABLE_WIDTH: u16 = 156;

/// Column widths for a table this wide. Downloads is the last column and the
/// first to go when the terminal is too narrow for all of them.
fn model_table_widths(table_width: u16) -> &'static [Constraint] {
    if table_width < DOWNLOADS_MIN_TABLE_WIDTH {
        &MODEL_TABLE_WIDTHS[..MODEL_TABLE_WIDTHS.len() - 1]
    } else {
        &MODEL_TABLE_WIDTHS
    }
}

/// Match Table's border, highlight symbol, and default column spacing
pub(crate) fn model_table_columns(area: Rect) -> Vec<Rect> {
    let inner = area.inner(Margin::new(1, 1));
    let [_, columns] = Layout::horizontal([Constraint::Length(2), Constraint::Fill(0)])
        .areas(Rect::new(0, 0, inner.width, 1));
    // Table solves column constraints at the origin before translating them
    // Match that exactly, including rounding in narrow terminals
    Layout::horizontal(model_table_widths(area.width).iter().copied())
        .flex(Flex::Start)
        .spacing(1)
        .split(columns)
        .iter()
        .map(|column| Rect::new(inner.x + column.x, inner.y, column.width, 1))
        .collect()
}

/// Visible range for the model table's single-line rows. Keep the widget offset
/// in full-list coordinates while constructing only rows that fit on screen.
pub(crate) fn model_table_viewport(
    len: usize,
    selected: usize,
    offset: usize,
    capacity: usize,
    follow_selection: bool,
) -> std::ops::Range<usize> {
    if len == 0 {
        return 0..0;
    }
    if !follow_selection {
        let start = offset.min(len.saturating_sub(capacity.max(1)));
        return start..start.saturating_add(capacity).min(len);
    }
    let selected = selected.min(len - 1);
    let mut start = offset.min(len - 1).min(selected);
    if capacity == 0 {
        return start..start;
    }
    if selected - start >= capacity {
        start = selected + 1 - capacity;
    }
    start..start.saturating_add(capacity).min(len)
}

/// Short download count for the model table, e.g. `337`, `1.2K`, `34K`, `1.2M`.
fn compact_count(count: u64) -> String {
    let (value, unit) = match count {
        0..1_000 => return count.to_string(),
        1_000..999_500 => (count as f64 / 1e3, "K"),
        _ => (count as f64 / 1e6, "M"),
    };
    if value < 9.95 {
        format!("{value:.1}{unit}")
    } else {
        format!("{value:.0}{unit}")
    }
}

/// Full count with thousands separators, e.g. `1,234,567`.
fn grouped_count(count: u64) -> String {
    if count < 1_000 {
        count.to_string()
    } else {
        format!("{},{:03}", grouped_count(count / 1_000), count % 1_000)
    }
}

fn draw_table(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let rank_preset = app.sort_column.rank_preset();
    let mut header_names = [
        "", "Inst", "Model", "Provider", "Params", "Score", "tok/s*", "Quant", "Disk", "Mode",
        "Mem %", "Ctx", "Date", "Fit", "Use Case", "HF DLs",
    ];
    // Under a ranking preset the Score column shows the preset's mix.
    if rank_preset.is_some() {
        header_names[5] = "Mix";
    }
    let sort_col_idx = app.sorted_table_column();
    let in_select_mode = app.input_mode == InputMode::Select;
    let header_cells = header_names.iter().enumerate().map(|(i, h)| {
        if in_select_mode && app.select_column == i {
            Cell::from(format!("▸{}◂", h)).style(
                Style::default()
                    .fg(tc.fg)
                    .bg(tc.accent_secondary)
                    .add_modifier(Modifier::BOLD),
            )
        } else if sort_col_idx == i {
            let arrow = if app.table_sort_is_ascending() {
                "▲"
            } else {
                "▼"
            };
            Cell::from(format!("{}{}", h, arrow)).style(
                Style::default()
                    .fg(tc.accent_secondary)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Cell::from(*h).style(Style::default().fg(tc.accent).add_modifier(Modifier::BOLD))
        }
    });
    let header = Row::new(header_cells).height(1);

    let visual_range = app.visual_range();
    let widths = [
        Constraint::Length(2),  // indicator
        Constraint::Length(5),  // installed / pull %
        Constraint::Min(20),    // model name
        Constraint::Length(12), // provider
        Constraint::Length(8),  // params
        Constraint::Length(6),  // score
        Constraint::Length(6),  // tok/s
        Constraint::Length(10), // quant (AWQ-4bit, GPTQ-Int4, GPTQ-Int8)
        Constraint::Length(7),  // mode
        Constraint::Length(6),  // mem %
        Constraint::Length(10), // ctx ("262k→14k" when memory-constrained)
        Constraint::Length(8),  // date (YYYY-MM)
        Constraint::Length(10), // fit
        Constraint::Min(10),    // use case
    ];

    let model_col_chars = model_col_text_width(area, widths);

    // Two border lines and one header line leave the rest for model rows.
    let viewport = model_table_viewport(
        app.filtered_fits.len(),
        app.selected_row,
        app.table_state.offset(),
        usize::from(area.height.saturating_sub(3)),
        app.table_follow_selection,
    );
    let mut gguf_marked_on_screen = false;
    let mut tradeoff_on_screen = false;
    let rows: Vec<Row> = app.filtered_fits[viewport.clone()]
        .iter()
        .enumerate()
        .map(|(local_row, &idx)| {
            let row_idx = viewport.start + local_row;
            let fit = &app.all_fits[idx];
            let color = fit_color(fit.fit_level, tc);

            let mode_color = match fit.run_mode {
                llmfit_core::fit::RunMode::Gpu => tc.mode_gpu,
                llmfit_core::fit::RunMode::TensorParallel => tc.mode_gpu,
                llmfit_core::fit::RunMode::MoeOffload => tc.mode_moe,
                llmfit_core::fit::RunMode::CpuOffload => tc.mode_offload,
                llmfit_core::fit::RunMode::CpuOnly => tc.mode_cpu,
            };

            let shown_score = match rank_preset {
                Some(p) => rank_preset_score(fit, p),
                None => fit.score,
            };
            let on_front = app.tradeoffs.get(idx) == Some(&Tradeoff::Front);
            tradeoff_on_screen |= on_front;
            let score_color = if shown_score >= 70.0 {
                tc.score_high
            } else if shown_score >= 50.0 {
                tc.score_mid
            } else {
                tc.score_low
            };
            let score_cell = Line::from(vec![
                Span::styled(
                    if on_front { TRADEOFF_MARKER } else { " " },
                    Style::default().fg(tc.accent),
                ),
                Span::styled(
                    format!("{:>3.0}", shown_score),
                    Style::default().fg(score_color),
                ),
            ]);

            // Community-measured tok/s (marked ✓) takes priority over the
            // formula estimate when matching hardware data exists.
            let (tps_value, tps_measured) = match &fit.measured_tps {
                Some(m) => (m.tok_s, true),
                None => (fit.estimated_tps, false),
            };
            let mut tps_text = if !tps_measured && !fit.reports_speed() {
                // A cluster layout vLLM refuses has no speed.
                "-".to_string()
            } else if tps_value >= 100.0 {
                format!("{:.0}", tps_value)
            } else {
                format!("{:.1}", tps_value)
            };
            if tps_measured {
                tps_text.push('✓');
            }

            let is_pulling = app.pull_active.is_some()
                && app.pull_model_name.as_deref() == Some(&fit.model.name);
            let capability = app.download_capability_for(&fit.model.name);

            let installed_icon = inst_column_text(
                fit.installed,
                app.stars.contains(&fit.model.name),
                is_pulling,
                app.pull_percent,
                app.tick_count,
                capability,
            );
            let installed_color = if fit.installed {
                tc.good
            } else if is_pulling {
                tc.warning
            } else {
                match capability {
                    DownloadCapability::Unknown => tc.muted,
                    DownloadCapability::Known(0) => tc.muted,
                    DownloadCapability::Known(_) => tc.info,
                }
            };

            let in_visual_range = visual_range
                .as_ref()
                .map(|r| r.contains(&row_idx))
                .unwrap_or(false);
            let row_style = if is_pulling {
                Style::default().bg(Color::Rgb(50, 50, 0))
            } else if in_visual_range {
                Style::default().bg(Color::Rgb(40, 40, 80))
            } else {
                Style::default()
            };

            let marker = if app.compare_mark_model.as_deref() == Some(fit.model.name.as_str()) {
                format!("{}*", fit_indicator(fit.fit_level))
            } else {
                fit_indicator(fit.fit_level).to_string()
            };

            let model_text = if row_idx == app.selected_row {
                marquee_text(&fit.model.name, model_col_chars, app.tick_count)
            } else {
                truncate_with_ellipsis(&fit.model.name, model_col_chars)
            };

            // The row may be here because one of its GGUF publishers is
            // selected rather than its own provider — say so (issue #569).
            let matched_gguf =
                matched_gguf_provider(&fit.model, &app.providers, &app.selected_providers);
            gguf_marked_on_screen |= matched_gguf.is_some();

            Row::new(vec![
                Cell::from(marker).style(Style::default().fg(color)),
                Cell::from(installed_icon).style(Style::default().fg(installed_color)),
                Cell::from(model_text).style(Style::default().fg(tc.fg)),
                Cell::from(provider_cell(
                    &fit.model.provider,
                    matched_gguf,
                    PROVIDER_COL_WIDTH,
                ))
                .style(Style::default().fg(tc.muted)),
                Cell::from(fit.model.parameter_count.clone()).style(Style::default().fg(tc.fg)),
                Cell::from(score_cell),
                Cell::from(tps_text).style(Style::default().fg(tc.fg)),
                Cell::from(fit.best_quant.clone()).style(Style::default().fg(tc.muted)),
                Cell::from(format!(
                    "{:.1}G",
                    fit.model.estimate_disk_gb(&fit.best_quant)
                ))
                .style(Style::default().fg(tc.muted)),
                Cell::from(fit.run_mode_text().to_string()).style(Style::default().fg(mode_color)),
                Cell::from(format!("{:.0}%", fit.utilization_pct))
                    .style(Style::default().fg(color)),
                Cell::from(fit.context_display()).style(Style::default().fg(
                    if fit.context_severely_limited() {
                        tc.warning
                    } else {
                        tc.muted
                    },
                )),
                Cell::from(
                    fit.model
                        .release_date
                        .as_deref()
                        .and_then(|d| d.get(..7))
                        .unwrap_or("\u{2014}")
                        .to_string(),
                )
                .style(Style::default().fg(tc.muted)),
                Cell::from(fit.fit_text().to_string()).style(Style::default().fg(color)),
                Cell::from(fit.use_case.label().to_string()).style(Style::default().fg(tc.muted)),
                Cell::from(
                    fit.model
                        .hf_downloads
                        .map_or_else(|| "\u{2014}".to_string(), compact_count),
                )
                .style(Style::default().fg(tc.muted)),
            ])
            .style(row_style)
        })
        .collect();

    let count_text = format!(
        " Models ({}/{}) ",
        app.filtered_fits.len(),
        app.all_fits.len()
    );

    let mut table_block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(count_text)
        .title_style(Style::default().fg(tc.fg));
    if gguf_marked_on_screen {
        table_block = table_block.title_bottom(Line::styled(
            gguf_marker_legend(),
            Style::default().fg(tc.muted),
        ));
    }
    if tradeoff_on_screen {
        table_block = table_block.title_bottom(
            Line::styled(
                if app.fit_filter == FitFilter::Tradeoffs {
                    format!(
                        " {TRADEOFF_MARKER} best trade-off: unbeaten on quality, speed and memory "
                    )
                } else {
                    format!(" {TRADEOFF_MARKER} best trade-off \u{b7} f: show only these ")
                },
                Style::default().fg(tc.muted),
            )
            .right_aligned(),
        );
    }

    let table = Table::new(rows, model_table_widths(area.width).iter().copied())
        .header(header)
        .block(table_block)
        .row_highlight_style(
            Style::default()
                .bg(tc.highlight_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▶ ")
        .highlight_spacing(ratatui::widgets::HighlightSpacing::Always);

    // Widget selection is local to this frame. Persistent navigation state is
    // updated by tui_events, never by drawing the table.
    let mut visible_state = TableState::default();
    visible_state.select(
        viewport
            .contains(&app.selected_row)
            .then(|| app.selected_row - viewport.start),
    );
    frame.render_stateful_widget(table, area, &mut visible_state);

    // Empty-state hint when filters hide all models
    if app.filtered_fits.is_empty() && !app.all_fits.is_empty() {
        let ranges = app.advanced_range_labels();
        let hint = if app.availability_filter == AvailabilityFilter::Starred && app.stars.is_empty()
        {
            "No starred models. Press w to star the selected row.".to_string()
        } else if !ranges.is_empty() {
            format!(
                "No models match current filters — active filter: {}. Press F to adjust, / to check search.",
                ranges.join(", ")
            )
        } else if app.has_advanced_filters_active() {
            "No models match current filters. Press F to check advanced filters, / to check search."
                .to_string()
        } else {
            "No models match the selected fit level.".to_string()
        };
        let hint_paragraph = Paragraph::new(Line::from(Span::styled(
            hint,
            Style::default().fg(tc.muted),
        )))
        .alignment(ratatui::layout::Alignment::Center);
        // Render the hint a few rows below the header
        let hint_area = Rect {
            x: area.x + 2,
            y: area.y + 3,
            width: area.width.saturating_sub(4),
            height: 1,
        };
        frame.render_widget(hint_paragraph, hint_area);
    }

    // Scrollbar
    if app.filtered_fits.len() > (area.height as usize).saturating_sub(3) {
        let mut scrollbar_state =
            ScrollbarState::new(app.filtered_fits.len().saturating_sub(viewport.len()) + 1)
                .position(viewport.start)
                .viewport_content_length(viewport.len());
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(Some("↑"))
                .end_symbol(Some("↓")),
            area,
            &mut scrollbar_state,
        );
    }
}

fn draw_compare(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let Some((left, right)) = app.selected_compare_pair() else {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(" Compare ")
            .title_style(Style::default().fg(tc.title).add_modifier(Modifier::BOLD));
        let body = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                "  Compare requires two different models.",
                Style::default().fg(tc.warning),
            )),
            Line::from(""),
            Line::from(Span::styled(
                "  1) Move to a model and press m (mark).",
                Style::default().fg(tc.muted),
            )),
            Line::from(Span::styled(
                "  2) Move to another model and press c (compare).",
                Style::default().fg(tc.muted),
            )),
            Line::from(Span::styled(
                "  3) Press c again to return.",
                Style::default().fg(tc.muted),
            )),
        ])
        .block(block);
        frame.render_widget(body, area);
        return;
    };

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(10)])
        .split(area);
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(sections[1]);

    let title = Paragraph::new(Line::from(vec![
        Span::styled(" Compare ", Style::default().fg(tc.accent).bold()),
        Span::styled(
            format!("{}  vs  {}", left.model.name, right.model.name),
            Style::default().fg(tc.fg),
        ),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border)),
    );
    frame.render_widget(title, sections[0]);

    let score_delta = right.score - left.score;
    // No speed delta against a refused cluster layout (it has no speed).
    let tps_delta = if left.reports_speed() && right.reports_speed() {
        right.estimated_tps - left.estimated_tps
    } else {
        0.0
    };
    let mem_delta = right.utilization_pct - left.utilization_pct;
    let params_delta = right.model.params_b() - left.model.params_b();
    let ctx_delta = right.model.context_length as i64 - left.model.context_length as i64;

    let score_hint = if score_delta > 0.05 {
        " ↑"
    } else if score_delta < -0.05 {
        " ↓"
    } else {
        " ="
    };
    let tps_hint = if tps_delta > 0.05 {
        " ↑"
    } else if tps_delta < -0.05 {
        " ↓"
    } else {
        " ="
    };
    let mem_hint = if mem_delta > 0.05 {
        " ↑"
    } else if mem_delta < -0.05 {
        " ↓"
    } else {
        " ="
    };
    let params_hint = if params_delta > 0.01 {
        " ↑"
    } else if params_delta < -0.01 {
        " ↓"
    } else {
        " ="
    };
    let ctx_hint = if ctx_delta > 0 {
        " ↑"
    } else if ctx_delta < 0 {
        " ↓"
    } else {
        " ="
    };

    let score_style = Style::default().fg(if score_delta >= 0.0 {
        tc.good
    } else {
        tc.warning
    });
    let tps_style = Style::default().fg(if tps_delta >= 0.0 {
        tc.good
    } else {
        tc.warning
    });
    let mem_style = Style::default().fg(if mem_delta <= 0.0 {
        tc.good
    } else {
        tc.warning
    });
    let params_style = Style::default().fg(if params_delta >= 0.0 {
        tc.good
    } else {
        tc.warning
    });
    let ctx_style = Style::default().fg(if ctx_delta >= 0 { tc.good } else { tc.warning });

    let legend = Paragraph::new(Line::from(Span::styled(
        "  Delta hints: ↑ value increased, ↓ value decreased (for Mem%, lower is better)",
        Style::default().fg(tc.muted),
    )));
    frame.render_widget(legend, sections[0]);

    let left_metrics = CompareMetrics {
        score: format!("{:.1}", left.score),
        score_style: Style::default().fg(tc.score_high),
        tps: if left.reports_speed() {
            format!("{:.1}", left.estimated_tps)
        } else {
            "-".to_string()
        },
        tps_style: Style::default().fg(tc.fg),
        mem: format!("{:.1}%", left.utilization_pct),
        mem_style: Style::default().fg(fit_color(left.fit_level, tc)),
        params: left.model.parameter_count.clone(),
        params_style: Style::default().fg(tc.fg),
        context: format!(" {} tokens", left.model.context_length),
        context_style: Style::default().fg(tc.fg),
    };

    let right_metrics = CompareMetrics {
        score: format!("{:.1} ({:+.1}){}", right.score, score_delta, score_hint),
        score_style,
        // A refused cluster layout has no speed, so no value or delta.
        tps: if !right.reports_speed() {
            "-".to_string()
        } else if !left.reports_speed() {
            format!("{:.1}", right.estimated_tps)
        } else {
            format!("{:.1} ({:+.1}){}", right.estimated_tps, tps_delta, tps_hint)
        },
        tps_style,
        mem: format!(
            "{:.1}% ({:+.1}%){}",
            right.utilization_pct, mem_delta, mem_hint
        ),
        mem_style,
        params: format!(
            "{} ({:+.2}B){}",
            right.model.parameter_count, params_delta, params_hint
        ),
        params_style,
        context: format!(
            " {} tokens ({:+}){}",
            right.model.context_length, ctx_delta, ctx_hint
        ),
        context_style: ctx_style,
    };

    render_compare_panel(
        frame,
        cols[0],
        tc,
        " Marked (baseline) ",
        left,
        &left_metrics,
    );
    render_compare_panel(
        frame,
        cols[1],
        tc,
        " Selected (delta vs baseline) ",
        right,
        &right_metrics,
    );
}

struct CompareMetrics {
    score: String,
    score_style: Style,
    tps: String,
    tps_style: Style,
    mem: String,
    mem_style: Style,
    params: String,
    params_style: Style,
    context: String,
    context_style: Style,
}

fn compare_badges(fit: &ModelFit) -> String {
    let mut tags = Vec::new();
    if fit.model.is_moe {
        tags.push("MoE");
    }
    if fit.run_mode == llmfit_core::fit::RunMode::MoeOffload {
        tags.push("Offload");
    }
    if !fit.notes.is_empty() {
        tags.push("Notes");
    }
    if tags.is_empty() {
        "-".to_string()
    } else {
        tags.join(", ")
    }
}

fn render_compare_panel(
    frame: &mut Frame,
    area: Rect,
    tc: &ThemeColors,
    title: &str,
    fit: &ModelFit,
    metrics: &CompareMetrics,
) {
    let lines = vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("  Model: ", Style::default().fg(tc.muted)),
            Span::styled(fit.model.name.clone(), Style::default().fg(tc.fg).bold()),
        ]),
        Line::from(vec![
            Span::styled("  Provider:", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {}", fit.model.provider),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Use:    ", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {}", fit.use_case.label()),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Released:", Style::default().fg(tc.muted)),
            Span::styled(
                format!(
                    " {}",
                    fit.model.release_date.as_deref().unwrap_or("Unknown")
                ),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  License:", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {}", fit.model.license.as_deref().unwrap_or("Unknown")),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Score: ", Style::default().fg(tc.muted)),
            Span::styled(metrics.score.clone(), metrics.score_style),
        ]),
        Line::from(vec![
            Span::styled("  Fit:   ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} {}", fit_indicator(fit.fit_level), fit.fit_text()),
                Style::default().fg(fit_color(fit.fit_level, tc)),
            ),
        ]),
        Line::from(vec![
            Span::styled("  tok/s: ", Style::default().fg(tc.muted)),
            Span::styled(metrics.tps.clone(), metrics.tps_style),
        ]),
        Line::from(vec![
            Span::styled("  Mem%:  ", Style::default().fg(tc.muted)),
            Span::styled(metrics.mem.clone(), metrics.mem_style),
        ]),
        Line::from(vec![
            Span::styled("  Disk:  ", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {:.1} GB", fit.model.estimate_disk_gb(&fit.best_quant)),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Runtime:", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {}", fit.runtime_text()),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Mode:   ", Style::default().fg(tc.muted)),
            Span::styled(fit.run_mode_text(), Style::default().fg(tc.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Params: ", Style::default().fg(tc.muted)),
            Span::styled(metrics.params.clone(), metrics.params_style),
        ]),
        Line::from(vec![
            Span::styled("  Context:", Style::default().fg(tc.muted)),
            Span::styled(metrics.context.clone(), metrics.context_style),
        ]),
        Line::from(vec![
            Span::styled("  Quant:  ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} (default {})", fit.best_quant, fit.model.quantization),
                Style::default().fg(tc.good),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Badges: ", Style::default().fg(tc.muted)),
            Span::styled(compare_badges(fit), Style::default().fg(tc.info)),
        ]),
    ];

    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(tc.border))
                .title(title)
                .title_style(Style::default().fg(tc.accent_secondary)),
        ),
        area,
    );
}

/// The highest score among compared models that can run, or `None` when
/// every one is Too Tight (including cluster layouts vLLM refuses).
fn best_runnable_score(models: &[&ModelFit]) -> Option<f64> {
    models
        .iter()
        .filter(|m| m.fit_level != FitLevel::TooTight)
        .map(|m| m.score)
        .reduce(f64::max)
}

fn draw_multi_compare(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    if app.compare_models.is_empty() {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(" Compare ")
            .title_style(Style::default().fg(tc.title).add_modifier(Modifier::BOLD));
        let body = Paragraph::new("  No models selected for comparison.").block(block);
        frame.render_widget(body, area);
        return;
    }

    let models: Vec<&ModelFit> = app
        .compare_models
        .iter()
        .filter_map(|&idx| app.all_fits.get(idx))
        .collect();

    if models.len() < 2 {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(" Compare ")
            .title_style(Style::default().fg(tc.title).add_modifier(Modifier::BOLD));
        let body = Paragraph::new("  Need at least 2 models to compare.").block(block);
        frame.render_widget(body, area);
        return;
    }

    // Attribute rows: label, value extractor, color logic
    struct AttrRow {
        label: &'static str,
        values: Vec<String>,
        styles: Vec<Style>,
    }

    let label_width: u16 = 12;
    // How many model columns can we fit?
    let available_width = area.width.saturating_sub(label_width + 3); // borders + label col
    let col_width: u16 = 20;
    let max_visible = (available_width / col_width).max(1) as usize;
    let scroll = app
        .compare_scroll
        .min(models.len().saturating_sub(max_visible));
    let visible_models: Vec<&ModelFit> = models
        .iter()
        .skip(scroll)
        .take(max_visible)
        .copied()
        .collect();
    let n = visible_models.len();

    // Find best/worst for highlighting
    // Only a model that runs can be the best: a Too Tight or refused
    // layout keeps its score but is never highlighted as the winner.
    let best_score = best_runnable_score(&models);
    let best_tps = models
        .iter()
        .filter(|m| m.reports_speed())
        .map(|m| m.estimated_tps)
        .fold(f64::MIN, f64::max);
    let best_mem = models
        .iter()
        .map(|m| m.utilization_pct)
        .fold(f64::MAX, f64::min); // lower is better
    let best_ctx = models
        .iter()
        .map(|m| m.model.context_length)
        .max()
        .unwrap_or(0);

    let mut rows: Vec<AttrRow> = Vec::new();

    // Model name
    rows.push(AttrRow {
        label: "Model",
        values: visible_models
            .iter()
            .map(|m| truncate_str(&m.model.name, col_width as usize - 1))
            .collect(),
        styles: vec![Style::default().fg(tc.fg).add_modifier(Modifier::BOLD); n],
    });

    // Provider
    rows.push(AttrRow {
        label: "Provider",
        values: visible_models
            .iter()
            .map(|m| m.model.provider.clone())
            .collect(),
        styles: vec![Style::default().fg(tc.muted); n],
    });

    // Score
    rows.push(AttrRow {
        label: "Score",
        values: visible_models
            .iter()
            .map(|m| format!("{:.1}", m.score))
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| {
                if best_score.is_some_and(|best| {
                    m.fit_level != FitLevel::TooTight && (m.score - best).abs() < 0.1
                }) {
                    Style::default().fg(tc.good).add_modifier(Modifier::BOLD)
                } else if m.score >= 70.0 {
                    Style::default().fg(tc.score_high)
                } else if m.score >= 50.0 {
                    Style::default().fg(tc.score_mid)
                } else {
                    Style::default().fg(tc.score_low)
                }
            })
            .collect(),
    });

    // tok/s
    rows.push(AttrRow {
        label: "tok/s",
        values: visible_models
            .iter()
            .map(|m| {
                if m.reports_speed() {
                    format!("{:.1}", m.estimated_tps)
                } else {
                    "-".to_string()
                }
            })
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| {
                if m.reports_speed() && (m.estimated_tps - best_tps).abs() < 0.1 {
                    Style::default().fg(tc.good).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(tc.fg)
                }
            })
            .collect(),
    });

    // Fit
    rows.push(AttrRow {
        label: "Fit",
        values: visible_models
            .iter()
            .map(|m| format!("{} {}", fit_indicator(m.fit_level), m.fit_text()))
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| Style::default().fg(fit_color(m.fit_level, tc)))
            .collect(),
    });

    // Mem %
    rows.push(AttrRow {
        label: "Mem %",
        values: visible_models
            .iter()
            .map(|m| format!("{:.1}%", m.utilization_pct))
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| {
                if (m.utilization_pct - best_mem).abs() < 0.1 {
                    Style::default().fg(tc.good).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(fit_color(m.fit_level, tc))
                }
            })
            .collect(),
    });

    // Disk
    rows.push(AttrRow {
        label: "Disk",
        values: visible_models
            .iter()
            .map(|m| format!("{:.1} GB", m.model.estimate_disk_gb(&m.best_quant)))
            .collect(),
        styles: vec![Style::default().fg(tc.muted); n],
    });

    // Params
    rows.push(AttrRow {
        label: "Params",
        values: visible_models
            .iter()
            .map(|m| m.model.parameter_count.clone())
            .collect(),
        styles: vec![Style::default().fg(tc.fg); n],
    });

    // Mode
    rows.push(AttrRow {
        label: "Mode",
        values: visible_models
            .iter()
            .map(|m| m.run_mode_text().to_string())
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| {
                let c = match m.run_mode {
                    llmfit_core::fit::RunMode::Gpu => tc.mode_gpu,
                    llmfit_core::fit::RunMode::TensorParallel => tc.mode_gpu,
                    llmfit_core::fit::RunMode::MoeOffload => tc.mode_moe,
                    llmfit_core::fit::RunMode::CpuOffload => tc.mode_offload,
                    llmfit_core::fit::RunMode::CpuOnly => tc.mode_cpu,
                };
                Style::default().fg(c)
            })
            .collect(),
    });

    // Context
    rows.push(AttrRow {
        label: "Context",
        values: visible_models
            .iter()
            .map(|m| format!("{}k", m.model.context_length / 1000))
            .collect(),
        styles: visible_models
            .iter()
            .map(|m| {
                if m.model.context_length == best_ctx {
                    Style::default().fg(tc.good).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(tc.muted)
                }
            })
            .collect(),
    });

    // Quant
    rows.push(AttrRow {
        label: "Quant",
        values: visible_models
            .iter()
            .map(|m| m.best_quant.clone())
            .collect(),
        styles: vec![Style::default().fg(tc.muted); n],
    });

    // Use Case
    rows.push(AttrRow {
        label: "Use Case",
        values: visible_models
            .iter()
            .map(|m| m.use_case.label().to_string())
            .collect(),
        styles: vec![Style::default().fg(tc.muted); n],
    });

    // License
    rows.push(AttrRow {
        label: "License",
        values: visible_models
            .iter()
            .map(|m| m.model.license.as_deref().unwrap_or("Unknown").to_string())
            .collect(),
        styles: vec![Style::default().fg(tc.muted); n],
    });

    // Runtime
    rows.push(AttrRow {
        label: "Runtime",
        values: visible_models
            .iter()
            .map(|m| m.runtime_text().to_string())
            .collect(),
        styles: vec![Style::default().fg(tc.fg); n],
    });

    // Build the table
    let mut header_cells = vec![Cell::from("").style(Style::default().fg(tc.accent).bold())];
    for (i, m) in visible_models.iter().enumerate() {
        let name = truncate_str(&m.model.name, col_width as usize - 1);
        let style = if i == 0 && scroll == 0 {
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(tc.accent).add_modifier(Modifier::BOLD)
        };
        header_cells.push(Cell::from(name).style(style));
    }
    let header = Row::new(header_cells).height(1);

    let table_rows: Vec<Row> = rows
        .iter()
        .enumerate()
        .map(|(row_idx, attr)| {
            let mut cells =
                vec![Cell::from(attr.label).style(Style::default().fg(tc.muted).bold())];
            for (col_idx, (val, style)) in attr.values.iter().zip(attr.styles.iter()).enumerate() {
                let _ = col_idx;
                cells.push(Cell::from(val.as_str()).style(*style));
            }
            let bg = if row_idx % 2 == 0 {
                Style::default()
            } else {
                Style::default().bg(Color::Rgb(25, 25, 35))
            };
            Row::new(cells).style(bg)
        })
        .collect();

    let mut widths = vec![Constraint::Length(label_width)];
    for _ in 0..n {
        widths.push(Constraint::Length(col_width));
    }

    let scroll_info = if models.len() > max_visible {
        format!(" Compare ({}/{})  ←/→ scroll ", models.len(), models.len())
    } else {
        format!(" Compare ({} models) ", models.len())
    };

    let table = Table::new(table_rows, widths).header(header).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(scroll_info)
            .title_style(
                Style::default()
                    .fg(tc.accent_secondary)
                    .add_modifier(Modifier::BOLD),
            ),
    );

    frame.render_widget(table, area);
}

/// Returns at most `max_len` characters of `s`, appending `~` if truncated.
/// Uses char-aware slicing to avoid panics on multi-byte UTF-8 characters
/// (e.g. CJK ideographs, emoji) that appear in HuggingFace model names.
fn truncate_str(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_len.saturating_sub(1)).collect();
        format!("{head}~")
    }
}

/// Prompt-processing rows for the detail pane, as `(label, value)` pairs with
/// the label already padded to the pane's 15-column gutter.
///
/// The CLI prints this as one 78-column sentence (`display.rs`), but the detail
/// pane is only 55% of the terminal — 42 columns at 80, of which the gutter
/// takes 15. One fact per row keeps every value inside that budget and matches
/// the rest of the pane (issue #974).
///
/// Both figures come from `gpu_compute_tflops_fp16` together, so a missing half
/// means the pair is unknown. That collapses to a single "not estimated" row
/// rather than a zero, which would read as "immeasurably slow" (issue #969).
fn prefill_detail_rows(
    prefill_tps: Option<f64>,
    ttft_ms: Option<f64>,
) -> Vec<(&'static str, String)> {
    match (prefill_tps, ttft_ms) {
        (Some(prefill), Some(ttft)) => vec![
            ("  Prefill:     ", format!("~{prefill:.0} tok/s")),
            ("  TTFT:        ", format!("~{ttft:.0} ms")),
        ],
        _ => vec![("  Prefill:     ", "not estimated".to_string())],
    }
}

fn detail_metadata_lines<'a>(app: &'a App, fit: &'a ModelFit, tc: &ThemeColors) -> Vec<Line<'a>> {
    vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("  Model:       ", Style::default().fg(tc.muted)),
            Span::styled(&fit.model.name, Style::default().fg(tc.fg).bold()),
        ]),
        Line::from(vec![
            Span::styled("  Provider:    ", Style::default().fg(tc.muted)),
            Span::styled(&fit.model.provider, Style::default().fg(tc.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Parameters:  ", Style::default().fg(tc.muted)),
            Span::styled(&fit.model.parameter_count, Style::default().fg(tc.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Quantization:", Style::default().fg(tc.muted)),
            Span::styled(
                format!(" {}", fit.model.quantization),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Best Quant:  ", Style::default().fg(tc.muted)),
            Span::styled(
                best_quant_text(
                    &fit.best_quant,
                    fit.runtime,
                    matched_gguf_provider(&fit.model, &app.providers, &app.selected_providers),
                ),
                Style::default().fg(tc.good),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Context:     ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} tokens", fit.model.context_length),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Use Case:    ", Style::default().fg(tc.muted)),
            Span::styled(&fit.model.use_case, Style::default().fg(tc.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Category:    ", Style::default().fg(tc.muted)),
            Span::styled(fit.use_case.label(), Style::default().fg(tc.accent)),
        ]),
        Line::from(vec![
            Span::styled("  Capabilities:", Style::default().fg(tc.muted)),
            Span::styled(
                if fit.model.capabilities.is_empty() {
                    " None".to_string()
                } else {
                    format!(
                        " {}",
                        fit.model
                            .capabilities
                            .iter()
                            .map(|c| c.label())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                },
                Style::default().fg(tc.info),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Released:    ", Style::default().fg(tc.muted)),
            Span::styled(
                fit.model.release_date.as_deref().unwrap_or("Unknown"),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  License:     ", Style::default().fg(tc.muted)),
            Span::styled(
                fit.model.license.as_deref().unwrap_or("Unknown"),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Downloads:   ", Style::default().fg(tc.muted)),
            Span::styled(
                fit.model.hf_downloads.map_or_else(
                    || "\u{2014}".to_string(),
                    |count| format!("{} (last 30 days)", grouped_count(count)),
                ),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Runtime:     ", Style::default().fg(tc.muted)),
            Span::styled(
                fit.runtime_text(),
                Style::default().fg(match fit.runtime {
                    llmfit_core::fit::InferenceRuntime::Mlx => tc.accent,
                    llmfit_core::fit::InferenceRuntime::Vllm => tc.accent_secondary,
                    _ => tc.fg,
                }),
            ),
            Span::styled(
                if fit.reports_speed() {
                    format!(" (baseline est. ~{:.1} tok/s)", fit.estimated_tps)
                } else {
                    String::new()
                },
                Style::default().fg(tc.muted),
            ),
        ]),
        Line::from({
            let mut spans = vec![Span::styled(
                "  Installed:   ",
                Style::default().fg(tc.muted),
            )];
            let installed_providers = app.installed.installed_providers(&fit.model);
            let any_available = app.ollama_available
                || app.mlx_available
                || app.llamacpp_available
                || app.docker_mr_available
                || app.lmstudio_available
                || app.vllm_available;

            if !installed_providers.is_empty() {
                let label = installed_providers
                    .iter()
                    .map(|p| format!("✓ {p}"))
                    .collect::<Vec<_>>()
                    .join("  ");
                spans.push(Span::styled(label, Style::default().fg(tc.good).bold()));
            } else if any_available {
                spans.push(Span::styled("✗ No  ", Style::default().fg(tc.muted)));
                spans.push(Span::styled(
                    "(press d to pull)",
                    Style::default().fg(tc.accent).underlined(),
                ));
            } else {
                spans.push(Span::styled(
                    "- No runtime detected",
                    Style::default().fg(tc.muted),
                ));
            }
            spans
        }),
    ]
}

/// Use the same paragraph wrapping as drawing; only underlined action spans hit
pub(crate) fn paragraph_action_at(
    lines: Vec<Line<'_>>,
    area: Rect,
    position: ratatui::layout::Position,
    wrap: bool,
) -> bool {
    use ratatui::{buffer::Buffer, widgets::Widget};
    if !area.contains(position) {
        return false;
    }
    let mut buffer = Buffer::empty(area);
    let paragraph = Paragraph::new(lines);
    if wrap {
        paragraph
            .wrap(Wrap { trim: false })
            .render(area, &mut buffer);
    } else {
        paragraph.render(area, &mut buffer);
    }
    let cell = &buffer[(position.x, position.y)];
    cell.modifier.contains(Modifier::UNDERLINED) && !cell.symbol().trim().is_empty()
}

pub(crate) fn detail_pull_at(app: &App, area: Rect, position: ratatui::layout::Position) -> bool {
    let Some(fit) = app.selected_fit() else {
        return false;
    };
    let left = detail_layout(fit, area)[0].inner(Margin::new(1, 1));
    paragraph_action_at(
        detail_metadata_lines(app, fit, &app.theme.colors()),
        left,
        position,
        true,
    )
}

fn detail_layout(fit: &ModelFit, area: Rect) -> [Rect; 2] {
    if !fit.model.gguf_sources.is_empty() || !fit.notes.is_empty() || fit.fits_with_turboquant {
        Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)]).areas(area)
    } else {
        [area, Rect::default()]
    }
}

fn detail_context_row(
    fit: &ModelFit,
    specs: &SystemSpecs,
    ctx: u32,
    tc: &ThemeColors,
) -> Line<'static> {
    let display_quant = fit.best_quant.as_str();
    let quant = display_quant
        .split_whitespace()
        .next()
        .unwrap_or(display_quant);
    let mem_gb = fit.estimate_memory_gb_at_context(specs, quant, ctx);
    let mem_color = if specs.gpu_vram_gb.is_some_and(|vram| mem_gb <= vram) {
        tc.good
    } else if fit.model.estimate_memory_gb(quant, ctx) <= specs.available_ram_gb {
        tc.warning
    } else {
        tc.error
    };

    let ctx_label = format!("{}K", ctx / 1024);
    Line::from(vec![
        Span::styled(
            format!("  {:>4} ctx:   ", ctx_label),
            Style::default().fg(tc.muted),
        ),
        Span::styled(
            format!("{:>6.1} GB", mem_gb),
            Style::default().fg(mem_color),
        ),
    ])
}

/// The trade-off line in the detail view: on the front, or which model beats
/// this one and by how much on each of quality, speed and memory.
fn tradeoff_detail_line<'a>(app: &App, fit: &ModelFit, tc: &ThemeColors) -> Option<Line<'a>> {
    let idx = *app.filtered_fits.get(app.selected_row)?;
    let label = Span::styled("  Trade-off:   ", Style::default().fg(tc.muted));
    match app.tradeoffs.get(idx)? {
        Tradeoff::NotRunnable => None,
        Tradeoff::Front => Some(Line::from(vec![
            label,
            Span::styled(
                format!("{TRADEOFF_MARKER} best trade-off"),
                Style::default().fg(tc.accent).bold(),
            ),
            Span::styled(
                ": nothing in this list beats it on quality, speed and memory at once",
                Style::default().fg(tc.muted),
            ),
        ])),
        Tradeoff::BeatenBy(j) => {
            let other = app.all_fits.get(*j)?;
            Some(Line::from(vec![
                label,
                Span::styled("beaten by ", Style::default().fg(tc.muted)),
                Span::styled(other.model.name.clone(), Style::default().fg(tc.fg).bold()),
                Span::styled(
                    format!(": {}", tradeoff_gains(other, fit).join(", ")),
                    Style::default().fg(tc.muted),
                ),
            ]))
        }
    }
}

/// How `better` improves on `worse`, naming only the axes that differ.
fn tradeoff_gains(better: &ModelFit, worse: &ModelFit) -> Vec<String> {
    let mut gains = Vec::new();
    let dq = better.score_components.quality - worse.score_components.quality;
    if dq >= 0.5 {
        gains.push(format!("quality +{dq:.0}"));
    } else {
        gains.push("same quality".to_string());
    }
    if worse.estimated_tps > 0.0 && better.estimated_tps > worse.estimated_tps * 1.05 {
        gains.push(format!(
            "{:.1}\u{d7} faster",
            better.estimated_tps / worse.estimated_tps
        ));
    } else if better.estimated_tps > worse.estimated_tps {
        gains.push("a little faster".to_string());
    }
    let dm = worse.memory_required_gb - better.memory_required_gb;
    if dm >= 0.05 {
        gains.push(format!("{dm:.1} GB less memory"));
    }
    gains
}

fn draw_detail(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let fit = match app.selected_fit() {
        Some(f) => f,
        None => {
            let block = Block::default()
                .borders(Borders::ALL)
                .title(" No model selected ");
            frame.render_widget(block, area);
            return;
        }
    };

    let color = fit_color(fit.fit_level, tc);

    let mut lines = detail_metadata_lines(app, fit, tc);

    // Scoring section
    let score_color = if fit.score >= 70.0 {
        tc.score_high
    } else if fit.score >= 50.0 {
        tc.score_mid
    } else {
        tc.score_low
    };
    lines.extend_from_slice(&[
        Line::from(""),
        Line::from(Span::styled(
            "  ── Score Breakdown ──",
            Style::default().fg(tc.accent),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("  Overall:     ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} / 100", fit.score),
                Style::default().fg(score_color).bold(),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Quality:     ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.0}", fit.score_components.quality),
                Style::default().fg(tc.fg),
            ),
            Span::styled("  Speed: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.0}", fit.score_components.speed),
                Style::default().fg(tc.fg),
            ),
            Span::styled("  Fit: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.0}", fit.score_components.fit),
                Style::default().fg(tc.fg),
            ),
            Span::styled("  Context: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.0}", fit.score_components.context),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Baseline Est:", Style::default().fg(tc.muted)),
            Span::styled(
                if fit.reports_speed() {
                    format!("{:.1} tok/s", fit.estimated_tps)
                } else {
                    "- (layout refused)".to_string()
                },
                Style::default().fg(tc.fg),
            ),
        ]),
        // The full label, matching the CLI's `Estimate Basis:` block. The fit
        // table carries the short code instead (issue #974). Derived, not read
        // from the stale `estimate_confidence` field (issue #969).
        Line::from(vec![
            Span::styled("  Confidence:  ", Style::default().fg(tc.muted)),
            Span::styled(
                fit.effective_estimate_confidence().label(),
                Style::default().fg(tc.fg),
            ),
        ]),
    ]);

    // Ranking preset and trade-off standing sit right under the score, since
    // both answer "why is this row where it is".
    if let Some(preset) = app.sort_column.rank_preset() {
        lines.push(Line::from(vec![
            Span::styled("  Mix:         ", Style::default().fg(tc.muted)),
            Span::styled(
                format!(
                    "{:.0} / 100 ({})",
                    rank_preset_score(fit, preset),
                    preset.name()
                ),
                Style::default().fg(tc.fg),
            ),
        ]));
    }
    if let Some(line) = tradeoff_detail_line(app, fit, tc) {
        lines.push(line);
    }

    if let Some(grade) = fit.measured_tps.as_ref().and_then(|m| m.match_grade) {
        lines.push(Line::from(vec![
            Span::styled("  PCIe match:  ", Style::default().fg(tc.muted)),
            Span::styled(grade.label(), Style::default().fg(tc.fg)),
        ]));
    }

    // The CLI stops its Estimate Basis block right after Confidence when there
    // is no estimate left to qualify (display.rs); mirror that here rather than
    // printing a prefill line under a model that has no throughput estimate.
    if fit.estimate_basis.method != llmfit_core::fit::UNSUPPORTED_METHOD && fit.estimated_tps > 0.0
    {
        for (label, value) in prefill_detail_rows(fit.prefill_tps, fit.ttft_ms) {
            lines.push(Line::from(vec![
                Span::styled(label, Style::default().fg(tc.muted)),
                Span::styled(value, Style::default().fg(tc.fg)),
            ]));
        }
    }

    // MoE Architecture section
    if fit.model.is_moe {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "  ── MoE Architecture ──",
            Style::default().fg(tc.accent),
        )));
        lines.push(Line::from(""));

        if let (Some(num_experts), Some(active_experts)) =
            (fit.model.num_experts, fit.model.active_experts)
        {
            lines.push(Line::from(vec![
                Span::styled("  Experts:     ", Style::default().fg(tc.muted)),
                Span::styled(
                    format!(
                        "{} active / {} total per token",
                        active_experts, num_experts
                    ),
                    Style::default().fg(tc.accent),
                ),
            ]));
        }

        if let Some(active_vram) = fit.model.moe_active_vram_gb() {
            lines.push(Line::from(vec![
                Span::styled("  Active VRAM: ", Style::default().fg(tc.muted)),
                Span::styled(
                    format!("{:.1} GB", active_vram),
                    Style::default().fg(tc.accent),
                ),
                Span::styled(
                    format!(
                        "  (vs {:.1} GB full model)",
                        fit.model.min_vram_gb.unwrap_or(0.0)
                    ),
                    Style::default().fg(tc.muted),
                ),
            ]));
        }

        if let Some(offloaded) = fit.moe_offloaded_gb {
            lines.push(Line::from(vec![
                Span::styled("  Offloaded:   ", Style::default().fg(tc.muted)),
                Span::styled(
                    format!("{:.1} GB inactive experts in RAM", offloaded),
                    Style::default().fg(tc.warning),
                ),
            ]));
        }

        if fit.run_mode == llmfit_core::fit::RunMode::MoeOffload {
            lines.push(Line::from(vec![
                Span::styled("  Strategy:    ", Style::default().fg(tc.muted)),
                Span::styled(
                    "Expert offloading (active in VRAM, inactive in RAM)",
                    Style::default().fg(tc.good),
                ),
            ]));
        } else if fit.run_mode == llmfit_core::fit::RunMode::Gpu {
            lines.push(Line::from(vec![
                Span::styled("  Strategy:    ", Style::default().fg(tc.muted)),
                Span::styled(
                    "All experts loaded in VRAM (optimal)",
                    Style::default().fg(tc.good),
                ),
            ]));
        }
    }

    lines.extend_from_slice(&[
        Line::from(""),
        Line::from(Span::styled(
            "  ── System Fit ──",
            Style::default().fg(tc.accent),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("  Fit Level:   ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} {}", fit_indicator(fit.fit_level), fit.fit_text()),
                Style::default().fg(color).bold(),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Run Mode:    ", Style::default().fg(tc.muted)),
            Span::styled(fit.run_mode_text(), Style::default().fg(tc.fg).bold()),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "  -- Memory --",
            Style::default().fg(tc.accent),
        )),
        Line::from(""),
    ]);

    if let Some(vram) = fit.model.min_vram_gb {
        let vram_label = if app.specs.has_gpu {
            if app.specs.unified_memory {
                if let Some(sys_vram) = app.specs.gpu_vram_gb {
                    format!("  (shared: {:.1} GB)", sys_vram)
                } else {
                    "  (shared memory)".to_string()
                }
            } else if let Some(sys_vram) = app.specs.gpu_vram_gb {
                format!("  (system: {:.1} GB)", sys_vram)
            } else {
                "  (system: unknown)".to_string()
            }
        } else {
            "  (no GPU)".to_string()
        };
        lines.push(Line::from(vec![
            Span::styled("  Min VRAM:    ", Style::default().fg(tc.muted)),
            Span::styled(format!("{:.1} GB", vram), Style::default().fg(tc.fg)),
            Span::styled(vram_label, Style::default().fg(tc.muted)),
        ]));
    }

    lines.extend_from_slice(&[
        Line::from(vec![
            Span::styled("  Min RAM:     ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} GB", fit.model.min_ram_gb),
                Style::default().fg(tc.fg),
            ),
            Span::styled(
                format!("  (system: {:.1} GB avail)", app.specs.available_ram_gb),
                Style::default().fg(tc.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Rec RAM:     ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} GB", fit.model.recommended_ram_gb),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Mem Usage:   ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1}%", fit.utilization_pct),
                Style::default().fg(color),
            ),
            Span::styled(
                format!(
                    "  ({:.1} / {:.1} GB)",
                    fit.memory_required_gb, fit.memory_available_gb
                ),
                Style::default().fg(tc.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Disk (est):  ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} GB", fit.model.estimate_disk_gb(&fit.best_quant)),
                Style::default().fg(tc.fg),
            ),
            Span::styled(
                format!("  (at {})", fit.best_quant),
                Style::default().fg(tc.muted),
            ),
        ]),
    ]);

    // Disk size breakdown per quant level
    let quants: &[&str] = if fit.best_quant.starts_with("mlx") {
        &["mlx-8bit", "mlx-4bit"]
    } else {
        llmfit_core::models::QUANT_HIERARCHY
    };
    let mut disk_spans: Vec<Span> = vec![Span::styled(
        "  Disk/quant:  ",
        Style::default().fg(tc.muted),
    )];
    for (i, &q) in quants.iter().enumerate() {
        if i > 0 {
            disk_spans.push(Span::styled("  ", Style::default()));
        }
        let size = fit.model.estimate_disk_gb(q);
        let text = format!("{}: {:.1}G", q, size);
        let style = if q == fit.best_quant {
            Style::default().fg(tc.good).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(tc.muted)
        };
        disk_spans.push(Span::styled(text, style));
    }
    lines.push(Line::from(disk_spans));

    if fit.model.params_b() > 0.0 {
        lines.push(Line::from(Span::styled(
            "  -- VRAM by Context --",
            Style::default().fg(tc.accent),
        )));

        for ctx in [4096, 8192, 16384, 32768, 65536, 131072] {
            if ctx <= fit.model.context_length {
                lines.push(detail_context_row(fit, &app.specs, ctx, tc));
            }
        }
    }

    // Build right-pane content (GGUF sources + notes)
    let has_right_pane =
        !fit.model.gguf_sources.is_empty() || !fit.notes.is_empty() || fit.fits_with_turboquant;

    // Pre-compute right pane inner width for line-wrapping decisions
    // (45% of area minus 2 border columns)
    let right_inner_width = (area.width as usize * 45 / 100).saturating_sub(2);

    let mut right_lines: Vec<Line> = vec![Line::from("")];

    if !fit.model.gguf_sources.is_empty() {
        right_lines.push(Line::from(Span::styled(
            "  ── GGUF Downloads ──",
            Style::default().fg(tc.accent),
        )));
        right_lines.push(Line::from(""));
        // When the row is only in the list because these publishers are
        // selected in the provider filter, point at them (issue #569).
        let matched = matched_gguf_provider(&fit.model, &app.providers, &app.selected_providers);
        for src in &fit.model.gguf_sources {
            let is_match = gguf_source_attributed(
                matched,
                &src.provider,
                &app.providers,
                &app.selected_providers,
            );
            let provider_str = gguf_source_label(&src.provider, is_match);
            let provider_style = if is_match {
                Style::default().fg(tc.accent).bold()
            } else {
                Style::default().fg(tc.info)
            };
            let url_str = format!("hf.co/{}", src.repo);
            // Visual width: "  📦 " / "▸ 📦 " = 5 display cols (📦 is 2-wide), plus padded provider
            let provider_visual_width = 5 + src.provider.len().max(12);
            if provider_visual_width + url_str.len() <= right_inner_width {
                // Fits on one line
                right_lines.push(Line::from(vec![
                    Span::styled(provider_str, provider_style),
                    Span::styled(url_str, Style::default().fg(tc.fg)),
                ]));
            } else {
                // Too wide: put URL on its own indented line
                right_lines.push(Line::from(Span::styled(provider_str, provider_style)));
                right_lines.push(Line::from(Span::styled(
                    format!("       {}", url_str),
                    Style::default().fg(tc.fg),
                )));
            }
        }
        right_lines.push(Line::from(""));
        right_lines.push(Line::from(Span::styled(
            "  llmfit download \\".to_string(),
            Style::default().fg(tc.muted),
        )));
        right_lines.push(Line::from(Span::styled(
            format!("    {} \\", fit.model.gguf_sources[0].repo),
            Style::default().fg(tc.muted),
        )));
        right_lines.push(Line::from(Span::styled(
            format!("    --quant {}", fit.best_quant),
            Style::default().fg(tc.muted),
        )));
        right_lines.push(Line::from(""));
    }

    if !fit.notes.is_empty() {
        right_lines.push(Line::from(Span::styled(
            "  ── Notes ──",
            Style::default().fg(tc.accent),
        )));
        right_lines.push(Line::from(""));
        for note in &fit.notes {
            right_lines.push(Line::from(Span::styled(
                format!("  {}", note),
                Style::default().fg(tc.fg),
            )));
        }
    }

    if fit.fits_with_turboquant {
        right_lines.push(Line::from(""));
        right_lines.push(Line::from(Span::styled(
            "  TurboQuant+: Would fit with 9.8x KV compression",
            Style::default().fg(tc.good).add_modifier(Modifier::BOLD),
        )));
        right_lines.push(Line::from(Span::styled(
            "  (github.com/0xSero/turboquant)",
            Style::default().fg(tc.muted),
        )));
    }

    // Track the left pane area for cursor positioning
    let left_area;

    if has_right_pane {
        // Split into left (model info) and right (downloads + notes) panes
        let h_layout = detail_layout(fit, area);

        left_area = h_layout[0];

        let left_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(format!(" {} ", fit.model.name))
            .title_style(Style::default().fg(tc.fg).bold());

        let left_paragraph = Paragraph::new(lines)
            .block(left_block)
            .wrap(Wrap { trim: false });
        frame.render_widget(left_paragraph, h_layout[0]);

        let right_title = if !fit.model.gguf_sources.is_empty() {
            " 📦 Downloads & Notes "
        } else {
            " Notes "
        };
        let right_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(right_title)
            .title_style(Style::default().fg(tc.info).bold());

        let right_paragraph = Paragraph::new(right_lines)
            .block(right_block)
            .wrap(Wrap { trim: false });
        frame.render_widget(right_paragraph, h_layout[1]);
    } else {
        left_area = area;

        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(format!(" {} ", fit.model.name))
            .title_style(Style::default().fg(tc.fg).bold());

        let paragraph = Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false });
        frame.render_widget(paragraph, area);
    }

    if app.input_mode == InputMode::Plan {
        let (row_offset, label_len) = match app.plan_field {
            PlanField::Context => (5u16, "  Context:    ".len() as u16),
            PlanField::Quant => (6u16, "  Quant:      ".len() as u16),
            PlanField::KvQuant => (7u16, "  KV Quant:   ".len() as u16),
            PlanField::TargetTps => (8u16, "  Target TPS: ".len() as u16),
        };
        let x = left_area.x + 1 + label_len + app.plan_cursor_position as u16;
        let y = left_area.y + 1 + row_offset;
        if x < left_area.x + left_area.width.saturating_sub(1)
            && y < left_area.y + left_area.height.saturating_sub(1)
        {
            frame.set_cursor_position((x, y));
        }
    }
}

fn draw_plan(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let Some(model_name) = app.plan_model_name() else {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.border))
            .title(" Planner ");
        frame.render_widget(block, area);
        return;
    };

    let field_style = |field: PlanField| {
        if app.input_mode == InputMode::Plan && app.plan_field == field {
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(tc.fg)
        }
    };

    let mut lines = vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("  Model: ", Style::default().fg(tc.muted)),
            Span::styled(model_name, Style::default().fg(tc.fg).bold()),
        ]),
        Line::from(vec![
            Span::styled("  Note: ", Style::default().fg(tc.muted)),
            Span::styled(
                "Estimate-based using current llmfit fit/speed heuristics.",
                Style::default().fg(tc.warning),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "  Inputs (editable)",
            Style::default().fg(tc.accent),
        )),
        Line::from(vec![
            Span::styled("  Context:    ", Style::default().fg(tc.muted)),
            Span::styled(
                if app.plan_context_input.is_empty() {
                    "<required>"
                } else {
                    app.plan_context_input.as_str()
                },
                field_style(PlanField::Context),
            ),
            Span::styled(" tokens", Style::default().fg(tc.muted)),
        ]),
        Line::from(vec![
            Span::styled("  Quant:      ", Style::default().fg(tc.muted)),
            Span::styled(
                if app.plan_quant_input.is_empty() {
                    "<auto>"
                } else {
                    app.plan_quant_input.as_str()
                },
                field_style(PlanField::Quant),
            ),
        ]),
        Line::from(vec![
            Span::styled("  KV Quant:   ", Style::default().fg(tc.muted)),
            Span::styled(
                if app.plan_kv_quant_input.is_empty() {
                    "<fp16>"
                } else {
                    app.plan_kv_quant_input.as_str()
                },
                field_style(PlanField::KvQuant),
            ),
            Span::styled(
                "  (fp16, fp8, q8_0, q4_0, tq)",
                Style::default().fg(tc.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Target TPS: ", Style::default().fg(tc.muted)),
            Span::styled(
                if app.plan_target_tps_input.is_empty() {
                    "<none>"
                } else {
                    app.plan_target_tps_input.as_str()
                },
                field_style(PlanField::TargetTps),
            ),
            Span::styled(" tok/s", Style::default().fg(tc.muted)),
        ]),
        Line::from(""),
    ];

    if let Some(err) = &app.plan_error {
        lines.push(Line::from(vec![
            Span::styled("  Error: ", Style::default().fg(tc.error)),
            Span::styled(err, Style::default().fg(tc.error).bold()),
        ]));
    } else if let Some(plan) = &app.plan_estimate {
        lines.push(Line::from(vec![
            Span::styled("  Active KV: ", Style::default().fg(tc.muted)),
            Span::styled(plan.kv_quant.label(), Style::default().fg(tc.fg).bold()),
        ]));
        lines.push(Line::from(" "));
        lines.push(Line::from(Span::styled(
            "  Minimum Hardware",
            Style::default().fg(tc.accent),
        )));
        lines.push(Line::from(vec![
            Span::styled("  VRAM: ", Style::default().fg(tc.muted)),
            Span::styled(
                plan.minimum
                    .vram_gb
                    .map(|v| format!("{v:.1} GB"))
                    .unwrap_or_else(|| "n/a".to_string()),
                Style::default().fg(tc.fg),
            ),
            Span::styled("   RAM: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} GB", plan.minimum.ram_gb),
                Style::default().fg(tc.fg),
            ),
            Span::styled("   CPU: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} cores", plan.minimum.cpu_cores),
                Style::default().fg(tc.fg),
            ),
        ]));
        lines.push(Line::from(" "));
        lines.push(Line::from(Span::styled(
            "  Recommended Hardware",
            Style::default().fg(tc.accent),
        )));
        lines.push(Line::from(vec![
            Span::styled("  VRAM: ", Style::default().fg(tc.muted)),
            Span::styled(
                plan.recommended
                    .vram_gb
                    .map(|v| format!("{v:.1} GB"))
                    .unwrap_or_else(|| "n/a".to_string()),
                Style::default().fg(tc.fg),
            ),
            Span::styled("   RAM: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{:.1} GB", plan.recommended.ram_gb),
                Style::default().fg(tc.fg),
            ),
            Span::styled("   CPU: ", Style::default().fg(tc.muted)),
            Span::styled(
                format!("{} cores", plan.recommended.cpu_cores),
                Style::default().fg(tc.fg),
            ),
        ]));
        lines.push(Line::from(" "));
        lines.push(Line::from(Span::styled(
            "  Run Paths",
            Style::default().fg(tc.accent),
        )));

        for path in &plan.run_paths {
            let path_color = if path.feasible { tc.good } else { tc.error };
            let status = if path.feasible { "yes" } else { "no" };
            lines.push(Line::from(vec![
                Span::styled("  - ", Style::default().fg(tc.muted)),
                Span::styled(path.path.label(), Style::default().fg(tc.fg).bold()),
                Span::styled(": ", Style::default().fg(tc.muted)),
                Span::styled(status, Style::default().fg(path_color)),
                Span::styled("  tps=", Style::default().fg(tc.muted)),
                Span::styled(
                    path.estimated_tps
                        .map(|t| format!("{t:.1}"))
                        .unwrap_or_else(|| "-".to_string()),
                    Style::default().fg(tc.fg),
                ),
                Span::styled("  fit=", Style::default().fg(tc.muted)),
                Span::styled(
                    path.fit_level
                        .map(|f| match f {
                            FitLevel::Perfect => "Perfect",
                            FitLevel::Good => "Good",
                            FitLevel::Marginal => "Marginal",
                            FitLevel::TooTight => "Too Tight",
                        })
                        .unwrap_or("-"),
                    Style::default().fg(path_color),
                ),
            ]));
        }

        lines.push(Line::from(" "));
        lines.push(Line::from(Span::styled(
            "  Upgrade Deltas",
            Style::default().fg(tc.accent),
        )));
        if plan.upgrade_deltas.is_empty() {
            lines.push(Line::from(Span::styled(
                "  - none required",
                Style::default().fg(tc.good),
            )));
        } else {
            for delta in &plan.upgrade_deltas {
                lines.push(Line::from(Span::styled(
                    format!("  - {}", delta.description),
                    Style::default().fg(tc.fg),
                )));
            }
        }

        if !plan.kv_alternatives.is_empty() {
            lines.push(Line::from(" "));
            lines.push(Line::from(Span::styled(
                "  KV Cache Alternatives",
                Style::default().fg(tc.accent),
            )));
            lines.push(Line::from(Span::styled(
                format!(
                    "  {:<8} {:>10} {:>10} {:>10}",
                    "kv", "kv (GB)", "total", "savings"
                ),
                Style::default().fg(tc.muted),
            )));
            for alt in &plan.kv_alternatives {
                let label = if alt.supported {
                    alt.kv_quant.label().to_string()
                } else {
                    format!("{} (n/a)", alt.kv_quant.label())
                };
                let savings_str = if alt.savings_fraction > 0.0 {
                    format!("-{:.0}%", alt.savings_fraction * 100.0)
                } else {
                    "-".to_string()
                };
                let row_color = if !alt.supported {
                    tc.muted
                } else if alt.kv_quant == plan.kv_quant {
                    tc.good
                } else {
                    tc.fg
                };
                lines.push(Line::from(Span::styled(
                    format!(
                        "  {:<8} {:>10.2} {:>10.2} {:>10}",
                        label, alt.kv_cache_gb, alt.memory_required_gb, savings_str
                    ),
                    Style::default().fg(row_color),
                )));
                if let Some(note) = &alt.note {
                    lines.push(Line::from(Span::styled(
                        format!("            {}", note),
                        Style::default().fg(tc.muted),
                    )));
                }
            }
        }
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(format!(" Plan: {} ", model_name))
        .title_style(Style::default().fg(tc.fg).bold());

    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(paragraph, area);
}

fn draw_provider_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let filtered = app.provider_filtered_indices();

    let max_name_len = app.providers.iter().map(|p| p.len()).max().unwrap_or(10);
    // Width must also fit the search box / hint line.
    let popup_width = (max_name_len as u16 + 10)
        .max(28)
        .min(area.width.saturating_sub(4));
    // +2 borders, +1 search row. List body shows at most all matches.
    let list_rows = (filtered.len().max(1) as u16).min(area.height.saturating_sub(6));
    let popup_height = (list_rows + 3).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    // The list body is the popup height minus borders (2) minus the search row (1).
    let inner_height = popup_height.saturating_sub(3) as usize;
    let total = app.providers.len();

    let scroll_offset = if app.provider_cursor >= inner_height {
        app.provider_cursor + 1 - inner_height
    } else {
        0
    };

    // Search input row.
    let mut lines: Vec<Line> = Vec::with_capacity(inner_height + 1);
    let search_prefix = " / ";
    let search_inner_width = popup_width.saturating_sub(2) as usize;
    let search_query_width = search_inner_width.saturating_sub(search_prefix.len());
    let (visible_provider_search, provider_cursor_offset) = visible_search_query(
        &app.provider_search,
        app.provider_search_cursor_position,
        search_query_width,
    );
    let search_display = if app.provider_search.is_empty() {
        Line::from(vec![
            Span::styled(search_prefix, Style::default().fg(tc.fg)),
            Span::styled(
                "type to filter",
                Style::default().fg(tc.muted).add_modifier(Modifier::ITALIC),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled(search_prefix, Style::default().fg(tc.fg)),
            Span::styled(
                visible_provider_search,
                Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
            ),
        ])
    };
    lines.push(search_display);

    if filtered.is_empty() {
        lines.push(Line::from(Span::styled(
            " (no matching providers)",
            Style::default().fg(tc.muted),
        )));
    } else {
        for (pos, &i) in filtered
            .iter()
            .enumerate()
            .skip(scroll_offset)
            .take(inner_height)
        {
            let name = &app.providers[i];
            let checkbox = if app.selected_providers[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = pos == app.provider_cursor;

            let style = if is_cursor {
                if app.selected_providers[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_providers[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            lines.push(Line::from(Span::styled(
                format!(" {} {}", checkbox, name),
                style,
            )));
        }
    }

    let active_count = app.selected_providers.iter().filter(|&&s| s).count();
    let title = if app.provider_search.is_empty() {
        format!(" Providers ({}/{}) ", active_count, total)
    } else {
        format!(
            " Providers ({}/{}) — {} match ",
            active_count,
            total,
            filtered.len()
        )
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        )
        .title_bottom(
            Line::from(vec![
                Span::styled(
                    " ^a",
                    Style::default()
                        .fg(tc.accent_secondary)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(": all | ", Style::default().fg(tc.muted)),
                Span::styled(
                    "^n",
                    Style::default()
                        .fg(tc.accent_secondary)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(": clear ", Style::default().fg(tc.muted)),
            ])
            .centered(),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);

    let cursor_x = popup_area.x
        + 1
        + search_prefix.len() as u16
        + provider_cursor_offset.min(search_query_width as u16);
    let cursor_y = popup_area.y + 1;
    if cursor_x < popup_area.x + popup_area.width.saturating_sub(1) {
        frame.set_cursor_position((cursor_x, cursor_y));
    }
}

fn draw_use_case_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app
        .use_cases
        .iter()
        .map(|uc| uc.label().len())
        .max()
        .unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.use_cases.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.use_cases.len();

    let scroll_offset = if app.use_case_cursor >= inner_height {
        app.use_case_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .use_cases
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, use_case)| {
            let checkbox = if app.selected_use_cases[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.use_case_cursor;

            let style = if is_cursor {
                if app.selected_use_cases[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_use_cases[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(
                format!(" {} {}", checkbox, use_case.label()),
                style,
            ))
        })
        .collect();

    let active_count = app.selected_use_cases.iter().filter(|&&s| s).count();
    let title = format!(" Use Cases ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_capability_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app
        .capabilities
        .iter()
        .map(|c| c.label().len())
        .max()
        .unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.capabilities.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.capabilities.len();

    let scroll_offset = if app.capability_cursor >= inner_height {
        app.capability_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .capabilities
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, cap)| {
            let checkbox = if app.selected_capabilities[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.capability_cursor;

            let style = if is_cursor {
                if app.selected_capabilities[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_capabilities[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(
                format!(" {} {}", checkbox, cap.label()),
                style,
            ))
        })
        .collect();

    let active_count = app.selected_capabilities.iter().filter(|&&s| s).count();
    let title = format!(" Capabilities ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_download_provider_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();
    let popup_width = 44.min(area.width.saturating_sub(4));
    let popup_height = 8.min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let mut lines = Vec::new();
    if let Some(name) = &app.download_provider_model {
        lines.push(Line::from(Span::styled(
            format!(" Model: {}", name),
            Style::default().fg(tc.muted),
        )));
        lines.push(Line::from(""));
    }

    for (i, provider) in app.download_provider_options.iter().enumerate() {
        let label = match provider {
            DownloadProvider::Ollama => "Ollama",
            DownloadProvider::Mlx => "MLX",
            DownloadProvider::LlamaCpp => "llama.cpp",
            DownloadProvider::DockerModelRunner => "Docker Model Runner",
            DownloadProvider::LmStudio => "LM Studio",
            DownloadProvider::Vllm => "vLLM",
        };
        let is_cursor = i == app.download_provider_cursor;
        let prefix = if is_cursor { ">" } else { " " };
        let style = if is_cursor {
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD)
                .bg(tc.highlight_bg)
        } else {
            Style::default().fg(tc.fg)
        };
        lines.push(Line::from(Span::styled(
            format!(" {} {}", prefix, label),
            style,
        )));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(" Download With ")
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

/// Keys that choose what the bench runs, shown on the footer row above the
/// key bar (free in the bench view) so that `o` and its count stay visible on
/// an 80-column terminal. Space names what it does to the selected model
/// (`x` takes its place on a model that is not running), and
/// `o` how many models it would include (left out when it would change
/// nothing). `None` outside the results table, during a run, or when no key
/// applies.
pub(crate) fn bench_selection_keys(app: &App) -> Option<String> {
    if app.input_mode != InputMode::Normal
        || app.bench_confirm_quit
        || !app.show_bench
        || app.bench_view_mode != BenchViewMode::Results
        || app.bench_show_detail
        || app.bench_running
        || app.bench_discovering()
    {
        return None;
    }
    let mut keys = Vec::new();
    match app.bench_model_status.get(app.bench_selected_row) {
        // Not served any more: a run leaves it out, and `x` drops its row.
        Some(m) if !app.bench_is_served(&m.name) => keys.push("x:forget".to_string()),
        Some(m) if app.bench_skipped.contains(&m.name) => keys.push("Space:include".to_string()),
        Some(_) => keys.push("Space:skip".to_string()),
        None => {}
    }
    if app.bench_has_pending() {
        keys.push("c:run pending".to_string());
    }
    if let Some(models) = app.bench_listed_models()
        && !models.is_empty()
        && models != app.bench_included_models()
    {
        keys.push(format!("o:only the {} listed", models.len()));
    }
    (!keys.is_empty()).then(|| format!(" {}", keys.join("  ")))
}

/// Where the selection keys are drawn: the footer's first row, after a margin
/// as wide as the mode badge so they line up with the key bar below.
pub(crate) fn status_selection_area(app: &App, area: Rect) -> Option<Rect> {
    bench_selection_keys(app)?;
    let row = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas::<2>(area)[0];
    let skip = status_badge_width(app).min(row.width);
    Some(Rect::new(row.x + skip, row.y, row.width - skip, row.height))
}

fn status_badge_width(app: &App) -> u16 {
    UnicodeWidthStr::width(status_keys_and_mode(app).1.as_str()) as u16 + 2
}

pub(crate) fn status_keys_and_mode(app: &App) -> (String, String) {
    match app.input_mode {
        InputMode::Normal => {
            if app.bench_confirm_quit {
                return (
                    " q:stop benchmark  Esc:keep running".to_string(),
                    "CONFIRM EXIT".to_string(),
                );
            }
            if app.show_bench {
                let keys = match app.bench_view_mode {
                    BenchViewMode::Results => {
                        if app.bench_show_detail {
                            " j/k:scroll  Enter/q:close detail  r:routing".to_string()
                        } else {
                            // Space, `x`, `c` and `o` are on the row above
                            // (`bench_selection_keys`).
                            " j/k:select  Enter:detail  r:routing  I:rerun  q:back".to_string()
                        }
                    }
                    BenchViewMode::Routing => " r:results  q:back".to_string(),
                };
                return (keys, "INFERENCE BENCH".to_string());
            }
            if app.show_multi_compare {
                return (
                    " ←/→/hl:scroll  q/Esc:close".to_string(),
                    "COMPARE".to_string(),
                );
            }
            let detail_key = if app.show_detail {
                "Enter:table"
            } else {
                "Enter:detail"
            };
            let any_provider = app.ollama_available
                || app.mlx_available
                || app.llamacpp_available
                || app.docker_mr_available
                || app.lmstudio_available
                || app.vllm_available;
            let ollama_keys = if any_provider {
                let installed_key = if app.installed_first {
                    "i:all"
                } else {
                    "i:installed↑"
                };
                format!("  {}  d:pull  D:downloads  r:refresh", installed_key)
            } else {
                String::new()
            };
            (
                format!(
                    " S:simulate  A:config  b:benchmarks  I:live-bench  K:cluster  h:help  {}  /:search  f:fit  F:filter  s:sort{}  P:providers  U:use cases  C:caps  R:runtime  q:quit",
                    detail_key, ollama_keys,
                ),
                if app.sim_active {
                    "NORMAL [SIM]".to_string()
                } else {
                    "NORMAL".to_string()
                },
            )
        }
        InputMode::Visual => {
            let count = app.visual_selection_count();
            (
                format!(
                    " ↑↓/jk:extend  c:compare  m:mark  Esc:exit  ({} selected)",
                    count
                ),
                "VISUAL".to_string(),
            )
        }
        InputMode::Select => {
            let header_names = [
                "", "Inst", "Model", "Provider", "Params", "Score", "tok/s*", "Quant", "Disk",
                "Mode", "Mem %", "Ctx", "Date", "Fit", "Use Case", "HF DLs",
            ];
            let col_name = header_names.get(app.select_column).unwrap_or(&"");
            (
                format!(" ←/→:column  ↑↓:nav  Enter:filter [{}]  Esc:exit", col_name),
                "SELECT".to_string(),
            )
        }
        InputMode::Search => (
            "  Type to search  Esc:done  Ctrl-U:clear".to_string(),
            "SEARCH".to_string(),
        ),
        InputMode::Plan => (
            "  Tab/↑↓:field  ←/→:cursor  type:edit  Backspace/Delete  Ctrl-U:clear  Esc:close"
                .to_string(),
            "PLAN".to_string(),
        ),
        InputMode::ProviderPopup => (
            "  ↑↓:navigate (+Shift:speed up)  Space:toggle  Ctrl-A:all  Ctrl-N:none  Esc:close"
                .to_string(),
            "PROVIDERS".to_string(),
        ),
        InputMode::UseCasePopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "USE CASES".to_string(),
        ),
        InputMode::CapabilityPopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "CAPABILITIES".to_string(),
        ),
        InputMode::DownloadProviderPopup => (
            "  ↑↓/jk:choose  Enter:download  Esc:cancel".to_string(),
            "DOWNLOAD".to_string(),
        ),
        InputMode::QuantPopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "QUANT".to_string(),
        ),
        InputMode::RunModePopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "RUN MODE".to_string(),
        ),
        InputMode::ParamsBucketPopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "PARAMS".to_string(),
        ),
        InputMode::LicensePopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "LICENSE".to_string(),
        ),
        InputMode::RuntimePopup => (
            "  ↑↓/jk:navigate  Space:toggle  a:all/none  Esc:close".to_string(),
            "RUNTIME".to_string(),
        ),
        InputMode::HelpPopup => (
            "  ↑↓/jk:scroll  Esc/h/q:close".to_string(),
            "HELP".to_string(),
        ),
        InputMode::Simulation => (
            "  Tab/jk:field  type:edit  Enter:apply  Ctrl-R:reset  Esc:close".to_string(),
            "SIMULATION".to_string(),
        ),
        InputMode::AdvancedConfig => (
            "  Tab/jk:field  type:edit  Enter:apply  Ctrl-R:reset  Esc:close".to_string(),
            "ADV CONFIG".to_string(),
        ),
        InputMode::DownloadManager if app.dm_confirm_delete => (
            " y:delete  n:cancel".to_string(),
            "CONFIRM DELETE".to_string(),
        ),
        InputMode::DownloadManager if app.dm_editing_dir => (
            " Enter:apply  Ctrl-U:clear  Esc:cancel".to_string(),
            "EDIT DIRECTORY".to_string(),
        ),
        InputMode::DownloadManager => (
            "  Tab:section  jk:navigate  x:delete  e:edit dir  D/Esc:close".to_string(),
            "DOWNLOADS".to_string(),
        ),
        InputMode::FilterPopup => (
            "  Tab/jk:nav  type:range  Space:toggle  Enter:apply  Ctrl-U:clear  Esc:close"
                .to_string(),
            "FILTER".to_string(),
        ),
        InputMode::Benchmarks if app.bench_hw_picker_open => (
            " ↑↓:choose  Enter:select  Esc:cancel".to_string(),
            "HARDWARE".to_string(),
        ),
        InputMode::Benchmarks => (
            if app.bench_search_active {
                " type:filter  ↑↓:move  Enter:apply  Esc:clear".to_string()
            } else if !app.bench_search_query.is_empty() {
                " ↑/k:up  ↓/j:down  /:edit search  Esc:clear search  H:change GPU  r:refresh  b/q:close"
                    .to_string()
            } else {
                " ↑/k:up  ↓/j:down  /:search  H:change GPU  r:refresh  b/q/Esc:close".to_string()
            },
            "COMMUNITY LEADERBOARD".to_string(),
        ),
        InputMode::BenchOffer => (
            match app.bench_offer_state {
                BenchOfferState::Offer => " Enter:run  Space:share toggle  Esc:skip",
                BenchOfferState::Running => " Esc:continue in background",
                _ => " Enter:continue  Esc:close",
            }
            .to_string(),
            "BENCHMARK".to_string(),
        ),
        InputMode::ClusterPlan => (
            if app.cluster_plan_family_active {
                " type:search  ↑/↓:choose  Tab:complete  Enter:plan  Esc:cancel".to_string()
            } else {
                " /:model  a:add model  x:remove  ↑/↓:row  Tab:setting  ←/→:change  r:refresh  q/Esc:close"
                    .to_string()
            },
            "CLUSTER PLAN".to_string(),
        ),
    }
}

pub(crate) fn status_progress_text(app: &App) -> Option<String> {
    app.pull_status
        .as_ref()
        .map(|status| match app.pull_percent {
            Some(pct) => format!(" {} [{:.0}%] ", status, pct),
            None => format!(" {} ", status),
        })
}

pub(crate) fn status_shows_model(app: &App) -> bool {
    !(app.show_detail
        || app.show_compare
        || app.show_multi_compare
        || app.show_plan
        || app.show_downloads
        || app.show_benchmarks
        || app.show_bench
        || app.show_cluster_plan)
}

pub(crate) fn status_model_area(app: &App, area: Rect) -> Option<Rect> {
    if !status_shows_model(app) {
        return None;
    }
    let fit = app.selected_fit()?;
    let row = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas::<2>(area)[0];
    Some(Rect::new(
        row.x,
        row.y,
        row.width
            .min(3 + UnicodeWidthStr::width(fit.model.name.as_str()) as u16),
        row.height,
    ))
}

fn status_footer_areas(app: &App, area: Rect) -> [Rect; 2] {
    let footer =
        Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).areas::<2>(area)[1];
    if let Some(text) = status_progress_text(app) {
        Layout::horizontal([
            Constraint::Min(20),
            Constraint::Length(text.len() as u16 + 2),
        ])
        .areas(footer)
    } else {
        [footer, Rect::default()]
    }
}

pub(crate) fn status_progress_area(app: &App, area: Rect) -> Option<Rect> {
    (app.pull_active.is_some() || app.pull_percent.is_some())
        .then(|| status_footer_areas(app, area)[1])
}

pub(crate) fn status_key_area(app: &App, area: Rect) -> Rect {
    let keys = status_footer_areas(app, area)[0];
    let skip = status_badge_width(app).min(keys.width);
    Rect::new(keys.x + skip, keys.y, keys.width - skip, keys.height)
}

fn draw_status_bar(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let (keys, mode_text) = status_keys_and_mode(app);

    // Split into 2 rows: selected model name + keybindings
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    // Row 0: selected model full name
    let model_line = if status_shows_model(app) {
        if let Some(&idx) = app.filtered_fits.get(app.selected_row) {
            let fit = &app.all_fits[idx];
            Line::from(vec![
                Span::styled(" ▶ ", Style::default().fg(tc.accent).bold()),
                Span::styled(
                    fit.model.name.clone(),
                    Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("  {}  {}", fit.model.parameter_count, fit.model.provider),
                    Style::default().fg(tc.muted),
                ),
            ])
        } else {
            Line::from(Span::styled(
                " No model selected",
                Style::default().fg(tc.muted),
            ))
        }
    } else if let Some(keys) = bench_selection_keys(app) {
        Line::from(vec![
            Span::raw(" ".repeat(usize::from(status_badge_width(app)))),
            Span::styled(keys, Style::default().fg(tc.muted)),
        ])
    } else {
        Line::from("")
    };
    frame.render_widget(Paragraph::new(model_line), rows[0]);

    // Row 1: keybindings (with download progress if active)
    if let Some(progress_text) = status_progress_text(app) {
        let chunks = status_footer_areas(app, area);

        let status_line = Line::from(vec![
            Span::styled(
                format!(" {} ", mode_text),
                Style::default().fg(tc.status_fg).bg(tc.status_bg).bold(),
            ),
            Span::styled(keys, Style::default().fg(tc.muted)),
        ]);
        frame.render_widget(Paragraph::new(status_line), chunks[0]);

        let pull_color = if app.pull_active.is_some() {
            tc.warning
        } else {
            tc.good
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                progress_text,
                Style::default().fg(pull_color),
            ))),
            chunks[1],
        );
        return;
    }

    let status_line = Line::from(vec![
        Span::styled(
            format!(" {} ", mode_text),
            Style::default().fg(tc.status_fg).bg(tc.status_bg).bold(),
        ),
        Span::styled(keys, Style::default().fg(tc.muted)),
    ]);

    frame.render_widget(Paragraph::new(status_line), rows[1]);
}

fn draw_quant_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app.quants.iter().map(|q| q.len()).max().unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.quants.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.quants.len();

    let scroll_offset = if app.quant_cursor >= inner_height {
        app.quant_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .quants
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, name)| {
            let checkbox = if app.selected_quants[i] { "[x]" } else { "[ ]" };
            let is_cursor = i == app.quant_cursor;

            let style = if is_cursor {
                if app.selected_quants[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_quants[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(format!(" {} {}", checkbox, name), style))
        })
        .collect();

    let active_count = app.selected_quants.iter().filter(|&&s| s).count();
    let title = format!(" Quant ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_run_mode_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app.run_modes.iter().map(|m| m.len()).max().unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.run_modes.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.run_modes.len();

    let scroll_offset = if app.run_mode_cursor >= inner_height {
        app.run_mode_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .run_modes
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, name)| {
            let checkbox = if app.selected_run_modes[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.run_mode_cursor;

            let style = if is_cursor {
                if app.selected_run_modes[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_run_modes[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(format!(" {} {}", checkbox, name), style))
        })
        .collect();

    let active_count = app.selected_run_modes.iter().filter(|&&s| s).count();
    let title = format!(" Run Mode ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_params_bucket_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app
        .params_buckets
        .iter()
        .map(|b| b.len())
        .max()
        .unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.params_buckets.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.params_buckets.len();

    let scroll_offset = if app.params_bucket_cursor >= inner_height {
        app.params_bucket_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .params_buckets
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, name)| {
            let checkbox = if app.selected_params_buckets[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.params_bucket_cursor;

            let style = if is_cursor {
                if app.selected_params_buckets[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_params_buckets[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(format!(" {} {}", checkbox, name), style))
        })
        .collect();

    let active_count = app.selected_params_buckets.iter().filter(|&&s| s).count();
    let title = format!(" Params ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

pub(crate) fn bench_offer_lines(app: &App, tc: &ThemeColors) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("  Model:    ", Style::default().fg(tc.muted)),
            Span::styled(
                app.bench_offer_model.clone(),
                Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Provider: ", Style::default().fg(tc.muted)),
            Span::styled(
                app.bench_offer_providers.join(", "),
                Style::default().fg(tc.fg),
            ),
        ]),
        Line::from(""),
    ];

    match app.bench_offer_state {
        BenchOfferState::Offer => {
            if let Some(reason) = &app.bench_offer_share_unavailable {
                lines.push(Line::from(vec![
                    Span::styled("  [-] ", Style::default().fg(tc.muted)),
                    Span::styled("Share with llmfit ", Style::default().fg(tc.muted)),
                    Span::styled(
                        format!("(unavailable: {reason})"),
                        Style::default().fg(tc.warning),
                    ),
                ]));
                lines.push(Line::from(Span::styled(
                    "      Results are saved locally for sharing later",
                    Style::default().fg(tc.muted),
                )));
            } else {
                let (mark, mark_style) = if app.bench_offer_share {
                    (
                        "[x]",
                        Style::default().fg(tc.good).add_modifier(Modifier::BOLD),
                    )
                } else {
                    ("[ ]", Style::default().fg(tc.muted))
                };
                let desc = if app.bench_offer_pending > 0 {
                    format!(
                        "(one PR: this run + {} stored local result(s))",
                        app.bench_offer_pending
                    )
                } else {
                    "(opens a PR with your results)".to_string()
                };
                lines.push(Line::from(vec![
                    Span::styled(format!("  {mark} "), mark_style),
                    Span::styled("Share with llmfit ", Style::default().fg(tc.fg)),
                    Span::styled(desc, Style::default().fg(tc.muted)),
                ]));
                if !app.bench_offer_share {
                    lines.push(Line::from(Span::styled(
                        "      Off: results are saved locally for sharing later",
                        Style::default().fg(tc.muted),
                    )));
                }
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  [Enter] Run   [Space] Toggle share   [Esc] Skip",
                Style::default().fg(tc.muted),
            )));
        }
        BenchOfferState::Running => {
            lines.push(Line::from(Span::styled(
                format!("  {}", app.bench_offer_progress),
                Style::default().fg(tc.info),
            )));
            if let Some((code, url)) = &app.bench_offer_auth {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "  Authorize on GitHub to share:",
                    Style::default().fg(tc.fg),
                )));
                lines.push(Line::from(vec![
                    Span::styled("    Open ", Style::default().fg(tc.muted)),
                    Span::styled(url.clone(), Style::default().fg(tc.accent)),
                    Span::styled("  and enter code ", Style::default().fg(tc.muted)),
                    Span::styled(
                        code.clone(),
                        Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  [Esc] Continue in background",
                Style::default().fg(tc.muted),
            )));
        }
        BenchOfferState::Done => {
            if let Some(summary) = &app.bench_offer_summary {
                lines.push(Line::from(Span::styled(
                    format!("  {}", summary),
                    Style::default().fg(tc.good),
                )));
            }
            if let Some(url) = &app.bench_offer_pr_url {
                lines.push(Line::from(vec![
                    Span::styled("  Results PR: ", Style::default().fg(tc.fg)),
                    Span::styled(url.clone(), Style::default().fg(tc.accent)),
                ]));
            }
            if let Some(note) = &app.bench_offer_share_note {
                lines.push(Line::from(Span::styled(
                    format!("  {}", note),
                    Style::default().fg(tc.warning),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  [Enter] Continue to leaderboard",
                Style::default().fg(tc.muted),
            )));
        }
        BenchOfferState::Error => {
            if let Some(e) = &app.bench_offer_error {
                lines.push(Line::from(Span::styled(
                    format!("  {}", e),
                    Style::default().fg(tc.error),
                )));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "  [Enter] Continue to leaderboard",
                Style::default().fg(tc.muted),
            )));
        }
    }

    lines
}

fn draw_bench_offer_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let popup_width = 64.min(area.width.saturating_sub(4));
    let popup_height = 14.min(area.height.saturating_sub(4));
    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let lines = bench_offer_lines(app, tc);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(Span::styled(
            " Benchmark this model ",
            Style::default().fg(tc.title).add_modifier(Modifier::BOLD),
        ));
    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(paragraph, popup_area);
}

fn draw_help_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let popup_width = 52.min(area.width.saturating_sub(4));
    let popup_height = area.height.saturating_sub(4).min(32);

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    // Entries: ("key", "description") — empty key = blank line, key without leading spaces = section header
    let help_entries: Vec<(&str, &str)> = vec![
        ("Navigation", ""),
        ("  Mouse wheel", "Scroll list (keep selection)"),
        ("  Left click", "Controls, hotkeys, rows and fields"),
        ("  Double click", "Open model details"),
        ("  ↑ / k", "Move up"),
        ("  ↓ / j", "Move down"),
        ("  Enter", "Toggle detail view"),
        ("  /", "Search"),
        ("  Ctrl-U", "Clear search"),
        ("", ""),
        ("Filters", ""),
        ("  f", "Cycle fit filter (◆ Trade-off)"),
        ("  F", "Filter popup (range, sort dir)"),
        ("  a", "Cycle availability (All/GGUF/Installed/Starred)"),
        ("  T", "Cycle tensor-parallel filter"),
        ("  P", "Provider filter"),
        ("  *", "Provider via a GGUF publisher"),
        ("  U", "Use case filter"),
        ("  C", "Capability filter"),
        ("  L", "License filter"),
        ("  R", "Runtime/backend filter"),
        ("", ""),
        ("Sorting & Display", ""),
        ("  s", "Cycle sort (+ presets)"),
        ("  i", "Toggle installed-first sort"),
        ("  t", "Cycle theme"),
        ("", ""),
        ("Actions", ""),
        ("  S", "Hardware simulation"),
        ("  A", "Advanced configuration"),
        ("  d", "Download/pull model"),
        ("  r", "Refresh installed models"),
        ("  p", "Plan mode"),
        ("  b", "Community Leaderboard (localmaxxing.com)"),
        (
            "  I",
            "Inference Bench (local quality scoring against your models)",
        ),
        (
            "  K",
            "Cluster plan: rank a family against the saved cluster",
        ),
        (
            "  p n f c v u",
            "In cluster plan: precision, nodes, fit, context, KV, users",
        ),
        (
            "  m t",
            "In cluster plan: one copy or replicas, replica TP size",
        ),
        ("  / r q", "In cluster plan: family, refresh, close"),
        ("  H", "Change GPU (in community leaderboard view)"),
        ("  /", "Search results (in community leaderboard view)"),
        ("  y", "Copy model name"),
        ("  w", "Star / unstar selected model"),
        ("  E", "Export the shown list as CSV"),
        ("", ""),
        ("Comparison", ""),
        ("  m", "Mark model for compare"),
        ("  c", "Compare marked models"),
        ("  x", "Clear marked models"),
        ("  v", "Visual select mode"),
        ("  V", "Column select mode"),
        ("", ""),
        ("General", ""),
        ("  h", "This help screen"),
        ("  q / Esc", "Quit / close popup"),
    ];

    let all_lines: Vec<Line> = help_entries
        .iter()
        .map(|(key, desc)| {
            if key.is_empty() {
                Line::from("")
            } else if desc.is_empty() && !key.starts_with(' ') {
                // Section header
                Line::from(Span::styled(
                    format!(" {}", key),
                    Style::default()
                        .fg(tc.accent_secondary)
                        .add_modifier(Modifier::BOLD),
                ))
            } else {
                Line::from(vec![
                    Span::styled(
                        format!(" {:<14}", key),
                        Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(*desc, Style::default().fg(tc.muted)),
                ])
            }
        })
        .collect();

    let inner_height = popup_height.saturating_sub(2) as usize;
    let max_scroll = all_lines.len().saturating_sub(inner_height);
    let scroll = app.help_scroll.min(max_scroll);

    let visible: Vec<Line> = all_lines
        .into_iter()
        .skip(scroll)
        .take(inner_height)
        .collect();

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .title(" Key Bindings ")
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(visible).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_runtime_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app.runtimes.iter().map(|r| r.len()).max().unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.runtimes.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.runtimes.len();

    let scroll_offset = if app.runtime_cursor >= inner_height {
        app.runtime_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .runtimes
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, name)| {
            let checkbox = if app.selected_runtimes[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.runtime_cursor;

            let style = if is_cursor {
                if app.selected_runtimes[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_runtimes[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(format!(" {} {}", checkbox, name), style))
        })
        .collect();

    let active_count = app.selected_runtimes.iter().filter(|&&s| s).count();
    let title = format!(" Runtime ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

fn draw_license_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let max_name_len = app.licenses.iter().map(|l| l.len()).max().unwrap_or(10);
    let popup_width = (max_name_len as u16 + 10).min(area.width.saturating_sub(4));
    let popup_height = (app.licenses.len() as u16 + 2).min(area.height.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let inner_height = popup_height.saturating_sub(2) as usize;
    let total = app.licenses.len();

    let scroll_offset = if app.license_cursor >= inner_height {
        app.license_cursor - inner_height + 1
    } else {
        0
    };

    let lines: Vec<Line> = app
        .licenses
        .iter()
        .enumerate()
        .skip(scroll_offset)
        .take(inner_height)
        .map(|(i, name)| {
            let checkbox = if app.selected_licenses[i] {
                "[x]"
            } else {
                "[ ]"
            };
            let is_cursor = i == app.license_cursor;

            let style = if is_cursor {
                if app.selected_licenses[i] {
                    Style::default()
                        .fg(tc.good)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                } else {
                    Style::default()
                        .fg(tc.fg)
                        .add_modifier(Modifier::BOLD)
                        .bg(tc.highlight_bg)
                }
            } else if app.selected_licenses[i] {
                Style::default().fg(tc.good)
            } else {
                Style::default().fg(tc.muted)
            };

            Line::from(Span::styled(format!(" {} {}", checkbox, name), style))
        })
        .collect();

    let active_count = app.selected_licenses.iter().filter(|&&s| s).count();
    let title = format!(" License ({}/{}) ", active_count, total);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(title)
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let paragraph = Paragraph::new(lines).block(block);
    frame.render_widget(paragraph, popup_area);
}

/// Column, inside the simulation popup border, where each input value starts.
/// Rendering, the text cursor and mouse clicks all use it, so a longer field
/// label only needs this one change.
pub(crate) const SIM_INPUT_COLUMN: u16 = 17;

fn draw_simulation_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let popup_width = 48u16.min(area.width.saturating_sub(4));
    let popup_height = 14u16.min(area.height.saturating_sub(4));
    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(" Hardware Simulation ")
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let inner = block.inner(popup_area);
    frame.render_widget(block, popup_area);

    let fields = [
        ("  RAM (GB):", &app.sim_ram_input, SimulationField::Ram),
        (
            "  VRAM/GPU (GB):",
            &app.sim_vram_input,
            SimulationField::Vram,
        ),
        (
            "  CPU Cores:",
            &app.sim_cpu_input,
            SimulationField::CpuCores,
        ),
    ];

    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(""));

    for (label, value, field) in &fields {
        let is_active = app.sim_field == *field;
        let label_style = if is_active {
            Style::default().fg(tc.accent).bold()
        } else {
            Style::default().fg(tc.fg)
        };
        let value_style = if is_active {
            Style::default().fg(tc.fg).bg(tc.highlight_bg)
        } else {
            Style::default().fg(tc.fg)
        };

        let display_val = if value.is_empty() && is_active {
            "_".to_string()
        } else {
            format!("{:<16}", value)
        };

        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<width$}", label, width = SIM_INPUT_COLUMN as usize),
                label_style,
            ),
            Span::styled(display_val, value_style),
        ]));
    }

    lines.push(Line::from(""));

    // Show real hardware for reference
    let real_vram = app
        .real_specs
        .gpu_vram_gb
        .map(|v| format!("{:.1}", v))
        .unwrap_or_else(|| "none".to_string());
    lines.push(Line::from(Span::styled(
        format!(
            "  Real: {:.1} GB RAM, {} GB VRAM, {} cores",
            app.real_specs.total_ram_gb, real_vram, app.real_specs.total_cpu_cores,
        ),
        Style::default().fg(tc.muted),
    )));

    if app.specs.unified_memory {
        lines.push(Line::from(Span::styled(
            "  (unified memory: RAM also affects VRAM)",
            Style::default().fg(tc.muted),
        )));
    }

    if app.sim_active {
        lines.push(Line::from(Span::styled(
            "  Currently simulating",
            Style::default().fg(tc.warning),
        )));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  Enter:apply  Ctrl-R:reset  Esc:close",
        Style::default().fg(tc.muted),
    )));

    let paragraph = Paragraph::new(lines);
    frame.render_widget(paragraph, inner);

    // Draw cursor in the active field
    let field_row = match app.sim_field {
        SimulationField::Ram => 1,
        SimulationField::Vram => 2,
        SimulationField::CpuCores => 3,
    };
    let cursor_x = inner.x + SIM_INPUT_COLUMN + app.sim_cursor_position as u16;
    let cursor_y = inner.y + field_row;
    if cursor_x < inner.x + inner.width {
        frame.set_cursor_position((cursor_x, cursor_y));
    }
}

fn draw_advanced_config_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    let area = frame.area();

    let popup_width = 52u16.min(area.width.saturating_sub(4));
    let popup_height = 17u16.min(area.height.saturating_sub(4));
    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(" Advanced Configuration ")
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let inner = block.inner(popup_area);
    frame.render_widget(block, popup_area);

    // Field definitions: (label, input_ref, field_type)
    let fields: Vec<(&str, &str, AdvConfigField)> = vec![
        (
            "  Efficiency:",
            &app.adv_config_efficiency_input,
            AdvConfigField::Efficiency,
        ),
        (
            "  GPU factor:",
            &app.adv_config_eff_factor_gpu,
            AdvConfigField::FactorGpu,
        ),
        (
            "  CPU Offload:",
            &app.adv_config_eff_factor_cpu_offload,
            AdvConfigField::FactorCpuOffload,
        ),
        (
            "  MoE Offload:",
            &app.adv_config_eff_factor_moe,
            AdvConfigField::FactorMoe,
        ),
        (
            "  Tensor Par:",
            &app.adv_config_eff_factor_tp,
            AdvConfigField::FactorTp,
        ),
        (
            "  CPU Only:",
            &app.adv_config_eff_factor_cpu_only,
            AdvConfigField::FactorCpuOnly,
        ),
        (
            "  Context cap:",
            &app.adv_config_context_cap_input,
            AdvConfigField::ContextCap,
        ),
        (
            "  DDR GB/s:",
            &app.adv_config_ddr_bandwidth_input,
            AdvConfigField::DdrBandwidth,
        ),
    ];

    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(""));

    for (label, value, field) in &fields {
        let is_active = app.adv_config_field == *field;
        let label_style = if is_active {
            Style::default().fg(tc.accent).bold()
        } else {
            Style::default().fg(tc.fg)
        };
        let value_style = if is_active {
            Style::default().fg(tc.fg).bg(tc.highlight_bg)
        } else {
            Style::default().fg(tc.fg)
        };

        let display_val = if value.is_empty() && is_active {
            "_".to_string()
        } else {
            format!("{:<16}", value)
        };

        lines.push(Line::from(vec![
            Span::styled(format!("{:<14}", label), label_style),
            Span::styled(display_val, value_style),
        ]));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  Enter:apply  Ctrl-R:reset  Esc:close",
        Style::default().fg(tc.muted),
    )));

    let paragraph = Paragraph::new(lines);
    frame.render_widget(paragraph, inner);

    // Draw cursor in the active field
    let field_row = match app.adv_config_field {
        AdvConfigField::Efficiency => 1,
        AdvConfigField::FactorGpu => 2,
        AdvConfigField::FactorCpuOffload => 3,
        AdvConfigField::FactorMoe => 4,
        AdvConfigField::FactorTp => 5,
        AdvConfigField::FactorCpuOnly => 6,
        AdvConfigField::ContextCap => 7,
        AdvConfigField::DdrBandwidth => 8,
    };
    let cursor_x = inner.x + 14 + app.adv_config_cursor_position as u16;
    let cursor_y = inner.y + field_row;
    if cursor_x < inner.x + inner.width {
        frame.set_cursor_position((cursor_x, cursor_y));
    }
}

// ---------------------------------------------------------------------------
// Download Manager view
// ---------------------------------------------------------------------------

pub(crate) fn download_manager_layout(area: Rect) -> [Rect; 3] {
    Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5), // Active download
            Constraint::Length(3), // Config
            Constraint::Min(6),    // History
        ])
        .areas(area)
}

fn draw_downloads(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let chunks = download_manager_layout(area);

    draw_dm_active(frame, app, chunks[0], tc);
    draw_dm_config(frame, app, chunks[1], tc);
    draw_dm_history(frame, app, chunks[2], tc);

    // Show delete confirmation overlay
    if app.dm_confirm_delete {
        let popup_area = centered_popup(area, 50, 5);
        frame.render_widget(Clear, popup_area);

        let model_name = app
            .download_history
            .records
            .get(app.dm_history_cursor)
            .map(|r| r.model_name.as_str())
            .unwrap_or("?");

        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(tc.error))
            .title(" Confirm Delete ");
        let text = Paragraph::new(vec![
            Line::from(""),
            Line::from(vec![
                Span::raw("  Delete "),
                Span::styled(model_name, Style::default().fg(tc.fg).bold()),
                Span::raw("? (y/n)"),
            ]),
        ])
        .block(block);
        frame.render_widget(text, popup_area);
    }

    // Show cursor when editing directory
    if app.dm_editing_dir {
        let inner = chunks[1].inner(ratatui::layout::Margin {
            vertical: 1,
            horizontal: 1,
        });
        let label_width = UnicodeWidthStr::width(DM_MODELS_DIR_LABEL) as u16;
        let (_, cursor_offset) =
            visible_dm_dir_input(&app.dm_dir_input, app.dm_dir_cursor, inner.width);
        let cursor_x = inner.x + label_width + cursor_offset;
        let cursor_y = inner.y;
        if cursor_x < inner.x + inner.width {
            frame.set_cursor_position((cursor_x, cursor_y));
        }
    }
}

fn draw_dm_active(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let focused = app.dm_focus == DownloadManagerFocus::Active;
    let border_style = if focused {
        Style::default().fg(tc.accent)
    } else {
        Style::default().fg(tc.border)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(" Active Download ");

    if app.pull_active.is_some() {
        let model = app.pull_model_name.as_deref().unwrap_or("unknown");
        let status = app.pull_status.as_deref().unwrap_or("");
        let pct = app.pull_percent.unwrap_or(0.0);

        // Build a text-based progress bar
        let bar_width = area.width.saturating_sub(6) as usize;
        let filled = ((pct / 100.0) * bar_width as f64) as usize;
        let empty = bar_width.saturating_sub(filled);
        let bar = format!("[{}{}]", "█".repeat(filled), "░".repeat(empty));

        let lines = vec![
            Line::from(vec![
                Span::styled("  ", Style::default()),
                Span::styled(model, Style::default().fg(tc.fg).bold()),
            ]),
            Line::from(vec![
                Span::styled("  ", Style::default()),
                Span::styled(bar, Style::default().fg(tc.accent)),
                Span::styled(format!(" {:.0}%", pct), Style::default().fg(tc.fg)),
            ]),
            Line::from(Span::styled(
                format!("  {}", status),
                Style::default().fg(tc.muted),
            )),
        ];
        frame.render_widget(Paragraph::new(lines).block(block), area);
    } else {
        let lines = vec![
            Line::from(""),
            Line::from(Span::styled(
                "  No active download",
                Style::default().fg(tc.muted),
            )),
        ];
        frame.render_widget(Paragraph::new(lines).block(block), area);
    }
}

fn draw_dm_config(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let focused = app.dm_focus == DownloadManagerFocus::Config;
    let border_style = if focused {
        Style::default().fg(tc.accent)
    } else {
        Style::default().fg(tc.border)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(" Config ");

    let visible_dir = if app.dm_editing_dir {
        let inner_width = area.width.saturating_sub(2);
        visible_dm_dir_input(&app.dm_dir_input, app.dm_dir_cursor, inner_width).0
    } else {
        String::new()
    };

    let line = if app.dm_editing_dir {
        Line::from(vec![
            Span::styled(DM_MODELS_DIR_LABEL, Style::default().fg(tc.muted)),
            Span::styled(visible_dir, Style::default().fg(tc.fg)),
            Span::styled("█", Style::default().fg(tc.accent)),
        ])
    } else {
        Line::from(vec![
            Span::styled(DM_MODELS_DIR_LABEL, Style::default().fg(tc.muted)),
            Span::styled(
                app.llamacpp_models_dir().display().to_string(),
                Style::default().fg(tc.fg),
            ),
            if focused {
                Span::styled("  [e]dit", Style::default().fg(tc.accent))
            } else {
                Span::raw("")
            },
        ])
    };

    frame.render_widget(Paragraph::new(vec![line]).block(block), area);
}

fn draw_dm_history(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let focused = app.dm_focus == DownloadManagerFocus::History;
    let border_style = if focused {
        Style::default().fg(tc.accent)
    } else {
        Style::default().fg(tc.border)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(border_style)
        .title(format!(
            " History ({}) ",
            app.download_history.records.len()
        ));

    if app.download_history.records.is_empty() {
        let lines = vec![
            Line::from(""),
            Line::from(Span::styled(
                "  No download history",
                Style::default().fg(tc.muted),
            )),
        ];
        frame.render_widget(Paragraph::new(lines).block(block), area);
        return;
    }

    // Build table rows (newest first)
    let header = Row::new(vec![
        Cell::from("  Model").style(Style::default().fg(tc.accent).bold()),
        Cell::from("Provider").style(Style::default().fg(tc.accent).bold()),
        Cell::from("Status").style(Style::default().fg(tc.accent).bold()),
        Cell::from("Date").style(Style::default().fg(tc.accent).bold()),
    ]);

    let rows: Vec<Row> = app
        .download_history
        .records
        .iter()
        .rev()
        .enumerate()
        .skip(
            app.dm_history_cursor
                .saturating_sub((area.height.saturating_sub(3) as usize).saturating_sub(1)),
        )
        .take(area.height.saturating_sub(3) as usize)
        .map(|(display_idx, record)| {
            let (status_text, status_color) = match &record.result {
                DownloadResult::Success => ("✓ Done", tc.good),
                DownloadResult::Error(_) => ("✗ Error", tc.error),
            };
            let date = format_epoch(record.timestamp);

            let style = if display_idx == app.dm_history_cursor {
                Style::default().bg(tc.highlight_bg)
            } else {
                Style::default()
            };

            Row::new(vec![
                Cell::from(format!("  {}", record.model_name)).style(Style::default().fg(tc.fg)),
                Cell::from(record.provider.clone()).style(Style::default().fg(tc.muted)),
                Cell::from(status_text).style(Style::default().fg(status_color)),
                Cell::from(date).style(Style::default().fg(tc.muted)),
            ])
            .style(style)
        })
        .collect();

    let widths = [
        Constraint::Min(30),
        Constraint::Length(12),
        Constraint::Length(10),
        Constraint::Length(12),
    ];

    let table = Table::new(rows, widths)
        .header(header)
        .block(block)
        .highlight_symbol("▶ ");

    frame.render_widget(table, area);
}

/// Format epoch seconds as a simple date string.
fn format_epoch(epoch: u64) -> String {
    // Simple date formatting without external crate
    let secs_per_day: u64 = 86400;
    let days = epoch / secs_per_day;

    // Days since 1970-01-01
    let mut y = 1970i32;
    let mut remaining = days;
    loop {
        let days_in_year = if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) {
            366u64
        } else {
            365
        };
        if remaining < days_in_year {
            break;
        }
        remaining -= days_in_year;
        y += 1;
    }
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let month_days = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let mut m = 0usize;
    for &md in &month_days {
        if remaining < md {
            break;
        }
        remaining -= md;
        m += 1;
    }
    format!("{:04}-{:02}-{:02}", y, m + 1, remaining + 1)
}

pub(crate) fn leaderboard_notice(
    app: &App,
    area: Rect,
) -> Option<(Rect, Vec<Line<'_>>, &'static str)> {
    if app.bench_loading {
        return None;
    }
    let inner = area.inner(Margin::new(1, 1));
    let tc = app.theme.colors();
    let action = Style::default().fg(tc.accent).underlined();
    if let Some(err) = &app.bench_error
        && app.bench_entries.is_empty()
    {
        return Some((
            inner,
            vec![
                Line::from(Span::styled(
                    "  Failed to fetch benchmarks:",
                    Style::default().fg(tc.error),
                )),
                Line::from(Span::styled(
                    format!("  {}", err),
                    Style::default().fg(tc.muted),
                )),
                Line::from(""),
                Line::from(vec![
                    Span::styled("  r:retry", action),
                    Span::styled(
                        ", or set LOCALMAXXING_API_KEY env var",
                        Style::default().fg(tc.muted),
                    ),
                ]),
            ],
            "r",
        ));
    }
    if app.bench_entries.is_empty() {
        return Some((
            inner,
            vec![
                Line::from(Span::styled(
                    "  No benchmark results found for this hardware configuration.",
                    Style::default().fg(tc.muted),
                )),
                Line::from(""),
                Line::from(Span::styled("  H:pick a different GPU/chip", action)),
            ],
            "H",
        ));
    }
    if !app.bench_search_query.is_empty()
        && leaderboard_table_areas(area).is_some()
        && app.bench_visible_indices().is_empty()
    {
        let content =
            Layout::vertical([Constraint::Length(1), Constraint::Min(3)]).areas::<2>(inner)[1];
        return Some((
            content,
            vec![
                Line::from(""),
                Line::from(Span::styled(
                    format!("  No results match /{}", app.bench_search_query),
                    Style::default().fg(tc.muted),
                )),
                Line::from(Span::styled("  Esc:clear the search", action)),
            ],
            "Esc",
        ));
    }
    None
}

pub(crate) fn leaderboard_header_height(area: Rect) -> u16 {
    if area.width < 120 { 2 } else { 1 }
}

pub(crate) fn leaderboard_table_areas(area: Rect) -> Option<[Rect; 3]> {
    let inner = area.inner(Margin::new(1, 1));
    let header = leaderboard_header_height(area);
    // Leave room for the summary, header, one data row and both notes.
    (area.width >= 72 && inner.height >= header + 4).then(|| {
        Layout::vertical([
            Constraint::Length(1),
            Constraint::Min(header),
            Constraint::Length(2),
        ])
        .areas::<3>(inner)
    })
}

fn leaderboard_text(text: &str, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    if UnicodeWidthStr::width(text) <= width {
        return text.to_owned();
    }
    let mut remaining = width.saturating_sub(1);
    let mut shortened = String::new();
    for grapheme in text.graphemes(true) {
        let cells = UnicodeWidthStr::width(grapheme);
        if cells > remaining {
            break;
        }
        shortened.push_str(grapheme);
        remaining -= cells;
    }
    shortened.push('…');
    shortened
}

#[test]
fn leaderboard_text_respects_graphemes_and_cell_widths() {
    assert_eq!(leaderboard_text("", 1), "");
    assert_eq!(leaderboard_text("vllm", 0), "");
    assert_eq!(leaderboard_text("vllm", 4), "vllm");
    assert_eq!(leaderboard_text("vllm", 3), "vl…");
    assert_eq!(leaderboard_text("模型GGUF", 3), "模…");
    assert_eq!(leaderboard_text("模型", 1), "…");
    assert_eq!(leaderboard_text("e\u{301}abc", 2), "e\u{301}…");
}

fn draw_benchmarks(frame: &mut Frame, app: &mut App, area: Rect, tc: &ThemeColors) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent))
        .title(" Community Leaderboard ")
        .title_style(Style::default().fg(tc.accent).add_modifier(Modifier::BOLD));

    let inner = block.inner(area);
    frame.render_widget(block, area);

    if app.bench_loading {
        let loading = Paragraph::new(Line::from(Span::styled(
            "  Loading benchmarks…",
            Style::default().fg(tc.warning),
        )));
        frame.render_widget(loading, inner);
        if app.bench_hw_picker_open {
            draw_bench_hw_picker(frame, app, tc);
        }
        return;
    }

    if let Some((notice_area, lines, _)) = leaderboard_notice(app, area)
        && notice_area.y == inner.y
    {
        frame.render_widget(Paragraph::new(lines), notice_area);
        if app.bench_hw_picker_open {
            draw_bench_hw_picker(frame, app, tc);
        }
        return;
    }

    let Some([summary_area, table_area, note_area]) = leaderboard_table_areas(area) else {
        frame.render_widget(Paragraph::new("Not enough space for leaderboard"), inner);
        if app.bench_hw_picker_open {
            draw_bench_hw_picker(frame, app, tc);
        }
        return;
    };

    // Header + summary line
    let hw_desc = if let Some(ref label) = app.bench_hw_label {
        label.clone()
    } else {
        app.specs
            .gpu_name
            .as_deref()
            .unwrap_or(&app.specs.cpu_name)
            .to_string()
    };
    let local_count = app
        .bench_entries
        .iter()
        .filter(|e| e.id.starts_with("local:"))
        .count();
    let community_count = app
        .bench_entries
        .iter()
        .filter(|e| e.id.starts_with("community:"))
        .count();
    let mut counts = format!("  ({} results", app.bench_total);
    if local_count > 0 {
        counts.push_str(&format!(", {} yours", local_count));
    }
    if community_count > 0 {
        counts.push_str(&format!(", {} llmfit community", community_count));
    }
    counts.push(')');
    let mut summary_spans = vec![
        Span::styled("  Hardware: ", Style::default().fg(tc.muted)),
        Span::styled(&hw_desc, Style::default().fg(tc.fg).bold()),
    ];
    if app.bench_hw_label.is_some() {
        summary_spans.push(Span::styled(
            " [SIMULATED]",
            Style::default().fg(tc.warning).bold(),
        ));
    }
    summary_spans.push(Span::styled(counts, Style::default().fg(tc.muted)));
    summary_spans.push(Span::styled(
        "  H:change GPU",
        Style::default().fg(tc.accent),
    ));

    // The query itself is typed into the Search box up top; here just the
    // match count.
    let visible = app.bench_visible_indices();
    if app.bench_search_active || !app.bench_search_query.is_empty() {
        summary_spans.push(Span::styled(
            format!("  {}/{} match", visible.len(), app.bench_entries.len()),
            Style::default().fg(tc.accent).bold(),
        ));
    }
    if let Some(ref err) = app.bench_error {
        summary_spans.push(Span::styled(
            format!("  ⚠ {}", err),
            Style::default().fg(tc.warning),
        ));
    }
    let summary = Line::from(summary_spans);

    let header_height = leaderboard_header_height(area);
    let compact = header_height == 2;
    let visible_height = usize::from(table_area.height.saturating_sub(header_height));
    // The cursor indexes into the filtered list; keep it valid and visible.
    if !visible.is_empty() && app.bench_cursor >= visible.len() {
        app.bench_cursor = visible.len() - 1;
    }
    if app.bench_cursor < app.bench_scroll {
        app.bench_scroll = app.bench_cursor;
    } else if app.bench_cursor >= app.bench_scroll + visible_height {
        app.bench_scroll = app
            .bench_cursor
            .saturating_sub(visible_height.saturating_sub(1));
    }

    let data: Vec<_> = visible
        .iter()
        .enumerate()
        .skip(app.bench_scroll)
        .take(visible_height)
        .map(|(vi, &i)| {
            let entry = &app.bench_entries[i];
            let values = [
                entry
                    .tok_s_out
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_default(),
                entry
                    .tok_s_total
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_default(),
                entry
                    .ttft_ms
                    .map(|v| format!("{v:.0}ms"))
                    .unwrap_or_else(|| "—".to_owned()),
                entry
                    .peak_vram_gb
                    .map(|v| format!("{v:.1}G"))
                    .unwrap_or_default(),
                entry
                    .context_length
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ];
            (vi, entry, values)
        })
        .collect();

    let mut widths: [u16; 9] = [5, 3, 6, 5, 5, if compact { 11 } else { 18 }, 5, 6, 8];
    // Table spacing is one cell between each pair of columns. Fixed widths
    // within this budget prevent Ratatui from shrinking a numeric column.
    let mut remaining = table_area.width - widths.iter().sum::<u16>() - 8;
    let mut requests = Vec::new();
    for (_, _, values) in &data {
        for (offset, value) in values.iter().enumerate() {
            let index = offset + 3;
            let needed = UnicodeWidthStr::width(value.as_str()) as u16;
            if needed > widths[index] && needed <= widths[index] + remaining {
                requests.push((index != 7, needed, index));
            }
        }
    }
    // Context has priority. For the other columns, grant the smallest
    // formatted values first so an outlier cannot crowd out ordinary values.
    requests.sort_unstable();
    requests.dedup();
    for (_, needed, index) in requests {
        let growth = needed - widths[index];
        if growth <= remaining {
            widths[index] = needed;
            remaining -= growth;
        }
    }
    let engine = if compact { 8 } else { 12 };
    let engine_label = if compact {
        engine
    } else {
        engine_column_width(visible.iter().map(|&i| app.bench_entries[i].engine_name()))
    };
    for (index, preferred) in [
        (0, 8),
        (1, engine),
        (2, if area.width >= 100 { 10 } else { 6 }),
        (8, if compact { 10 } else { 14 }),
        // A declared engine's `name version` once the model has room.
        (0, 28),
        (1, engine_label),
    ] {
        let growth = (preferred - widths[index]).min(remaining);
        widths[index] += growth;
        remaining -= growth;
    }
    widths[0] += remaining;

    let header = Row::new(
        [
            "Model",
            if widths[1] < 6 { "Eng" } else { "Engine" },
            "Quant",
            "tok/s",
            "Tot/s",
            if compact {
                "TTFT /\nprompt eval"
            } else {
                "TTFT / prompt eval"
            },
            "VRAM",
            "Ctx",
            "User",
        ]
        .map(|label| {
            Cell::from(label).style(
                Style::default()
                    .fg(tc.accent_secondary)
                    .add_modifier(Modifier::BOLD),
            )
        }),
    )
    .height(header_height);

    let rows = data.iter().map(|(vi, entry, values)| {
        let style = if *vi == app.bench_cursor {
            Style::default().bg(tc.highlight_bg).fg(tc.fg)
        } else {
            Style::default().fg(tc.fg)
        };
        let marker = if entry.verified() { " *" } else { "" };
        let user = leaderboard_text(entry.username(), usize::from(widths[8]) - marker.len());
        let user = Cell::from(format!("{user}{marker}"));
        let user = if entry.id.starts_with("local:") {
            user.style(Style::default().fg(tc.accent))
        } else if entry.id.starts_with("community:") {
            user.style(Style::default().fg(tc.info))
        } else {
            user
        };
        let [out, total, timing, vram, context] = std::array::from_fn(|i| {
            let value = values[i].as_str();
            // An exceptional value may exceed the entire terminal's budget.
            // Omit the whole value rather than displaying a plausible prefix.
            Cell::from(
                if UnicodeWidthStr::width(value) > usize::from(widths[i + 3]) {
                    "…"
                } else {
                    value
                },
            )
        });
        Row::new([
            Cell::from(leaderboard_text(entry.hf_id(), usize::from(widths[0]))),
            Cell::from(leaderboard_text(
                entry.engine_name(),
                usize::from(widths[1]),
            )),
            Cell::from(leaderboard_text(
                entry.quantization(),
                usize::from(widths[2]),
            )),
            out.style(Style::default().fg(tc.good)),
            total,
            timing,
            vram,
            context,
            user,
        ])
        .style(style)
    });

    let table = Table::new(rows, widths.map(Constraint::Length))
        .column_spacing(1)
        .header(header);

    frame.render_widget(Paragraph::new(summary), summary_area);
    if let Some((notice_area, lines, _)) = leaderboard_notice(app, area) {
        frame.render_widget(Paragraph::new(lines), notice_area);
    } else {
        frame.render_widget(table, table_area);
        let note = Paragraph::new(vec![
            Line::from("Current Ollama: server prompt eval. External: may be client TTFT."),
            Line::from("Historical records may have an unknown measurement method."),
        ])
        .style(Style::default().fg(tc.muted))
        .wrap(Wrap { trim: true });
        frame.render_widget(note, note_area);
    }

    // Draw hardware picker popup overlay if open
    if app.bench_hw_picker_open {
        draw_bench_hw_picker(frame, app, tc);
    }
}

/// Preferred width of the leaderboard's Engine column: its longest label,
/// between the usual 12 columns and 24, so a declared engine's `name version`
/// label keeps its version visible.
fn engine_column_width<'a>(labels: impl Iterator<Item = &'a str>) -> u16 {
    let widest = labels.map(UnicodeWidthStr::width).max().unwrap_or(0);
    widest.clamp(12, 24) as u16
}

fn draw_bench_hw_picker(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    use llmfit_core::benchmarks::HardwarePreset;

    let presets = HardwarePreset::all();
    let area = frame.area();

    // +3 for border + "My Hardware" entry + bottom hint
    let popup_height = (presets.len() as u16 + 5).min(area.height.saturating_sub(6));
    // Wide enough for "<label> (NNN benchmarks)" plus marker and check.
    let popup_width = 52u16.min(area.width.saturating_sub(4));

    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent))
        .title(" Select Hardware ")
        .title_style(Style::default().fg(tc.accent).add_modifier(Modifier::BOLD));

    let inner = block.inner(popup_area);
    frame.render_widget(block, popup_area);

    let inner_height = inner.height as usize;

    // Total items: 1 ("My Hardware") + presets.len()
    let total_items = 1 + presets.len();

    // Scrolling: keep cursor in view
    let scroll = if app.bench_hw_picker_cursor >= inner_height {
        app.bench_hw_picker_cursor
            .saturating_sub(inner_height.saturating_sub(1))
    } else {
        0
    };

    let mut lines: Vec<Line> = Vec::new();

    for i in scroll..total_items.min(scroll + inner_height) {
        let is_selected = i == app.bench_hw_picker_cursor;
        let marker = if is_selected { "▶ " } else { "  " };

        let (label, is_current) = if i == 0 {
            (
                "My Hardware (auto-detect)".to_string(),
                app.bench_hw_label.is_none(),
            )
        } else {
            let p = &presets[i - 1];
            let label = match llmfit_core::benchmarks::cached_preset_benchmark_count(p.label) {
                Some(1) => format!("{} (1 benchmark)", p.label),
                Some(n) => format!("{} ({} benchmarks)", p.label, n),
                None => p.label.to_string(),
            };
            (label, app.bench_hw_label.as_deref() == Some(p.label))
        };

        let style = if is_selected {
            Style::default().bg(tc.highlight_bg).fg(tc.fg)
        } else if is_current {
            Style::default().fg(tc.good)
        } else {
            Style::default().fg(tc.fg)
        };

        let check = if is_current { " ●" } else { "" };

        lines.push(Line::from(Span::styled(
            format!("{}{}{}", marker, label, check),
            style,
        )));
    }

    frame.render_widget(Paragraph::new(lines), inner);
}

/// What one GPU slot on a node is doing, as drawn by the Cluster Plan grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GridCellState {
    /// Free, and not used by the selected variant.
    Free,
    /// Held by something else (pods outside llmfit's view). Only known when
    /// the cluster source reports an allocatable count.
    OccupiedElsewhere,
    /// Would be used by the selected variant's TP/PP shard.
    Selected,
}

/// Per-node GPU cells for the Cluster Plan grid. `layout` is the selected
/// variant's `(tp, pp)`; `None` draws no shard overlay. Pure, so the cell
/// logic is testable without a `Frame`.
fn cluster_grid_rows(
    cluster: &llmfit_core::cluster::ClusterConfig,
    layout: Option<(u32, u32)>,
) -> Vec<(String, Vec<GridCellState>)> {
    let used: Vec<u32> = match layout {
        Some((tp, pp)) => llmfit_core::cluster::node_gpu_usage(&cluster.nodes, tp, pp)
            .iter()
            .map(|usage| usage.used)
            .collect(),
        None => vec![0; cluster.nodes.len()],
    };
    cluster
        .nodes
        .iter()
        .zip(used)
        .map(|(node, used)| {
            // Free GPUs are `gpu_count`; when the allocatable total is known,
            // the remainder up to it is held by other workloads.
            let total = node.allocatable_gpu_count.unwrap_or(node.gpu_count);
            let cells = (0..total)
                .map(|i| {
                    if i < used {
                        GridCellState::Selected
                    } else if i < node.gpu_count {
                        GridCellState::Free
                    } else {
                        GridCellState::OccupiedElsewhere
                    }
                })
                .collect();
            (node.hostname.clone(), cells)
        })
        .collect()
}

/// Shown under the grid when the cluster source does not say how many GPUs
/// other workloads hold, so "free" only means "not used by this plan".
const OCCUPANCY_UNKNOWN: &str =
    "Occupancy unknown for this cluster source (no allocatable GPU count).";

fn occupancy_unknown(cluster: &llmfit_core::cluster::ClusterConfig) -> bool {
    cluster
        .nodes
        .iter()
        .any(|n| n.gpu_count > 0 && n.allocatable_gpu_count.is_none())
}

/// One GPU slot on the Cluster Plan grid when replicas are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaCell {
    /// Used by this replica (counted from 0).
    Replica(usize),
    Free,
    /// Held by something else; see [`GridCellState::OccupiedElsewhere`].
    OccupiedElsewhere,
}

/// Per-node GPU cells with every placed replica marked. Pure, like
/// [`cluster_grid_rows`].
fn cluster_replica_rows(
    cluster: &llmfit_core::cluster::ClusterConfig,
    packing: &llmfit_core::placement::Packing,
) -> Vec<(String, Vec<ReplicaCell>)> {
    cluster
        .nodes
        .iter()
        .map(|node| {
            let total = node.allocatable_gpu_count.unwrap_or(node.gpu_count);
            let mut cells: Vec<ReplicaCell> = (0..total)
                .map(|i| {
                    if i < node.gpu_count {
                        ReplicaCell::Free
                    } else {
                        ReplicaCell::OccupiedElsewhere
                    }
                })
                .collect();
            for (index, replica) in packing.replicas.iter().enumerate() {
                for group in replica
                    .groups
                    .iter()
                    .filter(|g| g.hostname == node.hostname)
                {
                    for &gpu in &group.gpus {
                        if let Some(cell) = cells.get_mut(gpu as usize) {
                            *cell = ReplicaCell::Replica(index);
                        }
                    }
                }
            }
            (node.hostname.clone(), cells)
        })
        .collect()
}

/// The colour a replica is drawn in. These are the terminal's own palette
/// entries, so they follow the terminal theme and stay distinct from each
/// other and from the green of a free GPU, whatever the llmfit theme. The
/// number in each cell tells apart replicas that share a colour.
fn replica_color(index: usize) -> Color {
    [
        Color::Cyan,
        Color::Magenta,
        Color::Yellow,
        Color::Blue,
        Color::LightRed,
        Color::Green,
        Color::LightBlue,
        Color::LightMagenta,
    ][index % 8]
}

/// The list of catalog families matching the model being typed, drawn
/// over the page just under the model line. ↑/↓ move through it.
fn draw_cluster_model_picker(frame: &mut Frame, app: &App, inner: Rect, tc: &ThemeColors) {
    if !app.cluster_plan_family_active {
        return;
    }
    let (names, highlighted) = app.cluster_plan_suggestions();
    let typing = app
        .cluster_plan_family
        .rsplit('+')
        .next()
        .unwrap_or_default();
    // Nothing typed yet, or the name is settled and options are being typed.
    if typing.trim().is_empty() || typing.contains(',') {
        return;
    }
    let lines: Vec<Line> = if names.is_empty() {
        vec![Line::from(Span::styled(
            " no catalog model matches; Enter plans the text as typed ",
            Style::default().fg(tc.muted),
        ))]
    } else {
        names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                if Some(index) == highlighted {
                    Line::from(Span::styled(
                        format!(" ▶ {name} "),
                        Style::default()
                            .fg(tc.accent)
                            .add_modifier(Modifier::REVERSED | Modifier::BOLD),
                    ))
                } else {
                    Line::from(Span::styled(
                        format!("   {name} "),
                        Style::default().fg(tc.fg),
                    ))
                }
            })
            .collect()
    };
    let title = " ↑/↓ choose · Tab complete · Enter plan ";
    let width = lines
        .iter()
        .map(Line::width)
        .max()
        .unwrap_or(0)
        .max(title.chars().count())
        .saturating_add(2)
        .min(inner.width as usize) as u16;
    let height = (lines.len() as u16 + 2).min(inner.height.saturating_sub(1));
    if width < 3 || height < 3 {
        return;
    }
    let x = inner.x + 8u16.min(inner.width - width);
    let popup = Rect::new(x, inner.y + 1, width, height);
    frame.render_widget(Clear, popup);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(tc.accent_secondary))
                .title(title)
                .title_style(Style::default().fg(tc.muted)),
        ),
        popup,
    );
}

/// Cluster Plan page: family input and cluster summary on top, the ranked
/// variants beside the per-node GPU grid, and the selected variant's
/// concurrency summary underneath.
fn draw_cluster_plan(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent))
        .title(" Cluster Plan ")
        .title_style(Style::default().fg(tc.accent).add_modifier(Modifier::BOLD));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    // Header: the model or models being planned, and the cluster's totals.
    let several = app.cluster_plan_is_several();
    let models_focused = app.cluster_plan_focus == crate::tui_app::ClusterPlanField::Models;
    let hint = Style::default().fg(tc.muted);
    let key = Style::default().fg(tc.accent_secondary);
    let mut family_spans = vec![Span::styled(
        if several { "Models: " } else { "Model:  " },
        if models_focused && !app.cluster_plan_family_active {
            Style::default().fg(tc.accent).add_modifier(Modifier::BOLD)
        } else {
            hint
        },
    )];
    if app.cluster_plan_family_active {
        // Editing: the text as typed, with a cursor. Text wider than the
        // line shows its end, where the typing is.
        let room = (inner.width as usize).saturating_sub(10);
        let length = app.cluster_plan_family.chars().count();
        let shown = if length > room {
            let tail: String = app
                .cluster_plan_family
                .chars()
                .skip(length - room.saturating_sub(1))
                .collect();
            format!("…{tail}")
        } else {
            app.cluster_plan_family.clone()
        };
        family_spans.push(Span::styled(
            shown,
            Style::default().fg(tc.accent_secondary),
        ));
        family_spans.push(Span::styled("▏", Style::default().fg(tc.accent_secondary)));
    } else if app.cluster_plan_family.is_empty() {
        family_spans.push(Span::styled("[/]", key));
        family_spans.push(Span::styled(" search the catalog for a model", hint));
    } else if several {
        // One lettered tag per model, coloured as in the GPU grid. The
        // selected model is the one the per-model settings change.
        let selected = app.cluster_plan_selected_model();
        for (index, part) in app.cluster_plan_parts().iter().enumerate() {
            family_spans.push(Span::styled(
                format!(" {} ", placement_letter(index)),
                Style::default()
                    .fg(replica_color(index))
                    .add_modifier(Modifier::REVERSED | Modifier::BOLD),
            ));
            let name = part.split(',').next().unwrap_or(part).trim();
            family_spans.push(Span::styled(
                format!(" {name}  "),
                if index == selected {
                    Style::default().fg(tc.fg).add_modifier(Modifier::BOLD)
                } else {
                    hint
                },
            ));
        }
        family_spans.push(Span::styled("[a]", key));
        family_spans.push(Span::styled(" add  ", hint));
        family_spans.push(Span::styled("[x]", key));
        family_spans.push(Span::styled(" remove selected", hint));
    } else {
        family_spans.push(Span::styled(
            app.cluster_plan_family.clone(),
            Style::default().fg(tc.fg),
        ));
        family_spans.push(Span::styled("   [a]", key));
        family_spans.push(Span::styled(
            " add another model to share these GPUs  ",
            hint,
        ));
        family_spans.push(Span::styled("[/]", key));
        family_spans.push(Span::styled(" change", hint));
    }
    let cluster_line = match app.cluster_plan_cluster() {
        // The warning `cluster plan` prints: some nodes name no backend, so
        // the plan assumes CUDA for them.
        Some(cluster) if cluster.backend_warning().is_some() => Line::from(vec![
            Span::styled(
                format!(
                    "{} · {} GPUs",
                    llmfit_core::cluster::nodes_label(cluster.node_count()),
                    cluster.total_gpu_count(),
                ),
                Style::default().fg(tc.muted),
            ),
            Span::styled(
                " · GPU backend unset on some nodes, assuming CUDA (set backend in cluster.toml)",
                Style::default().fg(tc.warning),
            ),
        ]),
        Some(cluster) => Line::from(Span::styled(
            format!(
                "{} · {} GPUs · {:.0} GB VRAM",
                llmfit_core::cluster::nodes_label(cluster.node_count()),
                cluster.total_gpu_count(),
                // `--memory` sets every GPU's VRAM for the plan, so the
                // header shows the pool the plan is made against.
                app.cluster_plan_gpu_memory_gb.map_or_else(
                    || cluster.total_vram_gb(),
                    |gb| gb * cluster.total_gpu_count() as f64,
                )
            ),
            Style::default().fg(tc.muted),
        )),
        None => Line::from(Span::styled(
            "No saved cluster",
            Style::default().fg(tc.warning),
        )),
    };
    // Planning settings, each with the key that changes it. These are the
    // same knobs `llmfit cluster plan` takes as flags.
    // Several models typed: replicas, TP and precision belong to the
    // selected model, so those three show its values, tagged with its letter.
    use crate::tui_app::ClusterPlanField as Field;
    let spec = if several {
        app.cluster_plan_selected_spec()
    } else {
        None
    };
    let tag = placement_letter(app.cluster_plan_selected_model());
    let per_model = |label: &str| format!("{tag} {label}");
    let settings: [(Field, &str, String, String); 8] = [
        (
            Field::Layout,
            "m",
            if several {
                per_model("replicas")
            } else {
                "layout".to_string()
            },
            match &spec {
                Some(spec) => match spec.replicas {
                    llmfit_core::placement::ReplicaRequest::Max => "max".to_string(),
                    llmfit_core::placement::ReplicaRequest::Exactly(n) => n.to_string(),
                },
                None if several => "?".to_string(),
                None if app.cluster_plan_replicas => "replicas".to_string(),
                None => "one copy".to_string(),
            },
        ),
        (
            Field::Tp,
            "t",
            if several {
                per_model("tp")
            } else {
                "tp".to_string()
            },
            match (&spec, app.cluster_plan_replicas, app.cluster_plan_tp) {
                (Some(spec), _, _) => spec.tp.map_or("auto".to_string(), |tp| tp.to_string()),
                _ if several => "?".to_string(),
                (None, false, _) => "widest".to_string(),
                (None, true, None) => "auto".to_string(),
                (None, true, Some(tp)) => tp.to_string(),
            },
        ),
        (
            Field::Precision,
            "p",
            if several {
                per_model("precision")
            } else {
                "precision".to_string()
            },
            match &spec {
                Some(spec) => spec
                    .precision
                    .map_or("any".to_string(), |p| p.label().to_string()),
                None if several => "?".to_string(),
                None => app
                    .cluster_plan_precision
                    .map_or("any".to_string(), |p| p.label().to_string()),
            },
        ),
        (
            Field::Nodes,
            "n",
            "nodes".to_string(),
            app.cluster_plan_nodes
                .map_or("all".to_string(), |n| n.to_string()),
        ),
        (
            Field::Fit,
            "f",
            "fit".to_string(),
            format!("{:?}", app.cluster_plan_min_fit).to_lowercase(),
        ),
        (
            Field::Context,
            "c",
            "context".to_string(),
            app.cluster_plan_context
                .map_or("ladder".to_string(), crate::fmt_context_short),
        ),
        (
            Field::Kv,
            "v",
            "kv".to_string(),
            app.cluster_plan_kv.label().to_string(),
        ),
        (
            Field::Users,
            "u",
            "users".to_string(),
            app.cluster_plan_users
                .map_or("off".to_string(), |u| u.to_string()),
        ),
    ];
    // One line when the terminal is wide enough; otherwise the settings
    // wrap between items, so every current value stays on screen.
    let mut settings_lines: Vec<Vec<Span>> = vec![Vec::new()];
    let mut line_width = 0usize;
    for (field, key, label, value) in settings {
        // The setting Tab is on shows ‹ › around its value: ←/→ change it.
        let focused = field == app.cluster_plan_focus && !app.cluster_plan_family_active;
        let key = format!("[{key}] ");
        let label = format!("{label} ");
        let value = if focused {
            format!("‹ {value} ›")
        } else {
            value
        };
        let width = key.chars().count() + label.chars().count() + value.chars().count() + 2;
        if line_width > 0 && line_width + width > inner.width as usize {
            settings_lines.push(Vec::new());
            line_width = 0;
        }
        line_width += width;
        if let Some(line) = settings_lines.last_mut() {
            line.push(Span::styled(key, Style::default().fg(tc.accent_secondary)));
            line.push(Span::styled(label, Style::default().fg(tc.fg)));
            line.push(Span::styled(
                value,
                if focused {
                    Style::default()
                        .fg(tc.accent)
                        .add_modifier(Modifier::REVERSED | Modifier::BOLD)
                } else {
                    Style::default().fg(tc.fg)
                },
            ));
            line.push(Span::raw("  "));
        }
    }
    // Not a setting yet: every plan gives each replica entire GPUs, and
    // there is no other mode to switch to. Shown with the settings so the
    // unit a plan counts in is on screen. The key is drawn muted because it
    // is not bound; Tab does not stop here.
    let gpu_mode = [("[e] ", tc.muted), ("gpu ", tc.muted), ("entire", tc.fg)];
    let width: usize = gpu_mode.iter().map(|(text, _)| text.chars().count()).sum();
    if line_width > 0 && line_width + width > inner.width as usize {
        settings_lines.push(Vec::new());
    }
    if let Some(line) = settings_lines.last_mut() {
        for (text, color) in gpu_mode {
            line.push(Span::styled(text, Style::default().fg(color)));
        }
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            // Family, cluster, the settings lines, and the border.
            Constraint::Length(3 + settings_lines.len() as u16),
            Constraint::Min(0),
            Constraint::Length(3),
        ])
        .split(inner);

    let mut header_lines = vec![Line::from(family_spans), cluster_line];
    header_lines.extend(settings_lines.into_iter().map(Line::from));
    let header = Paragraph::new(header_lines).block(
        Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::default().fg(tc.border)),
    );
    frame.render_widget(header, rows[0]);

    // Body: ranking and grid, or the reason there is nothing to show.
    if let Some(err) = &app.cluster_plan_error {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("  {}", err),
                Style::default().fg(tc.warning),
            )))
            .wrap(Wrap { trim: false }),
            rows[1],
        );
    } else if app.cluster_plan_variants().is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "  Press / and type a model name to rank its variants against the cluster.",
                Style::default().fg(tc.muted),
            ))),
            rows[1],
        );
    } else {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
            .split(rows[1]);
        draw_cluster_ranking(frame, app, body[0], tc);
        draw_cluster_gpu_grid(frame, app, body[1], tc);
    }

    draw_cluster_model_picker(frame, app, inner, tc);

    // Footer: the selected variant's memory pool and session capacity.
    let footer_line = match app.cluster_plan_selected() {
        Some(variant) => {
            let conc = &variant.concurrency;
            let capacity = match conc.ladder.first() {
                Some(slot) => format!(
                    "{} sessions @ {}",
                    slot.max_sessions,
                    crate::fmt_context_short(slot.effective_context)
                ),
                None => "no session capacity".to_string(),
            };
            // `--users N` in the CLI: how far the context can go with N
            // sessions running at once on this variant.
            // Replicas of the selected row, when replicas are laid out.
            let replicas = app
                .cluster_plan_selected_packing()
                .map(|(packing, _)| packing.replicas.len())
                .or_else(|| {
                    app.cluster_plan_placement()
                        .and_then(|p| p.workloads.get(app.cluster_plan_cursor))
                        .map(|w| w.replicas.len())
                });
            let (per, across) = match replicas {
                Some(count) => (
                    " per replica",
                    conc.ladder.first().map_or(String::new(), |slot| {
                        format!(
                            " · {} across {} replica{}",
                            u64::from(slot.max_sessions) * count as u64,
                            count,
                            if count == 1 { "" } else { "s" }
                        )
                    }),
                ),
                None => ("", String::new()),
            };
            let users = match app.cluster_plan_users {
                None => String::new(),
                Some(u) => {
                    let noun = if u == 1 { "user" } else { "users" };
                    match conc.max_context_for(u) {
                        Some(c) => format!(" · {u} {noun} up to {}", crate::fmt_context_short(c)),
                        None => format!(" · {u} {noun}: no listed context fits"),
                    }
                }
            };
            Line::from(Span::styled(
                format!(
                    "  {} · pool {:.0} GB{per} · weights {:.0} GB resident · {}{per}{}{}",
                    variant.precision.label(),
                    conc.pool_gb,
                    conc.weights_resident_gb,
                    capacity,
                    across,
                    users
                ),
                Style::default().fg(tc.fg),
            ))
        }
        None => Line::from(Span::styled(
            "  / search for a model · a add another to share the GPUs · Tab, then ←/→, change a setting",
            Style::default().fg(tc.muted),
        )),
    };
    let footer = Paragraph::new(footer_line).block(
        Block::default()
            .borders(Borders::TOP)
            .border_style(Style::default().fg(tc.border)),
    );
    frame.render_widget(footer, rows[2]);
}

/// Ranked variants of the planned family, one row per served precision.
fn draw_cluster_ranking(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let packings = app.cluster_plan_packings();
    let placement = app.cluster_plan_placement();
    let last_column = if packings.is_empty() && placement.is_none() {
        "Memory"
    } else {
        "Replicas"
    };
    let first_column = if placement.is_some() {
        "Served"
    } else {
        "Precision"
    };
    let header = Row::new(
        [first_column, "Repo", "Fit", "Layout", last_column]
            .into_iter()
            .map(|h| {
                Cell::from(h).style(
                    Style::default()
                        .fg(tc.accent_secondary)
                        .add_modifier(Modifier::BOLD),
                )
            }),
    );

    let rows: Vec<Row> = app
        .cluster_plan_variants()
        .iter()
        .enumerate()
        .map(|(row, variant)| {
            let fit = &variant.fit;
            // One copy: the memory it needs. Replicas: how many fit.
            let placed = placement.and_then(|p| p.workloads.get(row));
            let last = match (placed, packings.get(row)) {
                (Some(w), _) => match w.requested {
                    Some(n) => format!("{} of {}", w.replicas.len(), n),
                    None => format!("{} (max)", w.replicas.len()),
                },
                (None, Some((packing, _))) => format!("× {}", packing.replicas.len()),
                (None, None) => format!("{:.0} GB", fit.memory_required_gb),
            };
            // Several models: each row carries its letter in its colour.
            let first = match placed {
                Some(_) => Cell::from(Line::from(vec![
                    Span::styled(
                        format!("{} ", placement_letter(row)),
                        Style::default()
                            .fg(replica_color(row))
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(variant.precision.label()),
                ])),
                None => Cell::from(variant.precision.label()),
            };
            let layout = match (fit.tp_size, fit.pp_size) {
                (Some(tp), Some(pp)) if pp > 1 => format!("TP{} PP{}", tp, pp),
                (Some(tp), _) => format!("TP{}", tp),
                _ => "-".to_string(),
            };
            Row::new(vec![
                first,
                Cell::from(fit.model.name.clone()),
                Cell::from(fit.fit_text().to_string())
                    .style(Style::default().fg(fit_color(fit.fit_level, tc))),
                Cell::from(layout),
                Cell::from(last),
            ])
        })
        .collect();

    let widths = [
        Constraint::Length(9),
        Constraint::Min(16),
        Constraint::Length(9),
        Constraint::Length(10),
        Constraint::Length(9),
    ];
    // Same selection treatment as the main model table: a highlight band,
    // bold text and a `▶` marker, so the selected row reads without relying
    // on the theme's colours alone. The text colour (not an accent) keeps the
    // contrast high on light and dark themes. The highlight also overrides the
    // cell colours, so the whole row uses the text colour.
    let table = Table::new(rows, widths)
        .header(header)
        .block(
            Block::default()
                .borders(Borders::RIGHT)
                .border_style(Style::default().fg(tc.border))
                .title(if placement.is_some() {
                    " Models "
                } else {
                    " Ranked variants "
                }),
        )
        .row_highlight_style(
            Style::default()
                .fg(tc.fg)
                .bg(tc.highlight_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▶ ")
        .highlight_spacing(ratatui::widgets::HighlightSpacing::Always);
    // Selection is local to this frame; the cursor itself lives on `App`.
    let mut state = TableState::default().with_selected(Some(app.cluster_plan_cursor));
    frame.render_stateful_widget(table, area, &mut state);
}

/// One line per node, one 2-cell block per GPU slot. The selected variant's
/// shard is drawn bold in the accent color, so moving the cursor visibly
/// moves the overlay.
fn draw_cluster_gpu_grid(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let Some(cluster) = app.cluster_plan_cluster() else {
        return;
    };
    if let Some(placement) = app.cluster_plan_placement() {
        draw_cluster_placement_grid(frame, cluster, placement, area, tc);
        return;
    }
    if let Some((packing, narrower)) = app.cluster_plan_selected_packing() {
        draw_cluster_replica_grid(frame, cluster, packing, narrower.as_deref(), area, tc);
        return;
    }
    let layout = app
        .cluster_plan_selected()
        .map(|v| (v.fit.tp_size.unwrap_or(1), v.fit.pp_size.unwrap_or(1)));

    let mut lines: Vec<Line> = cluster_grid_rows(cluster, layout)
        .into_iter()
        .map(|(hostname, cells)| {
            let name: String = hostname.chars().take(14).collect();
            let mut spans = vec![Span::styled(
                format!("{:<14} ", name),
                Style::default().fg(tc.fg),
            )];
            for cell in cells {
                let style = match cell {
                    GridCellState::Free => Style::default().fg(tc.good),
                    GridCellState::OccupiedElsewhere => Style::default().fg(tc.muted),
                    GridCellState::Selected => {
                        Style::default().fg(tc.accent).add_modifier(Modifier::BOLD)
                    }
                };
                spans.push(Span::styled("██", style));
                spans.push(Span::raw(" "));
            }
            Line::from(spans)
        })
        .collect();

    if occupancy_unknown(cluster) {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            OCCUPANCY_UNKNOWN,
            Style::default().fg(tc.muted),
        )));
    }

    let title = match layout {
        Some((tp, pp)) => format!(" GPUs · TP={} PP={} ", tp, pp),
        None => " GPUs ".to_string(),
    };
    let block = Block::default()
        .borders(Borders::NONE)
        .title(title)
        .title_style(Style::default().fg(tc.muted));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

/// The GPU grid with replicas laid out: each replica's GPUs carry its number
/// on its own colour, with the placement summary underneath.
fn draw_cluster_replica_grid(
    frame: &mut Frame,
    cluster: &llmfit_core::cluster::ClusterConfig,
    packing: &llmfit_core::placement::Packing,
    narrower: Option<&str>,
    area: Rect,
    tc: &ThemeColors,
) {
    let mut lines: Vec<Line> = cluster_replica_rows(cluster, packing)
        .into_iter()
        .map(|(hostname, cells)| {
            let name: String = hostname.chars().take(14).collect();
            let mut spans = vec![Span::styled(
                format!(" {:<14} ", name),
                Style::default().fg(tc.fg),
            )];
            for cell in cells {
                spans.push(match cell {
                    ReplicaCell::Replica(index) => Span::styled(
                        format!("{:>2}", (index + 1) % 100),
                        // Reversed: the colour fills the cell and the
                        // number takes the terminal background, which
                        // contrasts on light and dark themes alike.
                        Style::default()
                            .fg(replica_color(index))
                            .add_modifier(Modifier::BOLD | Modifier::REVERSED),
                    ),
                    ReplicaCell::Free => Span::styled("░░", Style::default().fg(tc.good)),
                    ReplicaCell::OccupiedElsewhere => {
                        Span::styled("▒▒", Style::default().fg(tc.muted))
                    }
                });
                spans.push(Span::raw(" "));
            }
            Line::from(spans)
        })
        .collect();

    let shape = packing.shape;
    let free: usize = packing.free.iter().map(|g| g.gpus.len()).sum();
    let plural = |n: usize| if n == 1 { "" } else { "s" };
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(
            format!(
                " {} replica{} placed",
                packing.replicas.len(),
                plural(packing.replicas.len())
            ),
            Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                " · {} GPU{} each · {} GPU{} free",
                shape.gpus(),
                plural(shape.gpus() as usize),
                free,
                plural(free)
            ),
            Style::default().fg(tc.fg),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled(
            " 1 ",
            Style::default()
                .fg(replica_color(0))
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ),
        Span::styled(" replica number   ", Style::default().fg(tc.muted)),
        Span::styled("░░", Style::default().fg(tc.good)),
        Span::styled(" free   ", Style::default().fg(tc.muted)),
        Span::styled("▒▒", Style::default().fg(tc.muted)),
        Span::styled(" held by other pods", Style::default().fg(tc.muted)),
    ]));
    lines.push(Line::from(""));
    if packing.cross_node_tp {
        lines.push(Line::from(Span::styled(
            format!(
                " {} is wider than any node: each replica spans nodes, and the speed estimate does not model the interconnect.",
                shape.label()
            ),
            Style::default().fg(tc.warning),
        )));
    }
    if occupancy_unknown(cluster) {
        lines.push(Line::from(Span::styled(
            format!(" {OCCUPANCY_UNKNOWN}"),
            Style::default().fg(tc.warning),
        )));
    }
    if let Some(why) = &packing.shortfall {
        lines.push(Line::from(Span::styled(
            format!(" Next: {why}"),
            Style::default().fg(tc.muted),
        )));
    }
    if let Some(narrower) = narrower {
        lines.push(Line::from(Span::styled(
            format!(" Narrower: {narrower}"),
            Style::default().fg(tc.muted),
        )));
    }

    let block = Block::default()
        .borders(Borders::NONE)
        .title(format!(" GPUs · replicas at {} ", shape.label()))
        .title_style(Style::default().fg(tc.muted));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

/// The letter a model is drawn with when several are placed: A, B, C, ...
fn placement_letter(index: usize) -> char {
    char::from(b'A' + (index % 26) as u8)
}

/// Per-node GPU cells when several models are placed: `(model, replica)`
/// for a used GPU (both counted from 0). Pure, like [`cluster_grid_rows`].
#[allow(clippy::type_complexity)]
fn cluster_placement_rows(
    cluster: &llmfit_core::cluster::ClusterConfig,
    placement: &llmfit_core::placement::MultiPacking,
) -> Vec<(String, Vec<Result<(usize, usize), ReplicaCell>>)> {
    cluster
        .nodes
        .iter()
        .map(|node| {
            let total = node.allocatable_gpu_count.unwrap_or(node.gpu_count);
            let mut cells: Vec<Result<(usize, usize), ReplicaCell>> = (0..total)
                .map(|i| {
                    Err(if i < node.gpu_count {
                        ReplicaCell::Free
                    } else {
                        ReplicaCell::OccupiedElsewhere
                    })
                })
                .collect();
            for (model, workload) in placement.workloads.iter().enumerate() {
                for (replica, group) in workload.replicas.iter().enumerate() {
                    if group.hostname != node.hostname {
                        continue;
                    }
                    for &gpu in &group.gpus {
                        if let Some(cell) = cells.get_mut(gpu as usize) {
                            *cell = Ok((model, replica));
                        }
                    }
                }
            }
            (node.hostname.clone(), cells)
        })
        .collect()
}

/// The GPU grid with several models placed: each GPU carries its model's
/// letter and replica number on the model's colour.
fn draw_cluster_placement_grid(
    frame: &mut Frame,
    cluster: &llmfit_core::cluster::ClusterConfig,
    placement: &llmfit_core::placement::MultiPacking,
    area: Rect,
    tc: &ThemeColors,
) {
    let mut grid: Vec<Line> = Vec::new();
    for (hostname, cells) in cluster_placement_rows(cluster, placement) {
        let name: String = hostname.chars().take(14).collect();
        let mut spans = vec![Span::styled(
            format!(" {:<14} ", name),
            Style::default().fg(tc.fg),
        )];
        for cell in cells {
            spans.push(match cell {
                Ok((model, replica)) => Span::styled(
                    format!(" {}{:<2}", placement_letter(model), replica + 1),
                    Style::default()
                        .fg(replica_color(model))
                        .add_modifier(Modifier::BOLD | Modifier::REVERSED),
                ),
                Err(ReplicaCell::OccupiedElsewhere) => {
                    Span::styled(" ▒▒ ", Style::default().fg(tc.muted))
                }
                Err(_) => Span::styled(" ░░ ", Style::default().fg(tc.good)),
            });
            spans.push(Span::raw(" "));
        }
        grid.push(Line::from(spans));
    }

    let mut lines: Vec<Line> = Vec::new();
    let replicas: usize = placement.workloads.iter().map(|w| w.replicas.len()).sum();
    let free: usize = placement.free.iter().map(|g| g.gpus.len()).sum();
    let plural = |n: usize| if n == 1 { "" } else { "s" };
    lines.push(Line::from(vec![
        Span::styled(
            format!(
                " {} model{} · {} replica{} placed",
                placement.workloads.len(),
                plural(placement.workloads.len()),
                replicas,
                plural(replicas)
            ),
            Style::default().fg(tc.fg).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" · {} GPU{} free", free, plural(free)),
            Style::default().fg(tc.fg),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled(
            " A1 ",
            Style::default()
                .fg(replica_color(0))
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ),
        Span::styled(" model and replica   ", Style::default().fg(tc.muted)),
        Span::styled("░░", Style::default().fg(tc.good)),
        Span::styled(" free   ", Style::default().fg(tc.muted)),
        Span::styled("▒▒", Style::default().fg(tc.muted)),
        Span::styled(" held by other pods", Style::default().fg(tc.muted)),
    ]));
    if occupancy_unknown(cluster) {
        lines.push(Line::from(Span::styled(
            format!(" {OCCUPANCY_UNKNOWN}"),
            Style::default().fg(tc.warning),
        )));
    }
    if placement.exact != llmfit_core::placement::ExactOutcome::Placed {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            match placement.exact {
                llmfit_core::placement::ExactOutcome::Impossible => {
                    " The requested replicas do not all fit: no assignment exists (every one was tried). Shown: the largest groups placed first."
                }
                _ => " The requested replicas were not all placed within the search limit. Shown: the largest groups placed first.",
            },
            Style::default().fg(tc.warning),
        )));
    }
    for (index, workload) in placement.workloads.iter().enumerate() {
        if let (Some(why), true) = (
            &workload.shortfall,
            free > 0 || workload.requested.is_some(),
        ) {
            lines.push(Line::from(Span::styled(
                format!(" {}: {why}", placement_letter(index)),
                Style::default().fg(tc.muted),
            )));
        }
    }

    // Lay out by the room there is. With enough rows each node gets a blank
    // row under it and the summary sits below the grid. With fewer, the
    // blank rows go. With fewer still, the summary and any refusal come
    // first, so they stay on screen and it is node rows that are cut.
    let rows = area.height.saturating_sub(1) as usize;
    let summary = lines;
    // Long summary lines wrap, so count the rows they take, not the lines.
    let summary_rows: usize = summary
        .iter()
        .map(|line| line.width().max(1).div_ceil(area.width.max(1) as usize))
        .sum();
    let mut lines: Vec<Line> = Vec::new();
    if 1 + grid.len() * 2 + summary_rows <= rows {
        lines.push(Line::from(""));
        for row in grid {
            lines.push(row);
            lines.push(Line::from(""));
        }
        lines.extend(summary);
    } else if grid.len() + 1 + summary_rows <= rows {
        lines.extend(grid);
        lines.push(Line::from(""));
        lines.extend(summary);
    } else {
        let shown = rows.saturating_sub(summary_rows + 2).min(grid.len());
        let hidden = grid.len() - shown;
        lines.extend(summary);
        lines.push(Line::from(""));
        lines.extend(grid.into_iter().take(shown));
        if hidden > 0 {
            lines.push(Line::from(Span::styled(
                format!(
                    " … {hidden} more node{} (enlarge the terminal, or `llmfit cluster place` prints them all)",
                    if hidden == 1 { "" } else { "s" }
                ),
                Style::default().fg(tc.muted),
            )));
        }
    }

    let block = Block::default()
        .borders(Borders::NONE)
        .title(" GPUs · several models, every replica on one node ")
        .title_style(Style::default().fg(tc.muted));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn draw_filter_popup(frame: &mut Frame, app: &App, tc: &ThemeColors) {
    use crate::tui_app::{AvailabilityFilter, FilterPopupField, FitFilter, UncensoredFilter};

    let area = frame.area();
    let popup_width = 56u16.min(area.width.saturating_sub(4));
    let popup_height = 21u16.min(area.height.saturating_sub(4));
    let x = area.x + (area.width.saturating_sub(popup_width)) / 2;
    let y = area.y + (area.height.saturating_sub(popup_height)) / 2;
    let popup_area = Rect::new(x, y, popup_width, popup_height);

    frame.render_widget(Clear, popup_area);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.accent_secondary))
        .style(Style::default().bg(tc.bg))
        .title(" Filter [F] ")
        .title_style(
            Style::default()
                .fg(tc.accent_secondary)
                .add_modifier(Modifier::BOLD),
        );

    let inner = block.inner(popup_area);
    frame.render_widget(block, popup_area);

    let mut lines: Vec<Line> = Vec::new();

    // Helper closures
    let label_style = |active: bool| {
        if active {
            Style::default().fg(tc.accent).bold()
        } else {
            Style::default().fg(tc.fg)
        }
    };
    let value_style = |active: bool| {
        if active {
            Style::default().fg(tc.fg).bg(tc.highlight_bg)
        } else {
            Style::default().fg(tc.muted)
        }
    };

    // Parameters (B)
    lines.push(Line::from(Span::styled(
        "  Parameters (B):",
        Style::default().fg(tc.accent).bold(),
    )));

    let is_min = app.filter_field == FilterPopupField::ParamsMin;
    let min_val = if app.filter_params_min_input.is_empty() && !is_min {
        "any".to_string()
    } else {
        app.filter_params_min_input.clone()
    };
    lines.push(Line::from(vec![
        Span::styled("    Min: ", label_style(is_min)),
        Span::styled(format!("{:<12}", min_val), value_style(is_min)),
    ]));

    let is_max = app.filter_field == FilterPopupField::ParamsMax;
    let max_val = if app.filter_params_max_input.is_empty() && !is_max {
        "any".to_string()
    } else {
        app.filter_params_max_input.clone()
    };
    lines.push(Line::from(vec![
        Span::styled("    Max: ", label_style(is_max)),
        Span::styled(format!("{:<12}", max_val), value_style(is_max)),
    ]));

    lines.push(Line::from(""));

    // Memory Usage (%)
    lines.push(Line::from(Span::styled(
        "  Memory Usage (%):",
        Style::default().fg(tc.accent).bold(),
    )));

    let is_mem_min = app.filter_field == FilterPopupField::MemPctMin;
    let mem_min_val = if app.filter_mem_pct_min_input.is_empty() && !is_mem_min {
        "any".to_string()
    } else if app.filter_mem_pct_min_input.is_empty() {
        String::new()
    } else {
        format!("{}%", app.filter_mem_pct_min_input)
    };
    lines.push(Line::from(vec![
        Span::styled("    Min: ", label_style(is_mem_min)),
        Span::styled(format!("{:<12}", mem_min_val), value_style(is_mem_min)),
    ]));

    let is_mem_max = app.filter_field == FilterPopupField::MemPctMax;
    let mem_max_val = if app.filter_mem_pct_max_input.is_empty() && !is_mem_max {
        "any".to_string()
    } else if app.filter_mem_pct_max_input.is_empty() {
        String::new()
    } else {
        format!("{}%", app.filter_mem_pct_max_input)
    };
    lines.push(Line::from(vec![
        Span::styled("    Max: ", label_style(is_mem_max)),
        Span::styled(format!("{:<12}", mem_max_val), value_style(is_mem_max)),
    ]));

    lines.push(Line::from(""));

    // Sort Direction
    lines.push(Line::from(Span::styled(
        "  Sort:",
        Style::default().fg(tc.accent).bold(),
    )));

    let is_sort = app.filter_field == FilterPopupField::SortDirection;
    let dir_text = if app.table_sort_direction_is_ascending(app.filter_sort_ascending) {
        "Ascending ↑"
    } else {
        "Descending ↓"
    };
    let sort_val_style = if is_sort {
        Style::default().fg(tc.info).bg(tc.highlight_bg)
    } else {
        Style::default().fg(tc.accent)
    };
    lines.push(Line::from(vec![
        Span::styled("    Direction:", label_style(is_sort)),
        Span::styled(format!(" {:>12}", dir_text), sort_val_style),
    ]));

    lines.push(Line::from(""));

    // Fit Filter
    lines.push(Line::from(Span::styled(
        "  Fit Filter:",
        Style::default().fg(tc.accent).bold(),
    )));

    let is_fit = app.filter_field == FilterPopupField::FitFilter;
    let fit_color = match app.fit_filter {
        FitFilter::All => tc.fg,
        FitFilter::Runnable | FitFilter::Perfect | FitFilter::TurboQuantFit => tc.good,
        FitFilter::Good => tc.warning,
        FitFilter::Marginal => tc.fit_marginal,
        FitFilter::TooTight => tc.error,
        FitFilter::Tradeoffs => tc.accent,
    };
    let fit_val_style = if is_fit {
        Style::default().fg(fit_color).bg(tc.highlight_bg)
    } else {
        Style::default().fg(fit_color)
    };
    lines.push(Line::from(vec![
        Span::styled("    Fit:", label_style(is_fit)),
        Span::styled(format!(" {:>12}", app.fit_filter.label()), fit_val_style),
    ]));

    lines.push(Line::from(""));

    // Availability Filter (installed / GGUF-available)
    lines.push(Line::from(Span::styled(
        "  Availability:",
        Style::default().fg(tc.accent).bold(),
    )));

    let is_avail = app.filter_field == FilterPopupField::Availability;
    let avail_color = match app.availability_filter {
        AvailabilityFilter::All => tc.fg,
        AvailabilityFilter::HasGguf => tc.info,
        AvailabilityFilter::Installed => tc.good,
        AvailabilityFilter::Starred => tc.accent,
    };
    let avail_val_style = if is_avail {
        Style::default().fg(avail_color).bg(tc.highlight_bg)
    } else {
        Style::default().fg(avail_color)
    };
    lines.push(Line::from(vec![
        Span::styled("    Show:", label_style(is_avail)),
        Span::styled(
            format!(" {:>12}", app.availability_filter.label()),
            avail_val_style,
        ),
    ]));

    // Uncensored Filter (abliterated / Heretic / "uncensored" repos). It shares
    // the Availability section so the popup still fits an 80x24 terminal.
    let is_unc = app.filter_field == FilterPopupField::Uncensored;
    let unc_color = match app.uncensored_filter {
        UncensoredFilter::All => tc.fg,
        UncensoredFilter::Only => tc.info,
        UncensoredFilter::Hide => tc.warning,
    };
    let unc_val_style = if is_unc {
        Style::default().fg(unc_color).bg(tc.highlight_bg)
    } else {
        Style::default().fg(unc_color)
    };
    lines.push(Line::from(vec![
        Span::styled("    Uncensored:", label_style(is_unc)),
        Span::styled(
            format!(" {:>6}", app.uncensored_filter.label()),
            unc_val_style,
        ),
    ]));

    // Footer
    lines.push(Line::from(Span::styled(
        "  Space:toggle  Ctrl-U:clear  Esc:cancel",
        Style::default().fg(tc.muted),
    )));

    let paragraph = Paragraph::new(lines);
    frame.render_widget(paragraph, inner);

    // Draw cursor for text input fields
    // Row offsets account for section headers and blank separator lines:
    //  0: "Parameters (B):"    1: Min  2: Max  3: (blank)
    //  4: "Memory Usage (%):"  5: Min  6: Max  7: (blank)
    //  8: "Sort:"              9: Direction     10: (blank)
    // 11: "Fit Filter:"       12: Fit           13: (blank)
    // 14: "Availability:"     15: Show          16: Uncensored
    // 17: footer
    let field_row: u16 = match app.filter_field {
        FilterPopupField::ParamsMin => 1,
        FilterPopupField::ParamsMax => 2,
        FilterPopupField::MemPctMin => 5,
        FilterPopupField::MemPctMax => 6,
        FilterPopupField::SortDirection => 9,
        FilterPopupField::FitFilter => 12,
        FilterPopupField::Availability => 15,
        FilterPopupField::Uncensored => 16,
    };

    // "    Min: " / "    Max: " = 9 chars label
    let label_width: u16 = 9;
    let cursor_x = inner.x + label_width + app.filter_cursor_position as u16;
    let cursor_y = inner.y + field_row;
    if cursor_x < inner.x + inner.width {
        frame.set_cursor_position((cursor_x, cursor_y));
    }
}

// ── Live inference-bench view ─────────────────────────────────────────────

fn bench_score_color(score: f64, tc: &ThemeColors) -> Color {
    if score >= 8.0 {
        tc.score_high
    } else if score >= 6.0 {
        tc.good
    } else if score >= 4.0 {
        tc.warning
    } else {
        tc.error
    }
}

fn bench_bar(score: f64, width: usize) -> String {
    let filled = ((score / 10.0) * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

fn bench_get_role_quality(
    results: &[llmfit_core::quality::ModelQualityResult],
    model: &str,
    role: &str,
) -> Option<f64> {
    results
        .iter()
        .find(|r| r.model == model)
        .and_then(|r| r.roles.iter().find(|rs| rs.role == role))
        .map(|rs| rs.quality)
}

pub(crate) fn bench_title(app: &App) -> &'static str {
    match app.bench_view_mode {
        BenchViewMode::Results => {
            if app.bench_show_detail {
                " INFERENCE BENCH: Quality Benchmarks (j/k=scroll, Enter/q=close detail) "
            } else {
                " INFERENCE BENCH: Quality Benchmarks (j/k=select, Enter=detail, r=routing) "
            }
        }
        BenchViewMode::Routing => " INFERENCE BENCH: Routing Matrix (r=results, q=back) ",
    }
}

/// Terminal cells a character takes in the bench detail pane. A tab is
/// drawn as four spaces; other control characters are dropped.
fn bench_cell_width(c: char) -> usize {
    if c == '\t' {
        4
    } else {
        unicode_width::UnicodeWidthChar::width(c).unwrap_or(0)
    }
}

/// Cut one line of text into rows of at most `width` cells, as byte ranges
/// of `line`. A row ends after its last space when it has one, so words stay
/// whole unless a single word is wider than the row.
fn bench_wrap_rows(line: &str, width: usize) -> Vec<(usize, usize)> {
    let width = width.max(1);
    let mut rows = Vec::new();
    let mut start = 0;
    let mut used = 0;
    // Byte index after the row's last space, and the cells used up to it.
    let mut last_space: Option<(usize, usize)> = None;
    for (i, c) in line.char_indices() {
        let w = bench_cell_width(c);
        // Checked again after a break at a space: what is left of the row
        // fitted without this character, not necessarily with it.
        while used + w > width && i > start {
            match last_space {
                Some((after, used_after)) if after > start => {
                    rows.push((start, after));
                    start = after;
                    used -= used_after;
                }
                _ => {
                    rows.push((start, i));
                    start = i;
                    used = 0;
                }
            }
            last_space = None;
        }
        used += w;
        if c == ' ' {
            last_space = Some((i + 1, used));
        }
    }
    rows.push((start, line.len()));
    rows
}

/// Collects the rows of the bench detail pane that are on screen: the
/// first `skip` rows are counted and not built.
struct BenchRows {
    skip: usize,
    take: usize,
    seen: usize,
    lines: Vec<Line<'static>>,
}

impl BenchRows {
    fn push(&mut self, line: impl FnOnce() -> Line<'static>) {
        if self.seen >= self.skip && self.lines.len() < self.take {
            self.lines.push(line());
        }
        self.seen += 1;
    }

    /// `text` under `prefix`, one row per wrapped line, so that every row
    /// keeps the prefix and takes exactly one row of the pane.
    fn push_text(&mut self, prefix: &'static str, text: &str, width: usize, style: Style) {
        let width = width.saturating_sub(prefix.chars().count()).max(8);
        for text_line in text.lines() {
            for (from, to) in bench_wrap_rows(text_line, width) {
                self.push(|| {
                    let shown: String = text_line[from..to]
                        .replace('\t', "    ")
                        .chars()
                        .filter(|c| !c.is_control())
                        .collect();
                    Line::from(Span::styled(format!("{prefix}{shown}"), style))
                });
            }
        }
    }
}

/// The "Full Test Rubric" section of the bench detail pane: one line per
/// test, grouped by role, each followed by what the model answered. A test
/// run in this session shows its whole response. One loaded from the cache
/// only has the preview the cache keeps, shown as `Preview:` with a trailing
/// `…` so it does not read like a response that stopped mid-sentence.
///
/// Whole responses make this section long and the view is redrawn many
/// times a second, so only the `take` rows after the first `skip` are built,
/// already wrapped to `width`.
fn bench_rubric_lines(
    app: &App,
    model: &str,
    tests: &[llmfit_core::quality::QualityResult],
    tc: &ThemeColors,
    width: usize,
    skip: usize,
    take: usize,
) -> Vec<Line<'static>> {
    let mut rows = BenchRows {
        skip,
        take,
        seen: 0,
        lines: Vec::new(),
    };
    if tests.is_empty() {
        return rows.lines;
    }
    let border = Style::default().fg(tc.border);
    let muted = Style::default().fg(tc.muted);
    let role_end = || {
        Line::from(Span::styled(
            "  └────────────────────────────────────────────────",
            border,
        ))
    };
    rows.push(|| Line::from(""));
    rows.push(|| {
        Line::from(Span::styled(
            "  ── Full Test Rubric ──",
            Style::default().fg(tc.title).add_modifier(Modifier::BOLD),
        ))
    });
    rows.push(|| Line::from(""));

    let mut current_role: &str = "";
    for (index, t) in tests.iter().enumerate() {
        if rows.lines.len() >= rows.take {
            // The pane is full: nothing below it is drawn.
            return rows.lines;
        }
        if t.role != current_role {
            if !current_role.is_empty() {
                rows.push(role_end);
            }
            current_role = &t.role;
            rows.push(|| {
                Line::from(vec![
                    Span::styled(
                        format!("  ┌─ {} ", t.role.to_uppercase()),
                        Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled("─".repeat(50), border),
                ])
            });
        }

        rows.push(|| {
            let q_color = bench_score_color(t.quality, tc);
            let status = if t.error.is_some() {
                "ERR"
            } else if t.quality >= 7.0 {
                " ✓ "
            } else if t.quality >= 4.0 {
                " ~ "
            } else {
                " ✗ "
            };
            let status_color = if t.error.is_some() {
                tc.error
            } else if t.quality >= 7.0 {
                tc.good
            } else if t.quality >= 4.0 {
                tc.warning
            } else {
                tc.error
            };
            Line::from(vec![
                Span::styled(
                    format!("  │  {:<28}", t.test_name),
                    Style::default().fg(tc.fg),
                ),
                Span::styled(status, Style::default().fg(status_color)),
                Span::styled(
                    format!("  Q:{:>4.1}", t.quality),
                    Style::default().fg(q_color),
                ),
                Span::styled(format!("  {:>6.1}t/s", t.tok_per_sec), muted),
                Span::styled(format!("  {:>5.1}s", t.wall_time_sec), muted),
            ])
        });

        if let Some(e) = &t.error {
            rows.push_text(
                "  │      ",
                &format!("Error: {e}"),
                width,
                Style::default().fg(tc.error),
            );
            continue;
        }
        // A preview shorter than the limit is the whole response already.
        let whole = app
            .bench_full_response(model, index, &t.response_preview)
            .or_else(|| {
                (t.response_preview.chars().count() < crate::tui_app::BENCH_PREVIEW_CHARS)
                    .then_some(t.response_preview.as_str())
            });
        match whole {
            Some(response) if !response.trim().is_empty() => {
                rows.push(|| Line::from(Span::styled("  │      Response:", muted)));
                rows.push_text("  │        ", response.trim_end(), width, muted);
            }
            Some(_) => {}
            None => {
                let one_line: String = t
                    .response_preview
                    .chars()
                    .map(|c| if c.is_control() { ' ' } else { c })
                    .collect();
                rows.push_text("  │      ", &format!("Preview: {one_line}…"), width, muted);
            }
        }
    }
    rows.push(role_end);
    rows.lines
}

fn draw_bench(frame: &mut Frame, app: &App, area: Rect, tc: &ThemeColors) {
    let title = bench_title(app);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(tc.border))
        .title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    // Spinner frames for running state
    let spinner_frames = [
        "\u{280b}", "\u{2819}", "\u{2839}", "\u{2838}", "\u{283c}", "\u{2834}", "\u{2826}",
        "\u{2827}", "\u{2807}", "\u{280f}",
    ];
    let spinner_char = spinner_frames[app.tick_count as usize % spinner_frames.len()];

    match app.bench_view_mode {
        BenchViewMode::Results => {
            // Progress line on top, then table (+ optional detail below)
            let progress_height = 1;
            let progress_area = Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: progress_height.min(inner.height),
            };
            // ── Progress line ──
            let spinner_display = if app.bench_running || app.bench_discovering() {
                format!("{} ", spinner_char)
            } else {
                "✓ ".to_string()
            };
            let progress_text = if app.bench_running && app.bench_tests_total > 0 {
                let pct =
                    (app.bench_tests_done as f64 / app.bench_tests_total as f64 * 100.0) as usize;
                format!(
                    " {}{} [{}/{}] {}%",
                    spinner_display,
                    app.bench_progress,
                    app.bench_tests_done,
                    app.bench_tests_total,
                    pct
                )
            } else {
                format!(" {}{}", spinner_display, app.bench_progress)
            };
            let progress_line = Paragraph::new(Line::from(Span::styled(
                progress_text,
                Style::default().fg(if app.bench_running {
                    tc.warning
                } else {
                    tc.good
                }),
            )));
            frame.render_widget(progress_line, progress_area);

            // ── Split remaining area: table top, detail bottom ──
            let (table_area, detail_area) = bench_results_layout(area, app.bench_show_detail);

            // ── Build Table widget ──
            if app.bench_model_status.is_empty() && !app.bench_running {
                // While discovery runs, the progress line says so.
                let text = if app.bench_discovering() {
                    ""
                } else {
                    "  Start a provider and press I: ollama pull <model>, load one in LM Studio, \
                     or serve one with vLLM, MLX or llama-server"
                };
                let empty_msg = Paragraph::new(Span::styled(text, Style::default().fg(tc.muted)))
                    .wrap(Wrap { trim: false });
                frame.render_widget(empty_msg, table_area);
            } else {
                let header_style = Style::default().fg(tc.fg).add_modifier(Modifier::BOLD);
                let header = Row::new(vec![
                    Cell::from(""),
                    Cell::from("Model"),
                    Cell::from("Roles"),
                    Cell::from("Quality"),
                    Cell::from("Speed"),
                    Cell::from("Comp"),
                    Cell::from("Tools"),
                    Cell::from("Agent"),
                    Cell::from("Current"),
                    Cell::from(""),
                ])
                .style(header_style)
                .height(1)
                .bottom_margin(0);

                let selected_row = app.bench_selected_row;
                let selected_style = Style::default()
                    .bg(tc.highlight_bg)
                    .fg(tc.fg)
                    .add_modifier(Modifier::BOLD);

                let agentic_roles_list = [
                    "tool-calling",
                    "structured-output",
                    "code-editing",
                    "error-recovery",
                    "planning",
                    "long-context",
                ];

                // Keep only the rows that fit in the current table. The
                // viewport follows selection because drawing is stateless.
                let viewport = model_table_viewport(
                    app.bench_model_status.len(),
                    app.bench_selected_row,
                    app.bench_table_offset,
                    usize::from(table_area.height.saturating_sub(1)),
                    true,
                );
                let rows: Vec<Row> = app.bench_model_status[viewport.clone()]
                    .iter()
                    .enumerate()
                    .map(|(local_i, ms)| {
                        let i = viewport.start + local_i;
                        let result = app.bench_results.iter().find(|r| r.model == ms.name);

                        let marker = if i == selected_row { "▶" } else { " " };

                        let roles_str = format!("{}/{}", ms.roles_done, ms.roles_total);
                        let roles_color = if ms.roles_done > 0 { tc.info } else { tc.muted };

                        let q_str = result
                            .map(|r| format!("{:.1}", r.overall_quality))
                            .unwrap_or_else(|| "—".into());
                        let q_color = result
                            .map(|r| bench_score_color(r.overall_quality, tc))
                            .unwrap_or(tc.muted);

                        let s_str = result
                            .map(|r| format!("{:.1}t/s", r.overall_speed))
                            .unwrap_or_else(|| "—".into());

                        let c_str = result
                            .map(|r| format!("{:.1}", r.overall_composite))
                            .unwrap_or_else(|| "—".into());
                        let c_color = result
                            .map(|r| bench_score_color(r.overall_composite, tc))
                            .unwrap_or(tc.muted);

                        let tools_str =
                            bench_get_role_quality(&app.bench_results, &ms.name, "tool-calling")
                                .map(|v| format!("{:.1}", v))
                                .unwrap_or_else(|| "—".into());
                        let tools_color =
                            bench_get_role_quality(&app.bench_results, &ms.name, "tool-calling")
                                .map(|v| bench_score_color(v, tc))
                                .unwrap_or(tc.muted);

                        let agent_val = result.and_then(|r| {
                            let scores: Vec<f64> = r
                                .roles
                                .iter()
                                .filter(|rs| agentic_roles_list.contains(&rs.role.as_str()))
                                .map(|rs| rs.composite)
                                .collect();
                            if scores.is_empty() {
                                None
                            } else {
                                Some(scores.iter().sum::<f64>() / scores.len() as f64)
                            }
                        });
                        let agent_str = agent_val
                            .map(|v| format!("{:.1}", v))
                            .unwrap_or_else(|| "—".into());
                        let agent_color = agent_val
                            .map(|v| bench_score_color(v, tc))
                            .unwrap_or(tc.muted);

                        let skipped = app.bench_skipped.contains(&ms.name);
                        let current = if ms.state == crate::tui_app::BenchModelState::Running {
                            ms.current_role.clone()
                        } else if !app.bench_is_served(&ms.name) {
                            "not running".into()
                        } else if skipped {
                            "skipped".into()
                        } else if ms.state == crate::tui_app::BenchModelState::Complete {
                            "done".into()
                        } else {
                            String::new()
                        };
                        let current_color = if ms.state == crate::tui_app::BenchModelState::Running
                        {
                            tc.accent
                        } else {
                            tc.muted
                        };

                        let status_icon = match ms.state {
                            _ if skipped => "-".to_string(),
                            crate::tui_app::BenchModelState::Pending => "⏳".to_string(),
                            crate::tui_app::BenchModelState::Running => spinner_char.to_string(),
                            crate::tui_app::BenchModelState::Complete => "✓".to_string(),
                            crate::tui_app::BenchModelState::Error => "✗".to_string(),
                        };
                        let status_color = match ms.state {
                            _ if skipped => tc.muted,
                            crate::tui_app::BenchModelState::Complete => tc.good,
                            crate::tui_app::BenchModelState::Running => tc.accent,
                            crate::tui_app::BenchModelState::Error => tc.error,
                            _ => tc.muted,
                        };

                        let row_style = if i == selected_row {
                            selected_style
                        } else {
                            Style::default()
                        };

                        Row::new(vec![
                            Cell::from(Span::styled(
                                marker,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(tc.accent)
                                },
                            )),
                            Cell::from(Span::styled(
                                ms.name.clone(),
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(tc.fg)
                                },
                            )),
                            Cell::from(Span::styled(
                                roles_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(roles_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                q_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(q_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                s_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(tc.accent)
                                },
                            )),
                            Cell::from(Span::styled(
                                c_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(c_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                tools_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(tools_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                agent_str,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(agent_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                current,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(current_color)
                                },
                            )),
                            Cell::from(Span::styled(
                                status_icon,
                                if i == selected_row {
                                    selected_style
                                } else {
                                    Style::default().fg(status_color)
                                },
                            )),
                        ])
                        .style(row_style)
                    })
                    .collect();

                let widths = [
                    Constraint::Length(2),
                    Constraint::Min(18),
                    Constraint::Length(6),
                    Constraint::Length(7),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(5),
                    Constraint::Length(5),
                    Constraint::Length(12),
                    Constraint::Length(3),
                ];

                let table = Table::new(rows, widths)
                    .header(header)
                    .row_highlight_style(selected_style)
                    .highlight_symbol("▶ ");

                frame.render_widget(table, table_area);
            }

            // ── Detail pane (when open) ──
            if let Some(det_area) = detail_area
                && let Some(ms) = app.bench_model_status.get(app.bench_selected_row)
            {
                let result = app.bench_results.iter().find(|r| r.model == ms.name);

                let mut detail_lines: Vec<Line> = Vec::new();
                // The tests listed under the summary, with the model they
                // belong to.
                let mut rubric: Option<(&str, &[llmfit_core::quality::QualityResult])> = None;

                if let Some(result) = result {
                    detail_lines.push(Line::from(vec![
                        Span::styled("  Model: ", Style::default().fg(tc.muted)),
                        Span::styled(
                            &result.model,
                            Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                    detail_lines.push(Line::from(Span::styled(
                        format!(
                            "  Overall: Q:{:.1}  S:{:.1} t/s  C:{:.1}  |  Tests: {}  Roles: {}",
                            result.overall_quality,
                            result.overall_speed,
                            result.overall_composite,
                            result.test_results.len(),
                            result.roles.len()
                        ),
                        Style::default().fg(tc.fg),
                    )));
                    detail_lines.push(Line::from(""));

                    // ── Role summary table ──
                    let bold_style = Style::default().fg(tc.fg).add_modifier(Modifier::BOLD);
                    detail_lines.push(Line::from(vec![
                        Span::styled("  ", Style::default()),
                        Span::styled(format!("{:<16}", "Role"), bold_style),
                        Span::styled(format!("{:>5}", "Qual"), bold_style),
                        Span::styled(format!("{:>9}", "Speed"), bold_style),
                        Span::styled(format!("{:>7}", "Comp"), bold_style),
                        Span::styled(format!("{:>8}", "TTFT"), bold_style),
                        Span::styled("  Bar", bold_style),
                    ]));
                    detail_lines.push(Line::from(Span::styled(
                        format!("  {}", "─".repeat(60)),
                        Style::default().fg(tc.border),
                    )));

                    for rs in &result.roles {
                        let q_color = bench_score_color(rs.quality, tc);
                        let c_color = bench_score_color(rs.composite, tc);
                        let bar = bench_bar(rs.composite, 15);

                        let role_tests: Vec<&llmfit_core::quality::QualityResult> = result
                            .test_results
                            .iter()
                            .filter(|t| t.role == rs.role)
                            .collect();
                        let avg_ttft = if role_tests.is_empty() {
                            0.0
                        } else {
                            role_tests.iter().filter_map(|t| t.ttft_ms).sum::<f64>()
                                / role_tests
                                    .iter()
                                    .filter(|t| t.ttft_ms.is_some())
                                    .count()
                                    .max(1) as f64
                        };

                        detail_lines.push(Line::from(vec![
                            Span::styled(format!("  {:<16}", rs.role), Style::default().fg(tc.fg)),
                            Span::styled(
                                format!("{:>5.1}", rs.quality),
                                Style::default().fg(q_color),
                            ),
                            Span::styled(
                                format!("{:>7.1}t/s", rs.speed),
                                Style::default().fg(tc.accent_secondary),
                            ),
                            Span::styled(
                                format!("{:>7.1}", rs.composite),
                                Style::default().fg(c_color),
                            ),
                            Span::styled(
                                if avg_ttft > 0.0 {
                                    format!("{:>6.0}ms", avg_ttft)
                                } else {
                                    format!("{:>8}", "—")
                                },
                                Style::default().fg(tc.muted),
                            ),
                            Span::styled(format!("  {}", bar), Style::default().fg(c_color)),
                        ]));
                    }

                    // ── Full test rubric grouped by role ──
                    rubric = Some((result.model.as_str(), result.test_results.as_slice()));
                } else if ms.name == app.bench_live_model && !app.bench_live_tests.is_empty() {
                    // The model in flight: the tests it has finished so far.
                    detail_lines.push(Line::from(vec![
                        Span::styled("  Model: ", Style::default().fg(tc.muted)),
                        Span::styled(
                            ms.name.as_str(),
                            Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                        ),
                    ]));
                    let done = app.bench_live_tests.len();
                    detail_lines.push(Line::from(Span::styled(
                        format!(
                            "  Running: {} {} done so far",
                            done,
                            if done == 1 { "test" } else { "tests" }
                        ),
                        Style::default().fg(tc.fg),
                    )));
                    rubric = Some((ms.name.as_str(), app.bench_live_tests.as_slice()));
                } else {
                    detail_lines.push(Line::from(Span::styled(
                        format!("  {} — pending or no results yet.", ms.name),
                        Style::default().fg(tc.muted),
                    )));
                }

                // Scrolling drops whole lines from the top. The rubric can be
                // thousands of rows of responses, so it is built for the rows
                // on screen only, instead of scrolling a paragraph that
                // would wrap everything above them on every frame.
                let scroll = app.live_bench_scroll;
                let summary_len = detail_lines.len();
                let mut visible: Vec<Line> = detail_lines.into_iter().skip(scroll).collect();
                if let Some((model, tests)) = rubric {
                    visible.extend(bench_rubric_lines(
                        app,
                        model,
                        tests,
                        tc,
                        det_area.width as usize,
                        scroll.saturating_sub(summary_len),
                        det_area.height as usize,
                    ));
                }
                let paragraph = Paragraph::new(visible).wrap(Wrap { trim: false });
                frame.render_widget(paragraph, det_area);
            }
        }

        BenchViewMode::Routing => {
            let mut lines: Vec<Line> = Vec::new();

            // Progress line at top
            let spinner_display = if app.bench_running || app.bench_discovering() {
                format!("{} ", spinner_char)
            } else {
                "✓ ".to_string()
            };
            let progress_text = if app.bench_running && app.bench_tests_total > 0 {
                let pct =
                    (app.bench_tests_done as f64 / app.bench_tests_total as f64 * 100.0) as usize;
                format!(
                    " {}{} [{}/{}] {}%",
                    spinner_display,
                    app.bench_progress,
                    app.bench_tests_done,
                    app.bench_tests_total,
                    pct
                )
            } else {
                format!(" {}{}", spinner_display, app.bench_progress)
            };
            lines.push(Line::from(Span::styled(
                progress_text,
                Style::default().fg(if app.bench_running {
                    tc.warning
                } else {
                    tc.good
                }),
            )));
            lines.push(Line::from(""));

            if app.bench_routing.is_empty() {
                let msg = if app.bench_running {
                    "  Waiting for results to compute routing..."
                } else {
                    "  No routing data. Need at least one benchmark result."
                };
                lines.push(Line::from(Span::styled(msg, Style::default().fg(tc.muted))));
            } else {
                lines.push(Line::from(Span::styled(
                    "  Role              Best Model                       Quality  Speed   Comp",
                    Style::default().fg(tc.muted),
                )));
                lines.push(Line::from(Span::styled(
                    "  ─────────────────────────────────────────────────────────────────────────",
                    Style::default().fg(tc.muted),
                )));

                for rec in &app.bench_routing {
                    let c_color = bench_score_color(rec.composite, tc);
                    lines.push(Line::from(vec![
                        Span::styled(format!("  {:<18}", rec.role), Style::default().fg(tc.fg)),
                        Span::styled(format!("{:<33}", rec.model), Style::default().fg(tc.accent)),
                        Span::styled(
                            format!("{:>5.1}", rec.quality),
                            Style::default().fg(bench_score_color(rec.quality, tc)),
                        ),
                        Span::styled(
                            format!("  {:>5.1}", rec.speed),
                            Style::default().fg(tc.muted),
                        ),
                        Span::styled(
                            format!("  {:>5.1}", rec.composite),
                            Style::default().fg(c_color),
                        ),
                    ]));
                }

                // Runner-ups
                if !app.bench_runner_ups.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "  Runner-ups:",
                        Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                    )));
                    for rec in &app.bench_runner_ups {
                        let note = rec
                            .note
                            .as_deref()
                            .map(|n| format!("  ({})", n))
                            .unwrap_or_default();
                        lines.push(Line::from(vec![
                            Span::styled(format!("  {:<18}", rec.role), Style::default().fg(tc.fg)),
                            Span::styled(
                                format!("{:<33}", rec.model),
                                Style::default().fg(tc.muted),
                            ),
                            Span::styled(
                                format!("{:>5.1}", rec.quality),
                                Style::default().fg(bench_score_color(rec.quality, tc)),
                            ),
                            Span::styled(
                                format!("  {:>5.1}", rec.speed),
                                Style::default().fg(tc.muted),
                            ),
                            Span::styled(
                                format!("  {:>5.1}", rec.composite),
                                Style::default().fg(bench_score_color(rec.composite, tc)),
                            ),
                            Span::styled(note, Style::default().fg(tc.warning)),
                        ]));
                    }
                }

                // Amplifier YAML snippet
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "  -- Amplifier YAML --",
                    Style::default().fg(tc.accent).add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(Span::styled(
                    "  routing:",
                    Style::default().fg(tc.fg),
                )));
                for (provider, models) in app.bench_routing_by_provider() {
                    lines.push(Line::from(Span::styled(
                        format!("    {provider}:"),
                        Style::default().fg(tc.fg),
                    )));
                    for (role, model) in models {
                        lines.push(Line::from(Span::styled(
                            format!("      {role}: {model}"),
                            Style::default().fg(tc.fg),
                        )));
                    }
                }
            }

            let scroll = app.live_bench_scroll as u16;
            let paragraph = Paragraph::new(lines)
                .scroll((scroll, 0))
                .wrap(Wrap { trim: false });
            frame.render_widget(paragraph, inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_counts_are_short_in_the_table_and_full_in_the_detail_view() {
        for (count, short, full) in [
            (0, "0", "0"),
            (337, "337", "337"),
            (999, "999", "999"),
            (1_000, "1.0K", "1,000"),
            (9_949, "9.9K", "9,949"),
            (9_950, "10K", "9,950"),
            (34_210, "34K", "34,210"),
            (999_499, "999K", "999,499"),
            (999_500, "1.0M", "999,500"),
            (1_234_567, "1.2M", "1,234,567"),
            (37_144_735, "37M", "37,144,735"),
        ] {
            assert_eq!(compact_count(count), short);
            assert_eq!(grouped_count(count), full);
        }
    }

    #[test]
    fn downloads_column_shows_only_when_every_column_has_its_full_width() {
        let columns_at = |width| model_table_columns(Rect::new(0, 0, width, 10));
        assert_eq!(columns_at(DOWNLOADS_MIN_TABLE_WIDTH - 1).len(), 15);
        let columns = columns_at(DOWNLOADS_MIN_TABLE_WIDTH);
        assert_eq!(columns.len(), 16);
        for (i, (column, constraint)) in columns.iter().zip(&MODEL_TABLE_WIDTHS).enumerate() {
            let (Constraint::Length(full) | Constraint::Min(full)) = *constraint else {
                panic!("unexpected constraint for column {i}: {constraint:?}");
            };
            assert_eq!(column.width, full, "column {i}");
        }
    }

    #[test]
    fn engine_column_fits_declared_engine_labels() {
        assert_eq!(engine_column_width(["ollama", "llama.cpp"].into_iter()), 12);
        assert_eq!(engine_column_width(std::iter::empty()), 12);
        assert_eq!(
            engine_column_width(["vllm", "capy-flash 0.16.0"].into_iter()),
            17
        );
        assert_eq!(
            engine_column_width(["x".repeat(40).as_str()].into_iter()),
            24
        );
    }

    #[test]
    fn detail_vram_by_context_matches_untied_gguf_gpu_fit() {
        use llmfit_core::fit::RunMode;
        use llmfit_core::hardware::GpuBackend;
        use llmfit_core::models::ModelDatabase;

        let mut model = ModelDatabase::embedded()
            .get_all_models()
            .iter()
            .find(|model| model.name == "Qwen/Qwen3.8-27B")
            .expect("catalog model")
            .clone();
        model.tie_word_embeddings = Some(false);
        // At 16K the GPU footprint is just over 18.2 GB. Only the
        // discounted estimate fits in 18.7 GB of RAM. The full model does not.
        let specs = SystemSpecs {
            total_ram_gb: 18.7,
            available_ram_gb: 18.7,
            total_cpu_cores: 8,
            cpu_name: "Test CPU".into(),
            has_gpu: true,
            gpu_vram_gb: Some(18.2),
            total_gpu_vram_gb: Some(18.2),
            gpu_available_gb: None,
            gpu_name: Some("Test GPU".into()),
            gpu_count: 1,
            unified_memory: false,
            backend: GpuBackend::Vulkan,
            gpus: Vec::new(),
            cluster_mode: false,
            cluster_node_count: 0,
            cluster_node_gpu_counts: Vec::new(),
        };
        let fit = ModelFit::analyze_with_context_limit(&model, &specs, Some(8192));
        assert_eq!(fit.run_mode, RunMode::Gpu);
        assert_eq!(fit.best_quant, "Q5_K_M");
        let full_8k = model.estimate_memory_gb(&fit.best_quant, 8192);
        let full_16k = model.estimate_memory_gb(&fit.best_quant, 16384);
        let expected_8k = fit.memory_required_gb;
        let expected_16k = expected_8k + (full_16k - full_8k);

        let tc = crate::theme::Theme::Default.colors();
        for (ctx, expected, color) in [
            (8192, expected_8k, tc.good),
            (16384, expected_16k, tc.error),
        ] {
            let row = detail_context_row(&fit, &specs, ctx, &tc);
            assert_eq!(
                row.spans[1].content.trim(),
                format!("{expected:.1} GB"),
                "context {ctx}"
            );
            assert_eq!(row.spans[1].style.fg, Some(color), "context {ctx}");
        }
    }

    #[test]
    fn model_viewport_matches_full_table_navigation_and_resize() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut full_state = TableState::default();
        let mut offset = 0;
        // Down/up, page jumps, last/first row, resize, and a shrinking filter.
        for (len, selected, height) in [
            (100, 0, 10),
            (100, 1, 10),
            (100, 7, 10),
            (100, 8, 10),
            (100, 50, 10),
            (100, 49, 10),
            (100, 99, 10),
            (100, 99, 20),
            (100, 99, 5),
            (100, 0, 5),
            (3, 2, 10),
            (1, 0, 10),
            (0, 0, 10),
            (100, 50, 10),
        ] {
            let mut full = Terminal::new(TestBackend::new(30, height)).expect("full table");
            let mut window = Terminal::new(TestBackend::new(30, height)).expect("window table");
            let range = model_table_viewport(len, selected, offset, usize::from(height - 3), true);
            let make_table = |range: std::ops::Range<usize>| {
                Table::new(
                    range.map(|i| Row::new([format!("Model {i}")])),
                    [Constraint::Min(10)],
                )
                .header(Row::new(["Models"]))
                .block(Block::default().borders(Borders::ALL))
                .highlight_symbol("▶ ")
                .row_highlight_style(Style::default().bg(Color::Blue))
            };
            full_state.select((len > 0).then_some(selected));
            let mut local_state = TableState::default();
            local_state.select((len > 0).then(|| selected - range.start));
            full.draw(|f| f.render_stateful_widget(make_table(0..len), f.area(), &mut full_state))
                .expect("full frame");
            window
                .draw(|f| {
                    f.render_stateful_widget(make_table(range.clone()), f.area(), &mut local_state)
                })
                .expect("window frame");
            assert_eq!(
                full.backend().buffer(),
                window.backend().buffer(),
                "len={len}, selected={selected}, height={height}"
            );
            offset = range.start;
            assert_eq!(offset, full_state.offset());
        }
    }

    /// The multi-compare view highlighted a refused (Too Tight) model's
    /// higher score as the best; only runnable models can win.
    #[test]
    fn multi_compare_best_score_ignores_too_tight_models() {
        let node = llmfit_core::cluster::ClusterNode {
            hostname: "n".to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA A100-SXM4-80GB".to_string(),
            gpu_vram_gb: 80.0,
            total_ram_gb: 256.0,
            cpu_cores: 32,
            gpu_count: 1,
            allocatable_gpu_count: Some(1),
            unified_memory: false,
            is_head: true,
            backend: Some(llmfit_core::hardware::GpuBackend::Cuda),
        };
        let specs = llmfit_core::cluster::ClusterConfig::from_nodes("10.0.0.1", vec![node])
            .to_system_specs();
        let db = llmfit_core::models::ModelDatabase::embedded();
        let base = ModelFit::analyze(&db.get_all_models()[0], &specs);
        let mut refused = base.clone();
        refused.fit_level = FitLevel::TooTight;
        refused.score = 90.0;
        let mut good = base.clone();
        good.fit_level = FitLevel::Good;
        good.score = 70.0;
        assert_eq!(best_runnable_score(&[&refused, &good]), Some(70.0));
        assert_eq!(best_runnable_score(&[&refused]), None);
    }

    #[test]
    fn model_viewport_handles_no_room_for_rows() {
        assert_eq!(model_table_viewport(0, 0, 0, 0, true), 0..0);
        assert_eq!(model_table_viewport(100, 50, 40, 0, true), 40..40);
        assert_eq!(model_table_viewport(3, 99, 99, 1, true), 2..3);
    }

    #[test]
    fn truncate_str_handles_multibyte_utf8() {
        // ASCII — no truncation needed
        assert_eq!(truncate_str("hello", 10), "hello");
        // ASCII — truncation with tilde marker
        assert_eq!(truncate_str("hello world", 5), "hell~");
        // CJK ideographs (3-byte UTF-8 each) — must not panic
        assert_eq!(truncate_str("こんにちは世界", 4), "こんに~");
        // Single emoji (4-byte UTF-8) — must not panic on byte boundary
        assert_eq!(truncate_str("🚀 hello", 4), "🚀 h~");
        // Exact max length — no truncation
        assert_eq!(truncate_str("abc", 3), "abc");
    }

    #[test]
    fn gguf_source_attributed_marks_every_selected_publisher() {
        let providers = ["Alibaba", "unsloth", "bartowski"]
            .map(String::from)
            .to_vec();
        // unsloth + bartowski selected, the model's own provider is not: both
        // publishers are why the row is in the list, so both get marked.
        let selected = vec![false, true, true];
        assert!(gguf_source_attributed(
            Some("unsloth"),
            "unsloth",
            &providers,
            &selected
        ));
        assert!(gguf_source_attributed(
            Some("unsloth"),
            "bartowski",
            &providers,
            &selected
        ));
        // A source nobody selected stays unmarked.
        assert!(!gguf_source_attributed(
            Some("unsloth"),
            "mradermacher",
            &providers,
            &selected
        ));
        // Own provider selected: the row is there on its own merit, mark nothing.
        assert!(!gguf_source_attributed(
            None,
            "unsloth",
            &providers,
            &vec![true, true, true]
        ));
    }

    #[test]
    fn provider_cell_leaves_unmatched_rows_untouched() {
        assert_eq!(
            provider_cell("Alibaba", None, PROVIDER_COL_WIDTH),
            "Alibaba"
        );
        // Long names keep rendering exactly as they did before the marker
        // existed — the terminal clips them at the column edge.
        assert_eq!(
            provider_cell("optimum-intel-internal-testing", None, PROVIDER_COL_WIDTH),
            "optimum-intel-internal-testing"
        );
    }

    #[test]
    fn gguf_marker_is_the_same_in_list_pane_and_legend() {
        let cell = provider_cell("Alibaba", Some("unsloth"), PROVIDER_COL_WIDTH);
        let pane = gguf_source_label("unsloth", true);
        assert!(cell.ends_with(GGUF_MARKER));
        assert!(pane.starts_with(GGUF_MARKER));
        assert!(gguf_marker_legend().trim_start().starts_with(GGUF_MARKER));
        // An unmatched source keeps the column aligned with a space.
        let plain = gguf_source_label("unsloth", false);
        assert!(plain.starts_with(' '));
        assert_eq!(plain.width(), pane.width());
    }

    #[test]
    fn best_quant_text_flags_an_mlx_estimate_on_a_gguf_matched_row() {
        use llmfit_core::fit::InferenceRuntime;
        assert_eq!(
            best_quant_text("mlx-8bit", InferenceRuntime::Mlx, Some("unsloth")),
            " mlx-8bit (MLX estimate; unsloth publishes GGUF for llama.cpp)"
        );
        // No GGUF match, or a llama.cpp fit: unchanged text.
        assert_eq!(
            best_quant_text("mlx-8bit", InferenceRuntime::Mlx, None),
            " mlx-8bit (for this hardware)"
        );
        assert_eq!(
            best_quant_text("Q4_K_M", InferenceRuntime::LlamaCpp, Some("unsloth")),
            " Q4_K_M (for this hardware)"
        );
    }

    #[test]
    fn inst_column_text_prefixes_star_without_widening() {
        assert_eq!(
            inst_column_text(true, false, false, None, 0, DownloadCapability::Unknown),
            " ✓"
        );
        assert_eq!(
            inst_column_text(true, true, false, None, 0, DownloadCapability::Unknown),
            "★✓"
        );
        assert_eq!(
            inst_column_text(false, true, false, None, 0, DownloadCapability::Unknown),
            "★"
        );
        assert_eq!(
            inst_column_text(false, false, false, None, 0, DownloadCapability::Unknown),
            " …"
        );
    }

    #[test]
    fn inst_column_text_keeps_download_progress_on_starred_models() {
        let percent = Some(50.0);
        let pulling = pull_indicator(percent, 0);
        let starred_pulling =
            inst_column_text(false, true, true, percent, 0, DownloadCapability::Unknown);
        assert_ne!(starred_pulling, "★");
        assert_eq!(starred_pulling, prefix_star_in_inst_column(&pulling));
        assert!(starred_pulling.starts_with('★'), "{starred_pulling}");
        assert!(
            starred_pulling.width() <= INST_COL_WIDTH,
            "{starred_pulling}"
        );
        assert_eq!(
            inst_column_text(false, false, true, percent, 0, DownloadCapability::Unknown),
            pulling
        );

        let spinning = pull_indicator(None, 0);
        let starred_spinning =
            inst_column_text(false, true, true, None, 0, DownloadCapability::Unknown);
        assert_ne!(starred_spinning, "★");
        assert_eq!(starred_spinning, prefix_star_in_inst_column(&spinning));
        assert!(
            starred_spinning.contains(spinning.trim()),
            "{starred_spinning}"
        );

        assert_ne!(
            inst_column_text(true, true, true, percent, 0, DownloadCapability::Unknown),
            "★✓"
        );
    }

    #[test]
    fn provider_cell_marks_a_gguf_match() {
        assert_eq!(
            provider_cell("Alibaba", Some("unsloth"), PROVIDER_COL_WIDTH),
            "Alibaba*"
        );
    }

    #[test]
    fn provider_cell_keeps_the_marker_inside_the_column() {
        // `NousResearch` is exactly the column width, so appending the marker
        // to the raw name would push it past the edge and lose it.
        for name in [
            "NousResearch",
            "mlx-community",
            "optimum-intel-internal-testing",
        ] {
            let cell = provider_cell(name, Some("unsloth"), PROVIDER_COL_WIDTH);
            assert_eq!(cell.chars().count(), PROVIDER_COL_WIDTH, "{}", name);
            assert!(cell.ends_with('*'), "{}", cell);
        }
    }

    #[test]
    fn visible_search_query_keeps_short_query_unchanged() {
        assert_eq!(
            visible_search_query("hello", 3, 10),
            ("hello".to_string(), 3)
        );
    }

    #[test]
    fn visible_search_query_scrolls_to_keep_end_cursor_visible() {
        assert_eq!(
            visible_search_query("abcdefghijklmnopqrstuvwxyz", 26, 8),
            ("tuvwxyz".to_string(), 7)
        );
    }

    #[test]
    fn visible_search_query_keeps_middle_cursor_visible() {
        assert_eq!(
            visible_search_query("abcdefghijklmnopqrstuvwxyz", 13, 8),
            ("ghijklm".to_string(), 7)
        );
    }

    #[test]
    fn visible_search_query_handles_multibyte_cursor_boundaries() {
        assert_eq!(
            visible_search_query("你好世界abc", "你好世界abc".len(), 5),
            ("abc".to_string(), 3)
        );

        assert_eq!(
            visible_search_query("你好世界abc", 1, 5),
            ("你好".to_string(), 0)
        );
    }

    #[test]
    fn visible_search_query_uses_terminal_cell_width() {
        assert_eq!(
            visible_search_query("ab😀cd", "ab😀cd".len(), 5),
            ("😀cd".to_string(), 4)
        );

        assert_eq!(
            visible_search_query("你好世界abc", "你好世界abc".len(), 6),
            ("界abc".to_string(), 5)
        );
        // One cell for text and one for the cursor: the final wide grapheme
        // cannot be rendered, and the click still maps to the query's end.
        assert_eq!(
            visible_search_query("你好", "你好".len(), 2),
            (String::new(), 0)
        );
        assert_eq!(search_cursor_at("你好", "你好".len(), 2, 0), "你好".len());
    }

    #[test]
    fn visible_dm_dir_input_keeps_unicode_cursor_visible() {
        let input = "/tmp/模型/一二三四";

        assert_eq!(
            visible_dm_dir_input(input, input.len(), (DM_MODELS_DIR_LABEL.len() + 8) as u16),
            ("二三四".to_string(), 6)
        );
    }

    /// Width of the detail pane's label gutter, e.g. `"  Baseline Est:"`.
    const DETAIL_LABEL_WIDTH: usize = 15;

    /// The left detail pane is 55% of the terminal minus 2 border columns. On
    /// an 80-column terminal that is 42, leaving 27 columns for a value.
    const NARROW_DETAIL_VALUE_WIDTH: usize = (80 * 55 / 100) - 2 - DETAIL_LABEL_WIDTH;

    #[test]
    fn prefill_detail_rows_report_both_figures_when_estimated() {
        let rows = prefill_detail_rows(Some(512.0), Some(16.0));
        assert_eq!(
            rows.len(),
            2,
            "expected a prefill row and a TTFT row: {rows:?}"
        );
        assert!(rows[0].0.contains("Prefill"), "row 0 mislabelled: {rows:?}");
        assert!(
            rows[0].1.contains("512"),
            "prefill throughput missing: {rows:?}"
        );
        assert!(rows[1].0.contains("TTFT"), "row 1 mislabelled: {rows:?}");
        assert!(rows[1].1.contains("16"), "TTFT value missing: {rows:?}");
    }

    #[test]
    fn prefill_detail_rows_say_not_estimated_when_either_figure_is_missing() {
        // Mirrors display.rs: prefill and TTFT are computed together from
        // gpu_compute_tflops_fp16, so a half-populated pair is still "unknown",
        // never a zero that would read as "immeasurably slow" (issue #969).
        for (prefill, ttft) in [(None, None), (Some(512.0), None), (None, Some(16.0))] {
            let rows = prefill_detail_rows(prefill, ttft);
            assert_eq!(rows.len(), 1, "unknown prefill needs one row: {rows:?}");
            assert_eq!(rows[0].1, "not estimated");
        }
    }

    #[test]
    fn prefill_detail_rows_fit_a_narrow_detail_pane() {
        // The full CLI sentence is 78 columns and would wrap here, which is
        // half of what issue #974 is about. Check implausibly large values, so
        // the budget holds for anything real hardware can produce.
        for (prefill, ttft) in [
            (Some(99_999.0), Some(99_999.0)),
            (Some(512.0), Some(16.0)),
            (None, None),
        ] {
            for (label, value) in prefill_detail_rows(prefill, ttft) {
                assert_eq!(
                    label.chars().count(),
                    DETAIL_LABEL_WIDTH,
                    "{label:?} must fill the label gutter so the pane stays aligned"
                );
                assert!(
                    value.chars().count() <= NARROW_DETAIL_VALUE_WIDTH,
                    "{value:?} is {} columns, over the {NARROW_DETAIL_VALUE_WIDTH} \
                     available in an 80-column terminal",
                    value.chars().count()
                );
            }
        }
    }

    #[test]
    fn confidence_labels_fit_a_narrow_detail_pane() {
        // The detail pane carries the full label (the table carries the short
        // code), so the widest label must still fit the narrow pane.
        for variant in [
            llmfit_core::EstimateConfidence::MeasuredLocal,
            llmfit_core::EstimateConfidence::MeasuredCommunity,
            llmfit_core::EstimateConfidence::Calibrated,
            llmfit_core::EstimateConfidence::Estimated,
            llmfit_core::EstimateConfidence::Unsupported,
        ] {
            let label = variant.label();
            assert!(
                label.chars().count() <= NARROW_DETAIL_VALUE_WIDTH,
                "{label:?} is {} columns, over the {NARROW_DETAIL_VALUE_WIDTH} \
                 available in an 80-column terminal",
                label.chars().count()
            );
        }
    }

    fn wrapped(line: &str, width: usize) -> Vec<&str> {
        bench_wrap_rows(line, width)
            .into_iter()
            .map(|(from, to)| &line[from..to])
            .collect()
    }

    #[test]
    fn bench_wrap_keeps_words_whole_and_loses_nothing() {
        let line = "the quick brown fox jumps over the lazy dog";
        let rows = wrapped(line, 10);
        assert_eq!(
            rows,
            vec![
                "the quick ",
                "brown fox ",
                "jumps ",
                "over the ",
                "lazy dog"
            ]
        );
        assert_eq!(rows.concat(), line);

        // The space a row breaks on counts in its width.
        for row in &rows {
            assert!(row.chars().count() <= 10, "{row:?}");
        }
        assert_eq!(wrapped("", 10), vec![""]);
        assert_eq!(wrapped("short", 10), vec!["short"]);
        assert_eq!(wrapped("exactly-10", 10), vec!["exactly-10"]);
    }

    #[test]
    fn bench_wrap_cuts_a_word_wider_than_the_row() {
        let line = "x".repeat(25);
        assert_eq!(
            wrapped(&line, 10),
            vec!["x".repeat(10), "x".repeat(10), "x".repeat(5)]
        );
        // After a long word, the next break is found from the new row.
        let rows = wrapped("aaaaaaaaaaaa bb cc", 5);
        assert_eq!(rows.concat(), "aaaaaaaaaaaa bb cc");
        assert_eq!(rows, vec!["aaaaa", "aaaaa", "aa ", "bb cc"]);
    }

    #[test]
    fn bench_wrap_counts_cells_not_characters() {
        // A tab is drawn as four spaces, a wide character takes two cells.
        assert_eq!(wrapped("\ta\tb", 6), vec!["\ta", "\tb"]);
        assert_eq!(wrapped("日本語日本語", 6), vec!["日本語", "日本語"]);
        // A zero width never loops: every row takes at least a character.
        assert_eq!(wrapped("ab", 0), vec!["a", "b"]);
    }

    /// Cells a row takes, as the pane draws it.
    fn cells(row: &str) -> usize {
        row.chars().map(bench_cell_width).sum()
    }

    #[test]
    fn bench_wrap_fits_the_row_left_after_a_break_at_a_space() {
        // The row breaks at its only space when the wide character comes,
        // and what is left is still too wide with it: it has to break again.
        let line = format!(" {}日x", "a".repeat(66));
        let rows = wrapped(&line, 67);
        assert_eq!(rows.concat(), line);
        assert_eq!(
            rows,
            vec![" ".to_string(), "a".repeat(66), "日x".to_string()]
        );
        for row in &rows {
            assert!(cells(row) <= 67, "{row:?}");
        }

        // The same with a tab, and no row over the width for a mix of
        // spaces, tabs and wide characters at several widths.
        let line = format!("x {}\ty", "b".repeat(8));
        for row in wrapped(&line, 10) {
            assert!(cells(row) <= 10, "{row:?}");
        }
        let mixed = "ab 日本語\tcd  efgh 語語語語 ij\t\tk lmnopqrstu v";
        for width in 2..=20 {
            let rows = wrapped(mixed, width);
            assert_eq!(rows.concat(), mixed);
            for row in rows {
                // A single character wider than the row is the only excess.
                assert!(cells(row) <= width.max(4), "{width} {row:?}");
            }
        }
    }
}

#[cfg(test)]
mod cluster_plan_grid_tests {
    use super::*;
    use llmfit_core::cluster::{ClusterConfig, ClusterNode};
    use llmfit_core::hardware::GpuBackend;

    fn node(host: &str, gpu_count: u32, allocatable: Option<u32>) -> ClusterNode {
        ClusterNode {
            hostname: host.to_string(),
            ip: "10.0.0.1".to_string(),
            gpu_name: "NVIDIA B200".to_string(),
            // What GPU Feature Discovery reports for a B200: 183359 MiB.
            gpu_vram_gb: 183_359.0 / 1024.0,
            total_ram_gb: 1024.0,
            cpu_cores: 224,
            gpu_count,
            allocatable_gpu_count: allocatable,
            unified_memory: false,
            is_head: false,
            backend: Some(GpuBackend::Cuda),
        }
    }

    /// Replicas are drawn on the GPUs the packing names; held GPUs and the
    /// free remainder keep their own marks.
    #[test]
    fn replica_grid_marks_each_replica_on_its_own_gpus() {
        use llmfit_core::placement::{NodeGpus, ReplicaRequest, ReplicaShape, pack};
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("a", 8, Some(8)), node("b", 6, Some(8))],
        );
        let nodes: Vec<NodeGpus> = cluster
            .nodes
            .iter()
            .map(|n| NodeGpus {
                hostname: n.hostname.clone(),
                gpus: n.gpu_count,
            })
            .collect();
        let packing = pack(&nodes, ReplicaShape { tp: 4, pp: 1 }, ReplicaRequest::Max);
        let rows: Vec<String> = cluster_replica_rows(&cluster, &packing)
            .iter()
            .map(|(_, cells)| {
                cells
                    .iter()
                    .map(|c| match c {
                        ReplicaCell::Replica(i) => char::from(b'1' + *i as u8),
                        ReplicaCell::Free => 'F',
                        ReplicaCell::OccupiedElsewhere => 'O',
                    })
                    .collect()
            })
            .collect();
        // The fuller node (b, 6 free) is used first, then a twice.
        assert_eq!(rows, vec!["22223333", "1111FFOO"]);
    }

    /// Several models joined by `+` are drawn with a letter per model and a
    /// replica number per GPU.
    #[test]
    fn cluster_plan_page_draws_several_models_on_one_grid() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = crate::tui_app::App::for_test(
            ClusterConfig::from_nodes("10.0.0.1", Vec::new()).to_system_specs(),
            None,
            None,
        );
        app.set_cluster_plan_config_for_test(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1", 8, Some(8)), node("b200-2", 6, Some(8))],
        ));
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        app.cluster_plan_family =
            "GLM-5.3,precision=8bit + gemma-3-27b-it,replicas=max".to_string();
        app.refresh_cluster_plan_for_test();

        let placement = app.cluster_plan_placement().expect("placement");
        let rows: Vec<String> =
            cluster_placement_rows(app.cluster_plan_cluster().expect("cluster"), placement)
                .iter()
                .map(|(_, cells)| {
                    cells
                        .iter()
                        .map(|c| match c {
                            Ok((model, _)) => placement_letter(*model),
                            Err(ReplicaCell::OccupiedElsewhere) => 'o',
                            Err(_) => '.',
                        })
                        .collect()
                })
                .collect();
        assert_eq!(rows, vec!["AAAAAAAA", "BBBBBBoo"]);

        let mut terminal = Terminal::new(TestBackend::new(170, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let screen: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        // The header tags each model, and the per-model settings show the
        // selected model's values.
        assert!(screen.contains(" A  GLM-5.3 "), "{screen}");
        assert!(screen.contains(" B  gemma-3-27b-it "), "{screen}");
        assert!(screen.contains("[m] A replicas 1"), "{screen}");
        assert!(screen.contains("[p] A precision 8-bit"), "{screen}");
        assert!(screen.contains("2 models · 7 replicas placed"), "{screen}");

        // Select model B, Tab to its replicas, and lower them from max.
        app.cluster_plan_move_down();
        app.cluster_plan_focus_next();
        app.cluster_plan_step_focused(crate::tui_app::Step::Down);
        let mut terminal = Terminal::new(TestBackend::new(170, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let after: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        // It placed 6 at max, so one step down asks for 5.
        assert!(after.contains("[m] B replicas ‹ 5 ›"), "{after}");
        assert!(after.contains("1 GPU free"), "{after}");

        // The picker lists matching families under the model line.
        app.cluster_plan_add_model();
        for c in "glm53".chars() {
            app.cluster_plan_family_input(c);
        }
        let mut terminal = Terminal::new(TestBackend::new(170, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let picking: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(picking.contains("▶ GLM-5.3 "), "{picking}");

        // On a narrow terminal the end of the text, where the typing is,
        // stays on screen.
        let mut terminal = Terminal::new(TestBackend::new(60, 30)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let narrow: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(narrow.contains("glm53▏"), "{narrow}");
        assert!(narrow.contains("Models: …"), "{narrow}");
        assert!(picking.contains("Tab complete"), "{picking}");
        assert!(
            screen.contains(" A1 ") && screen.contains(" B6 "),
            "{screen}"
        );
        assert!(
            screen.contains("1 of 1") && screen.contains("6 (max)"),
            "{screen}"
        );
    }

    /// On a 120-column terminal the settings wrap, so the last one (`u`)
    /// is still on screen; and a cluster source with no allocatable count
    /// keeps its occupancy warning in the replica view.
    #[test]
    fn cluster_plan_page_keeps_every_setting_and_the_occupancy_warning() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = crate::tui_app::App::for_test(
            ClusterConfig::from_nodes("10.0.0.1", Vec::new()).to_system_specs(),
            None,
            None,
        );
        app.set_cluster_plan_config_for_test(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1", 8, None), node("b200-2", 7, None)],
        ));
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.cluster_plan_precision = Some(llmfit_core::family::ServedPrecision::EightBit);
        app.cluster_plan_toggle_replicas();

        let mut terminal = Terminal::new(TestBackend::new(120, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let screen: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("[m] layout replicas"), "{screen}");
        assert!(screen.contains("[u] users off"), "{screen}");
        // Plans count in entire GPUs; the row says so after the settings.
        assert!(screen.contains("[e] gpu entire"), "{screen}");
        assert!(screen.contains("Occupancy unknown"), "{screen}");

        // The several-models grid carries the same warning.
        app.cluster_plan_family = "GLM-5.3,precision=8bit + gemma-3-27b-it".to_string();
        app.refresh_cluster_plan_for_test();
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let screen: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("2 models"), "{screen}");
        assert!(screen.contains("Occupancy unknown"), "{screen}");
    }

    /// On a small terminal the summary and the refusal stay on screen; node
    /// rows are what gets cut, and the page says how many.
    #[test]
    fn placement_summary_stays_visible_on_a_small_terminal() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = crate::tui_app::App::for_test(
            ClusterConfig::from_nodes("10.0.0.1", Vec::new()).to_system_specs(),
            None,
            None,
        );
        app.set_cluster_plan_config_for_test(ClusterConfig::from_nodes(
            "10.0.0.1",
            (1..=12)
                .map(|i| node(&format!("b200-{i:02}"), 8, Some(8)))
                .collect(),
        ));
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        // Thirteen whole-node replicas on twelve nodes: a refusal to show.
        app.cluster_plan_family = "GLM-5.3,precision=8bit,replicas=13 + gemma-3-27b-it".to_string();
        app.refresh_cluster_plan_for_test();

        let mut screen_at = |width, height| -> String {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
            terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
            terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .map(|cell| cell.symbol())
                .collect()
        };
        // 80x24 leaves seven rows for the body: the summary and the
        // refusal come first, ahead of any node row.
        let small = screen_at(80, 24);
        assert!(small.contains("2 models"), "{small}");
        assert!(small.contains("do not all fit"), "{small}");
        // A little more room: some nodes, and a count of the rest.
        let medium = screen_at(120, 30);
        assert!(medium.contains("do not all fit"), "{medium}");
        assert!(medium.contains("b200-01"), "{medium}");
        assert!(medium.contains("more node"), "{medium}");
        // Enough room: every node, nothing cut.
        let large = screen_at(170, 50);
        assert!(large.contains("b200-12"), "{large}");
        assert!(!large.contains("more node"), "{large}");
    }

    #[test]
    fn cluster_plan_page_draws_replicas_with_their_summary() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = crate::tui_app::App::for_test(
            ClusterConfig::from_nodes("10.0.0.1", Vec::new()).to_system_specs(),
            None,
            None,
        );
        app.set_cluster_plan_config_for_test(ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("b200-1", 8, Some(8)), node("b200-2", 7, Some(8))],
        ));
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        app.cluster_plan_family = "GLM-5.3".to_string();
        app.cluster_plan_precision = Some(llmfit_core::family::ServedPrecision::EightBit);
        app.cluster_plan_toggle_replicas();

        let mut terminal = Terminal::new(TestBackend::new(170, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let screen: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("layout replicas"), "{screen}");
        assert!(screen.contains("replicas at TP=8"), "{screen}");
        assert!(screen.contains("1 replica placed"), "{screen}");
        assert!(screen.contains("7 GPUs free"), "{screen}");
        assert!(
            screen.contains("replica 2 needs 8 free GPUs on one node"),
            "{screen}"
        );
        assert!(screen.contains("per replica"), "{screen}");
    }

    /// One letter per GPU slot: F free, O held elsewhere, S in the shard.
    fn encode(rows: &[(String, Vec<GridCellState>)]) -> Vec<String> {
        rows.iter()
            .map(|(_, cells)| {
                cells
                    .iter()
                    .map(|c| match c {
                        GridCellState::Free => 'F',
                        GridCellState::OccupiedElsewhere => 'O',
                        GridCellState::Selected => 'S',
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn grid_without_a_selection_marks_held_gpus_but_no_shard() {
        let cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 6, Some(8))]);
        assert_eq!(encode(&cluster_grid_rows(&cluster, None)), vec!["FFFFFFOO"]);
    }

    #[test]
    fn grid_tp_layout_fills_free_gpus_in_node_order() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![node("a", 6, Some(8)), node("b", 8, Some(8))],
        );
        // TP=8 takes the 6 free GPUs on `a`, then 2 on `b`.
        assert_eq!(
            encode(&cluster_grid_rows(&cluster, Some((8, 1)))),
            vec!["SSSSSSOO", "SSFFFFFF"]
        );
    }

    #[test]
    fn grid_without_allocatable_counts_draws_no_held_gpus() {
        let cluster = ClusterConfig::from_nodes("10.0.0.1", vec![node("a", 4, None)]);
        assert_eq!(
            encode(&cluster_grid_rows(&cluster, Some((2, 1)))),
            vec!["SSFF"]
        );
    }

    #[test]
    fn grid_pipeline_layout_puts_one_stage_on_each_of_the_first_nodes() {
        let cluster = ClusterConfig::from_nodes(
            "10.0.0.1",
            vec![
                node("a", 8, Some(8)),
                node("b", 8, Some(8)),
                node("c", 8, Some(8)),
            ],
        );
        assert_eq!(
            encode(&cluster_grid_rows(&cluster, Some((4, 2)))),
            vec!["SSSSFFFF", "SSSSFFFF", "FFFFFFFF"]
        );
    }

    #[test]
    fn cluster_plan_page_renders_its_error_without_a_cluster() {
        use ratatui::{Terminal, backend::TestBackend};

        let mut app = crate::tui_app::App::for_test(
            llmfit_core::hardware::SystemSpecs {
                total_ram_gb: 16.0,
                available_ram_gb: 12.0,
                total_cpu_cores: 8,
                cpu_name: "Test CPU".to_string(),
                has_gpu: false,
                gpu_vram_gb: None,
                total_gpu_vram_gb: None,
                gpu_available_gb: None,
                gpu_name: None,
                gpu_count: 0,
                unified_memory: false,
                backend: GpuBackend::CpuX86,
                gpus: Vec::new(),
                cluster_mode: false,
                cluster_node_count: 0,
                cluster_node_gpu_counts: Vec::new(),
            },
            None,
            None,
        );
        app.show_cluster_plan = true;
        app.input_mode = InputMode::ClusterPlan;
        app.cluster_plan_error = Some("No cluster configured. Run `llmfit cluster init`.".into());

        let mut terminal = Terminal::new(TestBackend::new(120, 40)).expect("terminal");
        terminal.draw(|frame| draw(frame, &mut app)).expect("draw");
        let screen: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(screen.contains("Cluster Plan"), "{screen}");
        assert!(screen.contains("No cluster configured"), "{screen}");
    }
}
