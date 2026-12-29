//! CSV export of model fits for spreadsheets and data analysis, shared by `--csv` and the TUI.

use crate::display::{round1, round2};
use llmfit_core::fit::{FitLevel, InferenceRuntime, ModelFit};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Flat row struct for CSV serialization. Numerical fields are raw f64
/// values (no units/percent signs) for easy import into spreadsheets.
#[derive(serde::Serialize)]
struct CsvFitRow {
    name: String,
    provider: String,
    parameter_count: String,
    params_billion: f64,
    context_length: u32,
    fit_level: String,
    run_mode: String,
    score: f64,
    score_quality: f64,
    score_speed: f64,
    score_fit: f64,
    score_context: f64,
    estimated_tps: f64,
    memory_required_gb: f64,
    memory_available_gb: f64,
    utilization_pct: f64,
    disk_size_gb: f64,
    best_quant: String,
    runtime: String,
    use_case: String,
    release_date: Option<String>,
    license: Option<String>,
    is_moe: bool,
    installed: bool,
    runnable: bool,
}

/// Write model fits as CSV, one row per fit in the given order.
pub fn write_csv_fits<'a>(
    out: impl Write,
    fits: impl IntoIterator<Item = &'a ModelFit>,
) -> csv::Result<()> {
    let mut writer = csv::Writer::from_writer(out);

    for fit in fits {
        writer.serialize(CsvFitRow {
            name: fit.model.name.clone(),
            provider: fit.model.provider.clone(),
            parameter_count: fit.model.parameter_count.clone(),
            params_billion: round2(fit.model.params_b()),
            context_length: fit.model.context_length,
            fit_level: fit.fit_text().to_lowercase(),
            run_mode: fit.run_mode_text().to_lowercase(),
            score: round1(fit.score),
            score_quality: round1(fit.score_components.quality),
            score_speed: round1(fit.score_components.speed),
            score_fit: round1(fit.score_components.fit),
            score_context: round1(fit.score_components.context),
            estimated_tps: round1(fit.estimated_tps),
            memory_required_gb: round2(fit.memory_required_gb),
            memory_available_gb: round2(fit.memory_available_gb),
            utilization_pct: round1(fit.utilization_pct),
            disk_size_gb: round2(fit.model.estimate_disk_gb(&fit.best_quant)),
            best_quant: fit.best_quant.clone(),
            runtime: fit.runtime.label().to_string(),
            use_case: fit.use_case.label().to_string(),
            release_date: fit.model.release_date.clone(),
            license: fit.model.license.clone(),
            is_moe: fit.model.is_moe,
            installed: fit.installed,
            runnable: fit.fit_level != FitLevel::TooTight
                && fit.runtime != InferenceRuntime::Unsupported,
        })?;
    }

    writer.flush()?;
    Ok(())
}

/// Write model fits to a new CSV file in `dir` and return its path. An existing file is never
/// replaced: the first free name of `llmfit-models.csv`, `llmfit-models-2.csv`, ... is used.
pub fn export_csv_fits<'a>(
    dir: &Path,
    fits: impl IntoIterator<Item = &'a ModelFit>,
) -> io::Result<PathBuf> {
    for n in 1u32.. {
        let path = dir.join(match n {
            1 => "llmfit-models.csv".to_string(),
            n => format!("llmfit-models-{n}.csv"),
        });
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => {
                if let Err(e) = write_csv_fits(io::BufWriter::new(file), fits) {
                    // Half a list is worse than none, and it would keep the name taken.
                    let _ = std::fs::remove_file(&path);
                    return Err(e.into());
                }
                return Ok(path);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!("a file name is free before the numbers run out")
}
