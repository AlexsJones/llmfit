//! Compare community benchmark submissions with the runs already in the repo
//! and with what their hardware's memory bandwidth allows.
//!
//! ```sh
//! cargo run -p llmfit-core --example review_community_benchmarks -- FILE...
//! ```
//!
//! Every other submission under `llmfit-core/data/community/` is the
//! baseline. Prints the review as Markdown. Under GitHub Actions it also
//! appends it to the job summary and annotates each flagged file. Flags never
//! fail the run: they are for the reviewer.

use clap::Parser;
use llmfit_core::community_review::{Submission, render_markdown, review};
use llmfit_core::models::ModelDatabase;
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Compare community benchmark submissions with earlier runs and with what
/// their hardware allows.
#[derive(Parser)]
struct Args {
    /// Submission files to review
    #[arg(required = true, value_name = "FILE")]
    files: Vec<PathBuf>,
}

fn main() {
    let args = Args::parse();
    let community = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/community");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("llmfit-core sits in the repo root")
        .to_path_buf();

    let new_paths: Vec<PathBuf> = args
        .files
        .iter()
        .filter(|p| p.file_name().is_some_and(|n| n != "schema.json"))
        .filter_map(|p| match p.canonicalize() {
            Ok(canonical) => Some(canonical),
            Err(e) => {
                eprintln!("Skipping {}: {e}", p.display());
                None
            }
        })
        .collect();
    if new_paths.is_empty() {
        println!("No community submissions to review.");
        return;
    }
    let new_set: HashSet<&PathBuf> = new_paths.iter().collect();

    let mut earlier = Vec::new();
    for entry in walk(&community) {
        let Ok(canonical) = entry.canonicalize() else {
            continue;
        };
        if !new_set.contains(&canonical)
            && let Some(s) = load(&entry, &repo_root)
        {
            earlier.push(s);
        }
    }
    let new: Vec<Submission> = new_paths
        .iter()
        .filter_map(|p| {
            let submission = load(p, &repo_root);
            if submission.is_none() {
                eprintln!("Skipping {}: not readable as JSON", p.display());
            }
            submission
        })
        .collect();

    let db = ModelDatabase::new();
    let reviews = review(&new, &earlier, db.get_all_models());
    let markdown = render_markdown(&reviews);
    println!("{markdown}");

    if std::env::var_os("GITHUB_ACTIONS").is_some() {
        if let Some(summary) = std::env::var_os("GITHUB_STEP_SUMMARY")
            && let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(summary)
        {
            let _ = writeln!(f, "{markdown}");
        }
        for file in &reviews {
            for flag in file.all_flags() {
                println!(
                    "::warning file={},title=Community benchmark review::{}",
                    escape_property(&file.path),
                    escape_data(&flag)
                );
            }
        }
    }
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else if path.extension().is_some_and(|e| e == "json")
            && path.file_name().is_some_and(|n| n != "schema.json")
        {
            out.push(path);
        }
    }
    out
}

fn load(path: &Path, repo_root: &Path) -> Option<Submission> {
    let text = std::fs::read_to_string(path).ok()?;
    let payload = serde_json::from_str(&text).ok()?;
    let canonical = path.canonicalize().ok()?;
    let shown = canonical
        .strip_prefix(repo_root.canonicalize().ok()?)
        .unwrap_or(&canonical)
        .display()
        .to_string();
    Some(Submission {
        path: shown,
        payload,
    })
}

// GitHub workflow-command escaping.
fn escape_data(s: &str) -> String {
    s.replace('%', "%25")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

fn escape_property(s: &str) -> String {
    escape_data(s).replace(':', "%3A").replace(',', "%2C")
}
