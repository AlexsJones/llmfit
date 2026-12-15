use super::{HF_MODELS_JSON, HfModelEntry, ModelDatabase, canonical_slug, dedupe_hf_entries};
use crate::plan::resolve_model_selector;
use std::collections::{HashMap, HashSet};

const OFFICIAL: &str = "Official/Example-1.5B-Instruct";
const QWEN: &str = "Qwen/Qwen2.5-1.5B-Instruct";
const ORDERS: [[usize; 4]; 4] = [[0, 1, 2, 3], [3, 2, 1, 0], [2, 1, 0, 3], [1, 0, 2, 3]];

fn fixture() -> Vec<HfModelEntry> {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/catalog_metadata_merge.json"
    ))
    .expect("synthetic fixture parses")
}

fn only_duplicate_group(rows: &[HfModelEntry], order: [usize; 4]) -> HfModelEntry {
    let ordered_rows = order.map(|index| rows[index].clone()).to_vec();
    let mut merged = dedupe_hf_entries(ordered_rows);
    assert_eq!(merged.len(), 1);
    merged.pop().expect("one duplicate group")
}

#[test]
fn dedupe_hf_entries_keeps_identity_parameter_pair_and_date() {
    let rows = fixture();
    assert!(
        rows.iter()
            .all(|row| canonical_slug(&row.name) == "example15binstruct")
    );
    for order in ORDERS {
        let row = only_duplicate_group(&rows, order);
        assert_eq!(row.name, OFFICIAL);
        assert_eq!(row.provider, "Official");
        assert_eq!(row.architecture.as_deref(), Some("example"));
        assert_eq!(row.num_hidden_layers, Some(28));
        assert_eq!(row.min_ram_gb, 1.2);
        assert_eq!(row.recommended_ram_gb, 2.5);
        assert_eq!(row.min_vram_gb, Some(0.9));
        assert_eq!(row.context_length, 32_768);
        assert_eq!(row.gguf_sources[0].repo, "Repack/Example-Instruct-GGUF");
        assert_eq!(
            (
                row.parameters_raw,
                row.parameter_count.as_str(),
                row.release_date.as_deref()
            ),
            (Some(1_500_000_000), "1.5B", Some("2024-01-01")),
            "order={order:?}"
        );
    }
}

#[test]
fn equivalent_repack_adds_gguf_source_without_changing_model_facts() {
    let mut rows = fixture();
    let repack = rows.pop().expect("repack");
    rows.truncate(1);
    rows.push(repack);
    let merged = dedupe_hf_entries(rows);
    let row = &merged[0];
    assert_eq!(row.name, OFFICIAL);
    assert_eq!(row.parameters_raw, Some(1_500_000_000));
    assert_eq!(row.release_date.as_deref(), Some("2024-01-01"));
    assert_eq!(row.gguf_sources[0].repo, "Repack/Example-Instruct-GGUF");
}

#[test]
fn dedupe_hf_entries_falls_back_per_field_across_the_whole_group() {
    let mut rows = fixture();
    // Exercise the old aggregate becoming a duplicate when an intermediate
    // identity, then the final identity, has more downloads.
    rows[1].hf_downloads = 100;
    rows[2].hf_downloads = 200;
    for (params, label, date, expected_params, expected_label, expected_date) in [
        (
            None,
            "",
            Some("2024-01-01"),
            Some(1_800_000_000),
            "1.8B",
            Some("2024-01-01"),
        ),
        (
            Some(2_000_000_000),
            "2B",
            None,
            Some(2_000_000_000),
            "2B",
            Some("2025-01-01"),
        ),
        (
            None,
            "",
            None,
            Some(1_800_000_000),
            "1.8B",
            Some("2025-01-01"),
        ),
        (
            Some(0),
            "0M",
            Some(""),
            Some(1_800_000_000),
            "1.8B",
            Some("2025-01-01"),
        ),
        (None, "1.5B", None, None, "1.5B", Some("2025-01-01")),
    ] {
        rows[0].parameters_raw = params;
        rows[0].parameter_count = label.into();
        rows[0].release_date = date.map(str::to_owned);
        for order in ORDERS {
            let row = only_duplicate_group(&rows, order);
            assert_eq!(row.name, OFFICIAL);
            assert_eq!(
                (
                    row.parameters_raw,
                    row.parameter_count.as_str(),
                    row.release_date.as_deref()
                ),
                (expected_params, expected_label, expected_date),
                "identity input={params:?}/{label}/{date:?}, order={order:?}"
            );
        }
    }

    for row in &mut rows {
        row.parameters_raw = None;
        row.parameter_count.clear();
        row.release_date = None;
    }
    for order in ORDERS {
        let row = only_duplicate_group(&rows, order);
        assert_eq!(row.name, OFFICIAL);
        assert_eq!(row.parameters_raw, None);
        assert_eq!(row.parameter_count, "");
        assert_eq!(row.release_date, None);
    }
}

#[test]
fn dedupe_hf_entries_keeps_first_download_tie_and_nonduplicate() {
    let mut rows = fixture();
    rows[1].hf_downloads = rows[0].hf_downloads;
    let mut separate = rows[0].clone();
    separate.name = "Other/Unrelated".into();
    separate.parameters_raw = None;
    separate.parameter_count = "1.6B".into();
    separate.release_date = None;
    let merged = dedupe_hf_entries(vec![
        rows[0].clone(),
        separate.clone(),
        rows[1].clone(),
        rows[2].clone(),
    ]);
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].name, OFFICIAL);
    assert_eq!(merged[0].parameters_raw, Some(1_500_000_000));
    assert_eq!(merged[0].release_date.as_deref(), Some("2024-01-01"));
    assert_eq!(format!("{:?}", merged[1]), format!("{separate:?}"));

    rows.swap(0, 1);
    let winner = only_duplicate_group(&rows, [0, 1, 2, 3]);
    assert_eq!(winner.name, "Converter/Example_1.5B-Instruct");
    assert_eq!(winner.parameters_raw, Some(1_800_000_000));
    assert_eq!(winner.release_date.as_deref(), Some("2024-06-01"));
}

#[test]
fn qwen_embedded_catalog_keeps_official_metadata_and_exact_lookup() {
    let raw: Vec<HfModelEntry> = serde_json::from_str(HF_MODELS_JSON).expect("HF catalog parses");
    let db = ModelDatabase::embedded();
    for name in [QWEN, "Qwen/Qwen2.5-0.5B-Instruct"] {
        let slug = canonical_slug(name);
        let expected = raw
            .iter()
            .filter(|row| canonical_slug(&row.name) == slug)
            .reduce(|first, next| {
                if next.hf_downloads > first.hf_downloads {
                    next
                } else {
                    first
                }
            })
            .expect("Qwen group exists in the raw catalog");
        assert_eq!(expected.name, name, "raw catalog identity for {slug}");

        let model =
            resolve_model_selector(db.get_all_models(), name).expect("official exact lookup");
        assert_eq!(model.name, name);
        assert!(db.find_model(name).iter().any(|row| row.name == name));
        assert!(!model.is_sanitization_demoted());

        // The fixed fixture covers fallbacks. Check the live identity's
        // original fields when supplied by the rolling catalog.
        if expected
            .parameters_raw
            .or_else(|| super::parse_parameter_count_raw(&expected.parameter_count))
            .is_some_and(|count| count > 0)
        {
            assert_eq!(
                (model.parameters_raw, model.parameter_count.as_str()),
                (expected.parameters_raw, expected.parameter_count.as_str()),
                "{name}"
            );
        }
        if let Some(date) = expected
            .release_date
            .as_deref()
            .filter(|date| !date.trim().is_empty())
        {
            assert_eq!(model.release_date.as_deref(), Some(date), "{name}");
        }
    }
}

#[test]
fn native_catalog_keeps_first_seen_order_and_most_downloaded_names() {
    let raw: Vec<HfModelEntry> = serde_json::from_str(HF_MODELS_JSON).expect("HF catalog parses");
    let mut seen = HashSet::new();
    let mut winners = HashMap::new();
    for row in &raw {
        let winner = winners.entry(canonical_slug(&row.name)).or_insert(row);
        if row.hf_downloads > winner.hf_downloads {
            *winner = row;
        }
    }
    let expected_names: Vec<_> = raw
        .iter()
        .map(|row| canonical_slug(&row.name))
        .filter(|slug| seen.insert(slug.clone()))
        .map(|slug| winners[&slug].name.as_str())
        .collect();
    let merged = dedupe_hf_entries(raw.clone());
    let names: Vec<_> = merged.iter().map(|row| row.name.as_str()).collect();
    assert!(names == expected_names);
    println!(
        "raw={}, deduped={}, embedded={}",
        raw.len(),
        merged.len(),
        ModelDatabase::embedded().get_all_models().len()
    );
}
