#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scrape_hf_models as scraper  # noqa: E402


QWEN_38_TARGETS = (
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-27B-FP8",
    "Qwen/Qwen3.8-2.4T-A95B",
    "Qwen/Qwen3.8-2.4T-A95B-FP8",
)


def test_curated_guard_reports_missing_entries():
    models = [{"name": QWEN_38_TARGETS[0]}]

    assert scraper.missing_curated_models(models, QWEN_38_TARGETS) == list(
        QWEN_38_TARGETS[1:]
    )


def test_qwen_38_repositories_are_curated_refresh_targets():
    assert set(QWEN_38_TARGETS).issubset(scraper.TARGET_MODELS)


def test_curated_targets_without_safetensors_have_fallbacks():
    # Raw-checkpoint repos cannot be sized from Hugging Face metadata, and a
    # curated target that never lands fails every refresh.
    # FALLBACKS is local to main(), so look for the entry in the source.
    source = Path(scraper.__file__).read_text(encoding="utf-8")
    assert "xai-org/grok-1" in scraper.TARGET_MODELS
    assert '"name": "xai-org/grok-1"' in source


def test_longcat_active_experts_key_is_read():
    cfg = {"n_routed_experts": 512, "moe_topk": 12}
    assert scraper._config_num_experts(cfg) == 512
    assert scraper._config_active_experts(cfg) == 12


if __name__ == "__main__":
    for test in (
        test_curated_guard_reports_missing_entries,
        test_qwen_38_repositories_are_curated_refresh_targets,
        test_curated_targets_without_safetensors_have_fallbacks,
        test_longcat_active_experts_key_is_read,
    ):
        test()
    print("PASS")
