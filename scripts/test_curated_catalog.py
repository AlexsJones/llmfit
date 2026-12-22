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


TENET_COMPACT_MOE_TARGETS = (
    "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF",
)


def test_qwen_38_repositories_are_curated_refresh_targets():
    assert set(QWEN_38_TARGETS).issubset(scraper.TARGET_MODELS)


def test_tenet_compact_moe_repositories_are_curated_refresh_targets():
    assert set(TENET_COMPACT_MOE_TARGETS).issubset(scraper.TARGET_MODELS)


if __name__ == "__main__":
    for test in (
        test_curated_guard_reports_missing_entries,
        test_qwen_38_repositories_are_curated_refresh_targets,
        test_tenet_compact_moe_repositories_are_curated_refresh_targets,
    ):
        test()
    print("PASS")
