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

TENET_COMPACT_MOE_TARGETS = (
    "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF",
)


def test_curated_guard_reports_missing_entries():
    models = [{"name": QWEN_38_TARGETS[0]}]

    assert scraper.missing_curated_models(models, QWEN_38_TARGETS) == list(
        QWEN_38_TARGETS[1:]
    )


def test_qwen_38_repositories_are_curated_refresh_targets():
    assert set(QWEN_38_TARGETS).issubset(scraper.TARGET_MODELS)


def test_tenet_compact_moe_repositories_are_curated_refresh_targets():
    assert set(TENET_COMPACT_MOE_TARGETS).issubset(scraper.TARGET_MODELS)
    assert (
        scraper.CONTEXT_LENGTH_OVERRIDES[
            "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF"
        ]
        == 1_048_576
    )


def test_curated_targets_without_safetensors_have_fallbacks():
    # Raw-checkpoint repos cannot be sized from Hugging Face metadata, and a
    # curated target that never lands fails every refresh.
    fallbacks = {fb["name"]: fb for fb in scraper.FALLBACKS}
    assert "xai-org/grok-1" in scraper.TARGET_MODELS
    grok = fallbacks["xai-org/grok-1"]
    # Enough to size and rank it, and the same figures the scraper's own
    # estimators give for its size.
    assert grok["parameters_raw"] == 314_000_000_000
    assert grok["is_moe"] and grok["active_parameters"] == 86_000_000_000
    assert (grok["min_ram_gb"], grok["recommended_ram_gb"]) == scraper.estimate_ram(
        grok["parameters_raw"], grok["quantization"]
    )
    assert grok["min_vram_gb"] == scraper.estimate_vram(
        grok["parameters_raw"], grok["quantization"]
    )


def test_longcat_active_experts_key_is_read():
    cfg = {"n_routed_experts": 512, "moe_topk": 12}
    assert scraper._config_num_experts(cfg) == 512
    assert scraper._config_active_experts(cfg) == 12


if __name__ == "__main__":
    for test in (
        test_curated_guard_reports_missing_entries,
        test_qwen_38_repositories_are_curated_refresh_targets,
        test_tenet_compact_moe_repositories_are_curated_refresh_targets,
        test_curated_targets_without_safetensors_have_fallbacks,
        test_longcat_active_experts_key_is_read,
    ):
        test()
    print("PASS")
