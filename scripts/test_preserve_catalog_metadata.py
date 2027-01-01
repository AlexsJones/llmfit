#!/usr/bin/env python3
"""Guard: weekly scrape must not silently wipe architecture metadata."""

import contextlib
import datetime
import email.message
import http.client
import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrape_hf_models as shm  # noqa: E402
from scrape_hf_models import (  # noqa: E402
    ARCH_METADATA_DROP_LIMIT,
    REVALIDATION_COOLDOWN_DAYS,
    correct_packed_param_count,
    is_prequantized_repo,
    name_declared_params,
    RATE_LIMIT_MAX_RETRIES,
    RATE_LIMIT_STATS,
    detect_moe,
    estimate_params_from_arch,
    extract_arch_metadata,
    extract_latent_attention,
    infer_context_length,
    preserve_existing_metadata,
    revalidation_lost_parameters,
    revalidation_priority,
    select_retained_for_revalidation,
    rate_limit_summary,
    safetensors_weight_dtypes,
)


def test_card_languages_allow_iso3_without_trusting_generic_tags():
    info = {
        "tags": ["en", "fon", "tts"],
        "cardData": {"language": ["en", "fon", "nso", "tum", "code", None]},
    }
    assert shm.infer_languages(info, None) == ["en", "fon", "nso", "tum"]
    info["cardData"]["language"] = "PT_BR"
    assert shm.infer_languages(info, None) == ["en", "pt-br"]


def test_preserves_architecture_when_config_fetch_misses():
    old = {
        "license": "mit",
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "num_hidden_layers": 28,
        "tie_word_embeddings": False,
        "context_length": 4194304,
        "hf_downloads": 89,
    }
    fresh = {
        "license": None,
        "num_attention_heads": None,
        "num_key_value_heads": None,
        "num_hidden_layers": None,
        "tie_word_embeddings": None,
        "context_length": 4096,
        "hf_downloads": 0,
    }
    restored = preserve_existing_metadata(old, fresh)
    assert fresh["num_attention_heads"] == 24, restored
    assert fresh["num_key_value_heads"] == 8, restored
    assert fresh["num_hidden_layers"] == 28, restored
    # False is a value, not a miss: an untied model must stay untied.
    assert fresh["tie_word_embeddings"] is False, restored
    assert fresh["context_length"] == 4194304, restored
    assert fresh["license"] == "mit", restored
    assert "num_attention_heads" in restored


def test_latent_attention_is_read_from_the_level_that_states_it():
    # deepseek-ai/DeepSeek-V3.2: top level.
    assert extract_latent_attention(
        {"model_type": "deepseek_v32", "kv_lora_rank": 512, "qk_rope_head_dim": 64}
    ) == {"kv_lora_rank": 512, "qk_rope_head_dim": 64}
    # moonshotai/Kimi-K3 and baseten/GLM-5.2-Vision-FP8: under text_config.
    assert extract_latent_attention(
        {"model_type": "kimi_k3", "text_config": {"kv_lora_rank": 512, "qk_rope_head_dim": 64}}
    ) == {"kv_lora_rank": 512, "qk_rope_head_dim": 64}
    # zai-org/GLM-5.3-Flash: a rope width of 0 is a value, not a miss.
    assert extract_latent_attention(
        {"text_config": {"kv_lora_rank": 512, "qk_rope_head_dim": 0}}
    ) == {"kv_lora_rank": 512, "qk_rope_head_dim": 0}
    assert extract_latent_attention({"kv_lora_rank": 512}) == {
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 0,
    }


def test_a_config_that_is_not_mla_gets_no_latent_fields():
    # deepseek-ai/DeepSeek-OCR ships the MLA keys nulled beside use_mla false.
    ocr = {
        "model_type": "deepseek_vl_v2",
        "kv_lora_rank": None,
        "qk_rope_head_dim": 0,
        "use_mla": False,
        "language_config": {"kv_lora_rank": None, "qk_rope_head_dim": 0, "use_mla": False},
    }
    assert extract_latent_attention(ocr) == {}
    assert extract_latent_attention({"kv_lora_rank": 512, "use_mla": False}) == {}
    # zai-org/GLM-4.5: grouped-query attention, no MLA keys at all.
    assert extract_latent_attention({"num_attention_heads": 96, "num_key_value_heads": 8}) == {}
    for bad in (0, -1, True, "512", 512.0, [512]):
        assert extract_latent_attention({"kv_lora_rank": bad}) == {}, bad
    assert extract_latent_attention(None) == {}
    # Every other entry stays as it is: no null keys are added.
    assert "kv_lora_rank" not in extract_arch_metadata({"num_attention_heads": 8})


def test_weight_dtypes_record_what_the_repo_stores():
    # zai-org/GLM-5.3-Flash: named with no precision, stored as FP8.
    flash = {
        "parameters": {"BF16": 6926096640, "F8_E4M3": 314396639232, "F32": 295518},
        "total": 321323031390,
    }
    assert safetensors_weight_dtypes(flash) == {
        "BF16": 6926096640,
        "F32": 295518,
        "F8_E4M3": 314396639232,
    }
    # Keys come out sorted, so a re-scrape does not reorder the catalog.
    assert list(safetensors_weight_dtypes(flash)) == ["BF16", "F32", "F8_E4M3"]
    # Tags the schema does not list, and counts that are not counts, are dropped.
    assert safetensors_weight_dtypes(
        {"parameters": {"BF16": 5, "Q4": 9, "F32": 0, "U8": "x", "I8": True, "F16": -3}}
    ) == {"BF16": 5}
    for empty in (None, {}, {"total": 5}, {"parameters": {}}, {"parameters": [1, 2]}):
        assert safetensors_weight_dtypes(empty) is None, empty


def test_preserve_keeps_the_new_fields_only_when_their_fetch_dropped():
    old = {
        "num_attention_heads": 64,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "weight_dtypes": {"F8_E4M3": 751},
        "context_length": 202752,
    }
    # config.json and the safetensors metadata both went missing this run.
    fresh = {"num_attention_heads": None, "context_length": 4096}
    restored = preserve_existing_metadata(old, fresh)
    assert fresh["kv_lora_rank"] == 512 and fresh["qk_rope_head_dim"] == 64, restored
    assert fresh["weight_dtypes"] == {"F8_E4M3": 751}, restored
    assert "kv_lora_rank" in restored and "weight_dtypes" in restored

    # config.json was read and is no longer MLA: the old rank is not revived.
    reread = {"num_attention_heads": 64, "weight_dtypes": {"BF16": 753}}
    restored = preserve_existing_metadata(old, reread)
    assert "kv_lora_rank" not in reread, restored
    # Fresh dtype counts replace the old ones.
    assert reread["weight_dtypes"] == {"BF16": 753}, restored

    # A catalog entry that never had the fields does not grow them.
    plain = {"num_attention_heads": None}
    preserve_existing_metadata({"num_attention_heads": 8}, plain)
    assert "kv_lora_rank" not in plain and "weight_dtypes" not in plain


def test_mla_fields_survive_a_dropped_fetch_without_head_counts():
    # deepseek_vl_v2 keeps its MLA keys under language_config, which
    # extract_arch_metadata does not read, so the entry has no head counts
    # and restoring them cannot be the signal that config.json was dropped.
    old = {"num_attention_heads": None, "kv_lora_rank": 512, "qk_rope_head_dim": 64}
    dropped = {"num_attention_heads": None, "_config_missing": True}
    restored = preserve_existing_metadata(old, dropped)
    assert dropped["kv_lora_rank"] == 512 and dropped["qk_rope_head_dim"] == 64, restored

    # A config that was read and is no longer MLA still drops them.
    reread = {"num_attention_heads": None, "_config_missing": False}
    preserve_existing_metadata(old, reread)
    assert "kv_lora_rank" not in reread


def test_both_entry_builders_record_weight_dtypes_and_latent_attention():
    # zai-org/GLM-5.3-Flash as HuggingFace serves it: the MLA keys sit under
    # text_config, and the repo name states no precision for FP8 weights.
    info = {
        "id": "zai-org/GLM-5.3-Flash", "pipeline_tag": "image-text-to-text",
        "downloads": 10, "likes": 1, "tags": ["transformers", "safetensors", "fp8"],
        "config": {"model_type": "glm5_next"},
        "safetensors": {
            "parameters": {"BF16": 6926096640, "F8_E4M3": 314396639232, "F32": 295518},
            "total": 321323031390,
        },
    }
    config = {
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text", "kv_lora_rank": 512, "qk_rope_head_dim": 0,
            "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 0,
            "hidden_size": 4096, "num_hidden_layers": 45,
            "max_position_embeddings": 262144, "vocab_size": 150000,
        },
    }
    expected = {
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 0,
        "weight_dtypes": {"BF16": 6926096640, "F32": 295518, "F8_E4M3": 314396639232},
    }

    def response(payload):
        return _FakeResponse(json.dumps(payload).encode(), None)

    with _FakeHF([response(info), response(config)]) as hf:
        scraped = shm.scrape_model("zai-org/GLM-5.3-Flash")
        assert len(hf.requests) == 2, hf.requests  # no request added
    with _FakeHF([response(config)]) as hf:
        discovered = shm._build_discovered_model({**info, "_total_params": 321323031390})
        assert len(hf.requests) == 1, hf.requests
    for built in (scraped, discovered):
        assert {key: built.get(key) for key in expected} == expected, built
        assert built["_config_missing"] is False, built

    # A plain model gets none of the three keys.
    plain_info = {**info, "id": "org/Plain", "safetensors": {"total": 7_000_000_000}}
    plain_config = {"model_type": "llama", "num_attention_heads": 32, "hidden_size": 4096,
                    "num_hidden_layers": 32, "max_position_embeddings": 8192}
    with _FakeHF([response(plain_info), response(plain_config)]):
        plain = shm.scrape_model("org/Plain")
    assert not set(expected) & set(plain), plain


def test_does_not_invent_heads_the_catalog_never_had():
    old = {"num_attention_heads": None, "context_length": 2048}
    fresh = {"num_attention_heads": None, "context_length": 4096}
    preserve_existing_metadata(old, fresh)
    assert fresh["num_attention_heads"] is None
    assert fresh["context_length"] == 4096


def test_mass_drop_limit_would_have_caught_2026_08_28():
    assert ARCH_METADATA_DROP_LIMIT < 1764


# --- HF rate limiting (#1039) ------------------------------------------------
# A fake clock and a scripted urlopen stand in for HuggingFace, so these run
# without network and without real sleeps.


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, ratelimit: str | None):
        super().__init__(body)
        self.headers = email.message.Message()
        if ratelimit:
            self.headers["ratelimit"] = ratelimit


def _http_error(url: str, code: int, **headers) -> urllib.error.HTTPError:
    msg = email.message.Message()
    for key, value in headers.items():
        msg[key.replace("_", "-")] = value
    return urllib.error.HTTPError(url, code, "scripted", msg, io.BytesIO(b""))


class _FakeHF:
    """Replays a list of responses/errors and records requests and sleeps."""

    def __init__(self, script):
        self.script = list(script)
        self.requests: list[str] = []
        self.sleeps: list[float] = []
        self.clock = 1_000.0

    def urlopen(self, req, timeout):
        self.requests.append(req.full_url)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.clock += seconds

    def now(self):
        return self.clock

    def __enter__(self):
        self._saved = (shm._urlopen, shm._sleep, shm._now)
        shm._urlopen, shm._sleep, shm._now = self.urlopen, self.sleep, self.now
        shm._reset_rate_limit_state()
        # Keep the pause/429 messages out of the test output, and available
        # to the tests that assert the scraper is never silent about them.
        self.stderr = io.StringIO()
        self._redirect = contextlib.redirect_stderr(self.stderr)
        self._redirect.__enter__()
        return self

    def __exit__(self, *exc):
        self._redirect.__exit__(*exc)
        shm._urlopen, shm._sleep, shm._now = self._saved
        shm._reset_rate_limit_state()


INFO_URL = "https://huggingface.co/api/models/org/model"
CONFIG_URL = "https://huggingface.co/org/model/resolve/main/config.json"


def test_parses_hf_ratelimit_header():
    assert shm._parse_ratelimit_header('"api";r=499;t=106') == ("api", 499, 106.0)
    assert shm._parse_ratelimit_header('"resolvers";r=0;t=12') == ("resolvers", 0, 12.0)
    assert shm._parse_ratelimit_header(None) == (None, None, None)
    assert shm._parse_ratelimit_header("garbage") == (None, None, None)


def test_429_sleeps_to_the_reset_then_retries():
    with _FakeHF(
        [
            _http_error(INFO_URL, 429, ratelimit='"api";r=0;t=42'),
            _FakeResponse(b'{"downloads": 7}', '"api";r=499;t=300'),
        ]
    ) as hf:
        info = shm.fetch_model_info("org/model")
    assert info == {"downloads": 7}
    assert len(hf.requests) == 2
    assert hf.sleeps == [42.0], hf.sleeps


def test_429_is_counted_per_caller_kind():
    with _FakeHF(
        [
            _http_error(CONFIG_URL, 429, ratelimit='"resolvers";r=0;t=5'),
            _FakeResponse(
                b'{"max_position_embeddings": 8192}', '"resolvers";r=2999;t=295'
            ),
        ]
    ):
        config = shm.fetch_config_json("org/model")
        assert config == {"max_position_embeddings": 8192}
        assert RATE_LIMIT_STATS["http_429"] == 1
        assert RATE_LIMIT_STATS["http_429_by_kind"] == {"config_json": 1}
        assert RATE_LIMIT_STATS["pauses"] == 1
        assert RATE_LIMIT_STATS["gave_up"] == 0


def test_retry_after_wins_over_ratelimit_reset():
    with _FakeHF(
        [
            _http_error(INFO_URL, 429, retry_after="90", ratelimit='"api";r=0;t=42'),
            _FakeResponse(b"{}", None),
        ]
    ) as hf:
        shm.fetch_model_info("org/model")
    assert hf.sleeps == [90.0], hf.sleeps


def test_spent_window_on_a_200_holds_the_next_request():
    with _FakeHF(
        [
            _FakeResponse(b"{}", '"api";r=0;t=30'),
            _FakeResponse(b"{}", '"api";r=499;t=300'),
        ]
    ) as hf:
        shm.fetch_model_info("org/a")
        assert hf.sleeps == []
        shm.fetch_model_info("org/b")
        assert hf.sleeps == [30.0], hf.sleeps
        assert RATE_LIMIT_STATS["http_429"] == 0
        assert RATE_LIMIT_STATS["pauses"] == 1


def test_buckets_pause_independently():
    with _FakeHF(
        [
            # spends the api window
            _FakeResponse(b"{}", '"api";r=0;t=120'),
            # config.json must not wait
            _FakeResponse(b"{}", '"resolvers";r=2999;t=120'),
        ]
    ) as hf:
        shm.fetch_model_info("org/a")
        shm.fetch_config_json("org/a")
        assert hf.sleeps == [], hf.sleeps


def test_config_json_429_after_retries_is_none_but_never_silent():
    burst = [
        _http_error(CONFIG_URL, 429, ratelimit='"resolvers";r=0;t=3')
        for _ in range(RATE_LIMIT_MAX_RETRIES + 1)
    ]
    with _FakeHF(burst) as hf:
        assert shm.fetch_config_json("org/model") is None
        assert len(hf.requests) == RATE_LIMIT_MAX_RETRIES + 1
        assert RATE_LIMIT_STATS["http_429"] == RATE_LIMIT_MAX_RETRIES + 1
        assert RATE_LIMIT_STATS["gave_up"] == 1
        summary = rate_limit_summary()
        assert "config_json" in summary and "1 request(s) still 429" in summary, summary
        assert "still rate limited after" in hf.stderr.getvalue()


def test_non_429_errors_pass_through_untouched():
    with _FakeHF([_http_error(CONFIG_URL, 404)]) as hf:
        assert shm.fetch_config_json("org/model") is None
        assert hf.sleeps == []
        assert RATE_LIMIT_STATS["http_429"] == 0
        assert rate_limit_summary().startswith("HF rate limiting this run: none")
        assert hf.stderr.getvalue() == ""


def test_bucket_named_by_the_response_drives_the_retry_wait():
    # The URL looks like "api" but HF meters it elsewhere: the retry must
    # still wait on the bucket the 429 named, not spin on the guessed one.
    with _FakeHF(
        [
            _http_error(INFO_URL, 429, ratelimit='"models";r=0;t=7'),
            _FakeResponse(b"{}", None),
        ]
    ) as hf:
        shm.fetch_model_info("org/model")
    assert hf.sleeps == [7.0], hf.sleeps


def test_wait_is_capped_against_bogus_reset_values():
    with _FakeHF(
        [
            _http_error(INFO_URL, 429, retry_after="999999"),
            _FakeResponse(b"{}", None),
        ]
    ) as hf:
        shm.fetch_model_info("org/model")
    assert hf.sleeps == [shm.RATE_LIMIT_MAX_WAIT_SECONDS], hf.sleeps


def test_in_flight_threads_report_one_pause_not_eight():
    with _FakeHF([]) as hf:
        for _ in range(8):
            shm._schedule_rate_limit_pause("api", 197.0, "HTTP 429 on model_info")
            hf.clock += 0.01  # threads land a few ms apart
        assert RATE_LIMIT_STATS["pauses"] == 1
        assert abs(RATE_LIMIT_STATS["pause_seconds"] - 197.0) < 1e-6


PROBE_URL = "https://huggingface.co/api/models/unsloth/model-GGUF"


class _OneCandidateNoDisk:
    """enrich_gguf_sources with one GGUF candidate and the cache kept in memory."""

    def __enter__(self):
        self._saved = (
            shm._load_gguf_cache,
            shm._save_gguf_cache,
            shm._model_gguf_repo_candidates,
        )
        self.cache_writes: list[dict] = []
        shm._load_gguf_cache = dict
        shm._save_gguf_cache = lambda cache: self.cache_writes.append(dict(cache))
        shm._model_gguf_repo_candidates = lambda repo_id: [
            ("unsloth", "unsloth/model-GGUF")
        ]
        self._quiet = contextlib.redirect_stdout(io.StringIO())
        self._quiet.__enter__()
        return self

    def __exit__(self, *exc):
        self._quiet.__exit__(*exc)
        (
            shm._load_gguf_cache,
            shm._save_gguf_cache,
            shm._model_gguf_repo_candidates,
        ) = self._saved


def test_gguf_projector_availability_from_existing_probe():
    weights = {"rfilename": "mmproj-assets/model-Q4_K_M.gguf"}
    projector = {"rfilename": "vision/model-MMProj-F16.gguf"}
    for metadata, expected in [
        ({"siblings": [projector, weights]}, {"has_mmproj": True}),
        ({"siblings": [weights, {"rfilename": "mmproj.json"}]}, {"has_mmproj": False}),
        ({}, {}),
        ({"siblings": [weights, {}]}, {}),
        ({"siblings": [projector]}, None),
    ]:
        model = {"name": "org/model"}
        response = json.dumps({"tags": ["gguf"], **metadata}).encode()
        with _FakeHF([_FakeResponse(response, None)]) as hf, _OneCandidateNoDisk() as gguf:
            shm.enrich_gguf_sources([model], threads=1)
            assert hf.requests == [PROBE_URL]
        sources = [] if expected is None else [
            {"repo": "unsloth/model-GGUF", "provider": "unsloth", **expected}
        ]
        assert model.get("gguf_sources", []) == sources
        assert gguf.cache_writes[-1]["org/model"]["sources"] == sources


def test_exhausted_gguf_probe_is_not_cached_as_a_miss():
    burst = [
        _http_error(PROBE_URL, 429, ratelimit='"api";r=0;t=3')
        for _ in range(RATE_LIMIT_MAX_RETRIES + 1)
    ]
    model = {"name": "org/model", "format": "gguf", "parameters_raw": 1}
    with _FakeHF(burst), _OneCandidateNoDisk() as gguf:
        assert shm.enrich_gguf_sources([model], threads=1) == 0
        assert RATE_LIMIT_STATS["gave_up"] == 1
    assert "gguf_sources" not in model
    assert gguf.cache_writes == [{}], gguf.cache_writes


def test_rate_limited_base_lookup_is_not_cached_as_no_size():
    # #1067: a 429 on the base_model lookup was swallowed into
    # _REPO_PARAMS_CACHE as None, so the candidate was rejected as a
    # wrong-model quant (and cached as a miss one level up), and every later
    # candidate declaring the same base was rejected for the rest of the run.
    shm._REPO_PARAMS_CACHE.clear()
    quant = b'{"tags": ["gguf", "base_model:other/base"]}'
    burst = [
        _http_error(f"{shm.HF_API}/other/base", 429, ratelimit='"api";r=0;t=3')
        for _ in range(RATE_LIMIT_MAX_RETRIES + 1)
    ]
    with _FakeHF([_FakeResponse(quant, None)] + burst) as hf:
        assert shm.check_gguf_repo_exists("mirror/model-GGUF", "org/model", 1_000) is None
        assert RATE_LIMIT_STATS["gave_up"] == 1
    assert "other/base" not in shm._REPO_PARAMS_CACHE
    assert len(hf.requests) == 1 + RATE_LIMIT_MAX_RETRIES + 1

    # Pause over, another candidate declares the same base: it is asked
    # again, and a matching size accepts the mirror.
    base = b'{"safetensors": {"total": 1000}}'
    with _FakeHF([_FakeResponse(quant, None), _FakeResponse(base, None)]) as hf:
        assert shm.check_gguf_repo_exists("mirror2/model-GGUF", "org/model", 1_000) is True
    assert shm._REPO_PARAMS_CACHE["other/base"] == 1000
    assert len(hf.requests) == 2

    # A base HF answers for, but without safetensors.total, is a real
    # answer: cached as None, and the next candidate is rejected without
    # asking HF again.
    shm._REPO_PARAMS_CACHE.clear()
    no_size = b'{"safetensors": {}}'
    script = [_FakeResponse(quant, None), _FakeResponse(no_size, None), _FakeResponse(quant, None)]
    with _FakeHF(script) as hf:
        assert shm.check_gguf_repo_exists("mirror/model-GGUF", "org/model", 1_000) is False
        assert shm.check_gguf_repo_exists("mirror2/model-GGUF", "org/model", 1_000) is False
    assert shm._REPO_PARAMS_CACHE["other/base"] is None
    assert len(hf.requests) == 3
    shm._REPO_PARAMS_CACHE.clear()


def test_failed_lookup_is_unknown_not_a_miss():
    # A 5xx or a dropped connection, on the candidate or on its base_model,
    # says nothing about the repo: unknown like an exhausted 429, never a
    # miss that enrich_gguf_sources would cache for GGUF_CACHE_MAX_AGE_DAYS.
    shm._REPO_PARAMS_CACHE.clear()
    quant = b'{"tags": ["gguf", "base_model:other/base"]}'
    base_url = f"{shm.HF_API}/other/base"
    failures = [
        _http_error(base_url, 503),
        urllib.error.URLError("connection reset"),
        http.client.IncompleteRead(b"{"),
    ]
    for failure in failures:
        with _FakeHF([_FakeResponse(quant, None), failure]):
            assert shm.check_gguf_repo_exists("mirror/model-GGUF", "org/model", 1_000) is None
        assert "other/base" not in shm._REPO_PARAMS_CACHE
    with _FakeHF([_http_error(PROBE_URL, 502)]):
        assert shm.check_gguf_repo_exists("unsloth/model-GGUF") is None
    # Through the enrichment path: nothing is written to the GGUF cache.
    model = {"name": "org/model", "format": "gguf", "parameters_raw": 1}
    with _FakeHF([_http_error(PROBE_URL, 503)]), _OneCandidateNoDisk() as gguf:
        assert shm.enrich_gguf_sources([model], threads=1) == 0
    assert "gguf_sources" not in model
    assert gguf.cache_writes == [{}], gguf.cache_writes


def test_missing_gguf_repo_is_still_cached_as_a_miss():
    model = {"name": "org/model", "format": "gguf", "parameters_raw": 1}
    with _FakeHF([_http_error(PROBE_URL, 404)]), _OneCandidateNoDisk() as gguf:
        assert shm.enrich_gguf_sources([model], threads=1) == 0
    assert "gguf_sources" not in model
    assert list(gguf.cache_writes[0]) == ["org/model"]
    assert gguf.cache_writes[0]["org/model"]["sources"] == []


def test_context_lengths_reject_oversized_and_boolean_values():
    assert infer_context_length({"max_position_embeddings": 100_000_000_000,
                                 "max_sequence_length": 8192}) == 8192
    assert infer_context_length({"max_position_embeddings": 100_000_000_000,
                                 "text_config": {"seq_length": 16384}}) == 16384
    assert infer_context_length({"text_config": {"max_position_embeddings": 1_000_000_000_000,
                                                  "n_positions": 8192}}) == 8192
    assert infer_context_length({"text_config": {"max_position_embeddings": 1_000_000_000_000}}) == 4096
    assert infer_context_length({"max_position_embeddings": True, "n_positions": 2048}) == 2048
    assert infer_context_length({"max_position_embeddings": 10_485_760}) == 10_485_760
    assert infer_context_length({"max_position_embeddings": 4_294_967_295}) == 4_294_967_295
    assert infer_context_length({"max_position_embeddings": 4_294_967_296}) == 4096


def test_context_scaling_overflow_falls_back():
    cfg = {"max_position_embeddings": 1_000_000, "max_sequence_length": 2048,
           "rope_scaling": {"factor": 8192}}
    assert infer_context_length(cfg) == 16_777_216
    cfg = {"max_position_embeddings": 4096, "rope_scaling": {
        "factor": 8192, "original_max_position_embeddings": 1_000_000},
        "text_config": {"max_position_embeddings": 32768}}
    assert infer_context_length(cfg) == 32768
    assert infer_context_length({"max_position_embeddings": 1,
                                 "rope_scaling": {"factor": 4_294_967_295}}) == 4_294_967_295
    for factor in (0, 0.5, -1):
        assert infer_context_length({"max_position_embeddings": 8192,
                                     "rope_scaling": {"factor": factor}}) == 8192
    for factor in (float("inf"), float("nan"), 1e308, 10**400):
        assert infer_context_length({"max_position_embeddings": 4096,
                                     "rope_scaling": {"factor": factor}}) == 4096


def test_yarn_context_is_not_scaled_twice():
    # DeepSeek-V4: max_position_embeddings is already original * factor.
    cfg = {
        "max_position_embeddings": 1048576,
        "rope_scaling": {"type": "yarn", "factor": 16,
                         "original_max_position_embeddings": 65536},
    }
    assert infer_context_length(cfg) == 1048576
    # Kimi-K2.6 nests the same shape under text_config.
    nested = {"text_config": {
        "max_position_embeddings": 262144,
        "rope_scaling": {"type": "yarn", "factor": 64.0,
                         "original_max_position_embeddings": 4096},
    }}
    assert infer_context_length(nested) == 262144


def test_rope_factor_still_scales_a_pre_scaling_window():
    # No original_max_position_embeddings: the value is the unscaled window.
    cfg = {"max_position_embeddings": 4096,
           "rope_scaling": {"type": "linear", "factor": 4.0}}
    assert infer_context_length(cfg) == 16384
    # original * factor larger than the stated window wins.
    cfg = {"max_position_embeddings": 8192,
           "rope_scaling": {"type": "yarn", "factor": 4,
                            "original_max_position_embeddings": 8192}}
    assert infer_context_length(cfg) == 32768


def test_llama3_rope_scaling_keeps_the_stated_window():
    # meta-llama/Llama-3.2-3B-Instruct: 128K context, not 32 * 8192.
    llama32 = {"max_position_embeddings": 131072,
               "rope_scaling": {"factor": 32.0, "high_freq_factor": 4.0,
                                "low_freq_factor": 1.0,
                                "original_max_position_embeddings": 8192,
                                "rope_type": "llama3"}}
    assert infer_context_length(llama32) == 131072
    # Llama-3.1 (factor 8) and older configs that spell it "type".
    llama31 = {"max_position_embeddings": 131072,
               "rope_scaling": {"factor": 8.0, "original_max_position_embeddings": 8192,
                                "type": "llama3"}}
    assert infer_context_length(llama31) == 131072


def test_detects_moe_under_family_specific_key_names():
    kimi_k3 = {"text_config": {"num_experts": 896, "num_experts_per_token": 16}}
    moe = detect_moe("moonshotai/Kimi-K3", kimi_k3, "kimi_k3", 2_779_931_837_184)
    assert moe["is_moe"] and moe["num_experts"] == 896 and moe["active_experts"] == 16
    assert moe["active_parameters"] == 104_000_000_000

    step = {"text_config": {"moe_num_experts": 288, "moe_top_k": 8}}
    moe = detect_moe("stepfun-ai/Step-3.7-Flash", step, "step3p7", 201_365_316_160)
    assert moe["is_moe"] and moe["num_experts"] == 288 and moe["active_experts"] == 8
    assert moe["active_parameters"] == 11_000_000_000

    # Ergo: 256 routed experts, top-8, published 55B active (the estimate is ~88B).
    ergo = {"num_experts": 256, "num_experts_per_tok": 8}
    moe = detect_moe("Amazon-FMR/Ergo", ergo, "ergo", 1_105_550_933_760)
    assert moe["is_moe"] and moe["num_experts"] == 256 and moe["active_experts"] == 8
    assert moe["active_parameters"] == 55_000_000_000


def test_arch_metadata_drops_unset_sentinels():
    # inclusionAI/LLaDA-UI: -1 failed the u32 parse of the whole catalog.
    arch = extract_arch_metadata({
        "num_hidden_layers": 28, "hidden_size": 2048, "num_attention_heads": 16,
        "shared_expert_intermediate_size": -1,
    })
    assert arch["shared_expert_intermediate_size"] is None
    assert arch["num_hidden_layers"] == 28
    # 0 is a real MoE size (Qwen3-Coder has no shared expert) but never a
    # real vocab; data/schema.json draws the same line.
    arch = extract_arch_metadata({"shared_expert_intermediate_size": 0, "vocab_size": 0})
    assert arch["shared_expert_intermediate_size"] == 0
    assert arch["vocab_size"] is None
    # GLM-5.3-Flash: head_dim=0 falls back to hidden_size / heads.
    arch = extract_arch_metadata({"text_config": {
        "hidden_size": 4096, "num_attention_heads": 64, "head_dim": 0,
    }})
    assert arch["head_dim"] == 64
    # hidden_size < heads would derive 0 again; leave it null instead.
    arch = extract_arch_metadata({"hidden_size": 8, "num_attention_heads": 16, "head_dim": 0})
    assert arch["head_dim"] is None


def test_arch_metadata_reads_tie_word_embeddings():
    # #1339: Qwen3.8-27B is untied, so the GPU plan leaves its input
    # embedding in RAM.
    untied = {"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": False}}
    assert extract_arch_metadata(untied)["tie_word_embeddings"] is False
    # A True at either level keeps the table on the GPU side of the estimate.
    for top, text in [(True, False), (False, True)]:
        mixed = {"tie_word_embeddings": top, "text_config": {"tie_word_embeddings": text}}
        assert extract_arch_metadata(mixed)["tie_word_embeddings"] is True
    # A config that does not say must not read as untied, which would shrink
    # the GPU estimate on a guess.
    assert extract_arch_metadata({})["tie_word_embeddings"] is None
    # A string is not a flag: "false" must not read as untied either.
    assert extract_arch_metadata({"tie_word_embeddings": "false"})["tie_word_embeddings"] is None


def test_param_estimate_sees_the_same_experts_as_detection():
    base = {"hidden_size": 4096, "num_hidden_layers": 45, "vocab_size": 128896,
            "num_attention_heads": 64, "moe_intermediate_size": 1280,
            "intermediate_size": 11264}
    dense = estimate_params_from_arch(base)
    step = estimate_params_from_arch({**base, "moe_num_experts": 288, "moe_top_k": 8})
    routed = estimate_params_from_arch({**base, "n_routed_experts": 288})
    assert step == routed
    assert step > 5 * dense


def test_revalidation_ranks_uncorrectable_packed_counts_first():
    # #1045: HF reports the packed int32 element count for these, and with no
    # architecture metadata nothing downstream can correct it.
    packed = {"name": "TelperionAI/Qwen3.8-27B-INT4-AWQ-GPTQ", "format": "awq",
              "hidden_size": None, "release_date": "2026-08-20"}
    assert revalidation_priority(packed) == 0
    # The format field is "gguf" for names the format detector does not know.
    w4a16 = {"name": "RedHatAI/NVIDIA-Nemotron-Nano-9B-v2-quantized.w4a16",
             "format": "gguf", "hidden_size": None, "release_date": "2025-09-01"}
    assert revalidation_priority(w4a16) == 0
    # Same kind of repo, but config.json was read: the correction could fire.
    assert revalidation_priority({**packed, "hidden_size": 5120}) is None
    # "8B" is a size, not a bit width.
    plain = {"name": "meta-llama/Llama-3.1-8B-Instruct", "format": "gguf",
             "hidden_size": None, "release_date": "2024-07-18"}
    assert revalidation_priority(plain) is None


def test_revalidation_flags_suspect_context_but_not_a_missing_date():
    base = {"name": "org/model", "format": "gguf", "hidden_size": 4096,
            "release_date": "2026-01-01", "context_length": 131072}
    assert revalidation_priority(base) is None
    assert revalidation_priority({**base, "context_length": 16777216}) == 1
    # The release-date backfill owns this gap at one request per model.
    assert revalidation_priority({**base, "release_date": None}) is None


def test_revalidation_selection_respects_budget_and_skips_fresh_entries():
    existing = [
        {"name": "a/dateless-popular", "release_date": None, "hf_downloads": 9_000_000},
        {"name": "b/model-AWQ", "format": "awq", "hidden_size": None,
         "release_date": "2026-01-01", "hf_downloads": 10},
        {"name": "c/model-GPTQ", "format": "gptq", "hidden_size": None,
         "release_date": "2026-01-01", "hf_downloads": 500},
        {"name": "d/rescraped-AWQ", "format": "awq", "hidden_size": None},
        {"name": "e/healthy", "hidden_size": 4096, "release_date": "2026-01-01"},
    ]
    fresh = {"d/rescraped-AWQ"}
    # Priority beats popularity; downloads order entries within a priority.
    # A dateless entry is left to the release-date backfill, however popular.
    assert select_retained_for_revalidation(existing, fresh, 2) == [
        "c/model-GPTQ", "b/model-AWQ"]
    assert select_retained_for_revalidation(existing, fresh, 10) == [
        "c/model-GPTQ", "b/model-AWQ"]
    assert select_retained_for_revalidation(existing, fresh, 0) == []


_QWEN38_27B_TEXT = {
    "hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320,
    "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
    "intermediate_size": 17408,
}


_NEMOTRON_H_30B = {
    "model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52,
    "vocab_size": 131072, "num_attention_heads": 32, "num_key_value_heads": 2,
    "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
    "moe_intermediate_size": 1856,
}


def test_packed_count_is_rescued_by_the_architecture_estimate():
    # #1045: int4 packed into int32 reports 7.8B for a 27B-class model.
    quantized = {"text_config": _QWEN38_27B_TEXT,
                 "quantization_config": {"quant_method": "compressed-tensors"}}
    fixed = correct_packed_param_count(
        "TelperionAI/Qwen3.8-27B-INT4-AWQ-GPTQ", 7_839_289_360, quantized)
    assert 20e9 < fixed < 32e9, fixed
    # Not only quantized repos: ornith-ai/Ornith-1.0-35B publishes a
    # placeholder total, and gating the rescue on quantization zeroed it.
    fixed = correct_packed_param_count(
        "org/Placeholder-27B", 1_000, {"text_config": _QWEN38_27B_TEXT})
    assert 20e9 < fixed < 32e9, fixed
    # A sound count is left alone.
    assert correct_packed_param_count(
        "org/Model-27B", 26_900_000_000, {"text_config": _QWEN38_27B_TEXT}
    ) == 26_900_000_000


def test_hybrid_ssm_models_are_never_sized_by_the_estimator():
    # It prices every Nemotron-H layer as a MoE transformer layer.
    assert estimate_params_from_arch(_NEMOTRON_H_30B) > 3 * 30e9
    # Full precision: the safetensors count is exact and stays.
    assert correct_packed_param_count(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", 31_577_937_344, _NEMOTRON_H_30B
    ) == 31_577_937_344
    # Packed NVFP4 (17.8B reported, 1.2M downloads): the weekly run wrote
    # 101.6B for this. The name is the best figure available.
    assert correct_packed_param_count(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", 17_800_000_000,
        _NEMOTRON_H_30B) == 30_000_000_000
    # FP8 stores one element per weight, so its count is already right.
    assert correct_packed_param_count(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", 31_600_000_000,
        _NEMOTRON_H_30B) == 31_600_000_000
    assert correct_packed_param_count(
        "lmstudio-community/NVIDIA-Nemotron-3-Nano-30B-A3B-MLX-4bit", 4_900_000_000,
        _NEMOTRON_H_30B) == 30_000_000_000
    # A hybrid with no size in its name keeps what safetensors said.
    assert correct_packed_param_count(
        "org/mystery-hybrid-awq", 4_900_000_000, _NEMOTRON_H_30B) == 4_900_000_000
    # Families rather than exact names: variants already in the catalog.
    for variant in ("nemotron_h_puzzle", "hybrid_mamba_attn", "rwkv7_native",
                    "lfm2_vl", "qwen3_mamba3", "qu_ssm_moe", "bailing_hybrid"):
        cfg = {**_NEMOTRON_H_30B, "model_type": variant}
        assert correct_packed_param_count("org/Variant-30B-4bit", 4_900_000_000, cfg) \
            == 30_000_000_000, variant
    # Ordinary transformers still reach the estimator.
    for plain in ("qwen3_5", "llama", "deepseek_v4", "glm_moe_dsa", "gpt_oss"):
        cfg = {"text_config": {**_QWEN38_27B_TEXT, "model_type": plain}}
        assert correct_packed_param_count("org/Plain-27B-AWQ", 7_800_000_000, cfg) > 20e9, plain
    # Detected by layout fields too, not only model_type.
    layout = {**_NEMOTRON_H_30B, "model_type": "new_thing",
              "hybrid_override_pattern": "MEMEM*E"}
    assert correct_packed_param_count(
        "org/New-30B-4bit", 4_900_000_000, layout) == 30_000_000_000


def test_estimate_is_capped_by_the_size_the_name_declares():
    # An estimate far above the declared size is the estimator's error.
    inflated = {**_NEMOTRON_H_30B, "model_type": "some_moe"}
    assert correct_packed_param_count(
        "org/Thing-30B-A3B-AWQ", 5_000_000_000, inflated) == 30_000_000_000
    # A draft head is named after its target but is a fraction of its size.
    assert correct_packed_param_count(
        "z-lab/Qwen3.6-35B-A3B-DFlash", 400_000_000,
        {"text_config": _QWEN38_27B_TEXT}) == 400_000_000


_QWEN4_35B = {
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40,
        "vocab_size": 248320, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "heads_per_ngram": 8, "ngram_size": 3, "ngram_vocab_size_base": 10_000_000,
        "ple_embed_dim": 2048, "ple_layer_ids": [2],
    },
}


def test_ngram_table_is_not_counted_as_parameters():
    # #1482: the safetensors headers hold a 20,480,458,752 element table.
    table = shm.ngram_table_params(_QWEN4_35B)
    assert table == 20_480_000_000
    full = 56_823_261_843
    assert correct_packed_param_count("Qwen/Qwen4-35B-A3B", full, _QWEN4_35B) == full - table
    # wolledotai/Qwen4-35B-A3B-TableFree keeps the config but not the table.
    assert correct_packed_param_count(
        "org/Qwen4-35B-A3B-TableFree", 36_343_000_000, _QWEN4_35B) == 36_343_000_000
    # Packed experts next to a table stored whole (26.2B reported), and both
    # packed: only the architecture says how large the model is.
    estimate = estimate_params_from_arch(_QWEN4_35B)
    for packed in (26_200_000_000, 7_100_000_000):
        assert correct_packed_param_count(
            "org/Qwen4-35B-A3B-4bit", packed, _QWEN4_35B) == estimate, packed
    # A draft head keeps its own count.
    assert correct_packed_param_count(
        "org/Qwen4-35B-A3B-DFlash2", 395_158_784, _QWEN4_35B) == 395_158_784
    # Configs without a usable table.
    text = _QWEN4_35B["text_config"]
    for unset in (None, 0, "2048", True):
        assert shm.ngram_table_params({"text_config": {**text, "ple_embed_dim": unset}}) == 0
    for cfg in (None, {}, {"text_config": None}, {"text_config": _QWEN38_27B_TEXT},
                {**text, "ple_layer_ids": None}, {**text, "ple_layer_ids": []}):
        assert shm.ngram_table_params(cfg) == 0


def test_both_entry_builders_record_the_ngram_table():
    def response(payload):
        return _FakeResponse(json.dumps(payload).encode(), None)

    full, table = 56_823_261_843, 20_480_000_000
    estimate = estimate_params_from_arch(_QWEN4_35B)
    for stored, params, expected in (
        (full, full - table, table),
        (26_200_000_000, estimate, table),  # packed weights
        (36_343_000_000, 36_343_000_000, None),  # repo without the table
    ):
        info = {"id": "org/Qwen4-35B-A3B-Tune", "pipeline_tag": "text-generation",
                "downloads": 10, "likes": 1, "tags": [], "config": {"model_type": "qwen4_moe"},
                "safetensors": {"total": stored}}
        with _FakeHF([response(info), response(_QWEN4_35B)]):
            scraped = shm.scrape_model(info["id"])
        with _FakeHF([response(_QWEN4_35B)]):
            discovered = shm._build_discovered_model({**info, "_total_params": stored})
        for built in (scraped, discovered):
            assert built["parameters_raw"] == params, built
            assert built.get("ngram_table_params") == expected, built
            assert expected or "ngram_table_params" not in built, built
    assert shm.extract_ngram_table(None, full, full) == {}
    assert shm.extract_ngram_table({"text_config": _QWEN38_27B_TEXT}, 7, 27) == {}


def test_retained_entries_that_count_an_ngram_table_are_refetched():
    stale = {"name": "org/Qwen4-35B-A3B-Tune", "format": "gguf", "hidden_size": 2048,
             "architecture": "qwen4_moe", "parameters_raw": 56_823_261_843}
    assert revalidation_priority(stale) == 2
    fresh = {**stale, "parameters_raw": 36_343_261_843,
             "weight_dtypes": {"BF16": 56_823_261_808, "I64": 35}}
    # The lower count is a correction, and is not fetched again.
    assert not revalidation_lost_parameters(stale, fresh)
    assert revalidation_priority(fresh) is None
    # Nor is a packed repo sized by its architecture.
    packed = {**fresh, "weight_dtypes": {"U32": 7_100_000_000}}
    assert revalidation_priority(packed) == 2
    assert revalidation_priority({**packed, "ngram_table_params": 20_480_000_000}) is None
    # A packed count is still rejected.
    assert revalidation_lost_parameters(
        stale, {"parameters_raw": 7_100_000_000, "weight_dtypes": {"U32": 7_100_000_000}})


def test_mirror_check_compares_stored_counts():
    model = {"name": "org/Qwen4-35B-A3B", "format": "gguf", "parameters_raw": 36_343_261_843,
             "weight_dtypes": {"BF16": 56_823_261_808, "I64": 35}}
    asked = []

    def resolve(repo_id, source_params=None):
        asked.append(source_params)
        return [], [("mirror/x-GGUF", None)]

    with patch.object(shm, "_load_gguf_cache", return_value={}), \
            patch.object(shm, "_save_gguf_cache"), \
            patch.object(shm, "_resolve_gguf_sources", side_effect=resolve), \
            contextlib.redirect_stdout(io.StringIO()):
        shm.enrich_gguf_sources([model, {"name": "org/plain", "parameters_raw": 7_000}])
    assert asked == [56_823_261_843, 7_000], asked


def test_name_declared_params():
    cases = {
        "Qwen/Qwen3-235B-A22B": 235e9,
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": 30e9,
        "Qwen/Qwen3.8-2.4T-A95B": 2.4e12,
        "meta-llama/Llama-3.1-8B-Instruct": 8e9,
        "ornith-ai/Ornith-1.0-35B": 35e9,
        "microsoft/bitnet-b1.58-2B-4T": 2e9,       # 4T is training tokens
        "tzervas/qwen2.5-coder-32b-bitnet-1.58b": 32e9,
        "mistralai/Mixtral-8x7B-Instruct-v0.1": None,  # 46.7B, not 7B
        "google/gemma-4-E4B-it": None,             # effective size
        "z-lab/Qwen3.6-35B-A3B-DFlash": None,      # draft head
        "deepseek-ai/DeepSeek-V4-Flash-0731": None,
    }
    for name, expected in cases.items():
        got = name_declared_params(name)
        assert got == (int(expected) if expected else None), (name, got)


def test_revalidation_keeps_the_retained_entry_on_a_sharp_parameter_drop():
    retained = {"parameters_raw": 22_300_000_000}
    assert revalidation_lost_parameters(retained, {"parameters_raw": 2_900_000_000})
    assert not revalidation_lost_parameters(retained, {"parameters_raw": 20_900_000_000})
    assert not revalidation_lost_parameters({"parameters_raw": 7_839_289_360},
                                            {"parameters_raw": 24_400_000_000})
    assert not revalidation_lost_parameters({}, {"parameters_raw": 1})


def test_revalidation_cooldown_stops_failures_holding_the_budget():
    today = datetime.date(2026, 9, 19)
    def awq(name, downloads, stamp=None):
        entry = {"name": name, "format": "awq", "hidden_size": None,
                 "release_date": "2026-01-01", "hf_downloads": downloads}
        if stamp:
            entry["_revalidated"] = stamp
        return entry
    recent = (today - datetime.timedelta(days=7)).isoformat()
    expired = (today - datetime.timedelta(days=REVALIDATION_COOLDOWN_DAYS)).isoformat()
    existing = [
        awq("gone/popular-AWQ", 9_000_000, recent),   # failed last week
        awq("gone/older-AWQ", 8_000_000, expired),    # cooldown over: retry
        awq("new/candidate-AWQ", 10),
        awq("bad/stamp-AWQ", 5, "not-a-date"),
    ]
    # Without the cooldown the two popular failures would take both slots.
    assert select_retained_for_revalidation(existing, set(), 2, today=today) == [
        "gone/older-AWQ", "new/candidate-AWQ"]
    assert "gone/popular-AWQ" not in select_retained_for_revalidation(
        existing, set(), 10, today=today)


def test_unquantized_in_the_name_is_not_prequantized():
    name = "google/gemma-3-1b-it-qat-int4-unquantized"
    assert not is_prequantized_repo(name, None)
    assert revalidation_priority({"name": name, "format": "gguf", "hidden_size": None,
                                  "release_date": "2025-04-01"}) is None
    # config.json still wins when it declares quantization outright.
    assert is_prequantized_repo(name, {"quantization_config": {"quant_method": "awq"}})
    assert is_prequantized_repo("org/model-int4", None)


class _FakeGgufProbes:
    """enrich_gguf_sources with probing replaced by a recorder: no network,
    cache in memory, optional pre-loaded cache."""

    def __init__(self, cache=None):
        self._cache = cache or {}

    def __enter__(self):
        self._saved = (shm._load_gguf_cache, shm._save_gguf_cache,
                       shm._resolve_gguf_sources)
        self.probed: list[str] = []
        self.cache_writes = 0
        self.saved_sizes: list[int] = []

        def resolve(repo_id, source_params=None):
            self.probed.append(repo_id)
            repo = f"unsloth/{repo_id.split('/')[-1]}-GGUF"
            return [{"repo": repo, "provider": "unsloth"}], [(repo, True)]

        def save(cache):
            self.cache_writes += 1
            self.saved_sizes.append(len(cache))

        shm._load_gguf_cache = lambda: dict(self._cache)
        shm._save_gguf_cache = save
        shm._resolve_gguf_sources = resolve
        self._quiet = contextlib.redirect_stdout(io.StringIO())
        self._quiet.__enter__()
        return self

    def __exit__(self, *exc):
        self._quiet.__exit__(*exc)
        (shm._load_gguf_cache, shm._save_gguf_cache,
         shm._resolve_gguf_sources) = self._saved


def test_gguf_probe_budget_goes_to_sourceless_popular_models_first():
    known = [{"repo": "bartowski/known-GGUF", "provider": "bartowski"}]
    models = [
        {"name": "org/has-sources-huge", "format": "gguf", "hf_downloads": 9_000_000,
         "gguf_sources": list(known)},
        {"name": "org/no-sources-small", "format": "gguf", "hf_downloads": 10},
        {"name": "org/no-sources-big", "format": "gguf", "hf_downloads": 5_000},
        {"name": "org/awq", "format": "awq", "hf_downloads": 99_000_000},
    ]
    with _FakeGgufProbes() as probes:
        shm.enrich_gguf_sources(models, threads=1, budget=2)
    # A probe can only add information where no source is known yet, so those
    # win the budget over a far more popular model that already has one.
    assert probes.probed == ["org/no-sources-big", "org/no-sources-small"]
    assert models[0]["gguf_sources"] == known, "deferred model keeps what it had"
    assert "gguf_sources" not in models[3], "non-GGUF formats are never probed"

    with _FakeGgufProbes() as probes:
        shm.enrich_gguf_sources(models, threads=1, budget=None)
    assert len(probes.probed) == 3


def test_published_checkpoints_never_take_gguf_sources():
    # ggml-org/Ergo-GGUF exists, and the 2026-12-14 run attached it to
    # Amazon-FMR/Ergo. A non-empty gguf_sources makes the Rust side read the
    # MXFP4 checkpoint as a GGUF master (is_prequantized() false), which
    # failed hf_models_include_amazon_ergo. That run also left the hit in the
    # restored probe cache, so the cached path must skip these repos too.
    hit = [{"repo": "ggml-org/Ergo-GGUF", "provider": "ggml-org"}]
    fresh = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cache = {"Amazon-FMR/Ergo": {"sources": hit, "checked": fresh}}
    models = [{"name": name, "format": fmt, "hf_downloads": 1}
              for name, (fmt, _quant) in shm.PUBLISHED_QUANT.items()]
    models.append({"name": "org/ordinary", "format": "gguf", "hf_downloads": 1})
    with _FakeGgufProbes(cache) as probes:
        assert shm.enrich_gguf_sources(models, threads=1) == 1
    assert probes.probed == ["org/ordinary"]
    for model in models[:-1]:
        assert "gguf_sources" not in model, model["name"]
    assert models[-1]["gguf_sources"], "ordinary models still enrich"


def test_deferred_model_falls_back_to_its_expired_cache_entry():
    stale = {"org/model": {
        "sources": [{"repo": "unsloth/model-GGUF", "provider": "unsloth"}],
        "checked": "2020-01-01T00:00:00+00:00",
    }}
    model = {"name": "org/model", "format": "gguf", "hf_downloads": 1}
    with _FakeGgufProbes(stale) as probes:
        shm.enrich_gguf_sources([model], threads=1, budget=0)
    assert probes.probed == []
    assert model["gguf_sources"] == stale["org/model"]["sources"]


def test_gguf_cache_is_saved_during_the_run_not_only_at_the_end():
    # The 2026-09-19 run was killed after 3,604 probes with nothing saved.
    models = [{"name": f"org/m{i}", "format": "gguf", "hf_downloads": i}
              for i in range(shm.GGUF_CACHE_SAVE_EVERY * 2 + 5)]
    with _FakeGgufProbes() as probes:
        shm.enrich_gguf_sources(models, threads=1, budget=None)
    assert probes.cache_writes == 3, probes.cache_writes  # two checkpoints + final
    # Each checkpoint includes the probe that triggered it.
    every = shm.GGUF_CACHE_SAVE_EVERY
    assert probes.saved_sizes == [every, every * 2, every * 2 + 5], probes.saved_sizes


def test_negative_gguf_probe_budget_probes_nothing():
    models = [{"name": f"org/m{i}", "format": "gguf", "hf_downloads": i} for i in range(5)]
    with _FakeGgufProbes() as probes:
        shm.enrich_gguf_sources(models, threads=1, budget=-1)
    assert probes.probed == []


def test_list_valued_expert_counts_do_not_crash_or_leak():
    # ERNIE-4.5-VL style: one entry per modality. This aborted the whole
    # 2026-09-19 weekly scrape with "can only concatenate list".
    ernie = {"hidden_size": 2560, "num_hidden_layers": 28, "vocab_size": 103424,
             "num_attention_heads": 20, "num_key_value_heads": 4,
             "moe_num_experts": [64, 64], "moe_top_k": [6, 6],
             "moe_intermediate_size": [1536, 512]}
    estimate = estimate_params_from_arch(ernie)
    assert isinstance(estimate, int) and estimate > 1e9, estimate
    assert correct_packed_param_count("org/ERNIE-VL-28B-A3B-AWQ", 5_000_000_000, ernie) > 5e9
    moe = detect_moe("org/ERNIE-VL", ernie, "ernie4_5_moe_vl", 28_000_000_000)
    assert moe["num_experts"] == 64 and moe["active_experts"] == 6, moe
    # Empty lists, zeros and bools are not counts.
    assert detect_moe("org/x", {"num_experts": [], "num_experts_per_tok": 0},
                      "llama", 1_000)["is_moe"] is False


def test_a_failing_estimate_keeps_the_reported_count():
    saved = shm.estimate_params_from_arch
    shm.estimate_params_from_arch = lambda config: [] + 1  # raises TypeError
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            assert correct_packed_param_count(
                "org/Odd-27B-AWQ", 7_000_000_000, {"hidden_size": 1}) == 7_000_000_000
        assert "architecture estimate failed" in err.getvalue()
    finally:
        shm.estimate_params_from_arch = saved


def test_malformed_text_config_does_not_abort():
    # text_config: null makes the estimator call .get() on None.
    with contextlib.redirect_stderr(io.StringIO()):
        assert correct_packed_param_count(
            "org/Odd-27B-AWQ", 7_000_000_000,
            {"hidden_size": 5120, "text_config": None}) >= 7_000_000_000


def test_one_broken_repo_is_skipped_not_fatal():
    saved = shm._build_discovered_model
    def boom(listing):
        raise RuntimeError("unexpected config shape")
    shm._build_discovered_model = boom
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            assert shm._build_discovered_model_safely({"id": "org/broken"}) is None
        assert "org/broken" in err.getvalue() and "RuntimeError" in err.getvalue()
        # Counted, so a builder bug that breaks everything still fails the run.
        assert shm.DISCOVERY_SKIPPED[-1] == "org/broken"
        assert shm.DISCOVERY_SKIP_LIMIT < 100
    finally:
        shm._build_discovered_model = saved


# --- release_date backfill (#176) --------------------------------------------


def _date_url(repo_id: str) -> str:
    return f"https://huggingface.co/api/models/{repo_id}?expand[]=createdAt"


class _DateCacheInMemory:
    """backfill_release_dates with the cache file replaced by a dict."""

    def __init__(self, preloaded: dict | None = None):
        self.cache = dict(preloaded or {})

    def __enter__(self):
        self._saved = (shm._load_release_date_cache, shm._save_release_date_cache)
        shm._load_release_date_cache = lambda: dict(self.cache)
        shm._save_release_date_cache = self._save
        self._quiet = contextlib.redirect_stdout(io.StringIO())
        self._quiet.__enter__()
        return self

    def _save(self, cache):
        self.cache = dict(cache)

    def __exit__(self, *exc):
        self._quiet.__exit__(*exc)
        shm._load_release_date_cache, shm._save_release_date_cache = self._saved


def _catalog():
    return [
        {"name": "org/small", "release_date": None, "hf_downloads": 5},
        {"name": "org/big", "release_date": None, "hf_downloads": 50},
        {"name": "org/dated", "release_date": "2023-01-01", "hf_downloads": 999},
        {"name": "org/throttled", "release_date": None, "hf_downloads": 1},
    ]


def test_discovery_listing_expands_created_at():
    url = shm._build_first_page_url("text-generation", "downloads", 1000)
    assert "expand[]=createdAt" in url
    for kept in ("expand[]=safetensors", "expand[]=config", "expand[]=cardData"):
        assert kept in url, url


def _gguf_listing(repo_id, gguf_total):
    return {"id": repo_id, "downloads": 500_000, "tags": [], "gguf": {"total": gguf_total}}


def _listing_stats():
    return {"total_seen": 0, "params_from_safetensors": 0, "params_from_config": 0,
            "skip_no_params": 0, "accepted": 0}


def test_gguf_header_count_beats_a_smaller_config_estimate():
    # unsloth/gpt-oss-20b-GGUF: the config estimate leaves out the 32 experts
    # (1.8B); the GGUF header says 20.9B.
    config = (b'{"hidden_size": 2880, "num_hidden_layers": 24, "vocab_size": 201088,'
              b' "intermediate_size": 2880}')
    with _FakeHF([_FakeResponse(config, None)]):
        accepted = shm._process_listing(
            _gguf_listing("unsloth/gpt-oss-20b-GGUF", 20_914_757_184),
            "text-generation", set(), set(), 10_000, True, _listing_stats())
    assert accepted is not None and accepted["_total_params"] == 20_914_757_184

    # A smaller header count (HF read the mmproj file) keeps the estimate.
    with _FakeHF([_FakeResponse(config, None)]):
        accepted = shm._process_listing(
            _gguf_listing("org/vision-GGUF", 460_000_000),
            "image-text-to-text", set(), set(), 10_000, True, _listing_stats())
    assert accepted["_total_params"] == 1_773_527_040

    # No config.json: still skipped, the header alone does not add a repo.
    url = "https://huggingface.co/org/no-config-GGUF/resolve/main/config.json"
    with _FakeHF([_http_error(url, 404)]):
        assert shm._process_listing(
            _gguf_listing("org/no-config-GGUF", 8_000_000_000),
            "text-generation", set(), set(), 10_000, True, _listing_stats()) is None

    # Multi-subfolder / Host-PLE Engram GGUF repos where HF sums multiple files
    # (37.8B reported on a 16B Compact-MoE with text_config) keep the pruned
    # architecture estimate instead of inflating 2.3x.
    compact_moe_cfg = (
        b'{"model_type": "qwen4_moe", "text_config": {"hidden_size": 2048,'
        b' "num_hidden_layers": 40, "vocab_size": 248320, "num_attention_heads": 16,'
        b' "num_key_value_heads": 2, "head_dim": 256, "num_experts": 112,'
        b' "num_experts_per_tok": 8, "moe_intermediate_size": 512,'
        b' "shared_expert_intermediate_size": 512}}'
    )
    with _FakeHF([_FakeResponse(compact_moe_cfg, None)]):
        accepted = shm._process_listing(
            _gguf_listing(
                "org/compact-moe-16B-A3B-GGUF",
                37_792_221_056,
            ),
            "image-text-to-text", set(), set(), 1_000, True, _listing_stats())
    assert accepted is not None
    assert 15_000_000_000 < accepted["_total_params"] < 19_000_000_000, accepted["_total_params"]

    # Null text_config or malformed dimensions in scrape_model skip cleanly
    # instead of raising AttributeError/TypeError.
    with _FakeHF([
        _FakeResponse(b'{"id": "org/null-tc-GGUF", "gguf": {"total": 8000000000}}', None),
        _FakeResponse(b'{"model_type": "broken", "text_config": null}', None),
    ]):
        assert shm.scrape_model("org/null-tc-GGUF") is None

    # Hybrid SSM GGUF repos (e.g. Nemotron-H 30B) never run the transformer
    # estimator (~101B) and instead use a trustworthy header count (~31.6B).
    nemotron_h_cfg = (
        b'{"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 56,'
        b' "vocab_size": 131072, "intermediate_size": 21504}'
    )
    with _FakeHF([
        _FakeResponse(
            b'{"id": "nvidia/Nemotron-H-30B-GGUF", "gguf": {"total": 31600000000}}',
            None,
        ),
        _FakeResponse(nemotron_h_cfg, None),
    ]):
        hybrid = shm.scrape_model("nvidia/Nemotron-H-30B-GGUF")
    assert hybrid is not None and hybrid["parameters_raw"] == 31_600_000_000

    # Hybrid SSM configs with explicit parameter fields (num_parameters /
    # n_params / total_params) keep that explicit count even without a size in
    # the repo name or a usable GGUF header.
    mamba_explicit_cfg = (
        b'{"model_type": "mamba", "num_parameters": 2770000000,'
        b' "hidden_size": 2560, "num_hidden_layers": 64, "vocab_size": 50280}'
    )
    with _FakeHF([_FakeResponse(mamba_explicit_cfg, None)]):
        accepted = shm._process_listing(
            {"id": "org/mamba-chat", "downloads": 500_000, "tags": []},
            "text-generation", set(), set(), 10_000, True, _listing_stats())
    assert accepted is not None and accepted["_total_params"] == 2_770_000_000

    with _FakeHF([
        _FakeResponse(b'{"id": "org/mamba-chat"}', None),
        _FakeResponse(mamba_explicit_cfg, None),
    ]):
        scraped_mamba = shm.scrape_model("org/mamba-chat")
    assert scraped_mamba is not None and scraped_mamba["parameters_raw"] == 2_770_000_000


def test_discovery_listing_expands_gguf():
    url = shm._build_first_page_url("text-generation", "downloads", 1000)
    assert "expand[]=gguf" in url, url


def test_backfill_fills_dates_most_downloaded_first_and_never_guesses():
    models = _catalog()
    script = [
        _FakeResponse(
            b'{"id": "org/big", "createdAt": "2024-11-25T15:06:15.000Z"}', None
        ),
        _http_error(_date_url("org/small"), 401),  # gone or private: no date
    ] + [
        _http_error(_date_url("org/throttled"), 429, ratelimit='"api";r=0;t=3')
        for _ in range(RATE_LIMIT_MAX_RETRIES + 1)
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory() as store:
        stats = shm.backfill_release_dates(models, limit=10, threads=1)
    assert [u.split("/models/")[1].split("?")[0] for u in hf.requests[:2]] == [
        "org/big",
        "org/small",
    ]
    assert models[1]["release_date"] == "2024-11-25"
    assert models[0]["release_date"] is None
    assert models[3]["release_date"] is None
    assert models[2]["release_date"] == "2023-01-01"
    assert stats["filled"] == 1 and stats["unknown"] == 1 and stats["unsettled"] == 1
    assert store.cache["org/big"]["release_date"] == "2024-11-25"
    assert store.cache["org/small"]["release_date"] is None
    assert "org/throttled" not in store.cache, store.cache


def test_backfill_respects_the_per_run_limit():
    models = _catalog()
    script = [
        _FakeResponse(
            b'{"id": "org/big", "createdAt": "2024-11-25T15:06:15.000Z"}', None
        ),
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory():
        stats = shm.backfill_release_dates(models, limit=1, threads=1)
    assert len(hf.requests) == 1
    assert stats["filled"] == 1 and stats["deferred"] == 2
    assert models[0]["release_date"] is None


def test_backfill_uses_the_cache_before_asking_hf():
    models = _catalog()
    preloaded = {
        "org/big": {
            "release_date": "2024-11-25",
            "checked": "2026-09-01T00:00:00+00:00",
        },
        "org/small": {
            "release_date": None,
            "checked": shm.datetime.now(shm.timezone.utc).isoformat(),
        },
    }
    script = [
        _FakeResponse(
            b'{"id": "org/throttled", "createdAt": "2025-02-02T00:00:00.000Z"}', None
        ),
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory(preloaded):
        stats = shm.backfill_release_dates(models, limit=10, threads=1)
    assert len(hf.requests) == 1 and "org/throttled" in hf.requests[0]
    assert models[1]["release_date"] == "2024-11-25"
    assert models[0]["release_date"] is None
    assert models[3]["release_date"] == "2025-02-02"
    assert stats["from_cache"] == 1 and stats["unknown"] == 1 and stats["filled"] == 2


def test_stale_negative_is_asked_again():
    models = [{"name": "org/small", "release_date": None, "hf_downloads": 5}]
    preloaded = {
        "org/small": {"release_date": None, "checked": "2026-01-01T00:00:00+00:00"},
    }
    script = [
        _FakeResponse(
            b'{"id": "org/small", "createdAt": "2026-03-03T00:00:00.000Z"}', None
        ),
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory(preloaded):
        shm.backfill_release_dates(models, limit=10, threads=1)
    assert len(hf.requests) == 1
    assert models[0]["release_date"] == "2026-03-03"


def test_a_repo_without_created_at_stays_null_and_is_remembered():
    models = [{"name": "org/nodate", "release_date": None, "hf_downloads": 5}]
    with (
        _FakeHF([_FakeResponse(b'{"id": "org/nodate"}', None)]),
        _DateCacheInMemory() as store,
    ):
        stats = shm.backfill_release_dates(models, limit=10, threads=1)
    assert models[0]["release_date"] is None
    assert stats["unknown"] == 1 and stats["filled"] == 0
    assert store.cache["org/nodate"]["release_date"] is None


def test_transient_errors_are_not_cached_as_no_date():
    models = [
        {"name": "org/flaky", "release_date": None, "hf_downloads": 9},
        {"name": "org/offline", "release_date": None, "hf_downloads": 5},
        {"name": "org/gone", "release_date": None, "hf_downloads": 1},
    ]
    script = [
        _http_error(_date_url("org/flaky"), 503),
        urllib.error.URLError("connection reset"),
        _http_error(_date_url("org/gone"), 404),
    ]
    with _FakeHF(script), _DateCacheInMemory() as store:
        stats = shm.backfill_release_dates(models, limit=10, threads=1)
    assert all(m["release_date"] is None for m in models)
    assert stats["unsettled"] == 2 and stats["unknown"] == 1 and stats["filled"] == 0
    # A 5xx or a dropped connection says nothing about the repo: ask again
    # next run instead of remembering "no date" for GGUF_CACHE_MAX_AGE_DAYS.
    assert "org/flaky" not in store.cache and "org/offline" not in store.cache
    assert store.cache["org/gone"]["release_date"] is None


def test_malformed_success_responses_do_not_abort_the_run_or_get_cached():
    models = [
        {"name": "org/null-body", "release_date": None, "hf_downloads": 9},
        {"name": "org/list-body", "release_date": None, "hf_downloads": 8},
        {"name": "org/numeric-date", "release_date": None, "hf_downloads": 7},
        {"name": "org/zero-date", "release_date": None, "hf_downloads": 6},
        {"name": "org/garbage-date", "release_date": None, "hf_downloads": 5},
        {"name": "org/truncated", "release_date": None, "hf_downloads": 4},
        {"name": "org/fine", "release_date": None, "hf_downloads": 3},
    ]
    script = [
        _FakeResponse(b"null", None),
        _FakeResponse(b"[]", None),
        _FakeResponse(b'{"id": "org/numeric-date", "createdAt": 1700000000}', None),
        _FakeResponse(b'{"id": "org/zero-date", "createdAt": 0}', None),
        _FakeResponse(b'{"id": "org/garbage-date", "createdAt": "yesterday"}', None),
        http.client.IncompleteRead(b'{"id": "org/tru'),
        _FakeResponse(b'{"id": "org/fine", "createdAt": "2025-05-05T00:00:00.000Z"}', None),
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory() as store:
        stats = shm.backfill_release_dates(models, limit=10, threads=1)
    # Each odd answer is contained to its repository: the run reaches the
    # last model instead of dying on the first AttributeError or TypeError,
    # and none of them is remembered as "no date".
    assert len(hf.requests) == 7
    assert models[-1]["release_date"] == "2025-05-05"
    assert all(m["release_date"] is None for m in models[:-1])
    assert stats["filled"] == 1 and stats["unsettled"] == 6 and stats["unknown"] == 0
    assert set(store.cache) == {"org/fine"}, store.cache


def _migration_timestamp_reads_as_no_date(created_at: str) -> None:
    models = [
        {"name": "org/popular-undated", "release_date": None, "hf_downloads": 999},
        {"name": "org/legacy", "release_date": "2022-03-02", "hf_downloads": 5},
        {"name": "org/same-day", "release_date": "2022-03-02", "hf_downloads": 3},
    ]
    # A day-only date cached by an earlier run is not trusted either.
    preloaded = {
        "org/legacy": {
            "release_date": "2022-03-02",
            "checked": shm.datetime.now(shm.timezone.utc).isoformat(),
        },
    }
    script = [
        _FakeResponse(
            f'{{"id": "org/legacy", "createdAt": "{created_at}"}}'.encode(), None
        ),
        _FakeResponse(
            b'{"id": "org/same-day", "createdAt": "2022-03-02T08:15:00.000Z"}', None
        ),
    ]
    with _FakeHF(script) as hf, _DateCacheInMemory(preloaded) as store:
        stats = shm.backfill_release_dates(models, limit=2, threads=1)
    # Stored migration days are re-checked ahead of the undated backlog, so
    # the existing catalog is cleaned in the same run.
    assert [u.split("/models/")[1].split("?")[0] for u in hf.requests] == [
        "org/legacy",
        "org/same-day",
    ]
    assert models[1]["release_date"] is None
    assert models[2]["release_date"] == "2022-03-02"
    assert stats["cleared"] == 1 and stats["deferred"] == 1
    assert store.cache["org/legacy"]["release_date"] is None
    assert store.cache["org/same-day"]["not_migration"] is True
    # The next run trusts the cache: only the deferred model is asked, the
    # confirmed day is left alone and the cleared entry stays null.
    script = [_http_error(_date_url("org/popular-undated"), 404)]
    with _FakeHF(script) as hf, _DateCacheInMemory(store.cache) as store:
        stats = shm.backfill_release_dates(models, limit=2, threads=1)
    assert [u.split("/models/")[1].split("?")[0] for u in hf.requests] == [
        "org/popular-undated"
    ]
    assert models[1]["release_date"] is None
    assert models[2]["release_date"] == "2022-03-02"
    assert stats["lookups"] == 1 and stats["filled"] == 0 and stats["cleared"] == 0
    # An entry that lost its date gets the confirmed day back from the cache.
    models[2]["release_date"] = None
    with _FakeHF([]) as hf, _DateCacheInMemory(store.cache):
        shm.backfill_release_dates(models, limit=2, threads=1)
    assert hf.requests == [] and models[2]["release_date"] == "2022-03-02"
    # Fresh listings and model info go through the same exact match.
    assert shm.release_date_from_created_at(created_at) is None
    assert shm.release_date_from_created_at("2022-03-02T08:15:00.000Z") == "2022-03-02"


def test_hf_migration_timestamp_04_is_no_date():
    _migration_timestamp_reads_as_no_date("2022-03-02T23:29:04.000Z")


def test_hf_migration_timestamp_05_is_no_date():
    _migration_timestamp_reads_as_no_date("2022-03-02T23:29:05.000Z")


def test_native_fp4_repos_are_labelled_not_given_llamacpp_quants():
    """v1.1.19 on a Strix Halo ranked NVFP4 safetensors repos #1 via llama.cpp
    because the scraper filed them as gguf/Q4_K_M. Keep the format but say FP4."""
    modelopt = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    assert shm.detect_quant_format("nvidia/Some-Model-FP4", modelopt) == ("gguf", "NVFP4")
    custom = {"quantization_config": {"quant_method": "pretensor_nvfp4_weight_only"}}
    assert shm.detect_quant_format("someone/Model", custom) == ("gguf", "NVFP4")
    ct = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}}
            },
        }
    }
    assert shm.detect_quant_format("RedHatAI/Model-NVFP4", ct) == ("gguf", "NVFP4")
    # Name only (config.json missing or unquantized).
    assert shm.detect_quant_format("Org/Qwen3-235B-NVFP4", None) == ("gguf", "NVFP4")
    assert shm.detect_quant_format("amd/Model-MXFP4", {}) == ("gguf", "MXFP4")
    # GGUF and MLX conversions of FP4 models are not vLLM safetensors.
    assert shm.detect_quant_format("unsloth/Model-MXFP4-GGUF", None)[1] != "MXFP4"
    assert shm.detect_quant_format("mlx-community/Model-mxfp4", None)[1] != "MXFP4"
    # gpt-oss ships quant_method=mxfp4 but llama.cpp converts it natively.
    gpt_oss = {"quantization_config": {"quant_method": "mxfp4"}}
    assert shm.detect_quant_format("openai/gpt-oss-20b", gpt_oss) == ("gguf", "Q4_K_M")
    # ...and so do fine-tunes that keep it, even when the name says MXFP4.
    davidau = "DavidAU/OpenAI-gpt-oss-20B-INSTRUCT-Heretic-Uncensored-MXFP4"
    assert shm.detect_quant_format(davidau, gpt_oss) == ("gguf", "Q4_K_M")
    assert shm.detect_quant_format(davidau, None)[1] != "MXFP4"
    # An explicit NVFP4 config wins over the gpt-oss name exception.
    modelopt_oss = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    assert shm.detect_quant_format("owner/gpt-oss-20b-modelopt", modelopt_oss) == ("gguf", "NVFP4")
    # A real NVFP4 requantization of gpt-oss is still vLLM-only.
    assert shm.detect_quant_format("someone/gpt-oss-120b-NVFP4", None) == ("gguf", "NVFP4")
    # Integer 4-bit compressed-tensors stays as before.
    w4 = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"g": {"weights": {"type": "int", "num_bits": 4}}},
        }
    }
    assert shm.detect_quant_format("RedHatAI/Model-W4A16", w4)[1] not in ("NVFP4", "MXFP4")
    # Amazon Ergo's primary repo is quant_method=mxfp4 but the name does not
    # say so. gpt-oss keeps the llama.cpp placeholder.
    ergo = {"quantization_config": {"quant_method": "mxfp4"}}
    assert shm.detect_quant_format("Amazon-FMR/Ergo", ergo) == ("gguf", "MXFP4")
    assert shm.detect_quant_format("openai/gpt-oss-20b", ergo) == ("gguf", "Q4_K_M")


def test_whisper_catalog_refresh():
    catalog = Path(__file__).resolve().parents[1] / "llmfit-core/data/hf_models.json"
    models = {m["name"]: m for m in json.loads(catalog.read_text())}
    for size in ("tiny", "base", "small"):
        for suffix in ("", ".en"):
            name = f"openai/whisper-{size}{suffix}"
            assert name in shm.TARGET_MODELS, name
            model = models[name]
            if suffix:
                assert model["languages"] == ["en"]
            else:
                assert {"en", "de"} <= set(model["languages"])
            assert model["architecture"] == "whisper"
            assert model["pipeline_tag"] == "automatic-speech-recognition"
            assert model["quantization"] == "F16"
            assert model["capabilities"] == ["audio"]
            assert model["context_length"] == 448
            assert "whisper.cpp" in model["_audio_backends"]

    info = {
        "config": {"model_type": "whisper"},
        "pipeline_tag": "automatic-speech-recognition",
        "safetensors": {"total": 37_760_256},
        "tags": ["tf", "en"],
        "cardData": {"language": ["en"]},
    }
    config = {"model_type": "whisper", "max_source_positions": 1500, "max_target_positions": 448}
    with patch.object(shm, "fetch_model_info", return_value=info), \
            patch.object(shm, "fetch_config_json", side_effect=[config, None]):
        name = "openai/whisper-tiny.en"
        fresh = shm.scrape_model(name)
        assert fresh["parameters_raw"] == 37_760_256
        assert fresh["languages"] == ["en"]
        assert fresh["context_length"] == 448
        assert fresh["quantization"] == "F16"
        assert fresh["format"] == "safetensors"
        assert fresh["capabilities"] == ["audio"]
        assert "transcription" in fresh["use_case"].lower()
        assert shm.scrape_model(name) is None  # Retain the previous entry.


def test_ergo_checkpoint_metadata():
    # MXFP8 safetensors.total counts one U8 scale per 32 FP8 weights.
    mxfp8 = {
        "parameters": {
            "F32": 2_283_306_752,
            "BF16": 20_935_868_416,
            "F8_E4M3": 1_082_331_758_592,
            "U8": 33_822_867_456,
        },
        "total": 1_139_373_801_216,
    }
    assert shm.safetensors_param_count(mxfp8) == 1_105_550_933_760
    # No aggregate total: sum the dtype counts and drop the scales once.
    # max(dtype) minus scales would be 1,048,508,891,136.
    missing_total = {"parameters": mxfp8["parameters"]}
    assert shm.safetensors_param_count(missing_total) == 1_105_550_933_760
    # MXFP4's U8 figure is the packed expert count, not a 1/32 scale.
    mxfp4 = {
        "parameters": {"F32": 2_283_306_752, "BF16": 20_935_868_416, "U8": 1_082_331_758_592},
        "total": 1_105_550_933_760,
    }
    assert shm.safetensors_param_count(mxfp4) == 1_105_550_933_760

    arch = shm.extract_arch_metadata({
        "hidden_size": 8192, "num_hidden_layers": 64, "num_attention_heads": 64,
        "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 262144,
        "moe_intermediate_size": 4096, "shared_intermediate_size": 8192,
        "max_position_embeddings": 1_048_576,
    })
    assert arch["shared_expert_intermediate_size"] == 8192
    assert arch["num_hidden_layers"] == 64
    assert shm.infer_context_length({
        "max_position_embeddings": 1_048_576,
    }) == 1_048_576

    fmt, quant = shm.published_quant("Amazon-FMR/Ergo-bf16", "gguf", "Q4_K_M")
    assert (fmt, quant) == ("gguf", "BF16")
    fmt, quant = shm.published_quant("Amazon-FMR/Ergo-mxfp8", "gguf", "Q4_K_M")
    assert (fmt, quant) == ("gguf", "MXFP8")
    # Other MXFP8 siblings keep the Q4 estimate.
    assert shm.published_quant("MiniMaxAI/MiniMax-M3-MXFP8", "gguf", "Q4_K_M") == (
        "gguf", "Q4_K_M",
    )
    ram, rec = shm.estimate_ram(1_105_550_933_760, "MXFP8")
    assert ram > 1200 and rec > ram
    bf16_vram = shm.estimate_vram(1_105_550_933_760, "BF16")
    assert bf16_vram > shm.estimate_vram(1_105_550_933_760, "MXFP8")


_ERGO_MXFP4_CONFIG = {
    "model_type": "ergo", "hidden_size": 8192, "num_hidden_layers": 64,
    "vocab_size": 262144, "num_attention_heads": 64, "num_key_value_heads": 8,
    "head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
    "moe_intermediate_size": 4096, "shared_intermediate_size": 8192,
    "quantization_config": {"quant_method": "mxfp4"},
}


def test_ergo_reupload_is_capped_at_its_base_model_count():
    base_repo = "Amazon-FMR/Ergo-bf16"
    full_count = 1_105_550_933_760
    metadata = {
        "cardData": {"base_model": base_repo},
        "config": {"model_type": "ergo"}, "pipeline_tag": "text-generation",
        "downloads": 278, "likes": 0,
    }

    def response(payload):
        return _FakeResponse(json.dumps(payload).encode(), None)

    shm._REPO_PARAMS_CACHE.clear()
    try:
        with _FakeHF([
            response({**metadata, "safetensors": {"total": full_count}}),
            response(_ERGO_MXFP4_CONFIG),
            response(_ERGO_MXFP4_CONFIG),
            response({"safetensors": {"total": full_count}}),
        ]) as hf:
            original = shm.scrape_model("Amazon-FMR/Ergo")
            mirror = shm._build_discovered_model({
                **metadata, "id": "ml-resources/Ergo",
                "_total_params": 598_207_921_920,
            })
        assert original["parameters_raw"] == full_count, original["parameter_count"]
        assert mirror["parameters_raw"] == full_count, mirror["parameter_count"]
        assert hf.requests.count(f"{shm.HF_API}/{base_repo}") == 1, hf.requests
    finally:
        shm._REPO_PARAMS_CACHE.clear()


def test_param_estimate_reads_ergo_shared_intermediate_size():
    assert estimate_params_from_arch(_ERGO_MXFP4_CONFIG) == 1_676_245_204_992


def test_packed_count_rescue_survives_unavailable_base_metadata():
    repo_id = "ml-resources/Ergo"
    reported = 598_207_921_920
    fallback = correct_packed_param_count(repo_id, reported, _ERGO_MXFP4_CONFIG)
    base = "Amazon-FMR/Ergo-bf16"
    url = f"{shm.HF_API}/{base}"
    shm._REPO_PARAMS_CACHE.clear()
    try:
        with _FakeHF([
            _http_error(url, 503),
            _FakeResponse(b'{"safetensors": {"total": 1105550933760}}', None),
            _FakeResponse(b'{"safetensors": {"total": 500000000000}}', None),
        ]) as hf:
            for unfit in ([base, "Amazon-FMR/Ergo"], {"id": base}, repo_id.upper()):
                assert correct_packed_param_count(
                    repo_id, reported, _ERGO_MXFP4_CONFIG, card_data={"base_model": unfit},
                ) == fallback
            assert not hf.requests

            card = {"base_model": [base]}
            assert correct_packed_param_count(
                repo_id, reported, _ERGO_MXFP4_CONFIG, card_data=card,
            ) == fallback
            for _ in range(2):
                assert correct_packed_param_count(
                    repo_id, reported, _ERGO_MXFP4_CONFIG, card_data=card,
                ) == 1_105_550_933_760
            assert hf.requests == [url, url]

            assert correct_packed_param_count(
                repo_id, reported, _ERGO_MXFP4_CONFIG,
                card_data={"base_model": "org/smaller-base"},
            ) == fallback
    finally:
        shm._REPO_PARAMS_CACHE.clear()


def test_packed_base_model_count_does_not_cap_the_rescue():
    # A base that also stores packed weights reports the same understated
    # count, so it says nothing about the logical size.
    repo_id = "org/Qwen3.8-27B-AWQ-reupload"
    reported = 7_839_289_360
    quantized = {"text_config": _QWEN38_27B_TEXT,
                 "quantization_config": {"quant_method": "compressed-tensors"}}
    fallback = correct_packed_param_count(repo_id, reported, quantized)
    shm._REPO_PARAMS_CACHE.clear()
    try:
        with _FakeHF([
            _FakeResponse(b'{"safetensors": {"total": 7839289360}}', None),
        ]):
            assert correct_packed_param_count(
                repo_id, reported, quantized,
                card_data={"base_model": "TelperionAI/Qwen3.8-27B-INT4-AWQ-GPTQ"},
            ) == fallback
    finally:
        shm._REPO_PARAMS_CACHE.clear()


def test_preserve_keeps_moe_fields_when_the_config_fetch_drops():
    old = {
        "num_attention_heads": 64, "num_key_value_heads": 8, "num_hidden_layers": 80,
        "context_length": 1_000_000, "is_moe": True, "num_experts": 32,
        "active_experts": 2, "active_parameters": 45_900_000_000,
    }
    fresh = {
        "num_attention_heads": None, "num_key_value_heads": None, "num_hidden_layers": None,
        "context_length": 4096, "is_moe": False, "num_experts": None,
        "active_experts": None, "active_parameters": None,
    }
    restored = preserve_existing_metadata(old, fresh)
    assert "is_moe" in restored
    assert fresh["is_moe"] is True and fresh["num_experts"] == 32
    assert fresh["active_parameters"] == 45_900_000_000

    # A fresh scrape that saw a full config says dense: believe it.
    fresh_dense = {"num_attention_heads": 64, "context_length": 32768, "is_moe": False}
    assert "is_moe" not in preserve_existing_metadata(dict(old), fresh_dense)
    assert fresh_dense["is_moe"] is False


def test_gated_llama_405b_gets_real_head_counts():
    """meta-llama 405B config.json is gated (401), so a tokenless scrape left
    heads null and cluster mode could not refuse a 3-way TP split."""
    m = {"name": "meta-llama/Llama-3.1-405B-Instruct", "num_attention_heads": None,
         "num_key_value_heads": None, "context_length": 4096}
    filled = shm.apply_gated_arch_fallback(m)
    assert m["num_attention_heads"] == 128 and m["num_key_value_heads"] == 8
    assert m["context_length"] == 131072 and "context_length" in filled
    # Never overwrite what a real config fetch returned.
    m2 = {"name": "meta-llama/Llama-3.1-405B", "num_attention_heads": 1,
          "context_length": 8192}
    shm.apply_gated_arch_fallback(m2)
    assert m2["num_attention_heads"] == 1 and m2["context_length"] == 8192
    assert shm.apply_gated_arch_fallback({"name": "other/model"}) == []


def test_retained_whisper_medium_sizing():
    # ASR is outside discovery. Check the retained entry against the HF
    # safetensors total rather than OpenAI's nominal 769M.
    catalog = Path(__file__).resolve().parents[1] / "llmfit-core/data/hf_models.json"
    model, = (m for m in json.loads(catalog.read_text()) if m["name"] == "openai/whisper-medium")
    params = 763_857_920
    assert model["parameters_raw"] == params, model["parameters_raw"]
    assert model["parameter_count"] == shm.format_param_count(params)
    assert model["quantization"] == "F16"
    assert (model["min_ram_gb"], model["recommended_ram_gb"]) == shm.estimate_ram(params, "F16")
    assert model["min_vram_gb"] == shm.estimate_vram(params, "F16")
    assert model["_audio_vram_gb"] == round(params * 2 / 1024**3, 1)


if __name__ == "__main__":
    tests = [
        test_card_languages_allow_iso3_without_trusting_generic_tags,
        test_preserves_architecture_when_config_fetch_misses,
        test_does_not_invent_heads_the_catalog_never_had,
        test_mass_drop_limit_would_have_caught_2026_08_28,
        test_parses_hf_ratelimit_header,
        test_429_sleeps_to_the_reset_then_retries,
        test_429_is_counted_per_caller_kind,
        test_retry_after_wins_over_ratelimit_reset,
        test_spent_window_on_a_200_holds_the_next_request,
        test_buckets_pause_independently,
        test_config_json_429_after_retries_is_none_but_never_silent,
        test_non_429_errors_pass_through_untouched,
        test_bucket_named_by_the_response_drives_the_retry_wait,
        test_wait_is_capped_against_bogus_reset_values,
        test_in_flight_threads_report_one_pause_not_eight,
        test_gguf_projector_availability_from_existing_probe,
        test_exhausted_gguf_probe_is_not_cached_as_a_miss,
        test_rate_limited_base_lookup_is_not_cached_as_no_size,
        test_failed_lookup_is_unknown_not_a_miss,
        test_missing_gguf_repo_is_still_cached_as_a_miss,
        test_context_lengths_reject_oversized_and_boolean_values,
        test_context_scaling_overflow_falls_back,
        test_yarn_context_is_not_scaled_twice,
        test_rope_factor_still_scales_a_pre_scaling_window,
        test_llama3_rope_scaling_keeps_the_stated_window,
        test_detects_moe_under_family_specific_key_names,
        test_arch_metadata_drops_unset_sentinels,
        test_arch_metadata_reads_tie_word_embeddings,
        test_param_estimate_sees_the_same_experts_as_detection,
        test_revalidation_ranks_uncorrectable_packed_counts_first,
        test_revalidation_flags_suspect_context_but_not_a_missing_date,
        test_revalidation_selection_respects_budget_and_skips_fresh_entries,
        test_packed_count_is_rescued_by_the_architecture_estimate,
        test_hybrid_ssm_models_are_never_sized_by_the_estimator,
        test_estimate_is_capped_by_the_size_the_name_declares,
        test_ngram_table_is_not_counted_as_parameters,
        test_both_entry_builders_record_the_ngram_table,
        test_retained_entries_that_count_an_ngram_table_are_refetched,
        test_mirror_check_compares_stored_counts,
        test_name_declared_params,
        test_revalidation_keeps_the_retained_entry_on_a_sharp_parameter_drop,
        test_revalidation_cooldown_stops_failures_holding_the_budget,
        test_unquantized_in_the_name_is_not_prequantized,
        test_gguf_probe_budget_goes_to_sourceless_popular_models_first,
        test_deferred_model_falls_back_to_its_expired_cache_entry,
        test_published_checkpoints_never_take_gguf_sources,
        test_gguf_cache_is_saved_during_the_run_not_only_at_the_end,
        test_negative_gguf_probe_budget_probes_nothing,
        test_list_valued_expert_counts_do_not_crash_or_leak,
        test_a_failing_estimate_keeps_the_reported_count,
        test_malformed_text_config_does_not_abort,
        test_one_broken_repo_is_skipped_not_fatal,
        test_discovery_listing_expands_created_at,
        test_gguf_header_count_beats_a_smaller_config_estimate,
        test_discovery_listing_expands_gguf,
        test_backfill_fills_dates_most_downloaded_first_and_never_guesses,
        test_backfill_respects_the_per_run_limit,
        test_backfill_uses_the_cache_before_asking_hf,
        test_stale_negative_is_asked_again,
        test_a_repo_without_created_at_stays_null_and_is_remembered,
        test_transient_errors_are_not_cached_as_no_date,
        test_malformed_success_responses_do_not_abort_the_run_or_get_cached,
        test_hf_migration_timestamp_04_is_no_date,
        test_hf_migration_timestamp_05_is_no_date,
        test_native_fp4_repos_are_labelled_not_given_llamacpp_quants,
        test_whisper_catalog_refresh,
        test_ergo_checkpoint_metadata,
        test_ergo_reupload_is_capped_at_its_base_model_count,
        test_param_estimate_reads_ergo_shared_intermediate_size,
        test_packed_count_rescue_survives_unavailable_base_metadata,
        test_packed_base_model_count_does_not_cap_the_rescue,
        test_preserve_keeps_moe_fields_when_the_config_fetch_drops,
        test_gated_llama_405b_gets_real_head_counts,
        test_retained_whisper_medium_sizing,
        test_both_entry_builders_record_weight_dtypes_and_latent_attention,
        test_mla_fields_survive_a_dropped_fetch_without_head_counts,
        test_latent_attention_is_read_from_the_level_that_states_it,
        test_a_config_that_is_not_mla_gets_no_latent_fields,
        test_weight_dtypes_record_what_the_repo_stores,
        test_preserve_keeps_the_new_fields_only_when_their_fetch_dropped,
    ]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
