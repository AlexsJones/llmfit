#!/usr/bin/env python3
"""No-network tests for the benchmark cache scraper."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrape_benchmarks as scraper  # noqa: E402

FIRST = scraper.HARDWARE_PRESETS[0]
SECOND = scraper.HARDWARE_PRESETS[1]
THIRD = scraper.HARDWARE_PRESETS[2]


class BenchmarkCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        previous = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, previous)
        self.path = Path("llmfit-core/data/benchmark_cache.json")
        self.path.parent.mkdir(parents=True)

    def write_cache(self, presets):
        self.path.write_text(
            json.dumps(
                {
                    "scraped_at": "2026-01-01T00:00:00Z",
                    "presets": presets,
                }
            )
        )

    def run_scraper(self, responses):
        responses = list(responses)

        def fake_urlopen(request, timeout=None):
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return io.BytesIO(
                response
                if isinstance(response, bytes)
                else json.dumps(response).encode()
            )

        labels = ",".join(p["label"] for p in (FIRST, SECOND, THIRD)[: len(responses)])
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["scrape_benchmarks.py", "--presets", labels]),
            patch.dict(os.environ, {"LOCALMAXXING_API_KEY": ""}),
            patch.object(scraper.urllib.request, "urlopen", side_effect=fake_urlopen),
            patch.object(scraper.time, "sleep"),
            contextlib.redirect_stdout(output),
        ):
            scraper.main()
        self.assertEqual(responses, [])
        return json.loads(self.path.read_text()), output.getvalue()

    def previous(self):
        return {
            p["label"]: {"rows": [{"id": f"old-{i}"}], "total": 10 + i}
            for i, p in enumerate((FIRST, SECOND, THIRD))
        }

    def test_failed_fetch_keeps_cached_preset_and_saves_successful_updates(self):
        errors = [
            urllib.error.HTTPError(
                "https://example.com", 429, "Too Many Requests", {}, None
            ),
            urllib.error.HTTPError(
                "https://example.com", 503, "Service Unavailable", {}, None
            ),
            urllib.error.URLError("network unreachable"),
            TimeoutError("timed out"),
            b"not json",
        ]
        for error in errors:
            with self.subTest(error=str(error)):
                previous = self.previous()
                self.write_cache(previous)
                fresh = {"rows": [{"id": "new"}], "total": 1}
                result, output = self.run_scraper([error, fresh, error])
                self.assertEqual(
                    result["presets"][FIRST["label"]], previous[FIRST["label"]]
                )
                self.assertEqual(result["presets"][SECOND["label"]], fresh)
                self.assertEqual(
                    result["presets"][THIRD["label"]], previous[THIRD["label"]]
                )
                self.assertIn("kept cached results", output)
                self.assertIn("Wrote 3 total benchmark results", output)

    def test_successful_empty_response_replaces_cached_preset(self):
        self.write_cache(self.previous())
        empty = {"rows": [], "total": 0}
        result, _ = self.run_scraper([empty])
        self.assertEqual(result["presets"][FIRST["label"]], empty)

    def test_failed_fetch_without_cached_preset_writes_empty_result(self):
        error = urllib.error.URLError("network unreachable")
        result, _ = self.run_scraper([error])
        self.assertEqual(result["presets"][FIRST["label"]], {"rows": [], "total": 0})

        previous = {FIRST["label"]: self.previous()[FIRST["label"]]}
        self.write_cache(previous)
        result, _ = self.run_scraper([error, error])
        self.assertEqual(result["presets"][FIRST["label"]], previous[FIRST["label"]])
        self.assertEqual(result["presets"][SECOND["label"]], {"rows": [], "total": 0})

    def test_failed_fetch_does_not_overwrite_unreadable_cache(self):
        self.path.write_text("{broken")
        with self.assertRaises(json.JSONDecodeError):
            self.run_scraper([urllib.error.URLError("network unreachable")])
        self.assertEqual(self.path.read_text(), "{broken")


if __name__ == "__main__":
    unittest.main()
