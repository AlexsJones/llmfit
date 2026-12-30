#!/usr/bin/env python3
"""Offline checks for collect_benchmark_evidence.py. No API calls."""

import unittest

import collect_benchmark_evidence as c

MODEL = "Qwen/Qwen4-35B-A3B"
URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B"
PAGE = """# Qwen4-35B-A3B
Qwen4-35B-A3B scores 71.5 on GPQA Diamond.
| Benchmark | Qwen4-35B-A3B | Other-9B |
|---|---|---|
| **LiveCodeBench v6** | 80.2 | 61.0 |
"""


def result(**changes):
    row = {
        "benchmark": "LiveCodeBench v6",
        "task": "coding",
        "score": 80.2,
        "source_url": URL + "/",
        "quote": "| LiveCodeBench v6 | 80.2 | 61.0 |",
    }
    return {**row, **changes}


def run(*results, text=PAGE):
    return c.extract(
        {
            "results": [{"url": URL, "title": "card", "text": text, "publishedDate": "2026-12-03T00:00:00Z"}],
            "output": {"content": {"results": list(results)}},
        },
        MODEL,
    )


class EvidenceTest(unittest.TestCase):
    def reason(self, *args, **kwargs):
        kept, rejected = run(*args, **kwargs)
        self.assertEqual(kept, [])
        return rejected[0][0]

    def test_score_from_another_models_column_is_unconfirmed(self):
        kept, _ = run(result(score=61.0))
        self.assertEqual(kept[0]["attribution"], "unconfirmed")

    def test_a_different_variant_of_the_benchmark_is_unconfirmed(self):
        kept, _ = run(result(benchmark="LiveCodeBench Pro"))
        self.assertEqual(kept[0]["attribution"], "unconfirmed")

    def test_base_checkpoint_score_is_rejected(self):
        self.assertEqual(
            self.reason(result(benchmark="LiveCodeBench v6 (Qwen4-Base)")), "score is for a base checkpoint"
        )

    def test_score_in_two_columns_is_unconfirmed(self):
        row = "| LiveCodeBench v6 | 80.2 | 80.2 |"
        kept, _ = run(result(quote=row), text=PAGE.replace("61.0", "80.2"))
        self.assertEqual(kept[0]["attribution"], "unconfirmed")

    def test_score_under_the_models_column_is_confirmed(self):
        kept, rejected = run(result())
        self.assertEqual(rejected, [])
        self.assertEqual(kept[0]["attribution"], "column")
        self.assertEqual(kept[0]["published"], "2026-12-03")

    def test_sentence_naming_model_and_benchmark(self):
        quote = "Qwen4-35B-A3B scores 71.5 on GPQA Diamond."
        kept, _ = run(result(benchmark="GPQA Diamond", task="reasoning", score=71.5, quote=quote))
        self.assertEqual(kept[0]["attribution"], "quote")

    def test_unsupported_results_are_rejected(self):
        self.assertEqual(self.reason(result(quote="LiveCodeBench v6 | 88.8")), "quote is not on the page")
        self.assertEqual(self.reason(result(score=80)), "score is not in the quote")
        self.assertEqual(
            self.reason(result(source_url="https://example.com")), "source was not among the search results"
        )
        self.assertEqual(
            self.reason(result(), text=PAGE.replace("Qwen4-35B-A3B", "Qwen4-9B")), "page does not name the model"
        )
        self.assertEqual(self.reason(result(score=None)), "malformed result")
        self.assertEqual(self.reason("80.2"), "malformed result")

    def test_missing_output_is_an_error_not_an_empty_result(self):
        with self.assertRaises(c.ExaError):
            c.extract({"results": []}, MODEL)

    def test_merge_keeps_other_models_and_first_seen_date(self):
        row = run(result())[0][0]
        old = [{**row, "collected": "2026-12-01"}, {**row, "model": "a/b", "collected": "2026-12-01"}]
        merged = c.merge(old, MODEL, [row], "2026-12-30")
        self.assertEqual([r["collected"] for r in merged], ["2026-12-01", "2026-12-01"])

    def test_selection_skips_repackaged_weights(self):
        def m(name, downloads):
            return {
                "name": name,
                "hf_downloads": downloads,
                "pipeline_tag": "text-generation",
                "release_date": "2026-12-03",
            }

        catalog = [m("Qwen/Qwen4-35B-A3B-FP8", 9), m("Qwen/Qwen4-35B-A3B", 5), m("someone/Qwen4", 7), m("Qwen/Q-Base", 8)]
        self.assertEqual(c.select_models(catalog, 10, "2026-01-01"), ["Qwen/Qwen4-35B-A3B"])

    def test_schema_is_within_exa_limits(self):
        root = c.OUTPUT_SCHEMA["properties"]
        self.assertLessEqual(len(root) + len(root["results"]["items"]["properties"]), 10)


if __name__ == "__main__":
    unittest.main()
