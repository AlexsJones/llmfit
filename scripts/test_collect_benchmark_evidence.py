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

    def test_heading_with_run_mode_or_short_name(self):
        for heading, model in [
            ("Gemma 4 12B Unified", "google/gemma-4-12B-it"),
            ("<sup>Kimi K2.5 <sup>(Thinking)</sup></sup>", "moonshotai/Kimi-K2.5"),
            ("V4-Flash Max", "deepseek-ai/DeepSeek-V4-Flash"),
            ("DS-V4-Pro Max", "deepseek-ai/DeepSeek-V4-Pro"),
            ("Qwen3.6-35BA3B", "Qwen/Qwen3.6-35B-A3B"),
        ]:
            self.assertTrue(c.names_model(heading, model, frozenset()), heading)
        for heading, model in [
            ("V4-Pro Max", "deepseek-ai/DeepSeek-V4-Flash"),
            ("Qwen3.5-27B", "Qwen/Qwen3.5-2B"),
            ("Kimi K2 Thinking", "moonshotai/Kimi-K2-Instruct"),
            ("MedGemma 1 4B", "google/medgemma-1.5-4b-it"),
            ("", "Qwen/Qwen3.5-2B"),
        ]:
            self.assertFalse(c.names_model(heading, model, frozenset({"kimik2thinking"})), heading)

    def test_base_and_tuned_releases_are_kept_apart(self):
        known = frozenset({"qwen/qwen2.572b", "qwen/qwen2.572binstruct"})
        base, tuned = "Qwen/Qwen2.5-72B", "Qwen/Qwen2.5-72B-Instruct"
        self.assertTrue(c.names_model("Qwen2.5-72B", base, known))
        self.assertTrue(c.names_model("Qwen2.5-72B-Inst", tuned, known))
        self.assertFalse(c.names_model("Qwen2.5-72B-Instruct", base, known))
        self.assertFalse(c.names_model("Qwen2.5-72B", tuned, known))
        self.assertTrue(c.names_model("Qwen2.5-72B", tuned, known, own_page=True))
        self.assertFalse(c.names_model("Qwen2.5-72B-Instruct", base, known, own_page=True))
        # Someone else's upload does not make the official name ambiguous.
        self.assertTrue(c.names_model("Qwen2.5-72B", base, frozenset({"other/qwen2.572binstruct"})))
        self.assertTrue(c.names_model("Qwen2.5-72B-Instruct (Team, 2024)", tuned, known))

    def test_rank_before_score_is_unconfirmed(self):
        kept, _ = run(result(quote="| LiveCodeBench v6 | 7 (80.2) | 61.0 |"), text=PAGE.replace("80.2", "7 (80.2)"))
        self.assertEqual(kept[0]["attribution"], "unconfirmed")

    def test_longer_named_sibling_is_not_a_mention(self):
        model, known = "deepseek-ai/DeepSeek-V4-Flash", frozenset({"deepseekv4flash0731"})
        self.assertFalse(c.mentions_model(c.flatten("DeepSeek V4 Flash 0731 review"), model, known))
        self.assertTrue(c.mentions_model(c.flatten("DeepSeek V4 Flash review"), model, known))
        self.assertTrue(c.mentions_model(c.flatten("V4 Flash 0731 follows DeepSeek-V4-Flash"), model, known))

    def test_table_with_models_as_rows(self):
        page = "Models\n| Rank | Model | EvalArena | GPQA |\n|---|---|---|---|\n| 80 | Qwen4-35B-A3B | 1,447 | 80 |\n"
        quote = "| 80 | Qwen4-35B-A3B | 1,447 | 80 |"
        kept, _ = run(result(benchmark="EvalArena", task="chat", score=1447, quote=quote), text=page)
        self.assertEqual(kept[0]["attribution"], "column")
        kept, _ = run(result(benchmark="EvalArena", task="chat", score=80, quote=quote), text=page)
        self.assertEqual(kept[0]["attribution"], "unconfirmed")

    def test_sources_that_forbid_reuse_are_dropped(self):
        for change in ({"benchmark": "GPQA (Artificial Analysis)"}, {"benchmark": "GDPval-AA"}, {"setting": "LMArena text"}):
            self.assertEqual(self.reason(result(**change)), "source does not allow reuse")

    def test_row_on_the_models_own_page(self):
        page = "| Benchmark | Score | Rank |\n|---|---|---|\n| GPQA | 80.2 | 12 / 90 |\n"
        quote = "| GPQA | 80.2 | 12 / 90 |"
        pages = {c.same_url(URL): {"text": page, "title": "Qwen4-35B-A3B scores", "published": None}}
        row = result(benchmark="GPQA", quote=quote)
        self.assertEqual(c.check(row, MODEL, pages)[0]["attribution"], "page")
        self.assertEqual(c.check({**row, "score": 12}, MODEL, pages)[0]["attribution"], "unconfirmed")

    def test_source_types(self):
        self.assertEqual(c.source_type("https://huggingface.co/Qwen/x/raw/main/README.md", MODEL), "vendor")
        self.assertEqual(c.source_type("https://huggingface.co/other/x", MODEL), "web")
        self.assertEqual(c.source_type("https://huggingface.co/Qwen/x/discussions/3", MODEL), "web")
        self.assertEqual(c.source_type("https://huggingface.co/Qwen/x/blob/refs%2Fpr%2F1/a.yaml", MODEL), "web")
        self.assertEqual(c.source_type("https://arxiv.org/abs/2609.1", MODEL), "reference")
        self.assertEqual(c.source_type("https://notqwen.ai/x", MODEL), "web")

    def test_merge_joins_copies_of_one_source(self):
        row = run(result())[0][0]
        copy = {**row, "source_url": URL + "/blob/main/README.md", "attribution": "unconfirmed"}
        merged = c.merge([], MODEL, [row, copy], "2026-12-30")
        self.assertEqual([r["attribution"] for r in merged], ["column"])
        other = {**row, "setting": "thinking"}
        self.assertEqual(
            c.merge([], MODEL, [row, other], "2026-12-30"), c.merge([], MODEL, [other, row], "2026-12-30")
        )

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
