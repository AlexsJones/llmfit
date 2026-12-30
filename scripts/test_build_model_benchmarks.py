#!/usr/bin/env python3
"""Offline checks for build_model_benchmarks.py."""

import json
import unittest

import build_model_benchmarks as b


def row(model, benchmark, score, url="u", setting=None):
    return {"model": model, "benchmark": benchmark, "score": score, "source_url": url, "setting": setting}


class BuildTest(unittest.TestCase):
    def test_easy_benchmarks_do_not_make_a_model_strong(self):
        obs = {(f"m{i}", bench): v for i in range(8) for bench, v in (("easy", 2.0), ("hard", -1.0))}
        obs["only-easy", "easy"] = 1.5
        obs["only-hard", "hard"] = -0.5
        ability, _ = b.fit(obs)
        self.assertGreater(ability["only-hard"], ability["only-easy"])

    def test_observations_filter_and_combine(self):
        obs = b.observations(
            [
                row("a/M-Instruct", "GPQA (Diamond)", 40, setting="non-thinking"),
                row("a/M-Instruct", "GPQA Diamond", 60, setting="thinking"),
                row("a/M", "GPQA", 10),
                row("a/N", "GPQA (hard subset)", 90),
                row("a/N", "MMLU-Pro", 0.7),
            ],
            tuned_keys={"m"},
        )
        self.assertEqual(dict(obs), {"reasoning": {("m", "gpqa"): b.logit(60)}})

    def test_committed_table_matches_the_evidence(self):
        before = b.OUTPUT.read_text()
        try:
            b.main()
            self.assertEqual(b.OUTPUT.read_text(), before, "run scripts/build_model_benchmarks.py")
        finally:
            b.OUTPUT.write_text(before)
        self.assertGreater(len(json.loads(before)["models"]), 300)


if __name__ == "__main__":
    unittest.main()
