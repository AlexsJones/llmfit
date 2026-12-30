#!/usr/bin/env python3
"""
Collect published benchmark results for catalog models with the Exa search API.

Exa finds pages that report coding, reasoning and chat benchmarks for a model
and extracts the numbers. A result is kept only when the page text Exa returned
contains the quoted passage and the score. The output is evidence for a human to
review; nothing here changes use_case_benchmarks.json or the ranking.

"attribution" says how firmly a score is tied to the model:
  column       the table's row and column headers name the model and the benchmark
  quote        one sentence names the model, the benchmark and the score
  unconfirmed  the row is on the page, but check which model it belongs to

Usage:
  export EXA_API_KEY=...
  python3 scripts/collect_benchmark_evidence.py --dry-run   # List models, no API calls
  python3 scripts/collect_benchmark_evidence.py             # 10 models, stops at $1
  python3 scripts/collect_benchmark_evidence.py --models Qwen/Qwen4-35B-A3B
  python3 scripts/collect_benchmark_evidence.py --limit 50 --max-cost 3

Output:
  data/benchmark_evidence.json   (not compiled into the binary)

Raw responses are cached in data/exa_cache/ (gitignored), so a rerun within
--max-age-days costs nothing.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://api.exa.ai/search"
ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "llmfit-core" / "data" / "hf_models.json"
OUTPUT = ROOT / "data" / "benchmark_evidence.json"
CACHE_DIR = ROOT / "data" / "exa_cache"

# Charged against --max-cost when a response carries no costDollars: one deep
# search ($0.012) plus text for ten pages ($0.010).
FALLBACK_COST = 0.022

# Publishers whose own releases we look for, with the sites they publish on.
VENDOR_DOMAINS = {
    "Qwen": ["qwen.ai", "qwenlm.github.io"],
    "google": ["ai.google.dev", "blog.google", "deepmind.google"],
    "meta-llama": ["ai.meta.com", "llama.com"],
    "deepseek-ai": ["api-docs.deepseek.com", "deepseek.com"],
    "zai-org": ["z.ai"],
    "openai": ["openai.com"],
    "mistralai": ["mistral.ai"],
    "microsoft": ["microsoft.com", "azure.microsoft.com"],
    "ibm-granite": ["ibm.com", "research.ibm.com"],
    "moonshotai": ["moonshotai.github.io", "kimi.com"],
    "allenai": ["allenai.org"],
    "MiniMaxAI": ["minimax.io"],
    "nvidia": ["nvidia.com", "developer.nvidia.com", "research.nvidia.com"],
}
SHARED_DOMAINS = [
    "arxiv.org",
    "artificialanalysis.ai",
    "livecodebench.github.io",
    "swebench.com",
    "lmarena.ai",
    "livebench.ai",
]

TEXT_TAGS = {"text-generation", "image-text-to-text", "any-to-any"}
# Repackaged weights and non-chat checkpoints: they inherit the base model's score.
DERIVED = re.compile(
    r"(?i)(?:^|[-_.])(fp8|fp4|nvfp4|bf16|int4|int8|gptq|awq|gguf|mlx|qat|base|"
    r"[0-9]+bit|parse|ocr|embedding|reranker|guard|diffusion\w*)(?=$|[-_.])"
)

TASKS = ("coding", "reasoning", "chat")
OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "description": "One entry per published benchmark score for the exact model asked about.",
            "items": {
                "type": "object",
                "required": ["benchmark", "task", "score", "source_url", "quote"],
                "properties": {
                    "benchmark": {
                        "type": "string",
                        "description": "Benchmark name and version as printed, e.g. LiveCodeBench v6",
                    },
                    "task": {"type": "string", "enum": list(TASKS)},
                    "score": {
                        "type": "number",
                        "description": "The number exactly as printed, without a percent sign",
                    },
                    "source_url": {"type": "string"},
                    "quote": {
                        "type": "string",
                        "description": "The sentence or table row containing the score, copied verbatim",
                    },
                },
            },
        }
    },
}


class ExaError(Exception):
    """A request that failed; fatal means later requests would fail too."""

    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal


def select_models(catalog, limit, since):
    """Most-downloaded original releases from known publishers."""
    picked = [
        m
        for m in catalog
        if m["name"].split("/")[0] in VENDOR_DOMAINS
        and m.get("pipeline_tag") in TEXT_TAGS
        and (m.get("release_date") or "") >= since
        and not DERIVED.search(m["name"].split("/", 1)[1])
    ]
    picked.sort(key=lambda m: (-(m.get("hf_downloads") or 0), m["name"]))
    return [m["name"] for m in picked[:limit]]


def build_request(model):
    org, name = model.split("/", 1)
    return {
        "query": (
            f"{name} published benchmark results: coding (LiveCodeBench, SWE-bench), "
            "reasoning (GPQA, MMLU-Pro), chat (LMArena)"
        ),
        "type": "deep",
        "numResults": 10,
        "includeDomains": [f"huggingface.co/{org}"]
        + VENDOR_DOMAINS.get(org, [])
        + SHARED_DOMAINS,
        "contents": {"text": {"maxCharacters": 100000}},
        "systemPrompt": (
            f"Report only scores for the exact model {name}. Do not report scores for other "
            "sizes, versions, base checkpoints or quantized copies. Leave out anything you "
            "cannot quote verbatim from a page."
        ),
        "outputSchema": OUTPUT_SCHEMA,
    }


def post(body, api_key, attempts=4):
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "User-Agent": "llmfit-benchmark-evidence",
        },
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (429, 503) and attempt + 1 < attempts:
                time.sleep(2 ** (attempt + 1))
                continue
            raise ExaError(f"HTTP {e.code}: {detail}", fatal=e.code in (401, 402, 403)) from e
        # Not retried: a timed-out search may already have been billed.
        except (OSError, ValueError) as e:
            raise ExaError(f"request failed: {e}") from e


def cached_search(body, api_key, max_age_days):
    """Return (response, dollars spent now)."""
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        return json.loads(path.read_text()), 0.0
    response = post(body, api_key)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(response))
    cost = (response.get("costDollars") or {}).get("total")
    return response, FALLBACK_COST if cost is None else float(cost)


def flatten(text):
    """Lowercase alphanumerics and decimal points, so table markup and spacing don't matter."""
    text = re.sub(r"<[^>]+>", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text))


def has_number(text, score):
    return any(float(n) == score for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.]*\d)", text))


def names_benchmark(text_flat, benchmark):
    """True when the text has every word of the benchmark name, ignoring notes in brackets."""
    words = flatten(re.sub(r"\(.*?\)", " ", benchmark)).split()
    return bool(words) and set(words) <= set(text_flat.split())


def in_named_column(page, quote_flat, score, name_flat, benchmark):
    """True when the score's table row and column together name the model and benchmark."""
    lines = page.splitlines()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|") or quote_flat not in flatten(line):
            continue
        top = i
        while top and lines[top - 1].lstrip().startswith("|"):
            top -= 1
        cells = [flatten(c) for c in line.strip().strip("|").split("|")]
        header = [flatten(c) for c in lines[top].strip().strip("|").split("|")]
        if len(cells) != len(header):
            continue
        columns = [h for c, h in zip(cells[1:], header[1:]) if has_number(c, score)]
        # The same number in two columns can't be attributed to either.
        if len(columns) == 1 and (
            (columns[0].removesuffix(" it") == name_flat and names_benchmark(cells[0], benchmark))
            or (names_benchmark(columns[0], benchmark) and cells[0].removesuffix(" it") == name_flat)
        ):
            return True
    return False


def same_url(url):
    return re.sub(r"^https?://(www\.)?", "", url.split("#")[0].split("?")[0]).rstrip("/").lower()


def check(result, model, pages):
    """Return (evidence, None) for a result its page supports, else (None, reason)."""
    try:
        score = float(result["score"])
        benchmark, task = result["benchmark"].strip(), result["task"]
        url, quote = result["source_url"], result["quote"]
        page = pages.get(same_url(url))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None, "malformed result"
    if task not in TASKS or not benchmark:
        return None, "malformed result"
    if "base" in flatten(benchmark).split():
        return None, "score is for a base checkpoint"
    if page is None:
        return None, "source was not among the search results"
    page_flat, quote_flat = flatten(page["text"]), flatten(quote)
    name_flat = flatten(model.split("/", 1)[1]).removesuffix(" it").removesuffix(" instruct")
    # First word only: pages and extractors disagree on version suffixes.
    bench_flat = flatten(benchmark).split(" ")[0]
    if not quote_flat or f" {quote_flat} " not in f" {page_flat} ":
        return None, "quote is not on the page"
    if not has_number(quote_flat, score):
        return None, "score is not in the quote"
    if f" {name_flat} " not in f" {page_flat} ":
        return None, "page does not name the model"
    if bench_flat not in page_flat:
        return None, "page does not name the benchmark"
    if in_named_column(page["text"], quote_flat, score, name_flat, benchmark):
        attribution = "column"
    elif "|" not in quote and f" {name_flat} " in f" {quote_flat} " and names_benchmark(quote_flat, benchmark):
        attribution = "quote"
    else:
        attribution = "unconfirmed"
    return {
        "model": model,
        "task": task,
        "benchmark": benchmark,
        "score": score,
        "attribution": attribution,
        "source_url": url,
        "source_title": page["title"],
        "published": page["published"],
        "quote": quote,
    }, None


def extract(response, model):
    pages = {
        same_url(r["url"]): {
            "text": r.get("text") or "",
            "title": r.get("title"),
            "published": (r.get("publishedDate") or "")[:10] or None,
        }
        for r in response.get("results") or []
        if r.get("url")
    }
    content = (response.get("output") or {}).get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            content = None
    if not isinstance(content, dict) or not isinstance(content.get("results"), list):
        raise ExaError("response has no structured output")
    kept, rejected = [], []
    for result in content["results"]:
        evidence, reason = check(result, model, pages)
        if evidence:
            kept.append(evidence)
        else:
            rejected.append((reason, result))
    return kept, rejected


def merge(existing, model, fresh, today):
    """Replace a model's rows, keeping the collected date of rows that did not change."""

    def identity(row):
        return tuple(row[k] for k in ("benchmark", "score", "source_url"))

    old = {identity(r): r for r in existing if r["model"] == model}
    rows = {}
    for row in fresh:
        seen = old.get(identity(row))
        rows[identity(row)] = {**row, "collected": seen["collected"] if seen else today}
    merged = [r for r in existing if r["model"] != model] + list(rows.values())
    return sorted(merged, key=lambda r: (r["model"], r["task"], r["benchmark"], r["source_url"], r["score"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", help="Comma-separated repo names instead of the automatic pick")
    parser.add_argument("--limit", type=int, default=10, help="Models to pick (default 10)")
    parser.add_argument("--since", default="2026-01-01", help="Earliest release date to pick")
    parser.add_argument("--max-cost", type=float, default=1.0, help="Stop after spending this many dollars")
    parser.add_argument("--workers", type=int, default=6, help="Searches to run at once (default 6)")
    parser.add_argument("--max-age-days", type=float, default=30, help="Reuse cached responses this recent")
    parser.add_argument("--dry-run", action="store_true", help="List the models without calling Exa")
    parser.add_argument("--verbose", action="store_true", help="Print every rejected result")
    args = parser.parse_args()

    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if bad := [m for m in models if "/" not in m]:
            parser.error(f"expected org/name, got: {', '.join(bad)}")
    else:
        models = select_models(json.loads(CATALOG.read_text()), args.limit, args.since)
    if args.dry_run:
        print("\n".join(models))
        return 0

    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        print("EXA_API_KEY is not set", file=sys.stderr)
        return 2

    rows = json.loads(OUTPUT.read_text())["evidence"] if OUTPUT.exists() else []
    now = datetime.now(timezone.utc)
    spent, failures = 0.0, 0
    pending, stop = list(models), False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending and not stop:
            # Start only as many searches as the remaining budget can pay for.
            affordable = int((args.max_cost - spent) / FALLBACK_COST + 1e-9)
            if affordable < 1:
                print(f"Stopping: ${spent:.3f} spent, limit ${args.max_cost:.2f}")
                break
            size = min(args.workers, affordable)
            batch, pending = pending[:size], pending[size:]
            searches = [
                pool.submit(cached_search, build_request(m), api_key, args.max_age_days) for m in batch
            ]
            for model, search in zip(batch, searches):
                try:
                    response, cost = search.result()
                    spent += cost
                    kept, rejected = extract(response, model)
                except ExaError as e:
                    failures += 1
                    print(f"{model}: {e}", file=sys.stderr)
                    stop = stop or e.fatal
                    continue
                print(f"{model}: kept {len(kept)}, rejected {len(rejected)}, ${cost:.3f}")
                if args.verbose:
                    for reason, result in rejected:
                        print(f"  {reason}: {json.dumps(result)[:300]}")
                # An empty answer is more likely a bad search than withdrawn results.
                if kept:
                    rows = merge(rows, model, kept, now.date().isoformat())
            if rows:
                OUTPUT.write_text(json.dumps({"evidence": rows}, indent=2, ensure_ascii=False) + "\n")
    print(f"Spent ${spent:.3f}; {len(rows)} results in {OUTPUT.relative_to(ROOT)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
