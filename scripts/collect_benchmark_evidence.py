#!/usr/bin/env python3
"""
Collect published benchmark results for catalog models with the Exa search API.

Exa finds pages that report coding, reasoning and chat benchmarks for a model
and extracts the numbers. A result is kept only when the page text Exa returned
contains the quoted passage and the score. The output is evidence for a human to
review; nothing here changes use_case_benchmarks.json or the ranking.

Each model gets one search per focus: coding, reasoning and chat on the
publisher's own pages, papers and leaderboards, plus "independent", which
searches the rest of the web and leaves the publisher out.

"attribution" says how firmly a score is tied to the model:
  column       the table's row and column headings name the model and the benchmark
  quote        one sentence names the model, the benchmark and the score
  page         the line or row names the benchmark, on a page titled after the model
  unconfirmed  the row is on the page, but check which model it belongs to

"source_type" is vendor (the publisher's own pages), reference (papers and
leaderboards) or web (anything else).

Usage:
  export EXA_API_KEY=...
  python3 scripts/collect_benchmark_evidence.py --dry-run   # List models, no API calls
  python3 scripts/collect_benchmark_evidence.py             # 10 models, stops at $1
  python3 scripts/collect_benchmark_evidence.py --models Qwen/Qwen4-35B-A3B
  python3 scripts/collect_benchmark_evidence.py --limit 1000 --max-cost 60 --workers 64

Output:
  data/benchmark_evidence.json         confirmed vendor and reference results (not compiled in)
  data/benchmark_evidence_review.json  unconfirmed results and other sites (gitignored)

Raw responses are cached in data/exa_cache/ (gitignored), so a rerun within
--max-age-days costs nothing.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

API_URL = "https://api.exa.ai/search"
ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "llmfit-core" / "data" / "hf_models.json"
OUTPUT = ROOT / "data" / "benchmark_evidence.json"
# Unconfirmed results, and any from sites whose reuse terms are unknown: for
# cross-checking, not committed.
REVIEW_OUTPUT = ROOT / "data" / "benchmark_evidence_review.json"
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
# Publishers searched on Hugging Face and the shared domains only.
for _org in """
    01-ai ai21labs Alibaba-NLP amazon apple arcee-ai baidu bigcode ByteDance-Seed codellama
    CohereLabs databricks deepreinforce-ai EssentialAI HuggingFaceTB inclusionAI internlm
    JetBrains kakaocorp Kwaipilot LGAI-EXAONE LiquidAI LLM360 meituan-longcat meta-models
    naver-hyperclovax Nanbeige NousResearch openbmb OpenGVLab PrimeIntellect Salesforce
    ServiceNow-AI skt Snowflake stepfun-ai swiss-ai tencent THUDM thinkingmachines tiiuae
    upstage utter-project WeiboAI xai-org XiaomiMiMo Zyphra
""".split():
    VENDOR_DOMAINS.setdefault(_org, [])

SHARED_DOMAINS = [
    "arxiv.org",
    "livecodebench.github.io",
    "swebench.com",
    "livebench.ai",
]

# Their terms do not allow republishing, so they are neither searched nor kept,
# including when another site repeats their numbers.
NO_REUSE_DOMAINS = ["artificialanalysis.ai", "lmarena.ai", "arena.ai"]
NO_REUSE = re.compile(r"(?i)artificial\s*analysis|\bAA-|-AA\b|lm\s*arena|chatbot arena|arena\.ai|arena ai")

TEXT_TAGS = {"text-generation", "image-text-to-text", "any-to-any"}
# Repackaged weights and non-chat checkpoints: they inherit the base model's score.
DERIVED = re.compile(
    r"(?i)(?:^|[-_.])(fp8|fp4|nvfp4|bf16|int4|int8|gptq|awq|gguf|mlx|qat|base|"
    r"[0-9]+bit|dspark|dflash\w*|eagle\w*|parse|ocr|embedding|reranker|guard|diffusion\w*)(?=$|[-_.])"
)

TASKS = ("coding", "reasoning", "chat")
FOCUS = {
    "coding": "coding benchmark results: LiveCodeBench, SWE-bench Verified, SWE-bench Pro, Terminal-Bench, HumanEval",
    "reasoning": "reasoning benchmark results: GPQA Diamond, MMLU-Pro, AIME, Humanity's Last Exam, MATH",
    "chat": "chat and instruction-following results: IFEval, IFBench, MT-Bench, Arena-Hard",
    "independent": "independent third-party benchmark evaluation: coding, reasoning and chat scores",
}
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
                    "setting": {
                        "type": "string",
                        "description": "Mode the score was measured in if the page says, e.g. thinking, non-thinking, max effort; otherwise empty",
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


def select_models(catalog, limit, since, min_downloads=0):
    """Most-downloaded original releases from known publishers."""
    picked = [
        m
        for m in catalog
        if m["name"].split("/")[0] in VENDOR_DOMAINS
        and m.get("pipeline_tag") in TEXT_TAGS
        and (m.get("release_date") or "") >= since
        and (m.get("hf_downloads") or 0) >= min_downloads
        and not DERIVED.search(m["name"].split("/", 1)[1])
    ]
    picked.sort(key=lambda m: (-(m.get("hf_downloads") or 0), m["name"]))
    return [m["name"] for m in picked[:limit]]


def build_request(model, focus):
    org, name = model.split("/", 1)
    if focus == "independent":
        domains = {"excludeDomains": ["huggingface.co"] + NO_REUSE_DOMAINS + VENDOR_DOMAINS.get(org, [])}
    else:
        domains = {
            "includeDomains": [f"huggingface.co/{org}"] + VENDOR_DOMAINS.get(org, []) + SHARED_DOMAINS
        }
    return {
        "query": f"{name} {FOCUS[focus]}",
        "type": "deep",
        "numResults": 10,
        **domains,
        "contents": {"text": {"maxCharacters": 100000}},
        "systemPrompt": (
            f"Report every score published for the exact model {name}. Do not report scores for "
            "other sizes, versions, base checkpoints or quantized copies. Leave out anything you "
            "cannot quote verbatim from a page. If there are no scores, return an empty list."
        ),
        "outputSchema": OUTPUT_SCHEMA,
    }


class Pacer:
    """Spaces request starts evenly across threads. Exa allows 10 a second."""

    def __init__(self, per_second):
        self.gap, self.next, self.lock = 1 / per_second, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            start = max(self.next, time.monotonic())
            self.next = start + self.gap
        time.sleep(max(0.0, start - time.monotonic()))


PACER = Pacer(8)


def post(body, api_key, attempts=6):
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
        PACER.wait()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (429, 503) and attempt + 1 < attempts:
                time.sleep(2 ** (attempt + 1) * random.uniform(0.5, 1.5))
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


@lru_cache(maxsize=200_000)
def flatten(text):
    """Lowercase alphanumerics and decimal points, so table markup and spacing don't matter."""
    text = re.sub(r"<[^>]+>", " ", text.lower())
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text))


def has_number(text, score):
    return any(float(n) == score for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.]*\d)", text))


def names_benchmark(text_flat, benchmark):
    """True when the text has every word of the benchmark name, ignoring notes in brackets."""

    def words(text):
        # "SWE Verified" and "SWE-bench Verified" are the same benchmark.
        return set(text.split()) - {"bench"}

    wanted = words(flatten(re.sub(r"\(.*?\)", " ", benchmark)))
    return bool(wanted) and wanted <= words(text_flat)


# Words a table adds to a model's name to say how it was run.
MODE_WORDS = set(
    "thinking think non no nonthinking reasoning max high xhigh medium low effort it instruct "
    "inst chat unified ours open".split()
)


TUNED_WORDS = ("it", "instruct", "inst", "chat")


def compact(text):
    return flatten(text).replace(" ", "")


def model_aliases(model):
    """Compact spellings of a model's name, such as v4flash and dsv4flash for DeepSeek-V4-Flash."""
    words = flatten(model.split("/", 1)[1]).split()
    while len(words) > 1 and words[-1] in ("it", "instruct", "chat"):
        words.pop()
    aliases = {"".join(words)}
    # Drop the brand only when what is left starts with a letter and a version: V4, K2.5.
    if len(words) > 1 and words[0].isalpha() and re.fullmatch(r"[a-z]\d+(\.\d+)?", words[1]):
        short = "".join(words[1:])
        aliases |= {short} | ({"ds" + short} if words[0] == "deepseek" else set())
    return aliases


def names_model(cell, model, known, own_page=False):
    """True when a table heading is this model, allowing for run-mode words.

    known holds the compact names of every catalog model, with and without the
    organisation, so "Kimi K2 Thinking" is not taken for Kimi-K2-Instruct run in
    thinking mode. own_page is for the model's own card, where a plain name means
    the tuned release the card is about.
    """
    cell = re.sub(r"\([^()]*\b(?:19|20)\d\d[a-z]?\)", " ", cell)  # (Team, 2025)
    aliases = model_aliases(model)
    # When the catalog has both a base and a tuned release, the heading must say
    # which one it means.
    org, own = model.split("/", 1)[0].lower(), compact(model.split("/", 1)[1])
    tuned = own not in aliases
    base = f"{org}/{max(aliases, key=len)}"
    has_sibling = base in known if tuned else any(base + w in known for w in TUNED_WORDS)
    says_tuned = any(w in TUNED_WORDS for w in flatten(cell).split())
    if has_sibling and tuned != says_tuned and not (tuned and own_page):
        return False
    if compact(cell) in aliases or compact(cell) == own:
        return True
    if compact(cell) in known:
        return False
    return "".join(w for w in flatten(cell).split() if w not in MODE_WORDS) in aliases


def mentions_model(text_flat, model, known):
    """True when text names this model and not a longer-named sibling, such as V4 Flash 0731."""
    words = flatten(model.split("/", 1)[1]).split()
    while len(words) > 1 and words[-1] in ("it", "instruct", "chat"):
        words.pop()
    text = text_flat.split()
    size = len(words)
    for i in range(len(text) - size + 1):
        if text[i : i + size] != words:
            continue
        longer = {"".join(text[i : i + size + extra]) for extra in (1, 2)} - {"".join(words)}
        own = compact(model.split("/", 1)[1])
        if not (longer - {own}) & known:
            return True
    return False


def in_named_cell(page, quote_flat, score, model, benchmark, known, own_page=False):
    """True when the score sits where the model's and the benchmark's headings cross."""
    lines = page.splitlines()

    def cells(line):
        return line.strip().removeprefix("|").removesuffix("|").split("|")

    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|") or quote_flat not in flatten(line):
            continue
        top = i
        while top and lines[top - 1].lstrip().startswith("|"):
            top -= 1
        row, header = cells(line), cells(lines[top])
        if top == i or len(row) != len(header):
            continue
        # Row headings may follow a rank or category column.
        labels = [c for c in row[:3] if re.search(r"[a-zA-Z]", c)]
        row_is_model = any(names_model(c, model, known, own_page) for c in labels)
        row_is_benchmark = any(names_benchmark(flatten(c), benchmark) for c in labels)
        for cell, heading in zip(row[1:], header[1:]):
            # First number only: "7 (0.53)" is a rank with a score, "88.4 ± 2.6" a score.
            number = re.search(r"\d+(?:\.\d+)?", flatten(cell))
            if not number or float(number.group()) != score:
                continue
            if row_is_benchmark and names_model(heading, model, known, own_page):
                return True
            if row_is_model and names_benchmark(flatten(heading), benchmark):
                return True
    return False


def in_model_page_table(page, quote_flat, score, model, benchmark, known):
    """True for a "benchmark | score | ..." row on a page titled after the model.

    Only the first number counts, and no heading may name another catalog model,
    so a comparison table does not qualify.
    """
    if not mentions_model(flatten(page["title"] or ""), model, known):
        return False
    lines = page["text"].splitlines()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|") or quote_flat not in flatten(line):
            continue
        top = i
        while top and lines[top - 1].lstrip().startswith("|"):
            top -= 1
        cells = [flatten(c) for c in line.strip().strip("|").split("|")]
        if any(compact(h) in known for h in lines[top].split("|")):
            continue
        numbers = [c for c in cells[1:] if re.search(r"\d", c)]
        if numbers and names_benchmark(cells[0], benchmark) and has_number(numbers[0], score):
            return True
    return False


def same_url(url):
    return re.sub(r"^https?://(www\.)?", "", url.split("#")[0].split("?")[0]).rstrip("/").lower()


def is_user_post(key):
    """Hugging Face discussions, commits and open pull requests can come from anyone."""
    return bool(
        re.match(r"huggingface\.co/[^/]+/[^/]+/(discussions|commits?|\w+/refs(/|%2f)pr)(/|%2f|$)", key)
    )


def source_key(url):
    """One key for a Hugging Face repo's card, README and raw pages."""
    key = same_url(url)
    if is_user_post(key):
        return key
    match = re.match(r"huggingface\.co/[^/]+/[^/]+", key)
    return match.group(0) if match else re.sub(r"(arxiv\.org)/(?:abs|html|pdf)/(\d+\.\d+).*", r"\1/\2", key)


def source_type(url, model):
    org = model.split("/", 1)[0]
    key = same_url(url)
    host = key.split("/")[0]
    if is_user_post(key):
        return "web"

    def on(domains):
        return any(host == d or host.endswith("." + d) for d in domains)

    if key.startswith(f"huggingface.co/{org.lower()}/") or on(VENDOR_DOMAINS.get(org, [])):
        return "vendor"
    return "reference" if on(SHARED_DOMAINS) else "web"


def check(result, model, pages, known=frozenset()):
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
    if any(
        NO_REUSE.search(str(t or ""))
        for t in (benchmark, result.get("setting"), url, quote, (page or {}).get("title"))
    ):
        return None, "source does not allow reuse"
    if page is None:
        return None, "source was not among the search results"
    page_flat, quote_flat = flatten(page["text"]), flatten(quote)
    title_flat = flatten(page["title"] or "")
    # First word only: pages and extractors disagree on version suffixes.
    bench_flat = flatten(benchmark).split(" ")[0]
    if not quote_flat or f" {quote_flat} " not in f" {page_flat} ":
        return None, "quote is not on the page"
    if not has_number(quote_flat, score):
        return None, "score is not in the quote"
    if not mentions_model(f"{title_flat} {page_flat}", model, known):
        return None, "page does not name the model"
    if bench_flat not in page_flat:
        return None, "page does not name the benchmark"
    own_page = source_key(url) == f"huggingface.co/{model.lower()}"
    if "view evaluation results" in quote_flat:
        # Hugging Face's results widget, which also shows community submissions.
        attribution = "unconfirmed"
    elif in_named_cell(page["text"], quote_flat, score, model, benchmark, known, own_page):
        attribution = "column"
    elif "|" in quote and in_model_page_table(page, quote_flat, score, model, benchmark, known):
        attribution = "page"
    elif "|" in quote or not names_benchmark(quote_flat, benchmark):
        attribution = "unconfirmed"
    elif mentions_model(quote_flat, model, known):
        attribution = "quote"
    elif mentions_model(title_flat, model, known):
        attribution = "page"
    else:
        attribution = "unconfirmed"
    return {
        "model": model,
        "task": task,
        "benchmark": benchmark,
        "score": score,
        "setting": str(result.get("setting") or "").strip() or None,
        "attribution": attribution,
        "source_type": source_type(url, model),
        "source_url": url,
        "source_title": page["title"],
        "published": page["published"],
        "quote": quote,
    }, None


def extract(response, model, known=frozenset()):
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
        evidence, reason = check(result, model, pages, known)
        if evidence:
            kept.append(evidence)
        else:
            rejected.append((reason, result))
    return kept, rejected


def merge(existing, model, fresh, today):
    """Replace a model's rows, keeping the collected date of rows that did not change."""

    def identity(row):
        name = set(flatten(re.sub(r"\(.*?\)", " ", row["benchmark"])).split()) - {"bench"}
        return tuple(sorted(name)), row["score"], source_key(row["source_url"])

    old = {identity(r): r for r in existing if r["model"] == model}
    rows = {}
    # Several searches can return one score; the firmest attribution wins.
    rank = ["unconfirmed", "page", "quote", "column"]
    # The text tiebreak keeps the choice independent of which search finished first.
    for row in sorted(fresh, key=lambda r: (rank.index(r["attribution"]), json.dumps(r))):
        seen = old.get(identity(row))
        rows[identity(row)] = {**row, "collected": seen["collected"] if seen else today}
    merged = [r for r in existing if r["model"] != model] + list(rows.values())
    return sorted(merged, key=lambda r: (r["model"], r["task"], r["benchmark"], r["source_url"], r["score"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", help="Comma-separated repo names instead of the automatic pick")
    parser.add_argument("--limit", type=int, default=10, help="Models to pick (default 10)")
    parser.add_argument("--since", default="2026-01-01", help="Earliest release date to pick")
    parser.add_argument("--min-downloads", type=int, default=0, help="Skip models downloaded less than this")
    parser.add_argument("--focus", default=",".join(FOCUS), help="Comma-separated searches to run per model")
    parser.add_argument("--max-cost", type=float, default=1.0, help="Stop after spending this many dollars")
    parser.add_argument("--workers", type=int, default=6, help="Searches to run at once (default 6)")
    parser.add_argument("--max-age-days", type=float, default=30, help="Reuse cached responses this recent")
    parser.add_argument("--dry-run", action="store_true", help="List the models without calling Exa")
    parser.add_argument("--verbose", action="store_true", help="Print every rejected result")
    args = parser.parse_args()

    focuses = args.focus.split(",")
    if bad := [f for f in focuses if f not in FOCUS]:
        parser.error(f"unknown focus: {', '.join(bad)}")
    catalog = json.loads(CATALOG.read_text())
    known = set()
    for m in catalog:
        org, _, name = m["name"].rpartition("/")
        known |= {compact(name), f"{org.lower()}/{compact(name)}"}
    known = frozenset(known)
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if bad := [m for m in models if "/" not in m]:
            parser.error(f"expected org/name, got: {', '.join(bad)}")
    else:
        models = select_models(catalog, args.limit, args.since, args.min_downloads)
    if args.dry_run:
        print("\n".join(models))
        return 0

    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        print("EXA_API_KEY is not set", file=sys.stderr)
        return 2

    rows = []
    for path in (OUTPUT, REVIEW_OUTPUT):
        if path.exists():
            rows += json.loads(path.read_text())["evidence"]
    now = datetime.now(timezone.utc)
    spent, failures = 0.0, 0
    queue = [(m, f) for m in models for f in focuses]
    queue.reverse()
    found = {m: [] for m in models}
    remaining = dict.fromkeys(models, len(focuses))
    running, stop, capped, done = {}, False, False, 0

    def save():
        for path, review in ((OUTPUT, False), (REVIEW_OUTPUT, True)):
            part = [
                r for r in rows if (r["source_type"] == "web" or r["attribution"] == "unconfirmed") == review
            ]
            if part:
                # One result per line keeps refresh diffs readable.
                lines = ",\n".join(json.dumps(r, ensure_ascii=False) for r in part)
                path.write_text(f'{{"evidence": [\n{lines}\n]}}\n')

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while running or (queue and not stop and not capped):
            while queue and not stop and len(running) < args.workers:
                # Searches in flight count as spent, so the cap can't be overshot.
                if spent + (len(running) + 1) * FALLBACK_COST > args.max_cost:
                    capped = not running
                    break
                model, focus = queue.pop()
                job = pool.submit(cached_search, build_request(model, focus), api_key, args.max_age_days)
                running[job] = (model, focus)
            if not running:
                break
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                model, focus = running.pop(job)
                try:
                    response, cost = job.result()
                    spent += cost
                    kept, rejected = extract(response, model, known)
                except ExaError as e:
                    failures += 1
                    print(f"{model} [{focus}]: {e}", file=sys.stderr)
                    stop = stop or e.fatal
                    continue
                found[model] += kept
                remaining[model] -= 1
                if args.verbose:
                    print(f"{model} [{focus}]: kept {len(kept)}, rejected {len(rejected)}")
                    for reason, result in rejected:
                        print(f"  {reason}: {json.dumps(result)[:300]}")
                if remaining[model]:
                    continue
                # Rows are replaced only once every search for the model has answered,
                # and an empty answer is more likely a bad search than withdrawn results.
                if found[model]:
                    rows = merge(rows, model, found[model], now.date().isoformat())
                done += 1
                if done % 25 == 0:
                    save()
                    print(f"{done}/{len(models)} models, {len(rows)} results, ${spent:.2f}", flush=True)
    save()
    if capped:
        print(f"Stopped at the ${args.max_cost:.2f} limit with {len(queue)} searches left")
    print(f"Spent ${spent:.3f}; {len(rows)} results")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
