# SPDX-License-Identifier: Apache-2.0
"""Compare two single-language Omni ASR runs without printing sample contents."""

import json
from collections import Counter
from math import isfinite
from pathlib import Path

from benchmarks.benchmarker.results import REQUESTS_FILE, read_results


class ComparisonError(ValueError):
    """A pairing failure safe to display without including request data."""


def index(records):
    rows = {}
    for row in records:
        key = row["repeat"], row["id"]
        if key in rows:
            raise ComparisonError("duplicate repeat/id; select one concurrency per run")
        rows[key] = row
    return rows


def compare(before, after, before_sha256, after_sha256):
    """Use the same input fingerprint, normalizer and dataset for both arms."""
    if not before_sha256 or before_sha256 != after_sha256:
        raise ComparisonError("evaluation input mismatch")
    left, right = index(before), index(after)
    if not left or left.keys() != right.keys():
        raise ComparisonError("missing or unmatched observations")
    counts = Counter(total=len(left))
    for key, a in left.items():
        b = right[key]
        if not (a["is_success"] and b["is_success"]) or any(
            r["wer"] is None for r in (a, b)
        ):
            counts["unscored"] += 1
            continue
        if not a["ref_norm"] or a["ref_norm"] != b["ref_norm"]:
            raise ComparisonError("reference mismatch")
        if not all(isfinite(r["wer"]) and r["wer"] >= 0 for r in (a, b)):
            raise ComparisonError("invalid error rate")
        if a["hyp_norm"] == b["hyp_norm"]:
            if a["wer"] != b["wer"]:
                raise ComparisonError("inconsistent scoring")
            counts["unchanged"] += 1
        elif b["wer"] < a["wer"]:
            counts["improved"] += 1
        elif b["wer"] > a["wer"]:
            counts["worsened"] += 1
        else:
            counts["changed_equal_error"] += 1
    return dict(counts)


def read_run(directory, concurrency):
    """Load one concurrency from Omni's schema-3 ASR artifacts."""
    summary = read_results(directory)
    if (
        summary.schema_version != 3
        or summary.partial
        or not summary.benchmark.startswith("asr/")
    ):
        raise ComparisonError("requires a complete schema-3 ASR result")
    loads = [item for item in summary.loads if item.concurrency == concurrency]
    if len(loads) != 1:
        raise ComparisonError("expected exactly one matching load")
    options = summary.options
    expected = loads[0].repeats
    sizes = {item.repeat: item.requests for item in expected}
    if len(sizes) != len(expected) or len(sizes) != options["repeats"]:
        raise ComparisonError("incomplete or duplicated repeats")
    with (directory / REQUESTS_FILE).open(encoding="utf-8") as stream:
        rows = [
            row for row in map(json.loads, stream) if row["concurrency"] == concurrency
        ]
    if Counter(row["repeat"] for row in rows) != sizes:
        raise ComparisonError("request counts disagree with results.json")
    fingerprint = summary.provenance["artifacts"]["evaluation_input_sha256"]
    settings = {key: options[key] for key in ("language", "temperature", "max_tokens")}
    settings["benchmark"] = summary.benchmark
    # Schema 3 gained optional controls without changing the input fingerprint.
    for key in (
        "asr",
        "stream",
        "cache",
        "warmup",
        "request_rate",
        "arrival_seed",
        "seed",
        "top_p",
        "top_k",
        "repetition_penalty",
    ):
        if key in options:
            settings[key] = options[key]
    # A sweep saves null for one warmup per slot, while a single load saves the count.
    if "warmup" in settings and settings["warmup"] is None:
        settings["warmup"] = concurrency
    return rows, fingerprint, settings


def compare_asr(before: Path, after: Path, concurrency: int) -> dict[str, int]:
    a, a_sha, settings_a = read_run(before, concurrency)
    b, b_sha, settings_b = read_run(after, concurrency)
    if settings_a != settings_b:
        raise ComparisonError("benchmark, decoding or load settings differ")
    return compare(a, b, a_sha, b_sha)
