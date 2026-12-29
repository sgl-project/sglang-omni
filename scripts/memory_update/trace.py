# SPDX-License-Identifier: Apache-2.0
"""Append-only trace of memory updates, for people debugging them.

Neither the review agent nor the updater reads this file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.memory_update.collect import Collected
from scripts.memory_update.memory_file import Memory, make_rule
from scripts.memory_update.models import CheckedChange


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    started_at: str
    model: str
    reasoning_effort: str | None
    prompt_sha256: str
    prs_merged_from: str
    prs_merged_until: str


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def apply_change(memory: Memory, checked: CheckedChange) -> tuple[Memory, dict]:
    """Return the new memory and the trace fields that describe the change."""
    change = checked.change
    sources = sorted({item.pull_request for item in checked.evidence})
    old = memory.find(change.rule_id) if change.rule_id else None
    new = (
        make_rule(change.title or "", change.body or "", sources)
        if change.action != "delete" and change.title and change.body
        else None
    )
    fields = {
        "action": change.action,
        "status": "rejected" if checked.rejected_because else "applied",
        "rejected_because": checked.rejected_because,
        "rule_id": change.rule_id or (new.rule_id if new else None),
        "reason": change.reason,
        "detail": change.detail,
        "old_text": old.text if old else None,
        "new_text": new.text if new else None,
        "maintainers": list(checked.maintainers),
        "evidence": [item.model_dump() for item in checked.evidence],
        "unverified_evidence": [
            item.model_dump()
            for item in change.evidence
            if item not in checked.evidence
        ],
    }
    if checked.rejected_because:
        return memory, fields
    if change.action == "add" and new:
        return memory.add(new), fields
    if change.action == "delete" and old:
        return memory.delete(old.rule_id), fields
    raise ValueError(f"cannot apply {change.action} for {change.rule_id}")


def trace_lines(
    run: RunInfo,
    collected: Collected,
    changes: list[dict],
    before: str,
    after: str,
    validation: dict | None,
) -> list[dict]:
    """One line for the run, then one per proposal. A run without proposals is still traced."""
    summary = {
        "event": "run",
        **asdict(run),
        "pull_requests": [pr.number for pr in collected.pull_requests],
        "merged_count": collected.merged_count,
        "documentation_count": collected.documentation_count,
        "not_approved": list(collected.not_approved),
        "excluded_count": collected.excluded_count,
        "cut": list(collected.cut),
        "validation": validation,
        "applied": sum(change["status"] == "applied" for change in changes),
        "rejected": sum(change["status"] == "rejected" for change in changes),
        "blocked": sum(change["status"] == "blocked" for change in changes),
        "memory_sha256_before": sha256(before),
        "memory_sha256_after": sha256(after),
    }
    return [summary, *({"event": "change", **asdict(run), **c} for c in changes)]


def append_trace(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
