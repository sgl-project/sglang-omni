# SPDX-License-Identifier: Apache-2.0
"""Append-only trace of memory updates, for people debugging them.

Neither the review agent nor the updater reads this file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from scripts.memory_update.collect import Collected
from scripts.memory_update.memory_file import Memory, make_rule
from scripts.memory_update.models import (
    ChangeRecord,
    CheckedChange,
    Evidence,
    EvidenceRecord,
    RunRecord,
    UpdateTrace,
    ValidationResult,
)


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


def evidence_record(quotation: Evidence) -> EvidenceRecord:
    return {
        "pull_request": quotation.pull_request,
        "kind": quotation.kind,
        "quote": quotation.quote,
        "author": quotation.author,
    }


def apply_change(memory: Memory, checked: CheckedChange) -> tuple[Memory, ChangeRecord]:
    """Return the new memory and the trace fields that describe the change."""
    change = checked.change
    sources = sorted({quotation.pull_request for quotation in checked.evidence})
    # A model may also give an addition a rule_id. It names no rule, so only deletions use it.
    old = memory.find(change.rule_id or "") if change.action == "delete" else None
    new = (
        make_rule(change.title or "", change.body or "", sources)
        if change.action != "delete" and change.title and change.body
        else None
    )
    record: ChangeRecord = {
        "action": change.action,
        "status": "rejected" if checked.rejected_because else "applied",
        "rejected_because": checked.rejected_because,
        "rule_id": new.rule_id if new else change.rule_id,
        "reason": change.reason,
        "detail": change.detail,
        "old_text": old.text if old else None,
        "new_text": new.text if new else None,
        "maintainers": list(checked.maintainers),
        "evidence": [evidence_record(quotation) for quotation in checked.evidence],
        "unverified_evidence": [
            evidence_record(quotation)
            for quotation in change.evidence
            if quotation not in checked.evidence
        ],
    }
    if checked.rejected_because:
        return memory, record
    else:
        pass
    if change.action == "add" and new:
        return memory.add(new), record
    else:
        pass
    if change.action == "delete" and old:
        return memory.delete(old.rule_id), record
    else:
        pass
    raise ValueError(f"cannot apply {change.action} for {change.rule_id}")


def make_trace(
    run: RunInfo,
    collected: Collected,
    changes: list[ChangeRecord],
    before: str,
    after: str,
    validation: ValidationResult | None,
) -> UpdateTrace:
    """One line for the run, then one per proposal. A run without proposals is still traced."""
    summary: RunRecord = {
        "event": "run",
        **asdict(run),
        "pull_requests": [
            pull_request.number for pull_request in collected.pull_requests
        ],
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
    return UpdateTrace(run=summary, changes=changes)


def append_trace(path: Path, trace: UpdateTrace) -> None:
    """One line for the run, then one per proposal. Every line names the run, model and period."""
    shared = {field.name: trace.run[field.name] for field in fields(RunInfo)}
    changes = [{"event": "change", **shared, **change} for change in trace.changes]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.writelines(
            json.dumps(line, ensure_ascii=False) + "\n"
            for line in [trace.run, *changes]
        )
