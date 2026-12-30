# SPDX-License-Identifier: Apache-2.0
"""Human review loops around the replay: labels, unmatched findings, a judge.

Three things a benchmark needs beyond mined comments, each as a worksheet
a person fills in and a step that applies it:

- **Label drafts.** For every comment still unadjudicated, gather the
  evidence a labeler needs (the comment, the documentation lines it
  anchors to, the diff the review saw, and the fix the author made
  afterwards) and, when a model is configured, a proposed label under the
  criteria in REPLAY_CASES.md. The person confirms or overrides.
- **Unmatched findings.** A reviewer finding that matches no label is a
  false positive by default. Export a run's unmatched findings to a
  worksheet; the person marks each defect (a real defect no reviewer
  had commented on; it joins the case as a labeled defect), nit
  (neither way next time) or reject (recorded as a skip so it is not
  asked again). Applying the worksheet also reports how often the judge
  agreed with the person, which is the judge's calibration.
- **Judge.** With a judge model, each unmatched finding is asked whether
  it is the same defect as a labeled one (then it counts as caught), a
  real defect nobody labeled (then it is held for human review instead of
  counted as a false positive) or not a defect. A request that failed or
  an answer that cannot be read is unjudged, never a verdict. Judged
  figures are reported next to the strict ones, never instead of them.

Models are reached through the reviewer's own OpenAI-compatible chat
sender; nothing here runs code from a pull request or writes to GitHub.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from scripts.docs_review.matching import (
    MINIMUM_WORDING_OVERLAP,
    AnchorRange,
    DefectKind,
    MatchRecord,
    ReplayDefect,
    finding_key,
    wording_overlap,
)
from scripts.docs_review.models import Finding
from scripts.docs_review.replay import RULE_IDS, ReplayCase
from scripts.docs_review.transport import ChatMessage, ReviewerError

CRITERIA_PATH = Path(__file__).resolve().parent / "REPLAY_CASES.md"
Verdict = Literal["same_defect", "real_defect", "not_a_defect", "unjudged"]
Decision = Literal["defect", "nit", "reject", "duplicate", ""]


class TextModel(Protocol):
    """One text answer for one prompt; the reviewer's chat sender fits."""

    def send(self, messages: list[ChatMessage], tools: list, forced_tool_name: str | None):  # type: ignore[no-untyped-def]
        """Return an object with a content string."""


def ask(model: TextModel, system: str, user: str) -> str:
    turn = model.send(
        [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ],
        [],
        None,
    )
    return str(getattr(turn, "content", ""))


def criteria_text() -> str:
    """The labeling criteria section of REPLAY_CASES.md, verbatim."""
    text = CRITERIA_PATH.read_text(encoding="utf-8")
    start = text.find("## Labeling criteria")
    end = text.find("## Clean cases")
    if start < 0 or end < 0:
        return text
    else:
        return text[start:end]


def parse_json_object(text: str) -> dict[str, object]:
    """The first JSON object in a model answer, or an empty dict."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    else:
        try:
            loaded: object = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
        return loaded if isinstance(loaded, dict) else {}


# ---------------------------------------------------------------- evidence


def git_output(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    return completed.stdout if completed.returncode == 0 else ""


def file_lines(
    repository: Path, commit_sha: str, path: str, start: int, end: int, margin: int = 3
) -> str:
    text = git_output(repository, "show", f"{commit_sha}:{path}")
    if not text:
        return ""
    else:
        lines = text.splitlines()
        lo = max(1, start - margin)
        hi = min(len(lines), end + margin)
        return "\n".join(f"{n}: {lines[n - 1]}" for n in range(lo, hi + 1))


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    else:
        return text[: limit - 20] + f"\n... ({len(text) - limit + 20} more characters)"


@dataclass(kw_only=True)
class LabelEvidence:
    sample_id: str
    defect_id: str
    file_path: str
    line_start: int
    line_end: int
    comment: str
    source: str
    documentation: str
    review_diff: str
    fix_diff: str

    def as_text(self) -> str:
        return (
            f"Comment on {self.file_path}:{self.line_start}-{self.line_end}\n"
            f"{self.comment}\n\n"
            f"Documentation at the reviewed commit:\n{self.documentation}\n\n"
            f"Diff the reviewer saw (merge base to reviewed commit):\n{self.review_diff}\n\n"
            f"What the author changed afterwards (reviewed commit to final head):\n"
            f"{self.fix_diff or '(no later change to this file)'}"
        )


def label_evidence(
    case: ReplayCase,
    defect: ReplayDefect,
    repository: Path,
    final_head: str | None,
    diff_limit: int = 6000,
) -> LabelEvidence:
    review_diff = git_output(
        repository,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        case.base_commit_sha,
        case.head_commit_sha,
        "--",
        defect.file_path,
    )
    if final_head and final_head != case.head_commit_sha:
        fix_diff = git_output(
            repository,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "-M",
            case.head_commit_sha,
            final_head,
            "--",
            defect.file_path,
        )
    else:
        fix_diff = ""
    return LabelEvidence(
        sample_id=case.sample_id,
        defect_id=defect.defect_id,
        file_path=defect.file_path,
        line_start=defect.line_start,
        line_end=defect.line_end,
        comment=defect.note,
        source=defect.source,
        documentation=file_lines(
            repository,
            case.head_commit_sha,
            defect.file_path,
            defect.line_start,
            defect.line_end,
        ),
        review_diff=clip(review_diff, diff_limit),
        fix_diff=clip(fix_diff, diff_limit),
    )


# ------------------------------------------------------------ label drafts

LABEL_SYSTEM_PROMPT = """You label human review comments on documentation pull requests for a benchmark.
Decide whether the comment reports a defect, a nit or something to skip, under these criteria.
Answer with one JSON object: {"kind": "defect"|"nit"|"skip", "rule_id": <rule id or null>, "note": <one sentence, at most 40 words, saying what was wrong and what is correct, or why it is a nit or skip>}.
A defect needs a rule_id from the list in the criteria. Be conservative: when unsure between defect and nit, answer nit.

"""


class LabelProposal(BaseModel):
    kind: DefectKind = "unadjudicated"
    rule_id: str | None = None
    note: str = ""


class LabelRow(BaseModel):
    """One unadjudicated comment with its evidence, a proposal and room for the decision."""

    sample_id: str
    defect_id: str
    file_path: str
    line_start: int
    line_end: int
    comment: str
    source: str
    evidence: str
    proposal: LabelProposal = Field(default_factory=LabelProposal)
    decision: Literal["defect", "nit", "skip", "accept", "duplicate", ""] = ""
    rule_id: str | None = None
    note: str = ""
    duplicate_of: str | None = None


def propose_label(model: TextModel, evidence: LabelEvidence) -> LabelProposal:
    try:
        answer = ask(model, LABEL_SYSTEM_PROMPT + criteria_text(), evidence.as_text())
    except ReviewerError:
        return LabelProposal()
    data = parse_json_object(answer)
    kind = data.get("kind")
    rule = data.get("rule_id")
    if kind not in ("defect", "nit", "skip"):
        return LabelProposal()
    else:
        pass
    if not isinstance(rule, str) or rule not in RULE_IDS:
        rule = None
    else:
        pass
    if kind == "defect" and rule is None:
        kind = "nit"
    else:
        pass
    return LabelProposal(
        kind=kind, rule_id=rule, note=str(data.get("note") or "")[:400]
    )


def draft_labels(
    cases: list[ReplayCase],
    repository: Path,
    final_heads: dict[int, str | None],
    model: TextModel | None,
) -> list[LabelRow]:
    rows: list[LabelRow] = []
    for case in cases:
        for defect in case.unadjudicated:
            evidence = label_evidence(
                case, defect, repository, final_heads.get(case.pull_request_number)
            )
            proposal = propose_label(model, evidence) if model else LabelProposal()
            rows.append(
                LabelRow(
                    sample_id=case.sample_id,
                    defect_id=defect.defect_id,
                    file_path=defect.file_path,
                    line_start=defect.line_start,
                    line_end=defect.line_end,
                    comment=defect.note,
                    source=defect.source,
                    evidence=evidence.as_text(),
                    proposal=proposal,
                )
            )
    return rows


def add_duplicate_anchor(
    case: ReplayCase, duplicate_of: str | None, anchor: AnchorRange, row_id: str
) -> None:
    """Record anchor as another place of an existing defect label of the same case."""
    target = next(
        (d for d in case.labeled_defects if d.defect_id == duplicate_of), None
    )
    if target is None:
        raise ValueError(
            f"{row_id}: duplicate_of {duplicate_of!r} is not a label of {case.sample_id}"
        )
    elif target.kind != "defect":
        raise ValueError(f"{row_id}: duplicate_of {duplicate_of} is not a defect")
    else:
        pass
    places = [(target.file_path, target.line_start, target.line_end)] + [
        (a.file_path, a.line_start, a.line_end) for a in target.additional_anchors
    ]
    if (anchor.file_path, anchor.line_start, anchor.line_end) not in places:
        target.additional_anchors.append(anchor)
    else:
        pass


def apply_labels(cases: list[ReplayCase], rows: list[LabelRow]) -> int:
    """Set the decided kind, rule and note; blank decisions are left alone.

    duplicate removes the comment's label and keeps its lines as an
    additional anchor of the duplicate_of label, so the defect counts once.
    """
    decided = {(row.sample_id, row.defect_id): row for row in rows if row.decision}
    applied = 0
    for case in cases:
        updated: list[ReplayDefect] = []
        duplicates: list[tuple[LabelRow, ReplayDefect]] = []
        for defect in case.labeled_defects:
            row = decided.get((case.sample_id, defect.defect_id))
            if row is None:
                updated.append(defect)
                continue
            else:
                pass
            if row.decision == "duplicate":
                duplicates.append((row, defect))
                applied += 1
                continue
            else:
                pass
            if row.decision == "accept":
                kind, rule, note = (
                    row.proposal.kind,
                    row.proposal.rule_id,
                    row.proposal.note,
                )
                if kind == "unadjudicated":
                    raise ValueError(f"{row.defect_id}: nothing proposed to accept")
                else:
                    pass
            else:
                kind, rule, note = row.decision, row.rule_id, row.note
            if rule is not None and rule not in RULE_IDS:
                raise ValueError(f"{row.defect_id}: unknown rule {rule}")
            elif kind == "defect" and rule is None:
                raise ValueError(f"{row.defect_id}: a defect needs a rule_id")
            else:
                pass
            if not note:
                note = defect.note
            else:
                pass
            updated.append(
                defect.model_copy(update={"kind": kind, "rule_id": rule, "note": note})
            )
            applied += 1
        case.labeled_defects = updated
        for row, defect in duplicates:
            add_duplicate_anchor(
                case,
                row.duplicate_of,
                AnchorRange(
                    file_path=defect.file_path,
                    line_start=defect.line_start,
                    line_end=defect.line_end,
                    source=defect.source or defect.defect_id,
                ),
                row.defect_id,
            )
    return applied


# -------------------------------------------------------- unmatched findings

JUDGE_SYSTEM_PROMPT = """You judge findings of an automated documentation reviewer against a benchmark of human-labeled defects.
Given the labeled defects of one pull request revision and one reviewer finding, answer with one JSON object:
{"verdict": "same_defect"|"real_defect"|"not_a_defect", "defect_id": <id of the labeled defect it reports, or null>, "reason": <one sentence>}.
same_defect: the finding reports one of the labeled defects, even on different lines or under a different rule.
real_defect: the finding reports a real problem in the documentation, backed by its evidence, that no labeled defect covers.
not_a_defect: the finding is wrong, unverifiable from its evidence, or a style preference.
Judge from the quotes and evidence given; do not assume facts not shown."""


class Judgement(BaseModel):
    verdict: Verdict
    defect_id: str | None = None
    reason: str = ""


def judge_finding(model: TextModel, case: ReplayCase, finding: Finding) -> Judgement:
    labeled = (
        "\n".join(
            f"- {d.defect_id} ({d.rule_id or 'any rule'}) {d.file_path}:{d.line_start}-{d.line_end}: {d.note}"
            for d in case.defects
        )
        or "(none)"
    )
    prompt = (
        f"Labeled defects:\n{labeled}\n\nFinding ({finding.rule_id}) "
        f"{finding.file_path}:{finding.line_start}-{finding.line_end}\n"
        f"Quote: {finding.quote}\nClaim: {finding.claim}\n"
        f"Evidence {finding.evidence_file_path}:{finding.evidence_line_start}-"
        f"{finding.evidence_line_end}: {finding.evidence_quote}\nImpact: {finding.impact}"
    )
    try:
        answer = ask(model, JUDGE_SYSTEM_PROMPT, prompt)
    except ReviewerError as error:
        return Judgement(verdict="unjudged", reason=f"judge request failed: {error}")
    data = parse_json_object(answer)
    verdict = data.get("verdict")
    defect_id = data.get("defect_id")
    reason = str(data.get("reason") or "")
    known = {d.defect_id for d in case.defects}
    if verdict == "same_defect" and isinstance(defect_id, str) and defect_id in known:
        return Judgement(verdict="same_defect", defect_id=defect_id, reason=reason)
    elif verdict == "same_defect":
        return Judgement(
            verdict="unjudged",
            reason=f"judge named no labeled defect of this case: {reason}",
        )
    elif verdict == "real_defect":
        return Judgement(verdict="real_defect", reason=reason)
    elif verdict == "not_a_defect":
        return Judgement(verdict="not_a_defect", reason=reason)
    else:
        return Judgement(verdict="unjudged", reason="judge answer had no verdict")


class FindingRow(BaseModel):
    """One unmatched reviewer finding, for a person to decide on."""

    sample_id: str
    pull_request_number: int
    head_commit_sha: str
    finding_id: str
    rule_id: str
    file_path: str
    line_start: int
    line_end: int
    quote: str
    claim: str
    evidence_file_path: str
    evidence_line_start: int
    evidence_line_end: int
    evidence_quote: str
    impact: str
    judge_verdict: Verdict | None = None
    judge_reason: str = ""
    decision: Decision = ""
    rule_id_override: str | None = None
    note: str = ""
    duplicate_of: str | None = None


def needs_decision(
    case: ReplayCase, finding: Finding, record: MatchRecord | None
) -> bool:
    """Whether no label settles this finding yet.

    Sharing lines with a label is not enough when the run recorded its matches: a finding the matching rules or a person kept apart from that label is a new one. A skip label settles a finding only when it describes the same problem, and a label of its own that was retired for a replacing label settles it too.
    """
    own_label_id = f"f{finding_key(finding)}"
    if record is None:
        return not any(label.accepts(finding) for label in case.labeled_defects)
    elif own_label_id in case.retired_label_ids or any(
        label.defect_id == own_label_id
        or any(anchor.source == own_label_id for anchor in label.additional_anchors)
        for label in case.labeled_defects
    ):
        return False
    else:
        return record.outcome == "false_positive" and not any(
            label.kind == "skip"
            and label.accepts(finding)
            and wording_overlap(finding, label) >= MINIMUM_WORDING_OVERLAP
            for label in case.labeled_defects
        )


def load_match_records(run_directory: Path) -> dict[str, dict[str, MatchRecord]]:
    """The run's matches by sample id and finding id; empty for a run from before they were written."""
    path = run_directory / "matches.json"
    if not path.exists():
        return {}
    else:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        records = {
            str(sample_id): [MatchRecord.model_validate(entry) for entry in entries]
            for sample_id, entries in raw.items()
        }
        return {
            sample_id: {record.finding_id: record for record in of_case}
            for sample_id, of_case in records.items()
        }


def export_findings(
    run_directory: Path,
    cases: list[ReplayCase],
    judgements: dict[str, dict[str, Judgement]] | None = None,
) -> list[FindingRow]:
    """The unmatched findings of a replay run, judged verdicts attached."""
    by_id = {case.sample_id: case for case in cases}
    rows: list[FindingRow] = []
    summary: object = json.loads(
        (run_directory / "cases.json").read_text(encoding="utf-8")
    )
    assert isinstance(summary, list)
    match_records = load_match_records(run_directory)
    for entry in summary:
        sample_id = str(entry["sample_id"])
        case = by_id.get(sample_id)
        if case is None or entry.get("execution") != "complete":
            continue
        else:
            pass
        report_path = run_directory / sample_id / "report.json"
        report: object = json.loads(report_path.read_text(encoding="utf-8"))
        assert isinstance(report, dict)
        for raw in report.get("findings", []):
            try:
                finding = Finding.model_validate(raw)
            except ValidationError:
                continue
            key = finding_key(finding)
            record = match_records.get(sample_id, {}).get(key)
            if finding.rule_id in case.ignored_rule_ids or not needs_decision(
                case, finding, record
            ):
                continue
            else:
                pass
            judgement = (judgements or {}).get(sample_id, {}).get(key)
            rows.append(
                FindingRow(
                    sample_id=sample_id,
                    pull_request_number=case.pull_request_number,
                    head_commit_sha=case.head_commit_sha,
                    finding_id=key,
                    rule_id=finding.rule_id,
                    file_path=finding.file_path,
                    line_start=finding.line_start,
                    line_end=finding.line_end,
                    quote=finding.quote,
                    claim=finding.claim,
                    evidence_file_path=finding.evidence_file_path,
                    evidence_line_start=finding.evidence_line_start,
                    evidence_line_end=finding.evidence_line_end,
                    evidence_quote=finding.evidence_quote,
                    impact=finding.impact,
                    judge_verdict=judgement.verdict if judgement else None,
                    judge_reason=judgement.reason if judgement else "",
                )
            )
    return rows


@dataclass(kw_only=True)
class Calibration:
    """How the judge's verdicts compare with the person's decisions."""

    decided: int = 0
    judged: int = 0
    agreed: int = 0
    disagreements: list[tuple[str, str, str, str]] = field(default_factory=list)

    def record(self, row: FindingRow) -> None:
        """Compare the person's decision with the judge's verdict, when there is one."""
        if row.judge_verdict is not None and row.judge_verdict != "unjudged":
            self.judged += 1
            if JUDGE_TO_DECISION.get(row.judge_verdict) == row.decision:
                self.agreed += 1
            else:
                self.disagreements.append(
                    (row.sample_id, row.finding_id, row.judge_verdict, row.decision)
                )
        else:
            pass

    def summary(self) -> str:
        if not self.judged:
            return f"{self.decided} decisions applied; no judge verdicts to compare."
        else:
            return (
                f"{self.decided} decisions applied; the judge agreed on "
                f"{self.agreed} of {self.judged} it had judged."
            )


JUDGE_TO_DECISION = {
    "real_defect": "defect",
    "not_a_defect": "reject",
    "same_defect": "duplicate",
}


def apply_findings(
    cases: list[ReplayCase], rows: list[FindingRow], source: str
) -> Calibration:
    """Turn decisions into labels: defect, nit, or a skip that records the rejection."""
    by_id = {case.sample_id: case for case in cases}
    calibration = Calibration()
    for row in rows:
        if not row.decision:
            continue
        else:
            pass
        case = by_id.get(row.sample_id)
        if case is None:
            raise ValueError(f"{row.sample_id}: not in the case files")
        else:
            pass
        if row.decision == "duplicate":
            add_duplicate_anchor(
                case,
                row.duplicate_of,
                AnchorRange(
                    file_path=row.file_path,
                    line_start=row.line_start,
                    line_end=row.line_end,
                    source=f"f{row.finding_id}",
                ),
                row.finding_id,
            )
            calibration.decided += 1
            calibration.record(row)
            continue
        else:
            pass
        rule = row.rule_id_override or row.rule_id
        if rule not in RULE_IDS:
            raise ValueError(f"{row.finding_id}: unknown rule {rule}")
        else:
            pass
        kind: DefectKind = {"defect": "defect", "nit": "nit", "reject": "skip"}[
            row.decision
        ]
        note = row.note or row.claim
        if row.decision == "reject":
            note = "Reviewer finding judged not a defect: " + note
        else:
            pass
        defect_id = f"f{row.finding_id}"
        if defect_id in case.retired_label_ids or any(
            d.defect_id == defect_id for d in case.labeled_defects
        ):
            continue
        else:
            pass
        case.labeled_defects.append(
            ReplayDefect(
                defect_id=defect_id,
                rule_id=rule if kind == "defect" else None,
                file_path=row.file_path,
                line_start=row.line_start,
                line_end=row.line_end,
                kind=kind,
                note=note,
                source=source,
            )
        )
        calibration.decided += 1
        calibration.record(row)
    return calibration


def read_rows(path: Path, model: type[BaseModel]) -> list[BaseModel]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list")
    else:
        return [model.model_validate(entry) for entry in raw]


def write_rows(path: Path, rows: list[BaseModel]) -> None:
    path.write_text(
        json.dumps([row.model_dump(mode="json") for row in rows], indent=2) + "\n",
        encoding="utf-8",
    )


# ------------------------------------------------------- judge agreement

HUMAN_TO_CLASS = {
    "defect": "defect",
    "nit": "not_defect",
    "reject": "not_defect",
    "duplicate": "duplicate",
}
JUDGE_TO_CLASS = {
    "real_defect": "defect",
    "not_a_defect": "not_defect",
    "same_defect": "duplicate",
}
AGREEMENT_CLASSES = ("defect", "not_defect", "duplicate")


class AgreementRow(BaseModel):
    """One finding decided by a person, with the judge's verdict on it.

    independent is true when the person decided without seeing any
    drafted decision or the judge's verdict; only those rows measure
    human-judge agreement.
    """

    finding_id: str
    human_decision: Literal["defect", "nit", "reject", "duplicate", "uncertain"]
    judge_verdict: Verdict
    judge_reason: str = ""
    independent: bool


def judge_agreement(rows: list[AgreementRow]) -> dict[str, object]:
    """Agreement, Cohen's kappa and the confusion matrix, independent rows apart."""
    from scripts.docs_review.evaluate import wilson_interval

    def report(selected: list[AgreementRow]) -> dict[str, object]:
        pairs = [
            (
                HUMAN_TO_CLASS[row.human_decision],
                JUDGE_TO_CLASS[row.judge_verdict],
                row.finding_id,
            )
            for row in selected
            if row.human_decision != "uncertain" and row.judge_verdict != "unjudged"
        ]
        count = len(pairs)
        agreed = sum(human == judge for human, judge, _ in pairs)
        matrix = {
            human: {
                judge: sum(1 for h, j, _ in pairs if (h, j) == (human, judge))
                for judge in AGREEMENT_CLASSES
            }
            for human in AGREEMENT_CLASSES
        }
        if count:
            observed = agreed / count
            expected = sum(
                sum(matrix[c].values()) * sum(matrix[h][c] for h in AGREEMENT_CLASSES)
                for c in AGREEMENT_CLASSES
            ) / (count * count)
            kappa = None if expected == 1 else (observed - expected) / (1 - expected)
            low, high = wilson_interval(agreed, count)
        else:
            observed, kappa, low, high = None, None, None, None
        return {
            "rows": len(selected),
            "uncertain_excluded": sum(
                row.human_decision == "uncertain" for row in selected
            ),
            "unjudged_excluded": sum(
                row.judge_verdict == "unjudged" for row in selected
            ),
            "unjudged_reasons": {
                row.finding_id: row.judge_reason
                for row in selected
                if row.judge_verdict == "unjudged"
            },
            "judge_coverage": (
                sum(row.judge_verdict != "unjudged" for row in selected) / len(selected)
                if selected
                else None
            ),
            "compared": count,
            "agreement": observed,
            "agreement_interval": [low, high],
            "cohens_kappa": kappa,
            "confusion_matrix_human_by_judge": matrix,
            "disagreements": [
                {"finding_id": fid, "human": h, "judge": j}
                for h, j, fid in pairs
                if h != j
            ],
        }

    return {
        "independent_human_judge": report([r for r in rows if r.independent]),
        "after_seeing_drafts": report([r for r in rows if not r.independent]),
        "all": report(rows),
    }
