# SPDX-License-Identifier: Apache-2.0
"""Ablation runs of the reviewer: what each arm ran with, and a paired comparison on the same cases.

An arm is one saved replay run plus a manifest of everything that could
change its findings: the dataset and label fingerprints, the scoring
protocol and view, the reviewer commit, the model and its settings, and the
parts of the prompt apart (skill, memory, tool definitions), because the
recorded prompt version hashes all of them together and cannot say which
one changed. An arm declares the fields it means to change; any other
difference is reported as a confound, so an arm that also edited the base
prompt does not pass for a single-variable change.

Two arms are compared only on the cases both completed and the view
scored in both, with the same labels, protocol and view, and the duplicate
groups views would apply, so each arm's figures are those views gives on
the paired cases. A case the view excludes in one arm (model_only: a
finding of unknown source) is left out of both and listed for that arm.
Figures a run did not record (tool calls, tokens) are reported as not
recorded, never estimated.

Leakage checks: memory built from held-out pull requests, and evidence
read after a case's cutoff or from another revision.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import ReplacedDecision, ScoringProtocol
from scripts.docs_review.provenance import (
    classified_evidence_problems,
    evidence_of_report,
)
from scripts.docs_review.replay import ReplayCase, dataset_fingerprint
from scripts.docs_review.sources import SourceRecords
from scripts.docs_review.views import DuplicateGroup, ViewName, score_views

EXPERIMENT_SCHEMA = "experiment-manifest/1"
COMPARISON_SCHEMA = "ablation-comparison/1"
# Settings that only bound waiting; they cannot change what the reviewer finds.
NOT_BEHAVIOURAL = frozenset({"request_timeout_seconds"})
# Fields that must be equal for two arms to be compared at all.
MUST_MATCH = (
    "dataset_cases_sha256",
    "labels_sha256",
    "scoring_protocol",
    "evaluation_view",
)
NotRecorded = Literal["not_recorded"]
# A component hash git could not read: the arms cannot be shown to share it.
UNAVAILABLE = "unavailable"
COMPONENT_HASHES = ("skill_sha256", "memory_sha256", "agent_sha256")
LeakageCheck = Literal["checked", "not_checked"]


class ReviewerComponents(BaseModel):
    """The parts of the reviewer that the prompt version hashes together, kept apart."""

    skill_sha256: str | None = None
    memory_sha256: str | None = None
    agent_sha256: str | None = None
    tool_names: list[str] = Field(default_factory=list)


class ExperimentManifest(BaseModel):
    # The arm's owner edits it by hand: a misspelled field must fail, not be dropped.
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["experiment-manifest/1"] = EXPERIMENT_SCHEMA
    experiment_id: str = Field(min_length=1)
    arm: str = Field(min_length=1)
    run_id: str | None
    dataset_version: str
    dataset_cases_sha256: str
    labels_sha256: str
    scoring_protocol: ScoringProtocol
    evaluation_view: ViewName
    reviewer_commit_sha: str | None
    model_name: str | None
    model_settings_sha256: str | None
    model_settings: dict[str, object] = Field(default_factory=dict)
    prompt_versions: list[str] = Field(default_factory=list)
    policy_versions: list[str] = Field(default_factory=list)
    components: ReviewerComponents = Field(default_factory=ReviewerComponents)
    memory_version: str | None = None
    memory_source_pull_requests: list[int] = Field(default_factory=list)
    enabled_tools: list[str] = Field(default_factory=list)
    tool_budget: dict[str, object] = Field(default_factory=dict)
    seed: int | None = None
    # Fields this arm means to change relative to the baseline.
    declared_changes: list[str] = Field(default_factory=list)
    notes: str = ""
    # Reviewer files with uncommitted changes when the run called the model; None when not recorded.
    reviewer_dirty_files: list[str] | None = None


def labels_sha256(cases: list[ReplayCase]) -> str:
    """A hash of every label of the cases, apart from their inputs."""
    labels = sorted(
        (
            case.sample_id,
            case.head_commit_sha,
            [d.model_dump(mode="json") for d in case.labeled_defects],
        )
        for case in cases
    )
    return hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()


def git_text(repository: Path, commit: str, path: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{path}"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    else:
        return completed.stdout.decode("utf-8")


def tool_names_in(agent: str) -> list[str]:
    """Tool names defined in agent.py, whether written as a string or as a module constant."""
    constants = dict(
        re.findall(
            r'^([A-Z][A-Z0-9_]*)\s*(?::[^=\n]+)?=\s*"([a-z_]+)"\s*$', agent, re.M
        )
    )
    literal = re.findall(r'\bname="([a-z_]+)"', agent)
    by_constant = [
        constants[name]
        for name in re.findall(r"\bname=([A-Z][A-Z0-9_]*)\b", agent)
        if name in constants
    ]
    return sorted(set(literal) | set(by_constant))


def components_at(repository: Path, commit: str) -> ReviewerComponents:
    """The reviewer's skill, memory and tool definitions at a commit, read with git."""

    def digest(text: str | None) -> str | None:
        return hashlib.sha256(text.encode()).hexdigest() if text is not None else None

    agent = git_text(repository, commit, "scripts/docs_review/agent.py")
    return ReviewerComponents(
        skill_sha256=digest(
            git_text(repository, commit, "scripts/docs_review/skill.md")
        ),
        memory_sha256=digest(
            git_text(repository, commit, "scripts/docs_review/memory.md")
        ),
        agent_sha256=digest(agent),
        tool_names=tool_names_in(agent or ""),
    )


def manifest_from_run(
    run_directory: Path,
    cases: list[ReplayCase],
    experiment_id: str,
    arm: str,
    scoring: ScoringProtocol,
    view: ViewName,
    dataset: dict[str, object],
    repository: Path | None = None,
    declared_changes: list[str] | None = None,
) -> ExperimentManifest:
    """What can be read from the run itself; memory version, sources and seed are left for the arm's owner."""
    baseline: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(baseline, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        settings = dict(baseline.get("model_settings") or {})
    behavioural = {
        key: value
        for key, value in settings.items()
        if key not in NOT_BEHAVIOURAL
        and key not in ("endpoint_url", "api_key_environment_variable")
    }
    commit = baseline.get("reviewer_commit_sha")
    dirty_files = baseline.get("reviewer_dirty_files")
    components = (
        components_at(repository, commit)
        if repository is not None and isinstance(commit, str)
        else ReviewerComponents()
    )
    return ExperimentManifest(
        experiment_id=experiment_id,
        arm=arm,
        run_id=(
            baseline.get("run_id") if isinstance(baseline.get("run_id"), str) else None
        ),
        dataset_version=str(dataset.get("version", "unversioned")),
        dataset_cases_sha256=str(dataset.get("cases_sha256", "")),
        labels_sha256=labels_sha256(cases),
        scoring_protocol=scoring,
        evaluation_view=view,
        reviewer_commit_sha=commit if isinstance(commit, str) else None,
        model_name=(str(settings["model_name"]) if "model_name" in settings else None),
        model_settings_sha256=(
            hashlib.sha256(json.dumps(behavioural, sort_keys=True).encode()).hexdigest()
            if settings
            else None
        ),
        model_settings=behavioural,
        prompt_versions=list(baseline.get("prompt_versions") or []),
        policy_versions=list(baseline.get("policy_versions") or []),
        components=components,
        enabled_tools=list(components.tool_names),
        tool_budget={
            key: settings[key]
            for key in ("max_tool_rounds", "max_output_tokens", "max_tool_result_bytes")
            if key in settings
        },
        declared_changes=list(declared_changes or []),
        reviewer_dirty_files=(
            [str(name) for name in dirty_files]
            if isinstance(dirty_files, list)
            else None
        ),
    )


class ManifestDifference(BaseModel):
    field: str
    baseline: object
    candidate: object
    declared: bool


def compare_manifests(
    baseline: ExperimentManifest, candidate: ExperimentManifest
) -> list[ManifestDifference]:
    """Every field that differs between two arms; a must-match field is an error."""
    for name in MUST_MATCH:
        if getattr(baseline, name) != getattr(candidate, name):
            raise ValueError(
                f"the arms differ in {name} ({getattr(baseline, name)} and "
                f"{getattr(candidate, name)}), so their figures are not comparable"
            )
        else:
            pass
    ignored = {
        "schema_version",
        "experiment_id",
        "arm",
        "run_id",
        "declared_changes",
        "notes",
    }
    first = baseline.model_dump(mode="json")
    second = candidate.model_dump(mode="json")
    differences: list[ManifestDifference] = []
    # Without agent.py on an arm its tool names are unknown, not empty.
    agent_known = (
        first["components"].get("agent_sha256") is not None,
        second["components"].get("agent_sha256") is not None,
    )

    def unavailable(
        field_name: str, key: str, before: object, after: object
    ) -> tuple[object, object] | None:
        """Both values, with "unavailable" for a side git could not read; None when both are known."""
        if field_name == "components" and key in COMPONENT_HASHES:
            known = (before is not None, after is not None)
        elif (field_name == "components" and key == "tool_names") or (
            field_name == "enabled_tools" and not (before or after)
        ):
            known = agent_known
        else:
            return None
        if all(known):
            return None
        else:
            return (
                before if known[0] else UNAVAILABLE,
                after if known[1] else UNAVAILABLE,
            )

    for name in first:
        if name in ignored:
            continue
        elif name == "components":
            for key in sorted(set(first[name]) | set(second[name])):
                before, after = first[name].get(key), second[name].get(key)
                shown = unavailable(name, key, before, after)
                if shown is None and before == after:
                    continue
                else:
                    dotted = f"{name}.{key}"
                    differences.append(
                        ManifestDifference(
                            field=dotted,
                            baseline=shown[0] if shown else before,
                            candidate=shown[1] if shown else after,
                            declared=dotted in candidate.declared_changes
                            or name in candidate.declared_changes,
                        )
                    )
            continue
        elif name == "enabled_tools" and (
            shown := unavailable(name, "", first[name], second[name])
        ):
            differences.append(
                ManifestDifference(
                    field=name,
                    baseline=shown[0],
                    candidate=shown[1],
                    declared=name in candidate.declared_changes,
                )
            )
            continue
        elif first[name] == second[name]:
            continue
        elif isinstance(first[name], dict) and isinstance(second[name], dict):
            for key in sorted(set(first[name]) | set(second[name])):
                if first[name].get(key) != second[name].get(key):
                    dotted = f"{name}.{key}"
                    differences.append(
                        ManifestDifference(
                            field=dotted,
                            baseline=first[name].get(key),
                            candidate=second[name].get(key),
                            declared=dotted in candidate.declared_changes
                            or name in candidate.declared_changes,
                        )
                    )
                else:
                    pass
        else:
            differences.append(
                ManifestDifference(
                    field=name,
                    baseline=first[name],
                    candidate=second[name],
                    declared=name in candidate.declared_changes,
                )
            )
    return differences


class ArmFigures(BaseModel):
    arm: str
    case_count: int
    complete_case_count: int
    completion_rate: float | None
    paired_case_count: int
    true_positive_count: int
    false_positive_count: int
    false_negative_count: int
    precision: float | Literal["not_computable"]
    recall: float | Literal["not_computable"]
    f1: float | Literal["not_computable"]
    false_positives_per_case: float | Literal["not_computable"]
    # Findings a confirmed duplicate group already counts, left out as views leaves them out.
    merged_duplicate_count: int = 0
    # Complete cases of the split this arm's view excludes, by reason; none is paired.
    excluded_case_count: int = 0
    excluded_by_reason: dict[str, int] = Field(default_factory=dict)
    median_latency_seconds: float | NotRecorded
    total_latency_seconds: float | NotRecorded
    model_requests: int | NotRecorded
    tool_calls: int | NotRecorded
    tokens: int | NotRecorded
    cost_units: float | NotRecorded
    failure_reasons: dict[str, int]


class CaseDelta(BaseModel):
    sample_id: str
    caught_gained: list[str]
    caught_lost: list[str]
    false_positive_change: int


class AblationComparison(BaseModel):
    schema_version: Literal["ablation-comparison/1"] = COMPARISON_SCHEMA
    experiment_id: str
    split: str
    view: ViewName
    scoring_protocol: ScoringProtocol
    scoring_sources: dict[str, str] = Field(default_factory=dict)
    # Duplicate groups given, by status; only confirmed ones merge findings, in both arms.
    duplicate_groups: dict[str, int] = Field(default_factory=dict)
    baseline: ArmFigures
    candidate: ArmFigures
    manifest_differences: list[ManifestDifference]
    confounds: list[str]
    unpaired_cases: dict[str, list[str]]
    # Per arm, the complete cases its view excludes and why; also in unpaired_cases.
    excluded_cases: dict[str, dict[str, str]] = Field(default_factory=dict)
    # Per arm, the decisions on its findings that name a label the case no longer
    # scores, as views lists them; those findings count as false positives.
    stale_match_decisions: dict[str, list[dict[str, object]]] = Field(
        default_factory=dict
    )
    case_deltas: list[CaseDelta]
    # Paired counts of cases that moved; no significance is claimed here.
    cases_with_more_caught: int
    cases_with_fewer_caught: int
    cases_with_more_false_positives: int
    cases_with_fewer_false_positives: int
    leakage: list[str]
    # Evidence references too incomplete to check for leakage; not leakage themselves.
    evidence_record_problems: list[str]
    notes: list[str]
    # Whether each arm's memory could be checked for held-out pull requests at all.
    memory_leakage_check: dict[str, LeakageCheck] = Field(default_factory=dict)


def ratio(numerator: float, denominator: float) -> float | Literal["not_computable"]:
    return round(numerator / denominator, 6) if denominator else "not_computable"


def recorded_sum(rows: list[dict[str, object]], key: str) -> int | NotRecorded:
    values = [row.get(key) for row in rows]
    if not values or any(not isinstance(v, int) or isinstance(v, bool) for v in values):
        return "not_recorded"
    else:
        return sum(int(v) for v in values)  # type: ignore[arg-type]


def arm_figures(
    arm: str,
    run_directory: Path,
    view_cases: dict[str, dict[str, object]],
    paired: list[str],
    split_cases: list[str],
    call_cost_cents: object,
    excluded: dict[str, str],
) -> ArmFigures:
    """One arm on the paired cases; completion, failures and exclusions over every case of the split."""
    summary: object = json.loads(
        (run_directory / "cases.json").read_text(encoding="utf-8")
    )
    if not isinstance(summary, list):
        raise ValueError(f"{run_directory}: cases.json is not a list")
    else:
        rows = {
            str(r["sample_id"]): r
            for r in summary
            if str(r["sample_id"]) in split_cases
        }
    complete = [
        s for s in split_cases if s in rows and rows[s].get("execution") == "complete"
    ]
    tp = sum(len(view_cases[s]["matched"]) for s in paired)  # type: ignore[arg-type]
    fp = sum(len(view_cases[s]["false_positive_ids"]) for s in paired)  # type: ignore[arg-type]
    fn = sum(len(view_cases[s]["missed"]) for s in paired)  # type: ignore[arg-type]
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    if isinstance(precision, float) and isinstance(recall, float):
        f1: float | Literal["not_computable"] = (
            round(2 * precision * recall / (precision + recall), 6)
            if precision + recall
            else 0.0
        )
    else:
        f1 = "not_computable"
    paired_rows = [rows[s] for s in paired]
    latencies = [r.get("latency_seconds") for r in paired_rows]
    has_latency = bool(latencies) and all(
        isinstance(v, (int, float)) for v in latencies
    )
    cost_cents = recorded_sum(paired_rows, "usage_cost_cents")
    failures: dict[str, int] = {}
    for sample_id in split_cases:
        row = rows.get(sample_id)
        if row is None:
            reason = "no output"
        elif row.get("execution") != "complete":
            reason = str(row.get("incomplete_reason") or "incomplete")[:80]
        else:
            continue
        failures[reason] = failures.get(reason, 0) + 1
    return ArmFigures(
        arm=arm,
        case_count=len(split_cases),
        complete_case_count=len(complete),
        completion_rate=(
            round(len(complete) / len(split_cases), 6) if split_cases else None
        ),
        paired_case_count=len(paired),
        true_positive_count=tp,
        false_positive_count=fp,
        false_negative_count=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positives_per_case=ratio(fp, len(paired)),
        merged_duplicate_count=sum(
            len(view_cases[s]["merged_duplicates"]) for s in paired  # type: ignore[arg-type]
        ),
        excluded_case_count=len(excluded),
        excluded_by_reason=dict(
            sorted(Counter(r.split(":", 1)[0] for r in excluded.values()).items())
        ),
        median_latency_seconds=(
            round(float(statistics.median(latencies)), 3)  # type: ignore[arg-type]
            if has_latency
            else "not_recorded"
        ),
        total_latency_seconds=(
            round(float(sum(latencies)), 3)  # type: ignore[arg-type]
            if has_latency
            else "not_recorded"
        ),
        model_requests=recorded_sum(paired_rows, "request_count"),
        tool_calls=recorded_sum(paired_rows, "tool_call_count"),
        tokens=recorded_sum(paired_rows, "token_count"),
        cost_units=(
            round(cost_cents / call_cost_cents, 3)
            if isinstance(cost_cents, int)
            and isinstance(call_cost_cents, int)
            and call_cost_cents
            else "not_recorded"
        ),
        failure_reasons=failures,
    )


def leakage_problems(
    manifest: ExperimentManifest,
    cases: list[ReplayCase],
    run_directory: Path,
) -> tuple[list[str], list[str]]:
    """Leakage (held-out pull requests in the memory's sources, evidence a historical review could not have had), and evidence records too incomplete to check."""
    problems: list[str] = []
    record_problems: list[str] = []
    held_out = {c.pull_request_number for c in cases if c.split == "held_out"}
    leaked = sorted(set(manifest.memory_source_pull_requests) & held_out)
    if leaked:
        problems.append(
            f"arm {manifest.arm}: the memory was built from held-out pull requests "
            f"{leaked}"
        )
    else:
        pass
    for case in cases:
        report_path = run_directory / case.sample_id / "report.json"
        if not report_path.exists():
            continue
        else:
            raw: object = json.loads(report_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            continue
        else:
            merge_base = raw.get("merge_base_commit_sha")
        for index, record in enumerate(evidence_of_report(raw)):
            if record == "not_recorded":
                continue
            else:
                pass
            for ref in record:
                for kind, problem in classified_evidence_problems(
                    case, merge_base if isinstance(merge_base, str) else None, ref
                ):
                    (problems if kind == "leakage" else record_problems).append(
                        f"arm {manifest.arm}: {case.sample_id} finding {index}: {problem}"
                    )
    return problems, record_problems


def check_manifest_inputs(
    manifest: ExperimentManifest, cases: list[ReplayCase], run_directory: Path
) -> None:
    """A manifest must describe the --cases it is compared on and the run directory it stands for."""
    for name, actual in (
        ("labels_sha256", labels_sha256(cases)),
        ("dataset_cases_sha256", dataset_fingerprint(cases)),
    ):
        if getattr(manifest, name) != actual:
            raise ValueError(
                f"arm {manifest.arm}: the manifest's {name} {getattr(manifest, name)} "
                f"is not that of the cases given ({actual}); make the manifest from "
                "these cases"
            )
        else:
            pass
    record: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(record, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        run_id = record.get("run_id") if isinstance(record.get("run_id"), str) else None
    if not run_id or not run_id.strip() or run_id != manifest.run_id:
        raise ValueError(
            f"arm {manifest.arm}: the manifest's run_id {manifest.run_id} is not that "
            f"of {run_directory} ({run_id})"
        )
    else:
        dataset = record.get("dataset")
    scored_on = dataset.get("cases_sha256") if isinstance(dataset, dict) else None
    if (
        isinstance(scored_on, str)
        and scored_on
        and scored_on != manifest.dataset_cases_sha256
    ):
        raise ValueError(
            f"arm {manifest.arm}: {run_directory} was scored on dataset {scored_on}, "
            f"not the manifest's dataset_cases_sha256 "
            f"{manifest.dataset_cases_sha256}; rescore it with these cases first"
        )
    else:
        pass


def compare_arms(
    cases: list[ReplayCase],
    baseline_run: Path,
    candidate_run: Path,
    baseline_manifest: ExperimentManifest,
    candidate_manifest: ExperimentManifest,
    split: str,
    thresholds: EvaluationThresholds,
    baseline_sources: SourceRecords | None = None,
    candidate_sources: SourceRecords | None = None,
    decisions: dict[tuple[str, str], dict[str, str]] | None = None,
    allow_unverified_inputs: bool = False,
    replaced_decisions: list[ReplacedDecision] | None = None,
    duplicate_groups: list[DuplicateGroup] | None = None,
) -> AblationComparison:
    """Two arms on the cases both completed; every difference between them is named.

    duplicate_groups apply to both arms as views applies them: a group names
    findings by content, so it merges only in the arm whose report has them.
    """
    groups = duplicate_groups or []
    differences = compare_manifests(baseline_manifest, candidate_manifest)
    view = baseline_manifest.evaluation_view
    scoring = baseline_manifest.scoring_protocol
    if view == "audit_only":
        raise ValueError(
            "ablation does not score the audit_only view: it would judge the audit's "
            "findings against the technical labels; score each run with views "
            "--audit-labels instead"
        )
    else:
        pass
    check_manifest_inputs(baseline_manifest, cases, baseline_run)
    check_manifest_inputs(candidate_manifest, cases, candidate_run)
    scored = {}
    scoring_sources = {}
    rule_requirements = set()
    split_cases = [c.sample_id for c in cases if split == "total" or c.split == split]
    stale_decisions: dict[str, list[dict[str, object]]] = {}
    for name, run, sources in (
        ("baseline", baseline_run, baseline_sources),
        ("candidate", candidate_run, candidate_sources),
    ):
        result = score_views(
            cases,
            run,
            thresholds,
            scoring,
            source_records=sources,
            decisions=decisions,
            duplicate_groups=groups,
            allow_unverified_inputs=allow_unverified_inputs,
            scoring_origin="recorded in the arm manifests",
        )
        scoring_sources[name] = result.scoring_protocol_source
        rule_requirements.add(result.require_rule)
        if len(rule_requirements) > 1:
            raise ValueError(
                "the runs disagree on whether lines-v1 requires the same rule"
            )
        scored[name] = {
            str(row["sample_id"]): row["views"][view]  # type: ignore[index]
            for row in result.cases
        }
        stale_decisions[name] = [
            entry
            for entry in result.stale_match_decisions
            if entry["sample_id"] in split_cases
        ]

    def done(name: str, sample_id: str) -> bool:
        row = scored[name].get(sample_id)
        return row is not None and not row.get("incomplete") and "excluded" not in row

    paired = [s for s in split_cases if done("baseline", s) and done("candidate", s)]
    unpaired = {
        name: [s for s in split_cases if not done(name, s)]
        for name in ("baseline", "candidate")
    }
    excluded = {
        name: {
            s: str(scored[name][s]["excluded"])
            for s in split_cases
            if "excluded" in scored[name].get(s, {})
        }
        for name in ("baseline", "candidate")
    }
    deltas: list[CaseDelta] = []
    for sample_id in paired:
        before, after = scored["baseline"][sample_id], scored["candidate"][sample_id]
        deltas.append(
            CaseDelta(
                sample_id=sample_id,
                caught_gained=sorted(set(after["matched"]) - set(before["matched"])),  # type: ignore[arg-type]
                caught_lost=sorted(set(before["matched"]) - set(after["matched"])),  # type: ignore[arg-type]
                false_positive_change=len(after["false_positive_ids"])  # type: ignore[arg-type]
                - len(before["false_positive_ids"]),  # type: ignore[arg-type]
            )
        )
    costs = {}
    for name, run in (("baseline", baseline_run), ("candidate", candidate_run)):
        record: object = json.loads((run / "baseline.json").read_text(encoding="utf-8"))
        costs[name] = (
            record.get("call_cost_cents") if isinstance(record, dict) else None
        )
    notes = [
        "Paired on the cases both arms completed and the view scored in both; "
        "completion, failures and exclusions are over every case of the split.",
        "No significance is claimed: repeat each arm to estimate run-to-run noise "
        "before reading a difference as an effect.",
    ]

    def caught_by(name: str, sample_id: str) -> str:
        row = scored[name][sample_id]
        caught, missed = len(row["matched"]), len(row["missed"])  # type: ignore[arg-type]
        return f"{name} caught {caught} of {caught + missed}"

    for name, other in (("baseline", "candidate"), ("candidate", "baseline")):
        only_here = sorted(set(excluded[name]) - set(excluded[other]))
        if only_here:
            # What the other arm caught there says which way leaving the case out moved the comparison.
            notes.append(
                f"Excluded by the view in the {name} arm only, so left out of both "
                "arms: "
                + ", ".join(
                    f"{s} ({caught_by(other, s)})" if done(other, s) else s
                    for s in only_here
                )
            )
        else:
            pass
    confounds = [d.field for d in differences if not d.declared]
    if confounds:
        notes.append(
            "Undeclared differences make this more than a single-variable comparison: "
            + ", ".join(confounds)
        )
    else:
        pass
    memory_check: dict[str, LeakageCheck] = {}
    for role, manifest in (
        ("baseline", baseline_manifest),
        ("candidate", candidate_manifest),
    ):
        if manifest.memory_source_pull_requests:
            memory_check[role] = "checked"
        else:
            memory_check[role] = "not_checked"
            notes.append(
                f"Leakage not checked for arm {manifest.arm}: its manifest records no "
                "memory_source_pull_requests, so held-out pull requests in the memory "
                "cannot be found."
            )
        if manifest.reviewer_dirty_files:
            notes.append(
                f"Arm {manifest.arm} ran with uncommitted changes to reviewer files "
                f"({', '.join(manifest.reviewer_dirty_files)}), so its components may "
                "not be those of its commit."
            )
        else:
            pass
    if replaced_decisions:
        notes.append(
            f"{len(replaced_decisions)} stale decisions were replaced by later ones: "
            + "; ".join(
                f"{r.sample_id} {r.finding_id}: {r.old_decision} -> {r.new_decision} "
                f"({r.reason})"
                for r in replaced_decisions
            )
        )
    else:
        pass
    for name in ("baseline", "candidate"):
        # A finding the view does not score, such as the audit's in model_only, counts in none of its figures.
        left_out = [
            e
            for e in stale_decisions[name]
            if not counts_in_view(
                scored[name].get(str(e["sample_id"])), str(e["finding_id"])
            )
        ]
        counted = [e for e in stale_decisions[name] if e not in left_out]
        for entries, effect in (
            (
                counted,
                "; their findings count as false positives until a person decides "
                "them again: ",
            ),
            (
                left_out,
                f", on findings the {view} view does not score, so they count in "
                "none of its figures; a person decides them again for the views "
                "that score them: ",
            ),
        ):
            if entries:
                notes.append(
                    f"{len(entries)} stale decisions in the {name} arm name a label "
                    "the case no longer scores"
                    + effect
                    + "; ".join(
                        f"{e['sample_id']} {e['finding_id']}: {e['decision']} "
                        f"({e['stale_reason']})"
                        for e in entries
                    )
                )
            else:
                pass
    baseline_leakage, baseline_records = leakage_problems(
        baseline_manifest, cases, baseline_run
    )
    candidate_leakage, candidate_records = leakage_problems(
        candidate_manifest, cases, candidate_run
    )
    return AblationComparison(
        experiment_id=candidate_manifest.experiment_id,
        split=split,
        view=view,
        scoring_protocol=scoring,
        scoring_sources=scoring_sources,
        duplicate_groups={
            status: sum(1 for g in groups if g.status == status)
            for status in ("confirmed", "candidate", "rejected")
        },
        baseline=arm_figures(
            baseline_manifest.arm,
            baseline_run,
            scored["baseline"],
            paired,
            split_cases,
            costs["baseline"],
            excluded["baseline"],
        ),
        candidate=arm_figures(
            candidate_manifest.arm,
            candidate_run,
            scored["candidate"],
            paired,
            split_cases,
            costs["candidate"],
            excluded["candidate"],
        ),
        manifest_differences=differences,
        confounds=confounds,
        unpaired_cases=unpaired,
        excluded_cases=excluded,
        stale_match_decisions=stale_decisions,
        case_deltas=[
            d
            for d in deltas
            if d.caught_gained or d.caught_lost or d.false_positive_change
        ],
        cases_with_more_caught=sum(
            len(d.caught_gained) > len(d.caught_lost) for d in deltas
        ),
        cases_with_fewer_caught=sum(
            len(d.caught_gained) < len(d.caught_lost) for d in deltas
        ),
        cases_with_more_false_positives=sum(
            d.false_positive_change > 0 for d in deltas
        ),
        cases_with_fewer_false_positives=sum(
            d.false_positive_change < 0 for d in deltas
        ),
        leakage=[*baseline_leakage, *candidate_leakage],
        evidence_record_problems=[*baseline_records, *candidate_records],
        notes=notes,
        memory_leakage_check=memory_check,
    )


def counts_in_view(row: dict[str, object] | None, finding_id: str) -> bool:
    """Whether a finding of a case row counts in the figures of its view: the view scored the case and the finding is neither out of scope nor pending."""
    if row is None or "false_positive_ids" not in row:
        return False
    else:
        left_out = (row.get("out_of_scope"), row.get("pending_scope"))
        return not any(isinstance(ids, list) and finding_id in ids for ids in left_out)


def render_comparison(comparison: AblationComparison) -> str:
    def shown(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.3f}"
        else:
            return str(value)

    fields = (
        "case_count",
        "complete_case_count",
        "completion_rate",
        "paired_case_count",
        "true_positive_count",
        "false_positive_count",
        "false_negative_count",
        "precision",
        "recall",
        "f1",
        "false_positives_per_case",
        "merged_duplicate_count",
        "excluded_case_count",
        "median_latency_seconds",
        "total_latency_seconds",
        "model_requests",
        "tool_calls",
        "tokens",
        "cost_units",
    )
    base = comparison.baseline.model_dump()
    cand = comparison.candidate.model_dump()
    lines = [
        f"# Ablation {comparison.experiment_id}: {comparison.baseline.arm} vs "
        f"{comparison.candidate.arm}",
        "",
        f"Split `{comparison.split}`, view `{comparison.view}`, scoring "
        f"`{comparison.scoring_protocol}`.",
        *(
            f"{arm} scoring: {source}"
            for arm, source in comparison.scoring_sources.items()
        ),
        "",
        f"| figure | {comparison.baseline.arm} | {comparison.candidate.arm} |",
        "| --- | --- | --- |",
        *(f"| {name} | {shown(base[name])} | {shown(cand[name])} |" for name in fields),
        "",
        f"Cases with more caught defects: {comparison.cases_with_more_caught}; fewer: "
        f"{comparison.cases_with_fewer_caught}. More false positives: "
        f"{comparison.cases_with_more_false_positives}; fewer: "
        f"{comparison.cases_with_fewer_false_positives}.",
        "",
        "## Differences between the arms",
        "",
        *(
            f"- {d.field}: {d.baseline} -> {d.candidate}"
            + ("" if d.declared else " (undeclared)")
            for d in comparison.manifest_differences
        ),
        "",
    ]
    if comparison.memory_leakage_check:
        arms = {
            "baseline": comparison.baseline.arm,
            "candidate": comparison.candidate.arm,
        }
        lines.extend(["## Memory leakage", ""])
        for role, check in comparison.memory_leakage_check.items():
            lines.append(
                f"- {arms.get(role, role)}: "
                + (
                    "checked against the memory's source pull requests."
                    if check == "checked"
                    else "Leakage not checked: the manifest records no memory source "
                    "pull requests."
                )
            )
        lines.append("")
    else:
        pass
    if comparison.leakage:
        lines.extend(["## Leakage", "", *(f"- {p}" for p in comparison.leakage), ""])
    else:
        pass
    if comparison.evidence_record_problems:
        lines.extend(
            [
                "## Evidence records too incomplete to check for leakage",
                "",
                *(f"- {p}" for p in comparison.evidence_record_problems),
                "",
            ]
        )
    else:
        pass
    lines.extend(f"- {note}" for note in comparison.notes)
    lines.append("")
    return "\n".join(lines)
