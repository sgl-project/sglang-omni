# SPDX-License-Identifier: Apache-2.0
"""Experimental: decide whether a reviewer change beats run-to-run noise on the same cases.

Repeated runs of the current version (an A/A test) measure how much the counts move when nothing changed; a candidate passes only when nothing on the cases every run scored still waits for a person and its recall rises by more than that noise while its false positives do not. While anything waits, the result goes to a person: neither a pass nor a failure. The counts with the undecided matches all left false positives, all credited, or credited for one side only are reported beside the verdict.

The formal gate reads the model_only view that views writes; the legacy view, read from a rescored run's cases.json, gives earlier gate reports again, except where a run has undecided matches or the runs are of a kind now refused. An earlier report is reproduced exactly only by the commit that wrote it.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from scripts.docs_review.matching import ScoringProtocol
from scripts.docs_review.replay import ReplayCase, Split, dataset_fingerprint
from scripts.docs_review.views import LEFT_OUT_KINDS, MODEL_ONLY_QUESTIONS, VIEWS_SCHEMA

# One-sided 5%: how often noise alone would look like a gain if it is normally distributed.
DEFAULT_NOISE_MULTIPLIER = 1.645
PLANNED_RUN_COUNTS = (1, 2, 3, 5)

GateVerdict = Literal["pass", "needs_human", "incomplete"]
GateMode = Literal["dry_run", "enforce"]
GATE_SCHEMA = "eval-gate/1"
GATE_CONFIG_SCHEMA = "eval-gate-config/1"
# The pin of an input no run was given: runs scored without match decisions, or without confirmed duplicate groups, record null.
NO_INPUT = "none"
# model_only is read from views.json, legacy from a rescored run's cases.json.
GateView = Literal["model_only", "legacy"]
GATE_VIEWS: tuple[GateView, ...] = ("model_only", "legacy")
DEFAULT_GATE_VIEW: GateView = "model_only"
Metric = Literal["caught", "false_positives"]
ScenarioName = Literal[
    "strict",
    "all_undecided_credited",
    "only_baseline_credited",
    "only_candidate_credited",
]
# Whether a scenario credits the undecided matches of the baseline runs, and of the candidate runs: credit to the two sides moves the candidate's change in opposite directions, so only_baseline_credited is the least favourable count for the candidate and only_candidate_credited the most. The scenarios are shown beside the verdict; none of them decides it.
SCENARIO_CREDIT: dict[ScenarioName, tuple[bool, bool]] = {
    "strict": (False, False),
    "all_undecided_credited": (True, True),
    "only_baseline_credited": (True, False),
    "only_candidate_credited": (False, True),
}
SCENARIO_LABELS: dict[ScenarioName, str] = {
    "strict": "strict",
    "all_undecided_credited": "every undecided match credited",
    "only_baseline_credited": "only the current version's undecided matches credited",
    "only_candidate_credited": "only the candidate's undecided matches credited",
}
EXPERIMENTAL_NOTICE = (
    "Experimental. Do not use this verdict for a formal evaluation until an A/A test "
    "on the frozen dataset has been run and the team has confirmed the thresholds."
)


class ScoredCase(BaseModel):
    """One case of a run as the gate reads it: a row of cases.json, or of views.json in one view."""

    sample_id: str
    pull_request_number: int
    base_commit_sha: str
    head_commit_sha: str
    split: Split
    # excluded: the view left the case out, so the run did not complete it there.
    execution: Literal["complete", "incomplete", "excluded"]
    labeled: list[str]
    matched: list[str]
    extra_count: int
    undecided_count: int
    matched_if_credited_count: int
    extra_if_credited_count: int
    findings_sha256: str | None
    excluded_reason: str = ""
    # The findings that still wait for a person, as views counts them in model_only; None in a rescored run's cases.json, which records only the undecided matches.
    pending_adjudication_count: int | None = None
    # Of those, the questions about findings model_only leaves out (LEFT_OUT_KINDS).
    left_out_pending_count: int = 0
    # Whether answers to such questions could make rescore ask about a finding model_only scores in this run; None where views did not say.
    left_out_reaches_view: bool | None = None
    # The ids of the findings model_only leaves out, and of those it scores: a decision belongs to a finding id, so an id left out in one run and scored in another shares its decisions.
    left_out_ids: list[str] = Field(default_factory=list)
    scored_ids: list[str] = Field(default_factory=list)

    @property
    def pending_count(self) -> int:
        """The findings of the case that still wait for a person, never fewer than its undecided matches."""
        return max(self.undecided_count, self.pending_adjudication_count or 0)

    @property
    def own_pending_count(self) -> int:
        """The findings that wait whatever the other runs say: all but the questions about findings the view leaves out."""
        return max(
            self.undecided_count,
            (self.pending_adjudication_count or 0) - self.left_out_pending_count,
        )


class DatasetRecord(BaseModel):
    version: str
    cases_sha256: str
    # Not recorded by runs scored before the labels had a fingerprint of their own.
    labels_sha256: str | None = None


class RunConfiguration(BaseModel):
    """What a run's baseline.json, or the run_configuration of its views.json, says produced it."""

    prompt_versions: list[str]
    policy_versions: list[str]
    model_config_sha256: str
    reviewer_commit_sha: str | None
    matching: str
    dataset: DatasetRecord
    scoring_protocol: str | None = None
    # None: scored without match decisions, or without confirmed duplicate groups.
    match_decisions_sha256: str | None = None
    duplicate_groups_sha256: str | None = None


@dataclass(frozen=True, kw_only=True)
class ScoredRun:
    name: str
    view: GateView
    configuration: RunConfiguration
    cases: dict[str, ScoredCase]


class MetricChange(BaseModel):
    """Counts per run on the paired cases, and the change the noise allows."""

    baseline_counts: list[int]
    candidate_counts: list[int]
    change: float
    noise: float


class GateScenario(BaseModel):
    """One way of counting the undecided matches, and what keeps it from passing."""

    caught_defects: MetricChange
    false_positives: MetricChange
    recall_gain: float
    false_positive_rise_per_case: float
    noise_failures: list[str]
    limit_failures: list[str]
    passed: bool


class GateConfig(BaseModel):
    """What the team asks of a candidate; every threshold is unset until the team sets it.

    dry_run reports a verdict and never fails a job. enforce is refused until
    minimum_recall_gain, maximum_false_positive_rise_per_case and
    minimum_paired_coverage are all set, thresholds_confirmed_by and
    thresholds_confirmed_on name who confirmed them (after an independent
    judge check and an A/A test on the frozen dataset), required_view is
    model_only, and required_cases_sha256, required_split and
    required_scoring_protocol name the cases, the split and the protocol,
    the last one exactly as lines-v1 or evidence-v2 in any mode, and
    required_match_decisions_sha256 and required_duplicate_groups_sha256
    name the decisions and the confirmed groups the runs were scored with,
    each as its fingerprint or as none for runs scored without any.
    The values themselves are the team's to choose: a limit so loose that it
    never fails switches its test off, and nothing here caps it.
    """

    # Written by hand: a misspelled threshold must fail, not silently stay unset.
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["eval-gate-config/1"] = GATE_CONFIG_SCHEMA
    mode: GateMode = "dry_run"
    thresholds_confirmed_by: str = ""
    thresholds_confirmed_on: str = ""
    # Every number must be a finite number: a NaN or infinite one would switch its test off, and true, false or a quoted number is refused rather than read as 1, 0 or that number.
    noise_multiplier: float = Field(
        default=DEFAULT_NOISE_MULTIPLIER, gt=0, allow_inf_nan=False, strict=True
    )
    # Fixed limits on top of the noise test, in rates: recall points and false positives per case.
    minimum_recall_gain: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False, strict=True
    )
    maximum_false_positive_rise_per_case: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=True
    )
    # The share of the dataset's cases in the split that every run must complete;
    # measured against the cases given with --cases, never only those the runs list.
    minimum_paired_coverage: float | None = Field(
        default=None, gt=0, le=1, allow_inf_nan=False, strict=True
    )
    required_dataset_version: str | None = None
    required_cases_sha256: str | None = None
    # A protocol name exactly: one with a stray space or another spelling could never match a run.
    required_scoring_protocol: ScoringProtocol | None = None
    required_view: Literal["legacy", "model_only", "audit_only"] | None = None
    required_split: Split | None = None
    # A fingerprint as the runs record it, or none for runs scored without any: a decision given later changes the result, so a binding verdict names the decisions and groups it rests on.
    required_match_decisions_sha256: str | None = Field(
        default=None, pattern=r"^(none|[0-9a-f]{64})$"
    )
    required_duplicate_groups_sha256: str | None = Field(
        default=None, pattern=r"^(none|[0-9a-f]{64})$"
    )

    @model_serializer(mode="wrap")
    def omit_unset_pins(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """A configuration that pins no split, decisions or groups serializes as it did before they could be pinned."""
        data: dict[str, object] = handler(self)
        for name in (
            "required_split",
            "required_match_decisions_sha256",
            "required_duplicate_groups_sha256",
        ):
            if data.get(name) is None:
                data.pop(name, None)
            else:
                pass
        return data

    @field_validator("thresholds_confirmed_by")
    @classmethod
    def check_confirmed_by(cls, value: str) -> str:
        # Blank stays unset, which enforce refuses; a name has at least one letter or digit.
        if value.strip() and not any(character.isalnum() for character in value):
            raise ValueError(
                "name who confirmed the thresholds, with at least one letter or digit"
            )
        else:
            return value

    @field_validator("thresholds_confirmed_on")
    @classmethod
    def check_confirmed_on(cls, value: str) -> str:
        # Blank stays unset, which enforce refuses; otherwise a real calendar date, YYYY-MM-DD.
        if not value.strip():
            return value
        elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
            raise ValueError("give the date as YYYY-MM-DD")
        else:
            try:
                date.fromisoformat(value)
            except ValueError as error:
                raise ValueError(f"{value} is not a calendar date") from error
            return value

    @model_validator(mode="after")
    def check_enforcement(self) -> GateConfig:
        # A binding verdict must never rest on the noise test alone, on unmeasured coverage, on another view than the formal one, or on cases, a split or a protocol nobody pinned.
        missing = [
            name
            for name, value in (
                ("thresholds_confirmed_by", self.thresholds_confirmed_by.strip()),
                ("thresholds_confirmed_on", self.thresholds_confirmed_on.strip()),
                ("minimum_recall_gain", self.minimum_recall_gain),
                (
                    "maximum_false_positive_rise_per_case",
                    self.maximum_false_positive_rise_per_case,
                ),
                ("minimum_paired_coverage", self.minimum_paired_coverage),
                (
                    "required_view model_only",
                    self.required_view if self.required_view == "model_only" else None,
                ),
                ("required_cases_sha256", (self.required_cases_sha256 or "").strip()),
                ("required_split", self.required_split),
                ("required_scoring_protocol", self.required_scoring_protocol),
                (
                    "required_match_decisions_sha256",
                    self.required_match_decisions_sha256,
                ),
                (
                    "required_duplicate_groups_sha256",
                    self.required_duplicate_groups_sha256,
                ),
            )
            if value is None or value == ""
        ]
        if self.mode == "enforce" and missing:
            raise ValueError(
                f"enforce needs {', '.join(missing)}; until the team sets and confirms "
                "every fixed threshold and pins the formal view, the cases, the split, "
                "the scoring protocol, the match decisions and the duplicate groups, "
                "the gate runs as dry_run"
            )
        else:
            return self


def refuse_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """One object of a configuration file; a key given twice would silently keep only its last value."""
    repeated = sorted(
        key for key, count in Counter(key for key, _ in pairs).items() if count > 1
    )
    if repeated:
        raise ValueError(
            f"the configuration gives {', '.join(repeated)} more than once; give each "
            "setting once"
        )
    else:
        return dict(pairs)


def load_gate_config(text: str) -> GateConfig:
    """An eval-gate-config/1 file's text, with every object's keys checked before any setting is read."""
    return GateConfig.model_validate(
        json.loads(text, object_pairs_hook=refuse_repeated_keys)
    )


class ExclusionSensitivity(BaseModel):
    """How far the dataset's cases left out of the pairing could move the change in caught defects.

    Each labeled defect on a case left out could have been caught by every candidate run and by no baseline run, or the reverse, so the change on the whole split lies within caught_change_range.
    """

    split_labeled_defect_count: int
    left_out_labeled_defect_count: int
    caught_change_range: tuple[float, float]


class GateReport(BaseModel):
    verdict: GateVerdict
    reasons: list[str]
    notes: list[str]
    split: Split
    dataset_version: str
    noise_multiplier: float
    baseline_runs: list[str]
    candidate_runs: list[str]
    paired_case_count: int
    paired_pull_request_count: int
    labeled_defect_count: int
    undecided_count: int
    # Findings on the paired cases that still wait for a person, summed over the baseline runs and over the candidate runs: a finding waiting in several runs counts once in each. Any one leaves the result to a person.
    pending_adjudication: dict[Literal["baseline", "candidate"], int]
    caught_defects: MetricChange
    false_positives: MetricChange
    excluded_cases: list[str]
    smallest_passing_gain_by_run_count: dict[int, float]
    schema_version: Literal["eval-gate/1"] = GATE_SCHEMA
    mode: GateMode = "dry_run"
    # True only when the team confirmed the thresholds and the mode is enforce.
    binding: bool = False
    evaluation_view: GateView = "legacy"
    scoring_protocol: str | None = None
    # Paired cases over the dataset's cases in the split; not computable without the dataset.
    paired_coverage: float | Literal["not_computable"] | None = None
    dataset_split_case_count: int | None = None
    config: dict[str, object] = Field(default_factory=dict)
    # The counts under every way of counting the undecided matches (SCENARIO_CREDIT): what each bound gives, not the verdict.
    scenarios: dict[ScenarioName, GateScenario] = Field(default_factory=dict)
    # Per run, the cases of the split its view excluded, with the reason.
    excluded_by_view: dict[str, dict[str, str]] = Field(default_factory=dict)
    # The inputs every run was checked to share before any verdict.
    fingerprints: dict[str, str | None] = Field(default_factory=dict)
    # model_only with the dataset given only; other reports serialize as before.
    exclusion_sensitivity: ExclusionSensitivity | None = None

    @model_serializer(mode="wrap")
    def omit_unset_sensitivity(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Reports without the diagnostic serialize as they did before."""
        data: dict[str, object] = handler(self)
        if data.get("exclusion_sensitivity") is None:
            data.pop("exclusion_sensitivity", None)
        else:
            pass
        return data


def scored_run(
    directory: Path,
    view: GateView,
    configuration: RunConfiguration,
    rows: list[ScoredCase],
) -> ScoredRun:
    repeated = [
        sample_id
        for sample_id, count in Counter(row.sample_id for row in rows).items()
        if count > 1
    ]
    if repeated:
        raise ValueError(f"{directory}: repeated cases {sorted(repeated)}")
    else:
        return ScoredRun(
            name=directory.name,
            view=view,
            configuration=configuration,
            cases={row.sample_id: row for row in rows},
        )


def load_scored_run(directory: Path) -> ScoredRun:
    """A rescored run's cases.json, which scores every finding of a report: the legacy view."""
    try:
        configuration = RunConfiguration.model_validate_json(
            (directory / "baseline.json").read_text(encoding="utf-8")
        )
        rows = TypeAdapter(list[ScoredCase]).validate_json(
            (directory / "cases.json").read_text(encoding="utf-8")
        )
    except ValidationError as error:
        raise ValueError(
            f"{directory}: not a run this gate can read; rescore it with the current "
            f"tool first ({error.error_count()} fields missing or invalid)"
        ) from error
    return scored_run(directory, "legacy", configuration, rows)


def load_view_run(directory: Path) -> ScoredRun:
    """A run as views scored it, in the model_only view: what the formal gate reads.

    A case the view excludes counts as a case the run did not complete; its row carries no counts.
    """
    if not (directory / "views.json").exists():
        raise ValueError(
            f"{directory}: no views.json; give the output directory of views for this "
            "run, or --view legacy for a rescored run"
        )
    else:
        views: object = json.loads(
            (directory / "views.json").read_text(encoding="utf-8")
        )
    if (
        not isinstance(views, dict)
        or views.get("schema_version") != VIEWS_SCHEMA
        or not views.get("run_configuration")
        or not isinstance(views.get("cases"), list)
    ):
        raise ValueError(
            f"{directory}: not a views output this gate can read; run views with the "
            "current tool first"
        )
    else:
        rows: list[dict[str, object]] = []
    try:
        for row in views["cases"]:
            scored = row["views"]["model_only"]
            identity = {
                name: row[name]
                for name in (
                    "sample_id",
                    "pull_request_number",
                    "base_commit_sha",
                    "head_commit_sha",
                    "split",
                    "labeled",
                )
            }
            if "excluded" in scored:
                state: dict[str, object] = {
                    "execution": "excluded",
                    "excluded_reason": scored["excluded"],
                }
            elif scored.get("incomplete"):
                state = {"execution": "incomplete"}
            else:
                state = {
                    "execution": "complete",
                    "matched": scored["matched"],
                    "extra_count": len(scored["false_positive_ids"]),
                    "undecided_count": len(scored["undecided_ids"]),
                    "matched_if_credited_count": scored["matched_if_credited_count"],
                    "extra_if_credited_count": scored["extra_if_credited_count"],
                    "findings_sha256": scored["findings_sha256"],
                    # views leaves the record out of a case with nothing waiting.
                    "pending_adjudication_count": (
                        sum(scored["pending_adjudication"].values())
                        if "pending_adjudication" in scored
                        else None
                    ),
                    "left_out_pending_count": sum(
                        scored.get("pending_adjudication", {}).get(kind, 0)
                        for kind in LEFT_OUT_KINDS
                    ),
                    "left_out_reaches_view": scored.get("left_out_reaches_view"),
                    "left_out_ids": [
                        *scored.get("out_of_scope", []),
                        *scored.get("pending_scope", []),
                    ],
                    "scored_ids": [
                        str(finding["finding_id"])
                        for finding in row.get("findings", [])
                        if finding["finding_id"]
                        not in {
                            *scored.get("out_of_scope", []),
                            *scored.get("pending_scope", []),
                        }
                    ],
                }
            # A case the view did not score has no counts; the gate never reads them.
            rows.append(
                {
                    "matched": [],
                    "extra_count": 0,
                    "undecided_count": 0,
                    "matched_if_credited_count": 0,
                    "extra_if_credited_count": 0,
                    "findings_sha256": None,
                    **identity,
                    **state,
                }
            )
        configuration = RunConfiguration.model_validate(views["run_configuration"])
        cases = TypeAdapter(list[ScoredCase]).validate_python(rows)
    except (AttributeError, KeyError, TypeError, ValidationError) as error:
        raise ValueError(
            f"{directory}: not a views output this gate can read; run views with the "
            f"current tool first ({error!r})"
        ) from error
    return scored_run(directory, "model_only", configuration, cases)


def check_comparable(baseline: list[ScoredRun], candidate: list[ScoredRun]) -> None:
    """Refuse runs whose counts cannot be compared, instead of reporting a number."""
    runs = [*baseline, *candidate]
    views = {run.view for run in runs}
    protocols = {run.configuration.scoring_protocol for run in runs}
    versions = {run.configuration.dataset.version for run in runs}
    if len(baseline) < 2:
        raise ValueError("the noise needs at least two runs of the current version")
    elif not candidate:
        raise ValueError("no candidate run")
    elif len(views) > 1:
        raise ValueError(
            f"the runs were read in different views: {sorted(views)}; give every run "
            "in one view"
        )
    elif len({run.configuration.dataset.cases_sha256 for run in runs}) > 1:
        raise ValueError("the runs were scored on different cases or labels")
    elif len({run.configuration.dataset.labels_sha256 for run in runs}) > 1:
        raise ValueError(
            "the runs were scored on different labels, or some record no fingerprint "
            "of their labels; score every run on the same cases with the current tool"
        )
    elif len(versions) > 1:
        # Same cases, another version name: some runs were scored without the manifest beside the cases.
        raise ValueError(
            f"the runs record different versions of the same cases: {sorted(versions)}; "
            "score every run on one copy of the cases with its manifest beside it"
        )
    elif len(protocols) > 1:
        raise ValueError(f"the runs were scored with different protocols: {protocols}")
    elif len({run.configuration.matching for run in runs}) > 1:
        raise ValueError("the runs were scored with different matching rules")
    elif len({run.configuration.match_decisions_sha256 for run in runs}) > 1:
        # One decision file may cover the findings of several runs: what must be the same is the input.
        raise ValueError(
            "the runs were scored with different match decisions, or with decisions "
            "given to some runs only; score every run with the same --match-decisions "
            "files"
        )
    elif len({run.configuration.duplicate_groups_sha256 for run in runs}) > 1:
        raise ValueError(
            "the runs merged different confirmed duplicate groups, or groups given to "
            "some runs only; score every run with the same --duplicates file"
        )
    else:
        pass
    for role, group in (("baseline", baseline), ("candidate", candidate)):
        versions = {
            json.dumps(
                [
                    run.configuration.prompt_versions,
                    run.configuration.policy_versions,
                    run.configuration.model_config_sha256,
                ]
            )
            for run in group
        }
        if len(versions) > 1:
            raise ValueError(
                f"the {role} runs are not repeats: their prompt, policy or model "
                "settings differ"
            )
        else:
            pass
    for first, second in combinations(runs, 2):
        check_independent_repeats(first, second)


def check_independent_repeats(first: ScoredRun, second: ScoredRun) -> None:
    """Two runs must pin the same cases and must not be copies of one another."""
    shared = sorted(first.cases.keys() & second.cases.keys())
    with_findings_count = 0
    identical_count = 0
    for sample_id in shared:
        one, other = first.cases[sample_id], second.cases[sample_id]
        # A case is its sample id at one head: the same id at another head is another case, never paired.
        if (
            one.base_commit_sha,
            one.head_commit_sha,
            one.labeled,
            one.pull_request_number,
            one.split,
        ) != (
            other.base_commit_sha,
            other.head_commit_sha,
            other.labeled,
            other.pull_request_number,
            other.split,
        ):
            raise ValueError(
                f"{sample_id}: {first.name} and {second.name} pin different commits "
                "or labels, or put the case in another pull request or split"
            )
        elif one.findings_sha256 is None and other.findings_sha256 is None:
            continue
        else:
            with_findings_count += 1
            identical_count += one.findings_sha256 == other.findings_sha256
    # note (onedaydayy): single cases can repeat word for word, but most of a run does only when it was copied or served from a reused ledger, and that would make the noise look like zero.
    if identical_count * 2 > with_findings_count:
        raise ValueError(
            f"{first.name} and {second.name} have the same findings on "
            f"{identical_count} of {with_findings_count} cases, so they are not "
            "independent runs; give every run its own empty --ledger"
        )
    else:
        pass


def counts_by_pull_request(
    cases: list[ScoredCase], metric: Metric, credit_undecided: bool
) -> Counter[int]:
    counts: Counter[int] = Counter()
    for case in cases:
        if metric == "caught" and credit_undecided:
            count = case.matched_if_credited_count
        elif metric == "caught":
            count = len(case.matched)
        elif credit_undecided:
            count = case.extra_if_credited_count
        else:
            count = case.extra_count
        counts[case.pull_request_number] += count
    return counts


def run_variance(counts_per_run: list[Counter[int]]) -> float:
    """The variance of one run's total, from how each pull request moved between runs."""
    pull_request_numbers = {number for counts in counts_per_run for number in counts}
    return sum(
        statistics.variance([counts[number] for counts in counts_per_run])
        for number in pull_request_numbers
    )


def noise_band(
    baseline_variance: float,
    candidate_variance: float,
    baseline_run_count: int,
    candidate_run_count: int,
    noise_multiplier: float,
) -> float:
    """The largest change of the mean count that noise explains, never below one finding."""
    variance = (
        baseline_variance / baseline_run_count
        + candidate_variance / candidate_run_count
    )
    return max(1.0, noise_multiplier * math.sqrt(variance))


def decide_gate(
    baseline: list[ScoredRun],
    candidate: list[ScoredRun],
    split: Split,
    config: GateConfig | None = None,
    split_case_count: int | None = None,
) -> GateReport:
    """The verdict on the cases every run completed, under the configuration's noise multiplier and fixed limits.

    While any of those cases still has a finding that waits for a person, in any run, the result goes to a person: deciding it can move the counts, and with them the noise, beyond any scenario. A question about a finding the view leaves out waits only on a case where some run says answers to such questions could make rescore ask about one of the view's findings, or a run with such a question does not say, or a finding id one run leaves out is one another run scores, since a decision applies in every run that holds the finding id. Elsewhere views found no set of the answers such questions could offer, in any run, that makes rescore ask about one of the view's findings. With nothing waiting, every scenario of SCENARIO_CREDIT counts the same, and the strict one must pass the noise test and the limits. The scenarios are reported either way, as what each way of counting the undecided matches gives. split_case_count is the number of the dataset's cases in the split, the denominator of the coverage; without it the coverage is not measured.
    """
    settings = config if config is not None else GateConfig()
    if settings.minimum_paired_coverage is not None and split_case_count is None:
        raise ValueError(
            "minimum_paired_coverage is measured against the dataset's cases in the "
            "split; give their number"
        )
    else:
        check_comparable(baseline, candidate)
    runs = [*baseline, *candidate]
    in_split = sorted(
        {
            case.sample_id
            for run in runs
            for case in run.cases.values()
            if case.split == split
        }
    )

    def completed_by(group: list[ScoredRun], sample_id: str) -> bool:
        return all(
            sample_id in run.cases and run.cases[sample_id].execution == "complete"
            for run in group
        )

    paired = [i for i in in_split if completed_by(runs, i)]
    excluded = [i for i in in_split if not completed_by(runs, i)]
    lost = [i for i in excluded if completed_by(baseline, i)]
    reference = [baseline[0].cases[sample_id] for sample_id in paired]
    labeled_defect_count = sum(len(case.labeled) for case in reference)
    if labeled_defect_count == 0:
        raise ValueError(f"no labeled defect in the {split} cases every run completed")
    else:
        pass

    def measure(
        metric: Metric, credit_baseline: bool, credit_candidate: bool
    ) -> tuple[MetricChange, dict[int, float]]:
        baseline_counts, candidate_counts = (
            [
                counts_by_pull_request([run.cases[i] for i in paired], metric, credit)
                for run in group
            ]
            for group, credit in (
                (baseline, credit_baseline),
                (candidate, credit_candidate),
            )
        )
        baseline_variance = run_variance(baseline_counts)
        # A single candidate run cannot show its own noise, so it is taken to be as noisy as the current version.
        if len(candidate) > 1:
            candidate_variance = run_variance(candidate_counts)
        else:
            candidate_variance = baseline_variance
        baseline_totals = [counts.total() for counts in baseline_counts]
        candidate_totals = [counts.total() for counts in candidate_counts]
        change = MetricChange(
            baseline_counts=baseline_totals,
            candidate_counts=candidate_totals,
            change=statistics.mean(candidate_totals) - statistics.mean(baseline_totals),
            noise=noise_band(
                baseline_variance,
                candidate_variance,
                len(baseline),
                len(candidate),
                settings.noise_multiplier,
            ),
        )
        noise_by_run_count = {
            count: noise_band(
                baseline_variance,
                candidate_variance,
                count,
                count,
                settings.noise_multiplier,
            )
            for count in PLANNED_RUN_COUNTS
        }
        return change, noise_by_run_count

    def scenario(credit_baseline: bool, credit_candidate: bool) -> GateScenario:
        caught, _ = measure("caught", credit_baseline, credit_candidate)
        false_positives, _ = measure(
            "false_positives", credit_baseline, credit_candidate
        )
        recall_gain = caught.change / labeled_defect_count
        false_positive_rise = false_positives.change / len(paired)
        noise_failures: list[str] = []
        if caught.change < -caught.noise:
            noise_failures.append("Recall fell by more than the noise.")
        elif caught.change <= caught.noise:
            noise_failures.append("Recall did not rise by more than the noise.")
        else:
            pass
        if false_positives.change > false_positives.noise:
            noise_failures.append("False positives rose by more than the noise.")
        else:
            pass
        limit_failures: list[str] = []
        if (
            settings.minimum_recall_gain is not None
            and recall_gain < settings.minimum_recall_gain
        ):
            limit_failures.append(
                f"Recall rose by {recall_gain:+.3f}, less than the required "
                f"{settings.minimum_recall_gain:.3f}."
            )
        else:
            pass
        if (
            settings.maximum_false_positive_rise_per_case is not None
            and false_positive_rise > settings.maximum_false_positive_rise_per_case
        ):
            limit_failures.append(
                f"False positives per case rose by {false_positive_rise:+.3f}, more "
                "than the allowed "
                f"{settings.maximum_false_positive_rise_per_case:.3f}."
            )
        else:
            pass
        return GateScenario(
            caught_defects=caught,
            false_positives=false_positives,
            recall_gain=recall_gain,
            false_positive_rise_per_case=false_positive_rise,
            noise_failures=noise_failures,
            limit_failures=limit_failures,
            passed=not noise_failures and not limit_failures,
        )

    scenarios = {name: scenario(*credit) for name, credit in SCENARIO_CREDIT.items()}
    strict = scenarios["strict"]
    _, smallest_passing_gain = measure("caught", False, False)
    undecided_count = sum(run.cases[i].undecided_count for run in runs for i in paired)
    # A decision applies in every run that holds the finding, so a question about a finding the view leaves out holds the verdict back wherever some run says answers to such questions could reach the view's findings, or did not say.
    reached = {
        i
        for i in paired
        if any(
            run.cases[i].left_out_reaches_view
            or (
                run.cases[i].left_out_pending_count
                and run.cases[i].left_out_reaches_view is None
            )
            for run in runs
        )
        # A finding one run leaves out with the id of a finding another run scores shares its decisions there.
        or {finding_id for run in runs for finding_id in run.cases[i].left_out_ids}
        & {finding_id for run in runs for finding_id in run.cases[i].scored_ids}
    }

    def waiting_in(group: list[ScoredRun]) -> int:
        return sum(
            (
                run.cases[i].pending_count
                if i in reached
                else run.cases[i].own_pending_count
            )
            for run in group
            for i in paired
        )

    pending: dict[Literal["baseline", "candidate"], int] = {
        "baseline": waiting_in(baseline),
        "candidate": waiting_in(candidate),
    }
    waiting = pending["baseline"] + pending["candidate"]
    set_aside = sum(
        run.cases[i].left_out_pending_count
        for run in runs
        for i in paired
        if i not in reached
    )
    if waiting:
        again = (
            f"answer the questions in each run's {MODEL_ONLY_QUESTIONS} and run views "
            "on every run again with the answers"
            if runs[0].view == "model_only"
            else "decide them and rescore every run with the decisions"
        )
        reasons = [
            f"{waiting} findings on the cases every run scored still wait for a "
            f"person, {pending['baseline']} in the current version's runs and "
            f"{pending['candidate']} in the candidate's, so the gate neither passes "
            f"nor fails the candidate; {again}."
        ]
    else:
        # With nothing left to decide every scenario counts the same, so the strict one is the verdict.
        reasons = list(strict.noise_failures)
    if lost:
        reasons.append(
            f"The candidate did not complete {len(lost)} cases that the current "
            f"version completes: {', '.join(lost)}."
        )
    else:
        pass
    # check_comparable refused runs that record different versions, so every run records this one.
    dataset_version = baseline[0].configuration.dataset.version
    if dataset_version == "unversioned" or dataset_version.endswith("+modified"):
        reasons.append(f"The cases are not a frozen version ({dataset_version}).")
    else:
        pass
    coverage: float | None
    if split_case_count is None:
        coverage = None
        incomplete = False
    else:
        coverage = round(len(paired) / split_case_count, 6) if split_case_count else 0.0
        incomplete = (
            settings.minimum_paired_coverage is not None
            and coverage < settings.minimum_paired_coverage
        )
    if incomplete:
        assert settings.minimum_paired_coverage is not None
        reasons.append(
            f"Only {len(paired)} of {split_case_count} cases of the "
            f"dataset's {split} split were completed by every run ({coverage:.0%}); "
            f"the configuration asks for {settings.minimum_paired_coverage:.0%}."
        )
    else:
        pass
    if not waiting:
        reasons.extend(strict.limit_failures)
    else:
        pass
    notes = [
        f"The {role} runs record different reviewer commits; check that only tooling "
        "changed between them."
        for role, group in (("baseline", baseline), ("candidate", candidate))
        if len({run.configuration.reviewer_commit_sha for run in group}) > 1
    ]
    if set_aside:
        notes.append(
            f"{set_aside} questions about findings the {runs[0].view} view leaves out "
            f"still wait in the runs' {MODEL_ONLY_QUESTIONS}, on cases where views "
            "found, in no run, answers a question could offer that make rescore ask "
            "about a finding the view scores, and no run scores a finding another "
            "run leaves out; they do not hold the verdict back. Score every run with "
            "the same views before comparing them."
        )
    else:
        pass
    excluded_by_view: dict[str, dict[str, str]] = {}
    for run in runs:
        by_case = {
            case.sample_id: case.excluded_reason
            for case in run.cases.values()
            if case.split == split and case.execution == "excluded"
        }
        if by_case:
            excluded_by_view[run.name] = by_case
            notes.append(
                f"The {run.view} view excludes {len(by_case)} cases of {run.name}, "
                "which count as cases that run did not complete: "
                + "; ".join(f"{i} ({reason})" for i, reason in sorted(by_case.items()))
                + "."
            )
        else:
            pass
    if incomplete:
        verdict: GateVerdict = "incomplete"
    elif reasons:
        verdict = "needs_human"
    else:
        verdict = "pass"
    configuration = baseline[0].configuration
    return GateReport(
        verdict=verdict,
        reasons=reasons,
        notes=notes,
        split=split,
        dataset_version=dataset_version,
        noise_multiplier=settings.noise_multiplier,
        baseline_runs=[run.name for run in baseline],
        candidate_runs=[run.name for run in candidate],
        paired_case_count=len(paired),
        paired_pull_request_count=len({c.pull_request_number for c in reference}),
        labeled_defect_count=labeled_defect_count,
        undecided_count=undecided_count,
        pending_adjudication=pending,
        caught_defects=strict.caught_defects,
        false_positives=strict.false_positives,
        excluded_cases=excluded,
        smallest_passing_gain_by_run_count=smallest_passing_gain,
        evaluation_view=runs[0].view,
        scoring_protocol=configuration.scoring_protocol,
        paired_coverage=coverage,
        dataset_split_case_count=split_case_count,
        scenarios=scenarios,
        excluded_by_view=excluded_by_view,
        fingerprints={
            "cases_sha256": configuration.dataset.cases_sha256,
            "labels_sha256": configuration.dataset.labels_sha256,
            "match_decisions_sha256": configuration.match_decisions_sha256,
            "duplicate_groups_sha256": configuration.duplicate_groups_sha256,
        },
    )


def metric_row(label: str, metric: MetricChange, denominator: int) -> str:
    baseline_rate = statistics.mean(metric.baseline_counts) / denominator
    candidate_rate = statistics.mean(metric.candidate_counts) / denominator
    return (
        f"| {label} | {', '.join(map(str, metric.baseline_counts))} "
        f"| {', '.join(map(str, metric.candidate_counts))} "
        f"| {baseline_rate:.3f} | {candidate_rate:.3f} "
        f"| {metric.change:+.1f} | {metric.noise:.1f} |"
    )


def render_gate(report: GateReport) -> str:
    if report.verdict == "incomplete":
        verdict = "**Incomplete.** " + " ".join(report.reasons)
    elif report.verdict == "pass" and report.evaluation_view == "model_only":
        verdict = (
            "**Pass.** Nothing on the cases every run scored waits for a person, "
            "and recall rose by more than the noise while false positives did not."
        )
    elif report.verdict == "pass":
        # legacy reads only the undecided matches cases.json records, never a stale verdict.
        verdict = (
            "**Pass.** No undecided match is left on the cases every run scored, and "
            "recall rose by more than the noise while false positives did not; "
            "legacy does not count the stale verdicts each run's coverage.json lists."
        )
    else:
        verdict = "**Needs a person.** " + " ".join(report.reasons)
    mode = (
        "Binding: the team confirmed these thresholds."
        if report.binding
        else "Dry run: advisory, blocks nothing."
    )
    lines = [
        "# Evaluation gate",
        "",
        EXPERIMENTAL_NOTICE,
        "",
        mode,
        "",
        verdict,
        "",
        f"Dataset `{report.dataset_version}`, split `{report.split}`: "
        f"{report.paired_case_count} cases from {report.paired_pull_request_count} "
        f"pull requests that every run completed, {report.labeled_defect_count} "
        f"labeled defects, {report.undecided_count} undecided matches over all runs; "
        f"{report.pending_adjudication['baseline']} findings still wait for a person "
        f"in the current version's runs and {report.pending_adjudication['candidate']} "
        "in the candidate's; "
        f"view `{report.evaluation_view}`, scoring `{report.scoring_protocol}`. "
        "Current version: "
        + ", ".join(f"`{name}`" for name in report.baseline_runs)
        + ". Candidate: "
        + ", ".join(f"`{name}`" for name in report.candidate_runs)
        + ".",
        "",
        (
            f"Paired coverage: {report.paired_case_count} of "
            f"{report.dataset_split_case_count} cases of the dataset's split "
            f"({report.paired_coverage:.0%})."
            if isinstance(report.paired_coverage, float)
            and report.dataset_split_case_count is not None
            else (
                "Paired coverage: not computable without the dataset's cases (--cases)."
                if report.dataset_split_case_count is None
                else "Paired coverage: not computable: the runs record no fingerprint "
                "of the cases they were scored on."
            )
        ),
        "",
        "| Metric | Current, per run | Candidate, per run | Current rate "
        "| Candidate rate | Change in count | Noise |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        metric_row(
            "Caught defects (recall)",
            report.caught_defects,
            report.labeled_defect_count,
        ),
        metric_row(
            "False positives (per case)",
            report.false_positives,
            report.paired_case_count,
        ),
        "",
        "Each scenario counts the undecided matches one way, to show what that "
        "bound gives; none of them is the verdict. While anything waits for a "
        "person the gate neither passes nor fails, and with nothing waiting they "
        "all count the same.",
        "",
        "| Scenario | Caught, change (noise) | False positives, change (noise) "
        "| Recall gain | False positives per case | Result |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, scenario in report.scenarios.items():
        failures = [*scenario.noise_failures, *scenario.limit_failures]
        lines.append(
            f"| {SCENARIO_LABELS[name]} "
            f"| {scenario.caught_defects.change:+.1f} "
            f"({scenario.caught_defects.noise:.1f}) "
            f"| {scenario.false_positives.change:+.1f} "
            f"({scenario.false_positives.noise:.1f}) "
            f"| {scenario.recall_gain:+.3f} | {scenario.false_positive_rise_per_case:+.3f} "
            f"| {'passes' if scenario.passed else ' '.join(failures)} |"
        )
    lines.extend(
        [
            "",
            f"Noise is {report.noise_multiplier} standard deviations of the difference "
            "between the two means, measured by how each pull request's count moved "
            "between repeated runs. It covers the model's randomness on these cases, "
            "not how the reviewer would do on other pull requests.",
            "",
            "| Runs of each version | A passing gain in caught defects | In recall points |",
            "| --- | --- | --- |",
        ]
    )
    for run_count, gain in report.smallest_passing_gain_by_run_count.items():
        points = 100 * gain / report.labeled_defect_count
        lines.append(f"| {run_count} | more than {gain:.1f} | more than {points:.1f} |")
    for note in report.notes:
        lines.extend(["", f"Note: {note}"])
    if report.excluded_cases:
        lines.extend(
            [
                "",
                "Left out because a run did not complete them: "
                + ", ".join(report.excluded_cases)
                + ".",
            ]
        )
    else:
        pass
    lines.append("")
    return "\n".join(lines)


def check_config(config: GateConfig, runs: list[ScoredRun], split: Split) -> None:
    """Refuse runs the configuration does not allow to be compared, or a split it does not allow."""
    protocols = {run.configuration.scoring_protocol for run in runs}
    views = {run.view for run in runs}
    if config.required_view == "audit_only":
        raise ValueError(
            "audit_only is not a gate view: it measures the audit on its own labels, "
            "not a reviewer change"
        )
    elif config.required_view is not None and views != {config.required_view}:
        raise ValueError(
            f"the gate requires the {config.required_view} view, the runs were read "
            f"in {sorted(views)}"
        )
    elif config.required_split is not None and split != config.required_split:
        raise ValueError(
            f"the gate requires the {config.required_split} split, not {split}"
        )
    elif config.required_scoring_protocol is not None and protocols != {
        config.required_scoring_protocol
    }:
        raise ValueError(
            f"the gate requires scoring {config.required_scoring_protocol}, the runs "
            f"used {sorted(str(p) for p in protocols)}"
        )
    elif config.required_dataset_version is not None and any(
        run.configuration.dataset.version != config.required_dataset_version
        for run in runs
    ):
        raise ValueError(f"the gate requires dataset {config.required_dataset_version}")
    elif config.required_cases_sha256 is not None and any(
        run.configuration.dataset.cases_sha256 != config.required_cases_sha256
        for run in runs
    ):
        raise ValueError("the runs were not scored on the required cases and labels")
    elif config.required_match_decisions_sha256 is not None and recorded_inputs(
        runs, "match_decisions_sha256"
    ) != {config.required_match_decisions_sha256}:
        raise ValueError(
            "the gate requires the match decisions "
            f"{config.required_match_decisions_sha256}, the runs were scored with "
            f"{sorted(recorded_inputs(runs, 'match_decisions_sha256'))}; a decision "
            "given since changes the result, so pin the new decisions on purpose"
        )
    elif config.required_duplicate_groups_sha256 is not None and recorded_inputs(
        runs, "duplicate_groups_sha256"
    ) != {config.required_duplicate_groups_sha256}:
        raise ValueError(
            "the gate requires the duplicate groups "
            f"{config.required_duplicate_groups_sha256}, the runs were scored with "
            f"{sorted(recorded_inputs(runs, 'duplicate_groups_sha256'))}"
        )
    else:
        pass


def recorded_inputs(
    runs: list[ScoredRun],
    name: Literal["match_decisions_sha256", "duplicate_groups_sha256"],
) -> set[str]:
    """The fingerprints the runs record for an input, none for a run given none of it."""
    return {getattr(run.configuration, name) or NO_INPUT for run in runs}


def dataset_split_cases(
    dataset: list[ReplayCase], runs: list[ScoredRun], split: Split
) -> list[str]:
    """The dataset's cases in the split, after checking that every run was scored on them."""
    fingerprint = dataset_fingerprint(dataset)
    in_split = {case.sample_id for case in dataset if case.split == split}
    given = {
        case.sample_id: (
            case.pull_request_number,
            case.base_commit_sha,
            case.head_commit_sha,
            case.split,
        )
        for case in dataset
    }
    for run in runs:
        scored_on = run.configuration.dataset.cases_sha256
        if scored_on and scored_on != fingerprint:
            raise ValueError(
                f"{run.name} was scored on dataset {scored_on}, not the cases given "
                f"({fingerprint}); give the cases the runs were scored on"
            )
        else:
            pass
        foreign = sorted(
            sample_id
            for sample_id, case in run.cases.items()
            if case.split == split and sample_id not in in_split
        )
        if foreign:
            raise ValueError(
                f"{run.name} lists {split} cases the given cases do not have: {foreign}"
            )
        else:
            pass
        # A matching fingerprint still leaves the rows themselves to agree with the cases.
        moved = sorted(
            sample_id
            for sample_id, case in run.cases.items()
            if sample_id in given
            and given[sample_id]
            != (
                case.pull_request_number,
                case.base_commit_sha,
                case.head_commit_sha,
                case.split,
            )
        )
        if moved:
            raise ValueError(
                f"{run.name} lists cases at another pull request, commit or split "
                f"than the cases given: {moved}"
            )
        else:
            pass
    return sorted(in_split)


def evaluate_gate(
    config: GateConfig,
    baseline: list[ScoredRun],
    candidate: list[ScoredRun],
    split: Split,
    dataset: list[ReplayCase] | None = None,
) -> GateReport:
    """decide_gate under a configuration, with the coverage measured against the dataset.

    Coverage is the share of the dataset's cases in the split that every run completed. A rescored run leaves cases it could not score out of cases.json, and views.json lists no row for them, so the runs alone would overstate it. Without the dataset, or with runs that record no fingerprint of the cases they were scored on, it is not computable, and a configured minimum is refused.
    """
    runs = [*baseline, *candidate]
    check_config(config, runs, split)
    unfingerprinted = [
        run.name for run in runs if not run.configuration.dataset.cases_sha256
    ]
    fingerprinted = not unfingerprinted
    if dataset is None and config.minimum_paired_coverage is not None:
        raise ValueError(
            "minimum_paired_coverage is measured against the dataset's cases in the "
            "split; give the cases the runs were scored on (--cases)"
        )
    elif not fingerprinted and config.minimum_paired_coverage is not None:
        raise ValueError(
            "minimum_paired_coverage needs runs that record the fingerprint of the "
            f"cases they were scored on; {', '.join(unfingerprinted)} record none, so "
            "the cases given cannot be shown to be theirs: rescore the runs with "
            "these cases first"
        )
    else:
        split_cases = (
            dataset_split_cases(dataset, runs, split) if dataset is not None else None
        )
    computable = split_cases is not None and fingerprinted
    report = decide_gate(
        baseline,
        candidate,
        split,
        config,
        len(split_cases) if split_cases is not None and computable else None,
    )
    notes = list(report.notes)
    if split_cases is None:
        notes.append(
            "Paired coverage is not computable: the dataset's cases were not given "
            "(--cases), and the cases the runs list leave out those they could not score."
        )
    elif not fingerprinted:
        notes.append(
            "Paired coverage is not computable: the runs record no fingerprint of the "
            "cases they were scored on, so the cases given cannot be shown to be theirs."
        )
    else:
        pass
    sensitivity: ExclusionSensitivity | None = None
    if computable and dataset is not None and report.evaluation_view == "model_only":
        in_split = set(split_cases or [])
        split_defects = sum(len(c.defects) for c in dataset if c.sample_id in in_split)
        left_out = split_defects - report.labeled_defect_count
        change = report.caught_defects.change
        sensitivity = ExclusionSensitivity(
            split_labeled_defect_count=split_defects,
            left_out_labeled_defect_count=left_out,
            caught_change_range=(change - left_out, change + left_out),
        )
        if left_out:
            notes.append(
                f"The cases left out of the pairing hold {left_out} of the "
                f"{split_defects} labeled defects of the dataset's {split} split; "
                "counted, they could move the change in caught defects anywhere "
                f"from {change - left_out:+g} to {change + left_out:+g}."
            )
        else:
            pass
    else:
        pass
    binding = config.mode == "enforce"
    if not binding:
        notes.append(
            "Dry run: this verdict is advisory and does not block anything. The "
            "thresholds wait for an independent judge check, an A/A test and the "
            "team's confirmation."
        )
    else:
        pass
    return report.model_copy(
        update={
            "notes": notes,
            "mode": config.mode,
            "binding": binding,
            "paired_coverage": (
                report.paired_coverage if computable else "not_computable"
            ),
            "dataset_split_case_count": (
                len(split_cases) if split_cases is not None else None
            ),
            "config": config.model_dump(mode="json"),
            "exclusion_sensitivity": sensitivity,
        }
    )
