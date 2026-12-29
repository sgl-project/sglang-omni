# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions derived from https://github.com/step-out/C3 (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/licenses/LICENSE.c3).
"""Phenomenon-level macro aggregation, branch averaging, and Markdown report formatting for C3."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue, TypeAdapter

from benchmarks.dataset.c3 import (
    C3_DATASET_ID,
    C3_DATASET_REVISION,
    C3_LANGUAGES,
    C3_PHENOMENA,
    C3DatasetIdentitySummary,
    C3EvaluationScope,
    C3InstanceRecord,
    C3Language,
    C3Phenomenon,
    C3SubtaskName,
)
from benchmarks.runtime_metrics import collect_benchmark_provenance

C3PhonologicalScopeLabel = Literal[
    "full_with_human_generation",
    "includes_human_generation",
    "understanding_only",
]
C3MacroMetricName = Literal[
    "c3_unverified_dataset_macro_accuracy",
    "c3_paper_full_macro_accuracy",
    "c3_auto_macro_accuracy",
    "c3_subset_macro_accuracy",
]

C3_EXPECTED_FULL_PHENOMENON_COUNTS: dict[C3Language, dict[C3Phenomenon, int]] = {
    "en": {
        "phonological": 29,
        "semantic": 51,
        "omission": 102,
        "coreference": 540,
        "multi-turn": 34,
    },
    "zh": {
        "phonological": 37,
        "semantic": 118,
        "omission": 70,
        "coreference": 60,
        "multi-turn": 38,
    },
}
C3_HUMAN_GENERATION_COUNTS: dict[C3Language, int] = {"en": 12, "zh": 22}


@dataclass(frozen=True, kw_only=True)
class MetricRatioCell:
    numerator: int
    denominator: int
    pending: int
    value: float | None


@dataclass(frozen=True, kw_only=True)
class C3SubtaskMetricSummary:
    instances: int
    pending_instances: int
    mean_accuracy: float | None
    by_judge: dict[str, MetricRatioCell]


@dataclass(frozen=True, kw_only=True)
class C3PhenomenonMetricSummary:
    instances: int
    pending_instances: int
    aggregation: Literal["mean_of_branches", "micro"]
    phonological_scope: C3PhonologicalScopeLabel | None
    mean_accuracy: float | None
    by_judge: dict[str, float | None]


@dataclass(frozen=True, kw_only=True)
class C3LanguageMetricSummary:
    language: C3Language
    scope: C3EvaluationScope
    paper_metric_scope_complete: bool
    dataset_matches_pinned_revision: bool
    excludes_human_phonological_generation: bool
    selected_human_generation_count: int
    excluded_human_generation_count: int | None
    instances: int
    included_phenomena: tuple[C3Phenomenon, ...]
    macro_metric_name: C3MacroMetricName
    mean_macro_accuracy: float | None
    macro_accuracy_by_judge: dict[str, float | None]
    micro_accuracy_by_judge: dict[str, MetricRatioCell]
    phenomena: dict[C3Phenomenon, C3PhenomenonMetricSummary]
    subtasks: dict[C3SubtaskName, C3SubtaskMetricSummary]


LANGUAGE_SUMMARY_ADAPTER: TypeAdapter[C3LanguageMetricSummary] = TypeAdapter(
    C3LanguageMetricSummary
)
DATASET_IDENTITY_ADAPTER: TypeAdapter[C3DatasetIdentitySummary] = TypeAdapter(
    C3DatasetIdentitySummary
)


def score_c3_language_instances(
    language: C3Language,
    instances: list[C3InstanceRecord],
    verdicts_by_judge: dict[str, dict[str, bool]],
    judge_names: tuple[str, ...],
    *,
    scope: C3EvaluationScope,
    dataset_matches_pinned_revision: bool = True,
) -> C3LanguageMetricSummary:
    """Score one language split under C3 phenomenon-macro and multi-judge rules while keeping missing verdicts pending."""
    language_instances = [
        instance for instance in instances if instance.language == language
    ]
    if not language_instances:
        raise ValueError(f"No C3 instances provided for language={language}")
    else:
        pass

    instances_by_subtask: dict[C3SubtaskName, list[C3InstanceRecord]] = {}
    instances_by_phenomenon: dict[C3Phenomenon, list[C3InstanceRecord]] = {}
    for instance in language_instances:
        instances_by_subtask.setdefault(instance.subtask, []).append(instance)
        instances_by_phenomenon.setdefault(instance.phenomenon, []).append(instance)

    if scope in ("auto", "single_turn", "full"):
        expected_counts = dict(C3_EXPECTED_FULL_PHENOMENON_COUNTS[language])
        if scope != "full":
            expected_counts["phonological"] -= C3_HUMAN_GENERATION_COUNTS[language]
        else:
            pass
        if scope == "single_turn":
            expected_counts.pop("multi-turn", None)
        else:
            pass
        observed_counts = {
            phenomenon: len(subtask_instances)
            for phenomenon, subtask_instances in instances_by_phenomenon.items()
        }
        if observed_counts != expected_counts:
            raise ValueError(
                f"C3 {language} {scope} phenomenon counts {observed_counts} "
                f"do not match expected {expected_counts}; use scope='subset' for partial runs"
            )
        else:
            pass
    else:
        pass

    subtask_scores: dict[C3SubtaskName, C3SubtaskMetricSummary] = {}
    for subtask_name in sorted(instances_by_subtask):
        subtask_instances = instances_by_subtask[subtask_name]
        per_judge_subtask: dict[str, MetricRatioCell] = {}
        judge_accuracies: list[float] = []
        any_judge_pending = False
        pending_instance_ids: set[str] = set()
        for judge_name in judge_names:
            judge_verdicts = verdicts_by_judge.get(judge_name, {})
            resolved_verdicts = [
                judge_verdicts[instance.instance_id]
                for instance in subtask_instances
                if instance.instance_id in judge_verdicts
            ]
            for instance in subtask_instances:
                if instance.instance_id not in judge_verdicts:
                    pending_instance_ids.add(instance.instance_id)
                else:
                    pass
            pending_count = len(subtask_instances) - len(resolved_verdicts)
            correct_count = sum(1 for verdict in resolved_verdicts if verdict)
            accuracy_value = (
                correct_count / len(subtask_instances)
                if pending_count == 0 and len(subtask_instances) > 0
                else None
            )
            if accuracy_value is None:
                any_judge_pending = True
            else:
                judge_accuracies.append(accuracy_value)
            per_judge_subtask[judge_name] = MetricRatioCell(
                numerator=correct_count,
                denominator=len(subtask_instances),
                pending=pending_count,
                value=accuracy_value,
            )
        if not judge_names:
            pending_instance_ids.update(
                instance.instance_id for instance in subtask_instances
            )
            any_judge_pending = True
        else:
            pass
        subtask_scores[subtask_name] = C3SubtaskMetricSummary(
            instances=len(subtask_instances),
            pending_instances=len(pending_instance_ids),
            mean_accuracy=(
                sum(judge_accuracies) / len(judge_accuracies)
                if not any_judge_pending and judge_accuracies
                else None
            ),
            by_judge=per_judge_subtask,
        )

    phenomenon_scores: dict[C3Phenomenon, C3PhenomenonMetricSummary] = {}
    per_judge_phenomenon_values: dict[str, list[float]] = {
        judge_name: [] for judge_name in judge_names
    }
    per_judge_complete: dict[str, bool] = {
        judge_name: True for judge_name in judge_names
    }
    present_phenomena = tuple(
        phenomenon
        for phenomenon in C3_PHENOMENA
        if phenomenon in instances_by_phenomenon
    )
    has_human_generation_items = any(
        instance.requires_human_audio_annotation for instance in language_instances
    )
    for phenomenon in present_phenomena:
        phenomenon_instances = instances_by_phenomenon[phenomenon]
        is_branched = phenomenon in ("omission", "coreference")
        per_judge_phenomenon: dict[str, float | None] = {}
        phenomenon_judge_means: list[float] = []
        phenomenon_pending_ids: set[str] = set()
        for judge_name in judge_names:
            judge_verdicts = verdicts_by_judge.get(judge_name, {})
            missing_ids = [
                instance.instance_id
                for instance in phenomenon_instances
                if instance.instance_id not in judge_verdicts
            ]
            phenomenon_pending_ids.update(missing_ids)
            if missing_ids:
                per_judge_complete[judge_name] = False
                per_judge_phenomenon[judge_name] = None
            elif is_branched:
                branch_subtasks = sorted(
                    {instance.subtask for instance in phenomenon_instances}
                )
                branch_accuracies = [
                    sum(
                        1
                        for instance in instances_by_subtask[branch_name]
                        if judge_verdicts[instance.instance_id]
                    )
                    / len(instances_by_subtask[branch_name])
                    for branch_name in branch_subtasks
                ]
                phenomenon_accuracy = sum(branch_accuracies) / len(branch_accuracies)
                per_judge_phenomenon[judge_name] = phenomenon_accuracy
                per_judge_phenomenon_values[judge_name].append(phenomenon_accuracy)
                phenomenon_judge_means.append(phenomenon_accuracy)
            else:
                phenomenon_accuracy = sum(
                    1
                    for instance in phenomenon_instances
                    if judge_verdicts[instance.instance_id]
                ) / len(phenomenon_instances)
                per_judge_phenomenon[judge_name] = phenomenon_accuracy
                per_judge_phenomenon_values[judge_name].append(phenomenon_accuracy)
                phenomenon_judge_means.append(phenomenon_accuracy)
        if not judge_names:
            phenomenon_pending_ids.update(
                instance.instance_id for instance in phenomenon_instances
            )
        else:
            pass

        phonological_scope_label: C3PhonologicalScopeLabel | None = (
            (
                "full_with_human_generation"
                if scope == "full"
                else (
                    "includes_human_generation"
                    if has_human_generation_items
                    else "understanding_only"
                )
            )
            if phenomenon == "phonological"
            else None
        )
        phenomenon_scores[phenomenon] = C3PhenomenonMetricSummary(
            instances=len(phenomenon_instances),
            pending_instances=len(phenomenon_pending_ids),
            aggregation=("mean_of_branches" if is_branched else "micro"),
            phonological_scope=phonological_scope_label,
            mean_accuracy=(
                sum(phenomenon_judge_means) / len(phenomenon_judge_means)
                if len(phenomenon_judge_means) == len(judge_names) and judge_names
                else None
            ),
            by_judge=per_judge_phenomenon,
        )

    all_five_present = len(present_phenomena) == len(C3_PHENOMENA)
    macro_by_judge: dict[str, float | None] = {}
    valid_judge_macros: list[float] = []
    for judge_name in judge_names:
        if (
            all_five_present
            and per_judge_complete[judge_name]
            and len(per_judge_phenomenon_values[judge_name]) == len(C3_PHENOMENA)
        ):
            judge_macro_accuracy = sum(per_judge_phenomenon_values[judge_name]) / len(
                C3_PHENOMENA
            )
            macro_by_judge[judge_name] = judge_macro_accuracy
            valid_judge_macros.append(judge_macro_accuracy)
        else:
            macro_by_judge[judge_name] = None

    mean_macro_accuracy = (
        sum(valid_judge_macros) / len(valid_judge_macros)
        if len(valid_judge_macros) == len(judge_names) and judge_names
        else None
    )
    micro_by_judge: dict[str, MetricRatioCell] = {}
    for judge_name in judge_names:
        judge_verdicts = verdicts_by_judge.get(judge_name, {})
        resolved_flags = [
            judge_verdicts[instance.instance_id]
            for instance in language_instances
            if instance.instance_id in judge_verdicts
        ]
        pending_count = len(language_instances) - len(resolved_flags)
        correct_count = sum(1 for flag in resolved_flags if flag)
        micro_by_judge[judge_name] = MetricRatioCell(
            numerator=correct_count,
            denominator=len(language_instances),
            pending=pending_count,
            value=(
                correct_count / len(language_instances) if pending_count == 0 else None
            ),
        )

    if not dataset_matches_pinned_revision:
        macro_metric_name: C3MacroMetricName = "c3_unverified_dataset_macro_accuracy"
    elif scope == "full":
        macro_metric_name = "c3_paper_full_macro_accuracy"
    elif scope == "auto":
        macro_metric_name = "c3_auto_macro_accuracy"
    else:
        macro_metric_name = "c3_subset_macro_accuracy"

    selected_human_count = sum(
        1 for instance in language_instances if instance.requires_human_audio_annotation
    )
    return C3LanguageMetricSummary(
        language=language,
        scope=scope,
        paper_metric_scope_complete=(
            scope == "full" and dataset_matches_pinned_revision
        ),
        dataset_matches_pinned_revision=dataset_matches_pinned_revision,
        excludes_human_phonological_generation=(selected_human_count == 0),
        selected_human_generation_count=selected_human_count,
        excluded_human_generation_count=(
            C3_HUMAN_GENERATION_COUNTS[language] - selected_human_count
            if scope in ("auto", "single_turn", "full")
            else None
        ),
        instances=len(language_instances),
        included_phenomena=present_phenomena,
        macro_metric_name=macro_metric_name,
        mean_macro_accuracy=mean_macro_accuracy,
        macro_accuracy_by_judge=macro_by_judge,
        micro_accuracy_by_judge=micro_by_judge,
        phenomena=phenomenon_scores,
        subtasks=subtask_scores,
    )


def format_percent(accuracy: float | None) -> str:
    if accuracy is not None:
        return f"{accuracy * 100.0:.2f}%"
    else:
        return "n/a"


def build_c3_evaluation_summary_and_report(
    *,
    model_id: str,
    model_revision: str | None,
    launch_command: str | None,
    server_config: dict[str, JsonValue],
    effective_scope: C3EvaluationScope,
    dataset_identity: C3DatasetIdentitySummary,
    selected_instances_sha256: str,
    selected_instances_count: int,
    completed_instances_count: int,
    truncated_instances_count: int,
    empty_model_instances_count: int,
    failed_instances: dict[str, str],
    automated_instances_present: bool,
    judge_names: tuple[str, ...],
    required_automated_judgments: int,
    resolved_automated_judgments: int,
    unparseable_judgments_by_judge: dict[str, int],
    failed_judgments_by_judge: dict[str, dict[str, str]],
    required_human_annotations: int,
    manual_annotations: dict[str, dict[str, JsonValue]],
    language_results: dict[C3Language, C3LanguageMetricSummary],
) -> tuple[dict[str, JsonValue], str]:
    dataset_matches_pinned = dataset_identity.dataset_matches_expected_revision
    total_unparseable_judgments = sum(unparseable_judgments_by_judge.values())
    total_failed_judgments = sum(
        len(failure_reasons_by_instance)
        for failure_reasons_by_instance in failed_judgments_by_judge.values()
    )
    resolved_human_annotations = len(manual_annotations)
    is_complete = (
        completed_instances_count == selected_instances_count
        and not failed_instances
        and resolved_automated_judgments == required_automated_judgments
        and total_failed_judgments == 0
        and resolved_human_annotations == required_human_annotations
    )

    provenance = collect_benchmark_provenance(
        model_id=model_id,
        model_revision=model_revision,
        dataset_id=C3_DATASET_ID,
        dataset_revision=C3_DATASET_REVISION if dataset_matches_pinned else None,
        launch_command=launch_command,
        evaluation_input_sha256=selected_instances_sha256,
        server_config=server_config,
    )
    scoring_attempt_id = uuid.uuid4().hex
    effective_judge_names = judge_names if automated_instances_present else ()
    failed_instances_count = len(failed_instances)
    missing_instances = max(
        0,
        selected_instances_count - completed_instances_count - failed_instances_count,
    )
    missing_judgments = max(
        0,
        required_automated_judgments
        - resolved_automated_judgments
        - total_failed_judgments,
    )
    missing_human_annotations = max(
        0, required_human_annotations - resolved_human_annotations
    )
    heading_suffix = "" if is_complete else " [PARTIAL / INCOMPLETE]"
    selected_languages_label = ", ".join(
        language_code
        for language_code in C3_LANGUAGES
        if language_code in language_results
    )

    if effective_scope == "full":
        scope_banner = (
            f"**Paper Full Scope (`scope=full`, languages: `{selected_languages_label}`)**: "
            f"Evaluates `{selected_instances_count}` selected instances including `{required_human_annotations}` "
            f"human-scored phonological generation items (`{resolved_human_annotations}/{required_human_annotations}` "
            "human-verified labels resolved)."
        )
    elif effective_scope == "auto":
        scope_banner = (
            f"**Automated Subset (`C3-Auto`, `scope=auto`, languages: `{selected_languages_label}`)**: "
            f"Evaluates `{selected_instances_count}` automated understanding and multi-turn instances and excludes "
            "human-listened phonological generation items; `Phonological` below reflects understanding subtasks "
            "only and must not be conflated with the full paper overall."
        )
    else:
        scope_banner = (
            f"**Subset Run (`scope={effective_scope}`, languages: `{selected_languages_label}`)**: "
            f"Evaluates `{selected_instances_count}` selected instances (`{required_human_annotations}` human-scored "
            "generation items selected); five-phenomenon macro accuracy is computed only when all five phenomena "
            "are complete."
        )

    revision_warning_lines = (
        []
        if dataset_matches_pinned
        else [
            "",
            "> **Warning (`unverified_dataset`)**: Local dataset files do not match the pinned Hugging Face "
            "`SHA256SUMS` manifest; official `c3_auto_macro_accuracy` / `c3_paper_full_macro_accuracy` claims are disabled.",
        ]
    )
    judge_label = (
        ", ".join(effective_judge_names)
        if effective_judge_names
        else "none (human-only selection)"
    )
    report_lines: list[str] = [
        f"# C3 Spoken Dialogue Evaluation ({model_id}){heading_suffix}",
        "",
        f"**Scoring attempt ID**: `{scoring_attempt_id}`",
        "",
        f"**Inference coverage**: selected `{selected_instances_count}`; completed `{completed_instances_count}` (length-truncated `{truncated_instances_count}`, empty-text `{empty_model_instances_count}`); missing `{missing_instances}`; failed `{failed_instances_count}`.",
        "",
        f"**LLM judge coverage** (`{judge_label}`): required `{required_automated_judgments}`; resolved `{resolved_automated_judgments}` (unparseable-as-wrong `{total_unparseable_judgments}`); missing/pending `{missing_judgments}`; failed `{total_failed_judgments}`.",
        "",
        f"**Human generation coverage**: required `{required_human_annotations}`; resolved `{resolved_human_annotations}`; missing/pending `{missing_human_annotations}`.",
        "",
        f"> {scope_banner}",
        *revision_warning_lines,
        "",
        "| Language | Instances | Scope | Phonological | Semantic | Omission | Coreference | Multi-turn | Macro Accuracy |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    for language_code in C3_LANGUAGES:
        if language_code not in language_results:
            continue
        else:
            language_summary = language_results[language_code]
            formatted_phenomenon_cells = [
                (
                    format_percent(
                        language_summary.phenomena[phenomenon_name].mean_accuracy
                    )
                    if phenomenon_name in language_summary.phenomena
                    else "n/a"
                )
                for phenomenon_name in C3_PHENOMENA
            ]
            macro_text = format_percent(language_summary.mean_macro_accuracy)
            report_lines.append(
                f"| {language_code} | {language_summary.instances} | {effective_scope} | "
                f"{formatted_phenomenon_cells[0]} | {formatted_phenomenon_cells[1]} | "
                f"{formatted_phenomenon_cells[2]} | {formatted_phenomenon_cells[3]} | "
                f"{formatted_phenomenon_cells[4]} | **{macro_text}** |"
            )

    report_lines.extend(["", "## Subtask Breakdown", ""])
    for language_code in C3_LANGUAGES:
        if language_code not in language_results:
            continue
        else:
            language_summary = language_results[language_code]
            report_lines.extend(
                [
                    f"### Language: `{language_code}`",
                    "",
                    "| Subtask | Instances | Pending Instances | Mean Accuracy |",
                    "|---|---:|---:|---:|",
                ]
            )
            for subtask_name, subtask_summary in language_summary.subtasks.items():
                report_lines.append(
                    f"| `{subtask_name}` | {subtask_summary.instances} | "
                    f"{subtask_summary.pending_instances} | "
                    f"{format_percent(subtask_summary.mean_accuracy)} |"
                )
            report_lines.append("")

    markdown_report = "\n".join(report_lines) + "\n"
    results_markdown_sha256 = hashlib.sha256(
        markdown_report.encode("utf-8")
    ).hexdigest()

    serialized_language_results: dict[str, JsonValue] = {
        language_code: LANGUAGE_SUMMARY_ADAPTER.dump_python(
            language_summary, mode="json"
        )
        for language_code, language_summary in language_results.items()
    }
    evaluation_summary: dict[str, JsonValue] = {
        "status": "complete" if is_complete else "incomplete",
        "scoring_attempt_id": scoring_attempt_id,
        "results_markdown_sha256": results_markdown_sha256,
        "benchmark": "c3_spoken",
        "scope": effective_scope,
        "paper_metric_scope_complete": (
            effective_scope == "full" and dataset_matches_pinned
        ),
        "model": model_id,
        "dataset_identity": DATASET_IDENTITY_ADAPTER.dump_python(
            dataset_identity, mode="json"
        ),
        "selected_instances": selected_instances_count,
        "completed_instances": completed_instances_count,
        "truncated_instances": truncated_instances_count,
        "empty_model_instances": empty_model_instances_count,
        "failed_instances": failed_instances,
        "required_judgments": required_automated_judgments,
        "resolved_judgments": resolved_automated_judgments,
        "unparseable_judgments": total_unparseable_judgments,
        "unparseable_judgments_by_judge": {
            judge_name: unparseable_judgments_by_judge.get(judge_name, 0)
            for judge_name in effective_judge_names
        },
        "failed_judgments": failed_judgments_by_judge,
        "required_human_annotations": required_human_annotations,
        "resolved_human_annotations": resolved_human_annotations,
        "manual_generation_annotations": manual_annotations,
        "judge_names": list(effective_judge_names),
        "results": serialized_language_results,
        "provenance": provenance,
    }
    return evaluation_summary, markdown_report
