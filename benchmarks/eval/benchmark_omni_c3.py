# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions derived from https://github.com/step-out/C3 (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/licenses/LICENSE.c3).
"""CLI entry point for the C3 bilingual spoken-dialogue benchmark on /v1/chat/completions."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from benchmarks.benchmarker.utils import sanitize_launch_command
from benchmarks.dataset.c3 import (
    C3_LANGUAGES,
    C3EvaluationScope,
    C3InstanceRecord,
    C3Language,
    C3LanguageSelection,
    C3OutputModality,
    load_and_verify_c3_snapshot,
    select_c3_subtask_specs,
)
from benchmarks.metrics.c3 import (
    C3LanguageMetricSummary,
    build_c3_evaluation_summary_and_report,
    score_c3_language_instances,
)
from benchmarks.tasks.c3 import (
    C3_JUDGE_DEFAULT_MAX_TOKENS,
    compute_selected_instances_digest,
    judge_c3_predictions_via_http,
    load_cached_predictions,
    load_failure_map,
    load_offline_c3_judge_state,
    run_c3_generate_phase,
    save_or_validate_run_manifest,
    write_bytes_atomic,
    write_json_atomic,
)
from benchmarks.tasks.c3_prompts import load_manual_generation_annotations
from benchmarks.tasks.socialomni_protocol import (
    JudgeSpec,
    load_judge_config,
    validate_endpoint_url,
    validate_judge_credentials,
)
from sglang_omni.utils.logging import configure_dependency_loggers

C3PhaseSelection = Literal["all", "generate", "judge", "score"]


@dataclass(frozen=True, kw_only=True)
class C3EvalConfig:
    dataset_root: Path
    output_dir: Path
    phase: C3PhaseSelection = "all"
    scope: C3EvaluationScope = "auto"
    language: C3LanguageSelection = "all"
    subtasks: tuple[str, ...] | None = None
    mini: bool = False
    max_samples_per_subtask: int | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    model_revision: str | None = None
    launch_command: str | None = None
    modalities: tuple[C3OutputModality, ...] = ("text",)
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 1
    max_concurrency: int = 8
    warmup_requests: int = 1
    request_timeout_seconds: int = 180
    judge_config_path: Path | None = None
    manual_generation_annotations_path: Path | None = None
    export_generation_audio: bool = False
    allow_unverified_dataset: bool = False
    disable_tqdm: bool = False
    trust_env: bool = False

    def __post_init__(self) -> None:
        if type(self.max_concurrency) is not int or self.max_concurrency < 1:
            raise ValueError("--max-concurrency must be an integer >= 1")
        elif type(self.warmup_requests) is not int or self.warmup_requests < 0:
            raise ValueError("--warmup must be an integer >= 0")
        elif type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("--max-tokens must be an integer >= 1")
        elif (
            type(self.request_timeout_seconds) is not int
            or self.request_timeout_seconds < 1
        ):
            raise ValueError("--timeout-s must be a positive integer >= 1")
        elif not math.isfinite(self.temperature) or not (
            0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("--temperature must be a finite number in [0.0, 2.0]")
        elif (
            self.max_samples_per_subtask is not None
            and self.max_samples_per_subtask < 1
        ):
            raise ValueError("--max-samples-per-subtask must be >= 1")
        elif not self.modalities or any(
            modality not in ("text", "audio") for modality in self.modalities
        ):
            raise ValueError("--modalities must be drawn from {'text', 'audio'}")
        elif "text" not in self.modalities:
            raise ValueError("--modalities must include 'text'")
        elif (
            self.phase in ("generate", "judge")
            and self.manual_generation_annotations_path is not None
        ):
            raise ValueError(
                f"--manual-generation-annotations is only supported for --phase all or --phase score, not --phase {self.phase}"
            )
        else:
            pass

        sanitize_launch_command(self.launch_command)
        resolved_dataset = self.dataset_root.expanduser().resolve()
        resolved_output = self.output_dir.expanduser().resolve()
        if (
            resolved_output == resolved_dataset
            or resolved_output.is_relative_to(resolved_dataset)
            or resolved_dataset.is_relative_to(resolved_output)
        ):
            raise ValueError("--output-dir and --dataset-root must not overlap")
        elif self.phase in ("all", "generate"):
            if not self.base_url:
                raise ValueError(f"--base-url is required for --phase {self.phase}")
            elif not self.model:
                raise ValueError(f"--model is required for --phase {self.phase}")
            else:
                validate_endpoint_url(self.base_url)
        elif self.base_url is not None:
            validate_endpoint_url(self.base_url)
        else:
            pass


def resolve_effective_scope(
    config: C3EvalConfig, instances: list[C3InstanceRecord]
) -> C3EvaluationScope:
    if (
        config.mini
        or config.max_samples_per_subtask is not None
        or config.subtasks is not None
    ):
        return "subset"
    elif config.export_generation_audio and any(
        instance.requires_human_audio_annotation for instance in instances
    ):
        return "full" if config.scope in ("auto", "full") else "subset"
    else:
        return config.scope


async def run_c3_evaluation(config: C3EvalConfig) -> dict[str, JsonValue]:
    dataset_root = config.dataset_root.expanduser().resolve()
    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    include_human_generation = (
        config.scope == "full"
        or config.export_generation_audio
        or (
            config.scope == "subset"
            and config.subtasks is not None
            and any("generation" in subtask_token for subtask_token in config.subtasks)
        )
    )
    selected_subtask_specs = select_c3_subtask_specs(
        language=config.language,
        include_human_generation=include_human_generation,
        include_multiturn=(config.scope != "single_turn"),
        subtask_filter=config.subtasks,
    )
    loaded_snapshot = load_and_verify_c3_snapshot(
        dataset_root,
        subtask_specs=selected_subtask_specs,
        mini=config.mini,
        max_samples_per_subtask=config.max_samples_per_subtask,
        strict_counts=True,
    )
    instances = loaded_snapshot.instances
    dataset_identity = loaded_snapshot.identity
    current_dataset_matches_pinned = dataset_identity.dataset_matches_expected_revision
    effective_scope = resolve_effective_scope(config, instances)

    if (
        not current_dataset_matches_pinned
        and effective_scope in ("auto", "full")
        and not config.allow_unverified_dataset
    ):
        raise ValueError(
            "Local C3 dataset files do not match the pinned Hugging Face revision SHA256SUMS manifest; "
            "re-download via python -m benchmarks.dataset.prepare --dataset c3 or pass "
            "--allow-unverified-dataset for diagnostic non-leaderboard runs"
        )
    else:
        pass

    instances_by_id = {instance.instance_id: instance for instance in instances}
    selected_instances_sha256 = compute_selected_instances_digest(instances)
    automated_instances = [
        instance
        for instance in instances
        if not instance.requires_human_audio_annotation
    ]
    human_instances_by_id = {
        instance.instance_id: instance
        for instance in instances
        if instance.requires_human_audio_annotation
    }

    supplied_judges: list[JudgeSpec] = []
    if config.judge_config_path is not None:
        supplied_judges = load_judge_config(
            config.judge_config_path,
            expected_names=None,
            default_max_tokens=C3_JUDGE_DEFAULT_MAX_TOKENS,
            allow_extended_fields=True,
        )
    else:
        pass

    if config.phase in ("all", "judge") and automated_instances:
        if not supplied_judges:
            raise ValueError(
                f"--judge-config is required for --phase {config.phase} when automated C3 subtasks are selected"
            )
        else:
            validate_judge_credentials(supplied_judges)
    else:
        pass

    if (
        human_instances_by_id
        and config.phase in ("all", "generate")
        and "audio" not in config.modalities
    ):
        raise ValueError(
            "Selected C3 subtasks include human-scored phonological generation items; "
            "pass --modalities text,audio so generated WAV audio can be exported"
        )
    else:
        pass

    saved_run_manifest = save_or_validate_run_manifest(
        output_dir,
        model=config.model,
        model_revision=config.model_revision,
        launch_command=config.launch_command,
        base_url=config.base_url,
        modalities=config.modalities,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        seed=config.seed,
        max_concurrency=config.max_concurrency,
        warmup_requests=config.warmup_requests,
        request_timeout_seconds=config.request_timeout_seconds,
        requested_scope=config.scope,
        effective_scope=effective_scope,
        language=config.language,
        subtasks=config.subtasks,
        mini=config.mini,
        max_samples_per_subtask=config.max_samples_per_subtask,
        selected_instances_sha256=selected_instances_sha256,
        dataset_matches_expected_revision=current_dataset_matches_pinned,
        require_audio_export=bool(human_instances_by_id),
        is_generate_phase=(config.phase in ("all", "generate")),
    )
    effective_dataset_verified = (
        current_dataset_matches_pinned
        and saved_run_manifest.dataset_matches_expected_revision
    )
    if (
        not effective_dataset_verified
        and effective_scope in ("auto", "full")
        and not config.allow_unverified_dataset
    ):
        raise ValueError(
            "Predictions in --output-dir were generated from an unverified C3 dataset; "
            "pass --allow-unverified-dataset or regenerate against the pinned dataset in a new --output-dir"
        )
    else:
        effective_dataset_identity = (
            dataset_identity
            if effective_dataset_verified
            == dataset_identity.dataset_matches_expected_revision
            else replace(
                dataset_identity,
                dataset_matches_expected_revision=effective_dataset_verified,
            )
        )

    if config.phase in ("all", "generate"):
        assert config.base_url is not None and config.model is not None
        generation_result = await run_c3_generate_phase(
            instances,
            dataset_root=dataset_root,
            output_dir=output_dir,
            base_url=config.base_url,
            api_key_env=config.api_key_env,
            model_name=config.model,
            modalities=config.modalities,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            seed=config.seed,
            max_concurrency=config.max_concurrency,
            warmup_requests=config.warmup_requests,
            timeout_seconds=config.request_timeout_seconds,
            disable_tqdm=config.disable_tqdm,
            trust_env=config.trust_env,
        )
        predictions_by_id = generation_result.predictions_by_id
        failed_instances = generation_result.failed_instances
    else:
        if not (output_dir / "predictions.json").is_file():
            raise FileNotFoundError(
                f"Missing predictions.json in {output_dir}; run --phase generate first"
            )
        else:
            predictions_by_id = load_cached_predictions(
                output_dir,
                instances_by_id,
                require_audio_export=bool(human_instances_by_id),
            )
            failed_instances = {
                instance_id: reason
                for instance_id, reason in load_failure_map(
                    output_dir / "inference_failures.json"
                ).items()
                if instance_id in instances_by_id
                and instance_id not in predictions_by_id
            }

    completed_instances_count = sum(
        1 for instance in instances if instance.instance_id in predictions_by_id
    )
    truncated_instances_count = sum(
        1
        for instance in instances
        if instance.instance_id in predictions_by_id
        and "length" in predictions_by_id[instance.instance_id].finish_reasons
    )
    empty_model_instances_count = sum(
        1
        for instance in instances
        if instance.instance_id in predictions_by_id
        and predictions_by_id[instance.instance_id].empty_assistant_turns > 0
    )
    if config.phase == "generate":
        return {
            "status": (
                "complete"
                if completed_instances_count == len(instances) and not failed_instances
                else "incomplete"
            ),
            "selected_instances": len(instances),
            "completed_instances": completed_instances_count,
            "truncated_instances": truncated_instances_count,
            "empty_model_instances": empty_model_instances_count,
            "failed_instances": failed_instances,
        }
    else:
        pass

    if config.phase in ("all", "judge") and automated_instances:
        judge_result = await judge_c3_predictions_via_http(
            instances,
            predictions_by_id,
            supplied_judges,
            output_dir=output_dir,
            timeout_seconds=config.request_timeout_seconds,
            disable_tqdm=config.disable_tqdm,
            trust_env=config.trust_env,
        )
    else:
        judge_result = load_offline_c3_judge_state(
            output_dir,
            automated_instances=automated_instances,
            predictions_by_id=predictions_by_id,
            supplied_judges=supplied_judges,
        )

    verdicts_by_judge = judge_result.verdicts_by_judge
    unparseable_judgments_by_judge = judge_result.unparseable_judgments_by_judge
    failed_judgments_by_judge = judge_result.failed_judgments_by_judge
    judge_names = judge_result.authoritative_judge_names
    required_automated_judgments = (
        len(automated_instances) * len(judge_names) if automated_instances else 0
    )
    resolved_automated_judgments = sum(
        1
        for judge_name in judge_names
        for instance in automated_instances
        if instance.instance_id in verdicts_by_judge.get(judge_name, {})
    )
    if config.phase == "judge":
        total_failed_judgments = sum(
            len(entries) for entries in failed_judgments_by_judge.values()
        )
        automated_completed_count = sum(
            1
            for instance in automated_instances
            if instance.instance_id in predictions_by_id
        )
        judge_phase_complete = (
            automated_completed_count == len(automated_instances)
            and resolved_automated_judgments == required_automated_judgments
            and total_failed_judgments == 0
        )
        return {
            "status": "complete" if judge_phase_complete else "incomplete",
            "selected_instances": len(instances),
            "completed_instances": completed_instances_count,
            "truncated_instances": truncated_instances_count,
            "empty_model_instances": empty_model_instances_count,
            "required_automated_judgments": required_automated_judgments,
            "resolved_automated_judgments": resolved_automated_judgments,
            "unparseable_judgments": sum(unparseable_judgments_by_judge.values()),
            "unparseable_judgments_by_judge": {
                judge_name: unparseable_judgments_by_judge.get(judge_name, 0)
                for judge_name in judge_names
            },
            "pending_human_generation_instances": len(human_instances_by_id),
            "failed_judgments": failed_judgments_by_judge,
        }
    else:
        pass

    manual_annotations: dict[str, dict[str, JsonValue]] = {}
    if config.manual_generation_annotations_path is not None:
        loaded_manual = load_manual_generation_annotations(
            config.manual_generation_annotations_path,
            allowed_human_instances=human_instances_by_id,
            completed_prediction_ids=set(predictions_by_id),
        )
        manual_annotations = {
            instance_id: dict(row) for instance_id, row in loaded_manual.items()
        }
    else:
        pass

    combined_verdicts_by_judge: dict[str, dict[str, bool]] = {
        judge_name: dict(verdicts_by_judge.get(judge_name, {}))
        for judge_name in judge_names
    }
    for human_id, annotation_row in manual_annotations.items():
        is_correct = bool(annotation_row["correct"])
        for judge_name in judge_names:
            combined_verdicts_by_judge[judge_name][human_id] = is_correct

    language_results: dict[C3Language, C3LanguageMetricSummary] = {}
    for language_code in C3_LANGUAGES:
        if any(instance.language == language_code for instance in instances):
            language_results[language_code] = score_c3_language_instances(
                language_code,
                instances,
                combined_verdicts_by_judge,
                judge_names,
                scope=effective_scope,
                dataset_matches_pinned_revision=effective_dataset_verified,
            )
        else:
            pass

    server_config: dict[str, JsonValue] = {
        "requested_scope": saved_run_manifest.requested_scope,
        "effective_scope": effective_scope,
        "language": saved_run_manifest.language,
        "subtasks": (
            list(saved_run_manifest.subtasks)
            if saved_run_manifest.subtasks is not None
            else None
        ),
        "mini": saved_run_manifest.mini,
        "max_samples_per_subtask": saved_run_manifest.max_samples_per_subtask,
        "base_url": saved_run_manifest.base_url,
        "endpoint_identity_sha256": saved_run_manifest.endpoint_identity_sha256,
        "modalities": list(saved_run_manifest.modalities),
        "export_generation_audio": saved_run_manifest.export_generation_audio,
        "temperature": saved_run_manifest.temperature,
        "max_tokens": saved_run_manifest.max_tokens,
        "seed": saved_run_manifest.seed,
        "max_concurrency": saved_run_manifest.max_concurrency,
        "concurrency_history": list(saved_run_manifest.concurrency_history),
        "warmup_requests": saved_run_manifest.warmup_requests,
        "request_timeout_seconds": saved_run_manifest.request_timeout_seconds,
        "dataset_matches_expected_revision": effective_dataset_verified,
        "prompt_bundle_sha256": judge_result.prompt_bundle_sha256,
        "judges": judge_result.authoritative_public_judges,
    }
    summary, markdown_report = build_c3_evaluation_summary_and_report(
        model_id=saved_run_manifest.model,
        model_revision=saved_run_manifest.model_revision,
        launch_command=saved_run_manifest.launch_command,
        server_config=server_config,
        effective_scope=effective_scope,
        dataset_identity=effective_dataset_identity,
        selected_instances_sha256=selected_instances_sha256,
        selected_instances_count=len(instances),
        completed_instances_count=completed_instances_count,
        truncated_instances_count=truncated_instances_count,
        empty_model_instances_count=empty_model_instances_count,
        failed_instances=failed_instances,
        automated_instances_present=bool(automated_instances),
        judge_names=judge_names,
        required_automated_judgments=required_automated_judgments,
        resolved_automated_judgments=resolved_automated_judgments,
        unparseable_judgments_by_judge=unparseable_judgments_by_judge,
        failed_judgments_by_judge=failed_judgments_by_judge,
        required_human_annotations=len(human_instances_by_id),
        manual_annotations=manual_annotations,
        language_results=language_results,
    )
    write_json_atomic(output_dir / "c3_results.json", summary)
    write_bytes_atomic(output_dir / "RESULTS.md", markdown_report.encode("utf-8"))
    print(markdown_report, end="")
    return summary


def parse_c3_cli_config(argv: list[str] | None = None) -> C3EvalConfig:
    parser = argparse.ArgumentParser(
        description="Evaluate Spoken Dialogue Models on the C3 bilingual benchmark (/v1/chat/completions)."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--phase",
        choices=("all", "generate", "judge", "score"),
        default=C3EvalConfig.phase,
    )
    parser.add_argument(
        "--scope",
        choices=("auto", "single_turn", "full", "subset"),
        default=C3EvalConfig.scope,
    )
    parser.add_argument(
        "--language", choices=("all", "en", "zh"), default=C3EvalConfig.language
    )
    parser.add_argument("--subtasks", type=str, default=C3EvalConfig.subtasks)
    parser.add_argument("--mini", action="store_true", default=C3EvalConfig.mini)
    parser.add_argument(
        "--max-samples-per-subtask",
        type=int,
        default=C3EvalConfig.max_samples_per_subtask,
    )
    parser.add_argument("--base-url", type=str, default=C3EvalConfig.base_url)
    parser.add_argument("--api-key-env", type=str, default=C3EvalConfig.api_key_env)
    parser.add_argument("--model", type=str, default=C3EvalConfig.model)
    parser.add_argument(
        "--model-revision", type=str, default=C3EvalConfig.model_revision
    )
    parser.add_argument(
        "--launch-command", type=str, default=C3EvalConfig.launch_command
    )
    parser.add_argument(
        "--modalities", type=str, default=",".join(C3EvalConfig.modalities)
    )
    parser.add_argument("--temperature", type=float, default=C3EvalConfig.temperature)
    parser.add_argument("--max-tokens", type=int, default=C3EvalConfig.max_tokens)
    parser.add_argument("--seed", type=int, default=C3EvalConfig.seed)
    parser.add_argument(
        "--max-concurrency", type=int, default=C3EvalConfig.max_concurrency
    )
    parser.add_argument("--warmup", type=int, default=C3EvalConfig.warmup_requests)
    parser.add_argument(
        "--timeout-s", type=int, default=C3EvalConfig.request_timeout_seconds
    )
    parser.add_argument(
        "--judge-config", type=Path, default=C3EvalConfig.judge_config_path
    )
    parser.add_argument(
        "--manual-generation-annotations",
        type=Path,
        default=C3EvalConfig.manual_generation_annotations_path,
    )
    parser.add_argument(
        "--export-generation-audio",
        action="store_true",
        default=C3EvalConfig.export_generation_audio,
    )
    parser.add_argument(
        "--allow-unverified-dataset",
        action="store_true",
        default=C3EvalConfig.allow_unverified_dataset,
    )
    parser.add_argument(
        "--disable-tqdm", action="store_true", default=C3EvalConfig.disable_tqdm
    )
    parser.add_argument(
        "--trust-env", action="store_true", default=C3EvalConfig.trust_env
    )
    parsed_arguments = parser.parse_args(argv)

    subtask_tuple = (
        tuple(
            segment.strip()
            for segment in parsed_arguments.subtasks.split(",")
            if segment.strip()
        )
        if parsed_arguments.subtasks is not None
        else None
    )
    modalities_list: list[C3OutputModality] = []
    for raw_token in parsed_arguments.modalities.split(","):
        modality_token = raw_token.strip()
        if not modality_token:
            continue
        elif modality_token == "text":
            if "text" not in modalities_list:
                modalities_list.append("text")
            else:
                pass
        elif modality_token == "audio":
            if "audio" not in modalities_list:
                modalities_list.append("audio")
            else:
                pass
        else:
            raise ValueError(
                f"Unsupported modality {modality_token!r}; --modalities must be drawn from {'text', 'audio'}"
            )
    return C3EvalConfig(
        dataset_root=parsed_arguments.dataset_root,
        output_dir=parsed_arguments.output_dir,
        phase=parsed_arguments.phase,
        scope=parsed_arguments.scope,
        language=parsed_arguments.language,
        subtasks=subtask_tuple,
        mini=parsed_arguments.mini,
        max_samples_per_subtask=parsed_arguments.max_samples_per_subtask,
        base_url=parsed_arguments.base_url,
        api_key_env=parsed_arguments.api_key_env,
        model=parsed_arguments.model,
        model_revision=parsed_arguments.model_revision,
        launch_command=parsed_arguments.launch_command,
        modalities=tuple(modalities_list),
        temperature=parsed_arguments.temperature,
        max_tokens=parsed_arguments.max_tokens,
        seed=parsed_arguments.seed,
        max_concurrency=parsed_arguments.max_concurrency,
        warmup_requests=parsed_arguments.warmup,
        request_timeout_seconds=parsed_arguments.timeout_s,
        judge_config_path=parsed_arguments.judge_config,
        manual_generation_annotations_path=parsed_arguments.manual_generation_annotations,
        export_generation_audio=parsed_arguments.export_generation_audio,
        allow_unverified_dataset=parsed_arguments.allow_unverified_dataset,
        disable_tqdm=parsed_arguments.disable_tqdm,
        trust_env=parsed_arguments.trust_env,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    configure_dependency_loggers()
    config = parse_c3_cli_config(argv)
    summary = asyncio.run(run_c3_evaluation(config))
    return 0 if summary.get("status") == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
else:
    pass
