# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions derived from https://github.com/step-out/C3 (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/licenses/LICENSE.c3).
"""Spoken dialogue inference, checkpoint resume, and concurrent LLM judging for C3."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import soundfile
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from benchmarks.benchmarker.data import FinishReason, RequestResult
from benchmarks.benchmarker.runner import BenchmarkRunner, RunConfig
from benchmarks.benchmarker.utils import sanitize_launch_command
from benchmarks.dataset.c3 import (
    C3EvaluationScope,
    C3InstanceRecord,
    C3Language,
    C3LanguageSelection,
    C3OutputModality,
    C3Phenomenon,
    C3SubtaskName,
)
from benchmarks.tasks.c3_prompts import (
    build_c3_judge_messages,
    compute_c3_judge_prompt_sha256,
    compute_c3_prompt_bundle_sha256,
    parse_c3_judge_verdict,
)
from benchmarks.tasks.socialomni_protocol import (
    JUDGE_MAX_TOKENS,
    JUDGE_PARSE_ATTEMPTS,
    RETRY_BACKOFF_BASE_SECONDS,
    JudgeSpec,
    chat_completions_url,
    judge_payload,
    public_judge_record,
    request_chat_completion,
    validate_endpoint_url,
    validate_judge_credentials,
    validate_wav_container_bytes,
)

C3_JUDGE_DEFAULT_MAX_TOKENS = 4096
C3_EMPTY_MODEL_TEXT_ATTEMPTS = 3
ModelFinishReason = Literal["stop", "eos", "length"]
logger = logging.getLogger(__name__)


class C3RunManifestRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    benchmark: Literal["c3_spoken"] = "c3_spoken"
    model: str
    model_revision: str | None = None
    launch_command: str | None = None
    base_url: str
    endpoint_identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    modalities: list[C3OutputModality]
    export_generation_audio: bool
    temperature: float
    max_tokens: int
    seed: int | None = None
    max_concurrency: int
    warmup_requests: int
    request_timeout_seconds: int
    requested_scope: C3EvaluationScope
    effective_scope: C3EvaluationScope
    language: C3LanguageSelection
    subtasks: list[str] | None = None
    mini: bool
    max_samples_per_subtask: int | None = None
    selected_instances_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_matches_expected_revision: bool
    prompt_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    concurrency_history: list[int] = Field(default_factory=list)


class C3JudgeManifestEntryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    model: str
    base_url: str
    api_key_env: str | None = None
    max_concurrency: int
    model_revision: str | None = None
    enable_thinking: bool | None = None
    temperature: float | None = 0.0
    max_tokens: int = JUDGE_MAX_TOKENS
    endpoint_identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class C3JudgeManifestRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    prompt_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    judges: list[C3JudgeManifestEntryRecord]


class C3PredictionCheckpointRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    instance_id: str
    language: C3Language
    phenomenon: C3Phenomenon
    subtask: C3SubtaskName
    source_index: int
    assistant_turns: list[str]
    finish_reasons: list[ModelFinishReason]
    final_answer: str
    empty_assistant_turns: int = Field(default=0, ge=0)
    prediction_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    saved_generation_audio: str | None = None
    recorded_concurrency: int | None = None


class C3JudgmentCheckpointRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    instance_id: str
    language: C3Language
    subtask: C3SubtaskName
    judge_name: str
    judge_model: str
    judge_model_revision: str | None = None
    judge_identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prediction_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_verdict_text: str
    verdict_parsed: bool = True
    correct: bool


@dataclass(frozen=True, kw_only=True)
class C3InferencePhaseResult:
    predictions_by_id: dict[str, C3PredictionCheckpointRecord]
    failed_instances: dict[str, str]


@dataclass(frozen=True, kw_only=True)
class C3JudgePhaseResult:
    authoritative_judge_names: tuple[str, ...]
    authoritative_public_judges: list[dict[str, JsonValue]]
    prompt_bundle_sha256: str
    verdicts_by_judge: dict[str, dict[str, bool]]
    unparseable_judgments_by_judge: dict[str, int]
    failed_judgments_by_judge: dict[str, dict[str, str]]


@dataclass(frozen=True, kw_only=True)
class C3DialogueWorkItem:
    instance: C3InstanceRecord
    is_warmup: bool = False


@dataclass(frozen=True, kw_only=True)
class C3PendingJudgeWorkItem:
    instance: C3InstanceRecord
    system_prompt: str
    user_prompt: str
    prompt_sha256: str
    prediction_sha256: str


def write_bytes_atomic(destination_path: Path, payload_bytes: bytes) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.",
        suffix=".tmp",
        dir=str(destination_path.parent),
    )
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(payload_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, destination_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_json_atomic(destination_path: Path, payload: JsonValue) -> None:
    serialized_bytes = (
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    write_bytes_atomic(destination_path, serialized_bytes)


def sanitize_endpoint_origin(base_url: str) -> str:
    validate_endpoint_url(base_url)
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    else:
        pass
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    else:
        pass
    return urlunsplit((parts.scheme, host, "", "", ""))


def compute_endpoint_identity_sha256(base_url: str) -> str:
    validate_endpoint_url(base_url)
    resolved_api_url = chat_completions_url(base_url)
    parts = urlsplit(resolved_api_url)
    normalized_scheme = parts.scheme.lower()
    normalized_host = (parts.hostname or "").lower()
    if ":" in normalized_host and not normalized_host.startswith("["):
        normalized_host = f"[{normalized_host}]"
    else:
        pass
    default_port = 80 if normalized_scheme == "http" else 443
    effective_port = parts.port if parts.port is not None else default_port
    canonical_target = (
        f"{normalized_scheme}://{normalized_host}:{effective_port}{parts.path}"
    )
    return hashlib.sha256(canonical_target.encode("utf-8")).hexdigest()


def compute_judge_identity_sha256(
    *,
    name: str,
    model: str,
    model_revision: str | None,
    enable_thinking: bool | None,
    temperature: float | None,
    max_tokens: int,
    endpoint_identity_sha256: str,
) -> str:
    identity_payload: dict[str, JsonValue] = {
        "name": name,
        "model": model,
        "model_revision": model_revision,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "endpoint_identity_sha256": endpoint_identity_sha256,
    }
    serialized = json.dumps(
        identity_payload, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def build_judge_manifest_entry(judge: JudgeSpec) -> C3JudgeManifestEntryRecord:
    origin = sanitize_endpoint_origin(judge.base_url)
    endpoint_sha256 = compute_endpoint_identity_sha256(judge.base_url)
    identity_sha256 = compute_judge_identity_sha256(
        name=judge.name,
        model=judge.model,
        model_revision=judge.model_revision,
        enable_thinking=judge.enable_thinking,
        temperature=judge.temperature,
        max_tokens=judge.max_tokens,
        endpoint_identity_sha256=endpoint_sha256,
    )
    return C3JudgeManifestEntryRecord(
        name=judge.name,
        model=judge.model,
        base_url=origin,
        api_key_env=judge.api_key_env,
        max_concurrency=judge.max_concurrency,
        model_revision=judge.model_revision,
        enable_thinking=judge.enable_thinking,
        temperature=judge.temperature,
        max_tokens=judge.max_tokens,
        endpoint_identity_sha256=endpoint_sha256,
        identity_sha256=identity_sha256,
    )


def compute_selected_instances_digest(instances: list[C3InstanceRecord]) -> str:
    canonical_rows: list[dict[str, JsonValue]] = []
    for instance in instances:
        canonical_rows.append(
            {
                "instance_id": instance.instance_id,
                "language": instance.language,
                "phenomenon": instance.phenomenon,
                "subtask": instance.subtask,
                "source_index": instance.source_index,
                "audio_relative_paths": list(instance.audio_relative_paths),
                "user_turn_texts": list(instance.user_turn_texts),
                "requires_human_audio_annotation": instance.requires_human_audio_annotation,
                "judge_template_id": instance.judge_template_id,
                "reference_record": instance.reference_record.model_dump(mode="json"),
            }
        )
    serialized = json.dumps(canonical_rows, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(serialized).hexdigest()


def save_or_validate_run_manifest(
    output_dir: Path,
    *,
    model: str | None,
    model_revision: str | None,
    launch_command: str | None,
    base_url: str | None,
    modalities: tuple[C3OutputModality, ...],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    max_concurrency: int,
    warmup_requests: int,
    request_timeout_seconds: int,
    requested_scope: C3EvaluationScope,
    effective_scope: C3EvaluationScope,
    language: C3LanguageSelection,
    subtasks: tuple[str, ...] | None,
    mini: bool,
    max_samples_per_subtask: int | None,
    selected_instances_sha256: str,
    dataset_matches_expected_revision: bool,
    require_audio_export: bool,
    is_generate_phase: bool,
) -> C3RunManifestRecord:
    manifest_path = output_dir / "run.json"
    predictions_path = output_dir / "predictions.json"
    sanitized_launch = sanitize_launch_command(launch_command)
    existing: C3RunManifestRecord | None = None

    if manifest_path.is_file():
        existing = C3RunManifestRecord.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing.selected_instances_sha256 != selected_instances_sha256:
            raise ValueError(
                "Existing run.json in --output-dir belongs to a different C3 selection or reference snapshot; "
                "pass matching selection flags or choose a new --output-dir"
            )
        else:
            pass
    elif not is_generate_phase:
        raise ValueError(
            f"Missing run.json in {output_dir}; run --phase generate first"
        )
    elif predictions_path.exists():
        raise ValueError(
            f"Found orphan predictions.json without run.json in {output_dir}; "
            "choose a new --output-dir"
        )
    else:
        pass

    if not is_generate_phase:
        assert existing is not None
        if model is not None and model != existing.model:
            raise ValueError("--model conflicts with saved run.json")
        elif model_revision is not None and model_revision != existing.model_revision:
            raise ValueError("--model-revision conflicts with saved run.json")
        elif (
            sanitized_launch is not None and sanitized_launch != existing.launch_command
        ):
            raise ValueError("--launch-command conflicts with saved run.json")
        elif base_url is not None and (
            sanitize_endpoint_origin(base_url) != existing.base_url
            or compute_endpoint_identity_sha256(base_url)
            != existing.endpoint_identity_sha256
        ):
            raise ValueError("--base-url conflicts with saved run.json")
        else:
            return existing
    else:
        assert model is not None and base_url is not None
        origin_url = sanitize_endpoint_origin(base_url)
        endpoint_sha256 = compute_endpoint_identity_sha256(base_url)

    if existing is not None:
        if (
            existing.model != model
            or existing.model_revision != model_revision
            or existing.launch_command != sanitized_launch
            or existing.base_url != origin_url
            or existing.endpoint_identity_sha256 != endpoint_sha256
            or tuple(existing.modalities) != modalities
            or existing.temperature != temperature
            or existing.max_tokens != max_tokens
            or existing.seed != seed
            or existing.dataset_matches_expected_revision
            != dataset_matches_expected_revision
        ):
            raise ValueError(
                "Existing run.json in --output-dir was created with different model, endpoint, dataset verification, or decoding settings; "
                "choose a new --output-dir"
            )
        else:
            history = list(existing.concurrency_history)
    else:
        history = []

    if max_concurrency not in history:
        history.append(max_concurrency)
    else:
        pass
    updated = C3RunManifestRecord(
        model=model,
        model_revision=model_revision,
        launch_command=sanitized_launch,
        base_url=origin_url,
        endpoint_identity_sha256=endpoint_sha256,
        modalities=list(modalities),
        export_generation_audio=require_audio_export,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        max_concurrency=(
            existing.max_concurrency if existing is not None else max_concurrency
        ),
        warmup_requests=(
            existing.warmup_requests if existing is not None else warmup_requests
        ),
        request_timeout_seconds=request_timeout_seconds,
        requested_scope=requested_scope,
        effective_scope=effective_scope,
        language=language,
        subtasks=list(subtasks) if subtasks is not None else None,
        mini=mini,
        max_samples_per_subtask=max_samples_per_subtask,
        selected_instances_sha256=selected_instances_sha256,
        dataset_matches_expected_revision=dataset_matches_expected_revision,
        prompt_bundle_sha256=compute_c3_prompt_bundle_sha256(),
        concurrency_history=history,
    )
    write_json_atomic(manifest_path, updated.model_dump(mode="json"))
    return updated


def encode_audio_file_to_wav_base64(audio_path: Path) -> str:
    waveform, sample_rate_hz = soundfile.read(audio_path, dtype="float32")
    if waveform.size == 0 or sample_rate_hz <= 0:
        raise ValueError(f"Decoded empty waveform from {audio_path}")
    else:
        wav_buffer = io.BytesIO()
        soundfile.write(
            wav_buffer, waveform, sample_rate_hz, format="WAV", subtype="PCM_16"
        )
        return base64.b64encode(wav_buffer.getvalue()).decode("ascii")


def compute_prediction_sha256(assistant_turns: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(assistant_turns, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def load_cached_predictions(
    output_dir: Path,
    instances_by_id: dict[str, C3InstanceRecord],
    *,
    require_audio_export: bool,
) -> dict[str, C3PredictionCheckpointRecord]:
    predictions_path = output_dir / "predictions.json"
    if not predictions_path.is_file():
        return {}
    else:
        parsed_json = json.loads(predictions_path.read_text(encoding="utf-8"))
    if not isinstance(parsed_json, dict):
        raise ValueError("predictions.json must be a JSON object")
    else:
        pass
    validated: dict[str, C3PredictionCheckpointRecord] = {}
    for instance_id, raw_row in parsed_json.items():
        record = C3PredictionCheckpointRecord.model_validate(raw_row)
        if record.instance_id != instance_id:
            raise ValueError(
                f"Prediction key {instance_id!r} mismatches record.instance_id {record.instance_id!r}"
            )
        elif instance_id not in instances_by_id:
            raise ValueError(
                f"Prediction key {instance_id!r} does not belong to the selected C3 cohort"
            )
        else:
            instance = instances_by_id[instance_id]
        expected_empty_turns = sum(
            1 for turn_text in record.assistant_turns if not turn_text.strip()
        )
        if (
            record.language != instance.language
            or record.phenomenon != instance.phenomenon
            or record.subtask != instance.subtask
            or record.source_index != instance.source_index
            or len(record.assistant_turns) != len(instance.audio_relative_paths)
            or len(record.finish_reasons) != len(record.assistant_turns)
            or record.empty_assistant_turns != expected_empty_turns
            or record.final_answer != record.assistant_turns[-1]
            or record.prediction_sha256
            != compute_prediction_sha256(record.assistant_turns)
        ):
            raise ValueError(f"Invalid cached prediction for {instance_id}")
        elif instance.requires_human_audio_annotation and require_audio_export:
            if not record.saved_generation_audio:
                raise ValueError(
                    f"Cached prediction for {instance_id} has no saved_generation_audio"
                )
            else:
                wav_file = (output_dir / record.saved_generation_audio).resolve()
                if (
                    not wav_file.is_relative_to(output_dir.resolve())
                    or not wav_file.is_file()
                ):
                    raise ValueError(
                        f"Missing exported generation WAV for {instance_id}: {wav_file}"
                    )
                else:
                    validate_wav_container_bytes(wav_file.read_bytes())
        else:
            pass
        validated[instance_id] = record
    return validated


def load_failure_map(failure_path: Path) -> dict[str, str]:
    if not failure_path.is_file():
        return {}
    else:
        parsed = json.loads(failure_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{failure_path} must be a JSON object")
    else:
        return {
            key: value
            for key, value in parsed.items()
            if isinstance(key, str) and isinstance(value, str)
        }


def persist_failure_map(failure_path: Path, failures: dict[str, str]) -> None:
    if failures:
        payload: dict[str, JsonValue] = {
            key: value for key, value in sorted(failures.items())
        }
        write_json_atomic(failure_path, payload)
    else:
        failure_path.unlink(missing_ok=True)


async def run_c3_generate_phase(
    instances: list[C3InstanceRecord],
    *,
    dataset_root: Path,
    output_dir: Path,
    base_url: str,
    api_key_env: str | None,
    model_name: str,
    modalities: tuple[C3OutputModality, ...],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    max_concurrency: int,
    warmup_requests: int,
    timeout_seconds: int,
    disable_tqdm: bool = False,
    trust_env: bool = False,
) -> C3InferencePhaseResult:
    """Run single-turn and multi-turn C3 spoken inference via BenchmarkRunner."""
    validate_judge_credentials(
        [
            JudgeSpec(
                "candidate_model", model_name, base_url, api_key_env, max_concurrency
            )
        ]
    )
    resolved_dataset = dataset_root.expanduser().resolve()
    resolved_output = output_dir.expanduser().resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    require_audio = any(
        instance.requires_human_audio_annotation for instance in instances
    )
    if require_audio and "audio" not in modalities:
        raise ValueError("Selected C3 subtasks require --modalities text,audio")
    else:
        pass

    instances_by_id = {instance.instance_id: instance for instance in instances}
    predictions_path = resolved_output / "predictions.json"
    failure_path = resolved_output / "inference_failures.json"
    is_resumed_generation = predictions_path.is_file() or failure_path.is_file()
    saved_predictions = load_cached_predictions(
        resolved_output, instances_by_id, require_audio_export=require_audio
    )
    failed_instances = {
        instance_id: reason
        for instance_id, reason in load_failure_map(failure_path).items()
        if instance_id in instances_by_id and instance_id not in saved_predictions
    }
    pending_instances = [
        instance
        for instance in instances
        if instance.instance_id not in saved_predictions
    ]
    write_json_atomic(
        predictions_path,
        {
            instance_id: record.model_dump(mode="json")
            for instance_id, record in sorted(saved_predictions.items())
        },
    )
    persist_failure_map(failure_path, failed_instances)
    if not pending_instances:
        return C3InferencePhaseResult(
            predictions_by_id=saved_predictions, failed_instances=failed_instances
        )
    else:
        pass

    api_url = chat_completions_url(base_url)
    save_lock = asyncio.Lock()
    staged_records: dict[str, C3PredictionCheckpointRecord] = {}
    allow_audio_output = "audio" in modalities

    async def send_instance_dialogue(
        session: aiohttp.ClientSession, work_item: C3DialogueWorkItem
    ) -> RequestResult:
        instance = work_item.instance
        is_measured = not work_item.is_warmup
        messages: list[dict[str, JsonValue]] = []
        assistant_turns: list[str] = []
        finish_reasons: list[ModelFinishReason] = []
        saved_audio_rel: str | None = None
        total_latency_s = 0.0

        for turn_index, audio_rel in enumerate(instance.audio_relative_paths):
            wav_b64 = await asyncio.to_thread(
                encode_audio_file_to_wav_base64, resolved_dataset / audio_rel
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": wav_b64, "format": "wav"},
                        }
                    ],
                }
            )
            payload: dict[str, JsonValue] = {
                "model": model_name,
                "messages": list(messages),
                "modalities": list(modalities),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if seed is not None:
                payload["seed"] = seed
            else:
                pass
            if allow_audio_output:
                payload["audio"] = {"format": "wav"}
            else:
                pass

            wav_target: Path | None = None
            rel_wav = ""
            if (
                is_measured
                and instance.requires_human_audio_annotation
                and require_audio
            ):
                rel_wav = f"generation_audio/{instance.language}/{instance.subtask}/{instance.source_index}.wav"
                wav_target = resolved_output / rel_wav
            else:
                pass

            turn_result: RequestResult | None = None
            for text_attempt in range(C3_EMPTY_MODEL_TEXT_ATTEMPTS):
                attempt_result = await request_chat_completion(
                    session,
                    api_url=api_url,
                    payload=payload,
                    request_id=(
                        f"{instance.instance_id}:turn:{turn_index}:attempt:{text_attempt + 1}"
                    ),
                    api_key_env=api_key_env,
                    allow_length_finish=True,
                    allow_eos_finish=True,
                    allow_audio_output=allow_audio_output,
                    save_audio_path=wav_target,
                )
                total_latency_s += attempt_result.latency_s
                turn_result = attempt_result
                if (
                    not attempt_result.is_success
                    or attempt_result.finish_reason == FinishReason.UNKNOWN
                ):
                    break
                elif wav_target is not None and not attempt_result.wav_path:
                    break
                elif attempt_result.text.strip():
                    break
                elif not is_measured:
                    break
                elif text_attempt + 1 < C3_EMPTY_MODEL_TEXT_ATTEMPTS:
                    backoff_s = (
                        RETRY_BACKOFF_BASE_SECONDS**text_attempt
                        if RETRY_BACKOFF_BASE_SECONDS > 0.0
                        else 0.0
                    )
                    await asyncio.sleep(backoff_s)
                else:
                    pass

            assert turn_result is not None
            if not turn_result.is_success:
                return RequestResult(
                    request_id=instance.instance_id,
                    latency_s=total_latency_s,
                    error=turn_result.error or "Model request failed",
                )
            elif turn_result.finish_reason == FinishReason.UNKNOWN:
                return RequestResult(
                    request_id=instance.instance_id,
                    latency_s=total_latency_s,
                    error=f"Missing finish_reason on {instance.instance_id} turn {turn_index}",
                )
            elif wav_target is not None and not turn_result.wav_path:
                return RequestResult(
                    request_id=instance.instance_id,
                    latency_s=total_latency_s,
                    error=f"Missing generated WAV audio for {instance.instance_id}",
                )
            elif not is_measured and not turn_result.text.strip():
                return RequestResult(
                    request_id=instance.instance_id,
                    latency_s=total_latency_s,
                    error=f"Empty assistant text on warmup {instance.instance_id} turn {turn_index}",
                )
            else:
                pass

            assistant_turns.append(turn_result.text)
            finish_reasons.append(
                "length" if turn_result.finish_reason == FinishReason.LENGTH else "stop"
            )
            messages.append({"role": "assistant", "content": turn_result.text})
            if wav_target is not None:
                saved_audio_rel = rel_wav
            else:
                pass

        if is_measured:
            empty_turn_count = sum(
                1 for turn_text in assistant_turns if not turn_text.strip()
            )
            staged_records[instance.instance_id] = C3PredictionCheckpointRecord(
                instance_id=instance.instance_id,
                language=instance.language,
                phenomenon=instance.phenomenon,
                subtask=instance.subtask,
                source_index=instance.source_index,
                assistant_turns=assistant_turns,
                finish_reasons=finish_reasons,
                final_answer=assistant_turns[-1],
                empty_assistant_turns=empty_turn_count,
                prediction_sha256=compute_prediction_sha256(assistant_turns),
                saved_generation_audio=saved_audio_rel,
                recorded_concurrency=max_concurrency,
            )
        else:
            pass
        return RequestResult(
            request_id=instance.instance_id,
            text=assistant_turns[-1],
            is_success=True,
            latency_s=total_latency_s,
        )

    async def persist_instance_outcome(result: RequestResult) -> None:
        async with save_lock:
            if result.is_success and result.request_id in staged_records:
                saved_predictions[result.request_id] = staged_records[result.request_id]
                failed_instances.pop(result.request_id, None)
                await asyncio.to_thread(
                    write_json_atomic,
                    resolved_output / "predictions.json",
                    {
                        instance_id: record.model_dump(mode="json")
                        for instance_id, record in sorted(saved_predictions.items())
                    },
                )
            else:
                failed_instances[result.request_id] = (
                    result.error or "Model inference failed"
                )
            await asyncio.to_thread(persist_failure_map, failure_path, failed_instances)

    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=connector,
        trust_env=trust_env,
    ) as client_session:
        if warmup_requests > 0:
            cached_warmup_seed = next(
                (
                    candidate
                    for candidate in instances
                    if candidate.instance_id in saved_predictions
                    and saved_predictions[candidate.instance_id].empty_assistant_turns
                    == 0
                ),
                None,
            )
            warmup_seed_instance = (
                cached_warmup_seed
                if cached_warmup_seed is not None or is_resumed_generation
                else instances[0]
            )
            if warmup_seed_instance is None:
                logger.info(
                    "Skipping C3 resume warmup because no cached prediction with non-empty assistant turns is available."
                )
            else:
                warmup_semaphore = asyncio.Semaphore(max_concurrency)
                warmup_item = C3DialogueWorkItem(
                    instance=warmup_seed_instance, is_warmup=True
                )

                async def run_warmup_slot() -> RequestResult:
                    async with warmup_semaphore:
                        return await send_instance_dialogue(client_session, warmup_item)

                warmup_results = await asyncio.gather(
                    *(run_warmup_slot() for _ in range(warmup_requests))
                )
                for warmup_result in warmup_results:
                    if not warmup_result.is_success:
                        raise ValueError(
                            "Warmup failed - Please make sure benchmark arguments are "
                            f"correctly specified. Error: {warmup_result.error}"
                        )
                    else:
                        pass
        else:
            pass

        measured_items = [
            C3DialogueWorkItem(instance=instance, is_warmup=False)
            for instance in pending_instances
        ]
        measured_runner = BenchmarkRunner(
            RunConfig(
                max_concurrency=max_concurrency,
                warmup=0,
                disable_tqdm=disable_tqdm,
                timeout_s=timeout_seconds,
                trust_env=trust_env,
            )
        )
        await measured_runner.run(
            measured_items,
            send_instance_dialogue,
            after_send=persist_instance_outcome,
            session=client_session,
        )
    return C3InferencePhaseResult(
        predictions_by_id=saved_predictions, failed_instances=failed_instances
    )


def load_structured_judge_failures(failure_path: Path) -> dict[str, dict[str, str]]:
    if not failure_path.is_file():
        return {}
    else:
        parsed = json.loads(failure_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{failure_path} must be a JSON object keyed by judge name")
    else:
        normalized: dict[str, dict[str, str]] = {}
        for judge_name, entries in parsed.items():
            if isinstance(judge_name, str) and isinstance(entries, dict):
                typed = {
                    key: value
                    for key, value in entries.items()
                    if isinstance(key, str) and isinstance(value, str)
                }
                if typed:
                    normalized[judge_name] = typed
                else:
                    pass
            else:
                raise ValueError(f"Malformed judge failure section {judge_name!r}")
        return normalized


def persist_structured_judge_failures(
    failure_path: Path, failures_by_judge: dict[str, dict[str, str]]
) -> None:
    non_empty: dict[str, JsonValue] = {
        judge_name: {key: value for key, value in sorted(entries.items())}
        for judge_name, entries in sorted(failures_by_judge.items())
        if entries
    }
    if non_empty:
        write_json_atomic(failure_path, non_empty)
    else:
        failure_path.unlink(missing_ok=True)


def parse_and_validate_judge_manifest(
    manifest_path: Path, expected_bundle_sha256: str
) -> C3JudgeManifestRecord:
    manifest = C3JudgeManifestRecord.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    if manifest.prompt_bundle_sha256 != expected_bundle_sha256:
        raise ValueError(
            "Current C3 prompt bundle differs from saved judge_manifest.json; "
            "choose a new --output-dir or re-judge cleanly"
        )
    elif not manifest.judges:
        raise ValueError("judge_manifest.json declares no judges")
    else:
        pass
    seen_names: set[str] = set()
    for entry in manifest.judges:
        if entry.name in seen_names:
            raise ValueError(
                f"Duplicate judge name {entry.name!r} in judge_manifest.json"
            )
        else:
            seen_names.add(entry.name)
        expected_identity = compute_judge_identity_sha256(
            name=entry.name,
            model=entry.model,
            model_revision=entry.model_revision,
            enable_thinking=entry.enable_thinking,
            temperature=entry.temperature,
            max_tokens=entry.max_tokens,
            endpoint_identity_sha256=entry.endpoint_identity_sha256,
        )
        if entry.identity_sha256 != expected_identity:
            raise ValueError(
                f"Corrupted judge_manifest.json identity_sha256 for judge {entry.name!r}"
            )
        else:
            pass
    return manifest


def public_judge_from_manifest_entry(
    entry: C3JudgeManifestEntryRecord,
) -> dict[str, JsonValue]:
    spec = JudgeSpec(
        name=entry.name,
        model=entry.model,
        base_url=entry.base_url,
        api_key_env=entry.api_key_env,
        max_concurrency=entry.max_concurrency,
        model_revision=entry.model_revision,
        enable_thinking=entry.enable_thinking,
        temperature=entry.temperature,
        max_tokens=entry.max_tokens,
    )
    return public_judge_record(spec)


async def judge_c3_predictions_via_http(
    instances: list[C3InstanceRecord],
    predictions_by_id: dict[str, C3PredictionCheckpointRecord],
    judges: list[JudgeSpec],
    *,
    output_dir: Path,
    timeout_seconds: int,
    disable_tqdm: bool = False,
    trust_env: bool = False,
) -> C3JudgePhaseResult:
    """Run all configured C3 LLM judges concurrently via BenchmarkRunner."""
    validate_judge_credentials(judges)
    resolved_output = output_dir.expanduser().resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    bundle_sha256 = compute_c3_prompt_bundle_sha256()

    manifest_path = resolved_output / "judge_manifest.json"
    judgments_path = resolved_output / "judgments.json"
    failures_path = resolved_output / "judge_failures.json"
    supplied_entries = {
        judge.name: build_judge_manifest_entry(judge) for judge in judges
    }
    saved_order: list[str] = []

    if manifest_path.is_file():
        saved_manifest = parse_and_validate_judge_manifest(manifest_path, bundle_sha256)
        for saved_entry in saved_manifest.judges:
            saved_order.append(saved_entry.name)
            if saved_entry.name in supplied_entries:
                new_entry = supplied_entries[saved_entry.name]
                if new_entry.identity_sha256 != saved_entry.identity_sha256:
                    raise ValueError(
                        f"Judge {saved_entry.name!r} configuration (model, revision, endpoint, or decoding) "
                        "differs from saved judge_manifest.json; choose a new --output-dir"
                    )
                else:
                    pass
            else:
                pass
        missing = [name for name in saved_order if name not in supplied_entries]
        if missing:
            raise ValueError(
                f"Judge configuration omits previously required judge(s) {missing}"
            )
        else:
            pass
    elif judgments_path.exists():
        raise ValueError(
            f"Found orphan judgments.json without judge_manifest.json in {resolved_output}; "
            "choose a new --output-dir"
        )
    else:
        pass

    serialized_by_judge: dict[str, dict[str, dict[str, JsonValue]]] = {}
    if judgments_path.is_file():
        loaded_map = json.loads(judgments_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_map, dict):
            raise ValueError("judgments.json must be a JSON object")
        else:
            for judge_name, section in loaded_map.items():
                if isinstance(judge_name, str) and isinstance(section, dict):
                    serialized_by_judge[judge_name] = {
                        instance_id: row
                        for instance_id, row in section.items()
                        if isinstance(instance_id, str) and isinstance(row, dict)
                    }
                else:
                    raise ValueError(
                        f"Malformed judge section {judge_name!r} in judgments.json"
                    )
    else:
        pass
    for judge in judges:
        serialized_by_judge.setdefault(judge.name, {})

    automated_ids = {
        instance.instance_id
        for instance in instances
        if not instance.requires_human_audio_annotation
    }
    prior_failures = load_structured_judge_failures(failures_path)
    failed_by_judge: dict[str, dict[str, str]] = {
        judge.name: {
            instance_id: reason
            for instance_id, reason in prior_failures.get(judge.name, {}).items()
            if instance_id in automated_ids
        }
        for judge in judges
    }
    verdicts_by_judge: dict[str, dict[str, bool]] = {judge.name: {} for judge in judges}
    unparseable_by_judge: dict[str, int] = {judge.name: 0 for judge in judges}
    pending_by_judge: dict[str, list[C3PendingJudgeWorkItem]] = {
        judge.name: [] for judge in judges
    }

    automated_with_predictions = [
        instance
        for instance in instances
        if not instance.requires_human_audio_annotation
        and instance.instance_id in predictions_by_id
    ]
    for judge in judges:
        judge_entry = supplied_entries[judge.name]
        for instance in automated_with_predictions:
            prediction = predictions_by_id[instance.instance_id]
            system_prompt, user_prompt = build_c3_judge_messages(
                instance, prediction.assistant_turns
            )
            prompt_sha256 = compute_c3_judge_prompt_sha256(system_prompt, user_prompt)
            cached = serialized_by_judge[judge.name].get(instance.instance_id)
            if prediction.empty_assistant_turns > 0:
                if isinstance(cached, dict):
                    validated_empty = C3JudgmentCheckpointRecord.model_validate(cached)
                    if (
                        validated_empty.instance_id == instance.instance_id
                        and validated_empty.language == instance.language
                        and validated_empty.subtask == instance.subtask
                        and validated_empty.judge_name == judge.name
                        and validated_empty.judge_model == judge.model
                        and validated_empty.judge_model_revision == judge.model_revision
                        and validated_empty.judge_identity_sha256
                        == judge_entry.identity_sha256
                        and validated_empty.prediction_sha256
                        == prediction.prediction_sha256
                        and validated_empty.prompt_sha256 == prompt_sha256
                        and validated_empty.raw_verdict_text == ""
                        and validated_empty.verdict_parsed is True
                        and validated_empty.correct is False
                    ):
                        verdicts_by_judge[judge.name][instance.instance_id] = False
                        failed_by_judge[judge.name].pop(instance.instance_id, None)
                        continue
                    else:
                        pass
                else:
                    pass
                auto_wrong = C3JudgmentCheckpointRecord(
                    instance_id=instance.instance_id,
                    language=instance.language,
                    subtask=instance.subtask,
                    judge_name=judge.name,
                    judge_model=judge.model,
                    judge_model_revision=judge.model_revision,
                    judge_identity_sha256=judge_entry.identity_sha256,
                    prediction_sha256=prediction.prediction_sha256,
                    prompt_sha256=prompt_sha256,
                    raw_verdict_text="",
                    verdict_parsed=True,
                    correct=False,
                )
                serialized_by_judge[judge.name][instance.instance_id] = (
                    auto_wrong.model_dump(mode="json")
                )
                verdicts_by_judge[judge.name][instance.instance_id] = False
                failed_by_judge[judge.name].pop(instance.instance_id, None)
                continue
            else:
                pass
            if isinstance(cached, dict):
                validated = C3JudgmentCheckpointRecord.model_validate(cached)
                reparsed_verdict = parse_c3_judge_verdict(
                    validated.raw_verdict_text, instance.language
                )
                expected_parsed = reparsed_verdict is not None
                expected_correct = bool(reparsed_verdict)
                if (
                    validated.instance_id == instance.instance_id
                    and validated.language == instance.language
                    and validated.subtask == instance.subtask
                    and validated.judge_name == judge.name
                    and validated.judge_model == judge.model
                    and validated.judge_model_revision == judge.model_revision
                    and validated.judge_identity_sha256 == judge_entry.identity_sha256
                    and validated.prediction_sha256 == prediction.prediction_sha256
                    and validated.prompt_sha256 == prompt_sha256
                    and validated.verdict_parsed == expected_parsed
                    and validated.correct == expected_correct
                ):
                    verdicts_by_judge[judge.name][
                        instance.instance_id
                    ] = validated.correct
                    if not validated.verdict_parsed:
                        unparseable_by_judge[judge.name] += 1
                    else:
                        pass
                    failed_by_judge[judge.name].pop(instance.instance_id, None)
                    continue
                else:
                    serialized_by_judge[judge.name].pop(instance.instance_id, None)
            else:
                pass
            pending_by_judge[judge.name].append(
                C3PendingJudgeWorkItem(
                    instance=instance,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    prompt_sha256=prompt_sha256,
                    prediction_sha256=prediction.prediction_sha256,
                )
            )

    authoritative_order = list(saved_order)
    for judge in judges:
        if judge.name not in authoritative_order:
            authoritative_order.append(judge.name)
        else:
            pass
    ordered_manifest_entries = [supplied_entries[name] for name in authoritative_order]
    updated_manifest = C3JudgeManifestRecord(
        prompt_bundle_sha256=bundle_sha256,
        judges=ordered_manifest_entries,
    )
    write_json_atomic(manifest_path, updated_manifest.model_dump(mode="json"))
    serialized_judgments_payload: dict[str, JsonValue] = {
        judge_name: {
            instance_id: dict(row) for instance_id, row in sorted(section.items())
        }
        for judge_name, section in sorted(serialized_by_judge.items())
    }
    write_json_atomic(judgments_path, serialized_judgments_payload)
    persist_structured_judge_failures(failures_path, failed_by_judge)
    save_lock = asyncio.Lock()

    async def run_single_judge(judge: JudgeSpec) -> None:
        pending_items = pending_by_judge[judge.name]
        judge_entry = supplied_entries[judge.name]
        if not pending_items:
            return
        else:
            api_url = chat_completions_url(judge.base_url)
            staged_judgments: dict[str, C3JudgmentCheckpointRecord] = {}

        async def send_judge_item(
            session: aiohttp.ClientSession, work_item: C3PendingJudgeWorkItem
        ) -> RequestResult:
            total_latency_s = 0.0
            last_response: RequestResult | None = None
            parsed_verdict: bool | None = None

            for parse_attempt in range(JUDGE_PARSE_ATTEMPTS):
                attempt_response = await request_chat_completion(
                    session,
                    api_url=api_url,
                    payload=judge_payload(
                        judge,
                        work_item.user_prompt,
                        system_prompt=work_item.system_prompt,
                    ),
                    request_id=(
                        f"{work_item.instance.instance_id}:attempt:{parse_attempt + 1}"
                    ),
                    api_key_env=judge.api_key_env,
                    allow_eos_finish=True,
                )
                total_latency_s += attempt_response.latency_s
                last_response = attempt_response
                if (
                    not attempt_response.is_success
                    or attempt_response.finish_reason != FinishReason.STOP
                ):
                    break
                else:
                    parsed_verdict = parse_c3_judge_verdict(
                        attempt_response.text, work_item.instance.language
                    )
                if parsed_verdict is not None:
                    break
                elif parse_attempt + 1 < JUDGE_PARSE_ATTEMPTS:
                    backoff_s = (
                        RETRY_BACKOFF_BASE_SECONDS**parse_attempt
                        if RETRY_BACKOFF_BASE_SECONDS > 0.0
                        else 0.0
                    )
                    await asyncio.sleep(backoff_s)
                else:
                    pass

            assert last_response is not None
            if not last_response.is_success:
                return RequestResult(
                    request_id=work_item.instance.instance_id,
                    latency_s=total_latency_s,
                    error=last_response.error or "Judge request failed",
                )
            elif last_response.finish_reason != FinishReason.STOP:
                return RequestResult(
                    request_id=work_item.instance.instance_id,
                    latency_s=total_latency_s,
                    error=(
                        "Unsupported judge finish_reason="
                        f"{last_response.finish_reason.value!r}"
                    ),
                )
            else:
                verdict_parsed = parsed_verdict is not None
                staged_judgments[work_item.instance.instance_id] = (
                    C3JudgmentCheckpointRecord(
                        instance_id=work_item.instance.instance_id,
                        language=work_item.instance.language,
                        subtask=work_item.instance.subtask,
                        judge_name=judge.name,
                        judge_model=judge.model,
                        judge_model_revision=judge.model_revision,
                        judge_identity_sha256=judge_entry.identity_sha256,
                        prediction_sha256=work_item.prediction_sha256,
                        prompt_sha256=work_item.prompt_sha256,
                        raw_verdict_text=last_response.text,
                        verdict_parsed=verdict_parsed,
                        correct=bool(parsed_verdict),
                    )
                )
                return RequestResult(
                    request_id=work_item.instance.instance_id,
                    text=last_response.text,
                    is_success=True,
                    finish_reason=last_response.finish_reason,
                    latency_s=total_latency_s,
                    engine_time_s=last_response.engine_time_s,
                    tok_per_s=last_response.tok_per_s,
                    prompt_tokens=last_response.prompt_tokens,
                    completion_tokens=last_response.completion_tokens,
                )

        async def persist_judge_outcome(result: RequestResult) -> None:
            async with save_lock:
                if result.is_success and result.request_id in staged_judgments:
                    record = staged_judgments[result.request_id]
                    serialized_by_judge[judge.name][result.request_id] = (
                        record.model_dump(mode="json")
                    )
                    verdicts_by_judge[judge.name][result.request_id] = record.correct
                    if not record.verdict_parsed:
                        unparseable_by_judge[judge.name] += 1
                    else:
                        pass
                    failed_by_judge[judge.name].pop(result.request_id, None)
                    payload_snapshot: dict[str, JsonValue] = {
                        judge_key: {
                            item_key: dict(row_value)
                            for item_key, row_value in sorted(sec_value.items())
                        }
                        for judge_key, sec_value in sorted(serialized_by_judge.items())
                    }
                    await asyncio.to_thread(
                        write_json_atomic, judgments_path, payload_snapshot
                    )
                else:
                    failed_by_judge[judge.name][result.request_id] = (
                        result.error or "Judge request failed"
                    )
                await asyncio.to_thread(
                    persist_structured_judge_failures, failures_path, failed_by_judge
                )

        runner = BenchmarkRunner(
            RunConfig(
                max_concurrency=judge.max_concurrency,
                warmup=0,
                disable_tqdm=disable_tqdm,
                timeout_s=timeout_seconds,
                trust_env=trust_env,
            )
        )
        await runner.run(
            pending_items, send_judge_item, after_send=persist_judge_outcome
        )

    await asyncio.gather(*(run_single_judge(judge) for judge in judges))
    public_judges = [
        public_judge_from_manifest_entry(entry) for entry in ordered_manifest_entries
    ]
    return C3JudgePhaseResult(
        authoritative_judge_names=tuple(authoritative_order),
        authoritative_public_judges=public_judges,
        prompt_bundle_sha256=bundle_sha256,
        verdicts_by_judge=verdicts_by_judge,
        unparseable_judgments_by_judge=dict(unparseable_by_judge),
        failed_judgments_by_judge={
            judge_name: dict(entries)
            for judge_name, entries in failed_by_judge.items()
            if entries
        },
    )


def load_offline_c3_judge_state(
    output_dir: Path,
    *,
    automated_instances: list[C3InstanceRecord],
    predictions_by_id: dict[str, C3PredictionCheckpointRecord],
    supplied_judges: list[JudgeSpec],
) -> C3JudgePhaseResult:
    """Load saved judge_manifest.json, judgments.json, and judge_failures.json for --phase score."""
    bundle_sha256 = compute_c3_prompt_bundle_sha256()
    if not automated_instances:
        return C3JudgePhaseResult(
            authoritative_judge_names=("human_expert",),
            authoritative_public_judges=[],
            prompt_bundle_sha256=bundle_sha256,
            verdicts_by_judge={"human_expert": {}},
            unparseable_judgments_by_judge={},
            failed_judgments_by_judge={},
        )
    else:
        resolved_output = output_dir.expanduser().resolve()
        manifest_path = resolved_output / "judge_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            "Missing judge_manifest.json for automated C3 subtasks; run --phase judge first"
        )
    else:
        saved_manifest = parse_and_validate_judge_manifest(manifest_path, bundle_sha256)

    entries_by_name = {entry.name: entry for entry in saved_manifest.judges}
    ordered_names = [entry.name for entry in saved_manifest.judges]
    if supplied_judges:
        supplied_entries = {
            judge.name: build_judge_manifest_entry(judge) for judge in supplied_judges
        }
        if set(supplied_entries) != set(entries_by_name):
            raise ValueError(
                "Score-phase --judge-config roster differs from saved judge_manifest.json"
            )
        else:
            for judge_name, supplied_entry in supplied_entries.items():
                if (
                    supplied_entry.identity_sha256
                    != entries_by_name[judge_name].identity_sha256
                ):
                    raise ValueError(
                        f"Score-phase --judge-config settings for {judge_name!r} differ from saved judge_manifest.json"
                    )
                else:
                    pass
    else:
        pass

    judgments_path = resolved_output / "judgments.json"
    loaded_judgments = (
        json.loads(judgments_path.read_text(encoding="utf-8"))
        if judgments_path.is_file()
        else {}
    )
    if not isinstance(loaded_judgments, dict):
        raise ValueError("judgments.json must be a JSON object")
    else:
        pass
    verdicts_by_judge: dict[str, dict[str, bool]] = {name: {} for name in ordered_names}
    unparseable_by_judge: dict[str, int] = {name: 0 for name in ordered_names}
    for judge_name in ordered_names:
        manifest_entry = entries_by_name[judge_name]
        section = loaded_judgments.get(judge_name, {})
        if not isinstance(section, dict):
            raise ValueError(f"Malformed judge section {judge_name!r}")
        else:
            pass
        for instance in automated_instances:
            if (
                instance.instance_id not in section
                or instance.instance_id not in predictions_by_id
            ):
                continue
            else:
                prediction = predictions_by_id[instance.instance_id]
                system_prompt, user_prompt = build_c3_judge_messages(
                    instance, prediction.assistant_turns
                )
                expected_sha = compute_c3_judge_prompt_sha256(
                    system_prompt, user_prompt
                )
                record = C3JudgmentCheckpointRecord.model_validate(
                    section[instance.instance_id]
                )
                if prediction.empty_assistant_turns > 0:
                    expected_parsed = True
                    expected_correct = False
                else:
                    reparsed_verdict = parse_c3_judge_verdict(
                        record.raw_verdict_text, instance.language
                    )
                    expected_parsed = reparsed_verdict is not None
                    expected_correct = bool(reparsed_verdict)
                if (
                    record.instance_id != instance.instance_id
                    or record.language != instance.language
                    or record.subtask != instance.subtask
                    or record.judge_name != judge_name
                    or record.judge_model != manifest_entry.model
                    or record.judge_model_revision != manifest_entry.model_revision
                    or record.judge_identity_sha256 != manifest_entry.identity_sha256
                    or record.prediction_sha256 != prediction.prediction_sha256
                    or record.prompt_sha256 != expected_sha
                ):
                    raise ValueError(
                        f"Stale or mismatched judgment entry for {judge_name}/{instance.instance_id}; re-run --phase judge"
                    )
                elif (
                    prediction.empty_assistant_turns > 0
                    and record.raw_verdict_text != ""
                ):
                    raise ValueError(
                        f"Empty-prediction judgment for {instance.instance_id} must not carry LLM judge text"
                    )
                elif (
                    record.verdict_parsed != expected_parsed
                    or record.correct != expected_correct
                ):
                    raise ValueError(
                        f"Cached judgment verdict disagrees with raw_verdict_text for {instance.instance_id}"
                    )
                else:
                    verdicts_by_judge[judge_name][instance.instance_id] = record.correct
                    if not record.verdict_parsed:
                        unparseable_by_judge[judge_name] += 1
                    else:
                        pass

    automated_ids = {instance.instance_id for instance in automated_instances}
    loaded_failures = load_structured_judge_failures(
        resolved_output / "judge_failures.json"
    )
    failed_by_judge = {
        judge_name: {
            instance_id: reason
            for instance_id, reason in loaded_failures.get(judge_name, {}).items()
            if instance_id in automated_ids
            and instance_id not in verdicts_by_judge[judge_name]
        }
        for judge_name in ordered_names
    }
    saved_public_judges = [
        public_judge_from_manifest_entry(entry) for entry in saved_manifest.judges
    ]
    return C3JudgePhaseResult(
        authoritative_judge_names=tuple(ordered_names),
        authoritative_public_judges=saved_public_judges,
        prompt_bundle_sha256=bundle_sha256,
        verdicts_by_judge=verdicts_by_judge,
        unparseable_judgments_by_judge=dict(unparseable_by_judge),
        failed_judgments_by_judge={
            judge_name: entries
            for judge_name, entries in failed_by_judge.items()
            if entries
        },
    )
