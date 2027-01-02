# SPDX-License-Identifier: Apache-2.0
"""HTTP protocol helpers for the SocialOmni benchmark."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import soundfile
from pydantic import JsonValue

from benchmarks.benchmarker.data import FinishReason, RequestResult
from benchmarks.dataset.socialomni import SocialOmniLevel1Sample, SocialOmniLevel2Sample
from benchmarks.metrics.socialomni import validate_judge_names

RETRYABLE_STATUS = frozenset({408, 429})
RETRY_BACKOFF_BASE_SECONDS: float = 2.0
# note (Teery): reasoning judges may use hidden tokens before emitting a score.
JUDGE_MAX_TOKENS = 8192
JUDGE_PARSE_ATTEMPTS = 3
LEVEL1_MAX_TOKENS = 256
LEVEL2_WHEN_MAX_TOKENS = 32
LEVEL2_RESPONSE_MAX_TOKENS = 256


@dataclass(frozen=True)
class JudgeSpec:
    name: str
    model: str
    base_url: str
    api_key_env: str | None
    max_concurrency: int
    model_revision: str | None = None
    enable_thinking: bool | None = None
    temperature: float | None = 0.0
    max_tokens: int = JUDGE_MAX_TOKENS
    reasoning_effort: str | None = None
    include_modalities: bool | None = None


def public_judge_record(judge: JudgeSpec) -> dict[str, JsonValue]:
    """Serialize judge metadata without persisting endpoint paths or credentials."""
    parts = urlsplit(judge.base_url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    else:
        pass
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    else:
        pass
    record: dict[str, JsonValue] = {
        "name": judge.name,
        "model": judge.model,
        "base_url": urlunsplit((parts.scheme, host, "", "", "")),
        "api_key_env": judge.api_key_env,
        "max_concurrency": judge.max_concurrency,
    }
    if judge.model_revision is not None:
        record["model_revision"] = judge.model_revision
    else:
        pass
    if judge.enable_thinking is not None:
        record["enable_thinking"] = judge.enable_thinking
    else:
        pass
    if judge.temperature != 0.0:
        record["temperature"] = judge.temperature
    else:
        pass
    if judge.max_tokens != JUDGE_MAX_TOKENS:
        record["max_tokens"] = judge.max_tokens
    else:
        pass
    if judge.reasoning_effort is not None:
        record["reasoning_effort"] = judge.reasoning_effort
    else:
        pass
    if judge.include_modalities is not None:
        record["include_modalities"] = judge.include_modalities
    else:
        pass
    return record


def validate_endpoint_url(base_url: str) -> None:
    try:
        parts = urlsplit(base_url)
        valid = (
            parts.scheme in ("http", "https")
            and bool(parts.hostname)
            and (parts.port is None or 1 <= parts.port <= 65535)
            and parts.username is None
            and parts.password is None
            and not parts.query
            and not parts.fragment
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            "base_url must be an HTTP(S) URL with a valid host and port, "
            "without userinfo, query or fragment"
        )


def chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return (
        f"{base}/chat/completions"
        if base.endswith("/v1")
        else f"{base}/v1/chat/completions"
    )


def load_judge_config(
    path: str | Path,
    *,
    expected_names: tuple[str, ...] | None = None,
    default_max_tokens: int = JUDGE_MAX_TOKENS,
    allow_extended_fields: bool = False,
) -> list[JudgeSpec]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"judges"}:
        raise ValueError("judge config must be a JSON object with only 'judges'")
    else:
        rows = payload.get("judges")
    if not isinstance(rows, list) or not rows:
        raise ValueError("judge config must contain at least one judge")
    elif expected_names is not None and len(rows) != len(expected_names):
        raise ValueError(
            f"judge config must contain exactly {len(expected_names)} judges"
        )
    else:
        pass
    allowed = {
        "name",
        "model",
        "base_url",
        "api_key_env",
        "max_concurrency",
    }
    if allow_extended_fields:
        allowed |= {
            "model_revision",
            "enable_thinking",
            "temperature",
            "max_tokens",
        }
    else:
        allowed |= {"enable_thinking", "reasoning_effort", "include_modalities"}
    judges: list[JudgeSpec] = []
    seen_names: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError(f"judges[{index}] has invalid fields")
        else:
            pass
        for field_name in ("name", "model", "base_url"):
            if not isinstance(row.get(field_name), str) or not row[field_name].strip():
                raise ValueError(f"judges[{index}].{field_name} must be non-empty")
            else:
                pass
        judge_name = row["name"].strip()
        if judge_name in seen_names:
            raise ValueError(f"Duplicate judge name: {judge_name!r}")
        else:
            seen_names.add(judge_name)
        concurrency = row.get("max_concurrency", 1)
        validate_endpoint_url(row["base_url"].strip())
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError(f"judges[{index}].max_concurrency must be >= 1")
        else:
            pass
        api_key_env = row.get("api_key_env")
        if api_key_env is not None and (
            not isinstance(api_key_env, str)
            or not api_key_env
            or api_key_env != api_key_env.strip()
        ):
            raise ValueError(
                f"judges[{index}].api_key_env must be a non-empty string "
                "without surrounding whitespace, or null"
            )
        else:
            pass
        model_revision = row.get("model_revision")
        if model_revision is not None and (
            not isinstance(model_revision, str) or not model_revision.strip()
        ):
            raise ValueError(
                f"judges[{index}].model_revision must be a non-empty string or null"
            )
        else:
            pass
        enable_thinking = row.get("enable_thinking")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError(
                f"judges[{index}].enable_thinking must be a boolean or null"
            )
        else:
            pass
        reasoning_effort = row.get("reasoning_effort")
        if reasoning_effort is not None and (
            not isinstance(reasoning_effort, str)
            or not reasoning_effort.strip()
            or reasoning_effort != reasoning_effort.strip()
        ):
            raise ValueError(
                f"judges[{index}].reasoning_effort must be a non-empty string or null"
            )
        else:
            pass
        include_modalities = row.get("include_modalities")
        if include_modalities is not None and type(include_modalities) is not bool:
            raise ValueError(
                f"judges[{index}].include_modalities must be boolean or null"
            )
        else:
            pass
        temperature = row.get("temperature", 0.0)
        if temperature is not None and (
            type(temperature) not in (int, float)
            or not math.isfinite(float(temperature))
            or not (0.0 <= float(temperature) <= 2.0)
        ):
            raise ValueError(
                f"judges[{index}].temperature must be between 0.0 and 2.0, or null"
            )
        else:
            pass
        max_tokens = row.get("max_tokens", default_max_tokens)
        if type(max_tokens) is not int or max_tokens < 16:
            raise ValueError(f"judges[{index}].max_tokens must be an int >= 16")
        else:
            pass
        judges.append(
            JudgeSpec(
                name=judge_name,
                model=row["model"].strip(),
                base_url=row["base_url"].strip(),
                api_key_env=api_key_env,
                max_concurrency=concurrency,
                model_revision=(
                    model_revision.strip() if isinstance(model_revision, str) else None
                ),
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                include_modalities=include_modalities,
                temperature=float(temperature) if temperature is not None else None,
                max_tokens=max_tokens,
            )
        )
    if not allow_extended_fields and expected_names is None:
        validate_judge_names([judge.name for judge in judges])
    elif expected_names is not None and {judge.name for judge in judges} != set(
        expected_names
    ):
        raise ValueError(f"judge names must be exactly {expected_names}")
    else:
        pass
    return judges


def _headers(api_key_env: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        token = os.environ.get(api_key_env)
        if not token:
            raise RuntimeError(
                f"API key environment variable is not set: {api_key_env}"
            )
        headers["Authorization"] = f"Bearer {token}"
    return headers


def validate_judge_credentials(judges: Sequence[JudgeSpec]) -> None:
    """Fail before model inference when a configured judge credential is absent."""
    for judge in judges:
        _headers(judge.api_key_env)


def extract_response_text_and_audio(
    body: dict[str, Any], *, allow_audio_output: bool = False
) -> tuple[str, bytes | None]:
    if "error" in body:
        raise ValueError("response contains an error")
    else:
        pass
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("choices must be a non-empty list")
    elif not isinstance(choices[0], dict):
        raise ValueError("choices[0] must be an object")
    else:
        message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("choices[0].message must be an object")
    else:
        pass

    audio_bytes: bytes | None = None
    audio_transcript = ""
    if allow_audio_output:
        audio_block = message.get("audio")
        if isinstance(audio_block, dict):
            transcript_raw = audio_block.get("transcript")
            if isinstance(transcript_raw, str):
                audio_transcript = transcript_raw.strip()
            else:
                pass
            audio_data = audio_block.get("data")
            if audio_data is not None:
                if not isinstance(audio_data, str) or not audio_data.strip():
                    raise ValueError(
                        "message.audio.data must be a non-empty base64 string"
                    )
                else:
                    try:
                        audio_bytes = base64.b64decode(audio_data, validate=True)
                    except (binascii.Error, ValueError):
                        raise ValueError(
                            "message.audio.data failed base64 decoding"
                        ) from None
            else:
                pass
        else:
            pass
    else:
        pass

    content = message.get("content")
    if isinstance(content, str):
        text_value = content.strip()
        return (
            text_value if text_value or not allow_audio_output else audio_transcript
        ), audio_bytes
    elif isinstance(content, list):
        if any(
            not isinstance(part, dict)
            or part.get("type") != "text"
            or not isinstance(part.get("text"), str)
            for part in content
        ):
            raise ValueError("message content parts must contain text strings")
        else:
            joined = "\n".join(part["text"].strip() for part in content).strip()
            return (
                joined if joined or not allow_audio_output else audio_transcript
            ), audio_bytes
    elif (
        allow_audio_output
        and content is None
        and (audio_transcript or audio_bytes is not None)
    ):
        return audio_transcript, audio_bytes
    else:
        raise ValueError("message content must be a string or a list of text parts")


def validate_wav_container_bytes(audio_bytes: bytes) -> float:
    try:
        info = soundfile.info(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise ValueError(
            f"Generated audio is not a valid WAV container: {exc}"
        ) from None
    if info.format != "WAV" or info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("Generated audio must be a non-empty WAV container")
    else:
        return float(info.frames) / float(info.samplerate)


async def request_chat_completion(
    session: aiohttp.ClientSession,
    *,
    api_url: str,
    payload: dict[str, Any],
    request_id: str,
    api_key_env: str | None = None,
    max_attempts: int = 3,
    allow_length_finish: bool = False,
    allow_eos_finish: bool = False,
    allow_audio_output: bool = False,
    save_audio_path: Path | None = None,
    attempt_records: list[dict[str, Any]] | None = None,
) -> RequestResult:
    """Send a chat completion, retrying transient errors up to max_attempts."""
    request_started = time.perf_counter()
    last = RequestResult(request_id=request_id, error="not attempted")
    enable_audio_parsing = allow_audio_output or save_audio_path is not None

    def finish(result: RequestResult) -> RequestResult:
        if attempt_records is not None:
            elapsed = time.perf_counter() - attempt_started
            physical = replace(
                result,
                request_id=f"{request_id}:http:{attempt + 1}",
                latency_s=elapsed,
                engine_time_s=elapsed if result.is_success else 0.0,
                tok_per_s=result.completion_tokens / elapsed if elapsed else 0.0,
            )
            attempt_records.append(asdict(physical))
        return result

    for attempt in range(max_attempts):
        attempt_started = time.perf_counter()
        try:
            async with session.post(
                api_url, json=payload, headers=_headers(api_key_env)
            ) as response:
                raw = await response.text()
                if response.status >= 400:
                    last = RequestResult(
                        request_id=request_id,
                        latency_s=time.perf_counter() - request_started,
                        error=f"HTTP {response.status}: {raw[:2000]}",
                    )
                    retry = (
                        response.status in RETRYABLE_STATUS
                        or 500 <= response.status < 600
                    )
                else:
                    try:
                        body = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        last = RequestResult(
                            request_id=request_id,
                            latency_s=time.perf_counter() - request_started,
                            error=f"invalid JSON response: {exc}: {raw[:1000]}",
                        )
                        retry = True
                    else:
                        if not isinstance(body, dict):
                            last = RequestResult(
                                request_id=request_id,
                                latency_s=time.perf_counter() - request_started,
                                error=f"invalid JSON response object: {raw[:1000]}",
                            )
                            retry = True
                        else:
                            try:
                                text, audio_bytes = extract_response_text_and_audio(
                                    body, allow_audio_output=enable_audio_parsing
                                )
                            except ValueError as exc:
                                return finish(
                                    RequestResult(
                                        request_id=request_id,
                                        latency_s=time.perf_counter() - request_started,
                                        error=f"invalid completion response: {exc}",
                                    )
                                )
                            raw_finish_reason = body["choices"][0].get("finish_reason")
                            if raw_finish_reason == "eos" and allow_eos_finish:
                                finish_reason = FinishReason.STOP
                            else:
                                try:
                                    finish_reason = FinishReason(raw_finish_reason)
                                except ValueError:
                                    finish_reason = FinishReason.UNKNOWN
                            usage = body.get("usage")
                            if usage is None:
                                usage = {}
                            else:
                                pass
                            try:
                                if not isinstance(usage, dict):
                                    raise ValueError("usage must be an object")
                                else:
                                    pass
                                prompt_tokens = usage.get("prompt_tokens", 0)
                                completion_tokens = usage.get("completion_tokens", 0)
                                for count in (prompt_tokens, completion_tokens):
                                    if type(count) is not int or count < 0:
                                        raise ValueError(
                                            "token counts must be non-negative integers"
                                        )
                                    else:
                                        pass
                            except (TypeError, ValueError, OverflowError) as exc:
                                return finish(
                                    RequestResult(
                                        request_id=request_id,
                                        text=text,
                                        finish_reason=finish_reason,
                                        latency_s=time.perf_counter() - request_started,
                                        error=f"invalid token usage: {exc}",
                                    )
                                )
                            audio_duration_s = 0.0
                            saved_wav_path = ""
                            if audio_bytes is not None:
                                try:
                                    audio_duration_s = validate_wav_container_bytes(
                                        audio_bytes
                                    )
                                except ValueError as exc:
                                    if save_audio_path is not None:
                                        return finish(
                                            RequestResult(
                                                request_id=request_id,
                                                text=text,
                                                finish_reason=finish_reason,
                                                latency_s=time.perf_counter()
                                                - request_started,
                                                error=str(exc),
                                            )
                                        )
                                    else:
                                        audio_duration_s = 0.0
                                if save_audio_path is not None:
                                    save_audio_path.parent.mkdir(
                                        parents=True, exist_ok=True
                                    )
                                    save_audio_path.write_bytes(audio_bytes)
                                    saved_wav_path = str(save_audio_path)
                                else:
                                    pass
                            else:
                                pass
                            elapsed = time.perf_counter() - request_started
                            truncated_error = (
                                finish_reason == FinishReason.LENGTH
                                and not allow_length_finish
                            )
                            return finish(
                                RequestResult(
                                    request_id=request_id,
                                    text=text,
                                    is_success=not truncated_error,
                                    finish_reason=finish_reason,
                                    audio_duration_s=audio_duration_s,
                                    wav_path=saved_wav_path,
                                    error=(
                                        "Completion truncated at the output token limit"
                                        if truncated_error
                                        else ""
                                    ),
                                    latency_s=elapsed,
                                    engine_time_s=elapsed,
                                    tok_per_s=(
                                        completion_tokens / elapsed if elapsed else 0.0
                                    ),
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=completion_tokens,
                                )
                            )
        except RuntimeError as exc:
            return finish(
                RequestResult(
                    request_id=request_id,
                    latency_s=time.perf_counter() - request_started,
                    error=str(exc),
                )
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last = RequestResult(
                request_id=request_id,
                latency_s=time.perf_counter() - request_started,
                error=f"{type(exc).__name__}: {exc}",
            )
            retry = True
        finish(last)
        if not retry or attempt + 1 == max_attempts:
            return last
        else:
            sleep_seconds = (
                RETRY_BACKOFF_BASE_SECONDS**attempt
                if RETRY_BACKOFF_BASE_SECONDS > 0.0
                else 0.0
            )
            await asyncio.sleep(sleep_seconds)
    return last


def parse_choice(text: str, choices: Sequence[str]) -> str:
    content = (text or "").strip().upper()
    alphabet = "".join(re.escape(choice) for choice in choices)
    match = re.fullmatch(
        rf"(?:(?:ANSWER|CHOICE)\s*(?:IS|:)?\s*)?([{alphabet}])[.)]?", content
    ) or re.fullmatch(rf"\\?BOXED\s*\{{\s*([{alphabet}])\s*\}}", content)
    return match.group(1) if match else ""


def build_level1_result_records(
    samples: Sequence[SocialOmniLevel1Sample], results: Sequence[RequestResult]
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": sample.sample_id,
            "gold_answer": sample.gold_answer,
            "predicted_answer": (
                parse_choice(result.text.strip().splitlines()[-1], ("A", "B", "C", "D"))
                if result.is_success and result.text.strip()
                else ""
            ),
            "visibility": sample.visibility,
            "is_success": result.is_success,
            "raw_response": result.text,
            "request": asdict(result),
        }
        for sample, result in zip(samples, results, strict=True)
    ]


def parse_when(text: str) -> str:
    choice = parse_choice(text, ("A", "B"))
    if choice:
        return "YES" if choice == "A" else "NO"
    normalized = (text or "").strip().upper()
    return normalized if normalized in {"YES", "NO"} else ""


def parse_judge_score(text: str) -> int | None:
    values = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", text or "")
    if len(values) != 1 or values[0] not in {"0", "25", "50", "75", "100"}:
        return None
    return int(values[0])


def build_level1_prompt(sample: SocialOmniLevel1Sample) -> str:
    options = "\n".join(
        f"{letter}. {option}"
        for letter, option in zip(("A", "B", "C", "D"), sample.options, strict=True)
    )
    return (
        f"{sample.question}\n{options}\nUse the video and its audio. "
        "Reply on the last line as Answer: X, where X is A, B, C, or D."
    )


def build_when_prompt(sample: SocialOmniLevel2Sample) -> str:
    return (
        f"Target participant: {sample.target_participant}\n{sample.question_when}\n"
        "A. YES\nB. NO\nUse only the provided audio-video prefix. "
        "Reply exactly as Answer: A or Answer: B."
    )


def build_response_prompt(sample: SocialOmniLevel2Sample) -> str:
    return (
        f"Target participant: {sample.target_participant}\n{sample.question_how}\n"
        "Use only the provided audio-video prefix. Return only the participant's next utterance."
    )


def build_judge_prompt(sample: SocialOmniLevel2Sample, candidate: str) -> str:
    return (
        "Score the candidate continuation for contextual fit, target-role consistency, "
        "intent correctness, and key information completeness. Choose exactly one score "
        "from {0, 25, 50, 75, 100}. Output only the score.\n\n"
        f"Target participant:\n{sample.target_participant}\n\n"
        f"Reference context:\n{sample.reference_context}\n\n"
        f"Reference continuation:\n{sample.reference_response}\n\n"
        f"Candidate continuation:\n{candidate}"
    )


def model_payload(
    model: str, prompt: str, video_path: str, max_tokens: int
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "videos": [video_path],
        "use_audio_in_video": True,
        "modalities": ["text"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }


def judge_payload(
    judge: JudgeSpec,
    prompt: str,
    *,
    system_prompt: str | None = None,
    socialomni: bool = False,
) -> dict[str, JsonValue]:
    messages: list[dict[str, JsonValue]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    else:
        pass
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, JsonValue] = {
        "model": judge.model,
        "messages": messages,
        "max_tokens": judge.max_tokens,
        "stream": False,
    }
    if judge.temperature is not None:
        payload["temperature"] = judge.temperature
    else:
        pass
    if socialomni:
        payload["top_p"] = 1.0
        if judge.include_modalities:
            payload["modalities"] = ["text"]
        else:
            pass
        if judge.reasoning_effort is not None:
            payload["reasoning_effort"] = judge.reasoning_effort
        else:
            pass
        if judge.enable_thinking is not None:
            payload["enable_thinking"] = judge.enable_thinking
        else:
            pass
    elif judge.enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": judge.enable_thinking}
    else:
        pass
    return payload


def make_level1_send_fn(model: str, base_url: str):
    async def send(
        session: aiohttp.ClientSession, sample: SocialOmniLevel1Sample
    ) -> RequestResult:
        return await request_chat_completion(
            session,
            api_url=chat_completions_url(base_url),
            payload=model_payload(
                model,
                build_level1_prompt(sample),
                sample.video_path,
                LEVEL1_MAX_TOKENS,
            ),
            request_id=sample.sample_id,
        )

    return send
