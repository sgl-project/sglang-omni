# SPDX-License-Identifier: Apache-2.0
"""MMMU benchmark case: answer parsing and request execution."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import aiohttp

from benchmarks.benchmarker.conditions import (
    fingerprint_fields,
    sampling_seed_field,
    warn_if_tail_percentile_is_thin,
)
from benchmarks.benchmarker.data import (
    RequestResult,
    finish_reason_from_server,
    raise_for_status,
)
from benchmarks.benchmarker.runner import (
    BenchmarkRunner,
    RunConfig,
    SendFn,
    resolve_warmup,
)
from benchmarks.benchmarker.utils import save_json_results
from benchmarks.dataset.mmmu import MMMUSample, load_mmmu_samples
from benchmarks.metrics.mmmu import compute_mmmu_metrics
from benchmarks.metrics.performance import compute_speed_metrics
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    compute_text_audio_consistency,
)
from benchmarks.tasks.chat_stream import consume_text_chat_stream

logger = logging.getLogger(__name__)

MULTI_CHOICE_INSTRUCTION = (
    "\nAnswer the following multiple-choice question. "
    "The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) "
    "where LETTER is one of the options. "
    "Think step by step before answering."
)


class MMMURecord(TypedDict):
    sample_id: str
    subject: str
    question_type: str
    expected: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    output_token_rate: float | None
    audio_duration_s: float | None
    predicted: str
    raw_response: str
    is_correct: bool
    is_success: bool
    is_unparseable: bool
    error: str


def _check_is_number(s: str) -> bool:
    try:
        float(s.replace(",", ""))
        return True
    except ValueError:
        return False


def _normalize_str(s: str) -> list[float | str]:
    """Normalize a string for open-ended answer comparison."""
    s = s.strip()
    if _check_is_number(s):
        return [round(float(s.replace(",", "")), 2)]
    return [s.lower()] if len(s) > 1 else [" " + s, s + " "]


def _extract_numbers(s: str) -> list[str]:
    """Extract all numbers (with commas, scientific notation, etc.) from *s*."""
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"
    return (
        re.findall(pattern_commas, s)
        + re.findall(pattern_scientific, s)
        + re.findall(pattern_simple, s)
    )


def _parse_open_answer_tag(response: str) -> str | None:
    """Try to extract the answer from an explicit 'Answer: ...' line.

    Supports formats like Answer: 42, Answer: MgS,
    Answer: \\boxed{13.0}.  Returns None when no match is found.
    """
    matches = re.findall(
        r"[Aa]nswer\s*:\s*\*?\*?\s*(.+)",
        response,
    )
    if not matches:
        return None
    raw = matches[-1].strip().rstrip(".")
    # Unwrap \boxed{...} if present
    boxed = re.search(r"\\boxed\{(.+?)\}", raw)
    if boxed:
        raw = boxed.group(1)
    # Strip surrounding ** (bold markdown)
    raw = raw.strip("*").strip()
    return raw if raw else None


def parse_open_response(response: str) -> list[float | str]:
    """Extract answer candidates from an open-ended model response.

    First tries to extract from an explicit Answer: ... line.
    Falls back to heuristic key-subresponse extraction.
    """
    # Fast path: explicit "Answer: ..."
    tag_answer = _parse_open_answer_tag(response)
    if tag_answer is not None:
        out: list = []
        out.extend(_normalize_str(tag_answer))
        for num in _extract_numbers(tag_answer):
            out.extend(_normalize_str(num))
        return list(dict.fromkeys(out))

    # Fallback: heuristic extraction
    def _get_key_subresponses(resp: str) -> list[str]:
        resp = resp.strip().strip(".").lower()
        subs = re.split(r"\.\s(?=[A-Z])|\n", resp)
        indicators = [
            "could be ",
            "so ",
            "is ",
            "thus ",
            "therefore ",
            "final ",
            "answer ",
            "result ",
        ]
        keys: list[str] = []
        for i, s in enumerate(subs):
            cands = indicators + ["="] if i == len(subs) - 1 else indicators
            shortest = None
            for ind in cands:
                if ind in s:
                    part = s.split(ind)[-1].strip()
                    if not shortest or len(part) < len(shortest):
                        shortest = part
            if shortest and shortest not in (":", ",", ".", "!", "?", ";", "'"):
                keys.append(shortest)
        return keys or [resp]

    key_resps = _get_key_subresponses(response)
    pred_list = key_resps.copy()
    for r in key_resps:
        pred_list.extend(_extract_numbers(r))
    out = []
    for x in pred_list:
        out.extend(_normalize_str(x))
    return list(dict.fromkeys(out))


def eval_open(gold: str | list[str], preds: list[float | str]) -> bool:
    """Check if any prediction matches the gold answer (fuzzy)."""
    if isinstance(gold, list):
        norm_answers: list = []
        for ans in gold:
            norm_answers.extend(_normalize_str(ans))
    else:
        norm_answers = _normalize_str(gold)
    for p in preds:
        if isinstance(p, str):
            for na in norm_answers:
                if isinstance(na, str) and na in p:
                    return True
        else:
            if p in norm_answers:
                return True
    return False


def parse_multi_choice_response(
    response: str,
    all_choices: list[str],
    index2ans: dict[str, str],
) -> tuple[str, bool]:
    """Extract a single answer letter from the model response.

    Priority: Answer: X, then (A), then a space-padded letter, then the option text, with the last occurrence breaking ties.
    Returns (choice, is_unparseable); a response that names no option returns an empty choice, which scores as wrong.
    An option quoted at the start of a line, such as "B. Black.", counts as a space-padded letter.
    """
    # note (ratish): a lowercase letter counts only when no word follows it, so the article in "Answer: a dog" is not read as A.
    answer_matches = re.findall(
        r"[Aa]nswer\s*:\s*\*?\*?\s*\(?([A-Z]|[a-z](?![\w ]))\)?", response
    )
    if answer_matches:
        candidate = answer_matches[-1].upper()
        if candidate in all_choices:
            return candidate, False
        else:
            pass
    else:
        pass

    for char in (",", ".", "!", "?", ";", ":", "'"):
        response = response.strip(char)
    response = " " + response + " "

    candidates: list[str] = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
    if not candidates:
        quoted_option = rf"^\s*([{''.join(all_choices)}])(?:\.(?!\S)[^.\n]*| $)"
        quoted_letters = re.findall(quoted_option, response, re.MULTILINE)
        if quoted_letters[-len(all_choices) :] == all_choices:
            # note (sakura657): a full option list with no option quoted after it restates the question.
            pass
        else:
            # note (sakura657): only the letter is kept, so the article in "B. A coconut tree." is not read as A.
            response = re.sub(quoted_option, r" \1 ", response, flags=re.MULTILINE)
        for choice in all_choices:
            if f" {choice} " in response:
                candidates.append(choice)
    if not candidates and len(response.split()) > 5:
        for idx, ans in index2ans.items():
            if ans and ans.lower() in response.lower():
                candidates.append(idx)
    if not candidates:
        # note (ratish): a random letter credits a guess, and with one seed per run each guess
        # depends on how many answers before it went unparsed.
        return "", True
    if len(candidates) == 1:
        return candidates[0], False

    starts: list[int] = []
    for can in candidates:
        pos = response.rfind(f"({can})")
        if pos == -1:
            pos = response.rfind(f" {can} ")
        if pos == -1 and index2ans.get(can):
            pos = response.lower().rfind(index2ans[can].lower())
        starts.append(pos)
    return candidates[max(range(len(candidates)), key=starts.__getitem__)], False


def make_mmmu_send_fn(
    model_name: str,
    api_url: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int | None = None,
    enable_audio: bool = False,
    audio_dir: str | None = None,
    stream: bool = False,
) -> SendFn:
    """Return a *send_fn* that sends an MMMUSample to /v1/chat/completions.

    Uses the sglang-omni request format with a top-level images field.
    When *enable_audio* is False (default), requests text-only output.
    When True, requests ["text", "audio"] modalities, decodes the
    audio response, saves it as a WAV file under *audio_dir*, and stores
    the path in RequestResult.wav_path.
    """
    if stream and enable_audio:
        raise ValueError("Streaming MMMU supports text output only")
    else:
        pass
    modalities = ["text", "audio"] if enable_audio else ["text"]
    if enable_audio:
        import soundfile as sf

    async def send_fn(
        session: aiohttp.ClientSession, sample: MMMUSample
    ) -> RequestResult:
        result = RequestResult(
            request_id=sample.sample_id,
            text=sample.prompt[:60],
        )

        payload: dict = {
            "model": model_name,
            "messages": [{"role": "user", "content": sample.prompt}],
            "images": list(sample.image_data_uris),
            "modalities": modalities,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
            **sampling_seed_field(seed),
        }
        if enable_audio:
            payload["audio"] = {"format": "wav"}

        start_time = time.perf_counter()
        try:
            async with session.post(api_url, json=payload) as response:
                await raise_for_status(response, result)
                if stream:
                    await consume_text_chat_stream(response, result, start_time)
                    return result
                else:
                    body = await response.json()

            message = body.get("choices", [{}])[0].get("message", {})
            content = message.get("content", "")
            result.text = content or ""
            result.finish_reason = finish_reason_from_server(
                body.get("choices", [{}])[0].get("finish_reason")
            )

            if enable_audio and audio_dir:
                audio_obj = message.get("audio")
                if audio_obj is None:
                    result.error = "No audio in response"
                    return result
                audio_b64 = audio_obj.get("data", "")
                if not audio_b64:
                    result.error = "Empty audio data in response"
                    return result
                wav_path = os.path.join(audio_dir, f"{sample.sample_id}.wav")
                with open(wav_path, "wb") as f:
                    f.write(base64.b64decode(audio_b64))
                result.wav_path = wav_path

                wav_info = sf.info(wav_path)
                result.audio_duration_s = round(wav_info.duration, 4)

            result.is_success = True

            usage = body.get("usage", {})
            if usage:
                result.prompt_tokens = usage.get("prompt_tokens", 0)
                result.completion_tokens = usage.get("completion_tokens", 0)

            elapsed = time.perf_counter() - start_time
            result.engine_time_s = elapsed
            if result.audio_duration_s > 0:
                result.rtf = elapsed / result.audio_duration_s
            if result.completion_tokens > 0 and result.engine_time_s > 0:
                result.tok_per_s = result.completion_tokens / result.engine_time_s
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            result.error = str(exc)
        finally:
            result.latency_s = time.perf_counter() - start_time

        return result

    return send_fn


def build_mmmu_result_records(
    samples: list[MMMUSample],
    results: list[RequestResult],
) -> list[MMMURecord]:
    """Parse responses into persisted per-sample records."""
    assert len(samples) == len(
        results
    ), f"Sample/result count mismatch: {len(samples)} samples vs {len(results)} results"

    per_sample: list[MMMURecord] = []

    for sample, result in zip(samples, results):
        record: MMMURecord = {
            "sample_id": sample.sample_id,
            "subject": sample.subject,
            "question_type": sample.question_type,
            "expected": sample.answer,
            "latency_s": round(result.latency_s, 4),
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "output_token_rate": (
                round(result.tok_per_s, 1) if result.tok_per_s > 0 else None
            ),
            "audio_duration_s": (
                round(result.audio_duration_s, 4)
                if result.audio_duration_s > 0
                else None
            ),
            "predicted": "",
            "raw_response": result.error,
            "is_correct": False,
            "is_success": False,
            "is_unparseable": False,
            "error": result.error,
        }

        if result.is_success:
            gold = sample.answer
            is_unparseable = False
            if (
                sample.question_type == "multiple-choice"
                and sample.all_choices
                and sample.index2ans
            ):
                predicted, is_unparseable = parse_multi_choice_response(
                    result.text,
                    sample.all_choices,
                    sample.index2ans,
                )
                if is_unparseable:
                    logger.debug(
                        f"MMMU answer unparseable for sample {sample.sample_id}"
                    )
                else:
                    pass
                is_correct = gold is not None and predicted == gold
            else:
                parsed_list = parse_open_response(result.text)
                is_correct = gold is not None and eval_open(gold, parsed_list)
                predicted = ", ".join(map(str, parsed_list))

            record.update(
                predicted=predicted,
                raw_response=result.text,
                is_correct=is_correct,
                is_success=True,
                is_unparseable=is_unparseable,
                error="",
            )

        per_sample.append(record)

    return per_sample


# note (wilsonzheng0327): the CI tests that request speech still call this; it leaves when the talker moves onto the benchmark CLI.
@dataclass
class MMMUEvalConfig:
    model: str
    base_url: str | None = None
    host: str = "localhost"
    port: int = 8000
    max_samples: int | None = None
    max_tokens: int = 2048
    temperature: float = 0.0
    seed: int | None = None
    record_fingerprint: bool = False
    output_dir: str | None = None
    max_concurrency: int = 1
    warmup: int | None = None
    request_rate: float = float("inf")
    disable_tqdm: bool = False
    enable_audio: bool = False
    stream: bool = False
    asr_device: str = "cuda:0"
    asr_concurrency: int = DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
    lang: str = "en"
    repo_id: str | None = None
    prompt_override: str | None = None
    timeout_s: int = 300


async def run_mmmu_eval(
    config: MMMUEvalConfig,
    *,
    compute_wer: bool = True,
) -> dict:
    """Run full MMMU evaluation and return results dict.

    Returns a dict with keys: summary, speed, config,
    per_sample, and wer (only when enable_audio is True).
    """
    base_url = config.base_url or f"http://{config.host}:{config.port}"
    api_url = f"{base_url}/v1/chat/completions"

    samples = load_mmmu_samples(
        config.max_samples,
        repo_id=config.repo_id,
        instruction_override=config.prompt_override,
    )
    logger.info(f"Prepared {len(samples)} MMMU samples")

    audio_dir: str | None = None
    if config.enable_audio and config.output_dir:
        audio_dir = str(Path(config.output_dir) / "audio")
        Path(audio_dir).mkdir(parents=True, exist_ok=True)

    send_fn = make_mmmu_send_fn(
        config.model,
        api_url,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        seed=config.seed,
        enable_audio=config.enable_audio,
        stream=config.stream,
        audio_dir=audio_dir,
    )

    runner = BenchmarkRunner(
        RunConfig(
            max_concurrency=config.max_concurrency,
            request_rate=config.request_rate,
            warmup=config.warmup,
            disable_tqdm=config.disable_tqdm,
            timeout_s=config.timeout_s,
        )
    )
    request_results = await runner.run(samples, send_fn)

    per_sample = build_mmmu_result_records(samples, request_results)
    summary = compute_mmmu_metrics(per_sample)
    speed_metrics = compute_speed_metrics(
        request_results, wall_clock_s=runner.wall_clock_s
    )
    warn_if_tail_percentile_is_thin(len(request_results))

    config_dict = {
        "model": config.model,
        "base_url": base_url,
        "max_samples": config.max_samples,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "seed": config.seed,
        "max_concurrency": config.max_concurrency,
        "warmup": resolve_warmup(config.warmup, config.max_concurrency),
        "request_rate": config.request_rate,
        "wall_clock_s": runner.wall_clock_s,
        "enable_audio": config.enable_audio,
        "stream": config.stream,
        "asr_concurrency": config.asr_concurrency,
        **fingerprint_fields(config.record_fingerprint, base_url),
    }

    results = {
        "summary": summary,
        "speed": speed_metrics,
        "config": config_dict,
        "per_sample": per_sample,
    }

    if config.enable_audio and compute_wer:
        results["wer"] = compute_text_audio_consistency(
            request_results,
            config.lang,
            config.asr_device,
            asr_concurrency=config.asr_concurrency,
        )

    if config.output_dir:
        save_json_results(results, config.output_dir, "mmmu_results.json")

    return results
