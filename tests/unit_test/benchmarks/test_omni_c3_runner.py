# SPDX-License-Identifier: Apache-2.0
"""Multi-turn history, warmup isolation, checkpoint provenance, WAV export, and truncation unit tests for C3."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from pathlib import Path
from types import TracebackType

import aiohttp
import numpy as np
import pytest
import soundfile
from pydantic import JsonValue

from benchmarks.eval.benchmark_omni_c3 import main as run_c3_cli
from benchmarks.tasks.c3 import encode_audio_file_to_wav_base64, write_json_atomic
from benchmarks.tasks.c3_prompts import C3_EVALUATION_TEMPLATES
from tests.unit_test.fixtures.c3_fixtures import (
    build_pinned_synthetic_c3_dataset,
    build_synthetic_c3_dataset,
    build_valid_wav_base64,
)


class FakeHttpResponse:
    def __init__(self, status: int, body: dict[str, JsonValue]) -> None:
        self.status = status
        self.body_text = json.dumps(body, ensure_ascii=False)

    async def __aenter__(self) -> "FakeHttpResponse":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    async def text(self) -> str:
        return self.body_text


class FakeHttpSession:
    def __init__(self, state: dict[str, JsonValue], wav_base64: str) -> None:
        self.state = state
        self.wav_base64 = wav_base64

    async def __aenter__(self) -> "FakeHttpSession":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None

    def post(
        self,
        url: str,
        *,
        json: dict[str, JsonValue],
        headers: dict[str, str],
    ) -> FakeHttpResponse:
        assert "Content-Type" in headers
        if "8000" in url:
            call_index = int(self.state.get("model_call_count", 0)) + 1
            self.state["model_call_count"] = call_index
            recorded = self.state["model_payloads"]
            assert isinstance(recorded, list)
            recorded.append(json)
            assert "REF_SENTINEL" not in str(json)
            messages = json["messages"]
            assert isinstance(messages, list)
            first_user = messages[0]
            first_audio_b64 = ""
            if isinstance(first_user, dict) and isinstance(
                first_user.get("content"), list
            ):
                part = first_user["content"][0]
                if isinstance(part, dict) and isinstance(part.get("input_audio"), dict):
                    first_audio_b64 = str(part["input_audio"].get("data", ""))
                else:
                    pass
            else:
                pass
            if (
                self.state.get("poison_audio_b64")
                and first_audio_b64 == self.state["poison_audio_b64"]
            ):
                return FakeHttpResponse(400, {"error": "deterministic bad sample"})
            elif len(messages) == 5 and self.state.get("fail_turn_3"):
                self.state["fail_turn_3"] = False
                return FakeHttpResponse(400, {"error": "simulated failure"})
            else:
                turn_number = (len(messages) + 1) // 2
                prefix = str(self.state.get("reply_prefix", "Generated reply"))
                is_empty_sample = bool(self.state.get("empty_model_text")) or (
                    bool(self.state.get("empty_audio_b64"))
                    and first_audio_b64 == self.state["empty_audio_b64"]
                )
                text_reply = (
                    "   "
                    if is_empty_sample
                    else f"{prefix} #{call_index} round {turn_number}"
                )
                message: dict[str, JsonValue] = {
                    "role": "assistant",
                    "content": text_reply,
                }
                if "audio" in json.get("modalities", []):
                    if self.state.get("audio_mode") == "corrupt":
                        fake_bytes = b"\x01\x02\x03\x04" * 40
                        message["audio"] = {
                            "data": base64.b64encode(fake_bytes).decode("ascii"),
                            "transcript": "spoken",
                        }
                    elif self.state.get("audio_mode") == "valid":
                        message["audio"] = {
                            "data": self.wav_base64,
                            "transcript": "spoken",
                        }
                    else:
                        pass
                else:
                    pass
                return FakeHttpResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": message,
                                "finish_reason": self.state.get("model_finish", "stop"),
                            }
                        ]
                    },
                )
        elif "30002" in url and self.state.get("fail_judge_b"):
            return FakeHttpResponse(500, {"error": "judge B down"})
        else:
            self.state["judge_call_count"] = (
                int(self.state.get("judge_call_count", 0)) + 1
            )
            judge_messages = json["messages"]
            assert isinstance(judge_messages, list)
            user_prompt = str(judge_messages[-1]["content"])
            assert "REF_SENTINEL" in user_prompt
            if self.state.get("unparseable_judge"):
                verdict_text = "I am unsure and omit the required final marker."
            elif "最终答案" in user_prompt:
                verdict_text = "分析完成。\n**最终答案为：是。**"
            else:
                verdict_text = "Analysis complete.\n**The answer is: yes.**"
            return FakeHttpResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": verdict_text},
                            "finish_reason": self.state.get("judge_finish", "stop"),
                        }
                    ]
                },
            )


def install_fake_session(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, JsonValue]
) -> None:
    wav_base64 = build_valid_wav_base64()
    monkeypatch.setattr(
        "benchmarks.tasks.socialomni_protocol.RETRY_BACKOFF_BASE_SECONDS", 0.0
    )
    monkeypatch.setattr("benchmarks.tasks.c3.RETRY_BACKOFF_BASE_SECONDS", 0.0)

    def build_session(
        *,
        timeout: aiohttp.ClientTimeout | None = None,
        connector: aiohttp.BaseConnector | None = None,
        trust_env: bool = False,
    ) -> FakeHttpSession:
        assert timeout is not None and connector is not None
        assert isinstance(trust_env, bool)
        return FakeHttpSession(state, wav_base64)

    monkeypatch.setattr(aiohttp, "ClientSession", build_session)


def test_c3_warmup_isolation_and_results_markdown_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure warmup calls never overwrite measured checkpoints and RESULTS.md matches results_markdown_sha256."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_warmup", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_call_count": 0,
        "reply_prefix": "Call",
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judge.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "qwen3.8-27b",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 1,
                }
            ]
        },
    )
    output_dir = tmp_path / "warmup_out"
    rc = run_c3_cli(
        [
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(output_dir),
            "--allow-unverified-dataset",
            "--subtasks",
            "en/phonological_pause",
            "--max-samples-per-subtask",
            "1",
            "--model",
            "m1",
            "--base-url",
            "http://127.0.0.1:8000",
            "--warmup",
            "2",
            "--max-concurrency",
            "2",
            "--disable-tqdm",
            "--judge-config",
            str(judge_config),
        ]
    )
    assert rc == 0
    predictions = json.loads(
        (output_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert predictions["en/phonological_pause/0"]["final_answer"] == "Call #3 round 1"
    summary = json.loads((output_dir / "c3_results.json").read_text(encoding="utf-8"))
    report_sha = hashlib.sha256((output_dir / "RESULTS.md").read_bytes()).hexdigest()
    assert summary["results_markdown_sha256"] == report_sha


def test_c3_multiturn_dialogue_history_and_resume_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pure audio input isolation, 3-turn history threading, failure ledger, and checkpoint resume."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_multiturn", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "fail_turn_3": True,
        "model_finish": "stop",
        "judge_finish": "stop",
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judges.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "qwen3.8-27b",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 2,
                }
            ]
        },
    )
    output_dir = tmp_path / "out_resume"
    common_args = [
        "--dataset-root",
        str(dataset_root),
        "--output-dir",
        str(output_dir),
        "--allow-unverified-dataset",
        "--subtasks",
        "en/phonological_pause,zh/multiturn",
        "--max-samples-per-subtask",
        "1",
        "--model",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "--base-url",
        "http://127.0.0.1:8000",
        "--warmup",
        "0",
        "--disable-tqdm",
        "--judge-config",
        str(judge_config),
    ]
    assert run_c3_cli([*common_args, "--max-concurrency", "4"]) == 1
    assert (output_dir / "inference_failures.json").is_file()

    with pytest.raises(ValueError, match="different model, endpoint"):
        run_c3_cli(
            [
                *common_args,
                "--base-url",
                "http://127.0.0.1:8000/alt-route/v1",
            ]
        )

    assert run_c3_cli([*common_args, "--max-concurrency", "1"]) == 0
    assert not (output_dir / "inference_failures.json").exists()
    manifest = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["concurrency_history"] == [4, 1]

    recorded_payloads = state["model_payloads"]
    assert isinstance(recorded_payloads, list)
    five_message_calls = [
        body
        for body in recorded_payloads
        if isinstance(body, dict)
        and isinstance(body.get("messages"), list)
        and len(body["messages"]) == 5
    ]
    assert five_message_calls
    roles = [msg["role"] for msg in five_message_calls[-1]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]


def test_c3_multi_judge_identity_guard_and_roster_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject dropping required judges, mutating judge revision/thinking, or scoring a stale prompt bundle."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_roster", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "fail_judge_b": True,
        "model_finish": "stop",
        "judge_finish": "stop",
    }
    install_fake_session(monkeypatch, state)

    judge_a = {
        "name": "judge_a",
        "model": "qwen3.8-27b",
        "model_revision": "rev_a",
        "enable_thinking": False,
        "base_url": "http://127.0.0.1:30001/v1",
        "max_concurrency": 2,
    }
    judge_b = {
        "name": "judge_b",
        "model": "glm-4-32b",
        "model_revision": "rev_b",
        "base_url": "http://127.0.0.1:30002/v1",
        "max_concurrency": 2,
    }
    one_judge_cfg = tmp_path / "one_judge.json"
    two_judges_cfg = tmp_path / "two_judges.json"
    mutated_cfg = tmp_path / "mutated_judges.json"
    write_json_atomic(one_judge_cfg, {"judges": [judge_a]})
    write_json_atomic(two_judges_cfg, {"judges": [judge_a, judge_b]})
    write_json_atomic(
        mutated_cfg,
        {"judges": [{**judge_a, "model_revision": "rev_changed"}, judge_b]},
    )

    output_dir = tmp_path / "roster_out"
    base_args = [
        "--dataset-root",
        str(dataset_root),
        "--output-dir",
        str(output_dir),
        "--allow-unverified-dataset",
        "--subtasks",
        "en/phonological_pause",
        "--max-samples-per-subtask",
        "1",
        "--disable-tqdm",
    ]
    assert (
        run_c3_cli(
            [
                *base_args,
                "--phase",
                "generate",
                "--model",
                "m1",
                "--base-url",
                "http://127.0.0.1:8000",
                "--warmup",
                "0",
            ]
        )
        == 0
    )
    assert (
        run_c3_cli(
            [*base_args, "--phase", "judge", "--judge-config", str(two_judges_cfg)]
        )
        == 1
    )
    with pytest.raises(ValueError, match="omits previously required judge"):
        run_c3_cli(
            [*base_args, "--phase", "judge", "--judge-config", str(one_judge_cfg)]
        )
    with pytest.raises(ValueError, match="differs from saved judge_manifest.json"):
        run_c3_cli([*base_args, "--phase", "judge", "--judge-config", str(mutated_cfg)])

    state["fail_judge_b"] = False
    assert (
        run_c3_cli(
            [*base_args, "--phase", "judge", "--judge-config", str(two_judges_cfg)]
        )
        == 0
    )
    assert run_c3_cli([*base_args, "--phase", "score"]) == 0

    original_template = C3_EVALUATION_TEMPLATES["en"]["ambiguity_phonological_pause"]
    monkeypatch.setitem(
        C3_EVALUATION_TEMPLATES["en"],
        "ambiguity_phonological_pause",
        original_template + "\nUpdated rubric line.",
    )
    with pytest.raises(ValueError, match="prompt bundle differs"):
        run_c3_cli([*base_args, "--phase", "score"])


def test_c3_unverified_generation_provenance_and_orphan_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prevent promoting unverified generation runs to verified metrics and reject orphan checkpoints."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_prov", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {"model_payloads": []}
    install_fake_session(monkeypatch, state)
    judge_cfg = tmp_path / "j.json"
    write_json_atomic(
        judge_cfg,
        {
            "judges": [
                {
                    "name": "j1",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                }
            ]
        },
    )
    output_dir = tmp_path / "prov_out"
    assert (
        run_c3_cli(
            [
                f"--dataset-root={dataset_root}",
                f"--output-dir={output_dir}",
                "--allow-unverified-dataset",
                "--phase=generate",
                "--subtasks=en/phonological_pause",
                "--max-samples-per-subtask=1",
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
                "--disable-tqdm",
            ]
        )
        == 0
    )
    pinned_root, _ = build_pinned_synthetic_c3_dataset(
        tmp_path / "c3_pinned", monkeypatch, instances_with_audio_per_subtask=1
    )
    assert (
        run_c3_cli(
            [
                f"--dataset-root={pinned_root}",
                f"--output-dir={output_dir}",
                "--phase=judge",
                "--subtasks=en/phonological_pause",
                "--max-samples-per-subtask=1",
                f"--judge-config={judge_cfg}",
                "--disable-tqdm",
            ]
        )
        == 0
    )
    assert (
        run_c3_cli(
            [
                f"--dataset-root={pinned_root}",
                f"--output-dir={output_dir}",
                "--phase=score",
                "--subtasks=en/phonological_pause",
                "--max-samples-per-subtask=1",
            ]
        )
        == 0
    )
    summary = json.loads((output_dir / "c3_results.json").read_text(encoding="utf-8"))
    assert summary["dataset_identity"]["dataset_matches_expected_revision"] is False
    assert (
        summary["results"]["en"]["macro_metric_name"]
        == "c3_unverified_dataset_macro_accuracy"
    )

    (output_dir / "run.json").unlink()
    with pytest.raises(ValueError, match="orphan predictions.json"):
        run_c3_cli(
            [
                f"--dataset-root={pinned_root}",
                f"--output-dir={output_dir}",
                "--phase=generate",
                "--subtasks=en/phonological_pause",
                "--max-samples-per-subtask=1",
                "--model=m2",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
            ]
        )


def test_c3_human_generation_requires_audio_modality_and_valid_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject text-only or >44-byte non-WAV binary payloads when phonological generation is selected."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_human_guard", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "audio_mode": "corrupt",
        "model_finish": "stop",
    }
    install_fake_session(monkeypatch, state)
    output_dir = tmp_path / "human_guard_out"
    base_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--scope=subset",
        "--subtasks=en/phonological_generation",
        "--max-samples-per-subtask=1",
        "--disable-tqdm",
    ]
    with pytest.raises(ValueError, match="modalities text,audio"):
        run_c3_cli(
            [
                *base_args,
                "--phase=generate",
                "--modalities=text",
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
            ]
        )

    assert (
        run_c3_cli(
            [
                *base_args,
                "--modalities=text,audio",
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
            ]
        )
        == 1
    )
    failures = json.loads(
        (output_dir / "inference_failures.json").read_text(encoding="utf-8")
    )
    assert "WAV" in failures["en/phonological_generation/0"]


def test_c3_full_scope_split_judge_and_manual_annotation_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify split generate -> judge (rc=0) -> score workflow when human generation items are present."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_human_score", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "audio_mode": "valid",
        "model_finish": "stop",
    }
    install_fake_session(monkeypatch, state)
    judge_cfg = tmp_path / "j.json"
    write_json_atomic(
        judge_cfg,
        {
            "judges": [
                {
                    "name": "j1",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                }
            ]
        },
    )
    output_dir = tmp_path / "human_score_out"
    base_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--scope=subset",
        "--subtasks=en/phonological_pause,en/phonological_generation",
        "--max-samples-per-subtask=1",
        "--disable-tqdm",
    ]
    assert (
        run_c3_cli(
            [
                *base_args,
                "--phase=generate",
                "--modalities=text,audio",
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
            ]
        )
        == 0
    )
    assert run_c3_cli([*base_args, "--phase=judge", f"--judge-config={judge_cfg}"]) == 0
    assert run_c3_cli([*base_args, "--phase=score"]) == 1

    annotations_path = tmp_path / "manual_annotations.json"
    write_json_atomic(
        annotations_path,
        {
            "en/phonological_generation/0": {
                "correct": "The answer is: yes.",
                "annotator_id": "expert_1",
            }
        },
    )
    assert (
        run_c3_cli(
            [
                *base_args,
                "--phase=score",
                f"--manual-generation-annotations={annotations_path}",
            ]
        )
        == 0
    )


def test_c3_candidate_length_truncation_vs_judge_length_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accept candidate finish_reason='length' with truncated_instances count while rejecting truncated judges."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_trunc", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_finish": "length",
        "judge_finish": "length",
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judge_cfg.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "primary_judge",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 2,
                }
            ]
        },
    )
    output_dir = tmp_path / "trunc_out"
    base_args = [
        "--dataset-root",
        str(dataset_root),
        "--output-dir",
        str(output_dir),
        "--allow-unverified-dataset",
        "--subtasks",
        "en/phonological_pause",
        "--max-samples-per-subtask",
        "1",
        "--disable-tqdm",
    ]
    assert (
        run_c3_cli(
            [
                *base_args,
                "--model",
                "m1",
                "--base-url",
                "http://127.0.0.1:8000",
                "--warmup",
                "0",
                "--judge-config",
                str(judge_config),
            ]
        )
        == 1
    )
    assert not (output_dir / "inference_failures.json").exists()
    judge_failures = json.loads(
        (output_dir / "judge_failures.json").read_text(encoding="utf-8")
    )
    assert "truncated" in judge_failures["primary_judge"]["en/phonological_pause/0"]

    state["judge_finish"] = "eos"
    assert (
        run_c3_cli(
            [*base_args, "--phase", "judge", "--judge-config", str(judge_config)]
        )
        == 0
    )
    assert run_c3_cli([*base_args, "--phase", "score"]) == 0
    results = json.loads((output_dir / "c3_results.json").read_text(encoding="utf-8"))
    assert results["completed_instances"] == 1
    assert results["truncated_instances"] == 1


def test_c3_text_only_eos_finish_reason_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accept finish_reason='eos' on text-only C3 candidate and judge completions."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_eos", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_finish": "eos",
        "judge_finish": "eos",
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judge_eos.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "primary_judge",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 1,
                }
            ]
        },
    )
    output_dir = tmp_path / "eos_out"
    assert (
        run_c3_cli(
            [
                f"--dataset-root={dataset_root}",
                f"--output-dir={output_dir}",
                "--allow-unverified-dataset",
                "--subtasks=en/phonological_pause",
                "--max-samples-per-subtask=1",
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=1",
                f"--judge-config={judge_config}",
                "--disable-tqdm",
            ]
        )
        == 0
    )


def test_c3_resume_warmup_avoids_deterministic_failed_and_empty_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure resume warmup skips both failed pending items and cached empty-text items."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_warmup_resume", instances_with_audio_per_subtask=2
    )
    empty_path = dataset_root / "english/speech/ambiguity/phonological/pause/0.mp3"
    poison_path = dataset_root / "english/speech/ambiguity/phonological/pause/1.mp3"
    soundfile.write(
        str(empty_path),
        np.full(2400, 0.30, dtype=np.float32),
        24000,
        format="MP3",
    )
    soundfile.write(
        str(poison_path),
        np.full(2400, -0.25, dtype=np.float32),
        24000,
        format="MP3",
    )
    empty_b64 = encode_audio_file_to_wav_base64(empty_path)
    poison_b64 = encode_audio_file_to_wav_base64(poison_path)

    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "poison_audio_b64": poison_b64,
        "fail_turn_3": True,
    }
    install_fake_session(monkeypatch, state)
    output_dir = tmp_path / "warmup_resume_out"
    gen_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--phase=generate",
        "--subtasks=en/phonological_pause,zh/multiturn",
        "--max-samples-per-subtask=2",
        "--model=m1",
        "--base-url=http://127.0.0.1:8000",
        "--warmup=1",
        "--max-concurrency=1",
        "--disable-tqdm",
    ]
    assert run_c3_cli(gen_args) == 1
    state["empty_audio_b64"] = empty_b64
    predictions_first = json.loads(
        (output_dir / "predictions.json").read_text(encoding="utf-8")
    )
    predictions_first["en/phonological_pause/0"]["assistant_turns"] = [""]
    predictions_first["en/phonological_pause/0"]["final_answer"] = ""
    predictions_first["en/phonological_pause/0"]["empty_assistant_turns"] = 1
    predictions_first["en/phonological_pause/0"]["prediction_sha256"] = hashlib.sha256(
        b'[""]'
    ).hexdigest()
    write_json_atomic(output_dir / "predictions.json", predictions_first)

    assert run_c3_cli(gen_args) == 1
    predictions_second = json.loads(
        (output_dir / "predictions.json").read_text(encoding="utf-8")
    )
    failures_second = json.loads(
        (output_dir / "inference_failures.json").read_text(encoding="utf-8")
    )
    assert "zh/multiturn/0" in predictions_second
    assert set(failures_second) == {"en/phonological_pause/1"}


def test_c3_empty_model_text_scored_wrong_without_judge_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry empty automated model text 3 times, then score directly as wrong without calling LLM judges."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_empty_only", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_call_count": 0,
        "judge_call_count": 0,
        "empty_model_text": True,
        "unparseable_judge": False,
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judge_ok.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "primary_judge",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 1,
                }
            ]
        },
    )
    output_dir = tmp_path / "empty_only_out"
    base_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--subtasks=en/phonological_pause",
        "--max-samples-per-subtask=1",
        "--disable-tqdm",
    ]
    assert (
        run_c3_cli(
            [
                *base_args,
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
                f"--judge-config={judge_config}",
            ]
        )
        == 0
    )
    assert int(state["model_call_count"]) == 3
    assert int(state["judge_call_count"]) == 0
    assert run_c3_cli([*base_args, "--phase=score"]) == 0
    summary = json.loads((output_dir / "c3_results.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["empty_model_instances"] == 1
    assert summary["unparseable_judgments"] == 0
    assert summary["results"]["en"]["phenomena"]["phonological"]["mean_accuracy"] == 0.0


def test_c3_unparseable_judge_verdict_counted_as_wrong_after_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry unparseable STOP judge output 3 times, then score as wrong and report counts."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_unparseable_only", instances_with_audio_per_subtask=1
    )
    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_call_count": 0,
        "judge_call_count": 0,
        "empty_model_text": False,
        "unparseable_judge": True,
    }
    install_fake_session(monkeypatch, state)
    judge_config = tmp_path / "judge_unparseable.json"
    write_json_atomic(
        judge_config,
        {
            "judges": [
                {
                    "name": "primary_judge",
                    "model": "qwen3.8-27b",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "max_concurrency": 1,
                }
            ]
        },
    )
    output_dir = tmp_path / "unparseable_only_out"
    base_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--subtasks=en/phonological_pause",
        "--max-samples-per-subtask=1",
        "--disable-tqdm",
    ]
    assert (
        run_c3_cli(
            [
                *base_args,
                "--model=m1",
                "--base-url=http://127.0.0.1:8000",
                "--warmup=0",
                f"--judge-config={judge_config}",
            ]
        )
        == 0
    )
    assert int(state["model_call_count"]) == 1
    assert int(state["judge_call_count"]) == 3
    assert not (output_dir / "inference_failures.json").exists()
    assert not (output_dir / "judge_failures.json").exists()

    assert run_c3_cli([*base_args, "--phase=score"]) == 0
    summary = json.loads((output_dir / "c3_results.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["empty_model_instances"] == 0
    assert summary["unparseable_judgments"] == 1
    assert summary["unparseable_judgments_by_judge"] == {"primary_judge": 1}
    assert summary["results"]["en"]["phenomena"]["phonological"]["mean_accuracy"] == 0.0


def test_c3_resume_skips_warmup_when_all_cached_predictions_are_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skip warmup with an info log on resume when every cached prediction has empty assistant turns."""
    dataset_root = build_synthetic_c3_dataset(
        tmp_path / "c3_all_empty_resume", instances_with_audio_per_subtask=2
    )
    empty_path = dataset_root / "english/speech/ambiguity/phonological/pause/0.mp3"
    soundfile.write(
        str(empty_path),
        np.full(2400, 0.30, dtype=np.float32),
        24000,
        format="MP3",
    )
    empty_b64 = encode_audio_file_to_wav_base64(empty_path)

    state: dict[str, JsonValue] = {
        "model_payloads": [],
        "model_call_count": 0,
        "empty_audio_b64": empty_b64,
        "fail_turn_3": True,
    }
    install_fake_session(monkeypatch, state)
    output_dir = tmp_path / "all_empty_resume_out"
    gen_args = [
        f"--dataset-root={dataset_root}",
        f"--output-dir={output_dir}",
        "--allow-unverified-dataset",
        "--phase=generate",
        "--subtasks=en/phonological_pause,zh/multiturn",
        "--max-samples-per-subtask=1",
        "--model=m1",
        "--base-url=http://127.0.0.1:8000",
        "--max-concurrency=1",
        "--disable-tqdm",
    ]
    assert run_c3_cli([*gen_args, "--warmup=0"]) == 1
    assert set(
        json.loads((output_dir / "predictions.json").read_text(encoding="utf-8"))
    ) == {"en/phonological_pause/0"}

    state["model_call_count"] = 0
    caplog.set_level(logging.INFO, logger="benchmarks.tasks.c3")
    assert run_c3_cli([*gen_args, "--warmup=1"]) == 0
    assert "Skipping C3 resume warmup" in caplog.text
    assert int(state["model_call_count"]) == 3
    predictions_after = json.loads(
        (output_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert set(predictions_after) == {"en/phonological_pause/0", "zh/multiturn/0"}
