# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

from scripts import voxcpm_retraction_check
from scripts.voxcpm_retraction_check import compare_waveforms, main


def test_retraction_cli_records_engine_construction_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Checkpoint loading errors must retain startup provenance and remain failures."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    output = tmp_path / "startup-failed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_retraction_check",
            "--checkpoint",
            "missing-checkpoint",
            "--variant",
            "voxcpm",
            "--output-directory",
            str(output),
        ],
    )

    def fail_build(*arguments, **keywords):
        raise FileNotFoundError("checkpoint unavailable")

    builder = SimpleNamespace(build=fail_build)
    monkeypatch.setattr(
        voxcpm_retraction_check, "VoxCPMEngineBuilder", lambda **kwargs: builder
    )
    with pytest.raises(FileNotFoundError, match="checkpoint unavailable"):
        main()
    report = json.loads((output / "failure.json").read_text())
    assert report["phase"] == "engine_build"
    assert report["checkpoint"] == "missing-checkpoint"
    assert report["acceptance_complete"] is False
    assert not (output / "results.json").exists()


def test_retraction_cli_preserves_failure_artifacts_and_stops_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A request error must remain a failure with a durable report and shutdown."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    output = tmp_path / "failed-run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_retraction_check",
            "--checkpoint",
            "unused",
            "--variant",
            "voxcpm",
            "--output-directory",
            str(output),
        ],
    )
    outbox = Queue()
    outbox.put(
        SimpleNamespace(
            request_id="control", type="error", data="injected request failure"
        )
    )
    stopped = []
    engine = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 10),
        req_to_token_pool=SimpleNamespace(available_size=lambda: 2),
        start=lambda: None,
        stop=lambda: stopped.append(True),
        inbox=Queue(),
        outbox=outbox,
    )
    builder = SimpleNamespace(
        runner=SimpleNamespace(), build=lambda *args, **kwargs: engine
    )
    monkeypatch.setattr(
        voxcpm_retraction_check, "VoxCPMEngineBuilder", lambda **kwargs: builder
    )
    with pytest.raises(RuntimeError, match="injected request failure"):
        main()
    report = json.loads((output / "failure.json").read_text())
    assert report["status"] == "failed"
    assert "injected request failure" in report["error"]
    assert report["acceptance_complete"] is False
    assert (output / "partial-waveforms.pt").is_file()
    assert stopped == [True]


@pytest.mark.parametrize(
    "mismatch",
    [
        "none",
        "sample_rate",
        "reason",
        "patches",
        "chunks",
        "missing_retraction",
        "chunk_rate",
        "chunk_dtype",
        "chunk_shape",
        "terminal_audio",
        "terminal_shape",
        "terminal_dtype",
        "ignored_seed",
        "ignored_steps",
        "changed_budget",
        "premature_length",
        "premature_stop",
        "over_budget",
        "invalid_reason",
        "fractional_patches",
    ],
)
def test_retraction_cli_rejects_metadata_or_coverage_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mismatch: str,
) -> None:
    """Identical samples cannot hide changed output semantics or missing replay."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_retraction_check",
            "--checkpoint",
            "unused",
            "--variant",
            "voxcpm",
            "--output-directory",
            str(output),
        ],
    )
    audio = torch.tensor([0.1, 0.2, 0.3]).numpy()
    audio_bytes = audio.tobytes()
    outbox = Queue()
    for identifier in ("control", "retracted"):
        boundary = 2 if identifier == "retracted" and mismatch == "chunks" else 1
        for index, chunk in enumerate((audio[:boundary], audio[boundary:])):
            resumed = identifier == "retracted" and index == 1
            outbox.put(
                SimpleNamespace(
                    request_id=identifier,
                    type="stream",
                    data={
                        "audio_waveform": chunk.tobytes(),
                        "audio_waveform_shape": (
                            [1]
                            if resumed and mismatch == "chunk_shape"
                            else [len(chunk)]
                        ),
                        "sample_rate": (
                            48000 if resumed and mismatch == "chunk_rate" else 44100
                        ),
                        "audio_waveform_dtype": (
                            "float16"
                            if resumed and mismatch == "chunk_dtype"
                            else "float32"
                        ),
                    },
                )
            )
        result = {
            "audio_waveform_bytes": audio_bytes,
            "audio_waveform": (
                audio_bytes[::-1] if mismatch == "terminal_audio" else audio_bytes
            ),
            "audio_waveform_shape": [2] if mismatch == "terminal_shape" else [3],
            "audio_waveform_dtype": (
                "float16" if mismatch == "terminal_dtype" else "float32"
            ),
            "sample_rate": 44100,
            "finish_reason": {
                "premature_length": "length",
                "invalid_reason": "error",
            }.get(mismatch, "stop"),
            "completion_tokens": {
                "premature_stop": 3,
                "over_budget": 65,
                "fractional_patches": 4.5,
            }.get(mismatch, 4),
            "generation_kwargs": {
                "min_len": 2,
                "seed": 7 if mismatch == "ignored_seed" else 11,
                "inference_timesteps": 4 if mismatch == "ignored_steps" else 10,
                "max_new_tokens": (
                    32
                    if identifier == "retracted" and mismatch == "changed_budget"
                    else 64
                ),
            },
        }
        if identifier == "retracted" and mismatch == "sample_rate":
            result["sample_rate"] = 48000
        elif identifier == "retracted" and mismatch == "reason":
            result["finish_reason"] = "length"
        elif identifier == "retracted" and mismatch == "patches":
            result["completion_tokens"] = 5
        else:
            pass
        outbox.put(
            SimpleNamespace(
                request_id=identifier, type="result", data=SimpleNamespace(data=result)
            )
        )
    stopped = []

    def admin(action, parameters):
        if action == "pause_generation":
            return {
                "success": True,
                "data": {
                    "num_paused_requests": 0 if mismatch == "missing_retraction" else 1
                },
            }
        else:
            return {"success": True}

    engine = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 10),
        req_to_token_pool=SimpleNamespace(available_size=lambda: 2),
        start=lambda: None,
        stop=lambda: stopped.append(True),
        inbox=Queue(),
        outbox=outbox,
        admin=admin,
    )
    runner = SimpleNamespace(
        request_states={},
        model=SimpleNamespace(
            model=SimpleNamespace(state_pool=SimpleNamespace(request_rows={}))
        ),
    )
    builder = SimpleNamespace(runner=runner, build=lambda *args, **kwargs: engine)
    monkeypatch.setattr(
        voxcpm_retraction_check, "VoxCPMEngineBuilder", lambda **kwargs: builder
    )
    if mismatch == "missing_retraction":
        with pytest.raises(RuntimeError, match="one actual retraction"):
            main()
        assert (output / "failure.json").is_file()
    else:
        assert main() == int(mismatch != "none")
        report = json.loads((output / "results.json").read_text())
        assert report["comparison"]["sample_exact"] is True
        assert report["metadata_exact"] == (mismatch == "none")
    assert stopped == [True]


@pytest.mark.parametrize(
    "invalid_parameters",
    [["--retractions", "0"], ["--cfm-steps", "0"], ["--reference-text", "orphan"]],
)
def test_retraction_cli_rejects_invalid_inputs_before_engine_build(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_parameters: list[str],
) -> None:
    """Invalid coverage or reference settings must fail without loading a checkpoint."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    output = tmp_path / "new-output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_retraction_check",
            "--checkpoint",
            "unused",
            "--variant",
            "voxcpm",
            "--output-directory",
            str(output),
            *invalid_parameters,
        ],
    )
    with pytest.raises(ValueError):
        main()
    assert not output.exists()


@pytest.mark.parametrize("difference", ["none", "value", "length", "signed_zero"])
def test_retraction_comparison_does_not_hide_output_differences(
    difference: str,
) -> None:
    """A changed sign bit on zero was reported as exact PCM despite differing bytes."""
    control = torch.tensor([0.0, 0.2, 0.3])
    if difference == "signed_zero":
        retracted = control.clone()
        retracted[0] = -0.0
    elif difference == "value":
        retracted = control + 0.01
    elif difference == "length":
        retracted = control[:2]
    else:
        retracted = control.clone()
    result = compare_waveforms(control, retracted)
    assert result.sample_exact == (difference == "none")
    if difference == "length":
        assert result.rmse is None
        assert result.retracted_samples == 2
    elif difference == "value":
        assert result.rmse == pytest.approx(0.01)
    else:
        assert result.rmse == 0.0


@pytest.mark.parametrize(
    "invalid", [torch.empty(0), torch.tensor([float("nan")]), torch.ones(1, 2)]
)
def test_retraction_comparison_rejects_invalid_audio(invalid: torch.Tensor) -> None:
    """Empty, nonfinite or nonmono output must not yield a valid numerical report."""
    with pytest.raises(ValueError):
        compare_waveforms(torch.ones(2), invalid)
