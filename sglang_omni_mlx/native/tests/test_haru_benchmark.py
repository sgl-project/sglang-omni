# SPDX-License-Identifier: Apache-2.0
"""Check the Haru smoke verdict using synthetic session results."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from sglang_omni_mlx.native.ci import benchmark_haru
from sglang_omni_mlx.native.ci.benchmark_haru import Session


@pytest.mark.parametrize(
    ("audio_samples", "expected_replay", "expected_passed", "expected_exit", "flags"),
    [
        pytest.param((1, 1), True, True, 0, (), id="matching-replay"),
        pytest.param((1, 2), False, False, 1, (), id="mismatching-replay"),
        pytest.param((1,), None, True, 0, (), id="one-session"),
        pytest.param((1, 2), False, False, 0, ("--no-check",), id="no-check"),
    ],
)
def test_haru_smoke_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    audio_samples: tuple[int, ...],
    expected_replay: bool | None,
    expected_passed: bool,
    expected_exit: int,
    flags: tuple[str, ...],
) -> None:
    sessions = [
        Session(
            index=index,
            update_s=0.1,
            first_audio_s=0.2,
            audio_sha256=hashlib.sha256(sample.to_bytes(2, "little")).hexdigest(),
            transcript="Same transcript.",
            checks={"audio_streams": True, "response_completed": True},
        )
        for index, sample in enumerate(audio_samples)
    ]
    server = Mock(first_event={"startup_s": 1.0})
    monkeypatch.setattr(benchmark_haru, "SupervisedServer", Mock(return_value=server))
    monkeypatch.setattr(benchmark_haru, "run_session", Mock(side_effect=sessions))
    arguments = ["--runtime-bin", str(tmp_path), "--data-root", str(tmp_path)]
    arguments += ["--sessions", str(len(sessions)), *flags]
    monkeypatch.setattr(sys, "argv", ["benchmark_haru", *arguments])

    try:
        benchmark_haru.main()
    except SystemExit as error:
        exit_code = error.code
    else:
        exit_code = 0

    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["same_seed_replays_the_same_audio"] is expected_replay
    assert report["passed"] is expected_passed
    assert exit_code == expected_exit
