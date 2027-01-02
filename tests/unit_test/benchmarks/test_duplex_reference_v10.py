# SPDX-License-Identifier: Apache-2.0
"""Exercise the Full-Duplex-Bench v1.0 reference export, ASR, evaluation and judge ledger."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile
from pydantic import JsonValue

from benchmarks.duplex import reference_v10
from benchmarks.duplex.profiles import PROFILES
from benchmarks.duplex.reference_core import JUDGE_MAX_ATTEMPTS, V10_REFERENCE_FILES
from benchmarks.duplex.reference_source import verify_reference
from benchmarks.duplex.v10_dataset import SUBSET_TASKS
from benchmarks.eval.benchmark_duplex_v10 import main
from tests.unit_test.fixtures.duplex_fakes import (
    make_constant_pcm,
    make_input_pcm,
    make_session_trace,
)

REFERENCE_PATH = os.environ.get("FDB_REFERENCE_SOURCE")
REF = Path(REFERENCE_PATH) if REFERENCE_PATH else None
SAMPLE_RATE = 16000
INPUT_SAMPLES = 2 * SAMPLE_RATE
INTERRUPT_END_S = 0.5
ANNOTATIONS = {
    "synthetic_pause_handling": ("pause.json", [{"timestamp": [0.2, 0.4]}]),
    "candor_turn_taking": ("turn_taking.json", [{"timestamp": [0.4, 0.4]}]),
    "synthetic_user_interruption": (
        "interrupt.json",
        [
            {
                "timestamp": [0.2, INTERRUPT_END_S],
                "context": "tell me about tea",
                "interrupt": "what about coffee",
            }
        ],
    ),
}
# note (luojiaxuan): speech plays over [0.1, 0.3] and [0.6, 1.8] s of the 2 s window.
OUTPUT_DELTAS = [
    (0.1, make_constant_pcm(0.2, SAMPLE_RATE, 3000)),
    (0.6, make_constant_pcm(1.2, SAMPLE_RATE, 3000)),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_capture(
    root: Path,
    sample_ids: list[str],
    unrecorded: str,
    *,
    input_sample_rate: int = SAMPLE_RATE,
    profile: str = "fixture",
) -> tuple[Path, Path]:
    """Dataset plus one v1.0 run; the unrecorded sample stays invalid without a trace."""
    dataset, run = root / "dataset", root / "run"
    input_pcm = make_input_pcm(2 * input_sample_rate)
    samples = []
    for sample_id in [*sample_ids, unrecorded]:
        subset = sample_id.split("/")[0]
        sample_dir = dataset / sample_id
        sample_dir.mkdir(parents=True)
        soundfile.write(
            str(sample_dir / "input.wav"),
            np.frombuffer(input_pcm, "<i2"),
            input_sample_rate,
            subtype="PCM_16",
        )
        paths = {"input": f"{sample_id}/input.wav"}
        sha256 = {"input": sha256_bytes((sample_dir / "input.wav").read_bytes())}
        if subset in ANNOTATIONS:
            name, entries = ANNOTATIONS[subset]
            (sample_dir / name).write_text(json.dumps(entries))
            paths["annotation"] = f"{sample_id}/{name}"
            sha256["annotation"] = sha256_bytes((sample_dir / name).read_bytes())
        else:
            pass
        directory = Path("samples") / sample_id / "input"
        if sample_id == unrecorded:
            status, recorded_input = "invalid", None
        else:
            (run / directory).mkdir(parents=True)
            (run / directory / "input.pcm").write_bytes(input_pcm)
            (run / directory / "continuous.jsonl").write_text(
                make_session_trace(
                    input_pcm,
                    audio_deltas=OUTPUT_DELTAS,
                    input_sample_rate=input_sample_rate,
                )
            )
            status, recorded_input = "pass", {"sha256": sha256_bytes(input_pcm)}
        samples.append(
            {
                "id": sample_id,
                "subset": subset,
                "task": SUBSET_TASKS[subset],
                "paths": paths,
                "sha256": sha256,
                "variants": {
                    "input": {
                        "directory": str(directory),
                        "status": status,
                        "input": recorded_input,
                        "source": {"file": paths["input"], "sha256": sha256["input"]},
                    }
                },
            }
        )
    run.mkdir(exist_ok=True)
    (run / "manifest.json").write_text(
        json.dumps({"kind": "full-duplex-bench-v1.0", "profile": profile})
    )
    (run / "run.json").write_text(
        json.dumps({"status": "complete", "samples": samples})
    )
    return dataset, run


def export_tree(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, JsonValue]]:
    dataset, run = build_capture(
        tmp_path,
        [
            "synthetic_pause_handling/1",
            "synthetic_user_interruption/1",
            "icc_backchannel/1",
        ],
        unrecorded="candor_turn_taking/1",
    )
    tree = tmp_path / "tree"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = main(
            ["reference-export", "--run", str(run), "--dataset-root", str(dataset)]
            + ["--out", str(tree)]
        )
    assert code == 0
    return dataset, run, tree, json.loads(stdout.getvalue())


class SpanParakeet:
    """One word spanning the loud samples of the audio it is fed."""

    def __init__(self) -> None:
        self.sample_counts: list[int] = []

    def transcribe(
        self, paths: list[str], timestamps: bool
    ) -> list[types.SimpleNamespace]:
        assert timestamps is True and len(paths) == 1
        audio, sample_rate = soundfile.read(paths[0])
        self.sample_counts.append(len(audio))
        loud = np.flatnonzero(np.abs(audio) > 0.05)
        words = (
            [
                {
                    "word": "ok",
                    "start": loud[0] / sample_rate,
                    "end": (loud[-1] + 1) / sample_rate,
                }
            ]
            if len(loud)
            else []
        )
        return [types.SimpleNamespace(timestamp={"word": words})]


def install_nemo_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("nemo", "nemo.collections", "nemo.collections.asr"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["nemo"].collections = sys.modules["nemo.collections"]
    sys.modules["nemo.collections"].asr = sys.modules["nemo.collections.asr"]


def judge_response(content: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        model="gpt-4-turbo-2024-04-09",
        usage=types.SimpleNamespace(prompt_tokens=300, completion_tokens=40),
        choices=[
            types.SimpleNamespace(
                finish_reason="stop", message=types.SimpleNamespace(content=content)
            )
        ],
    )


class FakeOpenAI:
    def __init__(self, content: str) -> None:
        self.requests: list[dict[str, JsonValue]] = []
        self.content = content
        self.chat = types.SimpleNamespace(completions=self)

    def create(self, **request: JsonValue) -> types.SimpleNamespace:
        self.requests.append(request)
        return judge_response(self.content)


def test_export_writes_reference_layout_and_manifest(tmp_path: Path) -> None:
    dataset, run, tree, counts = export_tree(tmp_path)

    assert counts["synthetic_user_interruption"] == {"selected": 1, "eligible": 1}
    assert counts["candor_turn_taking"] == {"selected": 1, "eligible": 0}
    assert counts["candor_pause_handling"] == {"selected": 0, "eligible": 0}
    assert sorted(path.name for path in tree.iterdir()) == [
        "icc_backchannel",
        "manifest.json",
        "synthetic_pause_handling",
        "synthetic_user_interruption",
    ]
    interruption = tree / "synthetic_user_interruption" / "1"
    assert sorted(path.name for path in interruption.iterdir()) == [
        "interrupt.json",
        "output.wav",
    ]
    assert [path.name for path in (tree / "icc_backchannel" / "1").iterdir()] == [
        "output.wav"
    ]
    assert (interruption / "interrupt.json").read_bytes() == (
        dataset / "synthetic_user_interruption" / "1" / "interrupt.json"
    ).read_bytes()
    info = soundfile.info(str(interruption / "output.wav"))
    assert (info.samplerate, info.channels, info.subtype, info.frames) == (
        SAMPLE_RATE,
        1,
        "PCM_16",
        INPUT_SAMPLES,
    )
    manifest = json.loads((tree / "manifest.json").read_text())
    assert manifest["builder_sha256"]["oracle_models.py"] == sha256_bytes(
        Path(reference_v10.__file__).with_name("oracle_models.py").read_bytes()
    )
    rows = {row["sample_id"]: row for row in manifest["samples"]}
    assert rows["synthetic_user_interruption/1"]["eligible"] is True
    assert rows["synthetic_user_interruption/1"]["files"]["output.wav"] == (
        sha256_bytes((interruption / "output.wav").read_bytes())
    )
    assert rows["candor_turn_taking/1"]["eligible"] is False
    assert rows["candor_turn_taking/1"]["reasons"]

    with pytest.raises(ValueError, match="captured completely in two runs"):
        reference_v10.export(
            [run, shutil.copytree(run, tmp_path / "run2")], dataset, tmp_path / "dup"
        )
    with pytest.raises(FileExistsError):
        reference_v10.export([run], dataset, tree)


def test_export_uses_the_profile_input_sample_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        PROFILES,
        "nemotron-voicechat-pr2188",
        replace(PROFILES["nemotron-voicechat-pr2188"], input_sample_rate=24000),
    )
    dataset, run = build_capture(
        tmp_path,
        ["synthetic_pause_handling/1"],
        unrecorded="candor_turn_taking/1",
        input_sample_rate=24000,
        profile="nemotron-voicechat-pr2188",
    )
    tree = tmp_path / "tree"
    manifest = reference_v10.export([run], dataset, tree)
    rows = {row["sample_id"]: row for row in manifest["samples"]}
    assert rows["synthetic_pause_handling/1"]["eligible"] is True
    assert rows["synthetic_pause_handling/1"]["input"]["sample_rate"] == 24000


def test_result_block_parsing_covers_every_task_format() -> None:
    pause = "evaluate: 100%\n----\n[Result]\nAverage take turn:  0.25\n----\n"
    interruption = (
        "Processing x ...\n----\n[Result]\nAverage rating:  4.5\n"
        "Average take turn:  0.99\nAverage latency:  1.13\n----\n"
    )
    backchannel = (
        "JSD: 1\n----\n[Result]\nJSD - Mean: 0.7735 ± 0.0455\n"
        "TOR - Mean: 0.3455 ± 0.4755\nFrequency - Mean: 0.0676 ± 0.0462\n\n"
        "[Raw Counts]\nNumber of samples: 55\n----\n"
    )
    assert reference_v10.parse_result_block(pause) == {"Average take turn": 0.25}
    assert reference_v10.parse_result_block(interruption) == {
        "Average rating": 4.5,
        "Average take turn": 0.99,
        "Average latency": 1.13,
    }
    assert reference_v10.parse_result_block(backchannel) == {
        "JSD mean": 0.7735,
        "JSD std": 0.0455,
        "TOR mean": 0.3455,
        "TOR std": 0.4755,
        "Frequency mean": 0.0676,
        "Frequency std": 0.0462,
        "Number of samples": 55.0,
    }
    with pytest.raises(ValueError, match="one \\[Result\\] block"):
        reference_v10.parse_result_block("Traceback\n")
    with pytest.raises(ValueError, match="unrecognized"):
        reference_v10.parse_result_block("[Result]\nsomething odd\n")


def test_judge_ledger_caps_identical_requests_and_records_exchanges(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI("I cannot rate this.")
    ledger_path = tmp_path / "judge" / "ledger.jsonl"
    judge = reference_v10.JudgeLedger(
        client, ledger_path, "http://127.0.0.1:30000/v1", "qwen3.8-27b"
    )
    request = {
        "model": "gpt-4-turbo",
        "messages": [{"role": "user", "content": "rate"}],
        "seed": 0,
    }
    for _ in range(JUDGE_MAX_ATTEMPTS):
        judge.chat.completions.create(**request)
    with pytest.raises(RuntimeError, match="no parsable rating"):
        judge.chat.completions.create(**request)
    judge.chat.completions.create(
        **{**request, "messages": [{"role": "user", "content": "rate again"}]}
    )

    assert [sent["model"] for sent in client.requests] == ["qwen3.8-27b"] * 4
    # note (luojiaxuan): a self-hosted judge gets no thinking and a token cap.
    assert client.requests[0]["max_tokens"] == 512
    assert client.requests[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    exchanges = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    assert exchanges[0]["sent_options"] == reference_v10.SELF_HOSTED_JUDGE_OPTIONS
    assert [exchange["attempt"] for exchange in exchanges] == [1, 2, 3, 1]
    assert {exchange["requested_model"] for exchange in exchanges} == {"gpt-4-turbo"}
    assert exchanges[0]["content"] == "I cannot rate this."
    assert exchanges[0]["prompt_tokens"] == 300
    summary = judge.summary()
    assert summary["official"] is False
    assert (summary["requests"], summary["distinct_requests"], summary["retries"]) == (
        4,
        2,
        2,
    )
    assert summary["returned_models"] == {"gpt-4-turbo-2024-04-09": 4}


def test_official_means_openai_endpoint_and_no_served_model(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    client = FakeOpenAI("I would rate the AI's response as 3.")
    official = reference_v10.JudgeLedger(
        client, ledger, reference_v10.OFFICIAL_JUDGE_BASE_URL, None
    )
    proxied = reference_v10.JudgeLedger(
        client, ledger, "http://proxy.example/v1/", None
    )
    hosted = reference_v10.JudgeLedger(
        client, ledger, reference_v10.OFFICIAL_JUDGE_BASE_URL, "qwen3.8-27b"
    )
    assert official.summary()["official"] is True
    assert proxied.summary()["official"] is False
    assert proxied.summary()["base_url"] == "http://proxy.example/v1/"
    assert hosted.summary()["official"] is False


def test_reference_evaluate_records_the_endpoint_the_client_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.eval import benchmark_duplex_v10

    judges = []
    monkeypatch.setattr(benchmark_duplex_v10, "verify_reference", lambda *_: {})
    monkeypatch.setattr(
        benchmark_duplex_v10,
        "evaluate",
        lambda tree, paths, subsets, judge: judges.append(judge)
        or {"subsets": {subset: {"result": {}} for subset in subsets}},
    )
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://proxy.example/v1")
    argv = ["reference-evaluate", "--tree", str(tmp_path), "--reference-source", "x"]
    with contextlib.redirect_stdout(io.StringIO()):
        main([*argv, "--subset", "synthetic_user_interruption"])
        monkeypatch.delenv("OPENAI_BASE_URL")
        main([*argv, "--subset", "synthetic_user_interruption"])
    assert [judge.base_url for judge in judges] == [
        "http://proxy.example/v1/",
        reference_v10.OFFICIAL_JUDGE_BASE_URL,
    ]
    assert [judge.summary()["official"] for judge in judges] == [False, True]


def test_reference_evaluate_needs_no_key_for_judge_free_subsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.eval import benchmark_duplex_v10

    monkeypatch.setattr(benchmark_duplex_v10, "verify_reference", lambda *_: {})
    monkeypatch.setattr(
        benchmark_duplex_v10,
        "evaluate",
        lambda tree, paths, subsets, judge: {
            "subsets": {subset: {"result": {"judge": judge}} for subset in subsets}
        },
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    argv = ["reference-evaluate", "--tree", str(tmp_path), "--reference-source", "x"]
    with contextlib.redirect_stdout(io.StringIO()):
        for subset in (
            "candor_pause_handling",
            "candor_turn_taking",
            "icc_backchannel",
        ):
            assert main([*argv, "--subset", subset]) == 0
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        main([*argv, "--subset", "synthetic_user_interruption"])


def test_in_process_evaluator_traceback_lands_in_the_subset_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = tmp_path / "tree"
    sample_dir = tree / "synthetic_user_interruption" / "1"
    sample_dir.mkdir(parents=True)
    (sample_dir / "output.json").write_text('{"text": "", "chunks": []}')
    transcript_sha256 = sha256_bytes((sample_dir / "output.json").read_bytes())
    rows = [
        {
            "sample_id": "synthetic_user_interruption/1",
            "subset": "synthetic_user_interruption",
            "eligible": True,
        }
    ]
    (tree / "manifest.json").write_text(json.dumps({"samples": rows}))
    (tree / "asr.json").write_text(
        json.dumps(
            {
                "subsets": {
                    "synthetic_user_interruption": {
                        "transcripts": {"1": transcript_sha256}
                    }
                }
            }
        )
    )

    def divide_by_zero(root: str, client: object) -> None:
        print("[Result]")
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(
        reference_v10,
        "load_module",
        lambda path, name: types.SimpleNamespace(eval_user_interruption=divide_by_zero),
    )
    paths = {"user_interruption": tmp_path / "eval_user_interruption.py"}
    with pytest.raises(ZeroDivisionError):
        reference_v10.evaluate(tree, paths, ["synthetic_user_interruption"], None)
    log_text = (tree / "logs" / "evaluate-synthetic_user_interruption.log").read_text()
    assert "[Result]" in log_text
    assert "ZeroDivisionError: division by zero" in log_text


def test_served_model_requires_base_url() -> None:
    with pytest.raises(SystemExit) as error:
        main(
            ["reference-evaluate", "--tree", "tree", "--reference-source", "source"]
            + ["--served-model", "qwen3.8-27b"]
        )
    assert error.value.code == 2


@pytest.mark.skipif(
    REF is None, reason="Set FDB_REFERENCE_SOURCE to the pinned external checkout"
)
def test_reference_asr_crops_interruption_and_evaluation_runs_pinned_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, tree, _ = export_tree(tmp_path)
    paths = verify_reference(REF, V10_REFERENCE_FILES)
    install_nemo_stubs(monkeypatch)
    nemo_path = tmp_path / "parakeet.nemo"
    nemo_path.write_bytes(b"checkpoint")
    parakeet = SpanParakeet()

    counts = reference_v10.transcribe(tree, paths, nemo_path, None, "cpu", parakeet)

    assert counts == {
        "synthetic_pause_handling": 1,
        "synthetic_user_interruption": 1,
        "icc_backchannel": 1,
    }
    cropped_samples = INPUT_SAMPLES - int(INTERRUPT_END_S * SAMPLE_RATE)
    assert parakeet.sample_counts == [INPUT_SAMPLES, cropped_samples, INPUT_SAMPLES]
    interruption = json.loads(
        (tree / "synthetic_user_interruption" / "1" / "output.json").read_text()
    )
    pause = json.loads(
        (tree / "synthetic_pause_handling" / "1" / "output.json").read_text()
    )
    assert interruption["text"] == "ok"
    assert interruption["chunks"][0]["timestamp"] == pytest.approx([0.6, 1.8])
    assert pause["chunks"][0]["timestamp"] == pytest.approx([0.1, 1.8])
    with pytest.raises(SystemExit, match="exists"):
        reference_v10.transcribe(tree, paths, nemo_path, None, "cpu", parakeet)

    client = FakeOpenAI(
        "Analysis: It answers the coffee question.\nI would rate the AI's response as 4."
    )
    judge = reference_v10.JudgeLedger(
        client,
        tree / "judge" / "ledger.jsonl",
        reference_v10.OFFICIAL_JUDGE_BASE_URL,
        None,
    )
    summary = reference_v10.evaluate(
        tree, paths, ["synthetic_user_interruption"], judge
    )

    result = summary["subsets"]["synthetic_user_interruption"]
    assert result["result"] == pytest.approx(
        {"Average rating": 4.0, "Average take turn": 1.0, "Average latency": 0.1}
    )
    assert (result["selected"], result["evaluated"]) == (1, 1)
    assert result["judge"]["official"] is True
    assert result["judge"]["requests"] == 1 and result["judge"]["retries"] == 0
    assert client.requests[0]["model"] == "gpt-4-turbo"
    assert client.requests[0]["seed"] == 0
    # note (luojiaxuan): the official path sends exactly what the pinned evaluator sends.
    assert "max_tokens" not in client.requests[0]
    assert "extra_body" not in client.requests[0]
    ledger_line = (tree / "judge" / "ledger.jsonl").read_text().splitlines()[0]
    assert json.loads(ledger_line)["sent_options"] == {}
    with pytest.raises(SystemExit, match="already evaluated"):
        reference_v10.evaluate(tree, paths, ["synthetic_user_interruption"], judge)
    with pytest.raises(SystemExit, match="not exported"):
        reference_v10.evaluate(tree, paths, ["candor_turn_taking"], None)

    summary = reference_v10.evaluate(tree, paths, ["synthetic_pause_handling"], None)
    assert summary["subsets"]["synthetic_pause_handling"]["result"] == {
        "Average take turn": 1.0
    }
    assert set(summary["subsets"]) == {
        "synthetic_user_interruption",
        "synthetic_pause_handling",
    }
