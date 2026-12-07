# SPDX-License-Identifier: Apache-2.0
"""Config A/B sweep: which configs each leg serves, what each client call gets, and how legs combine."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from benchmarks.benchmarker.data import RequestResult
from benchmarks.eval import config_ab_sweep, speculative_tts
from benchmarks.eval.config_ab_sweep import (
    apply_overrides,
    config_difference,
    parse_args,
    write_side_configs,
)
from benchmarks.metrics.config_ab import (
    LegRun,
    SideStats,
    metric_row,
    render,
    summarize,
)
from benchmarks.metrics.performance import compute_speed_metrics
from benchmarks.metrics.wer import SampleOutput, calculate_wer_metrics
from benchmarks.tasks.asr import apply_wer
from benchmarks.tasks.tts import save_speed_results, save_wer_results

REPO_ROOT = Path(__file__).resolve().parents[3]
AUK_TEMPLATE = REPO_ROOT / "examples/configs/auk.yaml"
FACTORY = "stages.auk_engine.factory"
TEMPLATE_ARGUMENTS = [
    "--template",
    str(AUK_TEMPLATE),
    "--a-set",
    f"{FACTORY}.ode_method=euler",
    "--a-set",
    f"{FACTORY}.nfe=32",
    "--a-set",
    f"{FACTORY}.sway_sampling_coef=-1.0",
    "--b-set",
    f"{FACTORY}.nfe=16",
]
SAMPLE_COUNT = 2
# Every leg of side A answers in 2 s and side B in 1 s; leg n adds n * 0.1 s, so the legs of one side differ.
SIDE_LATENCY_S = {"A": 2.0, "B": 1.0}
LEG_DRIFT_S = 0.1


def option(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def leg_latency(output_dir: Path) -> float:
    index, side = output_dir.name.split("_")
    return SIDE_LATENCY_S[side] + int(index) * LEG_DRIFT_S


def write_generation(point_dir: Path, latency_s: float, concurrency: int) -> None:
    """Use the real result writer so a change to its schema breaks this test."""
    requests = [
        RequestResult(
            request_id=str(index),
            is_success=True,
            latency_s=latency_s,
            audio_duration_s=4.0,
        )
        for index in range(SAMPLE_COUNT)
    ]
    metrics = compute_speed_metrics(requests, wall_clock_s=4.0)
    metrics["wall_clock_s"] = 4.0
    metrics["gpu_memory_peak_mib"] = 1000.0 * latency_s
    save_speed_results(
        requests,
        metrics,
        {"stream": False, "concurrency": concurrency},
        str(point_dir),
    )


def write_transcription(point_dir: Path, untranscribed: int = 0) -> None:
    samples = []
    for index in range(SAMPLE_COUNT):
        sample = SampleOutput(sample_id=str(index), target_text="red blue")
        if index >= untranscribed:
            apply_wer(sample, "red", "en")
        else:
            pass
        samples.append(sample)
    save_wer_results(samples, calculate_wer_metrics(samples, "en"), {}, str(point_dir))


class FakeServers:
    """Records each managed server in start order and refuses two at once."""

    def __init__(self) -> None:
        self.started: list[tuple[str, int, str | None]] = []
        self.running = False

    @contextmanager
    def managed_omni_server(
        self,
        *,
        model_path: str,
        port: int,
        host: str,
        log_file: Path | None,
        server_config: str | None = None,
        wait_for_gpu_release: bool = True,
        timeout: int | None = None,
    ) -> Iterator[None]:
        assert not self.running
        self.started.append((model_path, port, server_config))
        self.running = True
        try:
            yield
        finally:
            self.running = False


class FakeClient:
    """Writes the files the TTS client would and records every call."""

    def __init__(
        self,
        failing_leg: str | None = None,
        untranscribed: dict[str, int] | None = None,
    ) -> None:
        self.commands: list[list[str]] = []
        self.failing_leg = failing_leg
        # Point directory "<leg>/<point>" -> how many of its samples the ASR server drops.
        self.untranscribed = untranscribed or {}

    def run_client(self, command: list[str], log_path: Path, *, check: bool) -> None:
        self.commands.append(command)
        output_dir = Path(option(command, "--output-dir"))
        if "--generate-only" in command:
            repeats = int(option(command, "--repeats"))
            for concurrency in map(int, option(command, "--concurrencies").split(",")):
                for repeat in range(1, repeats + 1):
                    point_dir = output_dir / (
                        f"c{concurrency}"
                        if repeats == 1
                        else f"c{concurrency}_r{repeat}"
                    )
                    point_dir.mkdir(parents=True)
                    if output_dir.name == self.failing_leg and concurrency == 1:
                        # note (Zhendong Li): a point whose requests all failed has no latency keys at all.
                        (point_dir / "speed_results.json").write_text(
                            json.dumps(
                                {
                                    "summary": {
                                        "total_requests": SAMPLE_COUNT,
                                        "completed_requests": 0,
                                        "failed_requests": SAMPLE_COUNT,
                                    }
                                }
                            )
                        )
                    else:
                        write_generation(
                            point_dir, leg_latency(output_dir), concurrency
                        )
        else:
            write_transcription(
                output_dir,
                self.untranscribed.get(
                    f"{output_dir.parent.name}/{output_dir.name}", 0
                ),
            )


@pytest.fixture
def one_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")


def run_main(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], client: FakeClient
) -> FakeServers:
    servers = FakeServers()
    monkeypatch.setattr(
        config_ab_sweep, "managed_omni_server", servers.managed_omni_server
    )
    monkeypatch.setattr(speculative_tts, "run_client", client.run_client)
    monkeypatch.setattr(sys, "argv", ["config_ab_sweep", *arguments])
    config_ab_sweep.main()
    return servers


@pytest.mark.parametrize(
    "arguments, environment",
    [
        pytest.param(TEMPLATE_ARGUMENTS, None, id="no-gpu-named"),
        pytest.param(TEMPLATE_ARGUMENTS, "0,1", id="two-gpus"),
        pytest.param([*TEMPLATE_ARGUMENTS, "--order", "AAA"], "0", id="order-one-side"),
        pytest.param([*TEMPLATE_ARGUMENTS, "--order", "ABC"], "0", id="order-letter"),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--concurrencies", "1,1"], "0", id="dup-load"
        ),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--concurrencies", "0"], "0", id="zero-load"
        ),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--b-config", "b.yaml"], "0", id="template-and-config"
        ),
        pytest.param(["--a-config", "a.yaml"], "0", id="a-config-alone"),
        pytest.param(
            ["--a-config", "a.yaml", "--b-config", "b.yaml", "--a-set", "x=1"],
            "0",
            id="set-without-template",
        ),
        pytest.param(
            ["--template", "t.yaml", "--a-set", "nfe"], "0", id="set-no-value"
        ),
        pytest.param([*TEMPLATE_ARGUMENTS, "--b-label", "A"], "0", id="same-labels"),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--", "--warmup", "4"], "0", id="client-warmup"
        ),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--", "--warm", "4"], "0", id="client-prefix"
        ),
        pytest.param([*TEMPLATE_ARGUMENTS, "--", "--seed", "1"], "0", id="client-seed"),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--", "--sample-offset=5"], "0", id="client-offset"
        ),
        pytest.param(
            [*TEMPLATE_ARGUMENTS, "--", "--server-config", "x.yaml"],
            "0",
            id="client-server-config",
        ),
    ],
)
def test_parse_args_refuses_what_would_change_the_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    environment: str | None,
) -> None:
    if environment is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", environment)
    with pytest.raises(SystemExit):
        parse_args([*arguments, "--output-dir", str(tmp_path / "out")])


def test_parse_args_refuses_an_existing_output_dir(
    tmp_path: Path, one_gpu: None
) -> None:
    with pytest.raises(SystemExit):
        parse_args([*TEMPLATE_ARGUMENTS, "--output-dir", str(tmp_path)])


def test_a_misspelt_override_leaves_no_output_dir(
    tmp_path: Path, one_gpu: None
) -> None:
    args = parse_args(
        [
            *TEMPLATE_ARGUMENTS,
            "--b-set",
            f"{FACTORY}.nfee=8",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="not in the template"):
        write_side_configs(args)
    assert not args.output_dir.exists()


def test_apply_overrides_types_values_and_leaves_the_template_alone() -> None:
    template = yaml.safe_load(AUK_TEMPLATE.read_text())
    changed = apply_overrides(
        template,
        [
            f"{FACTORY}.ode_method=euler",
            f"{FACTORY}.nfe=32",
            f"{FACTORY}.sway_sampling_coef=-1.0",
        ],
    )
    assert changed["stages"]["auk_engine"]["factory"] == {
        "ode_method": "euler",
        "nfe": 32,
        "sway_sampling_coef": -1.0,
    }
    assert template == yaml.safe_load(AUK_TEMPLATE.read_text())


@pytest.mark.parametrize(
    "assignment",
    [
        pytest.param(f"{FACTORY}.nfee=16", id="misspelt-knob"),
        pytest.param("model_path.nfe=16", id="through-a-scalar"),
        pytest.param("stages.missing.factory.nfe=16", id="missing-stage"),
    ],
)
def test_apply_overrides_refuses_a_key_the_template_lacks(assignment: str) -> None:
    """Factory arguments accept unknown keys, so a typo would otherwise serve one config on both sides."""
    with pytest.raises(ValueError):
        apply_overrides(yaml.safe_load(AUK_TEMPLATE.read_text()), [assignment])


def test_config_difference_names_every_changed_leaf() -> None:
    a = {"model_path": "m", "stages": {"s": {"factory": {"nfe": 32, "x": 1}}}}
    b = {"model_path": "m", "stages": {"s": {"factory": {"nfe": 16, "y": 2}}}}
    assert config_difference(a, b) == {
        "stages.s.factory.nfe": (32, 16),
        "stages.s.factory.x": (1, None),
        "stages.s.factory.y": (None, 2),
    }


def test_side_configs_load_and_differ_only_in_the_named_keys(
    tmp_path: Path, one_gpu: None
) -> None:
    args = parse_args([*TEMPLATE_ARGUMENTS, "--output-dir", str(tmp_path / "out")])
    paths, model_path, difference = write_side_configs(args)
    assert model_path == "tencent/AuK"
    assert difference == {
        f"{FACTORY}.ode_method": ("euler", "adams_bashforth_2"),
        f"{FACTORY}.nfe": (32, 16),
        f"{FACTORY}.sway_sampling_coef": (-1.0, -0.5),
    }
    assert yaml.safe_load(paths["B"].read_text()) == yaml.safe_load(
        AUK_TEMPLATE.read_text()
    )


@pytest.mark.parametrize(
    "b_model, message",
    [
        pytest.param("tencent/AuK", "same config", id="identical"),
        pytest.param("tencent/AuK-Flash", "different models", id="other-model"),
    ],
)
def test_side_configs_refuse_a_comparison_that_measures_nothing_or_two_models(
    tmp_path: Path, one_gpu: None, b_model: str, message: str
) -> None:
    template = yaml.safe_load(AUK_TEMPLATE.read_text())
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(template))
    (tmp_path / "b.yaml").write_text(
        yaml.safe_dump({**template, "model_path": b_model})
    )
    args = parse_args(
        [
            "--a-config",
            str(tmp_path / "a.yaml"),
            "--b-config",
            str(tmp_path / "b.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match=message):
        write_side_configs(args)
    # A refused comparison leaves nothing behind, so the fixed command can reuse the directory.
    assert not args.output_dir.exists()


@pytest.mark.parametrize(
    "order, repeats, skip_quality",
    [("AB", 1, False), ("ABBAABBA", 1, False), ("ABBA", 2, True)],
)
def test_sweep_serves_each_leg_fresh_and_compares_leg_means(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_gpu: None,
    order: str,
    repeats: int,
    skip_quality: bool,
) -> None:
    output_dir = tmp_path / "out"
    client = FakeClient()
    servers = run_main(
        monkeypatch,
        [
            *TEMPLATE_ARGUMENTS,
            "--a-label",
            "euler-32",
            "--b-label",
            "ab2-16",
            "--order",
            order,
            "--repeats",
            str(repeats),
            "--concurrencies",
            "1,4",
            "--port",
            "9000",
            *(["--skip-quality"] if skip_quality else []),
            "--output-dir",
            str(output_dir),
        ],
        client,
    )
    leg_servers = servers.started[: len(order)]
    assert [port for _, port, _ in leg_servers] == [9000 + i for i in range(len(order))]
    assert [Path(str(config)).name for _, _, config in leg_servers] == [
        f"{side.lower()}.yaml" for side in order
    ]
    if skip_quality:
        assert len(servers.started) == len(order)
    else:
        model, port, config = servers.started[-1]
        assert (model, port, config) == (
            config_ab_sweep.QWEN3_ASR_MODEL_PATH,
            9000 + len(order),
            None,
        )
    generate = [command for command in client.commands if "--generate-only" in command]
    transcribe = [
        command for command in client.commands if "--transcribe-only" in command
    ]
    assert len(generate) == len(order)
    assert len(transcribe) == (0 if skip_quality else len(order) * 2 * repeats)
    for command in generate + transcribe:
        assert option(command, "--model") == "tencent/AuK"
        assert option(command, "--seed") == "1234"
        assert option(command, "--sample-offset") == "0"
        assert option(command, "--max-samples") == "200"
        assert option(command, "--lang") == "en"
    for command in generate:
        assert option(command, "--warmup") == "8"
        assert option(command, "--concurrencies") == "1,4"
    sweep = json.loads((output_dir / "sweep.json").read_text())
    p50 = sweep["blocks"][0]["rows"][0]
    expected = {
        side: [
            SIDE_LATENCY_S[side] + (index + 1) * LEG_DRIFT_S
            for index, letter in enumerate(order)
            if letter == side
        ]
        for side in "AB"
    }
    assert p50["metric"] == "p50 latency"
    assert p50["a"]["values"] == pytest.approx(expected["A"])
    assert p50["b"]["values"] == pytest.approx(expected["B"])
    assert p50["b_over_a"] == pytest.approx(
        (sum(expected["B"]) / len(expected["B"]))
        / (sum(expected["A"]) / len(expected["A"]))
    )
    assert sweep["quality_checked"] is not skip_quality
    assert sweep["incomplete"] == []
    summary = (output_dir / "summary.md").read_text()
    assert "euler-32" in summary and "ab2-16" in summary
    assert f"{FACTORY}.nfe | 32 | 16" in summary
    assert ("Quality was not checked" in summary) is skip_quality


def test_a_point_whose_requests_all_failed_is_reported_not_averaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_gpu: None
) -> None:
    """A point with no completed request has no timings; the sweep must still finish and name it."""
    output_dir = tmp_path / "out"
    run_main(
        monkeypatch,
        [
            *TEMPLATE_ARGUMENTS,
            "--order",
            "ABBA",
            "--concurrencies",
            "1,4",
            "--skip-quality",
            "--output-dir",
            str(output_dir),
        ],
        FakeClient(failing_leg="3_B"),
    )
    sweep = json.loads((output_dir / "sweep.json").read_text())
    c1_p50, c4_p50 = (block["rows"][0] for block in sweep["blocks"])
    assert c1_p50["b"]["mean"] is None
    assert c1_p50["b_over_a"] is None
    assert c4_p50["b_over_a"] is not None
    assert "3_B/c1: no request completed" in sweep["incomplete"]
    summary = (output_dir / "summary.md").read_text()
    assert "## Incomplete" in summary
    assert sweep["blocks"][0]["failed"]["B"] == SAMPLE_COUNT


@pytest.mark.parametrize(
    "repeats, point, untranscribed, reason",
    [
        pytest.param(
            1, "2_B/c4", 1, "1 generated samples were not transcribed", id="partial"
        ),
        pytest.param(
            2, "3_B/c1_r2", SAMPLE_COUNT, "no scored samples", id="repeat-unscored"
        ),
    ],
)
def test_a_partly_scored_point_leaves_its_leg_without_wer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    one_gpu: None,
    repeats: int,
    point: str,
    untranscribed: int,
    reason: str,
) -> None:
    """A WER from a subset of samples or repeats would compare different audio, so it is withheld."""
    output_dir = tmp_path / "out"
    run_main(
        monkeypatch,
        [
            *TEMPLATE_ARGUMENTS,
            "--order",
            "ABBA",
            "--repeats",
            str(repeats),
            "--concurrencies",
            "1,4",
            "--output-dir",
            str(output_dir),
        ],
        FakeClient(untranscribed={point: untranscribed}),
    )
    sweep = json.loads((output_dir / "sweep.json").read_text())
    leg = point.split("/")[0]
    assert sweep["wer"]["a"]["mean"] is not None
    assert sweep["wer"]["b"]["values"][["2_B", "3_B"].index(leg)] is None
    assert sweep["wer"]["b"]["mean"] is None
    assert sweep["wer"]["b_over_a"] is None
    assert f"{point}: {reason}" in sweep["incomplete"]


@pytest.mark.parametrize(
    "a_values, b_values, noisy",
    [
        pytest.param([2.0, 2.0], [1.0, 1.0], False, id="steady"),
        pytest.param([1.0, 1.4], [1.1, 1.1], True, id="legs-differ-more"),
    ],
)
def test_metric_row_flags_a_difference_smaller_than_the_spread(
    a_values: list[float], b_values: list[float], noisy: bool
) -> None:
    row = metric_row("p50 latency", "s", 3, {"A": a_values, "B": b_values})
    assert row.spread_exceeds_difference is noisy


def test_a_side_missing_a_leg_has_no_mean() -> None:
    row = metric_row("p50 latency", "s", 3, {"A": [1.0, None], "B": [0.5, 0.5]})
    assert row.a == SideStats(mean=None, values=[1.0, None], spread_percent=None)
    assert row.b_over_a is None


def test_render_shows_a_single_leg_side_without_spread(tmp_path: Path) -> None:
    legs = [
        LegRun(name="1_A", side="A", port=1, startup_s=90.0),
        LegRun(name="2_B", side="B", port=2, startup_s=88.0),
    ]
    for leg in legs:
        write_generation(
            tmp_path / leg.name / "c1", leg_latency(tmp_path / leg.name), 1
        )
    summary = summarize(
        legs=legs,
        output_dir=tmp_path,
        concurrencies=[1],
        repeats=1,
        wer_by_leg={"1_A": 0.01, "2_B": 0.012},
        quality_incomplete=[],
        labels={"A": "old", "B": "new"},
        order="AB",
        model_path="tencent/AuK",
        settings={"seed": 1234},
        config_difference={"nfe": (32, 16)},
    )
    text = render(summary)
    assert "| p50 latency (s) | 2.100 | 1.200 | -42.9% | – | – |" in text
    assert "| WER (%) | 1.000 | 1.200 | 20.0% |" in text


def test_a_missing_memory_peak_is_reported(tmp_path: Path) -> None:
    """The client writes a null peak when NVML is unavailable; the memory row must not silently go blank."""
    legs = [
        LegRun(name="1_A", side="A", port=1, startup_s=90.0),
        LegRun(name="2_B", side="B", port=2, startup_s=88.0),
    ]
    for leg in legs:
        write_generation(tmp_path / leg.name / "c1", 1.0, 1)
    speed_file = tmp_path / "1_A/c1/speed_results.json"
    speed = json.loads(speed_file.read_text())
    speed["summary"]["gpu_memory_peak_mib"] = None
    speed_file.write_text(json.dumps(speed))
    summary = summarize(
        legs=legs,
        output_dir=tmp_path,
        concurrencies=[1],
        repeats=1,
        wer_by_leg=None,
        quality_incomplete=[],
        labels={"A": "old", "B": "new"},
        order="AB",
        model_path="tencent/AuK",
        settings={},
        config_difference={"nfe": (32, 16)},
    )
    assert summary.incomplete == ["1_A/c1: no GPU memory peak"]
