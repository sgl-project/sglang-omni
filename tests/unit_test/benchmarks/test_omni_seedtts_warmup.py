# SPDX-License-Identifier: Apache-2.0
"""Omni Seed-TTS benchmark: warmup, speaker references, talker parameters, run options, per-point output directories."""

import argparse
import asyncio
import base64
import io
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from benchmarks.benchmarker import run as benchmark_run
from benchmarks.benchmarker import speech
from benchmarks.benchmarker.options import (
    RunOptions,
    add_run_arguments,
    run_options_from_arguments,
)
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import LoadResult
from benchmarks.benchmarker.task import (
    Benchmark,
    LoadedSamples,
    refuse_unaccepted_options,
)
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.tasks import omni_seedtts as benchmark
from benchmarks.tasks import omni_seedtts_benchmark
from benchmarks.tasks import tts as tts_tasks
from benchmarks.tasks.omni_seedtts_benchmark import OMNI_SEEDTTS_TASK, talker_config
from benchmarks.tasks.tts import (
    ReferenceAudioField,
    TalkerSamplingParams,
    VoiceCloneOmni,
)
from benchmarks.tasks.tts_seedtts import TtsOptions, parse_mixture_loads

OMNI_SEEDTTS_EN = BENCHMARKS["omni/seedtts-en"]


def options_from_cli(*arguments: str) -> RunOptions:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    return run_options_from_arguments(parser.parse_args(list(arguments)))


def check_speech_options(benchmark_entry: Benchmark, options: RunOptions) -> None:
    """What run() refuses before anything loads: the options the task does not accept, then the combinations its engine cannot run."""
    refuse_unaccepted_options(benchmark_entry, options)
    benchmark_entry.task.check(benchmark_entry, options)


def config_from_cli(*arguments: str) -> benchmark.OmniSeedttsBenchmarkConfig:
    """The talker engine config of a run's first load, built the way the run command builds it."""
    options = options_from_cli(*arguments)
    check_speech_options(OMNI_SEEDTTS_EN, options)
    model = options.model or "test"
    return talker_config(
        OMNI_SEEDTTS_EN,
        options,
        model=model,
        concurrency=OMNI_SEEDTTS_TASK.concurrencies(
            OMNI_SEEDTTS_EN, options, model=model
        )[0],
        output_dir=options.output_dir or Path("results"),
    )


@pytest.fixture
def warmup_config(tmp_path):
    measured = tmp_path / "measured.lst"
    measured.write_text("measured|reference|measured.wav|Measured text\n")
    warmup = tmp_path / "warmup.lst"
    warmup.write_text(
        "warm-a|reference A|a.wav|Warmup text A\n"
        "warm-b|reference B|b.wav|Warmup text B\n"
    )
    config = benchmark.OmniSeedttsBenchmarkConfig(
        model="test",
        meta=str(measured),
        warmup=2,
        warmup_meta=str(warmup),
        max_concurrency=2,
        stream=True,
        voice_clone=True,
        disable_tqdm=True,
        output_dir=str(tmp_path / "results"),
    )
    return config


def wav():
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setparams((1, 2, 16000, 160, "NONE", "not compressed"))
        handle.writeframes(b"\x01\x00" * 160)
    return output.getvalue()


@pytest.mark.parametrize("unknown_wav_length", [False, True])
@pytest.mark.parametrize("audio_field", ["audio", "content"])
def test_chat_stream_audio_formats_decode_once(
    monkeypatch: pytest.MonkeyPatch, audio_field: str, unknown_wav_length: bool
) -> None:
    wav_bytes = wav()
    if unknown_wav_length:
        wav_bytes = (
            wav_bytes[:4] + b"\xff" * 4 + wav_bytes[8:40] + b"\xff" * 4 + wav_bytes[44:]
        )
    else:
        pass
    encoded_audio = base64.b64encode(wav_bytes).decode("ascii")
    if audio_field == "audio":
        event = {"choices": [{"delta": {"audio": {"data": encoded_audio}}}]}
    else:
        event = {
            "modality": "audio",
            "choices": [
                {
                    "delta": {"content": encoded_audio},
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 160,
                        "channels": 1,
                    },
                }
            ],
        }
    decode = Mock(wraps=base64.b64decode)
    monkeypatch.setattr(tts_tasks.base64, "b64decode", decode)
    monkeypatch.setattr(tts_tasks.time, "perf_counter", lambda: 12.5)
    pcm_chunks, chunk_times, text_times = [], [], []
    audio_format = tts_tasks._collect_chat_streaming_audio(  # noqa: leading-underscore  # Exercise the existing stream parser directly.
        "data: " + json.dumps(event),
        pcm_chunks,
        None,
        {},
        chunk_times,
        text_times,
    )
    assert audio_format == (16000, 1, 2)
    assert pcm_chunks == [b"\x01\x00" * 160]
    assert chunk_times == [12.5]
    assert text_times == []
    decode.assert_called_once()


@pytest.mark.parametrize(
    "content",
    [
        "Hello, world!",
        base64.b64encode(wav()).decode("ascii"),
        "UklGR!invalid-base64",
    ],
)
def test_chat_stream_untagged_content_stays_text(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    decode = Mock(wraps=base64.b64decode)
    monkeypatch.setattr(tts_tasks.base64, "b64decode", decode)
    monkeypatch.setattr(tts_tasks.time, "perf_counter", lambda: 12.5)
    pcm_chunks, chunk_times, text_times = [], [], []
    audio_format = tts_tasks._collect_chat_streaming_audio(  # noqa: leading-underscore  # Exercise the existing stream parser directly.
        "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}),
        pcm_chunks,
        None,
        {},
        chunk_times,
        text_times,
    )
    assert audio_format is None
    assert pcm_chunks == chunk_times == []
    assert text_times == [12.5]
    decode.assert_not_called()


@pytest.mark.parametrize("audio_marker", ["modality", "metadata"])
@pytest.mark.parametrize(
    "content",
    [
        "!invalid-base64",
        base64.b64encode(b"ordinary non-WAV bytes").decode("ascii"),
        base64.b64encode(b"RIFF\x04\x00\x00\x00WAVE").decode("ascii"),
    ],
)
def test_chat_stream_malformed_audio_is_not_text(
    monkeypatch: pytest.MonkeyPatch, audio_marker: str, content: str
) -> None:
    if audio_marker == "modality":
        event = {"modality": "audio", "choices": [{"delta": {"content": content}}]}
    else:
        event = {
            "choices": [
                {"delta": {"content": content}, "audio_metadata": {"format": "wav"}}
            ]
        }
    monkeypatch.setattr(tts_tasks.time, "perf_counter", Mock(side_effect=[12.5, 13.0]))
    pcm_chunks, chunk_times, text_times = [], [], []
    audio_format = tts_tasks._collect_chat_streaming_audio(  # noqa: leading-underscore  # Exercise the existing stream parser directly.
        "data: " + json.dumps(event), pcm_chunks, None, {}, chunk_times, text_times
    )
    assert audio_format is None
    assert pcm_chunks == chunk_times == text_times == []

    tts_tasks._collect_chat_streaming_audio(  # noqa: leading-underscore  # Exercise the existing stream parser directly.
        'data: {"modality":"text","choices":[{"delta":{"content":"hello"}}]}',
        pcm_chunks,
        audio_format,
        {},
        chunk_times,
        text_times,
    )
    assert text_times == [13.0]
    assert pcm_chunks == chunk_times == []


def test_chat_stream_legacy_audio_and_text_share_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded_audio = base64.b64encode(wav()).decode("ascii")
    event = {
        "choices": [{"delta": {"content": "hello", "audio": {"data": encoded_audio}}}]
    }
    monkeypatch.setattr(tts_tasks.time, "perf_counter", lambda: 12.5)
    pcm_chunks, chunk_times, text_times = [], [], []
    audio_format = tts_tasks._collect_chat_streaming_audio(  # noqa: leading-underscore  # Exercise the existing stream parser directly.
        "data: " + json.dumps(event), pcm_chunks, None, {}, chunk_times, text_times
    )
    assert audio_format == (16000, 1, 2)
    assert pcm_chunks == [b"\x01\x00" * 160]
    assert chunk_times == text_times == [12.5]


@pytest.mark.asyncio
async def test_distinct_warmup_finishes_before_measured_requests(
    monkeypatch, tmp_path, warmup_config
):
    entered, completed = [], []
    both_started = asyncio.Event()

    async def generate(self, session, url, model, sample, lang, **kwargs):
        entered.append(sample.sample_id)
        if sample.sample_id.startswith("warm-"):
            if len(entered) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=2)
        else:
            assert set(completed) == {"warm-a", "warm-b"}
        assert kwargs["stream"] and kwargs["voice_clone"]
        completed.append(sample.sample_id)
        return wav(), 16000, {}

    monkeypatch.setattr(benchmark.VoiceCloneOmni, "generate_speech", generate)
    result = await benchmark.run_omni_seedtts_benchmark(warmup_config)

    assert set(entered[:2]) == {"warm-a", "warm-b"}
    assert entered[2:] == ["measured"]
    assert len(result["per_request"]) == 1
    assert result["config"]["warmup_meta"] == warmup_config.warmup_meta
    output = tmp_path / "results"
    assert {path.name for path in (output / "audio").iterdir()} == {"measured.wav"}
    assert {path.name for path in (output / "warmup" / "audio").iterdir()} == {
        "warm-a.wav",
        "warm-b.wav",
    }
    report = json.loads((output / "warmup" / "results.json").read_text())
    assert report["completed"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [asyncio.TimeoutError, ValueError])
async def test_failed_warmup_is_recorded_and_prevents_measurement(
    monkeypatch, tmp_path, warmup_config, failure
):
    seen = []

    async def generate(self, session, url, model, sample, lang, **kwargs):
        seen.append(sample.sample_id)
        raise failure("warmup failed")

    monkeypatch.setattr(benchmark.VoiceCloneOmni, "generate_speech", generate)
    with pytest.raises(RuntimeError, match="warmup.*0/2"):
        await benchmark.run_omni_seedtts_benchmark(warmup_config)
    assert set(seen) == {"warm-a", "warm-b"}
    report = json.loads((tmp_path / "results/warmup/results.json").read_text())
    assert report["completed"] == 0
    assert all(not result["is_success"] for result in report["results"])


@pytest.mark.asyncio
async def test_zero_warmup_does_not_load_separate_dataset(monkeypatch, warmup_config):
    warmup_config.warmup = 0
    warmup_config.warmup_meta = "does-not-exist.lst"
    seen = []

    async def generate(self, session, url, model, sample, lang, **kwargs):
        seen.append(sample.sample_id)
        return wav(), 16000, {}

    monkeypatch.setattr(benchmark.VoiceCloneOmni, "generate_speech", generate)
    await benchmark.run_omni_seedtts_benchmark(warmup_config)
    assert seen == ["measured"]


@pytest.mark.asyncio
async def test_separate_warmup_requires_enough_samples(warmup_config):
    warmup_config.warmup = 3
    with pytest.raises(ValueError, match="3.*2"):
        await benchmark.run_omni_seedtts_benchmark(warmup_config)


def test_cli_accepts_separate_warmup_dataset():
    config = config_from_cli(
        "--dataset-source",
        "measured.lst",
        "--warmup-source",
        "warmup.lst",
        "--warmup",
        "2",
    )
    assert config.meta == "measured.lst"
    assert config.warmup_meta == "warmup.lst" and config.warmup == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reference_audio_field, voice_clone",
    [(None, True), ("audio.ref_audio", True), ("audio.ref_audio", False)],
)
async def test_speaker_reference_transport_reaches_warmup_and_measured_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    warmup_config: benchmark.OmniSeedttsBenchmarkConfig,
    reference_audio_field: str | None,
    voice_clone: bool,
) -> None:
    warmup_config.stream = False
    warmup_config.voice_clone = voice_clone
    if reference_audio_field is not None:
        warmup_config.reference_audio_field = reference_audio_field
    reference = wav()
    if voice_clone:
        for filename in ("a.wav", "b.wav", "measured.wav"):
            (tmp_path / filename).write_bytes(reference)

    response = AsyncMock()
    response.status = 200
    response.json.return_value = {
        "choices": [{"message": {"audio": {"data": base64.b64encode(wav()).decode()}}}]
    }
    request = AsyncMock()
    request.__aenter__.return_value = response
    post = Mock(return_value=request)
    monkeypatch.setattr(benchmark.aiohttp.ClientSession, "post", post)

    results = await benchmark.run_omni_seedtts_benchmark(warmup_config)

    assert post.call_count == 3
    for call in post.call_args_list:
        payload = call.kwargs["json"]
        if voice_clone and reference_audio_field is None:
            assert payload["audios"][0].endswith(".wav")
            assert payload["audio"] == {"format": "wav"}
            assert "Listen to the audio above" in payload["messages"][-1]["content"]
        elif voice_clone:
            assert "audios" not in payload
            prefix, encoded = payload["audio"]["ref_audio"].split(",", 1)
            assert prefix == "data:audio/wav;base64"
            assert base64.b64decode(encoded, validate=True) == reference
            assert (
                "Please read the following text out loud"
                in payload["messages"][-1]["content"]
            )
        else:
            assert "audios" not in payload
            assert payload["audio"] == {"format": "wav"}
    assert results["config"]["reference_audio_field"] == (
        reference_audio_field or "audios"
    )
    assert (tmp_path / "results/audio/measured.wav").read_bytes() == wav()


def test_cli_selects_explicit_speaker_reference_transport() -> None:
    config = config_from_cli(
        "--voice-clone", "--reference-audio-field", "audio.ref_audio"
    )
    assert config.voice_clone
    assert config.reference_audio_field == "audio.ref_audio"


@dataclass(kw_only=True)
class ForwardedSpeech:
    sample_id: str
    seed: int | None
    reference_audio_data: str | None
    talker_params: TalkerSamplingParams | None


class RecordedGenerateSpeech(Protocol):
    async def __call__(
        self,
        session: aiohttp.ClientSession,
        api_url: str,
        model_name: str,
        sample: SampleInput,
        lang: str,
        *,
        speaker: str = ...,
        max_tokens: int | None = ...,
        temperature: float = ...,
        seed: int | None = ...,
        voice_clone: bool = ...,
        stream: bool = ...,
        system_prompt: str | None = ...,
        chunk_times_out: list[float] | None = ...,
        text_first_time_holder: list[float] | None = ...,
        reference_audio_field: ReferenceAudioField = ...,
        reference_audio_data: str | None = ...,
        talker_params: TalkerSamplingParams | None = ...,
    ) -> tuple[bytes, float, dict[str, int]]: ...


def recording_generate_speech(
    forwarded: list[ForwardedSpeech],
) -> RecordedGenerateSpeech:
    async def generate_speech(
        self: VoiceCloneOmni,
        session: aiohttp.ClientSession,
        api_url: str,
        model_name: str,
        sample: SampleInput,
        lang: str,
        *,
        speaker: str = "Ethan",
        max_tokens: int | None = None,
        temperature: float = 0.7,
        seed: int | None = None,
        voice_clone: bool = False,
        stream: bool = False,
        system_prompt: str | None = None,
        chunk_times_out: list[float] | None = None,
        text_first_time_holder: list[float] | None = None,
        reference_audio_field: ReferenceAudioField = "audios",
        reference_audio_data: str | None = None,
        talker_params: TalkerSamplingParams | None = None,
    ) -> tuple[bytes, float, dict[str, int]]:
        forwarded.append(
            ForwardedSpeech(
                sample_id=sample.sample_id,
                seed=seed,
                reference_audio_data=reference_audio_data,
                talker_params=talker_params,
            )
        )
        return wav(), 0.0, {}

    return generate_speech


@pytest.mark.asyncio
async def test_inline_reference_is_preloaded_and_seed_forwarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = tmp_path / "ref.wav"
    reference.write_bytes(wav())
    meta = tmp_path / "measured.lst"
    meta.write_text(f"measured|reference|{reference}|Measured text\n")
    config = benchmark.OmniSeedttsBenchmarkConfig(
        model="test",
        meta=str(meta),
        warmup=0,
        max_concurrency=1,
        voice_clone=True,
        reference_audio_field="audio.ref_audio",
        seed=7,
        disable_tqdm=True,
        output_dir=str(tmp_path / "results"),
    )
    expected_reference = "data:audio/wav;base64," + base64.b64encode(wav()).decode(
        "ascii"
    )
    forwarded: list[ForwardedSpeech] = []

    monkeypatch.setattr(
        benchmark.VoiceCloneOmni,
        "generate_speech",
        recording_generate_speech(forwarded),
    )
    benchmark_results = await benchmark.run_omni_seedtts_benchmark(config)

    assert forwarded == [
        ForwardedSpeech(
            sample_id="measured",
            seed=7,
            reference_audio_data=expected_reference,
            talker_params={},
        )
    ]
    assert benchmark_results["config"]["seed"] == 7
    assert benchmark_results["config"]["temperature"] == 0.7


@pytest.mark.asyncio
async def test_inline_reference_requires_preloaded_data() -> None:
    sample = SampleInput(
        sample_id="missing-reference",
        ref_text="reference transcript",
        ref_audio="missing.wav",
        target_text="target transcript",
    )
    async with aiohttp.ClientSession() as session:
        with pytest.raises(ValueError, match="preloaded reference audio"):
            await VoiceCloneOmni().generate_speech(
                session,
                "http://localhost",
                "test",
                sample,
                "en",
                voice_clone=True,
                reference_audio_field="audio.ref_audio",
            )


def test_cli_accepts_seed() -> None:
    assert config_from_cli("--seed", "3").seed == 3


def test_cli_parses_talker_and_sweep_flags() -> None:
    arguments = [
        "--talker-temperature",
        "0.6",
        "--talker-top-k",
        "10",
        "--concurrency",
        "1,16",
        "--repeats",
        "2",
    ]
    options = options_from_cli(*arguments)
    config = config_from_cli(*arguments)
    assert (config.talker_temperature, config.talker_top_k) == (0.6, 10)
    assert config.talker_top_p is None and config.talker_repetition_penalty is None
    assert options.concurrency == [1, 16] and options.repeats == 2
    assert config.max_concurrency == 1


def test_results_config_records_talker_params() -> None:
    config = benchmark.OmniSeedttsBenchmarkConfig(
        model="test", meta="measured.lst", talker_top_p=0.9
    )
    results_config = (
        benchmark._build_results_config(  # noqa: leading-underscore  # production name
            config, base_url="http://localhost:8000"
        )
    )
    assert results_config["talker_top_p"] == 0.9
    assert results_config["talker_top_k"] is None


@pytest.mark.asyncio
async def test_talker_params_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    warmup_config: benchmark.OmniSeedttsBenchmarkConfig,
) -> None:
    warmup_config.warmup = 0
    warmup_config.talker_temperature = 0.6
    forwarded: list[ForwardedSpeech] = []

    monkeypatch.setattr(
        benchmark.VoiceCloneOmni,
        "generate_speech",
        recording_generate_speech(forwarded),
    )
    benchmark_results = await benchmark.run_omni_seedtts_benchmark(warmup_config)
    assert [call.talker_params for call in forwarded] == [{"talker_temperature": 0.6}]
    assert benchmark_results["config"]["talker_temperature"] == 0.6


@pytest.mark.asyncio
async def test_sweep_writes_per_level_runs_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    warmup_config: benchmark.OmniSeedttsBenchmarkConfig,
) -> None:
    monkeypatch.setattr(
        benchmark.VoiceCloneOmni,
        "generate_speech",
        recording_generate_speech([]),
    )
    loads: list[LoadResult] = []
    await OMNI_SEEDTTS_TASK.measure_loads(
        OMNI_SEEDTTS_EN,
        LoadedSamples(
            samples=[],
            unique_count=0,
            dataset_id="seedtts",
            revision=None,
            language="en",
        ),
        options_from_cli(
            "--dataset-source",
            warmup_config.meta,
            "--warmup",
            "0",
            "--concurrency",
            "1,2",
            "--repeats",
            "2",
        ),
        model="test",
        output_dir=tmp_path / "sweep",
        loads=loads,
        keep_records=lambda records: None,
        server_identity={},
    )

    assert [load.concurrency for load in loads] == [1, 2]
    for load in loads:
        assert (load.requests, load.failed) == (2, 0)
        throughput = load.aggregate["speed.throughput_rps"]
        assert throughput.n == 2
        # note (wilsonzheng0327): a pass that recorded no wall time read as 0 requests per second.
        assert 0 < throughput.min <= throughput.mean
        assert [repeat.repeat for repeat in load.repeats] == [1, 2]
        for repeat in load.repeats:
            assert repeat.details["config"]["max_concurrency"] == load.concurrency
    run_dirs = {path.name for path in (tmp_path / "sweep").iterdir()}
    assert run_dirs == {"c1_r1", "c1_r2", "c2_r1", "c2_r2"}


@pytest.mark.parametrize("arguments", [["--repeats", "0"], ["--concurrency", ""]])
def test_sweep_rejects_non_positive_repeats_and_empty_concurrencies(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit):
        options_from_cli(*arguments)


def test_talker_config_takes_the_benchmark_defaults_and_the_run_overrides() -> None:
    defaults = config_from_cli()
    assert (defaults.max_new_tokens, defaults.temperature) == (256, 0.7)
    assert (defaults.speaker, defaults.lang) == ("Ethan", "en")
    assert defaults.warmup is None and defaults.warmup_meta is None

    named = config_from_cli(
        "--max-tokens",
        "64",
        "--temperature",
        "0",
        "--speaker",
        "Chelsie",
        "--system-prompt",
        "Read the text.",
        "--stream",
        "--base-url",
        "http://127.0.0.1:9000",
    )
    assert (named.max_new_tokens, named.temperature) == (64, 0.0)
    assert (named.speaker, named.system_prompt) == ("Chelsie", "Read the text.")
    assert named.stream and named.base_url == "http://127.0.0.1:9000"


@pytest.mark.parametrize(
    "arguments", [["--monitor"], ["--concurrency", "0", "--request-rate", "4"]]
)
def test_talker_refuses_monitor_and_uncapped_concurrency(arguments: list[str]) -> None:
    with pytest.raises(ValueError, match="takes no --monitor or --concurrency 0"):
        check_speech_options(OMNI_SEEDTTS_EN, options_from_cli(*arguments))


def test_talker_run_refuses_a_tts_option_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load_samples(*arguments: object) -> None:
        raise AssertionError("the dataset loaded before the options were checked")

    monkeypatch.setattr(OMNI_SEEDTTS_TASK, "load", load_samples)
    options = RunOptions(model="m", tts=TtsOptions(mixture=parse_mixture_loads("4+2")))
    with pytest.raises(ValueError, match="takes no tts options"):
        benchmark_run.run("omni/seedtts-en", options)


def test_score_rebuilds_the_talker_pass_and_points_it_at_the_asr_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The talker's transcription reads the ASR port from its config, so score must set it there, and rate every clip the pass generated."""
    saved_pass = {
        "summary": {
            "total_requests": 1,
            "completed_requests": 1,
            "failed_requests": 0,
            "wall_clock_s": 1.0,
        },
        "per_request": [{"id": "first", "is_success": True}],
        "config": {
            "model": "omni",
            "meta": "measured.lst",
            "speaker": "Chelsie",
            "voice_clone": True,
            "max_samples": 20,
            "warmup": 8,
            "lang": "en",
            "max_concurrency": 8,
        },
    }
    (tmp_path / "speed_results.json").write_text(json.dumps(saved_pass))
    (tmp_path / "generated.json").write_text(
        json.dumps([{"sample_id": "first", "wav_path": "first.wav"}])
    )
    seen: list[benchmark.OmniSeedttsBenchmarkConfig] = []

    def transcribe(
        config: benchmark.OmniSeedttsBenchmarkConfig,
    ) -> dict[str, dict[str, float]]:
        seen.append(config)
        return {
            "wer_summary": {
                "wer_corpus": 0.1,
                "wer_per_sample_max": 0.2,
                "wer_below_50_corpus": 0.1,
                "n_above_50_pct_wer": 0,
                "evaluated": 1,
            }
        }

    monkeypatch.setattr(omni_seedtts_benchmark, "evaluate_generated_audio", transcribe)
    [repeat] = speech.score(
        tmp_path,
        metrics=["wer"],
        asr_base_url="http://127.0.0.1:9100",
        benchmark_id="omni/seedtts-en",
    )
    [config] = seen
    assert (config.port, config.lang, config.speaker) == (9100, "en", "Chelsie")
    assert (config.max_samples, config.warmup, config.voice_clone) == (None, None, True)
    assert repeat.accuracy["wer"] == 0.1


def test_a_talker_option_is_refused_for_another_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_load(benchmark_entry: object, options: RunOptions) -> None:
        raise AssertionError("loaded samples before refusing the option")

    monkeypatch.setattr(BENCHMARKS["tts/seedtts-en"].task, "load", must_not_load)
    with pytest.raises(ValueError, match="takes no talker options"):
        benchmark_run.run(
            "tts/seedtts-en",
            RunOptions(model="m", talker=benchmark.TalkerOptions(voice_clone=True)),
        )
