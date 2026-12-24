# SPDX-License-Identifier: Apache-2.0
"""The installed runtime: what each binary serves and checks before it reads a checkpoint, and that the directory runs on its own."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from native_server import EVENT_TIMEOUT_SECONDS, EXIT_TIMEOUT_SECONDS, SupervisedServer

# The model kinds Voxt starts each server with.
SERVED_KINDS = {
    "auk_server": ("auk",),
    "qwen3_asr_server": ("qwen3_asr", "silero_vad", "sortformer"),
    "whisper_server": ("whisper",),
    "cohere_transcribe_server": ("cohere_transcribe",),
    "cohere2_transcribe_server": ("cohere_transcribe_2",),
    "moss_transcribe_diarize_server": ("moss_transcribe_diarize",),
    "nemotron_asr_server": ("nemotron_asr",),
    "parakeet_server": ("parakeet",),
    "sensevoice_server": ("sensevoice",),
    "arkasr_server": ("arkasr",),
    "funasr_server": ("funasr",),
    "voxtral_tts_server": ("voxtral_tts",),
    "qwen3_tts_server": ("qwen3_tts",),
    "cosyvoice3_server": ("cosyvoice3",),
    "fishaudio_drama3_server": ("fishaudio_drama3",),
    "fish_s2_pro_server": ("fish_s2_pro",),
    "music3_server": ("minimax_music3",),
    "ming3_audio_server": ("ming3_audio",),
    "ming_tts_server": ("ming_tts",),
    "gpt_sovits_server": ("gpt_sovits",),
    "haru_server": ("haru",),
    "firered_tts3_server": ("firered_tts3",),
    "amphionlive_server": ("amphionlive",),
}
SYSTEM_LIBRARY_PREFIXES = ("/usr/lib/", "/System/Library/")


@pytest.mark.parametrize("chunk_duration", ["nan", "inf", "-1", "0", "1", "600"])
def test_parakeet_cli_rejects_bad_chunk_duration_before_loading(
    runtime_bin: Path, chunk_duration: str, tmp_path: Path
) -> None:
    """Invalid lengths must fail before a checkpoint or an encoder is loaded."""
    completed = subprocess.run(
        [
            str(runtime_bin / "parakeet_transcribe"),
            "--model-path",
            str(tmp_path),
            "--chunk-duration",
            chunk_duration,
        ],
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 2
    assert "chunk_duration must be" in completed.stderr
    assert "config.json" not in completed.stderr


def mach_o_load_commands(path: Path) -> tuple[list[str], list[str]]:
    """The libraries path links and its run-path search entries, without its own install name."""
    libraries = subprocess.run(
        ["otool", "-L", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]
    install_name = subprocess.run(
        ["otool", "-D", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]
    load_commands = subprocess.run(
        ["otool", "-l", str(path)], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    run_paths = [
        load_commands[index + 2].split()[1]
        for index, line in enumerate(load_commands)
        if line.strip() == "cmd LC_RPATH"
    ]
    linked = [line.split()[0] for line in libraries]
    return [library for library in linked if library not in install_name], run_paths


def test_every_installed_server_is_listed(runtime_bin: Path) -> None:
    assert sorted(path.name for path in runtime_bin.glob("*_server")) == sorted(
        SERVED_KINDS
    )


@pytest.mark.parametrize("binary", sorted(SERVED_KINDS))
def test_a_server_serves_only_its_listed_kinds(runtime_bin: Path, binary: str) -> None:
    kinds = SERVED_KINDS[binary]
    expected = (
        f"only --model-kind {kinds[0]} is served"
        if len(kinds) == 1
        else f"--model-kind must be {', '.join(kinds[:-1])} or {kinds[-1]}"
    )
    completed = subprocess.run(
        [
            str(runtime_bin / binary),
            "--supervised",
            "--model-kind",
            "not_a_model_kind",
            "--model-directory",
            "x",
        ],
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert expected in completed.stderr


@pytest.mark.parametrize(
    ("binary", "model_kind"),
    [
        (binary, kind)
        for binary, kinds in sorted(SERVED_KINDS.items())
        for kind in kinds
    ],
)
def test_a_load_without_a_checkpoint_reports_failed(
    runtime_bin: Path, tmp_path: Path, binary: str, model_kind: str
) -> None:
    """Voxt shows the failed event's reason; a crash in the loader sends none."""
    server = SupervisedServer(runtime_bin / binary, model_kind, tmp_path)
    assert server.first_event["event"] == "failed"
    assert server.first_event["reason"].startswith("model load failed: ")
    assert server.process.wait(timeout=EVENT_TIMEOUT_SECONDS) == 1


@pytest.mark.parametrize(
    ("binary", "flags", "message"),
    [
        ("cohere2_transcribe_server", ("--transcript-mode", "bad"), "--transcript-mode must be verbatim or clean"),
        ("cohere2_transcribe_server", ("--first-decode-ms", "0"), "invalid realtime interval"),
        ("cohere2_transcribe_server", ("--decode-interval-ms", "-1"), "invalid realtime interval"),
        ("cohere2_transcribe_server", ("--max-segment-seconds", "36"), "between 2 and 35 s"),
        ("cohere2_transcribe_server", ("--max-segment-seconds", "1s"), "invalid value for --max-segment-seconds"),
        ("qwen3_asr_server", ("--max-segment-seconds", "0"), "--max-segment-seconds must span one sample"),
        ("qwen3_asr_server", ("--max-segment-seconds", "0.00001"), "--max-segment-seconds must span one sample"),
        ("qwen3_asr_server", ("--decode-interval-ms", "0"), "--decode-interval-ms must be positive"),
        ("qwen3_asr_server", ("--first-decode-ms", "-1"), "--first-decode-ms must not be negative"),
        ("qwen3_asr_server", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("qwen3_asr_server", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("qwen3_asr_server", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("moss_transcribe_diarize_server", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("moss_transcribe_diarize_server", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("arkasr_server", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("arkasr_server", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("funasr_server", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("funasr_server", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("funasr_server", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("qwen3_asr_server", ("--cache-limit-mb", "-2"), "--cache-limit-mb must be 0 to 1073741824"),
        ("qwen3_asr_server", ("--max-batch", "0"), "--max-batch must be at least 1"),
        ("qwen3_asr_server", ("--max-batch", "-3"), "--max-batch must be at least 1"),
        ("qwen3_asr_server", ("--keep-weights-resident", "yes"), "--keep-weights-resident must be on or off"),
        ("music3_server", ("--request-timeout-s", "0"), "--request-timeout-s must be above 0"),
        ("music3_server", ("--stage-offload-components", "ar"), "requires both ar,dit"),
        ("music3_server", ("--stage-offload-components", "ar,dit,other"), "requires both ar,dit"),
        ("music3_server", ("--stage-offload-components", ""), "requires both ar,dit"),
        ("cosyvoice3_server", ("--max-queued-requests", "-1"), "--max-queued-requests must not be negative"),
        ("cosyvoice3_server", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("cosyvoice3_server", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("cosyvoice3_server", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("ming3_audio_server", ("--context-length", "0"), "--context-length must be a positive integer"),
        ("ming3_audio_server", ("--speculative-algorithm", "EAGLE3"), "--speculative-algorithm must be NEXTN"),
        ("fish_s2_pro_server", ("--max-queued-requests", "-1"), "--max-queued-requests must not be negative"),
        ("fish_s2_pro_server", ("--request-timeout-s", "0"), "--request-timeout-s must be above 0"),
        ("gpt_sovits_server", ("--max-semantic-batch", "0"), "--max-semantic-batch must be at least 1"),
        ("gpt_sovits_server", ("--max-decode-batch", "-1"), "--max-decode-batch must be at least 1"),
        ("gpt_sovits_server", ("--semantic-bits", "8"), "--semantic-bits must be 6 or 16"),
        ("gpt_sovits_server", ("--allowed-local-media-path", "does-not-exist"), "--allowed-local-media-path must be a directory"),
        ("whisper_server", ("--draft-steps", "0"), "--draft-steps must be at least 1"),
        ("whisper_server", ("--draft-steps", "3"), "--draft-steps needs --draft-model-path"),
        ("haru_server", ("--warmup-frames", "-1"), "--warmup-frames must be >= 0"),
        ("haru_server", ("--input-sample-rate", "8000"), "--input-sample-rate must be 16000 or 24000"),
        ("firered_tts3_server", ("--max-queued-requests", "-1"), "--max-queued-requests must not be negative"),
        ("firered_tts3_server", ("--request-timeout-s", "0"), "--request-timeout-s must be above 0"),
        ("firered_tts3_server", ("--allowed-local-media-path", "does-not-exist"), "--allowed-local-media-path must be a directory"),
        ("amphionlive_server", ("--warmup-frames", "-1"), "--warmup-frames must be >= 0"),
        ("amphionlive_server", ("--mlp-bits", "3"), "--mlp-bits must be 0, 4, 6 or 8"),
        ("amphionlive_server", ("--idle-pause", "maybe"), "--idle-pause must be 0, 1, true or false"),
        ("amphionlive_server", ("--vad-path", "does-not-exist"), "--vad-path must be an existing directory"),
        ("amphionlive_server", ("--talker-backend", "dots"), "--talker-backend must be none or qwen3_tts"),
        ("amphionlive_server", ("--talker-backend", "qwen3_tts"), "--talker-backend qwen3_tts requires --talker-model-path"),
        ("amphionlive_server", ("--output-sample-rate", "16000"), "--output-sample-rate must be 24000 or 48000"),
        ("amphionlive_server", ("--mode", "chat"), "--mode must be qa or delegation"),
        ("amphionlive_server", ("--language", "fr"), "--language must be en or zh"),
    ],
)  # fmt: skip
def test_invalid_server_flags_exit_before_the_load(
    runtime_bin: Path, binary: str, flags: tuple[str, ...], message: str
) -> None:
    completed = subprocess.run(
        [str(runtime_bin / binary), "--supervised", "--model-directory", "x", *flags],
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert message in completed.stderr


@pytest.mark.parametrize(
    ("binary", "flags", "message"),
    [
        *[
            ("qwen3_asr_transcribe", ("--repetition-penalty", penalty), "--repetition-penalty must be positive and finite")
            for penalty in ("0", "-1", "nan", "inf")
        ],
        ("qwen3_asr_transcribe", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("arkasr_transcribe", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("arkasr_transcribe", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("funasr_transcribe", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("funasr_transcribe", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("funasr_transcribe", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("cosyvoice3_synthesize", ("--draft-policy", "unknown"), "--draft-policy must be adaptive or fixed"),
        ("cosyvoice3_synthesize", ("--draft-bits", "-1"), "--draft-bits must be 4, 6 or 8"),
        ("cosyvoice3_synthesize", ("--draft-bits", "8"), "--draft-bits needs --draft-model-path"),
        ("music3_synthesize", ("--stage-offload-components", "dit"), "requires both ar,dit"),
        ("ming3_audio_chat", ("--context-length", "0"), "--context-length must be a positive integer"),
        ("ming3_audio_chat", ("--speculative-algorithm", "EAGLE3"), "--speculative-algorithm must be NEXTN"),
        ("whisper_transcribe", ("--draft-steps", "0"), "--draft-steps must be at least 1"),
        ("whisper_transcribe", ("--draft-steps", "3"), "--draft-steps needs --draft-model-path"),
        ("firered_tts3_synthesize", ("--task-type", "invalid"), "task_type must be one of: Base, VoiceDesign, SemanticEdit, AcousticEdit"),
    ],
)  # fmt: skip
def test_invalid_tool_flags_fail_before_the_load(
    runtime_bin: Path, binary: str, flags: tuple[str, ...], message: str
) -> None:
    completed = subprocess.run(
        [str(runtime_bin / binary), "--model-path", "does-not-exist", *flags],
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_SECONDS,
    )
    assert completed.returncode != 0
    assert message in completed.stderr


def test_the_runtime_links_only_the_system_and_itself(runtime_bin: Path) -> None:
    """A build-tree path left in a binary works on the build machine and nowhere else."""
    assert (runtime_bin / "mlx.metallib").is_file()
    for path in sorted(runtime_bin.iterdir()):
        if path.suffix == ".metallib" or path.name == "gpt_sovits_text_data":
            continue
        else:
            pass
        libraries, run_paths = mach_o_load_commands(path)
        assert set(run_paths) <= {"@loader_path"}, path.name
        for library in libraries:
            if library.startswith(SYSTEM_LIBRARY_PREFIXES):
                pass
            else:
                assert library.startswith("@rpath/"), (path.name, library)
                assert (runtime_bin / library.removeprefix("@rpath/")).is_file(), (
                    path.name,
                    library,
                )
