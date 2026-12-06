# SPDX-License-Identifier: Apache-2.0
"""Drama 3 stage factories on CPU: codec path resolution and what each factory builds."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Literal

import pytest
import torch
from tokenizers import Tokenizer

from sglang_omni.models.fishaudio_drama3 import stages
from sglang_omni.models.fishaudio_drama3.config import (
    DEFAULT_CODEC_PATH,
    DEFAULT_MAX_NEW_TOKENS_CAP,
    Drama3VocoderFactoryArgs,
)
from sglang_omni.models.fishaudio_drama3.engine_builder import Drama3EngineBuilder
from sglang_omni.models.fishaudio_drama3.reference_encode import (
    GRAPH_WARMUP_RUNS,
    Drama3ReferenceEncodeHook,
)
from sglang_omni.models.fishaudio_drama3.speech_request import Drama3SpeechPreprocessor
from sglang_omni.models.fishaudio_drama3.vocoder import (
    Drama3IncrementalVocoderScheduler,
    Drama3VocoderScheduler,
)
from sglang_omni.models.fishaudio_drama3.window_graphs import WindowGraphDecoder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac import (
    WindowLimitedTransformer,
)
from sglang_omni.models.fishaudio_s2_pro.stages import FishReferenceEncodeHook
from sglang_omni.models.fishaudio_s2_pro.streaming_vocoder import WindowDecoder
from tests.unit_test.fishaudio_drama3.test_prompt import (
    DEFAULT_SYSTEM_TURN,
    END,
    USER,
    VOICE_TURN,
    build_toy_tokenizer,
    expected_rows,
)
from tests.unit_test.fishaudio_drama3.test_speech_request import (
    generation_input_of,
    lowered,
    refused,
    toy_config,
)
from tests.unit_test.fishaudio_drama3.test_vocoder import (
    SHAPES_TO_214,
    FrameNumberCodec,
    RecordingBatchDecoder,
    chunk_message,
    drained,
    final_audio,
    final_payload,
    numbered_frames,
    random_codec_frames,
    streamed_audio,
)
from tests.unit_test.fishaudio_s2_pro.test_vocoder import tiny_codec
from tests.unit_test.fixtures.fishaudio_codec import (
    CpuCodecGraphBoundary,
    tiny_fishaudio_codec,
)

COMMIT = "1de9996b6be38b745688de084d87a5633f714e4e"


class HubDownloads:
    """Stands in for hf_hub_download and records each call."""

    def __init__(self, local_file: Path) -> None:
        self.local_file = local_file
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, repo_id: str, filename: str, *, revision: str) -> str:
        self.calls.append((repo_id, filename, revision))
        return str(self.local_file)


@pytest.fixture
def hub_downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> HubDownloads:
    downloads = HubDownloads(tmp_path / "snapshot" / "codec.pth")
    monkeypatch.setattr(stages, "hf_hub_download", downloads)
    return downloads


def test_a_local_codec_file_or_directory_resolves_without_the_hub(
    hub_downloads: HubDownloads, tmp_path: Path
) -> None:
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")

    assert stages.resolve_codec_directory(str(codec_file)) == str(tmp_path)
    assert stages.resolve_codec_directory(str(tmp_path)) == str(tmp_path)
    assert hub_downloads.calls == []


def test_a_hub_codec_downloads_only_codec_pth_at_its_commit(
    hub_downloads: HubDownloads,
) -> None:
    assert stages.resolve_codec_directory(DEFAULT_CODEC_PATH) == str(
        hub_downloads.local_file.parent
    )
    assert hub_downloads.calls == [("fishaudio/s2-pro", "codec.pth", COMMIT)]


@pytest.mark.parametrize(
    "codec_path",
    [
        pytest.param("fishaudio/s2-pro", id="no-revision"),
        pytest.param("fishaudio/s2-pro@main", id="branch"),
        pytest.param(f"fishaudio/s2-pro@{COMMIT[:7]}", id="short-commit"),
        pytest.param(f"fishaudio/s2-pro@{COMMIT.upper()}", id="upper-case-commit"),
        pytest.param("missing/codec.pth", id="missing-file"),
    ],
)
def test_a_codec_path_that_could_drift_or_does_not_exist_is_refused(
    hub_downloads: HubDownloads, codec_path: str
) -> None:
    with pytest.raises(ValueError, match="names no codec.pth file"):
        stages.resolve_codec_directory(codec_path)
    assert hub_downloads.calls == []


def test_a_codec_file_of_another_name_is_refused(
    hub_downloads: HubDownloads, tmp_path: Path
) -> None:
    renamed_codec_file = tmp_path / "renamed-codec.pth"
    renamed_codec_file.write_bytes(b"")

    with pytest.raises(ValueError, match="names no codec.pth file"):
        stages.resolve_codec_directory(str(renamed_codec_file))


def test_a_directory_without_codec_pth_is_refused(
    hub_downloads: HubDownloads, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="names no codec.pth file"):
        stages.resolve_codec_directory(str(tmp_path))


class CodecLoads:
    """Stands in for load_codec and records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, checkpoint_dir: str, device: str) -> FrameNumberCodec:
        self.calls.append((checkpoint_dir, device))
        return FrameNumberCodec()


@pytest.fixture
def codec_loads(monkeypatch: pytest.MonkeyPatch) -> CodecLoads:
    loads = CodecLoads()
    monkeypatch.setattr(stages, "load_codec", loads)
    return loads


def write_toy_checkpoint(tmp_path: Path) -> Tokenizer:
    tokenizer = build_toy_tokenizer()
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    tokenizer.save(str(checkpoint_dir / "tokenizer.json"))
    toy_config(tokenizer).save_pretrained(str(checkpoint_dir))
    (tmp_path / "codec.pth").write_bytes(b"")
    return tokenizer


def test_preprocessing_reads_the_checkpoint_and_loads_the_codec_on_cpu(
    codec_loads: CodecLoads, tmp_path: Path
) -> None:
    tokenizer = write_toy_checkpoint(tmp_path)
    rows = expected_rows(
        tokenizer, DEFAULT_SYSTEM_TURN + [USER, "<|speaker:0|> hello", END, VOICE_TURN]
    )

    scheduler = stages.create_preprocessing_executor(
        str(tmp_path / "checkpoint"),
        device="cpu",
        max_concurrency=2,
        max_prompt_rows=rows.shape[0],
        codec_path=str(tmp_path / "codec.pth"),
        reference_encode_dtype="float32",
        max_reference_audio_seconds=30.0,
        reference_encode_graph_max_seconds=20.0,
    )

    preprocessor = scheduler.fn
    assert isinstance(preprocessor, Drama3SpeechPreprocessor)
    assert scheduler.max_concurrency == 2
    assert codec_loads.calls == [(str(tmp_path), "cpu")]
    hook = preprocessor.reference_encoder.hook
    assert isinstance(hook, FishReferenceEncodeHook)
    assert (hook.device, hook.autocast_dtype, hook.max_reference_audio_seconds) == (
        torch.device("cpu"),
        None,
        30.0,
    )
    assert torch.equal(
        generation_input_of(preprocessor(lowered({"input": "hello"}))).prompt_rows,
        rows,
    )
    assert "maximum allowed length" in refused(
        preprocessor, lowered({"input": "hello there"})
    )


def test_a_bfloat16_reference_encode_on_the_cpu_is_refused(
    codec_loads: CodecLoads, tmp_path: Path
) -> None:
    write_toy_checkpoint(tmp_path)

    with pytest.raises(ValueError, match="reference_encode_dtype to float32"):
        stages.create_preprocessing_executor(
            str(tmp_path / "checkpoint"),
            device="cpu",
            max_concurrency=1,
            max_prompt_rows=64,
            codec_path=str(tmp_path / "codec.pth"),
            reference_encode_dtype="bfloat16",
            max_reference_audio_seconds=60.0,
            reference_encode_graph_max_seconds=20.0,
        )

    assert codec_loads.calls == []


class EncodeRecordingCodec:
    sample_rate: int = 44100
    frame_length: int = 2048

    def __init__(self) -> None:
        self.encoded_shapes: list[tuple[int, ...]] = []

    def fold_weight_norm(self) -> None:
        pass

    def encode_padded(self, audio: torch.Tensor) -> torch.Tensor:
        self.encoded_shapes.append(tuple(audio.shape))
        return torch.zeros(
            (1, 10, audio.shape[-1] // self.frame_length),
            dtype=torch.long,
            device=audio.device,
        )


@pytest.mark.parametrize(
    ("device", "reference_encode_dtype", "expected_encoded_shapes"),
    [
        pytest.param("cpu", "float32", [], id="cpu"),
        pytest.param(
            "cuda",
            "bfloat16",
            [(1, 1, 22 * EncodeRecordingCodec.frame_length)],
            id="cuda",
            marks=pytest.mark.accelerator,
        ),
    ],
)
def test_preprocessing_warms_the_encoder_up_once_on_an_accelerator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: str,
    reference_encode_dtype: Literal["float32", "bfloat16"],
    expected_encoded_shapes: list[tuple[int, ...]],
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    else:
        pass
    write_toy_checkpoint(tmp_path)
    codec = EncodeRecordingCodec()
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint_dir, device: codec)
    monkeypatch.setattr(Drama3ReferenceEncodeHook, "encode_padded", codec.encode_padded)

    stages.create_preprocessing_executor(
        str(tmp_path / "checkpoint"),
        device=device,
        max_concurrency=1,
        max_prompt_rows=64,
        codec_path=str(tmp_path / "codec.pth"),
        reference_encode_dtype=reference_encode_dtype,
        max_reference_audio_seconds=60.0,
        reference_encode_graph_max_seconds=0.0,
    )

    assert codec.encoded_shapes == expected_encoded_shapes


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "autocast_dtype", [torch.bfloat16, None], ids=["bfloat16", "float32"]
)
def test_graphed_reference_encodes_return_the_eager_codes(
    autocast_dtype: torch.dtype | None,
) -> None:
    """A reference zero-padded into a one-second graph, one that fills the graph, and
    one a sample past it encode to the codes of the eager path."""
    codec = tiny_codec().cuda()
    codec.fold_weight_norm()
    hooks = {
        reference_encode_graph_max_seconds: Drama3ReferenceEncodeHook(
            codec=codec,
            checkpoint_id="tiny-codec",
            device="cuda",
            autocast_dtype=autocast_dtype,
            max_reference_audio_seconds=60.0,
            reference_encode_graph_max_seconds=reference_encode_graph_max_seconds,
        )
        for reference_encode_graph_max_seconds in (0.0, 1.0)
    }
    (graph_frame_count,) = hooks[1.0].graph_frame_counts
    torch.manual_seed(2)

    for sample_count in (
        3 * codec.frame_length + 100,
        graph_frame_count * codec.frame_length,
        graph_frame_count * codec.frame_length + 1,
    ):
        waveform = 0.1 * torch.randn(1, sample_count)
        graphed_codes = hooks[1.0].encode_waveform(waveform)
        eager_codes = hooks[0.0].encode_waveform(waveform)
        assert graphed_codes.shape[-1] == -(-sample_count // codec.frame_length)
        assert torch.equal(graphed_codes, eager_codes), sample_count


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "autocast_dtype", [torch.bfloat16, None], ids=["bfloat16", "float32"]
)
def test_the_prepared_codec_encodes_bitwise_like_the_module(
    autocast_dtype: torch.dtype | None,
) -> None:
    # note (Wenyao Gao): tiny_codec seeds its weights, so the two copies hold the same
    # values.
    module_codec = tiny_codec().cuda()
    module_codec.fold_weight_norm()
    hook_codec = tiny_codec().cuda()
    hook_codec.fold_weight_norm()
    torch.manual_seed(0)
    audio = 0.1 * torch.randn(1, 1, 5 * module_codec.frame_length, device="cuda")
    hook = Drama3ReferenceEncodeHook(
        codec=hook_codec,
        checkpoint_id="codec.pth",
        device="cuda",
        autocast_dtype=autocast_dtype,
        max_reference_audio_seconds=60.0,
        reference_encode_graph_max_seconds=0.0,
    )

    with (
        torch.no_grad(),
        torch.autocast(
            "cuda",
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
            cache_enabled=False,
        ),
    ):
        # note (Wenyao Gao): the served graphs replay the scripted snake's specialized
        # kernels, which TorchScript installs after a shape's first runs.
        for _ in range(GRAPH_WARMUP_RUNS):
            expected_latent = module_codec.encoder(audio)
        expected_codes = module_codec.quantizer(expected_latent).codes
        codes = hook.encode_padded(audio)
        latent = hook.codec_encoder(audio)

    assert latent.dtype == expected_latent.dtype
    assert torch.equal(latent, expected_latent)
    assert torch.equal(codes, expected_codes)


def test_the_engine_factory_hands_its_knobs_to_the_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def build(
        builder: Drama3EngineBuilder,
        model_path: str,
        *,
        device: str | None,
        gpu_id: int | None,
        server_args_overrides: Mapping[str, object] | None,
        total_gpu_memory_fraction: float | None,
    ) -> str:
        assert (
            model_path,
            device,
            gpu_id,
            server_args_overrides,
            total_gpu_memory_fraction,
        ) == ("checkpoint", None, 1, {"mem_fraction_static": 0.5}, None)
        assert (
            builder.context_length,
            builder.max_running_requests,
            builder.max_prompt_rows,
            builder.max_new_tokens_cap,
            builder.enable_async_decode,
            builder.async_decode_min_batch_size,
        ) == (4096, 4, 1024, 512, True, 3)
        resolved_overrides: dict[str, object] = {}
        builder.adjust_overrides(resolved_overrides)
        assert (builder.infra_kwargs(), resolved_overrides["tp_size"]) == (
            {"tp_rank": 1, "nccl_port": 29500},
            2,
        )
        return "engine"

    monkeypatch.setattr(Drama3EngineBuilder, "build", build)

    engine = stages.create_tts_engine_executor(
        "checkpoint",
        gpu_id=1,
        context_length=4096,
        max_running_requests=4,
        max_new_tokens=512,
        max_prompt_rows=1024,
        server_args_overrides={"mem_fraction_static": 0.5},
        enable_async_decode=True,
        async_decode_min_batch_size=3,
        tp_rank=1,
        tp_size=2,
        nccl_port=29500,
    )

    assert engine == "engine"


@pytest.mark.parametrize(
    (
        "process_total_gpu_memory_fraction",
        "server_args_overrides",
        "kv_cache_budget",
        "expected_overrides",
    ),
    [
        pytest.param(None, None, 0.7, {"mem_fraction_static": 0.7}, id="own-share"),
        pytest.param(0.8, None, 0.8, {"mem_fraction_static": 0.7}, id="process-share"),
        pytest.param(
            None,
            {"mem_fraction_static": 0.7},
            0.7,
            {"mem_fraction_static": 0.7},
            id="equal-static-fraction",
        ),
    ],
)
def test_the_engine_sizes_its_kv_cache_from_its_declared_share(
    monkeypatch: pytest.MonkeyPatch,
    process_total_gpu_memory_fraction: float | None,
    server_args_overrides: Mapping[str, object] | None,
    kv_cache_budget: float,
    expected_overrides: Mapping[str, object],
) -> None:
    def build(
        builder: Drama3EngineBuilder,
        model_path: str,
        *,
        device: str | None,
        gpu_id: int | None,
        server_args_overrides: Mapping[str, object] | None,
        total_gpu_memory_fraction: float | None,
    ) -> tuple[float | None, Mapping[str, object] | None]:
        return total_gpu_memory_fraction, server_args_overrides

    monkeypatch.setattr(Drama3EngineBuilder, "build", build)

    engine = stages.create_tts_engine_executor(
        "checkpoint",
        gpu_id=0,
        total_gpu_memory_fraction=0.7,
        process_total_gpu_memory_fraction=process_total_gpu_memory_fraction,
        server_args_overrides=server_args_overrides,
    )

    assert engine == (kv_cache_budget, expected_overrides)


def test_a_static_fraction_other_than_the_stage_share_is_refused_before_building(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builds: list[str] = []

    def build(
        builder: Drama3EngineBuilder,
        model_path: str,
        *,
        device: str | None,
        gpu_id: int | None,
        server_args_overrides: Mapping[str, object] | None,
        total_gpu_memory_fraction: float | None,
    ) -> str:
        builds.append(model_path)
        return "engine"

    monkeypatch.setattr(Drama3EngineBuilder, "build", build)

    with pytest.raises(ValueError, match="--tts_engine.gpu_memory_fraction"):
        stages.create_tts_engine_executor(
            "checkpoint",
            gpu_id=0,
            total_gpu_memory_fraction=0.7,
            server_args_overrides={"mem_fraction_static": 0.5},
        )

    assert builds == []


def factory_vocoder(
    factory_args: Drama3VocoderFactoryArgs,
    *,
    device: str = "cpu",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS_CAP,
    total_gpu_memory_fraction: float | None = None,
) -> Drama3VocoderScheduler:
    return stages.create_vocoder_executor(
        device=device,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        codec_path=factory_args.codec_path,
        stream_stride=factory_args.stream_stride,
        stream_followup_stride_ramp=factory_args.stream_followup_stride_ramp,
        stream_followup_stride=factory_args.stream_followup_stride,
        stream_overlap_tokens=factory_args.stream_overlap_tokens,
        stream_crossfade_samples=factory_args.stream_crossfade_samples,
        max_batch_size=factory_args.max_batch_size,
        max_batch_wait_ms=factory_args.max_batch_wait_ms,
        window_cuda_graphs=factory_args.window_cuda_graphs,
        non_streaming_cuda_graph_max_frames=(
            factory_args.non_streaming_cuda_graph_max_frames
        ),
        stream_window_batch_size=factory_args.stream_window_batch_size,
        stateful_decode=factory_args.stateful_decode,
        stateful_gemm_upsample=factory_args.stateful_gemm_upsample,
        stateful_folded_codebooks=factory_args.stateful_folded_codebooks,
        stateful_fuse_snake_history=factory_args.stateful_fuse_snake_history,
        stateful_compile_attention=factory_args.stateful_compile_attention,
        stateful_max_streams=16,
        decode_dtype=factory_args.decode_dtype,
        max_new_tokens=max_new_tokens,
        stream_decode=factory_args.stream_decode,
        max_stream_batch_size=factory_args.max_stream_batch_size,
        stream_slot_count=factory_args.stream_slot_count,
        decode_step_message_budget=factory_args.decode_step_message_budget,
    )


def test_the_vocoder_factory_loads_the_codec_on_its_device_with_the_windows(
    codec_loads: CodecLoads, tmp_path: Path
) -> None:
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")

    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(codec_path=str(codec_file)).model_copy(
            update={"window_cuda_graphs": False, "decode_dtype": "float32"}
        )
    )

    assert isinstance(vocoder, Drama3VocoderScheduler)
    assert codec_loads.calls == [(str(tmp_path), "cpu")]
    assert isinstance(vocoder.codec, FrameNumberCodec)
    assert vocoder.codec.is_weight_norm_folded
    assert vocoder.decode_window == vocoder.codec.from_indices
    assert (
        vocoder.stream_stride,
        vocoder.stream_followup_stride_ramp,
        vocoder.stream_followup_stride,
        vocoder.stream_overlap_tokens,
        vocoder.stream_crossfade_samples,
        vocoder.max_batch_size,
    ) == (4, (10, 12, 32), 64, 32, 0, 1)
    assert vocoder.max_padded_frames_per_decode is None


def test_window_cuda_graphs_on_a_cpu_device_are_refused(
    codec_loads: CodecLoads, tmp_path: Path
) -> None:
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")

    with pytest.raises(RuntimeError, match="window_cuda_graphs to false"):
        factory_vocoder(
            Drama3VocoderFactoryArgs(codec_path=str(codec_file)).model_copy(
                update={"decode_dtype": "float32"}
            )
        )


class ChannelsLastStandIn:
    """Stands in for ChannelsLastDecoder, which needs Triton and the real codec."""

    def __init__(self, codec: FrameNumberCodec, *, dtype: torch.dtype) -> None:
        self.codec = codec


def test_stream_windows_skip_their_discarded_frames_at_window_batch_size_one(
    codec_loads: CodecLoads, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With stream_window_batch_size 1 every window but a stream's last decoded
    whole, discarded frames included."""
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")
    decoder = RecordingBatchDecoder(FrameNumberCodec())
    monkeypatch.setattr(stages, "ChannelsLastDecoder", ChannelsLastStandIn)
    monkeypatch.setattr(
        stages, "WindowGraphDecoder", lambda decode, **graph_shapes: decoder
    )
    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(codec_path=str(codec_file), stream_window_batch_size=1)
    )
    frames = numbered_frames(214)

    vocoder.inbox.put(chunk_message("request-a", 0, frames))
    vocoder.handle_message(vocoder.get_batch_message(), None)
    vocoder.handle_streaming_new_request(
        "request-a", final_payload(frames, is_streaming=True)
    )
    vocoder.handle_stream_done("request-a")

    assert decoder.shapes == SHAPES_TO_214


def bytes_per_frame_decoder(bytes_per_frame: int) -> WindowDecoder:
    def decode(indices: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            (indices.shape[0], 1, indices.shape[-1] * bytes_per_frame // 4),
            dtype=torch.float32,
            device=indices.device,
        )

    return decode


@pytest.mark.accelerator
def test_the_padded_frame_limit_is_the_share_left_after_held_memory() -> None:
    device = torch.device("cuda")
    bytes_per_frame = 4096
    share_bytes = int(0.01 * torch.cuda.get_device_properties(device).total_memory)
    torch.cuda.empty_cache()
    held_before = torch.cuda.memory_reserved(device)

    max_padded_frames_per_decode = stages.measure_max_padded_frames_per_decode(
        bytes_per_frame_decoder(bytes_per_frame),
        device=device,
        num_codebooks=4,
        total_gpu_memory_fraction=0.01,
        max_new_tokens=16,
    )

    held_after = torch.cuda.memory_reserved(device)
    assert (
        (share_bytes - held_after) // bytes_per_frame
        <= max_padded_frames_per_decode
        <= (share_bytes - held_before) // bytes_per_frame
    )


@pytest.mark.accelerator
def test_a_share_that_cannot_hold_one_longest_request_is_refused() -> None:
    with pytest.raises(ValueError, match="--vocoder.gpu_memory_fraction"):
        stages.measure_max_padded_frames_per_decode(
            bytes_per_frame_decoder(4096),
            device=torch.device("cuda"),
            num_codebooks=4,
            total_gpu_memory_fraction=0.01,
            max_new_tokens=10**9,
        )


@pytest.mark.parametrize(
    "updates",
    [
        {
            "stateful_decode": True,
            "window_cuda_graphs": False,
            "stream_crossfade_samples": 1,
        },
    ],
)
def test_stateful_unsupported_modes_fail_before_codec_load(
    codec_loads: CodecLoads, updates: dict[str, bool | int]
) -> None:
    with pytest.raises(ValueError, match="stateful_decode requires"):
        factory_vocoder(Drama3VocoderFactoryArgs().model_copy(update=updates))
    assert codec_loads.calls == []


@pytest.mark.parametrize(
    "optimization",
    [
        "stateful_gemm_upsample",
        "stateful_folded_codebooks",
        "stateful_fuse_snake_history",
        "stateful_compile_attention",
    ],
)
def test_codec_optimizations_require_stateful_before_codec_load(
    codec_loads: CodecLoads, optimization: str
) -> None:
    factory_args = Drama3VocoderFactoryArgs().model_copy(update={optimization: True})
    with pytest.raises(ValueError, match="Codec optimizations require stateful_decode"):
        factory_vocoder(factory_args)
    assert codec_loads.calls == []


@pytest.mark.parametrize("window_cuda_graphs", [False, True])
@pytest.mark.parametrize("codec_optimizations", [False, True])
def test_stateful_factory_builds_real_decoder_and_preserves_full_decode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    window_cuda_graphs: bool,
    codec_optimizations: bool,
) -> None:
    codec = tiny_fishaudio_codec()
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint_dir, device: codec)
    if window_cuda_graphs:
        monkeypatch.setattr(
            "sglang_omni.models.fishaudio_drama3.stateful_graphs.CudaGraphBoundary",
            lambda device: CpuCodecGraphBoundary(),
        )
    else:
        pass
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")
    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(
            codec_path=str(codec_file),
            stateful_decode=True,
            stateful_gemm_upsample=codec_optimizations,
            stateful_folded_codebooks=codec_optimizations,
            window_cuda_graphs=window_cuda_graphs,
            decode_dtype="float32",
        )
    )
    assert vocoder.stateful_decoder is not None
    if window_cuda_graphs:
        assert isinstance(vocoder.stateful_decoder, stages.StatefulGraphDecoder)
        backend = vocoder.stateful_decoder.backend
    else:
        assert isinstance(vocoder.stateful_decoder, stages.StatefulDACDecoder)
        backend = vocoder.stateful_decoder
    assert backend.capacity == 16
    assert bool(backend.codebook_tables) == codec_optimizations
    assert bool(backend.upsample_weights) == codec_optimizations
    codes = torch.randint(0, 16, (1, 10, 13))
    with torch.no_grad():
        expected = codec.from_indices(codes.clone())
    actual = vocoder.stateful_decoder.decode_delta(
        codes, vocoder.stateful_decoder.create_state(), is_final=True
    )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    assert vocoder.decode_window == codec.from_indices


@pytest.mark.parametrize("stateful_decode", [False, True])
def test_stateful_decode_replaces_the_batched_incremental_streams(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stateful_decode: bool
) -> None:
    codec = tiny_fishaudio_codec()
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint_dir, device: codec)
    monkeypatch.setattr(
        stages, "incremental_decode_enabled", lambda *args, **kwargs: True
    )

    def refuse_incremental_build(
        decode: WindowDecoder,
        *,
        num_codebooks: int,
        device: torch.device,
        strides: tuple[int, ...],
        max_stream_batch_size: int,
        stream_slot_count: int,
        use_graphs: bool,
    ) -> None:
        raise AssertionError("built the batched incremental decoder")

    monkeypatch.setattr(
        stages, "build_incremental_window_decoder", refuse_incremental_build
    )
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")
    factory_args = Drama3VocoderFactoryArgs(
        codec_path=str(codec_file),
        stateful_decode=stateful_decode,
        window_cuda_graphs=False,
        decode_dtype="float32",
    )
    if stateful_decode:
        vocoder = factory_vocoder(factory_args)
        assert not isinstance(vocoder, Drama3IncrementalVocoderScheduler)
        assert vocoder.stateful_decoder is not None
    else:
        with pytest.raises(AssertionError, match="batched incremental decoder"):
            factory_vocoder(factory_args)


@pytest.mark.parametrize(
    ("stream_decode", "decode_dtype", "device", "fa3_supported", "expected"),
    [
        ("incremental", "float16", "cuda", True, True),
        ("incremental", "float16", "cuda", False, False),
        ("incremental", "float16", "cpu", True, False),
        ("incremental", "float32", "cuda", True, False),
        ("overlap", "float16", "cuda", True, False),
    ],
)
def test_incremental_decode_requires_cuda_fp16_and_fa3(
    stream_decode: str,
    decode_dtype: str,
    device: str,
    fa3_supported: bool,
    expected: bool,
) -> None:
    assert (
        stages.incremental_decode_enabled(
            stream_decode=stream_decode,
            decode_dtype=decode_dtype,
            device=torch.device(device),
            fa3_supported=fa3_supported,
        )
        is expected
    )


def test_fa3_probe_is_disabled_without_a_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "cuda_compute_capability", lambda device: None)

    assert stages.fa3_available(torch.device("cuda")) is False
    assert stages.fa3_available(torch.device("cpu")) is False


def test_fa3_probe_reads_the_capability_of_the_requested_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed: list[torch.device] = []
    monkeypatch.setattr(
        stages,
        "cuda_compute_capability",
        lambda device: probed.append(device) or (9, 0),
    )
    monkeypatch.setattr(stages, "cuda_runtime_version", lambda: (12, 2))

    assert stages.fa3_available(torch.device("cuda", 1)) is False
    assert probed == [torch.device("cuda", 1)]


def test_fa3_probe_rejects_a_card_outside_sm_8_and_9(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    versions: list[str] = []
    monkeypatch.setattr(stages, "cuda_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(
        stages,
        "cuda_runtime_version",
        lambda: versions.append("probe") or (13, 0),
    )

    assert stages.fa3_available(torch.device("cuda")) is False
    assert versions == []


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        (None, False),
        ((12, 2), False),
        ((12, 3), True),
        ((12, 10), True),
        ((13, 0), True),
    ],
)
def test_fa3_probe_requires_cuda_12_3_or_newer(
    monkeypatch: pytest.MonkeyPatch,
    version: tuple[int, ...] | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(stages, "cuda_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(stages, "cuda_runtime_version", lambda: version)

    assert stages.fa3_available(torch.device("cuda")) is expected


def test_incremental_decoding_falls_back_to_overlap_without_fa3(
    codec_loads: CodecLoads, tmp_path: Path
) -> None:
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")

    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(codec_path=str(codec_file)).model_copy(
            update={"window_cuda_graphs": False, "decode_dtype": "float32"}
        )
    )

    assert isinstance(vocoder, Drama3VocoderScheduler)
    assert not isinstance(vocoder, Drama3IncrementalVocoderScheduler)
    assert vocoder.decode_window == vocoder.codec.from_indices


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("refused_measurements", "is_incremental", "utterance_graph_lengths"),
    [
        pytest.param((), True, [8, 16], id="every graph fits"),
        pytest.param((2,), True, [8], id="the 16-frame cap does not fit"),
        pytest.param((1,), False, [8, 16], id="the incremental state does not fit"),
    ],
)
def test_non_streaming_requests_replay_the_graphs_that_fit_beside_the_streams(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    refused_measurements: tuple[int, ...],
    is_incremental: bool,
    utterance_graph_lengths: list[int],
) -> None:
    """Incremental streams decode through their own windows, so the graph decoder
    holds no stream window. When its graphs leave no room for a longest request,
    their cap halves and the streams stay incremental; when the incremental state
    itself leaves none, the streams decode in overlap windows."""
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")
    monkeypatch.setattr(
        stages, "load_codec", lambda checkpoint_dir, device: tiny_codec().to(device)
    )
    measure = stages.measure_max_padded_frames_per_decode
    measurements: list[int] = []

    def measure_with_refusals(decode: WindowDecoder, **budget: object) -> int:
        measurements.append(len(measurements) + 1)
        if measurements[-1] in refused_measurements:
            raise ValueError("no room for one longest request")
        else:
            return measure(decode, **budget)

    monkeypatch.setattr(
        stages, "measure_max_padded_frames_per_decode", measure_with_refusals
    )

    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(
            codec_path=str(codec_file),
            non_streaming_cuda_graph_max_frames=16,
            max_stream_batch_size=1,
            stream_slot_count=2,
        ),
        device="cuda",
        max_new_tokens=64,
    )
    frames = numbered_frames(8)
    audio = final_audio(
        vocoder.vocode_payloads([final_payload(frames, is_streaming=False)])[0]
    )

    assert isinstance(vocoder, Drama3IncrementalVocoderScheduler) is is_incremental
    graph_decoder = vocoder.decode_window
    assert isinstance(graph_decoder, WindowGraphDecoder)
    assert (graph_decoder.window_lengths == ()) is is_incremental
    assert [
        length for length in (8, 16) if (1, length, 0) in graph_decoder.graphs
    ] == utterance_graph_lengths
    codebook_codes = frames[:, 1:].T
    # note (Wenyao Gao): a replay leaves the request's codes in its graph's input.
    assert torch.equal(graph_decoder.static_indices[(1, 8, 0)][0].cpu(), codebook_codes)
    with torch.no_grad():
        eager_audio = graph_decoder.decode(codebook_codes[None].cuda())
    assert torch.equal(torch.from_numpy(audio), eager_audio[0, 0].float().cpu())


@pytest.mark.accelerator
def test_a_stateful_stream_decodes_through_its_state_beside_the_window_graphs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Batched overlap windows take every stream chunk, so beside stateful decoding
    the factory builds none and a chunk reaches its stream's state."""
    codec_file = tmp_path / "codec.pth"
    codec_file.write_bytes(b"")
    monkeypatch.setattr(
        stages,
        "load_codec",
        lambda checkpoint_dir, device: tiny_fishaudio_codec().to(device),
    )
    vocoder = factory_vocoder(
        Drama3VocoderFactoryArgs(
            codec_path=str(codec_file),
            stateful_decode=True,
            non_streaming_cuda_graph_max_frames=16,
        ),
        device="cuda",
        max_new_tokens=64,
        total_gpu_memory_fraction=0.5,
    )
    frames = random_codec_frames(14)

    vocoder.inbox.put(chunk_message("request-a", 0, frames[:4]))
    vocoder.handle_message(vocoder.get_batch_message(), None)
    assert set(vocoder.request_slots) == {"request-a"}
    vocoder.handle_streaming_new_request(
        "request-a", final_payload(frames, is_streaming=True)
    )
    vocoder.handle_stream_done("request-a")

    with torch.no_grad():
        expected = vocoder.codec.from_indices(frames[:, 1:].T[None].cuda())[0, 0]
    torch.testing.assert_close(
        torch.from_numpy(streamed_audio(drained(vocoder)).copy()),
        expected.float().cpu(),
        atol=0.02,
        rtol=0.02,
    )
    assert vocoder.request_slots == {}


@pytest.mark.accelerator
def test_the_default_share_holds_one_longest_request_with_incremental_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    held_bytes = int(6.39 * 2**30)
    total_bytes = 80 * 2**30
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args, **kwargs: SimpleNamespace(total_memory=total_bytes),
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda *args, **kwargs: held_bytes
    )
    decode = bytes_per_frame_decoder(2_114_154)

    frames = stages.measure_max_padded_frames_per_decode(
        decode,
        device=device,
        num_codebooks=10,
        total_gpu_memory_fraction=0.15,
        max_new_tokens=2048,
    )
    assert frames >= 2048

    with pytest.raises(ValueError, match="--vocoder.gpu_memory_fraction"):
        stages.measure_max_padded_frames_per_decode(
            decode,
            device=device,
            num_codebooks=10,
            total_gpu_memory_fraction=0.10,
            max_new_tokens=2048,
        )


def mock_cuda_budget(
    monkeypatch: pytest.MonkeyPatch, total_bytes: int, held_bytes: int = 0
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *args, **kwargs: SimpleNamespace(total_memory=total_bytes),
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda *args, **kwargs: held_bytes
    )


@pytest.mark.parametrize(
    ("max_length", "window_size"), [(8, 3), (16, 16), (16, 32), (64, 16), (32, None)]
)
def test_window_limited_mask_matches_reference_with_bool_dtype(
    max_length: int, window_size: int | None
) -> None:
    transformer = object.__new__(WindowLimitedTransformer)
    transformer.causal = True
    transformer.window_size = window_size
    device = torch.device("cpu")

    mask = transformer.make_window_limited_mask(max_length, device)
    row_indices = torch.arange(max_length, device=device).view(-1, 1)
    valid_range = (row_indices - (window_size or max_length) + 1).clamp(min=0)
    tril_ref = torch.tril(torch.ones(max_length, max_length, device=device)).bool()
    reference = ((torch.arange(max_length, device=device) >= valid_range) & tril_ref)[
        None, None
    ]
    assert mask.dtype == torch.bool and torch.equal(mask, reference)

    plain_mask = transformer.make_mask(max_length, device)
    assert plain_mask.dtype == torch.bool and torch.equal(
        plain_mask, tril_ref[None, None]
    )


@pytest.mark.accelerator
def test_quadratic_memory_probe_accounts_for_square_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared O(L^2) buffers are accounted for at both large and small max_new_tokens."""
    device = torch.device("cuda")
    linear_b, quad_b = 4096, 128

    def quadratic_decoder(indices: torch.Tensor) -> torch.Tensor:
        batch_size, _, frames = indices.shape
        lin = torch.empty(
            (batch_size * frames * linear_b,), dtype=torch.uint8, device=device
        )
        quad = torch.empty(
            (frames * frames * quad_b,), dtype=torch.uint8, device=device
        )
        return lin[:1] + quad[:1]

    def measure(max_tokens: int) -> int:
        return stages.measure_max_padded_frames_per_decode(
            quadratic_decoder,
            device=device,
            num_codebooks=4,
            total_gpu_memory_fraction=1.0,
            max_new_tokens=max_tokens,
        )

    mock_cuda_budget(monkeypatch, 400 * 2**20)
    with pytest.raises(ValueError, match="--vocoder.gpu_memory_fraction"):
        measure(2048)

    total_fit = 600 * 2**20
    mock_cuda_budget(monkeypatch, total_fit)
    assert 2048 <= measure(2048) <= (total_fit - 2048**2 * quad_b) // linear_b

    mock_cuda_budget(monkeypatch, 2 * 2**20)
    with pytest.raises(ValueError, match="--vocoder.gpu_memory_fraction"):
        measure(128)


@pytest.mark.accelerator
def test_batch_scaled_quadratic_memory_probe_caps_multi_request_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch-scaled O(B * L^2) allocations keep multi-request batches within budget."""
    device = torch.device("cuda")
    linear_b, quad_b, max_tokens = 4096, 32, 2048

    def batch_quadratic_decoder(indices: torch.Tensor) -> torch.Tensor:
        batch_size, _, frames = indices.shape
        lin = torch.empty(
            (batch_size * frames * linear_b,), dtype=torch.uint8, device=device
        )
        attn = torch.empty(
            (batch_size * frames * frames * quad_b,), dtype=torch.uint8, device=device
        )
        return lin[:1] + attn[:1]

    budget = 300 * 2**20
    mock_cuda_budget(monkeypatch, budget)
    frames = stages.measure_max_padded_frames_per_decode(
        batch_quadratic_decoder,
        device=device,
        num_codebooks=4,
        total_gpu_memory_fraction=1.0,
        max_new_tokens=max_tokens,
    )
    admitted = frames // max_tokens
    assert admitted == 2
    assert admitted * (max_tokens * linear_b + max_tokens**2 * quad_b) <= budget


@pytest.mark.accelerator
@pytest.mark.parametrize("decoder_kind", ["wrapped", "bound_method"])
def test_dac_decoder_memory_probe_reserves_quadratic_mask_floor(
    monkeypatch: pytest.MonkeyPatch, decoder_kind: str
) -> None:
    """DAC decoders reserve the (1, 1, L, L) bool mask floor even when conv peaks mask it."""
    device = torch.device("cuda")
    codec = tiny_codec().to(device)
    codec.quantizer.post_module.window_size = 128
    linear_decode = bytes_per_frame_decoder(4096)

    class WrappedDecoder:
        def __init__(self, inner_codec: object) -> None:
            self.codec = inner_codec

        def __call__(self, indices: torch.Tensor) -> torch.Tensor:
            return linear_decode(indices)

    def bound_body(owner: object, indices: torch.Tensor) -> torch.Tensor:
        del owner
        return linear_decode(indices)

    decode: WindowDecoder = (
        WrappedDecoder(codec)
        if decoder_kind == "wrapped"
        else MethodType(bound_body, codec)
    )
    mock_cuda_budget(monkeypatch, 50 * 2**20)
    with pytest.raises(ValueError, match="--vocoder.gpu_memory_fraction"):
        stages.measure_max_padded_frames_per_decode(
            decode,
            device=device,
            num_codebooks=4,
            total_gpu_memory_fraction=1.0,
            max_new_tokens=4096,
        )

    mock_cuda_budget(monkeypatch, 80 * 2**20)
    assert (
        stages.measure_max_padded_frames_per_decode(
            decode,
            device=device,
            num_codebooks=4,
            total_gpu_memory_fraction=1.0,
            max_new_tokens=4096,
        )
        >= 4096
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("max_new_tokens", [1, 16, 64, 101, 200])
def test_short_max_new_tokens_caps_probe_frame_count(
    monkeypatch: pytest.MonkeyPatch, max_new_tokens: int
) -> None:
    """Probes never exceed max_new_tokens on tight-memory deployments."""
    device = torch.device("cuda")
    probed: list[int] = []
    linear_decode = bytes_per_frame_decoder(4096)

    def recording_decoder(indices: torch.Tensor) -> torch.Tensor:
        probed.append(int(indices.shape[-1]))
        return linear_decode(indices)

    mock_cuda_budget(monkeypatch, 64 * 2**20)
    frames = stages.measure_max_padded_frames_per_decode(
        recording_decoder,
        device=device,
        num_codebooks=4,
        total_gpu_memory_fraction=1.0,
        max_new_tokens=max_new_tokens,
    )
    assert frames >= max_new_tokens and max(probed) <= max_new_tokens
