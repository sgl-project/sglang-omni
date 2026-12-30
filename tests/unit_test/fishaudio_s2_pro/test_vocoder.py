# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sglang_omni.models.fishaudio_s2_pro import stages, streaming_vocoder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac import modded_dac
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac import DAC
from sglang_omni.models.fishaudio_s2_pro.payload_types import S2ProState
from sglang_omni.scheduling.message import IncomingMessage
from tests.unit_test.fixtures.fish_fakes import FakeFishCodec, make_s2pro_payload
from tests.unit_test.pipeline.helpers import run_scheduler


@pytest.mark.parametrize(
    ("arguments", "expected_schedule", "expected_window_lengths"),
    [
        ({}, (20, (24, 32), 45), (20, 44, 52, 65)),
        ({"window_cuda_graphs": False}, (40, (), 45), None),
        (
            {"stream_stride": 10, "stream_followup_stride_ramp": ()},
            (10, (), 45),
            (10, 55, 65),
        ),
    ],
)
def test_only_the_graph_decoder_starts_with_a_short_window(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, bool | int | tuple[int, ...]],
    expected_schedule: tuple[int, tuple[int, ...], int],
    expected_window_lengths: tuple[int, ...] | None,
) -> None:
    """Elsewhere a window decodes too slowly for the extra windows, and playback would run dry."""
    codec = FakeFishCodec(frame_length=4)
    built_window_lengths: list[tuple[int, ...]] = []

    def build_window_graph_decoder(
        codec: FakeFishCodec, *, device: torch.device, window_lengths: tuple[int, ...]
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        built_window_lengths.append(window_lengths)
        return codec.from_indices

    monkeypatch.setattr(stages, "_resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint, device: codec)
    monkeypatch.setattr(
        streaming_vocoder, "build_window_graph_decoder", build_window_graph_decoder
    )
    monkeypatch.setattr(
        stages, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    monkeypatch.setattr(
        stages,
        "resolve_concrete_device",
        lambda device, gpu_id: torch.device("cuda", 0),
    )

    scheduler = stages.create_vocoder_executor("unused", **arguments)

    assert (
        scheduler.stream_stride,
        scheduler.stream_followup_stride_ramp,
        scheduler.stream_followup_stride,
    ) == expected_schedule
    assert built_window_lengths == (
        [] if expected_window_lengths is None else [expected_window_lengths]
    )


@pytest.mark.parametrize("is_cuda_host", [True, False])
def test_a_vocoder_on_the_cpu_decodes_without_graphs(
    monkeypatch: pytest.MonkeyPatch, is_cuda_host: bool
) -> None:
    """On a CUDA host the graph decoder was built for the CPU as well, and the vocoder did not start."""
    codec = FakeFishCodec(frame_length=4)
    monkeypatch.setattr(stages, "_resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint, device: codec)
    monkeypatch.setattr(
        stages, "current_platform", SimpleNamespace(is_cuda=lambda: is_cuda_host)
    )

    scheduler = stages.create_vocoder_executor("unused", device="cpu")

    assert scheduler.decode_window is None
    assert (scheduler.stream_stride, scheduler.stream_followup_stride_ramp) == (40, ())


def test_fish_vocoder_batches_and_trims_audio_by_code_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves batched vocoder decode and per-request trim by code length."""
    codec = FakeFishCodec(frame_length=4)
    monkeypatch.setattr(stages, "_resolve_checkpoint", lambda model_path: model_path)
    monkeypatch.setattr(stages, "load_codec", lambda checkpoint, device: codec)
    scheduler = stages.create_vocoder_executor(
        "unused",
        device="cpu",
        max_batch_size=4,
        max_batch_wait_ms=50,
    )
    assert scheduler.stream_stride == 40
    assert scheduler.stream_followup_stride == 45

    def payload(request_id: str, code_len: int) -> object:
        return make_s2pro_payload(
            S2ProState(
                output_codes=torch.arange(3 * code_len).reshape(3, code_len),
                prompt_tokens=4,
                completion_tokens=code_len,
                engine_time_s=0.5,
            ),
            request_id=request_id,
        )

    first, second = run_scheduler(
        scheduler,
        [
            IncomingMessage("req-short", "new_request", payload("req-short", 2)),
            IncomingMessage("req-long", "new_request", payload("req-long", 3)),
        ],
        output_count=2,
    )
    outputs = {first.request_id: first.data, second.request_id: second.data}

    assert codec.calls == [(2, 2, 3)]
    assert (
        np.frombuffer(
            outputs["req-short"].data["audio_waveform"], dtype=np.float32
        ).tolist()
        == [1.0] * 8
    )
    assert (
        np.frombuffer(
            outputs["req-long"].data["audio_waveform"], dtype=np.float32
        ).tolist()
        == [2.0] * 12
    )
    assert outputs["req-short"].data["usage"]["total_tokens"] == 6
    for request_id, sample_count in (("req-short", 8), ("req-long", 12)):
        result = outputs[request_id]
        assert result.request_id == request_id
        assert result.data["audio_waveform_shape"] == [sample_count]
        assert result.data["audio_waveform_dtype"] == "float32"
        assert result.data["sample_rate"] == 44100
        assert result.data["modality"] == "audio"
        assert "audio_samples_bytes" not in result.data
        assert set(result.data) == {
            "audio_waveform",
            "audio_waveform_shape",
            "audio_waveform_dtype",
            "sample_rate",
            "modality",
            "usage",
        }


CODEC_CONFIG_PATH = (
    Path(modded_dac.__file__).parents[2] / "configs" / "modded_dac_vq.yaml"
)
TINY_TRANSFORMER = {
    "input_dim": 64,
    "config": {"n_layer": 1, "n_head": 2, "dim": 64, "intermediate_size": 64},
}


def tiny_codec() -> DAC:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    config = OmegaConf.merge(
        OmegaConf.load(CODEC_CONFIG_PATH),
        OmegaConf.create(
            {
                "encoder_dim": 4,
                "decoder_dim": 32,
                "encoder_transformer_layers": [0, 0, 0, 1],
                "decoder_transformer_layers": [0, 0, 0, 0],
                "quantizer": {
                    "input_dim": 64,
                    "codebook_size": 16,
                    "semantic_codebook_size": 32,
                    "post_module": TINY_TRANSFORMER,
                    "pre_module": TINY_TRANSFORMER,
                },
            }
        ),
    )
    torch.manual_seed(0)
    codec = instantiate(config)
    assert isinstance(codec, DAC)
    return codec.eval()


def test_folding_weight_norm_keeps_what_the_codec_decodes_and_encodes() -> None:
    codec = tiny_codec()
    codes = torch.randint(0, 16, (1, 10, 12))
    audio = 0.1 * torch.randn(1, 4096)
    audio_lengths = torch.tensor([4096])
    with torch.no_grad():
        decoded = codec.from_indices(codes.clone())
        encoded, _ = codec.encode(audio, audio_lengths)
        codec.fold_weight_norm()
        decoded_after = codec.from_indices(codes.clone())
        encoded_after, _ = codec.encode(audio, audio_lengths)

    assert torch.equal(decoded_after, decoded)
    assert torch.equal(encoded_after, encoded)
    assert not [
        name
        for name, _ in codec.named_parameters()
        if name.endswith(("weight_g", "weight_v", "original0", "original1"))
    ]


@pytest.mark.accelerator
def test_a_codec_decode_can_be_captured_in_a_cuda_graph() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    else:
        pass
    codec = tiny_codec().cuda()
    codec.fold_weight_norm()
    static_codes = torch.randint(0, 16, (1, 10, 12), device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        eager_audio = codec.from_indices(static_codes.clone())
        with torch.cuda.graph(graph):
            graph_audio = codec.from_indices(static_codes)
        graph.replay()

    torch.testing.assert_close(graph_audio, eager_audio)


@pytest.mark.parametrize(
    ("samples", "n_quantizers"), [(4096, None), (4133, None), (4096, 3)]
)
def test_reference_code_only_quantization_matches_full_forward(
    samples: int, n_quantizers: int | None
) -> None:
    codec = tiny_codec()
    audio = torch.randn(1, samples) * 0.1
    padded = torch.nn.functional.pad(
        audio.unsqueeze(1), (0, (-samples) % codec.frame_length)
    )
    reconstructed = []
    hook = codec.quantizer.post_module.register_forward_hook(
        lambda module, inputs, output: reconstructed.append(output)
    )
    with torch.no_grad():
        expected = codec.quantizer(codec.encoder(padded), n_quantizers).codes
        assert len(reconstructed) == 1
        actual, lengths = codec.encode(audio, torch.tensor([samples]), n_quantizers)
    hook.remove()
    assert torch.equal(actual, expected)
    assert len(reconstructed) == 1
    assert lengths.tolist() == [
        (samples + codec.frame_length - 1) // codec.frame_length
    ]


@pytest.mark.parametrize(("max_length", "window_size"), [(8, 3), (16, 32), (16, None)])
def test_window_limited_mask_is_bool(max_length: int, window_size: int | None) -> None:
    transformer = object.__new__(modded_dac.WindowLimitedTransformer)
    transformer.causal, transformer.window_size = True, window_size
    device = torch.device("cpu")
    idx = torch.arange(max_length, device=device)
    tril = torch.tril(torch.ones(max_length, max_length, device=device)).bool()
    valid = (idx.view(-1, 1) - (window_size or max_length) + 1).clamp(min=0)

    mask = transformer.make_window_limited_mask(max_length, device)
    assert mask.dtype == torch.bool and torch.equal(
        mask, ((idx >= valid) & tril)[None, None]
    )
    plain = transformer.make_mask(max_length, device)
    assert plain.dtype == torch.bool and torch.equal(plain, tril[None, None])

    transformer.causal = False
    x_lens = torch.tensor([2, max_length // 2])
    non_causal = transformer.make_mask(max_length, device, x_lens=x_lens)
    assert non_causal.dtype == torch.bool and torch.equal(
        non_causal, (idx.view(1, -1) < x_lens.view(-1, 1))[:, None, None, :]
    )


def test_non_causal_mask_ignores_padding() -> None:
    torch.manual_seed(0)
    args = modded_dac.ModelArgs(
        n_layer=1,
        n_head=2,
        dim=16,
        head_dim=8,
        intermediate_size=32,
        dropout_rate=0.0,
        attn_dropout_rate=0.0,
        channels_first=False,
    )
    tf = modded_dac.WindowLimitedTransformer(args, input_dim=16, causal=False).eval()
    x_lens = torch.tensor([2, 4])
    x = torch.randn(2, 8, 16)
    x_pad = x.clone()
    x_pad[0, 2:] = torch.randn(6, 16) * 100.0
    x_pad[1, 4:] = torch.randn(4, 16) * 100.0
    with torch.no_grad():
        y1, y2 = tf(x, x_lens=x_lens), tf(x_pad, x_lens=x_lens)
    torch.testing.assert_close(y1[0, :2], y2[0, :2], atol=1e-6, rtol=0)
    torch.testing.assert_close(y1[1, :4], y2[1, :4], atol=1e-6, rtol=0)
