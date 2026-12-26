# SPDX-License-Identifier: Apache-2.0
"""The CuTe DSL generator, prior and V5 content chains against the PyTorch modules they stand in for."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.sovits.config import SoVITSConfig
from sglang_omni.models.gpt_sovits.sovits.decoder import Generator
from sglang_omni.models.gpt_sovits.sovits.synthesizer import (
    PriorGraph,
    SoVITSSynthesizer,
    batch_content,
)
from sglang_omni.models.gpt_sovits.sovits_v5.mel import (
    LOG_MEL_MAXIMUM,
    LOG_MEL_MINIMUM,
    MEL_CHANNELS,
)
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    ContentFeatureGraph,
    SoVITSV5Config,
    SoVITSV5Synthesizer,
)
from sglang_omni.models.gpt_sovits.sovits_v5.vocoder import VocoderConfig

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.features import (
        FeatureChain,
        FeatureChainGraph,
    )
    from sglang_omni.models.gpt_sovits.cutedsl.prior import PriorChain, PriorChainGraph
else:
    pass

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not supports_cute_dsl(torch.device("cuda", 0)),
        reason="CuTe DSL and an Ampere or newer GPU required",
    ),
    pytest.mark.usefixtures("each_kernel_target"),
]

LATENT_CHANNELS = 192
TIMBRE_CHANNELS = 16


def noise_ratio(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Signal to noise in dB."""
    error = (actual.float() - expected.float()).square().sum()
    return float(10 * torch.log10(expected.float().square().sum() / error))


@pytest.mark.parametrize("channels", [64, 96, 384, 512])
@torch.inference_mode()
def test_generator_chain_matches_float32_and_stops_at_each_length(
    channels: int,
) -> None:
    """Wide residual blocks run one convolution a launch, narrow ones up to six."""
    torch.manual_seed(7)
    device = torch.device("cuda", 0)
    generator = Generator(
        initial_channels=LATENT_CHANNELS,
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3,
        upsample_rates=[4, 2],
        upsample_initial_channel=channels,
        upsample_kernel_sizes=[8, 2],
        timbre_channels=TIMBRE_CHANNELS,
        has_output_bias=False,
    ).to(device)
    lengths = [150, 97, 33, 230, 5]
    latent = torch.randn(len(lengths), LATENT_CHANNELS, max(lengths), device=device)
    timbre_bias = torch.randn(len(lengths), channels, 1, device=device)
    expected = [
        generator(latent[row : row + 1, :, :frames], timbre_bias[row : row + 1])[0, 0]
        for row, frames in enumerate(lengths)
    ]
    generator.half().use_channels_last()
    generator.capture_waveforms((160,), max_batch_size=4)
    latent, timbre_bias = latent.half(), timbre_bias.half()
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    # note (XXXXRT666): the first replay leaves other frames behind in every row.
    generator(latent[:3, :, :150].flip(0), timbre_bias[:3])
    actual = generator(latent[:3, :, :150], timbre_bias[:3], counts[:3])
    assert actual.shape == (3, 1, 150 * 8)
    for row, waveform in enumerate(expected[:3]):
        assert noise_ratio(actual[row, 0, : len(waveform)], waveform) > 40
    # note (XXXXRT666): five rows, 230 frames and a clipped tail of five are shapes without a graph.
    actual = generator(latent, timbre_bias, counts)
    tail = generator(latent[4:, :, :5], timbre_bias[4:])
    assert actual.shape == (5, 1, 230 * 8) and tail.shape == (1, 1, 5 * 8)
    for row, waveform in enumerate(expected):
        assert noise_ratio(actual[row, 0, : len(waveform)], waveform) > 40
    assert noise_ratio(tail[0, 0], expected[4]) > 40


@torch.inference_mode()
def test_mel_generator_chain_pads_the_channels() -> None:
    """100 mel channels are no whole number of strips."""
    torch.manual_seed(7)
    device = torch.device("cuda", 0)
    generator = Generator(
        initial_channels=MEL_CHANNELS,
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3,
        upsample_rates=[4, 2],
        upsample_initial_channel=128,
        upsample_kernel_sizes=[8, 2],
        timbre_channels=0,
        has_output_bias=True,
    ).to(device)
    lengths = [80, 41]
    mel = torch.empty(2, MEL_CHANNELS, max(lengths), device=device)
    mel.uniform_(LOG_MEL_MINIMUM, LOG_MEL_MAXIMUM)
    expected = [
        generator(mel[row : row + 1, :, :frames], None)[0, 0]
        for row, frames in enumerate(lengths)
    ]
    reference = deepcopy(generator)
    generator.half()
    generator.capture_waveforms((96,), max_batch_size=2)
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    actual = generator(mel, None, counts)
    for row, waveform in enumerate(expected):
        assert noise_ratio(actual[row, 0, : len(waveform)], waveform) > 40
    longer = mel.repeat(1, 1, 2)
    actual = generator(longer, None)
    assert noise_ratio(actual, reference(longer, None)) > 40


@torch.inference_mode()
def test_feature_chain_matches_the_float32_graph() -> None:
    torch.manual_seed(13)
    config = SoVITSV5Config(
        version="v5turbo",
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=LATENT_CHANNELS,
        hidden_channels=LATENT_CHANNELS,
        filter_channels=768,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        gin_channels=512,
    )
    vocoder = VocoderConfig(
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[2],
        upsample_initial_channel=16,
        upsample_kernel_sizes=[4],
    )
    model = SoVITSV5Synthesizer(config, vocoder).cuda().eval()
    model.quantizer.codebook.normal_()
    # note (XXXXRT666): the longest rows whose attention fits the shared memory of a block.
    rows, frames, phones = 4, 640, 320
    stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream())
    expected_graph = ContentFeatureGraph(model, rows, frames, phones, stream, pool)
    chain = FeatureChain(
        model.enc_p,
        model.quantizer.codebook,
        bridge=model.bridge[0],
        pre=model.wns1.pre,
        net=model.wns1.enc,
        post=model.wns1.proj,
        frames=frames,
        phones=phones,
    )
    graph = FeatureChainGraph(chain, rows, frames, phones, stream, pool)

    def run(counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = batch_content(
            [torch.randint(0, 1024, (count,), device="cuda") for count in counts],
            [torch.randint(1, 300, (count,), device="cuda") for count in counts],
        )
        timbre = torch.randn(len(counts), config.gin_channels, 1, device="cuda")
        inputs = batch, timbre, model.wns1.enc.cond_layer(timbre)
        return graph.replay(*inputs), expected_graph.replay(*inputs)

    run([320, 200, 150, 90])
    counts = [311, 57, 8]
    actual, expected = run(counts)
    for row, count in enumerate(counts):
        kept = slice(4 * count)
        assert noise_ratio(actual[row, :, kept], expected[row, :, kept]) > 40


@torch.inference_mode()
def test_prior_chain_matches_the_float32_graph() -> None:
    torch.manual_seed(11)
    config = SoVITSConfig(
        version="v2ProPlus",
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=LATENT_CHANNELS,
        hidden_channels=192,
        filter_channels=768,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[4],
        gin_channels=TIMBRE_CHANNELS,
    )
    model = SoVITSSynthesizer(config).eval()
    model.quantizer.codebook.normal_()
    model = model.cuda()
    frames, phones = 192, 64
    stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream())
    expected_graph = PriorGraph(model, 4, frames, stream, pool)
    chain = PriorChain(
        model.enc_p, model.flow, model.quantizer.codebook, frames=frames, phones=phones
    )
    shape = expected_graph.flow_bias.shape[1:3]
    graph = PriorChainGraph(chain, 4, frames, phones, shape, stream, pool)

    def run(counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = len(counts)
        batch = batch_content(
            [torch.randint(0, 1024, (count,), device="cuda") for count in counts],
            [torch.randint(1, 300, (count // 2,), device="cuda") for count in counts],
        )
        voices = torch.randn(rows, TIMBRE_CHANNELS, 1, device="cuda")
        timbre = model.ge_to512(voices.mT).mT
        noise = torch.randn(rows, LATENT_CHANNELS, 2 * max(counts), device="cuda")
        inputs = batch, timbre, model.flow.condition(voices), noise, 0.5
        return graph.replay(*inputs), expected_graph.replay(*inputs)

    run([96, 80, 64, 48])
    counts = [90, 35, 7]
    actual, expected = run(counts)
    for row, count in enumerate(counts):
        assert (
            noise_ratio(actual[row, :, : 2 * count], expected[row, :, : 2 * count]) > 40
        )
