# SPDX-License-Identifier: Apache-2.0
"""Load-time rewrites that change how a model runs but not what it computes: the channels-last HiFi-GAN generator, the BatchNorm folded speaker encoder and the masked HuBERT graphs."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from transformers import HubertConfig, HubertModel

from sglang_omni.models.gpt_sovits.config import ENCODED_REQUESTS
from sglang_omni.models.gpt_sovits.encoders.reference import (
    HUBERT_GRAPH_FRAMES,
    HubertGraph,
    ReferenceEncoder,
)
from sglang_omni.models.gpt_sovits.encoders.speaker_verification import (
    SPEAKER_GRAPH_FRAMES,
    ERes2NetV2,
    ERes2NetV2Config,
)
from sglang_omni.models.gpt_sovits.sovits.config import (
    V5_FEATURE_FRAME_STRIDE,
    SoVITSConfig,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.decoder import (
    Generator,
    ResidualBlock,
    padded_lengths,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import (
    SPEAKER_EMBEDDING_CHANNELS,
    STYLE_FREQUENCY_BINS,
    PriorGraph,
    SoVITSSynthesizer,
    VoiceReference,
    batch_content,
)
from sglang_omni.models.gpt_sovits.sovits.text_encoder import MultiHeadAttention
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    ContentFeatureGraph,
    SoVITSV5Config,
    SoVITSV5Synthesizer,
)
from sglang_omni.models.gpt_sovits.sovits_v5.vocoder import VocoderConfig
from sglang_omni.utils.channels_last_conv import channels_last_weight

LATENT_CHANNELS = 16
TIMBRE_CHANNELS = 8
LATENT_FRAMES = 23
FILTER_BANK_FRAMES = 40


@pytest.mark.parametrize("length", [1, 3, 5, 11, 37])
@torch.inference_mode()
def test_relative_attention_matches_explicit_key_offsets(length: int) -> None:
    window = 4
    attention = MultiHeadAttention(16, 2, window)
    randomize_parameters(attention)
    hidden = torch.randn(2, 16, length)
    positions = torch.arange(length)
    mask = positions < torch.tensor([length, max(length - 2, 1)])[:, None, None]
    distance = positions[None, :] - positions[:, None]
    index = distance.clamp(-window, window) + window
    inside = (distance.abs() <= window).unsqueeze(-1)
    keys = attention.emb_rel_k[0, index] * inside
    values = attention.emb_rel_v[0, index] * inside
    query, key, value = (
        attention.split_heads(layer(hidden))
        for layer in (attention.conv_q, attention.conv_k, attention.conv_v)
    )
    scores = torch.einsum("bhid,bhijd->bhij", query, key[:, :, None] + keys)
    weights = (
        (scores / attention.head_channels**0.5)
        .masked_fill(~mask[:, None], -torch.inf)
        .softmax(-1)
    )
    output = torch.einsum("bhij,bhijd->bhid", weights, value[:, :, None] + values)
    expected = attention.conv_o(output.transpose(2, 3).reshape_as(hidden))
    torch.testing.assert_close(attention(hidden, hidden, mask), expected)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@pytest.mark.parametrize("channels", [16, 24, 32, 48, 64])
@torch.inference_mode()
def test_narrow_waveform_convolution_respects_sentence_edges(channels: int) -> None:
    torch.manual_seed(14)
    frames = 517
    lengths = torch.tensor([1, 256, frames], dtype=torch.int32, device="cuda")
    mask = (torch.arange(frames, device="cuda") < lengths[:, None]).unsqueeze(-1).half()
    hidden = torch.randn(3, frames, channels, device="cuda", dtype=torch.float16) * mask
    for width in (3, 7, 11):
        block = ResidualBlock(channels, width, [1, 3, 5]).cuda().half().eval()
        expected = block(hidden.transpose(1, 2), mask.transpose(1, 2))
        for layer in (*block.convs1, *block.convs2):
            layer.weight.data = channels_last_weight(layer)
        actual = block.forward_channels_last(
            hidden, mask, torch.nn.functional.leaky_relu(hidden, 0.1)
        )
        assert not torch.count_nonzero(actual * (1 - mask))
        by_length = block.forward_channels_last(
            hidden,
            None,
            torch.nn.functional.leaky_relu(hidden, 0.1),
            valid_lengths=lengths,
        )
        assert torch.equal(by_length, actual)
        running = hidden.clone()
        combined = block.forward_channels_last(
            hidden, mask, torch.nn.functional.leaky_relu(hidden, 0.1), running
        )
        assert combined is running
        assert torch.equal(combined, hidden + actual)
        by_length = block.forward_channels_last(
            hidden,
            None,
            torch.nn.functional.leaky_relu(hidden, 0.1),
            hidden.clone(),
            valid_lengths=lengths,
        )
        assert torch.equal(by_length, combined)
        torch.testing.assert_close(
            actual, expected.transpose(1, 2), rtol=0.005, atol=0.004
        )


def randomize_parameters(model: nn.Module) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.copy_(
                    torch.randn(module.running_mean.shape, generator=generator)
                )
                module.running_var.copy_(
                    torch.rand(module.running_var.shape, generator=generator) + 0.5
                )
            else:
                pass


def test_the_channels_last_generator_matches_the_channels_first_one() -> None:
    generator = Generator(
        initial_channels=LATENT_CHANNELS,
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5]] * 3,
        upsample_rates=[4, 2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[8, 4],
        timbre_channels=TIMBRE_CHANNELS,
        has_output_bias=False,
    ).eval()
    randomize_parameters(generator)
    latent = torch.randn(1, LATENT_CHANNELS, LATENT_FRAMES)
    timbre_embedding = torch.randn(1, TIMBRE_CHANNELS, 1)
    with torch.no_grad():
        assert generator.cond is not None
        timbre_bias = generator.cond(timbre_embedding)
        expected = generator(latent, timbre_bias)
        generator.use_channels_last()
        waveform = generator(latent, timbre_bias)
    assert waveform.shape == expected.shape == (1, 1, LATENT_FRAMES * 8)
    torch.testing.assert_close(waveform, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.inference_mode()
def test_v5_precision_switch_preserves_masked_and_unpadded_waveforms() -> None:
    generator = Generator(
        initial_channels=LATENT_CHANNELS,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[4, 2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[8, 4],
        timbre_channels=0,
        has_output_bias=True,
    ).eval()
    randomize_parameters(generator)
    generator.cuda()
    mel = torch.randn(2, LATENT_CHANNELS, LATENT_FRAMES, device="cuda")
    lengths = torch.tensor([9, LATENT_FRAMES], device="cuda", dtype=torch.int32)
    mel[0, :, 9:] = -5
    expected = generator(mel, None, lengths)
    generator.ups[1:].half()
    generator.resblocks[generator.blocks_per_upsample :].half()
    generator.conv_post.half()
    generator.use_channels_last()
    actual = generator(mel, None, lengths).float()
    torch.testing.assert_close(actual, expected, rtol=0.005, atol=0.002)
    assert torch.count_nonzero(actual[0, :, 9 * 8 :]) == 0
    single = generator(mel[1:], None).float()
    torch.testing.assert_close(actual[1:], single, rtol=0.005, atol=0.002)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA waveform graphs",
)
@pytest.mark.parametrize("conditioned", [False, True])
@torch.inference_mode()
def test_waveform_replay_keeps_earlier_clips_and_ignores_stale_padding(
    conditioned: bool,
) -> None:
    generator = Generator(
        initial_channels=LATENT_CHANNELS,
        resblock_kernel_sizes=[3, 7],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]],
        upsample_rates=[4, 2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[8, 4],
        timbre_channels=TIMBRE_CHANNELS if conditioned else 0,
        has_output_bias=not conditioned,
    ).eval()
    randomize_parameters(generator)
    generator.cuda()
    if conditioned:
        generator.half()
    else:
        generator.ups[1:].half()
        generator.resblocks[generator.blocks_per_upsample :].half()
        generator.conv_post.half()
    generator.use_channels_last()
    inputs = [
        (
            torch.randn(
                1,
                LATENT_CHANNELS,
                n,
                device="cuda",
                dtype=generator.conv_pre.weight.dtype,
            ),
            (
                torch.randn(1, 32, 1, device="cuda", dtype=torch.float16)
                if conditioned
                else None
            ),
        )
        for n in (64, 33, 32, 65, 7)
    ]
    expected = [generator(*args) for args in inputs]
    lengths = torch.tensor([33, 64], dtype=torch.int32, device="cuda")
    pair = inputs[0][0].repeat(2, 1, 1)
    bias = inputs[0][1]
    expected_pair = generator(pair, bias, lengths)
    shorter = pair[:, :, :48]
    other_bias = torch.cat([bias, -bias]) if bias is not None else None
    expected_shorter = generator(shorter, other_bias)
    generator.capture_waveforms((48, 64), max_batch_size=2 if conditioned else 1)
    assert [tuple(graph.latent.shape[::2]) for graph in generator.waveform_graphs] == [
        (rows, frames)
        for rows in range(1, 3 if conditioned else 2)
        for frames in (48, 64)
    ]
    outputs = [generator(*args) for args in inputs]
    for actual, single in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, single, rtol=0.005, atol=0.002)
    with patch.object(
        generator, "forward_channels_last", wraps=generator.forward_channels_last
    ) as eager:
        actual_pair = generator(pair, bias, lengths)
        actual_shorter = generator(shorter, other_bias)
        assert eager.call_count == (0 if conditioned else 2)
    torch.testing.assert_close(actual_shorter, expected_shorter, rtol=0.005, atol=0.002)
    torch.testing.assert_close(actual_pair, expected_pair, rtol=0.005, atol=0.002)
    assert actual_pair[0, :, 33 * 8 :].count_nonzero() == 0


@pytest.mark.parametrize(
    "channels_last,device",
    [
        (False, "cpu"),
        (True, "cpu"),
        pytest.param(
            False,
            "cuda",
            marks=(
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available() or torch.version.hip is not None,
                    reason="NVIDIA CUDA required",
                ),
            ),
        ),
    ],
)
# note (XXXXRT666): cuDNN can choose different TF32 plans for the full batch and its cropped single rows.
@torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
@torch.inference_mode()
def test_mel_vocoder_ignores_denormalized_padding(
    channels_last: bool, device: str
) -> None:
    generator = Generator(
        initial_channels=LATENT_CHANNELS,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        upsample_rates=[4, 2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[8, 4],
        timbre_channels=0,
        has_output_bias=True,
    ).eval()
    randomize_parameters(generator)
    generator.to(device)
    mel = torch.randn(2, LATENT_CHANNELS, LATENT_FRAMES, device=device)
    lengths = [9, LATENT_FRAMES]
    mel[0, :, lengths[0] :] = -5
    expected = [
        generator(mel[index : index + 1, :, :frames], None)[0]
        for index, frames in enumerate(lengths)
    ]
    if channels_last:
        generator.use_channels_last()
    else:
        pass
    waveforms = generator(
        mel, None, torch.tensor(lengths, dtype=torch.int32, device=device)
    )
    for waveform, single in zip(waveforms, expected, strict=True):
        torch.testing.assert_close(
            waveform[:, : single.shape[-1]], single, rtol=1e-4, atol=1e-5
        )
        assert torch.count_nonzero(waveform[:, single.shape[-1] :]) == 0


def small_synthesizer(version: SoVITSVersion) -> SoVITSSynthesizer:
    config = SoVITSConfig(
        version=version,
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=16,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        resblock_kernel_sizes=[3, 7],
        resblock_dilation_sizes=[[1, 3, 5]] * 2,
        upsample_rates=[4, 2],
        upsample_initial_channel=32,
        upsample_kernel_sizes=[8, 4],
        gin_channels=512 if version == "v2" else 16,
    )
    model = SoVITSSynthesizer(config).eval()
    model.quantizer.codebook.normal_()
    return model


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.inference_mode()
def test_prior_graph_masks_stale_rows_and_reuses_the_seeded_noise() -> None:
    torch.manual_seed(171)
    model = small_synthesizer("v2ProPlus").cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = PriorGraph(model, 4, 64, stream, torch.cuda.graph_pool_handle())
    reference = VoiceReference(
        spectrogram=torch.randn(1, STYLE_FREQUENCY_BINS, 19, device="cuda"),
        key="test",
        speaker_embedding=torch.randn(1, SPEAKER_EMBEDDING_CHANNELS, device="cuda"),
    )

    def synthesize(lengths: list[int], scale: float) -> list[torch.Tensor]:
        return model.decode(
            [torch.arange(n, device="cuda") for n in lengths],
            [torch.arange(n // 2 + 1, device="cuda") for n in lengths],
            [reference] * len(lengths),
            speed=1.0,
            noise_scale=scale,
            generators=[torch.Generator(device="cuda").manual_seed(n) for n in lengths],
        )

    expected = synthesize([9, 3], 0.35)
    model.prior_graphs = [graph]
    saved = synthesize([9, 3], 0.35)
    synthesize([32, 25, 28, 31], 0.8)
    actual = synthesize([9, 3], 0.35)
    for direct, before, after in zip(expected, saved, actual, strict=True):
        assert torch.equal(before, after)
        torch.testing.assert_close(direct, after, rtol=0.002, atol=0.001)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@pytest.mark.parametrize("shared_voice", [True, False])
@torch.inference_mode()
def test_v5_content_feature_graph_matches_eager_and_masks_stale_rows(
    shared_voice: bool,
) -> None:
    torch.manual_seed(173)
    config = SoVITSV5Config(
        version="v5turbo",
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=16,
        hidden_channels=16,
        filter_channels=32,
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
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = ContentFeatureGraph(
        model, 4, 64, 32, stream, torch.cuda.graph_pool_handle()
    )
    torch.cuda.current_stream().wait_stream(stream)

    def run_content(
        semantic_lengths: list[int],
        phone_lengths: list[int],
        *,
        speed: float = 1.0,
    ) -> torch.Tensor:
        batch = batch_content(
            [torch.arange(length, device="cuda") for length in semantic_lengths],
            [torch.arange(length, device="cuda") for length in phone_lengths],
        )
        voice_rows = 1 if shared_voice else len(semantic_lengths)
        timbre_embedding = torch.linspace(
            -0.5,
            0.5,
            voice_rows * config.gin_channels,
            device="cuda",
        ).view(voice_rows, config.gin_channels, 1)
        conditioning = model.wns1.enc.cond_layer(timbre_embedding)
        mel_lengths = padded_lengths(
            [frames * V5_FEATURE_FRAME_STRIDE for frames in batch.content_lengths],
            batch.semantic_ids.device,
        )
        return model.content_features(
            batch, timbre_embedding, conditioning, speed, mel_lengths
        )

    expected = run_content([9, 3], [7, 4])
    model.content_graphs = [graph]
    saved = run_content([9, 3], [7, 4])
    run_content([32, 25, 28, 31], [30, 18, 22, 29])
    actual = run_content([9, 3], [7, 4])

    assert torch.equal(saved, actual)
    for row, frames in enumerate((36, 12)):
        torch.testing.assert_close(
            actual[row, :, :frames],
            expected[row, :, :frames],
            rtol=0.002,
            atol=0.001,
        )
    # Speed != 1.0 and widths beyond capacity must fall back cleanly to eager.
    assert run_content([9, 3], [7, 4], speed=1.25).shape[-1] == 30
    assert run_content([36], [10]).shape[-1] == 144


@pytest.mark.parametrize(
    "version,speed,channels_last",
    [("v2", 1.0, False), ("v2ProPlus", 1.3, True)],
)
@pytest.mark.parametrize("shared", [True, False])
@torch.inference_mode()
def test_sentence_batch_matches_independent_decodes(
    version: SoVITSVersion, speed: float, channels_last: bool, shared: bool
) -> None:
    """The shorter sentence must not hear padded phones, content or convolution tails."""
    torch.manual_seed(17)
    model = small_synthesizer(version)
    config = model.config
    reference = torch.randn(1, STYLE_FREQUENCY_BINS, 19)
    speaker = (
        torch.randn(1, SPEAKER_EMBEDDING_CHANNELS)
        if config.uses_speaker_embedding
        else None
    )
    semantic_ids = [torch.arange(7), torch.arange(18)]
    phone_ids = [torch.arange(11), torch.arange(4)]
    seeds = [17, 29]
    voices = [
        VoiceReference(spectrogram=reference, key="first", speaker_embedding=speaker),
        VoiceReference(spectrogram=-reference, key="second", speaker_embedding=speaker),
    ]
    if shared:
        voices[1] = voices[0]
    else:
        pass
    expected = [
        model.decode(
            [codes],
            [phones],
            [voice],
            speed=speed,
            noise_scale=0.5,
            generators=[torch.Generator().manual_seed(seed)],
        )[0]
        for codes, phones, seed, voice in zip(
            semantic_ids, phone_ids, seeds, voices, strict=True
        )
    ]
    if channels_last:
        model.dec.use_channels_last()
    else:
        pass
    batch_sizes: list[int] = []
    model.dec.register_forward_pre_hook(
        lambda module, inputs: batch_sizes.append(inputs[0].shape[0])
    )
    model.ref_enc.register_forward_pre_hook(
        lambda module, inputs: pytest.fail("a repeated V2 reference was re-encoded")
    )
    actual = model.decode(
        semantic_ids,
        phone_ids,
        voices,
        speed=speed,
        noise_scale=0.5,
        generators=[torch.Generator().manual_seed(seed) for seed in seeds],
    )
    assert batch_sizes == [2]
    for waveform, single in zip(actual, expected, strict=True):
        torch.testing.assert_close(waveform, single, rtol=1e-4, atol=1e-5)


def small_speaker_encoder() -> ERes2NetV2:
    config = ERes2NetV2Config(
        base_width=26,
        scale=2,
        expansion=2,
        blocks_per_stage=[1, 1, 1, 1],
        stem_channels=4,
        mel_bins=16,
    )
    model = ERes2NetV2(config).eval()
    randomize_parameters(model)
    return model


def test_folding_the_batch_norms_keeps_the_speaker_embedding() -> None:
    model = small_speaker_encoder()
    filter_bank_features = torch.randn(1, FILTER_BANK_FRAMES, model.config.mel_bins)
    with torch.no_grad():
        expected = model(filter_bank_features)
        model.fold_batch_norms()
        embedding = model(filter_bank_features)
    assert not any(isinstance(module, nn.BatchNorm2d) for module in model.modules())
    torch.testing.assert_close(embedding, expected, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_speaker_padding_does_not_leak_through_time_convolutions() -> None:
    model = small_speaker_encoder()
    model.fold_batch_norms()
    features = torch.randn(1, FILTER_BANK_FRAMES, model.config.mel_bins)
    for frames in range(FILTER_BANK_FRAMES - 8, FILTER_BANK_FRAMES + 1):
        mask = torch.arange(FILTER_BANK_FRAMES) < frames
        padded = model.frame_features(features * mask[:, None], mask)
        expected = model.frame_features(features[:, :frames])
        torch.testing.assert_close(padded[..., : expected.shape[-1]], expected)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="NVIDIA speaker graphs",
)
@torch.inference_mode()
def test_speaker_graph_replays_alternating_reference_lengths() -> None:
    model = small_speaker_encoder()
    model.fold_batch_norms()
    model.cuda().half()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        audio = [
            torch.randn(1, samples, device="cuda")
            for samples in (160000, 48000, 82480, 82240, 49920, 159999, 48000)
        ]
        expected = [model.embed(waveform) for waveform in audio]
        model.capture_graphs(stream, torch.cuda.graph_pool_handle())
        assert [graph.features.shape[1] for graph in model.graphs] == sorted(
            SPEAKER_GRAPH_FRAMES
        )
        with patch.object(model, "forward", side_effect=AssertionError("eager")):
            outputs = [model.embed(waveform) for waveform in audio]
        for output, reference in zip(outputs, expected, strict=True):
            torch.testing.assert_close(output, reference, rtol=2e-3, atol=2e-4)


def small_reference_encoder(device: str) -> ReferenceEncoder:
    hubert = HubertModel(
        HubertConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=2,
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
        )
    )
    # note (XXXXRT666): the hidden states themselves take the place of the semantic ids, which would hide small differences.
    codec = Mock(extract_latent=lambda states: states[:, :1, 1::2].float())
    return ReferenceEncoder(
        hubert=hubert.to(device).eval(),
        semantic_codec=codec,
        sovits_config=Mock(),
        speaker_encoder=None,
        device=torch.device(device),
    )


FULL_BATCH = (150, 201, 234, 226, 198, 213, 256)


@pytest.mark.parametrize(
    "lengths,capacity",
    [
        ((150,), 256),
        ((256,), 256),
        ((257,), 352),
        ((353,), 512),
        ((500,), 512),
        ((*FULL_BATCH, 255), 256),
        ((*FULL_BATCH, 257), 352),
        ((*FULL_BATCH, 500), 512),
    ],
)
@torch.inference_mode()
def test_padded_hubert_batches_match_each_clip_alone(
    lengths: tuple[int, ...], capacity: int
) -> None:
    encoder = small_reference_encoder("cpu")
    rows = len(lengths)
    # note (XXXXRT666): stale values stand for what an earlier replay left behind.
    inputs = torch.ones(rows, capacity, 16)
    valid_frames = torch.zeros(rows, 1, 1, capacity, dtype=torch.bool)
    semantic_ids = torch.empty(rows, capacity // 2)
    graph = Mock(
        replay=lambda: semantic_ids.copy_(
            encoder.hubert_semantic_ids(inputs, valid_frames)
        )
    )
    clips = [torch.randn(1, length, 16) for length in lengths]
    expected = encoder.prompt_semantic_ids(clips)
    encoder.hubert_graphs[rows, capacity] = HubertGraph(
        inputs=inputs,
        valid_frames=valid_frames,
        semantic_ids=semantic_ids,
        graph=graph,
    )
    actual = encoder.prompt_semantic_ids(clips)
    assert valid_frames[:, 0, 0].sum(1).tolist() == list(lengths)
    encoder.prompt_semantic_ids([torch.zeros_like(clip) for clip in clips])
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA HuBERT graphs",
)
@torch.inference_mode()
def test_hubert_graphs_match_the_encoder_for_one_clip_and_a_full_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # note (XXXXRT666): cuDNN convolutions round to TF32 by default, which differs with the input length and would hide a leak from the padding.
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    encoder = small_reference_encoder("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batches = [
            [torch.randn(1, length, 16, device="cuda") for length in lengths]
            for lengths in ((500,), (150,), (*FULL_BATCH, 500), (*FULL_BATCH, 255))
        ]
        expected = [encoder.prompt_semantic_ids(clips) for clips in batches]
        encoder.capture_graphs(stream, torch.cuda.graph_pool_handle())
        assert set(encoder.hubert_graphs) == {
            (rows, frames)
            for rows in (1, ENCODED_REQUESTS)
            for frames in HUBERT_GRAPH_FRAMES
        }
        with patch.object(
            encoder, "hubert_semantic_ids", side_effect=AssertionError("eager")
        ):
            outputs = [encoder.prompt_semantic_ids(clips) for clips in batches]
        for output, reference in zip(outputs, expected, strict=True):
            for row, other in zip(output, reference, strict=True):
                torch.testing.assert_close(row, other, atol=1e-5, rtol=1e-5)
