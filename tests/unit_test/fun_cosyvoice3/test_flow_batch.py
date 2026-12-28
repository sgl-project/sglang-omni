# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import FunctionType, SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.fun_cosyvoice3.packed_dit import PackedRows
from sglang_omni.models.fun_cosyvoice3.prefix_cache import PrefixStepLayout
from sglang_omni.models.fun_cosyvoice3.prefix_conditioning import (
    ConditioningRow,
    TokenConditioning,
)
from sglang_omni.models.fun_cosyvoice3.stages import (
    FLOW_EULER_STEPS,
    CosyVoice3Vocoder,
    FlowBatchInput,
    FunCosyVoice3Flow,
    pack_flow_inputs,
    prepare_flow_conditioning,
)


class RecordingEstimator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, torch.Tensor | bool]] = []

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        *,
        streaming: bool,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "x": x.detach().clone(),
                "mask": mask.detach().clone(),
                "mu": mu.detach().clone(),
                "t": t.detach().clone(),
                "spks": spks.detach().clone(),
                "cond": cond.detach().clone(),
                "streaming": streaming,
            }
        )
        return (0.1 * x + mu + spks.unsqueeze(-1) + cond) * mask


class RecordingPackedEstimator:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.is_ragged = False
        self.is_compiled = False
        self.build_modulations(
            torch.linspace(0, 1, FLOW_EULER_STEPS + 1), torch.float32
        )

    def build_modulations(self, time_span: torch.Tensor, dtype: torch.dtype) -> None:
        step_count = len(time_span) - 1
        self.block_modulations = ((),) * step_count
        self.final_modulations = (torch.zeros(1, dtype=dtype),) * step_count

    def row_attention(
        self, rows: PackedRows, *, streaming: bool, dtype: torch.dtype
    ) -> SimpleNamespace:
        return SimpleNamespace(rows=rows, streaming=streaming, dtype=dtype)

    def rope_angles(self, frame_count: int) -> torch.Tensor:
        return torch.arange(frame_count, dtype=torch.float32).view(1, -1, 1)

    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        block_modulations: tuple[torch.Tensor, ...],
        final_modulation: torch.Tensor,
        rows: PackedRows,
        attention: SimpleNamespace,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        self.calls.append({"lengths": rows.lengths, "streaming": attention.streaming})
        positions = rows.positions.to(x.dtype).view(1, -1, 1)
        return 0.1 * x + mu + spks + cond + 0.01 * positions


def make_packed(flow: FakeFlow) -> FunCosyVoice3Flow:
    return FunCosyVoice3Flow(flow, packed_estimator=flow.packed_estimator)


class RecordingTRTEstimator:
    def __init__(self, max_batch: int = 16) -> None:
        self.max_batch = max_batch
        self.calls: list[dict[str, torch.Tensor]] = []

    def execute(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "x": x.detach().clone(),
                "mask": mask.detach().clone(),
                "mu": mu.detach().clone(),
                "t": t.detach().clone(),
                "spks": spks.detach().clone(),
                "cond": cond.detach().clone(),
            }
        )
        return (0.1 * x + mu + spks.unsqueeze(-1) + cond) * mask


class FakeDecoder:
    def __init__(
        self,
        channels: int,
        *,
        max_frames: int = 64,
        estimator: object | None = None,
    ) -> None:
        self.rand_noise = (
            torch.arange(channels * max_frames, dtype=torch.float32).reshape(
                1, channels, max_frames
            )
            / 100
        )
        self.t_scheduler = "cosine"
        self.inference_cfg_rate = 0.7
        self.estimator = estimator or RecordingEstimator()

    def forward_estimator(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        *,
        streaming: bool,
    ) -> torch.Tensor:
        return self.estimator(x, mask, mu, t, spks, cond, streaming=streaming)


class FakeFlow(torch.nn.Module):
    def __init__(
        self,
        *,
        channels: int = 4,
        token_mel_ratio: int = 2,
        max_frames: int = 64,
        estimator: object | None = None,
    ) -> None:
        super().__init__()
        self.output_size = channels
        self.token_mel_ratio = token_mel_ratio
        self.input_embedding = torch.nn.Embedding(32, channels)
        self.spk_embed_affine_layer = torch.nn.Linear(3, channels, bias=False)
        self.pre_lookahead_layer = lambda x, context=None: x
        self.pre_lookahead_len = 3
        self.decoder = FakeDecoder(channels, max_frames=max_frames, estimator=estimator)
        self.packed_estimator = RecordingPackedEstimator()
        with torch.no_grad():
            self.input_embedding.weight.copy_(
                torch.arange(32 * channels, dtype=torch.float32).reshape(32, channels)
                / 50
            )
            self.spk_embed_affine_layer.weight.copy_(
                torch.arange(channels * 3, dtype=torch.float32).reshape(channels, 3)
                / 20
            )


def make_input(
    token: list[int],
    *,
    prompt_token: list[int] | None = None,
    prompt_value: float = 0.0,
    embedding: tuple[float, float, float] = (1.0, 2.0, 3.0),
    channels: int = 4,
) -> FlowBatchInput:
    prompt_token = prompt_token or []
    return FlowBatchInput(
        token=torch.tensor([token], dtype=torch.int32),
        prompt_token=torch.tensor([prompt_token], dtype=torch.int32),
        prompt_feat=torch.full((1, len(prompt_token) * 2, channels), prompt_value),
        embedding=torch.tensor([embedding]),
    )


def infer_flow(flow: FakeFlow, inputs: list[FlowBatchInput]) -> list[torch.Tensor]:
    return FunCosyVoice3Flow(flow).inference(inputs)


def test_pack_flow_inputs_keeps_prompt_and_target_contiguous() -> None:
    flow = FakeFlow()
    items = [
        make_input([0, 8, 0], prompt_token=[4]),
        make_input([0], prompt_token=[5, 6, 7]),
    ]

    packed = pack_flow_inputs(flow, items)

    assert packed.token.dtype == torch.int32
    assert packed.token.tolist() == [[4, 0, 8, 0], [5, 6, 7, 0]]
    assert packed.combined_token_lengths == (4, 4)
    assert packed.prompt_token_lengths == (1, 3)
    assert packed.target_token_lengths == (3, 1)
    assert packed.combined_token_lengths_tensor.tolist() == [4, 4]
    assert packed.token_mask.squeeze(-1).tolist() == [
        [True, True, True, True],
        [True, True, True, True],
    ]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_flow_inputs_uploads_without_a_host_wait() -> None:
    items = [
        make_input([0, 8, 0], prompt_token=[4], prompt_value=0.5),
        make_input([0], prompt_token=[5, 6, 7], prompt_value=1.5),
    ]
    reference = pack_flow_inputs(FakeFlow(), items)
    flow = FakeFlow().cuda()
    sync_debug_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        packed = pack_flow_inputs(flow, items)
    finally:
        torch.cuda.set_sync_debug_mode(sync_debug_mode)
    assert torch.equal(packed.token.cpu(), reference.token)
    assert torch.equal(packed.token_mask.cpu(), reference.token_mask)
    assert torch.equal(
        packed.combined_token_lengths_tensor.cpu(),
        reference.combined_token_lengths_tensor,
    )
    assert torch.equal(packed.prompt_feat.cpu(), reference.prompt_feat)
    assert torch.equal(packed.embedding.cpu(), reference.embedding)


def test_pack_flow_inputs_builds_variable_length_token_masks() -> None:
    packed = pack_flow_inputs(
        FakeFlow(),
        [
            make_input([0], prompt_token=[]),
            make_input([3, 0], prompt_token=[4, 0]),
        ],
    )

    assert packed.token.tolist() == [[0, 0, 0, 0], [4, 0, 3, 0]]
    assert packed.token_mask.squeeze(-1).tolist() == [
        [True, False, False, False],
        [True, True, True, True],
    ]
    assert packed.prompt_mel_lengths == (0, 4)
    assert packed.total_mel_lengths == (2, 8)


def test_flow_batch_builds_variable_length_mel_masks_and_conditions() -> None:
    flow = FakeFlow()
    items = [
        make_input([1], prompt_token=[], prompt_value=3.0),
        make_input([2, 3], prompt_token=[4, 5], prompt_value=7.0),
    ]

    infer_flow(flow, items)

    first = flow.decoder.estimator.calls[0]
    mask = first["mask"][:2]
    cond = first["cond"][:2]
    assert mask[:, 0].bool().tolist() == [
        [True, True, False, False, False, False, False, False],
        [True, True, True, True, True, True, True, True],
    ]
    assert torch.count_nonzero(cond[0]) == 0
    torch.testing.assert_close(cond[1, :, :4], torch.full((4, 4), 7.0))
    assert torch.count_nonzero(cond[1, :, 4:]) == 0


@pytest.mark.parametrize("is_buffered_packed", [False, True])
def test_buffered_flow_takes_the_packed_solve_only_on_the_packed_route(
    is_buffered_packed: bool,
) -> None:
    flow = FakeFlow(max_frames=128)
    packed_flow = make_packed(flow)
    packed_flow.is_buffered_packed = is_buffered_packed
    items = [
        make_input([1], prompt_token=[2], prompt_value=0.5),
        make_input([3, 4], prompt_token=[5, 6], prompt_value=1.5),
    ]

    mels = packed_flow.inference(items)

    assert [tuple(mel.shape) for mel in mels] == [(1, 4, 2), (1, 4, 4)]
    assert bool(flow.packed_estimator.calls) is is_buffered_packed
    assert bool(flow.decoder.estimator.calls) is not is_buffered_packed


def test_flow_batch_cfg_uses_two_times_request_batch() -> None:
    flow = FakeFlow()

    infer_flow(
        flow,
        [make_input([1]), make_input([2]), make_input([3])],
    )

    for call in flow.decoder.estimator.calls:
        assert call["x"].shape[0] == 6
        assert call["mask"].shape[0] == 6
        assert call["mu"].shape[0] == 6
        # The ODE time is a scalar shared by the batch and by both CFG halves,
        # so only one row is materialised; the DiT broadcasts it.
        assert call["t"].shape[0] == 1
        assert call["spks"].shape[0] == 6
        assert call["cond"].shape[0] == 6
        assert call["streaming"] is False


def test_flow_batch_cfg_builds_conditional_and_unconditional_halves() -> None:
    flow = FakeFlow()
    items = [
        make_input([1], prompt_token=[2], prompt_value=2.0),
        make_input([3], prompt_token=[4], prompt_value=4.0),
    ]

    infer_flow(flow, items)

    first = flow.decoder.estimator.calls[0]
    torch.testing.assert_close(first["x"][:2], first["x"][2:])
    torch.testing.assert_close(first["mask"][:2], first["mask"][2:])
    assert torch.count_nonzero(first["mu"][:2]) > 0
    assert torch.count_nonzero(first["spks"][:2]) > 0
    assert torch.count_nonzero(first["cond"][:2]) > 0
    assert torch.count_nonzero(first["mu"][2:]) == 0
    assert torch.count_nonzero(first["spks"][2:]) == 0
    assert torch.count_nonzero(first["cond"][2:]) == 0


def test_flow_batch_matches_serial_reference_for_mixed_lengths() -> None:
    items = [
        make_input([1, 0], prompt_token=[2], prompt_value=0.5),
        make_input([3], prompt_token=[4, 5], prompt_value=1.5),
        make_input([6, 7, 8], prompt_token=[], prompt_value=2.5),
    ]
    serial = [infer_flow(FakeFlow(), [item])[0] for item in items]
    batched = infer_flow(FakeFlow(), items)

    assert [mel.shape for mel in batched] == [(1, 4, 4), (1, 4, 2), (1, 4, 6)]
    for actual, expected in zip(batched, serial, strict=True):
        torch.testing.assert_close(actual, expected)


def test_flow_batch_rejects_noise_buffer_overflow() -> None:
    flow = FakeFlow(max_frames=4)

    with pytest.raises(ValueError, match="rand_noise.*4.*6"):
        infer_flow(flow, [make_input([1, 2, 3])])


def test_flow_batch_rejects_prompt_alignment_mismatch() -> None:
    item = make_input([1], prompt_token=[2])
    item = FlowBatchInput(
        token=item.token,
        prompt_token=item.prompt_token,
        prompt_feat=torch.zeros(1, 1, 4),
        embedding=item.embedding,
    )

    with pytest.raises(ValueError, match="prompt feature length"):
        infer_flow(FakeFlow(), [item])


def test_flow_batch_tensorrt_matches_pytorch_serial() -> None:
    items = [
        make_input([1, 0], prompt_token=[2], prompt_value=0.5),
        make_input([3], prompt_token=[4, 5], prompt_value=1.5),
    ]
    serial = [infer_flow(FakeFlow(), [item])[0] for item in items]
    batched = infer_flow(FakeFlow(estimator=RecordingTRTEstimator(max_batch=2)), items)
    for actual, expected in zip(batched, serial, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("decode", "expected_replays"),
    [
        (CosyVoice3Vocoder.hop_batch, []),
        (CosyVoice3Vocoder.leftover_batch, [FLOW_EULER_STEPS + 1]),
    ],
)
def test_a_shortened_eager_solve_leaves_graph_replays_whole(
    decode: FunctionType, expected_replays: list[int]
) -> None:
    replayed_time_points: list[int] = []

    def refuse(**inputs: torch.Tensor) -> None:
        replayed_time_points.append(len(inputs["time_span"]))

    flow = make_packed(FakeFlow())
    flow.whole_history_cuda_graph_runner = SimpleNamespace(run=refuse)
    vocoder = SimpleNamespace(flow=flow, autocast_dtype=None)

    decode(vocoder, [make_input([1, 2, 3, 4, 5])], eager_euler_steps=2)

    assert replayed_time_points == expected_replays
    assert len(flow.packed_estimator.calls) == 2


def test_flow_causal_batch_uses_streaming_mask_and_strips_lookahead() -> None:
    flow = FakeFlow(max_frames=128)
    items = [
        make_input([1] * 28),
        make_input([2] * 28),
    ]
    mels = make_packed(flow).inference_causal(items)
    assert all(call["streaming"] is True for call in flow.packed_estimator.calls)
    assert flow.packed_estimator.calls[0]["lengths"] == (50, 50, 50, 50)
    assert mels[0].shape == (1, 4, 50)
    assert mels[1].shape == (1, 4, 50)


def test_flow_causal_batch_mixed_prompt_matches_serial() -> None:
    items = [
        make_input([1] * 78, prompt_token=[3] * 25),
        make_input([2] * 78, prompt_token=[4] * 50),
    ]
    serial = [
        make_packed(FakeFlow(max_frames=512)).inference_causal([item])[0]
        for item in items
    ]
    batched = make_packed(FakeFlow(max_frames=512)).inference_causal(items)
    assert batched[0].shape == serial[0].shape
    assert batched[1].shape == serial[1].shape
    for actual, expected in zip(batched, serial, strict=True):
        torch.testing.assert_close(actual, expected)


def test_batched_lookahead_uses_each_rows_context_and_masks_the_tail() -> None:
    flow = FakeFlow()
    batch_sizes = []

    def lookahead(inputs: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch_sizes.append(inputs.shape[0])
        combined = torch.cat((inputs, context), dim=1)
        return inputs + combined[:, 3:] + 1

    flow.pre_lookahead_layer = lookahead
    items = [
        make_input([1, 2, 3, 4]),
        make_input([2, 3, 4, 5, 6, 7], prompt_token=[8, 9], prompt_value=1.0),
        make_input([3, 4, 5, 6, 7, 8], prompt_token=[9], prompt_value=2.0),
    ]
    packed = pack_flow_inputs(flow, items)
    batch = prepare_flow_conditioning(flow, packed, finalize=False)
    assert batch_sizes == [3]
    for index, item in enumerate(items):
        single = prepare_flow_conditioning(
            flow, pack_flow_inputs(flow, [item]), finalize=False
        )
        frames = single.mel_lengths[0]
        for name in ("token_condition", "prompt_mel"):
            actual = getattr(batch, name)[index]
            torch.testing.assert_close(actual[:, :frames], getattr(single, name)[0])
            assert not torch.count_nonzero(actual[:, frames:])


class TokenEncoderFlow(torch.nn.Module):
    """CosyVoice3's Flow without its DiT."""

    def __init__(self) -> None:
        super().__init__()
        encoder = pytest.importorskip("cosyvoice.transformer.upsample_encoder")
        torch.manual_seed(0)
        self.output_size = 80
        self.token_mel_ratio = 2
        self.pre_lookahead_len = 3
        self.input_embedding = torch.nn.Embedding(50, 80)
        self.pre_lookahead_layer = encoder.PreLookaheadLayer(80, 32, 3)
        self.spk_embed_affine_layer = torch.nn.Linear(192, 80)
        self.decoder = SimpleNamespace(
            rand_noise=torch.randn(1, 80, 600), t_scheduler="cosine"
        )


@torch.inference_mode()
def test_token_conditioning_of_new_frames_equals_the_whole_history_encoder() -> None:
    """A new prompt, the hop after it, a later hop and a last chunk in one step."""
    flow = TokenEncoderFlow()
    items = [
        FlowBatchInput(
            token=torch.randint(0, 50, (1, tokens), dtype=torch.int32),
            prompt_token=torch.randint(0, 50, (1, prompt_tokens), dtype=torch.int32),
            prompt_feat=torch.randn(1, prompt_tokens * 2, 80),
            embedding=torch.randn(1, 192),
        )
        for prompt_tokens, tokens in ((50, 28), (25, 78), (25, 37))
    ]
    # The item, the frames its row solves, and the tokens it holds past them.
    solves = [(0, 0, 50), (0, 50, 150), (1, 100, 200), (2, 100, 124)]
    layout = PrefixStepLayout(
        half_frames=300, row_slots=6, segment_count=0, page_table_width=0
    )
    conditioning = TokenConditioning(
        input_embedding=flow.input_embedding,
        lookahead_conv=flow.pre_lookahead_layer.conv1,
        history_conv=flow.pre_lookahead_layer.conv2,
        speaker_projection=flow.spk_embed_affine_layer,
        noise_table=flow.decoder.rand_noise,
        token_mel_ratio=flow.token_mel_ratio,
    )
    staged = np.full(conditioning.size(layout), 7, dtype=np.int64)
    used = conditioning.load(
        staged,
        layout,
        [
            ConditioningRow(
                tokens=torch.cat((items[item].prompt_token, items[item].token), dim=1)[
                    0
                ].numpy(),
                prompt_mel=items[item].prompt_feat[0].numpy(),
                speaker_embedding=items[item].embedding[0].numpy(),
                start_frame=start_frame,
                end_frame=end_frame,
            )
            for item, start_frame, end_frame in solves
        ],
    )
    assert used <= len(staged)
    positions = torch.zeros(layout.half_frames, dtype=torch.int64)
    positions[:274] = torch.cat([torch.arange(start, end) for _, start, end in solves])
    noise, mu, speakers, mel_conditioning = conditioning(
        torch.from_numpy(staged), layout, positions
    )
    whole = prepare_flow_conditioning(
        flow, pack_flow_inputs(flow, items), finalize=True
    )

    def new_frames(padded: torch.Tensor) -> torch.Tensor:
        return torch.cat([padded[item, :, start:end].T for item, start, end in solves])

    for actual, padded in (
        (mu, whole.token_condition),
        (noise, whole.noisy_mel),
        (mel_conditioning, whole.prompt_mel),
    ):
        torch.testing.assert_close(
            actual[0, :274], new_frames(padded), atol=1e-5, rtol=0
        )
    assert not mel_conditioning[0, 274:].any()
    torch.testing.assert_close(
        speakers[:4], whole.speaker_embedding[[item for item, _, _ in solves]]
    )
