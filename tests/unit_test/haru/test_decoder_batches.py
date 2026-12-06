"""Test the Haru decoder's fixed graph batch plan."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.haru.decoder_batches import plan_decoder_batches


@pytest.mark.parametrize(
    ("ready_row_count", "expected"),
    [
        (1, [(0, 1, 1)]),
        (3, [(0, 3, 4)]),
        (24, [(0, 24, 24)]),
        (25, [(0, 24, 24), (24, 1, 1)]),
        (32, [(0, 24, 24), (24, 8, 8)]),
        (48, [(0, 24, 24), (24, 24, 24)]),
    ],
)
def test_batches_use_the_smallest_supported_bucket_and_split_at_24(
    ready_row_count: int, expected: list[tuple[int, int, int]]
) -> None:
    assert plan_decoder_batches(ready_row_count) == expected


def test_mock_graph_replay_keeps_reordered_subset_rows_in_their_session_slots() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("haru")
    from sglang_omni.models.haru.dynamic_decoder import DynamicDecoder

    class MockGraph:
        def __init__(
            self,
            batch_size: int,
            state_banks: tuple[torch.Tensor, torch.Tensor],
        ) -> None:
            self.current = 0
            self.states = [
                [state_banks[0].view(batch_size, 1)],
                [state_banks[1].view(batch_size, 1)],
            ]

        def step(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            previous_state = self.states[self.current][0]
            next_state = self.states[1 - self.current][0]
            audio = latents[:, 0] + previous_state
            next_state.copy_(previous_state + 1)
            self.current = 1 - self.current
            return audio.to(dtype, copy=True)

    decoder = object.__new__(DynamicDecoder)
    decoder.codec = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    decoder.canonical_state = torch.zeros((27, 1))
    decoder.buckets = {}
    for batch_size in (1, 2, 4, 8, 16, 24):
        first_state_bank = torch.zeros(batch_size)
        second_state_bank = torch.zeros(batch_size)
        state_banks = (first_state_bank, second_state_bank)
        decoder.buckets[batch_size] = (
            MockGraph(batch_size, state_banks),
            state_banks,
        )

    def move_state(
        decoder_graph: MockGraph,
        packed_state: torch.Tensor,
        decoder_slots: torch.Tensor,
        live_row_count: int,
        graph_batch_size: int,
        *,
        scatter: bool,
    ) -> None:
        graph_state = decoder_graph.states[decoder_graph.current][0]
        assert graph_state.data_ptr() == packed_state.data_ptr()
        if scatter:
            decoder.canonical_state.index_copy_(
                0, decoder_slots, graph_state[:live_row_count]
            )
        else:
            graph_state[:live_row_count].copy_(
                decoder.canonical_state.index_select(0, decoder_slots)
            )
            graph_state[live_row_count:].zero_()

    decoder.move_state = move_state

    first_audio = decoder.decode([2, 0], torch.tensor([[[10.0]], [[20.0]]]))
    inactive_state = decoder.canonical_state[[1, 3]].clone()
    subset_audio = decoder.decode([0], torch.tensor([[[30.0]]]))
    assert torch.equal(decoder.canonical_state[[1, 3]], inactive_state)
    reordered_audio = decoder.decode([0, 2], torch.tensor([[[40.0]], [[50.0]]]))
    split_slots = [*range(26, 2, -1), 1]
    split_latents = torch.arange(100.0, 125.0).view(25, 1, 1)
    split_audio = decoder.decode(split_slots, split_latents)

    assert first_audio.flatten().tolist() == [10.0, 20.0]
    assert subset_audio.flatten().tolist() == [31.0]
    assert reordered_audio.flatten().tolist() == [42.0, 51.0]
    assert split_audio.flatten().tolist() == split_latents.flatten().tolist()
    assert decoder.canonical_state[[1, 3]].flatten().tolist() == [1.0, 1.0]


def test_fused_state_movement_gathers_scatters_padding_and_reset_exactly() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    else:
        triton = pytest.importorskip("triton")
        pytest.importorskip("haru")
        from sglang_omni.models.haru.dynamic_decoder import (
            STATE_MOVE_BLOCK_SIZE,
            DynamicDecoder,
            move_decoder_state,
        )

        device = torch.device("cuda")
        total_state_size = 5
        graph_batch_size = 4
        live_row_count = 3
        decoder_slots = torch.tensor([3, 1, 2], device=device)
        layer_offsets = torch.tensor([0, 3], device=device, dtype=torch.int32)
        layer_sizes = torch.tensor([3, 2], device=device, dtype=torch.int32)
        canonical_state = torch.arange(
            4 * total_state_size, device=device, dtype=torch.bfloat16
        ).view(4, total_state_size)
        original_state = canonical_state.clone()
        packed_state = torch.full(
            (graph_batch_size * total_state_size,),
            -1,
            device=device,
            dtype=torch.bfloat16,
        )
        launch_grid = (
            triton.cdiv(max(layer_sizes.tolist()), STATE_MOVE_BLOCK_SIZE),
            graph_batch_size,
            len(layer_sizes),
        )

        move_decoder_state[launch_grid](
            canonical_state,
            packed_state,
            decoder_slots,
            layer_offsets,
            layer_sizes,
            total_state_size,
            graph_batch_size,
            live_row_count,
            False,
            STATE_MOVE_BLOCK_SIZE,
        )
        expected_packed_state = torch.zeros_like(packed_state)
        for layer_offset, layer_size in ((0, 3), (3, 2)):
            packed_rows = expected_packed_state[
                layer_offset
                * graph_batch_size : (layer_offset + layer_size)
                * graph_batch_size
            ].view(graph_batch_size, layer_size)
            packed_rows[:live_row_count].copy_(
                original_state[decoder_slots, layer_offset : layer_offset + layer_size]
            )
        assert torch.equal(packed_state, expected_packed_state)

        for layer_offset, layer_size in ((0, 3), (3, 2)):
            packed_rows = packed_state[
                layer_offset
                * graph_batch_size : (layer_offset + layer_size)
                * graph_batch_size
            ].view(graph_batch_size, layer_size)
            packed_rows[:live_row_count].add_(10)
            packed_rows[live_row_count:].fill_(99)
        expected_state = original_state.clone()
        for layer_offset, layer_size in ((0, 3), (3, 2)):
            packed_rows = packed_state[
                layer_offset
                * graph_batch_size : (layer_offset + layer_size)
                * graph_batch_size
            ].view(graph_batch_size, layer_size)
            expected_state[decoder_slots, layer_offset : layer_offset + layer_size] = (
                packed_rows[:live_row_count]
            )
        move_decoder_state[launch_grid](
            canonical_state,
            packed_state,
            decoder_slots,
            layer_offsets,
            layer_sizes,
            total_state_size,
            graph_batch_size,
            live_row_count,
            True,
            STATE_MOVE_BLOCK_SIZE,
        )
        assert torch.equal(canonical_state, expected_state)
        assert torch.equal(canonical_state[0], original_state[0])

        decoder = object.__new__(DynamicDecoder)
        decoder.canonical_state = canonical_state
        decoder.reset(1)
        expected_state = canonical_state.clone()
        packed_state.fill_(99)
        move_decoder_state[launch_grid](
            canonical_state,
            packed_state,
            decoder_slots,
            layer_offsets,
            layer_sizes,
            total_state_size,
            graph_batch_size,
            live_row_count,
            False,
            STATE_MOVE_BLOCK_SIZE,
        )
        for row, decoder_slot in enumerate(decoder_slots.tolist()):
            assert torch.equal(
                packed_state[0:12].view(4, 3)[row], expected_state[decoder_slot, :3]
            )
            assert torch.equal(
                packed_state[12:20].view(4, 2)[row], expected_state[decoder_slot, 3:]
            )
        assert torch.count_nonzero(packed_state[0:12].view(4, 3)[3]) == 0
        assert torch.count_nonzero(packed_state[12:20].view(4, 2)[3]) == 0
