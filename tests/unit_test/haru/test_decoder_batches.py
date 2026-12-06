"""Test Haru's decoder graph planner and state ownership."""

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


def test_mock_graph_preserves_state_for_padding_reordering_and_splitting() -> None:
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
            self.state_banks = state_banks
            self.batch_size = batch_size

        def step(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            previous_state = self.state_banks[self.current].view(self.batch_size)
            next_state = self.state_banks[1 - self.current].view(self.batch_size)
            audio = latents[:, 0, 0] + previous_state
            next_state.copy_(previous_state + 1)
            self.current = 1 - self.current
            return audio[:, None].to(dtype, copy=True)

    decoder = object.__new__(DynamicDecoder)
    decoder.codec = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    decoder.canonical_state = torch.zeros((48, 1))
    decoder.buckets = {}
    for batch_size in (1, 2, 4, 8, 16, 24):
        state_banks = (torch.zeros(batch_size), torch.zeros(batch_size))
        decoder.buckets[batch_size] = (MockGraph(batch_size, state_banks), state_banks)

    def move_state(
        packed_state: torch.Tensor,
        decoder_slots: torch.Tensor,
        live_row_count: int,
        graph_batch_size: int,
        *,
        scatter: bool,
    ) -> None:
        packed_rows = packed_state.view(graph_batch_size)
        if scatter:
            decoder.canonical_state[decoder_slots, 0] = packed_rows[:live_row_count]
        else:
            packed_rows[:live_row_count].copy_(
                decoder.canonical_state[decoder_slots, 0]
            )
            packed_rows[live_row_count:].zero_()

    decoder.move_state = move_state
    expected_states = [0.0] * 48

    def decode_and_check(slots: list[int], first_latent: float) -> torch.Tensor:
        latent_values = [first_latent + row for row in range(len(slots))]
        latents = torch.tensor(latent_values).view(-1, 1, 1)
        expected_audio = []
        for slot, latent in zip(slots, latent_values, strict=True):
            expected_audio.append(latent + expected_states[slot])
            expected_states[slot] += 1
        audio = decoder.decode(slots, latents).flatten()
        assert torch.equal(audio, torch.tensor(expected_audio))
        assert torch.equal(decoder.canonical_state[:, 0], torch.tensor(expected_states))
        return audio

    first_audio = decode_and_check([2, 0, 1], 10)
    first_snapshot = first_audio.clone()

    inactive_before_subset = decoder.canonical_state[1:].clone()
    decode_and_check([0], 40)
    assert torch.equal(decoder.canonical_state[1:], inactive_before_subset)

    decode_and_check([1, 2, 0], 50)
    assert torch.equal(first_audio, first_snapshot)

    decode_and_check(list(range(48)), 100)
    decode_and_check([*range(47, 23, -1), 2, 0, 1], 200)


@pytest.mark.accelerator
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
        graph_batch_size = 4
        live_row_count = 3
        layer_sizes_list = [515, 7]
        layer_offsets_list = [0, layer_sizes_list[0]]
        total_state_size = sum(layer_sizes_list)
        decoder_slots = torch.tensor([3, 1, 2], device=device)
        layer_offsets = torch.tensor(
            layer_offsets_list, device=device, dtype=torch.int32
        )
        layer_sizes = torch.tensor(layer_sizes_list, device=device, dtype=torch.int32)
        canonical_state = (
            torch.arange(4 * total_state_size, device=device, dtype=torch.int32)
            .remainder(16)
            .to(torch.bfloat16)
            .view(4, total_state_size)
        )
        original_state = canonical_state.clone()
        packed_state = torch.full(
            (graph_batch_size * total_state_size,),
            -1,
            device=device,
            dtype=torch.bfloat16,
        )
        launch_grid = (
            triton.cdiv(max(layer_sizes_list), STATE_MOVE_BLOCK_SIZE),
            graph_batch_size,
            len(layer_sizes_list),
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
        for offset, size in zip(layer_offsets_list, layer_sizes_list, strict=True):
            expected_rows = expected_packed_state[
                offset * graph_batch_size : (offset + size) * graph_batch_size
            ].view(graph_batch_size, size)
            expected_rows[:live_row_count].copy_(
                original_state[decoder_slots, offset : offset + size]
            )
        assert torch.equal(packed_state, expected_packed_state)

        expected_state = original_state.clone()
        for offset, size in zip(layer_offsets_list, layer_sizes_list, strict=True):
            packed_rows = packed_state[
                offset * graph_batch_size : (offset + size) * graph_batch_size
            ].view(graph_batch_size, size)
            packed_rows[:live_row_count].add_(2)
            packed_rows[live_row_count:].fill_(99)
            expected_state[decoder_slots, offset : offset + size] = packed_rows[
                :live_row_count
            ]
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

        before_reset = canonical_state.clone()
        assert torch.count_nonzero(before_reset[1]) > 0
        expected_after_reset = before_reset.clone()
        expected_after_reset[1].zero_()
        decoder = object.__new__(DynamicDecoder)
        decoder.canonical_state = canonical_state
        decoder.reset(1)
        assert torch.equal(canonical_state, expected_after_reset)
        assert torch.equal(canonical_state[[0, 2, 3]], before_reset[[0, 2, 3]])

        packed_state.fill_(99)
        expected_packed_state.zero_()
        for offset, size in zip(layer_offsets_list, layer_sizes_list, strict=True):
            expected_rows = expected_packed_state[
                offset * graph_batch_size : (offset + size) * graph_batch_size
            ].view(graph_batch_size, size)
            expected_rows[:live_row_count].copy_(
                expected_after_reset[decoder_slots, offset : offset + size]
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
        assert torch.equal(packed_state, expected_packed_state)


@pytest.mark.accelerator
def test_dynamic_decoder_cuda_graphs_match_independent_serial_streams() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    elif not torch.cuda.is_bf16_supported():
        pytest.skip("Haru Triton codec requires CUDA BF16")
    else:
        pytest.importorskip("triton")
        pytest.importorskip("haru")
        from haru.config import CodecConfig
        from haru.models.vibevoice_codec import VibeVoiceCodec, open_stream

        from sglang_omni.models.haru.dynamic_decoder import DynamicDecoder

        # Match the published Haru-4B codec shape; reduced channels are not a
        # supported substitute for exercising the Triton codec kernels.
        codec = VibeVoiceCodec(
            CodecConfig(
                latent_dim=64,
                base_channels=32,
                ratios=[8, 5, 5, 4, 2, 2],
                encoder_depths=[3, 3, 3, 3, 3, 3, 8],
                decoder_depths=[8, 3, 3, 3, 3, 3, 3],
                norm_eps=1e-5,
                latent_std=0.5,
            )
        ).to(device="cuda", dtype=torch.bfloat16)
        codec.eval()

        with torch.no_grad():
            decoder = DynamicDecoder(codec, slot_capacity=3)
            serial_streams = [open_stream(codec, backend="triton") for _ in range(3)]
            silence = torch.zeros((1, 1, 64), device="cuda", dtype=torch.bfloat16)
            for stream in serial_streams:
                stream.decode(silence)
                stream.reset()

            generator = torch.Generator(device="cuda").manual_seed(71)

            def compare_batch(
                slots: list[int], latents: torch.Tensor, *, require_exact: bool = False
            ) -> torch.Tensor:
                expected = torch.cat(
                    [
                        serial_streams[slot].decode(latents[row : row + 1])
                        for row, slot in enumerate(slots)
                    ]
                )
                actual = decoder.decode(slots, latents)
                actual_rows = actual.float().flatten(1)
                expected_rows = expected.float().flatten(1)
                difference = (actual_rows - expected_rows).abs()
                rmse = difference.square().mean(dim=1).sqrt()
                reference_rms = expected_rows.square().mean(dim=1).sqrt()
                reference_peak = expected_rows.abs().amax(dim=1)
                assert torch.isfinite(actual_rows).all()
                if require_exact:
                    assert torch.equal(actual, expected)
                else:
                    pass
                assert torch.all(
                    rmse
                    <= torch.maximum(rmse.new_full((), 1 / 32767), 0.05 * reference_rms)
                )
                assert torch.all(
                    difference.amax(dim=1)
                    <= torch.maximum(
                        rmse.new_full((), 2 / 32767), 0.10 * reference_peak
                    )
                )
                return actual

            first_latents = torch.randn(
                (3, 1, 64), device="cuda", dtype=torch.bfloat16, generator=generator
            )
            first_output = compare_batch([2, 0, 1], first_latents)
            first_snapshot = first_output.clone()

            inactive_state = decoder.canonical_state[[1, 2]].clone()
            compare_batch(
                [0],
                torch.randn(
                    (1, 1, 64), device="cuda", dtype=torch.bfloat16, generator=generator
                ),
            )
            assert torch.equal(decoder.canonical_state[[1, 2]], inactive_state)

            compare_batch(
                [1, 2, 0],
                torch.randn(
                    (3, 1, 64), device="cuda", dtype=torch.bfloat16, generator=generator
                ),
            )
            assert torch.equal(first_output, first_snapshot)

            state_before_reset = decoder.canonical_state.clone()
            expected_after_reset = state_before_reset.clone()
            expected_after_reset[2].zero_()
            decoder.reset(2)
            assert torch.equal(decoder.canonical_state, expected_after_reset)
            serial_streams[2].reset()
            compare_batch(
                [2],
                torch.randn(
                    (1, 1, 64), device="cuda", dtype=torch.bfloat16, generator=generator
                ),
                require_exact=True,
            )
            assert torch.equal(
                decoder.canonical_state[[0, 1]], expected_after_reset[[0, 1]]
            )
