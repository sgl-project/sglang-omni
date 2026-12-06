# SPDX-License-Identifier: Apache-2.0
"""Test Haru's shared codec graph planner and state ownership."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.haru.codec_batches import plan_codec_batches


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
    assert plan_codec_batches(ready_row_count) == expected


def test_mock_graph_preserves_state_for_padding_reordering_and_splitting() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("haru")
    from sglang_omni.models.haru.dynamic_codec import DynamicCodecDirection

    class MockGraph:
        def __init__(
            self,
            batch_size: int,
            state_banks: tuple[torch.Tensor, torch.Tensor],
        ) -> None:
            self.current = 0
            self.state_banks = state_banks
            self.batch_size = batch_size

        def step(self, frames: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            previous_state = self.state_banks[self.current].view(self.batch_size)
            next_state = self.state_banks[1 - self.current].view(self.batch_size)
            values = frames[:, 0, 0] + previous_state
            next_state.copy_(previous_state + 1)
            self.current = 1 - self.current
            return values[:, None].to(dtype, copy=True)

    codec_direction = object.__new__(DynamicCodecDirection)
    codec_direction.codec = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32
    )
    codec_direction.canonical_state = torch.zeros((48, 1))
    codec_direction.buckets = {}
    for batch_size in (1, 2, 4, 8, 16, 24):
        state_banks = (torch.zeros(batch_size), torch.zeros(batch_size))
        codec_direction.buckets[batch_size] = (
            MockGraph(batch_size, state_banks),
            state_banks,
        )

    def move_state(
        packed_state: torch.Tensor,
        codec_slots: torch.Tensor,
        live_row_count: int,
        graph_batch_size: int,
        *,
        scatter: bool,
    ) -> None:
        packed_rows = packed_state.view(graph_batch_size)
        if scatter:
            codec_direction.canonical_state[codec_slots, 0] = packed_rows[
                :live_row_count
            ]
        else:
            packed_rows[:live_row_count].copy_(
                codec_direction.canonical_state[codec_slots, 0]
            )
            packed_rows[live_row_count:].zero_()

    codec_direction.move_state = move_state
    expected_states = [0.0] * 48

    def step_and_check(slots: list[int], first_frame: float) -> torch.Tensor:
        frame_values = [first_frame + row for row in range(len(slots))]
        frames = torch.tensor(frame_values).view(-1, 1, 1)
        expected_output = []
        for slot, frame_value in zip(slots, frame_values, strict=True):
            expected_output.append(frame_value + expected_states[slot])
            expected_states[slot] += 1
        output = codec_direction.step(slots, frames).flatten()
        assert torch.equal(output, torch.tensor(expected_output))
        assert torch.equal(
            codec_direction.canonical_state[:, 0], torch.tensor(expected_states)
        )
        return output

    first_output = step_and_check([2, 0, 1], 10)
    first_snapshot = first_output.clone()
    step_and_check([0], 40)
    step_and_check([1, 2, 0], 50)
    assert torch.equal(first_output, first_snapshot)
    step_and_check(list(range(48)), 100)
    step_and_check([*range(47, 23, -1), 2, 0, 1], 200)


@pytest.mark.accelerator
def test_fused_state_movement_gathers_scatters_padding_and_reset_exactly() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    else:
        triton = pytest.importorskip("triton")
        pytest.importorskip("haru")
        from sglang_omni.models.haru.dynamic_codec import (
            CODEC_STATE_MOVE_BLOCK_SIZE,
            DynamicCodecDirection,
            move_codec_state,
        )

        device = torch.device("cuda")
        graph_batch_size = 4
        live_row_count = 3
        layer_sizes_list = [515, 7]
        layer_offsets_list = [0, layer_sizes_list[0]]
        total_state_size = sum(layer_sizes_list)
        codec_slots = torch.tensor([3, 1, 2], device=device)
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
            triton.cdiv(max(layer_sizes_list), CODEC_STATE_MOVE_BLOCK_SIZE),
            graph_batch_size,
            len(layer_sizes_list),
        )

        def packed_layer(state: torch.Tensor, offset: int, size: int) -> torch.Tensor:
            return state[
                offset * graph_batch_size : (offset + size) * graph_batch_size
            ].view(graph_batch_size, size)

        def expected_packed(state: torch.Tensor) -> torch.Tensor:
            expected = torch.zeros_like(packed_state)
            for offset, size in zip(layer_offsets_list, layer_sizes_list, strict=True):
                packed_layer(expected, offset, size)[:live_row_count].copy_(
                    state[codec_slots, offset : offset + size]
                )
            return expected

        def move(packed: torch.Tensor, *, scatter: bool) -> None:
            move_codec_state[launch_grid](
                canonical_state,
                packed,
                codec_slots,
                layer_offsets,
                layer_sizes,
                total_state_size,
                graph_batch_size,
                live_row_count,
                scatter,
                CODEC_STATE_MOVE_BLOCK_SIZE,
            )

        move(packed_state, scatter=False)
        expected_packed_state = expected_packed(original_state)
        assert torch.equal(packed_state, expected_packed_state)

        for offset, size in zip(layer_offsets_list, layer_sizes_list, strict=True):
            rows = packed_layer(packed_state, offset, size)
            rows[:live_row_count].add_(2)
            rows[live_row_count:].fill_(99)
        expected_state = original_state.clone()
        expected_state[codec_slots] += 2
        move(packed_state, scatter=True)
        assert torch.equal(canonical_state, expected_state)

        assert torch.count_nonzero(canonical_state[1]) > 0
        expected_after_reset = canonical_state.clone()
        expected_after_reset[1].zero_()
        codec_direction = object.__new__(DynamicCodecDirection)
        codec_direction.canonical_state = canonical_state
        codec_direction.reset(1)
        assert torch.equal(canonical_state, expected_after_reset)

        packed_state.fill_(99)
        expected_packed_state = expected_packed(expected_after_reset)
        move(packed_state, scatter=False)
        assert torch.equal(packed_state, expected_packed_state)


@pytest.mark.accelerator
@pytest.mark.parametrize("direction", ["encode", "decode"])
def test_dynamic_codec_cuda_graphs_match_independent_serial_streams(
    direction: str,
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    elif not torch.cuda.is_bf16_supported():
        pytest.skip("Haru Triton codec requires CUDA BF16")
    else:
        pytest.importorskip("triton")
        pytest.importorskip("haru")
        from haru.config import CodecConfig
        from haru.models.vibevoice_codec import (
            CausalConv1d,
            CausalConvTranspose1d,
            VibeVoiceCodec,
            open_stream,
        )

        from sglang_omni.models.haru.dynamic_codec import DynamicCodecDirection

        # Haru 0.1.1 defaults match its published Haru-4B codec shape.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(71)
            codec = VibeVoiceCodec(CodecConfig())
            for module in codec.modules():
                if isinstance(module, CausalConv1d):
                    fan_in = module.weight.shape[1] * module.weight.shape[2]
                    bound = fan_in**-0.5
                    torch.nn.init.uniform_(module.weight, -bound, bound)
                    torch.nn.init.zeros_(module.bias)
                elif isinstance(module, CausalConvTranspose1d):
                    fan_in = module.weight.shape[0] * module.weight.shape[2]
                    bound = fan_in**-0.5
                    torch.nn.init.uniform_(module.weight, -bound, bound)
                    torch.nn.init.zeros_(module.bias)
                else:
                    pass
        codec = codec.to(device="cuda", dtype=torch.bfloat16)
        codec.eval()

        with torch.no_grad():
            codec_direction = DynamicCodecDirection(
                codec, slot_capacity=3, direction=direction
            )
            serial_streams = [open_stream(codec, backend="triton") for _ in range(3)]
            if direction == "encode":
                silence = torch.zeros(
                    (1, codec.config.frame_samples), device="cuda", dtype=codec.dtype
                )
            elif direction == "decode":
                silence = torch.zeros(
                    (1, 1, codec.config.latent_dim), device="cuda", dtype=codec.dtype
                )
            else:
                raise ValueError(f"unsupported test codec direction: {direction}")
            for stream in serial_streams:
                if direction == "encode":
                    stream.encode(silence)
                elif direction == "decode":
                    stream.decode(silence)
                else:
                    raise ValueError(f"unsupported test codec direction: {direction}")
                stream.reset()

            generator = torch.Generator(device="cuda").manual_seed(71)

            def make_frames(row_count: int) -> torch.Tensor:
                if direction == "encode":
                    return (
                        torch.randn(
                            (row_count, codec.config.frame_samples),
                            device="cuda",
                            dtype=codec.dtype,
                            generator=generator,
                        )
                        * 0.1
                    )
                elif direction == "decode":
                    return torch.randn(
                        (row_count, 1, codec.config.latent_dim),
                        device="cuda",
                        dtype=codec.dtype,
                        generator=generator,
                    )
                else:
                    raise ValueError(f"unsupported test codec direction: {direction}")

            def compare_batch(
                slots: list[int], frames: torch.Tensor, *, require_exact: bool = False
            ) -> torch.Tensor:
                if direction == "encode":
                    expected = torch.cat(
                        [
                            serial_streams[slot].encode(frames[row : row + 1])
                            for row, slot in enumerate(slots)
                        ]
                    )
                elif direction == "decode":
                    expected = torch.cat(
                        [
                            serial_streams[slot].decode(frames[row : row + 1])
                            for row, slot in enumerate(slots)
                        ]
                    )
                else:
                    raise ValueError(f"unsupported test codec direction: {direction}")
                actual = codec_direction.step(slots, frames)
                actual_rows = actual.float().flatten(1)
                expected_rows = expected.float().flatten(1)
                assert torch.isfinite(actual_rows).all()
                assert torch.isfinite(expected_rows).all()
                if require_exact:
                    assert torch.equal(actual, expected)
                elif direction == "encode":
                    difference = (actual_rows - expected_rows).norm(dim=1)
                    reference_norm = expected_rows.norm(dim=1)
                    assert torch.all(reference_norm > 0)
                    assert torch.all(difference / reference_norm <= 0.05)
                elif direction == "decode":
                    reference_peak = expected_rows.abs().amax(dim=1)
                    assert torch.all(reference_peak > 0)
                    difference = (actual_rows - expected_rows).abs()
                    rmse = difference.square().mean(dim=1).sqrt()
                    reference_rms = expected_rows.square().mean(dim=1).sqrt()
                    assert torch.all(
                        rmse
                        <= torch.maximum(
                            rmse.new_full((), 1 / 32767), 0.05 * reference_rms
                        )
                    )
                    assert torch.all(
                        difference.amax(dim=1)
                        <= torch.maximum(
                            rmse.new_full((), 2 / 32767), 0.10 * reference_peak
                        )
                    )
                else:
                    raise ValueError(f"unsupported test codec direction: {direction}")
                return actual

            first_output = compare_batch([2, 0, 1], make_frames(3))
            first_snapshot = first_output.clone()
            assert torch.count_nonzero(codec_direction.canonical_state) > 0

            inactive_state = codec_direction.canonical_state[[1, 2]].clone()
            compare_batch([0], make_frames(1))
            assert torch.equal(codec_direction.canonical_state[[1, 2]], inactive_state)

            compare_batch([1, 2, 0], make_frames(3))
            compare_batch([0, 2, 1], make_frames(3))
            assert torch.equal(first_output, first_snapshot)

            codec_direction.reset(2)
            serial_streams[2].reset()
            compare_batch([2], make_frames(1), require_exact=True)
