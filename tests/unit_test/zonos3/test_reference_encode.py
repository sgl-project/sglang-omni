# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

from sglang_omni.models.zonos3 import stages
from sglang_omni.models.zonos3.components import codec_encoder
from sglang_omni.models.zonos3.components.codec import CODEBOOK_COUNT, SAMPLE_RATE_HZ
from sglang_omni.models.zonos3.components.codec_encoder import (
    LANE_FRAMES,
    TEACHER_LANE_SAMPLES,
    ReferenceLane,
    Zonos3CodecEncoder,
    lane_bucket_frames,
)
from sglang_omni.models.zonos3.components.semantic_features import (
    W2vBertSemanticFeatures,
)
from sglang_omni.models.zonos3.config import Zonos3PreprocessingFactoryArgs
from sglang_omni.models.zonos3.prompt import (
    PendingReferenceEncode,
    ReferenceAudio,
    Zonos3ReferenceCodeHook,
)
from tests.unit_test.fixtures.accelerator import require_cuda

MAX_ENCODE_BATCH = 4
FRAME_COUNT = 3
WAIT_SECONDS = 30
# Placing the padding cutoff by the batch's longest lane moves the random teacher's features by up to 9e-3.
FEATURE_TOLERANCE = 1e-3


def build_lanes(
    sample_count: int, lane_count: int = 1, value: float = 0.0
) -> list[ReferenceLane]:
    return [
        ReferenceLane(
            internal_waveform=torch.full((1, sample_count), value),
            teacher_waveform=torch.zeros(1, 1),
            source_frame=0,
            output_start_frame=0,
            output_end_frame=FRAME_COUNT,
        )
        for _ in range(lane_count)
    ]


def test_a_batch_takes_the_oldest_reference_and_its_nearest_lengths() -> None:
    encoder = Mock(spec=Zonos3CodecEncoder, max_encode_batch=MAX_ENCODE_BATCH)
    hook = Zonos3ReferenceCodeHook(encoder)
    # The two-lane reference is nearest in length but does not fit once two rows are taken.
    pending = {
        name: PendingReferenceEncode(
            lanes=build_lanes(sample_count, lane_count), lane_stream=Mock()
        )
        for name, sample_count, lane_count in [
            ("oldest", 50, 2),
            ("far", 90, 1),
            ("near", 54, 1),
            ("two lanes", 55, 2),
            ("nearer", 47, 1),
        ]
    }
    hook.pending_encodes = deque(pending.values())
    assert hook.next_batch() == [
        pending["oldest"],
        pending["nearer"],
        pending["near"],
    ]
    assert list(hook.pending_encodes) == [pending["far"], pending["two lanes"]]
    assert hook.next_batch() == [pending["far"], pending["two lanes"]]
    assert not hook.pending_encodes


@pytest.mark.accelerator
@pytest.mark.parametrize("second_batch_fails", [False, True])
def test_references_that_wait_for_an_encode_share_the_next_one(
    second_batch_fails: bool,
) -> None:
    require_cuda()
    batch_values: list[list[float]] = []
    is_first_encoding = threading.Event()
    can_finish_first = threading.Event()

    def encode_lane_batch(lanes: list[ReferenceLane]) -> torch.Tensor:
        values = [lane.internal_waveform[0, 0].item() for lane in lanes]
        batch_values.append(values)
        if len(batch_values) == 1:
            is_first_encoding.set()
            assert can_finish_first.wait(WAIT_SECONDS)
        elif second_batch_fails:
            raise ValueError("no memory")
        else:
            pass
        return torch.tensor(values, device="cuda")[:, None, None].expand(
            -1, CODEBOOK_COUNT, FRAME_COUNT
        )

    encoder = Mock(spec=Zonos3CodecEncoder, max_encode_batch=MAX_ENCODE_BATCH)
    encoder.input_conv = SimpleNamespace(weight=torch.empty(0, device="cuda"))
    encoder.encode_lane_batch = encode_lane_batch
    hook = Zonos3ReferenceCodeHook(encoder)
    hook.reference_lanes = lambda reference, _device: build_lanes(
        8, value=reference.samples[0].item()
    )
    references = [
        ReferenceAudio(torch.full((8,), float(value)), 44100, 8) for value in range(4)
    ]
    with ThreadPoolExecutor(len(references)) as executor:
        futures = [executor.submit(hook.encode_one, references[0])]
        try:
            assert is_first_encoding.wait(WAIT_SECONDS)
            futures += [
                executor.submit(hook.encode_one, reference)
                for reference in references[1:]
            ]
            deadline = time.monotonic() + WAIT_SECONDS
            while len(hook.pending_encodes) < 3 and time.monotonic() < deadline:
                time.sleep(0.001)
        finally:
            can_finish_first.set()
        errors = [future.exception(WAIT_SECONDS) for future in futures]
    assert [sorted(values) for values in batch_values] == [[0.0], [1.0, 2.0, 3.0]]
    encoded_count = 1 if second_batch_fails else len(references)
    for value, future in enumerate(futures[:encoded_count]):
        codes = future.result()
        assert codes.device.type == "cpu"
        assert codes.tolist() == [[float(value)] * FRAME_COUNT] * CODEBOOK_COUNT
    assert all(
        isinstance(error, RuntimeError) and isinstance(error.__cause__, ValueError)
        for error in errors[encoded_count:]
    )
    assert not hook.pending_encodes and not hook.is_encoding


def test_a_batch_limit_between_powers_of_two_admits_no_more_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_backend = Mock()
    graph_backend.capture.side_effect = lambda **_options: contextlib.nullcontext(
        Mock()
    )
    monkeypatch.setattr(
        codec_encoder,
        "current_platform",
        Mock(get_device_graph_backend=Mock(return_value=graph_backend)),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device: MagicMock())
    encoder = Mock(spec=Zonos3CodecEncoder, max_encode_batch=1, encode_graphs={})
    encoder.input_conv = SimpleNamespace(weight=torch.empty(0))
    Zonos3CodecEncoder.capture_encode_graphs(encoder, 3)
    assert {row_count for row_count, _ in encoder.encode_graphs} == {1, 2, 4}

    hook = Zonos3ReferenceCodeHook(encoder)
    pending = [
        PendingReferenceEncode(lanes=build_lanes(8), lane_stream=Mock())
        for _ in range(4)
    ]
    hook.pending_encodes = deque(pending)
    assert hook.next_batch() == pending[:3]


@pytest.fixture(scope="module")
def semantic_features(
    tmp_path_factory: pytest.TempPathFactory,
) -> W2vBertSemanticFeatures:
    """The teacher's feature extraction around a small random model."""
    teacher_directory = tmp_path_factory.mktemp("teacher")
    torch.manual_seed(0)
    Wav2Vec2BertModel(
        Wav2Vec2BertConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
        )
    ).save_pretrained(teacher_directory)
    return W2vBertSemanticFeatures(teacher_directory, SAMPLE_RATE_HZ)


def padded_noise(frame_counts: tuple[int, ...]) -> torch.Tensor:
    """(B, TEACHER_LANE_SAMPLES) lanes: noise for each row's frame count, then silence."""
    waveforms = torch.zeros(len(frame_counts), TEACHER_LANE_SAMPLES)
    for waveform, frame_count in zip(waveforms, frame_counts):
        sample_count = frame_count * TEACHER_LANE_SAMPLES // LANE_FRAMES
        waveform[:sample_count] = 0.1 * torch.randn(
            sample_count, generator=torch.Generator().manual_seed(frame_count)
        )
    return waveforms


@pytest.mark.parametrize("frame_counts", [(45, 150), (36, 36)])
def test_a_lane_has_the_features_it_has_alone(
    semantic_features: W2vBertSemanticFeatures, frame_counts: tuple[int, int]
) -> None:
    features = semantic_features.cpu()
    together, alone = (
        features(
            padded_noise(counts),
            LANE_FRAMES,
            lane_bucket_frames(max(counts), len(counts)),
            torch.tensor(counts),
        )[0, :, : frame_counts[0]]
        for counts in (frame_counts, frame_counts[:1])
    )
    torch.testing.assert_close(together, alone, rtol=0, atol=FEATURE_TOLERANCE)


@pytest.mark.accelerator
def test_cuda_teacher_places_each_rows_own_padding(
    semantic_features: W2vBertSemanticFeatures,
) -> None:
    require_cuda()
    features = semantic_features.cuda()
    in_order, swapped = (
        features(
            padded_noise(counts).cuda(),
            LANE_FRAMES,
            lane_bucket_frames(max(counts), len(counts)),
            torch.tensor(counts, device="cuda"),
        )
        for counts in ((45, 150), (150, 45))
    )
    torch.testing.assert_close(
        in_order, swapped.flip(0), rtol=0, atol=FEATURE_TOLERANCE
    )


@pytest.mark.accelerator
def test_a_cuda_lane_beside_a_longer_one_has_the_features_it_has_alone(
    semantic_features: W2vBertSemanticFeatures,
) -> None:
    require_cuda()
    features = semantic_features.cuda()
    movements = []
    for frame_count in range(41, 49):
        together, alone = (
            features(
                padded_noise(counts).cuda(),
                LANE_FRAMES,
                lane_bucket_frames(max(counts), len(counts)),
                torch.tensor(counts, device="cuda"),
            )[-1, :, :frame_count]
            for counts in ((150, frame_count), (frame_count,))
        )
        movements.append((together - alone).abs().max().item())
    # note (XXXXRT666): The batch shape also changes bfloat16 roundings. Over 48 noise lanes of 45 frames on one H100 they moved a quarter of the lanes, by up to 1.3e-2, and the rest by less than 1e-4. Attending past a row's own frames moved every lane by at least 1.5e-2, and placing its padding by the longest row by at least 6.7e-3, so the lane that moves least tells them apart.
    assert min(movements) < FEATURE_TOLERANCE


@pytest.mark.parametrize(
    ("is_cuda", "max_encode_batch", "worker_count"),
    [(True, 4, 8), (True, 1, 4), (False, 4, 4)],
)
def test_unset_workers_double_the_batch_only_where_references_batch(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    max_encode_batch: int,
    worker_count: int,
) -> None:
    encoder = Mock(spec=Zonos3CodecEncoder)
    encoder.input_conv = SimpleNamespace(weight=Mock(is_cuda=is_cuda))
    monkeypatch.setattr(
        Zonos3CodecEncoder, "from_model_directory", lambda *_arguments: encoder
    )
    params = {
        "model": {"text_tokenizer_spec": {"path": "", "offset": 0, "bos": 0, "eos": 0}}
    }
    for name, value in {
        "serving_checkpoint": "",
        "language_model_directory": "",
        "load_params": params,
        "zonos3_config_from_params": Mock(chat_format=None),
        "codec_registry_entry": Mock(),
        "Zonos3SpeechPreprocessor": Mock(),
    }.items():
        monkeypatch.setattr(stages, name, Mock(return_value=value))
    monkeypatch.setattr(stages, "Tokenizer", Mock())
    # The launcher leaves unset arguments out.
    factory_args = Zonos3PreprocessingFactoryArgs(
        max_encode_batch=max_encode_batch
    ).model_dump(exclude_none=True)
    scheduler = stages.create_preprocessing_executor(
        "", device="cpu", max_new_tokens=1, **factory_args
    )
    assert scheduler.max_concurrency == worker_count
