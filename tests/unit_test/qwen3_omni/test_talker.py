# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import sglang.srt.managers.schedule_batch as schedule_batch_module
import torch
from sglang.srt.managers.decode_rows import DecodeRows
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.penalties import apply_scaling_penalties
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import DynamicGradMode
from torch import nn
from torch._dynamo.utils import counters
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

import sglang_omni.models.qwen3_omni.components.talker as talker_module
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner
from sglang_omni.models.qwen3_omni.components.talker import (
    CODE_PREDICTOR_TOP_K,
    CODE_PREDICTOR_TOP_P,
    Qwen3OmniTalker,
    bind_default_weight_loaders,
    sample_codebook_tokens,
)
from sglang_omni.models.qwen3_omni.components.talker_input import build_assistant_part
from sglang_omni.models.qwen3_omni.components.talker_prefill import TalkerPrefillBuilder
from sglang_omni.models.qwen3_omni.config import TALKER_START_MIN_CHUNKS
from sglang_omni.models.qwen3_omni.payload_types import NO_SPEECH
from sglang_omni.models.qwen3_omni.request_builders import (
    build_sglang_talker_request,
    make_talker_scheduler_adapters,
)
from sglang_omni.models.qwen3_omni.talker_model_runner import QwenTalkerModelRunner
from sglang_omni.models.qwen3_omni.talker_scheduler import (
    QwenTalkerScheduler,
    configure_talker_server_args,
)
from sglang_omni.models.qwen3_omni.talker_session import QwenTalkerSessionAdapter
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pending_text_queue import (
    PendingTextTensorQueue,
    coerce_pending_text_queue,
)
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from tests.unit_test.fixtures.qwen_fakes import FakeQwenTokenizer, RecordingOutbox
from tests.unit_test.fixtures.qwen_predictor import (
    build_real_step_predictor_graph_talker,
)


def make_sched_req(**data_kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(
        data=SimpleNamespace(session_embedding_spans=[], **data_kwargs)
    )


def prefill_runner() -> QwenTalkerModelRunner:
    """Runner stub for prefill paths, which read the model's activation dtype."""
    runner = object.__new__(QwenTalkerModelRunner)
    runner.model = SimpleNamespace(activation_dtype=torch.float32)
    return runner


def prefill_forward_batch(
    num_tokens: int, *, input_embeds: torch.Tensor | None = None
) -> SimpleNamespace:
    """ForwardBatch fields the sidecar attach reads."""
    return SimpleNamespace(
        input_embeds=input_embeds,
        replace_embeds=None,
        input_ids=torch.zeros(num_tokens, dtype=torch.long),
    )


def prefill_sidecar(
    runner: QwenTalkerModelRunner,
    forward_batch: SimpleNamespace,
    requests: list[SimpleNamespace],
):
    forward_batch.extend_prefix_lens_cpu = [
        request.data.req.prefix_len for request in requests
    ]
    forward_batch.extend_seq_lens_cpu = [
        request.data.req.extend_len for request in requests
    ]
    runner.before_prefill(forward_batch, schedule_batch=None, requests=requests)
    return get_omni_prefill_inputs(forward_batch)


def take_decode_input(sched_req: SimpleNamespace) -> torch.Tensor | None:
    return QwenTalkerModelRunner.take_next_decode_input_embed(
        sched_req=sched_req,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_configure_talker_server_args_writes_through_the_mutation_guard() -> None:
    """A materialized ServerArgs rejects bare attribute writes, so the talker
    configuration must go through the audited override path.
    """
    server_args_mod = pytest.importorskip("sglang.srt.server_args")
    from sglang.srt.arg_groups.overrides import resolution_result

    server_args = server_args_mod.ServerArgs(model_path="dummy")
    server_args.resolve_once()

    want_cuda_graph = configure_talker_server_args(
        server_args,
        feedback_enabled=True,
    )

    assert want_cuda_graph is True
    assert resolution_result(server_args, "disable_overlap_schedule") is True
    assert resolution_result(server_args, "disable_cuda_graph") is False
    assert resolution_result(server_args, "disable_radix_cache") is True
    assert resolution_result(server_args, "chunked_prefill_size") == 0
    assert server_args.disable_radix_cache is False
    audited_overrides = {}
    for (
        source,
        fields,
    ) in server_args._resolved_overrides:  # noqa: leading-underscore  # upstream name
        if source == "qwen3_omni.talker":
            audited_overrides.update(fields)
    assert audited_overrides == {
        "disable_radix_cache": True,
        "chunked_prefill_size": 0,
        "disable_overlap_schedule": True,
    }


def test_qwen_talker_decode_input_consumes_feedback_and_text_or_pad() -> None:
    """Preserves FIFO consumption for ordinary text and final pad fallback."""
    text_req = make_sched_req(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque([torch.tensor([20.0, 20.0])]),
        tts_pad_embed=torch.tensor([7.0, 8.0]),
        thinker_chunks_done=False,
    )

    assert torch.equal(
        take_decode_input(text_req),
        torch.tensor([21.0, 22.0]),
    )
    assert len(text_req.data.pending_feedback_queue) == 0
    assert len(text_req.data.pending_text_queue) == 0

    pad_req = make_sched_req(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque(),
        tts_pad_embed=torch.tensor([7.0, 8.0]),
        thinker_chunks_done=True,
    )
    assert torch.equal(take_decode_input(pad_req), torch.tensor([8.0, 10.0]))
    assert len(pad_req.data.pending_feedback_queue) == 0
    assert len(pad_req.data.pending_text_queue) == 0


def test_qwen_talker_decode_input_consumes_device_text_queue() -> None:
    """Preserves FIFO decode semantics for tensor-backed future text rows."""
    text_req = make_sched_req(
        pending_feedback_queue=deque(
            [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        ),
        pending_text_queue=PendingTextTensorQueue.from_tensor(
            torch.tensor([[20.0, 20.0], [30.0, 30.0]])
        ),
        tts_pad_embed=torch.tensor([7.0, 8.0]),
        thinker_chunks_done=False,
    )

    assert torch.equal(take_decode_input(text_req), torch.tensor([21.0, 22.0]))
    assert len(text_req.data.pending_text_queue) == 1
    assert torch.equal(take_decode_input(text_req), torch.tensor([33.0, 34.0]))
    assert len(text_req.data.pending_text_queue) == 0


def test_qwen_talker_decode_input_rejects_implicit_row_transfer() -> None:
    """Keeps decode hot path free of implicit dtype/device conversions."""
    sched_req = make_sched_req(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque([torch.tensor([20.0, 20.0], dtype=torch.float64)]),
        tts_pad_embed=torch.tensor([7.0, 8.0]),
        thinker_chunks_done=False,
    )

    with pytest.raises(RuntimeError, match="must already match"):
        take_decode_input(sched_req)


def test_qwen_talker_decode_input_preserves_feedback_until_text_arrives() -> None:
    """Preserves queued feedback when neither text nor final pad is ready."""
    sched_req = make_sched_req(
        pending_feedback_queue=deque(
            [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        ),
        pending_text_queue=deque(),
        tts_pad_embed=torch.tensor([7.0, 8.0]),
        thinker_chunks_done=False,
    )

    assert take_decode_input(sched_req) is None
    assert len(sched_req.data.pending_feedback_queue) == 2

    sched_req.data.pending_text_queue.append(torch.tensor([20.0, 20.0]))
    assert torch.equal(take_decode_input(sched_req), torch.tensor([21.0, 22.0]))
    assert len(sched_req.data.pending_feedback_queue) == 1
    assert torch.equal(
        sched_req.data.pending_feedback_queue[0],
        torch.tensor([3.0, 4.0]),
    )


def test_qwen_talker_decode_readiness_requires_feedback_and_text_or_pad() -> None:
    """Preserves decode gating across no-text, text-ready, and pad-ready states."""
    no_text = SimpleNamespace(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque(),
        thinker_chunks_done=False,
        tts_pad_embed=torch.tensor([7.0, 8.0]),
    )
    with_text = SimpleNamespace(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque([torch.tensor([20.0, 20.0])]),
        thinker_chunks_done=False,
        tts_pad_embed=torch.tensor([7.0, 8.0]),
    )
    with_pad = SimpleNamespace(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque(),
        thinker_chunks_done=True,
        tts_pad_embed=torch.tensor([7.0, 8.0]),
    )

    assert not QwenTalkerModelRunner.data_has_next_decode_input(no_text)
    assert QwenTalkerModelRunner.data_has_next_decode_input(with_text)
    assert QwenTalkerModelRunner.data_has_next_decode_input(with_pad)


def test_qwen_talker_decode_inputs_read_the_request_data_as_built() -> None:
    """The decode input helpers read the request data fields as the builders
    leave them: empty queues, the pad fallback, and the history the scheduler
    clears at finish."""
    data = SGLangARRequestData()

    assert not QwenTalkerModelRunner.data_has_next_decode_input(data)
    assert QwenTalkerModelRunner.peek_next_decode_inputs(data) is None

    data.pending_feedback_queue.append(torch.tensor([1.0, 2.0]))
    data.tts_pad_embed = torch.tensor([7.0, 8.0])
    assert QwenTalkerModelRunner.data_has_next_decode_input(data)
    feedback, text = QwenTalkerModelRunner.peek_next_decode_inputs(data)
    assert torch.equal(feedback, torch.tensor([1.0, 2.0]))
    assert text is data.tts_pad_embed

    QwenTalkerModelRunner.pop_next_decode_inputs(data)
    assert len(data.pending_feedback_queue) == 0
    assert QwenTalkerModelRunner.peek_next_decode_inputs(data) is None

    QwenTalkerModelRunner.append_decode_input_history(data, feedback)
    assert len(data.decode_input_embeds) == 1
    data.decode_input_embeds = None
    assert QwenTalkerModelRunner.decode_input_history(data) == []
    assert data.decode_input_embeds == []


def test_qwen_talker_assistant_part_handles_short_prefix() -> None:
    """Preserves the 9-row assistant layout before a fourth text token exists."""
    assistant_embed = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=torch.float32,
    )

    def zero_codec_embed(token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((token_ids.shape[0], 2), dtype=torch.float32)

    result = build_assistant_part(
        assistant_embed=assistant_embed,
        text_projection=lambda tensor: tensor,
        codec_embed_fn=zero_codec_embed,
        tts_bos_embed=torch.tensor([[10.0, 11.0]], dtype=torch.float32),
        tts_eos_embed=torch.tensor([[12.0, 13.0]], dtype=torch.float32),
        tts_pad_embed=torch.tensor([[7.0, 8.0]], dtype=torch.float32),
        speaker_id=1,
        codec_nothink_id=2,
        codec_think_bos_id=3,
        codec_think_eos_id=4,
        codec_pad_id=5,
        codec_bos_id=6,
        tts_pad_token_id=99,
    )

    assert result["input_embeds"].shape == (9, 2)
    assert result["input_ids"].tolist() == [99] * 9
    assert torch.equal(result["input_embeds"][:3], assistant_embed)
    assert torch.equal(
        result["input_embeds"][3:7],
        torch.tensor(
            [[7.0, 8.0], [7.0, 8.0], [7.0, 8.0], [7.0, 8.0]],
            dtype=torch.float32,
        ),
    )
    assert torch.equal(result["input_embeds"][7], torch.tensor([10.0, 11.0]))
    assert torch.equal(result["input_embeds"][8], torch.zeros(2, dtype=torch.float32))
    assert torch.equal(
        result["future_text_rows"],
        torch.tensor([[12.0, 13.0]], dtype=torch.float32),
    )


def test_qwen_talker_prefill_keeps_future_rows_device_backed() -> None:
    """Avoids splitting future text rows into per-row CPU tensors."""
    builder = object.__new__(TalkerPrefillBuilder)
    rows = torch.empty((2, 3), device="meta")

    queue = builder.tensor_rows_to_queue(rows)

    assert isinstance(queue, PendingTextTensorQueue)
    assert len(queue) == 2
    assert queue[0].device.type == "meta"


def test_pending_text_queue_rejects_invalid_shapes() -> None:
    """Keeps queue shape validation explicit."""
    queue = PendingTextTensorQueue()

    with pytest.raises(ValueError, match="1D row tensor or a 2D row batch"):
        queue.append_rows(torch.zeros((1, 2, 3)))
    with pytest.raises(ValueError, match="non-empty hidden dimension"):
        queue.append_rows(torch.zeros((1, 0)))

    queue = PendingTextTensorQueue.from_tensor(torch.zeros((2, 3)))
    with pytest.raises(ValueError, match="hidden dimension must match"):
        queue.append_rows(torch.zeros((1, 4)))
    assert len(queue) == 2


def test_pending_text_queue_rejects_non_tensor_input() -> None:
    """Keeps conversion failures explicit instead of skipping invalid rows."""
    with pytest.raises(TypeError, match="pending text rows must be tensors"):
        PendingTextTensorQueue.from_tensor(None)

    with pytest.raises(TypeError, match="pending text rows must be tensors"):
        coerce_pending_text_queue([torch.tensor([1.0]), object()])
    with pytest.raises(TypeError, match="pending text queue must be None"):
        coerce_pending_text_queue(object())


def test_pending_text_queue_rejects_non_integer_indices() -> None:
    queue = PendingTextTensorQueue.from_tensor(torch.tensor([[1.0], [2.0]]))

    for idx in (slice(None), torch.tensor(0)):
        with pytest.raises(
            TypeError, match="PendingTextTensorQueue indices must be integers"
        ):
            queue.__getitem__(idx)


def test_coerce_pending_text_queue_copies_cursor_state() -> None:
    """Avoids sharing mutable FIFO cursor state across request data objects."""
    queue = PendingTextTensorQueue.from_tensor(torch.tensor([[1.0], [2.0]]))
    queue.append_rows(torch.tensor([[3.0], [4.0]]))

    copied = coerce_pending_text_queue(queue)
    copied.popleft()
    copied.popleft()

    assert copied is not queue
    assert [row.item() for row in copied] == [3.0, 4.0]
    assert [row.item() for row in queue] == [1.0, 2.0, 3.0, 4.0]


def test_pending_text_queue_preserves_fifo_across_chunks() -> None:
    queue = PendingTextTensorQueue.from_tensor(torch.tensor([[1.0], [2.0]]))
    queue.append_rows(torch.tensor([[3.0], [4.0]]))
    queue.append(torch.tensor([5.0]))

    assert len(queue) == 5
    assert queue[0].item() == 1.0
    assert queue[3].item() == 4.0
    assert queue[-1].item() == 5.0
    assert [queue.popleft().item() for _ in range(5)] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]
    assert not queue


def test_pending_text_queue_appends_without_cat_after_partial_consumption(
    monkeypatch,
) -> None:
    queue = PendingTextTensorQueue.from_tensor(
        torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
    )

    assert queue.popleft().item() == 1.0

    def fail_cat(*args, **kwargs):
        del args, kwargs
        pytest.fail("pending-text queue append must not invoke torch.cat")

    monkeypatch.setattr(torch, "cat", fail_cat)
    queue.append_rows(torch.tensor([[4.0], [5.0]], dtype=torch.float64))
    queue.append(torch.tensor([6.0]))

    assert [row.item() for row in queue] == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert all(row.dtype == torch.float32 for row in queue)


def test_pending_text_queue_appends_after_exhausted_cursor() -> None:
    queue = PendingTextTensorQueue(rows=torch.tensor([[1.0], [2.0]]), cursor=2)

    assert len(queue) == 0
    queue.append(torch.tensor([3.0]))

    assert len(queue) == 1
    assert queue.cursor == 0
    assert queue[0].item() == 3.0


def test_pending_text_queue_runtime_append_reuses_request_queue() -> None:
    builder = object.__new__(TalkerPrefillBuilder)
    builder.im_end_token_id = 99
    builder.project_assistant_chunk = lambda chunk: torch.tensor([3.0])
    queue = PendingTextTensorQueue.from_tensor(torch.tensor([[1.0], [2.0]]))
    req_data = SimpleNamespace(
        thinker_chunks_done=False,
        pending_text_queue=queue,
        tts_eos_embed=torch.tensor([4.0]),
    )

    builder.append_text_chunk(req_data, SimpleNamespace(metadata={}))
    assert req_data.pending_text_queue is queue

    builder.mark_thinker_done(req_data)
    assert req_data.pending_text_queue is queue
    assert [row.item() for row in queue] == [1.0, 2.0, 3.0, 4.0]


def test_qwen_talker_prefill_appends_text_chunks_to_tensor_queue() -> None:
    """Preserves incremental text appends without switching back to deque."""
    builder = object.__new__(TalkerPrefillBuilder)
    builder.im_end_token_id = 99

    def project_assistant_chunk(chunk: SimpleNamespace) -> torch.Tensor:
        del chunk
        return torch.tensor([11.0, 12.0])

    builder.project_assistant_chunk = project_assistant_chunk
    req_data = SimpleNamespace(
        thinker_chunks_done=False,
        pending_text_queue=None,
    )
    chunk = SimpleNamespace(data=None, metadata={})

    builder.append_text_chunk(req_data, chunk)

    assert isinstance(req_data.pending_text_queue, PendingTextTensorQueue)
    assert torch.equal(req_data.pending_text_queue[0], torch.tensor([11.0, 12.0]))


def test_qwen_talker_projects_each_assistant_token_id_once() -> None:
    builder = object.__new__(TalkerPrefillBuilder)
    builder.im_end_token_id = 99
    builder.device = torch.device("cpu")
    builder.dtype = torch.float32
    builder.projected_text_cache = {}
    projected_rows: list[torch.Tensor] = []

    def text_projection(rows: torch.Tensor) -> torch.Tensor:
        projected_rows.append(rows)
        return rows * 2.0 + 1.0

    builder.model = SimpleNamespace(text_projection=text_projection)
    builder.load_prompt_token_embeddings = lambda token_ids: torch.stack(
        [torch.full((2,), float(token_id)) for token_id in token_ids.tolist()]
    )
    first_request = SimpleNamespace(thinker_chunks_done=False, pending_text_queue=None)
    second_request = SimpleNamespace(thinker_chunks_done=False, pending_text_queue=None)

    for token_id in (11, 12):
        builder.append_text_chunk(
            first_request, SimpleNamespace(data=None, metadata={"token_id": token_id})
        )
    for token_id in (12, 11):
        builder.append_text_chunk(
            second_request, SimpleNamespace(data=None, metadata={"token_id": token_id})
        )
    builder.append_text_chunk(
        second_request, SimpleNamespace(data=torch.tensor([5.0, 6.0]), metadata={})
    )

    assert torch.equal(
        torch.stack(list(first_request.pending_text_queue)),
        torch.tensor([[23.0, 23.0], [25.0, 25.0]]),
    )
    assert torch.equal(
        torch.stack(list(second_request.pending_text_queue)),
        torch.tensor([[25.0, 25.0], [23.0, 23.0], [11.0, 13.0]]),
    )
    assert len(projected_rows) == 3


def test_qwen_code_predictor_keeps_4d_logits_token_shape() -> None:
    """Preserves 4D code-predictor logits as a two-dimensional token tensor."""
    logits = torch.tensor(
        [
            [[[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]],
        ],
        dtype=torch.float32,
    )

    sampled = Qwen3OmniTalker.sample_code_predictor_token(logits)

    assert sampled.shape == (1, 2)
    assert sampled.tolist() == [[2, 0]]


def test_code_predictor_forward_runs_without_grad_tracking() -> None:
    grad_enabled = []
    source = torch.ones(1, requires_grad=True)

    class FakeTalker:
        def code_predictor_forward_incremental(self, **_kwargs):
            grad_enabled.append(torch.is_grad_enabled())
            return torch.zeros(1, dtype=torch.long), source * 2

    with torch.enable_grad():
        result_codes, summed_embeddings = Qwen3OmniTalker.code_predictor_forward(
            FakeTalker(), torch.zeros(1), torch.zeros(1)
        )

    assert grad_enabled == [False]
    assert result_codes.requires_grad is False
    assert summed_embeddings.requires_grad is False
    assert result_codes.grad_fn is None
    assert summed_embeddings.grad_fn is None


class FakePredictorLmHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 16, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        return self.proj(hidden_states), None


def build_fake_predictor_graph_talker(device: torch.device) -> Qwen3OmniTalker:
    torch.manual_seed(0)
    talker = object.__new__(Qwen3OmniTalker)
    talker.training = False
    talker.config = SimpleNamespace(num_code_groups=4)
    talker.predictor_input_buffer = torch.zeros(4, 5, 8, device=device)
    talker.output_codes = torch.zeros(4, 4, dtype=torch.long, device=device)
    talker.output_embeds = torch.zeros(4, 8, device=device)
    talker.predictor_decode_graphs = {}
    talker.predictor_decode_graph_disabled = set()
    talker.predictor_decode_graph_batch_sizes = (1, 2, 4)
    talker.predictor_fused_layers = None
    talker.predictor_temperatures = torch.ones(4, dtype=torch.float32, device=device)
    talker.predictor_top_ks = torch.ones(4, dtype=torch.long, device=device)
    talker.predictor_top_ps = torch.ones(4, dtype=torch.float32, device=device)
    talker.predictor_seeds = torch.zeros(4, dtype=torch.long, device=device)
    talker.predictor_step_positions = torch.zeros(4, dtype=torch.long, device=device)
    talker.predictor_layer_offsets = torch.arange(3, dtype=torch.long, device=device)
    talker.predictor_has_sampled_rows = False
    layer0_embedding = nn.Embedding(16, 8).to(device)
    talker.get_input_embeddings = lambda: layer0_embedding
    talker.code_predictor = SimpleNamespace(
        model=SimpleNamespace(
            codec_embedding=nn.ModuleList(
                [nn.Embedding(16, 8).to(device) for _ in range(3)]
            )
        ),
        lm_head=nn.ModuleList([FakePredictorLmHead().to(device) for _ in range(3)]),
    )

    def fake_forward_tokens(
        *,
        token_embeds: torch.Tensor,
        batch_size: int,
        cache_len: int,
    ) -> torch.Tensor:
        return token_embeds[:batch_size] + float(cache_len + 1)

    talker.predictor_forward_tokens = fake_forward_tokens
    return talker


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Qwen3-Omni predictor graph requires CUDA"
)
def test_qwen_predictor_decode_graph_uses_configured_batch_buckets(
    monkeypatch: pytest.MonkeyPatch,
):
    """Live exact batch sizes should reuse bounded predictor graph buckets."""

    class RecordingPredictorDecodeGraph:
        def __init__(
            self,
            model: Qwen3OmniTalker,
            batch_size: int,
            code_dtype: torch.dtype,
        ) -> None:
            self.batch_size = batch_size
            self.code_dtype = code_dtype
            self.hidden_size = model.predictor_input_buffer.shape[-1]
            self.dtype = model.predictor_input_buffer.dtype

        def replay(
            self,
            layer0_codes: torch.Tensor,
            talker_hidden: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            live_batch_size = layer0_codes.shape[0]
            assert live_batch_size <= self.batch_size
            assert talker_hidden.shape[0] == live_batch_size
            return (
                torch.zeros(
                    live_batch_size,
                    4,
                    1,
                    dtype=torch.long,
                    device=layer0_codes.device,
                ),
                torch.zeros(
                    live_batch_size,
                    1,
                    self.hidden_size,
                    dtype=self.dtype,
                    device=talker_hidden.device,
                ),
            )

    monkeypatch.setattr(
        talker_module,
        "PredictorDecodeGraph",
        RecordingPredictorDecodeGraph,
    )

    device = torch.device("cuda")
    talker = build_fake_predictor_graph_talker(device)
    layer0_codes = torch.tensor([[1], [7], [3]], dtype=torch.int, device=device)
    talker_hidden = torch.randn(3, 1, 8, device=device)

    result_codes, result_embeds = talker.code_predictor_forward(
        layer0_codes,
        talker_hidden,
    )

    assert result_codes.shape == (3, 4, 1)
    assert result_embeds.shape == (3, 1, 8)
    assert (4, torch.int) in talker.predictor_decode_graphs
    assert (3, torch.int) not in talker.predictor_decode_graphs


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Qwen3-Omni predictor graph requires CUDA"
)
def test_qwen_predictor_decode_graph_matches_eager():
    """Default graph replay matches eager predictor outputs for single-token decode."""
    device = torch.device("cuda")
    talker = build_fake_predictor_graph_talker(device)
    layer0_codes = torch.tensor([[1], [7]], dtype=torch.int, device=device)
    talker_hidden = torch.randn(2, 1, 8, device=device)

    # Note (zijiecode): SGLang runs the predictor from inference mode, so capture
    # and replay are exercised in that mode here as well.
    with torch.inference_mode():
        talker.code_predictor_forward(layer0_codes, talker_hidden)
        torch.cuda.synchronize()

    with torch.no_grad():
        eager_codes, eager_embeds = talker.code_predictor_forward_incremental_eager(
            layer0_codes,
            talker_hidden,
        )
        eager_codes = eager_codes.clone()
        eager_embeds = eager_embeds.clone()

        graph_codes, graph_embeds = talker.code_predictor_forward(
            layer0_codes,
            talker_hidden,
        )
        torch.cuda.synchronize()

    assert (2, torch.int) in talker.predictor_decode_graphs
    torch.testing.assert_close(graph_codes, eager_codes)
    torch.testing.assert_close(graph_embeds, eager_embeds)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Qwen3-Omni predictor graph requires CUDA"
)
def test_qwen_predictor_decode_graph_covers_real_incremental_step(
    monkeypatch: pytest.MonkeyPatch,
):
    """Graph replay should exercise the real predictor step and KV cache path."""
    monkeypatch.setattr(
        talker_module,
        "apply_qk_norm",
        lambda q, k, **_: (q, k),
    )

    device = torch.device("cuda")
    talker = build_real_step_predictor_graph_talker(device)
    layer0_codes = torch.tensor([[1], [7]], dtype=torch.int, device=device)
    talker_hidden = torch.randn(2, 1, 8, device=device)

    with torch.no_grad():
        eager_codes, eager_embeds = talker.code_predictor_forward_incremental_eager(
            layer0_codes,
            talker_hidden,
        )
        eager_codes = eager_codes.clone()
        eager_embeds = eager_embeds.clone()

        graph_codes, graph_embeds = talker.code_predictor_forward(
            layer0_codes,
            talker_hidden,
        )
        torch.cuda.synchronize()

    assert (2, torch.int) in talker.predictor_decode_graphs
    torch.testing.assert_close(graph_codes, eager_codes)
    torch.testing.assert_close(graph_embeds, eager_embeds)


def test_qwen_predictor_opening_pair_matches_two_single_token_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The causal pair pass leaves the same second-token hidden and cache as two steps."""
    monkeypatch.setattr(talker_module, "apply_qk_norm", lambda q, k, **_: (q, k))
    device = torch.device("cpu")
    torch.manual_seed(5)
    batch_size, hidden_size = 3, 8
    tokens = torch.randn(batch_size, 2, hidden_size, device=device)

    paired = build_real_step_predictor_graph_talker(device)
    with torch.no_grad():
        pair_hidden = paired.predictor_forward_tokens(
            token_embeds=tokens, batch_size=batch_size, cache_len=0
        )

    single = build_real_step_predictor_graph_talker(device)
    with torch.no_grad():
        single.predictor_forward_tokens(
            token_embeds=tokens[:, 0:1], batch_size=batch_size, cache_len=0
        )
        second_hidden = single.predictor_forward_tokens(
            token_embeds=tokens[:, 1:2], batch_size=batch_size, cache_len=1
        )

    torch.testing.assert_close(pair_hidden[:, 1:2], second_hidden)
    torch.testing.assert_close(
        paired.predictor_k_cache[:, :batch_size, :2],
        single.predictor_k_cache[:, :batch_size, :2],
    )
    torch.testing.assert_close(
        paired.predictor_v_cache[:, :batch_size, :2],
        single.predictor_v_cache[:, :batch_size, :2],
    )


def test_qwen_predictor_rejects_several_tokens_on_a_filled_cache() -> None:
    device = torch.device("cpu")
    talker = build_real_step_predictor_graph_talker(device)
    tokens = torch.randn(2, 2, 8, device=device)
    with pytest.raises(ValueError, match="empty cache"):
        talker.predictor_forward_tokens(token_embeds=tokens, batch_size=2, cache_len=1)


def test_qwen_predictor_one_token_step_keeps_the_pre_norm_residual_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(talker_module, "apply_qk_norm", lambda q, k, **_: (q, k))
    device = torch.device("cpu")
    talker = build_real_step_predictor_graph_talker(device)
    layer = talker.code_predictor.model.layers[0]
    batch_size, hidden_size = 2, 8
    torch.manual_seed(3)
    token_embeds = torch.randn(batch_size, 1, hidden_size, device=device)

    with torch.no_grad():
        actual = talker.predictor_forward_tokens(
            token_embeds=token_embeds, batch_size=batch_size, cache_len=0
        )
        positions = talker.predictor_positions[0:1].repeat(batch_size)
        attn_out = talker.predictor_cached_self_attention(
            layer_idx=0,
            attn=layer.self_attn,
            hidden_states=token_embeds,
            positions=positions,
            cache_slots=talker.predictor_cache_slots[0, :batch_size],
            batch_size=batch_size,
            cache_len=0,
        )
        after_attention = token_embeds + attn_out
        expected = after_attention + layer.mlp(after_attention)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.multi_gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two visible CUDA devices",
)
def test_qwen_predictor_decode_graph_uses_tensor_device_when_current_device_differs():
    """Graph capture follows predictor tensors, not the process-current device."""
    torch.cuda.set_device(0)
    device = torch.device("cuda:1")
    talker = build_fake_predictor_graph_talker(device)
    layer0_codes = torch.tensor([[1], [7]], dtype=torch.int, device=device)
    talker_hidden = torch.randn(2, 1, 8, device=device)

    with torch.no_grad():
        eager_codes, eager_embeds = talker.code_predictor_forward_incremental_eager(
            layer0_codes,
            talker_hidden,
        )
        eager_codes = eager_codes.clone()
        eager_embeds = eager_embeds.clone()

        torch.cuda.set_device(0)
        assert torch.cuda.current_device() == 0
        graph_codes, graph_embeds = talker.code_predictor_forward(
            layer0_codes,
            talker_hidden,
        )
        torch.cuda.synchronize(device)

    assert torch.cuda.current_device() == 0
    assert (2, torch.int) in talker.predictor_decode_graphs
    torch.testing.assert_close(graph_codes, eager_codes)
    torch.testing.assert_close(graph_embeds, eager_embeds)


def build_assistant_part_for_n_chunks(n: int) -> dict[str, torch.Tensor]:
    """Build an assistant segment with n thinker chunks under the test layout."""
    hidden_dim = 4
    assistant_embed = torch.arange(n * hidden_dim, dtype=torch.float32).reshape(
        n, hidden_dim
    )

    def codec_embed_fn(token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((token_ids.shape[0], hidden_dim), dtype=torch.float32)

    return build_assistant_part(
        assistant_embed=assistant_embed,
        text_projection=lambda tensor: tensor,
        codec_embed_fn=codec_embed_fn,
        tts_bos_embed=torch.zeros((1, hidden_dim), dtype=torch.float32),
        tts_eos_embed=torch.zeros((1, hidden_dim), dtype=torch.float32),
        tts_pad_embed=torch.zeros((1, hidden_dim), dtype=torch.float32),
        speaker_id=1,
        codec_nothink_id=2,
        codec_think_bos_id=3,
        codec_think_eos_id=4,
        codec_pad_id=5,
        codec_bos_id=6,
        tts_pad_token_id=99,
    )


def test_partial_prompt_prefill_layout_invariants() -> None:
    # Note (wenyao): n counts the three generation-prompt rows plus text chunks;
    # fewer than three rows cannot fill the fixed nine-row codec layout.
    for n in range(1, 3):
        try:
            build_assistant_part_for_n_chunks(n)
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                "layout invariant: build_assistant_part must fail "
                f"below the three generation-prompt rows (n={n})"
            )

    for n in (3, 4, 5, 10):
        assert (
            build_assistant_part_for_n_chunks(n)["input_embeds"].shape[0] == 9
        ), f"layout invariant: at n={n} the assistant tail must be 9 rows"

    # future_text_rows count before include_assistant_eos stripping:
    #   n <= 4 -> 1 row (just the EOS row);
    #   n  > 4 -> (n - 4) projected rows + 1 EOS row.
    assert build_assistant_part_for_n_chunks(3)["future_text_rows"].shape[0] == 1
    assert build_assistant_part_for_n_chunks(4)["future_text_rows"].shape[0] == 1
    assert build_assistant_part_for_n_chunks(5)["future_text_rows"].shape[0] == 2
    assert build_assistant_part_for_n_chunks(6)["future_text_rows"].shape[0] == 3

    def stripped(n: int) -> int:
        rows = build_assistant_part_for_n_chunks(n)["future_text_rows"]
        return max(rows.shape[0] - 1, 0)

    # With include_assistant_eos=False on the partial path:
    #   n in {3, 4} -> 0 future rows (decode stalls immediately after prefill);
    #   n == 5 -> 1 future row (documented decode-ready operating point);
    #   n >= 6 -> (n - 4) future rows.
    assert stripped(3) == 0
    assert stripped(4) == 0
    assert stripped(5) == 1
    assert stripped(6) == 2


def fresh_partial_scheduler(
    *,
    enable_partial_start: bool = False,
    partial_start_min_chunks: int = TALKER_START_MIN_CHUNKS,
) -> QwenTalkerScheduler:
    scheduler = object.__new__(QwenTalkerScheduler)
    scheduler.enable_partial_start = enable_partial_start
    scheduler.partial_start_min_chunks = partial_start_min_chunks
    scheduler.im_end_token_id = None
    return scheduler


def make_payload(
    *,
    request_id: str = "r0",
    prefetched_chunks: list[Any] | None = None,
    prefetched_stream_done: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        prefetched_chunks=list(prefetched_chunks or []),
        prefetched_stream_done=prefetched_stream_done,
    )


def thinker_token(token_id: int) -> SimpleNamespace:
    return SimpleNamespace(metadata={"token_id": token_id})


def test_a_finished_reply_without_spoken_tokens_is_not_generated() -> None:
    """A reply of im_end alone passes on without audio; one spoken token is generated."""
    scheduler = fresh_partial_scheduler()
    scheduler.im_end_token_id = 99
    adapter = Mock()
    scheduler.session_bridge = SimpleNamespace(adapter=adapter)
    no_token = StagePayload(request_id="r0", request=OmniRequest(inputs=[]), data={})
    no_token.prefetched_chunks = [thinker_token(99)]
    no_token.prefetched_stream_done = True
    assert scheduler.complete_without_generation(no_token, None).data == {
        NO_SPEECH: True
    }
    unit = SimpleNamespace(session_identity="session", chunk="unit-chunk")
    assert (
        scheduler.complete_without_generation(no_token, unit)
        is adapter.complete_without_generation.return_value
    )
    adapter.complete_without_generation.assert_called_once_with(
        "session", "unit-chunk", no_token
    )
    one_token = make_payload(
        prefetched_chunks=[thinker_token(5), thinker_token(99)],
        prefetched_stream_done=True,
    )
    assert scheduler.complete_without_generation(one_token, None) is None
    unfinished = make_payload(prefetched_chunks=[thinker_token(5)])
    assert scheduler.complete_without_generation(unfinished, None) is None


def test_partial_disabled_preserves_legacy_path() -> None:
    """enable_partial_start=False preserves legacy stream_done-only gating."""
    scheduler = fresh_partial_scheduler(enable_partial_start=False)
    payload = make_payload(prefetched_chunks=[object()] * 50)

    assert not scheduler.is_request_build_ready(payload, pending_stream_done=False)
    assert scheduler.is_request_build_ready(payload, pending_stream_done=True)


def test_partial_enabled_below_threshold_stays_deferred() -> None:
    """Below the threshold the payload is not yet build-ready."""
    scheduler = fresh_partial_scheduler(
        enable_partial_start=True, partial_start_min_chunks=10
    )
    payload = make_payload(prefetched_chunks=[object()] * 4)

    assert not scheduler.is_request_build_ready(payload, pending_stream_done=False)


def test_partial_enabled_at_threshold_returns_true_with_done_false() -> None:
    """At or above the threshold the payload is build-ready early."""
    scheduler = fresh_partial_scheduler(
        enable_partial_start=True, partial_start_min_chunks=5
    )
    payload = make_payload(prefetched_chunks=[object()] * 5)

    assert scheduler.is_request_build_ready(payload, pending_stream_done=False)


def test_partial_rejects_min_chunks_below_layout_floor(monkeypatch) -> None:
    """partial_start_min_chunks below TALKER_START_MIN_CHUNKS raises ValueError."""
    monkeypatch.setattr(OmniScheduler, "__init__", lambda self, *a, **k: None)
    live = QwenTalkerScheduler.__new__(QwenTalkerScheduler)

    with pytest.raises(ValueError):
        QwenTalkerScheduler.__init__(
            live,
            enable_partial_start=True,
            partial_start_min_chunks=TALKER_START_MIN_CHUNKS - 1,
        )


def test_partial_count_strips_only_trailing_im_end_chunk() -> None:
    scheduler = fresh_partial_scheduler(
        enable_partial_start=True, partial_start_min_chunks=3
    )
    scheduler.im_end_token_id = 13

    def chunk(token_id: int) -> SimpleNamespace:
        return SimpleNamespace(
            data=torch.tensor([0.0]),
            metadata={"token_id": token_id},
        )

    trailing_im_end = make_payload(
        prefetched_chunks=[chunk(100), chunk(101), chunk(13)]
    )
    assert not scheduler.is_request_build_ready(
        trailing_im_end, pending_stream_done=False
    )

    midstream_im_end = make_payload(
        prefetched_chunks=[chunk(100), chunk(13), chunk(101)]
    )
    assert scheduler.is_request_build_ready(midstream_im_end, pending_stream_done=False)

    enough = make_payload(
        prefetched_chunks=[chunk(100), chunk(13), chunk(102), chunk(13)]
    )
    assert scheduler.is_request_build_ready(enough, pending_stream_done=False)


def test_talker_prompt_tail_assembles_from_one_thinker_chunk() -> None:
    # Note (wenyao): <|im_start|>, assistant, and newline supply the three prefix
    # rows, so one text chunk fills the first-text slot of the nine-row tail.
    parts = build_assistant_part_for_n_chunks(3 + TALKER_START_MIN_CHUNKS)

    assert parts["input_embeds"].shape[0] == 9
    hidden_dim = parts["input_embeds"].shape[-1]
    segment = torch.arange(4 * hidden_dim, dtype=torch.float32).reshape(4, hidden_dim)
    torch.testing.assert_close(parts["input_embeds"][8], segment[3])
    assert parts["future_text_rows"].shape[0] == 1


def test_one_chunk_start_does_not_build_from_a_lone_im_end() -> None:
    scheduler = fresh_partial_scheduler(
        enable_partial_start=True, partial_start_min_chunks=TALKER_START_MIN_CHUNKS
    )
    scheduler.im_end_token_id = 13
    payload = make_payload(
        prefetched_chunks=[
            SimpleNamespace(data=torch.tensor([0.0]), metadata={"token_id": 13})
        ]
    )

    assert not scheduler.is_request_build_ready(payload, pending_stream_done=False)


def test_partial_start_rechecks_deferred_payload_on_every_chunk() -> None:
    scheduler = fresh_partial_scheduler(enable_partial_start=True)

    assert scheduler.should_recheck_deferred_request_on_stream_chunk("r0", object())


def test_process_input_requests_builds_at_the_one_chunk_start() -> None:

    def stub_request_builder(payload: Any) -> Any:
        origin_input_ids: list[int] = [0]
        return SGLangARRequestData(
            req=SimpleNamespace(
                rid=payload.request_id,
                time_stats=SchedulerReqTimeStats(),
                omni_data=None,
                origin_input_ids=origin_input_ids,
                origin_input_ids_unpadded=origin_input_ids,
                _plain_cache_salt=lambda: None,
                sampling_params=SimpleNamespace(max_new_tokens=0),
                priority=None,
                owner_list=None,
            ),
            thinker_chunks_done=False,
            pending_text_queue=deque(),
        )

    scheduler = build_state_machine_scheduler(
        enable_partial_start=True,
        partial_start_min_chunks=TALKER_START_MIN_CHUNKS,
        request_builder_stub=stub_request_builder,
    )
    scheduler.append_stream_chunk = lambda req_data, chunk: None
    scheduler.mark_stream_done = lambda req_data: None
    payload = SimpleNamespace(
        request=OmniRequest(inputs=None),
        request_id="rid-topo",
        prefetched_chunks=[SimpleNamespace(data=torch.tensor([0.0]))],
        prefetched_stream_done=False,
    )

    OmniScheduler.process_input_requests(scheduler, [payload])

    assert [req.rid for req in scheduler.waiting_queue] == ["rid-topo"]
    assert "rid-topo" not in scheduler.deferred_request_payloads


@pytest.fixture
def talker_server_args() -> Iterator[None]:
    with get_context().override_server_args():
        yield


def decoding_talker_request(
    allocator: TokenToKVPoolAllocator,
    req_to_token_pool: ReqToTokenPool,
    request_id: str,
    prompt_ids: list[int],
    output_ids: list[int],
) -> Req:
    request = Req(request_id, "", list(prompt_ids), SamplingParams(max_new_tokens=8))
    req_to_token_pool.alloc([request])
    kv_length = len(prompt_ids) + len(output_ids) - 1
    slots = allocator.alloc(kv_length)
    req_to_token_pool.write(
        (request.kv.req_pool_idx, slice(0, kv_length)), slots.to(torch.int32)
    )
    request.kv.kv_allocated_len = kv_length
    request.kv.kv_committed_len = kv_length
    request.output_ids = list(output_ids)
    request.omni_data = SimpleNamespace()
    request._omni_terminal_claimed = False  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    return request


def row_readiness_scheduler(
    monkeypatch: pytest.MonkeyPatch, request_ids_without_text: set[str]
) -> QwenTalkerScheduler:
    kv_pool = MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=torch.float16,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    scheduler = object.__new__(QwenTalkerScheduler)
    scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        size=64, dtype=torch.float16, device="cpu", kvcache=kv_pool, need_sort=False
    )
    scheduler.req_to_token_pool = ReqToTokenPool(
        size=4, row_width=64, device="cpu", enable_memory_saver=False
    )
    scheduler.tree_cache = RadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
            page_size=1,
        )
    )
    scheduler.model_config = SimpleNamespace(
        vocab_size=64, token_id_vocab_size=64, is_encoder_decoder=False
    )
    scheduler.enable_overlap = False
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler.model_runner = SimpleNamespace(
        ready_decode_rows=lambda batch: [
            row_index
            for row_index, request in enumerate(batch.reqs)
            if request.rid not in request_ids_without_text
        ]
    )
    scheduler.excluded_batch = None
    scheduler.excluded_row_steps = 0
    scheduler.metrics_reporter = SimpleNamespace(
        forward_ct_decode=1, decode_log_interval=40
    )
    scheduler.request_admission_lock = threading.RLock()
    scheduler.abort_callback = None
    scheduler.session_bridge = None
    scheduler.request_retirer = RequestRetirer(
        tree_cache=scheduler.tree_cache,
        beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        sampling_params_pool=SimpleNamespace(release=lambda req: None),
        send_abort_output=lambda abort_req, req: None,
        stream_output=lambda reqs, return_logprob: None,
    )
    scheduler.scheduler_thread_id = None
    scheduler.tp_size = 1
    scheduler.inbox = queue.Queue()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.decode_batch_states = {}
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.cur_batch = None
    scheduler.last_batch = None

    def allocate_one_slot_per_row(
        batch: ScheduleBatch, token_per_req: int
    ) -> torch.Tensor:
        slots = batch.token_to_kv_pool_allocator.alloc(batch.batch_size())
        for request, slot in zip(batch.reqs, slots.tolist(), strict=True):
            batch.req_to_token_pool.req_to_token[
                request.kv.req_pool_idx, request.kv.kv_allocated_len
            ] = slot
            request.kv.kv_allocated_len += token_per_req
            request.kv.kv_committed_len += token_per_req
        return slots

    def prepare_decode(
        self: OmniScheduler, batch: ScheduleBatch
    ) -> ScheduleBatch | None:
        batch.prepare_for_decode()
        return batch

    monkeypatch.setattr(
        schedule_batch_module, "alloc_for_decode", allocate_one_slot_per_row
    )
    monkeypatch.setattr(OmniScheduler, "update_running_batch", prepare_decode)
    monkeypatch.setattr(
        OmniScheduler, "process_batch_result", lambda self, batch, result: None
    )
    monkeypatch.setattr(
        OmniScheduler, "handle_batch_failure", lambda self, batch, error: None
    )
    return scheduler


def running_talker_batch(scheduler: QwenTalkerScheduler) -> ScheduleBatch:
    requests = [
        decoding_talker_request(
            scheduler.token_to_kv_pool_allocator,
            scheduler.req_to_token_pool,
            request_id,
            prompt_ids,
            output_ids,
        )
        for request_id, prompt_ids, output_ids in (
            ("first", [1, 2, 3], [7]),
            ("second", [4, 5], [8, 9]),
            ("third", [6], [10]),
        )
    ]
    batch = ScheduleBatch.init_new(
        reqs=requests,
        req_to_token_pool=scheduler.req_to_token_pool,
        token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
        tree_cache=scheduler.tree_cache,
        model_config=scheduler.model_config,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    pool_indices = [request.kv.req_pool_idx for request in requests]
    kv_lengths = [request.kv.kv_committed_len for request in requests]
    batch.forward_mode = ForwardMode.DECODE
    batch.req_pool_indices = torch.tensor(pool_indices, dtype=torch.int64)
    batch.req_pool_indices_cpu = torch.tensor(pool_indices, dtype=torch.int64)
    batch.seq_lens = torch.tensor(kv_lengths, dtype=torch.int64)
    batch.seq_lens_cpu = torch.tensor(kv_lengths, dtype=torch.int64)
    batch.orig_seq_lens = torch.tensor(kv_lengths, dtype=torch.int32)
    batch.input_ids = torch.tensor(
        [request.output_ids[-1] for request in requests], dtype=torch.int64
    )
    batch.sampling_info = SamplingBatchInfo(vocab_size=64, device="cpu")
    scheduler.running_batch = batch
    return batch


@pytest.mark.usefixtures("talker_server_args")
def test_row_without_text_is_excluded_and_rejoins_with_its_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"second"})
    batch = running_talker_batch(scheduler)
    waiting_request = batch.reqs[1]
    waiting_slot = waiting_request.kv.req_pool_idx
    waiting_kv = scheduler.req_to_token_pool.req_to_token[waiting_slot, :4].clone()
    free_slots = scheduler.token_to_kv_pool_allocator.available_size()

    decode_batch = scheduler.update_running_batch(batch)

    assert decode_batch is batch
    assert [request.rid for request in decode_batch.reqs] == ["first", "third"]
    assert decode_batch.seq_lens.tolist() == [4, 2]
    assert scheduler.token_to_kv_pool_allocator.available_size() == free_slots - 2
    assert waiting_request.kv.kv_committed_len == 3
    assert scheduler.excluded_row_steps == 0
    assert [
        request.rid
        for held_batch in scheduler.held_decode_batches()
        for request in held_batch.reqs
    ] == ["second"]

    scheduler.process_batch_result(decode_batch, None)

    assert [request.rid for request in batch.reqs] == ["first", "third", "second"]
    assert batch.seq_lens.tolist() == [4, 2, 3]
    assert batch.seq_lens_cpu.tolist() == [4, 2, 3]
    assert batch.req_pool_indices.tolist()[2] == waiting_slot
    assert batch.input_ids.tolist()[2] == 9
    assert torch.equal(
        scheduler.req_to_token_pool.req_to_token[waiting_slot, :4], waiting_kv
    )
    sampling_params_pool = SamplingParamsPool(
        num_rows=scheduler.req_to_token_pool.req_to_token.shape[0],
        vocab_size=64,
        device="cpu",
    )
    sampling_params_pool.admit(batch.reqs)
    decode_rows = DecodeRows.build(batch, sampling_params_pool)
    assert decode_rows.sampling_rows.temperatures.shape[0] == 3
    assert scheduler.excluded_batch is None
    assert scheduler.excluded_row_steps == 1


@pytest.mark.usefixtures("talker_server_args")
def test_excluded_rows_are_logged_and_reset_on_the_decode_log_step(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"second"})
    batch = running_talker_batch(scheduler)
    scheduler.excluded_row_steps = 4
    scheduler.metrics_reporter.forward_ct_decode = 40

    with caplog.at_level("INFO"):
        scheduler.process_batch_result(scheduler.update_running_batch(batch), None)

    assert "excluded from a decode step for thinker text: 5 row steps" in caplog.text
    assert scheduler.excluded_row_steps == 0


@pytest.mark.usefixtures("talker_server_args")
def test_step_with_no_row_ready_allocates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"first", "second", "third"})
    batch = running_talker_batch(scheduler)
    free_slots = scheduler.token_to_kv_pool_allocator.available_size()

    assert scheduler.update_running_batch(batch) is None
    assert [request.rid for request in batch.reqs] == ["first", "second", "third"]
    assert batch.seq_lens.tolist() == [3, 3, 1]
    assert scheduler.token_to_kv_pool_allocator.available_size() == free_slots
    assert scheduler.excluded_batch is None
    assert scheduler.excluded_row_steps == 0


@pytest.mark.usefixtures("talker_server_args")
def test_every_row_ready_decodes_the_whole_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, set())
    batch = running_talker_batch(scheduler)

    decode_batch = scheduler.update_running_batch(batch)

    assert [request.rid for request in decode_batch.reqs] == [
        "first",
        "second",
        "third",
    ]
    assert decode_batch.seq_lens.tolist() == [4, 4, 2]
    assert scheduler.excluded_batch is None


@pytest.mark.usefixtures("talker_server_args")
def test_ready_rows_that_do_not_fit_wait_while_rows_are_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the KV pool full and a row excluded, retraction among the ready rows aborted every ready row and merged the excluded row into the emptied batch."""
    scheduler = row_readiness_scheduler(monkeypatch, {"second"})
    batch = running_talker_batch(scheduler)
    allocator = scheduler.token_to_kv_pool_allocator
    allocator.alloc(allocator.available_size())

    def decode_or_abort_every_ready_row(
        self: OmniScheduler, batch: ScheduleBatch
    ) -> ScheduleBatch:
        if batch.check_decode_mem():
            batch.prepare_for_decode()
        else:
            batch.filter_batch(keep_indices=[])
        return batch

    monkeypatch.setattr(
        OmniScheduler, "update_running_batch", decode_or_abort_every_ready_row
    )

    assert scheduler.update_running_batch(batch) is None
    assert [request.rid for request in batch.reqs] == ["first", "second", "third"]
    assert batch.seq_lens.tolist() == [3, 3, 1]
    assert allocator.available_size() == 0
    assert scheduler.excluded_batch is None
    assert not batch.batch_is_full


@pytest.mark.usefixtures("talker_server_args")
def test_failed_step_merges_the_excluded_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"third"})
    batch = running_talker_batch(scheduler)

    scheduler.update_running_batch(batch)
    scheduler.handle_batch_failure(batch, RuntimeError("forward failed"))

    assert [request.rid for request in batch.reqs] == ["first", "second", "third"]
    assert scheduler.excluded_batch is None


@pytest.mark.usefixtures("talker_server_args")
def test_step_the_running_batch_skips_merges_the_excluded_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"first"})
    monkeypatch.setattr(OmniScheduler, "update_running_batch", lambda self, batch: None)
    batch = running_talker_batch(scheduler)

    assert scheduler.update_running_batch(batch) is None
    assert [request.rid for request in batch.reqs] == ["second", "third", "first"]
    assert batch.seq_lens.tolist() == [3, 1, 3]
    assert scheduler.excluded_batch is None


@pytest.mark.usefixtures("talker_server_args")
def test_abort_during_the_step_marks_the_excluded_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, {"second"})
    batch = running_talker_batch(scheduler)
    waiting_request = batch.reqs[1]

    scheduler.update_running_batch(batch)

    assert scheduler.mark_running_request_aborted("second")
    assert isinstance(waiting_request.to_finish, FINISH_ABORT)


@pytest.mark.parametrize(
    ("rows_without_text", "decoded_request_ids"),
    [({"second"}, ["first", "third"]), ({"first", "second", "third"}, None)],
)
@pytest.mark.usefixtures("talker_server_args")
def test_aborted_row_without_text_finishes_at_the_step_boundary(
    monkeypatch: pytest.MonkeyPatch,
    rows_without_text: set[str],
    decoded_request_ids: list[str] | None,
) -> None:
    scheduler = row_readiness_scheduler(monkeypatch, rows_without_text)
    batch = running_talker_batch(scheduler)
    aborted_request = batch.reqs[1]
    aborted_request.to_finish = FINISH_ABORT()
    batch.batch_is_full = True
    free_slots = scheduler.token_to_kv_pool_allocator.available_size()
    decoded_slots = 0 if decoded_request_ids is None else len(decoded_request_ids)

    decode_batch = scheduler.update_running_batch(batch)

    if decoded_request_ids is None:
        assert decode_batch is None
    else:
        assert [request.rid for request in decode_batch.reqs] == decoded_request_ids
    assert "second" not in [request.rid for request in batch.reqs]
    assert not batch.batch_is_full
    assert aborted_request.finished()
    assert aborted_request.omni_data is None
    assert not aborted_request.kv.holds_kv
    assert (
        scheduler.token_to_kv_pool_allocator.available_size()
        == free_slots + 3 - decoded_slots
    )
    assert scheduler.excluded_batch is None


def test_ready_decode_rows_names_the_rows_whose_next_input_arrived() -> None:
    runner = object.__new__(QwenTalkerModelRunner)
    runner.feedback_enabled = True
    feedback = torch.zeros(4)
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(
                omni_data=SimpleNamespace(
                    pending_feedback_queue=deque([feedback]),
                    pending_text_queue=deque([feedback]),
                    thinker_chunks_done=False,
                    tts_pad_embed=None,
                )
            ),
            SimpleNamespace(
                omni_data=SimpleNamespace(
                    pending_feedback_queue=deque([feedback]),
                    pending_text_queue=deque(),
                    thinker_chunks_done=False,
                    tts_pad_embed=feedback,
                )
            ),
            SimpleNamespace(
                omni_data=SimpleNamespace(
                    pending_feedback_queue=deque([feedback]),
                    pending_text_queue=deque(),
                    thinker_chunks_done=True,
                    tts_pad_embed=feedback,
                )
            ),
        ]
    )

    assert runner.ready_decode_rows(batch) == [0, 2]
    runner.feedback_enabled = False
    assert runner.ready_decode_rows(batch) == [0, 1, 2]


def test_no_op_initialize_request_stream_state_prevents_replay() -> None:
    """Talker's _initialize_request_stream_state must not replay prefetched chunks.

    Comparison test: the base OmniScheduler initializer would walk prefetched
    chunks and append them; the talker override is deliberately a no-op.
    """
    scheduler = object.__new__(QwenTalkerScheduler)

    captured_appends: list[Any] = []
    chunks_consumed_at_build = [
        SimpleNamespace(data=torch.tensor([1.0]), metadata={}),
        SimpleNamespace(data=torch.tensor([2.0]), metadata={}),
    ]
    req_data = SimpleNamespace(
        pending_text_queue=deque(),
        thinker_chunks_done=False,
    )
    payload = SimpleNamespace(
        prefetched_chunks=chunks_consumed_at_build,
        prefetched_stream_done=False,
    )

    scheduler.initialize_request_stream_state(req_data, payload)

    # No-op override: no rows appended for chunks consumed at build time.
    assert list(req_data.pending_text_queue) == []

    # Comparison: the base initializer would have appended them, which would be wrong.
    base_req_data = SimpleNamespace(
        pending_text_queue=deque(),
        thinker_chunks_done=False,
    )

    def record_append(_self: Any, req: Any, chunk: Any) -> None:
        captured_appends.append(chunk)

    base_scheduler = object.__new__(QwenTalkerScheduler)
    base_scheduler.append_stream_chunk = record_append.__get__(
        base_scheduler, QwenTalkerScheduler
    )
    base_scheduler.mark_stream_done = lambda req: None
    # Call the upstream base implementation directly.
    OmniScheduler.initialize_request_stream_state(
        base_scheduler, base_req_data, payload
    )
    assert len(captured_appends) == len(chunks_consumed_at_build)


def test_stream_done_after_partial_build_marks_thinker_done() -> None:
    """_on_stream_done after an early build flips the flag and appends EOS once."""
    builder = object.__new__(TalkerPrefillBuilder)
    eos_embed = torch.tensor([99.0, 98.0], dtype=torch.float32)
    req_data = SimpleNamespace(
        pending_text_queue=deque(),
        thinker_chunks_done=False,
        tts_eos_embed=eos_embed,
    )

    builder.mark_thinker_done(req_data)
    assert req_data.thinker_chunks_done is True
    assert len(req_data.pending_text_queue) == 1
    assert torch.equal(req_data.pending_text_queue[0], eos_embed.cpu())

    # Second invocation is a no-op (no duplicate EOS row).
    builder.mark_thinker_done(req_data)
    assert len(req_data.pending_text_queue) == 1


def test_chunk_after_partial_build_appends_once() -> None:
    """_on_stream_chunk after an early build appends exactly one row; im_end filtered."""
    builder = object.__new__(TalkerPrefillBuilder)
    builder.im_end_token_id = 13
    builder.project_assistant_chunk = lambda chunk: torch.tensor(
        [7.0, 8.0], dtype=torch.float32
    )

    req_data = SimpleNamespace(
        pending_text_queue=deque(),
        thinker_chunks_done=False,
    )

    ordinary_chunk = SimpleNamespace(
        data=torch.tensor([0.0]),
        metadata={"token_id": 100},
    )
    im_end_chunk = SimpleNamespace(
        data=torch.tensor([0.0]),
        metadata={"token_id": 13},
    )

    builder.append_text_chunk(req_data, ordinary_chunk)
    assert len(req_data.pending_text_queue) == 1

    # im_end is filtered: no second row appended.
    builder.append_text_chunk(req_data, im_end_chunk)
    assert len(req_data.pending_text_queue) == 1

    # After thinker_chunks_done flips, later chunks no longer append.
    req_data.thinker_chunks_done = True
    builder.append_text_chunk(req_data, ordinary_chunk)
    assert len(req_data.pending_text_queue) == 1


def drive_real_builder(
    *,
    prefetched_chunks: list[Any] | None,
    prefetched_stream_done: bool,
    request_id: str = "r0",
    request_params: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    from sglang_omni.models.qwen3_omni.request_builders import build_talker_request_data

    captured: dict[str, Any] = {}

    class StubPrefillBuilder:
        def build_prompt_prefill(
            self,
            _payload: Any,
            thinker_chunks: list[Any],
            *,
            thinker_done: bool,
        ) -> dict[str, Any]:
            captured["build_prompt_prefill_thinker_done"] = thinker_done
            captured["build_prompt_prefill_chunk_count"] = len(thinker_chunks)
            return {
                "input_embeds": torch.zeros((9, 2), dtype=torch.float32),
                "input_ids": torch.zeros((9,), dtype=torch.long),
                "pending_text_queue": deque([torch.zeros((2,), dtype=torch.float32)]),
                "tts_eos_embed": torch.full((2,), 0.5, dtype=torch.float32),
                "tts_pad_embed": torch.full((2,), 0.25, dtype=torch.float32),
                "prompt_model_inputs": {"audio_embeds": None},
            }

    def fake_build_sglang_talker_request(**kwargs: Any) -> SimpleNamespace:
        captured["talker_request_kwargs"] = kwargs
        return SimpleNamespace(req=SimpleNamespace(rid=request_id))

    def resolve_sampling_config(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "max_new_tokens": 4096,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "repetition_penalty": 1.05,
            "codec_eos_id": 7,
            "suppress_tokens": [],
            "seed": (params or {}).get("seed"),
        }

    from sglang_omni.models.qwen3_omni import request_builders as rb_mod

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            rb_mod,
            "build_sglang_talker_request",
            fake_build_sglang_talker_request,
        )
        payload = SimpleNamespace(
            request_id=request_id,
            request=SimpleNamespace(params=request_params or {}),
            prefetched_chunks=list(prefetched_chunks or []),
            prefetched_stream_done=prefetched_stream_done,
        )
        req_data = build_talker_request_data(
            payload,
            prefill_builder=StubPrefillBuilder(),
            tokenizer=SimpleNamespace(),
            codec_vocab_size=4096,
            codec_bos_id=2149,
            audio_token_id=151646,
            image_token_id=151647,
            video_token_id=151648,
            thinker_config=SimpleNamespace(),
            resolve_sampling_config=resolve_sampling_config,
        )
        return req_data, captured


def test_real_builder_threads_thinker_done_false_on_partial_path() -> None:
    """Real _build_talker_request_data passes thinker_done=False through prefill + request."""
    _, captured = drive_real_builder(
        prefetched_chunks=[object()] * 5, prefetched_stream_done=False
    )
    assert captured["build_prompt_prefill_thinker_done"] is False
    assert captured["talker_request_kwargs"]["thinker_chunks_done"] is False


def test_real_builder_threads_thinker_done_true_on_completed_stream() -> None:
    """Real builder passes thinker_done=True through prefill + request."""
    _, captured = drive_real_builder(
        prefetched_chunks=[object()] * 3, prefetched_stream_done=True
    )
    assert captured["build_prompt_prefill_thinker_done"] is True
    assert captured["talker_request_kwargs"]["thinker_chunks_done"] is True


def test_real_builder_propagates_prefill_outputs_into_talker_request() -> None:
    """input_ids, tts_pad_embed, pending_text_queue, talker_model_inputs all flow through."""
    _, captured = drive_real_builder(
        prefetched_chunks=[object()] * 5, prefetched_stream_done=False
    )
    kw = captured["talker_request_kwargs"]
    assert torch.equal(kw["talker_input_ids"], torch.zeros((9,), dtype=torch.long))
    assert torch.equal(kw["tts_pad_embed"], torch.full((2,), 0.25, dtype=torch.float32))
    assert kw["talker_model_inputs"] == {"audio_embeds": None}
    pending = kw["pending_text_queue"]
    assert pending is not None and len(pending) == 1


def test_real_builder_derives_per_request_seed_when_missing() -> None:
    """When request params carry no seed the builder must derive a stable per-request seed."""
    _, captured1 = drive_real_builder(
        prefetched_chunks=[object()] * 5,
        prefetched_stream_done=False,
        request_id="rid-A",
    )
    _, captured2 = drive_real_builder(
        prefetched_chunks=[object()] * 5,
        prefetched_stream_done=False,
        request_id="rid-A",
    )
    _, captured3 = drive_real_builder(
        prefetched_chunks=[object()] * 5,
        prefetched_stream_done=False,
        request_id="rid-B",
    )
    seed_a1 = captured1["talker_request_kwargs"]["seed"]
    seed_a2 = captured2["talker_request_kwargs"]["seed"]
    seed_b = captured3["talker_request_kwargs"]["seed"]
    assert seed_a1 is not None and seed_a1 > 0
    assert seed_a1 == seed_a2, "same request_id must derive the same seed"
    assert seed_a1 != seed_b, "different request_id must derive different seeds"


def test_real_builder_preserves_explicit_seed_from_request_params() -> None:
    """If the request explicitly carries a seed, builder must not override it."""
    _, captured = drive_real_builder(
        prefetched_chunks=[object()] * 5,
        prefetched_stream_done=False,
        request_params={"seed": 42},
    )
    assert captured["talker_request_kwargs"]["seed"] == 42


def test_real_builder_attaches_tts_eos_and_stage_payload() -> None:
    """req_data.tts_eos_embed must come from prefill output; stage_payload must round-trip."""
    req_data, _ = drive_real_builder(
        prefetched_chunks=[object()] * 5, prefetched_stream_done=False
    )
    assert torch.equal(
        req_data.tts_eos_embed, torch.full((2,), 0.5, dtype=torch.float32)
    )
    assert req_data.stage_payload.request_id == "r0"


def test_real_builder_rejects_zero_chunks_without_done() -> None:
    """Empty prefetched_chunks indicates a readiness or projection bug."""
    with pytest.raises(RuntimeError, match="requires prefetched thinker chunks"):
        drive_real_builder(prefetched_chunks=[], prefetched_stream_done=False)


def test_real_builder_rejects_done_path_without_chunks() -> None:
    with pytest.raises(RuntimeError, match="requires prefetched thinker chunks"):
        drive_real_builder(prefetched_chunks=[], prefetched_stream_done=True)


def build_state_machine_scheduler(
    *,
    enable_partial_start: bool = False,
    partial_start_min_chunks: int = TALKER_START_MIN_CHUNKS,
    request_builder_stub: Any,
) -> QwenTalkerScheduler:
    """Construct a scheduler with just enough state for process_input_requests."""
    scheduler = object.__new__(QwenTalkerScheduler)
    scheduler.enable_partial_start = enable_partial_start
    scheduler.partial_start_min_chunks = partial_start_min_chunks
    scheduler.im_end_token_id = None
    scheduler.pending_stream_ingress = {}
    scheduler.completed_request_ids = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.request_builder = request_builder_stub
    scheduler.request_admission_lock = threading.RLock()
    scheduler.request_build_executor = None
    scheduler.request_build_max_pending = 0
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.request_build_max_pending_observed = 0
    scheduler.max_req_len = 8192
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.max_queued_requests = None
    return scheduler


def test_process_input_requests_partial_build_state_machine() -> None:
    """Drive process_input_requests through the partial-build path end-to-end."""
    appended: list[Any] = []
    marked_done = [False]

    def stub_request_builder(payload: Any) -> Any:
        captured_done = bool(payload.prefetched_stream_done)
        origin_input_ids: list[int] = [0]
        req_data = SGLangARRequestData(
            req=SimpleNamespace(
                rid=payload.request_id,
                time_stats=SchedulerReqTimeStats(),
                omni_data=None,
                origin_input_ids=origin_input_ids,
                origin_input_ids_unpadded=origin_input_ids,
                _plain_cache_salt=lambda: None,
                sampling_params=SimpleNamespace(max_new_tokens=0),
                priority=None,
                owner_list=None,
            ),
            thinker_chunks_done=captured_done,
            pending_text_queue=deque(),
        )
        req_data.captured_thinker_done = captured_done
        return req_data

    scheduler = build_state_machine_scheduler(
        enable_partial_start=True,
        partial_start_min_chunks=5,
        request_builder_stub=stub_request_builder,
    )
    # Stream-state handlers used after build:
    scheduler.append_stream_chunk = lambda req_data, chunk: appended.append(chunk)
    scheduler.mark_stream_done = lambda req_data: marked_done.__setitem__(0, True)

    chunks = [SimpleNamespace(data=torch.tensor([float(i)])) for i in range(5)]
    payload = SimpleNamespace(
        request=OmniRequest(inputs=None),
        request_id="rid-partial-1",
        prefetched_chunks=list(chunks),
        prefetched_stream_done=False,
    )

    # 1) Drive the upstream-base process_input_requests with a partial payload.
    OmniScheduler.process_input_requests(scheduler, [payload])

    assert scheduler.waiting_queue, "request must have been built and enqueued"
    built = scheduler.waiting_queue[0].omni_data
    assert built.captured_thinker_done is False
    assert "rid-partial-1" not in scheduler.deferred_request_payloads
    assert "rid-partial-1" not in scheduler.pending_stream_ingress
    assert appended == []
    assert marked_done == [False]

    # 2) A later stream chunk arrives. _find_request_data is provided by upstream;
    #    short-circuit it for the test so that the live request is found.
    scheduler.find_request_data = lambda rid: built if rid == "rid-partial-1" else None
    OmniScheduler.on_stream_chunk(
        scheduler, "rid-partial-1", SimpleNamespace(data=torch.tensor([42.0]))
    )
    assert len(appended) == 1, "exactly one row must be appended after build"

    # 3) The eventual stream_done arrives.
    OmniScheduler.on_stream_done(scheduler, "rid-partial-1")
    assert marked_done == [True]


def test_process_input_requests_keeps_deferred_when_below_threshold() -> None:
    """Below the partial threshold the payload stays in _deferred_request_payloads."""

    def fail_if_called(_payload: Any) -> Any:
        raise AssertionError(
            "request_builder must not be called when threshold is not met"
        )

    scheduler = build_state_machine_scheduler(
        enable_partial_start=True,
        partial_start_min_chunks=10,
        request_builder_stub=fail_if_called,
    )
    payload = SimpleNamespace(
        request=OmniRequest(inputs=None),
        request_id="rid-stay",
        prefetched_chunks=[SimpleNamespace(data=torch.tensor([0.0]))] * 2,
        prefetched_stream_done=False,
    )

    OmniScheduler.process_input_requests(scheduler, [payload])

    assert "rid-stay" in scheduler.deferred_request_payloads
    assert list(scheduler.waiting_queue) == []


def test_deferred_request_payload_ignores_chunks_when_partial_disabled() -> None:
    """Default-disabled talker payloads wait for stream_done instead of every chunk."""

    scheduler = build_state_machine_scheduler(
        enable_partial_start=False,
        request_builder_stub=lambda _payload: None,
    )
    scheduler.find_request_data = lambda _rid: None
    payload = SimpleNamespace(request_id="rid-disabled", prefetched_chunks=[])
    scheduler.deferred_request_payloads["rid-disabled"] = payload

    OmniScheduler.on_stream_chunk(
        scheduler, "rid-disabled", SimpleNamespace(data=torch.tensor([1.0]))
    )

    assert scheduler.pending_stream_ingress["rid-disabled"].chunks
    assert scheduler.dirty_deferred_request_ids == set()
    assert OmniScheduler.take_deferred_request_payloads(scheduler) == []

    OmniScheduler.on_stream_done(scheduler, "rid-disabled")
    assert scheduler.dirty_deferred_request_ids == {"rid-disabled"}
    assert OmniScheduler.take_deferred_request_payloads(scheduler) == [payload]


def test_abort_filters_subsequent_stream_messages_via_recv_requests() -> None:
    """After abort, subsequent stream messages are filtered at recv_requests.

    The public abort surface includes batch-removal bookkeeping that touches
    scheduler state we do not own in this unit test (running_batch /
    waiting_queue inner state). The filter contract being tested here is the
    line in recv_requests that short-circuits on _aborted_request_ids
    membership; we exercise that line directly by marking the request aborted
    and driving the dispatch loop.
    """
    scheduler = object.__new__(QwenTalkerScheduler)
    scheduler.is_entry_rank = True
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)

    stream_chunk_calls: list[Any] = []
    stream_done_calls: list[str] = []
    scheduler.on_stream_chunk = lambda rid, data: stream_chunk_calls.append((rid, data))
    scheduler.on_stream_done = lambda rid: stream_done_calls.append(rid)

    messages = [
        IncomingMessage(
            request_id="rid-abort",
            type="stream_chunk",
            data=SimpleNamespace(data=torch.tensor([1.0])),
        ),
        IncomingMessage(request_id="rid-abort", type="stream_done"),
    ]
    scheduler.recv_scheduler_messages = lambda: list(messages)

    # Mark as aborted via the same set the public abort() ultimately writes to.
    scheduler.aborted_request_ids.add("rid-abort")

    OmniScheduler.recv_requests(scheduler)

    assert stream_chunk_calls == []
    assert stream_done_calls == []


def test_qwen_model_runner_and_code_predictor_tensor_contracts() -> None:
    """Preserves multimodal embed injection and code-predictor token shape."""

    class RecordingEmbed:
        num_embeddings = 10

        def __init__(self) -> None:
            self.seen: torch.Tensor | None = None

        def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.seen = input_ids.clone()
            return torch.zeros((input_ids.shape[0], 4), dtype=torch.float32)

    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    runner.embed_tokens = RecordingEmbed()
    runner.image_token_id = 5
    runner.video_token_id = 6
    runner.audio_token_id = 7
    req = SimpleNamespace(
        omni_model_inputs={
            "audio_embeds": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            "pad_values": {"audio": 999},
        },
        _omni_consumed=None,
        _omni_mm_positions={
            "image": torch.empty(0, dtype=torch.long),
            "video": torch.empty(0, dtype=torch.long),
            "audio": torch.tensor([1]),
        },
    )
    input_embeds, _, _ = runner.inject_multimodal_embeds(
        SimpleNamespace(
            input_ids=torch.tensor([1, 999, 2]),
            extend_seq_lens_cpu=[3],
            extend_prefix_lens_cpu=[0],
        ),
        SimpleNamespace(reqs=[req], chunked_req=None),
    )

    assert (
        int(runner.embed_tokens.seen.max().item()) < runner.embed_tokens.num_embeddings
    )
    assert torch.equal(input_embeds[1], torch.tensor([1.0, 2.0, 3.0, 4.0]))

    logits = torch.tensor([[[0.0, 1.0, 2.0]], [[2.0, 1.0, 0.0]]])
    sampled = Qwen3OmniTalker.sample_code_predictor_token(logits)
    assert sampled.shape == (2, 1)
    assert sampled[:, 0].tolist() == [2, 0]


def test_qwen_talker_keeps_existing_read_only_weight_loader() -> None:
    """Preserves FP8 parameter weight_loader properties during default binding."""

    class ReadOnlyWeightLoaderParam:
        @property
        def weight_loader(self):
            return "existing"

    class FakeModule:
        def __init__(self) -> None:
            self.param = ReadOnlyWeightLoaderParam()

        def parameters(self):
            return iter([self.param])

    module = FakeModule()

    bind_default_weight_loaders(module)

    assert module.param.weight_loader == "existing"


def test_qwen_talker_activation_dtype_comes_from_codec_embedding() -> None:
    talker = object.__new__(Qwen3OmniTalker)
    talker.model = SimpleNamespace(
        codec_embedding=SimpleNamespace(
            weight=torch.empty((1, 1), dtype=torch.bfloat16)
        )
    )

    assert talker.activation_dtype is torch.bfloat16


def test_qwen_talker_load_weights_converts_fp8_scales_after_name_mapping() -> None:
    """Converts reciprocal scales for stacked, expert, and direct talker params."""

    class RecordingParam:
        def __init__(self) -> None:
            self.calls = []

        def weight_loader(self, param, loaded_weight, *args, **kwargs) -> None:
            self.calls.append((param, loaded_weight.clone(), args, kwargs))

    qkv_param = RecordingParam()
    expert_param = RecordingParam()
    direct_param = RecordingParam()
    talker = object.__new__(Qwen3OmniTalker)
    talker.config = SimpleNamespace(text_config=SimpleNamespace(num_experts=1))
    # The FP8 weight_scale_inv reciprocal conversion is gated on the checkpoint's
    # quantization config, resolved from root_config via get_weight_preprocessor.
    talker.root_config = SimpleNamespace(
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }
    )
    talker.cached_params_dict = {
        "model.layers.0.self_attn.qkv_proj.weight_scale_inv": qkv_param,
        "model.layers.0.mlp.experts.w13_weight_scale_inv": expert_param,
        "code_predictor.model.layers.0.mlp.gate_up_proj.weight_scale_inv": direct_param,
    }

    Qwen3OmniTalker.load_weights(
        talker,
        [
            (
                "talker.model.layers.0.self_attn.q_proj.weight_scale_inv",
                torch.tensor([128.0], dtype=torch.float32),
            ),
            (
                "talker.model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv",
                torch.tensor([256.0], dtype=torch.float32),
            ),
            (
                "talker.code_predictor.model.layers.0.mlp.gate_up_proj.weight_scale_inv",
                torch.tensor([512.0], dtype=torch.float32),
            ),
        ],
    )

    assert torch.allclose(qkv_param.calls[0][1], torch.tensor([1.0 / 128.0]))
    assert qkv_param.calls[0][2] == ("q",)
    assert torch.allclose(expert_param.calls[0][1], torch.tensor([1.0 / 256.0]))
    assert expert_param.calls[0][2] == (
        "model.layers.0.mlp.experts.w13_weight_scale_inv",
    )
    assert expert_param.calls[0][3] == {"shard_id": "w1", "expert_id": 0}
    assert torch.allclose(direct_param.calls[0][1], torch.tensor([1.0 / 512.0]))


@pytest.fixture()
def patch_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.normalize",
        lambda _self, _tok: None,
    )
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.verify",
        lambda _self, _vs: None,
    )


@pytest.mark.usefixtures("patch_sampling")
class TestBuildTalkerRequestTensorStorage:
    """build_sglang_talker_request keeps embeds as a tensor on request data."""

    def test_projected_embeds_path(self) -> None:
        seq_len, hidden = 64, 128
        embeds = torch.randn(seq_len, hidden)
        ids = torch.arange(seq_len, dtype=torch.long)

        data = build_sglang_talker_request(
            thinker_hidden_states=torch.empty(0),
            tokenizer=FakeQwenTokenizer(),
            codec_vocab_size=4096,
            talker_input_embeds=embeds,
            talker_input_ids=ids,
            input_embeds_are_projected=True,
        )

        assert data.prefill_input_embeds is embeds
        assert data.req.input_embeds is None
        assert (
            data.req._input_embeds_are_projected is True
        )  # noqa: leading-underscore  # production name
        assert data.input_embeds_are_projected is True

    def test_hidden_states_path(self) -> None:
        seq_len, hidden = 32, 256
        hidden_states = torch.randn(seq_len, hidden)

        data = build_sglang_talker_request(
            thinker_hidden_states=hidden_states,
            tokenizer=FakeQwenTokenizer(),
            codec_vocab_size=4096,
        )

        assert data.req.sampling_params.repetition_penalty == 1.05
        assert data.prefill_input_embeds is hidden_states
        assert data.req.input_embeds is None
        assert (
            data.req._input_embeds_are_projected is False
        )  # noqa: leading-underscore  # production name


def test_projected_prefill_reads_tensor_from_data() -> None:
    """Model runner reads prefill_input_embeds, not Req.input_embeds."""
    embeds = torch.randn(10, 64)
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=embeds,
        req=SimpleNamespace(
            input_embeds=None,
            prefix_len=0,
            extend_len=10,
        ),
    )
    forward_batch = prefill_forward_batch(10)

    payload = prefill_sidecar(prefill_runner(), forward_batch, [sched_req])

    assert payload is not None
    assert torch.equal(payload.input_embeds, embeds)


def test_projected_prefill_slices_tensor_by_extend_len() -> None:
    """Tensor path slices by prefix and extend length, matching SGLang prefill."""
    full_embeds = torch.randn(10, 64)
    prefix_len = 3
    extend_len = 4
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=full_embeds,
        req=SimpleNamespace(
            input_embeds=None,
            prefix_len=prefix_len,
            extend_len=extend_len,
        ),
    )
    forward_batch = prefill_forward_batch(extend_len)

    payload = prefill_sidecar(prefill_runner(), forward_batch, [sched_req])

    expected = full_embeds[prefix_len : prefix_len + extend_len]
    assert payload is not None
    assert payload.input_embeds.shape == expected.shape
    assert torch.equal(payload.input_embeds, expected)


def test_projected_prefill_list_fallback_slices_by_extend_len() -> None:
    """List fallback keeps the same prefill slice contract as the tensor path."""
    full_embeds = torch.randn(10, 64)
    prefix_len = 2
    extend_len = 5
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=None,
        req=SimpleNamespace(
            input_embeds=full_embeds.tolist(),
            prefix_len=prefix_len,
            extend_len=extend_len,
        ),
    )
    forward_batch = prefill_forward_batch(extend_len)

    payload = prefill_sidecar(prefill_runner(), forward_batch, [sched_req])

    expected = full_embeds[prefix_len : prefix_len + extend_len]
    assert payload is not None
    assert payload.input_embeds.shape == expected.shape
    assert torch.allclose(payload.input_embeds, expected)


def test_projected_prefill_rejects_mixed_projected_and_list_batch() -> None:
    """The model forward has one projection mode, so mixed batches are invalid."""
    projected_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=torch.randn(2, 8),
        req=SimpleNamespace(input_embeds=None, prefix_len=0, extend_len=2),
    )
    list_req = make_sched_req(
        input_embeds_are_projected=False,
        prefill_input_embeds=None,
        req=SimpleNamespace(
            input_embeds=torch.randn(2, 8).tolist(),
            prefix_len=0,
            extend_len=2,
        ),
    )
    forward_batch = prefill_forward_batch(4, input_embeds=torch.randn(2, 8))

    with pytest.raises(RuntimeError, match="cannot be batched together"):
        prefill_sidecar(prefill_runner(), forward_batch, [projected_req, list_req])


def test_projected_prefill_full_prefix_hit_returns_none() -> None:
    """Full prefix hit produces no embeds, method returns None."""
    embeds = torch.randn(5, 64)
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=embeds,
        req=SimpleNamespace(
            input_embeds=None,
            prefix_len=5,
            extend_len=0,
        ),
    )
    forward_batch = prefill_forward_batch(0)

    assert prefill_sidecar(prefill_runner(), forward_batch, [sched_req]) is None


def test_post_prefill_preserves_prefill_embeds_for_retract() -> None:
    """post_prefill keeps prefill_input_embeds so retract can re-prefill."""
    embeds = torch.randn(4, 8)
    sched_req = make_sched_req(
        prefill_input_embeds=embeds,
        pending_feedback_queue=deque(),
        pending_text_queue=deque(),
        tts_pad_embed=None,
        thinker_chunks_done=True,
        stage_payload=None,
    )

    runner = prefill_runner()
    runner.feedback_enabled = False

    runner.post_prefill(
        SimpleNamespace(next_token_ids=None),
        forward_batch=None,
        schedule_batch=None,
        requests=[sched_req],
    )
    assert sched_req.data.prefill_input_embeds is embeds

    runner.feedback_enabled = True
    runner.model = SimpleNamespace(
        prepare_prefill_predictor_buffers=lambda requests, forward_batch: None,
        code_predictor_forward=lambda layer0_codes, talker_hidden: None,
        output_codes=torch.tensor([[3, 4]]),
        output_embeds=torch.ones(1, 8),
    )
    runner.code2wav_target = "code2wav"
    runner.code2wav_in_process = True
    runner.codec_coalesce_frames = 0
    runner.outbox = RecordingOutbox()

    runner.post_prefill(
        SimpleNamespace(
            next_token_ids=torch.tensor([3]),
            logits_output=SimpleNamespace(hidden_states=torch.zeros(1, 8)),
        ),
        forward_batch=None,
        schedule_batch=SimpleNamespace(reqs=[SimpleNamespace(rid="r0")]),
        requests=[sched_req],
    )
    assert len(runner.outbox.sent) == 1
    assert sched_req.data.prefill_input_embeds is embeds


def test_projected_prefill_survives_decode_retract() -> None:
    """Re-prefill after a simulated decode retract still feeds projected embeds."""
    full_embeds = torch.randn(10, 64)
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=full_embeds,
        req=SimpleNamespace(
            input_embeds=None,
            prefix_len=0,
            extend_len=10,
        ),
        pending_feedback_queue=deque(),
        pending_text_queue=deque(),
        tts_pad_embed=None,
        thinker_chunks_done=True,
    )
    forward_batch = prefill_forward_batch(10)

    runner = prefill_runner()
    runner.feedback_enabled = False

    first = prefill_sidecar(runner, forward_batch, [sched_req])
    assert first is not None
    assert torch.equal(first.input_embeds, full_embeds)

    runner.post_prefill(
        SimpleNamespace(next_token_ids=None),
        forward_batch=None,
        schedule_batch=None,
        requests=[sched_req],
    )

    sched_req.data.req.prefix_len = 0
    sched_req.data.req.extend_len = 10

    second = prefill_sidecar(runner, forward_batch, [sched_req])
    assert second is not None, "retract+re-prefill must not silently lose embeds"
    assert torch.equal(second.input_embeds, full_embeds)


def test_write_feedback_buffers_records_decode_input_history() -> None:
    """Decode inputs consumed by the feedback buffer are replayable after retract."""
    feedback_buffer = torch.zeros(1, 2)
    feedback_mask = torch.zeros(1, dtype=torch.bool)
    sched_req = make_sched_req(
        pending_feedback_queue=deque([torch.tensor([1.0, 2.0])]),
        pending_text_queue=deque([torch.tensor([20.0, 30.0])]),
        decode_input_embeds=[],
    )

    runner = prefill_runner()
    runner.model = SimpleNamespace(
        feedback_buffer=feedback_buffer,
        feedback_mask=feedback_mask,
    )

    runner.write_feedback_buffers([sched_req])

    assert feedback_mask.tolist() == [True]
    assert torch.equal(feedback_buffer[0], torch.tensor([21.0, 32.0]))
    assert len(sched_req.data.decode_input_embeds) == 1
    assert torch.equal(
        sched_req.data.decode_input_embeds[0],
        torch.tensor([21.0, 32.0]),
    )


def test_projected_prefill_retract_replays_generated_decode_inputs() -> None:
    """Retracted prefill can span prompt suffix and generated codec tokens."""
    full_embeds = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    decode_history = [
        torch.tensor([100.0, 101.0]),
        torch.tensor([200.0, 201.0]),
    ]
    sched_req = make_sched_req(
        input_embeds_are_projected=True,
        prefill_input_embeds=full_embeds,
        decode_input_embeds=decode_history,
        pending_feedback_queue=deque([torch.tensor([3.0, 4.0])]),
        pending_text_queue=deque([torch.tensor([30.0, 40.0])]),
        req=SimpleNamespace(
            input_embeds=None,
            prefix_len=8,
            extend_len=5,
            output_ids=[11, 12, 13],
        ),
    )
    forward_batch = prefill_forward_batch(5)

    result = prefill_sidecar(prefill_runner(), forward_batch, [sched_req])

    expected = torch.cat(
        [
            full_embeds[8:10],
            torch.stack(
                [
                    torch.tensor([100.0, 101.0]),
                    torch.tensor([200.0, 201.0]),
                    torch.tensor([33.0, 44.0]),
                ]
            ),
        ],
        dim=0,
    )
    assert result is not None
    assert torch.equal(result.input_embeds, expected)
    assert len(sched_req.data.decode_input_embeds) == 3
    assert len(sched_req.data.pending_feedback_queue) == 0
    assert len(sched_req.data.pending_text_queue) == 0


def talker_seed_self(
    max_bs: int = 4,
    vocab: int = 8,
    device: torch.device | None = None,
) -> SimpleNamespace:
    """Minimal stand-in carrying only the buffers prepare_decode_buffers writes."""
    device = device or torch.device("cpu")
    fake = SimpleNamespace(
        repetition_mask=torch.zeros(max_bs, vocab, dtype=torch.bool, device=device),
        mask_set_value=torch.ones((), dtype=torch.bool, device=device),
        suppress_mask=torch.zeros(max_bs, vocab, dtype=torch.bool, device=device),
        suppress_token_cache={},
        suppress_token_ids_by_request={},
        repetition_penalties=torch.ones(max_bs, 1, device=device),
        sampling_temperatures=torch.ones(max_bs, 1, device=device),
        sampling_top_ps=torch.ones(max_bs, device=device),
        sampling_top_ks=torch.ones(max_bs, dtype=torch.long, device=device),
        sampling_min_ps=torch.zeros(max_bs, device=device),
        sampling_seeds=torch.zeros(max_bs, dtype=torch.long, device=device),
        predictor_temperatures=torch.ones(max_bs, dtype=torch.float32, device=device),
        predictor_top_ks=torch.ones(max_bs, dtype=torch.long, device=device),
        predictor_top_ps=torch.ones(max_bs, dtype=torch.float32, device=device),
        predictor_seeds=torch.zeros(max_bs, dtype=torch.long, device=device),
        predictor_step_positions=torch.zeros(max_bs, dtype=torch.long, device=device),
        predictor_has_sampled_rows=False,
        sampling_staging_cpu=torch.zeros(
            8,
            max_bs,
            dtype=torch.int64,
            device="cpu",
            pin_memory=device.type == "cuda",
        ),
        sampling_staging_gpu=torch.zeros(8, max_bs, dtype=torch.int64, device=device),
        sampling_staging_event=(torch.cuda.Event() if device.type == "cuda" else None),
        sampled_token_ids=torch.zeros(max_bs, dtype=torch.long, device=device),
        decode_prep_rids=None,
        decode_prep_out_lens=[],
        decode_prep_rep_rows=None,
    )
    fake.resolve_request_sampling_seed = Qwen3OmniTalker.resolve_request_sampling_seed
    fake.reuse_decode_buffers = Qwen3OmniTalker.reuse_decode_buffers.__get__(fake)
    fake.invalidate_decode_buffers = Qwen3OmniTalker.invalidate_decode_buffers.__get__(
        fake
    )
    return fake


def talker_seed_req(seed: int | None, rid: str) -> SimpleNamespace:
    sp = SimpleNamespace(
        repetition_penalty=1.0,  # keep rep/suppress branches off
        temperature=0.8,
        top_p=0.9,
        top_k=20,
        min_p=0.0,
        sampling_seed=seed,
    )
    req = SimpleNamespace(
        sampling_params=sp, output_ids=[], _codec_suppress_tokens=None, rid=rid
    )
    return SimpleNamespace(
        data=SimpleNamespace(
            req=req, suppress_tokens=None, code_predictor_do_sample=True
        )
    )


def test_talker_prepare_decode_buffers_unseeded_seed_is_rank_shared() -> None:
    # Unseeded rows must get a rank-shared (request-id-derived) seed, not
    # os.urandom, or TP ranks desync.
    from sglang_omni.sampling.seed import SAMPLING_SEED_MASK, derive_sampling_seed

    fake = talker_seed_self()
    seeded = talker_seed_req(123, "seeded")
    unseeded = talker_seed_req(None, "unseeded")
    out_of_range = talker_seed_req(0xFFFFFFFF, "oor")
    requests = [seeded, unseeded, out_of_range]

    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    seeds = fake.sampling_seeds

    assert int(seeds[0]) == 123
    assert seeded.data.req.sampling_params.sampling_seed == 123
    assert int(seeds[1]) == derive_sampling_seed("sglang-omni-unseeded-row", "unseeded")
    assert unseeded.data.req.sampling_params.sampling_seed is None  # not cached
    assert int(seeds[2]) == (0xFFFFFFFF & SAMPLING_SEED_MASK)
    assert out_of_range.data.req.sampling_params.sampling_seed == (
        0xFFFFFFFF & SAMPLING_SEED_MASK
    )

    # stable across decode steps
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    assert int(fake.sampling_seeds[1]) == derive_sampling_seed(
        "sglang-omni-unseeded-row", "unseeded"
    )


def talker_prep_req(
    rid: str,
    *,
    penalty: float = 1.0,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 20,
    min_p: float = 0.0,
    seed: int = 7,
    output_ids: list[int] | None = None,
    suppress: list[int] | None = None,
) -> SimpleNamespace:
    sp = SimpleNamespace(
        repetition_penalty=penalty,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        sampling_seed=seed,
    )
    req = SimpleNamespace(
        sampling_params=sp,
        output_ids=list(output_ids or []),
        _codec_suppress_tokens=None,
        rid=rid,
    )
    return SimpleNamespace(
        data=SimpleNamespace(
            req=req,
            suppress_tokens=list(suppress or []) or None,
            code_predictor_do_sample=True,
        )
    )


def test_talker_prepare_decode_buffers_steady_state_reuse() -> None:
    fake = talker_seed_self()
    requests = [
        talker_prep_req("a", penalty=1.5, output_ids=[2], suppress=[3]),
        talker_prep_req("b", penalty=1.0, output_ids=[4]),
    ]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)

    assert float(fake.repetition_penalties[0, 0]) == pytest.approx(1.5)
    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)
    assert float(fake.sampling_top_ps[0]) == pytest.approx(0.9)
    assert int(fake.sampling_top_ks[0]) == 20
    assert float(fake.sampling_min_ps[0]) == pytest.approx(0.0)
    assert bool(fake.repetition_mask[0, 2]) and bool(fake.suppress_mask[0, 3])
    assert not fake.repetition_mask[1].any()

    fake.sampling_temperatures[0, 0] = 123.0

    fake.sampled_token_ids[0] = 5
    fake.sampled_token_ids[1] = 6
    requests[0].data.req.output_ids.append(5)
    requests[1].data.req.output_ids.append(6)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)

    assert float(fake.sampling_temperatures[0, 0]) == 123.0
    assert bool(fake.repetition_mask[0, 2]) and bool(fake.repetition_mask[0, 5])
    assert not fake.repetition_mask[1].any()
    assert bool(fake.suppress_mask[0, 3])

    fresh = talker_seed_self()
    Qwen3OmniTalker.prepare_decode_buffers(fresh, requests)
    assert torch.equal(fake.repetition_mask, fresh.repetition_mask)
    assert torch.equal(fake.suppress_mask, fresh.suppress_mask)


SHARED_SUPPRESS_TOKEN_IDS = [1, 6, 7, 9, -2]


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                [
                    ("a", SHARED_SUPPRESS_TOKEN_IDS),
                    ("b", SHARED_SUPPRESS_TOKEN_IDS),
                    ("c", SHARED_SUPPRESS_TOKEN_IDS),
                    ("d", SHARED_SUPPRESS_TOKEN_IDS),
                ],
                [
                    ("e", SHARED_SUPPRESS_TOKEN_IDS),
                    ("f", SHARED_SUPPRESS_TOKEN_IDS),
                    ("g", SHARED_SUPPRESS_TOKEN_IDS),
                ],
            ],
            id="shared",
        ),
        pytest.param(
            [
                [
                    ("a", SHARED_SUPPRESS_TOKEN_IDS),
                    ("b", [2, 3]),
                    ("c", None),
                    ("d", SHARED_SUPPRESS_TOKEN_IDS),
                ],
                [("e", [2, 3]), ("f", SHARED_SUPPRESS_TOKEN_IDS), ("g", [4])],
            ],
            id="distinct",
        ),
        pytest.param(
            [
                [("a", SHARED_SUPPRESS_TOKEN_IDS), ("b", [2, 3]), ("c", None)],
                [("b", [2, 3]), ("d", [4]), ("a", SHARED_SUPPRESS_TOKEN_IDS)],
            ],
            id="kept-at-new-rows",
        ),
    ],
)
def test_talker_prepare_decode_buffers_masks_each_rows_own_suppress_set(
    steps: list[list[tuple[str, list[int] | None]]],
) -> None:
    vocab = 8
    fake = talker_seed_self(vocab=vocab)
    requests_by_id: dict[str, SimpleNamespace] = {}
    for step, rows in enumerate(steps):
        requests = [
            requests_by_id.setdefault(
                request_id, talker_prep_req(request_id, suppress=suppress)
            )
            for request_id, suppress in rows
        ]
        Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
        expected = torch.zeros(len(requests), vocab, dtype=torch.bool)
        for row, (_, suppress) in enumerate(rows):
            expected[row, [token for token in suppress or [] if 0 <= token < vocab]] = (
                True
            )
        assert torch.equal(fake.suppress_mask[: len(requests)], expected), step


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="sampling staging regression requires CUDA"
)
def test_talker_prepare_decode_buffers_cuda_matches_fresh_rebuild() -> None:
    device = torch.device("cuda")
    fake = talker_seed_self(device=device)
    requests = [
        talker_prep_req(
            "a",
            penalty=1.5,
            temperature=0.6,
            top_p=0.7,
            top_k=10,
            min_p=0.1,
            seed=11,
            output_ids=[2],
            suppress=[3],
        ),
        talker_prep_req(
            "b",
            temperature=0.75,
            top_p=0.85,
            top_k=15,
            min_p=0.05,
            seed=13,
            output_ids=[4],
        ),
    ]

    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampled_token_ids[:2] = torch.tensor([5, 6], device=device)
    requests[0].data.req.output_ids.append(5)
    requests[1].data.req.output_ids.append(6)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)

    requests = [
        talker_prep_req(
            "c",
            penalty=1.25,
            temperature=0.55,
            top_p=0.65,
            top_k=8,
            min_p=0.15,
            seed=17,
            output_ids=[1],
            suppress=[0, 7],
        ),
        talker_prep_req(
            "d",
            penalty=1.75,
            temperature=0.95,
            top_p=0.98,
            top_k=30,
            min_p=0.02,
            seed=19,
            output_ids=[3],
            suppress=[2],
        ),
    ]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampled_token_ids[:2] = torch.tensor([4, 5], device=device)
    requests[0].data.req.output_ids.append(4)
    requests[1].data.req.output_ids.append(5)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)

    fresh = talker_seed_self(device=device)
    Qwen3OmniTalker.prepare_decode_buffers(fresh, requests)
    torch.cuda.synchronize(device)

    for name in (
        "repetition_penalties",
        "sampling_temperatures",
        "sampling_top_ps",
        "sampling_top_ks",
        "sampling_min_ps",
        "sampling_seeds",
        "sampling_staging_cpu",
        "sampling_staging_gpu",
        "repetition_mask",
        "suppress_mask",
    ):
        torch.testing.assert_close(getattr(fake, name), getattr(fresh, name))


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="stream synchronization requires CUDA"
)
def test_talker_prepare_decode_buffers_do_not_synchronize() -> None:
    """Writing the repetition and suppress masks waited for every queued kernel of the talker's step."""
    device = torch.device("cuda")
    fake = talker_seed_self(device=device)
    requests = [
        talker_prep_req("a", penalty=1.5, output_ids=[2], suppress=[3]),
        talker_prep_req("b", penalty=1.5, output_ids=[4], suppress=[1]),
    ]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampled_token_ids[:2] = torch.tensor([5, 6], device=device)
    requests[0].data.req.output_ids.append(5)
    requests[1].data.req.output_ids.append(6)
    rebuilt = [
        talker_prep_req("c", penalty=1.25, output_ids=[1, 7], suppress=[3]),
        talker_prep_req("d", penalty=1.0, output_ids=[2], suppress=[1]),
    ]
    torch.cuda.synchronize(device)

    torch.cuda.set_sync_debug_mode("error")
    try:
        Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
        reused_mask = fake.repetition_mask[:2].clone()
        Qwen3OmniTalker.prepare_decode_buffers(fake, rebuilt)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    expected = torch.zeros(2, 8, dtype=torch.bool)
    expected[0, [2, 5]] = True
    expected[1, [4, 6]] = True
    assert torch.equal(reused_mask.cpu(), expected)
    fresh = talker_seed_self(device=device)
    Qwen3OmniTalker.prepare_decode_buffers(fresh, rebuilt)
    torch.testing.assert_close(fake.repetition_mask, fresh.repetition_mask)
    torch.testing.assert_close(fake.suppress_mask, fresh.suppress_mask)


def test_talker_prepare_decode_buffers_rebuild_triggers() -> None:
    def prepared() -> tuple[SimpleNamespace, list[SimpleNamespace]]:
        fake = talker_seed_self()
        requests = [
            talker_prep_req("a", penalty=1.5, output_ids=[2]),
            talker_prep_req("b", penalty=1.5, output_ids=[4]),
        ]
        Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
        fake.sampling_temperatures[0, 0] = 123.0
        return fake, requests

    def advance(requests: list[SimpleNamespace]) -> None:
        for sched_req in requests:
            sched_req.data.req.output_ids.append(5)

    fake, requests = prepared()
    advance(requests)
    Qwen3OmniTalker.prepare_decode_buffers(fake, list(reversed(requests)))
    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)

    fake, requests = prepared()
    advance(requests)
    requests[0].data.req.output_ids.append(6)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)


def test_talker_prefill_forward_invalidates_next_decode_reuse() -> None:
    class FakeForwardMode:
        def __init__(self, *, is_extend: bool) -> None:
            self.is_extend_value = is_extend

        def is_extend(self) -> bool:
            return self.is_extend_value

        def is_decode(self) -> bool:
            return not self.is_extend_value

    fake = talker_seed_self()
    requests = [talker_prep_req("a", penalty=1.5, output_ids=[2])]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampling_temperatures[0, 0] = 123.0
    fake.sampled_token_ids[0] = 3
    requests[0].data.req.output_ids.append(3)

    fake.uses_mrope = False
    fake.model = lambda **_: torch.zeros(1, 2)
    fake.manual_extend_logits = lambda hidden_states, forward_batch: SimpleNamespace(
        hidden_states=hidden_states
    )
    fake.manual_decode_logits = lambda hidden_states: SimpleNamespace(
        next_token_logits=torch.zeros(1, 8), hidden_states=hidden_states
    )
    fake.sample_decode_tokens = lambda logits, forward_batch: torch.tensor([4])
    fake.code_predictor_forward = lambda token_ids, hidden_states: None
    positions = torch.zeros(1, dtype=torch.long)
    extend_batch = SimpleNamespace(
        forward_mode=FakeForwardMode(is_extend=True),
        mrope_positions=None,
        positions=positions,
    )
    decode_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: False, is_decode=lambda: True),
        mrope_positions=None,
        positions=positions,
    )

    Qwen3OmniTalker.forward(
        fake,
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=positions,
        forward_batch=extend_batch,
        input_embeds=torch.zeros(1, 2),
        input_embeds_are_projected=True,
    )
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    Qwen3OmniTalker.forward(
        fake,
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=positions,
        forward_batch=decode_batch,
    )

    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)


def test_talker_samples_from_fp32_logits() -> None:
    """Both logits paths hand the sampler fp32, and the repetition penalty and the
    suppression run on it in fp32, as the reference samples."""
    fake = talker_seed_self(max_bs=2, vocab=4)
    head = nn.Linear(3, 4, bias=False).to(torch.bfloat16)
    fake.codec_head = lambda states: (head(states), None)
    fake.extend_last_index = lambda forward_batch, device: torch.tensor([1, 3])
    hidden = torch.randn(4, 3, dtype=torch.bfloat16)

    extend = Qwen3OmniTalker.manual_extend_logits(fake, hidden, SimpleNamespace())
    decode = Qwen3OmniTalker.manual_decode_logits(fake, hidden[:2])

    assert extend.next_token_logits.dtype == torch.float32
    assert decode.next_token_logits.dtype == torch.float32

    logits = torch.tensor([[2.0, -1.0, 0.5, 1.9], [0.1, 0.2, 0.3, -3.0]])
    fake.repetition_penalties[:2, 0] = torch.tensor([1.05, 2.0])
    fake.repetition_mask[0, 0] = True
    fake.repetition_mask[1, 3] = True
    fake.suppress_mask[1, 2] = True
    seen: dict[str, torch.Tensor] = {}

    def sampler(logits_output, *args):
        seen["logits"] = logits_output.next_token_logits.clone()
        return logits_output.next_token_logits.argmax(dim=-1)

    fake.sampler = sampler
    fake.build_static_sampling_info = lambda batch_size: None

    tokens = Qwen3OmniTalker.sample_decode_tokens(
        fake, logits, SimpleNamespace(positions=None)
    )

    expected = logits.double()
    expected[0, 0] /= 1.05
    expected[1, 3] *= 2.0
    expected[1, 2] = float("-inf")
    assert seen["logits"].dtype == torch.float32
    torch.testing.assert_close(seen["logits"].double(), expected, rtol=0, atol=1e-6)
    assert tokens.tolist() == [0, 1]


def test_talker_sampling_buffers_hold_values_bf16_rounds(monkeypatch) -> None:
    """A request's repetition penalty, temperature, top_p and min_p reach the talker's
    sampling buffers exactly, not rounded to the codec embedding's bf16."""
    vocab = 6

    class Stub(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

    class Backbone(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.codec_embedding = nn.Embedding(vocab, 4, dtype=torch.bfloat16)
            self.cp_enabled = False
            self.feedback_buffer = None
            self.feedback_mask = None
            self.layers = [SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=None))]

    class Predictor(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.model = SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            num_heads=1, num_kv_heads=1, head_dim=2
                        )
                    )
                ]
            )

    monkeypatch.setattr(talker_module, "Qwen3OmniMoeTalkerConfig", SimpleNamespace)
    monkeypatch.setattr(talker_module, "Qwen3OmniMoeTalkerTextModel", Backbone)
    monkeypatch.setattr(talker_module, "ResizeMLP", Stub)
    monkeypatch.setattr(talker_module, "ReplicatedLinear", Stub)
    monkeypatch.setattr(talker_module, "Qwen3OmniMoeTalkerCodePredictor", Predictor)
    monkeypatch.setattr(
        talker_module, "get_context", lambda: SimpleNamespace(server_args=None)
    )
    monkeypatch.setattr(
        talker_module,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=2),
    )
    monkeypatch.setattr(
        talker_module, "resolve_fused_predictor_layers", lambda *args: None
    )
    monkeypatch.setattr(
        talker_module, "supports_exact_add_rmsnorm", lambda *args: False
    )
    monkeypatch.setattr(
        Qwen3OmniTalker,
        "resolve_predictor_rope_store",
        staticmethod(lambda attention, *, device: False),
    )
    monkeypatch.setattr(
        Qwen3OmniTalker,
        "normalize_predictor_decode_graph_batch_sizes",
        staticmethod(lambda server_args, *, max_batch_size: ()),
    )
    talker = Qwen3OmniTalker(
        SimpleNamespace(
            thinker_hidden_size=4,
            num_code_groups=2,
            text_config=SimpleNamespace(
                intermediate_size=8, hidden_size=4, vocab_size=vocab
            ),
        )
    )
    request = talker_seed_req(seed=3, rid="r0")
    request.data.req.sampling_params.repetition_penalty = 1.05
    request.data.req.sampling_params.temperature = 0.9
    request.data.req.sampling_params.min_p = 0.05

    talker.prepare_decode_buffers([request])

    exact = torch.tensor([1.05, 0.9, 0.9, 0.05], dtype=torch.float32)
    held = torch.stack(
        [
            talker.repetition_penalties[0, 0],
            talker.sampling_temperatures[0, 0],
            talker.sampling_top_ps[0],
            talker.sampling_min_ps[0],
        ]
    )
    assert torch.equal(held, exact)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_talker_precompile_leaves_the_first_prefill_samples_nothing_to_compile() -> (
    None
):
    head = nn.Linear(4, 6, bias=False).to("cuda", torch.bfloat16)
    fake = SimpleNamespace(
        model=SimpleNamespace(
            codec_embedding=nn.Embedding(6, 4).to("cuda", torch.bfloat16)
        ),
        config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=6)),
        codec_head=lambda states: (head(states), None),
        extend_last_index=lambda forward_batch, device: (
            torch.cumsum(forward_batch.extend_seq_lens, 0) - 1
        ),
    )
    torch.compiler.reset()
    Qwen3OmniTalker.precompile_kernels_after_loading(fake)
    compiled = counters["stats"]["unique_graphs"]

    with DynamicGradMode():
        for rows in (1, 3):
            logits = Qwen3OmniTalker.manual_extend_logits(
                fake,
                torch.randn(2 * rows, 4, device="cuda", dtype=torch.bfloat16),
                SimpleNamespace(extend_seq_lens=torch.full((rows,), 2, device="cuda")),
            ).next_token_logits
            apply_scaling_penalties(logits, torch.full_like(logits, 1.05))
    assert counters["stats"]["unique_graphs"] == compiled


@pytest.mark.parametrize(("is_rocm", "expected"), [(True, False), (False, True)])
def test_qwen_predictor_decode_graph_skips_outer_sglang_capture_on_rocm(
    monkeypatch: pytest.MonkeyPatch, is_rocm: bool, expected: bool
) -> None:
    """SGLang's warmup forwards run inside model_capture_mode() before the
    stream capture starts; ROCm keeps the predictor eager there, CUDA does not."""
    monkeypatch.setattr(talker_module, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(talker_module.current_platform, "is_rocm", lambda: is_rocm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    talker = object.__new__(Qwen3OmniTalker)

    assert (
        talker.can_use_predictor_decode_graph(
            layer0_codes=SimpleNamespace(dtype=torch.int, is_cuda=True),
            talker_hidden=SimpleNamespace(is_cuda=True),
            seq_len=1,
        )
        is expected
    )


def test_partial_start_off_waits_for_the_stream_to_finish(monkeypatch) -> None:
    monkeypatch.setattr(OmniScheduler, "__init__", lambda self, *a, **k: None)
    scheduler = QwenTalkerScheduler(enable_partial_start=False)
    assert not scheduler.is_request_build_ready(
        make_payload(prefetched_chunks=[object()] * 10), pending_stream_done=False
    )
    assert not scheduler.should_recheck_deferred_request_on_stream_chunk("r", object())


def test_partial_start_default_keeps_configured_threshold(monkeypatch) -> None:
    monkeypatch.setattr(OmniScheduler, "__init__", lambda self, *a, **k: None)
    scheduler = QwenTalkerScheduler(
        enable_partial_start=True, partial_start_min_chunks=5
    )
    assert not scheduler.is_request_build_ready(
        make_payload(prefetched_chunks=[object()]), pending_stream_done=False
    )


def test_sample_codebook_tokens_greedy_sampled_and_mixed_batches() -> None:
    """Greedy rows match argmax, sampled rows obey top-k/top-p and seed/position, and mixed batches match single-row results."""
    torch.manual_seed(0)
    logits = torch.randn(2, 128, dtype=torch.float32)
    logits[0, 5] = float("nan")
    logits[0, 12] = float("nan")
    logits[1, :3] = torch.tensor([10.0, 9.8, 9.6])

    greedy_only = sample_codebook_tokens(
        logits[0:1],
        top_ks=torch.tensor([1], dtype=torch.long),
        top_ps=torch.tensor([1.0], dtype=torch.float32),
        seeds=torch.tensor([42], dtype=torch.long),
        positions=torch.tensor([0], dtype=torch.long),
        max_top_k=CODE_PREDICTOR_TOP_K,
    )
    assert greedy_only.tolist() == [5]

    sampled_row_a = sample_codebook_tokens(
        logits[1:2],
        top_ks=torch.tensor([CODE_PREDICTOR_TOP_K], dtype=torch.long),
        top_ps=torch.tensor([CODE_PREDICTOR_TOP_P], dtype=torch.float32),
        seeds=torch.tensor([7], dtype=torch.long),
        positions=torch.tensor([3], dtype=torch.long),
        max_top_k=CODE_PREDICTOR_TOP_K,
    )
    sampled_row_a_repeat = sample_codebook_tokens(
        logits[1:2],
        top_ks=torch.tensor([CODE_PREDICTOR_TOP_K], dtype=torch.long),
        top_ps=torch.tensor([CODE_PREDICTOR_TOP_P], dtype=torch.float32),
        seeds=torch.tensor([7], dtype=torch.long),
        positions=torch.tensor([3], dtype=torch.long),
        max_top_k=CODE_PREDICTOR_TOP_K,
    )
    assert sampled_row_a.tolist() == sampled_row_a_repeat.tolist()

    mixed = sample_codebook_tokens(
        logits,
        top_ks=torch.tensor([1, CODE_PREDICTOR_TOP_K], dtype=torch.long),
        top_ps=torch.tensor([1.0, CODE_PREDICTOR_TOP_P], dtype=torch.float32),
        seeds=torch.tensor([7, 7], dtype=torch.long),
        positions=torch.tensor([3, 3], dtype=torch.long),
        max_top_k=CODE_PREDICTOR_TOP_K,
    )
    assert mixed.tolist() == [5, sampled_row_a[0].item()]

    draws_across_positions = [
        sample_codebook_tokens(
            torch.linspace(1.0, -1.0, 128, dtype=torch.float32).unsqueeze(0),
            top_ks=torch.tensor([CODE_PREDICTOR_TOP_K], dtype=torch.long),
            top_ps=torch.tensor([CODE_PREDICTOR_TOP_P], dtype=torch.float32),
            seeds=torch.tensor([11], dtype=torch.long),
            positions=torch.tensor([step_index], dtype=torch.long),
            max_top_k=CODE_PREDICTOR_TOP_K,
        ).item()
        for step_index in range(15)
    ]
    assert len(set(draws_across_positions)) > 1
    assert all(0 <= code < 50 for code in draws_across_positions)


def test_cp_sampling_follows_talker_temperature() -> None:
    """Talker temperature > 0 (even when thinker temperature is 0) enables sampled CP with derived child seeds; temperature == 0 stays greedy."""
    fake = talker_seed_self(max_bs=4)
    sampled_req = talker_seed_req(seed=0, rid="sampled-req")
    sampled_req.data.req.sampling_params.temperature = 0.9
    sampled_req.data.req.sampling_params.top_k = 1
    sampled_req.data.code_predictor_do_sample = True
    greedy_req = talker_seed_req(seed=0, rid="greedy-req")
    greedy_req.data.req.sampling_params.temperature = 1.0
    greedy_req.data.req.sampling_params.top_k = 1
    greedy_req.data.code_predictor_do_sample = False

    Qwen3OmniTalker.prepare_prefill_predictor_buffers(
        fake,
        [sampled_req, greedy_req],
        SimpleNamespace(extend_prefix_lens_cpu=[10, 4], extend_seq_lens_cpu=[5, 3]),
    )
    assert fake.predictor_top_ks[:2].tolist() == [CODE_PREDICTOR_TOP_K, 1]
    assert fake.predictor_top_ps[:2].tolist() == pytest.approx(
        [CODE_PREDICTOR_TOP_P, 1.0]
    )
    assert fake.predictor_seeds[0].item() != 0
    assert fake.predictor_seeds[0].item() == fake.predictor_seeds[1].item()
    assert fake.predictor_step_positions[:2].tolist() == [14, 6]

    fake.predictor_top_ks.zero_()
    fake.predictor_top_ps.zero_()
    fake.predictor_seeds.zero_()
    Qwen3OmniTalker.prepare_decode_buffers(fake, [sampled_req, greedy_req])
    assert fake.predictor_top_ks[:2].tolist() == [CODE_PREDICTOR_TOP_K, 1]
    assert fake.predictor_top_ps[:2].tolist() == pytest.approx(
        [CODE_PREDICTOR_TOP_P, 1.0]
    )
    assert fake.predictor_seeds[0].item() != 0

    fake.uses_mrope = False
    fake.model = lambda **_: torch.zeros(2, 2)
    fake.manual_decode_logits = lambda hidden_states: SimpleNamespace(
        next_token_logits=torch.zeros(2, 8), hidden_states=hidden_states
    )
    fake.sample_decode_tokens = lambda logits, forward_batch: torch.tensor([3, 4])
    fake.code_predictor_forward = lambda token_ids, hidden_states: None
    decode_positions = torch.tensor([15, 7], dtype=torch.long)
    Qwen3OmniTalker.forward(
        fake,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=decode_positions,
        forward_batch=SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend=lambda: False, is_decode=lambda: True
            ),
            mrope_positions=None,
            positions=decode_positions,
        ),
    )
    assert fake.predictor_step_positions[:2].tolist() == [15, 7]


def test_thinker_greedy_uses_default_talker_temperature_for_code_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thinker temperature=0 leaves talker at default 0.9 so CP still samples; explicit talker_temperature=0 keeps CP greedy."""
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.request_builders.TalkerPrefillBuilder",
        lambda **kwargs: SimpleNamespace(
            codec_bos_id=kwargs["codec_bos_id"],
            build_prompt_prefill=lambda payload, chunks, thinker_done: {
                "input_embeds": torch.zeros(2, 4),
                "input_ids": torch.tensor([1, 2], dtype=torch.long),
                "pending_text_queue": None,
                "tts_pad_embed": torch.zeros(4),
                "tts_eos_embed": torch.zeros(4),
                "prompt_model_inputs": {},
            },
            append_text_chunk=lambda req_data, item: None,
            mark_thinker_done=lambda req_data: None,
        ),
    )
    request_builder, _, _, _ = make_talker_scheduler_adapters(
        tokenizer=FakeQwenTokenizer(),
        codec_vocab_size=3072,
        model=SimpleNamespace(config=SimpleNamespace(codec_eos_token_id=2150)),
        model_path="dummy",
        thinker_config=None,
    )
    default_talker_payload = SimpleNamespace(
        request_id="req-thinker-greedy",
        request=SimpleNamespace(params={"temperature": 0.0, "seed": 0}),
        prefetched_chunks=[SimpleNamespace()],
        prefetched_stream_done=True,
        data={},
    )
    greedy_talker_payload = SimpleNamespace(
        request_id="req-talker-greedy",
        request=SimpleNamespace(
            params={"temperature": 0.0, "talker_temperature": 0.0, "seed": 0}
        ),
        prefetched_chunks=[SimpleNamespace()],
        prefetched_stream_done=True,
        data={},
    )
    sampled_sched_req = SimpleNamespace(data=request_builder(default_talker_payload))
    greedy_sched_req = SimpleNamespace(data=request_builder(greedy_talker_payload))
    assert sampled_sched_req.data.req.sampling_params.temperature == pytest.approx(0.9)
    assert greedy_sched_req.data.req.sampling_params.top_k == 1

    fake = talker_seed_self(max_bs=4)
    Qwen3OmniTalker.prepare_prefill_predictor_buffers(
        fake, [sampled_sched_req, greedy_sched_req], None
    )
    assert fake.predictor_top_ks[:2].tolist() == [CODE_PREDICTOR_TOP_K, 1]
    assert fake.predictor_top_ps[:2].tolist() == pytest.approx(
        [CODE_PREDICTOR_TOP_P, 1.0]
    )
    fake.predictor_top_ks.zero_()
    fake.predictor_top_ps.zero_()
    Qwen3OmniTalker.prepare_decode_buffers(fake, [sampled_sched_req, greedy_sched_req])
    assert fake.predictor_top_ks[:2].tolist() == [CODE_PREDICTOR_TOP_K, 1]
    assert fake.predictor_top_ps[:2].tolist() == pytest.approx(
        [CODE_PREDICTOR_TOP_P, 1.0]
    )


def test_session_talker_adapter_sets_code_predictor_do_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session talker build sets code_predictor_do_sample from talker_temperature before normalize()."""
    prefill_builder = SimpleNamespace(
        codec_bos_id=2149,
        build_prompt_prefill=lambda payload, chunks, thinker_done: {
            "input_embeds": torch.zeros(2, 4),
            "input_ids": torch.tensor([1, 2], dtype=torch.long),
            "pending_text_queue": None,
            "tts_pad_embed": torch.zeros(4),
            "tts_eos_embed": torch.zeros(4),
            "prompt_model_inputs": {},
        },
    )
    adapter = QwenTalkerSessionAdapter(
        prefill_builder=prefill_builder,
        tokenizer=FakeQwenTokenizer(),
        codec_vocab_size=3072,
        codec_eos_id=2150,
        thinker_config=SimpleNamespace(
            audio_token_id=1, image_token_id=2, video_token_id=3
        ),
    )
    adapter.outbox = RecordingOutbox()
    session_id = SessionIdentity("s0")
    chunk = TimedChunk("audio", 0, 0, 0, {}, turn=0)
    sampled_payload = StagePayload(
        request_id="sess-sampled",
        request=OmniRequest(
            inputs=[],
            params={
                "temperature": 0.0,
                "talker_temperature": 0.9,
                "talker_top_k": 1,
                "talker_top_p": 1.0,
                "talker_repetition_penalty": 1.05,
                "talker_max_new_tokens": 64,
                "seed": 0,
            },
        ),
        data={},
    )
    greedy_payload = StagePayload(
        request_id="sess-greedy",
        request=OmniRequest(
            inputs=[],
            params={
                "temperature": 0.0,
                "talker_temperature": 0.0,
                "talker_top_k": 50,
                "talker_top_p": 1.0,
                "talker_repetition_penalty": 1.05,
                "talker_max_new_tokens": 64,
                "seed": 0,
            },
        ),
        data={},
    )
    for payload in (sampled_payload, greedy_payload):
        payload.prefetched_chunks = [SimpleNamespace(metadata={"token_id": 1})]
        payload.prefetched_stream_done = True
    monkeypatch.setattr(adapter, "take_thinker_truncation", lambda payload: False)
    sampled_data = adapter.build(session_id, chunk, sampled_payload)
    greedy_data = adapter.build(session_id, chunk, greedy_payload)
    assert sampled_data.code_predictor_do_sample is True
    assert greedy_data.code_predictor_do_sample is False


def test_sample_codebook_topk_topp_distribution() -> None:
    """Sampling matches HF TopKLogitsWarper + TopPLogitsWarper and never picks truncated tokens."""
    vocab = 80
    torch.manual_seed(42)
    base_logits = torch.linspace(2.5, -4.0, vocab, dtype=torch.float32)
    perm = torch.randperm(vocab)
    logits = base_logits[perm]

    top_k = 50
    top_p = 0.8
    dummy_input_ids = torch.zeros((1, 1), dtype=torch.long)
    warped = TopPLogitsWarper(top_p=top_p)(
        dummy_input_ids,
        TopKLogitsWarper(top_k=top_k)(dummy_input_ids, logits.unsqueeze(0).clone()),
    )[0]
    theo = torch.softmax(warped.to(torch.float64), dim=-1)
    allowed_mask = torch.isfinite(warped)

    n_samples = 16384
    logits_batch = logits.unsqueeze(0).expand(n_samples, vocab).contiguous()
    top_ks = torch.full((n_samples,), top_k, dtype=torch.int32)
    top_ps = torch.full((n_samples,), top_p, dtype=torch.float32)
    seeds = torch.arange(n_samples, dtype=torch.int64) + 1000
    positions = (torch.arange(n_samples, dtype=torch.int64) * 7) % 128

    sampled = sample_codebook_tokens(
        logits_batch,
        top_ks=top_ks,
        top_ps=top_ps,
        seeds=seeds,
        positions=positions,
        max_top_k=top_k,
    )
    assert sampled.shape == (n_samples,)
    assert bool(allowed_mask[sampled].all()), "Truncated tokens must never be sampled"

    counts = torch.bincount(sampled, minlength=vocab).to(torch.float64)
    empirical = counts / float(n_samples)
    tvd = 0.5 * float(torch.abs(empirical - theo).sum())
    assert tvd < 0.03, f"Total variation distance {tvd:.4f} exceeds 0.03"


def test_reuse_counts_the_in_flight_token_once() -> None:
    fake = talker_seed_self()
    requests = [
        talker_prep_req("a", penalty=1.5, output_ids=[2]),
        talker_prep_req("b", penalty=1.5, output_ids=[4]),
    ]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampling_temperatures[0, 0] = 123.0

    # The next launch runs before the step above resolves: the same
    # output_ids and one token in flight per row, so the buffers are reused.
    unresolved = {"a": 0, "b": 1}
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == 123.0

    # One step later the older in-flight token has resolved: reused again.
    for request in requests:
        request.data.req.output_ids.append(5)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == 123.0

    # A row whose history grew by more than one token rebuilds the buffers.
    requests[0].data.req.output_ids += [6, 7]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)


def test_rebuild_masks_the_in_flight_token() -> None:
    fake = talker_seed_self(vocab=8)
    requests = [talker_prep_req("a", penalty=1.5, output_ids=[2])]
    fake.sampled_token_ids[0] = 6
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, {"a": 0})

    assert fake.repetition_mask[0].nonzero().flatten().tolist() == [2, 6]
