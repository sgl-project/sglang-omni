# SPDX-License-Identifier: Apache-2.0
"""Public talker contract: condition embeddings, prefill CUDA graph wiring, and the session history rollover past the talker context."""

from __future__ import annotations

import os
from collections.abc import Callable
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.memory_pool import (
    KVWriteLoc,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_attn_backend,
)
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.session.session_controller import SessionController
from torch import nn

from sglang_omni.models.minicpm_o import stages
from sglang_omni.models.minicpm_o.components import npu_talker_attention
from sglang_omni.models.minicpm_o.components.npu_talker_attention import (
    TalkerPagedAttention,
    paged_mtp_attention_decode,
)
from sglang_omni.models.minicpm_o.components.sglang_talker import (
    MiniCPMOTalkerForCausalLM,
    MiniCPMTTSProjector,
)
from sglang_omni.models.minicpm_o.talker_model_runner import MiniCPMOTalkerModelRunner
from sglang_omni.models.minicpm_o.talker_request import (
    codec_stream_output,
    make_talker_scheduler_adapters,
)
from sglang_omni.models.minicpm_o.talker_session import (
    TALKER_TOKENS_PER_UNIT,
    TalkerAdapter,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import RequestOutput, SpecTokensDetailsDict

HIDDEN = 8
LLM_DIM = 16
NUM_TEXT = 20
TEXT_EOS = 5
AUDIO_BOS = 6
NUM_AUDIO_TOKENS = 64
CODEC_EOS = NUM_AUDIO_TOKENS - 1
IDENTITY = SessionIdentity("talker")
CONDITIONS_PER_UNIT = 5
UNIT_COUNT = 12
TURN_END_UNIT = 10
TALKER_MAX_REQUEST_LENGTH = 200
TALKER_CONTEXT_LENGTH = 256
KV_POOL_TOKENS = 1024


def bare_model(*, o5_5: bool = False) -> MiniCPMOTalkerForCausalLM:
    model = object.__new__(MiniCPMOTalkerForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(text_model_type="qwen3_5_moe_text" if o5_5 else None)
    model.text_eos_token_id = TEXT_EOS
    model.audio_bos_token_id = AUDIO_BOS
    model.normalize_projected_hidden = True
    model.emb_text = nn.Embedding(NUM_TEXT, HIDDEN)
    model.projector_semantic = MiniCPMTTSProjector(LLM_DIM, HIDDEN)
    return model


@pytest.mark.parametrize(
    "device_lengths, graph_mode, mode",
    [
        (False, True, ForwardMode.DECODE),
        (True, False, ForwardMode.DECODE),
        (True, True, ForwardMode.TARGET_VERIFY),
    ],
)
def test_talker_preserves_native_attention_outside_device_length_graph(
    device_lengths: bool, graph_mode: bool, mode: ForwardMode
) -> None:
    model = bare_model()
    model.use_device_lengths = device_lengths
    model.emb_code = nn.Embedding(8, HIDDEN)
    model.head_code = nn.Identity()
    native = SimpleNamespace(graph_mode=graph_mode)

    def decode(
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> torch.Tensor:
        assert get_attn_backend() is native
        return input_embeds

    model.llama = SimpleNamespace(model=decode)
    ids = torch.tensor([3, 4])
    with forward_context(ForwardContext(attn_backend=native)):
        result = model(ids, torch.arange(2), SimpleNamespace(forward_mode=mode))
    torch.testing.assert_close(result.next_token_logits, model.emb_code(ids))


def test_talker_decode_graph_writes_kv_and_scopes_paged_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = bare_model()
    model.use_device_lengths = True
    model.emb_code = nn.Embedding(NUM_AUDIO_TOKENS, HIDDEN)
    model.head_code = nn.Identity()
    layer = RadixAttention(1, HIDDEN, HIDDEN**-0.5, 1, layer_id=0)
    cache_locations = torch.tensor([0, 3])
    key_cache = torch.zeros(4, 1, HIDDEN)
    value_cache = torch.zeros_like(key_cache)

    def write_cache(
        attention_layer: RadixAttention,
        locations: KVWriteLoc,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        assert attention_layer is layer
        key_cache[locations.loc] = keys
        value_cache[locations.loc] = values

    pool = SimpleNamespace(
        set_kv_buffer=write_cache,
        get_key_buffer=lambda layer_id: key_cache,
        get_value_buffer=lambda layer_id: value_cache,
    )
    sequence_lengths = torch.tensor([1, 2])
    native = SimpleNamespace(
        graph_mode=True,
        token_to_kv_pool=pool,
        req_to_token_pool=None,
        page_size=2,
        max_context_len=2,
        forward_metadata=SimpleNamespace(
            block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
            seq_lens=sequence_lengths,
        ),
    )
    paged_kernel = Mock(side_effect=lambda **kwargs: value_cache[cache_locations])
    monkeypatch.setattr(
        npu_talker_attention, "paged_mtp_attention_decode", paged_kernel
    )

    def decode(
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> torch.Tensor:
        return layer(input_embeds, input_embeds, input_embeds + 1, forward_batch)

    model.llama = SimpleNamespace(model=decode)
    ids = torch.tensor([3, 4])
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE, out_cache_loc=cache_locations
    )
    with forward_context(ForwardContext(attn_backend=native)):
        result = model(ids, torch.arange(2), batch)
        assert get_attn_backend() is native

    paged_kernel.assert_called_once()
    torch.testing.assert_close(
        paged_kernel.call_args.kwargs["seq_lens"], sequence_lengths.int()
    )
    torch.testing.assert_close(key_cache[cache_locations, 0], model.emb_code(ids))
    torch.testing.assert_close(result.next_token_logits, model.emb_code(ids) + 1)


@pytest.mark.accelerator
def test_npu_talker_graph_refreshes_page_rows_and_lengths() -> None:
    if paged_mtp_attention_decode is None or not torch.npu.is_available():
        pytest.skip("Needs Ascend and the paged attention kernel")
    else:
        pass
    device = torch.device("npu", torch.npu.current_device())
    generator = torch.Generator().manual_seed(42)
    keys, values = torch.randn(2, 6, 128, 12, 64, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    pool = SimpleNamespace(
        get_key_buffer=lambda index: keys,
        get_value_buffer=lambda index: values,
    )
    layer = SimpleNamespace(
        tp_q_head_num=12, tp_k_head_num=12, qk_head_dim=64, scaling=0.125, layer_id=0
    )
    tables = torch.tensor([[0, 1], [2, 3]], device=device, dtype=torch.int32)
    lengths = torch.zeros(2, device=device, dtype=torch.int64)
    backend = SimpleNamespace(
        token_to_kv_pool=pool,
        req_to_token_pool=None,
        page_size=128,
        max_context_len=4096,
        forward_metadata=SimpleNamespace(block_tables=tables, seq_lens=lengths),
    )
    query = torch.randn(2, 12, 64, generator=generator).to(keys)

    def decode() -> torch.Tensor:
        attention = TalkerPagedAttention(backend, 2)
        return attention.forward(query, None, None, layer, None, False).view_as(query)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            decode()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = decode()
    for pages, sizes in [([[0, 1], [2, 3]], [1, 0]), ([[3, 4], [5, 0]], [129, 127])]:
        tables.copy_(torch.tensor(pages, dtype=torch.int32))
        lengths.copy_(torch.tensor(sizes))
        graph.replay()
        torch.testing.assert_close(captured, decode(), rtol=0, atol=0)
        for row, size in enumerate(sizes):
            if size == 0:
                continue
            else:
                pass
            page = pages[row]
            key = keys.cpu()[page].flatten(0, 1)[:size].float()
            value = values.cpu()[page].flatten(0, 1)[:size].float()
            scores = (query[row].cpu().float() * key).sum(-1) * layer.scaling
            reference = (scores.softmax(0).unsqueeze(-1) * value).sum(0)
            torch.testing.assert_close(
                captured[row].cpu().float(), reference, rtol=0.01, atol=0.002
            )


def test_condition_matches_reference_math():
    model = bare_model()
    tokens = torch.tensor([3, 7, 1], dtype=torch.long)
    hidden = torch.randn(3, LLM_DIM)

    condition = model.build_condition_embeddings(tokens, hidden)

    # reference: emb_text(t) + l2norm(projector(h)), then [text_eos, audio_bos]
    ref = model.emb_text(tokens) + F.normalize(
        model.projector_semantic(hidden), p=2, dim=-1
    )
    boundary = model.emb_text(torch.tensor([TEXT_EOS, AUDIO_BOS]))
    torch.testing.assert_close(condition, torch.cat([ref, boundary], dim=0))
    assert condition.shape == (5, HIDDEN)


def test_condition_empty_span_is_boundary_only():
    model = bare_model()
    condition = model.build_condition_embeddings(
        torch.empty(0, dtype=torch.long), torch.empty(0, LLM_DIM)
    )
    boundary = model.emb_text(torch.tensor([TEXT_EOS, AUDIO_BOS]))
    torch.testing.assert_close(condition, boundary)


def test_condition_length_mismatch_raises():
    model = bare_model()
    with pytest.raises(ValueError, match="length mismatch"):
        model.build_condition_embeddings(torch.tensor([1, 2]), torch.randn(3, LLM_DIM))


def test_prefill_graphs_resolve_the_talker_decoder():
    model = bare_model()
    model.llama = SimpleNamespace(model=nn.Identity())
    assert resolve_language_model(model) is model.llama.model


@pytest.mark.parametrize(
    (
        "server_args_overrides",
        "is_cuda",
        "session_mode",
        "backend",
        "operator_selected",
    ),
    [
        ({}, True, False, "breakable", False),
        ({}, True, True, "breakable", False),
        ({"cuda_graph_backend_prefill": "disabled"}, True, False, "disabled", True),
        ({"cuda_graph_backend_prefill": "disabled"}, True, True, "disabled", True),
        ({}, False, False, "disabled", False),
    ],
)
@pytest.mark.parametrize("async_override", [None, False, True])
def test_talker_stage_defaults_breakable_prefill_graphs_on_nvidia(
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
    is_cuda: bool,
    session_mode: bool,
    backend: str,
    operator_selected: bool,
    async_override: bool | None,
) -> None:
    built: dict[str, object] = {}
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(current_platform, "enable_talker_graph", lambda: True)
    monkeypatch.setattr(
        stages, "resolve_concrete_device", lambda device, gpu_id: torch.device("cpu")
    )
    monkeypatch.setattr(stages, "register_minicpm_o_hf_config", lambda: None)
    monkeypatch.setattr(
        stages,
        "build_sglang_server_args",
        lambda model_path, context_length, **overrides: built.update(overrides),
    )
    monkeypatch.setattr(
        stages,
        "resolved_view",
        lambda server_args: SimpleNamespace(
            mem_fraction_static=0.5, max_running_requests=32, max_total_tokens=None
        ),
    )
    monkeypatch.setattr(stages, "validate_generation_batch_policy", lambda **_: None)
    monkeypatch.setattr(stages, "avail_gpu_mem", lambda gpu_id: 0)
    monkeypatch.setattr(
        stages,
        "create_talker_scheduler",
        lambda server_args, gpu_id, **kwargs: built.update(scheduler=kwargs),
    )

    stages.create_sglang_talker_executor_from_config(
        "model",
        server_args_overrides=server_args_overrides,
        session_mode=session_mode,
        **({} if async_override is None else {"enable_async_decode": async_override}),
    )

    assert built["cuda_graph_backend_prefill"] == backend
    if session_mode:
        assert (
            max(built["cuda_graph_bs_prefill"])
            == stages.DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
        )
    else:
        assert (
            max(built["cuda_graph_bs_prefill"])
            == stages.TALKER_PREFILL_CUDA_GRAPH_MAX_TOKENS
        )
    assert built["scheduler"]["operator_selected_prefill_backend"] is operator_selected
    assert built["scheduler"]["enable_async_decode"] is (
        True if async_override is None else async_override
    )


@pytest.mark.parametrize("load_fails", [False, True])
def test_talker_removes_its_draft_copy_once_the_draft_has_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path, load_fails: bool
) -> None:
    copy = TemporaryDirectory(dir=tmp_path)
    seen: dict[str, bool] = {}

    def prepare(model_path, overrides, *, session_mode):
        overrides["speculative_draft_model_path"] = copy.name
        return 16, copy

    def load(server_args, gpu_id, **kwargs):
        seen["copy_while_loading"] = os.path.isdir(copy.name)
        if load_fails:
            raise RuntimeError("load failed")
        else:
            return "scheduler"

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "enable_talker_graph", lambda: True)
    monkeypatch.setattr(
        stages, "resolve_concrete_device", lambda device, gpu_id: torch.device("cpu")
    )
    monkeypatch.setattr(stages, "register_minicpm_o_hf_config", lambda: None)
    monkeypatch.setattr(stages, "prepare_talker_draft", prepare)
    monkeypatch.setattr(
        stages, "build_sglang_server_args", lambda model_path, context_length, **_: None
    )
    monkeypatch.setattr(
        stages,
        "resolved_view",
        lambda server_args: SimpleNamespace(
            mem_fraction_static=0.5, max_running_requests=32, max_total_tokens=None
        ),
    )
    monkeypatch.setattr(stages, "validate_generation_batch_policy", lambda **_: None)
    monkeypatch.setattr(stages, "avail_gpu_mem", lambda gpu_id: 0)
    monkeypatch.setattr(stages, "create_talker_scheduler", load)
    overrides = {"speculative_algorithm": "DSPARK", "speculative_draft_model_path": "x"}

    if load_fails:
        with pytest.raises(RuntimeError, match="load failed"):
            stages.create_sglang_talker_executor_from_config(
                "model", server_args_overrides=overrides
            )
    else:
        stages.create_sglang_talker_executor_from_config(
            "model", server_args_overrides=overrides
        )

    assert seen["copy_while_loading"]
    assert not os.path.exists(copy.name)


@pytest.mark.parametrize("sampling_backend", [None, "flashinfer"])
def test_talker_speculation_rejects_other_sampling_backends_before_loading(
    sampling_backend: str | None,
) -> None:
    overrides = {
        "speculative_algorithm": "DSPARK",
        "speculative_draft_model_path": "missing-draft",
        "sampling_backend": sampling_backend,
    }

    with pytest.raises(ValueError, match="requires the pytorch sampling backend"):
        stages.prepare_talker_draft("missing-target", overrides, session_mode=False)


def talker_adapters(
    model: MiniCPMOTalkerForCausalLM,
) -> tuple[
    Callable[[StagePayload], SGLangARRequestData],
    Callable[[SGLangARRequestData], StagePayload],
]:
    return make_talker_scheduler_adapters(
        model=model,
        codec_vocab_size=NUM_AUDIO_TOKENS,
        codec_eos_id=CODEC_EOS,
        tts_bos_token_id=30,
        tts_eos_token_id=31,
    )


def talker_payload(hidden: torch.Tensor, *, stream: bool = True) -> StagePayload:
    tokens = [11, 12][: len(hidden)]
    return StagePayload(
        "speech",
        OmniRequest(inputs=None, params={"stream": stream}),
        {
            "prompt": {"input_ids": [30, *tokens, 31], "known_tts_output_ids": tokens},
            "thinker_out": {"extra_model_outputs": {"hidden_states_seq": hidden}},
        },
    )


@pytest.mark.parametrize("stream", [False, True])
def test_talker_condition_and_codec_stop_at_first_eos(stream: bool) -> None:
    model = bare_model()
    build, adapt = talker_adapters(model)
    hidden = torch.randn(2, LLM_DIM, requires_grad=True)
    payload = talker_payload(hidden, stream=stream)
    with torch.no_grad():
        expected = model.build_condition_embeddings(torch.tensor([11, 12]), hidden)
    with torch.enable_grad():
        request = build(payload)
    assert not request.prefill_input_embeds.requires_grad
    torch.testing.assert_close(request.prefill_input_embeds, expected, rtol=0, atol=0)

    request.output_ids = [7, CODEC_EOS, 8]
    request.finish_reason = "stop"
    details = SpecTokensDetailsDict(
        spec_accept_length=2.0,
        spec_num_correct_drafts=1,
        spec_verify_ct=1,
        spec_correct_drafts_histogram=[0, 1],
    )
    request.spec_tokens_details = details
    packets = [
        packet
        for token in (None, *request.output_ids)
        for packet in codec_stream_output(
            "speech", request, RequestOutput("speech", token)
        )
    ]
    result = adapt(request).data["engine_outputs"]["talker"]
    if stream:
        (packet,) = packets
        assert packet.target == "code2wav" and packet.data.tolist() == [7]
        assert packet.metadata == {"modality": "audio_codes", "stream": True}
        assert result == {
            "codec_count": 1,
            "speech_input_tokens": 2,
            "finish_reason": "stop",
            "spec_tokens_details": details,
        }
    else:
        assert packets == [] and result["codec_tokens"].tolist() == [7]
        payload.request.params["talker_min_new_tokens"] = -1
        with pytest.raises(ValueError, match="talker_min_new_tokens"):
            build(payload)
        extra = payload.data["thinker_out"]["extra_model_outputs"]
        assert extra["hidden_states_seq"] is hidden


def test_empty_speech_span_discards_the_engine_step() -> None:
    build, adapt = talker_adapters(bare_model())
    request = build(talker_payload(torch.empty(0, LLM_DIM)))
    request.output_ids = [7]
    assert codec_stream_output("speech", request, RequestOutput("speech", 7)) == []
    commit = adapt(request).data["engine_outputs"]["talker"]
    assert commit["codec_count"] == commit["speech_input_tokens"] == 0


class TalkerSessionScheduler:
    """The bridge's scheduler surface over real SGLang session, request-row and KV pools."""

    def __init__(self) -> None:
        self.req_to_token_pool = ReqToTokenPool(
            size=1,
            max_context_len=TALKER_CONTEXT_LENGTH,
            device="cpu",
            enable_memory_saver=False,
        )
        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=KV_POOL_TOKENS,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=MHATokenToKVPool(
                size=KV_POOL_TOKENS,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=HIDDEN,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            ),
            need_sort=False,
        )
        storage = kv_storage_of(
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            shape=StaticPoolShape(
                has_window=False,
                has_state=False,
                token_capacity=self.token_to_kv_pool_allocator.size,
                window=None,
                checkpoint_interval=None,
            ),
        )
        self.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=1,
                enable_kv_cache_events=False,
                eviction_policy="lru",
                tree_slots=storage.tree_slots(),
            )
        )
        self.session_controller = SessionController(self.tree_cache)
        self.model_config = SimpleNamespace(vocab_size=NUM_AUDIO_TOKENS)
        self.waiting_queue: list[Req] = []
        self.chunked_req: Req | None = None
        self.max_running_requests = 1
        self.max_req_len = TALKER_MAX_REQUEST_LENGTH

    def synchronize_launched_decode(self) -> None:
        pass

    def resolve_pending_async(self) -> None:
        pass

    def run(self, request: Req, codec_tokens: list[int]) -> None:
        """Prefill and decode one request on the pools as SGLang does, then release it."""
        request.init_next_round_input(self.tree_cache)
        if request.kv.holds_kv:
            pass
        else:
            self.req_to_token_pool.alloc([request])
        reused_length = request.prefix_len
        kv_length = len(request.full_untruncated_fill_ids) + len(codec_tokens) - 1
        slots = self.token_to_kv_pool_allocator.alloc(kv_length - reused_length)
        self.req_to_token_pool.req_to_token[
            request.kv.req_pool_idx, reused_length:kv_length
        ] = slots.to(torch.int32)
        request.kv.kv_allocated_len = kv_length
        request.kv.kv_committed_len = kv_length
        self.tree_cache.maybe_hand_to_session(request)
        request.output_ids.extend(codec_tokens)
        request.finished_reason = FINISH_LENGTH(length=len(codec_tokens))
        release_kv_cache(request, self.tree_cache, checkpoint=True)


def talker_unit_payload(unit_index: int) -> StagePayload:
    generator = torch.Generator().manual_seed(unit_index)
    return StagePayload(
        f"unit-{unit_index}",
        OmniRequest(
            None,
            params={"talker_temperature": 0.8, "talker_repetition_penalty": 1.05},
        ),
        {
            "talker_conditions": [
                (int(token_id), torch.randn(LLM_DIM, generator=generator), False)
                for token_id in torch.randint(
                    0, NUM_TEXT, (CONDITIONS_PER_UNIT,), generator=generator
                )
            ],
            "text": "",
            "is_listen": False,
            "end_of_turn": unit_index == TURN_END_UNIT,
            "is_interrupted": False,
            "hears_user": False,
        },
    )


def test_a_turn_past_the_talker_context_keeps_its_newest_units() -> None:
    """Every unit fits the talker request limit: a unit that would not restarts the turn's history from its newest finished units that fit with it in half the limit, and a new turn starts empty."""
    model = bare_model(o5_5=True)
    model.num_audio_tokens = NUM_AUDIO_TOKENS
    model.codec_eos_id = CODEC_EOS
    adapter = TalkerAdapter(model, max_request_length=TALKER_MAX_REQUEST_LENGTH)
    scheduler = TalkerSessionScheduler()
    bridge = ARSessionBridge(scheduler, adapter)
    bridge.apply_operation(
        talker_unit_payload(0), SessionOperation("open", IDENTITY, ("talker",))
    )
    runner = object.__new__(MiniCPMOTalkerModelRunner)

    units = []
    for unit_index in range(UNIT_COUNT):
        payload = talker_unit_payload(unit_index)
        chunk = TimedChunk("audio", 1000 * unit_index, 1000, unit_index, b"")
        unit = bridge.accept(
            payload, SessionOperation("append", IDENTITY, ("talker",), chunk)
        )
        is_bypassed = bridge.prepare_unit(unit, payload)
        holds_history = IDENTITY.id in scheduler.tree_cache.session_records()
        request_data = adapter.build(IDENTITY, chunk, payload)
        bridge.create_session_request(payload, request_data)
        request_token_ids = list(request_data.req.origin_input_ids)
        scheduler.run(
            request_data.req,
            [
                (unit_index + offset) % CODEC_EOS
                for offset in range(TALKER_TOKENS_PER_UNIT)
            ],
        )
        runner.on_request_finished(request_data.req.rid, request_data)
        request_data.output_ids = list(request_data.req.output_ids)
        adapter.result(IDENTITY, request_data)
        bridge.complete(request_data.req.rid)
        units.append(
            (is_bypassed, holds_history, request_token_ids, payload, request_data)
        )

    base_condition_rows = CONDITIONS_PER_UNIT + 1
    finished_unit_length = base_condition_rows + len(units[0][4].output_ids)
    carried_count = (
        TALKER_MAX_REQUEST_LENGTH // 2 - base_condition_rows - TALKER_TOKENS_PER_UNIT
    ) // finished_unit_length
    restarted_units = []
    for unit_index, (
        is_bypassed,
        holds_history,
        request_token_ids,
        payload,
        request_data,
    ) in enumerate(units):
        is_turn_start = unit_index in (0, TURN_END_UNIT + 1)
        condition_rows = base_condition_rows + (1 if unit_index == TURN_END_UNIT else 0)
        assert not is_bypassed, f"unit {unit_index} runs the talker"
        assert (
            len(request_token_ids) + TALKER_TOKENS_PER_UNIT <= TALKER_MAX_REQUEST_LENGTH
        ), f"unit {unit_index} fits the talker request limit"
        assert (
            payload.data["speech_turn_start"] is is_turn_start
        ), f"unit {unit_index} starts a turn only after a turn end"
        assert request_data.talker_model_inputs["min_new_tokens"] == (
            0
            if is_turn_start or unit_index == TURN_END_UNIT
            else TALKER_TOKENS_PER_UNIT
        ), f"unit {unit_index} keeps the mid-turn token floor"
        assert request_data.unit_embedding_spans[-1].input_embeds.shape[0] == (
            condition_rows
        ), f"unit {unit_index} conditions its boundary tokens for its turn state"
        if unit_index == 0 or holds_history:
            pass
        elif is_turn_start:
            restarted_units.append(unit_index)
            assert (
                request_token_ids == [CODEC_EOS] * condition_rows
            ), "a new turn starts from its own condition only"
        else:
            _, _, previous_token_ids, _, previous_request_data = units[unit_index - 1]
            restarted_units.append(unit_index)
            assert (
                len(previous_token_ids)
                + len(previous_request_data.output_ids)
                + condition_rows
                + TALKER_TOKENS_PER_UNIT
                > TALKER_MAX_REQUEST_LENGTH
            ), f"unit {unit_index} restarts only when appending would not fit"
            carried_start = unit_index - carried_count
            carried = [
                carried_request_data
                for _, _, _, _, carried_request_data in units[carried_start:unit_index]
            ]
            carried_rows = [
                base_condition_rows
                + (1 if carried_start + offset == TURN_END_UNIT else 0)
                for offset in range(carried_count)
            ]
            assert request_token_ids == [
                *[
                    token_id
                    for carried_request_data, carried_condition_rows in zip(
                        carried, carried_rows, strict=True
                    )
                    for token_id in [
                        *[CODEC_EOS] * carried_condition_rows,
                        *carried_request_data.output_ids,
                    ]
                ],
                *[CODEC_EOS] * condition_rows,
            ], "the rollover keeps the newest units' conditions and codes"
            *carried_conditions, condition = request_data.unit_embedding_spans
            offset = 0
            for carried_condition, carried_request_data, carried_condition_rows in zip(
                carried_conditions, carried, carried_rows, strict=True
            ):
                assert (carried_condition.start, carried_condition.end) == (
                    offset,
                    offset + carried_condition_rows,
                )
                assert (
                    carried_condition.input_embeds
                    is carried_request_data.unit_embedding_spans[-1].input_embeds
                ), "the rollover carries each kept unit's own condition"
                offset += carried_condition_rows + len(carried_request_data.output_ids)
            assert (condition.start, condition.end) == (
                len(request_token_ids) - condition_rows,
                len(request_token_ids),
            )
    assert restarted_units == [
        6,
        TURN_END_UNIT,
        TURN_END_UNIT + 1,
    ], "31-token units pass 200 tokens at units 6 and 10, each rollover keeps two units, and the next turn starts empty"


def test_talker_drops_out_of_range_condition_token_ids() -> None:
    """A thinker-sampled protocol mark past the talker's text vocabulary is dropped instead of crashing its condition embedding."""
    model = bare_model(o5_5=True)
    model.num_audio_tokens = NUM_AUDIO_TOKENS
    model.codec_eos_id = CODEC_EOS
    adapter = TalkerAdapter(model, max_request_length=TALKER_MAX_REQUEST_LENGTH)
    adapter.open(IDENTITY, None)

    def payload_for(conditions: list[tuple[int, torch.Tensor, bool]]) -> StagePayload:
        return StagePayload(
            "unit",
            OmniRequest(
                None,
                params={
                    "talker_temperature": 0.8,
                    "talker_repetition_penalty": 1.05,
                },
            ),
            {
                "talker_conditions": conditions,
                "text": "",
                "is_listen": False,
                "end_of_turn": False,
                "is_interrupted": False,
                "hears_user": False,
            },
        )

    bad_id = NUM_TEXT + 100
    bad_only = payload_for([(bad_id, torch.zeros(LLM_DIM), False)])
    preparation = adapter.prepare_unit(
        IDENTITY, TimedChunk("audio", 0, 1000, 0, b""), bad_only
    )
    assert preparation.bypass_generation is True
    assert bad_only.data["talker_conditions"] == []

    mixed = payload_for(
        [
            (bad_id, torch.zeros(LLM_DIM), False),
            (3, torch.zeros(LLM_DIM), False),
        ]
    )
    chunk = TimedChunk("audio", 1000, 1000, 1, b"")
    preparation = adapter.prepare_unit(IDENTITY, chunk, mixed)
    assert preparation.bypass_generation is False
    assert [token_id for token_id, _, _ in mixed.data["talker_conditions"]] == [3]
    request_data = adapter.build(IDENTITY, chunk, mixed)
    assert request_data.unit_embedding_spans[-1].input_embeds.shape[0] == (
        1 + len(adapter.boundary_tokens_for(False))
    )
