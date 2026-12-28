# SPDX-License-Identifier: Apache-2.0
"""Public talker contract: condition embeddings, prefill CUDA graph wiring, and the session history rollover past the talker context."""

from __future__ import annotations

import os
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
    FUSED_VARIANT,
    STANDARD_VARIANT,
    TalkerAttentionVariants,
    TalkerPagedAttention,
    paged_mtp_attention_decode,
)
from sglang_omni.models.minicpm_o.components.sglang_talker import (
    MiniCPMOTalkerForCausalLM,
    MiniCPMTTSProjector,
)
from sglang_omni.models.minicpm_o.talker_model_runner import MiniCPMOTalkerModelRunner
from sglang_omni.models.minicpm_o.talker_request import make_talker_scheduler_adapters
from sglang_omni.models.minicpm_o.talker_session import (
    TALKER_TOKENS_PER_UNIT,
    TalkerAdapter,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge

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


def bare_model() -> MiniCPMOTalkerForCausalLM:
    model = object.__new__(MiniCPMOTalkerForCausalLM)
    nn.Module.__init__(model)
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


def test_talker_request_builder_returns_inference_conditioning() -> None:
    model = bare_model()
    builder, _ = make_talker_scheduler_adapters(
        model=model,
        codec_vocab_size=32,
        codec_eos_id=31,
        tts_bos_token_id=30,
        tts_eos_token_id=31,
    )
    hidden_states = torch.randn(2, LLM_DIM, requires_grad=True)
    payload = StagePayload(
        request_id="inference-conditioning",
        request=OmniRequest(inputs=None),
        data={
            "prompt": {
                "input_ids": torch.tensor([30, 11, 12, 31]),
                "known_tts_output_ids": [11, 12],
            },
            "thinker_out": {
                "extra_model_outputs": {"hidden_states_seq": hidden_states}
            },
        },
    )
    with torch.no_grad():
        expected = model.build_condition_embeddings(
            torch.tensor([11, 12]), hidden_states
        )
    with torch.enable_grad():
        request = builder(payload)
    torch.testing.assert_close(request.prefill_input_embeds, expected, rtol=0, atol=0)
    assert not request.prefill_input_embeds.requires_grad
    assert request.prefill_input_embeds.grad_fn is None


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
    model = bare_model()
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

    condition_rows = CONDITIONS_PER_UNIT + 1
    finished_unit_length = condition_rows + len(units[0][4].output_ids)
    carried_count = (
        TALKER_MAX_REQUEST_LENGTH // 2 - condition_rows - TALKER_TOKENS_PER_UNIT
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
            carried = [
                carried_request_data
                for _, _, _, _, carried_request_data in units[
                    unit_index - carried_count : unit_index
                ]
            ]
            assert request_token_ids == [
                *[
                    token_id
                    for carried_request_data in carried
                    for token_id in [
                        *[CODEC_EOS] * condition_rows,
                        *carried_request_data.output_ids,
                    ]
                ],
                *[CODEC_EOS] * condition_rows,
            ], "the rollover keeps the newest units' conditions and codes"
            *carried_conditions, condition = request_data.unit_embedding_spans
            offset = 0
            for carried_condition, carried_request_data in zip(
                carried_conditions, carried, strict=True
            ):
                assert (carried_condition.start, carried_condition.end) == (
                    offset,
                    offset + condition_rows,
                )
                assert (
                    carried_condition.input_embeds
                    is carried_request_data.unit_embedding_spans[-1].input_embeds
                ), "the rollover carries each kept unit's own condition"
                offset += condition_rows + len(carried_request_data.output_ids)
            assert (condition.start, condition.end) == (
                len(request_token_ids) - condition_rows,
                len(request_token_ids),
            )
    assert restarted_units == [
        6,
        TURN_END_UNIT,
        TURN_END_UNIT + 1,
    ], "31-token units pass 200 tokens at units 6 and 10, each rollover keeps two units, and the next turn starts empty"


@pytest.mark.parametrize(
    "lengths, captured_rows, expected",
    [
        ([1024], 1, FUSED_VARIANT),
        ([1025], 1, STANDARD_VARIANT),
        ([256, 128], 2, FUSED_VARIANT),
        ([257, 128], 2, STANDARD_VARIANT),
        ([128, 64, 0], 4, FUSED_VARIANT),
        ([129, 64, 0], 4, STANDARD_VARIANT),
        ([256], 4, STANDARD_VARIANT),
        ([1], 5, STANDARD_VARIANT),
        (None, 1, STANDARD_VARIANT),
    ],
)
def test_talker_graph_variant_uses_host_lengths_and_captured_width(
    lengths: list[int] | None, captured_rows: int, expected: str
) -> None:
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        batch_size=len(lengths) if lengths is not None else 1,
        seq_lens_cpu=torch.tensor(lengths) if lengths is not None else None,
    )
    assert TalkerAttentionVariants().select_for_width(batch, captured_rows) == expected


@pytest.mark.accelerator
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_npu_talker_graph_fused_paged_attention(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    if paged_mtp_attention_decode is None or not torch.npu.is_available():
        pytest.skip("Needs Ascend and the paged attention kernel")
    else:
        pass
    device = torch.device("npu", torch.npu.current_device())
    if (
        torch.npu.get_device_name(device) != "Ascend910_9382"
        or npu_talker_attention.fused_attention is None
    ):
        pytest.skip("Needs the Ascend910_9382 decode profile")
    else:
        pass
    generator = torch.Generator().manual_seed(381)
    keys, values = torch.randn(2, 33, 128, 12, 64, generator=generator).bfloat16()
    device_keys = keys.to(device)
    device_values = values.to(device)
    query = torch.randn(rows, 12, 64, generator=generator).bfloat16().to(device)
    tables = torch.zeros((rows, 33), device=device, dtype=torch.int32)
    lengths = torch.zeros(rows, device=device, dtype=torch.int64)
    backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(
            get_key_buffer=lambda index: device_keys,
            get_value_buffer=lambda index: device_values,
        ),
        req_to_token_pool=None,
        page_size=128,
        max_context_len=4097,
        forward_metadata=SimpleNamespace(block_tables=tables, seq_lens=lengths),
    )
    layer = SimpleNamespace(
        tp_q_head_num=12, tp_k_head_num=12, qk_head_dim=64, scaling=0.125, layer_id=0
    )
    monkeypatch.delenv("SGLANG_OMNI_NPU_TALKER_FUSED_ATTENTION", raising=False)
    assert not TalkerPagedAttention(backend, rows).use_fused_attention
    monkeypatch.setenv("SGLANG_OMNI_NPU_TALKER_FUSED_ATTENTION", "1")
    monkeypatch.setattr(
        npu_talker_attention, "get_capture_attention_variant", lambda: FUSED_VARIANT
    )
    assert TalkerPagedAttention(backend, rows).use_fused_attention
    fused = Mock(wraps=npu_talker_attention.fused_attention)
    monkeypatch.setattr(npu_talker_attention, "fused_attention", fused)

    def decode() -> torch.Tensor:
        attention = TalkerPagedAttention(backend, rows)
        return attention.forward(query, None, None, layer, None, False).view_as(query)

    graphs = {}
    for variant in TalkerAttentionVariants.capture_labels:
        monkeypatch.setattr(
            npu_talker_attention,
            "get_capture_attention_variant",
            lambda variant=variant: variant,
        )
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            decode()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured = decode()
        graphs[variant] = (graph, captured)
    assert fused.call_count == 2
    variants = TalkerAttentionVariants()
    for length in [0, 1, 127, 128, 129, 256, 257, 1024, 1025, 2048, 4097, 0]:
        page_order = torch.randperm(33, generator=generator, dtype=torch.int32)
        sizes = [max(0, length - row * 43) for row in range(rows)]
        tables.copy_(page_order.repeat(rows, 1))
        lengths.copy_(torch.tensor(sizes))
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=rows,
            seq_lens_cpu=torch.tensor(sizes),
        )
        selected = variants.select_for_width(batch, rows)
        graph, captured = graphs[selected]
        graph.replay()
        actual = captured.cpu().float()
        reference_output = paged_mtp_attention_decode(
            query=query,
            k_cache=device_keys.view(-1, 128, 768),
            v_cache=device_values.view(-1, 128, 768),
            seq_lens=lengths.int(),
            cu_q_lens=torch.arange(rows + 1, device=device, dtype=torch.int32),
            block_tables=tables,
            page_size=128,
            num_q_heads=12,
            num_kv_heads=12,
            head_dim=64,
            gamma=1,
            softmax_scale=0.125,
            max_kv_len=4097,
        )
        torch.testing.assert_close(
            actual, reference_output.cpu().float(), rtol=0, atol=0
        )
        # note (GitWJW): A stale short-graph selection must still read the live device length correctly.
        fused_graph, fused_output = graphs[FUSED_VARIANT]
        fused_graph.replay()
        torch.testing.assert_close(
            fused_output.cpu().float(), reference_output.cpu().float(), rtol=0, atol=0
        )
        for row, size in enumerate(sizes):
            if size == 0:
                assert torch.count_nonzero(actual[row]) == 0
                continue
            else:
                pass
            key = keys[page_order].flatten(0, 1)[:size].float()
            value = values[page_order].flatten(0, 1)[:size].float()
            scores = (query[row].cpu().float() * key).sum(-1) * layer.scaling
            reference = (scores.softmax(0).unsqueeze(-1) * value).sum(0)
            torch.testing.assert_close(actual[row], reference, rtol=0.01, atol=0.002)
    batch.seq_lens_cpu = lengths
    assert variants.select_for_width(batch, rows) == STANDARD_VARIANT
    monkeypatch.setattr(
        npu_talker_attention, "get_capture_attention_variant", lambda: FUSED_VARIANT
    )
    backend.forward_metadata.block_tables = tables.long()
    assert not TalkerPagedAttention(backend, rows).use_fused_attention
    backend.forward_metadata.block_tables = tables[:, :-1]
    assert not TalkerPagedAttention(backend, rows).use_fused_attention
    backend.forward_metadata.block_tables = tables
    backend.page_size = 64
    assert not TalkerPagedAttention(backend, rows).use_fused_attention
    backend.page_size = 128
    backend.max_context_len = 8192
    assert not TalkerPagedAttention(backend, rows).use_fused_attention
