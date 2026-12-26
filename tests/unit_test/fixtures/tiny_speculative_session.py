# SPDX-License-Identifier: Apache-2.0
"""A tiny text session adapter, tiny Qwen3 target and draft checkpoints, and the engine runs that drive them."""

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import LlamaConfig, Qwen3Config, Qwen3ForCausalLM

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.profiler.event_recorder_types import (
    reset_active_stage,
    set_active_stage,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.bootstrap import create_sglang_infrastructure
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
    RetainedKeys,
)
from sglang_omni.scheduling.sglang_backend.history_cut import DraftSessionKV, HistoryCut
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.utils.port_claim import claim_tcp_port
from tests.unit_test.fixtures.accelerator import require_cuda

SPECULATIVE_SERVER_ARGS: dict[str, dict[str, int]] = {
    "DFLASH": {"speculative_num_draft_tokens": 4},
    "EAGLE3": {
        "speculative_num_steps": 3,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 4,
    },
}
# Enough KV slots for one two-token turn of eight new tokens and too few for two.
ONE_TURN_KV_SLOTS = 14
# note (0xtoward): Allow for concurrent GPU allocations by other xdist workers.
TINY_ENGINE_MEM_FRACTION_STATIC = 0.2


class TinyTextAdapter(ARSessionAdapter):
    def __init__(self, target_kv: DraftSessionKV) -> None:
        self.target_kv = target_kv
        self.history_capacities: list[int] = []
        self.next_cut: HistoryCut | None = None
        self.next_preparation = ARSessionPreparation()

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> SGLangARRequestData:
        sampling_params = SamplingParams(
            temperature=0,
            top_k=1,
            max_new_tokens=payload.request.params["max_new_tokens"],
            ignore_eos=True,
        )
        sampling_params.normalize(None)
        request = Req(
            payload.request_id,
            "",
            payload.data["token_ids"],
            sampling_params,
            vocab_size=32,
        )
        request.tokenizer = None
        return SGLangARRequestData(req=request, stage_payload=payload)

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        preparation = self.next_preparation
        self.next_preparation = ARSessionPreparation()
        return preparation

    def plan_history_cut(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        history_length: int,
        history_capacity: int,
        retained_keys: RetainedKeys,
    ) -> HistoryCut | None:
        self.history_capacities.append(history_capacity)
        cut = self.next_cut
        self.next_cut = None
        return cut

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        return self.target_kv.shift_key_positions(keys, distances)

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        payload = request_data.stage_payload
        return StagePayload(
            payload.request_id,
            payload.request,
            {"output_ids": list(request_data.output_ids)},
        )

    def stream(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        output: RequestOutput,
    ) -> Iterable[TimedChunk]:
        return (
            TimedChunk(
                "text", 0, 0, 0, {"text": str(output.data)}, format="text_delta"
            ),
        )


def create_tiny_checkpoints(directory: Path) -> tuple[Path, dict[str, Path]]:
    """Build deterministic random target, DFlash and EAGLE3 weights on CPU, with no model downloads."""
    torch.manual_seed(23)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    target = Qwen3ForCausalLM(config)
    target.save_pretrained(directory / "target")
    config.num_hidden_layers = 1
    config.layer_types = ["full_attention"]
    draft = Qwen3ForCausalLM(config)
    weights = dict(draft.state_dict())
    weights["fc.weight"] = torch.eye(128)
    weights["hidden_norm.weight"] = torch.ones(128)
    dflash_dir = directory / "dflash"
    dflash_dir.mkdir(parents=True)
    save_file(weights, dflash_dir / "model.safetensors")
    draft_config = config.to_dict()
    draft_config.update(
        architectures=["DFlashDraftModel"],
        dflash_config={
            "target_layer_ids": [0],
            "mask_token_id": 31,
            "block_size": 4,
            "sample_from_anchor": False,
        },
    )
    (dflash_dir / "config.json").write_text(json.dumps(draft_config))
    hidden_size = config.hidden_size
    attention_width = config.num_attention_heads * config.head_dim
    key_value_width = config.num_key_value_heads * config.head_dim
    # fc reads the target's two captured states and the attention reads the token embedding beside the projected state, so both take two hidden rows.
    paired_hidden_size = 2 * hidden_size
    eagle3_weights = {
        name: torch.randn(shape) * config.initializer_range
        for name, shape in (
            ("fc.weight", (hidden_size, paired_hidden_size)),
            ("midlayer.self_attn.q_proj.weight", (attention_width, paired_hidden_size)),
            ("midlayer.self_attn.k_proj.weight", (key_value_width, paired_hidden_size)),
            ("midlayer.self_attn.v_proj.weight", (key_value_width, paired_hidden_size)),
            ("midlayer.self_attn.o_proj.weight", (hidden_size, attention_width)),
            ("midlayer.mlp.gate_proj.weight", (config.intermediate_size, hidden_size)),
            ("midlayer.mlp.up_proj.weight", (config.intermediate_size, hidden_size)),
            ("midlayer.mlp.down_proj.weight", (hidden_size, config.intermediate_size)),
        )
    }
    for name in (
        "midlayer.input_layernorm",
        "midlayer.post_attention_layernorm",
        "midlayer.hidden_norm",
        "norm",
    ):
        eagle3_weights[f"{name}.weight"] = torch.ones(hidden_size)
    eagle3_dir = directory / "eagle3"
    eagle3_dir.mkdir(parents=True)
    save_file(eagle3_weights, eagle3_dir / "model.safetensors")
    eagle3_config = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=10000.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    ).to_dict()
    # The target captures after each named layer and -1 names the embeddings, so a two-layer target exposes two states; a null draft vocabulary shares the target's head.
    eagle3_config.update(
        architectures=["LlamaForCausalLMEagle3"],
        draft_vocab_size=None,
        eagle_config={"eagle_aux_hidden_state_layer_ids": [-1, 0]},
    )
    (eagle3_dir / "config.json").write_text(json.dumps(eagle3_config))
    return directory / "target", {"DFLASH": dflash_dir, "EAGLE3": eagle3_dir}


def session_payload(
    session_id: str, request_id: str, token_ids: list[int], max_new_tokens: int
) -> StagePayload:
    operation = SessionOperation(
        "append",
        SessionIdentity(session_id),
        ("tiny",),
        TimedChunk("text", 0, 0, 0, {}, format="text_delta"),
    )
    return StagePayload(
        request_id,
        OmniRequest(
            None,
            params={"max_new_tokens": max_new_tokens},
            metadata={SESSION_METADATA_KEY: operation.to_dict()},
        ),
        {"token_ids": token_ids},
    )


def plain_payload(
    request_id: str, token_ids: list[int], max_new_tokens: int
) -> StagePayload:
    return StagePayload(
        request_id,
        OmniRequest(None, params={"max_new_tokens": max_new_tokens}),
        {"token_ids": token_ids},
    )


def create_tiny_plain_scheduler(
    target_path: str, built_requests: list[Req]
) -> OmniScheduler:
    """Build a non-session scheduler over the tiny target with four-token prefill chunks; each built request is appended to built_requests."""
    server_args = build_sglang_server_args(
        target_path,
        context_length=128,
        max_running_requests=4,
        max_total_tokens=256,
        max_prefill_tokens=128,
        chunked_prefill_size=4,
        mem_fraction_static=TINY_ENGINE_MEM_FRACTION_STATIC,
        dtype="bfloat16",
        attention_backend="fa3",
        sampling_backend="pytorch",
        disable_radix_cache=True,
        enable_mixed_chunk=False,
        enable_unified_memory=False,
        page_size=1,
        skip_tokenizer_init=True,
        disable_cuda_graph=True,
        enable_torch_compile=False,
    )
    os.environ["MASTER_PORT"] = str(claim_tcp_port())
    (
        tp_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        model_config,
    ) = create_sglang_infrastructure(server_args, 0)

    def build_request(payload: StagePayload) -> SGLangARRequestData:
        sampling_params = SamplingParams(
            temperature=0,
            top_k=1,
            max_new_tokens=payload.request.params["max_new_tokens"],
            ignore_eos=True,
        )
        sampling_params.normalize(None)
        request = Req(
            payload.request_id,
            "",
            payload.data["token_ids"],
            sampling_params,
            vocab_size=32,
        )
        request.tokenizer = None
        built_requests.append(request)
        return SGLangARRequestData(req=request, stage_payload=payload)

    return OmniScheduler(
        tp_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        server_args,
        model_config,
        model_runner=ModelRunner(tp_worker, SGLangOutputProcessor()),
        request_builder=build_request,
        result_adapter=lambda request_data: request_data.stage_payload,
        enable_async_decode=False,
    )


def run_tiny_request_lists(target_path: str) -> list[list[str]]:
    """Drive one request through a two-chunk prefill, decode and finish; return the kinds of the lists holding it after enqueue and after each step."""
    built_requests: list[Req] = []
    scheduler = create_tiny_plain_scheduler(target_path, built_requests)

    def holding_list_kinds() -> list[str]:
        return [
            kind.name
            for kind, request_list in scheduler.request_lists().items()
            if built_requests[0] in request_list
        ]

    active_stage_token = set_active_stage("tiny")
    list_kinds_by_step: list[list[str]] = []
    with torch.inference_mode():
        scheduler.process_input_requests(
            [plain_payload("lists", [3, 4, 5, 6, 7, 8], 3)]
        )
        list_kinds_by_step.append(holding_list_kinds())
        for _ in range(20):
            batch = scheduler.get_next_batch_to_run()
            scheduler.cur_batch = batch
            if batch is not None:
                scheduler.process_batch_result(batch, scheduler.run_batch(batch))
            else:
                pass
            scheduler.last_batch = batch
            list_kinds_by_step.append(holding_list_kinds())
            if not list_kinds_by_step[-1]:
                break
            else:
                pass
    message_types = []
    while not scheduler.outbox.empty():
        message_types.append(scheduler.outbox.get_nowait().type)
    assert "result" in message_types and "error" not in message_types
    scheduler.stop()
    reset_active_stage(active_stage_token)
    return list_kinds_by_step


def run_tiny_immediate_abort(target_path: str) -> dict[str, int]:
    """Abort a decoding request with immediate cleanup between its decode launch and its result; return its token counts and the pool counts against the start."""
    built_requests: list[Req] = []
    scheduler = create_tiny_plain_scheduler(target_path, built_requests)
    initial_free_slot_count = scheduler.token_to_kv_pool_allocator.available_size()
    initial_free_request_row_count = scheduler.req_to_token_pool.available_size()
    active_stage_token = set_active_stage("tiny")
    with torch.inference_mode():
        scheduler.process_input_requests([plain_payload("abort", [3, 4, 5, 6], 8)])
        request = built_requests[0]
        while request not in scheduler.running_reqs:
            batch = scheduler.get_next_batch_to_run()
            scheduler.cur_batch = batch
            scheduler.process_batch_result(batch, scheduler.run_batch(batch))
            scheduler.last_batch = batch
        batch = scheduler.get_next_batch_to_run()
        assert batch.forward_mode.is_decode()
        scheduler.cur_batch = batch
        batch_result = scheduler.run_batch(batch)
        output_count_at_abort = len(request.output_ids)
        scheduler.abort("abort", defer_running_cleanup=False)
        scheduler.process_batch_result(batch, batch_result)
        scheduler.last_batch = batch
        output_count_after_result = len(request.output_ids)
        scheduler.cur_batch = scheduler.get_next_batch_to_run()
        assert scheduler.cur_batch is None
    scheduler.stop()
    reset_active_stage(active_stage_token)
    return {
        "output_count_at_abort": output_count_at_abort,
        "output_count_after_result": output_count_after_result,
        "free_slot_count_change": scheduler.token_to_kv_pool_allocator.available_size()
        - initial_free_slot_count,
        "free_request_row_count_change": scheduler.req_to_token_pool.available_size()
        - initial_free_request_row_count,
    }


def run_tiny_inflight_steps(target_path: str) -> list[list[int]]:
    """Run two requests to their end, aborting one between its first decode launch and that result; return both requests' in-flight step counts after each processed result."""
    built_requests: list[Req] = []
    scheduler = create_tiny_plain_scheduler(target_path, built_requests)
    active_stage_token = set_active_stage("tiny")
    inflight_steps_by_result: list[list[int]] = []
    with torch.inference_mode():
        scheduler.process_input_requests(
            [
                plain_payload("kept", [3, 4, 5, 6, 7, 8], 4),
                plain_payload("aborted", [9, 10, 11], 8),
            ]
        )
        is_abort_pending = True
        for _ in range(30):
            batch = scheduler.get_next_batch_to_run()
            scheduler.cur_batch = batch
            if batch is None:
                break
            else:
                batch_result = scheduler.run_batch(batch)
            if is_abort_pending and batch.forward_mode.is_decode():
                scheduler.abort("aborted")
                is_abort_pending = False
            else:
                pass
            scheduler.process_batch_result(batch, batch_result)
            scheduler.last_batch = batch
            inflight_steps_by_result.append(
                [request.inflight_steps for request in built_requests]
            )
        assert not is_abort_pending
    scheduler.stop()
    reset_active_stage(active_stage_token)
    return inflight_steps_by_result


def create_tiny_session_scheduler(
    target_path: str,
    speculative_algorithm: str | None,
    draft_path: str | None,
    captured: bool,
) -> tuple[OmniScheduler, TinyTextAdapter]:
    """Build a streaming-session scheduler over the tiny target and its text adapter."""
    server_args = build_sglang_server_args(
        target_path,
        context_length=128,
        max_running_requests=4,
        max_total_tokens=256,
        max_prefill_tokens=128,
        chunked_prefill_size=-1,
        mem_fraction_static=TINY_ENGINE_MEM_FRACTION_STATIC,
        dtype="bfloat16",
        attention_backend="fa3",
        sampling_backend="pytorch",
        disable_radix_cache=True,
        enable_streaming_session=True,
        enable_mixed_chunk=False,
        enable_unified_memory=False,
        page_size=1,
        skip_tokenizer_init=True,
        disable_cuda_graph=not captured,
        cuda_graph_bs=[1, 2],
        cuda_graph_max_bs=2,
        enable_torch_compile=False,
        speculative_algorithm=speculative_algorithm,
        speculative_draft_model_path=draft_path,
        **SPECULATIVE_SERVER_ARGS.get(speculative_algorithm, {}),
    )
    os.environ["MASTER_PORT"] = str(claim_tcp_port())
    (
        tp_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        model_config,
    ) = create_sglang_infrastructure(server_args, 0, supports_speculative_decoding=True)
    adapter = TinyTextAdapter(
        DraftSessionKV(
            token_to_kv_pool_allocator.get_kvcache(),
            tp_worker.model_runner.model.model.layers[
                0
            ].self_attn.rotary_emb.cos_sin_cache,
        )
    )
    scheduler = OmniScheduler(
        tp_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        server_args,
        model_config,
        model_runner=ModelRunner(tp_worker, SGLangOutputProcessor()),
        session_adapter=adapter,
        enable_async_decode=False,
    )
    return scheduler, adapter


def run_tiny_sessions(
    target_path: str,
    speculative_algorithm: str | None,
    draft_path: str | None,
    captured: bool,
) -> dict[str, list[int]]:
    """Drive two sessions through appends, a history cut, a rewind, a cancel and a reset; return each completed turn's output ids by request id."""
    scheduler, adapter = create_tiny_session_scheduler(
        target_path, speculative_algorithm, draft_path, captured
    )
    tree_cache = scheduler.tree_cache
    token_to_kv_pool_allocator = scheduler.token_to_kv_pool_allocator
    req_to_token_pool = scheduler.req_to_token_pool
    initial_free_slot_count = token_to_kv_pool_allocator.available_size()
    initial_free_request_row_count = req_to_token_pool.available_size()
    output_ids_by_request_id: dict[str, list[int]] = {}
    streamed_ids_by_request_id: dict[str, list[int]] = {}
    graph_replay_count = 0

    def run_step() -> None:
        nonlocal graph_replay_count
        scheduler.process_input_requests([])
        batch = scheduler.get_next_batch_to_run()
        scheduler.cur_batch = batch
        if batch is not None:
            batch_result = scheduler.run_batch(batch)
            graph_replay_count += int(batch_result.can_run_cuda_graph)
            scheduler.process_batch_result(batch, batch_result)
        else:
            pass
        scheduler.last_batch = batch

    def drain_outbox() -> None:
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            if message.type == "error":
                raise AssertionError(message.data)
            elif message.type == "result":
                output_ids_by_request_id[message.request_id] = message.data.data[
                    "output_ids"
                ]
            elif message.type == "stream":
                streamed_ids_by_request_id.setdefault(message.request_id, []).append(
                    int(message.data["payload"]["text"])
                )
            else:
                pass

    def run_until_complete(payloads: list[StagePayload]) -> None:
        scheduler.process_input_requests(payloads)
        for _ in range(100):
            run_step()
            drain_outbox()
            if all(
                payload.request_id in output_ids_by_request_id for payload in payloads
            ):
                return
            else:
                pass
        raise AssertionError("session append did not complete")

    active_stage_token = set_active_stage("tiny")
    with torch.inference_mode():
        for session_id in ("a", "b"):
            scheduler.session_bridge.apply_operation(
                StagePayload("open", OmniRequest(None), {}),
                SessionOperation("open", SessionIdentity(session_id), ("tiny",)),
            )
        run_until_complete(
            [
                session_payload("a", "a0", [1, 2, 3, 4], 7),
                session_payload("b", "b0", [5, 6, 7], 7),
            ]
        )
        run_until_complete(
            [
                session_payload("a", "a1", [8, 9], 5),
                session_payload("b", "b1", [10, 11], 5),
            ]
        )
        adapter.next_cut = HistoryCut(((1, 3),))
        run_until_complete([session_payload("a", "cut", [12, 13], 5)])
        adapter.next_preparation = ARSessionPreparation(kept_token_count=4)
        run_until_complete([session_payload("a", "rewind", [14], 5)])
        scheduler.process_input_requests([session_payload("b", "cancel", [15, 16], 30)])
        run_step()
        scheduler.session_bridge.cancel("cancel")
        drain_outbox()
        run_until_complete([session_payload("b", "after_cancel", [17], 5)])
        adapter.next_preparation = ARSessionPreparation(reset_history=True)
        run_until_complete([session_payload("a", "reset", [18, 19], 5)])
        for session in list(scheduler.session_bridge.sessions.values()):
            scheduler.session_bridge.close_session(session)
        for request_id, output_ids in output_ids_by_request_id.items():
            assert streamed_ids_by_request_id[request_id] == output_ids
        assert not tree_cache.session_records()
        assert token_to_kv_pool_allocator.available_size() == initial_free_slot_count
        assert req_to_token_pool.available_size() == initial_free_request_row_count
        if captured:
            assert graph_replay_count > 0
        else:
            pass
    scheduler.stop()
    reset_active_stage(active_stage_token)
    return output_ids_by_request_id


def run_tiny_session_cancel(target_path: str, placement: str) -> dict[str, bool]:
    """Cancel a second session turn while it is queued after a refused admission, running, or retracted under KV pressure; return what the pools and lists show."""
    scheduler, _ = create_tiny_session_scheduler(target_path, None, None, False)
    bridge = scheduler.session_bridge
    tree_cache = scheduler.tree_cache
    token_to_kv_pool_allocator = scheduler.token_to_kv_pool_allocator
    req_to_token_pool = scheduler.req_to_token_pool
    initial_free_slot_count = token_to_kv_pool_allocator.available_size()
    initial_free_request_row_count = req_to_token_pool.available_size()
    finished_request_ids: set[str] = set()
    observations: dict[str, bool] = {}

    def run_step() -> None:
        scheduler.process_input_requests([])
        batch = scheduler.get_next_batch_to_run()
        scheduler.cur_batch = batch
        if batch is not None:
            scheduler.process_batch_result(batch, scheduler.run_batch(batch))
        else:
            pass
        scheduler.last_batch = batch
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            if message.type == "result":
                finished_request_ids.add(message.request_id)
            else:
                pass

    def is_listed(request: Req) -> bool:
        return any(
            request in request_list
            for request_list in scheduler.request_lists().values()
        )

    active_stage_token = set_active_stage("tiny")
    with torch.inference_mode():
        for session_id in ("a", "b"):
            bridge.apply_operation(
                StagePayload("open", OmniRequest(None), {}),
                SessionOperation("open", SessionIdentity(session_id), ("tiny",)),
            )
        scheduler.process_input_requests(
            [
                session_payload("a", "a0", [1, 2, 3, 4], 3),
                session_payload("b", "b0", [5, 6, 7], 3),
            ]
        )
        while not {"a0", "b0"} <= finished_request_ids:
            run_step()
        scheduler.process_input_requests(
            [
                session_payload("a", "a1", [8, 9], 8),
                session_payload("b", "b1", [10, 11], 8),
            ]
        )
        requests = [
            bridge.units_by_request_id[request_id].session_request
            for request_id in ("a1", "b1")
        ]
        if placement == "queued":
            # The free slots fit one turn: the first is admitted, and the second, refused behind it, stays queued. A turn refused with nothing admitted or running is ended instead.
            held_slots = token_to_kv_pool_allocator.alloc(
                token_to_kv_pool_allocator.available_size() - ONE_TURN_KV_SLOTS
            )
            run_step()
            token_to_kv_pool_allocator.free(held_slots)
            cancelled_request = requests[1]
            observations["was_queued"] = cancelled_request in scheduler.waiting_queue
            session_row = tree_cache.session_records()["b"].req_pool_idx
            free_request_rows = list(req_to_token_pool.free_slots)
            scheduler.abort(cancelled_request.rid)
            observations["slot_keeps_its_row"] = (
                tree_cache.session_records()["b"].req_pool_idx == session_row
            )
            observations["free_rows_unchanged"] = (
                list(req_to_token_pool.free_slots) == free_request_rows
            )
        elif placement == "running":
            run_step()
            run_step()
            cancelled_request = requests[0]
            observations["was_running"] = cancelled_request in scheduler.running_reqs
            scheduler.abort(cancelled_request.rid)
            observations["in_no_list"] = not is_listed(cancelled_request)
        else:
            while not all(request in scheduler.running_reqs for request in requests):
                run_step()
            held_slots = token_to_kv_pool_allocator.alloc(
                token_to_kv_pool_allocator.available_size() - 1
            )
            run_step()
            token_to_kv_pool_allocator.free(held_slots)
            retracted_requests = [
                request for request in requests if request in scheduler.waiting_queue
            ]
            observations["was_retracted"] = len(retracted_requests) == 1
            cancelled_request = retracted_requests[0]
            session_id = bridge.units_by_request_id[
                cancelled_request.rid
            ].session_identity.id
            scheduler.abort(cancelled_request.rid)
            bridge.close_session(bridge.sessions[session_id])
            observations["close_not_deferred"] = (
                session_id not in tree_cache.session_records()
                and session_id not in bridge.sessions
            )
        for _ in range(100):
            if any(
                is_listed(request)
                for request in requests
                if request is not cancelled_request
            ):
                run_step()
            else:
                break
        for session in list(bridge.sessions.values()):
            bridge.close_session(session)
        observations["pools_restored"] = (
            token_to_kv_pool_allocator.available_size() == initial_free_slot_count
            and req_to_token_pool.available_size() == initial_free_request_row_count
            and not tree_cache.session_records()
        )
    scheduler.stop()
    reset_active_stage(active_stage_token)
    return observations


def run_tiny_engine(
    directory: Path, run_name: str, *arguments: str
) -> list[list[str]] | dict[str, int] | dict[str, bool]:
    """Run one of this module's engine runs over fresh tiny checkpoints in a fresh interpreter on Hopper; return its JSON result."""
    require_cuda()
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("the FA3 tiny engine requires Hopper")
    else:
        pass
    target_dir, _ = create_tiny_checkpoints(directory)
    result_path = directory / f"{run_name}.json"
    # note (ratish): a process publishes one runtime context, so each engine run boots in its own interpreter.
    script = (
        "import json, sys; "
        f"from tests.unit_test.fixtures.tiny_speculative_session import {run_name}; "
        f'open(sys.argv[1], "w").write(json.dumps({run_name}(*sys.argv[2:])))'
    )
    subprocess.run(
        [sys.executable, "-c", script, str(result_path), str(target_dir), *arguments],
        check=True,
        timeout=240,
    )
    return json.loads(result_path.read_text())
