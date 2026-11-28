# SPDX-License-Identifier: Apache-2.0
"""Duo Intent planner: serializes each block's observations and asks the tensor-parallel Intent ranks for its plan.

Ported from the Duo release (inclusionAI/Duo).
"""

import atexit
import gc
import multiprocessing
import os
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from pathlib import Path
from threading import Event

import numpy as np
import torch
from sglang.srt.utils.common import freeze_gc
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from sglang_omni.models.duo.block_spec import BLOCK_MS, FRAMES_PER_BLOCK
from sglang_omni.models.duo.intent_srt import IntentH50Worker, SRTPlan
from sglang_omni.models.duo.protocol import intent_conditioning
from sglang_omni.models.duo.protocol.intent_tokens import prepare_tokenizer
from sglang_omni.utils.connection import find_available_port

RANK_REPLY_TIMEOUT_S = 600
# Note (Junnan Li): The video processor sizes of the Duo release's Intent.
INTENT_SHORTEST_EDGE = 1024
INTENT_LONGEST_EDGE = 16384


@dataclass(kw_only=True)
class IntentArguments:
    """The settings the ported Duo tokenizer protocol reads and writes by name."""

    intent_adapter: str
    decode: str = "duo_5_17"
    intent_protocol_manifest: str = ""
    intent_chunk_token: str = ""
    intent_identity: dict[str, object] = field(default_factory=dict)


@dataclass(kw_only=True)
class IntentSession:
    record: dict[str, object]
    visuals: dict[tuple[str, int], dict[str, object]] = field(default_factory=dict)
    bodies: dict[int, list[int]] = field(default_factory=dict)
    input_ids: torch.Tensor | None = None
    shared_h50: torch.Tensor | None = None
    description_tokens: int = 0


@dataclass(frozen=True, kw_only=True)
class IntentPlan:
    shared_h50: torch.Tensor
    plan_h50: torch.Tensor
    text: str
    description_tokens: int
    kv_tokens: int
    reused_tokens: int
    evicted_tokens: int
    graph_replays: int


@dataclass(frozen=True)
class IntentPlanRequest:
    session_id: str
    input_ids: torch.Tensor
    positions: torch.Tensor
    patches: torch.Tensor
    grid: torch.Tensor
    keep: torch.Tensor
    prefix_tokens: int


@dataclass(frozen=True)
class IntentReply:
    plan: SRTPlan | None = None
    error: str | None = None


class IntentPositions:
    # Note (Junnan Li): The parent computes MRoPE positions with the HF model's own methods; the forward uses SGLang's MRoPE kernel.
    get_rope_index = Qwen3VLModel.get_rope_index
    get_vision_position_ids = Qwen3VLModel.get_vision_position_ids

    def __init__(self, config: Qwen3VLConfig) -> None:
        self.config = config


def run_intent_rank(
    connection: Connection,
    model_path: str,
    adapter_path: str,
    device: int,
    tp_rank: int,
    tp_size: int,
    nccl_port: int,
    max_context_tokens: int,
    memory_fraction: float,
    end_token_id: int,
    forbidden_token_ids: list[int],
    max_new_tokens: int,
    kv_window_tokens: int,
) -> None:
    # Note (Junnan Li): The framework turns this check off in the processes of its own TP stages; Intent ranks start here instead, and the ASR service on one of their GPUs leaves the free memory unequal.
    os.environ["SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"] = "false"
    try:
        worker = IntentH50Worker(
            model_path,
            adapter_path,
            device=device,
            tp_rank=tp_rank,
            tp_size=tp_size,
            nccl_port=nccl_port,
            max_context_tokens=max_context_tokens,
            memory_fraction=memory_fraction,
            kv_window_tokens=kv_window_tokens,
        )
        gc.collect()
        freeze_gc(f"Intent rank {tp_rank}")
        connection.send(IntentReply())
        while True:
            request: IntentPlanRequest | str | None = connection.recv()
            if request is None:
                return
            elif isinstance(request, str):
                worker.close(request)
                connection.send(IntentReply())
            else:
                plan = worker.plan(
                    request.session_id,
                    request.input_ids,
                    request.positions,
                    patches=request.patches,
                    grid=request.grid,
                    keep=request.keep,
                    end_token_id=end_token_id,
                    forbidden_token_ids=forbidden_token_ids,
                    max_new_tokens=max_new_tokens,
                    prefix_tokens=request.prefix_tokens,
                )
                connection.send(IntentReply(plan=plan if tp_rank == 0 else None))
    except BaseException:
        connection.send(IntentReply(error=traceback.format_exc()))
        raise
    finally:
        connection.close()


class IntentPlanner:
    def __init__(
        self,
        intent_path: Path,
        intent_adapter_path: Path,
        *,
        adapter_weights: dict[str, str],
        devices: tuple[int, ...],
        max_context_tokens: int,
        kv_window_tokens: int,
        max_new_tokens: int,
        memory_fraction: float,
    ) -> None:
        arguments = IntentArguments(intent_adapter=str(intent_adapter_path))
        self.tokenizer, _ = prepare_tokenizer(arguments)
        if adapter_weights != arguments.intent_identity["adapter_weights"]:
            raise ValueError(
                "Intent adapter differs from the one Realization was trained with"
            )
        else:
            pass
        self.processor = AutoProcessor.from_pretrained(
            intent_path, local_files_only=True
        )
        self.processor.tokenizer = self.tokenizer
        self.processor.video_processor.size = {
            "shortest_edge": INTENT_SHORTEST_EDGE,
            "longest_edge": INTENT_LONGEST_EDGE,
        }
        self.config = AutoConfig.from_pretrained(intent_path, local_files_only=True)
        self.positions = IntentPositions(self.config)
        self.max_new_tokens = max_new_tokens
        self.sessions: dict[str, IntentSession] = {}
        self.usages: dict[str, tuple[int, int]] = {}
        end_token_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        # Note (Junnan Li): The Duo release masks the tokenizer's special tokens other than the end token, on a transformers whose all_special_ids holds only the named ones (EOS and padding). Newer versions also list every added control token there, <speak> included, and masking those leaves Intent able to answer only <wait>.
        named_special_ids = set(
            self.tokenizer.convert_tokens_to_ids(
                list(self.tokenizer.special_tokens_map.values())
            )
        )
        forbidden_token_ids = sorted(named_special_ids - {end_token_id})
        context = multiprocessing.get_context("spawn")
        self.connections: list[Connection] = []
        self.processes: list[multiprocessing.Process] = []
        nccl_port = find_available_port("127.0.0.1")
        atexit.register(self.shutdown)
        try:
            for rank, gpu in enumerate(devices):
                parent, child = context.Pipe()
                process = context.Process(
                    target=run_intent_rank,
                    args=(
                        child,
                        str(intent_path),
                        str(intent_adapter_path),
                        gpu,
                        rank,
                        len(devices),
                        nccl_port,
                        max_context_tokens,
                        memory_fraction,
                        end_token_id,
                        forbidden_token_ids,
                        max_new_tokens,
                        kv_window_tokens,
                    ),
                    daemon=True,
                )
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            self.receive()
        except BaseException:
            self.shutdown(abort=True)
            raise

    def receive(self) -> IntentReply:
        replies = []
        for connection in self.connections:
            ready = wait(
                [connection, *(process.sentinel for process in self.processes)],
                timeout=RANK_REPLY_TIMEOUT_S,
            )
            if connection not in ready:
                raise RuntimeError("Intent rank exited or timed out")
            else:
                pass
            reply: IntentReply = connection.recv()
            if reply.error is not None:
                raise RuntimeError(reply.error)
            else:
                replies.append(reply)
        return replies[0]

    def open(self, session_id: str, description: dict[str, str]) -> None:
        self.sessions[session_id] = IntentSession(
            record={
                "sample_id": session_id,
                "blocks": [],
                "assistant_description_override": description,
                "canonical": {"source": {"metadata": ""}, "text_tokens": []},
            }
        )

    @torch.inference_mode()
    def append(
        self,
        session_id: str,
        frames: np.ndarray,
        user_text: str,
        block_index: int,
        cancelled: Event,
    ) -> IntentPlan:
        if cancelled.is_set():
            raise RuntimeError("Intent session cancelled")
        else:
            pass
        session = self.sessions[session_id]
        block = {
            "start_ms": block_index * BLOCK_MS,
            "end_ms": (block_index + 1) * BLOCK_MS,
            "frame_start": block_index * FRAMES_PER_BLOCK,
            "frame_stop": (block_index + 1) * FRAMES_PER_BLOCK,
        }
        session.record["blocks"].append(block)
        session.record["canonical"]["text_tokens"].extend(
            {
                "role": "user",
                "token_id": token_id,
                "start_ms": block["start_ms"],
                "commit_ms": (block["start_ms"] + block["end_ms"]) / 2,
            }
            for token_id in self.tokenizer.encode(user_text, add_special_tokens=False)
        )
        visual = intent_conditioning.visual_patch(self.processor, frames)
        session.visuals["user", block_index] = visual
        prefix = intent_conditioning.serialize(
            session.record,
            self.tokenizer,
            session.visuals,
            stop_block=block_index,
            assistant_bodies=session.bodies,
            generation=True,
        )
        session.description_tokens = sum(
            group["end"] - group["start"]
            for group in prefix["text_groups"]
            if group["section"] == "assistant_description"
        )
        input_ids = torch.as_tensor(prefix["input_ids"], dtype=torch.long).reshape(
            1, -1
        )
        if session.input_ids is not None and not torch.equal(
            input_ids[:, : session.input_ids.shape[1]], session.input_ids
        ):
            raise ValueError("Committed Intent input changed; start a new session")
        else:
            pass
        grid = torch.as_tensor(prefix["video_grid_thw"]).reshape(-1, 3)
        positions, _ = self.positions.get_rope_index(
            input_ids,
            (input_ids == self.config.video_token_id).long() * 2,
            video_grid_thw=grid,
            attention_mask=torch.ones_like(input_ids),
        )
        request = IntentPlanRequest(
            session_id,
            input_ids,
            positions[:, 0],
            visual["patches"].cpu(),
            torch.as_tensor(visual["grid"]),
            torch.tensor(prefix["keep"], dtype=torch.bool),
            min(span["start"] for span in prefix["input_spans"] if span["block"] >= 0),
        )
        for connection in self.connections:
            connection.send(request)
        plan = self.receive().plan
        if session.shared_h50 is None:
            session.shared_h50 = plan.shared_h50
        else:
            pass
        body_ids = plan.generated_ids[:-1]
        session.bodies[block_index] = body_ids
        session.input_ids = torch.cat(
            (input_ids, torch.tensor([plan.generated_ids])), dim=1
        )
        self.usages[session_id] = (plan.kv_tokens, plan.kv_bytes)
        return IntentPlan(
            shared_h50=session.shared_h50,
            plan_h50=plan.plan_h50,
            text=self.tokenizer.decode(body_ids, skip_special_tokens=False),
            description_tokens=session.description_tokens,
            kv_tokens=plan.kv_tokens,
            reused_tokens=plan.reused_tokens,
            evicted_tokens=plan.evicted_tokens,
            graph_replays=plan.graph_replays,
        )

    def usage(self, session_id: str) -> tuple[int, int]:
        return self.usages.get(session_id, (0, 0))

    def close(self, session_id: str) -> None:
        if session_id in self.usages:
            for connection in self.connections:
                connection.send(session_id)
            self.receive()
        else:
            pass
        self.sessions.pop(session_id, None)
        self.usages.pop(session_id, None)

    def shutdown(self, *, abort: bool = False) -> None:
        if not abort:
            for connection in self.connections:
                try:
                    connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
            for process in self.processes:
                process.join(timeout=10)
        else:
            pass
        for process in self.processes:
            if process.is_alive():
                process.terminate()
            else:
                pass
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
            else:
                pass
        for connection in self.connections:
            connection.close()
        self.processes.clear()
        self.connections.clear()
