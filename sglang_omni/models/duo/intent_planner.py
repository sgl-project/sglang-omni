# SPDX-License-Identifier: Apache-2.0
"""Duo Intent planner: appends each block's ChatML to the session's Intent input and asks the tensor-parallel Intent ranks for its plan.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/intent.py and intent_conditioning.py.
"""

import atexit
import gc
import hashlib
import os
import traceback
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Event

import numpy as np
import torch
from sglang.srt.utils.gc_utils import freeze_gc
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from sglang_omni.models.duo.block_spec import FRAMES_PER_BLOCK, FRAMES_PER_SECOND
from sglang_omni.models.duo.intent_srt import IntentH50Worker, SRTPlan
from sglang_omni.models.duo.rank_group import exchange, start_ranks, stop_ranks
from sglang_omni.utils.connection import find_available_port

INTENT_SHORTEST_EDGE = 1024
INTENT_LONGEST_EDGE = 16384
INTRO = (
    " You are the assistant in a real-time full-duplex video call.\n"
    "The assistant's visual appearance and scene are described as follows:\n\""
)
INSTRUCTION = (
    '"\nPredict what the assistant should say in the next chunk. Output <wait> '
    "if the assistant is waiting or continuing an unfinished utterance.\n"
)
SPEECH_CUE = "In this chunk, the assistant should say:"
DESCRIPTION_FIELDS = ("appearance", "environment", "initial_pose")


@dataclass(kw_only=True)
class IntentSession:
    # Note (Junnan Li): The next block's input starts with these tokens: the system turn before the first block, then the newline that closes the previous reply, whose <|im_end|> the ranks already hold.
    pending_ids: list[int]
    shared_rows: list[bool]
    next_position: int = 0
    shared_h50: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class IntentPlan:
    shared_h50: torch.Tensor
    plan_h50: torch.Tensor
    text: str
    kv_tokens: int
    reused_tokens: int
    evicted_tokens: int
    graph_replays: int


@dataclass(frozen=True)
class IntentPlanRequest:
    """A block's new tokens after the session's KV, with their MRoPE positions; the first block also carries the system turn's length and its shared rows."""

    session_id: str
    input_ids: list[int]
    positions: torch.Tensor
    patches: torch.Tensor
    grid: torch.Tensor
    shared_rows: torch.Tensor | None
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
    rank: int,
    devices: tuple[int, ...],
    model_path: str,
    adapter_path: str,
    nccl_port: int,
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
            device=devices[rank],
            tp_rank=rank,
            tp_size=len(devices),
            nccl_port=nccl_port,
            memory_fraction=memory_fraction,
            kv_window_tokens=kv_window_tokens,
        )
        gc.collect()
        freeze_gc(f"Intent rank {rank}")
        connection.send(IntentReply())
        while True:
            request: IntentPlanRequest | str | None = connection.recv()
            if request is None:
                return
            elif isinstance(request, str):
                worker.close(request)
                connection.send(IntentReply())
            else:
                try:
                    plan = worker.plan(
                        request.session_id,
                        request.input_ids,
                        request.positions,
                        patches=request.patches,
                        grid=request.grid,
                        shared_rows=request.shared_rows,
                        end_token_id=end_token_id,
                        forbidden_token_ids=forbidden_token_ids,
                        max_new_tokens=max_new_tokens,
                        prefix_tokens=request.prefix_tokens,
                    )
                except Exception:
                    # Note (Junnan Li): A plan fails only its session: the rank drops that session and keeps serving the others.
                    worker.close(request.session_id)
                    connection.send(IntentReply(error=traceback.format_exc()))
                else:
                    connection.send(IntentReply(plan=plan if rank == 0 else None))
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
        chunk_token: str,
        adapter_weights: dict[str, str],
        devices: tuple[int, ...],
        kv_window_tokens: int,
        max_new_tokens: int,
        memory_fraction: float,
    ) -> None:
        if adapter_weights != {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(intent_adapter_path.glob("*.safetensors"))
        }:
            raise ValueError(
                "Intent adapter differs from the one Realization was trained with"
            )
        else:
            pass
        self.tokenizer = AutoTokenizer.from_pretrained(
            intent_adapter_path, local_files_only=True
        )
        self.chunk_token = chunk_token
        self.video_processor = AutoProcessor.from_pretrained(
            intent_path, local_files_only=True
        ).video_processor
        self.video_processor.size = {
            "shortest_edge": INTENT_SHORTEST_EDGE,
            "longest_edge": INTENT_LONGEST_EDGE,
        }
        self.config = AutoConfig.from_pretrained(intent_path, local_files_only=True)
        self.positions = IntentPositions(self.config)
        self.user_end_ids = self.encode("<|im_end|>\n<|im_start|>assistant\n")
        self.blank_ids = self.encode("<blank>")
        self.reply_end_ids = self.encode("<|im_end|>\n")[1:]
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
        self.connections: list[Connection] = []
        self.processes: list[BaseProcess] = []
        atexit.register(self.shutdown)
        start_ranks(
            run_intent_rank,
            devices,
            str(intent_path),
            str(intent_adapter_path),
            find_available_port("127.0.0.1"),
            memory_fraction,
            end_token_id,
            forbidden_token_ids,
            max_new_tokens,
            kv_window_tokens,
            group="Intent",
            connections=self.connections,
            processes=self.processes,
            stop=partial(self.shutdown, abort=True),
        )

    def exchange(self, command: IntentPlanRequest | str) -> IntentReply:
        return exchange(
            self.connections,
            self.processes,
            command,
            group="Intent",
            stop=partial(self.shutdown, abort=True),
        )[0]

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def open(self, session_id: str, description: dict[str, str]) -> None:
        fields = [description[key].strip() for key in DESCRIPTION_FIELDS]
        if not all(fields):
            raise ValueError("Missing Assistant appearance/environment/initial_pose")
        else:
            pass
        text = " ".join(fields)
        if any(control in text for control in ("<|", "<wait>", "<blank>", "<chunk_")):
            raise ValueError("Assistant description contains protocol controls")
        else:
            pass
        # Note (Junnan Li): The Duo release encodes the ChatML piece by piece; Realization reads the description and the speech cue rows.
        pieces = (
            (self.encode("<|im_start|>system\n" + self.chunk_token + INTRO), False),
            (self.encode(text), True),
            (self.encode(INSTRUCTION), False),
            (self.encode(SPEECH_CUE), True),
            (
                self.encode("<|im_end|>\n<|im_start|>assistant\n<wait><|im_end|>\n"),
                False,
            ),
        )
        self.sessions[session_id] = IntentSession(
            pending_ids=[token for ids, _ in pieces for token in ids],
            shared_rows=[shared for ids, shared in pieces for _ in ids],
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
        # Note (Junnan Li): Qwen3-VL merges frame pairs, so the block's 17 frames are padded with a copy of the last.
        video = self.video_processor(
            videos=[np.concatenate([frames, frames[-1:]], axis=0)],
            do_sample_frames=False,
            return_tensors="pt",
        )
        grid = video["video_grid_thw"][0].tolist()
        temporal, height, width = grid
        video_pads = "<|video_pad|>" * (
            height * width // self.video_processor.merge_size**2
        )
        frame_start = block_index * FRAMES_PER_BLOCK
        # Note (Junnan Li): Duo was trained on each frame pair's absolute time, not the processor's own timestamps.
        timed_video = "".join(
            f"<{min(frame_start + 2 * pair + 1, frame_start + FRAMES_PER_BLOCK - 1) / FRAMES_PER_SECOND:.1f} seconds>"
            f"<|vision_start|>{video_pads}<|vision_end|>"
            for pair in range(temporal)
        )
        input_ids = (
            session.pending_ids
            + self.encode("<|im_start|>user\n" + timed_video)
            + (self.encode(user_text) or self.blank_ids)
            + self.user_end_ids
        )
        input_tensor = torch.tensor([input_ids])
        positions, _ = self.positions.get_rope_index(
            input_tensor,
            (input_tensor == self.config.video_token_id).long() * 2,
            video_grid_thw=torch.tensor([grid]),
            attention_mask=torch.ones_like(input_tensor),
        )
        # Note (Junnan Li): get_rope_index starts each text or video run right after the previous run's largest position, so a block's positions are its own plus where the history ends.
        positions = positions[:, 0] + session.next_position
        first = session.shared_h50 is None
        plan = self.exchange(
            IntentPlanRequest(
                session_id,
                input_ids,
                positions,
                video["pixel_values_videos"].contiguous(),
                torch.tensor(grid),
                (
                    torch.tensor(
                        session.shared_rows
                        + [False] * (len(input_ids) - len(session.shared_rows))
                    )
                    if first
                    else None
                ),
                len(session.shared_rows),
            )
        ).plan
        if first:
            session.shared_h50 = plan.shared_h50
        else:
            pass
        session.pending_ids = self.reply_end_ids
        session.next_position = int(positions.max()) + 1 + len(plan.generated_ids)
        self.usages[session_id] = (plan.kv_tokens, plan.kv_bytes)
        return IntentPlan(
            shared_h50=session.shared_h50,
            plan_h50=plan.plan_h50,
            text=self.tokenizer.decode(
                plan.generated_ids[:-1], skip_special_tokens=False
            ),
            kv_tokens=plan.kv_tokens,
            reused_tokens=plan.reused_tokens,
            evicted_tokens=plan.evicted_tokens,
            graph_replays=plan.graph_replays,
        )

    def usage(self, session_id: str) -> tuple[int, int]:
        return self.usages.get(session_id, (0, 0))

    def close(self, session_id: str) -> None:
        if session_id in self.usages:
            self.exchange(session_id)
        else:
            pass
        self.sessions.pop(session_id, None)
        self.usages.pop(session_id, None)

    def shutdown(self, *, abort: bool = False) -> None:
        stop_ranks(self.connections, self.processes, abort=abort)
