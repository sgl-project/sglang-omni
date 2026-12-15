# SPDX-License-Identifier: Apache-2.0
"""Interleave forced text rows and acoustic feedback on the dots runner."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from queue import Queue

import torch
from sglang.srt.managers.schedule_batch import FINISH_MATCHED_TOKEN, ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.amphionlive.frame_payloads import ReplyDoneReason
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES
from sglang_omni.models.amphionlive.talker_text import ReplyText
from sglang_omni.models.dots_tts.flow_head import DotsFlowState
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.request_builders import DotsTTSSGLangRequestData
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.sglang_backend.request_data import session_prefill_rows
from sglang_omni.scheduling.types import SchedulerRequest


@dataclass
class SpeechReply:
    """One flow slot per reply, retained while a frame waits for more text."""

    reply_id: int
    next_patch_frame: int
    text: ReplyText = field(default_factory=ReplyText)
    flow: DotsFlowState | None = None
    text_end_sent: bool = False
    reason: ReplyDoneReason | None = None

    @property
    def patches(self) -> int:
        return self.flow.decoded_patches if self.flow is not None else 0


@dataclass(kw_only=True)
class SpeechRequest(DotsTTSSGLangRequestData):
    """A unit ends on a feedback row, even when more text follows next frame."""

    reply: SpeechReply
    text_ids: list[int]
    silence: tuple[torch.Tensor, ...]
    deadline: float | None
    text_index: int = 0
    force_text: bool = False
    cancelled: bool = False

    def feed(self, embedding: torch.Tensor) -> None:
        row = embedding.detach().reshape(-1)
        self.pending_feedback_queue.append(row)
        self.decode_input_embeds.append(row)


class SpeechInbox(Queue[IncomingMessage]):
    """Flag a running AR step before the scheduler consumes its queued abort."""

    def __init__(self, active: dict[str, SpeechRequest]) -> None:
        super().__init__()
        self.active = active

    def put(
        self, message: IncomingMessage, block: bool = True, timeout: float | None = None
    ) -> None:
        if (
            message.type == "abort"
            and (request := self.active.get(message.request_id)) is not None
        ):
            request.cancelled = True
        else:
            pass
        super().put(message, block, timeout)


class SpeechRunner(DotsTTSModelRunner):
    """Use native session EXTEND and the dots feedback buffer for subsequent rows."""

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        rows = []
        for index, request in enumerate(requests):
            data: SpeechRequest = request.data
            self.request_data[request.request_id] = data
            if data.reply.flow is None:
                data.reply.flow, _ = self.model.flow.new_batched_request(
                    prompt_latents=None,
                    speaker_embedding=data.state.speaker_embedding,
                    speaker_scale=data.state.speaker_scale,
                    rng=data.state.seed,
                )
            else:
                pass
            rows.append(
                session_prefill_rows(
                    data,
                    self.model.get_input_embeddings(),
                    forward_batch.input_ids.device,
                    prefix_len=forward_batch.extend_prefix_lens_cpu[index],
                    extend_len=forward_batch.extend_seq_lens_cpu[index],
                )
            )
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=torch.cat(rows))
        )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        hidden = self.hidden_states(result)
        rows = hidden.reshape(-1, hidden.shape[-1]).split(
            forward_batch.extend_seq_lens_cpu
        )
        self.advance(result, requests, torch.stack([row[-1] for row in rows]))

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        hidden = self.hidden_states(result)
        self.advance(result, requests, hidden.reshape(-1, hidden.shape[-1]))

    def advance(
        self,
        result: GenerationBatchResult,
        requests: list[SchedulerRequest],
        hidden: torch.Tensor,
    ) -> None:
        acoustic: list[SpeechRequest] = []
        indices = []
        tokens = []
        for index, request in enumerate(requests):
            data: SpeechRequest = request.data
            token = data.control_token_id
            if data.cancelled:
                data.req.finished_reason = FINISH_MATCHED_TOKEN(token)
            elif data.force_text:
                data.text_index += 1
                token = data.text_ids[data.text_index]
                data.feed(
                    self.model.get_input_embeddings()(
                        torch.tensor([token], device=hidden.device)
                    )
                )
                data.force_text = False
            else:
                acoustic.append(data)
                indices.append(index)
            tokens.append(token)
        result.next_token_ids = torch.tensor(
            tokens, dtype=torch.long, device=hidden.device
        )
        if acoustic:
            self.generate_patches(
                acoustic, hidden if len(acoustic) == len(requests) else hidden[indices]
            )
        else:
            pass

    def generate_patches(self, rows: list[SpeechRequest], hidden: torch.Tensor) -> None:
        flow = self.model.flow
        can_end = [
            row.reply.text_end_sent and row.text_index + 1 >= len(row.text_ids)
            for row in rows
        ]
        silence = {
            i: row.silence[row.reply.patches]
            for i, row in enumerate(rows)
            if not can_end[i] and row.reply.patches < len(row.silence)
        }
        steps = flow.decode_batch(
            [row.reply.flow for row in rows],
            hidden_states=hidden,
            num_steps=[row.state.num_steps for row in rows],
            ode_methods=[row.state.ode_method for row in rows],
            guidance_scales=[row.state.guidance_scale for row in rows],
            eos_thresholds=[row.state.eos_threshold for row in rows],
            check_eos=can_end,
            append_hidden=False,
            preroll_patches=silence,
        )
        finished = flow.resolve_batched_eos()
        for i, (row, step, eos) in enumerate(zip(rows, steps, finished, strict=True)):
            if row.cancelled:
                row.req.finished_reason = FINISH_MATCHED_TOKEN(row.control_token_id)
                continue
            else:
                row.feed(step.feedback_embedding.to(hidden))
            row.force_text = row.text_index + 1 < len(row.text_ids)
            if eos:
                row.reply.reason = "eos"
            elif row.reply.patches >= DEFAULT_MAX_PATCHES:
                row.reply.reason = "max_patches"
            elif row.deadline is not None and time.monotonic() >= row.deadline:
                row.reply.reason = "eos_drain_timeout"
            else:
                pass
            if row.reply.reason is not None:
                row.req.finished_reason = FINISH_MATCHED_TOKEN(row.control_token_id)
            else:
                pass
            row.latest_latent_patch = step.latent_patch.detach()
            row.stream_metadata = {
                "modality": "audio_latents",
                "stream": True,
                "preroll": i in silence,
                "reason": row.reply.reason,
            }

    def reset_request(self, request_id: str) -> None:
        self.request_data.pop(request_id, None)

    def on_request_finished(self, request_id: str, req_data: SpeechRequest) -> None:
        self.reset_request(request_id)
