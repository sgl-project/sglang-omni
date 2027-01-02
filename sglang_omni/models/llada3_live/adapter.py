# SPDX-License-Identifier: Apache-2.0
"""Map 400 ms session units to retained AR requests and duplex decisions."""

from __future__ import annotations

import json
from array import array
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.llada3_live.audio import AudioConfig, StreamingAudio
from sglang_omni.models.llada3_live.config import CONTEXT_LENGTH
from sglang_omni.models.llada3_live.protocol import (
    MAX_BLOCK_TOKENS,
    REPETITION_WINDOW,
    DelegationStream,
    DuplexProtocol,
    session_prompt,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, PCM16, TEXT, TOOL_RESPONSE
from sglang_omni.proto.tools import tool_responses_of
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)


@dataclass
class Call:
    tags: DelegationStream
    sampling: dict[str, int | float]
    penalty: float
    feedback: deque[str] = field(default_factory=deque)
    history: deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=8))
    first: bool = True
    is_last_block_open: bool = False
    spoken_ids: list[int] = field(default_factory=list)
    spoken_text: str = ""
    recent_words: list[int] = field(default_factory=list)


class LiveAdapter(ARSessionAdapter):
    def __init__(self, root: Path, device: str, capture: bool) -> None:
        config = json.loads((root / "config.json").read_text())
        self.duplex = config["duplex"]
        self.tokenizer = get_tokenizer(str(root), trust_remote_code=False)
        text = config["thinker_config"]["text_config"]
        self.vocabulary_size = text["vocab_size"]
        self.valid_tokens = text["self_spec_config"]["valid_vocab_size"]
        self.mask_token = text["mask_token_id"]
        self.protocol = DuplexProtocol(self.tokenizer, self.duplex["protocol"])
        if not (
            0 < self.valid_tokens <= self.vocabulary_size
            and 0 <= self.mask_token < self.vocabulary_size
            and config.get("audio_token_id")
            == config["thinker_config"].get("audio_token_id")
            == self.protocol.pad
        ):
            raise ValueError("Inconsistent Thinker audio token or vocabulary bounds")
        else:
            self.audio = StreamingAudio(
                root,
                AudioConfig.model_validate(config["thinker_config"]["audio_config"]),
                device,
                capture,
            )
        # note (SolarisAdams): A decision is the first token. Its posterior is independent of the speech token sampling policy and the final ChatML delimiter.
        ids = self.duplex["protocol"]["ids"]
        self.state_ids = torch.tensor(
            [ids[key] for key in ("response", "backchannel", "listen", "silence")],
            device=device,
        )
        self.control_mask = torch.zeros(
            self.vocabulary_size, dtype=torch.bool, device=device
        )
        self.control_mask[list(self.protocol.special)] = True
        self.calls: dict[SessionIdentity, Call] = {}

    def open(self, identity: SessionIdentity, request: OmniRequest) -> TimedChunk:
        prompt = session_prompt(
            request.params.get("instructions"), self.duplex["system_prompt"]
        )
        tokens = self.protocol.system_ids(prompt)
        first, _ = self.protocol.chunk_ids(True)
        if len(tokens) + len(first) + MAX_BLOCK_TOKENS > CONTEXT_LENGTH:
            raise ValueError("System prompt leaves no space for a duplex block")
        else:
            sampling = {"temperature": 0, **(request.params.get("sampling") or {})}
            penalty = sampling.pop("repetition_penalty", 1.0)
            self.calls[identity] = Call(
                DelegationStream(*self.protocol.delimiters), sampling, penalty
            )
            return TimedChunk(TEXT, 0, 0, -1, {"prompt": tokens})

    def control(self, identity: SessionIdentity, event: TimedChunk) -> None:
        if event.format != TOOL_RESPONSE:
            return
        else:
            for result in tool_responses_of(event):
                message = dict(
                    type="task_event",
                    task_id=result.id,
                    status="completed",
                    result=result.response,
                )
                self.calls[identity].feedback.append(
                    json.dumps(message, ensure_ascii=False).replace("<", "\\u003c")
                    + "\n"
                )

    def close(self, identity: SessionIdentity) -> None:
        self.calls.pop(identity, None)

    def finish_input(
        self, identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        return payload

    def build(
        self, identity: SessionIdentity, chunk: TimedChunk, payload: StagePayload
    ) -> SGLangARRequestData:
        call = self.calls[identity]
        spans = []
        forced = None
        if chunk.seq == -1:
            prompt = chunk.payload["prompt"]
            ids, forced = prompt[:-1], prompt[-1]
        elif (
            chunk.modality != AUDIO
            or chunk.format != PCM16
            or not isinstance(chunk.payload, bytes)
        ):
            raise ValueError("Expected PCM16 audio")
        else:
            feedback = call.feedback.popleft() if call.feedback else ""
            ids, start = self.protocol.chunk_ids(
                call.first, feedback, call.is_last_block_open
            )
            rows = self.audio.encode(chunk.payload, call.history)
            spans.append(EmbeddingSpan(start=start, end=start + 5, input_embeds=rows))
        budget = 1 if forced is not None else MAX_BLOCK_TOKENS
        if call.tags.active or call.tags.depth:
            # note (buffett0323): A quiet block may still end an unfinished reply or continue an open delegation.
            stop_token_ids = {self.protocol.im_end}
        else:
            # note (buffett0323): Any other quiet block has no content, so it stops at its state and the next prefill adds im_end without a decode forward.
            stop_token_ids = {self.protocol.im_end, *self.protocol.quiet_ids}
        sampling = SamplingParams(
            max_new_tokens=budget,
            stop_token_ids=stop_token_ids,
            **(call.sampling if forced is None else {"temperature": 0}),
        )
        sampling.normalize(self.tokenizer)
        sampling.verify(self.vocabulary_size)
        request = Req(
            payload.request_id,
            "",
            array("q", ids),
            sampling,
            stream=False,
            eos_token_ids={self.protocol.im_end},
            vocab_size=self.vocabulary_size,
            priority=100 if forced is not None else 0,
        )
        request.tokenizer = self.tokenizer
        unit = SGLangARRequestData(
            req=request,
            input_ids=torch.tensor(ids),
            unit_embedding_spans=spans,
            stage_payload=payload,
            max_new_tokens=budget,
            enforce_request_limits=True,
        )
        unit.model_inputs = {"forced": forced, "owner": identity}
        return unit

    def plan_history_cut(
        self,
        identity: SessionIdentity,
        request_data: SGLangARRequestData,
        history_length: int,
        history_capacity: int,
    ) -> HistoryCut | None:
        if history_length > history_capacity:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: LLaDA3.0-Live context exhausted"
            )
        else:
            return None

    def result(
        self, identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        payload = request_data.stage_payload
        if "complete" in request_data.model_inputs:
            return payload
        else:
            pass
        call = self.calls[identity]
        ids = list(request_data.output_ids)
        forced = request_data.model_inputs["forced"]
        if forced is not None:
            if ids != [forced]:
                raise RuntimeError("Lost the final system prompt token")
            else:
                payload.data = {"opened": True}
        elif not ids or ids[-1] not in {
            self.protocol.im_end,
            *self.protocol.quiet_ids,
        }:
            raise RuntimeError("Thinker exceeded the block token budget")
        else:
            call.is_last_block_open = ids[-1] != self.protocol.im_end
            if call.is_last_block_open:
                ids.append(self.protocol.im_end)
            else:
                pass
            decision = self.protocol.parse(call.tags, ids)
            call.first = False
            if decision["state"] == "listen":
                call.spoken_ids.clear()
                call.spoken_text = ""
            else:
                pass
            if decision["state"] in ("response", "backchannel"):
                call.spoken_ids.extend(decision["text_token_ids"])
            else:
                pass
            text = self.tokenizer.decode(
                call.spoken_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if not text.startswith(call.spoken_text):
                raise ValueError("Decoded speech changed a committed prefix")
            elif decision["turn_eos"] and text.endswith("\ufffd"):
                decision["protocol_errors"].append("incomplete_utf8")
            else:
                pass
            text = text.rstrip("\ufffd")
            decision["text"] = text[len(call.spoken_text) :]
            call.spoken_text = text
            if decision["turn_eos"]:
                call.spoken_ids.clear()
                call.spoken_text = ""
            else:
                pass
            if (
                decision["turn_eos"]
                or decision["state"] == "listen"
                or decision["protocol_errors"]
            ):
                call.recent_words.clear()
            elif call.penalty != 1 and decision["state"] in ("response", "backchannel"):
                call.recent_words.extend(decision["text_token_ids"])
                del call.recent_words[:-REPETITION_WINDOW]
            else:
                pass
            payload.data = dict(
                decision,
                speak_probability=float(request_data.model_inputs["speak_probability"]),
            )
        request_data.model_inputs["complete"] = True
        return payload
