# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Thinker for AmphionLive-1.0 on SGLang-Omni streaming sessions."""

from __future__ import annotations

import logging
import math
import re
import time
from array import array
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from transformers import PretrainedConfig, PreTrainedTokenizerBase

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.amphionlive.config import (
    DEFAULT_COALESCE_MS,
    EXTRA_THINKER_REQUEST_SLOTS,
)
from sglang_omni.models.amphionlive.fusion import (
    DuplexHeads,
    validate_null_logit_penalty,
)
from sglang_omni.models.amphionlive.spec import (
    FRAME_DURATION_MS,
    SUPPORTED_PROMPT_LANGUAGES,
    SUPPORTED_SESSION_MODES,
    AmphionLiveSpec,
    DecodePresetSpec,
    PromptLanguage,
    SessionMode,
    SessionPromptLayout,
    YieldReadoutMode,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    get_decode_cuda_graph_max_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

AMPHIONLIVE_QWEN35_ARCH = "AmphionLiveQwen35ForCausalLM"
AMPHIONLIVE_QWEN3_ARCH = "AmphionLiveQwen3ForCausalLM"
DUPLEX_HEAD_WEIGHT_PREFIXES: tuple[str, ...] = (
    "audio_proj.",
    "audio_yield_head.",
    "control_embedding.",
    "control_head.",
    "fusion.",
)
DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_MAX_TOOL_TOKENS = 512
DEFAULT_VOICE_RMS_THRESHOLD = 0.02
DEFAULT_REPLAY_MAX_FRAMES = 25
RECENT_USER_HISTORY_FRAMES = 64
BARGE_IN_QUIET_TOLERANCE_FRAMES = 3
USER_RUN_QUIET_TOLERANCE_FRAMES = 1
IDLE_PAUSE_QUIET_FRAMES = 37
EXTRA_REQUEST_SLOTS = max(
    REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV, EXTRA_THINKER_REQUEST_SLOTS
)
DEFAULT_OPENING_SYSTEM_TOKENS = 24
HYBRID_DECODE_GRAPH_BUFFER_SLOTS = 64
MAX_SPEECH_GRACE_FRAMES = 20
FRAME_DURATION_SECONDS = FRAME_DURATION_MS / 1000.0
FRAME_ROUNDING_EPSILON = 1e-9
TALKER_SPEAKING_CONTROL_FORMAT = "session"
TALKER_SPEAKING_CONTROL_TYPE = "amphionlive.talker_speaking"

FUNCTION_ENVELOPE_PATTERN = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAMETER_PATTERN = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.S)
IDENTIFIER_PATTERN = re.compile(r"[^\s<>]+")

EngineOverrideValue = str | int | float | bool | list[int] | list[str] | None
ToolCallPayload = dict[str, str | dict[str, str]]
ThinkerFramePayload = dict[
    str,
    int | float | bool | str | None | list[ToolCallPayload] | dict[str, float],
]
UnitPhase = Literal[
    "frame_step",
    "system_prefix",
    "header_burst",
    "decision_word",
    "tool_burst",
    "tool_close_tail",
]
ReplyDoneReason = Literal["eos", "yield", "next_reply", "session_end"]


@dataclass(frozen=True, kw_only=True)
class ParsedToolCall:
    """Validated AmphionLive XML-style tool call."""

    name: str
    arguments: dict[str, str]
    text: str
    delegate_mode: str | None = None

    def to_payload_dict(self) -> dict[str, str | dict[str, str]]:
        payload: dict[str, str | dict[str, str]] = {
            "name": self.name,
            "arguments": dict(self.arguments),
            "text": self.text,
        }
        if self.delegate_mode is not None:
            payload["delegate_mode"] = self.delegate_mode
        else:
            pass
        return payload


def parse_tool_call(call_text: str) -> tuple[str | None, dict[str, str]]:
    """Extract function name and string parameters from a tool call block."""
    match = FUNCTION_ENVELOPE_PATTERN.search(call_text)
    if match is None:
        return None, {}
    else:
        arguments = {
            param_name.strip(): param_value
            for param_name, param_value in PARAMETER_PATTERN.findall(match.group(2))
        }
        return match.group(1).strip(), arguments


def checked_tool_call(
    call_text: str, *, delegate_mode: str | None = None
) -> ParsedToolCall:
    """Validate a complete tool_call envelope and return a structured ParsedToolCall."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    if not call_text.startswith(open_tag) or not call_text.endswith(close_tag):
        raise ValueError("Invalid generated tool call: incomplete envelope")
    else:
        pass
    envelope_body = call_text[len(open_tag) : -len(close_tag)].strip()
    match = FUNCTION_ENVELOPE_PATTERN.fullmatch(envelope_body)
    if match is None or IDENTIFIER_PATTERN.fullmatch(match.group(1).strip()) is None:
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    arguments: dict[str, str] = {}
    previous_end = 0
    parameter_payload = match.group(2)
    for parameter_match in PARAMETER_PATTERN.finditer(parameter_payload):
        if parameter_payload[previous_end : parameter_match.start()].strip():
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        param_name = parameter_match.group(1).strip()
        param_value = parameter_match.group(2)
        if IDENTIFIER_PATTERN.fullmatch(param_name) is None or param_name in arguments:
            raise ValueError(
                "Invalid generated tool call: malformed or duplicate parameter"
            )
        else:
            pass
        arguments[param_name] = param_value
        previous_end = parameter_match.end()
    if parameter_payload[previous_end:].strip():
        raise ValueError("Invalid generated tool call: malformed parameters")
    else:
        pass
    function_name = match.group(1).strip()
    resolved_delegate_mode = delegate_mode if function_name == "delegate" else None
    return ParsedToolCall(
        name=function_name,
        arguments=arguments,
        text=call_text,
        delegate_mode=resolved_delegate_mode,
    )


def seconds_to_frame_count(duration_seconds: float) -> int:
    """Convert a non-negative duration in seconds to an 80 ms frame count."""
    if duration_seconds <= 0.0:
        return 0
    else:
        return math.ceil(
            float(duration_seconds) / FRAME_DURATION_SECONDS - FRAME_ROUNDING_EPSILON
        )


def decode_tokens_text(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
    *,
    keep_special: bool = False,
) -> str:
    """Decode Thinker token IDs using the checkpoint tokenizer."""
    if not token_ids:
        return ""
    else:
        return tokenizer.decode(token_ids, skip_special_tokens=not keep_special)


def is_duplex_head_weight_name(weight_name: str) -> bool:
    """Return whether a safetensors weight key belongs to duplex_heads.safetensors."""
    return weight_name.startswith(DUPLEX_HEAD_WEIGHT_PREFIXES)


class DecodeEmbeddingBufferMixin:
    """Share the static decode embedding buffer used during CUDA graph capture and replay."""

    pending_decode_embeds: torch.Tensor | None
    decode_embeds_buffer: torch.Tensor | None

    def ensure_decode_embeds_buffer(self, max_batch_size: int) -> torch.Tensor:
        """Allocate or reuse the static GPU decode embedding buffer for CUDA graphs."""
        embed_weight = self.get_input_embeddings().weight
        target_slots = max(1, int(max_batch_size))
        if (
            self.decode_embeds_buffer is None
            or self.decode_embeds_buffer.shape[0] < target_slots
            or self.decode_embeds_buffer.device != embed_weight.device
            or self.decode_embeds_buffer.dtype != embed_weight.dtype
        ):
            self.decode_embeds_buffer = torch.zeros(
                (target_slots, int(embed_weight.shape[1])),
                dtype=embed_weight.dtype,
                device=embed_weight.device,
            )
        else:
            pass
        return self.decode_embeds_buffer

    def set_decode_input_embeds(self, decode_embeds: torch.Tensor | None) -> None:
        if decode_embeds is None:
            self.pending_decode_embeds = None
        elif (
            self.decode_embeds_buffer is not None
            and decode_embeds.shape[0] <= self.decode_embeds_buffer.shape[0]
            and decode_embeds.device == self.decode_embeds_buffer.device
        ):
            self.decode_embeds_buffer[: decode_embeds.shape[0]].copy_(
                decode_embeds.to(dtype=self.decode_embeds_buffer.dtype)
            )
            self.pending_decode_embeds = self.decode_embeds_buffer
        else:
            self.pending_decode_embeds = decode_embeds

    def select_input_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not forward_batch.forward_mode.is_decode():
            return input_embeds
        elif (
            self.decode_embeds_buffer is not None
            and input_ids.shape[0] <= self.decode_embeds_buffer.shape[0]
            and (
                self.pending_decode_embeds is self.decode_embeds_buffer
                or self.pending_decode_embeds is None
            )
        ):
            return self.decode_embeds_buffer[: input_ids.shape[0]]
        elif self.pending_decode_embeds is not None:
            return self.pending_decode_embeds[: input_ids.shape[0]]
        else:
            return input_embeds


class AmphionLiveQwen35ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3_5ForCausalLM):
    """SGLang Qwen3.5 hybrid backbone accepting projected prefill and decode embeddings."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.pending_decode_embeds: torch.Tensor | None = None
        self.decode_embeds_buffer: torch.Tensor | None = None

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor | PPProxyTensors:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner contract."""
        if input_embeds_are_projected is False:
            raise ValueError(
                "AmphionLiveQwen35ForCausalLM expects projected input_embeds"
            )
        else:
            pass
        if omni_prefill_rids is not None and len(omni_prefill_rids) == 0:
            raise ValueError("omni_prefill_rids cannot be empty when provided")
        else:
            pass
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Normalize HF model.language_model.* keys and skip duplex_heads.safetensors."""
        language_model_prefix = "model.language_model."

        def normalized_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if is_duplex_head_weight_name(name):
                    continue
                elif name.startswith(language_model_prefix):
                    yield f"model.{name[len(language_model_prefix) :]}", loaded_weight
                else:
                    yield name, loaded_weight

        loaded_params = super().load_weights(normalized_weights())
        if "model.embed_tokens.weight" not in loaded_params:
            raise RuntimeError(
                "AmphionLiveQwen35ForCausalLM failed to load model.embed_tokens.weight"
            )
        else:
            self.ensure_decode_embeds_buffer(HYBRID_DECODE_GRAPH_BUFFER_SLOTS)
            return loaded_params


class AmphionLiveQwen3ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3ForCausalLM):
    """SGLang Qwen3 full-attention backbone accepting projected prefill and decode embeddings."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.pending_decode_embeds: torch.Tensor | None = None
        self.decode_embeds_buffer: torch.Tensor | None = None

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner's contract."""
        if input_embeds_are_projected is False:
            raise ValueError(
                "AmphionLiveQwen3ForCausalLM expects projected input_embeds"
            )
        else:
            pass
        if omni_prefill_rids is not None and len(omni_prefill_rids) == 0:
            raise ValueError("omni_prefill_rids cannot be empty when provided")
        else:
            pass
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Skip duplex_heads.safetensors keys and allocate static decode embeds buffer."""

        def backbone_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if is_duplex_head_weight_name(name):
                    continue
                else:
                    yield name, loaded_weight

        super().load_weights(backbone_weights())
        self.ensure_decode_embeds_buffer(HYBRID_DECODE_GRAPH_BUFFER_SLOTS)


AmphionLiveBackboneModel = AmphionLiveQwen35ForCausalLM | AmphionLiveQwen3ForCausalLM


def register_amphionlive_models() -> None:
    """Register Qwen3.5 and Qwen3 AmphionLive Thinker wrappers in SGLang ModelRegistry."""
    ModelRegistry.models[AMPHIONLIVE_QWEN35_ARCH] = AmphionLiveQwen35ForCausalLM
    ModelRegistry.models[AMPHIONLIVE_QWEN3_ARCH] = AmphionLiveQwen3ForCausalLM


@dataclass(kw_only=True)
class ActiveReplyState:
    """State of the assistant reply currently open in Stage 1 Thinker."""

    reply_id: int
    start_frame: int
    token_ids: list[int] = field(default_factory=list)
    text_finished: bool = False
    sent_chars: int = 0
    speech_pending: bool = True


@dataclass(kw_only=True)
class DeferredOpening:
    reply_id: int | None
    forced: bool
    first_token_id: int | None
    text: str
    text_delta: str
    finished: bool
    tool_calls: list[ParsedToolCall]
    tool_call_error: str | None


@dataclass(kw_only=True)
class AmphionLiveSessionState:
    """Per-session 80 ms full-duplex state retained across streaming units."""

    mode: SessionMode
    decode_preset: DecodePresetSpec
    system_ids: list[int]
    prev_token_id: int
    idle_pause: bool = False
    replay_barge_in: bool = True
    replay_max_frames: int = DEFAULT_REPLAY_MAX_FRAMES
    max_tool_tokens: int = DEFAULT_MAX_TOOL_TOKENS
    voice_rms_threshold: float = DEFAULT_VOICE_RMS_THRESHOLD
    yield_null_logit_penalty: float = 0.0
    force_reply_frames: int = 0
    force_min_speech_blocks: int = 5
    force_result_frames: int = 0
    force_yield_blocks: int = 0
    apply_bias_window: bool = True
    fusion_rows: list[torch.Tensor] = field(default_factory=list)
    opening_chunk: TimedChunk | None = None
    position_count: int = 0
    fusion_history: torch.Tensor | None = None
    yield_audio_history: torch.Tensor | None = None
    frame_index: int = 0
    yield_consumed: bool = False
    is_open: bool = False
    in_header: bool = False
    reply_counter: int = 0
    active_reply: ActiveReplyState | None = None
    deferred_opening: DeferredOpening | None = None
    pending_inserts: list[list[int]] = field(default_factory=list)
    block_listening: list[bool] = field(default_factory=list)
    block_talking_over: list[bool] = field(default_factory=list)
    last_voice_frame: int | None = None
    answered: bool = True
    recent_yield_probs: list[float] = field(default_factory=list)
    yield_pending: bool = False
    yields_held: int = 0
    last_confirmed_speech: tuple[int, int] | None = None
    force_voice_blocks: int = 0
    force_speech_run: int = 0
    force_last_voice_frame: int | None = None
    result_wait_frames: int | None = None
    talk_over_run: int = 0
    talk_over_quiet: int = 0
    recent_users: deque[tuple[int, torch.Tensor, bool]] = field(
        default_factory=lambda: deque(maxlen=RECENT_USER_HISTORY_FRAMES)
    )
    pending_barge_frames: list[torch.Tensor] | None = None
    pending_replay_users: list[torch.Tensor] | None = None
    is_idle_paused: bool = False
    quiet_frames_since_reply: int = 0
    talker_speaking: bool = False
    talker_speaking_reply_id: int | None = None
    yielded_reply_ids: set[int] = field(default_factory=set)

    def update_talker_speaking(
        self,
        speaking: bool,
        *,
        reply_id: int | None = None,
    ) -> None:
        """Update Stage 2 Talker playback status and retire finished replies once silent."""
        if (
            not speaking
            and reply_id is not None
            and self.active_reply is not None
            and reply_id != self.active_reply.reply_id
        ):
            return
        else:
            pass
        self.talker_speaking = bool(speaking)
        self.talker_speaking_reply_id = reply_id
        if (
            not self.talker_speaking
            and self.active_reply is not None
            and self.active_reply.text_finished
        ):
            self.active_reply = None
        else:
            pass

    def is_reply_speaking(self) -> bool:
        """Return whether the active reply can yield while speaking or generating text."""
        return (
            self.active_reply is not None
            and self.active_reply.reply_id not in self.yielded_reply_ids
            and not self.active_reply.speech_pending
            and (self.talker_speaking or not self.active_reply.text_finished)
        )

    def is_speech_at(self, block_index: int, *, over_reply: bool = False) -> bool:
        if not 0 <= block_index < len(self.block_listening):
            return False
        elif over_reply:
            return self.block_talking_over[block_index]
        else:
            return self.block_listening[block_index]

    def is_bias_open(self, frame_index: int, user_frame_lag: int) -> bool:
        if not self.apply_bias_window:
            return True
        else:
            pass
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=False):
            self.last_voice_frame = frame_index
            self.answered = False
        else:
            pass
        if self.answered or self.last_voice_frame is None:
            return False
        else:
            frames_since_voice = frame_index - self.last_voice_frame
            bias_start, bias_end = self.decode_preset.bias_window
            return bias_start <= frames_since_voice <= bias_end

    def user_speech_run(
        self, frame_index: int, user_frame_lag: int, min_user_speech_frames: int
    ) -> int:
        block_index = frame_index - user_frame_lag
        speech_run = 0
        quiet_run = 0
        while (
            0 <= block_index < len(self.block_listening)
            and speech_run < min_user_speech_frames
        ):
            if self.is_speech_at(block_index, over_reply=True):
                speech_run += 1
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run > USER_RUN_QUIET_TOLERANCE_FRAMES:
                    break
                else:
                    pass
            block_index -= 1
        return speech_run

    def is_result_unanswered(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.result_wait_frames is None:
            return False
        else:
            pass
        user_talking = self.is_speech_at(frame_index - user_frame_lag, over_reply=False)
        if (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
            or user_talking
        ):
            self.result_wait_frames = 0
            return False
        else:
            self.result_wait_frames += 1
            return self.result_wait_frames >= self.force_result_frames

    def should_force_reply(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.is_result_unanswered(frame_index, user_frame_lag):
            return True
        elif self.force_reply_frames <= 0:
            return False
        else:
            pass
        block_index = frame_index - user_frame_lag
        if self.active_reply is None and 0 <= block_index < len(self.block_listening):
            if self.is_speech_at(block_index, over_reply=False):
                self.force_speech_run += 1
                if self.force_speech_run >= self.force_min_speech_blocks:
                    self.force_voice_blocks = max(
                        self.force_voice_blocks, self.force_speech_run
                    )
                else:
                    pass
                if self.force_voice_blocks >= self.force_min_speech_blocks:
                    self.force_last_voice_frame = frame_index
                else:
                    pass
            else:
                self.force_speech_run = 0
        else:
            pass
        if (
            self.force_last_voice_frame is None
            or self.force_voice_blocks < self.force_min_speech_blocks
        ):
            return False
        elif (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
        ):
            return False
        else:
            return frame_index - self.force_last_voice_frame >= self.force_reply_frames

    def mark_answered(self) -> None:
        self.answered = True
        self.result_wait_frames = None
        self.force_voice_blocks = 0
        self.force_last_voice_frame = None
        self.force_speech_run = 0

    def check_talked_over(
        self, frame_index: int, user_frame_lag: int, *, speaking: bool
    ) -> bool:
        if self.force_yield_blocks <= 0 or not speaking:
            self.talk_over_run = 0
            self.talk_over_quiet = 0
            return False
        else:
            pass
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=True):
            self.talk_over_run += 1
            self.talk_over_quiet = 0
        else:
            self.talk_over_quiet += 1
            if self.talk_over_quiet > BARGE_IN_QUIET_TOLERANCE_FRAMES:
                self.talk_over_run = 0
                self.talk_over_quiet = 0
            else:
                pass
        return self.talk_over_run >= self.force_yield_blocks

    def collect_barge_frames(
        self, frame_index: int, user_frame_lag: int, reply: ActiveReplyState | None
    ) -> list[torch.Tensor] | None:
        if not self.replay_barge_in or reply is None:
            return None
        else:
            pass
        onset_frame: int | None = None
        quiet_frames = 0
        earliest_frame = max(
            reply.start_frame, frame_index - (RECENT_USER_HISTORY_FRAMES - 1)
        )
        for scan_frame in range(frame_index, earliest_frame - 1, -1):
            if self.is_speech_at(scan_frame - user_frame_lag, over_reply=True):
                onset_frame = scan_frame
                quiet_frames = 0
            else:
                quiet_frames += 1
                if (
                    quiet_frames > BARGE_IN_QUIET_TOLERANCE_FRAMES
                    and onset_frame is not None
                ):
                    break
                else:
                    pass
        if onset_frame is None:
            return None
        else:
            frames = [
                user_embed
                for recorded_frame, user_embed, was_closed in self.recent_users
                if onset_frame <= recorded_frame <= frame_index and not was_closed
            ]
            if not frames:
                return None
            else:
                return frames[-self.replay_max_frames :]

    def advance_yield_decision(
        self,
        yield_prob: float,
        *,
        speaking: bool,
        consumed: bool,
        user_run: int,
    ) -> tuple[bool, float]:
        """Windowed yield score and speech-confirmation gate matching deferred_listening.py."""
        window_size = max(1, int(self.decode_preset.yield_window))
        if not consumed and speaking:
            self.recent_yield_probs = (self.recent_yield_probs + [float(yield_prob)])[
                -window_size:
            ]
        else:
            self.recent_yield_probs = []
        keep_probability = 1.0
        for probability in self.recent_yield_probs:
            keep_probability *= 1.0 - probability
        window_score = 1.0 - keep_probability
        fires = (
            bool(self.recent_yield_probs)
            and window_score >= self.decode_preset.yield_threshold
        )

        min_speech_frames = int(self.decode_preset.min_user_speech_frames)
        if min_speech_frames > 0:
            confirmed = user_run >= min_speech_frames
            grace_frames = int(self.decode_preset.yield_speech_grace_frames)
            if grace_frames > 0:
                if not speaking or consumed:
                    self.last_confirmed_speech = None
                elif confirmed and self.active_reply is not None:
                    self.last_confirmed_speech = (
                        self.active_reply.reply_id,
                        self.frame_index,
                    )
                elif (
                    fires
                    and self.last_confirmed_speech is not None
                    and self.active_reply is not None
                ):
                    recorded_reply_id, recorded_frame = self.last_confirmed_speech
                    confirmed = (
                        recorded_reply_id == self.active_reply.reply_id
                        and 0 < self.frame_index - recorded_frame <= grace_frames
                    )
                else:
                    pass
            else:
                pass

            if not speaking or consumed:
                self.yield_pending = False
            elif fires or self.yield_pending:
                if confirmed:
                    fires = True
                    self.yield_pending = False
                else:
                    self.yields_held += int(fires)
                    fires = False
                    self.yield_pending = user_run > 0
            else:
                pass
        else:
            pass
        return fires, window_score


@dataclass(kw_only=True)
class PendingPrefillFusionPlan:
    """Deferred per-unit fusion inputs materialized as one batch in before_prefill."""

    needs_system_prefill: bool
    system_ids: list[int]
    replay_users: list[torch.Tensor] | None
    insert_ids: list[int]
    token_in: int
    yield_consumed: bool
    is_closed_slot: bool
    pending_barge_frames: list[torch.Tensor] | None
    expected_new_positions: int
    is_materialized: bool = False


@dataclass
class AmphionLiveUnitRequestData(SGLangARRequestData):
    """Per-frame SGLang AR request state and structured output fields for Stage 1."""

    session_state: AmphionLiveSessionState | None = None
    prefill_plan: PendingPrefillFusionPlan | None = None
    encoder_frame: torch.Tensor | None = None
    frame_index: int = 0
    is_closed_slot: bool = True
    yield_consumed: bool = False
    unit_eos: bool = False
    phase: UnitPhase = "frame_step"
    header_step_index: int = 0
    header_embeds: torch.Tensor | None = None
    next_decode_input_token_id: int = 0
    force_start: bool = False
    is_unit_done: bool = False
    final_frame_token_id: int = 0
    tool_call_tokens: list[int] = field(default_factory=list)
    tool_call_error: str | None = None
    reply_id: int | None = None
    reply_started: bool = False
    reply_forced: bool = False
    reply_token_id: int | None = None
    reply_text_delta: str = ""
    reply_text: str = ""
    reply_finished: bool = False
    reply_done_reason: ReplyDoneReason | None = None
    previous_reply_finished: bool = False
    previous_reply_id: int | None = None
    previous_reply_text: str = ""
    previous_reply_done_reason: ReplyDoneReason | None = None
    yield_fired: bool = False
    yield_prob: float = 0.0
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    upstream_micro_timings: dict[str, float] = field(default_factory=dict)
    audio_proj_ms: float = 0.0
    fusion_window_ms: float = 0.0
    sglang_backbone_ms: float = 0.0
    yield_head_ms: float = 0.0
    build_to_prefill_ms: float = 0.0
    last_sample_time: float | None = None
    unit_start_time: float = field(default_factory=time.perf_counter)


def extract_unit_request_data(
    scheduler_request: SchedulerRequest,
) -> AmphionLiveUnitRequestData:
    request_data = scheduler_request.data
    assert isinstance(request_data, AmphionLiveUnitRequestData)
    return request_data


def slice_fusion_suffix(
    state: AmphionLiveSessionState,
    cached_positions: int,
    uncached_positions: int,
) -> list[torch.Tensor]:
    """Slice the exact trailing uncached fusion rows aligned with session KV."""
    if cached_positions + uncached_positions != state.position_count:
        raise RuntimeError(
            "AmphionLive fusion history is not aligned with session KV: "
            f"cached={cached_positions} uncached={uncached_positions} "
            f"position_count={state.position_count}"
        )
    else:
        pass
    remaining_positions = uncached_positions
    suffix_blocks: list[torch.Tensor] = []
    for block in reversed(state.fusion_rows):
        take_positions = min(remaining_positions, int(block.shape[0]))
        suffix_blocks.append(block[-take_positions:])
        remaining_positions -= take_positions
        if remaining_positions == 0:
            break
        else:
            pass
    if remaining_positions != 0:
        raise RuntimeError("AmphionLive fusion history is incomplete")
    else:
        suffix_blocks.reverse()
        return suffix_blocks


def extract_last_hidden_rows(
    logits_output: LogitsProcessorOutput,
    forward_batch: ForwardBatch,
    row_indices: list[int],
    batch_size: int,
) -> torch.Tensor:
    """Extract final token hidden states for selected requests without per-row host syncs."""
    raw_hidden = logits_output.hidden_states
    if raw_hidden is None:
        raise RuntimeError(
            "AmphionLive Thinker requires CaptureHiddenMode.LAST hidden states"
        )
    else:
        pass
    if int(raw_hidden.shape[0]) == batch_size and row_indices == list(
        range(batch_size)
    ):
        return raw_hidden
    else:
        pass
    index_tensor = torch.tensor(row_indices, dtype=torch.long, device=raw_hidden.device)
    if int(raw_hidden.shape[0]) == batch_size:
        return raw_hidden[index_tensor]
    elif (
        forward_batch.forward_mode.is_extend()
        and forward_batch.extend_seq_lens is not None
    ):
        last_indices = (
            torch.cumsum(
                forward_batch.extend_seq_lens.to(device=raw_hidden.device), dim=0
            )
            - 1
        )
        return raw_hidden[last_indices[index_tensor]]
    else:
        return raw_hidden[index_tensor]


def fuse_system_prefix(
    embed_layer: torch.nn.Embedding,
    heads: DuplexHeads,
    system_ids: list[int],
    state: AmphionLiveSessionState,
    fusion_history_len: int,
) -> torch.Tensor:
    device = embed_layer.weight.device
    with (
        torch.inference_mode(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        system_tensor = torch.tensor([system_ids], dtype=torch.long, device=device)
        system_embeds = embed_layer(system_tensor)
        fused_system, projected_system = heads.fusion(
            system_embeds,
            torch.zeros_like(system_embeds),
            torch.zeros((1, len(system_ids)), dtype=torch.bool, device=device),
            history=None,
        )
        append_fusion_history(state, projected_system, fusion_history_len)
        return fused_system[0].to(dtype=embed_layer.weight.dtype)


@torch.inference_mode()
def materialize_prefill_fusion_batch(
    units: list[AmphionLiveUnitRequestData],
    *,
    embed_layer: torch.nn.Embedding,
    heads: DuplexHeads,
    pad_token_id: int,
    fusion_history_len: int,
) -> None:
    """Materialize deferred audio_proj and UserChannelFusion rows as one batch across sessions."""
    pending_units = [
        unit_data
        for unit_data in units
        if unit_data.prefill_plan is not None
        and not unit_data.prefill_plan.is_materialized
    ]
    if not pending_units:
        return
    else:
        pass
    device = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype
    prefix_blocks_per_unit: list[list[torch.Tensor]] = [[] for _ in pending_units]
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for unit_index, unit_data in enumerate(pending_units):
            plan = unit_data.prefill_plan
            state = unit_data.session_state
            assert plan is not None and state is not None
            unit_blocks = prefix_blocks_per_unit[unit_index]
            if plan.needs_system_prefill:
                fusion_start = time.perf_counter()
                fused_system = fuse_system_prefix(
                    embed_layer, heads, plan.system_ids, state, fusion_history_len
                )
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_system)
            else:
                pass

            if plan.replay_users is not None:
                fusion_start = time.perf_counter()
                replay_users = torch.cat(plan.replay_users, dim=1)
                replay_length = int(replay_users.shape[1])
                replay_pads = embed_layer(
                    torch.full(
                        (1, replay_length),
                        pad_token_id,
                        dtype=torch.long,
                        device=device,
                    )
                )
                fused_replay, projected_replay = heads.fusion(
                    replay_pads,
                    replay_users.to(device=device, dtype=embed_dtype),
                    torch.ones((1, replay_length), dtype=torch.bool, device=device),
                    history=state.fusion_history,
                )
                append_fusion_history(state, projected_replay, fusion_history_len)
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_replay[0].to(dtype=embed_dtype))
            else:
                pass

            if plan.insert_ids:
                fusion_start = time.perf_counter()
                insert_embeds = embed_layer(
                    torch.tensor([plan.insert_ids], dtype=torch.long, device=device)
                )
                fused_inserts, projected_inserts = heads.fusion(
                    insert_embeds,
                    torch.zeros_like(insert_embeds),
                    torch.zeros(
                        (1, len(plan.insert_ids)), dtype=torch.bool, device=device
                    ),
                    history=state.fusion_history,
                )
                append_fusion_history(state, projected_inserts, fusion_history_len)
                unit_data.fusion_window_ms += (
                    time.perf_counter() - fusion_start
                ) * 1000.0
                unit_blocks.append(fused_inserts[0].to(dtype=embed_dtype))
            else:
                pass

        proj_start = time.perf_counter()
        raw_encoder_frames: list[torch.Tensor] = []
        for unit_data in pending_units:
            assert unit_data.encoder_frame is not None
            raw_encoder_frames.append(unit_data.encoder_frame.reshape(-1))
        stacked_encoder_frames = torch.stack(raw_encoder_frames, dim=0).to(
            device=device, dtype=torch.float32
        )
        projected_user_embeds = (
            heads.project_user(stacked_encoder_frames)
            .to(dtype=embed_dtype)
            .unsqueeze(1)
        )
        batch_audio_proj_ms = (time.perf_counter() - proj_start) * 1000.0

        fusion_start = time.perf_counter()
        token_in_values: list[list[int]] = []
        consumed_flags: list[bool] = []
        closed_flags: list[list[bool]] = []
        fusion_histories: list[torch.Tensor | None] = []
        for unit_data in pending_units:
            plan = unit_data.prefill_plan
            state = unit_data.session_state
            assert plan is not None and state is not None
            token_in_values.append([plan.token_in])
            consumed_flags.append(plan.yield_consumed)
            closed_flags.append([plan.is_closed_slot])
            fusion_histories.append(state.fusion_history)
        slot_text_embeds = embed_layer(
            torch.tensor(token_in_values, dtype=torch.long, device=device)
        )
        if any(consumed_flags):
            consumed_mask = torch.tensor(
                consumed_flags, dtype=torch.bool, device=device
            )[:, None, None]
            yield_control = heads.yield_control_embedding(embed_dtype).view(1, 1, -1)
            slot_text_embeds = torch.where(
                consumed_mask, yield_control, slot_text_embeds
            )
        else:
            pass
        closed_mask_tensor = torch.tensor(closed_flags, dtype=torch.bool, device=device)
        fused_slots, projected_slots = heads.fusion.forward_batched_histories(
            slot_text_embeds,
            projected_user_embeds,
            closed_mask_tensor,
            fusion_histories,
        )
        fused_slots_embed = fused_slots.to(dtype=embed_dtype).detach()
        projected_slots_detached = projected_slots.detach()
        projected_users_detached = projected_user_embeds.detach()
        batch_fusion_ms = (time.perf_counter() - fusion_start) * 1000.0

    for unit_index, unit_data in enumerate(pending_units):
        plan = unit_data.prefill_plan
        state = unit_data.session_state
        assert plan is not None and state is not None
        unit_data.encoder_frame = stacked_encoder_frames[unit_index].detach().clone()
        unit_data.audio_proj_ms += batch_audio_proj_ms
        unit_data.fusion_window_ms += batch_fusion_ms
        append_fusion_history(
            state,
            projected_slots_detached[unit_index : unit_index + 1].clone(),
            fusion_history_len,
        )
        slot_row = fused_slots_embed[unit_index].clone()
        unit_blocks = prefix_blocks_per_unit[unit_index]
        if unit_blocks:
            unit_blocks.append(slot_row)
            new_fusion_rows = torch.cat(unit_blocks, dim=0).detach()
        else:
            new_fusion_rows = slot_row
        assert int(new_fusion_rows.shape[0]) == plan.expected_new_positions
        state.fusion_rows.append(new_fusion_rows)
        state.position_count += plan.expected_new_positions
        slot_user_embed = projected_users_detached[unit_index : unit_index + 1].clone()
        if state.replay_barge_in:
            state.recent_users.append(
                (unit_data.frame_index, slot_user_embed, plan.is_closed_slot)
            )
        else:
            pass
        if plan.yield_consumed and plan.pending_barge_frames is not None:
            state.pending_replay_users = [
                *plan.pending_barge_frames,
                slot_user_embed,
            ]
        else:
            pass
        plan.is_materialized = True


def append_fusion_history(
    state: AmphionLiveSessionState,
    projected_step: torch.Tensor,
    max_history_frames: int,
) -> None:
    """Append projected fusion frames and retain the causal lookback tail."""
    if max_history_frames <= 0:
        state.fusion_history = None
    elif state.fusion_history is None:
        state.fusion_history = projected_step[:, -max_history_frames:].detach()
    else:
        combined = torch.cat([state.fusion_history, projected_step], dim=1)
        state.fusion_history = combined[:, -max_history_frames:].detach()


def advance_reply_text(
    tokenizer: PreTrainedTokenizerBase, reply: ActiveReplyState
) -> tuple[str, str]:
    """Incrementally decode reply tokens without splitting multi-byte UTF-8 characters."""
    full_text = decode_tokens_text(tokenizer, reply.token_ids, keep_special=False)
    if len(full_text) > reply.sent_chars and not full_text.endswith("\ufffd"):
        delta = full_text[reply.sent_chars :]
        reply.sent_chars = len(full_text)
        return delta, full_text
    else:
        return "", full_text


@dataclass(kw_only=True)
class HeaderFusionGraph:
    graph: torch.cuda.CUDAGraph
    history: torch.Tensor
    text_embeds: torch.Tensor
    fused_rows: torch.Tensor
    projected_rows: torch.Tensor


class AmphionLiveThinkerRunner(ModelRunner):
    """SGLang ModelRunner executing fusion, yield readout, and burst state transitions."""

    header_graph: HeaderFusionGraph | None = None

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        spec: AmphionLiveSpec,
        heads: DuplexHeads,
        layout: SessionPromptLayout,
        tokenizer: PreTrainedTokenizerBase,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.spec = spec
        self.heads = heads
        self.layout = layout
        self.tokenizer = tokenizer
        self.header_tail: list[int] = (
            list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
        )
        self.decision_with_word: bool = spec.header_frames == 0
        self.header_last_token_id: int = layout.header_ids[-1]
        self.fusion_history_len: int = max(0, spec.fusion_window_frames - 1)
        self.forward_start_time: float = 0.0
        self.last_prefill_input_embeds: torch.Tensor | None = None
        self.hybrid_single_token_graph_hits: int = 0

    def backbone_model(self) -> AmphionLiveBackboneModel:
        model = self.model
        assert isinstance(
            model, (AmphionLiveQwen35ForCausalLM, AmphionLiveQwen3ForCausalLM)
        )
        return model

    def embedding_layer(self) -> torch.nn.Embedding:
        return self.backbone_model().get_input_embeddings()

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        return False

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.backbone_model().set_decode_input_embeds(None)
        units = [
            extract_unit_request_data(scheduler_request)
            for scheduler_request in requests
        ]
        prefill_start = time.perf_counter()
        for unit_data in units:
            if (
                unit_data.prefill_plan is not None
                and not unit_data.prefill_plan.is_materialized
            ):
                unit_data.build_to_prefill_ms = (
                    prefill_start - unit_data.unit_start_time
                ) * 1000.0
            else:
                pass
        materialize_prefill_fusion_batch(
            units,
            embed_layer=self.embedding_layer(),
            heads=self.heads,
            pad_token_id=self.spec.pad_token_id,
            fusion_history_len=self.fusion_history_len,
        )
        fusion_suffixes: list[torch.Tensor] = []
        for request_index, unit_data in enumerate(units):
            assert unit_data.session_state is not None
            cached_positions = int(forward_batch.extend_prefix_lens_cpu[request_index])
            uncached_positions = int(forward_batch.extend_seq_lens_cpu[request_index])
            fusion_suffixes.extend(
                slice_fusion_suffix(
                    unit_data.session_state, cached_positions, uncached_positions
                )
            )
        prefill_embeds = torch.cat(fusion_suffixes, dim=0)
        self.last_prefill_input_embeds = prefill_embeds
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(
                input_embeds=prefill_embeds,
                input_embeds_are_projected=True,
            ),
        )
        self.forward_start_time = time.perf_counter()

    def cleanup_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.last_prefill_input_embeds = None
        self.backbone_model().set_decode_input_embeds(None)

    def can_replay_hybrid_single_token_graph(
        self,
        forward_batch: ForwardBatch | None,
    ) -> bool:
        """Return whether a 1-token hybrid EXTEND batch can replay the DECODE CUDA graph."""
        if not self.spec.is_hybrid_backbone or forward_batch is None:
            return False
        elif forward_batch.forward_mode != ForwardMode.EXTEND:
            return False
        elif self.last_prefill_input_embeds is None:
            return False
        elif (
            forward_batch.extend_seq_lens_cpu is None
            or forward_batch.extend_prefix_lens_cpu is None
            or len(forward_batch.extend_seq_lens_cpu) != forward_batch.batch_size
            or len(forward_batch.extend_prefix_lens_cpu) != forward_batch.batch_size
        ):
            return False
        elif not all(length == 1 for length in forward_batch.extend_seq_lens_cpu):
            return False
        elif not all(prefix > 0 for prefix in forward_batch.extend_prefix_lens_cpu):
            return False
        elif self.last_prefill_input_embeds.shape[0] != forward_batch.batch_size:
            return False
        elif (
            forward_batch.mamba_clear_indices is not None
            or forward_batch.mamba_cow_src_indices is not None
            or forward_batch.mamba_cow_dst_indices is not None
            or forward_batch.mamba_track_indices is not None
        ):
            return False
        else:
            model = self.backbone_model()
            if not isinstance(model, AmphionLiveQwen35ForCausalLM):
                return False
            elif (
                model.decode_embeds_buffer is None
                or forward_batch.batch_size > model.decode_embeds_buffer.shape[0]
            ):
                return False
            else:
                decode_runner = self.tp_worker.model_runner.decode_cuda_graph_runner
                if decode_runner is None:
                    return False
                else:
                    return forward_batch.batch_size <= int(decode_runner.max_bs)

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        """Route 1-token hybrid EXTEND batches through the full DECODE CUDA graph."""
        if not self.can_replay_hybrid_single_token_graph(forward_batch):
            return None
        else:
            assert forward_batch is not None
            assert self.last_prefill_input_embeds is not None
            self.backbone_model().set_decode_input_embeds(
                self.last_prefill_input_embeds
            )
            decode_fb = replace(
                forward_batch,
                forward_mode=ForwardMode.DECODE,
                input_embeds=None,
                extend_num_tokens=None,
                extend_seq_lens=None,
                extend_prefix_lens=None,
                extend_start_loc=None,
                extend_prefix_lens_cpu=None,
                extend_seq_lens_cpu=None,
                extend_logprob_start_lens_cpu=None,
                mamba_prefill_track_mask_cpu=None,
                mamba_track_seqlens=None,
                mamba_track_seqlens_cpu=None,
            )
            batch_result = self.tp_worker.forward_batch_generation(decode_fb)
            if batch_result.can_run_cuda_graph:
                self.hybrid_single_token_graph_hits += 1
            else:
                pass
            return batch_result

    @torch.inference_mode()
    def capture_header_fusion(self) -> None:
        embed_layer = self.embedding_layer()
        device = embed_layer.weight.device
        if not self.header_tail or not self.decision_with_word or device.type != "cuda":
            return
        else:
            pass
        fusion = self.heads.fusion
        text_embeds = embed_layer(
            torch.tensor(
                [[self.spec.im_start_token_id, *self.header_tail]], device=device
            )
        )
        history = torch.zeros(
            (1, self.fusion_history_len, fusion.dim),
            device=device,
            dtype=torch.bfloat16,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            fusion.fuse_open_text(text_embeds, history)
            with torch.cuda.graph(graph):
                fused_rows, projected_rows = fusion.fuse_open_text(text_embeds, history)
        self.header_graph = HeaderFusionGraph(
            graph=graph,
            history=history,
            text_embeds=text_embeds,
            fused_rows=fused_rows,
            projected_rows=projected_rows,
        )

    @torch.inference_mode()
    def prepare_decode_rows(
        self, units: list[AmphionLiveUnitRequestData], *, header: bool
    ) -> None:
        embed_layer = self.embedding_layer()
        device = embed_layer.weight.device
        fusion = self.heads.fusion
        start = time.perf_counter()
        histories: list[torch.Tensor] = []
        for unit in units:
            state = unit.session_state
            assert state is not None
            history = state.fusion_history
            missing = self.fusion_history_len - (
                0 if history is None else history.shape[1]
            )
            if history is None or missing:
                dtype = (
                    torch.bfloat16
                    if device.type == "cuda"
                    else embed_layer.weight.dtype
                )
                padding = fusion.window_pad.to(dtype).expand(1, missing, -1)
                history = (
                    padding if history is None else torch.cat([padding, history], dim=1)
                )
            else:
                pass
            histories.append(history)
        captured = self.header_graph if header and len(units) == 1 else None
        if captured is not None:
            captured.history.copy_(histories[0])
            captured.graph.replay()
            fused_rows, projected_rows = captured.fused_rows, captured.projected_rows
        else:
            token_ids = [[unit.next_decode_input_token_id] for unit in units]
            if header:
                for row in token_ids:
                    row.extend(self.header_tail)
            else:
                pass
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                text_embeds = embed_layer(torch.tensor(token_ids, device=device))
                fused_rows, projected_rows = fusion.fuse_open_text(
                    text_embeds, torch.cat(histories)
                )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        for index, unit in enumerate(units):
            state = unit.session_state
            assert state is not None
            append_fusion_history(
                state,
                projected_rows[index : index + 1].clone(),
                self.fusion_history_len,
            )
            unit.header_embeds = fused_rows[index].to(
                embed_layer.weight.dtype, copy=True
            )
            unit.fusion_window_ms += elapsed_ms

    def before_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        if is_lookahead:
            raise RuntimeError("AmphionLive Thinker does not support lookahead decode")
        else:
            pass
        units = [extract_unit_request_data(request) for request in requests]
        headers: list[AmphionLiveUnitRequestData] = []
        singles: list[AmphionLiveUnitRequestData] = []
        for unit in units:
            if unit.header_embeds is not None:
                continue
            elif (
                unit.phase == "header_burst"
                and unit.header_step_index == 0
                and self.decision_with_word
            ):
                headers.append(unit)
            else:
                singles.append(unit)
        for group, header in ((headers, True), (singles, False)):
            if group:
                self.prepare_decode_rows(group, header=header)
            else:
                pass
        rows: list[torch.Tensor] = []
        for unit in units:
            state = unit.session_state
            assert state is not None and unit.header_embeds is not None
            index = unit.header_step_index if unit.header_embeds.shape[0] > 1 else 0
            row = unit.header_embeds[index : index + 1]
            if index + 1 == unit.header_embeds.shape[0]:
                unit.header_embeds = None
            else:
                pass
            state.fusion_rows.append(row)
            state.position_count += 1
            rows.append(row)
        self.backbone_model().set_decode_input_embeds(
            rows[0] if len(rows) == 1 else torch.cat(rows)
        )
        self.forward_start_time = time.perf_counter()

    def finalize_frame_transition(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        final_token_id: int,
    ) -> None:
        """Apply multi-frame header fallback, yield stop, and next-frame token carry."""
        spec = self.spec
        if not self.header_tail:
            if final_token_id == spec.im_start_token_id:
                state.in_header = True
            elif state.in_header and final_token_id == self.header_last_token_id:
                state.in_header = False
                self.open_new_reply(unit_data, state, force_start=unit_data.force_start)
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.pending_barge_frames = state.collect_barge_frames(
                unit_data.frame_index, spec.user_frame_lag, state.active_reply
            )
            if state.active_reply is not None:
                state.yielded_reply_ids.add(state.active_reply.reply_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "yield"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                state.active_reply = None
                state.talker_speaking = False
                state.talker_speaking_reply_id = None
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.prev_token_id = spec.pad_token_id
        else:
            state.prev_token_id = final_token_id
        state.yield_consumed = unit_data.yield_fired
        state.frame_index += 1
        unit_data.final_frame_token_id = final_token_id
        unit_data.is_unit_done = True

    def open_new_reply(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        *,
        force_start: bool,
    ) -> ActiveReplyState:
        """Close any previous open reply and start a new ActiveReplyState."""
        if state.active_reply is not None and not state.active_reply.text_finished:
            unit_data.previous_reply_finished = True
            unit_data.previous_reply_id = state.active_reply.reply_id
            unit_data.previous_reply_done_reason = "next_reply"
            unit_data.previous_reply_text = decode_tokens_text(
                self.tokenizer, state.active_reply.token_ids
            )
        else:
            pass
        state.reply_counter += 1
        state.mark_answered()
        new_reply = ActiveReplyState(
            reply_id=state.reply_counter,
            start_frame=unit_data.frame_index,
        )
        state.active_reply = new_reply
        unit_data.reply_id = new_reply.reply_id
        unit_data.reply_started = True
        unit_data.reply_forced = force_start
        return new_reply

    def step_frame_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        sampled_token_id: int,
        yield_prob: float,
    ) -> int:
        spec = self.spec
        frame_index = unit_data.frame_index
        token_id = sampled_token_id
        force_start = token_id == spec.pad_token_id and state.should_force_reply(
            frame_index, spec.user_frame_lag
        )
        if force_start:
            token_id = spec.im_start_token_id
        else:
            pass
        unit_data.force_start = force_start
        unit_data.yield_prob = yield_prob

        if unit_data.yield_consumed:
            token_id = spec.pad_token_id
        else:
            pass

        if (
            state.active_reply is not None
            and state.active_reply.text_finished
            and not state.talker_speaking
        ):
            state.active_reply = None
        else:
            pass
        speaking = state.is_reply_speaking()
        if state.decode_preset.min_user_speech_frames > 0:
            user_run = state.user_speech_run(
                frame_index,
                spec.user_frame_lag,
                state.decode_preset.min_user_speech_frames,
            )
        else:
            user_run = 0
        yield_fired, yield_score = state.advance_yield_decision(
            yield_prob,
            speaking=speaking,
            consumed=unit_data.yield_consumed,
            user_run=user_run,
        )
        if (
            state.check_talked_over(
                frame_index,
                spec.user_frame_lag,
                speaking=speaking and not unit_data.yield_consumed,
            )
            and not yield_fired
        ):
            yield_fired = True
            yield_score = 1.0
        else:
            pass
        unit_data.yield_fired = yield_fired
        if yield_fired:
            unit_data.yield_prob = yield_score
        else:
            pass

        if (
            state.active_reply is not None
            and not state.active_reply.text_finished
            and token_id not in (spec.pad_token_id, spec.tool_open_token_id)
        ):
            if token_id == spec.im_end_token_id:
                state.active_reply.text_finished = True
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                if not state.talker_speaking:
                    state.active_reply = None
                else:
                    pass
            else:
                state.active_reply.speech_pending = False
                state.active_reply.token_ids.append(token_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_token_id = token_id
                delta, full_text = advance_reply_text(
                    self.tokenizer, state.active_reply
                )
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
        else:
            pass

        if (
            self.header_tail
            and token_id == spec.im_start_token_id
            and not unit_data.yield_consumed
        ):
            unit_data.phase = "header_burst"
            unit_data.header_step_index = 0
            unit_data.next_decode_input_token_id = spec.im_start_token_id
            return token_id
        elif token_id == spec.tool_open_token_id and not unit_data.yield_consumed:
            unit_data.phase = "tool_burst"
            unit_data.tool_call_tokens = [spec.tool_open_token_id]
            unit_data.next_decode_input_token_id = spec.tool_open_token_id
            return token_id
        else:
            self.finalize_frame_transition(unit_data, state, token_id)
            return token_id

    def step_header_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
    ) -> int:
        forced_token_id = self.header_tail[unit_data.header_step_index]
        unit_data.header_step_index += 1
        if unit_data.header_step_index < len(self.header_tail):
            unit_data.next_decode_input_token_id = forced_token_id
            return forced_token_id
        else:
            state.is_open = True
            state.in_header = True
            if self.decision_with_word:
                unit_data.phase = "decision_word"
                unit_data.next_decode_input_token_id = self.header_tail[-1]
                return forced_token_id
            else:
                self.finalize_frame_transition(unit_data, state, self.header_tail[-1])
                return forced_token_id

    def step_decision_word_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        logits: torch.Tensor,
    ) -> int:
        spec = self.spec
        masked_logits = logits.clone()
        masked_logits[spec.pad_token_id].fill_(float("-inf"))
        first_token_id = int(masked_logits.argmax().item())
        state.in_header = False
        is_tool_only = (
            first_token_id == spec.tool_open_token_id and spec.fused_call_after_reply
        )
        if is_tool_only:
            unit_data.phase = "tool_burst"
            unit_data.tool_call_tokens = [first_token_id]
            unit_data.next_decode_input_token_id = first_token_id
            return first_token_id
        else:
            reply = self.open_new_reply(
                unit_data, state, force_start=unit_data.force_start
            )
            if first_token_id == spec.im_end_token_id:
                reply.text_finished = True
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = ""
                state.active_reply = None
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id
            elif first_token_id == spec.tool_open_token_id:
                unit_data.phase = "tool_burst"
                unit_data.tool_call_tokens = [first_token_id]
                unit_data.next_decode_input_token_id = first_token_id
                return first_token_id
            else:
                reply.speech_pending = False
                reply.token_ids.append(first_token_id)
                unit_data.reply_token_id = first_token_id
                delta, full_text = advance_reply_text(self.tokenizer, reply)
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id

    def step_tool_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        logits: torch.Tensor,
    ) -> int:
        spec = self.spec
        next_token_id = int(logits.argmax().item())
        forbidden_ids = {
            spec.pad_token_id,
            spec.im_start_token_id,
            spec.im_end_token_id,
            spec.tool_open_token_id,
        }
        if next_token_id in forbidden_ids:
            unit_data.tool_call_error = (
                "Invalid generated tool call: unexpected control boundary"
            )
            self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
            return next_token_id
        else:
            unit_data.tool_call_tokens.append(next_token_id)
            if next_token_id == spec.tool_close_token_id:
                raw_text = decode_tokens_text(
                    self.tokenizer, unit_data.tool_call_tokens, keep_special=True
                )
                try:
                    parsed_call = checked_tool_call(
                        raw_text, delegate_mode=self.layout.delegate_mode
                    )
                except ValueError as validation_error:
                    unit_data.tool_call_error = str(validation_error)
                    self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                    return next_token_id
                else:
                    unit_data.tool_calls.append(parsed_call)
                    should_close_tool_message = spec.fused_call_after_reply and (
                        state.active_reply is None
                        or bool(state.active_reply.token_ids)
                        or state.active_reply.text_finished
                    )
                    if should_close_tool_message:
                        unit_data.phase = "tool_close_tail"
                        unit_data.next_decode_input_token_id = spec.tool_close_token_id
                        return next_token_id
                    else:
                        self.finalize_frame_transition(
                            unit_data, state, spec.tool_close_token_id
                        )
                        return next_token_id
            elif len(unit_data.tool_call_tokens) >= state.max_tool_tokens:
                unit_data.tool_call_error = (
                    "Invalid generated tool call: "
                    f"exceeded {state.max_tool_tokens} tokens without closing"
                )
                self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                return next_token_id
            else:
                unit_data.next_decode_input_token_id = next_token_id
                return next_token_id

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        self.backbone_model().set_decode_input_embeds(None)
        backbone_ms = (time.perf_counter() - self.forward_start_time) * 1000.0
        logits_matrix = logits_output.next_token_logits
        batch_size = len(requests)
        units = [
            extract_unit_request_data(scheduler_request)
            for scheduler_request in requests
        ]
        frame_row_indices: list[int] = []
        burst_row_indices: list[int] = []
        for row_index, unit_data in enumerate(units):
            unit_data.sglang_backbone_ms += backbone_ms
            if unit_data.phase == "frame_step":
                frame_row_indices.append(row_index)
            else:
                burst_row_indices.append(row_index)

        sampled_token_ids: list[int] = [0] * batch_size
        if frame_row_indices:
            frame_units = [units[row_index] for row_index in frame_row_indices]
            pad_biases: list[float] = []
            has_pad_bias = False
            for unit_data in frame_units:
                state = unit_data.session_state
                assert state is not None
                bias_open = state.is_bias_open(
                    unit_data.frame_index, self.spec.user_frame_lag
                )
                if (
                    state.decode_preset.start_pad_bias != 0.0
                    and bias_open
                    and not state.is_open
                    and not state.in_header
                ):
                    pad_biases.append(state.decode_preset.start_pad_bias)
                    has_pad_bias = True
                else:
                    pad_biases.append(0.0)
            if len(frame_row_indices) == batch_size:
                frame_logits = logits_matrix
            else:
                frame_logits = logits_matrix[
                    torch.tensor(
                        frame_row_indices,
                        dtype=torch.long,
                        device=logits_matrix.device,
                    )
                ]
            if has_pad_bias:
                frame_logits = frame_logits.clone()
                bias_tensor = torch.tensor(
                    pad_biases, dtype=frame_logits.dtype, device="cpu"
                ).to(device=frame_logits.device, non_blocking=True)
                frame_logits[:, self.spec.pad_token_id] += bias_tensor
            else:
                pass
            frame_argmax_tensor = frame_logits.argmax(dim=-1)

            yield_start = time.perf_counter()
            frame_hiddens = extract_last_hidden_rows(
                logits_output, forward_batch, frame_row_indices, batch_size
            )
            device = frame_hiddens.device
            frame_encoders = torch.stack(
                [
                    unit_data.encoder_frame
                    for unit_data in frame_units
                    if unit_data.encoder_frame is not None
                ],
                dim=0,
            )
            assert int(frame_encoders.shape[0]) == len(frame_units)
            text_frames = [not unit_data.is_closed_slot for unit_data in frame_units]
            audio_histories: list[torch.Tensor | None] = []
            readouts: list[YieldReadoutMode] = []
            null_penalties: list[float] = []
            for unit_data in frame_units:
                state = unit_data.session_state
                assert state is not None
                audio_histories.append(state.yield_audio_history)
                readouts.append(state.decode_preset.yield_readout)
                null_penalties.append(state.yield_null_logit_penalty)
            with (
                torch.inference_mode(),
                torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ),
            ):
                batched_yield = self.heads.readout_yield_logits_batched(
                    frame_hiddens,
                    frame_encoders,
                    audio_histories=audio_histories,
                    text_frames=text_frames,
                    readouts=readouts,
                    null_logit_penalties=null_penalties,
                )
                yield_probs_tensor = batched_yield.selected_logits.sigmoid()
            # Batch GPU-to-CPU transfers for sampled tokens and yield probabilities.
            frame_argmax_ids: list[int] = [int(v) for v in frame_argmax_tensor.tolist()]
            yield_probs: list[float] = [float(v) for v in yield_probs_tensor.tolist()]
            batch_yield_ms = (time.perf_counter() - yield_start) * 1000.0
            for frame_pos, row_index in enumerate(frame_row_indices):
                unit_data = units[row_index]
                state = unit_data.session_state
                assert state is not None
                unit_data.yield_head_ms += batch_yield_ms
                state.yield_audio_history = batched_yield.audio_histories[frame_pos]
                sampled_token_ids[row_index] = self.step_frame_phase(
                    unit_data,
                    state,
                    frame_argmax_ids[frame_pos],
                    yield_probs[frame_pos],
                )
        else:
            pass

        for row_index in burst_row_indices:
            unit_data = units[row_index]
            state = unit_data.session_state
            assert state is not None
            row_logits = logits_matrix[row_index]
            if unit_data.phase == "system_prefix":
                next_token = unit_data.next_decode_input_token_id
            elif unit_data.phase == "header_burst":
                next_token = self.step_header_burst_phase(unit_data, state)
            elif unit_data.phase == "decision_word":
                next_token = self.step_decision_word_phase(unit_data, state, row_logits)
            elif unit_data.phase == "tool_burst":
                next_token = self.step_tool_burst_phase(unit_data, state, row_logits)
            else:
                state.is_open = False
                self.finalize_frame_transition(
                    unit_data, state, self.spec.im_end_token_id
                )
                next_token = self.spec.im_end_token_id
            sampled_token_ids[row_index] = next_token
        # The execution bridge copies IDs to the device; reporting can use the original host values.
        sampled_ids = torch.tensor(sampled_token_ids, dtype=torch.long, device="cpu")
        sample_end = time.perf_counter()
        for unit_data in units:
            unit_data.last_sample_time = sample_end
        return sampled_ids

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        for scheduler_request in scheduler_output.requests:
            unit_data = extract_unit_request_data(scheduler_request)
            if unit_data.is_unit_done and unit_data.req is not None:
                unit_data.req.sampling_params.max_new_tokens = (
                    len(unit_data.req.output_ids) + 1
                )
            else:
                pass


def parse_session_mode(raw_mode: object) -> SessionMode:
    if raw_mode is None:
        return "qa"
    elif raw_mode == "qa":
        return "qa"
    elif raw_mode == "delegation":
        return "delegation"
    else:
        raise ValueError(
            f"mode must be one of {SUPPORTED_SESSION_MODES}, got {raw_mode!r}"
        )


def parse_prompt_language(raw_language: object) -> PromptLanguage:
    if raw_language is None:
        return "en"
    elif raw_language == "en":
        return "en"
    elif raw_language == "zh":
        return "zh"
    else:
        raise ValueError(
            f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}, got {raw_language!r}"
        )


def parse_string_list(raw_value: object, *, field_name: str) -> list[str]:
    if raw_value is None:
        return []
    elif isinstance(raw_value, (list, tuple)) and all(
        isinstance(element, str) for element in raw_value
    ):
        return list(raw_value)
    else:
        raise ValueError(f"{field_name} must be a sequence of strings")


def parse_optional_bool(
    mapping: Mapping[str, object], key: str, default_value: bool
) -> bool:
    raw_value = mapping.get(key)
    if raw_value is None:
        return default_value
    elif isinstance(raw_value, bool):
        return raw_value
    else:
        raise ValueError(f"{key} must be a boolean, got {raw_value!r}")


def parse_optional_float(
    mapping: Mapping[str, object], key: str, default_value: float
) -> float:
    raw_value = mapping.get(key)
    if raw_value is None:
        return default_value
    elif isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return float(raw_value)
    else:
        raise ValueError(f"{key} must be a float, got {raw_value!r}")


def parse_optional_int(
    mapping: Mapping[str, object], key: str, default_value: int
) -> int:
    raw_value = mapping.get(key)
    if raw_value is None:
        return default_value
    elif isinstance(raw_value, int) and not isinstance(raw_value, bool):
        return raw_value
    else:
        raise ValueError(f"{key} must be an integer, got {raw_value!r}")


class AmphionLiveThinkerAdapter(ARSessionAdapter):
    """ARSessionAdapter driving AmphionLive 80 ms frame units over SGLang sessions."""

    def __init__(
        self,
        model: AmphionLiveBackboneModel,
        heads: DuplexHeads,
        *,
        spec: AmphionLiveSpec,
        layout: SessionPromptLayout,
        tokenizer: PreTrainedTokenizerBase,
        context_length: int,
        default_idle_pause: bool,
        prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    ) -> None:
        self.model = model
        self.heads = heads
        self.spec = spec
        self.layout = layout
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.default_idle_pause = default_idle_pause
        self.prefill_coalesce_wait_ms = max(0.0, float(prefill_coalesce_wait_ms))
        self.scheduler: OmniScheduler | None = None
        self.fusion_history_len: int = max(0, spec.fusion_window_frames - 1)
        self.placeholder_token_id: int = 1 if tokenizer.bos_token_id == 0 else 0
        self.states: dict[SessionIdentity, AmphionLiveSessionState] = {}

    def bind_scheduler(self, scheduler: OmniScheduler) -> None:
        """Attach the live OmniScheduler so prefill coalescing tracks active sessions."""
        self.scheduler = scheduler
        self.sync_coalesce_target()

    def sync_coalesce_target(self) -> None:
        """Set prefill_coalesce_requests to active non-paused sessions (0 at N<=1)."""
        if self.scheduler is None or self.prefill_coalesce_wait_ms <= 0.0:
            return
        else:
            active_sessions = sum(
                1
                for session_state in self.states.values()
                if not session_state.is_idle_paused
            )
            self.scheduler.prefill_coalesce_requests = (
                active_sessions if active_sessions > 1 else 0
            )

    def open(
        self, session_identity: SessionIdentity, request: OmniRequest
    ) -> TimedChunk | None:
        params: Mapping[str, object] = (
            request.params if isinstance(request.params, Mapping) else {}
        )
        mode = parse_session_mode(params.get("mode"))
        language = parse_prompt_language(params.get("prompt_language"))
        memories = parse_string_list(params.get("memories"), field_name="memories")
        account_instructions_raw = params.get("account_instructions", "")
        if account_instructions_raw is None:
            account_instructions = ""
        elif isinstance(account_instructions_raw, str):
            account_instructions = account_instructions_raw
        else:
            raise ValueError("account_instructions must be a string")

        raw_system_ids = params.get("system_ids")
        if raw_system_ids is not None:
            if not isinstance(raw_system_ids, list) or not all(
                isinstance(token_id, int) and not isinstance(token_id, bool)
                for token_id in raw_system_ids
            ):
                raise ValueError("system_ids must be a list of integer token IDs")
            elif not raw_system_ids:
                raise ValueError("system_ids must not be empty")
            elif any(
                not 0 <= token_id < self.spec.vocab_size for token_id in raw_system_ids
            ):
                raise ValueError(f"system_ids must be in [0, {self.spec.vocab_size})")
            else:
                system_ids = list(raw_system_ids)
        else:
            prompt_context = self.layout.build_session_context(
                params,
                mode=mode,
                language=language,
                memories=memories,
                account_instructions=account_instructions,
            )
            if (
                prompt_context.tool_selection.tools
                or prompt_context.tool_selection.without
            ):
                system_ids = self.layout.system_token_ids(
                    prompt_context.system_text, tools=prompt_context.tool_selection
                )
            else:
                system_ids = self.layout.system_token_ids(
                    prompt_context.system_text, tools=mode == "delegation"
                )

        raw_decode = params.get("decode")
        if raw_decode is None:
            decode_overrides: Mapping[str, object] = {}
        elif isinstance(raw_decode, Mapping):
            decode_overrides = raw_decode
        else:
            raise ValueError("decode session parameter must be a mapping")
        decode_preset = self.spec.decode_preset.with_overrides(decode_overrides)
        if not 0 <= decode_preset.yield_speech_grace_frames <= MAX_SPEECH_GRACE_FRAMES:
            raise ValueError(
                f"yield_speech_grace_frames must be between 0 and {MAX_SPEECH_GRACE_FRAMES}"
            )
        else:
            pass
        apply_bias_window = (
            "bias_window" not in decode_overrides
            or decode_overrides["bias_window"] is not None
        )
        idle_pause = parse_optional_bool(params, "idle_pause", self.default_idle_pause)
        replay_barge_in = parse_optional_bool(decode_overrides, "replay_barge_in", True)
        replay_max_frames = max(
            1,
            parse_optional_int(
                decode_overrides, "replay_max_frames", DEFAULT_REPLAY_MAX_FRAMES
            ),
        )
        max_tool_tokens = max(
            1,
            parse_optional_int(
                decode_overrides, "max_tool_tokens", DEFAULT_MAX_TOOL_TOKENS
            ),
        )
        voice_rms_threshold = parse_optional_float(
            decode_overrides, "voice_rms", DEFAULT_VOICE_RMS_THRESHOLD
        )
        null_logit_penalty = validate_null_logit_penalty(
            parse_optional_float(decode_overrides, "yield_null_logit_penalty", 0.0)
        )
        force_reply_frames = seconds_to_frame_count(
            parse_optional_float(decode_overrides, "force_reply_after", 0.0)
        )
        force_min_speech_blocks = max(
            1,
            seconds_to_frame_count(
                parse_optional_float(decode_overrides, "force_min_speech", 0.4)
            ),
        )
        force_result_frames = seconds_to_frame_count(
            parse_optional_float(decode_overrides, "force_result_after", 0.0)
        )
        force_yield_blocks = seconds_to_frame_count(
            parse_optional_float(decode_overrides, "force_yield_after", 0.0)
        )

        self.states[session_identity] = AmphionLiveSessionState(
            mode=mode,
            decode_preset=decode_preset,
            system_ids=system_ids,
            prev_token_id=self.spec.pad_token_id,
            idle_pause=idle_pause,
            replay_barge_in=replay_barge_in,
            replay_max_frames=replay_max_frames,
            max_tool_tokens=max_tool_tokens,
            voice_rms_threshold=voice_rms_threshold,
            yield_null_logit_penalty=null_logit_penalty,
            force_reply_frames=force_reply_frames,
            force_min_speech_blocks=force_min_speech_blocks,
            force_result_frames=force_result_frames,
            force_yield_blocks=force_yield_blocks,
            apply_bias_window=apply_bias_window,
        )
        self.sync_coalesce_target()
        if system_ids and self.spec.is_hybrid_backbone:
            chunk = TimedChunk("text", 0.0, 0.0, -1, b"")
            self.states[session_identity].opening_chunk = chunk
            return chunk
        else:
            pass
        return None

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity, None)
        self.sync_coalesce_target()

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Apply session control events such as Stage 2 Talker speaking transitions."""
        state = self.states.get(session_identity)
        if state is None:
            return
        elif (
            event.format == TALKER_SPEAKING_CONTROL_FORMAT
            and isinstance(event.payload, Mapping)
            and event.payload.get("type") == TALKER_SPEAKING_CONTROL_TYPE
        ):
            raw_speaking = event.payload.get("talker_speaking")
            if isinstance(raw_speaking, bool):
                raw_reply_id = event.payload.get("reply_id")
                if isinstance(raw_reply_id, int) and not isinstance(raw_reply_id, bool):
                    reply_id: int | None = raw_reply_id
                else:
                    reply_id = None
                state.update_talker_speaking(raw_speaking, reply_id=reply_id)
            else:
                pass
        else:
            pass

    def queue_insert_if_present(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, object],
    ) -> None:
        raw_insert = payload_mapping.get("insert")
        if raw_insert is None:
            return
        elif not isinstance(raw_insert, Mapping):
            raise ValueError("insert payload must be a mapping with role and text")
        else:
            raw_role = raw_insert.get("role")
            raw_text = raw_insert.get("text")
            if not isinstance(raw_role, str) or not isinstance(raw_text, str):
                raise ValueError("insert payload requires string role and text fields")
            else:
                state.pending_inserts.append(
                    self.layout.message_token_ids(raw_role, raw_text)
                )
                if (
                    raw_role == "tool"
                    and state.force_result_frames > 0
                    and raw_text.startswith(("result done", "result failed"))
                ):
                    state.result_wait_frames = 0
                else:
                    pass
                state.is_idle_paused = False
                state.quiet_frames_since_reply = 0
                self.sync_coalesce_target()

    def extract_payload_mapping(self, payload: StagePayload) -> Mapping[str, object]:
        if not isinstance(payload.data, Mapping):
            raise ValueError("Thinker stage payload.data must be a mapping")
        else:
            return payload.data

    def extract_micro_timings(
        self, payload_mapping: Mapping[str, object]
    ) -> dict[str, float]:
        raw_timings = payload_mapping.get("micro_timings")
        if not isinstance(raw_timings, Mapping):
            return {}
        else:
            timings: dict[str, float] = {}
            for key, value in raw_timings.items():
                if (
                    isinstance(key, str)
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    timings[key] = float(value)
                else:
                    pass
            return timings

    def extract_vad_flags(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, object],
    ) -> tuple[bool, bool]:
        block_rms = parse_optional_float(payload_mapping, "block_rms", 0.0)
        energy_speech = block_rms >= state.voice_rms_threshold
        is_listening = parse_optional_bool(
            payload_mapping, "is_listening_speech", energy_speech
        )
        is_talking_over = parse_optional_bool(
            payload_mapping, "is_talking_over_speech", energy_speech
        )
        return is_listening, is_talking_over

    def empty_frame_output(
        self,
        state: AmphionLiveSessionState,
        *,
        frame_index: int,
        eos: bool,
        micro_timings: dict[str, float],
        reply_finished: bool = False,
        reply_id: int | None = None,
        reply_text: str = "",
        reply_done_reason: ReplyDoneReason | None = None,
    ) -> ThinkerFramePayload:
        return {
            "frame_index": frame_index,
            "eos": eos,
            "reply_id": reply_id,
            "reply_started": False,
            "reply_forced": False,
            "speech_delay_frames": self.spec.speech_delay_frames,
            "reply_token_id": None,
            "reply_text_delta": "",
            "reply_text": reply_text,
            "reply_finished": reply_finished,
            "reply_done_reason": reply_done_reason,
            "previous_reply_finished": False,
            "previous_reply_id": None,
            "previous_reply_text": "",
            "previous_reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "micro_timings": micro_timings,
        }

    def early_result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload | None:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        if request_data.phase != "header_burst" or request_data.header_step_index != 0:
            return None
        else:
            state = request_data.session_state
            assert state is not None
        # An existing turn can still emit audio or be cut on this frame.
        if (
            request_data.unit_eos
            or request_data.yield_fired
            or state.active_reply is not None
            or state.talker_speaking
            or self.spec.speech_delay_frames < 1
            or self.spec.header_frames != 0
        ):
            return None
        else:
            return self.result(session_identity, request_data)

    def finish_continuation(self, request_data: SGLangARRequestData) -> None:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        state = request_data.session_state
        assert state is not None and state.deferred_opening is None
        state.deferred_opening = DeferredOpening(
            reply_id=request_data.reply_id,
            forced=request_data.reply_forced,
            first_token_id=request_data.reply_token_id,
            text=request_data.reply_text,
            text_delta=request_data.reply_text_delta,
            finished=request_data.reply_finished,
            tool_calls=request_data.tool_calls,
            tool_call_error=request_data.tool_call_error,
        )

    def include_deferred_opening(
        self, state: AmphionLiveSessionState, frame: ThinkerFramePayload
    ) -> ThinkerFramePayload:
        opening = state.deferred_opening
        if opening is None:
            return frame
        else:
            state.deferred_opening = None
        if opening.tool_call_error is not None:
            raise ValueError(opening.tool_call_error)
        else:
            pass
        if opening.reply_id is not None:
            frame["reply_started"] = True
            frame["reply_id"] = opening.reply_id
            frame["reply_forced"] = opening.forced
            frame["speech_delay_frames"] = self.spec.speech_delay_frames - 1
            frame["reply_token_id"] = opening.first_token_id
            delta = frame["reply_text_delta"]
            assert isinstance(delta, str)
            frame["reply_text_delta"] = opening.text_delta + delta
            frame["reply_text"] = frame["reply_text"] or opening.text
            if opening.finished:
                frame["reply_finished"] = True
                frame["reply_done_reason"] = "eos"
            else:
                pass
        else:
            pass
        if opening.tool_calls:
            calls = frame["tool_calls"]
            assert isinstance(calls, list)
            frame["tool_calls"] = [
                call.to_payload_dict() for call in opening.tool_calls
            ] + calls
        else:
            pass
        return frame

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        state = self.states[session_identity]
        payload_mapping = self.extract_payload_mapping(payload)
        if "encoder_frame" not in payload_mapping:
            raise ValueError("Thinker stage payload missing 'encoder_frame'")
        else:
            encoder_frame = payload_mapping["encoder_frame"]
        self.queue_insert_if_present(state, payload_mapping)
        if encoder_frame is None:
            return ARSessionPreparation(bypass_generation=True)
        else:
            pass
        if not isinstance(encoder_frame, torch.Tensor):
            raise ValueError("encoder_frame must be a torch.Tensor or None")
        else:
            pass
        is_listening, _ = self.extract_vad_flags(state, payload_mapping)
        can_pause = (
            state.idle_pause
            and state.deferred_opening is None
            and state.active_reply is None
            and not state.is_open
            and not state.in_header
            and not state.pending_inserts
            and not state.yield_consumed
            and state.pending_replay_users is None
        )
        previous_paused = state.is_idle_paused
        if can_pause:
            if is_listening:
                state.is_idle_paused = False
                state.quiet_frames_since_reply = 0
                preparation = ARSessionPreparation()
            else:
                state.quiet_frames_since_reply += 1
                if state.quiet_frames_since_reply > IDLE_PAUSE_QUIET_FRAMES:
                    state.is_idle_paused = True
                    preparation = ARSessionPreparation(bypass_generation=True)
                else:
                    preparation = ARSessionPreparation()
        else:
            state.is_idle_paused = False
            state.quiet_frames_since_reply = 0
            preparation = ARSessionPreparation()
        if state.is_idle_paused != previous_paused:
            self.sync_coalesce_target()
        else:
            pass
        return preparation

    def complete_without_generation(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> StagePayload:
        state = self.states[session_identity]
        payload_mapping = self.extract_payload_mapping(payload)
        micro_timings = self.extract_micro_timings(payload_mapping)
        eos = parse_optional_bool(payload_mapping, "eos", bool(chunk.eos))
        frame_index = (
            state.frame_index
            if eos and payload_mapping.get("encoder_frame") is None
            else parse_optional_int(payload_mapping, "frame_index", state.frame_index)
        )
        if eos and state.active_reply is not None:
            closed_reply = state.active_reply
            state.active_reply = None
            frame = self.empty_frame_output(
                state,
                frame_index=frame_index,
                eos=True,
                micro_timings=micro_timings,
                reply_finished=True,
                reply_id=closed_reply.reply_id,
                reply_text=decode_tokens_text(self.tokenizer, closed_reply.token_ids),
                reply_done_reason="session_end",
            )
        else:
            has_audio_block = payload_mapping.get("insert") is None and not (
                eos and payload_mapping.get("encoder_frame") is None
            )
            if (
                state.is_idle_paused
                and payload_mapping.get("encoder_frame") is not None
            ):
                is_listening, is_talking_over = self.extract_vad_flags(
                    state, payload_mapping
                )
                state.block_listening.append(is_listening)
                state.block_talking_over.append(is_talking_over)
                state.frame_index += 1
            elif has_audio_block and payload_mapping.get("encoder_frame") is None:
                is_listening, is_talking_over = self.extract_vad_flags(
                    state, payload_mapping
                )
                state.block_listening.append(is_listening)
                state.block_talking_over.append(is_talking_over)
            else:
                pass
            frame = self.empty_frame_output(
                state,
                frame_index=frame_index,
                eos=eos,
                micro_timings=micro_timings,
            )
        payload.data = self.include_deferred_opening(state, frame) if eos else frame
        return payload

    @torch.inference_mode()
    def make_request(
        self, payload: StagePayload, opening_token_ids: list[int], max_new_tokens: int
    ) -> Req:
        sampling_params = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            ignore_eos=True,
            skip_special_tokens=False,
        )
        sampling_params.normalize(self.tokenizer)
        sglang_req = Req(
            payload.request_id,
            "",
            array("q", opening_token_ids),
            sampling_params,
            vocab_size=self.spec.vocab_size,
        )
        sglang_req.tokenizer = self.tokenizer
        sglang_req.return_hidden_states = True
        return sglang_req

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> AmphionLiveUnitRequestData:
        unit_start_time = time.perf_counter()
        state = self.states[session_identity]
        if chunk is state.opening_chunk:
            opening_ids = [self.placeholder_token_id] * len(state.system_ids)
            if len(opening_ids) >= self.context_length:
                raise ValueError("AmphionLive system prefix exceeds context length")
            else:
                pass
            rows = fuse_system_prefix(
                self.model.get_input_embeddings(),
                self.heads,
                state.system_ids,
                state,
                self.fusion_history_len,
            )
            state.fusion_rows.append(rows)
            state.position_count = len(opening_ids)
            state.opening_chunk = None
            return AmphionLiveUnitRequestData(
                req=self.make_request(payload, opening_ids, 1),
                input_ids=torch.tensor(opening_ids),
                max_new_tokens=1,
                input_embeds_are_projected=True,
                stage_payload=payload,
                session_state=state,
                phase="system_prefix",
                next_decode_input_token_id=self.placeholder_token_id,
            )
        else:
            pass
        spec = self.spec
        payload_mapping = self.extract_payload_mapping(payload)
        needs_system_prefill = state.position_count == 0
        system_ids = list(state.system_ids) if needs_system_prefill else []
        replay_users = state.pending_replay_users
        replay_length = (
            sum(int(tensor.shape[1]) for tensor in replay_users)
            if replay_users is not None
            else 0
        )
        insert_ids = [
            token_id
            for message_ids in state.pending_inserts
            for token_id in message_ids
        ]

        new_position_count = len(system_ids) + replay_length + len(insert_ids) + 1
        max_burst_tokens = len(self.layout.header_ids) + state.max_tool_tokens + 4
        if (
            state.position_count + new_position_count + max_burst_tokens
            > self.context_length
        ):
            raise ValueError(
                "AmphionLive Thinker session reached context limit "
                f"{self.context_length}"
            )
        else:
            pass
        raw_talker_speaking = payload_mapping.get("talker_speaking")
        if isinstance(raw_talker_speaking, bool):
            raw_talker_reply_id = payload_mapping.get("talker_speaking_reply_id")
            if isinstance(raw_talker_reply_id, int) and not isinstance(
                raw_talker_reply_id, bool
            ):
                talker_reply_id: int | None = raw_talker_reply_id
            else:
                talker_reply_id = None
            state.update_talker_speaking(raw_talker_speaking, reply_id=talker_reply_id)
        else:
            pass
        raw_frame = payload_mapping.get("encoder_frame")
        assert isinstance(raw_frame, torch.Tensor)
        is_listening, is_talking_over = self.extract_vad_flags(state, payload_mapping)
        state.block_listening.append(is_listening)
        state.block_talking_over.append(is_talking_over)

        state.pending_replay_users = None
        state.pending_inserts.clear()

        token_in = state.prev_token_id
        consumed = state.yield_consumed
        if token_in == spec.im_start_token_id:
            state.is_open = True
        else:
            pass
        is_closed_slot = (not (state.is_open or consumed)) or (
            token_in == spec.pad_token_id and not consumed
        )
        if token_in == spec.im_end_token_id or consumed:
            state.is_open = False
        else:
            pass
        pending_barge_frames = state.pending_barge_frames
        state.pending_barge_frames = None

        if state.position_count == 0:
            opening_token_ids = [self.placeholder_token_id] * new_position_count
        else:
            opening_token_ids = [self.placeholder_token_id] * (new_position_count - 1)

        prefill_plan = PendingPrefillFusionPlan(
            needs_system_prefill=needs_system_prefill,
            system_ids=system_ids,
            replay_users=replay_users,
            insert_ids=insert_ids,
            token_in=token_in,
            yield_consumed=consumed,
            is_closed_slot=is_closed_slot,
            pending_barge_frames=pending_barge_frames,
            expected_new_positions=new_position_count,
        )

        sglang_req = self.make_request(payload, opening_token_ids, max_burst_tokens)
        unit_eos = parse_optional_bool(payload_mapping, "eos", bool(chunk.eos))
        return AmphionLiveUnitRequestData(
            req=sglang_req,
            input_ids=torch.tensor(opening_token_ids, dtype=torch.long),
            max_new_tokens=max_burst_tokens,
            input_embeds_are_projected=True,
            stage_payload=payload,
            session_state=state,
            prefill_plan=prefill_plan,
            encoder_frame=raw_frame.reshape(-1),
            frame_index=state.frame_index,
            is_closed_slot=is_closed_slot,
            yield_consumed=consumed,
            unit_eos=unit_eos,
            upstream_micro_timings=self.extract_micro_timings(payload_mapping),
            unit_start_time=unit_start_time,
        )

    def result(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
    ) -> StagePayload:
        assert isinstance(request_data, AmphionLiveUnitRequestData)
        if request_data.tool_call_error is not None:
            raise ValueError(request_data.tool_call_error)
        else:
            pass
        state = request_data.session_state
        assert state is not None
        payload = request_data.stage_payload
        assert payload is not None

        if request_data.phase == "system_prefix":
            payload.data = {"opened": True}
            return payload
        else:
            pass
        if request_data.unit_eos and state.active_reply is not None:
            closed_reply = state.active_reply
            state.active_reply = None
            request_data.reply_id = closed_reply.reply_id
            request_data.reply_finished = True
            request_data.reply_done_reason = "session_end"
            request_data.reply_text = decode_tokens_text(
                self.tokenizer, closed_reply.token_ids
            )
        else:
            pass

        result_time = time.perf_counter()
        thinker_step_ms = (result_time - request_data.unit_start_time) * 1000.0
        merged_timings: dict[str, float] = {
            **request_data.upstream_micro_timings,
            "audio_proj_ms": request_data.audio_proj_ms,
            "fusion_window_ms": request_data.fusion_window_ms,
            "sglang_backbone_ms": request_data.sglang_backbone_ms,
            "yield_head_ms": request_data.yield_head_ms,
            "thinker_step_ms": thinker_step_ms,
            "build_to_prefill_ms": request_data.build_to_prefill_ms,
            "sample_to_result_ms": (
                (result_time - request_data.last_sample_time) * 1000.0
                if request_data.last_sample_time is not None
                else 0.0
            ),
            "thinker_forward_steps": float(request_data.generation_steps),
        }
        frame: ThinkerFramePayload = {
            "frame_index": request_data.frame_index,
            "eos": request_data.unit_eos,
            "reply_id": request_data.reply_id,
            "reply_started": request_data.reply_started,
            "reply_forced": request_data.reply_forced,
            "speech_delay_frames": self.spec.speech_delay_frames,
            "reply_token_id": request_data.reply_token_id,
            "reply_text_delta": request_data.reply_text_delta,
            "reply_text": request_data.reply_text,
            "reply_finished": request_data.reply_finished,
            "reply_done_reason": request_data.reply_done_reason,
            "previous_reply_finished": request_data.previous_reply_finished,
            "previous_reply_id": request_data.previous_reply_id,
            "previous_reply_text": request_data.previous_reply_text,
            "previous_reply_done_reason": request_data.previous_reply_done_reason,
            "yield_fired": request_data.yield_fired,
            "yield_prob": request_data.yield_prob,
            "tool_calls": [
                parsed_call.to_payload_dict() for parsed_call in request_data.tool_calls
            ],
            "micro_timings": merged_timings,
        }
        payload.data = self.include_deferred_opening(state, frame)
        return payload


def build_prefill_token_buckets(max_open_sessions: int) -> list[int]:
    """Cover continuation batches and one or two concurrent opening prefills."""
    target_cap = max(1, int(max_open_sessions))
    candidates = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    buckets = [size for size in candidates if size <= target_cap]
    if not buckets or buckets[-1] < target_cap:
        buckets.append(target_cap)
    else:
        pass
    opening_positions = DEFAULT_OPENING_SYSTEM_TOKENS + 1
    return sorted(
        set(buckets) | {opening_positions * n for n in range(1, min(2, target_cap) + 1)}
    )


def build_hybrid_decode_cuda_graph_bs(max_batch_size: int) -> list[int]:
    """Build DECODE CUDA graph batch-size buckets covering max_batch_size."""
    target_cap = max(1, int(max_batch_size))
    candidates = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    buckets = [size for size in candidates if size <= target_cap]
    if not buckets or buckets[-1] < target_cap:
        buckets.append(target_cap)
    else:
        pass
    return buckets


class AmphionLiveThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    """Build the SGLang-Omni Stage 1 Thinker scheduler for Qwen3.5 9B and Qwen3 4B/1.7B."""

    model_name: str = "AmphionLive Thinker"
    context_length: int = DEFAULT_CONTEXT_LENGTH
    supports_context_length_override: ClassVar[bool] = True
    supports_breakable_prefill_cuda_graph: bool = True
    supports_full_prefill_cuda_graph: bool = True
    tokenizer: PreTrainedTokenizerBase
    layout: SessionPromptLayout
    heads: DuplexHeads
    runner: AmphionLiveThinkerRunner
    adapter: AmphionLiveThinkerAdapter

    def __init__(
        self,
        spec: AmphionLiveSpec,
        *,
        max_open_sessions: int = 8,
        idle_pause: bool = False,
        quantization: str | None = None,
        enable_prefill_cuda_graph: bool = True,
        prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    ) -> None:
        self.spec = spec
        self.max_open_sessions = max(1, int(max_open_sessions))
        self.idle_pause = bool(idle_pause)
        self.quantization = quantization
        self.enable_prefill_cuda_graph = bool(enable_prefill_cuda_graph)
        self.prefill_coalesce_wait_ms = max(0.0, float(prefill_coalesce_wait_ms))
        if spec.is_hybrid_backbone:
            self.model_arch_override = AMPHIONLIVE_QWEN35_ARCH
        else:
            self.model_arch_override = AMPHIONLIVE_QWEN3_ARCH

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        # Budget 4096 KV positions (~5.4 min at 12.5 Hz) per concurrent slot at full
        # max_sessions occupancy to preserve VRAM for colocated Perception + Talker,
        # while allowing single/low-concurrency sessions to burst up to context_length (16K).
        # Operators can override via server_args_overrides["max_total_tokens"].
        # Full-concurrency default budgets ~5.4 min per session (4096 frames * 80 ms)
        # without eviction; sliding-window KV eviction and long-session reopen are
        # tracked for a follow-up PR.
        kv_token_budget = max(self.context_length, self.max_open_sessions * 4096)
        max_running_requests = self.max_open_sessions + EXTRA_REQUEST_SLOTS
        use_hybrid_decode_graph = (
            self.enable_prefill_cuda_graph and self.spec.is_hybrid_backbone
        )
        use_prefill_graph = (
            self.enable_prefill_cuda_graph and not self.spec.is_hybrid_backbone
        )
        defaults: dict[str, str | int | float | bool | list[int]] = {
            "max_running_requests": max_running_requests,
            "max_total_tokens": kv_token_budget,
            "dtype": dtype,
            "enable_streaming_session": True,
            "disable_radix_cache": True,
            "disable_cuda_graph": not (use_prefill_graph or use_hybrid_decode_graph),
            "disable_overlap_schedule": True,
            "chunked_prefill_size": -1,
            "enable_return_hidden_states": True,
            "attention_backend": "triton",
            "page_size": 1,
            "sampling_backend": "pytorch",
            "trust_remote_code": False,
            "enable_torch_compile": False,
        }
        if use_prefill_graph:
            defaults["cuda_graph_backend_prefill"] = CudaGraphBackend.BREAKABLE
            defaults["cuda_graph_bs_prefill"] = build_prefill_token_buckets(
                self.max_open_sessions
            )
        else:
            defaults["cuda_graph_backend_prefill"] = CudaGraphBackend.DISABLED
        if self.quantization is not None:
            defaults["quantization"] = self.quantization
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if (
            self.spec.is_hybrid_backbone
            and not bool(overrides.get("disable_cuda_graph"))
            and "cuda_graph_bs" not in self.server_args_overrides
        ):
            overrides["cuda_graph_bs"] = build_hybrid_decode_cuda_graph_bs(
                int(overrides["cuda_graph_max_bs"])
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        model = model_worker.model_runner.model
        cfg = resolved_view(server_args)
        decode_max_bs = get_decode_cuda_graph_max_bs(server_args)
        target_slots = max(
            HYBRID_DECODE_GRAPH_BUFFER_SLOTS,
            int(cfg.max_running_requests or 1),
            int(decode_max_bs or 1),
        )
        assert isinstance(model, DecodeEmbeddingBufferMixin)
        model.ensure_decode_embeds_buffer(target_slots)

    def validate_after_model_setup(
        self, model: torch.nn.Module, server_args: ServerArgs
    ) -> None:
        assert isinstance(model, DecodeEmbeddingBufferMixin)
        buffer = model.decode_embeds_buffer
        model_buffer_bs = int(buffer.shape[0]) if buffer is not None else None
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            model_buffer_bs=model_buffer_bs,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )

    def customize_server_args(self, server_args: ServerArgs) -> None:
        cfg = resolved_view(server_args)
        if (
            cfg.cuda_graph_config.prefill.backend == CudaGraphBackend.FULL
            and cfg.cuda_graph_config.prefill.full_prefill_max_req is None
        ):
            cfg.cuda_graph_config.prefill.full_prefill_max_req = (
                self.max_open_sessions + EXTRA_REQUEST_SLOTS
            )
        else:
            pass

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_amphionlive_models()
        self.tokenizer = get_tokenizer(checkpoint_dir)
        self.layout = SessionPromptLayout.from_spec(self.tokenizer, self.spec)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> AmphionLiveThinkerRunner:
        self.runner = AmphionLiveThinkerRunner(
            model_worker,
            output_proc,
            spec=self.spec,
            heads=self.heads,
            layout=self.layout,
            tokenizer=self.tokenizer,
        )
        return self.runner

    def make_adapters(self, model: AmphionLiveBackboneModel) -> tuple[None, None]:
        if int(model.config.hidden_size) != self.spec.hidden_size:
            raise ValueError(
                "Thinker hidden_size differs from amphionlive.json: "
                f"{model.config.hidden_size} != {self.spec.hidden_size}"
            )
        else:
            pass
        device = model.get_input_embeddings().weight.device
        self.heads = DuplexHeads.from_spec(self.spec, device=device)
        self.adapter = AmphionLiveThinkerAdapter(
            model,
            self.heads,
            spec=self.spec,
            layout=self.layout,
            tokenizer=self.tokenizer,
            context_length=self.context_length,
            default_idle_pause=self.idle_pause,
            prefill_coalesce_wait_ms=self.prefill_coalesce_wait_ms,
        )
        return None, None

    def extra_scheduler_kwargs(
        self,
    ) -> dict[str, AmphionLiveThinkerAdapter | int | float | bool]:
        return {
            "session_adapter": self.adapter,
            "request_build_max_workers": 1,
            "prefill_coalesce_requests": 0,
            "prefill_coalesce_wait_ms": self.prefill_coalesce_wait_ms,
            "prefill_coalesce_when_idle": self.prefill_coalesce_wait_ms > 0.0,
        }

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler,
        model_runner: ModelRunner,
    ) -> None:
        self.adapter.bind_scheduler(scheduler)
        if scheduler.server_args.skip_server_warmup:
            return
        else:
            if not resolved_view(scheduler.server_args).disable_cuda_graph:
                self.runner.capture_header_fusion()
            else:
                pass
            self.warm_up_sessions(scheduler)

    @torch.inference_mode()
    def warm_up_sessions(self, scheduler: OmniScheduler) -> None:
        bridge = scheduler.session_bridge
        assert bridge is not None
        frame = torch.zeros(self.spec.encoder_dim)
        for batch_size in range(1, min(2, self.max_open_sessions) + 1):
            identities = [
                SessionIdentity(f"thinker-warmup-{batch_size}-{row}")
                for row in range(batch_size)
            ]
            request = OmniRequest(
                inputs=None,
                params={
                    "system_ids": [self.spec.pad_token_id]
                    * DEFAULT_OPENING_SYSTEM_TOKENS
                },
            )
            try:
                for identity in identities:
                    bridge.apply_operation(
                        StagePayload(identity.id, request, None),
                        SessionOperation("open", identity, ("thinker",)),
                    )
                warm_replay = self.spec.is_hybrid_backbone and batch_size == 1
                for sequence in range(
                    -1 if self.spec.is_hybrid_backbone else 0, 4 if warm_replay else 2
                ):
                    chunk = TimedChunk(
                        "audio",
                        sequence * FRAME_DURATION_MS,
                        FRAME_DURATION_MS,
                        sequence,
                        b"",
                        "pcm16",
                    )
                    for identity in identities:
                        payload = StagePayload(
                            f"{identity.id}-{sequence}",
                            request,
                            {"encoder_frame": frame},
                        )
                        if sequence < 0:
                            payload.request_id = identity.id
                            opening_unit = bridge.units_by_request_id[identity.id]
                            data = self.adapter.build(
                                identity, opening_unit.chunk, payload
                            )
                            scheduler.enqueue_built_request(payload, False, data)
                            continue
                        else:
                            pass
                        unit = bridge.accept(
                            payload,
                            SessionOperation("append", identity, ("thinker",), chunk),
                        )
                        bridge.prepare_unit(unit, payload)
                        if sequence >= 2:
                            # Two short replays exercise both cache alignments of the hybrid prefill kernels.
                            state = self.adapter.states[identity]
                            state.pending_replay_users = [
                                embedding for _, embedding, _ in state.recent_users
                            ]
                        else:
                            pass
                        data = self.adapter.build(identity, chunk, payload)
                        # Limit synthetic units to one sample regardless of the model's reply decision.
                        data.req.sampling_params.max_new_tokens = 1
                        scheduler.enqueue_built_request(payload, False, data)
                    batch = scheduler.get_next_batch_to_run()
                    if batch is None or len(batch.reqs) != batch_size:
                        raise RuntimeError(
                            f"Thinker warmup could not schedule batch of {batch_size}"
                        )
                    else:
                        scheduler.cur_batch = batch
                    result = scheduler.run_batch(batch)
                    if not isinstance(result, GenerationBatchResult):
                        raise RuntimeError("Thinker warmup forward failed")
                    else:
                        scheduler.process_batch_result(batch, result)
                    scheduler.last_batch = batch
                    completed = set()
                    while not scheduler.outbox.empty():
                        message = scheduler.outbox.get_nowait()
                        if message.type == "error":
                            raise RuntimeError(f"Thinker warmup failed: {message.data}")
                        elif message.type == "result":
                            completed.add(message.request_id)
                        else:
                            pass
                    if completed != {
                        (identity.id if sequence < 0 else f"{identity.id}-{sequence}")
                        for identity in identities
                    }:
                        raise RuntimeError(
                            "Thinker warmup did not finish all session units"
                        )
                    else:
                        for request_id in completed:
                            scheduler.completed_request_ids.pop(request_id, None)
                if scheduler.get_next_batch_to_run() is not None:
                    raise RuntimeError("Unexpected pending batch after Thinker warmup")
                else:
                    scheduler.last_batch = scheduler.cur_batch = None
            finally:
                bridge.close_open_sessions()

    def build_runtime(
        self,
        *,
        model_worker: ModelWorker,
        model: AmphionLiveBackboneModel,
        output_proc: SGLangOutputProcessor,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
    ) -> tuple[OmniScheduler, AmphionLiveThinkerRunner]:
        hidden_output_proc = SGLangOutputProcessor(capture_hidden=True)
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=hidden_output_proc,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )


def create_thinker_scheduler(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int = 8,
    idle_pause: bool = False,
    quantization: str | None = None,
    enable_prefill_cuda_graph: bool = True,
    prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler:
    """Create the SGLang-Omni Stage 1 Thinker scheduler for an exported AmphionLive model."""
    resolved_device = resolve_concrete_device(device, gpu_id)
    spec = AmphionLiveSpec.from_model_dir(model_path)
    builder = AmphionLiveThinkerEngineBuilder(
        spec,
        max_open_sessions=max_open_sessions,
        idle_pause=idle_pause,
        quantization=quantization,
        enable_prefill_cuda_graph=enable_prefill_cuda_graph,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
    )
    return builder.build(
        model_path,
        dtype=dtype,
        device=resolved_device.type,
        gpu_id=resolved_device.index,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )


__all__ = [
    "AMPHIONLIVE_QWEN3_ARCH",
    "AMPHIONLIVE_QWEN35_ARCH",
    "ActiveReplyState",
    "AmphionLiveQwen3ForCausalLM",
    "AmphionLiveQwen35ForCausalLM",
    "AmphionLiveSessionState",
    "AmphionLiveThinkerAdapter",
    "AmphionLiveThinkerEngineBuilder",
    "AmphionLiveThinkerRunner",
    "AmphionLiveUnitRequestData",
    "DUPLEX_HEAD_WEIGHT_PREFIXES",
    "ParsedToolCall",
    "PendingPrefillFusionPlan",
    "build_prefill_token_buckets",
    "checked_tool_call",
    "create_thinker_scheduler",
    "is_duplex_head_weight_name",
    "materialize_prefill_fusion_batch",
    "parse_tool_call",
    "register_amphionlive_models",
]
