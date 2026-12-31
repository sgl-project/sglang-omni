# SPDX-License-Identifier: Apache-2.0
"""Required token ids for MiniCPM-o native duplex generation."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass

from transformers import PreTrainedTokenizerBase

REQUIRED_SPECIAL_TOKENS = (
    "<unit>",
    "</unit>",
    "<image>",
    "</image>",
    "<slice>",
    "</slice>",
    "<|listen|>",
    "<|speak|>",
    "<|tts_bos|>",
    "<|tts_eos|>",
    "<|chunk_eos|>",
    "<|chunk_tts_eos|>",
    "<|turn_eos|>",
    "<|tts_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
)
DELEGATE_SPECIAL_TOKENS = ("<delegate>", "</delegate>", "<backend>", "</backend>")
SLOT_SPECIAL_TOKENS = (
    "<user_video_slot>",
    "</user_video_slot>",
    "<user_audio_slot>",
    "</user_audio_slot>",
    "<ai_spoken_slot>",
    "</ai_spoken_slot>",
)
FC_SPECIAL_TOKENS = (
    "<input_event_slot>",
    "</input_event_slot>",
    "<tool_response_event>",
    "</tool_response_event>",
    "<tool_call_id>",
    "</tool_call_id>",
    "<|tool_started|>",
    "<|event_budget_reached|>",
    "<|tool_response_streaming|>",
    "<standalone_event>",
    "</standalone_event>",
    "<ai_non_spoken_slot>",
    "</ai_non_spoken_slot>",
    "<|no_action|>",
    "<|non_spoken_eos|>",
    "<|non_spoken_budget_reached|>",
    "<|non_spoken_hold|>",
    "<|non_spoken_abort|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)


@dataclass(frozen=True)
class DelegateTokenIds:
    """The spans of a checkpoint that hands tasks to the client: it writes a task inside a delegate span and reads the task's result inside a backend span."""

    delegate_start: int
    delegate_end: int
    backend_start: int
    backend_end: int


@dataclass(frozen=True)
class FcSpecialTokenIds:
    """The FC slot protocol vocabulary (tool calling inside the duplex unit)."""

    input_event_slot_start: int
    input_event_slot_end: int
    tool_response_event_start: int
    tool_response_event_end: int
    tool_call_id_start: int
    tool_call_id_end: int
    tool_started: int
    event_budget_reached: int
    tool_response_streaming: int
    standalone_event_start: int
    standalone_event_end: int
    ai_non_spoken_slot_start: int
    ai_non_spoken_slot_end: int
    no_action: int
    non_spoken_eos: int
    non_spoken_budget_reached: int
    non_spoken_hold: int
    non_spoken_abort: int
    think_start: int
    think_end: int
    tool_call_start: int
    tool_call_end: int
    tool_response_start: int
    tool_response_end: int

    @property
    def non_spoken_natural_terminators(self) -> frozenset[int]:
        return frozenset(
            {
                self.no_action,
                self.non_spoken_eos,
                self.non_spoken_hold,
                self.non_spoken_abort,
            }
        )


@dataclass(frozen=True)
class MiniCPMOSpecialTokenIds:
    unit: int
    unit_end: int
    image_start: int
    image_end: int
    slice_start: int
    slice_end: int
    listen: int
    speak: int
    tts_bos: int
    tts_eos: int
    chunk_eos: int
    chunk_tts_eos: int
    turn_eos: int
    tts_pad: int
    audio_start: int
    audio_end: int
    chunk_terminators: frozenset[int]
    turn_terminators: frozenset[int]
    forbidden: frozenset[int]
    # None when the tokenizer has no slot tokens; otherwise the omni-agent slot
    # protocol wraps each modality and moves the listen/speak decision to
    # <ai_spoken_slot>.
    user_video_slot_start: int | None = None
    user_video_slot_end: int | None = None
    user_audio_slot_start: int | None = None
    user_audio_slot_end: int | None = None
    ai_spoken_slot_start: int | None = None
    ai_spoken_slot_end: int | None = None
    slot_boundary_tokens: frozenset[int] = frozenset()
    # None for a tokenizer without the delegate tokens.
    delegate_tokens: DelegateTokenIds | None = None
    # None when the tokenizer has no FC slots; otherwise the FC protocol uses
    # ai_non_spoken_slot and input_event_slot inside each unit.
    fc: FcSpecialTokenIds | None = None
    ordinary_end: int | None = None

    def protocol_token_ids(self) -> frozenset[int]:
        """Every special token id the duplex protocol knows, for filtering decoded text."""
        ids: set[int] = set()

        def add(value: object) -> None:
            if isinstance(value, bool):
                return
            elif isinstance(value, int):
                ids.add(value)
            elif isinstance(value, frozenset):
                ids.update(item for item in value if isinstance(item, int))
            elif is_dataclass(value):
                for item in fields(value):
                    add(getattr(value, item.name))
            else:
                pass

        for item in fields(self):
            add(getattr(self, item.name))
        return frozenset(ids)


def token_id_of(tokenizer: PreTrainedTokenizerBase, token: str) -> int | None:
    """The id of token; None when the tokenizer does not have it."""
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        return None
    else:
        return int(token_id)


def resolve_special_token_ids(
    tokenizer: PreTrainedTokenizerBase, bad_token_ids: tuple[int, ...] = ()
) -> MiniCPMOSpecialTokenIds:
    """Resolve the duplex vocabulary and reject incomplete tokenizers."""

    resolved: list[int] = []
    for token in REQUIRED_SPECIAL_TOKENS:
        token_id = token_id_of(tokenizer, token)
        if token_id is None:
            raise ValueError(f"MiniCPM-o tokenizer is missing required token {token!r}")
        else:
            resolved.append(token_id)
    slot_token_ids = [token_id_of(tokenizer, token) for token in SLOT_SPECIAL_TOKENS]
    fc_token_ids = [token_id_of(tokenizer, token) for token in FC_SPECIAL_TOKENS]
    delegate_token_ids = [
        token_id_of(tokenizer, token) for token in DELEGATE_SPECIAL_TOKENS
    ]
    if None in delegate_token_ids:
        delegate_tokens = None
    else:
        delegate_tokens = DelegateTokenIds(*delegate_token_ids)
    fc_tokens = None if None in fc_token_ids else FcSpecialTokenIds(*fc_token_ids)

    (
        unit,
        unit_end,
        image_start,
        image_end,
        slice_start,
        slice_end,
        listen,
        speak,
        tts_bos,
        tts_eos,
        chunk_eos,
        chunk_tts_eos,
        turn_eos,
        tts_pad,
        audio_start,
        audio_end,
    ) = resolved
    return MiniCPMOSpecialTokenIds(
        ordinary_end=token_id_of(tokenizer, "<|endoftext|>"),
        unit=unit,
        unit_end=unit_end,
        image_start=image_start,
        image_end=image_end,
        slice_start=slice_start,
        slice_end=slice_end,
        listen=listen,
        speak=speak,
        tts_bos=tts_bos,
        tts_eos=tts_eos,
        chunk_eos=chunk_eos,
        chunk_tts_eos=chunk_tts_eos,
        turn_eos=turn_eos,
        tts_pad=tts_pad,
        audio_start=audio_start,
        audio_end=audio_end,
        chunk_terminators=frozenset({listen, chunk_eos, chunk_tts_eos}),
        turn_terminators=frozenset({turn_eos}),
        forbidden=frozenset(
            {
                tts_pad,
                *(int(token_id) for token_id in bad_token_ids if token_id is not None),
                *(int(token_id) for token_id in slot_token_ids if token_id is not None),
            }
        ),
        user_video_slot_start=slot_token_ids[0],
        user_video_slot_end=slot_token_ids[1],
        user_audio_slot_start=slot_token_ids[2],
        user_audio_slot_end=slot_token_ids[3],
        ai_spoken_slot_start=slot_token_ids[4],
        ai_spoken_slot_end=slot_token_ids[5],
        slot_boundary_tokens=frozenset(
            int(token_id) for token_id in slot_token_ids if token_id is not None
        ),
        delegate_tokens=delegate_tokens,
        fc=fc_tokens,
    )


__all__ = [
    "DELEGATE_SPECIAL_TOKENS",
    "REQUIRED_SPECIAL_TOKENS",
    "DelegateTokenIds",
    "MiniCPMOSpecialTokenIds",
    "resolve_special_token_ids",
]
