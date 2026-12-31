# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Live's speech blocks, streaming delegation tags and paralanguage markers."""

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol, TypedDict
from zoneinfo import ZoneInfo

import torch
from transformers import PreTrainedTokenizerBase

# note (SolarisAdams): State, up to five style tags, five words, turn_eos and im_end.
MAX_TEXT_TOKENS = 5
MAX_BLOCK_TOKENS = 1 + 5 + MAX_TEXT_TOKENS + 2
REPETITION_WINDOW = 128
DATE_SUFFIX = re.compile(
    r"\n\n当前日期（北京时间）：\d{4}年\d{1,2}月\d{1,2}日，星期[一二三四五六日]。$"
)


def session_prompt(
    instructions: str | None, default: str, now: datetime | None = None
) -> str:
    template = DATE_SUFFIX.sub("", (instructions or "").strip() or default.strip())
    zone = ZoneInfo("Asia/Shanghai")
    day = (now.astimezone(zone) if now else datetime.now(zone)).date()
    weekday = "一二三四五六日"[day.weekday()]
    return f"{template}\n\n当前日期（北京时间）：{day.year}年{day.month}月{day.day}日，星期{weekday}。"


ATTRIBUTES = [
    "喜悦",
    "悲伤",
    "生气",
    "愤怒",
    "懊悔",
    "安慰",
    "委屈",
    "撒娇",
    "恐惧",
    "语速快",
    "语速慢",
    "语调高",
    "语调低",
    "音量大",
    "音量小",
    "四川话",
    "粤语",
    "上海话",
    "湖南话",
    "山东话",
    "东北话",
    "陕西话",
    "河北话",
    "安徽话",
    "闽南语",
]


STATES = ("silence", "response", "backchannel", "listen")
QUIET_STATES = ("silence", "listen")


class TokenDecoder(Protocol):
    def __call__(self, tokens: list[int], /, *, skip_special_tokens: bool) -> str: ...


class Decision(TypedDict):
    state: str
    text: str
    text_token_ids: list[int]
    attributes: list[str]
    raw: str
    token_ids: list[int]
    turn_eos: bool
    chunk_eos: bool
    protocol_errors: list[str]
    delegation_started: bool
    delegations: list[str]


class DelegationStream:
    """Keep incomplete task text private until its closing token arrives."""

    def __init__(self, opening: int, closing: int) -> None:
        self.opening = opening
        self.closing = closing
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.clear_task()

    def clear_task(self) -> None:
        self.depth = 0
        self.pending: list[int] = []
        self.invalid = False

    def split(
        self,
        tokens: list[int],
        ids: dict[str, int],
        special: set[int],
        decode: TokenDecoder,
        errors: list[str],
    ) -> tuple[list[int], list[str]]:
        speech, goals = [], []
        for token in tokens:
            if token == self.opening:
                if self.depth:
                    self.invalid = True
                    errors.append("nested_delegation")
                else:
                    pass
                self.depth += 1
            elif token == self.closing:
                if not self.depth:
                    errors.append("unexpected_delegation_close")
                    continue
                else:
                    pass
                self.depth -= 1
                if not self.depth:
                    if not self.invalid:
                        goal = decode(self.pending, skip_special_tokens=False).strip()
                        if goal:
                            goals.append(goal)
                        else:
                            errors.append("empty_delegation")
                    else:
                        pass
                    self.clear_task()
                else:
                    pass
            elif token == ids["turn_eos"]:
                if self.depth:
                    errors.append("unclosed_delegation_at_turn_end")
                    self.clear_task()
                else:
                    pass
            elif self.depth:
                if token in special:
                    self.invalid = True
                    errors.append("protocol_token_in_delegation")
                else:
                    self.pending.append(token)
            else:
                speech.append(token)
        return speech, goals

    def parse(
        self,
        tokens: list[int],
        ids: dict[str, int],
        special: set[int],
        attributes: dict[int, str],
        decode: TokenDecoder,
    ) -> Decision:
        """Follow native LLaDA-Live framing, retaining raw IDs for diagnostics."""
        names = {ids[name]: name for name in STATES}
        state = names.get(tokens[0], "invalid") if tokens else "invalid"
        chunk = bool(tokens and tokens[-1] == ids["im_end"])
        turn = ids["turn_eos"] in tokens
        errors, body, attrs = [], [], []
        if state == "listen":
            self.reset()
        else:
            pass
        if state == "invalid":
            errors.append("invalid_first_state")
        else:
            pass
        if not chunk:
            errors.append("missing_im_end")
        else:
            pass

        # note (SolarisAdams): A missing state may put the opening tag at offset zero. Keep tracking a malformed task until its matching close, even across ticks.
        start = 0 if state == "invalid" else 1
        speech, goals = self.split(
            tokens[start : -1 if chunk else None], ids, special, decode, errors
        )
        for token in speech:
            if token in attributes and token in special:
                name = attributes[token]
                if self.active:
                    errors.append("attribute_in_continuation")
                else:
                    pass
                if body:
                    errors.append("attribute_after_body")
                else:
                    pass
                if name in attrs:
                    errors.append("duplicate_attribute")
                else:
                    pass
                attrs.append(name)
            elif token in special:
                errors.append("extra_protocol_token_in_body")
            else:
                body.append(token)
        if len(body) > MAX_TEXT_TOKENS:
            errors.append("more_than_5_body_tokens")
        else:
            pass
        if state in QUIET_STATES:
            if body or attrs or turn:
                errors.append("quiet_state_payload")
            else:
                pass
            if goals or self.opening in tokens:
                errors.append("delegation_in_quiet_state")
            else:
                pass
        else:
            pass
        if turn and (
            tokens[-2:] != [ids["turn_eos"], ids["im_end"]]
            or tokens.count(ids["turn_eos"]) != 1
        ):
            errors.append("turn_end_not_followed_by_chunk_end")
        else:
            pass
        if errors and self.depth:
            self.invalid = True
        else:
            pass
        if state == "invalid" or not chunk:
            body, attrs = [], []
        else:
            pass
        self.active = bool((self.active or body) and not turn and state != "listen")
        return Decision(
            state=state,
            attributes=attrs,
            raw=decode(tokens, skip_special_tokens=False),
            token_ids=tokens,
            text=decode(body, skip_special_tokens=False),
            text_token_ids=body,
            turn_eos=turn,
            chunk_eos=chunk,
            protocol_errors=errors,
            delegation_started=self.opening in tokens,
            delegations=[] if errors else goals,
        )


CONVERSATION_FORMAT = "chatml_sft_v2"
ROLES = ("system", "user", "assistant", "tool")


def special_id(tokenizer: PreTrainedTokenizerBase, token: str) -> int:
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1 or ids[0] not in tokenizer.all_special_ids:
        raise ValueError(
            f"Register {token} as an atomic special token before using {CONVERSATION_FORMAT}"
        )
    else:
        return ids[0]


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def role_header_ids(tokenizer: PreTrainedTokenizerBase, role: str) -> list[int]:
    if role not in ROLES:
        raise ValueError(f"Unsupported role: {role}")
    else:
        pass
    return [special_id(tokenizer, "<|im_start|>")] + encode(tokenizer, role + "\n")


class DuplexProtocol:
    """ChatML framing and streaming delegation parsing, shared by calls with independent delegation streams."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, spec: Mapping[str, object]
    ) -> None:
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids)
        self.im_end = special_id(tokenizer, "<|im_end|>")
        self.delimiters = (
            special_id(tokenizer, "<delegation>"),
            special_id(tokenizer, "</delegation>"),
        )
        ids = {name: special_id(tokenizer, f"<{name}>") for name in STATES}
        ids.update(turn_eos=special_id(tokenizer, "<|turn_eos|>"), im_end=self.im_end)
        if (
            spec.get("format") != "chatml_duplex_imend_400ms5_strict_v2"
            or spec.get("ids") != ids
            or spec.get("chunk_ms") != 400
            or spec.get("max_text_tokens") != MAX_TEXT_TOKENS
            or spec.get("explicit_text_token_ids", True) is not True
            or tokenizer.eos_token_id != self.im_end
        ):
            raise ValueError("Expected a matching 400 ms duplex protocol and tokenizer")
        else:
            pass
        self.ids = ids
        self.quiet_ids = {ids[name] for name in QUIET_STATES}
        vocab = tokenizer.get_vocab()
        self.attrs = {vocab[f"<|{a}|>"]: a for a in ATTRIBUTES if f"<|{a}|>" in vocab}
        self.pad = special_id(tokenizer, "<|audio_pad|>")
        start = special_id(tokenizer, "<|audio_start|>")
        end = special_id(tokenizer, "<|audio_end|>")
        self.boundaries = {
            special_id(tokenizer, "<|im_start|>"),
            self.im_end,
            start,
            self.pad,
            end,
        }
        self.newline = encode(tokenizer, "\n")
        self.user = role_header_ids(tokenizer, "user") + [start]
        self.audio = [self.pad] * 5 + [end]
        self.assistant = (
            [self.im_end] + self.newline + role_header_ids(tokenizer, "assistant")
        )

    def content(self, text: str) -> list[int]:
        ids = encode(self.tokenizer, text)
        if self.boundaries.intersection(ids):
            raise ValueError(
                "Message content cannot introduce ChatML or audio boundaries"
            )
        else:
            pass
        return ids

    def system_ids(self, text: str) -> list[int]:
        return (
            role_header_ids(self.tokenizer, "system")
            + self.content(text)
            + [self.im_end]
            + self.newline
        )

    def chunk_ids(
        self, first: bool, prefix: str = "", closes_previous_block: bool = False
    ) -> tuple[list[int], int]:
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")
        else:
            pass
        head = self.user if first else self.newline + self.user
        if closes_previous_block:
            head = [self.im_end] + head
        else:
            pass
        feedback = self.content("\n" + prefix) if prefix else []
        return head + self.audio + feedback + self.assistant, len(head)

    def parse(self, stream: DelegationStream, ids: list[int]) -> Decision:
        return stream.parse(
            ids, self.ids, self.special, self.attrs, self.tokenizer.decode
        )

    def close_block(
        self, scores: torch.Tensor, generated: Sequence[int], delegating: bool
    ) -> bool:
        """Reserve the final slot in retained KV, even for a runaway reply."""
        if not generated:
            return False
        elif (
            len(generated) >= MAX_BLOCK_TOKENS - 1
            or generated[-1] == self.ids["turn_eos"]
        ):
            scores.fill_(-torch.inf)
            scores[self.im_end] = 0
            return True
        elif (
            len(generated) > MAX_TEXT_TOKENS
            and not delegating
            and not any(tag in generated for tag in self.delimiters)
            and sum(token not in self.special for token in generated) >= MAX_TEXT_TOKENS
        ):
            # note (SolarisAdams): A sixth word cannot fit. Preserve a predicted turn end or delegation, otherwise continue speech on the next audio tick.
            winner = scores.argmax()
            keep = (winner == self.ids["turn_eos"]) | (winner == self.delimiters[0])
            scores.fill_(-torch.inf)
            scores.index_fill_(0, torch.where(keep, winner, self.im_end).reshape(1), 0)
            return True
        else:
            return False

    def sample_speech(
        self,
        scores: torch.Tensor,
        control: torch.Tensor,
        generated: Sequence[int],
        spoken: list[int],
        delegating: bool,
        penalty: float,
    ) -> None:
        # note (SolarisAdams): Never sample a state, a tool request or a turn boundary.
        winner = scores.argmax().reshape(1)
        if (
            not generated
            or generated[0] not in (self.ids["response"], self.ids["backchannel"])
            or delegating
            or any(
                token in generated for token in (*self.delimiters, self.ids["turn_eos"])
            )
        ):
            scores.fill_(-torch.inf)
            scores.index_fill_(0, winner, 0)
            return
        elif penalty != 1:
            prefix = [token for token in generated[1:] if token not in self.special]
            recent = set((spoken[-REPETITION_WINDOW:] + prefix)[-REPETITION_WINDOW:])
            indices = torch.tensor(list(recent), device=scores.device, dtype=torch.long)
            values = scores.index_select(0, indices)
            scores.index_copy_(
                0, indices, torch.where(values < 0, values * penalty, values / penalty)
            )
        else:
            pass
        original = scores.index_select(0, winner)
        scores.masked_fill_(control | control.index_select(0, winner), -torch.inf)
        scores.index_copy_(0, winner, original)
