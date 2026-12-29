# SPDX-License-Identifier: Apache-2.0
"""The conversation history of a Sophon-Realtime Session: open replies, what the listener heard of each, and what the next reply hears."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from sglang_omni.models.sophon_realtime.policy_config import HistoryText
from sglang_omni.models.sophon_realtime.session_audio import (
    INPUT_SAMPLE_RATE_HZ,
    audio_part,
)
from sglang_omni.models.sophon_realtime.speaker import ReplyLink
from sglang_omni.models.sophon_realtime.spoken_text import (
    clean_cut,
    speakable_text,
    trim_said,
)

CUT_MARK = "……（被用户打断）"
# A reply heard whole keeps its audio when it has at least this much
MIN_WHOLE_AUDIO_SAMPLES = INPUT_SAMPLE_RATE_HZ // 10
# A cut reply keeps the audio heard when the listener heard at least this much
MIN_CUT_AUDIO_MS = 500.0

ReplyKind = Literal["answer", "resume"]
ChatMessage = dict[str, object]


@dataclass(kw_only=True)
class Exchange:
    """One user utterance and the reply to it as the history keeps it."""

    user: np.ndarray | None
    text: str = ""
    audio: np.ndarray | None = None


@dataclass(kw_only=True)
class CutReply:
    """The latest reply the user cut: what was heard of it, for a back-channel to resume it."""

    t_ms: float
    said: str
    exchange: Exchange


@dataclass(kw_only=True)
class OpenReply:
    """A reply from its request to its turn.done."""

    turn: int
    kind: ReplyKind
    user: np.ndarray | None
    # Input time it was asked for, or released for a draft
    started_ms: float
    # The shown text, as it streams
    text: str = ""
    # (characters with audio, audio ms) of the latest progress report
    progress: tuple[int, float] = (0, 0.0)
    is_interrupted: bool = False
    # Audio the listener heard: what the graph delivered, or the client's truncate
    heard_ms: float | None = None
    # Merged into the next utterance: leaves no history
    is_voided: bool = False
    # Of the utterance a draft was written for
    generation: int = -1
    # The exchange a resume continues, and its words already spoken
    exchange: Exchange | None = None
    prefix: str = ""


def conversation(
    system_prompt: str,
    history_texts: list[HistoryText],
    history: list[Exchange],
    user: np.ndarray | None,
    assistant_audio: bool,
) -> list[ChatMessage]:
    """What a reply hears: the system prompt, the starting text history, each exchange and the new speech."""
    messages: list[ChatMessage] = [{"role": "system", "content": system_prompt}]
    for item in history_texts:
        if item.text.strip():
            messages.append({"role": item.role, "content": item.text})
        else:
            pass
    for exchange in history:
        if exchange.user is not None:
            messages.append({"role": "user", "content": [audio_part(exchange.user)]})
        else:
            pass
        if exchange.audio is not None and assistant_audio:
            messages.append(
                {"role": "assistant", "content": [audio_part(exchange.audio)]}
            )
        elif exchange.text:
            messages.append({"role": "assistant", "content": exchange.text})
        else:
            pass
    if user is not None:
        messages.append({"role": "user", "content": [audio_part(user)]})
    else:
        pass
    return messages


def resumes(reply: OpenReply | None, t_ms: float, window_ms: float) -> bool:
    """Whether speech at t_ms goes on with the utterance the reply answers: the user talked again within window_ms of asking for it, so the reply is dropped and the next one hears both."""
    return (
        reply is not None
        and reply.user is not None
        and t_ms - reply.started_ms < window_ms
    )


def heard(
    reply: OpenReply,
    link: ReplyLink | None,
    assistant_audio: bool,
    *,
    retained_audio: np.ndarray | None = None,
) -> tuple[str, str, np.ndarray | None]:
    """The reply as the history keeps it (text, and audio when heard whole or for long enough) and the words heard."""
    raw_text = link.raw_text.get(reply.turn, "") if link is not None else ""
    text = speakable_text(raw_text, final=True) if raw_text else reply.text
    if not assistant_audio:
        audio = None
    elif link is None:
        # note (shichangs): A late truncate arrives after the speaker has forgotten the reply.
        audio = retained_audio
    else:
        audio = link.reply_audio(reply.turn)
    text_end, audio_ms = reply.progress
    if reply.heard_ms is None or (
        audio_ms > 0 and reply.heard_ms >= audio_ms and not reply.is_interrupted
    ):
        is_whole = audio is not None and audio.size > MIN_WHOLE_AUDIO_SAMPLES
        return text, text, audio if is_whole else None
    else:
        pass
    fraction = min(1.0, reply.heard_ms / audio_ms) if audio_ms > 0 else 0.0
    said = trim_said(clean_cut(text[: int(min(text_end, len(text)) * fraction)]))
    is_generated = link is None or reply.turn in link.generated
    if audio is not None and is_generated and reply.heard_ms > MIN_CUT_AUDIO_MS:
        kept_audio = audio[: int(reply.heard_ms * INPUT_SAMPLE_RATE_HZ / 1000)]
    else:
        kept_audio = None
    return said + CUT_MARK, said, kept_audio


@dataclass(kw_only=True)
class History:
    """The exchanges a Session keeps, the words the listener heard last and the latest ended reply, which a client truncate may still shorten; shared by the cascade policy and the native full-duplex session."""

    exchanges: list[Exchange] = field(default_factory=list)
    last_reply: OpenReply | None = None
    last_said: str = ""

    def remember(
        self,
        reply: OpenReply,
        link: ReplyLink | None,
        *,
        assistant_audio: bool,
        max_turns: int,
        max_seconds: float,
    ) -> str:
        """Write an ended reply into the history and keep it within max_turns and max_seconds of audio; returns the words the listener heard."""
        kept, said, audio = heard(reply, link, assistant_audio)
        if reply.kind == "resume" and reply.exchange is not None:
            reply.exchange.text = reply.prefix + kept
            reply.exchange.audio = None
            said = reply.prefix + said
        else:
            self.exchanges.append(Exchange(user=reply.user, text=kept, audio=audio))
        self.last_said = said
        self.last_reply = reply
        if link is not None:
            link.forget(reply.turn)
        else:
            pass
        while len(self.exchanges) > max_turns or (
            len(self.exchanges) > 1
            and self.audio_samples() > max_seconds * INPUT_SAMPLE_RATE_HZ
        ):
            self.exchanges.pop(0)
        return said

    def forget(self, reply: OpenReply) -> bool:
        """Drop the exchange of the latest reply, merged into the next utterance; False when it is no longer the latest."""
        if not self.exchanges or self.exchanges[-1].user is not reply.user:
            return False
        else:
            self.exchanges.pop()
            self.last_reply = None
            self.last_said = self.exchanges[-1].text if self.exchanges else ""
            return True

    def truncate(
        self, turn: int | None, heard_ms: float, *, assistant_audio: bool
    ) -> bool:
        """The client heard heard_ms of the latest ended answer: its exchange keeps that much. A truncate for another turn, or one past the reply's audio, changes nothing."""
        reply = self.last_reply
        if (
            reply is None
            or (turn is not None and turn != reply.turn)
            or reply.kind != "answer"
            or not self.exchanges
            or self.exchanges[-1].user is not reply.user
        ):
            return False
        elif heard_ms >= reply.progress[1] and not reply.is_interrupted:
            # Heard whole: the exchange already keeps all of it.
            return False
        else:
            pass
        reply.heard_ms = (
            heard_ms if reply.heard_ms is None else min(reply.heard_ms, heard_ms)
        )
        reply.is_interrupted = True
        exchange = self.exchanges[-1]
        kept, said, audio = heard(
            reply, None, assistant_audio, retained_audio=exchange.audio
        )
        exchange.text, exchange.audio = kept, audio
        self.last_said = said
        return True

    def audio_samples(self) -> int:
        """The history's audio, the user's and the replies' kept as audio, at 16 kHz."""
        return sum(
            sum(
                part.size
                for part in (exchange.user, exchange.audio)
                if part is not None
            )
            for exchange in self.exchanges
        )

    def size_bytes(self) -> int:
        return 4 * self.audio_samples()
