# SPDX-License-Identifier: Apache-2.0
"""Segment speech, carry bilingual context and restore global cue times."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from sglang_omni.models.index_translate import IndexRequestError
from sglang_omni.models.index_translate.config import TranslationOptions
from sglang_omni.models.index_translate.cues import parse_cues
from sglang_omni.models.index_translate.media import audio_source, subtitle_clip
from sglang_omni.models.index_translate.package import echo_scale
from sglang_omni.models.index_translate.speech_detection import (
    SAMPLE_RATE,
    speech_detector,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler
from sglang_omni.scheduling.types import (
    SpecTokensDetailsDict,
    chunked_spec_tokens_details,
)

WINDOW_SECONDS = 60
HISTORY_WINDOWS = 5
TARGET_NAMES = {
    "en": "English",
    "ja": "Japanese",
    "es": "Spanish",
    "zh": "Chinese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ar": "Arabic",
}


def speech_windows(
    intervals: list[tuple[float, float]], duration: float
) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    for index, (start, end) in enumerate(intervals):
        next_start = intervals[index + 1][0] if index + 1 < len(intervals) else duration
        finish = min(end + 0.5, next_start, duration)
        if windows and finish - windows[-1][0] <= WINDOW_SECONDS:
            begin, _ = windows.pop()
        else:
            begin = max(windows[-1][1] if windows else 0.0, start - 0.3)
        while end - begin > WINDOW_SECONDS:
            windows.append((begin, begin + WINDOW_SECONDS))
            begin += WINDOW_SECONDS
        # Trailing silence alone must not create a new decoding window.
        windows.append((begin, min(begin + WINDOW_SECONDS, finish)))
    return windows


@dataclass
class SubtitleWindows:
    samples: torch.Tensor
    spans: list[tuple[float, float]]
    target_language: str = "en"
    context: list[str] = field(default_factory=list)
    glossary: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    weight_version: str | None = None
    spec_tokens_details: list[SpecTokensDetailsDict | None] = field(
        default_factory=list
    )

    @property
    def source_language(self) -> str:
        return "en" if self.target_language == "zh" else "zh"

    def current_clip(self) -> torch.Tensor:
        start, end = self.spans[len(self.history)]
        return self.samples[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)]

    def stop_regex(self) -> str:
        # A new cue past this window cannot add speech. Match the whole marker
        # so the subtitle parser never attaches a partial timestamp to the last line.
        start, end = self.spans[len(self.history)]
        seconds = "|".join(
            f"{s:02d}" for s in range(math.ceil(end - start), WINDOW_SECONDS)
        )
        # Echo writes elapsed seconds both as 01:00 and as 00:60.
        starts = r"(?:0[1-9]|[1-9]\d):\d\d|00:[6-9]\d"
        if seconds:
            starts += f"|00:(?:{seconds})"
        else:
            pass
        return rf"\[(?:{starts})\.\d\d-\d\d:\d\d\.\d\d\]"

    def render(self, text: str) -> list[str]:
        offset, limit = self.spans[len(self.history)]
        lines = []
        for start, end, content in parse_cues(text):
            start += offset
            end = min(end + offset, limit)
            if round(start * 100) < round(end * 100):
                lines.append(f"[{timestamp(start)}-{timestamp(end)}]\n{content}")
            else:
                continue
        return lines

    def append(self, text: str) -> None:
        cues = self.render(text)
        self.lines.extend(cues)
        self.history.append("\n".join(cue.partition("\n")[2] for cue in cues))


def subtitle_prompt(windows: SubtitleWindows) -> str:
    history = [*windows.context, *windows.history][-HISTORY_WINDOWS:]
    prompt = "<audio>\n"
    for heading, lines in (("Context", history), ("Glossary", windows.glossary)):
        body = "\n".join(line for line in lines if line)
        if body:
            prompt += f"[{heading}]\n{body}\n\n"
        else:
            pass
    return prompt + (
        "For each sentence, output three lines: the [MM:SS.CC-MM:SS.CC] timestamp, "
        f"the transcript, then the {TARGET_NAMES[windows.target_language]} translation."
    )


def timestamp(seconds: float) -> str:
    minutes, hundredths = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{hundredths / 100:05.2f}"


def create_windows(model_path: str) -> SimpleScheduler[StagePayload, StagePayload]:
    scale = echo_scale(Path(model_path) / "llm")
    targets = TARGET_NAMES if scale == "9B" else ("en", "es", "ja")
    detector = speech_detector()

    def segment(payload: StagePayload) -> StagePayload:
        # note (Codex): Silent recordings never reach the translation stage.
        options = TranslationOptions.from_params(payload.request.params)
        source = options.language or payload.request.params.get("language")
        target = options.target_language or ("zh" if source == "en" else "en")
        if target not in targets:
            raise IndexRequestError(f"Unsupported subtitle target language {target!r}")
        elif source and source != ("en" if target == "zh" else "zh"):
            raise IndexRequestError(
                "Subtitles translate Chinese speech, or English speech to Chinese"
            )
        else:
            pass
        samples = torch.from_numpy(
            subtitle_clip(audio_source(payload, allow_video=True))
        )
        spans = speech_windows(
            detector.spans(samples, min_silence_duration_ms=300),
            samples.numel() / SAMPLE_RATE,
        )
        payload.data = SubtitleWindows(
            samples,
            spans,
            target_language=target,
            context=options.context,
            glossary=options.glossary,
        )
        return payload

    # A long recording must not hold up the short ones behind it.
    return SimpleScheduler(segment, max_concurrency=4)


def next_window(request_id: str, output: StagePayload) -> str:
    windows = output.data
    assert isinstance(windows, SubtitleWindows)
    return "translate" if len(windows.history) < len(windows.spans) else "subtitles"


def stream_done_targets(request_id: str, output: StagePayload) -> list[str]:
    return ["subtitles"] if next_window(request_id, output) == "subtitles" else []


class TextOutputScheduler(StreamingSimpleScheduler):
    """Forward text from the translator while subsequent steps run."""

    def on_stream_chunk(
        self, request_id: str, item: StreamItem
    ) -> list[OutgoingMessage]:
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=item.data,
                metadata=item.metadata,
            )
        ]


def create_subtitles() -> TextOutputScheduler:
    def render(payload: StagePayload) -> StagePayload:
        windows = payload.data
        assert isinstance(windows, SubtitleWindows)
        payload.data = {
            "modality": "text",
            "text": "\n".join(windows.lines),
            "language": windows.source_language,
            "weight_version": windows.weight_version,
            "spec_tokens_details": chunked_spec_tokens_details(
                windows.spec_tokens_details
            ),
            "duration_s": windows.samples.numel() / SAMPLE_RATE,
            "finish_reason": windows.finish_reason,
            "usage": {
                "prompt_tokens": windows.prompt_tokens,
                "completion_tokens": windows.completion_tokens,
            },
        }
        return payload

    return TextOutputScheduler(render)
