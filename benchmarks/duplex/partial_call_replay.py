# SPDX-License-Identifier: Apache-2.0
"""Replay one recorded chat completion through the generator and the dialog at several partial_call_window_ms values, on a CPU.

record saves each streamed choice of a tool-calling completion with its arrival time as JSON lines; synthesize writes the same file from a text, with no chat service. replay feeds the file through OpenAIChatGenerator.reply and Dialog.handle at the recorded pace once per window and compares each with window 0: the call's arguments, the text sent to speech, its sentence spans and the dialog's history must match, and the report holds the chunk counts and how much later the text reached the synthesizer. Each window above 0 is also cancelled mid-reply to check that nothing is emitted afterwards. Output is JSON lines.
"""

import argparse
import asyncio
import json
import math
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from sglang_omni.models.streaming_cascade.base import (
    ChatMessage,
    sentences,
    text_chunk,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.dialog import Dialog, DialogConfig
from sglang_omni.models.streaming_cascade.generators import (
    ChatChoice,
    ChatDelta,
    FunctionDelta,
    OpenAIChatGenerator,
    OpenAIChatGeneratorConfig,
    ToolCallDelta,
    ToolFunction,
)
from sglang_omni.models.streaming_cascade.synthesizers import (
    OpenAISpeechSynthesizerConfig,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import TOOL_CALL
from sglang_omni.proto.tools import is_partial_call, tool_calls_of

SPEECH_TOOL = "tts_start"
SPEECH_TOOLS = [
    ToolFunction(
        name=SPEECH_TOOL,
        description="Say text aloud to the user, who hears nothing else you write.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
]
DEFAULT_MAX_SENTENCE_WORDS = int(
    OpenAISpeechSynthesizerConfig.model_fields["max_sentence_words"].default
)
CANCEL_SETTLE_SLACK_S = 0.05


@dataclass(kw_only=True)
class TimedChoice:
    at_ms: float
    choice: ChatChoice


@dataclass(kw_only=True)
class Replay:
    """What one pass emitted: the generator's partial pieces of the call's arguments and the dialog's partial pieces of the speech text, each with its emission time, and the complete call."""

    argument_pieces: list[tuple[float, str]]
    text_pieces: list[tuple[float, str]]
    complete_arguments: list[str]
    was_cancelled: bool
    emitted_after_cancel: bool
    history: list[str]


def read_choices(path: Path) -> list[TimedChoice]:
    return [
        TimedChoice(
            at_ms=float(line["at_ms"]),
            choice=ChatChoice.model_validate(line["choice"]),
        )
        for line in map(json.loads, path.read_text().splitlines())
    ]


def write_choices(path: Path, choices: list[TimedChoice]) -> None:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "at_ms": round(timed.at_ms, 3),
                    "choice": timed.choice.model_dump(exclude_none=True),
                },
                ensure_ascii=False,
            )
            + "\n"
            for timed in choices
        )
    )


async def record(
    base_url: str, model: str, api_key_env: str, question: str, max_tokens: int
) -> list[TimedChoice]:
    generator = OpenAIChatGenerator(
        OpenAIChatGeneratorConfig(
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            max_tokens=max_tokens,
            tools=SPEECH_TOOLS,
        )
    )
    choices: list[TimedChoice] = []
    start = time.perf_counter()
    try:
        async for choice in generator.complete(
            [ChatMessage(role="user", content=question)], "required"
        ):
            choices.append(
                TimedChoice(at_ms=(time.perf_counter() - start) * 1000, choice=choice)
            )
    finally:
        await generator.close()
    return choices


def synthesize(text: str, piece_chars: int, gap_ms: float) -> list[TimedChoice]:
    """The choices a service would stream for a call that says text: the arguments cut every piece_chars characters, one piece every gap_ms."""
    arguments = json.dumps({"text": text}, ensure_ascii=False)
    pieces = [
        arguments[offset : offset + piece_chars]
        for offset in range(0, len(arguments), piece_chars)
    ]
    return [
        TimedChoice(
            at_ms=index * gap_ms,
            choice=ChatChoice(
                delta=ChatDelta(
                    tool_calls=[
                        ToolCallDelta(
                            index=0,
                            id="call_replay" if index == 0 else None,
                            function=FunctionDelta(
                                name=SPEECH_TOOL if index == 0 else None,
                                arguments=piece,
                            ),
                        )
                    ]
                ),
                finish_reason="tool_calls" if index == len(pieces) - 1 else None,
            ),
        )
        for index, piece in enumerate(pieces)
    ]


async def replay(
    choices: list[TimedChoice], window_ms: float, cancel_at_ms: float | None = None
) -> Replay:
    """Run the recorded completion through a generator with this window and a dialog that speaks through the tool; with cancel_at_ms the reply is cancelled then, as an interrupt does."""
    generator = OpenAIChatGenerator(
        OpenAIChatGeneratorConfig(
            base_url="http://127.0.0.1:1/v1",
            model="replay",
            tools=SPEECH_TOOLS,
            partial_call_window_ms=window_ms,
        )
    )
    dialog = Dialog(DialogConfig(speech_tool=SPEECH_TOOL))
    result = Replay(
        argument_pieces=[],
        text_pieces=[],
        complete_arguments=[],
        was_cancelled=False,
        emitted_after_cancel=False,
        history=[],
    )
    start_at_s = 0.0
    is_cancelled = False

    def elapsed_ms() -> float:
        return (time.perf_counter() - start_at_s) * 1000

    def take_dialog_output(chunk: TimedChunk) -> None:
        if chunk.format == TOOL_CALL and is_partial_call(chunk):
            result.text_pieces.append(
                (elapsed_ms(), tool_calls_of(chunk)[0].arguments["text"])
            )
        else:
            pass

    def take_generator_output(chunk: TimedChunk) -> None:
        if is_cancelled:
            result.emitted_after_cancel = True
        else:
            pass
        if chunk.format == TOOL_CALL and is_partial_call(chunk):
            result.argument_pieces.append(
                (elapsed_ms(), tool_calls_of(chunk)[0].arguments)
            )
        elif chunk.format == TOOL_CALL:
            result.complete_arguments.append(
                json.dumps(tool_calls_of(chunk)[0].arguments, sort_keys=True)
            )
        else:
            pass
        dialog.handle(chunk)

    async def complete(
        messages: list[ChatMessage], tool_choice: str | None
    ) -> AsyncIterator[ChatChoice]:
        for timed in choices:
            await asyncio.sleep(max(0.0, timed.at_ms / 1000 - elapsed_ms() / 1000))
            yield timed.choice

    generator.complete = complete
    dialog.emit = take_dialog_output
    dialog.handle(transcript_chunk("question", True))
    dialog.respond_to_waiting()
    start_at_s = time.perf_counter()
    reply = asyncio.ensure_future(
        generator.reply(dialog.messages, dialog.reply_turn, None, take_generator_output)
    )
    if cancel_at_ms is None:
        await reply
    else:
        await asyncio.sleep(cancel_at_ms / 1000)
        if not reply.done():
            result.was_cancelled = True
            is_cancelled = True
            reply.cancel()
        else:
            pass
        await asyncio.wait({reply})
        # Long enough for a timer the cancelled reply left behind to fire.
        await asyncio.sleep(window_ms / 1000 + CANCEL_SETTLE_SLACK_S)
    await generator.close()
    result.history = [message.model_dump_json() for message in dialog.messages]
    return result


async def spans_of(
    text_pieces: list[tuple[float, str]], max_sentence_words: int
) -> list[str]:
    """The sentence spans the synthesizer cuts these pieces into, which depend on where the pieces end."""

    async def chunks() -> AsyncIterator[TimedChunk]:
        for _, piece in text_pieces:
            yield text_chunk(piece, 1)

    return [span async for span, _ in sentences(chunks(), max_sentence_words)]


def arrival_ms(text_pieces: list[tuple[float, str]]) -> list[float]:
    """When each character of the speech text reached the synthesizer."""
    return [at_ms for at_ms, piece in text_pieces for _ in piece]


async def compare(
    choices: list[TimedChoice], windows_ms: list[float], max_sentence_words: int
) -> bool:
    baseline = await replay(choices, 0)
    baseline_spans = await spans_of(baseline.text_pieces, max_sentence_words)
    baseline_arrival_ms = arrival_ms(baseline.text_pieces)
    is_all_equal = True
    for window_ms in windows_ms:
        result = baseline if window_ms == 0 else await replay(choices, window_ms)
        spans = await spans_of(result.text_pieces, max_sentence_words)
        delays_ms = sorted(
            later - earlier
            for later, earlier in zip(
                arrival_ms(result.text_pieces), baseline_arrival_ms, strict=False
            )
        )
        report = {
            "window_ms": window_ms,
            "generator_partial_chunks": len(result.argument_pieces),
            "dialog_partial_chunks": len(result.text_pieces),
            "generator_chunk_chars_max": max(
                (len(piece) for _, piece in result.argument_pieces), default=0
            ),
            "first_text_at_ms": (
                round(result.text_pieces[0][0], 1) if result.text_pieces else None
            ),
            "text_delay_ms_p50": (
                round(delays_ms[max(0, math.ceil(0.5 * len(delays_ms)) - 1)], 1)
                if delays_ms
                else None
            ),
            "text_delay_ms_max": round(delays_ms[-1], 1) if delays_ms else None,
            "is_arguments_equal": "".join(piece for _, piece in result.argument_pieces)
            == "".join(piece for _, piece in baseline.argument_pieces),
            "is_complete_call_equal": result.complete_arguments
            == baseline.complete_arguments,
            "is_text_equal": "".join(piece for _, piece in result.text_pieces)
            == "".join(piece for _, piece in baseline.text_pieces),
            "is_history_equal": result.history == baseline.history,
            "is_spans_equal": spans == baseline_spans,
            "span_count": len(spans),
        }
        if window_ms > 0 and choices:
            duration_ms = choices[-1].at_ms
            cancel_at_ms = (
                min(choices[len(choices) // 2].at_ms + window_ms / 2, duration_ms / 2)
                if duration_ms > 0
                else 0.0
            )
            cancelled = await replay(choices, window_ms, cancel_at_ms)
            report["is_silent_after_cancel"] = (
                (
                    not cancelled.emitted_after_cancel
                    and not cancelled.complete_arguments
                )
                if cancelled.was_cancelled
                else None
            )
        else:
            pass
        is_all_equal = is_all_equal and all(
            value is not False
            for name, value in report.items()
            if name.startswith("is_")
        )
        if not report["is_spans_equal"]:
            report["baseline_spans"] = baseline_spans
            report["spans"] = spans
        else:
            pass
        print(json.dumps(report, ensure_ascii=False), flush=True)
    return is_all_equal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record_parser = commands.add_parser(
        "record", help="Save one streamed tool-calling completion of a chat service."
    )
    record_parser.add_argument(
        "--base-url", required=True, help="Such as http://127.0.0.1:8003/v1"
    )
    record_parser.add_argument("--model", required=True)
    record_parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    record_parser.add_argument("--question", required=True)
    record_parser.add_argument("--max-tokens", type=int, default=512)
    record_parser.add_argument("--output", type=Path, required=True)
    synthesize_parser = commands.add_parser(
        "synthesize", help="Write the same file from a text, with no chat service."
    )
    synthesize_parser.add_argument("--text", required=True)
    synthesize_parser.add_argument("--piece-chars", type=int, default=4)
    synthesize_parser.add_argument("--gap-ms", type=float, default=15)
    synthesize_parser.add_argument("--output", type=Path, required=True)
    replay_parser = commands.add_parser(
        "replay", help="Compare the windows on a recorded completion."
    )
    replay_parser.add_argument("--input", type=Path, required=True)
    replay_parser.add_argument(
        "--windows-ms", type=float, nargs="+", default=[0, 10, 20, 40]
    )
    replay_parser.add_argument(
        "--max-sentence-words", type=int, default=DEFAULT_MAX_SENTENCE_WORDS
    )
    arguments = parser.parse_args()
    if arguments.command == "record":
        choices = asyncio.run(
            record(
                arguments.base_url,
                arguments.model,
                arguments.api_key_env,
                arguments.question,
                arguments.max_tokens,
            )
        )
        write_choices(arguments.output, choices)
        duration_ms = choices[-1].at_ms if choices else 0.0
        print(f"{len(choices)} choices over {duration_ms:.0f} ms", flush=True)
    elif arguments.command == "synthesize":
        write_choices(
            arguments.output,
            synthesize(arguments.text, arguments.piece_chars, arguments.gap_ms),
        )
    else:
        is_all_equal = asyncio.run(
            compare(
                read_choices(arguments.input),
                arguments.windows_ms,
                arguments.max_sentence_words,
            )
        )
        if not is_all_equal:
            sys.exit(1)
        else:
            pass


if __name__ == "__main__":
    main()
