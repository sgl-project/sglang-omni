# SPDX-License-Identifier: Apache-2.0
"""The chat service's qwen3_coder parser: the calls of SGLang's detector, with a string argument released as it is written."""

import json
import pickle
import random
import runpy
import sys
from types import SimpleNamespace

import pytest
import sglang.srt.entrypoints as sglang_entrypoints
from sglang.srt.entrypoints.openai import serving_inkling
from sglang.srt.entrypoints.openai.chat_encoding_adapters import OPENAI_CHAT_WIRE
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Function, Tool
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector

import sglang_omni.models.streaming_cascade.chat_kv_budget as chat_kv_budget
from sglang_omni.models.streaming_cascade.chat_service import (
    StreamingQwen3CoderDetector,
    main,
)

TOOLS = [
    Tool(
        type="function",
        function=Function(
            name="tts_start",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["speak", "silent"]},
                    "text": {"type": "string"},
                    "speed": {"type": "number"},
                    "count": {"type": "integer"},
                    "loud": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "style": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {"mood": {"type": "string"}},
                            },
                        ]
                    },
                },
            },
        ),
    ),
    Tool(
        type="function",
        function=Function(
            name="silent", parameters={"type": "object", "properties": {}}
        ),
    ),
]


def call(name: str, parameters: list[tuple[str, str]]) -> str:
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


SPEECH = "Practice out loud. Record yourself. Slow down and pause."
COMPLETIONS = [
    call("tts_start", [("text", SPEECH)]),
    call("tts_start", [("action", "speak"), ("text", 'Two lines.\nA "quote", a \\.')]),
    call("tts_start", [("text", "a < b, </ c, <parameter and </param are no tags.")]),
    call("tts_start", [("text", "null")]),
    call("tts_start", [("text", "Null pointers are bad.")]),
    call("tts_start", [("text", "nul")]),
    call("tts_start", [("text", "ends with a newline\n")]),
    call("tts_start", [("text", "\nstarts with a newline")]),
    call("tts_start", [("text", "")]),
    call("tts_start", [("text", "你好，今天天气不错。😀 Tab\there.")]),
    call(
        "tts_start",
        [
            ("speed", "1.5"),
            ("text", "After a number."),
            ("count", "3"),
            ("loud", "true"),
            ("tags", '["a", "b"]'),
        ],
    ),
    call("tts_start", [("style", '{"mood": "calm"}'), ("text", "After a union.")]),
    call("tts_start", [("text", "first"), ("unknown", "not in the schema")]),
    call("get_weather", [("city", "a tool that was not offered")]),
    call("silent", []),
    "Some reasoning first.\n\n" + call("tts_start", [("text", "Then the call.")]),
    call("tts_start", [("text", "one")]) + "\n" + call("tts_start", [("text", "two")]),
    # Values the model ended without their closing tag.
    "<tool_call>\n<function=tts_start>\n<parameter=text>\nno closing tag\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=tts_start>\n<parameter=text>\nended by the function\n</function>\n</tool_call>",
    "No call at all, just text with a < sign.",
]


def parse(detector_cls: type, text: str, cuts: list[int]):
    """Feed the text in the pieces the cuts give; the reply text, each call as [name, arguments], and the number of argument fragments."""
    detector = detector_cls()
    reply = ""
    calls: dict[int, list] = {}
    fragment_count = 0
    for start, end in zip([0, *cuts], [*cuts, len(text)]):
        result = detector.parse_streaming_increment(text[start:end], TOOLS)
        reply += result.normal_text or ""
        for item in result.calls or []:
            entry = calls.setdefault(item.tool_index, [None, ""])
            if item.name:
                entry[0] = item.name
            else:
                pass
            if item.parameters:
                entry[1] += item.parameters
                fragment_count += 1
            else:
                pass
    return reply, calls, fragment_count


@pytest.mark.parametrize("completion", COMPLETIONS)
def test_any_pieces_give_the_calls_of_the_sglang_detector(completion: str):
    generator = random.Random(0)
    expected_reply, expected_calls, _ = parse(Qwen3CoderDetector, completion, [])
    positions = range(1, len(completion))
    chunkings = [[], list(positions)] + [
        sorted(
            generator.sample(positions, min(len(positions), generator.randint(1, 12)))
        )
        for _ in range(100)
    ]
    for cuts in chunkings:
        reply, calls, _ = parse(StreamingQwen3CoderDetector, completion, cuts)
        assert reply == expected_reply
        assert set(calls) == set(expected_calls)
        for index, (name, arguments) in calls.items():
            assert name == expected_calls[index][0]
            assert json.loads(arguments) == json.loads(expected_calls[index][1])


def test_a_string_argument_is_released_before_its_closing_tag():
    completion = COMPLETIONS[0]
    detector = StreamingQwen3CoderDetector()
    arguments = ""
    for size, char in enumerate(completion, start=1):
        for item in detector.parse_streaming_increment(char, TOOLS).calls or []:
            arguments += item.parameters or ""
        if "Practice out loud." in arguments:
            break
        else:
            pass
    assert size < completion.index("Record yourself.") + len("Record yourself.")
    # SGLang's detector sends the brace, the whole value and the closing brace.
    cuts = list(range(1, len(completion)))
    assert parse(Qwen3CoderDetector, completion, cuts)[2] == 3
    assert parse(StreamingQwen3CoderDetector, completion, cuts)[2] > 10


def test_a_call_the_token_budget_cut_keeps_the_text_written_so_far():
    cut = "<tool_call>\n<function=tts_start>\n<parameter=text>\nThis one never en"
    _, calls, _ = parse(StreamingQwen3CoderDetector, cut, list(range(1, len(cut))))
    assert calls == {0: ["tts_start", '{"text": "This one never en']}


def test_the_parser_name_stays_qwen3_coder():
    assert "qwen3_coder" in FunctionCallParser.ToolCallParserEnum
    assert issubclass(StreamingQwen3CoderDetector, Qwen3CoderDetector)


OPENING = "<tool_call>\n<function=tts_start>\n<parameter=text>\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("final_message", "is_continued", "completion", "reply", "calls"),
    [
        (
            OPENING,
            True,
            ["Hello", " world.", "\n</parameter>\n</function>\n</tool_call>"],
            "",
            [("tts_start", {"text": "Hello world."})],
        ),
        (call("tts_start", [("text", "Hi.")]), True, [" More."], " More.", []),
        (OPENING, False, ["Hi."], "Hi.", []),
    ],
)
async def test_a_completion_continues_the_call_its_assistant_message_left_open(
    monkeypatch: pytest.MonkeyPatch,
    final_message: str,
    is_continued: bool,
    completion: list[str],
    reply: str,
    calls: list[tuple[str, dict[str, str]]],
):
    """SGLang streamed a completion that continued an assistant message ending in a call's opening as text, the call's closing tags included, so the dialog would have spoken them."""
    # main patches SGLang and then serves; the patches are undone after the test, and nothing is served.
    monkeypatch.setitem(
        FunctionCallParser.ToolCallParserEnum, "qwen3_coder", Qwen3CoderDetector
    )
    monkeypatch.setattr(
        OpenAIServingChat,
        "_process_tool_call_stream",
        OpenAIServingChat._process_tool_call_stream,  # noqa: leading-underscore
    )
    monkeypatch.setattr(
        serving_inkling, "InklingOutputParser", serving_inkling.InklingOutputParser
    )
    monkeypatch.setattr(
        serving_inkling,
        "InklingChatEncodingAdapter",
        serving_inkling.InklingChatEncodingAdapter,
    )
    monkeypatch.setattr(
        runpy, "run_module", lambda module_name, run_name, alter_sys: None
    )
    main()
    serving_chat = OpenAIServingChat.__new__(OpenAIServingChat)
    serving_chat.tool_call_parser = "qwen3_coder"
    serving_chat.tokenizer_manager = SimpleNamespace(tokenizer=None)
    request = ChatCompletionRequest(
        model="m",
        messages=[
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": final_message},
        ],
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
        continue_final_message=is_continued,
    )
    parser_dict = {}
    streamed_reply = ""
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    for position, piece in enumerate(completion, start=1):
        events = serving_chat._process_tool_call_stream(  # noqa: leading-underscore
            0,
            piece,
            parser_dict,
            {"meta_info": {"id": "chatcmpl-test"}},
            request,
            {},
            created=0,
            flush=position == len(completion),
            wire=OPENAI_CHAT_WIRE,
            finish_reason=(
                {"type": "stop", "matched": None}
                if position == len(completion)
                else None
            ),
            stop_token_ids=None,
        )
        async for event in events:
            delta = json.loads(event.removeprefix("data: "))["choices"][0]["delta"]
            streamed_reply += delta.get("content") or ""
            for tool_call in delta.get("tool_calls") or []:
                index = tool_call["index"]
                names[index] = tool_call["function"]["name"] or names.get(index, "")
                arguments[index] = arguments.get(index, "") + (
                    tool_call["function"]["arguments"] or ""
                )
    assert streamed_reply == reply
    assert [
        (names[index], json.loads(arguments[index])) for index in sorted(names)
    ] == calls


GIB_BYTES = 1 << 30
TOTAL_GPU_BYTES = 140 * GIB_BYTES


def make_kv_configurator(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available_gpu_memory_gib: float,
    process_memory_bytes: int | None,
    total_memory_bytes: int | None = TOTAL_GPU_BYTES,
    mambaish_config: object = None,
    nvml_error: Exception | None = None,
) -> SimpleNamespace:
    configurator = SimpleNamespace(
        device="cuda",
        gpu_id=0,
        model_config=SimpleNamespace(is_multimodal=False),
        mambaish_config=mambaish_config,
        _dflash_draft_kv_ring_bytes=lambda: 0,  # noqa: leading-underscore
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "get_parallel",
        lambda: SimpleNamespace(
            launch_world_size=1, world_group=SimpleNamespace(cpu_group=None)
        ),
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "get_mm",
        lambda: SimpleNamespace(mm_feature_transport="default"),
    )
    monkeypatch.setattr(
        chat_kv_budget.kv_cache_configurator,
        "get_available_gpu_memory",
        lambda device, gpu_id, distributed, cpu_group: available_gpu_memory_gib,
    )
    monkeypatch.setattr(
        chat_kv_budget.kv_cache_configurator,
        "mm_runtime_reservation_gb",
        lambda **kwargs: 0.0,
    )

    def read_process_memory(gpu_id: int) -> int | None:
        if nvml_error is not None:
            raise nvml_error
        else:
            return process_memory_bytes

    monkeypatch.setattr(
        chat_kv_budget,
        "get_process_gpu_memory_bytes",
        read_process_memory,
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=total_memory_bytes),
    )
    return configurator


def test_extract_total_gpu_memory_fraction_arg_parses_and_validates() -> None:
    filtered, fraction = chat_kv_budget.extract_total_gpu_memory_fraction_arg(
        ["--port", "8000", "--total-gpu-memory-fraction", "0.30"]
    )

    assert fraction == 0.30, "flag parses float fraction"
    assert filtered == [
        "--port",
        "8000",
        "--mem-fraction-static",
        "0.3",
    ], "flag rewrites to --mem-fraction-static for SGLang metadata and fallback"

    passthrough, none_fraction = chat_kv_budget.extract_total_gpu_memory_fraction_arg(
        ["--port", "8000", "--mem-fraction-static", "0.70"]
    )

    assert none_fraction is None, "omitted flag keeps upstream mode"
    assert passthrough == ["--port", "8000", "--mem-fraction-static", "0.70"]

    with pytest.raises(ValueError, match="Cannot pass both"):
        chat_kv_budget.extract_total_gpu_memory_fraction_arg(
            ["--total-gpu-memory-fraction", "0.30", "--mem-fraction-static", "0.30"]
        )
    with pytest.raises(ValueError, match="must be in"):
        chat_kv_budget.extract_total_gpu_memory_fraction_arg(
            ["--total-gpu-memory-fraction=1.0"]
        )
    with pytest.raises(ValueError, match="must be in"):
        chat_kv_budget.extract_total_gpu_memory_fraction_arg(
            ["--total-gpu-memory-fraction=1.5"]
        )


def test_total_gpu_fraction_profiling_ignores_neighbors_before_and_during_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fraction = 0.30
    process_gib = 8
    pre_load_after_early_neighbors_gib = 126.5
    available_after_more_neighbors_gib = 110.0
    expected_bytes = int((140.0 * fraction - process_gib) * GIB_BYTES)
    configurator = make_kv_configurator(
        monkeypatch,
        available_gpu_memory_gib=available_after_more_neighbors_gib,
        process_memory_bytes=process_gib * GIB_BYTES,
    )

    actual_bytes = chat_kv_budget.profile_available_bytes_total_gpu_fraction(
        configurator,
        pre_model_load_memory=pre_load_after_early_neighbors_gib,
        total_gpu_memory_fraction=fraction,
    )

    assert (
        actual_bytes == expected_bytes
    ), "neighbors allocating before or during model load do not shrink KV budget"


def test_total_gpu_fraction_profiling_clamps_to_physical_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tight_available_gib = 10.0
    reserve_gib = tight_available_gib * chat_kv_budget.MAX_PHYSICAL_CAP_RESERVE_FRACTION
    expected_capped_bytes = int((tight_available_gib - reserve_gib) * GIB_BYTES)
    capped_configurator = make_kv_configurator(
        monkeypatch,
        available_gpu_memory_gib=tight_available_gib,
        process_memory_bytes=8 * GIB_BYTES,
    )

    capped_bytes = chat_kv_budget.profile_available_bytes_total_gpu_fraction(
        capped_configurator,
        pre_model_load_memory=140.0,
        total_gpu_memory_fraction=0.55,
    )

    assert (
        capped_bytes == expected_capped_bytes
    ), "oversubscribed GPUs clamp KV to physical free memory minus reserve"


@pytest.mark.parametrize(
    ("mambaish_config", "process_memory_bytes", "nvml_error"),
    [
        (None, None, None),
        (None, 8 * GIB_BYTES, RuntimeError("nvml query error")),
        (SimpleNamespace(state_size=16), 8 * GIB_BYTES, None),
    ],
)
def test_total_gpu_fraction_profiling_falls_back_on_unsupported_or_nvml_failure(
    monkeypatch: pytest.MonkeyPatch,
    mambaish_config: object,
    process_memory_bytes: int | None,
    nvml_error: Exception | None,
) -> None:
    pre_load_gib = 99.0
    fallback_calls: list[float] = []
    configurator = make_kv_configurator(
        monkeypatch,
        available_gpu_memory_gib=80.0,
        process_memory_bytes=process_memory_bytes,
        mambaish_config=mambaish_config,
        nvml_error=nvml_error,
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "SGLANG_PROFILE_AVAILABLE_BYTES",
        lambda cfg, pre: (fallback_calls.append(pre), 12345)[1],
    )

    actual_bytes = chat_kv_budget.profile_available_bytes_total_gpu_fraction(
        configurator,
        pre_model_load_memory=pre_load_gib,
        total_gpu_memory_fraction=0.30,
    )

    assert actual_bytes == 12345, "unsupported models or NVML failures use upstream"
    assert fallback_calls == [pre_load_gib], "upstream fallback receives pre_load"


def test_total_gpu_fraction_profiling_raises_when_weights_exceed_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configurator = make_kv_configurator(
        monkeypatch,
        available_gpu_memory_gib=65.0,
        process_memory_bytes=45 * GIB_BYTES,
    )

    with pytest.raises(ValueError, match="no GPU memory for the KV cache"):
        chat_kv_budget.profile_available_bytes_total_gpu_fraction(
            configurator,
            pre_model_load_memory=100.0,
            total_gpu_memory_fraction=0.30,
        )


def test_total_gpu_fraction_profiling_synchronizes_nvml_errors_across_tp_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_values: list[int] = []
    fallback_calls: list[float] = []
    configurator = make_kv_configurator(
        monkeypatch,
        available_gpu_memory_gib=80.0,
        process_memory_bytes=None,
        nvml_error=RuntimeError("rank 0 nvml lookup error"),
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "min_across_launch_ranks",
        lambda value: (seen_values.append(value), 0)[1],
    )
    monkeypatch.setattr(
        chat_kv_budget,
        "SGLANG_PROFILE_AVAILABLE_BYTES",
        lambda cfg, pre: (fallback_calls.append(pre), 6789)[1],
    )

    actual_bytes = chat_kv_budget.profile_available_bytes_total_gpu_fraction(
        configurator,
        pre_model_load_memory=100.0,
        total_gpu_memory_fraction=0.30,
    )

    assert seen_values == [0], "local NVML exception participates in collective min"
    assert actual_bytes == 6789, "all TP ranks fall back together on NVML error"
    assert fallback_calls == [100.0], "fallback receives pre_model_load_memory"


def test_chat_service_main_wires_total_gpu_fraction_only_when_flag_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_launch(
        server_args: object,
        init_tokenizer_manager_func: object = None,
        run_scheduler_process_func: object = None,
        run_detokenizer_process_func: object = None,
        execute_warmup_func: object = None,
        launch_callback: object = None,
    ) -> None:
        captured["server_args"] = server_args
        captured["func"] = run_scheduler_process_func

    fake_http_server = SimpleNamespace(
        launch_server=fake_launch,
        init_tokenizer_manager=lambda *args, **kwargs: None,
        run_detokenizer_process=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.entrypoints.http_server", fake_http_server
    )
    monkeypatch.setattr(
        sglang_entrypoints, "http_server", fake_http_server, raising=False
    )
    monkeypatch.setattr(
        serving_inkling, "InklingOutputParser", serving_inkling.InklingOutputParser
    )
    monkeypatch.setattr(
        serving_inkling,
        "InklingChatEncodingAdapter",
        serving_inkling.InklingChatEncodingAdapter,
    )
    monkeypatch.setitem(
        FunctionCallParser.ToolCallParserEnum, "qwen3_coder", Qwen3CoderDetector
    )
    monkeypatch.setattr(
        OpenAIServingChat,
        "_process_tool_call_stream",
        OpenAIServingChat._process_tool_call_stream,  # noqa: leading-underscore
    )
    monkeypatch.setattr(
        runpy, "run_module", lambda module_name, run_name, alter_sys: None
    )

    monkeypatch.setattr(sys, "argv", ["chat_service", "--mem-fraction-static", "0.70"])
    main()

    assert (
        fake_http_server.launch_server is fake_launch
    ), "omitting --total-gpu-memory-fraction leaves upstream launch_server untouched"

    monkeypatch.setattr(
        sys, "argv", ["chat_service", "--total-gpu-memory-fraction", "0.30"]
    )
    main()
    fake_http_server.launch_server("args")
    unpickled = pickle.loads(pickle.dumps(captured["func"]))

    assert sys.argv == [
        "chat_service",
        "--mem-fraction-static",
        "0.3",
    ], "CLI rewrites total-gpu flag to --mem-fraction-static before runpy"
    assert captured["server_args"] == "args", "patched launcher forwards server_args"
    assert (
        unpickled.func
        is chat_kv_budget.run_scheduler_process_with_total_gpu_memory_fraction
    ), "partial wrapper pickles cleanly by non-__main__ module path"
    assert unpickled.keywords == {
        "total_gpu_memory_fraction": 0.30
    }, "pickled scheduler wrapper preserves requested total GPU fraction"
