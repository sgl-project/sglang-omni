# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Qwen4 control-token stream parser and message builders."""

from __future__ import annotations

import json
import re

from sglang_omni.agent.adapters.qwen4_tool_stream import (
    Qwen4StreamParser,
    StreamTokenIds,
    ToolParseResult,
    build_qwen4_messages,
    normalize_chat_tools,
)
from sglang_omni.agent.session import ItemKind, ItemRecord, SessionState
from sglang_omni.agent.tool_parser import TextSegment, ToolCallSegment

IDS = StreamTokenIds(
    think_open=1001,
    think_close=1002,
    tool_open=1003,
    tool_close=1004,
    im_end=1005,
    endoftext=1006,
)

TOOL_RE = re.compile(
    r"<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n"
    r"(?P<body>.*?)</function>\r?\n</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n" r"(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def char_decoder(mapping: dict[int, str], ids) -> str:
    return "".join(mapping.get(int(t), "") for t in ids)


def make_stub_parser(mapping: dict[int, str]):
    def parse(ids) -> list[ToolParseResult]:
        inner = char_decoder(mapping, ids)
        raw = "<tool_call>" + inner + "</tool_call>"
        m = TOOL_RE.fullmatch(raw)
        if m is None:
            raise ValueError("invalid tool markup")
        args: dict[str, object] = {}
        for p in PARAM_RE.finditer(m.group("body")):
            val = p.group("value")
            try:
                args[p.group("key")] = json.loads(val)
            except ValueError:
                args[p.group("key")] = val
        return [ToolParseResult(name=m.group("name"), arguments=args)]

    return parse


def encode_chars(text: str, start_id: int = 100) -> tuple[list[int], dict[int, str]]:
    ids: list[int] = []
    mapping: dict[int, str] = {}
    for idx, ch in enumerate(text):
        tid = start_id + idx
        ids.append(tid)
        mapping[tid] = ch
    return ids, mapping


def test_thinking_skipped_and_tool_call_parsed():
    think_ids, map_a = encode_chars("Should I click index 3?", start_id=100)
    body_xml = "\n<function=click>\n<parameter=index>\n3\n</parameter>\n</function>\n"
    tool_ids, map_b = encode_chars(body_xml, start_id=500)
    mapping = {**map_a, **map_b}

    parser = Qwen4StreamParser(
        IDS, lambda ids: char_decoder(mapping, ids), make_stub_parser(mapping), "low"
    )
    seq = (
        think_ids
        + [IDS.think_close]
        + [IDS.tool_open]
        + tool_ids
        + [IDS.tool_close, IDS.im_end]
    )
    out = []
    for t in seq:
        out.extend(parser.feed(t))
    out.extend(parser.finish())

    texts = [s.text for s in out if isinstance(s, TextSegment)]
    tools = [s for s in out if isinstance(s, ToolCallSegment)]
    assert "".join(texts) == ""
    assert len(tools) == 1
    assert tools[0].name == "click"
    assert json.loads(tools[0].arguments_json) == {"index": 3}
    assert parser.reasoning_token_count == len(think_ids)
    assert parser.invalid_drafts == []
    assert parser.feed(IDS.tool_open) == []


def test_spoken_text_and_off_effort_emits_clean_text():
    say_ids, mapping = encode_chars("Done, opening Stickies now.", start_id=300)
    parser = Qwen4StreamParser(
        IDS, lambda ids: char_decoder(mapping, ids), make_stub_parser(mapping), "off"
    )
    out = []
    for t in [*say_ids, IDS.endoftext, IDS.tool_open]:
        out.extend(parser.feed(t))
    joined = "".join(s.text for s in out if isinstance(s, TextSegment))
    assert joined == "Done, opening Stickies now."
    assert parser.tool_calls_emitted == 0


def test_utf8_split_bytes_emit_no_replacement_char():
    text = "你好，世界"
    raw = text.encode("utf-8")
    byte_map = {b: chr(b) for b in set(raw)}
    # Custom byte decoder using bytes(...) not char codepoints:
    parser = Qwen4StreamParser(
        IDS,
        lambda ids: bytes(ids).decode("utf-8", errors="replace"),
        make_stub_parser(byte_map),
        "off",
    )
    out = []
    for b in raw:
        out.extend(parser.feed(b))
    out.extend(parser.finish())
    joined = "".join(s.text for s in out if isinstance(s, TextSegment))
    assert joined == text
    assert "\ufffd" not in joined


def test_unclosed_and_malformed_tool_dropped():
    bad_ids, mapping = encode_chars("\n<bad>\n", start_id=700)
    parser = Qwen4StreamParser(
        IDS, lambda ids: char_decoder(mapping, ids), make_stub_parser(mapping), "off"
    )
    out = []
    for t in [IDS.tool_open, *bad_ids, IDS.tool_close, IDS.im_end]:
        out.extend(parser.feed(t))
    assert out == []
    assert len(parser.invalid_drafts) == 1

    parser2 = Qwen4StreamParser(
        IDS, lambda ids: char_decoder(mapping, ids), make_stub_parser(mapping), "off"
    )
    for t in [IDS.tool_open, *bad_ids]:
        parser2.feed(t)
    assert parser2.finish() == []
    assert any("unclosed_tool_body" in d for d in parser2.invalid_drafts)


def test_normalize_chat_tools_and_build_messages():
    tools = normalize_chat_tools(
        [
            {
                "type": "function",
                "name": "observe",
                "description": "Observe AX tree",
                "parameters": {"type": "object", "properties": {}},
            }
        ]
    )
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "observe"

    state = SessionState(session_id="s1", instructions="You are CUA.")
    state.items.append(
        ItemRecord(
            item_id="u1", item_type=ItemKind.MESSAGE, role="user", text="Open app"
        )
    )
    state.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            tool_name="observe",
            call_id="call_1",
            arguments_json="{}",
        )
    )
    state.items.append(
        ItemRecord(
            item_id="fc2",
            item_type=ItemKind.FUNCTION_CALL,
            tool_name="click",
            call_id="call_2",
            arguments_json='{"index": 2}',
        )
    )
    state.items.append(
        ItemRecord(
            item_id="out2",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="call_2",
            text="clicked",
        )
    )
    state.items.append(
        ItemRecord(
            item_id="out1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="call_1",
            text="tree",
        )
    )
    msgs = build_qwen4_messages(state)
    assert msgs[0] == {"role": "system", "content": "You are CUA."}
    assert msgs[1] == {"role": "user", "content": "Open app"}
    assert msgs[2]["role"] == "assistant"
    assert len(msgs[2]["tool_calls"]) == 1
    assert msgs[2]["tool_calls"][0]["id"] == "call_1"
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == "call_1"
    assert msgs[3]["content"] == "tree"
    assert msgs[4]["role"] == "assistant" and len(msgs[4]["tool_calls"]) == 1
    assert msgs[5]["role"] == "tool" and msgs[5]["tool_call_id"] == "call_2"
    assert msgs[5]["content"] == "clicked"

    # Deleting out2 simulates fold/delete: message disappears from rebuilt history.
    state.delete_item("out2")
    msgs2 = build_qwen4_messages(state)
    tool_msgs = [m for m in msgs2 if m["role"] == "tool"]
    assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "call_1"


def test_interleaved_message_after_tool_output_rejoins_assistant_turn():
    state = SessionState(session_id="s2", instructions="Base rules.")
    state.items.append(
        ItemRecord(item_id="u1", item_type=ItemKind.MESSAGE, role="user", text="Go")
    )
    state.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            tool_name="observe",
            call_id="c1",
            arguments_json="{}",
        )
    )
    # Simulate fast client tool output arriving BEFORE complete_response records message:
    state.items.append(
        ItemRecord(
            item_id="o1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text="AX TREE",
        )
    )
    state.items.append(
        ItemRecord(
            item_id="m1",
            item_type=ItemKind.MESSAGE,
            role="assistant",
            text="Looking now.",
        )
    )
    msgs = build_qwen4_messages(state, system_addendum="EXTRA RULE")
    assert "EXTRA RULE" in str(msgs[0]["content"])
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "tool"], roles
    assert msgs[2]["content"] == "Looking now."
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "observe"
    assert msgs[3]["content"] == "AX TREE"


def test_validate_and_normalize_tool_calls():
    from sglang_omni.agent.adapters.qwen4_tool_stream import validate_parsed_tool_calls

    schemas = {
        "observe": {
            "type": "object",
            "properties": {"max_depth": {"type": "integer"}},
            "additionalProperties": False,
        },
        "element_action": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string"},
                "element_id": {"type": "integer"},
                "action": {"type": "string"},
            },
            "required": ["observation_id", "element_id", "action"],
            "additionalProperties": False,
        },
    }
    # Wrapper {"observe": {"max_depth": 3}} unwrapped; max_depth stripped for full tree
    valid, err = validate_parsed_tool_calls(
        [("observe", {"observe": {"max_depth": 3}})], schemas
    )
    assert err is None
    assert valid == [("observe", "{}")]

    # Alias element -> element_id
    valid2, err2 = validate_parsed_tool_calls(
        [("element_action", {"observation_id": "o1", "element": 4, "action": "press"})],
        schemas,
    )
    assert err2 is None
    assert '"element_id": 4' in valid2[0][1]

    # Extra properties are sanitized locally with zero retries.
    _ok_extra, err_extra = validate_parsed_tool_calls(
        [
            (
                "element_action",
                {
                    "observation_id": "o1",
                    "element_id": 4,
                    "action": "press",
                    "extra": 1,
                },
            )
        ],
        schemas,
    )
    assert err_extra is None

    # Real type error still surfaces exact parameter schema hint.
    _bad, err3 = validate_parsed_tool_calls(
        [
            (
                "element_action",
                {
                    "observation_id": "o1",
                    "element_id": "not_an_int",
                    "action": "press",
                },
            )
        ],
        schemas,
    )
    assert (
        err3 is not None
        and "failed validation" in err3
        and "Exact parameter schema" in err3
    )

    # Unknown tool -> error lists valid tool names
    _bad2, err4 = validate_parsed_tool_calls([("bogus_tool", {})], schemas)
    assert err4 is not None and "Unknown tool" in err4 and "observe" in err4


def test_tool_name_fuzzy_prefix_and_obs_id_autofill_and_feedback():
    from sglang_omni.agent.adapters.qwen4_tool_stream import build_retry_feedback as brf
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        extract_latest_observation_id,
        resolve_tool_name,
    )
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        validate_parsed_tool_calls as vtpc,
    )

    allowed = ["observe", "activate_app", "element_action", "finish_task"]
    assert resolve_tool_name("activate_app", allowed) == "activate_app"
    assert resolve_tool_name("activate_app_bnh3[]", allowed) == "activate_app"
    assert resolve_tool_name("activate_app_bench", allowed) == "activate_app"
    assert resolve_tool_name("OBSERVE", allowed) == "observe"

    schemas = {
        "element_action": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string"},
                "element_id": {"type": "integer"},
                "action": {"type": "string"},
            },
            "required": ["observation_id", "element_id", "action"],
            "additionalProperties": False,
        }
    }
    valid, err = vtpc(
        [("element_action", {"element_id": 3, "action": "press"})],
        schemas,
        default_observation_id="obs_real_99",
    )
    assert err is None
    assert '"observation_id": "obs_real_99"' in valid[0][1]

    st = SessionState(session_id="s_obs")
    st.items.append(
        ItemRecord(
            item_id="o1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text='{"observation_id":"obs_abc_123","screen_id":"s1"}\n# AX4 END',
        )
    )
    assert extract_latest_observation_id(st) == "obs_abc_123"

    fb = brf(
        'Tool element_action arguments {"element_id": 3} failed validation: missing required field observation_id',
        schemas,
    )
    assert "<function=element_action>\n<parameter=observation_id>" in fb
    assert "do not wrap" not in fb.lower()
    assert "omitted required parameter" in fb.lower()


def test_lenient_tool_parser_handles_missing_newlines():
    from sglang_omni.agent.adapters.qwen4_tool_stream import parse_tool_body_lenient

    r1 = parse_tool_body_lenient(
        "<function=observe></function>",
        "<tool_call><function=observe></function></tool_call>",
    )
    assert r1[0].name == "observe" and r1[0].arguments == {}

    r2 = parse_tool_body_lenient(
        "<function=element_action><parameter=observation_id>obs_1</parameter><parameter=element_id>7</parameter><parameter=action>press</parameter></function>",
        "",
    )
    assert r2[0].name == "element_action"
    assert r2[0].arguments == {
        "observation_id": "obs_1",
        "element_id": 7,
        "action": "press",
    }


def test_empty_string_named_arg_unwrapped_when_tool_has_no_required():
    from sglang_omni.agent.adapters.qwen4_tool_stream import validate_parsed_tool_calls

    schemas = {
        "observe": {
            "type": "object",
            "properties": {"max_depth": {"type": "integer"}},
            "additionalProperties": False,
        }
    }
    valid, err = validate_parsed_tool_calls([("observe", {"observe": ""})], schemas)
    assert err is None and valid == [("observe", "{}")]


def test_model_facing_tools_strip_obs_id_and_repair_click_element_id():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        build_model_facing_tools,
        repair_tool_call_by_args,
        validate_parsed_tool_calls,
    )

    raw = [
        {
            "type": "function",
            "name": "element_action",
            "description": "act",
            "parameters": {
                "type": "object",
                "properties": {
                    "observation_id": {"type": "string"},
                    "element_id": {"type": "integer"},
                    "action": {"type": "string"},
                },
                "required": ["observation_id", "element_id", "action"],
                "additionalProperties": False,
            },
        }
    ]
    mf = build_model_facing_tools(raw)
    props = mf[0]["function"]["parameters"]["properties"]
    req = mf[0]["function"]["parameters"]["required"]
    assert "observation_id" not in props and "observation_id" not in req
    assert "element_id" in props and "action" in req

    # Full server schema still validates once runtime fills observation_id
    full_schema = {"element_action": raw[0]["parameters"]}
    valid, err = validate_parsed_tool_calls(
        [("element_action", {"element_id": 5, "action": "press"})],
        full_schema,
        default_observation_id="obs_xyz_1",
    )
    assert err is None
    assert '"observation_id": "obs_xyz_1"' in valid[0][1]

    # click with element_id and no x/y -> repaired to element_action
    rn, ra = repair_tool_call_by_args("click", {"element_id": 7})
    assert rn == "element_action" and ra == {"element_id": 7, "action": "press"}
    # real pixel click with x/y untouched
    rn2, ra2 = repair_tool_call_by_args("click", {"screen_id": "s", "x": 10, "y": 20})
    assert rn2 == "click" and ra2["x"] == 10


def test_extended_tool_wrapper_unwrap_variants():
    from sglang_omni.agent.adapters.qwen4_tool_stream import validate_parsed_tool_calls

    schemas = {
        "observe": {"type": "object", "properties": {}, "additionalProperties": False},
        "element_action": {
            "type": "object",
            "properties": {
                "observation_id": {"type": "string"},
                "element_id": {"type": "integer"},
                "action": {"type": "string"},
            },
            "required": ["observation_id", "element_id", "action"],
            "additionalProperties": False,
        },
    }
    v1, e1 = validate_parsed_tool_calls([("observe", {"observe": "observe"})], schemas)
    assert e1 is None and v1 == [("observe", "{}")]

    v2, e2 = validate_parsed_tool_calls(
        [("element_action", {"parameters": {"element_id": 4, "action": "press"}})],
        schemas,
        default_observation_id="obs_42",
    )
    assert e2 is None and '"observation_id": "obs_42"' in v2[0][1]

    v3, e3 = validate_parsed_tool_calls(
        [
            (
                "element_action",
                {"element_action": '{"element_id": 9, "action": "press"}'},
            )
        ],
        schemas,
        default_observation_id="obs_43",
    )
    assert e3 is None and '"element_id": 9' in v3[0][1]


def test_normalize_tool_arguments_never_raises_on_str_or_none():
    from sglang_omni.agent.adapters.qwen4_tool_stream import normalize_tool_arguments

    schema = {"type": "object", "properties": {}}
    assert normalize_tool_arguments("observe", "{}", schema) == {}
    assert normalize_tool_arguments("observe", None, schema) == {}
    assert normalize_tool_arguments("observe", '{"max_depth": 2}', schema) == {}
    el_schema = {
        "type": "object",
        "properties": {"element_id": {"type": "integer"}},
    }
    assert normalize_tool_arguments(
        "element_action", '{"element_id": 2}', el_schema
    ) == {"element_id": 2}


def test_json_content_envelope_unwrap_and_obs_id_extraction():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        extract_latest_observation_id,
        unwrap_tool_output_text,
    )

    ax_text = (
        '# AX4 BEGIN {"ax4":2,"meta":{"observation_id":"2e4b540c00db46a8b764dd0971187710"}}\n'
        '- [6] AXTextArea = "Equipment Return"\n# AX4 END'
    )
    action_text = '{"ok": true, "observation_invalidated": true}'
    envelope = json.dumps(
        {
            "content": [
                {"type": "text", "text": action_text},
                {"type": "text", "text": ax_text},
            ],
            "isError": False,
        },
        ensure_ascii=False,
    )
    assert '"observation_id":"2e4b540c00db46a8b764dd0971187710"' not in envelope

    st = SessionState(session_id="s_env")
    st.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            tool_name="activate_app",
            call_id="c_act",
            arguments_json='{"bundle_id": "com.apple.Stickies"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="out1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c_act",
            text=envelope,
        )
    )
    assert extract_latest_observation_id(st) == "2e4b540c00db46a8b764dd0971187710"
    st.items.append(
        ItemRecord(
            item_id="fc2",
            item_type=ItemKind.FUNCTION_CALL,
            tool_name="element_action",
            call_id="c_el",
            arguments_json='{"element_id": 6, "action": "press", "observation_id": "2e4b540c00db46a8b764dd0971187710"}',
        )
    )
    msgs = build_qwen4_messages(st)
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    content = str(tool_msgs[0]["content"])
    assert '"observation_id":"auto"' in content
    assert action_text in content
    assert "2e4b540c00db46a8b764dd0971187710" not in content
    assert '\\"' not in content
    asst_calls = [m for m in msgs if m.get("tool_calls")]
    assert asst_calls, "expected assistant tool_calls message"
    for m in asst_calls:
        for tc in m["tool_calls"]:
            assert "2e4b540c00db46a8b764dd0971187710" not in json.dumps(tc)

    # Plain strings and non-content JSON are untouched.
    assert unwrap_tool_output_text("plain output") == "plain output"
    assert unwrap_tool_output_text('{"ok": true}') == '{"ok": true}'
    assert unwrap_tool_output_text("") == ""

    # Client fold replaces old item via delete + insert after call_item.
    folded_raw = (
        envelope.split("# AX4 BEGIN ")[0].rstrip() + "\n[earlier AX4 snapshot folded]"
    )
    st.items = [r for r in st.items if r.item_id != "out1"]
    st.items.insert(
        1,
        ItemRecord(
            item_id="out1f",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c_act",
            text=folded_raw,
        ),
    )
    newer_ax = (
        '# AX4 BEGIN {"observation_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}\n# AX4 END'
    )
    st.items.append(
        ItemRecord(
            item_id="out2",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c_obs2",
            text=newer_ax,
        )
    )
    assert extract_latest_observation_id(st) == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_obs_id_forced_fresh_override_and_bool_wrapper():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        normalize_tool_arguments,
        validate_parsed_tool_calls,
    )

    el_schema = {
        "type": "object",
        "properties": {
            "observation_id": {"type": "string"},
            "element_id": {"type": "integer"},
            "action": {"type": "string"},
        },
        "required": ["observation_id", "element_id", "action"],
        "additionalProperties": False,
    }
    valid, err = validate_parsed_tool_calls(
        [
            (
                "element_action",
                {
                    "element_id": 6,
                    "action": "set_value",
                    "observation_id": "stale_old_hex_000",
                },
            )
        ],
        {"element_action": el_schema},
        default_observation_id="fresh_hex_123",
    )
    assert err is None
    assert '"observation_id": "fresh_hex_123"' in valid[0][1]
    assert "stale_old_hex_000" not in valid[0][1]

    obs_schema = {
        "type": "object",
        "properties": {"max_depth": {"type": "integer"}},
        "required": [],
    }
    assert normalize_tool_arguments("observe", {"observe": True}, obs_schema) == {}
    assert normalize_tool_arguments("observe", {"observe": False}, obs_schema) == {}


def test_parser_monologue_cut_flag_default_and_finish():
    from sglang_omni.agent.adapters.qwen4_tool_stream import Qwen4StreamParser

    class Tok:
        im_start = 1
        im_end = 2
        endoftext = 3
        think_open = 4
        think_close = 5
        tool_open = 6
        tool_close = 7

    p = Qwen4StreamParser(Tok(), lambda ids: "x", lambda ids: [])
    assert p.monologue_cut is False


def test_chronological_tool_pairs_and_observe_schema_pruning():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        build_model_facing_tools,
        normalize_tool_arguments,
    )

    st = SessionState(session_id="s_chrono")
    st.items.append(
        ItemRecord(
            item_id="u1",
            item_type=ItemKind.MESSAGE,
            role="user",
            text="make a note",
        )
    )
    for i, (nm, arg, out) in enumerate(
        [
            ("activate_app", '{"bundle_id":"com.apple.Stickies"}', "ok1"),
            ("observe", "{}", "ax snapshot 1"),
            ("element_action", '{"element_id":6,"action":"press"}', "ok2"),
        ]
    ):
        st.items.append(
            ItemRecord(
                item_id=f"fc{i}",
                item_type=ItemKind.FUNCTION_CALL,
                tool_name=nm,
                call_id=f"c{i}",
                arguments_json=arg,
            )
        )
        st.items.append(
            ItemRecord(
                item_id=f"o{i}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=f"c{i}",
                text=out,
            )
        )
    msgs = build_qwen4_messages(st, system_addendum="SYS")
    roles = [m["role"] for m in msgs]
    # system, user, then strict (assistant, tool) * 3 pairs
    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "activate_app"
    assert msgs[3]["content"] == "ok1"
    assert msgs[4]["tool_calls"][0]["function"]["name"] == "observe"
    assert msgs[5]["content"] == "ax snapshot 1"
    assert msgs[6]["tool_calls"][0]["function"]["name"] == "element_action"
    assert msgs[7]["content"] == "ok2"

    obs_schema = {
        "type": "object",
        "properties": {
            "max_depth": {"type": "integer"},
            "filters": {"type": "array"},
            "expected_bundle_id": {"type": "string"},
        },
        "required": [],
        "additionalProperties": False,
    }
    assert (
        normalize_tool_arguments(
            "observe", {"observe": "[][]", "max_depth": 1}, obs_schema
        )
        == {}
    )
    assert normalize_tool_arguments(
        "observe",
        {"max_depth": 2, "filters": ["a"], "expected_bundle_id": "x"},
        obs_schema,
    ) == {"expected_bundle_id": "x"}

    model_tools = build_model_facing_tools(
        [
            {
                "type": "function",
                "name": "observe",
                "description": "obs",
                "parameters": obs_schema,
            }
        ]
    )
    mprops = model_tools[0]["function"]["parameters"]["properties"]
    assert "max_depth" not in mprops and "filters" not in mprops
    assert "expected_bundle_id" in mprops
    assert "max_depth" in obs_schema["properties"]


def test_model_facing_descriptions_strip_reobserve_and_keep_input_untouched():
    from sglang_omni.agent.adapters.qwen4_tool_stream import build_model_facing_tools

    orig = [
        {
            "type": "function",
            "name": "element_action",
            "description": "Use fresh observation_id. set_value require writable attributes. Re-observe after every attempt.",
            "parameters": {
                "type": "object",
                "properties": {"observation_id": {"type": "string"}},
                "required": ["observation_id"],
            },
        }
    ]
    out = build_model_facing_tools(orig)
    desc = out[0]["function"]["description"]
    assert "re-observe" not in desc.lower()
    assert "writable attributes" not in desc.lower()
    assert len(desc) < 120
    assert "Re-observe after every attempt." in orig[0]["description"]


def test_local_arg_sanitizer_zero_retry_repairs():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        normalize_tool_arguments,
        repair_tool_call_by_args,
    )

    click_schema = {
        "type": "object",
        "properties": {
            "screen_id": {"type": "string"},
            "x": {"type": "integer"},
            "y": {"type": "integer"},
        },
        "required": ["screen_id", "x", "y"],
        "additionalProperties": False,
    }
    assert normalize_tool_arguments(
        "click",
        {"screen_id": "s1", "coordinate": "{'x': 145, 'y': 15}"},
        click_schema,
    ) == {"screen_id": "s1", "x": 145, "y": 15}

    tt_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    assert normalize_tool_arguments(
        "type_text", {"element": 6, "text": "Access Card"}, tt_schema
    ) == {"text": "Access Card"}

    el_schema = {
        "type": "object",
        "properties": {
            "observation_id": {"type": "string"},
            "element_id": {"type": "integer"},
            "action": {"type": "string"},
            "value": {"type": "string"},
        },
        "required": ["observation_id", "element_id", "action"],
        "additionalProperties": False,
    }
    raw_n, raw_a = repair_tool_call_by_args(
        "element_action", {"element": 6, "value": "A"}
    )
    assert (
        raw_n == "element_action"
        and raw_a["action"] == "set_value"
        and raw_a["element_id"] == 6
    )
    norm = normalize_tool_arguments(
        "element_action",
        {"element_id": 6, "action": "set_value", "value": "Heading\\nItem1\\nItem2"},
        el_schema,
    )
    assert norm["value"] == "Heading\nItem1\nItem2" and "element" not in norm


def test_goal_recency_anchor_and_minlength_validation():
    from sglang_omni.agent.adapters.qwen4_tool_stream import extract_primary_user_goal
    from sglang_omni.agent.validation import validate_json_value

    st = SessionState(session_id="s_goal")
    st.items.append(
        ItemRecord(
            item_id="u1",
            item_type=ItemKind.MESSAGE,
            role="user",
            text="Make a new sticky headed Before Leaving with keys, access card and umbrella below it.",
        )
    )
    st.items.append(
        ItemRecord(
            item_id="u2",
            item_type=ItemKind.MESSAGE,
            role="user",
            text="Okay, keep going.",
        )
    )
    assert extract_primary_user_goal(st).startswith("Make a new sticky")
    msgs_plain = build_qwen4_messages(st)
    msgs_goal = build_qwen4_messages(st, goal_recency_anchor=True)
    assert len(msgs_goal) == len(msgs_plain) + 1
    assert msgs_goal[-1]["role"] == "user"
    assert "access card and umbrella" in str(msgs_goal[-1]["content"])

    s_text = {"type": "string", "minLength": 1, "maxLength": 5}
    assert validate_json_value("", s_text, "$", 0) is not None
    assert validate_json_value("abc", s_text, "$", 0) is None
    assert validate_json_value("abcdef", s_text, "$", 0) is not None
    s_arr = {"type": "array", "items": {"type": "string"}, "maxItems": 2}
    assert validate_json_value(["a", "b", "c"], s_arr, "$", 0) is not None


def test_unique_focused_editable_element_id_and_focus_with_value_repair():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        extract_unique_focused_editable_element_id,
        repair_tool_call_by_args,
        validate_parsed_tool_calls,
    )

    ax_one = (
        '# AX4 BEGIN {"ax4":2,"meta":{"observation_id":"obs1"}}\n'
        '  - [6] AXTextArea = "a" [box=0,0,10,10 focused=true editable=true]\n'
        "# AX4 END"
    )
    st_one = SessionState(session_id="s_fe1")
    st_one.items.append(
        ItemRecord(
            item_id="o1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text=json.dumps({"content": [{"type": "text", "text": ax_one}]}),
        )
    )
    assert extract_unique_focused_editable_element_id(st_one) == 6

    ax_two = (
        '# AX4 BEGIN {"ax4":2,"meta":{"observation_id":"obs2"}}\n'
        '  - [6] AXTextArea = "a" [focused=true editable=true]\n'
        '  - [8] AXTextArea = "b" [editable=true focused=true]\n'
        "# AX4 END"
    )
    st_two = SessionState(session_id="s_fe2")
    st_two.items.append(
        ItemRecord(
            item_id="o2",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c2",
            text=ax_two,
        )
    )
    assert extract_unique_focused_editable_element_id(st_two) is None

    rn, ra = repair_tool_call_by_args(
        "element_action", {"action": "focus", "value": "Hello\nWorld"}
    )
    assert rn == "element_action" and ra == {
        "action": "set_value",
        "value": "Hello\nWorld",
    }

    el_schema = {
        "type": "object",
        "properties": {
            "observation_id": {"type": "string"},
            "element_id": {"type": "integer"},
            "action": {"type": "string"},
            "value": {"type": "string"},
        },
        "required": ["observation_id", "element_id", "action"],
        "additionalProperties": False,
    }
    valid, err = validate_parsed_tool_calls(
        [(rn, ra)],
        {"element_action": el_schema},
        default_observation_id="obs1",
        default_focused_element_id=extract_unique_focused_editable_element_id(st_one),
    )
    assert err is None
    parsed = json.loads(valid[0][1])
    assert parsed["element_id"] == 6
    assert parsed["action"] == "set_value"
    assert parsed["observation_id"] == "obs1"

    # Without unique focused editable node, missing element_id must still fail.
    _bad, err_none = validate_parsed_tool_calls(
        [(rn, ra)],
        {"element_action": el_schema},
        default_observation_id="obs2",
        default_focused_element_id=None,
    )
    assert err_none is not None and "element_id" in err_none


def test_compact_ax4_strips_hidden_menus_and_press_drops_value():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        compact_ax4_for_prompt,
        normalize_tool_arguments,
        validate_parsed_tool_calls,
    )

    raw_ax = (
        '# AX4 BEGIN {"ax4":2,"focus":"- [6] AXTextArea [box=9.6123,377.499,360.4,225.9 enabled=null focused=true editable=true]",'
        '"meta":{"app":{"bundle_id":"com.apple.Stickies"},"observation_id":"deadbeef","truncated":true,"next_cursor":"cur1","native_read_errors":{"x":1}}}\n'
        '- [1] AXWindow "Untitled" [box=9.6123,362.98,360.4,240.3 enabled=null selected=null editable=null actions=["AXRaise"]]\n'
        '  - [6] AXTextArea = "Hi" [box=9.6,377.4,360.4,225.9 focused=true editable=true]\n'
        '  - [8] AXMenuBarItem "Apple" [box=12.01,0.0,40.84,28.84 editable=null actions=["AXPress"]]\n'
        '    - [9] AXMenu [box=0.0,1000.0,0.0,0.0 editable=null actions=["AXCancel"] display="empty"]\n'
        '      - [10] AXMenuItem "About" [box=0.0,1000.0,0.0,0.0 editable=null actions=["AXPress"] display="empty"]\n'
        '  - [90] AXMenuItem "Float on Top" [box=139.0,36.0,240.0,26.0 actions=["AXPress"]]\n'
        "# AX4 END"
    )
    comp = compact_ax4_for_prompt(raw_ax)
    assert '"observation_id":"auto"' in comp
    assert "deadbeef" not in comp
    assert "native_read_errors" not in comp
    assert "enabled=null" not in comp
    assert "box=10,363,360,240" in comp
    assert "2 hidden menu items omitted" in comp
    assert '"Float on Top"' in comp
    assert len(comp) < len(raw_ax)

    # press must drop stray value to avoid Bench parse_error
    el_schema = {
        "type": "object",
        "properties": {
            "observation_id": {"type": "string"},
            "element_id": {"type": "integer"},
            "action": {"type": "string"},
            "value": {"type": "string"},
        },
        "required": ["observation_id", "element_id", "action"],
        "additionalProperties": False,
    }
    norm = normalize_tool_arguments(
        "element_action",
        {"element_id": 8, "action": "press", "value": "stray"},
        el_schema,
    )
    assert "value" not in norm and norm["action"] == "press"

    # paged observe with cursor must attach observation_id
    obs_schema = {
        "type": "object",
        "properties": {
            "observation_id": {"type": "string"},
            "cursor": {"type": "string"},
        },
        "required": [],
        "additionalProperties": False,
    }
    v_obs, err_obs = validate_parsed_tool_calls(
        [("observe", {"cursor": "cur1"})],
        {"observe": obs_schema},
        default_observation_id="real_obs_9",
    )
    assert err_obs is None
    assert json.loads(v_obs[0][1]) == {
        "cursor": "cur1",
        "observation_id": "real_obs_9",
    }


def test_normalize_enum_strips_trailing_whitespace():
    from sglang_omni.agent.adapters.qwen4_tool_stream import normalize_tool_arguments

    el_schema = {
        "type": "object",
        "properties": {
            "element_id": {"type": "integer"},
            "action": {"type": "string", "enum": ["press", "set_value", "focus"]},
        },
        "required": ["element_id", "action"],
        "additionalProperties": False,
    }
    norm = normalize_tool_arguments(
        "element_action", {"element_id": 173, "action": "press\n"}, el_schema
    )
    assert norm["action"] == "press"


def test_completed_action_ledger_and_lenient_missing_gt():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        build_completed_action_ledger,
        parse_tool_body_lenient,
    )

    st = SessionState(session_id="s_ledger")
    st.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="activate_app",
            arguments_json='{"bundle_id": "com.apple.Stickies"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text='# AX4 BEGIN {"ax4":2,"meta":{"ok":true}}\n- [214] AXMenuItem "Float on Top" [box=0,0,10,10]\n# AX4 END',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fc2",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c2",
            tool_name="element_action",
            arguments_json='{"element_id": 214, "action": "press"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo2",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c2",
            text='{"ok": true}',
        )
    )
    ledger = build_completed_action_ledger(st)
    assert "activate_app(com.apple.Stickies)=ok" in ledger
    assert 'element_action(214:"Float on Top",press)=ok' in ledger

    parsed = parse_tool_body_lenient(
        "<function=element_action>\n<parameter=element_id\n214\n</parameter>\n<parameter=action>\npress\n</parameter>\n</function>",
        "",
    )
    assert parsed[0].name == "element_action"
    assert parsed[0].arguments == {"element_id": 214, "action": "press"}


def test_history_sliding_window_and_execute_alias_repair():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        build_qwen4_messages,
        repair_tool_call_by_args,
    )

    st = SessionState(session_id="s_win", instructions="sys")
    st.items.append(
        ItemRecord(
            item_id="u0",
            item_type=ItemKind.MESSAGE,
            role="user",
            text="Add London and Tokyo.",
        )
    )
    for i in range(12):
        cid = f"c{i}"
        st.items.append(
            ItemRecord(
                item_id=f"fc{i}",
                item_type=ItemKind.FUNCTION_CALL,
                call_id=cid,
                tool_name="observe",
                arguments_json="{}",
            )
        )
        st.items.append(
            ItemRecord(
                item_id=f"fo{i}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=cid,
                text=f'{{"ok": true}}\n# AX4 BEGIN {{"ax4":2,"meta":{{"ok":true}}}}\n- [{i}] AXButton "B{i}"\n# AX4 END',
            )
        )
    msgs = build_qwen4_messages(st, max_recent_turns=4)
    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert len(asst_msgs) == 4
    ax_msgs = [
        m
        for m in msgs
        if m.get("role") == "tool" and "# AX4 BEGIN" in str(m.get("content"))
    ]
    assert len(ax_msgs) == 1
    assert '"B11"' in str(ax_msgs[0]["content"])
    assert any("Add London and Tokyo." in str(m.get("content")) for m in msgs)

    rn1, ra1 = repair_tool_call_by_args(
        "execute", {"element_id": 24, "action": "press"}
    )
    assert rn1 == "element_action" and ra1 == {"element_id": 24, "action": "press"}
    rn2, ra2 = repair_tool_call_by_args(
        "element_action", {"element_id": 24, "action": ""}
    )
    assert rn2 == "element_action" and ra2 == {"element_id": 24, "action": "press"}


def test_preserve_thinking_retains_last_n_thoughts():
    from sglang_omni.agent.adapters.qwen4_tool_stream import build_qwen4_messages

    st = SessionState(session_id="s_thk", instructions="sys")
    st.items.append(
        ItemRecord(item_id="u0", item_type=ItemKind.MESSAGE, role="user", text="Do X")
    )
    rc_map: dict[str, str] = {}
    for i in range(5):
        cid = f"c{i}"
        st.items.append(
            ItemRecord(
                item_id=f"fc{i}",
                item_type=ItemKind.FUNCTION_CALL,
                call_id=cid,
                tool_name="observe",
                arguments_json="{}",
            )
        )
        st.items.append(
            ItemRecord(
                item_id=f"fo{i}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=cid,
                text='{"ok": true}',
            )
        )
        rc_map[cid] = f"step {i} done"
    msgs = build_qwen4_messages(
        st, reasoning_by_call_id=rc_map, max_preserved_thoughts=2
    )
    asst = [m for m in msgs if m.get("role") == "assistant"]
    assert [m["reasoning_content"] for m in asst] == [
        "",
        "",
        "",
        "step 3 done",
        "step 4 done",
    ]


def test_is_finish_accepted_and_post_finish_prompt():
    from sglang_omni.agent.adapters.qwen4_tool_stream import is_finish_accepted

    st = SessionState(session_id="s_fin", instructions="sys")
    st.items.append(
        ItemRecord(
            item_id="u0", item_type=ItemKind.MESSAGE, role="user", text="Create note."
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="finish_task",
            arguments_json="{}",
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text='{"accepted": true, "pending_inputs": []}',
        )
    )
    assert is_finish_accepted(st) is True
    msgs = build_qwen4_messages(st, goal_recency_anchor=True)
    assert "Do NOT call any tool" in str(msgs[-1]["content"])

    # New user speech after accepted finish_task re-opens work.
    st.items.append(
        ItemRecord(
            item_id="u1", item_type=ItemKind.MESSAGE, role="user", text="Actually wait."
        )
    )
    assert is_finish_accepted(st) is False

    # Rejected finish_task returns False.
    st2 = SessionState(session_id="s_fin2", instructions="sys")
    st2.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="finish_task",
            arguments_json="{}",
        )
    )
    st2.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text='{"accepted": false, "pending_inputs": ["utt1"]}',
        )
    )
    assert is_finish_accepted(st2) is False


def test_detect_stuck_loop_hint_and_type_text_repair():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        detect_stuck_loop_hint,
        repair_tool_call_by_args,
    )

    st = SessionState(session_id="s_loop", instructions="sys")
    st.items.append(
        ItemRecord(
            item_id="u0", item_type=ItemKind.MESSAGE, role="user", text="Add London."
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="element_action",
            arguments_json='{"element_id": 6, "action": "set_value", "value": "London"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text=(
                '{"ok": true}\n# AX4 BEGIN {"ax4":2,"meta":{"ok":true}}\n'
                '- [6] AXTextField "Search" = "" [editable=true]\n# AX4 END'
            ),
        )
    )
    hint = detect_stuck_loop_hint(st)
    assert hint is not None and "Do NOT repeat set_value" in hint

    st_rep = SessionState(session_id="s_rep", instructions="sys")
    for i in range(2):
        cid = f"r{i}"
        st_rep.items.append(
            ItemRecord(
                item_id=f"fc{i}",
                item_type=ItemKind.FUNCTION_CALL,
                call_id=cid,
                tool_name="element_action",
                arguments_json=f'{{"element_id": 24, "action": "press", "observation_id": "obs{i}"}}',
            )
        )
        st_rep.items.append(
            ItemRecord(
                item_id=f"fo{i}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=cid,
                text='{"ok": true}',
            )
        )
    rep_hint = detect_stuck_loop_hint(st_rep)
    assert rep_hint is not None and "2 times recently" in rep_hint

    rn, ra = repair_tool_call_by_args(
        "element_action", {"action": "type_text", "value": "London"}
    )
    assert rn == "type_text" and ra == {"text": "London"}
    rn2, ra2 = repair_tool_call_by_args(
        "element_action", {"action": "type", "text": "Tokyo"}
    )
    assert rn2 == "type_text" and ra2 == {"text": "Tokyo"}

    rn3, ra3 = repair_tool_call_by_args(
        "element_action", {"element_id": 6, "action": "click"}
    )
    assert rn3 == "element_action" and ra3 == {"element_id": 6, "action": "press"}


def test_compact_ax4_strips_boilerplate_and_tracks_confirmed_entries():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        compact_ax4_for_prompt,
        detect_stuck_loop_hint,
    )

    raw = (
        '# AX4 BEGIN {"ax4":2,"meta":{"ok":true}}\n'
        '- [6] AXTextField "Search" = "" [editable=true actions=["AXPress","AXScrollToVisible","AXCancel"]]\n'
        '- [12] AXStaticText "Abidjan" = "" [actions=["AXPress","AXScrollToVisible","AXCancel","AXShowMenu"]]\n'
        "# AX4 END"
    )
    comp = compact_ax4_for_prompt(raw)
    assert "AXScrollToVisible" not in comp
    assert "AXCancel" not in comp
    assert 'AXTextField "Search" = ""' in comp
    assert 'AXStaticText "Abidjan" [' in comp

    st = SessionState(session_id="s_prog", instructions="sys")
    st.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="element_action",
            arguments_json='{"element_id": 6, "action": "set_value", "value": "London"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text='{"ok": true}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fc2",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c2",
            tool_name="element_action",
            arguments_json='{"element_id": 13, "action": "press"}',
        )
    )
    st.items.append(
        ItemRecord(
            item_id="fo2",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c2",
            text='{"ok": true}',
        )
    )
    hint = detect_stuck_loop_hint(st)
    assert hint is not None and "'London' (1x)" in hint


def test_ax4_budget_truncation_and_drag_click_repairs():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        compact_ax4_for_prompt,
        repair_tool_call_by_args,
    )

    lines = ['# AX4 BEGIN {"ax4":2,"meta":{"ok":true}}']
    for i in range(1, 200):
        lines.append(
            f'- [{i}] AXTextField "R{i}" = "val{i}" [box=10.1,20.2,300.3,24.4 editable=true]'
        )
    lines.append(
        '- [201] AXButton "Bold" [box=10.0,100.0,40.0,30.0 actions=["AXPress"]]'
    )
    lines.append("# AX4 END")
    comp = compact_ax4_for_prompt("\n".join(lines), max_ax4_chars=3000)
    assert len(comp) <= 3200
    assert 'AXTextField "R1"' in comp
    assert 'AXButton "Bold"' in comp
    assert "middle AX4 lines omitted" in comp

    dn, da = repair_tool_call_by_args(
        "drag", {"source_id": 81, "target_id": 83, "placement": "inside"}
    )
    assert dn == "drag_drop" and da["source_id"] == 81 and da["target_id"] == 83
    cn, ca = repair_tool_call_by_args(
        "element_action", {"screen_id": "screen", "x": 450, "y": 230}
    )
    assert cn == "click" and ca == {"screen_id": "screen", "x": 450, "y": 230}


def test_sliding_window_keeps_factual_summary_of_dropped_turns():
    st = SessionState(session_id="s_drop", instructions="sys")
    st.items.append(
        ItemRecord(
            item_id="u0", item_type=ItemKind.MESSAGE, role="user", text="Move files."
        )
    )
    for i in range(6):
        cid = f"d{i}"
        st.items.append(
            ItemRecord(
                item_id=f"fc{i}",
                item_type=ItemKind.FUNCTION_CALL,
                call_id=cid,
                tool_name="press_key" if i == 0 else "observe",
                arguments_json=(
                    '{"key":"n","modifiers":["cmd","shift"]}' if i == 0 else "{}"
                ),
            )
        )
        st.items.append(
            ItemRecord(
                item_id=f"fo{i}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=cid,
                text='{"ok": true}',
            )
        )
    msgs = build_qwen4_messages(st, max_recent_turns=2)
    notes = [
        str(m.get("content"))
        for m in msgs
        if m.get("role") == "user"
        and "Earlier 4 turns omitted:" in str(m.get("content"))
    ]
    assert len(notes) == 1
    assert "press_key(n,['cmd', 'shift'])=ok" in notes[0]


def test_alert_oscillation_truncated_guards_and_fn_dedup():
    from sglang_omni.agent.adapters.qwen4_tool_stream import (
        detect_stuck_loop_hint,
        resolve_tool_name,
    )

    st_alert = SessionState(session_id="s_alert", instructions="sys")
    st_alert.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="c1",
            tool_name="element_action",
            arguments_json='{"element_id": 8, "action": "press"}',
        )
    )
    st_alert.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="c1",
            text=(
                '{"ok": true}\n# AX4 BEGIN {"ax4":2,"meta":{"ok":true}}\n'
                '- [3] AXStaticText = "Name Taken"\n'
                '- [5] AXButton "OK"\n- [6] AXButton "Discard Change"\n# AX4 END'
            ),
        )
    )
    hint = detect_stuck_loop_hint(st_alert)
    assert hint is not None and "[Alert guard]" in hint

    st_osc = SessionState(session_id="s_osc", instructions="sys")
    for idx, eid in enumerate((8, 5, 8, 5)):
        cid = f"o{idx}"
        st_osc.items.append(
            ItemRecord(
                item_id=f"fc{idx}",
                item_type=ItemKind.FUNCTION_CALL,
                call_id=cid,
                tool_name="element_action",
                arguments_json=f'{{"element_id": {eid}, "action": "press"}}',
            )
        )
        st_osc.items.append(
            ItemRecord(
                item_id=f"fo{idx}",
                item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                call_id=cid,
                text='{"ok": true}',
            )
        )
    osc_hint = detect_stuck_loop_hint(st_osc)
    assert osc_hint is not None and "oscillating" in osc_hint

    st_trunc = SessionState(session_id="s_trunc", instructions="sys")
    st_trunc.items.append(
        ItemRecord(
            item_id="fc1",
            item_type=ItemKind.FUNCTION_CALL,
            call_id="t1",
            tool_name="element_action",
            arguments_json='{"element_id": 6, "action": "set_value", "value": "Hi"}',
        )
    )
    st_trunc.items.append(
        ItemRecord(
            item_id="fo1",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            call_id="t1",
            text=(
                '{"ok": true}\n# AX4 BEGIN {"ax4":2,"meta":{"ok":true,"truncated":true}}\n'
                '- [49] AXMenuBarItem "Stickies"\n# AX4 END'
            ),
        )
    )
    trunc_hint = detect_stuck_loop_hint(st_trunc)
    assert trunc_hint is not None and "[Truncated AX4]" in trunc_hint

    allowed = ["observe", "element_action", "drag_drop", "select_many"]
    assert resolve_tool_name("drag_drag_drag_drag", allowed) == "drag_drop"
    assert resolve_tool_name("select_select_select", allowed) == "select_many"
    assert resolve_tool_name("element_action_action", allowed) == "element_action"
