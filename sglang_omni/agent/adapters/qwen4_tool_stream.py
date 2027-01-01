# SPDX-License-Identifier: Apache-2.0
"""Control-token-aware streaming parser for Qwen4 tool calls and speech text.

Pure Python module (no torch dependency). Qwen4 control markers such as tool_call
and think tags are single dedicated token IDs, so tracking them by token ID never
splits inside BPE pieces and never leaks thinking text into TTS or tool drafts.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from sglang_omni.agent.session import ItemKind, SessionState
from sglang_omni.agent.tool_parser import StreamSegment, TextSegment, ToolCallSegment
from sglang_omni.agent.validation import validate_json_value

REPLACEMENT_CHAR = "\ufffd"
VALID_ROLES = frozenset({"user", "assistant", "system", "tool"})


def normalize_chat_tools(tools: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Normalize OpenAI Realtime flat tool specs into chat tools format."""
    out: list[dict[str, object]] = []
    for entry in tools:
        existing_fn = entry.get("function")
        if isinstance(existing_fn, dict):
            out.append({"type": "function", "function": dict(existing_fn)})
        else:
            name = entry.get("name")
            if isinstance(name, str) and name:
                params = entry.get("parameters")
                parameters = (
                    dict(params)
                    if isinstance(params, dict)
                    else {"type": "object", "properties": {}}
                )
                out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": entry.get("description") or "",
                            "parameters": parameters,
                        },
                    }
                )
            else:
                pass
    return out


def unwrap_tool_output_text(raw: str) -> str:
    """Unwrap JSON-serialized text content block envelopes into plain text.

    Tool runtimes commonly serialize MCP/OpenAI content arrays as a JSON string
    inside function_call_output.output, for example
    {"content": [{"type": "text", "text": "..."}], "isError": false}.
    Non-envelope strings are returned unchanged.
    """
    current = raw
    for _ in range(2):
        stripped = current.strip()
        if stripped and stripped[0] in ("{", "[", '"'):
            try:
                parsed = json.loads(stripped)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, str) and parsed != current:
                current = parsed
            elif isinstance(parsed, (Mapping, list)):
                blocks_raw: object = (
                    parsed.get("content") if isinstance(parsed, Mapping) else parsed
                )
                if isinstance(blocks_raw, list):
                    texts: list[str] = []
                    for b in blocks_raw:
                        if isinstance(b, Mapping) and isinstance(b.get("text"), str):
                            texts.append(str(b.get("text")))
                        else:
                            pass
                    if texts:
                        return "\n".join(texts)
                    else:
                        return current
                else:
                    return current
            else:
                return current
        else:
            return current
    return current


OBS_ID_VALUE_RE = re.compile(r'("observation_id"\s*:\s*")[^"]*(")')
NULL_ATTR_RE = re.compile(r"\b(?:enabled|selected|editable)=null\s*")
BOILERPLATE_ACTIONS_RE = re.compile(
    r'"(?:AXScrollToVisible|AXCancel)",?|,?"(?:AXScrollToVisible|AXCancel)"'
)
FLOAT_BOX_RE = re.compile(r"box=([\d.,-]+)")
STRIP_BOX_RE = re.compile(r"\bbox=[\d.,-]+\s*")
FLOAT_NUM_RE = re.compile(r"\d+\.\d+")
BRACKET_SPACE_RE = re.compile(r"\[([^\]]*?)\s+\]")
DEFAULT_MAX_AX4_CHARS = 11000
NON_VALUE_ELEMENT_ACTIONS = frozenset(
    {"press", "focus", "select", "expand", "show_menu", "scroll_to"}
)


def round_box_coords(match: re.Match[str]) -> str:
    parts = [p for p in match.group(1).split(",") if p]
    return "box=" + ",".join(str(round(float(p))) for p in parts)


def compact_ax4_for_prompt(
    text: str, max_ax4_chars: int = DEFAULT_MAX_AX4_CHARS
) -> str:
    """Compact verbose AX4 snapshots for the LLM prompt without losing visible nodes.

    Rounds high-precision box coordinates, drops null boolean flags and verbose
    header metadata, and collapses hidden closed menu items (display="empty")
    into a count line while keeping all visible controls, menu bar items, and
    open menus intact.
    """
    if "# AX4 BEGIN" not in text:
        return text
    else:
        pass
    out: list[str] = []
    hidden_count = 0
    for ln in text.splitlines():
        if ln.startswith("# AX4 BEGIN "):
            if hidden_count:
                out.append(f"  ... ({hidden_count} hidden menu items omitted)")
                hidden_count = 0
            else:
                pass
            raw_json = ln[len("# AX4 BEGIN ") :]
            try:
                parsed = json.loads(raw_json)
            except (json.JSONDecodeError, ValueError):
                out.append(mask_observation_ids_for_prompt(ln))
                continue
            if isinstance(parsed, Mapping):
                meta_raw = parsed.get("meta")
                meta = meta_raw if isinstance(meta_raw, Mapping) else {}
                compact_meta: dict[str, object] = {}
                for mk in (
                    "app",
                    "ok",
                    "truncated",
                    "next_cursor",
                    "pending_count",
                    "window_root_id",
                    "expected_bundle_id",
                ):
                    if mk in meta:
                        compact_meta[mk] = meta[mk]
                    else:
                        pass
                compact_meta["observation_id"] = "auto"
                compact_hdr: dict[str, object] = {
                    "ax4": parsed.get("ax4"),
                    "meta": compact_meta,
                }
                focus_raw = parsed.get("focus")
                if isinstance(focus_raw, str) and focus_raw:
                    clean_focus = NULL_ATTR_RE.sub("", focus_raw)
                    clean_focus = FLOAT_NUM_RE.sub(
                        lambda m: str(round(float(m.group(0)))), clean_focus
                    )
                    compact_hdr["focus"] = BRACKET_SPACE_RE.sub(r"[\1]", clean_focus)
                else:
                    pass
                out.append(
                    "# AX4 BEGIN "
                    + json.dumps(compact_hdr, ensure_ascii=False, separators=(",", ":"))
                )
            else:
                out.append(mask_observation_ids_for_prompt(ln))
        elif 'display="empty"' in ln:
            hidden_count += 1
        elif ln.startswith("# AX4 END"):
            if hidden_count:
                out.append(f"  ... ({hidden_count} hidden menu items omitted)")
                hidden_count = 0
            else:
                pass
            out.append(ln)
        else:
            if hidden_count:
                out.append(f"  ... ({hidden_count} hidden menu items omitted)")
                hidden_count = 0
            else:
                pass
            cleaned = NULL_ATTR_RE.sub("", ln)
            if "editable=true" not in cleaned and not any(
                r in cleaned for r in ("AXTextField", "AXTextArea", "AXSearchField")
            ):
                cleaned = cleaned.replace(' = ""', "")
            else:
                pass
            if "actions=[" in cleaned:
                cleaned = BOILERPLATE_ACTIONS_RE.sub("", cleaned)
                cleaned = cleaned.replace(",]", "]").replace("actions=[]", "")
            else:
                pass
            cleaned = FLOAT_BOX_RE.sub(round_box_coords, cleaned)
            cleaned = BRACKET_SPACE_RE.sub(r"[\1]", cleaned)
            out.append(cleaned)
    if hidden_count:
        out.append(f"  ... ({hidden_count} hidden menu items omitted)")
    else:
        pass
    joined = "\n".join(out)
    if max_ax4_chars > 0 and len(joined) > max_ax4_chars:
        stripped_lines = [
            (
                BRACKET_SPACE_RE.sub(r"[\1]", STRIP_BOX_RE.sub("", ln))
                if not ln.startswith("# AX4 BEGIN ")
                else ln
            )
            for ln in out
        ]
        joined = "\n".join(stripped_lines)
        if len(joined) > max_ax4_chars and len(stripped_lines) > 40:
            head_budget = int(max_ax4_chars * 0.65)
            tail_budget = int(max_ax4_chars * 0.25)
            head_lines: list[str] = []
            head_used = 0
            for ln in stripped_lines:
                if head_used + len(ln) + 1 > head_budget and len(head_lines) >= 2:
                    break
                else:
                    head_lines.append(ln)
                    head_used += len(ln) + 1
            tail_lines: list[str] = []
            tail_used = 0
            for ln in reversed(stripped_lines[len(head_lines) :]):
                if tail_used + len(ln) + 1 > tail_budget and len(tail_lines) >= 2:
                    break
                else:
                    tail_lines.append(ln)
                    tail_used += len(ln) + 1
            tail_lines.reverse()
            omitted = len(stripped_lines) - len(head_lines) - len(tail_lines)
            if omitted > 0:
                joined = "\n".join(
                    [
                        *head_lines,
                        f"  ... ({omitted} middle AX4 lines omitted for budget; call observe with root_id/cursor if needed)",
                        *tail_lines,
                    ]
                )
            else:
                pass
        else:
            pass
    else:
        pass
    return joined


def mask_observation_ids_for_prompt(text: str) -> str:
    """Replace opaque observation_id hex values with a short token in prompt text.

    The runtime binds the real latest observation_id at tool validation time, so
    the model neither needs to read nor copy 32-hex strings from snapshots.
    """
    return OBS_ID_VALUE_RE.sub(r"\g<1>auto\g<2>", text)


def strip_observation_id_from_args(arguments_json: str) -> str:
    """Remove runtime-bound observation_id from historical tool_calls in prompt."""
    try:
        parsed = json.loads(arguments_json)
    except (ValueError, TypeError):
        return arguments_json
    if isinstance(parsed, dict) and "observation_id" in parsed:
        clean = dict(parsed)
        clean.pop("observation_id", None)
        return json.dumps(clean, ensure_ascii=False)
    else:
        return arguments_json


def extract_primary_user_goal(state: SessionState) -> str:
    """Return the primary non-snapshot user request text for recency anchoring."""
    fallback = ""
    for rec in state.items:
        if rec.item_type == ItemKind.MESSAGE and rec.role == "user" and rec.text:
            text = unwrap_tool_output_text(rec.text).strip()
            if not text or text.startswith("# AX4 BEGIN"):
                continue
            else:
                pass
            if not fallback:
                fallback = text
            else:
                pass
            if len(text) >= 20:
                return text[:600]
            else:
                pass
        else:
            pass
    return fallback[:600]


AX4_NODE_LABEL_RE = re.compile(
    r'^\s*-\s*\[(\d+)\]\s+(\S+)(?:\s+"([^"]{1,40})")?', re.MULTILINE
)


def extract_ax4_labels(text: str) -> dict[int, str]:
    labels: dict[int, str] = {}
    for m in AX4_NODE_LABEL_RE.finditer(text):
        eid = int(m.group(1))
        role = m.group(2)
        title = m.group(3)
        labels[eid] = f'"{title}"' if title else role
    return labels


def summarize_call_for_ledger(
    name: str, arguments_json: str, labels: Mapping[int, str]
) -> str:
    try:
        parsed = json.loads(arguments_json)
    except (ValueError, TypeError):
        parsed = {}
    args = parsed if isinstance(parsed, Mapping) else {}
    if name == "element_action":
        eid = args.get("element_id")
        act = args.get("action")
        lbl = (
            labels.get(eid)
            if isinstance(eid, int) and not isinstance(eid, bool)
            else None
        )
        eid_str = f"{eid}:{lbl}" if lbl else str(eid)
        if act == "set_value" and isinstance(args.get("value"), str):
            first_ln = str(args["value"]).splitlines()[0][:24] if args["value"] else ""
            return f"element_action({eid_str},set_value,{first_ln!r})"
        else:
            return f"element_action({eid_str},{act})"
    elif name == "press_key":
        mods = args.get("modifiers")
        if isinstance(mods, list) and mods:
            return f"press_key({args.get('key')},{mods})"
        else:
            return f"press_key({args.get('key')})"
    elif name == "activate_app":
        return f"activate_app({args.get('bundle_id')})"
    elif name == "observe":
        return "observe"
    elif name == "finish_task":
        return "finish_task"
    else:
        return name


def build_completed_action_ledger(state: SessionState, max_entries: int = 10) -> str:
    """Return a compact factual summary of recent tool calls and ok/err outcomes."""
    output_ok: dict[str, str] = {}
    output_labels: dict[str, dict[int, str]] = {}
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL_OUTPUT and rec.call_id:
            txt = unwrap_tool_output_text(rec.text) if rec.text else ""
            if '"ok": false' in txt or '"ok":false' in txt or '"isError": true' in txt:
                output_ok[rec.call_id] = "err"
            elif '"ok": true' in txt or '"ok":true' in txt or "# AX4 BEGIN" in txt:
                output_ok[rec.call_id] = "ok"
            else:
                output_ok[rec.call_id] = "done"
            if "# AX4 BEGIN" in txt:
                output_labels[rec.call_id] = extract_ax4_labels(txt)
            else:
                pass
        else:
            pass
    current_labels: dict[int, str] = {}
    entries: list[str] = []
    for item in state.items:
        if item.item_type == ItemKind.MESSAGE and item.text:
            ut = unwrap_tool_output_text(item.text)
            if "# AX4 BEGIN" in ut:
                current_labels.update(extract_ax4_labels(ut))
            else:
                pass
        elif item.item_type == ItemKind.FUNCTION_CALL and item.tool_name:
            cid = item.call_id or item.item_id
            label = summarize_call_for_ledger(
                item.tool_name, item.arguments_json or "{}", current_labels
            )
            status = output_ok.get(cid, "pending")
            entries.append(f"{label}={status}")
            if cid in output_labels:
                current_labels.update(output_labels[cid])
            else:
                pass
        else:
            pass
    if not entries:
        return ""
    else:
        pass
    recent = entries[-max_entries:]
    return "Recent actions: " + "; ".join(f"{i + 1}.{e}" for i, e in enumerate(recent))


def compact_old_ax4_snapshots(messages: list[dict[str, object]]) -> None:
    """Drop stale AX4 bodies from older tool outputs, keeping only the latest one."""
    latest_ax_idx = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            if "# AX4 BEGIN" in str(msg["content"]):
                latest_ax_idx = i
            else:
                pass
        else:
            pass
    if latest_ax_idx < 0:
        return
    else:
        pass
    for i, msg in enumerate(messages):
        if i == latest_ax_idx:
            continue
        else:
            pass
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            txt = str(msg["content"])
            pos = txt.find("# AX4 BEGIN")
            if pos >= 0:
                head = txt[:pos].strip()
                msg["content"] = (head + " " if head else "") + "(older AX4 omitted)"
            else:
                pass
        else:
            pass


def apply_history_sliding_window(
    messages: list[dict[str, object]], max_recent_turns: int
) -> list[dict[str, object]]:
    """Keep system, all user messages, and the last N assistant+tool turns."""
    if max_recent_turns <= 0:
        return messages
    else:
        pass
    asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(asst_indices) <= max_recent_turns:
        return messages
    else:
        pass
    cutoff_idx = asst_indices[-max_recent_turns]
    tool_status: dict[str, str] = {}
    for msg in messages[:cutoff_idx]:
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            cid = str(msg["tool_call_id"])
            txt = str(msg.get("content") or "")
            if '"ok": false' in txt or '"ok":false' in txt or '"isError": true' in txt:
                tool_status[cid] = "err"
            elif '"ok": true' in txt or '"ok":true' in txt or "# AX4 BEGIN" in txt:
                tool_status[cid] = "ok"
            else:
                tool_status[cid] = "done"
        else:
            pass
    dropped_summaries: list[str] = []
    kept: list[dict[str, object]] = []
    omitted_count = 0
    inserted_note = False
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if i < cutoff_idx and role in ("assistant", "tool"):
            if role == "assistant":
                omitted_count += 1
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if isinstance(tc, Mapping):
                            fn = tc.get("function")
                            cid = str(tc.get("id") or "")
                            if isinstance(fn, Mapping) and fn.get("name"):
                                label = summarize_call_for_ledger(
                                    str(fn["name"]),
                                    str(fn.get("arguments") or "{}"),
                                    {},
                                )
                                st_tag = tool_status.get(cid, "")
                                dropped_summaries.append(
                                    f"{label}={st_tag}" if st_tag else label
                                )
                            else:
                                pass
                        else:
                            pass
                else:
                    pass
            else:
                pass
            continue
        else:
            if not inserted_note and i >= cutoff_idx and omitted_count > 0:
                if dropped_summaries:
                    tail_sum = "; ".join(dropped_summaries[-10:])
                    note_text = (
                        f"[Earlier {omitted_count} turns omitted: {tail_sum} — "
                        "rely on latest # AX4 snapshot and recent turns.]"
                    )
                else:
                    note_text = (
                        f"[Earlier {omitted_count} assistant/tool turns omitted to stay within "
                        "fast context budget; rely on the latest # AX4 snapshot and recent turns.]"
                    )
                kept.append({"role": "user", "content": note_text})
                inserted_note = True
            else:
                pass
            kept.append(msg)
    return kept


def is_finish_accepted(state: SessionState) -> bool:
    """Return True when the latest finish_task returned accepted=true with no newer user speech."""
    output_by_call_id: dict[str, str] = {}
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL_OUTPUT and rec.call_id:
            output_by_call_id[rec.call_id] = (
                unwrap_tool_output_text(rec.text) if rec.text else ""
            )
        else:
            pass
    for rec in reversed(state.items):
        if rec.item_type == ItemKind.MESSAGE and rec.role == "user" and rec.text:
            txt = unwrap_tool_output_text(rec.text).strip()
            if txt and not txt.startswith("# AX4 BEGIN"):
                return False
            else:
                pass
        elif rec.item_type == ItemKind.FUNCTION_CALL and rec.tool_name:
            if rec.tool_name != "finish_task":
                return False
            else:
                cid = rec.call_id or rec.item_id
                out_txt = output_by_call_id.get(cid, "").strip()
                if not out_txt:
                    return False
                else:
                    try:
                        parsed = json.loads(out_txt)
                    except (json.JSONDecodeError, ValueError):
                        parsed = None
                    if isinstance(parsed, Mapping):
                        return parsed.get("accepted") is True
                    else:
                        return (
                            '"accepted": true' in out_txt.lower()
                            or '"accepted":true' in out_txt.lower()
                        )
        else:
            pass
    return False


AX4_FIELD_VALUE_RE_TEMPLATE = (
    r"^\s*-\s*\[{eid}\]\s+(?:AXTextField|AXSearchField)\b[^\n]*?=\s*\"([^\"]*)\""
)


def detect_stuck_loop_hint(state: SessionState) -> str | None:
    """Return a concise ephemeral reflection hint for silent no-ops or repeated calls."""
    output_by_call_id: dict[str, str] = {}
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL_OUTPUT and rec.call_id:
            output_by_call_id[rec.call_id] = (
                unwrap_tool_output_text(rec.text) if rec.text else ""
            )
        else:
            pass

    recent_calls: list[tuple[str, str, str]] = []
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL and rec.tool_name:
            cid = rec.call_id or rec.item_id
            norm_args = strip_observation_id_from_args(rec.arguments_json or "{}")
            recent_calls.append((rec.tool_name, norm_args, cid))
        else:
            pass
    if not recent_calls:
        return None
    else:
        pass

    last_name, last_args, last_cid = recent_calls[-1]
    last_out = output_by_call_id.get(last_cid, "")
    if last_name == "element_action" and "# AX4 BEGIN" in last_out:
        try:
            parsed_last = json.loads(last_args)
        except (json.JSONDecodeError, ValueError):
            parsed_last = {}
        if (
            isinstance(parsed_last, Mapping)
            and parsed_last.get("action") == "set_value"
            and isinstance(parsed_last.get("element_id"), int)
            and not isinstance(parsed_last.get("element_id"), bool)
            and isinstance(parsed_last.get("value"), str)
            and str(parsed_last.get("value")).strip()
        ):
            eid = int(parsed_last["element_id"])
            wanted = str(parsed_last["value"]).strip()
            field_re = re.compile(
                AX4_FIELD_VALUE_RE_TEMPLATE.format(eid=eid), re.MULTILINE
            )
            fm = field_re.search(last_out)
            if fm is not None and fm.group(1).strip() != wanted:
                return (
                    f"[UI hint] Your last set_value on element {eid} returned ok=true, "
                    f"but the latest # AX4 snapshot still shows value={fm.group(1)!r}. "
                    f"Do NOT repeat set_value; focus or press element {eid} and then call type_text."
                )
            else:
                pass
        else:
            pass
    else:
        pass

    # Check for duplicate-name alert dialogs (e.g. "Name Taken" / "already exists").
    latest_ax_out = ""
    for _, _, cid in reversed(recent_calls[-4:]):
        ot = output_by_call_id.get(cid, "")
        if "# AX4 BEGIN" in ot:
            latest_ax_out = ot
            break
        else:
            pass
    if latest_ax_out and (
        "Name Taken" in latest_ax_out or "already exists" in latest_ax_out.lower()
    ):
        if "Discard Change" in latest_ax_out or "Cancel" in latest_ax_out:
            return (
                "[Alert guard] A duplicate-name dialog ('Name Taken' / 'already exists') is open. "
                "The item already exists — do NOT keep pressing OK or repeating create. "
                "Press 'Discard Change' or 'Cancel' to dismiss this dialog, then move to the next step."
            )
        else:
            pass
    else:
        pass

    # Check A-B-A-B alternating oscillation across last 4 non-observe calls.
    non_observe = [
        (n, a) for n, a, _ in recent_calls[-6:] if n not in ("observe", "finish_task")
    ]
    if len(non_observe) >= 4 and len(set(non_observe[-4:])) <= 2:
        a_sum = summarize_call_for_ledger(non_observe[-2][0], non_observe[-2][1], {})
        b_sum = summarize_call_for_ledger(non_observe[-1][0], non_observe[-1][1], {})
        return (
            f"[Loop guard] You are oscillating between {a_sum} and {b_sum}. "
            "STOP alternating between these two actions. Dismiss any open dialog "
            "with Cancel/Discard/Escape or use a different element or keyboard shortcut."
        )
    else:
        pass

    if len(non_observe) >= 2:
        counts: dict[tuple[str, str], int] = {}
        for item in non_observe:
            counts[item] = counts.get(item, 0) + 1
        last_item = non_observe[-1]
        rep = counts.get(last_item, 0)
        if rep >= 2:
            summary = summarize_call_for_ledger(last_item[0], last_item[1], {})
            return (
                f"[Loop guard] You already ran {summary} {rep} times recently. "
                "Do NOT repeat it again. Check the latest # AX4 snapshot carefully: "
                "if a field ignored set_value, focus/press it and use type_text; "
                "if the step is already done, move to the next missing step or call finish_task."
            )
        else:
            pass
    else:
        pass

    # Track entered values followed by a successful press (e.g., search-and-pick dialogs).
    entered_committed: dict[str, int] = {}
    pending_val: str | None = None
    for n, a, cid in recent_calls[-18:]:
        out_txt = output_by_call_id.get(cid, "")
        failed = (
            '"ok": false' in out_txt
            or '"ok":false' in out_txt
            or '"isError": true' in out_txt
        )
        if n in ("element_action", "type_text"):
            try:
                p_args = json.loads(a)
            except (json.JSONDecodeError, ValueError):
                p_args = {}
            if not isinstance(p_args, Mapping):
                p_args = {}
            else:
                pass
            if (
                not failed
                and n == "element_action"
                and p_args.get("action") == "set_value"
                and isinstance(p_args.get("value"), str)
                and "\n" not in str(p_args.get("value"))
                and str(p_args.get("value")).strip()
            ):
                pending_val = str(p_args["value"]).strip()
            elif (
                not failed
                and n == "type_text"
                and isinstance(p_args.get("text"), str)
                and "\n" not in str(p_args.get("text"))
                and str(p_args.get("text")).strip()
            ):
                pending_val = str(p_args["text"]).strip()
            elif (
                not failed
                and n == "element_action"
                and p_args.get("action") == "press"
                and pending_val is not None
            ):
                entered_committed[pending_val] = (
                    entered_committed.get(pending_val, 0) + 1
                )
                pending_val = None
            else:
                pass
        else:
            pass
    if entered_committed:
        done_list = ", ".join(
            f"{val!r} ({cnt}x)" for val, cnt in entered_committed.items()
        )
        return (
            f"[Progress note] You already entered and confirmed: {done_list}. "
            "Do NOT re-add an already-confirmed item unless you verified it is missing "
            "in the main window; proceed to the next missing item or call finish_task."
        )
    elif (
        latest_ax_out
        and '"truncated":true' in latest_ax_out.replace(" ", "")
        and last_name != "observe"
        and not any(n == "observe" for n, _, _ in recent_calls[-3:])
    ):
        return (
            "[Truncated AX4] This snapshot is truncated — some menu bar items or rows may be missing. "
            "If the exact control/menu title you need is NOT shown above, do NOT guess another ID; "
            "call observe with max_nodes=400 (or cursor=next_cursor) first."
        )
    else:
        return None


def build_qwen4_messages(
    state: SessionState,
    fallback_instructions: str = "",
    system_addendum: str = "",
    goal_recency_anchor: bool = False,
    include_action_ledger: bool = False,
    max_recent_turns: int = 10,
    reasoning_by_call_id: Mapping[str, str] | None = None,
    max_preserved_thoughts: int = 0,
    max_ax4_chars: int = DEFAULT_MAX_AX4_CHARS,
) -> list[dict[str, object]]:
    """Build canonical Qwen4 chat messages from live SessionStore items.

    Groups each assistant turn's text and tool_calls into one assistant message
    immediately followed by matching tool outputs in call order, so insertion
    timing between output_item.done and response completion never separates a
    tool message from its assistant tool_calls message. Reads outputs from live
    items so client fold replacements automatically take effect.
    """
    instructions = state.instructions or fallback_instructions
    if instructions and system_addendum:
        sys_content = instructions.rstrip() + "\n\n" + system_addendum.strip()
    else:
        sys_content = instructions or system_addendum

    messages: list[dict[str, object]] = []
    if sys_content:
        messages.append({"role": "system", "content": sys_content})
    else:
        pass

    output_by_call_id: dict[str, str] = {}
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL_OUTPUT and rec.call_id:
            unwrapped_text = unwrap_tool_output_text(rec.text) if rec.text else ""
            model_text = (
                compact_ax4_for_prompt(
                    mask_observation_ids_for_prompt(unwrapped_text),
                    max_ax4_chars=max_ax4_chars,
                )
                if unwrapped_text
                else "(empty tool output)"
            )
            output_by_call_id[rec.call_id] = model_text
        else:
            pass

    turn_texts: list[str] = []
    turn_calls: list[dict[str, object]] = []
    turn_call_ids: list[str] = []

    def flush_assistant_turn() -> None:
        if turn_texts or turn_calls:
            joined = "\n".join(t for t in turn_texts if t).strip()
            rc_parts: list[str] = []
            if reasoning_by_call_id:
                for cid in turn_call_ids:
                    rt = reasoning_by_call_id.get(cid)
                    if rt:
                        rc_parts.append(rt)
                    else:
                        pass
            else:
                pass
            asst_msg: dict[str, object] = {
                "role": "assistant",
                "content": joined if joined else None,
                "reasoning_content": "\n".join(rc_parts),
            }
            if turn_calls:
                asst_msg["tool_calls"] = list(turn_calls)
            else:
                pass
            messages.append(asst_msg)
            for cid in turn_call_ids:
                if cid in output_by_call_id:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": output_by_call_id.pop(cid),
                        }
                    )
                else:
                    pass
            turn_texts.clear()
            turn_calls.clear()
            turn_call_ids.clear()
        else:
            pass

    for item in state.items:
        if item.item_type == ItemKind.FUNCTION_CALL:
            if turn_calls:
                flush_assistant_turn()
            else:
                pass
            call_id = item.call_id or item.item_id
            turn_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": item.tool_name or "",
                        "arguments": strip_observation_id_from_args(
                            item.arguments_json or "{}"
                        ),
                    },
                }
            )
            turn_call_ids.append(call_id)
        elif item.item_type == ItemKind.FUNCTION_CALL_OUTPUT:
            pass
        elif item.item_type == ItemKind.MESSAGE:
            role = item.role if item.role in VALID_ROLES else "user"
            if role == "assistant":
                if item.text:
                    turn_texts.append(item.text)
                else:
                    pass
            elif role == "tool":
                pass
            else:
                flush_assistant_turn()
                user_text = (
                    compact_ax4_for_prompt(
                        mask_observation_ids_for_prompt(
                            unwrap_tool_output_text(item.text)
                        ),
                        max_ax4_chars=max_ax4_chars,
                    )
                    if item.text
                    else ""
                )
                if user_text:
                    messages.append({"role": role, "content": user_text})
                else:
                    pass
        else:
            pass
    flush_assistant_turn()
    compact_old_ax4_snapshots(messages)
    messages = apply_history_sliding_window(messages, max_recent_turns)
    if max_preserved_thoughts >= 0:
        asst_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
        drop_before = (
            asst_idxs[:-max_preserved_thoughts]
            if max_preserved_thoughts > 0 and len(asst_idxs) > max_preserved_thoughts
            else (asst_idxs if max_preserved_thoughts == 0 else [])
        )
        for idx in drop_before:
            messages[idx]["reasoning_content"] = ""
    else:
        pass
    if goal_recency_anchor:
        if is_finish_accepted(state):
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "[Completion Status]: finish_task was already accepted "
                        "(accepted=true). Do NOT call any tool. Report the completed "
                        "result briefly in one concise English sentence."
                    ),
                }
            )
        else:
            goal_text = extract_primary_user_goal(state)
            if goal_text:
                ledger = (
                    build_completed_action_ledger(state)
                    if include_action_ledger
                    else ""
                )
                reminder = (
                    "[Current Goal Reminder — continue acting with tools, "
                    "do not answer this reminder aloud]: " + goal_text
                )
                if ledger:
                    reminder = (
                        reminder
                        + "\n["
                        + ledger
                        + " — use this history to avoid repeating completed actions; call finish_task only after EVERY requested step returned ok]"
                    )
                else:
                    pass
                messages.append({"role": "user", "content": reminder})
            else:
                pass
            loop_hint = detect_stuck_loop_hint(state)
            if loop_hint:
                messages.append({"role": "user", "content": loop_hint})
            else:
                pass
    else:
        pass
    return messages


def parse_mapping_like(val: object) -> dict[str, object]:
    """Parse a Mapping, JSON object string, or Python literal dict string."""
    if isinstance(val, Mapping):
        return {str(k): v for k, v in val.items()}
    elif isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                try:
                    loaded = ast.literal_eval(stripped)
                except (ValueError, SyntaxError):
                    loaded = None
            if isinstance(loaded, Mapping):
                return {str(k): v for k, v in loaded.items()}
            else:
                pass
        else:
            pass
    else:
        pass
    return {}


def normalize_tool_arguments(
    tool_name: str,
    arguments: object,
    schema: Mapping[str, object],
) -> dict[str, object]:
    """Normalize safe structural slips before JSON schema validation."""
    args: dict[str, object] = parse_mapping_like(arguments)
    wrapper_keys = ("arguments", "parameters", "args")
    if tool_name == "observe":
        args.pop("max_depth", None)
        args.pop("filters", None)
    else:
        pass
    for _ in range(2):
        unwrapped: dict[str, object] | None = None
        val_named = args[tool_name] if len(args) == 1 and tool_name in args else None
        val_wrap = None
        val_wrap = (
            next((args[wk] for wk in wrapper_keys if wk in args), None)
            if len(args) == 1
            else None
        )
        if isinstance(val_named, Mapping):
            unwrapped = {str(k): v for k, v in val_named.items()}
        elif isinstance(val_wrap, Mapping):
            unwrapped = {str(k): v for k, v in val_wrap.items()}
        elif isinstance(val_named, str) and val_named.strip().startswith("{"):
            try:
                parsed_named = json.loads(val_named)
            except json.JSONDecodeError:
                parsed_named = None
            if isinstance(parsed_named, dict):
                unwrapped = {str(k): v for k, v in parsed_named.items()}
            else:
                pass
        else:
            pass
        if unwrapped is None and len(args) == 1 and tool_name in args:
            req = schema.get("required")
            req_empty = not isinstance(req, list) or not req
            val_n = args[tool_name]
            if req_empty and not isinstance(val_n, Mapping):
                unwrapped = {}
            else:
                pass
        else:
            pass
        if unwrapped is not None:
            args = unwrapped
        else:
            break

    props_raw = schema.get("properties")
    props: dict[str, object] = (
        {str(k): v for k, v in props_raw.items()}
        if isinstance(props_raw, Mapping)
        else {}
    )
    if (
        "element_id" in props
        and "element_id" not in args
        and "element" in args
        and isinstance(args["element"], int)
        and not isinstance(args["element"], bool)
    ):
        args["element_id"] = args.pop("element")
    else:
        pass
    if tool_name == "observe":
        args.pop("max_depth", None)
        args.pop("filters", None)
    else:
        pass
    if "x" in props and "y" in props and ("x" not in args or "y" not in args):
        for ck in ("coordinate", "coordinates", "point", "position", "pos"):
            if ck in args:
                pt = parse_mapping_like(args[ck])
                px = pt.get("x")
                py = pt.get("y")
                if isinstance(px, (int, float)) and isinstance(py, (int, float)):
                    args["x"] = int(px)
                    args["y"] = int(py)
                else:
                    pass
            else:
                pass
    else:
        pass
    for prop_name, spec_raw in props.items():
        if isinstance(spec_raw, Mapping) and isinstance(spec_raw.get("enum"), list):
            cur_val = args.get(prop_name)
            if isinstance(cur_val, str) and cur_val not in spec_raw["enum"]:
                trimmed = cur_val.strip()
                if trimmed in spec_raw["enum"]:
                    args[prop_name] = trimmed
                else:
                    pass
            else:
                pass
        else:
            pass
    for text_key in ("value", "text"):
        if text_key in props and isinstance(args.get(text_key), str):
            val = str(args[text_key])
            if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
                try:
                    unq = json.loads(val)
                except (json.JSONDecodeError, ValueError):
                    unq = None
                if isinstance(unq, str):
                    val = unq
                else:
                    pass
            else:
                pass
            if "\n" not in val and "\\n" in val:
                val = (
                    val.replace("\\r\\n", "\n")
                    .replace("\\n", "\n")
                    .replace("\\t", "\t")
                )
            else:
                pass
            args[text_key] = val
        else:
            pass
    if (
        tool_name == "element_action"
        and isinstance(args.get("action"), str)
        and args["action"] in NON_VALUE_ELEMENT_ACTIONS
    ):
        args.pop("value", None)
    else:
        pass
    if schema.get("additionalProperties") is False and props:
        for k in list(args.keys()):
            if k not in props:
                args.pop(k, None)
            else:
                pass
    else:
        pass
    return args


def validate_parsed_tool_calls(
    calls: Sequence[tuple[str, dict[str, object]]],
    schemas: Mapping[str, Mapping[str, object]],
    default_observation_id: str | None = None,
    default_focused_element_id: int | None = None,
) -> tuple[list[tuple[str, str]], str | None]:
    """Validate and serialize tool calls; return compact retry hint on error."""
    if not calls:
        return [], None
    else:
        pass
    validated: list[tuple[str, str]] = []
    for name, raw_args in calls:
        schema = schemas.get(name)
        if schema is None:
            hint_schema = json.dumps(
                {k: schemas[k].get("type") for k in list(schemas)[:25]},
                ensure_ascii=False,
            )
            return [], (
                f"Unknown tool {name!r}. Valid tool names include: "
                f"{', '.join(sorted(schemas)[:24])}. Hint: {hint_schema[:400]}"
            )
        else:
            pass
        norm_args = normalize_tool_arguments(name, raw_args, schema)
        if (
            name == "element_action"
            and "element_id" not in norm_args
            and norm_args.get("action") == "set_value"
            and default_focused_element_id is not None
        ):
            norm_args["element_id"] = default_focused_element_id
        else:
            pass
        req_raw = schema.get("required")
        needs_obs_for_paged_observe = name == "observe" and (
            "cursor" in norm_args or "root_id" in norm_args
        )
        if default_observation_id and (
            (isinstance(req_raw, list) and "observation_id" in req_raw)
            or needs_obs_for_paged_observe
        ):
            norm_args["observation_id"] = default_observation_id
        else:
            pass
        err = validate_json_value(norm_args, schema, "$", 0)
        if err is not None:
            compact_schema = json.dumps(schema, ensure_ascii=False)
            if len(compact_schema) > 1100:
                compact_schema = compact_schema[:1100] + "..."
            else:
                pass
            return [], (
                f"Tool {name} arguments {json.dumps(raw_args, ensure_ascii=False)[:300]} "
                f"failed validation: {err}. Exact parameter schema for {name}: "
                f"{compact_schema}"
            )
        else:
            pass
        validated.append((name, json.dumps(norm_args, ensure_ascii=False)))
    return validated, None


SENTENCE_SPLIT_RE = re.compile(r"[^.!?\n]+[.!?]+(?:\s+|$)|[^\n]+\n|[^.!?\n]+$")


def sentence_chunks(text: str) -> list[str]:
    return [m.group(0) for m in SENTENCE_SPLIT_RE.finditer(text) if m.group(0).strip()]


OBS_ID_RE = re.compile(r'"observation_id"\s*:\s*"([^"]+)"')
FOCUSED_EDITABLE_LINE_RE = re.compile(
    r"^\s*-\s*\[(\d+)\]\s+\S+.*(?:\bfocused=true\b.*\beditable=true\b|\beditable=true\b.*\bfocused=true\b)",
    re.MULTILINE,
)
TOOL_NAME_IN_ERR_RE = re.compile(r"Tool ([A-Za-z0-9_]+) arguments")
TRAILING_JUNK_RE = re.compile(r"[^A-Za-z0-9_]+$")


def extract_latest_observation_id(state: SessionState) -> str | None:
    for rec in reversed(state.items):
        if rec.text:
            m = OBS_ID_RE.search(rec.text)
            if m is None:
                m = OBS_ID_RE.search(unwrap_tool_output_text(rec.text))
            else:
                pass
            if m:
                return m.group(1)
            else:
                pass
        else:
            pass
    return None


def extract_unique_focused_editable_element_id(state: SessionState) -> int | None:
    """Return element_id iff latest AX4 snapshot has exactly one focused editable node."""
    for rec in reversed(state.items):
        if rec.text:
            text = unwrap_tool_output_text(rec.text)
            if "# AX4 BEGIN" in text:
                matches = FOCUSED_EDITABLE_LINE_RE.findall(text)
                if len(matches) == 1:
                    return int(matches[0])
                else:
                    return None
            else:
                pass
        else:
            pass
    return None


def resolve_tool_name(raw_name: str, allowed_names: Sequence[str]) -> str:
    allowed = list(allowed_names)
    if raw_name in allowed:
        return raw_name
    else:
        pass
    stripped = TRAILING_JUNK_RE.sub("", raw_name.strip())
    if stripped in allowed:
        return stripped
    else:
        pass
    allowed_set = set(allowed)
    parts = [p for p in stripped.split("_") if p]
    if len(parts) >= 2 and parts[-1] == parts[-2]:
        stem = parts[0]
        if stem == "drag" and "drag_drop" in allowed_set:
            return "drag_drop"
        elif stem == "select" and "select_many" in allowed_set:
            return "select_many"
        elif "_".join(parts[:2]) in allowed_set:
            return "_".join(parts[:2])
        elif stem in allowed_set:
            return stem
        else:
            pass
    else:
        pass
    lower_map = {name.lower(): name for name in allowed}
    if raw_name.lower() in lower_map:
        return lower_map[raw_name.lower()]
    elif stripped.lower() in lower_map:
        return lower_map[stripped.lower()]
    else:
        pass
    prefix_matches = [
        a
        for a in allowed
        if stripped.startswith(a + "_") or stripped.startswith(a + ".")
    ]
    if prefix_matches:
        prefix_matches.sort(key=len, reverse=True)
        return prefix_matches[0]
    else:
        pass
    close = difflib.get_close_matches(raw_name, sorted(allowed), n=1, cutoff=0.72)
    if close:
        return close[0]
    else:
        return raw_name


def example_value_for_type(
    param_name: str,
    spec: Mapping[str, object],
    default_observation_id: str | None = None,
) -> str:
    t = spec.get("type")
    if t == "integer":
        return "3"
    elif t == "number":
        return "1.0"
    elif t == "boolean":
        return "true"
    elif t == "array":
        return "[1, 2]"
    elif param_name == "observation_id":
        if default_observation_id:
            return default_observation_id
        else:
            return "COPY_observation_id_FROM_LATEST_AX_HEADER"
    elif param_name == "element_id":
        return "12"
    elif param_name == "action":
        return "press"
    elif param_name == "bundle_id":
        return "com.apple.Stickies"
    else:
        return "value"


def build_retry_feedback(
    error_text: str,
    schemas: Mapping[str, Mapping[str, object]],
    default_observation_id: str | None = None,
) -> str:
    reasons: list[str] = []
    if "missing required field" in error_text:
        reasons.append(
            "You omitted required parameter(s). Include EVERY required parameter explicitly."
        )
    else:
        pass
    if "additional property" in error_text:
        reasons.append(
            "You included parameter names that do not exist in the schema. Remove extra keys."
        )
    else:
        pass
    if "Malformed" in error_text or "markup" in error_text:
        reasons.append(
            "Your XML tool_call markup had wrong newlines or tags. Follow the exact template below."
        )
    else:
        pass
    if not reasons:
        reasons.append(
            "Fix argument types and required fields according to the schema."
        )
    else:
        pass

    tool_name = None
    m = TOOL_NAME_IN_ERR_RE.search(error_text)
    if m and m.group(1) in schemas:
        tool_name = m.group(1)
    else:
        for name in schemas:
            if name in error_text:
                tool_name = name
                break
            else:
                pass

    template_lines: list[str] = []
    if tool_name is not None and tool_name in schemas:
        schema = schemas[tool_name]
        req = schema.get("required")
        props = schema.get("properties")
        props_map = dict(props) if isinstance(props, Mapping) else {}
        keys: list[str] = []
        if isinstance(req, list) and req:
            keys = [str(k) for k in req]
        else:
            keys = list(props_map.keys())[:3]
        template_lines.append("<tool_call>")
        template_lines.append(f"<function={tool_name}>")
        for k in keys:
            spec_raw = props_map.get(k, {})
            spec = dict(spec_raw) if isinstance(spec_raw, Mapping) else {}
            ex = example_value_for_type(k, spec, default_observation_id)
            template_lines.append(f"<parameter={k}>")
            template_lines.append(ex)
            template_lines.append("</parameter>")
        template_lines.append("</function>")
        template_lines.append("</tool_call>")
    else:
        pass

    parts = [
        "INTERNAL VALIDATION FEEDBACK (not from user): Your previous tool call was rejected before execution.",
        f"Validation error: {error_text[:700]}",
        *reasons,
    ]
    if template_lines:
        parts.append("Exact required format and newlines for this tool:")
        parts.extend(template_lines)
    else:
        parts.append(
            "Choose a valid tool name from <tools> and use its exact schema parameters."
        )
    parts.append(
        "Output ONLY one corrected <tool_call> block now, with no spoken text."
    )
    return "\n".join(parts)


@dataclass(frozen=True, kw_only=True)
class StreamTokenIds:
    think_open: int
    think_close: int
    tool_open: int
    tool_close: int
    im_end: int
    endoftext: int


@dataclass(frozen=True, kw_only=True)
class ToolParseResult:
    name: str
    arguments: dict[str, object]


class TokenTextDecoder(Protocol):
    def __call__(self, token_ids: Sequence[int]) -> str: ...


class ToolTokenParser(Protocol):
    def __call__(self, token_ids: Sequence[int]) -> list[ToolParseResult]: ...


class Qwen4StreamParser:
    """Converts generated token IDs into TextSegment and ToolCallSegment items."""

    def __init__(
        self,
        ids: StreamTokenIds,
        decode_tokens: TokenTextDecoder,
        parse_tools: ToolTokenParser,
        reasoning_effort: str = "low",
    ) -> None:
        self.ids = ids
        self.decode_tokens = decode_tokens
        self.parse_tools = parse_tools
        self.in_think = reasoning_effort != "off"
        self.in_tool = False
        self.buf: list[int] = []
        self.emitted_chars = 0
        self.done = False
        self.finished_once = False
        self.tool_calls_emitted = 0
        self.invalid_drafts: list[str] = []
        self.text_parts: list[str] = []
        self.reasoning_token_ids: list[int] = []
        self.reasoning_token_count = 0
        self.monologue_cut = False
        self.raw_ids: list[int] = []

    def reasoning_text(self) -> str:
        if not self.reasoning_token_ids:
            return ""
        else:
            return self.decode_tokens(self.reasoning_token_ids).strip()

    def feed(self, token_id: int) -> list[StreamSegment]:
        self.raw_ids.append(int(token_id))
        if self.done:
            return []
        else:
            pass

        if token_id == self.ids.im_end or token_id == self.ids.endoftext:
            self.done = True
            return self.finish()
        elif self.in_think:
            if token_id == self.ids.think_close:
                self.in_think = False
            else:
                self.reasoning_token_count += 1
                self.reasoning_token_ids.append(int(token_id))
            return []
        elif token_id == self.ids.think_close:
            return []
        elif self.in_tool:
            if token_id == self.ids.tool_close:
                segments = self.close_tool()
                self.in_tool = False
                self.buf = []
                return segments
            else:
                self.buf.append(token_id)
                return []
        else:
            if token_id == self.ids.tool_open:
                segments = self.flush_text()
                self.in_tool = True
                self.buf = []
                return segments
            else:
                self.buf.append(token_id)
                return self.emit_safe_delta()

    def emit_safe_delta(self) -> list[StreamSegment]:
        if not self.buf:
            return []
        else:
            pass
        text = self.decode_tokens(self.buf)
        usable = text.rstrip(REPLACEMENT_CHAR)
        if len(usable) > self.emitted_chars:
            delta = usable[self.emitted_chars :]
            self.emitted_chars = len(usable)
            if delta:
                self.text_parts.append(delta)
                return [TextSegment(text=delta)]
            else:
                return []
        else:
            return []

    def flush_text(self) -> list[StreamSegment]:
        if not self.buf:
            return []
        else:
            pass
        text = self.decode_tokens(self.buf)
        remaining = text[self.emitted_chars :].rstrip(REPLACEMENT_CHAR)
        self.buf = []
        self.emitted_chars = 0
        if remaining:
            self.text_parts.append(remaining)
            return [TextSegment(text=remaining)]
        else:
            return []

    def close_tool(self) -> list[StreamSegment]:
        try:
            results = self.parse_tools(list(self.buf))
        except (ValueError, KeyError, TypeError) as exc:
            self.invalid_drafts.append(f"tool_parse_error:{exc}"[:240])
            return []
        if not results:
            self.invalid_drafts.append("tool_parse_empty")
            return []
        else:
            pass
        segments: list[StreamSegment] = []
        for item in results:
            if not item.name:
                self.invalid_drafts.append("tool_empty_name")
            else:
                arguments_json = json.dumps(item.arguments, ensure_ascii=False)
                segments.append(
                    ToolCallSegment(name=item.name, arguments_json=arguments_json)
                )
                self.tool_calls_emitted += 1
        return segments

    def finish(self) -> list[StreamSegment]:
        if self.finished_once:
            return []
        else:
            pass
        self.finished_once = True
        self.done = True
        if self.in_tool:
            self.invalid_drafts.append(
                "unclosed_tool_body:" + self.decode_tokens(self.buf)[:160]
            )
            self.in_tool = False
            self.buf = []
            return []
        elif self.in_think:
            self.in_think = False
            self.buf = []
            return []
        else:
            return self.flush_text()


LENIENT_TOOLCALL_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[A-Za-z0-9_.-]+)\s*>\s*"
    r"(?P<body>.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
LENIENT_PARAM_RE = re.compile(
    r"<parameter=(?P<key>[A-Za-z0-9_.-]+)(?:\s*>|\s*\n)\s*(?P<value>.*?)\s*</parameter>",
    re.DOTALL,
)


def parse_tool_body_lenient(
    inner_text: str, wrapper_text: str
) -> list[ToolParseResult]:
    """Fallback tool-call parser tolerant of omitted newlines around tags."""
    raw = "<tool_call>" + inner_text + "</tool_call>"
    m = LENIENT_TOOLCALL_RE.fullmatch(raw) or LENIENT_TOOLCALL_RE.search(wrapper_text)
    if m is None:
        raise ValueError("lenient tool-call markup mismatch")
    else:
        pass
    body = m.group("body")
    args: dict[str, object] = {}
    for pm in LENIENT_PARAM_RE.finditer(body):
        key = pm.group("key")
        val = pm.group("value").strip()
        try:
            args[key] = json.loads(val)
        except (json.JSONDecodeError, ValueError):
            args[key] = val
    name = m.group("name").strip()
    if not name:
        raise ValueError("empty function name")
    else:
        pass
    return [ToolParseResult(name=name, arguments=args)]


PROMPT_TOOL_DESCRIPTIONS: dict[str, str] = {
    "observe": "Capture a fresh accessibility tree snapshot. Call with empty body.",
    "element_action": "Act on element_id (REQUIRED first) from latest snapshot (press, focus, or set_value with value).",
    "scroll_element": "Scroll element_id container by native pages.",
    "select_many": "Select a set of elements.",
    "select_text_range": "Select a character range in a text element.",
    "read_element_text": "Read text content of an element.",
    "read_selection": "Read currently selected text.",
    "drag_drop": "Drag from a source to a target.",
    "click": "Left click at screen x,y coordinates.",
    "double_click": "Double click at screen x,y coordinates.",
    "right_click": "Right click at screen x,y coordinates.",
    "move_pointer": "Move pointer to screen x,y.",
    "drag": "Drag between screen positions.",
    "scroll": "Scroll at screen position.",
    "type_text": "Type text into the currently focused control.",
    "press_key": 'Press key with optional modifiers array (such as ["cmd"]).',
    "activate_app": "Activate an application by bundle_id.",
    "open_file": "Open an existing file by absolute path.",
    "say": "Send text to speech channel; prefer native speech for answers.",
    "finish_task": "Declare task completion with empty body.",
}


def build_model_facing_tools(
    tools: Sequence[dict[str, object]],
    runtime_bound_param: str = "observation_id",
) -> list[dict[str, object]]:
    """Strip runtime-bound handle params from prompt schema to save decode tokens.

    Wire echo and server-side final validation keep full original schemas; the
    runtime fills the bound param from latest session observation at commit.
    """
    norm = normalize_chat_tools(tools)
    out: list[dict[str, object]] = []
    for tool in norm:
        fn_raw = tool.get("function")
        fn = dict(fn_raw) if isinstance(fn_raw, dict) else {}
        fn_name = str(fn.get("name") or "")
        if fn_name in PROMPT_TOOL_DESCRIPTIONS:
            fn["description"] = PROMPT_TOOL_DESCRIPTIONS[fn_name]
        else:
            raw_desc = str(fn.get("description") or "")
            parts = [
                s
                for s in raw_desc.split(". ")
                if "re-observe" not in s.lower()
                and "writable attributes" not in s.lower()
            ]
            fn["description"] = (parts[0][:160] if parts else raw_desc[:120]) or "Tool."
        params_raw = fn.get("parameters")
        params = (
            dict(params_raw) if isinstance(params_raw, dict) else {"type": "object"}
        )
        props_raw = params.get("properties")
        req_raw = params.get("required")
        props = dict(props_raw) if isinstance(props_raw, dict) else {}
        props.pop(runtime_bound_param, None)
        params["properties"] = props
        if fn.get("name") == "observe":
            props.pop("max_depth", None)
            props.pop("filters", None)
        else:
            pass
        if isinstance(req_raw, list):
            hidden = {runtime_bound_param}
            if fn.get("name") == "observe":
                hidden.update(("max_depth", "filters"))
            else:
                pass
            params["required"] = [r for r in req_raw if r not in hidden]
        else:
            pass
        fn["parameters"] = params
        out.append({"type": "function", "function": fn})
    return out


def repair_tool_call_by_args(
    name: str, args: dict[str, object]
) -> tuple[str, dict[str, object]]:
    """Zero-token tool target repair based on unmistakable argument shapes."""
    element_val = args.get("element_id", args.get("element"))
    has_xy = "x" in args or "y" in args
    if name == "drag" and ("source_id" in args or "target_id" in args):
        return "drag_drop", dict(args)
    elif (
        name == "element_action"
        and "element_id" not in args
        and "element" not in args
        and "screen_id" in args
        and has_xy
    ):
        repaired_click: dict[str, object] = {}
        for ck in ("screen_id", "x", "y"):
            if ck in args:
                repaired_click[ck] = args[ck]
            else:
                pass
        return "click", repaired_click
    elif (
        name in ("click", "double_click", "execute", "perform", "act", "element_act")
        and isinstance(element_val, int)
        and not isinstance(element_val, bool)
        and not has_xy
    ):
        repaired: dict[str, object] = {"element_id": element_val}
        if isinstance(args.get("value"), str):
            repaired["action"] = "set_value"
            repaired["value"] = args["value"]
        else:
            raw_act = args.get("action")
            repaired["action"] = (
                raw_act.strip()
                if isinstance(raw_act, str) and raw_act.strip()
                else "press"
            )
        return "element_action", repaired
    elif name == "element_action" and not has_xy:
        fixed = dict(args)
        if (
            "element_id" not in fixed
            and isinstance(element_val, int)
            and not isinstance(element_val, bool)
        ):
            fixed["element_id"] = element_val
        else:
            pass
        cur_act = fixed.get("action")
        act_str = cur_act.strip() if isinstance(cur_act, str) else ""
        if (
            "element_id" not in fixed
            and act_str in ("type", "type_text")
            and isinstance(fixed.get("text", fixed.get("value")), str)
        ):
            text_val = fixed.get("text", fixed.get("value"))
            return "type_text", {"text": str(text_val)}
        else:
            pass
        act_empty = not act_str
        if act_str == "click":
            fixed["action"] = "press"
        elif isinstance(fixed.get("value"), str) and (act_empty or cur_act == "focus"):
            fixed["action"] = "set_value"
        elif act_empty and isinstance(element_val, int):
            fixed["action"] = "press"
        else:
            pass
        return "element_action", fixed
    else:
        return name, args
