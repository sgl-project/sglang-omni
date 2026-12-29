"""Repair response envelopes while retaining answer text and source provenance."""

import json
import re
from urllib.parse import urlsplit

import jsonschema
from json_repair import repair_json

SCHEMA = {
    "type": "object",
    "required": ["status", "foreground_summary", "result"],
    "additionalProperties": False,
    "properties": {
        "status": {"type": "string", "enum": ["completed", "waiting_user"]},
        "foreground_summary": {"type": "string", "minLength": 1, "maxLength": 240},
        "result": {"type": "string", "minLength": 1, "maxLength": 10000},
    },
}


def response_parts(body):
    if not isinstance(body, dict):
        raise ValueError("backend response must be an object")
    messages, annotations, searches = [], [], []
    items = body.get("output", [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("backend response has invalid output items")
    for item in items:
        if item.get("type") == "web_search_call":
            searches.append(item)
        elif item.get("type") == "message":
            text = []
            for part in item.get("content", []):
                if part["type"] == "output_text":
                    text.append(part["text"])
                    annotations.extend(part.get("annotations", []))
            if text:
                messages.append("".join(text))
    return (messages[-1].strip() if messages else ""), annotations, searches


def spoken_summary(text, status):
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"https?://[^\s，。！？；）)]+", "", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)、]\s+)", "", text)
    text = re.sub(r"(?<!\w)(\*\*|__|~~)(\S(?:.*?\S)?)\1(?!\w)", r"\2", text)
    text = re.sub(r"`{1,3}", "", text)
    text = " ".join(text.split()).strip(" ，,；;：:")
    if len(text) > 240:
        end = max(text[:220].rfind(c) for c in ["。", "！", "？", ". ", "! ", "? "])
        text = text[: end + 1] if end >= 0 else ""
    return text or (
        "后台需要补充信息，请查看后台记录。"
        if status == "waiting_user"
        else "后台结果已返回，完整内容请查看后台记录。"
    )


def response_result(body, repairs=None, source_body=None, *, allow_plain=True):
    repairs = repairs if repairs is not None else []
    if not isinstance(body, dict) or body.get("status") != "completed":
        raise ValueError("backend response did not complete")
    output, annotations, searches = response_parts(body)
    if body.get("incomplete_details") is not None:
        raise ValueError("backend response reports incomplete output")
    if not output:
        raise ValueError("backend returned no final answer")
    if (
        output.startswith("```json") or output.startswith("```\n{")
    ) and output.endswith("```"):
        output = re.sub(r"^```(?:json)?\s*\n?", "", output)[:-3].strip()
        repairs.append("code_fence_removed")
    try:
        value = json.loads(output)
    except json.JSONDecodeError:
        value, log = repair_json(output, return_objects=True, logging=True)
        if any("closing quote" in item["text"].lower() for item in log):
            raise ValueError("backend JSON contains an unfinished string")
        if isinstance(value, dict):
            repairs.append("json_syntax_repaired")
        elif "{" in output or "[" in output or output.startswith("```"):
            raise ValueError(
                "backend structured output cannot be repaired unambiguously"
            )
        else:
            value = output
    if not isinstance(value, dict):
        if not allow_plain or isinstance(value, (list, bool)) or value is None:
            raise ValueError("backend returned an unsupported answer envelope")
        value = dict(
            status="completed", result=value if isinstance(value, str) else output
        )
        repairs.append("plain_answer_wrapped")
    result = value.get("result")
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        result = str(result)
        repairs.append("numeric_result_wrapped")
    if not isinstance(result, str) or not result.strip():
        raise ValueError("backend returned no usable result")
    status = value.get("status", "completed")
    if "status" not in value:
        repairs.append("status_added")
    summary = value.get("foreground_summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = spoken_summary(result, status)
        repairs.append("summary_generated")
    else:
        clean = spoken_summary(summary, status)
        if clean != summary:
            repairs.append("summary_sanitized")
        summary = clean
    reply = dict(status=status, result=result, foreground_summary=summary)
    if set(value) - set(reply):
        repairs.append("extra_fields_removed")
    jsonschema.validate(reply, SCHEMA)
    if source_body is not None:
        _, old_annotations, old_searches = response_parts(source_body)
        annotations += old_annotations
        searches = old_searches + searches
    sources = []
    for annotation in annotations:
        url = annotation.get("url", "")
        if annotation.get("type") == "url_citation" and urlsplit(url).scheme in {
            "http",
            "https",
        }:
            if not any(s["url"] == url for s in sources):
                sources.append(dict(url=url, title=annotation.get("title", url)))
    for search in searches:
        for source in search.get("action", {}).get("sources", []):
            url = source.get("url", "")
            if url and url in result and urlsplit(url).scheme in {"http", "https"}:
                if not any(s["url"] == url for s in sources):
                    sources.append(dict(url=url, title=source.get("title", url)))
    return reply, sources, searches
