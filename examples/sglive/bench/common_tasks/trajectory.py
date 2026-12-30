"""Parallel-safe multimodal trajectory recording for common_tasks benchmark runs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

TRAJECTORY_SCHEMA = 1
DATA_IMAGE_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL | re.IGNORECASE
)
SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
URL_USERINFO_RE = re.compile(r"(https?://)[^/@\s\"'\\]*@")
URL_QUERY_RE = re.compile(r"(https?://[^?\s\"'\\]*)\?[^\s\"'\\]*")
IMAGE_EXT_BY_MIME: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def without_secrets(text: str) -> str:
    """The text without the login and the query of any web address in it."""
    text = URL_USERINFO_RE.sub(r"\1", text)
    return URL_QUERY_RE.sub(r"\1", text)


def atomic_write_bytes(target: Path, payload: bytes) -> None:
    temp_path = (
        target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        temp_path.write_bytes(payload)
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def prepare_record_dir(record_dir: Path) -> None:
    """Create trajectory directories and verify writability before launching workers."""
    images_dir = record_dir / "images"
    episodes_dir = record_dir / "episodes"
    images_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)
    probe = episodes_dir / f".write_probe.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        probe.write_bytes(b"")
    finally:
        probe.unlink(missing_ok=True)


def save_image_bytes(raw: bytes, media_type: str, images_dir: Path) -> tuple[str, str]:
    """Store image bytes by SHA-256 prefix using atomic rename for parallel workers."""
    digest_hex = hashlib.sha256(raw).hexdigest()
    extension = IMAGE_EXT_BY_MIME.get(media_type.lower(), ".bin")
    filename = f"{digest_hex[:16]}{extension}"
    target = images_dir / filename
    if not target.exists():
        try:
            atomic_write_bytes(target, raw)
        except PermissionError:
            if not target.exists():
                raise
    return f"images/{filename}", digest_hex


def decode_base64(encoded: str) -> bytes | None:
    compact = "".join(encoded.split())
    if not compact:
        return None
    try:
        return base64.b64decode(compact, validate=True)
    except ValueError:
        return None


def externalize_part(part: object, images_dir: Path, seen_digests: set[str]) -> object:
    if not isinstance(part, dict):
        return part
    part_type = part.get("type")
    if part_type == "text" and isinstance(part.get("text"), str):
        return {**part, "text": without_secrets(part["text"])}
    if part_type == "image_url":
        image_url = part.get("image_url")
        raw_url = (
            image_url.get("url")
            if isinstance(image_url, dict)
            else image_url if isinstance(image_url, str) else None
        )
        if not isinstance(raw_url, str):
            return dict(part)
        match = DATA_IMAGE_RE.match(raw_url)
        if match is None:
            scrubbed = without_secrets(raw_url)
            if isinstance(image_url, dict):
                return {**part, "image_url": {**image_url, "url": scrubbed}}
            return {**part, "image_url": scrubbed}
        media_type, encoded = match.group(1), match.group(2)
        decoded = decode_base64(encoded)
        if decoded is None:
            return dict(part)
        rel_path, digest_hex = save_image_bytes(decoded, media_type, images_dir)
        seen_digests.add(digest_hex)
        updated_url: object = (
            {**image_url, "url": rel_path} if isinstance(image_url, dict) else rel_path
        )
        return {
            **part,
            "image_url": updated_url,
            "media_type": media_type.lower(),
            "sha256": digest_hex,
        }
    if part_type == "image":
        source = part.get("source")
        if not isinstance(source, dict):
            return dict(part)
        if source.get("type") == "base64" and isinstance(source.get("data"), str):
            media_type = str(source.get("media_type") or "image/png")
            decoded = decode_base64(source["data"])
            if decoded is None:
                return dict(part)
            rel_path, digest_hex = save_image_bytes(decoded, media_type, images_dir)
            seen_digests.add(digest_hex)
            updated_source = {
                key: value for key, value in source.items() if key != "data"
            }
            updated_source["path"] = rel_path
            updated_source["sha256"] = digest_hex
            return {**part, "source": updated_source}
        if source.get("type") == "url" and isinstance(source.get("url"), str):
            return {
                **part,
                "source": {**source, "url": without_secrets(source["url"])},
            }
        return dict(part)
    return dict(part)


def externalize_messages(
    messages: list[object], images_dir: Path
) -> tuple[list[object], set[str]]:
    """Return a copy of OpenAI/Anthropic messages with base64 images saved to disk."""
    seen_digests: set[str] = set()
    cleaned: list[object] = []
    for message in messages:
        if not isinstance(message, dict):
            cleaned.append(message)
            continue
        content = message.get("content")
        if isinstance(content, str):
            cleaned.append({**message, "content": without_secrets(content)})
        elif isinstance(content, list):
            cleaned.append(
                {
                    **message,
                    "content": [
                        externalize_part(part, images_dir, seen_digests)
                        for part in content
                    ],
                }
            )
        else:
            cleaned.append(dict(message))
    return cleaned, seen_digests


def safe_segment(value: str) -> str:
    cleaned = SAFE_SEGMENT_RE.sub("_", value).strip("._")
    return cleaned or "run"


def write_trajectory(
    record_dir: Path,
    row: dict[str, object],
    captured_requests: dict[int, dict[str, object]],
    *,
    task_id: str,
    family: str,
    tags: list[str],
    language: str,
    min_actions: int,
    run_index: int,
    session: str | None,
    variant: str,
) -> str:
    """Persist one parallel-safe episode JSON with deduplicated external screenshots."""
    images_dir = record_dir / "images"
    episodes_dir = record_dir / "episodes"
    images_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)

    unique_digests: set[str] = set()
    recorded_calls: list[dict[str, object]] = []
    raw_calls = row.get("calls")
    if isinstance(raw_calls, list):
        for call in raw_calls:
            if not isinstance(call, dict):
                continue
            call_copy = {
                key: value for key, value in call.items() if key != "_capture_seq"
            }
            capture_index = call.get("_capture_seq")
            if isinstance(capture_index, int) and capture_index in captured_requests:
                request_data = captured_requests[capture_index]
                raw_messages = request_data.get("messages")
                if isinstance(raw_messages, list):
                    messages, digests = externalize_messages(raw_messages, images_dir)
                    call_copy["messages"] = messages
                    unique_digests.update(digests)
                for field in ("tools", "tool_choice"):
                    if field in request_data:
                        call_copy[field] = request_data[field]
            recorded_calls.append(call_copy)

    payload: dict[str, object] = {
        "trajectory_schema": TRAJECTORY_SCHEMA,
        "variant": variant,
        "task": task_id,
        "family": family,
        "tags": tags,
        "language": language,
        "run": run_index,
        "session": session,
        "min_actions": min_actions,
        "ok": row.get("ok"),
        "state_ok": row.get("state_ok"),
        "note": row.get("note"),
        "error": row.get("error"),
        "ending": row.get("ending"),
        "answer": row.get("answer"),
        "first_action_ms": row.get("first_action_ms"),
        "total_ms": row.get("total_ms"),
        "action_count": row.get("action_count"),
        "actions": row.get("actions"),
        "requests": row.get("requests"),
        "confirmations": row.get("confirmations"),
        "questions": row.get("questions"),
        "interrupt_to_stop_ms": row.get("interrupt_to_stop_ms"),
        "page_problems": row.get("page_problems"),
        "earlier_tasks": row.get("earlier_tasks"),
        "unique_images": len(unique_digests),
        "events": row.get("events"),
        "calls": recorded_calls,
    }

    session_part = f"__s{safe_segment(session)}" if session else ""
    filename = (
        f"{safe_segment(task_id)}__run{run_index}{session_part}"
        f"__{uuid.uuid4().hex[:8]}.json"
    )
    target = episodes_dir / filename
    serialized = without_secrets(
        json.dumps(payload, ensure_ascii=False, default=str)
    ).encode("utf-8")
    atomic_write_bytes(target, serialized)
    return f"episodes/{filename}"
