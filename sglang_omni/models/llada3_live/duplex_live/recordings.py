"""Durable completed-call recordings, published only after upload finishes."""

import asyncio
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anyio
from fastapi import HTTPException

FORMATS = {"audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg"}
MAX_BYTES = 512 * 1024 * 1024


class RecordingStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.uploads = self.root / ".uploads"
        self.uploads.mkdir(exist_ok=True, mode=0o700)
        self.uploads.chmod(0o700)
        self.commit_lock = asyncio.Lock()

    def metadata_path(self, rid):
        if not re.fullmatch(r"[0-9a-f]{32}", rid):
            raise HTTPException(404, "通话录音不存在。")
        return self.root / (rid + ".json")

    def get(self, rid):
        path = self.metadata_path(rid)
        if not path.is_file():
            raise HTTPException(404, "通话录音不存在。")
        return json.loads(path.read_text())

    def audio_path(self, item):
        return self.root / (item["id"] + "." + FORMATS[item["content_type"]])

    def list(self, offset, limit):
        rows = [json.loads(p.read_text()) for p in self.root.glob("*.json")]
        rows.sort(key=lambda r: (r["started_at"], r["id"]), reverse=True)
        return {
            "recordings": rows[offset : offset + limit],
            "next_offset": offset + limit if offset + limit < len(rows) else None,
            "total": len(rows),
        }

    async def save(self, rid, content_type, chunks, started_ms, duration_ms):
        metadata = self.metadata_path(rid)
        content_type = content_type.split(";", 1)[0].strip().lower()
        if content_type not in FORMATS:
            raise HTTPException(415, "仅支持 WebM、MP4/AAC 或 Ogg 通话录音。")
        if metadata.exists():
            return await asyncio.to_thread(self.get, rid)
        temporary = self.uploads / (uuid.uuid4().hex + ".part")
        size = 0
        prefix = b""
        try:
            async with await anyio.open_file(temporary, "wb") as f:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "单份通话录音不能超过 512 MiB。")
                    if len(prefix) < 32:
                        prefix = (prefix + chunk)[:32]
                    await f.write(chunk)
            valid = {
                "audio/webm": prefix.startswith(b"\x1aE\xdf\xa3"),
                "audio/mp4": prefix[4:8] == b"ftyp",
                "audio/ogg": prefix.startswith(b"OggS"),
            }[content_type]
            if not size or not valid:
                raise HTTPException(400, "录音内容为空或与音频格式不符。")
            stamp = datetime.fromtimestamp(started_ms / 1000, timezone.utc).strftime(
                "%Y%m%dT%H%M%SZ"
            )
            item = {
                "id": rid,
                "session_id": rid,
                "started_at": started_ms / 1000,
                "duration_ms": duration_ms,
                "bytes": size,
                "content_type": content_type,
                "filename": f"duplex-call-{stamp}.{FORMATS[content_type]}",
                "saved_at": time.time(),
            }
            async with self.commit_lock:
                if metadata.exists():
                    return await asyncio.to_thread(self.get, rid)
                await asyncio.to_thread(self._publish, temporary, metadata, item)
            return item
        finally:
            await asyncio.to_thread(temporary.unlink, missing_ok=True)

    def _publish(self, temporary, metadata, item):
        temporary.replace(self.audio_path(item))
        staged = metadata.with_suffix(".json.part")
        staged.write_text(json.dumps(item, ensure_ascii=False))
        staged.replace(metadata)
