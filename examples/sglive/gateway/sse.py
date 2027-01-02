"""Line framing for streamed model replies."""

from collections.abc import AsyncIterator


async def event_lines(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Split on CR and LF only. HTTPX also splits at Unicode separators inside JSON."""
    pending = bytearray()
    encoding = "utf-8-sig"
    async for chunk in chunks:
        for part in chunk.splitlines(keepends=True):
            pending.extend(part)
            if part.endswith((b"\r", b"\n")):
                text = pending.rstrip(b"\r\n").decode(encoding, errors="replace")
                encoding = "utf-8"
                pending.clear()
                if text:
                    yield text
                else:
                    pass
            else:
                pass
    tail = pending.decode(encoding, errors="replace")
    if tail:
        yield tail
    else:
        pass
