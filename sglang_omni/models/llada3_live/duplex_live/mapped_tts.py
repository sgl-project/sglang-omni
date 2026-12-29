"""Map LLaDA-Live token IDs to Qwen tokens without losing partial UTF-8 bytes."""

import os
from pathlib import Path


def load_router():
    from .router.qwen_chunk_router import QwenChunkRouter

    return QwenChunkRouter(Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"]).parent / "router")


class MappedTTS:
    def __init__(self, ingress_type):
        self.ingress_type = ingress_type
        self.router = load_router()

    def session(self, engine, sid):
        return MappedInput(
            self.router.new_stream(),
            self.ingress_type(engine, sid, self.router.qwen_bytes),
        )


class MappedInput:
    def __init__(self, stream, ingress):
        self.stream, self.ingress = stream, ingress
        self.pending = []
        self.packet_count = 0
        self.output_tokens = 0

    async def drain(self):
        while (packet := self.stream.read()) is not None:
            self.packet_count += 1
            self.output_tokens += packet.text_length
            ids = list(packet.ids[: packet.text_length])
            if ids:
                await self.ingress.push(ids)
            if packet.is_final:
                await self.ingress.finish()

    async def push(self, ids):
        # Validate the entire request before changing the pending input.
        ids = [self.stream.assets.router._ordinary_id(i) for i in ids]
        self.pending.extend(ids)
        while len(self.pending) >= 5:
            part = self.pending[:5]
            self.stream.push(part)
            del self.pending[:5]
            await self.drain()

    async def finish(self):
        self.stream.push(self.pending, final=True)
        self.pending.clear()
        await self.drain()
