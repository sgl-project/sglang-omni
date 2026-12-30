"""Map LLaDA-Live token IDs to Qwen tokens without losing partial UTF-8 bytes."""

from sglang_omni.models.llada3_live.duplex_live.router.qwen_chunk_router import (
    QwenChunkRouter,
)


class MappedTTS:
    def __init__(self, ingress_type, package):
        self.ingress_type = ingress_type
        self.router = QwenChunkRouter(package)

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
            else:
                pass
            if packet.is_final:
                await self.ingress.finish()
            else:
                pass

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
