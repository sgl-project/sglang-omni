"""HTTP adapter for the selected streaming speech implementation."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from .thinker_api import ATTRIBUTES
from .mtp_speech import MTPSpeech
from .talker_instruct import PRIORITIES

speech = None


@asynccontextmanager
async def lifespan(app):
    global speech
    if os.getenv("DUPLEX_TTS_BACKEND", "mtp") != "mtp":
        raise ValueError("Only the MTP speech backend is supported")
    speech = MTPSpeech()
    try:
        await speech.start()
        yield
    finally:
        await speech.stop()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return speech.health()


def job(rid):
    j = speech.jobs.get(rid)
    if j is None:
        raise HTTPException(404, "unknown speech")
    return j


@app.post("/speech/streams")
async def create(body: dict = Body(default={})):
    if body.get("speaker", speech.speaker) != speech.speaker:
        raise HTTPException(422, f"this delivery supports {speech.speaker}")
    if body.get("text"):
        raise HTTPException(422, "mapped TTS requires LLaDA-Live token IDs")
    language = body.get("language", "chinese")
    if language not in {"chinese", "english"}:
        raise HTTPException(422, "language must be chinese or english")
    attributes = body.get("attributes", [])
    if not isinstance(attributes, list) or any(
        not isinstance(a, str) or a not in {*ATTRIBUTES, *PRIORITIES}
        for a in attributes
    ):
        raise HTTPException(422, "unsupported paralanguage attributes")
    j = await speech.create(language, attributes)
    return {"speech_id": j.id}


@app.post("/speech/{rid}/tokens")
async def tokens(rid: str, body: dict = Body(...)):
    j = job(rid)
    ids = body.get("token_ids")
    if not j.mapped or not isinstance(ids, list) or not 1 <= len(ids) <= 128:
        raise HTTPException(422, "expected 1 to 128 ordinary LLaDA-Live token IDs")
    async with j.lock:
        if j.input_done or j.done:
            raise HTTPException(409, "speech input already closed")
        try:
            await j.mapped.push(ids)
        except (ValueError, TypeError) as error:
            raise HTTPException(422, str(error)) from error
    return {"accepted_tokens": len(ids)}


@app.post("/speech/{rid}/finish")
async def finish(rid: str):
    j = job(rid)
    async with j.lock:
        if not j.input_done and not j.done:
            j.input_done = True
            await j.mapped.finish()
    return {
        "finished_input": True,
        "mapping": {
            "input_tokens": j.mapped.stream.input_tokens,
            "output_tokens": j.mapped.output_tokens,
            "packets": j.mapped.packet_count,
            "drained": j.mapped.stream.drained,
        },
    }


@app.get("/speech/{rid}/events")
async def events(rid: str, request: Request):
    j = job(rid)

    async def stream():
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    e = await asyncio.wait_for(j.events.get(), 0.5)
                except asyncio.TimeoutError:
                    if j.done:
                        return
                    continue
                yield json.dumps(e, ensure_ascii=False) + "\n"
                if e["type"] in {"done", "cancelled", "error"}:
                    return
        finally:
            await speech.close_stream(rid)

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.delete("/speech/{rid}")
async def cancel(rid: str):
    await speech.cancel(rid)
    return {"cancel_requested": True}
