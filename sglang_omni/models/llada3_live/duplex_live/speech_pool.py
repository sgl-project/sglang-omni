"""Route isolated speech streams to bounded slots across speech workers."""

import asyncio
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse


class SpeechPool:
    def __init__(self, client, urls):
        self.client, self.urls = client, urls
        self.routes = {}
        self.lock = asyncio.Lock()
        self.cleanup = set()

    async def worker_health(self, url):
        try:
            response = await self.client.get(url + "/health", timeout=3)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError:
            return {"ready": False}

    async def health(self):
        states = await asyncio.gather(*(self.worker_health(url) for url in self.urls))
        live = [h for h in states if h.get("ready")]
        workers = [
            dict(
                worker=i,
                ready=h.get("ready", False),
                active_slots=h.get("engine", {}).get("active_slots", 0),
                free_slots=h.get("engine", {}).get("free_slots", 0),
            )
            for i, h in enumerate(states)
        ]
        if not live:
            return dict(ready=False, workers=workers)
        result = dict(live[0])
        engine = dict(result["engine"])
        for key in [
            "active_sessions",
            "active_slots",
            "free_slots",
            "total_steps",
            "total_prefills",
            "total_sessions",
            "total_eos",
            "frontend_active_sessions",
            "execution_failures",
        ]:
            engine[key] = sum(h["engine"].get(key, 0) for h in live)
        graphs = [h["engine"]["decode_cuda_graph"] for h in live]
        engine["decode_cuda_graph"] = dict(
            enabled=all(g["enabled"] for g in graphs),
            cached_graphs=sum(g["cached_graphs"] for g in graphs),
            failures=sum(g["failures"] for g in graphs),
        )
        slots = engine["active_slots"] + engine["free_slots"]
        engine["pool_utilization"] = engine["active_slots"] / slots if slots else 0
        result.update(
            engine=engine,
            active=len(self.routes),
            workers=workers,
            synthesis_slots=engine["active_slots"] + engine["free_slots"],
            worker_count=len(self.urls),
            ready_workers=len(live),
            scheduling="least occupied worker; bounded slots with isolated session state",
        )
        return result

    @staticmethod
    def checked(response):
        if not response.is_success:
            raise HTTPException(response.status_code, response.text)
        return response.json()

    async def create(self, body):
        async with self.lock:
            states = await asyncio.gather(
                *(self.worker_health(url) for url in self.urls)
            )
            available = []
            for url, health in zip(self.urls, states):
                engine = health.get("engine", {})
                used = max(
                    sum(route == url for route in self.routes.values()),
                    engine.get("frontend_active_sessions", 0),
                )
                slots = engine.get("active_slots", 0) + engine.get("free_slots", 0)
                if health.get("ready") and used < slots:
                    available.append((used / slots, url))
            if available:
                _, url = min(available)
                response = await self.client.post(url + "/speech/streams", json=body)
                data = self.checked(response)
                self.routes[data["speech_id"]] = url
                return data
        raise HTTPException(429, "All independent TTS synthesis slots are in use")

    def route(self, rid):
        if rid not in self.routes:
            raise HTTPException(404, "unknown speech")
        return self.routes[rid]

    async def cancel(self, rid):
        url = self.routes.get(rid)
        if url is not None:
            try:
                response = await self.client.delete(f"{url}/speech/{rid}")
                self.checked(response)
            finally:
                async with self.lock:
                    self.routes.pop(rid, None)
        return {"cancel_requested": True}

    async def stream(self, rid, url):
        try:
            async with self.client.stream(
                "GET", f"{url}/speech/{rid}/events", timeout=None
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        yield line + "\n"
        finally:
            # A lost native client must not strand its worker. Keep cleanup
            # alive when Starlette cancels this streaming response task.
            task = asyncio.create_task(self.cancel(rid))
            self.cleanup.add(task)
            task.add_done_callback(self.cleanup.discard)
            await asyncio.shield(task)


@asynccontextmanager
async def lifespan(app):
    count = int(os.environ.get("DUPLEX_TTS_WORKERS", "4"))
    base = int(os.environ.get("DUPLEX_TTS_WORKER_BASE_PORT", "18901"))
    if not 1 <= count <= 8:
        raise ValueError("DUPLEX_TTS_WORKERS must be 1 through 8")
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        pool = SpeechPool(client, [f"http://127.0.0.1:{base+i}" for i in range(count)])
        app.state.pool = pool
        try:
            yield
        finally:
            await asyncio.gather(*(pool.cancel(rid) for rid in list(pool.routes)))
            if pool.cleanup:
                await asyncio.gather(*list(pool.cleanup))


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    value = await app.state.pool.health()
    return JSONResponse(value, status_code=200 if value["ready"] else 503)


@app.post("/speech/streams")
async def create(body: dict = Body(default={})):
    return await app.state.pool.create(body)


@app.post("/speech/{rid}/{operation}")
async def update(rid: str, operation: str, body: dict = Body(default={})):
    if operation not in {"tokens", "finish"}:
        raise HTTPException(404, "unknown operation")
    pool = app.state.pool
    response = await pool.client.post(
        f"{pool.route(rid)}/speech/{rid}/{operation}", json=body
    )
    return pool.checked(response)


@app.get("/speech/{rid}/events")
async def events(rid: str):
    pool = app.state.pool
    return StreamingResponse(
        pool.stream(rid, pool.route(rid)), media_type="application/x-ndjson"
    )


@app.delete("/speech/{rid}")
async def cancel(rid: str):
    return await app.state.pool.cancel(rid)
