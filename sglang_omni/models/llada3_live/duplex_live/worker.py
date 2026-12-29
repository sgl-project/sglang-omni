"""Pull-worker SDK. Configure trusted handler code; goals are data, never shell commands."""

import argparse
import asyncio
import importlib
from contextlib import asynccontextmanager
from pathlib import Path

import httpx


class Revoked(Exception):
    pass


class TaskContext:
    def __init__(self, client, task):
        self.backend_model = task.get("backend_model")
        self.client = client
        self.identity = {
            k: task[k] for k in ["session", "task_id", "revision", "lease"]
        }
        self.desired = "run"
        self.paused = False

    async def report(self, **update):
        r = await self.client.post("/backend/report", json=self.identity | update)
        if r.status_code == 409:
            heartbeat = await self.client.post("/backend/report", json=self.identity)
            if heartbeat.status_code == 409:
                raise Revoked("task revision or lease revoked")
            heartbeat.raise_for_status()
            self.desired = heartbeat.json()["desired"]
            return heartbeat.json() | {"applied": False}
        r.raise_for_status()
        self.desired = r.json()["desired"]
        return r.json() | {"applied": True}

    async def checkpoint(self):
        await self.report()
        while self.desired == "pause":
            if not self.paused:
                ack = await self.report(status="paused", message="后台已在安全点暂停。")
                self.paused = ack["applied"]
            await asyncio.sleep(0.25)
            await self.report()
        was_paused = self.paused
        self.paused = False
        if was_paused and self.desired == "run":
            await self.report(status="running", message="后台已确认恢复执行。")
        if self.desired == "cancel":
            await self.report(
                status="cancelled", message="后台已确认取消并停止后续执行。"
            )
            raise Revoked("cancelled")

    async def progress(self, message):
        await self.checkpoint()
        await self.report(status="running", message=message)


@asynccontextmanager
async def provider_pool():
    pool = {}
    try:
        yield pool
    finally:
        if pool.get("client"):
            await pool["client"].aclose()


async def run(args):
    module, name = args.handler.split(":", 1)
    handler = getattr(importlib.import_module(module), name)
    token = Path(args.key_file).read_text().strip()
    async with (
        provider_pool() as provider,
        httpx.AsyncClient(
            base_url=args.url, headers={"Authorization": "Bearer " + token}, timeout=15
        ) as client,
    ):
        while True:
            try:
                r = await client.post(
                    "/backend/claim", json={"worker": args.name, "wait": not args.once}
                )
                r.raise_for_status()
            except httpx.HTTPError as error:
                if (
                    isinstance(error, httpx.HTTPStatusError)
                    and error.response.status_code < 500
                    and error.response.status_code != 429
                ):
                    raise
                # A foreground restart or temporary overload must not kill all
                # idle workers. No leased operation has started at this point.
                await asyncio.sleep(0.5)
                continue
            task = r.json()["task"]
            if not task:
                if args.once:
                    return
                continue
            ctx = TaskContext(client, task)
            ctx.provider = provider
            try:
                # Handlers must checkpoint at <=5s intervals and before external side effects.
                await ctx.checkpoint()
                output = await handler(task["goal"], ctx)
                await ctx.checkpoint()
                if not isinstance(output, dict):
                    raise TypeError("handler must return a report dict")
                status = output.pop("status", "completed")
                if status not in {"completed", "waiting_user", "failed"}:
                    raise ValueError("invalid handler terminal status")
                while True:
                    await ctx.checkpoint()
                    ack = await ctx.report(status=status, **output)
                    if ack["applied"]:
                        break
            except Revoked:
                pass
            except Exception as e:
                try:
                    await ctx.report(status="failed", message=str(e))
                except Revoked:
                    pass
            if args.once:
                return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18892")
    p.add_argument("--key-file", default="config/worker.key")
    p.add_argument("--name", required=True)
    p.add_argument(
        "--handler", required=True, help="trusted Python module:async_function"
    )
    p.add_argument("--once", action="store_true")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
