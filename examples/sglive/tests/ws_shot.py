"""Saves the gateway's next screen frame. Usage: ws_shot.py WS OUT.jpg"""

import asyncio
import base64
import json
import pathlib
import sys

import websockets


async def main(url: str, out: str) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "frame":
                pathlib.Path(out).write_bytes(base64.b64decode(event["jpeg"]))
                return


asyncio.run(main(sys.argv[1], sys.argv[2]))
