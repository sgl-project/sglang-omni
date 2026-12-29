"""Direct upload, atomic publication, range playback and restart persistence."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import recordings
from duplex_live import web_gateway as gateway
from fastapi.testclient import TestClient


def main():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        os.environ["DUPLEX_RECORDING_MODE"] = "server"
        os.environ["DUPLEX_RECORDINGS_DIR"] = str(root / "archive")
        gateway.ROOT = root / "workspace"
        sessions = gateway.ROOT / "results/web_ui_sessions"
        sessions.mkdir(parents=True)
        rid, second = "a" * 32, "b" * 32
        for sid in [rid, second]:
            (sessions / (sid + ".json")).write_text("{}")
        payload = b"\x1aE\xdf\xa3" + bytes(range(256)) * 8
        headers = {
            "Content-Type": "audio/webm;codecs=opus",
            "X-Recording-Started-Ms": "1795570000000",
            "X-Recording-Duration-Ms": "2165",
        }
        with TestClient(gateway.app, base_url="https://testserver") as c:
            assert c.get("/api/recordings").status_code == 200
            assert c.get(f"/api/recordings/{rid}/audio").status_code == 404
            assert c.get("/api/recordings").json()["total"] == 0
            saved = c.put(f"/api/recordings/{rid}", headers=headers, content=payload)
            assert saved.status_code == 200, saved.text
            assert saved.json()["bytes"] == len(payload)
            retry = c.put(
                f"/api/recordings/{rid}", headers=headers, content=b"different"
            )
            assert retry.json() == saved.json(), "retry replaced published recording"
            audio = c.get(f"/api/recordings/{rid}/audio")
            assert audio.content == payload and audio.headers[
                "content-disposition"
            ].startswith("inline")
            ranged = c.get(
                f"/api/recordings/{rid}/audio", headers={"Range": "bytes=4-19"}
            )
            assert ranged.status_code == 206 and ranged.content == payload[4:20]
            assert (
                c.get(f"/api/recordings/{rid}/audio?download=true")
                .headers["content-disposition"]
                .startswith("attachment")
            )
            assert (
                c.put(
                    f"/api/recordings/{second}", headers=headers, content=b"bad"
                ).status_code
                == 400
            )
            assert c.get("/api/recordings").json()["total"] == 1
            assert not list((root / "archive/.uploads").iterdir())
            unsupported = {**headers, "Content-Type": "text/html"}
            assert (
                c.put(
                    f"/api/recordings/{second}", headers=unsupported, content=payload
                ).status_code
                == 415
            )
            recordings.MAX_BYTES = 100
            assert (
                c.put(
                    f"/api/recordings/{second}", headers=headers, content=payload
                ).status_code
                == 413
            )
            recordings.MAX_BYTES = 512 * 1024 * 1024
            assert (
                c.put(
                    f"/api/recordings/{'c' * 32}", headers=headers, content=payload
                ).status_code
                == 404
            )
            assert c.get("/api/recordings/not-a-session/audio").status_code == 404
            later = {**headers, "X-Recording-Started-Ms": "1795570010000"}
            assert (
                c.put(
                    f"/api/recordings/{second}", headers=later, content=payload
                ).status_code
                == 200
            )
            page = c.get("/api/recordings?limit=1").json()
            assert page["recordings"][0]["id"] == second and page["next_offset"] == 1
            assert (
                c.get("/api/recordings?offset=1&limit=1").json()["recordings"][0]["id"]
                == rid
            )
        # A fresh application lifespan reads the same durable metadata/audio.
        with TestClient(gateway.app, base_url="https://testserver") as c:
            assert c.get("/api/recordings").json()["total"] == 2
            assert c.get(f"/api/recordings/{rid}/audio").content == payload

        async def interrupted():
            store = recordings.RecordingStore(root / "interrupted")

            async def chunks():
                yield payload[:20]
                raise ConnectionError("client disconnected")

            try:
                await store.save(rid, "audio/webm", chunks(), 1795570000000, 2000)
            except ConnectionError:
                pass
            else:
                raise AssertionError("broken upload succeeded")
            assert store.list(0, 50)["total"] == 0
            assert not list(store.uploads.iterdir())

        asyncio.run(interrupted())
    print(
        "RECORDING_HISTORY_PASS: direct access, upload, retry, format/size bounds, range/attachment, pagination, fresh lifespan persistence, interrupted upload cleanup"
    )


main()
