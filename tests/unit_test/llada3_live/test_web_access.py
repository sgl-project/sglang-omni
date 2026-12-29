"""Check direct HTTP/WebSocket entry without starting GPU inference."""

import json

import httpx
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

with tempfile.TemporaryDirectory(prefix="duplex-web-access-") as temporary:
    root = Path(temporary)
    with patch.dict(
        os.environ,
        {
            "DUPLEX_RECORDING_MODE": "server",
            "DUPLEX_RECORDINGS_DIR": str(root / "recordings"),
            "DUPLEX_UI_PUBLIC_BASE": "https://duplex.test/proxy/test/",
        },
    ):
        from duplex_live.web_gateway import BACKEND, app, application

        with TestClient(application, base_url="https://duplex.test") as client:
            rid = "a" * 32
            audio = b"OggS synthetic recording fixture"
            recordings = root / "recordings"
            (recordings / (rid + ".ogg")).write_bytes(audio)
            (recordings / (rid + ".json")).write_text(
                json.dumps(
                    dict(
                        id=rid,
                        content_type="audio/ogg",
                        filename="test.ogg",
                        started_at=1,
                    )
                )
            )
            for prefix in ["", "/proxy/test"]:
                response = client.get(prefix + "/")
                assert response.status_code == 200
                assert 'id="chunk"' not in response.text
                assert 'id="language"' in response.text
                assert client.get(prefix + "/static/i18n.js").status_code == 200
                assert client.get(prefix + "/static/call.js").status_code == 200
                assert client.get(prefix + "/static/../playback.py").status_code == 404
                assert "accessDialog" not in response.text
                assert 'id="backend"' in response.text
                assert "your-model" not in response.text
                assert "set-cookie" not in response.headers
                policy = response.headers["content-security-policy"]
                assert "connect-src 'self' wss://duplex.test;" in policy
                response = client.get(prefix + "/api/recordings")
                assert response.status_code == 200 and response.json()["total"] == 1
                response = client.get(prefix + f"/api/recordings/{rid}/audio")
                assert response.status_code == 200 and response.content == audio
                response = client.get(
                    prefix + f"/api/recordings/{rid}/audio?download=true"
                )
                assert response.headers["content-disposition"].startswith("attachment")
                assert client.post(prefix + "/api/login", json={}).status_code == 404
                with client.websocket_connect(
                    prefix + "/api/conversation",
                    headers={"Origin": "https://duplex.test"},
                ) as ws:
                    ws.send_json({"type": "invalid"})
                    assert ws.receive_json()["type"] == "error"
            try:
                with client.websocket_connect(
                    "/api/conversation", headers={"Origin": "https://unrelated.test"}
                ):
                    raise AssertionError("Unrelated WebSocket origin was accepted")
            except WebSocketDisconnect as error:
                assert error.code == 1008
            cookbook = (
                Path(__file__).resolve().parents[1] / "docs/cookbook/llada_live.md"
            )
            sample = next(
                line
                for line in cookbook.read_text().splitlines()
                if line.startswith('{"type":"start"')
            )
            for payload in (
                json.loads(sample),
                {"type": "start"},
                {"type": "start", "backend_model": "unknown-model"},
            ):
                with patch.object(
                    app.state.native,
                    "post",
                    return_value=httpx.Response(422, json={"detail": "test boundary"}),
                ) as post:
                    with client.websocket_connect(
                        "/api/conversation", headers={"Origin": "https://duplex.test"}
                    ) as ws:
                        ws.send_json(payload)
                        assert ws.receive_json()["type"] == "error"
                    if "backend_model" in payload:
                        post.assert_not_called()
                    else:
                        post.assert_awaited_once()
                        assert (
                            post.call_args.kwargs["json"]["backend_model"]
                            == BACKEND["model"]
                        )
                        assert (
                            post.call_args.kwargs["json"]["delegation_mode"]
                            == "preview"
                        )
        for mode in ("off", "local"):
            private = root / mode
            with patch.dict(
                os.environ,
                DUPLEX_RECORDING_MODE=mode,
                DUPLEX_RECORDINGS_DIR=str(private),
            ):
                with TestClient(application, base_url="https://duplex.test") as client:
                    assert app.state.recording_mode == mode
                    assert client.get("/api/recordings").status_code == 404
                    assert client.get(f"/api/recordings/{rid}/audio").status_code == 404
                    assert (
                        client.put(
                            f"/api/recordings/{rid}",
                            content=audio,
                            headers={
                                "X-Recording-Started-Ms": "1",
                                "X-Recording-Duration-Ms": "100",
                            },
                        ).status_code
                        == 404
                    )
                    assert not private.exists()

print("WEB_ACCESS_PASS: no cookie, login, or key; origin validation retained")
