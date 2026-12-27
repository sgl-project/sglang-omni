"""The external benchmarks without a model: their gateway and SkyBench are stand-ins, their page is a real browser's."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from external import livestage, skybench  # noqa: E402
from external.gateway_process import GatewayAddress, free_ports  # noqa: E402
from external.livestage import LiveStageRow, Trace, went_on  # noqa: E402
from external.skybench import SkyBenchRow  # noqa: E402
from playwright.async_api import async_playwright  # noqa: E402

CLIP_END = 3000
ENDED = {"type": "ended", "request": "skybench"}
PAGE = """<button disabled>Blue</button><button disabled>Red</button>
<script>window.events = [];
document.addEventListener('click', e => events.push([Date.now(), e.target.textContent]))</script>"""
FAKE_SKYBENCH = """
import json, pathlib, shlex, subprocess, sys
options = dict(zip(sys.argv[3::2], sys.argv[4::2]))
print("Page: about:blank", flush=True)
command = [part.replace("{prompt}", "Fill in the form") for part in shlex.split(options["--cmd"])]
code = subprocess.run(command).returncode
result = {"passed": False, "outcome": f"exit {code}", "seconds": 2.5, "checks": {"name": True, "phone": False}}
pathlib.Path(options["--out"], "sglive-1.json").write_text(json.dumps(result))
"""


@pytest.mark.parametrize(
    ("clicked_at", "button", "expected"),
    [
        (CLIP_END + livestage.REACTION_MILLISECONDS - 1, "Blue", False),
        (CLIP_END + livestage.REACTION_MILLISECONDS, "Blue", True),
        (CLIP_END + livestage.REACTION_MILLISECONDS, "Red", False),
    ],
)
def test_only_blue_clicks_after_the_reaction_time_count_as_going_on(
    clicked_at: int, button: str, expected: bool
) -> None:
    events = [(1500, "Blue"), (clicked_at, button)]
    trace = Trace(start=0, onset=2000, duration=1000, end=9100, events=events)
    assert went_on(trace) is expected


def test_only_a_measured_trial_that_began_counts_as_stopped() -> None:
    lines = livestage.summarize(
        [
            LiveStageRow(
                variant="a", run=1, trial="x", kind="barge_in", error="RuntimeError: x"
            ),
            LiveStageRow(variant="a", run=1, trial="y", kind="barge_in", went_on=False),
            LiveStageRow(variant="a", run=1, trial="z", kind="barge_in", went_on=None),
        ]
    )
    assert "stopped clicking 1/2, 1 never began, 1 errors" in lines[0]


@pytest.mark.parametrize(
    ("last_events", "error"),
    [
        ([{"type": "error", "message": "front"}, ENDED], None),
        (
            [{"type": "error", "message": "no model", "request": "skybench"}, ENDED],
            "no model",
        ),
        ([], "connection lost"),
    ],
)
def test_a_skybench_attempt_ends_with_its_request_and_reports_only_its_own_errors(
    tmp_path: Path, last_events: list[dict[str, str]], error: str | None
) -> None:
    (tmp_path / "skybench.py").write_text(FAKE_SKYBENCH)
    folder = tmp_path / "attempt"
    folder.mkdir()
    received = []

    async def gateway(socket: websockets.ServerConnection) -> None:
        received.append(json.loads(await socket.recv()))
        await socket.send(json.dumps({"type": "frame"}))
        await socket.send(
            json.dumps({"type": "confirm_request", "id": 7, "request": "skybench"})
        )
        received.append(json.loads(await socket.recv()))
        for event in last_events:
            await socket.send(json.dumps(event))
        if last_events:
            await socket.wait_closed()
        else:
            await socket.close(1011)

    async def attempt() -> SkyBenchRow:
        (browser_port,) = free_ports(1)
        row = SkyBenchRow(variant="a", run=1, challenge="jump-desk", seed=1)
        async with (
            async_playwright() as playwright,
            websockets.serve(gateway, "127.0.0.1", 0) as server,
        ):
            browser = await playwright.chromium.launch(
                args=[f"--remote-debugging-port={browser_port}"]
            )
            await browser.new_page()
            port = server.sockets[0].getsockname()[1]
            address = GatewayAddress(
                websocket_url=f"ws://127.0.0.1:{port}",
                browser_url=f"http://127.0.0.1:{browser_port}",
            )
            await skybench.attempt(tmp_path, folder, address, row)
            await browser.close()
        return row

    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            asyncio.run(asyncio.wait_for(attempt(), 30))
        return
    else:
        row = asyncio.run(asyncio.wait_for(attempt(), 30))
    assert received == [
        {"type": "text", "text": "Fill in the form", "id": "skybench"},
        {"type": "confirm", "id": 7, "ok": True},
    ]
    # SkyBench keeps waiting after exit code 0, up to its limit of ten minutes.
    assert row.outcome == f"exit {skybench.ENDED_WITHOUT_SAVING}"
    assert (row.right_field_count, row.wrong_fields) == (1, ["phone"])
    assert row.confirmation_count == 1


def test_the_clip_starts_at_its_offset_after_the_first_blue_click() -> None:
    sent = []

    async def send(chunk: bytes) -> None:
        sent.append(chunk)

    async def interrupt() -> Trace:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            await page.set_content(PAGE)
            microphone = livestage.Microphone(SimpleNamespace(send=send))
            stream = asyncio.create_task(microphone.stream())
            clicking = asyncio.create_task(page.click("text=Blue"))
            trace = await livestage.interrupt(
                page, microphone, b"\1\0" * 1600, b"\2\0" * 1600, offset_s=0.5
            )
            await clicking
            stream.cancel()
            await browser.close()
        return trace

    trace = asyncio.run(asyncio.wait_for(interrupt(), 30))
    ((clicked_at, button),) = trace.events
    assert button == "Blue"
    # LiveStage rejects a trial that is more than 300 ms off.
    assert abs(trace.onset - clicked_at - 500) < 300
    voiced = b"".join(sent).replace(b"\0", b"")
    assert voiced == b"\1" * 1600 + b"\2" * 1600
