"""Replay repeated clicks on a local page with python -m bench.dialogue_replay [--channel chrome].

The experimental comparator searches for horizontal edges above and below the first click. Only the scorer reads the page state.
"""

import argparse
import asyncio
import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

from gateway import executor
from gateway.executor import VIEWPORT, Executor, Tabs
from PIL import Image, ImageChops, ImageStat
from playwright.async_api import Page, async_playwright

PAGE = Path(__file__).resolve().parents[1] / "testpage" / "dialogue.html"
# Search for two long horizontal edges near the requested click, excluding the text line.
HALF_WIDTH = 120
SEARCH_HEIGHT = 120
MIN_DISTANCE = 16
MIN_CONTRAST = 50
CASES = {
    "advance": (4, 4),
    "moving": (11, 11),
    "frozen": (4, 0),
    "remove": (11, 4),
}


def difference(first: Image.Image, second: Image.Image) -> float:
    return ImageStat.Stat(ImageChops.difference(first, second)).mean[0]


def panel_bounds(
    frame: Image.Image, x: int, y: int
) -> tuple[int, int, int, int] | None:
    left, right = x - HALF_WIDTH, x + HALF_WIDTH
    if left < 0 or right > frame.width:
        return None
    band = frame.crop((left, 0, right, frame.height)).convert("L")
    # A letter changes only part of a row. A straight edge changes nearly all of it.
    rows = band.resize((1, frame.height), Image.Resampling.BOX).tobytes()
    edges = []
    for direction in (-1, 1):
        for offset in range(MIN_DISTANCE, SEARCH_HEIGHT):
            row = y + direction * offset
            if not 0 <= row < frame.height:
                break
            if abs(rows[row] - rows[row - direction]) >= MIN_CONTRAST:
                edges.append(row)
                break
    if len(edges) != 2:
        return None
    return left, edges[0], right, edges[1] + 1


async def replay(page: Page, scenario: str, guarded: bool, shifted: bool) -> bool:
    await page.goto(
        f"{PAGE.as_uri()}?scenario={scenario}" + ("&shift" if shifted else "")
    )
    x, y = (300, 700) if shifted else (500, 500)
    proposals, expected = CASES[scenario]
    events = AsyncMock()
    agent = Executor(
        "offline", "scripted", Tabs([page]), events, AsyncMock(return_value=False)
    )
    agent.may_act.set()
    capture = agent.screenshot
    allowed = agent.allowed
    original_compare = executor.looks_same
    bounds = None
    reference = None
    present = True
    observations: list[bool] = []
    regions: list[Image.Image] = []

    async def observe() -> bytes:
        nonlocal reference, bounds, present
        frame = await capture()
        with Image.open(io.BytesIO(frame)) as image:
            if not observations:
                bounds = panel_bounds(
                    image, round(x * image.width / 1000), round(y * image.height / 1000)
                )
            if bounds is not None:
                panel = image.crop(bounds).convert("L")
                width, height = panel.size
                edges = (
                    panel.crop((0, 0, width, 1)),
                    panel.crop((0, height - 1, width, height)),
                )
                if reference is None:
                    reference = edges
                present = any(
                    difference(a, b) < MIN_CONTRAST for a, b in zip(reference, edges)
                )
                regions.append(panel.crop((0, 2, width, height - 2)))
        observations.append(present)
        return frame

    def compare(current: bytes, previous: bytes) -> bool:
        if not guarded or not present or bounds is None:
            return original_compare(current, previous)
        return difference(regions[-1], regions[-2]) < 0.5

    async def check_target(action: dict, target, focus) -> bool:
        if guarded and not present:
            await events(
                {"type": "done", "answer": "Target changed. Review before retrying."}
            )
            return False
        return await allowed(action, target, focus)

    async def answer(index: int) -> AsyncIterator[str]:
        if index == proposals:
            yield "done End of proposals"
        else:
            label = f"Panel {index}" if scenario == "remove" else "Panel"
            yield f"click {x} {y} {label}"

    with (
        patch.object(agent, "screenshot", observe),
        patch.object(agent, "allowed", check_target),
        patch.object(
            agent, "deltas", side_effect=[answer(i) for i in range(proposals + 1)]
        ),
        patch.object(executor, "looks_same", compare),
    ):
        await agent.run("Advance the dialogue while it is present.")

    actions = [call.args[0] for call in events.await_args_list]
    receipts = sum(event["type"] == "action" for event in actions)
    final = actions[-1]["answer"]
    state = await page.evaluate("window.state")
    assert receipts == len(state["hits"])
    assert len(observations) == receipts + 1
    assert actions[-1]["type"] == "done"
    passed = state["advances"] == expected and state["misses"] == 0
    if scenario == "frozen":
        passed = passed and receipts == 3 and final.startswith("Stuck:")
    elif scenario == "remove":
        passed = passed and receipts == expected and final.startswith("Target changed")
    else:
        passed = passed and receipts == expected and final == "End of proposals"
    print(
        json.dumps(
            dict(
                scenario=scenario,
                shifted=shifted,
                bounds=bounds,
                guarded=guarded,
                receipts=receipts,
                panel_visible=observations,
                final=final,
                passed=passed,
                **state,
            )
        ),
        flush=True,
    )
    return passed


async def main(channel: str | None) -> None:
    if executor.DESKTOP or executor.STYLE == "tools":
        raise ValueError("Use browser mode and line actions")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel=channel)
        page = await browser.new_page(viewport=VIEWPORT)
        failures = []
        for shifted in (False, True):
            for guarded in (False, True):
                for scenario in CASES:
                    if not await replay(page, scenario, guarded, shifted):
                        failures.append((scenario, guarded, shifted))
        await browser.close()
        if any(guarded for _, guarded, _ in failures):
            raise SystemExit(f"Guarded regression: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel")
    asyncio.run(main(parser.parse_args().channel))
