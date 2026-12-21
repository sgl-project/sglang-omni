"""Replay repeated clicks on a local page with python -m bench.dialogue_replay [--channel chrome].

The experimental comparator searches for horizontal edges above and below the first click. Only the scorer reads the page state.
"""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

from gateway import executor
from gateway.executor import VIEWPORT, Executor, Tabs
from playwright.async_api import Page, async_playwright

PAGE = Path(__file__).resolve().parents[1] / "testpage" / "dialogue.html"
CASES = {
    "advance": (4, 4),
    "moving": (11, 11),
    "frozen": (4, 0),
    "still": (4, 0),
    "progress": (5, 5),
    "remove": (11, 4),
}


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

    async def answer(index: int) -> AsyncIterator[str]:
        if index == proposals:
            yield "done End of proposals"
        else:
            label = f"Panel {index}" if scenario == "remove" else "Panel"
            yield f"click {x} {y} {label}"

    with (
        patch.object(executor, "DIALOGUE_GUARD", guarded),
        patch.object(agent, "screenshot", wraps=agent.screenshot) as capture,
        patch.object(
            agent, "deltas", side_effect=[answer(i) for i in range(proposals + 1)]
        ),
    ):
        await agent.run("Advance the dialogue while it is present.")

    actions = [call.args[0] for call in events.await_args_list]
    receipts = sum(event["type"] == "action" for event in actions)
    final = actions[-1]["answer"]
    state = await page.evaluate("window.state")
    assert receipts == len(state["hits"])
    assert capture.await_count == receipts + 1
    assert actions[-1]["type"] == "done"
    passed = state["advances"] == expected and state["misses"] == 0
    if scenario == "still":
        passed = passed and receipts == 3 and final.startswith("Stuck:")
    elif scenario == "frozen":
        # Distant motion is ambiguous. Preserve the baseline when the panel
        # is static, since an external progress bar can change in the same way.
        passed = passed and receipts == proposals and final == "End of proposals"
    elif scenario == "remove":
        passed = passed and receipts == expected and final.startswith("Target changed")
    else:
        passed = passed and receipts == expected and final == "End of proposals"
    print(
        json.dumps(
            dict(
                scenario=scenario,
                shifted=shifted,
                screenshots=capture.await_count,
                guarded=guarded,
                receipts=receipts,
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
