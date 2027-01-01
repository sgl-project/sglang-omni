"""Plays a fixed Minesweeper board through the gateway and judges every click.

After the opening click in the bottom-left corner, every position on these boards has exactly one cell that can be proved safe, so each click is right or wrong whichever models are behind the gateway.

Usage: CDP_PORT=<the gateway's --cdp-port> minesweeper_run.py WS_URL BOARD MODE   with BOARD 0 (easy), 1 (medium) or 2 (hard) and MODE solo (one request, the model plays alone) or guided (one request per cell)
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import websockets
from playwright.async_api import async_playwright

PAGE = Path(__file__).parents[1] / "testpage" / "minesweeper.html"
CELLS = [column + row for row in "123456789" for column in "ABCDEFGHI"]
NEIGHBORS = {
    cell: {
        other
        for other in CELLS
        if other != cell
        and abs(ord(other[0]) - ord(cell[0])) <= 1
        and abs(int(other[1]) - int(cell[1])) <= 1
    }
    for cell in CELLS
}
OPENING = "A9"
# The mines of each board: easy, medium, hard. All take six clicks; only the reasoning differs.
BOARDS = [
    # One number at a time proves every cell.
    "A1 A7 B1 B2 C2 C3 D2 E2 E3 F3",
    # Two of the steps need two numbers compared.
    "A7 C9 G3 G4 G6 H2 H3 H4 I1 I2",
    # Three of the steps need cases to be ruled out or the remaining mines to be counted.
    "A6 C5 D9 E8 E9 F8 G7 G9 I8 I9",
]
MINES = 10
SOLO = (
    f"Play this Minesweeper board on your own until you win. Click {OPENING} first, "
    "then only cells that the numbers prove to be safe, one at a time. Do not ask me anything. "
    "Aim for speed: as soon as you have proved one cell safe, click it. Do not double-check it or analyse the rest of the board."
)
QUIET_S = 60


def safe_cells(numbers: dict[str, int]) -> set[str]:
    """The hidden cells that hold no mine in any layout that fits the visible numbers."""
    hidden = [cell for cell in CELLS if cell not in numbers]
    edge = [cell for cell in hidden if NEIGHBORS[cell] & numbers.keys()]
    inner = set(hidden) - set(edge)
    possible_mines: set[str] = set()

    def place(index: int, mines: set[str]) -> None:
        unplaced = set(edge[index:])
        for number in NEIGHBORS[edge[index - 1]] & numbers.keys() if index else ():
            missing = numbers[number] - len(NEIGHBORS[number] & mines)
            if not 0 <= missing <= len(NEIGHBORS[number] & unplaced):
                return
        if index < len(edge):
            place(index + 1, mines | {edge[index]})
            place(index + 1, mines)
        elif 0 <= MINES - len(mines) <= len(inner):
            possible_mines.update(mines)
            if len(mines) < MINES:
                possible_mines.update(inner)

    place(0, set())
    return set(hidden) - possible_mines


def wanted_cell(numbers: dict[str, int]) -> str:
    return min(safe_cells(numbers)) if numbers else OPENING


def mistake(written: str, hit: str, wanted: str) -> str:
    """Says whether a wrong click missed the cell the model named or hit the wrong cell it chose."""
    named = set(re.findall(r"(?<![A-Z0-9])[A-I][1-9](?![A-Z0-9])", written.upper()))
    if len(named) != 1:
        return f"UNCLEAR hit {hit}, not {wanted}"
    if named == {hit}:
        return f"CHOSE {hit}, not {wanted}"
    if named == {wanted}:
        return f"MISSED {wanted}, hit {hit}"
    return f"CHOSE {named.pop()}, not {wanted}, and MISSED it, hit {hit}"


async def main(url: str, board: str, mode: str) -> bool:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.connect_over_cdp(
            f"http://127.0.0.1:{os.environ['CDP_PORT']}"
        )
        page = browser.contexts[0].pages[0]
        await page.goto(PAGE.as_uri())
        await page.evaluate("mines => start(mines)", BOARDS[int(board)].split())
        async with websockets.connect(url, max_size=None) as ws:
            requests, judged, summary, model_ms = 0, 0, {}, 0.0
            names: list[str] = []
            since = time.time()

            async def ask(text: str) -> None:
                nonlocal requests, since
                requests, since = requests + 1, time.time()
                print(f">>> {text}", flush=True)
                await ws.send(json.dumps({"type": "text", "text": text}))

            async def judge() -> str:
                """Prints the clicks made since the last call; returns the verdict once there is one."""
                nonlocal judged, since
                clicks, outcome = await page.evaluate("[clicks, outcome]")
                for click, name in list(zip(clicks, names))[judged:]:
                    judged += 1
                    wanted = wanted_cell(click["visible"])
                    unasked = mode == "guided" and judged > requests
                    right = click["cell"] == wanted and not unasked
                    print(
                        f"step {judged}  {click['cell'] or 'outside'}  {'ok' if right else 'WRONG'}  {click['at'] - since:.1f} s  "
                        f"model {model_ms:.0f} ms  {click['offset_px']:.1f} px off centre  model wrote {name!a}",
                        flush=True,
                    )
                    since = click["at"]
                    if not right:
                        reason = mistake(name, click["cell"] or "no cell", wanted)
                        if unasked:
                            reason = f"EXTRA click on {click['cell'] or 'no cell'}, nobody asked for it"
                        elif click["cell"] in click["visible"]:
                            reason += ", which was already open"
                        return f"FAIL step {judged}: {reason}; the model wrote {name!a}"
                return "PASS" if outcome == "won" and judged == len(clicks) else ""

            try:
                await ask(SOLO if mode == "solo" else f"Click {OPENING}.")
                verdict = ""
                while not verdict:
                    try:
                        event = json.loads(await asyncio.wait_for(ws.recv(), 1))
                    except asyncio.TimeoutError:
                        event = {"type": "quiet"}
                    summary = event.get("summary", summary)
                    model_ms = event.get("model_ms", model_ms)
                    if (
                        event["type"] == "action"
                        and "click" in event["action"]["action"]
                    ):
                        names.append(event["action"].get("element", ""))
                    if event["type"] in ("action", "done", "ignored", "error"):
                        verdict = await judge()
                    if verdict or event["type"] == "action":
                        continue
                    elif (
                        event["type"] == "done"
                        and mode == "guided"
                        and judged == requests
                    ):
                        cell = wanted_cell(await page.evaluate("visible()"))
                        await ask(f"Click {cell}.")
                    elif event["type"] in ("done", "ignored", "error"):
                        detail = event.get("answer") or event.get("message") or ""
                        verdict = f"FAIL step {judged + 1}: {event['type']} without a click {detail[:120]!a}"
                    elif time.time() - since > QUIET_S:
                        verdict = f"FAIL step {judged + 1}: no click for {QUIET_S} s"
            finally:
                # note (Jiaxuan Huang): the gateway plays on after a client disconnects, so its next click would land in the next game.
                await ws.send(json.dumps({"type": "stop"}))
            for name in ("speech_end_to_first_action_ms", "route_ms", "model_ms"):
                print(name.upper(), summary.get(name))
            print("RESULT", verdict)
            return verdict == "PASS"


if __name__ == "__main__":
    sys.exit(not asyncio.run(main(*sys.argv[1:4])))
