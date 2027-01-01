"""A moment on a phone page that only a quick decision catches: the tick policy against the turn-based screenshot executor.

Two local pages, --page picks one; on each something shows for --show seconds at a moment the seed draws between 2.5 s
and 5.5 s. call: a call rings and must be answered while its card is on screen. code: a text message brings a
sign-in code to enter; the code stays valid after the message is gone, so seeing it once is enough. Each seed plays
the page twice at the same moment, in two contexts of a fresh browser: once with the tick policy of gateway.tick, once
with the executor's turn-based line style (screenshot, reply, act, look again) on any vision model, given the cheapest
screenshot (one device pixel per CSS pixel), a wait of --turn-wait seconds when it chooses to wait (or the executor's
own pause, with --turn-wait executor), and the request
again whenever it ends a run with the page unsolved. Both get the same request and the same time budget; the page's
own check scores them, and an executor that navigated away from the page missed. One unrecorded pair warms both
servers up first. Rerunning a command with the same --out plays only the pairs its runs.jsonl lacks. --video keeps
each run's recording and puts the first seed, shortest --show first, that the tick policy solved and the turn-based
executor did not side by side in OUT/side_by_side.mp4 (needs ffmpeg).

    python bench/tick_vs_turn.py --tick-url http://127.0.0.1:30000/v1 --turn-url http://127.0.0.1:30001/v1 \
        --turn-model Qwen/Qwen3-VL-32B-Instruct --page call --out results/tick_vs_turn --video
"""

import argparse
import asyncio
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gateway.executor.executor import Executor  # noqa: E402
from gateway.executor.tabs import Tabs  # noqa: E402
from gateway.tick import (  # noqa: E402
    PHONE_USER_AGENT,
    PHONE_VIEWPORT,
    TickPolicy,
    phone_context,
    summary,
)
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from playwright.async_api import async_playwright  # noqa: E402

TESTPAGE = Path(__file__).resolve().parent.parent / "testpage"
SOLVED = "typeof window.getTaskResult === 'function' && window.getTaskResult()"
PAGES = {
    "call": (
        TESTPAGE / "call.html",
        "The courier will call any second now. Answer the call.",
    ),
    "code": (
        TESTPAGE / "code.html",
        "Enter the sign-in code from the text message and press Verify.",
    ),
}
LABELS = ("tick policy, a decision every 0.2 s", "turn-based screenshot executor")
DIVIDER, DIVIDER_COLOR = 6, "#222222"


def turn_context() -> dict:
    """The same phone page at one device pixel per CSS pixel: the smallest screenshot, the fastest turn."""
    width, height = PHONE_VIEWPORT
    return {
        "viewport": {"width": width, "height": height},
        "device_scale_factor": 1,
        "is_mobile": True,
        "has_touch": True,
        "user_agent": PHONE_USER_AGENT,
    }


async def open_page(browser, context_args: dict, url: str, video: Path | None):
    """A fresh context on url; also the seconds from its creation (its recording's start) to the page's load."""
    created = time.monotonic()
    context = await browser.new_context(**context_args, **recording(video))
    page = await context.new_page()
    await page.goto(url, wait_until="load")
    return context, page, time.monotonic() - created


async def finish(context, page, started: float, args, video: Path | None) -> dict:
    """Scores the page as the executor left it; a recording runs on to the end of the budget."""
    record = {
        "solved": await page.evaluate(SOLVED),
        "url": page.url,
        "seconds": time.monotonic() - started,
    }
    if video:
        await asyncio.sleep(max(0.0, started + args.budget - time.monotonic()))
    await context.close()
    record["video"] = str(await page.video.path()) if video else None
    return record


async def play_tick(browser, url: str, args, video: Path | None) -> dict:
    context, page, load_s = await open_page(browser, phone_context(), url, video)
    started = time.monotonic()
    episode = await TickPolicy(args.tick_url, args.tick_model).run(
        page, PAGES[args.page][1], limit_s=args.budget
    )
    return {
        **await finish(context, page, started, args, video),
        "load_s": load_s,
        "log": episode["log"],
        "requests": episode["requests"],
        "n_requests": episode["n_requests"],
        "ticks": episode["ticks"],
        "skipped": episode["skipped"],
    }


async def play_turn(browser, url: str, args, video: Path | None) -> dict:
    context, page, load_s = await open_page(browser, turn_context(), url, video)
    events: list[dict] = []
    started = time.monotonic()

    async def emit(event: dict) -> None:
        if event["type"] != "frame":
            events.append({**event, "at": time.monotonic() - started})

    async def confirm(action: dict) -> bool:
        return True

    agent = Executor(args.turn_url, args.turn_model, Tabs([page]), emit, confirm)
    agent.image_size = PHONE_VIEWPORT
    if args.turn_wait is not None:
        agent.wait_still = lambda: asyncio.sleep(args.turn_wait)
    agent.may_act.set()
    deadline = started + args.budget
    # note (luojiaxuan): the executor may end a run before anything has happened, judging the request not meant for
    # it or done on a screen that is still waiting; the request is given again, as a user would repeat it.
    while (left := deadline - time.monotonic()) > 0:
        agent.notes, agent.noted, agent.unnoted = [], set(), {}
        try:
            await asyncio.wait_for(agent.run(PAGES[args.page][1]), left)
        except asyncio.TimeoutError:
            events.append({"type": "budget", "at": args.budget})
            break
        except ValueError as exc:
            events.append(
                {"type": "error", "message": str(exc), "at": time.monotonic() - started}
            )
        if await page.evaluate(SOLVED):
            break
        events.append({"type": "repeat", "at": time.monotonic() - started})
    return {
        **await finish(context, page, started, args, video),
        "load_s": load_s,
        "events": [
            {key: value for key, value in event.items() if key != "summary"}
            for event in events
        ],
    }


def recording(video: Path | None) -> dict:
    if video is None:
        return {}
    width, height = PHONE_VIEWPORT
    return {
        "record_video_dir": str(video),
        "record_video_size": {"width": width, "height": height},
    }


def side_by_side(tick: dict, turn: dict, out: Path) -> None:
    """Both recordings from their page's load, side by side under a header that names them."""
    width, height = PHONE_VIEWPORT
    header = out.with_name("header.png")
    image = Image.new("RGB", (2 * width + DIVIDER, 40), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((width, 0, width + DIVIDER - 1, 40), fill=DIVIDER_COLOR)
    font = ImageFont.load_default(size=17)
    for i, label in enumerate(LABELS):
        draw.text(
            (i * (width + DIVIDER) + width / 2, 20),
            label,
            fill="black",
            font=font,
            anchor="mm",
        )
    image.save(header)
    subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{tick['load_s']:.2f}",
            "-i",
            tick["video"],
            "-ss",
            f"{turn['load_s']:.2f}",
            "-i",
            turn["video"],
            "-loop",
            "1",
            "-i",
            str(header),
            "-filter_complex",
            f"[0:v]pad=iw+{DIVIDER}:ih:0:0:color={DIVIDER_COLOR}[l];"
            "[l][1:v]hstack=inputs=2:shortest=1[v];[2:v][v]vstack=inputs=2:shortest=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "25",
            str(out),
        ],
        check=True,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tick-url", required=True)
    parser.add_argument("--tick-model", default="gui-duplex-agent-tick")
    parser.add_argument("--turn-url", required=True)
    parser.add_argument("--turn-model", required=True)
    parser.add_argument("--page", choices=PAGES, default="call")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--show",
        type=float,
        nargs="+",
        default=[0.5, 0.8, 1.2, 2.0],
        help="seconds the call or message stays on screen; one round of seeds each",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=20.0,
        help="seconds each executor gets per run",
    )
    parser.add_argument(
        "--turn-wait",
        type=lambda text: None if text == "executor" else float(text),
        default=0.0,
        help="seconds the turn-based executor sleeps when it replies wait; 0 looks again at once, executor keeps "
        "the executor's own pause (1.5 s in browser mode)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, done = [], set()
    results = args.out / "runs.jsonl"
    if results.exists():
        with results.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        done = {(row["show"], row["seed"]) for row in rows}
    async with async_playwright() as playwright:
        page = PAGES[args.page][0].as_uri()
        warm = f"{page}?seed=1000&at=3000&for=6000"
        browser = await playwright.chromium.launch()
        await asyncio.gather(
            play_tick(browser, warm, args, None), play_turn(browser, warm, args, None)
        )
        await browser.close()
        for show in args.show:
            for seed in range(args.seeds):
                if (show, seed) in done:
                    continue
                at = round(random.Random(seed).uniform(2.5, 5.5) * 1000)
                url = f"{page}?seed={seed}&at={at}&for={round(show * 1000)}"
                video = args.out / "video" / f"show{show:g}_seed{seed}"
                # note (luojiaxuan): each pair gets a fresh browser; one that stops taking screenshots (seen after a
                # dozen recorded pairs) ends only its own pair, which a rerun of the same command plays again.
                browser = await playwright.chromium.launch()
                tick, turn = await asyncio.gather(
                    play_tick(
                        browser, url, args, video / "tick" if args.video else None
                    ),
                    play_turn(
                        browser, url, args, video / "turn" if args.video else None
                    ),
                )
                await browser.close()
                row = {
                    "show": show,
                    "seed": seed,
                    "at_ms": at,
                    "tick": tick,
                    "turn": turn,
                }
                rows.append(row)
                with results.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(
                    f"show {show:g} s  seed {seed}  tick {'solved' if tick['solved'] else 'missed'}  "
                    f"turn {'solved' if turn['solved'] else 'missed'}",
                    flush=True,
                )
    report = {}
    for show in args.show:
        group = [row for row in rows if row["show"] == show]
        requests = [rec for row in group for rec in row["tick"]["requests"]]
        replies = sorted(
            event["model_ms"] / 1000
            for row in group
            for event in row["turn"]["events"]
            if event["type"] == "action"
        )
        report[f"{show:g}"] = {
            "seeds": len(group),
            "tick_solved": sum(row["tick"]["solved"] for row in group),
            "turn_solved": sum(row["turn"]["solved"] for row in group),
            "turn_reply_s_p50": replies[len(replies) // 2] if replies else None,
            "tick": summary(
                requests,
                sum(row["tick"]["ticks"] for row in group),
                sum(row["tick"]["skipped"] for row in group),
                # note (XXXXRT666): when resuming an older run, the saved decisions cannot tell us how many requests were interrupted.
                (
                    sum(row["tick"]["n_requests"] for row in group)
                    if all("n_requests" in row["tick"] for row in group)
                    else None
                ),
            ),
        }
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                show: {k: v for k, v in r.items() if k != "tick"}
                for show, r in report.items()
            }
        )
    )
    if args.video:
        pick = next(
            (
                row
                for row in sorted(rows, key=lambda row: (row["show"], row["seed"]))
                if row["tick"]["solved"] and not row["turn"]["solved"]
            ),
            None,
        )
        if pick:
            side_by_side(pick["tick"], pick["turn"], args.out / "side_by_side.mp4")
            print(f"side by side: show {pick['show']:g} s, seed {pick['seed']}")


if __name__ == "__main__":
    asyncio.run(main())
