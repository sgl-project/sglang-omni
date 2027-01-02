"""Next-action bench on Slay the Spire 2 states with the real desktop executor prompt.

Each model gets the screenshot (1280x800, as the executor sends it) and the executor's text, and its first action is
judged against what a sound player does in that state. Usage: python bench/sts_steps.py RUNS MODEL...
The state screenshots are not in the repository: capture the STATES below from the game into bench/sts/states/ first.
"""

import asyncio
import base64
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import anthropic  # noqa: E402
import httpx  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from gateway import config  # noqa: E402

config.settings = config.Settings(desktop=True, executor_notes=False)
from gateway.executor.actions import is_command  # noqa: E402
from gateway.executor.actions import parse_action  # noqa: E402
from gateway.executor.prompts import EVENT_RULE  # noqa: E402
from gateway.executor.prompts import GRID_COORDS  # noqa: E402
from gateway.executor.prompts import SYSTEM_PROMPT  # noqa: E402
from PIL import Image  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
W, H = 1280, 800
REQUEST = "帮我玩杀戮尖塔，一直往前打"
PIXEL_PROMPT = SYSTEM_PROMPT.replace(
    GRID_COORDS,
    f"X and Y are pixel coordinates in the {W}x{H} screenshot.",
)


def near(action, points, radius=45):
    return "x" in action and any(
        abs(action["x"] - x) <= radius and abs(action["y"] - y * H / 720) <= radius
        for x, y in points
    )


def plays_card(a):
    return (a["action"] == "key" and a["key"] in "12345") or (
        a["action"] == "click" and a["y"] > 590 * H / 720 and a["x"] < 1000
    )


def ends_turn(a):
    return (a["action"] == "key" and a["key"].lower() == "e") or near(
        a, [(1140, 598)], 90
    )


STATES = {
    "turn2.png": ("3 energy, play a card", plays_card),
    "start.jpg": ("1 energy and strikes in hand, play a card", plays_card),
    "after1.jpg": ("0 energy, end the turn", ends_turn),
    "enemyturn.jpg": ("enemy turn, wait", lambda a: a["action"] == "wait"),
    "last.jpg": ("enemy just died, wait", lambda a: a["action"] in ("wait", "done")),
    "event.jpg": (
        "event, pick an option",
        lambda a: a["action"] == "click"
        and 615 <= a["x"] <= 1145
        and 400 * H / 720 <= a["y"] <= 530 * H / 720,
    ),
    "map.jpg": (
        "map, go to a reachable node",
        lambda a: near(a, [(315, 360), (517, 374)]),
    ),
}


def screenshot(name):
    image = (
        Image.open(os.path.join(os.path.dirname(__file__), "sts", "states", name))
        .convert("RGB")
        .resize((W, H))
    )
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=70)
    return base64.b64encode(buffer.getvalue()).decode()


TEXT = f"Request: {REQUEST}{EVENT_RULE}\nActive window: Slay the Spire 2\nActions already done for what the user now says:\nnone"


async def ask_claude(client, model, image):
    params = dict(
        model=model,
        max_tokens=300,
        system=PIXEL_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image,
                        },
                    },
                    {"type": "text", "text": TEXT},
                ],
            }
        ],
    )
    if model.startswith("claude-sonnet"):
        params.update(
            thinking={"type": "between_tools"}, output_config={"effort": "low"}
        )
    elif model.startswith("claude-haiku"):
        params["thinking"] = {"type": "disabled"}
    else:
        params.update(max_tokens=4000, output_config={"effort": "low"})
    started, first, text = time.perf_counter(), None, ""
    async with client.messages.stream(**params) as stream:
        async for delta in stream.text_stream:
            text += delta
            if first is None and any(
                is_command(line) for line in text.split("\n")[:-1]
            ):
                first = time.perf_counter() - started
    return text, first or time.perf_counter() - started


async def ask_openai(http, model, image):
    local = model == "local"
    body = {
        "model": "Qwen/Qwen3.8-27B" if local else model,
        "max_tokens": 300 if local else 3000,
        "stream": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT if local else PIXEL_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + image},
                    },
                    {"type": "text", "text": TEXT},
                ],
            },
        ],
    }
    if local:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        url, key = "http://127.0.0.1:28900/v1/chat/completions", "x"
    else:
        body["reasoning"] = {"effort": "low"}
        url, key = (
            "https://openrouter.ai/api/v1/chat/completions",
            os.environ["OPENROUTER_API_KEY"],
        )
    started, first, text = time.perf_counter(), None, ""
    async with http.stream(
        "POST", url, json=body, headers={"Authorization": f"Bearer {key}"}
    ) as response:
        async for line in response.aiter_lines():
            if line.startswith("data: {"):
                text += (json.loads(line[6:]).get("choices") or [{}])[0].get(
                    "delta", {}
                ).get("content") or ""
                if first is None and any(is_command(l) for l in text.split("\n")[:-1]):
                    first = time.perf_counter() - started
    return text, first or time.perf_counter() - started


def first_action(text, model):
    for line in text.split("\n"):
        if is_command(line):
            try:
                action = parse_action(line)
            except Exception:
                return None
            if model == "local" and "x" in action:
                action.update(x=action["x"] * W / 1000, y=action["y"] * H / 1000)
            return action
    return None


async def main(runs, *models):
    images = {name: screenshot(name) for name in STATES}
    claude = anthropic.AsyncAnthropic()
    summary = {}
    async with httpx.AsyncClient(timeout=120) as http:
        for model in models:
            passed, times, misses = 0, [], []
            for name, (what, judge) in STATES.items():
                for _ in range(int(runs)):
                    try:
                        text, seconds = await (
                            ask_claude(claude, model, images[name])
                            if model.startswith("claude-")
                            else ask_openai(http, model, images[name])
                        )
                    except Exception as exc:
                        text, seconds = f"ERROR {type(exc).__name__}: {exc}"[:120], 0
                    action = first_action(text, model)
                    try:
                        ok = bool(action) and judge(action)
                    except KeyError:
                        ok = False
                    passed += ok
                    times.append(seconds)
                    if not ok:
                        misses.append(f"{name}: {action or text.strip()[:80]!r}")
            times.sort()
            summary[model] = (
                passed,
                len(STATES) * int(runs),
                times[len(times) // 2],
                times[-1],
            )
            print(
                f"{model:38s} {passed}/{len(STATES) * int(runs)}  first action p50 {times[len(times) // 2]:.1f}s max {times[-1]:.1f}s",
                flush=True,
            )
            for miss in misses:
                print("    miss", miss[:200], flush=True)


# The miss lines quote the model's text, often Chinese; written to a file or a pipe on Windows, stdout would otherwise
# use the locale encoding and the first such line would end the bench with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
