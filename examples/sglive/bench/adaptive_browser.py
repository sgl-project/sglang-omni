"""Compare full screenshots and conservative observation routing on local browser tasks.

Run against an OpenAI-compatible endpoint with python -m bench.adaptive_browser.
Each instruction is executed in the isolated browser and judged from page state.
"""

import argparse
import asyncio
import io
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from gateway.executor.actions import parse_action
from gateway.executor.executor import Executor
from gateway.executor.options import VIEWPORT
from gateway.executor.requests import data_url
from gateway.executor.tabs import Tabs
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

TESTPAGE = Path(__file__).resolve().parents[1] / "testpage"
CONTROL_JS = """els=>els.filter(e=>e.getBoundingClientRect().width>0&&e.getBoundingClientRect().height>0&&
getComputedStyle(e).visibility==='visible').map(e=>{
const r=e.getBoundingClientRect();
return {options:e.localName==='select'?[...e.options].map(o=>o.label):[], name:e.getAttribute('aria-label')||Array.from(e.labels||[]).map(l=>l.textContent.trim()).join(' ')||
e.textContent.trim()||e.placeholder||'', role:e.localName==='select'?'select':e.localName==='button'?'button':e.localName==='textarea'?'textarea':e.type,
disabled:!!e.disabled, focused:e===document.activeElement, x:Math.round((r.x+r.width/2)/innerWidth*1000),
y:Math.round((r.y+r.height/2)/innerHeight*1000)}
}).filter(e=>e.name&&e.x>=0&&e.y>=0&&e.x<=1000&&e.y<=1000)"""
VISUAL_PAGE = """<style>body{font:20px Arial;margin:60px}button{position:absolute;width:210px;height:80px;font:22px Arial}
.dot{width:20px;height:20px;border-radius:50%;background:green;position:absolute;top:-30px;left:95px}</style>
<h1>Device status</h1><button style="left:150px;top:260px">Start</button>
<button style="left:520px;top:260px">Pause<span class="dot" aria-hidden="true"></span></button>
<button style="left:890px;top:260px">Reset</button><script>
window.hits=[];document.querySelectorAll('button').forEach(b=>b.onclick=()=>{hits.push(b.textContent);
const dot=document.querySelector('.dot');document.querySelector('button:last-of-type').append(dot)})</script>"""


@dataclass(frozen=True)
class Step:
    instruction: str
    judge: str
    expected: object


@dataclass(frozen=True)
class Task:
    name: str
    page: str
    steps: tuple[Step, ...]


TASKS = (
    Task(
        "workshop",
        "form.html",
        (
            Step("Click Full name.", "document.activeElement.id", "name"),
            Step(
                "Type Alex Rivera",
                "document.getElementById('name').value",
                "Alex Rivera",
            ),
            Step("Click Email.", "document.activeElement.id", "email"),
            Step(
                "Type alex@example.test",
                "document.getElementById('email').value",
                "alex@example.test",
            ),
            Step("Click Track.", "document.activeElement.id", "track"),
            Step(
                "Select Agents",
                "document.getElementById('track').value",
                "Agents",
            ),
            Step(
                "Click I need a vegetarian lunch.",
                "document.getElementById('lunch').checked",
                True,
            ),
            Step(
                "Click Submit.",
                "JSON.parse(document.getElementById('result').textContent.slice(10))",
                {
                    "name": "Alex Rivera",
                    "email": "alex@example.test",
                    "track": "Agents",
                    "lunch": True,
                },
            ),
        ),
    ),
    Task(
        "mail",
        "mail.html",
        (
            Step("Click To.", "document.activeElement.id", "to"),
            Step(
                "Type team@example.test",
                "document.getElementById('to').value",
                "team@example.test",
            ),
            Step("Click Subject.", "document.activeElement.id", "subject"),
            Step(
                "Type Meeting notes",
                "document.getElementById('subject').value",
                "Meeting notes",
            ),
            Step("Click Message.", "document.activeElement.id", "body"),
            Step(
                "Type Review draft",
                "document.getElementById('body').value",
                "Review draft",
            ),
            Step(
                "Click Send.",
                "JSON.parse(document.getElementById('result').textContent.slice(5))",
                {
                    "to": "team@example.test",
                    "subject": "Meeting notes",
                    "body": "Review draft",
                },
            ),
        ),
    ),
    Task(
        "workshop_zh",
        "form.html",
        (
            Step("点击 Full name。", "document.activeElement.id", "name"),
            Step("Type Lin Chen", "document.getElementById('name').value", "Lin Chen"),
            Step("点击 Email。", "document.activeElement.id", "email"),
            Step(
                "Type lin@example.test",
                "document.getElementById('email').value",
                "lin@example.test",
            ),
            Step("点击 Track。", "document.activeElement.id", "track"),
            Step(
                "Select Training",
                "document.getElementById('track').value",
                "Training",
            ),
            Step(
                "Click Submit.",
                "JSON.parse(document.getElementById('result').textContent.slice(10))",
                {
                    "name": "Lin Chen",
                    "email": "lin@example.test",
                    "track": "Training",
                    "lunch": False,
                },
            ),
        ),
    ),
    Task(
        "status_change",
        "",
        (
            Step("Click the button with the green dot above it.", "hits", ["Pause"]),
            Step(
                "Click the button with the green dot above it.",
                "hits",
                ["Pause", "Reset"],
            ),
        ),
    ),
)


def text_sufficient(instruction: str, controls: list[dict]) -> bool:
    click = re.fullmatch(r"(?:click |点击 )(.+?)[.。]", instruction, re.IGNORECASE)
    if click:
        matches = [
            control
            for control in controls
            if control["name"].casefold() == click[1].casefold()
            and not control["disabled"]
        ]
        return len(matches) == 1
    if re.fullmatch(r"Type .+", instruction, re.IGNORECASE):
        return any(
            control["focused"]
            and not control["disabled"]
            and control["role"] in ("text", "email", "textarea")
            for control in controls
        )
    if instruction.lower().startswith("select "):
        return any(
            control["focused"]
            and not control["disabled"]
            and control["role"] == "select"
            and instruction[7:] in control["options"]
            for control in controls
        )
    return False


async def observe(
    page: Page, instruction: str, adaptive: bool
) -> tuple[list[dict], bytes | None]:
    controls = await page.locator("button,input,textarea,select").evaluate_all(
        CONTROL_JS
    )
    if adaptive and text_sufficient(instruction, controls):
        return controls, None
    shot = await page.screenshot(type="jpeg", quality=70)
    if adaptive:
        image = Image.open(io.BytesIO(shot))
        image.thumbnail((960, 800))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=70)
        shot = buffer.getvalue()
    return controls, shot


async def model_action(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    instruction: str,
    controls: list[dict],
    shot: bytes | None,
) -> tuple[str, int | None]:
    table = "\n".join(
        f"#{index} {control['role']} {control['name']}"
        + (" disabled" if control["disabled"] else "")
        + (" focused" if control["focused"] else "")
        for index, control in enumerate(controls, 1)
    )
    content = []
    if shot is not None:
        content.append({"type": "image_url", "image_url": {"url": data_url(shot)}})
    if instruction.lower().startswith("type "):
        prompt = "Is the user asking to type into the focused field? Reply yes or no."
    elif instruction.lower().startswith("select "):
        choices = [
            option
            for control in controls
            if control["focused"]
            for option in control["options"]
        ]
        table = "\n".join(
            f"#{index} option {option}" for index, option in enumerate(choices, 1)
        )
        prompt = "Choose the requested option. Reply with its ID, for example #2."
    else:
        prompt = "Choose the requested control. Reply with its ID, for example #2."
    content.append(
        {
            "type": "text",
            "text": f"{prompt}\nControls:\n{table}\nRequest: {instruction}",
        }
    )
    response = await client.post(
        url + "/chat/completions",
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 48,
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    reply = response.raise_for_status().json()
    answer = reply["choices"][0]["message"]["content"].strip()
    if instruction.lower().startswith("type "):
        action = (
            "type " + instruction[5:]
            if answer.casefold().rstrip(".") == "yes"
            else answer
        )
    elif instruction.lower().startswith("select "):
        focused = [
            control
            for control in controls
            if control["focused"] and control["role"] == "select"
        ]
        selected = re.match(r"#(\d+)", answer)
        if len(focused) == 1 and selected and 1 <= int(selected[1]) <= len(choices):
            action = f"select {focused[0]['x']} {focused[0]['y']} {choices[int(selected[1])-1]}"
        else:
            action = answer
    else:
        action = "click " + answer
    return action, (reply.get("usage") or {}).get("prompt_tokens")


async def emit(event: dict) -> None:
    pass


async def confirm(action: dict) -> bool:
    # All actions occur in the repository's offline demo pages.
    return True


def action_from_reply(reply: str, controls: list[dict]) -> dict:
    action = parse_action(reply)
    if action["action"] == "click" and "id" in action:
        index = action["id"]
        if not 1 <= index <= len(controls):
            raise ValueError("unknown control")
        control = controls[index - 1]
        if control["disabled"]:
            raise ValueError("disabled control")
        action.update(x=control["x"], y=control["y"], element=control["name"])
    if action["action"] not in ("click", "type", "select", "key"):
        raise ValueError("unexpected action")
    return action


async def run(url: str, model: str, adaptive: bool) -> None:
    async with (
        httpx.AsyncClient(timeout=90, trust_env=False) as client,
        async_playwright() as playwright,
    ):
        browser = await playwright.chromium.launch()
        try:
            for task in TASKS:
                page = await browser.new_page(viewport=VIEWPORT)
                try:
                    if task.page:
                        await page.goto((TESTPAGE / task.page).as_uri())
                    else:
                        await page.set_content(VISUAL_PAGE)
                    runner = Executor(url, model, Tabs([page]), emit, confirm)
                    runner.may_act.set()
                    for index, step in enumerate(task.steps):
                        started = time.perf_counter()
                        controls, shot = await observe(page, step.instruction, adaptive)
                        observed = time.perf_counter()
                        reply, tokens = await model_action(
                            client, url, model, step.instruction, controls, shot
                        )
                        visual_calls = int(shot is not None)
                        image_bytes = len(shot or b"")
                        try:
                            try:
                                action = action_from_reply(reply, controls)
                            except (ValueError, AttributeError, StopIteration):
                                # Note (tyui99): retry only before any action has been sent.
                                if not adaptive or shot is not None:
                                    raise
                                controls, full_shot = await observe(
                                    page, step.instruction, False
                                )
                                reply, retry_tokens = await model_action(
                                    client,
                                    url,
                                    model,
                                    step.instruction,
                                    controls,
                                    full_shot,
                                )
                                visual_calls += 1
                                image_bytes += len(full_shot or b"")
                                tokens = (
                                    tokens + retry_tokens
                                    if tokens is not None and retry_tokens is not None
                                    else None
                                )
                                action = action_from_reply(reply, controls)
                            model_finished = time.perf_counter()
                            if await runner.allowed(action, None):
                                await runner.execute(action)
                            correct = await page.evaluate(step.judge) == step.expected
                        except (
                            ValueError,
                            AttributeError,
                            StopIteration,
                            PlaywrightError,
                        ):
                            model_finished = time.perf_counter()
                            correct = False
                        print(
                            json.dumps(
                                {
                                    "task": task.name,
                                    "step": index,
                                    "adaptive": adaptive,
                                    "visual": bool(visual_calls),
                                    "visual_calls": visual_calls,
                                    "bytes": image_bytes,
                                    "prompt_tokens": tokens,
                                    "correct": correct,
                                    "observation_ms": round(
                                        (observed - started) * 1000, 2
                                    ),
                                    "model_ms": round(
                                        (model_finished - observed) * 1000, 2
                                    ),
                                    "elapsed_ms": round(
                                        (time.perf_counter() - started) * 1000, 2
                                    ),
                                    "reply": reply,
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                        if not correct:
                            break
                finally:
                    await page.close()
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--url", default="http://127.0.0.1:28903/v1")
    parser.add_argument("--adaptive", action="store_true")
    arguments = parser.parse_args()
    asyncio.run(run(arguments.url, arguments.model, arguments.adaptive))
