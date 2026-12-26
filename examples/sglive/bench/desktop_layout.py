"""Compare screenshot-only and accessible desktop actions after buttons swap.

From examples/sglive: python -m bench.desktop_layout MODEL
Each request is independent. Coordinates use the executor's 0-1000 scale.
Only synthetic images and prompts are sent. No desktop actions are executed.
"""

import argparse
import base64
import io
import json
import time
from collections.abc import Iterator

import httpx
from gateway import config
from PIL import Image, ImageDraw, ImageFont

if __name__ == "__main__":
    config.settings = config.settings.model_copy(update={"desktop": True})

from gateway.executor.actions import parse_action  # noqa: E402
from gateway.executor.prompts import SYSTEM_PROMPT  # noqa: E402

BUTTONS = ("Save", "Cancel")
BOXES = ((60, 100, 280, 180), (360, 100, 580, 180))
TASKS = (
    ("Click Save.", "Save"),
    ("点击保存。", "Save"),
    ("Click Cancel.", "Cancel"),
    ("点击取消。", "Cancel"),
)


def fixture(labels: tuple[str, ...]) -> str:
    image = Image.new("RGB", (640, 240), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=24)
    draw.text((60, 36), "Notes", fill="black", font=font)
    for box, label in zip(BOXES, labels):
        draw.rectangle(box, outline="black", width=2)
        draw.text((box[0] + 110, 140), label, fill="black", anchor="mm", font=font)
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def hit(line: str, controls: bool) -> int | None:
    """Return the one-based button index, or None for an unusable first action."""
    try:
        action = parse_action(line)
    except (AttributeError, ValueError, StopIteration):
        return None
    if action["action"] != "click":
        return None
    if "id" in action:
        return action["id"] if controls and 1 <= action["id"] <= len(BOXES) else None
    x, y = action["x"] * 640 / 1000, action["y"] * 240 / 1000
    for i, (left, top, right, bottom) in enumerate(BOXES, 1):
        if left <= x < right and top <= y < bottom:
            return i
    return None


def run(
    client: httpx.Client, model: str, url: str
) -> Iterator[dict[str, int | float | bool | None]]:
    """Alternate request order within each pair to reduce warmup bias."""
    for layout, labels in enumerate((BUTTONS, BUTTONS[::-1])):
        image = fixture(labels)
        table = "".join(f"#{i} button {label}\n" for i, label in enumerate(labels, 1))
        for i, (task, expected) in enumerate(TASKS):
            for controls in (False, True) if (layout + i) % 2 == 0 else (True, False):
                text = f"Request: {task}\nActive window: Notes\n"
                if controls:
                    text += "Controls:\n" + table
                text += "Previous actions:\nnone"
                content = [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": text},
                ]
                body = dict(
                    model=model,
                    temperature=0,
                    max_tokens=48,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                )
                start = time.perf_counter()
                response = client.post(url + "/chat/completions", json=body)
                ms = round((time.perf_counter() - start) * 1000, 2)
                raw = response.raise_for_status().json()["choices"][0]["message"][
                    "content"
                ]
                target = hit(raw, controls) if isinstance(raw, str) else None
                yield dict(
                    case=i,
                    layout=layout,
                    controls=controls,
                    target=target,
                    ok=target == labels.index(expected) + 1,
                    ms=ms,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--url", default="http://127.0.0.1:28900/v1")
    args = parser.parse_args()
    with httpx.Client(timeout=60, trust_env=False) as client:
        for row in run(client, args.model, args.url):
            print(json.dumps(row), flush=True)
