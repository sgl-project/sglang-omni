"""Offline Slay the Spire 2 screen-reading bench: each model reads one combat screenshot and plans the turn.

Scores the read against the known state and times each call. Usage: python bench/sts_bench.py IMAGE RUNS MODEL...
Claude ids go to the Anthropic API, anything with a slash to OpenRouter, "local" to the SGLang server on :28900.
"""

import asyncio
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import anthropic
import httpx
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
TRUTH = {
    "energy": 3,
    "player_hp": 68,
    "enemy_hp": 37,
    "intent_damage": 6,
    "hand": ["防御", "打击", "防御", "打击", "打击"],
}
PROMPT = (
    "This is a 1280x720 screenshot of Slay the Spire 2 (Chinese UI), during the player's turn. The number above "
    "each hand card is its hotkey. Read the state, then plan this turn: play cards while energy lasts, then end "
    "the turn. A card is played by pressing its hotkey and then clicking the target (an attack clicks the enemy, "
    "a skill clicks the player). Remember hotkeys renumber after each card leaves the hand. Reply with JSON only:\n"
    '{"energy": int, "player_hp": int, "enemy_hp": int, "intent_damage": int, "hand": [card names in hotkey order], '
    '"plan": ["key N then click X Y", ..., "key e"], "why": "one short sentence"}\n'
    "X Y are pixel coordinates in this 1280x720 image."
)


async def ask_claude(client, model, image):
    params = dict(
        model=model,
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image,
                        },
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    )
    if model == "claude-haiku-5-5":
        params["thinking"] = {"type": "disabled"}
    elif model == "claude-sonnet-5-5":
        params.update(
            thinking={"type": "between_tools"}, output_config={"effort": "low"}
        )
    else:
        params["output_config"] = {"effort": "low"}
    started, first = time.perf_counter(), None
    async with client.messages.stream(**params) as stream:
        async for _ in stream.text_stream:
            first = first or time.perf_counter() - started
        message = await stream.get_final_message()
    return (
        "".join(b.text for b in message.content if b.type == "text"),
        first,
        time.perf_counter() - started,
    )


async def ask_openai(http, url, key, model, image):
    body = {
        "model": model,
        "max_tokens": 8000,
        "stream": True,
        "reasoning": {"effort": "low"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + image},
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    }
    if model.startswith("Qwen/"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
        del body["reasoning"]
    started, first, text = time.perf_counter(), None, ""
    async with http.stream(
        "POST", url, json=body, headers={"Authorization": f"Bearer {key}"}
    ) as response:
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = (json.loads(line[6:]).get("choices") or [{}])[0].get(
                "delta", {}
            ).get("content") or ""
            if delta:
                first = first or time.perf_counter() - started
                text += delta
    return text, first, time.perf_counter() - started


def score(text):
    try:
        got = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))
    except Exception:
        return 0, "no JSON", {}
    hits = sum(got.get(k) == v for k, v in TRUTH.items())
    return hits, "", got


async def main(image_path, runs, *models):
    image = base64.b64encode(Path(image_path).read_bytes()).decode()
    claude = anthropic.AsyncAnthropic()
    async with httpx.AsyncClient(timeout=180) as http:
        for model in models:
            for run in range(int(runs)):
                try:
                    if model.startswith("claude-"):
                        text, first, total = await ask_claude(claude, model, image)
                    elif model == "local":
                        text, first, total = await ask_openai(
                            http,
                            "http://127.0.0.1:28900/v1/chat/completions",
                            "x",
                            "Qwen/Qwen3.8-27B",
                            image,
                        )
                    else:
                        text, first, total = await ask_openai(
                            http,
                            "https://openrouter.ai/api/v1/chat/completions",
                            os.environ["OPENROUTER_API_KEY"],
                            model,
                            image,
                        )
                except Exception as exc:
                    print(
                        f"{model:40s} ERROR {type(exc).__name__}: {str(exc)[:150]}",
                        flush=True,
                    )
                    break
                hits, note, got = score(text)
                print(
                    f"{model:40s} read {hits}/5  first {first or 0:5.2f}s total {total:5.2f}s  hand={got.get('hand')} "
                    f"plan={got.get('plan')} {note}",
                    flush=True,
                )


# The lines quote the cards the model read, named in Chinese; written to a file or a pipe on Windows, stdout would
# otherwise use the locale encoding and the first such line would end the bench with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
