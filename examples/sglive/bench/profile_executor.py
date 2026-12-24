"""Profile single-image SGLive line requests locally on Apple silicon with mlx-vlm.

Run python -m bench.profile_executor steps.jsonl from examples/sglive. Each input
line is a request from gateway.executor.requests.line_body. Keep screenshots
private. Only timings and token counts are written to standard output.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.qwen3_5 import Model
from mlx_vlm.utils import prepare_inputs
from PIL import Image
from transformers import ProcessorMixin

from bench.executor_steps import Step, Timing, read_step, summarize

DEFAULT_MODEL = "mlx-community/Qwen3.8-27B-4bit"


def measure(model: Model, processor: ProcessorMixin, step: Step) -> Timing:
    """Run a fresh cache through vision, prompt to first token, then greedy decode."""
    messages = [
        {"role": "system", "content": step.system},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": step.text}],
        },
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    image = Image.open(io.BytesIO(step.screenshot)).convert("RGB")
    inputs = prepare_inputs(processor, images=[image], prompts=prompt)
    ids = inputs["input_ids"]
    grid = inputs["image_grid_thw"]
    pixels = inputs["pixel_values"].astype(model.vision_tower.patch_embed.proj.weight.dtype)
    cache = model.language_model.make_cache()
    stop = model.config.eos_token_id
    stops = {stop} if isinstance(stop, int) else set(stop)
    mx.eval(ids, grid, pixels)
    start = time.perf_counter()
    features, _ = model.vision_tower(pixels, grid)
    mx.eval(features)
    encoded = time.perf_counter()

    # Note (Yuanfan Chen): Reuse only this step's features so the tower runs exactly once.
    embeddings = model.get_input_embeddings(
        ids, pixels, image_grid_thw=grid, cached_image_features=features
    )
    output = model.language_model(
        ids, cache=cache, logits_to_keep=1, **embeddings.to_dict()
    )
    token = mx.argmax(output.logits[:, -1, :], axis=-1)
    token_id = token.item()
    first = time.perf_counter()
    count = 1
    while token_id not in stops and count < step.max_tokens:
        output = model.language_model(token[:, None], cache=cache, logits_to_keep=1)
        token = mx.argmax(output.logits[:, -1, :], axis=-1)
        token_id = token.item()
        count += 1
    end = time.perf_counter() if count > 1 else first
    return Timing(
        (encoded - start) * 1000,
        (first - encoded) * 1000,
        (end - first) * 1000,
        ids.shape[1],
        count,
        token_id not in stops,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    model, processor = load(args.model)
    samples: list[Timing] = []
    with args.steps.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            step = read_step(line)
            if number == 1:
                measure(model, processor, step)
            for run in range(1, args.runs + 1):
                timing = measure(model, processor, step)
                samples.append(timing)
                print(json.dumps({"step": number, "run": run, **asdict(timing)}), flush=True)
    if not samples:
        parser.error("No executor requests found")
    print(json.dumps({"summary": summarize(samples)}))


if __name__ == "__main__":
    main()
