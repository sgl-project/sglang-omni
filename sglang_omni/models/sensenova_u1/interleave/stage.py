# SPDX-License-Identifier: Apache-2.0
"""The SenseNova-U1 interleave stage: one model replica that answers one request at a time.

Replicas scale out through processes.interleave.num_replicas, one model copy per GPU.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import time

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from sglang_omni.models.sensenova_u1.interleave.decode import (
    GRAPH_BUCKETS,
    EagerDecoder,
    GraphDecoder,
    TokenDecoder,
    fuse_weights,
)
from sglang_omni.models.sensenova_u1.interleave.generation import (
    GenerationRequest,
    ImageOptions,
    InterleaveGenerator,
    SamplingOptions,
    TextSegment,
)
from sglang_omni.models.sensenova_u1.interleave.umm import (
    InterleavePhaseInput,
    InterleavePhaseResult,
    InterleaveSegment,
)
from sglang_omni.models.sensenova_u1.native.image_edit import (
    DEFAULT_INPUT_MAX_PIXELS,
    smart_resize,
)
from sglang_omni.models.sensenova_u1.native.options import RESOLUTION_ALIGNMENT
from sglang_omni.pipeline.umm import UMMRequestError
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.vendor.sensenova_u1 import register
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import Qwen3MLP

logger = logging.getLogger(__name__)

# The SenseNova-U1 interleave example: its 16:9 bucket without input images, else the first input image fit into its pixel budget.
DEFAULT_IMAGE_SIZE = (2048, 1152)
OUTPUT_FROM_INPUT_MIN_PIXELS = 65536
PNG_COMPRESS_LEVEL = 1


def decode_image(url: str) -> Image.Image:
    try:
        image = Image.open(
            io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))
        )
        image.load()
        return image
    except (IndexError, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise UMMRequestError("input image is not a decodable base64 data URL") from exc


def inline_png(pixels: torch.Tensor) -> dict[str, str | int]:
    """Pixels (1, 3, height, width) in [-1, 1] as an inline PNG output."""
    array = (
        (pixels[0].float() * 0.5 + 0.5).clamp(0, 1).mul(255.0).round().to(torch.uint8)
    )
    buffer = io.BytesIO()
    Image.fromarray(array.permute(1, 2, 0).cpu().numpy()).save(
        buffer, format="PNG", compress_level=PNG_COMPRESS_LEVEL
    )
    content = buffer.getvalue()
    return {
        "kind": "image",
        "mime_type": "image/png",
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "url": "data:image/png;base64," + base64.b64encode(content).decode("ascii"),
    }


def output_size(images: list[Image.Image]) -> tuple[int, int]:
    if images:
        height_pixels, width_pixels = smart_resize(
            images[0].height,
            images[0].width,
            alignment_pixels=RESOLUTION_ALIGNMENT,
            min_pixels=OUTPUT_FROM_INPUT_MIN_PIXELS,
            max_pixels=DEFAULT_INPUT_MAX_PIXELS,
        )
        return width_pixels, height_pixels
    else:
        return DEFAULT_IMAGE_SIZE


class InterleaveRunner:
    def __init__(self, model_path: str, gpu_id: int | None) -> None:
        register()
        if torch.cuda.is_available():
            # Replicas see every card, so each one must select the card it was placed on.
            device = torch.device(
                "cuda", torch.cuda.current_device() if gpu_id is None else gpu_id
            )
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model: NEOChatModel = (
            AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16)
            .eval()
            .to(device)
        )
        language_model = model.language_model
        decoder: TokenDecoder
        if device.type == "cuda" and all(
            isinstance(layer.mlp, Qwen3MLP) for layer in language_model.model.layers
        ):
            decoder = GraphDecoder(
                fuse_weights(language_model, max_positions=GRAPH_BUCKETS[-1][0])
            )
        else:
            decoder = EagerDecoder(language_model)
        self.generator = InterleaveGenerator(model, tokenizer, decoder)
        logger.info(
            f"SenseNova-U1 interleave stage loaded on {device} in "
            f"{time.perf_counter() - started:.1f} s with {type(decoder).__name__}"
        )

    def run(self, phase: InterleavePhaseInput) -> InterleavePhaseResult:
        started = time.perf_counter()
        images = [decode_image(url) for url in phase["images"]]
        image_fields = phase["image"]
        if image_fields is None:
            image_options = None
        else:
            requested_size = image_fields["image_size"]
            width_pixels, height_pixels = (
                output_size(images) if requested_size is None else tuple(requested_size)
            )
            interval_start, interval_end = image_fields["cfg_interval"]
            image_options = ImageOptions(
                width=width_pixels,
                height=height_pixels,
                num_steps=image_fields["num_steps"],
                cfg_scale=image_fields["cfg_scale"],
                img_cfg_scale=image_fields["img_cfg_scale"],
                cfg_norm=image_fields["cfg_norm"],
                timestep_shift=image_fields["timestep_shift"],
                enable_timestep_shift=image_fields["enable_timestep_shift"],
                cfg_interval=(interval_start, interval_end),
                t_eps=image_fields["t_eps"],
                max_images=image_fields["max_images"],
            )
        result = self.generator.generate(
            GenerationRequest(
                prompt=phase["prompt"],
                images=images,
                system_message=phase["system_message"],
                think_mode=phase["think_mode"],
                max_new_tokens=phase["max_new_tokens"],
                seed=phase["seed"],
                sampling=SamplingOptions(**phase["sampling"]),
                image_options=image_options,
            )
        )
        segments: list[InterleaveSegment] = [
            (
                InterleaveSegment(kind="text", data=segment.text)
                if isinstance(segment, TextSegment)
                else InterleaveSegment(kind="image", data=inline_png(segment.pixels))
            )
            for segment in result.segments
        ]
        logger.info(
            f"SenseNova-U1 answer: {result.prompt_tokens} prompt tokens, "
            f"{result.generated_tokens} generated tokens, "
            f"{len(result.segments)} segments, finish {result.finish_reason}, "
            f"{time.perf_counter() - started:.1f} s"
        )
        return InterleavePhaseResult(
            segments=segments,
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            generated_tokens=result.generated_tokens,
        )


def create_interleave_scheduler(
    model_path: str, *, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    runner = InterleaveRunner(model_path, gpu_id)

    def compute(payload: StagePayload) -> StagePayload:
        return StagePayload(
            payload.request_id, payload.request, runner.run(payload.data)
        )

    return SimpleScheduler(compute, max_concurrency=1)
