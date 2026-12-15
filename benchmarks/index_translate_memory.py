# SPDX-License-Identifier: Apache-2.0
"""Measure resident GPU memory of the Index-Translate-Omni encoders."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from sglang_omni.models.index_translate.omni.components.audio_encoder import (
    IndexOmniAudioEncoder,
)
from sglang_omni.models.index_translate.omni.components.image_encoder import (
    IndexOmniImageEncoder,
)
from sglang_omni.models.index_translate.omni.components.preprocessor import (
    IndexOmniPreprocessor,
)
from sglang_omni.models.index_translate.omni.payload_types import IndexOmniPipelineState
from sglang_omni.proto import OmniRequest, StagePayload

ROOT = Path(__file__).resolve().parents[1]
IMAGE_FIXTURE = ROOT / "tests" / "data" / "cars.jpg"
AUDIO_FIXTURE = ROOT / "tests" / "data" / "query_to_cars.wav"


def gpu_memory_gib() -> float:
    return round(torch.cuda.memory_allocated() / 2**30, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--component", choices=("image", "audio"), required=True)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    return parser.parse_args()


def prepare_image_payload(model_path: str, max_seq_len: int) -> dict[str, object]:
    preprocessor = IndexOmniPreprocessor(
        model_path,
        max_seq_len=max_seq_len,
        max_new_tokens=256,
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": str(IMAGE_FIXTURE)},
                },
                {"type": "text", "text": "描述这张图片。"},
            ],
        }
    ]
    payload = StagePayload(
        request_id="index-translate-image-memory",
        request=OmniRequest(inputs=messages, params={}),
        data=None,
    )
    state = IndexOmniPipelineState.from_dict(preprocessor(payload).data)
    del preprocessor
    gc.collect()
    return dict(state.encoder_inputs["image_encoder"])


def prepare_audio_payload(model_path: str, max_seq_len: int) -> dict[str, object]:
    preprocessor = IndexOmniPreprocessor(
        model_path,
        max_seq_len=max_seq_len,
        max_new_tokens=256,
    )
    payload = StagePayload(
        request_id="index-translate-audio-memory",
        request=OmniRequest(
            inputs={"audio_path": str(AUDIO_FIXTURE)},
            params={
                "prompt": "<audio>\nTranscribe the speech.",
                "language": "en",
            },
        ),
        data=None,
    )
    state = IndexOmniPipelineState.from_dict(preprocessor(payload).data)
    del preprocessor
    gc.collect()
    return dict(state.encoder_inputs["audio_encoder"])


def measure_image(model_path: str, max_seq_len: int) -> dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inputs = prepare_image_payload(model_path, max_seq_len)
    baseline_gib = gpu_memory_gib()
    encoder = IndexOmniImageEncoder(model_path, device="cuda", dtype="float32")
    loaded_gib = gpu_memory_gib()
    with torch.no_grad():
        encoder(
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
        )
    return {
        "component": "image",
        "baseline_gib": baseline_gib,
        "after_load_gib": loaded_gib,
        "after_forward_gib": gpu_memory_gib(),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def measure_audio(model_path: str, max_seq_len: int) -> dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inputs = prepare_audio_payload(model_path, max_seq_len)
    baseline_gib = gpu_memory_gib()
    encoder = IndexOmniAudioEncoder(model_path, device="cuda")
    loaded_gib = gpu_memory_gib()
    with torch.no_grad():
        encoder(
            input_features=inputs["input_features"],
            feature_attention_mask=inputs.get("feature_attention_mask"),
            audio_feature_lengths=inputs.get("audio_feature_lengths"),
        )
    return {
        "component": "audio",
        "baseline_gib": baseline_gib,
        "after_load_gib": loaded_gib,
        "after_forward_gib": gpu_memory_gib(),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("index_translate_memory requires a CUDA device")
    else:
        pass
    torch.set_grad_enabled(False)
    if args.component == "image":
        result = measure_image(args.model_path, args.max_seq_len)
    else:
        result = measure_audio(args.model_path, args.max_seq_len)
    result["model_path"] = args.model_path
    result["max_seq_len"] = args.max_seq_len
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
