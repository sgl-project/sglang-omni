# SPDX-License-Identifier: Apache-2.0
"""Native stage factories for committed SherryOmni 1.0 answers."""

import base64
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.schedule_batch import FINISH_MATCHED_STR, FINISH_MATCHED_TOKEN
from transformers import CohereAsrFeatureExtractor

from sglang_omni.models.sherry_omni.audio import SherryAudioEncoder
from sglang_omni.models.sherry_omni.decision import finish_turn, render_turn
from sglang_omni.models.sherry_omni.engine import SherryEngine
from sglang_omni.models.sherry_omni.speech import SherrySpeech
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler


def parse_messages(inputs):
    if isinstance(inputs, dict) and any(
        inputs.get(media) for media in ("audios", "images", "videos")
    ):
        raise ValueError(
            "Invalid SherryOmni request: Use inline input_audio for audio; "
            "images and videos are not supported."
        )
    else:
        pass
    messages = deepcopy(inputs["messages"] if isinstance(inputs, dict) else inputs)
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    else:
        pass
    clips = []
    for message in messages:
        parts = message.get("content")
        if not isinstance(parts, list):
            continue
        else:
            pass
        for i, part in enumerate(parts):
            if part["type"] == "text":
                continue
            elif part["type"] != "input_audio":
                raise ValueError(
                    "Invalid SherryOmni request: Expected text or inline input_audio"
                )
            else:
                data = part["input_audio"]["data"]
            if len(data) > 4_000_000:
                raise ValueError("Audio payload too large")
            else:
                raw = base64.b64decode(data, validate=True)
            with sf.SoundFile(io.BytesIO(raw)) as file:
                if (
                    file.samplerate != 16000
                    or file.channels != 1
                    or not 320 <= len(file) <= 480000
                ):
                    raise ValueError("Expected 20 ms to 30 s of 16 kHz mono audio")
                else:
                    wave = file.read(dtype="float32")
            if not np.isfinite(wave).all():
                raise ValueError("Non-finite samples")
            else:
                clips.append(wave)
                parts[i] = {"type": "audio"}
    return messages, clips


class SpeechInputEngine(SherryEngine):
    def __init__(self, root, gpu_id):
        self.encoder = SherryAudioEncoder.from_snapshot(
            root, torch.device("cuda", gpu_id)
        )
        self.tokenizer = get_tokenizer(str(root), local_files_only=True)
        settings = json.loads((root / "processor_config.json").read_text())
        self.extract = CohereAsrFeatureExtractor(**settings["feature_extractor"])

    def make_adapters(self, model):
        build, finish = super().make_adapters(model)

        @torch.no_grad()
        def prepare(payload):
            request = payload.request
            messages, waves = parse_messages(request.inputs)
            params = request.params
            prompt = render_turn(
                self.tokenizer,
                messages,
                params.get("tools", []),
                tool_choice=params.get("tool_choice", "auto"),
                reasoning_effort=params.get("reasoning_effort", "low"),
            )
            clips = []
            for wave in waves:
                batch = self.extract([wave], sampling_rate=16000, return_tensors="pt")
                clips.extend(
                    self.encoder(batch.input_features, batch.attention_mask.sum(-1))
                )
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            return build(
                StagePayload(
                    payload.request_id,
                    request,
                    {"input_ids": ids, "clips": clips, "prompt": prompt},
                )
            )

        def decode(data):
            payload = finish(data)
            params = payload.request.params
            output_ids = payload.data["output_ids"]
            finish_reason = data.req.finished_reason
            if isinstance(finish_reason, FINISH_MATCHED_TOKEN) and (
                output_ids and output_ids[-1] in (params.get("stop_token_ids") or [])
            ):
                output_ids = output_ids[:-1]
            else:
                pass
            raw = self.tokenizer.decode(output_ids, skip_special_tokens=False)
            if isinstance(finish_reason, FINISH_MATCHED_STR):
                raw = raw.partition(finish_reason.matched)[0]
            else:
                pass
            tools = (
                [] if params.get("tool_choice") == "none" else params.get("tools", [])
            )
            decision = finish_turn(
                raw, tools, thinking=params.get("reasoning_effort", "low") != "off"
            )
            payload.data.update(
                text=decision.content,
                reasoning_content=decision.reasoning,
                tool_calls=decision.tool_calls,
                prompt=data.stage_payload.data["prompt"],
            )
            return payload

        return prepare, decode


def create_thinker(model_path, gpu_id=0, total_gpu_memory_fraction=0.74, device=None):
    return SpeechInputEngine(Path(model_path), gpu_id).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        server_args_overrides={
            "max_total_tokens": 32768,
            "ple_offload_embedding": True,
            "attention_backend": "triton",
            "moe_runner_backend": "triton",
        },
    )


def create_decode(model_path):
    def result(payload):
        return StagePayload(
            payload.request_id,
            payload.request,
            {key: value for key, value in payload.data.items() if key != "prompt"},
        )

    return SimpleScheduler(result)


def create_talker(model_path, gpu_id=0, total_gpu_memory_fraction=0.09, device=None):
    return SherrySpeech(model_path).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        server_args_overrides={
            "max_total_tokens": 8192,
            "attention_backend": "triton",
            "moe_runner_backend": "triton",
        },
    )


def create_vocoder(model_path, gpu_id=0, total_gpu_memory_fraction=0.02, device=None):
    return SherrySpeech(model_path).vocoder(gpu_id)
