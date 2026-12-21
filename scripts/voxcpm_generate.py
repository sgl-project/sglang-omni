# SPDX-License-Identifier: Apache-2.0
"""Generate one frozen VoxCPM evaluation cell without excluding failed requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as parquet
import soundfile
import torch

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.pipeline_state import store_state


class EvaluationSample:
    """Validate one untrusted dataset row before submitting inference."""

    def __init__(self, row: object) -> None:
        if not isinstance(row, dict):
            raise ValueError("dataset row must be a mapping")
        else:
            pass
        sample_id = row.get("sample_id")
        target_text = row.get("target_text")
        reference_text = row.get("ref_text")
        reference_audio = row.get("ref_audio")
        if not isinstance(sample_id, str) or not isinstance(target_text, str):
            raise ValueError("sample_id and target_text must be strings")
        elif not isinstance(reference_text, str) or not isinstance(
            reference_audio, dict
        ):
            raise ValueError("ref_text and ref_audio are required")
        else:
            pass
        reference_bytes = reference_audio.get("bytes")
        if not isinstance(reference_bytes, bytes):
            raise ValueError("ref_audio.bytes must contain encoded audio")
        else:
            pass
        self.sample_id: str = sample_id
        self.target_text: str = target_text
        self.reference_text: str = reference_text
        self.reference_bytes: bytes = reference_bytes


def record_runtime(output: Path, expected_cudnn_version: int | None) -> None:
    version = torch.backends.cudnn.version()
    process_maps = Path("/proc/self/maps")
    if process_maps.is_file():
        libraries = sorted(
            {
                fields[5]
                for line in process_maps.read_text().splitlines()
                if len(fields := line.split(maxsplit=5)) == 6
                and Path(fields[5]).name.startswith("libcudnn")
                and ".so" in fields[5]
            }
        )
    else:
        libraries = None
    runtime = {
        "torch_version": torch.__version__,
        "cudnn_version": version,
        "cudnn_libraries": libraries,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }
    output.write_text(json.dumps(runtime, indent=2) + "\n")
    if expected_cudnn_version is None:
        return
    elif version != expected_cudnn_version:
        raise RuntimeError(f"Expected cuDNN {expected_cudnn_version}, found {version}")
    elif not libraries:
        raise RuntimeError("Cannot verify mapped cuDNN libraries")
    elif len({Path(library).parent for library in libraries}) != 1:
        raise RuntimeError(f"Mixed cuDNN library directories: {libraries}")
    else:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--version", choices=["v1", "v15", "v2"], required=True)
    parser.add_argument("--language", choices=["en", "zh"], required=True)
    parser.add_argument(
        "--mode", choices=["text", "continuation", "isolated"], required=True
    )
    parser.add_argument(
        "--seedtts-eval",
        action="store_true",
        help="Run the full offline cloning split with dual conditioning for V2.",
    )
    parser.add_argument("--start-index", type=int)
    parser.add_argument("--end-index", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument(
        "--expected-cudnn-version",
        type=int,
        help="Require this PyTorch cuDNN version number and one mapped library directory.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Verify streamed PCM against the final waveform and record chunk lengths.",
    )
    arguments = parser.parse_args()
    first_index = 0 if arguments.seedtts_eval else 8
    if arguments.start_index is None:
        arguments.start_index = first_index
    else:
        pass
    if arguments.seedtts_eval:
        expected_count = 1088 if arguments.language == "en" else 2020
        if (
            arguments.mode != "continuation"
            or arguments.streaming
            or arguments.start_index != 0
            or arguments.end_index != expected_count
        ):
            raise ValueError(
                "Seed-TTS-Eval requires the full offline continuation split"
            )
        else:
            pass
    elif arguments.start_index < 8 or arguments.end_index <= arguments.start_index:
        raise ValueError("formal indices require 8 <= start-index < end-index")
    elif arguments.mode == "isolated" and arguments.version != "v2":
        raise ValueError("reference-only mode requires VoxCPM2")
    else:
        pass
    if not arguments.checkpoint.is_dir():
        raise ValueError("checkpoint must be an existing pinned snapshot directory")
    else:
        pass
    samples = parquet.read_table(arguments.dataset).to_pylist()
    if arguments.end_index > len(samples):
        raise ValueError("end-index exceeds the dataset; refusing silent truncation")
    else:
        pass
    arguments.output_directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "checkpoint": str(arguments.checkpoint.resolve()),
        "dataset": str(arguments.dataset.resolve()),
        "dataset_sha256": hashlib.sha256(arguments.dataset.read_bytes()).hexdigest(),
        "version": arguments.version,
        "language": arguments.language,
        "mode": arguments.mode,
        "start_index": arguments.start_index,
        "end_index": arguments.end_index,
        "streaming": arguments.streaming,
        "seedtts_eval": arguments.seedtts_eval,
        "expected_cudnn_version": arguments.expected_cudnn_version,
        "request_local_numerics": os.environ.get(
            "SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS"
        )
        == "1",
        "requested_numerics": {
            name: os.environ[name]
            for name in (
                "SGLANG_VOXCPM_BOUNDED_FOLD",
                "SGLANG_VOXCPM_DISABLE_DIFFUSION_GRAPH",
                "SGLANG_VOXCPM_ENABLE_ASYNC_DECODE",
                "SGLANG_VOXCPM_ENABLE_KV_REPLAY",
                "SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION",
                "SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS",
                "SGLANG_VOXCPM_ENABLE_VAE_COMPILE",
                "SGLANG_VOXCPM_FIXED_ORDER_DECODE",
                "SGLANG_VOXCPM_ISOLATE_ENCODER_SNAKE",
                "SGLANG_VOXCPM_NATIVE_DECODER_CONV",
                "SGLANG_VOXCPM_NATIVE_GQA",
                "SGLANG_VOXCPM_PROJECT_ENCODER_WINDOWS",
                "SGLANG_VOXCPM_STRIPED_DECODE",
                "SGLANG_VOXCPM_USE_LOCAL_FLASH",
                "SGLANG_VOXCPM_USE_PUBLIC_SDPA",
                "SGLANG_VOXCPM_V15_WINDOW_DECODER",
                "SGLANG_VOXCPM_V1_ROTATE_MASS_PANELS",
                "SGLANG_VOXCPM_V2_TILED_ATTENTION",
                "SGLANG_VOXCPM_VAE_DECODE_EVERY",
                "SGLANG_VOXCPM_WHOLE_UTTERANCE",
            )
            if name in os.environ
        },
        "acceptance_complete": False,
    }
    (arguments.output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    if arguments.expected_cudnn_version is not None:
        record_runtime(
            arguments.output_directory / "preflight.json",
            arguments.expected_cudnn_version,
        )
    else:
        pass
    variant: Literal["voxcpm", "voxcpm2"] = (
        "voxcpm2" if arguments.version == "v2" else "voxcpm"
    )
    builder = VoxCPMEngineBuilder(variant=variant)
    engine = builder.build(
        str(arguments.checkpoint),
        device="cuda",
        gpu_id=0,
        server_args_overrides={
            "max_running_requests": 2,
            "mem_fraction_static": 0.35,
            "cuda_graph_bs_decode": [1, 2],
        },
    )
    worker = threading.Thread(target=engine.start, daemon=True)
    worker.start()
    failures = 0
    requested_max_patches = 4096 if arguments.seedtts_eval else 512
    generation_controls: dict[str, int | float] = {
        "seed": 7,
        "cfg_value": 2.0,
        "inference_timesteps": 10,
        "min_len": 2,
    }
    try:
        (arguments.output_directory / "vae_warmup.json").write_text(
            json.dumps(builder.vae_warmup, indent=2) + "\n"
        )
        with (arguments.output_directory / "records.jsonl").open("x") as records:
            for index in range(arguments.start_index, arguments.end_index):
                sample = EvaluationSample(samples[index])
                reference_path = arguments.output_directory / f"{index}-reference.wav"
                reference_path.write_bytes(sample.reference_bytes)
                record: dict[
                    str,
                    str
                    | int
                    | float
                    | bool
                    | None
                    | list[int]
                    | dict[str, int | float],
                ] = {
                    "index": index,
                    "sample_id": sample.sample_id,
                    "language": arguments.language,
                    "mode": arguments.mode,
                    "version": arguments.version,
                    "implementation": "omni",
                    "partition": "seedtts_eval" if arguments.seedtts_eval else "formal",
                    **generation_controls,
                    "requested_max_patches": requested_max_patches,
                    "reference_sha256": hashlib.sha256(
                        sample.reference_bytes
                    ).hexdigest(),
                }
                started = time.monotonic()
                try:
                    parameters: dict[str, str | int | float] = dict(generation_controls)
                    if arguments.mode != "text":
                        parameters["ref_audio"] = str(reference_path.resolve())
                    else:
                        pass
                    if arguments.mode == "continuation":
                        parameters["ref_text"] = sample.reference_text
                    else:
                        pass
                    if arguments.seedtts_eval and arguments.version == "v2":
                        parameters["reference_mode"] = "ref_continuation"
                    else:
                        pass
                    request_id = f"{arguments.language}-{index}-{arguments.mode}"
                    payload = StagePayload(
                        request_id=request_id,
                        request=OmniRequest(
                            inputs={"text": sample.target_text},
                            params={
                                "max_new_tokens": requested_max_patches,
                                "stream": arguments.streaming,
                            },
                            metadata={"tts_params": parameters},
                        ),
                        data={},
                    )
                    state = build_voxcpm_state(payload, variant=variant)
                    record["recipe"] = state.reference_mode
                    store_state(payload, state)
                    engine.inbox.put(
                        IncomingMessage(
                            request_id=request_id, type="new_request", data=payload
                        )
                    )
                    streamed_audio = bytearray()
                    chunk_samples: list[int] = []
                    stream_error: str | None = None
                    stream_rate: int | None = None
                    while True:
                        message = engine.outbox.get(timeout=180)
                        if message.request_id != request_id:
                            raise RuntimeError(
                                "unexpected response to serial evaluation request"
                            )
                        elif message.type == "error":
                            raise RuntimeError(str(message.data))
                        elif message.type == "stream":
                            # Drain the request through its terminal message even on malformed chunks.
                            chunk = message.data
                            if not arguments.streaming:
                                stream_error = (
                                    "unexpected stream for non-streaming request"
                                )
                            elif not isinstance(chunk, dict):
                                stream_error = "invalid stream payload"
                            else:
                                audio = chunk.get("audio_waveform")
                                rate = chunk.get("sample_rate")
                                if (
                                    not isinstance(audio, bytes)
                                    or not audio
                                    or len(audio) % np.dtype(np.float32).itemsize
                                    or chunk.get("audio_waveform_dtype") != "float32"
                                    or not isinstance(rate, int)
                                    or rate <= 0
                                    or (stream_rate is not None and rate != stream_rate)
                                ):
                                    stream_error = "invalid waveform chunk or inconsistent sample rate"
                                else:
                                    stream_rate = rate
                                    streamed_audio.extend(audio)
                                    chunk_samples.append(
                                        len(audio) // np.dtype(np.float32).itemsize
                                    )
                        elif message.type == "result":
                            result = message.data.data
                            if stream_error is not None:
                                raise ValueError(stream_error)
                            elif arguments.streaming:
                                record["chunk_samples"] = chunk_samples
                                if (
                                    not chunk_samples
                                    or stream_rate != result["sample_rate"]
                                    or streamed_audio != result["audio_waveform_bytes"]
                                ):
                                    raise ValueError(
                                        "streamed PCM differs from final waveform"
                                    )
                                else:
                                    pass
                            else:
                                pass
                            terminal_audio = result.get("audio_waveform")
                            if (
                                not isinstance(terminal_audio, bytes)
                                or terminal_audio != result["audio_waveform_bytes"]
                                or result.get("audio_waveform_dtype") != "float32"
                                or result.get("audio_waveform_shape")
                                != [
                                    len(terminal_audio) // np.dtype(np.float32).itemsize
                                ]
                            ):
                                raise ValueError("inconsistent terminal audio payload")
                            else:
                                waveform = np.frombuffer(
                                    terminal_audio, dtype=np.float32
                                )
                            sample_rate = result["sample_rate"]
                            record["finish_reason"] = result.get("finish_reason")
                            record["effective_generation"] = result.get(
                                "generation_kwargs"
                            )
                            record["completion_tokens"] = result.get(
                                "completion_tokens"
                            )
                            break
                        else:
                            pass
                    if not waveform.size or not np.isfinite(waveform).all():
                        raise ValueError("generated audio must be nonempty and finite")
                    else:
                        pass
                    audio_path = arguments.output_directory / f"{index}.wav"
                    soundfile.write(audio_path, waveform, sample_rate, subtype="FLOAT")
                    record.update(
                        status="success",
                        audio_path=str(audio_path),
                        samples=int(waveform.size),
                        sample_rate=int(sample_rate),
                        audio_sha256=hashlib.sha256(
                            audio_path.read_bytes()
                        ).hexdigest(),
                    )
                except Exception as error:
                    failures += 1
                    record.update(
                        status="failed", error=f"{type(error).__name__}: {error}"
                    )
                finally:
                    record["elapsed_seconds"] = time.monotonic() - started
                    records.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.flush()
                    print(json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        engine.stop()
        worker.join(timeout=10)
    record_runtime(
        arguments.output_directory / "runtime.json", arguments.expected_cudnn_version
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
