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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--version", choices=["v1", "v15", "v2"], required=True)
    parser.add_argument("--language", choices=["en", "zh"], required=True)
    parser.add_argument(
        "--mode", choices=["text", "continuation", "isolated"], required=True
    )
    parser.add_argument("--start-index", type=int, default=8)
    parser.add_argument("--end-index", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.start_index < 8 or arguments.end_index <= arguments.start_index:
        raise ValueError("formal indices require 8 <= start-index < end-index")
    elif arguments.mode == "isolated" and arguments.version != "v2":
        raise ValueError("reference-only mode requires VoxCPM2")
    elif not arguments.checkpoint.is_dir():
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
        "request_local_numerics": os.environ.get(
            "SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS"
        )
        == "1",
        "acceptance_complete": False,
    }
    (arguments.output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    variant: Literal["voxcpm", "voxcpm2"] = (
        "voxcpm2" if arguments.version == "v2" else "voxcpm"
    )
    engine = VoxCPMEngineBuilder(variant=variant).build(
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
    try:
        with (arguments.output_directory / "records.jsonl").open("x") as records:
            for index in range(arguments.start_index, arguments.end_index):
                sample = EvaluationSample(samples[index])
                reference_path = arguments.output_directory / f"{index}-reference.wav"
                reference_path.write_bytes(sample.reference_bytes)
                record: dict[
                    str, str | int | float | bool | None | dict[str, int | float]
                ] = {
                    "index": index,
                    "sample_id": sample.sample_id,
                    "language": arguments.language,
                    "mode": arguments.mode,
                    "version": arguments.version,
                    "implementation": "omni",
                    "partition": "formal",
                    "seed": 7,
                    "cfg_value": 2.0,
                    "inference_timesteps": 10,
                    "min_len": 2,
                    "requested_max_patches": 512,
                    "reference_sha256": hashlib.sha256(
                        sample.reference_bytes
                    ).hexdigest(),
                }
                started = time.monotonic()
                try:
                    parameters: dict[str, str | int | float] = {
                        "seed": 7,
                        "cfg_value": 2.0,
                        "inference_timesteps": 10,
                        "min_len": 2,
                    }
                    if arguments.mode != "text":
                        parameters["ref_audio"] = str(reference_path.resolve())
                    else:
                        pass
                    if arguments.mode == "continuation":
                        parameters["ref_text"] = sample.reference_text
                    else:
                        pass
                    request_id = f"{arguments.language}-{index}-{arguments.mode}"
                    payload = StagePayload(
                        request_id=request_id,
                        request=OmniRequest(
                            inputs={"text": sample.target_text},
                            params={"max_new_tokens": 512},
                            metadata={"tts_params": parameters},
                        ),
                        data={},
                    )
                    store_state(payload, build_voxcpm_state(payload, variant=variant))
                    engine.inbox.put(
                        IncomingMessage(
                            request_id=request_id, type="new_request", data=payload
                        )
                    )
                    while True:
                        message = engine.outbox.get(timeout=180)
                        if message.request_id != request_id:
                            raise RuntimeError(
                                "unexpected response to serial evaluation request"
                            )
                        elif message.type == "error":
                            raise RuntimeError(str(message.data))
                        elif message.type == "result":
                            result = message.data.data
                            waveform = np.frombuffer(
                                result["audio_waveform_bytes"], dtype=np.float32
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
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
