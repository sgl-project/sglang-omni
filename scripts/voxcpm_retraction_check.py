# SPDX-License-Identifier: Apache-2.0
"""Compare live VoxCPM generation with and without scheduler KV retraction."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.pipeline_state import store_state


@dataclass(kw_only=True)
class WaveformComparison:
    control_samples: int
    retracted_samples: int
    sample_exact: bool
    rmse: float | None


def identical_pcm(control: torch.Tensor, candidate: torch.Tensor) -> bool:
    """Compare PCM bytes, including the sign bit of zero samples."""
    return control.dtype == candidate.dtype and torch.equal(
        control.contiguous().view(torch.uint8), candidate.contiguous().view(torch.uint8)
    )


def compare_waveforms(
    control: torch.Tensor, retracted: torch.Tensor
) -> WaveformComparison:
    if control.ndim != 1 or retracted.ndim != 1:
        raise ValueError("comparison requires mono waveforms")
    elif not control.numel() or not retracted.numel():
        raise ValueError("comparison requires nonempty waveforms")
    elif not torch.isfinite(control).all() or not torch.isfinite(retracted).all():
        raise ValueError("comparison requires finite waveforms")
    else:
        pass
    equal_shapes = control.shape == retracted.shape
    return WaveformComparison(
        control_samples=control.numel(),
        retracted_samples=retracted.numel(),
        sample_exact=identical_pcm(control, retracted),
        rmse=(
            float((control.double() - retracted.double()).square().mean().sqrt())
            if equal_shapes
            else None
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--variant", choices=["voxcpm", "voxcpm2"], required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument(
        "--text",
        default="A retracted request must preserve its generated acoustic history. "
        * 6,
    )
    parser.add_argument("--max-patches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--reference-text")
    parser.add_argument("--cfm-steps", type=int, default=10)
    parser.add_argument("--retractions", type=int, default=1)
    arguments = parser.parse_args()
    if os.environ.get("SGLANG_VOXCPM_ENABLE_KV_REPLAY") != "1":
        raise ValueError("set SGLANG_VOXCPM_ENABLE_KV_REPLAY=1 explicitly")
    else:
        pass
    if (
        arguments.retractions < 1
        or arguments.cfm_steps < 1
        or arguments.max_patches < 1
    ):
        raise ValueError("retraction count, CFM steps and patch cap must be positive")
    elif (
        arguments.reference_audio is not None
        and not arguments.reference_audio.is_file()
    ):
        raise ValueError("reference audio must be an existing file")
    elif arguments.reference_text is not None and arguments.reference_audio is None:
        raise ValueError("reference transcript requires reference audio")
    elif (
        arguments.variant == "voxcpm"
        and arguments.reference_audio is not None
        and not arguments.reference_text
    ):
        raise ValueError("declared VoxCPM 1.x reference checks require a transcript")
    else:
        pass
    generation_parameters: dict[str, str | int] = {
        "seed": arguments.seed,
        "inference_timesteps": arguments.cfm_steps,
    }
    if arguments.reference_audio is not None:
        generation_parameters["ref_audio"] = str(arguments.reference_audio.resolve())
    else:
        pass
    if arguments.reference_text is not None:
        generation_parameters["ref_text"] = arguments.reference_text
    else:
        pass
    arguments.output_directory.mkdir(parents=True, exist_ok=False)
    try:
        builder = VoxCPMEngineBuilder(variant=arguments.variant)
        engine = builder.build(
            arguments.checkpoint,
            device="cuda",
            gpu_id=0,
            server_args_overrides={
                "max_running_requests": 2,
                "mem_fraction_static": 0.35,
                "cuda_graph_bs_decode": [1, 2],
                "enable_deterministic_inference": arguments.deterministic,
            },
        )
    except Exception as error:
        (arguments.output_directory / "failure.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "phase": "engine_build",
                    "error": f"{type(error).__name__}: {error}",
                    "checkpoint": arguments.checkpoint,
                    "variant": arguments.variant,
                    "deterministic": arguments.deterministic,
                    "generation_parameters": generation_parameters,
                    "acceptance_complete": False,
                },
                indent=2,
            )
            + "\n"
        )
        raise
    runner = builder.runner
    assert runner is not None
    initial_kv = engine.token_to_kv_pool_allocator.available_size()
    initial_slots = engine.req_to_token_pool.available_size()
    worker = threading.Thread(target=engine.start, daemon=True)
    worker.start()
    waveforms: dict[str, torch.Tensor] = {}
    finishes: dict[str, str | int | None] = {}
    chunk_samples: dict[str, list[int]] = {}
    invalid_chunk_metadata: dict[str, list[int]] = {}
    invalid_terminal_audio: list[str] = []
    effective_generation: dict[str, dict[str, int | float]] = {}
    pauses: list[dict[str, str | int | bool]] = []
    try:
        for request_id in ("control", "retracted"):
            payload = StagePayload(
                request_id=request_id,
                request=OmniRequest(
                    inputs={"text": arguments.text},
                    params={"max_new_tokens": arguments.max_patches, "stream": True},
                    metadata={"tts_params": generation_parameters},
                ),
                data={},
            )
            store_state(payload, build_voxcpm_state(payload, variant=arguments.variant))
            engine.inbox.put(
                IncomingMessage(request_id=request_id, type="new_request", data=payload)
            )
            chunks: list[torch.Tensor] = []
            chunk_formats: list[tuple[int | None, str | None, list[int] | None]] = []
            retraction_count = 0
            while True:
                message = engine.outbox.get(timeout=180)
                if message.request_id != request_id:
                    continue
                elif message.type == "error":
                    raise RuntimeError(str(message.data))
                elif message.type == "stream":
                    chunk_formats.append(
                        (
                            message.data.get("sample_rate"),
                            message.data.get("audio_waveform_dtype"),
                            message.data.get("audio_waveform_shape"),
                        )
                    )
                    chunks.append(
                        torch.from_numpy(
                            np.frombuffer(
                                message.data["audio_waveform"], dtype=np.float32
                            ).copy()
                        )
                    )
                    if (
                        request_id == "retracted"
                        and retraction_count < arguments.retractions
                    ):
                        pause = engine.admin("pause_generation", {"mode": "retract"})
                        details = pause.get("data")
                        if not pause["success"] or not isinstance(details, dict):
                            raise RuntimeError(f"Retraction failed: {pause}")
                        else:
                            pass
                        count = details.get("num_paused_requests")
                        if count != 1:
                            raise RuntimeError(
                                f"Expected one actual retraction: {pause}"
                            )
                        else:
                            pass
                        pauses.append(
                            {"request_id": request_id, "retracted_requests": 1}
                        )
                        resume = engine.admin(
                            "continue_generation", {"torch_empty_cache": False}
                        )
                        if not resume["success"]:
                            raise RuntimeError(f"Resume failed: {resume}")
                        else:
                            retraction_count += 1
                    else:
                        pass
                elif message.type == "result":
                    result = message.data.data
                    waveform = torch.from_numpy(
                        np.frombuffer(
                            result["audio_waveform_bytes"], dtype=np.float32
                        ).copy()
                    )
                    if not chunks or not identical_pcm(torch.cat(chunks), waveform):
                        raise RuntimeError(
                            "Final waveform differs from concatenated stream"
                        )
                    else:
                        pass
                    if (
                        result.get("audio_waveform") != result["audio_waveform_bytes"]
                        or result.get("audio_waveform_dtype") != "float32"
                        or result.get("audio_waveform_shape") != [waveform.numel()]
                    ):
                        invalid_terminal_audio.append(request_id)
                    else:
                        pass
                    chunk_samples[request_id] = [chunk.numel() for chunk in chunks]
                    invalid_chunk_metadata[request_id] = [
                        index
                        for index, (rate, dtype, shape) in enumerate(chunk_formats)
                        if rate != result.get("sample_rate")
                        or shape != [chunk_samples[request_id][index]]
                        or dtype != "float32"
                        or not chunk_samples[request_id][index]
                    ]
                    waveforms[request_id] = waveform
                    effective_generation[request_id] = dict(result["generation_kwargs"])
                    finishes[f"{request_id}_reason"] = result.get("finish_reason")
                    finishes[f"{request_id}_patches"] = result.get("completion_tokens")
                    finishes[f"{request_id}_sample_rate"] = result.get("sample_rate")
                    break
                else:
                    pass
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if (
                    not runner.request_states
                    and engine.token_to_kv_pool_allocator.available_size() == initial_kv
                ):
                    break
                else:
                    time.sleep(0.01)
            if runner.request_states or runner.model.model.state_pool.request_rows:
                raise RuntimeError("Request ownership was not reclaimed")
            elif engine.token_to_kv_pool_allocator.available_size() != initial_kv:
                raise RuntimeError("KV capacity was not reclaimed")
            elif engine.req_to_token_pool.available_size() != initial_slots:
                raise RuntimeError("Request slots were not reclaimed")
            else:
                pass
        valid_finishes = True
        for request_id, controls in effective_generation.items():
            patches = finishes[f"{request_id}_patches"]
            reason = finishes[f"{request_id}_reason"]
            budget = controls.get("max_new_tokens")
            minimum = controls.get("min_len")
            if not (
                type(patches) is int
                and type(budget) is int
                and type(minimum) is int
                and 0 <= minimum < budget <= arguments.max_patches
                and 0 < patches <= budget
                and (
                    (reason == "length" and patches == budget)
                    or (reason == "stop" and patches - 1 > minimum)
                )
            ):
                valid_finishes = False
                break
            else:
                pass
        control = effective_generation["control"]
        metadata_exact = (
            valid_finishes
            and control == effective_generation["retracted"]
            and control.get("seed") == arguments.seed
            and control.get("inference_timesteps") == arguments.cfm_steps
            and not invalid_terminal_audio
            and not any(invalid_chunk_metadata.values())
            and chunk_samples["control"] == chunk_samples["retracted"]
            and all(
                finishes.get(f"control_{field}") is not None
                and finishes[f"control_{field}"] == finishes.get(f"retracted_{field}")
                for field in ("reason", "patches", "sample_rate")
            )
        )
        comparison = compare_waveforms(waveforms["control"], waveforms["retracted"])
        torch.save(waveforms, arguments.output_directory / "waveforms.pt")
        report = {
            "comparison": asdict(comparison),
            "metadata_exact": metadata_exact,
            "effective_generation": effective_generation,
            "chunk_samples": chunk_samples,
            "invalid_chunk_metadata": invalid_chunk_metadata,
            "invalid_terminal_audio": invalid_terminal_audio,
            "finishes": finishes,
            "pauses": pauses,
            "deterministic": arguments.deterministic,
            "generation_parameters": generation_parameters,
            "requested_retractions": arguments.retractions,
            "requested_max_patches": arguments.max_patches,
            "input_text": arguments.text,
            "resources_reclaimed": True,
            "acceptance_complete": False,
        }
        (arguments.output_directory / "results.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2))
        return int(
            not comparison.sample_exact
            or not metadata_exact
            or len(pauses) != arguments.retractions
        )
    except Exception as error:
        torch.save(waveforms, arguments.output_directory / "partial-waveforms.pt")
        (arguments.output_directory / "failure.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "finishes": finishes,
                    "pauses": pauses,
                    "requested_retractions": arguments.retractions,
                    "generation_parameters": generation_parameters,
                    "acceptance_complete": False,
                },
                indent=2,
            )
            + "\n"
        )
        raise
    finally:
        engine.stop()
        worker.join(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
