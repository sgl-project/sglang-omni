# SPDX-License-Identifier: Apache-2.0
"""Incremental acoustic units on the synchronous dots.tts scheduler."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.scheduling.dots_tts.payload_types import DotsTTSState
from sglang_omni.scheduling.dots_tts.request_builders import (
    DotsTTSSGLangRequestData,
    build_incremental_dots_tts_request,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

ENGINE_UNIT_TIMEOUT_SECONDS = 120.0
ENGINE_IDLE_SLEEP_SECONDS = 0.001


@dataclass(kw_only=True)
class DotsUnitRequest:
    """One acoustic patch step that the shared dots.tts engine runs as a session append."""

    input_ids: list[int]
    speaker_embedding: torch.Tensor
    speaker_scale: float
    num_steps: int
    guidance_scale: float
    eos_threshold: float
    seed: int | None
    control_token_id: int
    vocab_size: int
    max_audio_patches: int
    check_eos: bool
    preroll_patches: tuple[torch.Tensor, ...]


@dataclass(kw_only=True)
class DotsUnitResult:
    """Denormalized latent patches and EOS status of one finished session append."""

    latent_patches: list[torch.Tensor]
    is_preroll: bool
    eos_reached: bool


class DotsSessionAdapter(ARSessionAdapter):
    """Maps acoustic patch steps onto incremental dots.tts session units and keeps their results."""

    def __init__(self, model_runner: DotsTTSModelRunner) -> None:
        self.model_runner = model_runner
        self.completed_results: dict[str, DotsUnitResult] = {}

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> DotsTTSSGLangRequestData:
        unit_request = payload.data
        assert isinstance(
            unit_request, DotsUnitRequest
        ), f"dots.tts unit {payload.request_id} carries no DotsUnitRequest"
        return build_incremental_dots_tts_request(
            payload,
            session_id=session_identity.id,
            input_ids=unit_request.input_ids,
            vocab_size=unit_request.vocab_size,
            control_token_id=unit_request.control_token_id,
            max_new_tokens=1,
            state=DotsTTSState(
                speaker_embedding=unit_request.speaker_embedding,
                speaker_scale=unit_request.speaker_scale,
                num_steps=unit_request.num_steps,
                guidance_scale=unit_request.guidance_scale,
                eos_threshold=unit_request.eos_threshold,
                seed=unit_request.seed,
            ),
            max_audio_patches=unit_request.max_audio_patches,
            check_eos=unit_request.check_eos,
            preroll_patches=unit_request.preroll_patches,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        assert isinstance(request_data, DotsTTSSGLangRequestData)
        self.completed_results[request_data.stage_payload.request_id] = DotsUnitResult(
            latent_patches=[patch.detach() for patch in request_data.latent_patches],
            is_preroll=not request_data.check_eos
            and request_data.session_patch_index <= len(request_data.preroll_patches),
            eos_reached=bool(request_data.eos_reached),
        )
        return request_data.stage_payload

    def close(self, session_identity: SessionIdentity) -> None:
        self.model_runner.release_session(session_identity.id)

    def run_units(
        self,
        scheduler: OmniScheduler[DotsTTSSGLangRequestData],
        payloads: list[StagePayload],
    ) -> dict[str, DotsUnitResult]:
        """Run one group of session appends on a dedicated synchronous scheduler."""
        request_ids = [payload.request_id for payload in payloads]
        deadline = time.monotonic() + ENGINE_UNIT_TIMEOUT_SECONDS
        try:
            scheduler.process_input_requests(payloads)
            while True:
                finished = all(
                    request_id in self.completed_results for request_id in request_ids
                )
                scheduler.process_input_requests([])
                ran_batch = scheduler.run_normal_batch()
                failure = None
                while not scheduler.outbox.empty():
                    message = scheduler.outbox.get_nowait()
                    if message.type == "error" and failure is None:
                        failure = message
                    else:
                        pass
                if failure is not None:
                    raise RuntimeError(
                        f"dots.tts unit {failure.request_id} failed: {failure.data}"
                    )
                elif finished and ran_batch:
                    raise RuntimeError("dots.tts engine is not idle after its units")
                elif finished:
                    return {
                        request_id: self.completed_results[request_id]
                        for request_id in request_ids
                    }
                elif time.monotonic() > deadline:
                    raise RuntimeError(
                        f"dots.tts units did not finish within {ENGINE_UNIT_TIMEOUT_SECONDS}s"
                    )
                elif not ran_batch:
                    time.sleep(ENGINE_IDLE_SLEEP_SECONDS)
                else:
                    pass
        finally:
            for request_id in request_ids:
                if request_id in self.completed_results:
                    self.completed_results.pop(request_id)
                else:
                    scheduler.abort(request_id)
