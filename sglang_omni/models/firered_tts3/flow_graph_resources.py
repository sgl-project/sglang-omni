# SPDX-License-Identifier: Apache-2.0
"""CUDA graph replay resources and precision validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, TypedDict

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang_omni.models.firered_tts3.conv_cache import Conv1dWeightCache
from sglang_omni.models.firered_tts3.ffn_gemm import FfnGemmMode
from sglang_omni.models.firered_tts3.flow_precision import FlowPrecisionGate
from sglang_omni.models.firered_tts3.flow_time_cache import (
    TimeCacheUnavailable,
    TimeGemmMode,
    TimeGemmTable,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)

logger = logging.getLogger(__name__)

# note (kermit): Warmup settles cuDNN/cuBLAS autotuning before graph capture.
WARMUP_ITERATIONS = 3


class FlowGraphCounters(TypedDict):
    calls: int
    hits: int
    captures: int
    eager: int
    padded: int
    optimized_captures: int
    optimization_fallbacks: int
    ffn_captures: int
    ffn_fallbacks: int


@dataclass
class FlowGraphEntry:
    """Captured graph and the tensors retained for replay."""

    graph: ReplayableGraph
    # note (kermit): Graph replay updates the flow-state tail in place.
    xt: torch.Tensor  # [B, history+patch, redae_dim]
    cond: torch.Tensor  # [B, history+patch, cond_channels]
    cfg: torch.Tensor  # [B, 1, 1] fp32 per-row CFG scale
    time_table: TimeGemmTable | None = None
    dispatch_modes: tuple[TorchDispatchMode, ...] = ()
    t_span: torch.Tensor | None = None
    replay_streams: dict[tuple[int | None, int], torch.cuda.Stream] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def record_replay_stream(self, stream: torch.cuda.Stream) -> None:
        """Register cached tensors once per replay stream; this does not serialize use."""
        stream_key = (stream.device.index, stream.cuda_stream)
        if stream_key in self.replay_streams:
            return
        else:
            pass
        for tensor in (self.xt, self.cond, self.cfg):
            tensor.record_stream(stream)
        if self.t_span is not None:
            self.t_span.record_stream(stream)
        else:
            pass
        if self.time_table is not None:
            for timestep_values in self.time_table.steps:
                for time_gemm_value in timestep_values.values():
                    time_gemm_value.output.record_stream(stream)
        else:
            pass
        for mode in self.dispatch_modes:
            if isinstance(mode, Conv1dWeightCache):
                for cached_weight in mode.weights.values():
                    cached_weight.packed.record_stream(stream)
                if mode.controlled_plan is not None:
                    mode.controlled_plan.workspace.record_stream(stream)
                else:
                    pass
            elif isinstance(mode, FfnGemmMode):
                mode.record_stream(stream)
            else:
                pass
        # note (Codex): replay bypasses Python dispatch, so retain each registered stream.
        self.replay_streams[stream_key] = stream


class FlowCaptureBody(Protocol):
    def __call__(
        self,
        flow_state: torch.Tensor,
        conditioning: torch.Tensor,
        guidance_scales: torch.Tensor,
        active_modes: tuple[TorchDispatchMode, ...],
        *,
        observed: bool = False,
    ) -> torch.Tensor: ...


def check_flow_precision(
    stage: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    gate: FlowPrecisionGate,
    probe: int,
    batch_size: int,
) -> None:
    result = gate.compare(actual, expected)
    logger.info(
        f"Flow capture gate: bucket={batch_size} probe={probe} stage={stage} "
        f"accepted={result.accepted} byte_exact={result.byte_exact} "
        f"schema_valid={result.schema_valid} finite={result.finite} "
        f"max_abs={result.max_abs} rmse={result.rmse} "
        f"worst_row_nrmse={result.worst_row_nrmse} "
        f"out_of_bounds={result.out_of_bounds} atol={gate.atol} rtol={gate.rtol}"
    )
    if not result.accepted:
        comparison = "exact" if gate.atol == gate.rtol == 0 else "tolerance"
        raise TimeCacheUnavailable(
            f"Complete Flow {comparison} gate failed for {stage}, probe {probe}"
        )
    else:
        pass


def prepare_flow_probes(
    flow_state: torch.Tensor,
    conditioning: torch.Tensor,
    guidance_scales: torch.Tensor,
    time_mode: TimeGemmMode | None,
    strict_gate: FlowPrecisionGate,
    body: FlowCaptureBody,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Validate baseline and time-cache outputs before capturing replay graphs."""
    probes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    generator = torch.Generator(device=flow_state.device).manual_seed(41729)
    for probe in range(3):
        if probe == 0:
            probe_flow_state = torch.zeros_like(flow_state)
            probe_conditioning = torch.zeros_like(conditioning)
            probe_guidance_scales = torch.zeros_like(guidance_scales)
        else:
            probe_flow_state = torch.randn(
                flow_state.shape,
                device=flow_state.device,
                dtype=flow_state.dtype,
                generator=generator,
            )
            probe_conditioning = torch.randn(
                conditioning.shape,
                device=conditioning.device,
                dtype=conditioning.dtype,
                generator=generator,
            )
            probe_guidance_scales = torch.full_like(
                guidance_scales, 1.2 if probe == 1 else 2.0
            )
        expected = body(
            probe_flow_state.clone(), probe_conditioning, probe_guidance_scales, ()
        )
        probes.append(
            (probe_flow_state, probe_conditioning, probe_guidance_scales, expected)
        )
        observed = body(
            probe_flow_state.clone(),
            probe_conditioning,
            probe_guidance_scales,
            (),
            observed=True,
        )
        check_flow_precision(
            "observed", observed, expected, strict_gate, probe, flow_state.shape[0]
        )
        if time_mode is not None:
            cached_time = body(
                probe_flow_state.clone(),
                probe_conditioning,
                probe_guidance_scales,
                (time_mode,),
                observed=True,
            )
            check_flow_precision(
                "time", cached_time, expected, strict_gate, probe, flow_state.shape[0]
            )
        else:
            pass
    return probes


@dataclass(kw_only=True)
class CaptureResources:
    """Graph backend, pool and capture stream shared by every bucket on one device."""

    graph_backend: DeviceGraphBackend
    graph_pool: DeviceGraphPool
    # note (kermit): A dedicated capture stream prevents cuBLAS workspace races across graph families.
    capture_stream: torch.Stream


class FlowGraphResources:
    """Keep the graph pool and capture stream alive across bucket captures."""

    def __init__(self, device: torch.device) -> None:
        self.device: torch.device = device
        # note (siju-samuel): Resolved on the first capture so building a runner
        # never reaches the accelerator runtime.
        self.capture_resources: CaptureResources | None = None

    def resources_for_capture(self) -> CaptureResources:
        """The device graph resources, resolved once per device."""
        if self.capture_resources is not None:
            return self.capture_resources
        else:
            pass
        graph_backend = current_platform.get_device_graph_backend(self.device)
        if graph_backend is None:
            raise RuntimeError(
                f"{self.device.type} has no device graph backend for flow capture"
            )
        else:
            pass
        self.capture_resources = CaptureResources(
            graph_backend=graph_backend,
            graph_pool=graph_backend.graph_pool_handle(),
            capture_stream=torch.get_device_module(self.device).Stream(
                device=self.device
            ),
        )
        return self.capture_resources

    def capture_graph(
        self,
        flow_state: torch.Tensor,
        conditioning: torch.Tensor,
        guidance_scales: torch.Tensor,
        active_modes: tuple[TorchDispatchMode, ...],
        gate: FlowPrecisionGate | None,
        probes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        patch_size: int,
        body: FlowCaptureBody,
    ) -> ReplayableGraph:
        resources = self.resources_for_capture()
        try:
            for _ in range(WARMUP_ITERATIONS):
                body(
                    flow_state,
                    conditioning,
                    guidance_scales,
                    active_modes,
                    observed=bool(active_modes),
                )
            torch.get_device_module(self.device).synchronize()
            with resources.graph_backend.capture(
                pool=resources.graph_pool,
                stream=resources.capture_stream,
                thread_local_errors=True,
            ) as graph:
                body(
                    flow_state,
                    conditioning,
                    guidance_scales,
                    active_modes,
                    observed=bool(active_modes),
                )
            if gate is not None:
                for probe, (
                    probe_flow_state,
                    probe_conditioning,
                    probe_guidance_scales,
                    expected,
                ) in enumerate(probes):
                    flow_state.copy_(probe_flow_state)
                    conditioning.copy_(probe_conditioning)
                    guidance_scales.copy_(probe_guidance_scales)
                    graph.replay()
                    check_flow_precision(
                        "replay",
                        flow_state[:, -patch_size:],
                        expected,
                        gate,
                        probe,
                        flow_state.shape[0],
                    )
            else:
                pass
        except Exception:
            # note (siju-samuel): the rejected graph may have been the pool's last, and
            # XPU asserts use_count > 0 when a later capture reuses a released handle.
            self.capture_resources = None
            raise
        return graph
