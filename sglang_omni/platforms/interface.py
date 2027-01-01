"""SGLang Omni hardware platform hooks."""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TypedDict

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.platforms.device_mixin import DeviceMixin

from sglang_omni.utils.gpu_memory import narrow_visible_devices
from sglang_omni.utils.misc import normalize_quantization

if TYPE_CHECKING:
    from sglang_omni.comm.data_ref import TransportKind
    from sglang_omni.pipeline.stage_workers import (
        StageLaunchConfig,
        StageWorkerProcessSpec,
    )
    from sglang_omni.platforms.device_graph import DeviceGraphBackend
    from sglang_omni.profiler.torch_profiler import TorchProfiler
else:
    pass


class AttentionDefaults(TypedDict, total=False):
    attention_backend: str
    mm_attention_backend: str
    enable_lean_attention: bool


# Note(yzxiao): Joint RoPE rotates all supplied Q/K heads in place. Same-dtype
# Q/K have shapes [T, Hq, D] and [T, Hk, D], a contiguous last dimension,
# and matching head strides.
# The contiguous FP32 [P, D] cache stores cos then sin; contiguous int32/int64
# positions [T] index its rows. All tensors share a device. Cache and positions
# are read-only; this operation does not apply Q/K norm or write KV caches.
# is_neox selects half-split (True) or interleaved (False) rotation. Providers
# use the caller's stream and support graph capture after their real warmup.
class JointRopeInplaceKernel(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        *,
        is_neox: bool,
    ) -> None: ...


class JointRopeInplaceWithKVCacheKernel(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        out_loc: torch.Tensor,
        *,
        is_neox: bool,
    ) -> None: ...


# Optional platform overlap-add for one windowed [B, win_length, T] tensor; the
# window length is frames.shape[1]. The output covers (T - 1) * hop_length +
# win_length samples. Callers pass the signal and its window envelope separately.
class OverlapAddImpl(Protocol):
    def __call__(self, frames: torch.Tensor, *, hop_length: int) -> torch.Tensor: ...


class RMSNormKernel(Protocol):
    def __call__(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> torch.Tensor: ...


class BackendPolicyModelConfig(Protocol):
    quantization: str | None


class BackendPolicyServerArgs(Protocol):
    quantization: str | None
    attention_backend: str | None
    prefill_attention_backend: str | None
    decode_attention_backend: str | None


class RMSNormCall(Protocol):
    """A norm call with the F.rms_norm signature.

    Model code calls this shape, so the plain path is F.rms_norm itself.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        normalized_shape: tuple[int, ...],
        weight: torch.Tensor | None,
        variance_epsilon: float,
    ) -> torch.Tensor: ...


class RMSNormAddKernel(Protocol):
    """Fused residual += hidden_states plus RMSNorm.

    Returns the normalized tensor and the updated residual sum, so the caller
    does not issue a separate add.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def reference_joint_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
) -> None:
    """Rotate packed query and key views in float32 with one cache row per token."""
    coefficients = cos_sin_cache.index_select(0, positions).unsqueeze(1)
    cosine, sine = coefficients.chunk(2, dim=-1)
    pair_axis = -2 if is_neox else -1
    pair_shape = (2, -1) if is_neox else (-1, 2)
    for tensor in (q, k):
        first, second = tensor.float().unflatten(-1, pair_shape).unbind(pair_axis)
        rotated = torch.stack(
            (
                torch.addcmul(-second * sine, first, cosine),
                torch.addcmul(first * sine, second, cosine),
            ),
            dim=pair_axis,
        )
        tensor.copy_(rotated.flatten(-2))


def reference_rmsnorm(
    hidden_states: torch.Tensor, weight: torch.Tensor, variance_epsilon: float
) -> torch.Tensor:
    """RMS normalization in float32, returned in the input dtype."""
    normalized = hidden_states.float()
    normalized = normalized * torch.rsqrt(
        normalized.pow(2).mean(dim=-1, keepdim=True) + variance_epsilon
    )
    return (normalized * weight).to(hidden_states.dtype)


def build_cuda_compatible_stage_process_env(
    spec: StageLaunchConfig,
    env: Mapping[str, str] | None,
    native_visibility_variable: str,
) -> dict[str, str]:
    """Build a CUDA-compatible worker environment from a native device mask."""
    source_env = env if env is not None else os.environ
    native_visible = source_env.get(native_visibility_variable)
    visibility_variable = (
        native_visibility_variable if native_visible else "CUDA_VISIBLE_DEVICES"
    )
    original_visible_devices = source_env.get(visibility_variable)
    # note (zijiecode): Native masks win; CUDA stays aligned for locks and physical-device helpers.
    if spec.allow_child_processes and spec.owned_gpu_ids:
        # Native children inherit this mask; narrowing keeps unpinned host threads on owned GPUs.
        owned_visible_devices = narrow_visible_devices(
            original_visible_devices,
            spec.owned_gpu_ids,
            visibility_variable,
        )
        if native_visible:
            return {
                "CUDA_VISIBLE_DEVICES": owned_visible_devices,
                native_visibility_variable: owned_visible_devices,
            }
        else:
            return {"CUDA_VISIBLE_DEVICES": owned_visible_devices}
    elif spec.tp_size <= 1:
        return {}
    else:
        pass

    if spec.gpu_id is None:
        raise ValueError(f"tp stage {spec.stage_name!r} requires a GPU id")
    else:
        pass
    if original_visible_devices:
        visible_devices = [item.strip() for item in original_visible_devices.split(",")]
        if spec.gpu_id >= len(visible_devices):
            raise ValueError(
                f"tp stage {spec.stage_name!r} assigned gpu_id={spec.gpu_id}, "
                f"but {visibility_variable} only exposes {visible_devices}"
            )
        else:
            pass
        mapped_gpu = visible_devices[spec.gpu_id]
    else:
        mapped_gpu = str(spec.gpu_id)

    env_updates = {
        "CUDA_VISIBLE_DEVICES": mapped_gpu,
        "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "true",
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
    }
    if native_visible:
        env_updates[native_visibility_variable] = mapped_gpu
    else:
        pass
    return env_updates


class OmniPlatform(DeviceMixin):
    _omni_platform_qualname: str | None = None

    @classmethod
    def is_float64_supported(cls) -> bool:
        """Whether device kernels support native float64 tensors."""
        return True

    def get_stage_process_env(
        self,
        spec: StageLaunchConfig,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Return per-process environment overrides needed before child startup."""
        return {}

    def get_process_placement_env(
        self,
        process_name: str,
        stage_specs: list[StageLaunchConfig],
        env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Return env that places a whole worker process, for platforms that cannot place a stage by device index."""
        return {}

    def plan_process_placement(
        self, process_specs: list[StageWorkerProcessSpec]
    ) -> None:
        """Forget placements of earlier pipelines and reserve what this pipeline's workers already pin, before any worker starts."""

    def get_process_cpu_mask(self, env: Mapping[str, str]) -> set[int] | None:
        """CPUs the worker's start env binds it to, which also bound its OMP thread count, or None for no binding."""
        return None

    def get_process_thread_budget(self) -> int | None:
        """Threads one worker process can use, replacing the host-wide equal share, or None to keep the share."""
        return None

    def get_process_reserved_threads(self, process_name: str) -> int | None:
        """Cores the platform reserves for one process, which replace the host-wide equal share; None for none."""
        return None

    def prepare_worker_process(self) -> None:
        """Run once in a freshly spawned stage worker, before model construction."""

    def prepare_engine_runtime(self, sglang_bootstrap: ModuleType) -> None:
        """Run in an engine worker before it starts SGLang's parallel runtime from *sglang_bootstrap*."""

    def get_intra_node_transport(self) -> TransportKind:
        """Get TransportKind between devices on the same node"""
        from sglang_omni.comm.data_ref import TransportKind

        return TransportKind.SHM

    def get_fused_qk_norm_rope(self):
        """Get the fused QK norm RoPE kernel if available, else return None."""
        return None

    def get_fused_qk_norm_rope_with_cos_sin_cache(self):
        """Get the cos/sin-cache fused QK norm RoPE kernel, else return None.

        Separate from get_fused_qk_norm_rope: this ABI takes q and k as their own
        tensors plus a cos/sin table, not the packed QKV and rotary parameters.
        """
        return None

    def get_rmsnorm(self) -> RMSNormKernel:
        """The RMS normalization kernel for a bare norm call on this device."""
        return reference_rmsnorm

    def get_add_rmsnorm(self) -> RMSNormAddKernel | None:
        """The fused residual-add RMSNorm kernel, or None when the device has
        none; callers then add the residual before normalizing."""
        return None

    def get_joint_rope_inplace_kernel(self) -> JointRopeInplaceKernel | None:
        # Note(yzxiao): None means this platform has no implementation. The
        # model decides whether this capability is required or optional.
        return None

    def get_joint_rope_inplace_with_kvcache_kernel(
        self,
    ) -> JointRopeInplaceWithKVCacheKernel | None:
        return None

    def resolve_joint_rope_kernels(
        self, device: torch.device, rope: JointRopeInplaceKernel | None = None
    ) -> tuple[JointRopeInplaceKernel, JointRopeInplaceWithKVCacheKernel]:
        """Resolve both rotary calls once on the device that holds the model's rotary table."""
        if device.type != self.device_type:
            rope = reference_joint_rope_inplace
            fused = None
        else:
            platform_rope = self.get_joint_rope_inplace_kernel()
            if rope is None or rope is platform_rope:
                rope = platform_rope or reference_joint_rope_inplace
                fused = self.get_joint_rope_inplace_with_kvcache_kernel()
            else:
                fused = None

        if fused is not None:
            return rope, fused
        else:
            pass

        def rotate_and_store(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            out_loc: torch.Tensor,
            *,
            is_neox: bool,
        ) -> None:
            rope(q, k, cos_sin_cache, positions, is_neox=is_neox)
            write_rows = out_loc.long()
            k_cache.index_copy_(0, write_rows, k.flatten(1))
            v_cache.index_copy_(0, write_rows, v.flatten(1))

        return rope, rotate_and_store

    def apply_model_worker_backend_policy(
        self,
        server_args: BackendPolicyServerArgs,
        model_config: BackendPolicyModelConfig,
        model_arch_override: str | None,
    ) -> str | None:
        """Apply Omni backend policy after checkpoint quantization is known."""

        cfg = resolved_view(server_args)
        effective_quantization = normalize_quantization(model_config.quantization)
        server_quantization = normalize_quantization(cfg.quantization)
        if server_quantization is not None:
            effective_quantization = server_quantization
        else:
            pass
        return effective_quantization

    def get_device_graph_backend(
        self, device: torch.device
    ) -> DeviceGraphBackend | None:
        """The backend that records model-owned graphs on this device, or None.

        None is also the answer for a device that is not this platform's own, so
        a caller holding a tensor's device does not have to check that first.
        """
        if device.type != self.device_type:
            return None
        else:
            pass
        return self._get_device_graph_backend()

    def _get_device_graph_backend(self) -> DeviceGraphBackend | None:
        return None

    def enable_code2wav_graph(self):
        """Check if current platform support Graph for code2wav in Qwen3-Omni"""
        return True

    def enable_codec_decode_graph(self) -> bool:
        """Check if current platform captures codec decode graphs (Higgs TTS, Mimi)"""
        return False

    def enable_mimi_decode_graph(self) -> bool:
        """Check if current platform captures PersonaPlex's Mimi decode graphs."""
        return self.enable_codec_decode_graph()

    def enable_mimi_encode_graph(self) -> bool:
        """Check if current platform captures PersonaPlex's Mimi session encode graphs."""
        return False

    def enable_talker_graph(self) -> bool:
        return True

    def enable_tts_predictor_graph(self) -> bool:
        return True

    def enable_tts_vocoder_fast_path(self) -> bool:
        """Whether the Qwen3-TTS vocoder takes its device fast path by default:
        asynchronous decode on a priority stream, and the codec decode graphs its
        warmup captures."""
        return True

    def enable_thinker_decode_graph(self) -> bool:
        return True

    def decodes_draft_synchronously(self) -> bool:
        """Whether a draft stage that asks for async decode decodes its draft synchronously, because speculative overlap is unsupported here."""
        return False

    def enable_zonos2_torch_compile(self) -> bool:
        return True

    def enable_compiled_dit_flow_graph(self) -> bool:
        """Whether Fun-CosyVoice3 captures Flow graphs over a compiled DiT."""
        return True

    def zonos2_bf16_mem_fraction_static(self, device: torch.device) -> float | None:
        return None

    def get_decode_cuda_graph_backend(self) -> str | None:
        return None

    def get_attention_defaults(self, gpu_id: int) -> AttentionDefaults:
        """Default attention settings for a GPU stage, if needed."""
        return {}

    def get_encoder_decoder_attention_backend(self) -> str | None:
        """Default backend for all attention in encoder-decoder models, if needed."""
        return None

    def supports_fp8_moe(self) -> bool:
        return True

    def supports_torchaudio_resample(self) -> bool:
        """Check if current platform support torchaudio.functional.resample"""
        return True

    def supports_graph_captured_fft(self, n_fft: int | None = None) -> bool:
        """Whether a device graph records an n_fft-point FFT, or any FFT when n_fft is None."""
        return True

    def supports_paged_fa3(self, device: torch.device) -> bool:
        return False

    def supports_graph_captured_gdn_extend(self) -> bool:
        """Whether the breakable prefill graphs capture the GDN extend."""
        return True

    def get_overlap_add_impl(self) -> "OverlapAddImpl | None":
        """Optional platform overlap-add; None keeps the built-in fold path."""
        return None

    def supports_graph_captured_host_read(self) -> bool:
        """Whether a capture tolerates a body that reads a tensor on the host."""
        return True

    def get_stream_priority(self, requested_priority: int) -> int:
        """The priority a stream requested at requested_priority is created at."""
        return requested_priority

    def supports_graph_replay_after_memory_remap(self) -> bool:
        """Whether a graph still replays once stage offload swapped the pages it reads."""
        return True

    def get_torch_profiler(self) -> TorchProfiler:
        from sglang_omni.profiler.torch_profiler import TorchProfiler

        return TorchProfiler
