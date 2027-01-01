# SPDX-License-Identifier: Apache-2.0
"""Bucketed CUDA graphs for the Fun-ASR audio encoder + adaptor.

The encoder forward is launch-bound: hundreds of small kernels whose CPU-side
dispatch (Python launcher glue + driver calls) dwarfs the GPU time. Replaying
a captured graph reduces the whole forward to a single launch.

Unlike the MOSS-TD Whisper runner (fixed input length, only the chunk count
varies), Fun-ASR varies in two dims: batch size (1..pre_lm_max_batch_size)
and LFR frame count (up to ~500 for the 30 s clip limit). We bucket both and
pad up on replay:

* batch rows are padded with ilens=1 silence rows (a fully-masked row
  would produce NaN through SDPA; one valid zero frame keeps the row finite
  and its output is discarded),
* time is padded with masked frames — the same masking the eager batched
  path already applies to every non-longest item in a batch.

The SANM mask is derived from a static lengths tensor *inside* the capture,
so a replay only needs copy_ of the input features and lengths.
"""

from __future__ import annotations

import logging
import threading

import torch
from sglang.srt.utils import get_available_gpu_memory
from torch._inductor.autotune_process import (  # noqa: PLC2701  # no public API ends the autotuning process
    get_tuning_process_pool,
)

from sglang_omni.models.fun_asr.sglang_model import (
    FunAsrNanoAudioEncoder,
    sanm_mask_from_lengths,
)
from sglang_omni.platforms.device_graph import DeviceGraphBackend

logger = logging.getLogger(__name__)

_BATCH_BUCKETS = (1, 2, 4, 8)
_T_BUCKET_STEP = 64
_T_BUCKET_MAX = 512  # 30 s * (1000 ms / 60 ms per LFR frame) ~= 500 frames


def bucket_batch(b: int, max_batch: int) -> int | None:
    for bucket in _BATCH_BUCKETS:
        if bucket > max_batch:
            break
        else:
            pass
        if bucket >= b:
            return bucket
        else:
            pass
    return max_batch if b <= max_batch else None


def bucket_t(t: int) -> int | None:
    if t > _T_BUCKET_MAX:
        return None
    else:
        pass
    bucket = ((t + _T_BUCKET_STEP - 1) // _T_BUCKET_STEP) * _T_BUCKET_STEP
    return max(bucket, _T_BUCKET_STEP)


def compile_encoder_layers(
    audio_tower: FunAsrNanoAudioEncoder,
) -> list[torch.nn.Module]:
    """Fuse the identical encoder layers with Inductor, so a captured graph replays fewer kernels."""
    layers = []
    for layer in audio_tower.layers:
        # note (emre570): the first layer and the two layers with a final norm would each need their own compile of every bucket.
        if layer.in_size == layer.size and isinstance(
            layer.final_layernorm, torch.nn.Identity
        ):
            layer.self_attn.stack_qkv()
            layers.append(
                torch.compile(
                    layer,
                    # note (emre570): autotuning in this process would keep about 1.7 GB of driver memory until exit.
                    options={"max_autotune": True, "autotune_in_subproc": True},
                    fullgraph=True,
                    dynamic=False,
                    # note (emre570): one more batch bucket than the table, for a maximum batch between two powers of two.
                    recompile_limit=(len(_BATCH_BUCKETS) + 1)
                    * (_T_BUCKET_MAX // _T_BUCKET_STEP),
                )
            )
        else:
            layers.append(layer)
    return layers


class FunASREncoderCudaGraphRunner:
    """Capture-once/replay per (batch, LFR-length) bucket.

    Holds references to the eager audio_tower and multi_modal_projector. With is_encoder_compiled, precapture compiles the encoder layers. A capture without precapture stays uncompiled, so no request waits for a compile.
    """

    def __init__(
        self,
        audio_tower,
        multi_modal_projector,
        *,
        graph_backend: DeviceGraphBackend,
        is_encoder_compiled: bool = False,
        max_batch_size: int = 8,
        min_free_gb: float = 3.0,
        warmup_iters: int = 3,
    ) -> None:
        self.audio_tower = audio_tower
        self.projector = multi_modal_projector
        self.graph_backend = graph_backend
        self.is_encoder_compiled = is_encoder_compiled
        # note (emre570): only the captures use compiled layers. The eager fallback sees every length, and each new length would compile again.
        self.compiled_layers: list[torch.nn.Module] | None = None
        reference = next(audio_tower.parameters())
        self.device = reference.device
        self.dtype = reference.dtype
        self.device_module = torch.get_device_module(self.device)
        self.max_batch = max(int(max_batch_size), 1)
        self.min_free_gb = float(min_free_gb)
        self.warmup_iters = int(warmup_iters)
        # (batch_bucket, t_bucket) -> (graph, static_xs, static_ilens, static_out)
        self.graphs: dict[tuple[int, int], tuple] = {}
        self.failed: set[tuple[int, int]] = set()
        self.pool = None
        # note (wilsonzheng0327): serializes capture and replay -- replay
        # mutates the bucket's static buffers, and both the pre-LM worker and
        # the scheduler's inline prefill path can reach get_audio_feature.
        self.lock = threading.Lock()
        self.done_event = self.device_module.Event()
        self.event_recorded = False

    def forward(self, xs: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if self.compiled_layers is None:
            enc_out = self.audio_tower(xs, mask)
        else:
            enc_out = self.audio_tower(xs, mask, self.compiled_layers)
        return self.projector(enc_out, mask)

    def enough_free_gb(self) -> tuple[bool, float]:
        free_gb = get_available_gpu_memory(
            self.device.type,
            self.device.index or 0,
            distributed=False,
            empty_cache=False,
        )
        return free_gb >= self.min_free_gb, free_gb

    def capture(self, batch_bucket: int, t_bucket: int, feat_dim: int) -> tuple:
        static_xs = torch.zeros(
            batch_bucket, t_bucket, feat_dim, device=self.device, dtype=self.dtype
        )
        static_ilens = torch.ones(batch_bucket, device=self.device, dtype=torch.long)

        def _masked_forward() -> torch.Tensor:
            mask = sanm_mask_from_lengths(
                static_ilens, t_bucket, dtype=self.dtype, device=self.device
            )
            return self.forward(static_xs, mask)

        # note (wilsonzheng0327): warmup on a fresh stream so allocator state
        # settles before capture.
        stream = self.device_module.Stream(device=self.device)
        stream.wait_stream(self.device_module.current_stream())
        with self.device_module.stream(stream):
            for _ in range(self.warmup_iters):
                _masked_forward()
        self.device_module.current_stream().wait_stream(stream)
        self.device_module.synchronize()

        if self.pool is None:
            # note (siju): one pool for every bucket. The replay lock keeps
            # a capture or replay from overlapping another, and the output
            # is cloned out before the lock is released.
            self.pool = self.device_module.graph_pool_handle()
        else:
            pass
        entry_stream = self.device_module.current_stream(self.device)
        try:
            with self.graph_backend.capture(
                pool=self.pool, thread_local_errors=True
            ) as graph:
                static_out = _masked_forward()
        finally:
            self.device_module.set_stream(entry_stream)
        logger.info(
            "Captured Fun-ASR encoder CUDA graph batch=%d t=%d -> out %s "
            "(%d cached)",
            batch_bucket,
            t_bucket,
            tuple(static_out.shape),
            len(self.graphs) + 1,
        )
        return graph, static_xs, static_ilens, static_out

    # note (emre570): the encoder service runs in inference mode, and Dynamo guards on that mode.
    @torch.inference_mode()
    def precapture(self, feat_dim: int) -> None:
        """Compile every bucket, then capture it, so no request waits for a compile."""
        batch_buckets = sorted(
            {
                bucket_batch(batch_size, self.max_batch)
                for batch_size in range(1, self.max_batch + 1)
            }
        )
        buckets = [
            (batch_bucket, t_bucket)
            for t_bucket in range(_T_BUCKET_STEP, _T_BUCKET_MAX + 1, _T_BUCKET_STEP)
            for batch_bucket in batch_buckets
        ]
        # note (emre570): every bucket views a prefix of one buffer, because its size only matters for the largest bucket.
        zeros = torch.zeros(
            batch_buckets[-1] * _T_BUCKET_MAX * feat_dim,
            device=self.device,
            dtype=self.dtype,
        )
        features = {
            (batch_bucket, t_bucket): zeros[: batch_bucket * t_bucket * feat_dim].view(
                batch_bucket, t_bucket, feat_dim
            )
            for batch_bucket, t_bucket in buckets
        }
        if self.is_encoder_compiled:
            self.compile_buckets(features)
        else:
            pass
        for (batch_bucket, t_bucket), bucket_features in features.items():
            self.run(bucket_features, [t_bucket] * batch_bucket)

    def compile_buckets(self, features: dict[tuple[int, int], torch.Tensor]) -> None:
        """Compile the encoder for every bucket. On a failure the captures use the uncompiled encoder."""
        try:
            self.compiled_layers = compile_encoder_layers(self.audio_tower)
            for (batch_bucket, t_bucket), bucket_features in features.items():
                lengths = torch.full((batch_bucket,), t_bucket, device=self.device)
                mask = sanm_mask_from_lengths(
                    lengths, t_bucket, dtype=self.dtype, device=self.device
                )
                self.forward(bucket_features, mask)
        except Exception as error:
            logger.warning(
                f"Fun-ASR encoder compile failed: {error}; capturing the uncompiled encoder",
                exc_info=True,
            )
            self.compiled_layers = None
        finally:
            # note (emre570): the autotuning process holds more than 2 GB, and its trial buffers stay in the allocator cache. The memory check before each capture counts neither as free.
            if get_tuning_process_pool.cache_info().currsize > 0:
                get_tuning_process_pool().shutdown()
                get_tuning_process_pool.cache_clear()
            else:
                # note (emre570): a warm start reads the compiled kernels from disk, and a call here would start the process.
                pass
            self.device_module.empty_cache()

    @torch.no_grad()
    def run(self, xs: torch.Tensor, lengths: list[int]) -> torch.Tensor | None:
        """Replay for xs [B, T, feat] with per-item valid lengths.

        Returns adaptor output [B, T', llm_dim] for the real batch rows,
        or None when no bucket fits / capture failed (caller falls back to
        the eager path).
        """
        b, t, feat_dim = xs.shape
        batch_bucket = bucket_batch(b, self.max_batch)
        t_bucket = bucket_t(t)
        if batch_bucket is None or t_bucket is None:
            return None
        else:
            pass
        key = (batch_bucket, t_bucket)
        if key in self.failed:
            return None
        else:
            pass

        with self.lock:
            entry = self.graphs.get(key)
            if entry is None:
                # note (siju): both the memory probe and the capture need this
                # card current, and the pre-LM worker thread sits on device 0.
                with self.device_module.device(self.device):
                    enough, free_gb = self.enough_free_gb()
                    if not enough:
                        logger.warning(
                            f"Fun-ASR encoder CUDA graph: free VRAM "
                            f"{free_gb:.1f}GB < {self.min_free_gb:.1f}GB "
                            f"headroom; running batch={batch_bucket} "
                            f"t={t_bucket} eager"
                        )
                        self.failed.add(key)
                        return None
                    else:
                        pass
                    try:
                        entry = self.capture(batch_bucket, t_bucket, feat_dim)
                    except Exception as exc:
                        logger.warning(
                            f"Fun-ASR encoder CUDA graph capture failed for "
                            f"batch={batch_bucket} t={t_bucket}: {exc}; using "
                            f"eager for this bucket",
                            exc_info=True,
                        )
                        self.failed.add(key)
                        return None
                self.graphs[key] = entry
            else:
                pass

            graph, static_xs, static_ilens, static_out = entry
            if static_xs.shape[-1] != feat_dim:
                return None
            else:
                pass
            stream = self.device_module.current_stream(self.device)
            # note (wilsonzheng0327): wait for previous caller's output copy
            # on some stream to finish before using shared resource
            if self.event_recorded:
                self.done_event.wait(stream)
            else:
                pass
            static_xs.zero_()
            static_xs[:b, :t].copy_(xs, non_blocking=True)
            # Padded rows keep ilens=1: one valid zeroed frame, output dropped.
            static_ilens.fill_(1)
            static_ilens[:b].copy_(
                torch.as_tensor(lengths, dtype=torch.long), non_blocking=True
            )
            graph.replay()
            # note (wilsonzheng0327): the next call needs to wait on this
            # event before it touches anything shared to ensure clone finishes
            out = static_out[:b].clone()
            self.done_event.record(stream)
            self.event_recorded = True
            return out


__all__ = ["FunASREncoderCudaGraphRunner"]
