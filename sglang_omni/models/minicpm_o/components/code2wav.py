# SPDX-License-Identifier: Apache-2.0
"""Vocode MiniCPM-o codec tokens with cached speaker references."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
from torch._dynamo.exc import TorchDynamoException
from torch.nn.utils.rnn import pad_sequence

from sglang_omni.models.minicpm_o.components.token2wav.hift_cuda_graph import (
    HiftBodyCudaGraphRunner,
)
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    FLOW_CACHE_TAIL_FRAMES,
    SpeakerPrompt,
    SpeakerReferenceFeatures,
    StreamCaches,
    Token2Wav,
    chunk_graph_stream_counts,
    clone_stream_caches,
)
from sglang_omni.models.weight_loader import resolve_dtype, resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.preprocessing.cache_key import hash_bytes, reference_path_cache_key
from sglang_omni.scheduling.stage_cache import StageCacheStats, register_stage_cache
from sglang_omni.utils.channels_last_conv import is_channels_last_conv_device

logger = logging.getLogger(__name__)

FLOW_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

OUTPUT_SAMPLE_RATE = 24000
CODEC_TOKEN_RATE = 25
SAMPLES_PER_CODEC_TOKEN = OUTPUT_SAMPLE_RATE // CODEC_TOKEN_RATE
FLOW_WARMUP_TOKENS = 32
# note (0xtoward): dense Flow attention memory grows with rows x (reference + codec tokens)^2; a full batch of 16 rows up to 512 tokens stays one call.
FLOW_BATCH_TOKEN_SQUARE_BUDGET = 16 * 512 * 512
# note (goldenfox2025): each prefilled StreamCaches holds ~200 MiB on GPU, so bound unreserved entries separately from prompt_cache.
STREAM_BASE_CACHE_CAPACITY = 2


class PublishGuard(Protocol):
    def __call__(self) -> bool: ...


HIFT_WEIGHTS_FILE = "hift.pt"
CAUSAL_VOCODER_HIFT_WEIGHTS_FILE = "hift_original.pt"
DEFAULT_REFERENCE_AUDIO_NAMES = ("HT_ref_audio.wav", "ref_audio_en.wav")


def resolve_token2wav_assets(model_directory: str) -> tuple[str, str]:
    """Return the checkpoint's vocoder asset directory and the non-causal HiFT weights file to load."""
    assets_root = os.path.join(model_directory, "assets")
    token2wav_directory = os.path.join(assets_root, "token2wav")
    if os.path.isdir(token2wav_directory):
        return token2wav_directory, HIFT_WEIGHTS_FILE
    else:
        pass
    causal_directory = os.path.join(assets_root, "token2wav_causal_vocoder")
    if os.path.isdir(causal_directory):
        # note (MayDomine): the causal bundle keeps the non-causal generator the HiFT path loads as hift_original.pt.
        if os.path.isfile(
            os.path.join(causal_directory, CAUSAL_VOCODER_HIFT_WEIGHTS_FILE)
        ):
            return causal_directory, CAUSAL_VOCODER_HIFT_WEIGHTS_FILE
        else:
            return causal_directory, HIFT_WEIGHTS_FILE
    else:
        raise FileNotFoundError(
            f"token2wav assets not found at {token2wav_directory} or "
            f"{causal_directory}; copy the checkpoint's assets/token2wav "
            "directory next to the weights"
        )


def default_reference_audio(model_directory: str) -> str | None:
    """Return the checkpoint's default speaker reference audio file, if it ships one."""
    for file_name in DEFAULT_REFERENCE_AUDIO_NAMES:
        candidate = os.path.join(model_directory, "assets", file_name)
        if os.path.isfile(candidate):
            return candidate
        else:
            pass
    return None


class MiniCPMOCode2Wav(nn.Module):
    """Convert codec tokens into a float32 waveform with Token2wav."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
        n_timesteps: int = 10,
        request_streaming: bool = False,
        prompt_wav: str | None = None,
        enable_dit_torch_compile: bool = False,
        enable_hift_torch_compile: bool = False,
        enable_flow_variable_length: bool,
        reference_workers: int,
        prompt_cache_capacity: int,
        decode_stream_priority: int,
        enable_flow_block_compile: bool,
        enable_flow_cuda_graph: bool,
        flow_cuda_graph_capture_shapes: tuple[tuple[int, int], ...],
        packed_dit_cuda_graph_capture_shapes: tuple[tuple[int, int], ...],
        hift_cuda_graph_capture_shapes: tuple[tuple[int, int], ...] = (),
        stream_chunk_graph_max_streams: int = 0,
        stream_codec_chunk_size: int = 0,
        stream_base_cache_capacity: int = STREAM_BASE_CACHE_CAPACITY,
    ) -> None:
        super().__init__()
        resolved_device = torch.device(device)
        if resolved_device.type not in {"cuda", "xpu", "npu"}:
            raise ValueError(
                f"Token2wav requires a CUDA, XPU, or NPU device, got {device}"
            )
        elif reference_workers < 1 or prompt_cache_capacity < 1:
            raise ValueError(
                "reference_workers and prompt_cache_capacity must be positive, got "
                f"{reference_workers} and {prompt_cache_capacity}"
            )
        elif stream_base_cache_capacity < 0:
            raise ValueError(
                "stream_base_cache_capacity must be non-negative, got "
                f"{stream_base_cache_capacity}"
            )
        elif (
            enable_dit_torch_compile or enable_hift_torch_compile
        ) and resolved_device.type != "cuda":
            raise ValueError(
                f"Code2Wav torch.compile is validated on CUDA only, got {device}; "
                "set enable_dit_torch_compile and enable_hift_torch_compile to false"
            )
        else:
            pass
        self.device_context = torch.get_device_module(resolved_device).device(
            resolved_device.index or 0
        )

        model_dir = str(resolve_model_path(model_path))
        asset_dir, hift_weights_file = resolve_token2wav_assets(model_dir)
        if dtype is None:
            torch_dtype = torch.float32
        elif isinstance(dtype, torch.dtype):
            torch_dtype = dtype
        else:
            torch_dtype = resolve_dtype(dtype)
        if torch_dtype not in FLOW_DTYPES:
            raise ValueError(
                f"Code2Wav dtype must be float32, float16, or bfloat16, got {dtype}"
            )
        else:
            pass
        with self.device_context:
            self.token2wav = Token2Wav(
                Path(asset_dir),
                device=resolved_device,
                dtype=torch_dtype,
                n_timesteps=n_timesteps,
                hift_weights_file=hift_weights_file,
            )
        self.token2wav.flow.decoder.estimator.enable_variable_length = (
            enable_flow_variable_length
        )
        if enable_flow_block_compile and self.token2wav.device.type == "cuda":
            for flow_block in self.token2wav.flow.decoder.estimator.blocks:
                flow_block.forward_packed = torch.compile(
                    flow_block.forward_packed,
                    dynamic=True,
                    fullgraph=True,
                    options={"emulate_precision_casts": True},
                )
        else:
            pass
        if is_channels_last_conv_device(resolved_device):
            with self.device_context:
                for block in self.token2wav.flow.decoder.estimator.blocks:
                    block.conv.use_channels_last()
        else:
            pass
        with self.device_context:
            device_module = torch.get_device_module(self.token2wav.device)
            self.decode_stream: torch.Stream = device_module.Stream(
                priority=current_platform.get_stream_priority(decode_stream_priority),
            )
            # note (zhaochenyang20): weights are published on the load stream.
            self.decode_stream.wait_stream(device_module.current_stream())

        if prompt_wav is None:
            prompt_wav = default_reference_audio(model_dir)
        else:
            pass
        self.default_prompt_wav = prompt_wav
        self.prompt_cache_capacity = prompt_cache_capacity
        self.stream_base_cache_capacity = min(
            prompt_cache_capacity, stream_base_cache_capacity
        )
        self.prompt_cache: OrderedDict[str, SpeakerPrompt] = OrderedDict()
        self.stream_base_caches: OrderedDict[str, StreamCaches] = OrderedDict()
        self.pending_references: dict[str, Future[SpeakerPrompt]] = {}
        self.prepared_reference_keys: set[str] = set()
        self.reserved_reference_keys_by_request: dict[str, str] = {}
        self.reference_reservations: Counter[str] = Counter()
        self.reference_publish_guards: dict[
            str, tuple[PublishGuard, threading.Lock | None]
        ] = {}
        self.unscoped_pending_references: set[str] = set()
        self.reference_lock = threading.RLock()
        self.reference_executor = ThreadPoolExecutor(
            max_workers=reference_workers, thread_name_prefix="minicpmo-reference"
        )
        register_stage_cache(self, "prompt_cache")
        self.sample_rate = OUTPUT_SAMPLE_RATE
        self.eval()
        if enable_dit_torch_compile:
            flow = self.token2wav.flow
            # note (Dayuxiaoshui): compile the dense blocks only; the packed path
            # slices by data-dependent lengths and would recompile per length.
            compiled_blocks = [
                torch.compile(
                    block.forward, dynamic=True, options={"triton.cudagraphs": False}
                )
                for block in flow.decoder.estimator.blocks
            ]
            if request_streaming:
                flow.decoder.estimator.dense_blocks = compiled_blocks
            else:
                for block, compiled_forward in zip(
                    flow.decoder.estimator.blocks, compiled_blocks, strict=True
                ):
                    block.forward = compiled_forward
            warmup_prompt = SpeakerPrompt(
                prompt_tokens=torch.zeros(
                    1, FLOW_WARMUP_TOKENS, dtype=torch.int32, device=resolved_device
                ),
                prompt_token_lengths=torch.tensor(
                    [FLOW_WARMUP_TOKENS], dtype=torch.int32, device=resolved_device
                ),
                speaker_embedding=torch.zeros(
                    1,
                    flow.speaker_embedding_projection.in_features,
                    device=resolved_device,
                ),
                prompt_mel=torch.zeros(
                    1,
                    FLOW_WARMUP_TOKENS * flow.up_rate,
                    flow.output_size,
                    device=resolved_device,
                ),
            )
            # note (Dayuxiaoshui): trace once at startup so no request pays the compile.
            with self.device_context, torch.inference_mode():
                self.flow_mel(
                    warmup_prompt.prompt_tokens,
                    warmup_prompt.prompt_token_lengths,
                    [warmup_prompt],
                )
        else:
            pass
        if enable_dit_torch_compile and enable_hift_torch_compile:
            # note: with both compile switches on, the compiled DiT blocks feed the
            # streaming chunk shapes to the compiled HiFT body as distinct mel
            # signatures - steady 25-token windows, turn-final windows that also
            # decode the lookahead, and the ragged fills a forced flush produces in
            # between - and every new frame count costs a dynamo guard entry until
            # the dimension is promoted to dynamic. The default cache limit of 8 is
            # exhausted by that promotion sequence, which a fullgraph compile turns
            # into a hard failure at the first ragged chunk. Eight times the default
            # leaves headroom over the streaming shapes while still bounding runaway
            # recompilation in a hard failure. The raise is process-wide and applies
            # to every compiled function in this process, not only the speech stage;
            # the single-compile paths never reach the default limit. torch.compile
            # above has already loaded torch._dynamo; the aliased import binds a
            # public name instead of a leading-underscore attribute access.
            import torch._dynamo as torch_dynamo

            torch_dynamo.config.cache_size_limit = max(
                torch_dynamo.config.cache_size_limit, 64
            )
        else:
            pass
        if enable_hift_torch_compile:
            hift = self.token2wav.hift
            # note (0xtoward): STFT and iSTFT stay eager; the real-valued body compiles.
            hift.compiled_decode_body = torch.compile(
                hift.decode_body,
                dynamic=True,
                fullgraph=True,
                options={"triton.cudagraphs": False},
            )
            mel_bins = self.token2wav.flow.output_size
            mel_frames = FLOW_WARMUP_TOKENS * self.token2wav.flow.up_rate
            stft_frames = (
                mel_frames * int(hift.f0_upsamp.scale_factor)
            ) // hift.istft_params["hop_len"] + 1
            # note (0xtoward): warm the compiled body for batch 1 and batch >= 2 with
            # the shapes decode feeds it, without running the F0 and source path. Both
            # offline vocode and streaming stream_waveforms run under inference_mode,
            # so warming both tensors inside inference_mode avoids dispatch-key recompiles.
            with self.device_context, torch.inference_mode():
                for batch_size in (1, 2):
                    mel = torch.zeros(
                        batch_size, mel_bins, mel_frames, device=resolved_device
                    )
                    hift.compiled_decode_body(
                        mel,
                        torch.zeros(
                            batch_size,
                            hift.istft_params["n_fft"] + 2,
                            stft_frames,
                            device=resolved_device,
                        ),
                    )
        else:
            pass

        if hift_cuda_graph_capture_shapes and resolved_device.type == "cuda":
            hift = self.token2wav.hift
            decode_body = (
                hift.compiled_decode_body
                if hift.compiled_decode_body is not None
                else hift.decode_body
            )
            runner = HiftBodyCudaGraphRunner(decode_body)
            with self.device_context:
                self.decode_stream.wait_stream(
                    torch.cuda.current_stream(resolved_device)
                )
            with self.device_context, torch.cuda.stream(self.decode_stream):
                runner.capture(
                    hift_cuda_graph_capture_shapes,
                    device=self.token2wav.device,
                    mel_channels=self.token2wav.flow.output_size,
                    samples_per_frame=int(hift.f0_upsamp.scale_factor),
                    fft_samples=hift.istft_params["n_fft"],
                    hop_samples=hift.istft_params["hop_len"],
                )
            hift.body_graph_runner = runner
        else:
            pass

        if enable_flow_cuda_graph and resolved_device.type == "cuda":
            with self.device_context:
                self.token2wav.capture_flow_graphs(
                    flow_cuda_graph_capture_shapes,
                    packed_dit_cuda_graph_capture_shapes,
                )
        else:
            pass

        if (
            enable_flow_cuda_graph
            and stream_chunk_graph_max_streams > 0
            and self.default_prompt_wav is not None
            and resolved_device.type == "cuda"
        ):
            assert stream_codec_chunk_size > 0
            self.warm_up_streaming(
                codec_chunk_size=stream_codec_chunk_size,
                chunk_graph_max_streams=stream_chunk_graph_max_streams,
            )
        else:
            pass

    @torch.inference_mode()
    def forward(
        self,
        *,
        codec_tokens: torch.Tensor,
        prompt_wav: str | bytes | None = None,
        **_: object,
    ) -> dict[str, object]:
        """Vocode EOS-stripped codec tokens using the supplied or default reference."""
        tokens = codec_tokens.reshape(-1).tolist()
        if not tokens:
            waveform = np.zeros(0, dtype=np.float32)
        else:
            with self.device_context:
                waveform = self.vocode([tokens], [prompt_wav])[0]
        return {"waveform": waveform, "sample_rate": OUTPUT_SAMPLE_RATE}

    def resolve_prompt_wav(self, prompt_wav: str | bytes | None) -> str | bytes:
        if prompt_wav is not None:
            resolved = prompt_wav
        elif self.default_prompt_wav is None:
            raise ValueError("No speaker-reference audio supplied or default available")
        else:
            resolved = self.default_prompt_wav
        return resolved

    def resolve_reference_key(
        self, reference: str | bytes | None
    ) -> tuple[str, str | bytes]:
        resolved = self.resolve_prompt_wav(reference)
        if isinstance(resolved, bytes):
            reference_key = f"bytes:{hash_bytes(resolved)}"
        else:
            reference_key = reference_path_cache_key(resolved) or f"path:{resolved}"
        return reference_key, resolved

    def submit_reference(
        self,
        reference_key: str,
        reference: str | bytes,
        features: SpeakerReferenceFeatures | None = None,
    ) -> Future[SpeakerPrompt]:
        """Start preparing one reference; the caller holds reference_lock."""

        def prepare_reference() -> SpeakerPrompt:
            device_module = torch.get_device_module(self.token2wav.device)
            # note (zhaochenyang20): cached prompts must share the decoder's stream.
            with device_module.stream(self.decode_stream):
                if features is None:
                    return self.token2wav.prepare_prompt(reference)
                else:
                    return self.token2wav.prepare_prompt_from_features(features)

        future = self.reference_executor.submit(prepare_reference)
        self.pending_references[reference_key] = future
        future.add_done_callback(
            lambda completed: self.store_reference(reference_key, completed)
        )
        return future

    def store_reference(
        self, reference_key: str, future: Future[SpeakerPrompt]
    ) -> None:
        with self.reference_lock:
            if self.pending_references.get(reference_key) is future:
                del self.pending_references[reference_key]
            else:
                pass
            unscoped_pending = reference_key in self.unscoped_pending_references
            self.unscoped_pending_references.discard(reference_key)
            owner_guards: list[PublishGuard | None] = []
            owner_locks: dict[int, threading.Lock] = {}
            for (
                request_id,
                reserved_key,
            ) in self.reserved_reference_keys_by_request.items():
                if reserved_key != reference_key:
                    continue
                else:
                    pass
                guard_entry = self.reference_publish_guards.get(request_id)
                if guard_entry is None:
                    owner_guards.append(None)
                else:
                    guard, publish_lock = guard_entry
                    owner_guards.append(guard)
                    if publish_lock is not None:
                        owner_locks[id(publish_lock)] = publish_lock
                    else:
                        pass
            # note (goldenfox2025): hold publish locks (abort_lock) across owner check, publish, and eviction so abort cannot race publication.
            with ExitStack() as stack:
                for lock_id in sorted(owner_locks):
                    stack.enter_context(owner_locks[lock_id])
                has_live_owner = unscoped_pending or any(
                    guard is None or guard() for guard in owner_guards
                )
                if not has_live_owner:
                    if (
                        reference_key in self.prepared_reference_keys
                        and reference_key not in self.reference_reservations
                    ):
                        # note (0xtoward): every request that asked for this clone is gone, so the
                        # prompt it waited for is dropped instead of kept for a later request.
                        self.prepared_reference_keys.discard(reference_key)
                    else:
                        pass
                    return
                elif not future.cancelled() and future.exception() is None:
                    self.prompt_cache[reference_key] = future.result()
                    self.prompt_cache.move_to_end(reference_key)
                else:
                    pass
                self.evict_unreserved_references()

    def evict_unreserved_references(self) -> None:
        overflow = len(self.prompt_cache) - self.prompt_cache_capacity
        if overflow > 0:
            evictable_reference_keys = [
                reference_key
                for reference_key in self.prompt_cache
                if reference_key not in self.reference_reservations
            ][:overflow]
            for reference_key in evictable_reference_keys:
                self.prompt_cache.pop(reference_key, None)
                self.stream_base_caches.pop(reference_key, None)
        else:
            pass
        # note (goldenfox2025): in-flight streams own independent clones and evicted bases rebuild on demand, so bound base-cache occupancy unconditionally.
        while len(self.stream_base_caches) > self.stream_base_cache_capacity:
            self.stream_base_caches.popitem(last=False)

    def prefetch_reference(
        self,
        request_id: str,
        reference: str | bytes | None,
        *,
        features: SpeakerReferenceFeatures | None = None,
        should_publish: PublishGuard | None = None,
        publish_lock: threading.Lock | None = None,
    ) -> Future[SpeakerPrompt]:
        """Pin the reference and return its pending or cached speaker prompt."""
        reference_key, resolved = self.resolve_reference_key(reference)
        with self.reference_lock:
            self.reserved_reference_keys_by_request[request_id] = reference_key
            self.reference_reservations[reference_key] += 1
            if should_publish is not None:
                self.reference_publish_guards[request_id] = (
                    should_publish,
                    publish_lock,
                )
            else:
                self.reference_publish_guards.pop(request_id, None)
            if features is None:
                pass
            else:
                # note (0xtoward): the reference stage caches a cloned voice, so this prompt
                # is kept only while a request needs it and never held for a later one.
                self.prepared_reference_keys.add(reference_key)
            if reference_key in self.prompt_cache:
                self.prompt_cache.move_to_end(reference_key)
                cached_prompt_future: Future[SpeakerPrompt] = Future()
                cached_prompt_future.set_result(self.prompt_cache[reference_key])
                return cached_prompt_future
            elif reference_key not in self.pending_references:
                return self.submit_reference(reference_key, resolved, features)
            else:
                return self.pending_references[reference_key]

    def release_reference(self, request_id: str) -> None:
        """Unpin a request's prompt once its batch consumed it or it was aborted."""
        with self.reference_lock:
            self.reference_publish_guards.pop(request_id, None)
            reference_key = self.reserved_reference_keys_by_request.pop(
                request_id, None
            )
            if reference_key is None:
                return
            else:
                pass
            self.reference_reservations[reference_key] -= 1
            if self.reference_reservations[reference_key] == 0:
                del self.reference_reservations[reference_key]
                if reference_key in self.prepared_reference_keys:
                    self.prompt_cache.pop(reference_key, None)
                    self.stream_base_caches.pop(reference_key, None)
                    if reference_key in self.pending_references:
                        # note (0xtoward): a prompt still being prepared is dropped on arrival.
                        pass
                    else:
                        self.prepared_reference_keys.discard(reference_key)
                else:
                    pass
            else:
                pass
            self.evict_unreserved_references()

    def warm_up_streaming(
        self,
        *,
        codec_chunk_size: int,
        chunk_graph_max_streams: int,
    ) -> None:
        """Prefill the default speaker's stream caches and capture bounded chunk graphs."""
        start_seconds = time.perf_counter()
        reference_key, resolved = self.resolve_reference_key(None)
        device_module = torch.get_device_module(self.token2wav.device)
        with self.device_context:
            self.decode_stream.wait_stream(
                device_module.current_stream(self.token2wav.device)
            )
        prompt: SpeakerPrompt | None = None
        base_caches: StreamCaches | None = None
        try:
            with (
                self.device_context,
                torch.inference_mode(),
                device_module.stream(self.decode_stream),
            ):
                prompt = self.token2wav.prepare_prompt(resolved)
                base_caches = self.token2wav.open_stream(prompt)
                up_rate = self.token2wav.flow.up_rate
                stream_counts = chunk_graph_stream_counts(chunk_graph_max_streams)
                frame_counts = (
                    codec_chunk_size * up_rate,
                    (codec_chunk_size + self.token2wav.flow.pre_lookahead_len - 1)
                    * up_rate,
                )
                base_history_capacity = (
                    prompt.prompt_mel.shape[1] + FLOW_CACHE_TAIL_FRAMES
                )
                max_frames = max(frame_counts)
                max_streams = max(stream_counts)
                stream_frame_budget = max_streams * (max_frames + base_history_capacity)
                extended_history_capacities = tuple(
                    sorted(
                        {
                            stream_frame_budget // count - max_frames
                            for count in stream_counts
                            if count < max_streams
                        }
                    )
                )
                self.token2wav.capture_chunk_graphs(
                    prompt,
                    base_caches,
                    stream_counts=stream_counts,
                    frame_counts=frame_counts,
                    extended_history_capacities=extended_history_capacities,
                )
        except TorchDynamoException:
            raise
        except RuntimeError as exc:
            prompt = None
            base_caches = None
            empty_cache = getattr(device_module, "empty_cache", None)
            if empty_cache is not None:
                with self.device_context:
                    empty_cache()
            else:
                pass
            logger.warning(f"MiniCPM-o streaming warmup failed: {exc}; using eager")
            return
        with self.reference_lock:
            self.prompt_cache[reference_key] = prompt
            self.prompt_cache.move_to_end(reference_key)
            self.stream_base_caches[reference_key] = base_caches
            self.stream_base_caches.move_to_end(reference_key)
            self.evict_unreserved_references()
        elapsed_seconds = time.perf_counter() - start_seconds
        logger.info(
            f"Warmed MiniCPM-o streaming vocoder chunk graphs for stream_counts={stream_counts} in {elapsed_seconds:.2f}s"
        )

    def open_stream_caches(
        self,
        request_id: str,
        prompt: SpeakerPrompt,
        *,
        should_publish: PublishGuard | None = None,
        publish_lock: threading.Lock | None = None,
    ) -> StreamCaches:
        """Clone cached read-only speaker stream caches or prefill once on cache miss."""
        cached_base: StreamCaches | None = None
        with self.reference_lock:
            reference_key = self.reserved_reference_keys_by_request.get(request_id)
            if reference_key is not None and reference_key in self.stream_base_caches:
                self.stream_base_caches.move_to_end(reference_key)
                cached_base = self.stream_base_caches[reference_key]
            else:
                pass
        if cached_base is not None:
            return clone_stream_caches(cached_base)
        else:
            pass
        base_caches = self.token2wav.open_stream(prompt)
        if reference_key is None or self.stream_base_cache_capacity == 0:
            return base_caches
        else:
            pass
        published = False
        with self.reference_lock:
            with publish_lock if publish_lock is not None else nullcontext():
                # note (goldenfox2025): a solo cloned voice drops its caches on release, so skip duplicating its base cache or evicting the default voice.
                skip_solo_clone_cache = (
                    reference_key in self.prepared_reference_keys
                    and self.reference_reservations.get(reference_key, 0) <= 1
                )
                if (
                    self.stream_base_cache_capacity > 0
                    and not skip_solo_clone_cache
                    and self.reserved_reference_keys_by_request.get(request_id)
                    == reference_key
                    and (should_publish is None or should_publish())
                ):
                    self.stream_base_caches[reference_key] = base_caches
                    self.stream_base_caches.move_to_end(reference_key)
                    self.evict_unreserved_references()
                    published = True
                else:
                    pass
        # note (goldenfox2025): clone read-only base tensors outside reference_lock and abort_lock so unrelated aborts never block on tensor copies.
        return clone_stream_caches(base_caches) if published else base_caches

    def prepare_references(
        self,
        references: Sequence[str | bytes | None],
        *,
        request_ids: Sequence[str] | None = None,
    ) -> list[SpeakerPrompt]:
        """Prepare each distinct reference once, in parallel, and keep row order."""
        if request_ids is not None:
            assert len(request_ids) == len(references)
        else:
            pass
        row_reference_keys: list[str] = []
        references_by_reference_key: dict[str, str | bytes] = {}
        for reference in references:
            reference_key, resolved = self.resolve_reference_key(reference)
            row_reference_keys.append(reference_key)
            references_by_reference_key[reference_key] = resolved

        prompts_by_reference_key: dict[str, SpeakerPrompt] = {}
        futures_by_reference_key: dict[str, Future[SpeakerPrompt]] = {}
        with self.reference_lock:
            for reference_key, reference in references_by_reference_key.items():
                if reference_key in self.prompt_cache:
                    self.prompt_cache.move_to_end(reference_key)
                    prompts_by_reference_key[reference_key] = self.prompt_cache[
                        reference_key
                    ]
                elif reference_key in self.pending_references:
                    futures_by_reference_key[reference_key] = self.pending_references[
                        reference_key
                    ]
                else:
                    if request_ids is None:
                        self.unscoped_pending_references.add(reference_key)
                    else:
                        pass
                    futures_by_reference_key[reference_key] = self.submit_reference(
                        reference_key, reference
                    )
        # note (MayDomine): failed batches must drain GPU preparation too.
        wait(futures_by_reference_key.values())
        for reference_key, future in futures_by_reference_key.items():
            prompts_by_reference_key[reference_key] = future.result()
        return [
            prompts_by_reference_key[reference_key]
            for reference_key in row_reference_keys
        ]

    def can_clear(self) -> bool:
        """Report whether cached prompts can be dropped without interrupting active work."""
        with self.reference_lock:
            return not (self.reference_reservations or self.pending_references)

    def clear(self) -> bool:
        """Drop cached prompts once queued requests and reference preparation release them."""
        with self.reference_lock:
            if self.reference_reservations or self.pending_references:
                return False
            else:
                had_cached = bool(self.prompt_cache or self.stream_base_caches)
                self.prompt_cache.clear()
                self.stream_base_caches.clear()
                if had_cached and self.token2wav.device.type == "cuda":
                    with self.device_context:
                        torch.cuda.empty_cache()
                else:
                    pass
                return True

    def cache_stats(self) -> StageCacheStats:
        with self.reference_lock:
            return {
                "hits": None,
                "misses": None,
                "merged": None,
                "evictions": None,
                "entries": len(self.prompt_cache),
                "bytes": None,
            }

    def close_reference_pool(self) -> None:
        """Drain reference preparation and reject later submissions."""
        self.reference_executor.shutdown(wait=True)

    def flow_mel(
        self,
        speech_tokens: torch.Tensor,
        speech_token_lengths: torch.Tensor,
        speaker_prompts: Sequence[SpeakerPrompt],
    ) -> torch.Tensor:
        """Run the flow on padded codec tokens, one speaker prompt per row."""
        with torch.amp.autocast(
            self.token2wav.device.type,
            dtype=self.token2wav.dtype,
            enabled=self.token2wav.dtype != torch.float32,
        ):
            return self.token2wav.flow.inference(
                speech_tokens,
                speech_token_lengths,
                pad_sequence(
                    [prompt.prompt_tokens[0] for prompt in speaker_prompts],
                    batch_first=True,
                ),
                torch.cat([prompt.prompt_token_lengths for prompt in speaker_prompts]),
                pad_sequence(
                    [prompt.prompt_mel[0] for prompt in speaker_prompts],
                    batch_first=True,
                ),
                torch.cat([prompt.speaker_embedding for prompt in speaker_prompts]),
                self.token2wav.n_timesteps,
            )

    @torch.inference_mode()
    def vocode(
        self,
        token_sequences: Sequence[Sequence[int]],
        references: Sequence[str | bytes | None],
        *,
        request_ids: Sequence[str] | None = None,
    ) -> list[np.ndarray]:
        """Batch flow across references and keep each HiFT sequence boundary exact."""
        assert len(references) == len(token_sequences)
        if not token_sequences:
            return []
        elif any(len(tokens) == 0 for tokens in token_sequences):
            raise ValueError("codec token sequences must be non-empty")
        else:
            pass

        speaker_prompts = self.prepare_references(references, request_ids=request_ids)
        combined_token_lengths = [
            len(tokens) + prompt.prompt_tokens.shape[1]
            for tokens, prompt in zip(token_sequences, speaker_prompts, strict=True)
        ]
        device_module = torch.get_device_module(self.token2wav.device)
        with device_module.stream(self.decode_stream):
            if (
                len(token_sequences) == 1
                or len(token_sequences) * max(combined_token_lengths) ** 2
                <= FLOW_BATCH_TOKEN_SQUARE_BUDGET
            ):
                return self.decode_waveforms(token_sequences, speaker_prompts)
            else:
                row_groups: list[list[int]] = []
                for index in sorted(
                    range(len(combined_token_lengths)),
                    key=combined_token_lengths.__getitem__,
                ):
                    if (
                        row_groups
                        and (len(row_groups[-1]) + 1)
                        * combined_token_lengths[index] ** 2
                        <= FLOW_BATCH_TOKEN_SQUARE_BUDGET
                    ):
                        row_groups[-1].append(index)
                    else:
                        row_groups.append([index])
                logger.info(
                    f"Code2Wav split {len(token_sequences)} rows into "
                    f"{len(row_groups)} Flow calls; longest row "
                    f"{max(combined_token_lengths)} tokens"
                )
                waveforms_by_row: dict[int, np.ndarray] = {}
                for row_group in row_groups:
                    group_waveforms = self.decode_waveforms(
                        [token_sequences[index] for index in row_group],
                        [speaker_prompts[index] for index in row_group],
                    )
                    waveforms_by_row.update(
                        zip(row_group, group_waveforms, strict=True)
                    )
                return [
                    waveforms_by_row[index] for index in range(len(token_sequences))
                ]

    def decode_waveforms(
        self,
        token_sequences: Sequence[Sequence[int]],
        speaker_prompts: Sequence[SpeakerPrompt],
    ) -> list[np.ndarray]:
        """Run flow and HiFT. The caller selects the decode stream."""
        token2wav_device = self.token2wav.device
        token_lengths = [len(tokens) for tokens in token_sequences]
        speech_tokens = pad_sequence(
            [torch.tensor(tokens, dtype=torch.int32) for tokens in token_sequences],
            batch_first=True,
        ).to(token2wav_device)
        speech_token_lengths = torch.tensor(
            token_lengths, dtype=torch.int32, device=token2wav_device
        )
        mel = self.flow_mel(speech_tokens, speech_token_lengths, speaker_prompts)

        mel_upsample_rate = self.token2wav.flow.up_rate
        rows_by_token_length: defaultdict[int, list[int]] = defaultdict(list)
        for row, token_length in enumerate(token_lengths):
            rows_by_token_length[token_length].append(row)
        waveforms_by_row: dict[int, torch.Tensor] = {}
        # note (MayDomine): padding changes HiFT's noncausal convolution boundaries.
        for token_length, row_indices in rows_by_token_length.items():
            speech_mel = (
                mel[row_indices, :, : token_length * mel_upsample_rate]
                .float()
                .contiguous()
            )
            group_waveforms, _ = self.token2wav.hift(speech_feat=speech_mel)
            for group_row, row in enumerate(row_indices):
                waveforms_by_row[row] = group_waveforms[group_row].reshape(-1)[
                    : token_length * SAMPLES_PER_CODEC_TOKEN
                ]
        host_waveforms = torch.cat(
            [waveforms_by_row[row] for row in range(len(token_lengths))]
        ).cpu()
        sample_counts = [length * SAMPLES_PER_CODEC_TOKEN for length in token_lengths]
        return [waveform.numpy() for waveform in host_waveforms.split(sample_counts)]
