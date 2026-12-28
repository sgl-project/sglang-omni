# SPDX-License-Identifier: Apache-2.0
"""Stage factories for GPT-SoVITS: preprocessing -> tts_engine -> vocoder."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import subprocess
import sys
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Protocol

import numpy as np
import torch

from sglang_omni.models.gpt_sovits.checkpoint import resolve_checkpoint
from sglang_omni.models.gpt_sovits.config import (
    CUDA_V5DEV_CACHE_THRESHOLD,
    CUDA_V5DEV_CACHE_WARMUP_STEPS,
    CUDA_V5DEV_FLOW_STEPS,
    DEFAULT_BLOCK_CACHE_THRESHOLD,
    DEFAULT_BLOCK_CACHE_WARMUP_STEPS,
    DEFAULT_FLOW_STEPS,
    ModelDtype,
)
from sglang_omni.models.gpt_sovits.encoders.bert import ChineseBertEncoder
from sglang_omni.models.gpt_sovits.encoders.bert_graph import capture_bert_graphs
from sglang_omni.models.gpt_sovits.encoders.reference import ReferenceEncoder
from sglang_omni.models.gpt_sovits.engine_builder import GPTSoVITSEngineBuilder
from sglang_omni.models.gpt_sovits.frontend.g2pw import G2PWPredictor
from sglang_omni.models.gpt_sovits.frontend.text_frontend import TextFrontend
from sglang_omni.models.gpt_sovits.model_runner import GPTSoVITSRequestData
from sglang_omni.models.gpt_sovits.payload_types import (
    GPTSoVITSState,
    HandoffEvents,
    SentenceStream,
)
from sglang_omni.models.gpt_sovits.request_builders import (
    EncodedTexts,
    GPTSoVITSPreprocessor,
)
from sglang_omni.models.gpt_sovits.scheduler import GPTSoVITSScheduler
from sglang_omni.models.gpt_sovits.sovits.config import (
    CUDA_SENTENCE_BATCH_SIZES,
    DEFAULT_SENTENCE_BATCH_SIZE,
    FLOW_MATCHING_VERSIONS,
    SOVITS_VERSIONS,
    VITS_DECODER_VERSIONS,
    SoVITSConfig,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import (
    SoVITSSynthesizer,
    VoiceReference,
)
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import (
    FRONT_BLOCK_COUNTS,
    BlockCacheConfig,
    BlockCacheMode,
)
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    SoVITSV5Config,
    SoVITSV5Synthesizer,
    supports_v5_block_graphs,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

# note (XXXXRT666): this many waiting requests share one pass through the BERT models.
ENCODED_REQUESTS = 8
# note (XXXXRT666): looking further than two batches raised V5turbo another 5% at 128 concurrent requests on H200, but its p95 latency by 30%.
MATCHED_BATCHES = 2

# note (XXXXRT666): each copy busies one CPU at the lowest scheduling class and exits within 0.1 s of losing its stage process, so a crash leaves no busy loop behind.
IDLE_SPIN_PROGRAM = """
import os, sys, time
cpu, stage_pid = int(sys.argv[1]), int(sys.argv[2])
os.sched_setaffinity(0, {cpu})
os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
while os.getppid() == stage_pid:
    deadline = time.monotonic() + 0.1
    while time.monotonic() < deadline:
        pass
"""


def cpu_quota_file(cgroup_membership: str, cgroup_root: Path) -> Path | None:
    """The CFS bandwidth limit on this process's cgroup or an ancestor, which the idle spin processes would spend."""
    for line in cgroup_membership.splitlines():
        hierarchy_id, controllers, cgroup_path = line.split(":", 2)
        if hierarchy_id == "0" and not controllers:
            mount, limit_name, unlimited = cgroup_root, "cpu.max", "max"
        elif "cpu" in controllers.split(","):
            mount, limit_name, unlimited = (
                cgroup_root / controllers,
                "cpu.cfs_quota_us",
                "-1",
            )
        else:
            continue
        levels = PurePosixPath(cgroup_path).parts[1:]
        for depth in range(len(levels), -1, -1):
            limit_file = mount.joinpath(*levels[:depth], limit_name)
            if limit_file.is_file() and limit_file.read_text().split()[0] != unlimited:
                return limit_file
            else:
                pass
    return None


def load_sovits_config(checkpoint_directory: Path) -> SoVITSConfig | SoVITSV5Config:
    """The hyperparameters in sovits/config.json: the VITS decoder's for the v2 family, the flow model's for V5."""
    config_path = checkpoint_directory / "sovits" / "config.json"
    config_values = json.loads(config_path.read_text(encoding="utf-8"))
    version = config_values.get("version") if isinstance(config_values, dict) else None
    if version in FLOW_MATCHING_VERSIONS:
        return SoVITSV5Config(**config_values)
    elif version in VITS_DECODER_VERSIONS:
        return SoVITSConfig(**config_values)
    else:
        raise ValueError(
            f"{config_path} names version {version!r}, not one of {SOVITS_VERSIONS}"
        )


def create_preprocessing_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: ModelDtype,
    max_concurrency: int,
    reference_cache: bool,
    stream_first_sentence: bool = False,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """Text frontend, BERT and the reference encoders, all on the stage's device in dtype; reference_cache reuses transcript and clip features across requests."""
    resolved_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    torch_dtype = resolve_dtype(dtype)
    sovits_config = load_sovits_config(checkpoint_directory)
    g2pw = G2PWPredictor.from_directory(
        checkpoint_directory / "g2pw", device=resolved_device, dtype=torch_dtype
    )
    bert_encoder = ChineseBertEncoder.from_directory(
        checkpoint_directory / "bert", device=resolved_device, dtype=torch_dtype
    )
    reference_encoder = ReferenceEncoder.from_directory(
        checkpoint_directory,
        sovits_config=sovits_config,
        device=resolved_device,
        dtype=torch_dtype,
    )
    preprocessor = GPTSoVITSPreprocessor(
        frontend=TextFrontend(asset_dir=checkpoint_directory / "frontend", g2pw=g2pw),
        bert_encoder=bert_encoder,
        reference_encoder=reference_encoder,
        sovits_version=sovits_config.version,
        device=resolved_device,
        reference_cache=reference_cache,
    )
    if (
        preprocessor.stream is not None
        and max_concurrency == 1
        and torch_dtype == torch.float16
        and torch.cuda.get_device_capability(resolved_device)[0] >= 8
    ):
        # note (XXXXRT666): a single frontend worker consumes each replay before reusing the shared graph pool.
        pool = torch.cuda.graph_pool_handle()
        if reference_encoder.speaker_encoder is not None:
            reference_encoder.speaker_encoder.capture_graphs(preprocessor.stream, pool)
        else:
            pass
        if bert_encoder.fast_encoder is not None:
            bert_encoder.fast_encoder.capture_graphs(preprocessor.stream, pool)
        else:
            bert_encoder.graphs = capture_bert_graphs(
                bert_encoder.model, preprocessor.stream, pool
            )
        if g2pw.model.fast_encoder is not None:
            g2pw.model.fast_encoder.capture_graphs(preprocessor.stream, pool)
        else:
            g2pw.model.graphs = capture_bert_graphs(
                g2pw.model.bert, preprocessor.stream, pool
            )
    else:
        pass
    if (
        stream_first_sentence
        and max_concurrency == 1
        and preprocessor.stream is not None
    ):
        return PreprocessingScheduler(preprocessor)
    else:
        return SimpleScheduler(preprocessor, max_concurrency=max_concurrency)


class PreprocessingScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Resume a document on the same frontend worker after its first audio is ready."""

    def __init__(self, preprocessor: GPTSoVITSPreprocessor) -> None:
        super().__init__(preprocessor)
        self.preprocessor = preprocessor
        self.encoded_texts: dict[str, EncodedTexts] = {}
        self.handoff_events = HandoffEvents()

    def new_request_streams(self, message: IncomingMessage) -> bool | None:
        """Whether a new request streams; None for a resumed document."""
        if message.type == "new_request" and isinstance(message.data, StagePayload):
            return bool(message.data.request.params.get("stream"))
        else:
            return None

    def collect_batch(self, first_msg: IncomingMessage) -> list[IncomingMessage]:
        batch = [first_msg]
        streams = self.new_request_streams(first_msg)
        # note (XXXXRT666): the texts of later complete recordings would delay the first audio of a stream, so only waiting requests of the same kind share an encoding. A resumed document has its own iterator and runs alone.
        while streams is not None and len(batch) < ENCODED_REQUESTS:
            try:
                message = self.inbox.get_nowait()
            except queue.Empty:
                break
            if self.new_request_streams(message) == streams:
                batch.append(message)
            else:
                self.pending_messages.append(message)
                break
        return batch

    def run_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        payloads = [
            message.data
            for message in batch
            if isinstance(message.data, StagePayload)
            and not self.is_aborted(message.request_id)
        ]
        if len(payloads) > 1:
            assert self.preprocessor.stream is not None
            with torch.cuda.stream(self.preprocessor.stream):
                encoded = self.preprocessor.encode_waiting(payloads)
            self.encoded_texts = {
                payload.request_id: texts
                for payload, texts in zip(payloads, encoded, strict=True)
                if texts is not None
            }
        else:
            pass
        for message in batch:
            try:
                self.run_single(message, loop)
            except Exception as error:
                logger.exception(
                    f"GPT-SoVITS preprocessing failed for {message.request_id}"
                )
                self.emit_error(message.request_id, error, self.outbox)

    def run_single(self, msg: IncomingMessage, loop: asyncio.AbstractEventLoop) -> None:
        encoded = self.encoded_texts.pop(msg.request_id, None)
        # note (XXXXRT666): As in SimpleScheduler, a request cancelled while queued skips G2P, BERT and the reference encoder, and its errors are dropped.
        if self.consume_if_aborted(msg.request_id):
            return
        else:
            pass
        first = isinstance(msg.data, StagePayload)
        if first:
            work = self.preprocessor.prepare_batches(
                msg.data,
                stream_first=bool(msg.data.request.params.get("stream")),
                encoded=encoded,
            )
        else:
            assert isinstance(msg.data, Iterator)
            work = msg.data
        stream = self.preprocessor.stream
        assert stream is not None
        with torch.cuda.stream(stream):
            try:
                result = next(work)
            except Exception:
                if self.consume_if_aborted(msg.request_id):
                    return
                else:
                    pass
                raise
            # note (XXXXRT666): Only the colocated AR stream needs to wait for these features.
            ready = self.handoff_events.record(stream)
        if self.consume_if_aborted(msg.request_id):
            return
        else:
            state = result.data
            assert isinstance(state, GPTSoVITSState)
            state.stream_event = ready
        if first and state.stream is not None:
            # note (XXXXRT666): only a local CUDA pipeline shares this continuation. The frontend worker stays free for other requests.
            state.resume_frontend = partial(
                self.inbox.put, IncomingMessage(msg.request_id, "new_request", work)
            )
            self.outbox.put(
                OutgoingMessage(
                    request_id=msg.request_id,
                    type="stream",
                    target="tts_engine",
                    data=result,
                )
            )
        else:
            self.emit_result(msg.request_id, result, self.outbox)


def create_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    dtype: ModelDtype,
    context_length: int,
    unsplit_context_length: int,
    max_sentence_tokens: int,
    max_running_requests: int,
    cuda_graph: bool,
    async_decode: bool,
    compile_sampler: bool,
    sampler_cuda_graph: bool,
    keep_cpus_awake: bool,
    prefix_rows: int | None = 0,
    server_args_overrides: dict[str, object] | None = None,
) -> OmniScheduler[GPTSoVITSRequestData]:
    """The text-to-semantic engine on SGLang."""
    if keep_cpus_awake and not sys.platform.startswith("linux"):
        raise ValueError("keep_cpus_awake needs Linux SCHED_IDLE")
    elif keep_cpus_awake:
        quota_file = cpu_quota_file(
            Path("/proc/self/cgroup").read_text(), Path("/sys/fs/cgroup")
        )
        if quota_file is not None:
            raise ValueError(
                f"keep_cpus_awake cannot run under the CPU quota in {quota_file}: "
                "the spin processes spend the same quota and get the serving threads "
                "throttled. Limit CPUs with a cpuset or taskset instead"
            )
        else:
            pass
        cpu_ids = sorted(os.sched_getaffinity(0))
        for cpu_id in cpu_ids:
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    IDLE_SPIN_PROGRAM,
                    str(cpu_id),
                    str(os.getpid()),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        logger.info(
            f"Keeping CPUs {cpu_ids} out of idle states with SCHED_IDLE spin processes"
        )
    else:
        pass
    checkpoint_directory = resolve_checkpoint(model_path)
    scheduler = GPTSoVITSEngineBuilder(
        context_length=context_length,
        unsplit_context_length=unsplit_context_length,
        max_sentence_tokens=max_sentence_tokens,
        max_running_requests=max_running_requests,
        cuda_graph=cuda_graph,
        async_decode=async_decode,
        compile_sampler=compile_sampler,
        sampler_cuda_graph=sampler_cuda_graph,
    ).build(
        checkpoint_directory,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
    assert isinstance(scheduler, GPTSoVITSScheduler)
    if prefix_rows is None:
        version = load_sovits_config(Path(checkpoint_directory)).version
        scheduler.share_process_with_vocoder(
            CUDA_SENTENCE_BATCH_SIZES.get(version, DEFAULT_SENTENCE_BATCH_SIZE)
        )
    else:
        scheduler.share_process_with_vocoder(prefix_rows)
    return scheduler


class VocoderBatches(Protocol):
    def __call__(
        self, payloads: list[StagePayload], *, prefix: bool = False
    ) -> Iterator[list[StagePayload] | None]: ...


def vocoder_state(message: IncomingMessage) -> GPTSoVITSState:
    payload = message.data
    assert isinstance(payload, StagePayload)
    assert isinstance(payload.data, GPTSoVITSState)
    return payload.data


class VocoderScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Publish one compatible group at a time so a slow voice cannot hold another group's finished audio."""

    def __init__(
        self,
        batches: VocoderBatches,
        max_batch_size: int,
        default_flow_steps: int | None,
    ) -> None:
        self.batches = batches
        self.default_flow_steps = default_flow_steps
        super().__init__(
            lambda payload: self.vocode_batch([payload])[0],
            batch_compute_fn=self.vocode_batch,
            max_batch_size=max_batch_size,
        )

    def vocode_batch(self, payloads: list[StagePayload]) -> list[StagePayload]:
        return next(result for result in self.batches(payloads) if result is not None)

    def next_message(self) -> IncomingMessage:
        message = super().next_message()
        if message.type == "stream_chunk" and not self.is_aborted(message.request_id):
            item = message.data
            assert isinstance(item, StreamItem) and isinstance(item.data, StagePayload)
            try:
                next(self.batches([item.data], prefix=True))
                state = item.data.data
                assert isinstance(state, GPTSoVITSState)
                if state.resume_frontend is not None:
                    state.resume_frontend()
                    state.resume_frontend = None
                else:
                    pass
            except Exception as error:
                state_on_error = item.data.data
                if (
                    isinstance(state_on_error, GPTSoVITSState)
                    and state_on_error.stream is not None
                ):
                    state_on_error.stream.waveforms.clear()
                else:
                    pass
                self.abort(message.request_id)
                self.emit_error(message.request_id, error, self.outbox)
        elif message.type == "stream_chunk":
            item = message.data
            if isinstance(item, StreamItem) and isinstance(item.data, StagePayload):
                aborted_state = item.data.data
                if (
                    isinstance(aborted_state, GPTSoVITSState)
                    and aborted_state.stream is not None
                ):
                    aborted_state.stream.waveforms.clear()
                else:
                    pass
            else:
                pass
        else:
            pass
        return message

    def run_single(self, msg: IncomingMessage, loop: asyncio.AbstractEventLoop) -> None:
        if isinstance(msg.data, StagePayload):
            work = self.batches([msg.data])
        else:
            assert isinstance(msg.data, Iterator)
            work = msg.data
        result = next(work)
        if self.consume_if_aborted(msg.request_id):
            if isinstance(msg.data, StagePayload):
                aborted_state = msg.data.data
                if (
                    isinstance(aborted_state, GPTSoVITSState)
                    and aborted_state.stream is not None
                ):
                    aborted_state.stream.waveforms.clear()
                else:
                    pass
            else:
                pass
            return
        elif result is None:
            # note (XXXXRT666): only one queue entry owns the unfinished document, so aborting it also drops its waveforms.
            self.inbox.put(IncomingMessage(msg.request_id, "new_request", work))
        else:
            self.emit_result(msg.request_id, result[0], self.outbox)

    def run_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        for message in batch:
            if isinstance(message.data, Iterator):
                continue
            else:
                backlog = vocoder_state(message).vocoder_backlog
            if backlog is not None:
                backlog.discard(message.request_id)
            else:
                pass
        super().run_batch(batch, loop)

    def collect_batch(self, first_msg: IncomingMessage) -> list[IncomingMessage]:
        batch = [first_msg]
        if isinstance(first_msg.data, Iterator):
            return batch
        else:
            first = vocoder_state(first_msg)
        remaining = self.max_batch_size - len(first.sentences)
        if (
            remaining <= 0
            or first.vocoder_reference_key is None
            or first.stream is not None
        ):
            return batch
        else:
            pass

        while True:
            try:
                self.pending_messages.append(self.inbox.get_nowait())
            except queue.Empty:
                break
        # note (XXXXRT666): the oldest request always runs, and the bounded choice of similar lengths keeps the padding small without holding a request back for long.
        candidates: list[IncomingMessage] = []
        removed: set[int] = set()
        for message in self.pending_messages:
            if (
                message.type != "new_request"
                or isinstance(message.data, Iterator)
                or len(candidates) == MATCHED_BATCHES * self.max_batch_size
            ):
                break
            elif self.consume_if_aborted(message.request_id):
                removed.add(id(message))
                continue
            else:
                candidate = vocoder_state(message)
            if (
                candidate.stream is None
                and len(candidate.sentences) <= remaining
                and first.can_decode_with(candidate, self.default_flow_steps)
            ):
                candidates.append(message)
            else:
                pass
        length = first.longest_sentence_tokens
        candidates.sort(
            key=lambda message: abs(
                vocoder_state(message).longest_sentence_tokens - length
            )
        )
        for message in candidates:
            sentence_count = len(vocoder_state(message).sentences)
            if sentence_count <= remaining:
                batch.append(message)
                remaining -= sentence_count
            else:
                pass
        removed.update(id(message) for message in batch)
        self.pending_messages = deque(
            message for message in self.pending_messages if id(message) not in removed
        )
        return batch


AudioPayload = dict[str, bytes | memoryview | list[int] | str | int]


@dataclass(kw_only=True)
class VocoderSentence:
    semantic_ids: torch.Tensor
    phone_ids: torch.Tensor
    reference: VoiceReference
    generator: torch.Generator | None
    waveform: torch.Tensor | None = None


def leading_silence_samples(samples: np.ndarray, sample_rate: int) -> int:
    """Keep 50 ms before the first active 10 ms frame of the first sentence."""
    frame_samples = sample_rate // 100
    frame_count = samples.size // frame_samples
    if frame_count <= 5:
        return 0
    else:
        frames = samples[: frame_count * frame_samples].reshape(
            frame_count, frame_samples
        )
    full_scale = 32767.0 if samples.dtype == np.int16 else 1.0
    power = np.einsum("ij,ij->i", frames, frames, dtype=np.float32) / frame_samples
    # note (XXXXRT666): cap the relative threshold at -50 dBFS and protect brief peaks that frame averaging could hide.
    threshold = min(power.max() * 0.001, full_scale**2 * 1e-5)
    active = (power > threshold) | (np.abs(frames).max(axis=1) > full_scale * 0.01)
    return max(0, int(active.argmax()) - 5) * frame_samples


def pcm16_samples(waveform: torch.Tensor) -> torch.Tensor:
    # note (XXXXRT666): the client will only add a container. Match its float32 clipping and truncation before host transfer.
    return waveform.float().clamp(-1, 1).mul_(32767).to(torch.int16)


class HostAudioCopy:
    """Bring a vocoder batch's audio to the host with one non-blocking copy per sample format and one wait.

    A pageable copy per request holds the CUDA driver until its decode finishes, which stalls event creation in the other stage threads of the process. The returned arrays are views that the next call overwrites.
    """

    def __init__(self) -> None:
        self.buffers: dict[torch.dtype, torch.Tensor] = {}
        self.copied = torch.cuda.Event()

    def __call__(self, samples: list[torch.Tensor]) -> list[np.ndarray]:
        hosts = []
        for group in samples:
            buffer = self.buffers.get(group.dtype)
            if buffer is None or buffer.numel() < group.numel():
                buffer = torch.empty(
                    1 << (group.numel() - 1).bit_length(),
                    dtype=group.dtype,
                    pin_memory=True,
                )
                self.buffers[group.dtype] = buffer
            else:
                pass
            host = buffer[: group.numel()]
            host.copy_(group, non_blocking=True)
            hosts.append(host.numpy())
        self.copied.record()
        self.copied.synchronize()
        return hosts


def waveform_payloads(
    requests: list[VocoderRequest],
    waveforms: list[list[torch.Tensor] | None],
    sample_rate: int,
    host_copy: HostAudioCopy | None = None,
) -> list[AudioPayload]:
    """Encode each request's audio; with host_copy, one cast and one host copy serve every request of a sample format."""
    payloads: dict[int, AudioPayload] = {}
    formats: dict[bool, list[int]] = {}
    for index, (request, sentences) in enumerate(zip(requests, waveforms, strict=True)):
        if sentences is None:
            payloads[index] = {"sample_rate": sample_rate, "modality": "audio"}
        elif host_copy is None or not sentences:
            payloads[index] = request.waveform_payload(sentences, sample_rate)
        else:
            formats.setdefault(request.accepts_pcm16(sentences[0]), []).append(index)
    batches = []
    for use_pcm16, indexes in formats.items():
        flat = torch.cat(
            [sentence.reshape(-1) for index in indexes for sentence in waveforms[index]]
        )
        batches.append(pcm16_samples(flat) if use_pcm16 else flat.detach().float())
    hosts = host_copy(batches) if host_copy is not None and batches else []
    for (use_pcm16, indexes), host in zip(formats.items(), hosts, strict=True):
        offset = 0
        for index in indexes:
            sentences = waveforms[index]
            assert sentences is not None
            count = sum(sentence.numel() for sentence in sentences)
            samples = host[offset : offset + count]
            offset += count
            payloads[index] = requests[index].samples_payload(
                # note (XXXXRT666): PCM payloads keep a view of their samples, and the next batch overwrites the pinned buffer.
                samples.copy() if use_pcm16 else samples,
                sentences[0].numel(),
                sample_rate,
                use_pcm16=use_pcm16,
            )
    return [payloads[index] for index in range(len(requests))]


class VocoderRequest:
    """Allocate a request's budget in text order before assigning its sentences to batches."""

    def __init__(
        self,
        payload: StagePayload,
        device: torch.device,
        *,
        end_sentence: int | None = None,
    ) -> None:
        state = payload.data
        assert isinstance(state, GPTSoVITSState)
        self.state = state
        self.payload = payload
        token_limit = state.max_new_tokens
        progress = state.stream or SentenceStream()
        self.finish_reason = progress.finish_reason
        self.prompt_tokens = progress.prompt_tokens
        self.rows: list[VocoderSentence] = []
        first = state.sentences[0]
        reference = VoiceReference(
            key=(
                state.vocoder_reference_key
                if device.type == "cuda" and current_platform.is_cuda()
                else None
            ),
            spectrogram=state.reference_spectrogram,
            speaker_embedding=state.speaker_embedding,
            prompt_semantic_ids=first.prompt_semantic_ids,
            prompt_phone_ids=first.phone_ids[: state.prompt_phone_count],
            mel=state.reference_mel,
        )
        remaining = token_limit - progress.completion_tokens
        for sentence in state.sentences[progress.consumed_sentences : end_sentence]:
            codes = sentence.semantic_ids
            assert codes is not None
            self.prompt_tokens += (
                sentence.phone_ids.numel() + sentence.prompt_semantic_ids.numel()
            )
            if sentence.finish_reason == "length" or codes.numel() > remaining:
                self.finish_reason = "length"
            else:
                pass
            codes = codes[:remaining]
            if not codes.numel():
                continue
            else:
                pass
            remaining -= codes.numel()
            self.rows.append(
                VocoderSentence(
                    semantic_ids=codes,
                    phone_ids=sentence.phone_ids[state.prompt_phone_count :],
                    reference=reference,
                    generator=(
                        None
                        if sentence.seed is None
                        else torch.Generator(device=device).manual_seed(sentence.seed)
                    ),
                )
            )
        self.completion_tokens = token_limit - remaining
        if end_sentence is not None:
            progress.consumed_sentences = end_sentence
            progress.prompt_tokens = self.prompt_tokens
            progress.completion_tokens = self.completion_tokens
            progress.finish_reason = self.finish_reason
        else:
            pass

    def take_waveforms(self) -> list[torch.Tensor] | None:
        """This request's decoded sentences in text order; None when the stream already sent them."""
        if self.state.stream is not None and self.state.stream.emit_chunks:
            return None
        else:
            pass
        waveforms = (
            list(self.state.stream.waveforms) if self.state.stream is not None else []
        )
        if self.state.stream is not None:
            self.state.stream.waveforms.clear()
        else:
            pass
        for row in self.rows:
            assert row.waveform is not None
            waveforms.append(row.waveform)
        return waveforms

    def accepts_pcm16(self, waveform: torch.Tensor) -> bool:
        return (
            waveform.is_cuda
            and current_platform.is_cuda()
            and bool(self.payload.request.metadata.get("accept_pcm16"))
        )

    def waveform_payload(
        self, waveforms: list[torch.Tensor], sample_rate: int
    ) -> AudioPayload:
        if not waveforms:
            waveform = torch.zeros(0)
        elif len(waveforms) == 1:
            waveform = waveforms[0]
        else:
            waveform = torch.cat(waveforms)
        use_pcm16 = self.accepts_pcm16(waveform)
        if use_pcm16:
            waveform = pcm16_samples(waveform)
        else:
            waveform = waveform.detach().float()
        return self.samples_payload(
            waveform.cpu().numpy().reshape(-1),
            waveforms[0].numel() if waveforms else 0,
            sample_rate,
            use_pcm16=use_pcm16,
        )

    def samples_payload(
        self,
        samples: np.ndarray,
        first_sentence_samples: int,
        sample_rate: int,
        *,
        use_pcm16: bool,
    ) -> AudioPayload:
        stream = self.state.stream
        if samples.size and (stream is None or not stream.has_emitted_audio):
            first_sentence = samples[:first_sentence_samples]
            samples = samples[leading_silence_samples(first_sentence, sample_rate) :]
            if stream is not None:
                stream.has_emitted_audio = True
            else:
                pass
        else:
            pass
        if use_pcm16:
            return {
                "audio_data": memoryview(samples).cast("B").toreadonly(),
                "sample_rate": sample_rate,
                "modality": "audio",
            }
        else:
            return audio_waveform_payload(
                samples, sample_rate=sample_rate, modality="audio"
            )

    def result(
        self, sample_rate: int, audio: AudioPayload | None = None
    ) -> StagePayload:
        if audio is None:
            audio = waveform_payloads([self], [self.take_waveforms()], sample_rate)[0]
        else:
            pass
        return StagePayload(
            request_id=self.payload.request_id,
            request=self.payload.request,
            data={
                **audio,
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.prompt_tokens + self.completion_tokens,
                },
                "finish_reason": self.finish_reason,
            },
        )


def create_vocoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: ModelDtype,
    max_batch_size: int | None = None,
    block_cache: BlockCacheMode,
    block_cache_threshold: float | None = None,
    block_cache_warmup_steps: int | None = None,
    block_cache_downsample: int,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """SoVITS decode of each request's semantic ids into a float32 waveform at the model's rate: 32 kHz for the v2 family, 48 kHz for V5; the block cache settings apply to V5's flow model."""
    resolved_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    sovits_config = load_sovits_config(checkpoint_directory)
    torch_dtype = resolve_dtype(dtype)
    use_v5dev_graphs = sovits_config.version == "v5dev" and supports_v5_block_graphs(
        resolved_device, torch_dtype
    )
    if use_v5dev_graphs:
        default_flow_steps: int | None = CUDA_V5DEV_FLOW_STEPS
        default_threshold = CUDA_V5DEV_CACHE_THRESHOLD
        default_warmup_steps = CUDA_V5DEV_CACHE_WARMUP_STEPS
        if block_cache == "auto":
            block_cache = "f1"
        else:
            pass
    else:
        default_flow_steps = DEFAULT_FLOW_STEPS.get(sovits_config.version)
        default_threshold = DEFAULT_BLOCK_CACHE_THRESHOLD
        default_warmup_steps = DEFAULT_BLOCK_CACHE_WARMUP_STEPS
    block_cache_config = BlockCacheConfig(
        mode=block_cache,
        threshold=(
            default_threshold
            if block_cache_threshold is None
            else block_cache_threshold
        ),
        warmup_steps=(
            default_warmup_steps
            if block_cache_warmup_steps is None
            else block_cache_warmup_steps
        ),
        downsample=block_cache_downsample,
    )
    use_cuda_batches = resolved_device.type == "cuda" and current_platform.is_cuda()
    if max_batch_size is not None:
        sentence_batch_size = max_batch_size
    elif use_cuda_batches:
        sentence_batch_size = CUDA_SENTENCE_BATCH_SIZES.get(
            sovits_config.version, DEFAULT_SENTENCE_BATCH_SIZE
        )
    else:
        sentence_batch_size = DEFAULT_SENTENCE_BATCH_SIZE
    synthesizer: SoVITSSynthesizer | SoVITSV5Synthesizer
    if isinstance(sovits_config, SoVITSV5Config):
        synthesizer = SoVITSV5Synthesizer.from_directory(
            checkpoint_directory,
            sovits_config,
            device=resolved_device,
            dtype=torch_dtype,
            max_batch_size=sentence_batch_size,
            cache_front_blocks=(
                FRONT_BLOCK_COUNTS[block_cache]
                if block_cache != "auto" and block_cache_config.threshold > 0
                else 0
            ),
            block_cache_downsample=block_cache_config.downsample,
        )
    else:
        synthesizer = SoVITSSynthesizer.from_directory(
            checkpoint_directory,
            sovits_config,
            device=resolved_device,
            dtype=torch_dtype,
            max_batch_size=sentence_batch_size,
        )
    # note (XXXXRT666): loading frees float32 staging copies of the weights; hand their cached blocks back to the other stages on the GPU
    torch.cuda.empty_cache()
    if use_cuda_batches:
        # note (XXXXRT666): run vocoder kernels and host audio copies on a non-blocking stream so AR steps on the default stream are not stalled by vocoder syncs.
        vocoder_stream: torch.cuda.Stream | None = torch.cuda.Stream(
            device=resolved_device
        )
        vocoder_stream.wait_stream(torch.cuda.current_stream(resolved_device))
    else:
        vocoder_stream = None
    host_copy = HostAudioCopy() if use_cuda_batches else None

    def vocode_batches(
        payloads: list[StagePayload], *, prefix: bool = False
    ) -> Iterator[list[StagePayload] | None]:
        state = payloads[0].data
        assert isinstance(state, GPTSoVITSState)
        if prefix:
            # note (XXXXRT666): streaming requests play sentence one immediately; pipelined non-streaming requests always decode full batches.
            assert state.stream is not None
            count = (
                sentence_batch_size
                if (state.stream.consumed_sentences or not state.stream.emit_chunks)
                else 1
            )
            end_sentence = min(
                state.ready_sentences, state.stream.consumed_sentences + count
            )
            requests = [
                VocoderRequest(payloads[0], resolved_device, end_sentence=end_sentence)
            ]
        else:
            requests = [
                VocoderRequest(payload, resolved_device) for payload in payloads
            ]
        assert all(
            state.can_decode_with(request.state, default_flow_steps)
            for request in requests[1:]
        )
        flow_steps = state.flow_steps or default_flow_steps
        sentences = [row for request in requests for row in request.rows]
        batch_starts = range(0, len(sentences), sentence_batch_size)
        if (
            use_cuda_batches
            and state.stream is None
            and len(sentences) > sentence_batch_size
        ):
            # note (XXXXRT666): keep the longest rows in the partial batch and run it first so smaller batches can reuse large allocations.
            sentences.sort(key=lambda row: row.semantic_ids.numel())
            batch_starts = batch_starts[::-1]
        else:
            pass
        if vocoder_stream is not None:
            for request in requests:
                if request.state.stream_event is not None:
                    vocoder_stream.wait_event(request.state.stream_event)
                else:
                    pass
        else:
            pass
        for index, start in enumerate(batch_starts):
            if index and use_cuda_batches:
                yield None
            else:
                pass
            batch = sentences[start : start + sentence_batch_size]
            semantic_ids = [row.semantic_ids for row in batch]
            phone_ids = [row.phone_ids for row in batch]
            references = [row.reference for row in batch]
            generators = [row.generator for row in batch]
            stream_context = (
                torch.cuda.stream(vocoder_stream)
                if vocoder_stream is not None
                else nullcontext()
            )
            with stream_context:
                if vocoder_stream is not None:
                    for codes in semantic_ids:
                        if codes.is_cuda:
                            codes.record_stream(vocoder_stream)
                        else:
                            pass
                else:
                    pass
                if isinstance(synthesizer, SoVITSV5Synthesizer):
                    assert flow_steps is not None and state.guidance_rate is not None
                    decoded = synthesizer.decode(
                        semantic_ids,
                        phone_ids,
                        references,
                        speed=state.speed,
                        flow_steps=flow_steps,
                        guidance_rate=state.guidance_rate,
                        generators=generators,
                        block_cache_config=block_cache_config,
                    )
                else:
                    assert state.noise_scale is not None
                    decoded = synthesizer.decode(
                        semantic_ids,
                        phone_ids,
                        references,
                        speed=state.speed,
                        noise_scale=state.noise_scale,
                        generators=generators,
                    )
                if state.stream is not None and state.stream.emit_chunks:
                    # note (XXXXRT666): wake the CPU frontend only after the first audio chunk leaves this process over ZMQ, avoiding GIL contention on TTFB.
                    on_sent = state.resume_frontend
                    state.resume_frontend = None
                    scheduler.outbox.put(
                        OutgoingMessage(
                            request_id=payloads[0].request_id,
                            type="stream",
                            data=waveform_payloads(
                                requests[:1],
                                [decoded],
                                synthesizer.sample_rate,
                                host_copy,
                            )[0],
                            metadata={"modality": "audio"},
                            on_sent=on_sent,
                        )
                    )
                elif state.stream is not None and prefix:
                    state.stream.waveforms.extend(decoded)
                else:
                    for row, waveform in zip(batch, decoded, strict=True):
                        row.waveform = waveform
        if prefix:
            yield []
        else:
            result_context = (
                torch.cuda.stream(vocoder_stream)
                if vocoder_stream is not None
                else nullcontext()
            )
            with result_context:
                audios = waveform_payloads(
                    requests,
                    [request.take_waveforms() for request in requests],
                    synthesizer.sample_rate,
                    host_copy,
                )
                results = [
                    request.result(synthesizer.sample_rate, audio)
                    for request, audio in zip(requests, audios, strict=True)
                ]
            yield results

    scheduler = VocoderScheduler(
        vocode_batches,
        max_batch_size=sentence_batch_size if use_cuda_batches else 1,
        default_flow_steps=default_flow_steps,
    )
    return scheduler
