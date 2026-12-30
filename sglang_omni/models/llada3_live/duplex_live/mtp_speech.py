"""Isolated MTP sessions sharing stage engines behind the speech HTTP API."""

import asyncio
import base64
import concurrent.futures
import gc
import queue
import threading
import uuid
from dataclasses import dataclass, field

import numpy as np

from sglang_omni.models.llada3_live.duplex_live.mapped_tts import MappedTTS
from sglang_omni.models.llada3_live.duplex_live.mtp_runtime import (
    OnlineInput,
    SpeechCancelled,
)
from sglang_omni.models.llada3_live.duplex_live.talker_instruct import (
    PRIORITIES,
    select_instruct,
)
from sglang_omni.models.llada3_live.talker import infer_reindex


@dataclass
class Speech:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=256))
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    samples: int = 0
    input_done: bool = False
    done: bool = False
    mapped: object = None


class MTPIngress:
    def __init__(self, service, sid, byte_table):
        self.job = service.jobs[sid]

    async def push(self, ids):
        try:
            self.job.input.packets.put_nowait(ids)
        except queue.Full as error:
            raise ValueError("MTP input queue full") from error

    async def finish(self):
        try:
            self.job.input.packets.put_nowait(None)
        except queue.Full as error:
            raise ValueError("MTP input queue full") from error


class MTPSpeech:
    def __init__(
        self,
        model_package,
        router_package,
        *,
        backend="sglang",
        device="cuda",
        slots=2,
        batch_wait_ms=1.0,
        speaker="llada_female",
        pin_first_frames=4,
        reindex_stride=0,
    ):
        self.model_package = str(model_package)
        self.backend = backend
        if self.backend not in ("torch", "sglang"):
            raise ValueError("backend must be torch or sglang")
        else:
            pass
        self.device = device
        self.batch_adapters = {}
        self.batch_wait_ms = batch_wait_ms
        if not 0 <= self.batch_wait_ms <= 10:
            raise ValueError("batch_wait_ms must be between 0 and 10")
        else:
            pass
        self.pin_first_frames = pin_first_frames
        if not 1 <= self.pin_first_frames <= 4:
            raise ValueError("pin_first_frames must be 1 through 4")
        else:
            pass
        self.reindex_stride = reindex_stride
        if self.reindex_stride < 0:
            raise ValueError("reindex_stride must be nonnegative")
        else:
            pass
        self.reference = infer_reindex
        self.jobs = {}
        self.cleanup_tasks = set()
        self.speaker = speaker
        self.mapper = MappedTTS(MTPIngress, router_package)
        self.slots = slots
        if self.backend == "torch":
            self.slots = 1  # One eager stream per worker.
        else:
            pass
        if not 1 <= self.slots <= 8:
            raise ValueError("slots must be 1 through 8")
        else:
            pass
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.slots, thread_name_prefix="mtp"
        )
        self.runtime = None
        self.text_tokenizer = None
        self.total_steps = self.total_sessions = self.total_eos = self.failures = 0
        self.total_prefills = 0
        self.last_metrics = {}

    def initialize(self):
        import torch

        if self.backend == "sglang":
            torch.set_num_threads(1)
        else:
            pass
        config = self.reference.ReindexConfig(
            pin_first_frames=self.pin_first_frames, reindex_stride=self.reindex_stride
        )
        self.runtime = self.reference.LLaDA3LiveTalker(
            self.model_package, config=config, backend=self.backend, device=self.device
        )
        from tokenizers import Tokenizer

        # Keep ordinary speech encoding independent of the HF tokenizer used
        # for cached instruction prefixes. Literal special-token spellings in
        # speech remain ordinary bytes; concurrent speech cannot change prefix
        # tokenization options on the shared delivery tokenizer.
        self.text_tokenizer = Tokenizer.from_str(
            self.runtime.rt.tokenizer.backend_tokenizer.to_str()
        )
        self.text_tokenizer.no_padding()
        self.text_tokenizer.no_truncation()
        self.text_tokenizer.encode_special_tokens = True
        if self.backend == "torch":
            self.pin_first_frames = 0
            self.runtime.rt.prewarm(self.speaker, "chinese", "")
            return
        else:
            pass
        from sglang_omni.models.llada3_live.duplex_live.mtp_sglang import attach_sglang

        self.batch_adapters = attach_sglang(
            self.runtime.rt, self.slots, self.batch_wait_ms
        )
        # Cache all supported instruction prefixes before admitting callers.
        for language in ("chinese", "english"):
            for instruct in ("", *PRIORITIES):
                self.runtime.rt.prewarm(self.speaker, language, instruct)
        # Warm both languages and all first-frame graphs before accepting calls.
        for language, text in [
            ("chinese", "你好，语音服务已准备好。"),
            ("english", "Hello, the speech service is ready."),
        ]:
            for _ in range(2):
                _, metrics = self.runtime.synthesize(
                    text, language=language, speaker=self.speaker
                )
                if not metrics.get("eos") or metrics.get("silence_early_stops"):
                    raise RuntimeError(f"MTP warmup failed: {metrics}")
                else:
                    pass
        for adapter in self.batch_adapters.values():
            adapter.warm()
        if self.batch_adapters:
            torch.cuda.empty_cache()
        else:
            pass

    async def start(self):
        await asyncio.get_running_loop().run_in_executor(self.executor, self.initialize)
        if self.backend == "sglang":
            # Move the initial full heap scan off the audio path, as in the
            # frontend process. Session objects remain subject to normal GC.
            gc.collect()
            gc.freeze()
        else:
            pass

    def health(self):
        active = sum(not j.done for j in self.jobs.values())
        graphs = sum(a.health()["cuda_graphs"] for a in self.batch_adapters.values())
        return {
            "ready": self.runtime is not None,
            "backend": f"mtp-llada-live-{self.backend}",
            "model": "LLaDA-Live Talker (MTP)",
            "model_package": self.model_package,
            "speaker": self.speaker,
            "sample_rate": 24000,
            "token_transport": "llada_live_ids",
            "active": active,
            "normalization": "streaming text normalization and incremental BPE",
            "text_tokenization": "one-token tail; immediate first token; 500ms idle bound",
            "instruct_policy": "one label: dialect > emotion > style; first peer wins",
            "engine": {
                "active_sessions": active,
                "frontend_active_sessions": active,
                "active_slots": active,
                "free_slots": self.slots - active,
                "pin_first_frames": self.pin_first_frames,
                "total_steps": self.total_steps,
                "total_prefills": self.total_prefills,
                "prefix_cache_entries": (
                    len(self.runtime.rt.prefix_cache) if self.runtime else 0
                ),
                "total_sessions": self.total_sessions,
                "total_eos": self.total_eos,
                "decode_cuda_graph": {
                    "enabled": self.backend == "sglang",
                    "cached_graphs": graphs,
                    "failures": 0,
                },
                "execution_failures": self.failures,
                "slots_per_worker": self.slots,
                "batching": {
                    name: adapter.health()
                    for name, adapter in self.batch_adapters.items()
                },
                "max_batch_size": self.slots if self.batch_adapters else 1,
                "steady_max_batch_size": (
                    min(self.slots, 4) if self.batch_adapters else 1
                ),
                "reindex_stride": (
                    getattr(self.runtime.config, "reindex_stride", 0)
                    if self.runtime
                    else 0
                ),
                "batch_wait_ms": self.batch_wait_ms if self.batch_adapters else 0,
                "graph_scope": (
                    "SRT talker and acoustic decode buckets"
                    if self.backend == "sglang"
                    else "none"
                ),
                "last_metrics": self.last_metrics,
            },
        }

    async def create(self, language="chinese", attributes=None):
        instruct = select_instruct(attributes)
        if sum(not j.done for j in self.jobs.values()) >= self.slots:
            from fastapi import HTTPException

            raise HTTPException(429, "MTP synthesis slots busy")
        else:
            pass
        j = Speech()
        j.cancelled = threading.Event()
        j.input = OnlineInput(
            self.mapper.router.qwen_bytes,
            j.cancelled,
            language,
            self.reference,
            self.text_tokenizer,
        )
        self.jobs[j.id] = j
        j.mapped = self.mapper.session(self, j.id)
        loop = asyncio.get_running_loop()
        j.future = loop.run_in_executor(
            self.executor, self.run, j, language, instruct, loop
        )
        return j

    def run(self, j, language, instruct, loop):
        import torch

        def emit(event):
            j.input.check_cancelled()
            future = asyncio.run_coroutine_threadsafe(j.events.put(event), loop)
            try:
                while True:
                    try:
                        future.result(timeout=0.05)
                        return
                    except concurrent.futures.TimeoutError:
                        j.input.check_cancelled()
            except BaseException:
                future.cancel()
                raise

        metrics = {}
        self.total_sessions += 1
        try:
            with torch.inference_mode():
                for pcm in self.runtime.synthesize_units(
                    j.input,
                    language=language,
                    speaker=self.speaker,
                    instruct=instruct,
                    stats_out=metrics,
                ):
                    j.input.check_cancelled()
                    pcm = np.asarray(pcm, dtype="<f4")
                    if len(pcm) != 1920 or not np.isfinite(pcm).all():
                        raise RuntimeError("MTP returned invalid PCM frame")
                    else:
                        pass
                    j.samples += len(pcm)
                    self.total_steps += 1
                    emit(
                        {
                            "type": "audio",
                            "speech_id": j.id,
                            "sample_rate": 24000,
                            "samples": len(pcm),
                            "audio_samples_end": j.samples,
                            "pcm_f32_base64": base64.b64encode(pcm.tobytes()).decode(),
                        }
                    )
            metrics["natural_eos"] = bool(
                metrics.get("eos") and not metrics.get("silence_early_stops")
            )
            metrics.update(
                instruct=instruct,
                normalized_packets=j.input.normalized_packets,
                tn_applied=bool(j.input.normalized_packets),
                tn_ms=round(j.input.tn_ms, 3),
                tokenization=j.input.token_stream.metrics(),
            )
            self.last_metrics = metrics
            self.total_prefills += not metrics.get("prefix_cache_hit", False)
            if not j.input_done or not metrics.get("eos") or not j.samples:
                raise RuntimeError(f"MTP incomplete output: {metrics}")
            else:
                pass
            self.total_eos += 1
            emit(
                {
                    "type": "done",
                    "speech_id": j.id,
                    "audio_samples": j.samples,
                    "metrics": metrics,
                }
            )
        except SpeechCancelled:
            pass
        except Exception as error:
            self.failures += 1
            if not j.cancelled.is_set():
                emit(
                    {
                        "type": "error",
                        "speech_id": j.id,
                        "reason": str(error),
                        "metrics": metrics,
                    }
                )
            else:
                pass
        finally:
            # A slot remains reserved until its GPU thread has really returned.
            loop.call_soon_threadsafe(setattr, j, "done", True)

    async def cancel(self, rid):
        j = self.jobs.get(rid)
        if j is None:
            return
        else:
            pass
        async with j.lock:
            j.cancelled.set()
            await asyncio.shield(j.future)
            j.done = True
            self.jobs.pop(rid, None)
            while not j.events.empty():
                j.events.get_nowait()
            j.events.put_nowait({"type": "cancelled", "speech_id": rid})

    async def close_stream(self, rid):
        task = asyncio.create_task(self.cancel(rid))
        self.cleanup_tasks.add(task)
        task.add_done_callback(self.cleanup_tasks.discard)
        await asyncio.shield(task)

    async def stop(self):
        await asyncio.gather(*(self.close_stream(rid) for rid in list(self.jobs)))
        for adapter in self.batch_adapters.values():
            await asyncio.to_thread(adapter.stop)
        self.executor.shutdown(wait=True)
