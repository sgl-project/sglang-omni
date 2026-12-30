"""Talker speech streams: each stream synthesizes on its own thread and the streams share the batched decode stages."""

import asyncio
import base64
import concurrent.futures
import gc
import queue
import threading
import uuid
from dataclasses import dataclass, field

import numpy as np
import torch
from tokenizers import Tokenizer

from sglang_omni.models.llada3_live.duplex_live.mapped_tts import MappedTTS
from sglang_omni.models.llada3_live.duplex_live.mtp_runtime import (
    OnlineInput,
    SpeechCancelled,
)
from sglang_omni.models.llada3_live.duplex_live.mtp_sglang import attach_sglang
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
        device="cuda",
        slots=2,
        batch_wait_ms=1.0,
        speaker="llada_female",
        pin_first_frames=4,
        reindex_stride=48,
    ):
        self.model_package = str(model_package)
        self.device = device
        self.batch_adapters = {}
        self.batch_wait_ms = batch_wait_ms
        self.pin_first_frames = pin_first_frames
        self.reindex_stride = reindex_stride
        self.reference = infer_reindex
        self.jobs = {}
        self.speaker = speaker
        self.mapper = MappedTTS(MTPIngress, router_package)
        self.slots = slots
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.slots, thread_name_prefix="mtp"
        )
        self.runtime = None
        self.text_tokenizer = None

    def initialize(self):
        torch.set_num_threads(1)
        config = self.reference.ReindexConfig(
            pin_first_frames=self.pin_first_frames, reindex_stride=self.reindex_stride
        )
        self.runtime = self.reference.LLaDA3LiveTalker(
            self.model_package, config=config, backend="sglang", device=self.device
        )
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
        torch.cuda.empty_cache()

    async def start(self):
        try:
            await asyncio.get_running_loop().run_in_executor(
                self.executor, self.initialize
            )
        except BaseException:
            # note (Junnan Li): The batching threads start before the warm-up that can fail.
            await self.stop()
            raise
        # Move the initial full heap scan off the audio path. Session objects
        # remain subject to normal GC.
        gc.collect()
        gc.freeze()

    async def create(self, language="chinese", attributes=None):
        instruct = select_instruct(attributes)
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
        try:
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
                        emit(
                            {
                                "type": "audio",
                                "pcm_f32_base64": base64.b64encode(
                                    pcm.tobytes()
                                ).decode(),
                            }
                        )
                if not j.input_done or not metrics.get("eos") or not j.samples:
                    raise RuntimeError(f"MTP incomplete output: {metrics}")
                else:
                    pass
                emit({"type": "done"})
            except SpeechCancelled:
                raise
            except Exception as error:
                # note (Junnan Li): A stop that arrives while the error waits for room in the queue ends this thread as any other stop does.
                emit({"type": "error", "reason": str(error)})
        except SpeechCancelled:
            pass
        finally:
            loop.call_soon_threadsafe(self.jobs.pop, j.id, None)

    async def cancel(self, rid):
        """Stop a stream and wait for its thread; its queued audio is dropped. A stream that already ended is left as it is."""
        j = self.jobs.get(rid)
        if j is None:
            return
        else:
            pass
        async with j.lock:
            j.cancelled.set()
            await asyncio.shield(j.future)
            while not j.events.empty():
                j.events.get_nowait()
            j.events.put_nowait({"type": "cancelled"})

    async def stop(self):
        await asyncio.gather(*(self.cancel(rid) for rid in list(self.jobs)))
        for adapter in self.batch_adapters.values():
            await asyncio.to_thread(adapter.stop)
        self.executor.shutdown(wait=True)
