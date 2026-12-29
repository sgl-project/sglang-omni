"""LLaDA-Live audio sessions on the native SGLang-Omni AR scheduler.

Speech uses configurable text decoding and reports protocol violations. Delegation text
follows the spoken response in tagged blocks and is queued for the backend
without a separate tool decoder or function-call JSON generation.
"""

import concurrent.futures
import hashlib
import json
import os
import queue
import threading
import time
import uuid
from array import array
from pathlib import Path

import numpy as np
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.bootstrap import create_sglang_infrastructure
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend import (
    SGLangOutputProcessor,
    build_sglang_server_args,
)
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
    session_prefill_rows,
)

from .llada_live_stream import LLaDA3LiveAudio, LLaDA3LivePromptMixin, LLaDA3LiveResultAdapter, thinker_config
from .llada_live_model import register_llada_live_backbone
from .thinker_api import ATTRIBUTES, DelegationStream
from .speech_decode import SpeechDecoding


class LLaDA3LiveAdapter(LLaDA3LiveResultAdapter, ARSessionAdapter):
    def __init__(self, engine):
        super().__init__(engine)

    def open(self, identity, request):
        # Session state belongs to the scheduler and the per-call frontend.
        pass

    def close(self, identity):
        pass

    def build(self, identity, chunk, payload):
        return self.build_request(payload)

    def build_request(self, payload):
        meta = payload.data
        cap = 1 if meta.get("mode") == "system_prefill" else self.engine.decode_cap
        sampling = (
            {"temperature": 0}
            if meta.get("mode") == "system_prefill"
            else self.engine.speech_decode.sampling
        )
        sp = SamplingParams(
            **sampling,
            max_new_tokens=cap,
            stop_token_ids=[self.engine.ids["im_end"]],
            ignore_eos=False,
        )
        sp.normalize(self.engine.tokenizer)
        sp.verify(self.engine.vocab)
        req = Req(
            payload.request_id,
            "",
            array("q", meta["ids"]),
            sp,
            stream=False,
            eos_token_ids={self.engine.ids["im_end"]},
            vocab_size=self.engine.vocab,
            priority=100 if meta.get("mode") == "system_prefill" else 0,
        )
        req.tokenizer = self.engine.tokenizer
        data = SGLangARRequestData(
            req=req,
            input_ids=torch.tensor(meta["ids"]),
            unit_embedding_spans=meta["spans"],
            stage_payload=payload,
            max_new_tokens=cap,
            enforce_request_limits=True,
        )
        data.model_inputs = {"meta": meta, "built_at": time.perf_counter()}
        return data

    def result(self, identity, data):
        return self.finish(data.stage_payload, data)


class LLaDA3LiveRunner(ModelRunner):
    def __init__(self, worker, processor, engine):
        super().__init__(worker, processor)
        self.engine = engine

    def before_prefill(self, forward_batch, schedule_batch, requests):
        rows = []
        for i, request in enumerate(schedule_batch.reqs):
            data = request.omni_data
            if "prefill_start" not in data.model_inputs:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                data.model_inputs["prefill_start"] = event
            prefix_tokens = forward_batch.extend_prefix_lens_cpu[i]
            extend_tokens = schedule_batch.extend_lens[i]
            data.model_inputs["prefill_window_end"] = prefix_tokens + extend_tokens
            rows.append(
                session_prefill_rows(
                    data,
                    lambda ids: self.model.get_input_embeddings()(
                        ids.clamp(0, self.engine.vocab - 1)
                    ),
                    forward_batch.input_ids.device,
                    prefix_len=prefix_tokens,
                    extend_len=extend_tokens,
                )
            )
        attach_omni_prefill_inputs(forward_batch, OmniPrefillInputs(torch.cat(rows)))

    def record_step(self, result, requests, phase):
        execution = "graph" if result.can_run_cuda_graph else "eager"
        self.engine.graph_counts[f"{phase}_{execution}"] += 1
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        for request in requests:
            request.data.model_inputs["end_event"] = event
            if phase == "prefill" and not request.data.req.output_ids:
                request.data.model_inputs["prefill_end"] = event

    def post_prefill(self, result, forward_batch, schedule_batch, requests):
        self.record_step(result, requests, "prefill")

    def post_decode(self, result, forward_batch, schedule_batch, requests):
        self.record_step(result, requests, "decode")

    def process_sampling_logits(self, logits, requests):
        logits.next_token_logits[:, self.engine.assigned_vocab :] = -torch.inf
        for i, sr in enumerate(requests):
            data, req = sr.data, sr.data.req
            if self.engine.capture_logits:
                self.engine.logit_trace.append(
                    logits.next_token_logits[i].detach().float().cpu()
                )
            meta = data.model_inputs["meta"]
            row = logits.next_token_logits[i]
            if meta.get("mode") == "system_prefill":
                row.fill_(-torch.inf)
                row[meta["force_token"]] = 0
                continue
            sid = meta["owner"]
            self.engine.speech_decode.process(
                row, sid, req.output_ids, self.engine.delegation_streams[sid].depth > 0
            )


class LLaDA3LiveFrontend(LLaDA3LivePromptMixin):
    def __init__(
        self,
        gpu=0,
        fraction=0.70,
        slots=8,
        kv_tokens=None,
        load_audio=True,
    ):
        torch.set_num_threads(1)
        torch.cuda.set_device(gpu)
        self.device = f"cuda:{gpu}"
        self.path = os.environ.get(
            "DUPLEX_LLADA_LIVE_NATIVE_MODEL", "/tmp/duplex_llada_live_native"
        )
        self.model = Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"])
        protocol = json.loads((self.model / "duplex_protocol.json").read_text())
        self.ids = protocol["ids"]
        self.names = {
            self.ids[name]: name
            for name in ["silence", "response", "backchannel", "listen"]
        }
        self.tokenizer = get_tokenizer(str(self.model), trust_remote_code=False)
        self.init_protocol(protocol)
        self.special = set(self.tokenizer.all_special_ids)
        self.delegation = os.environ.get("DUPLEX_LLADA_LIVE_DELEGATION") == "1"
        self.delegation_open = self.tokenizer.get_vocab().get("<delegation>")
        self.delegation_close = self.tokenizer.get_vocab().get("</delegation>")
        if self.delegation and (
            self.delegation_open not in self.special
            or self.delegation_close not in self.special
        ):
            raise ValueError(
                "Delegation requires the checkpoint's two special tag tokens"
            )
        self.delegation_streams = {}
        self.attributes = {
            self.tokenizer.convert_tokens_to_ids("<|" + name + "|>"): name
            for name in ATTRIBUTES
        }
        self.assigned_vocab = max(self.tokenizer.get_vocab().values()) + 1
        self.protocol = self.special
        self.capture_logits = False
        self.logit_trace = []
        self.audio_batch_counts = {}
        self.graph_counts = {
            k: 0
            for k in ["prefill_graph", "prefill_eager", "decode_graph", "decode_eager"]
        }
        self.futures = {}
        self.lock = threading.Lock()
        self.opened = set()
        self.seq = {}
        self.first = set()
        self.primed = {}
        self.session_systems = {}
        self.adapter = LLaDA3LiveAdapter(self)
        self.audio = (
            LLaDA3LiveAudio(self.device, self.model) if load_audio else None
        )
        if self.audio is not None:
            self.audio.encode(np.zeros(6400, np.float32))
        self.audio_graphs = None
        if self.audio is not None and self.audio.mode == "cnn_left8":
            from .left8_graphs import Left8Graphs

            limit = int(os.environ.get("DUPLEX_CNN_BATCH_SIZE", "8"))
            wait_ms = float(os.environ.get("DUPLEX_CNN_BATCH_WAIT_MS", "4"))
            if not 0 <= limit <= 8 or not 0 <= wait_ms <= 20:
                raise ValueError("Expected CNN batch size 0..8 and wait 0..20 ms")
            if limit and os.environ.get("DUPLEX_LLADA_LIVE_EAGER") != "1":
                self.audio_graphs = Left8Graphs(self.audio, min(slots, limit))
                self.audio_pending = queue.Queue()
                self.audio_wait = wait_ms / 1000
                self.audio_batch_counts = self.audio_graphs.counts
        args = build_sglang_server_args(
            self.path,
            32768,
            # Omni retains one request slot for a session that already owns KV.
            # Public admission remains `slots`; provide its internal reserve.
            max_running_requests=slots + 1,
            max_total_tokens=kv_tokens
            or int(os.environ.get("DUPLEX_LLADA_LIVE_KV_TOKENS", "262144")),
            mem_fraction_static=fraction,
            dtype="bfloat16",
            disable_overlap_schedule=True,
            enable_streaming_session=True,
            disable_radix_cache=True,
            chunked_prefill_size=512 if load_audio else 4096,
            max_prefill_tokens=1024 if load_audio else 4096,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=True,
            disable_priority_preemption=True,
            prefill_decode_interval=2 if load_audio else 0,
            attention_backend="triton",
            moe_runner_backend="triton",
            enable_torch_compile=False,
            disable_cuda_graph=os.environ.get("DUPLEX_LLADA_LIVE_EAGER") == "1",
            cuda_graph_bs=[1, 2, 4, 8],
        )
        register_llada_live_backbone()
        worker, cache, reqpool, kvpool, modelcfg = create_sglang_infrastructure(
            args,
            gpu,
            model_arch_override="BailingMoeV3ForCausalLM",
            weight_prefix="thinker.language_model.",
            nccl_port=int(os.environ.get("DUPLEX_LLADA_LIVE_NCCL_PORT", "29671")),
            enable_prefill_input_embeds=True,
            total_gpu_memory_fraction=fraction,
        )
        self.vocab = modelcfg.vocab_size
        self.speech_decode = SpeechDecoding(self)
        self.prefill_chunk_size = args.chunked_prefill_size
        self.kv_capacity = kvpool.available_size()
        self.runner = LLaDA3LiveRunner(worker, SGLangOutputProcessor(), self)
        self.scheduler = OmniScheduler(
            tp_worker=worker,
            tree_cache=cache,
            req_to_token_pool=reqpool,
            token_to_kv_pool_allocator=kvpool,
            server_args=args,
            model_config=modelcfg,
            model_runner=self.runner,
            request_builder=self.adapter.build_request,
            result_adapter=lambda d: self.adapter.finish(d.stage_payload, d),
            session_adapter=self.adapter,
            enable_async_decode=False,
        )
        self.adapter.outbox = self.scheduler.outbox
        self.scheduler_thread = threading.Thread(
            target=self.scheduler.start, daemon=True
        )
        self.scheduler_thread.start()
        threading.Thread(target=self.dispatch, daemon=True).start()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        self.configure_prompts(thinker_config(self.model)["duplex"])
        self.system, default_prompt = self.prepare_system_prompt(None)
        self.info = {
            "backend": "sglang-omni",
            "frontend_model": os.environ.get(
                "DUPLEX_LLADA_LIVE_MODEL_NAME", "LLaDA3.0-Live Thinker (Omni AR)"
            ),
            "checkpoint": self.model.name,
            "model": str(self.model),
            "system_prompt_file": self.prompt_file,
            "thinker": "native BailingMoeV3 + KDA + FusedMoE / OmniScheduler",
            "context_tokens": 32768,
            "max_sessions": slots,
            "kv_pool_tokens": self.kv_capacity,
            "chunk_ms": [400],
            "tts_token_transport": "llada_live_ids",
            "automatic_delegation": self.delegation,
            "delegation_format": "<delegation>plain text</delegation>",
            "tool_generation": "none; tagged task text from the interaction stream",
            "supports_paralanguage": True,
            "inference_policy": (
                "sample speech only; greedy protocol and delegation"
                if self.speech_decode.active
                else "greedy decoding; report protocol violations"
            ),
            "speech_decoding": self.speech_decode.stats,
            "audio_layer_graphs": bool(
                self.audio_graphs
                or (self.audio and self.audio.mode == "raw_waveform_left8")
            ),
            "audio_context_mode": self.audio.mode if self.audio else None,
            "audio_left_context_chunks": (
                8
                if self.audio and self.audio.mode in {"raw_waveform_left8", "cnn_left8"}
                else 0
            ),
            "audio_cnn_cache": bool(self.audio and self.audio.mode == "cnn_left8"),
            "audio_transformer_kv_cache": False,
            "audio_emitted_tokens_per_chunk": 5,
            "supports_custom_system_prompt": True,
            "system_prompt_presets": self.prompt_presets,
            "system_prefill": "per-session native KV + KDA, completed before ready",
            "default_system_prompt": default_prompt,
        }
        # Prefill also specializes kernels by batch shape. Exercise concurrent
        # session shapes before admitting live calls, alongside decode graphs.
        warm_batches = range(1, slots + 1) if load_audio else (1,)
        for count in warm_batches:
            identities = [f"__llada_live_warmup_{i}__" for i in range(count)]
            for identity in identities:
                self.open(identity, prefill_timeout_seconds=300)
            try:
                if not load_audio:
                    # Warm the full text-only prefill bucket used by validation.
                    sid = identities[0]
                    seed = self.session_systems[sid][0]
                    size = args.chunked_prefill_size
                    self.operation(
                        sid,
                        "append",
                        dict(
                            ids=(seed * ((size + len(seed) - 1) // len(seed)))[:size],
                            spans=[],
                            mode="system_prefill",
                            force_token=self.ids["im_end"],
                            owner=sid,
                        ),
                    ).result(300)
                for _ in range(5 if load_audio else 0):
                    pending = [
                        self.step_async(identity, np.zeros(6400, np.float32), "")
                        for identity in identities
                    ]
                    for future in pending:
                        future.result()
            finally:
                for identity in identities:
                    self.close(identity)

    def dispatch(self):
        while True:
            try:
                msg = self.scheduler.outbox.get(timeout=0.5)
            except queue.Empty:
                if self.scheduler_thread.is_alive():
                    continue
                with self.lock:
                    pending = list(self.futures.values())
                    self.futures.clear()
                for f in pending:
                    f.set_exception(RuntimeError("native SGLang scheduler terminated"))
                return
            if msg.type in {"result", "error"}:
                with self.lock:
                    f = self.futures.pop(msg.request_id, None)
                if f:
                    if msg.type == "error":
                        f.set_exception(RuntimeError(str(msg.data)))
                    else:
                        f.set_result(
                            msg.data.data
                            if isinstance(msg.data, StagePayload)
                            else msg.data
                        )

    def submit(self, payload):
        f = concurrent.futures.Future()
        with self.lock:
            self.futures[payload.request_id] = f
        self.scheduler.inbox.put(
            IncomingMessage(payload.request_id, "new_request", payload)
        )
        return f

    def operation(self, sid, op, data=None):
        identity = SessionIdentity(sid)
        chunk = None
        if op == "append":
            seq = self.seq.get(sid, 0)
            if data.get("mode") == "system_prefill":
                chunk = TimedChunk("text", 0, 0, -1, {})
            else:
                self.seq[sid] = seq + 1
                ms = data.get("chunk_ms", 400)
                chunk = TimedChunk("audio", seq * ms, ms, seq, {})
        elif op == "open":
            self.seq[sid] = 0
        elif op == "close":
            self.seq.pop(sid, None)
        operation = SessionOperation(
            operation=op,
            session_identity=identity,
            stages=("thinker",),
            chunk=chunk,
            should_preempt=False,
        )
        rid = uuid.uuid4().hex
        req = OmniRequest(inputs={}, metadata={"omni_session": operation.to_dict()})
        return self.submit(StagePayload(rid, req, data))

    def open(
        self, sid, system_prompt=None, prefill=True, *, prefill_timeout_seconds=30
    ):
        ids, prompt = self.prepare_system_prompt(system_prompt, for_call=True)
        self.session_systems[sid] = (ids, prompt)
        self.delegation_streams[sid] = DelegationStream(
            self.delegation_open, self.delegation_close
        )
        self.first.add(sid)
        try:
            self.operation(sid, "open").result(prefill_timeout_seconds)
            self.opened.add(sid)
            if self.audio is not None:
                self.audio.open_context(sid)
            started = time.perf_counter()
            # Preserve the original prefill block boundaries for KDA numerics.
            count = (
                (len(ids) - 1) // self.prefill_chunk_size
            ) * self.prefill_chunk_size
            if self.audio is None:
                count = len(ids) - 1
            if prefill and count:
                cached = self.operation(
                    sid,
                    "append",
                    {
                        "ids": ids[:count],
                        "spans": [],
                        "mode": "system_prefill",
                        "force_token": ids[count],
                        "owner": sid,
                    },
                ).result(prefill_timeout_seconds)
                if cached["cache_tokens"] != count + 1:
                    raise RuntimeError("System prefill token count mismatch")
                self.primed[sid] = count + 1
            return {
                "system_prompt": prompt,
                "system_prefill_ms": (time.perf_counter() - started) * 1000,
                "system_prefill_tokens": count if prefill else 0,
            }
        except Exception:
            if sid in self.opened:
                self.close(sid)
            self.first.discard(sid)
            self.session_systems.pop(sid, None)
            self.delegation_streams.pop(sid, None)
            raise

    def close(self, sid):
        self.speech_decode.histories.pop(sid, None)
        self.first.discard(sid)
        self.primed.pop(sid, None)
        try:
            if sid in self.opened:
                self.operation(sid, "close").result(30)
                self.opened.remove(sid)
        finally:
            self.session_systems.pop(sid, None)
            self.delegation_streams.pop(sid, None)
            if self.audio is not None:
                self.audio.close_context(sid)

    def health(self):
        result = self.info | {
            "scheduler_alive": self.scheduler_thread.is_alive(),
            "sessions": len(self.opened),
            "audio_batch_counts": dict(self.audio_batch_counts),
            "audio_graph_count": (
                len(self.audio_graphs.graphs) if self.audio_graphs else 0
            ),
            "audio_batch_wait_ms": self.audio_wait * 1000 if self.audio_graphs else 0,
            "graph_execution_counts": dict(self.graph_counts),
            "kv_available_tokens": self.scheduler.token_to_kv_pool_allocator.available_size(),
            "kv_cached_tokens": self.scheduler.tree_cache.evictable_size(),
        }
        return result

    def stop(self):
        self.scheduler.stop()

    def step_async(self, sid, audio, prefix, ms=400):
        if ms != 400:
            raise ValueError("This LLaDA-Live checkpoint requires 400ms chunks")
        if prefix and not self.delegation:
            raise ValueError(
                "This LLaDA-Live profile has no backend-event injection protocol"
            )
        future = concurrent.futures.Future()
        wave = np.asarray(audio, dtype=np.float32).copy()
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected exactly 6400 finite float32 samples")
        if self.audio_graphs is None:
            self.executor.submit(self._enqueue, sid, wave, prefix, future)
        else:
            self.audio_pending.put((sid, wave, prefix, future, time.perf_counter()))
            self.executor.submit(self._drain_audio)
        return future

    def _drain_audio(self):
        # The single executor owns all graph inputs and history updates. One
        # drain can consume jobs from subsequent queued drain invocations.
        try:
            first = self.audio_pending.get_nowait()
        except queue.Empty:
            return
        pending = [first]
        deadline = first[-1] + self.audio_wait
        while len(pending) < self.audio_graphs.limit:
            try:
                pending.append(
                    self.audio_pending.get(
                        timeout=max(0, deadline - time.perf_counter())
                    )
                )
            except queue.Empty:
                break
        groups = {}
        for job in pending:
            sid, _, _, future, _ = job
            if not future.set_running_or_notify_cancel():
                continue
            ctx = self.audio.contexts.get(sid)
            if ctx is None:
                future.set_exception(RuntimeError("Audio session closed"))
                continue
            # Harness.loop submits at most one in-flight chunk per session.
            groups.setdefault(min(8, ctx.seen), []).append((ctx, job))

        for rows in groups.values():
            try:
                started = time.perf_counter()
                encoded, finite, timing = self.audio_graphs.encode(
                    [ctx for ctx, _ in rows], [job[1] for _, job in rows]
                )
            except Exception as exc:
                for _, job in rows:
                    job[3].set_exception(exc)
                continue
            for i, (ctx, (sid, wave, prefix, future, arrival)) in enumerate(rows):
                try:
                    if self.audio.contexts.get(sid) is not ctx or not finite[i]:
                        raise RuntimeError(
                            "Closed session or nonfinite audio embedding"
                        )
                    self.audio.context_audit[sid] = ctx.audit.pop()
                    row_timing = dict(timing, audio_wait=(started - arrival) * 1000)
                    self._append_audio(
                        sid, wave, prefix, future, started, encoded[i], row_timing
                    )
                except Exception as exc:
                    future.set_exception(exc)

    def _enqueue(self, sid, wave, prefix, future):
        try:
            started = time.perf_counter()
            encoded, timing = self.audio.encode(wave, sid=sid)
            self._append_audio(sid, wave, prefix, future, started, encoded, timing)
        except Exception as exc:
            future.set_exception(exc)

    def _append_audio(self, sid, wave, prefix, future, started, encoded, timing):
        audio_context = self.audio.context_audit.get(sid)
        system, prompt = self.session_systems[sid]
        first = sid in self.first
        head = (
            system[self.primed[sid] :]
            if first and sid in self.primed
            else (system if first else self.suffix)
        )
        ids = head + self.chunk
        start = len(head) + self.chunk.index(
            self.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        )
        if prefix:
            end_user = ids.index(self.ids["im_end"], start + 5)
            ids[end_user:end_user] = self.tokenizer.encode(
                "\n" + prefix, add_special_tokens=False
            )
        # Distinct keys prevent audio KV reuse across unrelated sessions/chunks.
        digest = hashlib.sha256(
            f"{sid}:{self.seq[sid]}".encode() + wave.tobytes()
        ).digest()
        for i in range(5):
            ids[start + i] = (
                self.vocab
                + 1
                + int.from_bytes(digest[i * 4 : i * 4 + 4], "little")
                % (2**31 - self.vocab - 2)
            )
        native = self.operation(
            sid,
            "append",
            {
                "ids": ids,
                "spans": [
                    EmbeddingSpan(start=start, end=start + 5, input_embeds=encoded)
                ],
                "chunk_ms": 400,
                "owner": sid,
            },
        )

        def complete(job):
            try:
                result = job.result()
                if audio_context is not None:
                    result["audio_context"] = dict(audio_context)
                self.first.discard(sid)
                result["timing_ms"].update(
                    timing, total=(time.perf_counter() - started) * 1000
                )
                future.set_result(result)
            except Exception as exc:
                future.set_exception(exc)

        native.add_done_callback(complete)
