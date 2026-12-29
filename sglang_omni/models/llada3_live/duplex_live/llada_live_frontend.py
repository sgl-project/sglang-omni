"""LLaDA-Live audio sessions on the native SGLang-Omni AR scheduler.

Speech uses configurable text decoding and reports protocol violations. Delegation text
follows the spoken response in tagged blocks and is queued for the backend
without a separate tool decoder or function-call JSON generation.
"""

import hashlib
import json
import os
import time
from array import array
from pathlib import Path

import numpy as np
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.hf_transformers import get_tokenizer

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
    session_prefill_rows,
)

from .llada_live_stream import LLaDA3LiveAudio, LLaDA3LivePromptMixin, LLaDA3LiveResultAdapter, thinker_config
from .thinker_api import ATTRIBUTES, DelegationStream
from .speech_decode import SpeechDecoding


class LLaDA3LiveAdapter(LLaDA3LiveResultAdapter, ARSessionAdapter):
    def __init__(self, engine):
        super().__init__(engine)

    def open(self, identity, request):
        engine, sid = self.engine, identity.id
        ids, prompt = engine.prepare_system_prompt(
            request.params.get("instructions"), for_call=True
        )
        engine.session_systems[sid] = (ids, prompt)
        engine.delegation_streams[sid] = DelegationStream(
            engine.delegation_open, engine.delegation_close
        )
        engine.first.add(sid)
        engine.audio.open_context(sid)
        # Preserve the original prefill block boundaries for KDA numerics.
        count = ((len(ids) - 1) // engine.prefill_chunk_size) * engine.prefill_chunk_size
        if count:
            engine.primed[sid] = count + 1
            return TimedChunk("text", 0, 0, -1, {})
        return None

    def close(self, identity):
        engine, sid = self.engine, identity.id
        engine.speech_decode.histories.pop(sid, None)
        engine.spoken.pop(sid, None)
        engine.first.discard(sid)
        engine.primed.pop(sid, None)
        engine.session_systems.pop(sid, None)
        engine.delegation_streams.pop(sid, None)
        engine.audio.close_context(sid)

    def finish_input(self, identity, payload):
        # The end of the caller's audio carries no chunk for the model.
        return payload

    def build(self, identity, chunk, payload):
        engine, sid = self.engine, identity.id
        if chunk.modality == "text":
            ids, _ = engine.session_systems[sid]
            count = engine.primed[sid] - 1
            payload.data = {
                "ids": ids[:count],
                "spans": [],
                "mode": "system_prefill",
                "force_token": ids[count],
                "owner": sid,
            }
        else:
            payload.data = self.audio_unit(sid, chunk)
        return self.build_request(payload)

    def audio_unit(self, sid, chunk):
        engine = self.engine
        started = time.perf_counter()
        wave = np.frombuffer(chunk.payload, dtype="<i2").astype(np.float32) / 32768
        if wave.shape != (6400,):
            raise ValueError("Expected exactly 6400 PCM16 samples at 16 kHz")
        if engine.audio_graphs is None:
            encoded, timing = engine.audio.encode(wave, sid=sid)
        else:
            context = engine.audio.contexts[sid]
            encoded, finite, timing = engine.audio_graphs.encode([context], [wave])
            if not finite[0]:
                raise RuntimeError("Nonfinite audio embedding")
            engine.audio.context_audit[sid] = context.audit.pop()
            encoded = encoded[0]
        system, _ = engine.session_systems[sid]
        first = sid in engine.first
        head = (
            system[engine.primed[sid] :]
            if first and sid in engine.primed
            else (system if first else engine.suffix)
        )
        ids = head + engine.chunk
        start = len(head) + engine.chunk.index(
            engine.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        )
        # Distinct keys prevent audio KV reuse across unrelated sessions/chunks.
        digest = hashlib.sha256(f"{sid}:{chunk.seq}".encode() + wave.tobytes()).digest()
        for i in range(5):
            ids[start + i] = (
                engine.vocab
                + 1
                + int.from_bytes(digest[i * 4 : i * 4 + 4], "little")
                % (2**31 - engine.vocab - 2)
            )
        return {
            "ids": ids,
            "spans": [EmbeddingSpan(start=start, end=start + 5, input_embeds=encoded)],
            "chunk_ms": 400,
            "owner": sid,
            "seq": chunk.seq,
            "audio_context": dict(engine.audio.context_audit[sid]),
            "audio_timing": timing,
            "started": started,
        }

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
        if "result" not in data.model_inputs:
            payload = self.finish(data.stage_payload, data)
            meta = data.model_inputs["meta"]
            if meta.get("mode") != "system_prefill":
                self.engine.first.discard(identity.id)
                payload.data["audio_context"] = meta["audio_context"]
                payload.data["timing_ms"].update(
                    meta["audio_timing"],
                    total=(time.perf_counter() - meta["started"]) * 1000,
                )
                payload.data["spoken_text"] = self.spoken_text(identity.id, payload.data)
            data.model_inputs["result"] = payload
        return data.model_inputs["result"]

    def spoken_text(self, sid, result):
        """The text this chunk adds to the reply, held back while a character's bytes are incomplete."""
        spoken = self.engine.spoken
        delta = ""
        if result["state"] in {"response", "backchannel"} and result["text_token_ids"]:
            tokens, emitted = spoken.setdefault(sid, ([], ""))
            tokens.extend(result["text_token_ids"])
            text = self.engine.tokenizer.decode(tokens, skip_special_tokens=False)
            stable = text.rstrip("\ufffd")
            delta = stable[len(emitted) :]
            spoken[sid] = (tokens, stable)
        if (
            result["state"] == "listen"
            or result["turn_eos"]
            or result["delegation_started"]
        ):
            spoken.pop(sid, None)
        return delta

    def flush(self, identity, data):
        meta = data.model_inputs["meta"]
        if meta.get("mode") == "system_prefill":
            return ()
        result = self.result(identity, data).data
        seq = meta["seq"]
        return (
            TimedChunk(
                "text",
                seq * 400,
                400,
                seq,
                {
                    "state": result["state"],
                    "text": result["spoken_text"],
                    "attributes": result["attributes"],
                    "turn_eos": result["turn_eos"],
                    "delegation_started": result["delegation_started"],
                    "delegations": [d["content"] for d in result["delegations"]],
                },
            ),
        )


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


class LLaDA3LiveEngine(LLaDA3LivePromptMixin):
    """Thinker state shared by the session adapter and the model runner."""

    def __init__(self, model, device):
        self.device = device
        self.model = Path(model)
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
        self.first = set()
        self.primed = {}
        self.session_systems = {}
        self.spoken = {}
        self.adapter = LLaDA3LiveAdapter(self)
        self.audio = LLaDA3LiveAudio(self.device, self.model)
        self.audio.encode(np.zeros(6400, np.float32))
        self.audio_graphs = None
        if self.audio.mode == "cnn_left8":
            from .left8_graphs import Left8Graphs

            if os.environ.get("DUPLEX_LLADA_LIVE_EAGER") != "1":
                self.audio_graphs = Left8Graphs(self.audio, 1)
                self.audio_batch_counts = self.audio_graphs.counts
        self.configure_prompts(thinker_config(self.model)["duplex"])

    def bind(self, vocab, prefill_chunk_size):
        self.vocab = vocab
        self.speech_decode = SpeechDecoding(self)
        self.prefill_chunk_size = prefill_chunk_size
