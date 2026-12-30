"""LLaDA3.0-Live audio sessions on the native AR scheduler: each 400 ms chunk is one unit whose reply is a state, at most five text tokens and tagged delegations."""

import hashlib
import json
import logging
from array import array
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.llada3_live.config import CONTEXT_LENGTH, UNIT_SAMPLES
from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import (
    ATTRIBUTES,
    AUDIO_TOKENS_PER_CHUNK,
    MAX_DUPLEX_TOKENS,
    DelegationStream,
    DuplexProtocol,
)
from sglang_omni.models.llada3_live.duplex_live.left8_graphs import Left8Graphs
from sglang_omni.models.llada3_live.duplex_live.left_context_encoder import (
    LeftContextEncoder,
)
from sglang_omni.models.llada3_live.duplex_live.llada_live_stream import LLaDA3LiveAudio
from sglang_omni.models.llada3_live.duplex_live.speech_decode import SpeechDecoding
from sglang_omni.models.llada3_live.duplex_live.system_prompt import session_prompt
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
    session_prefill_rows,
)
from sglang_omni.scheduling.types import SchedulerRequest

logger = logging.getLogger(__name__)

PCM16_SCALE = 32768
SYSTEM_PREFILL = "system_prefill"
# note (Junnan Li): Low values run first, so a call that is still loading a long prompt never delays the chunks of the calls in progress.
SYSTEM_PREFILL_PRIORITY = 100
AUDIO_CHUNK_PRIORITY = 0


class LLaDA3LiveAdapter(ARSessionAdapter):
    def __init__(self, engine: "LLaDA3LiveEngine") -> None:
        self.engine = engine

    def open(
        self, identity: SessionIdentity, request: OmniRequest
    ) -> TimedChunk | None:
        engine, sid = self.engine, identity.id
        ids = engine.prepare_system_prompt(request.params.get("instructions"))
        engine.session_systems[sid] = ids
        engine.delegation_streams[sid] = DelegationStream(
            engine.delegation_open, engine.delegation_close
        )
        engine.first.add(sid)
        engine.audio.open_context(sid)
        # Preserve the original prefill block boundaries for KDA numerics.
        count = (
            (len(ids) - 1) // engine.prefill_chunk_size
        ) * engine.prefill_chunk_size
        if count:
            engine.primed[sid] = count + 1
            return TimedChunk("text", 0, 0, -1, {})
        else:
            return None

    def close(self, identity: SessionIdentity) -> None:
        engine, sid = self.engine, identity.id
        engine.speech_decode.histories.pop(sid, None)
        engine.spoken.pop(sid, None)
        engine.first.discard(sid)
        engine.primed.pop(sid, None)
        engine.session_systems.pop(sid, None)
        engine.delegation_streams.pop(sid, None)
        engine.audio.close_context(sid)

    def finish_input(
        self, identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        # The end of the caller's audio carries no chunk for the model.
        return payload

    def build(
        self, identity: SessionIdentity, chunk: TimedChunk, payload: StagePayload
    ) -> SGLangARRequestData:
        engine, sid = self.engine, identity.id
        if chunk.modality == "text":
            ids = engine.session_systems[sid]
            count = engine.primed[sid] - 1
            meta = {
                "ids": ids[:count],
                "spans": [],
                "mode": SYSTEM_PREFILL,
                "force_token": ids[count],
                "owner": sid,
            }
            max_new_tokens = 1
            sampling = {"temperature": 0}
            priority = SYSTEM_PREFILL_PRIORITY
        else:
            meta = self.audio_unit(sid, chunk)
            max_new_tokens = MAX_DUPLEX_TOKENS
            sampling = engine.speech_decode.sampling
            priority = AUDIO_CHUNK_PRIORITY
        sampling_params = SamplingParams(
            **sampling,
            max_new_tokens=max_new_tokens,
            stop_token_ids=[engine.ids["im_end"]],
            ignore_eos=False,
        )
        sampling_params.normalize(engine.tokenizer)
        sampling_params.verify(engine.vocab)
        request = Req(
            payload.request_id,
            "",
            array("q", meta["ids"]),
            sampling_params,
            stream=False,
            eos_token_ids={engine.ids["im_end"]},
            vocab_size=engine.vocab,
            priority=priority,
        )
        request.tokenizer = engine.tokenizer
        data = SGLangARRequestData(
            req=request,
            input_ids=torch.tensor(meta["ids"]),
            unit_embedding_spans=meta["spans"],
            stage_payload=payload,
            max_new_tokens=max_new_tokens,
            enforce_request_limits=True,
        )
        data.model_inputs = {"meta": meta}
        return data

    def audio_unit(self, sid: str, chunk: TimedChunk) -> dict[str, object]:
        engine = self.engine
        wave = (
            np.frombuffer(chunk.payload, dtype="<i2").astype(np.float32) / PCM16_SCALE
        )
        if wave.shape != (UNIT_SAMPLES,):
            raise ValueError(f"Expected exactly {UNIT_SAMPLES} PCM16 samples at 16 kHz")
        else:
            pass
        context = engine.audio.contexts[sid]
        if engine.audio_graphs is None:
            encoded = engine.audio.encode(context, wave)
            is_finite = bool(torch.isfinite(encoded).all())
        else:
            embeds, finite = engine.audio_graphs.encode([context], [wave])
            encoded, is_finite = embeds[0], finite[0]
        if not is_finite:
            raise RuntimeError("Nonfinite audio embedding")
        else:
            pass
        system = engine.session_systems[sid]
        if sid not in engine.first:
            head = engine.suffix
        elif sid in engine.primed:
            head = system[engine.primed[sid] :]
        else:
            head = system
        ids = head + engine.chunk
        start = len(head) + engine.chunk.index(engine.framing.pad)
        # Distinct keys prevent audio KV reuse across unrelated sessions/chunks.
        digest = hashlib.sha256(f"{sid}:{chunk.seq}".encode() + wave.tobytes()).digest()
        for i in range(AUDIO_TOKENS_PER_CHUNK):
            ids[start + i] = (
                engine.vocab
                + 1
                + int.from_bytes(digest[i * 4 : i * 4 + 4], "little")
                % (2**31 - engine.vocab - 2)
            )
        return {
            "ids": ids,
            "spans": [
                EmbeddingSpan(
                    start=start,
                    end=start + AUDIO_TOKENS_PER_CHUNK,
                    input_embeds=encoded,
                )
            ],
            "owner": sid,
        }

    def plan_history_cut(
        self,
        identity: SessionIdentity,
        request_data: SGLangARRequestData,
        history_length: int,
        history_capacity: int,
    ) -> HistoryCut | None:
        if history_length > history_capacity:
            # note (Junnan Li): Past this point the scheduler would shorten the chunk's token budget, and a reply cut before its closing token reads as a broken frame.
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: the call reached the Thinker's context of {CONTEXT_LENGTH} tokens. Start a new session."
            )
        else:
            return None

    def result(
        self, identity: SessionIdentity, data: SGLangARRequestData
    ) -> StagePayload:
        if "result" not in data.model_inputs:
            data.model_inputs["result"] = self.finish(identity.id, data)
        else:
            pass
        return data.model_inputs["result"]

    def finish(self, sid: str, data: SGLangARRequestData) -> StagePayload:
        engine, payload = self.engine, data.stage_payload
        meta = data.model_inputs["meta"]
        ids = list(data.output_ids)
        if meta.get("mode") == SYSTEM_PREFILL:
            if ids != [meta["force_token"]]:
                raise RuntimeError(
                    "System prefill did not retain the known prefix token"
                )
            else:
                payload.data = {"opened": True}
        elif not ids or ids[-1] != engine.ids["im_end"]:
            raise RuntimeError(
                f"LLaDA3.0-Live missing im_end within generation budget: {ids}"
            )
        else:
            parsed = engine.delegation_streams[sid].parse(
                ids,
                engine.ids,
                engine.special,
                engine.attributes,
                engine.tokenizer.decode,
            )
            if parsed["protocol_errors"]:
                logger.warning(
                    f"LLaDA3.0-Live session {sid} chunk broke the duplex protocol: {parsed['protocol_errors']}"
                )
            else:
                pass
            parsed["delegations"] = [
                {"id": f"{payload.request_id}:{index}", "content": goal}
                for index, goal in enumerate(parsed["delegations"])
            ]
            engine.speech_decode.finish(
                sid,
                parsed["state"],
                parsed["text_token_ids"],
                parsed["turn_eos"],
                parsed["protocol_errors"],
            )
            engine.first.discard(sid)
            parsed["spoken_text"] = self.spoken_text(sid, parsed)
            payload.data = parsed
        return payload

    def spoken_text(self, sid: str, result: dict[str, object]) -> str:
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
        else:
            pass
        if (
            result["state"] == "listen"
            or result["turn_eos"]
            or result["delegation_started"]
        ):
            spoken.pop(sid, None)
        else:
            pass
        return delta


class LLaDA3LiveRunner(ModelRunner):
    def __init__(
        self,
        worker: ModelWorker,
        processor: SGLangOutputProcessor,
        engine: "LLaDA3LiveEngine",
    ) -> None:
        super().__init__(worker, processor)
        self.engine = engine

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        rows = [
            session_prefill_rows(
                request.omni_data,
                lambda ids: self.model.get_input_embeddings()(
                    ids.clamp(0, self.engine.vocab - 1)
                ),
                forward_batch.input_ids.device,
                prefix_len=forward_batch.extend_prefix_lens_cpu[index],
                extend_len=schedule_batch.extend_lens[index],
            )
            for index, request in enumerate(schedule_batch.reqs)
        ]
        attach_omni_prefill_inputs(forward_batch, OmniPrefillInputs(torch.cat(rows)))

    def process_sampling_logits(
        self, logits: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        logits.next_token_logits[:, self.engine.assigned_vocab :] = -torch.inf
        for index, request in enumerate(requests):
            meta = request.data.model_inputs["meta"]
            row = logits.next_token_logits[index]
            if meta.get("mode") == SYSTEM_PREFILL:
                row.fill_(-torch.inf)
                row[meta["force_token"]] = 0
            else:
                sid = meta["owner"]
                self.engine.speech_decode.process(
                    row,
                    sid,
                    request.data.req.output_ids,
                    self.engine.delegation_streams[sid].depth > 0,
                )


class LLaDA3LiveEngine:
    """Thinker state shared by the session adapter and the model runner."""

    def __init__(
        self,
        model: str,
        device: str,
        *,
        system_prompt_date: date | None,
        vocabulary_size: int,
        prefill_chunk_size: int,
        captures_audio_graphs: bool,
    ) -> None:
        self.device = device
        self.model = Path(model)
        self.vocab = vocabulary_size
        self.prefill_chunk_size = prefill_chunk_size
        # A Beijing time on the configured date, or None for the day each call opens.
        self.system_prompt_time = (
            datetime(
                system_prompt_date.year,
                system_prompt_date.month,
                system_prompt_date.day,
                tzinfo=ZoneInfo("Asia/Shanghai"),
            )
            if system_prompt_date is not None
            else None
        )
        protocol = json.loads((self.model / "duplex_protocol.json").read_text())
        self.ids = protocol["ids"]
        self.tokenizer = get_tokenizer(str(self.model), trust_remote_code=False)
        self.framing = DuplexProtocol(self.tokenizer, protocol)
        self.suffix = self.framing.newline
        self.chunk, _ = self.framing.chunk_ids(first=True)
        self.special = set(self.tokenizer.all_special_ids)
        self.delegation_open = self.tokenizer.get_vocab().get("<delegation>")
        self.delegation_close = self.tokenizer.get_vocab().get("</delegation>")
        self.delegation_streams: dict[str, DelegationStream] = {}
        self.attributes = {
            self.tokenizer.convert_tokens_to_ids("<|" + name + "|>"): name
            for name in ATTRIBUTES
        }
        self.assigned_vocab = max(self.tokenizer.get_vocab().values()) + 1
        self.first: set[str] = set()
        self.primed: dict[str, int] = {}
        self.session_systems: dict[str, list[int]] = {}
        self.spoken: dict[str, tuple[list[int], str]] = {}
        self.adapter = LLaDA3LiveAdapter(self)
        self.audio = LLaDA3LiveAudio(self.device, self.model)
        self.audio.encode(
            LeftContextEncoder(self.audio.context_model),
            np.zeros(UNIT_SAMPLES, np.float32),
        )
        # note (Junnan Li): With CUDA graphs disabled for the stage, the audio encoder runs eagerly as the Thinker does.
        self.audio_graphs = (
            Left8Graphs(self.audio, 1) if captures_audio_graphs else None
        )
        self.default_system_text = json.loads((self.model / "config.json").read_text())[
            "duplex"
        ]["system_prompt"]
        self.speech_decode = SpeechDecoding(self)

    def prepare_system_prompt(self, instructions: str | None) -> list[int]:
        ids = self.framing.system_ids(
            session_prompt(
                instructions, self.default_system_text, self.system_prompt_time
            )
        )
        if len(ids) + len(self.chunk) + MAX_DUPLEX_TOKENS > CONTEXT_LENGTH:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: the instructions take {len(ids)} tokens and leave no room for audio in the Thinker's context of {CONTEXT_LENGTH} tokens"
            )
        else:
            return ids
