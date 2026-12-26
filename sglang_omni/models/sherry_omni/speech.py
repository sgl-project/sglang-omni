# SPDX-License-Identifier: Apache-2.0
"""SherryOmni 1.0 conditioning for the native Talker and Code2Wav schedulers."""

import json
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from queue import Queue

import numpy as np
import torch
from num2words import num2words
from safetensors import safe_open
from transformers import AutoTokenizer

from sglang_omni.models.qwen3_omni.components.code2wav_scheduler import (
    create_code2wav_scheduler,
)
from sglang_omni.models.qwen3_omni.payload_types import NO_SPEECH
from sglang_omni.models.qwen3_omni.request_builders import (
    build_sglang_talker_request,
    project_talker_to_code2wav,
)
from sglang_omni.models.qwen3_omni.talker_model_runner import QwenTalkerModelRunner
from sglang_omni.models.sherry_omni.decision import Decision
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

NUMERAL_PREFIXES = {"es": "El número es ", "en": "The number is "}


def pcm16(data):
    samples = np.frombuffer(data["audio_waveform"], dtype=np.float32)
    if data["sample_rate"] != 24000 or not np.isfinite(samples).all():
        raise ValueError("Invalid SherryOmni audio output")
    else:
        return np.rint(samples * 32768).clip(-32768, 32767).astype("<i2").tobytes()


def spoken_numeral(text: str, audio_config: Mapping[str, object]) -> str | None:
    """Render an opted-in standalone integer without editing the reply."""
    locale = audio_config.get("language")
    if (
        audio_config.get("verbalize_numbers") is not True
        or not isinstance(locale, str)
        or not re.fullmatch(r"0|[1-9][0-9]{0,2}", text)
    ):
        return None
    else:
        pass
    language = locale.lower().partition("-")[0]
    prefix = NUMERAL_PREFIXES.get(language)
    if prefix is None:
        return None
    else:
        return f"{prefix}{num2words(int(text), lang=language)}."


def speech_tokens(prompt: str, decision: Decision, encode, max_prefill: int):
    answer = decision.speech_ids(encode)
    if not answer:
        return None
    else:
        pass
    question = prompt.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
    head = encode("<|im_start|>user\n")
    tail = encode("<|im_end|>\n")
    budget = max_prefill - len(head) - len(tail) - 9
    if budget < 0:
        raise ValueError("Insufficient space for SherryOmni speech controls")
    else:
        context = [] if "<|" in question else encode(question)
    return head + context[max(0, len(context) - budget) :] + tail, answer


def project_speech(rows, user_length, controls, codec):
    """Align the first answer token with codec BOS and queue the rest for decode."""
    bos, eos, pad = controls.split(1)
    start = user_length + 3
    prefix = torch.cat((pad.expand(4, -1), bos, rows[start : start + 1]))
    return torch.cat((rows[:start], prefix + codec)), torch.cat(
        (rows[start + 1 :], eos)
    )


class SpeechScheduler(OmniScheduler):
    def complete_without_generation(self, payload, session_unit):
        if "speech_tokens" not in payload.data and (
            payload.data.get("tool_calls") or not payload.data.get("text")
        ):
            return StagePayload(payload.request_id, payload.request, {NO_SPEECH: True})
        else:
            return None


class SherrySpeech(SGLangGenerationEngineBuilder[SGLangARRequestData]):
    model_name = "SherryOmni 1.0 Talker"
    model_arch_override = "Qwen3OmniTalker"
    context_length = 4096

    def __init__(self, model_path):
        root = Path(model_path).resolve()
        config = json.loads((root / "config.json").read_text())
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "speech_tokenizer", local_files_only=True
        )
        self.view = tempfile.TemporaryDirectory(prefix="sherry-speech-")
        self.path = Path(self.view.name)
        speech = {
            key: value
            for key, value in config.items()
            if key.endswith("_token_id")
            or key in ("talker_config", "code2wav_config", "dtype")
        }
        # SGLang computes KV row widths from the root text config before
        # applying the Talker architecture override. Use the actual codec head size.
        head_dim = config["talker_config"]["text_config"]["head_dim"]
        width = config["talker_config"]["thinker_hidden_size"]
        speech.update(
            thinker_config={
                "text_config": {
                    "hidden_size": width,
                    "num_attention_heads": width // head_dim,
                    "head_dim": head_dim,
                }
            },
            model_type="qwen3_omni_moe",
            architectures=["Qwen3OmniMoeForConditionalGeneration"],
        )
        (self.path / "config.json").write_text(json.dumps(speech))
        shard = "speech.safetensors"
        (self.path / shard).symlink_to(root / shard)
        with safe_open(root / shard, framework="pt") as f:
            weights = {key: shard for key in f.keys()}
            self.embedding = f.get_tensor("speech_embedding.weight")
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weights})
        )
        for file in (root / "speech_tokenizer").iterdir():
            if file.name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "merges.txt",
                "vocab.json",
            ):
                (self.path / file.name).symlink_to(file)
            else:
                pass

    def vocoder(self, gpu_id=0):
        return create_code2wav_scheduler(
            str(self.path),
            gpu_id=gpu_id,
            dtype="bfloat16",
            stream_chunk_size=5,
            left_context_size=25,
            talker_in_process=True,
        )

    def resolve_checkpoint(self, model_path):
        return str(self.path)

    def generation_defaults(self, *, dtype):
        return dict(
            max_running_requests=2,
            disable_cuda_graph=True,
            enable_torch_compile=False,
            disable_overlap_schedule=True,
            disable_radix_cache=True,
            chunked_prefill_size=0,
            sampling_backend="pytorch",
            dtype=dtype,
            trust_remote_code=False,
        )

    def infra_kwargs(self):
        return {"weight_prefix": "talker."}

    def make_model_runner(self, model_worker, output_proc):
        model_worker.model_runner.model.sampler = model_worker.model_runner.sampler
        return QwenTalkerModelRunner(
            model_worker,
            output_proc,
            Queue(),
            code2wav_in_process=True,
            codec_coalesce_frames=5,
        )

    def post_scheduler_setup(self, scheduler, model_runner):
        model_runner.outbox = scheduler.outbox

    def make_scheduler(self, *, model_worker, extra_scheduler_kwargs, **kwargs):
        return SpeechScheduler(
            tp_worker=model_worker, **kwargs, **extra_scheduler_kwargs
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def submit(self, scheduler, payload, prompt, decision):
        tokens = speech_tokens(
            prompt, decision, self.encode, self.context_length - 2048
        )
        if tokens is None:
            return False
        else:
            turn = StagePayload(
                payload.request_id, payload.request, {"speech_tokens": tokens}
            )
            scheduler.inbox.put(
                IncomingMessage(payload.request_id, "new_request", turn)
            )
            return True

    @staticmethod
    def relay(event, vocoder, chunk_id):
        rid = event.request_id
        if event.type == "stream":
            item = StreamItem(chunk_id, event.data, "talker", event.metadata)
            vocoder.inbox.put(IncomingMessage(rid, "stream_chunk", item))
        elif event.type == "result":
            payload = project_talker_to_code2wav(event.data)
            vocoder.inbox.put(IncomingMessage(rid, "new_request", payload))
            vocoder.inbox.put(IncomingMessage(rid, "stream_done"))
        elif event.type == "error":
            vocoder.abort(rid)
            raise RuntimeError(event.data)
        else:
            pass

    def make_adapters(self, model):
        config = self.config
        talker = config["talker_config"]
        vocab = talker["text_config"]["vocab_size"]
        stop = talker["codec_eos_token_id"]
        assistant = self.encode("<|im_start|>assistant\n")
        controls = [
            config["tts_bos_token_id"],
            config["tts_eos_token_id"],
            config["tts_pad_token_id"],
        ]

        @torch.no_grad()
        def build(payload):
            audio_config = payload.request.metadata.get("audio_config") or {}
            numeral_phrase = None
            if "speech_tokens" in payload.data:
                user, answer = payload.data["speech_tokens"]
            else:
                visible_text = payload.data["text"]
                numeral_phrase = spoken_numeral(visible_text, audio_config)
                user, answer = speech_tokens(
                    payload.data["prompt"],
                    Decision("", numeral_phrase or visible_text),
                    self.encode,
                    self.context_length - 2048,
                )
            # At 12.5 frames/s a single label otherwise has a 164-second
            # decode allowance. Bound generation before streaming, not after.
            params = payload.request.params
            frame_limit = params.get(
                "talker_max_new_tokens",
                48 if numeral_phrase else min(2048, 24 + 8 * len(answer)),
            )
            if not isinstance(frame_limit, int) or not 1 <= frame_limit <= 2048:
                raise ValueError("talker_max_new_tokens must be in [1, 2048]")
            else:
                pass
            voice = params.get("voice", audio_config.get("voice", "dave")).lower()
            # note (JoseCarlosGarcia95): Short labels and numeral phrases use the tested repetition penalty.
            repetition_penalty = params.get(
                "talker_repetition_penalty",
                1.15 if numeral_phrase or len(answer) <= 2 else 1.05,
            )
            speaker = talker["speaker_id"][voice]
            special = [
                talker["codec_nothink_id"],
                talker["codec_think_bos_id"],
                talker["codec_think_eos_id"],
                speaker,
                talker["codec_pad_id"],
                talker["codec_bos_id"],
            ]
            ids = user + assistant + answer + controls
            features = self.embedding[ids].to(
                device=model.model.codec_embedding.weight.device,
                dtype=model.activation_dtype,
            )
            projected = model.text_projection(features)
            codec = model.model.codec_embedding(
                torch.tensor(special, device=features.device)
            )
            prompt, trailing = project_speech(
                projected[:-3], len(user), projected[-3:], codec
            )
            data = build_sglang_talker_request(
                thinker_hidden_states=torch.empty(0),
                tokenizer=None,
                codec_vocab_size=vocab,
                temperature=0.9,
                repetition_penalty=repetition_penalty,
                max_new_tokens=frame_limit,
                request_id=payload.request_id,
                codec_bos_id=talker["codec_bos_id"],
                codec_eos_id=stop,
                suppress_tokens=[i for i in range(vocab - 1024, vocab) if i != stop],
                talker_input_embeds=prompt,
                talker_input_ids=user + [controls[2]] * 9,
                input_embeds_are_projected=True,
                pending_text_queue=trailing,
                tts_pad_embed=projected[-1],
                thinker_chunks_done=True,
            )
            data.stage_payload = payload
            return data

        def finish(data: SGLangARRequestData) -> StagePayload:
            payload = data.stage_payload
            if data.output_ids == [stop]:
                return StagePayload(
                    payload.request_id, payload.request, {NO_SPEECH: True}
                )
            else:
                return payload

        return build, finish
