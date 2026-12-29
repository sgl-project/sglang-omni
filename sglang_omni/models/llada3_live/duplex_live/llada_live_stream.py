"""Shared streaming helpers for the native scheduler and the HTTP client."""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import WhisperFeatureExtractor

from .duplex_protocol import MAX_DUPLEX_TOKENS
from .left_context_encoder import LeftContextEncoder
from .thinker_api import DuplexProtocol, resolve_system_prompt, session_prompt


class LLaDA3LiveResultAdapter:
    def __init__(self, engine):
        self.engine = engine

    def finish(self, payload, data):
        engine = self.engine
        meta = data.model_inputs["meta"]
        ids = list(data.output_ids)
        if meta.get("mode") == "system_prefill":
            if ids != [meta["force_token"]]:
                raise RuntimeError(
                    "System prefill did not retain the known prefix token"
                )
            payload.data = {"cache_tokens": len(data.req.origin_input_ids) + 1}
            return payload
        natural = bool(ids and ids[-1] == engine.ids["im_end"])
        if not natural:
            raise RuntimeError(f"LLaDA-Live missing im_end within generation budget: {ids}")
        owner = meta.get("owner")
        parsed = engine.delegation_streams[owner].parse(
            ids, engine.ids, engine.special, engine.attributes, engine.tokenizer.decode
        )
        goals = parsed["delegations"]
        parsed["delegations"] = [
            dict(id=f"{payload.request_id}:{i}", content=goal)
            for i, goal in enumerate(goals)
        ]
        if engine.speech_decode is not None:
            engine.speech_decode.finish(
                owner,
                parsed["state"],
                parsed["text_token_ids"],
                parsed["turn_eos"],
                parsed["protocol_errors"],
            )
        end = data.model_inputs.get("end_event")
        pre = data.model_inputs.get("prefill_end")
        begin = data.model_inputs.get("prefill_start")
        if end:
            end.synchronize()
        payload.data = {
            **parsed,
            "owner": owner,
            "cache_tokens": len(data.req.origin_input_ids) + len(ids),
            "timing_ms": {
                "prefill": begin.elapsed_time(pre) if begin and pre else 0,
                "decode": pre.elapsed_time(end) if pre and end else 0,
                "scheduled_wall": (time.perf_counter() - data.model_inputs["built_at"])
                * 1000,
            },
        }
        return payload


class LLaDA3LivePromptMixin:
    decode_cap = MAX_DUPLEX_TOKENS

    def init_protocol(self, spec):
        self.framing = DuplexProtocol(self.tokenizer, spec)
        self.suffix = self.framing.newline
        self.chunk, _ = self.framing.chunk_ids(first=True)

    def configure_prompts(self, duplex):
        self.prompt_presets = {
            "delegate": duplex["system_prompt"],
            **duplex.get("additional_system_prompts", {}),
        }
        self.prompt_file = os.getenv("DUPLEX_LLADA_LIVE_SYSTEM_PROMPT")
        self.default_system_text = (
            Path(self.prompt_file).read_text().strip()
            if self.prompt_file else self.prompt_presets["delegate"]
        )

    def prepare_system_prompt(self, value, *, for_call=False):
        resolve = session_prompt if for_call else resolve_system_prompt
        prompt = resolve(value, self.default_system_text)
        ids = self.framing.system_ids(prompt["text"])
        if len(ids) + len(self.chunk) + self.decode_cap > 32768:
            raise ValueError("系统提示词超过模型上下文预算，请缩短后重新开始通话。")
        prompt["prefix_tokens"] = len(ids)
        return ids, prompt


def thinker_config(source):
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "llada3_live":
        raise ValueError("Expected the llada3_live Thinker directory")
    return config


class LLaDA3LiveAudio:
    def __init__(self, device, source):
        source = Path(source)
        from .streaming.audio_config import LLaDA3LiveAudioEncoderConfig
        from .streaming.audio_encoder import (
            LLaDA3LiveAudioEncoder,
            LLaDA3LiveMultiModalProjector,
        )

        audio = thinker_config(source)["thinker_config"]["audio_config"]
        config = LLaDA3LiveAudioEncoderConfig.from_dict(audio)
        config._attn_implementation = "sdpa"
        self.encoder = LLaDA3LiveAudioEncoder(config).to(dtype=torch.bfloat16)
        self.projector = LLaDA3LiveMultiModalProjector(config).to(dtype=torch.bfloat16)
        encoder, projector = {}, {}
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key.startswith("thinker.audio_encoder."):
                    encoder[key.removeprefix("thinker.audio_encoder.")] = weights.get_tensor(key)
                elif key.startswith("thinker.multi_modal_projector."):
                    projector[key.removeprefix("thinker.multi_modal_projector.")] = weights.get_tensor(key)
        self.encoder.load_state_dict(encoder, strict=True)
        self.projector.load_state_dict(projector, strict=True)
        self.encoder.to(device).eval()
        self.projector.to(device).eval()
        self.extractor = WhisperFeatureExtractor.from_pretrained(source)
        self.device = device
        self.mode = os.environ.get("DUPLEX_LLADA_LIVE_AUDIO_MODE", "chunk")
        if self.mode not in {"chunk", "raw_waveform_left8", "cnn_left8"}:
            raise ValueError(f"Unsupported LLaDA-Live audio mode: {self.mode}")
        self.contexts = {}
        self.context_audit = {}
        if self.mode == "raw_waveform_left8":
            from .raw_wave_context_encoder import RawWaveWindowEngine

            self.encoder.requires_grad_(False)
            self.projector.requires_grad_(False)
            for layer in self.encoder.layers:
                layer.self_attn.config._attn_implementation = "sdpa"
            with torch.inference_mode():
                self.raw_engine = RawWaveWindowEngine(self)

        if self.mode == "cnn_left8":
            self.context_model = SimpleNamespace(
                audio_encoder=self.encoder, multi_modal_projector=self.projector
            )

    def open_context(self, sid):
        if self.mode == "cnn_left8":
            if sid in self.contexts:
                raise ValueError(f"Audio context already open: {sid}")
            self.contexts[sid] = LeftContextEncoder(self.context_model, 8)
            self.context_audit[sid] = None
            return
        if self.mode == "raw_waveform_left8":
            from .raw_wave_context_encoder import RawWaveContext

            if sid in self.contexts:
                raise ValueError(f"Audio context already open: {sid}")
            self.contexts[sid] = RawWaveContext(self)

    def close_context(self, sid):
        self.contexts.pop(sid, None)
        self.context_audit.pop(sid, None)

    @torch.inference_mode()
    def encode(self, wave, sid=None):
        if self.mode == "raw_waveform_left8":
            from .raw_wave_context_encoder import RawWaveContext

            context = RawWaveContext(self) if sid is None else self.contexts[sid]
            encoded, timing = context.encode(wave)
            if sid is not None:
                self.context_audit[sid] = context.audit[-1]
            context.audit.clear()
            return encoded, timing
        started = time.perf_counter()
        features = self.extractor(
            wave,
            sampling_rate=16000,
            padding=False,
            truncation=False,
            return_tensors="np",
        ).input_features[0]
        if features.shape != (128, 40):
            raise ValueError(f"LLaDA-Live expects 128x40 mel features, got {features.shape}")
        mel = torch.nn.functional.pad(torch.as_tensor(features).float(), (0, 60))[
            None
        ].to(self.device, torch.bfloat16)
        mask = (torch.arange(100, device=self.device)[None] < 40).long()
        preprocess = (time.perf_counter() - started) * 1000
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        if self.mode == "cnn_left8":
            context = (
                LeftContextEncoder(self.context_model, 8)
                if sid is None
                else self.contexts[sid]
            )
            encoded = context.encode(mel, 40)[0]
            audit = dict(context.audit[-1])
            context.audit.clear()
            if sid is not None:
                self.context_audit[sid] = audit
        else:
            encoded = self.projector(
                self.encoder(
                    input_features=mel, input_features_mask=mask
                ).last_hidden_state
            )
        b.record()
        b.synchronize()
        if encoded.shape != (5, 1536):
            raise ValueError(f"LLaDA-Live audio embedding shape mismatch: {encoded.shape}")
        return encoded, {"prepare": preprocess, "audio_encoder": a.elapsed_time(b)}
