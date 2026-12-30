# SPDX-License-Identifier: Apache-2.0
"""Talker conditioning and incremental text input."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypedDict

import torch
from torch import nn
from transformers import PreTrainedTokenizerFast

from sglang_omni.models.llada3_live.talker.checkpoint import (
    MAX_CACHE_FRAMES,
    MAX_PREFIX_TOKENS,
    MAX_TEXT_TOKENS,
    STAGES,
    TALKER_LAYERS,
    TEMPORAL_LAYERS,
    Checkpoint,
    signature,
)
from sglang_omni.models.llada3_live.talker.mtp_batch import BatchStage, GraphStage
from sglang_omni.models.llada3_live.talker.mtp_sglang import srt_classes
from sglang_omni.models.llada3_live.talker.token_stream import (
    ordinary_tokenizer,
    speech_tokens,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache

TTS_PAD_TOKEN_ID = 151671


def insert_tts_pad(
    ids: torch.Tensor, preceding_tokens: int = 0, pad_after: int = 4
) -> torch.Tensor:
    if pad_after <= 0:
        return ids
    else:
        pass
    offset = pad_after - preceding_tokens
    if not 0 < offset <= ids.shape[1]:
        return ids
    else:
        pass
    pad = ids.new_full((ids.shape[0], 1), TTS_PAD_TOKEN_ID)
    return torch.cat((ids[:, :offset], pad, ids[:, offset:]), dim=1)


class TorchStage:
    def __init__(self, name: str, module: nn.Module, freq: torch.Tensor) -> None:
        self.freq = freq
        self.position_key = {
            "talker": "position_ids",
            "mtp_prefix": "prefix_positions",
            "acoustic": "positions",
        }.get(name)
        self.inputs, self.outputs = signature(name)
        self.module = module
        self.batched: BatchStage | None = None

    @torch.inference_mode()
    def run(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.position_key:
            position = values[self.position_key].float()
            if self.position_key == "position_ids":
                angle = position * self.freq
                angle = torch.cat((angle, angle), -1)
            else:
                angle = position[..., None] * self.freq
            values = dict(values, rope_cos=angle.cos(), rope_sin=angle.sin())
        else:
            pass
        if self.batched is not None:
            return self.batched.run(
                values, pin=values[self.batched.past_key].shape[2] < 64
            )
        else:
            return self.execute(values)

    def execute(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result = self.module(*(values[key] for key in self.inputs))
        if isinstance(result, torch.Tensor):
            result = (result,)
        else:
            pass
        return dict(zip(self.outputs, result, strict=True))


class PrefixState(TypedDict):
    talker: list[torch.Tensor]
    mtp: list[torch.Tensor]
    prefix_len: int


class MTPRuntime:
    """Prepare shared stages, cache speaker prefixes and stream text embeddings."""

    def __init__(self, root: Path, device: torch.device, capacity: int) -> None:
        raw = Checkpoint(root)
        self.vocab_size = raw.mtp["vocab_size"]
        self.eos_id = raw.talker["codec_eos_token_id"]
        self.logits_topk = 50
        self.pad_after: int
        self.head_count = raw.talker["num_key_value_heads"]
        self.head_dim = raw.talker["head_dim"]
        self.backbone_dim = raw.mtp["backbone_dim"]

        self.device = torch.device(device)
        self.stages: dict[str, TorchStage] = {}
        freq = 1.0 / (
            1e6
            ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        )
        shared = {}
        for name in STAGES:
            module = raw.graph(name, shared, classes=srt_classes(self.device))
            if name == "text_embedding":
                conditioning, self.segment = raw.conditioning(module)
                self.conditioning = {
                    k: v.to(self.device) for k, v in conditioning.items()
                }
            else:
                pass
            self.stages[name] = TorchStage(name, module.to(self.device), freq)
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(raw.tokenizer / "tokenizer.json")
        )
        self.speech_tokenizer = ordinary_tokenizer(raw.tokenizer / "tokenizer.json")
        self.prefix_cache = StageOutputCache(
            max_size=32, name="llada_live_talker_prefix"
        )

        self.workers: list[BatchStage] = []
        for name in ("talker", "acoustic"):
            stage = self.stages[name]
            stage.batched = BatchStage(
                name, GraphStage(stage), min(4, capacity), 1.0, capacity
            )
            self.workers.append(stage.batched)

    def close(self) -> None:
        for worker in self.workers:
            worker.stop()

    def talker(
        self,
        embeds: torch.Tensor,
        logical_position: int,
        cache: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        seq = embeds.shape[1]
        past = cache[0].shape[2]
        if past + seq > MAX_CACHE_FRAMES + MAX_PREFIX_TOKENS + 1:
            raise ValueError(f"Talker cache {past}+{seq} exceeds cache capacity")
        else:
            pass
        positions = torch.arange(
            logical_position,
            logical_position + seq,
            device=self.device,
            dtype=torch.long,
        )
        positions = positions.reshape(1, 1, seq, 1).expand(1, 3, seq, 1).contiguous()
        mask = torch.zeros(1, 1, seq, past + seq, device=self.device)
        mask[:, :, :, 0] = -1e4
        values = dict(input_embeds=embeds, position_ids=positions, attention_bias=mask)
        for i, (k, v) in enumerate(zip(cache[::2], cache[1::2])):
            values[f"talker_past_{i}_k"] = k
            values[f"talker_past_{i}_v"] = v
        out = self.stages["talker"].run(values)
        new_cache = [
            out[f"talker_present_{i}_{s}"]
            for i in range(TALKER_LAYERS)
            for s in ("k", "v")
        ]
        return out["hidden"], out["logits0"], new_cache

    def normalize_lang(self, language: str) -> str:
        normalized = (language or "auto").strip().lower()
        if normalized in ("zh", "chinese"):
            return "chinese"
        else:
            pass
        if normalized in ("en", "english"):
            return "english"
        else:
            pass
        return "auto"

    def prefix(self, speaker: str, language: str, instruct: str) -> PrefixState:
        spk = speaker.strip().lower()
        lang = self.normalize_lang(language)
        ins = (instruct or "").strip()
        key = repr((spk, lang, ins))
        cached = self.prefix_cache.get(key)
        if cached is not None:
            return cached
        else:
            pass
        header_key = f"header_{spk}_{lang}"
        if header_key not in self.conditioning:
            raise ValueError(f"Missing conditioning header: {header_key}")
        else:
            pass
        header = self.conditioning[header_key]
        if ins:
            ins_ids = self.tokenizer(
                f"<|im_start|>user\n{ins}<|im_end|>\n",
                return_tensors="pt",
                padding=False,
            )["input_ids"]
            ins_ids = ins_ids.to(device=self.device, dtype=torch.long)
            ins_emb = (
                self.stages["text_embedding"]
                .run({"text_ids": ins_ids})["text_values"]
                .clone()
            )
            header = torch.cat((ins_emb, header), dim=1)
        else:
            pass
        if header.shape[1] > MAX_PREFIX_TOKENS:
            raise ValueError(
                f"Prefix length {header.shape[1]} exceeds max_prefix_tokens={MAX_PREFIX_TOKENS}"
            )
        else:
            pass
        cache = [
            torch.zeros(1, self.head_count, 1, self.head_dim, device=self.device)
            for _ in range(2 * TALKER_LAYERS)
        ]
        hidden, _, cache = self.talker(header, 0, cache)
        positions = torch.arange(
            header.shape[1], device=self.device, dtype=torch.long
        ).reshape(1, -1)
        pref = self.stages["mtp_prefix"].run(
            dict(prefix_hidden=hidden, prefix_positions=positions)
        )
        state = PrefixState(
            talker=[v.clone() for v in cache],
            mtp=[
                pref[f"mtp_present_{i}_{s}"].clone()
                for i in range(TEMPORAL_LAYERS)
                for s in ("k", "v")
            ],
            prefix_len=header.shape[1],
        )
        self.prefix_cache.put(key, state)
        return state

    def prewarm(
        self,
        speaker: str = "llada_female",
        language: str = "Chinese",
        instruct: str = "",
    ) -> None:
        self.prefix(speaker, language, instruct)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        else:
            pass

    def fragment_text_values(self, text_units: Iterable[str]) -> Iterator[torch.Tensor]:
        count = 0
        for tokens in speech_tokens(self.speech_tokenizer, text_units):
            ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
            ids = insert_tts_pad(ids, count, self.pad_after)
            count += ids.size(1)
            if count > MAX_TEXT_TOKENS:
                raise ValueError("Speech segment exceeds Talker text capacity")
            else:
                values = (
                    self.stages["text_embedding"]
                    .run({"text_ids": ids})["text_values"]
                    .clone()
                )
                yield from values.split(1, dim=1)
