# SPDX-License-Identifier: Apache-2.0
"""Talker conditioning and incremental text input."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypedDict

import torch

from sglang_omni.models.llada3_live.talker.checkpoint import (
    MAX_CACHE_FRAMES,
    MAX_PREFIX_TOKENS,
    MAX_TEXT_TOKENS,
    TALKER_LAYERS,
    TALKER_PAST,
    TALKER_PRESENT,
    Checkpoint,
)
from sglang_omni.models.llada3_live.talker.graphs import (
    Prefix,
    TextEmbedding,
    WaveDecoder,
)
from sglang_omni.models.llada3_live.talker.mtp_batch import BatchStage
from sglang_omni.models.llada3_live.talker.mtp_sglang import SRTAcoustic, SRTTalker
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


class PrefixState(TypedDict):
    talker: list[torch.Tensor]
    mtp: list[torch.Tensor]
    prefix_len: int


class MTPRuntime:
    """Prepare shared stages, cache speaker prefixes and stream text embeddings."""

    def __init__(self, root: Path, device: torch.device, capacity: int) -> None:
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("SGLang MTP requires a BF16-capable NVIDIA GPU")
        else:
            raw = Checkpoint(root)
        self.vocab_size = raw.mtp["vocab_size"]
        self.eos_id = raw.talker["codec_eos_token_id"]
        self.logits_topk = 50
        self.pad_after: int
        self.head_count = raw.talker["num_key_value_heads"]
        self.head_dim = raw.talker["head_dim"]
        self.backbone_dim = raw.mtp["backbone_dim"]

        self.device = torch.device(device)
        self.freq = 1.0 / (
            1e6
            ** (torch.arange(0, 128, 2, device=self.device, dtype=torch.float32) / 128)
        )
        self.embedding = TextEmbedding(
            raw.select("model.text_embedding.", "text_projection.")
        ).eval()
        conditioning, self.segment = raw.conditioning(self.embedding)
        self.conditioning = {k: v.to(device) for k, v in conditioning.items()}
        self.embedding.to(device)
        self.prefix_model = (
            Prefix(raw.select("mtp.shared.", "mtp.residual.", "mtp.hidden_projection."))
            .eval()
            .to(device)
        )
        talker = (
            SRTTalker(raw.select("codec_head.", "model.layers.", "model.norm."))
            .eval()
            .to(device)
        )
        acoustic = (
            SRTAcoustic(
                raw.select("mtp.", "feedback.", "model.codec_embedding."),
                WaveDecoder(raw.decoder_weights()),
                raw.feedback,
            )
            .eval()
            .to(device)
        )
        self.tokenizer = raw.tokenizer
        self.speech_tokenizer = ordinary_tokenizer(root / "tokenizer.json")
        self.prefix_cache = StageOutputCache(
            max_size=32, name="llada_live_talker_prefix"
        )
        self.decoder = BatchStage("talker", talker, capacity)
        self.acoustic = BatchStage("acoustic", acoustic, capacity)
        self.workers = (self.decoder, self.acoustic)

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
        angle = positions.view(1, 1, seq, 1).float() * self.freq
        angle = torch.cat((angle, angle), -1)
        mask = torch.zeros(1, 1, seq, past + seq, device=self.device)
        mask[..., 0] = -1e4
        values = dict(
            input_embeds=embeds,
            attention_bias=mask,
            rope_cos=angle.cos(),
            rope_sin=angle.sin(),
        )
        values.update(zip(TALKER_PAST, cache, strict=True))
        out = self.decoder.run(values)
        return out["hidden"], out["logits0"], [out[key] for key in TALKER_PRESENT]

    @torch.inference_mode()
    def prefix(self, speaker: str, language: str, instruct: str) -> PrefixState:
        spk = speaker.strip().lower()
        lang = language.strip().lower()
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
            ids = self.tokenizer.encode(f"<|im_start|>user\n{ins}<|im_end|>\n").ids
            ins_emb = self.embedding(torch.tensor([ids], device=self.device))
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
        angle = positions[..., None].float() * self.freq
        temporal_cache = self.prefix_model(hidden, positions, angle.cos(), angle.sin())
        state = PrefixState(
            talker=cache, mtp=list(temporal_cache), prefix_len=header.shape[1]
        )
        self.prefix_cache.put(key, state)
        return state

    def fragment_text_values(self, text_units: Iterable[str]) -> Iterator[torch.Tensor]:
        count = 0
        for tokens in speech_tokens(self.speech_tokenizer, text_units):
            ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
            ids = insert_tts_pad(ids, count, self.pad_after)
            count += ids.size(1)
            if count > MAX_TEXT_TOKENS:
                raise ValueError("Speech segment exceeds Talker text capacity")
            else:
                yield from self.embedding(ids).split(1, dim=1)
