# SPDX-License-Identifier: Apache-2.0
"""Streaming 16-codebook MTP speech synthesis from local weights."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch

from sglang_omni.models.llada3_live.talker.checkpoint import (
    MAX_CACHE_FRAMES,
    TEMPORAL_LAYERS,
    waveform_states,
)
from sglang_omni.models.llada3_live.talker.runtime import MTPRuntime
from sglang_omni.models.llada3_live.talker.streaming import (
    ZhTextSegments,
    compact_kv,
    sample_codec0_with_seg,
)

SEG_TEXT_EOS_ID = 151690
CODEC_SEG_EOS_ID = 2158


@dataclass(frozen=True)
class LanguageProfile:
    canonical_lang: str
    target_chars: int
    max_frames: int


LANG_PROFILES = {
    "chinese": LanguageProfile("chinese", 100, 18000),
    "english": LanguageProfile("english", 320, 22000),
}


@dataclass
class ReindexConfig:
    pad_after: int = 4

    temperature: float = 0.70
    top_k: int = 30
    top_p: float = 0.90
    repetition_penalty: float = 1.05
    sliding_seen: int = 128

    do_reindex: bool = True
    reindex_stride: int = (
        48  # Optional intra-segment high-water mark above anchor + recent.
    )
    anchor_frames: int = 64
    keep_recent_frames: int = 256
    mtp_keep_recent_frames: int = 32

    silence_early_stop_frames: int = 38
    silence_rms_threshold: float = 0.003


class LLaDA3LiveTalker:
    """Stream a separate set of decoder and waveform states for each reply."""

    def __init__(self, runtime: MTPRuntime, config: ReindexConfig) -> None:
        self.runtime = runtime
        self.config = config
        if not (
            0 < config.temperature <= 2
            and 1 <= config.top_k <= 2048
            and 0 < config.top_p <= 1
        ):
            raise ValueError("Invalid temperature, top_k or top_p")
        else:
            pass
        if config.reindex_stride < 0 or config.repetition_penalty <= 0:
            raise ValueError("Invalid reindex stride or repetition penalty")
        else:
            pass
        self.runtime.pad_after = config.pad_after
        segment = runtime.segment
        self.codec_seg_eos_emb = segment.to(self.runtime.device, torch.float32).reshape(
            1, 1, -1
        )
        self.seg_text_eos_emb = (
            self.runtime.stages["text_embedding"]
            .run(
                {
                    "text_ids": torch.tensor(
                        [[SEG_TEXT_EOS_ID]],
                        device=self.runtime.device,
                        dtype=torch.long,
                    )
                }
            )["text_values"]
            .clone()
        )

    def apply_reindex(
        self,
        talker_cache: list[torch.Tensor],
        temporal_cache: list[torch.Tensor],
        prefix_length: int,
        anchor_end: int,
        chunk_start_kv: int,
        cache_length: int,
        config: ReindexConfig,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
        runtime = self.runtime
        recent_start = max(
            anchor_end, max(chunk_start_kv, cache_length - config.keep_recent_frames)
        )
        if recent_start <= anchor_end:
            return talker_cache, temporal_cache, cache_length
        else:
            pass
        sel = torch.cat(
            (
                torch.arange(anchor_end, device=runtime.device),
                torch.arange(recent_start, cache_length, device=runtime.device),
            )
        )
        talker_indices = torch.cat(
            (torch.zeros(1, device=runtime.device, dtype=torch.long), sel + 1)
        )
        talker_cache = compact_kv(talker_cache, talker_indices, anchor_end + 1, "half")
        cache_length = int(sel.shape[0])

        temporal_length = temporal_cache[0].shape[2]
        if temporal_length > prefix_length + config.mtp_keep_recent_frames:
            temporal_indices = torch.cat(
                (
                    torch.arange(prefix_length, device=runtime.device),
                    torch.arange(
                        temporal_length - config.mtp_keep_recent_frames,
                        temporal_length,
                        device=runtime.device,
                    ),
                )
            )
            temporal_cache = compact_kv(
                temporal_cache, temporal_indices, prefix_length, "interleaved"
            )
        else:
            pass
        return talker_cache, temporal_cache, cache_length

    @torch.inference_mode()
    def synthesize_stream(
        self,
        text: Iterable[str],
        *,
        language: str = "chinese",
        speaker: str = "llada_female",
        instruct: str = "",
        seed: int = 43,
    ) -> Iterator[np.ndarray]:
        """Yield 1920-sample float32 PCM frames at 24 kHz."""
        config = self.config
        lang = LANG_PROFILES[language]
        max_frames = lang.max_frames
        chinese_segments = (
            ZhTextSegments(text, target=lang.target_chars)
            if lang.canonical_lang == "chinese"
            else None
        )
        segments = chinese_segments.segments() if chinese_segments else [text]
        runtime = self.runtime

        prefix = runtime.prefix(speaker, lang.canonical_lang, instruct)
        prefix_length = prefix["prefix_len"]
        talker_cache = prefix["talker"]
        temporal_cache = prefix["mtp"]
        waveform_state = {
            n: torch.zeros(shape, device=runtime.device)
            for n, shape in waveform_states()
        }
        detail = torch.zeros(1, 1, runtime.backbone_dim, device=runtime.device)
        feedback = runtime.conditioning["codec_bos"]
        pad = runtime.conditioning["pad"]
        eos = runtime.conditioning["eos"]

        generator = torch.Generator(device=runtime.device)
        generator.manual_seed(int(seed))
        inv_temp = torch.full(
            (1, 1), 1.0 / config.temperature, device=runtime.device, dtype=torch.float32
        )

        cache_length = prefix_length
        anchor_end = prefix_length
        global_frame = 0
        status = "frame_limit"

        for k, segment_text in enumerate(segments):
            is_last = True
            text_values = iter(runtime.fragment_text_values(segment_text))
            text_done = False
            seen_mask = torch.zeros(3072, device=runtime.device, dtype=torch.bool)
            recent_codes = (
                deque(maxlen=config.sliding_seen) if config.sliding_seen > 0 else None
            )
            chunk_start_kv = cache_length
            chunk_max_frames = max_frames - global_frame
            silent_frames = 0
            chunk_done = False

            for frame_index in range(chunk_max_frames):
                if cache_length >= MAX_CACHE_FRAMES - 2:
                    status = "kv_limit"
                    break
                else:
                    pass

                text_add = pad
                if not text_done:
                    text_add = next(text_values, None)
                    if text_add is None:
                        if frame_index == 0:
                            raise ValueError("No text tokens to synthesize")
                        else:
                            pass
                        if chinese_segments:
                            is_last = not chinese_segments.pending
                        else:
                            pass
                        text_add = eos if is_last else self.seg_text_eos_emb
                        text_done = True
                    else:
                        pass
                else:
                    pass

                hidden, logits, next_talker_cache = runtime.talker(
                    feedback + text_add, cache_length, talker_cache
                )
                allow_end = (frame_index >= 2) and text_done and is_last
                allow_segment_end = (frame_index >= 2) and text_done and (not is_last)

                if config.sliding_seen > 0:
                    seen_mask.zero_()
                    if recent_codes:
                        seen_mask[list(recent_codes)] = True
                    else:
                        pass
                else:
                    pass

                codec0 = sample_codec0_with_seg(
                    logits,
                    seen_mask if frame_index > 0 else None,
                    allow_eos=allow_end,
                    allow_seg_eos=allow_segment_end,
                    vocab_size=runtime.vocab_size,
                    eos_id=runtime.eos_id,
                    seg_eos_id=CODEC_SEG_EOS_ID,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                    repetition_penalty=config.repetition_penalty,
                    generator=generator,
                )
                selected = int(codec0.item())

                if selected == runtime.eos_id:
                    status = "eos"
                    chunk_done = True
                    break
                else:
                    pass

                if selected == CODEC_SEG_EOS_ID:
                    chunk_done = True
                    talker_cache = next_talker_cache
                    cache_length += 1
                    if k == 0:
                        anchor_end = min(
                            cache_length, prefix_length + config.anchor_frames
                        )
                    else:
                        pass
                    if config.do_reindex and k >= 1:
                        talker_cache, temporal_cache, cache_length = self.apply_reindex(
                            talker_cache,
                            temporal_cache,
                            prefix_length,
                            anchor_end,
                            chunk_start_kv,
                            cache_length,
                            config,
                        )
                    else:
                        pass
                    feedback = self.codec_seg_eos_emb
                    break
                else:
                    pass

                if config.sliding_seen > 0:
                    recent_codes.append(selected)
                else:
                    seen_mask[selected] = True

                u = torch.empty(
                    (1, 15, runtime.logits_topk),
                    device=runtime.device,
                    dtype=torch.float32,
                ).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
                sub_gumbel = -torch.log(-torch.log(u))
                m_len = temporal_cache[0].shape[2]
                positions = torch.arange(
                    m_len, device=runtime.device, dtype=torch.long
                ).reshape(1, -1)
                bias = torch.zeros(1, 1, 1, 72, device=runtime.device)
                invalid = max(0, 71 - global_frame)
                if invalid:
                    bias[:, :, :, :invalid] = -1e4
                else:
                    pass

                values = dict(
                    hidden=hidden,
                    codec0=codec0,
                    detail=detail,
                    inv_temp=inv_temp,
                    sub_gumbel=sub_gumbel,
                    positions=torch.tensor(
                        [[m_len]], device=runtime.device, dtype=torch.long
                    ),
                    past_positions=positions,
                    past_valid=torch.ones_like(positions, dtype=torch.bool),
                    cache_position=torch.tensor(
                        [[float(global_frame)]], device=runtime.device
                    ),
                    c2w_attention_bias=bias,
                )
                for i, (mk, mv) in enumerate(
                    zip(temporal_cache[::2], temporal_cache[1::2])
                ):
                    values[f"mtp_past_{i}_k"] = mk
                    values[f"mtp_past_{i}_v"] = mv
                for n, v in waveform_state.items():
                    values["c2w_" + n] = v

                out = runtime.stages["acoustic"].run(values)
                frame_pcm = out["wav"][0].float().cpu().numpy().copy()

                talker_cache = next_talker_cache
                temporal_cache = [
                    out[f"mtp_present_{i}_{s}"]
                    for i in range(TEMPORAL_LAYERS)
                    for s in ("k", "v")
                ]
                waveform_state = {n: out["c2w_new_" + n] for n in waveform_state}
                feedback = out["feedback"]
                detail = out["next_detail"]
                cache_length += 1
                global_frame += 1
                del values, mk, mv, out, next_talker_cache
                yield frame_pcm

                if config.do_reindex and config.reindex_stride > 0:
                    anchor = (
                        prefix_length + config.anchor_frames if k == 0 else anchor_end
                    )
                    if (
                        cache_length
                        >= anchor + config.keep_recent_frames + config.reindex_stride
                    ):
                        before = cache_length
                        talker_cache, temporal_cache, cache_length = self.apply_reindex(
                            talker_cache,
                            temporal_cache,
                            prefix_length,
                            anchor,
                            anchor,
                            cache_length,
                            config,
                        )
                        if cache_length < before:
                            chunk_start_kv = max(
                                anchor, chunk_start_kv - (before - cache_length)
                            )
                        else:
                            pass
                    else:
                        pass
                else:
                    pass

                if config.silence_early_stop_frames > 0 and text_done:
                    rms = float(np.sqrt(np.mean(frame_pcm * frame_pcm)))
                    if rms < config.silence_rms_threshold:
                        silent_frames += 1
                        if silent_frames >= config.silence_early_stop_frames:
                            chunk_done = True
                            if is_last:
                                status = "eos"
                            else:
                                if k == 0:
                                    anchor_end = min(
                                        cache_length,
                                        prefix_length + config.anchor_frames,
                                    )
                                else:
                                    pass
                                if config.do_reindex and k >= 1:
                                    talker_cache, temporal_cache, cache_length = (
                                        self.apply_reindex(
                                            talker_cache,
                                            temporal_cache,
                                            prefix_length,
                                            anchor_end,
                                            chunk_start_kv,
                                            cache_length,
                                            config,
                                        )
                                    )
                                else:
                                    pass
                                feedback = self.codec_seg_eos_emb
                            break
                        else:
                            pass
                    else:
                        silent_frames = 0
                else:
                    pass

            if not chunk_done and status not in ("eos", "kv_limit"):
                status = "chunk_frame_limit"
                break
            elif status in ("eos", "kv_limit") or global_frame >= max_frames:
                break
            else:
                pass

        if status != "eos":
            raise ValueError(f"Talker stopped at {status}")
        else:
            pass
