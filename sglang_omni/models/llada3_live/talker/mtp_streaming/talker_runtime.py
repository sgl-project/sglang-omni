"""Streaming lag=0 text-streaming CustomVoice + Instruct runtime for LLaDA-Live Temporal MTP."""

import time

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

TTS_PAD_TOKEN_ID = 151671


def _insert_tts_pad(
    ids: torch.Tensor, pad_after: int, preceding_tokens: int = 0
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


def sample_codec0_gpu(
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None,
    allow_eos: bool,
    vocab_size: int,
    eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Fast GPU-only codec0 sampling (or greedy when temperature<=0)."""
    x = logits[0, 0].float()
    if repetition_penalty != 1.0 and seen_mask is not None:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask, penalized, x)
    else:
        pass
    # Mask disallowed IDs
    cols = torch.arange(x.shape[-1], device=x.device)
    allowed = cols < vocab_size
    if allow_eos:
        allowed = allowed | (cols == eos_id)
    else:
        pass
    x = x.masked_fill(~allowed, -torch.inf)
    if temperature <= 0.0:
        return x.argmax().reshape(1, 1)
    else:
        pass
    x = x / temperature
    if top_k > 0 and top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k)
        probs = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = probs.cumsum(-1) - probs
            probs = probs.masked_fill(cum > top_p, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        else:
            pass
        pick = torch.multinomial(probs, 1, generator=generator)
        return idx.gather(-1, pick).reshape(1, 1)
    else:
        pass
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).reshape(1, 1)


class StreamingRuntime:
    """Common conditioning, prefix cache and streaming decode for both backends."""

    def _initialize(self, tokenizer_path):
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_path / "tokenizer.json")
        )
        self.prefix_cache = {}
        self.pad_after = 4
        self.carry_trailing_space = False
        self.last_stats = {}
        self.speakers = self.manifest["speakers"]
        self.vocab_size = int(self.manifest["vocab_size"])
        self.eos_id = int(self.manifest["codec_eos_id"])
        self.logits_topk = int(self.manifest.get("logits_topk", 50))
        self.zero_gumbel = torch.zeros(
            (1, 15, self.logits_topk), device=self.device, dtype=torch.float32
        )
        self.one_inv_temp = torch.ones((1, 1), device=self.device, dtype=torch.float32)

    def clear_prefix_cache(self):
        self.prefix_cache.clear()

    def _talker(
        self,
        embeds: torch.Tensor,
        logical_position: int,
        cache: list[torch.Tensor],
        *,
        pin: bool = False,
    ):
        m = self.manifest
        seq = embeds.shape[1]
        past = cache[0].shape[2]
        if past + seq > m["max_past"] + m["max_prefix_tokens"] + 1:
            raise ValueError(f"Talker cache {past}+{seq} exceeds the cache limit")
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
        out = self.stages["talker"].run(values, pin=pin)
        new_cache = [
            out[f"talker_present_{i}_{s}"]
            for i in range(m["talker_layers"])
            for s in ("k", "v")
        ]
        return out["hidden"], out["logits0"], new_cache

    def _normalize_lang(self, language: str) -> str:
        lang = (language or "auto").strip().lower()
        if lang in ("zh", "chinese"):
            return "chinese"
        else:
            pass
        if lang in ("en", "english"):
            return "english"
        else:
            pass
        return "auto"

    def _prefix(self, speaker: str, language: str, instruct: str, use_cache: bool):
        spk = speaker.strip().lower()
        lang = self._normalize_lang(language)
        ins = (instruct or "").strip()
        key = (spk, lang, ins)
        if use_cache and key in self.prefix_cache:
            return self.prefix_cache[key], True
        else:
            pass
        m = self.manifest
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
        if header.shape[1] > m["max_prefix_tokens"]:
            raise ValueError(
                f"Prefix length {header.shape[1]} exceeds max_prefix_tokens={m['max_prefix_tokens']}"
            )
        else:
            pass
        cache = [
            torch.zeros(
                1, m["talker_kv_heads"], 1, m["talker_head_dim"], device=self.device
            )
            for _ in range(2 * m["talker_layers"])
        ]
        hidden, _, cache = self._talker(header, 0, cache, pin=True)
        positions = torch.arange(
            header.shape[1], device=self.device, dtype=torch.long
        ).reshape(1, -1)
        pref = self.stages["mtp_prefix"].run(
            dict(prefix_hidden=hidden, prefix_positions=positions), pin=True
        )
        state = dict(
            talker=[v.clone() for v in cache],
            mtp=[
                pref[f"mtp_present_{i}_{s}"].clone()
                for i in range(m["mtp_layers"])
                for s in ("k", "v")
            ],
            prefix_len=header.shape[1],
        )
        if use_cache:
            self.prefix_cache[key] = state
        else:
            pass
        return state, False

    @torch.inference_mode()
    def prewarm(
        self,
        speaker: str = "llada_female",
        language: str = "Chinese",
        instruct: str = "",
    ):
        self._prefix(speaker, language, instruct, use_cache=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        else:
            pass

    def encode_text(self, text: str) -> torch.Tensor:
        text = text.replace("#3", "，").replace("#4", "。")
        if not text.strip():
            raise ValueError("Text is empty")
        else:
            pass
        raw = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tokenizer(raw, return_tensors="pt", padding=False)["input_ids"][
            :, 3:-5
        ]
        ids = _insert_tts_pad(ids, self.pad_after)
        if ids.shape[1] < 1 or ids.shape[1] > self.manifest["max_text_tokens"]:
            raise ValueError(
                f"Text token count {ids.shape[1]} outside [1, {self.manifest['max_text_tokens']}]"
            )
        else:
            pass
        return ids.to(device=self.device, dtype=torch.long)

    def stream(self, text: str, speaker: str = "llada_female", **kwargs):
        """Stream a complete text input."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text is empty")
        else:
            pass
        yield from self.stream_units([text], speaker, **kwargs)

    def _fragment_text_values(self, text_units, stats):
        """Tokenize each received fragment; never read ahead into future text.

        Fragment boundaries are tokenizer boundaries. Spaces are preserved,
        but BPE token IDs can differ from tokenizing the complete utterance.
        When carry_trailing_space is set, trailing ASCII spaces on a fragment
        are carried to the start of the next fragment (zero-latency) so BPE
        leading-space tokens (e.g. " is") match whole-sentence training.
        Insert one TTS pad after the fourth text token across all fragments.
        Only text EOS after iterator exhaustion terminates the utterance.
        """
        carry_space = self.carry_trailing_space
        pending_space = ""
        for unit in text_units:
            if not isinstance(unit, str) or not unit:
                raise ValueError("Text fragments must be non-empty strings")
            else:
                pass
            stats["input_fragments"] += 1
            unit = unit.replace("#3", "，").replace("#4", "。")
            if carry_space:
                unit = pending_space + unit
                pending_space = ""
                stripped = unit.rstrip(" ")
                if len(stripped) < len(unit):
                    pending_space = unit[len(stripped) :]
                    unit = stripped
                else:
                    pass
                if not unit:
                    continue
                else:
                    pass
            else:
                pass
            raw = f"<|im_start|>assistant\n{unit}<|im_end|>\n<|im_start|>assistant\n"
            ids = self.tokenizer(raw, return_tensors="pt", padding=False)["input_ids"][
                :, 3:-5
            ]
            ids = _insert_tts_pad(ids, self.pad_after, stats["text_tokens"])
            count = int(ids.shape[1])
            stats["text_tokens"] += count
            if stats["text_tokens"] > self.manifest["max_text_tokens"]:
                raise ValueError(
                    f"Text token count {stats['text_tokens']} exceeds max_text_tokens={self.manifest['max_text_tokens']}"
                )
            else:
                pass
            if not count:
                continue
            else:
                pass
            ids = ids.to(device=self.device, dtype=torch.long)
            values = (
                self.stages["text_embedding"]
                .run({"text_ids": ids})["text_values"]
                .clone()
            )
            for index in range(count):
                yield values[:, index : index + 1]

    @torch.inference_mode()
    def stream_units(
        self,
        text_units,
        speaker: str = "llada_female",
        *,
        instruct: str = "",
        language: str = "Chinese",
        use_prefix_cache: bool = True,
        max_frames: int = 1400,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.15,
        seed: int | None = 43,
        sample_sub_codebooks: bool = True,
    ):
        start = time.perf_counter()
        m = self.manifest
        input_stats = dict(text_tokens=0, input_fragments=0)
        text_values = iter(self._fragment_text_values(text_units, input_stats))
        try:
            first_text_value = next(text_values)
        except StopIteration:
            raise ValueError("Text stream is empty") from None
        prefix, hit = self._prefix(speaker, language, instruct, use_prefix_cache)
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        prefix_len = prefix["prefix_len"]
        max_allowed = m["max_past"] - prefix_len
        eff_max_frames = min(int(max_frames), max_allowed)
        if eff_max_frames < 2:
            raise ValueError(
                f"Prefix {prefix_len} leaves no room in max_past={m['max_past']}"
            )
        else:
            pass

        cstate = {
            n: torch.zeros(shape, device=self.device)
            for n, shape in m["c2w_state_shapes"]
        }
        detail = torch.zeros(1, 1, m["mtp_config"]["backbone_dim"], device=self.device)
        feedback = self.conditioning["codec_bos"]
        pad = self.conditioning["pad"]
        eos = self.conditioning["eos"]

        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
        else:
            pass

        seen_mask = None
        if repetition_penalty != 1.0:
            seen_mask = torch.zeros(3072, device=self.device, dtype=torch.bool)
        else:
            pass

        inv_temp = (
            torch.full(
                (1, 1), 1.0 / temperature, device=self.device, dtype=torch.float32
            )
            if (temperature > 0.0 and sample_sub_codebooks)
            else self.one_inv_temp
        )

        self.last_stats = dict(
            prefix_cache_hit=hit,
            text_tokens=input_stats["text_tokens"],
            input_fragments=input_stats["input_fragments"],
            text_tokens_consumed=0,
            input_complete=False,
            first_pcm_input_fragments=None,
            prefix_tokens=int(prefix_len),
            first_text_tokens_consumed=1,
            frames=0,
            precision=self.precision,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            status="running",
            prefill_ms=None,
            first_pcm_ms=None,
            four_frame_pcm_ms=None,
            total_ms=None,
            rtf=None,
        )

        input_complete = False
        for frame in range(eff_max_frames):
            if frame == 0:
                text_add = first_text_value
                self.last_stats["text_tokens_consumed"] += 1
            elif not input_complete:
                try:
                    text_add = next(text_values)
                    self.last_stats["text_tokens_consumed"] += 1
                except StopIteration:
                    input_complete = True
                    text_add = eos
            else:
                text_add = pad
            self.last_stats.update(input_stats, input_complete=input_complete)

            hidden, logits, tnew = self._talker(
                feedback + text_add, prefix_len + frame, tcache, pin=frame < 4
            )
            if frame == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                else:
                    pass
                self.last_stats["prefill_ms"] = (time.perf_counter() - start) * 1000.0
            else:
                pass

            allow_eos = (frame >= 2) and input_complete
            codec0 = sample_codec0_gpu(
                logits,
                seen_mask if frame > 0 else None,
                allow_eos=allow_eos,
                vocab_size=self.vocab_size,
                eos_id=self.eos_id,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generator=gen,
            )
            selected = int(codec0.item())
            if selected == self.eos_id:
                self.last_stats["status"] = "eos"
                break
            else:
                pass
            if seen_mask is not None:
                seen_mask[selected] = True
            else:
                pass

            if temperature > 0.0 and sample_sub_codebooks:
                u = torch.empty(
                    (1, 15, self.logits_topk), device=self.device, dtype=torch.float32
                ).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                sub_gumbel = -torch.log(-torch.log(u))
            else:
                sub_gumbel = self.zero_gumbel

            length = prefix_len + frame
            positions = torch.arange(
                length, device=self.device, dtype=torch.long
            ).reshape(1, -1)
            bias = torch.zeros(1, 1, 1, 72, device=self.device)
            invalid = max(0, 71 - frame)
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
                    [[length]], device=self.device, dtype=torch.long
                ),
                past_positions=positions,
                past_valid=torch.ones_like(positions, dtype=torch.bool),
                cache_position=torch.tensor([[float(frame)]], device=self.device),
                c2w_attention_bias=bias,
            )
            for i, (k, v) in enumerate(zip(mcache[::2], mcache[1::2])):
                values[f"mtp_past_{i}_k"] = k
                values[f"mtp_past_{i}_v"] = v
            for n, v in cstate.items():
                values["c2w_" + n] = v

            out = self.stages["acoustic"].run(values, pin=frame < 4)
            pcm = out["wav"][0].float().cpu().numpy().copy()
            if pcm.shape != (m["samples_per_chunk"],) or not np.isfinite(pcm).all():
                raise RuntimeError(f"Invalid PCM frame shape={pcm.shape}")
            else:
                pass
            elapsed = (time.perf_counter() - start) * 1000.0
            if frame == 0:
                self.last_stats["first_pcm_ms"] = elapsed
                self.last_stats["first_pcm_input_fragments"] = input_stats[
                    "input_fragments"
                ]
            else:
                pass
            if frame == 3:
                self.last_stats["four_frame_pcm_ms"] = elapsed
            else:
                pass

            tcache = tnew
            mcache = [
                out[f"mtp_present_{i}_{s}"]
                for i in range(m["mtp_layers"])
                for s in ("k", "v")
            ]
            cstate = {n: out["c2w_new_" + n] for n in cstate}
            feedback = out["feedback"]
            detail = out["next_detail"]
            self.last_stats["frames"] = frame + 1
            yield dict(
                pcm=pcm,
                frame_index=frame,
                elapsed_ms=elapsed,
                sample_rate=m["sample_rate"],
            )
        else:
            self.last_stats["status"] = "frame_limit"

        self.last_stats["total_ms"] = (time.perf_counter() - start) * 1000.0
        self.last_stats["rtf"] = self.last_stats["total_ms"] / max(
            1.0, self.last_stats["frames"] * 80.0
        )
