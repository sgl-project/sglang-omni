"""Streaming Talker synthesis for Chinese and English: segmented text with a rolling KV window, one 80 ms frame per step."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sglang_omni.models.llada3_live.talker.external_rope_runtime import (
    patch_external_rope,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.torch_runtime import (
    TorchRuntime,
)
from sglang_omni.models.llada3_live.talker.text_normalization import (
    strip_emoji as _strip_emoji,
)

SEG_TEXT_EOS_ID = (
    151690  # <seg_text_eos>, ends the text of a segment that is not the last
)
CODEC_SEG_EOS_ID = (
    2158  # <codec_seg_eos>, ends the audio of a segment that is not the last
)

CODEC_LANGUAGE_ID_MAP = {
    "chinese": 2055,
    "english": 2050,
}

LANGUAGE_ALIASES = {
    "zh": "chinese",
    "zh-cn": "chinese",
    "zh_cn": "chinese",
    "chinese": "chinese",
    "2055": "chinese",
    2055: "chinese",
    "en": "english",
    "en-us": "english",
    "en_us": "english",
    "english": "english",
    "2050": "english",
    2050: "english",
    "auto": "auto",
}


@dataclass
class LanguageProfile:
    canonical_lang: str
    runtime_lang_arg: str
    codec_language_id: int
    target_chars: int
    max_chars: int
    max_weighted_units: int  # weighted spoken units a segment may hold
    max_frames: int
    chunk_max_frames_min: int
    chunk_max_frames_mult: float


LANG_PROFILES: dict[str, LanguageProfile] = {
    "chinese": LanguageProfile(
        canonical_lang="chinese",
        runtime_lang_arg="Chinese",
        codec_language_id=2055,
        target_chars=100,
        max_chars=292,
        max_weighted_units=140,
        max_frames=18000,
        chunk_max_frames_min=200,
        chunk_max_frames_mult=6.5,
    ),
    "english": LanguageProfile(
        canonical_lang="english",
        runtime_lang_arg="English",
        codec_language_id=2050,
        target_chars=320,
        max_chars=480,
        max_weighted_units=75,
        max_frames=22000,
        chunk_max_frames_min=250,
        chunk_max_frames_mult=14.0,
    ),
}


@dataclass
class ReindexConfig:
    """Streaming synthesis settings: segment alignment, sampling and the KV windows kept across segments."""

    pad_after: int = 4  # one tts_pad after the fourth text token of a segment
    carry_trailing_space: bool = (
        True  # an English fragment's trailing space moves to the next one
    )
    whole_chunk_tok: bool = True  # a segment is tokenized whole

    temperature: float = 0.70
    top_k: int = 30
    top_p: float = 0.90
    repetition_penalty: float = 1.05
    sliding_seen: int = 128  # frames the repetition penalty looks back over

    do_reindex: bool = True
    reindex_stride: int = (
        0  # Optional intra-segment high-water mark above anchor + recent.
    )
    anchor_frames: int = (
        64  # the prefix and these first frames stay as the voice anchor
    )
    keep_recent_frames: int = 256  # recent frames the Talker KV keeps
    mtp_keep_recent_frames: int = 32  # recent frames the MTP KV keeps after its prefix

    silence_early_stop_frames: int = (
        38  # silent frames after the text ends that close the segment; 0 disables
    )
    silence_rms_threshold: float = 0.003
    advance_on_chunk_limit: bool = (
        True  # a segment at its frame limit moves on to the next one
    )

    pin_first_frames: int = 4  # first frames whose shapes get a captured graph

    # Streaming text normalization
    enable_tn: bool = True
    tn_semantic_max_wait_ms: float = 1000.0
    tn_semantic_idle_wait_ms: float = 120.0
    tn_commit_mode: str = "closed_span"
    tn_ambiguity_policy: str = "wait"

    target_chars_override: int | None = None
    max_chars_override: int | None = None
    max_frames_override: int | None = None


_TN_IMPORT_ERROR: Exception | None = None
_SHARED_WETEXT_ZH = None

try:
    import wetext as _wetext
except Exception as _exc:  # pragma: no cover
    _TN_IMPORT_ERROR = _exc
    _wetext = None

try:
    from tn.chinese.normalizer import Normalizer as _WeTextProcessingZh
except Exception as _exc2:  # pragma: no cover
    if _TN_IMPORT_ERROR is None:
        _TN_IMPORT_ERROR = _exc2
    else:
        pass
    _WeTextProcessingZh = None


def get_shared_wetext_zh():
    """Load the shared Chinese text normalizer from either supported package."""
    global _SHARED_WETEXT_ZH
    if _SHARED_WETEXT_ZH is None:
        if _wetext is not None:
            _SHARED_WETEXT_ZH = _wetext.Normalizer(lang="zh", operator="tn")
        elif _WeTextProcessingZh is not None:
            _SHARED_WETEXT_ZH = _WeTextProcessingZh(
                full_to_half=False, overwrite_cache=False
            )
        else:
            raise RuntimeError(
                f"Neither wetext nor tn.chinese.normalizer is available: {_TN_IMPORT_ERROR}"
            )
    else:
        pass
    return _SHARED_WETEXT_ZH


_HAS_DIGIT_RE = re.compile(r"\d")
_ENDS_WITH_NUM_RE = re.compile(r"\d[\d,.:：~～/\s-]*$")
_LEADING_NUM_CONT_RE = re.compile(r"^[\d,.:：~～/-]*\d(?:[\d,.:：~～/-]*\d)?")

_POST_UNIT_RE = re.compile(
    r"\d\s*(?:万亿|千万|百万|十万|亿元|万元|美元|欧元|日元|英镑|港币|人民币|小时|分钟|公里|千米|厘米|毫米|微米|纳米|平方米|立方米|平方公里|公顷|公斤|千克|毫克|微克|毫升|摄氏度|华氏度|百分点|个月|周年|年代|世纪|年前|年后|"
    r"[年月日号点分秒时天周岁元块角毛万亿千百倍成折个件条次名人家居起宗套台辆座栋间米斤克吨升寸尺丈亩度步层楼届期章节页集话位种类项款支只头匹棵株朵片张幅本册卷份双对副组批队班排连营团师军舰架艘列班趟回遍番场局轮盘碗杯瓶盒袋箱包桶罐盆颗粒滴口段截句字词篇首曲帧赫瓦伏安欧])"
)

_LEFT_CTX_RE = re.compile(
    r"(?:公元前|公元|零下|负|第|共|共计|约|大约|将近|高达|低至|达到|达|超过|突破|突破了|增长|下降|上涨|下跌|降至|升至|增至|减至|售价|价格|价格在|价值|花费|花了|耗时|用时|身高|体重|面积|体积|长度|宽度|高度|距离|气温|温度|余额为|为|是|有|在|于|比分为|比分是|以|拨打|电话|电话号码是|热线|邮编|编码|编号|展位号|时间|日期)[：:\s]*$"
)


class StreamingTextNormalizer:
    """Zero-hold text normalization for five-token packets: a number is normalized only when the packet holds it whole and its unit or its lead-in is known; a number a packet boundary may cut passes through as written."""

    def __init__(
        self,
        *,
        language: str = "zh",
        enabled: bool = True,
        semantic_max_wait_ms: float = 1000.0,
        semantic_idle_wait_ms: float = 120.0,
        commit_mode: str = "closed_span",
        ambiguity_policy: str = "wait",
    ):
        lang_key = str(language or "zh").strip().lower()
        if lang_key in ("chinese", "zh", "zh-cn", "zh_cn", "2055"):
            effective_lang = "zh"
        elif lang_key in ("english", "en", "en-us", "en_us", "2050"):
            effective_lang = "en"
        else:
            effective_lang = "mixed_zh_en"

        self.effective_language = effective_lang
        self.enabled = bool(enabled) and (effective_lang != "en")
        self.left_hist = ""
        self.prev_ended_num = False
        self.normalizer = get_shared_wetext_zh() if self.enabled else None

    @property
    def available_languages(self) -> tuple[str, ...]:
        return ("zh",) if self.normalizer is not None else ()

    def feed(
        self,
        delta: str,
        *,
        final: bool = False,
        now: float | None = None,
    ) -> tuple[str, str, list[dict[str, object]]]:
        """Normalize one packet without holding any of it; returns (packet text, "", commit records)."""
        if not self.enabled or not delta:
            return (delta or ""), "", []
        else:
            pass

        pkt = _strip_emoji(delta)
        if not pkt:
            return "", "", []
        else:
            pass

        if not _HAS_DIGIT_RE.search(pkt):
            self.left_hist = (self.left_hist + pkt)[-16:]
            self.prev_ended_num = False
            return pkt, "", [{"raw": pkt, "tts": pkt, "action": "pass_no_digit"}]
        else:
            pass

        lead_raw = ""
        mid = pkt
        tail_raw = ""

        if self.prev_ended_num:
            m_lead = _LEADING_NUM_CONT_RE.match(mid)
            if m_lead:
                lead_raw = mid[: m_lead.end()]
                mid = mid[m_lead.end() :]
            else:
                pass
        else:
            pass

        ends_num = False
        if not final:
            m_tail = _ENDS_WITH_NUM_RE.search(mid)
            if m_tail:
                tail_raw = mid[m_tail.start() :]
                mid = mid[: m_tail.start()]
                ends_num = True
            elif (not mid) and _ENDS_WITH_NUM_RE.search(lead_raw):
                ends_num = True
            else:
                pass
        else:
            pass

        mid_out = mid
        action = "skip_digit"
        if mid and _HAS_DIGIT_RE.search(mid):
            first_d = _HAS_DIGIT_RE.search(mid).start()
            ctx_before = (self.left_hist + lead_raw + mid[:first_d])[-16:]
            has_post_unit = bool(_POST_UNIT_RE.search(mid))
            has_left_ctx = bool(_LEFT_CTX_RE.search(ctx_before))
            if has_post_unit or has_left_ctx:
                mid_out = self.normalizer.normalize(mid)
                action = "tn_post_unit" if has_post_unit else "tn_left_ctx"
            else:
                pass
        else:
            pass

        emitted = lead_raw + mid_out + tail_raw
        self.left_hist = (self.left_hist + pkt)[-16:]
        self.prev_ended_num = ends_num
        return emitted, "", [{"raw": pkt, "tts": emitted, "action": action}]

    def flush(
        self, *, now: float | None = None
    ) -> tuple[str, str, list[dict[str, object]]]:
        self.prev_ended_num = False
        return "", "", []

    def normalize_packets(
        self,
        packets: Iterable[str],
        *,
        packet_interval_s: float = 0.08,
    ) -> tuple[str, list[dict[str, object]]]:
        """Normalize a stream of text packets; returns the joined text and the per-packet trace."""
        out_parts: list[str] = []
        trace: list[dict[str, object]] = []
        pkt_list = list(packets)
        now = 0.0
        for idx, pkt in enumerate(pkt_list):
            is_last = idx == len(pkt_list) - 1
            emitted, pending, recs = self.feed(pkt, final=is_last, now=now)
            if emitted:
                out_parts.append(emitted)
            else:
                pass
            trace.append(
                {
                    "pkt_idx": idx,
                    "in": pkt,
                    "emitted": emitted,
                    "pending": pending,
                    "commits": recs,
                }
            )
            now += packet_interval_s
        return "".join(out_parts), trace

    def normalize_full(self, text: str) -> str:
        if not self.enabled or not text:
            return text
        else:
            pass
        if not _HAS_DIGIT_RE.search(text):
            return _strip_emoji(text)
        else:
            pass
        return self.normalizer.normalize(_strip_emoji(text))


def resolve_language(language: str | int | None, text: str = "") -> LanguageProfile:
    if language is not None:
        key = language if isinstance(language, int) else str(language).strip().lower()
        canonical = LANGUAGE_ALIASES.get(key)
        if canonical in LANG_PROFILES:
            return LANG_PROFILES[canonical]
        else:
            pass
        if canonical != "auto":
            raise ValueError(
                f"Unsupported language/language_id={language!r}; "
                f"expected zh/Chinese/2055, en/English/2050, or auto."
            )
        else:
            pass
    else:
        pass
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    en_letters = len(re.findall(r"[A-Za-z]", text))
    return (
        LANG_PROFILES["chinese"]
        if cjk >= max(4, en_letters // 4)
        else LANG_PROFILES["english"]
    )


def estimate_en_weighted_words(s: str) -> int:
    """Estimate spoken English words: a plain word counts 1, a number or an all-caps abbreviation counts 3."""
    total = 0
    for tok in re.findall(r"[+-]?\d+(?:[.,:/-]\d+)*%?|%|[A-Za-z][A-Za-z0-9'-]*", s):
        if re.search(r"\d", tok) or tok == "%":
            total += max(3, min(6, len(re.findall(r"\d", tok))))
        elif len(tok) >= 2 and tok.isupper():
            total += max(2, min(4, len(tok) // 2 + 1))
        else:
            total += 1
    return max(1, total)


class ZhTextSegments:
    def __init__(self, units: Iterable[str], target: int = 100, reserve: int = 48):
        if target < 32 or reserve < 1:
            raise ValueError("invalid segment size")
        else:
            pass
        self.units = iter(units)
        self.target = target
        self.reserve = reserve
        self.pending: deque[str] = deque()
        self.exhausted = False

    def fill(self, chars: int = 1) -> bool:
        while not self.exhausted and sum(map(len, self.pending)) < chars:
            try:
                piece = next(self.units)
            except StopIteration:
                self.exhausted = True
                break
            if piece:
                self.pending.append(piece)
            else:
                pass
        return bool(self.pending)

    def take(self):
        n = 0
        while self.fill():
            piece = self.pending.popleft()
            end = None
            for i, c in enumerate(piece, 1):
                size = n + i
                if (
                    (size >= self.target and c in "。！？；\n")
                    or (size >= self.target + 96 and c in "，,、：: ")
                    or size >= self.target + 192
                ):
                    end = i
                    break
                else:
                    pass
            if end is None:
                n += len(piece)
                yield piece
                continue
            else:
                pass
            if end < len(piece):
                self.pending.appendleft(piece[end:])
            else:
                pass
            self.fill(self.reserve + 1)
            tail = "".join(self.pending)
            k = len(tail) - len(tail.lstrip("”’」』）》】。！？… \n\t\r"))
            if k:
                rem = k
                while rem:
                    item = self.pending.popleft()
                    take_n = min(rem, len(item))
                    if take_n < len(item):
                        self.pending.appendleft(item[take_n:])
                    else:
                        pass
                    rem -= take_n
                self.fill(self.reserve)
            else:
                pass
            closing = tail[:k]
            yield piece[:end] + closing
            if self.exhausted and sum(map(len, self.pending)) < self.reserve:
                while self.pending:
                    yield self.pending.popleft()
            else:
                pass
            return


def split_zh_chunks(text: str, target_chars: int = 100) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    else:
        pass
    if len(text) <= target_chars + 48:
        return [text]
    else:
        pass
    src = ZhTextSegments(
        (text[i : i + 32] for i in range(0, len(text), 32)), target=target_chars
    )
    src.fill()
    chunks = []
    while True:
        s = "".join(src.take()).strip()
        if s:
            chunks.append(s)
        else:
            pass
        if not src.fill():
            break
        else:
            pass
    return chunks


def split_en_chunks(
    text: str,
    target_chars: int = 320,
    max_chars: int = 480,
    max_weighted_words: int = 75,
) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    else:
        pass
    if (
        len(text) <= max_chars
        and estimate_en_weighted_words(text) <= max_weighted_words
    ):
        return [text]
    else:
        pass

    def _split_long_piece(s: str) -> list[str]:
        if len(s) <= max_chars and estimate_en_weighted_words(s) <= max_weighted_words:
            return [s]
        else:
            pass
        out: list[str] = []
        clauses = re.split(r"(?<=[,:;—–])\s+", s)
        cur = ""
        for cl in clauses:
            cand = cl if not cur else (cur + " " + cl)
            if not cur or (
                len(cand) <= target_chars
                and estimate_en_weighted_words(cand) <= max_weighted_words
            ):
                cur = cand
            else:
                out.append(cur)
                cur = cl
        if cur:
            out.append(cur)
        else:
            pass
        final: list[str] = []
        for piece in out:
            if (
                len(piece) <= max_chars
                and estimate_en_weighted_words(piece) <= max_weighted_words
            ):
                final.append(piece)
            else:
                buf = ""
                for w in piece.split():
                    cand = w if not buf else (buf + " " + w)
                    if not buf or (
                        len(cand) <= target_chars
                        and estimate_en_weighted_words(cand) <= max_weighted_words
                    ):
                        buf = cand
                    else:
                        final.append(buf)
                        buf = w
                if buf:
                    final.append(buf)
                else:
                    pass
        return final

    atoms: list[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        else:
            pass
        for sent in re.split(r"(?<=[.!?;])\s+", para):
            sent = sent.strip()
            if sent:
                atoms.extend(_split_long_piece(sent))
            else:
                pass

    chunks: list[str] = []
    buf = ""
    for a in atoms:
        cand = a if not buf else (buf + " " + a)
        if not buf or (
            len(cand) <= target_chars
            and estimate_en_weighted_words(cand) <= max_weighted_words
        ):
            buf = cand
        else:
            chunks.append(buf)
            buf = a
    if buf:
        chunks.append(buf)
    else:
        pass
    if (
        len(chunks) >= 2
        and len(chunks[-1]) < 60
        and len(chunks[-2]) + 1 + len(chunks[-1]) <= max_chars + 80
        and estimate_en_weighted_words(chunks[-2] + " " + chunks[-1])
        <= max_weighted_words + 15
    ):
        chunks[-2] = chunks[-2] + " " + chunks[-1]
        chunks.pop()
    else:
        pass
    return chunks


def count_spoken_units(text: str, canonical_lang: str) -> int:
    if canonical_lang == "english":
        return estimate_en_weighted_words(text)
    else:
        pass
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z0-9]+", text))
    return max(1, cjk + en * 2)


def rotate_delta(key: torch.Tensor, delta: torch.Tensor, layout: str) -> torch.Tensor:
    dim = key.shape[-1]
    freq = 1.0 / (
        1000000.0
        ** (torch.arange(0, dim, 2, device=key.device, dtype=torch.float32) / dim)
    )
    angles = delta.to(torch.float32).reshape(1, 1, -1, 1) * freq.reshape(1, 1, 1, -1)
    c, s = angles.cos(), angles.sin()
    x = key.float()
    if layout == "half":
        a, b = x.chunk(2, dim=-1)
        out = torch.cat((a * c - b * s, b * c + a * s), dim=-1)
    elif layout == "interleaved":
        a, b = x[..., 0::2], x[..., 1::2]
        out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    else:
        raise ValueError(f"Unknown RoPE layout: {layout}")
    return out.to(key.dtype)


def compact_kv(cache, indices, delta, layout, skip=0):
    """Gather a private KV slice and shift only its keys, preserving the prefix."""
    bank = getattr(cache[0], "mtp_bank", None)
    if bank is None:
        # Eager stages return separate layers. Avoid stacking the full history.
        values = [x.index_select(2, indices) for x in cache]
        for key in values[::2]:
            view = key[:, :, skip:]
            view.copy_(rotate_delta(view, delta, layout))
        return values
    else:
        pass

    # The batcher tags a single session's interleaved K/V views. Gather all
    # layers together; never rotate keys in the shared graph output in place.
    slab = bank.index_select(3, indices)
    keys = slab[::2, :, :, skip:, :]
    keys.copy_(rotate_delta(keys, delta, layout))
    values = list(slab.unbind())
    values[0].mtp_bank = slab
    return values


def sample_codec0_with_seg(
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None,
    *,
    allow_eos: bool,
    allow_seg_eos: bool,
    vocab_size: int,
    eos_id: int,
    seg_eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator,
) -> torch.Tensor:
    x = logits[0, 0].float()
    if repetition_penalty != 1.0 and seen_mask is not None:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask, penalized, x)
    else:
        pass

    cols = torch.arange(x.shape[-1], device=x.device)
    allowed = cols < vocab_size
    if allow_eos:
        allowed = allowed | (cols == eos_id)
    else:
        pass
    if allow_seg_eos:
        allowed = allowed | (cols == seg_eos_id)
    else:
        pass
    x = x.masked_fill(~allowed, -torch.inf)
    x = x / max(temperature, 1e-5)

    if top_k > 0 and top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k)
    else:
        vals, idx = torch.sort(x, descending=True)

    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) <= top_p
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    else:
        pass

    pick = torch.multinomial(probs, 1, generator=generator)
    return idx.gather(-1, pick).reshape(1, 1)


class LLaDA3LiveTalker:
    """
    Streaming MTP synthesis from an HF Talker snapshot.
    """

    def __init__(
        self,
        model_dir: str | Path,
        config: ReindexConfig | None = None,
        *,
        backend="torch",
        device="cpu",
    ):
        self.model_dir = Path(model_dir)
        self.config = config or ReindexConfig()

        classes = None
        if backend == "sglang":
            from sglang_omni.models.llada3_live.duplex_live.mtp_sglang import (
                srt_classes,
            )

            classes = srt_classes(device)
        elif backend != "torch":
            raise ValueError(f"Unknown MTP backend: {backend}")
        else:
            pass
        self.rt = TorchRuntime(self.model_dir, device, classes=classes)
        self.rt.carry_trailing_space = self.config.carry_trailing_space
        self.rt.pad_after = self.config.pad_after
        if any("rope_cos" in st.inputs for st in self.rt.stages.values()):
            patch_external_rope(self.rt)
        else:
            pass

        # Read-only inputs for the first acoustic frame. Each step replaces
        # these references with private decoder outputs, including after a cancel.
        self.initial_state = {
            name: torch.zeros(shape, device=self.rt.device)
            for name, shape in self.rt.manifest["c2w_state_shapes"]
        }
        self.initial_detail = torch.zeros(
            1, 1, self.rt.manifest["mtp_config"]["backbone_dim"], device=self.rt.device
        )
        self.codec_seg_eos_emb = self.rt.segment.to(
            self.rt.device, torch.float32
        ).reshape(1, 1, -1)
        self.seg_text_eos_emb = (
            self.rt.stages["text_embedding"]
            .run(
                {
                    "text_ids": torch.tensor(
                        [[SEG_TEXT_EOS_ID]], device=self.rt.device, dtype=torch.long
                    )
                }
            )["text_values"]
            .clone()
        )

    def apply_reindex(
        self,
        tcache,
        mcache,
        plen,
        anchor_end,
        chunk_start_kv,
        kv_len,
        cfg: ReindexConfig,
    ):
        rt = self.rt
        recent_start = max(
            anchor_end, max(chunk_start_kv, kv_len - cfg.keep_recent_frames)
        )
        if recent_start <= anchor_end:
            return tcache, mcache, kv_len, False
        else:
            pass
        sel = torch.cat(
            (
                torch.arange(anchor_end, device=rt.device),
                torch.arange(recent_start, kv_len, device=rt.device),
            )
        )
        t_sel = torch.cat((torch.zeros(1, device=rt.device, dtype=torch.long), sel + 1))
        delta = torch.arange(sel.shape[0], device=rt.device) - sel
        tcache = compact_kv(tcache, t_sel, delta, "half", skip=1)
        kv_len = int(sel.shape[0])

        mn = mcache[0].shape[2]
        if mn > plen + cfg.mtp_keep_recent_frames:
            msel = torch.cat(
                (
                    torch.arange(plen, device=rt.device),
                    torch.arange(mn - cfg.mtp_keep_recent_frames, mn, device=rt.device),
                )
            )
            mdelta = torch.arange(msel.shape[0], device=rt.device) - msel
            mcache = compact_kv(mcache, msel, mdelta, "interleaved")
        else:
            pass
        return tcache, mcache, kv_len, True

    def synthesize_stream(
        self,
        text: str,
        *,
        language: str | int | None = "auto",
        speaker: str = "llada_female",
        instruct: str = "",
        seed: int = 43,
        config: ReindexConfig | None = None,
        stats_out: dict[str, object] | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield one 80 ms frame (1920 float32 samples at 24 kHz) per decoded step; stats_out receives the run statistics."""
        cfg = config or self.config
        lang = resolve_language(language, text)
        t0 = time.perf_counter()

        raw_input_text = text
        tn_applied = False
        if cfg.enable_tn and lang.canonical_lang == "chinese":
            tn_engine = StreamingTextNormalizer(
                language="zh",
                enabled=True,
                semantic_max_wait_ms=cfg.tn_semantic_max_wait_ms,
                semantic_idle_wait_ms=cfg.tn_semantic_idle_wait_ms,
                commit_mode=cfg.tn_commit_mode,
                ambiguity_policy=cfg.tn_ambiguity_policy,
            )
            text = tn_engine.normalize_full(text)
            tn_applied = text != raw_input_text
        else:
            pass

        target_chars = cfg.target_chars_override or lang.target_chars
        max_chars = cfg.max_chars_override or lang.max_chars
        max_frames = cfg.max_frames_override or lang.max_frames
        if lang.canonical_lang == "english":
            seg_texts = split_en_chunks(
                text,
                target_chars=target_chars,
                max_chars=max_chars,
                max_weighted_words=lang.max_weighted_units,
            )
        else:
            seg_texts = split_zh_chunks(text, target_chars=target_chars)

        if not seg_texts:
            if stats_out is not None:
                stats_out.update(
                    language=lang.canonical_lang,
                    codec_language_id=lang.codec_language_id,
                    status="empty",
                    eos=False,
                    frames=0,
                )
            else:
                pass
            return
        else:
            pass

        rt = self.rt
        m = rt.manifest

        prefix, prefix_hit = rt.prefix(speaker, lang.runtime_lang_arg, instruct, True)
        plen = prefix["prefix_len"]
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        cstate = self.initial_state
        detail = self.initial_detail
        feedback = rt.conditioning["codec_bos"]
        pad = rt.conditioning["pad"]
        eos = rt.conditioning["eos"]

        gen = torch.Generator(device=rt.device)
        gen.manual_seed(int(seed))
        inv_temp = torch.full(
            (1, 1), 1.0 / cfg.temperature, device=rt.device, dtype=torch.float32
        )

        kv_len = plen
        anchor_end = plen
        global_frame = 0
        max_pos = plen
        evictions = 0
        seg_eos_hits = 0
        silence_early_stops = 0
        forced_chunk_advances = 0
        ttfa_ms = None
        status = "frame_limit"

        total_chunks = len(seg_texts)
        for k, stext in enumerate(seg_texts):
            is_last = k == total_chunks - 1
            input_stats = dict(text_tokens=0, input_fragments=0)
            if cfg.whole_chunk_tok:
                toks = list(rt.fragment_text_values([stext], input_stats))
            else:
                toks = list(
                    rt.fragment_text_values(
                        (stext[i : i + 32] for i in range(0, len(stext), 32)),
                        input_stats,
                    )
                )
            n_tok = len(toks)
            n_units = count_spoken_units(stext, lang.canonical_lang)

            seen_mask = torch.zeros(3072, device=rt.device, dtype=torch.bool)
            seen_win = deque(maxlen=cfg.sliding_seen) if cfg.sliding_seen > 0 else None
            chunk_start_kv = kv_len
            budget_basis = n_units if lang.canonical_lang == "english" else len(stext)
            chunk_max_frames = min(
                max_frames - global_frame,
                max(
                    lang.chunk_max_frames_min,
                    int(budget_basis * lang.chunk_max_frames_mult),
                ),
            )
            consec_silence = 0
            chunk_done = False

            for cf in range(chunk_max_frames):
                if kv_len >= m["max_past"] - 2:
                    status = "kv_limit"
                    break
                else:
                    pass

                if cf < n_tok:
                    text_add = toks[cf]
                    text_done = False
                elif cf == n_tok:
                    text_add = eos if is_last else self.seg_text_eos_emb
                    text_done = True
                else:
                    text_add = pad
                    text_done = True

                max_pos = max(max_pos, kv_len)
                pin_this = k == 0 and global_frame < cfg.pin_first_frames
                hidden, logits, tnew = rt.talker(
                    feedback + text_add, kv_len, tcache, pin=pin_this
                )
                allow_e = (cf >= 2) and text_done and is_last
                allow_se = (cf >= 2) and text_done and (not is_last)

                if cfg.sliding_seen > 0:
                    seen_mask.zero_()
                    if seen_win:
                        seen_mask[list(seen_win)] = True
                    else:
                        pass
                else:
                    pass

                codec0 = sample_codec0_with_seg(
                    logits,
                    seen_mask if cf > 0 else None,
                    allow_eos=allow_e,
                    allow_seg_eos=allow_se,
                    vocab_size=rt.vocab_size,
                    eos_id=rt.eos_id,
                    seg_eos_id=CODEC_SEG_EOS_ID,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    repetition_penalty=cfg.repetition_penalty,
                    generator=gen,
                )
                selected = int(codec0.item())

                if selected == rt.eos_id:
                    status = "eos"
                    chunk_done = True
                    break
                else:
                    pass

                if selected == CODEC_SEG_EOS_ID:
                    seg_eos_hits += 1
                    chunk_done = True
                    tcache = tnew
                    kv_len += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    else:
                        pass
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                    feedback = self.codec_seg_eos_emb
                    break
                else:
                    pass

                if cfg.sliding_seen > 0:
                    seen_win.append(selected)
                else:
                    seen_mask[selected] = True

                u = torch.empty(
                    (1, 15, rt.logits_topk), device=rt.device, dtype=torch.float32
                ).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                sub_gumbel = -torch.log(-torch.log(u))
                m_len = mcache[0].shape[2]
                positions = torch.arange(
                    m_len, device=rt.device, dtype=torch.long
                ).reshape(1, -1)
                bias = torch.zeros(1, 1, 1, 72, device=rt.device)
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
                        [[m_len]], device=rt.device, dtype=torch.long
                    ),
                    past_positions=positions,
                    past_valid=torch.ones_like(positions, dtype=torch.bool),
                    cache_position=torch.tensor(
                        [[float(global_frame)]], device=rt.device
                    ),
                    c2w_attention_bias=bias,
                )
                for i, (mk, mv) in enumerate(zip(mcache[::2], mcache[1::2])):
                    values[f"mtp_past_{i}_k"] = mk
                    values[f"mtp_past_{i}_v"] = mv
                for n, v in cstate.items():
                    values["c2w_" + n] = v

                out = rt.stages["acoustic"].run(values, pin=pin_this)
                frame_pcm = out["wav"][0].float().cpu().numpy().copy()
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                else:
                    pass

                yield frame_pcm

                tcache = tnew
                mcache = [
                    out[f"mtp_present_{i}_{s}"]
                    for i in range(m["mtp_layers"])
                    for s in ("k", "v")
                ]
                cstate = {n: out["c2w_new_" + n] for n in cstate}
                feedback = out["feedback"]
                detail = out["next_detail"]
                kv_len += 1
                global_frame += 1

                # Long acoustic segments can otherwise exceed the steady KV
                # window before the first segment boundary. Keep the prefix,
                # first voice anchor and the full recent window. Only the KV
                # coordinates change, never the playback or text cursor.
                if cfg.do_reindex and cfg.reindex_stride > 0:
                    anchor = plen + cfg.anchor_frames if k == 0 else anchor_end
                    if kv_len >= anchor + cfg.keep_recent_frames + cfg.reindex_stride:
                        before = kv_len
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache, mcache, plen, anchor, anchor, kv_len, cfg
                        )
                        if evicted:
                            chunk_start_kv = max(
                                anchor, chunk_start_kv - (before - kv_len)
                            )
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                else:
                    pass

                if cfg.silence_early_stop_frames > 0 and text_done:
                    rms = float(np.sqrt(np.mean(frame_pcm * frame_pcm)))
                    if rms < cfg.silence_rms_threshold:
                        consec_silence += 1
                        if consec_silence >= cfg.silence_early_stop_frames:
                            silence_early_stops += 1
                            chunk_done = True
                            if is_last:
                                status = "eos"
                            else:
                                seg_eos_hits += 1
                                if k == 0:
                                    anchor_end = min(kv_len, plen + cfg.anchor_frames)
                                else:
                                    pass
                                if cfg.do_reindex and k >= 1:
                                    tcache, mcache, kv_len, evicted = (
                                        self.apply_reindex(
                                            tcache,
                                            mcache,
                                            plen,
                                            anchor_end,
                                            chunk_start_kv,
                                            kv_len,
                                            cfg,
                                        )
                                    )
                                    if evicted:
                                        evictions += 1
                                    else:
                                        pass
                                else:
                                    pass
                                feedback = self.codec_seg_eos_emb
                            break
                        else:
                            pass
                    else:
                        consec_silence = 0
                else:
                    pass

            if (not chunk_done) and status not in ("eos", "kv_limit"):
                if (
                    (not is_last)
                    and cfg.advance_on_chunk_limit
                    and global_frame < max_frames
                ):
                    forced_chunk_advances += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    else:
                        pass
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                    feedback = self.codec_seg_eos_emb
                else:
                    status = "chunk_frame_limit"
                    break
            else:
                pass

            if status in ("eos", "kv_limit") or global_frame >= max_frames:
                break
            else:
                pass

        if stats_out is not None:
            stats_out.update(
                language=lang.canonical_lang,
                codec_language_id=lang.codec_language_id,
                speaker=speaker,
                prefix_cache_hit=prefix_hit,
                status=status,
                eos=(status == "eos"),
                frames=global_frame,
                duration_seconds=round(global_frame * 0.08, 2),
                ttfa_ms=ttfa_ms,
                max_pos=max_pos,
                evictions=evictions,
                seg_eos_hits=seg_eos_hits,
                total_chunks=total_chunks,
                silence_early_stops=silence_early_stops,
                forced_chunk_advances=forced_chunk_advances,
                tn_enabled=cfg.enable_tn,
                tn_applied=tn_applied,
                wall_s=round(time.perf_counter() - t0, 2),
            )
        else:
            pass

    def synthesize_units(
        self,
        chunks,
        *,
        language: str | int | None = "auto",
        speaker: str = "llada_female",
        instruct: str = "",
        seed: int = 43,
        config: ReindexConfig | None = None,
        stats_out: dict[str, object] | None = None,
    ) -> Iterator[np.ndarray]:
        """Online form of synthesize_stream: chunks yields acoustic text segments as their tokens arrive."""
        cfg = config or self.config
        lang = resolve_language(language, "")
        t0 = time.perf_counter()
        tn_applied = False
        max_frames = cfg.max_frames_override or lang.max_frames
        rt = self.rt
        m = rt.manifest

        prefix, prefix_hit = rt.prefix(speaker, lang.runtime_lang_arg, instruct, True)
        plen = prefix["prefix_len"]
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        cstate = self.initial_state
        detail = self.initial_detail
        feedback = rt.conditioning["codec_bos"]
        pad = rt.conditioning["pad"]
        eos = rt.conditioning["eos"]

        gen = torch.Generator(device=rt.device)
        gen.manual_seed(int(seed))
        inv_temp = torch.full(
            (1, 1), 1.0 / cfg.temperature, device=rt.device, dtype=torch.float32
        )

        kv_len = plen
        anchor_end = plen
        global_frame = 0
        max_pos = plen
        evictions = 0
        seg_eos_hits = 0
        silence_early_stops = 0
        forced_chunk_advances = 0
        ttfa_ms = None
        status = "frame_limit"

        total_chunks = 0
        for k, chunk in enumerate(chunks):
            total_chunks += 1
            is_last = False
            text_done = False
            toks = iter(chunk.values(rt))
            seen_mask = torch.zeros(3072, device=rt.device, dtype=torch.bool)
            seen_win = deque(maxlen=cfg.sliding_seen) if cfg.sliding_seen > 0 else None
            chunk_start_kv = kv_len
            chunk_max_frames = max_frames - global_frame
            consec_silence = 0
            chunk_done = False

            for cf in range(chunk_max_frames):
                if kv_len >= m["max_past"] - 2:
                    status = "kv_limit"
                    break
                else:
                    pass

                chunk.check_cancelled()
                if not text_done:
                    try:
                        text_add = next(toks)
                    except StopIteration:
                        text_done = True
                        is_last = chunk.is_last
                        text_add = eos if is_last else self.seg_text_eos_emb
                        basis = (
                            count_spoken_units(chunk.text, lang.canonical_lang)
                            if lang.canonical_lang == "english"
                            else len(chunk.text)
                        )
                        chunk_max_frames = min(
                            max_frames - global_frame + cf,
                            max(
                                lang.chunk_max_frames_min,
                                int(basis * lang.chunk_max_frames_mult),
                            ),
                        )
                else:
                    text_add = pad
                if cf >= chunk_max_frames:
                    raise RuntimeError(
                        f"MTP chunk frame budget exhausted: chunk={k}, frame={cf}, chars={len(chunk.text)}, global_frames={global_frame}, evictions={evictions}"
                    )
                else:
                    pass

                max_pos = max(max_pos, kv_len)
                pin_this = k == 0 and global_frame < cfg.pin_first_frames
                hidden, logits, tnew = rt.talker(
                    feedback + text_add, kv_len, tcache, pin=pin_this
                )
                allow_e = (cf >= 2) and text_done and is_last
                allow_se = (cf >= 2) and text_done and (not is_last)

                if cfg.sliding_seen > 0:
                    seen_mask.zero_()
                    if seen_win:
                        seen_mask[list(seen_win)] = True
                    else:
                        pass
                else:
                    pass

                codec0 = sample_codec0_with_seg(
                    logits,
                    seen_mask if cf > 0 else None,
                    allow_eos=allow_e,
                    allow_seg_eos=allow_se,
                    vocab_size=rt.vocab_size,
                    eos_id=rt.eos_id,
                    seg_eos_id=CODEC_SEG_EOS_ID,
                    temperature=cfg.temperature,
                    top_k=cfg.top_k,
                    top_p=cfg.top_p,
                    repetition_penalty=cfg.repetition_penalty,
                    generator=gen,
                )
                selected = int(codec0.item())

                if selected == rt.eos_id:
                    status = "eos"
                    chunk_done = True
                    break
                else:
                    pass

                if selected == CODEC_SEG_EOS_ID:
                    seg_eos_hits += 1
                    chunk_done = True
                    tcache = tnew
                    kv_len += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    else:
                        pass
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                    feedback = self.codec_seg_eos_emb
                    break
                else:
                    pass

                if cfg.sliding_seen > 0:
                    seen_win.append(selected)
                else:
                    seen_mask[selected] = True

                u = torch.empty(
                    (1, 15, rt.logits_topk), device=rt.device, dtype=torch.float32
                ).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
                sub_gumbel = -torch.log(-torch.log(u))
                m_len = mcache[0].shape[2]
                positions = torch.arange(
                    m_len, device=rt.device, dtype=torch.long
                ).reshape(1, -1)
                bias = torch.zeros(1, 1, 1, 72, device=rt.device)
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
                        [[m_len]], device=rt.device, dtype=torch.long
                    ),
                    past_positions=positions,
                    past_valid=torch.ones_like(positions, dtype=torch.bool),
                    cache_position=torch.tensor(
                        [[float(global_frame)]], device=rt.device
                    ),
                    c2w_attention_bias=bias,
                )
                for i, (mk, mv) in enumerate(zip(mcache[::2], mcache[1::2])):
                    values[f"mtp_past_{i}_k"] = mk
                    values[f"mtp_past_{i}_v"] = mv
                for n, v in cstate.items():
                    values["c2w_" + n] = v

                out = rt.stages["acoustic"].run(values, pin=pin_this)
                frame_pcm = out["wav"][0].float().cpu().numpy().copy()
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                else:
                    pass

                yield frame_pcm

                tcache = tnew
                mcache = [
                    out[f"mtp_present_{i}_{s}"]
                    for i in range(m["mtp_layers"])
                    for s in ("k", "v")
                ]
                cstate = {n: out["c2w_new_" + n] for n in cstate}
                feedback = out["feedback"]
                detail = out["next_detail"]
                kv_len += 1
                global_frame += 1

                # Long acoustic segments can otherwise exceed the steady KV
                # window before the first segment boundary. Keep the prefix,
                # first voice anchor and the full recent window. Only the KV
                # coordinates change, never the playback or text cursor.
                if cfg.do_reindex and cfg.reindex_stride > 0:
                    anchor = plen + cfg.anchor_frames if k == 0 else anchor_end
                    if kv_len >= anchor + cfg.keep_recent_frames + cfg.reindex_stride:
                        before = kv_len
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache, mcache, plen, anchor, anchor, kv_len, cfg
                        )
                        if evicted:
                            chunk_start_kv = max(
                                anchor, chunk_start_kv - (before - kv_len)
                            )
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                else:
                    pass

                if cfg.silence_early_stop_frames > 0 and text_done:
                    rms = float(np.sqrt(np.mean(frame_pcm * frame_pcm)))
                    if rms < cfg.silence_rms_threshold:
                        consec_silence += 1
                        if consec_silence >= cfg.silence_early_stop_frames:
                            silence_early_stops += 1
                            chunk_done = True
                            if is_last:
                                status = "eos"
                            else:
                                seg_eos_hits += 1
                                if k == 0:
                                    anchor_end = min(kv_len, plen + cfg.anchor_frames)
                                else:
                                    pass
                                if cfg.do_reindex and k >= 1:
                                    tcache, mcache, kv_len, evicted = (
                                        self.apply_reindex(
                                            tcache,
                                            mcache,
                                            plen,
                                            anchor_end,
                                            chunk_start_kv,
                                            kv_len,
                                            cfg,
                                        )
                                    )
                                    if evicted:
                                        evictions += 1
                                    else:
                                        pass
                                else:
                                    pass
                                feedback = self.codec_seg_eos_emb
                            break
                        else:
                            pass
                    else:
                        consec_silence = 0
                else:
                    pass

            if (not chunk_done) and status not in ("eos", "kv_limit"):
                if (
                    (not is_last)
                    and cfg.advance_on_chunk_limit
                    and global_frame < max_frames
                ):
                    forced_chunk_advances += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.anchor_frames)
                    else:
                        pass
                    if cfg.do_reindex and k >= 1:
                        tcache, mcache, kv_len, evicted = self.apply_reindex(
                            tcache,
                            mcache,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            cfg,
                        )
                        if evicted:
                            evictions += 1
                        else:
                            pass
                    else:
                        pass
                    feedback = self.codec_seg_eos_emb
                else:
                    status = "chunk_frame_limit"
                    break
            else:
                pass

            if status in ("eos", "kv_limit") or global_frame >= max_frames:
                break
            else:
                pass

        if stats_out is not None:
            stats_out.update(
                language=lang.canonical_lang,
                codec_language_id=lang.codec_language_id,
                speaker=speaker,
                prefix_cache_hit=prefix_hit,
                status=status,
                eos=(status == "eos"),
                frames=global_frame,
                duration_seconds=round(global_frame * 0.08, 2),
                ttfa_ms=ttfa_ms,
                max_pos=max_pos,
                evictions=evictions,
                seg_eos_hits=seg_eos_hits,
                total_chunks=total_chunks,
                silence_early_stops=silence_early_stops,
                forced_chunk_advances=forced_chunk_advances,
                tn_enabled=cfg.enable_tn,
                tn_applied=tn_applied,
                wall_s=round(time.perf_counter() - t0, 2),
            )
        else:
            pass

    def synthesize(
        self,
        text: str,
        *,
        language: str | int | None = "auto",
        speaker: str = "llada_female",
        instruct: str = "",
        seed: int = 43,
        config: ReindexConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Synthesize a whole text and return its audio with the run statistics."""
        meta: dict[str, object] = {}
        frames = list(
            self.synthesize_stream(
                text,
                language=language,
                speaker=speaker,
                instruct=instruct,
                seed=seed,
                config=config or self.config,
                stats_out=meta,
            )
        )
        audio = np.concatenate(frames) if frames else np.zeros(1920, dtype=np.float32)
        return audio, meta
