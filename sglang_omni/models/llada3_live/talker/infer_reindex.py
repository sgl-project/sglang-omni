#!/usr/bin/env python3
"""
方案 2（双通道 <seg_text_eos> / <codec_seg_eos> + KV Reindex）中英统一流式推理脚本，支持 SGLang 和 PyTorch。

核心特性：
1. **80ms 逐帧即时返回（`synthesize_stream`）**：
   - 默认 `enable_retry=False`（不做整块攒完后回滚重试），每跑完 1 步 `acoustic` 立刻 `yield` 1 帧 80ms PCM（1920 samples @ 24kHz），首包时间取决于设备和后端。
   - 仅在离线批量模式显式开启 `enable_retry=True` 时，才启用块级快照回滚重试（`synthesize`）。
2. **中英统一，按 `language / language_id` 区分**：
   - 中文（`zh / Chinese / 2055`）：`target_chars=100` 句界分块；
   - 英文（`en / English / 2050`）：`target_chars=320 / max_chars=480` 句/段/子句分块，并增加“展开词数加权上限（数字/大写缩写防单块过密）”，避免 `long_en_210 / long_en_176` 这类高密度表格/缩写块过长。
3. **内置流式安全兜底（零首包代价）**：
   - 配方 C 参数：`temperature=0.70, top_k=30, top_p=0.90, repetition_penalty=1.05, sliding_seen=128`；
   - 修复版 Dec-7 `benchmark_v4` runtime（`LLADA_LIVE_TTS_CARRY_TRAILING_SPACE=1` + `PAD=4`）+ 自动 `patch_external_rope`（FP32 RoPE）；
   - `text_done=True` 后若连续输出静音超过 `silence_early_stop_frames`（默认 38 帧 ≈ 3.0s，RMS < 0.003），自动强制切块/收尾，防止像 `long_en_210` 那样卡静音撞上限。
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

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

# =============================================================================
# 1. 路径与固定 Token ID 常量
# =============================================================================


SEG_TEXT_EOS_ID = 151690  # 文本侧非末块结束符 <seg_text_eos>
CODEC_SEG_EOS_ID = (
    2158  # 声学侧非末块结束符 <codec_seg_eos>（最终结束符 codec_eos = 2150）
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


# =============================================================================
# 2. 语种配置与推理超参
# =============================================================================


@dataclass
class LanguageProfile:
    canonical_lang: str
    runtime_lang_arg: str
    codec_language_id: int
    target_chars: int
    max_chars: int
    max_weighted_units: int  # 展开加权词/字上限（防止原始数字/缩写表塞进单块过载）
    max_frames: int
    chunk_max_frames_min: int
    chunk_max_frames_mult: float
    retry_min_units: int
    retry_min_fpu: float
    retry_max_fpu: float
    retry_target_fpu: float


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
        retry_min_units=15,
        retry_min_fpu=1.35,
        retry_max_fpu=6.5,
        retry_target_fpu=2.6,
    ),
    "english": LanguageProfile(
        canonical_lang="english",
        runtime_lang_arg="English",
        codec_language_id=2050,
        target_chars=320,
        max_chars=480,
        max_weighted_units=75,  # 数字/小数/全大写缩写按 3x 折算，防止 1118.48/%Chg/MMLU 密集块超长
        max_frames=22000,
        chunk_max_frames_min=250,
        chunk_max_frames_mult=14.0,
        retry_min_units=12,
        retry_min_fpu=2.2,
        retry_max_fpu=11.0,
        retry_target_fpu=4.5,
    ),
}


@dataclass
class ReindexConfig:
    """方案 2（s2_chunk_reindex + 配方 C）流式推理参数。"""

    # === 流式与文本对齐 ===
    pad_after: int = 4  # 每块第 4 个 text token 后插 1 个 tts_pad
    carry_trailing_space: bool = True  # 英文尾空格顺延
    whole_chunk_tok: bool = True  # 每块整块 tokenize（不词中硬切）

    # === 采样参数（Recipe C） ===
    temperature: float = 0.70
    top_k: int = 30
    top_p: float = 0.90
    repetition_penalty: float = 1.05
    sliding_seen: int = 128  # 滑动重复惩罚窗口（128 帧 ≈ 10.2s）

    # === 跨块 Reindex KV 缓存窗口 ===
    do_reindex: bool = True
    reindex_stride: int = (
        0  # Optional intra-segment high-water mark above anchor + recent.
    )
    anchor_frames: int = 64  # 永久保留 prefix + 首块前 64 帧音色/注意力锚点
    keep_recent_frames: int = 256  # Talker KV 保留最近 256 帧（~20s）
    mtp_keep_recent_frames: int = 32  # MTP KV 保留 prefix + 最近 32 帧

    # === 零首包延迟的在线静音早停与跨块容错推进（替代块后回滚） ===
    silence_early_stop_frames: int = (
        38  # text_done 后连续 >=38 帧（3.04s）静音即强制切块/收尾（0=禁用）
    )
    silence_rms_threshold: float = 0.003
    advance_on_chunk_limit: bool = (
        True  # 非末块触及帧上限时强制 Reindex 切入下一块，不丢弃/污染后续段落
    )

    # === 离线块级回滚重试（默认关闭！开启后必须缓冲整块才能判定重试，会抬高 TTFA） ===
    enable_retry: bool = False
    max_retries: int = 2

    pin_first_frames: int = (
        4  # 仅 pin 前 4 帧（4 个固定 shape），后续动态长帧仍走有界 LRU
    )

    # Streaming text normalization
    enable_tn: bool = True
    tn_semantic_max_wait_ms: float = 1000.0
    tn_semantic_idle_wait_ms: float = 120.0
    tn_commit_mode: str = "closed_span"
    tn_ambiguity_policy: str = "wait"

    # === 可选覆盖 ===
    target_chars_override: Optional[int] = None
    max_chars_override: Optional[int] = None
    max_frames_override: Optional[int] = None


# =============================================================================
# 2.5 零挂起流式 TN 模块（Zero-Hold：不缓存包、不拖慢播报，仅对上下文明确且完整的数字做 TN）
# =============================================================================

_TN_IMPORT_ERROR: Optional[Exception] = None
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


def _get_shared_wetext_zh():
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

# 本包数字后的明确单位 / 量词 / 时间 / 计数词
_POST_UNIT_RE = re.compile(
    r"\d\s*(?:万亿|千万|百万|十万|亿元|万元|美元|欧元|日元|英镑|港币|人民币|小时|分钟|公里|千米|厘米|毫米|微米|纳米|平方米|立方米|平方公里|公顷|公斤|千克|毫克|微克|毫升|摄氏度|华氏度|百分点|个月|周年|年代|世纪|年前|年后|"
    r"[年月日号点分秒时天周岁元块角毛万亿千百倍成折个件条次名人家居起宗套台辆座栋间米斤克吨升寸尺丈亩度步层楼届期章节页集话位种类项款支只头匹棵株朵片张幅本册卷份双对副组批队班排连营团师军舰架艘列班趟回遍番场局轮盘碗杯瓶盒袋箱包桶罐盆颗粒滴口段截句字词篇首曲帧赫瓦伏安欧])"
)

# 上文明确引导词（只读历史窗口，不挂起任何包）
_LEFT_CTX_RE = re.compile(
    r"(?:公元前|公元|零下|负|第|共|共计|约|大约|将近|高达|低至|达到|达|超过|突破|突破了|增长|下降|上涨|下跌|降至|升至|增至|减至|售价|价格|价格在|价值|花费|花了|耗时|用时|身高|体重|面积|体积|长度|宽度|高度|距离|气温|温度|余额为|为|是|有|在|于|比分为|比分是|以|拨打|电话|电话号码是|热线|邮编|编码|编号|展位号|时间|日期)[：:\s]*$"
)


class StreamingTextNormalizer:
    """
    面向 LLaDA-Live 5-token 实时推流的【零挂起】流式 TN 模块（pending 永远为空，0 额外播报延迟）：
      1. 本包无数字 -> 不管，原样透传；
      2. 本包有数字，且包内存在明确后置单位 OR 上文有明确引导信息 -> 仅对包内【非跨包截断】的完整片段做 WeText TN；
      3. 若数字正好落在包尾（可能被 5-token 截断）或承接上一包末尾截断的半截数字 -> 直接跳过 TN，
         将完整原数字原样透传给已具备数字读音能力的 Talker（避免出现 “39九元”、“80零零步” 等半截损坏）；
      4. 本包有数字，但既无上文明确信息也无本包后置单位 -> 直接跳过，原样透传。
    """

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
        self._left_hist = ""
        self._prev_ended_num = False
        self._normalizer = _get_shared_wetext_zh() if self.enabled else None

    @property
    def available_languages(self) -> tuple[str, ...]:
        return ("zh",) if self._normalizer is not None else ()

    def feed(
        self,
        delta: str,
        *,
        final: bool = False,
        now: Optional[float] = None,
    ) -> tuple[str, str, list[dict]]:
        """零挂起消费单个增量包，立刻返回 (本包输出文本, "", 提交记录)。"""
        if not self.enabled or not delta:
            return (delta or ""), "", []
        else:
            pass

        pkt = _strip_emoji(delta)
        if not pkt:
            return "", "", []
        else:
            pass

        # 规则 1：本包无数字 -> 不管，原样直出
        if not _HAS_DIGIT_RE.search(pkt):
            self._left_hist = (self._left_hist + pkt)[-16:]
            self._prev_ended_num = False
            return pkt, "", [{"raw": pkt, "tts": pkt, "action": "pass_no_digit"}]
        else:
            pass

        # 将本包拆成 [可能承接上包截断的开头数字段] + [中间完整可TN段] + [可能被本包尾部截断的末尾数字段]
        lead_raw = ""
        mid = pkt
        tail_raw = ""

        # 防半截数字污染：若上一包以未TN数字/连接符结尾，且本包以数字续接开头，则跳过开头半截数字
        if self._prev_ended_num:
            m_lead = _LEADING_NUM_CONT_RE.match(mid)
            if m_lead:
                # 保留紧随开头数字后的单位/标点之前的部分原样透传
                lead_raw = mid[: m_lead.end()]
                mid = mid[m_lead.end() :]
            else:
                pass
        else:
            pass

        # 包尾以数字或开放连接符结尾（仅非 final 时）-> 尾部数字不 TN，原样透传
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
            ctx_before = (self._left_hist + lead_raw + mid[:first_d])[-16:]
            has_post_unit = bool(_POST_UNIT_RE.search(mid))
            has_left_ctx = bool(_LEFT_CTX_RE.search(ctx_before))
            if has_post_unit or has_left_ctx:
                mid_out = self._normalizer.normalize(mid)
                action = "tn_post_unit" if has_post_unit else "tn_left_ctx"
            else:
                pass
        else:
            pass

        emitted = lead_raw + mid_out + tail_raw
        self._left_hist = (self._left_hist + pkt)[-16:]
        self._prev_ended_num = ends_num
        return emitted, "", [{"raw": pkt, "tts": emitted, "action": action}]

    def flush(self, *, now: Optional[float] = None) -> tuple[str, str, list[dict]]:
        self._prev_ended_num = False
        return "", "", []

    def normalize_packets(
        self,
        packets: Iterable[str],
        *,
        packet_interval_s: float = 0.08,
    ) -> tuple[str, list[dict]]:
        """逐包零挂起消费增量字符串流，返回 (最终拼接文本, 逐包轨迹)。"""
        out_parts: list[str] = []
        trace: list[dict] = []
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
        return self._normalizer.normalize(_strip_emoji(text))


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


# =============================================================================
# 3. 语种分块器（含高密度数字/缩写折算限长）
# =============================================================================


def estimate_en_weighted_words(s: str) -> int:
    """估算英文实际口语词数：普通词计 1，数字/小数/百分比/全大写缩写按展开后实际读法折算。"""
    total = 0
    for tok in re.findall(r"[+-]?\d+(?:[.,:/-]\d+)*%?|%|[A-Za-z][A-Za-z0-9'-]*", s):
        if re.search(r"\d", tok) or tok == "%":
            # 例：38266.88 / -1.99 / 2024-08 实际读作 3-6 个英文词
            total += max(3, min(6, len(re.findall(r"\d", tok))))
        elif len(tok) >= 2 and tok.isupper():
            # 例：MMLU / CMMLU / YTD / AIME 逐字母或展开读较长
            total += max(2, min(4, len(tok) // 2 + 1))
        else:
            total += 1
    return max(1, total)


class _ZhTextSegments:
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
    src = _ZhTextSegments(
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
        # 二次兜底：若单个子句仍超长/超密，按空格切词（绝不词中截断）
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


# =============================================================================
# 4. RoPE Delta 重索引 & 双通道采样
# =============================================================================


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


def _compact_kv(cache, indices, delta, layout, skip=0):
    """Gather a private KV slice and shift only its keys, preserving the prefix."""
    bank = getattr(cache[0], "_mtp_bank", None)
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
    values[0]._mtp_bank = slab
    return values


def sample_codec0_with_seg(
    logits: torch.Tensor,
    seen_mask: Optional[torch.Tensor],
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


# =============================================================================
# 5. 中英统一方案 2 真流式 MTP 推理引擎
# =============================================================================


class LLaDA3LiveTalker:
    """
    Streaming MTP synthesis from an HF Talker snapshot.
    """

    def __init__(
        self,
        model_dir: str | Path,
        config: Optional[ReindexConfig] = None,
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
        self._initial_state = {
            name: torch.zeros(shape, device=self.rt.device)
            for name, shape in self.rt.manifest["c2w_state_shapes"]
        }
        self._initial_detail = torch.zeros(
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

    def _apply_reindex(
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
        tcache = _compact_kv(tcache, t_sel, delta, "half", skip=1)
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
            mcache = _compact_kv(mcache, msel, mdelta, "interleaved")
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
        config: Optional[ReindexConfig] = None,
        stats_out: Optional[dict] = None,
    ) -> Iterator[np.ndarray]:
        """
        真流式逐帧生成器：每解码 1 帧立刻 `yield` 1920 采样点（80ms @ 24kHz float32 PCM）。
        - 不做块级缓冲回滚，首包延迟包含前缀准备及首步 Talker 和 Acoustic 计算；
        - 多块切换时原地执行 <1ms KV Reindex，声学状态 `cstate` 连续不重置；
        - 若传入 `stats_out={}`，迭代完成后会自动写入 `ttfa_ms / duration_seconds / eos / seg_eos_hits` 等统计信息。
        """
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

        prefix, prefix_hit = rt._prefix(speaker, lang.runtime_lang_arg, instruct, True)
        plen = prefix["prefix_len"]
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        cstate = self._initial_state
        detail = self._initial_detail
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
                toks = list(rt._fragment_text_values([stext], input_stats))
            else:
                toks = list(
                    rt._fragment_text_values(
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
                hidden, logits, tnew = rt._talker(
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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

                # 即时吐出当前 80ms 帧（1920 samples @ 24kHz），零块级缓冲！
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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

                # 在线防静音卡死兜底（text_done 后连续 >=3s 静音即主动切块/收尾）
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
                                        self._apply_reindex(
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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
                retries=0,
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
        config: Optional[ReindexConfig] = None,
        stats_out: Optional[dict] = None,
    ) -> Iterator[np.ndarray]:
        """Online form of `synthesize_stream`: `chunks` yields acoustic text segments as their tokens arrive."""
        cfg = config or self.config
        lang = resolve_language(language, "")
        t0 = time.perf_counter()
        tn_applied = False
        max_frames = cfg.max_frames_override or lang.max_frames
        rt = self.rt
        m = rt.manifest

        prefix, prefix_hit = rt._prefix(speaker, lang.runtime_lang_arg, instruct, True)
        plen = prefix["prefix_len"]
        tcache = prefix["talker"]
        mcache = prefix["mtp"]
        cstate = self._initial_state
        detail = self._initial_detail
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
                hidden, logits, tnew = rt._talker(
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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

                # 即时吐出当前 80ms 帧（1920 samples @ 24kHz），零块级缓冲！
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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

                # 在线防静音卡死兜底（text_done 后连续 >=3s 静音即主动切块/收尾）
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
                                        self._apply_reindex(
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
                        tcache, mcache, kv_len, evicted = self._apply_reindex(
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
                retries=0,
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
        config: Optional[ReindexConfig] = None,
    ) -> tuple[np.ndarray, dict]:
        """
        整句合成便捷接口：
        - 当 `cfg.enable_retry=False`（默认）时，直接消费 `synthesize_stream`（零块缓冲，记录真实 `ttfa_ms`）；
        - 当显式设 `cfg.enable_retry=True` 时，走离线块级快照回滚重试模式。
        """
        cfg = config or self.config
        if not cfg.enable_retry:
            meta: dict = {}
            frames = list(
                self.synthesize_stream(
                    text,
                    language=language,
                    speaker=speaker,
                    instruct=instruct,
                    seed=seed,
                    config=cfg,
                    stats_out=meta,
                )
            )
            audio = (
                np.concatenate(frames) if frames else np.zeros(1920, dtype=np.float32)
            )
            return audio, meta
        else:
            pass

        raise ValueError("Offline retry is unavailable in the streaming server")
