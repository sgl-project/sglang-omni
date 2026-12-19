# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Aratako. Adapted from Irodori-TTS; see LICENSE for the MIT notice.
"""Normalize and tokenize spoken text and style captions."""

import json
import re
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": "",
    "[n]": "",
    r"\[n\]": "",
    "　": "",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

REGEX_REPLACE_MAP: dict[re.Pattern[str], str] = {
    re.compile(r"[;▼♀♂《》≪≫①②③④⑤⑥]"): "",
    re.compile(
        r"[\u02d7\u2010-\u2015\u2043\u2212\u23af\u23e4\u2500\u2501\u2e3a\u2e3b]"
    ): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

OUTER_BRACKET_PAIRS: dict[str, str] = {
    "「": "」",
    "『": "』",
    "（": "）",
    "【": "】",
    "(": ")",
}

SCORE_THRESHOLD: float = -13.0
MIN_SPLIT_CHARS: int = 4
DISABLED_TOKEN_SCORE: float = -1e9

# note (goldenfox2025): Splitting these low-score tokens changes their reading or prosody.
KEEP_TOKENS: frozenset[str] = frozenset(
    {
        "心筋梗塞",
        "日常茶飯事",
        "瀬戸内海",
        "老若男女",
        "興味津々",
        "高田馬場",
        "アクリル板",
        "年モデル",
        "オフショア",
        "モスクワ",
        "テラス席",
        "缶バッジ",
        "ジュリー",
        "ッチャー",
        "ティーン",
        "トゥルー",
        "マリッジ",
        "リフィル",
        "リベット",
        "デパート",
        "カリウム",
        "タピオカ",
        "ボーイズ",
        "フレックス",
        "フリース",
        "ファブリック",
        "ユナイテッド",
        "ブルース",
        "ミスター",
        "タイムズ",
        "ソケット",
        "コスチューム",
        "プレビュー",
        "リーズナブル",
        "プロダクション",
        "ファイト",
        "アバター",
        "産婦人科",
        "行方不明",
        "直射日光",
    }
)

# note (goldenfox2025): These high-score tokens are misread unless split at specific boundaries.
FORCE_SPLITS: dict[str, tuple[str, ...]] = {
    "セブンイレブン": ("セブン", "イレブン"),
    "楽天市場": ("楽天", "市場"),
    "外壁塗装": ("外壁", "塗装"),
    "イベルメクチン": ("イベルメ", "クチン"),
    "ミノキシジル": ("ミノ", "キシ", "ジル"),
    "送料無料": ("送料", "無料"),
    "ヴィンテージ": ("ヴィン", "テージ"),
    "点セット": ("点", "セット"),
    "フォルダ": ("フォル", "ダ"),
    "消費者金融": ("消費者", "金融"),
    "代表取締役": ("代表", "取締役"),
    "本セット": ("本", "セット"),
    "厚生労働省": ("厚生", "労働", "省"),
    "オンラインカジノ": ("オンライン", "カジノ"),
    "当サイト": ("当", "サイト"),
    "プロペシア": ("プロ", "ペ", "シア"),
    "リノベーション": ("リノベ", "ー", "ション"),
    "メール便": ("メール", "便"),
    "不動産投資": ("不動産", "投資"),
    "ティック": ("ティ", "ック"),
    "フジテレビ": ("フジ", "テレビ"),
    "東日本大震災": ("東日本", "大震災"),
    "新品未使用": ("新品", "未使用"),
    "ネクスガード": ("ネ", "クス", "ガード"),
    "全身脱毛": ("全身", "脱毛"),
    "債務整理": ("債務", "整理"),
    "ス感染症": ("ス", "感染症"),
    "代表取締役社長": ("代表", "取締役", "社長"),
    "枚セット": ("枚", "セット"),
    "フィナステリド": ("フィ", "ナス", "テリ", "ド"),
    "クチコミ": ("クチ", "コミ"),
    "ブロガー": ("ブロ", "ガー"),
    "ルイヴィトン": ("ルイ", "ヴィ", "トン"),
    "転職エージェント": ("転職", "エージェント"),
    "数量限定": ("数量", "限定"),
    "ホワイトニング": ("ホワイト", "ニング"),
    "無料ダウンロード": ("無料", "ダウンロード"),
    "スーパーコピー": ("スーパー", "コピー"),
    "一般社団法人": ("一般", "社", "団", "法人"),
    "日本語版": ("日本語", "版"),
    "ペット用品": ("ペット", "用品"),
    "投資信託": ("投資", "信託"),
    "脱毛サロン": ("脱毛", "サロン"),
    "東京都港区": ("東京都", "港区"),
    "注文住宅": ("注文", "住宅"),
    "マイナビ": ("マイ", "ナビ"),
    "行政書士": ("行政", "書", "士"),
    "無料相談": ("無料", "相談"),
    "市区町村": ("市", "区", "町", "村"),
    "ザガーロ": ("ザ", "ガー", "ロ"),
    "リハビリテーショ": ("リハビリ", "テーショ"),
    "株主優待": ("株主", "優待"),
    "オンラインストア": ("オンライン", "ストア"),
    "プレゼンテーショ": ("プレゼン", "テーショ"),
    "個人事業主": ("個人", "事業主"),
    "社会福祉法人": ("社会", "福祉", "法人"),
    "カルティエ": ("カル", "ティエ"),
    "イオンモール": ("イオン", "モール"),
    "ピーター": ("ピー", "ター"),
    "銀行振込": ("銀行", "振込"),
    "スタッフ一同": ("スタッフ", "一同"),
    "即日融資": ("即日", "融資"),
    "プラセンタ": ("プラ", "センタ"),
    "大学大学院": ("大学", "大学院"),
    "モンクレール": ("モン", "ク", "レール"),
    "賃貸物件": ("賃貸", "物件"),
    "協同組合": ("協同", "組合"),
    "年以上前": ("年", "以上", "前"),
    "土日祝日": ("土日", "祝日"),
    "ウェイト": ("ウェ", "イト"),
}

HIRAGANA_ONLY: re.Pattern[str] = re.compile(r"[ぁ-ゖゝゞー]+")


def normalize_text(text: str) -> str:
    for old_text, new_text in SIMPLE_REPLACE_MAP.items():
        text = text.replace(old_text, new_text)

    for pattern, replacement in REGEX_REPLACE_MAP.items():
        text = pattern.sub(replacement, text)

    while len(text) >= 2 and OUTER_BRACKET_PAIRS.get(text[0]) == text[-1]:
        depth = 0
        closing_index = -1
        for index, character in enumerate(text):
            depth += (character == text[0]) - (character == text[-1])
            if depth == 0:
                closing_index = index
                break
            else:
                pass
        if depth != 0 or closing_index != len(text) - 1:
            break
        else:
            text = text[1:-1]

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("...", "…")
    text = text.replace("..", "…")
    return text


class RareTokenSplitter:
    """Encode text without the rare long tokens of a Unigram vocabulary."""

    def __init__(self, backend_tokenizer: Tokenizer) -> None:
        tokenizer_payload = json.loads(backend_tokenizer.to_str())
        model = tokenizer_payload.get("model", {})
        if model.get("type") != "Unigram" or not model.get("vocab"):
            raise ValueError("Rare token splitting requires a Unigram tokenizer.")
        else:
            pass
        for vocab_entry in model["vocab"]:
            piece_text = vocab_entry[0].replace("▁", "")
            if (
                float(vocab_entry[1]) <= SCORE_THRESHOLD
                and len(piece_text) >= MIN_SPLIT_CHARS
                and piece_text not in KEEP_TOKENS
                and piece_text not in FORCE_SPLITS
                and not HIRAGANA_ONLY.fullmatch(piece_text)
            ):
                vocab_entry[1] = DISABLED_TOKEN_SCORE
            else:
                pass
        self.tokenizer = Tokenizer.from_str(
            json.dumps(tokenizer_payload, ensure_ascii=False)
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.forced: dict[int, list[int]] = {}
        for word, pieces in FORCE_SPLITS.items():
            word_id = self.tokenizer.token_to_id(word)
            if word_id is None:
                continue
            else:
                pass
            token_ids: list[int] = []
            matched_chars = 0
            for piece in pieces:
                piece_id = self.tokenizer.token_to_id(piece)
                if piece_id is not None:
                    token_ids.append(piece_id)
                    matched_chars += len(piece)
                    continue
                else:
                    pass
                encoding = self.tokenizer.encode(piece, add_special_tokens=False)
                for token_id, (start, end) in zip(
                    encoding.ids, encoding.offsets, strict=True
                ):
                    # note (goldenfox2025): The pre-tokenizer can add a bare "▁" with no source characters.
                    if start != end:
                        token_ids.append(token_id)
                        matched_chars += end - start
                    else:
                        pass
            if matched_chars == len(word):
                self.forced[word_id] = token_ids
            else:
                pass

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for token_id in self.tokenizer.encode(text, add_special_tokens=False).ids:
            token_ids.extend(self.forced.get(token_id, (token_id,)))
        return token_ids


class SpeechTokenizer:
    def __init__(
        self, directory: Path, max_text_tokens: int, max_caption_tokens: int
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        bos_token_id = self.tokenizer.bos_token_id
        if isinstance(bos_token_id, bool) or not isinstance(bos_token_id, int):
            raise ValueError(
                "Irodori-TTS tokenizer must define an integer bos_token_id"
            )
        else:
            pass
        self.bos_token_id: int = bos_token_id
        self.splitter = RareTokenSplitter(self.tokenizer.backend_tokenizer)
        self.caption_tokenizer = self.tokenizer.backend_tokenizer
        self.caption_tokenizer.no_padding()
        self.caption_tokenizer.no_truncation()
        self.max_text_tokens = max_text_tokens
        self.max_caption_tokens = max_caption_tokens

    def encode(self, text: str, caption: str) -> tuple[list[int], list[int]]:
        normalized_text = normalize_text(text).strip()
        if not normalized_text:
            raise ValueError("Irodori-TTS request: input is empty after normalization")
        else:
            pass
        text_token_ids = [
            self.bos_token_id,
            *self.splitter.encode(normalized_text),
        ]
        if len(text_token_ids) > self.max_text_tokens:
            raise ValueError(
                f"Irodori-TTS request: input exceeds the {self.max_text_tokens}-token "
                f"checkpoint budget ({len(text_token_ids)} tokens including BOS)"
            )
        else:
            pass
        stripped_caption = caption.strip()
        caption_token_ids = (
            [
                self.bos_token_id,
                *self.caption_tokenizer.encode(
                    stripped_caption, add_special_tokens=False
                ).ids,
            ]
            if stripped_caption
            else []
        )
        if len(caption_token_ids) > self.max_caption_tokens:
            raise ValueError(
                f"Irodori-TTS request: instructions exceed the "
                f"{self.max_caption_tokens}-token checkpoint budget "
                f"({len(caption_token_ids)} tokens including BOS)"
            )
        else:
            pass
        return text_token_ids, caption_token_ids
