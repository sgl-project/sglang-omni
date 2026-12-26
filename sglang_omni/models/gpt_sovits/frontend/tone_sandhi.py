# SPDX-License-Identifier: Apache-2.0
"""Mandarin tone sandhi on segmented words: neutral tones, 不, 一 and third-tone runs."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jieba_fast
from pypinyin import Style, lazy_pinyin

MUST_NEUTRAL_TONE_WORDS = frozenset(
    (
        "麻烦 麻利 鸳鸯 高粱 骨头 骆驼 马虎 首饰 馒头 馄饨 风筝 难为 队伍 阔气 "
        "闺女 门道 锄头 铺盖 铃铛 铁匠 钥匙 里脊 里头 部分 那么 道士 造化 迷糊 "
        "连累 这么 这个 运气 过去 软和 转悠 踏实 跳蚤 跟头 趔趄 财主 豆腐 讲究 "
        "记性 记号 认识 规矩 见识 裁缝 补丁 衣裳 衣服 衙门 街坊 行李 行当 蛤蟆 "
        "蘑菇 薄荷 葫芦 葡萄 萝卜 荸荠 苗条 苗头 苍蝇 芝麻 舒服 舒坦 舌头 自在 "
        "膏药 脾气 脑袋 脊梁 能耐 胳膊 胭脂 胡萝 胡琴 胡同 聪明 耽误 耽搁 耷拉 "
        "耳朵 老爷 老实 老婆 老头 老太 翻腾 罗嗦 罐头 编辑 结实 红火 累赘 糨糊 "
        "糊涂 精神 粮食 簸箕 篱笆 算计 算盘 答应 笤帚 笑语 笑话 窟窿 窝囊 窗户 "
        "稳当 稀罕 称呼 秧歌 秀气 秀才 福气 祖宗 砚台 码头 石榴 石头 石匠 知识 "
        "眼睛 眯缝 眨巴 眉毛 相声 盘算 白净 痢疾 痛快 疟疾 疙瘩 疏忽 畜生 生意 "
        "甘蔗 琵琶 琢磨 琉璃 玻璃 玫瑰 玄乎 狐狸 状元 特务 牲口 牙碜 牌楼 爽快 "
        "爱人 热闹 烧饼 烟筒 烂糊 点心 炊帚 灯笼 火候 漂亮 滑溜 溜达 温和 清楚 "
        "消息 浪头 活泼 比方 正经 欺负 模糊 槟榔 棺材 棒槌 棉花 核桃 栅栏 柴火 "
        "架势 枕头 枇杷 机灵 本事 木头 木匠 朋友 月饼 月亮 暖和 明白 时候 新鲜 "
        "故事 收拾 收成 提防 挖苦 挑剔 指甲 指头 拾掇 拳头 拨弄 招牌 招呼 抬举 "
        "护士 折腾 扫帚 打量 打算 打点 打扮 打听 打发 扎实 扁担 戒指 懒得 意识 "
        "意思 情形 悟性 怪物 思量 怎么 念头 念叨 快活 忙活 志气 心思 得罪 张罗 "
        "弟兄 开通 应酬 庄稼 干事 帮手 帐篷 希罕 师父 师傅 巴结 巴掌 差事 工夫 "
        "岁数 屁股 尾巴 少爷 小气 小伙 将就 对头 对付 寡妇 家伙 客气 实在 官司 "
        "学问 学生 字号 嫁妆 媳妇 媒人 婆家 娘家 委屈 姑娘 姐夫 妯娌 妥当 妖精 "
        "奴才 女婿 头发 太阳 大爷 大方 大意 大夫 多少 多么 外甥 壮实 地道 地方 "
        "在乎 困难 嘴巴 嘱咐 嘟囔 嘀咕 喜欢 喇嘛 喇叭 商量 唾沫 哑巴 哈欠 哆嗦 "
        "咳嗽 和尚 告诉 告示 含糊 吓唬 后头 名字 名堂 合同 吆喝 叫唤 口袋 厚道 "
        "厉害 千斤 包袱 包涵 匀称 勤快 动静 动弹 功夫 力气 前头 刺猬 刺激 别扭 "
        "利落 利索 利害 分析 出息 凑合 凉快 冷战 冤枉 冒失 养活 关系 先生 兄弟 "
        "便宜 使唤 佩服 作坊 体面 位置 似的 伙计 休息 什么 人家 亲戚 亲家 交情 "
        "云彩 事情 买卖 主意 丫头 丧气 两口 东西 东家 世故 不由 不在 下水 下巴 "
        "上头 上司 丈夫 丈人 一辈 那个 菩萨 父亲 母亲 咕噜 邋遢 费用 冤家 甜头 "
        "介绍 荒唐 大人 泥鳅 幸福 熟悉 计划 扑腾 蜡烛 姥爷 照顾 喉咙 吉他 弄堂 "
        "蚂蚱 凤凰 拖沓 寒碜 糟蹋 倒腾 报复 逻辑 盘缠 喽啰 牢骚 咖喱 扫把 惦记"
    ).split()
)
MUST_NOT_NEUTRAL_TONE_WORDS = frozenset(
    (
        "男子 女子 分子 原子 量子 莲子 石子 瓜子 电子 人人 虎虎 幺幺 干嘛 学子 "
        "哈哈 数数 袅袅 局地 以下 娃哈哈 花花草草 留得 耕地 想想 熙熙 攘攘 卵子 死死 "
        "冉冉 恳恳 佼佼 吵吵 打打 考考 整整 莘莘 落地 算子 家家户户 青青"
    ).split()
)
YI_KEEPS_FIRST_TONE_BEFORE = ",.?!"
NEUTRAL_SENTENCE_FINAL_PARTICLES = "吧呢哈啊呐噻嘛吖嗨呐哦哒额滴哩哟喽啰耶喔诶"
MEASURE_WORD_GE_PREFIXES = "几有两半多各整每做是"
MAX_THIRD_TONE_MERGED_CHARACTERS = 3


class TaggedWord(NamedTuple):
    word: str
    part_of_speech: str


@lru_cache(maxsize=65536)
def cached_word_finals(word: str) -> tuple[str, ...]:
    return tuple(
        lazy_pinyin(word, neutral_tone_with_five=True, style=Style.FINALS_TONE3)
    )


def is_all_third_tone(finals: list[str] | tuple[str, ...]) -> bool:
    return all(final[-1] == "3" for final in finals)


def merge_bu(words: list[TaggedWord]) -> list[TaggedWord]:
    """Attaches 不 to the word after it; a trailing 不 stays an adverb."""
    merged_words: list[TaggedWord] = []
    previous_word = ""
    for word, part_of_speech in words:
        if previous_word == "不":
            word = previous_word + word
        else:
            pass
        if word != "不":
            merged_words.append(TaggedWord(word, part_of_speech))
        else:
            pass
        previous_word = word
    if previous_word == "不":
        merged_words.append(TaggedWord(previous_word, "d"))
    else:
        pass
    return merged_words


def merge_yi(words: list[TaggedWord]) -> list[TaggedWord]:
    """Joins verb-一-verb reduplications, then attaches a lone 一 to the word after it."""
    reduplicated_words: list[TaggedWord] = []
    i = 0
    while i < len(words):
        word, part_of_speech = words[i]
        if (
            i > 0
            and word == "一"
            and i + 1 < len(words)
            and reduplicated_words[-1].word == words[i + 1].word
            and reduplicated_words[-1].part_of_speech == "v"
            and words[i + 1].part_of_speech == "v"
        ):
            previous = reduplicated_words[-1]
            reduplicated_words[-1] = TaggedWord(
                previous.word + "一" + words[i + 1].word, previous.part_of_speech
            )
            i += 2
        else:
            reduplicated_words.append(TaggedWord(word, part_of_speech))
            i += 1
    merged_words: list[TaggedWord] = []
    for word, part_of_speech in reduplicated_words:
        if merged_words and merged_words[-1].word == "一":
            merged_words[-1] = TaggedWord("一" + word, merged_words[-1].part_of_speech)
        else:
            merged_words.append(TaggedWord(word, part_of_speech))
    return merged_words


def merge_reduplication(words: list[TaggedWord]) -> list[TaggedWord]:
    merged_words: list[TaggedWord] = []
    for word, part_of_speech in words:
        if merged_words and word == merged_words[-1].word:
            merged_words[-1] = TaggedWord(word + word, merged_words[-1].part_of_speech)
        else:
            merged_words.append(TaggedWord(word, part_of_speech))
    return merged_words


def merge_into_previous(
    words: list[TaggedWord], should_merge: list[bool]
) -> list[TaggedWord]:
    merged_words: list[TaggedWord] = []
    for tagged_word, merge in zip(words, should_merge):
        if merge:
            previous = merged_words[-1]
            merged_words[-1] = TaggedWord(
                previous.word + tagged_word.word, previous.part_of_speech
            )
        else:
            merged_words.append(tagged_word)
    return merged_words


def merge_third_tones(
    words: list[TaggedWord],
    dictionary_finals: dict[str, list[str]],
    *,
    require_whole_words: bool,
) -> list[TaggedWord]:
    """Joins short neighbours whose touching syllables (or all syllables) are third tone."""
    word_finals: list[list[str] | tuple[str, ...]] = []
    for word, _ in words:
        cached = dictionary_finals.get(word)
        if cached is not None:
            word_finals.append(cached)
        else:
            word_finals.append(cached_word_finals(word))
    should_merge = [False] * len(words)
    try:
        for i in range(1, len(words)):
            if require_whole_words:
                has_third_tone_junction = is_all_third_tone(
                    word_finals[i - 1]
                ) and is_all_third_tone(word_finals[i])
            else:
                has_third_tone_junction = (
                    word_finals[i - 1][-1][-1] == "3" and word_finals[i][0][-1] == "3"
                )
            previous_word = words[i - 1].word
            should_merge[i] = (
                has_third_tone_junction
                and not should_merge[i - 1]
                and not (
                    len(previous_word) == 2 and previous_word[0] == previous_word[1]
                )
                and len(previous_word) + len(words[i].word)
                <= MAX_THIRD_TONE_MERGED_CHARACTERS
            )
    except IndexError:
        # note (XXXXRT666): a syllable without a final (such as 噷) leaves this pass unmerged.
        return words
    return merge_into_previous(words, should_merge)


def merge_for_tone_sandhi(
    words: list[TaggedWord], dictionary_finals: dict[str, list[str]]
) -> list[TaggedWord]:
    """Merges segmented words so that tone sandhi sees 不, 一, 儿 and third-tone runs whole."""
    if any(tagged_word.word == "不" for tagged_word in words):
        words = merge_bu(words)
    else:
        pass
    if any(tagged_word.word == "一" for tagged_word in words):
        words = merge_yi(words)
    else:
        pass
    words = merge_reduplication(words)
    words = merge_third_tones(words, dictionary_finals, require_whole_words=True)
    words = merge_third_tones(words, dictionary_finals, require_whole_words=False)
    if any(tagged_word.word == "儿" for tagged_word in words[1:]):
        return merge_into_previous(
            words,
            [i > 0 and tagged_word.word == "儿" for i, tagged_word in enumerate(words)],
        )
    else:
        return words


def bu_sandhi(word: str, finals: list[str]) -> list[str]:
    if len(word) == 3 and word[1] == "不":
        finals[1] = finals[1][:-1] + "5"
    else:
        for i in range(len(word) - 1):
            if word[i] == "不" and finals[i + 1][-1] == "4":
                finals[i] = finals[i][:-1] + "2"
            else:
                pass
    return finals


def yi_sandhi(word: str, finals: list[str]) -> list[str]:
    if "一" in word and all(
        character.isnumeric() for character in word if character != "一"
    ):
        pass
    elif len(word) == 3 and word[1] == "一" and word[0] == word[-1]:
        finals[1] = finals[1][:-1] + "5"
    elif word.startswith("第一"):
        finals[1] = finals[1][:-1] + "1"
    else:
        for i in range(len(word) - 1):
            if word[i] != "一":
                pass
            elif finals[i + 1][-1] == "4":
                finals[i] = finals[i][:-1] + "2"
            elif word[i + 1] not in YI_KEEPS_FIRST_TONE_BEFORE:
                finals[i] = finals[i][:-1] + "4"
            else:
                pass
    return finals


class ToneSandhi:
    """Tone changes on one merged word, given its pinyin finals with tone numbers."""

    def __init__(self, *, word_tokenizer: jieba_fast.Tokenizer) -> None:
        self.word_tokenizer = word_tokenizer
        self.split_word_cache: dict[str, tuple[str, str]] = {}

    def modified_tone(
        self, word: str, part_of_speech: str, finals: list[str]
    ) -> list[str]:
        if "不" in word:
            finals = bu_sandhi(word, finals)
        else:
            pass
        if "一" in word:
            finals = yi_sandhi(word, finals)
        else:
            pass
        finals = self.neutral_tone_sandhi(word, part_of_speech, finals)
        if len(word) >= 2:
            return self.third_tone_sandhi(word, finals)
        else:
            return finals

    def split_word(self, word: str) -> tuple[str, str]:
        """Splits a word around its shortest search-mode subword."""
        cached = self.split_word_cache.get(word)
        if cached is not None:
            return cached
        else:
            pass
        subwords = sorted(self.word_tokenizer.cut_for_search(word), key=len)
        shortest_subword = subwords[0]
        if word.find(shortest_subword) == 0:
            result = (shortest_subword, word[len(shortest_subword) :])
        else:
            result = (word[: -len(shortest_subword)], shortest_subword)
        if len(self.split_word_cache) < 16384:
            self.split_word_cache[word] = result
        else:
            pass
        return result

    def neutral_tone_sandhi(
        self, word: str, part_of_speech: str, finals: list[str]
    ) -> list[str]:
        for j in range(1, len(word)):
            if (
                word[j] == word[j - 1]
                and part_of_speech[0] in {"n", "v", "a"}
                and word not in MUST_NOT_NEUTRAL_TONE_WORDS
            ):
                finals[j] = finals[j][:-1] + "5"
            else:
                pass
        measure_word_index = word.find("个")
        if word[-1] in NEUTRAL_SENTENCE_FINAL_PARTICLES or word[-1] in "的地得":
            finals[-1] = finals[-1][:-1] + "5"
        elif (
            len(word) == 1 and word in "了着过" and part_of_speech in {"ul", "uz", "ug"}
        ):
            finals[-1] = finals[-1][:-1] + "5"
        elif (
            len(word) > 1
            and word[-1] in "们子"
            and part_of_speech in {"r", "n"}
            and word not in MUST_NOT_NEUTRAL_TONE_WORDS
        ):
            finals[-1] = finals[-1][:-1] + "5"
        elif (
            len(word) > 1 and word[-1] in "上下里" and part_of_speech in {"s", "l", "f"}
        ):
            finals[-1] = finals[-1][:-1] + "5"
        elif len(word) > 1 and word[-1] in "来去" and word[-2] in "上下进出回过起开":
            finals[-1] = finals[-1][:-1] + "5"
        elif (
            measure_word_index >= 1
            and (
                word[measure_word_index - 1].isnumeric()
                or word[measure_word_index - 1] in MEASURE_WORD_GE_PREFIXES
            )
        ) or word == "个":
            finals[measure_word_index] = finals[measure_word_index][:-1] + "5"
        elif word in MUST_NEUTRAL_TONE_WORDS or word[-2:] in MUST_NEUTRAL_TONE_WORDS:
            finals[-1] = finals[-1][:-1] + "5"
        else:
            pass

        # note (XXXXRT666): every entry in MUST_NEUTRAL_TONE_WORDS has at least two characters, so splitting words of length <= 2 cannot match any new neutral-tone subword.
        if len(word) <= 2:
            return finals
        else:
            pass
        first_subword, second_subword = self.split_word(word)
        split_finals = [finals[: len(first_subword)], finals[len(first_subword) :]]
        for subword, subword_finals in zip(
            (first_subword, second_subword), split_finals
        ):
            if (
                subword in MUST_NEUTRAL_TONE_WORDS
                or subword[-2:] in MUST_NEUTRAL_TONE_WORDS
            ):
                subword_finals[-1] = subword_finals[-1][:-1] + "5"
            else:
                pass
        return split_finals[0] + split_finals[1]

    def third_tone_sandhi(self, word: str, finals: list[str]) -> list[str]:
        if len(word) == 2 and is_all_third_tone(finals):
            finals[0] = finals[0][:-1] + "2"
        elif len(word) == 3:
            first_subword = self.split_word(word)[0]
            if is_all_third_tone(finals):
                # note (XXXXRT666): two plus one (蒙古/包) changes both leading syllables, one plus two (纸/老虎) only the middle.
                if len(first_subword) == 2:
                    finals[0] = finals[0][:-1] + "2"
                    finals[1] = finals[1][:-1] + "2"
                elif len(first_subword) == 1:
                    finals[1] = finals[1][:-1] + "2"
                else:
                    pass
            else:
                first_finals = finals[: len(first_subword)]
                second_finals = finals[len(first_subword) :]
                if is_all_third_tone(first_finals) and len(first_finals) == 2:
                    first_finals[0] = first_finals[0][:-1] + "2"
                else:
                    pass
                if is_all_third_tone(second_finals) and len(second_finals) == 2:
                    second_finals[0] = second_finals[0][:-1] + "2"
                elif (
                    not is_all_third_tone(second_finals)
                    and second_finals[0][-1] == "3"
                    and first_finals[-1][-1] == "3"
                ):
                    first_finals[-1] = first_finals[-1][:-1] + "2"
                else:
                    pass
                finals = first_finals + second_finals
        elif len(word) == 4:
            first_finals, second_finals = finals[:2], finals[2:]
            for pair_finals in (first_finals, second_finals):
                if is_all_third_tone(pair_finals):
                    pair_finals[0] = pair_finals[0][:-1] + "2"
                else:
                    pass
            finals = first_finals + second_finals
        else:
            pass
        return finals
