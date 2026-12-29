// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_chinese.h"

#include <algorithm>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_set>

namespace gpt_sovits {

namespace {

// Whether word ends in one of the two-character words whose second syllable is
// always neutral.
bool EndsWithNeutralToneWord(std::u32string_view word) {
  static const std::unordered_set<std::u32string_view> words = {
      U"麻烦", U"麻利", U"鸳鸯", U"高粱", U"骨头", U"骆驼", U"马虎", U"首饰",
      U"馒头", U"馄饨", U"风筝", U"难为", U"队伍", U"阔气", U"闺女", U"门道",
      U"锄头", U"铺盖", U"铃铛", U"铁匠", U"钥匙", U"里脊", U"里头", U"部分",
      U"那么", U"道士", U"造化", U"迷糊", U"连累", U"这么", U"这个", U"运气",
      U"过去", U"软和", U"转悠", U"踏实", U"跳蚤", U"跟头", U"趔趄", U"财主",
      U"豆腐", U"讲究", U"记性", U"记号", U"认识", U"规矩", U"见识", U"裁缝",
      U"补丁", U"衣裳", U"衣服", U"衙门", U"街坊", U"行李", U"行当", U"蛤蟆",
      U"蘑菇", U"薄荷", U"葫芦", U"葡萄", U"萝卜", U"荸荠", U"苗条", U"苗头",
      U"苍蝇", U"芝麻", U"舒服", U"舒坦", U"舌头", U"自在", U"膏药", U"脾气",
      U"脑袋", U"脊梁", U"能耐", U"胳膊", U"胭脂", U"胡萝", U"胡琴", U"胡同",
      U"聪明", U"耽误", U"耽搁", U"耷拉", U"耳朵", U"老爷", U"老实", U"老婆",
      U"老头", U"老太", U"翻腾", U"罗嗦", U"罐头", U"编辑", U"结实", U"红火",
      U"累赘", U"糨糊", U"糊涂", U"精神", U"粮食", U"簸箕", U"篱笆", U"算计",
      U"算盘", U"答应", U"笤帚", U"笑语", U"笑话", U"窟窿", U"窝囊", U"窗户",
      U"稳当", U"稀罕", U"称呼", U"秧歌", U"秀气", U"秀才", U"福气", U"祖宗",
      U"砚台", U"码头", U"石榴", U"石头", U"石匠", U"知识", U"眼睛", U"眯缝",
      U"眨巴", U"眉毛", U"相声", U"盘算", U"白净", U"痢疾", U"痛快", U"疟疾",
      U"疙瘩", U"疏忽", U"畜生", U"生意", U"甘蔗", U"琵琶", U"琢磨", U"琉璃",
      U"玻璃", U"玫瑰", U"玄乎", U"狐狸", U"状元", U"特务", U"牲口", U"牙碜",
      U"牌楼", U"爽快", U"爱人", U"热闹", U"烧饼", U"烟筒", U"烂糊", U"点心",
      U"炊帚", U"灯笼", U"火候", U"漂亮", U"滑溜", U"溜达", U"温和", U"清楚",
      U"消息", U"浪头", U"活泼", U"比方", U"正经", U"欺负", U"模糊", U"槟榔",
      U"棺材", U"棒槌", U"棉花", U"核桃", U"栅栏", U"柴火", U"架势", U"枕头",
      U"枇杷", U"机灵", U"本事", U"木头", U"木匠", U"朋友", U"月饼", U"月亮",
      U"暖和", U"明白", U"时候", U"新鲜", U"故事", U"收拾", U"收成", U"提防",
      U"挖苦", U"挑剔", U"指甲", U"指头", U"拾掇", U"拳头", U"拨弄", U"招牌",
      U"招呼", U"抬举", U"护士", U"折腾", U"扫帚", U"打量", U"打算", U"打点",
      U"打扮", U"打听", U"打发", U"扎实", U"扁担", U"戒指", U"懒得", U"意识",
      U"意思", U"情形", U"悟性", U"怪物", U"思量", U"怎么", U"念头", U"念叨",
      U"快活", U"忙活", U"志气", U"心思", U"得罪", U"张罗", U"弟兄", U"开通",
      U"应酬", U"庄稼", U"干事", U"帮手", U"帐篷", U"希罕", U"师父", U"师傅",
      U"巴结", U"巴掌", U"差事", U"工夫", U"岁数", U"屁股", U"尾巴", U"少爷",
      U"小气", U"小伙", U"将就", U"对头", U"对付", U"寡妇", U"家伙", U"客气",
      U"实在", U"官司", U"学问", U"学生", U"字号", U"嫁妆", U"媳妇", U"媒人",
      U"婆家", U"娘家", U"委屈", U"姑娘", U"姐夫", U"妯娌", U"妥当", U"妖精",
      U"奴才", U"女婿", U"头发", U"太阳", U"大爷", U"大方", U"大意", U"大夫",
      U"多少", U"多么", U"外甥", U"壮实", U"地道", U"地方", U"在乎", U"困难",
      U"嘴巴", U"嘱咐", U"嘟囔", U"嘀咕", U"喜欢", U"喇嘛", U"喇叭", U"商量",
      U"唾沫", U"哑巴", U"哈欠", U"哆嗦", U"咳嗽", U"和尚", U"告诉", U"告示",
      U"含糊", U"吓唬", U"后头", U"名字", U"名堂", U"合同", U"吆喝", U"叫唤",
      U"口袋", U"厚道", U"厉害", U"千斤", U"包袱", U"包涵", U"匀称", U"勤快",
      U"动静", U"动弹", U"功夫", U"力气", U"前头", U"刺猬", U"刺激", U"别扭",
      U"利落", U"利索", U"利害", U"分析", U"出息", U"凑合", U"凉快", U"冷战",
      U"冤枉", U"冒失", U"养活", U"关系", U"先生", U"兄弟", U"便宜", U"使唤",
      U"佩服", U"作坊", U"体面", U"位置", U"似的", U"伙计", U"休息", U"什么",
      U"人家", U"亲戚", U"亲家", U"交情", U"云彩", U"事情", U"买卖", U"主意",
      U"丫头", U"丧气", U"两口", U"东西", U"东家", U"世故", U"不由", U"不在",
      U"下水", U"下巴", U"上头", U"上司", U"丈夫", U"丈人", U"一辈", U"那个",
      U"菩萨", U"父亲", U"母亲", U"咕噜", U"邋遢", U"费用", U"冤家", U"甜头",
      U"介绍", U"荒唐", U"大人", U"泥鳅", U"幸福", U"熟悉", U"计划", U"扑腾",
      U"蜡烛", U"姥爷", U"照顾", U"喉咙", U"吉他", U"弄堂", U"蚂蚱", U"凤凰",
      U"拖沓", U"寒碜", U"糟蹋", U"倒腾", U"报复", U"逻辑", U"盘缠", U"喽啰",
      U"牢骚", U"咖喱", U"扫把", U"惦记"};
  return word.size() >= 2 && words.contains(word.substr(word.size() - 2));
}

// Words that reduplicate or end like a neutral-tone word but keep every tone.
bool IsFullToneWord(std::u32string_view word) {
  static const std::unordered_set<std::u32string_view> words = {
      U"男子", U"女子", U"分子", U"原子",     U"量子", U"莲子",   U"石子",
      U"瓜子", U"电子", U"人人", U"虎虎",     U"幺幺", U"干嘛",   U"学子",
      U"哈哈", U"数数", U"袅袅", U"局地",     U"以下", U"娃哈哈", U"花花草草",
      U"留得", U"耕地", U"想想", U"熙熙",     U"攘攘", U"卵子",   U"死死",
      U"冉冉", U"恳恳", U"佼佼", U"吵吵",     U"打打", U"考考",   U"整整",
      U"莘莘", U"落地", U"算子", U"家家户户", U"青青"};
  return words.contains(word);
}

constexpr std::u32string_view kSentenceFinalParticles =
    U"吧呢哈啊呐噻嘛吖嗨呐哦哒额滴哩哟喽啰耶喔诶";
constexpr std::u32string_view kPrefixesOfGe = U"几有两半多各整每做是";
// Every numeral among the characters a normalized text can hold.
constexpr std::u32string_view kNumerals =
    U"一七万三九二五亖亿什仟仨伍佰億兆兩八六十千卄卅卌叁参參叄四壱壹幺廾廿"
    U"弌弍弎弐拾捌柒漆玖百肆萬貮貳贰阡陆陌陸零";
constexpr size_t kMaxThirdToneMergedCharacters = 3;

bool IsIn(std::u32string_view characters, char32_t character) {
  return characters.find(character) != std::u32string_view::npos;
}

// Attaches 不 to the word after it; a trailing 不 stays an adverb.
std::vector<TaggedWord> MergeBu(const std::vector<TaggedWord> &words) {
  std::vector<TaggedWord> merged_words;
  bool is_after_bu = false;
  for (const TaggedWord &tagged_word : words) {
    std::u32string word =
        is_after_bu ? U"不" + tagged_word.word : tagged_word.word;
    is_after_bu = word == U"不";
    if (!is_after_bu) {
      merged_words.push_back({std::move(word), tagged_word.part_of_speech});
    } else {
    }
  }
  if (is_after_bu) {
    merged_words.push_back({U"不", "d"});
  } else {
  }
  return merged_words;
}

// Joins verb-一-verb reduplications, then attaches a lone 一 to the word after
// it.
std::vector<TaggedWord> MergeYi(const std::vector<TaggedWord> &words) {
  std::vector<TaggedWord> reduplicated_words;
  for (size_t i = 0; i < words.size(); ++i) {
    if (i > 0 && words[i].word == U"一" && i + 1 < words.size() &&
        reduplicated_words.back().word == words[i + 1].word &&
        reduplicated_words.back().part_of_speech == "v" &&
        words[i + 1].part_of_speech == "v") {
      reduplicated_words.back().word += U"一" + words[i + 1].word;
      ++i;
    } else {
      reduplicated_words.push_back(words[i]);
    }
  }
  std::vector<TaggedWord> merged_words;
  for (TaggedWord &tagged_word : reduplicated_words) {
    if (!merged_words.empty() && merged_words.back().word == U"一") {
      merged_words.back().word += tagged_word.word;
    } else {
      merged_words.push_back(std::move(tagged_word));
    }
  }
  return merged_words;
}

std::vector<TaggedWord> MergeReduplication(std::vector<TaggedWord> words) {
  std::vector<TaggedWord> merged_words;
  for (TaggedWord &tagged_word : words) {
    if (!merged_words.empty() && merged_words.back().word == tagged_word.word) {
      merged_words.back().word += tagged_word.word;
    } else {
      merged_words.push_back(std::move(tagged_word));
    }
  }
  return merged_words;
}

// Whether every final is third tone; none when a syllable without a final has
// to be read to tell.
std::optional<bool> AreThirdTones(std::span<const std::string> finals) {
  for (const std::string &final : finals) {
    if (final.empty()) {
      return std::nullopt;
    } else if (final.back() != '3') {
      return false;
    } else {
    }
  }
  return true;
}

// Appends each word that should_merge marks to the one before it.
std::vector<TaggedWord>
MergeIntoPrevious(std::vector<TaggedWord> words,
                  const std::vector<bool> &should_merge) {
  std::vector<TaggedWord> merged_words;
  for (size_t i = 0; i < words.size(); ++i) {
    if (should_merge[i]) {
      merged_words.back().word += words[i].word;
    } else {
      merged_words.push_back(std::move(words[i]));
    }
  }
  return merged_words;
}

// Joins short neighbours whose touching syllables, or all syllables when
// is_whole_word_required, are third tone.
std::vector<TaggedWord> MergeThirdTones(std::vector<TaggedWord> words,
                                        const PinyinDictionary &dictionary,
                                        bool is_whole_word_required) {
  std::vector<std::vector<std::string>> word_finals;
  for (const TaggedWord &tagged_word : words) {
    word_finals.push_back(dictionary.Finals(tagged_word.word));
  }
  std::vector<bool> should_merge(words.size(), false);
  for (size_t i = 1; i < words.size(); ++i) {
    const std::span<const std::string> left(word_finals[i - 1]);
    const std::span<const std::string> right(word_finals[i]);
    std::optional<bool> is_third_tone_junction =
        AreThirdTones(is_whole_word_required ? left : left.last(1));
    if (is_third_tone_junction == true) {
      is_third_tone_junction =
          AreThirdTones(is_whole_word_required ? right : right.first(1));
    } else {
    }
    // Note (XXXXRT666): a syllable without a final, such as 噷, leaves this
    // pass unmerged.
    if (!is_third_tone_junction) {
      return words;
    } else {
    }
    const std::u32string &left_word = words[i - 1].word;
    const bool is_left_reduplicated =
        left_word.size() == 2 && left_word[0] == left_word[1];
    should_merge[i] = *is_third_tone_junction && !should_merge[i - 1] &&
                      !is_left_reduplicated &&
                      left_word.size() + words[i].word.size() <=
                          kMaxThirdToneMergedCharacters;
  }
  return MergeIntoPrevious(std::move(words), should_merge);
}

void ApplyBuSandhi(const std::u32string &word,
                   std::vector<std::string> &finals) {
  if (word.size() == 3 && word[1] == U'不') {
    finals[1].back() = '5';
  } else {
    for (size_t i = 0; i + 1 < word.size(); ++i) {
      if (word[i] == U'不' && finals[i + 1].back() == '4') {
        finals[i].back() = '2';
      } else {
      }
    }
  }
}

void ApplyYiSandhi(const std::u32string &word,
                   std::vector<std::string> &finals) {
  if (word.find_first_not_of(kNumerals) == std::u32string::npos) {
    return;
  } else if (word.size() == 3 && word[1] == U'一' && word[0] == word[2]) {
    finals[1].back() = '5';
  } else if (word.starts_with(U"第一")) {
    finals[1].back() = '1';
  } else {
    for (size_t i = 0; i + 1 < word.size(); ++i) {
      if (word[i] != U'一') {
        continue;
      } else if (finals[i + 1].back() == '4') {
        finals[i].back() = '2';
      } else if (!IsIn(U",.?!", word[i + 1])) {
        finals[i].back() = '4';
      } else {
      }
    }
  }
}

// Neutral tones by reduplication, particles, suffixes and the word list.
void ApplyNeutralTones(const std::u32string &word,
                       const std::string &part_of_speech,
                       std::vector<std::string> &finals) {
  const bool is_full_tone_word = IsFullToneWord(word);
  for (size_t i = 1; i < word.size(); ++i) {
    if (word[i] == word[i - 1] && !is_full_tone_word &&
        (part_of_speech.starts_with('n') || part_of_speech.starts_with('v') ||
         part_of_speech.starts_with('a'))) {
      finals[i].back() = '5';
    } else {
    }
  }
  const auto is_tagged = [&](std::initializer_list<std::string_view> tags) {
    return std::find(tags.begin(), tags.end(), part_of_speech) != tags.end();
  };
  const char32_t last = word.back();
  const bool is_single = word.size() == 1;
  const size_t ge = word.find(U'个');
  if (IsIn(kSentenceFinalParticles, last) || IsIn(U"的地得", last) ||
      (is_single && IsIn(U"了着过", last) && is_tagged({"ul", "uz", "ug"})) ||
      (!is_single && IsIn(U"们子", last) && is_tagged({"r", "n"}) &&
       !is_full_tone_word) ||
      (!is_single && IsIn(U"上下里", last) && is_tagged({"s", "l", "f"})) ||
      (!is_single && IsIn(U"来去", last) &&
       IsIn(U"上下进出回过起开", word[word.size() - 2]))) {
    finals.back().back() = '5';
  } else if (word == U"个" || (ge != std::u32string::npos && ge > 0 &&
                               (IsIn(kNumerals, word[ge - 1]) ||
                                IsIn(kPrefixesOfGe, word[ge - 1])))) {
    finals[ge].back() = '5';
  } else if (EndsWithNeutralToneWord(word)) {
    finals.back().back() = '5';
  } else {
  }
}

// word cut beside its shortest search-mode subword.
std::pair<std::u32string, std::u32string>
SplitWord(const std::u32string &word, const ChineseSegmenter &segmenter) {
  const std::vector<std::u32string> subwords = segmenter.CutForSearch(word);
  const std::u32string &shortest = *std::min_element(
      subwords.begin(), subwords.end(),
      [](const auto &a, const auto &b) { return a.size() < b.size(); });
  if (word.starts_with(shortest)) {
    return {shortest, word.substr(shortest.size())};
  } else {
    return {word.substr(0, word.size() - shortest.size()), shortest};
  }
}

// Third-tone runs of a word of three syllables, the first first_count of them
// its first subword's.
void ApplyThirdToneSandhi(std::span<std::string> finals, size_t first_count) {
  const std::span<std::string> first = finals.first(first_count);
  const std::span<std::string> second = finals.subspan(first_count);
  if (AreThirdTones(finals) == true) {
    // Two plus one (蒙古/包) changes both leading syllables, one plus two
    // (纸/老虎) only the middle.
    if (first_count == 2) {
      finals[0].back() = '2';
      finals[1].back() = '2';
    } else if (first_count == 1) {
      finals[1].back() = '2';
    } else {
    }
    return;
  } else {
  }
  if (first_count == 2 && AreThirdTones(first) == true) {
    first[0].back() = '2';
  } else {
  }
  if (AreThirdTones(second) == true) {
    if (second.size() == 2) {
      second[0].back() = '2';
    } else {
    }
  } else if (second[0].back() == '3' && first.back().back() == '3') {
    first.back().back() = '2';
  } else {
  }
}

} // namespace

std::vector<TaggedWord> MergeForToneSandhi(std::vector<TaggedWord> words,
                                           const PinyinDictionary &dictionary) {
  words = MergeReduplication(MergeYi(MergeBu(words)));
  words = MergeThirdTones(std::move(words), dictionary, true);
  words = MergeThirdTones(std::move(words), dictionary, false);
  std::vector<bool> is_erhua(words.size(), false);
  for (size_t i = 1; i < words.size(); ++i) {
    is_erhua[i] = words[i].word == U"儿";
  }
  return MergeIntoPrevious(std::move(words), is_erhua);
}

std::vector<std::string> ApplyToneSandhi(const std::u32string &word,
                                         const std::string &part_of_speech,
                                         std::vector<std::string> finals,
                                         const ChineseSegmenter &segmenter) {
  if (word.find(U'不') != std::u32string::npos) {
    ApplyBuSandhi(word, finals);
  } else {
  }
  if (word.find(U'一') != std::u32string::npos) {
    ApplyYiSandhi(word, finals);
  } else {
  }
  ApplyNeutralTones(word, part_of_speech, finals);
  // A word of two syllables or fewer has no subword to read on its own.
  if (word.size() > 2) {
    const auto [first_subword, second_subword] = SplitWord(word, segmenter);
    if (EndsWithNeutralToneWord(first_subword)) {
      finals[first_subword.size() - 1].back() = '5';
    } else {
    }
    if (EndsWithNeutralToneWord(second_subword)) {
      finals.back().back() = '5';
    } else {
    }
    if (word.size() == 3) {
      ApplyThirdToneSandhi(finals, first_subword.size());
    } else {
    }
  } else {
  }
  if (word.size() == 2 || word.size() == 4) {
    for (size_t i = 0; i < word.size(); i += 2) {
      if (finals[i].back() == '3' && finals[i + 1].back() == '3') {
        finals[i].back() = '2';
      } else {
      }
    }
  } else {
  }
  return finals;
}

} // namespace gpt_sovits
