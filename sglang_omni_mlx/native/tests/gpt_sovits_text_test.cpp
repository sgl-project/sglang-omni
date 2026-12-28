// SPDX-License-Identifier: Apache-2.0
// The GPT-SoVITS text frontend up to its models: every expected value is what
// the PyTorch server reads, but for the limits only this server has. The
// argument is the directory of dictionaries the build writes,
// gpt_sovits_text_data.
#include "gpt_sovits/gpt_sovits_text.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/text.h"

namespace {

using Cases = std::vector<std::pair<std::string, std::string>>;

constexpr gpt_sovits::TextLanguage kChinese =
    gpt_sovits::TextLanguage::kChinese;
constexpr gpt_sovits::TextLanguage kEnglish =
    gpt_sovits::TextLanguage::kEnglish;

std::string Repeat(std::string_view text, size_t count) {
  std::string repeated;
  for (size_t i = 0; i < count; ++i) {
    repeated += text;
  }
  return repeated;
}

void Append(std::string &list, std::string_view separator,
            std::string_view item) {
  list.append(list.empty() ? "" : separator).append(item);
}

// Compares read(input) with the expected text of every case.
template <typename Read>
void RequireReadings(std::string_view name, const Cases &cases, Read read) {
  for (const auto &[input, expected] : cases) {
    const std::string actual = read(input);
    if (actual != expected) {
      throw std::runtime_error(std::string(name) + " of [" + input +
                               "] must be [" + expected + "], not [" + actual +
                               "]");
    } else {
    }
  }
}

// Requires std::invalid_argument with a message that starts as given.
template <typename Read>
void RequireRejected(std::string_view name, std::string_view message_start,
                     Read read) {
  std::string message = "nothing";
  try {
    read();
  } catch (const std::invalid_argument &error) {
    message = error.what();
  }
  if (!message.starts_with(message_start)) {
    throw std::runtime_error(std::string(name) + " must be rejected with [" +
                             std::string(message_start) + "], not [" + message +
                             "]");
  } else {
  }
}

std::string JoinedSentences(const std::string &text) {
  std::string joined;
  for (const std::string &sentence : gpt_sovits::SplitSentences(text)) {
    Append(joined, "|", sentence);
  }
  return joined;
}

void TestSplitSentences() {
  const std::string comma_clause = Repeat("甲", 24) + "，";
  RequireReadings(
      "SplitSentences",
      {{"先听，别急。再说！\n\n第三句？", "先听，别急。再说！|第三句？"},
       {"Dr. Green paid 3.50. Really?! Yes.",
        "Dr. Green paid 3.50. Really?! Yes."},
       {"我们下午三点去找Dr. Green检查一下牙齿。",
        "我们下午三点去找Dr. Green检查一下牙齿。"},
       {"打开 example.org 试试。版本 1.2.3 已更新！",
        "打开 example.org 试试。|版本 1.2.3 已更新！"},
       {"她轻声说“早上好呀！今天的天气真好！”然后她就离开了。",
        "她轻声说“早上好呀！今天的天气真好！”|然后她就离开了。"},
       {"第一行\r\n？？？\n第二行\r第三行", "第一行|第二行|第三行"},
       {"早！好呀。今天准备去哪里？傍晚我们去公园。",
        "早！好呀。今天准备去哪里？|傍晚我们去公园。"},
       // 48 units fit one sentence, 49 are cut at the pause.
       {comma_clause + Repeat("乙", 24) + "。",
        comma_clause + Repeat("乙", 24) + "。"},
       {comma_clause + Repeat("乙", 25) + "。",
        comma_clause + "|" + Repeat("乙", 25) + "。"},
       // Without a pause the cut falls between words, never inside a number.
       {Repeat("甲", 48) + "1,200.50" + Repeat("乙", 49) + "。",
        Repeat("甲", 48) + "1,200.50|" + Repeat("乙", 49) + "。"}},
      JoinedSentences);
  JoinedSentences(Repeat("好", 10000));
  RequireRejected("10001 characters", "Text is longer than 10000 characters",
                  [] { JoinedSentences(Repeat("好", 10001)); });
  RequireRejected("empty text", "Text is empty", [] { JoinedSentences(" "); });
  RequireRejected("punctuation", "Text has nothing to speak",
                  [] { JoinedSentences("。。。"); });
}

void TestPrepareTargetText() {
  RequireReadings(
      "PrepareTargetText in Chinese",
      {{"今天天气很好", "今天天气很好。"},
       {"你好", "。你好。"},
       {"好的…", "。好的…"},
       {"第一行很长的句子\n\n？？\n第二行", "第一行很长的句子。 第二行。"},
       {Repeat("你", 509), Repeat("你", 509) + "。"}},
      [](const std::string &text) {
        return gpt_sovits::PrepareTargetText(text, kChinese);
      });
  RequireReadings("PrepareTargetText in English",
                  {{"Hello world", "Hello world."},
                   {"Wait!!! What?? Really...", "Wait! What? Really."}},
                  [](const std::string &text) {
                    return gpt_sovits::PrepareTargetText(text, kEnglish);
                  });
  const auto prepare = [](const std::string &text) {
    return [text] { gpt_sovits::PrepareTargetText(text, kChinese); };
  };
  RequireRejected("a closed sentence of 511 characters",
                  "Text is longer than 510 characters",
                  prepare(Repeat("你", 510)));
  RequireRejected("line breaks", "Text is empty", prepare("\n\n"));
  RequireRejected("punctuation", "Text has nothing to speak", prepare("!!!"));
  RequireRejected("hangul", "Japanese and Korean text", prepare("你好안녕"));
  RequireRejected("half-width kana", "Japanese and Korean text",
                  prepare("这是ｱ"));

  // A stream sends the first sentence's audio before the second is read, so
  // preparing has to reject the second.
  const std::vector<std::string> sentences = gpt_sovits::SplitSentences(
      "今天我们学一个词。它的日语是「ありがとう」。");
  if (sentences.size() != 2) {
    throw std::runtime_error("the kana must be in a sentence of its own");
  } else {
    gpt_sovits::PrepareTargetText(sentences[0], kChinese);
    RequireRejected("kana in a later sentence", "Japanese and Korean text",
                    prepare(sentences[1]));
  }
}

void TestPreparePromptText() {
  RequireReadings("PreparePromptText",
                  {{"今天天气很好", "今天天气很好。"},
                   {"How are you?", "How are you?"},
                   {"\n今天天气很好：\n", "今天天气很好："},
                   {Repeat("你", 509), Repeat("你", 509) + "。"},
                   {Repeat("a", 509) + ".", Repeat("a", 509) + "."}},
                  gpt_sovits::PreparePromptText);
  const auto prepare = [](const std::string &text) {
    return [text] { gpt_sovits::PreparePromptText(text); };
  };
  RequireRejected("a closed transcript of 511 characters",
                  "ref_text must be at most 510 characters",
                  prepare(Repeat("你", 510)));
  RequireRejected("an empty transcript", "Prompt text is empty", prepare("\n"));
  RequireRejected("kana", "Japanese and Korean text", prepare("东京の天气"));
}

void TestNormalizeEnglish() {
  RequireReadings(
      "NormalizeEnglish",
      {{"I paid $6.24 for 3 apples.",
        "I paid six dollars and twenty-four cents for three apples."},
       {"£1 or $0.01?", "one pound or one cent?"},
       {"It opens at 8:05 and closes at 13:00.",
        "It opens at eight oh five and closes at thirteen hundred."},
       {"1 + 2 + 3 = 6", "one plus two plus three Equals six"},
       {"a 12 - 3 b", "a twelve minus three b"},
       {"-5 is 3.14 less.", "negative five is three point one four less."},
       {"The 1990s ended in 1999, not 2005.",
        "The nineteen ninetys ended in nineteen ninety-nine, not two thousand "
        "five."},
       {"Add 1,200,000 and 3/4 of the 21st.",
        "Add one million, two hundred thousand and three fourths of the "
        "twenty-first."},
       {"It is 25°C, 5km away; 50% done.",
        "It is twenty-five degrees celsius, five kilometers away, fifty "
        "percent done."},
       {"e.g. the NASA café，ok", "for example the N A S A cafe,ok"},
       {"It’s 7s long", "It's seven seconds long"}},
      gpt_sovits::NormalizeEnglish);
  gpt_sovits::NormalizeEnglish(Repeat("1", 36));
  RequireRejected("a number of 37 digits",
                  "Text has a number of more than 36 digits",
                  [] { gpt_sovits::NormalizeEnglish(Repeat("1", 37)); });
}

void TestNormalizeChinese(const gpt_sovits::PinyinDictionary &dictionary) {
  RequireReadings(
      "NormalizeChineseSentences",
      {{"2024年5月18日，他花了3.5元买了2个苹果。",
        "二零二四年五月十八日，|他花了三点五元买了两个苹果。"},
       {"2024-05-18", "二零二四年五月十八日"},
       {"会议8:05开始，13:30结束！", "会议八点零五分开始，|十三点半结束！"},
       {"3:15~4:30", "三点十五分至四点半"},
       {"比上个月便宜了30%", "比上个月便宜了百分之三十"},
       {"温度为37.5°C，昨天-5度", "温度为三十七点五度，|昨天零下五度"},
       {"打13812345678或010-12345678",
        "打幺三八幺二三四五六七八或零幺零，幺二三四五六七八"},
       {"1+2=3", "一加二等于三"},
       {"版本1.2.3，共1/3", "版本一点二点三，|共三分之一"},
       {"面积5m²，x²+α", "面积五平方米，|x的二次方加阿尔法"},
       {"这台电脑售价¥6999", "这台电脑售价六千九百九十九元"},
       {"100多个，2斤", "一百多个，|两斤"},
       {"他說這個銀行10086", "他说这个银行幺零零八六"},
       {"１２３人", "一百二十三人"}},
      [&](const std::string &text) {
        std::string joined;
        for (const std::u32string &sentence :
             gpt_sovits::NormalizeChineseSentences(omni_common::FromUtf8(text),
                                                   dictionary)) {
          Append(joined, "|", omni_common::ToUtf8(sentence));
        }
        return joined;
      });
}

void TestConversions(const gpt_sovits::PinyinDictionary &dictionary) {
  RequireReadings(
      "Simplified",
      {{"憂鬱的臺灣烏龜", "忧郁的台湾乌龟"}, {"乾隆喜歡乾燥", "乾隆喜欢干燥"}},
      [&](const std::string &text) {
        return omni_common::ToUtf8(
            dictionary.Simplified(omni_common::FromUtf8(text)));
      });
  RequireReadings("Traditional",
                  {{"头发里面", "頭髮裡面"}, {"发展为群众", "發展為群眾"}},
                  [&](const std::string &text) {
                    return omni_common::ToUtf8(
                        dictionary.Traditional(omni_common::FromUtf8(text)));
                  });
}

void TestSegmenter(const gpt_sovits::ChineseSegmenter &segmenter) {
  RequireReadings(
      "CutTagged",
      {{"银行行长说,", "银行行长/n 说/v ,/x"},
       {"给你买纸老虎", "给/p 你/r 买/v 纸老虎/n"},
       // No dictionary word covers the name, so the tag model cuts it.
       {"鞠婧祎来了", "鞠/nr 婧/g 祎/zg 来/v 了/ul"}},
      [&](const std::string &text) {
        std::string joined;
        for (const auto &[word, part_of_speech] :
             segmenter.CutTagged(omni_common::FromUtf8(text))) {
          Append(joined, " ", omni_common::ToUtf8(word) + "/" + part_of_speech);
        }
        return joined;
      });
  RequireReadings("CutForSearch",
                  {{"中华人民共和国", "中华/华人/人民/共和/共和国/"
                                      "中华人民共和国"},
                   {"鞠婧祎在", "鞠婧/祎/在"},
                   {"一不.", "一/不/."},
                   {"一不,", "一/不/,"}},
                  [&](const std::string &text) {
                    std::string joined;
                    for (const std::u32string &word :
                         segmenter.CutForSearch(omni_common::FromUtf8(text))) {
                      Append(joined, "/", omni_common::ToUtf8(word));
                    }
                    return joined;
                  });
}

void TestFinals(const gpt_sovits::PinyinDictionary &dictionary) {
  RequireReadings("Finals",
                  {{"重庆银行", "ong2 ing4 in2 ang2"},
                   {"石头", "i2 ou5"},
                   // Text that ends inside a longer phrase, here 一块石头落地,
                   // is read character by character.
                   {"一块石头", "i1 uai4 i2 ou2"},
                   {"绿,好", "v4 , ao3"}},
                  [&](const std::string &text) {
                    std::string joined;
                    for (const std::string &final :
                         dictionary.Finals(omni_common::FromUtf8(text))) {
                      Append(joined, " ", final);
                    }
                    return joined;
                  });
}

// The words tone sandhi reads together and their finals after it.
void TestToneSandhi(const gpt_sovits::ChineseSegmenter &segmenter,
                    const gpt_sovits::PinyinDictionary &dictionary) {
  RequireReadings(
      "tone sandhi",
      {{"我不去", "我 uo3|不去 u2 v4"},
       {"好不好", "好不好 ao3 u5 ao3"},
       {"一天", "一天 i4 ian1"},
       {"一个人", "一个 i2 e5|人 en2"},
       {"第一次", "第一次 i4 i1 i4"},
       {"看一看", "看一看 an4 i5 an4"},
       {"二十一", "二十一 er4 i2 i1"},
       {"一不.", "一不. i4 u5 ."},
       {"一不,", "一不, i4 u5 ,"},
       {"一不…", "一不… i4 u5 …"},
       // The full stop has the models cut the two characters before it.
       {"负一.", "负一 u4 i1|. ."},
       {"负一,", "负 u4|一, i1 ,"},
       {"给你买纸老虎", "给你买 ei3 i2 ai3|纸老虎 i3 ao2 u3"},
       {"蒙古包", "蒙古包 eng2 u3 ao1"},
       {"买五把雨伞", "买五把 ai3 u2 a3|雨伞 v2 an3"},
       {"几个朋友", "几个 i3 e5|朋友 eng2 iou5"},
       {"孩子跑过来", "孩子 ai2 i5|跑过来 ao3 uo4 ai5"},
       {"走走儿", "走走儿 ou3 ou5 er2"}},
      [&](const std::string &text) {
        std::string joined;
        for (const auto &[word, part_of_speech] :
             gpt_sovits::MergeForToneSandhi(
                 segmenter.CutTagged(omni_common::FromUtf8(text)),
                 dictionary)) {
          std::string reading = omni_common::ToUtf8(word);
          for (const std::string &final : gpt_sovits::ApplyToneSandhi(
                   word, part_of_speech, dictionary.Finals(word), segmenter)) {
            Append(reading, " ", final);
          }
          Append(joined, "|", reading);
        }
        return joined;
      });
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: gpt_sovits_text_test <gpt_sovits_text_data>\n";
    return 2;
  } else {
  }
  try {
    TestSplitSentences();
    TestPrepareTargetText();
    TestPreparePromptText();
    TestNormalizeEnglish();
    const gpt_sovits::PinyinDictionary dictionary(argv[1]);
    const gpt_sovits::ChineseSegmenter segmenter(argv[1]);
    TestConversions(dictionary);
    TestNormalizeChinese(dictionary);
    TestSegmenter(segmenter);
    TestFinals(dictionary);
    TestToneSandhi(segmenter, dictionary);
    std::cout << "GPT-SoVITS text tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
