// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2021 PaddlePaddle Authors.
#include "gpt_sovits/gpt_sovits_chinese.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <string_view>

#include "common/text.h"
#include "gpt_sovits/gpt_sovits_pattern.h"

namespace gpt_sovits {

namespace {

constexpr char32_t kFullWidthOffset = 0xFEE0;
// The zero of every run of ten Unicode decimal digits but ASCII's, in order.
constexpr char32_t kDigitZeros[] = {
    0x660,   0x6F0,   0x7C0,   0x966,   0x9E6,   0xA66,   0xAE6,   0xB66,
    0xBE6,   0xC66,   0xCE6,   0xD66,   0xDE6,   0xE50,   0xED0,   0xF20,
    0x1040,  0x1090,  0x17E0,  0x1810,  0x1946,  0x19D0,  0x1A80,  0x1A90,
    0x1B50,  0x1BB0,  0x1C40,  0x1C50,  0xA620,  0xA8D0,  0xA900,  0xA9D0,
    0xA9F0,  0xAA50,  0xABF0,  0xFF10,  0x104A0, 0x10D30, 0x11066, 0x110F0,
    0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730,
    0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0,
    0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0,
    0x1E4F0, 0x1E950, 0x1FBF0};
constexpr std::u32string_view kRemovedCharacters =
    U" —《》【】<>{}()（）#&@“”^_|\\";
constexpr std::u32string_view kSentenceEnds = U"\n：、，；。？！,;?!";
// Each superscript and the character at the same place it stands for.
constexpr std::u32string_view kSuperscripts = U"⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ";
constexpr std::string_view kSuperscriptLetters = "0123456789xyn";

constexpr std::array<std::string_view, 10> kDigitWords = {
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九"};
// Place units by how many digits stand below them, the largest first.
constexpr std::pair<size_t, std::string_view> kPlaceUnits[] = {
    {8, "亿"}, {4, "万"}, {3, "千"}, {2, "百"}, {1, "十"}};
// Replaced in this order, so each unit comes before the shorter ones in it.
constexpr std::pair<std::string_view, std::string_view> kMeasureUnits[] = {
    {"cm2", "平方厘米"}, {"cm²", "平方厘米"}, {"cm3", "立方厘米"},
    {"cm³", "立方厘米"}, {"cm", "厘米"},      {"db", "分贝"},
    {"ds", "毫秒"},      {"kg", "千克"},      {"km", "千米"},
    {"m2", "平方米"},    {"m²", "平方米"},    {"m³", "立方米"},
    {"m3", "立方米"},    {"mm", "毫米"},      {"ml", "毫升"},
    {"m", "米"},         {"s", "秒"}};

// What a symbol left after every rule is read as.
std::u32string_view SymbolWords(char32_t symbol) {
  static const std::unordered_map<char32_t, std::u32string_view> words = {
      {U'①', U"一"},     {U'②', U"二"},       {U'③', U"三"},
      {U'④', U"四"},     {U'⑤', U"五"},       {U'⑥', U"六"},
      {U'⑦', U"七"},     {U'⑧', U"八"},       {U'⑨', U"九"},
      {U'⑩', U"十"},     {U'/', U"每"},       {U'+', U"加"},
      {U'-', U"减"},     {U'×', U"乘"},       {U'÷', U"除"},
      {U'=', U"等"},     {U'α', U"阿尔法"},   {U'β', U"贝塔"},
      {U'γ', U"伽玛"},   {U'Γ', U"伽玛"},     {U'δ', U"德尔塔"},
      {U'Δ', U"德尔塔"}, {U'ε', U"艾普西龙"}, {U'ζ', U"捷塔"},
      {U'η', U"依塔"},   {U'θ', U"西塔"},     {U'Θ', U"西塔"},
      {U'ι', U"艾欧塔"}, {U'κ', U"喀帕"},     {U'λ', U"拉姆达"},
      {U'Λ', U"拉姆达"}, {U'μ', U"缪"},       {U'ν', U"拗"},
      {U'ξ', U"克西"},   {U'Ξ', U"克西"},     {U'ο', U"欧米克伦"},
      {U'π', U"派"},     {U'Π', U"派"},       {U'ρ', U"肉"},
      {U'ς', U"西格玛"}, {U'Σ', U"西格玛"},   {U'σ', U"西格玛"},
      {U'τ', U"套"},     {U'υ', U"宇普西龙"}, {U'φ', U"服艾"},
      {U'Φ', U"服艾"},   {U'χ', U"器"},       {U'ψ', U"普赛"},
      {U'Ψ', U"普赛"},   {U'ω', U"欧米伽"},   {U'Ω', U"欧米伽"}};
  const auto found = words.find(symbol);
  return found != words.end() ? found->second : std::u32string_view();
}

std::string_view StripLeadingZeros(std::string_view digits) {
  digits.remove_prefix(std::min(digits.find_first_not_of('0'), digits.size()));
  return digits;
}

// One digit at a time, as in years, serial and phone numbers; phone numbers
// read 1 as 幺.
std::string VerbalizeDigits(std::string_view digits,
                            bool is_one_read_as_yao = false) {
  std::string words;
  for (const char digit : digits) {
    words +=
        digit == '1' && is_one_read_as_yao ? "幺" : kDigitWords[digit - '0'];
  }
  return words;
}

// With place units; zeros above the leading digit read as one 零.
std::string VerbalizePlaceValues(std::string_view digits) {
  const std::string_view significant_digits = StripLeadingZeros(digits);
  if (significant_digits.empty()) {
    return "";
  } else if (significant_digits.size() == 1) {
    return (digits.size() > 1 ? "零" : "") +
           VerbalizeDigits(significant_digits);
  } else {
    const auto unit = std::find_if(
        std::begin(kPlaceUnits), std::end(kPlaceUnits), [&](const auto &entry) {
          return entry.first < significant_digits.size();
        });
    const size_t higher_count = digits.size() - unit->first;
    std::string words = VerbalizePlaceValues(digits.substr(0, higher_count));
    words += unit->second;
    return words + VerbalizePlaceValues(digits.substr(higher_count));
  }
}

// An unsigned integer, such as 105 as 一百零五; 10 to 19 drop the leading 一.
std::string VerbalizeCardinal(std::string_view digits) {
  const std::string_view significant_digits = StripLeadingZeros(digits);
  if (digits.empty()) {
    return "";
  } else if (significant_digits.empty()) {
    return std::string(kDigitWords[0]);
  } else {
    const std::string words = VerbalizePlaceValues(significant_digits);
    return words.starts_with("一十") ? words.substr(kDigitWords[1].size())
                                     : words;
  }
}

// An unsigned decimal, such as 12.50 as 十二点五零; trailing zeros collapse to
// one.
std::string VerbalizeNumber(std::string_view number) {
  const size_t point = number.find('.');
  const std::string integer_words = VerbalizeCardinal(number.substr(0, point));
  if (point == std::string_view::npos) {
    return integer_words;
  } else {
    const std::string_view fraction_digits = number.substr(point + 1);
    const size_t nonzero_count = fraction_digits.find_last_not_of('0') + 1;
    const std::string_view spoken_digits = fraction_digits.substr(
        0, std::min(nonzero_count + 1, fraction_digits.size()));
    return (integer_words.empty() ? std::string(kDigitWords[0])
                                  : integer_words) +
           "点" + VerbalizeDigits(spoken_digits);
  }
}

std::string VerbalizeSignedNumber(std::string_view number) {
  return number.starts_with('-') ? "负" + VerbalizeNumber(number.substr(1))
                                 : VerbalizeNumber(number);
}

// The parts of number between separators, each digit by digit.
std::string VerbalizeParts(std::string_view number, char separator,
                           std::string_view separator_words,
                           bool is_one_read_as_yao) {
  std::string words;
  while (true) {
    const size_t part_end = number.find(separator);
    words += VerbalizeDigits(number.substr(0, part_end), is_one_read_as_yao);
    if (part_end == std::string_view::npos) {
      return words;
    } else {
      words += separator_words;
      number.remove_prefix(part_end + 1);
    }
  }
}

// A nonzero minute or second, its leading zero read as 零.
std::string VerbalizeClockField(std::string_view two_digits) {
  return (two_digits.starts_with('0') ? "零" : "") +
         VerbalizeCardinal(StripLeadingZeros(two_digits));
}

// A clock time such as 8:05:30; minute 30 reads as 半.
std::string VerbalizeClockTime(std::string_view hour, std::string_view minute,
                               std::string_view second) {
  std::string words = VerbalizeCardinal(hour) + "点";
  if (minute == "30") {
    words += "半";
  } else if (minute != "00") {
    words += VerbalizeClockField(minute) + "分";
  } else {
  }
  if (!second.empty() && second != "00") {
    words += VerbalizeClockField(second) + "秒";
  } else {
  }
  return words;
}

std::string ReadDate(const Match &match) {
  std::string words = VerbalizeDigits(match["year"]) + "年";
  if (!match["month"].empty()) {
    words += VerbalizeCardinal(match["month"]) + "月";
  } else {
  }
  words += VerbalizeCardinal(match["day"]);
  words += match["day_suffix"];
  return words;
}

std::string ReadNumericDate(const Match &match) {
  return VerbalizeDigits(match["year"]) + "年" +
         VerbalizeCardinal(match["month"]) + "月" +
         VerbalizeCardinal(match["day"]) + "日";
}

std::string ReadClockTime(const Match &match) {
  return VerbalizeClockTime(match["hour"], match["minute"], match["second"]);
}

std::string ReadClockTimeRange(const Match &match) {
  return ReadClockTime(match) + "至" +
         VerbalizeClockTime(match["end_hour"], match["end_minute"],
                            match["end_second"]);
}

std::string ReadUnitRange(const Match &match) {
  std::string range(match.text());
  return range.replace(range.find('~'), 1, "至");
}

std::string ReadTemperature(const Match &match) {
  return (match["sign"].empty() ? "" : "零下") +
         VerbalizeNumber(match["number"]) +
         (match["unit"] == "摄氏度" ? "摄氏度" : "度");
}

std::string ReadLandlineNumber(const Match &match) {
  return VerbalizeParts(match.text(), '-', "，", true);
}

std::string ReadMobileNumber(const Match &match) {
  const std::string_view number = match.text();
  return VerbalizeDigits(number.substr(number.starts_with('+') ? 1 : 0), true);
}

std::string ReadArithmetic(const Match &match) {
  static const std::unordered_map<std::string_view, std::string_view>
      operator_words = {
          {"+", "加"}, {"-", "减"}, {"×", "乘"}, {"÷", "除"}, {"=", "等于"}};
  std::string words(match["left"]);
  words += operator_words.at(match["operator"]);
  return words.append(match["right"]);
}

std::string ReadSuperscriptPower(const Match &match) {
  std::string words = "的";
  for (const char32_t superscript : omni_common::FromUtf8(match.text())) {
    words += kSuperscriptLetters[kSuperscripts.find(superscript)];
  }
  return words + "次方";
}

std::string ReadFraction(const Match &match) {
  return (match["sign"].empty() ? "" : "负") +
         VerbalizeCardinal(match["denominator"]) + "分之" +
         VerbalizeCardinal(match["numerator"]);
}

std::string ReadPercentage(const Match &match) {
  return (match["sign"].empty() ? "百分之" : "负百分之") +
         VerbalizeNumber(match["number"]);
}

std::string ReadNumberRange(const Match &match) {
  return VerbalizeSignedNumber(match["start"]) + "到" +
         VerbalizeSignedNumber(match["end"]);
}

// A unit already written after the amount replaces the symbol's.
std::string ReadCurrencyAmount(const Match &match) {
  static const std::unordered_map<std::string_view, std::string_view>
      currency_words = {{"¥", "元"},
                        {"￥", "元"},
                        {"$", "美元"},
                        {"€", "欧元"},
                        {"£", "英镑"}};
  const std::string_view unit = match["unit"];
  return VerbalizeNumber(match["number"])
      .append(unit.empty() ? currency_words.at(match["symbol"]) : unit);
}

std::string ReadVersionNumber(const Match &match) {
  return VerbalizeParts(match.text(), '.', "点", false);
}

std::string ReadCountedNumber(const Match &match) {
  std::string words = VerbalizeCardinal(match["digits"]);
  if (words == "二") {
    words = "两";
  } else {
  }
  const std::string_view approximation = match["approximation"];
  words += approximation == "+" ? "多" : approximation;
  return words;
}

std::string ReadSerialNumber(const Match &match) {
  return VerbalizeDigits(match.text(), true);
}

std::string ReadNumber(const Match &match) {
  return VerbalizeSignedNumber(match.text());
}

// A sentence, its digits ASCII, with every number, date, time and unit read
// out. Each rule sees what the rules before it left.
std::string ReadNumbersAndUnits(std::string sentence) {
  // Note (XXXXRT666): no match starts inside a run of digits; the lookbehind
  // only keeps a long run from being scanned again from each of its digits.
  static const std::string integer = R"((?<!\d)\d+)";
  static const std::string decimal = integer + R"((?:\.\d+)?)";
  static const std::string number = "-?" + decimal + R"(|\.\d+)";
  static const std::string temperature_unit = "°C|℃|度|摄氏度";
  static const std::string range_unit = [] {
    std::string units = "%|" + temperature_unit;
    for (const auto &[symbol, words] : kMeasureUnits) {
      units.append("|").append(symbol);
    }
    return units;
  }();
  static const std::string superscript = "[⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]";
  static const std::string operand = "-?" + decimal + superscript +
                                     R"(*|\.\d+)" + superscript + "*|[A-Za-z]" +
                                     superscript + "*";
  static const std::string clock_time =
      R"((?<hour>[01]?[0-9]|2[0-3]):(?<minute>[0-5][0-9]))"
      R"((?::(?<second>[0-5][0-9]))?)";
  // What follows a count; a longer unit starting with one of these characters
  // is covered by it.
  static const std::string measure_word =
      "[处台架枚趟幅平方堵间床株批项例列篇栋注亩封艘把目套段人所朵匹张座回场尾"
      "条个首阙阵网炮顶丘棵只支袭辆挑担颗壳窠曲墙群腔砣客贯扎捆刀令打手罗坡山岭"
      "江溪钟队单双对出口头脚板跳枝件贴针线管名位身堂课本页家户层丝毫厘分钱两斤"
      "铢石钧锱忽寸尺丈里寻常铺程米撮勺合升斗盘碗碟叠桶笼盆盒杯斛锅簋篮罐瓶壶卮"
      "盏箩箱煲啖袋钵年月日季刻时周天秒旬纪岁世更夜春夏秋冬代伏辈丸泡粒幢堆根道"
      "面片块元亿万千百吨角毛]|微克|公分|微米|小时|美元|十吨";

  static const std::pair<Pattern, Pattern::Reader> date_and_time_rules[] = {
      {Pattern(R"((?<year>\d{4}|\d{2})年(?:(?<month>0?[1-9]|1[0-2])月)?)"
               R"((?:(?<day>0?[1-9]|[12][0-9]|30|31)(?<day_suffix>[日号]))?)"),
       ReadDate},
      {Pattern(R"((?<year>\d{4})(?<separator>[-/.])(?<month>0[1-9]|1[012]))"
               R"(\k<separator>(?<day>0[1-9]|[12][0-9]|3[01]))"),
       ReadNumericDate},
      {Pattern(clock_time +
               R"([~-](?<end_hour>[01]?[0-9]|2[0-3]):(?<end_minute>[0-5][0-9]))"
               R"((?::(?<end_second>[0-5][0-9]))?)"),
       ReadClockTimeRange},
      {Pattern(clock_time), ReadClockTime},
      {Pattern("(?:" + number + ")(?:" + range_unit + ")~(?:" + number +
               ")(?:" + range_unit + ")"),
       ReadUnitRange},
      {Pattern("(?<sign>-?)(?<number>" + decimal + ")(?<unit>" +
               temperature_unit + ")"),
       ReadTemperature}};
  static const std::pair<Pattern, Pattern::Reader> phone_number_rules[] = {
      {Pattern(R"((?<!\d)(?:0(?:10|2[1-3]|[3-9]\d{2})-?)?[1-9]\d{6,7}(?!\d))"),
       ReadLandlineNumber},
      {Pattern(R"(400-?\d{3}-?\d{4})"), ReadLandlineNumber}};
  static const Pattern arithmetic(
      "(?<left>" + operand + ")(?<operator>[-+×÷=])(?<right>" + operand + ")");
  static const std::pair<Pattern, Pattern::Reader> number_rules[] = {
      {Pattern(superscript + "+"), ReadSuperscriptPower},
      {Pattern("(?<sign>-?)(?<numerator>" + integer +
               R"()/(?<denominator>\d+))"),
       ReadFraction},
      {Pattern("(?<sign>-?)(?<number>" + decimal + ")%"), ReadPercentage},
      {Pattern(R"((?<!\d)(?:\+?86)?1(?:[38]\d|5[0-35-9]|7[678]|9[89])\d{8})"
               R"((?!\d))"),
       ReadMobileNumber},
      {Pattern(R"((?<![\d+\-×÷=])(?<start>-?\d+(?:\.\d+)?)[-~])"
               R"((?<end>-?\d+(?:\.\d+)?)(?![\d+\-×÷=]))"),
       ReadNumberRange},
      {Pattern(R"((?<symbol>[¥￥$€£])(?<number>\d+(?:\.\d+)?))"
               R"((?<unit>元|块|美元|欧元|英镑)?)"),
       ReadCurrencyAmount},
      {Pattern(R"(-\d+)"), ReadNumber},
      {Pattern(integer + R"((?:\.\d+){2,})"), ReadVersionNumber},
      {Pattern("-?" + integer + R"(\.\d+|\.\d+)"), ReadNumber},
      {Pattern("(?<digits>" + integer +
               ")(?<approximation>[多余几+])?(?=" + measure_word + ")"),
       ReadCountedNumber},
      {Pattern(R"(\d{3,})"), ReadSerialNumber},
      {Pattern(number), ReadNumber}};

  for (const auto &[pattern, read] : date_and_time_rules) {
    sentence = pattern.Replace(sentence, read);
  }
  for (const auto &[symbol, words] : kMeasureUnits) {
    for (size_t position = sentence.find(symbol); position != std::string::npos;
         position = sentence.find(symbol, position + words.size())) {
      sentence.replace(position, symbol.size(), words);
    }
  }
  for (const auto &[pattern, read] : phone_number_rules) {
    sentence = pattern.Replace(sentence, read);
  }
  // Note (XXXXRT666): chained operators share operands, so one pass reads
  // every other operator.
  std::string previous_sentence;
  do {
    previous_sentence = sentence;
    sentence = arithmetic.Replace(sentence, ReadArithmetic);
  } while (sentence != previous_sentence);
  for (const auto &[pattern, read] : number_rules) {
    sentence = pattern.Replace(sentence, read);
  }
  return sentence;
}

// text without kRemovedCharacters, cut after every sentence end and line
// break, each piece stripped.
std::vector<std::u32string> SplitAtSentenceEnds(std::u32string text) {
  std::erase_if(text, [](char32_t character) {
    return kRemovedCharacters.find(character) != std::u32string_view::npos;
  });
  std::vector<std::u32string> sentences;
  size_t begin = 0;
  while (begin < text.size()) {
    size_t end =
        std::min(text.find_first_of(kSentenceEnds, begin), text.size() - 1) + 1;
    // A closing quote belongs to the sentence it ends.
    if (text[end - 1] != U'\n' && end < text.size() && text[end] == U'’') {
      ++end;
    } else {
    }
    const size_t next_begin = end;
    while (begin < end && omni_common::IsUnicodeSpace(text[begin]))
      ++begin;
    while (begin < end && omni_common::IsUnicodeSpace(text[end - 1]))
      --end;
    if (begin < end) {
      sentences.push_back(text.substr(begin, end - begin));
    } else {
    }
    begin = next_begin;
  }
  return sentences;
}

// Full-width letters and every script's decimal digits as ASCII.
char32_t FoldToAscii(char32_t character) {
  const char32_t half_width = character - kFullWidthOffset;
  if ((half_width >= U'A' && half_width <= U'Z') ||
      (half_width >= U'a' && half_width <= U'z')) {
    return half_width;
  } else {
  }
  const auto next_zero = std::upper_bound(std::begin(kDigitZeros),
                                          std::end(kDigitZeros), character);
  if (next_zero != std::begin(kDigitZeros) && character - next_zero[-1] < 10) {
    return U'0' + (character - next_zero[-1]);
  } else {
    return character;
  }
}

} // namespace

std::vector<std::u32string>
NormalizeChineseSentences(const std::u32string &text,
                          const PinyinDictionary &dictionary) {
  std::vector<std::u32string> sentences = SplitAtSentenceEnds(text);
  for (std::u32string &sentence : sentences) {
    sentence = dictionary.Simplified(sentence);
    std::transform(sentence.begin(), sentence.end(), sentence.begin(),
                   FoldToAscii);
    // Every rule needs a digit, a Latin letter or a superscript.
    if (std::any_of(sentence.begin(), sentence.end(), [](char32_t character) {
          return (character >= U'0' && character <= U'9') ||
                 (character >= U'A' && character <= U'Z') ||
                 (character >= U'a' && character <= U'z') ||
                 kSuperscripts.find(character) != std::u32string_view::npos;
        })) {
      sentence = omni_common::FromUtf8(
          ReadNumbersAndUnits(omni_common::ToUtf8(sentence)));
    } else {
    }
    std::u32string spoken;
    for (const char32_t character : sentence) {
      const std::u32string_view words = SymbolWords(character);
      if (words.empty()) {
        spoken.push_back(character);
      } else {
        spoken += words;
      }
    }
    sentence = std::move(spoken);
  }
  return sentences;
}

} // namespace gpt_sovits
