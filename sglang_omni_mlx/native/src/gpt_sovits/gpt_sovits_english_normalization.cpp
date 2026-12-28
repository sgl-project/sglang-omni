// SPDX-License-Identifier: Apache-2.0
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "gpt_sovits/gpt_sovits_english.h"
#include "gpt_sovits/gpt_sovits_pattern.h"

namespace gpt_sovits {

namespace {

constexpr std::string_view kUnitWords[] = {
    "zero",    "one",     "two",       "three",    "four",
    "five",    "six",     "seven",     "eight",    "nine",
    "ten",     "eleven",  "twelve",    "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
constexpr std::string_view kTensWords[] = {
    "",      "",      "twenty",  "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety"};
// Scales of each group of three digits from the right.
constexpr std::string_view kScaleWords[] = {"",
                                            " thousand",
                                            " million",
                                            " billion",
                                            " trillion",
                                            " quadrillion",
                                            " quintillion",
                                            " sextillion",
                                            " septillion",
                                            " octillion",
                                            " nonillion",
                                            " decillion"};
constexpr size_t kMaxNumberDigits = 3 * std::size(kScaleWords);
// Endings of number words whose ordinal is not the word and th.
constexpr std::pair<std::string_view, std::string_view> kOrdinalEndings[] = {
    {"ty", "tieth"},    {"one", "first"},     {"two", "second"},
    {"three", "third"}, {"five", "fifth"},    {"eight", "eighth"},
    {"nine", "ninth"},  {"twelve", "twelfth"}};

// Digits without leading zeros; zero is one 0.
std::string_view StripLeadingZeros(std::string_view digits) {
  const size_t first = digits.find_first_not_of('0');
  return digits.substr(std::min(first, digits.size() - 1));
}

// 0 to 99.
std::string TwoDigitWords(int number) {
  if (number < 20) {
    return std::string(kUnitWords[number]);
  } else {
    std::string words(kTensWords[number / 10]);
    if (number % 10 != 0) {
      words.append("-").append(kUnitWords[number % 10]);
    } else {
    }
    return words;
  }
}

// 1 to 999, and_word between the hundreds and the rest.
std::string ThreeDigitWords(int number, std::string_view and_word) {
  if (number < 100) {
    return TwoDigitWords(number);
  } else {
    std::string words(kUnitWords[number / 100]);
    words += " hundred";
    if (number % 100 != 0) {
      words.append(and_word).append(TwoDigitWords(number % 100));
    } else {
    }
    return words;
  }
}

// An integer of any length, as in "one million, two hundred and five".
// and_word, " and " or only a space, also joins a last group under 100.
std::string CardinalWords(std::string_view digits, std::string_view and_word) {
  digits = StripLeadingZeros(digits);
  if (digits == "0") {
    return std::string(kUnitWords[0]);
  } else if (digits.size() > kMaxNumberDigits) {
    throw std::invalid_argument("Text has a number of more than " +
                                std::to_string(kMaxNumberDigits) + " digits");
  } else {
  }
  std::string words;
  size_t group_begin = 0;
  for (size_t scale = (digits.size() - 1) / 3 + 1; scale-- > 0;) {
    const size_t group_end = digits.size() - 3 * scale;
    const int group = std::stoi(
        std::string(digits.substr(group_begin, group_end - group_begin)));
    group_begin = group_end;
    if (group == 0) {
      continue;
    } else if (words.empty()) {
    } else if (scale == 0 && group < 100) {
      words += and_word;
    } else {
      words += ", ";
    }
    words.append(ThreeDigitWords(group, and_word)).append(kScaleWords[scale]);
  }
  return words;
}

std::string OrdinalWords(std::string cardinal_words) {
  for (const auto &[ending, ordinal_ending] : kOrdinalEndings) {
    if (cardinal_words.ends_with(ending)) {
      cardinal_words.resize(cardinal_words.size() - ending.size());
      return cardinal_words.append(ordinal_ending);
    } else {
    }
  }
  return cardinal_words + "th";
}

std::string ReadPunctuation(const Match &match) {
  static const std::unordered_map<std::string_view, std::string_view>
      replacements = {{";", ","},  {"；", ","}, {":", ","},
                      {"：", ","}, {"，", ","}, {"’", "'"},
                      {"。", "."}, {"！", "!"}, {"？", "?"}};
  return std::string(replacements.at(match.text()));
}

std::string ReadArithmetic(const Match &match) {
  static const std::unordered_map<std::string_view, std::string_view>
      operator_words = {{"+", " plus "},
                        {"-", " minus "},
                        {"×", " times "},
                        {"÷", " divided by "},
                        {"=", " Equals "}};
  return std::string(match["left"])
      .append(operator_words.at(match["operator"]))
      .append(match["right"]);
}

std::string ReadNegativeInteger(const Match &match) {
  return std::string("negative ").append(match["digits"]);
}

std::string RemoveCommas(const Match &match) {
  std::string digits(match.text());
  std::erase(digits, ',');
  return digits;
}

// H:MM as written; an am or pm after it stays in the text.
std::string ReadTime(const Match &match) {
  const int hour = std::stoi(std::string(match["hour"]));
  const int minute = std::stoi(std::string(match["minute"]));
  const std::string hour_words = TwoDigitWords(hour);
  if (minute == 0) {
    return hour_words + (hour <= 12 ? " o'clock" : " hundred");
  } else {
    return hour_words + (minute < 10 ? " oh " : " ") + TwoDigitWords(minute);
  }
}

// The number stays in digits for the rules after this one.
std::string ReadMeasurement(const Match &match) {
  static const std::unordered_map<std::string_view,
                                  std::pair<std::string_view, std::string_view>>
      unit_names = {{"m", {" meter", " meters"}},
                    {"km", {" kilometer", " kilometers"}},
                    {"ft", {" feet", " feet"}},
                    {"L", {" liter", " liters"}},
                    {"tbsp", {" tablespoon", " tablespoons"}},
                    {"tsp", {" teaspoon", " teaspoons"}},
                    {"h", {" hour", " hours"}},
                    {"min", {" minute", " minutes"}},
                    {"s", {" second", " seconds"}},
                    {"°C", {" degree celsius", " degrees celsius"}},
                    {"°F", {" degree fahrenheit", " degrees fahrenheit"}}};
  const std::string_view quantity = match["quantity"];
  const auto &[singular, plural] = unit_names.at(match["unit"]);
  return std::string(quantity).append(
      StripLeadingZeros(quantity) == "1" ? singular : plural);
}

struct CurrencyNames {
  std::string_view unit;
  std::string_view units;
  std::string_view subunit;
  std::string_view subunits;
};
constexpr CurrencyNames kPoundNames = {" pound", " pounds", " penny", " pence"};
constexpr CurrencyNames kDollarNames = {" dollar", " dollars", " cent",
                                        " cents"};

// An amount such as 6.24 in units and subunits, its numbers left in digits
// for the rules after this one.
std::string ReadAmount(std::string_view amount, const CurrencyNames &names) {
  std::string digits(amount);
  std::erase(digits, ',');
  const size_t point = digits.find('.');
  if (point != digits.rfind('.')) {
    return std::string(amount).append(names.units);
  } else {
  }
  const std::string units(StripLeadingZeros("0" + digits.substr(0, point)));
  std::string subunits =
      point == std::string::npos ? "" : digits.substr(point + 1);
  subunits.append(subunits.size() < 2 ? 2 - subunits.size() : 0, '0');
  subunits = StripLeadingZeros(subunits);
  const std::string unit_words =
      units + std::string(units == "1" ? names.unit : names.units);
  const std::string subunit_words =
      subunits + std::string(subunits == "1" ? names.subunit : names.subunits);
  if (units != "0" && subunits != "0") {
    return unit_words + " and " + subunit_words;
  } else if (units != "0") {
    return unit_words;
  } else if (subunits != "0") {
    return subunit_words;
  } else {
    return std::string(kUnitWords[0]).append(names.units);
  }
}

std::string ReadPounds(const Match &match) {
  return ReadAmount(match["amount"], kPoundNames);
}

std::string ReadDollars(const Match &match) {
  return ReadAmount(match["amount"], kDollarNames);
}

std::string ReadDecimal(const Match &match) {
  std::string words(match["whole"]);
  words += " point";
  for (const char digit : match["fraction"]) {
    words.append(" ").push_back(digit);
  }
  return words;
}

std::string ReadFraction(const Match &match) {
  const std::string_view numerator = StripLeadingZeros(match["numerator"]);
  const std::string_view denominator = StripLeadingZeros(match["denominator"]);
  const std::string words = CardinalWords(numerator, " and ");
  if (denominator == "2") {
    return words + (numerator == "1" ? " half" : " halves");
  } else if (denominator == "1") {
    return words;
  } else {
    return words + " " + OrdinalWords(CardinalWords(denominator, " and ")) +
           (numerator == "0" || numerator == "1" ? "" : "s");
  }
}

std::string ReadOrdinal(const Match &match) {
  return OrdinalWords(CardinalWords(match["digits"], " and "));
}

// 1001 to 2999 read as years, other numbers as cardinals.
std::string ReadNumber(const Match &match) {
  const std::string_view digits = StripLeadingZeros(match.text());
  const int number = digits.size() == 4 ? std::stoi(std::string(digits)) : 0;
  if (number <= 1000 || number >= 3000 || number == 2000) {
    return CardinalWords(digits, " ");
  } else if (number % 100 == 0) {
    return TwoDigitWords(number / 100) + " hundred";
  } else if (number > 2000 && number < 2010) {
    return "two thousand " + TwoDigitWords(number % 100);
  } else {
    return TwoDigitWords(number / 100) + (number % 100 < 10 ? " oh " : " ") +
           TwoDigitWords(number % 100);
  }
}

// text with each letter's accents removed and every other character outside
// ASCII dropped.
std::string FoldToAscii(const std::string &text) {
  if (std::all_of(text.begin(), text.end(), [](char byte) {
        return static_cast<unsigned char>(byte) < 0x80;
      })) {
    return text;
  } else {
  }
  const CFStringRef source = CFStringCreateWithBytes(
      kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(text.data()),
      static_cast<CFIndex>(text.size()), kCFStringEncodingUTF8, false);
  if (source == nullptr) {
    throw std::invalid_argument("Text is not valid UTF-8");
  } else {
  }
  const CFMutableStringRef decomposed =
      CFStringCreateMutableCopy(kCFAllocatorDefault, 0, source);
  CFRelease(source);
  CFStringNormalize(decomposed, kCFStringNormalizationFormD);
  std::u16string characters(static_cast<size_t>(CFStringGetLength(decomposed)),
                            u'\0');
  CFStringGetCharacters(decomposed,
                        CFRangeMake(0, CFStringGetLength(decomposed)),
                        reinterpret_cast<UniChar *>(characters.data()));
  CFRelease(decomposed);
  std::string folded;
  for (const char16_t character : characters) {
    if (character < 0x80) {
      folded.push_back(static_cast<char>(character));
    } else {
    }
  }
  return folded;
}

bool IsPauseMark(char character) {
  return std::string_view("!?,.-").find(character) != std::string_view::npos;
}

// ASCII text cut to letters, spaces and ' . , ? ! -, with a space before each
// capital inside a word so that acronyms are spelled out, and punctuation
// that follows punctuation or a space dropped.
std::string CleanText(const std::string &text) {
  static const Pattern that_is(R"((?i)i\.e\.)");
  static const Pattern for_example(R"((?i)e\.g\.)");
  std::string allowed_text;
  for (const char character : text) {
    if (character == '%') {
      allowed_text += " percent";
    } else if ((character >= 'A' && character <= 'Z') ||
               (character >= 'a' && character <= 'z') || character == ' ' ||
               character == '\'' || IsPauseMark(character)) {
      allowed_text.push_back(character);
    } else {
    }
  }
  allowed_text = that_is.Replace(
      allowed_text, [](const Match &) { return std::string("that is"); });
  allowed_text = for_example.Replace(
      allowed_text, [](const Match &) { return std::string("for example"); });
  std::string cleaned;
  char previous = '\0';
  for (const char character : allowed_text) {
    if (character >= 'A' && character <= 'Z' && previous != '\0' &&
        previous != ' ') {
      cleaned.append(" ").push_back(character);
    } else if (!IsPauseMark(character) ||
               (previous != ' ' && !IsPauseMark(previous))) {
      cleaned.push_back(character);
    } else {
    }
    previous = character;
  }
  return cleaned;
}

// Numbers, times, units and currency in words. Each rule sees what the rules
// before it left.
std::string ReadNumbers(std::string text) {
  static const std::string space =
      R"(\x09-\x0d\x1c-\x20\x85\xa0\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029})"
      R"(\x{202f}\x{205f}\x{3000})";
  static const std::string word_begin = R"((?<![\p{L}\p{N}_]))";
  static const std::string word_end = R"((?![\p{L}\p{N}_]))";
  static const std::string superscript = "[⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]";
  // Note (XXXXRT666): no match starts inside a run of digits; the lookbehind
  // only keeps a long run from being scanned again from each of its digits.
  static const std::string operand =
      R"(-?(?<!\p{Nd})\p{Nd}+(?:\.\p{Nd}+)?)" + superscript + R"(*|\.\p{Nd}+)" +
      superscript + "*|[A-Za-z]" + superscript + "*";
  static const Pattern arithmetic("(?<left>" + operand + ")[" + space +
                                  "]+(?<operator>[-+×÷=])[" + space +
                                  "]+(?<right>" + operand + ")");
  static const std::pair<Pattern, Pattern::Reader> number_rules[] = {
      {Pattern("(?<![^" + space + R"(])-(?<digits>\p{Nd}+))"),
       ReadNegativeInteger},
      {Pattern("[0-9][0-9,]+[0-9]"), RemoveCommas},
      {Pattern(word_begin + "(?<hour>[01]?[0-9]|2[0-3]):(?<minute>[0-5][0-9])" +
               word_end),
       ReadTime},
      // Note (XXXXRT666): s after a number ending in 0 is a decade, as in
      // 1990s, not seconds.
      {Pattern(word_begin +
               R"((?<quantity>[0-9]+(?:\.[0-9]+)?))"
               "(?<unit>m|km|ft|L|tbsp|tsp|h|min|(?<!0)s|°C|°F)" +
               word_end),
       ReadMeasurement},
      {Pattern("£(?<amount>[0-9.,]*[0-9])"), ReadPounds},
      {Pattern("(?<amount>[0-9.,]*[0-9])£"), ReadPounds},
      {Pattern(R"(\$(?<amount>[0-9.,]*[0-9]))"), ReadDollars},
      {Pattern(R"((?<amount>[0-9.,]*[0-9])\$)"), ReadDollars},
      {Pattern(R"((?<whole>[0-9]+)\.(?<fraction>[0-9]+))"), ReadDecimal},
      {Pattern("(?<numerator>[0-9]+)/(?<denominator>[0-9]+)"), ReadFraction},
      {Pattern("(?<digits>[0-9]+)(?:st|nd|rd|th)"), ReadOrdinal},
      {Pattern("[0-9]+"), ReadNumber}};
  if (text.find_first_of("+-=") != std::string::npos ||
      text.find("×") != std::string::npos ||
      text.find("÷") != std::string::npos) {
    // Note (XXXXRT666): chained operators share operands, so one pass reads
    // every other operator.
    std::string previous_text;
    do {
      previous_text = text;
      text = arithmetic.Replace(text, ReadArithmetic);
    } while (text != previous_text);
  } else {
  }
  if (text.find_first_of("0123456789") != std::string::npos) {
    for (const auto &[pattern, read] : number_rules) {
      text = pattern.Replace(text, read);
    }
  } else {
  }
  return text;
}

} // namespace

std::string NormalizeEnglish(const std::string &text) {
  // A colon or comma between two digits is left for the time and number
  // rules, and a curly apostrophe only counts inside a word.
  static const Pattern punctuation(
      R"([;；。！？]|(?<!\p{Nd})[:：，]|[:：，](?!\p{Nd}))"
      "|(?<=[A-Za-z])’(?=[A-Za-z])");
  return CleanText(
      FoldToAscii(ReadNumbers(punctuation.Replace(text, ReadPunctuation))));
}

} // namespace gpt_sovits
