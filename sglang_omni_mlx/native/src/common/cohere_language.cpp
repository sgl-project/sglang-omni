// SPDX-License-Identifier: Apache-2.0
#include "common/cohere_language.h"

#include <map>
#include <stdexcept>

#include "common/text.h"

namespace omni_common {

std::string CohereLanguageCode(const std::string &language) {
  static const std::map<std::string, std::string> table = {
      {"arabic", "ar"},     {"ar", "ar"}, {"german", "de"},     {"de", "de"},
      {"greek", "el"},      {"el", "el"}, {"english", "en"},    {"en", "en"},
      {"spanish", "es"},    {"es", "es"}, {"french", "fr"},     {"fr", "fr"},
      {"italian", "it"},    {"it", "it"}, {"japanese", "ja"},   {"ja", "ja"},
      {"korean", "ko"},     {"ko", "ko"}, {"dutch", "nl"},      {"nl", "nl"},
      {"polish", "pl"},     {"pl", "pl"}, {"portuguese", "pt"}, {"pt", "pt"},
      {"vietnamese", "vi"}, {"vi", "vi"}, {"chinese", "zh"},    {"zh", "zh"},
      {"cn", "zh"},
  };
  const std::string name = AsciiLowercase(StripUnicodeWhitespace(language));
  const auto found = table.find(name.substr(0, name.find_first_of("-_")));
  if (found == table.end()) {
    throw std::invalid_argument(
        "Unsupported language: '" + FromUtf8Lossy(language) +
        "'. Use one of ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, "
        "or omit it.");
  } else {
    return found->second;
  }
}

} // namespace omni_common
