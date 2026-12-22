// SPDX-License-Identifier: Apache-2.0
#include "common/cohere_language.h"

#include <map>

#include "common/text.h"

namespace omni_common {

std::optional<std::string> CohereLanguageCode(const std::string &language) {
  static const std::map<std::string, std::string> table = {
      {"arabic", "ar"},     {"ar", "ar"}, {"german", "de"},     {"de", "de"},
      {"greek", "el"},      {"el", "el"}, {"english", "en"},    {"en", "en"},
      {"spanish", "es"},    {"es", "es"}, {"french", "fr"},     {"fr", "fr"},
      {"italian", "it"},    {"it", "it"}, {"japanese", "ja"},   {"ja", "ja"},
      {"korean", "ko"},     {"ko", "ko"}, {"dutch", "nl"},      {"nl", "nl"},
      {"polish", "pl"},     {"pl", "pl"}, {"portuguese", "pt"}, {"pt", "pt"},
      {"vietnamese", "vi"}, {"vi", "vi"}, {"chinese", "zh"},    {"zh", "zh"},
  };
  const auto found = table.find(AsciiLowercase(language));
  if (found == table.end()) {
    return std::nullopt;
  } else {
    return found->second;
  }
}

} // namespace omni_common
