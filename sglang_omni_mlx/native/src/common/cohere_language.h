// SPDX-License-Identifier: Apache-2.0
// The 14 languages both generations of Cohere Transcribe take.
#pragma once

#include <optional>
#include <string>

namespace omni_common {

// The code of a language given as its ISO code or English name in any case;
// none for a language the models do not take.
std::optional<std::string> CohereLanguageCode(const std::string &language);

} // namespace omni_common
