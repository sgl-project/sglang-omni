// SPDX-License-Identifier: Apache-2.0
// The 14 languages both generations of Cohere Transcribe take.
#pragma once

#include <string>

namespace omni_common {

// The code of a language given as its ISO code or English name in any case,
// with a region suffix ignored and cn for zh; throws std::invalid_argument for
// a language the models do not take.
std::string CohereLanguageCode(const std::string &language);

} // namespace omni_common
