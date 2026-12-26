// SPDX-License-Identifier: Apache-2.0
// The phone symbols both GPT-SoVITS models index, and the punctuation among
// them.
#pragma once

#include <string>
#include <string_view>

namespace gpt_sovits {

// A phone's id; an unknown phone gets UNK's.
int SymbolId(std::string_view symbol);
// Whether a code point is one of ! ? … , . -
bool IsPhonePunctuation(char32_t character);
// Every run of two or more punctuation marks cut to its first.
std::u32string CollapsePunctuation(const std::u32string &text);

} // namespace gpt_sovits
