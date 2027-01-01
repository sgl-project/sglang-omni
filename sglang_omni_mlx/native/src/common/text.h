// SPDX-License-Identifier: Apache-2.0
// Model-independent text helpers: UTF-8 code points, Unicode whitespace,
// transcript joining, greedy token-loop detection and collapse, and base64.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace omni_common {

std::string FromUtf8Lossy(const std::string &bytes);
bool IsUnicodeSpace(uint32_t code_point);
std::vector<uint32_t> CodePoints(const std::string &text);
// Appends code_point to out as UTF-8.
void AppendUtf8(uint32_t code_point, std::string &out);
// UTF-8 text as a string of code points, and back.
std::u32string FromUtf8(std::string_view text);
std::string ToUtf8(std::u32string_view text);
// Code points of UTF-8 text, counted without decoding it.
size_t CodePointCount(const std::string &text);
// Strips every Unicode space from both ends.
std::string StripUnicodeWhitespace(const std::string &text);
// Joins the texts of consecutive audio, with a space only between two spaced
// scripts.
std::string JoinTranscriptParts(const std::vector<std::string> &parts);
// Whether text contains needle.
bool Contains(const std::string &text, const char *needle);
// Whether text has a space no combining mark attaches to, as Swift's
// String.contains(" ") compares grapheme clusters.
bool ContainsStandaloneSpace(const std::string &text);
// text with ASCII letters lowercased, byte by byte as std::tolower does.
std::string AsciiLowercase(std::string text);
// Greedy loop guard: the last 24 tokens use at most 3 distinct ids.
bool IsTokenLoop(const std::vector<int> &output_ids);
// The ids up to the first copy of a looping tail's unit: the shortest unit
// that repeats at least twice over the last 12 or more tokens. Unchanged when
// no such unit exists.
std::vector<int> CollapseTokenLoop(const std::vector<int> &output_ids);
// The bytes of base64 text; none when its padding is invalid.
std::optional<std::vector<uint8_t>> DecodeBase64(const std::string &text);

} // namespace omni_common
