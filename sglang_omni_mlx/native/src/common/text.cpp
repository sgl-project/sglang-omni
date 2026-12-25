// SPDX-License-Identifier: Apache-2.0
#include "common/text.h"

#if defined(_WIN32)
#include <icu.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#else
#include <unicode/uchar.h>
#endif

#include <algorithm>
#include <cctype>
#include <set>
#include <utility>

namespace omni_common {

namespace {

constexpr size_t kTokenLoopWindow = 24;
constexpr size_t kTokenLoopMaxDistinct = 3;
// Note (Minyi Tang): half the window, as a short unit can stop the guard while
// the window still holds a token from before the loop.
constexpr size_t kTokenLoopMinTokens = kTokenLoopWindow / 2;

constexpr std::pair<uint32_t, uint32_t> kUnspacedScriptRanges[] = {
    {0x0E00, 0x0EFF}, {0x1000, 0x109F}, {0x1780, 0x17FF},
    {0x2E80, 0x303F}, {0x3040, 0x30FF}, {0x3400, 0x9FFF},
    {0xF900, 0xFAFF}, {0xFF00, 0xFFEF}, {0x20000, 0x2FA1F},
};

bool IsSpacedScript(uint32_t code_point) {
  if (IsUnicodeSpace(code_point)) {
    return false;
  } else {
  }
  for (const auto &[low, high] : kUnspacedScriptRanges) {
    if (code_point >= low && code_point <= high) {
      return false;
    } else {
    }
  }
  return true;
}

} // namespace

// Note (Jiaxin Deng): matches Rust's String::from_utf8_lossy, one U+FFFD per
// maximal invalid subpart.
std::string FromUtf8Lossy(const std::string &bytes) {
  std::string out;
  out.reserve(bytes.size());
  size_t i = 0;
  const auto byte = [&](size_t k) { return static_cast<uint8_t>(bytes[k]); };
  while (i < bytes.size()) {
    const uint8_t lead = byte(i);
    if (lead < 0x80) {
      out.push_back(static_cast<char>(lead));
      ++i;
      continue;
    } else {
    }
    size_t need = 0;
    uint8_t low = 0x80;
    uint8_t high = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
      need = 1;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      need = 2;
      low = lead == 0xE0 ? 0xA0 : 0x80;
      high = lead == 0xED ? 0x9F : 0xBF;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      need = 3;
      low = lead == 0xF0 ? 0x90 : 0x80;
      high = lead == 0xF4 ? 0x8F : 0xBF;
    } else {
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    size_t consumed = 1;
    bool valid = true;
    for (size_t k = 0; k < need; ++k) {
      if (i + consumed >= bytes.size()) {
        valid = false;
        break;
      } else {
      }
      const uint8_t continuation = byte(i + consumed);
      const uint8_t allowed_low = k == 0 ? low : 0x80;
      const uint8_t allowed_high = k == 0 ? high : 0xBF;
      if (continuation < allowed_low || continuation > allowed_high) {
        valid = false;
        break;
      } else {
      }
      ++consumed;
    }
    if (valid) {
      out.append(bytes, i, consumed);
    } else {
      out += "\xEF\xBF\xBD";
    }
    i += consumed;
  }
  return out;
}

bool IsUnicodeSpace(uint32_t code_point) {
  return code_point == ' ' || (code_point >= 0x09 && code_point <= 0x0D) ||
         (code_point >= 0x1C && code_point <= 0x1F) || code_point == 0x85 ||
         code_point == 0xA0 || code_point == 0x1680 ||
         (code_point >= 0x2000 && code_point <= 0x200A) ||
         code_point == 0x2028 || code_point == 0x2029 || code_point == 0x202F ||
         code_point == 0x205F || code_point == 0x3000;
}

// Note (Jiaxin Deng): assumes valid UTF-8, the only kind the tokenizer emits.
std::vector<uint32_t> CodePoints(const std::string &text) {
  std::vector<uint32_t> code_points;
  size_t i = 0;
  while (i < text.size()) {
    const auto byte = [&](size_t k) { return static_cast<uint8_t>(text[k]); };
    const uint8_t lead = byte(i);
    uint32_t cp = lead;
    size_t length = 1;
    if (lead >= 0xF0 && i + 3 < text.size()) {
      cp = ((lead & 0x07) << 18) | ((byte(i + 1) & 0x3F) << 12) |
           ((byte(i + 2) & 0x3F) << 6) | (byte(i + 3) & 0x3F);
      length = 4;
    } else if (lead >= 0xE0 && i + 2 < text.size()) {
      cp = ((lead & 0x0F) << 12) | ((byte(i + 1) & 0x3F) << 6) |
           (byte(i + 2) & 0x3F);
      length = 3;
    } else if (lead >= 0xC0 && i + 1 < text.size()) {
      cp = ((lead & 0x1F) << 6) | (byte(i + 1) & 0x3F);
      length = 2;
    } else {
    }
    code_points.push_back(cp);
    i += length;
  }
  return code_points;
}

void AppendUtf8(uint32_t code_point, std::string &out) {
  if (code_point < 0x80) {
    out.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else if (code_point < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
}

std::u32string FromUtf8(std::string_view text) {
  const std::vector<uint32_t> code_points = CodePoints(std::string(text));
  return std::u32string(code_points.begin(), code_points.end());
}

std::string ToUtf8(std::u32string_view text) {
  std::string bytes;
  for (const char32_t character : text) {
    AppendUtf8(character, bytes);
  }
  return bytes;
}

size_t CodePointCount(const std::string &text) {
  return static_cast<size_t>(
      std::count_if(text.begin(), text.end(), [](char byte) {
        return (static_cast<unsigned char>(byte) & 0xc0) != 0x80;
      }));
}

std::string StripUnicodeWhitespace(const std::string &text) {
  const std::vector<uint32_t> code_points = CodePoints(text);
  size_t begin_cp = 0;
  size_t end_cp = code_points.size();
  while (begin_cp < end_cp && IsUnicodeSpace(code_points[begin_cp]))
    ++begin_cp;
  while (end_cp > begin_cp && IsUnicodeSpace(code_points[end_cp - 1]))
    --end_cp;
  size_t byte = 0;
  size_t begin_byte = 0;
  size_t end_byte = 0;
  for (size_t cp = 0; cp <= code_points.size(); ++cp) {
    if (cp == begin_cp)
      begin_byte = byte;
    if (cp == end_cp)
      end_byte = byte;
    if (cp == code_points.size())
      break;
    const uint8_t lead = static_cast<uint8_t>(text[byte]);
    byte += lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
  }
  return text.substr(begin_byte, end_byte - begin_byte);
}

std::string JoinTranscriptParts(const std::vector<std::string> &parts) {
  std::string joined;
  for (const std::string &raw_part : parts) {
    const std::string part = StripUnicodeWhitespace(raw_part);
    if (part.empty()) {
      continue;
    } else if (!joined.empty() && IsSpacedScript(CodePoints(joined).back()) &&
               IsSpacedScript(CodePoints(part).front())) {
      joined += " " + part;
    } else {
      joined += part;
    }
  }
  return joined;
}

bool IsTokenLoop(const std::vector<int> &output_ids) {
  if (output_ids.size() < kTokenLoopWindow) {
    return false;
  } else {
  }
  const std::set<int> distinct(output_ids.end() - kTokenLoopWindow,
                               output_ids.end());
  return distinct.size() <= kTokenLoopMaxDistinct;
}

std::vector<int> CollapseTokenLoop(const std::vector<int> &output_ids) {
  const size_t token_count = output_ids.size();
  for (size_t unit_token_count = 1;
       2 * unit_token_count <= std::min(token_count, kTokenLoopWindow);
       ++unit_token_count) {
    size_t loop_start = token_count - unit_token_count;
    while (loop_start > 0 &&
           output_ids[loop_start - 1] ==
               output_ids[loop_start - 1 + unit_token_count]) {
      --loop_start;
    }
    if (token_count - loop_start >=
        std::max(kTokenLoopMinTokens, 2 * unit_token_count)) {
      return std::vector<int>(output_ids.begin(), output_ids.begin() +
                                                      loop_start +
                                                      unit_token_count);
    } else {
    }
  }
  return output_ids;
}

std::optional<std::vector<uint8_t>> DecodeBase64(const std::string &text) {
  // Note (Jiaxin Deng): matches Python's b64decode(validate=False), which
  // drops characters outside the alphabet but still checks the padding.
  std::string clean;
  for (const char c : text) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
        (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=') {
      clean.push_back(c);
    } else {
    }
  }
  size_t padding = 0;
  while (!clean.empty() && clean.back() == '=') {
    clean.pop_back();
    ++padding;
  }
  const size_t remainder = clean.size() % 4;
  if (clean.find('=') != std::string::npos || remainder == 1 ||
      (remainder != 0 && padding < 4 - remainder)) {
    return std::nullopt;
  } else {
  }
  const auto value = [](char c) -> uint32_t {
    if (c >= 'A' && c <= 'Z')
      return c - 'A';
    if (c >= 'a' && c <= 'z')
      return c - 'a' + 26;
    if (c >= '0' && c <= '9')
      return c - '0' + 52;
    return c == '+' ? 62 : 63;
  };
  std::vector<uint8_t> bytes;
  uint32_t buffer = 0;
  int bits = 0;
  for (const char c : clean) {
    buffer = (buffer << 6) | value(c);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes.push_back(static_cast<uint8_t>((buffer >> bits) & 0xFF));
    } else {
    }
  }
  return bytes;
}

std::string AsciiLowercase(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

bool Contains(const std::string &text, const char *needle) {
  return text.find(needle) != std::string::npos;
}

bool ContainsStandaloneSpace(const std::string &text) {
  const std::vector<uint32_t> code_points = CodePoints(text);
#ifndef __APPLE__
  // Note (Jiaxin Deng): CoreFoundation's NonBase set is the Unicode marks (M*).
  const auto is_mark = [](uint32_t code_point) {
    return (U_GET_GC_MASK(static_cast<UChar32>(code_point)) & U_GC_M_MASK) != 0;
  };
#else
  const CFCharacterSetRef combining =
      CFCharacterSetGetPredefined(kCFCharacterSetNonBase);
  const auto is_mark = [combining](uint32_t code_point) {
    return CFCharacterSetIsLongCharacterMember(combining, code_point) != 0;
  };
#endif
  for (size_t index = 0; index < code_points.size(); ++index) {
    if (code_points[index] == ' ' &&
        (index + 1 == code_points.size() || !is_mark(code_points[index + 1]))) {
      return true;
    } else {
    }
  }
  return false;
}

} // namespace omni_common
