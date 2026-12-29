// SPDX-License-Identifier: Apache-2.0
// Regular expressions over UTF-8 text, for the number and symbol rules of
// text normalization.
#pragma once

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gpt_sovits {

// One match of a Pattern.
class Match {
public:
  Match(const pcre2_code *code, std::string_view subject,
        const PCRE2_SIZE *offsets)
      : code_(code), subject_(subject), offsets_(offsets) {}

  size_t begin() const { return offsets_[0]; }
  size_t end() const { return offsets_[1]; }
  std::string_view text() const { return Group(0); }
  // A named group's text, empty when the group took no part.
  std::string_view operator[](const char *name) const {
    return Group(pcre2_substring_number_from_name(
        code_, reinterpret_cast<PCRE2_SPTR>(name)));
  }

private:
  std::string_view Group(int number) const {
    const PCRE2_SIZE group_begin = offsets_[2 * number];
    if (group_begin == PCRE2_UNSET) {
      return {};
    } else {
      return subject_.substr(group_begin,
                             offsets_[2 * number + 1] - group_begin);
    }
  }

  const pcre2_code *code_;
  std::string_view subject_;
  const PCRE2_SIZE *offsets_;
};

// A compiled pattern that never matches empty text. \d, \s and \w are ASCII
// only.
class Pattern {
public:
  using Reader = std::string (*)(const Match &);

  explicit Pattern(const std::string &pattern) {
    int error_code = 0;
    PCRE2_SIZE error_offset = 0;
    code_.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()),
                              pattern.size(), PCRE2_UTF, &error_code,
                              &error_offset, nullptr));
    if (code_ == nullptr) {
      throw std::logic_error("cannot compile the pattern " + pattern);
    } else {
    }
  }

  // text, valid UTF-8, with every match replaced by its reading.
  std::string Replace(const std::string &text, Reader read) const {
    const std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>
        match_data(pcre2_match_data_create_from_pattern(code_.get(), nullptr),
                   pcre2_match_data_free);
    std::string replaced;
    size_t position = 0;
    int result = 0;
    while ((result = pcre2_match(code_.get(),
                                 reinterpret_cast<PCRE2_SPTR>(text.data()),
                                 text.size(), position, PCRE2_NO_UTF_CHECK,
                                 match_data.get(), nullptr)) > 0) {
      const Match match(code_.get(), text,
                        pcre2_get_ovector_pointer(match_data.get()));
      replaced.append(text, position, match.begin() - position);
      replaced += read(match);
      position = match.end();
    }
    if (result != PCRE2_ERROR_NOMATCH) {
      throw std::runtime_error("cannot match a pattern: PCRE2 error " +
                               std::to_string(result));
    } else {
      return replaced.append(text, position);
    }
  }

private:
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> code_{
      nullptr, pcre2_code_free};
};

} // namespace gpt_sovits
