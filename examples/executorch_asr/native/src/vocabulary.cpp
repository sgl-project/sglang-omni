// SPDX-License-Identifier: Apache-2.0
#include "vocabulary.h"

#include <fstream>

#include "nlohmann/json.hpp"

namespace executorch_asr {

namespace {

// Byte-level BPE writes every byte as one character: printable ones as
// themselves, the others as the characters from U+0100 on.
std::vector<char> BytesByCharacter() {
  std::vector<char> bytes(512);
  int next = 256;
  for (int byte = 0; byte < 256; ++byte) {
    const bool is_printable = (byte >= 33 && byte <= 126) ||
                              (byte >= 161 && byte <= 172) || byte >= 174;
    bytes[is_printable ? byte : next++] = static_cast<char>(byte);
  }
  return bytes;
}

std::string TextOfBytes(const std::string &token,
                        const std::vector<char> &bytes) {
  std::string text;
  for (size_t i = 0; i < token.size(); ++i) {
    const auto first = static_cast<unsigned char>(token[i]);
    if (first < 0x80) {
      text.push_back(bytes[first]);
    } else {
      const auto second = static_cast<unsigned char>(token.at(++i));
      text.push_back(bytes.at((first & 0x1f) << 6 | (second & 0x3f)));
    }
  }
  return text;
}

} // namespace

Vocabulary::Vocabulary(const std::filesystem::path &tokenizer_json) {
  std::ifstream file(tokenizer_json);
  if (!file) {
    throw std::runtime_error("cannot read " + tokenizer_json.string());
  }
  const auto tokenizer = nlohmann::json::parse(file);
  const auto add = [&](int64_t id, const std::string &text) {
    if (static_cast<size_t>(id) >= texts_.size()) {
      texts_.resize(id + 1);
    }
    texts_[id] = text;
    ids_[text] = id;
  };
  const std::vector<char> bytes = BytesByCharacter();
  for (const auto &[token, id] : tokenizer.at("model").at("vocab").items()) {
    add(id.get<int64_t>(), TextOfBytes(token, bytes));
  }
  for (const auto &token : tokenizer.at("added_tokens")) {
    add(token.at("id").get<int64_t>(), token.at("content").get<std::string>());
  }
}

std::vector<int64_t>
Vocabulary::Ids(const std::vector<std::string> &texts) const {
  std::vector<int64_t> ids;
  for (const std::string &text : texts) {
    ids.push_back(Id(text));
  }
  return ids;
}

std::string Vocabulary::Text(const std::vector<int64_t> &ids) const {
  std::string text;
  for (const int64_t id : ids) {
    text += texts_.at(id);
  }
  return text;
}

} // namespace executorch_asr
