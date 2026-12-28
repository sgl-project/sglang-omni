// SPDX-License-Identifier: Apache-2.0
// The BERT encoder the frontend runs twice: Chinese RoBERTa, whose hidden
// states condition the text-to-semantic model, and G2PW, which picks the
// pinyin of polyphonic characters.
#pragma once

#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/layers.h"
#include "gpt_sovits/gpt_sovits_pinyin.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// Chinese RoBERTa's hidden width.
inline constexpr int kBertFeatureSize = 1024;

// Token ids of text split character by character, as a BERT tokenizer splits
// Chinese characters and punctuation marks.
class BertVocabulary {
public:
  // Reads tokenizer.json.
  explicit BertVocabulary(const std::filesystem::path &directory);
  // [CLS], one id per character, [UNK]'s for one the vocabulary lacks, and
  // [SEP].
  std::vector<int> Encode(const std::u32string &text) const;

private:
  std::unordered_map<char32_t, int> ids_;
  int cls_id_ = 0;
  int sep_id_ = 0;
  int unknown_id_ = 0;
};

class BertEncoder {
public:
  // weights hold embeddings.* and encoder.layer.* under prefix. Throws
  // std::runtime_error when they lack one of config's layers.
  BertEncoder(const omni_common::WeightMap &weights,
              const nlohmann::json &config, const std::string &prefix,
              mlx::core::Dtype dtype);

  // The last layer's hidden states [length, width] of each row of token ids.
  // Rows of similar length run together and equal rows once. Throws
  // std::invalid_argument for a row longer than the model's positions. Not
  // evaluated.
  std::vector<mlx::core::array>
  Encode(const std::vector<std::vector<int>> &rows) const;

private:
  // [rows, longest, width]; states past a row's length are undefined.
  mlx::core::array EncodeBatch(std::span<const std::vector<int>> rows) const;

  omni_common::Checkpoint checkpoint_;
  int layer_count_ = 0;
  int head_count_ = 0;
  int max_positions_ = 0;
  float layer_norm_eps_ = 0.0f;
};

// A normalized Chinese text and how many phones each of its characters has.
struct ChineseSpan {
  std::u32string normalized_text;
  std::vector<int> phone_counts;
};

class ChineseBert {
public:
  ChineseBert(const std::filesystem::path &directory, mlx::core::Dtype dtype);

  // One array [phones, 1024] per span: each character's hidden state repeated
  // for its phones. Not evaluated.
  std::vector<mlx::core::array>
  PhoneFeatures(const std::vector<ChineseSpan> &spans) const;

private:
  BertVocabulary vocabulary_;
  BertEncoder encoder_;
};

class G2pwPredictor {
public:
  G2pwPredictor(const std::filesystem::path &directory,
                std::shared_ptr<const PinyinDictionary> dictionary,
                mlx::core::Dtype dtype);
  ~G2pwPredictor();

  // Queues the model's work; the future waits for it. The pinyin of every
  // character of each sentence, with a tone digit. A punctuation mark is its
  // own entry; a character without pinyin has none.
  std::future<std::vector<std::vector<std::optional<std::string>>>>
  Predict(const std::vector<std::u32string> &sentences) const;

private:
  struct Tables;
  std::shared_ptr<const PinyinDictionary> dictionary_;
  BertVocabulary vocabulary_;
  std::unique_ptr<const BertEncoder> encoder_;
  std::unique_ptr<const Tables> tables_;
};

} // namespace gpt_sovits
