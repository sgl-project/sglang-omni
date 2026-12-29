// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_bert.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

#include "common/text.h"

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

// A batch stops growing at this many tokens, padding included.
constexpr int kMaxBatchTokens = 2048;
// Padding beyond this costs more than starting another batch.
constexpr int kMaxPaddingTokens = 32;

std::string LayerPrefix(int layer) {
  return "encoder.layer." + std::to_string(layer) + ".";
}

// The encoder's weights without prefix: each layer's query, key and value
// projections joined into one, and the token type every position has added to
// the position embeddings.
omni_common::WeightMap EncoderWeights(const omni_common::WeightMap &weights,
                                      const std::string &prefix,
                                      int layer_count, mx::Dtype dtype) {
  const auto weight = [&](const std::string &name) {
    const auto found = weights.find(prefix + name);
    if (found == weights.end()) {
      throw std::runtime_error("checkpoint is missing " + prefix + name);
    } else {
      return found->second;
    }
  };
  omni_common::WeightMap encoder;
  const auto keep = [&](const std::string &name, const mx::array &array) {
    encoder.insert_or_assign(name, mx::astype(array, dtype));
  };
  keep("embeddings.word_embeddings.weight",
       weight("embeddings.word_embeddings.weight"));
  keep("embeddings.position_embeddings.weight",
       mx::add(
           mx::astype(weight("embeddings.position_embeddings.weight"),
                      mx::float32),
           mx::take(weight("embeddings.token_type_embeddings.weight"), 0, 0)));
  for (const std::string kind : {".weight", ".bias"}) {
    keep("embeddings.LayerNorm" + kind, weight("embeddings.LayerNorm" + kind));
    for (int layer = 0; layer < layer_count; ++layer) {
      const std::string layer_prefix = LayerPrefix(layer);
      const std::string attention = layer_prefix + "attention.self.";
      keep(attention + "query_key_value" + kind,
           mx::concatenate({weight(attention + "query" + kind),
                            weight(attention + "key" + kind),
                            weight(attention + "value" + kind)},
                           0));
      for (const char *name :
           {"attention.output.dense", "attention.output.LayerNorm",
            "intermediate.dense", "output.dense", "output.LayerNorm"}) {
        keep(layer_prefix + name + kind, weight(layer_prefix + name + kind));
      }
    }
  }
  return encoder;
}

} // namespace

BertVocabulary::BertVocabulary(const std::filesystem::path &directory) {
  const nlohmann::json tokenizer =
      omni_common::ReadJson(directory / "tokenizer.json");
  const nlohmann::json &vocabulary = tokenizer.at("model").at("vocab");
  for (const auto &[token, id] : vocabulary.items()) {
    const std::vector<uint32_t> characters = omni_common::CodePoints(token);
    if (characters.size() == 1) {
      ids_.emplace(characters.front(), id.get<int>());
    } else {
    }
  }
  cls_id_ = vocabulary.at("[CLS]").get<int>();
  sep_id_ = vocabulary.at("[SEP]").get<int>();
  unknown_id_ = vocabulary.at("[UNK]").get<int>();
}

std::vector<int> BertVocabulary::Encode(const std::u32string &text) const {
  std::vector<int> tokens{cls_id_};
  tokens.reserve(text.size() + 2);
  for (const char32_t character : text) {
    const auto found = ids_.find(character);
    tokens.push_back(found == ids_.end() ? unknown_id_ : found->second);
  }
  tokens.push_back(sep_id_);
  return tokens;
}

BertEncoder::BertEncoder(const omni_common::WeightMap &weights,
                         const nlohmann::json &config,
                         const std::string &prefix, mx::Dtype dtype)
    : checkpoint_(EncoderWeights(weights, prefix,
                                 config.at("num_hidden_layers").get<int>(),
                                 dtype),
                  config),
      layer_count_(config.at("num_hidden_layers").get<int>()),
      head_count_(config.at("num_attention_heads").get<int>()),
      max_positions_(config.at("max_position_embeddings").get<int>()),
      layer_norm_eps_(config.at("layer_norm_eps").get<float>()) {}

std::vector<mx::array>
BertEncoder::Encode(const std::vector<std::vector<int>> &rows) const {
  std::vector<std::vector<int>> distinct = rows;
  std::sort(distinct.begin(), distinct.end(),
            [](const std::vector<int> &left, const std::vector<int> &right) {
              return left.size() != right.size() ? left.size() > right.size()
                                                 : left < right;
            });
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  if (!distinct.empty() &&
      static_cast<int>(distinct.front().size()) > max_positions_) {
    throw std::invalid_argument("Chinese text of " +
                                std::to_string(distinct.front().size() - 2) +
                                " characters is over the limit of " +
                                std::to_string(max_positions_ - 2));
  } else {
  }

  std::map<std::vector<int>, mx::array> states_by_row;
  size_t start = 0;
  while (start < distinct.size()) {
    const int longest = static_cast<int>(distinct[start].size());
    int padding = 0;
    size_t stop = start + 1;
    while (stop < distinct.size() &&
           static_cast<int>(stop + 1 - start) * longest <= kMaxBatchTokens &&
           padding + longest - static_cast<int>(distinct[stop].size()) <=
               kMaxPaddingTokens) {
      padding += longest - static_cast<int>(distinct[stop].size());
      ++stop;
    }
    const mx::array states =
        EncodeBatch(std::span<const std::vector<int>>(distinct).subspan(
            start, stop - start));
    for (size_t row = start; row < stop; ++row) {
      const int index = static_cast<int>(row - start);
      const int length = static_cast<int>(distinct[row].size());
      states_by_row.emplace(
          distinct[row],
          mx::reshape(mx::slice(states, {index, 0, 0},
                                {index + 1, length, states.shape(2)}),
                      {length, states.shape(2)}));
    }
    start = stop;
  }

  std::vector<mx::array> states;
  states.reserve(rows.size());
  for (const std::vector<int> &row : rows) {
    states.push_back(states_by_row.at(row));
  }
  return states;
}

mx::array
BertEncoder::EncodeBatch(std::span<const std::vector<int>> rows) const {
  const int batch = static_cast<int>(rows.size());
  std::vector<int> lengths;
  for (const std::vector<int> &row : rows) {
    lengths.push_back(static_cast<int>(row.size()));
  }
  const auto [shortest, longest_length] =
      std::minmax_element(lengths.begin(), lengths.end());
  const int longest = *longest_length;
  std::vector<int> tokens(static_cast<size_t>(batch) * longest, 0);
  for (int row = 0; row < batch; ++row) {
    std::copy(rows[row].begin(), rows[row].end(),
              tokens.begin() + static_cast<ptrdiff_t>(row) * longest);
  }
  // A boolean mask over the keys; the rows of one length need none.
  const std::optional<mx::array> mask =
      *shortest == longest ? std::nullopt
                           : std::optional<mx::array>(mx::less(
                                 mx::arange(longest),
                                 mx::array(lengths.data(), {batch, 1, 1, 1})));

  mx::array hidden = checkpoint_.LayerNorm(
      mx::add(
          checkpoint_.Embed(mx::array(tokens.data(), {batch, longest}),
                            "embeddings.word_embeddings"),
          mx::slice(checkpoint_.Weight("embeddings.position_embeddings.weight"),
                    {0, 0},
                    {longest,
                     checkpoint_.Weight("embeddings.position_embeddings.weight")
                         .shape(1)})),
      "embeddings.LayerNorm", layer_norm_eps_);
  const int width = hidden.shape(2);
  const int head_dim = width / head_count_;
  const float scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  for (int layer = 0; layer < layer_count_; ++layer) {
    const std::string prefix = LayerPrefix(layer);
    const std::vector<mx::array> query_key_value = mx::split(
        mx::transpose(
            mx::reshape(checkpoint_.Linear(
                            hidden, prefix + "attention.self.query_key_value"),
                        {batch, longest, 3 * head_count_, head_dim}),
            {0, 2, 1, 3}),
        3, 1);
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        query_key_value[0], query_key_value[1], query_key_value[2], scale,
        /*window_size=*/-1, "", mask);
    hidden = checkpoint_.LayerNorm(
        mx::add(hidden, checkpoint_.Linear(
                            mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                        {batch, longest, width}),
                            prefix + "attention.output.dense")),
        prefix + "attention.output.LayerNorm", layer_norm_eps_);
    hidden = checkpoint_.LayerNorm(
        mx::add(hidden,
                checkpoint_.Linear(omni_common::Gelu(checkpoint_.Linear(
                                       hidden, prefix + "intermediate.dense")),
                                   prefix + "output.dense")),
        prefix + "output.LayerNorm", layer_norm_eps_);
  }
  return hidden;
}

ChineseBert::ChineseBert(const std::filesystem::path &directory,
                         mx::Dtype dtype)
    : vocabulary_(directory),
      encoder_(omni_common::LoadSafetensors(directory),
               omni_common::ReadJson(directory / "config.json"), "", dtype) {}

std::vector<mx::array>
ChineseBert::PhoneFeatures(const std::vector<ChineseSpan> &spans) const {
  std::vector<std::vector<int>> rows;
  rows.reserve(spans.size());
  for (const ChineseSpan &span : spans) {
    rows.push_back(vocabulary_.Encode(span.normalized_text));
  }
  std::vector<mx::array> features = encoder_.Encode(rows);
  for (size_t index = 0; index < spans.size(); ++index) {
    std::vector<int> positions;
    // Position 0 is [CLS].
    int position = 1;
    for (const int phone_count : spans[index].phone_counts) {
      positions.insert(positions.end(), phone_count, position);
      ++position;
    }
    features[index] = mx::take(
        features[index],
        mx::array(positions.data(), {static_cast<int>(positions.size())}), 0);
  }
  return features;
}

} // namespace gpt_sovits
