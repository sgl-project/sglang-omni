// SPDX-License-Identifier: Apache-2.0
#include "cohere2/cohere2_transcriber.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/generation.h"
#include "common/layers.h"
#include "common/text.h"
#include "nlohmann/json.hpp"

namespace cohere2_transcribe {

namespace mx = mlx::core;

namespace {

// The quiet-cut search before a chunk's limit and its window.
constexpr float kChunkSearchSeconds = 5.0f;
constexpr float kChunkEnergyWindowSeconds = 0.1f;
// Note (XXXXRT666): chunks decoded together; each row keeps its cross- and
// self-attention keys and values.
constexpr size_t kBatchChunks = 8;
// SentencePiece's word boundary, U+2581.
constexpr std::string_view kWordBoundary = "\xE2\x96\x81";
} // namespace

Cohere2Transcriber::Cohere2Transcriber(
    const std::filesystem::path &model_directory, mx::Dtype dtype,
    int encoder_bits)
    : model_(model_directory, dtype, encoder_bits) {
  const nlohmann::json tokenizer =
      omni_common::ReadJson(model_directory / "tokenizer.json");
  const nlohmann::json &vocabulary = tokenizer.at("model").at("vocab");
  pieces_.resize(vocabulary.size());
  for (const auto &[piece, id] : vocabulary.items()) {
    const int index = id.get<int>();
    if (index < 0 || index >= static_cast<int>(pieces_.size())) {
      throw std::runtime_error("tokenizer.json has an id out of range");
    } else {
    }
    pieces_[index] = piece;
    ids_by_piece_.insert_or_assign(piece, index);
  }
  is_special_.assign(pieces_.size(), false);
  for (const nlohmann::json &added : tokenizer.at("added_tokens")) {
    const int id = added.at("id").get<int>();
    if (id >= 0 && id < static_cast<int>(pieces_.size()) &&
        added.value("special", false)) {
      is_special_[id] = true;
    } else {
    }
    ids_by_piece_.insert_or_assign(added.at("content").get<std::string>(), id);
  }
  for (const std::string &piece : pieces_) {
    const bool byte =
        piece.size() == 6 && piece.starts_with("<0x") && piece.ends_with(">");
    byte_values_.push_back(byte ? std::stoi(piece.substr(3, 2), nullptr, 16)
                                : -1);
  }
  if (static_cast<int>(pieces_.size()) != model_.config().vocabulary_size) {
    throw std::runtime_error(
        "tokenizer.json and config.json differ in vocabulary size");
  } else {
  }
}

int Cohere2Transcriber::TokenId(const std::string &content) const {
  const auto found = ids_by_piece_.find(content);
  if (found == ids_by_piece_.end()) {
    throw std::runtime_error("tokenizer.json has no " + content);
  } else {
  }
  return found->second;
}

std::string Cohere2Transcriber::LanguageCode(const std::string &language) {
  static const std::map<std::string, std::string> table = {
      {"arabic", "ar"},     {"ar", "ar"}, {"german", "de"},     {"de", "de"},
      {"greek", "el"},      {"el", "el"}, {"english", "en"},    {"en", "en"},
      {"spanish", "es"},    {"es", "es"}, {"french", "fr"},     {"fr", "fr"},
      {"italian", "it"},    {"it", "it"}, {"japanese", "ja"},   {"ja", "ja"},
      {"korean", "ko"},     {"ko", "ko"}, {"dutch", "nl"},      {"nl", "nl"},
      {"polish", "pl"},     {"pl", "pl"}, {"portuguese", "pt"}, {"pt", "pt"},
      {"vietnamese", "vi"}, {"vi", "vi"}, {"chinese", "zh"},    {"zh", "zh"},
  };
  const auto found = table.find(omni_common::AsciiLowercase(language));
  return found == table.end() ? std::string() : found->second;
}

std::vector<int>
Cohere2Transcriber::PromptIds(const Cohere2Options &options) const {
  options.Validate();
  const std::string language = LanguageCode(options.language);
  return {model_.config().decoder_start_token_id,
          TokenId("<|startofcontext|>"),
          TokenId("<|startoftranscript|>"),
          TokenId("<|pnc|>"),
          TokenId("<|" + options.transcript_mode + "|>"),
          TokenId(language.empty() ? "<|unklang|>" : "<|" + language + "|>")};
}

std::string
Cohere2Transcriber::DecodeText(const std::vector<int> &token_ids) const {
  std::string text;
  for (const int id : token_ids) {
    if (id < 0 || id >= static_cast<int>(pieces_.size()) || is_special_[id]) {
      continue;
    } else {
    }
    const std::string &piece = pieces_[id];
    const int byte = byte_values_[id];
    if (byte >= 0) {
      text.push_back(static_cast<char>(byte));
      continue;
    } else {
    }
    size_t start = 0;
    for (size_t found = piece.find(kWordBoundary); found != std::string::npos;
         found = piece.find(kWordBoundary, start)) {
      text.append(piece, start, found - start);
      text.push_back(' ');
      start = found + kWordBoundary.size();
    }
    text.append(piece, start, std::string::npos);
  }
  return omni_common::StripUnicodeWhitespace(omni_common::FromUtf8Lossy(text));
}

std::vector<Cohere2Transcriber::ChunkResult>
Cohere2Transcriber::TranscribeChunks(
    const std::vector<std::vector<float>> &chunks,
    const std::vector<int> &prompt_ids, int max_new_tokens, float temperature,
    bool stop_on_token_loop, const std::atomic<bool> &cancel) const {
  const int rows = static_cast<int>(chunks.size());
  std::vector<ChunkResult> results(rows);
  const int prompt_length = static_cast<int>(prompt_ids.size());
  const int token_budget =
      std::min(max_new_tokens,
               std::max(0, model_.config().max_positions - prompt_length));
  if (token_budget <= 0) {
    return results;
  } else {
  }
  // Note (XXXXRT666): one chunk's encoder is queued while the one before it
  // finishes, so a cancel waits for at most one more chunk.
  std::vector<mx::array> states;
  std::vector<int> frame_counts;
  for (const std::vector<float> &samples : chunks) {
    states.push_back(model_.Encode(samples));
    mx::async_eval(states.back());
    frame_counts.push_back(states.back().shape(1));
    if (states.size() > 1) {
      mx::eval(states[states.size() - 2]);
    } else {
    }
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
  }
  // Note (XXXXRT666): the chunks decode as rows of one batch: memory padded to
  // the longest, the padding hidden from cross-attention.
  const int frames =
      *std::max_element(frame_counts.begin(), frame_counts.end());
  std::optional<mx::array> memory_mask;
  if (*std::min_element(frame_counts.begin(), frame_counts.end()) < frames) {
    for (int row = 0; row < rows; ++row) {
      states[row] = mx::pad(states[row],
                            {{0, 0}, {0, frames - frame_counts[row]}, {0, 0}});
    }
    const mx::array lengths = mx::reshape(
        mx::array(frame_counts.data(), {rows}, mx::int32), {rows, 1, 1, 1});
    memory_mask = mx::astype(
        mx::where(mx::less(mx::reshape(mx::arange(frames, mx::int32),
                                       {1, 1, 1, frames}),
                           lengths),
                  mx::array(0.0f),
                  mx::array(-std::numeric_limits<float>::infinity())),
        states.front().dtype());
  } else {
  }
  mx::array memory = rows == 1 ? states.front() : mx::concatenate(states, 0);
  std::vector<DecoderLayerCache> caches(model_.config().decoder_layer_count);
  const auto next_token = [&](const mx::array &logits) {
    if (temperature == 0.0f) {
      return mx::argmax(logits, -1);
    } else {
      return mx::random::categorical(
          mx::divide(logits, mx::array(temperature, logits.dtype())));
    }
  };
  std::vector<int32_t> prompt_rows;
  for (int row = 0; row < rows; ++row) {
    prompt_rows.insert(prompt_rows.end(), prompt_ids.begin(), prompt_ids.end());
  }
  const mx::array prompt(prompt_rows.data(), {rows, prompt_length}, mx::int32);
  mx::array token =
      next_token(model_.Decode(prompt, 0, memory, memory_mask, caches));
  mx::async_eval({token});
  std::vector<std::vector<int>> generated_ids(rows);
  std::vector<bool> looped(rows, false);
  // Note (XXXXRT666): the rows still decoding, by chunk; a finished row leaves
  // the batch.
  std::vector<int> active(rows);
  for (int row = 0; row < rows; ++row) {
    active[row] = row;
  }
  const int end_of_text = model_.config().end_of_text_token_id;
  for (int step = 0; !active.empty(); ++step) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else if (step == token_budget) {
      for (const int row : active) {
        results[row].reached_token_limit = true;
      }
      break;
    } else {
    }
    const int batch = static_cast<int>(active.size());
    const mx::array current = token;
    // Note (khazic): the next step is queued before this token is read, so the
    // GPU decodes while the end of text is checked.
    if (step + 1 < token_budget) {
      token = next_token(model_.Decode(mx::reshape(current, {batch, 1}),
                                       prompt_length + step, memory,
                                       memory_mask, caches));
      mx::async_eval({token});
    } else {
    }
    mx::eval(current);
    const uint32_t *token_ids = current.data<uint32_t>();
    std::vector<int32_t> kept;
    for (int position = 0; position < batch; ++position) {
      const int row = active[position];
      if (static_cast<int>(token_ids[position]) == end_of_text) {
        continue;
      } else {
      }
      generated_ids[row].push_back(static_cast<int>(token_ids[position]));
      if (stop_on_token_loop && omni_common::IsTokenLoop(generated_ids[row])) {
        looped[row] = true;
        continue;
      } else {
      }
      kept.push_back(position);
    }
    if (static_cast<int>(kept.size()) < batch && !kept.empty()) {
      const mx::array keep(kept.data(), {static_cast<int>(kept.size())},
                           mx::int32);
      token = mx::take(token, keep, 0);
      memory = mx::take(memory, keep, 0);
      if (memory_mask.has_value()) {
        memory_mask = mx::take(*memory_mask, keep, 0);
      } else {
      }
      for (DecoderLayerCache &cache : caches) {
        cache.self_attention.KeepRows(keep);
        cache.cross_keys = mx::take(*cache.cross_keys, keep, 0);
        cache.cross_values = mx::take(*cache.cross_values, keep, 0);
      }
      // Note (XXXXRT666): the smaller batch's buffers fit none of the larger
      // one's.
      mx::clear_cache();
    } else {
    }
    std::vector<int> still_active;
    for (const int position : kept) {
      still_active.push_back(active[position]);
    }
    active = std::move(still_active);
  }
  for (int row = 0; row < rows; ++row) {
    results[row].token_ids =
        looped[row] ? omni_common::CollapseTokenLoop(generated_ids[row])
                    : std::move(generated_ids[row]);
  }
  return results;
}

void Cohere2Options::Validate() const {
  if (transcript_mode != "verbatim" && transcript_mode != "clean") {
    throw std::invalid_argument("transcript_mode must be verbatim or clean");
  } else if (max_new_tokens < 0) {
    throw std::invalid_argument("max_new_tokens must be nonnegative");
  } else if (!std::isfinite(temperature) || temperature < 0) {
    throw std::invalid_argument("temperature must be nonnegative");
  } else if (!std::isfinite(chunk_duration_seconds) ||
             chunk_duration_seconds < 2 ||
             chunk_duration_seconds > kModelWindowSeconds) {
    throw std::invalid_argument(
        "chunk_duration must be between 2 and 35 seconds");
  } else if (!std::isfinite(min_chunk_duration_seconds) ||
             min_chunk_duration_seconds < 0 ||
             min_chunk_duration_seconds > chunk_duration_seconds) {
    throw std::invalid_argument(
        "min_chunk_duration must be between 0 and chunk_duration");
  } else {
  }
}

omni_common::TranscriptionResult
Cohere2Transcriber::Transcribe(const std::vector<float> &samples,
                               const Cohere2Options &options,
                               const std::atomic<bool> &cancel) const {
  const std::vector<int> prompt_ids = PromptIds(options);
  const std::string language = LanguageCode(options.language);
  omni_common::TranscriptionResult result;
  if (!language.empty()) {
    result.language = language;
  } else {
  }
  result.finish_reason = omni_common::FinishReason::kStop;
  if (samples.empty()) {
    return result;
  } else {
  }
  const float sample_rate = static_cast<float>(omni_common::kSampleRate);
  const size_t max_chunk =
      static_cast<size_t>(options.chunk_duration_seconds * sample_rate);
  const size_t search = std::min(
      max_chunk, static_cast<size_t>(kChunkSearchSeconds * sample_rate));
  const std::vector<std::pair<size_t, size_t>> chunks =
      omni_common::BoundedEnergyCutChunks(
          samples, max_chunk, search,
          static_cast<size_t>(kChunkEnergyWindowSeconds * sample_rate),
          std::min(max_chunk / 2,
                   static_cast<size_t>(omni_common::kSampleRate)));
  const size_t min_chunk_samples = static_cast<size_t>(
      std::max(0.0f, options.min_chunk_duration_seconds) * sample_rate);
  // Note (luwux): a chunk with no sample above the silence peak is not
  // decoded, since Cohere Transcribe 2 Nano writes a phrase for silence.
  std::vector<std::pair<size_t, size_t>> audible;
  for (const auto &[start, end] : chunks) {
    if (!omni_common::PeakIsSilent(samples.data() + start, end - start,
                                   kSilentPeak)) {
      audible.emplace_back(start, end);
    } else {
    }
  }
  int remaining_tokens = options.max_new_tokens != 0
                             ? options.max_new_tokens
                             : model_.config().max_positions;
  std::vector<std::string> texts;
  // Note (XXXXRT666): chunks decode a batch at a time, each row with the
  // budget left when its batch starts; the budget is then spent in chunk order.
  for (size_t first = 0; first < audible.size() && remaining_tokens > 0;
       first += kBatchChunks) {
    std::vector<std::vector<float>> batch;
    for (size_t index = first;
         index < std::min(audible.size(), first + kBatchChunks); ++index) {
      std::vector<float> chunk(samples.begin() + audible[index].first,
                               samples.begin() + audible[index].second);
      if (chunks.size() > 1 && chunk.size() < min_chunk_samples) {
        chunk.resize(min_chunk_samples, 0.0f);
      } else {
      }
      batch.push_back(std::move(chunk));
    }
    std::vector<ChunkResult> decoded = TranscribeChunks(
        batch, prompt_ids, remaining_tokens, options.temperature,
        options.stop_on_token_loop, cancel);
    for (ChunkResult &chunk_result : decoded) {
      if (remaining_tokens <= 0) {
        break;
      } else {
      }
      std::vector<int> &token_ids = chunk_result.token_ids;
      if (static_cast<int>(token_ids.size()) >= remaining_tokens) {
        token_ids.resize(remaining_tokens);
        chunk_result.reached_token_limit = true;
      } else {
      }
      const int generated_token_count = static_cast<int>(token_ids.size());
      remaining_tokens = std::max(0, remaining_tokens - generated_token_count);
      result.generated_token_count += generated_token_count;
      if (chunk_result.reached_token_limit) {
        result.finish_reason = omni_common::FinishReason::kLength;
      } else {
      }
      texts.push_back(DecodeText(token_ids));
    }
  }
  result.text = omni_common::JoinTranscriptParts(texts);
  if (chunks.size() > 1) {
    result.window_texts = texts;
  } else {
  }
  return result;
}

} // namespace cohere2_transcribe
