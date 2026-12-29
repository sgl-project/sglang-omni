// SPDX-License-Identifier: Apache-2.0
#include "runtime/decoder.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/generation.h"
#include "runtime/guesses.h"

namespace omni_executorch {

namespace {

constexpr int kDraftTokens = 7;
constexpr int kMostProposedGuesses = 32;
constexpr int kRowStep = 32;
// The programs with any number of rows take no fewer.
constexpr int kLeastRows = 2;

int CommonLength(const std::vector<int64_t> &left,
                 const std::vector<int64_t> &right) {
  const auto end =
      std::mismatch(left.begin(), left.end(), right.begin(), right.end());
  return static_cast<int>(end.first - left.begin());
}

} // namespace

Decoder::Decoder(const std::filesystem::path &directory,
                 const nlohmann::json &settings)
    : cache_length_(settings.at("cache_length")),
      spare_length_(settings.at("spare_cache_length")),
      hidden_size_(settings.at("hidden_size")),
      most_rows_(settings.at("prefill_rows")),
      fixed_output_rows_(settings.at("fixed_output_rows")),
      fixed_lengths_(settings.at("fixed_rows").get<std::vector<int>>()),
      program_(directory, "decoder") {
  if (cache_length_ != KvCache::kRows) {
    throw std::runtime_error("Unexpected decoder KV length");
  }
  const size_t audio_bytes =
      static_cast<size_t>(most_rows_) * hidden_size_ * sizeof(uint16_t);
  audio_ = AllocateOnDevice(audio_bytes);
  CheckCuda(cudaMemsetAsync(audio_.get(), 0, audio_bytes, cudaStreamPerThread));
  const size_t input_bytes = 4 * Aligned(most_rows_ * sizeof(int64_t));
  host_inputs_ = AllocatePinned(input_bytes);
  inputs_ = AllocateOnDevice(input_bytes);
  host_tokens_ = AllocatePinned(most_rows_ * sizeof(int64_t));
  auto buffers = cache_.Allocate();
  {
    executorch::backends::cuda::StorageScope scope(buffers);
    program_.LoadMethod("prefill");
    program_.LoadMethod("round");
    for (const int rows : fixed_lengths_) {
      program_.LoadMethod("prefill_" + std::to_string(rows));
    }
  }
  for (const auto &[name, buffer] : buffers) {
    if (!buffer.bindings) {
      throw std::runtime_error("Missing decoder KV buffer " + name);
    }
  }
  ChooseFixedRows();
}

uint16_t *Decoder::AudioRow(int row) const {
  return static_cast<uint16_t *>(audio_.get()) +
         static_cast<size_t>(row) * hidden_size_;
}

// Finds the numbers of rows for which this GPU runs a fixed length faster than
// the exact one.
void Decoder::ChooseFixedRows() {
  const int longest = fixed_lengths_.back();
  ReserveRows(longest);
  std::vector<int64_t> positions(std::max(longest, fixed_output_rows_));
  std::iota(positions.begin(), positions.end(), 0);
  const DeviceMemory numbers = OnDevice(positions);
  const DeviceMemory token_ids = OnDevice(std::vector<int64_t>(longest, 0));
  const DeviceMemory audio_rows = OnDevice(std::vector<int64_t>(longest, -1));
  const auto milliseconds = [&](const std::string &method, int rows,
                                int output_rows) {
    const std::vector<executorch::extension::TensorPtr> inputs = {
        DeviceTensor(token_ids.get(), {1, rows}, ElementType::kInt64),
        DeviceTensor(AudioRow(0), {rows, hidden_size_}, ElementType::kBfloat16),
        DeviceTensor(audio_rows.get(), {rows}, ElementType::kInt64),
        DeviceTensor(numbers.get(), {rows}, ElementType::kInt64),
        DeviceTensor(numbers.get(), {output_rows}, ElementType::kInt64)};
    return ShortestMilliseconds([&] { program_.Run(method, inputs); });
  };
  std::map<int, double> exact;
  // note (XXXXRT): twice, because an idle GPU needs some work before it runs at
  // full speed.
  for (int pass = 0; pass < 2; ++pass) {
    for (int rows = kRowStep; rows <= longest; rows += kRowStep) {
      exact[rows] = milliseconds("prefill", rows, 1);
    }
  }
  int shorter = 0;
  for (const int length : fixed_lengths_) {
    const double fixed = milliseconds("prefill_" + std::to_string(length),
                                      length, fixed_output_rows_);
    for (int rows = shorter + kRowStep; rows <= length; rows += kRowStep) {
      if (fixed < exact.at(rows)) {
        fixed_rows_[rows] = length;
      } else {
      }
    }
    shorter = length;
  }
}

void Decoder::Positions::Append(const std::vector<int> &new_token_ids) {
  token_ids.insert(token_ids.end(), new_token_ids.begin(), new_token_ids.end());
  contents.insert(contents.end(), new_token_ids.begin(), new_token_ids.end());
  audio_rows.resize(token_ids.size(), -1);
}

void Decoder::Positions::Truncate(int length) {
  token_ids.resize(length);
  contents.resize(length);
  audio_rows.resize(length);
}

Decoder::Positions Decoder::PositionsOf(const Prompt &prompt) const {
  Positions positions;
  positions.token_ids.assign(prompt.token_ids.begin(), prompt.token_ids.end());
  positions.audio_rows.assign(prompt.token_ids.size(), -1);
  positions.contents = positions.token_ids;
  size_t position = 0;
  int64_t row = 0;
  for (const EncodedWindow &window : prompt.windows) {
    for (int i = 0; i < window.row_count; ++i) {
      while (position < prompt.token_ids.size() &&
             prompt.token_ids[position] != prompt.audio_token_id) {
        ++position;
      }
      if (position == prompt.token_ids.size()) {
        return positions;
      } else {
      }
      positions.audio_rows[position] = row++;
      // Below every token, and the same for the same row of the same window.
      positions.contents[position] =
          -(window.id * static_cast<int64_t>(most_rows_) + i + 1);
      ++position;
    }
  }
  return positions;
}

// A live preview and the final transcription, whose dictionary the preview does
// not have, each keep one of the caches this way.
void Decoder::ChooseCache(const Positions &positions) {
  const auto kept_minus_lost = [&](const std::vector<int64_t> &contents) {
    return 2 * CommonLength(contents, positions.contents) -
           static_cast<int>(contents.size());
  };
  if (kept_minus_lost(spare_contents_) <= kept_minus_lost(contents_)) {
    return;
  } else {
  }
  const auto filled =
      static_cast<int>(std::max(contents_.size(), spare_contents_.size()));
  cache_.Exchange(filled);
  contents_.resize(
      std::min(contents_.size(), static_cast<size_t>(spare_length_)));
  std::swap(contents_, spare_contents_);
}

void Decoder::ReserveRows(int rows) {
  cache_.Reserve(rows, static_cast<int>(spare_contents_.size()));
  // Drop only the end of the spare prefix that this write will overwrite.
  const size_t remaining = cache_.Capacity() - rows;
  if (spare_contents_.size() > remaining) {
    spare_contents_.resize(remaining);
  }
}

void Decoder::ReleaseAfterFinal() {
  if (cache_.Capacity() > KvCache::kRowsPerGroup) {
    contents_.clear();
    spare_contents_.clear();
    cache_.ReleaseAfterFinal();
  }
}

std::vector<int> Decoder::ReadTokens(const executorch::aten::Tensor &tokens) {
  CopyToHost(host_tokens_.get(), tokens.const_data_ptr(), tokens.nbytes());
  const auto *first = static_cast<const int64_t *>(host_tokens_.get());
  return {first, first + tokens.numel()};
}

std::vector<int> Decoder::Fill(const Positions &positions, int start,
                               const std::vector<EncodedWindow> &windows,
                               int output_count,
                               const std::atomic<bool> &cancel) {
  const int end = positions.size();
  while (end - start > most_rows_) {
    ThrowIfCancelled(cancel);
    // The last step has all the rows whose outputs are asked for.
    const int count =
        std::min(most_rows_, end - start - std::max(kLeastRows, output_count));
    FillStep(positions, start, count, windows, 1);
    start += count;
  }
  ThrowIfCancelled(cancel);
  return FillStep(positions, start, end - start, windows, output_count);
}

std::vector<int> Decoder::FillStep(const Positions &positions, int start,
                                   int count,
                                   const std::vector<EncodedWindow> &windows,
                                   int output_count) {
  const auto fixed = fixed_rows_.find(RoundUp(count, kRowStep));
  const bool is_fixed = fixed != fixed_rows_.end() &&
                        output_count <= fixed_output_rows_ &&
                        start + fixed->second <= cache_length_;
  // note (XXXXRT): the rows after the end are filler, which later calls
  // overwrite before anything reads it.
  const int rows = is_fixed ? fixed->second : count;
  ReserveRows(start + rows);
  const int output_rows = is_fixed ? fixed_output_rows_ : output_count;

  const auto first = positions.audio_rows.begin() + start;
  const auto last = first + count;
  const auto first_audio =
      std::find_if(first, last, [](int64_t row) { return row >= 0; });
  const int64_t audio_start = first_audio == last ? 0 : *first_audio;
  const int64_t audio_end =
      first_audio == last ? 0 : *std::max_element(first_audio, last) + 1;
  int64_t window_start = 0;
  for (const EncodedWindow &window : windows) {
    const int64_t copied_start = std::max(window_start, audio_start);
    const int64_t copied_end =
        std::min(window_start + window.row_count, audio_end);
    if (copied_start < copied_end) {
      CopyOnDevice(AudioRow(static_cast<int>(copied_start - audio_start)),
                   static_cast<const uint16_t *>(window.rows) +
                       (copied_start - window_start) * hidden_size_,
                   (copied_end - copied_start) * hidden_size_ *
                       sizeof(uint16_t));
    } else {
    }
    window_start += window.row_count;
  }
  const int audio_row_count =
      is_fixed
          ? rows
          : std::max(kLeastRows, static_cast<int>(audio_end - audio_start));

  const size_t input_values = Aligned(rows * sizeof(int64_t)) / sizeof(int64_t);
  auto *host = static_cast<int64_t *>(host_inputs_.get());
  const auto first_token = positions.token_ids.begin() + start;
  std::fill(std::copy(first_token, first_token + count, host), host + rows, 0);
  int64_t *host_rows = host + input_values;
  std::fill(std::transform(
                first, last, host_rows,
                [&](int64_t row) { return row < 0 ? row : row - audio_start; }),
            host_rows + rows, -1);
  int64_t *host_positions = host_rows + input_values;
  std::iota(host_positions, host_positions + rows, start);
  int64_t *host_outputs = host_positions + input_values;
  for (int i = 0; i < output_rows; ++i) {
    host_outputs[i] = std::min(count - output_count + i, rows - 1);
  }
  const auto *device = static_cast<const int64_t *>(inputs_.get());
  CopyToDevice(inputs_.get(), host,
               (3 * input_values + output_rows) * sizeof(int64_t));
  contents_.resize(start);
  std::vector<int> predicted = ReadTokens(program_.Run(
      is_fixed ? "prefill_" + std::to_string(rows) : "prefill",
      {DeviceTensor(device, {1, rows}, ElementType::kInt64),
       DeviceTensor(AudioRow(0), {audio_row_count, hidden_size_},
                    ElementType::kBfloat16),
       DeviceTensor(device + input_values, {rows}, ElementType::kInt64),
       DeviceTensor(device + 2 * input_values, {rows}, ElementType::kInt64),
       DeviceTensor(device + 3 * input_values, {output_rows},
                    ElementType::kInt64)}));
  const auto first_content = positions.contents.begin() + start;
  contents_.insert(contents_.end(), first_content, first_content + count);
  predicted.resize(output_count);
  return predicted;
}

std::vector<int> Decoder::Round(int token) {
  ReserveRows(static_cast<int>(contents_.size()) + kDraftTokens + 1);
  constexpr size_t kPositionOffset = kAlignment / sizeof(int64_t);
  auto *host = static_cast<int64_t *>(host_inputs_.get());
  host[0] = token;
  host[kPositionOffset] = static_cast<int64_t>(contents_.size());
  CopyToDevice(inputs_.get(), host, 2 * kAlignment);
  const auto *device = static_cast<const int64_t *>(inputs_.get());
  std::vector<int> predicted = ReadTokens(program_.Run(
      "round",
      {DeviceTensor(device, {1}, ElementType::kInt64),
       DeviceTensor(device + kPositionOffset, {1}, ElementType::kInt64)}));
  const int accepted = predicted.front();
  predicted.erase(predicted.begin());
  predicted.resize(accepted + 1);
  contents_.push_back(token);
  contents_.insert(contents_.end(), predicted.begin(), predicted.end() - 1);
  return predicted;
}

DecodeStatistics Decoder::Decode(const Prompt &prompt,
                                 const std::vector<int> &guessed_ids,
                                 int max_new_tokens,
                                 const std::function<bool(int)> &commit,
                                 const std::atomic<bool> &cancel) {
  Positions positions = PositionsOf(prompt);
  const int prompt_length = static_cast<int>(prompt.token_ids.size());
  // note (XXXXRT): a round writes the last token and the draft's.
  const int room = cache_length_ - prompt_length - kDraftTokens - 1;
  if (room < 1) {
    throw omni_common::UnsupportedRequest(
        "the audio and its prompt take " + std::to_string(prompt_length) +
        " tokens, more than the " + std::to_string(cache_length_) +
        " these programs were exported for");
  } else {
  }
  const int limit = std::min(max_new_tokens, room);
  ChooseCache(positions);
  // The prompt's last positions give the first token.
  const int start = std::min(CommonLength(contents_, positions.contents),
                             prompt_length - kLeastRows);
  DecodeStatistics statistics;
  statistics.reused_prompt_token_count = start;

  Guesses guesses(guessed_ids);
  // All of them, as a row costs little next to another pass.
  const std::vector<int> proposed_first(
      guessed_ids.begin(),
      guessed_ids.begin() + std::min<size_t>(guessed_ids.size(),
                                             std::min(limit, most_rows_ / 2)));
  positions.Append(proposed_first);
  std::vector<int> predicted =
      Fill(positions, start, prompt.windows,
           static_cast<int>(proposed_first.size()) + 1, cancel);
  positions.Truncate(prompt_length);
  int accepted = guesses.Accept(proposed_first, predicted);
  statistics.verified_guess_token_count =
      static_cast<int>(proposed_first.size());
  statistics.accepted_guess_token_count = accepted;
  predicted.resize(accepted + 1);

  std::vector<int> output_ids;
  while (true) {
    for (const int token_id : predicted) {
      output_ids.push_back(token_id);
      if (commit(token_id) || static_cast<int>(output_ids.size()) == limit) {
        return statistics;
      } else {
      }
    }
    ThrowIfCancelled(cancel);
    positions.Append(predicted);
    // The cache lacks the last token, and can have guesses that did not hold.
    const int position = positions.size() - 1;
    contents_.resize(position);
    const std::vector<int> proposed =
        guesses.Propose(output_ids, std::min(kMostProposedGuesses,
                                             cache_length_ - position - 1));
    if (proposed.empty()) {
      predicted = Round(output_ids.back());
      ++statistics.draft.verify_round_count;
      statistics.draft.proposed_token_count += kDraftTokens;
      statistics.draft.accepted_token_count +=
          static_cast<int>(predicted.size()) - 1;
    } else {
      positions.Append(proposed);
      const int count = static_cast<int>(proposed.size()) + 1;
      predicted = FillStep(positions, position, count, prompt.windows, count);
      positions.Truncate(position + 1);
      accepted = guesses.Accept(proposed, predicted);
      predicted.resize(accepted + 1);
    }
  }
}

void Decoder::Prefill(const Prompt &prompt, const std::atomic<bool> &cancel) {
  const Positions positions = PositionsOf(prompt);
  if (positions.size() > cache_length_) {
    return;
  } else {
  }
  ChooseCache(positions);
  const int length = positions.size();
  const int common = CommonLength(contents_, positions.contents);
  if (length - common >= kLeastRows) {
    Fill(positions, common, prompt.windows, 1, cancel);
  } else {
  }
}

} // namespace omni_executorch
