// SPDX-License-Identifier: Apache-2.0
#include "whisper/whisper_decoder.h"

#include <algorithm>
#include <span>
#include <utility>

#include "common/generation.h"

namespace whisper {

namespace mx = mlx::core;

namespace {

constexpr float kSuppressedLogit = -1e9f;
// Windows decoded together; their cross-attention keys and values take about
// 250 MB each on large-v3.
constexpr size_t kBatchWindows = 8;

// -1e9 at the given ids, 0 elsewhere; absent when no id is in range.
std::optional<mx::array> SuppressionMask(const std::vector<int> &token_ids,
                                         int vocabulary_size) {
  std::vector<float> mask(vocabulary_size, 0.0f);
  bool suppresses = false;
  for (const int id : token_ids) {
    if (id >= 0 && id < vocabulary_size) {
      mask[id] = kSuppressedLogit;
      suppresses = true;
    } else {
    }
  }
  if (!suppresses) {
    return std::nullopt;
  } else {
    return mx::array(mask.data(), {vocabulary_size}, mx::float32);
  }
}

} // namespace

WhisperDecoder::WhisperDecoder(const std::filesystem::path &model_directory,
                               const std::filesystem::path &draft_directory,
                               int draft_steps)
    : model_(model_directory), draft_steps_(draft_steps) {
  if (!draft_directory.empty()) {
    draft_.emplace(draft_directory, model_);
  } else {
  }
}

void WhisperDecoder::Suppress(const std::vector<int> &begin_ids,
                              const std::vector<int> &step_ids,
                              int first_timestamp_id) {
  const int vocabulary_size = model_.config().vocabulary_size;
  begin_suppression_ = SuppressionMask(begin_ids, vocabulary_size);
  step_suppression_ = SuppressionMask(step_ids, vocabulary_size);
  std::vector<int> timestamp_ids;
  for (int id = first_timestamp_id; id < vocabulary_size; ++id) {
    timestamp_ids.push_back(id);
  }
  timestamp_suppression_ = SuppressionMask(timestamp_ids, vocabulary_size);
}

std::vector<WindowTokens>
WhisperDecoder::Decode(const std::vector<float> &samples,
                       const std::vector<int> &prompt_ids, int end_of_text_id,
                       int max_new_tokens, float temperature,
                       const std::atomic<bool> &cancel) const {
  // Note (khazic): audio up to 30 s is one window; longer audio is cut every 30
  // s. Each window is padded with silence, or trimmed, to exactly 30 s and
  // decoded on its own.
  const size_t window_count = std::max<size_t>(
      1, (samples.size() + kWindowSampleCount - 1) / kWindowSampleCount);
  // Note (XXXXRT666): up to kBatchWindows windows decode together, so a step
  // costs about what one window's does; draft verification has per-window
  // cache positions, so the draft decodes one window at a time.
  const size_t max_batch_size =
      draft_.has_value() && temperature <= 0.0f ? 1 : kBatchWindows;
  std::vector<WindowTokens> results;
  for (size_t first_window = 0; first_window < window_count;) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    const size_t batch_size =
        std::min(max_batch_size, window_count - first_window);
    const size_t start = first_window * kWindowSampleCount;
    const size_t batch_sample_count = batch_size * kWindowSampleCount;
    const size_t end = std::min(start + batch_sample_count, samples.size());
    std::vector<float> window_samples(batch_sample_count, 0.0f);
    std::copy(samples.begin() + start, samples.begin() + end,
              window_samples.begin());
    // Each window is encoded on its own, which bounds the encoder's peak
    // memory; only the decoder steps run as a batch.
    std::vector<mx::array> window_states;
    for (size_t window = 0; window < batch_size; ++window) {
      window_states.push_back(model_.Encode(
          std::span<const float>(window_samples)
              .subspan(window * kWindowSampleCount, kWindowSampleCount),
          cancel));
    }
    const mx::array encoder_states = batch_size == 1
                                         ? window_states.front()
                                         : mx::concatenate(window_states, 0);
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    for (WindowTokens &window :
         DecodeWindows(encoder_states, prompt_ids, end_of_text_id,
                       max_new_tokens, temperature, cancel)) {
      results.push_back(std::move(window));
    }
    first_window += batch_size;
  }
  return results;
}

mx::array WhisperDecoder::NextToken(mx::array logits, bool first_step,
                                    float temperature) const {
  // Note (Jiaxin Deng): the float16 decoder's logits are suppressed and
  // ranked in float32, as the reference Whisper decoder does.
  logits = mx::astype(logits, mx::float32);
  if (first_step && begin_suppression_.has_value()) {
    logits = mx::add(logits, mx::astype(*begin_suppression_, logits.dtype()));
  } else {
  }
  if (step_suppression_.has_value()) {
    logits = mx::add(logits, mx::astype(*step_suppression_, logits.dtype()));
  } else {
  }
  if (timestamp_suppression_.has_value()) {
    logits =
        mx::add(logits, mx::astype(*timestamp_suppression_, logits.dtype()));
  } else {
  }
  if (temperature <= 0.0f) {
    return mx::argmax(logits, -1);
  } else {
    return mx::random::categorical(
        mx::divide(logits, mx::array(temperature, logits.dtype())));
  }
}

std::vector<WindowTokens> WhisperDecoder::DecodeWindows(
    const mx::array &encoder_states, const std::vector<int> &prompt_ids,
    int end_of_text_id, int max_new_tokens, float temperature,
    const std::atomic<bool> &cancel) const {
  const int window_count = encoder_states.shape(0);
  std::vector<DecoderLayerCache> caches(model_.config().text_layer_count);
  const int prompt_length = static_cast<int>(prompt_ids.size());
  const mx::array prompt = mx::broadcast_to(
      mx::array(prompt_ids.data(), {1, prompt_length}, mx::int32),
      {window_count, prompt_length});
  mx::array tokens = NextToken(
      model_.Decode(prompt, 0, encoder_states, caches, 1), true, temperature);
  mx::async_eval({tokens});
  if (draft_.has_value() && temperature <= 0.0f) {
    return {DecodeWithDraft(encoder_states, prompt, tokens, caches,
                            end_of_text_id, max_new_tokens, cancel)};
  } else {
  }
  std::vector<WindowTokens> results(window_count);
  // The window each batch row decodes; a finished window's row leaves the
  // batch, so later steps read only the unfinished windows' caches.
  std::vector<int> row_windows(window_count);
  for (int window = 0; window < window_count; ++window) {
    row_windows[window] = window;
  }
  for (int step = 0; !row_windows.empty(); ++step) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else if (step == max_new_tokens) {
      for (const int window : row_windows) {
        results[window].reached_token_limit = true;
      }
      break;
    } else {
    }
    const int batch = static_cast<int>(row_windows.size());
    const mx::array current = tokens;
    // Note (khazic): queue the next step before reading this token, so the GPU
    // decodes while the end of text is checked.
    if (step + 1 < max_new_tokens) {
      tokens = NextToken(model_.Decode(mx::reshape(current, {batch, 1}),
                                       prompt_length + step, encoder_states,
                                       caches, 1),
                         false, temperature);
      mx::async_eval({tokens});
    } else {
    }
    mx::eval(current);
    const uint32_t *token_ids = current.data<uint32_t>();
    std::vector<int32_t> kept_rows;
    std::vector<int> kept_windows;
    for (int row = 0; row < batch; ++row) {
      const int window = row_windows[row];
      if (static_cast<int>(token_ids[row]) == end_of_text_id) {
        continue;
      } else {
      }
      results[window].token_ids.push_back(static_cast<int>(token_ids[row]));
      kept_rows.push_back(row);
      kept_windows.push_back(window);
    }
    if (kept_windows.size() < row_windows.size() && !kept_windows.empty()) {
      const mx::array rows(kept_rows.data(),
                           {static_cast<int>(kept_rows.size())}, mx::int32);
      tokens = mx::take(tokens, rows, 0);
      KeepCacheRows(caches, rows);
    } else {
    }
    row_windows = std::move(kept_windows);
  }
  return results;
}

WindowTokens WhisperDecoder::DecodeWithDraft(
    const mx::array &encoder_states, const mx::array &prompt,
    const mx::array &first_token, std::vector<DecoderLayerCache> &caches,
    int end_of_text_id, int max_new_tokens,
    const std::atomic<bool> &cancel) const {
  std::vector<DecoderLayerCache> draft_caches(
      draft_->config().text_layer_count);
  // Note (XXXXRT666): only the draft's caches of the prompt are used; they are
  // evaluated with the first round's proposals.
  draft_->Decode(prompt, 0, encoder_states, draft_caches, 1);
  WindowTokens result;
  std::vector<int> &generated_ids = result.token_ids;
  // Positions the target's caches hold: the prompt, then the output before
  // the anchor.
  int position = prompt.shape(1);
  // Output before the anchor that the draft has not decoded yet.
  std::vector<int> undrafted_ids;
  int anchor = static_cast<int>(first_token.item<uint32_t>());
  while (true) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else if (anchor == end_of_text_id) {
      break;
    } else {
    }
    generated_ids.push_back(anchor);
    const int remaining =
        max_new_tokens - static_cast<int>(generated_ids.size());
    if (remaining == 0) {
      result.reached_token_limit = true;
      break;
    } else {
    }
    // Note (XXXXRT666): the target's token after the last accepted proposal
    // takes the last place of the budget, so the draft proposes one fewer.
    const int proposal_count = std::min(draft_steps_, remaining - 1);
    // Note (XXXXRT666): each proposal feeds the draft's next step on the GPU,
    // so a round reads back only the target's verdict.
    std::vector<mx::array> block = {mx::array({static_cast<uint32_t>(anchor)})};
    if (proposal_count > 0) {
      int draft_position = position - static_cast<int>(undrafted_ids.size());
      for (const int token_id : undrafted_ids) {
        draft_->Decode(mx::array(&token_id, {1, 1}, mx::int32), draft_position,
                       encoder_states, draft_caches, 1);
        ++draft_position;
      }
      undrafted_ids.clear();
      for (int i = 0; i < proposal_count; ++i) {
        block.push_back(NextToken(
            draft_->Decode(mx::reshape(block.back(), {1, 1}), position + i,
                           encoder_states, draft_caches, 1),
            false, 0.0f));
      }
    } else {
      undrafted_ids.push_back(anchor);
    }
    const int block_length = proposal_count + 1;
    const mx::array block_ids = mx::concatenate(block);
    const mx::array predictions =
        NextToken(model_.Decode(mx::reshape(block_ids, {1, block_length}),
                                position, encoder_states, caches, block_length),
                  false, 0.0f);
    mx::eval({block_ids, predictions});
    const uint32_t *block_values = block_ids.data<uint32_t>();
    const uint32_t *predicted_ids = predictions.data<uint32_t>();
    int accepted = 0;
    bool stopped = false;
    while (accepted < proposal_count &&
           block_values[accepted + 1] == predicted_ids[accepted]) {
      ++accepted;
      if (static_cast<int>(block_values[accepted]) == end_of_text_id) {
        stopped = true;
        break;
      } else {
        generated_ids.push_back(static_cast<int>(block_values[accepted]));
      }
    }
    ++result.draft_statistics.verify_round_count;
    result.draft_statistics.proposed_token_count += proposal_count;
    result.draft_statistics.accepted_token_count += accepted;
    if (stopped) {
      break;
    } else if (accepted < proposal_count) {
      TruncateCaches(caches, position + accepted + 1);
      TruncateCaches(draft_caches, position + accepted + 1);
    } else if (proposal_count > 0) {
      // Note (XXXXRT666): the draft proposed the last token without decoding
      // it.
      undrafted_ids.push_back(static_cast<int>(block_values[proposal_count]));
    } else {
    }
    anchor = static_cast<int>(predicted_ids[accepted]);
    position += accepted + 1;
  }
  return result;
}

} // namespace whisper
