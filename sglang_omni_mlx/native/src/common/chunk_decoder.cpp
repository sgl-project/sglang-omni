// SPDX-License-Identifier: Apache-2.0
#include "common/chunk_decoder.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "common/generation.h"
#include "common/text.h"

namespace omni_common {

namespace mx = mlx::core;

namespace {

// Note (XXXXRT666): chunks decoded together; each row keeps its cross- and
// self-attention keys, about 20 MB a row at 24 s and a few hundred tokens.
constexpr size_t kBatchChunks = 8;

// Each chunk's tokens, the chunks decoded as rows of one batch, each with
// max_new_tokens.
std::vector<ChunkTokens>
DecodeBatch(const ChunkModel &model,
            const std::vector<std::vector<float>> &chunks,
            const ChunkDecodeOptions &options, int max_new_tokens,
            const std::atomic<bool> &cancel) {
  const int rows = static_cast<int>(chunks.size());
  std::vector<ChunkTokens> results(rows);
  const int prompt_length = static_cast<int>(options.prompt_ids.size());
  const int token_budget = std::min(
      max_new_tokens, std::max(0, model.max_positions - prompt_length));
  if (token_budget <= 0) {
    return results;
  } else {
  }
  // Note (XXXXRT666): one chunk's encoder is queued while the one before it
  // finishes, so a cancel waits for at most one more chunk.
  std::vector<mx::array> states;
  std::vector<int> frame_counts;
  for (const std::vector<float> &samples : chunks) {
    states.push_back(model.encode(samples));
    mx::async_eval(states.back());
    frame_counts.push_back(states.back().shape(1));
    if (states.size() > 1) {
      mx::eval(states[states.size() - 2]);
    } else {
    }
    if (cancel.load()) {
      throw GenerationCancelled();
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
  std::vector<DecoderLayerCache> caches(model.decoder_layer_count);
  const auto next_token = [&](const mx::array &logits) {
    if (options.temperature == 0.0f) {
      return mx::argmax(logits, -1);
    } else {
      return mx::random::categorical(
          mx::divide(logits, mx::array(options.temperature, logits.dtype())));
    }
  };
  std::vector<int32_t> prompt_rows;
  for (int row = 0; row < rows; ++row) {
    prompt_rows.insert(prompt_rows.end(), options.prompt_ids.begin(),
                       options.prompt_ids.end());
  }
  const mx::array prompt(prompt_rows.data(), {rows, prompt_length}, mx::int32);
  mx::array token =
      next_token(model.decode(prompt, 0, memory, memory_mask, caches));
  mx::async_eval({token});
  // Note (XXXXRT666): the rows still decoding, by chunk; a finished row leaves
  // the batch, so the others stop paying for it.
  std::vector<int> active(rows);
  for (int row = 0; row < rows; ++row) {
    active[row] = row;
  }
  for (int step = 0; !active.empty(); ++step) {
    if (cancel.load()) {
      throw GenerationCancelled();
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
      token = next_token(model.decode(mx::reshape(current, {batch, 1}),
                                      prompt_length + step, memory, memory_mask,
                                      caches));
      mx::async_eval({token});
    } else {
    }
    mx::eval(current);
    const uint32_t *token_ids = current.data<uint32_t>();
    std::vector<int32_t> kept;
    for (int position = 0; position < batch; ++position) {
      std::vector<int> &generated_ids = results[active[position]].token_ids;
      if (static_cast<int>(token_ids[position]) == model.end_of_text_id) {
        continue;
      } else {
      }
      generated_ids.push_back(static_cast<int>(token_ids[position]));
      if (options.stop_on_token_loop && IsTokenLoop(generated_ids)) {
        generated_ids = CollapseTokenLoop(generated_ids);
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
      KeepCacheRows(caches, keep);
      // Note (XXXXRT666): the smaller batch's buffers fit none of the larger
      // one's, which would otherwise stay cached.
      mx::clear_cache();
    } else {
    }
    std::vector<int> still_active;
    for (const int position : kept) {
      still_active.push_back(active[position]);
    }
    active = std::move(still_active);
  }
  return results;
}

} // namespace

std::vector<ChunkTokens>
DecodeChunks(const ChunkModel &model, const std::vector<float> &samples,
             const std::vector<std::pair<size_t, size_t>> &chunks,
             const ChunkDecodeOptions &options,
             const std::atomic<bool> &cancel) {
  std::vector<ChunkTokens> results;
  int remaining_tokens = options.max_new_tokens.value_or(model.max_positions);
  // Note (XXXXRT666): each row decodes with the budget left when its batch
  // starts; greedy decoding stops a row's tokens where a smaller budget would,
  // so the budget is then spent in chunk order.
  for (size_t first = 0; first < chunks.size() && remaining_tokens > 0;
       first += kBatchChunks) {
    std::vector<std::vector<float>> batch;
    for (size_t index = first;
         index < std::min(chunks.size(), first + kBatchChunks); ++index) {
      std::vector<float> chunk(samples.begin() + chunks[index].first,
                               samples.begin() + chunks[index].second);
      chunk.resize(std::max(chunk.size(), options.min_chunk_samples), 0.0f);
      batch.push_back(std::move(chunk));
    }
    for (ChunkTokens &chunk :
         DecodeBatch(model, batch, options, remaining_tokens, cancel)) {
      if (options.max_new_tokens.has_value()) {
        if (remaining_tokens <= 0) {
          break;
        } else if (static_cast<int>(chunk.token_ids.size()) >=
                   remaining_tokens) {
          chunk.token_ids.resize(remaining_tokens);
          chunk.reached_token_limit = true;
        } else {
        }
        remaining_tokens -= static_cast<int>(chunk.token_ids.size());
      } else {
      }
      results.push_back(std::move(chunk));
    }
  }
  return results;
}

} // namespace omni_common
