// SPDX-License-Identifier: Apache-2.0
// Greedy decoding with the prefill and round programs of an exported folder.
// The preview and the final prompt share a pool of keys and values.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "common/transcription.h"
#include "nlohmann/json.hpp"
#include "runtime/kv_cache.h"
#include "runtime/programs.h"
#include "runtime/window_store.h"

namespace omni_executorch {

// Tokens, and the encoded audio whose rows take the place of the
// audio_token_id ones in order; without rows left, these stay as they are.
struct Prompt {
  std::vector<int> token_ids;
  int audio_token_id = 0;
  std::vector<EncodedWindow> windows;
};

struct DecodeStatistics {
  omni_common::DraftStatistics draft;
  int reused_prompt_token_count = 0;
  int verified_guess_token_count = 0;
  int accepted_guess_token_count = 0;
};

// Lives on one thread.
class Decoder {
public:
  Decoder(const std::filesystem::path &directory,
          const nlohmann::json &settings);

  // Decodes the prompt, then calls commit with each token until it returns
  // true, the cache is full or max_new_tokens are generated. guessed_ids,
  // tokens likely to come, change the time but not the output. Throws
  // GenerationCancelled soon after cancel is set.
  DecodeStatistics Decode(const Prompt &prompt,
                          const std::vector<int> &guessed_ids,
                          int max_new_tokens,
                          const std::function<bool(int)> &commit,
                          const std::atomic<bool> &cancel);
  void ReleaseAfterFinal();
  // Computes the prompt for a later one that begins with it.
  void Prefill(const Prompt &prompt, const std::atomic<bool> &cancel);

private:
  // What the program needs for each position: the token, the audio row or -1,
  // and a number that only the same token or the same audio has.
  struct Positions {
    std::vector<int64_t> token_ids;
    std::vector<int64_t> audio_rows;
    std::vector<int64_t> contents;

    int size() const { return static_cast<int>(token_ids.size()); }
    // Adds or drops tokens at the end.
    void Append(const std::vector<int> &new_token_ids);
    void Truncate(int length);
  };
  Positions PositionsOf(const Prompt &prompt) const;
  // Exchanges the cache with the spare one if that keeps more for this prompt
  // and loses less.
  void ChooseCache(const Positions &positions);
  void ReserveRows(int rows);
  // Fills the cache with positions from start on and returns the token after
  // each of the last output_count ones.
  std::vector<int> Fill(const Positions &positions, int start,
                        const std::vector<EncodedWindow> &windows,
                        int output_count, const std::atomic<bool> &cancel);
  std::vector<int> FillStep(const Positions &positions, int start, int count,
                            const std::vector<EncodedWindow> &windows,
                            int output_count);
  // One draft block after token: the tokens that hold.
  std::vector<int> Round(int token);
  std::vector<int> ReadTokens(const executorch::aten::Tensor &tokens);
  void ChooseFixedRows();
  uint16_t *AudioRow(int row) const;

  const int cache_length_;
  const int spare_length_;
  const int hidden_size_;
  const int most_rows_;
  const int fixed_output_rows_;
  const std::vector<int> fixed_lengths_;
  // The program's tensors and captured graphs borrow the cache addresses.
  KvCache cache_;
  Program program_;
  // What the filled positions of the cache that the programs use hold.
  std::vector<int64_t> contents_;
  // The same for the other cache, which is shorter.
  std::vector<int64_t> spare_contents_;
  // By the number of rows rounded up to a step, the fixed length to use.
  std::map<int, int> fixed_rows_;
  // The audio of one step.
  DeviceMemory audio_;
  PinnedMemory host_inputs_;
  DeviceMemory inputs_;
  PinnedMemory host_tokens_;
};

} // namespace omni_executorch
