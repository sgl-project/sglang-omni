// SPDX-License-Identifier: Apache-2.0
// Greedy transcription with the encode, prefill and round programs of one
// exported folder.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "log_mel.h"
#include "programs.h"
#include "vocabulary.h"

namespace executorch_asr {

struct Transcription {
  std::string text{};
  bool was_stopped = false;
  int token_count = 0;
  int round_count = 0;
  double encode_ms = 0;
  double prefill_ms = 0;
  double decode_ms = 0;
};

// Tokens of the previous transcription, which often differs from the next one
// in only a few places.
class Guesses {
public:
  explicit Guesses(std::vector<int64_t> tokens) : tokens_(std::move(tokens)) {}

  const std::vector<int64_t> &tokens() const { return tokens_; }
  // The number of proposed tokens that the model predicted.
  int Accept(std::span<const int64_t> proposed,
             std::span<const int64_t> predicted);
  // The guesses after the place near the last one used where the last two
  // tokens occur.
  std::vector<int64_t> Propose(const std::vector<int64_t> &tokens, int room);

private:
  std::vector<int64_t> tokens_;
  int next_ = 0;
  bool has_failed_ = false;
};

// Loads, transcribes and is destroyed on one thread.
class Recognizer {
public:
  Recognizer(const std::filesystem::path &folder, bool uses_cuda_graph);

  // Transcribes 16 kHz samples. If the previous recording was the beginning of
  // this one, what did not change is reused and its text is a guess for this
  // one. should_stop ends the transcription after the current decoding round.
  Transcription Transcribe(const std::vector<float> &samples,
                           const std::atomic<bool> &should_stop);

private:
  // The encoder and its inputs for a last 30 s window of
  // MOSS-Transcribe-Diarize whose silence starts after dense_frames.
  struct ThinnedWindow {
    std::string method;
    bool is_fixed = false;
    int dense_frames = 0;
    int mel_frames = 0;
    int kept_frames = 0;
    DeviceMemory sources;
    DeviceMemory positions;
    DeviceMemory log_counts;
  };

  struct Prompt {
    std::vector<int64_t> token_ids;
    // For each token the audio row that replaces it, or -1.
    std::vector<int64_t> audio_rows;
  };

  // The first audio rows are those of the previous recording.
  struct EncodedAudio {
    int row_count = 0;
    int held_row_count = 0;
    int whole_windows = 0;
  };

  void ChoosePrefills(const std::vector<int> &fixed_rows);
  void ChooseThinnedWindows(const std::vector<int> &fixed_frames);
  static ThinnedWindow
  MakeThinnedWindow(int dense_frames, const std::string &method, bool is_fixed);

  EncodedAudio EncodeQwen(const std::vector<float> &samples, int held_windows);
  EncodedAudio EncodeMoss(const std::vector<float> &samples, int held_windows);
  void EncodeWindows(int first_window, int end_window, int last_row_count);
  executorch::aten::Tensor RunThinnedWindow(const ThinnedWindow &window,
                                            int audio_frames, const void *mel);

  Prompt MakePrompt(int audio_row_count) const;
  // Stores token_ids from position start on and returns the token after each
  // of the last output_count ones.
  std::vector<int64_t> Prefill(const std::vector<int64_t> &token_ids,
                               const std::vector<int64_t> &audio_rows,
                               int audio_row_count, int start,
                               int output_count);
  // The number of draft tokens that the model accepted, and its own tokens.
  std::vector<int64_t> Round(int64_t token, int position);
  std::vector<int64_t> ReadTokens(const executorch::aten::Tensor &tokens);
  bool IsStop(int64_t token) const;

  uint16_t *HostMel(int window) const;
  uint16_t *DeviceMel(int window) const;
  uint16_t *AudioRow(int row) const;

  bool is_moss_ = false;
  int cache_length_ = 0;
  int encoder_windows_ = 0;
  int hidden_size_ = 0;
  int fixed_output_rows_ = 0;
  int short_rows_ = 0;
  int mel_bins_ = 0;
  int window_frames_ = 0;
  int window_rows_ = 0;

  std::optional<Program> encoder_;
  std::optional<Program> decoder_;
  Vocabulary vocabulary_;
  std::vector<int64_t> stop_tokens_;
  std::vector<int64_t> digit_tokens_;
  std::vector<int64_t> prompt_start_;
  std::vector<int64_t> prompt_end_;
  std::optional<LogMel> log_mel_;

  // By the number of rows rounded up to a step, the fixed length to use.
  std::map<int, int> fixed_prefills_;
  std::map<int, ThinnedWindow> thinned_windows_;

  // Room for every window of the longest recording.
  PinnedMemory host_mel_;
  DeviceMemory mel_;
  DeviceMemory row_counts_;
  DeviceMemory audio_;
  // 0, 1, 2, ...
  DeviceMemory numbers_;
  PinnedMemory host_inputs_;
  DeviceMemory inputs_;
  PinnedMemory host_tokens_;

  // The previous recording, the number of its whole windows whose rows audio_
  // holds, and its tokens.
  std::vector<float> samples_;
  int held_windows_ = 0;
  float held_peak_ = 0;
  std::vector<int64_t> guess_;
};

} // namespace executorch_asr
