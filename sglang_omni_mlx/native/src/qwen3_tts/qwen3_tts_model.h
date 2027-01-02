// SPDX-License-Identifier: Apache-2.0
// Qwen3-TTS CustomVoice: a Qwen3 talker that predicts each frame's first
// codebook from the text and preset speaker, a small Qwen3 code predictor
// for the other codebooks, and the speech decoder that turns frames into
// samples.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/generation.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "common/sampling.h"
#include "common/tokenizer.h"
#include "mlx/mlx.h"
#include "qwen3_tts/qwen3_tts_codec.h"

namespace qwen3_tts {

struct SamplingConfig {
  omni_common::SamplerConfig talker = {0.9f, 50, 1.0f};
  omni_common::SamplerConfig code_predictor = {0.9f, 50, 1.0f};
  // On the talker's first codes, over the last repetition_window_frames
  // frames, or every frame when 0.
  float repetition_penalty = 1.05f;
  int repetition_window_frames = 0;
  // The draws' key sequence starts here; unseeded requests draw a seed.
  std::optional<uint64_t> seed;
};

// The talker's prompt: chat-template token ids around the text and around
// the instructions, if any, the preset speaker's codec id, and the
// language's codec id, if any.
struct SpeechPrompt {
  std::vector<int> text_ids;
  std::vector<int> instruction_ids;
  int speaker_id = 0;
  std::optional<int> language_id;
  // Note (Jiaxin Deng): the CUDA server's CustomVoice prompt holds the whole
  // text before the first frame; the other layout feeds one text token per
  // frame, as the upstream streaming mode and mlx-audio do.
  bool text_up_front = true;
};

// A speaker and language the talker has read, ready for a reply's text.
struct StreamingVoice {
  std::vector<omni_common::KVCache> caches;
  mlx::core::array codec_start; // [1, 1, hidden], added to the first token
  mlx::core::array tts_eos;     // [1, 1, hidden], read once the text ends
  mlx::core::array tts_pad;     // [1, 1, hidden], read after that
};

class Qwen3TtsModel {
public:
  explicit Qwen3TtsModel(const std::filesystem::path &model_directory);

  const SpeechDecoder &speech_decoder() const { return speech_decoder_; }
  // Preset speakers by lower-case name, and their names in checkpoint order.
  const std::map<std::string, int> &speaker_ids() const { return speaker_ids_; }
  const std::vector<std::string> &speaker_names() const {
    return speaker_names_;
  }
  // Languages by lower-case name; "auto" leaves the language to the model.
  const std::map<std::string, int> &language_ids() const {
    return language_ids_;
  }

  std::vector<int> EncodeText(const std::string &text) const;
  // The prompt for text in a preset speaker's voice; speaker and language are
  // case-insensitive, and empty instructions add none. Throws
  // std::invalid_argument for an unknown speaker or language.
  SpeechPrompt BuildPrompt(const std::string &text, const std::string &speaker,
                           const std::string &language,
                           const std::string &instructions) const;
  // Every id prompt embeds: the instructions' and text's token ids around the
  // codec's thinking, language, speaker, pad and start ids.
  std::vector<int> PromptIds(const SpeechPrompt &prompt) const;
  // The talker's prompt positions for prompt, before the first frame.
  int PromptLength(const SpeechPrompt &prompt) const;
  // Generates up to max_frames frames, passing each frame's evaluated int32
  // codes [codebooks] to on_frame. Stops at the end-of-speech code; throws
  // GenerationCancelled once cancel is set.
  omni_common::FinishReason
  Generate(const SpeechPrompt &prompt, const SamplingConfig &sampling,
           int max_frames, const std::atomic<bool> &cancel,
           const std::function<void(const mlx::core::array &)> &on_frame) const;

  // Has the talker read what comes before a reply's text. Throws as
  // BuildPrompt does.
  StreamingVoice PrepareVoice(const std::string &speaker,
                              const std::string &language) const;
  // As Generate, for text that is still being written: takes one token from
  // next_token per frame, which blocks for it and returns nothing once the
  // text has ended or cancel is set. All GPU work runs inside run_on_gpu.
  omni_common::FinishReason GenerateStreaming(
      const StreamingVoice &voice, const SamplingConfig &sampling,
      int max_frames, const std::atomic<bool> &cancel,
      const std::function<std::optional<int>()> &next_token,
      const std::function<void(const mlx::core::array &)> &on_frame,
      const std::function<void(const std::function<void()> &)> &run_on_gpu)
      const;

private:
  Qwen3TtsModel(const std::filesystem::path &model_directory,
                const nlohmann::json &config);

  // The talker's input before the text, and the rows that go with it.
  struct PromptPrefix {
    mlx::core::array embeddings; // [1, length, hidden]
    mlx::core::array codec_start;
    mlx::core::array tts_eos;
    mlx::core::array tts_pad;
  };
  // What a speech carries from one frame to the next.
  struct SpeechState {
    std::vector<omni_common::KVCache> caches;
    mlx::core::random::KeySequence keys;
    // First codes [1, frames] inside the repetition window.
    std::optional<mlx::core::array> recent_codes;
  };
  struct QueuedFrame {
    mlx::core::array first_code; // [1, 1]
    mlx::core::array codes;      // [1, codebooks]
  };

  // A prompt without text.
  SpeechPrompt VoicePrompt(const std::string &speaker,
                           const std::string &language,
                           const std::string &instructions) const;
  // role is the embedded role tokens.
  PromptPrefix EmbedPrefix(const SpeechPrompt &prompt,
                           const mlx::core::array &role) const;
  // Steps the talker over embeddings and samples the next frame.
  QueuedFrame QueueFrame(const mlx::core::array &embeddings,
                         const SamplingConfig &sampling,
                         SpeechState &state) const;
  // Text token ids [1, length] to talker embeddings [1, length, hidden].
  mlx::core::array EmbedText(const std::vector<int> &ids) const;
  mlx::core::array EmbedCodec(const std::vector<int> &ids) const;
  // A frame's codes [1, codebooks] from the talker's normed hidden state
  // [1, 1, hidden] and its first code [1, 1].
  mlx::core::array PredictCodes(const mlx::core::array &hidden,
                                const mlx::core::array &first_code,
                                const omni_common::SamplerConfig &sampler,
                                mlx::core::random::KeySequence &keys) const;
  // The talker's next input: the sum of a frame's codebook embeddings.
  mlx::core::array EmbedFrame(const mlx::core::array &codes) const;
  // The codec ids before the text: thinking, language, speaker, pad, start.
  std::vector<int> CodecPrefixIds(const SpeechPrompt &prompt) const;

  omni_common::Checkpoint checkpoint_;
  omni_common::Tokenizer tokenizer_;
  SpeechDecoder speech_decoder_;
  omni_common::Qwen3Decoder talker_;
  omni_common::Qwen3Decoder code_predictor_;
  float talker_norm_eps_;
  float code_predictor_norm_eps_;
  int codebook_count_;
  int codec_vocabulary_size_;
  int tts_bos_token_id_;
  int tts_eos_token_id_;
  int tts_pad_token_id_;
  int codec_bos_id_;
  int codec_eos_id_;
  int codec_pad_id_;
  int codec_think_id_;
  int codec_nothink_id_;
  int codec_think_bos_id_;
  int codec_think_eos_id_;
  std::map<std::string, int> speaker_ids_;
  std::vector<std::string> speaker_names_;
  std::map<std::string, std::string> speaker_dialects_;
  std::map<std::string, int> language_ids_;
};

} // namespace qwen3_tts
