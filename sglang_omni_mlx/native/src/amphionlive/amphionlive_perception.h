// SPDX-License-Identifier: Apache-2.0
// AmphionLive's hearing: the streaming Nemotron ASR encoder, and speech
// activity per block from the level and an optional Silero VAD.
#pragma once

#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "common/layers.h"
#include "common/nemo_features.h"
#include "mlx/mlx.h"
#include "silero_vad/silero_vad.h"

namespace amphionlive {

struct BlockSpeechActivity {
  bool is_listening_speech = false;
  bool is_talking_over_speech = false;
};

struct PerceptionOutput {
  std::optional<mlx::core::array> encoder_frame; // [encoder_dim] float32
  bool is_listening_speech = false;
  bool is_talking_over_speech = false;
  int frame_index = -1;
  double vad_ms = 0.0;
  double mel_ms = 0.0;
  double encoder_ms = 0.0;
};

struct EncoderCache {
  // 3 CausalConv2D states in NHWC layout: [1, left_pad, padded_freq, in_ch]
  std::vector<mlx::core::array> subsampling_conv_states;
  // 24 layer K/V caches: [1, heads, history_frames, head_dim]
  std::vector<mlx::core::array> key_states;
  std::vector<mlx::core::array> value_states;
  // 24 layer depthwise Conv1d states in NLC layout: [1, left_pad, hidden_size]
  std::vector<mlx::core::array> conv1d_states;
  int seen_frames = 0;
};

struct SilencePrimeSnapshot {
  EncoderCache encoder_cache;
  std::vector<float> audio_tail;
  int audio_base_samples = 0;
  int mel_used_frames = 0;
};

struct PerceptionSessionState {
  EncoderCache encoder_cache;
  std::vector<float> audio_buffer;
  int audio_base_samples = 0;
  int mel_used_frames = 0;
  std::deque<mlx::core::array> ready_frames;
  int emitted_frame_count = 0;

  // Speech activity detector state
  std::vector<float> vad_window_buffer;
  silero_vad::StreamState vad_state;
};

class PerceptionEngine {
public:
  explicit PerceptionEngine(const AmphionLiveConfig &config);

  // A state that has already heard the priming silence.
  PerceptionSessionState NewSession() const;

  // Hears part of a block, starting the encoder as soon as its next chunk is
  // complete, which can be well before the block ends. Returns the
  // milliseconds spent on mel features and on starting the encoder.
  std::pair<double, double> FeedAudioSubBlock(PerceptionSessionState &state,
                                              const float *samples,
                                              int sample_count) const;
  bool WillSubBlockTriggerEncoder(const PerceptionSessionState &state,
                                  int sample_count) const;

  // Ends a block FeedAudioSubBlock has heard: finds its speech activity and
  // returns the next encoder frame, if one is ready.
  PerceptionOutput FinalizeBufferedBlock(PerceptionSessionState &state,
                                         const float *block_samples,
                                         int block_sample_count) const;

  // The next buffered encoder frame once the audio has ended, if any.
  PerceptionOutput DrainEos(PerceptionSessionState &state) const;

  int encoder_dim() const { return hidden_size_; }
  int num_layers() const { return num_layers_; }

private:
  mlx::core::array ExtractMel(const float *samples, int sample_count) const;
  mlx::core::array EncodeChunk(const mlx::core::array &mel_chunk,
                               EncoderCache &cache, bool is_first_chunk) const;
  mlx::core::array RunSubsampling(const mlx::core::array &mel_chunk,
                                  EncoderCache &cache,
                                  bool is_first_chunk) const;
  mlx::core::array
  RunConformerLayer(const mlx::core::array &x, int layer,
                    const mlx::core::array &pos_emb, bool use_steady_pos_k,
                    const std::optional<mlx::core::array> &mask,
                    EncoderCache &cache) const;
  BlockSpeechActivity EvaluateVad(PerceptionSessionState &state,
                                  const float *samples, int sample_count) const;
  EncoderCache ZeroCache() const;
  SilencePrimeSnapshot BuildSilencePrime(int prime_frames) const;
  int RequiredChunkSamples(int end_mel_frame) const;

  AmphionLiveConfig config_;
  mlx::core::Dtype compute_dtype_ = mlx::core::float32;

  // Mel frontend parameters
  int num_mel_bins_ = 128;
  int hop_length_ = 160;
  int n_fft_ = 512;
  int win_length_ = 400;
  float preemphasis_ = 0.97f;
  std::unique_ptr<omni_common::NemoFeatureExtractor> mel_extractor_;

  // Encoder geometry
  int num_layers_ = 24;
  int hidden_size_ = 1024;
  int num_heads_ = 8;
  int head_dim_ = 128;
  int conv_kernel_size_ = 9;
  int subsampling_factor_ = 8;
  int subsampling_channels_ = 256;
  int subsampling_kernel_ = 3;
  int subsampling_stride_ = 2;
  int sliding_window_ = 57;
  int history_frames_ = 56;
  float input_scale_ = 1.0f;

  int num_lookahead_tokens_ = 1;
  int chunk_encoder_frames_ = 2;
  int first_mel_frames_ = 9;
  int subsequent_mel_frames_ = 16;

  // A full chunk's relative positions, and each layer's projection of them,
  // [1, heads, head_dim, 2 * (history + chunk) - 1].
  mlx::core::array steady_pos_emb_;
  std::vector<mlx::core::array> steady_pos_k_;
  bool fused_qkv_ = false;

  omni_common::Checkpoint checkpoint_;
  std::unique_ptr<silero_vad::SileroVAD> vad_;
  std::optional<SilencePrimeSnapshot> silence_prime_;
};

} // namespace amphionlive
