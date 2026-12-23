// SPDX-License-Identifier: Apache-2.0
// Stage 0 Streaming Perception for AmphionLive-1.0 on MLX:
// - Streaming log-mel extractor (exact NeMo/PyTorch parity)
// - Nemotron-3.5-ASR-Streaming-0.6B FastConformer encoder with stateful
//   CausalConv2d subsampling, sliding-window K/V cache, and 76-frame silence
//   priming snapshot
// - Per-block RMS + optional Silero VAD v6 speech activity detection
#pragma once

#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "common/layers.h"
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
  PerceptionEngine(const AmphionLiveConfig &config,
                   const RuntimeOptions &options);

  // Create a new session state initialized from the pre-computed 76-frame
  // silence prime snapshot + user_frame_lag silence samples.
  PerceptionSessionState NewSession() const;

  // Push one 80 ms block (1280 float32 samples @ 16 kHz) and pop the next
  // ready 1024-dim encoder frame (if available).
  PerceptionOutput StepBlock(PerceptionSessionState &state,
                             const float *samples, int sample_count) const;

  // Early-trigger streaming perception (for 10-20 ms sub-block audio delivery):
  // appends PCM samples and immediately launches Nemotron async_eval as soon as
  // RequiredChunkSamples() is met (typically at 16 ms into an even 80 ms block,
  // 64 ms BEFORE the Thinker boundary!). Does NOT run VAD or pop ready_frames.
  // Returns {mel_ms, encoder_ms} spent launching (0 if not yet triggered).
  std::pair<double, double> FeedAudioSubBlock(PerceptionSessionState &state,
                                              const float *samples,
                                              int sample_count) const;
  bool WillSubBlockTriggerEncoder(const PerceptionSessionState &state,
                                  int sample_count) const;

  // Finalize an 80 ms block whose audio was already fed via FeedAudioSubBlock:
  // runs Silero VAD on the full 80 ms block and pops the already-encoded frame!
  PerceptionOutput FinalizeBufferedBlock(PerceptionSessionState &state,
                                         const float *block_samples,
                                         int block_sample_count) const;

  // Drain one remaining buffered frame at EOS (if any).
  PerceptionOutput DrainEos(PerceptionSessionState &state) const;

  int encoder_dim() const { return hidden_size_; }
  int num_layers() const { return num_layers_; }
  const std::string &dtype_name() const { return options_.encoder_dtype; }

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
  RuntimeOptions options_;
  mlx::core::Dtype compute_dtype_ = mlx::core::float32;

  // Mel frontend parameters
  int num_mel_bins_ = 128;
  int hop_length_ = 160;
  int n_fft_ = 512;
  int win_length_ = 400;
  float preemphasis_ = 0.97f;
  mlx::core::array mel_filters_;
  mlx::core::array hann_window_;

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

  // Precomputed relative positional table and projected steady-state pos_k
  // ([1, heads, head_dim, 2*(history+chunk)-1]) per layer. Eliminates 24
  // constant [115, 1024] @ [1024, 1024] GEMMs on every streaming chunk!
  mlx::core::array steady_pos_emb_;
  std::vector<mlx::core::array> steady_pos_k_;
  bool fused_qkv_ = false;

  omni_common::Checkpoint checkpoint_;
  std::unique_ptr<silero_vad::SileroVAD> vad_;
  std::optional<SilencePrimeSnapshot> silence_prime_;
};

} // namespace amphionlive
