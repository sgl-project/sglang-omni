// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_redae.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/kv_cache.h"
#include "common/layers.h"
#include "common/qwen3_decoder.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

namespace mx = mlx::core;
using firered_tts3::RedAEAudioDecoder;
using firered_tts3::RedAEAudioEncoder;
using firered_tts3::RedAEConfig;
using firered_tts3::RedAEDecoderState;
using omni_test::AddQwen3Layers;
using omni_test::NormWeights;
using omni_test::RandomMatrix;
using omni_test::Require;

void RequireClose(const mx::array &actual, const mx::array &expected,
                  float atol, std::string_view label) {
  if (actual.shape() != expected.shape()) {
    throw std::runtime_error(std::string(label) + ": shape mismatch");
  } else {
  }
  const mx::array diff = mx::max(mx::abs(mx::subtract(
      mx::astype(actual, mx::float32), mx::astype(expected, mx::float32))));
  mx::eval(diff);
  const float max_diff = diff.item<float>();
  if (!(max_diff <= atol)) {
    throw std::runtime_error(std::string(label) + ": max abs diff " +
                             std::to_string(max_diff) + " exceeds " +
                             std::to_string(atol));
  } else {
  }
}

void RequireDiffAbove(const mx::array &actual, const mx::array &expected,
                      float min_diff, std::string_view label) {
  const mx::array diff = mx::max(mx::abs(mx::subtract(
      mx::astype(actual, mx::float32), mx::astype(expected, mx::float32))));
  mx::eval(diff);
  const float max_diff = diff.item<float>();
  if (!(max_diff > min_diff)) {
    throw std::runtime_error(std::string(label) + ": expected diff > " +
                             std::to_string(min_diff) + ", got " +
                             std::to_string(max_diff));
  } else {
  }
}

void RequireAllFinite(const mx::array &tensor, std::string_view label) {
  const mx::array finite = mx::all(mx::isfinite(tensor));
  mx::eval(finite);
  Require(finite.item<bool>(), std::string(label) + ": non-finite values");
}

template <typename ExceptionType, typename Fn>
void RequireThrows(Fn &&fn, std::string_view label) {
  bool threw = false;
  try {
    fn();
  } catch (const ExceptionType &) {
    threw = true;
  }
  Require(threw, std::string(label) + ": expected exception was not thrown");
}

void AddLinear(omni_common::WeightMap &weights, std::mt19937 &rng,
               const std::string &prefix, int out_features, int in_features,
               float weight_scale, mx::Dtype dtype = mx::float32) {
  weights.emplace(
      prefix + ".weight",
      mx::astype(RandomMatrix(rng, {out_features, in_features}, weight_scale),
                 dtype));
  weights.emplace(
      prefix + ".bias",
      mx::astype(RandomMatrix(rng, {out_features}, weight_scale * 0.25f),
                 dtype));
}

RedAEConfig MakeSmallRedAEConfig() {
  RedAEConfig cfg;
  cfg.audio_patch_size = 8;
  cfg.audio_sample_rate = 24000;
  cfg.bottleneck_dim = 12;

  // Use head_dim (16) != hidden_size / heads (24 / 4 = 6) to match real
  // FireRedTTS3 checkpoints where head_dim=128 while hidden_size=896, heads=14.
  cfg.enc_hidden_size = 24;
  cfg.enc_intermediate_size = 48;
  cfg.enc_num_hidden_layers = 2;
  cfg.enc_num_attention_heads = 4;
  cfg.enc_num_key_value_heads = 2;
  cfg.enc_head_dim = 16;
  cfg.enc_sliding_window = 4;
  cfg.enc_use_sliding_window = true;
  cfg.enc_max_window_layers = 0;
  cfg.enc_downsample_num_hidden_layers = 2;
  cfg.enc_extra_downsample_rate = 2;

  cfg.dec_hidden_size = 24;
  cfg.dec_intermediate_size = 48;
  cfg.dec_num_hidden_layers = 2;
  cfg.dec_num_attention_heads = 4;
  cfg.dec_num_key_value_heads = 2;
  cfg.dec_head_dim = 16;
  cfg.dec_sliding_window = 5;
  cfg.dec_use_sliding_window = true;
  cfg.dec_max_window_layers = 0;

  cfg.rms_norm_eps = 1e-6f;
  cfg.rope_theta = 1000000.0f;
  return cfg;
}

omni_common::WeightMap MakeRedAEWeights(const RedAEConfig &cfg, uint32_t seed,
                                        bool include_window_buffer,
                                        mx::Dtype dtype = mx::float32) {
  std::mt19937 rng(seed);
  omni_common::WeightMap weights;

  // Encoder weights.
  AddLinear(weights, rng, "encoder.in_proj.0", cfg.enc_hidden_size,
            cfg.audio_patch_size, 0.25f, dtype);
  AddLinear(weights, rng, "encoder.in_proj.1", cfg.enc_hidden_size,
            cfg.enc_hidden_size, 0.25f, dtype);
  AddQwen3Layers(weights, rng, "encoder.qwen3",
                 {cfg.enc_num_hidden_layers, cfg.enc_hidden_size,
                  cfg.enc_intermediate_size, cfg.enc_num_attention_heads,
                  cfg.enc_num_key_value_heads, cfg.enc_head_dim, true},
                 0.2f);
  weights.emplace("encoder.qwen3.norm.weight",
                  NormWeights(rng, cfg.enc_hidden_size));
  if (cfg.enc_extra_downsample_rate > 1) {
    weights.emplace("encoder.downsample.cls_tok",
                    RandomMatrix(rng, {1, 1, cfg.enc_hidden_size}, 0.5f));
    AddQwen3Layers(weights, rng, "encoder.downsample.qwen3",
                   {cfg.enc_downsample_num_hidden_layers, cfg.enc_hidden_size,
                    cfg.enc_intermediate_size, cfg.enc_num_attention_heads,
                    cfg.enc_num_key_value_heads, cfg.enc_head_dim, true},
                   0.2f);
    weights.emplace("encoder.downsample.qwen3.norm.weight",
                    NormWeights(rng, cfg.enc_hidden_size));
  } else {
  }
  AddLinear(weights, rng, "encoder.out_proj", cfg.bottleneck_dim,
            cfg.enc_hidden_size, 0.25f, dtype);

  // Decoder weights.
  AddLinear(weights, rng, "decoder.in_proj",
            cfg.enc_extra_downsample_rate * cfg.dec_hidden_size,
            cfg.bottleneck_dim, 0.25f, dtype);
  AddQwen3Layers(weights, rng, "decoder.qwen3",
                 {cfg.dec_num_hidden_layers, cfg.dec_hidden_size,
                  cfg.dec_intermediate_size, cfg.dec_num_attention_heads,
                  cfg.dec_num_key_value_heads, cfg.dec_head_dim, true},
                 0.2f);
  weights.emplace("decoder.qwen3.norm.weight",
                  NormWeights(rng, cfg.dec_hidden_size));
  AddLinear(weights, rng, "decoder.istft_head.out", cfg.FftSize() + 2,
            cfg.dec_hidden_size, 0.15f, dtype);
  if (include_window_buffer) {
    const int n_fft = cfg.FftSize();
    std::vector<float> hann(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i) {
      hann[static_cast<size_t>(i)] = static_cast<float>(
          0.5 * (1.0 - std::cos(2.0 * M_PI * static_cast<double>(i) /
                                static_cast<double>(n_fft))));
    }
    weights.emplace("decoder.istft_head.istft.window",
                    mx::array(hann.data(), {n_fft}, mx::float32));
  } else {
  }

  if (dtype != mx::float32) {
    for (auto &[name, array] : weights) {
      if (name != "decoder.istft_head.istft.window") {
        array = mx::astype(array, dtype);
      } else {
      }
    }
  } else {
  }
  return weights;
}

void TestIrfftBackwardNormalization() {
  std::mt19937 rng(7);
  constexpr int kNfft = 32;
  const mx::array signal = RandomMatrix(rng, {2, 5, kNfft}, 1.0f);
  const mx::array spectrum = mx::fft::rfft(signal, kNfft, -1);
  const mx::array reconstructed = mx::fft::irfft(spectrum, kNfft, -1);
  RequireClose(reconstructed, signal, 1e-5f,
               "irfft(rfft(x)) backward 1/N normalization");
}

void TestSlidingWindowAttentionLocalityAndStreaming() {
  constexpr int kHidden = 24;
  constexpr int kIntermediate = 48;
  constexpr int kHeads = 4;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 16;

  auto build_decoder = [&](int layers, int sliding_window,
                           int max_window_layers, uint32_t seed) {
    std::mt19937 rng(seed);
    omni_common::WeightMap weights;
    AddQwen3Layers(
        weights, rng, "",
        {layers, kHidden, kIntermediate, kHeads, kKvHeads, kHeadDim, true},
        0.3f);
    weights.emplace("norm.weight", NormWeights(rng, kHidden));
    omni_common::Qwen3DecoderConfig cfg;
    cfg.num_hidden_layers = layers;
    cfg.num_attention_heads = kHeads;
    cfg.num_key_value_heads = kKvHeads;
    cfg.head_dim = kHeadDim;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.has_query_key_norm = true;
    cfg.hidden_size = kHidden;
    cfg.sliding_window = sliding_window;
    cfg.max_window_layers = max_window_layers;
    return std::make_pair(
        omni_common::Checkpoint(std::move(weights), nlohmann::json::object()),
        cfg);
  };

  std::mt19937 input_rng(42);
  const mx::array seq_a = RandomMatrix(input_rng, {1, 8, kHidden}, 1.0f);
  const mx::array delta =
      mx::concatenate({mx::full({1, 1, kHidden}, 10.0f, mx::float32),
                       mx::zeros({1, 7, kHidden}, mx::float32)},
                      1);
  const mx::array seq_b = mx::add(seq_a, delta);

  // 1-layer SWA=3: token 0 affects positions [0, 1, 2] and has zero effect on
  // positions [3..7].
  {
    auto [ckpt, cfg] = build_decoder(1, 3, 0, 101);
    omni_common::Qwen3Decoder decoder(ckpt, "", cfg);
    auto caches_a = decoder.NewCaches();
    auto caches_b = decoder.NewCaches();
    const mx::array out_a = decoder.Normalize(decoder.Forward(seq_a, caches_a));
    const mx::array out_b = decoder.Normalize(decoder.Forward(seq_b, caches_b));
    RequireDiffAbove(mx::slice(out_a, {0, 2, 0}, {1, 3, kHidden}),
                     mx::slice(out_b, {0, 2, 0}, {1, 3, kHidden}), 1e-3f,
                     "1-layer SWA=3 inside window (pos 2)");
    RequireClose(mx::slice(out_a, {0, 3, 0}, {1, 8, kHidden}),
                 mx::slice(out_b, {0, 3, 0}, {1, 8, kHidden}), 0.0f,
                 "1-layer SWA=3 outside window (pos 3..7)");
  }

  // 2-layer SWA=3: receptive field is 1 + 2*(3 - 1) = 5 tokens, so token 0
  // affects pos 4 and has zero effect on pos 5..7.
  {
    auto [ckpt, cfg] = build_decoder(2, 3, 0, 102);
    omni_common::Qwen3Decoder decoder(ckpt, "", cfg);
    auto caches_a = decoder.NewCaches();
    auto caches_b = decoder.NewCaches();
    const mx::array out_a = decoder.Normalize(decoder.Forward(seq_a, caches_a));
    const mx::array out_b = decoder.Normalize(decoder.Forward(seq_b, caches_b));
    RequireDiffAbove(mx::slice(out_a, {0, 4, 0}, {1, 5, kHidden}),
                     mx::slice(out_b, {0, 4, 0}, {1, 5, kHidden}), 1e-4f,
                     "2-layer SWA=3 inside receptive field (pos 4)");
    RequireClose(mx::slice(out_a, {0, 5, 0}, {1, 8, kHidden}),
                 mx::slice(out_b, {0, 5, 0}, {1, 8, kHidden}), 0.0f,
                 "2-layer SWA=3 outside receptive field (pos 5..7)");
  }

  // Mixed max_window_layers=1: layer 0 is full causal, so token 0 reaches
  // pos 7.
  {
    auto [ckpt, cfg] = build_decoder(2, 3, 1, 103);
    omni_common::Qwen3Decoder decoder(ckpt, "", cfg);
    auto caches_a = decoder.NewCaches();
    auto caches_b = decoder.NewCaches();
    Require(caches_a[0].window_size() == -1,
            "layer 0 below max_window_layers must use unbounded cache");
    Require(caches_a[1].window_size() == 3,
            "layer 1 at max_window_layers must use sliding-window cache");
    const mx::array out_a = decoder.Normalize(decoder.Forward(seq_a, caches_a));
    const mx::array out_b = decoder.Normalize(decoder.Forward(seq_b, caches_b));
    RequireDiffAbove(mx::slice(out_a, {0, 7, 0}, {1, 8, kHidden}),
                     mx::slice(out_b, {0, 7, 0}, {1, 8, kHidden}), 1e-4f,
                     "max_window_layers=1 full attention at layer 0");
  }

  // Streaming chunked Forward with sliding-window KVCache vs full Forward,
  // exercising both qL==1 (sdpa_vector) and qL>1 (steel_attention).
  {
    auto [ckpt, cfg] = build_decoder(2, 3, 0, 104);
    omni_common::Qwen3Decoder decoder(ckpt, "", cfg);
    const mx::array long_seq = RandomMatrix(input_rng, {1, 11, kHidden}, 1.0f);
    auto full_caches = decoder.NewCaches();
    const mx::array full_out =
        decoder.Normalize(decoder.Forward(long_seq, full_caches));

    auto stream_caches = decoder.NewCaches();
    std::vector<mx::array> stream_chunks;
    int pos = 0;
    for (int len : {3, 1, 2, 1, 4}) {
      const mx::array chunk =
          mx::slice(long_seq, {0, pos, 0}, {1, pos + len, kHidden});
      stream_chunks.push_back(
          decoder.Normalize(decoder.Forward(chunk, stream_caches)));
      pos += len;
    }
    const mx::array stream_out = mx::concatenate(stream_chunks, 1);
    RequireClose(stream_out, full_out, 1e-5f,
                 "SWA=3 streaming chunked Forward vs full Forward");
    for (int layer = 0; layer < 2; ++layer) {
      Require(stream_caches[layer].offset() == 11,
              "sliding-window KVCache must track cumulative offset");
      const auto [k, v] = stream_caches[layer].Filled();
      Require(k.shape(2) == 2 && v.shape(2) == 2,
              "sliding-window KVCache must retain window_size - 1 entries");
    }

    // Also verify unbounded KVCache produces identical results with SWA=3.
    std::vector<omni_common::KVCache> unbounded_caches(2);
    std::vector<mx::array> unbounded_chunks;
    pos = 0;
    for (int len : {4, 1, 6}) {
      const mx::array chunk =
          mx::slice(long_seq, {0, pos, 0}, {1, pos + len, kHidden});
      unbounded_chunks.push_back(
          decoder.Normalize(decoder.Forward(chunk, unbounded_caches)));
      pos += len;
    }
    RequireClose(mx::concatenate(unbounded_chunks, 1), full_out, 1e-5f,
                 "SWA=3 unbounded KVCache chunked Forward vs full Forward");
  }

  // Edge case: window_size == 1 (attend only to self, empty retained cache).
  {
    auto [ckpt, cfg] = build_decoder(1, 1, 0, 105);
    omni_common::Qwen3Decoder decoder(ckpt, "", cfg);
    auto caches_a = decoder.NewCaches();
    auto caches_b = decoder.NewCaches();
    const mx::array out_a = decoder.Normalize(decoder.Forward(seq_a, caches_a));
    const mx::array out_b = decoder.Normalize(decoder.Forward(seq_b, caches_b));
    RequireClose(mx::slice(out_a, {0, 1, 0}, {1, 8, kHidden}),
                 mx::slice(out_b, {0, 1, 0}, {1, 8, kHidden}), 0.0f,
                 "1-layer SWA=1 attends only to self");
    Require(caches_a[0].Arrays().empty(),
            "SWA=1 KVCache retains zero entries across calls");
    Require(caches_a[0].offset() == 8,
            "SWA=1 KVCache still tracks cumulative offset");
  }
}

void TestRedAEDecoderFullVsStreamingEquivalence() {
  const RedAEConfig cfg = MakeSmallRedAEConfig();
  const omni_common::Checkpoint ckpt_with_window(
      MakeRedAEWeights(cfg, 201, /*include_window_buffer=*/true),
      nlohmann::json::object());
  const omni_common::Checkpoint ckpt_without_window(
      MakeRedAEWeights(cfg, 201, /*include_window_buffer=*/false),
      nlohmann::json::object());
  const RedAEAudioDecoder decoder(ckpt_with_window, cfg);
  const RedAEAudioDecoder decoder_remat(ckpt_without_window, cfg);

  std::mt19937 rng(301);
  constexpr int kFrames = 13;
  const mx::array latents =
      RandomMatrix(rng, {1, kFrames, cfg.bottleneck_dim}, 0.8f);

  const mx::array full_wav = decoder.Decode(latents);
  const mx::array full_wav_remat = decoder_remat.Decode(latents);
  mx::eval({full_wav, full_wav_remat});
  Require(full_wav.dtype() == mx::float32,
          "RedAEAudioDecoder output must be float32");
  Require(full_wav.shape() == mx::Shape({1, kFrames * cfg.DownsampleRate()}),
          "RedAEAudioDecoder full waveform shape mismatch");
  RequireAllFinite(full_wav, "RedAEAudioDecoder full waveform");
  RequireClose(full_wav, full_wav_remat, 1e-6f,
               "checkpoint Hann window vs rematerialized Hann window");

  // Streaming Mode A: non-terminal chunks + FlushStream.
  {
    RedAEDecoderState state = decoder.NewState();
    std::vector<mx::array> emitted;
    int pos = 0;
    for (int chunk_frames : {2, 1, 3, 2, 5}) {
      const mx::array chunk = mx::slice(
          latents, {0, pos, 0}, {1, pos + chunk_frames, cfg.bottleneck_dim});
      emitted.push_back(
          decoder.DecodeStream(chunk, state, /*last_chunk=*/false));
      pos += chunk_frames;
    }
    emitted.push_back(decoder.FlushStream(state));
    const mx::array stream_wav = mx::concatenate(emitted, 1);
    Require(stream_wav.shape() == full_wav.shape(),
            "streaming + flush waveform shape mismatch");
    RequireClose(stream_wav, full_wav, 1e-4f,
                 "RedAEAudioDecoder streaming + flush vs full Decode");
    Require(state.frames_seen == kFrames * cfg.enc_extra_downsample_rate,
            "RedAEDecoderState frames_seen mismatch");
    Require(state.caches[0].offset() == kFrames * cfg.enc_extra_downsample_rate,
            "RedAE decoder KV cache offset mismatch");
    Require(state.caches[0].Filled().first.shape(2) ==
                cfg.dec_sliding_window - 1,
            "RedAE decoder KV cache must stay bounded by sliding_window - 1");
  }

  // Streaming Mode B: final chunk sets last_chunk=true without FlushStream.
  {
    RedAEDecoderState state;
    std::vector<mx::array> emitted;
    const std::vector<int> sizes = {4, 3, 6};
    int pos = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
      const bool is_last = (i + 1 == sizes.size());
      const mx::array chunk = mx::slice(
          latents, {0, pos, 0}, {1, pos + sizes[i], cfg.bottleneck_dim});
      emitted.push_back(decoder.DecodeStream(chunk, state, is_last));
      pos += sizes[i];
    }
    const mx::array stream_wav = mx::concatenate(emitted, 1);
    RequireClose(stream_wav, full_wav, 1e-4f,
                 "RedAEAudioDecoder last_chunk=true stream vs full Decode");
  }

  // Single-frame terminal stream chunk (decoder_frames == 2 < 3, valid when
  // last_chunk=true).
  {
    const mx::array single =
        mx::slice(latents, {0, 0, 0}, {1, 1, cfg.bottleneck_dim});
    RedAEDecoderState state;
    const mx::array single_stream =
        decoder.DecodeStream(single, state, /*last_chunk=*/true);
    const mx::array single_full = decoder.Decode(single);
    RequireClose(single_stream, single_full, 1e-5f,
                 "single-frame terminal DecodeStream vs full Decode");
  }

  // Batched B=2 decoding: matches independent B=1 runs and streaming.
  {
    const mx::array batch_latents =
        RandomMatrix(rng, {2, 7, cfg.bottleneck_dim}, 0.8f);
    const mx::array batch_full = decoder.Decode(batch_latents);
    const mx::array row0_single = decoder.Decode(
        mx::slice(batch_latents, {0, 0, 0}, {1, 7, cfg.bottleneck_dim}));
    const mx::array row1_single = decoder.Decode(
        mx::slice(batch_latents, {1, 0, 0}, {2, 7, cfg.bottleneck_dim}));
    RequireClose(mx::slice(batch_full, {0, 0}, {1, batch_full.shape(1)}),
                 row0_single, 1e-5f, "batched decoder row 0 vs single");
    RequireClose(mx::slice(batch_full, {1, 0}, {2, batch_full.shape(1)}),
                 row1_single, 1e-5f, "batched decoder row 1 vs single");

    RedAEDecoderState state;
    const mx::array p0 = decoder.DecodeStream(
        mx::slice(batch_latents, {0, 0, 0}, {2, 3, cfg.bottleneck_dim}), state,
        false);
    const mx::array p1 = decoder.DecodeStream(
        mx::slice(batch_latents, {0, 3, 0}, {2, 7, cfg.bottleneck_dim}), state,
        false);
    const mx::array tail = decoder.FlushStream(state);
    RequireClose(mx::concatenate({p0, p1, tail}, 1), batch_full, 1e-4f,
                 "batched B=2 streaming + flush vs full Decode");
  }

  // BFloat16 checkpoint weights must still emit float32 audio and preserve
  // streaming equivalence.
  {
    const omni_common::Checkpoint bf16_ckpt(
        MakeRedAEWeights(cfg, 202, true, mx::bfloat16),
        nlohmann::json::object());
    const RedAEAudioDecoder bf16_decoder(bf16_ckpt, cfg);
    const mx::array full_bf16 = bf16_decoder.Decode(latents);
    Require(full_bf16.dtype() == mx::float32,
            "bfloat16 RedAE decoder must still output float32 waveform");
    RedAEDecoderState state;
    const mx::array c0 = bf16_decoder.DecodeStream(
        mx::slice(latents, {0, 0, 0}, {1, 5, cfg.bottleneck_dim}), state,
        false);
    const mx::array c1 = bf16_decoder.DecodeStream(
        mx::slice(latents, {0, 5, 0}, {1, kFrames, cfg.bottleneck_dim}), state,
        true);
    RequireClose(mx::concatenate({c0, c1}, 1), full_bf16, 2e-2f,
                 "bfloat16 RedAE streaming vs full Decode");
  }
}

void TestRedAEEncoderShapesBatchingAndDownsample() {
  const RedAEConfig cfg = MakeSmallRedAEConfig();
  const omni_common::Checkpoint ckpt(MakeRedAEWeights(cfg, 401, true),
                                     nlohmann::json::object());
  const RedAEAudioEncoder encoder(ckpt, cfg);
  Require(encoder.DownsampleRate() == 16, "RedAE DownsampleRate must be 16");
  Require(encoder.SampleRate() == 24000, "RedAE SampleRate must be 24000");

  std::mt19937 rng(402);
  const mx::array audio_b2 = RandomMatrix(rng, {2, 64}, 0.5f);
  const mx::array latents_b2 = encoder.Encode(audio_b2);
  mx::eval(latents_b2);
  Require(latents_b2.shape() == mx::Shape({2, 4, cfg.bottleneck_dim}),
          "RedAEAudioEncoder B=2 output shape mismatch");
  RequireAllFinite(latents_b2, "RedAEAudioEncoder B=2 output");

  const mx::array row0 = encoder.Encode(mx::slice(audio_b2, {0, 0}, {1, 64}));
  const mx::array row1 = encoder.Encode(mx::slice(audio_b2, {1, 0}, {2, 64}));
  RequireClose(mx::slice(latents_b2, {0, 0, 0}, {1, 4, cfg.bottleneck_dim}),
               row0, 1e-5f, "RedAEAudioEncoder batch row 0 vs single");
  RequireClose(mx::slice(latents_b2, {1, 0, 0}, {2, 4, cfg.bottleneck_dim}),
               row1, 1e-5f, "RedAEAudioEncoder batch row 1 vs single");

  // Causal check: perturbing the last audio frame cannot affect frame 0.
  const mx::array audio_single = mx::slice(audio_b2, {0, 0}, {1, 64});
  const mx::array tail_bump = mx::concatenate(
      {mx::zeros({1, 48}, mx::float32), mx::full({1, 16}, 5.0f, mx::float32)},
      1);
  const mx::array latents_bumped =
      encoder.Encode(mx::add(audio_single, tail_bump));
  RequireClose(mx::slice(latents_bumped, {0, 0, 0}, {1, 3, cfg.bottleneck_dim}),
               mx::slice(row0, {0, 0, 0}, {1, 3, cfg.bottleneck_dim}), 1e-6f,
               "RedAEAudioEncoder causality on earlier frames");
  RequireDiffAbove(
      mx::slice(latents_bumped, {0, 3, 0}, {1, 4, cfg.bottleneck_dim}),
      mx::slice(row0, {0, 3, 0}, {1, 4, cfg.bottleneck_dim}), 1e-3f,
      "RedAEAudioEncoder responds to final audio frame");

  // extra_downsample_rate == 1 disables Qwen3ClsDownsample and needs no
  // downsample.* weights.
  RedAEConfig no_ds_cfg = cfg;
  no_ds_cfg.enc_extra_downsample_rate = 1;
  const omni_common::Checkpoint no_ds_ckpt(
      MakeRedAEWeights(no_ds_cfg, 403, true), nlohmann::json::object());
  const RedAEAudioEncoder no_ds_encoder(no_ds_ckpt, no_ds_cfg);
  const mx::array no_ds_out =
      no_ds_encoder.Encode(RandomMatrix(rng, {1, 32}, 0.5f));
  Require(no_ds_out.shape() == mx::Shape({1, 4, no_ds_cfg.bottleneck_dim}),
          "RedAEAudioEncoder extra_downsample_rate=1 shape mismatch");
}

void TestConfigAndValidation() {
  // Default FireRedTTS3 HF config values.
  const RedAEConfig defaults = RedAEConfig::FromJson(nlohmann::json::object());
  Require(defaults.audio_patch_size == 480 && defaults.bottleneck_dim == 64 &&
              defaults.enc_head_dim == 128 && defaults.dec_head_dim == 128 &&
              defaults.enc_sliding_window == 64 &&
              defaults.dec_sliding_window == 64 &&
              defaults.DownsampleRate() == 960 && defaults.FftSize() == 1920,
          "RedAEConfig defaults must match FireRedTTS3 HF config");

  // Qwen3DecoderConfig::FromJson must ignore sliding_window when
  // use_sliding_window is false, and enable it when true.
  const nlohmann::json qwen_base = {
      {"num_hidden_layers", 2},      {"num_attention_heads", 4},
      {"num_key_value_heads", 2},    {"head_dim", 16},
      {"rms_norm_eps", 1e-6f},       {"rope_theta", 1000000.0f},
      {"hidden_size", 24},           {"vocab_size", 32},
      {"use_sliding_window", false}, {"sliding_window", 64},
      {"max_window_layers", 1},
  };
  const auto qwen_no_swa = omni_common::Qwen3DecoderConfig::FromJson(qwen_base);
  Require(qwen_no_swa.sliding_window == -1,
          "use_sliding_window=false must disable sliding_window");
  nlohmann::json qwen_swa_json = qwen_base;
  qwen_swa_json["use_sliding_window"] = true;
  const auto qwen_swa =
      omni_common::Qwen3DecoderConfig::FromJson(qwen_swa_json);
  Require(qwen_swa.sliding_window == 64 && qwen_swa.max_window_layers == 1,
          "use_sliding_window=true must parse sliding_window and "
          "max_window_layers");

  // Bad configs fail validation.
  RequireThrows<std::invalid_argument>(
      [] { RedAEConfig::FromJson({{"audio_patch_size", 7}}); },
      "odd audio_patch_size");
  RequireThrows<std::invalid_argument>(
      [] {
        RedAEConfig::FromJson(
            {{"enc_num_attention_heads", 5}, {"enc_num_key_value_heads", 2}});
      },
      "indivisible attention heads");
  RequireThrows<std::invalid_argument>(
      [] {
        RedAEConfig::FromJson(
            {{"dec_use_sliding_window", true}, {"dec_sliding_window", 0}});
      },
      "zero sliding_window when enabled");
  RequireThrows<std::invalid_argument>(
      [] { omni_common::KVCache bad_cache(0); }, "zero KVCache window_size");

  // Bad tensor shapes fail at construction time.
  const RedAEConfig cfg = MakeSmallRedAEConfig();
  {
    auto bad_weights = MakeRedAEWeights(cfg, 501, true);
    bad_weights.insert_or_assign(
        "encoder.out_proj.weight",
        mx::zeros({cfg.bottleneck_dim + 1, cfg.enc_hidden_size}, mx::float32));
    const omni_common::Checkpoint bad_ckpt(std::move(bad_weights),
                                           nlohmann::json::object());
    RequireThrows<std::invalid_argument>(
        [&] { RedAEAudioEncoder enc(bad_ckpt, cfg); },
        "bad encoder.out_proj.weight shape");
  }
  {
    auto bad_weights = MakeRedAEWeights(cfg, 502, true);
    bad_weights.insert_or_assign(
        "decoder.qwen3.layers.0.self_attn.q_proj.weight",
        mx::zeros({cfg.dec_hidden_size, cfg.dec_hidden_size}, mx::float32));
    const omni_common::Checkpoint bad_ckpt(std::move(bad_weights),
                                           nlohmann::json::object());
    RequireThrows<std::invalid_argument>(
        [&] { RedAEAudioDecoder dec(bad_ckpt, cfg); },
        "wrong head_dim q_proj shape caught at load time");
  }

  // Runtime argument guards.
  const omni_common::Checkpoint good_ckpt(MakeRedAEWeights(cfg, 503, true),
                                          nlohmann::json::object());
  const RedAEAudioEncoder encoder(good_ckpt, cfg);
  const RedAEAudioDecoder decoder(good_ckpt, cfg);
  RequireThrows<std::invalid_argument>(
      [&] { encoder.Encode(mx::zeros({1, 20}, mx::float32)); },
      "non-divisible sample count in Encode");
  RequireThrows<std::invalid_argument>(
      [&] { encoder.Encode(mx::zeros({16}, mx::float32)); },
      "rank-1 audio in Encode");
  RequireThrows<std::runtime_error>(
      [&] {
        RedAEDecoderState empty_state;
        decoder.FlushStream(empty_state);
      },
      "FlushStream before any DecodeStream chunk");
  RequireThrows<std::invalid_argument>(
      [&] {
        RedAEDecoderState state;
        decoder.DecodeStream(mx::zeros({1, 1, cfg.bottleneck_dim}, mx::float32),
                             state,
                             /*last_chunk=*/false);
      },
      "too-short first non-terminal stream chunk");
}

} // namespace

int main() {
  try {
    TestIrfftBackwardNormalization();
    TestSlidingWindowAttentionLocalityAndStreaming();
    TestRedAEDecoderFullVsStreamingEquivalence();
    TestRedAEEncoderShapesBatchingAndDownsample();
    TestConfigAndValidation();
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: firered_tts3_redae_test\n";
  return 0;
}
