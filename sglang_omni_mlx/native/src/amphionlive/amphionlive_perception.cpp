// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_perception.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "common/fastconformer.h"
#include "common/nemo_features.h"

namespace amphionlive {

namespace mx = mlx::core;

namespace {

constexpr int kMelOverlapFrames = 4;
constexpr float kLogZeroGuard = 5.9604644775390625e-08f; // 2^-24
constexpr float kLayerNormEps = 1e-5f;
constexpr float kSpeechProbThreshold = 0.5f;
constexpr float kListeningRmsThreshold = 0.01f;
constexpr float kTalkingOverRmsThreshold = 0.02f;

mx::Dtype ResolveComputeDtype(const std::string &name) {
  if (name == "fp32" || name == "float32") {
    return mx::float32;
  } else if (name == "fp16" || name == "float16") {
    return mx::float16;
  } else if (name == "bf16" || name == "bfloat16") {
    return mx::bfloat16;
  }
  throw std::invalid_argument("Unsupported encoder_dtype: " + name);
}

// ReLU compiled activation
std::vector<mx::array> ReluGraph(const std::vector<mx::array> &inputs) {
  return {mx::maximum(inputs[0], mx::array(0.0f, inputs[0].dtype()))};
}

mx::array FastRelu(const mx::array &x) {
  static const auto compiled = mx::compile(ReluGraph, true);
  return compiled({x})[0];
}

// GLU on last axis: split(x, 2, -1) -> a * sigmoid(b) (split outside shapeless
// compile!)
std::vector<mx::array> GluPairGraph(const std::vector<mx::array> &inputs) {
  return {mx::multiply(inputs[0], mx::sigmoid(inputs[1]))};
}

mx::array FastGlu(const mx::array &x) {
  static const auto compiled = mx::compile(GluPairGraph, true);
  const auto halves = mx::split(x, 2, -1);
  return compiled({halves[0], halves[1]})[0];
}

omni_common::Checkpoint
LoadEncoderCheckpoint(const std::filesystem::path &encoder_dir,
                      mx::Dtype compute_dtype, int encoder_bits, int group_size,
                      bool fuse_qkv) {
  const auto cfg = omni_common::ReadJson(encoder_dir / "config.json");
  auto [raw, meta] =
      mx::load_safetensors((encoder_dir / "model.safetensors").string());

  omni_common::WeightMap weights;
  std::vector<mx::array> to_eval;
  for (auto &[name, arr] : raw) {
    if (!name.starts_with("encoder.")) {
      continue;
    }
    mx::array w = arr;
    // PyTorch Conv2d [out, in/g, kh, kw] -> MLX [out, kh, kw, in/g]
    if (w.ndim() == 4 && name.ends_with(".weight")) {
      w = mx::contiguous(mx::transpose(w, {0, 2, 3, 1}));
    } else if (w.ndim() == 3 && name.ends_with(".weight")) {
      // Pointwise Conv1d [out, in, 1] -> squeeze to 2D linear [out, in]
      if (w.shape(2) == 1 &&
          (name.find("pointwise_conv1") != std::string::npos ||
           name.find("pointwise_conv2") != std::string::npos)) {
        w = mx::contiguous(mx::squeeze(w, 2));
      } else {
        // Depthwise Conv1d [out, 1, k] -> MLX [out, k, 1]
        w = mx::contiguous(mx::transpose(w, {0, 2, 1}));
      }
    }
    if (w.dtype() != compute_dtype && mx::issubdtype(w.dtype(), mx::floating)) {
      w = mx::astype(w, compute_dtype);
    }
    to_eval.push_back(w);
    weights.insert_or_assign(name, std::move(w));
  }

  // Fuse self_attn.{q_proj,k_proj,v_proj} -> self_attn.qkv_proj before quant!
  if (fuse_qkv) {
    const auto &enc =
        cfg.contains("encoder_config") ? cfg.at("encoder_config") : cfg;
    const int num_layers = enc.value("num_hidden_layers", 24);
    for (int layer = 0; layer < num_layers; ++layer) {
      const std::string ap =
          "encoder.layers." + std::to_string(layer) + ".self_attn";
      const std::string qp = ap + ".q_proj.weight";
      const std::string kp = ap + ".k_proj.weight";
      const std::string vp = ap + ".v_proj.weight";
      if (weights.count(qp) && weights.count(kp) && weights.count(vp) &&
          !weights.count(ap + ".q_proj.bias")) {
        mx::array fused = mx::concatenate(
            {weights.at(qp), weights.at(kp), weights.at(vp)}, 0);
        weights.erase(qp);
        weights.erase(kp);
        weights.erase(vp);
        to_eval.push_back(fused);
        weights.insert_or_assign(ap + ".qkv_proj.weight", std::move(fused));
      }
    }
  }
  mx::eval(to_eval);

  nlohmann::json ckpt_cfg = nlohmann::json::object();
  if (encoder_bits > 0) {
    const bool prev_quant = omni_common::LoadTimeQuantization();
    omni_common::SetLoadTimeQuantization(true);
    auto ckpt = omni_common::QuantizedCheckpoint(
        std::move(weights), ckpt_cfg, group_size,
        [encoder_bits](const std::string &name) -> int {
          // Quantize 2D conformer projections (FFN, attention, pointwise conv)
          // while leaving subsampling convs, norms, and relative_k_proj (which
          // is precomputed into steady_pos_k_ anyway) untouched.
          if (name.starts_with("encoder.layers.") &&
              name.find(".relative_k_proj") == std::string::npos &&
              (name.find(".feed_forward") != std::string::npos ||
               name.find(".self_attn.") != std::string::npos ||
               name.find(".pointwise_conv") != std::string::npos)) {
            return encoder_bits;
          }
          return 0;
        });
    omni_common::SetLoadTimeQuantization(prev_quant);
    return ckpt;
  }
  return omni_common::Checkpoint(std::move(weights), ckpt_cfg);
}

double ElapsedMs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

} // namespace

PerceptionEngine::PerceptionEngine(const AmphionLiveConfig &config,
                                   const RuntimeOptions &options)
    : config_(config), options_(options),
      compute_dtype_(ResolveComputeDtype(options.encoder_dtype)),
      mel_filters_(mx::zeros({1}, mx::float32)),
      hann_window_(mx::zeros({1}, mx::float32)),
      steady_pos_emb_(mx::zeros({1}, mx::float32)),
      checkpoint_(LoadEncoderCheckpoint(
          config.encoder_dir, compute_dtype_, options.encoder_bits,
          options.group_size, options.fuse_projections)) {
  const auto cfg = omni_common::ReadJson(config.encoder_dir / "config.json");
  const auto &enc =
      cfg.contains("encoder_config") ? cfg.at("encoder_config") : cfg;

  num_mel_bins_ = enc.value("num_mel_bins", 128);
  num_layers_ = enc.value("num_hidden_layers", 24);
  hidden_size_ = enc.value("hidden_size", 1024);
  num_heads_ = enc.value("num_attention_heads", 8);
  head_dim_ = hidden_size_ / num_heads_;
  conv_kernel_size_ = enc.value("conv_kernel_size", 9);
  subsampling_factor_ = enc.value("subsampling_factor", 8);
  subsampling_channels_ = enc.value("subsampling_conv_channels", 256);
  subsampling_kernel_ = enc.value("subsampling_conv_kernel_size", 3);
  subsampling_stride_ = enc.value("subsampling_conv_stride", 2);
  sliding_window_ = enc.value("sliding_window", 57);
  history_frames_ = sliding_window_ - 1;
  input_scale_ = enc.value("scale_input", false)
                     ? std::sqrt(static_cast<float>(hidden_size_))
                     : 1.0f;

  // Read feature extractor config if processor_config.json exists
  const auto proc_path = config.encoder_dir / "processor_config.json";
  if (std::filesystem::is_regular_file(proc_path)) {
    const auto proc = omni_common::ReadJson(proc_path);
    if (proc.contains("feature_extractor")) {
      const auto &fe = proc.at("feature_extractor");
      num_mel_bins_ = fe.value("feature_size", num_mel_bins_);
      hop_length_ = fe.value("hop_length", 160);
      n_fft_ = fe.value("n_fft", 512);
      win_length_ = fe.value("win_length", 400);
      preemphasis_ = fe.value("preemphasis", 0.97f);
    }
  }

  num_lookahead_tokens_ = config.att_right_context;
  chunk_encoder_frames_ = num_lookahead_tokens_ + 1;
  first_mel_frames_ = 1 + subsampling_factor_ * num_lookahead_tokens_;
  subsequent_mel_frames_ = subsampling_factor_ * chunk_encoder_frames_;

  // Build mel filter bank and centered Hann window matching PyTorch / NeMo
  const std::vector<float> filters =
      omni_common::NemoMelFilterBank(kInputSampleRate, n_fft_, num_mel_bins_);
  const std::vector<float> window =
      omni_common::CenteredWindow(win_length_, n_fft_);
  mel_filters_ =
      mx::array(filters.data(), {n_fft_ / 2 + 1, num_mel_bins_}, mx::float32);
  hann_window_ =
      mx::array(window.data(), {static_cast<int>(window.size())}, mx::float32);

  // Precompute steady-state relative position table AND its projected
  // per-layer pos_k ([1, heads, head_dim, P]) once at load time!
  fused_qkv_ = checkpoint_.Has("encoder.layers.0.self_attn.qkv_proj.weight");
  steady_pos_emb_ =
      mx::astype(omni_common::RelativePositionTable(
                     history_frames_ + chunk_encoder_frames_, hidden_size_),
                 compute_dtype_);
  steady_pos_k_.reserve(static_cast<size_t>(num_layers_));
  std::vector<mx::array> init_eval = {mel_filters_, hann_window_,
                                      steady_pos_emb_};
  for (int layer = 0; layer < num_layers_; ++layer) {
    const std::string ap =
        "encoder.layers." + std::to_string(layer) + ".self_attn";
    mx::array pk = mx::contiguous(mx::transpose(
        mx::reshape(
            checkpoint_.Linear(steady_pos_emb_, ap + ".relative_k_proj"),
            {1, steady_pos_emb_.shape(1), num_heads_, head_dim_}),
        {0, 2, 3, 1}));
    init_eval.push_back(pk);
    steady_pos_k_.push_back(std::move(pk));
  }
  mx::eval(init_eval);

  // Optional Silero VAD v6
  if (!config.vad_dir.empty() &&
      std::filesystem::is_directory(config.vad_dir)) {
    vad_ = std::make_unique<silero_vad::SileroVAD>(config.vad_dir);
  }

  if (config.encoder_prime_frames > 0) {
    silence_prime_ = BuildSilencePrime(config.encoder_prime_frames);
  }
}

int PerceptionEngine::RequiredChunkSamples(int end_mel_frame) const {
  return (end_mel_frame - 1) * hop_length_ + (n_fft_ / 2);
}

mx::array PerceptionEngine::ExtractMel(const float *samples,
                                       int sample_count) const {
  const mx::array waveform(samples, {sample_count}, mx::float32);
  mx::array audio = waveform;
  if (preemphasis_ != 0.0f && sample_count > 1) {
    const mx::array first = mx::slice(waveform, {0}, {1});
    const mx::array rest = mx::subtract(
        mx::slice(waveform, {1}, {sample_count}),
        mx::multiply(mx::array(preemphasis_, mx::float32),
                     mx::slice(waveform, {0}, {sample_count - 1})));
    audio = mx::concatenate({first, rest}, 0);
  }
  const int half_fft = n_fft_ / 2;
  const mx::array padded =
      mx::concatenate({mx::zeros({half_fft}, mx::float32), audio,
                       mx::zeros({half_fft}, mx::float32)},
                      0);
  const int frame_count = 1 + (padded.shape(0) - n_fft_) / hop_length_;
  const mx::array frames =
      mx::as_strided(padded, {frame_count, n_fft_}, {hop_length_, 1}, 0);
  const mx::array spectrum =
      mx::fft::rfft(mx::multiply(frames, hann_window_), 1);
  // Match StreamingMelExtractor: sqrt(re^2 + im^2)^2 == |spectrum|^2
  const mx::array power = mx::square(mx::abs(spectrum));
  const mx::array mel = mx::matmul(power, mel_filters_);
  return mx::log(mx::add(mel, mx::array(kLogZeroGuard, mx::float32)));
}

EncoderCache PerceptionEngine::ZeroCache() const {
  EncoderCache cache;
  const int left_pad_2d = subsampling_kernel_ - subsampling_stride_; // 1
  const int freq_pad_total =
      (subsampling_kernel_ - 1) + (subsampling_stride_ - 1); // 3
  int freq_bins = num_mel_bins_;
  const int num_stages = static_cast<int>(std::log2(subsampling_factor_));
  for (int stage = 0; stage < num_stages; ++stage) {
    const int padded_freq = freq_bins + freq_pad_total;
    const int in_ch = stage == 0 ? 1 : subsampling_channels_;
    cache.subsampling_conv_states.push_back(
        mx::zeros({1, left_pad_2d, padded_freq, in_ch}, compute_dtype_));
    freq_bins = (padded_freq - subsampling_kernel_) / subsampling_stride_ + 1;
  }
  const int conv1d_left_pad = conv_kernel_size_ - 1; // 8
  for (int layer = 0; layer < num_layers_; ++layer) {
    cache.key_states.push_back(
        mx::zeros({1, num_heads_, history_frames_, head_dim_}, compute_dtype_));
    cache.value_states.push_back(
        mx::zeros({1, num_heads_, history_frames_, head_dim_}, compute_dtype_));
    cache.conv1d_states.push_back(
        mx::zeros({1, conv1d_left_pad, hidden_size_}, compute_dtype_));
  }
  cache.seen_frames = 0;
  return cache;
}

mx::array PerceptionEngine::RunSubsampling(const mx::array &mel_chunk,
                                           EncoderCache &cache,
                                           bool is_first_chunk) const {
  const int left_pad = subsampling_kernel_ - subsampling_stride_; // 1
  const int init_extra = (subsampling_kernel_ - 1) - left_pad;    // 1
  const int freq_pad_left = subsampling_kernel_ - 1;              // 2
  const int freq_pad_right = subsampling_stride_ - 1;             // 1

  auto causal_conv2d = [&](const mx::array &in, int stage_idx,
                           const std::string &prefix, int groups) -> mx::array {
    mx::array padded_f =
        mx::pad(in, {{0, 0}, {0, 0}, {freq_pad_left, freq_pad_right}, {0, 0}});
    mx::array cat = mx::concatenate(
        {cache.subsampling_conv_states[stage_idx], padded_f}, 1);
    const int total_t = cat.shape(1);
    cache.subsampling_conv_states[stage_idx] =
        mx::slice(cat, {0, total_t - left_pad, 0, 0},
                  {1, total_t, cat.shape(2), cat.shape(3)});
    if (is_first_chunk && init_extra > 0) {
      cat = mx::pad(cat, {{0, 0}, {init_extra, 0}, {0, 0}, {0, 0}});
    }
    return checkpoint_.Conv2d(cat, prefix, subsampling_stride_, 0, groups);
  };

  // mel_chunk: [1, T, F] -> [1, T, F, 1]
  mx::array x = mx::expand_dims(mel_chunk, 3);
  x = FastRelu(causal_conv2d(x, 0, "encoder.subsampling.conv_in", 1));

  const int num_stages = static_cast<int>(cache.subsampling_conv_states.size());
  for (int s = 1; s < num_stages; ++s) {
    const std::string layer_prefix =
        "encoder.subsampling.layers." + std::to_string(s - 1);
    x = causal_conv2d(x, s, layer_prefix + ".depthwise_conv",
                      subsampling_channels_);
    x = FastRelu(
        checkpoint_.Conv2d(x, layer_prefix + ".pointwise_conv", 1, 0, 1));
  }

  // [1, T_out, F_out, C] -> transpose to [1, T_out, C, F_out] -> flatten
  const int t_out = x.shape(1);
  const int f_out = x.shape(2);
  const int c_out = x.shape(3);
  x = mx::reshape(mx::transpose(x, {0, 1, 3, 2}), {1, t_out, c_out * f_out});
  x = checkpoint_.Linear(x, "encoder.subsampling.linear");
  if (input_scale_ != 1.0f) {
    x = mx::multiply(x, omni_common::Scalar(input_scale_, x));
  }
  return x;
}

mx::array PerceptionEngine::RunConformerLayer(
    const mx::array &x, int layer, const mx::array &pos_emb,
    bool use_steady_pos_k, const std::optional<mlx::core::array> &mask,
    EncoderCache &cache) const {
  const std::string prefix = "encoder.layers." + std::to_string(layer);
  const mx::array half = omni_common::Scalar(0.5f, x);

  // 1. First macaron FFN
  mx::array hidden = mx::add(
      x, mx::multiply(
             half, omni_common::ConformerFeedForward(
                       checkpoint_,
                       checkpoint_.LayerNorm(x, prefix + ".norm_feed_forward1",
                                             kLayerNormEps),
                       prefix + ".feed_forward1")));

  // 2. Relative-position streaming self-attention
  {
    const std::string attn_prefix = prefix + ".self_attn";
    const mx::array norm_in =
        checkpoint_.LayerNorm(hidden, prefix + ".norm_self_att", kLayerNormEps);
    const int q_len = norm_in.shape(1);
    const float scale =
        static_cast<float>(std::pow(static_cast<double>(head_dim_), -0.5));

    mx::array q_raw = mx::zeros({1}, compute_dtype_);
    mx::array k_new = mx::zeros({1}, compute_dtype_);
    mx::array v_new = mx::zeros({1}, compute_dtype_);
    if (fused_qkv_) {
      const mx::array qkv =
          checkpoint_.Linear(norm_in, attn_prefix + ".qkv_proj");
      const auto parts = mx::split(qkv, 3, -1);
      q_raw = mx::reshape(parts[0], {1, q_len, num_heads_, head_dim_});
      k_new = mx::transpose(
          mx::reshape(parts[1], {1, q_len, num_heads_, head_dim_}),
          {0, 2, 1, 3});
      v_new = mx::transpose(
          mx::reshape(parts[2], {1, q_len, num_heads_, head_dim_}),
          {0, 2, 1, 3});
    } else {
      q_raw = mx::reshape(checkpoint_.Linear(norm_in, attn_prefix + ".q_proj"),
                          {1, q_len, num_heads_, head_dim_});
      k_new = mx::transpose(
          mx::reshape(checkpoint_.Linear(norm_in, attn_prefix + ".k_proj"),
                      {1, q_len, num_heads_, head_dim_}),
          {0, 2, 1, 3});
      v_new = mx::transpose(
          mx::reshape(checkpoint_.Linear(norm_in, attn_prefix + ".v_proj"),
                      {1, q_len, num_heads_, head_dim_}),
          {0, 2, 1, 3});
    }

    const mx::array keys = mx::concatenate({cache.key_states[layer], k_new}, 2);
    const mx::array values =
        mx::concatenate({cache.value_states[layer], v_new}, 2);
    const int total_k = keys.shape(2);
    cache.key_states[layer] =
        mx::slice(keys, {0, 0, total_k - history_frames_, 0},
                  {1, num_heads_, total_k, head_dim_});
    cache.value_states[layer] =
        mx::slice(values, {0, 0, total_k - history_frames_, 0},
                  {1, num_heads_, total_k, head_dim_});

    const mx::array bias_u =
        mx::reshape(checkpoint_.Weight(attn_prefix + ".bias_u"),
                    {1, 1, num_heads_, head_dim_});
    const mx::array bias_v =
        mx::reshape(checkpoint_.Weight(attn_prefix + ".bias_v"),
                    {1, 1, num_heads_, head_dim_});
    const mx::array q_u = mx::transpose(mx::add(q_raw, bias_u), {0, 2, 1, 3});
    const mx::array q_v = mx::transpose(mx::add(q_raw, bias_v), {0, 2, 1, 3});

    const mx::array pos_k =
        use_steady_pos_k
            ? steady_pos_k_[layer]
            : mx::transpose(
                  mx::reshape(checkpoint_.Linear(
                                  pos_emb, attn_prefix + ".relative_k_proj"),
                              {1, pos_emb.shape(1), num_heads_, head_dim_}),
                  {0, 2, 3, 1}); // [1, heads, head_dim, P]
    mx::array bd = omni_common::RelativeShift(mx::matmul(q_v, pos_k), total_k);
    bd = mx::multiply(bd, omni_common::Scalar(scale, bd));
    if (mask.has_value()) {
      bd = mx::add(bd, *mask);
    }

    const mx::array attended = mx::fast::scaled_dot_product_attention(
        q_u, keys, values, scale, /*window_size=*/-1, "array", bd);
    const mx::array out =
        checkpoint_.Linear(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                       {1, q_len, hidden_size_}),
                           attn_prefix + ".o_proj");
    hidden = mx::add(hidden, out);
  }

  // 3. Causal Conformer Convolution module (with 2D linear pointwise convs!)
  {
    const std::string conv_prefix = prefix + ".conv";
    const mx::array norm_in =
        checkpoint_.LayerNorm(hidden, prefix + ".norm_conv", kLayerNormEps);
    const mx::array gated =
        FastGlu(checkpoint_.Linear(norm_in, conv_prefix + ".pointwise_conv1"));
    const int left_pad = conv_kernel_size_ - 1;
    const mx::array conv_in =
        mx::concatenate({cache.conv1d_states[layer], gated}, 1);
    const int total_t = conv_in.shape(1);
    cache.conv1d_states[layer] = mx::slice(conv_in, {0, total_t - left_pad, 0},
                                           {1, total_t, hidden_size_});
    mx::array dw = checkpoint_.Conv1d(conv_in, conv_prefix + ".depthwise_conv",
                                      1, 0, 1, hidden_size_);
    dw = omni_common::Silu(
        checkpoint_.LayerNorm(dw, conv_prefix + ".norm", kLayerNormEps));
    const mx::array pw2 =
        checkpoint_.Linear(dw, conv_prefix + ".pointwise_conv2");
    hidden = mx::add(hidden, pw2);
  }

  // 4. Second macaron FFN + final norm
  hidden = mx::add(
      hidden, mx::multiply(half, omni_common::ConformerFeedForward(
                                     checkpoint_,
                                     checkpoint_.LayerNorm(
                                         hidden, prefix + ".norm_feed_forward2",
                                         kLayerNormEps),
                                     prefix + ".feed_forward2")));
  return checkpoint_.LayerNorm(hidden, prefix + ".norm_out", kLayerNormEps);
}

mx::array PerceptionEngine::EncodeChunk(const mx::array &mel_chunk,
                                        EncoderCache &cache,
                                        bool is_first_chunk) const {
  mx::array x = RunSubsampling(mel_chunk, cache, is_first_chunk);
  const int chunk_frames = x.shape(1);
  const int total_k = history_frames_ + chunk_frames;
  const bool use_steady = (chunk_frames == chunk_encoder_frames_);
  const mx::array pos_emb =
      use_steady ? steady_pos_emb_
                 : mx::astype(omni_common::RelativePositionTable(total_k,
                                                                 hidden_size_),
                              compute_dtype_);

  // Only need an additive mask when seen_frames < history_frames_ (during the
  // initial silence prime) or if chunk_frames > chunk_encoder_frames_.
  std::optional<mx::array> additive_mask;
  if (cache.seen_frames < history_frames_) {
    std::vector<float> mask_data(static_cast<size_t>(chunk_frames) * total_k,
                                 0.0f);
    const int max_chunk_diff = history_frames_ / chunk_encoder_frames_;
    for (int q = 0; q < chunk_frames; ++q) {
      const int q_pos = cache.seen_frames + q;
      const int q_chunk = q_pos / chunk_encoder_frames_;
      for (int k = 0; k < total_k; ++k) {
        const int k_pos = cache.seen_frames - history_frames_ + k;
        const int k_chunk =
            k_pos >= 0 ? (k_pos / chunk_encoder_frames_) : -100000;
        const int diff = q_chunk - k_chunk;
        const bool valid =
            (k_pos >= 0) && (diff >= 0) && (diff <= max_chunk_diff);
        if (!valid) {
          mask_data[static_cast<size_t>(q) * total_k + k] =
              -std::numeric_limits<float>::infinity();
        }
      }
    }
    additive_mask = mx::astype(
        mx::array(mask_data.data(), {1, 1, chunk_frames, total_k}, mx::float32),
        compute_dtype_);
  }

  for (int layer = 0; layer < num_layers_; ++layer) {
    x = RunConformerLayer(x, layer, pos_emb, use_steady, additive_mask, cache);
  }
  cache.seen_frames += chunk_frames;
  return x;
}

SilencePrimeSnapshot
PerceptionEngine::BuildSilencePrime(int prime_frames) const {
  if (prime_frames % chunk_encoder_frames_ != 0) {
    throw std::invalid_argument(
        "encoder_prime_frames must be a multiple of chunk_encoder_frames");
  }
  EncoderCache cache = ZeroCache();
  std::vector<float> audio_buffer(
      static_cast<size_t>(prime_frames) * kFrameSamples, 0.0f);
  int audio_base_samples = 0;
  int mel_used_frames = 0;
  int produced = 0;

  while (true) {
    const bool is_first = (mel_used_frames == 0);
    const int end_mel = mel_used_frames +
                        (is_first ? first_mel_frames_ : subsequent_mel_frames_);
    const int req_samples = RequiredChunkSamples(end_mel);
    const int total_samples =
        audio_base_samples + static_cast<int>(audio_buffer.size());
    if (total_samples < req_samples) {
      break;
    }
    const int seg_start =
        std::max(0, (mel_used_frames - kMelOverlapFrames) * hop_length_);
    const int seg_first_mel = seg_start / hop_length_;
    const int slice_start_mel = mel_used_frames - seg_first_mel;
    const int slice_end_mel = end_mel - seg_first_mel;
    const int seg_len = req_samples - seg_start;

    const mx::array mel_full = ExtractMel(
        audio_buffer.data() + (seg_start - audio_base_samples), seg_len);
    const mx::array mel_slice =
        mx::astype(mx::expand_dims(mx::slice(mel_full, {slice_start_mel, 0},
                                             {slice_end_mel, num_mel_bins_}),
                                   0),
                   compute_dtype_);
    const mx::array encoded = EncodeChunk(mel_slice, cache, is_first);
    mx::eval(encoded);
    produced += encoded.shape(1);

    mel_used_frames = end_mel;
    const int keep_from =
        std::max(0, (mel_used_frames - kMelOverlapFrames) * hop_length_);
    const int drop = keep_from - audio_base_samples;
    if (drop > 0) {
      audio_buffer.erase(audio_buffer.begin(), audio_buffer.begin() + drop);
      audio_base_samples += drop;
    }
  }

  if (produced != prime_frames) {
    throw std::runtime_error("Silence prime expected " +
                             std::to_string(prime_frames) + " frames, got " +
                             std::to_string(produced));
  }

  // Materialize all cache arrays once so per-session copy is instant &
  // zero-graph.
  std::vector<mx::array> cache_arrays;
  cache_arrays.insert(cache_arrays.end(), cache.subsampling_conv_states.begin(),
                      cache.subsampling_conv_states.end());
  cache_arrays.insert(cache_arrays.end(), cache.key_states.begin(),
                      cache.key_states.end());
  cache_arrays.insert(cache_arrays.end(), cache.value_states.begin(),
                      cache.value_states.end());
  cache_arrays.insert(cache_arrays.end(), cache.conv1d_states.begin(),
                      cache.conv1d_states.end());
  mx::eval(cache_arrays);

  SilencePrimeSnapshot snap;
  snap.encoder_cache = std::move(cache);
  snap.audio_tail = std::move(audio_buffer);
  snap.audio_base_samples = audio_base_samples;
  snap.mel_used_frames = mel_used_frames;
  return snap;
}

PerceptionSessionState PerceptionEngine::NewSession() const {
  PerceptionSessionState state;
  const size_t lag_samples =
      static_cast<size_t>(config_.user_frame_lag) * kFrameSamples;
  if (silence_prime_.has_value()) {
    state.encoder_cache = silence_prime_->encoder_cache;
    state.audio_buffer = silence_prime_->audio_tail;
    state.audio_buffer.insert(state.audio_buffer.end(), lag_samples, 0.0f);
    state.audio_base_samples = silence_prime_->audio_base_samples;
    state.mel_used_frames = silence_prime_->mel_used_frames;
  } else {
    state.encoder_cache = ZeroCache();
    state.audio_buffer.assign(lag_samples, 0.0f);
    state.audio_base_samples = 0;
    state.mel_used_frames = 0;
  }
  return state;
}

BlockSpeechActivity PerceptionEngine::EvaluateVad(PerceptionSessionState &state,
                                                  const float *samples,
                                                  int sample_count) const {
  double sum_sq = 0.0;
  for (int i = 0; i < sample_count; ++i) {
    sum_sq += static_cast<double>(samples[i]) * static_cast<double>(samples[i]);
  }
  const float rms =
      static_cast<float>(std::sqrt(sum_sq / std::max(1, sample_count)));
  if (!vad_) {
    return {rms >= kListeningRmsThreshold, rms >= kTalkingOverRmsThreshold};
  }
  state.vad_window_buffer.insert(state.vad_window_buffer.end(), samples,
                                 samples + sample_count);
  const int chunks = static_cast<int>(state.vad_window_buffer.size()) /
                     silero_vad::kChunkSamples;
  float max_prob = 0.0f;
  if (chunks > 0) {
    const std::vector<float> probs =
        vad_->Feed(state.vad_window_buffer.data(), chunks, state.vad_state);
    for (float p : probs) {
      max_prob = std::max(max_prob, p);
    }
    state.vad_window_buffer.erase(
        state.vad_window_buffer.begin(),
        state.vad_window_buffer.begin() +
            static_cast<std::ptrdiff_t>(chunks * silero_vad::kChunkSamples));
  }
  return {max_prob >= kSpeechProbThreshold && rms >= kListeningRmsThreshold,
          max_prob >= kSpeechProbThreshold && rms >= kTalkingOverRmsThreshold};
}

bool PerceptionEngine::WillSubBlockTriggerEncoder(
    const PerceptionSessionState &state, int sample_count) const {
  const bool is_first = (state.mel_used_frames == 0);
  const int end_mel = state.mel_used_frames +
                      (is_first ? first_mel_frames_ : subsequent_mel_frames_);
  const int req_samples = RequiredChunkSamples(end_mel);
  const int total_samples = state.audio_base_samples +
                            static_cast<int>(state.audio_buffer.size()) +
                            std::max(0, sample_count);
  return total_samples >= req_samples;
}

std::pair<double, double>
PerceptionEngine::FeedAudioSubBlock(PerceptionSessionState &state,
                                    const float *samples,
                                    int sample_count) const {
  double mel_ms = 0.0;
  double encoder_ms = 0.0;
  if (sample_count > 0 && samples != nullptr) {
    state.audio_buffer.insert(state.audio_buffer.end(), samples,
                              samples + sample_count);
  }
  while (true) {
    const bool is_first = (state.mel_used_frames == 0);
    const int end_mel = state.mel_used_frames +
                        (is_first ? first_mel_frames_ : subsequent_mel_frames_);
    const int req_samples = RequiredChunkSamples(end_mel);
    const int total_samples =
        state.audio_base_samples + static_cast<int>(state.audio_buffer.size());
    if (total_samples < req_samples) {
      break;
    }
    const int seg_start =
        std::max(0, (state.mel_used_frames - kMelOverlapFrames) * hop_length_);
    const int seg_first_mel = seg_start / hop_length_;
    const int slice_start_mel = state.mel_used_frames - seg_first_mel;
    const int slice_end_mel = end_mel - seg_first_mel;
    const int seg_len = req_samples - seg_start;

    const auto t_mel = std::chrono::steady_clock::now();
    const mx::array mel_full = ExtractMel(
        state.audio_buffer.data() + (seg_start - state.audio_base_samples),
        seg_len);
    const mx::array mel_slice =
        mx::astype(mx::expand_dims(mx::slice(mel_full, {slice_start_mel, 0},
                                             {slice_end_mel, num_mel_bins_}),
                                   0),
                   compute_dtype_);
    mel_ms += ElapsedMs(t_mel);

    const auto t_enc = std::chrono::steady_clock::now();
    const mx::array encoded =
        EncodeChunk(mel_slice, state.encoder_cache, is_first);
    const mx::array encoded_f32 = mx::astype(encoded, mx::float32);
    if (!options_.async_eval_pipeline) {
      mx::eval(encoded_f32);
    } else {
      mx::async_eval(encoded_f32);
    }
    encoder_ms += ElapsedMs(t_enc);

    for (int f = 0; f < encoded_f32.shape(1); ++f) {
      state.ready_frames.push_back(mx::reshape(
          mx::slice(encoded_f32, {0, f, 0}, {1, f + 1, hidden_size_}),
          {hidden_size_}));
    }

    state.mel_used_frames = end_mel;
    const int keep_from =
        std::max(0, (state.mel_used_frames - kMelOverlapFrames) * hop_length_);
    const int drop = keep_from - state.audio_base_samples;
    if (drop > 0) {
      state.audio_buffer.erase(state.audio_buffer.begin(),
                               state.audio_buffer.begin() + drop);
      state.audio_base_samples += drop;
    }
  }
  return {mel_ms, encoder_ms};
}

PerceptionOutput
PerceptionEngine::FinalizeBufferedBlock(PerceptionSessionState &state,
                                        const float *block_samples,
                                        int block_sample_count) const {
  PerceptionOutput out;
  const auto t_vad = std::chrono::steady_clock::now();
  const BlockSpeechActivity act =
      EvaluateVad(state, block_samples, block_sample_count);
  out.vad_ms = ElapsedMs(t_vad);
  out.is_listening_speech = act.is_listening_speech;
  out.is_talking_over_speech = act.is_talking_over_speech;

  if (!state.ready_frames.empty()) {
    out.encoder_frame = std::move(state.ready_frames.front());
    state.ready_frames.pop_front();
    out.frame_index = state.emitted_frame_count++;
  }
  return out;
}

PerceptionOutput PerceptionEngine::StepBlock(PerceptionSessionState &state,
                                             const float *samples,
                                             int sample_count) const {
  auto [mel_ms, enc_ms] = FeedAudioSubBlock(state, samples, sample_count);
  PerceptionOutput out = FinalizeBufferedBlock(state, samples, sample_count);
  out.mel_ms = mel_ms;
  out.encoder_ms = enc_ms;
  return out;
}

PerceptionOutput
PerceptionEngine::DrainEos(PerceptionSessionState &state) const {
  PerceptionOutput out;
  if (!state.ready_frames.empty()) {
    out.encoder_frame = std::move(state.ready_frames.front());
    state.ready_frames.pop_front();
    out.frame_index = state.emitted_frame_count++;
  }
  return out;
}

} // namespace amphionlive
