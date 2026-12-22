// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_redae.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace firered_tts3 {

namespace mx = mlx::core;

namespace {

constexpr float kEnvelopeFloor = 1e-8f;
constexpr float kMaxSpectralMagnitude = 100.0f;
constexpr int kMaxDownsamplePatchesPerBatch = 4096;

std::string JoinPrefix(const std::string &prefix, const std::string &suffix) {
  return prefix.empty() ? suffix : prefix + "." + suffix;
}

mx::array PeriodicHannWindow(int length) {
  std::vector<float> window(static_cast<size_t>(length));
  for (int i = 0; i < length; ++i) {
    window[static_cast<size_t>(i)] = static_cast<float>(
        0.5 * (1.0 - std::cos(2.0 * M_PI * static_cast<double>(i) /
                              static_cast<double>(length))));
  }
  return mx::array(window.data(), {length}, mx::float32);
}

void RequireLinearShape(const omni_common::Checkpoint &checkpoint,
                        const std::string &prefix, int out_features,
                        int in_features, bool require_bias) {
  if (!checkpoint.Has(prefix + ".scales")) {
    checkpoint.RequireShape(prefix + ".weight", {out_features, in_features});
  } else {
    (void)checkpoint.Weight(prefix + ".weight");
  }
  if (require_bias || checkpoint.Has(prefix + ".bias")) {
    checkpoint.RequireShape(prefix + ".bias", {out_features});
  } else {
  }
}

void ValidateQwen3Weights(const omni_common::Checkpoint &checkpoint,
                          const std::string &prefix,
                          const omni_common::Qwen3DecoderConfig &config,
                          int intermediate_size) {
  checkpoint.RequireShape(JoinPrefix(prefix, "norm.weight"),
                          {config.hidden_size});
  const int q_dim = config.num_attention_heads * config.head_dim;
  const int kv_dim = config.num_key_value_heads * config.head_dim;
  for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string layer_prefix =
        JoinPrefix(prefix, "layers." + std::to_string(layer));
    checkpoint.RequireShape(layer_prefix + ".input_layernorm.weight",
                            {config.hidden_size});
    checkpoint.RequireShape(layer_prefix + ".post_attention_layernorm.weight",
                            {config.hidden_size});
    RequireLinearShape(checkpoint, layer_prefix + ".self_attn.q_proj", q_dim,
                       config.hidden_size, false);
    RequireLinearShape(checkpoint, layer_prefix + ".self_attn.k_proj", kv_dim,
                       config.hidden_size, false);
    RequireLinearShape(checkpoint, layer_prefix + ".self_attn.v_proj", kv_dim,
                       config.hidden_size, false);
    RequireLinearShape(checkpoint, layer_prefix + ".self_attn.o_proj",
                       config.hidden_size, q_dim, false);
    if (config.has_query_key_norm) {
      checkpoint.RequireShape(layer_prefix + ".self_attn.q_norm.weight",
                              {config.head_dim});
      checkpoint.RequireShape(layer_prefix + ".self_attn.k_norm.weight",
                              {config.head_dim});
    } else {
    }
    RequireLinearShape(checkpoint, layer_prefix + ".mlp.gate_proj",
                       intermediate_size, config.hidden_size, false);
    RequireLinearShape(checkpoint, layer_prefix + ".mlp.up_proj",
                       intermediate_size, config.hidden_size, false);
    RequireLinearShape(checkpoint, layer_prefix + ".mlp.down_proj",
                       config.hidden_size, intermediate_size, false);
  }
}

omni_common::Qwen3DecoderConfig MakeEncoderQwen3Config(const RedAEConfig &cfg) {
  omni_common::Qwen3DecoderConfig qwen;
  qwen.num_hidden_layers = cfg.enc_num_hidden_layers;
  qwen.num_attention_heads = cfg.enc_num_attention_heads;
  qwen.num_key_value_heads = cfg.enc_num_key_value_heads;
  qwen.head_dim = cfg.enc_head_dim;
  qwen.rms_norm_eps = cfg.rms_norm_eps;
  qwen.rope_theta = cfg.rope_theta;
  qwen.has_query_key_norm = true;
  qwen.traditional_rope = false;
  qwen.hidden_size = cfg.enc_hidden_size;
  qwen.sliding_window =
      cfg.enc_use_sliding_window ? cfg.enc_sliding_window : -1;
  qwen.max_window_layers = cfg.enc_max_window_layers;
  return qwen;
}

omni_common::Qwen3DecoderConfig
MakeDownsampleQwen3Config(const RedAEConfig &cfg) {
  omni_common::Qwen3DecoderConfig qwen;
  qwen.num_hidden_layers = cfg.enc_downsample_num_hidden_layers;
  qwen.num_attention_heads = cfg.enc_num_attention_heads;
  qwen.num_key_value_heads = cfg.enc_num_key_value_heads;
  qwen.head_dim = cfg.enc_head_dim;
  qwen.rms_norm_eps = cfg.rms_norm_eps;
  qwen.rope_theta = cfg.rope_theta;
  qwen.has_query_key_norm = true;
  qwen.traditional_rope = false;
  qwen.hidden_size = cfg.enc_hidden_size;
  qwen.sliding_window = -1;
  qwen.max_window_layers = 0;
  return qwen;
}

omni_common::Qwen3DecoderConfig MakeDecoderQwen3Config(const RedAEConfig &cfg) {
  omni_common::Qwen3DecoderConfig qwen;
  qwen.num_hidden_layers = cfg.dec_num_hidden_layers;
  qwen.num_attention_heads = cfg.dec_num_attention_heads;
  qwen.num_key_value_heads = cfg.dec_num_key_value_heads;
  qwen.head_dim = cfg.dec_head_dim;
  qwen.rms_norm_eps = cfg.rms_norm_eps;
  qwen.rope_theta = cfg.rope_theta;
  qwen.has_query_key_norm = true;
  qwen.traditional_rope = false;
  qwen.hidden_size = cfg.dec_hidden_size;
  qwen.sliding_window =
      cfg.dec_use_sliding_window ? cfg.dec_sliding_window : -1;
  qwen.max_window_layers = cfg.dec_max_window_layers;
  return qwen;
}

// Overlap-adds [batch, frames, n_fft] at stride hop_length into
// [batch, (frames - 1) * hop_length + n_fft] where n_fft % hop_length == 0.
mx::array OverlapAdd(const mx::array &frames, int n_fft, int hop_length) {
  const int batch = frames.shape(0);
  const int frame_count = frames.shape(1);
  const int blocks = n_fft / hop_length;
  std::optional<mx::array> total;
  for (int block = 0; block < blocks; ++block) {
    const mx::array slice =
        mx::slice(frames, {0, 0, block * hop_length},
                  {batch, frame_count, (block + 1) * hop_length});
    const mx::array shifted =
        mx::pad(slice, {{0, 0}, {block, blocks - 1 - block}, {0, 0}});
    total = total.has_value() ? mx::add(*total, shifted) : shifted;
  }
  return mx::reshape(*total, {batch, (frame_count + blocks - 1) * hop_length});
}

mx::Dtype LinearInputDtype(const omni_common::Checkpoint &checkpoint,
                           const std::string &linear_prefix) {
  if (checkpoint.Has(linear_prefix + ".scales")) {
    return checkpoint.Weight(linear_prefix + ".scales").dtype();
  } else {
    return checkpoint.Weight(linear_prefix + ".weight").dtype();
  }
}

} // namespace

RedAEConfig RedAEConfig::FromJson(const nlohmann::json &config) {
  RedAEConfig parsed;
  parsed.audio_patch_size =
      config.value("audio_patch_size", parsed.audio_patch_size);
  parsed.audio_sample_rate =
      config.value("audio_sample_rate", parsed.audio_sample_rate);
  parsed.bottleneck_dim = config.value("bottleneck_dim", parsed.bottleneck_dim);

  parsed.enc_hidden_size =
      config.value("enc_hidden_size", parsed.enc_hidden_size);
  parsed.enc_intermediate_size =
      config.value("enc_intermediate_size", parsed.enc_intermediate_size);
  parsed.enc_num_hidden_layers =
      config.value("enc_num_hidden_layers", parsed.enc_num_hidden_layers);
  parsed.enc_num_attention_heads =
      config.value("enc_num_attention_heads", parsed.enc_num_attention_heads);
  parsed.enc_num_key_value_heads =
      config.value("enc_num_key_value_heads", parsed.enc_num_key_value_heads);
  parsed.enc_head_dim = config.value("enc_head_dim", parsed.enc_head_dim);
  parsed.enc_sliding_window =
      config.value("enc_sliding_window", parsed.enc_sliding_window);
  parsed.enc_use_sliding_window =
      config.value("enc_use_sliding_window", parsed.enc_use_sliding_window);
  parsed.enc_max_window_layers =
      config.value("enc_max_window_layers", parsed.enc_max_window_layers);
  parsed.enc_downsample_num_hidden_layers =
      config.value("enc_downsample_num_hidden_layers",
                   parsed.enc_downsample_num_hidden_layers);
  parsed.enc_extra_downsample_rate = config.value(
      "enc_extra_downsample_rate", parsed.enc_extra_downsample_rate);

  parsed.dec_hidden_size =
      config.value("dec_hidden_size", parsed.dec_hidden_size);
  parsed.dec_intermediate_size =
      config.value("dec_intermediate_size", parsed.dec_intermediate_size);
  parsed.dec_num_hidden_layers =
      config.value("dec_num_hidden_layers", parsed.dec_num_hidden_layers);
  parsed.dec_num_attention_heads =
      config.value("dec_num_attention_heads", parsed.dec_num_attention_heads);
  parsed.dec_num_key_value_heads =
      config.value("dec_num_key_value_heads", parsed.dec_num_key_value_heads);
  parsed.dec_head_dim = config.value("dec_head_dim", parsed.dec_head_dim);
  parsed.dec_sliding_window =
      config.value("dec_sliding_window", parsed.dec_sliding_window);
  parsed.dec_use_sliding_window =
      config.value("dec_use_sliding_window", parsed.dec_use_sliding_window);
  parsed.dec_max_window_layers =
      config.value("dec_max_window_layers", parsed.dec_max_window_layers);

  parsed.rms_norm_eps = config.value("rms_norm_eps", parsed.rms_norm_eps);
  parsed.rope_theta = config.value("rope_theta", parsed.rope_theta);
  parsed.Validate();
  return parsed;
}

void RedAEConfig::Validate() const {
  if (audio_patch_size <= 0 || audio_patch_size % 2 != 0) {
    throw std::invalid_argument(
        "RedAEConfig audio_patch_size must be a positive even integer");
  } else if (audio_sample_rate <= 0 || bottleneck_dim <= 0) {
    throw std::invalid_argument(
        "RedAEConfig audio_sample_rate and bottleneck_dim must be positive");
  } else if (enc_extra_downsample_rate < 1) {
    throw std::invalid_argument(
        "RedAEConfig enc_extra_downsample_rate must be at least 1");
  } else if (enc_hidden_size <= 0 || enc_intermediate_size <= 0 ||
             enc_num_hidden_layers <= 0 || enc_num_attention_heads <= 0 ||
             enc_num_key_value_heads <= 0 || enc_head_dim <= 0 ||
             enc_num_attention_heads % enc_num_key_value_heads != 0 ||
             enc_max_window_layers < 0) {
    throw std::invalid_argument("RedAEConfig encoder dimensions are invalid");
  } else if (enc_use_sliding_window && enc_sliding_window <= 0) {
    throw std::invalid_argument(
        "RedAEConfig enc_sliding_window must be positive when enabled");
  } else if (enc_extra_downsample_rate > 1 &&
             enc_downsample_num_hidden_layers <= 0) {
    throw std::invalid_argument(
        "RedAEConfig enc_downsample_num_hidden_layers must be positive");
  } else if (dec_hidden_size <= 0 || dec_intermediate_size <= 0 ||
             dec_num_hidden_layers <= 0 || dec_num_attention_heads <= 0 ||
             dec_num_key_value_heads <= 0 || dec_head_dim <= 0 ||
             dec_num_attention_heads % dec_num_key_value_heads != 0 ||
             dec_max_window_layers < 0) {
    throw std::invalid_argument("RedAEConfig decoder dimensions are invalid");
  } else if (dec_use_sliding_window && dec_sliding_window <= 0) {
    throw std::invalid_argument(
        "RedAEConfig dec_sliding_window must be positive when enabled");
  } else if (rms_norm_eps <= 0.0f || rope_theta <= 0.0f) {
    throw std::invalid_argument(
        "RedAEConfig rms_norm_eps and rope_theta must be positive");
  } else {
  }
}

RedAEAudioEncoder::RedAEAudioEncoder(const omni_common::Checkpoint &checkpoint,
                                     RedAEConfig config, std::string prefix)
    : checkpoint_(checkpoint), config_([&] {
        config.Validate();
        return config;
      }()),
      prefix_(std::move(prefix)),
      input_dtype_(LinearInputDtype(checkpoint_, Name("in_proj.0"))),
      qwen3_(checkpoint_, Name("qwen3"), MakeEncoderQwen3Config(config_)) {
  RequireLinearShape(checkpoint_, Name("in_proj.0"), config_.enc_hidden_size,
                     config_.audio_patch_size, true);
  RequireLinearShape(checkpoint_, Name("in_proj.1"), config_.enc_hidden_size,
                     config_.enc_hidden_size, true);
  ValidateQwen3Weights(checkpoint_, Name("qwen3"), qwen3_.config(),
                       config_.enc_intermediate_size);
  if (config_.enc_extra_downsample_rate > 1) {
    const auto downsample_config = MakeDownsampleQwen3Config(config_);
    checkpoint_.RequireShape(Name("downsample.cls_tok"),
                             {1, 1, config_.enc_hidden_size});
    ValidateQwen3Weights(checkpoint_, Name("downsample.qwen3"),
                         downsample_config, config_.enc_intermediate_size);
    downsample_.emplace(checkpoint_, Name("downsample.qwen3"),
                        downsample_config);
  } else {
  }
  RequireLinearShape(checkpoint_, Name("out_proj"), config_.bottleneck_dim,
                     config_.enc_hidden_size, true);
}

std::string RedAEAudioEncoder::Name(const std::string &suffix) const {
  return JoinPrefix(prefix_, suffix);
}

mx::array RedAEAudioEncoder::Downsample(const mx::array &hidden_states) const {
  const int batch = hidden_states.shape(0);
  const int length = hidden_states.shape(1);
  const int rate = config_.enc_extra_downsample_rate;
  const int hidden_size = config_.enc_hidden_size;
  if (length % rate != 0) {
    throw std::invalid_argument(
        "RedAE downsample input length must be divisible by downsample rate");
  } else {
  }
  const int total_groups = batch * (length / rate);
  const mx::array grouped =
      mx::reshape(hidden_states, {total_groups, rate, hidden_size});
  const mx::array cls_tok = mx::astype(
      checkpoint_.Weight(Name("downsample.cls_tok")), grouped.dtype());
  std::vector<mx::array> chunks;
  for (int start = 0; start < total_groups;
       start += kMaxDownsamplePatchesPerBatch) {
    const int stop =
        std::min(start + kMaxDownsamplePatchesPerBatch, total_groups);
    const int chunk_size = stop - start;
    const mx::array group_chunk =
        mx::slice(grouped, {start, 0, 0}, {stop, rate, hidden_size});
    const mx::array cls_broadcast =
        mx::broadcast_to(cls_tok, {chunk_size, 1, hidden_size});
    const mx::array with_cls = mx::concatenate({group_chunk, cls_broadcast}, 1);
    std::vector<omni_common::KVCache> caches = downsample_->NewCaches();
    const mx::array encoded =
        downsample_->Normalize(downsample_->Forward(with_cls, caches));
    const mx::array cls_output = mx::squeeze(
        mx::slice(encoded, {0, rate, 0}, {chunk_size, rate + 1, hidden_size}),
        1);
    if (total_groups > kMaxDownsamplePatchesPerBatch) {
      mx::async_eval(cls_output);
    } else {
    }
    chunks.push_back(cls_output);
  }
  const mx::array combined =
      chunks.size() == 1 ? chunks[0] : mx::concatenate(chunks, 0);
  return mx::reshape(combined, {batch, length / rate, hidden_size});
}

mx::array RedAEAudioEncoder::Encode(const mx::array &audio) const {
  if (audio.ndim() != 2) {
    throw std::invalid_argument(
        "RedAEAudioEncoder::Encode expects rank-2 [batch, samples] audio");
  } else if (audio.shape(0) <= 0 || audio.shape(1) <= 0) {
    throw std::invalid_argument(
        "RedAEAudioEncoder::Encode expects non-empty audio");
  } else if (audio.shape(1) % DownsampleRate() != 0) {
    throw std::invalid_argument(
        "RedAEAudioEncoder::Encode sample count must be divisible by "
        "DownsampleRate()");
  } else {
  }
  const int batch = audio.shape(0);
  const int patch_count = audio.shape(1) / config_.audio_patch_size;
  mx::array hidden =
      mx::reshape(mx::astype(audio, input_dtype_),
                  {batch, patch_count, config_.audio_patch_size});
  hidden = checkpoint_.Linear(hidden, Name("in_proj.0"));
  hidden = checkpoint_.Linear(hidden, Name("in_proj.1"));
  std::vector<omni_common::KVCache> caches = qwen3_.NewCaches();
  hidden = qwen3_.Normalize(qwen3_.Forward(hidden, caches));
  if (downsample_.has_value()) {
    hidden = Downsample(hidden);
  } else {
  }
  return checkpoint_.Linear(hidden, Name("out_proj"));
}

RedAEAudioDecoder::RedAEAudioDecoder(const omni_common::Checkpoint &checkpoint,
                                     RedAEConfig config, std::string prefix)
    : checkpoint_(checkpoint), config_([&] {
        config.Validate();
        return config;
      }()),
      prefix_(std::move(prefix)),
      input_dtype_(LinearInputDtype(checkpoint_, Name("in_proj"))),
      istft_out_dtype_(LinearInputDtype(checkpoint_, Name("istft_head.out"))),
      qwen3_(checkpoint_, Name("qwen3"), MakeDecoderQwen3Config(config_)),
      window_([&] {
        const std::string window_name = Name("istft_head.istft.window");
        if (checkpoint_.Has(window_name)) {
          checkpoint_.RequireShape(window_name, {config_.FftSize()});
          return mx::astype(checkpoint_.Weight(window_name), mx::float32);
        } else {
          return PeriodicHannWindow(config_.FftSize());
        }
      }()),
      window_squared_(mx::square(window_)) {
  RequireLinearShape(checkpoint_, Name("in_proj"),
                     config_.enc_extra_downsample_rate *
                         config_.dec_hidden_size,
                     config_.bottleneck_dim, true);
  ValidateQwen3Weights(checkpoint_, Name("qwen3"), qwen3_.config(),
                       config_.dec_intermediate_size);
  RequireLinearShape(checkpoint_, Name("istft_head.out"), config_.FftSize() + 2,
                     config_.dec_hidden_size, true);
  mx::async_eval({window_, window_squared_});
}

std::string RedAEAudioDecoder::Name(const std::string &suffix) const {
  return JoinPrefix(prefix_, suffix);
}

RedAEDecoderState RedAEAudioDecoder::NewState() const {
  RedAEDecoderState state;
  state.caches = qwen3_.NewCaches();
  return state;
}

mx::array RedAEAudioDecoder::ProjectInput(const mx::array &latents) const {
  if (latents.ndim() != 3) {
    throw std::invalid_argument(
        "RedAEAudioDecoder expects rank-3 [batch, frames, dim] latents");
  } else if (latents.shape(0) <= 0 || latents.shape(1) <= 0 ||
             latents.shape(2) != config_.bottleneck_dim) {
    throw std::invalid_argument(
        "RedAEAudioDecoder latents have invalid shape for bottleneck_dim");
  } else {
  }
  const int batch = latents.shape(0);
  const int decoder_frames =
      latents.shape(1) * config_.enc_extra_downsample_rate;
  const mx::array projected =
      checkpoint_.Linear(mx::astype(latents, input_dtype_), Name("in_proj"));
  return mx::reshape(projected,
                     {batch, decoder_frames, config_.dec_hidden_size});
}

mx::array
RedAEAudioDecoder::WindowedFrames(const mx::array &hidden_states) const {
  const int n_fft = config_.FftSize();
  const int bins = n_fft / 2 + 1;
  const int batch = hidden_states.shape(0);
  const int frame_count = hidden_states.shape(1);
  // Keep spectral projection, phase, and overlap-add in float32 to avoid
  // waveform drift even when the Qwen3 backbone runs in bfloat16.
  const mx::array predicted =
      mx::astype(checkpoint_.Linear(mx::astype(hidden_states, istft_out_dtype_),
                                    Name("istft_head.out")),
                 mx::float32);
  const mx::array magnitude = mx::minimum(
      mx::exp(mx::slice(predicted, {0, 0, 0}, {batch, frame_count, bins})),
      mx::array(kMaxSpectralMagnitude, mx::float32));
  const mx::array phase =
      mx::slice(predicted, {0, 0, bins}, {batch, frame_count, 2 * bins});
  const mx::array real = mx::multiply(magnitude, mx::cos(phase));
  const mx::array imag = mx::multiply(magnitude, mx::sin(phase));
  const mx::array spectrum =
      mx::add(mx::astype(real, mx::complex64),
              mx::multiply(mx::array(mx::complex64_t{0.0f, 1.0f}),
                           mx::astype(imag, mx::complex64)));
  const mx::array time_frames = mx::fft::irfft(spectrum, n_fft, -1);
  return mx::multiply(time_frames, window_);
}

std::pair<mx::array, mx::array> RedAEAudioDecoder::OverlapAddWithEnvelope(
    const mx::array &windowed_frames) const {
  const int n_fft = config_.FftSize();
  const int hop_length = config_.HopLength();
  const int frame_count = windowed_frames.shape(1);
  const mx::array waveform = OverlapAdd(windowed_frames, n_fft, hop_length);
  const mx::array repeated_window_sq = mx::broadcast_to(
      mx::reshape(window_squared_, {1, 1, n_fft}), {1, frame_count, n_fft});
  const mx::array envelope = OverlapAdd(repeated_window_sq, n_fft, hop_length);
  return {waveform, envelope};
}

mx::array RedAEAudioDecoder::Decode(const mx::array &latents) const {
  const int n_fft = config_.FftSize();
  const int hop_length = config_.HopLength();
  const int padding_samples = (n_fft - hop_length) / 2;
  mx::array hidden = ProjectInput(latents);
  std::vector<omni_common::KVCache> caches = qwen3_.NewCaches();
  hidden = qwen3_.Normalize(qwen3_.Forward(hidden, caches));
  const mx::array windowed = WindowedFrames(hidden);
  const auto [waveform, envelope] = OverlapAddWithEnvelope(windowed);
  const int batch = waveform.shape(0);
  const int output_samples = waveform.shape(1);
  const mx::array trimmed_waveform =
      mx::slice(waveform, {0, padding_samples},
                {batch, output_samples - padding_samples});
  const mx::array trimmed_envelope = mx::slice(
      envelope, {0, padding_samples}, {1, output_samples - padding_samples});
  return mx::divide(
      trimmed_waveform,
      mx::maximum(trimmed_envelope, mx::array(kEnvelopeFloor, mx::float32)));
}

mx::array RedAEAudioDecoder::DecodeStream(const mlx::core::array &latents,
                                          RedAEDecoderState &state,
                                          bool last_chunk) const {
  const int n_fft = config_.FftSize();
  const int hop_length = config_.HopLength();
  const int padding_samples = (n_fft - hop_length) / 2;
  const int overlap_samples = n_fft - hop_length;
  const int cached_frame_count = n_fft / hop_length - 1;

  mx::array hidden = ProjectInput(latents);
  const int batch = hidden.shape(0);
  const int new_decoder_frames = hidden.shape(1);

  if (state.caches.empty()) {
    state.caches = qwen3_.NewCaches();
  } else if (static_cast<int>(state.caches.size()) !=
             config_.dec_num_hidden_layers) {
    throw std::invalid_argument(
        "RedAEDecoderState cache count does not match decoder layer count");
  } else {
  }

  hidden = qwen3_.Normalize(qwen3_.Forward(hidden, state.caches));
  mx::array windowed = WindowedFrames(hidden);
  const bool has_cache = state.istft_cache.has_value();
  if (has_cache) {
    if (state.istft_cache->ndim() != 3 ||
        state.istft_cache->shape(0) != batch ||
        state.istft_cache->shape(1) != cached_frame_count ||
        state.istft_cache->shape(2) != n_fft) {
      throw std::invalid_argument(
          "RedAEDecoderState istft_cache has unexpected shape");
    } else {
    }
    windowed = mx::concatenate({*state.istft_cache, windowed}, 1);
  } else if (!last_chunk && windowed.shape(1) < cached_frame_count) {
    throw std::invalid_argument(
        "first non-terminal RedAE stream chunk must produce at least "
        "n_fft / hop_length - 1 decoder frames");
  } else {
  }

  const int total_frames = windowed.shape(1);
  if (total_frames >= cached_frame_count) {
    state.istft_cache =
        mx::slice(windowed, {0, total_frames - cached_frame_count, 0},
                  {batch, total_frames, n_fft});
  } else {
    state.istft_cache = windowed;
  }

  const auto [raw_waveform, envelope] = OverlapAddWithEnvelope(windowed);
  mx::array waveform =
      mx::divide(raw_waveform,
                 mx::maximum(envelope, mx::array(kEnvelopeFloor, mx::float32)));
  const int left_trim = has_cache ? overlap_samples : padding_samples;
  const int right_trim = last_chunk ? padding_samples : overlap_samples;
  const int output_samples = waveform.shape(1);
  waveform =
      mx::slice(waveform, {0, left_trim}, {batch, output_samples - right_trim});
  state.frames_seen += new_decoder_frames;

  std::vector<mx::array> to_eval = {waveform, *state.istft_cache};
  for (const omni_common::KVCache &cache : state.caches) {
    for (const mx::array &array : cache.Arrays()) {
      to_eval.push_back(array);
    }
  }
  mx::async_eval(to_eval);
  return waveform;
}

mx::array RedAEAudioDecoder::FlushStream(const RedAEDecoderState &state) const {
  if (!state.istft_cache.has_value()) {
    throw std::runtime_error(
        "RedAEAudioDecoder::FlushStream requires a decoded chunk first");
  } else {
  }
  const int n_fft = config_.FftSize();
  const int hop_length = config_.HopLength();
  const int padding_samples = (n_fft - hop_length) / 2;
  const int overlap_samples = n_fft - hop_length;
  const int cached_frame_count = n_fft / hop_length - 1;
  if (state.istft_cache->ndim() != 3 ||
      state.istft_cache->shape(1) != cached_frame_count ||
      state.istft_cache->shape(2) != n_fft) {
    throw std::invalid_argument(
        "RedAEDecoderState istft_cache has unexpected shape for FlushStream");
  } else {
  }
  const auto [raw_waveform, envelope] =
      OverlapAddWithEnvelope(*state.istft_cache);
  const mx::array waveform =
      mx::divide(raw_waveform,
                 mx::maximum(envelope, mx::array(kEnvelopeFloor, mx::float32)));
  const int batch = waveform.shape(0);
  const int output_samples = waveform.shape(1);
  return mx::slice(waveform, {0, overlap_samples},
                   {batch, output_samples - padding_samples});
}

} // namespace firered_tts3
