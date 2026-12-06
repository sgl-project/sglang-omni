// SPDX-License-Identifier: Apache-2.0
#include "fish_s2_pro/fish_s2_pro_model.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/generation.h"
#include "common/kv_cache.h"

namespace fish_s2_pro {

namespace mx = mlx::core;

namespace {

constexpr const char *kSlowPrefix = "model";
constexpr const char *kFastPrefix = "model.fast";
constexpr const char *kCandidateHead = "model.candidate_head";
// Note (XXXXRT666): an unquantized checkpoint's layers are quantized at load,
// the slow transformer's to 8 bits and the fast one's, which a frame runs nine
// times, to 4; the speech keeps its words. Embeddings and heads stay as
// stored, and a quantized checkpoint loads as it is.
constexpr int kSlowQuantizationBits = 8;
constexpr int kFastQuantizationBits = 4;
constexpr int kQuantizationGroupSize = 64;
constexpr const char *kImEndToken = "<|im_end|>";
constexpr const char *kFirstSemanticToken = "<|semantic:0|>";
// Note (Jiaxin Deng): the CUDA sampler's constants (sglang_model.py): a fixed
// 30-candidate top-k, a 16-token repetition history, and the hotter sampling
// it switches to when the last 4 semantic tokens repeat one.
constexpr int kSamplerCandidates = 30;
constexpr size_t kRepetitionHistory = 16;
constexpr size_t kRepeatWindow = 4;
constexpr float kRepeatTemperature = 1.0f;
constexpr float kRepeatTopP = 0.9f;
constexpr float kMinTemperature = 1e-5f;
// The references EncodeReference keeps, as Drama 3 keeps its voices.
constexpr size_t kReferenceCacheSize = 4;

// SGLang's MurmurHash3 x86_32 of a 64-bit seed, a step and a column.
uint32_t MurmurHash(uint64_t seed, uint32_t step, uint32_t column) {
  uint32_t hash = 0;
  const auto mix = [&hash](uint32_t block) {
    block *= 0xCC9E2D51u;
    block = (block << 15) | (block >> 17);
    block *= 0x1B873593u;
    hash ^= block;
    hash = (hash << 13) | (hash >> 19);
    hash = hash * 5 + 0xE6546B64u;
  };
  mix(static_cast<uint32_t>(seed & 0xFFFFFFFFu));
  mix(static_cast<uint32_t>(seed >> 32));
  mix(step);
  mix(column);
  hash ^= 16;
  hash ^= hash >> 16;
  hash *= 0x85EBCA6Bu;
  hash ^= hash >> 13;
  hash *= 0xC2B2AE35u;
  hash ^= hash >> 16;
  return hash;
}

// float32 softmax of values, in place; each exponential is rounded from
// float64, so the result does not depend on the platform's expf.
void Softmax(std::vector<float> &values) {
  const float largest = *std::max_element(values.begin(), values.end());
  float total = 0.0f;
  for (float &value : values) {
    value = static_cast<float>(std::exp(static_cast<double>(value - largest)));
    total += value;
  }
  for (float &value : values) {
    value /= total;
  }
}

} // namespace

namespace {

// Unquantized checkpoints keep the reference's names, which map onto the
// quantized conversions' this way.
constexpr std::pair<const char *, const char *> kReferenceNames[] = {
    {"text_model.model.", "model."},
    {"audio_decoder.layers.", "model.fast_layers."},
    {"audio_decoder.embeddings.", "model.fast_embeddings."},
    {"audio_decoder.norm.", "model.fast_norm."},
    {"audio_decoder.output.", "model.fast_output."},
    {"audio_decoder.codebook_embeddings.", "model.codebook_embeddings."},
};

// The model's tensors (model.safetensors, or its shards) under the quantized
// conversions' names, with the tied projection's candidate rows as a head of
// their own.
omni_common::WeightMap CheckpointWeights(const std::filesystem::path &directory,
                                         const nlohmann::json &config) {
  omni_common::WeightMap weights;
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    const std::string file = entry.path().filename().string();
    if (!file.starts_with("model") || !file.ends_with(".safetensors")) {
      continue;
    } else {
    }
    auto [loaded, metadata] = mx::load_safetensors(entry.path().string());
    for (auto &[stored_name, tensor] : loaded) {
      std::string name = stored_name;
      for (const auto &[reference, converted] : kReferenceNames) {
        if (name.starts_with(reference)) {
          name = converted + name.substr(std::string(reference).size());
          break;
        } else {
        }
      }
      weights.insert_or_assign(name, tensor);
    }
  }
  // Note (XXXXRT666): the sampler reads only the semantic tokens and
  // <|im_end|>, so their rows of the tied embedding table make the frame's
  // projection, about 4k of its 156k rows.
  const int semantic_begin = config.at("semantic_start_token_id").get<int>();
  const int semantic_end = config.at("semantic_end_token_id").get<int>();
  const int im_end = config.at("eos_token_id").get<int>();
  for (const char *part : {".weight", ".scales", ".biases"}) {
    const auto found = weights.find(std::string("model.embeddings") + part);
    if (found == weights.end()) {
      continue;
    } else {
    }
    const mx::array &table = found->second;
    const int width = table.shape(1);
    weights.insert_or_assign(
        std::string(kCandidateHead) + part,
        mx::concatenate(
            {mx::slice(table, {semantic_begin, 0}, {semantic_end + 1, width}),
             mx::slice(table, {im_end, 0}, {im_end + 1, width})},
            0));
  }
  return weights;
}

} // namespace

FishS2ProModel::FishS2ProModel(const std::filesystem::path &model_directory)
    : FishS2ProModel(model_directory,
                     omni_common::ReadJson(model_directory / "config.json")) {}

FishS2ProModel::FishS2ProModel(const std::filesystem::path &model_directory,
                               const nlohmann::json &config)
    : checkpoint_(omni_common::QuantizedCheckpoint(
          CheckpointWeights(model_directory, config), config,
          kQuantizationGroupSize,
          [](const std::string &name) {
            if (name.starts_with("model.layers.")) {
              return kSlowQuantizationBits;
            } else if (name.starts_with("model.fast_layers.")) {
              return kFastQuantizationBits;
            } else {
              return 0;
            }
          })),
      codec_(model_directory), tokenizer_(model_directory) {
  const nlohmann::json &text = config.at("text_config");
  const nlohmann::json &audio = config.at("audio_decoder_config");
  if (text.value("use_moe", false) || audio.value("use_moe", false) ||
      !text.value("tie_word_embeddings", true) ||
      text.at("dim") != audio.at("dim")) {
    throw std::runtime_error("unsupported Fish S2-Pro checkpoint layout");
  } else {
  }
  const auto transformer = [](const std::string &prefix,
                              const nlohmann::json &settings) {
    return TransformerConfig{prefix,
                             settings.at("n_layer").get<int>(),
                             settings.at("n_head").get<int>(),
                             settings.at("n_local_heads").get<int>(),
                             settings.at("head_dim").get<int>(),
                             settings.at("norm_eps").get<float>(),
                             settings.at("rope_base").get<float>(),
                             settings.at("attention_qk_norm").get<bool>()};
  };
  slow_ = transformer(kSlowPrefix, text);
  fast_ = transformer(kFastPrefix, audio);
  codebook_count_ = audio.at("num_codebooks").get<int>();
  codebook_size_ = audio.at("vocab_size").get<int>();
  max_positions_ = text.at("max_seq_len").get<int>();
  semantic_begin_id_ = tokenizer_.AddedTokenId(kFirstSemanticToken);
  semantic_end_id_ = semantic_begin_id_ + codebook_size_ - 1;
  im_end_id_ = tokenizer_.AddedTokenId(kImEndToken);
  if (semantic_begin_id_ != config.at("semantic_start_token_id").get<int>() ||
      semantic_end_id_ != config.at("semantic_end_token_id").get<int>() ||
      tokenizer_.AddedTokenId(
          "<|semantic:" + std::to_string(codebook_size_ - 1) + "|>") !=
          semantic_end_id_ ||
      im_end_id_ < 0 || im_end_id_ != config.at("eos_token_id").get<int>()) {
    throw std::runtime_error(
        "the tokenizer's semantic tokens do not match config.json");
  } else {
  }
  // Note (Jiaxin Deng): the codec's raw weight-norm tensors, freed once
  // folded, would otherwise stay in MLX's buffer cache for the process's life.
  // The checkpoints load asynchronously, so wait for the folds first.
  mx::synchronize();
  mx::clear_cache();
}

mx::array
FishS2ProModel::EncodeReference(const std::vector<float> &samples) const {
  CC_SHA256_CTX digest;
  CC_SHA256_Init(&digest);
  CC_SHA256_Update(&digest, samples.data(),
                   static_cast<CC_LONG>(samples.size() * sizeof(float)));
  std::string reference_key(CC_SHA256_DIGEST_LENGTH, '\0');
  CC_SHA256_Final(reinterpret_cast<unsigned char *>(reference_key.data()),
                  &digest);
  const std::lock_guard<std::mutex> lock(references_mutex_);
  for (auto cached = references_.begin(); cached != references_.end();
       ++cached) {
    if (cached->first == reference_key) {
      references_.splice(references_.begin(), references_, cached);
      return references_.front().second;
    } else {
    }
  }
  const mx::array codes = codec_.Encode(samples);
  references_.emplace_front(reference_key, codes);
  while (references_.size() > kReferenceCacheSize) {
    references_.pop_back();
  }
  return codes;
}

SpeechPrompt FishS2ProModel::BuildPrompt(
    const std::string &text,
    const std::vector<VoiceReference> &references) const {
  SpeechPrompt prompt;
  // Each part is tokenized on its own, as the CUDA server's prompt encoder
  // does.
  const auto append_text = [&](const std::string &part) {
    for (const int id : tokenizer_.Encode(part)) {
      prompt.ids.push_back(id);
      prompt.is_audio.push_back(false);
    }
  };
  if (!references.empty()) {
    append_text("<|im_start|>system\n");
    append_text("convert the provided text to speech reference to the "
                "following:\n\nText:\n");
    for (const VoiceReference &reference : references) {
      if (!reference.text.empty()) {
        append_text("<|speaker:0|>" + reference.text);
      } else {
      }
    }
    append_text("\n\nSpeech:\n");
    for (const VoiceReference &reference : references) {
      if (reference.codes.ndim() != 2 ||
          reference.codes.shape(0) != codebook_count_) {
        throw std::invalid_argument("reference codes must have shape (" +
                                    std::to_string(codebook_count_) + ", T)");
      } else {
      }
      const mx::array codes = mx::astype(reference.codes, mx::int32);
      mx::eval(codes);
      const int32_t *semantic = codes.data<int32_t>();
      for (int frame = 0; frame < codes.shape(1); ++frame) {
        prompt.ids.push_back(semantic_begin_id_ + semantic[frame]);
        prompt.is_audio.push_back(true);
      }
      prompt.audio_codes.push_back(codes);
    }
    append_text(std::string(kImEndToken) + "\n");
  } else {
  }
  append_text("<|im_start|>user\n");
  append_text("<|speaker:0|>" + text);
  append_text(std::string(kImEndToken) + "\n");
  append_text("<|im_start|>assistant\n<|voice|>");
  return prompt;
}

mx::array FishS2ProModel::Embed(const mx::array &ids,
                                const mx::array &codebook_rows,
                                const mx::array &is_audio) const {
  // Every codebook's rows in one lookup, each codebook's ids offset into
  // its block of the table.
  const mx::array offsets =
      mx::reshape(mx::multiply(mx::arange(codebook_count_, mx::int32),
                               mx::array(codebook_size_)),
                  {codebook_count_, 1});
  const mx::array codebook_embeddings = checkpoint_.Embed(
      mx::add(codebook_rows, offsets), "model.codebook_embeddings");
  const mx::array audio_mask = mx::reshape(is_audio, {1, -1, 1});
  const mx::array token_embeddings = checkpoint_.Embed(ids, "model.embeddings");
  const mx::array mixed =
      mx::add(token_embeddings,
              mx::where(audio_mask, mx::sum(codebook_embeddings, 0, true),
                        mx::array(0, token_embeddings.dtype())));
  // Note (Jiaxin Deng): a mixed row is scaled as the reference divides it,
  // by sqrt(codebooks + 1) in the embeddings' dtype.
  return mx::where(
      audio_mask,
      mx::divide(mixed,
                 mx::array(static_cast<float>(std::sqrt(codebook_count_ + 1.0)),
                           mixed.dtype())),
      mixed);
}

mx::array
FishS2ProModel::Forward(const mx::array &x, const TransformerConfig &config,
                        std::vector<omni_common::KVCache> &caches) const {
  const int batch = x.shape(0);
  const int length = x.shape(1);
  const int query_size = config.head_count * config.head_dim;
  const int key_value_size = config.key_value_head_count * config.head_dim;
  const auto layer_prefix = [&](int layer) {
    // The fast transformer's weights are fast_layers, fast_norm.
    return config.prefix +
           (config.prefix == kSlowPrefix ? ".layers." : "_layers.") +
           std::to_string(layer);
  };
  const int offset = caches[0].offset();
  const auto rotate = [&](const mx::array &heads) {
    return mx::fast::rope(heads, config.head_dim, true, config.rope_base, 1.0f,
                          offset);
  };
  const auto split_heads = [&](const mx::array &projection, int start, int size,
                               int head_count) {
    return mx::transpose(
        mx::reshape(
            mx::slice(projection, {0, 0, start}, {batch, length, start + size}),
            {batch, length, head_count, config.head_dim}),
        {0, 2, 1, 3});
  };
  const float scale =
      static_cast<float>(std::pow(static_cast<double>(config.head_dim), -0.5));

  mx::array hidden = x;
  for (int layer = 0; layer < config.layer_count; ++layer) {
    const std::string prefix = layer_prefix(layer);
    const mx::array qkv = checkpoint_.Linear(
        checkpoint_.RmsNorm(hidden, prefix + ".attention_norm",
                            config.norm_eps),
        prefix + ".attention.wqkv");
    mx::array queries = split_heads(qkv, 0, query_size, config.head_count);
    mx::array keys = split_heads(qkv, query_size, key_value_size,
                                 config.key_value_head_count);
    const mx::array values =
        split_heads(qkv, query_size + key_value_size, key_value_size,
                    config.key_value_head_count);
    if (config.has_query_key_norm) {
      queries = checkpoint_.RmsNorm(queries, prefix + ".attention.q_norm",
                                    config.norm_eps);
      keys = checkpoint_.RmsNorm(keys, prefix + ".attention.k_norm",
                                 config.norm_eps);
    } else {
    }
    auto [cached_keys, cached_values] =
        caches[layer].UpdateAndFetch(rotate(keys), values);
    const mx::array attended = mx::fast::scaled_dot_product_attention(
        rotate(queries), cached_keys, cached_values, scale,
        /*window_size=*/-1, length > 1 ? "causal" : "");
    hidden = mx::add(
        hidden,
        checkpoint_.Linear(mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                                       {batch, length, -1}),
                           prefix + ".attention.wo"));
    const mx::array feed_forward_input =
        checkpoint_.RmsNorm(hidden, prefix + ".ffn_norm", config.norm_eps);
    hidden = mx::add(
        hidden,
        checkpoint_.Linear(omni_common::Swiglu(
                               checkpoint_.Linear(feed_forward_input,
                                                  prefix + ".feed_forward.w1"),
                               checkpoint_.Linear(feed_forward_input,
                                                  prefix + ".feed_forward.w3")),
                           prefix + ".feed_forward.w2"));
  }
  const int dimension = hidden.shape(2);
  return checkpoint_.RmsNorm(
      mx::reshape(mx::slice(hidden, {0, length - 1, 0}, {1, length, dimension}),
                  {1, dimension}),
      config.prefix + (config.prefix == kSlowPrefix ? ".norm" : "_norm"),
      config.norm_eps);
}

std::vector<mx::array>
FishS2ProModel::ResidualCodes(const mx::array &hidden,
                              const mx::array &semantic_code,
                              std::vector<omni_common::KVCache> &caches) const {
  for (omni_common::KVCache &cache : caches) {
    cache.Trim(cache.offset());
  }
  // The slow hidden state fills the first position; its logits are unused.
  Forward(mx::expand_dims(hidden, 1), fast_, caches);
  std::vector<mx::array> codes;
  mx::array code = semantic_code;
  for (int codebook = 1; codebook < codebook_count_; ++codebook) {
    const mx::array fast_hidden = Forward(
        mx::expand_dims(checkpoint_.Embed(code, "model.fast_embeddings"), 1),
        fast_, caches);
    code = mx::astype(
        mx::argmax(checkpoint_.Linear(fast_hidden, "model.fast_output"), -1),
        mx::int32);
    codes.push_back(code);
  }
  return codes;
}

int FishS2ProModel::SampleSemanticToken(const float *candidate_logits,
                                        const std::vector<int> &history,
                                        int step,
                                        const SamplingOptions &sampling) const {
  const int candidate_count = codebook_size_ + 1;
  std::vector<float> logits(candidate_logits,
                            candidate_logits + candidate_count);
  // Each penalty is taken from the unpenalized logit, so a repeated token is
  // penalized once.
  for (const int token : history) {
    const float logit = candidate_logits[token - semantic_begin_id_];
    logits[token - semantic_begin_id_] =
        logit < 0 ? logit * sampling.repetition_penalty
                  : logit / sampling.repetition_penalty;
  }
  bool repeats = false;
  if (history.size() >= kRepeatWindow) {
    std::vector<int> recent(history.end() - kRepeatWindow, history.end());
    std::sort(recent.begin(), recent.end());
    repeats = std::adjacent_find(recent.begin(), recent.end()) != recent.end();
  } else {
  }
  const float temperature = repeats ? kRepeatTemperature : sampling.temperature;
  const float top_p = repeats ? kRepeatTopP : sampling.top_p;

  std::vector<int> order(candidate_count);
  for (int index = 0; index < candidate_count; ++index) {
    order[index] = index;
  }
  std::partial_sort(order.begin(), order.begin() + kSamplerCandidates,
                    order.end(), [&](int left, int right) {
                      return logits[left] > logits[right] ||
                             (logits[left] == logits[right] && left < right);
                    });
  const int kept = sampling.top_k > 0
                       ? std::min(sampling.top_k, kSamplerCandidates)
                       : kSamplerCandidates;
  const float masked = -std::numeric_limits<float>::infinity();
  std::vector<float> top(kSamplerCandidates);
  for (int rank = 0; rank < kSamplerCandidates; ++rank) {
    top[rank] = rank < kept ? logits[order[rank]] : masked;
  }
  std::vector<float> probabilities = top;
  Softmax(probabilities);
  float cumulative = 0.0f;
  for (int rank = 0; rank < kSamplerCandidates; ++rank) {
    cumulative += probabilities[rank];
    if (rank > 0 && cumulative > top_p) {
      top[rank] = masked;
    } else {
    }
  }
  const float divisor = std::max(temperature, kMinTemperature);
  for (float &value : top) {
    value /= divisor;
  }
  Softmax(top);
  // Note (Jiaxin Deng): SGLang's seeded draw (multinomial_with_seed): Gumbel
  // noise from a hash of seed, step and candidate, in float64.
  int choice = 0;
  double best = -std::numeric_limits<double>::infinity();
  for (int rank = 0; rank < kSamplerCandidates; ++rank) {
    const double uniform =
        static_cast<double>(MurmurHash(sampling.seed,
                                       static_cast<uint32_t>(step),
                                       static_cast<uint32_t>(rank))) /
        static_cast<double>(std::numeric_limits<uint32_t>::max());
    const double log_uniform =
        std::clamp(std::log(uniform), std::numeric_limits<double>::lowest(),
                   -std::pow(2.0, -32));
    const double score =
        -std::log(-log_uniform) + std::log(static_cast<double>(top[rank]));
    if (score > best) {
      best = score;
      choice = rank;
    } else {
    }
  }
  const int candidate = order[choice];
  return candidate == codebook_size_ ? im_end_id_
                                     : semantic_begin_id_ + candidate;
}

omni_common::FinishReason FishS2ProModel::Generate(
    const SpeechPrompt &prompt, int max_frames, const SamplingOptions &sampling,
    const std::atomic<bool> &cancel,
    const std::function<void(const mx::array &)> &on_frame) const {
  const int length = static_cast<int>(prompt.ids.size());
  // Note (Jiaxin Deng): as the CUDA engine, the frames stop where the prompt
  // and its audio would outrun the model's positions.
  const int frame_limit =
      std::min(max_frames, std::max(max_positions_ - 1 - length, 1));
  if (length + frame_limit > max_positions_) {
    throw std::invalid_argument("the prompt and its audio exceed the model's " +
                                std::to_string(max_positions_) + " positions");
  } else {
  }
  std::vector<int32_t> rows(static_cast<size_t>(codebook_count_) * length, 0);
  std::vector<mx::array> audio_codes = prompt.audio_codes;
  if (!audio_codes.empty()) {
    const mx::array codes = mx::concatenate(audio_codes, 1);
    mx::eval(codes);
    const int32_t *values = codes.data<int32_t>();
    const int frames = codes.shape(1);
    int frame = 0;
    for (int position = 0; position < length; ++position) {
      if (prompt.is_audio[position]) {
        for (int codebook = 0; codebook < codebook_count_; ++codebook) {
          rows[static_cast<size_t>(codebook) * length + position] =
              values[static_cast<size_t>(codebook) * frames + frame];
        }
        ++frame;
      } else {
      }
    }
  } else {
  }
  std::vector<uint8_t> audio_flags(prompt.is_audio.begin(),
                                   prompt.is_audio.end());
  std::vector<omni_common::KVCache> caches(slow_.layer_count);
  std::vector<omni_common::KVCache> fast_caches(fast_.layer_count);
  mx::array hidden = Forward(
      Embed(mx::array(prompt.ids.begin(), {1, length}, mx::int32),
            mx::array(rows.begin(), {codebook_count_, length}, mx::int32),
            mx::astype(mx::array(audio_flags.begin(), {length}, mx::uint8),
                       mx::bool_)),
      slow_, caches);
  const auto candidates = [&](const mx::array &last_hidden) {
    return mx::reshape(
        mx::astype(checkpoint_.Linear(last_hidden, kCandidateHead),
                   mx::float32),
        {-1});
  };
  mx::array candidate_logits = candidates(hidden);
  std::vector<int> history;
  for (int frame = 0; frame < frame_limit; ++frame) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    mx::eval(candidate_logits);
    const int token = SampleSemanticToken(candidate_logits.data<float>(),
                                          history, frame, sampling);
    if (token == im_end_id_) {
      return omni_common::FinishReason::kStop;
    } else {
    }
    history.push_back(token);
    if (history.size() > kRepetitionHistory) {
      history.erase(history.begin());
    } else {
    }
    std::vector<mx::array> codes = {
        mx::array({token - semantic_begin_id_}, mx::int32)};
    for (const mx::array &code :
         ResidualCodes(hidden, codes.front(), fast_caches)) {
      codes.push_back(code);
    }
    const mx::array frame_codes = mx::concatenate(codes, 0);
    // Note (XXXXRT666): the fast transformer runs while the slow step builds.
    mx::async_eval({frame_codes});
    if (frame + 1 < frame_limit) {
      hidden = Forward(Embed(mx::array({token}, {1, 1}, mx::int32),
                             mx::reshape(frame_codes, {codebook_count_, 1}),
                             mx::array({true})),
                       slow_, caches);
      candidate_logits = candidates(hidden);
      // Note (Minyi Tang): the decoder steps on the GPU while on_frame
      // handles this frame.
      mx::async_eval({frame_codes, candidate_logits});
    } else {
    }
    mx::eval(frame_codes);
    on_frame(frame_codes);
  }
  return omni_common::FinishReason::kLength;
}

} // namespace fish_s2_pro
