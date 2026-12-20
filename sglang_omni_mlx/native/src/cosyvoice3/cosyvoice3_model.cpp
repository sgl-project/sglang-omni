// SPDX-License-Identifier: Apache-2.0
#include "cosyvoice3/cosyvoice3_model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "common/draft_backoff.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/reference_audio.h"
#include "cosyvoice3/cosyvoice3_dspark.h"
#include "cosyvoice3/cosyvoice3_speech_tokenizer.h"

namespace cosyvoice3 {

namespace mx = mlx::core;

mx::array SampleScaledLogits(const mx::array &scaled_logits,
                             const mx::array &random_key) {
  // A large common offset at low temperatures can round away Gumbel noise.
  const mx::array maximum = mx::max(scaled_logits);
  const mx::array offset =
      mx::where(mx::isfinite(maximum), maximum, mx::array(0.0f));
  return mx::astype(mx::random::categorical(mx::subtract(scaled_logits, offset),
                                            -1, random_key),
                    mx::int32);
}

namespace {

const std::string kSpeakerWeightPrefix = "campplus.";

constexpr int kHiddenSize = 896;
constexpr int kIntermediateSize = 4864;
constexpr int kLayerCount = 24;
constexpr int kAttentionHeadCount = 14;
constexpr int kKeyValueHeadCount = 2;
constexpr int kHeadDimension = 64;
constexpr int kTextVocabularySize = 151936;
constexpr int kMaxPositionEmbeddings = kMaxContextTokens;
constexpr int kAttentionQuantizationBits = 8;
constexpr int kMlpQuantizationBits = 4;
constexpr int kQuantizationGroupSize = 64;
constexpr float kRmsNormEpsilon = 1e-6f;
constexpr float kRopeTheta = 1000000.0f;
constexpr int kMaxSilentRun = 5;
// The longest reference the speech tokenizer takes, as on CUDA.
constexpr double kMaxReferenceSeconds = 30.0;
// The shortest reference the prompt mel's reflect padding takes, with margin.
constexpr double kMinReferenceSeconds = 0.5;
// Speech tokens of silence and breath.
const std::unordered_set<int> kSilentTokens = {1,   2,    28,   29,   55,  248,
                                               494, 2241, 2242, 2322, 2323};
const std::string kPromptPrefix = "You are a helpful assistant.<|endofprompt|>";
const std::string kInstructPrefix = "You are a helpful assistant. ";
const std::string kEndOfPrompt = "<|endofprompt|>";
constexpr int kFirstSpecialTokenId = 151646;
// The special tokens the CUDA server adds to the tokenizer, in id order from
// kFirstSpecialTokenId.
constexpr const char *kSpecialTokens[] = {
    "<|endofprompt|>",
    "[breath]",
    "<strong>",
    "</strong>",
    "[noise]",
    "[laughter]",
    "[cough]",
    "[clucking]",
    "[accent]",
    "[quick_breath]",
    "<laughter>",
    "</laughter>",
    "[hissing]",
    "[sigh]",
    "[vocalized-noise]",
    "[lipsmack]",
    "[mn]",
    "<|endofsystem|>",
    "[AA]",
    "[AA0]",
    "[AA1]",
    "[AA2]",
    "[AE]",
    "[AE0]",
    "[AE1]",
    "[AE2]",
    "[AH]",
    "[AH0]",
    "[AH1]",
    "[AH2]",
    "[AO]",
    "[AO0]",
    "[AO1]",
    "[AO2]",
    "[AW]",
    "[AW0]",
    "[AW1]",
    "[AW2]",
    "[AY]",
    "[AY0]",
    "[AY1]",
    "[AY2]",
    "[B]",
    "[CH]",
    "[D]",
    "[DH]",
    "[EH]",
    "[EH0]",
    "[EH1]",
    "[EH2]",
    "[ER]",
    "[ER0]",
    "[ER1]",
    "[ER2]",
    "[EY]",
    "[EY0]",
    "[EY1]",
    "[EY2]",
    "[F]",
    "[G]",
    "[HH]",
    "[IH]",
    "[IH0]",
    "[IH1]",
    "[IH2]",
    "[IY]",
    "[IY0]",
    "[IY1]",
    "[IY2]",
    "[JH]",
    "[K]",
    "[L]",
    "[M]",
    "[N]",
    "[NG]",
    "[OW]",
    "[OW0]",
    "[OW1]",
    "[OW2]",
    "[OY]",
    "[OY0]",
    "[OY1]",
    "[OY2]",
    "[P]",
    "[R]",
    "[S]",
    "[SH]",
    "[T]",
    "[TH]",
    "[UH]",
    "[UH0]",
    "[UH1]",
    "[UH2]",
    "[UW]",
    "[UW0]",
    "[UW1]",
    "[UW2]",
    "[V]",
    "[W]",
    "[Y]",
    "[Z]",
    "[ZH]",
    "[a]",
    "[ai]",
    "[an]",
    "[ang]",
    "[ao]",
    "[b]",
    "[c]",
    "[ch]",
    "[d]",
    "[e]",
    "[ei]",
    "[en]",
    "[eng]",
    "[f]",
    "[g]",
    "[h]",
    "[i]",
    "[ian]",
    "[in]",
    "[ing]",
    "[iu]",
    "[ià]",
    "[iàn]",
    "[iàng]",
    "[iào]",
    "[iá]",
    "[ián]",
    "[iáng]",
    "[iáo]",
    "[iè]",
    "[ié]",
    "[iòng]",
    "[ióng]",
    "[iù]",
    "[iú]",
    "[iā]",
    "[iān]",
    "[iāng]",
    "[iāo]",
    "[iē]",
    "[iě]",
    "[iōng]",
    "[iū]",
    "[iǎ]",
    "[iǎn]",
    "[iǎng]",
    "[iǎo]",
    "[iǒng]",
    "[iǔ]",
    "[j]",
    "[k]",
    "[l]",
    "[m]",
    "[n]",
    "[o]",
    "[ong]",
    "[ou]",
    "[p]",
    "[q]",
    "[r]",
    "[s]",
    "[sh]",
    "[t]",
    "[u]",
    "[uang]",
    "[ue]",
    "[un]",
    "[uo]",
    "[uà]",
    "[uài]",
    "[uàn]",
    "[uàng]",
    "[uá]",
    "[uái]",
    "[uán]",
    "[uáng]",
    "[uè]",
    "[ué]",
    "[uì]",
    "[uí]",
    "[uò]",
    "[uó]",
    "[uā]",
    "[uāi]",
    "[uān]",
    "[uāng]",
    "[uē]",
    "[uě]",
    "[uī]",
    "[uō]",
    "[uǎ]",
    "[uǎi]",
    "[uǎn]",
    "[uǎng]",
    "[uǐ]",
    "[uǒ]",
    "[vè]",
    "[w]",
    "[x]",
    "[y]",
    "[z]",
    "[zh]",
    "[à]",
    "[ài]",
    "[àn]",
    "[àng]",
    "[ào]",
    "[á]",
    "[ái]",
    "[án]",
    "[áng]",
    "[áo]",
    "[è]",
    "[èi]",
    "[èn]",
    "[èng]",
    "[èr]",
    "[é]",
    "[éi]",
    "[én]",
    "[éng]",
    "[ér]",
    "[ì]",
    "[ìn]",
    "[ìng]",
    "[í]",
    "[ín]",
    "[íng]",
    "[ò]",
    "[òng]",
    "[òu]",
    "[ó]",
    "[óng]",
    "[óu]",
    "[ù]",
    "[ùn]",
    "[ú]",
    "[ún]",
    "[ā]",
    "[āi]",
    "[ān]",
    "[āng]",
    "[āo]",
    "[ē]",
    "[ēi]",
    "[ēn]",
    "[ēng]",
    "[ě]",
    "[ěi]",
    "[ěn]",
    "[ěng]",
    "[ěr]",
    "[ī]",
    "[īn]",
    "[īng]",
    "[ō]",
    "[ōng]",
    "[ōu]",
    "[ū]",
    "[ūn]",
    "[ǎ]",
    "[ǎi]",
    "[ǎn]",
    "[ǎng]",
    "[ǎo]",
    "[ǐ]",
    "[ǐn]",
    "[ǐng]",
    "[ǒ]",
    "[ǒng]",
    "[ǒu]",
    "[ǔ]",
    "[ǔn]",
    "[ǘ]",
    "[ǚ]",
    "[ǜ]",
};

// Note (Jiaxin Deng): lgyStoic's Qwen2 checkpoint mapping and checks; the
// flow, HiFT and speaker encoder weights keep their stored names.
omni_common::Checkpoint
LoadCheckpoint(const std::filesystem::path &model_directory) {
  auto config = omni_common::ReadJson(model_directory / "config.json");
  const auto architecture = config.value("llm", nlohmann::json::object());
  const nlohmann::json expected = {
      {"hidden_size", kHiddenSize},
      {"intermediate_size", kIntermediateSize},
      {"num_hidden_layers", kLayerCount},
      {"num_attention_heads", kAttentionHeadCount},
      {"num_key_value_heads", kKeyValueHeadCount},
      {"head_dim", kHeadDimension},
      {"vocab_size", kTextVocabularySize},
      {"max_position_embeddings", kMaxPositionEmbeddings},
      {"rms_norm_eps", kRmsNormEpsilon},
      {"rope_theta", kRopeTheta}};
  if (!architecture.is_object()) {
    throw std::invalid_argument("CosyVoice3 config.llm must be an object");
  } else {
  }
  // Note (Jiaxin Deng): the MLX checkpoint's config.llm names only these
  // sizes, so they are required; the decoder's other settings are the 0.5B
  // model's constants, checked when given, and its tensor shapes below.
  const nlohmann::json required = {{"llm_input_size", kHiddenSize},
                                   {"llm_output_size", kHiddenSize},
                                   {"speech_token_size", kSpeechTokenSize},
                                   {"extended_vocab_size", 200}};
  for (const auto &[name, value] : required.items()) {
    if (!architecture.contains(name) || architecture.at(name) != value) {
      throw std::invalid_argument("CosyVoice3 config.llm." + name +
                                  " must be " + value.dump());
    } else {
    }
  }
  for (const auto &[name, value] : expected.items()) {
    if (architecture.contains(name) &&
        (!architecture.at(name).is_number() ||
         architecture.at(name).get<float>() != value.get<float>())) {
      throw std::invalid_argument("unsupported CosyVoice3 llm." + name);
    } else {
    }
  }
  if (config.contains("quantization") && !config.at("quantization").is_null()) {
    throw std::invalid_argument(
        "CosyVoice3 serves the float16 checkpoint, not a quantized one");
  } else {
    config.erase("quantization");
  }

  omni_common::WeightMap weights;
  for (auto &[name, tensor] : omni_common::LoadSafetensors(model_directory)) {
    std::string mapped_name;
    if (name.starts_with("qwen2.") && !name.ends_with("lm_head.weight")) {
      auto suffix = name.substr(6);
      if (suffix.starts_with("model.")) {
        suffix.erase(0, 6);
      } else {
      }
      mapped_name = "model." + suffix;
    } else if (name == "llm.speech_embedding.weight" ||
               name == "speech_embedding.weight") {
      mapped_name = "speech_embedding.weight";
    } else if (name == "llm.llm_decoder.weight" ||
               name == "llm_decoder.weight") {
      mapped_name = "llm_decoder.weight";
    } else if ((name.starts_with("flow.") &&
                !name.ends_with("rotary_embed.inv_freq")) ||
               name.starts_with("hifigan.") || name.starts_with("campplus.")) {
      mapped_name = name;
    } else {
      continue;
    }
    if (!weights.emplace(mapped_name, tensor).second) {
      throw std::invalid_argument("ambiguous CosyVoice3 tensor: " +
                                  mapped_name);
    } else {
    }
  }

  const auto require_shape = [&](const std::string &name,
                                 const mx::Shape &shape) {
    const auto found = weights.find(name);
    if (found == weights.end()) {
      throw std::invalid_argument("CosyVoice3 checkpoint is missing " + name);
    } else if (found->second.shape() != shape) {
      throw std::invalid_argument("unexpected CosyVoice3 tensor shape: " +
                                  name);
    } else if (found->second.dtype() != mx::float16) {
      throw std::invalid_argument("CosyVoice3 tensor is not float16: " + name);
    } else {
    }
  };
  require_shape("model.embed_tokens.weight",
                {kTextVocabularySize, kHiddenSize});
  require_shape("model.norm.weight", {kHiddenSize});
  require_shape("speech_embedding.weight",
                {kTotalSpeechVocabularySize, kHiddenSize});
  require_shape("llm_decoder.weight",
                {kTotalSpeechVocabularySize, kHiddenSize});
  for (int i = 0; i < kLayerCount; ++i) {
    const auto prefix = "model.layers." + std::to_string(i);
    require_shape(prefix + ".input_layernorm.weight", {kHiddenSize});
    require_shape(prefix + ".post_attention_layernorm.weight", {kHiddenSize});
    const std::vector<std::pair<std::string, mx::Shape>> projections = {
        {"self_attn.q_proj", {kHiddenSize, kHiddenSize}},
        {"self_attn.k_proj",
         {kKeyValueHeadCount * kHeadDimension, kHiddenSize}},
        {"self_attn.v_proj",
         {kKeyValueHeadCount * kHeadDimension, kHiddenSize}},
        {"self_attn.o_proj", {kHiddenSize, kHiddenSize}},
        {"mlp.gate_proj", {kIntermediateSize, kHiddenSize}},
        {"mlp.up_proj", {kIntermediateSize, kHiddenSize}},
        {"mlp.down_proj", {kHiddenSize, kIntermediateSize}}};
    for (const auto &[suffix, shape] : projections) {
      const auto projection = prefix + "." + suffix;
      require_shape(projection + ".weight", shape);
      if (suffix == "self_attn.q_proj" || suffix == "self_attn.k_proj" ||
          suffix == "self_attn.v_proj") {
        require_shape(projection + ".bias", {shape[0]});
      } else if (weights.contains(projection + ".bias")) {
        throw std::invalid_argument("unexpected CosyVoice3 projection bias: " +
                                    projection);
      } else {
      }
    }
  }
  require_shape("flow.input_embedding.weight",
                {kSpeechTokenSize, kMelBinCount});
  require_shape("flow.spk_embed_affine_layer.weight",
                {kMelBinCount, kSpeakerEmbeddingSize});
  require_shape("hifigan.conv_pre.conv.weight", {512, 5, kMelBinCount});
  // Note (XXXXRT666): the LLM's layers are quantized at load, attention to 8
  // bits and the MLPs to 4; the speech keeps its words, and a token reads a
  // third of the bytes.
  return omni_common::QuantizedCheckpoint(
      std::move(weights), config, kQuantizationGroupSize,
      [](const std::string &name) {
        if (!name.starts_with("model.layers.")) {
          return 0;
        } else if (name.find(".self_attn.") != std::string::npos) {
          return kAttentionQuantizationBits;
        } else {
          return kMlpQuantizationBits;
        }
      });
}

mx::array TokenIds(const std::vector<int> &token_ids, int vocabulary_size) {
  for (const int token_id : token_ids) {
    if (token_id < 0 || token_id >= vocabulary_size) {
      throw std::invalid_argument("CosyVoice3 token id out of range: " +
                                  std::to_string(token_id));
    } else {
    }
  }
  return mx::array(token_ids.data(), {1, static_cast<int>(token_ids.size())},
                   mx::int32);
}

// Throws unless directory holds the S3 speech tokenizer v3's config and
// weights.
void CheckSpeechTokenizer(const std::filesystem::path &directory) {
  const nlohmann::json config =
      omni_common::ReadJson(directory / "config.json");
  if (config.value("model_type", std::string()) != "s3_tokenizer_v3" ||
      config.value("n_audio_layer", 0) != 12 ||
      config.value("n_audio_state", 0) != 1280 ||
      config.value("n_mels", 0) != 128 ||
      config.value("n_codebook_size", 0) != kSpeechTokenSize) {
    throw std::invalid_argument(
        "speech_tokenizer/ must hold the S3 speech tokenizer v3");
  } else {
  }
  // Reads the files' headers only; EncodeReference loads the weights.
  omni_common::LoadSafetensors(directory);
}

// The checkpoint's campplus.* weights, as CamPlusEncoder names them.
omni_common::WeightMap
SpeakerWeights(const omni_common::Checkpoint &checkpoint) {
  omni_common::WeightMap weights;
  // Note (Jiaxin Deng): the checkpoint stores the encoder in float16 and in
  // MLX layout; it runs in float32, as the reference does.
  const auto copy_weight = [&](const std::string &name) {
    weights.insert_or_assign(
        name, mx::astype(checkpoint.Weight(kSpeakerWeightPrefix + name),
                         mx::float32));
  };
  const auto copy_batch_norm = [&](const std::string &prefix, bool affine) {
    copy_weight(prefix + ".running_mean");
    copy_weight(prefix + ".running_var");
    if (affine) {
      copy_weight(prefix + ".weight");
      copy_weight(prefix + ".bias");
    } else {
    }
  };
  copy_weight("head.conv1.weight");
  copy_batch_norm("head.bn1", true);
  for (const std::string layer : {"head.layer1", "head.layer2"}) {
    for (const std::string block : {".0", ".1"}) {
      copy_weight(layer + block + ".conv1.weight");
      copy_batch_norm(layer + block + ".bn1", true);
      copy_weight(layer + block + ".conv2.weight");
      copy_batch_norm(layer + block + ".bn2", true);
    }
    copy_weight(layer + ".0.shortcut.0.weight");
    copy_batch_norm(layer + ".0.shortcut.1", true);
  }
  copy_weight("head.conv2.weight");
  copy_batch_norm("head.bn2", true);
  copy_weight("tdnn.linear.weight");
  copy_batch_norm("tdnn.nonlinear.0", true);
  for (int block = 0; block < 3; ++block) {
    for (int layer = 0; layer < omni_common::kCamPlusBlockLayerCounts[block];
         ++layer) {
      const std::string prefix = omni_common::CamPlusLayerPrefix(block, layer);
      copy_batch_norm(prefix + ".nonlinear1.0", true);
      copy_weight(prefix + ".linear1.weight");
      copy_batch_norm(prefix + ".nonlinear2.0", true);
      copy_weight(prefix + ".cam_layer.linear_local.weight");
      copy_weight(prefix + ".cam_layer.linear1.weight");
      copy_weight(prefix + ".cam_layer.linear1.bias");
      copy_weight(prefix + ".cam_layer.linear2.weight");
      copy_weight(prefix + ".cam_layer.linear2.bias");
    }
    const std::string transit = "transits." + std::to_string(block);
    copy_batch_norm(transit + ".nonlinear.0", true);
    copy_weight(transit + ".linear.weight");
  }
  copy_batch_norm("out_nonlinear.0", true);
  copy_weight("dense.linear.weight");
  copy_batch_norm("dense.nonlinear.0", false);
  return weights;
}

} // namespace

CosyVoice3Model::CosyVoice3Model(const std::filesystem::path &model_directory,
                                 const omni_common::DraftOptions &draft)
    : checkpoint_(LoadCheckpoint(model_directory)),
      decoder_(checkpoint_, "model",
               {kLayerCount, kAttentionHeadCount, kKeyValueHeadCount,
                kHeadDimension, kRmsNormEpsilon, kRopeTheta, false, false,
                kHiddenSize}),
      tokenizer_(std::make_unique<omni_common::Tokenizer>(model_directory)),
      flow_(checkpoint_), hift_(checkpoint_),
      speaker_encoder_(SpeakerWeights(checkpoint_)),
      speech_tokenizer_directory_(model_directory / "speech_tokenizer"),
      draft_(draft.directory.empty() ? nullptr
                                     : std::make_unique<CosyVoice3DSparkDraft>(
                                           draft, decoder_.config())) {
  CheckSpeechTokenizer(speech_tokenizer_directory_);
}

CosyVoice3Model::~CosyVoice3Model() = default;

std::vector<int> CosyVoice3Model::Encode(const std::string &text) const {
  // Note (Jiaxin Deng): as Hugging Face splits added tokens out first,
  // leftmost and then longest, and encodes the text between them.
  std::vector<int> ids;
  size_t ordinary_start = 0;
  size_t position = 0;
  while (position < text.size()) {
    int match = -1;
    size_t match_size = 0;
    for (size_t i = 0; i < std::size(kSpecialTokens); ++i) {
      const std::string_view token = kSpecialTokens[i];
      if (token.size() > match_size &&
          text.compare(position, token.size(), token) == 0) {
        match = static_cast<int>(i);
        match_size = token.size();
      } else {
      }
    }
    if (match >= 0) {
      const std::vector<int> ordinary = tokenizer_->Encode(
          text.substr(ordinary_start, position - ordinary_start));
      ids.insert(ids.end(), ordinary.begin(), ordinary.end());
      ids.push_back(kFirstSpecialTokenId + match);
      position += match_size;
      ordinary_start = position;
    } else {
      ++position;
    }
  }
  const std::vector<int> ordinary =
      tokenizer_->Encode(text.substr(ordinary_start));
  ids.insert(ids.end(), ordinary.begin(), ordinary.end());
  return ids;
}

std::pair<std::vector<int>, std::vector<int>>
CosyVoice3Model::EncodeText(const SpeechText &text) const {
  // Note (Jiaxin Deng): the CUDA server's prompt text: instructions, else
  // the reference transcript, each kept as given when it already ends its
  // prompt.
  std::string prompt = kPromptPrefix;
  if (text.instructions.has_value()) {
    prompt = text.instructions->find(kEndOfPrompt) != std::string::npos
                 ? *text.instructions
                 : kInstructPrefix + *text.instructions + kEndOfPrompt;
  } else if (text.reference_text.has_value()) {
    prompt = text.reference_text->find(kEndOfPrompt) != std::string::npos
                 ? *text.reference_text
                 : kPromptPrefix + *text.reference_text;
  } else {
  }
  return {Encode(prompt), Encode(text.text)};
}

Reference CosyVoice3Model::EncodeReference(const ReferenceAudio &audio) const {
  std::vector<int> speech_tokens;
  {
    const omni_common::Checkpoint speech_tokenizer_checkpoint(
        omni_common::LoadSafetensors(speech_tokenizer_directory_),
        nlohmann::json::object());
    const mx::array tokens =
        SpeechTokenizer(speech_tokenizer_checkpoint).Encode(audio.samples_16k);
    mx::eval(tokens);
    const int32_t *token_values = tokens.data<int32_t>();
    speech_tokens.assign(token_values, token_values + tokens.size());
  }
  // Note (Minyi Tang): the freed tokenizer weights would otherwise stay in
  // MLX's buffer cache. The GPU may still hold the last of them when the
  // tokens are ready.
  mx::synchronize();
  mx::clear_cache();
  const mx::array mel = PromptMel(audio.samples_24k);
  // Note (Jiaxin Deng): the flow takes two mel frames per prompt token, so
  // the longer of the two is trimmed, as on CUDA.
  const int flow_token_count = std::min(static_cast<int>(speech_tokens.size()),
                                        mel.shape(1) / kMelFramesPerToken);
  if (flow_token_count == 0) {
    throw std::invalid_argument("reference audio gives no speech tokens");
  } else {
  }
  Reference reference{
      speech_tokens,
      std::vector<int>(speech_tokens.begin(),
                       speech_tokens.begin() + flow_token_count),
      mx::slice(mel, {0, 0, 0},
                {1, kMelFramesPerToken * flow_token_count, kMelBinCount}),
      speaker_encoder_.Embed(audio.samples_16k)};
  mx::async_eval({reference.prompt_mel, reference.speaker_embedding});
  return reference;
}

mx::array CosyVoice3Model::BuildPromptEmbeddings(
    const std::vector<int> &text_token_ids,
    const std::vector<int> &prompt_speech_token_ids) const {
  std::vector<mx::array> pieces = {SpeechEmbeddings({kSosTokenId})};
  if (!text_token_ids.empty()) {
    pieces.push_back(
        decoder_.EmbedTokens(TokenIds(text_token_ids, kTextVocabularySize)));
  } else {
  }
  pieces.push_back(SpeechEmbeddings({kTaskTokenId}));
  if (!prompt_speech_token_ids.empty()) {
    pieces.push_back(
        checkpoint_.Embed(TokenIds(prompt_speech_token_ids, kSpeechTokenSize),
                          "speech_embedding"));
  } else {
  }
  return mx::concatenate(pieces, 1);
}

mx::array CosyVoice3Model::SpeechEmbeddings(
    const std::vector<int> &speech_token_ids) const {
  if (speech_token_ids.empty()) {
    throw std::invalid_argument(
        "CosyVoice3 speech token input must not be empty");
  } else {
    return checkpoint_.Embed(
        TokenIds(speech_token_ids, kTotalSpeechVocabularySize),
        "speech_embedding");
  }
}

mx::array CosyVoice3Model::ForwardEmbeddings(
    const mx::array &embeddings,
    std::vector<omni_common::KVCache> &caches) const {
  if (embeddings.ndim() != 3 || embeddings.shape(0) != 1 ||
      embeddings.shape(1) == 0 || embeddings.shape(2) != kHiddenSize ||
      caches.size() != kLayerCount) {
    throw std::invalid_argument(
        "CosyVoice3 requires [1, tokens, 896] embeddings and 24 caches");
  } else {
  }
  const int offset = caches.front().offset();
  if (embeddings.shape(1) > kMaxPositionEmbeddings - offset) {
    throw std::invalid_argument(
        "CosyVoice3 input exceeds the 32768-token context");
  } else {
  }
  const auto hidden_states = decoder_.Forward(embeddings, caches);
  const int length = hidden_states.shape(1);
  const auto last = checkpoint_.RmsNorm(
      mx::slice(hidden_states, {0, length - 1, 0}, {1, length, kHiddenSize}),
      "model.norm", kRmsNormEpsilon);
  return checkpoint_.Linear(last, "llm_decoder");
}

std::vector<omni_common::KVCache> CosyVoice3Model::NewCaches() const {
  return decoder_.NewCaches();
}

GeneratedSpeech
CosyVoice3Model::Generate(const std::vector<int> &prompt_text_ids,
                          const std::vector<int> &target_text_ids,
                          const std::vector<int> &prompt_speech_tokens,
                          const SamplingOptions &options,
                          const std::atomic<bool> &cancel,
                          const std::function<void(int)> &on_token) const {
  // Note (Jiaxin Deng): the CUDA server's length contract, counted on the
  // target text alone: no stop before 2 tokens per text token, and at most
  // 20 per text token.
  const int target_token_count =
      std::max(static_cast<int>(target_text_ids.size()), 1);
  const int max_tokens = options.max_new_tokens.value_or(
      std::min(kMaxSpeechTokens, 20 * target_token_count));
  const int min_tokens = std::min(2 * target_token_count, max_tokens);
  std::vector<int> text_ids = prompt_text_ids;
  text_ids.insert(text_ids.end(), target_text_ids.begin(),
                  target_text_ids.end());
  return DecodeSpeechTokens(
      decoder_, checkpoint_,
      BuildPromptEmbeddings(text_ids, prompt_speech_tokens), options,
      min_tokens, max_tokens, draft_.get(), cancel, on_token);
}

namespace {

// Seeds the draft's proposals apart from the target's draws.
constexpr uint64_t kDraftSeedSalt = 0x9e3779b97f4a7c15ULL;
// Plain tokens an adaptive draft's probe times, after one untimed step.
constexpr int kPlainProbeTokenCount = 4;

// The language model's hidden states after embeddings [1, tokens, hidden],
// appended to caches; the hidden states entering capture_layers are appended
// to captured.
mx::array ForwardSpeech(const omni_common::Qwen3Decoder &decoder,
                        const mx::array &embeddings,
                        std::vector<omni_common::KVCache> &caches,
                        const std::vector<int> &capture_layers = {},
                        std::vector<mx::array> *captured = nullptr) {
  if (embeddings.shape(1) > kMaxContextTokens - caches.front().offset()) {
    throw std::invalid_argument(
        "CosyVoice3 input exceeds the 32768-token context");
  } else {
  }
  return decoder.Forward(embeddings, caches, capture_layers, captured);
}

// Logits [rows, 6761] of the language model's hidden states [1, rows,
// hidden].
mx::array SpeechLogits(const omni_common::Qwen3Decoder &decoder,
                       const omni_common::Checkpoint &checkpoint,
                       const mx::array &hidden_states) {
  return mx::reshape(
      checkpoint.Linear(checkpoint.RmsNorm(hidden_states, "model.norm",
                                           decoder.config().rms_norm_eps),
                        "llm_decoder"),
      {hidden_states.shape(1), kTotalSpeechVocabularySize});
}

mx::array LastPosition(const mx::array &hidden_states) {
  const int length = hidden_states.shape(1);
  return mx::slice(hidden_states, {0, length - 1, 0},
                   {1, length, hidden_states.shape(2)});
}

// The repetition penalty on the logits of each seen token, as the CUDA
// sampler applies it.
mx::array PenalizeRepetition(const mx::array &logits, const mx::array &seen,
                             const mx::array &penalty) {
  return mx::where(seen,
                   mx::where(mx::greater(logits, mx::array(0.0f)),
                             mx::divide(logits, penalty),
                             mx::multiply(logits, penalty)),
                   logits);
}

// The inputs of the block graphs, as BlockInputs orders them.
enum BlockInput {
  kTargetLogits,
  kProposed,
  kSeen,
  kRecent,
  kRowSuppressed,
  kRepetitionPenalty,
  kTemperature,
  kTopP,
  kTopK,
  kBlockInputCount,
};

// The block graphs' inputs: the sampler's settings are arrays, so that one
// compiled graph serves every request.
std::vector<mx::array>
BlockInputs(const mx::array &target_logits, const mx::array &proposed,
            const mx::array &seen, const mx::array &recent, int committed_count,
            int min_tokens, const SamplingOptions &options) {
  const int row_count = target_logits.shape(0);
  const std::unique_ptr<bool[]> row_suppressed(new bool[row_count]);
  for (int row = 0; row < row_count; ++row) {
    row_suppressed[row] = committed_count + row < min_tokens;
  }
  return {target_logits,
          proposed,
          seen,
          recent,
          mx::array(row_suppressed.get(), {row_count}),
          mx::array(options.repetition_penalty),
          mx::array(options.temperature),
          mx::array(options.top_p),
          mx::array(options.top_k > 0 ? options.top_k
                                      : kTotalSpeechVocabularySize)};
}

// The logits [k + 1, 6761] the sampler draws a draft block's tokens from:
// row j follows the anchor and the proposals before j, which join the seen
// tokens.
mx::array ShapeBlockLogits(const std::vector<mx::array> &inputs) {
  const mx::array &proposed = inputs[kProposed];
  const mx::array vocabulary =
      mx::arange(kTotalSpeechVocabularySize, mx::int32);
  const mx::array logits =
      mx::where(mx::logical_and(
                    mx::expand_dims(inputs[kRowSuppressed], 1),
                    mx::greater_equal(vocabulary, mx::array(kSpeechTokenSize))),
                mx::array(-std::numeric_limits<float>::infinity()),
                mx::astype(inputs[kTargetLogits], mx::float32));
  const mx::array proposal_rows = mx::concatenate(
      {mx::astype(mx::equal(mx::expand_dims(proposed, 1), vocabulary),
                  mx::int32),
       mx::zeros({1, kTotalSpeechVocabularySize}, mx::int32)},
      0);
  return PenalizeRepetition(
      logits,
      mx::logical_or(inputs[kSeen],
                     mx::greater(mx::cumsum(proposal_rows, 0, false,
                                            /*inclusive=*/false),
                                 mx::array(0))),
      inputs[kRepetitionPenalty]);
}

// The distributions [k + 1, 6761] the sampler draws a draft block's tokens
// from: top-k and top-p cut each row's tempered distribution, and a speech
// token in the row's window, the recent tokens moved on by the proposals
// before it, is drawn again from the tempered distribution without it.
mx::array BlockProbabilities(const std::vector<mx::array> &inputs) {
  const mx::array zero = mx::array(0.0f);
  const mx::array scaled =
      mx::divide(ShapeBlockLogits(inputs), inputs[kTemperature]);
  const mx::array order = mx::argsort(mx::negative(scaled), -1);
  const mx::array sorted_probabilities =
      mx::softmax(mx::take_along_axis(scaled, order, -1), -1, true);
  const mx::array keep = mx::logical_and(
      mx::less_equal(mx::subtract(mx::cumsum(sorted_probabilities, -1),
                                  sorted_probabilities),
                     inputs[kTopP]),
      mx::less(mx::arange(kTotalSpeechVocabularySize), inputs[kTopK]));
  const mx::array kept = mx::where(keep, sorted_probabilities, zero);
  const mx::array nucleus =
      mx::put_along_axis(mx::zeros_like(kept), order,
                         mx::divide(kept, mx::sum(kept, -1, true)), -1);

  const mx::array windows =
      mx::take(mx::concatenate({inputs[kRecent], inputs[kProposed]}, 0),
               mx::add(mx::expand_dims(mx::arange(scaled.shape(0)), 1),
                       mx::arange(kRepetitionWindow))); // [rows, W]
  // Note (XXXXRT666): each repeated token's redraw is a softmax with that
  // token masked, as the sampler draws it, not T / (1 - T(x)), which cancels
  // when x holds nearly all the mass. A token repeated within the window
  // counts once.
  const mx::array is_window_token = mx::equal(
      mx::expand_dims(windows, 2),
      mx::arange(kTotalSpeechVocabularySize, mx::int32)); // [rows, W, V]
  const mx::array positions = mx::arange(kRepetitionWindow);
  const mx::array repeated_earlier = mx::any(
      mx::logical_and(
          mx::equal(mx::expand_dims(windows, 2), mx::expand_dims(windows, 1)),
          mx::less(positions, mx::expand_dims(positions, 1))),
      2);
  const mx::array redrawn = mx::logical_and(
      mx::logical_and(mx::greater_equal(windows, mx::array(0)),
                      mx::less(windows, mx::array(kSpeechTokenSize))),
      mx::logical_not(repeated_earlier)); // [rows, W]
  const mx::array redrawn_mass =
      mx::where(redrawn,
                mx::take_along_axis(
                    nucleus, mx::where(redrawn, windows, mx::array(0)), -1),
                zero);
  const mx::array redraws =
      mx::softmax(mx::where(is_window_token,
                            mx::array(-std::numeric_limits<float>::infinity()),
                            mx::expand_dims(scaled, 1)),
                  -1, true); // [rows, W, V]
  const mx::array in_window =
      mx::any(mx::logical_and(mx::expand_dims(redrawn, 2), is_window_token), 1);
  return mx::add(
      mx::where(in_window, zero, nucleus),
      mx::sum(mx::where(mx::expand_dims(redrawn, 2),
                        mx::multiply(mx::expand_dims(redrawn_mass, 2), redraws),
                        zero),
              1));
}

// {accepted [k], tokens [k + 1]} of speculative rejection sampling.
std::vector<mx::array> Reject(const mx::array &target_probabilities,
                              const mx::array &draft_probabilities,
                              const mx::array &proposed,
                              const mx::array &random_key) {
  const int proposal_count = proposed.shape(0);
  const int vocabulary_size = target_probabilities.shape(1);
  const auto [accept_key, token_key] = mx::random::split(random_key);
  const mx::array proposal_rows = mx::slice(target_probabilities, {0, 0},
                                            {proposal_count, vocabulary_size});
  const mx::array proposed_column = mx::expand_dims(proposed, 1);
  const mx::array accepted = mx::less(
      mx::multiply(
          mx::random::uniform({proposal_count}, mx::float32, accept_key),
          mx::reshape(
              mx::take_along_axis(draft_probabilities, proposed_column, -1),
              {proposal_count})),
      mx::reshape(mx::take_along_axis(proposal_rows, proposed_column, -1),
                  {proposal_count}));
  const mx::array residual = mx::maximum(
      mx::subtract(proposal_rows, draft_probabilities), mx::array(0.0f));
  // A row the draft matches exactly accepts every proposal; its replacement
  // is never used.
  const mx::array replacement =
      mx::where(mx::greater(mx::sum(residual, -1, true), mx::array(0.0f)),
                residual, proposal_rows);
  const mx::array weights = mx::concatenate(
      {replacement, mx::slice(target_probabilities, {proposal_count, 0},
                              {proposal_count + 1, vocabulary_size})},
      0);
  return {accepted,
          mx::astype(mx::random::categorical(mx::log(weights), -1, token_key),
                     mx::int32)};
}

std::vector<mx::array>
BlockProbabilitiesGraph(const std::vector<mx::array> &inputs) {
  return {BlockProbabilities(inputs)};
}

std::vector<mx::array> RejectGraph(const std::vector<mx::array> &inputs) {
  return Reject(inputs[0], inputs[1], inputs[2], inputs[3]);
}

// The block inputs, then the draft's logits and a random key.
std::vector<mx::array>
SampledVerifyGraph(const std::vector<mx::array> &inputs) {
  return Reject(
      BlockProbabilities(inputs),
      mx::softmax(mx::divide(mx::astype(inputs[kBlockInputCount], mx::float32),
                             inputs[kTemperature]),
                  -1, true),
      inputs[kProposed], inputs[kBlockInputCount + 1]);
}

std::vector<mx::array> GreedyVerifyGraph(const std::vector<mx::array> &inputs) {
  const mx::array &proposed = inputs[kProposed];
  const mx::array tokens =
      mx::astype(mx::argmax(ShapeBlockLogits(inputs), -1), mx::int32);
  return {mx::equal(proposed, mx::slice(tokens, {0}, {proposed.shape(0)})),
          tokens};
}

// One request's plain decoding: its sampler, drawing on the GPU from its own
// random key, and the loop that queues each token's draw before the token
// before it is read.
class PlainDecoding {
public:
  PlainDecoding(const omni_common::Qwen3Decoder &decoder,
                const omni_common::Checkpoint &checkpoint,
                const SamplingOptions &options, int min_tokens, int max_tokens)
      : decoder_(decoder), checkpoint_(checkpoint), options_(options),
        min_tokens_(min_tokens), max_tokens_(max_tokens),
        // Note (Jiaxin Deng): as SGLang, a temperature this low samples
        // greedily rather than overflow the scaled logits.
        greedy_(options.temperature < kGreedyTemperature || options.top_k == 1),
        vocabulary_(mx::arange(kTotalSpeechVocabularySize, mx::int32)),
        is_control_(
            mx::greater_equal(vocabulary_, mx::array(kSpeechTokenSize))),
        negative_infinity_(mx::array(-std::numeric_limits<float>::infinity())),
        random_key_(mx::random::key(options.seed)) {}

  // A token, int32 [], from logits [1, 6761] after generated_count tokens,
  // which are seen and end in recent [kRepetitionWindow].
  mx::array Draw(const mx::array &logits, int generated_count,
                 const mx::array &seen, const mx::array &recent) {
    mx::array row = mx::astype(mx::reshape(logits, {-1}), mx::float32);
    if (generated_count < min_tokens_) {
      row = mx::where(is_control_, negative_infinity_, row);
    } else {
    }
    if (options_.repetition_penalty != 1.0f) {
      row =
          PenalizeRepetition(row, seen, mx::array(options_.repetition_penalty));
    } else {
    }
    if (greedy_) {
      return mx::astype(mx::argmax(row), mx::int32);
    } else {
    }
    const mx::array scaled = mx::divide(row, mx::array(options_.temperature));
    // Note (Jiaxin Deng): top-k and top-p both cut the sorted probabilities
    // of the whole row, as the CUDA sampler does.
    const mx::array order = mx::argsort(mx::negative(scaled));
    const mx::array sorted = mx::take(scaled, order);
    const mx::array probabilities = mx::softmax(sorted, -1, true);
    mx::array keep =
        mx::less_equal(mx::subtract(mx::cumsum(probabilities), probabilities),
                       mx::array(options_.top_p));
    if (options_.top_k > 0) {
      keep =
          mx::logical_and(keep, mx::less(mx::arange(kTotalSpeechVocabularySize),
                                         mx::array(options_.top_k)));
    } else {
    }
    const mx::array token = mx::astype(
        mx::take(order,
                 SampleScaledLogits(mx::where(keep, sorted, negative_infinity_),
                                    NextKey())),
        mx::int32);
    // Note (yexiaodong): a speech token among the last ten is drawn again
    // from the whole distribution without it, as the reference sampler does
    // to break loops.
    const mx::array is_repeated =
        mx::logical_and(mx::less(token, mx::array(kSpeechTokenSize)),
                        mx::any(mx::equal(recent, token)));
    return mx::where(is_repeated,
                     SampleScaledLogits(mx::where(mx::equal(vocabulary_, token),
                                                  negative_infinity_, scaled),
                                        NextKey()),
                     token);
  }

  // The logits [1, 6761] after token, a single id of any shape, whose keys
  // and values are appended to caches; the hidden states entering
  // capture_layers are appended to captured.
  mx::array Step(const mx::array &token,
                 std::vector<omni_common::KVCache> &caches,
                 const std::vector<int> &capture_layers = {},
                 std::vector<mx::array> *captured = nullptr) const {
    return SpeechLogits(
        decoder_, checkpoint_,
        ForwardSpeech(
            decoder_,
            checkpoint_.Embed(mx::reshape(token, {1, 1}), "speech_embedding"),
            caches, capture_layers, captured));
  }

  // Commits token, drawn after generated_count tokens (seen and recent hold
  // them), and each token after it, until commit returns true or max_tokens
  // tokens are committed. Note (XXXXRT666): each step is queued before the
  // token before it is read, so the GPU runs while the host waits; when
  // commit stops early, the token queued after the last committed one is
  // returned, its step already in caches and captured.
  std::optional<mx::array>
  Continue(mx::array token, int generated_count, mx::array seen,
           mx::array recent, std::vector<omni_common::KVCache> &caches,
           const std::function<bool(int)> &commit,
           const std::atomic<bool> &cancel,
           const std::vector<int> &capture_layers = {},
           std::vector<std::vector<mx::array>> *captured = nullptr) {
    while (true) {
      if (cancel.load()) {
        throw omni_common::GenerationCancelled();
      } else {
      }
      seen = mx::logical_or(seen, mx::equal(vocabulary_, token));
      recent = mx::concatenate({mx::slice(recent, {1}, {kRepetitionWindow}),
                                mx::reshape(token, {1})});
      std::optional<mx::array> next_token;
      if (generated_count + 1 < max_tokens_) {
        next_token = Draw(
            Step(token, caches, capture_layers,
                 captured != nullptr ? &captured->emplace_back() : nullptr),
            generated_count + 1, seen, recent);
        mx::async_eval({token, *next_token});
      } else {
      }
      ++generated_count;
      if (commit(token.item<int>()) || !next_token.has_value()) {
        return next_token;
      } else {
        token = *next_token;
      }
    }
  }

  // A key no other draw of the request uses.
  mx::array NextKey() {
    const auto [carried, drawn] = mx::random::split(random_key_);
    random_key_ = carried;
    return drawn;
  }

private:
  const omni_common::Qwen3Decoder &decoder_;
  const omni_common::Checkpoint &checkpoint_;
  const SamplingOptions &options_;
  int min_tokens_;
  int max_tokens_;
  bool greedy_;
  mx::array vocabulary_;
  mx::array is_control_;
  mx::array negative_infinity_;
  mx::array random_key_;
};

// Decodes after the prompt with the draft: each round the target verifies
// the draft's block in one pass, accepting proposals as its own sampler
// would draw them, and commits the accepted proposals plus a token of its
// own. Under the adaptive policy a probe times plain decoding and, while the
// draft is slower, the rest decodes plainly.
omni_common::DraftStatistics
DecodeWithDraft(const CosyVoice3DSparkDraft &draft, PlainDecoding &plain,
                const omni_common::Qwen3Decoder &decoder,
                const omni_common::Checkpoint &checkpoint,
                const mx::array &prompt_embeddings,
                const SamplingOptions &options, int min_tokens, int max_tokens,
                std::vector<omni_common::KVCache> &caches,
                const std::function<bool(int)> &commit_token,
                const std::atomic<bool> &cancel) {
  const int prompt_length = prompt_embeddings.shape(1);
  std::vector<omni_common::KVCache> draft_caches = draft.NewCaches();
  // The committed tokens as the sampler shapes the logits after them.
  std::vector<uint8_t> seen(kTotalSpeechVocabularySize, 0);
  std::vector<int> recent(kRepetitionWindow, -1);
  int committed_count = 0;
  bool finished = false;
  const auto commit = [&](int token_id) {
    ++committed_count;
    seen[token_id] = 1;
    std::rotate(recent.begin(), recent.begin() + 1, recent.end());
    recent.back() = token_id;
    finished = commit_token(token_id);
    return finished;
  };
  const auto seen_array = [&]() {
    return mx::astype(
        mx::array(seen.data(), {kTotalSpeechVocabularySize}, mx::uint8),
        mx::bool_);
  };
  const auto recent_array = [&]() {
    return mx::array(recent.data(), {kRepetitionWindow}, mx::int32);
  };
  const auto check_alignment = [&]() {
    omni_common::CheckDraftAlignment(caches, draft_caches,
                                     prompt_length + committed_count - 1);
  };

  std::vector<mx::array> aux_hidden_states;
  const mx::array prompt_hidden =
      ForwardSpeech(decoder, prompt_embeddings, caches, draft.aux_layers(),
                    &aux_hidden_states);
  draft.AppendContext(aux_hidden_states, prompt_length, draft_caches);
  const mx::array first_token =
      plain.Draw(SpeechLogits(decoder, checkpoint, LastPosition(prompt_hidden)),
                 0, seen_array(), recent_array());
  std::vector<mx::array> evaluated = {first_token};
  for (const omni_common::KVCache &cache : draft_caches) {
    const auto arrays = cache.Arrays();
    evaluated.insert(evaluated.end(), arrays.begin(), arrays.end());
  }
  mx::eval(evaluated);
  int anchor_id = first_token.item<int>();
  omni_common::DraftStatistics statistics;
  if (commit(anchor_id)) {
    return statistics;
  } else {
  }
  check_alignment();

  mx::array draft_random_key = mx::random::key(options.seed ^ kDraftSeedSalt);
  omni_common::DraftBackoff backoff(draft.plain_seconds_per_token());
  while (!finished) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    const auto round_started = std::chrono::steady_clock::now();
    // note (wilsonzheng0327): the block is cut to the tokens the budget and
    // the context still allow, so the caches never hold a position plain
    // decoding would not have reached, and a request runs out of context
    // where plain decoding would.
    const int context_room = kMaxContextTokens - caches.front().offset();
    const int proposal_count = std::max(
        0, std::min({draft.block_size() - 1, max_tokens - committed_count - 1,
                     context_room - 1}));
    const mx::array seen_mask = seen_array();
    const mx::array recent_ids = recent_array();
    mx::array verify_ids = mx::array(&anchor_id, {1}, mx::int32);
    std::optional<std::pair<mx::array, mx::array>> proposal;
    if (proposal_count > 0) {
      proposal = draft.ProposeBlock(anchor_id, proposal_count, seen_mask,
                                    committed_count, options, min_tokens,
                                    draft_random_key, draft_caches);
      // The draft runs while the target's verify pass is built.
      mx::async_eval(proposal->first);
      verify_ids = mx::concatenate({verify_ids, proposal->first}, 0);
    } else {
    }
    aux_hidden_states.clear();
    const mx::array target_logits = SpeechLogits(
        decoder, checkpoint,
        ForwardSpeech(
            decoder,
            checkpoint.Embed(mx::reshape(verify_ids, {1, proposal_count + 1}),
                             "speech_embedding"),
            caches, draft.aux_layers(), &aux_hidden_states));
    int accepted_count = 0;
    if (proposal_count > 0) {
      // Note (XXXXRT666): the target's distributions and the rejection
      // sampling run on the GPU after its pass; only the proposals, which
      // are accepted, and the replacements come back.
      const BlockVerification verified = VerifyDraftBlock(
          target_logits, proposal->second, proposal->first, seen_mask,
          recent_ids, committed_count, min_tokens, options, plain.NextKey());
      mx::eval({proposal->first, verified.accepted, verified.tokens});
      const int32_t *proposed = proposal->first.data<int32_t>();
      const bool *accepted = verified.accepted.data<bool>();
      while (!finished && accepted_count < proposal_count &&
             accepted[accepted_count]) {
        commit(proposed[accepted_count]);
        ++accepted_count;
      }
      if (!finished) {
        anchor_id = verified.tokens.data<int32_t>()[accepted_count];
        commit(anchor_id);
      } else {
      }
      ++statistics.verify_round_count;
      statistics.proposed_token_count += proposal_count;
      statistics.accepted_token_count += accepted_count;
    } else {
      // The budget's last token follows the anchor alone.
      anchor_id =
          plain.Draw(target_logits, committed_count, seen_mask, recent_ids)
              .item<int>();
      commit(anchor_id);
    }
    if (finished) {
      break;
    } else {
    }
    // note (wilsonzheng0327): the caches keep the anchor and the accepted
    // proposals; the committed positions' hidden states become the draft's
    // context.
    for (omni_common::KVCache &cache : caches) {
      cache.Trim(proposal_count - accepted_count);
    }
    draft.AppendContext(aux_hidden_states, accepted_count + 1, draft_caches);
    check_alignment();

    if (draft.policy() == omni_common::DraftPolicy::kFixed ||
        proposal_count == 0) {
      continue;
    } else {
    }
    backoff.RecordRound(accepted_count + 1,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - round_started)
                            .count());
    if (!backoff.ShouldMeasurePlain() ||
        max_tokens - committed_count <= kPlainProbeTokenCount + 1) {
      continue;
    } else {
    }
    // note (ZaneZhang-67): measure completed work with the same queued
    // lookahead as ordinary decoding, not the host's lazy graph construction.
    std::vector<std::vector<mx::array>> probe_hidden_states;
    const mx::array probe_token = plain.Draw(
        plain.Step(mx::array(anchor_id, mx::int32), caches, draft.aux_layers(),
                   &probe_hidden_states.emplace_back()),
        committed_count, seen_array(), recent_array());
    mx::eval(probe_token);
    int measured_count = 0;
    const auto probe_started = std::chrono::steady_clock::now();
    const std::optional<mx::array> next_token = plain.Continue(
        probe_token, committed_count, seen_array(), recent_array(), caches,
        [&](int token_id) {
          ++measured_count;
          return commit(token_id) || measured_count == kPlainProbeTokenCount;
        },
        cancel, draft.aux_layers(), &probe_hidden_states);
    if (finished) {
      break;
    } else {
    }
    mx::eval(*next_token);
    const double plain_seconds_per_token =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      probe_started)
            .count() /
        measured_count;
    draft.RememberPlainSpeed(plain_seconds_per_token);
    if (backoff.ObservePlain(plain_seconds_per_token)) {
      std::cerr << "CosyVoice3 DSpark backoff after "
                << statistics.verify_round_count << " rounds: plain "
                << plain_seconds_per_token * 1000.0
                << " ms/token; continuing with target KV cache\n";
      probe_hidden_states.clear();
      draft_caches.clear();
      plain.Continue(*next_token, committed_count, seen_array(), recent_array(),
                     caches, commit, cancel);
      break;
    } else {
      // note (ZaneZhang-67): plain queued the committed anchor's successor;
      // speculation needs that anchor uncached, and must not append its aux.
      for (omni_common::KVCache &cache : caches) {
        cache.Trim(1);
      }
      probe_hidden_states.pop_back();
      for (const auto &captured : probe_hidden_states) {
        draft.AppendContext(captured, 1, draft_caches);
      }
      anchor_id = recent.back();
      check_alignment();
    }
  }
  return statistics;
}

} // namespace

GeneratedSpeech DecodeSpeechTokens(const omni_common::Qwen3Decoder &decoder,
                                   const omni_common::Checkpoint &checkpoint,
                                   const mx::array &prompt_embeddings,
                                   const SamplingOptions &options,
                                   int min_tokens, int max_tokens,
                                   const CosyVoice3DSparkDraft *draft,
                                   const std::atomic<bool> &cancel,
                                   const std::function<void(int)> &on_token) {
  GeneratedSpeech generated;
  generated.finish_reason = omni_common::FinishReason::kLength;
  const auto commit = [&](int token_id) {
    if (token_id >= kSpeechTokenSize) {
      generated.finish_reason = omni_common::FinishReason::kStop;
      return true;
    } else {
      generated.speech_tokens.push_back(token_id);
      on_token(token_id);
      return static_cast<int>(generated.speech_tokens.size()) >= max_tokens;
    }
  };
  if (max_tokens <= 0) {
    return generated;
  } else {
  }
  PlainDecoding plain(decoder, checkpoint, options, min_tokens, max_tokens);
  std::vector<omni_common::KVCache> caches = decoder.NewCaches();
  if (draft != nullptr) {
    generated.draft_statistics = DecodeWithDraft(
        *draft, plain, decoder, checkpoint, prompt_embeddings, options,
        min_tokens, max_tokens, caches, commit, cancel);
    return generated;
  } else {
  }
  const mx::array seen = mx::zeros({kTotalSpeechVocabularySize}, mx::bool_);
  const mx::array recent = mx::full({kRepetitionWindow}, -1, mx::int32);
  plain.Continue(
      plain.Draw(SpeechLogits(decoder, checkpoint,
                              LastPosition(ForwardSpeech(
                                  decoder, prompt_embeddings, caches))),
                 0, seen, recent),
      0, seen, recent, caches, commit, cancel);
  return generated;
}

// Note (XXXXRT666): the verify graphs are compiled once per block size, which
// fuses their elementwise steps; they run on the GPU behind the target's pass.
mx::array BlockTargetProbabilities(const mx::array &target_logits,
                                   const mx::array &proposed,
                                   const mx::array &seen,
                                   const mx::array &recent, int committed_count,
                                   int min_tokens,
                                   const SamplingOptions &options) {
  static const auto compiled = mx::compile(BlockProbabilitiesGraph);
  return compiled(BlockInputs(target_logits, proposed, seen, recent,
                              committed_count, min_tokens, options))[0];
}

BlockVerification RejectionSample(const mx::array &target_probabilities,
                                  const mx::array &draft_probabilities,
                                  const mx::array &proposed,
                                  const mx::array &random_key) {
  static const auto compiled = mx::compile(RejectGraph);
  const std::vector<mx::array> verified = compiled(
      {target_probabilities, draft_probabilities, proposed, random_key});
  return {verified[0], verified[1]};
}

BlockVerification
VerifyDraftBlock(const mx::array &target_logits, const mx::array &draft_logits,
                 const mx::array &proposed, const mx::array &seen,
                 const mx::array &recent, int committed_count, int min_tokens,
                 const SamplingOptions &options, const mx::array &random_key) {
  static const auto greedy = mx::compile(GreedyVerifyGraph);
  static const auto sampled = mx::compile(SampledVerifyGraph);
  std::vector<mx::array> inputs =
      BlockInputs(target_logits, proposed, seen, recent, committed_count,
                  min_tokens, options);
  std::vector<mx::array> verified;
  if (options.temperature < kGreedyTemperature || options.top_k == 1) {
    verified = greedy(inputs);
  } else {
    inputs.push_back(draft_logits);
    inputs.push_back(random_key);
    verified = sampled(inputs);
  }
  return {verified[0], verified[1]};
}

mx::array CosyVoice3Model::Mel(const std::vector<int> &speech_tokens,
                               const std::optional<Reference> &reference,
                               const std::function<void()> &on_step) const {
  if (reference.has_value()) {
    return flow_.Decode(speech_tokens, reference->flow_tokens,
                        reference->prompt_mel, reference->speaker_embedding,
                        on_step);
  } else {
    return flow_.Decode(
        speech_tokens, {}, mx::zeros({1, 0, kMelBinCount}, mx::float16),
        mx::zeros({1, kSpeakerEmbeddingSize}, mx::float32), on_step);
  }
}

mx::array CosyVoice3Model::Samples(const mx::array &mel) const {
  mx::array samples = hift_.Decode(mel);
  mx::eval(samples);
  return samples;
}

mx::array CosyVoice3Model::Vocode(const std::vector<int> &speech_tokens,
                                  const std::optional<Reference> &reference,
                                  const std::function<void()> &on_step) const {
  const mx::array mel = Mel(speech_tokens, reference, on_step);
  mx::async_eval(mel);
  on_step();
  return Samples(mel);
}

ReferenceAudio ReadReferenceAudio(std::string_view wav_bytes) {
  const omni_common::DecodedAudio decoded =
      omni_common::DecodeAnyWav(wav_bytes);
  const double seconds =
      static_cast<double>(decoded.samples.size()) / decoded.sample_rate;
  if (seconds < kMinReferenceSeconds || seconds > kMaxReferenceSeconds) {
    throw std::invalid_argument(
        "reference audio must be between 0.5 and 30 seconds long");
  } else {
  }
  // Note (Jiaxin Deng): each encoder's rate is resampled from the file's, as
  // the CUDA server loads the reference once per rate.
  return {
      omni_common::Resample(decoded.samples, decoded.sample_rate, 16000),
      omni_common::Resample(decoded.samples, decoded.sample_rate, kSampleRate)};
}

std::vector<int> TrimSilentRuns(const std::vector<int> &speech_tokens) {
  std::vector<int> kept;
  int silent_run = 0;
  for (const int token : speech_tokens) {
    silent_run = kSilentTokens.count(token) > 0 ? silent_run + 1 : 0;
    if (silent_run <= kMaxSilentRun) {
      kept.push_back(token);
    } else {
    }
  }
  return kept;
}

} // namespace cosyvoice3
