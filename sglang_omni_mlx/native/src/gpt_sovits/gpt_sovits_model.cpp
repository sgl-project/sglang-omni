// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_model.h"

#include <CommonCrypto/CommonDigest.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <deque>
#include <list>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common/reference_audio.h"
#include "gpt_sovits/gpt_sovits_reference.h"

namespace gpt_sovits {
namespace {

namespace mx = mlx::core;

// Semantic tokens one sentence may generate: 30.7 s when the text is split,
// else a minute.
constexpr int kMaxSentenceTokens = 768;
constexpr int kMaxUnsplitTokens = 1500;
// Sentences whose phones and BERT features are computed at once, the next ones
// when the last of these starts.
constexpr size_t kFrontendSentences = 16;
constexpr int kDefaultSemanticBatch = 8;
constexpr int kHalfPrecisionBits = 16;
constexpr int kDefaultVitsBatch = 8;
constexpr int kDefaultFlowBatch = 2;
// Voices kept prepared, the least recently used dropped first.
constexpr size_t kVoiceCacheSize = 8;

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

std::filesystem::path DefaultTextDataDirectory() {
  char path[PATH_MAX] = "";
  uint32_t size = sizeof(path);
  if (_NSGetExecutablePath(path, &size) != 0) {
    throw std::runtime_error("cannot find the running program's own path");
  } else {
    return std::filesystem::canonical(path).parent_path() /
           "gpt_sovits_text_data";
  }
}

std::string VoiceKey(const std::string &reference_wav,
                     const std::string &reference_text) {
  std::string key(2 * CC_SHA256_DIGEST_LENGTH, '\0');
  auto *digest = reinterpret_cast<unsigned char *>(key.data());
  CC_SHA256(reference_wav.data(), static_cast<CC_LONG>(reference_wav.size()),
            digest);
  CC_SHA256(reference_text.data(), static_cast<CC_LONG>(reference_text.size()),
            digest + CC_SHA256_DIGEST_LENGTH);
  return key;
}

// The samples to drop before speech: all but 50 ms of what comes before the
// first active 10 ms frame.
size_t LeadingSilenceSamples(const std::vector<float> &samples,
                             int sample_rate) {
  constexpr size_t kKeptFrames = 5;
  const size_t frame_samples = static_cast<size_t>(sample_rate) / 100;
  const size_t frame_count = samples.size() / frame_samples;
  if (frame_count <= kKeptFrames) {
    return 0;
  } else {
  }
  std::vector<float> powers(frame_count, 0.0f);
  std::vector<float> peaks(frame_count, 0.0f);
  for (size_t i = 0; i < frame_count; ++i) {
    for (size_t j = i * frame_samples; j < (i + 1) * frame_samples; ++j) {
      powers[i] += samples[j] * samples[j];
      peaks[i] = std::max(peaks[i], std::abs(samples[j]));
    }
    powers[i] /= static_cast<float>(frame_samples);
  }
  // Note (XXXXRT666): the threshold follows the loudest frame but stays at or
  // below -50 dBFS, and a peak a frame's average would hide counts too.
  const float threshold =
      std::min(*std::max_element(powers.begin(), powers.end()) * 1e-3f, 1e-5f);
  size_t first_active = 0;
  while (first_active < frame_count && powers[first_active] <= threshold &&
         peaks[first_active] <= 0.01f) {
    ++first_active;
  }
  return first_active == frame_count || first_active <= kKeptFrames
             ? 0
             : (first_active - kKeptFrames) * frame_samples;
}

} // namespace

struct GptSovitsModel::State {
  // A reference recording and its transcript, encoded.
  struct PreparedVoice {
    std::string key;
    SemanticPrompt prompt;
    Voice voice;
  };

  State(const CheckpointPaths &paths, const ModelOptions &options)
      : config(LoadSoVITSConfig(paths)),
        dtype(options.use_half_precision ? mx::float16 : mx::float32),
        frontend(paths.frontend,
                 options.text_data_directory.empty()
                     ? DefaultTextDataDirectory()
                     : options.text_data_directory,
                 paths.g2pw, paths.bert, dtype),
        reference_encoder(paths, config, dtype),
        semantic_model(paths.text_to_semantic, dtype,
                       options.use_half_precision &&
                           options.semantic_bits == kSemanticQuantizedBits),
        decoder(LoadSpeechDecoder(paths, config, dtype)),
        semantic_batch(options.max_semantic_batch > 0
                           ? options.max_semantic_batch
                           : kDefaultSemanticBatch),
        decode_batch(options.max_decode_batch > 0     ? options.max_decode_batch
                     : IsFlowMatching(config.version) ? kDefaultFlowBatch
                                                      : kDefaultVitsBatch) {}

  // The request's voice, prepared or from the cache; valid until the next
  // call.
  const PreparedVoice &PrepareVoice(const SynthesisRequest &request,
                                    const std::function<void()> &check) {
    std::string key = VoiceKey(request.reference_wav, request.reference_text);
    const auto cached =
        std::find_if(voices.begin(), voices.end(),
                     [&key](const PreparedVoice &v) { return v.key == key; });
    if (cached != voices.end()) {
      voices.splice(voices.begin(), voices, cached);
      return voices.front();
    } else {
    }
    const std::string transcript = PreparePromptText(request.reference_text);
    const ReferenceFeatures features = reference_encoder.Encode(
        omni_common::DecodeAnyWav(request.reference_wav));
    check();
    // Note (XXXXRT666): the transcript is read as Chinese with English spans
    // whatever the request's language, as on CUDA.
    PhoneSequence phones =
        frontend.Process({transcript}, TextLanguage::kChinese).front();
    mx::eval(phones.bert_features);
    Voice voice = decoder->PrepareVoice(features, phones.phone_ids);
    voices.push_front(
        {std::move(key),
         {std::move(phones.phone_ids), std::move(phones.bert_features),
          features.prompt_semantic_ids},
         std::move(voice)});
    if (voices.size() > kVoiceCacheSize) {
      voices.pop_back();
    } else {
    }
    return voices.front();
  }

  const SoVITSConfig config;
  const mx::Dtype dtype;
  const TextFrontend frontend;
  const ReferenceEncoder reference_encoder;
  const SemanticModel semantic_model;
  const std::unique_ptr<const SpeechDecoder> decoder;
  const int semantic_batch;
  const int decode_batch;
  std::list<PreparedVoice> voices;
};

int ParseSemanticBits(const std::string &value) {
  if (value == std::to_string(kSemanticQuantizedBits)) {
    return kSemanticQuantizedBits;
  } else if (value == std::to_string(kHalfPrecisionBits)) {
    return kHalfPrecisionBits;
  } else {
    throw std::invalid_argument("--semantic-bits must be 6 or 16");
  }
}

GptSovitsModel::GptSovitsModel(const std::filesystem::path &model_directory,
                               const ModelOptions &options)
    : state_(std::make_unique<State>(ResolveCheckpoint(model_directory),
                                     options)) {}

GptSovitsModel::~GptSovitsModel() = default;

SoVITSVersion GptSovitsModel::version() const { return state_->config.version; }

int GptSovitsModel::sample_rate() const {
  return state_->config.output_sample_rate;
}

DecodeOptions GptSovitsModel::default_decode_options() const {
  return state_->decoder->default_options();
}

SynthesisResult
GptSovitsModel::Synthesize(const SynthesisRequest &request,
                           const std::function<void(std::vector<float>)> &send,
                           const std::function<void()> &check) const {
  const auto started = std::chrono::steady_clock::now();
  const State &state = *state_;
  SynthesisResult result;
  std::vector<std::string> texts = request.split_sentences
                                       ? SplitSentences(request.text)
                                       : std::vector<std::string>{request.text};
  for (std::string &text : texts) {
    text = PrepareTargetText(text, request.language);
  }
  const State::PreparedVoice &voice = state_->PrepareVoice(request, check);
  result.seconds.voice = SecondsSince(started);
  check();

  const size_t sentence_count = texts.size();
  std::vector<std::optional<SemanticOutput>> outputs(sentence_count);
  std::vector<std::vector<int>> phone_ids(sentence_count);
  std::vector<SpeechRow> ready_rows;
  size_t next_sentence = 0;
  int remaining_tokens = request.max_new_tokens;
  bool has_sent = false;

  const auto decode_ready_rows = [&]() {
    const auto decode_started = std::chrono::steady_clock::now();
    // Note (XXXXRT666): a batch is as slow as its longest row, so a request
    // answered at once decodes rows of like length together.
    std::vector<size_t> order(ready_rows.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (!request.stream) {
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return ready_rows[a].semantic_ids.size() >
               ready_rows[b].semantic_ids.size();
      });
    } else {
    }
    std::vector<std::vector<float>> waveforms(ready_rows.size());
    const auto send_waveform = [&](std::vector<float> samples) {
      if (!has_sent) {
        const size_t silence =
            LeadingSilenceSamples(samples, state.config.output_sample_rate);
        samples.erase(samples.begin(),
                      samples.begin() + static_cast<std::ptrdiff_t>(silence));
        has_sent = true;
        result.seconds.first_audio = SecondsSince(started);
      } else {
      }
      send(std::move(samples));
    };
    const auto batch_size = static_cast<size_t>(state.decode_batch);
    for (size_t start = 0; start < order.size(); start += batch_size) {
      const size_t end = std::min(order.size(), start + batch_size);
      std::vector<SpeechRow> batch;
      for (size_t i = start; i < end; ++i) {
        batch.push_back(std::move(ready_rows[order[i]]));
      }
      const std::vector<mx::array> decoded =
          state.decoder->Decode(batch, voice.voice, request.decode, check);
      for (size_t i = start; i < end; ++i) {
        const mx::array &samples = decoded[i - start];
        waveforms[order[i]].assign(samples.data<float>(),
                                   samples.data<float>() + samples.size());
        if (request.stream) {
          send_waveform(std::move(waveforms[order[i]]));
        } else {
        }
      }
      check();
    }
    if (!request.stream) {
      for (std::vector<float> &waveform : waveforms) {
        send_waveform(std::move(waveform));
      }
    } else {
    }
    ready_rows.clear();
    result.seconds.decode += SecondsSince(decode_started);
  };

  // Note (XXXXRT666): sentences finish in any order, but the request's token
  // limit is spent in the order of the text. Once it is, the rest of the text
  // is left out.
  const auto on_finished = [&](size_t sentence, SemanticOutput output) {
    outputs[sentence] = std::move(output);
    while (next_sentence < sentence_count &&
           outputs[next_sentence].has_value()) {
      SemanticOutput &next = *outputs[next_sentence];
      std::vector<int> semantic_ids = std::move(next.semantic_ids);
      const auto token_count = static_cast<int>(semantic_ids.size());
      const int kept = std::min(token_count, remaining_tokens);
      if (next.finish_reason == omni_common::FinishReason::kLength ||
          kept < token_count) {
        result.finish_reason = omni_common::FinishReason::kLength;
      } else {
      }
      semantic_ids.resize(static_cast<size_t>(kept));
      remaining_tokens -= kept;
      if (kept > 0) {
        ready_rows.push_back({std::move(semantic_ids),
                              std::move(phone_ids[next_sentence]),
                              request.seed + next_sentence});
      } else {
      }
      ++next_sentence;
    }
    if (request.stream &&
        ready_rows.size() >= static_cast<size_t>(state.decode_batch)) {
      decode_ready_rows();
    } else {
    }
    return remaining_tokens > 0;
  };

  std::deque<SemanticRow> read_rows;
  size_t read_count = 0;
  // Reads the next sentences before last into read_rows.
  const auto read_sentences = [&](size_t last) {
    const auto frontend_started = std::chrono::steady_clock::now();
    const size_t first = read_count;
    read_count = std::min(last, first + kFrontendSentences);
    std::vector<PhoneSequence> sentences = state.frontend.Process(
        std::vector<std::string>(
            texts.begin() + static_cast<std::ptrdiff_t>(first),
            texts.begin() + static_cast<std::ptrdiff_t>(read_count)),
        request.language);
    std::vector<mx::array> features;
    for (size_t i = 0; i < sentences.size(); ++i) {
      PhoneSequence &sentence = sentences[i];
      const size_t prompt_length = voice.prompt.phone_ids.size() +
                                   sentence.phone_ids.size() +
                                   voice.prompt.semantic_ids.size();
      const int token_limit = std::min(
          {request.max_new_tokens,
           request.split_sentences ? kMaxSentenceTokens : kMaxUnsplitTokens,
           state.semantic_model.max_positions() -
               static_cast<int>(prompt_length)});
      if (token_limit < 1) {
        throw std::invalid_argument("a sentence of the input is too long");
      } else {
      }
      result.prompt_token_count += prompt_length;
      features.push_back(sentence.bert_features);
      phone_ids[first + i] = sentence.phone_ids;
      read_rows.push_back({std::move(sentence.phone_ids),
                           std::move(sentence.bert_features),
                           request.seed + first + i, token_limit});
    }
    mx::async_eval(features);
    result.seconds.frontend += SecondsSince(frontend_started);
    check();
  };

  // Note (XXXXRT666): a stream speaks its first sentence before it reads the
  // others.
  std::vector<std::pair<size_t, size_t>> groups;
  if (request.stream && sentence_count > 1) {
    groups = {{0, 1}, {1, sentence_count}};
  } else {
    groups = {{0, sentence_count}};
  }
  for (const auto &[first, last] : groups) {
    const auto started_group = std::chrono::steady_clock::now();
    const double other_seconds_before =
        result.seconds.frontend + result.seconds.decode;
    state.semantic_model.Generate(
        voice.prompt,
        [&, last = last]() {
          if (read_rows.empty() && read_count < last) {
            read_sentences(last);
          } else {
          }
          std::optional<SemanticRow> row;
          if (!read_rows.empty()) {
            row = std::move(read_rows.front());
            read_rows.pop_front();
          } else {
          }
          return row;
        },
        request.sampling, state.semantic_batch, check,
        [&, first = first](size_t row, SemanticOutput output) {
          return on_finished(first + row, std::move(output));
        });
    result.seconds.semantic += SecondsSince(started_group) -
                               (result.seconds.frontend +
                                result.seconds.decode - other_seconds_before);
    decode_ready_rows();
    if (remaining_tokens == 0 && next_sentence < sentence_count) {
      result.finish_reason = omni_common::FinishReason::kLength;
      break;
    } else {
    }
  }
  result.completion_token_count = request.max_new_tokens - remaining_tokens;
  return result;
}

} // namespace gpt_sovits
