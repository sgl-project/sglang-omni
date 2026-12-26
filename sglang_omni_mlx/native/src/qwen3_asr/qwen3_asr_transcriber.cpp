// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/qwen3_asr_transcriber.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

#include "common/audio.h"
#include "common/audio_chunks.h"
#include "common/generation.h"
#include "common/kv_cache.h"
#include "common/qwen3_decoder.h"
#include "common/text.h"
#include "common/transcription.h"

namespace qwen3_asr {

using omni_common::DraftStatistics;

using omni_common::KVCache;

using omni_common::CollapseTokenLoop;
using omni_common::FinishReason;
using omni_common::GenerationCancelled;
using omni_common::IsTokenLoop;
using omni_common::IsUnicodeSpace;
using omni_common::TranscriptionResult;

namespace mx = mlx::core;

namespace {

constexpr const char *kAsrTextMarker = "<asr_text>";
constexpr const char *kAudioPad = "<|audio_pad|>";
constexpr int kOutputTokensPerAudioSecond = 10;
constexpr int kMinDefaultOutputTokens = 128;
// The last mel frames, whose STFT windows take the reflected tail, change as
// realtime audio arrives.
constexpr int kReflectedTailFrames = 2;
// Tokens of a Final's prompt head one background job prefills, so that a live
// refresh waits for no more than this long.
constexpr int kFinalPrefillChunkTokens = 256;
constexpr size_t kChunkSearchSamples = 5 * omni_common::kSampleRate;
constexpr size_t kChunkEnergyWindowSamples = omni_common::kSampleRate / 10;
constexpr size_t kMinTailSamples = 5 * omni_common::kSampleRate;

const std::map<std::string, std::string> &LanguageCodeToName() {
  static const std::map<std::string, std::string> table = {
      {"ar", "Arabic"},     {"yue", "Cantonese"}, {"zh", "Chinese"},
      {"cs", "Czech"},      {"da", "Danish"},     {"nl", "Dutch"},
      {"en", "English"},    {"fil", "Filipino"},  {"fi", "Finnish"},
      {"fr", "French"},     {"de", "German"},     {"el", "Greek"},
      {"hi", "Hindi"},      {"hu", "Hungarian"},  {"id", "Indonesian"},
      {"it", "Italian"},    {"ja", "Japanese"},   {"ko", "Korean"},
      {"mk", "Macedonian"}, {"ms", "Malay"},      {"fa", "Persian"},
      {"pl", "Polish"},     {"pt", "Portuguese"}, {"ro", "Romanian"},
      {"ru", "Russian"},    {"es", "Spanish"},    {"sv", "Swedish"},
      {"th", "Thai"},       {"tr", "Turkish"},    {"vi", "Vietnamese"},
  };
  return table;
}

std::string Strip(const std::string &text) {
  const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  size_t begin = 0;
  size_t end = text.size();
  while (begin < end && is_space(text[begin]))
    ++begin;
  while (end > begin && is_space(text[end - 1]))
    --end;
  return text.substr(begin, end - begin);
}

std::optional<size_t> FindSubsequence(const std::vector<int> &values,
                                      const std::vector<int> &pattern) {
  if (pattern.size() > values.size()) {
    return std::nullopt;
  } else {
  }
  for (size_t start = 0; start + pattern.size() <= values.size(); ++start) {
    if (std::equal(pattern.begin(), pattern.end(), values.begin() + start)) {
      return start;
    } else {
    }
  }
  return std::nullopt;
}

// The log-mel features the prompt's audio is encoded from.
mx::array PromptMel(const std::vector<float> &samples, AudioLayout layout) {
  return omni_common::LogMel(samples,
                             layout == AudioLayout::kReference
                                 ? omni_common::FinalStftFrame::kDropped
                                 : omni_common::FinalStftFrame::kKept);
}

// Drops the positions after length from reuse's caches and the draft's.
void TrimTo(RefreshReuse &reuse, int length) {
  for (KVCache &cache : reuse.caches) {
    cache.Trim(cache.offset() - length);
  }
  for (KVCache &cache : reuse.draft_caches) {
    cache.Trim(cache.offset() - length);
  }
}

} // namespace

std::optional<std::string> NormalizeLanguage(const std::string &language) {
  const std::string stripped = Strip(language);
  const std::string normalized = omni_common::AsciiLowercase(stripped);
  if (stripped.empty()) {
    return std::nullopt;
  } else if (normalized == "cn" || normalized.rfind("zh-", 0) == 0 ||
             normalized.rfind("zh_", 0) == 0) {
    return std::string("Chinese");
  } else {
  }
  const auto code = LanguageCodeToName().find(normalized);
  if (code != LanguageCodeToName().end()) {
    return code->second;
  } else {
  }
  for (const auto &[unused_code, name] : LanguageCodeToName()) {
    if (omni_common::AsciiLowercase(name) == normalized) {
      return name;
    } else {
    }
  }
  return stripped;
}

Qwen3ASRTranscriber::Qwen3ASRTranscriber(
    const std::filesystem::path &model_directory,
    const omni_common::DraftOptions &draft)
    : model_(model_directory), tokenizer_(model_directory),
      audio_pad_id_(tokenizer_.AddedTokenId(kAudioPad)),
      end_of_text_id_(tokenizer_.AddedTokenId("<|endoftext|>")),
      im_end_id_(tokenizer_.AddedTokenId("<|im_end|>")),
      asr_text_ids_(tokenizer_.Encode(kAsrTextMarker)) {
  if (!draft.directory.empty()) {
    draft_.emplace(draft, model_.decoder().config());
    draft_bits_ = draft.quantization_bits;
  } else {
  }
}

void Qwen3ASRTranscriber::WarmKernels() const {
  const std::atomic<bool> cancel{false};
  TranscriptionOptions options;
  options.max_new_tokens = 1;
  Transcribe(std::vector<float>(omni_common::kSampleRate), options, cancel);
  // Note (Jiaxin Deng): CUDA picks a quantized matmul's row tile (16, 32 or 64)
  // from the rows of a prefill, and each tile is a separate ~30 s NVRTC
  // compile.
  for (int rows : {12, 24, 48}) {
    std::vector<int> ids(rows, end_of_text_id_);
    std::vector<omni_common::KVCache> caches = model_.NewCaches();
    mx::eval(model_.Decode(
        model_.EmbedTokens(mx::array(ids.data(), {1, rows}, mx::int32)),
        caches));
  }
  // Note (Jiaxin Deng): the draft is quantized on load, often to other bits
  // than the model (0.6B: 4 vs 8): its matmuls and gathers compile apart.
  if (draft_bits_ != 0) {
    const int group = omni_common::kDraftQuantizationGroupSize;
    const std::vector<mx::array> weight = mx::quantize(
        mx::zeros({256, 4 * group}, mx::bfloat16), group, draft_bits_);
    for (int rows : {12, 24, 48}) {
      mx::eval(mx::quantized_matmul(mx::zeros({rows, 4 * group}, mx::bfloat16),
                                    weight[0], weight[1], weight[2], true,
                                    group, draft_bits_));
    }
    const mx::array index = mx::array({0, 1}, mx::uint32);
    for (mx::Dtype dtype : {mx::bfloat16, mx::int64, mx::uint32}) {
      mx::eval(mx::take(mx::zeros({2, 4}, dtype), index, 0));
    }
  }
}

std::vector<int>
Qwen3ASRTranscriber::PromptIds(int audio_token_count,
                               const TranscriptionOptions &options) const {
  std::string prompt = "<|im_start|>system\n" +
                       Strip(options.context.value_or("")) +
                       "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
  for (int i = 0; i < audio_token_count; ++i)
    prompt += kAudioPad;
  prompt += "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
  const std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (language.has_value()) {
    prompt += "language " + *language + kAsrTextMarker;
  } else {
  }
  std::vector<int> ids = tokenizer_.Encode(prompt);
  ids.insert(ids.end(), options.prefix_token_ids.begin(),
             options.prefix_token_ids.end());
  return ids;
}

RetainedText
Qwen3ASRTranscriber::RetainedPrefix(const std::string &text,
                                    int rollback_token_count) const {
  const std::vector<int> token_ids = tokenizer_.Encode(text);
  const size_t keep =
      token_ids.size() > static_cast<size_t>(rollback_token_count)
          ? token_ids.size() - rollback_token_count
          : 0;
  std::vector<int> retained(token_ids.begin(), token_ids.begin() + keep);
  static const std::string replacement = "\xEF\xBF\xBD";
  while (!retained.empty()) {
    const std::string decoded = tokenizer_.Decode(retained, false);
    if (decoded.size() >= replacement.size() &&
        decoded.compare(decoded.size() - replacement.size(), replacement.size(),
                        replacement) == 0) {
      retained.pop_back();
    } else {
      return {retained, decoded,
              std::vector<int>(token_ids.begin() + retained.size(),
                               token_ids.end())};
    }
  }
  return {{}, "", token_ids};
}

std::vector<int>
Qwen3ASRTranscriber::AutoLanguageGuesses(const std::string &language,
                                         const std::string &text) const {
  const auto normalized = NormalizeLanguage(language);
  if (!normalized.has_value() || text.empty()) {
    return {};
  }
  return RetainedPrefix("language " + *normalized + kAsrTextMarker + text, 0)
      .prefix_ids;
}

int Qwen3ASRTranscriber::MaxNewTokens(size_t sample_count,
                                      const TranscriptionOptions &options) {
  // Note (Jiaxin Deng): an unset or zero budget means the default.
  return options.max_new_tokens.value_or(0) != 0
             ? *options.max_new_tokens
             : std::max(kMinDefaultOutputTokens,
                        static_cast<int>(
                            std::ceil(static_cast<double>(sample_count) /
                                      omni_common::kSampleRate *
                                      kOutputTokensPerAudioSecond)));
}

Qwen3ASRTranscriber::Prompt
Qwen3ASRTranscriber::BuildPrompt(const std::vector<float> &samples,
                                 const TranscriptionOptions &options) const {
  const mx::array mel = PromptMel(samples, options.layout);
  const int audio_token_count = TokenCount(mel.shape(-1), options.layout);
  const std::vector<int> prompt_ids = PromptIds(audio_token_count, options);
  const mx::array audio_features = model_.EncodeAudio(mel, options.layout);
  const mx::array input_ids(
      prompt_ids.data(), {1, static_cast<int>(prompt_ids.size())}, mx::int32);
  mx::array embeddings = model_.EmbedTokens(input_ids);
  const int audio_start = static_cast<int>(
      std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
      prompt_ids.begin());
  // Note (Jiaxin Deng): the Swift layout can reserve more placeholders than
  // encoder rows; those keep the audio_pad embedding, surplus rows are dropped.
  const int filled = std::min(audio_token_count, audio_features.shape(0));
  const int hidden = embeddings.shape(2);
  embeddings = mx::slice_update(
      embeddings,
      mx::expand_dims(mx::astype(mx::slice(audio_features, {0, 0},
                                           {filled, audio_features.shape(1)}),
                                 embeddings.dtype()),
                      0),
      mx::Shape{0, audio_start, 0}, mx::Shape{1, audio_start + filled, hidden});
  return {embeddings, MaxNewTokens(samples.size(), options)};
}

Qwen3ASRTranscriber::RefreshPrompt Qwen3ASRTranscriber::BuildRefreshPrompt(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    bool uses_draft, RefreshReuse &held) const {
  const mx::array mel = PromptMel(samples, options.layout);
  const int mel_bins = mel.shape(0);
  const int frame_count = mel.shape(-1);
  const int audio_token_count = TokenCount(frame_count, options.layout);
  const std::vector<int> prompt_ids = PromptIds(audio_token_count, options);
  const int audio_start = static_cast<int>(
      std::find(prompt_ids.begin(), prompt_ids.end(), audio_pad_id_) -
      prompt_ids.begin());
  const std::vector<int> head_ids(prompt_ids.begin(),
                                  prompt_ids.begin() + audio_start);
  int held_frames = held.mel.has_value() ? held.mel->shape(1) : 0;
  int held_rows = held.audio_rows.has_value() ? held.audio_rows->shape(0) : 0;
  // A piece of a recording can end inside the windows held: the whole ones
  // before its end are kept.
  const int window_frame_count = model_.WindowFrameCount();
  const int complete_frames = std::max(0, frame_count - kReflectedTailFrames) /
                              window_frame_count * window_frame_count;
  if (held_frames > complete_frames && complete_frames > 0) {
    const int complete_held_rows = TokenCount(complete_frames, options.layout);
    held.mel = mx::slice(*held.mel, {0, 0}, {mel_bins, complete_frames});
    held.audio_rows =
        mx::slice(*held.audio_rows, {0, 0},
                  {complete_held_rows, held.audio_rows->shape(1)});
    held_frames = complete_frames;
    held_rows = complete_held_rows;
  } else {
  }
  const bool has_held_audio =
      held_frames > 0 && held_frames + kReflectedTailFrames <= frame_count &&
      mx::array_equal(mx::slice(mel, {0, 0}, {mel_bins, held_frames}),
                      *held.mel)
          .item<bool>();
  if (!has_held_audio) {
    held.mel.reset();
    held.audio_rows.reset();
    held_frames = 0;
    held_rows = 0;
  } else {
  }
  const bool has_held_caches =
      held.head_ids == head_ids && !held.caches.empty() &&
      (!uses_draft ||
       (!held.draft_caches.empty() &&
        held.draft_caches[0].offset() == held.caches[0].offset()));
  int reused_length = 0;
  if (has_held_caches) {
    reused_length = std::min(held.caches[0].offset(), audio_start + held_rows);
    TrimTo(held, reused_length);
  } else {
    held.caches = model_.NewCaches();
    held.draft_caches =
        uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
  }
  const mx::array new_rows = model_.EncodeAudio(
      mx::slice(mel, {0, held_frames}, {mel_bins, frame_count}), options.layout,
      held_frames > 0);
  const std::vector<int> rest_ids(prompt_ids.begin() + reused_length,
                                  prompt_ids.end());
  mx::array embeddings = model_.EmbedTokens(mx::array(
      rest_ids.data(), {1, static_cast<int>(rest_ids.size())}, mx::int32));
  // Rows the prompt's pass takes: the new ones, and the held ones there are no
  // keys and values through.
  const int cached_rows = std::max(0, reused_length - audio_start);
  const int pass_held_rows = held_rows - cached_rows;
  const mx::array pass_rows =
      pass_held_rows > 0
          ? mx::concatenate({mx::slice(*held.audio_rows, {cached_rows, 0},
                                       held.audio_rows->shape()),
                             new_rows},
                            0)
          : new_rows;
  // Note (Jiaxin Deng): the Swift layout can reserve more placeholders than
  // encoder rows; those keep the audio_pad embedding, surplus rows are dropped.
  const int filled =
      std::min(audio_token_count, held_rows + new_rows.shape(0)) - held_rows;
  const int rows_start = std::max(audio_start - reused_length, 0);
  const int pass_filled = pass_held_rows + filled;
  const int hidden = embeddings.shape(2);
  embeddings = mx::slice_update(
      embeddings,
      mx::expand_dims(mx::astype(mx::slice(pass_rows, {0, 0},
                                           {pass_filled, pass_rows.shape(1)}),
                                 embeddings.dtype()),
                      0),
      mx::Shape{0, rows_start, 0},
      mx::Shape{1, rows_start + pass_filled, hidden});

  const int complete_rows =
      complete_frames > 0 ? TokenCount(complete_frames, options.layout) : 0;
  if (complete_frames > held_frames && complete_rows <= held_rows + filled) {
    const mx::array completed_rows = mx::slice(
        new_rows, {0, 0}, {complete_rows - held_rows, new_rows.shape(1)});
    held.mel = mx::slice(mel, {0, 0}, {mel_bins, complete_frames});
    held.audio_rows =
        held_rows > 0 ? mx::concatenate({*held.audio_rows, completed_rows}, 0)
                      : completed_rows;
  } else {
  }
  held.head_ids = head_ids;
  return {embeddings,
          audio_start +
              (held.audio_rows.has_value() ? held.audio_rows->shape(0) : 0),
          held_rows, reused_length};
}

std::vector<int>
Qwen3ASRTranscriber::HeadIds(const TranscriptionOptions &options) const {
  std::vector<int> ids = PromptIds(1, options);
  ids.erase(std::find(ids.begin(), ids.end(), audio_pad_id_), ids.end());
  return ids;
}

bool Qwen3ASRTranscriber::ExtendFinalPrefill(
    const RefreshReuse &recording_reuse,
    const std::vector<float> &recording_samples, long recording_start_sample,
    const TranscriptionOptions &options, const std::atomic<bool> &cancel,
    RefreshReuse &final_reuse) const {
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const bool uses_draft = draft_.has_value();
  const std::vector<int> head_ids = HeadIds(options);
  const int head_length = static_cast<int>(head_ids.size());
  const auto has_caches = [&](const RefreshReuse &reuse) {
    return reuse.head_ids == head_ids && !reuse.caches.empty() &&
           (!uses_draft ||
            (!reuse.draft_caches.empty() &&
             reuse.draft_caches[0].offset() == reuse.caches[0].offset()));
  };
  if (!has_caches(final_reuse)) {
    if (has_caches(recording_reuse)) {
      // note (XXXXRT666): a Final without a dictionary has the prompt of the
      // previews, so it starts from the first segment's keys and values.
      final_reuse = recording_reuse;
    } else {
      final_reuse = RefreshReuse();
      final_reuse.head_ids = head_ids;
      final_reuse.caches = model_.NewCaches();
      final_reuse.draft_caches =
          uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
    }
  } else {
  }
  if (final_reuse.recording_start_sample != recording_start_sample) {
    final_reuse.mel.reset();
    final_reuse.audio_rows.reset();
    TrimTo(final_reuse, std::min(head_length, final_reuse.caches[0].offset()));
    final_reuse.recording_start_sample = recording_start_sample;
  } else {
  }
  const auto extend = [&](const mx::array &embeddings) {
    if (uses_draft) {
      draft_->Prefill(model_.decoder(), embeddings, final_reuse.caches,
                      final_reuse.draft_caches);
    } else {
      mx::eval(model_.decoder().Forward(embeddings, final_reuse.caches));
    }
  };
  const int cached_length = final_reuse.caches[0].offset();
  if (cached_length < head_length) {
    const int chunk_length =
        std::min(kFinalPrefillChunkTokens, head_length - cached_length);
    extend(model_.EmbedTokens(mx::array(head_ids.data() + cached_length,
                                        {1, chunk_length}, mx::int32)));
    return true;
  } else {
  }

  const int held_frames =
      final_reuse.mel.has_value() ? final_reuse.mel->shape(1) : 0;
  const int window_frame_count = model_.WindowFrameCount();
  const auto complete_frames_of = [&](int frame_count) {
    return std::max(0, frame_count - kReflectedTailFrames) /
           window_frame_count * window_frame_count;
  };
  const int sample_frames =
      static_cast<int>(recording_samples.size()) / omni_common::kHopLength;
  // note (XXXXRT666): a louder frame raises the log-mel floor, which changes
  // the windows already held, so they are compared with the audio's mel even
  // when no window has been completed since.
  if (held_frames == 0 && complete_frames_of(sample_frames) == 0) {
    return false;
  } else {
  }
  const mx::array mel = PromptMel(recording_samples, options.layout);
  const int mel_bins = mel.shape(0);
  const auto matches_mel = [&](const std::optional<mx::array> &held_mel) {
    return held_mel.has_value() && held_mel->shape(1) <= mel.shape(1) &&
           mx::array_equal(
               mx::slice(mel, {0, 0}, {mel_bins, held_mel->shape(1)}),
               *held_mel)
               .item<bool>();
  };
  if (held_frames > 0 && !matches_mel(final_reuse.mel)) {
    final_reuse.mel.reset();
    final_reuse.audio_rows.reset();
    TrimTo(final_reuse, std::min(head_length, final_reuse.caches[0].offset()));
  } else {
  }
  const int complete_frames = complete_frames_of(mel.shape(1));
  const int done_frames =
      final_reuse.mel.has_value() ? final_reuse.mel->shape(1) : 0;
  const int held_rows =
      final_reuse.audio_rows.has_value() ? final_reuse.audio_rows->shape(0) : 0;
  if (complete_frames <= done_frames) {
    return false;
  } else {
  }
  const bool has_encoded_windows =
      recording_reuse.audio_rows.has_value() &&
      recording_reuse.mel.has_value() &&
      recording_reuse.mel->shape(1) > done_frames &&
      matches_mel(recording_reuse.mel);
  const int new_frames = has_encoded_windows
                             ? recording_reuse.mel->shape(1) - done_frames
                             : window_frame_count;
  const mx::array new_rows =
      has_encoded_windows
          ? mx::slice(*recording_reuse.audio_rows, {held_rows, 0},
                      recording_reuse.audio_rows->shape())
          : model_.EncodeAudio(mx::slice(mel, {0, done_frames},
                                         {mel_bins, done_frames + new_frames}),
                               options.layout, done_frames > 0);
  extend(mx::expand_dims(
      mx::astype(
          new_rows,
          model_.EmbedTokens(mx::array(head_ids.data(), {1, 1}, mx::int32))
              .dtype()),
      0));
  final_reuse.mel =
      mx::slice(mel, {0, 0}, {mel_bins, done_frames + new_frames});
  final_reuse.audio_rows =
      final_reuse.audio_rows.has_value()
          ? mx::concatenate({*final_reuse.audio_rows, new_rows}, 0)
          : new_rows;
  mx::eval(*final_reuse.mel, *final_reuse.audio_rows);
  return done_frames + new_frames < complete_frames;
}

TranscriptionResult Qwen3ASRTranscriber::Transcribe(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::atomic<bool> &cancel, RefreshReuse *reuse) const {
  if (samples.size() <= kMaxChunkSamples || reuse != nullptr ||
      !options.prefix_token_ids.empty()) {
    return TranscribeChunk(samples, options, cancel, reuse);
  } else {
  }
  TranscriptionResult merged;
  merged.language = NormalizeLanguage(options.language.value_or(""));
  merged.finish_reason = FinishReason::kStop;
  const int max_new_tokens = options.max_new_tokens.value_or(0);
  TranscriptionOptions chunk_options = options;
  // The guesses are the whole recording's text, which no chunk is.
  chunk_options.guessed_token_ids.clear();
  std::vector<std::string> texts;
  for (const auto &[start_sample, end_sample] :
       omni_common::BoundedEnergyCutChunks(
           samples, kMaxChunkSamples, kChunkSearchSamples,
           kChunkEnergyWindowSamples, kMinTailSamples)) {
    if (omni_common::PeakIsSilent(samples.data() + start_sample,
                                  end_sample - start_sample, kSilentPeak)) {
      continue;
    } else if (max_new_tokens != 0 &&
               merged.generated_token_count >= max_new_tokens) {
      merged.finish_reason = FinishReason::kLength;
      break;
    } else if (max_new_tokens != 0) {
      chunk_options.max_new_tokens =
          max_new_tokens - merged.generated_token_count;
    } else {
    }
    const TranscriptionResult chunk = TranscribeChunk(
        {samples.begin() + start_sample, samples.begin() + end_sample},
        chunk_options, cancel, nullptr);
    texts.push_back(chunk.text);
    if (!merged.language.has_value()) {
      merged.language = chunk.language;
    } else {
    }
    merged.generated_token_count += chunk.generated_token_count;
    merged.draft_statistics += chunk.draft_statistics;
    // One truncated chunk cuts the whole transcript short.
    if (chunk.finish_reason == FinishReason::kLength) {
      merged.finish_reason = FinishReason::kLength;
    } else {
    }
  }
  merged.text = omni_common::JoinTranscriptParts(texts);
  return merged;
}

TranscriptionResult Qwen3ASRTranscriber::TranscribeChunk(
    const std::vector<float> &samples, const TranscriptionOptions &options,
    const std::atomic<bool> &cancel, RefreshReuse *reuse) const {
  if (cancel.load()) {
    throw GenerationCancelled();
  } else {
  }
  const int max_new_tokens = MaxNewTokens(samples.size(), options);
  std::vector<int> guessed_ids = options.guessed_token_ids;
  guessed_ids.resize(
      std::min(guessed_ids.size(), static_cast<size_t>(max_new_tokens)));
  const auto is_stop = [&](int token_id) {
    return IsStopToken(token_id, options);
  };
  std::vector<int> output_ids;
  FinishReason finish_reason = FinishReason::kLength;
  bool stopped_on_token_loop = false;
  // Adds a token to the output; true once the output is complete.
  const auto commit = [&](int token_id) {
    output_ids.push_back(token_id);
    if (is_stop(token_id)) {
      finish_reason = FinishReason::kStop;
      return true;
    } else if (options.stop_on_token_loop && IsTokenLoop(output_ids)) {
      finish_reason = FinishReason::kStop;
      stopped_on_token_loop = true;
      return true;
    } else {
      return static_cast<int>(output_ids.size()) >= max_new_tokens;
    }
  };
  DraftStatistics draft_statistics;
  int reused_audio_token_count = 0;
  int reused_prompt_token_count = 0;
  int verified_guess_token_count = 0;
  int accepted_guess_token_count = 0;
  const bool uses_draft = draft_.has_value();
  // A failed refresh leaves reuse empty, so the next one starts over.
  RefreshReuse held;
  std::optional<RefreshPrompt> refresh;
  if (reuse != nullptr) {
    held = std::exchange(*reuse, RefreshReuse());
    refresh = BuildRefreshPrompt(samples, options, uses_draft, held);
    reused_audio_token_count = refresh->reused_row_count;
    reused_prompt_token_count = refresh->reused_token_count;
  } else {
    held.caches = model_.NewCaches();
    held.draft_caches =
        uses_draft ? draft_->NewCaches() : std::vector<KVCache>();
  }
  std::vector<KVCache> &caches = held.caches;
  const mx::array embeddings = refresh.has_value()
                                   ? refresh->embeddings
                                   : BuildPrompt(samples, options).embeddings;
  if (uses_draft) {
    draft_statistics = draft_->Decode(
        model_.decoder(), embeddings, guessed_ids, max_new_tokens, 0, commit,
        cancel, caches, held.draft_caches, options.repetition_penalty,
        &accepted_guess_token_count, &verified_guess_token_count);
  } else {
    const int guessed_count = static_cast<int>(guessed_ids.size());
    verified_guess_token_count = guessed_count;
    std::optional<mx::array> next_token;
    std::optional<mx::array> penalty_by_token_id;
    bool finished = false;
    if (guessed_count == 0) {
      next_token = mx::argmax(model_.Decode(embeddings, caches));
    } else {
      // Note (XXXXRT666): the guesses ride in the prompt's pass; the logits
      // of the prompt's last position and of each guess check them.
      const mx::array guesses(guessed_ids.data(), {1, guessed_count},
                              mx::int32);
      const mx::array hidden_states = model_.decoder().Forward(
          mx::concatenate({embeddings, model_.EmbedTokens(guesses)}, 1),
          caches);
      const int length = hidden_states.shape(1);
      mx::array logits = model_.decoder().Logits(
          mx::slice(hidden_states, {0, length - guessed_count - 1, 0},
                    {1, length, hidden_states.shape(2)}));
      if (options.repetition_penalty != 1.0f) {
        penalty_by_token_id = mx::ones({logits.shape(1)}, mx::float32);
        logits = omni_common::ApplyVerifyRepetitionPenalty(
            logits, mx::reshape(guesses, {guessed_count}), *penalty_by_token_id,
            options.repetition_penalty);
      } else {
      }
      const mx::array predicted = mx::argmax(logits, -1);
      mx::eval(predicted);
      const uint32_t *predicted_ids = predicted.data<uint32_t>();
      int accepted_count = 0;
      while (!finished && accepted_count < guessed_count &&
             static_cast<int>(predicted_ids[accepted_count]) ==
                 guessed_ids[accepted_count]) {
        finished = commit(guessed_ids[accepted_count]);
        ++accepted_count;
      }
      accepted_guess_token_count = accepted_count;
      if (!finished && penalty_by_token_id.has_value() && accepted_count > 0) {
        *penalty_by_token_id = omni_common::RecordPenalizedTokens(
            *penalty_by_token_id,
            mx::array(guessed_ids.data(), {accepted_count}, mx::int32),
            options.repetition_penalty);
      } else {
      }
      for (KVCache &cache : caches) {
        cache.Trim(guessed_count - accepted_count);
      }
      next_token = mx::reshape(
          mx::slice(predicted, {accepted_count}, {accepted_count + 1}), {});
    }
    mx::async_eval({*next_token});
    if (!finished) {
      model_.decoder().DecodePlain(
          *next_token, caches, options.repetition_penalty, commit, cancel, {},
          nullptr,
          penalty_by_token_id.has_value() ? &*penalty_by_token_id : nullptr);
    } else {
    }
  }
  if (refresh.has_value()) {
    TrimTo(held, refresh->kept_length);
    *reuse = std::move(held);
  } else {
  }
  TranscriptionResult result =
      FinishedResult(output_ids, options, finish_reason, stopped_on_token_loop,
                     draft_statistics);
  result.reused_audio_token_count = reused_audio_token_count;
  result.reused_prompt_token_count = reused_prompt_token_count;
  result.verified_guess_token_count = verified_guess_token_count;
  result.accepted_guess_token_count = accepted_guess_token_count;
  return result;
}

bool Qwen3ASRTranscriber::IsStopToken(
    int token_id, const TranscriptionOptions &options) const {
  return token_id == im_end_id_ ||
         (options.stop_at_end_of_text && token_id == end_of_text_id_);
}

TranscriptionResult Qwen3ASRTranscriber::FinishedResult(
    const std::vector<int> &output_ids, const TranscriptionOptions &options,
    FinishReason finish_reason, bool stopped_on_token_loop,
    const DraftStatistics &draft_statistics) const {
  const bool ended_on_stop =
      !output_ids.empty() && IsStopToken(output_ids.back(), options);
  // Note (Minyi Tang): the repeats are the model feeding on its own output,
  // not speech, so the transcript keeps one copy of the looping unit.
  auto [text, language] = SplitOutput(
      stopped_on_token_loop ? CollapseTokenLoop(output_ids) : output_ids,
      options);
  return {options.prefix_text + text,
          language,
          static_cast<int>(output_ids.size()) - (ended_on_stop ? 1 : 0),
          finish_reason,
          {},
          draft_statistics};
}

struct Qwen3ASRTranscriber::BatchRow {
  size_t request_index;
  int max_new_tokens;
  omni_common::PrefilledSequence sequence;
  // The draft's context over the prompt; empty without the draft.
  std::vector<KVCache> draft_caches;
  std::vector<int> output_ids;
  // Set once the row is done.
  BatchOutcome outcome;
};

void Qwen3ASRTranscriber::TranscribeBatch(
    const std::vector<BatchRequest> &requests,
    const BatchFinished &on_finished) const {
  std::vector<BatchRow> rows = PrefillRows(requests, on_finished);
  if (!rows.empty()) {
    DecodeRows(requests, rows, on_finished);
  } else {
  }
}

// Each request prefills alone: prompts differ in length, and the encoder and
// prefill run once per request either way. A request that fails here ends with
// its error and joins no batch.
std::vector<Qwen3ASRTranscriber::BatchRow>
Qwen3ASRTranscriber::PrefillRows(const std::vector<BatchRequest> &requests,
                                 const BatchFinished &on_finished) const {
  std::vector<BatchRow> rows;
  for (size_t i = 0; i < requests.size(); ++i) {
    try {
      if (requests[i].cancel->load()) {
        throw GenerationCancelled();
      } else {
      }
      const Prompt prompt =
          BuildPrompt(*requests[i].samples, *requests[i].options);
      std::vector<KVCache> caches = model_.NewCaches();
      std::vector<KVCache> draft_caches =
          draft_.has_value() ? draft_->NewCaches() : std::vector<KVCache>();
      const mx::array first_token = mx::argmax(
          draft_.has_value()
              ? model_.decoder().LastLogits(draft_->Prefill(
                    model_.decoder(), prompt.embeddings, caches, draft_caches))
              : model_.Decode(prompt.embeddings, caches));
      mx::async_eval({first_token});
      rows.push_back(
          {i,
           prompt.max_new_tokens,
           {std::move(caches), prompt.embeddings.shape(1), first_token},
           std::move(draft_caches),
           {},
           {}});
    } catch (...) {
      on_finished(i, {std::nullopt, std::current_exception()});
    }
  }
  return rows;
}

bool Qwen3ASRTranscriber::AcceptToken(BatchRow &row, int token_id,
                                      const TranscriptionOptions &options,
                                      BatchOutcome &outcome) const {
  row.output_ids.push_back(token_id);
  if (IsStopToken(token_id, options)) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kStop, false);
    return true;
  } else if (options.stop_on_token_loop && IsTokenLoop(row.output_ids)) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kStop, true);
    return true;
  } else if (static_cast<int>(row.output_ids.size()) >= row.max_new_tokens) {
    outcome.result =
        FinishedResult(row.output_ids, options, FinishReason::kLength, false);
    return true;
  } else {
    return false;
  }
}

void Qwen3ASRTranscriber::DecodeRows(const std::vector<BatchRequest> &requests,
                                     std::vector<BatchRow> &rows,
                                     const BatchFinished &on_finished) const {
  // Appends the token to its row; true once the row is done, its outcome set.
  const auto accept = [&](size_t index, int token_id) {
    BatchRow &row = rows[index];
    const BatchRequest &request = requests[row.request_index];
    if (request.cancel->load()) {
      row.outcome.error = std::make_exception_ptr(GenerationCancelled());
      return true;
    } else {
      return AcceptToken(row, token_id, *request.options, row.outcome);
    }
  };
  if (draft_.has_value()) {
    std::vector<omni_common::DraftSequence> sequences;
    for (BatchRow &row : rows) {
      sequences.push_back({std::move(row.sequence), std::move(row.draft_caches),
                           row.max_new_tokens});
    }
    draft_->DecodeGreedyBatch(
        model_.decoder(), sequences, accept,
        [&](size_t index, const DraftStatistics &statistics) {
          BatchRow &row = rows[index];
          if (row.outcome.result.has_value()) {
            row.outcome.result->draft_statistics = statistics;
          } else {
          }
          on_finished(row.request_index, std::move(row.outcome));
        });
  } else {
    std::vector<omni_common::PrefilledSequence> sequences;
    for (BatchRow &row : rows) {
      sequences.push_back(std::move(row.sequence));
    }
    model_.decoder().DecodeGreedyBatch(sequences, [&](size_t index,
                                                      int token_id) {
      const bool is_done = accept(index, token_id);
      if (is_done) {
        on_finished(rows[index].request_index, std::move(rows[index].outcome));
      } else {
      }
      return is_done;
    });
  }
}

std::pair<std::string, std::optional<std::string>>
Qwen3ASRTranscriber::SplitOutput(const std::vector<int> &output_ids,
                                 const TranscriptionOptions &options) const {
  const std::optional<size_t> marker =
      FindSubsequence(output_ids, asr_text_ids_);
  std::optional<std::string> detected;
  if (!options.language.has_value() && marker.has_value()) {
    const std::string prefix = Strip(tokenizer_.Decode(
        std::vector<int>(output_ids.begin(), output_ids.begin() + *marker),
        true));
    const size_t separator = prefix.find(' ');
    if (separator != std::string::npos &&
        omni_common::AsciiLowercase(prefix.substr(0, separator)) ==
            "language") {
      const std::string value = Strip(prefix.substr(separator + 1));
      if (!value.empty() && omni_common::AsciiLowercase(value) != "none") {
        detected = value;
      } else {
      }
    } else if (!prefix.empty()) {
      detected = prefix;
    } else {
    }
  } else {
  }
  const std::vector<int> transcript_ids =
      marker.has_value() ? std::vector<int>(output_ids.begin() + *marker +
                                                asr_text_ids_.size(),
                                            output_ids.end())
                         : output_ids;
  const std::string text = tokenizer_.Decode(transcript_ids, true);
  std::optional<std::string> language =
      NormalizeLanguage(options.language.value_or(""));
  if (!language.has_value() && detected.has_value()) {
    language = NormalizeLanguage(*detected);
  } else {
  }
  return {text, language};
}

omni_server::BatchRunner BatchableTranscriptionRunner() {
  return {[](const omni_server::Transcription &transcription) {
            return transcription.target<BatchableTranscription>() != nullptr;
          },
          [](const std::vector<omni_server::BatchItem> &items,
             const omni_server::BatchCompletion &finish) {
            std::vector<BatchRequest> requests;
            const Qwen3ASRTranscriber *transcriber = nullptr;
            for (const omni_server::BatchItem &item : items) {
              const auto *batchable =
                  item.transcription->target<BatchableTranscription>();
              transcriber = batchable->transcriber;
              requests.push_back(
                  {&batchable->samples, &batchable->options, item.cancel});
            }
            transcriber->TranscribeBatch(
                requests, [&](size_t i, BatchOutcome outcome) {
                  finish(i, std::move(outcome.result), outcome.error);
                });
          }};
}

} // namespace qwen3_asr
