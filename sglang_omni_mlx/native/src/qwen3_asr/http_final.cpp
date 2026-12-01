// SPDX-License-Identifier: Apache-2.0
#include "qwen3_asr/http_final.h"

#include <atomic>
#include <utility>

namespace qwen3_asr {

std::shared_ptr<RealtimeDecodeTiming>
NewHTTPDecodeTiming(const RealtimeSettings &settings, int audio_sample_count) {
  if (!settings.profile) {
    return nullptr;
  }
  auto timing = std::make_shared<RealtimeDecodeTiming>();
  timing->session_id = NextRealtimeProfileSessionId();
  timing->decode_index = 1;
  timing->kind = "http_final";
  timing->audio_sample_count = audio_sample_count;
  timing->end_sample = audio_sample_count;
  timing->submitted_at_ms = NowRealtimeMilliseconds();
  return timing;
}

omni_server::Transcription
PrepareHTTPFinalDecode(const Qwen3ASRTranscriber &transcriber,
                       const RealtimeSettings &settings,
                       std::vector<float> samples, TranscriptionOptions options,
                       FinalReuse final_reuse, bool guess_auto_language) {
  auto timing = NewHTTPDecodeTiming(settings, static_cast<int>(samples.size()));
  if (final_reuse.reuse != nullptr || final_reuse.piece.has_value()) {
    // note (chenye): auto-language decoding generates a language header before
    // the transcript. Propose both from the session's preview and verify them
    // through the existing guessed-token path. Leave options.language unset so
    // the decoder still detects the language.
    if (guess_auto_language && final_reuse.auto_language_guess.has_value()) {
      const auto &guess = *final_reuse.auto_language_guess;
      options.guessed_token_ids =
          transcriber.AutoLanguageGuesses(guess.language, guess.text);
    }
    // note (XXXXRT666): the session's shadow Final decided the early text on
    // more audio than the preview did.
    if (final_reuse.shadow_guess.has_value() &&
        options.repetition_penalty == 1.0f) {
      const FinalPreviewGuess &shadow = *final_reuse.shadow_guess;
      options.guessed_token_ids = MergedGuesses(
          options.language.has_value()
              ? transcriber.RetainedPrefix(shadow.text, 0).prefix_ids
              : transcriber.AutoLanguageGuesses(shadow.language, shadow.text),
          options.guessed_token_ids);
    } else {
    }
    return [&transcriber, final_reuse, samples = std::move(samples),
            options = std::move(options),
            timing](const std::atomic<bool> &cancel) {
      // note (XXXXRT666): a copy the refreshes keep using shares the buffers,
      // so the decode copies them; one taken for the Final does not.
      return RunRealtimeDecodeTiming(timing, [&] {
        if (cancel.load()) {
          throw omni_common::GenerationCancelled();
        } else {
        }
        RefreshReuse reuse;
        if (!final_reuse.piece.has_value()) {
          reuse = final_reuse.is_taken ? std::move(*final_reuse.reuse)
                                       : *final_reuse.reuse;
        } else if (const auto session = final_reuse.piece->session.lock()) {
          reuse = session->TakePieceReuse(final_reuse.piece->context,
                                          final_reuse.piece->end_sample);
        } else {
        }
        return transcriber.Transcribe(samples, options, cancel, &reuse);
      });
    };
  } else if (transcriber.CanBatch(samples.size(), options)) {
    return BatchableTranscription{&transcriber, std::move(samples),
                                  std::move(options), std::move(timing)};
  } else {
    return [&transcriber, samples = std::move(samples),
            options = std::move(options),
            timing](const std::atomic<bool> &cancel) {
      return RunRealtimeDecodeTiming(timing, [&] {
        return transcriber.Transcribe(samples, options, cancel);
      });
    };
  }
}

} // namespace qwen3_asr
