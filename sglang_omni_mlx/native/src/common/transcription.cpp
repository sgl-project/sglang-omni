// SPDX-License-Identifier: Apache-2.0
#include "common/transcription.h"

#include <utility>

#include "common/audio_chunks.h"
#include "common/wav.h"

namespace omni_common {

namespace {

constexpr size_t kWindowSampleCount = 30 * kSampleRate;
constexpr size_t kCutSearchSampleCount = 5 * kSampleRate;
constexpr size_t kCutEnergySampleCount = kSampleRate / 10;
// Note (XXXXRT666): the search stops a second before the audio ends, so the
// last window never becomes a sliver of padding the model transcribes as
// rubbish.
constexpr size_t kMinTailSampleCount = kSampleRate;

} // namespace

nlohmann::ordered_json
SpeakerSegmentsJson(const std::vector<SpeakerSegment> &segments) {
  nlohmann::ordered_json array = nlohmann::ordered_json::array();
  for (const SpeakerSegment &segment : segments) {
    nlohmann::ordered_json json = {{"start", segment.start_seconds},
                                   {"end", segment.end_seconds},
                                   {"speaker", segment.speaker},
                                   {"text", segment.text}};
    for (const auto &[name, value] : {std::pair{"language", &segment.language},
                                      std::pair{"emotion", &segment.emotion},
                                      std::pair{"event", &segment.event}}) {
      if (value->has_value()) {
        json[name] = **value;
      } else {
      }
    }
    array.push_back(std::move(json));
  }
  return array;
}

std::vector<std::pair<size_t, size_t>>
ThirtySecondWindows(const std::vector<float> &samples) {
  return BoundedEnergyCutChunks(samples, kWindowSampleCount,
                                kCutSearchSampleCount, kCutEnergySampleCount,
                                kMinTailSampleCount);
}

} // namespace omni_common
