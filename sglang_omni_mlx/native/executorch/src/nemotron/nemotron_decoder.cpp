// SPDX-License-Identifier: Apache-2.0
#include "nemotron/nemotron_decoder.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/wav.h"

namespace nemotron {

namespace {

// Mel frames are every 10 ms, from windows of 25 ms and one sample more for
// the preemphasis; an encoder frame takes 8 of them.
constexpr int kMelFrameSamples = omni_common::kSampleRate / 100;
constexpr int kHalfWindowSamples = omni_common::kSampleRate / 80;
constexpr int kSamplesBefore = kHalfWindowSamples + 1;
constexpr int kMelFrames = 8;
// Encoder frames before a chunk whose audio its first ones are computed from.
constexpr int kEarlierFrames = 2;
constexpr int kSubsamplingLayers = 3;

int CheckedChunkFrames(const NemotronModel &model, int chunk_frames) {
  if (chunk_frames < 1 || chunk_frames > model.native_chunk_frames()) {
    throw std::invalid_argument("chunk_frames must be 1 to " +
                                std::to_string(model.native_chunk_frames()));
  } else {
  }
  return chunk_frames;
}

} // namespace

NemotronDecoder::NemotronDecoder(const NemotronModel &model, int prompt_index,
                                 int chunk_frames)
    : model_(model), prompt_index_(prompt_index),
      chunk_frames_(CheckedChunkFrames(model, chunk_frames)),
      stream_(model.AcquireStream()), samples_(kSamplesBefore, 0.0f) {}

NemotronDecoder::~NemotronDecoder() { model_.ReleaseStream(stream_); }

void NemotronDecoder::Append(const std::vector<float> &samples,
                             const std::atomic<bool> &cancel) {
  samples_.insert(samples_.end(), samples.begin(), samples.end());
  const int sample_count =
      static_cast<int>(dropped_count_ + samples_.size()) - kSamplesBefore;
  Decode(sample_count < kHalfWindowSamples
             ? 0
             : 1 + (sample_count - kHalfWindowSamples) / kMelFrameSamples,
         false, cancel);
  const size_t used = FirstSample() - dropped_count_;
  samples_.erase(samples_.begin(), samples_.begin() + used);
  dropped_count_ += used;
}

size_t NemotronDecoder::FirstSample() const {
  return static_cast<size_t>(std::max(0, decoded_frames_ - kEarlierFrames)) *
         kMelFrames * kMelFrameSamples;
}

void NemotronDecoder::Finish(const std::atomic<bool> &cancel) {
  const int sample_count =
      static_cast<int>(dropped_count_ + samples_.size()) - kSamplesBefore;
  if (sample_count > 0) {
    Decode(1 + sample_count / kMelFrameSamples, true, cancel);
  } else {
  }
}

void NemotronDecoder::Decode(int mel_frame_count, bool is_last,
                             const std::atomic<bool> &cancel) {
  const nlohmann::json &settings = model_.program().settings();
  const int most_chunks = chunk_frames_ == model_.native_chunk_frames()
                              ? settings.at("max_chunks").get<int>()
                              : 1;
  const int chunk_mel_frames = chunk_frames_ * kMelFrames;
  int left = mel_frame_count - decoded_frames_ * kMelFrames;
  while (left >= chunk_mel_frames + (is_last ? 1 : 0)) {
    // The last chunk is not among them, as it has another frame.
    const int chunks =
        std::min(most_chunks, (left - (is_last ? 1 : 0)) / chunk_mel_frames);
    DecodeChunks(chunks * chunk_frames_, chunks == 1, mel_frame_count, cancel);
    left = mel_frame_count - decoded_frames_ * kMelFrames;
  }
  if (is_last && left > 0) {
    const int earlier_frames = std::min(kEarlierFrames, decoded_frames_);
    int frame_count = left + earlier_frames * kMelFrames;
    for (int layer = 0; layer < kSubsamplingLayers; ++layer) {
      frame_count = frame_count / 2 + 1;
    }
    DecodeChunks(frame_count - earlier_frames, true, mel_frame_count, cancel);
  } else {
  }
}

void NemotronDecoder::DecodeChunks(int frame_count, bool is_one_chunk,
                                   int mel_frame_count,
                                   const std::atomic<bool> &cancel) {
  omni_executorch::ThrowIfCancelled(cancel);
  omni_executorch::SpeechProgram &program = model_.program();
  const int earlier_frames = std::min(kEarlierFrames, decoded_frames_);
  const int first_mel_frame = (decoded_frames_ - earlier_frames) * kMelFrames;
  const int input_mel_frames =
      ((is_one_chunk ? program.settings().at("alone_rows").get<int>()
                     : frame_count) +
       kEarlierFrames) *
      kMelFrames;
  const size_t input_samples =
      kSamplesBefore +
      static_cast<size_t>(input_mel_frames - 1) * kMelFrameSamples +
      kHalfWindowSamples;
  const size_t start = FirstSample() - dropped_count_;
  const std::vector<float> samples(
      samples_.begin() + start,
      samples_.begin() + std::min(samples_.size(), start + input_samples));
  program.Run(is_one_chunk ? "encode_chunk" : "encode_chunks",
              omni_executorch::Padded(samples, 0, input_samples),
              {{std::min(input_mel_frames, mel_frame_count - first_mel_frame)},
               {earlier_frames},
               {frame_count},
               {prompt_index_},
               {stream_},
               {decoded_frames_ == 0 ? 1 : 0}});
  const std::vector<omni_common::TransducerToken> tokens =
      program.DecodeFrames(stream_, decoded_frames_, cancel);
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  decoded_frames_ += frame_count;
}

} // namespace nemotron
