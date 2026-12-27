// SPDX-License-Identifier: Apache-2.0
#include "nemotron/nemotron_decoder.h"

#include <algorithm>
#include <stdexcept>

#include "common/generation.h"

namespace nemotron {

namespace mx = mlx::core;

namespace {

// Note (Dayuxiaoshui): the 8x causal subsampling looks back fewer than 16 mel
// frames, so carrying the last 16 into the next window reproduces the
// subsampled frames of one pass over all the audio.
constexpr int kMelCacheFrames = 16;
// Note (Dayuxiaoshui): the front end needs two samples for preemphasis; one
// sample alone (which Swift decodes as one mel frame) gives no text here.
constexpr int kMinFrontEndSamples = 2;
// Note (XXXXRT666): whole chunks are encoded up to this many at once (about
// 18 s at the native chunk), so a recording's layers run once per block, not
// once per 1.12 s chunk, while memory stays bounded by the block.
constexpr int kBlockChunks = 16;
// Note (XXXXRT666): chunks subsampled together; their mel frames all go
// through one pass of the 2-D convolutions.
constexpr int kSubsampleChunks = 4;
// Note (XXXXRT666): frames one prediction is joined with per read; a
// block's joint over all its frames would cost a 13k-class projection of
// each frame left for every emitted token.
constexpr int kJointFrames = 16;

} // namespace

NemotronDecoder::NemotronDecoder(const NemotronModel &model, int prompt_index,
                                 int chunk_frames)
    : model_(model), prompt_index_(prompt_index), chunk_frames_(chunk_frames),
      layer_caches_(model.config().layer_count), last_token_(model.blank_id()) {
  if (chunk_frames_ < 1) {
    throw std::invalid_argument("chunk_frames must be positive");
  } else {
  }
}

void NemotronDecoder::Append(const std::vector<float> &samples,
                             const std::atomic<bool> &cancel) {
  const int half_window = model_.front_end().fft_size / 2;
  const int hop = model_.front_end().hop_length;
  // Note (Jiaxin Deng): one block of audio at a time, so however much one call
  // brings, the mel and its FFT frames cover about a block, not all of it.
  const size_t block_samples = static_cast<size_t>(kBlockChunks) *
                               chunk_frames_ *
                               model_.config().subsampling_factor * hop;
  for (size_t start = 0; start < samples.size(); start += block_samples) {
    const auto first = samples.begin() + static_cast<std::ptrdiff_t>(start);
    samples_.insert(samples_.end(), first,
                    first + static_cast<std::ptrdiff_t>(std::min(
                                block_samples, samples.size() - start)));
    const int sample_count = sample_offset_ + static_cast<int>(samples_.size());
    // Note (Dayuxiaoshui): mel frame m reads samples up to m * hop + n_fft / 2,
    // so frames below this limit no longer change as audio arrives.
    const int frozen_frames =
        sample_count < half_window ? 0 : (sample_count - half_window) / hop + 1;
    Decode(frozen_frames, false, cancel);
  }
}

void NemotronDecoder::Finish(const std::atomic<bool> &cancel) {
  Decode(-1, true, cancel);
}

void NemotronDecoder::Decode(int mel_frame_limit, bool flush,
                             const std::atomic<bool> &cancel) {
  const NemotronConfig &config = model_.config();
  const int factor = config.subsampling_factor;
  const int chunk_mel_frames = chunk_frames_ * factor;
  // Note (Dayuxiaoshui): centered framing gives 1 + samples / hop mel frames,
  // so a call that cannot fill a whole chunk returns before the mel.
  const int hop = model_.front_end().hop_length;
  const int sample_count = sample_offset_ + static_cast<int>(samples_.size());
  const int mel_frames = 1 + sample_count / hop;
  const int limit =
      mel_frame_limit < 0 ? mel_frames : std::min(mel_frames, mel_frame_limit);
  if (sample_count < kMinFrontEndSamples ||
      (!flush && limit - consumed_mel_frames_ < chunk_mel_frames)) {
    return;
  } else {
  }
  // Note (Dayuxiaoshui): only the kept audio's mel is computed. It starts a
  // whole number of hops in, so its frame i is frame first_frame + i of the
  // full recording; its first frames, which read the padding or a sample
  // whose preemphasis lost its predecessor, are already decoded.
  const int first_frame = sample_offset_ / hop;
  const mx::array mel = mx::astype(
      mx::transpose(model_.features()(samples_), {0, 2, 1}), mx::bfloat16);
  while (consumed_mel_frames_ < limit) {
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    // Note (XXXXRT666): the whole chunks before the stream's last go through
    // together; the last chunk of a flush, which keeps the subsampling's
    // extra frame, goes alone.
    const int available = limit - consumed_mel_frames_;
    int chunks = std::min(kBlockChunks, available / chunk_mel_frames);
    if (flush && chunks * chunk_mel_frames >= available) {
      --chunks;
    } else {
    }
    if (!flush && chunks < 1) {
      break;
    } else {
    }
    const bool last_chunk = chunks < 1;
    const int end =
        last_chunk ? limit : consumed_mel_frames_ + chunks * chunk_mel_frames;
    // Note (XXXXRT666): the subsampling goes a few chunks at a time, each
    // queued as it is built, since its activations over a whole block's mel
    // would take hundreds of MB.
    std::vector<mx::array> pieces;
    while (consumed_mel_frames_ < end) {
      std::optional<mx::array> piece =
          SubsampleTo(mel, first_frame,
                      std::min(end, consumed_mel_frames_ +
                                        kSubsampleChunks * chunk_mel_frames),
                      last_chunk);
      if (piece.has_value()) {
        mx::async_eval(*piece);
        pieces.push_back(std::move(*piece));
      } else {
      }
    }
    if (pieces.empty()) {
      continue;
    } else {
    }
    const mx::array frames =
        pieces.size() == 1 ? pieces.front() : mx::concatenate(pieces, 1);
    const mx::array hidden = model_.Encode(
        frames, last_chunk ? frames.shape(1) : chunk_frames_, layer_caches_);
    DecodeChunk(model_.ApplyPrompt(hidden, prompt_index_));
  }
  std::vector<mx::array> carried;
  if (mel_cache_.has_value()) {
    carried.push_back(*mel_cache_);
  } else {
  }
  for (const LayerCache &cache : layer_caches_) {
    if (cache.attention_inputs.has_value()) {
      carried.push_back(*cache.attention_inputs);
      carried.push_back(*cache.convolution_inputs);
    } else {
    }
  }
  mx::eval(carried);
  // Note (Dayuxiaoshui): mel frame m reads samples from m * hop - n_fft / 2,
  // and preemphasis one sample before that; keep whole hops back to there.
  const int lookback_hops =
      (model_.front_end().fft_size / 2 + 1 + hop - 1) / hop;
  const int keep_from = std::max(0, consumed_mel_frames_ - lookback_hops) * hop;
  if (keep_from > sample_offset_) {
    samples_.erase(samples_.begin(),
                   samples_.begin() + (keep_from - sample_offset_));
    sample_offset_ = keep_from;
  } else {
  }
  // Note (Dayuxiaoshui): as Swift's session does after each step, return this
  // call's buffers.
  mx::clear_cache();
}

std::optional<mx::array> NemotronDecoder::SubsampleTo(const mx::array &mel,
                                                      int first_frame, int end,
                                                      bool last_chunk) {
  const NemotronConfig &config = model_.config();
  const int factor = config.subsampling_factor;
  const mx::array chunk =
      mx::slice(mel, {0, consumed_mel_frames_ - first_frame, 0},
                {1, end - first_frame, config.feature_count});
  const int cached_frames = mel_cache_.has_value() ? mel_cache_->shape(1) : 0;
  const mx::array window =
      mel_cache_.has_value() ? mx::concatenate({*mel_cache_, chunk}, 1) : chunk;
  const mx::array subsampled = model_.Subsample(window);
  const int window_frames = window.shape(1);
  const int base = (consumed_mel_frames_ - cached_frames) / factor;
  const int low = emitted_frames_ - base;
  const int high = last_chunk ? subsampled.shape(1) : end / factor - base;
  consumed_mel_frames_ = end;
  mel_cache_ =
      mx::slice(window, {0, std::max(0, window_frames - kMelCacheFrames), 0},
                {1, window_frames, config.feature_count});
  if (high <= low) {
    emitted_frames_ = base + std::max(low, high);
    return std::nullopt;
  } else {
  }
  emitted_frames_ = base + high;
  return mx::slice(subsampled, {0, low, 0}, {1, high, config.model_width});
}

void NemotronDecoder::DecodeChunk(const mx::array &prompted) {
  const int blank = model_.blank_id();
  const mx::array projected_frames = model_.ProjectFrames(prompted);
  const int joint_width = projected_frames.shape(2);
  const int frame_count = prompted.shape(1);
  // Note (Dayuxiaoshui): the prediction only changes when a token is emitted,
  // so it is reused across blanks; Swift reruns it to the same values.
  // Note (XXXXRT666): each prediction is joined with up to kJointFrames
  // frames at once, read back together, until a token is emitted.
  std::optional<std::pair<mx::array, LstmState>> prediction;
  std::vector<int32_t> frame_tokens;
  int tokens_start = 0;
  int tokens_end = 0;
  int frame = 0;
  int symbols_this_frame = 0;
  while (frame < frame_count) {
    if (!prediction.has_value()) {
      auto [output, state] = model_.Predict(
          last_token_ == blank ? std::nullopt : std::optional<int>(last_token_),
          prediction_state_);
      const mx::Dtype dtype = prompted.dtype();
      for (size_t layer = 0; layer < state.hidden.size(); ++layer) {
        state.hidden[layer] = mx::astype(state.hidden[layer], dtype);
        state.cell[layer] = mx::astype(state.cell[layer], dtype);
      }
      prediction.emplace(mx::astype(output, dtype), std::move(state));
      tokens_end = frame;
    } else {
    }
    if (frame >= tokens_end) {
      tokens_start = frame;
      tokens_end = std::min(frame + kJointFrames, frame_count);
      const mx::array tokens =
          model_.JointTokens(mx::slice(projected_frames, {0, tokens_start, 0},
                                       {1, tokens_end, joint_width}),
                             prediction->first);
      mx::eval(tokens);
      frame_tokens.assign(tokens.data<int32_t>(),
                          tokens.data<int32_t>() + tokens.size());
    } else {
    }
    const int token = frame_tokens[frame - tokens_start];
    if (token == blank) {
      ++frame;
      symbols_this_frame = 0;
      continue;
    } else {
    }
    last_token_ = token;
    prediction_state_ = std::move(prediction->second);
    prediction.reset();
    tokens_.push_back({token, decoded_frames_ + frame});
    ++symbols_this_frame;
    if (model_.config().max_symbols_per_frame.has_value() &&
        symbols_this_frame >= *model_.config().max_symbols_per_frame) {
      ++frame;
      symbols_this_frame = 0;
    } else {
    }
  }
  decoded_frames_ += frame_count;
}

} // namespace nemotron
