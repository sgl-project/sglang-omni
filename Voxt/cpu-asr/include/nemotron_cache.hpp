#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

// Nemotron 3 streaming state. Match the .fast profile selected by
// speaker/Sources and the cache math in VoxtNewANEKit/SpeakerCache.swift.
// The graph emits the current chunk's embeddings and scores the full history.
namespace voxt::diar {
using Floats = std::vector<float>;
constexpr size_t kSpeakers = 8, kDim = 512, kCache = 264, kRecent = 40;
constexpr size_t kChunk = 9, kAhead = 4, kStack = 8, kHop = 160, kMel = 128;

struct Sample {
  std::array<float, kDim> embed{};
  std::array<float, kSpeakers> prob{};
};

class History {
  std::vector<Sample> past_, recent_;
  Sample silence_;
  bool compressed_ = false;

  // Choose speech frames in speaker/arrival order. One learned silence
  // frame per speaker is mandatory, unused positions also carry silence.
  void compress() {
    struct Rank {
      float score;
      size_t sequence;
    };
    std::vector<Rank> all;
    constexpr float inf = std::numeric_limits<float>::infinity();
    const size_t n = past_.size();
    const float boost = std::log(2.f);
    for (size_t k = 0; k < kSpeakers; ++k) {
      std::vector<Rank> ranks;
      size_t positive = 0;
      for (size_t i = 0; i < n; ++i) {
        const auto &p = past_[i].prob;
        if (p[k] <= .5f)
          continue;
        float score = std::log(p[k]) + boost;
        for (size_t j = 0; j < kSpeakers; ++j)
          if (j != k)
            score += std::log(std::max(1.f - p[j], .25f));
        positive += score > 0.f;
        ranks.push_back({score, k * (n + 1) + i});
      }
      for (auto &r : ranks) {
        if (positive >= 16 && r.score <= 0.f)
          r.score = -inf;
        if (r.sequence % (n + 1) >= kCache)
          r.score += .05f;
      }
      auto higher = [](const Rank &a, const Rank &b) { return a.score > b.score; };
      std::stable_sort(ranks.begin(), ranks.end(), higher);
      for (size_t i = 0; i < ranks.size(); ++i) {
        Rank r = ranks[i];
        if (!std::isfinite(r.score))
          continue;
        r.score += i < 24 ? 3 * boost : (i < 48 ? boost : 0.f);
        all.push_back(r);
      }
      all.push_back({inf, k * (n + 1) + n});
    }
    std::stable_sort(all.begin(), all.end(),
                     [](const Rank &a, const Rank &b) { return a.score > b.score; });
    if (all.size() > kCache)
      all.resize(kCache);
    std::sort(all.begin(), all.end(),
              [](const Rank &a, const Rank &b) { return a.sequence < b.sequence; });
    std::vector<Sample> next(kCache, silence_);
    for (size_t i = 0; i < all.size(); ++i) {
      const size_t index = all[i].sequence % (n + 1);
      if (index < n)
        next[i] = past_[index];
    }
    past_ = std::move(next);
    compressed_ = true;
  }

public:
  explicit History(const Floats &silence) {
    if (silence.size() != kDim)
      throw std::runtime_error("bad silence embedding");
    std::copy(silence.begin(), silence.end(), silence_.embed.begin());
  }

  size_t size() const { return past_.size() + recent_.size(); }

  Floats embeddings() const {
    Floats out;
    out.reserve(size() * kDim);
    for (auto seq : {&past_, &recent_})
      for (const Sample &v : *seq)
        out.insert(out.end(), v.embed.begin(), v.embed.end());
    return out;
  }

  void update(const Floats &chunk, const Floats &prob, size_t count) {
    if (count > kChunk || chunk.size() < count * kDim ||
        prob.size() < (size() + count) * kSpeakers)
      throw std::runtime_error("bad cache inputs");
    for (size_t i = 0; i < count; ++i) {
      recent_.emplace_back();
      std::copy_n(chunk.data() + i * kDim, kDim, recent_.back().embed.data());
    }
    if (recent_.size() <= kRecent)
      return;
    const size_t start = compressed_ ? past_.size() : 0;
    const size_t keep = past_.size() + kRecent;
    past_.insert(past_.end(), recent_.begin(), recent_.begin() + kRecent);
    recent_.erase(recent_.begin(), recent_.begin() + kRecent);
    for (size_t i = start; i < keep; ++i)
      std::copy_n(prob.data() + i * kSpeakers, kSpeakers, past_[i].prob.data());
    if (past_.size() > kCache)
      compress();
  }
};
} // namespace voxt::diar
