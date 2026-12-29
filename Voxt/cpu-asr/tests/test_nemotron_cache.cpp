#include "nemotron_cache.hpp"
#include <iostream>

using namespace voxt::diar;

int main() {
  for (bool silent : {true, false}) {
    History history(Floats(kDim, -1.f));
    for (size_t step = 0; step < 120; ++step) {
      Floats frames(kChunk * kDim, 1.f);
      Floats prob((history.size() + kChunk + kAhead) * kSpeakers);
      if (!silent) {
        for (size_t i = 0; i < prob.size() / kSpeakers; ++i)
          prob[i * kSpeakers + (i % kSpeakers)] = .92f;
      }
      history.update(frames, prob, kChunk);
      auto stored = history.embeddings();
      if (history.size() > kCache + kRecent || stored.size() != history.size() * kDim)
        return 1;
      if (step < 29 && history.size() != (step + 1) * kChunk)
        return 2;
      if (step > 50) {
        const size_t slots = std::count(stored.begin(), stored.begin() + kCache * kDim, -1.f);
        if (slots != (silent ? kCache : kSpeakers) * kDim)
          return 3;
      }
    }
  }
  try {
    History h(Floats(kDim, 0.f));
    h.update({}, {}, 1);
    return 4;
  } catch (const std::runtime_error &) {
    std::cout << "cache and short-output checks passed\n";
  }
}
