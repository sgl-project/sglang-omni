// SPDX-License-Identifier: Apache-2.0
// The reference cache CosyVoice3 and Fish S2-Pro keep encoded voices in: keys,
// hits, promotion and least-recently-used eviction, counting encoder calls.
// No checkpoint; run by mac-ci's native job.
#include "common/reference_cache.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

void TestKeys() {
  const std::vector<float> samples_16k = {0.1f, 0.2f, 0.3f};
  const std::vector<float> samples_24k = {0.4f, 0.5f};
  const std::string reference_key =
      omni_common::ReferenceKey({&samples_16k, &samples_24k});
  Require(reference_key ==
              omni_common::ReferenceKey({&samples_16k, &samples_24k}),
          "equal samples must give equal keys");
  std::vector<float> changed_16k = samples_16k;
  changed_16k[1] = 0.25f;
  Require(reference_key !=
              omni_common::ReferenceKey({&changed_16k, &samples_24k}),
          "a change to the first sample vector must change the key");
  std::vector<float> changed_24k = samples_24k;
  changed_24k[0] = 0.45f;
  Require(reference_key !=
              omni_common::ReferenceKey({&samples_16k, &changed_24k}),
          "a change to the second sample vector must change the key");
  const std::vector<float> shorter_16k = {0.1f, 0.2f};
  const std::vector<float> longer_24k = {0.3f, 0.4f, 0.5f};
  Require(reference_key !=
              omni_common::ReferenceKey({&shorter_16k, &longer_24k}),
          "a sample moved between vectors must change the key");
}

// Codes of one reference, as Fish S2-Pro caches them: [codebooks, frames].
mx::array Codes(int reference) {
  const std::vector<int32_t> values = {reference, reference + 1, reference + 2,
                                       reference + 3};
  return mx::array(values.data(), {2, 2}, mx::int32);
}

bool SameCodes(const mx::array &left, const mx::array &right) {
  return mx::array_equal(left, right).item<bool>();
}

void TestHitsPromoteAndTheLeastRecentlyUsedIsEvicted() {
  omni_common::ReferenceCache<mx::array> cache(4);
  int encoder_calls = 0;
  const auto get = [&](int reference) {
    const std::vector<float> samples(8, static_cast<float>(reference));
    return cache.Get(omni_common::ReferenceKey({&samples}), [&] {
      ++encoder_calls;
      return Codes(reference);
    });
  };
  for (int reference = 0; reference < 4; ++reference) {
    Require(SameCodes(get(reference), Codes(reference)),
            "a miss must return its encoder's codes");
  }
  Require(encoder_calls == 4, "four distinct references must encode 4 times");
  Require(SameCodes(get(0), Codes(0)),
          "a hit must return the codes its miss encoded");
  Require(encoder_calls == 4, "a cached reference must not be encoded again");
  get(4);
  Require(encoder_calls == 5, "a fifth reference must be encoded");
  get(0);
  Require(encoder_calls == 5,
          "a reference revisited before the fifth must stay cached");
  Require(SameCodes(get(1), Codes(1)),
          "an evicted reference must be encoded again to the same codes");
  Require(encoder_calls == 6,
          "the least recently used reference must have been evicted");
  get(4);
  get(3);
  Require(encoder_calls == 6, "the other entries must stay cached");
  get(2);
  Require(encoder_calls == 7,
          "re-encoding an evicted reference must evict the next least used");
}

void TestAFailedEncodeCachesNothing() {
  omni_common::ReferenceCache<mx::array> cache(4);
  const std::vector<float> samples(8, 0.5f);
  const std::string reference_key = omni_common::ReferenceKey({&samples});
  bool threw = false;
  try {
    cache.Get(reference_key, []() -> mx::array {
      throw std::invalid_argument("reference audio gives no speech tokens");
    });
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  Require(threw, "an encoder's error must reach the caller");
  int encoder_calls = 0;
  cache.Get(reference_key, [&] {
    ++encoder_calls;
    return Codes(7);
  });
  Require(encoder_calls == 1, "a failed encode must not be cached");
}

} // namespace

int main() {
  try {
    TestKeys();
    TestHitsPromoteAndTheLeastRecentlyUsedIsEvicted();
    TestAFailedEncodeCachesNothing();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "reference cache: ok\n";
  return 0;
}
