// SPDX-License-Identifier: Apache-2.0
// The reference cache CosyVoice3, Fish S2-Pro and Drama 3 keep encoded voices
// in: keys, hits, promotion and least-recently-used eviction, counting encoder
// calls. No checkpoint; run by mac-ci's native job.
#include "common/reference_cache.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

void TestKeys() {
  const std::vector<float> samples = {0.1f, 0.2f, 0.3f};
  const std::string reference_key =
      omni_common::ReferenceKey({omni_common::BytesOf(samples), "ab", "c"});
  Require(reference_key == omni_common::ReferenceKey(
                               {omni_common::BytesOf(samples), "ab", "c"}),
          "equal parts must give equal keys");
  std::vector<float> changed = samples;
  changed.back() = 0.25f;
  Require(reference_key != omni_common::ReferenceKey(
                               {omni_common::BytesOf(changed), "ab", "c"}),
          "a change to the last sample must change the key");
  Require(reference_key != omni_common::ReferenceKey(
                               {omni_common::BytesOf(samples), "a", "bc"}),
          "a byte moved between parts must change the key");
}

void TestHitsPromoteAndTheLeastRecentlyUsedIsEvicted() {
  omni_common::ReferenceCache<std::string> cache(2);
  int encoder_calls = 0;
  const auto get = [&](const std::string &reference_key) {
    return cache.Get(reference_key, [&] {
      ++encoder_calls;
      return "codes of " + reference_key;
    });
  };
  Require(get("a") == "codes of a" && get("b") == "codes of b",
          "a miss must return its encoder's codes");
  Require(encoder_calls == 2, "two references must be encoded");
  Require(get("a") == "codes of a" && encoder_calls == 2,
          "a hit must return its codes without its encoder");
  get("c");
  Require(get("a") == "codes of a" && encoder_calls == 3,
          "a reference used again must outlive one used before it");
  Require(get("b") == "codes of b" && encoder_calls == 4,
          "the least recently used reference must have been evicted");
}

void TestAFailedEncodeCachesNothing() {
  omni_common::ReferenceCache<std::string> cache(2);
  bool threw = false;
  try {
    cache.Get("a", []() -> std::string {
      throw std::invalid_argument("reference audio gives no speech tokens");
    });
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  Require(threw, "an encoder's error must reach the caller");
  Require(cache.Get("a", [] { return std::string("codes"); }) == "codes",
          "a failed encode must not be cached");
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
