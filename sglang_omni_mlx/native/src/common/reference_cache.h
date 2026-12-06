// SPDX-License-Identifier: Apache-2.0
// The encoded form of the latest few reference recordings, so a voice cloned
// again skips its encoder.
#pragma once

#include <CommonCrypto/CommonDigest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace omni_common {

// The SHA-256 of sample vectors, each prefixed by its length so samples moved
// from one vector to the next give another key.
inline std::string
ReferenceKey(std::initializer_list<const std::vector<float> *> samples) {
  CC_SHA256_CTX digest;
  CC_SHA256_Init(&digest);
  for (const std::vector<float> *vector : samples) {
    const uint64_t sample_count = vector->size();
    CC_SHA256_Update(&digest, &sample_count, sizeof(sample_count));
    CC_SHA256_Update(&digest, vector->data(),
                     static_cast<CC_LONG>(sample_count * sizeof(float)));
  }
  std::string reference_key(CC_SHA256_DIGEST_LENGTH, '\0');
  CC_SHA256_Final(reinterpret_cast<unsigned char *>(reference_key.data()),
                  &digest);
  return reference_key;
}

// Least-recently-used encodings by reference key. One lookup or encode runs at
// a time; an encode that throws caches nothing.
template <typename Encoded> class ReferenceCache {
public:
  explicit ReferenceCache(size_t capacity) : capacity_(capacity) {
    if (capacity == 0) {
      throw std::invalid_argument("a reference cache needs a capacity");
    } else {
    }
  }

  // The encoding of reference_key, made by encode when it is not cached.
  Encoded Get(const std::string &reference_key,
              const std::function<Encoded()> &encode) {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto cached = entries_.begin(); cached != entries_.end(); ++cached) {
      if (cached->first == reference_key) {
        entries_.splice(entries_.begin(), entries_, cached);
        return entries_.front().second;
      } else {
      }
    }
    Encoded encoded = encode();
    entries_.emplace_front(reference_key, encoded);
    while (entries_.size() > capacity_) {
      entries_.pop_back();
    }
    return encoded;
  }

private:
  const size_t capacity_;
  std::mutex mutex_;
  // Most recently used first.
  std::list<std::pair<std::string, Encoded>> entries_;
};

} // namespace omni_common
