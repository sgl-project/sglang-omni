// SPDX-License-Identifier: Apache-2.0
// The encoded form of the latest few reference recordings, so a voice cloned
// again skips its encoder.
#pragma once

#include <CommonCrypto/CommonDigest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace omni_common {

// The bytes of values, as a part of a ReferenceKey.
template <typename Value>
std::string_view BytesOf(const std::vector<Value> &values) {
  return {reinterpret_cast<const char *>(values.data()),
          values.size() * sizeof(Value)};
}

// The SHA-256 of parts, each prefixed by its length so bytes moved from one
// part to the next give another key.
inline std::string ReferenceKey(const std::vector<std::string_view> &parts) {
  CC_SHA256_CTX digest;
  CC_SHA256_Init(&digest);
  for (const std::string_view part : parts) {
    const uint64_t byte_count = part.size();
    CC_SHA256_Update(&digest, &byte_count, sizeof(byte_count));
    CC_SHA256_Update(&digest, part.data(), static_cast<CC_LONG>(byte_count));
  }
  std::string reference_key(CC_SHA256_DIGEST_LENGTH, '\0');
  CC_SHA256_Final(reinterpret_cast<unsigned char *>(reference_key.data()),
                  &digest);
  return reference_key;
}

// Least-recently-used encodings by reference key, for a server's one worker
// thread. An encode that throws caches nothing.
template <typename Encoded> class ReferenceCache {
public:
  explicit ReferenceCache(size_t capacity) : capacity_(capacity) {}

  // The encoding of reference_key, made by encode when it is not cached.
  Encoded Get(const std::string &reference_key,
              const std::function<Encoded()> &encode) {
    for (auto cached = entries_.begin(); cached != entries_.end(); ++cached) {
      if (cached->first == reference_key) {
        entries_.splice(entries_.begin(), entries_, cached);
        return entries_.front().second;
      } else {
      }
    }
    entries_.emplace_front(reference_key, encode());
    if (entries_.size() > capacity_) {
      entries_.pop_back();
    } else {
    }
    return entries_.front().second;
  }

private:
  const size_t capacity_;
  // Most recently used first.
  std::list<std::pair<std::string, Encoded>> entries_;
};

} // namespace omni_common
