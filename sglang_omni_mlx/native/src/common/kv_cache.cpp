// SPDX-License-Identifier: Apache-2.0
#include "common/kv_cache.h"

#include <cassert>
#include <stdexcept>

namespace omni_common {

namespace mx = mlx::core;

KVCache::KVCache(int window_size) : window_size_(window_size) {
  if (window_size_ == 0 || window_size_ < -1) {
    throw std::invalid_argument(
        "KVCache window_size must be positive or -1 for unbounded cache");
  } else {
  }
}

std::vector<mx::array> KVCache::Arrays() const {
  if (keys_.has_value()) {
    return {*keys_, *values_};
  } else {
    return {};
  }
}

std::pair<mx::array, mx::array>
KVCache::UpdateAndFetch(const mx::array &keys, const mx::array &values) {
  const int new_token_count = keys.shape(2);
  const auto positions = [](const mx::array &heads, int token_count) {
    return mx::Shape{heads.shape(0), heads.shape(1), token_count,
                     heads.shape(3)};
  };
  if (window_size_ > 0) {
    const mx::array full_keys =
        keys_.has_value() ? mx::concatenate({*keys_, keys}, 2) : keys;
    const mx::array full_values =
        values_.has_value() ? mx::concatenate({*values_, values}, 2) : values;
    offset_ += new_token_count;
    const int keep_count = window_size_ - 1;
    if (keep_count > 0) {
      const int total = full_keys.shape(2);
      if (total > keep_count) {
        const int start = total - keep_count;
        keys_ =
            mx::slice(full_keys, {0, 0, start, 0}, positions(full_keys, total));
        values_ = mx::slice(full_values, {0, 0, start, 0},
                            positions(full_values, total));
      } else {
        keys_ = full_keys;
        values_ = full_values;
      }
    } else {
      keys_.reset();
      values_.reset();
    }
    return {full_keys, full_values};
  } else {
  }
  if (!keys_.has_value() || offset_ + new_token_count > keys_->shape(2)) {
    const int grown_token_count = (new_token_count + kKvCacheStepTokens - 1) /
                                  kKvCacheStepTokens * kKvCacheStepTokens;
    const mx::array extra_keys =
        mx::zeros(positions(keys, grown_token_count), keys.dtype());
    const mx::array extra_values =
        mx::zeros(positions(values, grown_token_count), values.dtype());
    if (!keys_.has_value()) {
      keys_ = extra_keys;
      values_ = extra_values;
    } else {
      keys_ = mx::concatenate(
          {mx::slice(*keys_, {0, 0, 0, 0}, positions(*keys_, offset_)),
           extra_keys},
          2);
      values_ = mx::concatenate(
          {mx::slice(*values_, {0, 0, 0, 0}, positions(*values_, offset_)),
           extra_values},
          2);
    }
  } else {
  }
  const mx::Shape start = {0, 0, offset_, 0};
  keys_ = mx::slice_update(*keys_, keys, start,
                           positions(keys, offset_ + new_token_count));
  values_ = mx::slice_update(*values_, values, start,
                             positions(values, offset_ + new_token_count));
  offset_ += new_token_count;
  return {mx::slice(*keys_, {0, 0, 0, 0}, positions(*keys_, offset_)),
          mx::slice(*values_, {0, 0, 0, 0}, positions(*values_, offset_))};
}

void KVCache::KeepRows(const mx::array &rows) {
  if (keys_.has_value()) {
    keys_ = mx::take(*keys_, rows, 0);
    values_ = mx::take(*values_, rows, 0);
  } else {
  }
}

void KVCache::Trim(int token_count) {
  assert(window_size_ < 0);
  assert(token_count <= offset_);
  offset_ -= token_count;
}

void KVCache::DropOldest(int token_count) {
  assert(window_size_ < 0);
  assert(token_count <= offset_);
  if (token_count > 0) {
    const mx::Shape start = {0, 0, token_count, 0};
    keys_ = mx::slice(*keys_, start, keys_->shape());
    values_ = mx::slice(*values_, start, values_->shape());
    offset_ -= token_count;
  } else {
  }
}

std::pair<mx::array, mx::array> KVCache::Filled() const {
  assert(keys_.has_value());
  if (window_size_ > 0) {
    return {*keys_, *values_};
  } else {
    const mx::Shape stop = {keys_->shape(0), keys_->shape(1), offset_,
                            keys_->shape(3)};
    return {mx::slice(*keys_, {0, 0, 0, 0}, stop),
            mx::slice(*values_, {0, 0, 0, 0}, stop)};
  }
}

void KeepCacheRows(std::vector<DecoderLayerCache> &caches,
                   const mx::array &rows) {
  for (auto &cache : caches) {
    cache.self_attention.KeepRows(rows);
    if (cache.cross_keys.has_value()) {
      cache.cross_keys = mx::take(*cache.cross_keys, rows, 0);
      cache.cross_values = mx::take(*cache.cross_values, rows, 0);
    } else {
    }
  }
}

} // namespace omni_common
