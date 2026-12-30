// SPDX-License-Identifier: Apache-2.0
#include "common/sampling.h"

#include <limits>

namespace omni_common {

namespace mx = mlx::core;

mx::array SampleToken(const mx::array &last_logits,
                      const SamplerConfig &sampler, const mx::array &noise) {
  if (sampler.temperature <= 0.0f) {
    return mx::astype(mx::argmax(last_logits, -1, true), mx::int32);
  } else {
  }
  const mx::array negative_infinity =
      mx::array(-std::numeric_limits<float>::infinity());
  mx::array logits = mx::astype(last_logits, mx::float32);
  if (sampler.temperature != 1.0f) {
    logits = mx::multiply(logits, mx::array(1.0f / sampler.temperature));
  } else {
  }
  const int vocabulary_size = logits.shape(-1);
  if (sampler.top_k > 0 && sampler.top_k < vocabulary_size) {
    const int kth = vocabulary_size - sampler.top_k;
    const mx::array threshold =
        mx::slice(mx::partition(logits, kth, -1), {0, kth}, {1, kth + 1});
    logits = mx::where(mx::less(logits, threshold), negative_infinity, logits);
  } else {
  }
  if (sampler.top_p > 0.0f && sampler.top_p < 1.0f) {
    const mx::array log_probabilities =
        mx::subtract(logits, mx::logsumexp(logits, -1, true));
    const mx::array sorted_ids = mx::argsort(log_probabilities, -1);
    const mx::array cumulative = mx::cumsum(
        mx::take_along_axis(mx::exp(log_probabilities), sorted_ids, -1), -1);
    const mx::array inverse_ids = mx::put_along_axis(
        mx::zeros_like(sorted_ids), sorted_ids,
        mx::reshape(mx::arange(vocabulary_size, sorted_ids.dtype()),
                    {1, vocabulary_size}),
        -1);
    // Note (Jiaxin Deng): the likeliest token always stays, as CUDA's sampler
    // keeps it, even where 1 - top_p rounds to 1.
    const mx::array kept = mx::logical_or(
        mx::greater(mx::take_along_axis(cumulative, inverse_ids, -1),
                    mx::array(1.0f - sampler.top_p)),
        mx::equal(log_probabilities, mx::max(log_probabilities, -1, true)));
    logits = mx::where(kept, logits, negative_infinity);
  } else {
  }
  return mx::astype(mx::argmax(mx::add(logits, noise), -1, true), mx::int32);
}

} // namespace omni_common
