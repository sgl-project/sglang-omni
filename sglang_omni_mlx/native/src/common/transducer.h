// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace omni_common {

// A token that greedy transducer decoding emitted: the encoder frame it was
// emitted on, and how many it moved on by, which only TDT models predict.
struct TransducerToken {
  int id = 0;
  int frame = 0;
  int advanced_frames = 0;
};

} // namespace omni_common
