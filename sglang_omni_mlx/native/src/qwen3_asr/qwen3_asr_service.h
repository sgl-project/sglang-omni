// SPDX-License-Identifier: Apache-2.0
// Qwen3-ASR as a kind of asr_service: OpenAI-style transcriptions, with the
// realtime API on /v1/realtime.
#pragma once

#include "common/asr_service.h"
#include "common/draft_options.h"

namespace qwen3_asr {

struct ServerOptions {
  int decode_interval_ms = 1000;
  int first_decode_ms = 100;
  double max_segment_seconds = 30.0;
  long long cache_limit_mb = -1;
  int max_batch = 1;
  omni_common::DraftOptions draft;
};

// The kind, whose flags set options; options must outlive it.
asr_service::ServedKind QwenServedKind(ServerOptions &options);

} // namespace qwen3_asr
