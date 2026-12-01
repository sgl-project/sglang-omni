// SPDX-License-Identifier: Apache-2.0
// The HTTP Final path of qwen3_asr_server.cpp, kept out of the server's model
// setup so a checkpoint-free test can drive its direct, reused and batch
// wiring and its timing records.
#pragma once

#include <memory>
#include <vector>

#include "common/worker.h"
#include "qwen3_asr/realtime.h"

namespace qwen3_asr {

// One HTTP Final decode's timing record, null unless profiling is on.
std::shared_ptr<RealtimeDecodeTiming>
NewHTTPDecodeTiming(const RealtimeSettings &settings, int audio_sample_count);

// The worker request for an HTTP Final: one that reuses a live session's
// state, one the batch runner may decode with others, or a direct decode.
omni_server::Transcription
PrepareHTTPFinalDecode(const Qwen3ASRTranscriber &transcriber,
                       const RealtimeSettings &settings,
                       std::vector<float> samples, TranscriptionOptions options,
                       FinalReuse final_reuse, bool guess_auto_language);

} // namespace qwen3_asr
