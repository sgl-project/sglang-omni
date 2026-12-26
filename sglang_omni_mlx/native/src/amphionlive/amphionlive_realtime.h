// SPDX-License-Identifier: Apache-2.0
// Native /v1/realtime WebSocket handler and capabilities for AmphionLive-1.0.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_session.h"
#include "common/gpu_turn_gate.h"
#include "common/realtime_connection.h"
#include "common/realtime_duplex.h"
#include "common/worker.h"
#include "nlohmann/json.hpp"
#include "qwen3_tts/qwen3_tts_stream.h"

namespace amphionlive {

nlohmann::json Capabilities(int output_sample_rate,
                            const std::string &talker_backend,
                            const std::vector<std::string> &voices = {});

class AmphionLiveRealtimeSession : public omni_server::RealtimeConnection {
public:
  AmphionLiveRealtimeSession(const AmphionLiveEngine &engine,
                             const qwen3_tts::StreamingTtsEngine &talker,
                             omni_server::TranscriptionWorker &worker,
                             omni_common::GpuTurnGate *shared_gpu_gate,
                             std::atomic<bool> *active_session_flag,
                             Sender sender);
  ~AmphionLiveRealtimeSession() override;

  bool Handle(const nlohmann::json &message) override;
  void Close() override;

private:
  void RunOnWorker(std::function<void()> fn);
  void SendEvent(const char *type, const nlohmann::json &fields);
  double AcceptedEndMs() const;
  double PaddingMs() const;
  void SendUnitDone(double duration_ms);
  void HandleFrameResult(const FrameResult &frame);
  void OpenResponse(std::optional<int> reply_id);
  void CloseResponse(const std::string &status, const std::string &reason,
                     const std::string &final_text);
  void OnTalkerAudio(const qwen3_tts::StreamingAudioChunk &chunk);

  const AmphionLiveEngine &engine_;
  const qwen3_tts::StreamingTtsEngine &talker_engine_;
  omni_server::TranscriptionWorker &worker_;
  omni_common::GpuTurnGate *gpu_gate_ = nullptr;
  omni_server::SingleSessionSlot session_slot_;

  std::unique_ptr<AmphionLiveSession> session_;

  bool started_ = false;
  bool ended_ = false;
  bool context_exhausted_ = false;
  int64_t accepted_input_samples_ = 0;
  int unit_count_ = 0;
  std::vector<float> pending_samples_;
  size_t fed_to_perception_ = 0;
  std::chrono::steady_clock::time_point next_block_deadline_ =
      std::chrono::steady_clock::time_point::min();

  std::mutex response_mutex_;
  std::string response_id_;
  std::string item_id_;
  int response_serial_ = 0;
  int response_call_count_ = 0;
  std::string transcript_;
  bool has_audio_ = false;
  std::optional<int> pending_close_reply_id_;
  std::string pending_close_status_;
  std::string pending_close_reason_;
  std::string pending_close_text_;
  std::set<int> finished_talker_reply_ids_;
  std::set<std::string> unanswered_call_ids_;

  // Declared LAST so its worker thread joins BEFORE response_mutex_, session_,
  // and callback-accessed state are destroyed.
  std::unique_ptr<qwen3_tts::StreamingTtsSession> talker_;
};

} // namespace amphionlive
