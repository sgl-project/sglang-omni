// SPDX-License-Identifier: Apache-2.0
// /v1/realtime for AmphionLive: client events in, the session's text, speech
// and function calls out.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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

// talker is null for a server that only writes its replies.
nlohmann::json Capabilities(const qwen3_tts::StreamingTtsEngine *talker);

class AmphionLiveRealtimeSession : public omni_server::RealtimeConnection {
public:
  // talker is null for a server that only writes its replies; is_active is
  // the server's one session slot.
  AmphionLiveRealtimeSession(const AmphionLiveEngine &engine,
                             const qwen3_tts::StreamingTtsEngine *talker,
                             omni_server::TranscriptionWorker &worker,
                             omni_common::GpuTurnGate &gpu_gate,
                             std::atomic<bool> &is_active, Sender sender);
  ~AmphionLiveRealtimeSession() override;

  bool Handle(const nlohmann::json &message) override;
  void Close() override;

private:
  struct Settings {
    std::string instructions;
    std::string mode;
    std::string prompt_language;
    std::string voice; // empty for the default one
  };
  struct Response {
    std::string id;
    std::string item_id;
    std::optional<int> reply_id; // none for a call outside a reply
    std::string transcript;
    int call_count = 0;
    bool has_audio = false;
    // Set once the text has ended, to why it did.
    std::optional<std::string> text_end;
    std::optional<qwen3_tts::SpeechEnd> speech_end;
  };

  bool UpdateSession(const nlohmann::json &message);
  bool AppendAudio(const nlohmann::json &message);
  bool CreateItem(const nlohmann::json &message);
  bool EndAudio(const nlohmann::json &message);
  bool CancelResponse();
  bool CloseSession(const nlohmann::json &message);

  // The settings a session.update asks for; throws std::invalid_argument.
  Settings ReadSettings(const nlohmann::json &message) const;
  // Runs work on the thread that owns the models and waits for it; false
  // once a failure has been reported to the client.
  bool RunOnWorker(const std::function<void()> &work);
  // Steps the first pending block, padded with silence at the end.
  bool StepPendingBlock(bool is_end);

  void SendEvent(const char *type, const nlohmann::json &fields);
  // As SendEvent, for the answer to message.
  void SendAnswer(const char *type, nlohmann::json fields,
                  const nlohmann::json &message);
  void SendRequestError(const char *code, const std::string &message);
  double AcceptedMs() const;
  double PaddingMs() const;

  void HandleFrame(const FrameResult &frame);
  void HandleSpeech(const qwen3_tts::SpeechChunk &chunk);
  // The rest run under response_mutex_.
  void OpenResponse(std::optional<int> reply_id);
  void SendToolCall(const ParsedToolCall &call);
  // Closes the response if its text, and its speech if any, have ended.
  void CloseEndedResponse();
  void CloseResponse(const std::string &status, const std::string &reason);

  const AmphionLiveEngine &engine_;
  const qwen3_tts::StreamingTtsEngine *const talker_engine_;
  omni_server::TranscriptionWorker &worker_;
  omni_common::GpuTurnGate &gpu_gate_;
  omni_server::SingleSessionSlot session_slot_;
  std::unique_ptr<AmphionLiveSession> session_;

  bool has_ended_ = false;
  bool context_exhausted_ = false;
  int64_t accepted_samples_ = 0;
  int unit_count_ = 0;
  // Less than a block between events; the session has heard the first
  // fed_count_ samples.
  std::vector<float> pending_samples_;
  int fed_count_ = 0;
  std::chrono::steady_clock::time_point next_block_due_;

  std::mutex response_mutex_;
  std::optional<Response> response_;
  int response_count_ = 0;
  std::set<std::string> unanswered_call_ids_;

  // Last, so that its thread ends before what its callbacks use.
  std::unique_ptr<qwen3_tts::StreamingTtsSession> talker_;
};

} // namespace amphionlive
