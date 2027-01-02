// SPDX-License-Identifier: Apache-2.0
// The /v1/realtime events the full-duplex servers share, as
// sglang_omni/serve/realtime/events.py builds them, and their one-session slot.
#pragma once

#include <atomic>
#include <string>
#include <utility>

#include "nlohmann/json.hpp"

namespace omni_server {

// Holds the server's one session while a connection has it; a second
// connection fails to acquire it.
class SingleSessionSlot {
public:
  explicit SingleSessionSlot(std::atomic<bool> *active_flag)
      : active_flag_(active_flag) {}
  ~SingleSessionSlot() { Release(); }

  SingleSessionSlot(const SingleSessionSlot &) = delete;
  SingleSessionSlot &operator=(const SingleSessionSlot &) = delete;

  bool TryAcquire();
  void Release();
  bool owned() const { return owned_; }

private:
  std::atomic<bool> *active_flag_ = nullptr;
  bool owned_ = false;
};

// Extracts an optional string field from a JSON object (missing or null ->
// default_value; non-string throws std::invalid_argument).
std::string OptionalStringField(const nlohmann::json &object, const char *key,
                                const std::string &default_value);

// Maps native full-duplex termination reasons (e.g. "yield", "cut",
// "max_patches") to OpenAI Realtime response (status, reason) pairs.
std::pair<std::string, std::string>
NativeTerminalForReason(const std::string &reason);

nlohmann::ordered_json MakeRealtimeEvent(const char *type,
                                         const nlohmann::json &fields);

nlohmann::ordered_json MakeUnitDoneEvent(int unit_index, int unit_ms,
                                         double duration_ms);

nlohmann::ordered_json MakeResponseCreatedEvent(const std::string &response_id);

nlohmann::ordered_json MakeOutputDeltaEvent(const char *type,
                                            const std::string &response_id,
                                            const std::string &item_id,
                                            const std::string &delta);

nlohmann::ordered_json MakeResponseDoneEvent(const std::string &response_id,
                                             const std::string &item_id,
                                             const std::string &status,
                                             const std::string &reason,
                                             const std::string &text,
                                             bool text_only);

} // namespace omni_server
