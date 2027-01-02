// SPDX-License-Identifier: Apache-2.0
#include "common/realtime_duplex.h"

#include <stdexcept>

namespace omni_server {

bool SingleSessionSlot::TryAcquire() {
  if (active_flag_ == nullptr || owned_) {
    return true;
  }
  bool expected = false;
  if (!active_flag_->compare_exchange_strong(expected, true,
                                             std::memory_order_acq_rel)) {
    return false;
  }
  owned_ = true;
  return true;
}

void SingleSessionSlot::Release() {
  if (owned_ && active_flag_ != nullptr) {
    active_flag_->store(false, std::memory_order_release);
  }
  owned_ = false;
}

std::string OptionalStringField(const nlohmann::json &object, const char *key,
                                const std::string &default_value) {
  if (!object.contains(key) || object.at(key).is_null()) {
    return default_value;
  }
  if (!object.at(key).is_string()) {
    throw std::invalid_argument(std::string(key) + " must be a string");
  }
  return object.at(key).get<std::string>();
}

std::pair<std::string, std::string>
NativeTerminalForReason(const std::string &reason) {
  if (reason == "cut" || reason == "next_reply" || reason == "yield" ||
      reason == "max_patches" || reason == "eos_drain_timeout") {
    return {"incomplete", "max_output_tokens"};
  }
  return {"completed", "stop"};
}

nlohmann::ordered_json MakeRealtimeEvent(const char *type,
                                         const nlohmann::json &fields) {
  nlohmann::ordered_json event = {{"type", type}};
  for (auto it = fields.begin(); it != fields.end(); ++it) {
    event[it.key()] = it.value();
  }
  return event;
}

nlohmann::ordered_json MakeUnitDoneEvent(int unit_index, int unit_ms,
                                         double duration_ms) {
  const std::string unit_id = "unit_" + std::to_string(unit_index);
  const double start_ms = static_cast<double>(unit_index) * unit_ms;
  return MakeRealtimeEvent(
      "sglang.unit.done",
      {{"unit_id", unit_id},
       {"sglang",
        {{"media_time",
          {{"t_start_ms", start_ms}, {"duration_ms", duration_ms}}}}}});
}

nlohmann::ordered_json
MakeResponseCreatedEvent(const std::string &response_id) {
  return MakeRealtimeEvent("response.created",
                           {{"response",
                             {{"id", response_id},
                              {"object", "realtime.response"},
                              {"status", "in_progress"},
                              {"output", nlohmann::json::array()}}}});
}

nlohmann::ordered_json MakeOutputDeltaEvent(const char *type,
                                            const std::string &response_id,
                                            const std::string &item_id,
                                            const std::string &delta) {
  return MakeRealtimeEvent(type, {{"response_id", response_id},
                                  {"item_id", item_id},
                                  {"output_index", 0},
                                  {"content_index", 0},
                                  {"delta", delta}});
}

nlohmann::ordered_json MakeResponseDoneEvent(const std::string &response_id,
                                             const std::string &item_id,
                                             const std::string &status,
                                             const std::string &reason,
                                             const std::string &text,
                                             bool text_only) {
  nlohmann::json content = nlohmann::json::array();
  if (text_only) {
    content.push_back({{"type", "output_text"}, {"text", text}});
  } else {
    content.push_back({{"type", "output_audio"}, {"transcript", text}});
  }
  nlohmann::json output = nlohmann::json::array();
  output.push_back({{"id", item_id},
                    {"object", "realtime.item"},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", content}});
  return MakeRealtimeEvent("response.done",
                           {{"response",
                             {{"id", response_id},
                              {"object", "realtime.response"},
                              {"status", status},
                              {"status_details", {{"reason", reason}}},
                              {"output", output},
                              {"usage", nullptr}}}});
}

} // namespace omni_server
