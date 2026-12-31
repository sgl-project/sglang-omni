// SPDX-License-Identifier: Apache-2.0
// HTTP helpers shared by the native server's services (civetweb).
#pragma once

#include <chrono>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

#include "civetweb.h"
#include "common/form.h"
#include "nlohmann/json.hpp"

namespace omni_server {

using Json = nlohmann::ordered_json;

// The deepest nesting ParseJson accepts.
constexpr int kMaxJsonDepth = 32;
// text parsed, or std::invalid_argument when nested deeper than kMaxJsonDepth.
template <typename JsonType> JsonType ParseJson(const std::string &text) {
  bool too_deep = false;
  JsonType parsed = JsonType::parse(
      text, [&too_deep](int depth, typename JsonType::parse_event_t event,
                        JsonType &) {
        too_deep =
            too_deep || (depth >= kMaxJsonDepth &&
                         (event == JsonType::parse_event_t::object_start ||
                          event == JsonType::parse_event_t::array_start));
        return !too_deep;
      });
  if (too_deep) {
    throw std::invalid_argument("JSON must be nested at most " +
                                std::to_string(kMaxJsonDepth) + " levels deep");
  } else {
    return parsed;
  }
}

// body's field, or fallback when it is missing or null.
Json FieldOr(const Json &body, const char *name, Json fallback);

void WriteResponse(mg_connection *connection, int status,
                   const std::string &reason, const std::string &content_type,
                   const std::string &body);
int WriteJson(mg_connection *connection, int status, const Json &body);
int BadRequest(mg_connection *connection, const std::string &detail);
// Writes one WebSocket text frame under the connection's lock; false once
// the socket is gone.
bool SendWebSocketText(mg_connection *connection, const std::string &text);
std::string ReadBody(mg_connection *connection);
// The request's body, or nullopt once it is longer than max_bytes, which is
// then answered with 413 without reading further; civetweb drops the rest of
// the body after the handler returns, so the client still gets the answer.
std::optional<std::string> ReadBody(mg_connection *connection,
                                    size_t max_bytes);
bool IsPost(mg_connection *connection);
std::string EncodeBase64(const std::string &bytes);

// As often as the CUDA server checks whether a speech client disconnected.
constexpr auto kClientPollInterval = std::chrono::milliseconds(50);
// The status civetweb logs for a request whose client left before its answer.
constexpr int kClientLeftStatus = 499;
// The socket civetweb accepted for connection's client, found by the client's
// address and port since civetweb does not expose it, or -1. Never throws.
int ClientSocket(const mg_connection *connection);
// Whether the client of client_socket, which may be -1, closed it.
bool ClientLeft(int client_socket);
std::optional<std::string>
Field(const std::map<std::string, omni_common::FormField> &form,
      const std::string &name);

} // namespace omni_server
