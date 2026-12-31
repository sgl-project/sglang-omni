// SPDX-License-Identifier: Apache-2.0
#include "common/http.h"

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace omni_server {

namespace {

// The most one disconnect check reads of what a client sent after its request,
// so a client that keeps sending cannot hold the check.
constexpr size_t kMaxUnreadBytesPerCheck = 64 * 1024;

// Note (Felix Jing): civetweb's mg_read never answers Expect: 100-continue.
// Note (XXXXRT666): an HTTP/1.0 client cannot read a 100 response.
void SendContinueIfExpected(mg_connection *connection) {
  const char *expect = mg_get_header(connection, "Expect");
  if (expect != nullptr && mg_strcasecmp(expect, "100-continue") == 0 &&
      std::strcmp(mg_get_request_info(connection)->http_version, "1.0") != 0) {
    mg_printf(connection, "HTTP/1.1 100 Continue\r\n\r\n");
  } else {
  }
}

} // namespace

Json FieldOr(const Json &body, const char *name, Json fallback) {
  const auto found = body.find(name);
  if (found == body.end() || found->is_null()) {
    return fallback;
  } else {
    return *found;
  }
}

void WriteResponse(mg_connection *connection, int status,
                   const std::string &reason, const std::string &content_type,
                   const std::string &body) {
  mg_printf(connection,
            "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: "
            "%zu\r\nConnection: close\r\n\r\n",
            status, reason.c_str(), content_type.c_str(), body.size());
  mg_write(connection, body.data(), body.size());
}

int WriteJson(mg_connection *connection, int status, const Json &body) {
  WriteResponse(connection, status,
                mg_get_response_code_text(connection, status),
                "application/json", body.dump());
  return status;
}

int BadRequest(mg_connection *connection, const std::string &detail) {
  return WriteJson(connection, 400, {{"detail", detail}});
}

std::string ReadBody(mg_connection *connection) {
  SendContinueIfExpected(connection);
  std::string body;
  char buffer[65536];
  int read = 0;
  while ((read = mg_read(connection, buffer, sizeof(buffer))) > 0) {
    body.append(buffer, static_cast<size_t>(read));
  }
  return body;
}

std::optional<std::string> ReadBody(mg_connection *connection,
                                    size_t max_bytes) {
  const auto too_large = [&]() -> std::optional<std::string> {
    WriteJson(connection, 413,
              {{"detail", "request body must be at most " +
                              std::to_string(max_bytes) + " bytes"}});
    return std::nullopt;
  };
  // Note (Minyi Tang): civetweb reports -1 for a body without a length, such
  // as a chunked one, which is then cut off as it is read.
  const long long content_length =
      mg_get_request_info(connection)->content_length;
  if (content_length > 0 &&
      static_cast<unsigned long long>(content_length) > max_bytes) {
    return too_large();
  } else {
  }
  SendContinueIfExpected(connection);
  std::string body;
  char buffer[65536];
  int read = 0;
  while ((read = mg_read(connection, buffer, sizeof(buffer))) > 0) {
    if (static_cast<size_t>(read) > max_bytes - body.size()) {
      return too_large();
    } else {
    }
    body.append(buffer, static_cast<size_t>(read));
  }
  return body;
}

std::string EncodeBase64(const std::string &bytes) {
  std::string base64(4 * ((bytes.size() + 2) / 3) + 1, '\0');
  size_t base64_length = base64.size();
  mg_base64_encode(reinterpret_cast<const unsigned char *>(bytes.data()),
                   bytes.size(), base64.data(), &base64_length);
  // Note (XXXXRT666): civetweb counts the terminating NUL it writes.
  base64.resize(base64_length - 1);
  return base64;
}

bool IsPost(mg_connection *connection) {
  return std::strcmp(mg_get_request_info(connection)->request_method, "POST") ==
         0;
}

// The socket civetweb accepted for connection's client, found by the client's
// address and port since civetweb does not expose it, or -1.
int ClientSocket(const mg_connection *connection) {
#ifdef _WIN32
  // Note (Jiaxin Deng): Windows has no /dev/fd to find the socket by, so a
  // request is served without watching its client.
  (void)connection;
  return -1;
#else
  const mg_request_info *request_info = mg_get_request_info(connection);
  // Note (Minyi Tang): a listing that fails, as it does in a process out of
  // descriptors, ends the search, and the request is then served without
  // watching its client. Nothing here throws, since an exception would unwind
  // through civetweb's C callback and terminate the server.
  std::error_code listing_error;
  for (std::filesystem::directory_iterator listing("/dev/fd", listing_error);
       !listing_error && listing != std::filesystem::directory_iterator();
       listing.increment(listing_error)) {
    const std::string name = listing->path().filename().string();
    int file_descriptor = -1;
    const auto [parse_end, parse_error] = std::from_chars(
        name.data(), name.data() + name.size(), file_descriptor);
    if (parse_error != std::errc() || parse_end != name.data() + name.size()) {
      continue;
    } else {
    }
    sockaddr_storage peer{};
    socklen_t peer_size = sizeof(peer);
    char address[INET6_ADDRSTRLEN] = "";
    int port = -1;
    if (getpeername(file_descriptor, reinterpret_cast<sockaddr *>(&peer),
                    &peer_size) != 0) {
      continue;
    } else if (peer.ss_family == AF_INET) {
      const auto *ipv4 = reinterpret_cast<const sockaddr_in *>(&peer);
      inet_ntop(AF_INET, &ipv4->sin_addr, address, sizeof(address));
      port = ntohs(ipv4->sin_port);
    } else if (peer.ss_family == AF_INET6) {
      const auto *ipv6 = reinterpret_cast<const sockaddr_in6 *>(&peer);
      inet_ntop(AF_INET6, &ipv6->sin6_addr, address, sizeof(address));
      port = ntohs(ipv6->sin6_port);
    } else {
    }
    if (port == request_info->remote_port &&
        request_info->remote_addr == std::string(address)) {
      return file_descriptor;
    } else {
    }
  }
  return -1;
#endif
}

// Whether the client of client_socket closed it, which its socket shows by
// reading as ended or failing.
// Note (Minyi Tang): civetweb keeps no connection alive, so it never serves
// what a client sends after its request; that is read and dropped here, since
// bytes left unread would hide the end of the socket from every later check.
// Note (Minyi Tang): a client that only shuts down its sending side also reads
// as ended and is treated as gone, as uvicorn treats it for the CUDA server.
// TCP tells the two apart only once something is written to the socket.
bool ClientLeft(int client_socket) {
  if (client_socket < 0) {
    return false;
  } else {
  }
#ifdef _WIN32
  return false;
#else
  std::array<char, 4096> unread{};
  size_t dropped_bytes = 0;
  while (dropped_bytes < kMaxUnreadBytesPerCheck) {
    const ssize_t received =
        recv(client_socket, unread.data(), unread.size(), MSG_DONTWAIT);
    if (received == 0) {
      return true;
    } else if (received < 0) {
      return errno != EAGAIN && errno != EINTR;
    } else {
      dropped_bytes += static_cast<size_t>(received);
    }
  }
  return false;
#endif
}

std::optional<std::string>
Field(const std::map<std::string, omni_common::FormField> &form,
      const std::string &name) {
  const auto found = form.find(name);
  if (found == form.end()) {
    return std::nullopt;
  } else {
    return found->second.value;
  }
}

bool SendWebSocketText(mg_connection *connection, const std::string &text) {
  mg_lock_connection(connection);
  const int written = mg_websocket_write(connection, MG_WEBSOCKET_OPCODE_TEXT,
                                         text.data(), text.size());
  mg_unlock_connection(connection);
  return written > 0;
}

} // namespace omni_server
