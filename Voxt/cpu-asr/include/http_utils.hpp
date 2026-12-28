#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include <process.h>
#include <shellapi.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace cpu_asr_http {

#ifdef _WIN32
using sock_t = SOCKET;
constexpr sock_t kInvalidSock = INVALID_SOCKET;
inline void CloseSock(sock_t s) { closesocket(s); }
inline int GetPid() { return _getpid(); }
struct WinsockGuard {
  bool ok = false;
  WinsockGuard() {
    WSADATA wsa;
    ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
  }
  ~WinsockGuard() {
    if (ok)
      WSACleanup();
  }
};
#else
using sock_t = int;
constexpr sock_t kInvalidSock = -1;
inline void CloseSock(sock_t s) { close(s); }
inline int GetPid() { return static_cast<int>(getpid()); }
struct WinsockGuard {
  bool ok = true;
};
#endif

inline std::string JsonEscape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
  }
  return out;
}

inline std::string LowerAscii(std::string s) {
  for (char &c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

inline bool EndsWith(const std::string &s, const std::string &suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

inline bool Contains(const std::string &s, const std::string &sub) {
  return s.find(sub) != std::string::npos;
}

inline uint16_t ReadLE16(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t ReadLE32(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

struct WavDecodeResult {
  std::vector<float> samples_16k;
};

inline std::vector<float> ResampleTo16k(const std::vector<float> &mono,
                                        uint32_t src_rate) {
  if (mono.empty() || src_rate == 16000)
    return mono;
  const size_t frames = mono.size();
  const size_t out_n = static_cast<size_t>(std::max<int64_t>(
      1, std::llround(static_cast<double>(frames) * 16000.0 / src_rate)));
  std::vector<float> out(out_n, 0.0f);

  // Hann-windowed sinc interpolation with anti-aliasing cutoff when
  // downsampling.
  constexpr double kPi = 3.14159265358979323846;
  constexpr int kHalfWidth = 8;
  const double cutoff = std::min(1.0, 16000.0 / static_cast<double>(src_rate));
  const double support = kHalfWidth / cutoff;

  for (size_t i = 0; i < out_n; ++i) {
    const double center =
        static_cast<double>(i) * static_cast<double>(src_rate) / 16000.0;
    const int64_t lo =
        std::max<int64_t>(0, static_cast<int64_t>(std::ceil(center - support)));
    const int64_t hi =
        std::min<int64_t>(static_cast<int64_t>(frames) - 1,
                          static_cast<int64_t>(std::floor(center + support)));
    double acc = 0.0;
    double wsum = 0.0;
    for (int64_t j = lo; j <= hi; ++j) {
      const double dx = static_cast<double>(j) - center;
      const double t = dx * cutoff;
      const double sinc =
          (std::abs(t) < 1e-8) ? 1.0 : std::sin(kPi * t) / (kPi * t);
      const double u = dx / support;
      const double win = 0.5 * (1.0 + std::cos(kPi * u));
      const double w = sinc * win;
      acc += static_cast<double>(mono[static_cast<size_t>(j)]) * w;
      wsum += w;
    }
    out[i] = wsum > 0.0 ? static_cast<float>(acc / wsum) : 0.0f;
  }
  return out;
}

inline WavDecodeResult DecodeWav(const std::string &bytes) {
  if (bytes.size() < 44 || bytes.compare(0, 4, "RIFF") != 0 ||
      bytes.compare(8, 4, "WAVE") != 0) {
    throw std::invalid_argument("invalid WAV header");
  }
  const uint8_t *data = reinterpret_cast<const uint8_t *>(bytes.data());
  size_t pos = 12;
  uint16_t fmt = 0;
  uint16_t ch = 0;
  uint16_t bits = 0;
  uint32_t sr = 0;
  bool has_fmt = false;
  size_t data_off = 0;
  size_t data_len = 0;

  while (pos + 8 <= bytes.size()) {
    const std::string id(reinterpret_cast<const char *>(data + pos), 4);
    const uint32_t sz = ReadLE32(data + pos + 4);
    pos += 8;
    const size_t avail = std::min<size_t>(sz, bytes.size() - pos);
    if (id == "fmt " && avail >= 16) {
      fmt = ReadLE16(data + pos);
      ch = ReadLE16(data + pos + 2);
      sr = ReadLE32(data + pos + 4);
      bits = ReadLE16(data + pos + 14);
      has_fmt = true;
    } else if (id == "data") {
      data_off = pos;
      data_len = avail;
      break;
    }
    const size_t step = static_cast<size_t>(sz) + (sz & 1U);
    if (step > bytes.size() - pos)
      break;
    pos += step;
  }

  if (!has_fmt || data_off == 0 || ch == 0 || sr == 0) {
    throw std::invalid_argument("missing fmt/data chunk in WAV");
  }
  const size_t bytes_per_sample = bits / 8;
  if (bytes_per_sample == 0 || (fmt != 1 && fmt != 3)) {
    throw std::invalid_argument("unsupported WAV sample encoding");
  }
  const size_t frame_bytes = static_cast<size_t>(ch) * bytes_per_sample;
  const size_t frames = data_len / frame_bytes;
  if (frames == 0)
    return {{}};

  std::vector<float> mono(frames, 0.0f);
  const uint8_t *p = data + data_off;
  for (size_t i = 0; i < frames; ++i) {
    double acc = 0.0;
    for (uint16_t c = 0; c < ch; ++c) {
      const uint8_t *s = p + i * frame_bytes + c * bytes_per_sample;
      if (fmt == 1 && bits == 16) {
        const int16_t v = static_cast<int16_t>(ReadLE16(s));
        acc += static_cast<double>(v) / 32768.0;
      } else if (fmt == 1 && bits == 24) {
        int32_t v = static_cast<int32_t>(s[0]) |
                    (static_cast<int32_t>(s[1]) << 8) |
                    (static_cast<int32_t>(static_cast<int8_t>(s[2])) << 16);
        acc += static_cast<double>(v) / 8388608.0;
      } else if (fmt == 1 && bits == 32) {
        const int32_t v = static_cast<int32_t>(ReadLE32(s));
        acc += static_cast<double>(v) / 2147483648.0;
      } else if (fmt == 3 && bits == 32) {
        const uint32_t u = ReadLE32(s);
        float fv = 0.0f;
        std::memcpy(&fv, &u, 4);
        acc += static_cast<double>(fv);
      } else {
        throw std::invalid_argument("unsupported WAV bit depth");
      }
    }
    mono[i] = static_cast<float>(acc / ch);
  }
  return {ResampleTo16k(mono, sr)};
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::map<std::string, std::string> headers;
  std::string body;
};

inline bool SendAll(sock_t s, const char *data, size_t len) {
  size_t off = 0;
  while (off < len) {
#ifdef _WIN32
    int n = send(s, data + off, static_cast<int>(len - off), 0);
#else
    ssize_t n = send(s, data + off, len - off, 0);
#endif
    if (n <= 0)
      return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

inline bool ReadHttpRequest(sock_t s, HttpRequest &req) {
  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t header_end = std::string::npos;
  while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
#ifdef _WIN32
    int n = recv(s, buf, sizeof(buf), 0);
#else
    ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0)
      return false;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 1048576)
      return false;
  }
  const std::string hdr = raw.substr(0, header_end);
  std::string rest = raw.substr(header_end + 4);

  std::istringstream iss(hdr);
  std::string line;
  if (!std::getline(iss, line))
    return false;
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  {
    std::istringstream rl(line);
    std::string ver;
    rl >> req.method >> req.path >> ver;
    const size_t q = req.path.find('?');
    if (q != std::string::npos)
      req.path.resize(q);
  }
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    const size_t col = line.find(':');
    if (col != std::string::npos) {
      const std::string k = LowerAscii(line.substr(0, col));
      std::string v = line.substr(col + 1);
      size_t l = 0;
      while (l < v.size() && (v[l] == ' ' || v[l] == '\t'))
        ++l;
      req.headers[k] = v.substr(l);
    }
  }

  auto te_it = req.headers.find("transfer-encoding");
  const bool chunked = (te_it != req.headers.end() &&
                        Contains(LowerAscii(te_it->second), "chunked"));
  if (chunked) {
    size_t pos = 0;
    auto ensure_bytes = [&](size_t needed) -> bool {
      while (rest.size() - pos < needed) {
#ifdef _WIN32
        int n = recv(s, buf, sizeof(buf), 0);
#else
        ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0)
          return false;
        rest.append(buf, static_cast<size_t>(n));
      }
      return true;
    };
    while (true) {
      size_t crlf = std::string::npos;
      while ((crlf = rest.find("\r\n", pos)) == std::string::npos) {
        if (!ensure_bytes(rest.size() - pos + 1))
          return false;
      }
      std::string sz_hex = rest.substr(pos, crlf - pos);
      const size_t semi = sz_hex.find(';');
      if (semi != std::string::npos)
        sz_hex.resize(semi);
      const size_t chunk_sz = std::strtoull(sz_hex.c_str(), nullptr, 16);
      pos = crlf + 2;
      if (chunk_sz == 0)
        break;
      if (!ensure_bytes(chunk_sz + 2))
        return false;
      req.body.append(rest, pos, chunk_sz);
      pos += chunk_sz + 2;
    }
  } else {
    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end())
      content_len = std::strtoull(cl_it->second.c_str(), nullptr, 10);
    req.body = std::move(rest);
    while (req.body.size() < content_len) {
#ifdef _WIN32
      int n = recv(s, buf, sizeof(buf), 0);
#else
      ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0)
        break;
      req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len)
      req.body.resize(content_len);
  }
  return true;
}

struct FormPart {
  std::string filename;
  std::string data;
};

inline std::map<std::string, FormPart>
ParseMultipart(const std::string &content_type, const std::string &body) {
  std::map<std::string, FormPart> parts;
  const size_t bpos = LowerAscii(content_type).find("boundary=");
  if (bpos == std::string::npos)
    return parts;
  std::string boundary = content_type.substr(bpos + 9);
  const size_t semi = boundary.find(';');
  if (semi != std::string::npos)
    boundary.resize(semi);
  while (!boundary.empty() &&
         (boundary.front() == '"' || boundary.front() == ' ')) {
    boundary.erase(boundary.begin());
  }
  while (!boundary.empty() &&
         (boundary.back() == '"' || boundary.back() == ' ')) {
    boundary.pop_back();
  }
  const std::string delim = "--" + boundary;
  size_t pos = body.find(delim);
  while (pos != std::string::npos) {
    pos += delim.size();
    if (pos + 2 <= body.size() && body.compare(pos, 2, "--") == 0)
      break;
    if (pos + 2 <= body.size() && body.compare(pos, 2, "\r\n") == 0)
      pos += 2;
    const size_t hend = body.find("\r\n\r\n", pos);
    if (hend == std::string::npos)
      break;
    const std::string phead = body.substr(pos, hend - pos);
    const size_t dstart = hend + 4;
    const size_t next = body.find("\r\n" + delim, dstart);
    if (next == std::string::npos)
      break;
    std::string pdata = body.substr(dstart, next - dstart);

    std::string name;
    std::string fname;
    size_t npos = phead.find("name=\"");
    if (npos != std::string::npos) {
      npos += 6;
      const size_t nend = phead.find('"', npos);
      if (nend != std::string::npos)
        name = phead.substr(npos, nend - npos);
    }
    size_t fpos = phead.find("filename=\"");
    if (fpos != std::string::npos) {
      fpos += 10;
      const size_t fend = phead.find('"', fpos);
      if (fend != std::string::npos)
        fname = phead.substr(fpos, fend - fpos);
    }
    if (!name.empty()) {
      parts[name] = {std::move(fname), std::move(pdata)};
    }
    pos = next;
  }
  return parts;
}

inline void SendHttpJson(sock_t s, int code, const std::string &reason,
                         const std::string &json_body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << code << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json_body;
  const std::string msg = oss.str();
  SendAll(s, msg.data(), msg.size());
}

#ifdef _WIN32
inline std::wstring Utf8ToWide(const std::string &s) {
  if (s.empty())
    return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(),
                                    static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0)
    return {};
  std::wstring out(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &out[0],
                      n);
  return out;
}

inline std::string WideToUtf8(const std::wstring &w) {
  if (w.empty())
    return {};
  const int n =
      WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                          nullptr, 0, nullptr, nullptr);
  if (n <= 0)
    return {};
  std::string out(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &out[0],
                      n, nullptr, nullptr);
  return out;
}

inline std::filesystem::path PathFromUtf8(const std::string &s) {
  return std::filesystem::path(Utf8ToWide(s));
}

inline std::string PathToUtf8(const std::filesystem::path &p) {
  return WideToUtf8(p.wstring());
}

inline std::vector<std::string> GetCommandLineArgsUtf8() {
  int wargc = 0;
  LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
  if (!wargv)
    return {};
  std::vector<std::string> args;
  args.reserve(static_cast<size_t>(wargc));
  for (int i = 0; i < wargc; ++i)
    args.push_back(WideToUtf8(wargv[i]));
  LocalFree(wargv);
  return args;
}
#else
inline std::filesystem::path PathFromUtf8(const std::string &s) {
  return std::filesystem::path(s);
}

inline std::string PathToUtf8(const std::filesystem::path &p) {
  return p.string();
}
#endif

inline std::string ResolveExecutableDir(const char *argv0) {
  namespace fs = std::filesystem;
#ifdef _WIN32
  std::wstring buf(32768, L'\0');
  DWORD n =
      GetModuleFileNameW(nullptr, &buf[0], static_cast<DWORD>(buf.size()));
  if (n > 0 && n < buf.size()) {
    buf.resize(n);
    return PathToUtf8(fs::path(buf).parent_path());
  }
#elif defined(__APPLE__)
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(&buf[0], &sz) == 0) {
      std::error_code ec;
      fs::path p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
      return (ec ? fs::path(buf.c_str()) : p).parent_path().string();
    }
  }
#else
  std::error_code ec;
  fs::path p = fs::read_symlink("/proc/self/exe", ec);
  if (!ec && !p.empty())
    return p.parent_path().string();
#endif
  if (argv0 && *argv0) {
    std::error_code ec;
    fs::path p = PathFromUtf8(argv0);
    if (p.has_parent_path())
      return PathToUtf8(fs::weakly_canonical(p.parent_path(), ec));
  }
  return "";
}

inline std::array<uint8_t, 20> Sha1Digest(const std::string &in) {
  auto rotl = [](uint32_t v, int n) -> uint32_t {
    return (v << n) | (v >> (32 - n));
  };
  std::vector<uint8_t> msg(in.begin(), in.end());
  const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8u;
  msg.push_back(0x80);
  while ((msg.size() % 64) != 56)
    msg.push_back(0x00);
  for (int i = 7; i >= 0; --i)
    msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));

  uint32_t h0 = 0x67452301u;
  uint32_t h1 = 0xEFCDAB89u;
  uint32_t h2 = 0x98BADCFEu;
  uint32_t h3 = 0x10325476u;
  uint32_t h4 = 0xC3D2E1F0u;
  for (size_t off = 0; off < msg.size(); off += 64) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(msg[off + i * 4]) << 24) |
             (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8) |
             static_cast<uint32_t>(msg[off + i * 4 + 3]);
    }
    for (int i = 16; i < 80; ++i)
      w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < 80; ++i) {
      uint32_t f = 0, k = 0;
      if (i < 20) {
        f = (b & c) | ((~b) & d);
        k = 0x5A827999u;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ED9EBA1u;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8F1BBCDCu;
      } else {
        f = b ^ c ^ d;
        k = 0xCA62C1D6u;
      }
      const uint32_t temp = rotl(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rotl(b, 30);
      b = a;
      a = temp;
    }
    h0 += a;
    h1 += b;
    h2 += c;
    h3 += d;
    h4 += e;
  }
  std::array<uint8_t, 20> out{};
  const uint32_t hs[5] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < 5; ++i) {
    out[i * 4] = static_cast<uint8_t>((hs[i] >> 24) & 0xFF);
    out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFF);
    out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFF);
    out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFF);
  }
  return out;
}

inline std::string Base64Encode(const uint8_t *data, size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
    const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(triple >> 18) & 0x3F]);
    out.push_back(kTab[(triple >> 12) & 0x3F]);
    out.push_back((i + 1 < len) ? kTab[(triple >> 6) & 0x3F] : '=');
    out.push_back((i + 2 < len) ? kTab[triple & 0x3F] : '=');
  }
  return out;
}

inline std::string WebSocketAcceptKey(const std::string &client_key) {
  static constexpr char kMagic[] = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  const auto d = Sha1Digest(client_key + kMagic);
  return Base64Encode(d.data(), d.size());
}

inline bool IsWebSocketUpgrade(const HttpRequest &req,
                               std::string &client_key) {
  auto up = req.headers.find("upgrade");
  auto key = req.headers.find("sec-websocket-key");
  if (up == req.headers.end() || key == req.headers.end())
    return false;
  if (!Contains(LowerAscii(up->second), "websocket") || key->second.empty())
    return false;
  client_key = key->second;
  return true;
}

inline bool SendWebSocketHandshake(sock_t s, const std::string &client_key) {
  const std::string accept_key = WebSocketAcceptKey(client_key);
  std::ostringstream oss;
  oss << "HTTP/1.1 101 Switching Protocols\r\n"
      << "Upgrade: websocket\r\n"
      << "Connection: Upgrade\r\n"
      << "Sec-WebSocket-Accept: " << accept_key << "\r\n\r\n";
  const std::string hdr = oss.str();
  return SendAll(s, hdr.data(), hdr.size());
}

inline bool RecvExact(sock_t s, uint8_t *dst, size_t n) {
  size_t got = 0;
  while (got < n) {
#ifdef _WIN32
    int r = recv(s, reinterpret_cast<char *>(dst + got),
                 static_cast<int>(n - got), 0);
#else
    ssize_t r = recv(s, reinterpret_cast<char *>(dst + got), n - got, 0);
#endif
    if (r <= 0)
      return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

inline bool SendWebSocketFrame(sock_t s, uint8_t opcode, const char *data,
                               size_t len) {
  std::string hdr;
  hdr.reserve(10 + len);
  hdr.push_back(static_cast<char>(0x80u | (opcode & 0x0Fu)));
  if (len <= 125) {
    hdr.push_back(static_cast<char>(len));
  } else if (len <= 0xFFFFu) {
    hdr.push_back(static_cast<char>(126));
    hdr.push_back(static_cast<char>((len >> 8) & 0xFF));
    hdr.push_back(static_cast<char>(len & 0xFF));
  } else {
    hdr.push_back(static_cast<char>(127));
    const uint64_t l64 = static_cast<uint64_t>(len);
    for (int i = 7; i >= 0; --i)
      hdr.push_back(static_cast<char>((l64 >> (i * 8)) & 0xFF));
  }
  if (len > 0 && data != nullptr)
    hdr.append(data, len);
  return SendAll(s, hdr.data(), hdr.size());
}

inline bool ReadWebSocketFrame(sock_t s, uint8_t &opcode, bool &fin,
                               std::string &payload, size_t max_bytes) {
  uint8_t h2[2];
  if (!RecvExact(s, h2, 2))
    return false;
  fin = (h2[0] & 0x80u) != 0;
  opcode = h2[0] & 0x0Fu;
  const bool masked = (h2[1] & 0x80u) != 0;
  uint64_t len = h2[1] & 0x7Fu;
  if (len == 126) {
    uint8_t ext[2];
    if (!RecvExact(s, ext, 2))
      return false;
    len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
  } else if (len == 127) {
    uint8_t ext[8];
    if (!RecvExact(s, ext, 8))
      return false;
    len = 0;
    for (int i = 0; i < 8; ++i)
      len = (len << 8) | ext[i];
  }
  if (len > max_bytes)
    return false;
  uint8_t mask[4]{0, 0, 0, 0};
  if (masked && !RecvExact(s, mask, 4))
    return false;
  payload.resize(static_cast<size_t>(len));
  if (len > 0 && !RecvExact(s, reinterpret_cast<uint8_t *>(&payload[0]),
                            static_cast<size_t>(len))) {
    return false;
  }
  if (masked) {
    for (size_t i = 0; i < payload.size(); ++i)
      payload[i] =
          static_cast<char>(static_cast<uint8_t>(payload[i]) ^ mask[i & 3]);
  }
  return true;
}

} // namespace cpu_asr_http
