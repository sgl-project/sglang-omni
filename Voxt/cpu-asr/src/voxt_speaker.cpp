// Voxt's local speaker protocol, matching speaker/Sources and internal/speakerrt.
#include "nemotron_ort.hpp"
#include <iostream>
#include <string_view>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace voxt::diar;

Floats decode(std::string_view text) {
  constexpr std::string_view alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (text.size() % 4 || text.size() > 42668)
    throw std::runtime_error("invalid PCM length");
  size_t pad = 0;
  while (!text.empty() && text.back() == '=') {
    ++pad;
    text.remove_suffix(1);
  }
  if (pad > 2)
    throw std::runtime_error("invalid padding");
  Floats samples;
  unsigned value = 0, bits = 0, low = 0;
  bool first = true;
  for (char c : text) {
    const size_t digit = alphabet.find(c);
    if (digit == std::string_view::npos)
      throw std::runtime_error("unknown base64 character");
    value = (value << 6) | unsigned(digit);
    bits += 6;
    if (bits < 8)
      continue;
    bits -= 8;
    const auto byte = (value >> bits) & 255;
    if (first) {
      low = byte;
    } else {
      samples.push_back(int16_t(low | (byte << 8)) / 32768.f);
    }
    first = !first;
  }
  if (!first || samples.size() > 16000 || (value & ((1u << bits) - 1)))
    throw std::runtime_error("invalid PCM");
  return samples;
}

void respond(const Floats &scores, size_t start) {
  std::ostringstream line;
  line.imbue(std::locale::classic());
  line << "{\"start_frame\":" << start << ",\"frames\":[";
  for (size_t i = 0; i < scores.size(); ++i) {
    if (!std::isfinite(scores[i]) || scores[i] < 0 || scores[i] > 1)
      throw std::runtime_error("bad probability");
    if (i % kSpeakers == 0)
      line << (i ? ",[" : "[");
    else
      line << ',';
    line << scores[i];
    if ((i + 1) % kSpeakers == 0)
      line << ']';
  }
  std::cout << line.str() << "]}\n" << std::flush;
}

int serve(const std::filesystem::path &root) {
  Stream stream(root / "int8");
  std::cout << "{\"ready\":true}\n" << std::flush;
  // Only accept the two messages produced by speakerrt. Audio is standard
  // padded base64 and never contains escapes. Bound reads before parsing.
  constexpr std::string_view prefix = "{\"op\":\"audio\",\"audio\":\"";
  size_t next = 0;
  std::array<char, 48002> buf{};
  while (std::cin.getline(buf.data(), buf.size())) {
    std::string_view line(buf.data(), size_t(std::cin.gcount() - 1));
    if (!line.empty() && line.back() == '\r')
      line.remove_suffix(1);
    if (line == "{\"op\":\"finish\"}") {
      respond(stream.append({}, true), next);
      return 0;
    }
    Floats pcm;
    if (line.size() >= prefix.size() + 2 && line.substr(0, prefix.size()) == prefix &&
        line.substr(line.size() - 2) == "\"}") {
      pcm = decode(line.substr(prefix.size(), line.size() - prefix.size() - 2));
    } else if (line != "{\"op\":\"audio\"}") {
      throw std::runtime_error("invalid speaker request");
    }
    auto scores = stream.append(pcm, false);
    respond(scores, next);
    next += scores.size() / kSpeakers;
  }
  if (!std::cin.eof())
    throw std::runtime_error("request too long");
  return 0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#else
int main(int argc, char **argv) {
#endif
  try {
    if (argc != 3 || std::filesystem::path(argv[1]) != "--model")
      throw std::runtime_error("usage: voxtnew-speaker --model DIR");
    return serve(std::filesystem::path(argv[2]));
  } catch (const std::exception &e) {
    // Keep paths and model error details out of the JSON line protocol.
    std::cerr << e.what() << '\n';
    std::cout << "{\"error\":\"Speaker inference failed\"}\n" << std::flush;
    return 1;
  }
}
