#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "http_utils.hpp"
#include "kaldi_fbank.hpp"
#include "zipformer_ort.hpp"

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

namespace {

std::string MakeWavPcm16(uint32_t sample_rate,
                         const std::vector<int16_t> &samples,
                         uint32_t declared_data_size = 0) {
  const uint32_t data_bytes =
      static_cast<uint32_t>(samples.size() * sizeof(int16_t));
  const uint32_t reported_data =
      declared_data_size ? declared_data_size : data_bytes;
  const uint32_t riff_sz = 36u + data_bytes;
  std::string out;
  out.reserve(44 + data_bytes);
  auto put32 = [&](uint32_t v) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
    out.push_back(static_cast<char>((v >> 16) & 0xFF));
    out.push_back(static_cast<char>((v >> 24) & 0xFF));
  };
  auto put16 = [&](uint16_t v) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
  };
  out += "RIFF";
  put32(riff_sz);
  out += "WAVEfmt ";
  put32(16);
  put16(1); // PCM
  put16(1); // mono
  put32(sample_rate);
  put32(sample_rate * 2);
  put16(2);
  put16(16);
  out += "data";
  put32(reported_data);
  const size_t off = out.size();
  out.resize(off + data_bytes);
  std::memcpy(&out[off], samples.data(), data_bytes);
  return out;
}

} // namespace

int main() {
  // 1. WAV PCM16 + streaming 0xFFFFFFFF header clamp + 24k->16k resampling
  {
    std::vector<int16_t> pcm(2400);
    for (size_t i = 0; i < pcm.size(); ++i) {
      pcm[i] = static_cast<int16_t>(
          12000.0 * std::sin(2.0 * 3.14159265 * 440.0 * i / 24000.0));
    }
    const std::string wav = MakeWavPcm16(24000, pcm, 0xFFFFFFFFu);
    const auto decoded = cpu_asr_http::DecodeWav(wav);
    CHECK(decoded.samples_16k.size() == 1600);
    float peak = 0.0f;
    for (float v : decoded.samples_16k) {
      CHECK(std::isfinite(v));
      peak = std::max(peak, std::abs(v));
    }
    CHECK(peak > 0.25f && peak < 0.50f);
  }

  // 2. Kaldi 80-bin Povey Fbank geometry & finiteness
  {
    sglang_fbank::KaldiFbank80 fbank;
    std::vector<float> audio(16000, 0.0f);
    for (size_t i = 0; i < audio.size(); ++i) {
      audio[i] = 0.25f * std::sin(2.0f * 3.14159265f * 300.0f * i / 16000.0f);
    }
    std::vector<float> feats;
    int32_t t_valid = 0;
    int32_t t_padded = 0;
    fbank.Compute(audio.data(), audio.size(), feats, t_valid, t_padded, true);
    CHECK(t_valid == 100);
    CHECK(t_padded >= t_valid);
    CHECK(feats.size() == static_cast<size_t>(t_padded) * 80);
    for (float x : feats) {
      CHECK(std::isfinite(x));
    }
  }

  // 3. BPE SentencePiece detokenization
  {
    const std::string detok = sglang_zipformer::DetokenizeBpePieces(
        {"\xe2\x96\x81hello", "\xe2\x96\x81world", "\xe2\x96\x81\xe4\xb8\xad",
         "\xe2\x96\x81\xe6\x96\x87", ","});
    CHECK(detok == "hello world 中文,");
  }

  // 4. Multipart form & JSON escape
  {
    const std::string body =
        "--bnd\r\n"
        "Content-Disposition: form-data; name=\"stream\"\r\n\r\n"
        "true\r\n"
        "--bnd\r\n"
        "Content-Disposition: form-data; name=\"file\"; "
        "filename=\"a.wav\"\r\n\r\n"
        "RIFF\r\n"
        "--bnd--\r\n";
    const auto parts =
        cpu_asr_http::ParseMultipart("multipart/form-data; boundary=bnd", body);
    CHECK(parts.at("stream").data == "true");
    CHECK(parts.at("file").filename == "a.wav");
    CHECK(parts.at("file").data == "RIFF");
    CHECK(cpu_asr_http::JsonEscape("a\"b\nc") == "a\\\"b\\nc");
  }

  // 5. WebSocket RFC 6455 handshake key & upgrade detection
  {
    CHECK(cpu_asr_http::WebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ==") ==
          "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    cpu_asr_http::HttpRequest req;
    req.headers["upgrade"] = "websocket";
    req.headers["sec-websocket-key"] = "dGhlIHNhbXBsZSBub25jZQ==";
    std::string k;
    CHECK(cpu_asr_http::IsWebSocketUpgrade(req, k) &&
          k == "dGhlIHNhbXBsZSBub25jZQ==");
  }

  // 6. UTF-8 path round-trip helper
  {
    const std::string sample = "张三/模型目录/silero_vad_v5.onnx";
    const auto p = cpu_asr_http::PathFromUtf8(sample);
    CHECK(cpu_asr_http::PathToUtf8(p) == sample);
  }

  std::cout << "ALL_CPU_ASR_CORE_TESTS_PASSED\n";
  return 0;
}
