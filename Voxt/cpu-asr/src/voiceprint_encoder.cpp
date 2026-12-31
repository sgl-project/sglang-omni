#include <sherpa-onnx/c-api/c-api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kExpectedDim = 192;
constexpr uint32_t kMinSamples = 4000;   // 0.25 s
constexpr uint32_t kMaxSamples = 480000; // 30 s

bool WriteStatus(int32_t code) {
  std::cout.write(reinterpret_cast<const char *>(&code), sizeof(code));
  std::cout.flush();
  return static_cast<bool>(std::cout);
}

} // namespace

int main(int argc, char **argv) {
  std::string model_path;
  int32_t threads = 2;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--threads" && i + 1 < argc) {
      threads = std::max(1, std::atoi(argv[++i]));
    } else {
      std::cerr << "usage: voiceprint_encoder --model <onnx_path> [--threads N]\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << "--model is required\n";
    return 2;
  }

  SherpaOnnxSpeakerEmbeddingExtractorConfig cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.model = model_path.c_str();
  cfg.num_threads = threads;
  cfg.debug = 0;
  cfg.provider = "cpu";

  const SherpaOnnxSpeakerEmbeddingExtractor *extractor =
      SherpaOnnxCreateSpeakerEmbeddingExtractor(&cfg);
  if (!extractor) {
    std::cerr << "failed to create speaker embedding extractor\n";
    return 1;
  }
  const int32_t dim = SherpaOnnxSpeakerEmbeddingExtractorDim(extractor);
  if (dim != kExpectedDim) {
    std::cerr << "unexpected embedding dim: " << dim << "\n";
    SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
    return 1;
  }

  std::vector<int16_t> pcm;
  std::vector<float> samples;
  std::vector<float> out(kExpectedDim);

  while (true) {
    uint32_t n = 0;
    if (!std::cin.read(reinterpret_cast<char *>(&n), sizeof(n))) {
      break; // EOF or closed stdin -> clean exit.
    }
    if (n < kMinSamples || n > kMaxSamples) {
      if (!WriteStatus(2)) {
        break;
      }
      continue;
    }
    pcm.resize(n);
    if (!std::cin.read(reinterpret_cast<char *>(pcm.data()),
                       static_cast<std::streamsize>(n * sizeof(int16_t)))) {
      break;
    }
    samples.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      samples[i] = static_cast<float>(pcm[i]) / 32768.0f;
    }

    const SherpaOnnxOnlineStream *stream =
        SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor);
    if (!stream) {
      if (!WriteStatus(3)) {
        break;
      }
      continue;
    }
    SherpaOnnxOnlineStreamAcceptWaveform(stream, kSampleRate, samples.data(),
                                         static_cast<int32_t>(n));
    SherpaOnnxOnlineStreamInputFinished(stream);

    if (!SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor, stream)) {
      SherpaOnnxDestroyOnlineStream(stream);
      if (!WriteStatus(4)) {
        break;
      }
      continue;
    }

    const float *emb =
        SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor, stream);
    if (!emb) {
      SherpaOnnxDestroyOnlineStream(stream);
      if (!WriteStatus(5)) {
        break;
      }
      continue;
    }

    double sum_sq = 0.0;
    bool finite = true;
    for (int32_t i = 0; i < kExpectedDim; ++i) {
      if (!std::isfinite(emb[i])) {
        finite = false;
        break;
      }
      sum_sq += static_cast<double>(emb[i]) * static_cast<double>(emb[i]);
    }
    if (!finite || sum_sq <= 1e-12) {
      SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(emb);
      SherpaOnnxDestroyOnlineStream(stream);
      if (!WriteStatus(6)) {
        break;
      }
      continue;
    }

    const float inv_norm = static_cast<float>(1.0 / std::sqrt(sum_sq));
    for (int32_t i = 0; i < kExpectedDim; ++i) {
      out[i] = emb[i] * inv_norm;
    }
    SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(emb);
    SherpaOnnxDestroyOnlineStream(stream);

    const int32_t ok = 0;
    std::cout.write(reinterpret_cast<const char *>(&ok), sizeof(ok));
    std::cout.write(reinterpret_cast<const char *>(out.data()),
                    kExpectedDim * sizeof(float));
    std::cout.flush();
    if (!std::cout) {
      break;
    }
  }

  SherpaOnnxDestroySpeakerEmbeddingExtractor(extractor);
  return 0;
}
