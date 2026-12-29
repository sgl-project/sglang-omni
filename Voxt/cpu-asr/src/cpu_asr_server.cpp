#include <sherpa-onnx/c-api/c-api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "http_utils.hpp"
#include "postprocess.hpp"
#include "silero_ort.hpp"
#include "zipformer_ort.hpp"

namespace fs = std::filesystem;

namespace {

using cpu_asr_http::CloseSock;
using cpu_asr_http::Contains;
using cpu_asr_http::DecodeWav;
using cpu_asr_http::EndsWith;
using cpu_asr_http::GetPid;
using cpu_asr_http::HttpRequest;
using cpu_asr_http::JsonEscape;
using cpu_asr_http::kInvalidSock;
using cpu_asr_http::LowerAscii;
using cpu_asr_http::ParseMultipart;
using cpu_asr_http::PathFromUtf8;
using cpu_asr_http::PathToUtf8;
using cpu_asr_http::ReadHttpRequest;
using cpu_asr_http::SendAll;
using cpu_asr_http::SendHttpJson;
using cpu_asr_http::sock_t;
using cpu_asr_http::WavDecodeResult;

inline float EffectiveMinSpeechDuration(float seconds) {
  // note (0xtoward): sherpa-onnx treats 0 as unset and falls back to 0.25 s.
  return seconds <= 0.0f ? 1e-4f : seconds;
}

std::string FindModelFile(const fs::path &dir, const std::string &role,
                          bool prefer_int8) {
  if (!fs::exists(dir) || !fs::is_directory(dir))
    return "";
  std::vector<std::string> matches;
  for (const auto &entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file())
      continue;
    const std::string name = PathToUtf8(entry.path().filename());
    const std::string low = LowerAscii(name);
    if (!EndsWith(low, ".onnx"))
      continue;
    if (Contains(low, role))
      matches.push_back(PathToUtf8(entry.path()));
  }
  if (matches.empty())
    return "";
  std::sort(matches.begin(), matches.end());
  for (const auto &m : matches) {
    const std::string low = LowerAscii(PathToUtf8(PathFromUtf8(m).filename()));
    if (role == "encoder" && Contains(low, "v2_fast") && prefer_int8 &&
        Contains(low, ".int8.")) {
      return m;
    }
  }
  for (const auto &m : matches) {
    const bool is_int8 =
        Contains(LowerAscii(PathToUtf8(PathFromUtf8(m).filename())), ".int8.");
    if (prefer_int8 == is_int8)
      return m;
  }
  return matches.front();
}

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 0;
  std::string model_dir;
  std::string model_kind =
      "auto"; // auto | xasr | transducer | funasr_nano | firered_aed | silero
  std::string model_name;
  std::string vad_model;
  std::string exe_dir;
  std::string encoder;
  std::string decoder;
  std::string joiner;
  std::string encoder_adaptor;
  std::string llm;
  std::string embedding;
  std::string tokenizer;
  std::string tokens;
  int threads = 4;
  int workers = 1;
  int chunk_threads = 0;
  std::string decoding_method = "greedy_search";
  int max_active_paths = 4;
  std::string hotwords_file;
  float hotwords_score = 1.5f;
  float vad_threshold = 0.35f;
  float vad_min_silence = 0.25f;
  float vad_min_speech = 0.15f;
  float vad_max_speech = 15.0f;
  float vad_bypass_max_s = 35.0f;
  float vad_chunk_max_s = 26.0f;
  bool use_itn = false;
  bool use_vad = true;
  bool vad_short = false;
  bool supervised = false;
  bool prefer_fp32 = false;
  bool direct_xasr = true;
};

struct SegmentSpan {
  int64_t start_sample;
  int64_t end_sample;
};

class RecognizerPool {
public:
  void Add(const SherpaOnnxOfflineRecognizer *rec) {
    all_.push_back(rec);
    free_.push_back(rec);
  }
  ~RecognizerPool() {
    for (const auto *r : all_) {
      if (r)
        SherpaOnnxDestroyOfflineRecognizer(r);
    }
  }
  const SherpaOnnxOfflineRecognizer *Acquire() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return !free_.empty(); });
    const SherpaOnnxOfflineRecognizer *r = free_.back();
    free_.pop_back();
    return r;
  }
  void Release(const SherpaOnnxOfflineRecognizer *r) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      free_.push_back(r);
    }
    cv_.notify_one();
  }
  size_t Size() const { return all_.size(); }

private:
  std::vector<const SherpaOnnxOfflineRecognizer *> all_;
  std::vector<const SherpaOnnxOfflineRecognizer *> free_;
  std::mutex mu_;
  std::condition_variable cv_;
};

class Engine {
public:
  explicit Engine(const ServerConfig &cfg) : cfg_(cfg) {
    const fs::path dir = PathFromUtf8(cfg.model_dir);
    std::string kind = LowerAscii(cfg.model_kind);
    if (kind == "silero_vad")
      kind = "silero";
    if (kind == "xasr")
      kind = "transducer";
    if (kind == "auto") {
      if (!cfg.llm.empty() ||
          !FindModelFile(dir, "llm", !cfg.prefer_fp32).empty()) {
        kind = "funasr_nano";
      } else if (FindModelFile(dir, "joiner", !cfg.prefer_fp32).empty() &&
                 !FindModelFile(dir, "decoder", !cfg.prefer_fp32).empty()) {
        kind = "firered_aed";
      } else if (!FindModelFile(dir, "joiner", !cfg.prefer_fp32).empty()) {
        kind = "transducer";
      } else if (!FindModelFile(dir, "silero_vad", !cfg.prefer_fp32).empty()) {
        kind = "silero";
      } else {
        kind = "transducer";
      }
    }
    resolved_kind_ = kind;

    auto make_recognizer =
        [&](int num_threads) -> const SherpaOnnxOfflineRecognizer * {
      SherpaOnnxOfflineRecognizerConfig rcfg;
      std::memset(&rcfg, 0, sizeof(rcfg));
      rcfg.feat_config.sample_rate = 16000;
      rcfg.feat_config.feature_dim = 80;
      rcfg.model_config.num_threads = num_threads;
      rcfg.model_config.provider = "cpu";
      rcfg.model_config.debug = 0;
      rcfg.decoding_method = cfg.decoding_method.c_str();
      rcfg.max_active_paths = cfg.max_active_paths;
      if (!cfg.hotwords_file.empty()) {
        rcfg.hotwords_file = cfg.hotwords_file.c_str();
        rcfg.hotwords_score = cfg.hotwords_score;
      }

      const std::string tok_path =
          cfg.tokens.empty() ? PathToUtf8(dir / "tokens.txt") : cfg.tokens;
      std::string enc, dec, joi, bpe_vocab_path, adaptor, llm, emb, qtok;
      if (kind == "funasr_nano") {
        adaptor = !cfg.encoder_adaptor.empty()
                      ? cfg.encoder_adaptor
                      : FindModelFile(dir, "encoder_adaptor", !cfg.prefer_fp32);
        llm = !cfg.llm.empty() ? cfg.llm
                               : FindModelFile(dir, "llm", !cfg.prefer_fp32);
        emb = !cfg.embedding.empty()
                  ? cfg.embedding
                  : FindModelFile(dir, "embedding", !cfg.prefer_fp32);
        if (!cfg.tokenizer.empty())
          qtok = cfg.tokenizer;
        else if (fs::exists(dir / "Qwen3-0.6B"))
          qtok = PathToUtf8(dir / "Qwen3-0.6B");
        else
          qtok = PathToUtf8(dir / "tokenizer");
        if (adaptor.empty() || llm.empty() || emb.empty() ||
            !fs::exists(PathFromUtf8(qtok))) {
          throw std::runtime_error("missing funasr_nano model files in " +
                                   cfg.model_dir);
        }
        rcfg.model_config.funasr_nano.encoder_adaptor = adaptor.c_str();
        rcfg.model_config.funasr_nano.llm = llm.c_str();
        rcfg.model_config.funasr_nano.embedding = emb.c_str();
        rcfg.model_config.funasr_nano.tokenizer = qtok.c_str();
        rcfg.model_config.funasr_nano.max_new_tokens = 512;
        rcfg.model_config.funasr_nano.temperature = 0.0f;
        rcfg.model_config.funasr_nano.top_p = 1.0f;
        rcfg.model_config.funasr_nano.seed = 42;
        rcfg.model_config.funasr_nano.itn = cfg.use_itn ? 1 : 0;
        rcfg.model_config.tokens = "";
      } else if (kind == "firered_aed") {
        enc = !cfg.encoder.empty()
                  ? cfg.encoder
                  : FindModelFile(dir, "encoder", !cfg.prefer_fp32);
        dec = !cfg.decoder.empty()
                  ? cfg.decoder
                  : FindModelFile(dir, "decoder", !cfg.prefer_fp32);
        if (enc.empty() || dec.empty() || !fs::exists(PathFromUtf8(tok_path))) {
          throw std::runtime_error("missing firered_aed model files in " +
                                   cfg.model_dir);
        }
        rcfg.model_config.fire_red_asr.encoder = enc.c_str();
        rcfg.model_config.fire_red_asr.decoder = dec.c_str();
        rcfg.model_config.tokens = tok_path.c_str();
      } else {
        enc = !cfg.encoder.empty()
                  ? cfg.encoder
                  : FindModelFile(dir, "encoder", !cfg.prefer_fp32);
        dec = !cfg.decoder.empty()
                  ? cfg.decoder
                  : FindModelFile(dir, "decoder", !cfg.prefer_fp32);
        joi = !cfg.joiner.empty()
                  ? cfg.joiner
                  : FindModelFile(dir, "joiner", !cfg.prefer_fp32);
        if (enc.empty() || dec.empty() || joi.empty() ||
            !fs::exists(PathFromUtf8(tok_path))) {
          throw std::runtime_error("missing transducer model files in " +
                                   cfg.model_dir);
        }
        rcfg.model_config.transducer.encoder = enc.c_str();
        rcfg.model_config.transducer.decoder = dec.c_str();
        rcfg.model_config.transducer.joiner = joi.c_str();
        rcfg.model_config.tokens = tok_path.c_str();
        if (fs::exists(dir / "bpe.vocab")) {
          bpe_vocab_path = PathToUtf8(dir / "bpe.vocab");
          rcfg.model_config.modeling_unit = "bpe";
          rcfg.model_config.bpe_vocab = bpe_vocab_path.c_str();
        } else {
          rcfg.model_config.modeling_unit = "cjkchar";
        }
      }
      const SherpaOnnxOfflineRecognizer *rec =
          SherpaOnnxCreateOfflineRecognizer(&rcfg);
      if (!rec)
        throw std::runtime_error("SherpaOnnxCreateOfflineRecognizer failed");
      return rec;
    };

    if (kind != "silero") {
      if (kind == "transducer" && cfg.direct_xasr && !cfg.prefer_fp32 &&
          cfg.decoding_method == "greedy_search" && cfg.hotwords_file.empty()) {
        const std::string enc = !cfg.encoder.empty()
                                    ? cfg.encoder
                                    : FindModelFile(dir, "encoder", true);
        const std::string dec = !cfg.decoder.empty()
                                    ? cfg.decoder
                                    : FindModelFile(dir, "decoder", false);
        const std::string joi = !cfg.joiner.empty()
                                    ? cfg.joiner
                                    : FindModelFile(dir, "joiner", true);
        const std::string tok =
            cfg.tokens.empty() ? PathToUtf8(dir / "tokens.txt") : cfg.tokens;
        if (!enc.empty() && !dec.empty() && !joi.empty() &&
            fs::exists(PathFromUtf8(tok))) {
          try {
            direct_engine_ =
                std::make_unique<sglang_zipformer::DirectZipformerEngine>(
                    enc, dec, joi, tok, cfg.threads);
          } catch (const std::exception &e) {
            std::cerr << "[direct_xasr fallback] " << e.what() << "\n";
            direct_engine_.reset();
          }
        }
      }

      if (!direct_engine_) {
        if (cfg.workers > 1 && cfg.chunk_threads > 0) {
          primary_pool_.Add(make_recognizer(cfg.threads));
          for (int i = 0; i < cfg.workers; ++i) {
            chunk_pool_.Add(make_recognizer(cfg.chunk_threads));
          }
          separate_pools_ = true;
        } else {
          const int n_workers = std::max(1, cfg.workers);
          for (int i = 0; i < n_workers; ++i) {
            primary_pool_.Add(make_recognizer(cfg.threads));
          }
          separate_pools_ = false;
        }
      }
    }

    if (cfg.use_vad || kind == "silero") {
      std::string vad_path = cfg.vad_model;
      if (vad_path.empty()) {
        std::vector<fs::path> probe = {
            dir / "silero_vad_v5.onnx",
            dir / "silero_vad.onnx",
            dir.parent_path() / "silero_vad_v5.onnx",
            dir / "silero_vad.int8.onnx",
            dir.parent_path() / "silero_vad.int8.onnx",
        };
        if (!cfg.exe_dir.empty()) {
          const fs::path exe = PathFromUtf8(cfg.exe_dir);
          probe.push_back(exe / "silero_vad_v5.onnx");
          probe.push_back(exe / "silero_vad.onnx");
          probe.push_back(exe / "silero_vad.int8.onnx");
          probe.push_back(exe.parent_path() / "share" / "silero_vad_v5.onnx");
        }
        for (const auto &p : probe) {
          if (fs::exists(p) && fs::is_regular_file(p)) {
            vad_path = PathToUtf8(p);
            break;
          }
        }
      }
      if (!vad_path.empty() && fs::exists(PathFromUtf8(vad_path))) {
        SherpaOnnxVadModelConfig vcfg;
        std::memset(&vcfg, 0, sizeof(vcfg));
        vcfg.silero_vad.model = vad_path.c_str();
        vcfg.silero_vad.threshold = cfg.vad_threshold;
        vcfg.silero_vad.min_silence_duration = cfg.vad_min_silence;
        vcfg.silero_vad.min_speech_duration =
            EffectiveMinSpeechDuration(cfg.vad_min_speech);
        vcfg.silero_vad.max_speech_duration = cfg.vad_max_speech;
        vcfg.silero_vad.window_size = 512;
        vcfg.sample_rate = 16000;
        vcfg.num_threads = 1;
        vcfg.provider = "cpu";
        vad_ = SherpaOnnxCreateVoiceActivityDetector(&vcfg, 180.0f);
        vad_path_loaded_ = vad_path;
      } else if (kind == "silero") {
        throw std::runtime_error("missing silero_vad ONNX file in " +
                                 cfg.model_dir);
      }
    }
  }

  ~Engine() {
    vad_cache_.clear();
    if (vad_)
      SherpaOnnxDestroyVoiceActivityDetector(vad_);
  }

  const sglang_silero::SileroStreamScorer *EnsureStreamVad() {
    if (vad_path_loaded_.empty())
      return nullptr;
    std::call_once(stream_vad_once_, [&]() {
      try {
        stream_vad_ = std::make_unique<sglang_silero::SileroStreamScorer>(
            vad_path_loaded_);
      } catch (const std::exception &e) {
        std::cerr << "[silero stream init failed] " << e.what() << "\n";
      }
    });
    return stream_vad_.get();
  }

  struct VadOptions {
    float threshold = 0.35f;
    float min_speech_duration = 0.15f;
    float min_silence_duration = 0.25f;
    float speech_pad_s = 0.0f;
  };

  VadOptions DefaultVadOptions() const {
    return {cfg_.vad_threshold, cfg_.vad_min_speech, cfg_.vad_min_silence,
            0.0f};
  }

  std::vector<SegmentSpan> DetectSpeech(const std::vector<float> &audio,
                                        const VadOptions *opts = nullptr) {
    std::vector<SegmentSpan> segs;
    if (!vad_) {
      if (!audio.empty())
        segs.push_back({0, static_cast<int64_t>(audio.size())});
      return segs;
    }
    const VadOptions eff = opts ? *opts : DefaultVadOptions();
    auto same_vad_cfg = [](const VadOptions &a, const VadOptions &b) {
      return std::abs(a.threshold - b.threshold) <= 1e-5f &&
             std::abs(a.min_speech_duration - b.min_speech_duration) <= 1e-5f &&
             std::abs(a.min_silence_duration - b.min_silence_duration) <= 1e-5f;
    };
    const bool custom_vad = opts && !same_vad_cfg(eff, DefaultVadOptions());
    std::lock_guard<std::mutex> lock(vad_mu_);
    const SherpaOnnxVoiceActivityDetector *active_vad = vad_;
    if (custom_vad && !vad_path_loaded_.empty()) {
      auto it = std::find_if(vad_cache_.begin(), vad_cache_.end(),
                             [&](const CachedVad &entry) {
                               return same_vad_cfg(entry.opts, eff);
                             });
      if (it == vad_cache_.end()) {
        SherpaOnnxVadModelConfig vcfg;
        std::memset(&vcfg, 0, sizeof(vcfg));
        vcfg.silero_vad.model = vad_path_loaded_.c_str();
        vcfg.silero_vad.threshold = eff.threshold;
        vcfg.silero_vad.min_silence_duration = eff.min_silence_duration;
        vcfg.silero_vad.min_speech_duration =
            EffectiveMinSpeechDuration(eff.min_speech_duration);
        vcfg.silero_vad.max_speech_duration = cfg_.vad_max_speech;
        vcfg.silero_vad.window_size = 512;
        vcfg.sample_rate = 16000;
        vcfg.num_threads = 1;
        vcfg.provider = "cpu";
        VadPtr created(SherpaOnnxCreateVoiceActivityDetector(&vcfg, 180.0f),
                       &SherpaOnnxDestroyVoiceActivityDetector);
        if (!created) {
          throw std::runtime_error(
              "failed to create voice activity detector for request options");
        }
        // Cache up to 4 request tunings so alternating normal and anySpeech
        // requests reuse their Silero sessions instead of rebuilding them.
        if (vad_cache_.size() >= 4)
          vad_cache_.erase(vad_cache_.begin());
        vad_cache_.push_back({eff, std::move(created)});
        active_vad = vad_cache_.back().vad.get();
      } else {
        active_vad = it->vad.get();
      }
    }
    SherpaOnnxVoiceActivityDetectorReset(active_vad);
    constexpr int32_t kWin = 512;
    size_t i = 0;
    while (i < audio.size()) {
      const int32_t chunk =
          static_cast<int32_t>(std::min<size_t>(kWin, audio.size() - i));
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(active_vad,
                                                    audio.data() + i, chunk);
      while (!SherpaOnnxVoiceActivityDetectorEmpty(active_vad)) {
        const SherpaOnnxSpeechSegment *seg =
            SherpaOnnxVoiceActivityDetectorFront(active_vad);
        if (seg && seg->n > 0)
          segs.push_back({seg->start, seg->start + seg->n});
        SherpaOnnxDestroySpeechSegment(seg);
        SherpaOnnxVoiceActivityDetectorPop(active_vad);
      }
      i += static_cast<size_t>(chunk);
    }
    SherpaOnnxVoiceActivityDetectorFlush(active_vad);
    while (!SherpaOnnxVoiceActivityDetectorEmpty(active_vad)) {
      const SherpaOnnxSpeechSegment *seg =
          SherpaOnnxVoiceActivityDetectorFront(active_vad);
      if (seg && seg->n > 0)
        segs.push_back({seg->start, seg->start + seg->n});
      SherpaOnnxDestroySpeechSegment(seg);
      SherpaOnnxVoiceActivityDetectorPop(active_vad);
    }
    if (eff.speech_pad_s > 0.0f && !segs.empty()) {
      const int64_t pad = static_cast<int64_t>(eff.speech_pad_s * 16000.0f);
      const int64_t limit = static_cast<int64_t>(audio.size());
      std::vector<SegmentSpan> merged;
      merged.reserve(segs.size());
      for (const auto &s : segs) {
        const int64_t st = std::max<int64_t>(0, s.start_sample - pad);
        const int64_t en = std::min<int64_t>(limit, s.end_sample + pad);
        if (!merged.empty() && st <= merged.back().end_sample) {
          merged.back().end_sample = std::max(merged.back().end_sample, en);
        } else {
          merged.push_back({st, en});
        }
      }
      segs.swap(merged);
    }
    return segs;
  }

  std::string TranscribeSelective(const std::vector<float> &audio,
                                  bool apply_itn) {
    if (resolved_kind_ == "silero") {
      throw std::runtime_error(
          "transcription is not supported in silero VAD-only mode");
    }
    if (audio.empty())
      return "";
    const double dur_s = static_cast<double>(audio.size()) / 16000.0;
    std::string raw_text;

    if (!vad_) {
      raw_text = TranscribeRaw(audio.data(), audio.size());
    } else if (direct_engine_ && !cfg_.vad_short &&
               dur_s <= cfg_.vad_bypass_max_s) {
      double energy = 0.0;
      for (float v : audio)
        energy += static_cast<double>(v) * v;
      if (energy / static_cast<double>(audio.size()) < 1e-6)
        return "";
      raw_text = TranscribeRaw(audio.data(), audio.size());
    } else {
      const auto segs = DetectSpeech(audio);
      if (segs.empty())
        return "";
      if (dur_s <= cfg_.vad_bypass_max_s) {
        raw_text = TranscribeRaw(audio.data(), audio.size());
      } else {
        raw_text = TranscribeChunked(audio, segs);
      }
    }

    if (apply_itn)
      return cpu_asr::SmartPostprocess(raw_text);
    return raw_text;
  }

  std::atomic<int> &active_counter() { return active_; }
  const std::string &vad_path() const { return vad_path_loaded_; }

private:
  std::string TranscribeOn(RecognizerPool &pool, const float *samples,
                           size_t n) {
    if (n == 0)
      return "";
    const SherpaOnnxOfflineRecognizer *rec = pool.Acquire();
    std::string text;
    try {
      const SherpaOnnxOfflineStream *st = SherpaOnnxCreateOfflineStream(rec);
      SherpaOnnxAcceptWaveformOffline(st, 16000, samples,
                                      static_cast<int32_t>(n));
      SherpaOnnxDecodeOfflineStream(rec, st);
      const SherpaOnnxOfflineRecognizerResult *res =
          SherpaOnnxGetOfflineStreamResult(st);
      if (res && res->text)
        text = res->text;
      if (res)
        SherpaOnnxDestroyOfflineRecognizerResult(res);
      SherpaOnnxDestroyOfflineStream(st);
    } catch (...) {
      pool.Release(rec);
      throw;
    }
    pool.Release(rec);
    return text;
  }

  std::string TranscribeRaw(const float *samples, size_t n) {
    if (direct_engine_) {
      if (n == 0)
        return "";
      return direct_engine_->Transcribe(samples, n);
    }
    return TranscribeOn(primary_pool_, samples, n);
  }

  std::string TranscribeChunked(const std::vector<float> &audio,
                                const std::vector<SegmentSpan> &segs) {
    const int64_t max_chunk =
        static_cast<int64_t>(cfg_.vad_chunk_max_s * 16000.0);
    const int64_t merge_gap = static_cast<int64_t>(0.6 * 16000.0);
    const int64_t pad = static_cast<int64_t>(0.20 * 16000.0);
    const int64_t n_total = static_cast<int64_t>(audio.size());

    std::vector<SegmentSpan> merged;
    for (const auto &sg : segs) {
      if (merged.empty()) {
        merged.push_back(sg);
      } else {
        auto &back = merged.back();
        if (sg.start_sample - back.end_sample <= merge_gap &&
            (sg.end_sample - back.start_sample) <= max_chunk) {
          back.end_sample = sg.end_sample;
        } else {
          merged.push_back(sg);
        }
      }
    }

    std::vector<SegmentSpan> final_spans;
    constexpr int64_t kWinLen = 800;
    constexpr int64_t kStep = 400;
    for (const auto &sp : merged) {
      int64_t cur = sp.start_sample;
      while (sp.end_sample - cur > max_chunk) {
        const int64_t lo = cur + (max_chunk * 6) / 10;
        const int64_t hi = std::min(sp.end_sample, cur + max_chunk);
        int64_t best_pos = hi;
        double best_rms = std::numeric_limits<double>::infinity();
        const int64_t limit = std::max(lo + 1, hi - kWinLen);
        for (int64_t pos = lo; pos < limit; pos += kStep) {
          double e = 0.0;
          const int64_t endp = std::min(n_total, pos + kWinLen);
          for (int64_t k = pos; k < endp; ++k) {
            const double v = audio[static_cast<size_t>(k)];
            e += v * v;
          }
          const double rms = e / std::max<int64_t>(1, endp - pos);
          if (rms < best_rms) {
            best_rms = rms;
            best_pos = pos + kWinLen / 2;
          }
        }
        final_spans.push_back({std::max<int64_t>(0, cur - pad),
                               std::min(n_total, best_pos + pad)});
        cur = best_pos;
      }
      final_spans.push_back({std::max<int64_t>(0, cur - pad),
                             std::min(n_total, sp.end_sample + pad)});
    }

    RecognizerPool &pool = separate_pools_ ? chunk_pool_ : primary_pool_;
    const size_t n_spans = final_spans.size();
    std::vector<std::string> raw_pieces(n_spans);
    if (!direct_engine_ && n_spans > 1 && pool.Size() > 1) {
      const size_t n_threads = std::min(pool.Size(), n_spans);
      std::atomic<size_t> next_idx{0};
      auto worker_fn = [&]() {
        while (true) {
          const size_t idx = next_idx.fetch_add(1);
          if (idx >= n_spans)
            break;
          const auto &sp = final_spans[idx];
          if (sp.end_sample > sp.start_sample) {
            raw_pieces[idx] = TranscribeOn(
                pool, audio.data() + sp.start_sample,
                static_cast<size_t>(sp.end_sample - sp.start_sample));
          }
        }
      };
      std::vector<std::thread> threads;
      threads.reserve(n_threads - 1);
      for (size_t t = 1; t < n_threads; ++t)
        threads.emplace_back(worker_fn);
      worker_fn();
      for (auto &th : threads)
        th.join();
    } else {
      for (size_t idx = 0; idx < n_spans; ++idx) {
        const auto &sp = final_spans[idx];
        if (sp.end_sample > sp.start_sample) {
          raw_pieces[idx] = TranscribeRaw(
              audio.data() + sp.start_sample,
              static_cast<size_t>(sp.end_sample - sp.start_sample));
        }
      }
    }

    std::vector<std::string> pieces;
    std::vector<bool> overlaps;
    pieces.reserve(n_spans);
    overlaps.reserve(n_spans);
    int64_t last_kept_end = -1;
    for (size_t idx = 0; idx < n_spans; ++idx) {
      if (raw_pieces[idx].empty())
        continue;
      const auto &sp = final_spans[idx];
      overlaps.push_back(last_kept_end >= 0 && sp.start_sample < last_kept_end);
      last_kept_end = sp.end_sample;
      pieces.push_back(std::move(raw_pieces[idx]));
    }
    return cpu_asr::SmartJoinChunks(pieces, overlaps);
  }

  ServerConfig cfg_;
  std::string resolved_kind_;
  std::unique_ptr<sglang_zipformer::DirectZipformerEngine> direct_engine_;
  RecognizerPool primary_pool_;
  RecognizerPool chunk_pool_;
  bool separate_pools_ = false;
  using VadPtr =
      std::unique_ptr<const SherpaOnnxVoiceActivityDetector,
                      decltype(&SherpaOnnxDestroyVoiceActivityDetector)>;
  struct CachedVad {
    VadOptions opts;
    VadPtr vad;
  };
  const SherpaOnnxVoiceActivityDetector *vad_ = nullptr;
  std::vector<CachedVad> vad_cache_;
  std::string vad_path_loaded_;
  std::once_flag stream_vad_once_;
  std::unique_ptr<sglang_silero::SileroStreamScorer> stream_vad_;
  std::mutex vad_mu_;
  std::atomic<int> active_{0};
};

class ClientTracker {
public:
  void begin(sock_t s) {
    std::lock_guard<std::mutex> lk(mu_);
    open_.push_back(s);
    ++active_;
  }

  void end(sock_t s) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      open_.erase(std::remove(open_.begin(), open_.end(), s), open_.end());
    }
    CloseSock(s);
    std::lock_guard<std::mutex> lk(mu_);
    if (--active_ == 0)
      cv_.notify_all();
  }

  void shutdown_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    for (sock_t s : open_) {
#ifdef _WIN32
      shutdown(s, SD_BOTH);
#else
      shutdown(s, SHUT_RDWR);
#endif
    }
    cv_.wait(lk, [&]() { return active_ == 0; });
  }

private:
  std::mutex mu_;
  std::condition_variable cv_;
  int active_ = 0;
  std::vector<sock_t> open_;
};

void HandleVadStream(sock_t client, const HttpRequest &req, Engine *engine) {
  std::string ws_key;
  if (!cpu_asr_http::IsWebSocketUpgrade(req, ws_key)) {
    SendHttpJson(client, 400, "Bad Request",
                 "{\"detail\":\"expected websocket upgrade\"}");
    return;
  }
  const auto *scorer = engine->EnsureStreamVad();
  if (!scorer) {
    SendHttpJson(client, 503, "Service Unavailable",
                 "{\"detail\":\"silero vad model is not loaded\"}");
    return;
  }
  if (!cpu_asr_http::SendWebSocketHandshake(client, ws_key)) {
    return;
  }

  constexpr size_t kMaxMessageBytes =
      30u * sglang_silero::SileroStreamScorer::kSampleRate * sizeof(float);
  sglang_silero::SileroStreamScorer::StreamState state;
  std::vector<float> pending;
  std::string fragments;

  while (true) {
    uint8_t opcode = 0;
    bool fin = false;
    std::string payload;
    if (!cpu_asr_http::ReadWebSocketFrame(client, opcode, fin, payload,
                                          kMaxMessageBytes)) {
      break;
    }
    if (opcode == 0x8) {
      cpu_asr_http::SendWebSocketFrame(client, 0x8, nullptr, 0);
      break;
    }
    if (opcode == 0x9) {
      cpu_asr_http::SendWebSocketFrame(client, 0xA, payload.data(),
                                       payload.size());
      continue;
    }
    if (opcode == 0xA)
      continue;
    if (opcode == 0x1 || fragments.size() + payload.size() > kMaxMessageBytes) {
      const char *msg =
          "{\"error\":\"Audio must be binary messages of at most 30 s.\"}";
      cpu_asr_http::SendWebSocketFrame(client, 0x1, msg, std::strlen(msg));
      break;
    }
    fragments.append(payload);
    if (!fin)
      continue;

    const std::string message = std::move(fragments);
    fragments.clear();
    if (message.size() % sizeof(float) != 0) {
      const char *msg =
          "{\"error\":\"Audio must be float32 little-endian samples.\"}";
      cpu_asr_http::SendWebSocketFrame(client, 0x1, msg, std::strlen(msg));
      break;
    }
    const size_t n_new = message.size() / sizeof(float);
    const size_t prev = pending.size();
    pending.resize(prev + n_new);
    if (n_new > 0) {
      std::memcpy(pending.data() + prev, message.data(), message.size());
    }
    bool all_finite = true;
    for (size_t i = prev; i < pending.size(); ++i) {
      if (!std::isfinite(pending[i])) {
        all_finite = false;
        break;
      }
    }
    if (!all_finite) {
      const char *msg = "{\"error\":\"Audio must be finite.\"}";
      cpu_asr_http::SendWebSocketFrame(client, 0x1, msg, std::strlen(msg));
      break;
    }
    constexpr size_t kChunk = sglang_silero::SileroStreamScorer::kChunkSamples;
    const size_t chunks = pending.size() / kChunk;
    float last_prob = -1.0f;
    try {
      for (size_t c = 0; c < chunks; ++c) {
        last_prob = scorer->ScoreChunk(pending.data() + c * kChunk, state);
      }
    } catch (...) {
      const char *msg = "{\"error\":\"voice activity inference failed\"}";
      cpu_asr_http::SendWebSocketFrame(client, 0x1, msg, std::strlen(msg));
      break;
    }
    if (chunks > 0) {
      pending.erase(pending.begin(),
                    pending.begin() +
                        static_cast<std::ptrdiff_t>(chunks * kChunk));
    }
    std::ostringstream js;
    if (chunks == 0) {
      js << "{\"probability\":null}";
    } else {
      js << "{\"probability\":" << last_prob << "}";
    }
    const std::string reply = js.str();
    if (!cpu_asr_http::SendWebSocketFrame(client, 0x1, reply.data(),
                                          reply.size())) {
      break;
    }
  }
}

void HandleClient(sock_t client, Engine *engine, const ServerConfig *cfg) {
  HttpRequest req;
  if (!ReadHttpRequest(client, req)) {
    return;
  }

  if (req.method == "GET" && req.path == "/health") {
    std::ostringstream js;
    js << "{\"status\":\"healthy\",\"running\":true,\"request_states\":{"
          "\"running\":"
       << engine->active_counter().load() << "}}";
    SendHttpJson(client, 200, "OK", js.str());
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    const std::string js = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                           JsonEscape(cfg->model_name) +
                           "\",\"object\":\"model\"}]}";
    SendHttpJson(client, 200, "OK", js);
    return;
  }

  if (req.method == "GET" && req.path == "/v1/vad/stream") {
    HandleVadStream(client, req, engine);
    return;
  }

  if (req.method == "POST" && req.path == "/v1/vad/speech_timestamps") {
    auto ct_it = req.headers.find("content-type");
    auto parts = ParseMultipart(ct_it != req.headers.end() ? ct_it->second : "",
                                req.body);
    auto fit = parts.find("file");
    if (fit == parts.end()) {
      SendHttpJson(client, 400, "Bad Request",
                   "{\"detail\":\"file is required\"}");
      return;
    }
    try {
      const auto wav = DecodeWav(fit->second.data);
      auto opts = engine->DefaultVadOptions();
      auto parse_float = [&](const char *key, float &dst, float scale,
                             bool probability) {
        auto it = parts.find(key);
        if (it == parts.end() || it->second.data.empty())
          return;
        size_t parsed = 0;
        const float val = std::stof(it->second.data, &parsed);
        if (parsed != it->second.data.size() || !std::isfinite(val))
          throw std::invalid_argument(std::string(key) + " must be a number");
        if (probability && (val < 0.0f || val > 1.0f))
          throw std::invalid_argument(std::string(key) +
                                      " must be a number in [0, 1]");
        if (!probability && val < 0.0f)
          throw std::invalid_argument(std::string(key) +
                                      " must be non-negative");
        dst = val * scale;
      };
      parse_float("threshold", opts.threshold, 1.0f, true);
      parse_float("min_speech_duration_ms", opts.min_speech_duration, 1e-3f,
                  false);
      parse_float("min_silence_duration_ms", opts.min_silence_duration, 1e-3f,
                  false);
      parse_float("speech_pad_ms", opts.speech_pad_s, 1e-3f, false);
      const auto segs = engine->DetectSpeech(wav.samples_16k, &opts);
      std::ostringstream js;
      js << "{\"sample_rate\":16000,\"timestamps\":[";
      for (size_t i = 0; i < segs.size(); ++i) {
        if (i > 0)
          js << ",";
        js << "{\"start\":" << segs[i].start_sample
           << ",\"end\":" << segs[i].end_sample << "}";
      }
      js << "]}";
      SendHttpJson(client, 200, "OK", js.str());
    } catch (const std::invalid_argument &e) {
      SendHttpJson(client, 400, "Bad Request",
                   "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
    } catch (const std::out_of_range &) {
      SendHttpJson(client, 400, "Bad Request",
                   "{\"detail\":\"an option is out of range\"}");
    } catch (const std::exception &e) {
      SendHttpJson(client, 500, "Internal Server Error",
                   "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
    }
    return;
  }

  if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
    auto ct_it = req.headers.find("content-type");
    auto parts = ParseMultipart(ct_it != req.headers.end() ? ct_it->second : "",
                                req.body);
    auto fit = parts.find("file");
    if (fit == parts.end()) {
      SendHttpJson(client, 400, "Bad Request",
                   "{\"detail\":\"file is required\"}");
      return;
    }
    bool stream = false;
    if (auto it = parts.find("stream"); it != parts.end()) {
      const std::string v = LowerAscii(it->second.data);
      stream = (v == "1" || v == "true" || v == "yes" || v == "on");
    }
    bool apply_itn = cfg->use_itn;
    if (auto it = parts.find("itn"); it != parts.end()) {
      const std::string v = LowerAscii(it->second.data);
      if (v == "0" || v == "false" || v == "off" || v == "no")
        apply_itn = false;
      else if (v == "1" || v == "true" || v == "on" || v == "yes")
        apply_itn = true;
    }
    std::string lang = "auto";
    if (auto it = parts.find("language");
        it != parts.end() && !it->second.data.empty()) {
      lang = it->second.data;
    }

    WavDecodeResult wav;
    try {
      wav = DecodeWav(fit->second.data);
    } catch (const std::exception &e) {
      SendHttpJson(client, 400, "Bad Request",
                   "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
      return;
    }

    engine->active_counter().fetch_add(1);
    if (!stream) {
      try {
        const std::string txt =
            engine->TranscribeSelective(wav.samples_16k, apply_itn);
        SendHttpJson(client, 200, "OK",
                     "{\"text\":\"" + JsonEscape(txt) + "\"}");
      } catch (const std::exception &e) {
        SendHttpJson(client, 500, "Internal Server Error",
                     "{\"detail\":\"" + JsonEscape(e.what()) + "\"}");
      }
      engine->active_counter().fetch_sub(1);
      return;
    }

    const std::string hdr = "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n";
    if (!SendAll(client, hdr.data(), hdr.size())) {
      engine->active_counter().fetch_sub(1);
      return;
    }

    auto fut = std::async(std::launch::async, [&]() {
      return engine->TranscribeSelective(wav.samples_16k, apply_itn);
    });
    bool disconnected = false;
    while (fut.wait_for(std::chrono::milliseconds(250)) !=
           std::future_status::ready) {
      if (!SendAll(client, ":\n\n", 3)) {
        disconnected = true;
        break;
      }
    }
    try {
      const std::string txt = fut.get();
      if (!disconnected) {
        const std::string ev =
            "data: {\"type\":\"transcript.text.done\",\"text\":\"" +
            JsonEscape(txt) +
            "\",\"generation_metadata\":{\"generated_token_count\":0,"
            "\"language\":\"" +
            JsonEscape(lang) + "\",\"finish_reason\":\"stop\"}}\n\n";
        SendAll(client, ev.data(), ev.size());
      }
    } catch (...) {
      if (!disconnected) {
        const char *err_ev = "data: "
                             "{\"type\":\"error\",\"error\":{\"type\":\"server_"
                             "error\",\"code\":\"transcription_failed\"}}\n\n";
        SendAll(client, err_ev, std::strlen(err_ev));
      }
    }
    if (!disconnected) {
      const char *done_ev = "data: [DONE]\n\n";
      SendAll(client, done_ev, std::strlen(done_ev));
    }
    engine->active_counter().fetch_sub(1);
    return;
  }

  SendHttpJson(client, 404, "Not Found", "{\"detail\":\"not found\"}");
}

ServerConfig ParseArgs(int argc, const char *const *argv) {
  ServerConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument(f + " requires a value");
      return argv[++i];
    };
    if (f == "--supervised")
      cfg.supervised = true;
    else if (f == "--no-vad")
      cfg.use_vad = false;
    else if (f == "--vad-short")
      cfg.vad_short = true;
    else if (f == "--no-itn")
      cfg.use_itn = false;
    else if (f == "--no-direct")
      cfg.direct_xasr = false;
    else if (f == "--direct")
      cfg.direct_xasr = true;
    else if (f == "--fp32")
      cfg.prefer_fp32 = true;
    else if (f == "--host")
      cfg.host = need();
    else if (f == "--port")
      cfg.port = std::stoi(need());
    else if (f == "--model-directory" || f == "--model-path")
      cfg.model_dir = need();
    else if (f == "--model-kind")
      cfg.model_kind = need();
    else if (f == "--model-name")
      cfg.model_name = need();
    else if (f == "--vad-model")
      cfg.vad_model = need();
    else if (f == "--threads")
      cfg.threads = std::max(1, std::stoi(need()));
    else if (f == "--workers")
      cfg.workers = std::max(1, std::stoi(need()));
    else if (f == "--chunk-threads")
      cfg.chunk_threads = std::max(0, std::stoi(need()));
    else if (f == "--decoding-method")
      cfg.decoding_method = need();
    else if (f == "--max-active-paths")
      cfg.max_active_paths = std::max(1, std::stoi(need()));
    else if (f == "--hotwords-file")
      cfg.hotwords_file = need();
    else if (f == "--hotwords-score")
      cfg.hotwords_score = std::stof(need());
    else if (f == "--encoder")
      cfg.encoder = need();
    else if (f == "--decoder")
      cfg.decoder = need();
    else if (f == "--joiner")
      cfg.joiner = need();
    else if (f == "--tokens")
      cfg.tokens = need();
    else if (f == "--vad-bypass-max-s")
      cfg.vad_bypass_max_s = std::stof(need());
    else if (f == "--vad-chunk-max-s")
      cfg.vad_chunk_max_s = std::stof(need());
    else if (f == "--itn") {
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        const std::string v = LowerAscii(need());
        cfg.use_itn = !(v == "off" || v == "0" || v == "false" || v == "no");
      } else {
        cfg.use_itn = true;
      }
    } else if (f == "--cache-limit-mb") {
      // Accepted for CLI parity with GPU servers; CPU inference keeps no GPU
      // cache.
      const int mb = std::stoi(need());
      if (mb < 0)
        throw std::invalid_argument("--cache-limit-mb must be non-negative");
    } else if (f == "--startup-timeout-s" || f == "--draft-model-path") {
      (void)need();
    } else if (f == "--help" || f == "-h") {
      std::cout
          << "Usage: cpu_asr_server --model-directory DIR [--host 127.0.0.1] "
             "[--port 0] [--threads 4] [--vad-model PATH] [--supervised]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument " + f);
    }
  }
  if (cfg.model_dir.empty())
    throw std::invalid_argument("--model-directory is required");
  if (cfg.model_name.empty())
    cfg.model_name = "voxt-cpu-asr";
  return cfg;
}

} // namespace

int main(int argc, char **argv) {
  cpu_asr_http::WinsockGuard wsa_guard;
  if (!wsa_guard.ok) {
    std::cerr << "WSAStartup failed\n";
    return 1;
  }
#ifndef _WIN32
  std::signal(SIGPIPE, SIG_IGN);
#endif

  ServerConfig cfg;
  std::vector<std::string> utf8_args;
  std::vector<const char *> arg_ptrs;
#ifdef _WIN32
  utf8_args = cpu_asr_http::GetCommandLineArgsUtf8();
  if (!utf8_args.empty()) {
    arg_ptrs.reserve(utf8_args.size());
    for (const auto &s : utf8_args)
      arg_ptrs.push_back(s.c_str());
  }
#endif
  const int eff_argc =
      arg_ptrs.empty() ? argc : static_cast<int>(arg_ptrs.size());
  const char *const *eff_argv = arg_ptrs.empty() ? argv : arg_ptrs.data();
  try {
    cfg = ParseArgs(eff_argc, eff_argv);
  } catch (const std::exception &e) {
    std::cerr << eff_argv[0] << ": " << e.what() << "\n";
    return 2;
  }
  cfg.exe_dir = cpu_asr_http::ResolveExecutableDir(eff_argv[0]);

  std::atomic<bool> stop_flag{false};
  std::thread stdin_thread;
  if (cfg.supervised) {
    stdin_thread = std::thread([&]() {
      std::string line;
      while (std::getline(std::cin, line)) {
        if (Contains(line, "\"shutdown\"")) {
          stop_flag.store(true);
          return;
        }
      }
      stop_flag.store(true);
    });
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<Engine> engine;
  try {
    engine = std::make_unique<Engine>(cfg);
  } catch (const std::exception &e) {
    if (cfg.supervised) {
      std::cout << "{\"event\":\"failed\",\"reason\":\"" << JsonEscape(e.what())
                << "\"}" << std::endl;
    } else {
      std::cerr << "load failed: " << e.what() << "\n";
    }
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();

  const sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv == kInvalidSock) {
    std::cerr << "socket() failed\n";
    return 1;
  }
  const int yes = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR,
             reinterpret_cast<const char *>(&yes), sizeof(yes));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
  inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);
  if (bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
      listen(srv, 64) != 0) {
    std::cerr << "bind/listen failed\n";
    CloseSock(srv);
    return 1;
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  getsockname(srv, reinterpret_cast<sockaddr *>(&bound), &blen);
  const int actual_port = ntohs(bound.sin_port);

  std::cout << "{\"event\":\"ready\",\"host\":\"" << JsonEscape(cfg.host)
            << "\",\"port\":" << actual_port << ",\"model_name\":\""
            << JsonEscape(cfg.model_name) << "\",\"server_pid\":" << GetPid()
            << ",\"startup_s\":" << load_s << ",\"vad\":\""
            << JsonEscape(engine->vad_path()) << "\"}" << std::endl;

  auto tracker = std::make_shared<ClientTracker>();
  while (!stop_flag.load()) {
#ifdef _WIN32
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(srv, &rfds);
    TIMEVAL tv{0, 100000};
    const int rc = select(0, &rfds, nullptr, nullptr, &tv);
#else
    pollfd pfd{srv, POLLIN, 0};
    const int rc = poll(&pfd, 1, 100);
#endif
    if (rc <= 0)
      continue;
    const sock_t cli = accept(srv, nullptr, nullptr);
    if (cli == kInvalidSock)
      continue;
    if (stop_flag.load()) {
      CloseSock(cli);
      continue;
    }
    tracker->begin(cli);
    std::thread([cli, tracker, eng = engine.get(), &cfg]() {
      HandleClient(cli, eng, &cfg);
      tracker->end(cli);
    }).detach();
  }

  CloseSock(srv);
  tracker->shutdown_and_wait();
  if (stdin_thread.joinable())
    stdin_thread.join();
  if (cfg.supervised) {
    std::cout << "{\"event\":\"stopped\"}" << std::endl;
  }
  return 0;
}
