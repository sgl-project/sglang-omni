#pragma once

#include "kaldi_fbank.hpp"
#include "onnxruntime_c_api.h"
#include "xasr_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sglang_zipformer {

namespace pb {

inline uint64_t ReadVarint(const uint8_t *&p, const uint8_t *end) {
  uint64_t res = 0;
  int shift = 0;
  while (p < end) {
    uint8_t b = *p++;
    res |= static_cast<uint64_t>(b & 0x7Fu) << shift;
    if ((b & 0x80u) == 0)
      return res;
    shift += 7;
  }
  return res;
}

inline void SkipField(const uint8_t *&p, const uint8_t *end, uint32_t wire) {
  switch (wire) {
  case 0:
    (void)ReadVarint(p, end);
    break;
  case 1:
    p = std::min(end, p + 8);
    break;
  case 2: {
    uint64_t len = ReadVarint(p, end);
    p = (len <= static_cast<uint64_t>(end - p)) ? (p + len) : end;
    break;
  }
  case 5:
    p = std::min(end, p + 4);
    break;
  default:
    p = end;
    break;
  }
}

struct RawTensor {
  std::string name;
  int32_t data_type = 0;
  std::vector<int64_t> dims;
  std::vector<uint8_t> bytes; // unified little-endian payload
};

inline void ParseTensorProto(const uint8_t *data, size_t len, RawTensor &out) {
  const uint8_t *p = data;
  const uint8_t *end = data + len;
  std::vector<float> float_data;
  std::vector<int32_t> int32_data;
  while (p < end) {
    uint64_t tag = ReadVarint(p, end);
    uint32_t field = static_cast<uint32_t>(tag >> 3);
    uint32_t wire = static_cast<uint32_t>(tag & 7);
    if (field == 1 && wire == 0) {
      out.dims.push_back(static_cast<int64_t>(ReadVarint(p, end)));
    } else if (field == 1 && wire == 2) {
      uint64_t blen = ReadVarint(p, end);
      const uint8_t *sub_end =
          (blen <= static_cast<uint64_t>(end - p)) ? (p + blen) : end;
      while (p < sub_end)
        out.dims.push_back(static_cast<int64_t>(ReadVarint(p, sub_end)));
    } else if (field == 2 && wire == 0) {
      out.data_type = static_cast<int32_t>(ReadVarint(p, end));
    } else if (field == 4 && wire == 2) {
      uint64_t blen = ReadVarint(p, end);
      size_t n = static_cast<size_t>(blen / 4);
      size_t old = float_data.size();
      float_data.resize(old + n);
      if (blen <= static_cast<uint64_t>(end - p)) {
        std::memcpy(float_data.data() + old, p, n * 4);
        p += blen;
      } else {
        p = end;
      }
    } else if (field == 4 && wire == 5) {
      if (end - p >= 4) {
        float v;
        std::memcpy(&v, p, 4);
        float_data.push_back(v);
        p += 4;
      } else {
        p = end;
      }
    } else if (field == 7 && wire == 0) {
      int32_data.push_back(static_cast<int32_t>(ReadVarint(p, end)));
    } else if (field == 7 && wire == 2) {
      uint64_t blen = ReadVarint(p, end);
      const uint8_t *sub_end =
          (blen <= static_cast<uint64_t>(end - p)) ? (p + blen) : end;
      while (p < sub_end)
        int32_data.push_back(static_cast<int32_t>(ReadVarint(p, sub_end)));
    } else if (field == 8 && wire == 2) {
      uint64_t slen = ReadVarint(p, end);
      size_t copy_len = (slen <= static_cast<uint64_t>(end - p))
                            ? static_cast<size_t>(slen)
                            : static_cast<size_t>(end - p);
      out.name.assign(reinterpret_cast<const char *>(p), copy_len);
      p += copy_len;
    } else if (field == 9 && wire == 2) {
      uint64_t rlen = ReadVarint(p, end);
      size_t copy_len = (rlen <= static_cast<uint64_t>(end - p))
                            ? static_cast<size_t>(rlen)
                            : static_cast<size_t>(end - p);
      out.bytes.assign(p, p + copy_len);
      p += copy_len;
    } else {
      SkipField(p, end, wire);
    }
  }
  if (out.bytes.empty()) {
    if (!float_data.empty()) {
      out.bytes.resize(float_data.size() * sizeof(float));
      std::memcpy(out.bytes.data(), float_data.data(), out.bytes.size());
    } else if (!int32_data.empty()) {
      out.bytes.resize(int32_data.size() * sizeof(int32_t));
      std::memcpy(out.bytes.data(), int32_data.data(), out.bytes.size());
    }
  }
}

inline std::filesystem::path PathFromUtf8(const std::string &utf8_path) {
#ifdef _WIN32
  if (utf8_path.empty())
    return {};
  const int wlen =
      MultiByteToWideChar(CP_UTF8, 0, utf8_path.data(),
                          static_cast<int>(utf8_path.size()), nullptr, 0);
  if (wlen <= 0)
    return {};
  std::wstring out(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8_path.data(),
                      static_cast<int>(utf8_path.size()), &out[0], wlen);
  return std::filesystem::path(out);
#else
  return std::filesystem::path(utf8_path);
#endif
}

inline std::vector<RawTensor>
LoadOnnxInitializers(const std::string &onnx_path) {
  std::ifstream ifs(PathFromUtf8(onnx_path), std::ios::binary | std::ios::ate);
  if (!ifs)
    throw std::runtime_error("Cannot open ONNX file: " + onnx_path);
  size_t fsz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(fsz);
  if (!ifs.read(reinterpret_cast<char *>(buf.data()),
                static_cast<std::streamsize>(fsz))) {
    throw std::runtime_error("Failed reading ONNX file: " + onnx_path);
  }

  std::vector<RawTensor> out;
  const uint8_t *p = buf.data();
  const uint8_t *end = buf.data() + buf.size();
  while (p < end) {
    uint64_t tag = ReadVarint(p, end);
    uint32_t field = static_cast<uint32_t>(tag >> 3);
    uint32_t wire = static_cast<uint32_t>(tag & 7);
    if (field == 7 && wire == 2) {
      uint64_t glen = ReadVarint(p, end);
      const uint8_t *gp = p;
      const uint8_t *gend =
          (glen <= static_cast<uint64_t>(end - p)) ? (p + glen) : end;
      while (gp < gend) {
        uint64_t gtag = ReadVarint(gp, gend);
        uint32_t gfield = static_cast<uint32_t>(gtag >> 3);
        uint32_t gwire = static_cast<uint32_t>(gtag & 7);
        if (gfield == 5 && gwire == 2) {
          uint64_t tlen = ReadVarint(gp, gend);
          size_t clen = (tlen <= static_cast<uint64_t>(gend - gp))
                            ? static_cast<size_t>(tlen)
                            : static_cast<size_t>(gend - gp);
          RawTensor t;
          ParseTensorProto(gp, clen, t);
          out.push_back(std::move(t));
          gp += clen;
        } else {
          SkipField(gp, gend, gwire);
        }
      }
      p = gend;
    } else {
      SkipField(p, end, wire);
    }
  }
  return out;
}

} // namespace pb

// Fast UTF-8 / CJK classification for BPE piece detokenization matching
// sherpa-onnx Zipformer
inline bool DecodeUtf8Char(const char *s, size_t len, uint32_t &cp,
                           size_t &clen) {
  if (len == 0)
    return false;
  unsigned char b0 = static_cast<unsigned char>(s[0]);
  if (b0 < 0x80) {
    cp = b0;
    clen = 1;
    return true;
  }
  if ((b0 & 0xE0) == 0xC0 && len >= 2) {
    cp = ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[1]) & 0x3F);
    clen = 2;
    return true;
  }
  if ((b0 & 0xF0) == 0xE0 && len >= 3) {
    cp = ((b0 & 0x0F) << 12) |
         ((static_cast<unsigned char>(s[1]) & 0x3F) << 6) |
         (static_cast<unsigned char>(s[2]) & 0x3F);
    clen = 3;
    return true;
  }
  if ((b0 & 0xF8) == 0xF0 && len >= 4) {
    cp = ((b0 & 0x07) << 18) |
         ((static_cast<unsigned char>(s[1]) & 0x3F) << 12) |
         ((static_cast<unsigned char>(s[2]) & 0x3F) << 6) |
         (static_cast<unsigned char>(s[3]) & 0x3F);
    clen = 4;
    return true;
  }
  cp = b0;
  clen = 1;
  return true;
}

inline bool IsCjkOrFullwidth(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
         (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF);
}

inline bool IsCjkPunct(uint32_t cp) {
  return cp == 0xFF0C || cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F ||
         cp == 0x3001 || cp == 0xFF1B || cp == 0xFF1A;
}

inline bool IsAsciiPunct(uint32_t cp) {
  return cp == ',' || cp == '.' || cp == '!' || cp == '?' || cp == ':' ||
         cp == ';';
}

inline std::string DetokenizeBpePieces(const std::vector<std::string> &pieces) {
  std::string raw;
  raw.reserve(pieces.size() * 4);
  for (const auto &p : pieces)
    raw += p;

  // Replace SentencePiece U+2581 (\xe2\x96\x81) with space
  std::string sp;
  sp.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    if (i + 2 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2 &&
        static_cast<unsigned char>(raw[i + 1]) == 0x96 &&
        static_cast<unsigned char>(raw[i + 2]) == 0x81) {
      sp.push_back(' ');
      i += 3;
    } else {
      sp.push_back(raw[i++]);
    }
  }

  // Decode into codepoint spans and collapse intra-CJK spaces cleanly
  struct Span {
    uint32_t cp;
    size_t off;
    size_t len;
  };
  std::vector<Span> spans;
  spans.reserve(sp.size());
  for (size_t i = 0; i < sp.size();) {
    uint32_t cp = 0;
    size_t cl = 1;
    DecodeUtf8Char(sp.data() + i, sp.size() - i, cp, cl);
    spans.push_back({cp, i, cl});
    i += cl;
  }

  std::string out;
  out.reserve(sp.size());
  size_t n = spans.size();
  for (size_t idx = 0; idx < n; ++idx) {
    if (spans[idx].cp == ' ') {
      if (out.empty())
        continue;
      // Collapse consecutive spaces
      if (idx + 1 < n && spans[idx + 1].cp == ' ')
        continue;
      if (idx + 1 >= n)
        continue;
      // Look at previous emitted non-space cp and next non-space cp
      uint32_t prev_cp = 0;
      for (size_t j = idx; j > 0; --j) {
        if (spans[j - 1].cp != ' ') {
          prev_cp = spans[j - 1].cp;
          break;
        }
      }
      uint32_t next_cp = spans[idx + 1].cp;
      if (IsCjkOrFullwidth(prev_cp) && IsCjkOrFullwidth(next_cp))
        continue;
      if (IsCjkPunct(next_cp) || IsAsciiPunct(next_cp))
        continue;
      out.push_back(' ');
    } else {
      out.append(sp, spans[idx].off, spans[idx].len);
    }
  }
  return out;
}

inline const OrtApiBase *ResolveOrtApiBase() {
#ifdef _WIN32
  using Fn = const OrtApiBase *(ORT_API_CALL *)(void);
  HMODULE mod = GetModuleHandleA("onnxruntime.dll");
  if (!mod)
    mod = LoadLibraryA("onnxruntime.dll");
  if (!mod)
    throw std::runtime_error("Failed to locate or load onnxruntime.dll");
  auto fn = reinterpret_cast<Fn>(GetProcAddress(mod, "OrtGetApiBase"));
  if (!fn)
    throw std::runtime_error(
        "Failed to resolve OrtGetApiBase from onnxruntime.dll");
  return fn();
#else
  return OrtGetApiBase();
#endif
}

class DirectZipformerEngine {
public:
  DirectZipformerEngine(const std::string &encoder_path,
                        const std::string &decoder_path,
                        const std::string &joiner_path,
                        const std::string &tokens_path, int intra_threads) {
    LoadTokens(tokens_path);
    LoadDecoderWeights(decoder_path);
    LoadJoinerWeights(joiner_path);

    dec_cache_.resize(2048);
    const OrtApiBase *base = ResolveOrtApiBase();
    g_ort_ = base->GetApi(17);
    if (!g_ort_)
      throw std::runtime_error("OrtGetApiBase()->GetApi(17) returned null");
    CheckOrt(g_ort_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "sgl_xasr", &env_));
    CheckOrt(g_ort_->CreateSessionOptions(&so_));
    CheckOrt(g_ort_->SetIntraOpNumThreads(so_, std::max(1, intra_threads)));
    CheckOrt(g_ort_->SetInterOpNumThreads(so_, 1));
    CheckOrt(g_ort_->SetSessionExecutionMode(so_, ORT_SEQUENTIAL));
    CheckOrt(g_ort_->SetSessionGraphOptimizationLevel(so_, ORT_ENABLE_ALL));
    CheckOrt(g_ort_->EnableCpuMemArena(so_));
    CheckOrt(g_ort_->EnableMemPattern(so_));
    CheckOrt(g_ort_->AddSessionConfigEntry(
        so_, "session.intra_op.allow_spinning", "1"));
    CheckOrt(sglang_xasr_ops::RegisterSglangXasrDomain(so_, base));

#ifdef _WIN32
    int wlen =
        MultiByteToWideChar(CP_UTF8, 0, encoder_path.c_str(), -1, nullptr, 0);
    std::wstring wenc(wlen > 0 ? wlen - 1 : 0, L'\0');
    if (wlen > 1)
      MultiByteToWideChar(CP_UTF8, 0, encoder_path.c_str(), -1, &wenc[0], wlen);
    CheckOrt(g_ort_->CreateSession(env_, wenc.c_str(), so_, &enc_sess_));
#else
    CheckOrt(
        g_ort_->CreateSession(env_, encoder_path.c_str(), so_, &enc_sess_));
#endif
    CheckOrt(g_ort_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                         &mem_));

    OrtAllocator *alloc = nullptr;
    CheckOrt(g_ort_->GetAllocatorWithDefaultOptions(&alloc));
    char *in0 = nullptr;
    char *in1 = nullptr;
    char *out0 = nullptr;
    char *out1 = nullptr;
    CheckOrt(g_ort_->SessionGetInputName(enc_sess_, 0, alloc, &in0));
    CheckOrt(g_ort_->SessionGetInputName(enc_sess_, 1, alloc, &in1));
    CheckOrt(g_ort_->SessionGetOutputName(enc_sess_, 0, alloc, &out0));
    CheckOrt(g_ort_->SessionGetOutputName(enc_sess_, 1, alloc, &out1));
    in_name0_ = in0;
    in_name1_ = in1;
    out_name0_ = out0;
    out_name1_ = out1;
    alloc->Free(alloc, in0);
    alloc->Free(alloc, in1);
    alloc->Free(alloc, out0);
    alloc->Free(alloc, out1);
  }

  ~DirectZipformerEngine() {
    if (mem_ && g_ort_)
      g_ort_->ReleaseMemoryInfo(mem_);
    if (enc_sess_ && g_ort_)
      g_ort_->ReleaseSession(enc_sess_);
    if (so_ && g_ort_)
      g_ort_->ReleaseSessionOptions(so_);
    if (env_ && g_ort_)
      g_ort_->ReleaseEnv(env_);
  }

  std::string Transcribe(const float *samples, size_t n_samples) {
    if (n_samples == 0)
      return "";

    std::vector<float> feats;
    int32_t T_valid = 0, T_padded = 0;
    fbank_.Compute(samples, n_samples, feats, T_valid, T_padded, true);
    if (T_valid == 0 || T_padded == 0)
      return "";

    int64_t x_dims[3] = {1, T_padded, 80};
    int64_t len_dims[1] = {1};
    int32_t x_len_i32 = T_valid;
    OrtValue *x_val = nullptr;
    OrtValue *len_val = nullptr;
    CheckOrt(g_ort_->CreateTensorWithDataAsOrtValue(
        mem_, feats.data(), feats.size() * sizeof(float), x_dims, 3,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x_val));
    CheckOrt(g_ort_->CreateTensorWithDataAsOrtValue(
        mem_, &x_len_i32, sizeof(int32_t), len_dims, 1,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &len_val));

    const char *in_names[2] = {in_name0_.c_str(), in_name1_.c_str()};
    const char *out_names[2] = {out_name0_.c_str(), out_name1_.c_str()};
    const OrtValue *ins[2] = {x_val, len_val};
    OrtValue *outs[2] = {nullptr, nullptr};

    // Serialize ORT Encoder intra-op threadpool session runs cleanly for
    // single-stream determinism
    {
      std::lock_guard<std::mutex> lk(mu_);
      CheckOrt(g_ort_->Run(enc_sess_, nullptr, in_names, ins, 2, out_names, 2,
                           outs));
    }
    g_ort_->ReleaseValue(x_val);
    g_ort_->ReleaseValue(len_val);

    const float *enc_out = nullptr;
    const int32_t *enc_len_ptr = nullptr;
    CheckOrt(g_ort_->GetTensorData(outs[0],
                                   reinterpret_cast<const void **>(&enc_out)));
    CheckOrt(g_ort_->GetTensorData(
        outs[1], reinterpret_cast<const void **>(&enc_len_ptr)));
    const int32_t nf = enc_len_ptr ? enc_len_ptr[0] : 0;

    std::vector<std::string> pieces;
    pieces.reserve(64);
    int32_t t0 = 0, t1 = 0; // context_size = 2, blank = 0
    alignas(32) float dec_vec[512];
    RunDecoderCached(t0, t1, dec_vec);

    constexpr int32_t kMaxSymbolsPerFrame = 8;
    for (int32_t k = 0; k < nf; ++k) {
      const float *ek = enc_out + static_cast<size_t>(k) * 512;
      for (int32_t sym = 0; sym < kMaxSymbolsPerFrame; ++sym) {
        int32_t tid = RunJoinerArgmax(ek, dec_vec);
        if (tid <= 0 || static_cast<size_t>(tid) >= id2token_.size())
          break;
        if (tid != 1)
          pieces.push_back(id2token_[tid]); // skip <sos/eos>=1 if ever emitted
        t0 = t1;
        t1 = tid;
        RunDecoderCached(t0, t1, dec_vec);
      }
    }

    g_ort_->ReleaseValue(outs[0]);
    g_ort_->ReleaseValue(outs[1]);
    return DetokenizeBpePieces(pieces);
  }

private:
  static constexpr int32_t kDim = 512;

  const OrtApi *g_ort_ = nullptr;
  OrtEnv *env_ = nullptr;
  OrtSessionOptions *so_ = nullptr;
  OrtSession *enc_sess_ = nullptr;
  OrtMemoryInfo *mem_ = nullptr;
  std::string in_name0_, in_name1_, out_name0_, out_name1_;
  std::mutex mu_;

  sglang_fbank::KaldiFbank80 fbank_;
  std::vector<std::string> id2token_;

  // Decoder weights
  int32_t vocab_size_ = 5000;
  std::vector<float> emb_;        // [V, 512]
  std::vector<float> conv_w0_;    // [512, 4]
  std::vector<float> conv_w1_;    // [512, 4]
  std::vector<float> dec_proj_w_; // [512, 512]
  std::vector<float> dec_proj_b_; // [512]

  // Decoder bigram cache (2048 open-addressed slots)
  struct DecCacheEntry {
    uint64_t key = UINT64_MAX;
    std::array<float, 512> val{};
  };
  mutable std::mutex dec_cache_mu_;
  mutable std::vector<DecCacheEntry> dec_cache_;

  // Joiner weights
  std::vector<int8_t> joi_w_;     // [V, 512] row-major!
  std::vector<int32_t> joi_wsum_; // [V]
  std::vector<float> joi_bias_;   // [V]
  float joi_w_scale_ = 1.0f;
  int32_t joi_w_zp_ = 0;

  void CheckOrt(OrtStatus *st) const {
    if (st) {
      std::string msg = g_ort_->GetErrorMessage(st);
      g_ort_->ReleaseStatus(st);
      throw std::runtime_error("ORT error: " + msg);
    }
  }

  void LoadTokens(const std::string &path) {
    std::ifstream ifs(pb::PathFromUtf8(path));
    if (!ifs)
      throw std::runtime_error("Cannot open tokens.txt: " + path);
    std::string line;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      size_t sp = line.rfind(' ');
      if (sp == std::string::npos)
        continue;
      std::string tok = line.substr(0, sp);
      int32_t id = std::stoi(line.substr(sp + 1));
      if (id >= 0) {
        if (static_cast<size_t>(id) >= id2token_.size())
          id2token_.resize(static_cast<size_t>(id) + 1);
        id2token_[id] = std::move(tok);
      }
    }
  }

  void LoadDecoderWeights(const std::string &path) {
    auto inits = pb::LoadOnnxInitializers(path);
    const pb::RawTensor *t_emb = nullptr;
    const pb::RawTensor *t_conv = nullptr;
    const pb::RawTensor *t_pw = nullptr;
    const pb::RawTensor *t_pb = nullptr;
    for (const auto &t : inits) {
      if (t.name == "decoder.embedding.weight")
        t_emb = &t;
      else if (t.name == "decoder.conv.weight")
        t_conv = &t;
      else if (t.name == "decoder_proj.weight")
        t_pw = &t;
      else if (t.name == "decoder_proj.bias")
        t_pb = &t;
    }
    if (!t_emb || !t_conv || !t_pw || !t_pb || t_emb->dims.size() != 2 ||
        t_emb->dims[1] != kDim) {
      throw std::runtime_error("Unsupported Zipformer decoder structure in " +
                               path);
    }
    vocab_size_ = static_cast<int32_t>(t_emb->dims[0]);
    emb_.resize(static_cast<size_t>(vocab_size_) * kDim);
    std::memcpy(emb_.data(), t_emb->bytes.data(), emb_.size() * sizeof(float));

    // conv.weight is [512, 4, 2] -> split into conv_w0_[512, 4] & conv_w1_[512,
    // 4]
    if (t_conv->bytes.size() != 512u * 4u * 2u * sizeof(float)) {
      throw std::runtime_error("Unexpected decoder.conv.weight size");
    }
    const float *cw = reinterpret_cast<const float *>(t_conv->bytes.data());
    conv_w0_.resize(512 * 4);
    conv_w1_.resize(512 * 4);
    for (int c = 0; c < 512; ++c) {
      for (int i = 0; i < 4; ++i) {
        conv_w0_[c * 4 + i] = cw[(c * 4 + i) * 2 + 0];
        conv_w1_[c * 4 + i] = cw[(c * 4 + i) * 2 + 1];
      }
    }

    dec_proj_w_.resize(512 * 512);
    dec_proj_b_.resize(512);
    std::memcpy(dec_proj_w_.data(), t_pw->bytes.data(),
                512 * 512 * sizeof(float));
    std::memcpy(dec_proj_b_.data(), t_pb->bytes.data(), 512 * sizeof(float));
  }

  void LoadJoinerWeights(const std::string &path) {
    auto inits = pb::LoadOnnxInitializers(path);
    const pb::RawTensor *t_w = nullptr;
    const pb::RawTensor *t_ws = nullptr;
    const pb::RawTensor *t_wz = nullptr;
    const pb::RawTensor *t_b = nullptr;
    for (const auto &t : inits) {
      if (t.name == "output_linear.weight_quantized")
        t_w = &t;
      else if (t.name == "output_linear.weight_scale")
        t_ws = &t;
      else if (t.name == "output_linear.weight_zero_point")
        t_wz = &t;
      else if (t.name == "output_linear.bias")
        t_b = &t;
    }
    if (!t_w || !t_ws || !t_b || t_w->dims.size() != 2 ||
        t_w->dims[0] != kDim) {
      throw std::runtime_error(
          "Unsupported Zipformer int8 joiner structure in " + path);
    }
    int32_t V = static_cast<int32_t>(t_w->dims[1]);
    if (V != vocab_size_)
      vocab_size_ = V;
    if (t_ws->bytes.size() != sizeof(float)) {
      throw std::runtime_error("Per-channel joiner weight_scale not expected");
    }
    std::memcpy(&joi_w_scale_, t_ws->bytes.data(), sizeof(float));
    if (t_wz && !t_wz->bytes.empty()) {
      joi_w_zp_ = static_cast<int8_t>(t_wz->bytes[0]);
    }
    if (joi_w_zp_ != 0)
      throw std::runtime_error("Non-zero joiner weight_zero_point unsupported");

    joi_bias_.resize(static_cast<size_t>(V));
    std::memcpy(joi_bias_.data(), t_b->bytes.data(),
                static_cast<size_t>(V) * sizeof(float));

    // Transpose [512, V] -> [V, 512] row-major for fast contiguous SIMD dot
    // products
    const int8_t *wsrc = reinterpret_cast<const int8_t *>(t_w->bytes.data());
    joi_w_.resize(static_cast<size_t>(V) * kDim);
    joi_wsum_.assign(static_cast<size_t>(V), 0);
    for (int32_t v = 0; v < V; ++v) {
      int32_t s = 0;
      int8_t *dst = joi_w_.data() + static_cast<size_t>(v) * kDim;
      for (int32_t k = 0; k < kDim; ++k) {
        int8_t val = wsrc[k * V + v];
        dst[k] = val;
        s += val;
      }
      joi_wsum_[v] = s;
    }
  }

  void RunDecoderCached(int32_t t0, int32_t t1, float *out512) const {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(t0)) << 32) |
                   static_cast<uint32_t>(t1);
    size_t slot = ((static_cast<size_t>(t0) * 1315423911u) ^
                   (static_cast<size_t>(t1) * 2654435761u)) &
                  2047u;
    {
      std::lock_guard<std::mutex> lk(dec_cache_mu_);
      const auto &entry = dec_cache_[slot];
      if (entry.key == key) {
        std::memcpy(out512, entry.val.data(), 512 * sizeof(float));
        return;
      }
    }

    alignas(32) float z0[512]{};
    alignas(32) float conv[512];
    const float *e0 = (t0 >= 0 && t0 < vocab_size_)
                          ? (emb_.data() + static_cast<size_t>(t0) * 512)
                          : z0;
    const float *e1 = (t1 >= 0 && t1 < vocab_size_)
                          ? (emb_.data() + static_cast<size_t>(t1) * 512)
                          : z0;

    for (int g = 0; g < 128; ++g) {
      const float *x0 = e0 + g * 4;
      const float *x1 = e1 + g * 4;
#if defined(__aarch64__) || defined(_M_ARM64)
      float32x4_t v0 = vld1q_f32(x0);
      float32x4_t v1 = vld1q_f32(x1);
      for (int j = 0; j < 4; ++j) {
        int c = g * 4 + j;
        float32x4_t s = vmulq_f32(v0, vld1q_f32(conv_w0_.data() + c * 4));
        s = vfmaq_f32(s, v1, vld1q_f32(conv_w1_.data() + c * 4));
        float v = vaddvq_f32(s);
        conv[c] = v > 0.0f ? v : 0.0f;
      }
#else
      for (int j = 0; j < 4; ++j) {
        int c = g * 4 + j;
        const float *w0 = conv_w0_.data() + c * 4;
        const float *w1 = conv_w1_.data() + c * 4;
        float v = x0[0] * w0[0] + x0[1] * w0[1] + x0[2] * w0[2] +
                  x0[3] * w0[3] + x1[0] * w1[0] + x1[1] * w1[1] +
                  x1[2] * w1[2] + x1[3] * w1[3];
        conv[c] = v > 0.0f ? v : 0.0f;
      }
#endif
    }

    // [512] @ proj_w^T + proj_b
    for (int o = 0; o < 512; o += 4) {
#if defined(__aarch64__) || defined(_M_ARM64)
      const float *w0 = dec_proj_w_.data() + (o + 0) * 512;
      const float *w1 = dec_proj_w_.data() + (o + 1) * 512;
      const float *w2 = dec_proj_w_.data() + (o + 2) * 512;
      const float *w3 = dec_proj_w_.data() + (o + 3) * 512;
      float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0),
                  a3 = vdupq_n_f32(0);
      for (int k = 0; k < 512; k += 4) {
        float32x4_t vc = vld1q_f32(conv + k);
        a0 = vfmaq_f32(a0, vc, vld1q_f32(w0 + k));
        a1 = vfmaq_f32(a1, vc, vld1q_f32(w1 + k));
        a2 = vfmaq_f32(a2, vc, vld1q_f32(w2 + k));
        a3 = vfmaq_f32(a3, vc, vld1q_f32(w3 + k));
      }
      out512[o + 0] = dec_proj_b_[o + 0] + vaddvq_f32(a0);
      out512[o + 1] = dec_proj_b_[o + 1] + vaddvq_f32(a1);
      out512[o + 2] = dec_proj_b_[o + 2] + vaddvq_f32(a2);
      out512[o + 3] = dec_proj_b_[o + 3] + vaddvq_f32(a3);
#elif defined(__AVX2__)
      const float *w0 = dec_proj_w_.data() + (o + 0) * 512;
      const float *w1 = dec_proj_w_.data() + (o + 1) * 512;
      const float *w2 = dec_proj_w_.data() + (o + 2) * 512;
      const float *w3 = dec_proj_w_.data() + (o + 3) * 512;
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(),
             a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
      for (int k = 0; k < 512; k += 8) {
        __m256 vc = _mm256_loadu_ps(conv + k);
        a0 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(w0 + k), a0);
        a1 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(w1 + k), a1);
        a2 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(w2 + k), a2);
        a3 = _mm256_fmadd_ps(vc, _mm256_loadu_ps(w3 + k), a3);
      }
      auto hsum = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        return _mm_cvtss_f32(lo);
      };
      out512[o + 0] = dec_proj_b_[o + 0] + hsum(a0);
      out512[o + 1] = dec_proj_b_[o + 1] + hsum(a1);
      out512[o + 2] = dec_proj_b_[o + 2] + hsum(a2);
      out512[o + 3] = dec_proj_b_[o + 3] + hsum(a3);
#else
      for (int j = 0; j < 4; ++j) {
        float acc = dec_proj_b_[o + j];
        const float *wj = dec_proj_w_.data() + (o + j) * 512;
        for (int k = 0; k < 512; ++k)
          acc += conv[k] * wj[k];
        out512[o + j] = acc;
      }
#endif
    }
    {
      std::lock_guard<std::mutex> lk(dec_cache_mu_);
      auto &entry = dec_cache_[slot];
      std::memcpy(entry.val.data(), out512, 512 * sizeof(float));
      entry.key = key;
    }
  }

  int32_t RunJoinerArgmax(const float *enc512, const float *dec512) const {
    alignas(32) float u[512];
    float umin = 0.0f, umax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t vmin = vdupq_n_f32(0.0f), vmax = vdupq_n_f32(0.0f);
    for (int k = 0; k < 512; k += 8) {
      float32x4_t s0 = vaddq_f32(vld1q_f32(enc512 + k), vld1q_f32(dec512 + k));
      float32x4_t s1 =
          vaddq_f32(vld1q_f32(enc512 + k + 4), vld1q_f32(dec512 + k + 4));
      float32x4_t t0 = sglang_xasr_ops::SimdTanh(s0);
      float32x4_t t1 = sglang_xasr_ops::SimdTanh(s1);
      vst1q_f32(u + k, t0);
      vst1q_f32(u + k + 4, t1);
      vmin = vminq_f32(vmin, vminq_f32(t0, t1));
      vmax = vmaxq_f32(vmax, vmaxq_f32(t0, t1));
    }
    umin = std::min(0.0f, vminvq_f32(vmin));
    umax = std::max(0.0f, vmaxvq_f32(vmax));
#elif defined(__AVX2__)
    __m256 vmin = _mm256_setzero_ps(), vmax = _mm256_setzero_ps();
    for (int k = 0; k < 512; k += 8) {
      __m256 s = _mm256_add_ps(_mm256_loadu_ps(enc512 + k),
                               _mm256_loadu_ps(dec512 + k));
      __m256 t = sglang_xasr_ops::SimdTanh8(s);
      _mm256_store_ps(u + k, t);
      vmin = _mm256_min_ps(vmin, t);
      vmax = _mm256_max_ps(vmax, t);
    }
    alignas(32) float mn8[8], mx8[8];
    _mm256_store_ps(mn8, vmin);
    _mm256_store_ps(mx8, vmax);
    for (int i = 0; i < 8; ++i) {
      umin = std::min(umin, mn8[i]);
      umax = std::max(umax, mx8[i]);
    }
#else
    for (int k = 0; k < 512; ++k) {
      float t = std::tanh(enc512[k] + dec512[k]);
      u[k] = t;
      if (t < umin)
        umin = t;
      if (t > umax)
        umax = t;
    }
#endif

    const float u_scale = (umax > umin) ? ((umax - umin) / 255.0f) : 1.0f;
    const float inv_s = 1.0f / u_scale;
    const float zp_f = std::clamp(std::nearbyint(-umin * inv_s), 0.0f, 255.0f);
    const int32_t zp_u = static_cast<int32_t>(zp_f);
    const float scale_tot = u_scale * joi_w_scale_;

    const int32_t V = vocab_size_;
    int32_t best_id = 0;
    float best_val = -1e30f;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    alignas(16) int8_t qs8[512];
    const float32x4_t v_inv = vdupq_n_f32(inv_s);
    const float32x4_t v_zp = vdupq_n_f32(zp_f);
    const float32x4_t v_lo = vdupq_n_f32(0.0f), v_hi = vdupq_n_f32(255.0f);
    const int32x4_t v_128 = vdupq_n_s32(128);
    for (int k = 0; k < 512; k += 16) {
      auto q4 = [&](int off) -> int32x4_t {
        float32x4_t q =
            vrndnq_f32(vfmaq_f32(v_zp, vld1q_f32(u + k + off), v_inv));
        q = vminq_f32(v_hi, vmaxq_f32(v_lo, q));
        return vsubq_s32(vcvtq_s32_f32(q), v_128);
      };
      int16x8_t p0 = vcombine_s16(vmovn_s32(q4(0)), vmovn_s32(q4(4)));
      int16x8_t p1 = vcombine_s16(vmovn_s32(q4(8)), vmovn_s32(q4(12)));
      vst1q_s8(qs8 + k, vcombine_s8(vmovn_s16(p0), vmovn_s16(p1)));
    }
    const int32_t zp_eff = zp_u - 128;
    const int32x4_t v_zpe = vdupq_n_s32(zp_eff);
    const float32x4_t v_stot = vdupq_n_f32(scale_tot);

    int32_t v = 0;
    for (; v + 4 <= V; v += 4) {
      const int8_t *w0 = joi_w_.data() + static_cast<size_t>(v + 0) * 512;
      const int8_t *w1 = w0 + 512;
      const int8_t *w2 = w1 + 512;
      const int8_t *w3 = w2 + 512;
      int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0),
                a3 = vdupq_n_s32(0);
      for (int k = 0; k < 512; k += 16) {
        int8x16_t qv = vld1q_s8(qs8 + k);
        a0 = vdotq_s32(a0, qv, vld1q_s8(w0 + k));
        a1 = vdotq_s32(a1, qv, vld1q_s8(w1 + k));
        a2 = vdotq_s32(a2, qv, vld1q_s8(w2 + k));
        a3 = vdotq_s32(a3, qv, vld1q_s8(w3 + k));
      }
      int32x4_t s01 = vpaddq_s32(a0, a1);
      int32x4_t s23 = vpaddq_s32(a2, a3);
      int32x4_t dots4 = vpaddq_s32(s01, s23);
      int32x4_t wsum4 = vld1q_s32(joi_wsum_.data() + v);
      int32x4_t corr4 = vmlsq_s32(dots4, wsum4, v_zpe);
      float32x4_t logits4 = vfmaq_f32(vld1q_f32(joi_bias_.data() + v),
                                      vcvtq_f32_s32(corr4), v_stot);
      if (vmaxvq_f32(logits4) > best_val) {
        alignas(16) float sc[4];
        vst1q_f32(sc, logits4);
        for (int j = 0; j < 4; ++j) {
          if (sc[j] > best_val) {
            best_val = sc[j];
            best_id = v + j;
          }
        }
      }
    }
    for (; v < V; ++v) {
      const int8_t *w0 = joi_w_.data() + static_cast<size_t>(v) * 512;
      int32_t dot = 0;
      for (int k = 0; k < 512; ++k)
        dot += static_cast<int32_t>(qs8[k]) * w0[k];
      float lg = static_cast<float>(dot - zp_eff * joi_wsum_[v]) * scale_tot +
                 joi_bias_[v];
      if (lg > best_val) {
        best_val = lg;
        best_id = v;
      }
    }
#elif defined(__AVX2__)
    alignas(32) uint8_t qu8[512];
    const __m256 v_inv = _mm256_set1_ps(inv_s), v_zp = _mm256_set1_ps(zp_f);
    const __m256 v_lo = _mm256_setzero_ps(), v_hi = _mm256_set1_ps(255.0f);
    for (int k = 0; k < 512; k += 8) {
      __m256 q =
          _mm256_round_ps(_mm256_fmadd_ps(_mm256_load_ps(u + k), v_inv, v_zp),
                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      q = _mm256_min_ps(v_hi, _mm256_max_ps(v_lo, q));
      __m256i qi = _mm256_cvtps_epi32(q);
      // Pack 8 int32 -> 8 uint8 cleanly
      __m128i lo = _mm256_castsi256_si128(qi);
      __m128i hi = _mm256_extracti128_si256(qi, 1);
      __m128i p16 = _mm_packus_epi32(lo, hi);
      __m128i p8 = _mm_packus_epi16(p16, p16);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(qu8 + k), p8);
    }
    const __m256i v_zpu = _mm256_set1_epi32(zp_u);
    const __m256 v_stot = _mm256_set1_ps(scale_tot);
    int32_t v = 0;
    for (; v + 4 <= V; v += 4) {
      const int8_t *w0 = joi_w_.data() + static_cast<size_t>(v + 0) * 512;
      const int8_t *w1 = w0 + 512;
      const int8_t *w2 = w1 + 512;
      const int8_t *w3 = w2 + 512;
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
      for (int k = 0; k < 512; k += 16) {
        __m256i qu16 = _mm256_cvtepu8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(qu8 + k)));
        a0 = _mm256_add_epi32(
            a0, _mm256_madd_epi16(
                    qu16, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                              reinterpret_cast<const __m128i *>(w0 + k)))));
        a1 = _mm256_add_epi32(
            a1, _mm256_madd_epi16(
                    qu16, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                              reinterpret_cast<const __m128i *>(w1 + k)))));
        a2 = _mm256_add_epi32(
            a2, _mm256_madd_epi16(
                    qu16, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                              reinterpret_cast<const __m128i *>(w2 + k)))));
        a3 = _mm256_add_epi32(
            a3, _mm256_madd_epi16(
                    qu16, _mm256_cvtepi8_epi16(_mm_loadu_si128(
                              reinterpret_cast<const __m128i *>(w3 + k)))));
      }
      auto hsum8i = [](__m256i x) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(x),
                                  _mm256_extracti128_si256(x, 1));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        return _mm_cvtsi128_si32(s);
      };
      int32_t d[4] = {hsum8i(a0), hsum8i(a1), hsum8i(a2), hsum8i(a3)};
      for (int j = 0; j < 4; ++j) {
        float lg =
            static_cast<float>(d[j] - zp_u * joi_wsum_[v + j]) * scale_tot +
            joi_bias_[v + j];
        if (lg > best_val) {
          best_val = lg;
          best_id = v + j;
        }
      }
      (void)v_zpu;
      (void)v_stot;
    }
    for (; v < V; ++v) {
      const int8_t *w0 = joi_w_.data() + static_cast<size_t>(v) * 512;
      int32_t dot = 0;
      for (int k = 0; k < 512; ++k)
        dot += static_cast<int32_t>(qu8[k]) * w0[k];
      float lg = static_cast<float>(dot - zp_u * joi_wsum_[v]) * scale_tot +
                 joi_bias_[v];
      if (lg > best_val) {
        best_val = lg;
        best_id = v;
      }
    }
#else
    alignas(32) uint8_t qu8[512];
    for (int k = 0; k < 512; ++k) {
      float q = std::nearbyint(u[k] * inv_s) + zp_f;
      qu8[k] = static_cast<uint8_t>(std::clamp(q, 0.0f, 255.0f));
    }
    for (int32_t v = 0; v < V; ++v) {
      const int8_t *w0 = joi_w_.data() + static_cast<size_t>(v) * 512;
      int32_t dot = 0;
      for (int k = 0; k < 512; ++k)
        dot += static_cast<int32_t>(qu8[k]) * w0[k];
      float lg = static_cast<float>(dot - zp_u * joi_wsum_[v]) * scale_tot +
                 joi_bias_[v];
      if (lg > best_val) {
        best_val = lg;
        best_id = v;
      }
    }
#endif
    return best_id;
  }
};

} // namespace sglang_zipformer
