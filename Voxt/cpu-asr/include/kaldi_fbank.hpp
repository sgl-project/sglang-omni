#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace sglang_fbank {

// Exact 80-bin Kaldi OnlineFbank compatible extractor (16kHz, 25ms/10ms, Povey,
// preemph=0.97, snip_edges=false, high_freq=-400)
class KaldiFbank80 {
public:
  KaldiFbank80() { InitTables(); }
  ~KaldiFbank80() {
#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
    if (fft_setup_)
      vDSP_destroy_fftsetup(fft_setup_);
#endif
  }
  KaldiFbank80(const KaldiFbank80 &) = delete;
  KaldiFbank80 &operator=(const KaldiFbank80 &) = delete;

  // Computes [T_valid, 80] features (returns features vector resized to
  // padded_T * 80 if pad_zipformer=true, and sets out_T_valid & out_T_padded)
  void Compute(const float *samples, size_t n_samples,
               std::vector<float> &out_feats, int32_t &out_T_valid,
               int32_t &out_T_padded, bool pad_zipformer = true) const {
    out_feats.clear();
    if (n_samples == 0) {
      out_T_valid = 0;
      out_T_padded = 0;
      return;
    }

    const int64_t N = static_cast<int64_t>(n_samples);
    const int64_t num_frames = (N + kFrameShift / 2) / kFrameShift;
    out_T_valid = static_cast<int32_t>(num_frames);

    int32_t padded_T = out_T_valid;
    if (pad_zipformer && num_frames >= 7) {
      int32_t after = (out_T_valid - 7) / 2;
      int32_t rem = after % 8;
      if (rem != 0)
        padded_T = (after + (8 - rem)) * 2 + 7;
    } else if (pad_zipformer && num_frames > 0 && num_frames < 7) {
      padded_T = 7 + 16; // minimum safe valid Zipformer embed size
    }
    out_T_padded = padded_T;
    out_feats.assign(static_cast<size_t>(padded_T) * kNumBins, 0.0f);

    double win_buf[kWinLen];
    float f32_time[kFftSize];
    float power_spec[kFftSize / 2 + 1];
#if !(defined(__APPLE__) && defined(SGL_USE_ACCELERATE))
    double real_buf[kFftSize];
    double imag_buf[kFftSize];
#else
    float split_re[kFftSize / 2];
    float split_im[kFftSize / 2];
    DSPSplitComplex split{split_re, split_im};
#endif

    for (int64_t t = 0; t < num_frames; ++t) {
      const int64_t first = t * kFrameShift + (kFrameShift / 2) - (kWinLen / 2);
      double sum = 0.0;
      for (int i = 0; i < kWinLen; ++i) {
        int64_t idx = first + i;
        while (idx < 0 || idx >= N) {
          if (idx < 0)
            idx = -idx - 1;
          else
            idx = 2 * N - 1 - idx;
          if (N == 1) {
            idx = 0;
            break;
          }
        }
        double v = static_cast<double>(samples[idx]);
        win_buf[i] = v;
        sum += v;
      }
      const double mean = sum / static_cast<double>(kWinLen);

      // Preemphasis & Povey window
      double prev = win_buf[0] - mean;
      f32_time[0] = static_cast<float>((prev * (1.0 - kPreemph)) * povey_[0]);
      for (int i = 1; i < kWinLen; ++i) {
        double cur = win_buf[i] - mean;
        f32_time[i] = static_cast<float>((cur - kPreemph * prev) * povey_[i]);
        prev = cur;
      }
      for (int i = kWinLen; i < kFftSize; ++i)
        f32_time[i] = 0.0f;

#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
      vDSP_ctoz(reinterpret_cast<const DSPComplex *>(f32_time), 2, &split, 1,
                kFftSize / 2);
      vDSP_fft_zrip(fft_setup_, &split, 1, 9, FFT_FORWARD);
      // vDSP_fft_zrip has 2x scale; packed Nyquist in split_im[0]
      power_spec[0] = 0.25f * split_re[0] * split_re[0];
      power_spec[kFftSize / 2] = 0.25f * split_im[0] * split_im[0];
      for (int k = 1; k < kFftSize / 2; ++k) {
        power_spec[k] =
            0.25f * (split_re[k] * split_re[k] + split_im[k] * split_im[k]);
      }
#else
      for (int i = 0; i < kFftSize; ++i) {
        real_buf[i] = f32_time[i];
        imag_buf[i] = 0.0;
      }
      Radix2Fft512(real_buf, imag_buf);
      for (int k = 0; k <= kFftSize / 2; ++k) {
        power_spec[k] = static_cast<float>(real_buf[k] * real_buf[k] +
                                           imag_buf[k] * imag_buf[k]);
      }
#endif

      float *dst = out_feats.data() + static_cast<size_t>(t) * kNumBins;
      for (int b = 0; b < kNumBins; ++b) {
        const auto &seg = mel_bins_[b];
        float energy = 0.0f;
        for (int k = seg.start_bin; k < seg.end_bin; ++k) {
          energy += power_spec[k] * seg.weights_f32[k - seg.start_bin];
        }
        if (energy < static_cast<float>(kMinEnergy))
          energy = static_cast<float>(kMinEnergy);
        dst[b] = std::log(energy);
      }
    }
  }

private:
  static constexpr int kSampleRate = 16000;
  static constexpr int kWinLen = 400;
  static constexpr int kFrameShift = 160;
  static constexpr int kFftSize = 512;
  static constexpr int kNumBins = 80;
  static constexpr double kPreemph = 0.97;
  static constexpr double kMinEnergy = 1.1920928955078125e-7; // FLT_EPSILON

  struct MelBin {
    int start_bin = 0;
    int end_bin = 0;
    std::vector<float> weights_f32;
  };

#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
  FFTSetup fft_setup_ = nullptr;
#endif
  double povey_[kWinLen]{};
  double cos_tbl_[kFftSize / 2]{};
  double sin_tbl_[kFftSize / 2]{};
  int bit_rev_[kFftSize]{};
  MelBin mel_bins_[kNumBins];

  static inline double MelScale(double freq) {
    return 1127.0 * std::log(1.0 + freq / 700.0);
  }

  void InitTables() {
#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
    fft_setup_ = vDSP_create_fftsetup(9, kFFTRadix2);
#endif
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < kWinLen; ++i) {
      double hann = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (kWinLen - 1));
      povey_[i] = std::pow(hann, 0.85);
    }
    for (int i = 0; i < kFftSize / 2; ++i) {
      double ang = -2.0 * kPi * i / kFftSize;
      cos_tbl_[i] = std::cos(ang);
      sin_tbl_[i] = std::sin(ang);
    }
    for (int i = 0; i < kFftSize; ++i) {
      int r = 0, x = i;
      for (int b = 0; b < 9; ++b) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      bit_rev_[i] = r;
    }

    const double low_mel = MelScale(20.0);
    const double high_mel = MelScale(16000.0 * 0.5 - 400.0); // 7600 Hz
    const double delta_mel = (high_mel - low_mel) / (kNumBins + 1);
    const double bin_hz = static_cast<double>(kSampleRate) / kFftSize;

    for (int b = 0; b < kNumBins; ++b) {
      double lm = low_mel + b * delta_mel;
      double cm = lm + delta_mel;
      double rm = lm + 2.0 * delta_mel;
      int first = kFftSize / 2, last = 0;
      std::vector<float> w(kFftSize / 2, 0.0f);
      for (int k = 0; k < kFftSize / 2; ++k) {
        double fm = MelScale(k * bin_hz);
        double up = (fm - lm) / (cm - lm);
        double dn = (rm - fm) / (rm - cm);
        double val = std::max(0.0, std::min(up, dn));
        if (val > 0.0) {
          if (k < first)
            first = k;
          last = k + 1;
          w[k] = static_cast<float>(val);
        }
      }
      mel_bins_[b].start_bin = first;
      mel_bins_[b].end_bin = std::max(first, last);
      mel_bins_[b].weights_f32.assign(w.begin() + first,
                                      w.begin() + mel_bins_[b].end_bin);
    }
  }

  void Radix2Fft512(double *re, double *im) const {
    for (int i = 0; i < kFftSize; ++i) {
      int j = bit_rev_[i];
      if (i < j) {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }
    for (int len = 2, step = kFftSize / 2; len <= kFftSize;
         len <<= 1, step >>= 1) {
      int half = len >> 1;
      for (int i = 0; i < kFftSize; i += len) {
        for (int j = 0, tw = 0; j < half; ++j, tw += step) {
          double wr = cos_tbl_[tw], wi = sin_tbl_[tw];
          int p = i + j, q = p + half;
          double tr = wr * re[q] - wi * im[q];
          double ti = wr * im[q] + wi * re[q];
          re[q] = re[p] - tr;
          im[q] = im[p] - ti;
          re[p] += tr;
          im[p] += ti;
        }
      }
    }
  }
};

} // namespace sglang_fbank
