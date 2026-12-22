#pragma once

#include "onnxruntime_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#define SGL_HAS_NEON 1
#include <arm_neon.h>
#else
#define SGL_HAS_NEON 0
#endif

#if defined(__AVX2__)
#define SGL_HAS_AVX2 1
#include <immintrin.h>
#else
#define SGL_HAS_AVX2 0
#endif

#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace sglang_xasr_ops {

inline const OrtApi *g_ort = nullptr;

inline void IgnoreStatus(OrtStatus *s) {
  if (s && g_ort)
    g_ort->ReleaseStatus(s);
}

struct ScratchPool {
  struct Slot {
    ScratchPool *pool = nullptr;
    std::vector<float> buf;
    Slot(ScratchPool *p, std::vector<float> &&b) : pool(p), buf(std::move(b)) {}
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;
    ~Slot() {
      if (pool)
        pool->Release(std::move(buf));
    }
    float *data() { return buf.data(); }
  };

  std::mutex mu;
  std::vector<std::vector<float>> free_list;

  Slot Acquire(size_t n) {
    std::vector<float> b;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!free_list.empty()) {
        b = std::move(free_list.back());
        free_list.pop_back();
      }
    }
    if (b.size() < n)
      b.resize(n);
    return Slot(this, std::move(b));
  }

  void Release(std::vector<float> &&b) {
    std::lock_guard<std::mutex> lk(mu);
    free_list.push_back(std::move(b));
  }
};

inline void *ORT_API_CALL CreatePoolKernel(const OrtCustomOp *, const OrtApi *,
                                           const OrtKernelInfo *) {
  return new ScratchPool();
}
inline void ORT_API_CALL DestroyPoolKernel(void *p) {
  delete static_cast<ScratchPool *>(p);
}

// Fast math helpers: exp(-|x|) on |x| >= 0 (clamped at 20 -> <= 2e-9), log1p(u)
// on u in [0, 1] Fast reciprocal 1/x using hardware estimate + 2 Newton-Raphson
// iterations
#if SGL_HAS_NEON
inline float32x4_t SimdRecip(float32x4_t x) {
  float32x4_t r = vrecpeq_f32(x);
  r = vmulq_f32(vrecpsq_f32(x, r), r);
  r = vmulq_f32(vrecpsq_f32(x, r), r);
  return r;
}

inline float32x4_t SimdExpNegAbs(float32x4_t az) {
  az = vminq_f32(az, vdupq_n_f32(20.0f));
  float32x4_t nx = vnegq_f32(az);
  const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t c_ln2_hi = vdupq_n_f32(0.693145751953125f);
  const float32x4_t c_ln2_lo = vdupq_n_f32(1.428606765330187e-6f);

  float32x4_t n = vrndnq_f32(vmulq_f32(nx, log2e));
  float32x4_t r = vfmsq_f32(nx, n, c_ln2_hi);
  r = vfmsq_f32(r, n, c_ln2_lo);

  float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

  int32x4_t ni = vcvtq_s32_f32(n);
  int32x4_t pow2n = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

inline float32x4_t SimdLog1pUnit(float32x4_t u) {
  float32x4_t t = vmulq_f32(u, SimdRecip(vaddq_f32(u, vdupq_n_f32(2.0f))));
  float32x4_t t2 = vmulq_f32(t, t);
  float32x4_t poly = vdupq_n_f32(1.0f / 9.0f);
  poly = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), poly, t2);
  poly = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), poly, t2);
  poly = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), poly, t2);
  poly = vfmaq_f32(vdupq_n_f32(1.0f), poly, t2);
  return vmulq_f32(vmulq_f32(vdupq_n_f32(2.0f), t), poly);
}

inline float32x4_t SimdSigmoid(float32x4_t x) {
  float32x4_t v1 = vdupq_n_f32(1.0f);
  float32x4_t v0 = vdupq_n_f32(0.0f);
  float32x4_t u = SimdExpNegAbs(vabsq_f32(x));
  float32x4_t inv_d = SimdRecip(vaddq_f32(v1, u));
  uint32x4_t pos_mask = vcgeq_f32(x, v0);
  float32x4_t num = vbslq_f32(pos_mask, v1, u);
  return vmulq_f32(num, inv_d);
}

inline float32x4_t SimdTanh(float32x4_t x) {
  float32x4_t v1 = vdupq_n_f32(1.0f);
  float32x4_t v2 = vdupq_n_f32(2.0f);
  float32x4_t ax2 = vmulq_f32(vabsq_f32(x), v2);
  float32x4_t u = SimdExpNegAbs(ax2);
  float32x4_t mag = vmulq_f32(vsubq_f32(v1, u), SimdRecip(vaddq_f32(v1, u)));
  uint32x4_t sign_bit =
      vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
  return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sign_bit));
}

inline float32x4_t SimdSwooshFast(float32x4_t vx, float32x4_t vshift,
                                  float32x4_t vslope, float32x4_t vbias) {
  float32x4_t vz = vsubq_f32(vx, vshift);
  float32x4_t vpos = vmaxq_f32(vz, vdupq_n_f32(0.0f));
  float32x4_t vu = SimdExpNegAbs(vabsq_f32(vz));
  float32x4_t vsp = vaddq_f32(vpos, SimdLog1pUnit(vu));
  return vfmsq_f32(vsubq_f32(vsp, vbias), vx, vslope);
}
#endif

#if SGL_HAS_AVX2
inline __m256 SimdExpNegAbs8(__m256 az) {
  az = _mm256_min_ps(az, _mm256_set1_ps(20.0f));
  __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), az);
  const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
  const __m256 c_ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 c_ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);

  __m256 n = _mm256_round_ps(_mm256_mul_ps(nx, log2e),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, c_ln2_hi, nx);
  r = _mm256_fnmadd_ps(n, c_ln2_lo, r);

  __m256 p = _mm256_set1_ps(1.0f / 120.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

  __m256i ni = _mm256_cvtps_epi32(n);
  __m256i pow2n =
      _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
}

inline __m256 SimdLog1pUnit8(__m256 u) {
  __m256 t = _mm256_div_ps(u, _mm256_add_ps(u, _mm256_set1_ps(2.0f)));
  __m256 t2 = _mm256_mul_ps(t, t);
  __m256 poly = _mm256_set1_ps(1.0f / 9.0f);
  poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 7.0f));
  poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 5.0f));
  poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f / 3.0f));
  poly = _mm256_fmadd_ps(poly, t2, _mm256_set1_ps(1.0f));
  return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0f), t), poly);
}

inline __m256 SimdSigmoid8(__m256 x) {
  __m256 v1 = _mm256_set1_ps(1.0f);
  __m256 v0 = _mm256_setzero_ps();
  __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 u = SimdExpNegAbs8(_mm256_and_ps(x, abs_mask));
  __m256 denom = _mm256_add_ps(v1, u);
  __m256 pos = _mm256_cmp_ps(x, v0, _CMP_GE_OQ);
  __m256 num = _mm256_blendv_ps(u, v1, pos);
  return _mm256_div_ps(num, denom);
}

inline __m256 SimdTanh8(__m256 x) {
  __m256 v1 = _mm256_set1_ps(1.0f);
  __m256 v2 = _mm256_set1_ps(2.0f);
  __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 sign_mask =
      _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
  __m256 ax2 = _mm256_mul_ps(_mm256_and_ps(x, abs_mask), v2);
  __m256 u = SimdExpNegAbs8(ax2);
  __m256 mag = _mm256_div_ps(_mm256_sub_ps(v1, u), _mm256_add_ps(v1, u));
  return _mm256_or_ps(mag, _mm256_and_ps(x, sign_mask));
}

inline __m256 SimdSwooshFast8(__m256 vx, __m256 vshift, __m256 vslope,
                              __m256 vbias) {
  __m256 vz = _mm256_sub_ps(vx, vshift);
  __m256 vpos = _mm256_max_ps(vz, _mm256_setzero_ps());
  __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 vu = SimdExpNegAbs8(_mm256_and_ps(vz, abs_mask));
  __m256 vsp = _mm256_add_ps(vpos, SimdLog1pUnit8(vu));
  return _mm256_fnmadd_ps(vx, vslope, _mm256_sub_ps(vsp, vbias));
}
#endif

inline float ScalarSwoosh(float xi, float shift, float slope, float bias) {
  float z = xi - shift;
  float pos = z > 0.0f ? z : 0.0f;
  float az = z < 0.0f ? -z : z;
  float sp = pos + std::log1p(std::exp(-az));
  return sp - slope * xi - bias;
}

inline float ScalarSigmoid(float x) {
  if (x >= 0.0f)
    return 1.0f / (1.0f + std::exp(-x));
  float e = std::exp(x);
  return e / (1.0f + e);
}

inline void ComputeSwooshRange(const float *__restrict x, float *__restrict y,
                               size_t begin, size_t end, float shift,
                               float slope, float bias, bool fast_simd) {
  size_t i = begin;
  if (fast_simd) {
#if SGL_HAS_NEON
    const float32x4_t v_shift = vdupq_n_f32(shift);
    const float32x4_t v_slope = vdupq_n_f32(slope);
    const float32x4_t v_bias = vdupq_n_f32(bias);
    for (; i + 8 <= end; i += 8) {
      vst1q_f32(y + i,
                SimdSwooshFast(vld1q_f32(x + i), v_shift, v_slope, v_bias));
      vst1q_f32(y + i + 4,
                SimdSwooshFast(vld1q_f32(x + i + 4), v_shift, v_slope, v_bias));
    }
    for (; i + 4 <= end; i += 4) {
      vst1q_f32(y + i,
                SimdSwooshFast(vld1q_f32(x + i), v_shift, v_slope, v_bias));
    }
#elif SGL_HAS_AVX2
    const __m256 v_shift = _mm256_set1_ps(shift);
    const __m256 v_slope = _mm256_set1_ps(slope);
    const __m256 v_bias = _mm256_set1_ps(bias);
    for (; i + 16 <= end; i += 16) {
      _mm256_storeu_ps(y + i, SimdSwooshFast8(_mm256_loadu_ps(x + i), v_shift,
                                              v_slope, v_bias));
      _mm256_storeu_ps(y + i + 8, SimdSwooshFast8(_mm256_loadu_ps(x + i + 8),
                                                  v_shift, v_slope, v_bias));
    }
    for (; i + 8 <= end; i += 8) {
      _mm256_storeu_ps(y + i, SimdSwooshFast8(_mm256_loadu_ps(x + i), v_shift,
                                              v_slope, v_bias));
    }
#endif
  }
  for (; i < end; ++i) {
    y[i] = ScalarSwoosh(x[i], shift, slope, bias);
  }
}

// ---------- Op 1/2: Swoosh & SwooshFast ----------
struct SwooshKernel {
  float shift = 1.0f;
  float slope = 0.08f;
  float bias = 0.3132616877555847f;
  bool fast_simd = false;
};

struct SwooshWork {
  const float *x;
  float *y;
  size_t total;
  size_t chunk;
  float shift;
  float slope;
  float bias;
  bool fast_simd;
};

inline void SwooshWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const SwooshWork *>(usr);
  size_t b = tid * w->chunk;
  size_t e = std::min(w->total, b + w->chunk);
  ComputeSwooshRange(w->x, w->y, b, e, w->shift, w->slope, w->bias,
                     w->fast_simd);
}

inline void *ORT_API_CALL CreateSwooshExact(const OrtCustomOp *,
                                            const OrtApi *api,
                                            const OrtKernelInfo *info) {
  auto *k = new SwooshKernel();
  if (info) {
    float v = 0.0f;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "shift", &v))
      api->ReleaseStatus(s);
    else
      k->shift = v;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "slope", &v))
      api->ReleaseStatus(s);
    else
      k->slope = v;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "bias", &v))
      api->ReleaseStatus(s);
    else
      k->bias = v;
  }
  k->fast_simd = false;
  return k;
}

inline void *ORT_API_CALL CreateSwooshFast(const OrtCustomOp *op,
                                           const OrtApi *api,
                                           const OrtKernelInfo *info) {
  auto *k = static_cast<SwooshKernel *>(CreateSwooshExact(op, api, info));
  k->fast_simd = true;
  return k;
}

inline void ORT_API_CALL DestroySwoosh(void *p) {
  delete static_cast<SwooshKernel *>(p);
}
inline const char *ORT_API_CALL NameSwooshExact(const OrtCustomOp *) {
  return "Swoosh";
}
inline const char *ORT_API_CALL NameSwooshFast(const OrtCustomOp *) {
  return "SwooshFast";
}

inline void ORT_API_CALL ComputeSwoosh(void *op_kernel, OrtKernelContext *ctx) {
  const auto *k = static_cast<const SwooshKernel *>(op_kernel);
  const OrtValue *in_val = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &in_val)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  OrtTensorTypeAndShapeInfo *info = nullptr;
  if (OrtStatus *s = g_ort->GetTensorTypeAndShape(in_val, &info)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  size_t ndim = 0, elem_count = 0;
  IgnoreStatus(g_ort->GetDimensionsCount(info, &ndim));
  IgnoreStatus(g_ort->GetTensorShapeElementCount(info, &elem_count));
  int64_t dims_buf[8];
  std::vector<int64_t> dims_heap;
  int64_t *dims = dims_buf;
  if (ndim > 8) {
    dims_heap.resize(ndim);
    dims = dims_heap.data();
  }
  IgnoreStatus(g_ort->GetDimensions(info, dims, ndim));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);

  OrtValue *out_val = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, dims, ndim, &out_val)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  const float *x = nullptr;
  float *y = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(in_val, reinterpret_cast<const void **>(&x)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(out_val, reinterpret_cast<void **>(&y)));

  if (elem_count < 16384) {
    ComputeSwooshRange(x, y, 0, elem_count, k->shift, k->slope, k->bias,
                       k->fast_simd);
  } else {
    size_t n_tasks =
        std::min<size_t>(4, std::max<size_t>(1, elem_count / 8192));
    size_t chunk = (elem_count + n_tasks - 1) / n_tasks;
    SwooshWork work{x,        y,        elem_count, chunk,
                    k->shift, k->slope, k->bias,    k->fast_simd};
    if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, SwooshWorker,
                                                        n_tasks, 0, &work)) {
      g_ort->ReleaseStatus(s);
      ComputeSwooshRange(x, y, 0, elem_count, k->shift, k->slope, k->bias,
                         k->fast_simd);
    }
  }
}

// ---------- Op 3: ZipformerConvCore ----------
// Inputs:
//   0: in_proj_out [T, N, 2*C] float
//   1: mask [N, 1, T] bool (uint8_t)
//   2: cw_w [K_chunk, C] float
//   3: cw_b [C] float
//   4: ca_w [K_causal, C] float
//   5: ca_b [C] float
//   6: left_scale [K_chunk, C] float
//   7: right_scale [K_chunk, C] float
// Output:
//   0: out [T, N, C] float
struct ConvCoreKernel {
  int64_t k_chunk = 31;
  int64_t k_causal = 16;
  float shift = 1.0f;
  float slope = 0.08f;
  float bias = 0.3132616877555847f;
  ScratchPool pool;
};

struct ConvCoreWork {
  const float *glu;
  const float *cw_w;
  const float *cw_b;
  const float *ca_w;
  const float *ca_b;
  const float *lscale;
  const float *rscale;
  float *out;
  int64_t T;
  int64_t C;
  int64_t k_chunk;
  int64_t radius;
  int64_t rows_per_task;
  float shift;
  float slope;
  float bias;
};

inline void ComputeConvCoreRows(const ConvCoreWork &w, int64_t t_beg,
                                int64_t t_end) {
  const int64_t T = w.T;
  const int64_t C = w.C;
  const int64_t kc = w.k_chunk;
  const int64_t R = w.radius;
  const float *__restrict glu = w.glu;
  const float *__restrict cw_w = w.cw_w;
  const float *__restrict cw_b = w.cw_b;
  const float *__restrict ca_w = w.ca_w;
  const float *__restrict ca_b = w.ca_b;
  const float *__restrict lscale = w.lscale;
  const float *__restrict rscale = w.rscale;

#if SGL_HAS_NEON
  const float32x4_t v_shift = vdupq_n_f32(w.shift);
  const float32x4_t v_slope = vdupq_n_f32(w.slope);
  const float32x4_t v_bias = vdupq_n_f32(w.bias);
  const float32x4_t v_one = vdupq_n_f32(1.0f);
#elif SGL_HAS_AVX2
  const __m256 v_shift = _mm256_set1_ps(w.shift);
  const __m256 v_slope = _mm256_set1_ps(w.slope);
  const __m256 v_bias = _mm256_set1_ps(w.bias);
  const __m256 v_one = _mm256_set1_ps(1.0f);
#endif

  for (int64_t t = t_beg; t < t_end; ++t) {
    const int64_t d_lo = std::max<int64_t>(-R, -t);
    const int64_t d_hi = std::min<int64_t>(R, T - 1 - t);
    const float *lrow = (t < kc) ? (lscale + t * C) : nullptr;
    const int64_t r_idx = t - (T - kc);
    const float *rrow = (r_idx >= 0) ? (rscale + r_idx * C) : nullptr;
    float *__restrict y = w.out + t * C;

    int64_t c = 0;
#if SGL_HAS_NEON
    for (; c + 16 <= C; c += 16) {
      float32x4_t cw0 = vld1q_f32(cw_b + c);
      float32x4_t cw1 = vld1q_f32(cw_b + c + 4);
      float32x4_t cw2 = vld1q_f32(cw_b + c + 8);
      float32x4_t cw3 = vld1q_f32(cw_b + c + 12);
      float32x4_t ca0 = vld1q_f32(ca_b + c);
      float32x4_t ca1 = vld1q_f32(ca_b + c + 4);
      float32x4_t ca2 = vld1q_f32(ca_b + c + 8);
      float32x4_t ca3 = vld1q_f32(ca_b + c + 12);

      for (int64_t d = d_lo; d <= 0; ++d) {
        const float *g = glu + (t + d) * C + c;
        const float *w1 = cw_w + (d + R) * C + c;
        const float *w2 = ca_w + (d + R) * C + c;
        float32x4_t g0 = vld1q_f32(g);
        float32x4_t g1 = vld1q_f32(g + 4);
        float32x4_t g2 = vld1q_f32(g + 8);
        float32x4_t g3 = vld1q_f32(g + 12);
        cw0 = vfmaq_f32(cw0, g0, vld1q_f32(w1));
        cw1 = vfmaq_f32(cw1, g1, vld1q_f32(w1 + 4));
        cw2 = vfmaq_f32(cw2, g2, vld1q_f32(w1 + 8));
        cw3 = vfmaq_f32(cw3, g3, vld1q_f32(w1 + 12));
        ca0 = vfmaq_f32(ca0, g0, vld1q_f32(w2));
        ca1 = vfmaq_f32(ca1, g1, vld1q_f32(w2 + 4));
        ca2 = vfmaq_f32(ca2, g2, vld1q_f32(w2 + 8));
        ca3 = vfmaq_f32(ca3, g3, vld1q_f32(w2 + 12));
      }
      for (int64_t d = 1; d <= d_hi; ++d) {
        const float *g = glu + (t + d) * C + c;
        const float *w1 = cw_w + (d + R) * C + c;
        cw0 = vfmaq_f32(cw0, vld1q_f32(g), vld1q_f32(w1));
        cw1 = vfmaq_f32(cw1, vld1q_f32(g + 4), vld1q_f32(w1 + 4));
        cw2 = vfmaq_f32(cw2, vld1q_f32(g + 8), vld1q_f32(w1 + 8));
        cw3 = vfmaq_f32(cw3, vld1q_f32(g + 12), vld1q_f32(w1 + 12));
      }
      if (lrow || rrow) {
        float32x4_t sc0 = v_one, sc1 = v_one, sc2 = v_one, sc3 = v_one;
        if (lrow) {
          sc0 = vaddq_f32(sc0, vld1q_f32(lrow + c));
          sc1 = vaddq_f32(sc1, vld1q_f32(lrow + c + 4));
          sc2 = vaddq_f32(sc2, vld1q_f32(lrow + c + 8));
          sc3 = vaddq_f32(sc3, vld1q_f32(lrow + c + 12));
        }
        if (rrow) {
          sc0 = vaddq_f32(sc0, vld1q_f32(rrow + c));
          sc1 = vaddq_f32(sc1, vld1q_f32(rrow + c + 4));
          sc2 = vaddq_f32(sc2, vld1q_f32(rrow + c + 8));
          sc3 = vaddq_f32(sc3, vld1q_f32(rrow + c + 12));
        }
        ca0 = vfmaq_f32(ca0, cw0, sc0);
        ca1 = vfmaq_f32(ca1, cw1, sc1);
        ca2 = vfmaq_f32(ca2, cw2, sc2);
        ca3 = vfmaq_f32(ca3, cw3, sc3);
      } else {
        ca0 = vaddq_f32(ca0, cw0);
        ca1 = vaddq_f32(ca1, cw1);
        ca2 = vaddq_f32(ca2, cw2);
        ca3 = vaddq_f32(ca3, cw3);
      }
      vst1q_f32(y + c, SimdSwooshFast(ca0, v_shift, v_slope, v_bias));
      vst1q_f32(y + c + 4, SimdSwooshFast(ca1, v_shift, v_slope, v_bias));
      vst1q_f32(y + c + 8, SimdSwooshFast(ca2, v_shift, v_slope, v_bias));
      vst1q_f32(y + c + 12, SimdSwooshFast(ca3, v_shift, v_slope, v_bias));
    }
#elif SGL_HAS_AVX2
    for (; c + 16 <= C; c += 16) {
      __m256 cw0 = _mm256_loadu_ps(cw_b + c);
      __m256 cw1 = _mm256_loadu_ps(cw_b + c + 8);
      __m256 ca0 = _mm256_loadu_ps(ca_b + c);
      __m256 ca1 = _mm256_loadu_ps(ca_b + c + 8);
      for (int64_t d = d_lo; d <= 0; ++d) {
        const float *g = glu + (t + d) * C + c;
        const float *w1 = cw_w + (d + R) * C + c;
        const float *w2 = ca_w + (d + R) * C + c;
        __m256 g0 = _mm256_loadu_ps(g);
        __m256 g1 = _mm256_loadu_ps(g + 8);
        cw0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(w1), cw0);
        cw1 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(w1 + 8), cw1);
        ca0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(w2), ca0);
        ca1 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(w2 + 8), ca1);
      }
      for (int64_t d = 1; d <= d_hi; ++d) {
        const float *g = glu + (t + d) * C + c;
        const float *w1 = cw_w + (d + R) * C + c;
        cw0 = _mm256_fmadd_ps(_mm256_loadu_ps(g), _mm256_loadu_ps(w1), cw0);
        cw1 = _mm256_fmadd_ps(_mm256_loadu_ps(g + 8), _mm256_loadu_ps(w1 + 8),
                              cw1);
      }
      if (lrow || rrow) {
        __m256 sc0 = v_one, sc1 = v_one;
        if (lrow) {
          sc0 = _mm256_add_ps(sc0, _mm256_loadu_ps(lrow + c));
          sc1 = _mm256_add_ps(sc1, _mm256_loadu_ps(lrow + c + 8));
        }
        if (rrow) {
          sc0 = _mm256_add_ps(sc0, _mm256_loadu_ps(rrow + c));
          sc1 = _mm256_add_ps(sc1, _mm256_loadu_ps(rrow + c + 8));
        }
        ca0 = _mm256_fmadd_ps(cw0, sc0, ca0);
        ca1 = _mm256_fmadd_ps(cw1, sc1, ca1);
      } else {
        ca0 = _mm256_add_ps(ca0, cw0);
        ca1 = _mm256_add_ps(ca1, cw1);
      }
      _mm256_storeu_ps(y + c, SimdSwooshFast8(ca0, v_shift, v_slope, v_bias));
      _mm256_storeu_ps(y + c + 8,
                       SimdSwooshFast8(ca1, v_shift, v_slope, v_bias));
    }
#endif
    for (; c < C; ++c) {
      float acc_cw = cw_b[c], acc_ca = ca_b[c];
      for (int64_t d = d_lo; d <= 0; ++d) {
        float g = glu[(t + d) * C + c];
        acc_cw += g * cw_w[(d + R) * C + c];
        acc_ca += g * ca_w[(d + R) * C + c];
      }
      for (int64_t d = 1; d <= d_hi; ++d) {
        acc_cw += glu[(t + d) * C + c] * cw_w[(d + R) * C + c];
      }
      float sc = 1.0f + (lrow ? lrow[c] : 0.0f) + (rrow ? rrow[c] : 0.0f);
      y[c] = ScalarSwoosh(acc_cw * sc + acc_ca, w.shift, w.slope, w.bias);
    }
  }
}

inline void ConvCoreWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvCoreWork *>(usr);
  int64_t tb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t te = std::min<int64_t>(w->T, tb + w->rows_per_task);
  if (tb < te)
    ComputeConvCoreRows(*w, tb, te);
}

inline void *ORT_API_CALL CreateConvCore(const OrtCustomOp *, const OrtApi *api,
                                         const OrtKernelInfo *info) {
  auto *k = new ConvCoreKernel();
  if (info) {
    int64_t iv = 0;
    float fv = 0.0f;
    if (OrtStatus *s = api->KernelInfoGetAttribute_int64(info, "k_chunk", &iv))
      api->ReleaseStatus(s);
    else
      k->k_chunk = iv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_int64(info, "k_causal", &iv))
      api->ReleaseStatus(s);
    else
      k->k_causal = iv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "shift", &fv))
      api->ReleaseStatus(s);
    else
      k->shift = fv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "slope", &fv))
      api->ReleaseStatus(s);
    else
      k->slope = fv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "bias", &fv))
      api->ReleaseStatus(s);
    else
      k->bias = fv;
  }
  return k;
}
inline void ORT_API_CALL DestroyConvCore(void *p) {
  delete static_cast<ConvCoreKernel *>(p);
}
inline const char *ORT_API_CALL NameConvCore(const OrtCustomOp *) {
  return "ZipformerConvCore";
}
inline size_t ORT_API_CALL ConvCoreNumInputs(const OrtCustomOp *) { return 8; }
inline ONNXTensorElementDataType ORT_API_CALL
ConvCoreInputType(const OrtCustomOp *, size_t idx) {
  return (idx == 1) ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                    : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

struct ConvGluWork {
  const float *in_ptr;
  const uint8_t *mask_ptr;
  float *glu;
  int64_t T;
  int64_t N;
  int64_t n;
  int64_t C;
  int64_t rows_per_task;
};

inline void ComputeConvGluRows(const ConvGluWork &w, int64_t t_beg,
                               int64_t t_end) {
  const int64_t C = w.C, N = w.N, n = w.n;
  for (int64_t t = t_beg; t < t_end; ++t) {
    float *dst = w.glu + t * C;
    if (w.mask_ptr[n * w.T + t] != 0) {
      std::memset(dst, 0, static_cast<size_t>(C) * sizeof(float));
      continue;
    }
    const float *a = w.in_ptr + (t * N + n) * (2 * C);
    const float *b = a + C;
    int64_t c = 0;
#if SGL_HAS_NEON
    for (; c + 8 <= C; c += 8) {
      vst1q_f32(dst + c,
                vmulq_f32(vld1q_f32(a + c), SimdSigmoid(vld1q_f32(b + c))));
      vst1q_f32(dst + c + 4, vmulq_f32(vld1q_f32(a + c + 4),
                                       SimdSigmoid(vld1q_f32(b + c + 4))));
    }
#elif SGL_HAS_AVX2
    for (; c + 8 <= C; c += 8) {
      _mm256_storeu_ps(dst + c,
                       _mm256_mul_ps(_mm256_loadu_ps(a + c),
                                     SimdSigmoid8(_mm256_loadu_ps(b + c))));
    }
#endif
    for (; c < C; ++c)
      dst[c] = a[c] * ScalarSigmoid(b[c]);
  }
}

inline void ConvGluWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvGluWork *>(usr);
  int64_t tb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t te = std::min<int64_t>(w->T, tb + w->rows_per_task);
  if (tb < te)
    ComputeConvGluRows(*w, tb, te);
}

inline void ORT_API_CALL ComputeConvCore(void *op_kernel,
                                         OrtKernelContext *ctx) {
  auto *k = static_cast<ConvCoreKernel *>(op_kernel);
  const OrtValue *v_in = nullptr;
  const OrtValue *v_mask = nullptr;
  const OrtValue *v_weights[6] = {};
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &v_in)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 1, &v_mask)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  for (size_t idx = 0; idx < 6; ++idx) {
    if (OrtStatus *s =
            g_ort->KernelContext_GetInput(ctx, 2 + idx, &v_weights[idx])) {
      g_ort->ReleaseStatus(s);
      return;
    }
  }

  OrtTensorTypeAndShapeInfo *info = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_in, &info));
  int64_t dims[3] = {0, 0, 0};
  IgnoreStatus(g_ort->GetDimensions(info, dims, 3));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);
  const int64_t T = dims[0], N = dims[1], C = dims[2] / 2;
  int64_t out_dims[3] = {T, N, C};

  OrtValue *v_out = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 3, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }

  const float *in_ptr = nullptr;
  const uint8_t *mask_ptr = nullptr;
  const float *cw_w = nullptr;
  const float *cw_b = nullptr;
  const float *ca_w = nullptr;
  const float *ca_b = nullptr;
  const float *ls = nullptr;
  const float *rs = nullptr;
  float *out_ptr = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(v_in, reinterpret_cast<const void **>(&in_ptr)));
  IgnoreStatus(
      g_ort->GetTensorData(v_mask, reinterpret_cast<const void **>(&mask_ptr)));
  IgnoreStatus(g_ort->GetTensorData(v_weights[0],
                                    reinterpret_cast<const void **>(&cw_w)));
  IgnoreStatus(g_ort->GetTensorData(v_weights[1],
                                    reinterpret_cast<const void **>(&cw_b)));
  IgnoreStatus(g_ort->GetTensorData(v_weights[2],
                                    reinterpret_cast<const void **>(&ca_w)));
  IgnoreStatus(g_ort->GetTensorData(v_weights[3],
                                    reinterpret_cast<const void **>(&ca_b)));
  IgnoreStatus(
      g_ort->GetTensorData(v_weights[4], reinterpret_cast<const void **>(&ls)));
  IgnoreStatus(
      g_ort->GetTensorData(v_weights[5], reinterpret_cast<const void **>(&rs)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out_ptr)));

  auto glu_buf = k->pool.Acquire(static_cast<size_t>(T * C));
  auto tmp_n = k->pool.Acquire(N > 1 ? static_cast<size_t>(T * C) : size_t{0});

  for (int64_t n = 0; n < N; ++n) {
    ConvGluWork gwork{in_ptr, mask_ptr, glu_buf.data(), T, N, n, C, T};
    if (T * C >= 8192 && T >= 16) {
      size_t n_tasks = std::min<size_t>(4, static_cast<size_t>(T / 4));
      gwork.rows_per_task = (T + static_cast<int64_t>(n_tasks) - 1) /
                            static_cast<int64_t>(n_tasks);
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, ConvGluWorker,
                                                          n_tasks, 0, &gwork)) {
        g_ort->ReleaseStatus(s);
        ComputeConvGluRows(gwork, 0, T);
      }
    } else {
      ComputeConvGluRows(gwork, 0, T);
    }

    float *dst_n = (N > 1) ? tmp_n.data() : out_ptr;

    const int64_t radius = k->k_chunk / 2;
    ConvCoreWork work{
        glu_buf.data(), cw_w,   cw_b, ca_w,       ca_b,   ls, rs,
        dst_n,          T,      C,    k->k_chunk, radius, T,  k->shift,
        k->slope,       k->bias};
    if (T * C >= 6144 && T >= 16) {
      size_t n_tasks = std::min<size_t>(4, static_cast<size_t>(T / 4));
      work.rows_per_task = (T + static_cast<int64_t>(n_tasks) - 1) /
                           static_cast<int64_t>(n_tasks);
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, ConvCoreWorker,
                                                          n_tasks, 0, &work)) {
        g_ort->ReleaseStatus(s);
        ComputeConvCoreRows(work, 0, T);
      }
    } else {
      ComputeConvCoreRows(work, 0, T);
    }

    if (N > 1) {
      for (int64_t t = 0; t < T; ++t) {
        std::memcpy(out_ptr + (t * N + n) * C, dst_n + t * C,
                    static_cast<size_t>(C) * sizeof(float));
      }
    }
  }
}

// ---------- Op 4: RelPosAttnSoftmax ----------
// Inputs:
//   0: qk [H, N, T, T] float
//   1: qp [H, N, T, 2*T-1] float
//   2: mask [N, 1, T] bool (uint8_t)
// Output:
//   0: attn [H, N, T, T] float
struct RelPosWork {
  const float *qk;
  const float *qp;
  const uint8_t *mask;
  float *out;
  int64_t H;
  int64_t N;
  int64_t T;
  int64_t qp_stride;
  int64_t rows_per_task;
  int64_t prefix_valid; // >= 0 if N==1 and prefix-contiguous valid frames
                        // [0..prefix_valid-1]
};

inline void ComputeRelPosRows(const RelPosWork &w, int64_t row_beg,
                              int64_t row_end) {
  const int64_t N = w.N;
  const int64_t T = w.T;
  const int64_t qps = w.qp_stride;
  for (int64_t row = row_beg; row < row_end; ++row) {
    int64_t i = row % T;
    int64_t n = (row / T) % N;
    const float *__restrict qk_r = w.qk + row * T;
    const float *__restrict qp_r = w.qp + row * qps + (T - 1 - i);
    float *__restrict dst = w.out + row * T;

    const int64_t t_lim = (w.prefix_valid > 0) ? w.prefix_valid : T;
    const bool fast_prefix = (w.prefix_valid > 0);
    const uint8_t *m_r = w.mask + n * T;

    float max_v = -1e30f;
    if (fast_prefix) {
      int64_t j = 0;
#if SGL_HAS_NEON
      float32x4_t vmax = vdupq_n_f32(-1e30f);
      for (; j + 4 <= t_lim; j += 4) {
        float32x4_t s = vaddq_f32(vld1q_f32(qk_r + j), vld1q_f32(qp_r + j));
        vst1q_f32(dst + j, s);
        vmax = vmaxq_f32(vmax, s);
      }
      max_v = std::max(max_v, vmaxvq_f32(vmax));
#elif SGL_HAS_AVX2
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (; j + 8 <= t_lim; j += 8) {
        __m256 s =
            _mm256_add_ps(_mm256_loadu_ps(qk_r + j), _mm256_loadu_ps(qp_r + j));
        _mm256_storeu_ps(dst + j, s);
        vmax = _mm256_max_ps(vmax, s);
      }
      alignas(32) float tmp_max[8];
      _mm256_store_ps(tmp_max, vmax);
      for (int k = 0; k < 8; ++k)
        max_v = std::max(max_v, tmp_max[k]);
#endif
      for (; j < t_lim; ++j) {
        float s = qk_r[j] + qp_r[j];
        dst[j] = s;
        if (s > max_v)
          max_v = s;
      }

      float sum_v = 0.0f;
      j = 0;
#if SGL_HAS_NEON
      float32x4_t vmx = vdupq_n_f32(max_v);
      float32x4_t vsum = vdupq_n_f32(0.0f);
      for (; j + 4 <= t_lim; j += 4) {
        float32x4_t diff = vsubq_f32(vmx, vld1q_f32(dst + j));
        float32x4_t ex = SimdExpNegAbs(diff);
        vst1q_f32(dst + j, ex);
        vsum = vaddq_f32(vsum, ex);
      }
      sum_v = vaddvq_f32(vsum);
#elif SGL_HAS_AVX2
      __m256 vmx = _mm256_set1_ps(max_v);
      __m256 vsum = _mm256_setzero_ps();
      for (; j + 8 <= t_lim; j += 8) {
        __m256 diff = _mm256_sub_ps(vmx, _mm256_loadu_ps(dst + j));
        __m256 ex = SimdExpNegAbs8(diff);
        _mm256_storeu_ps(dst + j, ex);
        vsum = _mm256_add_ps(vsum, ex);
      }
      alignas(32) float tmp_sum[8];
      _mm256_store_ps(tmp_sum, vsum);
      for (int k = 0; k < 8; ++k)
        sum_v += tmp_sum[k];
#endif
      for (; j < t_lim; ++j) {
        float d = max_v - dst[j];
        float ex = d > 20.0f ? 0.0f : std::exp(-d);
        dst[j] = ex;
        sum_v += ex;
      }

      const float inv = (sum_v > 0.0f) ? (1.0f / sum_v) : 0.0f;
      j = 0;
#if SGL_HAS_NEON
      float32x4_t vinv = vdupq_n_f32(inv);
      for (; j + 4 <= t_lim; j += 4)
        vst1q_f32(dst + j, vmulq_f32(vld1q_f32(dst + j), vinv));
#elif SGL_HAS_AVX2
      __m256 vinv = _mm256_set1_ps(inv);
      for (; j + 8 <= t_lim; j += 8)
        _mm256_storeu_ps(dst + j,
                         _mm256_mul_ps(_mm256_loadu_ps(dst + j), vinv));
#endif
      for (; j < t_lim; ++j)
        dst[j] *= inv;
      if (t_lim < T) {
        std::memset(dst + t_lim, 0,
                    static_cast<size_t>(T - t_lim) * sizeof(float));
      }
    } else {
      for (int64_t j = 0; j < T; ++j) {
        float s = m_r[j] ? -1000.0f : (qk_r[j] + qp_r[j]);
        dst[j] = s;
        if (s > max_v)
          max_v = s;
      }
      float sum_v = 0.0f;
      for (int64_t j = 0; j < T; ++j) {
        float ex = std::exp(dst[j] - max_v);
        dst[j] = ex;
        sum_v += ex;
      }
      float inv = (sum_v > 0.0f) ? (1.0f / sum_v) : 0.0f;
      for (int64_t j = 0; j < T; ++j)
        dst[j] *= inv;
    }
  }
}

inline void RelPosWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const RelPosWork *>(usr);
  int64_t total_rows = w->H * w->N * w->T;
  int64_t rb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t re = std::min<int64_t>(total_rows, rb + w->rows_per_task);
  if (rb < re)
    ComputeRelPosRows(*w, rb, re);
}

inline void *ORT_API_CALL CreateRelPos(const OrtCustomOp *, const OrtApi *,
                                       const OrtKernelInfo *) {
  return new int(1);
}
inline void ORT_API_CALL DestroyRelPos(void *p) {
  delete static_cast<int *>(p);
}
inline const char *ORT_API_CALL NameRelPos(const OrtCustomOp *) {
  return "RelPosAttnSoftmax";
}
inline size_t ORT_API_CALL RelPosNumInputs(const OrtCustomOp *) { return 3; }
inline ONNXTensorElementDataType ORT_API_CALL
RelPosInputType(const OrtCustomOp *, size_t idx) {
  return (idx == 2) ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                    : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

inline void ORT_API_CALL ComputeRelPos(void *, OrtKernelContext *ctx) {
  const OrtValue *v_qk = nullptr;
  const OrtValue *v_qp = nullptr;
  const OrtValue *v_mask = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &v_qk)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 1, &v_qp)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 2, &v_mask)) {
    g_ort->ReleaseStatus(s);
    return;
  }

  OrtTensorTypeAndShapeInfo *info = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_qk, &info));
  int64_t dims[4] = {0, 0, 0, 0};
  IgnoreStatus(g_ort->GetDimensions(info, dims, 4));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);

  const int64_t H = dims[0], N = dims[1], T = dims[2];
  OrtValue *v_out = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetOutput(ctx, 0, dims, 4, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }

  const float *qk = nullptr;
  const float *qp = nullptr;
  const uint8_t *mask = nullptr;
  float *out = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(v_qk, reinterpret_cast<const void **>(&qk)));
  IgnoreStatus(
      g_ort->GetTensorData(v_qp, reinterpret_cast<const void **>(&qp)));
  IgnoreStatus(
      g_ort->GetTensorData(v_mask, reinterpret_cast<const void **>(&mask)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));

  int64_t prefix_valid = -1;
  if (N == 1) {
    int64_t first_pad = T;
    for (int64_t j = 0; j < T; ++j) {
      if (mask[j] != 0) {
        first_pad = j;
        break;
      }
    }
    bool all_tail_masked = true;
    for (int64_t j = first_pad; j < T; ++j) {
      if (mask[j] == 0) {
        all_tail_masked = false;
        break;
      }
    }
    if (all_tail_masked && first_pad > 0)
      prefix_valid = first_pad;
  }

  int64_t total_rows = H * N * T;
  int64_t qp_stride = 2 * T - 1;
  RelPosWork work{qk, qp, mask,      out,        H,
                  N,  T,  qp_stride, total_rows, prefix_valid};
  if (total_rows * T >= 16384 && total_rows >= 32) {
    size_t n_tasks = 4;
    work.rows_per_task = (total_rows + static_cast<int64_t>(n_tasks) - 1) /
                         static_cast<int64_t>(n_tasks);
    if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, RelPosWorker,
                                                        n_tasks, 0, &work)) {
      g_ort->ReleaseStatus(s);
      ComputeRelPosRows(work, 0, total_rows);
    }
  } else {
    ComputeRelPosRows(work, 0, total_rows);
  }
}

// ---------- Op 5: ConvNeXt2dOut ----------
// Inputs:
//   0: x [N, C, H, W] float (C=128, W=19)
//   1: dw_w [7, 7, C] float (NHWC packed!)
//   2: dw_b [C] float
//   3: pw1_w [384, 128] float
//   4: pw1_b [384] float
//   5: pw2_w [128, 384] float
//   6: pw2_b [128] float
// Output:
//   0: out [N, H, C*W] float (fuses convnext + Transpose([0,2,1,3]) +
//   Reshape([N,H,2432]))
struct ConvNeXtKernel {
  float shift = 4.0f;
  float slope = 0.08f;
  float bias = 0.035f;
  ScratchPool pool;
};

struct ConvNeXtDwWork {
  const float *nhwc;
  const float *dw_w;
  const float *dw_b;
  float *dw_out;
  int64_t H;
  int64_t W;
  int64_t C;
  int64_t rows_per_task;
};

inline void ComputeConvNeXtDwRows(const ConvNeXtDwWork &arg, int64_t h_beg,
                                  int64_t h_end) {
  const int64_t H = arg.H, W = arg.W, C = arg.C;
  for (int64_t h = h_beg; h < h_end; ++h) {
    const int64_t ky_lo = std::max<int64_t>(0, 3 - h);
    const int64_t ky_hi = std::min<int64_t>(7, H + 3 - h);
    for (int64_t w = 0; w < W; ++w) {
      const int64_t kx_lo = std::max<int64_t>(0, 3 - w);
      const int64_t kx_hi = std::min<int64_t>(7, W + 3 - w);
      float *__restrict dst = arg.dw_out + (h * W + w) * C;

      int64_t c = 0;
#if SGL_HAS_NEON
      for (; c + 16 <= C; c += 16) {
        float32x4_t a0 = vld1q_f32(arg.dw_b + c);
        float32x4_t a1 = vld1q_f32(arg.dw_b + c + 4);
        float32x4_t a2 = vld1q_f32(arg.dw_b + c + 8);
        float32x4_t a3 = vld1q_f32(arg.dw_b + c + 12);
        for (int64_t ky = ky_lo; ky < ky_hi; ++ky) {
          const int64_t ih = h + ky - 3;
          for (int64_t kx = kx_lo; kx < kx_hi; ++kx) {
            const float *src = arg.nhwc + (ih * W + (w + kx - 3)) * C + c;
            const float *wt = arg.dw_w + (ky * 7 + kx) * C + c;
            a0 = vfmaq_f32(a0, vld1q_f32(src), vld1q_f32(wt));
            a1 = vfmaq_f32(a1, vld1q_f32(src + 4), vld1q_f32(wt + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(src + 8), vld1q_f32(wt + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(src + 12), vld1q_f32(wt + 12));
          }
        }
        vst1q_f32(dst + c, a0);
        vst1q_f32(dst + c + 4, a1);
        vst1q_f32(dst + c + 8, a2);
        vst1q_f32(dst + c + 12, a3);
      }
#elif SGL_HAS_AVX2
      for (; c + 16 <= C; c += 16) {
        __m256 a0 = _mm256_loadu_ps(arg.dw_b + c);
        __m256 a1 = _mm256_loadu_ps(arg.dw_b + c + 8);
        for (int64_t ky = ky_lo; ky < ky_hi; ++ky) {
          const int64_t ih = h + ky - 3;
          for (int64_t kx = kx_lo; kx < kx_hi; ++kx) {
            const float *src = arg.nhwc + (ih * W + (w + kx - 3)) * C + c;
            const float *wt = arg.dw_w + (ky * 7 + kx) * C + c;
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(src), _mm256_loadu_ps(wt), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 8),
                                 _mm256_loadu_ps(wt + 8), a1);
          }
        }
        _mm256_storeu_ps(dst + c, a0);
        _mm256_storeu_ps(dst + c + 8, a1);
      }
#endif
      for (; c < C; ++c) {
        float acc = arg.dw_b[c];
        for (int64_t ky = ky_lo; ky < ky_hi; ++ky) {
          for (int64_t kx = kx_lo; kx < kx_hi; ++kx) {
            acc += arg.nhwc[((h + ky - 3) * W + (w + kx - 3)) * C + c] *
                   arg.dw_w[(ky * 7 + kx) * C + c];
          }
        }
        dst[c] = acc;
      }
    }
  }
}

inline void ConvNeXtDwWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvNeXtDwWork *>(usr);
  int64_t hb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t he = std::min<int64_t>(w->H, hb + w->rows_per_task);
  if (hb < he)
    ComputeConvNeXtDwRows(*w, hb, he);
}

struct PortableGemmWork {
  const float *A; // [M, K]
  const float *B; // [N, K] (row-major N x K, i.e., C = A * B^T + bias)
  const float *bias;
  float *C; // [M, N]
  int64_t M;
  int64_t N;
  int64_t K;
  int64_t rows_per_task;
  bool apply_swoosh;
  float shift, slope, sbias;
};

inline void ComputePortableGemmRows(const PortableGemmWork &w, int64_t m_beg,
                                    int64_t m_end) {
  const int64_t N = w.N, K = w.K;
#if SGL_HAS_AVX2
  const __m256 v_sh = _mm256_set1_ps(w.shift), v_sl = _mm256_set1_ps(w.slope),
               v_bi = _mm256_set1_ps(w.sbias);
  for (int64_t m = m_beg; m < m_end; ++m) {
    const float *a = w.A + m * K;
    float *c_row = w.C + m * N;
    int64_t n = 0;
    for (; n + 8 <= N; n += 8) {
      __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(),
             acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
      __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps(),
             acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
      const float *b0 = w.B + (n + 0) * K;
      const float *b1 = w.B + (n + 1) * K;
      const float *b2 = w.B + (n + 2) * K;
      const float *b3 = w.B + (n + 3) * K;
      const float *b4 = w.B + (n + 4) * K;
      const float *b5 = w.B + (n + 5) * K;
      const float *b6 = w.B + (n + 6) * K;
      const float *b7 = w.B + (n + 7) * K;
      int64_t k = 0;
      for (; k + 8 <= K; k += 8) {
        __m256 va = _mm256_loadu_ps(a + k);
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + k), acc0);
        acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + k), acc1);
        acc2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + k), acc2);
        acc3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + k), acc3);
        acc4 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b4 + k), acc4);
        acc5 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b5 + k), acc5);
        acc6 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b6 + k), acc6);
        acc7 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b7 + k), acc7);
      }
      // Horizontal sum of 8 __m256 into 1 __m256 using hadd + permute
      __m256 s01 = _mm256_hadd_ps(acc0, acc1);
      __m256 s23 = _mm256_hadd_ps(acc2, acc3);
      __m256 s45 = _mm256_hadd_ps(acc4, acc5);
      __m256 s67 = _mm256_hadd_ps(acc6, acc7);
      __m256 s0123 = _mm256_hadd_ps(s01, s23);
      __m256 s4567 = _mm256_hadd_ps(s45, s67);
      __m128 lo0 = _mm256_castps256_ps128(s0123);
      __m128 hi0 = _mm256_extractf128_ps(s0123, 1);
      __m128 lo1 = _mm256_castps256_ps128(s4567);
      __m128 hi1 = _mm256_extractf128_ps(s4567, 1);
      __m256 sum8 =
          _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(lo0, hi0)),
                               _mm_add_ps(lo1, hi1), 1);
      sum8 = _mm256_add_ps(sum8, _mm256_loadu_ps(w.bias + n));
      if (w.apply_swoosh)
        sum8 = SimdSwooshFast8(sum8, v_sh, v_sl, v_bi);
      _mm256_storeu_ps(c_row + n, sum8);
    }
    for (; n < N; ++n) {
      float acc = w.bias[n];
      const float *bn = w.B + n * K;
      for (int64_t k = 0; k < K; ++k)
        acc += a[k] * bn[k];
      c_row[n] =
          w.apply_swoosh ? ScalarSwoosh(acc, w.shift, w.slope, w.sbias) : acc;
    }
  }
#else
  for (int64_t m = m_beg; m < m_end; ++m) {
    const float *a = w.A + m * K;
    float *c_row = w.C + m * N;
    for (int64_t n = 0; n < N; ++n) {
      float acc = w.bias[n];
      const float *bn = w.B + n * K;
      for (int64_t k = 0; k < K; ++k)
        acc += a[k] * bn[k];
      c_row[n] =
          w.apply_swoosh ? ScalarSwoosh(acc, w.shift, w.slope, w.sbias) : acc;
    }
  }
#endif
}

inline void PortableGemmWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const PortableGemmWork *>(usr);
  int64_t mb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t me = std::min<int64_t>(w->M, mb + w->rows_per_task);
  if (mb < me)
    ComputePortableGemmRows(*w, mb, me);
}

inline void *ORT_API_CALL CreateConvNeXt(const OrtCustomOp *, const OrtApi *api,
                                         const OrtKernelInfo *info) {
  auto *k = new ConvNeXtKernel();
  if (info) {
    float fv = 0.0f;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "shift", &fv))
      api->ReleaseStatus(s);
    else
      k->shift = fv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "slope", &fv))
      api->ReleaseStatus(s);
    else
      k->slope = fv;
    if (OrtStatus *s = api->KernelInfoGetAttribute_float(info, "bias", &fv))
      api->ReleaseStatus(s);
    else
      k->bias = fv;
  }
  return k;
}
inline void ORT_API_CALL DestroyConvNeXt(void *p) {
  delete static_cast<ConvNeXtKernel *>(p);
}
inline const char *ORT_API_CALL NameConvNeXt(const OrtCustomOp *) {
  return "ConvNeXt2dOut";
}
inline size_t ORT_API_CALL ConvNeXtNumInputs(const OrtCustomOp *) { return 7; }
inline ONNXTensorElementDataType ORT_API_CALL ConvNeXtType(const OrtCustomOp *,
                                                           size_t) {
  return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

struct ConvNeXtSwooshBiasWork {
  float *h;
  const float *bias;
  int64_t HW;
  int64_t C_hid;
  int64_t rows_per_task;
  float shift, slope, sbias;
};

inline void ComputeConvNeXtSwooshBiasRows(const ConvNeXtSwooshBiasWork &w,
                                          int64_t p_beg, int64_t p_end) {
  const int64_t C_hid = w.C_hid;
#if SGL_HAS_NEON
  const float32x4_t v_sh = vdupq_n_f32(w.shift), v_sl = vdupq_n_f32(w.slope),
                    v_bi = vdupq_n_f32(w.sbias);
#elif SGL_HAS_AVX2
  const __m256 v_sh = _mm256_set1_ps(w.shift), v_sl = _mm256_set1_ps(w.slope),
               v_bi = _mm256_set1_ps(w.sbias);
#endif
  for (int64_t p = p_beg; p < p_end; ++p) {
    float *hr = w.h + p * C_hid;
    int64_t c = 0;
#if SGL_HAS_NEON
    for (; c + 8 <= C_hid; c += 8) {
      float32x4_t x0 = vaddq_f32(vld1q_f32(hr + c), vld1q_f32(w.bias + c));
      float32x4_t x1 =
          vaddq_f32(vld1q_f32(hr + c + 4), vld1q_f32(w.bias + c + 4));
      vst1q_f32(hr + c, SimdSwooshFast(x0, v_sh, v_sl, v_bi));
      vst1q_f32(hr + c + 4, SimdSwooshFast(x1, v_sh, v_sl, v_bi));
    }
#elif SGL_HAS_AVX2
    for (; c + 8 <= C_hid; c += 8) {
      __m256 x0 =
          _mm256_add_ps(_mm256_loadu_ps(hr + c), _mm256_loadu_ps(w.bias + c));
      _mm256_storeu_ps(hr + c, SimdSwooshFast8(x0, v_sh, v_sl, v_bi));
    }
#endif
    for (; c < C_hid; ++c)
      hr[c] = ScalarSwoosh(hr[c] + w.bias[c], w.shift, w.slope, w.sbias);
  }
}

inline void ConvNeXtSwooshBiasWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvNeXtSwooshBiasWork *>(usr);
  int64_t pb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t pe = std::min<int64_t>(w->HW, pb + w->rows_per_task);
  if (pb < pe)
    ComputeConvNeXtSwooshBiasRows(*w, pb, pe);
}

struct ConvNeXtPackWork {
  const float *src;
  float *dst;
  int64_t H, W, C, rows_per_task;
};
inline void ComputeNchwToNhwcRows(const ConvNeXtPackWork &w, int64_t hb,
                                  int64_t he) {
  const int64_t H = w.H, W = w.W, C = w.C, HW = H * W;
  for (int64_t h = hb; h < he; ++h) {
    for (int64_t p_w = 0; p_w < W; ++p_w) {
      float *d = w.dst + (h * W + p_w) * C;
      const float *xs = w.src + h * W + p_w;
      for (int64_t c = 0; c < C; ++c)
        d[c] = xs[c * HW];
    }
  }
}
inline void NchwToNhwcWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvNeXtPackWork *>(usr);
  int64_t hb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t he = std::min<int64_t>(w->H, hb + w->rows_per_task);
  if (hb < he)
    ComputeNchwToNhwcRows(*w, hb, he);
}

struct ConvNeXtOutWork {
  const float *nhwc;
  const float *y_buf;
  const float *bias;
  float *out;
  int64_t H, W, C, rows_per_task;
};
inline void ComputeConvNeXtOutRows(const ConvNeXtOutWork &w, int64_t hb,
                                   int64_t he) {
  const int64_t W = w.W, C = w.C;
  for (int64_t h = hb; h < he; ++h) {
    float *out_h = w.out + h * C * W;
    for (int64_t pw = 0; pw < W; ++pw) {
      const int64_t p = h * W + pw;
      const float *xr = w.nhwc + p * C;
      const float *yr = w.y_buf + p * C;
      float *d_base = out_h + pw;
      for (int64_t c = 0; c < C; ++c) {
        d_base[c * W] = xr[c] + yr[c] + (w.bias ? w.bias[c] : 0.0f);
      }
    }
  }
}
inline void ConvNeXtOutWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const ConvNeXtOutWork *>(usr);
  int64_t hb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t he = std::min<int64_t>(w->H, hb + w->rows_per_task);
  if (hb < he)
    ComputeConvNeXtOutRows(*w, hb, he);
}

inline void ORT_API_CALL ComputeConvNeXt(void *op_kernel,
                                         OrtKernelContext *ctx) {
  auto *k = static_cast<ConvNeXtKernel *>(op_kernel);
  const OrtValue *ins[7] = {};
  for (size_t i = 0; i < 7; ++i) {
    if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, i, &ins[i])) {
      g_ort->ReleaseStatus(s);
      return;
    }
  }
  OrtTensorTypeAndShapeInfo *info = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(ins[0], &info));
  int64_t dims[4] = {0, 0, 0, 0};
  IgnoreStatus(g_ort->GetDimensions(info, dims, 4));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  int64_t out_dims[3] = {N, H, C * W};

  OrtValue *v_out = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 3, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }

  const float *x = nullptr;
  const float *dw_w = nullptr;
  const float *dw_b = nullptr;
  const float *pw1_w = nullptr;
  const float *pw1_b = nullptr;
  const float *pw2_w = nullptr;
  const float *pw2_b = nullptr;
  float *out = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(ins[0], reinterpret_cast<const void **>(&x)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[1], reinterpret_cast<const void **>(&dw_w)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[2], reinterpret_cast<const void **>(&dw_b)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[3], reinterpret_cast<const void **>(&pw1_w)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[4], reinterpret_cast<const void **>(&pw1_b)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[5], reinterpret_cast<const void **>(&pw2_w)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[6], reinterpret_cast<const void **>(&pw2_b)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));

  OrtTensorTypeAndShapeInfo *binfo = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(ins[4], &binfo));
  size_t chid_sz = 0;
  IgnoreStatus(g_ort->GetTensorShapeElementCount(binfo, &chid_sz));
  g_ort->ReleaseTensorTypeAndShapeInfo(binfo);
  const int64_t C_hid = static_cast<int64_t>(chid_sz);
  const int64_t HW = H * W;

  auto nhwc = k->pool.Acquire(static_cast<size_t>(HW * C));
  auto dw_buf = k->pool.Acquire(static_cast<size_t>(HW * C));
  auto h_buf = k->pool.Acquire(static_cast<size_t>(HW * C_hid));
  auto y_buf = k->pool.Acquire(static_cast<size_t>(HW * C));

  for (int64_t n = 0; n < N; ++n) {
    const float *xn = x + n * C * HW;
    ConvNeXtPackWork pwork{xn, nhwc.data(), H, W, C, (H + 3) / 4};
    if (H >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, NchwToNhwcWorker,
                                                          4, 0, &pwork)) {
        g_ort->ReleaseStatus(s);
        ComputeNchwToNhwcRows(pwork, 0, H);
      }
    } else {
      ComputeNchwToNhwcRows(pwork, 0, H);
    }

    ConvNeXtDwWork dwork{nhwc.data(), dw_w, dw_b, dw_buf.data(),
                         H,           W,    C,    (H + 3) / 4};
    if (H >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, ConvNeXtDwWorker,
                                                          4, 0, &dwork)) {
        g_ort->ReleaseStatus(s);
        ComputeConvNeXtDwRows(dwork, 0, H);
      }
    } else {
      ComputeConvNeXtDwRows(dwork, 0, H);
    }

#if defined(__APPLE__) && defined(SGL_USE_ACCELERATE)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(HW),
                static_cast<int>(C_hid), static_cast<int>(C), 1.0f,
                dw_buf.data(), static_cast<int>(C), pw1_w, static_cast<int>(C),
                0.0f, h_buf.data(), static_cast<int>(C_hid));
    ConvNeXtSwooshBiasWork sw{h_buf.data(), pw1_b,    HW,       C_hid,
                              (HW + 3) / 4, k->shift, k->slope, k->bias};
    if (HW * C_hid >= 16384 && HW >= 32) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(
              ctx, ConvNeXtSwooshBiasWorker, 4, 0, &sw)) {
        g_ort->ReleaseStatus(s);
        ComputeConvNeXtSwooshBiasRows(sw, 0, HW);
      }
    } else {
      ComputeConvNeXtSwooshBiasRows(sw, 0, HW);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(HW),
                static_cast<int>(C), static_cast<int>(C_hid), 1.0f,
                h_buf.data(), static_cast<int>(C_hid), pw2_w,
                static_cast<int>(C_hid), 0.0f, y_buf.data(),
                static_cast<int>(C));
    ConvNeXtOutWork owork{
        nhwc.data(), y_buf.data(), pw2_b, out + n * H * C * W, H, W,
        C,           (H + 3) / 4};
    if (H >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(
              ctx, ConvNeXtOutWorker, 4, 0, &owork)) {
        g_ort->ReleaseStatus(s);
        ComputeConvNeXtOutRows(owork, 0, H);
      }
    } else {
      ComputeConvNeXtOutRows(owork, 0, H);
    }
#else
    PortableGemmWork gw1{
        dw_buf.data(), pw1_w, pw1_b,    h_buf.data(), HW,     C_hid, C,
        (HW + 3) / 4,  true,  k->shift, k->slope,     k->bias};
    if (HW >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(
              ctx, PortableGemmWorker, 4, 0, &gw1)) {
        g_ort->ReleaseStatus(s);
        ComputePortableGemmRows(gw1, 0, HW);
      }
    } else {
      ComputePortableGemmRows(gw1, 0, HW);
    }
    PortableGemmWork gw2{h_buf.data(), pw2_w, pw2_b, y_buf.data(),
                         HW,           C,     C_hid, (HW + 3) / 4,
                         false,        0,     0,     0};
    if (HW >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(
              ctx, PortableGemmWorker, 4, 0, &gw2)) {
        g_ort->ReleaseStatus(s);
        ComputePortableGemmRows(gw2, 0, HW);
      }
    } else {
      ComputePortableGemmRows(gw2, 0, HW);
    }
    ConvNeXtOutWork owork{
        nhwc.data(), y_buf.data(), nullptr, out + n * H * C * W, H, W,
        C,           (H + 3) / 4};
    if (H >= 64) {
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(
              ctx, ConvNeXtOutWorker, 4, 0, &owork)) {
        g_ort->ReleaseStatus(s);
        ComputeConvNeXtOutRows(owork, 0, H);
      }
    } else {
      ComputeConvNeXtOutRows(owork, 0, H);
    }
#endif
  }
}

// ---------- Shared 4x16 SIMD Attention-Value MatMul: out[t, c..c+D) = sum_k
// A[t, k] * B[k, c..c+D) ---------- A is [T, T] row-major (stride T); B is [T,
// D] row-major with stride ldb; out is [T, D_out] with stride ldc; Optional
// gate[t, c] multiplied right before storing out.
inline void AttnValueRows(const float *__restrict A, int64_t T,
                          const float *__restrict B, int64_t ldb,
                          const float *__restrict gate, int64_t ldg,
                          float *__restrict C, int64_t ldc, int64_t d_cols,
                          int64_t t_beg, int64_t t_end) {
  for (int64_t t = t_beg; t < t_end; t += 4) {
    const int64_t rem_t = std::min<int64_t>(4, t_end - t);
    if (rem_t == 4) {
      const float *a0 = A + (t + 0) * T;
      const float *a1 = A + (t + 1) * T;
      const float *a2 = A + (t + 2) * T;
      const float *a3 = A + (t + 3) * T;
      int64_t c = 0;
#if SGL_HAS_NEON
      for (; c + 16 <= d_cols; c += 16) {
        float32x4_t o00 = vdupq_n_f32(0), o01 = vdupq_n_f32(0),
                    o02 = vdupq_n_f32(0), o03 = vdupq_n_f32(0);
        float32x4_t o10 = vdupq_n_f32(0), o11 = vdupq_n_f32(0),
                    o12 = vdupq_n_f32(0), o13 = vdupq_n_f32(0);
        float32x4_t o20 = vdupq_n_f32(0), o21 = vdupq_n_f32(0),
                    o22 = vdupq_n_f32(0), o23 = vdupq_n_f32(0);
        float32x4_t o30 = vdupq_n_f32(0), o31 = vdupq_n_f32(0),
                    o32 = vdupq_n_f32(0), o33 = vdupq_n_f32(0);
        const float *bp = B + c;
        for (int64_t k = 0; k < T; ++k, bp += ldb) {
          float32x4_t b0 = vld1q_f32(bp);
          float32x4_t b1 = vld1q_f32(bp + 4);
          float32x4_t b2 = vld1q_f32(bp + 8);
          float32x4_t b3 = vld1q_f32(bp + 12);
          float32x4_t w0 = vdupq_n_f32(a0[k]);
          o00 = vfmaq_f32(o00, b0, w0);
          o01 = vfmaq_f32(o01, b1, w0);
          o02 = vfmaq_f32(o02, b2, w0);
          o03 = vfmaq_f32(o03, b3, w0);
          float32x4_t w1 = vdupq_n_f32(a1[k]);
          o10 = vfmaq_f32(o10, b0, w1);
          o11 = vfmaq_f32(o11, b1, w1);
          o12 = vfmaq_f32(o12, b2, w1);
          o13 = vfmaq_f32(o13, b3, w1);
          float32x4_t w2 = vdupq_n_f32(a2[k]);
          o20 = vfmaq_f32(o20, b0, w2);
          o21 = vfmaq_f32(o21, b1, w2);
          o22 = vfmaq_f32(o22, b2, w2);
          o23 = vfmaq_f32(o23, b3, w2);
          float32x4_t w3 = vdupq_n_f32(a3[k]);
          o30 = vfmaq_f32(o30, b0, w3);
          o31 = vfmaq_f32(o31, b1, w3);
          o32 = vfmaq_f32(o32, b2, w3);
          o33 = vfmaq_f32(o33, b3, w3);
        }
        if (gate) {
          const float *g0 = gate + (t + 0) * ldg + c;
          const float *g1 = gate + (t + 1) * ldg + c;
          const float *g2 = gate + (t + 2) * ldg + c;
          const float *g3 = gate + (t + 3) * ldg + c;
          o00 = vmulq_f32(o00, vld1q_f32(g0));
          o01 = vmulq_f32(o01, vld1q_f32(g0 + 4));
          o02 = vmulq_f32(o02, vld1q_f32(g0 + 8));
          o03 = vmulq_f32(o03, vld1q_f32(g0 + 12));
          o10 = vmulq_f32(o10, vld1q_f32(g1));
          o11 = vmulq_f32(o11, vld1q_f32(g1 + 4));
          o12 = vmulq_f32(o12, vld1q_f32(g1 + 8));
          o13 = vmulq_f32(o13, vld1q_f32(g1 + 12));
          o20 = vmulq_f32(o20, vld1q_f32(g2));
          o21 = vmulq_f32(o21, vld1q_f32(g2 + 4));
          o22 = vmulq_f32(o22, vld1q_f32(g2 + 8));
          o23 = vmulq_f32(o23, vld1q_f32(g2 + 12));
          o30 = vmulq_f32(o30, vld1q_f32(g3));
          o31 = vmulq_f32(o31, vld1q_f32(g3 + 4));
          o32 = vmulq_f32(o32, vld1q_f32(g3 + 8));
          o33 = vmulq_f32(o33, vld1q_f32(g3 + 12));
        }
        float *c0 = C + (t + 0) * ldc + c;
        float *c1 = C + (t + 1) * ldc + c;
        float *c2 = C + (t + 2) * ldc + c;
        float *c3 = C + (t + 3) * ldc + c;
        vst1q_f32(c0, o00);
        vst1q_f32(c0 + 4, o01);
        vst1q_f32(c0 + 8, o02);
        vst1q_f32(c0 + 12, o03);
        vst1q_f32(c1, o10);
        vst1q_f32(c1 + 4, o11);
        vst1q_f32(c1 + 8, o12);
        vst1q_f32(c1 + 12, o13);
        vst1q_f32(c2, o20);
        vst1q_f32(c2 + 4, o21);
        vst1q_f32(c2 + 8, o22);
        vst1q_f32(c2 + 12, o23);
        vst1q_f32(c3, o30);
        vst1q_f32(c3 + 4, o31);
        vst1q_f32(c3 + 8, o32);
        vst1q_f32(c3 + 12, o33);
      }
#elif SGL_HAS_AVX2
      for (; c + 16 <= d_cols; c += 16) {
        __m256 o00 = _mm256_setzero_ps(), o01 = _mm256_setzero_ps();
        __m256 o10 = _mm256_setzero_ps(), o11 = _mm256_setzero_ps();
        __m256 o20 = _mm256_setzero_ps(), o21 = _mm256_setzero_ps();
        __m256 o30 = _mm256_setzero_ps(), o31 = _mm256_setzero_ps();
        const float *bp = B + c;
        for (int64_t k = 0; k < T; ++k, bp += ldb) {
          __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8);
          __m256 w0 = _mm256_set1_ps(a0[k]);
          o00 = _mm256_fmadd_ps(b0, w0, o00);
          o01 = _mm256_fmadd_ps(b1, w0, o01);
          __m256 w1 = _mm256_set1_ps(a1[k]);
          o10 = _mm256_fmadd_ps(b0, w1, o10);
          o11 = _mm256_fmadd_ps(b1, w1, o11);
          __m256 w2 = _mm256_set1_ps(a2[k]);
          o20 = _mm256_fmadd_ps(b0, w2, o20);
          o21 = _mm256_fmadd_ps(b1, w2, o21);
          __m256 w3 = _mm256_set1_ps(a3[k]);
          o30 = _mm256_fmadd_ps(b0, w3, o30);
          o31 = _mm256_fmadd_ps(b1, w3, o31);
        }
        if (gate) {
          const float *g0 = gate + (t + 0) * ldg + c,
                      *g1 = gate + (t + 1) * ldg + c,
                      *g2 = gate + (t + 2) * ldg + c,
                      *g3 = gate + (t + 3) * ldg + c;
          o00 = _mm256_mul_ps(o00, _mm256_loadu_ps(g0));
          o01 = _mm256_mul_ps(o01, _mm256_loadu_ps(g0 + 8));
          o10 = _mm256_mul_ps(o10, _mm256_loadu_ps(g1));
          o11 = _mm256_mul_ps(o11, _mm256_loadu_ps(g1 + 8));
          o20 = _mm256_mul_ps(o20, _mm256_loadu_ps(g2));
          o21 = _mm256_mul_ps(o21, _mm256_loadu_ps(g2 + 8));
          o30 = _mm256_mul_ps(o30, _mm256_loadu_ps(g3));
          o31 = _mm256_mul_ps(o31, _mm256_loadu_ps(g3 + 8));
        }
        _mm256_storeu_ps(C + (t + 0) * ldc + c, o00);
        _mm256_storeu_ps(C + (t + 0) * ldc + c + 8, o01);
        _mm256_storeu_ps(C + (t + 1) * ldc + c, o10);
        _mm256_storeu_ps(C + (t + 1) * ldc + c + 8, o11);
        _mm256_storeu_ps(C + (t + 2) * ldc + c, o20);
        _mm256_storeu_ps(C + (t + 2) * ldc + c + 8, o21);
        _mm256_storeu_ps(C + (t + 3) * ldc + c, o30);
        _mm256_storeu_ps(C + (t + 3) * ldc + c + 8, o31);
      }
#endif
      for (; c < d_cols; ++c) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int64_t k = 0; k < T; ++k) {
          float bv = B[k * ldb + c];
          s0 += a0[k] * bv;
          s1 += a1[k] * bv;
          s2 += a2[k] * bv;
          s3 += a3[k] * bv;
        }
        C[(t + 0) * ldc + c] = gate ? s0 * gate[(t + 0) * ldg + c] : s0;
        C[(t + 1) * ldc + c] = gate ? s1 * gate[(t + 1) * ldg + c] : s1;
        C[(t + 2) * ldc + c] = gate ? s2 * gate[(t + 2) * ldg + c] : s2;
        C[(t + 3) * ldc + c] = gate ? s3 * gate[(t + 3) * ldg + c] : s3;
      }
    } else {
      for (int64_t tt = t; tt < t_end; ++tt) {
        const float *at = A + tt * T;
        int64_t c = 0;
#if SGL_HAS_NEON
        for (; c + 16 <= d_cols; c += 16) {
          float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0),
                      o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
          const float *bp = B + c;
          for (int64_t k = 0; k < T; ++k, bp += ldb) {
            float32x4_t wk = vdupq_n_f32(at[k]);
            o0 = vfmaq_f32(o0, vld1q_f32(bp), wk);
            o1 = vfmaq_f32(o1, vld1q_f32(bp + 4), wk);
            o2 = vfmaq_f32(o2, vld1q_f32(bp + 8), wk);
            o3 = vfmaq_f32(o3, vld1q_f32(bp + 12), wk);
          }
          if (gate) {
            const float *gt = gate + tt * ldg + c;
            o0 = vmulq_f32(o0, vld1q_f32(gt));
            o1 = vmulq_f32(o1, vld1q_f32(gt + 4));
            o2 = vmulq_f32(o2, vld1q_f32(gt + 8));
            o3 = vmulq_f32(o3, vld1q_f32(gt + 12));
          }
          float *cp = C + tt * ldc + c;
          vst1q_f32(cp, o0);
          vst1q_f32(cp + 4, o1);
          vst1q_f32(cp + 8, o2);
          vst1q_f32(cp + 12, o3);
        }
#elif SGL_HAS_AVX2
        for (; c + 16 <= d_cols; c += 16) {
          __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
          const float *bp = B + c;
          for (int64_t k = 0; k < T; ++k, bp += ldb) {
            __m256 wk = _mm256_set1_ps(at[k]);
            o0 = _mm256_fmadd_ps(_mm256_loadu_ps(bp), wk, o0);
            o1 = _mm256_fmadd_ps(_mm256_loadu_ps(bp + 8), wk, o1);
          }
          if (gate) {
            const float *gt = gate + tt * ldg + c;
            o0 = _mm256_mul_ps(o0, _mm256_loadu_ps(gt));
            o1 = _mm256_mul_ps(o1, _mm256_loadu_ps(gt + 8));
          }
          _mm256_storeu_ps(C + tt * ldc + c, o0);
          _mm256_storeu_ps(C + tt * ldc + c + 8, o1);
        }
#endif
        for (; c < d_cols; ++c) {
          float s = 0;
          for (int64_t k = 0; k < T; ++k)
            s += at[k] * B[k * ldb + c];
          C[tt * ldc + c] = gate ? s * gate[tt * ldg + c] : s;
        }
      }
    }
  }
}

// ---------- Op 6: SelfAttnApply (attn [H, N, T, T], v [T, N, D] -> out [T, N,
// D]) ----------
struct SelfAttnWork {
  const float *attn;
  const float *v;
  float *out;
  int64_t H, N, n, T, D, d_h;
  int64_t rows_per_task;
};

inline void ComputeSelfAttnRows(const SelfAttnWork &w, int64_t t_beg,
                                int64_t t_end) {
  const int64_t T = w.T, N = w.N, D = w.D, d_h = w.d_h;
  const int64_t v_stride = N * D;
  const float *v_n = w.v + w.n * D;
  float *out_n = w.out + w.n * D;
  for (int64_t h = 0; h < w.H; ++h) {
    const float *a_hn = w.attn + (h * N + w.n) * T * T;
    AttnValueRows(a_hn, T, v_n + h * d_h, v_stride, nullptr, 0, out_n + h * d_h,
                  v_stride, d_h, t_beg, t_end);
  }
}
inline void SelfAttnWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const SelfAttnWork *>(usr);
  int64_t tb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t te = std::min<int64_t>(w->T, tb + w->rows_per_task);
  if (tb < te)
    ComputeSelfAttnRows(*w, tb, te);
}
inline void *ORT_API_CALL CreateSelfAttn(const OrtCustomOp *, const OrtApi *,
                                         const OrtKernelInfo *) {
  return new int(1);
}
inline void ORT_API_CALL DestroySelfAttn(void *p) {
  delete static_cast<int *>(p);
}
inline const char *ORT_API_CALL NameSelfAttn(const OrtCustomOp *) {
  return "SelfAttnApply";
}
inline size_t ORT_API_CALL TwoInputs(const OrtCustomOp *) { return 2; }
inline void ORT_API_CALL ComputeSelfAttn(void *, OrtKernelContext *ctx) {
  const OrtValue *v_attn = nullptr;
  const OrtValue *v_val = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &v_attn)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 1, &v_val)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  OrtTensorTypeAndShapeInfo *ia = nullptr;
  OrtTensorTypeAndShapeInfo *iv = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_attn, &ia));
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_val, &iv));
  int64_t ad[4] = {}, vd[3] = {};
  IgnoreStatus(g_ort->GetDimensions(ia, ad, 4));
  IgnoreStatus(g_ort->GetDimensions(iv, vd, 3));
  g_ort->ReleaseTensorTypeAndShapeInfo(ia);
  g_ort->ReleaseTensorTypeAndShapeInfo(iv);
  const int64_t H = ad[0], N = ad[1], T = ad[2], D = vd[2], d_h = D / H;
  OrtValue *v_out = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetOutput(ctx, 0, vd, 3, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  const float *attn = nullptr;
  const float *val = nullptr;
  float *out = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(v_attn, reinterpret_cast<const void **>(&attn)));
  IgnoreStatus(
      g_ort->GetTensorData(v_val, reinterpret_cast<const void **>(&val)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));

  for (int64_t n = 0; n < N; ++n) {
    SelfAttnWork work{attn, val, out, H, N, n, T, D, d_h, T};
    if (T * D >= 8192 && T >= 16) {
      size_t n_tasks = std::min<size_t>(4, static_cast<size_t>(T / 4));
      work.rows_per_task = (T + static_cast<int64_t>(n_tasks) - 1) /
                           static_cast<int64_t>(n_tasks);
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, SelfAttnWorker,
                                                          n_tasks, 0, &work)) {
        g_ort->ReleaseStatus(s);
        ComputeSelfAttnRows(work, 0, T);
      }
    } else {
      ComputeSelfAttnRows(work, 0, T);
    }
  }
}

// ---------- Op 7: NonlinAttnApply (attn [H, N, T, T], proj3 [T, N, 3*D] -> out
// [T, N, D]) ----------
struct NonlinPrepWork {
  const float *proj3;
  float *v_mod;
  int64_t T, N, n, D;
  int64_t rows_per_task;
};
inline void ComputeNonlinPrepRows(const NonlinPrepWork &w, int64_t t_beg,
                                  int64_t t_end) {
  const int64_t D = w.D, D3 = 3 * D;
  for (int64_t t = t_beg; t < t_end; ++t) {
    const float *a = w.proj3 + (t * w.N + w.n) * D3;
    const float *v = a + D;
    float *dst = w.v_mod + t * D;
    int64_t c = 0;
#if SGL_HAS_NEON
    for (; c + 8 <= D; c += 8) {
      vst1q_f32(dst + c,
                vmulq_f32(vld1q_f32(v + c), SimdTanh(vld1q_f32(a + c))));
      vst1q_f32(dst + c + 4, vmulq_f32(vld1q_f32(v + c + 4),
                                       SimdTanh(vld1q_f32(a + c + 4))));
    }
#elif SGL_HAS_AVX2
    for (; c + 8 <= D; c += 8) {
      _mm256_storeu_ps(dst + c,
                       _mm256_mul_ps(_mm256_loadu_ps(v + c),
                                     SimdTanh8(_mm256_loadu_ps(a + c))));
    }
#endif
    for (; c < D; ++c)
      dst[c] = v[c] * std::tanh(a[c]);
  }
}
inline void NonlinPrepWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const NonlinPrepWork *>(usr);
  int64_t tb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t te = std::min<int64_t>(w->T, tb + w->rows_per_task);
  if (tb < te)
    ComputeNonlinPrepRows(*w, tb, te);
}

struct NonlinMulWork {
  const float *a0;
  const float *v_mod;
  const float *gate;
  float *out;
  int64_t T, D, N, rows_per_task;
};
inline void ComputeNonlinMulRows(const NonlinMulWork &w, int64_t tb,
                                 int64_t te) {
  AttnValueRows(w.a0, w.T, w.v_mod, w.D, w.gate, w.N * 3 * w.D, w.out,
                w.N * w.D, w.D, tb, te);
}
inline void NonlinMulWorker(void *usr, size_t tid) {
  const auto *w = static_cast<const NonlinMulWork *>(usr);
  int64_t tb = static_cast<int64_t>(tid) * w->rows_per_task;
  int64_t te = std::min<int64_t>(w->T, tb + w->rows_per_task);
  if (tb < te)
    ComputeNonlinMulRows(*w, tb, te);
}

inline const char *ORT_API_CALL NameNonlin(const OrtCustomOp *) {
  return "NonlinAttnApply";
}
inline void ORT_API_CALL ComputeNonlin(void *op_kernel, OrtKernelContext *ctx) {
  auto *pool = static_cast<ScratchPool *>(op_kernel);
  const OrtValue *v_attn = nullptr;
  const OrtValue *v_p3 = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &v_attn)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 1, &v_p3)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  OrtTensorTypeAndShapeInfo *ia = nullptr;
  OrtTensorTypeAndShapeInfo *ip = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_attn, &ia));
  IgnoreStatus(g_ort->GetTensorTypeAndShape(v_p3, &ip));
  int64_t ad[4] = {}, pd[3] = {};
  IgnoreStatus(g_ort->GetDimensions(ia, ad, 4));
  IgnoreStatus(g_ort->GetDimensions(ip, pd, 3));
  g_ort->ReleaseTensorTypeAndShapeInfo(ia);
  g_ort->ReleaseTensorTypeAndShapeInfo(ip);
  const int64_t N = ad[1], T = ad[2], D = pd[2] / 3;
  int64_t out_dims[3] = {T, N, D};
  OrtValue *v_out = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 3, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  const float *attn = nullptr;
  const float *p3 = nullptr;
  float *out = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(v_attn, reinterpret_cast<const void **>(&attn)));
  IgnoreStatus(
      g_ort->GetTensorData(v_p3, reinterpret_cast<const void **>(&p3)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));

  auto vmod_buf = pool->Acquire(static_cast<size_t>(T * D));
  for (int64_t n = 0; n < N; ++n) {
    NonlinPrepWork pwork{p3, vmod_buf.data(), T, N, n, D, T};
    if (T * D >= 8192 && T >= 16) {
      size_t nt = std::min<size_t>(4, static_cast<size_t>(T / 4));
      pwork.rows_per_task =
          (T + static_cast<int64_t>(nt) - 1) / static_cast<int64_t>(nt);
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, NonlinPrepWorker,
                                                          nt, 0, &pwork)) {
        g_ort->ReleaseStatus(s);
        ComputeNonlinPrepRows(pwork, 0, T);
      }
    } else {
      ComputeNonlinPrepRows(pwork, 0, T);
    }

    const float *a0 = attn + n * T * T; // head 0 for batch n
    const float *g_ptr = p3 + n * (3 * D) + 2 * D;
    float *out_n = out + n * D;
    NonlinMulWork mwork{a0, vmod_buf.data(), g_ptr, out_n, T, D, N, T};
    if (T * D >= 6144 && T >= 16) {
      size_t nt = std::min<size_t>(4, static_cast<size_t>(T / 4));
      mwork.rows_per_task =
          (T + static_cast<int64_t>(nt) - 1) / static_cast<int64_t>(nt);
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, NonlinMulWorker,
                                                          nt, 0, &mwork)) {
        g_ort->ReleaseStatus(s);
        ComputeNonlinMulRows(mwork, 0, T);
      }
    } else {
      ComputeNonlinMulRows(mwork, 0, T);
    }
  }
}

// ---------- Op 8 & 9: ConvNeXtPreDw7x7 & ConvNeXtPostPermuteOut (for quantized
// pw1/pw2 path!) ---------- ConvNeXtPreDw7x7: x [N, C, H, W], dw_w [7, 7, C],
// dw_b [C] -> dw_flat [N*H*W, C]
inline void *ORT_API_CALL CreateDummy(const OrtCustomOp *, const OrtApi *,
                                      const OrtKernelInfo *) {
  return new int(1);
}
inline void ORT_API_CALL DestroyDummy(void *p) { delete static_cast<int *>(p); }
inline const char *ORT_API_CALL NamePreDw(const OrtCustomOp *) {
  return "ConvNeXtPreDw7x7";
}
inline size_t ORT_API_CALL ThreeInputs(const OrtCustomOp *) { return 3; }
inline void ORT_API_CALL ComputePreDw(void *op_kernel, OrtKernelContext *ctx) {
  auto *pool = static_cast<ScratchPool *>(op_kernel);
  const OrtValue *ins[3] = {};
  for (size_t i = 0; i < 3; ++i) {
    if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, i, &ins[i])) {
      g_ort->ReleaseStatus(s);
      return;
    }
  }
  OrtTensorTypeAndShapeInfo *info = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(ins[0], &info));
  int64_t dims[4] = {};
  IgnoreStatus(g_ort->GetDimensions(info, dims, 4));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3], HW = H * W;
  int64_t out_dims[2] = {N * HW, C};
  OrtValue *v_out = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 2, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  const float *x = nullptr;
  const float *dw_w = nullptr;
  const float *dw_b = nullptr;
  float *out = nullptr;
  IgnoreStatus(
      g_ort->GetTensorData(ins[0], reinterpret_cast<const void **>(&x)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[1], reinterpret_cast<const void **>(&dw_w)));
  IgnoreStatus(
      g_ort->GetTensorData(ins[2], reinterpret_cast<const void **>(&dw_b)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));

  auto nhwc = pool->Acquire(static_cast<size_t>(HW * C));
  for (int64_t n = 0; n < N; ++n) {
    const float *xn = x + n * C * HW;
    for (int64_t p = 0; p < HW; ++p) {
      float *d = nhwc.data() + p * C;
      for (int64_t c = 0; c < C; ++c)
        d[c] = xn[c * HW + p];
    }
    ConvNeXtDwWork dwork{nhwc.data(), dw_w, dw_b, out + n * HW * C, H, W, C, H};
    if (H >= 64) {
      dwork.rows_per_task = (H + 3) / 4;
      if (OrtStatus *s = g_ort->KernelContext_ParallelFor(ctx, ConvNeXtDwWorker,
                                                          4, 0, &dwork)) {
        g_ort->ReleaseStatus(s);
        ComputeConvNeXtDwRows(dwork, 0, H);
      }
    } else {
      ComputeConvNeXtDwRows(dwork, 0, H);
    }
  }
}

// ConvNeXtPostOut: x [N, C, H, W], pw2_flat [N*H*W, C] -> out [N, H, C*W]
inline const char *ORT_API_CALL NamePostOut(const OrtCustomOp *) {
  return "ConvNeXtPostPermuteOut";
}
inline void ORT_API_CALL ComputePostOut(void *, OrtKernelContext *ctx) {
  const OrtValue *vx = nullptr;
  const OrtValue *vp = nullptr;
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 0, &vx)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  if (OrtStatus *s = g_ort->KernelContext_GetInput(ctx, 1, &vp)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  OrtTensorTypeAndShapeInfo *info = nullptr;
  IgnoreStatus(g_ort->GetTensorTypeAndShape(vx, &info));
  int64_t dims[4] = {};
  IgnoreStatus(g_ort->GetDimensions(info, dims, 4));
  g_ort->ReleaseTensorTypeAndShapeInfo(info);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3], HW = H * W;
  int64_t out_dims[3] = {N, H, C * W};
  OrtValue *v_out = nullptr;
  if (OrtStatus *s =
          g_ort->KernelContext_GetOutput(ctx, 0, out_dims, 3, &v_out)) {
    g_ort->ReleaseStatus(s);
    return;
  }
  const float *x = nullptr;
  const float *pw2 = nullptr;
  float *out = nullptr;
  IgnoreStatus(g_ort->GetTensorData(vx, reinterpret_cast<const void **>(&x)));
  IgnoreStatus(g_ort->GetTensorData(vp, reinterpret_cast<const void **>(&pw2)));
  IgnoreStatus(
      g_ort->GetTensorMutableData(v_out, reinterpret_cast<void **>(&out)));
  for (int64_t n = 0; n < N; ++n) {
    const float *xn = x + n * C * HW;
    const float *pn = pw2 + n * HW * C;
    float *on = out + n * H * C * W;
    for (int64_t h = 0; h < H; ++h) {
      for (int64_t c = 0; c < C; ++c) {
        float *d_cw = on + (h * C + c) * W;
        const float *x_cw = xn + (c * H + h) * W;
        const float *p_hw = pn + h * W * C + c;
        for (int64_t w = 0; w < W; ++w) {
          d_cw[w] = x_cw[w] + p_hw[w * C];
        }
      }
    }
  }
}

// ---------- Common ORT descriptors & domain registration ----------
inline const char *ORT_API_CALL GetExecProvider(const OrtCustomOp *) {
  return nullptr;
}
inline ONNXTensorElementDataType ORT_API_CALL GetFloatType(const OrtCustomOp *,
                                                           size_t) {
  return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
inline size_t ORT_API_CALL GetOneCount(const OrtCustomOp *) { return 1; }
inline OrtCustomOpInputOutputCharacteristic ORT_API_CALL
GetReqChar(const OrtCustomOp *, size_t) {
  return INPUT_OUTPUT_REQUIRED;
}
inline OrtMemType ORT_API_CALL GetInMemType(const OrtCustomOp *, size_t) {
  return OrtMemTypeDefault;
}
inline int ORT_API_CALL GetStartVer(const OrtCustomOp *) { return 1; }
inline int ORT_API_CALL GetEndVer(const OrtCustomOp *) { return 2147483647; }

inline OrtCustomOp MakeCustomOp(
    void *(ORT_API_CALL *create_fn)(const OrtCustomOp *, const OrtApi *,
                                    const OrtKernelInfo *),
    const char *(ORT_API_CALL *name_fn)(const OrtCustomOp *),
    ONNXTensorElementDataType(ORT_API_CALL *in_type_fn)(const OrtCustomOp *,
                                                        size_t),
    size_t(ORT_API_CALL *in_cnt_fn)(const OrtCustomOp *),
    void(ORT_API_CALL *compute_fn)(void *, OrtKernelContext *),
    void(ORT_API_CALL *destroy_fn)(void *)) {
  OrtCustomOp op{};
  op.version = 17;
  op.CreateKernel = create_fn;
  op.GetName = name_fn;
  op.GetExecutionProviderType = GetExecProvider;
  op.GetInputType = in_type_fn;
  op.GetInputTypeCount = in_cnt_fn;
  op.GetOutputType = GetFloatType;
  op.GetOutputTypeCount = GetOneCount;
  op.KernelCompute = compute_fn;
  op.KernelDestroy = destroy_fn;
  op.GetInputCharacteristic = GetReqChar;
  op.GetOutputCharacteristic = GetReqChar;
  op.GetInputMemoryType = GetInMemType;
  op.GetStartVersion = GetStartVer;
  op.GetEndVersion = GetEndVer;
  return op;
}

inline OrtCustomOp g_swoosh_exact =
    MakeCustomOp(CreateSwooshExact, NameSwooshExact, GetFloatType, GetOneCount,
                 ComputeSwoosh, DestroySwoosh);
inline OrtCustomOp g_swoosh_fast =
    MakeCustomOp(CreateSwooshFast, NameSwooshFast, GetFloatType, GetOneCount,
                 ComputeSwoosh, DestroySwoosh);
inline OrtCustomOp g_conv_core =
    MakeCustomOp(CreateConvCore, NameConvCore, ConvCoreInputType,
                 ConvCoreNumInputs, ComputeConvCore, DestroyConvCore);
inline OrtCustomOp g_rel_pos =
    MakeCustomOp(CreateRelPos, NameRelPos, RelPosInputType, RelPosNumInputs,
                 ComputeRelPos, DestroyRelPos);
inline OrtCustomOp g_convnext_out =
    MakeCustomOp(CreateConvNeXt, NameConvNeXt, ConvNeXtType, ConvNeXtNumInputs,
                 ComputeConvNeXt, DestroyConvNeXt);
inline OrtCustomOp g_self_attn =
    MakeCustomOp(CreateSelfAttn, NameSelfAttn, GetFloatType, TwoInputs,
                 ComputeSelfAttn, DestroySelfAttn);
inline OrtCustomOp g_nonlin_attn =
    MakeCustomOp(CreatePoolKernel, NameNonlin, GetFloatType, TwoInputs,
                 ComputeNonlin, DestroyPoolKernel);
inline OrtCustomOp g_convnext_predw =
    MakeCustomOp(CreatePoolKernel, NamePreDw, GetFloatType, ThreeInputs,
                 ComputePreDw, DestroyPoolKernel);
inline OrtCustomOp g_convnext_post =
    MakeCustomOp(CreateDummy, NamePostOut, GetFloatType, TwoInputs,
                 ComputePostOut, DestroyDummy);

inline OrtStatus *RegisterSglangXasrDomain(OrtSessionOptions *options,
                                           const OrtApiBase *api_base) {
  g_ort = api_base->GetApi(17);
  if (!g_ort)
    return nullptr;
  OrtCustomOpDomain *domain = nullptr;
  if (OrtStatus *s = g_ort->CreateCustomOpDomain("com.sglang", &domain))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_swoosh_exact))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_swoosh_fast))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_conv_core))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_rel_pos))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_convnext_out))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_self_attn))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_nonlin_attn))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_convnext_predw))
    return s;
  if (OrtStatus *s = g_ort->CustomOpDomain_Add(domain, &g_convnext_post))
    return s;
  return g_ort->AddCustomOpDomain(options, domain);
}

} // namespace sglang_xasr_ops
