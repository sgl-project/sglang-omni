// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_spectral_convolution.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

// Frames of input a transform reads. Smaller ones yield too few frames each,
// larger ones spend more on the transform than they save.
constexpr int kTransformSize = 32;
constexpr int kNyquistBin = kTransformSize / 2;
// The spectrum of real frames is real at the first and the Nyquist bin, which
// take one product each. A complex product at the bins between takes three.
constexpr int kProductCount = 2 + 3 * (kNyquistBin - 1);

// A row-major matrix under construction.
struct Matrix {
  Matrix(int row_count, int column_count)
      : rows(row_count), columns(column_count),
        values(static_cast<size_t>(row_count) * column_count) {}
  double &at(int row, int column) {
    return values[static_cast<size_t>(row) * columns + column];
  }
  mx::array To(mx::Dtype dtype) const {
    const std::vector<float> floats(values.begin(), values.end());
    return mx::astype(mx::array(floats.data(), {rows, columns}), dtype);
  }

  int rows;
  int columns;
  std::vector<double> values;
};

} // namespace

// Note (XXXXRT666): with a + ib the spectrum of a block and c + id the
// conjugate of the kernel's, the output's spectrum is
// (a + ib)(c + id) = (p - r) + i(p + q) for the three real products
// p = (a + b)c, q = a(d - c) and r = b(c + d). Each bin between the first and
// the Nyquist one has its p, q and r in consecutive rows.
SpectralConvolution::SpectralConvolution(int kernel_size, mx::Dtype dtype)
    : kernel_size_(kernel_size), block_size_(kTransformSize - kernel_size + 1),
      dtype_(dtype), forward_(mx::array(0.0f)),
      kernel_transform_(mx::array(0.0f)), inverse_(mx::array(0.0f)) {
  Matrix forward(kProductCount, kTransformSize);
  Matrix kernel(kProductCount, kernel_size);
  Matrix inverse(block_size_, kProductCount);
  for (int bin = 0; bin <= kNyquistBin; ++bin) {
    const bool is_real = bin == 0 || bin == kNyquistBin;
    const int row = bin == 0 ? 0 : bin == kNyquistBin ? 1 : 2 + 3 * (bin - 1);
    // A bin between the first and the Nyquist one stands for its mirror too.
    const double scale = (is_real ? 1.0 : 2.0) / kTransformSize;
    const auto angle = [&](int frame) {
      return 2.0 * std::numbers::pi * ((bin * frame) % kTransformSize) /
             kTransformSize;
    };
    for (int frame = 0; frame < kTransformSize; ++frame) {
      const double real = std::cos(angle(frame));
      const double imaginary = -std::sin(angle(frame));
      if (is_real) {
        forward.at(row, frame) = real;
      } else {
        forward.at(row, frame) = real + imaginary;
        forward.at(row + 1, frame) = real;
        forward.at(row + 2, frame) = imaginary;
      }
    }
    for (int frame = 0; frame < kernel_size; ++frame) {
      const double real = scale * std::cos(angle(frame));
      const double imaginary = scale * std::sin(angle(frame));
      if (is_real) {
        kernel.at(row, frame) = real;
      } else {
        kernel.at(row, frame) = real;
        kernel.at(row + 1, frame) = imaginary - real;
        kernel.at(row + 2, frame) = real + imaginary;
      }
    }
    for (int frame = 0; frame < block_size_; ++frame) {
      const double cosine = std::cos(angle(frame));
      const double sine = std::sin(angle(frame));
      if (is_real) {
        inverse.at(frame, row) = cosine;
      } else {
        inverse.at(frame, row) = cosine - sine;
        inverse.at(frame, row + 1) = -sine;
        inverse.at(frame, row + 2) = -cosine;
      }
    }
  }
  forward_ = forward.To(dtype);
  kernel_transform_ = kernel.To(mx::float32);
  inverse_ = inverse.To(dtype);
  mx::eval(forward_, kernel_transform_, inverse_);
}

mx::array SpectralConvolution::TransformWeight(const mx::array &weight) const {
  const int output_channels = weight.shape(0), channels = weight.shape(2);
  const mx::array kernels =
      mx::reshape(mx::transpose(mx::astype(weight, mx::float32), {1, 2, 0}),
                  {kernel_size_, channels * output_channels});
  return mx::astype(mx::reshape(mx::matmul(kernel_transform_, kernels),
                                {kProductCount, channels, output_channels}),
                    dtype_);
}

mx::array SpectralConvolution::Convolve(const mx::array &x,
                                        const mx::array &transformed_weight,
                                        int dilation) const {
  const int frames = x.shape(1), channels = x.shape(2);
  // A dilated kernel sees every dilation-th frame, so each of the first
  // dilation frames starts its own block.
  const int hop = block_size_ * dilation;
  const int block_count = (frames + hop - 1) / hop;
  const int reach = kernel_size_ / 2 * dilation;
  const int output_frames = block_count * hop;
  // mx::pad fills the whole output before it copies x, twice the writes.
  const mx::array padded = mx::concatenate(
      {mx::zeros({1, reach, channels}, x.dtype()), x,
       mx::zeros({1, reach + output_frames - frames, channels}, x.dtype())},
      1);
  // One matrix for each of the dilation blocks that start within a hop, so the
  // blocks of a product are rows of one matrix without a copy.
  const mx::array blocks =
      mx::as_strided(padded, {block_count, dilation, kTransformSize, channels},
                     {static_cast<int64_t>(hop) * channels, channels,
                      static_cast<int64_t>(dilation) * channels, 1},
                     0);
  const mx::array factors =
      mx::transpose(mx::flatten(mx::matmul(forward_, blocks), 0, 1), {1, 0, 2});
  const mx::array products =
      mx::reshape(mx::matmul(factors, transformed_weight),
                  {kProductCount, block_count, dilation * channels});
  const mx::array output =
      mx::reshape(mx::matmul(inverse_, mx::transpose(products, {1, 0, 2})),
                  {1, output_frames, channels});
  return output_frames == frames
             ? output
             : mx::slice(output, {0, 0, 0}, {1, frames, channels});
}

} // namespace gpt_sovits
