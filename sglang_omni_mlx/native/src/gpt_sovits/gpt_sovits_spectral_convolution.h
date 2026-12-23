// SPDX-License-Identifier: Apache-2.0
// Same-padded 1-D convolutions computed block by block through a short
// discrete Fourier transform. Wide kernels over many channels take under a
// third of mx::conv1d's multiplications this way, all in matrix products.
#pragma once

#include "mlx/mlx.h"

namespace gpt_sovits {

class SpectralConvolution {
public:
  // For kernels of kernel_size frames, an odd number, and frames of dtype.
  SpectralConvolution(int kernel_size, mlx::core::Dtype dtype);

  // A weight [output channels, kernel_size, channels] as Convolve takes it,
  // [products, channels, output channels].
  mlx::core::array TransformWeight(const mlx::core::array &weight) const;

  // x [1, frames, channels] convolved with a transformed weight that has as
  // many output channels.
  mlx::core::array Convolve(const mlx::core::array &x,
                            const mlx::core::array &transformed_weight,
                            int dilation) const;

private:
  int kernel_size_;
  // The frames a transform yields: those whose kernel lies within it.
  int block_size_;
  mlx::core::Dtype dtype_;
  // From a block's frames to the input factor of every product.
  mlx::core::array forward_;
  // From a kernel to the weight factor of every product.
  mlx::core::array kernel_transform_;
  // From the products to the block's output frames.
  mlx::core::array inverse_;
};

} // namespace gpt_sovits
