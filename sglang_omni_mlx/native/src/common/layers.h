// SPDX-License-Identifier: Apache-2.0
// Checkpoint weights and the layers built on them: linear (quantized when the
// checkpoint is), norms, embeddings and activations, and the relative shift
// and LSTM step that several models share.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>

#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace omni_common {

struct QuantizationConfig {
  int group_size = 0;
  int bits = 0;
  std::string mode = "affine";
};

using WeightMap = std::unordered_map<std::string, mlx::core::array>;

// A file's bytes; throws std::runtime_error when it cannot be read.
std::string ReadFile(const std::filesystem::path &path);
nlohmann::json ReadJson(const std::filesystem::path &path);
// A YAML file as JSON, its plain scalars typed as PyYAML's safe loader types
// them and its quoted scalars kept as strings.
nlohmann::json ReadYaml(const std::filesystem::path &path);
// Every .safetensors file in the directory, names as stored.
WeightMap LoadSafetensors(const std::filesystem::path &model_directory);

class Checkpoint {
public:
  // Evaluates the weights; layers stored with .scales are quantized with the
  // config's quantization for their prefix, else its top-level quantization,
  // as the checkpoint was.
  Checkpoint(WeightMap weights, const nlohmann::json &config);

  const mlx::core::array &Weight(const std::string &name) const;
  bool Has(const std::string &name) const;
  // Throws std::invalid_argument unless name's tensor has shape.
  void RequireShape(const std::string &name,
                    const mlx::core::Shape &shape) const;
  const QuantizationConfig &Quantization(const std::string &prefix) const;
  mlx::core::array Linear(const mlx::core::array &x,
                          const std::string &prefix) const;
  // Convolutions of channels-last x by prefix.weight [out, kernel..., in /
  // groups], plus prefix.bias when the checkpoint has one.
  mlx::core::array Conv1d(const mlx::core::array &x, const std::string &prefix,
                          int stride = 1, int padding = 0, int dilation = 1,
                          int groups = 1) const;
  mlx::core::array Conv2d(const mlx::core::array &x, const std::string &prefix,
                          int stride = 1, int padding = 0,
                          int groups = 1) const;
  mlx::core::array LayerNorm(const mlx::core::array &x,
                             const std::string &prefix, float eps) const;
  mlx::core::array RmsNorm(const mlx::core::array &x, const std::string &prefix,
                           float eps) const;
  // Rows of an embedding table for ids.
  mlx::core::array Embed(const mlx::core::array &ids,
                         const std::string &prefix) const;
  // An embedding table used as the output projection.
  mlx::core::array TiedProjection(const mlx::core::array &x,
                                  const std::string &prefix) const;

private:
  WeightMap weights_;
  QuantizationConfig quantization_;
  std::unordered_map<std::string, QuantizationConfig> quantization_by_prefix_;
};

// Whether models quantize weights at load (QuantizedCheckpoint and their own
// expert stacks); --full-precision clears it before a model loads.
void SetLoadTimeQuantization(bool enabled);
bool LoadTimeQuantization();

// The bits a weight is quantized to at load, by name; 0 leaves it as stored.
using QuantizationBits = std::function<int(const std::string &name)>;

// A checkpoint of weights whose two-dimensional .weight arrays are quantized
// at load to bits_for's bits in groups of group_size, as an MLX checkpoint
// stores them (.weight packed, with .scales and .biases), with each quantized
// layer's quantization added to config. Rows not a whole number of groups
// stay as stored, and every weight does without LoadTimeQuantization or when
// config already has a quantization, the checkpoint's own.
Checkpoint QuantizedCheckpoint(WeightMap weights, nlohmann::json config,
                               int group_size,
                               const QuantizationBits &bits_for);

// A scalar operand as MLX's Python and Swift bindings make one: a constant
// of the other operand's dtype, so a half-precision tensor is not promoted.
mlx::core::array Scalar(float value, mlx::core::Dtype dtype);
mlx::core::array Scalar(float value, const mlx::core::array &like);

// x sliced to [begin, end) along its last axis, or along axis.
mlx::core::array SliceLast(const mlx::core::array &x, int begin, int end);
mlx::core::array SliceAxis(const mlx::core::array &x, int axis, int begin,
                           int end);

// Activations in x's dtype.
mlx::core::array Gelu(const mlx::core::array &x);
// GELU's tanh approximation, mlx.nn.gelu_approx.
mlx::core::array TanhGelu(const mlx::core::array &x);
mlx::core::array Silu(const mlx::core::array &x);
// Silu(gate) * up, the gated MLP's activation.
mlx::core::array Swiglu(const mlx::core::array &gate,
                        const mlx::core::array &up);
// x * tanh(softplus(x)).
mlx::core::array Mish(const mlx::core::array &x);
mlx::core::array LeakyRelu(const mlx::core::array &x, float negative_slope);
// [batch, length, width] to [batch, heads, length, width / heads].
mlx::core::array SplitHeads(const mlx::core::array &x, int head_count);
// [batch, heads, length, width] to [batch, length, heads * width].
mlx::core::array MergeHeads(const mlx::core::array &x);
// LayerNorm(x) * (1 + scale) + shift as one fused norm without the norm's own
// weights, the DiT blocks' adaptive LayerNorm; scale and shift hold one width
// shared by every row.
mlx::core::array ModulatedLayerNorm(const mlx::core::array &x,
                                    const mlx::core::array &shift,
                                    const mlx::core::array &scale, float eps);
// The vocoders' Snake, x + sin(alpha * x)^2 / (beta + 1e-9), alpha and beta
// per channel and broadcast against x: BigVGAN's SnakeBeta, or DAC's Snake
// with beta = alpha. With log_scale they hold log alpha and log beta.
mlx::core::array Snake(const mlx::core::array &x, const mlx::core::array &alpha,
                       const mlx::core::array &beta, bool log_scale = false);

// A mixture of experts' outputs [tokens, experts_per_token, width] for hidden
// [tokens, width] routed to indices [tokens, experts_per_token]. run_experts
// applies each row's expert, gathering by row_experts: rows [tokens *
// experts_per_token, 1, width] sorted by expert for more than one token, else
// [tokens, 1, 1, width] under indices.
using ExpertRunner = std::function<mlx::core::array(
    const mlx::core::array &rows, const mlx::core::array &row_experts,
    bool sorted)>;
mlx::core::array RouteToExperts(const mlx::core::array &hidden,
                                const mlx::core::array &indices,
                                const ExpertRunner &run_experts);

// Transformer-XL's relative shift of position scores [batch, heads, queries,
// positions] to [batch, heads, queries, key_count]: each row's columns line up
// with its keys' relative positions. Needs positions >= queries + key_count -
// 1.
mlx::core::array RelativeShift(const mlx::core::array &scores, int key_count);

// A transposed convolution's weight [out, kernel, in] at stride as one
// stride-1 convolution's [stride * out, ceil(kernel / stride), in], output
// channel p * out + o giving output step q * stride + p. MLX runs transposed
// convolutions as an unfold of the zero-dilated input and a GEMM, stride
// times the work and off its implicit-GEMM path.
mlx::core::array TransposedConvolutionPhases(const mlx::core::array &weight,
                                             int stride);
// mlx::core::conv_transpose1d(x, weight, stride, padding) for x [batch, time,
// in], from TransposedConvolutionPhases(weight, stride) and weight's kernel
// size.
mlx::core::array ConvolveTransposed(const mlx::core::array &x,
                                    const mlx::core::array &phases, int stride,
                                    int kernel_size, int padding = 0);

// Runs bfloat16 matmuls by a matrix of bits in groups of group_size at the
// three row counts for which MLX's CUDA backend compiles its own kernel (up to
// 16, 32 and 64), about 30 s of NVRTC each, so that no request waits for them.
void WarmQuantizedMatmul(int group_size, int bits);

// Folds every batch norm module.norm_name (running statistics, weight, bias)
// into the module's depthwise_conv before it, giving that convolution a bias,
// and drops the norm's tensors.
void FoldBatchNorms(WeightMap &weights, const std::string &norm_name,
                    float eps);

// One LSTM step in MLXNN's formulation. gates [1, 4 * hidden] are x * Wx^T +
// bias in input, forget, candidate, output order; with no state the step
// starts from zeros, adding no recurrent term and no carried cell.
struct LstmCell {
  mlx::core::array hidden;
  mlx::core::array cell;
};
LstmCell LstmStep(const mlx::core::array &gates,
                  const std::optional<LstmCell> &state,
                  const mlx::core::array &recurrent_weight);

} // namespace omni_common
