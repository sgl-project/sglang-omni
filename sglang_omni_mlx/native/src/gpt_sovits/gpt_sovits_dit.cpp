// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_dit.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "gpt_sovits/gpt_sovits_checkpoint.h"
#include "gpt_sovits/gpt_sovits_modules.h"
#include "gpt_sovits/gpt_sovits_reference.h"

namespace gpt_sovits {

namespace mx = mlx::core;
using omni_common::Scalar;

namespace {

constexpr int kHiddenChannels = 1024;
constexpr int kBlockCount = 22;
constexpr int kHeadCount = 16;
constexpr int kHeadChannels = 64;
constexpr int kTextBlockCount = 4;
constexpr int kTextKernelSize = 7;
constexpr int kPositionKernelSize = 31;
constexpr int kPositionGroups = 16;
// Frames to either side that the two position convolutions read.
constexpr int kPositionReach = 2 * (kPositionKernelSize / 2);
constexpr int kTimeFrequencyCount = 128;
// Flow times in [0, 1] are embedded as 0 to 1000.
constexpr float kTimeScale = 1000.0f;
constexpr float kFrequencyBase = 10000.0f;
constexpr float kNormEpsilon = 1e-6f;
constexpr int kBlockModulationCount = 6;
constexpr int kOutputModulationCount = 2;
constexpr float kMinGuidanceRate = 1e-5f;
// Shorter schedules change too much from step to step for the block cache.
constexpr int kMinCachedFlowSteps = 16;
// The block cache compares every fourth frame.
constexpr int kCacheFrameStride = 4;

const std::string kEstimator = "cfm.estimator.";

std::string BlockPrefix(int block) {
  return "transformer_blocks." + std::to_string(block) + ".";
}

// Whether only ComputeModulations reads a weight.
bool IsTimeWeight(const std::string &name) {
  return name.starts_with("time_embed.") || name.starts_with("norm_out.") ||
         name.find(".attn_norm.") != std::string::npos;
}

// The flow model's weights by name, without the prefix they share.
omni_common::WeightMap
LoadEstimator(const std::filesystem::path &sovits_directory,
              bool time_weights) {
  omni_common::WeightMap selected;
  for (const auto &[name, weight] :
       omni_common::LoadSafetensors(sovits_directory)) {
    if (name.starts_with(kEstimator) &&
        IsTimeWeight(name.substr(kEstimator.size())) == time_weights) {
      selected.emplace(name.substr(kEstimator.size()), weight);
    } else {
    }
  }
  return selected;
}

// One projection per block for query, key and value, and the input projection
// split by what its columns read, since only the noisy mel changes from step
// to step.
omni_common::WeightMap FuseProjections(omni_common::WeightMap weights,
                                       mx::Dtype dtype) {
  for (int block = 0; block < kBlockCount; ++block) {
    const std::string prefix = BlockPrefix(block) + "attn.to_";
    for (const std::string suffix : {".weight", ".bias"}) {
      std::vector<mx::array> projections;
      for (const std::string name : {"q", "k", "v"}) {
        projections.push_back(weights.at(prefix + name + suffix));
        weights.erase(prefix + name + suffix);
      }
      weights.emplace(prefix + "qkv" + suffix, mx::concatenate(projections, 0));
    }
  }
  const std::vector<mx::array> columns =
      mx::split(weights.at("input_embed.proj.weight"),
                mx::Shape{kMelChannels, 2 * kMelChannels}, 1);
  weights.erase("input_embed.proj.weight");
  weights.emplace("input_embed.mel.weight", mx::contiguous(columns[0]));
  weights.emplace("input_embed.prompt.weight", mx::contiguous(columns[1]));
  weights.emplace("input_embed.text.weight", mx::contiguous(columns[2]));
  weights.emplace("input_embed.text.bias", weights.at("input_embed.proj.bias"));
  weights.erase("input_embed.proj.bias");
  for (auto &[name, weight] : weights) {
    weight = mx::astype(weight, dtype);
  }
  return weights;
}

// Note (XXXXRT666): training stored the rotary frequencies in half precision,
// and the model expects the rounded values.
mx::array RotaryPeriods() {
  const mx::array exponents =
      mx::divide(mx::arange(0, kHeadChannels, 2, mx::float32),
                 mx::array(static_cast<float>(kHeadChannels)));
  const mx::array frequencies =
      mx::reciprocal(mx::power(mx::array(kFrequencyBase), exponents));
  return mx::reciprocal(
      mx::astype(mx::astype(frequencies, mx::float16), mx::float32));
}

mx::array MaskPadding(const mx::array &hidden_states,
                      const std::optional<mx::array> &mask) {
  return mask ? mx::multiply(hidden_states, *mask) : hidden_states;
}

// residual + gate * update as one kernel.
mx::array GatedAdd(const mx::array &residual, const mx::array &gate,
                   const mx::array &update) {
  static const auto compiled = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        return std::vector<mx::array>{
            mx::add(inputs[0], mx::multiply(inputs[1], inputs[2]))};
      },
      true);
  return compiled({residual, gate, update})[0];
}

// Entry index of array's first axis, without that axis.
mx::array Entry(const mx::array &array, int index) {
  return mx::take(array, index, 0);
}

mx::array FramesFrom(const mx::array &x, int first_frame) {
  return mx::slice(x, {0, first_frame, 0}, x.shape());
}

std::optional<mx::array> FramesFrom(const std::optional<mx::array> &mask,
                                    int first_frame) {
  return mask ? std::optional(FramesFrom(*mask, first_frame)) : std::nullopt;
}

// ConvNeXt-V2's global response norm; each channel's norm runs over the
// frames, in float32 since the sum of squares overflows half precision.
mx::array GlobalResponseNorm(const mx::array &hidden_states,
                             const mx::array &gamma, const mx::array &beta) {
  const mx::array frame_norms = mx::sqrt(
      mx::sum(mx::square(mx::astype(hidden_states, mx::float32)), 1, true));
  const mx::array relative_norms = mx::astype(
      mx::divide(frame_norms, mx::add(mx::mean(frame_norms, -1, true),
                                      mx::array(kNormEpsilon))),
      hidden_states.dtype());
  return mx::add(
      mx::multiply(hidden_states, mx::add(mx::multiply(gamma, relative_norms),
                                          Scalar(1.0f, hidden_states))),
      beta);
}

} // namespace

FlowModel::FlowModel(std::filesystem::path sovits_directory, mx::Dtype dtype,
                     int default_flow_steps, BlockCacheConfig block_cache)
    : sovits_directory_(std::move(sovits_directory)), dtype_(dtype),
      block_cache_(block_cache),
      checkpoint_(FuseProjections(MlxConvolutionLayout(
                                      LoadEstimator(sovits_directory_, false)),
                                  dtype),
                  nlohmann::json::object()),
      rotary_periods_(RotaryPeriods()),
      default_modulations_(ComputeModulations(default_flow_steps)) {
  mx::async_eval(rotary_periods_);
}

// Note (XXXXRT666): the weights that turn flow times into modulations are a
// third of the model and are only needed once per step count, so they are
// read from the checkpoint here and dropped again.
FlowModel::StepModulations FlowModel::ComputeModulations(int flow_steps) const {
  omni_common::WeightMap weights = LoadEstimator(sovits_directory_, true);
  // Each weight is freed as soon as it has been used.
  const auto linear = [&](const mx::array &x, const std::string &prefix) {
    const mx::array weight = weights.at(prefix + ".weight");
    weights.erase(prefix + ".weight");
    mx::array y =
        mx::addmm(weights.at(prefix + ".bias"), x, mx::transpose(weight));
    mx::eval(y);
    return y;
  };
  const mx::array times = mx::divide(mx::arange(0, flow_steps, 1, mx::float32),
                                     mx::array(static_cast<float>(flow_steps)));
  const mx::array frequencies = mx::exp(
      mx::multiply(mx::arange(0, kTimeFrequencyCount, 1, mx::float32),
                   mx::array(-std::log(kFrequencyBase) /
                             static_cast<float>(kTimeFrequencyCount - 1))));
  const mx::array angles = mx::multiply(
      mx::multiply(mx::expand_dims(times, 1), mx::array(kTimeScale)),
      frequencies);
  const mx::array time_embedding = omni_common::Silu(
      linear(omni_common::Silu(
                 linear(mx::concatenate({mx::sin(angles), mx::cos(angles)}, -1),
                        "time_embed.time_mlp.0")),
             "time_embed.time_mlp.2"));
  std::vector<mx::array> blocks;
  for (int block = 0; block < kBlockCount; ++block) {
    blocks.push_back(
        linear(time_embedding, BlockPrefix(block) + "attn_norm.linear"));
  }
  const mx::array one_on_scales = mx::array(
      {0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f}, {kBlockModulationCount, 1});
  const mx::array one_on_output_scale =
      mx::array({1.0f, 0.0f}, {kOutputModulationCount, 1});
  const StepModulations modulations{
      mx::astype(mx::add(mx::reshape(mx::stack(blocks, 1),
                                     {flow_steps, kBlockCount,
                                      kBlockModulationCount, kHiddenChannels}),
                         one_on_scales),
                 dtype_),
      mx::astype(mx::add(mx::reshape(linear(time_embedding, "norm_out.linear"),
                                     {flow_steps, kOutputModulationCount,
                                      kHiddenChannels}),
                         one_on_output_scale),
                 dtype_)};
  mx::eval({modulations.blocks, modulations.output});
  return modulations;
}

const FlowModel::StepModulations &FlowModel::Modulations(int flow_steps) const {
  if (default_modulations_.blocks.shape(0) == flow_steps) {
    return default_modulations_;
  } else if (other_modulations_.has_value() &&
             other_modulations_->blocks.shape(0) == flow_steps) {
    return *other_modulations_;
  } else {
    return other_modulations_.emplace(ComputeModulations(flow_steps));
  }
}

mx::array
FlowModel::EmbedText(const mx::array &conditioning,
                     const std::optional<mx::array> &frame_mask) const {
  const mx::array frequencies = mx::reciprocal(
      mx::power(mx::array(kFrequencyBase),
                mx::divide(mx::arange(0, kFlowTextChannels, 2, mx::float32),
                           mx::array(static_cast<float>(kFlowTextChannels)))));
  const mx::array angles = mx::multiply(
      mx::expand_dims(mx::arange(0, conditioning.shape(1), 1, mx::float32), 1),
      frequencies);
  mx::array hidden_states = mx::add(
      conditioning,
      mx::astype(mx::concatenate({mx::cos(angles), mx::sin(angles)}, -1),
                 dtype_));
  for (int block = 0; block < kTextBlockCount; ++block) {
    const std::string prefix =
        "text_embed.text_blocks." + std::to_string(block) + ".";
    hidden_states = MaskPadding(hidden_states, frame_mask);
    const mx::array mixed = checkpoint_.LayerNorm(
        checkpoint_.Conv1d(hidden_states, prefix + "dwconv", 1,
                           kTextKernelSize / 2, 1, kFlowTextChannels),
        prefix + "norm", kNormEpsilon);
    const mx::array expanded = MaskPadding(
        omni_common::Gelu(checkpoint_.Linear(mixed, prefix + "pwconv1")),
        frame_mask);
    hidden_states =
        mx::add(hidden_states,
                checkpoint_.Linear(
                    GlobalResponseNorm(expanded,
                                       checkpoint_.Weight(prefix + "grn.gamma"),
                                       checkpoint_.Weight(prefix + "grn.beta")),
                    prefix + "pwconv2"));
  }
  return hidden_states;
}

mx::array
FlowModel::EmbedPositions(const mx::array &hidden_states,
                          const std::optional<mx::array> &frame_mask) const {
  mx::array positions = hidden_states;
  for (const char *convolution : {"input_embed.conv_pos_embed.conv1d.0",
                                  "input_embed.conv_pos_embed.conv1d.2"}) {
    positions = omni_common::Mish(
        checkpoint_.Conv1d(MaskPadding(positions, frame_mask), convolution, 1,
                           kPositionKernelSize / 2, 1, kPositionGroups));
  }
  return mx::add(hidden_states, positions);
}

mx::array FlowModel::Block(const mx::array &hidden_states,
                           const mx::array &modulation, int block,
                           const std::optional<mx::array> &key_mask,
                           int first_frame, PromptStates &prompt_states) const {
  const std::string prefix = BlockPrefix(block);
  const int rows = hidden_states.shape(0), frames = hidden_states.shape(1);
  const bool has_prompt_states =
      block < static_cast<int>(prompt_states.keys.size());
  const auto normalize = [&](const mx::array &x, int shift, int scale) {
    return mx::fast::layer_norm(x, Entry(modulation, scale),
                                Entry(modulation, shift), kNormEpsilon);
  };
  const mx::array projected =
      mx::reshape(checkpoint_.Linear(normalize(hidden_states, 0, 1),
                                     prefix + "attn.to_qkv"),
                  {rows, frames, 3, kHeadCount * kHeadChannels});
  // Note (XXXXRT666): the model rotates queries and keys before it splits
  // them into heads, so only the first head's channels carry positions.
  const mx::Shape rotated_shape{rows, frames, 2, kHeadChannels};
  const mx::array rotated = mx::fast::rope(
      mx::transpose(mx::slice(projected, {0, 0, 0, 0}, rotated_shape),
                    {0, 2, 1, 3}),
      kHeadChannels, true, std::nullopt, 1.0f,
      has_prompt_states ? prompt_states.frames : 0, rotary_periods_);
  const mx::array heads = mx::transpose(
      mx::reshape(mx::slice_update(projected,
                                   mx::transpose(rotated, {0, 2, 1, 3}),
                                   {0, 0, 0, 0}, rotated_shape),
                  {rows, frames, 3, kHeadCount, kHeadChannels}),
      {2, 0, 3, 1, 4});
  mx::array keys = Entry(heads, 1), values = Entry(heads, 2);
  if (has_prompt_states) {
    keys = mx::concatenate({prompt_states.keys[block], keys}, 2);
    values = mx::concatenate({prompt_states.values[block], values}, 2);
  } else {
    const auto prompt = [&](const mx::array &x) {
      return mx::contiguous(
          mx::slice(x, {0, 0, 0, 0},
                    {rows, kHeadCount, prompt_states.frames, kHeadChannels}));
    };
    prompt_states.keys.push_back(prompt(keys));
    prompt_states.values.push_back(prompt(values));
    // Copied before the block attends, so its whole keys and values are freed
    // once it has run.
    values = mx::depends(
        {values}, {prompt_states.keys.back(), prompt_states.values.back()})[0];
  }
  const mx::array attended = mx::fast::scaled_dot_product_attention(
      mx::slice(Entry(heads, 0), {0, 0, first_frame, 0},
                {rows, kHeadCount, frames, kHeadChannels}),
      keys, values, 1.0f / std::sqrt(static_cast<float>(kHeadChannels)),
      /*window_size=*/-1, "", key_mask);
  const mx::array residual =
      GatedAdd(FramesFrom(hidden_states, first_frame), Entry(modulation, 2),
               checkpoint_.Linear(
                   mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                               {rows, frames - first_frame, kHiddenChannels}),
                   prefix + "attn.to_out.0"));
  return GatedAdd(
      residual, Entry(modulation, 5),
      checkpoint_.Linear(omni_common::TanhGelu(checkpoint_.Linear(
                             normalize(residual, 3, 4), prefix + "ff.ff.0.0")),
                         prefix + "ff.ff.2"));
}

mx::array FlowModel::RunBlocks(mx::array hidden_states,
                               const mx::array &modulations, int first_block,
                               const std::optional<mx::array> &key_mask,
                               int first_frame,
                               PromptStates &prompt_states) const {
  for (int block = first_block; block < kBlockCount; ++block) {
    hidden_states =
        Block(hidden_states, Entry(modulations, block), block, key_mask,
              block + 1 < kBlockCount ? 0 : first_frame, prompt_states);
  }
  return hidden_states;
}

mx::array FlowModel::RunCachedBlocks(
    const mx::array &hidden_states, const mx::array &modulations,
    const Masks &masks, int first_frame, PromptStates &prompt_states,
    std::map<int, RowResiduals> &residuals_by_row) const {
  const int front_count = block_cache_.front_block_count;
  mx::array front = hidden_states;
  for (int block = 0; block < front_count; ++block) {
    front = Block(front, Entry(modulations, block), block, masks.keys, 0,
                  prompt_states);
  }

  const int rows = hidden_states.shape(0);
  // The frames to generate, every kCacheFrameStride-th of them.
  const auto sampled = [](const mx::array &x, int start) {
    return mx::astype(
        mx::slice(x, {0, start, 0}, x.shape(), {1, kCacheFrameStride, 1}),
        mx::float32);
  };
  mx::array front_residual = mx::subtract(sampled(front, first_frame),
                                          sampled(hidden_states, first_frame));
  if (masks.frames) {
    front_residual = mx::multiply(front_residual,
                                  sampled(*masks.frames, prompt_states.frames));
  } else {
  }
  std::vector<int> full_rows(rows);
  std::iota(full_rows.begin(), full_rows.end(), 0);
  if (!residuals_by_row.empty()) {
    std::vector<mx::array> previous_rows;
    for (const auto &[row, residuals] : residuals_by_row) {
      previous_rows.push_back(residuals.front);
    }
    const mx::array previous = mx::concatenate(previous_rows, 0);
    const auto magnitudes = [](const mx::array &x) {
      return mx::sum(mx::abs(x), std::vector<int>{1, 2});
    };
    mx::array changes =
        mx::divide(magnitudes(mx::subtract(front_residual, previous)),
                   mx::add(magnitudes(previous), mx::array(kNormEpsilon)));
    mx::eval(changes);
    std::erase_if(full_rows, [&](int row) {
      return changes.data<float>()[row] < block_cache_.threshold;
    });
  } else {
  }

  const std::vector<mx::array> front_rows =
      mx::split(FramesFrom(front, first_frame), rows, 0);
  std::map<int, mx::array> full_outputs;
  if (!full_rows.empty()) {
    const int full_count = static_cast<int>(full_rows.size());
    const mx::array indices =
        mx::array(full_rows.data(), {full_count}, mx::int32);
    const auto select = [&](const mx::array &x) {
      return full_count == rows ? x : mx::take(x, indices, 0);
    };
    // Every row runs in full at the first step, which fills prompt_states.
    PromptStates selected_states = prompt_states;
    for (auto *states : {&selected_states.keys, &selected_states.values}) {
      for (size_t block = front_count; block < states->size(); ++block) {
        (*states)[block] = select((*states)[block]);
      }
    }
    const std::vector<mx::array> outputs =
        mx::split(RunBlocks(select(front), modulations, front_count,
                            masks.keys ? std::optional(select(*masks.keys))
                                       : std::nullopt,
                            first_frame, selected_states),
                  full_count, 0);
    if (full_count == rows) {
      prompt_states = std::move(selected_states);
    } else {
    }
    const std::vector<mx::array> residual_rows =
        mx::split(front_residual, rows, 0);
    for (int i = 0; i < full_count; ++i) {
      const int row = full_rows[i];
      full_outputs.emplace(row, outputs[i]);
      residuals_by_row.insert_or_assign(
          row, RowResiduals{residual_rows[row],
                            mx::subtract(outputs[i], front_rows[row])});
    }
  } else {
  }
  std::vector<mx::array> outputs;
  for (int row = 0; row < rows; ++row) {
    const auto full_output = full_outputs.find(row);
    outputs.push_back(
        full_output != full_outputs.end()
            ? full_output->second
            : mx::add(front_rows[row], residuals_by_row.at(row).later));
  }
  return mx::concatenate(outputs, 0);
}

mx::array FlowModel::Sample(const mx::array &conditioning,
                            const mx::array &prompt_mel, const mx::array &noise,
                            const std::vector<int> &lengths, int flow_steps,
                            float guidance_rate,
                            const std::function<void()> &check) const {
  const int rows = noise.shape(0), frames = noise.shape(1);
  const int prompt_frames = prompt_mel.shape(1);
  const int total_frames = prompt_frames + frames;
  const bool is_guided = guidance_rate > kMinGuidanceRate;
  const StepModulations &modulations = Modulations(flow_steps);

  std::vector<int> total_lengths = lengths;
  for (int &length : total_lengths) {
    length += prompt_frames;
  }
  Masks masks{FrameMask(total_lengths, total_frames, dtype_), std::nullopt};
  const mx::array projected_text = checkpoint_.Linear(
      EmbedText(mx::astype(conditioning, dtype_), masks.frames),
      "input_embed.text");
  const mx::array projected_prompt = mx::pad(
      checkpoint_.Linear(mx::astype(prompt_mel, dtype_), "input_embed.prompt"),
      {{0, 0}, {0, frames}, {0, 0}});
  mx::array condition = mx::add(projected_text, projected_prompt);
  // Note (XXXXRT666): the unguided prediction drops the prompt mel but keeps
  // the content, so both halves share the text embedding.
  if (is_guided) {
    condition = mx::concatenate({condition, projected_text}, 0);
    if (masks.frames) {
      masks.frames = mx::concatenate({*masks.frames, *masks.frames}, 0);
    } else {
    }
  } else {
  }
  if (masks.frames) {
    masks.keys = mx::reshape(mx::astype(*masks.frames, mx::bool_),
                             {-1, 1, 1, total_frames});
  } else {
  }
  const mx::array condition_by_half =
      mx::reshape(condition, {-1, rows, total_frames, kHiddenChannels});

  const bool uses_block_cache =
      block_cache_.front_block_count > 0 && flow_steps >= kMinCachedFlowSteps;
  std::map<int, RowResiduals> residuals_by_row;
  // Note (XXXXRT666): the prompt's inputs are the same at every step. Its
  // states still change a little with the flow time and the frames to generate,
  // but only the first step computes them, which is an approximation. With a
  // reference of 5 seconds or more the prompt is about half of the frames or
  // more.
  PromptStates prompt_states{.frames = prompt_frames};
  const mx::array step_size = mx::array(1.0f / static_cast<float>(flow_steps));
  mx::array mel = mx::astype(noise, mx::float32);
  for (int step = 0; step < flow_steps; ++step) {
    check();
    // The later steps' position embedding still reads the prompt's last frames.
    const int first_frame =
        step == 0 ? 0 : std::max(0, prompt_frames - kPositionReach);
    const int context_frames = prompt_frames - first_frame;
    const mx::array projected_mel =
        mx::pad(checkpoint_.Linear(mx::astype(mel, dtype_), "input_embed.mel"),
                {{0, 0}, {context_frames, 0}, {0, 0}});
    mx::array embedded = EmbedPositions(
        mx::reshape(mx::add(mx::slice(condition_by_half, {0, 0, first_frame, 0},
                                      condition_by_half.shape()),
                            projected_mel),
                    {-1, total_frames - first_frame, kHiddenChannels}),
        FramesFrom(masks.frames, first_frame));
    if (step > 0) {
      embedded = FramesFrom(embedded, context_frames);
    } else {
    }
    const int output_frame = step == 0 ? prompt_frames : 0;
    const mx::array block_modulations = Entry(modulations.blocks, step);
    const mx::array hidden_states =
        uses_block_cache
            ? RunCachedBlocks(embedded, block_modulations, masks, output_frame,
                              prompt_states, residuals_by_row)
            : RunBlocks(embedded, block_modulations, 0, masks.keys,
                        output_frame, prompt_states);
    const mx::array output_modulation = Entry(modulations.output, step);
    mx::array velocity = mx::astype(
        checkpoint_.Linear(
            mx::fast::layer_norm(hidden_states, Entry(output_modulation, 0),
                                 Entry(output_modulation, 1), kNormEpsilon),
            "proj_out"),
        mx::float32);
    if (is_guided) {
      const std::vector<mx::array> halves = mx::split(velocity, 2, 0);
      velocity =
          mx::add(halves[0], mx::multiply(mx::subtract(halves[0], halves[1]),
                                          mx::array(guidance_rate)));
    } else {
    }
    mel = mx::add(mel, mx::multiply(velocity, step_size));
    mx::async_eval(mel);
  }
  return MaskPadding(mel, FrameMask(lengths, frames, mx::float32));
}

} // namespace gpt_sovits
