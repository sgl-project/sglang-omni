// SPDX-License-Identifier: Apache-2.0
// SoVITS V5's flow model: a diffusion transformer that predicts the velocity
// from noise to mel frames, and the Euler sampler around it.
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/layers.h"
#include "common/reference_cache.h"
#include "mlx/mlx.h"

namespace gpt_sovits {

// The width of the content features that condition the flow model.
inline constexpr int kFlowTextChannels = 512;

// Skips the later transformer blocks at a step where the front blocks did
// nearly what they did at the row's last full step, and adds that step's
// later residual instead.
struct BlockCacheConfig {
  // Blocks that run at every step; 0 runs every block at every step.
  int front_block_count = 0;
  // The relative L1 change of the front blocks' residual that still counts as
  // nearly the same.
  float threshold = 0.0f;
};

class FlowModel {
public:
  // The weights under cfm.estimator of the SoVITS directory, in dtype.
  // Sampling with another step count than default_flow_steps reads the
  // directory again.
  FlowModel(std::filesystem::path sovits_directory, mlx::core::Dtype dtype,
            int default_flow_steps, BlockCacheConfig block_cache);

  // Integrates noise [rows, frames, 100] to mels of the same shape in the
  // model's [-1, 1] range, float32 and zero past each row's length in
  // lengths. They continue prompt_mel [rows, prompt frames, 100];
  // conditioning [rows, prompt frames + frames, 512] covers both. A guidance
  // rate above zero adds an unprompted prediction to every step. check runs
  // before each step and may throw.
  mlx::core::array Sample(const mlx::core::array &conditioning,
                          const mlx::core::array &prompt_mel,
                          const mlx::core::array &noise,
                          const std::vector<int> &lengths, int flow_steps,
                          float guidance_rate,
                          const std::function<void()> &check) const;

private:
  // Adaptive layer norm vectors of every step of a schedule: shift, scale and
  // gate of attention and of the feed-forward [steps, blocks, 6, width], and
  // the output norm's scale and shift [steps, 2, width]. Scales are complete
  // norm weights, with one added.
  struct StepModulations {
    mlx::core::array blocks;
    mlx::core::array output;
  };
  // The rows' masks, absent when no row is padded: frames [rows, frames, 1]
  // in the model's dtype and attention keys [rows, 1, 1, frames].
  struct Masks {
    std::optional<mlx::core::array> frames;
    std::optional<mlx::core::array> keys;
  };
  // The prompt's keys and values by block, [rows, heads, frames, channels],
  // from the first step. The later steps attend to them and run the frames to
  // generate alone.
  struct PromptStates {
    int frames = 0;
    std::vector<mlx::core::array> keys;
    std::vector<mlx::core::array> values;
  };
  // What the front blocks, on sampled frames, and the later blocks added to a
  // row's frames to generate at its last full step.
  struct RowResiduals {
    mlx::core::array front;
    mlx::core::array later;
  };

  StepModulations ComputeModulations(int flow_steps) const;
  // The table of flow_steps, computed when no kept table has that many steps.
  StepModulations Modulations(int flow_steps) const;
  mlx::core::array
  EmbedText(const mlx::core::array &conditioning,
            const std::optional<mlx::core::array> &frame_mask) const;
  mlx::core::array
  EmbedPositions(const mlx::core::array &hidden_states,
                 const std::optional<mlx::core::array> &frame_mask) const;
  // One block at one step's modulation [6, width]; the output starts at
  // first_frame. hidden_states lack the prompt's frames if prompt_states has
  // them for this block, which adds them otherwise.
  mlx::core::array Block(const mlx::core::array &hidden_states,
                         const mlx::core::array &modulation, int block,
                         const std::optional<mlx::core::array> &key_mask,
                         int first_frame, PromptStates &prompt_states) const;
  // The blocks from first_block on at one step's modulations [blocks, 6,
  // width]. Only the last block can leave out the frames before first_frame,
  // which the others attend to.
  mlx::core::array
  RunBlocks(mlx::core::array hidden_states, const mlx::core::array &modulations,
            int first_block, const std::optional<mlx::core::array> &key_mask,
            int first_frame, PromptStates &prompt_states) const;
  // Every block through the block cache, with RunBlocks's output.
  mlx::core::array
  RunCachedBlocks(const mlx::core::array &hidden_states,
                  const mlx::core::array &modulations, const Masks &masks,
                  int first_frame, PromptStates &prompt_states,
                  std::map<int, RowResiduals> &residuals_by_row) const;

  std::filesystem::path sovits_directory_;
  mlx::core::Dtype dtype_;
  BlockCacheConfig block_cache_;
  omni_common::Checkpoint checkpoint_;
  // fast::rope takes each pair's period, the reciprocal of its frequency.
  mlx::core::array rotary_periods_;
  StepModulations default_modulations_;
  // Tables of the latest other step counts, 35 MB at 128 float16 steps.
  // Note (XXXXRT666): requests run one at a time, so it needs no lock.
  static constexpr size_t kKeptStepCounts = 4;
  mutable omni_common::ReferenceCache<StepModulations> other_modulations_{
      kKeptStepCounts};
};

} // namespace gpt_sovits
