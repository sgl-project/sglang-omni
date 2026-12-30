// SPDX-License-Identifier: Apache-2.0
// AmphionLive's Thinker: a Qwen3.5 hybrid backbone (9B, Gated DeltaNet layers
// with periodic full attention) or a dense Qwen3 one (1.7B, 4B), over
// embeddings the duplex heads have fused.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "common/gated_delta.h"
#include "common/kv_cache.h"
#include "common/layers.h"
#include "mlx/mlx.h"

namespace amphionlive {

// One layer's state: a gated delta layer's, or an attention layer's keys and
// values.
struct ThinkerLayerCache {
  std::optional<omni_common::GatedDeltaState> gated_delta;
  omni_common::KVCache attention;
};

// The normed hidden states [1, hidden] of a call's first and last positions,
// and what RollbackToFirst needs to drop every position after the first.
struct ThinkerSpeculation {
  mlx::core::array first_hidden;
  mlx::core::array last_hidden;
  std::vector<std::optional<omni_common::GatedDeltaState>> first_states;
  int length = 0;
};

class ThinkerModel {
public:
  explicit ThinkerModel(const AmphionLiveConfig &config);

  std::vector<ThinkerLayerCache> NewCaches() const;
  // Token ids to embeddings [1, length, hidden].
  mlx::core::array EmbedTokenIds(const std::vector<int> &ids) const;

  // Runs embeddings [1, length, hidden] through the backbone, advancing
  // caches, to the last position's normed hidden state [1, hidden].
  mlx::core::array ForwardLast(const mlx::core::array &embeddings,
                               std::vector<ThinkerLayerCache> &caches) const;
  // As ForwardLast for two or more positions, keeping the first position's
  // state so that the later ones can be dropped if the guess behind them was
  // wrong.
  ThinkerSpeculation
  ForwardSpeculative(const mlx::core::array &embeddings,
                     std::vector<ThinkerLayerCache> &caches) const;
  void RollbackToFirst(const ThinkerSpeculation &speculation,
                       std::vector<ThinkerLayerCache> &caches) const;

  // The most likely token id (a scalar) after hidden [1, hidden], with
  // biased_token's logit raised by bias; no token is biased when it is
  // negative.
  mlx::core::array NextToken(const mlx::core::array &hidden,
                             int biased_token = -1, float bias = 0.0f) const;
  // The float32 logits [3] of the tokens a closed slot can act on: pad, reply
  // start and tool call start. Reads three rows of the output projection.
  mlx::core::array ControlLogits(const mlx::core::array &hidden) const;

  mlx::core::Dtype dtype() const { return dtype_; }

private:
  mlx::core::array RmsNorm(const mlx::core::array &x,
                           const std::string &prefix) const;
  // x through module.fused split at widths, or through module's parts when
  // the checkpoint quantizes them differently.
  std::vector<mlx::core::array> Project(const mlx::core::array &x,
                                        const std::string &module,
                                        const std::string &fused,
                                        const std::vector<std::string> &parts,
                                        const std::vector<int> &widths) const;
  omni_common::GatedDeltaOutput
  GatedDeltaLayer(const mlx::core::array &x, const std::string &prefix,
                  const omni_common::GatedDeltaState &state,
                  bool keep_first_state) const;
  mlx::core::array AttentionLayer(const mlx::core::array &x,
                                  const std::string &prefix,
                                  omni_common::KVCache &cache) const;
  mlx::core::array MlpLayer(const mlx::core::array &x,
                            const std::string &prefix) const;
  // Every layer over embeddings; with first_states, keeps each gated delta
  // layer's state after the first position.
  mlx::core::array
  RunLayers(const mlx::core::array &embeddings,
            std::vector<ThinkerLayerCache> &caches,
            std::vector<std::optional<omni_common::GatedDeltaState>>
                *first_states) const;

  BackboneConfig backbone_;
  omni_common::GatedDeltaConfig gated_delta_;
  omni_common::Checkpoint checkpoint_;
  // The layer that projects to the vocabulary.
  std::string output_layer_;
  // output_layer_'s rows for ControlLogits.
  omni_common::Checkpoint control_rows_;
  mlx::core::Dtype dtype_;
  int rotary_dims_;
};

} // namespace amphionlive
