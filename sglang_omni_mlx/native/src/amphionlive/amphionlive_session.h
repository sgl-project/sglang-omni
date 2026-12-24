// SPDX-License-Identifier: Apache-2.0
// AmphionLive-1.0 80 ms full-duplex session engine: orchestrates Stage 0
// Perception, DuplexHeads fusion & yield readout, Thinker backbone (Qwen3.5
// hybrid 9B or Qwen3 dense 1.7B/4B), burst transitions, tool calling, and
// barge-in replay.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_heads.h"
#include "amphionlive/amphionlive_perception.h"
#include "amphionlive/amphionlive_thinker.h"
#include "common/gpu_clock.h"
#include "common/tokenizer.h"
#include "mlx/mlx.h"

namespace amphionlive {

struct ParsedToolCall {
  std::string name;
  std::map<std::string, std::string> arguments;
};

struct FrameTiming {
  double vad_ms = 0.0;
  double mel_ms = 0.0;
  double encoder_ms = 0.0;
  double fusion_ms = 0.0;
  double backbone_ms = 0.0;
  double yield_ms = 0.0;
  double burst_ms = 0.0;
  double total_ms = 0.0;
};

struct FrameResult {
  int frame_index = -1;
  bool has_frame = false;
  bool idle_paused = false;

  std::optional<int> reply_id;
  bool reply_started = false;
  std::string reply_text_delta;
  std::string reply_text;
  bool reply_finished = false;
  std::string reply_done_reason;

  bool previous_reply_finished = false;
  std::string previous_reply_text;
  std::string previous_reply_done_reason;

  bool yield_fired = false;
  float yield_prob = 0.0f;
  int sampled_token_id = -1;
  std::vector<ParsedToolCall> tool_calls;
  std::string tool_call_error;

  FrameTiming timing;
};

// Shared immutable model bundle across sessions.
class AmphionLiveEngine {
public:
  AmphionLiveEngine(const AmphionLiveConfig &config,
                    const RuntimeOptions &options);

  const AmphionLiveConfig &config() const { return config_; }
  const RuntimeOptions &options() const { return options_; }
  const PerceptionEngine &perception() const { return perception_; }
  const DuplexHeads &heads() const { return heads_; }
  const ThinkerModel &thinker() const { return thinker_; }
  const omni_common::Tokenizer &tokenizer() const { return tokenizer_; }
  const std::vector<int> &header_ids() const { return header_ids_; }
  const std::vector<int> &header_tail() const { return header_tail_; }
  const std::vector<int> &tool_delegate_prefix_ids() const {
    return tool_delegate_prefix_ids_;
  }
  const std::vector<int> &tool_close_suffix_ids() const {
    return tool_close_suffix_ids_;
  }
  bool decision_with_word() const { return config_.header_frames == 0; }
  bool suppress_memory_calls() const {
    return config_.prompt_profile == "training";
  }

  // Render exact Qwen3 / Qwen3.5 system prompt token IDs.
  std::vector<int> BuildSystemTokenIds(const std::string &mode,
                                       const std::string &language,
                                       const std::string &instructions) const;
  std::vector<int> BuildMessageTokenIds(const std::string &role,
                                        const std::string &text) const;

  void TouchGpuClock() const;
  // Pre-compile all Metal shader variants (1-token step, start_pad_bias
  // scatter, multi-token header burst, and open-frame yield readout) so live
  // sessions see zero mid-conversation Metal JIT spikes!
  void WarmupShaders() const;

private:
  AmphionLiveConfig config_;
  RuntimeOptions options_;
  omni_common::Tokenizer tokenizer_;
  PerceptionEngine perception_;
  ThinkerModel thinker_;
  DuplexHeads heads_;
  std::vector<int> header_ids_;
  std::vector<int> header_tail_;
  std::vector<int> tool_delegate_prefix_ids_;
  std::vector<int> tool_close_suffix_ids_;
  std::unique_ptr<omni_common::GpuClockHold> gpu_clock_hold_;
};

// Per-session mutable 80 ms full-duplex state machine.
class AmphionLiveSession {
public:
  explicit AmphionLiveSession(const AmphionLiveEngine &engine);

  // Initialize system prompt prefix and prefill Thinker KV/GDN caches.
  // Returns system prefill duration in ms.
  double
  Start(const std::string &mode = "", const std::string &language = "",
        const std::string &instructions = "",
        const std::optional<DecodePreset> &preset_override = std::nullopt);

  // Process one 80 ms (1280 samples @ 16 kHz) audio block.
  FrameResult StepBlock(const float *samples, int sample_count,
                        bool eos = false);

  // Early-trigger streaming perception API (for 10-20 ms sub-block delivery):
  // Call FeedAudioSubBlock() as small PCM chunks arrive (triggers Nemotron 60ms
  // early during idle GPU slack), then call StepBufferedBlock() at the 80 ms
  // boundary with the accumulated 1280-sample block for VAD & Thinker!
  bool WillSubBlockTriggerEncoder(int sample_count) const;
  void FeedAudioSubBlock(const float *samples, int sample_count);
  FrameResult StepBufferedBlock(const float *block_samples,
                                int block_sample_count, bool eos = false);

  // Process an empty EOS flush (drains any final buffered encoder frame).
  FrameResult FinishEos();

  // Queue a text or tool response message to be injected on the next frame.
  bool InsertMessage(const std::string &role, const std::string &text);

  // Feedback from Talker playback status so yield-gating knows whether audio
  // is still playing after Thinker finished generating text.
  void UpdateTalkerSpeaking(bool speaking,
                            std::optional<int> reply_id = std::nullopt);

  int position_count() const { return position_count_; }
  int frame_index() const { return frame_index_; }

private:
  struct ActiveReply {
    int reply_id = 0;
    int start_frame = 0;
    std::vector<int> token_ids;
    bool text_finished = false;
    size_t sent_bytes = 0;
    bool speech_pending = true;
  };

  struct RecentUserFrame {
    int frame_index = 0;
    mlx::core::array user_embedding; // [1, 1, H]
    bool was_closed = true;
  };

  struct SpecNextFrame {
    int expected_frame_index = -1;
    mlx::core::array user_embedding; // [1, 1, H]
    mlx::core::array hidden;         // [1, H]
    std::vector<ThinkerLayerCache> caches_after;
    BandedWindowCache fusion_cache_after;
  };

  FrameResult StepFrameCore(const PerceptionOutput &perc, bool eos,
                            std::chrono::steady_clock::time_point t_total);
  bool IsReplySpeaking() const;
  bool IsSpeechAt(int block_index, bool over_reply) const;
  bool IsBiasOpen(int frame_idx);
  bool IsHeaderSpecWindow(int frame_idx) const;
  int UserSpeechRun(int frame_idx, int min_frames) const;
  std::vector<mlx::core::array> CollectBargeFrames(int frame_idx) const;
  bool AdvanceYieldDecision(float yield_prob, bool speaking, bool consumed,
                            int user_run);
  void AppendFusionHistory(const mlx::core::array &projected);
  std::pair<std::string, std::string>
  AdvanceReplyText(ActiveReply &reply) const;
  ActiveReply &OpenNewReply(FrameResult &res);
  void FinalizeFrameTransition(FrameResult &res, int final_token_id);
  void EmitFirstDecisionToken(FrameResult &res, int first_tok);
  void RunHeaderAndDecisionBurst(FrameResult &res);
  bool TrySpeculativeToolDraft(const std::vector<int> &draft,
                               std::vector<int> &tool_tokens, int &next_in);
  void RunToolBurst(FrameResult &res, int opening_token_id);

  const AmphionLiveEngine &engine_;
  DecodePreset preset_;
  PerceptionSessionState perception_state_;
  std::vector<ThinkerLayerCache> caches_;

  int position_count_ = 0;
  int frame_index_ = 0;
  int previous_token_id_ = 0;
  bool yield_consumed_ = false;
  bool is_open_ = false;
  bool in_header_ = false;
  int reply_counter_ = 0;
  std::optional<ActiveReply> active_reply_;

  std::optional<mlx::core::array> fusion_history_;      // [1, <=36, F]
  std::optional<mlx::core::array> yield_audio_history_; // [1, <=36, D_y]
  BandedWindowCache fusion_kv_cache_;
  BandedWindowCache yield_kv_cache_;

  std::vector<std::vector<int>> pending_inserts_;
  std::vector<bool> block_listening_;
  std::vector<bool> block_talking_over_;
  std::optional<int> last_voice_frame_;
  bool answered_ = true;

  std::vector<float> recent_yield_probs_;
  bool yield_pending_ = false;
  std::optional<std::pair<int, int>> last_confirmed_speech_;

  std::deque<RecentUserFrame> recent_users_;
  std::vector<mlx::core::array> pending_barge_frames_;
  std::vector<mlx::core::array> pending_replay_users_;

  bool is_idle_paused_ = false;
  int quiet_frames_since_reply_ = 0;
  bool talker_speaking_ = false;
  std::set<int> yielded_reply_ids_;
  std::optional<SpecNextFrame> spec_next_;
};

// Render the Qwen3 / Qwen3.5 system prompt blocks (tool contract +
// mode/language base prompt + optional session instructions) before
// tokenization.
std::string RenderSystemPromptText(const AmphionLiveConfig &config,
                                   const std::string &mode,
                                   const std::string &language,
                                   const std::string &instructions);

// Parse AmphionLive XML-style tool call:
// <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
std::optional<ParsedToolCall>
ParseToolCallXml(const std::string &raw, std::string *error_out = nullptr);

} // namespace amphionlive
