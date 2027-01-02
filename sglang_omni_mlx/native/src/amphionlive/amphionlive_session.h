// SPDX-License-Identifier: Apache-2.0
// AmphionLive's full-duplex session: every 80 ms it hears one block of the
// user's audio, runs the Thinker one slot and decides whether to stay silent,
// start or continue a reply, call a tool, or yield to the user.
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_heads.h"
#include "amphionlive/amphionlive_perception.h"
#include "amphionlive/amphionlive_thinker.h"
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
  bool context_exhausted = false;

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
  // The tokens that open a reply: <|im_start|> and what follows it.
  const std::vector<int> &header_ids() const { return header_ids_; }
  bool suppress_memory_calls() const {
    return config_.prompt_profile == "training";
  }

  std::vector<int> BuildSystemTokenIds(const std::string &mode,
                                       const std::string &language,
                                       const std::string &instructions) const;
  std::vector<int> BuildMessageTokenIds(const std::string &role,
                                        const std::string &text) const;

  // Runs every kind of step once, so that no session waits for Metal to
  // compile its kernels.
  void Warmup() const;

private:
  AmphionLiveConfig config_;
  RuntimeOptions options_;
  omni_common::Tokenizer tokenizer_;
  PerceptionEngine perception_;
  ThinkerModel thinker_;
  DuplexHeads heads_;
  std::vector<int> header_ids_;
};

// One conversation. Everything but UpdateTalkerSpeaking runs on the thread
// that owns the models.
class AmphionLiveSession {
public:
  // yield_gpu, if any, is called between the tokens of a tool call, which can
  // run for much longer than one block.
  explicit AmphionLiveSession(const AmphionLiveEngine &engine,
                              std::function<void()> yield_gpu = nullptr);

  // Prefills the system prompt for a new conversation and returns the
  // milliseconds it took. Empty arguments mean the server's defaults.
  double Start(const std::string &mode = "", const std::string &language = "",
               const std::string &instructions = "");

  // Hears part of the current block early, so the encoder can start before
  // the block is complete; StartsEncoder tells whether it would.
  bool StartsEncoder(int sample_count) const;
  void FeedAudio(const float *samples, int sample_count);

  // Runs one block of kFrameSamples samples, the first fed_count of which
  // FeedAudio has heard.
  FrameResult StepBlock(const float *block, int fed_count, bool eos = false);

  // Runs what is left once the audio has ended.
  FrameResult FinishEos();

  // Queues a "user" or "tool" message for the next block; false when the
  // context has no room for it.
  bool InsertMessage(const std::string &role, const std::string &text);

  // Ends the current reply as if it had yielded to the user, without hearing
  // the user's frames again. Does nothing when no reply is under way.
  void CancelReply();

  // Whether reply_id's speech is being generated, which outlasts its text.
  void UpdateTalkerSpeaking(bool speaking, int reply_id);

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

  struct BlockSpeech {
    bool listening = false;
    bool talking_over = false;
  };

  // The next block's slot, run ahead of time on the encoder frame that came
  // with this one, and the caches after it.
  struct LookaheadSlot {
    int frame_index = -1;
    mlx::core::array user_embedding; // [1, 1, H]
    mlx::core::array hidden;         // [1, H]
    std::vector<ThinkerLayerCache> caches;
    BandedWindowCache fusion_cache;
  };

  FrameResult StepFrame(const PerceptionOutput &heard, bool eos,
                        std::chrono::steady_clock::time_point start);
  // The slot of a block with no reply under way and nothing queued.
  void StepQuietSlot(FrameResult &res, const mlx::core::array &encoder_frame);
  // Any other slot, after the queued replay frames and messages.
  void StepActiveSlot(FrameResult &res, const mlx::core::array &encoder_frame);
  // Continues the reply with token, or starts what token opens.
  void ActOnToken(FrameResult &res, int token);

  mlx::core::array UserEmbedding(const mlx::core::array &encoder_frame) const;
  // Fuses user embeddings [1, T, H] into closed slots.
  mlx::core::array FuseClosedSlots(const mlx::core::array &users);
  mlx::core::array YieldProbability(const mlx::core::array &hidden,
                                    const mlx::core::array &encoder_frame,
                                    bool is_text_slot);
  int QuietSlotToken(const mlx::core::array &control_logits,
                     const mlx::core::array &hidden, float pad_bias) const;
  void RememberUser(int frame_index, const mlx::core::array &user_embedding,
                    bool was_closed);

  bool IsTalkerSpeakingFor(int reply_id) const;
  void ClearTalkerSpeaking();
  bool IsReplySpeaking() const;
  bool IsSpeechAt(int block_index, bool over_reply) const;
  bool IsBiasOpen(int frame_index);
  bool ExpectsReply(int frame_index) const;
  int UserSpeechRun(int frame_index, int min_frames) const;
  std::vector<mlx::core::array> CollectBargeFrames(int frame_index) const;
  void ClearYieldDecision();
  bool AdvanceYieldDecision(float yield_probability, int user_run);

  std::string ReplyText() const;
  void AppendReplyToken(FrameResult &res, int token);
  ActiveReply &OpenReply(FrameResult &res);
  void EndReply(FrameResult &res, const char *reason);
  // Forgets a reply whose text and speech have both ended.
  void DropFinishedReply();

  void FinishSlot(int final_token);
  void StartReplyHeader(FrameResult &res);
  int FirstReplyToken(const mlx::core::array &hidden) const;
  void ActOnFirstReplyToken(FrameResult &res, int token);
  void RunToolCall(FrameResult &res);
  // One open slot's hidden state [1, H] for a token of the Thinker's own.
  mlx::core::array StepOpenToken(int token);

  const AmphionLiveEngine &engine_;
  std::function<void()> yield_gpu_;
  DecodePreset preset_;
  PerceptionSessionState perception_state_;
  // Spent by FeedAudio on the block that has not been stepped yet.
  double fed_mel_ms_ = 0.0;
  double fed_encoder_ms_ = 0.0;

  std::vector<ThinkerLayerCache> caches_;
  BandedWindowCache fusion_cache_;
  BandedWindowCache yield_cache_;
  std::optional<LookaheadSlot> lookahead_;

  int position_count_ = 0;
  int frame_index_ = 0;
  int previous_token_id_ = 0;
  // The last slot yielded, or its reply was cancelled: the next one carries
  // the yield control embedding.
  bool has_yielded_ = false;
  bool is_open_ = false;
  int reply_counter_ = 0;
  std::optional<ActiveReply> active_reply_;

  std::vector<std::vector<int>> pending_inserts_;
  // The last kSpeechHistoryBlocks of block_count_ blocks.
  std::deque<BlockSpeech> recent_speech_;
  int block_count_ = 0;
  std::optional<int> last_voice_frame_;
  bool answered_ = true;

  std::vector<float> recent_yield_probabilities_;
  bool yield_pending_ = false;
  std::optional<int> last_confirmed_speech_;

  std::deque<RecentUserFrame> recent_users_;
  std::vector<mlx::core::array> pending_barge_frames_;
  std::vector<mlx::core::array> pending_replay_users_;

  int quiet_frame_count_ = 0;
  mutable std::mutex talker_state_mutex_;
  std::optional<int> speaking_reply_id_;
};

// The rendered system prompt: the tools, unless mode is "qa", then the
// bundle's prompt for mode and language and the session's instructions. Throws
// std::invalid_argument when the bundle has no prompt in language.
std::string RenderSystemPromptText(const AmphionLiveConfig &config,
                                   const std::string &mode,
                                   const std::string &language,
                                   const std::string &instructions);

// Parses <tool_call><function=name><parameter=k>v</parameter></function>
// </tool_call>. An error never quotes the call, which holds what the user said.
std::optional<ParsedToolCall>
ParseToolCallXml(const std::string &raw, std::string *error_out = nullptr);

} // namespace amphionlive
