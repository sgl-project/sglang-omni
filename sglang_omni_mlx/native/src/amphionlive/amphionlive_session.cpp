// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace amphionlive {

namespace mx = mlx::core;

namespace {

constexpr int kMaxToolTokens = 512;
constexpr int kMaxReplayFrames = 25;
constexpr int kUserHistoryFrames = 64;
constexpr size_t kSpeechHistoryBlocks = 128;
constexpr int kBargeInQuietToleranceFrames = 3;
constexpr int kUserRunQuietToleranceFrames = 1;
constexpr int kIdlePauseQuietFrames = 37;
// Quiet frames after the user's speech from which a reply is likely.
constexpr int kExpectedReplyQuietFrames = 5;

double ElapsedMs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::string Trim(const std::string &s) {
  size_t b = 0;
  while (b < s.size() &&
         (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' ||
                   s[e - 1] == '\r')) {
    --e;
  }
  return s.substr(b, e - b);
}

bool IsValidIdentifier(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  for (char c : s) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '<' ||
        c == '>') {
      return false;
    }
  }
  return true;
}

// JSON as the chat template's tojson writes it, with ", " and ": ".
std::string DumpPythonJson(const nlohmann::ordered_json &val) {
  if (val.is_object()) {
    std::string out = "{";
    bool first = true;
    for (auto it = val.begin(); it != val.end(); ++it) {
      if (!first) {
        out += ", ";
      }
      first = false;
      out +=
          nlohmann::json(it.key()).dump() + ": " + DumpPythonJson(it.value());
    }
    out += "}";
    return out;
  }
  if (val.is_array()) {
    std::string out = "[";
    for (size_t i = 0; i < val.size(); ++i) {
      if (i > 0) {
        out += ", ";
      }
      out += DumpPythonJson(val[i]);
    }
    out += "]";
    return out;
  }
  return val.dump();
}

// The chat template's block of tools.
std::string RenderToolsBlock(const nlohmann::ordered_json &contract,
                             bool include_memory, bool apply_override) {
  if (!contract.contains("tool_schemas") ||
      !contract.at("tool_schemas").is_array()) {
    return "";
  }
  std::ostringstream oss;
  oss << "You are provided with the following tools:\n\n<tools>";
  int count = 0;
  for (const auto &schema : contract.at("tool_schemas")) {
    const std::string name = schema.at("name").get<std::string>();
    if (!include_memory && name == "memory") {
      continue;
    }
    std::string desc = schema.at("description").get<std::string>();
    nlohmann::ordered_json params = nlohmann::ordered_json::object();
    const auto &raw_params = schema.at("parameters");
    params["type"] = raw_params.at("type");
    if (raw_params.contains("additionalProperties")) {
      params["additionalProperties"] = raw_params.at("additionalProperties");
    }
    if (apply_override && name == "delegate" &&
        contract.contains("delegate_tool_override") &&
        contract.at("delegate_tool_override").is_object()) {
      const auto &ov = contract.at("delegate_tool_override");
      desc = ov.at("description").get<std::string>();
      params["required"] = ov.at("required");
    } else if (raw_params.contains("required")) {
      params["required"] = raw_params.at("required");
    }
    if (raw_params.contains("properties")) {
      params["properties"] = raw_params.at("properties");
    }
    nlohmann::ordered_json fn;
    fn["name"] = name;
    fn["description"] = desc;
    fn["parameters"] = std::move(params);
    nlohmann::ordered_json wrapped;
    wrapped["type"] = "function";
    wrapped["function"] = std::move(fn);
    oss << "\n" << DumpPythonJson(wrapped);
    ++count;
  }
  if (count == 0) {
    return "";
  }
  oss << "\n</tools>";
  return oss.str();
}

// The bundle's prompt for mode in language, before any instructions.
std::string BasePrompt(const AmphionLiveConfig &config, const std::string &mode,
                       const std::string &language, bool has_instructions) {
  const std::string english =
      config.frontend_contract
          .at(mode == "qa" ? "qa_system_prompt" : "system_prompt")
          .get<std::string>();
  // The 9B's delegation prompts are separate from its contract; in English,
  // instructions extend the contract's prompt instead.
  if (mode != "qa" && config.prompt_profile != "training" &&
      !(language == "en" && has_instructions)) {
    const auto found = config.delegation_prompts_v5_1.find(language);
    if (found != config.delegation_prompts_v5_1.end()) {
      return found->second;
    } else {
    }
  } else {
  }
  if (language == "zh") {
    const auto found = config.chinese_system_prompts.find(english);
    if (found == config.chinese_system_prompts.end()) {
      throw std::invalid_argument(
          "the model directory has no Chinese " + mode +
          " prompt; export it again with scripts/export_amphionlive.py");
    } else {
    }
    return found->second;
  } else {
  }
  return english;
}

} // namespace

std::optional<ParsedToolCall> ParseToolCallXml(const std::string &raw,
                                               std::string *error_out) {
  const std::string open_tag = "<tool_call>";
  const std::string close_tag = "</tool_call>";
  if (!raw.starts_with(open_tag) || !raw.ends_with(close_tag)) {
    if (error_out) {
      *error_out = "Invalid generated tool call: incomplete envelope";
    }
    return std::nullopt;
  }
  const std::string body = Trim(raw.substr(
      open_tag.size(), raw.size() - open_tag.size() - close_tag.size()));
  const std::string fn_prefix = "<function=";
  const std::string fn_close = "</function>";
  if (!body.starts_with(fn_prefix) || !body.ends_with(fn_close)) {
    if (error_out) {
      *error_out = "Invalid generated tool call: malformed function";
    }
    return std::nullopt;
  }
  const size_t fn_gt = body.find('>', fn_prefix.size());
  if (fn_gt == std::string::npos) {
    if (error_out) {
      *error_out = "Invalid generated tool call: malformed function tag";
    }
    return std::nullopt;
  }
  const std::string fn_name =
      Trim(body.substr(fn_prefix.size(), fn_gt - fn_prefix.size()));
  if (!IsValidIdentifier(fn_name)) {
    if (error_out) {
      *error_out = "Invalid generated tool call: invalid function name";
    }
    return std::nullopt;
  }
  const std::string params_body =
      body.substr(fn_gt + 1, body.size() - fn_close.size() - (fn_gt + 1));

  ParsedToolCall call;
  call.name = fn_name;
  size_t pos = 0;
  const std::string p_open = "<parameter=";
  const std::string p_close = "</parameter>";
  while (pos < params_body.size()) {
    const size_t next = params_body.find(p_open, pos);
    if (next == std::string::npos) {
      const std::string remainder = Trim(params_body.substr(pos));
      if (!remainder.empty()) {
        // 4-bit lm_head quantization can occasionally drop the `<parameter=`
        // prefix on delegate calls and emit `text>...</text>` or
        // `text=...</text>`. Recover only that narrow pattern when no strict
        // parameters were parsed.
        const std::string text_close = "</text>";
        if (call.arguments.empty() && fn_name == "delegate" &&
            remainder.ends_with(text_close) &&
            (remainder.starts_with("text>") ||
             remainder.starts_with("text="))) {
          const std::string value =
              remainder.substr(5, remainder.size() - 5 - text_close.size());
          if (!Trim(value).empty()) {
            call.arguments["text"] = value;
            break;
          }
        }
        if (error_out) {
          *error_out = "Invalid generated tool call: trailing text";
        }
        return std::nullopt;
      }
      break;
    }
    if (!Trim(params_body.substr(pos, next - pos)).empty()) {
      if (error_out) {
        *error_out =
            "Invalid generated tool call: unexpected text before param";
      }
      return std::nullopt;
    }
    const size_t gt = params_body.find('>', next + p_open.size());
    if (gt == std::string::npos) {
      if (error_out) {
        *error_out = "Invalid generated tool call: unclosed parameter tag";
      }
      return std::nullopt;
    }
    const std::string p_name = Trim(
        params_body.substr(next + p_open.size(), gt - (next + p_open.size())));
    const size_t close_pos = params_body.find(p_close, gt + 1);
    if (close_pos == std::string::npos || !IsValidIdentifier(p_name) ||
        call.arguments.count(p_name)) {
      if (error_out) {
        *error_out =
            "Invalid generated tool call: malformed or duplicate param";
      }
      return std::nullopt;
    }
    call.arguments[p_name] = params_body.substr(gt + 1, close_pos - (gt + 1));
    pos = close_pos + p_close.size();
  }
  return call;
}

AmphionLiveEngine::AmphionLiveEngine(const AmphionLiveConfig &config,
                                     const RuntimeOptions &options)
    : config_(config), options_(options), tokenizer_(config.thinker_dir),
      perception_(config), thinker_(config), heads_(config, thinker_.dtype()) {
  // The header the chat template opens a reply with when thinking is off.
  std::string header = "<|im_start|>assistant\n";
  const auto template_path = config_.thinker_dir / "chat_template.jinja";
  if (std::filesystem::is_regular_file(template_path)) {
    const std::string text = omni_common::ReadFile(template_path);
    if (text.find("<think></think>") != std::string::npos ||
        text.find("'<|im_start|>assistant\\n<think>'") != std::string::npos) {
      header += "<think></think>";
    } else if (text.find("<think>") != std::string::npos &&
               text.find("</think>") != std::string::npos) {
      header += "<think>\n\n</think>\n\n";
    } else {
    }
  } else if (tokenizer_.AddedTokenId("<think>") >= 0 &&
             tokenizer_.AddedTokenId("</think>") >= 0) {
    header += "<think></think>";
  } else {
  }
  header_ids_ = tokenizer_.Encode(header);
  if (header_ids_.empty() || header_ids_[0] != config_.im_start_token_id) {
    throw std::runtime_error("Unexpected assistant reply header tokenization");
  } else {
  }
}

void AmphionLiveEngine::Warmup() const {
  std::vector<ThinkerLayerCache> caches = thinker_.NewCaches();
  BandedWindowCache fusion_cache = heads_.NewFusionCache();
  BandedWindowCache yield_cache = heads_.NewYieldCache();
  const std::string &readout = config_.decode_preset.yield_readout;

  const mx::array header = heads_.FuseOpenTextCached(
      thinker_.EmbedTokenIds(header_ids_), fusion_cache);
  const mx::array prefilled = thinker_.ForwardLast(header, caches);
  const mx::array encoder_frame =
      mx::zeros({1, config_.encoder_dim}, mx::float32);
  const mx::array slot =
      heads_.FuseCached(thinker_.EmbedTokenIds({config_.pad_token_id}),
                        mx::reshape(heads_.ProjectUser(encoder_frame),
                                    {1, 1, config_.backbone.hidden_size}),
                        mx::array({true}, {1, 1}, mx::bool_), fusion_cache);
  mx::eval({thinker_.NextToken(prefilled),
            thinker_.NextToken(prefilled, config_.pad_token_id, -1.5f)});
  for (const mx::array &guess : {slot, header}) {
    const ThinkerSpeculation speculation =
        thinker_.ForwardSpeculative(mx::concatenate({slot, guess}, 1), caches);
    mx::eval(thinker_.ControlLogits(speculation.first_hidden),
             thinker_.NextToken(speculation.last_hidden));
    thinker_.RollbackToFirst(speculation, caches);
  }
  const mx::array hidden = thinker_.ForwardLast(slot, caches);
  mx::eval(thinker_.NextToken(hidden),
           heads_.ReadoutYieldLogitCached(hidden, encoder_frame, yield_cache,
                                          false, readout),
           heads_.ReadoutYieldLogitCached(hidden, encoder_frame, yield_cache,
                                          true, readout));
  mx::clear_cache();
}

std::string RenderSystemPromptText(const AmphionLiveConfig &config,
                                   const std::string &mode,
                                   const std::string &language,
                                   const std::string &instructions) {
  const std::string extra = Trim(instructions);
  const bool is_training = config.prompt_profile == "training";
  std::string prompt = BasePrompt(config, mode, language, !extra.empty());
  if (!extra.empty()) {
    prompt += "\n\n" + extra;
  } else {
  }
  std::string rendered;
  if (mode != "qa") {
    const std::string tools =
        RenderToolsBlock(config.frontend_contract,
                         /*include_memory=*/is_training && extra.empty(),
                         /*apply_override=*/!is_training);
    if (!tools.empty()) {
      rendered += "<|im_start|>system\n" + tools + "<|im_end|>";
    } else {
    }
  } else {
  }
  return rendered + "<|im_start|>system\n" + prompt + "<|im_end|>";
}

std::vector<int>
AmphionLiveEngine::BuildSystemTokenIds(const std::string &mode,
                                       const std::string &language,
                                       const std::string &instructions) const {
  return tokenizer_.Encode(
      RenderSystemPromptText(config_, mode, language, instructions));
}

std::vector<int>
AmphionLiveEngine::BuildMessageTokenIds(const std::string &role,
                                        const std::string &text) const {
  return tokenizer_.Encode("<|im_start|>" + role + "\n" + text + "<|im_end|>");
}

AmphionLiveSession::AmphionLiveSession(const AmphionLiveEngine &engine,
                                       std::function<void()> yield_gpu)
    : engine_(engine), yield_gpu_(std::move(yield_gpu)),
      preset_(engine.config().decode_preset),
      previous_token_id_(engine.config().pad_token_id) {}

double AmphionLiveSession::Start(const std::string &mode,
                                 const std::string &language,
                                 const std::string &instructions) {
  const auto start = std::chrono::steady_clock::now();
  const std::vector<int> ids = engine_.BuildSystemTokenIds(
      mode.empty() ? engine_.options().default_mode : mode,
      language.empty() ? engine_.options().default_language : language,
      instructions);

  perception_state_ = engine_.perception().NewSession();
  fed_mel_ms_ = 0.0;
  fed_encoder_ms_ = 0.0;
  caches_ = engine_.thinker().NewCaches();
  fusion_cache_ = engine_.heads().NewFusionCache();
  yield_cache_ = engine_.heads().NewYieldCache();
  lookahead_.reset();
  frame_index_ = 0;
  previous_token_id_ = engine_.config().pad_token_id;
  has_yielded_ = false;
  is_open_ = false;
  reply_counter_ = 0;
  active_reply_.reset();
  pending_inserts_.clear();
  recent_speech_.clear();
  block_count_ = 0;
  last_voice_frame_.reset();
  answered_ = true;
  ClearYieldDecision();
  recent_users_.clear();
  pending_barge_frames_.clear();
  pending_replay_users_.clear();
  quiet_frame_count_ = 0;
  ClearTalkerSpeaking();

  const mx::array fused = engine_.heads().FuseOpenTextCached(
      engine_.thinker().EmbedTokenIds(ids), fusion_cache_);
  std::vector<mx::array> evaluated = {
      engine_.thinker().ForwardLast(fused, caches_)};
  for (const auto *states : {&fusion_cache_.keys, &fusion_cache_.values}) {
    for (const std::optional<mx::array> &state : *states) {
      if (state.has_value()) {
        evaluated.push_back(*state);
      } else {
      }
    }
  }
  mx::eval(evaluated);
  position_count_ = static_cast<int>(ids.size());
  return ElapsedMs(start);
}

bool AmphionLiveSession::InsertMessage(const std::string &role,
                                       const std::string &text) {
  const std::vector<int> ids = engine_.BuildMessageTokenIds(role, text);
  // The slot itself, and the longest reply opening or tool call after it.
  int needed = static_cast<int>(ids.size() + pending_replay_users_.size() +
                                engine_.header_ids().size()) +
               kMaxToolTokens + 5;
  for (const std::vector<int> &message : pending_inserts_) {
    needed += static_cast<int>(message.size());
  }
  if (position_count_ + needed > engine_.options().max_context_tokens) {
    return false;
  } else {
  }
  pending_inserts_.push_back(ids);
  quiet_frame_count_ = 0;
  return true;
}

void AmphionLiveSession::CancelReply() {
  DropFinishedReply();
  if (!active_reply_.has_value()) {
    return;
  } else {
  }
  active_reply_.reset();
  ClearTalkerSpeaking();
  ClearYieldDecision();
  pending_barge_frames_.clear();
  previous_token_id_ = engine_.config().pad_token_id;
  has_yielded_ = true;
}

void AmphionLiveSession::UpdateTalkerSpeaking(bool speaking, int reply_id) {
  std::lock_guard<std::mutex> lock(talker_state_mutex_);
  if (speaking) {
    speaking_reply_id_ = reply_id;
  } else if (speaking_reply_id_ == reply_id) {
    speaking_reply_id_.reset();
  } else {
  }
}

bool AmphionLiveSession::IsTalkerSpeakingFor(int reply_id) const {
  std::lock_guard<std::mutex> lock(talker_state_mutex_);
  return speaking_reply_id_ == reply_id;
}

void AmphionLiveSession::ClearTalkerSpeaking() {
  std::lock_guard<std::mutex> lock(talker_state_mutex_);
  speaking_reply_id_.reset();
}

bool AmphionLiveSession::IsReplySpeaking() const {
  return active_reply_.has_value() && !active_reply_->speech_pending &&
         (!active_reply_->text_finished ||
          IsTalkerSpeakingFor(active_reply_->reply_id));
}

bool AmphionLiveSession::IsSpeechAt(int block_index, bool over_reply) const {
  const int first = block_count_ - static_cast<int>(recent_speech_.size());
  if (block_index < first || block_index >= block_count_) {
    return false;
  } else {
  }
  const BlockSpeech &speech = recent_speech_[block_index - first];
  return over_reply ? speech.talking_over : speech.listening;
}

// Whether a reply is due: the pad token's logit is then lowered by
// start_pad_bias. Also notes when the user last spoke.
bool AmphionLiveSession::IsBiasOpen(int frame_index) {
  if (IsSpeechAt(frame_index - engine_.config().user_frame_lag, false)) {
    last_voice_frame_ = frame_index;
    answered_ = false;
  } else {
  }
  if (answered_ || !last_voice_frame_.has_value()) {
    return false;
  } else {
  }
  const int since = frame_index - *last_voice_frame_;
  return since >= preset_.bias_window_start_frames &&
         since <= preset_.bias_window_end_frames;
}

bool AmphionLiveSession::ExpectsReply(int frame_index) const {
  if (answered_ || !last_voice_frame_.has_value()) {
    return false;
  } else {
  }
  const int since = frame_index - *last_voice_frame_;
  return since >= std::min(kExpectedReplyQuietFrames,
                           preset_.bias_window_start_frames) &&
         since <= preset_.bias_window_end_frames;
}

int AmphionLiveSession::UserSpeechRun(int frame_index, int min_frames) const {
  int speech_run = 0;
  int quiet_run = 0;
  for (int block = frame_index - engine_.config().user_frame_lag;
       block >= 0 && block < block_count_ && speech_run < min_frames &&
       quiet_run <= kUserRunQuietToleranceFrames;
       --block) {
    if (IsSpeechAt(block, true)) {
      ++speech_run;
      quiet_run = 0;
    } else {
      ++quiet_run;
    }
  }
  return speech_run;
}

std::vector<mx::array>
AmphionLiveSession::CollectBargeFrames(int frame_index) const {
  if (!preset_.replay_barge_in || !active_reply_.has_value()) {
    return {};
  } else {
  }
  std::optional<int> onset;
  int quiet_frames = 0;
  const int earliest = std::max(active_reply_->start_frame,
                                frame_index - kUserHistoryFrames + 1);
  for (int scan = frame_index; scan >= earliest; --scan) {
    if (IsSpeechAt(scan - engine_.config().user_frame_lag, true)) {
      onset = scan;
      quiet_frames = 0;
    } else {
      ++quiet_frames;
      if (quiet_frames > kBargeInQuietToleranceFrames && onset.has_value()) {
        break;
      } else {
      }
    }
  }
  if (!onset.has_value()) {
    return {};
  } else {
  }
  std::vector<mx::array> frames;
  for (const RecentUserFrame &recent : recent_users_) {
    if (recent.frame_index >= *onset && recent.frame_index <= frame_index &&
        !recent.was_closed) {
      frames.push_back(recent.user_embedding);
    } else {
    }
  }
  if (frames.size() > kMaxReplayFrames) {
    frames.erase(frames.begin(), frames.end() - kMaxReplayFrames);
  } else {
  }
  return frames;
}

void AmphionLiveSession::ClearYieldDecision() {
  recent_yield_probabilities_.clear();
  yield_pending_ = false;
  last_confirmed_speech_.reset();
}

// Whether the reply, which is speaking, yields at this slot: the recent yield
// probabilities agree, and the user has been heard speaking for long enough.
bool AmphionLiveSession::AdvanceYieldDecision(float yield_probability,
                                              int user_run) {
  recent_yield_probabilities_.push_back(yield_probability);
  if (static_cast<int>(recent_yield_probabilities_.size()) >
      std::max(1, preset_.yield_window)) {
    recent_yield_probabilities_.erase(recent_yield_probabilities_.begin());
  } else {
  }
  double keep = 1.0;
  for (const float probability : recent_yield_probabilities_) {
    keep *= 1.0 - static_cast<double>(probability);
  }
  const bool fires = 1.0 - keep >= static_cast<double>(preset_.yield_threshold);
  if (preset_.min_user_speech_frames <= 0) {
    return fires;
  } else {
  }

  bool is_confirmed = user_run >= preset_.min_user_speech_frames;
  if (is_confirmed) {
    last_confirmed_speech_ = frame_index_;
  } else if (fires && last_confirmed_speech_.has_value()) {
    is_confirmed = frame_index_ - *last_confirmed_speech_ <=
                   preset_.yield_speech_grace_frames;
  } else {
  }
  if (!fires && !yield_pending_) {
    return false;
  } else if (is_confirmed) {
    yield_pending_ = false;
    return true;
  } else {
    // Waits for the user, who may only just have started.
    yield_pending_ = user_run > 0;
    return false;
  }
}

std::string AmphionLiveSession::ReplyText() const {
  return engine_.tokenizer().Decode(active_reply_->token_ids,
                                    /*skip_special_tokens=*/true);
}

void AmphionLiveSession::AppendReplyToken(FrameResult &res, int token) {
  ActiveReply &reply = *active_reply_;
  reply.speech_pending = false;
  reply.token_ids.push_back(token);
  res.reply_id = reply.reply_id;
  res.reply_text = ReplyText();
  // A character can span tokens; its bytes so far decode to U+FFFD.
  if (res.reply_text.size() > reply.sent_bytes &&
      !res.reply_text.ends_with("\xEF\xBF\xBD")) {
    res.reply_text_delta = res.reply_text.substr(reply.sent_bytes);
    reply.sent_bytes = res.reply_text.size();
  } else {
  }
}

AmphionLiveSession::ActiveReply &
AmphionLiveSession::OpenReply(FrameResult &res) {
  if (active_reply_.has_value() && !active_reply_->text_finished) {
    res.previous_reply_finished = true;
    res.previous_reply_done_reason = "next_reply";
    res.previous_reply_text = ReplyText();
  } else {
  }
  answered_ = true;
  last_confirmed_speech_.reset();
  active_reply_ =
      ActiveReply{.reply_id = ++reply_counter_, .start_frame = res.frame_index};
  res.reply_id = active_reply_->reply_id;
  res.reply_started = true;
  return *active_reply_;
}

void AmphionLiveSession::EndReply(FrameResult &res, const char *reason) {
  active_reply_->text_finished = true;
  res.reply_id = active_reply_->reply_id;
  res.reply_finished = true;
  res.reply_done_reason = reason;
  res.reply_text = ReplyText();
}

void AmphionLiveSession::DropFinishedReply() {
  if (active_reply_.has_value() && active_reply_->text_finished &&
      !IsTalkerSpeakingFor(active_reply_->reply_id)) {
    active_reply_.reset();
  } else {
  }
}

void AmphionLiveSession::FinishSlot(int final_token) {
  previous_token_id_ = final_token;
  has_yielded_ = false;
  ++frame_index_;
}

mx::array AmphionLiveSession::StepOpenToken(int token) {
  const mx::array fused = engine_.heads().FuseOpenTextCached(
      engine_.thinker().EmbedTokenIds({token}), fusion_cache_);
  ++position_count_;
  return engine_.thinker().ForwardLast(fused, caches_);
}

void AmphionLiveSession::RunToolCall(FrameResult &res) {
  const AmphionLiveConfig &config = engine_.config();
  std::vector<int> tokens = {config.tool_open_token_id};
  while (tokens.back() != config.tool_close_token_id) {
    if (yield_gpu_ && tokens.size() > 1) {
      yield_gpu_();
    } else {
    }
    const int token =
        engine_.thinker().NextToken(StepOpenToken(tokens.back())).item<int>();
    if (token == config.pad_token_id || token == config.im_start_token_id ||
        token == config.im_end_token_id || token == config.tool_open_token_id) {
      res.tool_call_error = "Invalid generated tool call: control token " +
                            std::to_string(token) + " after " +
                            std::to_string(tokens.size()) + " tokens";
    } else if (static_cast<int>(tokens.size()) + 1 >= kMaxToolTokens &&
               token != config.tool_close_token_id) {
      res.tool_call_error = "Invalid generated tool call: exceeded " +
                            std::to_string(kMaxToolTokens) + " tokens";
    } else {
    }
    if (!res.tool_call_error.empty()) {
      FinishSlot(config.pad_token_id);
      return;
    } else {
    }
    tokens.push_back(token);
  }

  const std::optional<ParsedToolCall> call = ParseToolCallXml(
      engine_.tokenizer().Decode(tokens, /*skip_special_tokens=*/false),
      &res.tool_call_error);
  if (!call.has_value()) {
    FinishSlot(config.pad_token_id);
    return;
  } else if (call->name != "memory" || !engine_.suppress_memory_calls()) {
    res.tool_calls.push_back(*call);
  } else {
  }
  // The call ends its message, unless a reply that has yet to say anything
  // opened it.
  const bool ends_message =
      config.fused_call_after_reply &&
      (!active_reply_.has_value() || !active_reply_->token_ids.empty() ||
       active_reply_->text_finished);
  if (ends_message) {
    mx::eval(StepOpenToken(config.tool_close_token_id));
    is_open_ = false;
    FinishSlot(config.im_end_token_id);
  } else {
    FinishSlot(config.tool_close_token_id);
  }
}

void AmphionLiveSession::ActOnFirstReplyToken(FrameResult &res, int token) {
  const AmphionLiveConfig &config = engine_.config();
  if (token == config.tool_open_token_id) {
    if (!config.fused_call_after_reply) {
      OpenReply(res);
    } else {
    }
    RunToolCall(res);
  } else {
    OpenReply(res);
    if (token == config.im_end_token_id) {
      EndReply(res, "eos");
      active_reply_.reset();
    } else {
      AppendReplyToken(res, token);
    }
    FinishSlot(token);
  }
}

void AmphionLiveSession::StartReplyHeader(FrameResult &res) {
  const std::vector<int> &header = engine_.header_ids();
  const mx::array fused = engine_.heads().FuseOpenTextCached(
      engine_.thinker().EmbedTokenIds(header), fusion_cache_);
  is_open_ = true;
  position_count_ += static_cast<int>(header.size());
  ActOnFirstReplyToken(
      res, FirstReplyToken(engine_.thinker().ForwardLast(fused, caches_)));
}

// The token after the reply's header, which cannot be pad.
int AmphionLiveSession::FirstReplyToken(const mx::array &hidden) const {
  return engine_.thinker()
      .NextToken(hidden, engine_.config().pad_token_id,
                 -std::numeric_limits<float>::infinity())
      .item<int>();
}

void AmphionLiveSession::ActOnToken(FrameResult &res, int token) {
  const AmphionLiveConfig &config = engine_.config();
  if (active_reply_.has_value() && !active_reply_->text_finished &&
      token != config.pad_token_id && token != config.tool_open_token_id) {
    if (token == config.im_end_token_id) {
      EndReply(res, "eos");
      DropFinishedReply();
    } else {
      AppendReplyToken(res, token);
    }
  } else {
  }
  if (token == config.im_start_token_id) {
    StartReplyHeader(res);
  } else if (token == config.tool_open_token_id) {
    RunToolCall(res);
  } else {
    FinishSlot(token);
  }
}

bool AmphionLiveSession::StartsEncoder(int sample_count) const {
  return engine_.perception().WillSubBlockTriggerEncoder(perception_state_,
                                                         sample_count);
}

void AmphionLiveSession::FeedAudio(const float *samples, int sample_count) {
  const auto [mel_ms, encoder_ms] = engine_.perception().FeedAudioSubBlock(
      perception_state_, samples, sample_count);
  fed_mel_ms_ += mel_ms;
  fed_encoder_ms_ += encoder_ms;
}

FrameResult AmphionLiveSession::StepBlock(const float *block, int fed_count,
                                          bool eos) {
  const auto start = std::chrono::steady_clock::now();
  if (fed_count < kFrameSamples) {
    FeedAudio(block + fed_count, kFrameSamples - fed_count);
  } else {
  }
  PerceptionOutput heard = engine_.perception().FinalizeBufferedBlock(
      perception_state_, block, kFrameSamples);
  heard.mel_ms = std::exchange(fed_mel_ms_, 0.0);
  heard.encoder_ms = std::exchange(fed_encoder_ms_, 0.0);
  recent_speech_.push_back(
      {heard.is_listening_speech, heard.is_talking_over_speech});
  ++block_count_;
  if (recent_speech_.size() > kSpeechHistoryBlocks) {
    recent_speech_.pop_front();
  } else {
  }
  return StepFrame(heard, eos, start);
}

FrameResult AmphionLiveSession::FinishEos() {
  const auto start = std::chrono::steady_clock::now();
  recent_speech_.push_back({});
  ++block_count_;
  return StepFrame(engine_.perception().DrainEos(perception_state_),
                   /*eos=*/true, start);
}

FrameResult
AmphionLiveSession::StepFrame(const PerceptionOutput &heard, bool eos,
                              std::chrono::steady_clock::time_point start) {
  FrameResult res;
  res.timing.vad_ms = heard.vad_ms;
  res.timing.mel_ms = heard.mel_ms;
  res.timing.encoder_ms = heard.encoder_ms;
  DropFinishedReply();

  const bool is_idle = !active_reply_.has_value() && !is_open_ &&
                       !has_yielded_ && pending_replay_users_.empty() &&
                       pending_inserts_.empty();
  const int reserve = static_cast<int>(engine_.header_ids().size()) + 4;
  if (!is_idle || heard.is_listening_speech) {
    quiet_frame_count_ = 0;
  } else if (heard.encoder_frame.has_value()) {
    ++quiet_frame_count_;
  } else {
  }
  if (!heard.encoder_frame.has_value()) {
    // The encoder has not caught up with the audio yet, or it has ended.
  } else if (position_count_ + reserve >=
             engine_.options().max_context_tokens) {
    res.context_exhausted = true;
    if (active_reply_.has_value() && !active_reply_->text_finished) {
      EndReply(res, "max_patches");
    } else {
    }
  } else if (engine_.options().idle_pause &&
             quiet_frame_count_ > kIdlePauseQuietFrames) {
    lookahead_.reset();
    res.idle_paused = true;
    res.frame_index = frame_index_++;
  } else {
    res.has_frame = true;
    res.frame_index = frame_index_;
    if (is_idle) {
      StepQuietSlot(res, *heard.encoder_frame);
    } else {
      StepActiveSlot(res, *heard.encoder_frame);
    }
  }
  if (eos && active_reply_.has_value() && !active_reply_->text_finished) {
    EndReply(res, "session_end");
  } else {
  }
  DropFinishedReply();
  res.timing.total_ms = ElapsedMs(start);
  return res;
}

mx::array
AmphionLiveSession::UserEmbedding(const mx::array &encoder_frame) const {
  return mx::reshape(engine_.heads().ProjectUser(mx::reshape(
                         encoder_frame, {1, engine_.config().encoder_dim})),
                     {1, 1, engine_.config().backbone.hidden_size});
}

mx::array AmphionLiveSession::FuseClosedSlots(const mx::array &users) {
  const int count = users.shape(1);
  return engine_.heads().FuseCached(
      engine_.thinker().EmbedTokenIds(
          std::vector<int>(count, engine_.config().pad_token_id)),
      users, mx::ones({1, count}, mx::bool_), fusion_cache_);
}

mx::array AmphionLiveSession::YieldProbability(const mx::array &hidden,
                                               const mx::array &encoder_frame,
                                               bool is_text_slot) {
  return mx::sigmoid(engine_.heads().ReadoutYieldLogitCached(
      hidden, encoder_frame, yield_cache_, is_text_slot,
      preset_.yield_readout));
}

void AmphionLiveSession::RememberUser(int frame_index,
                                      const mx::array &user_embedding,
                                      bool was_closed) {
  if (preset_.replay_barge_in) {
    recent_users_.push_back({frame_index, user_embedding, was_closed});
    if (recent_users_.size() > kUserHistoryFrames) {
      recent_users_.pop_front();
    } else {
    }
  } else {
  }
}

// A quiet slot acts only on a reply or tool call start. Where pad clearly beats
// both, that is known from three rows of the output projection; otherwise all
// of it decides, since the token could be any other.
int AmphionLiveSession::QuietSlotToken(const mx::array &control_logits,
                                       const mx::array &hidden,
                                       float pad_bias) const {
  const float *logits = control_logits.data<float>();
  const float pad = logits[0] + pad_bias;
  // Three rows can round differently from the whole matrix.
  const float margin = std::max(1e-3f, std::abs(pad) * 0.02f);
  const int pad_token = engine_.config().pad_token_id;
  if (pad > std::max(logits[1], logits[2]) + margin) {
    return pad_token;
  } else {
    return engine_.thinker().NextToken(hidden, pad_token, pad_bias).item<int>();
  }
}

void AmphionLiveSession::StepQuietSlot(FrameResult &res,
                                       const mx::array &encoder_frame) {
  const AmphionLiveConfig &config = engine_.config();
  const ThinkerModel &thinker = engine_.thinker();
  const float pad_bias =
      IsBiasOpen(res.frame_index) ? preset_.start_pad_bias : 0.0f;
  auto stage = std::chrono::steady_clock::now();
  const auto stage_ms = [&stage] {
    const double elapsed = ElapsedMs(stage);
    stage = std::chrono::steady_clock::now();
    return elapsed;
  };

  // Two slots cost the Thinker little more than one, so with this slot runs
  // what is likely to follow: a reply's header once the user has stopped
  // speaking, or else the next block, when its encoder frame is here already.
  std::optional<LookaheadSlot> ready = std::exchange(lookahead_, std::nullopt);
  std::optional<ThinkerSpeculation> speculation;
  std::optional<mx::array> next_user;
  BandedWindowCache fusion_after_slot;
  mx::array hidden = encoder_frame;
  bool ran_header = false;
  if (ready.has_value() && ready->frame_index == res.frame_index) {
    caches_ = std::move(ready->caches);
    fusion_cache_ = std::move(ready->fusion_cache);
    hidden = ready->hidden;
    RememberUser(res.frame_index, ready->user_embedding, true);
  } else {
    ready.reset();
    const mx::array user = UserEmbedding(encoder_frame);
    RememberUser(res.frame_index, user, true);
    std::vector<mx::array> slots = {FuseClosedSlots(user)};
    fusion_after_slot = fusion_cache_;
    if (ExpectsReply(res.frame_index)) {
      slots.push_back(engine_.heads().FuseOpenTextCached(
          thinker.EmbedTokenIds(engine_.header_ids()), fusion_cache_));
      ran_header = true;
    } else if (!perception_state_.ready_frames.empty()) {
      next_user = UserEmbedding(perception_state_.ready_frames.front());
      slots.push_back(FuseClosedSlots(*next_user));
    } else {
    }
    res.timing.fusion_ms = stage_ms();
    if (slots.size() > 1) {
      speculation =
          thinker.ForwardSpeculative(mx::concatenate(slots, 1), caches_);
      hidden = speculation->first_hidden;
    } else {
      hidden = thinker.ForwardLast(slots[0], caches_);
    }
    res.timing.backbone_ms = stage_ms();
  }

  const mx::array control = thinker.ControlLogits(hidden);
  const mx::array probability =
      YieldProbability(hidden, encoder_frame, /*is_text_slot=*/false);
  std::vector<mx::array> evaluated = {control, probability};
  if (speculation.has_value()) {
    evaluated.push_back(speculation->last_hidden);
  } else {
  }
  mx::eval(evaluated);
  res.yield_prob = probability.item<float>();
  const int token = QuietSlotToken(control, hidden, pad_bias);
  res.sampled_token_id = token;
  res.timing.yield_ms = stage_ms();

  ++position_count_;
  if (ran_header && token == config.im_start_token_id) {
    position_count_ += static_cast<int>(engine_.header_ids().size());
    is_open_ = true;
    ActOnFirstReplyToken(res, FirstReplyToken(speculation->last_hidden));
  } else {
    if (next_user.has_value() && token != config.im_start_token_id &&
        token != config.tool_open_token_id) {
      lookahead_ =
          LookaheadSlot{res.frame_index + 1, *next_user,
                        speculation->last_hidden, caches_, fusion_cache_};
    } else {
    }
    if (speculation.has_value()) {
      thinker.RollbackToFirst(*speculation, caches_);
      fusion_cache_ = std::move(fusion_after_slot);
    } else {
    }
    ActOnToken(res, token);
  }
  res.timing.burst_ms = stage_ms();
}

void AmphionLiveSession::StepActiveSlot(FrameResult &res,
                                        const mx::array &encoder_frame) {
  const AmphionLiveConfig &config = engine_.config();
  const ThinkerModel &thinker = engine_.thinker();
  lookahead_.reset();
  const bool is_bias_open = IsBiasOpen(res.frame_index);
  auto stage = std::chrono::steady_clock::now();
  const auto stage_ms = [&stage] {
    const double elapsed = ElapsedMs(stage);
    stage = std::chrono::steady_clock::now();
    return elapsed;
  };

  std::vector<mx::array> slots;
  if (!pending_replay_users_.empty()) {
    slots.push_back(FuseClosedSlots(
        mx::concatenate(std::exchange(pending_replay_users_, {}), 1)));
  } else {
  }
  if (!pending_inserts_.empty()) {
    std::vector<int> ids;
    for (const std::vector<int> &message :
         std::exchange(pending_inserts_, {})) {
      ids.insert(ids.end(), message.begin(), message.end());
    }
    slots.push_back(engine_.heads().FuseOpenTextCached(
        thinker.EmbedTokenIds(ids), fusion_cache_));
  } else {
  }

  // This block's slot. After a yield it carries the yield control embedding
  // and closes the reply's message.
  const bool has_yielded = std::exchange(has_yielded_, false);
  const int input_token = previous_token_id_;
  is_open_ = is_open_ || input_token == config.im_start_token_id;
  const bool is_closed_slot =
      !has_yielded && (!is_open_ || input_token == config.pad_token_id);
  if (has_yielded || input_token == config.im_end_token_id) {
    is_open_ = false;
  } else {
  }
  const mx::array user = UserEmbedding(encoder_frame);
  slots.push_back(engine_.heads().FuseCached(
      has_yielded ? engine_.heads().ControlEmbedding(kYieldControlSlot)
                  : thinker.EmbedTokenIds({input_token}),
      user, mx::array({is_closed_slot}, {1, 1}, mx::bool_), fusion_cache_));
  RememberUser(res.frame_index, user, is_closed_slot);
  if (!pending_barge_frames_.empty()) {
    pending_replay_users_ = std::exchange(pending_barge_frames_, {});
    pending_replay_users_.push_back(user);
  } else {
  }
  const mx::array inputs = mx::concatenate(slots, 1);
  res.timing.fusion_ms = stage_ms();

  const mx::array hidden = thinker.ForwardLast(inputs, caches_);
  position_count_ += inputs.shape(1);
  const bool is_pad_biased = is_bias_open && !is_open_;
  const mx::array sampled = thinker.NextToken(
      hidden, is_pad_biased ? config.pad_token_id : -1, preset_.start_pad_bias);
  res.timing.backbone_ms = stage_ms();
  const mx::array probability =
      YieldProbability(hidden, encoder_frame, !is_closed_slot);
  mx::eval(sampled, probability);
  res.yield_prob = probability.item<float>();
  // The slot after a yield is always silent.
  const int token = has_yielded ? config.pad_token_id : sampled.item<int>();
  res.sampled_token_id = token;
  res.timing.yield_ms = stage_ms();

  DropFinishedReply();
  if (has_yielded || !IsReplySpeaking()) {
    ClearYieldDecision();
  } else {
    res.yield_fired = AdvanceYieldDecision(
        res.yield_prob,
        UserSpeechRun(res.frame_index, preset_.min_user_speech_frames));
  }
  if (res.yield_fired) {
    pending_barge_frames_ = CollectBargeFrames(res.frame_index);
    EndReply(res, "yield");
    active_reply_.reset();
    ClearTalkerSpeaking();
    FinishSlot(config.pad_token_id);
    has_yielded_ = true;
  } else {
    ActOnToken(res, token);
  }
  res.timing.burst_ms = stage_ms();
}

} // namespace amphionlive
