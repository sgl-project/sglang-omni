// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace amphionlive {

namespace mx = mlx::core;

namespace {

constexpr int kDefaultMaxToolTokens = 512;
constexpr int kDefaultReplayMaxFrames = 25;
constexpr size_t kRecentUserHistoryFrames = 64;
constexpr int kBargeInQuietToleranceFrames = 3;
constexpr int kUserRunQuietToleranceFrames = 1;
constexpr int kIdlePauseQuietFrames = 37;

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

const char *kDelegationPromptEn =
    "You are a voice agent. You talk with the user; a background coding agent "
    "does the work in their workspace.\n"
    "Use an available frontend tool when it directly and fully satisfies the "
    "user's request. Use delegate for workspace tasks, and for looking things "
    "up (the web, live or recent information, specific facts, or anything the "
    "user asks to search), when the available frontend tools cannot fully "
    "handle them. Follow each tool's description and input schema.";

const char *kDelegationPromptZh =
    "你是一个语音智能体。你负责和用户对话，后台的编程智能体在用户的工作区里完"
    "成实际工作。\n"
    "当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前端"
    "工具无法完整处理的工作区任务，以及需要查找的信息（网上、实时或最新的信息、"
    "具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述和输入 "
    "schema 调用。";

const char *kQaPromptZh =
    "你是一名乐于助人的语音助手。你通过语音与用户交谈，直接回答用户的问题。";

const char *kTrainingCodingPromptZh =
    "你是一个编程助手的语音。你负责和用户对话，后台的编程智能体在用户的工作区"
    "里完成实际工作。\n"
    "输入包括：用户的语音；[USER TEXT #n] 表示用户输入或粘贴的文字，"
    "[USER TEXT #n SUMMARY] 表示长粘贴的摘要；[USER IMAGE #n] 表示图片；"
    "[USER TYPING]；以及智能体发来的 <tool_response> 事件：进度，或结果"
    "（done、failed 或 stopped）。\n"
    "当某个可用的前端工具能直接、完整地满足用户的请求时，使用该工具。可用的前"
    "端工具无法完整处理的工作区任务，以及需要查找的信息（网上、实时或最新的信"
    "息、具体事实，或用户要求搜索的内容），使用 delegate。按照每个工具的描述"
    "和输入 schema 调用。";

// Format JSON matching Python Jinja2 `| tojson(ensure_ascii=False)`
// (standard `", "` and `": "` separators, preserving ordered_json key order).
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

// Render AmphionLive chat_template.jinja `render_tools(tools)` exact block.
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
      if (!Trim(params_body.substr(pos)).empty()) {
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
      perception_(config, options), thinker_(config, options),
      heads_(config, options, thinker_.dtype()) {
  // Derive assistant reply header matching AmphionLive chat_template.jinja:
  // `<|im_start|>assistant\n<think></think>` (no inner/trailing newlines!).
  std::string header_str = "<|im_start|>assistant\n";
  const auto jinja_path = config_.thinker_dir / "chat_template.jinja";
  if (std::filesystem::is_regular_file(jinja_path)) {
    const std::string tpl = omni_common::ReadFile(jinja_path);
    if (tpl.find("<think></think>") != std::string::npos ||
        tpl.find("'<|im_start|>assistant\\n<think>'") != std::string::npos) {
      header_str = "<|im_start|>assistant\n<think></think>";
    } else if (tpl.find("<think>") != std::string::npos &&
               tpl.find("</think>") != std::string::npos) {
      header_str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
  } else if (tokenizer_.AddedTokenId("<think>") >= 0 &&
             tokenizer_.AddedTokenId("</think>") >= 0) {
    header_str = "<|im_start|>assistant\n<think></think>";
  }
  header_ids_ = tokenizer_.Encode(header_str);
  if (header_ids_.empty() || header_ids_[0] != config_.im_start_token_id) {
    throw std::runtime_error("Unexpected assistant reply header tokenization");
  }
  if (config_.header_frames == 0 || config_.header_frames == 1) {
    header_tail_.assign(header_ids_.begin() + 1, header_ids_.end());
  }
  // Precompute structural XML draft templates for lossless RunToolBurst
  // speculative verification (strip trailing '>' in case BPE merges '>Word').
  tool_delegate_prefix_ids_ =
      tokenizer_.Encode("<tool_call><function=delegate><parameter=text>");
  const std::vector<int> gt_tok = tokenizer_.Encode(">");
  if (!tool_delegate_prefix_ids_.empty() && !gt_tok.empty() &&
      tool_delegate_prefix_ids_.back() == gt_tok[0]) {
    tool_delegate_prefix_ids_.pop_back();
  }
  if (tool_delegate_prefix_ids_.size() < 2 ||
      tool_delegate_prefix_ids_[0] != config_.tool_open_token_id) {
    tool_delegate_prefix_ids_.clear();
  }
  tool_close_suffix_ids_ =
      tokenizer_.Encode("</parameter></function></tool_call>");
  if (tool_close_suffix_ids_.size() < 2 ||
      tool_close_suffix_ids_.back() != config_.tool_close_token_id) {
    tool_close_suffix_ids_.clear();
  }
  if (options_.gpu_clock_hold) {
    gpu_clock_hold_ = std::make_unique<omni_common::GpuClockHold>();
  }
}

void AmphionLiveEngine::TouchGpuClock() const {
  if (gpu_clock_hold_) {
    gpu_clock_hold_->Touch();
  }
}

void AmphionLiveEngine::WarmupShaders() const {
  const auto &cfg = config_;
  auto caches = thinker_.NewCaches();
  auto fuse_cache = heads_.NewFusionCache();
  auto yield_cache = heads_.NewYieldCache();
  std::optional<mx::array> fuse_hist;
  std::optional<mx::array> yield_hist;

  // 1) System-like multi-token prefill (length = header_ids.size() + 2)
  std::vector<int> seed_ids = header_ids_;
  seed_ids.push_back(cfg.pad_token_id);
  seed_ids.push_back(cfg.pad_token_id);
  const mx::array seed_emb = thinker_.EmbedTokenIds(seed_ids);
  const mx::array zero_u = mx::zeros_like(seed_emb);
  const mx::array open_m =
      mx::zeros({1, static_cast<int>(seed_ids.size())}, mx::bool_);
  mx::array fused_seed = mx::zeros({1}, thinker_.dtype());
  if (options_.fast_fusion_cache) {
    fused_seed = heads_.FuseCached(seed_emb, zero_u, open_m, fuse_cache);
  } else {
    auto [fs, ps] = heads_.Fuse(seed_emb, zero_u, open_m, std::nullopt);
    fused_seed = fs;
    fuse_hist = ps;
  }
  auto f0 = thinker_.ForwardLast(fused_seed, caches, true);
  // Warm up put_along_axis scatter (used by start_pad_bias & decision burst!)
  const mx::array pad_idx = mx::array({cfg.pad_token_id}, {1}, mx::int32);
  const mx::array biased =
      mx::put_along_axis(f0.last_logits, pad_idx,
                         mx::add(mx::take(f0.last_logits, pad_idx, 0),
                                 mx::array({-1.5f}, {1}, mx::float32)),
                         0);
  const mx::array tok0 = mx::argmax(biased, -1);

  // 2) Single-token decode step + both closed & open yield readout
  const mx::array enc1 = mx::zeros({cfg.encoder_dim}, mx::float32);
  const mx::array u1 =
      mx::reshape(heads_.ProjectUser(mx::reshape(enc1, {1, cfg.encoder_dim})),
                  {1, 1, cfg.backbone.hidden_size});
  const mx::array t1 = thinker_.EmbedTokenIds({cfg.pad_token_id});
  const mx::array c1 = mx::array({true}, {1, 1}, mx::bool_);
  mx::array f_step = mx::zeros({1}, thinker_.dtype());
  if (options_.fast_fusion_cache) {
    f_step = heads_.FuseCached(t1, u1, c1, fuse_cache);
  } else {
    auto [fs, ps] = heads_.Fuse(t1, u1, c1, fuse_hist);
    f_step = fs;
    fuse_hist = ps;
  }
  auto f1 = thinker_.ForwardLast(f_step, caches, true);
  const mx::array tok1 = mx::argmax(f1.last_logits, -1);
  mx::array yl_closed = mx::zeros({}, mx::float32);
  mx::array yl_open = mx::zeros({}, mx::float32);
  if (options_.fast_fusion_cache) {
    yl_closed =
        heads_.ReadoutYieldLogitCached(f1.last_hidden, enc1, yield_cache, false,
                                       cfg.decode_preset.yield_readout);
    yl_open =
        heads_.ReadoutYieldLogitCached(f1.last_hidden, enc1, yield_cache, true,
                                       cfg.decode_preset.yield_readout);
  } else {
    auto [yc, yh1] =
        heads_.ReadoutYieldLogit(f1.last_hidden, enc1, yield_hist, false,
                                 cfg.decode_preset.yield_readout);
    auto [yo, yh2] = heads_.ReadoutYieldLogit(f1.last_hidden, enc1, yh1, true,
                                              cfg.decode_preset.yield_readout);
    yl_closed = yc;
    yl_open = yo;
  }

  // 3) Header burst FuseOpenText + multi-token extend ForwardLast +
  //    custom ArgmaxLogits / ControlLogits / ForwardWithCheckpoint1 warmup!
  const mx::array hdr_emb = thinker_.EmbedTokenIds(header_ids_);
  mx::array fused_hdr = options_.fast_fusion_cache
                            ? heads_.FuseOpenTextCached(hdr_emb, fuse_cache)
                            : heads_.FuseOpenText(hdr_emb, fuse_hist).fused;
  auto f_hdr = thinker_.ForwardLast(fused_hdr, caches, false);
  const mx::array tok_hdr =
      thinker_.ArgmaxLogits(f_hdr.last_hidden, cfg.pad_token_id,
                            -std::numeric_limits<float>::infinity());
  const mx::array ctrl_w = thinker_.ControlLogits(f1.last_hidden);

  std::vector<mx::array> warm_evals = {tok0,    tok1,    yl_closed,
                                       yl_open, tok_hdr, ctrl_w};
  if (options_.spec_header_coprefill || options_.spec_dual_frame) {
    const mx::array pair_emb = mx::concatenate({f_step, f_step}, 1);
    auto ck = thinker_.ForwardWithCheckpoint1(pair_emb, caches);
    warm_evals.push_back(ck.first_hidden);
    warm_evals.push_back(ck.last_hidden);
  }
  mx::eval(warm_evals);
  mx::clear_cache();
}

std::string RenderSystemPromptText(const AmphionLiveConfig &config,
                                   const std::string &mode,
                                   const std::string &language,
                                   const std::string &instructions) {
  const std::string trimmed_inst = Trim(instructions);
  const bool training = (config.prompt_profile == "training");
  std::string base_text;
  if (mode == "qa") {
    base_text = (language == "zh")
                    ? std::string(kQaPromptZh)
                    : config.frontend_contract.value(
                          "qa_system_prompt",
                          std::string("You are a helpful voice assistant. You "
                                      "talk with the user by voice and answer "
                                      "their questions directly."));
  } else if (language == "zh") {
    base_text = training ? std::string(kTrainingCodingPromptZh)
                         : std::string(kDelegationPromptZh);
  } else if (!trimmed_inst.empty() || training) {
    base_text = config.frontend_contract.value(
        "system_prompt", std::string(kDelegationPromptEn));
  } else {
    base_text = std::string(kDelegationPromptEn);
  }

  std::string full_sys = base_text;
  if (!trimmed_inst.empty()) {
    full_sys =
        full_sys.empty() ? trimmed_inst : (full_sys + "\n\n" + trimmed_inst);
  }
  std::string rendered;
  if (mode != "qa") {
    const bool include_memory = training && trimmed_inst.empty();
    const bool apply_override = !training;
    const std::string tools_block = RenderToolsBlock(
        config.frontend_contract, include_memory, apply_override);
    if (!tools_block.empty()) {
      rendered += "<|im_start|>system\n" + tools_block + "<|im_end|>";
    }
  }
  rendered += "<|im_start|>system\n" + full_sys + "<|im_end|>";
  return rendered;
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

AmphionLiveSession::AmphionLiveSession(const AmphionLiveEngine &engine)
    : engine_(engine), preset_(engine.config().decode_preset),
      previous_token_id_(engine.config().pad_token_id) {}

void AmphionLiveSession::AppendFusionHistory(const mx::array &projected) {
  const int max_hist = engine_.heads().fusion_history_frames();
  if (max_hist <= 0) {
    fusion_history_.reset();
    return;
  }
  if (!fusion_history_.has_value()) {
    const int len = projected.shape(1);
    const int start = std::max(0, len - max_hist);
    fusion_history_ =
        mx::slice(projected, {0, start, 0}, {1, len, projected.shape(2)});
  } else {
    const mx::array combined =
        mx::concatenate({*fusion_history_, projected}, 1);
    const int len = combined.shape(1);
    const int start = std::max(0, len - max_hist);
    fusion_history_ =
        mx::slice(combined, {0, start, 0}, {1, len, combined.shape(2)});
  }
}

double
AmphionLiveSession::Start(const std::string &mode, const std::string &language,
                          const std::string &instructions,
                          const std::optional<DecodePreset> &preset_override) {
  const auto t0 = std::chrono::steady_clock::now();
  engine_.TouchGpuClock();
  preset_ = preset_override.value_or(engine_.config().decode_preset);
  perception_state_ = engine_.perception().NewSession();
  caches_ = engine_.thinker().NewCaches();

  position_count_ = 0;
  frame_index_ = 0;
  previous_token_id_ = engine_.config().pad_token_id;
  yield_consumed_ = false;
  is_open_ = false;
  in_header_ = false;
  reply_counter_ = 0;
  active_reply_.reset();
  fusion_history_.reset();
  yield_audio_history_.reset();
  fusion_kv_cache_ = engine_.heads().NewFusionCache();
  yield_kv_cache_ = engine_.heads().NewYieldCache();
  pending_inserts_.clear();
  block_listening_.clear();
  block_talking_over_.clear();
  last_voice_frame_.reset();
  answered_ = true;
  recent_yield_probs_.clear();
  yield_pending_ = false;
  last_confirmed_speech_.reset();
  recent_users_.clear();
  pending_barge_frames_.clear();
  pending_replay_users_.clear();
  is_idle_paused_ = false;
  quiet_frames_since_reply_ = 0;
  talker_speaking_ = false;
  yielded_reply_ids_.clear();
  spec_next_.reset();

  const std::string resolved_mode =
      mode.empty() ? engine_.options().default_mode : mode;
  const std::string resolved_lang =
      language.empty() ? engine_.options().default_language : language;
  const std::vector<int> sys_ids =
      engine_.BuildSystemTokenIds(resolved_mode, resolved_lang, instructions);

  // Fuse system prefix with zero user embeddings & is_closed_slot=false
  const mx::array sys_emb = engine_.thinker().EmbedTokenIds(sys_ids);
  const mx::array zero_user = mx::zeros_like(sys_emb);
  const mx::array open_mask =
      mx::zeros({1, static_cast<int>(sys_ids.size())}, mx::bool_);
  mx::array fused_sys = mx::zeros({1}, engine_.thinker().dtype());
  if (engine_.options().fast_fusion_cache) {
    fused_sys = engine_.heads().FuseCached(sys_emb, zero_user, open_mask,
                                           fusion_kv_cache_);
  } else {
    auto [fs, proj_sys] =
        engine_.heads().Fuse(sys_emb, zero_user, open_mask, std::nullopt);
    fused_sys = std::move(fs);
    AppendFusionHistory(proj_sys);
  }

  // Prefill Thinker caches with system prompt (no logits needed yet!)
  auto prefill_res = engine_.thinker().ForwardLast(fused_sys, caches_,
                                                   /*compute_logits=*/false);
  mx::eval(prefill_res.last_hidden);
  if (fusion_history_.has_value()) {
    mx::eval(*fusion_history_);
  }
  if (engine_.options().fast_fusion_cache) {
    std::vector<mx::array> kv_eval;
    for (const auto &k : fusion_kv_cache_.keys) {
      if (k.has_value())
        kv_eval.push_back(*k);
    }
    for (const auto &v : fusion_kv_cache_.values) {
      if (v.has_value())
        kv_eval.push_back(*v);
    }
    if (!kv_eval.empty())
      mx::eval(kv_eval);
  }
  position_count_ = static_cast<int>(sys_ids.size());
  return ElapsedMs(t0);
}

bool AmphionLiveSession::InsertMessage(const std::string &role,
                                       const std::string &text) {
  const std::vector<int> ids = engine_.BuildMessageTokenIds(role, text);
  const int burst_reserve =
      static_cast<int>(engine_.header_ids().size()) + kDefaultMaxToolTokens + 4;
  int pending_len = 0;
  for (const auto &m : pending_inserts_) {
    pending_len += static_cast<int>(m.size());
  }
  const int remaining =
      engine_.options().max_context_tokens - position_count_ - pending_len -
      static_cast<int>(pending_replay_users_.size()) - 1 - burst_reserve;
  if (role == "tool" && static_cast<int>(ids.size()) > remaining) {
    return false;
  }
  pending_inserts_.push_back(ids);
  is_idle_paused_ = false;
  quiet_frames_since_reply_ = 0;
  return true;
}

void AmphionLiveSession::UpdateTalkerSpeaking(bool speaking,
                                              std::optional<int> reply_id) {
  if (!speaking && reply_id.has_value() && active_reply_.has_value() &&
      *reply_id != active_reply_->reply_id) {
    return;
  }
  talker_speaking_ = speaking;
  if (!talker_speaking_ && active_reply_.has_value() &&
      active_reply_->text_finished) {
    active_reply_.reset();
  }
}

bool AmphionLiveSession::IsReplySpeaking() const {
  return active_reply_.has_value() &&
         yielded_reply_ids_.count(active_reply_->reply_id) == 0 &&
         !active_reply_->speech_pending &&
         (talker_speaking_ || !active_reply_->text_finished);
}

bool AmphionLiveSession::IsSpeechAt(int block_index, bool over_reply) const {
  if (block_index < 0 ||
      block_index >= static_cast<int>(block_listening_.size())) {
    return false;
  }
  return over_reply ? block_talking_over_[static_cast<size_t>(block_index)]
                    : block_listening_[static_cast<size_t>(block_index)];
}

bool AmphionLiveSession::IsBiasOpen(int frame_idx) {
  if (IsSpeechAt(frame_idx - engine_.config().user_frame_lag, false)) {
    last_voice_frame_ = frame_idx;
    answered_ = false;
  }
  if (answered_ || !last_voice_frame_.has_value()) {
    return false;
  }
  const int since = frame_idx - *last_voice_frame_;
  return since >= preset_.bias_window_start_frames &&
         since <= preset_.bias_window_end_frames;
}

bool AmphionLiveSession::IsHeaderSpecWindow(int frame_idx) const {
  if (answered_ || !last_voice_frame_.has_value()) {
    return false;
  }
  const int since = frame_idx - *last_voice_frame_;
  // Start speculative T=6 header co-prefill after 5 quiet frames (400 ms) so
  // intra-utterance pauses keep T=2 dual-frame speed while both early confident
  // replies (delegation blk 40) and bias-window replies avoid double-forward!
  return since >= 5 && since <= preset_.bias_window_end_frames;
}

int AmphionLiveSession::UserSpeechRun(int frame_idx, int min_frames) const {
  int block_idx = frame_idx - engine_.config().user_frame_lag;
  int speech_run = 0;
  int quiet_run = 0;
  while (block_idx >= 0 &&
         block_idx < static_cast<int>(block_listening_.size()) &&
         speech_run < min_frames) {
    if (IsSpeechAt(block_idx, true)) {
      ++speech_run;
      quiet_run = 0;
    } else {
      ++quiet_run;
      if (quiet_run > kUserRunQuietToleranceFrames) {
        break;
      }
    }
    --block_idx;
  }
  return speech_run;
}

std::vector<mx::array>
AmphionLiveSession::CollectBargeFrames(int frame_idx) const {
  if (!preset_.replay_barge_in || !active_reply_.has_value()) {
    return {};
  }
  std::optional<int> onset;
  int quiet_frames = 0;
  const int earliest =
      std::max(active_reply_->start_frame,
               frame_idx - static_cast<int>(kRecentUserHistoryFrames) + 1);
  for (int scan = frame_idx; scan >= earliest; --scan) {
    if (IsSpeechAt(scan - engine_.config().user_frame_lag, true)) {
      onset = scan;
      quiet_frames = 0;
    } else {
      ++quiet_frames;
      if (quiet_frames > kBargeInQuietToleranceFrames && onset.has_value()) {
        break;
      }
    }
  }
  if (!onset.has_value()) {
    return {};
  }
  std::vector<mx::array> frames;
  for (const auto &rec : recent_users_) {
    if (rec.frame_index >= *onset && rec.frame_index <= frame_idx &&
        !rec.was_closed) {
      frames.push_back(rec.user_embedding);
    }
  }
  if (static_cast<int>(frames.size()) > kDefaultReplayMaxFrames) {
    frames.erase(frames.begin(), frames.end() - kDefaultReplayMaxFrames);
  }
  return frames;
}

bool AmphionLiveSession::AdvanceYieldDecision(float yield_prob, bool speaking,
                                              bool consumed, int user_run) {
  const int window = std::max(1, preset_.yield_window);
  if (!consumed && speaking) {
    recent_yield_probs_.push_back(yield_prob);
    if (static_cast<int>(recent_yield_probs_.size()) > window) {
      recent_yield_probs_.erase(recent_yield_probs_.begin(),
                                recent_yield_probs_.end() - window);
    }
  } else {
    recent_yield_probs_.clear();
  }
  double keep = 1.0;
  for (float p : recent_yield_probs_) {
    keep *= (1.0 - static_cast<double>(p));
  }
  const double score = 1.0 - keep;
  bool fires = !recent_yield_probs_.empty() &&
               score >= static_cast<double>(preset_.yield_threshold);

  const int min_speech = preset_.min_user_speech_frames;
  if (min_speech > 0) {
    bool confirmed = user_run >= min_speech;
    const int grace = preset_.yield_speech_grace_frames;
    if (grace > 0) {
      if (!speaking || consumed) {
        last_confirmed_speech_.reset();
      } else if (confirmed && active_reply_.has_value()) {
        last_confirmed_speech_ = {active_reply_->reply_id, frame_index_};
      } else if (fires && last_confirmed_speech_.has_value() &&
                 active_reply_.has_value()) {
        const auto [rec_reply, rec_frame] = *last_confirmed_speech_;
        confirmed =
            (rec_reply == active_reply_->reply_id &&
             frame_index_ - rec_frame > 0 && frame_index_ - rec_frame <= grace);
      }
    }
    if (!speaking || consumed) {
      yield_pending_ = false;
    } else if (fires || yield_pending_) {
      if (confirmed) {
        fires = true;
        yield_pending_ = false;
      } else {
        fires = false;
        yield_pending_ = user_run > 0;
      }
    }
  }
  return fires;
}

std::pair<std::string, std::string>
AmphionLiveSession::AdvanceReplyText(ActiveReply &reply) const {
  const std::string full =
      engine_.tokenizer().Decode(reply.token_ids, /*skip_special_tokens=*/true);
  static const std::string kRepl = "\xEF\xBF\xBD";
  const bool ends_with_repl =
      full.size() >= kRepl.size() &&
      full.compare(full.size() - kRepl.size(), kRepl.size(), kRepl) == 0;
  if (full.size() > reply.sent_bytes && !ends_with_repl) {
    std::string delta = full.substr(reply.sent_bytes);
    reply.sent_bytes = full.size();
    return {std::move(delta), full};
  }
  return {"", full};
}

AmphionLiveSession::ActiveReply &
AmphionLiveSession::OpenNewReply(FrameResult &res) {
  if (active_reply_.has_value() && !active_reply_->text_finished) {
    res.previous_reply_finished = true;
    res.previous_reply_done_reason = "next_reply";
    res.previous_reply_text = engine_.tokenizer().Decode(
        active_reply_->token_ids, /*skip_special_tokens=*/true);
  }
  ++reply_counter_;
  answered_ = true;
  ActiveReply nr;
  nr.reply_id = reply_counter_;
  nr.start_frame = res.frame_index;
  active_reply_ = std::move(nr);
  res.reply_id = active_reply_->reply_id;
  res.reply_started = true;
  return *active_reply_;
}

void AmphionLiveSession::FinalizeFrameTransition(FrameResult &res,
                                                 int final_token_id) {
  const auto &cfg = engine_.config();
  if (res.yield_fired) {
    pending_barge_frames_ = CollectBargeFrames(res.frame_index);
    if (active_reply_.has_value()) {
      yielded_reply_ids_.insert(active_reply_->reply_id);
      res.reply_id = active_reply_->reply_id;
      res.reply_finished = true;
      res.reply_done_reason = "yield";
      res.reply_text = engine_.tokenizer().Decode(active_reply_->token_ids,
                                                  /*skip_special_tokens=*/true);
      active_reply_.reset();
      talker_speaking_ = false;
    }
  } else if (engine_.header_tail().empty()) {
    if (final_token_id == cfg.im_start_token_id) {
      in_header_ = true;
    } else if (in_header_ && final_token_id == engine_.header_ids().back()) {
      in_header_ = false;
      (void)OpenNewReply(res);
    }
  }
  previous_token_id_ = final_token_id;
  yield_consumed_ = res.yield_fired;
  ++frame_index_;
}

bool AmphionLiveSession::TrySpeculativeToolDraft(const std::vector<int> &draft,
                                                 std::vector<int> &tool_tokens,
                                                 int &next_in) {
  if (!engine_.options().spec_tool_xml ||
      !engine_.options().fast_fusion_cache || draft.size() < 2 ||
      draft[0] != next_in) {
    return false;
  }
  // Snapshot caches & fusion KV before speculative batched pass (O(1) refcopy)
  const auto caches_snap = caches_;
  const auto fuse_snap = fusion_kv_cache_;

  const mx::array draft_emb = engine_.thinker().EmbedTokenIds(draft);
  const mx::array fused_draft =
      engine_.heads().FuseOpenTextCached(draft_emb, fusion_kv_cache_);
  const mx::array all_h =
      engine_.thinker().ForwardAllHidden(fused_draft, caches_);
  const mx::array preds_arr = engine_.thinker().ArgmaxLogitsBatch(all_h);
  mx::eval(preds_arr);
  const int *preds = preds_arr.data<int>();

  const size_t n = draft.size();
  size_t match_end = 0;
  while (match_end + 1 < n && preds[match_end] == draft[match_end + 1]) {
    ++match_end;
  }

  if (match_end + 1 == n) {
    // 100% of speculative draft accepted!
    for (size_t i = 1; i < n; ++i) {
      tool_tokens.push_back(draft[i]);
    }
    position_count_ += static_cast<int>(n);
    next_in = preds[n - 1];
    return true;
  }

  // Partial match (0..match_end): rollback to snapshot and commit ONLY the
  // accepted prefix draft[0..match_end] in 1 clean pass!
  caches_ = caches_snap;
  fusion_kv_cache_ = fuse_snap;
  std::vector<int> accepted(draft.begin(),
                            draft.begin() +
                                static_cast<std::ptrdiff_t>(match_end + 1));
  const mx::array acc_emb = engine_.thinker().EmbedTokenIds(accepted);
  const mx::array fused_acc =
      engine_.heads().FuseOpenTextCached(acc_emb, fusion_kv_cache_);
  auto acc_fwd = engine_.thinker().ForwardLast(fused_acc, caches_, false);
  mx::eval(acc_fwd.last_hidden);
  for (size_t i = 1; i <= match_end; ++i) {
    tool_tokens.push_back(draft[i]);
  }
  position_count_ += static_cast<int>(match_end + 1);
  next_in = preds[match_end];
  return true;
}

void AmphionLiveSession::RunToolBurst(FrameResult &res, int opening_token_id) {
  const auto &cfg = engine_.config();
  std::vector<int> tool_tokens = {opening_token_id};
  int next_in = opening_token_id;
  bool tried_prefix = false;
  bool tried_suffix = false;
  const auto &prefix_draft = engine_.tool_delegate_prefix_ids();
  const auto &suffix_draft = engine_.tool_close_suffix_ids();

  auto finish_tool_call = [&](bool already_fed_close_tok) {
    const std::string raw =
        engine_.tokenizer().Decode(tool_tokens, /*skip_special_tokens=*/false);
    std::string err;
    const auto parsed = ParseToolCallXml(raw, &err);
    if (!parsed.has_value()) {
      res.tool_call_error = err + " raw=[" + raw + "]";
      FinalizeFrameTransition(res, cfg.pad_token_id);
      return;
    }
    if (!(parsed->name == "memory" && engine_.suppress_memory_calls())) {
      res.tool_calls.push_back(*parsed);
    }
    const bool close_tool_msg =
        cfg.fused_call_after_reply &&
        (!active_reply_.has_value() || !active_reply_->token_ids.empty() ||
         active_reply_->text_finished);
    if (close_tool_msg) {
      if (!already_fed_close_tok) {
        const mx::array close_emb =
            engine_.thinker().EmbedTokenIds({cfg.tool_close_token_id});
        mx::array close_step = mx::zeros({1}, engine_.thinker().dtype());
        if (engine_.options().fast_fusion_cache) {
          close_step =
              engine_.heads().FuseOpenTextCached(close_emb, fusion_kv_cache_);
        } else {
          const auto close_fused =
              engine_.heads().FuseOpenText(close_emb, fusion_history_);
          fusion_history_ = close_fused.history;
          close_step = close_fused.fused;
        }
        auto close_fwd =
            engine_.thinker().ForwardLast(close_step, caches_,
                                          /*compute_logits=*/false);
        mx::eval(close_fwd.last_hidden);
        ++position_count_;
      }
      is_open_ = false;
      FinalizeFrameTransition(res, cfg.im_end_token_id);
      return;
    }
    FinalizeFrameTransition(res, cfg.tool_close_token_id);
  };

  while (true) {
    int tok = -1;
    // 1) Lossless structural XML prefix speculation:
    //    `<tool_call><function=delegate><parameter=text` (8 tokens in 1 pass!)
    if (!tried_prefix && !prefix_draft.empty() && next_in == prefix_draft[0]) {
      tried_prefix = true;
      if (TrySpeculativeToolDraft(prefix_draft, tool_tokens, next_in)) {
        tok = next_in;
      }
    }
    // 2) Lossless structural XML suffix speculation when `</` (or BPE-merged
    //    token ending in `</`, such as `.</` = 3786!) appears:
    //    `</parameter></function></tool_call>` (5-6 tokens in 1 pass!)
    if (tok < 0 && !tried_suffix && suffix_draft.size() >= 2) {
      bool matches_close_start = (next_in == suffix_draft[0]);
      if (!matches_close_start && next_in >= 0) {
        const std::string piece = engine_.tokenizer().Decode(
            {next_in}, /*skip_special_tokens=*/false);
        if (piece.size() >= 2 &&
            piece.compare(piece.size() - 2, 2, "</") == 0) {
          matches_close_start = true;
        }
      }
      if (matches_close_start) {
        tried_suffix = true;
        const bool close_tool_msg =
            cfg.fused_call_after_reply &&
            (!active_reply_.has_value() || !active_reply_->token_ids.empty() ||
             active_reply_->text_finished);
        std::vector<int> s_draft;
        s_draft.reserve(suffix_draft.size());
        s_draft.push_back(next_in);
        const size_t tail_end =
            close_tool_msg ? suffix_draft.size() : (suffix_draft.size() - 1);
        for (size_t i = 1; i < tail_end; ++i) {
          s_draft.push_back(suffix_draft[i]);
        }
        const size_t before_sz = tool_tokens.size();
        if (TrySpeculativeToolDraft(s_draft, tool_tokens, next_in)) {
          if (close_tool_msg &&
              tool_tokens.size() == before_sz + s_draft.size() - 1 &&
              tool_tokens.back() == cfg.tool_close_token_id) {
            finish_tool_call(/*already_fed_close_tok=*/true);
            return;
          }
          tok = next_in;
        }
      }
    }

    if (tok < 0) {
      const mx::array emb = engine_.thinker().EmbedTokenIds({next_in});
      mx::array fused_step = mx::zeros({1}, engine_.thinker().dtype());
      if (engine_.options().fast_fusion_cache) {
        fused_step = engine_.heads().FuseOpenTextCached(emb, fusion_kv_cache_);
      } else {
        const auto open_fused =
            engine_.heads().FuseOpenText(emb, fusion_history_);
        fusion_history_ = open_fused.history;
        fused_step = open_fused.fused;
      }
      const auto fwd =
          engine_.thinker().ForwardLast(fused_step, caches_, false);
      ++position_count_;
      const mx::array tok_arr = engine_.thinker().ArgmaxLogits(fwd.last_hidden);
      mx::eval(tok_arr);
      tok = tok_arr.item<int>();
    }

    if (tok == cfg.pad_token_id || tok == cfg.im_start_token_id ||
        tok == cfg.im_end_token_id || tok == cfg.tool_open_token_id) {
      res.tool_call_error =
          "Invalid generated tool call: unexpected control boundary (tok=" +
          std::to_string(tok) + " n=" + std::to_string(tool_tokens.size()) +
          " raw=[" +
          engine_.tokenizer().Decode(tool_tokens,
                                     /*skip_special_tokens=*/false) +
          "])";
      FinalizeFrameTransition(res, cfg.pad_token_id);
      return;
    }
    tool_tokens.push_back(tok);
    if (tok == cfg.tool_close_token_id) {
      finish_tool_call(/*already_fed_close_tok=*/false);
      return;
    }
    if (static_cast<int>(tool_tokens.size()) >= kDefaultMaxToolTokens) {
      res.tool_call_error = "Invalid generated tool call: exceeded max tokens";
      FinalizeFrameTransition(res, cfg.pad_token_id);
      return;
    }
    next_in = tok;
  }
}

void AmphionLiveSession::EmitFirstDecisionToken(FrameResult &res,
                                                int first_tok) {
  const auto &cfg = engine_.config();
  in_header_ = false;
  const bool is_tool_only =
      (first_tok == cfg.tool_open_token_id && cfg.fused_call_after_reply);
  if (is_tool_only) {
    RunToolBurst(res, first_tok);
    return;
  }

  ActiveReply &reply = OpenNewReply(res);
  if (first_tok == cfg.im_end_token_id) {
    reply.text_finished = true;
    res.reply_finished = true;
    res.reply_done_reason = "eos";
    res.reply_text = "";
    active_reply_.reset();
    FinalizeFrameTransition(res, first_tok);
  } else if (first_tok == cfg.tool_open_token_id) {
    RunToolBurst(res, first_tok);
  } else {
    reply.speech_pending = false;
    reply.token_ids.push_back(first_tok);
    auto [delta, full] = AdvanceReplyText(reply);
    res.reply_text_delta = std::move(delta);
    res.reply_text = std::move(full);
    FinalizeFrameTransition(res, first_tok);
  }
}

void AmphionLiveSession::RunHeaderAndDecisionBurst(FrameResult &res) {
  const auto &cfg = engine_.config();
  const auto &tail = engine_.header_tail();

  std::vector<int> burst_ids;
  burst_ids.reserve(1 + tail.size());
  burst_ids.push_back(cfg.im_start_token_id);
  burst_ids.insert(burst_ids.end(), tail.begin(), tail.end());

  const mx::array burst_emb = engine_.thinker().EmbedTokenIds(burst_ids);
  mx::array fused_burst_arr = mx::zeros({1}, engine_.thinker().dtype());
  if (engine_.options().fast_fusion_cache) {
    fused_burst_arr =
        engine_.heads().FuseOpenTextCached(burst_emb, fusion_kv_cache_);
  } else {
    const auto fused_burst =
        engine_.heads().FuseOpenText(burst_emb, fusion_history_);
    fusion_history_ = fused_burst.history;
    fused_burst_arr = fused_burst.fused;
  }

  is_open_ = true;
  in_header_ = true;

  if (!engine_.decision_with_word()) {
    const int feed_len = static_cast<int>(burst_ids.size()) - 1;
    const mx::array feed_emb = mx::slice(
        fused_burst_arr, {0, 0, 0}, {1, feed_len, fused_burst_arr.shape(2)});
    auto fwd = engine_.thinker().ForwardLast(feed_emb, caches_, false);
    mx::eval(fwd.last_hidden);
    position_count_ += feed_len;
    FinalizeFrameTransition(res, tail.back());
    return;
  }

  const auto fwd =
      engine_.thinker().ForwardLast(fused_burst_arr, caches_, false);
  position_count_ += static_cast<int>(burst_ids.size());

  const mx::array first_tok_arr =
      engine_.thinker().ArgmaxLogits(fwd.last_hidden, cfg.pad_token_id,
                                     -std::numeric_limits<float>::infinity());
  mx::eval(first_tok_arr);
  const int first_tok = first_tok_arr.item<int>();
  EmitFirstDecisionToken(res, first_tok);
}

bool AmphionLiveSession::WillSubBlockTriggerEncoder(int sample_count) const {
  return engine_.perception().WillSubBlockTriggerEncoder(perception_state_,
                                                         sample_count);
}

void AmphionLiveSession::FeedAudioSubBlock(const float *samples,
                                           int sample_count) {
  (void)engine_.perception().FeedAudioSubBlock(perception_state_, samples,
                                               sample_count);
}

FrameResult AmphionLiveSession::StepBufferedBlock(const float *block_samples,
                                                  int block_sample_count,
                                                  bool eos) {
  const auto t_total = std::chrono::steady_clock::now();
  engine_.TouchGpuClock();
  const PerceptionOutput perc = engine_.perception().FinalizeBufferedBlock(
      perception_state_, block_samples, block_sample_count);
  return StepFrameCore(perc, eos, t_total);
}

FrameResult AmphionLiveSession::StepBlock(const float *samples,
                                          int sample_count, bool eos) {
  const auto t_total = std::chrono::steady_clock::now();
  engine_.TouchGpuClock();
  const PerceptionOutput perc =
      engine_.perception().StepBlock(perception_state_, samples, sample_count);
  return StepFrameCore(perc, eos, t_total);
}

FrameResult AmphionLiveSession::StepFrameCore(
    const PerceptionOutput &perc, bool eos,
    std::chrono::steady_clock::time_point t_total) {
  FrameResult res;
  res.timing.vad_ms = perc.vad_ms;
  res.timing.mel_ms = perc.mel_ms;
  res.timing.encoder_ms = perc.encoder_ms;

  block_listening_.push_back(perc.is_listening_speech);
  block_talking_over_.push_back(perc.is_talking_over_speech);

  if (!perc.encoder_frame.has_value()) {
    if (eos && active_reply_.has_value()) {
      res.reply_id = active_reply_->reply_id;
      res.reply_finished = true;
      res.reply_done_reason = "session_end";
      res.reply_text =
          engine_.tokenizer().Decode(active_reply_->token_ids, true);
      active_reply_.reset();
    }
    res.timing.total_ms = ElapsedMs(t_total);
    return res;
  }

  // Idle pause check
  const bool can_pause = engine_.options().idle_pause &&
                         !active_reply_.has_value() && !is_open_ &&
                         !in_header_ && pending_inserts_.empty() &&
                         !yield_consumed_ && pending_replay_users_.empty();
  if (can_pause) {
    if (perc.is_listening_speech) {
      is_idle_paused_ = false;
      quiet_frames_since_reply_ = 0;
    } else {
      ++quiet_frames_since_reply_;
      if (quiet_frames_since_reply_ > kIdlePauseQuietFrames) {
        spec_next_.reset();
        is_idle_paused_ = true;
        res.idle_paused = true;
        res.frame_index = frame_index_++;
        res.timing.total_ms = ElapsedMs(t_total);
        return res;
      }
    }
  } else {
    is_idle_paused_ = false;
    quiet_frames_since_reply_ = 0;
  }

  res.has_frame = true;
  res.frame_index = frame_index_;
  const auto &cfg = engine_.config();
  const auto &opts = engine_.options();
  const mx::array &encoder_frame = *perc.encoder_frame; // [1024]

  // Helper to resolve 3-row closed-slot control logits into an exact token ID.
  // Theorem: when pad_logit + bias >= max(im_start_logit, tool_open_logit),
  // full-vocab argmax CANNOT be im_start or tool_open, and closed-slot fusion
  // discards text_embeddings — so returning pad_token_id is 100% bit-exact!
  auto resolve_closed_control = [&](const mx::array &ctrl_arr,
                                    const mx::array &hidden_1h, bool bias_open,
                                    bool skip_full_verify) -> int {
    const float *c = ctrl_arr.data<float>();
    const float pad_bias = bias_open ? preset_.start_pad_bias : 0.0f;
    const float pad_v = c[0] + pad_bias;
    const float im_v = c[1];
    const float tool_v = c[2];
    if (pad_v >= im_v && pad_v >= tool_v) {
      return cfg.pad_token_id;
    }
    if (skip_full_verify) {
      return (im_v >= tool_v) ? cfg.im_start_token_id : cfg.tool_open_token_id;
    }
    const mx::array exact_tok = engine_.thinker().ArgmaxLogits(
        hidden_1h, bias_open ? cfg.pad_token_id : -1, pad_bias);
    mx::eval(exact_tok);
    return exact_tok.item<int>();
  };

  // Path 0: dual-frame speculative lookahead hit (odd closed frame in ~1.8 ms).
  const bool clean_closed = !is_open_ && !in_header_ &&
                            !active_reply_.has_value() && !yield_consumed_ &&
                            pending_replay_users_.empty() &&
                            pending_inserts_.empty();
  if (spec_next_.has_value() &&
      spec_next_->expected_frame_index == res.frame_index && clean_closed) {
    SpecNextFrame hit = std::move(*spec_next_);
    spec_next_.reset();

    const auto t_yld = std::chrono::steady_clock::now();
    caches_ = std::move(hit.caches_after);
    fusion_kv_cache_ = std::move(hit.fusion_cache_after);
    ++position_count_;
    if (preset_.replay_barge_in) {
      recent_users_.push_back({res.frame_index, hit.user_embedding, true});
      while (recent_users_.size() > kRecentUserHistoryFrames) {
        recent_users_.pop_front();
      }
    }

    const bool bias_open = IsBiasOpen(res.frame_index);
    const mx::array ctrl_arr = engine_.thinker().ControlLogits(hit.hidden);
    const mx::array y_logit = engine_.heads().ReadoutYieldLogitCached(
        hit.hidden, encoder_frame, yield_kv_cache_,
        /*text_frame=*/false, preset_.yield_readout);
    const mx::array y_prob_arr = mx::sigmoid(y_logit);
    mx::eval({ctrl_arr, y_prob_arr});

    const float yield_prob = y_prob_arr.item<float>();
    const int sampled_tok = resolve_closed_control(
        ctrl_arr, hit.hidden, bias_open, /*skip_full_verify=*/false);
    res.timing.yield_ms = ElapsedMs(t_yld);
    res.sampled_token_id = sampled_tok;
    res.yield_prob = yield_prob;

    const auto t_burst = std::chrono::steady_clock::now();
    res.yield_fired = AdvanceYieldDecision(yield_prob, false, false, 0);
    if (!engine_.header_tail().empty() &&
        sampled_tok == cfg.im_start_token_id) {
      RunHeaderAndDecisionBurst(res);
    } else if (sampled_tok == cfg.tool_open_token_id) {
      RunToolBurst(res, cfg.tool_open_token_id);
    } else {
      FinalizeFrameTransition(res, sampled_tok);
    }
    res.timing.burst_ms = ElapsedMs(t_burst);
    res.timing.total_ms = ElapsedMs(t_total);
    return res;
  }
  spec_next_.reset();

  // Check bias_open BEFORE entering Path 1 / Path 2 (advances last_voice_frame_
  // identically to the standard path!).
  const bool bias_open_now = IsBiasOpen(res.frame_index);
  const bool header_spec_now =
      bias_open_now || IsHeaderSpecWindow(res.frame_index);

  // Path 1: speculative T=6 header co-prefill during post-speech reply window.
  if (opts.spec_header_coprefill && opts.fast_fusion_cache && clean_closed &&
      header_spec_now && !engine_.header_tail().empty() &&
      engine_.decision_with_word() &&
      previous_token_id_ != cfg.im_start_token_id) {
    const auto t_fuse = std::chrono::steady_clock::now();
    const mx::array user_emb =
        mx::reshape(engine_.heads().ProjectUser(
                        mx::reshape(encoder_frame, {1, cfg.encoder_dim})),
                    {1, 1, cfg.backbone.hidden_size});
    const mx::array slot_text_emb =
        engine_.thinker().EmbedTokenIds({previous_token_id_});
    const mx::array closed_flag = mx::array({true}, {1, 1}, mx::bool_);
    const mx::array fused_slot = engine_.heads().FuseCached(
        slot_text_emb, user_emb, closed_flag, fusion_kv_cache_);
    BandedWindowCache fuse_at_1 = fusion_kv_cache_;
    const mx::array hdr_emb =
        engine_.thinker().EmbedTokenIds(engine_.header_ids());
    const mx::array fused_hdr =
        engine_.heads().FuseOpenTextCached(hdr_emb, fusion_kv_cache_);
    const mx::array joint_emb = mx::concatenate({fused_slot, fused_hdr}, 1);
    res.timing.fusion_ms = ElapsedMs(t_fuse);

    if (preset_.replay_barge_in) {
      recent_users_.push_back({res.frame_index, user_emb, true});
      while (recent_users_.size() > kRecentUserHistoryFrames) {
        recent_users_.pop_front();
      }
    }

    const auto t_bb = std::chrono::steady_clock::now();
    auto ckpt = engine_.thinker().ForwardWithCheckpoint1(joint_emb, caches_);
    const mx::array ctrl_arr =
        engine_.thinker().ControlLogits(ckpt.first_hidden);
    res.timing.backbone_ms = ElapsedMs(t_bb);

    const auto t_yld = std::chrono::steady_clock::now();
    const mx::array y_logit = engine_.heads().ReadoutYieldLogitCached(
        ckpt.first_hidden, encoder_frame, yield_kv_cache_,
        /*text_frame=*/false, preset_.yield_readout);
    const mx::array y_prob_arr = mx::sigmoid(y_logit);
    // Evaluate control logits, yield prob, and last_hidden (materializes T=6
    // caches)
    mx::eval({ctrl_arr, y_prob_arr, ckpt.last_hidden});
    const float yield_prob = y_prob_arr.item<float>();
    const int sampled_tok = resolve_closed_control(ctrl_arr, ckpt.first_hidden,
                                                   /*bias_open=*/bias_open_now,
                                                   /*skip_full_verify=*/false);
    res.timing.yield_ms = ElapsedMs(t_yld);
    res.sampled_token_id = sampled_tok;
    res.yield_prob = yield_prob;

    const auto t_burst = std::chrono::steady_clock::now();
    res.yield_fired = AdvanceYieldDecision(yield_prob, false, false, 0);
    if (!res.yield_fired && sampled_tok == cfg.im_start_token_id) {
      // SPECULATIVE HEADER HIT! Caches & fusion KV are ALREADY at t=6!
      position_count_ += static_cast<int>(joint_emb.shape(1));
      is_open_ = true;
      in_header_ = true;
      const mx::array first_tok_arr = engine_.thinker().ArgmaxLogits(
          ckpt.last_hidden, cfg.pad_token_id,
          -std::numeric_limits<float>::infinity());
      mx::eval(first_tok_arr);
      EmitFirstDecisionToken(res, first_tok_arr.item<int>());
    } else {
      // Speculative header rejected: exact rollback to t=1!
      engine_.thinker().RollbackToCheckpoint1(
          caches_, std::move(ckpt.gdn_checkpoint1),
          static_cast<int>(joint_emb.shape(1)));
      fusion_kv_cache_ = std::move(fuse_at_1);
      ++position_count_;
      if (!res.yield_fired && sampled_tok == cfg.tool_open_token_id) {
        RunToolBurst(res, cfg.tool_open_token_id);
      } else {
        FinalizeFrameTransition(res, sampled_tok);
      }
    }
    res.timing.burst_ms = ElapsedMs(t_burst);
    res.timing.total_ms = ElapsedMs(t_total);
    return res;
  }

  // Path 2: T=2 dual-frame closed-slot speculation using the second encoder
  // frame.
  if (opts.spec_dual_frame && opts.fast_fusion_cache && clean_closed &&
      !header_spec_now && !perception_state_.ready_frames.empty() &&
      previous_token_id_ != cfg.im_start_token_id) {
    const auto t_fuse = std::chrono::steady_clock::now();
    const mx::array &next_enc = perception_state_.ready_frames.front();
    const mx::array pair_enc =
        mx::concatenate({mx::reshape(encoder_frame, {1, cfg.encoder_dim}),
                         mx::reshape(next_enc, {1, cfg.encoder_dim})},
                        0);
    const mx::array pair_user = engine_.heads().ProjectUser(pair_enc);
    const mx::array user0 =
        mx::reshape(mx::slice(pair_user, {0, 0}, {1, cfg.backbone.hidden_size}),
                    {1, 1, cfg.backbone.hidden_size});
    const mx::array user1 =
        mx::reshape(mx::slice(pair_user, {1, 0}, {2, cfg.backbone.hidden_size}),
                    {1, 1, cfg.backbone.hidden_size});
    const mx::array pad_emb =
        engine_.thinker().EmbedTokenIds({cfg.pad_token_id});
    const mx::array closed1 = mx::array({true}, {1, 1}, mx::bool_);
    const mx::array fused0 =
        engine_.heads().FuseCached(pad_emb, user0, closed1, fusion_kv_cache_);
    BandedWindowCache fuse_at_1 = fusion_kv_cache_;
    const mx::array fused1 =
        engine_.heads().FuseCached(pad_emb, user1, closed1, fusion_kv_cache_);
    BandedWindowCache fuse_at_2 = fusion_kv_cache_;
    const mx::array joint_emb = mx::concatenate({fused0, fused1}, 1);
    res.timing.fusion_ms = ElapsedMs(t_fuse);

    if (preset_.replay_barge_in) {
      recent_users_.push_back({res.frame_index, user0, true});
      while (recent_users_.size() > kRecentUserHistoryFrames) {
        recent_users_.pop_front();
      }
    }

    const auto t_bb = std::chrono::steady_clock::now();
    auto ckpt = engine_.thinker().ForwardWithCheckpoint1(joint_emb, caches_);
    const mx::array ctrl_arr =
        engine_.thinker().ControlLogits(ckpt.first_hidden);
    res.timing.backbone_ms = ElapsedMs(t_bb);

    const auto t_yld = std::chrono::steady_clock::now();
    const mx::array y_logit = engine_.heads().ReadoutYieldLogitCached(
        ckpt.first_hidden, encoder_frame, yield_kv_cache_,
        /*text_frame=*/false, preset_.yield_readout);
    const mx::array y_prob_arr = mx::sigmoid(y_logit);
    mx::eval({ctrl_arr, y_prob_arr, ckpt.last_hidden});

    // Save caches_at_2 BEFORE rolling `caches_` back to t=1 for safety!
    auto caches_at_2 = caches_;
    engine_.thinker().RollbackToCheckpoint1(caches_,
                                            std::move(ckpt.gdn_checkpoint1), 2);
    fusion_kv_cache_ = std::move(fuse_at_1);
    ++position_count_;

    const float yield_prob = y_prob_arr.item<float>();
    const int sampled_tok =
        resolve_closed_control(ctrl_arr, ckpt.first_hidden, /*bias_open=*/false,
                               /*skip_full_verify=*/false);
    res.timing.yield_ms = ElapsedMs(t_yld);
    res.sampled_token_id = sampled_tok;
    res.yield_prob = yield_prob;

    const auto t_burst = std::chrono::steady_clock::now();
    res.yield_fired = AdvanceYieldDecision(yield_prob, false, false, 0);
    if (!res.yield_fired && sampled_tok != cfg.im_start_token_id &&
        sampled_tok != cfg.tool_open_token_id) {
      spec_next_ = SpecNextFrame{res.frame_index + 1, user1, ckpt.last_hidden,
                                 std::move(caches_at_2), std::move(fuse_at_2)};
      FinalizeFrameTransition(res, sampled_tok);
    } else if (!res.yield_fired && !engine_.header_tail().empty() &&
               sampled_tok == cfg.im_start_token_id) {
      RunHeaderAndDecisionBurst(res);
    } else if (!res.yield_fired && sampled_tok == cfg.tool_open_token_id) {
      RunToolBurst(res, cfg.tool_open_token_id);
    } else {
      FinalizeFrameTransition(res, sampled_tok);
    }
    res.timing.burst_ms = ElapsedMs(t_burst);
    res.timing.total_ms = ElapsedMs(t_total);
    return res;
  }

  // Path 3: standard single-frame path (open speaking, replay, inserts).
  const auto t_fuse = std::chrono::steady_clock::now();
  std::vector<mx::array> input_blocks;

  // 1) Pending barge-in replay frames (closed slots with pad token + user
  // audio)
  if (!pending_replay_users_.empty()) {
    const mx::array replay_users = mx::concatenate(pending_replay_users_, 1);
    const int rlen = replay_users.shape(1);
    const std::vector<int> pads(static_cast<size_t>(rlen), cfg.pad_token_id);
    const mx::array pad_embs = engine_.thinker().EmbedTokenIds(pads);
    const mx::array closed = mx::ones({1, rlen}, mx::bool_);
    if (opts.fast_fusion_cache) {
      input_blocks.push_back(engine_.heads().FuseCached(
          pad_embs, replay_users, closed, fusion_kv_cache_));
    } else {
      const auto [fused_r, proj_r] =
          engine_.heads().Fuse(pad_embs, replay_users, closed, fusion_history_);
      AppendFusionHistory(proj_r);
      input_blocks.push_back(fused_r);
    }
    pending_replay_users_.clear();
  }

  // 2) Pending text/tool inserts (open slots with zero user audio)
  if (!pending_inserts_.empty()) {
    std::vector<int> flat_ids;
    for (const auto &m : pending_inserts_) {
      flat_ids.insert(flat_ids.end(), m.begin(), m.end());
    }
    pending_inserts_.clear();
    const mx::array ins_embs = engine_.thinker().EmbedTokenIds(flat_ids);
    const mx::array zeros = mx::zeros_like(ins_embs);
    const mx::array open =
        mx::zeros({1, static_cast<int>(flat_ids.size())}, mx::bool_);
    if (opts.fast_fusion_cache) {
      input_blocks.push_back(
          engine_.heads().FuseCached(ins_embs, zeros, open, fusion_kv_cache_));
    } else {
      const auto [fused_i, proj_i] =
          engine_.heads().Fuse(ins_embs, zeros, open, fusion_history_);
      AppendFusionHistory(proj_i);
      input_blocks.push_back(fused_i);
    }
  }

  // 3) Current 80 ms frame slot
  const int input_tok = previous_token_id_;
  const bool consumed = yield_consumed_;
  if (input_tok == cfg.im_start_token_id) {
    is_open_ = true;
  }
  const bool is_closed_slot =
      (!(is_open_ || consumed)) || (input_tok == cfg.pad_token_id && !consumed);
  if (input_tok == cfg.im_end_token_id || consumed) {
    is_open_ = false;
  }
  std::vector<mx::array> saved_barge = std::move(pending_barge_frames_);
  pending_barge_frames_.clear();

  const mx::array user_emb =
      mx::reshape(engine_.heads().ProjectUser(
                      mx::reshape(encoder_frame, {1, cfg.encoder_dim})),
                  {1, 1, cfg.backbone.hidden_size});
  const mx::array slot_text_emb =
      consumed ? engine_.heads().ControlEmbedding(kYieldControlSlot)
               : engine_.thinker().EmbedTokenIds({input_tok});
  const mx::array closed_flag = mx::array({is_closed_slot}, {1, 1}, mx::bool_);
  if (opts.fast_fusion_cache) {
    input_blocks.push_back(engine_.heads().FuseCached(
        slot_text_emb, user_emb, closed_flag, fusion_kv_cache_));
  } else {
    const auto [fused_slot, proj_slot] = engine_.heads().Fuse(
        slot_text_emb, user_emb, closed_flag, fusion_history_);
    AppendFusionHistory(proj_slot);
    input_blocks.push_back(fused_slot);
  }

  if (preset_.replay_barge_in) {
    recent_users_.push_back({res.frame_index, user_emb, is_closed_slot});
    while (recent_users_.size() > kRecentUserHistoryFrames) {
      recent_users_.pop_front();
    }
    if (consumed && !saved_barge.empty()) {
      pending_replay_users_ = std::move(saved_barge);
      pending_replay_users_.push_back(user_emb);
    }
  }

  const mx::array step_embeds = input_blocks.size() == 1
                                    ? input_blocks[0]
                                    : mx::concatenate(input_blocks, 1);
  if (!opts.async_eval_pipeline) {
    mx::eval(step_embeds);
  }
  res.timing.fusion_ms = ElapsedMs(t_fuse);

  // Stage 1b: Thinker Backbone forward + exact closed-slot fast lm_head or
  // full ArgmaxLogits (using custom FusedQ4LmHeadArgmax when enabled!).
  const auto t_bb = std::chrono::steady_clock::now();
  const auto fwd = engine_.thinker().ForwardLast(step_embeds, caches_,
                                                 /*compute_logits=*/false);
  position_count_ += step_embeds.shape(1);

  const bool use_closed_fast_lm = !consumed && opts.closed_slot_fast_lm_head &&
                                  !is_open_ && !in_header_ &&
                                  !active_reply_.has_value();
  const bool apply_pad_bias = !consumed && preset_.start_pad_bias != 0.0f &&
                              bias_open_now && !is_open_ && !in_header_;

  mx::array sampled_or_ctrl = mx::array(cfg.pad_token_id, mx::int32);
  if (!consumed) {
    if (use_closed_fast_lm) {
      sampled_or_ctrl = engine_.thinker().ControlLogits(fwd.last_hidden);
    } else {
      sampled_or_ctrl = engine_.thinker().ArgmaxLogits(
          fwd.last_hidden, apply_pad_bias ? cfg.pad_token_id : -1,
          apply_pad_bias ? preset_.start_pad_bias : 0.0f);
    }
  }

  if (!opts.async_eval_pipeline) {
    mx::eval({sampled_or_ctrl, fwd.last_hidden});
  }
  res.timing.backbone_ms = ElapsedMs(t_bb);

  // Stage 1c: CausalAudioYieldHead readout (SINGLE GPU sync per 80 ms frame!)
  const auto t_yld = std::chrono::steady_clock::now();
  mx::array yield_logit = mx::zeros({}, mx::float32);
  if (opts.fast_fusion_cache) {
    yield_logit = engine_.heads().ReadoutYieldLogitCached(
        fwd.last_hidden, encoder_frame, yield_kv_cache_,
        /*text_frame=*/!is_closed_slot, preset_.yield_readout);
  } else {
    const auto [yl, next_yield_hist] = engine_.heads().ReadoutYieldLogit(
        fwd.last_hidden, encoder_frame, yield_audio_history_,
        /*text_frame=*/!is_closed_slot, preset_.yield_readout);
    yield_logit = yl;
    yield_audio_history_ = next_yield_hist;
  }
  const mx::array yield_prob_arr = mx::sigmoid(yield_logit);

  mx::eval({sampled_or_ctrl, yield_prob_arr});
  const float yield_prob = yield_prob_arr.item<float>();
  int sampled_tok = cfg.pad_token_id;
  if (!consumed) {
    if (use_closed_fast_lm) {
      sampled_tok = resolve_closed_control(sampled_or_ctrl, fwd.last_hidden,
                                           apply_pad_bias,
                                           /*skip_full_verify=*/false);
    } else {
      sampled_tok = sampled_or_ctrl.item<int>();
    }
  }
  res.timing.yield_ms = ElapsedMs(t_yld);

  res.sampled_token_id = sampled_tok;
  res.yield_prob = yield_prob;

  // Stage 1d: Frame state machine & bursts
  const auto t_burst = std::chrono::steady_clock::now();
  int tok = consumed ? cfg.pad_token_id : sampled_tok;

  if (active_reply_.has_value() && active_reply_->text_finished &&
      !talker_speaking_) {
    active_reply_.reset();
  }
  const bool speaking = IsReplySpeaking();
  const int user_run =
      preset_.min_user_speech_frames > 0
          ? UserSpeechRun(res.frame_index, preset_.min_user_speech_frames)
          : 0;
  res.yield_fired =
      AdvanceYieldDecision(yield_prob, speaking, consumed, user_run);
  if (res.yield_fired) {
    FinalizeFrameTransition(res, cfg.pad_token_id);
  } else {
    if (active_reply_.has_value() && !active_reply_->text_finished &&
        tok != cfg.pad_token_id && tok != cfg.tool_open_token_id) {
      if (tok == cfg.im_end_token_id) {
        active_reply_->text_finished = true;
        res.reply_id = active_reply_->reply_id;
        res.reply_finished = true;
        res.reply_done_reason = "eos";
        res.reply_text =
            engine_.tokenizer().Decode(active_reply_->token_ids,
                                       /*skip_special_tokens=*/true);
        if (!talker_speaking_) {
          active_reply_.reset();
        }
      } else {
        active_reply_->speech_pending = false;
        active_reply_->token_ids.push_back(tok);
        res.reply_id = active_reply_->reply_id;
        auto [delta, full] = AdvanceReplyText(*active_reply_);
        res.reply_text_delta = std::move(delta);
        res.reply_text = std::move(full);
      }
    }

    if (!engine_.header_tail().empty() && tok == cfg.im_start_token_id &&
        !consumed) {
      RunHeaderAndDecisionBurst(res);
    } else if (tok == cfg.tool_open_token_id && !consumed) {
      RunToolBurst(res, cfg.tool_open_token_id);
    } else {
      FinalizeFrameTransition(res, tok);
    }
  }

  if (eos && active_reply_.has_value() && !active_reply_->text_finished) {
    active_reply_->text_finished = true;
    res.reply_id = active_reply_->reply_id;
    res.reply_finished = true;
    res.reply_done_reason = "session_end";
    res.reply_text = engine_.tokenizer().Decode(active_reply_->token_ids, true);
    if (!talker_speaking_) {
      active_reply_.reset();
    }
  }

  res.timing.burst_ms = ElapsedMs(t_burst);
  res.timing.total_ms = ElapsedMs(t_total);
  return res;
}

FrameResult AmphionLiveSession::FinishEos() {
  FrameResult res;
  const PerceptionOutput perc =
      engine_.perception().DrainEos(perception_state_);
  if (perc.encoder_frame.has_value()) {
    // Feed a zero-sample EOS flush? No, we already have the buffered frame,
    // simply close active reply on EOS.
    res.frame_index = perc.frame_index;
  }
  if (active_reply_.has_value() && !active_reply_->text_finished) {
    active_reply_->text_finished = true;
    res.reply_id = active_reply_->reply_id;
    res.reply_finished = true;
    res.reply_done_reason = "session_end";
    res.reply_text = engine_.tokenizer().Decode(active_reply_->token_ids, true);
    if (!talker_speaking_) {
      active_reply_.reset();
    }
  }
  return res;
}

} // namespace amphionlive
