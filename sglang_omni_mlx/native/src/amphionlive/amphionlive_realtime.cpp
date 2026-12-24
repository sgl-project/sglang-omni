// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_realtime.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "common/audio.h"
#include "common/http.h"

namespace amphionlive {

namespace {

std::pair<std::string, std::string>
NativeTerminalForReason(const std::string &reason) {
  if (reason == "cut" || reason == "next_reply" || reason == "yield" ||
      reason == "max_patches" || reason == "eos_drain_timeout") {
    return {"incomplete", "max_output_tokens"};
  }
  return {"completed", "stop"};
}

// Safely extract an optional string field (treats missing or null as default;
// throws std::invalid_argument if present with a non-string JSON type).
std::string OptionalStringField(const nlohmann::json &obj, const char *key,
                                const std::string &default_val) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    return default_val;
  }
  if (!obj.at(key).is_string()) {
    throw std::invalid_argument(std::string(key) + " must be a string");
  }
  return obj.at(key).get<std::string>();
}

} // namespace

nlohmann::json Capabilities(int output_sample_rate,
                            const std::string &talker_backend,
                            const std::vector<std::string> &voices) {
  nlohmann::json caps = {
      {"interaction", "native"},
      {"native_full_duplex", true},
      {"proactive_output", false},
      {"turn_control", {nullptr}},
      {"client_commit", false},
      {"input_modalities", {"audio", "text"}},
      {"output_modalities", talker_backend == "none"
                                ? nlohmann::json({"text"})
                                : nlohmann::json({"audio", "text"})},
      {"input_audio_format",
       {{"type", "audio/pcm"}, {"rate", kInputSampleRate}}},
      {"output_audio_format",
       {{"type", "audio/pcm"}, {"rate", output_sample_rate}}},
      {"native_unit_ms", kFrameDurationMs},
      {"first_unit_ms", kFrameDurationMs},
      {"microturn_ms", nullptr},
      {"tail_policy", "pad"},
      {"supports_server_interrupt", true},
      {"supports_truncate", false},
      {"supports_cancel", true},
      {"supports_resume", false},
      {"partial_style", "append_only"},
      {"pressure_policy", "reject"},
      {"strict_order", true},
      {"separate_audio_eos", false},
      {"ordered_tool_inputs", true},
      {"supports_reference_audio", false},
      {"supports_instruction_updates", false},
      {"supports_sampling_updates", false},
      {"function_names", {"delegate", "memory"}},
      {"talker_backend", talker_backend},
  };
  if (!voices.empty()) {
    caps["voices"] = voices;
  }
  return caps;
}

AmphionLiveRealtimeSession::AmphionLiveRealtimeSession(
    const AmphionLiveEngine &engine, const TalkerEngine &talker,
    omni_server::TranscriptionWorker &worker, GpuTurnGate *shared_gpu_gate,
    std::atomic<bool> *active_session_flag, Sender sender)
    : RealtimeConnection(std::move(sender)), engine_(engine),
      talker_engine_(talker), worker_(worker), gpu_gate_(shared_gpu_gate),
      active_session_flag_(active_session_flag) {
  SendEvent("session.created", {{"session", {{"id", session_id()}}}});
}

AmphionLiveRealtimeSession::~AmphionLiveRealtimeSession() { Close(); }

void AmphionLiveRealtimeSession::Close() {
  RealtimeConnection::Close();
  if (talker_) {
    talker_->Interrupt(-1);
    talker_.reset();
  }
  if (owns_session_slot_) {
    if (gpu_gate_) {
      gpu_gate_->ClearDeadline();
    }
    if (active_session_flag_) {
      active_session_flag_->store(false, std::memory_order_release);
    }
    owns_session_slot_ = false;
  }
}

void AmphionLiveRealtimeSession::RunOnWorker(std::function<void()> fn) {
  worker_.Transcribe(
      [fn = std::move(fn)](
          const std::atomic<bool> &) -> omni_common::TranscriptionResult {
        fn();
        return {};
      },
      cancel_);
}

void AmphionLiveRealtimeSession::SendEvent(const char *type,
                                           const nlohmann::json &fields) {
  nlohmann::ordered_json event = {{"type", type}};
  for (auto it = fields.begin(); it != fields.end(); ++it) {
    event[it.key()] = it.value();
  }
  Send(std::move(event));
}

double AmphionLiveRealtimeSession::AcceptedEndMs() const {
  return static_cast<double>(accepted_input_samples_) * 1000.0 /
         static_cast<double>(kInputSampleRate);
}

double AmphionLiveRealtimeSession::PaddingMs() const {
  const double accepted = AcceptedEndMs();
  return std::ceil(accepted / kFrameDurationMs) * kFrameDurationMs - accepted;
}

void AmphionLiveRealtimeSession::SendUnitDone(double duration_ms) {
  const std::string unit_id = "unit_" + std::to_string(unit_count_);
  const double start_ms = static_cast<double>(unit_count_) * kFrameDurationMs;
  ++unit_count_;
  SendEvent("sglang.unit.done",
            {{"unit_id", unit_id},
             {"sglang",
              {{"media_time",
                {{"t_start_ms", start_ms}, {"duration_ms", duration_ms}}}}}});
}

void AmphionLiveRealtimeSession::OpenResponse(std::optional<int> reply_id) {
  response_call_count_ = 0;
  const std::string suffix = reply_id.has_value()
                                 ? ("r" + std::to_string(*reply_id))
                                 : ("s" + std::to_string(response_serial_));
  ++response_serial_;
  response_id_ = session_id() + "-" + suffix;
  item_id_ = response_id_ + "-item";
  transcript_.clear();
  has_audio_ = false;
  pending_close_reply_id_.reset();
  SendEvent("response.created", {{"response",
                                  {{"id", response_id_},
                                   {"object", "realtime.response"},
                                   {"status", "in_progress"},
                                   {"output", nlohmann::json::array()}}}});
}

void AmphionLiveRealtimeSession::CloseResponse(const std::string &status,
                                               const std::string &reason,
                                               const std::string &final_text) {
  if (response_id_.empty()) {
    return;
  }
  const std::string text = final_text.empty() ? transcript_ : final_text;
  const bool text_only = (talker_engine_.config().backend == "none");
  const nlohmann::json pos = {{"response_id", response_id_},
                              {"item_id", item_id_},
                              {"output_index", 0},
                              {"content_index", 0}};
  nlohmann::json td = pos;
  nlohmann::json content = nlohmann::json::array();
  if (text_only) {
    td["text"] = text;
    SendEvent("response.output_text.done", td);
    content.push_back({{"type", "output_text"}, {"text", text}});
  } else {
    td["transcript"] = text;
    SendEvent("response.output_audio_transcript.done", td);
    if (has_audio_) {
      SendEvent("response.output_audio.done", pos);
    }
    content.push_back({{"type", "output_audio"}, {"transcript", text}});
  }
  nlohmann::json output = nlohmann::json::array();
  output.push_back({{"id", item_id_},
                    {"object", "realtime.item"},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", content}});
  SendEvent("response.done", {{"response",
                               {{"id", response_id_},
                                {"object", "realtime.response"},
                                {"status", status},
                                {"status_details", {{"reason", reason}}},
                                {"output", output},
                                {"usage", nullptr}}}});
  response_id_.clear();
  item_id_.clear();
  transcript_.clear();
  has_audio_ = false;
  pending_close_reply_id_.reset();
}

void AmphionLiveRealtimeSession::OnTalkerAudio(const TalkerAudioChunk &chunk) {
  if (cancel_->load()) {
    return;
  }
  std::lock_guard<std::mutex> lk(response_mutex_);
  if (chunk.is_final) {
    finished_talker_reply_ids_.insert(chunk.reply_id);
  }
  if (response_id_.empty()) {
    return;
  }
  if (!chunk.pcm16_bytes.empty()) {
    has_audio_ = true;
    const std::string b64 = omni_server::EncodeBase64(
        std::string(reinterpret_cast<const char *>(chunk.pcm16_bytes.data()),
                    chunk.pcm16_bytes.size()));
    SendEvent("response.output_audio.delta", {{"response_id", response_id_},
                                              {"item_id", item_id_},
                                              {"output_index", 0},
                                              {"content_index", 0},
                                              {"delta", b64}});
  }
  if (chunk.is_final && pending_close_reply_id_.has_value() &&
      *pending_close_reply_id_ == chunk.reply_id) {
    CloseResponse(pending_close_status_, pending_close_reason_,
                  pending_close_text_);
  }
}

void AmphionLiveRealtimeSession::HandleFrameResult(const FrameResult &frame) {
  std::lock_guard<std::mutex> lk(response_mutex_);
  const bool text_only = (talker_engine_.config().backend == "none");
  if (frame.previous_reply_finished && !response_id_.empty()) {
    auto [st, rsn] = NativeTerminalForReason(frame.previous_reply_done_reason);
    CloseResponse(st, rsn, frame.previous_reply_text);
  }
  if (frame.reply_started) {
    if (!response_id_.empty()) {
      CloseResponse("completed", "stop", "");
    }
    OpenResponse(frame.reply_id);
    if (talker_ && frame.reply_id.has_value()) {
      talker_->StartReply(*frame.reply_id);
    }
  }
  if (!frame.reply_text_delta.empty()) {
    if (response_id_.empty()) {
      OpenResponse(frame.reply_id);
    }
    transcript_ += frame.reply_text_delta;
    SendEvent(text_only ? "response.output_text.delta"
                        : "response.output_audio_transcript.delta",
              {{"response_id", response_id_},
               {"item_id", item_id_},
               {"output_index", 0},
               {"content_index", 0},
               {"delta", frame.reply_text_delta}});
    if (talker_ && frame.reply_id.has_value()) {
      talker_->PushTextDelta(*frame.reply_id, frame.reply_text_delta);
    }
  }
  for (const auto &tc : frame.tool_calls) {
    const bool standalone = response_id_.empty();
    if (standalone) {
      OpenResponse(std::nullopt);
    }
    ++response_call_count_;
    const std::string call_id =
        response_id_ + "-call-" + std::to_string(response_call_count_);
    unanswered_call_ids_.insert(call_id);
    nlohmann::json args_json = nlohmann::json::object();
    for (const auto &[k, v] : tc.arguments) {
      args_json[k] = v;
    }
    SendEvent("response.function_call_arguments.done",
              {{"response_id", response_id_},
               {"item_id", call_id + "-item"},
               {"output_index", response_call_count_},
               {"call_id", call_id},
               {"name", tc.name},
               {"arguments", args_json.dump()}});
    if (standalone) {
      CloseResponse("completed", "tool_call", "");
    }
  }
  if (frame.yield_fired) {
    if (talker_) {
      talker_->Interrupt(frame.reply_id.value_or(-1));
    }
    if (!response_id_.empty()) {
      auto [st, rsn] = NativeTerminalForReason("yield");
      CloseResponse(st, rsn, frame.reply_text);
    }
  } else if (frame.reply_finished) {
    const bool has_live_talker =
        (talker_ && !text_only && frame.reply_id.has_value());
    const bool talker_already_done =
        has_live_talker &&
        finished_talker_reply_ids_.count(*frame.reply_id) > 0;
    if (has_live_talker && !talker_already_done) {
      talker_->FinishReply(*frame.reply_id);
      if (!response_id_.empty()) {
        auto [st, rsn] = NativeTerminalForReason(frame.reply_done_reason);
        pending_close_reply_id_ = *frame.reply_id;
        pending_close_status_ = st;
        pending_close_reason_ = rsn;
        pending_close_text_ = frame.reply_text;
      }
    } else if (!response_id_.empty()) {
      auto [st, rsn] = NativeTerminalForReason(frame.reply_done_reason);
      CloseResponse(st, rsn, frame.reply_text);
    }
  }
  if (frame.context_exhausted) {
    context_exhausted_ = true;
  }
}

bool AmphionLiveRealtimeSession::Handle(const nlohmann::json &message) {
  std::string type;
  std::string client_event_id;
  try {
    type = OptionalStringField(message, "type", "");
    client_event_id = OptionalStringField(message, "event_id", "");
  } catch (const std::exception &e) {
    SendError("invalid_request_error", "invalid_event", e.what());
    return true;
  }

  if (type == "session.update") {
    if (started_) {
      SendError("invalid_request_error", "invalid_state",
                "session.update is accepted once per session");
      return true;
    }
    if (active_session_flag_ != nullptr && !owns_session_slot_) {
      bool expected = false;
      if (!active_session_flag_->compare_exchange_strong(
              expected, true, std::memory_order_acq_rel)) {
        SendError("invalid_request_error", "server_busy",
                  "only one active realtime session is supported at a time");
        return false;
      }
      owns_session_slot_ = true;
    }

    std::string mode = engine_.options().default_mode;
    std::string lang = engine_.options().default_language;
    std::string instructions;
    std::string voice;
    const nlohmann::json input_format = {{"type", "audio/pcm"},
                                         {"rate", kInputSampleRate}};
    const char *error_code = "invalid_session";
    try {
      if (message.contains("session") && !message.at("session").is_null()) {
        if (!message.at("session").is_object()) {
          throw std::invalid_argument("session must be an object");
        }
        const auto &sess = message.at("session");
        instructions = OptionalStringField(sess, "instructions", "");
        mode = OptionalStringField(sess, "mode", mode);
        lang = OptionalStringField(sess, "language", lang);
        error_code = "invalid_input_audio_format";
        const nlohmann::json req_fmt =
            sess.value(nlohmann::json::json_pointer("/audio/input/format"),
                       nlohmann::json());
        if (!req_fmt.is_null() && req_fmt != input_format) {
          throw std::invalid_argument(
              "this server takes audio/pcm at 16000 Hz");
        }
        error_code = "invalid_session";
        if (sess.contains("sglang") && !sess.at("sglang").is_null()) {
          if (!sess.at("sglang").is_object()) {
            throw std::invalid_argument("session.sglang must be an object");
          }
          const auto &sg = sess.at("sglang");
          mode = OptionalStringField(sg, "mode", mode);
          lang = OptionalStringField(sg, "prompt_language", lang);
          voice = OptionalStringField(sg, "voice", "");
        }
      }
      if (mode != "qa" && mode != "delegation") {
        throw std::invalid_argument("mode must be qa or delegation");
      }
      if (lang != "en" && lang != "zh") {
        throw std::invalid_argument("language must be en or zh");
      }
      if (!voice.empty() && talker_engine_.qwen3_tts() != nullptr) {
        const auto &spks = talker_engine_.qwen3_tts()->speaker_ids();
        std::string lower = voice;
        for (char &c : lower) {
          c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (!spks.contains(lower)) {
          throw std::invalid_argument("unknown voice: " + voice);
        }
        voice = lower;
      }
    } catch (const std::exception &e) {
      if (owns_session_slot_ && active_session_flag_) {
        active_session_flag_->store(false, std::memory_order_release);
        owns_session_slot_ = false;
      }
      SendError("invalid_request_error", error_code, e.what());
      return true;
    }

    try {
      RunOnWorker([&] {
        GpuTurnGate::ThinkerGuard guard(gpu_gate_);
        session_ = std::make_unique<AmphionLiveSession>(engine_);
        (void)session_->Start(mode, lang, instructions);
        talker_ = std::make_unique<TalkerStream>(
            talker_engine_,
            [this](const TalkerAudioChunk &chunk) { OnTalkerAudio(chunk); },
            [this](bool speaking, int rid) {
              if (session_) {
                session_->UpdateTalkerSpeaking(speaking, rid);
              }
            },
            gpu_gate_, lang, voice);
      });
    } catch (const std::exception &) {
      Close();
      ReportDecodeFailure(std::current_exception());
      return false;
    }
    started_ = true;
    const nlohmann::json capabilities =
        Capabilities(talker_engine_.output_sample_rate(),
                     talker_engine_.config().backend, talker_engine_.voices());
    const nlohmann::json output_format = {
        {"type", "audio/pcm"}, {"rate", talker_engine_.output_sample_rate()}};
    nlohmann::json updated = {
        {"session",
         {{"id", session_id()},
          {"object", "realtime.session"},
          {"type", "realtime"},
          {"instructions", instructions},
          {"output_modalities", capabilities.at("output_modalities")},
          {"audio",
           {{"input", {{"format", input_format}}},
            {"output", {{"format", output_format}}}}},
          {"sglang", {{"granted", capabilities}}}}},
        {"capabilities", capabilities}};
    if (!client_event_id.empty()) {
      updated["client_event_id"] = client_event_id;
    }
    SendEvent("session.updated", updated);
    return true;
  }

  if (type == "input_audio_buffer.append") {
    if (!started_) {
      SendError("invalid_request_error", "invalid_state",
                "send session.update before input_audio_buffer.append");
      return true;
    }
    if (ended_) {
      SendError("invalid_request_error", "invalid_state",
                "input audio has already ended");
      return true;
    }
    if (context_exhausted_) {
      SendError("invalid_request_error", "context_exhausted",
                "the session reached its context limit");
      return true;
    }
    const auto samples =
        AppendedSamples(message.value("audio", nlohmann::json()));
    if (!samples.has_value()) {
      return true;
    }
    accepted_input_samples_ += static_cast<int64_t>(samples->size());
    pending_samples_.insert(pending_samples_.end(), samples->begin(),
                            samples->end());
    nlohmann::json sequence = nullptr;
    if (message.contains("sglang") && message.at("sglang").is_object() &&
        message.at("sglang").contains("seq")) {
      sequence = message.at("sglang").at("seq");
    }
    nlohmann::json ack = {{"seq", sequence},
                          {"accepted_end_ms", AcceptedEndMs()},
                          {"padding_ms", PaddingMs()}};
    if (!client_event_id.empty()) {
      ack["client_event_id"] = client_event_id;
    }
    SendEvent("sglang.input_audio.accepted", ack);

    // Early-trigger streaming perception when sub-block chunks (< 80 ms)
    // arrive; acquire GpuTurnGate via RAII only when Nemotron runs.
    if (pending_samples_.size() < static_cast<size_t>(kFrameSamples) &&
        fed_to_perception_ < pending_samples_.size()) {
      const float *sub_ptr = pending_samples_.data() + fed_to_perception_;
      const int sub_n =
          static_cast<int>(pending_samples_.size() - fed_to_perception_);
      try {
        RunOnWorker([&] {
          const bool needs_gpu =
              gpu_gate_ && session_->WillSubBlockTriggerEncoder(sub_n);
          GpuTurnGate::ThinkerGuard guard(needs_gpu ? gpu_gate_ : nullptr,
                                          next_block_deadline_);
          session_->FeedAudioSubBlock(sub_ptr, sub_n);
        });
      } catch (const std::exception &) {
        ReportDecodeFailure(std::current_exception());
        return false;
      }
      fed_to_perception_ = pending_samples_.size();
    }

    while (!context_exhausted_ &&
           pending_samples_.size() >= static_cast<size_t>(kFrameSamples)) {
      std::vector<float> block(pending_samples_.begin(),
                               pending_samples_.begin() + kFrameSamples);
      const size_t already_fed =
          std::min<size_t>(fed_to_perception_, kFrameSamples);
      pending_samples_.erase(pending_samples_.begin(),
                             pending_samples_.begin() + kFrameSamples);
      fed_to_perception_ -= already_fed;
      FrameResult frame;
      try {
        RunOnWorker([&] {
          const auto next_dl = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(kFrameDurationMs);
          next_block_deadline_ = next_dl;
          GpuTurnGate::ThinkerGuard guard(gpu_gate_, next_dl);
          if (already_fed > 0) {
            if (already_fed < static_cast<size_t>(kFrameSamples)) {
              session_->FeedAudioSubBlock(block.data() + already_fed,
                                          kFrameSamples -
                                              static_cast<int>(already_fed));
            }
            frame =
                session_->StepBufferedBlock(block.data(), kFrameSamples, false);
          } else {
            frame = session_->StepBlock(block.data(), kFrameSamples, false);
          }
          HandleFrameResult(frame);
        });
      } catch (const std::exception &) {
        ReportDecodeFailure(std::current_exception());
        return false;
      }
      SendUnitDone(static_cast<double>(kFrameDurationMs));
    }
    return true;
  }

  if (type == "conversation.item.create") {
    if (!started_ || !session_) {
      SendError("invalid_request_error", "invalid_state",
                "session not initialized");
      return true;
    }
    if (ended_) {
      SendError("invalid_request_error", "invalid_state",
                "input audio has already ended");
      return true;
    }
    if (!message.contains("item") || !message.at("item").is_object()) {
      SendError("invalid_request_error", "invalid_item",
                "item must be an object");
      return true;
    }
    const auto &item = message.at("item");
    std::string item_type;
    try {
      item_type = OptionalStringField(item, "type", "");
    } catch (const std::exception &e) {
      SendError("invalid_request_error", "invalid_item", e.what());
      return true;
    }
    if (item_type == "function_call_output") {
      std::string call_id;
      std::string output;
      try {
        call_id = OptionalStringField(item, "call_id", "");
        output = OptionalStringField(item, "output", "");
      } catch (const std::exception &e) {
        SendError("invalid_request_error", "invalid_item", e.what());
        return true;
      }
      if (output.empty()) {
        SendError("invalid_request_error", "invalid_item",
                  "function_call_output requires non-empty output");
        return true;
      }
      {
        std::lock_guard<std::mutex> lk(response_mutex_);
        if (!call_id.empty() && !unanswered_call_ids_.empty() &&
            unanswered_call_ids_.count(call_id) == 0) {
          SendError("invalid_request_error", "unknown_call_id",
                    "unknown or already answered call_id: " + call_id);
          return true;
        }
      }
      bool ok = false;
      try {
        RunOnWorker([&] { ok = session_->InsertMessage("tool", output); });
      } catch (const std::exception &) {
        ReportDecodeFailure(std::current_exception());
        return false;
      }
      if (!ok) {
        SendError("invalid_request_error", "context_exhausted",
                  "function call output exceeds remaining context");
        return true;
      }
      {
        std::lock_guard<std::mutex> lk(response_mutex_);
        unanswered_call_ids_.erase(call_id);
      }
      SendEvent("conversation.item.created", {{"item", item}});
      return true;
    }
    if (item_type == "message") {
      std::string text;
      if (item.contains("content") && item.at("content").is_array()) {
        for (const auto &c : item.at("content")) {
          if (c.is_object() && c.contains("text") && c.at("text").is_string()) {
            text += c.at("text").get<std::string>();
          }
        }
      }
      if (!text.empty()) {
        bool ok = false;
        try {
          RunOnWorker([&] { ok = session_->InsertMessage("user", text); });
        } catch (const std::exception &) {
          ReportDecodeFailure(std::current_exception());
          return false;
        }
        if (!ok) {
          SendError("invalid_request_error", "context_exhausted",
                    "message exceeds remaining context");
          return true;
        }
      }
      SendEvent("conversation.item.created", {{"item", item}});
      return true;
    }
    SendError("invalid_request_error", "unsupported_item_type",
              "unsupported item type: " + item_type);
    return true;
  }

  if (type == "sglang.input_audio.end" || type == "input_audio_buffer.commit") {
    if (!started_ || !session_) {
      SendError("invalid_request_error", "invalid_state",
                "session not initialized");
      return true;
    }
    if (ended_) {
      return true;
    }
    ended_ = true;
    nlohmann::json ended_ev = {{"accepted_end_ms", AcceptedEndMs()},
                               {"tail_policy", "pad"},
                               {"padding_ms", PaddingMs()}};
    if (!client_event_id.empty()) {
      ended_ev["client_event_id"] = client_event_id;
    }
    SendEvent("sglang.input_audio.ended", ended_ev);
    try {
      if (!pending_samples_.empty() && !context_exhausted_) {
        const double partial_ms = static_cast<double>(pending_samples_.size()) *
                                  1000.0 /
                                  static_cast<double>(kInputSampleRate);
        const size_t already_fed =
            std::min<size_t>(fed_to_perception_, pending_samples_.size());
        pending_samples_.resize(kFrameSamples, 0.0f);
        fed_to_perception_ = 0;
        FrameResult frame;
        RunOnWorker([&] {
          GpuTurnGate::ThinkerGuard guard(gpu_gate_);
          if (already_fed > 0) {
            session_->FeedAudioSubBlock(pending_samples_.data() + already_fed,
                                        kFrameSamples -
                                            static_cast<int>(already_fed));
            frame = session_->StepBufferedBlock(pending_samples_.data(),
                                                kFrameSamples, true);
          } else {
            frame = session_->StepBlock(pending_samples_.data(), kFrameSamples,
                                        true);
          }
        });
        pending_samples_.clear();
        HandleFrameResult(frame);
        SendUnitDone(partial_ms);
      } else {
        FrameResult frame;
        RunOnWorker([&] {
          GpuTurnGate::ThinkerGuard guard(gpu_gate_);
          frame = session_->FinishEos();
        });
        HandleFrameResult(frame);
      }
    } catch (const std::exception &) {
      ReportDecodeFailure(std::current_exception());
      return false;
    }
    if (gpu_gate_) {
      gpu_gate_->ClearDeadline();
    }
    if (talker_) {
      talker_->WaitIdle();
    }
    {
      std::lock_guard<std::mutex> lk(response_mutex_);
      if (!response_id_.empty()) {
        CloseResponse("completed", "stop", pending_close_text_);
      }
    }
    const double discarded_ms = static_cast<double>(pending_samples_.size()) *
                                1000.0 / static_cast<double>(kInputSampleRate);
    nlohmann::json drained_ev = {
        {"accepted_end_ms", AcceptedEndMs()},
        {"consumed_ms", AcceptedEndMs() - discarded_ms},
        {"discarded_ms", discarded_ms},
        {"padding_ms", PaddingMs()}};
    if (!client_event_id.empty()) {
      drained_ev["client_event_id"] = client_event_id;
    }
    SendEvent("sglang.input_audio.drained", drained_ev);
    return true;
  }

  if (type == "response.cancel") {
    if (talker_) {
      talker_->Interrupt(-1);
    }
    std::lock_guard<std::mutex> lk(response_mutex_);
    if (!response_id_.empty()) {
      CloseResponse("cancelled", "client_cancelled", "");
    }
    return true;
  }

  if (type == "session.close") {
    if (talker_) {
      talker_->Interrupt(-1);
    }
    {
      std::lock_guard<std::mutex> lk(response_mutex_);
      if (!response_id_.empty()) {
        CloseResponse("cancelled", "client_closed", "");
      }
    }
    nlohmann::json closed_ev = {{"reason", "client_closed"}};
    if (!client_event_id.empty()) {
      closed_ev["client_event_id"] = client_event_id;
    }
    SendEvent("session.closed", closed_ev);
    return false;
  }

  SendError("invalid_request_error", "unsupported_event",
            "unsupported client event: " + type);
  return true;
}

} // namespace amphionlive
