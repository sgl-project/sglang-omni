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

} // namespace

nlohmann::json Capabilities(int output_sample_rate,
                            const std::string &talker_backend) {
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
      {"supports_reference_audio", false},
      {"supports_instruction_updates", false},
      {"supports_sampling_updates", false},
      {"talker_backend", talker_backend},
  };
  return caps;
}

AmphionLiveRealtimeSession::AmphionLiveRealtimeSession(
    const AmphionLiveEngine &engine, const TalkerEngine &talker,
    omni_server::TranscriptionWorker &worker, Sender sender)
    : RealtimeConnection(std::move(sender)), engine_(engine),
      talker_engine_(talker), worker_(worker) {
  SendEvent("session.created", {{"session", {{"id", session_id()}}}});
}

AmphionLiveRealtimeSession::~AmphionLiveRealtimeSession() { Close(); }

void AmphionLiveRealtimeSession::Close() {
  if (talker_) {
    talker_->Interrupt(-1);
  }
  RealtimeConnection::Close();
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
  const nlohmann::json pos = {{"response_id", response_id_},
                              {"item_id", item_id_},
                              {"output_index", 0},
                              {"content_index", 0}};
  nlohmann::json td = pos;
  td["transcript"] = text;
  SendEvent("response.output_audio_transcript.done", td);
  if (has_audio_) {
    SendEvent("response.output_audio.done", pos);
  }
  nlohmann::json content = nlohmann::json::array();
  content.push_back({{"type", "output_audio"}, {"transcript", text}});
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
    SendEvent("response.output_audio_transcript.delta",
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
      CloseResponse("cancelled", "interrupted", frame.reply_text);
    }
  } else if (frame.reply_finished) {
    const bool has_live_talker =
        (talker_ && talker_engine_.config().backend != "none" &&
         frame.reply_id.has_value());
    if (has_live_talker) {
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
}

bool AmphionLiveRealtimeSession::Handle(const nlohmann::json &message) {
  const std::string type = message.at("type").get<std::string>();
  const std::string client_event_id = message.value("event_id", std::string{});

  if (type == "session.update") {
    if (started_) {
      SendError("invalid_request_error", "invalid_state",
                "session.update is accepted once per session");
      return true;
    }
    std::string mode = engine_.options().default_mode;
    std::string lang = engine_.options().default_language;
    std::string instructions;
    if (message.contains("session") && message.at("session").is_object()) {
      const auto &sess = message.at("session");
      instructions = sess.value("instructions", std::string{});
      mode = sess.value("mode", mode);
      lang = sess.value("language", lang);
      if (sess.contains("sglang") && sess.at("sglang").is_object()) {
        const auto &sg = sess.at("sglang");
        mode = sg.value("mode", mode);
        lang = sg.value("prompt_language", lang);
      }
    }
    try {
      RunOnWorker([&] {
        session_ = std::make_unique<AmphionLiveSession>(engine_);
        (void)session_->Start(mode, lang, instructions);
        if (engine_.options().talker_gpu_gate) {
          gpu_gate_ = std::make_unique<GpuTurnGate>();
        }
        talker_ = std::make_unique<TalkerStream>(
            talker_engine_,
            [this](const TalkerAudioChunk &chunk) { OnTalkerAudio(chunk); },
            [this](bool speaking, int rid) {
              if (session_) {
                session_->UpdateTalkerSpeaking(speaking, rid);
              }
            },
            gpu_gate_.get(), lang);
      });
    } catch (const std::exception &) {
      ReportDecodeFailure(std::current_exception());
      return false;
    }
    started_ = true;
    nlohmann::json updated = {
        {"session",
         {{"id", session_id()},
          {"audio",
           {{"input",
             {{"format", {{"type", "audio/pcm"}, {"rate", kInputSampleRate}}}}},
            {"output",
             {{"format",
               {{"type", "audio/pcm"},
                {"rate", talker_engine_.output_sample_rate()}}}}}}}}}};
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
    const auto samples = AppendedSamples(message.at("audio"));
    if (!samples.has_value()) {
      return true;
    }
    accepted_input_samples_ += static_cast<int64_t>(samples->size());
    pending_samples_.insert(pending_samples_.end(), samples->begin(),
                            samples->end());
    nlohmann::json ack = {{"accepted_end_ms", AcceptedEndMs()},
                          {"padding_ms", PaddingMs()}};
    if (!client_event_id.empty()) {
      ack["client_event_id"] = client_event_id;
    }
    SendEvent("sglang.input_audio.accepted", ack);

    // Early-trigger streaming perception when sub-block chunks (< 80 ms)
    // arrive! Only acquire GpuTurnGate when Nemotron encoder actually runs.
    if (pending_samples_.size() < static_cast<size_t>(kFrameSamples) &&
        fed_to_perception_ < pending_samples_.size()) {
      const float *sub_ptr = pending_samples_.data() + fed_to_perception_;
      const int sub_n =
          static_cast<int>(pending_samples_.size() - fed_to_perception_);
      RunOnWorker([&] {
        const bool needs_gpu =
            gpu_gate_ && session_->WillSubBlockTriggerEncoder(sub_n);
        if (needs_gpu)
          gpu_gate_->BeginThinker();
        session_->FeedAudioSubBlock(sub_ptr, sub_n);
        if (needs_gpu) {
          gpu_gate_->EndThinker(next_block_deadline_);
        }
      });
      fed_to_perception_ = pending_samples_.size();
    }

    while (pending_samples_.size() >= static_cast<size_t>(kFrameSamples)) {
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
          if (gpu_gate_)
            gpu_gate_->BeginThinker();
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
          if (gpu_gate_)
            gpu_gate_->EndThinker(next_dl);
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
    const auto &item = message.at("item");
    const std::string item_type = item.value("type", std::string{});
    if (item_type == "function_call_output") {
      const std::string call_id = item.value("call_id", std::string{});
      const std::string output = item.value("output", std::string{});
      bool ok = false;
      RunOnWorker([&] { ok = session_->InsertMessage("tool", output); });
      if (!ok) {
        SendError("invalid_request_error", "context_exhausted",
                  "function call output exceeds remaining context");
        return true;
      }
      unanswered_call_ids_.erase(call_id);
      SendEvent("conversation.item.created", {{"item", item}});
      return true;
    } else if (item_type == "message") {
      std::string text;
      if (item.contains("content") && item.at("content").is_array()) {
        for (const auto &c : item.at("content")) {
          if (c.contains("text") && c.at("text").is_string()) {
            text += c.at("text").get<std::string>();
          }
        }
      }
      if (!text.empty()) {
        RunOnWorker([&] { (void)session_->InsertMessage("user", text); });
      }
      SendEvent("conversation.item.created", {{"item", item}});
      return true;
    }
    return true;
  }

  if (type == "sglang.input_audio.end" || type == "input_audio_buffer.commit") {
    if (!started_ || !session_) {
      SendError("invalid_request_error", "invalid_state",
                "session not initialized");
      return true;
    }
    ended_ = true;
    if (!pending_samples_.empty()) {
      const size_t already_fed =
          std::min<size_t>(fed_to_perception_, pending_samples_.size());
      pending_samples_.resize(kFrameSamples, 0.0f);
      fed_to_perception_ = 0;
      FrameResult frame;
      RunOnWorker([&] {
        if (gpu_gate_)
          gpu_gate_->BeginThinker();
        if (already_fed > 0) {
          session_->FeedAudioSubBlock(pending_samples_.data() + already_fed,
                                      kFrameSamples -
                                          static_cast<int>(already_fed));
          frame = session_->StepBufferedBlock(pending_samples_.data(),
                                              kFrameSamples, true);
        } else {
          frame =
              session_->StepBlock(pending_samples_.data(), kFrameSamples, true);
        }
        if (gpu_gate_) {
          gpu_gate_->EndThinker(std::chrono::steady_clock::time_point::min());
        }
      });
      pending_samples_.clear();
      HandleFrameResult(frame);
      SendUnitDone(static_cast<double>(kFrameDurationMs));
    } else {
      FrameResult frame;
      RunOnWorker([&] { frame = session_->FinishEos(); });
      HandleFrameResult(frame);
    }
    if (talker_) {
      talker_->WaitIdle();
    }
    nlohmann::json ended_ev = {{"accepted_end_ms", AcceptedEndMs()},
                               {"padding_ms", PaddingMs()}};
    if (!client_event_id.empty()) {
      ended_ev["client_event_id"] = client_event_id;
    }
    SendEvent("sglang.input_audio.ended", ended_ev);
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

  SendError("invalid_request_error", "unsupported_event",
            "unsupported client event: " + type);
  return true;
}

} // namespace amphionlive
