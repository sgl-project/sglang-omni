// SPDX-License-Identifier: Apache-2.0
#include "amphionlive/amphionlive_realtime.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

#include "common/http.h"
#include "common/text.h"

namespace amphionlive {

namespace {

using omni_server::OptionalStringField;

// The limits of the CUDA server.
constexpr size_t kMaxInstructionCharacters = 12000;
constexpr size_t kMaxCallOutputCharacters = 3000;

nlohmann::json InputFormat() {
  return {{"type", "audio/pcm"}, {"rate", kInputSampleRate}};
}

nlohmann::json OutputFormat(const qwen3_tts::StreamingTtsEngine *talker) {
  return {{"type", "audio/pcm"},
          {"rate", talker != nullptr ? talker->output_sample_rate() : 24000}};
}

bool IsBlank(const std::string &text) {
  return text.find_first_not_of(" \t\r\n") == std::string::npos;
}

double SamplesToMs(int64_t samples) {
  return static_cast<double>(samples) * 1000.0 / kInputSampleRate;
}

// object[key], or an empty object when it is missing or null.
nlohmann::json ObjectField(const nlohmann::json &object, const char *key) {
  const nlohmann::json field = object.value(key, nlohmann::json());
  if (field.is_null()) {
    return nlohmann::json::object();
  } else if (!field.is_object()) {
    throw std::invalid_argument(std::string(key) + " must be an object");
  } else {
    return field;
  }
}

std::string MessageText(const nlohmann::json &item) {
  std::string text;
  for (const nlohmann::json &part :
       item.value("content", nlohmann::json::array())) {
    if (part.is_object()) {
      text += OptionalStringField(part, "text", "");
    } else {
    }
  }
  return text;
}

} // namespace

nlohmann::json Capabilities(const qwen3_tts::StreamingTtsEngine *talker) {
  nlohmann::json capabilities = {
      {"interaction", "native"},
      {"native_full_duplex", true},
      {"proactive_output", false},
      {"turn_control", {nullptr}},
      {"client_commit", false},
      {"input_modalities", {"audio", "text"}},
      {"output_modalities", talker != nullptr
                                ? nlohmann::json({"audio", "text"})
                                : nlohmann::json({"text"})},
      {"input_audio_format", InputFormat()},
      {"output_audio_format", OutputFormat(talker)},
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
      {"engine_options", {"mode", "prompt_language"}},
      {"function_names", {"delegate", "memory"}},
  };
  if (talker != nullptr) {
    capabilities["voices"] = talker->model().speaker_names();
  } else {
  }
  return capabilities;
}

AmphionLiveRealtimeSession::AmphionLiveRealtimeSession(
    const AmphionLiveEngine &engine,
    const qwen3_tts::StreamingTtsEngine *talker,
    omni_server::TranscriptionWorker &worker,
    omni_common::GpuTurnGate &gpu_gate, std::atomic<bool> &is_active,
    Sender sender)
    : RealtimeConnection(std::move(sender)), engine_(engine),
      talker_engine_(talker), worker_(worker), gpu_gate_(gpu_gate),
      session_slot_(&is_active) {
  SendEvent("session.created", {{"session", {{"id", session_id()}}}});
}

AmphionLiveRealtimeSession::~AmphionLiveRealtimeSession() { Close(); }

void AmphionLiveRealtimeSession::Close() {
  RealtimeConnection::Close();
  talker_.reset();
  if (session_slot_.owned()) {
    gpu_gate_.ClearDeadline();
    session_slot_.Release();
  } else {
  }
}

bool AmphionLiveRealtimeSession::RunOnWorker(
    const std::function<void()> &work) {
  try {
    worker_.Transcribe(
        [&work](const std::atomic<bool> &) {
          work();
          return omni_common::TranscriptionResult{};
        },
        cancel_);
    return true;
  } catch (const std::exception &) {
    ReportDecodeFailure(std::current_exception());
    return false;
  }
}

void AmphionLiveRealtimeSession::SendEvent(const char *type,
                                           const nlohmann::json &fields) {
  Send(omni_server::MakeRealtimeEvent(type, fields));
}

void AmphionLiveRealtimeSession::SendAnswer(const char *type,
                                            nlohmann::json fields,
                                            const nlohmann::json &message) {
  const std::string event_id = OptionalStringField(message, "event_id", "");
  if (!event_id.empty()) {
    fields["client_event_id"] = event_id;
  } else {
  }
  SendEvent(type, fields);
}

void AmphionLiveRealtimeSession::SendRequestError(const char *code,
                                                  const std::string &message) {
  SendError("invalid_request_error", code, message);
}

double AmphionLiveRealtimeSession::AcceptedMs() const {
  return SamplesToMs(accepted_samples_);
}

double AmphionLiveRealtimeSession::PaddingMs() const {
  const int64_t remainder = accepted_samples_ % kFrameSamples;
  return remainder == 0 ? 0.0 : SamplesToMs(kFrameSamples - remainder);
}

void AmphionLiveRealtimeSession::OpenResponse(std::optional<int> reply_id) {
  const std::string suffix = reply_id.has_value()
                                 ? "r" + std::to_string(*reply_id)
                                 : "s" + std::to_string(response_count_);
  ++response_count_;
  Response response;
  response.id = session_id() + "-" + suffix;
  response.item_id = response.id + "-item";
  response.reply_id = reply_id;
  response_ = std::move(response);
  Send(omni_server::MakeResponseCreatedEvent(response_->id));
}

void AmphionLiveRealtimeSession::CloseResponse(const std::string &status,
                                               const std::string &reason) {
  const bool is_text_only = talker_ == nullptr;
  const nlohmann::json position = {{"response_id", response_->id},
                                   {"item_id", response_->item_id},
                                   {"output_index", 0},
                                   {"content_index", 0}};
  nlohmann::json text_done = position;
  text_done[is_text_only ? "text" : "transcript"] = response_->transcript;
  SendEvent(is_text_only ? "response.output_text.done"
                         : "response.output_audio_transcript.done",
            text_done);
  if (response_->has_audio) {
    SendEvent("response.output_audio.done", position);
  } else {
  }
  Send(omni_server::MakeResponseDoneEvent(response_->id, response_->item_id,
                                          status, reason, response_->transcript,
                                          is_text_only));
  response_.reset();
}

void AmphionLiveRealtimeSession::CloseEndedResponse() {
  const bool has_speech = talker_ != nullptr && response_->reply_id.has_value();
  if (!response_->text_end.has_value() ||
      (has_speech && !response_->speech_end.has_value())) {
    return;
  } else if (response_->speech_end == qwen3_tts::SpeechEnd::kFailed) {
    CloseResponse("failed", "speech_error");
  } else if (response_->speech_end == qwen3_tts::SpeechEnd::kTruncated) {
    CloseResponse("incomplete", "max_output_tokens");
  } else {
    const auto [status, reason] =
        omni_server::NativeTerminalForReason(*response_->text_end);
    CloseResponse(status, reason);
  }
}

void AmphionLiveRealtimeSession::HandleSpeech(
    const qwen3_tts::SpeechChunk &chunk) {
  std::lock_guard<std::mutex> lock(response_mutex_);
  if (!response_.has_value() || response_->reply_id != chunk.reply_id) {
    // The reply was cut off while this chunk was on its way.
    return;
  } else if (chunk.end.has_value()) {
    response_->speech_end = chunk.end;
    CloseEndedResponse();
  } else {
    response_->has_audio = true;
    Send(omni_server::MakeOutputDeltaEvent(
        "response.output_audio.delta", response_->id, response_->item_id,
        omni_server::EncodeBase64(chunk.pcm16)));
  }
}

void AmphionLiveRealtimeSession::SendToolCall(const ParsedToolCall &call) {
  const bool is_alone = !response_.has_value();
  if (is_alone) {
    OpenResponse(std::nullopt);
  } else {
  }
  ++response_->call_count;
  const std::string call_id =
      response_->id + "-call-" + std::to_string(response_->call_count);
  unanswered_call_ids_.insert(call_id);
  SendEvent("response.function_call_arguments.done",
            {{"response_id", response_->id},
             {"item_id", call_id + "-item"},
             {"output_index", response_->call_count},
             {"call_id", call_id},
             {"name", call.name},
             {"arguments", nlohmann::json(call.arguments).dump()}});
  if (is_alone) {
    CloseResponse("completed", "tool_call");
  } else {
  }
}

void AmphionLiveRealtimeSession::HandleFrame(const FrameResult &frame) {
  std::lock_guard<std::mutex> lock(response_mutex_);
  context_exhausted_ = frame.context_exhausted;
  if (frame.reply_started) {
    // Only one reply is ever heard: a new one cuts off what is left of the
    // last one's speech.
    if (talker_ != nullptr) {
      talker_->Interrupt();
      talker_->StartReply(*frame.reply_id);
    } else {
    }
    if (response_.has_value()) {
      const auto [status, reason] =
          omni_server::NativeTerminalForReason("next_reply");
      CloseResponse(status, reason);
    } else {
    }
    OpenResponse(frame.reply_id);
  } else {
  }
  if (!frame.reply_text_delta.empty() && response_.has_value()) {
    response_->transcript += frame.reply_text_delta;
    Send(omni_server::MakeOutputDeltaEvent(
        talker_ != nullptr ? "response.output_audio_transcript.delta"
                           : "response.output_text.delta",
        response_->id, response_->item_id, frame.reply_text_delta));
    if (talker_ != nullptr) {
      talker_->PushText(*response_->reply_id, frame.reply_text_delta);
    } else {
    }
  } else {
  }
  if (!frame.tool_call_error.empty()) {
    std::cerr << "amphionlive: dropped a call: " << frame.tool_call_error
              << "\n";
  } else {
  }
  for (const ParsedToolCall &call : frame.tool_calls) {
    SendToolCall(call);
  }
  if (!response_.has_value()) {
    return;
  } else if (frame.yield_fired) {
    if (talker_ != nullptr) {
      talker_->Interrupt();
    } else {
    }
    const auto [status, reason] = omni_server::NativeTerminalForReason("yield");
    CloseResponse(status, reason);
  } else if (frame.reply_finished) {
    if (talker_ != nullptr) {
      talker_->FinishReply(*response_->reply_id);
    } else {
    }
    if (!frame.reply_text.empty()) {
      response_->transcript = frame.reply_text;
    } else {
    }
    response_->text_end = frame.reply_done_reason;
    CloseEndedResponse();
  } else {
  }
}

bool AmphionLiveRealtimeSession::Handle(const nlohmann::json &message) {
  std::string type;
  try {
    type = OptionalStringField(message, "type", "");
    OptionalStringField(message, "event_id", "");
  } catch (const std::invalid_argument &error) {
    SendRequestError("invalid_event", error.what());
    return true;
  }
  if (type == "session.update") {
    return UpdateSession(message);
  } else if (type == "session.close") {
    return CloseSession(message);
  } else if (type != "input_audio_buffer.append" &&
             type != "input_audio_buffer.commit" &&
             type != "sglang.input_audio.end" &&
             type != "conversation.item.create" && type != "response.cancel") {
    SendRequestError("unsupported_event", "unsupported client event: " + type);
    return true;
  } else if (session_ == nullptr) {
    SendRequestError("invalid_state", "send session.update before " + type);
    return true;
  } else if (type == "response.cancel") {
    return CancelResponse();
  } else if (has_ended_) {
    SendRequestError("invalid_state", "input audio has already ended");
    return true;
  } else if (type == "input_audio_buffer.append") {
    return AppendAudio(message);
  } else if (type == "conversation.item.create") {
    return CreateItem(message);
  } else {
    return EndAudio(message);
  }
}

AmphionLiveRealtimeSession::Settings
AmphionLiveRealtimeSession::ReadSettings(const nlohmann::json &message) const {
  const nlohmann::json session = ObjectField(message, "session");
  const nlohmann::json extension = ObjectField(session, "sglang");
  const nlohmann::json options = ObjectField(extension, "engine");
  for (const auto &[name, value] : options.items()) {
    if (name != "mode" && name != "prompt_language") {
      throw std::invalid_argument("unsupported engine option: " + name);
    } else {
    }
  }
  const Settings settings{
      .instructions = OptionalStringField(session, "instructions", ""),
      .mode =
          OptionalStringField(options, "mode", engine_.options().default_mode),
      .prompt_language = OptionalStringField(
          options, "prompt_language", engine_.options().default_language),
      .voice = omni_common::AsciiLowercase(
          OptionalStringField(extension, "voice", "")),
  };
  if (omni_common::CodePointCount(settings.instructions) >
      kMaxInstructionCharacters) {
    throw std::invalid_argument("instructions exceed " +
                                std::to_string(kMaxInstructionCharacters) +
                                " characters");
  } else if (settings.mode != "qa" && settings.mode != "delegation") {
    throw std::invalid_argument("mode must be qa or delegation");
  } else if (settings.prompt_language != "en" &&
             settings.prompt_language != "zh") {
    throw std::invalid_argument("prompt_language must be en or zh");
  } else if (!settings.voice.empty() &&
             (talker_engine_ == nullptr ||
              !talker_engine_->model().speaker_ids().contains(
                  settings.voice))) {
    throw std::invalid_argument("voice is unavailable: " + settings.voice);
  } else {
    return settings;
  }
}

bool AmphionLiveRealtimeSession::UpdateSession(const nlohmann::json &message) {
  if (session_ != nullptr) {
    SendRequestError("invalid_state",
                     "session.update is accepted once per session");
    return true;
  } else {
  }
  Settings settings;
  try {
    settings = ReadSettings(message);
    // Throws when the bundle has no prompt in the language.
    RenderSystemPromptText(engine_.config(), settings.mode,
                           settings.prompt_language, settings.instructions);
    const nlohmann::json format =
        ObjectField(message, "session")
            .value(nlohmann::json::json_pointer("/audio/input/format"),
                   nlohmann::json());
    if (!format.is_null() && format != InputFormat()) {
      SendRequestError("invalid_input_audio_format",
                       "this server takes audio/pcm at 16000 Hz");
      return true;
    } else {
    }
  } catch (const std::exception &error) {
    SendRequestError("invalid_session", error.what());
    return true;
  }
  if (!session_slot_.TryAcquire()) {
    SendRequestError("server_busy",
                     "only one active realtime session is supported at a time");
    return false;
  } else {
  }

  const bool has_started = RunOnWorker([&] {
    omni_common::GpuTurnGate::ForegroundGuard guard(&gpu_gate_);
    session_ = std::make_unique<AmphionLiveSession>(
        engine_, [this] { gpu_gate_.YieldForeground(); });
    session_->Start(settings.mode, settings.prompt_language,
                    settings.instructions);
    if (talker_engine_ != nullptr) {
      talker_ = std::make_unique<qwen3_tts::StreamingTtsSession>(
          *talker_engine_,
          talker_engine_->Voice(settings.voice, settings.prompt_language),
          [this](const qwen3_tts::SpeechChunk &chunk) { HandleSpeech(chunk); },
          [this](bool speaking, int reply_id) {
            session_->UpdateTalkerSpeaking(speaking, reply_id);
          },
          &gpu_gate_);
    } else {
    }
  });
  if (!has_started) {
    Close();
    return false;
  } else {
  }
  const nlohmann::json capabilities = Capabilities(talker_engine_);
  SendAnswer("session.updated",
             {{"session",
               {{"id", session_id()},
                {"object", "realtime.session"},
                {"type", "realtime"},
                {"instructions", settings.instructions},
                {"output_modalities", capabilities.at("output_modalities")},
                {"audio",
                 {{"input", {{"format", InputFormat()}}},
                  {"output", {{"format", OutputFormat(talker_engine_)}}}}},
                {"sglang", {{"granted", capabilities}}}}},
              {"capabilities", capabilities}},
             message);
  return true;
}

bool AmphionLiveRealtimeSession::StepPendingBlock(bool is_end) {
  const int heard_count =
      std::min(static_cast<int>(pending_samples_.size()), kFrameSamples);
  pending_samples_.resize(
      std::max(pending_samples_.size(), static_cast<size_t>(kFrameSamples)),
      0.0f);
  const bool has_stepped = RunOnWorker([&] {
    FrameResult frame;
    {
      std::optional<std::chrono::steady_clock::time_point> next_due;
      if (!is_end) {
        next_block_due_ = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(kFrameDurationMs);
        next_due = next_block_due_;
      } else {
      }
      omni_common::GpuTurnGate::ForegroundGuard guard(&gpu_gate_, next_due);
      frame = session_->StepBlock(pending_samples_.data(), fed_count_, is_end);
    }
    HandleFrame(frame);
  });
  if (!has_stepped) {
    return false;
  } else {
  }
  pending_samples_.erase(pending_samples_.begin(),
                         pending_samples_.begin() + kFrameSamples);
  fed_count_ = 0;
  Send(omni_server::MakeUnitDoneEvent(unit_count_++, kFrameDurationMs,
                                      SamplesToMs(heard_count)));
  return true;
}

bool AmphionLiveRealtimeSession::AppendAudio(const nlohmann::json &message) {
  if (context_exhausted_) {
    SendRequestError("context_exhausted",
                     "the session reached its context limit");
    return true;
  } else {
  }
  const auto samples =
      AppendedSamples(message.value("audio", nlohmann::json()));
  if (!samples.has_value()) {
    return true;
  } else {
  }
  accepted_samples_ += static_cast<int64_t>(samples->size());
  pending_samples_.insert(pending_samples_.end(), samples->begin(),
                          samples->end());
  const nlohmann::json extension = message.value("sglang", nlohmann::json());
  SendAnswer(
      "sglang.input_audio.accepted",
      {{"seq", extension.is_object() ? extension.value("seq", nlohmann::json())
                                     : nlohmann::json()},
       {"accepted_end_ms", AcceptedMs()},
       {"padding_ms", PaddingMs()}},
      message);

  while (!context_exhausted_ && pending_samples_.size() >= kFrameSamples) {
    if (!StepPendingBlock(/*is_end=*/false)) {
      return false;
    } else {
    }
  }
  const int new_count = static_cast<int>(pending_samples_.size()) - fed_count_;
  if (context_exhausted_ || new_count == 0) {
    return true;
  } else {
  }
  // The encoder may start on part of a block, which only then needs the GPU.
  const bool has_fed = RunOnWorker([&] {
    omni_common::GpuTurnGate::ForegroundGuard guard(
        session_->StartsEncoder(new_count) ? &gpu_gate_ : nullptr,
        next_block_due_);
    session_->FeedAudio(pending_samples_.data() + fed_count_, new_count);
  });
  fed_count_ += new_count;
  return has_fed;
}

bool AmphionLiveRealtimeSession::CreateItem(const nlohmann::json &message) {
  const nlohmann::json item = message.value("item", nlohmann::json());
  std::string role;
  std::string text;
  std::string call_id;
  try {
    if (!item.is_object()) {
      throw std::invalid_argument("item must be an object");
    } else {
    }
    const std::string type = OptionalStringField(item, "type", "");
    if (type == "function_call_output") {
      role = "tool";
      call_id = OptionalStringField(item, "call_id", "");
      text = OptionalStringField(item, "output", "");
      std::lock_guard<std::mutex> lock(response_mutex_);
      if (!unanswered_call_ids_.contains(call_id)) {
        SendRequestError("unknown_call_id",
                         "call_id names no function call awaiting output");
        return true;
      } else if (omni_common::CodePointCount(text) > kMaxCallOutputCharacters) {
        throw std::invalid_argument("function call output exceeds " +
                                    std::to_string(kMaxCallOutputCharacters) +
                                    " characters");
      } else {
      }
    } else if (type == "message") {
      role = "user";
      text = MessageText(item);
    } else {
      SendRequestError("unsupported_item_type",
                       "unsupported item type: " + type);
      return true;
    }
    if (IsBlank(text)) {
      throw std::invalid_argument("the item's text is blank");
    } else {
    }
  } catch (const std::invalid_argument &error) {
    SendRequestError("invalid_item", error.what());
    return true;
  }

  bool has_room = false;
  if (!RunOnWorker([&] { has_room = session_->InsertMessage(role, text); })) {
    return false;
  } else if (!has_room) {
    SendRequestError("context_exhausted",
                     "the item exceeds the remaining context");
    return true;
  } else {
  }
  {
    std::lock_guard<std::mutex> lock(response_mutex_);
    unanswered_call_ids_.erase(call_id);
  }
  SendEvent("conversation.item.created", {{"item", item}});
  return true;
}

bool AmphionLiveRealtimeSession::EndAudio(const nlohmann::json &message) {
  has_ended_ = true;
  SendAnswer("sglang.input_audio.ended",
             {{"accepted_end_ms", AcceptedMs()},
              {"tail_policy", "pad"},
              {"padding_ms", PaddingMs()}},
             message);
  // Only a session out of context leaves audio behind.
  const double discarded_ms =
      context_exhausted_
          ? SamplesToMs(static_cast<int64_t>(pending_samples_.size()))
          : 0.0;
  const bool has_finished =
      !context_exhausted_ && !pending_samples_.empty()
          ? StepPendingBlock(/*is_end=*/true)
          : RunOnWorker([&] {
              FrameResult frame;
              {
                omni_common::GpuTurnGate::ForegroundGuard guard(&gpu_gate_);
                frame = session_->FinishEos();
              }
              HandleFrame(frame);
            });
  if (!has_finished) {
    return false;
  } else {
  }
  if (talker_ != nullptr) {
    talker_->WaitIdle();
  } else {
  }
  SendAnswer("sglang.input_audio.drained",
             {{"accepted_end_ms", AcceptedMs()},
              {"consumed_ms", AcceptedMs() - discarded_ms},
              {"discarded_ms", discarded_ms},
              {"padding_ms", PaddingMs()}},
             message);
  return true;
}

bool AmphionLiveRealtimeSession::CancelResponse() {
  return RunOnWorker([&] {
    std::lock_guard<std::mutex> lock(response_mutex_);
    // The talker first: until it stops, its reply still counts as speaking.
    if (talker_ != nullptr) {
      talker_->Interrupt();
    } else {
    }
    session_->CancelReply();
    if (response_.has_value()) {
      CloseResponse("cancelled", "client_cancelled");
    } else {
    }
  });
}

bool AmphionLiveRealtimeSession::CloseSession(const nlohmann::json &message) {
  if (talker_ != nullptr) {
    talker_->Interrupt();
  } else {
  }
  {
    std::lock_guard<std::mutex> lock(response_mutex_);
    if (response_.has_value()) {
      CloseResponse("cancelled", "client_closed");
    } else {
    }
  }
  SendAnswer("session.closed", {{"reason", "client_closed"}}, message);
  return false;
}

} // namespace amphionlive
