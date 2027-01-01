// SPDX-License-Identifier: Apache-2.0
#include "common/asr_service.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <stdexcept>
#include <typeinfo>

#include "civetweb.h"
#include "common/audio.h"
#include "common/generation.h"
#include "common/http.h"
#include "common/service.h"
#include "common/transcription.h"
#include "common/worker.h"
#include "nlohmann/json.hpp"

#if !defined(__APPLE__)
#include <variant>

#include "mlx/backend/gpu/device_info.h"
#endif

namespace asr_service {

namespace {

namespace mx = mlx::core;
using omni_common::TranscriptionResult;
using omni_server::BadRequest;
using omni_server::CancelFlag;
using omni_server::Json;
using omni_server::ReadBody;
using omni_server::TranscriptionWorker;
using omni_server::WriteJson;
using omni_server::WriteResponse;

constexpr auto kHeartbeatInterval = std::chrono::milliseconds(250);
constexpr auto kPreviewHeartbeatInterval = std::chrono::milliseconds(50);

struct ServerState {
  TranscriptionWorker *worker = nullptr;
  const ServedModel *model = nullptr;
  std::string model_name;
};

// Speaker segments, for models that produce them.
void AddSegments(Json &body, const TranscriptionResult &result) {
  if (!result.segments.empty()) {
    body["segments"] = omni_common::SpeakerSegmentsJson(result.segments);
  } else {
  }
}

Json DoneEvent(const TranscriptionResult &result,
               bool include_generation_metadata) {
  Json event = {{"type", "transcript.text.done"}, {"text", result.text}};
  AddSegments(event, result);
  if (include_generation_metadata) {
    event["generation_metadata"] = {
        {"generated_token_count", result.generated_token_count},
        {"language",
         result.language.has_value() ? Json(*result.language) : Json()},
        {"finish_reason", omni_common::FinishReasonName(result.finish_reason)}};
    if (!result.window_texts.empty()) {
      event["generation_metadata"]["window_texts"] = result.window_texts;
    }
    if (result.reused_audio_token_count > 0) {
      event["generation_metadata"]["reused_audio_token_count"] =
          result.reused_audio_token_count;
    } else {
    }
    if (result.reused_prompt_token_count > 0) {
      event["generation_metadata"]["reused_prompt_token_count"] =
          result.reused_prompt_token_count;
    } else {
    }
    if (result.draft_statistics.verify_round_count > 0) {
      event["generation_metadata"]["verify_round_count"] =
          result.draft_statistics.verify_round_count;
      event["generation_metadata"]["proposed_draft_token_count"] =
          result.draft_statistics.proposed_token_count;
      event["generation_metadata"]["accepted_draft_token_count"] =
          result.draft_statistics.accepted_token_count;
    } else {
    }
  } else {
  }
  return event;
}

const Json &FailureEvent() {
  static const Json event = {{"type", "error"},
                             {"error",
                              {{"type", "server_error"},
                               {"code", "transcription_failed"},
                               {"message", "Transcription failed."}}}};
  return event;
}

bool WriteSse(mg_connection *connection, const std::string &payload) {
  const std::string line = "data: " + payload + "\n\n";
  return mg_write(connection, line.data(), line.size()) > 0;
}

int HandleTranscriptions(mg_connection *connection, void *data) {
  const auto *state = static_cast<ServerState *>(data);
  if (!omni_server::IsPost(connection)) {
    return WriteJson(connection, 405, {{"detail", "Method Not Allowed"}});
  } else {
  }
  const char *content_type = mg_get_header(connection, "Content-Type");
  const auto form = omni_common::ParseMultipartForm(
      content_type ? content_type : "", ReadBody(connection));
  if (!form.has_value() || form->count("file") == 0 ||
      !form->at("file").filename.has_value()) {
    return BadRequest(connection, "file is required");
  } else {
  }
  const std::string response_format = omni_common::NormalizeFormToken(
      TextField(*form, "response_format").value_or("json"));
  if (response_format != "json" && response_format != "text") {
    return BadRequest(connection, "response_format must be json or text");
  } else {
  }

  const auto read_flag = [&form](const std::string &field_name) {
    const auto flag = omni_common::ParseFormFlag(TextField(*form, field_name));
    if (!flag.has_value()) {
      throw std::invalid_argument(field_name + " must be a boolean");
    } else {
      return *flag;
    }
  };
  bool stream;
  bool include_generation_metadata;
  bool preview;
  Transcription transcription;
  try {
    stream = read_flag("stream");
    include_generation_metadata = read_flag("include_generation_metadata");
    preview = read_flag("preview");
    if (include_generation_metadata && !stream) {
      return BadRequest(connection,
                        "include_generation_metadata requires stream=true");
    } else {
    }
    transcription = state->model->Prepare(
        omni_common::DecodeWav(form->at("file").value), *form);
  } catch (const std::invalid_argument &error) {
    return BadRequest(connection, error.what());
  } catch (const std::out_of_range &) {
    return BadRequest(connection, "a numeric field is out of range");
  }
  const CancelFlag cancel = omni_server::NewCancelFlag();
  auto promise = std::make_shared<std::promise<TranscriptionResult>>();
  std::future<TranscriptionResult> future = promise->get_future();
  state->worker->Submit(std::move(transcription), cancel,
                        [promise](std::optional<TranscriptionResult> result,
                                  std::exception_ptr error) {
                          if (error) {
                            promise->set_exception(error);
                          } else {
                            promise->set_value(std::move(*result));
                          }
                        });
  if (!stream) {
    try {
      const TranscriptionResult result = future.get();
      if (response_format == "text") {
        WriteResponse(connection, 200, "OK", "text/plain; charset=utf-8",
                      result.text);
        return 200;
      } else {
      }
      Json body = {{"text", result.text}};
      AddSegments(body, result);
      return WriteJson(connection, 200, body);
    } catch (...) {
      return WriteJson(connection, 500, {{"detail", "Transcription failed."}});
    }
  } else {
  }
  mg_printf(connection, "HTTP/1.1 200 OK\r\nContent-Type: "
                        "text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n");
  // Note (Jiaxin Deng): SSE comment heartbeats fail to write once the peer is
  // gone, which cancels the decode it was waiting for.
  const auto heartbeat_interval =
      preview ? kPreviewHeartbeatInterval : kHeartbeatInterval;
  while (future.wait_for(heartbeat_interval) != std::future_status::ready) {
    if (mg_write(connection, ":\n\n", 3) <= 0) {
      cancel->store(true);
    } else {
    }
  }
  try {
    const TranscriptionResult result = future.get();
    WriteSse(connection, DoneEvent(result, include_generation_metadata).dump());
  } catch (const omni_common::GenerationCancelled &) {
    return 200;
  } catch (const std::exception &error) {
    std::cerr << "transcription failed: " << typeid(error).name() << "\n";
    WriteSse(connection, FailureEvent().dump());
  }
  WriteSse(connection, "[DONE]");
  return 200;
}

struct SocketState {
  std::shared_ptr<omni_server::RealtimeConnection> session;
  std::string fragments;
};

void SocketReady(mg_connection *connection, void *data) {
  const auto *factory = static_cast<const RealtimeFactory *>(data);
  auto *socket = new SocketState();
  socket->session = (*factory)([connection](const std::string &text) {
    return omni_server::SendWebSocketText(connection, text);
  });
  mg_set_user_connection_data(connection, socket);
}

int SocketData(mg_connection *connection, int bits, char *data, size_t length,
               void *) {
  auto *socket =
      static_cast<SocketState *>(mg_get_user_connection_data(connection));
  const int opcode = bits & 0x0F;
  if (socket == nullptr || opcode == MG_WEBSOCKET_OPCODE_CONNECTION_CLOSE) {
    return 0;
  } else if (opcode == MG_WEBSOCKET_OPCODE_PING) {
    mg_lock_connection(connection);
    mg_websocket_write(connection, MG_WEBSOCKET_OPCODE_PONG, data, length);
    mg_unlock_connection(connection);
    return 1;
  } else if (opcode == MG_WEBSOCKET_OPCODE_PONG) {
    return 1;
  } else {
  }
  socket->fragments.append(data, length);
  if ((bits & 0x80) == 0) {
    return 1;
  } else {
  }
  const std::string message = std::move(socket->fragments);
  socket->fragments.clear();
  nlohmann::json event;
  try {
    event = nlohmann::json::parse(message);
  } catch (const nlohmann::json::exception &) {
    socket->session->SendError("invalid_request_error", "invalid_json",
                               "Events must be JSON.");
    return 1;
  }
  if (!event.is_object()) {
    return 0;
  } else {
  }
  try {
    return socket->session->Handle(event) ? 1 : 0;
  } catch (const std::exception &error) {
    // Note (Jiaxin Deng): log the type alone, never audio or text.
    std::cerr << "realtime session failed: " << typeid(error).name() << "\n";
    return 0;
  }
}

void SocketClosed(const mg_connection *connection, void *) {
  auto *socket =
      static_cast<SocketState *>(mg_get_user_connection_data(connection));
  if (socket != nullptr) {
    socket->session->Close();
    delete socket;
  } else {
  }
}

// Fails the load on a machine MLX's CUDA backend cannot run on; MLX itself
// would fail later with an unrelated error.
void RequireGpu() {
#if !defined(__APPLE__)
  if (mlx::core::gpu::device_count() == 0) {
    throw std::runtime_error("no usable NVIDIA GPU: none found, or its driver "
                             "is missing or older than CUDA 13's");
  }
  const auto &info = mlx::core::gpu::device_info(0);
  const size_t major = std::get<size_t>(info.at("compute_capability_major"));
  const size_t minor = std::get<size_t>(info.at("compute_capability_minor"));
  if (major * 10 + minor < 75) {
    throw std::runtime_error(
        "no usable NVIDIA GPU: compute capability " + std::to_string(major) +
        "." + std::to_string(minor) + ", CUDA 13 needs 7.5 (Turing) or newer");
  }
#endif
}

class AsrService : public omni_server::Service {
public:
  AsrService(const std::filesystem::path &directory, const ModelLoader &load,
             int max_batch,
             const std::optional<omni_server::BatchRunner> &batch_runner) {
    worker_ = std::make_unique<TranscriptionWorker>(
        [&]() {
          RequireGpu();
          model_ = load(directory);
          model_->WarmKernels();
        },
        [this]() { model_->ReleaseIdleMemory(); }, max_batch, batch_runner);
  }

  void SetModelName(const std::string &model_name,
                    bool has_chosen_model_name) override {
    model_->set_model_name(model_name, has_chosen_model_name);
  }

  void Register(mg_context *context, const std::string &model_name) override {
    state_ = {worker_.get(), model_.get(), model_name};
    if (model_->Transcribes()) {
      mg_set_request_handler(context, "/v1/audio/transcriptions$",
                             HandleTranscriptions, &state_);
    } else {
    }
    model_->AddHandlers(context, *worker_);
  }

  std::map<std::string, int> RequestStates() const override {
    return model_->RequestStates(*worker_);
  }

  void CancelAll() override { worker_->CancelAll(); }

private:
  std::unique_ptr<ServedModel> model_;
  std::unique_ptr<TranscriptionWorker> worker_;
  ServerState state_;
};

} // namespace

void ServedModel::WarmKernels() {
#if !defined(__APPLE__)
  if (!Transcribes()) {
    return;
  } else {
  }
  // Note (Jiaxin Deng): 8 s of a voice-like buzz: the encoders' rows reach the
  // quantized matmul's 64-row tiles, and a pure tone ends some decoders at
  // once.
  std::vector<float> tone(8 * omni_common::kSampleRate);
  for (size_t index = 0; index < tone.size(); ++index) {
    const float time = static_cast<float>(index) / omni_common::kSampleRate;
    float sample = 0.0f;
    for (int harmonic = 1; harmonic <= 20; ++harmonic) {
      sample +=
          std::sin(2.0f * 3.14159265f * 120.0f * harmonic * time) / harmonic;
    }
    tone[index] =
        0.05f * sample * (1.0f - std::cos(2.0f * 3.14159265f * 4.0f * time));
  }
  try {
    const std::atomic<bool> cancel{false};
    Prepare(std::move(tone), {})(cancel);
  } catch (const std::exception &error) {
    std::cerr << "kernel warm-up failed: " << error.what() << std::endl;
  }
#endif
}

void ServedModel::ReleaseIdleMemory() {
  // Note (khazic): a decode keeps MLX's buffer cache, since freeing every
  // step's buffers slows each token; an idle server returns it, so it
  // holds only the model. The synchronize lets the step a decode queued
  // before it stopped return its buffers first.
  mx::synchronize();
  mx::clear_cache();
}

std::optional<std::string> TextField(const FormFields &form,
                                     const std::string &name) {
  return omni_server::Field(form, name);
}

std::optional<int> IntegerField(const FormFields &form,
                                const std::string &name) {
  const std::optional<std::string> text = TextField(form, name);
  if (!text.has_value() || text->empty()) {
    return std::nullopt;
  } else {
  }
  size_t parsed = 0;
  int value = 0;
  try {
    value = std::stoi(*text, &parsed);
  } catch (const std::logic_error &) {
    // Note (khazic): parsed stays 0, so the check below names the field.
  }
  if (parsed != text->size()) {
    throw std::invalid_argument(name + " must be an integer");
  } else {
  }
  return value;
}

std::optional<float> NumberField(const FormFields &form,
                                 const std::string &name) {
  const std::optional<std::string> text = TextField(form, name);
  if (!text.has_value() || text->empty()) {
    return std::nullopt;
  } else {
  }
  size_t parsed = 0;
  float value = 0;
  try {
    value = std::stof(*text, &parsed);
  } catch (const std::logic_error &) {
    // Note (khazic): parsed stays 0, so the check below names the field.
  }
  if (parsed != text->size() || !std::isfinite(value)) {
    throw std::invalid_argument(name + " must be a finite number");
  } else {
  }
  return value;
}

void AddRealtimeHandler(mg_context *context, const RealtimeFactory &factory) {
  mg_set_websocket_handler(context, "/v1/realtime", nullptr, SocketReady,
                           SocketData, SocketClosed,
                           const_cast<RealtimeFactory *>(&factory));
}

omni_server::ServedKind CreateServedKind(const ServedKind &kind) {
  return {
      kind.model_kind,
      [load = kind.load, max_batch = kind.max_batch,
       batch_runner =
           kind.batch_runner](const std::filesystem::path &directory) {
        return std::make_unique<AsrService>(
            directory, load, max_batch ? max_batch() : 1, batch_runner);
      },
      kind.flags,
      kind.check_flags,
  };
}

int Serve(int argc, char **argv, const std::vector<ServedKind> &kinds) {
  std::vector<omni_server::ServedKind> services;
  for (const auto &kind : kinds) {
    services.push_back(CreateServedKind(kind));
  }
  return omni_server::Serve(argc, argv, services);
}

} // namespace asr_service
