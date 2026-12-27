// SPDX-License-Identifier: Apache-2.0
// The servers' shared protocol around stand-in models, for the protocol tests:
// no checkpoint is read and no model runs.
//
//   stub_server --supervised
//       --model-kind stub_asr|stub_speech|stub_ming_tts|stub_gpt_sovits|
//           stub_gpt_sovits_v5|stub_chat
//       --model-directory DIR [--load-delay-ms N] [--max-queued-requests N]
//       [--request-timeout-s S] [--allowed-local-media-path DIR]
//
// stub_asr transcribes audio to its decoded sample count, with the language
// and max_new_tokens fields as its generation metadata, and serves
// /v1/realtime, where transcription.done answers the sample count appended.
// stub_speech answers chunks chunks of chunk_samples silent samples, on
// /v1/audio/speech and as /generate's JSON. Both read an outcome field: "fail"
// throws, "block" runs, past any chunks, until it is cancelled or its deadline
// passes, and stub_asr's "segments" returns one speaker segment.
// stub_ming_tts reads a request as ming_tts_server does and answers its
// reference's 16 kHz samples as silence, with the acoustic patch limit as its
// completion tokens and the reference's 44.1 kHz sample count as its prompt
// tokens. stub_gpt_sovits and stub_gpt_sovits_v5 read one as gpt_sovits_server
// does with a v2ProPlus and a v5turbo checkpoint, and answer the synthesis it
// asks for as JSON, each byte one sample.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/asr_service.h"
#include "common/generation.h"
#include "common/http.h"
#include "common/realtime_connection.h"
#include "common/service.h"
#include "common/speech_service.h"
#include "common/transcription.h"
#include "gpt_sovits/gpt_sovits_request.h"
#include "ming3_audio/ming3_audio_service.h"
#include "ming_tts/ming_tts_request.h"

namespace {

using speech_service::FieldOr;
using speech_service::Json;

constexpr auto kBlockPollInterval = std::chrono::milliseconds(10);
// Unlike Voxt's 16 kHz input, so a test sees which rate a header reports.
constexpr int kSpeechSampleRate = 24000;
constexpr size_t kMaxRequestBodyBytes = 64 * 1024;
constexpr int kChatPromptTokenCount = 17;
constexpr int kChatCompletionTokenCount = 3;

class StubRealtimeConnection : public omni_server::RealtimeConnection {
public:
  using RealtimeConnection::RealtimeConnection;

  bool Handle(const nlohmann::json &message) override {
    const nlohmann::json type = message.value("type", nlohmann::json());
    if (type == "session.update") {
      if (ManualTurnSession(message).has_value()) {
        Send({{"type", "transcription_session.updated"}});
      } else {
      }
      return true;
    } else if (type == "input_audio_buffer.append") {
      const std::optional<std::vector<float>> samples =
          AppendedSamples(message.value("audio", nlohmann::json()));
      appended_sample_count_ += samples.has_value() ? samples->size() : 0;
      return true;
    } else if (type == "transcription.done") {
      Send({{"type", "transcription.completed"},
            {"text", std::to_string(appended_sample_count_)}});
      return false;
    } else {
      SendError("invalid_request_error", "invalid_event",
                "Unknown event type.");
      return true;
    }
  }

private:
  size_t appended_sample_count_ = 0;
};

class StubAsrModel : public asr_service::ServedModel {
public:
  void ReleaseIdleMemory() override {}
  asr_service::Transcription
  Prepare(std::vector<float> samples,
          const asr_service::FormFields &form) const override {
    const std::string outcome =
        asr_service::TextField(form, "outcome").value_or("text");
    const std::optional<std::string> language =
        asr_service::TextField(form, "language");
    const int max_new_tokens =
        asr_service::IntegerField(form, "max_new_tokens").value_or(0);
    return [outcome, language, max_new_tokens,
            sample_count = samples.size()](const std::atomic<bool> &cancel) {
      if (outcome == "fail") {
        throw std::runtime_error("stub transcription failed");
      } else if (outcome == "block") {
        while (!cancel.load()) {
          std::this_thread::sleep_for(kBlockPollInterval);
        }
        throw omni_common::GenerationCancelled();
      } else {
      }
      omni_common::TranscriptionResult result;
      result.text = std::to_string(sample_count);
      result.language = language;
      result.generated_token_count = max_new_tokens;
      result.finish_reason = omni_common::FinishReason::kStop;
      if (outcome == "segments") {
        result.segments.push_back({.start_seconds = 0.5,
                                   .end_seconds = 1.5,
                                   .speaker = "S01",
                                   .text = result.text});
      } else if (outcome == "draft") {
        result.draft_statistics = {2, 7, 3};
      } else {
      }
      return result;
    };
  }

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &) override {
    asr_service::AddRealtimeHandler(context, realtime_factory_);
  }

private:
  const asr_service::RealtimeFactory realtime_factory_ =
      [](omni_server::RealtimeConnection::Sender sender) {
        return std::make_shared<StubRealtimeConnection>(std::move(sender));
      };
};

class StubSpeechModel : public speech_service::SpeechServedModel {
public:
  using SpeechServedModel::SpeechServedModel;
  void ReleaseIdleMemory() override {}

  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override {
    SpeechServedModel::AddHandlers(context, worker);
    mg_set_request_handler(context, "/generate$", HandleGenerate, this);
  }

protected:
  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    speech_service::SpeechJob job = speech_service::ParseCommonFields(body);
    job.model = speech_service::ParseModel(body);
    const std::string outcome =
        FieldOr(body, "outcome", Json("audio")).get<std::string>();
    const int chunk_count = FieldOr(body, "chunks", Json(1)).get<int>();
    const int chunk_sample_count =
        FieldOr(body, "chunk_samples", Json(kSpeechSampleRate)).get<int>();
    job.synthesize = [outcome, chunk_count, chunk_sample_count](
                         const speech_service::SpeechContext &context) {
      if (outcome == "fail") {
        throw std::runtime_error("stub speech failed");
      } else if (outcome == "invalid") {
        throw std::invalid_argument("stub invalid speech request");
      } else {
      }
      for (int chunk = 0; chunk < chunk_count; ++chunk) {
        context.send(std::vector<float>(chunk_sample_count, 0.0f));
      }
      if (outcome == "fail_after_audio") {
        throw std::runtime_error("stub speech failed after audio");
      } else if (outcome == "block") {
        while (!context.cancel.load()) {
          context.check_deadline();
          std::this_thread::sleep_for(kBlockPollInterval);
        }
        throw omni_common::GenerationCancelled();
      } else {
      }
      speech_service::SpeechResult result;
      result.finish_reason = omni_common::FinishReason::kStop;
      result.completion_token_count = chunk_count;
      return result;
    };
    return job;
  }

  int SampleRate() const override { return kSpeechSampleRate; }

private:
  static int HandleGenerate(mg_connection *connection, void *data) {
    auto *model = static_cast<StubSpeechModel *>(data);
    return model->Speak(connection, [model](const Json &body) {
      speech_service::SpeechJob job = model->ParseSpeech(body);
      job.is_generate_response = true;
      return job;
    });
  }
};

class StubMingSpeechModel : public speech_service::SpeechServedModel {
public:
  using SpeechServedModel::SpeechServedModel;
  void ReleaseIdleMemory() override {}

protected:
  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    speech_service::SpeechJob job = speech_service::ParseCommonFields(body);
    job.model = speech_service::ParseModel(body);
    const ming_tts::SpeechRequest request = ming_tts::ParseSpeechRequest(body);
    job.synthesize = [request](const speech_service::SpeechContext &context) {
      speech_service::SpeechResult result;
      if (request.reference_audio.has_value()) {
        context.send(std::vector<float>(
            request.reference_audio->samples_16k.size(), 0.0f));
        result.prompt_token_count = request.reference_audio->samples_44k.size();
      } else {
      }
      result.completion_token_count = request.max_patches;
      return result;
    };
    return job;
  }

  int SampleRate() const override { return ming_tts::kAudioSampleRate; }
};

class StubGptSovitsModel : public speech_service::SpeechServedModel {
public:
  StubGptSovitsModel(gpt_sovits::SoVITSVersion version,
                     std::optional<std::filesystem::path> allowed_directory,
                     int max_queued_requests, double request_timeout_seconds)
      : SpeechServedModel(gpt_sovits::kMaxRequestBodyBytes, max_queued_requests,
                          request_timeout_seconds),
        version_(version), allowed_directory_(std::move(allowed_directory)) {}
  void ReleaseIdleMemory() override {}

protected:
  speech_service::SpeechJob ParseSpeech(const Json &body) override {
    const auto request = std::make_shared<gpt_sovits::ParsedSpeechRequest>(
        gpt_sovits::ParseSpeechRequest(body, version_, {}));
    speech_service::SpeechJob job = request->job;
    job.prepare = [this, request]() {
      request->synthesis.reference_wav = omni_common::ReferenceFileBytes(
          *request->reference.text, request->reference.is_base64,
          allowed_directory_);
    };
    job.synthesize = [request](const speech_service::SpeechContext &context) {
      const gpt_sovits::SynthesisRequest &synthesis = request->synthesis;
      const std::string fields =
          Json({{"text", synthesis.text},
                {"is_english",
                 synthesis.language == gpt_sovits::TextLanguage::kEnglish},
                {"split_sentences", synthesis.split_sentences},
                {"reference_bytes", synthesis.reference_wav.size()},
                {"reference_text", synthesis.reference_text},
                {"top_k", synthesis.sampling.top_k},
                {"top_p", synthesis.sampling.top_p},
                {"temperature", synthesis.sampling.temperature},
                {"repetition_penalty", synthesis.sampling.repetition_penalty},
                {"seed", synthesis.seed},
                {"max_new_tokens", synthesis.max_new_tokens},
                {"speed", synthesis.decode.speed},
                {"noise_scale", synthesis.decode.noise_scale},
                {"flow_steps", synthesis.decode.flow_steps},
                {"guidance_rate", synthesis.decode.guidance_rate},
                {"stream", synthesis.stream}})
              .dump();
      std::vector<float> samples;
      for (const char character : fields) {
        // Half a step up, so that the conversion to 16 bits rounds down to
        // the byte.
        samples.push_back(
            (static_cast<float>(static_cast<unsigned char>(character)) + 0.5f) /
            32768.0f);
      }
      context.send(std::move(samples));
      return speech_service::SpeechResult{};
    };
    return job;
  }

  int SampleRate() const override {
    return gpt_sovits::IsFlowMatching(version_) ? 48000 : 32000;
  }

private:
  const gpt_sovits::SoVITSVersion version_;
  const std::optional<std::filesystem::path> allowed_directory_;
};

class StubChatService : public omni_server::Service {
public:
  StubChatService()
      : service_(ming3_audio::CreateChatService(
            [](ming3_audio::ChatRequest request) {
              if (request.system_prompt == "invalid") {
                throw std::invalid_argument("stub chat preparation failed");
              } else {
                return ming3_audio::PreparedChatRequest{
                    std::move(request), {}, 0, 0};
              }
            },
            [this](const ming3_audio::PreparedChatRequest &prepared,
                   const ming3_audio::Cancellation &cancelled) {
              const auto &request = prepared.request;
              if (request.system_prompt == "fail") {
                throw std::runtime_error("stub chat failed");
              } else if (request.system_prompt == "cancel") {
                throw ming3_audio::Cancelled();
              } else if (request.system_prompt == "block") {
                std::unique_lock lock(generation_mutex_);
                is_blocked_ = true;
                is_released_ = false;
                generation_ready_.notify_all();
                while (!is_released_) {
                  if (cancelled()) {
                    is_blocked_ = false;
                    throw ming3_audio::Cancelled();
                  } else {
                    generation_ready_.wait_for(lock, kBlockPollInterval);
                  }
                }
                is_blocked_ = false;
              } else {
              }
              const int completion_tokens =
                  std::min(request.max_new_tokens, kChatCompletionTokenCount);
              return ming3_audio::ChatResult{
                  .text = Json({{"system_prompt", request.system_prompt},
                                {"before_audio", request.before_audio},
                                {"after_audio", request.after_audio},
                                {"samples", request.samples},
                                {"max_new_tokens", request.max_new_tokens}})
                              .dump(),
                  .finish_reason = completion_tokens < kChatCompletionTokenCount
                                       ? "length"
                                       : "stop",
                  .prompt_tokens = kChatPromptTokenCount,
                  .completion_tokens = completion_tokens};
            })) {}

  void Register(mg_context *context, const std::string &model_name) override {
    service_->Register(context, model_name);
    mg_set_request_handler(
        context, "/stub/chat/started$",
        [](mg_connection *connection, void *instance) {
          auto &service = *static_cast<StubChatService *>(instance);
          std::unique_lock lock(service.generation_mutex_);
          service.generation_ready_.wait(lock,
                                         [&] { return service.is_blocked_; });
          return omni_server::WriteJson(connection, 200, Json::object());
        },
        this);
    mg_set_request_handler(
        context, "/stub/chat/release$",
        [](mg_connection *connection, void *instance) {
          auto &service = *static_cast<StubChatService *>(instance);
          {
            std::lock_guard lock(service.generation_mutex_);
            service.is_released_ = true;
          }
          service.generation_ready_.notify_all();
          return omni_server::WriteJson(connection, 200, Json::object());
        },
        this);
  }

  std::map<std::string, int> RequestStates() const override {
    return service_->RequestStates();
  }

  void CancelAll() override { service_->CancelAll(); }

private:
  std::mutex generation_mutex_;
  std::condition_variable generation_ready_;
  bool is_blocked_ = false;
  bool is_released_ = false;
  std::unique_ptr<omni_server::Service> service_;
};

} // namespace

int main(int argc, char **argv) {
  int load_delay_ms = 0;
  const auto set_load_delay = [&](const std::string &value) {
    load_delay_ms = std::stoi(value);
  };
  asr_service::ServedKind asr;
  asr.model_kind = "stub_asr";
  asr.flags = {{"--load-delay-ms", set_load_delay}};
  asr.load = [&](const std::filesystem::path &) {
    std::this_thread::sleep_for(std::chrono::milliseconds(load_delay_ms));
    return std::make_unique<StubAsrModel>();
  };
  asr_service::ServedKind speech;
  speech.model_kind = "stub_speech";
  speech_service::AddSpeechFlags(speech, [&](const std::filesystem::path &,
                                             int max_queued_requests,
                                             double request_timeout_seconds) {
    std::this_thread::sleep_for(std::chrono::milliseconds(load_delay_ms));
    return std::make_unique<StubSpeechModel>(
        kMaxRequestBodyBytes, max_queued_requests, request_timeout_seconds);
  });
  speech.flags["--load-delay-ms"] = set_load_delay;
  asr_service::ServedKind ming_speech;
  ming_speech.model_kind = "stub_ming_tts";
  speech_service::AddSpeechFlags(
      ming_speech, [](const std::filesystem::path &, int max_queued_requests,
                      double request_timeout_seconds) {
        return std::make_unique<StubMingSpeechModel>(
            ming_tts::kMaxRequestBodyBytes, max_queued_requests,
            request_timeout_seconds);
      });
  std::optional<std::filesystem::path> allowed_directory;
  const auto gpt_sovits_kind = [&allowed_directory](
                                   const std::string &model_kind,
                                   gpt_sovits::SoVITSVersion version) {
    asr_service::ServedKind kind;
    kind.model_kind = model_kind;
    speech_service::AddSpeechFlags(kind, [&allowed_directory, version](
                                             const std::filesystem::path &,
                                             int max_queued_requests,
                                             double request_timeout_seconds) {
      return std::make_unique<StubGptSovitsModel>(version, allowed_directory,
                                                  max_queued_requests,
                                                  request_timeout_seconds);
    });
    speech_service::AddLocalMediaFlag(kind, allowed_directory);
    return kind;
  };
  const omni_server::ServedKind chat{
      "stub_chat",
      [](const std::filesystem::path &) {
        return std::make_unique<StubChatService>();
      },
      {},
      {}};
  return omni_server::Serve(
      argc, argv,
      {asr_service::CreateServedKind(asr),
       asr_service::CreateServedKind(speech),
       asr_service::CreateServedKind(ming_speech),
       asr_service::CreateServedKind(gpt_sovits_kind(
           "stub_gpt_sovits", gpt_sovits::SoVITSVersion::kV2ProPlus)),
       asr_service::CreateServedKind(gpt_sovits_kind(
           "stub_gpt_sovits_v5", gpt_sovits::SoVITSVersion::kV5Turbo)),
       chat});
}
