// SPDX-License-Identifier: Apache-2.0
#include "common/speech_service.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <system_error>
#include <typeinfo>

#include "civetweb.h"
#include "common/audio.h"
#include "common/generation.h"
#include "common/http.h"
#include "common/text.h"
#include "common/transcription.h"

namespace speech_service {

namespace {

constexpr int kRequestIdHexDigits = 32;
constexpr int kDefaultMaxQueuedRequests = 2;
constexpr double kDefaultRequestTimeoutSeconds = 600;
constexpr int kMaxRequestTimeoutSeconds = 24 * 60 * 60;
// Audio one synthesis hands from the worker thread to its request's thread.
struct AudioChannel {
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<std::vector<float>> chunks;
  bool done = false;
  std::exception_ptr error;
  SpeechResult result;
};

std::string NewRequestId() {
  static thread_local std::mt19937_64 generator{std::random_device{}()};
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "speech-";
  for (int index = 0; index < kRequestIdHexDigits; ++index) {
    id.push_back(kHex[generator() % 16]);
  }
  return id;
}

// Thrown by a generation that reaches its request's deadline; a cancellation,
// so it is never logged as a failure.
class DeadlineReached : public omni_common::GenerationCancelled {};

// Whether error is a generation stopping at its request's deadline.
bool ReachedDeadline(std::exception_ptr error) {
  if (!error) {
    return false;
  } else {
  }
  try {
    std::rethrow_exception(error);
  } catch (const DeadlineReached &) {
    return true;
  } catch (...) {
    return false;
  }
}

void LogFailure(std::exception_ptr error) {
  try {
    std::rethrow_exception(error);
  } catch (const omni_common::GenerationCancelled &) {
  } catch (const std::exception &failure) {
    // Note (Minyi Tang): only the exception type is logged, never the text.
    std::cerr << "speech generation failed: " << typeid(failure).name() << "\n";
  }
}

// body's field, or nullptr when it is missing or null; unlike FieldOr, it
// does not copy a large value such as inline audio.
const Json *FieldPointer(const Json &object, const char *name) {
  const auto found = object.find(name);
  return found == object.end() || found->is_null() ? nullptr : &*found;
}

// A text field stripped, or nothing when it is missing, null or blank.
std::optional<std::string> OptionalText(const Json &object, const char *name,
                                        const std::string &label,
                                        size_t max_characters) {
  const Json value = FieldOr(object, name, Json());
  if (value.is_null()) {
    return std::nullopt;
  } else if (!value.is_string()) {
    throw std::invalid_argument(label + " must be a string");
  } else {
  }
  const std::string stripped =
      omni_common::StripUnicodeWhitespace(value.get<std::string>());
  if (omni_common::CodePointCount(stripped) > max_characters) {
    throw std::invalid_argument(label + " must be at most " +
                                std::to_string(max_characters) + " characters");
  } else if (stripped.empty()) {
    return std::nullopt;
  } else {
    return stripped;
  }
}

} // namespace

Json FieldOr(const Json &body, const char *name, Json fallback) {
  const auto found = body.find(name);
  if (found == body.end() || found->is_null()) {
    return fallback;
  } else {
    return *found;
  }
}

// Note (Minyi Tang): CUDA's CreateSpeechRequest takes null as the default only
// for the fields it types as optional, and rejects it for the rest.
Json PresentFieldOr(const Json &body, const char *name, Json fallback) {
  const auto found = body.find(name);
  if (found == body.end()) {
    return fallback;
  } else {
    return *found;
  }
}

std::optional<std::string> ParseModel(const Json &body) {
  const Json model = FieldOr(body, "model", Json());
  if (model.is_string()) {
    return model.get<std::string>();
  } else if (!model.is_null()) {
    throw std::invalid_argument("model must be a string");
  } else {
    return std::nullopt;
  }
}

std::string ParseInput(const Json &body, size_t max_characters) {
  const Json input = FieldOr(body, "input", Json());
  if (!input.is_string() ||
      omni_common::StripUnicodeWhitespace(input.get<std::string>()).empty()) {
    throw std::invalid_argument("input must be a non-empty string");
  } else if (omni_common::CodePointCount(input.get<std::string>()) >
             max_characters) {
    throw std::invalid_argument("input must be at most " +
                                std::to_string(max_characters) + " characters");
  } else {
    return input.get<std::string>();
  }
}

void RequireDefaultVoice(const Json &body) {
  // Note (Minyi Tang): as CUDA's AliasChoices("voice", "speaker"), voice
  // wins whenever it is given, even as null.
  const Json voice = PresentFieldOr(
      body, "voice", PresentFieldOr(body, "speaker", Json("default")));
  if (!voice.is_string()) {
    throw std::invalid_argument("voice must be a string");
  } else if (voice != "" && voice != "default") {
    throw std::invalid_argument("Unknown voice '" + voice.get<std::string>() +
                                "'. Supported voices: default");
  } else {
  }
}

float NumberField(const Json &body, const char *name, float fallback,
                  double low, double high, const std::string &range) {
  const Json value = FieldOr(body, name, Json(fallback));
  // Note (Jiaxin Deng): checked as the float it is used as, which a large
  // double overflows to infinity.
  if (!value.is_number() || !std::isfinite(value.get<float>()) ||
      value.get<double>() < low || value.get<double>() > high) {
    throw std::invalid_argument(std::string(name) + " must be a number " +
                                range);
  } else {
  }
  return value.get<float>();
}

// Note (Jiaxin Deng): the CUDA server's fields: ref_audio with ref_text, or
// one references item, whose audio_path, ref_audio, audio or data holds the
// audio and whose text is its transcript, else ref_text.
RequestReference ParseReference(const Json &body, const std::string &model,
                                size_t max_text_characters) {
  const Json *references = FieldPointer(body, "references");
  const Json *ref_audio = FieldPointer(body, "ref_audio");
  if (references != nullptr && !references->is_array()) {
    throw std::invalid_argument("references must be a list");
  } else if (ref_audio != nullptr && !ref_audio->is_string()) {
    throw std::invalid_argument("ref_audio must be a string");
  } else if (references != nullptr && references->size() > 1) {
    throw std::invalid_argument(model + " accepts exactly one reference");
  } else {
  }
  const bool has_ref_audio = ref_audio != nullptr &&
                             !ref_audio->get_ref<const std::string &>().empty();
  const bool has_references = references != nullptr && !references->empty();
  const std::optional<std::string> ref_text =
      OptionalText(body, "ref_text", "ref_text", max_text_characters);
  if (has_references && has_ref_audio) {
    throw std::invalid_argument("give references or ref_audio, not both");
  } else if (!has_references) {
    return {has_ref_audio ? std::optional<ReferenceSource>(ReferenceSource{
                                &ref_audio->get_ref<const std::string &>()})
                          : std::nullopt,
            ref_text};
  } else {
  }
  const Json &reference = references->front();
  if (!reference.is_object()) {
    throw std::invalid_argument(model + " references must be objects");
  } else if (FieldPointer(reference, "vq_codes") != nullptr) {
    throw std::invalid_argument(
        model + " does not take vq_codes; give reference audio");
  } else {
  }
  const std::optional<std::string> reference_text = OptionalText(
      reference, "text", "references[0].text", max_text_characters);
  const std::optional<std::string> text =
      reference_text.has_value() ? reference_text : ref_text;
  for (const char *field : {"audio_path", "ref_audio", "audio"}) {
    const Json *source = FieldPointer(reference, field);
    if (source != nullptr && !source->is_string()) {
      throw std::invalid_argument(std::string("references[0].") + field +
                                  " must be a string");
    } else if (source != nullptr &&
               !source->get_ref<const std::string &>().empty()) {
      return {ReferenceSource{&source->get_ref<const std::string &>()}, text};
    } else {
    }
  }
  const Json *data = FieldPointer(reference, "data");
  const Json media_type = FieldOr(reference, "media_type", Json("audio/wav"));
  if (data == nullptr || !data->is_string()) {
    throw std::invalid_argument("references[0] has no audio");
  } else if (!media_type.is_string() ||
             (media_type != "audio/wav" && media_type != "audio/x-wav" &&
              media_type != "audio/wave")) {
    throw std::invalid_argument("reference audio must be a WAV file");
  } else {
  }
  return {ReferenceSource{&data->get_ref<const std::string &>(), true}, text};
}

SpeechJob ParseCommonFields(const Json &body) {
  SpeechJob job;
  const Json response_format =
      PresentFieldOr(body, "response_format", Json("wav"));
  if (!response_format.is_string()) {
    throw std::invalid_argument("response_format must be a string");
  } else {
  }
  // Note (Minyi Tang): as CUDA's response_format.strip().lower().
  for (const char character : omni_common::StripUnicodeWhitespace(
           response_format.get<std::string>())) {
    job.response_format.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
  }
  if (job.response_format != "pcm" && job.response_format != "wav") {
    throw std::invalid_argument("response_format must be one of: pcm, wav");
  } else {
  }
  const Json stream = PresentFieldOr(body, "stream", Json(false));
  if (!stream.is_boolean()) {
    throw std::invalid_argument("stream must be a boolean");
  } else {
  }
  job.stream = stream.get<bool>();
  if (PresentFieldOr(body, "stream_format", Json("audio")) != "audio") {
    throw std::invalid_argument("stream_format must be audio");
  } else if (job.stream && job.response_format != "pcm") {
    throw std::invalid_argument("stream=true requires response_format='pcm'");
  } else {
  }
  return job;
}

void RejectUnsupportedFields(const Json &body, const UnsupportedFields &fields,
                             const std::string &model,
                             const std::string &supported) {
  std::vector<std::string> given;
  for (const char *field : fields.value_fields) {
    if (!FieldOr(body, field, Json()).is_null()) {
      given.push_back(field);
    } else {
    }
  }
  for (const char *field : fields.text_fields) {
    const Json value = FieldOr(body, field, Json());
    if (!value.is_null() && value != "") {
      given.push_back(field);
    } else {
    }
  }
  for (const CollectionField &field : fields.collection_fields) {
    const Json value = FieldOr(body, field.name, Json());
    if (!value.is_null() && value.type() != field.type) {
      throw std::invalid_argument(std::string(field.name) + " must be " +
                                  field.type_description);
    } else if (!value.is_null() && !value.empty()) {
      given.push_back(field.name);
    } else {
    }
  }
  if (given.empty()) {
    return;
  } else {
  }
  std::sort(given.begin(), given.end());
  std::string names;
  for (const std::string &field : given) {
    names += (names.empty() ? "" : ", ") + field;
  }
  throw std::invalid_argument(model +
                              " does not support these /v1/audio/speech "
                              "fields: " +
                              names + ". Supported model-specific fields are " +
                              supported + ".");
}

SpeechServedModel::SpeechServedModel(size_t max_request_body_bytes,
                                     int max_queued_requests,
                                     double request_timeout_seconds)
    : max_request_body_bytes_(max_request_body_bytes),
      max_queued_requests_(max_queued_requests),
      request_timeout_(
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(request_timeout_seconds))) {}

asr_service::Transcription
SpeechServedModel::Prepare(std::vector<float>,
                           const asr_service::FormFields &) const {
  throw std::logic_error("a speech model serves no transcriptions");
}

// Note (Minyi Tang): /health counts the slots admission holds, which the
// worker frees only after it marks a request done; once /health shows the
// server idle, it admits a full queue.
std::map<std::string, int> SpeechServedModel::RequestStates(
    const omni_server::TranscriptionWorker &) const {
  std::lock_guard<std::mutex> lock(admission_mutex_);
  std::map<std::string, int> states;
  if (admitted_requests_ > 0) {
    states["running"] = 1;
  } else {
  }
  if (admitted_requests_ > 1) {
    states["queued"] = admitted_requests_ - 1;
  } else {
  }
  return states;
}

void SpeechServedModel::AddHandlers(mg_context *context,
                                    omni_server::TranscriptionWorker &worker) {
  worker_ = &worker;
  mg_set_request_handler(context, "/v1/audio/speech$", HandleSpeech, this);
}

int SpeechServedModel::HandleSpeech(mg_connection *connection, void *data) {
  auto *model = static_cast<SpeechServedModel *>(data);
  return model->Speak(connection, [model](const Json &body) {
    return model->ParseSpeech(body);
  });
}

int SpeechServedModel::Speak(
    mg_connection *connection,
    const std::function<SpeechJob(const Json &)> &parse) {
  if (!omni_server::IsPost(connection)) {
    return omni_server::WriteJson(connection, 405,
                                  {{"detail", "Method Not Allowed"}});
  } else {
  }
  const std::optional<std::string> raw_body =
      omni_server::ReadBody(connection, max_request_body_bytes_);
  if (!raw_body.has_value()) {
    return 413;
  } else {
  }
  const Json body = Json::parse(*raw_body, nullptr, false);
  if (body.is_discarded()) {
    return omni_server::BadRequest(connection,
                                   "speech request body must be valid JSON");
  } else if (!body.is_object()) {
    return omni_server::BadRequest(connection,
                                   "speech request body must be a JSON object");
  } else {
  }
  SpeechJob job;
  try {
    job = parse(body);
  } catch (const std::invalid_argument &error) {
    return omni_server::BadRequest(connection, error.what());
  } catch (const Json::exception &) {
    // Note (Jiaxin Deng): a value the checks let through but whose JSON type
    // cannot be read is still the client's error.
    return omni_server::BadRequest(connection,
                                   "speech request has an invalid field");
  }
  // Note (Minyi Tang): no client can know a generated name, and the CUDA
  // speech API ignores model, so only a chosen name is enforced.
  if (has_chosen_model_name() && job.model.has_value() &&
      *job.model != model_name()) {
    return omni_server::WriteJson(connection, 404,
                                  {{"detail", "Unknown model: " + *job.model}});
  } else {
  }
  bool admitted = false;
  {
    std::lock_guard<std::mutex> lock(admission_mutex_);
    admitted = admitted_requests_ <= max_queued_requests_;
    admitted_requests_ += admitted ? 1 : 0;
  }
  if (!admitted) {
    return omni_server::WriteJson(connection, 503,
                                  {{"detail", "The request queue is full."}});
  } else {
  }

  const auto deadline = std::chrono::steady_clock::now() + request_timeout_;
  if (job.prepare) {
    const auto release_slot = [this] {
      std::lock_guard<std::mutex> lock(admission_mutex_);
      --admitted_requests_;
    };
    try {
      job.prepare();
    } catch (const std::invalid_argument &error) {
      release_slot();
      return omni_server::BadRequest(connection, error.what());
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      release_slot();
      std::cerr << "speech generation timed out\n";
      return omni_server::WriteJson(
          connection, 504, {{"detail", "Speech generation timed out."}});
    } else {
    }
  } else {
  }
  const std::string request_id = NewRequestId();
  auto channel = std::make_shared<AudioChannel>();
  const omni_server::CancelFlag cancel = omni_server::NewCancelFlag();
  worker_->Submit(
      [synthesize = job.synthesize, channel,
       deadline](const std::atomic<bool> &cancelled) {
        const auto send = [&channel](std::vector<float> samples) {
          if (!samples.empty()) {
            std::lock_guard<std::mutex> lock(channel->mutex);
            channel->chunks.push_back(std::move(samples));
            channel->ready.notify_all();
          } else {
          }
        };
        // Note (Minyi Tang): the generation checks its own deadline, since
        // the request's thread may be blocked writing to a slow client.
        const auto check_deadline = [deadline]() {
          if (std::chrono::steady_clock::now() >= deadline) {
            throw DeadlineReached();
          } else {
          }
        };
        const SpeechResult result =
            synthesize(SpeechContext{cancelled, send, check_deadline});
        std::lock_guard<std::mutex> lock(channel->mutex);
        channel->result = result;
        return omni_common::TranscriptionResult{};
      },
      cancel,
      [this, channel](std::optional<omni_common::TranscriptionResult>,
                      std::exception_ptr error) {
        // Note (Minyi Tang): the slot frees before the response can end, so
        // a client's next request is never refused for its previous one.
        {
          std::lock_guard<std::mutex> lock(admission_mutex_);
          --admitted_requests_;
        }
        std::lock_guard<std::mutex> lock(channel->mutex);
        channel->done = true;
        channel->error = error;
        channel->ready.notify_all();
      });
  const int client_socket = omni_server::ClientSocket(connection);
  std::vector<float> samples;
  bool stream_started = false;
  bool timed_out = false;
  bool client_left = false;
  const auto start_stream = [&]() {
    mg_printf(connection,
              "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\n"
              "X-Request-Id: %s\r\nX-SGLang-Omni-Speech-Id: %s\r\n"
              "X-Sample-Rate: %d\r\nX-Channels: 1\r\nX-Bit-Depth: 16\r\n"
              "Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
              request_id.c_str(), request_id.c_str(), SampleRate());
    stream_started = true;
  };
  if (job.stream && job.starts_stream_at_admission) {
    start_stream();
  } else {
  }
  std::unique_lock<std::mutex> lock(channel->mutex);
  while (true) {
    const bool has_audio_or_end = channel->ready.wait_until(
        lock,
        std::min(deadline, std::chrono::steady_clock::now() +
                               omni_server::kClientPollInterval),
        [&] { return !channel->chunks.empty() || channel->done; });
    if (has_audio_or_end && channel->chunks.empty()) {
      break;
    } else if (std::chrono::steady_clock::now() >= deadline) {
      // Note (Minyi Tang): a write that blocked past the deadline leaves
      // audio waiting, which wait_until hands back without waiting.
      timed_out = true;
      break;
    } else if (!has_audio_or_end) {
      // Note (Minyi Tang): the client is watched while its request waits in
      // the queue too, and a request cancelled there never starts.
      client_left = omni_server::ClientLeft(client_socket);
      if (client_left) {
        break;
      } else {
        continue;
      }
    } else {
    }
    std::vector<float> chunk = std::move(channel->chunks.front());
    channel->chunks.pop_front();
    lock.unlock();
    if (job.stream) {
      if (!stream_started) {
        start_stream();
      } else {
      }
      const std::string pcm = omni_common::Pcm16Bytes(chunk);
      // Note (Minyi Tang): a write fails once the peer is gone, which
      // cancels the generation that feeds it.
      if (mg_write(connection, pcm.data(), pcm.size()) <= 0) {
        cancel->store(true);
      } else {
      }
    } else {
      samples.insert(samples.end(), chunk.begin(), chunk.end());
    }
    lock.lock();
  }
  lock.unlock();
  if (client_left) {
    // Note (Minyi Tang): nothing is read from the channel, which the
    // generation may still be writing.
    cancel->store(true);
    return omni_server::kClientLeftStatus;
  } else {
  }
  // Note (Minyi Tang): the generation stops at the deadline itself, and may
  // report that before this thread's wait reaches the deadline. Any other
  // error is a failure, even one that arrives after the deadline.
  if (!timed_out && ReachedDeadline(channel->error)) {
    timed_out = true;
  } else {
  }
  if (timed_out) {
    // Note (Minyi Tang): a request still queued is dropped once the worker
    // reaches it.
    cancel->store(true);
    std::cerr << "speech generation timed out\n";
  } else if (channel->error) {
    LogFailure(channel->error);
  } else {
  }
  if (stream_started) {
    return 200;
  } else if (timed_out) {
    return omni_server::WriteJson(connection, 504,
                                  {{"detail", "Speech generation timed out."}});
  } else if (channel->error) {
    try {
      std::rethrow_exception(channel->error);
    } catch (const std::invalid_argument &error) {
      return omni_server::BadRequest(connection, error.what());
    } catch (...) {
      return omni_server::WriteJson(connection, 500,
                                    {{"detail", "Speech generation failed."}});
    }
  } else if (job.stream) {
    return omni_server::WriteJson(connection, 500,
                                  {{"detail", "Speech generation failed."}});
  } else {
  }

  const std::string pcm = omni_common::Pcm16Bytes(samples);
  const std::string audio = job.response_format == "wav"
                                ? omni_common::WavBytes(pcm, SampleRate())
                                : pcm;
  const size_t prompt_tokens = channel->result.prompt_token_count;
  const int completion_tokens = channel->result.completion_token_count;
  if (job.is_generate_response) {
    return omni_server::WriteJson(
        connection, 200,
        {{"text", ""},
         {"audio",
          {{"data", omni_server::EncodeBase64(audio)},
           {"format", job.response_format},
           {"sample_rate", SampleRate()}}},
         {"meta_info",
          {{"finish_reason",
            {{"type",
              omni_common::FinishReasonName(channel->result.finish_reason)}}},
           {"prompt_tokens", prompt_tokens},
           {"completion_tokens", completion_tokens}}}});
  } else {
  }
  mg_printf(
      connection,
      "HTTP/1.1 200 OK\r\nContent-Type: audio/%s\r\nContent-Length: %zu\r\n"
      "Content-Disposition: attachment; filename=\"speech.%s\"\r\n"
      "X-Request-Id: %s\r\nX-Finish-Reason: %s\r\n"
      "X-Prompt-Tokens: %zu\r\nX-Completion-Tokens: %d\r\n"
      "X-SGLang-Omni-Input-Tokens: %zu\r\n"
      "X-SGLang-Omni-Output-Tokens: %d\r\n"
      "X-SGLang-Omni-Total-Tokens: %zu\r\nConnection: close\r\n\r\n",
      job.response_format.c_str(), audio.size(), job.response_format.c_str(),
      request_id.c_str(),
      omni_common::FinishReasonName(channel->result.finish_reason),
      prompt_tokens, completion_tokens, prompt_tokens, completion_tokens,
      prompt_tokens + completion_tokens);
  mg_write(connection, audio.data(), audio.size());
  return 200;
}

void AddSpeechFlags(asr_service::ServedKind &kind,
                    std::function<std::unique_ptr<asr_service::ServedModel>(
                        const std::filesystem::path &, int, double)>
                        load) {
  struct Settings {
    int max_queued_requests = kDefaultMaxQueuedRequests;
    double request_timeout_seconds = kDefaultRequestTimeoutSeconds;
  };
  auto settings = std::make_shared<Settings>();
  kind.flags["--max-queued-requests"] = [settings](const std::string &value) {
    settings->max_queued_requests = std::stoi(value);
  };
  kind.flags["--request-timeout-s"] = [settings](const std::string &value) {
    settings->request_timeout_seconds = std::stod(value);
  };
  kind.check_flags = [settings]() {
    if (settings->max_queued_requests < 0) {
      throw std::invalid_argument("--max-queued-requests must not be negative");
    } else if (!(settings->request_timeout_seconds > 0 &&
                 settings->request_timeout_seconds <=
                     kMaxRequestTimeoutSeconds)) {
      throw std::invalid_argument(
          "--request-timeout-s must be above 0 and at most " +
          std::to_string(kMaxRequestTimeoutSeconds));
    } else {
    }
  };
  kind.load = [settings, load](const std::filesystem::path &model_directory) {
    return load(model_directory, settings->max_queued_requests,
                settings->request_timeout_seconds);
  };
}

void AddLocalMediaFlag(
    asr_service::ServedKind &kind,
    std::optional<std::filesystem::path> &allowed_directory) {
  kind.flags["--allowed-local-media-path"] = [&allowed_directory](
                                                 const std::string &value) {
    std::error_code error;
    allowed_directory = std::filesystem::canonical(value, error);
    if (error || !std::filesystem::is_directory(*allowed_directory)) {
      throw std::logic_error("--allowed-local-media-path must be a directory");
    } else {
    }
  };
}

} // namespace speech_service
