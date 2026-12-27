// SPDX-License-Identifier: Apache-2.0
// The speech API the native TTS servers share: POST /v1/audio/speech answered
// with a WAV or PCM file, or 16-bit PCM streamed as it is decoded. One request
// runs at a time and a few more may wait; the rest get 503. A request not done
// by its deadline is cancelled, with 504 or an early end to its stream, and so
// is a request whose client disconnects. A body over the model's limit gets
// 413. A model may serve /generate the same way, answered with JSON around a
// base64 file.
#pragma once

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/asr_service.h"
#include "common/generation.h"
#include "common/http.h"

namespace speech_service {

using omni_server::Json;

struct SpeechResult {
  omni_common::FinishReason finish_reason = omni_common::FinishReason::kStop;
  size_t prompt_token_count = 0;
  int completion_token_count = 0;
};

// What a synthesis on the worker thread is handed: its cancel flag, where
// its decoded audio goes, and a check that throws once its request's deadline
// has passed.
struct SpeechContext {
  const std::atomic<bool> &cancel;
  std::function<void(std::vector<float>)> send;
  std::function<void()> check_deadline;
};

// A speech request a model parsed: the fields every server reads, and the
// synthesis that answers it. Synthesis may throw std::invalid_argument for a
// request error, answered with 400 before the first streamed audio.
struct SpeechJob {
  std::optional<std::string> model;
  std::string response_format;
  bool stream = false;
  // Answers with the /generate JSON body, its audio a base64 file in
  // response_format, instead of the file itself.
  bool is_generate_response = false;
  // Starts a stream's response when the request is admitted rather than at
  // its first audio; for a synthesis that raises no request errors of its own.
  bool starts_stream_at_admission = false;
  // Runs on the request's thread once it holds a slot, before synthesis, so
  // costly parsing is bounded by the queue; may throw std::invalid_argument
  // for a request error, answered with 400. Its time counts against the
  // request's deadline.
  std::function<void()> prepare;
  std::function<SpeechResult(const SpeechContext &)> synthesize;
};

// body's field, or fallback when it is missing or null.
Json FieldOr(const Json &body, const char *name, Json fallback);
// body's field, null included, or fallback when it is missing.
Json PresentFieldOr(const Json &body, const char *name, Json fallback);
// The model field; throws std::invalid_argument unless it is a string or
// null.
std::optional<std::string> ParseModel(const Json &body);
// The input field, at most max_characters long and not blank; throws
// std::invalid_argument.
std::string ParseInput(const Json &body, size_t max_characters);
// Throws std::invalid_argument when the voice (or speaker) field names any but
// the default voice.
void RequireDefaultVoice(const Json &body);
// body's field as a float within [low, high], or fallback when it is missing or
// null; throws std::invalid_argument, which says the number must be range.
float NumberField(const Json &body, const char *name, float fallback,
                  double low, double high, const std::string &range);

// Where a request's reference audio is, as ReferenceFileBytes takes it; text
// points into the request body.
struct ReferenceSource {
  const std::string *text = nullptr;
  bool is_base64 = false;
};

// A request's voice reference: its audio, and its transcript without
// surrounding whitespace, each when given.
struct RequestReference {
  std::optional<ReferenceSource> audio;
  std::optional<std::string> text;
};

// The one reference body gives: ref_audio with ref_text, or a references item.
// Throws std::invalid_argument, naming model, for more than one or a
// transcript longer than max_text_characters.
RequestReference ParseReference(const Json &body, const std::string &model,
                                size_t max_text_characters);

// The response_format, stream and stream_format fields, as the CUDA
// server's CreateSpeechRequest reads them; throws std::invalid_argument.
SpeechJob ParseCommonFields(const Json &body);

// A collection field of CUDA's CreateSpeechRequest and the JSON type it takes.
struct CollectionField {
  const char *name;
  Json::value_t type;
  const char *type_description;
};

// Fields a model does not serve, each counted as given by the CUDA request
// model's rule: value fields when not null, text fields when not null or "",
// and collections when not empty. A collection of another type is rejected
// first, even an empty one.
struct UnsupportedFields {
  std::vector<const char *> value_fields;
  std::vector<const char *> text_fields;
  std::vector<CollectionField> collection_fields;
};

// Throws std::invalid_argument naming, in sorted order, every unsupported
// field body gives: "<model> does not support these /v1/audio/speech fields:
// <fields>. Supported model-specific fields are <supported>."
void RejectUnsupportedFields(const Json &body, const UnsupportedFields &fields,
                             const std::string &model,
                             const std::string &supported);

class SpeechServedModel : public asr_service::ServedModel {
public:
  SpeechServedModel(size_t max_request_body_bytes, int max_queued_requests,
                    double request_timeout_seconds);

  asr_service::Transcription
  Prepare(std::vector<float>, const asr_service::FormFields &) const override;
  bool Transcribes() const override { return false; }
  std::map<std::string, int>
  RequestStates(const omni_server::TranscriptionWorker &) const override;
  void AddHandlers(mg_context *context,
                   omni_server::TranscriptionWorker &worker) override;

protected:
  // The job of a request body; throws std::invalid_argument for a request
  // to answer with 400.
  virtual SpeechJob ParseSpeech(const Json &body) = 0;
  virtual int SampleRate() const = 0;
  // Answers a request to a route the model's AddHandlers adds, with the
  // admission, deadline and errors of /v1/audio/speech; parse reads its body
  // in place of ParseSpeech.
  int Speak(mg_connection *connection,
            const std::function<SpeechJob(const Json &)> &parse);

private:
  static int HandleSpeech(mg_connection *connection, void *data);

  const size_t max_request_body_bytes_;
  const int max_queued_requests_;
  const std::chrono::steady_clock::duration request_timeout_;
  mutable std::mutex admission_mutex_;
  // Requests the worker holds: running, queued, or finishing.
  int admitted_requests_ = 0;
  omni_server::TranscriptionWorker *worker_ = nullptr;
};

// Adds --max-queued-requests and --request-timeout-s to kind; load then
// receives their values.
void AddSpeechFlags(asr_service::ServedKind &kind,
                    std::function<std::unique_ptr<asr_service::ServedModel>(
                        const std::filesystem::path &, int, double)>
                        load);

// Adds --allowed-local-media-path to kind, which sets allowed_directory to the
// directory requests may name reference audio files in.
void AddLocalMediaFlag(asr_service::ServedKind &kind,
                       std::optional<std::filesystem::path> &allowed_directory);

} // namespace speech_service
