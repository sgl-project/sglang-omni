// SPDX-License-Identifier: Apache-2.0
// The server every native model binary runs: the transcription API (JSON or
// SSE) and Voxt's supervisor protocol. Each binary supplies how it loads and
// reads a request, its own flags, and any handlers beyond that API.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/form.h"
#include "common/realtime_connection.h"
#include "common/service.h"
#include "common/worker.h"

struct mg_context;

namespace asr_service {

using FormFields = std::map<std::string, omni_common::FormField>;
using omni_server::Transcription;

// Note (XXXXRT666): a long request's KV caches grow in steps, and no later
// step fits a buffer an earlier one freed; unlimited, MLX keeps them until
// active and cached memory reach 95% of the recommended working set.
constexpr size_t kDecodeBufferCacheLimitBytes = 2ULL << 30;

// A loaded checkpoint of the served kind.
class ServedModel {
public:
  virtual ~ServedModel() = default;
  virtual void ReleaseIdleMemory();
  // Runs once after the load: off macOS a transcription of 8 s, so a first
  // request does not wait for MLX's CUDA kernels (NVRTC, a minute cold).
  virtual void WarmKernels();
  // Binds one request's form fields to its samples; throws
  // std::invalid_argument for a field it does not accept.
  virtual Transcription Prepare(std::vector<float> samples,
                                const FormFields &form) const = 0;
  // Adds handlers beyond the transcription API once the server listens.
  virtual void AddHandlers(mg_context *, omni_server::TranscriptionWorker &) {}
  // False for a model that serves no transcriptions.
  virtual bool Transcribes() const { return true; }
  // Request counts for /health.
  virtual std::map<std::string, int>
  RequestStates(const omni_server::TranscriptionWorker &worker) const {
    return worker.RequestStates();
  }
  // The name /v1/models lists, and whether --model-name chose it rather
  // than the server generating it; set before AddHandlers runs.
  const std::string &model_name() const { return model_name_; }
  bool has_chosen_model_name() const { return has_chosen_model_name_; }
  void set_model_name(const std::string &model_name,
                      bool has_chosen_model_name) {
    model_name_ = model_name;
    has_chosen_model_name_ = has_chosen_model_name;
  }

private:
  std::string model_name_;
  bool has_chosen_model_name_ = false;
};

using ModelLoader =
    std::function<std::unique_ptr<ServedModel>(const std::filesystem::path &)>;

struct ServedKind {
  std::string model_kind;
  ModelLoader load;
  // Flags beyond the common ones, each taking a value; a setter throws
  // std::logic_error for a value it cannot use.
  std::map<std::string, std::function<void(const std::string &)>> flags;
  // Checks the parsed flags together; throws std::invalid_argument.
  std::function<void()> check_flags;
  // Most queued requests the worker decodes together, read once the flags are
  // parsed; unset means one at a time.
  std::function<int()> max_batch;
  // How the worker decodes a batch; a kind without one decodes one at a time.
  std::optional<omni_server::BatchRunner> batch_runner;
  // Whether it refuses to load on a machine whose GPU the engine cannot use.
  bool needs_gpu = true;
};

// A form field as given, or as an integer or a finite number; the latter two
// throw std::invalid_argument when the field is not one, and leave out empty
// fields.
std::optional<std::string> TextField(const FormFields &form,
                                     const std::string &name);
std::optional<int> IntegerField(const FormFields &form,
                                const std::string &name);
std::optional<float> NumberField(const FormFields &form,
                                 const std::string &name);

// A field another field makes required; throws std::invalid_argument naming
// both when it is missing.
template <typename Value>
Value RequiredField(const std::optional<Value> &value, const std::string &name,
                    const std::string &required_by) {
  if (!value.has_value()) {
    throw std::invalid_argument(name + " is required with " + required_by);
  } else {
  }
  return *value;
}

// Builds the session of one realtime socket around the socket's sender.
using RealtimeFactory =
    std::function<std::shared_ptr<omni_server::RealtimeConnection>(
        omni_server::RealtimeConnection::Sender)>;

// Serves the realtime API on /v1/realtime; factory must outlive the server.
void AddRealtimeHandler(mg_context *context, const RealtimeFactory &factory);

omni_server::ServedKind CreateServedKind(const ServedKind &kind);

// Runs the server for the kind --model-kind names (the first by default)
// until it is stopped; returns the exit code.
//
//   BINARY --model-path DIR [--model-name NAME] [--host H] [--port P]
//   BINARY --supervised --model-kind KIND --model-directory DIR
int Serve(int argc, char **argv, const std::vector<ServedKind> &kinds);
inline int Serve(int argc, char **argv, const ServedKind &kind) {
  return Serve(argc, argv, std::vector<ServedKind>{kind});
}

} // namespace asr_service
