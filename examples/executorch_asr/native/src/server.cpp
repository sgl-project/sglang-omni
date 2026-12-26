// SPDX-License-Identifier: Apache-2.0
// POST /v1/audio/transcriptions for one client: every recording that continues
// the previous one, such as a dictation so far, reuses its results.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "civetweb.h"
#include "nlohmann/json.hpp"
#include "recognizer.h"

namespace executorch_asr {

namespace {

std::atomic<bool> is_ending{false};

// Runs one transcription at a time. A new request stops a running preview after
// its current decoding round.
class Worker {
public:
  Worker(const std::filesystem::path &folder, bool uses_cuda_graph) {
    std::promise<void> loaded;
    std::future<void> is_loaded = loaded.get_future();
    std::thread([this, folder, uses_cuda_graph, &loaded] {
      std::unique_ptr<Recognizer> recognizer;
      try {
        recognizer = std::make_unique<Recognizer>(folder, uses_cuda_graph);
      } catch (...) {
        loaded.set_exception(std::current_exception());
        return;
      }
      loaded.set_value();
      Run(*recognizer);
    }).detach();
    is_loaded.get();
  }

  Transcription Transcribe(std::vector<float> samples, bool is_preview) {
    auto request = std::make_shared<Request>();
    request->samples = std::move(samples);
    request->is_preview = is_preview;
    std::future<Transcription> result = request->result.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto &earlier : requests_) {
        if (earlier->is_preview) {
          earlier->should_stop = true;
        }
      }
      requests_.push_back(std::move(request));
    }
    has_request_.notify_one();
    return result.get();
  }

private:
  struct Request {
    std::vector<float> samples;
    bool is_preview = false;
    std::atomic<bool> should_stop{false};
    std::promise<Transcription> result;
  };

  void Run(Recognizer &recognizer) {
    while (true) {
      std::shared_ptr<Request> request;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        has_request_.wait(lock, [this] { return !requests_.empty(); });
        request = requests_.front();
      }
      std::exception_ptr error;
      Transcription transcription{.was_stopped = true};
      try {
        if (!request->should_stop) {
          transcription =
              recognizer.Transcribe(request->samples, request->should_stop);
        }
      } catch (...) {
        error = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        requests_.pop_front();
      }
      if (error) {
        request->result.set_exception(error);
      } else {
        request->result.set_value(std::move(transcription));
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable has_request_;
  // The first one is running.
  std::deque<std::shared_ptr<Request>> requests_;
};

template <typename Value> Value ReadValue(std::string_view bytes, size_t at) {
  Value value;
  std::memcpy(&value, bytes.substr(at, sizeof(value)).data(), sizeof(value));
  return value;
}

// 16 kHz mono samples of a WAV file with 16-bit or float values.
std::vector<float> DecodeWav(std::string_view file) {
  constexpr size_t kChunkHeader = 8, kFormatSize = 16;
  constexpr uint16_t kInteger = 1, kFloat = 3;
  if (file.size() < 12 || file.substr(0, 4) != "RIFF" ||
      file.substr(8, 4) != "WAVE") {
    throw std::invalid_argument("the audio is not a WAV file");
  }
  uint16_t format = 0, bits = 0;
  size_t at = 12;
  while (at + kChunkHeader <= file.size()) {
    const std::string_view name = file.substr(at, 4);
    const auto size = ReadValue<uint32_t>(file, at + 4);
    const std::string_view chunk = file.substr(at + kChunkHeader, size);
    if (name == "fmt " && chunk.size() >= kFormatSize) {
      format = ReadValue<uint16_t>(chunk, 0);
      bits = ReadValue<uint16_t>(chunk, 14);
      if (ReadValue<uint16_t>(chunk, 2) != 1 ||
          ReadValue<uint32_t>(chunk, 4) != kSampleRate) {
        throw std::invalid_argument("the audio must be 16 kHz mono");
      }
    } else if (name == "data" && format == kInteger && bits == 16) {
      std::vector<float> samples(chunk.size() / sizeof(int16_t));
      for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] =
            static_cast<float>(ReadValue<int16_t>(chunk, i * sizeof(int16_t))) /
            32768.0f;
      }
      return samples;
    } else if (name == "data" && format == kFloat && bits == 32) {
      std::vector<float> samples(chunk.size() / sizeof(float));
      std::memcpy(samples.data(), chunk.data(), samples.size() * sizeof(float));
      return samples;
    }
    // note (XXXXRT): chunks start at even places.
    at += kChunkHeader + size + (size & 1u);
  }
  throw std::invalid_argument("the WAV file has no 16-bit or float samples");
}

struct Form {
  std::string file;
  std::string preview;
  std::string *field = nullptr;
};

int ChooseField(const char *key, const char *, char *, size_t, void *data) {
  auto *form = static_cast<Form *>(data);
  const std::string_view name = key;
  form->field = name == "file"      ? &form->file
                : name == "preview" ? &form->preview
                                    : nullptr;
  return form->field == nullptr ? MG_FORM_FIELD_STORAGE_SKIP
                                : MG_FORM_FIELD_STORAGE_GET;
}

int AppendToField(const char *, const char *value, size_t size, void *data) {
  static_cast<Form *>(data)->field->append(value, size);
  return MG_FORM_FIELD_HANDLE_GET;
}

int Reply(mg_connection *connection, int status, const nlohmann::json &body) {
  // note (XXXXRT): the end of a stopped preview can lack bytes of its last
  // character.
  const std::string text =
      body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  mg_printf(connection,
            "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\n\r\n",
            status, mg_get_response_code_text(connection, status), text.size());
  mg_write(connection, text.data(), text.size());
  return status;
}

int HandleTranscription(mg_connection *connection, void *data) {
  Form form;
  mg_form_data_handler handler{ChooseField, AppendToField, nullptr, &form};
  if (mg_handle_form_request(connection, &handler) < 1) {
    return Reply(connection, 400, {{"detail", "a form with a file is needed"}});
  }
  try {
    const Transcription result = static_cast<Worker *>(data)->Transcribe(
        DecodeWav(form.file), form.preview == "true");
    return Reply(connection, 200,
                 {{"text", result.text},
                  {"was_stopped", result.was_stopped},
                  {"token_count", result.token_count},
                  {"round_count", result.round_count},
                  {"encode_ms", result.encode_ms},
                  {"prefill_ms", result.prefill_ms},
                  {"decode_ms", result.decode_ms}});
  } catch (const std::invalid_argument &error) {
    return Reply(connection, 400, {{"detail", error.what()}});
  } catch (const std::exception &error) {
    return Reply(connection, 500, {{"detail", error.what()}});
  }
}

int HandleHealth(mg_connection *connection, void *) {
  return Reply(connection, 200, {{"status", "healthy"}});
}

int Serve(const std::vector<std::string> &arguments) {
  std::string folder, port = "8000";
  bool uses_cuda_graph = true;
  for (size_t i = 1; i < arguments.size(); ++i) {
    if (arguments[i] == "--port" && i + 1 < arguments.size()) {
      port = arguments[++i];
    } else if (arguments[i] == "--no-cuda-graph") {
      uses_cuda_graph = false;
    } else if (folder.empty() && !arguments[i].starts_with("--")) {
      folder = arguments[i];
    } else {
      folder.clear();
      break;
    }
  }
  if (folder.empty()) {
    std::cerr << "usage: " << arguments[0]
              << " folder [--port 8000] [--no-cuda-graph]\n";
    return 2;
  }
  Worker worker(folder, uses_cuda_graph);

  mg_init_library(0);
  const std::string address = "127.0.0.1:" + port;
  const char *options[] = {"listening_ports",
                           address.c_str(),
                           "enable_keep_alive",
                           "yes",
                           "tcp_nodelay",
                           "1",
                           "num_threads",
                           "8",
                           nullptr};
  const mg_callbacks callbacks{};
  mg_context *context = mg_start(&callbacks, nullptr, options);
  if (context == nullptr) {
    throw std::runtime_error("cannot listen on " + address);
  }
  mg_set_request_handler(context, "/v1/audio/transcriptions$",
                         HandleTranscription, &worker);
  mg_set_request_handler(context, "/health$", HandleHealth, nullptr);
  std::signal(SIGINT, [](int) { is_ending = true; });
  std::signal(SIGTERM, [](int) { is_ending = true; });
  std::cerr << "listening on " << address << std::endl;
  while (!is_ending) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  mg_stop(context);
  // note (XXXXRT): the worker still waits for requests on its own thread.
  std::_Exit(0);
}

} // namespace

} // namespace executorch_asr

int main(int argc, char **argv) {
  try {
    return executorch_asr::Serve({argv, argv + argc});
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
