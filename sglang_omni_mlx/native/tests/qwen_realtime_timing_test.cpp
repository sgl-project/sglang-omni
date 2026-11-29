// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "common/generation.h"
#include "common/transcription.h"
#include "qwen3_asr/http_final.h"
#include "qwen3_asr/realtime.h"

namespace {

bool Check(bool condition, const char *expression) {
  if (condition) {
    return true;
  }
  std::fprintf(stderr, "check failed: %s\n", expression);
  return false;
}

std::string AudioBase64(int sample_count) {
  static constexpr char alphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> bytes;
  bytes.reserve(static_cast<size_t>(sample_count) * 2);
  for (int i = 0; i < sample_count; ++i) {
    bytes.push_back(0xe8);
    bytes.push_back(0x03);
  }
  std::string encoded;
  for (size_t i = 0; i < bytes.size(); i += 3) {
    const uint32_t a = bytes[i];
    const uint32_t b = i + 1 < bytes.size() ? bytes[i + 1] : 0;
    const uint32_t c = i + 2 < bytes.size() ? bytes[i + 2] : 0;
    const uint32_t value = (a << 16) | (b << 8) | c;
    encoded += alphabet[(value >> 18) & 63];
    encoded += alphabet[(value >> 12) & 63];
    encoded += i + 1 < bytes.size() ? alphabet[(value >> 6) & 63] : '=';
    encoded += i + 2 < bytes.size() ? alphabet[value & 63] : '=';
  }
  return encoded;
}

bool WaitFor(const std::atomic<int> &value, int target) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (value.load(std::memory_order_acquire) < target) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

struct SessionOutput {
  std::string log;
  int previews = 0;
};

SessionOutput RunSession(bool profile) {
  omni_server::TranscriptionWorker worker([] {}, [] {}, 1);
  qwen3_asr::Qwen3ASRTranscriber transcriber;
  qwen3_asr::RealtimeSettings settings =
      qwen3_asr::MakeRealtimeSettings(1000, 100, 30);
  settings.profile = profile;
  std::atomic<int> previews{0};
  std::ostringstream captured;
  const auto old = std::cerr.rdbuf(captured.rdbuf());
  const auto session = std::make_shared<qwen3_asr::RealtimeSession>(
      worker, transcriber, settings, [&previews](const std::string &raw) {
        const auto event = nlohmann::json::parse(raw);
        if (event.value("type", "") == "transcription.segment" &&
            !event.value("is_final", true)) {
          previews.fetch_add(1, std::memory_order_release);
        }
        return true;
      });
  session->Handle({{"type", "session.update"}, {"session", {}}});
  session->Handle(
      {{"type", "input_audio_buffer.append"}, {"audio", AudioBase64(1600)}});
  const bool previewed = WaitFor(previews, 1);
  session->Handle({{"type", "transcription.done"}});
  session->Close();
  std::cerr.rdbuf(old);
  return {captured.str(),
          previews.load(std::memory_order_acquire) + (previewed ? 0 : 100)};
}

SessionOutput RunFinalRetrySession() {
  omni_server::TranscriptionWorker worker([] {}, [] {}, 1);
  qwen3_asr::Qwen3ASRTranscriber transcriber;
  qwen3_asr::RealtimeSettings settings =
      qwen3_asr::MakeRealtimeSettings(1000, 100, 30);
  settings.profile = true;
  std::atomic<int> previews{0};
  std::ostringstream captured;
  const auto old = std::cerr.rdbuf(captured.rdbuf());
  const auto session = std::make_shared<qwen3_asr::RealtimeSession>(
      worker, transcriber, settings, [&previews](const std::string &raw) {
        const auto event = nlohmann::json::parse(raw);
        if (event.value("type", "") == "transcription.segment" &&
            !event.value("is_final", true)) {
          previews.fetch_add(1, std::memory_order_release);
        }
        return true;
      });
  session->Handle(
      {{"type", "session.update"}, {"session", {{"language", "en"}}}});
  session->Handle(
      {{"type", "input_audio_buffer.append"}, {"audio", AudioBase64(1600)}});
  const bool first_decoded = WaitFor(transcriber.transcription_count, 1);
  session->Handle(
      {{"type", "input_audio_buffer.append"}, {"audio", AudioBase64(16000)}});
  const bool second_decoded = WaitFor(transcriber.transcription_count, 2);
  transcriber.length_on_prefix = true;
  session->Handle({{"type", "transcription.done"}});
  session->Close();
  std::cerr.rdbuf(old);
  return {captured.str(), previews.load(std::memory_order_acquire) +
                              (first_decoded && second_decoded ? 0 : 100)};
}

std::vector<nlohmann::json> Timings(const std::string &log) {
  std::vector<nlohmann::json> timings;
  std::istringstream lines(log);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.find("qwen_realtime_timing") == std::string::npos) {
      continue;
    }
    timings.push_back(nlohmann::json::parse(line));
  }
  return timings;
}

} // namespace

int main() {
  qwen3_asr::RealtimeDecodeTiming timing;
  timing.session_id = 3;
  timing.segment_id = 4;
  timing.decode_index = 5;
  timing.kind = "preview";
  timing.audio_sample_count = 1600;
  timing.end_sample = 1600;
  timing.submitted_at_ms = 100;
  timing.started_at_ms = 110;
  timing.finished_at_ms = 160;
  timing.succeeded = true;
  const auto json = qwen3_asr::RealtimeDecodeTimingJson(timing);
  const std::vector<std::string> schema = {
      "event",         "session_id",         "segment_id", "decode_index",
      "kind",          "audio_sample_count", "end_sample", "submitted_at_ms",
      "started_at_ms", "finished_at_ms",     "succeeded"};
  if (!Check(json.size() == schema.size(), "exact schema size") ||
      !Check(json["event"] == "qwen_realtime_timing", "event") ||
      !Check(json["session_id"] == 3, "session_id") ||
      !Check(json["segment_id"] == 4, "segment_id") ||
      !Check(json["decode_index"] == 5, "decode_index") ||
      !Check(json["kind"] == "preview", "kind") ||
      !Check(json["audio_sample_count"] == 1600, "audio_sample_count") ||
      !Check(json["end_sample"] == 1600, "end_sample") ||
      !Check(json["submitted_at_ms"] == 100, "submitted_at_ms") ||
      !Check(json["started_at_ms"] == 110, "started_at_ms") ||
      !Check(json["finished_at_ms"] == 160, "finished_at_ms") ||
      !Check(json["succeeded"], "succeeded")) {
    return 1;
  }
  for (const std::string &key : schema) {
    if (!Check(json.contains(key), key.c_str())) {
      return 1;
    }
  }
  for (const std::string &key :
       std::vector<std::string>{"text", "prompt", "audio", "speaker"}) {
    if (!Check(!json.contains(key), key.c_str())) {
      return 1;
    }
  }

  const SessionOutput profiled = RunSession(true);
  const auto events = Timings(profiled.log);
  if (!Check(profiled.previews == 1, "preview completed") ||
      !Check(events.size() == 2, "preview and final timing") ||
      !Check(events[0]["kind"] == "preview", "preview kind") ||
      !Check(events[1]["kind"] == "final", "final kind")) {
    return 1;
  }
  for (size_t i = 0; i < events.size(); ++i) {
    const auto &event = events[i];
    if (!Check(event["session_id"].get<uint64_t>() > 0, "session id") ||
        !Check(event["segment_id"] == 0, "segment id") ||
        !Check(event["decode_index"] == static_cast<int>(i + 1),
               "decode index") ||
        !Check(event["audio_sample_count"] == 1600, "sample count") ||
        !Check(event["end_sample"] == 1600, "end sample") ||
        !Check(event["succeeded"], "decode succeeded") ||
        !Check(event["submitted_at_ms"].get<int64_t>() > 0,
               "submitted timestamp") ||
        !Check(event["submitted_at_ms"] <= event["started_at_ms"],
               "queue order") ||
        !Check(event["started_at_ms"] <= event["finished_at_ms"],
               "decode order")) {
      return 1;
    }
  }

  const SessionOutput final_retry = RunFinalRetrySession();
  const auto retry_events = Timings(final_retry.log);
  const std::vector<std::string> retry_kinds = {"preview", "preview", "final",
                                                "final_retry"};
  if (!Check(final_retry.previews == 1, "Final-retry previews completed") ||
      !Check(retry_events.size() == retry_kinds.size(),
             "preview, Final and Final-retry timings")) {
    return 1;
  }
  for (size_t i = 0; i < retry_events.size(); ++i) {
    if (!Check(retry_events[i]["kind"] == retry_kinds[i], "Final-retry kind") ||
        !Check(retry_events[i]["decode_index"] == static_cast<int>(i + 1),
               "Final-retry decode index") ||
        !Check(retry_events[i]["succeeded"], "Final-retry decode succeeded")) {
      return 1;
    }
  }

  qwen3_asr::RealtimeSettings http_settings =
      qwen3_asr::MakeRealtimeSettings(1000, 100, 30);
  http_settings.profile = true;
  qwen3_asr::Qwen3ASRTranscriber http_transcriber;
  const std::atomic<bool> no_cancel{false};

  qwen3_asr::FinalReuse reuse;
  reuse.reuse = std::make_shared<qwen3_asr::RefreshReuse>();
  const auto reused_job = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      qwen3_asr::TranscriptionOptions{}, reuse, false);
  std::ostringstream reused_captured;
  const auto reused_old = std::cerr.rdbuf(reused_captured.rdbuf());
  reused_job(no_cancel);
  std::cerr.rdbuf(reused_old);
  const auto reused_events = Timings(reused_captured.str());
  if (!Check(reused_events.size() == 1, "reused HTTP Final timing") ||
      !Check(reused_events[0]["kind"] == "http_final",
             "reused HTTP Final kind") ||
      !Check(reused_events[0]["succeeded"], "reused HTTP Final succeeded") ||
      !Check(reused_events[0]["submitted_at_ms"] <=
                 reused_events[0]["started_at_ms"],
             "reused HTTP Final queue order") ||
      !Check(reused_events[0]["started_at_ms"] <=
                 reused_events[0]["finished_at_ms"],
             "reused HTTP Final decode order") ||
      !Check(reused_job.target<qwen3_asr::BatchableTranscription>() == nullptr,
             "reused HTTP Final is not batched") ||
      !Check(http_transcriber.reuse_count.load(std::memory_order_acquire) == 1,
             "reused HTTP Final passed reuse")) {
    return 1;
  }

  qwen3_asr::TranscriptionOptions direct_options;
  direct_options.repetition_penalty = 1.1f;
  const auto direct_job = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      direct_options, qwen3_asr::FinalReuse{}, false);
  std::ostringstream direct_captured;
  const auto direct_old = std::cerr.rdbuf(direct_captured.rdbuf());
  direct_job(no_cancel);
  std::cerr.rdbuf(direct_old);
  const auto direct_events = Timings(direct_captured.str());
  if (!Check(direct_events.size() == 1, "direct HTTP Final timing") ||
      !Check(direct_events[0]["kind"] == "http_final",
             "direct HTTP Final kind") ||
      !Check(direct_events[0]["succeeded"], "direct HTTP Final succeeded") ||
      !Check(direct_events[0]["submitted_at_ms"] <=
                 direct_events[0]["started_at_ms"],
             "direct HTTP Final queue order") ||
      !Check(direct_job.target<qwen3_asr::BatchableTranscription>() == nullptr,
             "direct HTTP Final is not batched") ||
      !Check(direct_events[0]["started_at_ms"] <=
                 direct_events[0]["finished_at_ms"],
             "direct HTTP Final decode order")) {
    return 1;
  }

  http_transcriber.fail_transcribe.store(true, std::memory_order_release);
  const auto failed_job = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      direct_options, qwen3_asr::FinalReuse{}, false);
  std::ostringstream failed_captured;
  const auto failed_old = std::cerr.rdbuf(failed_captured.rdbuf());
  bool failed_threw = false;
  try {
    failed_job(no_cancel);
  } catch (...) {
    failed_threw = true;
  }
  std::cerr.rdbuf(failed_old);
  http_transcriber.fail_transcribe.store(false, std::memory_order_release);
  const auto failed_events = Timings(failed_captured.str());
  if (!Check(failed_threw, "failed HTTP Final threw") ||
      !Check(failed_events.size() == 1, "failed HTTP Final timing") ||
      !Check(failed_events[0]["kind"] == "http_final",
             "failed HTTP Final kind") ||
      !Check(!failed_events[0]["succeeded"],
             "failed HTTP Final did not succeed") ||
      !Check(failed_events[0]["started_at_ms"] <=
                 failed_events[0]["finished_at_ms"],
             "failed HTTP Final decode order")) {
    return 1;
  }

  const auto ignore_completion =
      [](std::optional<omni_common::TranscriptionResult>, std::exception_ptr) {
      };
  omni_server::TranscriptionWorker batch_worker(
      [] {}, [] {}, 2, qwen3_asr::BatchableTranscriptionRunner());
  std::atomic<int> batch_blocker_started{0};
  std::atomic<int> release_batch_blocker{0};
  batch_worker.Submit(
      [&](const std::atomic<bool> &) {
        batch_blocker_started.store(1, std::memory_order_release);
        while (!release_batch_blocker.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return omni_common::TranscriptionResult{};
      },
      omni_server::NewCancelFlag(), ignore_completion);
  const bool batch_blocker_running = WaitFor(batch_blocker_started, 1);
  const auto batch_job_a = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      qwen3_asr::TranscriptionOptions{}, qwen3_asr::FinalReuse{}, false);
  const auto batch_job_b = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      qwen3_asr::TranscriptionOptions{}, qwen3_asr::FinalReuse{}, false);
  if (!Check(batch_job_a.target<qwen3_asr::BatchableTranscription>() != nullptr,
             "batch Final A is batchable") ||
      !Check(batch_job_b.target<qwen3_asr::BatchableTranscription>() != nullptr,
             "batch Final B is batchable")) {
    return 1;
  }
  std::atomic<int> batch_completed{0};
  std::ostringstream batch_captured;
  const auto batch_old = std::cerr.rdbuf(batch_captured.rdbuf());
  const auto complete_batch =
      [&](std::optional<omni_common::TranscriptionResult>, std::exception_ptr) {
        batch_completed.fetch_add(1, std::memory_order_release);
      };
  batch_worker.Submit(batch_job_a, omni_server::NewCancelFlag(),
                      complete_batch);
  batch_worker.Submit(batch_job_b, omni_server::NewCancelFlag(),
                      complete_batch);
  release_batch_blocker.store(1, std::memory_order_release);
  const bool batch_done = WaitFor(batch_completed, 2);
  std::cerr.rdbuf(batch_old);
  const auto batch_events = Timings(batch_captured.str());
  if (!Check(batch_blocker_running, "batch blocker started") ||
      !Check(batch_done, "batch completed") ||
      !Check(batch_events.size() == 2, "two batch Final timings") ||
      !Check(http_transcriber.batch_calls.load(std::memory_order_acquire) == 1,
             "one batch call") ||
      !Check(http_transcriber.batch_request_count.load(
                 std::memory_order_acquire) == 2,
             "two requests batched")) {
    return 1;
  }
  for (const auto &event : batch_events) {
    if (!Check(event["kind"] == "http_final", "batch Final kind") ||
        !Check(event["succeeded"], "batch Final succeeded") ||
        !Check(event["submitted_at_ms"] <= event["started_at_ms"],
               "batch Final queue order") ||
        !Check(event["started_at_ms"] <= event["finished_at_ms"],
               "batch Final decode order")) {
      return 1;
    }
  }

  omni_server::TranscriptionWorker cancel_worker(
      [] {}, [] {}, 1, qwen3_asr::BatchableTranscriptionRunner());
  std::atomic<int> blocker_started{0};
  std::atomic<int> release_blocker{0};
  cancel_worker.Submit(
      [&](const std::atomic<bool> &) {
        blocker_started.store(1, std::memory_order_release);
        while (!release_blocker.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return omni_common::TranscriptionResult{};
      },
      omni_server::NewCancelFlag(), ignore_completion);
  const bool blocker_running = WaitFor(blocker_started, 1);
  const auto cancelled_job = qwen3_asr::PrepareHTTPFinalDecode(
      http_transcriber, http_settings, std::vector<float>(1600, 0.1f),
      qwen3_asr::TranscriptionOptions{}, qwen3_asr::FinalReuse{}, false);
  const auto cancelled_cancel = omni_server::NewCancelFlag();
  std::atomic<int> cancelled_completed{0};
  std::atomic<bool> cancelled_generation{false};
  std::ostringstream cancel_captured;
  const auto cancel_old = std::cerr.rdbuf(cancel_captured.rdbuf());
  cancel_worker.Submit(
      cancelled_job, cancelled_cancel,
      [&](std::optional<omni_common::TranscriptionResult>,
          std::exception_ptr error) {
        if (error) {
          try {
            std::rethrow_exception(error);
          } catch (const omni_common::GenerationCancelled &) {
            cancelled_generation.store(true, std::memory_order_release);
          } catch (...) {
          }
        }
        cancelled_completed.fetch_add(1, std::memory_order_release);
      });
  cancelled_cancel->store(true);
  release_blocker.store(1, std::memory_order_release);
  const bool cancelled_done = WaitFor(cancelled_completed, 1);
  std::cerr.rdbuf(cancel_old);
  const auto cancel_events = Timings(cancel_captured.str());
  if (!Check(blocker_running, "queued-cancellation blocker started") ||
      !Check(cancelled_done, "queued cancellation completed") ||
      !Check(cancelled_generation.load(std::memory_order_acquire),
             "queued cancellation error") ||
      !Check(cancel_events.size() == 1, "queued cancellation timing")) {
    return 1;
  }
  if (!Check(cancel_events[0]["kind"] == "http_final",
             "queued cancellation kind") ||
      !Check(!cancel_events[0]["succeeded"], "queued cancellation failed") ||
      !Check(cancel_events[0]["submitted_at_ms"] <=
                 cancel_events[0]["started_at_ms"],
             "queued cancellation queue order") ||
      !Check(cancel_events[0]["started_at_ms"] <=
                 cancel_events[0]["finished_at_ms"],
             "queued cancellation decode order")) {
    return 1;
  }
  const SessionOutput unprofiled = RunSession(false);
  if (!Check(unprofiled.previews == 1, "unprofiled preview completed") ||
      !Check(Timings(unprofiled.log).empty(), "profiling is off by default")) {
    return 1;
  }
  std::puts("ok: preview, Final-retry, reused, direct, batch, failed and "
            "cancelled HTTP Final timings");
  return 0;
}
