// SPDX-License-Identifier: Apache-2.0
// The fake transcriber reports the number of samples each event covers.
#include "cohere2/cohere2_realtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/audio.h"
#include "common/text.h"
#include "common/worker.h"
#include "nlohmann/json.hpp"

namespace {

using namespace std::chrono_literals;
using cohere2_transcribe::Cohere2Options;
using cohere2_transcribe::Cohere2RealtimeSession;
using omni_common::kSampleRate;

constexpr int kSecond = kSampleRate;
constexpr int kTenth = kSecond / 10;

void Require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  } else {
  }
}

template <typename Cond> void WaitFor(Cond &&condition, std::string_view what) {
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (!condition()) {
    if (std::chrono::steady_clock::now() > deadline) {
      throw std::runtime_error(std::string("timed out waiting for ") +
                               std::string(what));
    } else {
    }
    std::this_thread::sleep_for(100us);
  }
}

// Note (luwux): a no-op through the worker is the barrier: the worker runs
// jobs in order and a job's session callback finishes before the next starts.
// RequestStates cannot be one: the worker clears its running count before
// invoking the callback.
void WaitForDrain(omni_server::TranscriptionWorker &worker) {
  worker.Transcribe(
      [](const std::atomic<bool> &) {
        return omni_common::TranscriptionResult{};
      },
      omni_server::NewCancelFlag());
}

// base64 of samples as PCM16, the append event's audio.
std::string Base64Pcm(const std::vector<float> &samples) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const std::string bytes = omni_common::Pcm16Bytes(samples);
  std::string out;
  for (size_t i = 0; i < bytes.size(); i += 3) {
    const uint32_t chunk =
        (static_cast<uint8_t>(bytes[i]) << 16) |
        (i + 1 < bytes.size() ? static_cast<uint8_t>(bytes[i + 1]) << 8 : 0) |
        (i + 2 < bytes.size() ? static_cast<uint8_t>(bytes[i + 2]) : 0);
    out.push_back(kAlphabet[(chunk >> 18) & 63]);
    out.push_back(kAlphabet[(chunk >> 12) & 63]);
    out.push_back(i + 1 < bytes.size() ? kAlphabet[(chunk >> 6) & 63] : '=');
    out.push_back(i + 2 < bytes.size() ? kAlphabet[chunk & 63] : '=');
  }
  return out;
}

// A loud tone of seconds, silent before silent_seconds.
std::vector<float> Tone(int seconds, double silent_seconds = 0.0) {
  std::vector<float> samples(static_cast<size_t>(seconds) * kSecond);
  for (size_t i = static_cast<size_t>(silent_seconds * kSecond);
       i < samples.size(); ++i) {
    samples[i] = 0.3f * static_cast<float>(std::sin(0.05 * i));
  }
  return samples;
}

struct Harness {
  omni_server::TranscriptionWorker worker{[] {}, [] {}};
  std::mutex mutex;
  std::vector<nlohmann::json> events;
  std::vector<Cohere2Options> options_seen;
  // Decodes the fake transcriber answered, and those it started.
  std::atomic<int> calls{0};
  std::atomic<int> started{0};
  // Runs as each decode starts, with its index and its cancel flag.
  std::function<void(int, const std::atomic<bool> &)> before_decode;
  std::shared_ptr<Cohere2RealtimeSession> session;
  std::vector<float> audio;

  explicit Harness(std::vector<float> samples) : audio(std::move(samples)) {
    session = std::make_shared<Cohere2RealtimeSession>(
        worker,
        [this](const std::vector<float> &samples, const Cohere2Options &options,
               const std::atomic<bool> &cancel) {
          const int call = started++;
          if (before_decode) {
            before_decode(call, cancel);
          } else {
          }
          std::lock_guard<std::mutex> lock(mutex);
          options_seen.push_back(options);
          omni_common::TranscriptionResult result;
          result.text = std::to_string(samples.size());
          ++calls;
          return result;
        },
        Cohere2Options{},
        // The server's defaults.
        cohere2_transcribe::MakeRealtimeSettings(100, 1000, 30.0),
        [this](const std::string &event) {
          std::lock_guard<std::mutex> lock(mutex);
          events.push_back(nlohmann::json::parse(event));
          return true;
        });
    Send({{"type", "session.update"},
          {"session", {{"turn_detection", nullptr}}}});
  }

  bool Send(const nlohmann::json &message) { return session->Handle(message); }

  void AppendOne(int start, int end) {
    Send({{"type", "input_audio_buffer.append"},
          {"audio", Base64Pcm(std::vector<float>(audio.begin() + start,
                                                 audio.begin() + end))}});
  }

  // Appends the audio from sample start to end in 100 ms appends, letting
  // each decode finish and publish before the next append, as a real-time
  // client's decodes would within its 100 ms.
  void Append(int start, int end) {
    for (int at = start; at < end; at += kTenth) {
      AppendOne(at, std::min(end, at + kTenth));
      WaitForDrain(worker);
    }
  }

  // Appends without waiting for the decodes.
  void SendAudio(int start, int end) {
    for (int at = start; at < end; at += kTenth) {
      AppendOne(at, std::min(end, at + kTenth));
    }
  }

  std::vector<nlohmann::json> Segments(bool final) {
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<nlohmann::json> out;
    for (const nlohmann::json &event : events) {
      if (event.value("type", "") == "transcription.segment" &&
          event.at("is_final").get<bool>() == final) {
        out.push_back(event);
      } else {
      }
    }
    return out;
  }

  std::vector<std::string> Texts(bool final) {
    std::vector<std::string> texts;
    for (const nlohmann::json &event : Segments(final)) {
      texts.push_back(event.at("text"));
    }
    return texts;
  }

  nlohmann::json Last() {
    std::lock_guard<std::mutex> lock(mutex);
    return events.back();
  }
};

void ChunksEndAtQuietPoints() {
  std::vector<float> audio = Tone(38);
  const auto quiet = [&](double start_seconds, float gain) {
    for (int i = 0; i < 2 * kTenth; ++i) {
      audio[static_cast<size_t>(start_seconds * kSecond) + i] *= gain;
    }
  };
  quiet(31.0, 0.01f);
  // The quietest point before 35 s, but only 3.4 s from the end.
  quiet(34.5, 0.0f);
  auto chunks = cohere2_transcribe::CutChunks(audio, 35 * kSecond);
  Require(chunks.size() == 2 && chunks[0].second > 31 * kSecond &&
              chunks[0].second < 31 * kSecond + 2 * kTenth,
          "the cut is at the quiet point that leaves a 4 s chunk");
  Require(chunks[1].first == chunks[0].second &&
              chunks[1].second == audio.size(),
          "the chunks cover the audio");
  for (const auto &[start, end] :
       cohere2_transcribe::CutChunks(audio, 2 * kSecond)) {
    Require(end - start >= kSecond / 2 && end - start <= 2 * kSecond,
            "short chunks are a quarter of the limit to all of it");
  }
}

// More audio than one segment waits behind a decode when done arrives: the
// flush cuts it as a long recording is cut.
void FlushCutsLongAudio() {
  std::vector<float> audio = Tone(32);
  std::fill_n(audio.begin() + 26 * kSecond, kSecond / 2, 0.0f);
  Harness h(audio);
  h.before_decode = [](int call, const std::atomic<bool> &cancel) {
    while (call == 0 && !cancel.load()) {
      std::this_thread::sleep_for(100us);
    }
  };
  h.SendAudio(0, kTenth);
  WaitFor([&] { return h.started.load() == 1; }, "the first preview");
  h.AppendOne(kTenth, 32 * kSecond);
  h.Send({{"type", "transcription.done"}});
  Require(h.Texts(true) == std::vector<std::string>{"416800", "95200"},
          "the finals end at the quiet point and cover the audio");
}

void PreviewCadence() {
  Harness h(Tone(40));
  Require(h.Last().value("type", "") == "transcription_session.updated",
          "session.update is acknowledged");
  h.Append(0, 2 * kTenth);
  Require(h.Texts(false) == std::vector<std::string>{"1600"},
          "the first preview at 0.1 s");
  h.Append(2 * kTenth, 25 * kTenth);
  for (const nlohmann::json &preview : h.Segments(false)) {
    Require(preview.at("segment_id") == 0, "previews are of segment 0");
  }
  // Then each second of new audio: 1.1 s and 2.1 s.
  Require(h.Texts(false) == std::vector<std::string>{"1600", "17600", "33600"},
          "previews at 0.1, 1.1 and 2.1 s");
}

void NoPreviewBeforeAudibleAudio() {
  Harness h(Tone(40, 1.0));
  h.Append(0, kSecond);
  Require(h.Segments(false).empty(), "no preview of silence");
  h.Append(kSecond, kSecond + kTenth);
  Require(h.Texts(false) == std::vector<std::string>{"17600"},
          "the first preview once the audio is audible, of the whole segment");
}

void FinalAtTheLongestSegment() {
  std::vector<float> audio = Tone(40);
  std::fill_n(audio.begin() + 27 * kSecond, kSecond / 2, 0.0f);
  Harness h(audio);
  h.Append(0, 30 * kSecond - kTenth);
  Require(h.Segments(true).empty(), "no final before 30 s");
  h.Append(30 * kSecond - kTenth, 32 * kSecond);
  std::vector<std::string> finals = h.Texts(true);
  Require(finals == std::vector<std::string>{"432800"},
          "at 30 s one final up to the quiet point at 27 s");
  Require(h.Segments(true)[0].at("segment_id") == 0,
          "the first final is segment 0");
  // Previews after the cut are of segment 1 and start at the cut.
  const nlohmann::json last_preview = h.Segments(false).back();
  Require(last_preview.at("segment_id") == 1, "later previews are segment 1");
  Require(!h.Send({{"type", "transcription.done"}}), "done ends the session");
  finals = h.Texts(true);
  Require(finals == std::vector<std::string>{"432800", "79200"},
          "the rest, from the cut on, is finalized at done");
  const nlohmann::json completed = h.Last();
  Require(completed.value("type", "") == "transcription.completed",
          "done sends transcription.completed");
  Require(completed.at("text") == omni_common::JoinTranscriptParts(finals),
          "the completed text joins the finals");
}

void ShortRestTranscribed() {
  Harness h(Tone(40));
  h.Append(0, 2 * kTenth);
  h.Send({{"type", "transcription.done"}});
  Require(h.Texts(true) == std::vector<std::string>{"3200"},
          "a 0.2 s rest with sound is transcribed");
}

void SilentRestFinalizedEmpty() {
  Harness h(std::vector<float>(2 * kSecond, 0.0f));
  h.Append(0, kSecond / 2);
  h.Send({{"type", "transcription.done"}});
  Require(h.Segments(false).empty(), "no preview of silence");
  Require(h.Texts(true) == std::vector<std::string>{""},
          "a silent segment's final is empty");
  Require(h.calls.load() == 0, "and it is not decoded");
  Require(h.Last().at("text") == "", "nothing completed");
}

void SessionOptionsReachDecodes() {
  Harness h(Tone(40));
  h.Send({{"type", "session.update"},
          {"session",
           {{"turn_detection", nullptr},
            {"language", "ja-JP"},
            {"transcript_mode", "clean"}}}});
  h.Append(0, kSecond);
  h.Send({{"type", "transcription.done"}});
  std::lock_guard<std::mutex> lock(h.mutex);
  Require(!h.options_seen.empty(), "a preview ran");
  Require(h.options_seen.front().language == "ja" &&
              h.options_seen.front().transcript_mode == "clean",
          "the session's language and mode reach the decode");
  Require(h.options_seen.front().max_new_tokens == 0 &&
              h.options_seen.front().stop_on_token_loop,
          "a preview has the decoder's budget and the loop guard");
}

// The first preview runs until it is cancelled; audio for a second preview
// arrives meanwhile. transcription.done cancels the first, and its completion
// must not start the second: the flush's final follows it directly.
void FlushSkipsDuePreview() {
  Harness h(Tone(40));
  h.before_decode = [](int call, const std::atomic<bool> &cancel) {
    while (call == 0 && !cancel.load()) {
      std::this_thread::sleep_for(100us);
    }
  };
  h.SendAudio(0, kSecond / 2);
  WaitFor([&] { return h.started.load() == 1; }, "the first preview");
  h.SendAudio(kSecond / 2, 2 * kSecond);
  Require(!h.Send({{"type", "transcription.done"}}), "done ends the session");
  Require(h.started.load() == 2, "only the cancelled preview and the final");
  Require(h.Segments(false).empty(), "the cancelled preview is not sent");
  Require(h.Texts(true) == std::vector<std::string>{"32000"},
          "the final covers all 2 s");
}

// A preview runs until Close() cancels it; the audio that arrived meanwhile
// makes another due, which must not start.
void CloseStartsNothing() {
  Harness h(Tone(40));
  h.before_decode = [](int call, const std::atomic<bool> &cancel) {
    while (call == 0 && !cancel.load()) {
      std::this_thread::sleep_for(100us);
    }
  };
  h.SendAudio(0, kSecond / 2);
  WaitFor([&] { return h.started.load() == 1; }, "the first preview");
  h.SendAudio(kSecond / 2, 2 * kSecond);
  h.session->Close();
  // The first drain passes the cancelled preview's callback; a decode that
  // callback started would have run by the end of the second.
  WaitForDrain(h.worker);
  WaitForDrain(h.worker);
  Require(h.started.load() == 1, "no decode starts after Close()");
}

void SettingsRefused() {
  const auto refused = [](int first_ms, int interval_ms, double max_seconds) {
    try {
      cohere2_transcribe::MakeRealtimeSettings(first_ms, interval_ms,
                                               max_seconds);
      return false;
    } catch (const std::invalid_argument &) {
      return true;
    }
  };
  Require(!refused(100, 1000, 35.0), "a 35 s segment is the model's window");
  Require(refused(100, 1000, 36.0) && refused(100, 1000, 1.0),
          "a segment outside 2 to 35 s is refused");
  Require(refused(0, 1000, 30.0) && refused(100, 0, 30.0) &&
              refused(100, 1000, 0.0),
          "a cadence that is not positive is refused");
}

void RefusedEvents() {
  Harness h(Tone(40));
  h.Send({{"type", "session.update"},
          {"session",
           {{"turn_detection", nullptr}, {"transcript_mode", "literal"}}}});
  Require(h.Last().at("error").at("code") == "invalid_transcript_mode",
          "an unknown transcript mode is refused");
  for (const nlohmann::json &language :
       {nlohmann::json("xx"), nlohmann::json(5)}) {
    h.Send(
        {{"type", "session.update"},
         {"session", {{"turn_detection", nullptr}, {"language", language}}}});
    Require(h.Last().at("error").at("code") == "invalid_language",
            "a language the model does not take is refused");
  }
  h.Send({{"type", "session.update"},
          {"session", {{"turn_detection", {{"type", "server_vad"}}}}}});
  Require(h.Last().at("error").at("code") == "unsupported_session",
          "server turn detection is refused");
  h.Send({{"type", "input_audio_buffer.final_start"}});
  Require(h.Last().at("error").at("code") == "invalid_event",
          "an unknown event is refused");
}

} // namespace

int main() {
  const std::vector<std::pair<const char *, void (*)()>> scenarios = {
      {"chunks end at quiet points", ChunksEndAtQuietPoints},
      {"flush cuts long audio", FlushCutsLongAudio},
      {"preview cadence", PreviewCadence},
      {"no preview before audible audio", NoPreviewBeforeAudibleAudio},
      {"final at the longest segment", FinalAtTheLongestSegment},
      {"short rest transcribed", ShortRestTranscribed},
      {"silent rest finalized empty", SilentRestFinalizedEmpty},
      {"session options reach decodes", SessionOptionsReachDecodes},
      {"flush skips a due preview", FlushSkipsDuePreview},
      {"close starts nothing", CloseStartsNothing},
      {"settings refused", SettingsRefused},
      {"refused events", RefusedEvents},
  };
  int failures = 0;
  for (const auto &[name, run] : scenarios) {
    try {
      run();
      std::cout << "ok   " << name << "\n";
    } catch (const std::exception &error) {
      std::cout << "FAIL " << name << ": " << error.what() << "\n";
      ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}
