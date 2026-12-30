// SPDX-License-Identifier: Apache-2.0
// Checkpoint-free unit tests + optional PerceptionEngine self-test for
// AmphionLive native MLX runtime.

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_heads.h"
#include "amphionlive/amphionlive_perception.h"
#include "amphionlive/amphionlive_session.h"
#include "common/audio.h"
#include "common/gpu_turn_gate.h"
#include "common/realtime_duplex.h"
#include "mlx/mlx.h"
#include "qwen3_tts/qwen3_tts_model.h"
#include "qwen3_tts/qwen3_tts_stream.h"

namespace {

int g_failures = 0;

void Expect(bool cond, const std::string &msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void TestToolCallXmlParser() {
  // 1. Valid delegate call
  {
    const std::string raw =
        "<tool_call><function=delegate>"
        "<parameter=text>search Tokyo weather today</parameter>"
        "<parameter=kind>task</parameter>"
        "</function></tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(parsed.has_value(), "valid delegate call should parse: " + err);
    if (parsed) {
      Expect(parsed->name == "delegate", "fn name should be delegate");
      Expect(parsed->arguments.at("text") == "search Tokyo weather today",
             "text param mismatch");
      Expect(parsed->arguments.at("kind") == "task", "kind param mismatch");
    }
  }
  // 2. Valid memory call with whitespace around tags
  {
    const std::string raw =
        "<tool_call>\n  <function=memory>\n"
        "    <parameter=op>add</parameter>\n"
        "    <parameter=text>Parked on level 3B</parameter>\n"
        "  </function>\n</tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(parsed.has_value(), "valid memory call should parse: " + err);
    if (parsed) {
      Expect(parsed->name == "memory", "fn name should be memory");
      Expect(parsed->arguments.at("op") == "add", "op param mismatch");
      Expect(parsed->arguments.at("text") == "Parked on level 3B",
             "memory text mismatch");
    }
  }
  // 3. Invalid envelope
  {
    std::string err;
    const auto parsed =
        amphionlive::ParseToolCallXml("<function=delegate></function>", &err);
    Expect(!parsed.has_value(), "missing <tool_call> envelope must fail");
  }
  // 4. Duplicate parameter
  {
    const std::string raw = "<tool_call><function=delegate>"
                            "<parameter=text>a</parameter>"
                            "<parameter=text>b</parameter>"
                            "</function></tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(!parsed.has_value(), "duplicate parameter must fail");
  }
  // 5. Trailing garbage
  {
    const std::string raw = "<tool_call><function=delegate>"
                            "<parameter=text>a</parameter>oops"
                            "</function></tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(!parsed.has_value(), "trailing text must fail");
  }
  // 6. 4-bit fallback: delegate parameter emitted as text>...</text> or
  //    text=...</text> without <parameter= prefix
  {
    const std::string raw =
        "<tool_call><function=delegate>text>用蓝色那一版</text></function>"
        "</tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(parsed.has_value(), "delegate text>...</text> fallback must parse");
    if (parsed) {
      Expect(parsed->name == "delegate", "fallback fn name mismatch");
      Expect(parsed->arguments.size() == 1 &&
                 parsed->arguments.at("text") == "用蓝色那一版",
             "fallback text> payload mismatch");
    }
  }
  {
    const std::string raw =
        "<tool_call><function=delegate>text=Order a pizza.</text></function>"
        "</tool_call>";
    std::string err;
    const auto parsed = amphionlive::ParseToolCallXml(raw, &err);
    Expect(parsed.has_value(), "delegate text=...</text> fallback must parse");
    if (parsed) {
      Expect(parsed->arguments.at("text") == "Order a pizza.",
             "fallback text= payload mismatch");
    }
  }
  // 7. Fallback must not accept empty payload, wrong function, or missing close
  {
    std::string err;
    Expect(!amphionlive::ParseToolCallXml(
                "<tool_call><function=delegate>text></text></function>"
                "</tool_call>",
                &err)
                .has_value(),
           "empty fallback delegate text must fail");
    Expect(!amphionlive::ParseToolCallXml(
                "<tool_call><function=memory>text>foo</text></function>"
                "</tool_call>",
                &err)
                .has_value(),
           "fallback must apply only to delegate");
  }
  std::cout << "[PASS] TestToolCallXmlParser\n";
}

void TestSystemPromptLanguageWithInstructions() {
  amphionlive::AmphionLiveConfig cfg;
  cfg.prompt_profile = "9b_reproduction";
  cfg.frontend_contract = nlohmann::ordered_json{
      {"system_prompt", "English contract prompt."},
      {"qa_system_prompt", "English QA prompt."},
      {"tool_schemas",
       nlohmann::ordered_json::array({nlohmann::ordered_json{
           {"name", "delegate"},
           {"description", "Delegate a task."},
           {"parameters",
            {{"type", "object"},
             {"properties", {{"text", {{"type", "string"}}}}},
             {"required", nlohmann::ordered_json::array({"text"})}}}}})}};

  cfg.delegation_prompts_v5_1 = {{"en", "English contract prompt."},
                                 {"zh", "你是一个语音智能体。"}};
  cfg.chinese_system_prompts = {
      {"English QA prompt.", "你是一名乐于助人的语音助手。"}};
  const std::string zh_prompt = amphionlive::RenderSystemPromptText(
      cfg, "delegation", "zh", "Vocabulary: SGLang, vLLM.");
  Expect(zh_prompt.find("你是一个语音智能体") != std::string::npos,
         "zh delegation prompt must keep Chinese base when instructions set");
  Expect(zh_prompt.find("English contract prompt.") == std::string::npos,
         "zh delegation prompt must not fall back to English base");
  Expect(zh_prompt.find("Vocabulary: SGLang, vLLM.") != std::string::npos,
         "zh delegation prompt must append custom instructions");
  Expect(zh_prompt.find("<tools>") != std::string::npos &&
             zh_prompt.find("\"delegate\"") != std::string::npos,
         "zh delegation prompt must keep tool schema block");

  const std::string en_prompt = amphionlive::RenderSystemPromptText(
      cfg, "delegation", "en", "Vocabulary: SGLang.");
  Expect(en_prompt.find("English contract prompt.") != std::string::npos,
         "en delegation prompt must use contract prompt with instructions");
  Expect(en_prompt.find("Vocabulary: SGLang.") != std::string::npos,
         "en delegation prompt must append custom instructions");

  const std::string zh_qa = amphionlive::RenderSystemPromptText(
      cfg, "qa", "zh", "Keep replies short.");
  Expect(zh_qa.find("你是一名乐于助人的语音助手") != std::string::npos,
         "zh qa prompt must keep Chinese QA base");
  Expect(zh_qa.find("Keep replies short.") != std::string::npos,
         "zh qa prompt must append custom instructions");
  Expect(zh_qa.find("<tools>") == std::string::npos,
         "qa prompt must omit tool schema block");

  cfg.chinese_system_prompts.clear();
  bool has_thrown = false;
  try {
    amphionlive::RenderSystemPromptText(cfg, "qa", "zh", "");
  } catch (const std::invalid_argument &) {
    has_thrown = true;
  }
  Expect(has_thrown, "a bundle without Chinese prompts must refuse zh");

  std::cout << "[PASS] TestSystemPromptLanguageWithInstructions\n";
}

void TestGpuTurnGateSafety() {
  omni_common::GpuTurnGate gate;
  // 1) ForegroundGuard must release gpu_busy_ if an exception is thrown.
  bool caught = false;
  try {
    omni_common::GpuTurnGate::ForegroundGuard guard(&gate);
    throw std::runtime_error("simulated foreground failure");
  } catch (const std::runtime_error &) {
    caught = true;
  }
  Expect(caught, "ForegroundGuard test should catch simulated error");

  std::atomic<bool> cancel{false};
  bool ran = false;
  const bool ok = gate.RunBackgroundSlice(5.0, cancel, [&] { ran = true; });
  Expect(
      ok && ran,
      "GpuTurnGate must allow background slice after ForegroundGuard unwinds");

  // 2) RunBackgroundSlice must also release gpu_busy_ when fn throws.
  bool bg_caught = false;
  try {
    (void)gate.RunBackgroundSlice(5.0, cancel, [&] {
      throw std::runtime_error("background slice error");
    });
  } catch (const std::runtime_error &) {
    bg_caught = true;
  }
  Expect(bg_caught, "RunBackgroundSlice should propagate exception");
  { omni_common::GpuTurnGate::ForegroundGuard guard(&gate); }

  // 3) SingleSessionSlot enforces exclusive admission and RAII release.
  std::atomic<bool> active{false};
  {
    omni_server::SingleSessionSlot s1(&active);
    omni_server::SingleSessionSlot s2(&active);
    Expect(s1.TryAcquire(), "first session should acquire slot");
    Expect(!s2.TryAcquire(), "second concurrent session must be rejected");
  }
  omni_server::SingleSessionSlot s3(&active);
  Expect(s3.TryAcquire(), "slot must be reusable after RAII release");

  // 4) OptionalStringField handles missing/null and rejects non-strings.
  const nlohmann::json obj = {{"a", "ok"}, {"b", nullptr}, {"c", 123}};
  Expect(omni_server::OptionalStringField(obj, "a", "d") == "ok", "present");
  Expect(omni_server::OptionalStringField(obj, "b", "d") == "d", "null");
  Expect(omni_server::OptionalStringField(obj, "missing", "d") == "d",
         "missing");
  bool bad_type = false;
  try {
    (void)omni_server::OptionalStringField(obj, "c", "d");
  } catch (const std::invalid_argument &) {
    bad_type = true;
  }
  Expect(bad_type, "non-string JSON value must throw invalid_argument");
  std::cout << "[PASS] TestGpuTurnGateSafety\n";
}

void TestGpuTurnGateHandsOver() {
  using Clock = std::chrono::steady_clock;
  omni_common::GpuTurnGate gate;
  std::atomic<bool> cancel{false};
  std::atomic<int> slice_count{0};
  const auto run_slice = [&] {
    return gate.RunBackgroundSlice(5.0, cancel, [&] { ++slice_count; });
  };

  // A long foreground step lets a waiting slice in when it yields.
  {
    omni_common::GpuTurnGate::ForegroundGuard guard(&gate);
    gate.YieldForeground();
    Expect(slice_count == 0, "yielding with no slice waiting runs none");
    std::thread background(run_slice);
    const auto give_up = Clock::now() + std::chrono::seconds(5);
    while (slice_count == 0 && Clock::now() < give_up) {
      gate.YieldForeground();
    }
    Expect(slice_count == 1, "a yielding foreground must let a slice run");
    background.join();
  }

  // A cancelled slice stops waiting for the foreground.
  {
    omni_common::GpuTurnGate::ForegroundGuard guard(&gate);
    std::atomic<bool> has_run{true};
    std::thread background([&] { has_run = run_slice(); });
    cancel = true;
    gate.NotifyCancel();
    background.join();
    Expect(!has_run && slice_count == 1, "a cancelled slice must not run");
    cancel = false;
  }

  // A slice too long for every gap still runs in the end.
  {
    omni_common::GpuTurnGate::ForegroundGuard guard(
        &gate, Clock::now() + std::chrono::minutes(1));
  }
  Expect(gate.RunBackgroundSlice(1e6, cancel, [&] { ++slice_count; }) &&
             slice_count == 2,
         "a slice longer than any gap must not wait forever");
  std::cout << "[PASS] TestGpuTurnGateHandsOver\n";
}

void TestDuplexHeadsStepByStep(const std::filesystem::path &model_dir,
                               const std::filesystem::path &encoder_dir) {
  namespace mx = mlx::core;
  const auto cfg = amphionlive::AmphionLiveConfig::Load(model_dir, encoder_dir);
  amphionlive::DuplexHeads heads(cfg, mx::bfloat16);

  const int H = cfg.backbone.hidden_size;
  const int D = cfg.encoder_dim;

  // Deterministic synthetic sequence: 100-token system prefix + 50 streaming
  // frames. Verify single-shot batch FuseCached equals 1-token incremental
  // FuseCached across fill-up (0..36) and steady state (37..49).
  mx::random::seed(42);
  const mx::array sys_emb =
      mx::astype(mx::random::normal({1, 100, H}), mx::bfloat16);
  const mx::array sys_zero = mx::zeros_like(sys_emb);
  const mx::array sys_open = mx::zeros({1, 100}, mx::bool_);

  std::vector<mx::array> text_steps, user_steps, enc_steps, hid_steps;
  std::vector<bool> closed_steps;
  for (int t = 0; t < 50; ++t) {
    text_steps.push_back(
        mx::astype(mx::random::normal({1, 1, H}), mx::bfloat16));
    user_steps.push_back(
        mx::astype(mx::random::normal({1, 1, H}), mx::bfloat16));
    enc_steps.push_back(mx::astype(mx::random::normal({D}), mx::float32));
    hid_steps.push_back(mx::astype(mx::random::normal({1, H}), mx::bfloat16));
    closed_steps.push_back(t < 20);
  }
  mx::eval(text_steps);
  mx::eval(user_steps);
  mx::eval(enc_steps);
  mx::eval(hid_steps);

  // Batch oracle: fuse entire 150-token sequence in one call
  std::vector<mx::array> all_text = {sys_emb};
  std::vector<mx::array> all_user = {sys_zero};
  all_text.insert(all_text.end(), text_steps.begin(), text_steps.end());
  all_user.insert(all_user.end(), user_steps.begin(), user_steps.end());
  std::vector<bool> all_closed(100, false);
  all_closed.insert(all_closed.end(), closed_steps.begin(), closed_steps.end());
  std::vector<uint8_t> closed_u8(all_closed.begin(), all_closed.end());
  const mx::array batch_closed =
      mx::astype(mx::array(closed_u8.data(), {1, 150}, mx::uint8), mx::bool_);
  auto batch_cache = heads.NewFusionCache();
  const mx::array batch_fused =
      heads.FuseCached(mx::concatenate(all_text, 1),
                       mx::concatenate(all_user, 1), batch_closed, batch_cache);
  mx::eval(batch_fused);

  // One frame at a time
  auto fuse_cache = heads.NewFusionCache();
  auto yield_cache = heads.NewYieldCache();
  mx::eval(heads.FuseCached(sys_emb, sys_zero, sys_open, fuse_cache));

  float max_fuse_err = 0.0f;
  for (int t = 0; t < 50; ++t) {
    const mx::array cf = mx::array({closed_steps[t]}, {1, 1}, mx::bool_);
    const mx::array f =
        heads.FuseCached(text_steps[t], user_steps[t], cf, fuse_cache);
    const mx::array yl = heads.ReadoutYieldLogitCached(
        hid_steps[t], enc_steps[t], yield_cache, !closed_steps[t], "either");
    mx::eval({f, yl});
    const mx::array ref_t =
        mx::slice(batch_fused, {0, 100 + t, 0}, {1, 101 + t, H});
    const mx::array fe = mx::max(mx::abs(mx::subtract(
        mx::astype(ref_t, mx::float32), mx::astype(f, mx::float32))));
    mx::eval(fe);
    max_fuse_err = std::max(max_fuse_err, fe.item<float>());
  }
  std::cout << "[HEADS] 50 frames incremental vs batch max_fuse_err="
            << max_fuse_err << "\n";
  Expect(max_fuse_err < 0.08f, "incremental cached fusion drift vs batch");
}

void TestQwen3TtsStreamed(const std::filesystem::path &tts_dir) {
  namespace mx = mlx::core;
  qwen3_tts::Qwen3TtsModel model(tts_dir);
  std::atomic<bool> cancel{false};
  qwen3_tts::SamplingConfig sc;
  sc.talker = {0.0f, 0, 1.0f};
  sc.code_predictor = {0.0f, 0, 1.0f};
  sc.repetition_penalty = 1.05f;
  sc.seed = 42;

  auto batch_prompt = model.BuildPrompt("The capital of France is Paris.",
                                        "serena", "english", "");
  batch_prompt.text_up_front = false;
  std::vector<mx::array> batch_codes;
  model.Generate(batch_prompt, sc, 40, cancel,
                 [&](const mx::array &c) { batch_codes.push_back(c); });

  const auto voice = model.PrepareVoice("serena", "english");
  const std::vector<std::string> deltas = {"The", " capital", " of", " France",
                                           " is", " Paris",   "."};
  std::vector<int> ids;
  for (const auto &d : deltas) {
    const auto d_ids = model.EncodeText(d);
    ids.insert(ids.end(), d_ids.begin(), d_ids.end());
  }
  size_t pos = 0;
  std::vector<mx::array> stream_codes;
  model.GenerateStreaming(
      voice, sc, 40, cancel,
      [&] {
        return pos < ids.size() ? std::optional(ids[pos++]) : std::nullopt;
      },
      [&](const mx::array &c) { stream_codes.push_back(c); },
      [](const std::function<void()> &slice) { slice(); });

  Expect(!batch_codes.empty() && !stream_codes.empty(),
         "GenerateStreaming produced no frames");
  const int count_diff = std::abs(static_cast<int>(batch_codes.size()) -
                                  static_cast<int>(stream_codes.size()));
  Expect(count_diff <= 4, "GenerateStreaming frame count diverged from batch");
  int c0_prefix_matches = 0;
  const size_t prefix_n = std::min<size_t>(
      ids.size(), std::min(batch_codes.size(), stream_codes.size()));
  for (size_t i = 0; i < prefix_n; ++i) {
    mx::eval({batch_codes[i], stream_codes[i]});
    if (batch_codes[i].data<int32_t>()[0] ==
        stream_codes[i].data<int32_t>()[0]) {
      ++c0_prefix_matches;
    }
  }
  std::cout << "[TTS STREAM] batch=" << batch_codes.size()
            << " stream=" << stream_codes.size()
            << " text_prefix_c0_match=" << c0_prefix_matches << "/" << prefix_n
            << "\n";
  Expect(c0_prefix_matches == static_cast<int>(prefix_n),
         "GenerateStreaming text-conditioned codebook-0 mismatch");

  const mx::array ref_arr =
      model.speech_decoder().Decode(mx::stack(batch_codes, 0));
  mx::eval(ref_arr);
  const std::vector<float> ref(ref_arr.data<float>(),
                               ref_arr.data<float>() + ref_arr.size());
  auto dec_state = model.speech_decoder().NewStreamState();
  std::vector<float> got;
  for (const auto &c : batch_codes) {
    const mx::array a =
        model.speech_decoder().DecodeStep(mx::reshape(c, {1, -1}), dec_state);
    got.insert(got.end(), a.data<float>(), a.data<float>() + a.size());
  }
  double sig = 0.0, err = 0.0;
  for (size_t i = 0; i < std::min(ref.size(), got.size()); ++i) {
    sig += static_cast<double>(ref[i]) * ref[i];
    const double d = static_cast<double>(ref[i]) - got[i];
    err += d * d;
  }
  const double snr_db = 10.0 * std::log10((sig + 1e-12) / (err + 1e-12));
  std::cout << "[VOCODER STATEFUL] frames=" << batch_codes.size()
            << " SNR=" << snr_db << " dB\n";
  Expect(snr_db > 45.0, "Stateful SpeechDecoder::DecodeStep SNR too low");
  std::cout << "[PASS] TestQwen3TtsStreamed\n";
}

// What a session's client hears of its replies.
void TestStreamingTtsSession(const std::filesystem::path &tts_dir) {
  const qwen3_tts::StreamingTtsEngine engine({.model_dir = tts_dir});
  omni_common::GpuTurnGate gate;
  std::mutex mutex;
  std::condition_variable changed;
  std::map<int, size_t> pcm_bytes;
  std::map<int, qwen3_tts::SpeechEnd> ends;
  std::vector<std::pair<bool, int>> speaking;
  qwen3_tts::StreamingTtsSession session(
      engine, engine.Voice("", "en"),
      [&](const qwen3_tts::SpeechChunk &chunk) {
        std::lock_guard<std::mutex> lock(mutex);
        pcm_bytes[chunk.reply_id] += chunk.pcm16.size();
        if (chunk.end.has_value()) {
          ends[chunk.reply_id] = *chunk.end;
        } else {
        }
        changed.notify_all();
      },
      [&](bool is_speaking, int reply_id) {
        std::lock_guard<std::mutex> lock(mutex);
        speaking.emplace_back(is_speaking, reply_id);
      },
      &gate);

  session.StartReply(1);
  for (const char *delta : {"The", " capital", " of", " France", " is"}) {
    session.PushText(1, delta);
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    Expect(changed.wait_for(lock, std::chrono::seconds(30),
                            [&] { return pcm_bytes[1] > 0; }),
           "speech must start before the reply's text has ended");
  }
  session.Interrupt();
  session.PushText(1, " Paris.");
  session.StartReply(2);
  session.PushText(2, "Hello there.");
  session.FinishReply(2);
  session.WaitIdle();
  Expect(!ends.contains(1), "an interrupted reply has no last chunk");
  Expect(ends.contains(2) && ends[2] == qwen3_tts::SpeechEnd::kCompleted &&
             pcm_bytes[2] > 0,
         "the reply after an interrupted one must be spoken in full");
  Expect(speaking ==
             std::vector<std::pair<bool, int>>{
                 {true, 1}, {false, 1}, {true, 2}, {false, 2}},
         "every reply must stop speaking, interrupted or not");
  std::cout << "[PASS] TestStreamingTtsSession\n";
}

} // namespace

int main(int argc, char **argv) {
  TestToolCallXmlParser();
  TestSystemPromptLanguageWithInstructions();
  TestGpuTurnGateSafety();
  TestGpuTurnGateHandsOver();

  std::filesystem::path model_dir;
  std::filesystem::path encoder_dir;
  std::filesystem::path talker_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-path" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (arg == "--encoder-path" && i + 1 < argc) {
      encoder_dir = argv[++i];
    } else if (arg == "--talker-model-path" && i + 1 < argc) {
      talker_dir = argv[++i];
    }
  }
  if (!model_dir.empty() && !encoder_dir.empty()) {
    TestDuplexHeadsStepByStep(model_dir, encoder_dir);
  }
  if (!talker_dir.empty()) {
    TestQwen3TtsStreamed(talker_dir);
    TestStreamingTtsSession(talker_dir);
  }

  if (g_failures > 0) {
    std::cerr << g_failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "ALL TESTS PASSED\n";
  return 0;
}
