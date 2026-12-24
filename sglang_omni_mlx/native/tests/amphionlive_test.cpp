// SPDX-License-Identifier: Apache-2.0
// Checkpoint-free unit tests + optional PerceptionEngine self-test for
// AmphionLive native MLX runtime.

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_heads.h"
#include "amphionlive/amphionlive_kernels.h"
#include "amphionlive/amphionlive_perception.h"
#include "amphionlive/amphionlive_session.h"
#include "common/audio.h"
#include "common/gpu_turn_gate.h"
#include "common/realtime_duplex.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"
#include "qwen3_tts/qwen3_tts_model.h"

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

  cfg.delegation_prompts_v5_1["zh"] = "自定义中文委派提示词。";
  const std::string zh_override =
      amphionlive::RenderSystemPromptText(cfg, "delegation", "zh", "");
  Expect(zh_override.find("自定义中文委派提示词。") != std::string::npos,
         "zh delegation prompt must prefer checkpoint v5.1 override");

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

void TestDuplexHeadsCacheParity(const std::filesystem::path &model_dir,
                                const std::filesystem::path &encoder_dir) {
  namespace mx = mlx::core;
  const auto cfg = amphionlive::AmphionLiveConfig::Load(model_dir, encoder_dir);
  amphionlive::RuntimeOptions opts;
  opts.heads_bits = 0;
  amphionlive::DuplexHeads heads(cfg, opts, mx::bfloat16);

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

  // Incremental O(1) path
  auto fuse_cache = heads.NewFusionCache();
  auto yield_cache = heads.NewYieldCache();
  mx::eval(heads.FuseCached(sys_emb, sys_zero, sys_open, fuse_cache));

  float max_fuse_err = 0.0f;
  std::vector<float> bf16_yield_out;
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
    bf16_yield_out.push_back(yl.item<float>());
  }
  std::cout << "[HEADS PARITY] 50 frames incremental vs batch max_fuse_err="
            << max_fuse_err << "\n";
  Expect(max_fuse_err < 0.08f, "incremental cached fusion drift vs batch");

  // Q8 cached parity vs BF16
  amphionlive::RuntimeOptions q8_opts;
  q8_opts.heads_bits = 8;
  amphionlive::DuplexHeads heads_q8(cfg, q8_opts, mx::bfloat16);
  auto fc_q8 = heads_q8.NewFusionCache();
  auto yc_q8 = heads_q8.NewYieldCache();
  mx::eval(heads_q8.FuseCached(sys_emb, sys_zero, sys_open, fc_q8));
  float q8_max_yield_err = 0.0f;
  for (int t = 0; t < 50; ++t) {
    const mx::array cf = mx::array({closed_steps[t]}, {1, 1}, mx::bool_);
    const mx::array f =
        heads_q8.FuseCached(text_steps[t], user_steps[t], cf, fc_q8);
    const mx::array yl = heads_q8.ReadoutYieldLogitCached(
        hid_steps[t], enc_steps[t], yc_q8, !closed_steps[t], "either");
    mx::eval({f, yl});
    q8_max_yield_err = std::max(q8_max_yield_err,
                                std::abs(bf16_yield_out[t] - yl.item<float>()));
  }
  std::cout << "[HEADS PARITY] Q8 vs BF16 max_yield_err=" << q8_max_yield_err
            << "\n";
  Expect(q8_max_yield_err < 0.5f, "Q8 yield logit drift vs BF16");
}

void TestFusedMetalKernelsParity() {
  namespace mx = mlx::core;
  mx::random::seed(7);

  auto max_err = [](const mx::array &a, const mx::array &b) -> float {
    const mx::array d = mx::max(mx::abs(
        mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32))));
    mx::eval(d);
    return d.item<float>();
  };

  // 1. FusedAddRmsNormT1 (H=4096, bf16 + fp32 pre-added weight)
  {
    const mx::array x =
        mx::astype(mx::random::normal({1, 1, 4096}), mx::bfloat16);
    const mx::array y =
        mx::astype(mx::random::normal({1, 1, 4096}), mx::bfloat16);
    const mx::array w = mx::add(mx::random::normal({4096}), mx::array(1.0f));
    const mx::array ref_res = mx::add(x, y);
    const mx::array ref_norm = mx::astype(
        mx::fast::rms_norm(mx::astype(ref_res, mx::float32), w, 1e-6f),
        mx::bfloat16);
    const auto got = amphionlive::FusedAddRmsNormT1(x, y, w, 1e-6f);
    const float e1 = max_err(ref_res, got.residual);
    const float e2 = max_err(ref_norm, got.normed);
    std::cout << "[KERNEL] FusedAddRmsNormT1 res_err=" << e1
              << " norm_err=" << e2 << "\n";
    Expect(e1 < 1e-4f && e2 < 0.02f, "FusedAddRmsNormT1 parity failed");
  }

  // 2. FusedSwigluSplit (I=12288)
  {
    const mx::array gu =
        mx::astype(mx::random::normal({1, 1, 24576}), mx::bfloat16);
    const mx::array ref =
        omni_common::Swiglu(mx::slice(gu, {0, 0, 0}, {1, 1, 12288}),
                            mx::slice(gu, {0, 0, 12288}, {1, 1, 24576}));
    const mx::array got = amphionlive::FusedSwigluSplit(gu);
    const float e = max_err(ref, got);
    std::cout << "[KERNEL] FusedSwigluSplit max_err=" << e << "\n";
    Expect(e < 0.05f, "FusedSwigluSplit parity failed");
  }

  // 3. FusedGdnPreStepT1 (n_k=16, n_v=32, head_dim=128)
  {
    const int n_k = 16, n_v = 32, hd = 128;
    const int conv_dim = (2 * n_k + n_v) * hd; // 8192
    const int val_dim = n_v * hd;              // 4096
    const mx::array all = mx::astype(
        mx::random::normal({1, 1, conv_dim + val_dim + 2 * n_v}), mx::bfloat16);
    const mx::array prev =
        mx::astype(mx::random::normal({1, 3, conv_dim}), mx::bfloat16);
    const mx::array cw =
        mx::astype(mx::random::normal({conv_dim, 4, 1}), mx::bfloat16);
    const mx::array alog = mx::random::normal({n_v});
    const mx::array dtb = mx::astype(mx::random::normal({n_v}), mx::bfloat16);

    // Reference
    const mx::array qkv = mx::slice(all, {0, 0, 0}, {1, 1, conv_dim});
    const mx::array b_in = mx::slice(all, {0, 0, conv_dim + val_dim},
                                     {1, 1, conv_dim + val_dim + n_v});
    const mx::array a_in = mx::slice(all, {0, 0, conv_dim + val_dim + n_v},
                                     {1, 1, conv_dim + val_dim + 2 * n_v});
    const mx::array cin = mx::concatenate({prev, qkv}, 1);
    const mx::array ref_next = mx::slice(cin, {0, 1, 0}, {1, 4, conv_dim});
    const mx::array conv_out =
        omni_common::Silu(mx::conv1d(cin, cw, 1, 0, 1, conv_dim));
    const double inv_s = std::pow(hd, -0.5);
    const float l2_eps = static_cast<float>(1e-6 * inv_s * inv_s);
    const mx::array ref_q = mx::multiply(
        omni_common::Scalar(inv_s * inv_s, mx::bfloat16),
        mx::fast::rms_norm(
            mx::reshape(mx::slice(conv_out, {0, 0, 0}, {1, 1, n_k * hd}),
                        {1, 1, n_k, hd}),
            std::nullopt, l2_eps));
    const mx::array ref_k = mx::multiply(
        omni_common::Scalar(inv_s, mx::bfloat16),
        mx::fast::rms_norm(mx::reshape(mx::slice(conv_out, {0, 0, n_k * hd},
                                                 {1, 1, 2 * n_k * hd}),
                                       {1, 1, n_k, hd}),
                           std::nullopt, l2_eps));
    const mx::array ref_v =
        mx::reshape(mx::slice(conv_out, {0, 0, 2 * n_k * hd}, {1, 1, conv_dim}),
                    {1, 1, n_v, hd});
    const mx::array ref_beta = mx::sigmoid(b_in);
    const mx::array shifted =
        mx::add(mx::astype(a_in, mx::float32), mx::astype(dtb, mx::float32));
    const mx::array ref_decay = mx::exp(
        mx::multiply(mx::negative(mx::exp(mx::astype(alog, mx::float32))),
                     mx::logaddexp(shifted, mx::array(0.0f, mx::float32))));

    const auto got =
        amphionlive::FusedGdnPreStepT1(all, prev, cw, alog, dtb, n_k, n_v, hd);
    const float eq = max_err(ref_q, got.q);
    const float ek = max_err(ref_k, got.k);
    const float ev = max_err(ref_v, got.v);
    const float ec = max_err(ref_next, got.next_conv);
    const float ed = max_err(ref_decay, got.decay);
    const float eb = max_err(ref_beta, got.beta);
    std::cout << "[KERNEL] FusedGdnPreStepT1 q=" << eq << " k=" << ek
              << " v=" << ev << " conv=" << ec << " decay=" << ed
              << " beta=" << eb << "\n";
    Expect(eq < 0.02f && ek < 0.02f && ev < 0.05f && ec < 1e-5f && ed < 1e-4f &&
               eb < 0.01f,
           "FusedGdnPreStepT1 parity failed");
  }

  // 4. FusedGdnPostRmsSwigluT1 (n_v=32, head_dim=128)
  {
    const int conv_dim = 8192, n_v = 32, hd = 128;
    const mx::array gdu =
        mx::astype(mx::random::normal({1, 1, n_v, hd}), mx::bfloat16);
    const mx::array all =
        mx::astype(mx::random::normal({1, 1, conv_dim + n_v * hd + 2 * n_v}),
                   mx::bfloat16);
    const mx::array nw = mx::astype(mx::random::normal({hd}), mx::bfloat16);
    const mx::array z = mx::reshape(
        mx::slice(all, {0, 0, conv_dim}, {1, 1, conv_dim + n_v * hd}),
        {1, 1, n_v, hd});
    const mx::array normed = mx::fast::rms_norm(gdu, nw, 1e-6f);
    const mx::array zg = mx::astype(z, mx::float32);
    const mx::array ref =
        mx::reshape(mx::astype(mx::multiply(mx::multiply(zg, mx::sigmoid(zg)),
                                            mx::astype(normed, mx::float32)),
                               mx::bfloat16),
                    {1, 1, n_v * hd});
    const mx::array got = amphionlive::FusedGdnPostRmsSwigluT1(
        gdu, all, nw, conv_dim, n_v, hd, 1e-6f);
    const float e = max_err(ref, got);
    std::cout << "[KERNEL] FusedGdnPostRmsSwigluT1 max_err=" << e << "\n";
    Expect(e < 0.1f, "FusedGdnPostRmsSwigluT1 parity failed");
  }

  // 5. FusedAttnPrepT1 + FusedAttnOutputGateT1 (9B shape: H=16, KV=4, D=256,
  // rot=64, gated)
  {
    const int H = 16, KV = 4, D = 256, rot = 64, off = 137;
    const float theta = 10000000.0f;
    const mx::array qkv = mx::astype(
        mx::random::normal({1, 1, H * 2 * D + 2 * KV * D}), mx::bfloat16);
    const mx::array qw = mx::random::normal({D});
    const mx::array kw = mx::random::normal({D});
    const mx::array q_raw = mx::reshape(
        mx::slice(qkv, {0, 0, 0}, {1, 1, H * 2 * D}), {1, 1, H, 2 * D});
    const mx::array k_raw = mx::reshape(
        mx::slice(qkv, {0, 0, H * 2 * D}, {1, 1, H * 2 * D + KV * D}),
        {1, 1, KV, D});
    const mx::array v_raw =
        mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, H * 2 * D + KV * D},
                                            {1, 1, H * 2 * D + 2 * KV * D}),
                                  {1, 1, KV, D}),
                      {0, 2, 1, 3});
    const mx::array ref_gate = mx::reshape(
        mx::slice(q_raw, {0, 0, 0, D}, {1, 1, H, 2 * D}), {1, 1, H * D});
    const mx::array qn =
        mx::astype(mx::fast::rms_norm(
                       mx::astype(mx::slice(q_raw, {0, 0, 0, 0}, {1, 1, H, D}),
                                  mx::float32),
                       mx::add(qw, mx::array(1.0f)), 1e-6f),
                   mx::bfloat16);
    const mx::array kn =
        mx::astype(mx::fast::rms_norm(mx::astype(k_raw, mx::float32),
                                      mx::add(kw, mx::array(1.0f)), 1e-6f),
                   mx::bfloat16);
    const mx::array ref_q = mx::fast::rope(mx::transpose(qn, {0, 2, 1, 3}), rot,
                                           false, theta, 1.0f, off);
    const mx::array ref_k = mx::fast::rope(mx::transpose(kn, {0, 2, 1, 3}), rot,
                                           false, theta, 1.0f, off);

    const auto got = amphionlive::FusedAttnPrepT1(
        qkv, qw, kw, H, KV, D, rot, theta, off, 1e-6f, true, true);
    const float eq = max_err(ref_q, got.q);
    const float ek = max_err(ref_k, got.k);
    const float ev = max_err(v_raw, got.v);
    const float eg = max_err(ref_gate, got.gate);
    std::cout << "[KERNEL] FusedAttnPrepT1(9B) q=" << eq << " k=" << ek
              << " v=" << ev << " gate=" << eg << "\n";
    Expect(eq < 0.05f && ek < 0.05f && ev < 1e-5f && eg < 1e-5f,
           "FusedAttnPrepT1 parity failed");

    const mx::array att =
        mx::astype(mx::random::normal({1, H, 1, D}), mx::bfloat16);
    const mx::array ref_out = mx::multiply(
        mx::reshape(mx::transpose(att, {0, 2, 1, 3}), {1, 1, H * D}),
        mx::sigmoid(ref_gate));
    const mx::array got_out = amphionlive::FusedAttnOutputGateT1(att, got.gate);
    const float eo = max_err(ref_out, got_out);
    std::cout << "[KERNEL] FusedAttnOutputGateT1 max_err=" << eo << "\n";
    Expect(eo < 0.02f, "FusedAttnOutputGateT1 parity failed");
  }

  // 6. FusedQ4LmHeadArgmax (4-bit g=64 bf16 parity + bias/mask!)
  {
    const int N = 4096, K = 4096;
    const mx::array x =
        mx::multiply(mx::astype(mx::random::normal({1, 1, K}), mx::bfloat16),
                     mx::array(0.05f, mx::bfloat16));
    const mx::array wf =
        mx::multiply(mx::astype(mx::random::normal({N, K}), mx::bfloat16),
                     mx::array(0.05f, mx::bfloat16));
    const auto q = mx::quantize(wf, 64, 4);
    const mx::array ref =
        mx::quantized_matmul(x, q[0], q[1], q[2], true, 64, 4);

    // Argmax without bias
    const mx::array x1 = mx::reshape(x, {1, K});
    const mx::array ref_flat = mx::reshape(mx::astype(ref, mx::float32), {N});
    const mx::array ref_idx = mx::argmax(ref_flat, -1);
    const mx::array got_idx =
        amphionlive::FusedQ4LmHeadArgmax(x1, q[0], q[1], q[2], -1, 0.0f);
    mx::eval({ref_idx, got_idx});
    const int ri = ref_idx.item<int>();
    const int gi = got_idx.item<int>();
    std::cout << "[KERNEL] FusedQ4LmHeadArgmax ref=" << ri << " got=" << gi
              << "\n";
    Expect(ri == gi, "FusedQ4LmHeadArgmax argmax mismatch");

    // Mask out top index with -inf -> must match 2nd-best!
    const mx::array idx_arr({ri}, {1}, mx::int32);
    const mx::array masked = mx::put_along_axis(
        ref_flat, idx_arr,
        mx::array({-std::numeric_limits<float>::infinity()}, {1}, mx::float32),
        0);
    const mx::array ref_idx2 = mx::argmax(masked, -1);
    const mx::array got_idx2 = amphionlive::FusedQ4LmHeadArgmax(
        x1, q[0], q[1], q[2], ri, -std::numeric_limits<float>::infinity());
    mx::eval({ref_idx2, got_idx2});
    Expect(ref_idx2.item<int>() == got_idx2.item<int>(),
           "FusedQ4LmHeadArgmax -inf mask mismatch");
  }
  std::cout << "[PASS] TestFusedMetalKernelsParity\n";
}

void TestQwen3TtsStreamingParity(const std::filesystem::path &tts_dir) {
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

  const auto stream_prompt =
      model.BuildStreamingPrompt("serena", "english", "");
  const auto prefix = model.PrepareStreamingPrefix(stream_prompt);
  const std::vector<std::string> deltas = {"The", " capital", " of", " France",
                                           " is", " Paris",   "."};
  std::vector<int> ids;
  for (const auto &d : deltas) {
    const auto d_ids = model.EncodeTextDelta(d);
    ids.insert(ids.end(), d_ids.begin(), d_ids.end());
  }
  size_t pos = 0;
  std::vector<mx::array> stream_codes;
  model.GenerateStreaming(
      stream_prompt, sc, 40, cancel,
      [&]() -> qwen3_tts::StreamingTextToken {
        if (pos < ids.size()) {
          return {qwen3_tts::StreamingTextToken::Kind::kToken, ids[pos++]};
        }
        return {qwen3_tts::StreamingTextToken::Kind::kEndOfText, 0};
      },
      [&](const mx::array &c) { stream_codes.push_back(c); }, nullptr, &prefix);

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
  std::cout << "[PASS] TestQwen3TtsStreamingParity\n";
}

} // namespace

int main(int argc, char **argv) {
  TestToolCallXmlParser();
  TestSystemPromptLanguageWithInstructions();
  TestGpuTurnGateSafety();
  if (mlx::core::metal::is_available()) {
    TestFusedMetalKernelsParity();
  } else {
    std::cout << "[SKIP] TestFusedMetalKernelsParity (Metal unavailable)\n";
  }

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
    TestDuplexHeadsCacheParity(model_dir, encoder_dir);
  }
  if (!talker_dir.empty()) {
    TestQwen3TtsStreamingParity(talker_dir);
  }

  if (g_failures > 0) {
    std::cerr << g_failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "ALL TESTS PASSED\n";
  return 0;
}
