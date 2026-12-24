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

  std::cout << "[PASS] TestSystemPromptLanguageWithInstructions\n";
}

void TestPerceptionStandalone(const std::filesystem::path &encoder_dir,
                              const std::filesystem::path &vad_dir,
                              const std::filesystem::path &wav_path) {
  namespace mx = mlx::core;
  amphionlive::AmphionLiveConfig cfg;
  cfg.encoder_dir = encoder_dir;
  cfg.vad_dir = vad_dir;
  cfg.encoder_prime_frames = 76;
  cfg.user_frame_lag = 1;
  cfg.att_left_context = 56;
  cfg.att_right_context = 1;

  const auto pcm =
      omni_common::DecodeWav(omni_common::ReadFile(wav_path), 16000);

  auto run_dtype = [&](const std::string &dtype_name, int bits) {
    amphionlive::RuntimeOptions opts;
    opts.encoder_dtype = dtype_name;
    opts.encoder_bits = bits;
    opts.async_eval_pipeline = false;

    const auto t0 = std::chrono::steady_clock::now();
    amphionlive::PerceptionEngine engine(cfg, opts);
    const double load_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();

    auto state = engine.NewSession();
    std::vector<mx::array> frames;
    double enc_sum = 0.0;
    int enc_calls = 0;
    int speech_blocks = 0;

    constexpr int kBlock = amphionlive::kFrameSamples;
    for (size_t off = 0; off < pcm.size(); off += kBlock) {
      std::vector<float> block(kBlock, 0.0f);
      const size_t n = std::min<size_t>(kBlock, pcm.size() - off);
      std::copy_n(pcm.data() + off, n, block.data());
      auto out = engine.StepBlock(state, block.data(), kBlock);
      if (out.is_listening_speech) {
        ++speech_blocks;
      }
      if (out.encoder_ms > 0.01) {
        enc_sum += out.encoder_ms;
        ++enc_calls;
      }
      if (out.encoder_frame.has_value()) {
        mx::eval(*out.encoder_frame);
        frames.push_back(*out.encoder_frame);
      }
    }
    Expect(!frames.empty(),
           "Perception produced zero frames for " + dtype_name);
    Expect(speech_blocks > 0, "VAD detected zero speech blocks");
    const mx::array stacked = mx::stack(frames, 0);
    mx::eval(stacked);
    std::cout << "[PERCEPTION] dtype=" << dtype_name << " bits=" << bits
              << " load+prime=" << load_ms << "ms"
              << " frames=" << frames.size()
              << " speech_blocks=" << speech_blocks
              << " enc_calls=" << enc_calls
              << " avg_enc=" << (enc_calls ? enc_sum / enc_calls : 0.0) << "ms"
              << " amortized_per_80ms="
              << (frames.empty() ? 0.0 : enc_sum / frames.size()) << "ms\n";
    return stacked;
  };

  const mx::array ref_fp32 = run_dtype("fp32", 0);
  const mx::array out_fp16 = run_dtype("fp16", 0);
  const mx::array out_bf16 = run_dtype("bf16", 0);
  const mx::array out_fp16_q8 = run_dtype("fp16", 8);

  auto report_diff = [&](const std::string &label, const mx::array &cand) {
    const mx::array diff = mx::abs(mx::subtract(ref_fp32, cand));
    const mx::array max_abs = mx::max(diff);
    const mx::array mean_abs = mx::mean(diff);
    // Cosine similarity per frame
    const mx::array dot = mx::sum(mx::multiply(ref_fp32, cand), -1);
    const mx::array norm_a =
        mx::sqrt(mx::add(mx::sum(mx::square(ref_fp32), -1), mx::array(1e-12f)));
    const mx::array norm_b =
        mx::sqrt(mx::add(mx::sum(mx::square(cand), -1), mx::array(1e-12f)));
    const mx::array cos = mx::divide(dot, mx::multiply(norm_a, norm_b));
    const mx::array min_cos = mx::min(cos);
    const mx::array mean_cos = mx::mean(cos);
    mx::eval({max_abs, mean_abs, min_cos, mean_cos});
    std::cout << "[PARITY vs fp32] " << label
              << " max_abs=" << max_abs.item<float>()
              << " mean_abs=" << mean_abs.item<float>()
              << " min_cos=" << min_cos.item<float>()
              << " mean_cos=" << mean_cos.item<float>() << "\n";
  };

  report_diff("fp16", out_fp16);
  report_diff("bf16", out_bf16);
  report_diff("fp16+q8", out_fp16_q8);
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
  // frames
  mx::random::seed(42);
  const mx::array sys_emb =
      mx::astype(mx::random::normal({1, 100, H}), mx::bfloat16);
  const mx::array sys_zero = mx::zeros_like(sys_emb);
  const mx::array sys_open = mx::zeros({1, 100}, mx::bool_);

  // 1. System prefix parity
  auto [ref_sys, ref_sys_proj] =
      heads.Fuse(sys_emb, sys_zero, sys_open, std::nullopt);
  std::optional<mx::array> ref_hist =
      mx::slice(ref_sys_proj, {0, 100 - heads.fusion_history_frames(), 0},
                {1, 100, cfg.fusion_dim});
  auto fuse_cache = heads.NewFusionCache();
  const mx::array cached_sys =
      heads.FuseCached(sys_emb, sys_zero, sys_open, fuse_cache);
  mx::eval({ref_sys, *ref_hist, cached_sys});

  const mx::array sys_diff = mx::max(mx::abs(mx::subtract(
      mx::astype(ref_sys, mx::float32), mx::astype(cached_sys, mx::float32))));
  mx::eval(sys_diff);
  std::cout << "[HEADS PARITY] sys_prefill max_abs=" << sys_diff.item<float>()
            << "\n";
  Expect(sys_diff.item<float>() < 0.05f, "sys_prefill fusion cache drift!");

  // 2. 50 streaming 1-token steps (covering fill-up 0..36 AND steady
  // state 37..49)
  auto yield_cache = heads.NewYieldCache();
  std::optional<mx::array> ref_yield_hist;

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

  // Run stateless reference and time frames 37..49 (steady state)
  std::vector<mx::array> ref_fused_out;
  std::vector<float> ref_yield_out;
  double ref_fuse_ms = 0.0, ref_yield_ms = 0.0;
  for (int t = 0; t < 50; ++t) {
    const mx::array cf = mx::array({closed_steps[t]}, {1, 1}, mx::bool_);
    const auto t0 = std::chrono::steady_clock::now();
    auto [f, p] = heads.Fuse(text_steps[t], user_steps[t], cf, ref_hist);
    const mx::array comb = mx::concatenate({*ref_hist, p}, 1);
    ref_hist =
        mx::slice(comb, {0, comb.shape(1) - heads.fusion_history_frames(), 0},
                  {1, comb.shape(1), cfg.fusion_dim});
    mx::eval({f, *ref_hist});
    const double df = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    const auto t1 = std::chrono::steady_clock::now();
    auto [yl, nyh] = heads.ReadoutYieldLogit(
        hid_steps[t], enc_steps[t], ref_yield_hist, !closed_steps[t], "either");
    ref_yield_hist = nyh;
    mx::eval(yl);
    const double dy = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t1)
                          .count();
    if (t >= 37) {
      ref_fuse_ms += df;
      ref_yield_ms += dy;
    }
    ref_fused_out.push_back(f);
    ref_yield_out.push_back(yl.item<float>());
  }

  // Run cached O(1) path and time frames 37..49
  float max_fuse_err = 0.0f;
  float max_yield_err = 0.0f;
  double cached_fuse_ms = 0.0, cached_yield_ms = 0.0;
  for (int t = 0; t < 50; ++t) {
    const mx::array cf = mx::array({closed_steps[t]}, {1, 1}, mx::bool_);
    const auto t0 = std::chrono::steady_clock::now();
    mx::array f =
        heads.FuseCached(text_steps[t], user_steps[t], cf, fuse_cache);
    mx::eval(f);
    const double df = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    const auto t1 = std::chrono::steady_clock::now();
    mx::array yl = heads.ReadoutYieldLogitCached(
        hid_steps[t], enc_steps[t], yield_cache, !closed_steps[t], "either");
    mx::eval(yl);
    const double dy = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t1)
                          .count();
    if (t >= 37) {
      cached_fuse_ms += df;
      cached_yield_ms += dy;
    }
    const mx::array fe =
        mx::max(mx::abs(mx::subtract(mx::astype(ref_fused_out[t], mx::float32),
                                     mx::astype(f, mx::float32))));
    mx::eval(fe);
    max_fuse_err = std::max(max_fuse_err, fe.item<float>());
    max_yield_err =
        std::max(max_yield_err, std::abs(ref_yield_out[t] - yl.item<float>()));
  }

  const int n_steady = 13;
  std::cout << "[HEADS PARITY] 50 frames max_fuse_err=" << max_fuse_err
            << " max_yield_logit_err=" << max_yield_err << "\n";
  std::cout << "[HEADS SPEED steady] stateless: fuse=" << ref_fuse_ms / n_steady
            << "ms yield=" << ref_yield_ms / n_steady
            << "ms total=" << (ref_fuse_ms + ref_yield_ms) / n_steady << "ms\n";
  std::cout << "[HEADS SPEED steady] cached O(1): fuse="
            << cached_fuse_ms / n_steady
            << "ms yield=" << cached_yield_ms / n_steady
            << "ms total=" << (cached_fuse_ms + cached_yield_ms) / n_steady
            << "ms ("
            << (ref_fuse_ms + ref_yield_ms) /
                   std::max(1e-6, cached_fuse_ms + cached_yield_ms)
            << "x speedup!)\n";
  Expect(max_fuse_err < 0.08f, "cached fusion drift vs stateless");
  Expect(max_yield_err < 0.08f, "cached yield logit drift vs stateless");

  // Also test cached + Q8 heads speed & parity!
  amphionlive::RuntimeOptions q8_opts;
  q8_opts.heads_bits = 8;
  amphionlive::DuplexHeads heads_q8(cfg, q8_opts, mx::bfloat16);
  auto fc_q8 = heads_q8.NewFusionCache();
  auto yc_q8 = heads_q8.NewYieldCache();
  mx::eval(heads_q8.FuseCached(sys_emb, sys_zero, sys_open, fc_q8));
  double q8_fuse_ms = 0.0, q8_yield_ms = 0.0;
  float q8_max_yield_err = 0.0f;
  for (int t = 0; t < 50; ++t) {
    const mx::array cf = mx::array({closed_steps[t]}, {1, 1}, mx::bool_);
    const auto t0 = std::chrono::steady_clock::now();
    mx::array f = heads_q8.FuseCached(text_steps[t], user_steps[t], cf, fc_q8);
    mx::eval(f);
    const double df = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const auto t1 = std::chrono::steady_clock::now();
    mx::array yl = heads_q8.ReadoutYieldLogitCached(
        hid_steps[t], enc_steps[t], yc_q8, !closed_steps[t], "either");
    mx::eval(yl);
    const double dy = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t1)
                          .count();
    if (t >= 37) {
      q8_fuse_ms += df;
      q8_yield_ms += dy;
    }
    q8_max_yield_err = std::max(q8_max_yield_err,
                                std::abs(ref_yield_out[t] - yl.item<float>()));
  }
  std::cout << "[HEADS SPEED steady] cached+Q8: fuse=" << q8_fuse_ms / n_steady
            << "ms yield=" << q8_yield_ms / n_steady
            << "ms total=" << (q8_fuse_ms + q8_yield_ms) / n_steady
            << "ms (max_yield_err=" << q8_max_yield_err << ")\n";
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

  // 6. FusedQmvQ4G64 & FusedQ4LmHeadArgmax (4-bit g=64 bf16 parity +
  // bias/mask!)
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
    const mx::array got = amphionlive::FusedQmvQ4G64(x, q[0], q[1], q[2]);
    const float eq = max_err(ref, got);
    std::cout << "[KERNEL] FusedQmvQ4G64(4096x4096) max_err=" << eq << "\n";
    Expect(eq < 0.05f, "FusedQmvQ4G64 parity failed");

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
  if (mlx::core::metal::is_available()) {
    TestFusedMetalKernelsParity();
  } else {
    std::cout << "[SKIP] TestFusedMetalKernelsParity (Metal unavailable)\n";
  }

  std::filesystem::path model_dir;
  std::filesystem::path encoder_dir;
  std::filesystem::path vad_dir;
  std::filesystem::path wav_path;
  std::filesystem::path talker_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model-path" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (arg == "--encoder-path" && i + 1 < argc) {
      encoder_dir = argv[++i];
    } else if (arg == "--vad-path" && i + 1 < argc) {
      vad_dir = argv[++i];
    } else if (arg == "--wav" && i + 1 < argc) {
      wav_path = argv[++i];
    } else if (arg == "--talker-model-path" && i + 1 < argc) {
      talker_dir = argv[++i];
    }
  }
  if (!encoder_dir.empty() && !wav_path.empty()) {
    TestPerceptionStandalone(encoder_dir, vad_dir, wav_path);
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
