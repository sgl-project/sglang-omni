// SPDX-License-Identifier: Apache-2.0
// Standalone benchmark & parity probe for AmphionLive-1.0 native MLX.
// Feeds 16 kHz WAV audio (or synthetic frames) in strict 80 ms blocks, prints
// per-stage latency percentiles, unit miss rate (>80 ms), peak MLX memory,
// generated replies, tool calls, yields, and optional Talker WAV output.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "amphionlive/amphionlive_config.h"
#include "amphionlive/amphionlive_session.h"
#include "amphionlive/amphionlive_talker.h"
#include "common/audio.h"
#include "common/layers.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"
#include "nlohmann/json.hpp"

namespace {

double Percentile(std::vector<double> v, double p) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  const double idx = p * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double Mean(const std::vector<double> &v) {
  if (v.empty()) {
    return 0.0;
  }
  return std::accumulate(v.begin(), v.end(), 0.0) /
         static_cast<double>(v.size());
}

std::string ReadTrimmedFile(const std::filesystem::path &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot read file: " + path.string());
  }
  std::string s((std::istreambuf_iterator<char>(in)),
                std::istreambuf_iterator<char>());
  while (!s.empty() &&
         (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
    s.pop_back();
  }
  return s;
}

void PrintUsage() {
  std::cerr
      << "Usage: amphionlive_probe --model-path DIR --encoder-path DIR "
         "[options]\n"
         "  --vad-path DIR             Optional Silero VAD v6 directory\n"
         "  --wav FILE                 16 kHz mono WAV input file\n"
         "  --synthetic-frames N       Run N synthetic 80 ms frames (default "
         "60)\n"
         "  --warmup-frames N          Warmup 80 ms frames before timing "
         "(default 6)\n"
         "  --tail-silence-frames N    Append N silent 80 ms frames after WAV "
         "(default 40)\n"
         "  --mode qa|delegation       Session mode (default qa)\n"
         "  --language en|zh           Prompt language (default en)\n"
         "  --instructions TEXT        Extra session instructions\n"
         "  --mlp-bits N               Load-time MLP quantization bits "
         "(0/4/6/8)\n"
         "  --attn-bits N              Load-time Attn/GDN quantization bits "
         "(0/4/6/8)\n"
         "  --lm-head-bits N           Load-time lm_head quantization bits "
         "(0/4/6/8)\n"
         "  --encoder-dtype STR        fp32 | fp16 | bf16 (default fp16)\n"
         "  --encoder-bits N           Encoder linear quant bits: 0 or 8 "
         "(default 8)\n"
         "  --heads-bits N             DuplexHeads linear quant bits: 0 or 8 "
         "(default 8)\n"
         "  --full-precision           Run encoder/heads in fp32 without "
         "quantization\n"
         "  --baseline                 Disable default optimizations "
         "(reference path)\n"
         "  --no-fuse-projections      Disable load-time projection fusion\n"
         "  --no-fast-fusion-cache     Disable O(1) banded KV-cache for "
         "DuplexHeads\n"
         "  --no-fused-metal-kernels   Disable custom fused Metal kernels\n"
         "  --no-custom-qmv            Disable FusedQ4LmHeadArgmax\n"
         "  --no-closed-slot-fast-lm   Disable 3-row closed-slot lm_head "
         "pruning\n"
         "  --no-spec-header           Disable T=6 speculative header "
         "co-prefill\n"
         "  --no-spec-dual-frame       Disable T=2 closed-slot dual-frame "
         "lookahead\n"
         "  --no-spec-tool-xml         Disable XML structural speculative "
         "verification\n"
         "  --no-talker-gpu-gate       Disable deadline-aware Talker GPU gate\n"
         "  --gpu-clock-hold           Enable Metal GPU clock hold\n"
         "  --no-compile               Disable mx::compile on small ops\n"
         "  --no-async-eval            Force per-stage synchronous eval\n"
         "  --idle-pause               Enable idle pause after 37 silent "
         "frames\n"
         "  --paced                    Pace audio blocks at real-time 80 ms "
         "cadence\n"
         "  --subblock-ms N            Feed N ms sub-blocks for early "
         "Perception trigger\n"
         "  --profile-ops              Print C=1 T=1 and multi-token scaling "
         "profile\n"
         "  --talker-backend STR       none | qwen3_tts | http (default none)\n"
         "  --talker-model-path DIR    Qwen3-TTS model dir (for qwen3_tts)\n"
         "  --speaker NAME             Speaker name (default serena)\n"
         "  --output-sample-rate HZ    24000 or 48000 (default 24000)\n"
         "  --http-tts-url URL         HTTP TTS endpoint\n"
         "  --http-tts-model MODEL     HTTP TTS model name\n"
         "  --http-tts-key-file FILE   File containing API key\n"
         "  --output-wav FILE          Save synthesized Talker PCM to WAV\n"
         "  --dump-json FILE           Write structured metrics & events JSON\n"
         "  --verbose                  Print every frame event\n";
}

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path model_path;
  std::filesystem::path encoder_path;
  std::filesystem::path vad_path;
  std::filesystem::path wav_path;
  std::filesystem::path output_wav;
  std::filesystem::path dump_json;
  std::filesystem::path http_key_file;

  amphionlive::RuntimeOptions opts;
  amphionlive::TalkerConfig talker_cfg;
  std::string instructions;
  int synthetic_frames = 60;
  int warmup_frames = 6;
  int tail_silence_frames = 40;
  bool verbose = false;
  bool profile_ops = false;
  bool wired_limit = true;
  bool paced = false;
  int subblock_ms = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + arg);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    } else if (arg == "--model-path") {
      model_path = need_val();
    } else if (arg == "--encoder-path") {
      encoder_path = need_val();
    } else if (arg == "--vad-path") {
      vad_path = need_val();
    } else if (arg == "--wav") {
      wav_path = need_val();
    } else if (arg == "--synthetic-frames") {
      synthetic_frames = std::stoi(need_val());
    } else if (arg == "--warmup-frames") {
      warmup_frames = std::stoi(need_val());
    } else if (arg == "--tail-silence-frames") {
      tail_silence_frames = std::stoi(need_val());
    } else if (arg == "--mode") {
      opts.default_mode = need_val();
    } else if (arg == "--language") {
      opts.default_language = need_val();
    } else if (arg == "--instructions") {
      instructions = need_val();
    } else if (arg == "--mlp-bits") {
      opts.mlp_bits = std::stoi(need_val());
    } else if (arg == "--attn-bits") {
      opts.attn_bits = std::stoi(need_val());
    } else if (arg == "--lm-head-bits") {
      opts.lm_head_bits = std::stoi(need_val());
    } else if (arg == "--encoder-dtype") {
      opts.encoder_dtype = need_val();
    } else if (arg == "--encoder-bits") {
      opts.encoder_bits = std::stoi(need_val());
    } else if (arg == "--full-precision") {
      opts.encoder_dtype = "fp32";
      opts.encoder_bits = 0;
      opts.heads_bits = 0;
    } else if (arg == "--baseline") {
      opts.encoder_dtype = "fp32";
      opts.encoder_bits = 0;
      opts.heads_bits = 0;
      opts.fuse_projections = false;
      opts.fast_fusion_cache = false;
      opts.fused_metal_kernels = false;
      opts.custom_qmv_q4 = false;
      opts.closed_slot_fast_lm_head = false;
      opts.spec_header_coprefill = false;
      opts.spec_dual_frame = false;
      opts.spec_tool_xml = false;
      opts.talker_gpu_gate = false;
      wired_limit = false;
    } else if (arg == "--fuse-projections") {
      opts.fuse_projections = true;
    } else if (arg == "--no-fuse-projections") {
      opts.fuse_projections = false;
    } else if (arg == "--fast-fusion-cache") {
      opts.fast_fusion_cache = true;
    } else if (arg == "--no-fast-fusion-cache") {
      opts.fast_fusion_cache = false;
    } else if (arg == "--fused-metal-kernels") {
      opts.fused_metal_kernels = true;
    } else if (arg == "--no-fused-metal-kernels") {
      opts.fused_metal_kernels = false;
    } else if (arg == "--custom-qmv") {
      opts.custom_qmv_q4 = true;
    } else if (arg == "--no-custom-qmv") {
      opts.custom_qmv_q4 = false;
    } else if (arg == "--closed-slot-fast-lm-head") {
      opts.closed_slot_fast_lm_head = true;
    } else if (arg == "--no-closed-slot-fast-lm") {
      opts.closed_slot_fast_lm_head = false;
    } else if (arg == "--spec-header") {
      opts.spec_header_coprefill = true;
    } else if (arg == "--no-spec-header") {
      opts.spec_header_coprefill = false;
    } else if (arg == "--spec-dual-frame") {
      opts.spec_dual_frame = true;
    } else if (arg == "--no-spec-dual-frame") {
      opts.spec_dual_frame = false;
    } else if (arg == "--spec-tool-xml") {
      opts.spec_tool_xml = true;
    } else if (arg == "--no-spec-tool-xml") {
      opts.spec_tool_xml = false;
    } else if (arg == "--talker-gpu-gate") {
      opts.talker_gpu_gate = true;
    } else if (arg == "--no-talker-gpu-gate") {
      opts.talker_gpu_gate = false;
    } else if (arg == "--no-wired-limit") {
      wired_limit = false;
    } else if (arg == "--fast-all") {
      opts.encoder_dtype = "fp16";
      opts.encoder_bits = 8;
      opts.heads_bits = 8;
      opts.fuse_projections = true;
      opts.fast_fusion_cache = true;
      opts.fused_metal_kernels = true;
      opts.custom_qmv_q4 = true;
      opts.closed_slot_fast_lm_head = true;
      opts.spec_header_coprefill = true;
      opts.spec_dual_frame = true;
      opts.spec_tool_xml = true;
      opts.talker_gpu_gate = true;
      wired_limit = true;
    } else if (arg == "--paced") {
      paced = true;
    } else if (arg == "--subblock-ms") {
      subblock_ms = std::stoi(need_val());
    } else if (arg == "--heads-bits") {
      opts.heads_bits = std::stoi(need_val());
    } else if (arg == "--pre-add-norm-gain") {
      opts.pre_add_norm_gain = true;
    } else if (arg == "--gpu-clock-hold") {
      opts.gpu_clock_hold = true;
    } else if (arg == "--no-compile") {
      opts.compile_ops = false;
    } else if (arg == "--no-async-eval") {
      opts.async_eval_pipeline = false;
    } else if (arg == "--idle-pause") {
      opts.idle_pause = true;
    } else if (arg == "--talker-backend") {
      talker_cfg.backend = need_val();
    } else if (arg == "--talker-model-path") {
      talker_cfg.qwen3_tts_dir = need_val();
    } else if (arg == "--speaker") {
      talker_cfg.speaker = need_val();
    } else if (arg == "--output-sample-rate") {
      talker_cfg.output_sample_rate = std::stoi(need_val());
    } else if (arg == "--http-tts-url") {
      talker_cfg.http_url = need_val();
    } else if (arg == "--http-tts-model") {
      talker_cfg.http_model = need_val();
    } else if (arg == "--http-tts-key-file") {
      http_key_file = need_val();
    } else if (arg == "--output-wav") {
      output_wav = need_val();
    } else if (arg == "--dump-json") {
      dump_json = need_val();
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (arg == "--profile-ops") {
      profile_ops = true;
    } else if (arg == "--wired-limit") {
      wired_limit = true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage();
      return 1;
    }
  }

  if (model_path.empty()) {
    PrintUsage();
    return 1;
  }
  if (!http_key_file.empty()) {
    talker_cfg.http_api_key = ReadTrimmedFile(http_key_file);
  }

  mlx::core::set_cache_limit(1024ULL * 1024ULL * 1024ULL * 2ULL); // 2 GiB
  if (wired_limit && mlx::core::metal::is_available()) {
    // get_memory_limit() defaults to 1.5x max_recommended_working_set_size;
    // cap wired limit at 0.55x (~82% of recommended working set).
    const size_t limit = static_cast<size_t>(
        static_cast<double>(mlx::core::get_memory_limit()) * 0.55);
    mlx::core::set_wired_limit(limit);
  }
  mlx::core::reset_peak_memory();

  const auto t_load0 = std::chrono::steady_clock::now();
  const auto cfg =
      amphionlive::AmphionLiveConfig::Load(model_path, encoder_path, vad_path);
  amphionlive::AmphionLiveEngine engine(cfg, opts);
  amphionlive::TalkerEngine talker_engine(talker_cfg);
  const double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load0)
                             .count();
  if (profile_ops) {
    engine.thinker().ProfileSingleTokenStep(256, 30);
  }

  // Prepare 16 kHz input audio samples
  std::vector<float> audio;
  if (!wav_path.empty()) {
    const std::string wav_bytes = omni_common::ReadFile(wav_path);
    audio = omni_common::DecodeWav(wav_bytes, amphionlive::kInputSampleRate);
    // Append tail silence so the assistant finishes speaking!
    audio.insert(audio.end(),
                 static_cast<size_t>(tail_silence_frames) *
                     amphionlive::kFrameSamples,
                 0.0f);
  } else {
    // Synthetic 80 ms frames (silence + mild 440Hz tone in frames 4..16)
    const int total_f = std::max(1, synthetic_frames);
    audio.assign(static_cast<size_t>(total_f) * amphionlive::kFrameSamples,
                 0.0f);
    for (int f = 4; f < std::min(16, total_f); ++f) {
      for (int s = 0; s < amphionlive::kFrameSamples; ++s) {
        const int idx = f * amphionlive::kFrameSamples + s;
        audio[static_cast<size_t>(idx)] =
            0.1f * std::sin(2.0f * static_cast<float>(M_PI) * 440.0f *
                            static_cast<float>(idx) / 16000.0f);
      }
    }
  }
  // Pad to multiple of 1280 samples
  const size_t rem = audio.size() % amphionlive::kFrameSamples;
  if (rem != 0) {
    audio.insert(audio.end(), amphionlive::kFrameSamples - rem, 0.0f);
  }
  const int total_blocks =
      static_cast<int>(audio.size() / amphionlive::kFrameSamples);

  // Warmup session (pre-compiles ALL Metal shaders including bias scatter &
  // header burst before timed run!)
  if (warmup_frames > 0) {
    engine.WarmupShaders();
    talker_engine.Warmup();
    amphionlive::AmphionLiveSession warm(engine);
    (void)warm.Start(opts.default_mode, opts.default_language, instructions);
    std::vector<float> tone(amphionlive::kFrameSamples, 0.0f);
    for (int s = 0; s < amphionlive::kFrameSamples; ++s) {
      tone[static_cast<size_t>(s)] =
          0.05f * std::sin(2.0f * static_cast<float>(M_PI) * 220.0f *
                           static_cast<float>(s) / 16000.0f);
    }
    for (int i = 0; i < warmup_frames; ++i) {
      (void)warm.StepBlock(tone.data(), amphionlive::kFrameSamples, false);
    }
    mlx::core::clear_cache();
  }

  // Timed session
  mlx::core::reset_peak_memory();
  amphionlive::AmphionLiveSession session(engine);
  const double sys_prefill_ms =
      session.Start(opts.default_mode, opts.default_language, instructions);

  std::mutex pcm_mutex;
  std::string collected_pcm;
  std::chrono::steady_clock::time_point first_reply_time;
  bool got_first_reply = false;
  double first_audio_after_reply_ms = -1.0;

  amphionlive::GpuTurnGate gpu_gate;
  amphionlive::GpuTurnGate *gate_ptr =
      opts.talker_gpu_gate ? &gpu_gate : nullptr;

  amphionlive::TalkerStream talker_stream(
      talker_engine,
      [&](const amphionlive::TalkerAudioChunk &chunk) {
        std::lock_guard<std::mutex> lk(pcm_mutex);
        if (!chunk.pcm16_bytes.empty()) {
          if (got_first_reply && first_audio_after_reply_ms < 0.0) {
            first_audio_after_reply_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - first_reply_time)
                    .count();
          }
          collected_pcm.append(
              reinterpret_cast<const char *>(chunk.pcm16_bytes.data()),
              chunk.pcm16_bytes.size());
        }
      },
      [&](bool speaking, int rid) {
        session.UpdateTalkerSpeaking(speaking, rid);
      },
      gate_ptr, opts.default_language);

  std::vector<double> total_ms, vad_ms, mel_ms, enc_ms, fuse_ms, bb_ms, yld_ms,
      burst_ms;
  int miss_80ms = 0;
  int active_frames = 0;
  int enc_runs = 0;
  int yield_count = 0;
  std::vector<std::string> replies;
  std::vector<amphionlive::ParsedToolCall> all_tool_calls;

  const auto stream_t0 = std::chrono::steady_clock::now();
  const int sub_samples =
      (subblock_ms > 0 && subblock_ms < amphionlive::kFrameDurationMs)
          ? (amphionlive::kInputSampleRate * subblock_ms / 1000)
          : 0;

  for (int b = 0; b < total_blocks; ++b) {
    const bool is_last = (b + 1 == total_blocks);
    const float *blk_ptr =
        audio.data() + static_cast<size_t>(b) * amphionlive::kFrameSamples;
    const auto block_release =
        stream_t0 + std::chrono::milliseconds(static_cast<int64_t>(b + 1) *
                                              amphionlive::kFrameDurationMs);
    const auto next_release =
        paced ? (block_release +
                 std::chrono::milliseconds(amphionlive::kFrameDurationMs))
              : std::chrono::steady_clock::time_point::min();

    amphionlive::FrameResult fr;
    if (sub_samples > 0) {
      // Simulate real-time sub-block streaming (e.g. 20ms chunks): trigger
      // Nemotron Perception early as soon as 256 samples arrive!
      int fed = 0;
      int sub_idx = 0;
      while (fed < amphionlive::kFrameSamples) {
        const int take =
            std::min(sub_samples, amphionlive::kFrameSamples - fed);
        if (paced) {
          const auto sub_time =
              stream_t0 +
              std::chrono::milliseconds(
                  static_cast<int64_t>(b) * amphionlive::kFrameDurationMs +
                  static_cast<int64_t>(sub_idx + 1) * subblock_ms);
          std::this_thread::sleep_until(sub_time);
        }
        const bool needs_gpu =
            gate_ptr && session.WillSubBlockTriggerEncoder(take);
        if (needs_gpu)
          gate_ptr->BeginThinker();
        session.FeedAudioSubBlock(blk_ptr + fed, take);
        if (needs_gpu)
          gate_ptr->EndThinker(block_release);
        fed += take;
        ++sub_idx;
      }
      if (gate_ptr)
        gate_ptr->BeginThinker();
      fr = session.StepBufferedBlock(blk_ptr, amphionlive::kFrameSamples,
                                     is_last);
    } else {
      if (paced) {
        std::this_thread::sleep_until(block_release);
      }
      if (gate_ptr)
        gate_ptr->BeginThinker();
      fr = session.StepBlock(blk_ptr, amphionlive::kFrameSamples, is_last);
    }
    if (fr.reply_started && fr.reply_id.has_value()) {
      if (!got_first_reply) {
        got_first_reply = true;
        first_reply_time = std::chrono::steady_clock::now();
      }
      talker_stream.StartReply(*fr.reply_id);
    }
    if (!fr.reply_text_delta.empty() && fr.reply_id.has_value()) {
      talker_stream.PushTextDelta(*fr.reply_id, fr.reply_text_delta);
    }
    if (fr.yield_fired) {
      ++yield_count;
      talker_stream.Interrupt(fr.reply_id.value_or(-1));
    }
    if (fr.reply_finished) {
      if (fr.reply_id.has_value() && !fr.yield_fired) {
        talker_stream.FinishReply(*fr.reply_id);
      }
      replies.push_back(fr.reply_text);
    }
    if (gate_ptr)
      gate_ptr->EndThinker(next_release);
    if (fr.has_frame) {
      ++active_frames;
      total_ms.push_back(fr.timing.total_ms);
      vad_ms.push_back(fr.timing.vad_ms);
      mel_ms.push_back(fr.timing.mel_ms);
      enc_ms.push_back(fr.timing.encoder_ms);
      if (fr.timing.encoder_ms > 0.0) {
        ++enc_runs;
      }
      fuse_ms.push_back(fr.timing.fusion_ms);
      bb_ms.push_back(fr.timing.backbone_ms);
      yld_ms.push_back(fr.timing.yield_ms);
      burst_ms.push_back(fr.timing.burst_ms);
      if (fr.timing.total_ms > 80.0) {
        ++miss_80ms;
      }
    }
    for (const auto &tc : fr.tool_calls) {
      all_tool_calls.push_back(tc);
    }
    if (verbose && (fr.has_frame || !fr.reply_text_delta.empty() ||
                    fr.yield_fired || !fr.tool_calls.empty())) {
      std::cout << "[blk " << std::setw(3) << b << " frm " << std::setw(3)
                << fr.frame_index << "] total=" << std::fixed
                << std::setprecision(2) << fr.timing.total_ms
                << "ms (enc=" << fr.timing.encoder_ms
                << " fuse=" << fr.timing.fusion_ms
                << " bb=" << fr.timing.backbone_ms
                << " yld=" << fr.timing.yield_ms
                << " brst=" << fr.timing.burst_ms
                << ") tok=" << fr.sampled_token_id
                << " yprob=" << std::setprecision(3) << fr.yield_prob;
      if (!fr.reply_text_delta.empty()) {
        std::cout << " delta=\"" << fr.reply_text_delta << "\"";
      }
      if (fr.yield_fired) {
        std::cout << " [YIELD]";
      }
      for (const auto &tc : fr.tool_calls) {
        std::cout << " [TOOL:" << tc.name << "]";
      }
      if (!fr.tool_call_error.empty()) {
        std::cout << " [TOOL_ERR:" << fr.tool_call_error << "]";
      }
      std::cout << "\n";
    }
  }
  if (gate_ptr) {
    gate_ptr->ClearDeadline();
  }
  talker_stream.WaitIdle();

  const size_t peak_mem = mlx::core::get_peak_memory();
  const size_t active_mem = mlx::core::get_active_memory();

  if (!output_wav.empty() && !collected_pcm.empty()) {
    const std::string wav_out = omni_common::WavBytes(
        collected_pcm, talker_engine.output_sample_rate(), 1);
    std::ofstream out(output_wav, std::ios::binary);
    out.write(wav_out.data(), static_cast<std::streamsize>(wav_out.size()));
  }

  const double miss_pct =
      active_frames > 0 ? 100.0 * static_cast<double>(miss_80ms) / active_frames
                        : 0.0;

  std::cout
      << "\n================ AMPHIONLIVE MLX PROBE SUMMARY ================\n"
      << std::fixed << std::setprecision(2)
      << "MLX runtime:    " << mlx::core::version() << "\n"
      << "Model:          " << cfg.model_dir.filename().string() << " ("
      << cfg.backbone.model_type << ", L=" << cfg.backbone.num_hidden_layers
      << ", H=" << cfg.backbone.hidden_size << ")\n"
      << "Quant/Opts:     mlp=" << opts.mlp_bits << "b attn=" << opts.attn_bits
      << "b lm_head=" << opts.lm_head_bits << "b enc=" << opts.encoder_dtype
      << "/" << opts.encoder_bits << "b fuse=" << opts.fuse_projections
      << " gain=" << opts.pre_add_norm_gain << " clk=" << opts.gpu_clock_hold
      << " async=" << opts.async_eval_pipeline
      << " talker=" << talker_cfg.backend << "\n"
      << "Load time:      " << load_ms
      << " ms | System prefill: " << sys_prefill_ms << " ms\n"
      << "Frames:         " << active_frames << " active (" << total_blocks
      << " blocks, " << enc_runs << " encoder runs)\n"
      << "Frame total:    mean=" << Mean(total_ms)
      << " ms | p50=" << Percentile(total_ms, 0.50)
      << " ms | p90=" << Percentile(total_ms, 0.90)
      << " ms | p95=" << Percentile(total_ms, 0.95)
      << " ms | p99=" << Percentile(total_ms, 0.99)
      << " ms | max=" << Percentile(total_ms, 1.00) << " ms\n"
      << "Unit miss >80ms:" << " " << miss_80ms << "/" << active_frames << " ("
      << miss_pct << "%)\n"
      << "Stage mean ms:  vad=" << Mean(vad_ms) << " mel=" << Mean(mel_ms)
      << " enc=" << Mean(enc_ms) << " fuse=" << Mean(fuse_ms)
      << " bb=" << Mean(bb_ms) << " yld=" << Mean(yld_ms)
      << " burst=" << Mean(burst_ms) << "\n"
      << "MLX memory:     active="
      << static_cast<double>(active_mem) / (1024.0 * 1024.0 * 1024.0)
      << " GiB | peak="
      << static_cast<double>(peak_mem) / (1024.0 * 1024.0 * 1024.0) << " GiB\n"
      << "Replies:        " << replies.size() << " | Yields: " << yield_count
      << " | Tool calls: " << all_tool_calls.size() << "\n";
  if (first_audio_after_reply_ms >= 0.0) {
    std::cout << "Talker TTFA:    " << first_audio_after_reply_ms
              << " ms | Output PCM: " << collected_pcm.size() << " bytes\n";
  }
  for (size_t i = 0; i < replies.size(); ++i) {
    std::cout << "  Reply #" << (i + 1) << ": " << replies[i] << "\n";
  }
  for (size_t i = 0; i < all_tool_calls.size(); ++i) {
    nlohmann::json args = all_tool_calls[i].arguments;
    std::cout << "  Tool  #" << (i + 1) << ": " << all_tool_calls[i].name << "("
              << args.dump() << ")\n";
  }
  std::cout
      << "===============================================================\n";

  if (!dump_json.empty()) {
    nlohmann::json j = {
        {"model", cfg.model_dir.filename().string()},
        {"model_type", cfg.backbone.model_type},
        {"mlp_bits", opts.mlp_bits},
        {"attn_bits", opts.attn_bits},
        {"lm_head_bits", opts.lm_head_bits},
        {"encoder_dtype", opts.encoder_dtype},
        {"encoder_bits", opts.encoder_bits},
        {"fuse_projections", opts.fuse_projections},
        {"pre_add_norm_gain", opts.pre_add_norm_gain},
        {"gpu_clock_hold", opts.gpu_clock_hold},
        {"async_eval_pipeline", opts.async_eval_pipeline},
        {"talker_backend", talker_cfg.backend},
        {"load_ms", load_ms},
        {"sys_prefill_ms", sys_prefill_ms},
        {"active_frames", active_frames},
        {"mean_ms", Mean(total_ms)},
        {"p50_ms", Percentile(total_ms, 0.50)},
        {"p90_ms", Percentile(total_ms, 0.90)},
        {"p95_ms", Percentile(total_ms, 0.95)},
        {"p99_ms", Percentile(total_ms, 0.99)},
        {"max_ms", Percentile(total_ms, 1.00)},
        {"miss_80ms", miss_80ms},
        {"miss_pct", miss_pct},
        {"stage_mean_ms",
         {{"vad", Mean(vad_ms)},
          {"mel", Mean(mel_ms)},
          {"enc", Mean(enc_ms)},
          {"fuse", Mean(fuse_ms)},
          {"bb", Mean(bb_ms)},
          {"yld", Mean(yld_ms)},
          {"burst", Mean(burst_ms)}}},
        {"peak_mem_gib",
         static_cast<double>(peak_mem) / (1024.0 * 1024.0 * 1024.0)},
        {"active_mem_gib",
         static_cast<double>(active_mem) / (1024.0 * 1024.0 * 1024.0)},
        {"replies", replies},
        {"yield_count", yield_count},
        {"talker_ttfa_ms", first_audio_after_reply_ms},
        {"talker_pcm_bytes", collected_pcm.size()},
    };
    nlohmann::json tcs = nlohmann::json::array();
    for (const auto &tc : all_tool_calls) {
      tcs.push_back({{"name", tc.name}, {"arguments", tc.arguments}});
    }
    j["tool_calls"] = tcs;
    std::ofstream out(dump_json);
    out << j.dump(2) << "\n";
  }
  return 0;
}
