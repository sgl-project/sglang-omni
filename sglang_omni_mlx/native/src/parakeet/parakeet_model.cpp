// SPDX-License-Identifier: Apache-2.0
#include "parakeet/parakeet_model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "common/fastconformer.h"
#include "common/generation.h"

namespace parakeet {

namespace mx = mlx::core;

namespace {

constexpr float kLayerNormEps = 1e-5f;
constexpr float kBatchNormEps = 1e-5f;
constexpr float kFeatureStdGuard = 1e-5f;
constexpr int kSubsamplingStride = 2;
constexpr int kSubsamplingPadding = 1;
// Encoder frames joined with one prediction per read-back.
constexpr int kDecisionWindowFrames = 16;

// Note (Dayuxiaoshui): NeMo exports Infinity and NaN, which JSON lacks; the
// Swift port reads them as null.
nlohmann::json ReadConfig(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot read " + path.string());
  } else {
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  return nlohmann::json::parse(
      std::regex_replace(contents.str(), std::regex("-?Infinity|NaN"), "null"));
}

omni_common::WeightMap
BFloat16Weights(const std::filesystem::path &model_directory) {
  omni_common::WeightMap weights =
      omni_common::LoadSafetensors(model_directory);
  omni_common::FoldBatchNorms(weights, "batch_norm", kBatchNormEps);
  // Note (XXXXRT666): each cast is evaluated on its own, so a float32 tensor
  // is freed before the next loads and the two copies never all coexist.
  for (auto &[name, weight] : weights) {
    if (mx::issubdtype(weight.dtype(), mx::floating)) {
      weight = mx::astype(weight, mx::bfloat16);
      mx::eval(weight);
    } else {
    }
  }
  return weights;
}

} // namespace

ParakeetModel::ParakeetModel(const std::filesystem::path &model_directory)
    : ParakeetModel(ReadConfig(model_directory / "config.json"),
                    model_directory) {}

ParakeetModel::ParakeetModel(const nlohmann::json &config,
                             const std::filesystem::path &model_directory)
    : features_(front_end_),
      checkpoint_(BFloat16Weights(model_directory), config) {
  const nlohmann::json &preprocessor = config.at("preprocessor");
  const nlohmann::json &encoder = config.at("encoder");
  const nlohmann::json &decoding = config.at("decoding");
  config_.feature_count = preprocessor.at("features").get<int>();
  config_.model_width = encoder.at("d_model").get<int>();
  config_.head_count = encoder.at("n_heads").get<int>();
  config_.layer_count = encoder.at("n_layers").get<int>();
  config_.subsampling_factor = encoder.at("subsampling_factor").get<int>();
  config_.prediction_layer_count =
      config.at("decoder").at("prednet").at("pred_rnn_layers").get<int>();
  config_.vocabulary =
      config.at("joint").at("vocabulary").get<std::vector<std::string>>();
  config_.durations = decoding.at("durations").get<std::vector<int>>();
  const nlohmann::json max_symbols =
      decoding.value("greedy", nlohmann::json::object())
          .value("max_symbols", nlohmann::json());
  config_.max_symbols_per_frame =
      max_symbols.is_number_integer() ? max_symbols.get<int>() : 0;
  // Note (Dayuxiaoshui): the Swift port takes Int(seconds * rate) in float.
  const int sample_rate = preprocessor.at("sample_rate").get<int>();
  front_end_.feature_size = config_.feature_count;
  front_end_.sampling_rate = sample_rate;
  front_end_.fft_size = preprocessor.at("n_fft").get<int>();
  front_end_.window_length =
      static_cast<int>(preprocessor.at("window_size").get<float>() *
                       static_cast<float>(sample_rate));
  front_end_.hop_length =
      static_cast<int>(preprocessor.at("window_stride").get<float>() *
                       static_cast<float>(sample_rate));
  front_end_.preemphasis = preprocessor.value("preemph", 0.97f);
  features_ = omni_common::NemoFeatureExtractor(front_end_);
  prediction_width_ =
      checkpoint_.Weight("decoder.prediction.dec_rnn.lstm.0.Wh").shape(1);
  compiled_predict_ = mx::compile([this](const std::vector<mx::array> &inputs) {
    return PredictGraph(inputs);
  });
  // Note (Dayuxiaoshui): the graph below is the published TDT checkpoint's:
  // per-feature normalized Hann features, 8x dw-striding subsampling,
  // unscaled relative-position attention, batch-normed convolutions and a
  // ReLU joint.
  if (decoding.at("model_type").get<std::string>() != "tdt" ||
      preprocessor.at("normalize").get<std::string>() != "per_feature" ||
      preprocessor.at("window").get<std::string>() != "hann" ||
      preprocessor.value("pad_to", 0) != 0 ||
      encoder.at("subsampling").get<std::string>() != "dw_striding" ||
      config_.subsampling_factor != 8 ||
      encoder.at("causal_downsampling").get<bool>() ||
      encoder.at("self_attention_model").get<std::string>() != "rel_pos" ||
      encoder.at("xscaling").get<bool>() ||
      encoder.at("conv_norm_type").get<std::string>() != "batch_norm" ||
      config.at("joint").at("jointnet").at("activation").get<std::string>() !=
          "relu" ||
      config_.head_count < 1 || config_.model_width % 2 != 0 ||
      config_.model_width % config_.head_count != 0 ||
      config_.durations.empty()) {
    throw std::runtime_error(
        "only the per-feature, dw-striding, rel_pos Parakeet TDT checkpoint "
        "is supported");
  } else {
  }
  // Note (Jiaxin Deng): a blank with duration 0 leaves the decoder state
  // unchanged, so greedy TDT decoding ends only with a symbol limit.
  if (config_.max_symbols_per_frame < 1) {
    throw std::runtime_error(
        "decoding.greedy.max_symbols must be a positive integer");
  } else if (std::any_of(config_.durations.begin(), config_.durations.end(),
                         [](int duration) { return duration < 0; })) {
    throw std::runtime_error("decoding.durations must be nonnegative");
  } else if (checkpoint_.Weight("joint.joint_net.2.bias").shape(0) !=
             blank_id() + 1 + static_cast<int>(config_.durations.size())) {
    throw std::runtime_error("the joint's outputs must be the vocabulary, "
                             "the blank and one per decoding.durations entry");
  } else if (checkpoint_.Weight("decoder.prediction.embed.weight").shape(0) <=
             blank_id()) {
    throw std::runtime_error(
        "the prediction embedding must have a row for the blank");
  } else {
  }
}

double ParakeetModel::FrameSeconds(int frames) const {
  return static_cast<double>(frames * config_.subsampling_factor *
                             front_end_.hop_length) /
         front_end_.sampling_rate;
}

mx::array ParakeetModel::Features(const std::vector<float> &samples) const {
  // Note (Dayuxiaoshui): a contiguous [frames, features] copy, so the
  // reductions over frames run the kernels, and the order, they run in Swift.
  const mx::array mel =
      mx::contiguous(mx::transpose(mx::squeeze(features_(samples), 0)));
  const int frame_count = mel.shape(0);
  const mx::array mean = mx::mean(mel, 0, true);
  const mx::array centered = mx::subtract(mel, mean);
  const mx::array variance =
      mx::divide(mx::sum(mx::square(centered), 0, true),
                 mx::array(static_cast<float>(std::max(frame_count - 1, 1))));
  const mx::array normalized = mx::divide(
      centered, mx::add(mx::sqrt(variance), mx::array(kFeatureStdGuard)));
  return mx::expand_dims(normalized, 0);
}

mx::array ParakeetModel::Conv2d(const mx::array &x, const std::string &prefix,
                                int groups) const {
  const int kernel = checkpoint_.Weight(prefix + ".weight").shape(1);
  const int stride = kernel == 1 ? 1 : kSubsamplingStride;
  const int padding = kernel == 1 ? 0 : kSubsamplingPadding;
  return mx::add(mx::conv2d(x, checkpoint_.Weight(prefix + ".weight"),
                            {stride, stride}, {padding, padding}, {1, 1},
                            groups),
                 checkpoint_.Weight(prefix + ".bias"));
}

mx::array ParakeetModel::Encode(const mx::array &features) const {
  const std::string pre_encode = "encoder.pre_encode";
  mx::array x = mx::expand_dims(mx::astype(features, mx::bfloat16), 3);
  x = omni_common::Relu(Conv2d(x, pre_encode + ".conv.0", 1));
  const int channels = x.shape(3);
  for (const auto &[depthwise, pointwise] :
       {std::pair{".conv.2", ".conv.3"}, std::pair{".conv.5", ".conv.6"}}) {
    x = omni_common::Relu(Conv2d(Conv2d(x, pre_encode + depthwise, channels),
                                 pre_encode + pointwise, 1));
  }
  const int time = x.shape(1);
  const int frequency_bins = x.shape(2);
  x = checkpoint_.Linear(mx::reshape(mx::transpose(x, {0, 1, 3, 2}),
                                     {1, time, channels * frequency_bins}),
                         pre_encode + ".out");

  const mx::array positions = mx::astype(
      omni_common::RelativePositionTable(time, config_.model_width), x.dtype());

  const mx::array half(0.5f, x.dtype());
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    const std::string prefix = "encoder.layers." + std::to_string(layer);
    const auto norm = [&](const mx::array &input, const std::string &name) {
      return checkpoint_.LayerNorm(input, prefix + "." + name, kLayerNormEps);
    };
    x = mx::add(
        x, mx::multiply(half, omni_common::ConformerFeedForward(
                                  checkpoint_, norm(x, "norm_feed_forward1"),
                                  prefix + ".feed_forward1")));
    const mx::array attention_input = norm(x, "norm_self_att");
    x = mx::add(x, omni_common::RelativePositionAttention(
                       checkpoint_, attention_input, attention_input, positions,
                       prefix + ".self_attn", config_.head_count));
    x = mx::add(x, omni_common::ConformerConvolution(
                       checkpoint_, norm(x, "norm_conv"), prefix + ".conv"));
    x = mx::add(
        x, mx::multiply(half, omni_common::ConformerFeedForward(
                                  checkpoint_, norm(x, "norm_feed_forward2"),
                                  prefix + ".feed_forward2")));
    x = norm(x, "norm_out");
  }
  return x;
}

std::pair<mx::array, mx::array> ParakeetModel::InitialState(int rows) const {
  const mx::array zeros = mx::zeros(
      {config_.prediction_layer_count, rows, prediction_width_}, mx::bfloat16);
  return {zeros, zeros};
}

std::vector<mx::array>
ParakeetModel::PredictGraph(const std::vector<mx::array> &inputs) const {
  const mx::array &token = inputs[0];
  const mx::array &hidden = inputs[1];
  const mx::array &cell = inputs[2];
  const std::string prediction = "decoder.prediction";
  const mx::array embedded = checkpoint_.Embed(token, prediction + ".embed");
  mx::array output = mx::where(
      mx::expand_dims(mx::equal(token, mx::array(blank_id(), mx::int32)), 2),
      mx::zeros_like(embedded), embedded);
  std::vector<mx::array> hidden_states;
  std::vector<mx::array> cell_states;
  for (int layer = 0; layer < config_.prediction_layer_count; ++layer) {
    const std::string lstm =
        prediction + ".dec_rnn.lstm." + std::to_string(layer);
    const int rows = hidden.shape(1);
    const auto layer_state = [&](const mx::array &state) {
      return mx::squeeze(
          mx::slice(state, {layer, 0, 0}, {layer + 1, rows, prediction_width_}),
          0);
    };
    const mx::array gates =
        mx::addmm(checkpoint_.Weight(lstm + ".bias"), output,
                  mx::transpose(checkpoint_.Weight(lstm + ".Wx")));
    const omni_common::LstmCell next = omni_common::LstmStep(
        mx::reshape(gates, {rows, gates.shape(2)}),
        omni_common::LstmCell{layer_state(hidden), layer_state(cell)},
        checkpoint_.Weight(lstm + ".Wh"));
    hidden_states.push_back(next.hidden);
    cell_states.push_back(next.cell);
    output = mx::expand_dims(next.hidden, 1);
  }
  return {checkpoint_.Linear(output, "joint.pred"), mx::stack(hidden_states, 0),
          mx::stack(cell_states, 0)};
}

mx::array ParakeetModel::ProjectFrames(const mx::array &encoded) const {
  return checkpoint_.Linear(encoded, "joint.enc");
}

Prediction ParakeetModel::Predict(const mx::array &tokens,
                                  const mx::array &hidden,
                                  const mx::array &cell) const {
  const std::vector<mx::array> outputs =
      compiled_predict_({tokens, hidden, cell});
  return {outputs[0], outputs[1], outputs[2]};
}

mx::array ParakeetModel::Decisions(const mx::array &projected_frames,
                                   const Prediction &prediction) const {
  const mx::array logits = checkpoint_.Linear(
      omni_common::Relu(mx::add(projected_frames, prediction.projection)),
      "joint.joint_net.2");
  const int class_count = blank_id() + 1;
  const int rows = logits.shape(0);
  const int frame_count = logits.shape(1);
  return mx::astype(
      mx::stack({mx::argmax(mx::slice(logits, {0, 0, 0},
                                      {rows, frame_count, class_count}),
                            -1),
                 mx::argmax(mx::slice(logits, {0, 0, class_count},
                                      {rows, frame_count, logits.shape(2)}),
                            -1)}),
      mx::int32);
}

std::vector<std::vector<omni_common::TransducerToken>>
ParakeetModel::DecodeChunks(const std::vector<std::vector<float>> &chunks,
                            const std::atomic<bool> &cancel) const {
  if (cancel.load()) {
    throw omni_common::GenerationCancelled();
  } else {
  }
  const int rows = static_cast<int>(chunks.size());
  std::vector<mx::array> projected;
  std::vector<int> frame_counts;
  // Note (XXXXRT666): one chunk's encoder is queued while the one before it
  // finishes, so a cancel waits for at most one more chunk.
  for (const std::vector<float> &samples : chunks) {
    projected.push_back(ProjectFrames(Encode(Features(samples))));
    mx::async_eval(projected.back());
    frame_counts.push_back(projected.back().shape(1));
    if (projected.size() > 1) {
      mx::eval(projected[projected.size() - 2]);
    } else {
    }
    if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
  }
  // Note (XXXXRT666): every row is padded by a window past the longest, so
  // each row's window is a gather at its own frame.
  const int padded_frames =
      *std::max_element(frame_counts.begin(), frame_counts.end()) +
      kDecisionWindowFrames;
  for (int row = 0; row < rows; ++row) {
    projected[row] =
        mx::pad(projected[row],
                {{0, 0}, {0, padded_frames - frame_counts[row]}, {0, 0}});
  }
  const mx::array frames =
      rows == 1 ? projected.front() : mx::concatenate(projected, 0);
  const int joint_width = frames.shape(2);
  const mx::array window_offsets =
      mx::reshape(mx::arange(kDecisionWindowFrames, mx::int32),
                  {1, kDecisionWindowFrames, 1});
  const int blank = blank_id();
  const auto [initial_hidden, initial_cell] = InitialState(rows);
  Prediction prediction = Predict(mx::full({rows, 1}, blank, mx::int32),
                                  initial_hidden, initial_cell);
  std::vector<int> row_frames(rows, 0);
  std::vector<int> new_symbols(rows, 0);
  std::vector<int> emitted(rows, blank);
  std::vector<std::vector<omni_common::TransducerToken>> tokens(rows);
  std::vector<int32_t> window_starts(rows, 0);
  std::vector<int32_t> predicted(rows, 0);
  // Note (XXXXRT666): the chunks are decoded in lockstep: each round joins
  // every row's next window of frames with its prediction in one read-back,
  // after re-predicting the rows that emitted a token, so a recording takes
  // about one chunk's read-backs rather than all of theirs.
  while (true) {
    bool pending = false;
    bool active = false;
    for (int row = 0; row < rows; ++row) {
      const bool running = row_frames[row] < frame_counts[row];
      active = active || running;
      predicted[row] = running && emitted[row] != blank;
      pending = pending || predicted[row];
      window_starts[row] = std::min(row_frames[row], frame_counts[row] - 1);
    }
    if (!active) {
      break;
    } else if (cancel.load()) {
      throw omni_common::GenerationCancelled();
    } else {
    }
    if (pending) {
      const mx::array next = mx::array(emitted.data(), {rows, 1}, mx::int32);
      const Prediction updated =
          Predict(next, prediction.hidden, prediction.cell);
      const mx::array selected =
          mx::astype(mx::array(predicted.data(), {rows}, mx::int32), mx::bool_);
      prediction = {mx::where(mx::reshape(selected, {rows, 1, 1}),
                              updated.projection, prediction.projection),
                    mx::where(mx::reshape(selected, {1, rows, 1}),
                              updated.hidden, prediction.hidden),
                    mx::where(mx::reshape(selected, {1, rows, 1}), updated.cell,
                              prediction.cell)};
    } else {
    }
    std::fill(emitted.begin(), emitted.end(), blank);
    const mx::array frame_index =
        mx::add(mx::reshape(mx::array(window_starts.data(), {rows}, mx::int32),
                            {rows, 1, 1}),
                window_offsets);
    const mx::array window_decisions = Decisions(
        mx::take_along_axis(
            frames,
            mx::broadcast_to(frame_index,
                             {rows, kDecisionWindowFrames, joint_width}),
            1),
        prediction);
    mx::eval(window_decisions);
    const int32_t *decisions = window_decisions.data<int32_t>();
    for (int row = 0; row < rows; ++row) {
      const int window_start = window_starts[row];
      const int window_end =
          std::min(frame_counts[row], window_start + kDecisionWindowFrames);
      int &frame = row_frames[row];
      while (frame >= window_start && frame < window_end) {
        const int offset = row * kDecisionWindowFrames + frame - window_start;
        const int token = decisions[offset];
        const int duration_index =
            decisions[rows * kDecisionWindowFrames + offset];
        // Note (Dayuxiaoshui): NemoDecodingLogic.tdtStep; an unknown duration
        // class advances one frame.
        const int jump =
            duration_index >= 0 &&
                    duration_index < static_cast<int>(config_.durations.size())
                ? config_.durations[duration_index]
                : 1;
        const int symbol_frame = frame;
        frame += jump;
        if (jump != 0) {
          new_symbols[row] = 0;
        } else if (++new_symbols[row] >= config_.max_symbols_per_frame) {
          frame += 1;
          new_symbols[row] = 0;
        } else {
        }
        if (token != blank) {
          emitted[row] = token;
          if (token >= 0 && token < blank) {
            tokens[row].push_back({token, symbol_frame, jump});
          } else {
          }
          break;
        } else {
        }
      }
    }
  }
  return tokens;
}

} // namespace parakeet
