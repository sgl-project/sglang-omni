// SPDX-License-Identifier: Apache-2.0
#include "recognizer.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "nlohmann/json.hpp"

namespace executorch_asr {

namespace {

using Clock = std::chrono::steady_clock;
using executorch::extension::TensorPtr;

constexpr size_t kLeastSamples = kSampleRate / 10;
// The prefill takes 1500 audio rows, and Qwen3-ASR has 13 for each second.
constexpr int kMostSeconds = 115;
// Speech in the test corpus has at most 8 tokens for each second.
constexpr size_t kMostTokensPerSecond = 12;
constexpr size_t kLeastCopies = 3;
constexpr size_t kLeastRepeatedTokens = 24;
constexpr int kMaxProposedTokens = 32;
constexpr int kGuessSearchTokens = 16;
constexpr int kPrefillStepRows = 32;
constexpr int kShortEncoderStepFrames = 40;
constexpr int kMossWindowSamples = 30 * kSampleRate;
constexpr int kMossSamplesPerRow = 1280;
constexpr int kSilentStride = 8;
// 0.24 s of the silence after the audio are kept in full.
constexpr int kLeastSilentFrames = 12;
// note (XXXXRT): the programs refuse inputs that are not aligned.
constexpr size_t kAlignment = 64;

double MsBetween(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

int RoundUp(int value, int step) { return (value + step - 1) / step * step; }

size_t Aligned(size_t byte_count) {
  return (byte_count + kAlignment - 1) / kAlignment * kAlignment;
}

nlohmann::json ReadSettings(const std::filesystem::path &folder) {
  std::ifstream file(folder / "settings.json");
  if (!file) {
    throw std::runtime_error("cannot read " +
                             (folder / "settings.json").string());
  }
  return nlohmann::json::parse(file);
}

// The shortest of six calls; a CUDA graph is ready after the third.
double ShortestMs(const std::function<void()> &run) {
  double shortest = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 6; ++i) {
    WaitForDevice();
    const auto started = Clock::now();
    run();
    WaitForDevice();
    shortest = std::min(shortest, MsBetween(started, Clock::now()));
  }
  return shortest;
}

uint16_t Bfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template <typename Value>
DeviceMemory OnDevice(const std::vector<Value> &values) {
  DeviceMemory memory = AllocateOnDevice(values.size() * sizeof(Value));
  CopyToDevice(memory.get(), values.data(), values.size() * sizeof(Value));
  WaitForDevice();
  return memory;
}

// The number of tokens through the first of the copies at the end, or all of
// them if the end does not repeat. Copies can differ in their digits, because
// repeated sentences can have timestamps or count up.
size_t CountWithoutRepeats(std::vector<int64_t> tokens,
                           const std::vector<int64_t> &digits) {
  std::replace_if(
      tokens.begin(), tokens.end(),
      [&](int64_t token) {
        return std::find(digits.begin(), digits.end(), token) != digits.end();
      },
      digits.front());
  for (size_t unit = 1; kLeastCopies * unit <= tokens.size(); ++unit) {
    size_t start = tokens.size() - unit;
    while (start > 0 && tokens[start - 1] == tokens[start - 1 + unit]) {
      --start;
    }
    if (tokens.size() - start >=
        std::max(kLeastRepeatedTokens, kLeastCopies * unit)) {
      return start + unit;
    }
  }
  return tokens.size();
}

// The words after the language that Qwen3-ASR names first, with single spaces.
std::string TranscriptText(const std::string &output) {
  const std::string marker = "<asr_text>";
  const size_t marker_start = output.rfind(marker);
  std::istringstream words(marker_start == std::string::npos
                               ? output
                               : output.substr(marker_start + marker.size()));
  std::string text, word;
  while (words >> word) {
    text += (text.empty() ? "" : " ") + word;
  }
  return text;
}

} // namespace

int Guesses::Accept(std::span<const int64_t> proposed,
                    std::span<const int64_t> predicted) {
  int accepted = 0;
  while (accepted < static_cast<int>(proposed.size()) &&
         proposed[accepted] == predicted[accepted]) {
    ++accepted;
  }
  next_ += accepted;
  has_failed_ = accepted == 0;
  return accepted;
}

std::vector<int64_t> Guesses::Propose(const std::vector<int64_t> &tokens,
                                      int room) {
  // note (XXXXRT): after a proposal of which nothing held, the draft goes
  // first.
  if (has_failed_) {
    has_failed_ = false;
    return {};
  }
  const int count = static_cast<int>(tokens_.size());
  const int last = std::min(count - 1, next_ + kGuessSearchTokens);
  int nearest = -1;
  for (int i = std::max(1, next_ - kGuessSearchTokens);
       i < last && tokens.size() >= 2; ++i) {
    if (tokens_[i - 1] == tokens[tokens.size() - 2] &&
        tokens_[i] == tokens.back() &&
        (nearest < 0 || std::abs(i - next_) < std::abs(nearest - next_))) {
      nearest = i;
    }
  }
  if (nearest < 0) {
    return {};
  }
  next_ = nearest + 1;
  const int length =
      std::clamp(count - next_, 0, std::min(kMaxProposedTokens, room));
  return {tokens_.begin() + next_, tokens_.begin() + next_ + length};
}

Recognizer::Recognizer(const std::filesystem::path &folder,
                       bool uses_cuda_graph)
    : vocabulary_(folder / "tokenizer.json") {
  const nlohmann::json settings = ReadSettings(folder);
  is_moss_ = settings.at("model") == "moss-transcribe-diarize";
  cache_length_ = settings.at("cache_length");
  encoder_windows_ = settings.at("encoder_windows");
  hidden_size_ = settings.at("hidden_size");
  fixed_output_rows_ = settings.at("fixed_output_rows");
  short_rows_ = settings.value("short_rows", 0);
  mel_bins_ = is_moss_ ? 80 : 128;
  window_frames_ = is_moss_ ? 3000 : 800;
  window_rows_ = is_moss_ ? 375 : 104;
  std::vector<int> fixed_rows, fixed_frames;
  std::vector<std::string> graph_methods;
  if (uses_cuda_graph) {
    fixed_rows = settings.at("fixed_rows").get<std::vector<int>>();
    fixed_frames = settings.value("fixed_frames", std::vector<int>());
    graph_methods = {"round", "encode_one"};
    for (const int rows : fixed_rows) {
      graph_methods.push_back("prefill_" + std::to_string(rows));
    }
    for (const int frames : fixed_frames) {
      graph_methods.push_back("encode_short_" + std::to_string(frames));
    }
  }

  const int max_windows =
      kMostSeconds * kSampleRate / kHopSamples / window_frames_ + 1;
  log_mel_.emplace(mel_bins_,
                   is_moss_ ? window_frames_ : max_windows * window_frames_);
  const size_t mel_bytes = static_cast<size_t>(max_windows) * mel_bins_ *
                           window_frames_ * sizeof(uint16_t);
  host_mel_ = AllocatePinned(mel_bytes);
  mel_ = AllocateOnDevice(mel_bytes);
  row_counts_ = AllocateOnDevice(max_windows * kAlignment);
  // note (XXXXRT): the encoder writes whole windows, and a fixed length reads
  // its number of rows from wherever the audio of a prompt starts.
  const int audio_rows = (max_windows + encoder_windows_) * window_rows_ +
                         (fixed_rows.empty() ? 0 : fixed_rows.back());
  const size_t audio_bytes =
      static_cast<size_t>(audio_rows) * hidden_size_ * sizeof(uint16_t);
  audio_ = AllocateOnDevice(audio_bytes);
  CheckCuda(cudaMemsetAsync(audio_.get(), 0, audio_bytes, cudaStreamPerThread));
  std::vector<int64_t> numbers(cache_length_);
  std::iota(numbers.begin(), numbers.end(), 0);
  numbers_ = OnDevice(numbers);
  const size_t input_bytes = 4 * Aligned(cache_length_ * sizeof(int64_t));
  host_inputs_ = AllocatePinned(input_bytes);
  inputs_ = AllocateOnDevice(input_bytes);
  host_tokens_ = AllocatePinned(cache_length_ * sizeof(int64_t));

  ConfigureCudaBackend(graph_methods);
  encoder_.emplace(folder, "encoder");
  decoder_.emplace(folder, "decoder");
  encoder_->LoadMethod("encode");
  encoder_->LoadMethod("encode_one");
  decoder_->LoadMethod("prefill");
  decoder_->LoadMethod("round");
  ChoosePrefills(fixed_rows);
  if (short_rows_ > 0) {
    ChooseThinnedWindows(fixed_frames);
  }

  stop_tokens_ = vocabulary_.Ids({"<|im_end|>", "<|endoftext|>"});
  digit_tokens_ =
      vocabulary_.Ids({"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"});
  std::vector<std::string> prompt_start = {"<|im_start|>", "system", "\n"};
  std::vector<std::string> prompt_end = {"<|audio_end|>"};
  if (is_moss_) {
    prompt_start.insert(prompt_start.end(),
                        {"You", " are", " a", " helpful", " assistant", "."});
    prompt_end.insert(prompt_end.end(),
                      {"\n", "Trans", "cribe", " the", " audio", " as",
                       " plain", " text", " without", " timestamps", " or",
                       " speaker", " labels", "."});
  }
  prompt_start.insert(prompt_start.end(), {"<|im_end|>", "\n", "<|im_start|>",
                                           "user", "\n", "<|audio_start|>"});
  prompt_end.insert(prompt_end.end(),
                    {"<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"});
  prompt_start_ = vocabulary_.Ids(prompt_start);
  prompt_end_ = vocabulary_.Ids(prompt_end);
}

uint16_t *Recognizer::HostMel(int window) const {
  return static_cast<uint16_t *>(host_mel_.get()) +
         static_cast<size_t>(window) * mel_bins_ * window_frames_;
}

uint16_t *Recognizer::DeviceMel(int window) const {
  return static_cast<uint16_t *>(mel_.get()) +
         static_cast<size_t>(window) * mel_bins_ * window_frames_;
}

uint16_t *Recognizer::AudioRow(int row) const {
  return static_cast<uint16_t *>(audio_.get()) +
         static_cast<size_t>(row) * hidden_size_;
}

bool Recognizer::IsStop(int64_t token) const {
  return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
         stop_tokens_.end();
}

// Finds the numbers of rows for which this GPU runs a fixed length faster than
// the exact one.
void Recognizer::ChoosePrefills(const std::vector<int> &fixed_rows) {
  if (fixed_rows.empty()) {
    return;
  }
  const int longest = fixed_rows.back();
  const DeviceMemory token_ids = OnDevice(std::vector<int64_t>(longest, 0));
  const DeviceMemory audio_rows = OnDevice(std::vector<int64_t>(longest, -1));
  const auto shortest_ms = [&](const std::string &method, int rows,
                               int output_rows) {
    const std::vector<TensorPtr> inputs = {
        DeviceTensor(token_ids.get(), {1, rows}, ElementType::kInt64),
        DeviceTensor(AudioRow(0), {rows, hidden_size_}, ElementType::kBfloat16),
        DeviceTensor(audio_rows.get(), {rows}, ElementType::kInt64),
        DeviceTensor(numbers_.get(), {rows}, ElementType::kInt64),
        DeviceTensor(numbers_.get(), {output_rows}, ElementType::kInt64)};
    return ShortestMs([&] { decoder_->Run(method, inputs); });
  };
  std::map<int, double> exact_ms;
  // note (XXXXRT): twice, because an idle GPU needs some work before it runs at
  // full speed.
  for (int pass = 0; pass < 2; ++pass) {
    for (int rows = kPrefillStepRows; rows <= longest;
         rows += kPrefillStepRows) {
      exact_ms[rows] = shortest_ms("prefill", rows, 1);
    }
  }
  int shorter = 0;
  for (const int fixed : fixed_rows) {
    const std::string method = "prefill_" + std::to_string(fixed);
    decoder_->LoadMethod(method);
    const double fixed_ms = shortest_ms(method, fixed, fixed_output_rows_);
    for (int rows = shorter + kPrefillStepRows; rows <= fixed;
         rows += kPrefillStepRows) {
      if (fixed_ms < exact_ms.at(rows)) {
        fixed_prefills_[rows] = fixed;
      }
    }
    shorter = fixed;
  }
}

// Keeps the first dense_frames of 1500 frames and one of every eight after
// them.
Recognizer::ThinnedWindow
Recognizer::MakeThinnedWindow(int dense_frames, const std::string &method,
                              bool is_fixed) {
  constexpr int kEncoderFrames = 1500;
  // note (XXXXRT): silence differs from frame to frame only in its position, so
  // 40 frames of it are enough.
  const int computed_frames = dense_frames + 40;
  std::vector<int64_t> sources, positions;
  std::vector<uint16_t> log_counts;
  for (int start = 0; start < kEncoderFrames;) {
    const int end = start < dense_frames
                        ? start + 1
                        : std::min(start + kSilentStride, kEncoderFrames);
    positions.push_back((start + end) / 2);
    sources.push_back(std::min<int64_t>(positions.back(), computed_frames - 2));
    log_counts.push_back(Bfloat16(std::log(static_cast<float>(end - start))));
    start = end;
  }
  return {.method = method,
          .is_fixed = is_fixed,
          .dense_frames = dense_frames,
          .mel_frames = 2 * computed_frames,
          .kept_frames = static_cast<int>(sources.size()),
          .sources = OnDevice(sources),
          .positions = OnDevice(positions),
          .log_counts = OnDevice(log_counts)};
}

// Finds the fastest encoder on this GPU for every place where the silence of a
// window can start.
void Recognizer::ChooseThinnedWindows(const std::vector<int> &fixed_frames) {
  encoder_->LoadMethod("encode_short");
  const auto shortest_ms = [&](const ThinnedWindow &window) {
    return ShortestMs([&] {
      RunThinnedWindow(window, window.dense_frames - kLeastSilentFrames,
                       DeviceMel(0));
    });
  };
  std::map<int, double> fixed_ms;
  for (const int frames : fixed_frames) {
    const std::string method = "encode_short_" + std::to_string(frames);
    encoder_->LoadMethod(method);
    fixed_ms[frames] = shortest_ms(MakeThinnedWindow(frames, method, true));
  }
  for (int frames = kShortEncoderStepFrames;
       frames < 4 * short_rows_ + kLeastSilentFrames + kShortEncoderStepFrames;
       frames += kShortEncoderStepFrames) {
    ThinnedWindow window = MakeThinnedWindow(frames, "encode_short", false);
    const auto fixed = fixed_ms.lower_bound(frames);
    if (fixed != fixed_ms.end() && fixed->second < shortest_ms(window)) {
      window = MakeThinnedWindow(
          fixed->first, "encode_short_" + std::to_string(fixed->first), true);
    }
    thinned_windows_.emplace(frames, std::move(window));
  }
}

executorch::aten::Tensor
Recognizer::RunThinnedWindow(const ThinnedWindow &window, int audio_frames,
                             const void *mel) {
  return encoder_->Run(
      window.method,
      {DeviceTensor(mel, {1, mel_bins_, window.mel_frames},
                    ElementType::kBfloat16),
       DeviceTensor(window.sources.get(), {window.kept_frames},
                    ElementType::kInt64),
       DeviceTensor(window.positions.get(), {window.kept_frames},
                    ElementType::kInt64),
       DeviceTensor(window.log_counts.get(), {window.kept_frames},
                    ElementType::kBfloat16),
       DeviceTensor(numbers_.get(), {audio_frames}, ElementType::kInt64)});
}

// Encodes windows whose mel is in host_mel_ into their rows of audio_.
void Recognizer::EncodeWindows(int first_window, int end_window,
                               int last_row_count) {
  if (first_window == end_window) {
    return;
  }
  const size_t window_values = static_cast<size_t>(mel_bins_) * window_frames_;
  CopyToDevice(DeviceMel(first_window), HostMel(first_window),
               (end_window - first_window) * window_values * sizeof(uint16_t));
  for (int first = first_window; first < end_window;
       first += encoder_windows_) {
    const int count = std::min(encoder_windows_, end_window - first);
    std::vector<TensorPtr> inputs = {
        DeviceTensor(DeviceMel(first), {count, mel_bins_, window_frames_},
                     ElementType::kBfloat16)};
    if (!is_moss_) {
      std::vector<int64_t> row_counts(count, window_rows_);
      if (first + count == end_window) {
        row_counts.back() = last_row_count;
      }
      void *device_row_counts =
          static_cast<char *>(row_counts_.get()) + first * kAlignment;
      CopyToDevice(device_row_counts, row_counts.data(),
                   count * sizeof(int64_t));
      inputs.push_back(
          DeviceTensor(device_row_counts, {count}, ElementType::kInt64));
    }
    const auto rows =
        encoder_->Run(count == 1 ? "encode_one" : "encode", inputs);
    CopyOnDevice(AudioRow(first * window_rows_), rows.const_data_ptr(),
                 rows.nbytes());
  }
}

Recognizer::EncodedAudio
Recognizer::EncodeQwen(const std::vector<float> &samples, int held_windows) {
  const int unchanged_frames =
      log_mel_->Update(samples.data(), samples.size(), samples.size());
  const int frames = static_cast<int>(samples.size() / kHopSamples);
  const int whole = frames / window_frames_;
  const int last_frames = frames % window_frames_;
  const int windows = whole + (last_frames > 0);
  int held = 0;
  // note (XXXXRT): the loudest sound so far sets the scale of the mel, but
  // mostly only silence depends on it.
  std::vector<uint16_t> mel(static_cast<size_t>(mel_bins_) * window_frames_);
  while (held < std::min(whole, held_windows) &&
         (held + 1) * window_frames_ <= unchanged_frames) {
    if (log_mel_->peak() != held_peak_) {
      log_mel_->Write(held * window_frames_, window_frames_, mel.data());
      if (!std::equal(mel.begin(), mel.end(), HostMel(held))) {
        break;
      }
    }
    ++held;
  }
  for (int window = held; window < windows; ++window) {
    log_mel_->Write(window * window_frames_, window_frames_, HostMel(window));
  }
  const int last_rows = last_frames / 100 * 13 + (last_frames % 100 + 7) / 8;
  EncodeWindows(held, windows, last_frames > 0 ? last_rows : window_rows_);
  held_peak_ = log_mel_->peak();
  return {.row_count = whole * window_rows_ + last_rows,
          .held_row_count = held * window_rows_,
          .whole_windows = whole};
}

Recognizer::EncodedAudio
Recognizer::EncodeMoss(const std::vector<float> &samples, int held_windows) {
  const auto write_mel = [&](int window, size_t padded_count) {
    const size_t start = static_cast<size_t>(window) * kMossWindowSamples;
    log_mel_->Update(
        samples.data() + start,
        std::min<size_t>(kMossWindowSamples, samples.size() - start),
        padded_count);
    log_mel_->Write(0, static_cast<int>(padded_count / kHopSamples),
                    HostMel(window));
  };
  const int whole = static_cast<int>((samples.size() - 1) / kMossWindowSamples);
  const size_t same = CommonSampleCount(samples.data(), samples.size(),
                                        samples_.data(), samples_.size());
  const int held = std::min(
      {whole, held_windows, static_cast<int>(same / kMossWindowSamples)});
  for (int window = held; window < whole; ++window) {
    write_mel(window, kMossWindowSamples);
  }
  EncodeWindows(held, whole, window_rows_);

  const int last_samples =
      static_cast<int>(samples.size()) - whole * kMossWindowSamples;
  const int last_rows = std::max(2, RoundUp(last_samples, kMossSamplesPerRow) /
                                        kMossSamplesPerRow);
  if (last_rows > short_rows_) {
    write_mel(whole, kMossWindowSamples);
    EncodeWindows(whole, whole + 1, window_rows_);
  } else {
    int audio_frames = 4 * last_rows;
    const ThinnedWindow &window = thinned_windows_.at(
        RoundUp(audio_frames + kLeastSilentFrames, kShortEncoderStepFrames));
    if (window.is_fixed) {
      audio_frames = window.dense_frames - kLeastSilentFrames;
    }
    write_mel(whole, static_cast<size_t>(window.mel_frames) * kHopSamples);
    CopyToDevice(DeviceMel(whole), HostMel(whole),
                 static_cast<size_t>(mel_bins_) * window.mel_frames *
                     sizeof(uint16_t));
    const auto rows = RunThinnedWindow(window, audio_frames, DeviceMel(whole));
    CopyOnDevice(AudioRow(whole * window_rows_), rows.const_data_ptr(),
                 rows.nbytes());
  }
  return {.row_count = whole * window_rows_ + last_rows,
          .held_row_count = held * window_rows_,
          .whole_windows = whole};
}

Recognizer::Prompt Recognizer::MakePrompt(int audio_row_count) const {
  Prompt prompt{.token_ids = prompt_start_,
                .audio_rows = std::vector<int64_t>(prompt_start_.size(), -1)};
  const auto add_text = [&](const std::vector<int64_t> &token_ids) {
    prompt.token_ids.insert(prompt.token_ids.end(), token_ids.begin(),
                            token_ids.end());
    prompt.audio_rows.resize(prompt.token_ids.size(), -1);
  };
  const int seconds = static_cast<int>(audio_row_count / 12.5);
  for (int row = 0; row < audio_row_count; ++row) {
    prompt.token_ids.push_back(0);
    prompt.audio_rows.push_back(row);
    // note (XXXXRT): the model was trained with the elapsed seconds after every
    // 62 rows, about five seconds.
    const int marker = (row + 1) / 62;
    if (is_moss_ && (row + 1) % 62 == 0 && marker <= seconds / 5) {
      std::vector<std::string> digits;
      for (const char digit : std::to_string(marker * 5)) {
        digits.emplace_back(1, digit);
      }
      add_text(vocabulary_.Ids(digits));
    }
  }
  add_text(prompt_end_);
  return prompt;
}

std::vector<int64_t>
Recognizer::ReadTokens(const executorch::aten::Tensor &tokens) {
  CopyToHost(host_tokens_.get(), tokens.const_data_ptr(), tokens.nbytes());
  const auto *first = static_cast<const int64_t *>(host_tokens_.get());
  return {first, first + tokens.numel()};
}

std::vector<int64_t> Recognizer::Prefill(const std::vector<int64_t> &token_ids,
                                         const std::vector<int64_t> &audio_rows,
                                         int audio_row_count, int start,
                                         int output_count) {
  const int count = static_cast<int>(token_ids.size());
  const auto fixed = fixed_prefills_.find(RoundUp(count, kPrefillStepRows));
  const bool is_fixed = fixed != fixed_prefills_.end() &&
                        output_count <= fixed_output_rows_ &&
                        start + fixed->second <= cache_length_;
  // note (XXXXRT): the rows after the end are filler, which later calls
  // overwrite before anything reads it.
  const int rows = is_fixed ? fixed->second : count;
  const int output_rows = is_fixed ? fixed_output_rows_ : output_count;
  int first_audio = 0;
  if (is_fixed) {
    const auto first = std::find_if(audio_rows.begin(), audio_rows.end(),
                                    [](int64_t row) { return row >= 0; });
    first_audio = first == audio_rows.end() ? 0 : static_cast<int>(*first);
    audio_row_count = rows;
  }

  const size_t input_values = Aligned(rows * sizeof(int64_t)) / sizeof(int64_t);
  auto *host = static_cast<int64_t *>(host_inputs_.get());
  std::fill(std::copy(token_ids.begin(), token_ids.end(), host), host + rows,
            0);
  int64_t *host_rows = host + input_values;
  std::fill_n(host_rows, rows, -1);
  std::transform(
      audio_rows.begin(), audio_rows.end(), host_rows,
      [&](int64_t row) { return row < 0 ? row : row - first_audio; });
  int64_t *host_positions = host_rows + input_values;
  std::iota(host_positions, host_positions + rows, start);
  int64_t *host_outputs = host_positions + input_values;
  for (int i = 0; i < output_rows; ++i) {
    host_outputs[i] = std::min(count - output_count + i, rows - 1);
  }
  const auto *device = static_cast<const int64_t *>(inputs_.get());
  CopyToDevice(inputs_.get(), host,
               (3 * input_values + output_rows) * sizeof(int64_t));
  std::vector<int64_t> predicted = ReadTokens(decoder_->Run(
      is_fixed ? "prefill_" + std::to_string(rows) : "prefill",
      {DeviceTensor(device, {1, rows}, ElementType::kInt64),
       DeviceTensor(AudioRow(first_audio), {audio_row_count, hidden_size_},
                    ElementType::kBfloat16),
       DeviceTensor(device + input_values, {rows}, ElementType::kInt64),
       DeviceTensor(device + 2 * input_values, {rows}, ElementType::kInt64),
       DeviceTensor(device + 3 * input_values, {output_rows},
                    ElementType::kInt64)}));
  predicted.resize(output_count);
  return predicted;
}

std::vector<int64_t> Recognizer::Round(int64_t token, int position) {
  constexpr size_t kPositionOffset = kAlignment / sizeof(int64_t);
  auto *host = static_cast<int64_t *>(host_inputs_.get());
  host[0] = token;
  host[kPositionOffset] = position;
  CopyToDevice(inputs_.get(), host, 2 * kAlignment);
  const auto *device = static_cast<const int64_t *>(inputs_.get());
  return ReadTokens(decoder_->Run(
      "round",
      {DeviceTensor(device, {1}, ElementType::kInt64),
       DeviceTensor(device + kPositionOffset, {1}, ElementType::kInt64)}));
}

Transcription Recognizer::Transcribe(const std::vector<float> &samples,
                                     const std::atomic<bool> &should_stop) {
  if (samples.size() < kLeastSamples) {
    return {};
  } else if (samples.size() > kMostSeconds * kSampleRate) {
    throw std::invalid_argument("a recording can be at most " +
                                std::to_string(kMostSeconds) + " s long");
  }
  const auto started = Clock::now();
  if (CommonSampleCount(samples.data(), samples.size(), samples_.data(),
                        samples_.size()) < samples_.size()) {
    guess_.clear();
  }
  // note (XXXXRT): nothing is held until the caches have the new prompt, in
  // case a program fails.
  const int held_windows = std::exchange(held_windows_, 0);
  const EncodedAudio audio = is_moss_ ? EncodeMoss(samples, held_windows)
                                      : EncodeQwen(samples, held_windows);
  samples_ = samples;
  WaitForDevice();
  const auto encoded = Clock::now();

  const Prompt prompt = MakePrompt(audio.row_count);
  const int prompt_length = static_cast<int>(prompt.token_ids.size());
  // note (XXXXRT): a decoding round writes the last token and the eight that
  // the draft proposes.
  const int room = cache_length_ - prompt_length - 9;
  // note (XXXXRT): the caches still hold the prompt of the previous recording
  // up to its last row that is unchanged.
  const auto last_held =
      std::find(prompt.audio_rows.begin(), prompt.audio_rows.end(),
                audio.held_row_count - 1);
  const int start =
      audio.held_row_count > 0
          ? static_cast<int>(last_held - prompt.audio_rows.begin()) + 1
          : 0;
  guess_.resize(std::min<size_t>(guess_.size(), room));
  Guesses guesses(guess_);
  std::vector<int64_t> token_ids(prompt.token_ids.begin() + start,
                                 prompt.token_ids.end());
  token_ids.insert(token_ids.end(), guess_.begin(), guess_.end());
  std::vector<int64_t> audio_rows(prompt.audio_rows.begin() + start,
                                  prompt.audio_rows.end());
  audio_rows.resize(token_ids.size(), -1);
  std::vector<int64_t> tokens =
      Prefill(token_ids, audio_rows, audio.row_count, start,
              static_cast<int>(guess_.size()) + 1);
  tokens.resize(guesses.Accept(guess_, tokens) + 1);
  held_windows_ = audio.whole_windows;
  const auto prefilled = Clock::now();

  const int expected =
      std::max(256, static_cast<int>(samples.size() * 28.0 / kSampleRate) + 64);
  const size_t limit = std::min(expected, room);
  Transcription result;
  while (!IsStop(tokens.back()) && tokens.size() < limit) {
    if (should_stop.load()) {
      result.was_stopped = true;
      break;
    }
    const int position = prompt_length + static_cast<int>(tokens.size()) - 1;
    const std::vector<int64_t> proposed =
        guesses.Propose(tokens, cache_length_ - position - 1);
    std::vector<int64_t> predicted;
    int accepted = 0;
    if (proposed.empty()) {
      predicted = Round(tokens.back(), position);
      accepted = static_cast<int>(predicted.front());
      predicted.erase(predicted.begin());
    } else {
      std::vector<int64_t> round_ids = {tokens.back()};
      round_ids.insert(round_ids.end(), proposed.begin(), proposed.end());
      const auto count = static_cast<int>(round_ids.size());
      predicted = Prefill(round_ids, std::vector<int64_t>(count, -1),
                          audio.row_count, position, count);
      accepted = guesses.Accept(proposed, predicted);
    }
    ++result.round_count;
    for (int i = 0; i <= accepted && !IsStop(tokens.back()); ++i) {
      tokens.push_back(predicted[i]);
    }
    // note (XXXXRT): the models can repeat a sentence until the limit, mostly
    // on silence. A person who repeats one does not speak that fast.
    if (tokens.size() * kSampleRate > kMostTokensPerSecond * samples.size()) {
      const size_t count = CountWithoutRepeats(tokens, digit_tokens_);
      if (count < tokens.size()) {
        tokens.resize(count);
        break;
      }
    }
  }
  result.encode_ms = MsBetween(started, encoded);
  result.prefill_ms = MsBetween(encoded, prefilled);
  result.decode_ms = MsBetween(prefilled, Clock::now());
  result.token_count = static_cast<int>(tokens.size());
  if (IsStop(tokens.back())) {
    tokens.pop_back();
  }
  result.text = TranscriptText(vocabulary_.Text(tokens));
  // note (XXXXRT): a stopped transcription is followed by what the previous one
  // guessed.
  if (result.was_stopped && tokens.size() < guess_.size()) {
    tokens.insert(tokens.end(), guess_.begin() + tokens.size(), guess_.end());
  }
  guess_ = std::move(tokens);
  return result;
}

} // namespace executorch_asr
