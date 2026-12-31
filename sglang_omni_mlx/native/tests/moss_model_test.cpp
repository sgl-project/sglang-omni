// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <stdexcept>
#include <string>

#include "moss/moss_model.h"
#include "moss/moss_transcriber.h"

namespace {

namespace mx = mlx::core;

void Require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  } else {
  }
}

void RequireEqual(const mx::array &actual, const mx::array &expected,
                  const std::string &message) {
  Require(mx::all(mx::array_equal(actual, expected)).item<bool>(), message);
}

} // namespace

int main() {
  namespace mx = mlx::core;
  const std::string decoder = "model.language_model";
  const std::string embedding = decoder + ".embed_tokens.weight";
  const std::string projection = decoder + ".output_projection";
  const std::string projection_weight = projection + ".weight";
  const auto embedding_values = mx::ones({2, 64}, mx::float32);
  const auto projection_values = mx::add(embedding_values, embedding_values);
  const auto quantized = mx::quantize(projection_values, 64, 8);
  mx::async_eval(quantized);

  omni_common::WeightMap original;
  original.emplace(embedding, embedding_values);
  auto loaded = moss::LoadedWeights(original);
  Require(loaded.at(projection_weight).dtype() == mx::float32,
          "the tied projection keeps the embedding dtype without a preexisting "
          "projection");
  RequireEqual(loaded.at(projection_weight), embedding_values,
               "the tied projection keeps the embedding values");

  omni_common::WeightMap prequantized;
  prequantized.emplace(embedding, embedding_values);
  prequantized.emplace(projection_weight, quantized[0]);
  prequantized.emplace(projection + ".scales", quantized[1]);
  prequantized.emplace(projection + ".biases", quantized[2]);
  loaded = moss::LoadedWeights(prequantized);
  const nlohmann::json config = {
      {"quantization", {{"group_size", 64}, {"bits", 8}}}};
  auto checkpoint = omni_common::QuantizedCheckpoint(
      loaded, config, 64, [](const std::string &) { return 0; });
  const auto input = mx::ones({1, 64}, mx::float32);
  RequireEqual(checkpoint.Linear(input, projection),
               mx::matmul(input, mx::transpose(projection_values)),
               "the prequantized projection produces the source linear output");
  Require(loaded.at(projection_weight).dtype() == mx::uint32,
          "a prequantized output projection must not be replaced by the tied "
          "embedding");
  RequireEqual(loaded.at(projection_weight), quantized[0],
               "the prequantized projection's values must be preserved");
  RequireEqual(loaded.at(projection + ".scales"), quantized[1],
               "the prequantized projection's scales must be preserved");
  RequireEqual(loaded.at(projection + ".biases"), quantized[2],
               "the prequantized projection's biases must be preserved");

  // 5 s of audio: every frame up to a multiple of 40, then one in 8, each in
  // the middle of the frames it stands for.
  const moss::KeptFrames kept = moss::ThinSilence(250, 1500);
  Require(kept.positions.size() == 433 && kept.log_counts.size() == 433,
          "a 5 s window keeps 280 frames and 153 of the other 1220");
  Require(kept.positions[279] == 279 && kept.log_counts[279] == 0.0f,
          "the audio and the start of its silence are kept whole");
  Require(kept.positions[280] == 284 && kept.positions[281] == 292,
          "the later silence keeps one frame in 8");
  double represented_frame_count = 0.0;
  for (const float log_count : kept.log_counts) {
    represented_frame_count += std::exp(log_count);
  }
  Require(std::abs(represented_frame_count - 1500.0) < 0.01,
          "the kept frames stand for the whole window");
  Require(moss::ThinSilence(268, 1500).positions.size() == 433 &&
              moss::ThinSilence(269, 1500).positions.size() == 468,
          "audio of nearly the same length keeps as many frames");
  Require(moss::ThinSilence(1490, 1500).positions.size() == 1500,
          "a window without later silence keeps every frame");

  Require(moss::OffsetTimestampTags("[0.50][S01]see [1] and [2,25]", 60.0) ==
              "[60.50][S01]see [1] and [62.25]",
          "a chunk's offset moves its timestamps, not a bare reference");

  {
    const std::string plain_instruction =
        "Transcribe the audio as plain text without timestamps or speaker "
        "labels.";
    const std::string unprimed =
        moss::RenderMossPrompt(plain_instruction, false);
    const std::string primed = moss::RenderMossPrompt(plain_instruction, true);
    Require(unprimed.ends_with("<|im_start|>assistant\n"),
            "unprimed MOSS prompt must end at the assistant turn");
    Require(primed == unprimed + "[S01]",
            "prime_plain_text must append [S01] to the assistant turn");
    const std::string raw_template =
        "<|im_start|>user\n<|audio_pad|><|im_end|>\n<|im_start|>assistant\n";
    Require(moss::RenderMossPrompt(raw_template, true) == raw_template,
            "a raw template carrying <|audio_pad|> is left unchanged");
    const std::string default_unprimed =
        moss::RenderMossPrompt(std::nullopt, false);
    Require(default_unprimed.find("Start each segment") != std::string::npos &&
                default_unprimed.ends_with("<|im_start|>assistant\n"),
            "empty prompt falls back to MOSS's default diarization prompt");
  }

  Require(moss::SplitPlainTextGuessPieces("I am here,[S01] said he.") ==
              std::vector<std::string>{" I am here,", "[S", "01] said he."},
          "ASCII starts gain a leading space and [S01] splits cleanly");
  Require(moss::SplitPlainTextGuessPieces("这里。 [S02]You?") ==
              std::vector<std::string>{"这里。 ", "[S", "02]You?"},
          "CJK starts keep no leading space and [S02] splits cleanly");
  Require(moss::SplitPlainTextGuessPieces("see [Speaker]") ==
              std::vector<std::string>{" see [S", "peaker]"},
          "non-digit [S text is not split as a speaker tag");
  Require(moss::SplitPlainTextGuessPieces("[S01]Hello") ==
              std::vector<std::string>{"[S", "01]Hello"},
          "text starting with a bracket gains no leading space");

  // PlainSpeakerTagProposer tracks tags finished mid-block and across blocks.
  {
    constexpr int kOpen = 100;
    constexpr int kClose = 101;
    constexpr int kSpace = 102;
    constexpr int kComma = 103;
    constexpr int kWord = 200;
    moss::PlainSpeakerTagTokens tokens;
    tokens.open_id = kOpen;
    tokens.zero_digit_id = 10;
    tokens.default_digit_id = 11;
    tokens.alternate_digit_id = 12;
    tokens.close_id = kClose;
    tokens.space_anchor_id = kSpace;
    tokens.comma_anchor_ids = {kComma};
    tokens.digit_ids = {10, 11, 12, 13};

    moss::PlainSpeakerTagProposer proposer(tokens);
    // Default speaker [S01]: comma prepends [S01], bare space switches to
    // [S02].
    const std::vector<int> initial_comma_ids = {kWord, kComma};
    const auto comma_initial = proposer.NextProposal(kComma, initial_comma_ids);
    Require(comma_initial.action ==
                    omni_common::DraftProposalAction::kPrepend &&
                comma_initial.token_ids ==
                    std::vector<int>({kOpen, 10, 11, kClose}),
            "comma anchor prepends current speaker [S01]");
    const std::vector<int> initial_space_ids = {kWord, kComma, kSpace};
    const auto space_initial = proposer.NextProposal(kSpace, initial_space_ids);
    Require(space_initial.action ==
                    omni_common::DraftProposalAction::kReplace &&
                space_initial.token_ids ==
                    std::vector<int>({kOpen, 10, 12, kClose}),
            "bare space switches from default [S01] to [S02]");

    // Tag [S02] completes mid-block with trailing tokens in the same round.
    const std::vector<int> mid_block = {kWord, kComma, kSpace, kOpen, 10,
                                        12,    kClose, kWord,  kComma};
    const auto comma_after_mid = proposer.NextProposal(kComma, mid_block);
    Require(proposer.last_speaker_digit_id() == 12 &&
                comma_after_mid.action ==
                    omni_common::DraftProposalAction::kPrepend &&
                comma_after_mid.token_ids ==
                    std::vector<int>({kOpen, 10, 12, kClose}),
            "mid-block [S02] completion updates speaker state for comma");

    // Tag [S03] splits across two rounds: [S, 0 in round A, then 3, ] in B.
    std::vector<int> cross_block = mid_block;
    cross_block.push_back(kOpen);
    cross_block.push_back(10);
    const auto mid_split = proposer.NextProposal(10, cross_block);
    Require(mid_split.action == omni_common::DraftProposalAction::kDraft &&
                proposer.last_speaker_digit_id() == 12,
            "incomplete tag keeps prior speaker");
    cross_block.push_back(13);
    cross_block.push_back(kClose);
    cross_block.push_back(kWord);
    cross_block.push_back(kSpace);
    const auto space_after_cross = proposer.NextProposal(kSpace, cross_block);
    Require(proposer.last_speaker_digit_id() == 13 &&
                space_after_cross.action ==
                    omni_common::DraftProposalAction::kReplace &&
                space_after_cross.token_ids ==
                    std::vector<int>({kOpen, 10, 13, kClose}),
            "cross-block [S03] completion updates speaker state");

    // Non-digit between 0 and ] must not overwrite tracked speaker state.
    cross_block.insert(cross_block.end(), {kOpen, 10, kWord, kClose, kComma});
    const auto after_non_digit = proposer.NextProposal(kComma, cross_block);
    Require(proposer.last_speaker_digit_id() == 13 &&
                after_non_digit.token_ids ==
                    std::vector<int>({kOpen, 10, 13, kClose}),
            "non-digit tag payload is ignored");
  }
  return 0;
}
