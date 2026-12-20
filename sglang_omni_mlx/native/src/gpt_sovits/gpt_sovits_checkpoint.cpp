// SPDX-License-Identifier: Apache-2.0
#include "gpt_sovits/gpt_sovits_checkpoint.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>

namespace gpt_sovits {

namespace mx = mlx::core;

namespace {

constexpr const char *kArchitecture = "GPTSoVITSTextToSemanticModel";
constexpr const char *kComponentsKey = "gpt_sovits_components";
// The rate the flow model's reference mels are computed at.
constexpr int kFlowMatchingReferenceRate = 32000;

constexpr std::array<std::pair<const char *, SoVITSVersion>, 5> kVersions{{
    {"v2", SoVITSVersion::kV2},
    {"v2Pro", SoVITSVersion::kV2Pro},
    {"v2ProPlus", SoVITSVersion::kV2ProPlus},
    {"v5dev", SoVITSVersion::kV5Dev},
    {"v5turbo", SoVITSVersion::kV5Turbo},
}};

// The files each part is read from, by its component name.
const std::map<std::string, std::vector<std::string>> &PartFiles() {
  static const std::map<std::string, std::vector<std::string>> files{
      {"text_to_semantic", {"config.json", "model.safetensors"}},
      {"sovits", {"config.json", "model.safetensors"}},
      {"bert", {"config.json", "tokenizer.json", "model.safetensors"}},
      {"hubert", {"config.json", "model.safetensors"}},
      {"g2pw",
       {"config.json", "tokenizer.json", "model.safetensors",
        "POLYPHONIC_CHARS.txt", "MONOPHONIC_CHARS.txt",
        "bopomofo_to_pinyin_wo_tune_dict.json"}},
      {"frontend",
       {"chinese_pinyin_to_phones.json", "chinese_polyphonic_words.json",
        "english_cmudict.json", "english_names.json", "english_homographs.json",
        "english_part_of_speech_tagger.json", "english_word_unigrams.txt",
        "english_word_bigrams.txt", "english_phoneme_predictor.safetensors"}},
      {"speaker_verification", {"config.json", "model.safetensors"}},
      {"vocoder", {"config.json", "model.safetensors"}},
  };
  return files;
}

SoVITSVersion ReadVersion(const std::filesystem::path &sovits_directory) {
  const std::filesystem::path path = sovits_directory / "config.json";
  const std::string name =
      omni_common::ReadJson(path).at("version").get<std::string>();
  const auto found =
      std::find_if(kVersions.begin(), kVersions.end(),
                   [&](const auto &version) { return version.first == name; });
  if (found == kVersions.end()) {
    throw std::runtime_error(path.string() + " names an unknown version " +
                             name);
  } else {
    return found->second;
  }
}

// The parts version reads besides sovits, which an entry holds itself.
std::set<std::string> SharedParts(SoVITSVersion version) {
  std::set<std::string> parts{"text_to_semantic", "bert", "hubert", "g2pw",
                              "frontend"};
  if (UsesSpeakerEmbedding(version)) {
    parts.insert("speaker_verification");
  } else if (IsFlowMatching(version)) {
    parts.insert("vocoder");
  } else {
  }
  return parts;
}

// The commit a `hf download --local-dir` into directory recorded, if any.
std::optional<std::string>
DownloadedRevision(const std::filesystem::path &directory) {
  std::error_code error;
  for (const std::filesystem::directory_entry &record :
       std::filesystem::recursive_directory_iterator(
           directory / ".cache" / "huggingface" / "download", error)) {
    if (record.path().extension() == ".metadata") {
      std::ifstream stream(record.path());
      std::string commit;
      std::getline(stream, commit);
      return commit;
    } else {
    }
  }
  return std::nullopt;
}

// Where a component pinned as owner/name@revision is, for an entry at its
// absolute path.
std::filesystem::path FindComponent(const std::filesystem::path &entry,
                                    const std::string &component,
                                    const nlohmann::json &reference) {
  static const std::regex pattern(R"((\w[\w.-]*)/(\w[\w.-]*)@([0-9a-f]{40}))");
  std::smatch match;
  const std::string text =
      reference.is_string() ? reference.get<std::string>() : reference.dump();
  if (!std::regex_match(text, match, pattern)) {
    throw std::runtime_error("GPT-SoVITS component " + component +
                             " must name a repository and a full commit, "
                             "owner/name@revision, not " +
                             text);
  } else {
  }
  const std::string owner = match[1], name = match[2], revision = match[3];
  // Note (XXXXRT666): the path as written comes first, as links to the entry
  // and to its components may stand side by side where their targets do not.
  for (const std::filesystem::path &location :
       {entry, std::filesystem::canonical(entry)}) {
    const std::filesystem::path snapshots = location.parent_path();
    const std::filesystem::path repository = snapshots.parent_path();
    if (snapshots.filename() == "snapshots" &&
        repository.filename().string().starts_with("models--")) {
      const std::filesystem::path snapshot =
          repository.parent_path() / ("models--" + owner + "--" + name) /
          "snapshots" / revision;
      if (std::filesystem::is_directory(snapshot)) {
        return snapshot;
      } else {
      }
    } else {
    }
    const std::filesystem::path sibling = snapshots / name;
    if (std::filesystem::is_directory(sibling)) {
      // Note (XXXXRT666): a plain directory may hold another revision, which
      // still loads if its layout is the same.
      const std::optional<std::string> downloaded = DownloadedRevision(sibling);
      if (downloaded.has_value() && *downloaded != revision) {
        std::cerr << "GPT-SoVITS component " << component << " in "
                  << sibling.string() << " was downloaded at " << *downloaded
                  << ", not at the pinned " << revision << "\n";
      } else {
      }
      return sibling;
    } else {
    }
  }
  throw std::runtime_error("GPT-SoVITS component " + component +
                           " is missing: download " + owner + "/" + name +
                           " at revision " + revision);
}

} // namespace

const char *VersionName(SoVITSVersion version) {
  return std::find_if(
             kVersions.begin(), kVersions.end(),
             [&](const auto &known) { return known.second == version; })
      ->first;
}

bool IsFlowMatching(SoVITSVersion version) {
  return version == SoVITSVersion::kV5Dev || version == SoVITSVersion::kV5Turbo;
}

bool UsesSpeakerEmbedding(SoVITSVersion version) {
  return version == SoVITSVersion::kV2Pro ||
         version == SoVITSVersion::kV2ProPlus;
}

CheckpointPaths
ResolveCheckpoint(const std::filesystem::path &model_directory) {
  std::filesystem::path entry =
      std::filesystem::absolute(model_directory).lexically_normal();
  if (!entry.has_filename()) {
    entry = entry.parent_path();
  } else {
  }
  const std::filesystem::path config_path = entry / "config.json";
  const nlohmann::json config = omni_common::ReadJson(config_path);
  if (config.value("architectures", nlohmann::json()) !=
      nlohmann::json::array({kArchitecture})) {
    throw std::runtime_error(config_path.string() +
                             " is not a GPT-SoVITS model's");
  } else {
  }
  std::map<std::string, std::filesystem::path> directories{
      {"sovits", entry / "sovits"}};
  const SoVITSVersion version = ReadVersion(directories.at("sovits"));
  const std::set<std::string> parts = SharedParts(version);
  if (config.contains(kComponentsKey)) {
    const nlohmann::json &components = config.at(kComponentsKey);
    std::set<std::string> pinned;
    for (const auto &[component, reference] : components.items()) {
      pinned.insert(component);
    }
    if (!components.is_object() || pinned != parts) {
      std::string required;
      for (const std::string &part : parts) {
        required += " " + part;
      }
      throw std::runtime_error(std::string("GPT-SoVITS ") +
                               VersionName(version) +
                               " needs exactly these components:" + required);
    } else {
    }
    for (const auto &[component, reference] : components.items()) {
      directories.emplace(component,
                          FindComponent(entry, component, reference));
    }
  } else {
    for (const std::string &part : parts) {
      directories.emplace(part,
                          part == "text_to_semantic" ? entry : entry / part);
    }
  }
  for (const auto &[part, directory] : directories) {
    for (const std::string &file : PartFiles().at(part)) {
      if (!std::filesystem::is_regular_file(directory / file)) {
        throw std::runtime_error("GPT-SoVITS " + part + " is missing " +
                                 (directory / file).string());
      } else {
      }
    }
  }
  const auto optional_part = [&](const std::string &part) {
    const auto found = directories.find(part);
    return found == directories.end()
               ? std::nullopt
               : std::optional<std::filesystem::path>(found->second);
  };
  return {.text_to_semantic = directories.at("text_to_semantic"),
          .sovits = directories.at("sovits"),
          .bert = directories.at("bert"),
          .hubert = directories.at("hubert"),
          .g2pw = directories.at("g2pw"),
          .frontend = directories.at("frontend"),
          .speaker_verification = optional_part("speaker_verification"),
          .vocoder = optional_part("vocoder")};
}

int GeneratorConfig::SamplesPerFrame() const {
  int samples = 1;
  for (const int rate : upsample_rates) {
    samples *= rate;
  }
  return samples;
}

SoVITSConfig LoadSoVITSConfig(const CheckpointPaths &paths) {
  const std::filesystem::path sovits_path = paths.sovits / "config.json";
  const nlohmann::json sovits = omni_common::ReadJson(sovits_path);
  SoVITSConfig config;
  config.version = ReadVersion(paths.sovits);
  config.reference_sample_rate = sovits.at("sampling_rate").get<int>();
  config.filter_length = sovits.at("filter_length").get<int>();
  config.hop_length = sovits.at("hop_length").get<int>();
  config.win_length = sovits.at("win_length").get<int>();
  config.inter_channels = sovits.at("inter_channels").get<int>();
  config.hidden_channels = sovits.at("hidden_channels").get<int>();
  config.head_count = sovits.at("n_heads").get<int>();
  config.layer_count = sovits.at("n_layers").get<int>();
  if (IsFlowMatching(config.version) &&
      config.reference_sample_rate != kFlowMatchingReferenceRate) {
    throw std::runtime_error("SoVITS V5 takes reference audio at " +
                             std::to_string(kFlowMatchingReferenceRate) +
                             " Hz, not " +
                             std::to_string(config.reference_sample_rate));
  } else if (config.hop_length < 1 ||
             config.hop_length > config.filter_length ||
             config.win_length < 1 ||
             config.win_length > config.filter_length) {
    throw std::runtime_error(
        sovits_path.string() +
        " needs a hop_length and a win_length from 1 to its filter_length");
  } else {
  }
  const nlohmann::json generator =
      IsFlowMatching(config.version)
          ? omni_common::ReadJson(paths.vocoder.value() / "config.json")
          : sovits;
  config.output_sample_rate = generator.at("sampling_rate").get<int>();
  config.generator = {
      .resblock_kernel_sizes =
          generator.at("resblock_kernel_sizes").get<std::vector<int>>(),
      .resblock_dilation_sizes = generator.at("resblock_dilation_sizes")
                                     .get<std::vector<std::vector<int>>>(),
      .upsample_rates = generator.at("upsample_rates").get<std::vector<int>>(),
      .upsample_kernel_sizes =
          generator.at("upsample_kernel_sizes").get<std::vector<int>>()};
  return config;
}

omni_common::WeightMap
MlxConvolutionLayout(omni_common::WeightMap weights,
                     const std::vector<std::string> &transposed_prefixes) {
  for (auto &[name, weight] : weights) {
    if (name.ends_with(".weight") &&
        (weight.ndim() == 3 || weight.ndim() == 4)) {
      const bool transposed = std::any_of(
          transposed_prefixes.begin(), transposed_prefixes.end(),
          [&](const std::string &prefix) { return name.starts_with(prefix); });
      weight = mx::contiguous(transposed ? mx::moveaxis(weight, 0, -1)
                                         : mx::moveaxis(weight, 1, -1));
    } else {
    }
  }
  return weights;
}

} // namespace gpt_sovits
