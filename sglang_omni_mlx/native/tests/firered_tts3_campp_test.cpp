// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_campp.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/campplus.h"
#include "common/layers.h"
#include "draft_test_utils.h"
#include "mlx/mlx.h"

namespace {

namespace mx = mlx::core;
using firered_tts3::LoadPyTorchZipStateDict;
using firered_tts3::MapPyTorchCamPlusWeights;
using omni_test::RandomMatrix;
using omni_test::Require;

void AppendLe16(std::string &out, uint16_t v) {
  out.push_back(static_cast<char>(v & 0xff));
  out.push_back(static_cast<char>((v >> 8) & 0xff));
}

void AppendLe32(std::string &out, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  }
}

std::string
MakeStoredZip(const std::vector<std::pair<std::string, std::string>> &files,
              uint16_t compression = 0) {
  std::string out;
  std::string cd;
  for (const auto &[name, payload] : files) {
    const uint32_t local_offset = static_cast<uint32_t>(out.size());
    out.append("PK\x03\x04", 4);
    AppendLe16(out, 20);
    AppendLe16(out, 0);
    AppendLe16(out, compression);
    AppendLe16(out, 0);
    AppendLe16(out, 0);
    AppendLe32(out, 0);
    AppendLe32(out, static_cast<uint32_t>(payload.size()));
    AppendLe32(out, static_cast<uint32_t>(payload.size()));
    AppendLe16(out, static_cast<uint16_t>(name.size()));
    AppendLe16(out, 0);
    out.append(name);
    out.append(payload);

    cd.append("PK\x01\x02", 4);
    AppendLe16(cd, 20);
    AppendLe16(cd, 20);
    AppendLe16(cd, 0);
    AppendLe16(cd, compression);
    AppendLe16(cd, 0);
    AppendLe16(cd, 0);
    AppendLe32(cd, 0);
    AppendLe32(cd, static_cast<uint32_t>(payload.size()));
    AppendLe32(cd, static_cast<uint32_t>(payload.size()));
    AppendLe16(cd, static_cast<uint16_t>(name.size()));
    AppendLe16(cd, 0);
    AppendLe16(cd, 0);
    AppendLe16(cd, 0);
    AppendLe16(cd, 0);
    AppendLe32(cd, 0);
    AppendLe32(cd, local_offset);
    cd.append(name);
  }
  const uint32_t cd_offset = static_cast<uint32_t>(out.size());
  out.append(cd);
  out.append("PK\x05\x06", 4);
  AppendLe16(out, 0);
  AppendLe16(out, 0);
  AppendLe16(out, static_cast<uint16_t>(files.size()));
  AppendLe16(out, static_cast<uint16_t>(files.size()));
  AppendLe32(out, static_cast<uint32_t>(cd.size()));
  AppendLe32(out, cd_offset);
  AppendLe16(out, 0);
  return out;
}

void AppendPickleStr(std::string &pkl, std::string_view s) {
  pkl.push_back('X');
  AppendLe32(pkl, static_cast<uint32_t>(s.size()));
  pkl.append(s);
}

void AppendPickleInt(std::string &pkl, int64_t v) {
  if (v >= 0 && v < 256) {
    pkl.push_back('K');
    pkl.push_back(static_cast<char>(v));
  } else if (v >= 0 && v < 65536) {
    pkl.push_back('M');
    AppendLe16(pkl, static_cast<uint16_t>(v));
  } else {
    pkl.push_back('J');
    AppendLe32(pkl, static_cast<uint32_t>(static_cast<int32_t>(v)));
  }
}

void AppendPickleGlobal(std::string &pkl, std::string_view module,
                        std::string_view name) {
  pkl.push_back('c');
  pkl.append(module);
  pkl.push_back('\n');
  pkl.append(name);
  pkl.push_back('\n');
}

struct TensorEntry {
  std::string name;
  std::string storage_type;
  std::vector<int> shape;
  std::string raw_bytes;
  int64_t numel = 0;
};

std::string MakePyTorchZip(const std::vector<TensorEntry> &tensors) {
  std::string pkl;
  pkl.push_back(static_cast<char>(0x80));
  pkl.push_back(2);
  AppendPickleGlobal(pkl, "collections", "OrderedDict");
  pkl.push_back(')');
  pkl.push_back('R');
  pkl.push_back('q');
  pkl.push_back(0);
  pkl.push_back('(');

  std::vector<std::pair<std::string, std::string>> files;
  for (size_t idx = 0; idx < tensors.size(); ++idx) {
    const TensorEntry &t = tensors[idx];
    const std::string key = std::to_string(idx);
    files.emplace_back("archive/data/" + key, t.raw_bytes);

    AppendPickleStr(pkl, t.name);
    AppendPickleGlobal(pkl, "torch._utils", "_rebuild_tensor_v2");
    pkl.push_back('(');
    // Persistent storage id tuple
    pkl.push_back('(');
    AppendPickleStr(pkl, "storage");
    AppendPickleGlobal(pkl, "torch", t.storage_type);
    AppendPickleStr(pkl, key);
    AppendPickleStr(pkl, "cpu");
    AppendPickleInt(pkl, t.numel);
    pkl.push_back('t');
    pkl.push_back('Q');
    // offset = 0
    AppendPickleInt(pkl, 0);
    // shape tuple
    pkl.push_back('(');
    for (int d : t.shape) {
      AppendPickleInt(pkl, d);
    }
    pkl.push_back('t');
    // row-major strides
    std::vector<int64_t> strides(t.shape.size(), 1);
    for (int ax = static_cast<int>(t.shape.size()) - 2; ax >= 0; --ax) {
      strides[static_cast<size_t>(ax)] =
          strides[static_cast<size_t>(ax + 1)] * t.shape[ax + 1];
    }
    pkl.push_back('(');
    for (int64_t st : strides) {
      AppendPickleInt(pkl, st);
    }
    pkl.push_back('t');
    // requires_grad = False, backward_hooks = OrderedDict()
    pkl.push_back(static_cast<char>(0x89));
    AppendPickleGlobal(pkl, "collections", "OrderedDict");
    pkl.push_back(')');
    pkl.push_back('R');
    pkl.push_back('t');
    pkl.push_back('R');
  }
  pkl.push_back('u');
  pkl.push_back('.');
  files.insert(files.begin(), {"archive/data.pkl", std::move(pkl)});
  return MakeStoredZip(files);
}

template <typename Fn>
void RequireThrowsRuntime(Fn &&fn, std::string_view label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  Require(threw, std::string(label) + ": expected std::runtime_error");
}

void TestPyTorchZipRoundTripAndSecurity() {
  const std::vector<float> f32_vals = {1.5f,  -2.25f, 3.0f,
                                       4.75f, 5.125f, -6.5f};
  std::string f32_bytes(f32_vals.size() * sizeof(float), '\0');
  std::memcpy(f32_bytes.data(), f32_vals.data(), f32_bytes.size());

  const std::vector<double> f64_vals = {0.25, -0.5};
  std::string f64_bytes(f64_vals.size() * sizeof(double), '\0');
  std::memcpy(f64_bytes.data(), f64_vals.data(), f64_bytes.size());

  const int64_t tracked = 42;
  std::string i64_bytes(sizeof(int64_t), '\0');
  std::memcpy(i64_bytes.data(), &tracked, sizeof(int64_t));

  const std::string archive = MakePyTorchZip({
      {"weight", "FloatStorage", {2, 3}, f32_bytes, 6},
      {"bias", "DoubleStorage", {2}, f64_bytes, 2},
      {"num_batches_tracked", "LongStorage", {}, i64_bytes, 1},
  });
  const omni_common::WeightMap loaded = LoadPyTorchZipStateDict(archive);
  Require(loaded.size() == 3, "expected 3 tensors in PyTorch ZIP state_dict");
  const mx::array w = loaded.at("weight");
  mx::eval(w);
  Require(w.shape() == mx::Shape({2, 3}) && w.dtype() == mx::float32,
          "weight shape/dtype mismatch");
  const float *w_data = w.data<float>();
  for (size_t i = 0; i < f32_vals.size(); ++i) {
    Require(std::fabs(w_data[i] - f32_vals[i]) < 1e-6f,
            "float32 tensor value mismatch");
  }
  const mx::array b = loaded.at("bias");
  mx::eval(b);
  Require(b.shape() == mx::Shape({2}) && b.dtype() == mx::float32,
          "float64 storage should load as float32");
  Require(std::fabs(b.data<float>()[0] - 0.25f) < 1e-6f &&
              std::fabs(b.data<float>()[1] + 0.5f) < 1e-6f,
          "double tensor value mismatch");
  const mx::array t = loaded.at("num_batches_tracked");
  mx::eval(t);
  Require(t.dtype() == mx::int64 && t.item<int64_t>() == 42,
          "int64 scalar tensor mismatch");

  // Disallowed pickle global (e.g. os.system) must be rejected immediately.
  std::string malicious_pkl;
  malicious_pkl.push_back(static_cast<char>(0x80));
  malicious_pkl.push_back(2);
  AppendPickleGlobal(malicious_pkl, "os", "system");
  AppendPickleStr(malicious_pkl, "echo pwn");
  malicious_pkl.push_back(static_cast<char>(0x85));
  malicious_pkl.push_back('R');
  malicious_pkl.push_back('.');
  const std::string malicious_zip =
      MakeStoredZip({{"archive/data.pkl", malicious_pkl}});
  RequireThrowsRuntime([&] { (void)LoadPyTorchZipStateDict(malicious_zip); },
                       "disallowed pickle global os.system");

  // Compressed ZIP entries and malformed archives must throw.
  const std::string compressed_zip =
      MakeStoredZip({{"archive/data.pkl", "abc"}}, /*compression=*/8);
  RequireThrowsRuntime([&] { (void)LoadPyTorchZipStateDict(compressed_zip); },
                       "compressed ZIP entry");
  RequireThrowsRuntime([&] { (void)LoadPyTorchZipStateDict("not a zip"); },
                       "non-ZIP bytes");
}

void Test512DimCamPlusMappingAndEmbed() {
  std::mt19937 rng(701);
  omni_common::WeightMap stored;
  auto kaiming = [&](const mx::Shape &shape, int fan_in) {
    const float bound = std::sqrt(6.0f / static_cast<float>(fan_in));
    return RandomMatrix(rng, shape, bound);
  };
  auto add_bn = [&](const std::string &p, int c, bool affine) {
    stored.emplace(p + ".running_mean", RandomMatrix(rng, {c}, 0.02f));
    stored.emplace(p + ".running_var",
                   mx::add(mx::abs(RandomMatrix(rng, {c}, 0.1f)),
                           mx::array(0.95f, mx::float32)));
    if (affine) {
      stored.emplace(p + ".weight", mx::add(mx::ones({c}, mx::float32),
                                            RandomMatrix(rng, {c}, 0.05f)));
      stored.emplace(p + ".bias", RandomMatrix(rng, {c}, 0.02f));
    } else {
    }
  };

  stored.emplace("head.conv1.weight", kaiming({32, 1, 3, 3}, 9));
  add_bn("head.bn1", 32, true);
  for (const std::string &layer : {"head.layer1", "head.layer2"}) {
    stored.emplace(layer + ".0.conv1.weight", kaiming({32, 32, 3, 3}, 32 * 9));
    add_bn(layer + ".0.bn1", 32, true);
    stored.emplace(layer + ".0.conv2.weight", kaiming({32, 32, 3, 3}, 32 * 9));
    add_bn(layer + ".0.bn2", 32, true);
    stored.emplace(layer + ".0.shortcut.0.weight", kaiming({32, 32, 1, 1}, 32));
    add_bn(layer + ".0.shortcut.1", 32, true);
    stored.emplace(layer + ".1.conv1.weight", kaiming({32, 32, 3, 3}, 32 * 9));
    add_bn(layer + ".1.bn1", 32, true);
    stored.emplace(layer + ".1.conv2.weight", kaiming({32, 32, 3, 3}, 32 * 9));
    add_bn(layer + ".1.bn2", 32, true);
  }
  stored.emplace("head.conv2.weight", kaiming({32, 32, 3, 3}, 32 * 9));
  add_bn("head.bn2", 32, true);

  stored.emplace("xvector.tdnn.linear.weight", kaiming({128, 320, 5}, 320 * 5));
  add_bn("xvector.tdnn.nonlinear.batchnorm", 128, true);

  int ch = 128;
  for (int b = 0; b < 3; ++b) {
    for (int l = 0; l < omni_common::kCamPlusBlockLayerCounts[b]; ++l) {
      const std::string p = "xvector.block" + std::to_string(b + 1) + ".tdnnd" +
                            std::to_string(l + 1);
      add_bn(p + ".nonlinear1.batchnorm", ch, true);
      stored.emplace(p + ".linear1.weight", kaiming({128, ch, 1}, ch));
      add_bn(p + ".nonlinear2.batchnorm", 128, true);
      stored.emplace(p + ".cam_layer.linear_local.weight",
                     kaiming({32, 128, 3}, 128 * 3));
      stored.emplace(p + ".cam_layer.linear1.weight",
                     kaiming({64, 128, 1}, 128));
      stored.emplace(p + ".cam_layer.linear1.bias",
                     RandomMatrix(rng, {64}, 0.02f));
      stored.emplace(p + ".cam_layer.linear2.weight", kaiming({32, 64, 1}, 64));
      stored.emplace(p + ".cam_layer.linear2.bias",
                     RandomMatrix(rng, {32}, 0.02f));
      ch += 32;
    }
    const std::string t = "xvector.transit" + std::to_string(b + 1);
    add_bn(t + ".nonlinear.batchnorm", ch, true);
    stored.emplace(t + ".linear.weight", kaiming({ch / 2, ch, 1}, ch));
    ch /= 2;
  }
  add_bn("xvector.out_nonlinear.batchnorm", ch, true);
  stored.emplace("xvector.dense.linear.weight",
                 kaiming({512, ch * 2, 1}, ch * 2));
  add_bn("xvector.dense.nonlinear.batchnorm", 512, false);

  const omni_common::WeightMap mapped = MapPyTorchCamPlusWeights(stored);
  Require(mapped.at("head.conv1.weight").shape() == mx::Shape({32, 3, 3, 1}),
          "Conv2d must transpose to MLX [out, h, w, in]");
  Require(mapped.at("dense.linear.weight").shape() ==
              mx::Shape({512, 1, ch * 2}),
          "512-dim dense projection must transpose to MLX [512, 1, in]");
  Require(mapped.count("dense.nonlinear.0.weight") == 0,
          "non-affine final batchnorm must not fabricate affine weights");

  const omni_common::CamPlusEncoder encoder(mapped);
  // Use non-stationary signals so temporal mean subtraction (CMN) preserves
  // distinct spectral-temporal structure between audio_a and audio_b.
  std::vector<float> audio_a(16000);
  std::vector<float> audio_b(16000);
  for (size_t i = 0; i < audio_a.size(); ++i) {
    const float t = static_cast<float>(i) / 16000.0f;
    const float env_a = (t < 0.5f) ? 0.4f : 0.1f;
    const float freq_a = 200.0f + 400.0f * t;
    audio_a[i] = env_a * std::sin(2.0f * static_cast<float>(M_PI) * freq_a * t);

    const float env_b = (t < 0.5f) ? 0.1f : 0.45f;
    const float freq_b = 1800.0f - 1100.0f * t;
    audio_b[i] =
        env_b * std::sin(2.0f * static_cast<float>(M_PI) * freq_b * t) +
        0.15f * std::sin(2.0f * static_cast<float>(M_PI) * 3200.0f * t * t);
  }
  const mx::array emb_a1 = encoder.Embed(audio_a);
  const mx::array emb_a2 = encoder.Embed(audio_a);
  const mx::array emb_b = encoder.Embed(audio_b);
  mx::eval({emb_a1, emb_a2, emb_b});
  Require(emb_a1.shape() == mx::Shape({1, 512}) &&
              emb_a1.dtype() == mx::float32,
          "CAM++ must output float32 [1, 512]");
  Require(mx::all(mx::isfinite(emb_a1)).item<bool>(),
          "CAM++ embedding must be finite");
  const float repeat_diff =
      mx::max(mx::abs(mx::subtract(emb_a1, emb_a2))).item<float>();
  const float cross_diff =
      mx::max(mx::abs(mx::subtract(emb_a1, emb_b))).item<float>();
  Require(repeat_diff < 1e-6f, "CAM++ embedding must be deterministic");
  Require(cross_diff > 1e-3f,
          "distinct audio signals must produce distinct embeddings");
}

} // namespace

int main() {
  try {
    TestPyTorchZipRoundTripAndSecurity();
    Test512DimCamPlusMappingAndEmbed();
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "PASS: firered_tts3_campp_test\n";
  return 0;
}
