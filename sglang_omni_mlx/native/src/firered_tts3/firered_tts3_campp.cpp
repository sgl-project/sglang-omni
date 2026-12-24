// SPDX-License-Identifier: Apache-2.0
#include "firered_tts3/firered_tts3_campp.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace firered_tts3 {

namespace mx = mlx::core;

namespace {

uint16_t ReadLe16(std::string_view data, size_t offset) {
  if (offset + 2 > data.size()) {
    throw std::runtime_error("unexpected end of PyTorch archive");
  } else {
  }
  return static_cast<uint16_t>(
      static_cast<uint8_t>(data[offset]) |
      (static_cast<uint16_t>(static_cast<uint8_t>(data[offset + 1])) << 8));
}

uint32_t ReadLe32(std::string_view data, size_t offset) {
  if (offset + 4 > data.size()) {
    throw std::runtime_error("unexpected end of PyTorch archive");
  } else {
  }
  return static_cast<uint32_t>(static_cast<uint8_t>(data[offset])) |
         (static_cast<uint32_t>(static_cast<uint8_t>(data[offset + 1])) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(data[offset + 2])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(data[offset + 3])) << 24);
}

int32_t ReadLeI32(std::string_view data, size_t offset) {
  const uint32_t bits = ReadLe32(data, offset);
  int32_t value = 0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::unordered_map<std::string, std::string_view>
ReadStoredZipEntries(std::string_view bytes) {
  constexpr size_t kMinEocdSize = 22;
  if (bytes.size() < kMinEocdSize) {
    throw std::runtime_error("PyTorch archive is too small to be a ZIP file");
  } else {
  }
  const size_t search_start =
      bytes.size() > 65557 ? bytes.size() - 65557 : size_t{0};
  size_t eocd = std::string_view::npos;
  for (size_t pos = bytes.size() - kMinEocdSize;; --pos) {
    if (bytes[pos] == 'P' && bytes[pos + 1] == 'K' && bytes[pos + 2] == 5 &&
        bytes[pos + 3] == 6) {
      eocd = pos;
      break;
    } else if (pos == search_start) {
      break;
    } else {
    }
  }
  if (eocd == std::string_view::npos) {
    throw std::runtime_error("PyTorch archive is missing ZIP EOCD record");
  } else {
  }
  const uint16_t entry_count = ReadLe16(bytes, eocd + 10);
  const uint32_t cd_size = ReadLe32(bytes, eocd + 12);
  const uint32_t cd_offset = ReadLe32(bytes, eocd + 16);
  if (static_cast<uint64_t>(cd_offset) + cd_size > bytes.size()) {
    throw std::runtime_error("PyTorch archive central directory out of bounds");
  } else {
  }

  std::unordered_map<std::string, std::string_view> entries;
  entries.reserve(entry_count);
  size_t pos = cd_offset;
  const size_t cd_end = static_cast<size_t>(cd_offset) + cd_size;
  for (uint16_t idx = 0; idx < entry_count; ++idx) {
    if (pos + 46 > cd_end || bytes[pos] != 'P' || bytes[pos + 1] != 'K' ||
        bytes[pos + 2] != 1 || bytes[pos + 3] != 2) {
      throw std::runtime_error(
          "malformed ZIP central directory entry in PyTorch archive");
    } else {
    }
    const uint16_t compression = ReadLe16(bytes, pos + 10);
    const uint32_t compressed_size = ReadLe32(bytes, pos + 20);
    const uint32_t uncompressed_size = ReadLe32(bytes, pos + 24);
    const uint16_t name_len = ReadLe16(bytes, pos + 28);
    const uint16_t extra_len = ReadLe16(bytes, pos + 30);
    const uint16_t comment_len = ReadLe16(bytes, pos + 32);
    const uint32_t local_offset = ReadLe32(bytes, pos + 42);
    if (pos + 46 + name_len + extra_len + comment_len > cd_end) {
      throw std::runtime_error("truncated ZIP central directory entry");
    } else {
    }
    std::string name(bytes.substr(pos + 46, name_len));
    pos += 46 + name_len + extra_len + comment_len;

    if (compression != 0) {
      throw std::runtime_error(
          "compressed ZIP entry is unsupported in PyTorch archive: " + name);
    } else if (compressed_size != uncompressed_size) {
      throw std::runtime_error("inconsistent ZIP entry sizes for " + name);
    } else if (static_cast<uint64_t>(local_offset) + 30 > bytes.size()) {
      throw std::runtime_error("ZIP local header out of bounds for " + name);
    } else if (bytes[local_offset] != 'P' || bytes[local_offset + 1] != 'K' ||
               bytes[local_offset + 2] != 3 || bytes[local_offset + 3] != 4) {
      throw std::runtime_error("invalid ZIP local header signature for " +
                               name);
    } else {
    }
    const uint16_t local_name_len = ReadLe16(bytes, local_offset + 26);
    const uint16_t local_extra_len = ReadLe16(bytes, local_offset + 28);
    const uint64_t data_offset = static_cast<uint64_t>(local_offset) + 30 +
                                 local_name_len + local_extra_len;
    if (data_offset + uncompressed_size > bytes.size()) {
      throw std::runtime_error("ZIP entry payload out of bounds for " + name);
    } else {
    }
    entries.emplace(
        std::move(name),
        bytes.substr(static_cast<size_t>(data_offset), uncompressed_size));
  }
  return entries;
}

enum class StorageKind {
  kFloat32,
  kFloat16,
  kBFloat16,
  kFloat64,
  kInt64,
  kInt32,
};

size_t StorageElementBytes(StorageKind kind) {
  switch (kind) {
  case StorageKind::kFloat32:
  case StorageKind::kInt32:
    return 4;
  case StorageKind::kFloat16:
  case StorageKind::kBFloat16:
    return 2;
  case StorageKind::kFloat64:
  case StorageKind::kInt64:
    return 8;
  }
  return 4;
}

struct MarkTag {};
struct NoneTag {};

struct GlobalTag {
  std::string module;
  std::string name;
};

struct StorageRef {
  StorageKind kind;
  std::string key;
  int64_t numel = 0;
};

struct TensorValue {
  mx::array array;
};

struct PickleValue;
using TupleValue = std::vector<PickleValue>;
using DictValue = std::unordered_map<std::string, PickleValue>;

struct PickleValue {
  using Variant =
      std::variant<MarkTag, NoneTag, bool, int64_t, std::string, GlobalTag,
                   StorageRef, TensorValue, TupleValue, DictValue>;
  Variant value;
};

StorageKind ParseStorageGlobal(const GlobalTag &tag) {
  if (tag.module != "torch") {
    throw std::runtime_error(
        "unsupported pickle storage global: " + tag.module + "." + tag.name);
  } else if (tag.name == "FloatStorage") {
    return StorageKind::kFloat32;
  } else if (tag.name == "HalfStorage") {
    return StorageKind::kFloat16;
  } else if (tag.name == "BFloat16Storage") {
    return StorageKind::kBFloat16;
  } else if (tag.name == "DoubleStorage") {
    return StorageKind::kFloat64;
  } else if (tag.name == "LongStorage") {
    return StorageKind::kInt64;
  } else if (tag.name == "IntStorage") {
    return StorageKind::kInt32;
  } else {
    throw std::runtime_error("unsupported torch storage type: " + tag.name);
  }
}

mx::array DecodeStorageTensor(
    const StorageRef &storage, int64_t storage_offset, const mx::Shape &shape,
    const std::vector<int64_t> &strides,
    const std::unordered_map<std::string, std::string_view> &entries,
    const std::string &data_prefix) {
  const std::string entry_name = data_prefix + "data/" + storage.key;
  const auto found = entries.find(entry_name);
  if (found == entries.end()) {
    throw std::runtime_error("PyTorch archive is missing storage entry " +
                             entry_name);
  } else {
  }
  const std::string_view payload = found->second;
  const size_t elem_bytes = StorageElementBytes(storage.kind);
  size_t element_count = 1;
  for (int dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("negative tensor dimension in PyTorch archive");
    } else {
    }
    element_count *= static_cast<size_t>(dim);
  }

  // Verify row-major contiguous strides for non-scalar tensors.
  if (!shape.empty() && element_count > 1) {
    if (strides.size() != shape.size()) {
      throw std::runtime_error(
          "PyTorch tensor stride rank mismatch for storage " + storage.key);
    } else {
    }
    int64_t expected_stride = 1;
    for (int axis = static_cast<int>(shape.size()) - 1; axis >= 0; --axis) {
      if (shape[axis] > 1 &&
          strides[static_cast<size_t>(axis)] != expected_stride) {
        throw std::runtime_error(
            "non-contiguous tensor stride unsupported in PyTorch archive");
      } else {
      }
      expected_stride *= shape[axis];
    }
  } else {
  }

  if (storage.numel < 0 || storage_offset < 0 ||
      static_cast<uint64_t>(storage.numel) * elem_bytes > payload.size() ||
      (static_cast<uint64_t>(storage_offset) + element_count) * elem_bytes >
          payload.size()) {
    throw std::runtime_error("PyTorch tensor storage slice out of bounds for " +
                             entry_name);
  } else {
  }
  const char *src =
      payload.data() + static_cast<size_t>(storage_offset) * elem_bytes;

  switch (storage.kind) {
  case StorageKind::kFloat32: {
    std::vector<float> buf(element_count);
    if (element_count > 0) {
      std::memcpy(buf.data(), src, element_count * sizeof(float));
    } else {
    }
    return mx::array(buf.data(), shape, mx::float32);
  }
  case StorageKind::kFloat16: {
    std::vector<mx::float16_t> buf(element_count);
    if (element_count > 0) {
      std::memcpy(buf.data(), src, element_count * sizeof(mx::float16_t));
    } else {
    }
    return mx::array(buf.data(), shape, mx::float16);
  }
  case StorageKind::kBFloat16: {
    std::vector<mx::bfloat16_t> buf(element_count);
    if (element_count > 0) {
      std::memcpy(buf.data(), src, element_count * sizeof(mx::bfloat16_t));
    } else {
    }
    return mx::array(buf.data(), shape, mx::bfloat16);
  }
  case StorageKind::kFloat64: {
    std::vector<float> buf(element_count);
    for (size_t i = 0; i < element_count; ++i) {
      double value = 0.0;
      std::memcpy(&value, src + i * sizeof(double), sizeof(double));
      buf[i] = static_cast<float>(value);
    }
    return mx::array(buf.data(), shape, mx::float32);
  }
  case StorageKind::kInt64: {
    std::vector<int64_t> buf(element_count);
    if (element_count > 0) {
      std::memcpy(buf.data(), src, element_count * sizeof(int64_t));
    } else {
    }
    return mx::array(buf.data(), shape, mx::int64);
  }
  case StorageKind::kInt32: {
    std::vector<int32_t> buf(element_count);
    if (element_count > 0) {
      std::memcpy(buf.data(), src, element_count * sizeof(int32_t));
    } else {
    }
    return mx::array(buf.data(), shape, mx::int32);
  }
  }
  throw std::runtime_error("unhandled PyTorch storage kind");
}

class SafePickleReader {
public:
  SafePickleReader(
      std::string_view pkl,
      const std::unordered_map<std::string, std::string_view> &entries,
      std::string data_prefix)
      : pkl_(pkl), entries_(entries), data_prefix_(std::move(data_prefix)) {}

  DictValue Parse() {
    while (pos_ < pkl_.size()) {
      const uint8_t op = ReadByte();
      switch (op) {
      case 0x80: // PROTO
        (void)ReadByte();
        break;
      case 0x95: // FRAME (Protocol 4)
        Skip(8);
        break;
      case '}': // EMPTY_DICT
        stack_.push_back(PickleValue{DictValue{}});
        break;
      case ')': // EMPTY_TUPLE
      case ']': // EMPTY_LIST
        stack_.push_back(PickleValue{TupleValue{}});
        break;
      case '(': // MARK
        stack_.push_back(PickleValue{MarkTag{}});
        break;
      case 'N': // NONE
        stack_.push_back(PickleValue{NoneTag{}});
        break;
      case 0x88: // NEWTRUE
        stack_.push_back(PickleValue{true});
        break;
      case 0x89: // NEWFALSE
        stack_.push_back(PickleValue{false});
        break;
      case 'K': // BININT1
        stack_.push_back(PickleValue{static_cast<int64_t>(ReadByte())});
        break;
      case 'M': // BININT2
        stack_.push_back(PickleValue{static_cast<int64_t>(ReadU16())});
        break;
      case 'J': // BININT
        stack_.push_back(PickleValue{static_cast<int64_t>(ReadI32())});
        break;
      case 'X': { // BINUNICODE
        const uint32_t len = ReadU32();
        stack_.push_back(PickleValue{ReadString(len)});
        break;
      }
      case 0x8c: { // SHORT_BINUNICODE
        const uint8_t len = ReadByte();
        stack_.push_back(PickleValue{ReadString(len)});
        break;
      }
      case 'c': { // GLOBAL
        std::string module = ReadLine();
        std::string name = ReadLine();
        ValidateGlobal(module, name);
        stack_.push_back(
            PickleValue{GlobalTag{std::move(module), std::move(name)}});
        break;
      }
      case 0x93: { // STACK_GLOBAL
        std::string name = PopString();
        std::string module = PopString();
        ValidateGlobal(module, name);
        stack_.push_back(
            PickleValue{GlobalTag{std::move(module), std::move(name)}});
        break;
      }
      case 'q': { // BINPUT
        const uint32_t idx = ReadByte();
        StoreMemo(idx);
        break;
      }
      case 'r': { // LONG_BINPUT
        const uint32_t idx = ReadU32();
        StoreMemo(idx);
        break;
      }
      case 0x94: { // MEMOIZE
        const uint32_t idx = static_cast<uint32_t>(memo_.size());
        StoreMemo(idx);
        break;
      }
      case 'h': { // BINGET
        PushMemo(ReadByte());
        break;
      }
      case 'j': { // LONG_BINGET
        PushMemo(ReadU32());
        break;
      }
      case 't': { // TUPLE
        stack_.push_back(PickleValue{PopToMark()});
        break;
      }
      case 0x85: // TUPLE1
        MakeFixedTuple(1);
        break;
      case 0x86: // TUPLE2
        MakeFixedTuple(2);
        break;
      case 0x87: // TUPLE3
        MakeFixedTuple(3);
        break;
      case 'Q': { // BINPERSID
        const TupleValue pid = PopTuple();
        if (pid.size() != 5 ||
            !std::holds_alternative<std::string>(pid[0].value) ||
            std::get<std::string>(pid[0].value) != "storage" ||
            !std::holds_alternative<GlobalTag>(pid[1].value) ||
            !std::holds_alternative<std::string>(pid[2].value) ||
            !std::holds_alternative<int64_t>(pid[4].value)) {
          throw std::runtime_error(
              "unsupported persistent id in PyTorch pickle");
        } else {
        }
        const StorageKind kind =
            ParseStorageGlobal(std::get<GlobalTag>(pid[1].value));
        const std::string &key = std::get<std::string>(pid[2].value);
        const int64_t numel = std::get<int64_t>(pid[4].value);
        stack_.push_back(PickleValue{StorageRef{kind, key, numel}});
        break;
      }
      case 'R': { // REDUCE
        const TupleValue args = PopTuple();
        const GlobalTag callable = PopGlobal();
        stack_.push_back(Reduce(callable, args));
        break;
      }
      case 's': { // SETITEM
        PickleValue val = Pop();
        std::string key = PopString();
        InsertDictTop(std::move(key), std::move(val));
        break;
      }
      case 'u': { // SETITEMS
        TupleValue pairs = PopToMark();
        if (pairs.size() % 2 != 0) {
          throw std::runtime_error("odd key/value count in pickle SETITEMS");
        } else {
        }
        for (size_t i = 0; i < pairs.size(); i += 2) {
          if (!std::holds_alternative<std::string>(pairs[i].value)) {
            throw std::runtime_error("non-string key in PyTorch state_dict");
          } else {
          }
          InsertDictTop(std::move(std::get<std::string>(pairs[i].value)),
                        std::move(pairs[i + 1]));
        }
        break;
      }
      case '.': { // STOP
        if (stack_.empty() ||
            !std::holds_alternative<DictValue>(stack_.back().value)) {
          throw std::runtime_error(
              "PyTorch archive top-level object is not a state_dict");
        } else {
        }
        return std::move(std::get<DictValue>(stack_.back().value));
      }
      default:
        throw std::runtime_error("unsupported pickle opcode 0x" +
                                 std::to_string(static_cast<int>(op)));
      }
    }
    throw std::runtime_error("PyTorch pickle ended without STOP opcode");
  }

private:
  static void ValidateGlobal(const std::string &module,
                             const std::string &name) {
    const bool allowed =
        (module == "collections" && name == "OrderedDict") ||
        (module == "torch._utils" && name == "_rebuild_tensor_v2") ||
        (module == "torch" &&
         (name == "FloatStorage" || name == "HalfStorage" ||
          name == "BFloat16Storage" || name == "DoubleStorage" ||
          name == "LongStorage" || name == "IntStorage"));
    if (!allowed) {
      throw std::runtime_error("disallowed pickle global in PyTorch archive: " +
                               module + "." + name);
    } else {
    }
  }

  uint8_t ReadByte() {
    if (pos_ >= pkl_.size()) {
      throw std::runtime_error("unexpected end of PyTorch pickle");
    } else {
    }
    return static_cast<uint8_t>(pkl_[pos_++]);
  }

  uint16_t ReadU16() {
    const uint16_t v = ReadLe16(pkl_, pos_);
    pos_ += 2;
    return v;
  }

  uint32_t ReadU32() {
    const uint32_t v = ReadLe32(pkl_, pos_);
    pos_ += 4;
    return v;
  }

  int32_t ReadI32() {
    const int32_t v = ReadLeI32(pkl_, pos_);
    pos_ += 4;
    return v;
  }

  void Skip(size_t count) {
    if (pos_ + count > pkl_.size()) {
      throw std::runtime_error("unexpected end of PyTorch pickle");
    } else {
    }
    pos_ += count;
  }

  std::string ReadString(size_t len) {
    if (pos_ + len > pkl_.size()) {
      throw std::runtime_error("truncated string in PyTorch pickle");
    } else {
    }
    std::string out(pkl_.substr(pos_, len));
    pos_ += len;
    return out;
  }

  std::string ReadLine() {
    const size_t nl = pkl_.find('\n', pos_);
    if (nl == std::string_view::npos) {
      throw std::runtime_error("unterminated GLOBAL line in PyTorch pickle");
    } else {
    }
    std::string line(pkl_.substr(pos_, nl - pos_));
    pos_ = nl + 1;
    return line;
  }

  PickleValue Pop() {
    if (stack_.empty()) {
      throw std::runtime_error("pickle stack underflow");
    } else {
    }
    PickleValue top = std::move(stack_.back());
    stack_.pop_back();
    return top;
  }

  std::string PopString() {
    PickleValue top = Pop();
    if (!std::holds_alternative<std::string>(top.value)) {
      throw std::runtime_error("expected string on pickle stack");
    } else {
    }
    return std::move(std::get<std::string>(top.value));
  }

  TupleValue PopTuple() {
    PickleValue top = Pop();
    if (!std::holds_alternative<TupleValue>(top.value)) {
      throw std::runtime_error("expected tuple on pickle stack");
    } else {
    }
    return std::move(std::get<TupleValue>(top.value));
  }

  GlobalTag PopGlobal() {
    PickleValue top = Pop();
    if (!std::holds_alternative<GlobalTag>(top.value)) {
      throw std::runtime_error("expected global callable on pickle stack");
    } else {
    }
    return std::move(std::get<GlobalTag>(top.value));
  }

  TupleValue PopToMark() {
    size_t mark = stack_.size();
    while (mark > 0) {
      --mark;
      if (std::holds_alternative<MarkTag>(stack_[mark].value)) {
        TupleValue items;
        items.reserve(stack_.size() - mark - 1);
        for (size_t i = mark + 1; i < stack_.size(); ++i) {
          items.push_back(std::move(stack_[i]));
        }
        stack_.resize(mark);
        return items;
      } else {
      }
    }
    throw std::runtime_error("missing MARK on pickle stack");
  }

  void MakeFixedTuple(size_t count) {
    if (stack_.size() < count) {
      throw std::runtime_error("pickle stack underflow for fixed tuple");
    } else {
    }
    TupleValue tuple;
    tuple.reserve(count);
    const size_t start = stack_.size() - count;
    for (size_t i = start; i < stack_.size(); ++i) {
      tuple.push_back(std::move(stack_[i]));
    }
    stack_.resize(start);
    stack_.push_back(PickleValue{std::move(tuple)});
  }

  void StoreMemo(uint32_t idx) {
    if (stack_.empty()) {
      throw std::runtime_error("pickle stack underflow on BINPUT");
    } else {
    }
    memo_.insert_or_assign(idx, stack_.back());
  }

  void PushMemo(uint32_t idx) {
    const auto found = memo_.find(idx);
    if (found == memo_.end()) {
      throw std::runtime_error("unknown pickle memo index " +
                               std::to_string(idx));
    } else {
    }
    stack_.push_back(found->second);
  }

  void InsertDictTop(std::string key, PickleValue val) {
    if (stack_.empty() ||
        !std::holds_alternative<DictValue>(stack_.back().value)) {
      throw std::runtime_error("expected dict on pickle stack");
    } else {
    }
    std::get<DictValue>(stack_.back().value)
        .insert_or_assign(std::move(key), std::move(val));
  }

  PickleValue Reduce(const GlobalTag &callable, const TupleValue &args) {
    if (callable.module == "collections" && callable.name == "OrderedDict") {
      return PickleValue{DictValue{}};
    } else if (callable.module == "torch._utils" &&
               callable.name == "_rebuild_tensor_v2") {
      if (args.size() < 4 ||
          !std::holds_alternative<StorageRef>(args[0].value) ||
          !std::holds_alternative<int64_t>(args[1].value) ||
          !std::holds_alternative<TupleValue>(args[2].value) ||
          !std::holds_alternative<TupleValue>(args[3].value)) {
        throw std::runtime_error(
            "unexpected arguments to torch._utils._rebuild_tensor_v2");
      } else {
      }
      const StorageRef &storage = std::get<StorageRef>(args[0].value);
      const int64_t offset = std::get<int64_t>(args[1].value);
      mx::Shape shape;
      for (const PickleValue &dim : std::get<TupleValue>(args[2].value)) {
        if (!std::holds_alternative<int64_t>(dim.value)) {
          throw std::runtime_error("non-integer tensor shape dimension");
        } else {
        }
        shape.push_back(static_cast<int>(std::get<int64_t>(dim.value)));
      }
      std::vector<int64_t> strides;
      for (const PickleValue &stride : std::get<TupleValue>(args[3].value)) {
        if (!std::holds_alternative<int64_t>(stride.value)) {
          throw std::runtime_error("non-integer tensor stride");
        } else {
        }
        strides.push_back(std::get<int64_t>(stride.value));
      }
      mx::array arr = DecodeStorageTensor(storage, offset, shape, strides,
                                          entries_, data_prefix_);
      return PickleValue{TensorValue{std::move(arr)}};
    } else {
      throw std::runtime_error("unsupported pickle REDUCE target: " +
                               callable.module + "." + callable.name);
    }
  }

  std::string_view pkl_;
  const std::unordered_map<std::string, std::string_view> &entries_;
  std::string data_prefix_;
  size_t pos_ = 0;
  std::vector<PickleValue> stack_;
  std::unordered_map<uint32_t, PickleValue> memo_;
};

} // namespace

omni_common::WeightMap LoadPyTorchZipStateDict(std::string_view archive_bytes) {
  const auto entries = ReadStoredZipEntries(archive_bytes);
  std::string pkl_entry;
  for (const auto &entry : entries) {
    const std::string &name = entry.first;
    if (name == "data.pkl" || name.ends_with("/data.pkl")) {
      pkl_entry = name;
      break;
    } else {
    }
  }
  if (pkl_entry.empty()) {
    throw std::runtime_error("PyTorch archive is missing data.pkl");
  } else {
  }
  const std::string data_prefix =
      pkl_entry.substr(0, pkl_entry.size() - std::string("data.pkl").size());
  SafePickleReader reader(entries.at(pkl_entry), entries, data_prefix);
  DictValue root = reader.Parse();

  omni_common::WeightMap weights;
  weights.reserve(root.size());
  for (auto &[name, val] : root) {
    if (std::holds_alternative<TensorValue>(val.value)) {
      weights.insert_or_assign(
          name, std::move(std::get<TensorValue>(val.value).array));
    } else {
    }
  }
  return weights;
}

omni_common::WeightMap
MapPyTorchCamPlusWeights(const omni_common::WeightMap &stored) {
  omni_common::WeightMap weights;
  const auto take = [&](const std::string &name) {
    const auto found = stored.find(name);
    if (found == stored.end()) {
      throw std::runtime_error("FireRedTTS3 CAM++ checkpoint is missing " +
                               name);
    } else {
    }
    return mx::astype(found->second, mx::float32);
  };
  const auto conv2d = [&](const std::string &dst, const std::string &src) {
    weights.insert_or_assign(dst, mx::transpose(take(src), {0, 2, 3, 1}));
  };
  const auto conv1d = [&](const std::string &dst, const std::string &src) {
    weights.insert_or_assign(dst, mx::transpose(take(src), {0, 2, 1}));
  };
  const auto batch_norm = [&](const std::string &dst_prefix,
                              const std::string &src_prefix, bool affine) {
    weights.insert_or_assign(dst_prefix + ".running_mean",
                             take(src_prefix + ".running_mean"));
    weights.insert_or_assign(dst_prefix + ".running_var",
                             take(src_prefix + ".running_var"));
    if (affine) {
      weights.insert_or_assign(dst_prefix + ".weight",
                               take(src_prefix + ".weight"));
      weights.insert_or_assign(dst_prefix + ".bias",
                               take(src_prefix + ".bias"));
    } else {
    }
  };

  // FCM convolutional head.
  conv2d("head.conv1.weight", "head.conv1.weight");
  batch_norm("head.bn1", "head.bn1", true);
  for (const std::string &layer : {"head.layer1", "head.layer2"}) {
    conv2d(layer + ".0.conv1.weight", layer + ".0.conv1.weight");
    batch_norm(layer + ".0.bn1", layer + ".0.bn1", true);
    conv2d(layer + ".0.conv2.weight", layer + ".0.conv2.weight");
    batch_norm(layer + ".0.bn2", layer + ".0.bn2", true);
    conv2d(layer + ".0.shortcut.0.weight", layer + ".0.shortcut.0.weight");
    batch_norm(layer + ".0.shortcut.1", layer + ".0.shortcut.1", true);

    conv2d(layer + ".1.conv1.weight", layer + ".1.conv1.weight");
    batch_norm(layer + ".1.bn1", layer + ".1.bn1", true);
    conv2d(layer + ".1.conv2.weight", layer + ".1.conv2.weight");
    batch_norm(layer + ".1.bn2", layer + ".1.bn2", true);
  }
  conv2d("head.conv2.weight", "head.conv2.weight");
  batch_norm("head.bn2", "head.bn2", true);

  // TDNN entry.
  conv1d("tdnn.linear.weight", "xvector.tdnn.linear.weight");
  batch_norm("tdnn.nonlinear.0", "xvector.tdnn.nonlinear.batchnorm", true);

  // Three CAMDenseTDNN blocks and transition layers.
  for (int block = 0; block < 3; ++block) {
    for (int layer = 0; layer < omni_common::kCamPlusBlockLayerCounts[block];
         ++layer) {
      const std::string dst = omni_common::CamPlusLayerPrefix(block, layer);
      const std::string src = "xvector.block" + std::to_string(block + 1) +
                              ".tdnnd" + std::to_string(layer + 1);
      batch_norm(dst + ".nonlinear1.0", src + ".nonlinear1.batchnorm", true);
      conv1d(dst + ".linear1.weight", src + ".linear1.weight");
      batch_norm(dst + ".nonlinear2.0", src + ".nonlinear2.batchnorm", true);
      conv1d(dst + ".cam_layer.linear_local.weight",
             src + ".cam_layer.linear_local.weight");
      conv1d(dst + ".cam_layer.linear1.weight",
             src + ".cam_layer.linear1.weight");
      weights.insert_or_assign(dst + ".cam_layer.linear1.bias",
                               take(src + ".cam_layer.linear1.bias"));
      conv1d(dst + ".cam_layer.linear2.weight",
             src + ".cam_layer.linear2.weight");
      weights.insert_or_assign(dst + ".cam_layer.linear2.bias",
                               take(src + ".cam_layer.linear2.bias"));
    }
    const std::string dst_transit = "transits." + std::to_string(block);
    const std::string src_transit =
        "xvector.transit" + std::to_string(block + 1);
    batch_norm(dst_transit + ".nonlinear.0",
               src_transit + ".nonlinear.batchnorm", true);
    conv1d(dst_transit + ".linear.weight", src_transit + ".linear.weight");
  }

  // Output nonlinearity, stats pool projection, and non-affine final batchnorm.
  batch_norm("out_nonlinear.0", "xvector.out_nonlinear.batchnorm", true);
  conv1d("dense.linear.weight", "xvector.dense.linear.weight");
  batch_norm("dense.nonlinear.0", "xvector.dense.nonlinear.batchnorm", false);
  return weights;
}

omni_common::WeightMap
LoadFireRedCamPlusWeights(const std::filesystem::path &weights_path) {
  if (!std::filesystem::is_regular_file(weights_path)) {
    throw std::runtime_error("FireRedTTS3 CAM++ weights not found at " +
                             weights_path.string());
  } else {
  }
  if (weights_path.extension() == ".safetensors") {
    const omni_common::WeightMap loaded =
        mx::load_safetensors(weights_path.string()).first;
    if (loaded.count("xvector.dense.linear.weight") > 0) {
      return MapPyTorchCamPlusWeights(loaded);
    } else {
      return loaded;
    }
  } else {
    const std::string bytes = omni_common::ReadFile(weights_path);
    return MapPyTorchCamPlusWeights(LoadPyTorchZipStateDict(bytes));
  }
}

} // namespace firered_tts3
