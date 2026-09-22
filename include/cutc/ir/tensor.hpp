#pragma once

#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <cutc/ir/error.hpp>
#include <cutc/ir/ids.hpp>
#include <cutc/ir/tensor_desc.hpp>

namespace cutc {

// Immutable host-side bytes of a constant tensor (weights, biases, ...).
// Shared by shared_ptr so cloning a Graph does not copy weights.
class ConstantData {
 public:
  [[nodiscard]] static std::shared_ptr<const ConstantData> from_bytes(std::vector<std::byte> bytes) {
    return std::shared_ptr<const ConstantData>(new ConstantData(std::move(bytes)));
  }

  template <class T>
  [[nodiscard]] static std::shared_ptr<const ConstantData> from_values(std::span<const T> values) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<std::byte> bytes(values.size_bytes());
    if (!bytes.empty()) std::memcpy(bytes.data(), values.data(), bytes.size());
    return from_bytes(std::move(bytes));
  }

  [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t size_bytes() const noexcept { return bytes_.size(); }

  // Reinterprets the blob as an array of T (size must be a multiple of sizeof(T)).
  template <class T>
  [[nodiscard]] std::span<const T> as() const {
    static_assert(std::is_trivially_copyable_v<T>);
    require(bytes_.size() % sizeof(T) == 0, "ConstantData::as: size is not a multiple of T");
    return {reinterpret_cast<const T*>(bytes_.data()), bytes_.size() / sizeof(T)};
  }

 private:
  explicit ConstantData(std::vector<std::byte> b) : bytes_(std::move(b)) {}
  std::vector<std::byte> bytes_;
};

enum class TensorKind : std::uint8_t {
  Input,         // fed by the user at run time
  Constant,      // has host data baked in at compile time
  Intermediate,  // produced by exactly one node
};

// A value flowing along a graph edge. Topology (producer/consumers) is owned and
// kept consistent by Graph; passes read it here and change it through Graph.
class Tensor {
 public:
  [[nodiscard]] TensorId id() const noexcept { return id_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] TensorKind kind() const noexcept { return kind_; }
  [[nodiscard]] const TensorDesc& desc() const noexcept { return desc_; }
  [[nodiscard]] bool is_constant() const noexcept { return kind_ == TensorKind::Constant; }

  // Invalid for inputs and constants.
  [[nodiscard]] NodeId producer() const noexcept { return producer_; }
  // Distinct nodes that read this tensor.
  [[nodiscard]] const std::vector<NodeId>& consumers() const noexcept { return consumers_; }
  [[nodiscard]] const std::shared_ptr<const ConstantData>& data() const noexcept { return data_; }

  // For passes (e.g. layout optimization). Graph::validate() re-checks consistency.
  void set_desc(TensorDesc desc) {
    desc.validate();
    desc_ = std::move(desc);
  }
  void set_constant_data(std::shared_ptr<const ConstantData> data) { data_ = std::move(data); }

 private:
  friend class Graph;
  Tensor(TensorId id, std::string name, TensorKind kind, TensorDesc desc,
         std::shared_ptr<const ConstantData> data)
      : id_(id), name_(std::move(name)), kind_(kind), desc_(std::move(desc)), data_(std::move(data)) {}

  TensorId id_;
  std::string name_;
  TensorKind kind_;
  TensorDesc desc_;
  std::shared_ptr<const ConstantData> data_;
  NodeId producer_;
  std::vector<NodeId> consumers_;
};

}  // namespace cutc
