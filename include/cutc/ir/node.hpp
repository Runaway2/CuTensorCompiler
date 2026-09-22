#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <cutc/ir/error.hpp>
#include <cutc/ir/ids.hpp>

namespace cutc {

enum class OpKind : std::uint8_t {
  MatMul,                // inputs: a, b                 attrs: transpose_a, transpose_b
  Conv2D,                // inputs: x, w [, bias]        attrs: strides, pads, dilations, group
  ReLU,                  // inputs: x
  BatchNorm,             // inputs: x, scale, bias, mean, var   attrs: epsilon (inference mode)
  Add,                   // inputs: a, b (NumPy broadcasting)
  Softmax,               // inputs: x                    attrs: axis
  Reshape,               // inputs: x                    attrs: shape (-1 = infer, 0 = copy)
  LayoutTransform,       // inputs: x (rank 4)           attrs: target_layout
  FusedMatMulBiasReLU,   // inputs: a, b, bias           attrs: as MatMul (produced by fusion)
  FusedAddReLU,          // inputs: a, b                 Add followed by ReLU (produced by fusion)
};

[[nodiscard]] std::string_view to_string(OpKind op) noexcept;
[[nodiscard]] std::optional<OpKind> op_kind_from_string(std::string_view name) noexcept;

using AttrValue = std::variant<std::int64_t, double, std::string, std::vector<std::int64_t>>;

namespace detail {
template <class>
inline constexpr bool dependent_false_v = false;
}

// Ordered (deterministic printing) bag of typed node attributes.
class Attributes {
 public:
  // Integers (and bool) are stored as int64, floating point as double.
  template <class T>
  Attributes& set(std::string key, T&& value) {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<U, bool>) {
      map_[std::move(key)] = std::int64_t{value ? 1 : 0};
    } else if constexpr (std::is_integral_v<U>) {
      map_[std::move(key)] = static_cast<std::int64_t>(value);
    } else if constexpr (std::is_floating_point_v<U>) {
      map_[std::move(key)] = static_cast<double>(value);
    } else if constexpr (std::is_same_v<U, std::vector<std::int64_t>>) {
      map_[std::move(key)] = std::forward<T>(value);
    } else if constexpr (std::is_convertible_v<U, std::string>) {
      map_[std::move(key)] = std::string(std::forward<T>(value));
    } else {
      static_assert(detail::dependent_false_v<U>, "unsupported attribute type");
    }
    return *this;
  }
  Attributes& set(std::string key, std::initializer_list<std::int64_t> values) {
    map_[std::move(key)] = std::vector<std::int64_t>(values);
    return *this;
  }

  [[nodiscard]] bool has(std::string_view key) const { return map_.find(key) != map_.end(); }
  [[nodiscard]] bool empty() const noexcept { return map_.empty(); }
  [[nodiscard]] const std::map<std::string, AttrValue, std::less<>>& items() const noexcept {
    return map_;
  }

  // T is one of: std::int64_t, double, std::string, std::vector<std::int64_t>.
  template <class T>
  [[nodiscard]] const T& get(std::string_view key) const {
    const auto it = map_.find(key);
    require(it != map_.end(), "missing attribute '" + std::string(key) + "'");
    const T* v = std::get_if<T>(&it->second);
    require(v != nullptr, "attribute '" + std::string(key) + "' has a different type");
    return *v;
  }

  template <class T>
  [[nodiscard]] T get_or(std::string_view key, T fallback) const {
    return has(key) ? get<T>(key) : std::move(fallback);
  }

  [[nodiscard]] std::string to_string() const;  // "{axis=-1, epsilon=1e-05}"

  friend bool operator==(const Attributes&, const Attributes&) = default;

 private:
  std::map<std::string, AttrValue, std::less<>> map_;
};

// An operator instance. Inputs/outputs are wired by Graph, which keeps the
// tensors' producer/consumer links consistent.
class Node {
 public:
  [[nodiscard]] NodeId id() const noexcept { return id_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] OpKind op() const noexcept { return op_; }
  [[nodiscard]] const std::vector<TensorId>& inputs() const noexcept { return inputs_; }
  [[nodiscard]] const std::vector<TensorId>& outputs() const noexcept { return outputs_; }
  [[nodiscard]] const Attributes& attrs() const noexcept { return attrs_; }
  [[nodiscard]] Attributes& attrs() noexcept { return attrs_; }

 private:
  friend class Graph;
  Node(NodeId id, std::string name, OpKind op, std::vector<TensorId> inputs,
       std::vector<TensorId> outputs, Attributes attrs)
      : id_(id),
        name_(std::move(name)),
        op_(op),
        inputs_(std::move(inputs)),
        outputs_(std::move(outputs)),
        attrs_(std::move(attrs)) {}

  NodeId id_;
  std::string name_;
  OpKind op_;
  std::vector<TensorId> inputs_;
  std::vector<TensorId> outputs_;
  Attributes attrs_;
};

}  // namespace cutc
