#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cutc {

using Dim = std::int64_t;

// A dimension whose extent is only known at run time (e.g. batch size).
inline constexpr Dim kDynamic = -1;

// An n-d extent. Every dimension is either >= 1 or kDynamic; rank 0 is a scalar.
class Shape {
 public:
  Shape() = default;
  Shape(std::initializer_list<Dim> dims) : Shape(std::vector<Dim>(dims)) {}
  explicit Shape(std::vector<Dim> dims);

  [[nodiscard]] std::size_t rank() const noexcept { return dims_.size(); }
  [[nodiscard]] Dim operator[](std::size_t i) const noexcept { return dims_[i]; }
  [[nodiscard]] Dim at(std::size_t i) const;  // bounds-checked
  [[nodiscard]] std::span<const Dim> dims() const noexcept { return dims_; }

  [[nodiscard]] bool is_static() const noexcept;
  [[nodiscard]] bool is_dynamic(std::size_t i) const { return at(i) == kDynamic; }
  // Number of elements, or nullopt if any dimension is dynamic.
  [[nodiscard]] std::optional<std::int64_t> num_elements() const noexcept;

  [[nodiscard]] std::string to_string() const;  // "[?, 784]"

  friend bool operator==(const Shape&, const Shape&) = default;

 private:
  std::vector<Dim> dims_;
};

// NumPy-style broadcast. A dynamic dim broadcasts with 1 to dynamic, and with
// n > 1 to n (assuming the dynamic dim turns out to be n or 1 at run time).
// Returns nullopt if the shapes are incompatible.
[[nodiscard]] std::optional<Shape> broadcast(const Shape& a, const Shape& b);

}  // namespace cutc
