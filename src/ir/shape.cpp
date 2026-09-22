#include <cutc/ir/shape.hpp>

#include <algorithm>

#include <cutc/ir/error.hpp>

namespace cutc {

Shape::Shape(std::vector<Dim> dims) : dims_(std::move(dims)) {
  for (Dim d : dims_) {
    require(d >= 1 || d == kDynamic, "Shape: dimensions must be >= 1 or kDynamic (-1)");
  }
}

Dim Shape::at(std::size_t i) const {
  require(i < dims_.size(), "Shape::at: index out of range");
  return dims_[i];
}

bool Shape::is_static() const noexcept {
  return std::none_of(dims_.begin(), dims_.end(), [](Dim d) { return d == kDynamic; });
}

std::optional<std::int64_t> Shape::num_elements() const noexcept {
  std::int64_t n = 1;
  for (Dim d : dims_) {
    if (d == kDynamic) return std::nullopt;
    n *= d;
  }
  return n;
}

std::string Shape::to_string() const {
  std::string s = "[";
  for (std::size_t i = 0; i < dims_.size(); ++i) {
    if (i) s += ", ";
    s += dims_[i] == kDynamic ? "?" : std::to_string(dims_[i]);
  }
  return s + "]";
}

std::optional<Shape> broadcast(const Shape& a, const Shape& b) {
  const std::size_t r = std::max(a.rank(), b.rank());
  std::vector<Dim> out(r);
  for (std::size_t i = 0; i < r; ++i) {
    // Right-align: index from the trailing dimension.
    const std::size_t ia = a.rank() + i >= r ? i - (r - a.rank()) : SIZE_MAX;
    const std::size_t ib = b.rank() + i >= r ? i - (r - b.rank()) : SIZE_MAX;
    const Dim da = ia == SIZE_MAX ? 1 : a[ia];
    const Dim db = ib == SIZE_MAX ? 1 : b[ib];
    if (da == db) {
      out[i] = da;
    } else if (da == 1) {
      out[i] = db;
    } else if (db == 1) {
      out[i] = da;
    } else if (da == kDynamic) {
      out[i] = db;
    } else if (db == kDynamic) {
      out[i] = da;
    } else {
      return std::nullopt;
    }
  }
  return Shape(std::move(out));
}

}  // namespace cutc
