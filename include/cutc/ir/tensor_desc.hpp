#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <cutc/ir/dtype.hpp>
#include <cutc/ir/layout.hpp>
#include <cutc/ir/shape.hpp>

namespace cutc {

// Everything the compiler knows about a tensor's type: logical shape (possibly
// dynamic), element type, physical layout, and per-dimension strides.
struct TensorDesc {
  Shape shape;
  DType dtype = DType::FP32;
  Layout layout = Layout::Generic;
  std::vector<Dim> strides;  // in elements, indexed by logical dim; kDynamic if unknown

  // Dense tensor. `layout` defaults to NCHW for rank 4 and Generic otherwise.
  [[nodiscard]] static TensorDesc make(Shape shape, DType dtype = DType::FP32,
                                       std::optional<Layout> layout = std::nullopt);
  // Explicitly strided view (e.g. a slice); strides.size() must equal the rank.
  [[nodiscard]] static TensorDesc make_strided(Shape shape, DType dtype, Layout layout,
                                               std::vector<Dim> strides);

  // Same logical tensor stored in another layout (dense, strides recomputed).
  [[nodiscard]] TensorDesc with_layout(Layout new_layout) const;

  [[nodiscard]] std::size_t rank() const noexcept { return shape.rank(); }
  // True if the strides are exactly those of a dense tensor in `layout`.
  [[nodiscard]] bool is_contiguous() const;
  // Bytes spanned in memory, or nullopt if a dimension or stride is dynamic.
  [[nodiscard]] std::optional<std::size_t> size_bytes() const;
  // Throws CompileError if layout/strides are inconsistent with the shape.
  void validate() const;

  [[nodiscard]] std::string to_string() const;  // "fp32[?, 784] Generic"

  friend bool operator==(const TensorDesc&, const TensorDesc&) = default;
};

}  // namespace cutc
