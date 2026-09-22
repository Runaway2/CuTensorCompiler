#include <cutc/ir/tensor_desc.hpp>

#include <cutc/ir/error.hpp>

namespace cutc {

TensorDesc TensorDesc::make(Shape shape, DType dtype, std::optional<Layout> layout) {
  const Layout l = layout.value_or(default_layout(shape.rank()));
  require(layout_valid_for_rank(l, shape.rank()),
          "TensorDesc: NCHW/NHWC require rank 4 and Generic requires any other rank");
  auto strides = compute_strides(shape, l);
  return TensorDesc{std::move(shape), dtype, l, std::move(strides)};
}

TensorDesc TensorDesc::make_strided(Shape shape, DType dtype, Layout layout,
                                    std::vector<Dim> strides) {
  TensorDesc d{std::move(shape), dtype, layout, std::move(strides)};
  d.validate();
  return d;
}

TensorDesc TensorDesc::with_layout(Layout new_layout) const {
  return make(shape, dtype, new_layout);
}

bool TensorDesc::is_contiguous() const {
  return strides == compute_strides(shape, layout);
}

std::optional<std::size_t> TensorDesc::size_bytes() const {
  Dim extent = 1;  // index of the last addressable element + 1
  for (std::size_t i = 0; i < shape.rank(); ++i) {
    if (shape[i] == kDynamic || strides[i] == kDynamic) return std::nullopt;
    extent += (shape[i] - 1) * strides[i];
  }
  return static_cast<std::size_t>(extent) * size_of(dtype);
}

void TensorDesc::validate() const {
  require(layout_valid_for_rank(layout, shape.rank()), "TensorDesc: layout does not match rank");
  require(strides.size() == shape.rank(), "TensorDesc: strides.size() must equal rank");
  for (Dim s : strides) require(s >= 1 || s == kDynamic, "TensorDesc: invalid stride");
}

std::string TensorDesc::to_string() const {
  std::string s = std::string(cutc::to_string(dtype)) + shape.to_string() + " " +
                  std::string(cutc::to_string(layout));
  if (!is_contiguous()) s += " strided";
  return s;
}

}  // namespace cutc
