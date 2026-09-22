#include <cutc/kernels/descriptors.hpp>

#include <limits>

#include <cutc/ir/error.hpp>

namespace cutc::kernels {

namespace {

std::int32_t to_i32(std::int64_t v, const char* what) {
  require(v >= 0 && v <= std::numeric_limits<std::int32_t>::max(), std::string(what) + " exceeds 32-bit indexing");
  return static_cast<std::int32_t>(v);
}

void require_dense_static(const TensorDesc& d, const char* what) {
  require(d.shape.is_static() && d.is_contiguous(), std::string(what) + " must be a dense tensor with a static shape");
}

}  // namespace

ElemDesc make_elem_desc(const TensorDesc& out, const TensorDesc& a, const TensorDesc& b) {
  require(out.rank() <= 4, "elementwise kernels support rank <= 4");
  require_dense_static(out, "elementwise output");
  require_dense_static(a, "elementwise operand");
  require_dense_static(b, "elementwise operand");
  ElemDesc d;
  d.rank = static_cast<int>(out.rank());
  const auto fill_in = [&](const TensorDesc& in, std::int32_t* dst) {
    const std::size_t off = out.rank() - in.rank();
    for (std::size_t k = 0; k < out.rank(); ++k) {
      const bool present = k >= off;
      // Dimensions the operand lacks or has as 1 (while the output has more) are broadcast: stride 0.
      dst[k] = (present && !(in.shape[k - off] == 1 && out.shape[k] != 1)) ? to_i32(in.strides[k - off], "stride") : 0;
    }
  };
  for (std::size_t k = 0; k < out.rank(); ++k) {
    d.shape[k] = to_i32(out.shape[k], "dimension");
    d.out_strides[k] = to_i32(out.strides[k], "stride");
  }
  fill_in(a, d.a_strides);
  fill_in(b, d.b_strides);
  return d;
}

GemmDesc make_gemm_desc(const TensorDesc& a, const TensorDesc& b, const TensorDesc& out, const Attributes& at, bool relu) {
  for (const TensorDesc* t : {&a, &b, &out}) {
    require_dense_static(*t, "matmul operand");
    require(t->layout == default_layout(t->rank()), "matmul operands must be in their canonical layout");
  }
  GemmDesc d;
  d.trans_a = at.get_or<std::int64_t>("transpose_a", 0) != 0;
  d.trans_b = at.get_or<std::int64_t>("transpose_b", 0) != 0;
  d.relu = relu;
  const std::size_t ro = out.rank();
  d.M = to_i32(out.shape[ro - 2], "M");
  d.N = to_i32(out.shape[ro - 1], "N");
  d.K = to_i32(d.trans_a ? a.shape[a.rank() - 2] : a.shape[a.rank() - 1], "K");

  std::int64_t batch = 1;
  for (std::size_t i = 0; i + 2 < ro; ++i) batch *= out.shape[i];
  d.batch = to_i32(batch, "batch");
  const auto batch_stride = [&](const TensorDesc& t, std::int64_t matrix_elems) -> std::int64_t {
    std::int64_t tb = 1;
    for (std::size_t i = 0; i + 2 < t.rank(); ++i) tb *= t.shape[i];
    if (tb == 1) return 0;  // one matrix broadcast over the batch
    require(t.rank() == ro && tb == batch, "batched matmul: operand batch dimensions must match the output's or be absent");
    for (std::size_t i = 0; i + 2 < ro; ++i)
      require(t.shape[i] == out.shape[i], "batched matmul: partially broadcast batch dimensions are not supported");
    return matrix_elems;
  };
  d.a_batch_stride = batch_stride(a, static_cast<std::int64_t>(d.M) * d.K);
  d.b_batch_stride = batch_stride(b, static_cast<std::int64_t>(d.K) * d.N);
  return d;
}

ConvDesc make_conv_desc(const TensorDesc& x, const TensorDesc& w, const TensorDesc& y, const Attributes& at) {
  require(x.rank() == 4 && w.rank() == 4 && y.rank() == 4, "conv2d needs rank-4 tensors");
  for (const TensorDesc* t : {&x, &w, &y}) require_dense_static(*t, "conv2d tensor");
  const auto strides = at.get_or<std::vector<std::int64_t>>("strides", {1, 1});
  const auto pads = at.get_or<std::vector<std::int64_t>>("pads", {0, 0, 0, 0});
  const auto dil = at.get_or<std::vector<std::int64_t>>("dilations", {1, 1});
  ConvDesc d;
  d.N = to_i32(x.shape[0], "N");
  d.C = to_i32(x.shape[1], "C");
  d.H = to_i32(x.shape[2], "H");
  d.W = to_i32(x.shape[3], "W");
  d.O = to_i32(w.shape[0], "O");
  d.KH = to_i32(w.shape[2], "KH");
  d.KW = to_i32(w.shape[3], "KW");
  d.OH = to_i32(y.shape[2], "OH");
  d.OW = to_i32(y.shape[3], "OW");
  d.stride_h = static_cast<int>(strides[0]);
  d.stride_w = static_cast<int>(strides[1]);
  d.pad_h = static_cast<int>(pads[0]);  // top padding; bottom is implied by the output size
  d.pad_w = static_cast<int>(pads[1]);
  d.dil_h = static_cast<int>(dil[0]);
  d.dil_w = static_cast<int>(dil[1]);
  d.group = static_cast<int>(at.get_or<std::int64_t>("group", 1));
  for (std::size_t k = 0; k < 4; ++k) {
    d.x_strides[k] = to_i32(x.strides[k], "stride");
    d.w_strides[k] = to_i32(w.strides[k], "stride");
    d.y_strides[k] = to_i32(y.strides[k], "stride");
  }
  return d;
}

}  // namespace cutc::kernels
