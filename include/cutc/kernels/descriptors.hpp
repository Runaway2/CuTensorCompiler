#pragma once

// Translates IR tensor descriptors + node attributes into the kernels' launch descriptors.
// Plain C++ (no CUDA). Throws CompileError for shapes a kernel does not support.

#include <cutc/ir/node.hpp>
#include <cutc/ir/tensor_desc.hpp>
#include <cutc/kernels/kernels.hpp>

namespace cutc::kernels {

// Elementwise op over broadcast operands (rank <= 4). Pass the same desc twice for unary ops.
[[nodiscard]] ElemDesc make_elem_desc(const TensorDesc& out, const TensorDesc& a, const TensorDesc& b);

// MatMul / FusedMatMulBiasReLU: transposes come from attrs. Operands must be dense and in their
// default layout; batch dims of A and B must equal the output's or be entirely absent.
[[nodiscard]] GemmDesc make_gemm_desc(const TensorDesc& a, const TensorDesc& b, const TensorDesc& out,
                                      const Attributes& attrs, bool relu);

[[nodiscard]] ConvDesc make_conv_desc(const TensorDesc& x, const TensorDesc& w, const TensorDesc& y,
                                      const Attributes& attrs);

}  // namespace cutc::kernels
