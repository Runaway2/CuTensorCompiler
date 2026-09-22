#pragma once

#include <cstddef>
#include <memory>

#include <cutc/passes/pass.hpp>

namespace cutc {

struct OptimizeOptions;  // see cutc/compiler.hpp

// Removes nodes whose outputs are never used (and are not graph outputs), and constants
// nothing reads. Graph inputs are part of the model interface and are always kept.
[[nodiscard]] std::unique_ptr<Pass> make_dead_code_elimination();

// Evaluates nodes whose inputs are all constants at compile time and replaces them by
// constants (fp32/fp16). Nodes producing graph outputs, or more than `max_elements`
// values, are left alone.
[[nodiscard]] std::unique_ptr<Pass> make_constant_folding(std::size_t max_elements = std::size_t{1} << 24);

// MatMul -> Add(bias) -> ReLU  =>  FusedMatMulBiasReLU        (2-D matmul, per-column bias)
// Add -> ReLU                  =>  FusedAddReLU
// An intermediate is only fused away if it has a single consumer and is not a graph output.
[[nodiscard]] std::unique_ptr<Pass> make_operator_fusion();

struct LayoutOptions {
  Layout preferred = Layout::NHWC;  // layout to run tensor-core-friendly convolutions in
  bool only_fp16 = true;            // fp32 convolutions stay NCHW
  std::int64_t channel_multiple = 8;  // tensor cores need channel counts divisible by this
};

// Runs eligible Conv2D nodes (and the layout-agnostic ops around them) in the preferred
// layout. Weights/constants are re-stored at compile time (free); other tensors get
// LayoutTransform nodes at the boundaries, and graph outputs are returned in NCHW.
[[nodiscard]] std::unique_ptr<Pass> make_layout_optimization(LayoutOptions options = {});

// The standard pipeline used by Compiler::optimize:
//   DCE -> constant folding -> DCE -> fusion -> layout optimization -> DCE
[[nodiscard]] PassManager make_default_pipeline(const OptimizeOptions& options);

}  // namespace cutc
