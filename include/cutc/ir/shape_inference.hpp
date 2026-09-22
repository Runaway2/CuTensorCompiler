#pragma once

#include <span>
#include <vector>

#include <cutc/ir/node.hpp>
#include <cutc/ir/tensor_desc.hpp>

namespace cutc {

// Computes the output descriptors of `op` from its input descriptors and attributes,
// validating arity, dtypes, shapes and layouts. Dynamic dimensions are propagated:
// an output extent is kDynamic when it depends on a dynamic input extent.
// Throws CompileError with a message naming the op on any violation.
[[nodiscard]] std::vector<TensorDesc> infer_output_descs(OpKind op,
                                                         std::span<const TensorDesc> inputs,
                                                         const Attributes& attrs);

}  // namespace cutc
