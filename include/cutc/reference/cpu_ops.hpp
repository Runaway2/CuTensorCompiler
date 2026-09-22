#pragma once

// Reference (ground truth) CPU implementation of every op, used for constant folding,
// for testing passes and CUDA kernels, and as the "host" backend of the engine.
// Correctness over speed: naive loops in fp32. FP16 tensors are computed in fp32 and
// rounded to half on output. INT8 tensors are IR-only (no arithmetic).

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <cutc/ir/graph.hpp>

namespace cutc {

// A dense host tensor. `data` is in *physical* order as described by desc (strides), and
// every value is exactly representable in desc.dtype.
struct HostTensor {
  TensorDesc desc;
  std::vector<float> data;
};

// Logical row-major values -> HostTensor in desc's layout (rounding to FP16 if needed).
[[nodiscard]] HostTensor make_host_tensor(TensorDesc desc, std::span<const float> logical_values);
// HostTensor -> logical row-major values.
[[nodiscard]] std::vector<float> logical_values(const HostTensor& t);

// Constant blobs hold raw elements (fp32 or fp16 bits) in physical order.
[[nodiscard]] HostTensor decode_constant(const TensorDesc& desc, const ConstantData& data);
[[nodiscard]] std::shared_ptr<const ConstantData> encode_constant(const HostTensor& t);

// Re-stores raw bytes of a dense tensor from one layout to another (same logical tensor).
[[nodiscard]] std::vector<std::byte> relayout_bytes(const TensorDesc& from, const TensorDesc& to,
                                                    std::span<const std::byte> bytes);

// True if run_op can compute this op for tensors of this dtype.
[[nodiscard]] bool reference_supports(OpKind op, DType dtype) noexcept;

// Executes one op. out_descs come from shape inference (they fix output layouts).
[[nodiscard]] std::vector<HostTensor> run_op(OpKind op, const Attributes& attrs,
                                             std::span<const HostTensor> inputs,
                                             std::span<const TensorDesc> out_descs);

// Executes a whole graph. `inputs` maps graph input names to tensors whose descs equal the
// graph's. Returns the graph outputs in Graph::outputs() order.
[[nodiscard]] std::vector<HostTensor> evaluate(const Graph& graph,
                                               const std::unordered_map<std::string, HostTensor>& inputs);

}  // namespace cutc
