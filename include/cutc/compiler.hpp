#pragma once

#include <cstddef>
#include <filesystem>

#include <cutc/ir/graph.hpp>
#include <cutc/runtime/engine.hpp>

namespace cutc {

struct OptimizeOptions {
  bool eliminate_dead_code = true;  // prune unused subgraphs and orphan tensors
  bool fold_constants = true;       // pre-compute weight-only subgraphs
  bool fuse_operators = true;       // e.g. MatMul + Add(bias) + ReLU -> FusedMatMulBiasReLU
  bool optimize_layout = true;      // e.g. NCHW -> NHWC for Tensor Core convolutions
};

enum class KernelBackend {
  Static,  // ahead-of-time compiled CUDA kernels
  Nvrtc,   // specialize and JIT-compile with NVRTC at build time
};

struct BuildOptions {
  KernelBackend backend = KernelBackend::Static;
  bool enable_profiling = false;  // record cudaEvents around each forward pass
};

// Front door of the toolchain:
//
//   Graph g = Compiler::parse_onnx("model.onnx");
//   Graph o = Compiler::optimize(std::move(g));
//   Engine e = Compiler::build(o);
//   e.set_input("input", d_in);  e.set_output("output", d_out);
//   e.forward_async(stream);     e.synchronize();
//
// Phase 1 fixes this interface. Implementations arrive later: optimize() in Phase 2,
// build() in Phases 3-5, parse_onnx() after that (it needs an ONNX protobuf reader).
// Graphs can already be created with GraphBuilder.
class Compiler {
 public:
  Compiler() = delete;

  [[nodiscard]] static Graph parse_onnx(const std::filesystem::path& path);
  [[nodiscard]] static Graph optimize(Graph graph, const OptimizeOptions& options = {});
  [[nodiscard]] static Engine build(const Graph& graph, const BuildOptions& options = {});
};

}  // namespace cutc
