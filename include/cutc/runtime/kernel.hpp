#pragma once

#include <memory>
#include <span>
#include <string_view>

#include <cutc/ir/graph.hpp>
#include <cutc/runtime/types.hpp>

namespace cutc {

// Device pointers for one kernel launch, in the node's input/output order. Addresses
// are resolved by the runtime from the static memory plan (or user bindings), so
// kernels never allocate.
struct KernelIO {
  std::span<void* const> inputs;
  std::span<void* const> outputs;
};

// One launchable unit of work, created for a specific Node at engine build time.
// Shapes, layouts and attributes are baked in at creation, so launch() is cheap.
class IKernel {
 public:
  virtual ~IKernel() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  // Enqueues work on `stream` and returns immediately. Throws (via CUDA_CHECK) on a
  // launch error.
  virtual void launch(const KernelIO& io, StreamHandle stream) = 0;
};

// A source of kernels for graph nodes. The engine asks providers in priority order;
// the first that supports a node builds its kernel. Two implementations are planned:
//   - a static provider wrapping ahead-of-time compiled CUDA kernels (Phase 4)
//   - an NVRTC provider that generates specialized source and JIT-compiles it
class IKernelProvider {
 public:
  virtual ~IKernelProvider() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual bool supports(const Node& node, const Graph& graph) const = 0;
  [[nodiscard]] virtual std::unique_ptr<IKernel> create(const Node& node, const Graph& graph) const = 0;
};

}  // namespace cutc
