#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cutc/ir/tensor_desc.hpp>
#include <cutc/runtime/types.hpp>

namespace cutc {

// Name and static description of a model input or output.
struct IOBinding {
  std::string name;
  TensorDesc desc;
};

// A compiled, executable model.
//
// Memory: all intermediate activations live in one arena allocated at build time, so
// forward_async() performs no cudaMalloc. Input/output buffers are owned by the caller
// and bound by pointer (zero-copy); they must stay valid until synchronize().
//
// Threading: Engine is movable but not copyable. Methods take an internal lock, so
// concurrent calls are memory-safe, but a set_input()/forward_async() *sequence* is
// not atomic. For concurrent inference give each thread its own Engine via fork(),
// which shares the immutable plan and weights but owns its bindings and arena.
//
// Phase 1 defines this interface only; the implementation arrives in Phase 5.
class Engine {
 public:
  ~Engine();
  Engine(Engine&&) noexcept;
  Engine& operator=(Engine&&) noexcept;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] const std::vector<IOBinding>& inputs() const;
  [[nodiscard]] const std::vector<IOBinding>& outputs() const;

  // Binds a device buffer. `device_ptr` must hold at least the tensor's bytes.
  void set_input(std::string_view name, void* device_ptr);
  void set_output(std::string_view name, void* device_ptr);
  // Fixes the extents of dynamic dimensions for the next run (rank must match).
  void set_input_shape(std::string_view name, std::span<const Dim> dims);

  // Enqueues the whole graph on `stream` (nullptr = default stream) and returns.
  void forward_async(StreamHandle stream = nullptr);
  // Blocks until all work enqueued by this engine has finished.
  void synchronize();

  // Bytes of device memory held by the activation arena and by the weights.
  [[nodiscard]] std::size_t arena_bytes() const;
  [[nodiscard]] std::size_t weight_bytes() const;
  // Elapsed GPU time of the last completed forward pass in milliseconds (measured with
  // cudaEvents). Only available when built with BuildOptions::enable_profiling.
  [[nodiscard]] float last_forward_ms() const;

  [[nodiscard]] Engine fork() const;

 private:
  friend class Compiler;
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace cutc
