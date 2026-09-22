#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <cutc/ir/graph.hpp>

namespace cutc {

// ---------------------------------------------------------------------------
// Low-level offset solver
// ---------------------------------------------------------------------------

// A buffer that must exist for schedule steps [first, last] (inclusive).
struct BufferRequest {
  std::size_t size = 0;
  std::size_t first = 0;
  std::size_t last = 0;
};

struct OffsetAssignment {
  std::vector<std::size_t> offsets;  // parallel to the requests
  std::size_t total = 0;             // arena size
};

// Places buffers in one arena so that buffers alive at the same time never overlap while
// buffers with disjoint lifetimes share memory ("greedy by size": largest first, each at
// the lowest aligned offset that fits between conflicting buffers).
[[nodiscard]] OffsetAssignment assign_offsets(std::span<const BufferRequest> requests, std::size_t alignment);

// ---------------------------------------------------------------------------
// Graph-level plan
// ---------------------------------------------------------------------------

enum class StorageKind : std::uint8_t {
  Arena,       // intermediate activation, inside the engine's arena
  Weights,     // constant, inside the engine's weight blob
  UserInput,   // buffer bound by the caller with set_input()
  UserOutput,  // buffer bound by the caller with set_output()
};

struct TensorPlacement {
  StorageKind kind = StorageKind::Arena;
  std::size_t offset = 0;  // bytes within the arena / weight blob (0 for user buffers)
  std::size_t bytes = 0;
};

struct PlanOptions {
  std::size_t alignment = 256;  // byte alignment of every arena/weight offset
  bool alias_reshape = true;    // Reshape outputs share their input's storage (zero-copy)
};

struct MemoryPlan {
  std::vector<NodeId> schedule;                       // execution order
  std::vector<std::optional<TensorPlacement>> placement;  // indexed by TensorId::value
  // Indexed by TensorId::value: for a tensor that shares storage with another (currently, a
  // Reshape output aliasing its input, see PlanOptions::alias_reshape), the tensor whose
  // identity that storage is bound under — itself for every other tensor. A root's own kind
  // (Weights/Arena: fixed at build time; UserInput/UserOutput: bound by name at run time)
  // applies to every tensor that names it as their root.
  std::vector<TensorId> alias_root;
  std::size_t alignment = 256;
  std::size_t arena_bytes = 0;         // peak activation memory after overlap
  std::size_t weights_bytes = 0;
  std::size_t naive_bytes = 0;         // activations if nothing shared memory
  std::size_t lower_bound_bytes = 0;   // max bytes simultaneously live: no plan can do better
  std::size_t aliased_tensors = 0;     // tensors that reuse another tensor's storage

  [[nodiscard]] const TensorPlacement& of(TensorId t) const { return placement.at(t.value).value(); }
  [[nodiscard]] std::string summary() const;
};

// Analyses tensor lifetimes over the topological schedule and assigns every tensor a
// location. Requires fully static shapes (see specialize_shapes()).
[[nodiscard]] MemoryPlan plan_memory(const Graph& graph, const PlanOptions& options = {});

// Independent checker: every tensor is placed, offsets are aligned and in bounds, and no
// two arena buffers that are alive at the same time overlap. Returns the problems found.
[[nodiscard]] std::vector<std::string> verify_plan(const Graph& graph, const MemoryPlan& plan);

}  // namespace cutc
