#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cutc/ir/graph.hpp>

namespace cutc {

struct PassResult {
  std::size_t rewrites = 0;  // how many times the pass changed the graph
  [[nodiscard]] bool changed() const noexcept { return rewrites != 0; }
};

// A graph-to-graph transformation. Passes must leave the graph valid (Graph::validate()
// empty); PassManager checks this after each pass.
class Pass {
 public:
  virtual ~Pass() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  virtual PassResult run(Graph& graph) = 0;
};

struct PassReport {
  std::string pass;
  std::size_t rewrites = 0;
  std::size_t nodes_before = 0;
  std::size_t nodes_after = 0;
  double millis = 0.0;
};

// Runs passes in the order they were added.
class PassManager {
 public:
  struct Options {
    bool verify_after_each_pass = true;  // Graph::validate() after every pass (throws CompileError)
    int max_iterations = 1;              // >1: repeat the whole sequence until nothing changes
  };

  PassManager() = default;
  explicit PassManager(Options options) : options_(options) {}

  PassManager& add(std::unique_ptr<Pass> pass) {
    passes_.push_back(std::move(pass));
    return *this;
  }
  template <class P, class... Args>
  PassManager& add(Args&&... args) {
    return add(std::make_unique<P>(std::forward<Args>(args)...));
  }

  [[nodiscard]] std::size_t size() const noexcept { return passes_.size(); }

  // One report per pass execution, in order.
  std::vector<PassReport> run(Graph& graph);

 private:
  Options options_;
  std::vector<std::unique_ptr<Pass>> passes_;
};

}  // namespace cutc
