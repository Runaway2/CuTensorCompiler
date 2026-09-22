#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <cutc/ir/ids.hpp>
#include <cutc/ir/node.hpp>
#include <cutc/ir/tensor.hpp>

namespace cutc {

// A DAG of operators (Node) connected by tensors (Tensor).
//
// Graph owns all nodes and tensors, hands out stable ids (a removed element's id is
// never reused), and is the only place that mutates topology, so producer/consumer
// links stay consistent. Mutating methods validate their arguments *before* changing
// anything: if they throw, the graph is unchanged.
//
// Not thread-safe; a Graph is built and optimized on one thread.
class Graph {
 public:
  Graph() = default;
  Graph(Graph&&) noexcept = default;
  Graph& operator=(Graph&&) noexcept = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  // Deep copy (constant data is shared, not duplicated).
  [[nodiscard]] Graph clone() const;

  // ---- construction
  TensorId add_input(std::string name, TensorDesc desc);
  TensorId add_constant(std::string name, TensorDesc desc, std::shared_ptr<const ConstantData> data);
  // Infers output descriptors and creates the output tensors "<name>:0", "<name>:1", ...
  NodeId add_node(OpKind op, std::string name, std::vector<TensorId> inputs, Attributes attrs = {});
  // Rewrite helper: binds a new node to existing, producer-less intermediate tensors
  // (typically left behind by remove_node(..., keep_outputs = true)). Shapes and
  // dtypes must match what shape inference computes; layouts may differ.
  NodeId add_node_with_outputs(OpKind op, std::string name, std::vector<TensorId> inputs,
                               Attributes attrs, std::vector<TensorId> outputs);
  void mark_output(TensorId id);  // idempotent

  // ---- access
  [[nodiscard]] const Tensor& tensor(TensorId id) const;
  [[nodiscard]] const Node& node(NodeId id) const;
  [[nodiscard]] Tensor& mutable_tensor(TensorId id);
  [[nodiscard]] Node& mutable_node(NodeId id);
  [[nodiscard]] bool contains(TensorId id) const noexcept;
  [[nodiscard]] bool contains(NodeId id) const noexcept;
  [[nodiscard]] std::optional<TensorId> find_tensor(std::string_view name) const;

  [[nodiscard]] const std::vector<TensorId>& inputs() const noexcept { return inputs_; }
  [[nodiscard]] const std::vector<TensorId>& outputs() const noexcept { return outputs_; }
  [[nodiscard]] std::vector<TensorId> tensor_ids() const;  // live tensors, ascending id
  [[nodiscard]] std::vector<NodeId> node_ids() const;      // live nodes, ascending id
  [[nodiscard]] std::size_t num_tensors() const noexcept { return live_tensors_; }
  [[nodiscard]] std::size_t num_nodes() const noexcept { return live_nodes_; }

  // ---- analysis
  // Producers before consumers; deterministic (ties broken by ascending id).
  [[nodiscard]] std::optional<std::vector<NodeId>> try_topological_order() const;
  [[nodiscard]] std::vector<NodeId> topological_order() const;  // throws on a cycle

  // Human-readable list of every inconsistency found (empty == valid): dangling
  // links, missing producers, bad constants, shape/dtype drift, cycles.
  [[nodiscard]] std::vector<std::string> validate() const;
  [[nodiscard]] std::string dump() const;

  // ---- rewriting (used by passes)
  // Points every consumer of `from` (and the graph outputs) at `to`. Shapes and
  // dtypes must match.
  void replace_all_uses(TensorId from, TensorId to);
  // Makes `to` a graph output in place of `from` (consumers are untouched). Shapes and
  // dtypes must match.
  void replace_output(TensorId from, TensorId to);
  void set_node_input(NodeId node, std::size_t index, TensorId tensor);
  // Removes a node. With keep_outputs the output tensors survive without a producer,
  // otherwise they are deleted (and must be unused and not graph outputs).
  void remove_node(NodeId id, bool keep_outputs = false);
  // Removes a tensor that has no producer, no consumers and is not a graph output.
  void remove_tensor(TensorId id);

 private:
  TensorId add_tensor(std::string name, TensorKind kind, TensorDesc desc,
                      std::shared_ptr<const ConstantData> data);
  NodeId emplace_node(OpKind op, std::string name, std::vector<TensorId> inputs, Attributes attrs,
                      std::vector<TensorId> outputs);
  std::vector<TensorDesc> input_descs(const std::vector<TensorId>& inputs) const;
  void erase_consumer(Tensor& t, NodeId n);
  void add_consumer(Tensor& t, NodeId n);

  std::vector<std::unique_ptr<Tensor>> tensors_;  // nullptr == removed
  std::vector<std::unique_ptr<Node>> nodes_;      // nullptr == removed
  std::unordered_map<std::string, TensorId> tensor_by_name_;
  std::vector<TensorId> inputs_;
  std::vector<TensorId> outputs_;
  std::size_t live_tensors_ = 0;
  std::size_t live_nodes_ = 0;
};

}  // namespace cutc
