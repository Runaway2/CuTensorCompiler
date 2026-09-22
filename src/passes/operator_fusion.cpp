#include <algorithm>

#include <cutc/passes/passes.hpp>

namespace cutc {
namespace {

// `t` can be fused away into `consumer`: it is read only by that node and is not a model output.
bool sole_consumer(const Graph& g, TensorId t, NodeId consumer) {
  const auto& c = g.tensor(t).consumers();
  return c.size() == 1 && c[0] == consumer &&
         std::find(g.outputs().begin(), g.outputs().end(), t) == g.outputs().end();
}

// Node producing `t` if it has the given op, else nullptr.
const Node* producer_with_op(const Graph& g, TensorId t, OpKind op) {
  const NodeId p = g.tensor(t).producer();
  if (!p.valid()) return nullptr;
  const Node& n = g.node(p);
  return n.op() == op ? &n : nullptr;
}

// A bias that adds one value per output column: shape [N] or [1, ..., 1, N].
bool is_column_bias(const Shape& bias, Dim n) {
  if (bias.rank() == 0 || bias[bias.rank() - 1] != n) return false;
  for (std::size_t i = 0; i + 1 < bias.rank(); ++i)
    if (bias[i] != 1) return false;
  return true;
}

class OperatorFusion final : public Pass {
 public:
  std::string_view name() const noexcept override { return "operator-fusion"; }

  PassResult run(Graph& g) override {
    PassResult res;
    res.rewrites += fuse_matmul_bias_relu(g);
    res.rewrites += fuse_add_relu(g);
    return res;
  }

 private:
  static std::size_t fuse_matmul_bias_relu(Graph& g) {
    std::size_t count = 0;
    for (NodeId rid : g.node_ids()) {
      if (!g.contains(rid) || g.node(rid).op() != OpKind::ReLU) continue;
      const Node& relu = g.node(rid);
      const TensorId added = relu.inputs()[0];
      const Node* add = producer_with_op(g, added, OpKind::Add);
      if (!add || !sole_consumer(g, added, rid)) continue;

      // Either operand of the Add may be the matmul result.
      for (std::size_t k = 0; k < 2; ++k) {
        const TensorId mm_out = add->inputs()[k];
        const TensorId bias = add->inputs()[1 - k];
        const Node* mm = producer_with_op(g, mm_out, OpKind::MatMul);
        if (!mm || !sole_consumer(g, mm_out, add->id())) continue;
        const TensorDesc& mo = g.tensor(mm_out).desc();
        const TensorDesc& bd = g.tensor(bias).desc();
        if (mo.rank() != 2 || g.tensor(mm->inputs()[0]).desc().rank() != 2 || g.tensor(mm->inputs()[1]).desc().rank() != 2) continue;
        if (g.tensor(bias).producer() == mm->id() || bd.dtype != mo.dtype) continue;
        if (!is_column_bias(bd.shape, mo.shape[1]) || g.tensor(added).desc().shape != mo.shape) continue;

        // Capture everything before the nodes are removed.
        const TensorId out = relu.outputs()[0];
        const std::vector<TensorId> ins{mm->inputs()[0], mm->inputs()[1], bias};
        const Attributes attrs = mm->attrs();
        const std::string name = mm->name() + "+bias+relu";
        const NodeId add_id = add->id(), mm_id = mm->id();
        g.remove_node(rid, /*keep_outputs=*/true);
        g.remove_node(add_id);
        g.remove_node(mm_id);
        g.add_node_with_outputs(OpKind::FusedMatMulBiasReLU, name, ins, attrs, {out});
        ++count;
        break;
      }
    }
    return count;
  }

  static std::size_t fuse_add_relu(Graph& g) {
    std::size_t count = 0;
    for (NodeId rid : g.node_ids()) {
      if (!g.contains(rid) || g.node(rid).op() != OpKind::ReLU) continue;
      const Node& relu = g.node(rid);
      const TensorId added = relu.inputs()[0];
      const Node* add = producer_with_op(g, added, OpKind::Add);
      if (!add || !sole_consumer(g, added, rid)) continue;

      const TensorId out = relu.outputs()[0];
      const std::vector<TensorId> ins = add->inputs();
      const std::string name = add->name() + "+relu";
      const NodeId add_id = add->id();
      g.remove_node(rid, /*keep_outputs=*/true);
      g.remove_node(add_id);
      g.add_node_with_outputs(OpKind::FusedAddReLU, name, ins, {}, {out});
      ++count;
    }
    return count;
  }
};

}  // namespace

std::unique_ptr<Pass> make_operator_fusion() { return std::make_unique<OperatorFusion>(); }

}  // namespace cutc
