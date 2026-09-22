#include <algorithm>

#include <cutc/passes/passes.hpp>
#include <cutc/reference/cpu_ops.hpp>

namespace cutc {
namespace {

class ConstantFolding final : public Pass {
 public:
  explicit ConstantFolding(std::size_t max_elements) : max_elements_(max_elements) {}
  std::string_view name() const noexcept override { return "constant-folding"; }

  PassResult run(Graph& g) override {
    PassResult res;
    for (NodeId nid : g.topological_order()) {
      if (!g.contains(nid)) continue;
      const Node& n = g.node(nid);
      if (n.inputs().empty() || !foldable(g, n)) continue;

      std::vector<HostTensor> in;
      for (TensorId t : n.inputs()) in.push_back(decode_constant(g.tensor(t).desc(), *g.tensor(t).data()));
      std::vector<TensorDesc> out_descs;
      for (TensorId t : n.outputs()) out_descs.push_back(g.tensor(t).desc());
      auto out = run_op(n.op(), n.attrs(), in, out_descs);

      // Create all constants first, then rewire; `n` is invalidated by remove_node.
      const std::vector<TensorId> old_outputs = n.outputs();
      std::vector<TensorId> folded;
      for (std::size_t i = 0; i < out.size(); ++i)
        folded.push_back(g.add_constant(g.tensor(old_outputs[i]).name() + "$folded", out[i].desc, encode_constant(out[i])));
      bool keep_node = false;  // an output that is a model output must still be produced by a node
      for (std::size_t i = 0; i < folded.size(); ++i) {
        if (is_output(g, old_outputs[i])) {
          // Only consumers move to the constant; the model output stays with the original node.
          for (NodeId c : std::vector<NodeId>(g.tensor(old_outputs[i]).consumers()))
            for (std::size_t k = 0; k < g.node(c).inputs().size(); ++k)
              if (g.node(c).inputs()[k] == old_outputs[i]) g.set_node_input(c, k, folded[i]);
          keep_node = true;
        } else {
          g.replace_all_uses(old_outputs[i], folded[i]);
        }
      }
      if (!keep_node) g.remove_node(nid);
      ++res.rewrites;
    }
    return res;
  }

 private:
  bool foldable(const Graph& g, const Node& n) const {
    for (TensorId t : n.inputs()) {
      const Tensor& in = g.tensor(t);
      if (!in.is_constant() || !reference_supports(n.op(), in.desc().dtype)) return false;
    }
    for (TensorId t : n.outputs()) {
      const Tensor& out = g.tensor(t);
      if (!out.desc().shape.is_static() || !out.desc().is_contiguous()) return false;
      if (!reference_supports(n.op(), out.desc().dtype)) return false;
      if (static_cast<std::size_t>(*out.desc().shape.num_elements()) > max_elements_) return false;
    }
    // Nothing to gain if every output is a model output nobody reads (also stops re-folding).
    return std::any_of(n.outputs().begin(), n.outputs().end(), [&](TensorId t) {
      return !is_output(g, t) || !g.tensor(t).consumers().empty();
    });
  }

  static bool is_output(const Graph& g, TensorId t) {
    return std::find(g.outputs().begin(), g.outputs().end(), t) != g.outputs().end();
  }

  std::size_t max_elements_;
};

}  // namespace

std::unique_ptr<Pass> make_constant_folding(std::size_t max_elements) {
  return std::make_unique<ConstantFolding>(max_elements);
}

}  // namespace cutc
