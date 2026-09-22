#include <algorithm>

#include <cutc/passes/passes.hpp>

namespace cutc {
namespace {

class DeadCodeElimination final : public Pass {
 public:
  std::string_view name() const noexcept override { return "dead-code-elimination"; }

  PassResult run(Graph& g) override {
    PassResult res;
    const auto is_output = [&](TensorId t) {
      return std::find(g.outputs().begin(), g.outputs().end(), t) != g.outputs().end();
    };
    // Reverse topological order: a node's consumers are visited (and removed) before it,
    // so whole dead chains disappear in one sweep.
    auto order = g.topological_order();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
      const Node& n = g.node(*it);
      const bool used = std::any_of(n.outputs().begin(), n.outputs().end(), [&](TensorId o) {
        return is_output(o) || !g.tensor(o).consumers().empty();
      });
      if (!used) {
        g.remove_node(*it);
        ++res.rewrites;
      }
    }
    for (TensorId t : g.tensor_ids()) {
      const Tensor& tensor = g.tensor(t);
      if (tensor.is_constant() && tensor.consumers().empty() && !is_output(t)) {
        g.remove_tensor(t);
        ++res.rewrites;
      }
    }
    return res;
  }
};

}  // namespace

std::unique_ptr<Pass> make_dead_code_elimination() { return std::make_unique<DeadCodeElimination>(); }

}  // namespace cutc
