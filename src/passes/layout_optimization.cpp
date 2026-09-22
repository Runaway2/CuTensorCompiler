#include <algorithm>
#include <map>

#include <cutc/passes/passes.hpp>
#include <cutc/ir/shape_inference.hpp>
#include <cutc/reference/cpu_ops.hpp>

namespace cutc {
namespace {

class LayoutOptimization final : public Pass {
 public:
  explicit LayoutOptimization(LayoutOptions o) : opts_(o) {}
  std::string_view name() const noexcept override { return "layout-optimization"; }

  PassResult run(Graph& g) override {
    PassResult res;
    cache_.clear();
    for (NodeId nid : g.topological_order()) {
      const Node& n = g.node(nid);  // node storage is stable across insertions
      bool changed = false;
      switch (n.op()) {  // fixed at scope end: always refresh outputs, not just on a local rewire
        case OpKind::Conv2D: {
          const Layout want = conv_target(g, n);
          changed |= rewire(g, n, {0, 1}, want);  // x and w; the bias is rank 1
          break;
        }
        case OpKind::ReLU:
        case OpKind::BatchNorm:
        case OpKind::Add:
        case OpKind::FusedAddReLU: {
          // Layout-agnostic: follow whichever rank-4 operand is already non-canonical.
          Layout want = Layout::NCHW;
          bool any = false;
          for (TensorId t : n.inputs()) {
            const TensorDesc& d = g.tensor(t).desc();
            if (d.rank() == 4 && d.layout != Layout::NCHW && !any) { want = d.layout; any = true; }
          }
          if (any) {
            std::vector<std::size_t> idx(n.inputs().size());
            for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
            changed |= rewire(g, n, idx, want);
          }
          break;
        }
        case OpKind::LayoutTransform:
          break;  // explicit user request: leave alone
        default: {  // MatMul, Softmax, Reshape, fused matmul: canonical layout only
          std::vector<std::size_t> idx(n.inputs().size());
          for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
          changed |= rewire(g, n, idx, Layout::NCHW);
          break;
        }
      }
      // An input can have changed layout because an *upstream* node's rewire already put it in
      // the layout this node wants, so this node's own rewire() call sees nothing to do -- but
      // its output descriptor, computed before that upstream change, is now stale. Refresh it
      // from the current inputs unconditionally; refresh_outputs() is a no-op when nothing moved.
      const bool desc_changed = refresh_outputs(g, n);
      if (changed || desc_changed) ++res.rewrites;
    }
    // Models return canonical NCHW tensors.
    for (TensorId out : std::vector<TensorId>(g.outputs())) {
      const TensorDesc& d = g.tensor(out).desc();
      if (d.rank() != 4 || d.layout == Layout::NCHW) continue;
      g.replace_output(out, ensure(g, out, Layout::NCHW));
      ++res.rewrites;
    }
    return res;
  }

 private:
  Layout conv_target(const Graph& g, const Node& n) const {
    const TensorDesc& x = g.tensor(n.inputs()[0]).desc();
    const TensorDesc& w = g.tensor(n.inputs()[1]).desc();
    const Dim c = x.shape[1], o = w.shape[0];
    const bool eligible = (!opts_.only_fp16 || x.dtype == DType::FP16) && c != kDynamic && o != kDynamic &&
                          c % opts_.channel_multiple == 0 && o % opts_.channel_multiple == 0;
    return eligible ? opts_.preferred : Layout::NCHW;
  }

  // Points the listed rank-4 inputs of `n` at versions of those tensors in layout `want`.
  bool rewire(Graph& g, const Node& n, const std::vector<std::size_t>& indices, Layout want) {
    bool changed = false;
    for (std::size_t i : indices) {
      const TensorId t = n.inputs()[i];
      const TensorId nt = ensure(g, t, want);
      if (nt != t) {
        g.set_node_input(n.id(), i, nt);
        changed = true;
      }
    }
    return changed;
  }

  // Re-runs shape inference from the node's current inputs (which may have changed layout,
  // including because of an upstream rewire this node did not itself trigger) and updates any
  // output descriptor that is now stale. Returns whether anything was updated.
  static bool refresh_outputs(Graph& g, const Node& n) {
    std::vector<TensorDesc> in;
    for (TensorId t : n.inputs()) in.push_back(g.tensor(t).desc());
    const auto out = infer_output_descs(n.op(), in, n.attrs());
    bool changed = false;
    for (std::size_t i = 0; i < out.size(); ++i)
      if (g.tensor(n.outputs()[i]).desc() != out[i]) {
        g.mutable_tensor(n.outputs()[i]).set_desc(out[i]);
        changed = true;
      }
    return changed;
  }

  // A tensor equal to `t` but stored in `want` (rank-4 only). Constants are re-stored at
  // compile time; other tensors go through a (cached, cancelling) LayoutTransform node.
  TensorId ensure(Graph& g, TensorId t, Layout want) {
    const TensorDesc desc = g.tensor(t).desc();
    if (desc.rank() != 4 || desc.layout == want) return t;
    const auto key = std::make_pair(t.value, static_cast<int>(want));
    if (const auto it = cache_.find(key); it != cache_.end()) return it->second;

    TensorId result;
    const Tensor& tensor = g.tensor(t);
    if (tensor.is_constant()) {
      const TensorDesc nd = desc.with_layout(want);
      auto bytes = relayout_bytes(desc, nd, tensor.data()->bytes());
      result = g.add_constant(tensor.name() + "@" + std::string(to_string(want)), nd, ConstantData::from_bytes(std::move(bytes)));
    } else if (const NodeId p = tensor.producer();
               p.valid() && g.node(p).op() == OpKind::LayoutTransform &&
               g.tensor(g.node(p).inputs()[0]).desc().layout == want) {
      result = g.node(p).inputs()[0];  // transform of a transform: cancel
    } else {
      Attributes at;
      at.set("target_layout", static_cast<std::int64_t>(want));
      const NodeId lt = g.add_node(OpKind::LayoutTransform, tensor.name() + ".to_" + std::string(to_string(want)), {t}, at);
      result = g.node(lt).outputs()[0];
    }
    cache_.emplace(key, result);
    return result;
  }

  LayoutOptions opts_;
  std::map<std::pair<std::uint32_t, int>, TensorId> cache_;
};

}  // namespace

std::unique_ptr<Pass> make_layout_optimization(LayoutOptions options) {
  return std::make_unique<LayoutOptimization>(options);
}

}  // namespace cutc
