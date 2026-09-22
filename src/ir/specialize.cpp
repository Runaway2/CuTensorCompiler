#include <cutc/ir/specialize.hpp>

#include <cutc/ir/shape_inference.hpp>

namespace cutc {

Graph specialize_shapes(const Graph& graph, const std::map<std::string, Shape>& input_shapes) {
  Graph g = graph.clone();
  for (const auto& [name, shape] : input_shapes) {
    const auto id = g.find_tensor(name);
    require(id && g.tensor(*id).kind() == TensorKind::Input, "specialize_shapes: '" + name + "' is not a graph input");
    const TensorDesc& d = g.tensor(*id).desc();
    require(d.rank() == shape.rank(), "specialize_shapes: rank mismatch for input '" + name + "'");
    for (std::size_t i = 0; i < shape.rank(); ++i)
      require(d.shape[i] == kDynamic || d.shape[i] == shape[i],
              "specialize_shapes: input '" + name + "' dimension " + std::to_string(i) + " is fixed to " +
                  std::to_string(d.shape[i]) + ", got " + std::to_string(shape[i]));
    g.mutable_tensor(*id).set_desc(TensorDesc::make(shape, d.dtype, d.layout));
  }
  for (NodeId nid : g.topological_order()) {
    const Node& n = g.node(nid);
    std::vector<TensorDesc> in;
    for (TensorId t : n.inputs()) in.push_back(g.tensor(t).desc());
    const auto out = infer_output_descs(n.op(), in, n.attrs());
    for (std::size_t i = 0; i < out.size(); ++i) g.mutable_tensor(n.outputs()[i]).set_desc(out[i]);
  }
  return g;
}

}  // namespace cutc
