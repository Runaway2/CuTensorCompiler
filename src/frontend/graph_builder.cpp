#include <cutc/frontend/graph_builder.hpp>

#include <algorithm>
#include <cctype>

namespace cutc {

TensorId GraphBuilder::input(std::string name, Shape shape, DType dtype, std::optional<Layout> layout) {
  return graph_.add_input(std::move(name), TensorDesc::make(std::move(shape), dtype, layout));
}

TensorId GraphBuilder::constant(std::string name, TensorDesc desc, std::shared_ptr<const ConstantData> data) {
  return graph_.add_constant(std::move(name), std::move(desc), std::move(data));
}

TensorId GraphBuilder::constant_f32(std::string name, Shape shape, std::span<const float> values) {
  return graph_.add_constant(std::move(name), TensorDesc::make(std::move(shape), DType::FP32),
                             ConstantData::from_values(values));
}

TensorId GraphBuilder::emit(OpKind op, std::vector<TensorId> inputs, Attributes attrs) {
  std::string base(to_string(op));
  std::transform(base.begin(), base.end(), base.begin(), [](unsigned char c) { return std::tolower(c); });
  const std::string name = base + "_" + std::to_string(counters_[op]);
  const NodeId n = graph_.add_node(op, name, std::move(inputs), std::move(attrs));
  ++counters_[op];  // only after success, so a failed call does not burn a name
  return graph_.node(n).outputs().front();
}

TensorId GraphBuilder::matmul(TensorId a, TensorId b, MatMulOptions o) {
  Attributes at;
  at.set("transpose_a", o.transpose_a).set("transpose_b", o.transpose_b);
  return emit(OpKind::MatMul, {a, b}, std::move(at));
}

TensorId GraphBuilder::conv2d(TensorId x, TensorId w, std::optional<TensorId> bias, Conv2DOptions o) {
  Attributes at;
  at.set("strides", std::vector<std::int64_t>(o.strides.begin(), o.strides.end()))
      .set("pads", std::vector<std::int64_t>(o.pads.begin(), o.pads.end()))
      .set("dilations", std::vector<std::int64_t>(o.dilations.begin(), o.dilations.end()))
      .set("group", o.group);
  std::vector<TensorId> in{x, w};
  if (bias) in.push_back(*bias);
  return emit(OpKind::Conv2D, std::move(in), std::move(at));
}

TensorId GraphBuilder::relu(TensorId x) { return emit(OpKind::ReLU, {x}); }

TensorId GraphBuilder::batch_norm(TensorId x, TensorId scale, TensorId bias, TensorId mean, TensorId var,
                                  double epsilon) {
  Attributes at;
  at.set("epsilon", epsilon);
  return emit(OpKind::BatchNorm, {x, scale, bias, mean, var}, std::move(at));
}

TensorId GraphBuilder::add(TensorId a, TensorId b) { return emit(OpKind::Add, {a, b}); }

TensorId GraphBuilder::softmax(TensorId x, std::int64_t axis) {
  Attributes at;
  at.set("axis", axis);
  return emit(OpKind::Softmax, {x}, std::move(at));
}

TensorId GraphBuilder::reshape(TensorId x, std::span<const std::int64_t> shape) {
  Attributes at;
  at.set("shape", std::vector<std::int64_t>(shape.begin(), shape.end()));
  return emit(OpKind::Reshape, {x}, std::move(at));
}

TensorId GraphBuilder::layout_transform(TensorId x, Layout target) {
  Attributes at;
  at.set("target_layout", static_cast<std::int64_t>(target));
  return emit(OpKind::LayoutTransform, {x}, std::move(at));
}

Graph GraphBuilder::build() && {
  require(!graph_.outputs().empty(), "GraphBuilder::build: no outputs were marked");
  const auto issues = graph_.validate();
  if (!issues.empty()) {
    std::string msg = "GraphBuilder::build: graph is invalid:";
    for (const auto& i : issues) msg += "\n  - " + i;
    throw CompileError(msg);
  }
  return std::move(graph_);
}

}  // namespace cutc
