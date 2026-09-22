#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include <cutc/ir/graph.hpp>

namespace cutc {

struct MatMulOptions {
  bool transpose_a = false;
  bool transpose_b = false;
};

struct Conv2DOptions {
  std::array<std::int64_t, 2> strides{1, 1};
  std::array<std::int64_t, 4> pads{0, 0, 0, 0};  // top, left, bottom, right
  std::array<std::int64_t, 2> dilations{1, 1};
  std::int64_t group = 1;
};

// Fluent helper for assembling a Graph. Every call validates shapes immediately
// (throwing CompileError with the op name), so mistakes surface at the offending line.
//
//   GraphBuilder b;
//   auto x = b.input("x", {kDynamic, 784});
//   auto w = b.constant_f32("w", {784, 128}, weights);
//   b.output(b.softmax(b.relu(b.matmul(x, w))));
//   Graph g = std::move(b).build();
class GraphBuilder {
 public:
  TensorId input(std::string name, Shape shape, DType dtype = DType::FP32,
                 std::optional<Layout> layout = std::nullopt);
  TensorId constant(std::string name, TensorDesc desc, std::shared_ptr<const ConstantData> data);
  TensorId constant_f32(std::string name, Shape shape, std::span<const float> values);

  TensorId matmul(TensorId a, TensorId b, MatMulOptions opts = {});
  TensorId conv2d(TensorId x, TensorId w, std::optional<TensorId> bias = std::nullopt,
                  Conv2DOptions opts = {});
  TensorId relu(TensorId x);
  TensorId batch_norm(TensorId x, TensorId scale, TensorId bias, TensorId mean, TensorId var,
                      double epsilon = 1e-5);
  TensorId add(TensorId a, TensorId b);
  TensorId softmax(TensorId x, std::int64_t axis = -1);
  TensorId reshape(TensorId x, std::span<const std::int64_t> shape);
  TensorId reshape(TensorId x, std::initializer_list<std::int64_t> shape) {
    return reshape(x, std::span<const std::int64_t>(shape.begin(), shape.size()));
  }
  TensorId layout_transform(TensorId x, Layout target);

  void output(TensorId t) { graph_.mark_output(t); }

  [[nodiscard]] const Graph& graph() const noexcept { return graph_; }
  // Validates and returns the finished graph. Throws CompileError listing all issues.
  [[nodiscard]] Graph build() &&;

 private:
  TensorId emit(OpKind op, std::vector<TensorId> inputs, Attributes attrs = {});

  Graph graph_;
  std::map<OpKind, int> counters_;
};

}  // namespace cutc
