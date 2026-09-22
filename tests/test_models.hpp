#pragma once
// Shared graph builders and comparison helpers for the test suites.
#include <cmath>
#include <optional>
#include <random>
#include <unordered_map>

#include <cutc/compiler.hpp>
#include <cutc/frontend/graph_builder.hpp>
#include <cutc/ir/half.hpp>
#include <cutc/reference/cpu_ops.hpp>

#include "test_util.hpp"

namespace cutc::testing {

inline int count_op(const Graph& g, OpKind op) {
  int c = 0;
  for (NodeId n : g.node_ids()) c += g.node(n).op() == op;
  return c;
}

inline TensorId add_rand_const(GraphBuilder& gb, const std::string& name, Shape shape, DType dt, std::mt19937& rng,
                               float scale = 0.3f) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<float> v(static_cast<std::size_t>(*shape.num_elements()));
  for (float& x : v) x = dist(rng);
  const TensorDesc d = TensorDesc::make(std::move(shape), dt);
  return gb.constant(name, d, encode_constant(make_host_tensor(d, v)));
}

inline std::unordered_map<std::string, HostTensor> random_inputs(const Graph& g, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::unordered_map<std::string, HostTensor> in;
  for (TensorId id : g.inputs()) {
    const TensorDesc& d = g.tensor(id).desc();
    std::vector<float> v(static_cast<std::size_t>(*d.shape.num_elements()));
    for (float& x : v) x = dist(rng);
    in.emplace(g.tensor(id).name(), make_host_tensor(d, v));
  }
  return in;
}

// Compares logical values (layouts may differ between the two graphs' outputs).
inline bool same_outputs(const Graph& a, const Graph& b, unsigned seed, float tol) {
  const auto in_a = random_inputs(a, seed);
  const auto ra = evaluate(a, in_a);
  const auto rb = evaluate(b, in_a);  // identical input descs by construction
  if (ra.size() != rb.size()) return false;
  for (std::size_t i = 0; i < ra.size(); ++i) {
    if (ra[i].desc.shape != rb[i].desc.shape) return false;
    const auto va = logical_values(ra[i]), vb = logical_values(rb[i]);
    for (std::size_t k = 0; k < va.size(); ++k)
      if (!(std::fabs(va[k] - vb[k]) <= tol + tol * std::fabs(va[k]))) {
        std::printf("    mismatch at output %zu[%zu]: %g vs %g\n", i, k, va[k], vb[k]);
        return false;
      }
  }
  return true;
}

inline Graph mlp(std::mt19937& rng, bool swap_add_operands = false, bool reuse_matmul = false) {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 16});
  auto w1 = add_rand_const(gb, "w1", Shape{16, 8}, DType::FP32, rng);
  auto b1 = add_rand_const(gb, "b1", Shape{8}, DType::FP32, rng);
  auto w2 = add_rand_const(gb, "w2", Shape{8, 5}, DType::FP32, rng);
  auto b2 = add_rand_const(gb, "b2", Shape{5}, DType::FP32, rng);
  auto mm = gb.matmul(x, w1);
  auto h = swap_add_operands ? gb.add(b1, mm) : gb.add(mm, b1);
  h = gb.relu(h);
  auto z = gb.add(gb.matmul(h, w2), b2);
  gb.output(gb.softmax(z));
  if (reuse_matmul) gb.output(mm);  // matmul result is also a model output
  return std::move(gb).build();
}

inline Graph conv_net(std::mt19937& rng, DType dt, bool with_softmax_mid = false) {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{2, 8, 8, 8}, dt);
  Conv2DOptions same;
  same.pads = {1, 1, 1, 1};
  auto w1 = add_rand_const(gb, "w1", Shape{16, 8, 3, 3}, dt, rng);
  auto b1 = add_rand_const(gb, "b1", Shape{16}, dt, rng);
  auto c1 = gb.relu(gb.conv2d(x, w1, b1, same));
  auto w2 = add_rand_const(gb, "w2", Shape{16, 16, 3, 3}, dt, rng);
  auto c2 = gb.conv2d(c1, w2, std::nullopt, same);
  auto skip = add_rand_const(gb, "skip", Shape{1, 16, 1, 1}, dt, rng);  // broadcast operand
  auto y = gb.relu(gb.add(c2, skip));
  if (with_softmax_mid) y = gb.softmax(y, 1);  // needs canonical layout
  gb.output(y);
  return std::move(gb).build();
}

inline Graph random_model(unsigned seed, DType dt) {
  std::mt19937 rng(seed);
  auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
  GraphBuilder gb;
  const std::int64_t batch = 1 + pick(3), hw = 4 + 2 * pick(3);
  std::int64_t ch = 8 * (1 + pick(2));
  TensorId cur = gb.input("x", Shape{batch, ch, hw, hw}, dt);
  std::vector<TensorId> same_shape{cur};  // tensors with cur's shape, for residual adds
  Conv2DOptions same;
  same.pads = {1, 1, 1, 1};
  int uid = 0;
  const auto name = [&](const char* p) { return std::string(p) + std::to_string(uid++); };
  const int steps = 3 + pick(6);
  for (int s = 0; s < steps; ++s) {
    switch (pick(7)) {
      case 0: case 1: {  // conv (keeps spatial size; may change channels)
        const std::int64_t oc = 8 * (1 + pick(2));
        auto w = add_rand_const(gb, name("cw"), Shape{oc, ch, 3, 3}, dt, rng, 0.15f);
        std::optional<TensorId> b;
        if (pick(2)) b = add_rand_const(gb, name("cb"), Shape{oc}, dt, rng, 0.1f);
        cur = gb.conv2d(cur, w, b, same);
        ch = oc;
        same_shape = {cur};
        break;
      }
      case 2: {  // batchnorm (var must be positive)
        auto sc = add_rand_const(gb, name("s"), Shape{ch}, dt, rng, 0.2f);
        auto bi = add_rand_const(gb, name("o"), Shape{ch}, dt, rng, 0.1f);
        auto mu = add_rand_const(gb, name("m"), Shape{ch}, dt, rng, 0.1f);
        std::vector<float> var(static_cast<std::size_t>(ch), 1.f);
        const TensorDesc vd = TensorDesc::make(Shape{ch}, dt);
        auto vr = gb.constant(name("v"), vd, encode_constant(make_host_tensor(vd, var)));
        cur = gb.batch_norm(cur, sc, bi, mu, vr);
        same_shape.push_back(cur);
        break;
      }
      case 3:
        cur = gb.relu(cur);
        same_shape.push_back(cur);
        break;
      case 4: {  // residual add with an earlier same-shape tensor
        cur = gb.add(cur, same_shape[static_cast<std::size_t>(pick(static_cast<int>(same_shape.size())))]);
        same_shape.push_back(cur);
        break;
      }
      case 5: {  // add per-channel constant, sometimes computed from constants (foldable)
        auto c = add_rand_const(gb, name("k"), Shape{1, ch, 1, 1}, dt, rng, 0.1f);
        if (pick(2)) c = gb.add(c, add_rand_const(gb, name("k"), Shape{1, ch, 1, 1}, dt, rng, 0.1f));
        cur = gb.add(cur, c);
        same_shape.push_back(cur);
        break;
      }
      default:
        (void)gb.relu(cur);  // dead node
        break;
    }
  }
  // Classifier head: flatten -> matmul(+bias) -> relu -> matmul -> softmax.
  const std::int64_t feat = ch * hw * hw;
  auto flat = gb.reshape(cur, {0, -1});
  auto w1 = add_rand_const(gb, "fc1", Shape{feat, 8}, dt, rng, 0.1f);
  auto b1 = add_rand_const(gb, "fb1", Shape{8}, dt, rng, 0.1f);
  auto h = gb.relu(gb.add(gb.matmul(flat, w1), b1));
  auto w2 = add_rand_const(gb, "fc2", Shape{8, 5}, dt, rng, 0.3f);
  gb.output(gb.softmax(gb.matmul(h, w2)));
  if (pick(3) == 0) gb.output(cur);  // sometimes also expose the feature map (NCHW)
  return std::move(gb).build();
}


}  // namespace cutc::testing
