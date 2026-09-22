#include <cmath>
#include <map>
#include <numeric>
#include <random>

#include <cutc/compiler.hpp>
#include <cutc/frontend/graph_builder.hpp>
#include <cutc/ir/half.hpp>
#include <cutc/passes/passes.hpp>
#include <cutc/reference/cpu_ops.hpp>

#include "test_models.hpp"
#include "test_util.hpp"

using namespace cutc;
using namespace cutc::testing;

// ------------------------------------------------------------------ helpers

static void run_pass(Graph& g, std::unique_ptr<Pass> p) {
  PassManager pm;
  pm.add(std::move(p));
  pm.run(g);
}

// ------------------------------------------------------------------- fp16

static void test_half() {
  // Round trip of every finite half value is exact.
  int bad = 0;
  for (std::uint32_t h = 0; h < 65536; ++h) {
    const auto hh = static_cast<std::uint16_t>(h);
    const float f = half_to_float(hh);
    if (std::isnan(f)) { bad += !std::isnan(half_to_float(float_to_half(f))); continue; }
    bad += float_to_half(f) != hh;
  }
  CHECK(bad == 0);
  CHECK(float_to_half(1.0f) == 0x3C00 && float_to_half(-2.0f) == 0xC000);
  CHECK(float_to_half(65504.f) == 0x7BFF);
  CHECK(float_to_half(65520.f) == 0x7C00);   // rounds up to inf
  CHECK(float_to_half(1e-8f) == 0x0000);     // underflows to zero
  CHECK(float_to_half(5.9604645e-8f) == 0x0001);  // smallest subnormal
  CHECK(float_to_half(1.0f + 1.0f / 2048.f) == 0x3C00);  // tie rounds to even
  CHECK(float_to_half(1.0f + 3.0f / 2048.f) == 0x3C02);
  CHECK(round_to_half(0.1f) == half_to_float(0x2E66));
}

// --------------------------------------------------------------- reference

static void test_reference_ops() {
  const auto D = [](Shape s, DType t = DType::FP32, std::optional<Layout> l = std::nullopt) {
    return TensorDesc::make(std::move(s), t, l);
  };
  // MatMul: [[1,2],[3,4]] x [[5,6],[7,8]] = [[19,22],[43,50]]
  const std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8};
  std::vector<HostTensor> in{make_host_tensor(D({2, 2}), a), make_host_tensor(D({2, 2}), b)};
  auto out = run_op(OpKind::MatMul, {}, in, std::vector{D({2, 2})});
  CHECK((out[0].data == std::vector<float>{19, 22, 43, 50}));
  Attributes tb;
  tb.set("transpose_b", true);  // A x B^T = [[17,23],[39,53]]
  out = run_op(OpKind::MatMul, tb, in, std::vector{D({2, 2})});
  CHECK((out[0].data == std::vector<float>{17, 23, 39, 53}));

  // Conv: 1x1x3x3 input of ones, 2x2 kernel of ones, no padding -> all 4.
  std::vector<HostTensor> cin{make_host_tensor(D({1, 1, 3, 3}), std::vector<float>(9, 1.f)),
                              make_host_tensor(D({1, 1, 2, 2}), std::vector<float>(4, 1.f))};
  out = run_op(OpKind::Conv2D, {}, cin, std::vector{D({1, 1, 2, 2})});
  CHECK((out[0].data == std::vector<float>{4, 4, 4, 4}));
  Attributes same;
  same.set("pads", {1, 1, 1, 1});  // with padding the corners see fewer taps
  out = run_op(OpKind::Conv2D, same, cin, std::vector{D({1, 1, 4, 4})});
  CHECK(out[0].data[0] == 1.f && out[0].data[5] == 4.f);

  // BatchNorm: (x - mean) / sqrt(var + eps) * scale + bias with eps = 0.
  Attributes bn;
  bn.set("epsilon", 0.0);
  std::vector<HostTensor> bin{make_host_tensor(D({1, 2, 1, 2}), std::vector<float>{1, 3, 10, 30}),
                              make_host_tensor(D({2}), std::vector<float>{2, 1}),
                              make_host_tensor(D({2}), std::vector<float>{1, 0}),
                              make_host_tensor(D({2}), std::vector<float>{2, 20}),
                              make_host_tensor(D({2}), std::vector<float>{1, 100})};
  out = run_op(OpKind::BatchNorm, bn, bin, std::vector{D({1, 2, 1, 2})});
  CHECK((out[0].data == std::vector<float>{-1, 3, -1, 1}));

  // Softmax rows sum to 1; broadcasting Add; ReLU.
  std::vector<HostTensor> sin{make_host_tensor(D({2, 3}), std::vector<float>{1, 2, 3, 0, 0, 0})};
  out = run_op(OpKind::Softmax, {}, sin, std::vector{D({2, 3})});
  CHECK(std::fabs(out[0].data[0] + out[0].data[1] + out[0].data[2] - 1.f) < 1e-6f);
  CHECK(std::fabs(out[0].data[3] - 1.f / 3.f) < 1e-6f);

  // Layout: NHWC storage of the same logical tensor; transform keeps logical values.
  std::vector<float> img(2 * 3 * 2 * 2);
  std::iota(img.begin(), img.end(), 0.f);
  const auto nchw = make_host_tensor(D({2, 3, 2, 2}), img);
  const auto nhwc = make_host_tensor(D({2, 3, 2, 2}, DType::FP32, Layout::NHWC), img);
  CHECK(nchw.data != nhwc.data && logical_values(nhwc) == img);
  std::vector<HostTensor> lin{nchw};
  out = run_op(OpKind::LayoutTransform, Attributes().set("target_layout", static_cast<std::int64_t>(Layout::NHWC)), lin,
               std::vector{nhwc.desc});
  CHECK(out[0].data == nhwc.data);
  const auto bytes = ConstantData::from_values(std::span<const float>(nchw.data));
  const auto moved = relayout_bytes(nchw.desc, nhwc.desc, bytes->bytes());
  CHECK(std::memcmp(moved.data(), nhwc.data.data(), moved.size()) == 0);

  // FP16 results are rounded to half.
  std::vector<HostTensor> hin{make_host_tensor(D({1}, DType::FP16), std::vector<float>{1.f}),
                              make_host_tensor(D({1}, DType::FP16), std::vector<float>{1.f / 3.f})};
  out = run_op(OpKind::Add, {}, hin, std::vector{D({1}, DType::FP16)});
  CHECK(out[0].data[0] == round_to_half(1.f + round_to_half(1.f / 3.f)));
}

// -------------------------------------------------------------------- DCE

static void test_dce() {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 8});
  auto unused_in = gb.input("unused_input", Shape{2});
  (void)unused_in;
  std::mt19937 rng(1);
  auto w = add_rand_const(gb, "w", Shape{8, 8}, DType::FP32, rng);
  auto dead_w = add_rand_const(gb, "dead_w", Shape{8, 8}, DType::FP32, rng);
  auto live = gb.relu(gb.matmul(x, w));
  auto dead1 = gb.matmul(x, dead_w);        // dead chain of three nodes
  auto dead2 = gb.relu(dead1);
  (void)gb.softmax(dead2);
  gb.output(live);
  Graph g = std::move(gb).build();
  Graph before = g.clone();
  CHECK(g.num_nodes() == 5);
  run_pass(g, make_dead_code_elimination());
  CHECK(g.num_nodes() == 2 && count_op(g, OpKind::Softmax) == 0);
  CHECK(!g.find_tensor("dead_w").has_value());   // orphan constant removed
  CHECK(g.find_tensor("unused_input").has_value());  // interface input kept
  CHECK(same_outputs(before, g, 1, 0.f));
}

// ------------------------------------------------------- constant folding

static void test_constant_folding() {
  GraphBuilder gb;
  std::mt19937 rng(2);
  auto x = gb.input("x", Shape{4, 8});
  auto w0 = add_rand_const(gb, "w0", Shape{8, 8}, DType::FP32, rng);
  auto w1 = add_rand_const(gb, "w1", Shape{8, 8}, DType::FP32, rng);
  auto b0 = add_rand_const(gb, "b0", Shape{8}, DType::FP32, rng);
  auto b1 = add_rand_const(gb, "b1", Shape{8}, DType::FP32, rng);
  // Weight-only subgraphs: (w0 + w1) and relu(b0 + b1) are computed at compile time.
  auto w = gb.add(w0, w1);
  auto b = gb.relu(gb.add(b0, b1));
  auto y = gb.add(gb.matmul(x, w), b);
  gb.output(y);
  Graph g = std::move(gb).build();
  Graph before = g.clone();
  run_pass(g, make_constant_folding());
  CHECK(count_op(g, OpKind::Add) == 1 && count_op(g, OpKind::ReLU) == 0 && count_op(g, OpKind::MatMul) == 1);
  CHECK(g.find_tensor("add_0:0$folded").has_value());
  CHECK(same_outputs(before, g, 3, 1e-6f));

  // Chained folding: everything constant collapses, but a constant *output* is left as a node.
  GraphBuilder gc;
  auto c0 = add_rand_const(gc, "c0", Shape{3}, DType::FP32, rng);
  auto c1 = gc.relu(gc.add(c0, c0));
  auto xin = gc.input("x", Shape{3});
  gc.output(gc.add(xin, gc.relu(gc.add(c1, c0))));
  gc.output(c1);
  Graph gg = std::move(gc).build();
  Graph gg0 = gg.clone();
  run_pass(gg, make_constant_folding());
  CHECK(count_op(gg, OpKind::Add) == 1);         // only the runtime add(x, ·) remains
  CHECK(count_op(gg, OpKind::ReLU) == 1);        // relu(add(c0,c0)) feeds a graph output -> kept
  CHECK(same_outputs(gg0, gg, 4, 1e-6f));

  // FP16 constants fold with fp16 rounding.
  GraphBuilder gh;
  auto h0 = add_rand_const(gh, "h0", Shape{16}, DType::FP16, rng);
  auto hin = gh.input("x", Shape{16}, DType::FP16);
  gh.output(gh.add(hin, gh.add(h0, h0)));
  Graph gh_g = std::move(gh).build();
  Graph gh_0 = gh_g.clone();
  run_pass(gh_g, make_constant_folding());
  CHECK(count_op(gh_g, OpKind::Add) == 1 && same_outputs(gh_0, gh_g, 5, 0.f));
}

// ----------------------------------------------------------------- fusion

static void test_fusion() {
  std::mt19937 rng(6);
  for (bool swap : {false, true}) {
    Graph g = mlp(rng, swap);
    Graph before = g.clone();
    run_pass(g, make_operator_fusion());
    CHECK(count_op(g, OpKind::FusedMatMulBiasReLU) == 1);
    CHECK(count_op(g, OpKind::ReLU) == 0);
    CHECK(count_op(g, OpKind::MatMul) == 1 && count_op(g, OpKind::Add) == 1);  // 2nd layer: no ReLU
    CHECK(g.num_nodes() == 4);
    CHECK(same_outputs(before, g, 7, 1e-5f));
    const Node& f = g.node(g.tensor(*g.find_tensor("relu_0:0")).producer());
    CHECK(f.op() == OpKind::FusedMatMulBiasReLU && f.inputs().size() == 3);
  }
  // A matmul result that is also a model output cannot be fused away.
  Graph shared = mlp(rng, false, true);
  Graph shared0 = shared.clone();
  run_pass(shared, make_operator_fusion());
  CHECK(count_op(shared, OpKind::FusedMatMulBiasReLU) == 0 && same_outputs(shared0, shared, 8, 0.f));

  // A matmul consumed twice is not fused either.
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 8});
  auto w = add_rand_const(gb, "w", Shape{8, 8}, DType::FP32, rng);
  auto b = add_rand_const(gb, "b", Shape{8}, DType::FP32, rng);
  auto mm = gb.matmul(x, w);
  gb.output(gb.add(gb.relu(gb.add(mm, b)), mm));
  Graph twice = std::move(gb).build();
  run_pass(twice, make_operator_fusion());
  CHECK(count_op(twice, OpKind::FusedMatMulBiasReLU) == 0);
  CHECK(count_op(twice, OpKind::FusedAddReLU) == 1);  // but Add+ReLU still fuses

  // Not a per-column bias ([4,1] varies per row): stays unfused.
  GraphBuilder gr;
  auto xr = gr.input("x", Shape{4, 8});
  auto wr = add_rand_const(gr, "w", Shape{8, 8}, DType::FP32, rng);
  auto br = add_rand_const(gr, "b", Shape{4, 1}, DType::FP32, rng);
  gr.output(gr.relu(gr.add(gr.matmul(xr, wr), br)));
  Graph row = std::move(gr).build();
  Graph row0 = row.clone();
  run_pass(row, make_operator_fusion());
  CHECK(count_op(row, OpKind::FusedMatMulBiasReLU) == 0 && count_op(row, OpKind::FusedAddReLU) == 1);
  CHECK(same_outputs(row0, row, 9, 1e-6f));

  // Residual block tail: Add + ReLU => FusedAddReLU (fp16, broadcasting operand).
  GraphBuilder ga;
  auto a = ga.input("a", Shape{1, 8, 4, 4}, DType::FP16);
  auto c = add_rand_const(ga, "c", Shape{1, 8, 1, 1}, DType::FP16, rng);
  ga.output(ga.relu(ga.add(a, c)));
  Graph resid = std::move(ga).build();
  Graph resid0 = resid.clone();
  run_pass(resid, make_operator_fusion());
  CHECK(resid.num_nodes() == 1 && count_op(resid, OpKind::FusedAddReLU) == 1);
  CHECK(same_outputs(resid0, resid, 10, 0.f));
}

// ----------------------------------------------------------------- layout

static void check_layouts_consistent(const Graph& g) {
  for (NodeId n : g.node_ids())
    for (TensorId t : g.node(n).inputs()) CHECK(g.tensor(t).desc().is_contiguous());
}

static void test_layout() {
  std::mt19937 rng(11);

  // FP16 convs run in NHWC: exactly one transform in and one out; weights re-stored offline.
  Graph g = conv_net(rng, DType::FP16);
  Graph before = g.clone();
  run_pass(g, make_layout_optimization());
  run_pass(g, make_dead_code_elimination());
  CHECK(count_op(g, OpKind::LayoutTransform) == 2);
  for (NodeId n : g.node_ids())
    if (g.node(n).op() == OpKind::Conv2D) {
      CHECK(g.tensor(g.node(n).inputs()[0]).desc().layout == Layout::NHWC);
      CHECK(g.tensor(g.node(n).inputs()[1]).desc().layout == Layout::NHWC);
      CHECK(g.tensor(g.node(n).outputs()[0]).desc().layout == Layout::NHWC);
    }
  CHECK(g.tensor(g.outputs()[0]).desc().layout == Layout::NCHW);
  CHECK(g.find_tensor("w1@NHWC").has_value() && !g.find_tensor("w1").has_value());
  CHECK(g.validate().empty());
  check_layouts_consistent(g);
  CHECK(same_outputs(before, g, 12, 0.f));  // identical arithmetic, only storage differs

  // FP32 convolutions are left alone.
  Graph f32 = conv_net(rng, DType::FP32);
  run_pass(f32, make_layout_optimization());
  CHECK(count_op(f32, OpKind::LayoutTransform) == 0);

  // Channels not divisible by 8 are ineligible.
  GraphBuilder gb;
  auto x = gb.input("x", Shape{1, 3, 8, 8}, DType::FP16);
  auto w = add_rand_const(gb, "w", Shape{8, 3, 3, 3}, DType::FP16, rng);
  gb.output(gb.conv2d(x, w));
  Graph odd = std::move(gb).build();
  run_pass(odd, make_layout_optimization());
  CHECK(count_op(odd, OpKind::LayoutTransform) == 0);

  // A canonical-only consumer (softmax) mid-network forces a transform back, then cancels nothing.
  Graph sm = conv_net(rng, DType::FP16, true);
  Graph sm0 = sm.clone();
  run_pass(sm, make_layout_optimization());
  CHECK(sm.validate().empty() && same_outputs(sm0, sm, 13, 1e-3f));
  CHECK(sm.tensor(sm.node(sm.tensor(sm.outputs()[0]).producer()).inputs()[0]).desc().layout == Layout::NCHW);

  // Transform pairs cancel: NCHW -> NHWC -> NCHW -> (conv wants NHWC) reuses the original.
  GraphBuilder gt;
  auto xt = gt.input("x", Shape{1, 8, 4, 4}, DType::FP16);
  auto to_nhwc = gt.layout_transform(xt, Layout::NHWC);
  auto back = gt.layout_transform(to_nhwc, Layout::NCHW);
  auto wt = add_rand_const(gt, "w", Shape{8, 8, 1, 1}, DType::FP16, rng);
  gt.output(gt.conv2d(back, wt));
  Graph pair = std::move(gt).build();
  Graph pair0 = pair.clone();
  run_pass(pair, make_layout_optimization());
  run_pass(pair, make_dead_code_elimination());
  CHECK(count_op(pair, OpKind::LayoutTransform) == 2);  // in-transform (user's, reused) + output transform
  CHECK(same_outputs(pair0, pair, 14, 0.f));
}

// --------------------------------------------------------------- pipeline

namespace {
// Deliberately corrupts the graph so PassManager's verification must catch it.
class BreakingPass final : public Pass {
 public:
  std::string_view name() const noexcept override { return "breaking-pass"; }
  PassResult run(Graph& g) override {
    const NodeId n = g.node_ids().front();
    g.mutable_tensor(g.node(n).outputs()[0]).set_desc(TensorDesc::make(Shape{7, 7}));  // shape drift
    return {1};
  }
};
class CountingPass final : public Pass {
 public:
  explicit CountingPass(int* runs) : runs_(runs) {}
  std::string_view name() const noexcept override { return "counting"; }
  PassResult run(Graph&) override { ++*runs_; return {*runs_ < 3 ? std::size_t{1} : std::size_t{0}}; }
 private:
  int* runs_;
};
}  // namespace

static void test_pass_manager() {
  std::mt19937 rng(15);
  Graph g = mlp(rng);
  PassManager pm;
  pm.add<BreakingPass>();
  CHECK_THROWS(pm.run(g), "breaking-pass");

  // Fixed-point iteration stops when a full round changes nothing.
  Graph g2 = mlp(rng);
  int runs = 0;
  PassManager loop(PassManager::Options{.verify_after_each_pass = true, .max_iterations = 10});
  loop.add<CountingPass>(&runs);
  const auto reports = loop.run(g2);
  CHECK(runs == 3 && reports.size() == 3);

  // Reports carry node counts.
  Graph g3 = mlp(rng);
  PassManager one;
  one.add(make_operator_fusion());
  const auto r = one.run(g3);
  CHECK(r.size() == 1 && r[0].pass == "operator-fusion" && r[0].nodes_before == 6 && r[0].nodes_after == 4);
}

static void test_optimize_pipeline() {
  std::mt19937 rng(16);
  // MLP with a foldable bias subgraph and a dead branch.
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 16});
  auto w1 = add_rand_const(gb, "w1", Shape{16, 8}, DType::FP32, rng);
  auto b1a = add_rand_const(gb, "b1a", Shape{8}, DType::FP32, rng);
  auto b1b = add_rand_const(gb, "b1b", Shape{8}, DType::FP32, rng);
  auto h = gb.relu(gb.add(gb.matmul(x, w1), gb.add(b1a, b1b)));
  (void)gb.softmax(gb.relu(x));  // dead
  gb.output(h);
  Graph g = std::move(gb).build();
  Graph before = g.clone();
  Graph opt = Compiler::optimize(std::move(g));
  CHECK(opt.num_nodes() == 1 && count_op(opt, OpKind::FusedMatMulBiasReLU) == 1);
  CHECK(opt.validate().empty() && same_outputs(before, opt, 17, 1e-5f));

  // Options switch stages off.
  Graph g2 = mlp(rng);
  const auto n0 = g2.num_nodes();
  OptimizeOptions off{.eliminate_dead_code = false, .fold_constants = false, .fuse_operators = false, .optimize_layout = false};
  Graph same = Compiler::optimize(std::move(g2), off);
  CHECK(same.num_nodes() == n0);
}

// ------------------------------------------------------------------ fuzz

static void test_fuzz_pipeline() {
  int fused = 0, transforms = 0, folded = 0;
  for (unsigned seed = 0; seed < 150; ++seed) {
    for (DType dt : {DType::FP32, DType::FP16}) {
      Graph g = random_model(seed, dt);
      Graph before = g.clone();
      const auto n_before = g.num_nodes();
      Graph opt = Compiler::optimize(std::move(g));
      if (!opt.validate().empty()) { std::printf("    invalid graph, seed %u\n", seed); CHECK(false); return; }
      // fp16 fusion skips intermediate roundings, so allow a looser tolerance there.
      if (!same_outputs(before, opt, seed + 1000, dt == DType::FP16 ? 3e-2f : 1e-4f)) {
        std::printf("    pipeline mismatch: seed %u dtype %s\n%s\n", seed, std::string(to_string(dt)).c_str(), opt.dump().c_str());
        CHECK(false);
        return;
      }
      CHECK(opt.num_nodes() <= n_before + 2 * 20);
      fused += count_op(opt, OpKind::FusedMatMulBiasReLU) + count_op(opt, OpKind::FusedAddReLU);
      transforms += count_op(opt, OpKind::LayoutTransform);
      folded += opt.find_tensor("k0$folded").has_value();
    }
  }
  CHECK(fused > 0 && transforms > 0);
  std::printf("    (300 random models; %d fused ops, %d layout transforms in total)\n", fused, transforms);
  (void)folded;
}

int main() {
  return run_tests({
      {"fp16 conversion", test_half},
      {"reference ops", test_reference_ops},
      {"dead code elimination", test_dce},
      {"constant folding", test_constant_folding},
      {"operator fusion", test_fusion},
      {"layout optimization", test_layout},
      {"pass manager", test_pass_manager},
      {"Compiler::optimize pipeline", test_optimize_pipeline},
      {"fuzz: optimize preserves semantics", test_fuzz_pipeline},
  });
}
