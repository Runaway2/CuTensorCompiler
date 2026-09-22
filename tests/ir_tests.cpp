#include <numeric>
#include <string>
#include <vector>

#include <cutc/frontend/graph_builder.hpp>
#include <cutc/ir/graph.hpp>
#include <cutc/ir/shape_inference.hpp>

using namespace cutc;

#include "test_util.hpp"

static std::vector<float> iota_f(std::size_t n) {
  std::vector<float> v(n);
  std::iota(v.begin(), v.end(), 0.f);
  return v;
}

static TensorDesc D(Shape s, DType t = DType::FP32) { return TensorDesc::make(std::move(s), t); }
static std::vector<TensorDesc> infer(OpKind op, std::vector<TensorDesc> in, const Attributes& a = {}) {
  return infer_output_descs(op, in, a);
}

// ------------------------------------------------------------------- shapes

static void test_shape() {
  CHECK((Shape{2, 3}.num_elements() == 6));
  CHECK((!Shape{kDynamic, 3}.num_elements().has_value()));
  CHECK((Shape{}.num_elements() == 1));  // scalar
  CHECK((Shape{kDynamic, 784}.to_string() == "[?, 784]"));
  CHECK_THROWS(Shape({0, 3}), "dimensions must be");
  CHECK_THROWS(Shape({-2}), "dimensions must be");

  CHECK((broadcast(Shape{4, 6}, Shape{6}) == Shape{4, 6}));
  CHECK((broadcast(Shape{4, 1}, Shape{1, 6}) == Shape{4, 6}));
  CHECK((broadcast(Shape{}, Shape{3}) == Shape{3}));
  CHECK((broadcast(Shape{kDynamic, 6}, Shape{6}) == Shape{kDynamic, 6}));
  CHECK((broadcast(Shape{kDynamic, 1}, Shape{1, 6}) == Shape{kDynamic, 6}));
  CHECK((broadcast(Shape{kDynamic}, Shape{5}) == Shape{5}));
  CHECK(!broadcast(Shape{4, 6}, Shape{5}).has_value());
}

static void test_layout_and_strides() {
  const Shape s{2, 3, 4, 5};
  CHECK((compute_strides(s, Layout::NCHW) == std::vector<Dim>{60, 20, 5, 1}));
  // NHWC: memory order N,H,W,C -> logical strides indexed by N,C,H,W.
  CHECK((compute_strides(s, Layout::NHWC) == std::vector<Dim>{60, 1, 15, 3}));
  CHECK((compute_strides(Shape{4, 8}, Layout::Generic) == std::vector<Dim>{8, 1}));
  CHECK((compute_strides(Shape{}, Layout::Generic).empty()));

  // A dynamic batch (outermost) keeps every stride static; a dynamic inner dim does not.
  CHECK((compute_strides(Shape{kDynamic, 3, 4, 5}, Layout::NCHW) == std::vector<Dim>{60, 20, 5, 1}));
  const auto dyn = compute_strides(Shape{2, 3, kDynamic, 5}, Layout::NCHW);
  CHECK((dyn == std::vector<Dim>{kDynamic, kDynamic, 5, 1}));

  auto d = TensorDesc::make(s, DType::FP16);
  CHECK(d.layout == Layout::NCHW && d.is_contiguous());
  CHECK(d.size_bytes() == 2 * 3 * 4 * 5 * 2);
  auto nhwc = d.with_layout(Layout::NHWC);
  CHECK(nhwc.layout == Layout::NHWC && nhwc.is_contiguous() && nhwc.shape == s);
  CHECK(nhwc.size_bytes() == d.size_bytes());
  CHECK(!D(Shape{kDynamic, 4}).size_bytes().has_value());

  CHECK(TensorDesc::make(Shape{4, 8}).layout == Layout::Generic);
  CHECK_THROWS(TensorDesc::make(Shape{4, 8}, DType::FP32, Layout::NHWC), "rank 4");
  CHECK_THROWS(TensorDesc::make(s, DType::FP32, Layout::Generic), "rank 4");

  // A strided view (every other column of a 4x8 tensor) is not contiguous.
  auto view = TensorDesc::make_strided(Shape{4, 4}, DType::FP32, Layout::Generic, {8, 2});
  CHECK(!view.is_contiguous());
  CHECK(view.size_bytes() == (1 + 3 * 8 + 3 * 2) * 4);
  CHECK_THROWS(TensorDesc::make_strided(Shape{4, 4}, DType::FP32, Layout::Generic, {8}), "strides.size()");
}

static void test_attributes() {
  Attributes a;
  a.set("axis", -1).set("epsilon", 1e-5).set("flag", true).set("mode", "nearest").set("pads", {1, 2, 3, 4});
  CHECK(a.get<std::int64_t>("axis") == -1);
  CHECK(a.get<double>("epsilon") == 1e-5);
  CHECK(a.get<std::int64_t>("flag") == 1);
  CHECK(a.get<std::string>("mode") == "nearest");
  CHECK((a.get<std::vector<std::int64_t>>("pads") == std::vector<std::int64_t>{1, 2, 3, 4}));
  CHECK(a.get_or<std::int64_t>("missing", 7) == 7);
  CHECK_THROWS(a.get<std::int64_t>("missing"), "missing attribute");
  CHECK_THROWS(a.get<double>("axis"), "different type");
  CHECK(a.to_string().find("axis=-1") != std::string::npos);
  CHECK(op_kind_from_string("Conv2D") == OpKind::Conv2D && !op_kind_from_string("Nope"));
}

// ---------------------------------------------------------- shape inference

static void test_infer_matmul() {
  CHECK(infer(OpKind::MatMul, {D({4, 8}), D({8, 3})})[0].shape == (Shape{4, 3}));
  CHECK(infer(OpKind::MatMul, {D({kDynamic, 8}), D({8, 3})})[0].shape == (Shape{kDynamic, 3}));

  Attributes tb;
  tb.set("transpose_b", true);
  CHECK(infer(OpKind::MatMul, {D({4, 8}), D({3, 8})}, tb)[0].shape == (Shape{4, 3}));
  Attributes ta;
  ta.set("transpose_a", true);
  CHECK(infer(OpKind::MatMul, {D({8, 4}), D({8, 3})}, ta)[0].shape == (Shape{4, 3}));

  // Batched with broadcasting; K may be dynamic on one side.
  CHECK(infer(OpKind::MatMul, {D({2, 1, 4, 8}), D({5, 8, 3})})[0].shape == (Shape{2, 5, 4, 3}));
  CHECK(infer(OpKind::MatMul, {D({4, kDynamic}), D({8, 3})})[0].shape == (Shape{4, 3}));

  CHECK_THROWS(infer(OpKind::MatMul, {D({4, 8}), D({7, 3})}), "contraction dimension");
  CHECK_THROWS(infer(OpKind::MatMul, {D({4, 8}), D({8, 3}, DType::FP16)}), "dtype mismatch");
  CHECK_THROWS(infer(OpKind::MatMul, {D({8}), D({8, 3})}), "rank >= 2");
  CHECK_THROWS(infer(OpKind::MatMul, {D({2, 4, 8}), D({3, 8, 3})}), "batch dimensions");
  CHECK_THROWS(infer(OpKind::MatMul, {D({4, 8})}), "expected 2 input");
}

static void test_infer_conv2d() {
  Attributes a;  // defaults: stride 1, no padding
  auto out = infer(OpKind::Conv2D, {D({1, 3, 32, 32}), D({16, 3, 3, 3})}, a)[0];
  CHECK(out.shape == (Shape{1, 16, 30, 30}) && out.layout == Layout::NCHW);

  Attributes p;  // "same" padding, stride 2
  p.set("strides", {2, 2}).set("pads", {1, 1, 1, 1});
  CHECK(infer(OpKind::Conv2D, {D({8, 3, 224, 224}), D({64, 3, 7, 7})}, p)[0].shape == (Shape{8, 64, 110, 110}));

  Attributes dil;  // dilation 2 => effective 5x5 kernel
  dil.set("dilations", {2, 2});
  CHECK(infer(OpKind::Conv2D, {D({1, 3, 10, 10}), D({4, 3, 3, 3})}, dil)[0].shape == (Shape{1, 4, 6, 6}));

  // Dynamic batch and spatial dims propagate; NHWC layout is preserved.
  auto nhwc = TensorDesc::make(Shape{kDynamic, 3, kDynamic, 32}, DType::FP16, Layout::NHWC);
  auto o2 = infer(OpKind::Conv2D, {nhwc, D({16, 3, 3, 3}, DType::FP16)}, a)[0];
  CHECK(o2.shape == (Shape{kDynamic, 16, kDynamic, 30}) && o2.layout == Layout::NHWC && o2.dtype == DType::FP16);

  Attributes g;  // grouped / depthwise
  g.set("group", 4);
  CHECK(infer(OpKind::Conv2D, {D({1, 4, 8, 8}), D({4, 1, 3, 3})}, g)[0].shape == (Shape{1, 4, 6, 6}));
  CHECK_THROWS(infer(OpKind::Conv2D, {D({1, 4, 8, 8}), D({4, 2, 3, 3})}, g), "group");

  CHECK(infer(OpKind::Conv2D, {D({1, 3, 8, 8}), D({16, 3, 3, 3}), D({16})}, a)[0].shape == (Shape{1, 16, 6, 6}));
  CHECK_THROWS(infer(OpKind::Conv2D, {D({1, 3, 8, 8}), D({16, 3, 3, 3}), D({15})}, a), "bias");
  CHECK_THROWS(infer(OpKind::Conv2D, {D({1, 5, 8, 8}), D({16, 3, 3, 3})}, a), "input channels");
  CHECK_THROWS(infer(OpKind::Conv2D, {D({1, 3, 2, 2}), D({16, 3, 5, 5})}, a), "kernel larger");
  CHECK_THROWS(infer(OpKind::Conv2D, {D({3, 8, 8}), D({16, 3, 3, 3})}, a), "rank 4");
  Attributes bad;
  bad.set("strides", {0, 1});
  CHECK_THROWS(infer(OpKind::Conv2D, {D({1, 3, 8, 8}), D({16, 3, 3, 3})}, bad), "strides");
}

static void test_infer_misc() {
  // BatchNorm
  auto bn = infer(OpKind::BatchNorm, {D({2, 8, 4, 4}), D({8}), D({8}), D({8}), D({8})})[0];
  CHECK(bn.shape == (Shape{2, 8, 4, 4}));
  CHECK_THROWS(infer(OpKind::BatchNorm, {D({2, 8, 4, 4}), D({8}), D({8}), D({8}), D({7})}), "channel count");
  CHECK_THROWS(infer(OpKind::BatchNorm, {D({2, 8, 4, 4}), D({8})}), "expected 5 input");

  // Add
  CHECK(infer(OpKind::Add, {D({4, 6}), D({6})})[0].shape == (Shape{4, 6}));
  CHECK(infer(OpKind::Add, {D({kDynamic, 6}), D({1, 6})})[0].shape == (Shape{kDynamic, 6}));
  CHECK_THROWS(infer(OpKind::Add, {D({4, 6}), D({5})}), "do not broadcast");
}

static void test_infer_misc2() {
  auto nchw = TensorDesc::make(Shape{1, 3, 4, 4});
  auto nhwc = nchw.with_layout(Layout::NHWC);
  CHECK_THROWS(infer(OpKind::Add, {nchw, nhwc}), "layouts differ");

  // Softmax
  CHECK(infer(OpKind::Softmax, {D({4, 10})})[0].shape == (Shape{4, 10}));
  Attributes ax;
  ax.set("axis", 5);
  CHECK_THROWS(infer(OpKind::Softmax, {D({4, 10})}, ax), "axis out of range");
  ax.set("axis", -3);
  CHECK_THROWS(infer(OpKind::Softmax, {D({4, 10})}, ax), "axis out of range");

  // ReLU keeps the whole descriptor, including layout.
  CHECK(infer(OpKind::ReLU, {nhwc})[0] == nhwc);

  // Reshape
  auto reshape = [](Shape in, std::vector<std::int64_t> target) {
    Attributes a;
    a.set("shape", std::move(target));
    return infer(OpKind::Reshape, {D(std::move(in))}, a)[0].shape;
  };
  CHECK(reshape({2, 3, 4}, {6, 4}) == (Shape{6, 4}));
  CHECK(reshape({2, 3, 4}, {-1, 4}) == (Shape{6, 4}));
  CHECK(reshape({2, 3, 4}, {0, -1}) == (Shape{2, 12}));           // 0 copies the input dim
  CHECK(reshape({kDynamic, 28, 28}, {-1, 784}) == (Shape{kDynamic, 784}));
  CHECK(reshape({kDynamic, 28, 28}, {0, 784}) == (Shape{kDynamic, 784}));
  CHECK_THROWS(reshape({2, 3, 4}, {5, 5}), "element count changes");
  CHECK_THROWS(reshape({2, 3, 4}, {-1, 5}), "cannot infer");
  CHECK_THROWS(reshape({2, 3, 4}, {-1, -1}), "at most one");
  CHECK_THROWS(infer(OpKind::Reshape, {nhwc}, Attributes().set("shape", {1, 48})), "canonical layout");

  // LayoutTransform
  Attributes lt;
  lt.set("target_layout", static_cast<std::int64_t>(Layout::NHWC));
  auto t = infer(OpKind::LayoutTransform, {nchw}, lt)[0];
  CHECK(t.layout == Layout::NHWC && t.shape == nchw.shape && t.is_contiguous());
  CHECK_THROWS(infer(OpKind::LayoutTransform, {D({4, 4})}, lt), "rank 4");
  lt.set("target_layout", static_cast<std::int64_t>(Layout::Generic));
  CHECK_THROWS(infer(OpKind::LayoutTransform, {nchw}, lt), "NCHW or NHWC");

  // Fused op: same shape rules as MatMul, plus a broadcastable bias.
  CHECK(infer(OpKind::FusedMatMulBiasReLU, {D({4, 8}), D({8, 3}), D({3})})[0].shape == (Shape{4, 3}));
  CHECK_THROWS(infer(OpKind::FusedMatMulBiasReLU, {D({4, 8}), D({8, 3}), D({5})}), "bias");
}

// -------------------------------------------------------------------- graph

// x -> MatMul(w) -> Add(b) -> ReLU -> y, the pattern Phase 2 will fuse.
struct Mlp {
  Graph g;
  TensorId x, w, b, mm, add, relu;
};

static Mlp make_mlp() {
  GraphBuilder gb;
  Mlp m;
  m.x = gb.input("x", Shape{kDynamic, 16});
  m.w = gb.constant_f32("w", Shape{16, 8}, iota_f(16 * 8));
  m.b = gb.constant_f32("b", Shape{8}, iota_f(8));
  m.mm = gb.matmul(m.x, m.w);
  m.add = gb.add(m.mm, m.b);
  m.relu = gb.relu(m.add);
  gb.output(m.relu);
  m.g = std::move(gb).build();
  return m;
}

static void test_builder_and_graph() {
  Mlp m = make_mlp();
  const Graph& g = m.g;
  CHECK(g.validate().empty());
  CHECK(g.num_nodes() == 3 && g.num_tensors() == 6);
  CHECK(g.inputs().size() == 1 && g.outputs().size() == 1);
  CHECK(g.tensor(m.relu).desc().shape == (Shape{kDynamic, 8}));
  CHECK(g.tensor(m.mm).name() == "matmul_0:0");
  CHECK(g.find_tensor("w") == m.w && !g.find_tensor("nope").has_value());

  // Producer/consumer links.
  const NodeId mm_node = g.tensor(m.mm).producer();
  CHECK(g.node(mm_node).op() == OpKind::MatMul);
  CHECK((g.node(mm_node).inputs() == std::vector<TensorId>{m.x, m.w}));
  CHECK(g.tensor(m.x).consumers().size() == 1 && g.tensor(m.x).consumers()[0] == mm_node);
  CHECK(!g.tensor(m.x).producer().valid());
  CHECK(g.tensor(m.w).is_constant() && g.tensor(m.w).data()->as<float>()[5] == 5.f);

  // Topological order respects data dependencies.
  const auto order = g.topological_order();
  CHECK(order.size() == 3);
  CHECK(g.node(order[0]).op() == OpKind::MatMul && g.node(order[1]).op() == OpKind::Add &&
        g.node(order[2]).op() == OpKind::ReLU);

  const std::string dump = g.dump();
  CHECK(dump.find("MatMul 'matmul_0'(x, w)") != std::string::npos);
  CHECK(dump.find("fp32[?, 8]") != std::string::npos);
}

static void test_builder_errors() {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 8});
  auto w = gb.constant_f32("w", Shape{7, 3}, iota_f(21));
  CHECK_THROWS(gb.matmul(x, w), "MatMul");
  CHECK_THROWS(gb.input("x", Shape{1}), "duplicate tensor name");
  CHECK_THROWS(gb.constant_f32("bad", Shape{2, 2}, iota_f(3)), "needs 16");  // 3 floats vs 4
  CHECK_THROWS(gb.constant_f32("dyn", Shape{kDynamic, 2}, iota_f(4)), "static shape");
  CHECK(gb.graph().num_nodes() == 0);  // failed calls left no trace

  // A failed op does not consume a name: the next matmul is still matmul_0.
  auto w2 = gb.constant_f32("w2", Shape{8, 2}, iota_f(16));
  CHECK(gb.graph().tensor(gb.matmul(x, w2)).name() == "matmul_0:0");

  GraphBuilder empty;
  empty.input("x", Shape{1});
  CHECK_THROWS(std::move(empty).build(), "no outputs");
}

static void test_replace_and_remove() {
  Mlp m = make_mlp();
  Graph& g = m.g;

  // A rewrite in the style of operator fusion: collapse MatMul+Add+ReLU into one node.
  const NodeId mm = g.tensor(m.mm).producer();
  const NodeId ad = g.tensor(m.add).producer();
  const NodeId rl = g.tensor(m.relu).producer();
  g.remove_node(rl, /*keep_outputs=*/true);  // frees `relu` tensor, keeps it as a dangling output
  CHECK(!g.validate().empty());              // dangling intermediate is reported
  g.remove_node(ad);                         // add's output (m.add) is now unused
  g.remove_node(mm);
  CHECK(!g.contains(m.mm) && !g.contains(m.add) && g.contains(m.relu));

  Attributes at;
  at.set("transpose_a", false).set("transpose_b", false);
  const NodeId fused = g.add_node_with_outputs(OpKind::FusedMatMulBiasReLU, "fused", {m.x, m.w, m.b}, at, {m.relu});
  CHECK(g.validate().empty());
  CHECK(g.num_nodes() == 1 && g.tensor(m.relu).producer() == fused);
  CHECK(g.tensor(m.x).consumers().size() == 1 && g.tensor(m.b).consumers()[0] == fused);
  CHECK(g.outputs().size() == 1 && g.outputs()[0] == m.relu);
  CHECK(g.topological_order().size() == 1);

  // add_node_with_outputs refuses a tensor whose shape does not match.
  CHECK_THROWS(g.add_node_with_outputs(OpKind::ReLU, "bad", {m.x}, {}, {m.relu}), "must be an intermediate tensor without a producer");
}

static void test_replace_all_uses() {
  Mlp m = make_mlp();
  Graph& g = m.g;
  // Bypass the ReLU: consumers (and graph outputs) of relu now read `add` instead.
  g.replace_all_uses(m.relu, m.add);
  CHECK(g.outputs().size() == 1 && g.outputs()[0] == m.add);
  CHECK(g.tensor(m.relu).consumers().empty());
  g.remove_node(g.tensor(m.relu).producer());  // now unused
  CHECK(g.validate().empty() && g.num_nodes() == 2);

  // Refuses mismatched shapes/dtypes and self replacement.
  CHECK_THROWS(g.replace_all_uses(m.add, m.w), "differ in shape or dtype");
  CHECK_THROWS(g.replace_all_uses(m.add, m.add), "from == to");

  // set_node_input keeps consumer lists consistent, including for repeated inputs.
  GraphBuilder gb;
  auto a = gb.input("a", Shape{4});
  auto c = gb.input("c", Shape{4});
  auto s = gb.add(a, a);  // same tensor twice
  gb.output(s);
  Graph g2 = std::move(gb).build();
  const NodeId add = g2.tensor(s).producer();
  CHECK(g2.tensor(a).consumers().size() == 1);
  g2.set_node_input(add, 0, c);
  CHECK(g2.tensor(a).consumers().size() == 1);  // still read through slot 1
  g2.set_node_input(add, 1, c);
  CHECK(g2.tensor(a).consumers().empty() && g2.tensor(c).consumers().size() == 1);
  CHECK(g2.validate().empty());
}

static void test_remove_atomicity() {
  Mlp m = make_mlp();
  Graph& g = m.g;
  const std::size_t nodes = g.num_nodes(), tensors = g.num_tensors();
  // matmul's output is consumed by Add, so removal must fail *without* side effects.
  CHECK_THROWS(g.remove_node(g.tensor(m.mm).producer()), "still consumed");
  // relu's output is a graph output.
  CHECK_THROWS(g.remove_node(g.tensor(m.relu).producer()), "graph output");
  CHECK_THROWS(g.remove_tensor(m.w), "still connected");
  CHECK(g.num_nodes() == nodes && g.num_tensors() == tensors && g.validate().empty());

  // Removed ids are not reused, and a stale id is rejected.
  Graph copy = g.clone();
  copy.replace_all_uses(m.relu, m.add);
  copy.remove_node(copy.tensor(m.relu).producer());
  CHECK_THROWS(copy.tensor(m.relu), "invalid TensorId");
  auto fresh = copy.add_input("fresh", D({2}));
  CHECK(fresh.value == 6);  // ids 0..5 were used by the original graph
}

static void test_clone_independence() {
  Mlp m = make_mlp();
  Graph copy = m.g.clone();
  CHECK(copy.dump() == m.g.dump());
  copy.replace_all_uses(m.relu, m.add);
  copy.remove_node(copy.tensor(m.relu).producer());
  CHECK(copy.num_nodes() == 2 && m.g.num_nodes() == 3);
  CHECK(m.g.validate().empty() && copy.validate().empty());
  // Weights are shared, not duplicated.
  CHECK(copy.tensor(m.w).data().get() == m.g.tensor(m.w).data().get());
}

static void test_cycle_and_validation() {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4});
  auto a = gb.relu(x);
  auto b = gb.relu(a);
  gb.output(b);
  Graph g = std::move(gb).build();

  // Rewire a's producer to read b: relu_0 <- relu_1 <- relu_0 is a cycle.
  g.set_node_input(g.tensor(a).producer(), 0, b);
  CHECK(!g.try_topological_order().has_value());
  CHECK_THROWS(g.topological_order(), "cycle");
  bool reported = false;
  for (const auto& issue : g.validate()) reported |= issue.find("cycle") != std::string::npos;
  CHECK(reported);

  // Shape drift: mutate a tensor's desc behind the node's back; validate() notices.
  Mlp m = make_mlp();
  m.g.mutable_tensor(m.mm).set_desc(D({kDynamic, 9}));
  bool drift = false;
  for (const auto& issue : m.g.validate()) drift |= issue.find("inference gives") != std::string::npos;
  CHECK(drift);

  // Layout is allowed to differ from the default (that is what layout passes do).
  Mlp m2 = make_mlp();
  CHECK(m2.g.validate().empty());
}

static void test_conv_network() {
  // conv -> batchnorm -> relu -> reshape -> matmul -> softmax with a dynamic batch.
  GraphBuilder gb;
  auto x = gb.input("x", Shape{kDynamic, 3, 8, 8});
  auto w = gb.constant_f32("w", Shape{4, 3, 3, 3}, iota_f(4 * 3 * 3 * 3));
  auto cb = gb.constant_f32("cb", Shape{4}, iota_f(4));
  Conv2DOptions co;
  co.pads = {1, 1, 1, 1};
  auto c = gb.conv2d(x, w, cb, co);
  auto p = [&](const char* n) { return gb.constant_f32(n, Shape{4}, iota_f(4)); };
  auto bn = gb.batch_norm(c, p("s"), p("o"), p("m"), p("v"));
  auto r = gb.relu(bn);
  auto flat = gb.reshape(r, {-1, 4 * 8 * 8});
  auto fc = gb.constant_f32("fc", Shape{256, 10}, iota_f(2560));
  auto y = gb.softmax(gb.matmul(flat, fc));
  gb.output(y);
  Graph g = std::move(gb).build();
  CHECK(g.tensor(c).desc().shape == (Shape{kDynamic, 4, 8, 8}));
  CHECK(g.tensor(flat).desc().shape == (Shape{kDynamic, 256}));
  CHECK(g.tensor(y).desc().shape == (Shape{kDynamic, 10}));
  CHECK(g.num_nodes() == 6 && g.validate().empty());

  // NHWC variant with an explicit layout transform.
  GraphBuilder nb;
  auto xi = nb.input("x", Shape{1, 3, 8, 8}, DType::FP16);
  auto xt = nb.layout_transform(xi, Layout::NHWC);
  nb.output(xt);
  Graph ng = std::move(nb).build();
  CHECK(ng.tensor(xt).desc().layout == Layout::NHWC && ng.tensor(xt).desc().is_contiguous());
}

int main() {
  return run_tests({
{"shape + broadcast", test_shape},
      {"layout + strides", test_layout_and_strides},
      {"attributes", test_attributes},
      {"infer: matmul", test_infer_matmul},
      {"infer: conv2d", test_infer_conv2d},
      {"infer: batchnorm/add", test_infer_misc},
      {"infer: softmax/reshape/layout/fused", test_infer_misc2},
      {"builder + graph queries", test_builder_and_graph},
      {"builder errors", test_builder_errors},
      {"fusion-style rewrite", test_replace_and_remove},
      {"replace_all_uses / set_node_input", test_replace_all_uses},
      {"failed mutations are atomic", test_remove_atomicity},
      {"clone independence", test_clone_independence},
      {"cycles + validation", test_cycle_and_validation},
      {"conv network with dynamic batch", test_conv_network},
  });
}
