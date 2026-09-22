#include <algorithm>
#include <random>

#include <cutc/ir/specialize.hpp>
#include <cutc/runtime/memory_planner.hpp>

#include "test_models.hpp"
#include "test_util.hpp"

using namespace cutc;
using namespace cutc::testing;

static bool no_conflicts(const std::vector<BufferRequest>& r, const OffsetAssignment& a, std::size_t align) {
  for (std::size_t i = 0; i < r.size(); ++i) {
    if (a.offsets[i] % align != 0) return false;
    for (std::size_t j = i + 1; j < r.size(); ++j) {
      const bool time = r[i].first <= r[j].last && r[j].first <= r[i].last;
      const std::size_t hi_i = a.offsets[i] + (r[i].size + align - 1) / align * align;
      const std::size_t hi_j = a.offsets[j] + (r[j].size + align - 1) / align * align;
      if (time && a.offsets[i] < hi_j && a.offsets[j] < hi_i) return false;
    }
  }
  return true;
}

static void test_assign_offsets() {
  // Ping-pong: a chain t0 -> t1 -> t2 -> t3 where each tensor lives for two steps needs only 2 buffers.
  std::vector<BufferRequest> chain{{1024, 0, 1}, {1024, 1, 2}, {1024, 2, 3}, {1024, 3, 4}};
  auto a = assign_offsets(chain, 256);
  CHECK(a.total == 2048 && no_conflicts(chain, a, 256));

  // A small long-lived buffer forces the big ones around it, but short ones tuck into gaps.
  std::vector<BufferRequest> mix{{4096, 0, 1}, {512, 0, 5}, {4096, 2, 3}, {1024, 4, 5}};
  a = assign_offsets(mix, 256);
  CHECK(no_conflicts(mix, a, 256) && a.total == 4096 + 512);

  // Disjoint lifetimes all share offset 0.
  std::vector<BufferRequest> seq{{100, 0, 0}, {200, 1, 1}, {300, 2, 2}};
  a = assign_offsets(seq, 64);
  CHECK(a.total == 320 && a.offsets[0] == 0 && a.offsets[1] == 0 && a.offsets[2] == 0);

  CHECK_THROWS(assign_offsets(seq, 100), "power of two");
  CHECK(assign_offsets({}, 256).total == 0);

  // Random lifetimes: never overlapping in space+time, never worse than no sharing, never below the live-set bound.
  std::mt19937 rng(21);
  for (int iter = 0; iter < 500; ++iter) {
    std::vector<BufferRequest> r(1 + rng() % 40);
    std::size_t naive = 0;
    for (auto& b : r) {
      b.size = 1 + rng() % 5000;
      b.first = rng() % 30;
      b.last = b.first + rng() % 8;
      naive += (b.size + 255) / 256 * 256;
    }
    const auto asg = assign_offsets(r, 256);
    std::size_t bound = 0;
    for (std::size_t s = 0; s < 40; ++s) {
      std::size_t live = 0;
      for (const auto& b : r)
        if (b.first <= s && s <= b.last) live += (b.size + 255) / 256 * 256;
      bound = std::max(bound, live);
    }
    if (!no_conflicts(r, asg, 256) || asg.total > naive || asg.total < bound) {
      std::printf("    offset solver failed at iteration %d\n", iter);
      CHECK(false);
      return;
    }
  }
}

static void test_plan_mlp() {
  std::mt19937 rng(22);
  Graph g = mlp(rng);
  const MemoryPlan plan = plan_memory(g);
  CHECK(verify_plan(g, plan).empty());
  CHECK(plan.schedule.size() == g.num_nodes());
  CHECK(plan.arena_bytes >= plan.lower_bound_bytes && plan.arena_bytes <= plan.naive_bytes);
  CHECK(plan.weights_bytes > 0 && plan.weights_bytes % plan.alignment == 0);

  // Kinds: input -> UserInput, constants -> Weights, model output -> UserOutput, rest -> Arena.
  CHECK(plan.of(*g.find_tensor("x")).kind == StorageKind::UserInput);
  CHECK(plan.of(*g.find_tensor("w1")).kind == StorageKind::Weights);
  CHECK(plan.of(g.outputs()[0]).kind == StorageKind::UserOutput);
  CHECK(plan.of(*g.find_tensor("matmul_0:0")).kind == StorageKind::Arena);
  // Constant offsets are distinct and increasing.
  CHECK(plan.of(*g.find_tensor("w1")).offset < plan.of(*g.find_tensor("b1")).offset);
  CHECK(plan.summary().find("arena") != std::string::npos);
}

static void test_plan_chain_reuse() {
  // 8 same-sized matmuls in a row: only two activation buffers are ever needed.
  GraphBuilder gb;
  std::mt19937 rng(23);
  auto x = gb.input("x", Shape{32, 64});
  auto w = add_rand_const(gb, "w", Shape{64, 64}, DType::FP32, rng);
  auto h = x;
  for (int i = 0; i < 8; ++i) h = gb.matmul(h, w);
  gb.output(h);
  Graph g = std::move(gb).build();
  const MemoryPlan plan = plan_memory(g);
  const std::size_t one = 32 * 64 * 4;  // 8 KiB, already 256-aligned
  CHECK(verify_plan(g, plan).empty());
  CHECK(plan.arena_bytes == 2 * one);   // 7 intermediates share two slots
  CHECK(plan.naive_bytes == 7 * one);
}

static void test_reshape_alias() {
  std::mt19937 rng(24);
  GraphBuilder c;
  auto cx = c.input("x", Shape{2, 8, 4, 4});
  auto ca = c.relu(cx);
  auto cflat = c.reshape(ca, {0, -1});
  auto cw = add_rand_const(c, "w", Shape{128, 16}, DType::FP32, rng);
  auto cm = c.matmul(cflat, cw);
  auto ca2 = c.relu(ca);                          // `ca` is read again *after* the reshape's consumer
  auto cflat2 = c.reshape(ca2, {2, 128});         // model output reshape is never aliased
  c.output(c.softmax(cm));
  c.output(cflat2);
  Graph cg = std::move(c).build();

  const MemoryPlan plan = plan_memory(cg);
  CHECK(verify_plan(cg, plan).empty());
  CHECK(plan.aliased_tensors == 1);
  const auto& pa = plan.of(*cg.find_tensor("relu_0:0"));
  const auto& pf = plan.of(*cg.find_tensor("reshape_0:0"));
  CHECK(pa.kind == StorageKind::Arena && pf.kind == StorageKind::Arena && pa.offset == pf.offset);
  CHECK(plan.of(cg.outputs()[1]).kind == StorageKind::UserOutput);

  // Aliasing disabled: distinct storage, more memory.
  PlanOptions off;
  off.alias_reshape = false;
  const MemoryPlan copy_plan = plan_memory(cg, off);
  CHECK(copy_plan.aliased_tensors == 0 && verify_plan(cg, copy_plan).empty());
  CHECK(copy_plan.naive_bytes > plan.naive_bytes);

  // A reshape of a graph input aliases the user's buffer.
  GraphBuilder d;
  auto dx = d.input("x", Shape{4, 4});
  auto dr = d.reshape(dx, {16});
  d.output(d.relu(dr));
  Graph dg = std::move(d).build();
  const MemoryPlan dp = plan_memory(dg);
  CHECK(dp.of(*dg.find_tensor("reshape_0:0")).kind == StorageKind::UserInput && dp.arena_bytes == 0);
}

static void test_dynamic_and_specialize() {
  GraphBuilder gb;
  std::mt19937 rng(25);
  auto x = gb.input("x", Shape{kDynamic, 16});
  auto w = add_rand_const(gb, "w", Shape{16, 8}, DType::FP32, rng);
  gb.output(gb.relu(gb.matmul(x, w)));
  Graph g = std::move(gb).build();
  CHECK_THROWS(plan_memory(g), "dynamic shape");

  const Graph s = specialize_shapes(g, {{"x", Shape{32, 16}}});
  CHECK(s.validate().empty());
  CHECK(s.tensor(s.outputs()[0]).desc().shape == (Shape{32, 8}));
  CHECK(g.tensor(g.outputs()[0]).desc().shape == (Shape{kDynamic, 8}));  // original untouched
  const MemoryPlan plan = plan_memory(s);
  CHECK(verify_plan(s, plan).empty() && plan.arena_bytes == 32 * 8 * 4);  // just the matmul result; relu writes the user's buffer

  CHECK_THROWS(specialize_shapes(g, {{"x", Shape{32, 15}}}), "fixed to 16");
  CHECK_THROWS(specialize_shapes(g, {{"nope", Shape{1, 16}}}), "not a graph input");
  CHECK_THROWS(specialize_shapes(g, {{"x", Shape{16}}}), "rank mismatch");

  // Reshape with 0/-1 re-infers under a concrete batch.
  GraphBuilder r;
  auto rx = r.input("x", Shape{kDynamic, 3, 4, 4});
  r.output(r.reshape(rx, {0, -1}));
  const Graph rs = specialize_shapes(std::move(r).build(), {{"x", Shape{5, 3, 4, 4}}});
  CHECK(rs.tensor(rs.outputs()[0]).desc().shape == (Shape{5, 48}));
}

static void test_verify_catches_corruption() {
  std::mt19937 rng(26);
  Graph g = mlp(rng);
  MemoryPlan plan = plan_memory(g);
  CHECK(verify_plan(g, plan).empty());

  // Force two simultaneously-live activations onto the same bytes.
  const TensorId mm = *g.find_tensor("matmul_0:0"), ad = *g.find_tensor("add_0:0");
  MemoryPlan bad = plan;
  bad.placement[ad.value]->offset = bad.placement[mm.value]->offset;
  bool caught = false;
  for (const auto& i : verify_plan(g, bad)) caught |= i.find("overlap in memory") != std::string::npos;
  CHECK(caught);

  MemoryPlan unaligned = plan;
  unaligned.placement[mm.value]->offset += 4;
  CHECK(!verify_plan(g, unaligned).empty());
  MemoryPlan missing = plan;
  missing.placement[mm.value].reset();
  CHECK(!verify_plan(g, missing).empty());
}

static void test_plan_fuzz() {
  std::size_t saved = 0, naive = 0;
  int aliased = 0;
  for (unsigned seed = 0; seed < 150; ++seed)
    for (DType dt : {DType::FP32, DType::FP16}) {
      Graph g = Compiler::optimize(random_model(seed, dt));
      const MemoryPlan plan = plan_memory(g);
      const auto issues = verify_plan(g, plan);
      if (!issues.empty() || plan.arena_bytes > plan.naive_bytes || plan.arena_bytes < plan.lower_bound_bytes) {
        std::printf("    plan invalid for seed %u: %s\n", seed, issues.empty() ? "size bounds" : issues[0].c_str());
        CHECK(false);
        return;
      }
      saved += plan.naive_bytes - plan.arena_bytes;
      naive += plan.naive_bytes;
      aliased += static_cast<int>(plan.aliased_tensors);
    }
  CHECK(saved > 0 && aliased > 0);
  std::printf("    (300 random models: overlap saved %.0f%% of activation memory; %d aliased reshapes)\n",
              100.0 * static_cast<double>(saved) / static_cast<double>(naive), aliased);
}

int main() {
  return run_tests({
      {"offset solver", test_assign_offsets},
      {"plan: MLP placement kinds", test_plan_mlp},
      {"plan: chain reuses two buffers", test_plan_chain_reuse},
      {"plan: reshape aliasing", test_reshape_alias},
      {"dynamic shapes + specialization", test_dynamic_and_specialize},
      {"verifier catches corrupt plans", test_verify_catches_corruption},
      {"fuzz: plans are valid", test_plan_fuzz},
  });
}
