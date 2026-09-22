// End-to-end tests of Compiler::build / Engine, run against the CPU shim: parse/build a
// graph -> optimize -> specialize -> build -> bind device buffers -> forward -> compare with
// the CPU reference interpreter (src/reference), which is independent of the kernel library.
#include <cmath>
#include <random>

#include <cuda_runtime.h>

#include <cutc/compiler.hpp>
#include <cutc/ir/half.hpp>
#include <cutc/ir/specialize.hpp>
#include <cutc/reference/cpu_ops.hpp>
#include <cutc/runtime/benchmark.hpp>
#include <cutc/runtime/cuda_check.hpp>
#include <cutc/runtime/stream.hpp>

#include "test_models.hpp"
#include "test_util.hpp"

using namespace cutc;
using namespace cutc::testing;

// ------------------------------------------------------------------ helpers

class Dev {
 public:
  explicit Dev(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&p_, bytes ? bytes : 1)); }
  ~Dev() { cudaFree(p_); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  [[nodiscard]] void* get() const { return p_; }

 private:
  void* p_ = nullptr;
};

static std::vector<std::byte> encode(const HostTensor& t) {
  const std::size_t es = size_of(t.desc.dtype);
  std::vector<std::byte> bytes(t.data.size() * es);
  for (std::size_t i = 0; i < t.data.size(); ++i) {
    if (t.desc.dtype == DType::FP32) {
      std::memcpy(bytes.data() + i * 4, &t.data[i], 4);
    } else {
      const std::uint16_t h = float_to_half(t.data[i]);
      std::memcpy(bytes.data() + i * 2, &h, 2);
    }
  }
  return bytes;
}
static HostTensor decode(const TensorDesc& desc, std::span<const std::byte> bytes) {
  HostTensor t{desc, std::vector<float>(static_cast<std::size_t>(*desc.shape.num_elements()))};
  for (std::size_t i = 0; i < t.data.size(); ++i) {
    if (desc.dtype == DType::FP32) {
      std::memcpy(&t.data[i], bytes.data() + i * 4, 4);
    } else {
      std::uint16_t h;
      std::memcpy(&h, bytes.data() + i * 2, 2);
      t.data[i] = half_to_float(h);
    }
  }
  return t;
}

// Owns one device buffer per input/output of an Engine, uploads `inputs`, runs one forward
// pass, and returns the downloaded outputs (in Engine::outputs() order).
static std::vector<HostTensor> run_engine(Engine& e, const std::unordered_map<std::string, HostTensor>& inputs) {
  std::vector<std::unique_ptr<Dev>> bufs;
  for (const auto& b : e.inputs()) {
    const auto it = inputs.find(b.name);
    require(it != inputs.end(), "run_engine: missing input '" + b.name + "'");
    bufs.push_back(std::make_unique<Dev>(*b.desc.size_bytes()));
    const auto bytes = encode(it->second);
    CUDA_CHECK(cudaMemcpy(bufs.back()->get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    e.set_input(b.name, bufs.back()->get());
  }
  for (const auto& b : e.outputs()) {
    bufs.push_back(std::make_unique<Dev>(*b.desc.size_bytes()));
    e.set_output(b.name, bufs.back()->get());
  }
  e.forward_async();
  e.synchronize();

  std::vector<HostTensor> out;
  for (std::size_t i = 0; i < e.outputs().size(); ++i) {
    const auto& b = e.outputs()[i];
    std::vector<std::byte> bytes(*b.desc.size_bytes());
    CUDA_CHECK(cudaMemcpy(bytes.data(), bufs[e.inputs().size() + i]->get(), bytes.size(), cudaMemcpyDeviceToHost));
    out.push_back(decode(b.desc, bytes));
  }
  return out;
}

static bool close(const std::vector<HostTensor>& got, const std::vector<HostTensor>& want, float tol) {
  if (got.size() != want.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const auto g = logical_values(got[i]), w = logical_values(want[i]);
    if (g.size() != w.size()) return false;
    for (std::size_t k = 0; k < g.size(); ++k)
      if (!(std::fabs(g[k] - w[k]) <= tol + tol * std::fabs(w[k]))) {
        std::printf("    output %zu[%zu]: got %g want %g\n", i, k, g[k], w[k]);
        return false;
      }
  }
  return true;
}

// -------------------------------------------------------------------- tests

static void test_build_and_run_mlp() {
  std::mt19937 rng(30);
  Graph g = mlp(rng);
  const auto in = random_inputs(g, 31);
  const auto want = evaluate(g, in);

  Graph built = specialize_shapes(Compiler::optimize(g.clone()), {});  // already fully static
  Engine e = Compiler::build(built);
  CHECK(e.inputs().size() == 1 && e.outputs().size() == 1);
  CHECK(e.weight_bytes() > 0 && e.arena_bytes() >= 0);
  const auto got = run_engine(e, in);
  CHECK(close(got, want, 1e-4f));

  // Re-running with new input buffers (rebinding) gives the same result.
  const auto in2 = random_inputs(g, 32);
  const auto want2 = evaluate(g, in2);
  const auto got2 = run_engine(e, in2);
  CHECK(close(got2, want2, 1e-4f));
}

static void test_build_requires_static_shapes() {
  GraphBuilder gb;
  std::mt19937 rng(1);
  auto x = gb.input("x", Shape{kDynamic, 16});
  auto w = add_rand_const(gb, "w", Shape{16, 8}, DType::FP32, rng);
  gb.output(gb.relu(gb.matmul(x, w)));
  Graph g = std::move(gb).build();
  CHECK_THROWS(Compiler::build(g), "dynamic shape");
}

static void test_conv_pipeline_fp16() {
  std::mt19937 rng(33);
  Graph g = conv_net(rng, DType::FP16);
  const auto in = random_inputs(g, 34);
  const auto want = evaluate(g, in);
  Engine e = Compiler::build(Compiler::optimize(g.clone()));  // exercises layout transforms end to end
  const auto got = run_engine(e, in);
  CHECK(close(got, want, 3e-2f));
}

static void test_missing_binding_throws() {
  std::mt19937 rng(35);
  Graph g = mlp(rng);
  Engine e = Compiler::build(Compiler::optimize(g.clone()));
  CHECK_THROWS(e.forward_async(), "is not bound");
}

static void test_fork_independent_arenas() {
  std::mt19937 rng(36);
  Graph g = mlp(rng);
  Engine e = Compiler::build(Compiler::optimize(g.clone()));
  Engine f = e.fork();
  CHECK(f.arena_bytes() == e.arena_bytes() && f.weight_bytes() == e.weight_bytes());
  // Forked engines have independent bindings: forgetting to bind `f` must not see `e`'s buffers.
  const auto in = random_inputs(g, 37);
  const auto want = evaluate(g, in);
  const auto got_e = run_engine(e, in);
  CHECK_THROWS(f.forward_async(), "is not bound");
  const auto got_f = run_engine(f, in);
  CHECK(close(got_e, want, 1e-4f) && close(got_f, want, 1e-4f));
}

static void test_profiling_and_benchmark() {
  std::mt19937 rng(38);
  Graph g = mlp(rng);
  Engine plain = Compiler::build(Compiler::optimize(g.clone()));
  CHECK_THROWS(plain.last_forward_ms(), "enable_profiling");

  BuildOptions opts;
  opts.enable_profiling = true;
  Engine e = Compiler::build(Compiler::optimize(g.clone()), opts);
  const auto in = random_inputs(g, 39);
  (void)run_engine(e, in);
  CHECK(e.last_forward_ms() >= 0.0f);

  Dev dx(*e.inputs()[0].desc.size_bytes());
  Dev dy(*e.outputs()[0].desc.size_bytes());
  const auto bytes = encode(in.at(e.inputs()[0].name));
  CUDA_CHECK(cudaMemcpy(dx.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
  e.set_input(e.inputs()[0].name, dx.get());
  e.set_output(e.outputs()[0].name, dy.get());
  const BenchmarkResult r = benchmark(e, 2, 10);
  CHECK(r.samples_ms.size() == 10);
  CHECK(r.min_ms <= r.median_ms && r.median_ms <= r.max_ms && r.mean_ms >= r.min_ms);
  CHECK(r.device_mean_ms >= 0.0);  // profiling was enabled
}

static void test_custom_stream() {
  std::mt19937 rng(40);
  Graph g = mlp(rng);
  Engine e = Compiler::build(Compiler::optimize(g.clone()));
  Stream s;
  Dev dx(*e.inputs()[0].desc.size_bytes());
  Dev dy(*e.outputs()[0].desc.size_bytes());
  const auto in = random_inputs(g, 41);
  const auto want = evaluate(g, in);
  const auto bytes = encode(in.at(e.inputs()[0].name));
  CUDA_CHECK(cudaMemcpy(dx.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
  e.set_input(e.inputs()[0].name, dx.get());
  e.set_output(e.outputs()[0].name, dy.get());
  e.forward_async(s.get());
  s.synchronize();
  std::vector<std::byte> out_bytes(*e.outputs()[0].desc.size_bytes());
  CUDA_CHECK(cudaMemcpy(out_bytes.data(), dy.get(), out_bytes.size(), cudaMemcpyDeviceToHost));
  CHECK(close({decode(e.outputs()[0].desc, out_bytes)}, want, 1e-4f));
}

// Regression: a Reshape can alias a graph input or output directly (not just an arena
// buffer) -- Engine must mirror set_input/set_output onto that aliasing tensor too.
static void test_reshape_aliases_user_buffers() {
  GraphBuilder gb;
  auto x = gb.input("x", Shape{4, 4});
  auto flat = gb.reshape(x, {16});         // aliases the graph input directly
  auto h = gb.relu(flat);
  auto back = gb.reshape(h, {4, 4});       // ordinary arena alias, for contrast
  gb.output(back);
  Graph g = std::move(gb).build();
  const auto in = random_inputs(g, 50);
  const auto want = evaluate(g, in);
  Engine e = Compiler::build(Compiler::optimize(g.clone()));
  const auto got = run_engine(e, in);
  CHECK(close(got, want, 1e-6f));

  // A model that is *just* a reshape of its input straight to its output.
  GraphBuilder gp;
  auto xp = gp.input("x", Shape{2, 8});
  gp.output(gp.reshape(xp, {16}));
  Graph passthrough = std::move(gp).build();
  const auto in2 = random_inputs(passthrough, 51);
  Engine e2 = Compiler::build(Compiler::optimize(passthrough.clone()));
  const auto got2 = run_engine(e2, in2);
  CHECK(close(got2, evaluate(passthrough, in2), 0.f));
}

static void test_fuzz_engine() {
  int ok = 0;
  for (unsigned seed = 0; seed < 40; ++seed)
    for (DType dt : {DType::FP32, DType::FP16}) {
      Graph g = random_model(seed, dt);
      const auto in = random_inputs(g, seed + 500);
      const auto want = evaluate(g, in);
      Engine e = Compiler::build(Compiler::optimize(g.clone()));
      const auto got = run_engine(e, in);
      if (!close(got, want, dt == DType::FP16 ? 4e-2f : 5e-4f)) {
        std::printf("    engine mismatch: seed %u dtype %s\n", seed, std::string(to_string(dt)).c_str());
        CHECK(false);
        return;
      }
      ++ok;
    }
  CHECK(ok == 80);
  std::printf("    (80 random models built and run end to end through Engine)\n");
}

int main() {
  return run_tests({
      {"build + run: MLP", test_build_and_run_mlp},
      {"build rejects dynamic shapes", test_build_requires_static_shapes},
      {"build + run: fp16 conv pipeline (layout transforms)", test_conv_pipeline_fp16},
      {"forward_async throws on unbound IO", test_missing_binding_throws},
      {"fork(): independent arenas and bindings", test_fork_independent_arenas},
      {"profiling + benchmark harness", test_profiling_and_benchmark},
      {"custom stream", test_custom_stream},
      {"reshape aliasing a graph input/output", test_reshape_aliases_user_buffers},
      {"fuzz: Engine matches the reference", test_fuzz_engine},
  });
}
