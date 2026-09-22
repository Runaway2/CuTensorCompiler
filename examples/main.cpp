// End-to-end demo: build a small CNN with GraphBuilder, compile it, run it, and profile it.
//
//   build/cutc_demo                 # real CUDA build: runs on the first CUDA device
//   build/cutc_demo                 # CUTC_CUDA_SHIM build: "runs" on the CPU emulator
//
// This is the Phase 6 walkthrough of the pipeline described in cutc/compiler.hpp:
//   Graph -> Compiler::optimize -> Compiler::build -> Engine::set_input/forward_async
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include <cutc/compiler.hpp>
#include <cutc/frontend/graph_builder.hpp>
#include <cutc/ir/half.hpp>
#include <cutc/reference/cpu_ops.hpp>
#include <cutc/runtime/benchmark.hpp>
#include <cutc/runtime/cuda_check.hpp>

using namespace cutc;

namespace {

// A tiny image classifier: conv -> batchnorm -> relu -> conv -> relu -> flatten -> fc -> softmax.
// Random weights (this is a compiler/runtime demo, not a trained model).
Graph build_model(DType dtype, std::mt19937& rng) {
  std::normal_distribution<float> w(0.f, 0.1f);
  const auto rand_const = [&](GraphBuilder& gb, const char* name, Shape shape) {
    std::vector<float> v(static_cast<std::size_t>(*shape.num_elements()));
    for (float& x : v) x = w(rng);
    const TensorDesc d = TensorDesc::make(std::move(shape), dtype);
    return gb.constant(name, d, encode_constant(make_host_tensor(d, v)));
  };

  // Kept deliberately small: the CPU shim backend (used when no CUDA toolkit is present, e.g.
  // this demo running on a machine with no GPU) models each CUDA thread as a real OS thread,
  // so it is a correctness tool, not a performance one -- a shape sized for a real GPU would
  // spend the demo's whole runtime just spawning threads. On real CUDA hardware these
  // dimensions could be much larger; see README.md.
  GraphBuilder gb;
  const auto x = gb.input("image", Shape{2, 8, 8, 8}, dtype);  // NCHW, batch of 2

  Conv2DOptions same;
  same.pads = {1, 1, 1, 1};
  const auto w1 = rand_const(gb, "conv1.weight", Shape{8, 8, 3, 3});
  const auto b1 = rand_const(gb, "conv1.bias", Shape{8});
  auto h = gb.conv2d(x, w1, b1, same);
  h = gb.batch_norm(h, rand_const(gb, "bn1.scale", {8}), rand_const(gb, "bn1.bias", {8}), rand_const(gb, "bn1.mean", {8}),
                    rand_const(gb, "bn1.var", {8}));
  h = gb.relu(h);

  const auto w2 = rand_const(gb, "conv2.weight", Shape{8, 8, 3, 3});
  h = gb.relu(gb.conv2d(h, w2, std::nullopt, same));

  h = gb.reshape(h, {0, -1});  // [2, 8*8*8]
  const auto fc1 = rand_const(gb, "fc1.weight", Shape{8 * 8 * 8, 16});
  const auto fb1 = rand_const(gb, "fc1.bias", Shape{16});
  h = gb.relu(gb.add(gb.matmul(h, fc1), fb1));
  const auto fc2 = rand_const(gb, "fc2.weight", Shape{16, 10});
  h = gb.matmul(h, fc2);
  gb.output(gb.softmax(h));
  return std::move(gb).build();
}

// Owns a device buffer and the matching host bytes; used for both inputs and outputs.
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) { CUDA_CHECK(cudaMalloc(&ptr_, bytes)); }
  ~DeviceBuffer() { cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  [[nodiscard]] void* get() const { return ptr_; }
  void upload(const void* host) const { CUDA_CHECK(cudaMemcpy(ptr_, host, bytes_, cudaMemcpyHostToDevice)); }
  void download(void* host) const { CUDA_CHECK(cudaMemcpy(host, ptr_, bytes_, cudaMemcpyDeviceToHost)); }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_;
};

std::vector<std::byte> to_device_bytes(const HostTensor& t) {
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

}  // namespace

int main(int argc, char** argv) {
  const DType dtype = (argc > 1 && std::string_view(argv[1]) == "fp16") ? DType::FP16 : DType::FP32;
  std::printf("CuTensorCompiler demo (%s%s)\n", dtype == DType::FP16 ? "fp16" : "fp32",
#ifdef CUTC_CUDA_SHIM
             ", CPU shim backend"
#else
             ", CUDA backend"
#endif
  );

  std::mt19937 rng(7);
  Graph model = build_model(dtype, rng);
  std::printf("\n== unoptimized graph: %zu nodes\n", model.num_nodes());

  Graph optimized = Compiler::optimize(model.clone());
  std::printf("== optimized graph: %zu nodes\n%s\n", optimized.num_nodes(), optimized.dump().c_str());

  BuildOptions build_opts;
  build_opts.enable_profiling = true;
  Engine engine = Compiler::build(optimized, build_opts);
  std::printf("== built: %zu bytes of weights, %zu bytes of activation arena\n", engine.weight_bytes(), engine.arena_bytes());

  // Random input, uploaded once; outputs come back through a second device buffer.
  std::uniform_real_distribution<float> pix(-1.f, 1.f);
  const TensorDesc in_desc = engine.inputs()[0].desc;
  std::vector<float> host_input(static_cast<std::size_t>(*in_desc.shape.num_elements()));
  for (float& v : host_input) v = pix(rng);
  const HostTensor in_tensor = make_host_tensor(in_desc, host_input);

  DeviceBuffer d_in(*in_desc.size_bytes());
  DeviceBuffer d_out(*engine.outputs()[0].desc.size_bytes());
  const auto in_bytes = to_device_bytes(in_tensor);
  d_in.upload(in_bytes.data());
  engine.set_input(engine.inputs()[0].name, d_in.get());
  engine.set_output(engine.outputs()[0].name, d_out.get());

  engine.forward_async();
  engine.synchronize();
  std::printf("\n== one forward pass: %.3f ms (device time)\n", engine.last_forward_ms());

  std::vector<std::byte> out_bytes(*engine.outputs()[0].desc.size_bytes());
  d_out.download(out_bytes.data());
  std::printf("== output row 0:");
  const int classes = static_cast<int>(engine.outputs()[0].desc.shape.dims().back());
  for (int c = 0; c < classes; ++c) {
    float v;
    if (dtype == DType::FP32) {
      std::memcpy(&v, out_bytes.data() + static_cast<std::size_t>(c) * 4, 4);
    } else {
      std::uint16_t h;
      std::memcpy(&h, out_bytes.data() + static_cast<std::size_t>(c) * 2, 2);
      v = half_to_float(h);
    }
    std::printf(" %.4f", v);
  }
  std::printf("\n");

#ifdef CUTC_CUDA_SHIM
  constexpr int kWarmup = 3, kMeasured = 10;  // the shim spawns real OS threads per launch; keep this quick
#else
  constexpr int kWarmup = 20, kMeasured = 100;
#endif
  std::printf("\n== benchmark (%d warmup + %d measured iterations)\n", kWarmup, kMeasured);
  const BenchmarkResult bench = benchmark(engine, kWarmup, kMeasured);
  std::printf("  wall time:   min %.3f ms, median %.3f ms, mean %.3f ms, p95 %.3f ms, max %.3f ms\n", bench.min_ms,
              bench.median_ms, bench.mean_ms, bench.p95_ms, bench.max_ms);
  std::printf("  device time: mean %.3f ms\n", bench.device_mean_ms);

  // A second, independent engine (its own arena and bindings, sharing the same weights and
  // compiled kernels) -- the pattern for running one model concurrently from several threads.
  Engine forked = engine.fork();
  DeviceBuffer d_in2(*in_desc.size_bytes()), d_out2(*engine.outputs()[0].desc.size_bytes());
  d_in2.upload(in_bytes.data());
  forked.set_input(forked.inputs()[0].name, d_in2.get());
  forked.set_output(forked.outputs()[0].name, d_out2.get());
  forked.forward_async();
  forked.synchronize();
  std::printf("\n== fork() ran independently (weight_bytes shared: %zu == %zu)\n", forked.weight_bytes(), engine.weight_bytes());

  std::printf("\ndone.\n");
  return 0;
}
