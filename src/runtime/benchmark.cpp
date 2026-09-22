#include <cutc/runtime/benchmark.hpp>

#include <algorithm>
#include <chrono>
#include <numeric>

#include <cutc/ir/error.hpp>

namespace cutc {

BenchmarkResult benchmark(Engine& engine, int warmup_iters, int measured_iters, StreamHandle stream) {
  require(warmup_iters >= 0 && measured_iters >= 1, "benchmark: need at least one measured iteration");
  for (int i = 0; i < warmup_iters; ++i) {
    engine.forward_async(stream);
    engine.synchronize();
  }

  BenchmarkResult r;
  r.samples_ms.reserve(static_cast<std::size_t>(measured_iters));
  double device_sum = 0;
  bool have_device_time = true;
  for (int i = 0; i < measured_iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    engine.forward_async(stream);
    engine.synchronize();
    r.samples_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    try {
      device_sum += engine.last_forward_ms();
    } catch (const CompileError&) {
      have_device_time = false;  // engine was built without BuildOptions::enable_profiling
    }
  }

  std::vector<double> sorted = r.samples_ms;
  std::sort(sorted.begin(), sorted.end());
  r.min_ms = sorted.front();
  r.max_ms = sorted.back();
  r.mean_ms = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(sorted.size());
  r.median_ms = sorted[sorted.size() / 2];
  r.p95_ms = sorted[static_cast<std::size_t>(0.95 * static_cast<double>(sorted.size() - 1))];
  r.device_mean_ms = have_device_time ? device_sum / measured_iters : -1.0;
  return r;
}

}  // namespace cutc
