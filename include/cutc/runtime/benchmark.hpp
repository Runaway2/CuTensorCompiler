#pragma once

// Asynchronous execution benchmark harness for a built Engine.
#include <cstddef>
#include <vector>

#include <cutc/runtime/engine.hpp>
#include <cutc/runtime/types.hpp>

namespace cutc {

struct BenchmarkResult {
  std::vector<double> samples_ms;  // one per measured iteration, host wall-clock latency
  double min_ms = 0, mean_ms = 0, median_ms = 0, p95_ms = 0, max_ms = 0;
  double device_mean_ms = -1;  // mean GPU time (Engine::last_forward_ms()); -1 if profiling was off
};

// Runs `warmup_iters` untimed passes, then `measured_iters` timed ones (forward_async +
// synchronize per iteration) on `stream`, and returns latency statistics. All inputs/outputs
// must already be bound with set_input/set_output.
[[nodiscard]] BenchmarkResult benchmark(Engine& engine, int warmup_iters = 5, int measured_iters = 50,
                                        StreamHandle stream = nullptr);

}  // namespace cutc
