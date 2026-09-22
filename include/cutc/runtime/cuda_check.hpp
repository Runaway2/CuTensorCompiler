#pragma once

// Requires the CUDA toolkit. Include only from CUDA-aware translation units.

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace cutc {

// A failed CUDA runtime call, carrying the call site.
class CudaError : public std::runtime_error {
 public:
  CudaError(cudaError_t code, const char* expr, const char* file, int line)
      : std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(code) + " (" +
                           cudaGetErrorString(code) + ") in `" + expr + "` at " + file + ":" +
                           std::to_string(line)),
        code_(code) {}
  [[nodiscard]] cudaError_t code() const noexcept { return code_; }

 private:
  cudaError_t code_;
};

namespace detail {
[[noreturn]] inline void throw_cuda_error(cudaError_t code, const char* expr, const char* file, int line) {
  throw CudaError(code, expr, file, line);
}
inline void log_cuda_error(cudaError_t code, const char* expr, const char* file, int line) noexcept {
  std::fprintf(stderr, "CUDA error %s (%s) in `%s` at %s:%d\n", cudaGetErrorName(code),
               cudaGetErrorString(code), expr, file, line);
}
}  // namespace detail

}  // namespace cutc

// Evaluates `expr` once; throws cutc::CudaError on failure.
#define CUDA_CHECK(expr)                                                                   \
  do {                                                                                     \
    const cudaError_t cutc_cuda_err_ = (expr);                                             \
    if (cutc_cuda_err_ != cudaSuccess) [[unlikely]]                                        \
      ::cutc::detail::throw_cuda_error(cutc_cuda_err_, #expr, __FILE__, __LINE__);         \
  } while (0)

// Checks for an error from an earlier asynchronous launch (`kernel<<<...>>>`).
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// For destructors and other noexcept contexts: logs instead of throwing.
#define CUDA_CHECK_NOEXCEPT(expr)                                                          \
  do {                                                                                     \
    const cudaError_t cutc_cuda_err_ = (expr);                                             \
    if (cutc_cuda_err_ != cudaSuccess) [[unlikely]]                                        \
      ::cutc::detail::log_cuda_error(cutc_cuda_err_, #expr, __FILE__, __LINE__);           \
  } while (0)
