// Built only when a CUDA toolkit is present. Verifies that CUDA_CHECK compiles under
// nvcc, passes on success, and throws CudaError (with call-site text) on failure.
#include <cstdio>

#include <cutc/runtime/cuda_check.hpp>

int main() {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, 256));
  CUDA_CHECK(cudaMemset(p, 0, 256));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK_NOEXCEPT(cudaFree(p));

  try {
    CUDA_CHECK(cudaMemset(nullptr, 0, 1));  // invalid device pointer
  } catch (const cutc::CudaError& e) {
    (void)cudaGetLastError();  // clear the sticky error
    std::printf("caught expected error: %s\n", e.what());
    return 0;
  }
  std::fprintf(stderr, "CUDA_CHECK did not throw\n");
  return 1;
}
