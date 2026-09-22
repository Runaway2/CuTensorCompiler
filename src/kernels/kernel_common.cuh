#pragma once

// Shared prelude for the kernel translation units. Under nvcc this is ordinary CUDA; under
// -DCUTC_CUDA_SHIM the same sources compile as C++ against shim/ (see CMakeLists.txt).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <cutc/kernels/kernels.hpp>
#include <cutc/runtime/cuda_check.hpp>

#ifdef CUTC_CUDA_SHIM
#define CUTC_LAUNCH(kernel, grid, block, stream, ...) \
  do {                                                \
    (void)(stream);                                   \
    ::cutc_shim::launch((grid), (block), [&]() { kernel(__VA_ARGS__); }); \
  } while (0)
#else
#define CUTC_LAUNCH(kernel, grid, block, stream, ...) \
  kernel<<<(grid), (block), 0, reinterpret_cast<cudaStream_t>(stream)>>>(__VA_ARGS__)
#endif

// Checks the launch itself; asynchronous execution errors surface at the next sync point.
#define CUTC_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

namespace cutc::kernels::detail {

// fp32 <-> storage type conversion; all arithmetic is done in fp32.
template <class T>
__device__ __forceinline__ float to_f(T v);
template <>
__device__ __forceinline__ float to_f<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }

template <class T>
__device__ __forceinline__ T from_f(float v);
template <>
__device__ __forceinline__ float from_f<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f<__half>(float v) { return __float2half_rn(v); }

inline unsigned blocks_for(std::int64_t n, int block) { return static_cast<unsigned>((n + block - 1) / block); }
inline bool aligned(const void* p, std::uintptr_t bytes) { return reinterpret_cast<std::uintptr_t>(p) % bytes == 0; }

}  // namespace cutc::kernels::detail
