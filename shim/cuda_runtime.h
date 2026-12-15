// CPU emulation of the CUDA subset used by CuTensorCompiler, so the *real* .cu sources and
// the CUDA runtime layer can be compiled and tested on machines without a GPU
// (cmake -DCUTC_CUDA_SHIM=ON). Not a performance tool and not a full CUDA implementation.
//
// Model: kernel launches run synchronously on the calling thread. Within a launch, blocks run
// one after another and the threads of a block run concurrently as std::threads, so that
// __syncthreads(), __syncwarp() and warp shuffles have their real semantics. Streams
// therefore execute in order and are trivially "complete"; events carry wall-clock times.
#pragma once

#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_MSC_VER)
#include <malloc.h>  // _aligned_malloc / _aligned_free
#endif
#include <memory>
#include <thread>
#include <vector>

#define CUTC_CUDA_SHIM 1

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static  // one instance for the whole running block (blocks run sequentially)
#if defined(_MSC_VER)
#define __align__(n) __declspec(align(n))
#define __restrict__ __restrict  // MSVC spells it differently
#else
#define __align__(n) __attribute__((aligned(n)))
#endif
#define __trap() std::abort()
#define __CUDACC_VER_MAJOR__ 12

// ---- vector types
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

inline constexpr int warpSize = 32;

// ---- execution state
namespace cutc_shim {

struct WarpState {
  explicit WarpState(int lanes) : bar(std::make_unique<std::barrier<>>(lanes)) {}
  std::unique_ptr<std::barrier<>> bar;
  alignas(8) unsigned char slots[32][8] = {};
};

struct BlockState {
  BlockState(unsigned threads) : bar(static_cast<std::ptrdiff_t>(threads)) {
    for (unsigned w = 0; w * 32 < threads; ++w) warps.emplace_back(static_cast<int>(std::min(32u, threads - w * 32)));
  }
  std::barrier<> bar;
  std::vector<WarpState> warps;
};

inline dim3 g_grid, g_block, g_blockIdx;
inline thread_local dim3 t_threadIdx;
inline thread_local BlockState* t_block = nullptr;
inline thread_local unsigned t_linear = 0;

template <class F>
void launch(dim3 grid, dim3 block, F&& kernel) {
  const unsigned n = block.x * block.y * block.z;
  g_grid = grid;
  g_block = block;
  for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
      for (unsigned bx = 0; bx < grid.x; ++bx) {
        g_blockIdx = dim3(bx, by, bz);
        BlockState state(n);
        std::vector<std::thread> threads;
        threads.reserve(n);
        for (unsigned t = 0; t < n; ++t)
          threads.emplace_back([&, t] {
            t_threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
            t_linear = t;
            t_block = &state;
            kernel();
          });
        for (auto& th : threads) th.join();
      }
}

inline void block_sync() { t_block->bar.arrive_and_wait(); }
inline void warp_sync() { t_block->warps[t_linear / 32].bar->arrive_and_wait(); }

template <class T>
T shuffle(T v, int src_lane) {  // all lanes of the warp must call this together
  static_assert(sizeof(T) <= 8);
  WarpState& w = t_block->warps[t_linear / 32];
  const unsigned lane = t_linear % 32;
  std::memcpy(w.slots[lane], &v, sizeof(T));
  w.bar->arrive_and_wait();
  T out;
  std::memcpy(&out, w.slots[src_lane], sizeof(T));
  w.bar->arrive_and_wait();  // nobody overwrites a slot before everyone has read
  return out;
}

}  // namespace cutc_shim

#define gridDim ::cutc_shim::g_grid
#define blockDim ::cutc_shim::g_block
#define blockIdx ::cutc_shim::g_blockIdx
#define threadIdx ::cutc_shim::t_threadIdx
#define __syncthreads() ::cutc_shim::block_sync()
#define __syncwarp(...) ::cutc_shim::warp_sync()

template <class T>
T __shfl_xor_sync(unsigned, T v, int lane_mask, int = 32) {
  const int lane = static_cast<int>(cutc_shim::t_linear % 32);
  return cutc_shim::shuffle(v, (lane ^ lane_mask) & 31);
}
template <class T>
T __shfl_down_sync(unsigned, T v, unsigned delta, int = 32) {
  const int lane = static_cast<int>(cutc_shim::t_linear % 32);
  const int src = lane + static_cast<int>(delta);
  return cutc_shim::shuffle(v, src < 32 ? src : lane);
}

// ---- runtime API (synchronous emulation)
struct CUstream_st { int id; };
struct CUevent_st { std::chrono::steady_clock::time_point t; };
using cudaStream_t = CUstream_st*;
using cudaEvent_t = CUevent_st*;

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInvalidResourceHandle = 400,
};
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };

inline const char* cudaGetErrorName(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    default: return "cudaErrorUnknown";
  }
}
inline const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    default: return "unknown error";
  }
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
  *v = a == cudaDevAttrComputeCapabilityMajor ? 8 : 0;  // pretend to be an sm_80 device
  return cudaSuccess;
}

namespace cutc_shim {
// MSVC's CRT never implemented std::aligned_alloc (it conflicts with their free()), so this
// wraps the platform-specific allocator behind one portable pair of calls.
inline void* aligned_alloc_bytes(std::size_t bytes, std::size_t alignment) {
#if defined(_MSC_VER)
  return _aligned_malloc(bytes, alignment);
#else
  return std::aligned_alloc(alignment, bytes);
#endif
}
inline void aligned_free_bytes(void* p) {
#if defined(_MSC_VER)
  _aligned_free(p);
#else
  std::free(p);
#endif
}
}  // namespace cutc_shim

inline cudaError_t cudaMalloc(void** p, std::size_t n) {
  *p = cutc_shim::aligned_alloc_bytes((n + 255) / 256 * 256 + 256, 256);
  return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { cutc_shim::aligned_free_bytes(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t n, cudaMemcpyKind) {
  if (n && (!dst || !src)) return cudaErrorInvalidValue;
  if (n) std::memcpy(dst, src, n);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t n, cudaMemcpyKind k, cudaStream_t) {
  return cudaMemcpy(dst, src, n, k);
}
inline cudaError_t cudaMemsetAsync(void* p, int v, std::size_t n, cudaStream_t) {
  if (n && !p) return cudaErrorInvalidValue;
  if (n) std::memset(p, v, n);
  return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, std::size_t n) { return cudaMemsetAsync(p, v, n, nullptr); }

inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = new CUstream_st{0}; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new CUevent_st{}; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) {
  if (!e) return cudaErrorInvalidResourceHandle;
  e->t = std::chrono::steady_clock::now();
  return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
  return cudaSuccess;
}
