#include "kernel_common.cuh"

namespace cutc::kernels {
namespace {

using detail::from_f;
using detail::to_f;

constexpr int kWarpsPerBlock = 4;  // 4 rows per 128-thread block

__device__ __forceinline__ void online_update(float& m, float& s, float v) {
  const float mn = fmaxf(m, v);
  s = (m == mn ? s : s * expf(m - mn)) + expf(v - mn);
  m = mn;
}

// One warp per row. Lanes stride over the row keeping a running (max, sum-of-exp) pair -- the
// "online" normalizer, so the row is read once for the statistics and once more to write the
// result. The 32 partial pairs are merged with __shfl_xor_sync butterflies. With VEC4 (fp32,
// cols % 4 == 0, 16-byte aligned) lanes read float4.
template <class T, bool VEC4>
__global__ void __launch_bounds__(32 * kWarpsPerBlock)
    softmax_warp_kernel(const T* __restrict__ in, T* __restrict__ out, std::int64_t rows, int cols) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (row >= rows) return;  // uniform across the warp
  const T* x = in + row * cols;
  T* y = out + row * cols;

  float m = -INFINITY, s = 0.0f;
  if (VEC4) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int j = lane; j < cols / 4; j += 32) {
      const float4 v = x4[j];
      online_update(m, s, v.x);
      online_update(m, s, v.y);
      online_update(m, s, v.z);
      online_update(m, s, v.w);
    }
  } else {
    for (int j = lane; j < cols; j += 32) online_update(m, s, to_f<T>(x[j]));
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float m2 = __shfl_xor_sync(0xffffffffu, m, off);
    const float s2 = __shfl_xor_sync(0xffffffffu, s, off);
    const float mn = fmaxf(m, m2);
    s = (m == mn ? s : s * expf(m - mn)) + (m2 == mn ? s2 : s2 * expf(m2 - mn));
    m = mn;
  }
  const float inv = 1.0f / s;
  if (VEC4) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    for (int j = lane; j < cols / 4; j += 32) {
      const float4 v = x4[j];
      y4[j] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
  } else {
    for (int j = lane; j < cols; j += 32) y[j] = from_f<T>(expf(to_f<T>(x[j]) - m) * inv);
  }
}

}  // namespace

void softmax_lastdim(DType dtype, const void* in, void* out, std::int64_t rows, int cols, StreamHandle s) {
  if (rows <= 0 || cols <= 0) throw std::invalid_argument("softmax: empty problem");
  const dim3 grid(detail::blocks_for(rows, kWarpsPerBlock)), block(32 * kWarpsPerBlock);
  if (dtype == DType::FP32) {
    if (cols % 4 == 0 && detail::aligned(in, 16) && detail::aligned(out, 16)) {
      CUTC_LAUNCH((softmax_warp_kernel<float, true>), grid, block, s, static_cast<const float*>(in), static_cast<float*>(out), rows, cols);
    } else {
      CUTC_LAUNCH((softmax_warp_kernel<float, false>), grid, block, s, static_cast<const float*>(in), static_cast<float*>(out), rows, cols);
    }
  } else if (dtype == DType::FP16) {
    CUTC_LAUNCH((softmax_warp_kernel<__half, false>), grid, block, s, static_cast<const __half*>(in), static_cast<__half*>(out), rows, cols);
  } else {
    throw std::invalid_argument("softmax supports fp32 and fp16 only");
  }
  CUTC_CHECK_LAUNCH();
}

}  // namespace cutc::kernels
