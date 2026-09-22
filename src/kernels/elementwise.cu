#include "kernel_common.cuh"

namespace cutc::kernels {
namespace {

using detail::from_f;
using detail::to_f;

enum : int { kAdd = 0, kReLU = 1, kAddReLU = 2 };

template <int OP>
__device__ __forceinline__ float apply(float a, float b) {
  if (OP == kAdd) return a + b;
  if (OP == kReLU) return fmaxf(a, 0.0f);
  return fmaxf(a + b, 0.0f);
}

// General path: any dense layout, NumPy broadcasting on either operand.
template <class T, int OP>
__global__ void ew_broadcast_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, ElemDesc d,
                                    std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  std::int64_t oa = 0, ob = 0;
  for (int k = 0; k < d.rank; ++k) {
    const std::int64_t c = (i / d.out_strides[k]) % d.shape[k];  // logical coordinate of output element i
    oa += c * d.a_strides[k];
    ob += c * d.b_strides[k];
  }
  const float y = (OP == kReLU) ? 0.0f : to_f<T>(b[ob]);
  out[i] = from_f<T>(apply<OP>(to_f<T>(a[oa]), y));
}

// Fast path: identical dense layouts, no broadcasting. One thread handles one 128-bit float4
// (fp32) and the first `tail` threads past the vector range handle the leftover scalars.
template <int OP>
__global__ void ew_flat_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                                   std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t nv = n / 4;
  if (i < nv) {
    const float4 x = reinterpret_cast<const float4*>(a)[i];
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
    if (OP != kReLU) y = reinterpret_cast<const float4*>(b)[i];
    float4 r;
    r.x = apply<OP>(x.x, y.x);
    r.y = apply<OP>(x.y, y.y);
    r.z = apply<OP>(x.z, y.z);
    r.w = apply<OP>(x.w, y.w);
    reinterpret_cast<float4*>(out)[i] = r;
  } else if (i < nv + (n - nv * 4)) {
    const std::int64_t e = nv * 4 + (i - nv);
    out[e] = apply<OP>(a[e], OP == kReLU ? 0.0f : b[e]);
  }
}

// fp16 counterpart on half2 (32-bit) accesses; arithmetic in fp32, one rounding on store.
template <int OP>
__global__ void ew_flat_f16_kernel(const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ out,
                                   std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t nv = n / 2;
  if (i < nv) {
    const float2 x = __half22float2(reinterpret_cast<const __half2*>(a)[i]);
    float2 y = make_float2(0.f, 0.f);
    if (OP != kReLU) y = __half22float2(reinterpret_cast<const __half2*>(b)[i]);
    reinterpret_cast<__half2*>(out)[i] = __floats2half2_rn(apply<OP>(x.x, y.x), apply<OP>(x.y, y.y));
  } else if (i < nv + (n - nv * 2)) {
    const std::int64_t e = nv * 2 + (i - nv);
    out[e] = from_f<__half>(apply<OP>(to_f<__half>(a[e]), OP == kReLU ? 0.0f : to_f<__half>(b[e])));
  }
}

bool same_strides(const ElemDesc& d, const std::int32_t* s) {
  for (int k = 0; k < d.rank; ++k)
    if (s[k] != d.out_strides[k]) return false;
  return true;
}

template <class T, int OP>
void launch_broadcast(const void* a, const void* b, void* out, const ElemDesc& d, StreamHandle s) {
  const std::int64_t n = d.numel();
  constexpr int kBlock = 256;
  CUTC_LAUNCH((ew_broadcast_kernel<T, OP>), detail::blocks_for(n, kBlock), kBlock, s, static_cast<const T*>(a),
              static_cast<const T*>(b), static_cast<T*>(out), d, n);
  CUTC_CHECK_LAUNCH();
}

template <int OP>
void dispatch(DType dt, const void* a, const void* b, void* out, const ElemDesc& d, StreamHandle s) {
  const std::int64_t n = d.numel();
  const bool flat = same_strides(d, d.a_strides) && (OP == kReLU || same_strides(d, d.b_strides));
  constexpr int kBlock = 256;
  if (dt == DType::FP32) {
    if (flat && detail::aligned(a, 16) && detail::aligned(out, 16) && (OP == kReLU || detail::aligned(b, 16))) {
      CUTC_LAUNCH(ew_flat_f32_kernel<OP>, detail::blocks_for(n / 4 + n % 4, kBlock), kBlock, s, static_cast<const float*>(a),
                  static_cast<const float*>(b), static_cast<float*>(out), n);
      CUTC_CHECK_LAUNCH();
    } else {
      launch_broadcast<float, OP>(a, b, out, d, s);
    }
  } else if (dt == DType::FP16) {
    if (flat && detail::aligned(a, 4) && detail::aligned(out, 4) && (OP == kReLU || detail::aligned(b, 4))) {
      CUTC_LAUNCH(ew_flat_f16_kernel<OP>, detail::blocks_for(n / 2 + n % 2, kBlock), kBlock, s, static_cast<const __half*>(a),
                  static_cast<const __half*>(b), static_cast<__half*>(out), n);
      CUTC_CHECK_LAUNCH();
    } else {
      launch_broadcast<__half, OP>(a, b, out, d, s);
    }
  } else {
    throw std::invalid_argument("elementwise kernels support fp32 and fp16 only");
  }
}

}  // namespace

void elementwise(EwOp op, DType dtype, const void* a, const void* b, void* out, const ElemDesc& d, StreamHandle s) {
  switch (op) {
    case EwOp::Add: dispatch<kAdd>(dtype, a, b, out, d, s); break;
    case EwOp::ReLU: dispatch<kReLU>(dtype, a, b, out, d, s); break;
    case EwOp::AddReLU: dispatch<kAddReLU>(dtype, a, b, out, d, s); break;
  }
}

}  // namespace cutc::kernels
