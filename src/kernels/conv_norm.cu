#include "kernel_common.cuh"

namespace cutc::kernels {
namespace {

using detail::from_f;
using detail::to_f;

// Direct convolution: one thread per output element. The output element's logical
// coordinates are recovered from its linear index and the output strides, and the input and
// weight are addressed through their own per-dimension strides, so the same kernel serves
// NCHW and NHWC (and OIHW / OHWI weights). Accumulation is fp32 in the same order as the
// reference (bias, then input channels, kernel rows, kernel columns).
template <class T>
__global__ void conv2d_direct_kernel(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ bias,
                                     T* __restrict__ y, ConvDesc d, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int ow = static_cast<int>((i / d.y_strides[3]) % d.OW);
  const int oh = static_cast<int>((i / d.y_strides[2]) % d.OH);
  const int o = static_cast<int>((i / d.y_strides[1]) % d.O);
  const int b = static_cast<int>((i / d.y_strides[0]) % d.N);

  const int cg = d.C / d.group;                  // input channels per group
  const int g = o / (d.O / d.group);
  float acc = bias != nullptr ? to_f<T>(bias[o]) : 0.0f;
  for (int c = 0; c < cg; ++c)
    for (int kh = 0; kh < d.KH; ++kh) {
      const int ih = oh * d.stride_h - d.pad_h + kh * d.dil_h;
      if (ih < 0 || ih >= d.H) continue;
      for (int kw = 0; kw < d.KW; ++kw) {
        const int iw = ow * d.stride_w - d.pad_w + kw * d.dil_w;
        if (iw < 0 || iw >= d.W) continue;
        const std::int64_t xo = static_cast<std::int64_t>(b) * d.x_strides[0] + static_cast<std::int64_t>(g * cg + c) * d.x_strides[1] +
                                static_cast<std::int64_t>(ih) * d.x_strides[2] + static_cast<std::int64_t>(iw) * d.x_strides[3];
        const std::int64_t wo = static_cast<std::int64_t>(o) * d.w_strides[0] + static_cast<std::int64_t>(c) * d.w_strides[1] +
                                static_cast<std::int64_t>(kh) * d.w_strides[2] + static_cast<std::int64_t>(kw) * d.w_strides[3];
        acc += to_f<T>(x[xo]) * to_f<T>(w[wo]);
      }
    }
  y[i] = from_f<T>(acc);
}

template <class T>
__global__ void batch_norm_kernel(const T* __restrict__ x, const T* __restrict__ scale, const T* __restrict__ bias,
                                  const T* __restrict__ mean, const T* __restrict__ var, T* __restrict__ y,
                                  std::int64_t n, std::int64_t channel_stride, int channels, float eps) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = static_cast<int>((i / channel_stride) % channels);
  const float inv = 1.0f / sqrtf(to_f<T>(var[c]) + eps);
  y[i] = from_f<T>((to_f<T>(x[i]) - to_f<T>(mean[c])) * inv * to_f<T>(scale[c]) + to_f<T>(bias[c]));
}

constexpr int kBlock = 256;

}  // namespace

void conv2d(DType dtype, const void* x, const void* w, const void* bias, void* y, const ConvDesc& d, StreamHandle s) {
  const std::int64_t n = static_cast<std::int64_t>(d.N) * d.O * d.OH * d.OW;
  if (n <= 0 || d.group <= 0 || d.C % d.group != 0 || d.O % d.group != 0) throw std::invalid_argument("conv2d: bad problem");
  if (dtype == DType::FP32) {
    CUTC_LAUNCH(conv2d_direct_kernel<float>, detail::blocks_for(n, kBlock), kBlock, s, static_cast<const float*>(x),
                static_cast<const float*>(w), static_cast<const float*>(bias), static_cast<float*>(y), d, n);
  } else if (dtype == DType::FP16) {
    CUTC_LAUNCH(conv2d_direct_kernel<__half>, detail::blocks_for(n, kBlock), kBlock, s, static_cast<const __half*>(x),
                static_cast<const __half*>(w), static_cast<const __half*>(bias), static_cast<__half*>(y), d, n);
  } else {
    throw std::invalid_argument("conv2d supports fp32 and fp16 only");
  }
  CUTC_CHECK_LAUNCH();
}

void batch_norm(DType dtype, const void* x, const void* scale, const void* bias, const void* mean, const void* var, void* y,
                std::int64_t numel, std::int64_t channel_stride, int channels, float eps, StreamHandle s) {
  if (numel <= 0 || channel_stride <= 0 || channels <= 0) throw std::invalid_argument("batch_norm: bad problem");
  if (dtype == DType::FP32) {
    CUTC_LAUNCH(batch_norm_kernel<float>, detail::blocks_for(numel, kBlock), kBlock, s, static_cast<const float*>(x),
                static_cast<const float*>(scale), static_cast<const float*>(bias), static_cast<const float*>(mean),
                static_cast<const float*>(var), static_cast<float*>(y), numel, channel_stride, channels, eps);
  } else if (dtype == DType::FP16) {
    CUTC_LAUNCH(batch_norm_kernel<__half>, detail::blocks_for(numel, kBlock), kBlock, s, static_cast<const __half*>(x),
                static_cast<const __half*>(scale), static_cast<const __half*>(bias), static_cast<const __half*>(mean),
                static_cast<const __half*>(var), static_cast<__half*>(y), numel, channel_stride, channels, eps);
  } else {
    throw std::invalid_argument("batch_norm supports fp32 and fp16 only");
  }
  CUTC_CHECK_LAUNCH();
}

}  // namespace cutc::kernels
