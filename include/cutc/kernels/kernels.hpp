#pragma once

// Host-callable launchers for the CUDA kernel library. This header is plain C++ (no CUDA
// includes); the implementations live in src/kernels/*.cu. Every launcher enqueues work on
// `stream` and returns immediately, throwing cutc::CudaError on a launch failure. All pointers
// are device pointers. Shapes/strides are compile-time facts of the graph, so descriptors are
// filled once when an engine is built.
//
// Tensors may be stored in any dense layout; kernels take per-*logical*-dimension element
// strides, so NCHW and NHWC use the same code.

#include <cstddef>
#include <cstdint>

#include <cutc/ir/dtype.hpp>
#include <cutc/runtime/types.hpp>

namespace cutc::kernels {

// -------------------------------------------------------------------- elementwise

enum class EwOp { Add, ReLU, AddReLU };

// out[c0..c3] = op(a[...], b[...]) with NumPy broadcasting. `shape` is the output shape;
// out_strides describe the (dense) output layout; a/b strides are 0 on broadcast dims.
struct ElemDesc {
  int rank = 0;
  std::int32_t shape[4] = {1, 1, 1, 1};
  std::int32_t out_strides[4] = {0, 0, 0, 0};
  std::int32_t a_strides[4] = {0, 0, 0, 0};
  std::int32_t b_strides[4] = {0, 0, 0, 0};
  [[nodiscard]] std::int64_t numel() const noexcept {
    std::int64_t n = 1;
    for (int i = 0; i < rank; ++i) n *= shape[i];
    return n;
  }
};
// `b` may be null for ReLU. Same-layout, non-broadcast operands take a vectorized path
// (128-bit float4 for fp32, half2 for fp16) when the pointers are suitably aligned.
void elementwise(EwOp op, DType dtype, const void* a, const void* b, void* out, const ElemDesc& d, StreamHandle stream);

// ------------------------------------------------------------------------- gemm

// C[b] = op(A[b]) x op(B[b]) (+ bias[n]) (ReLU), row-major, batch-strided.
//   A is [M,K] (or [K,M] if trans_a), B is [K,N] (or [N,K] if trans_b), C is [M,N].
// fp32 uses a shared-memory tiled kernel (64x64x16 tiles, 4x4 register blocking, float4
// loads when aligned); fp16 uses Tensor Core WMMA with fp32 accumulation (sm_70+).
struct GemmDesc {
  int batch = 1, M = 0, N = 0, K = 0;
  bool trans_a = false, trans_b = false;
  std::int64_t a_batch_stride = 0, b_batch_stride = 0;  // elements; 0 broadcasts one matrix over the batch
  bool relu = false;
};
void gemm(DType dtype, const void* a, const void* b, const void* bias /*[N] or null*/, void* c, const GemmDesc& d,
          StreamHandle stream);

// ----------------------------------------------------------------------- softmax

// Softmax over the last (contiguous) dimension: `rows` independent rows of `cols` elements.
// One warp per row, warp-shuffle reductions, single-pass online normalizer.
void softmax_lastdim(DType dtype, const void* in, void* out, std::int64_t rows, int cols, StreamHandle stream);

// ------------------------------------------------------------- convolution / norm

struct ConvDesc {
  int N = 0, C = 0, H = 0, W = 0;      // input
  int O = 0, KH = 0, KW = 0;           // weights [O, C/group, KH, KW]
  int OH = 0, OW = 0;                  // output
  int stride_h = 1, stride_w = 1, pad_h = 0, pad_w = 0, dil_h = 1, dil_w = 1, group = 1;
  std::int32_t x_strides[4] = {0, 0, 0, 0};  // per logical dim (N, C, H, W)
  std::int32_t w_strides[4] = {0, 0, 0, 0};  // per logical dim (O, I, KH, KW)
  std::int32_t y_strides[4] = {0, 0, 0, 0};
};
// Direct convolution, one thread per output element; layout-agnostic (NCHW or NHWC).
void conv2d(DType dtype, const void* x, const void* w, const void* bias /*[O] or null*/, void* y, const ConvDesc& d,
            StreamHandle stream);

// Inference batch norm over channel dimension 1. x and y share one dense layout;
// channel_stride is that layout's stride of dim 1.
void batch_norm(DType dtype, const void* x, const void* scale, const void* bias, const void* mean, const void* var,
                void* y, std::int64_t numel, std::int64_t channel_stride, int channels, float epsilon,
                StreamHandle stream);

// ---------------------------------------------------------------- data movement

// out[b][c][r] = in[b][r][c] for `batch` matrices of rows x cols elements of `elem_size` bytes
// (1, 2 or 4), via a padded shared-memory tile so both global accesses coalesce.
// NCHW -> NHWC is transpose_batched(N, C, H*W); NHWC -> NCHW is (N, H*W, C).
void transpose_batched(int elem_size, const void* in, void* out, int batch, int rows, int cols, StreamHandle stream);

// Device-to-device copy with 128-bit vector accesses (scalar tail).
void copy_bytes(const void* src, void* dst, std::size_t bytes, StreamHandle stream);

}  // namespace cutc::kernels
