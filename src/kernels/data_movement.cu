#include "kernel_common.cuh"

namespace cutc::kernels {
namespace {

constexpr int kTile = 32, kRowsPerBlock = 8;

// Batched matrix transpose through a 32x33 shared tile (the +1 padding removes bank
// conflicts): global reads and writes are both coalesced. Launch: block (32, 8),
// grid (ceil(cols/32), ceil(rows/32), batch).
template <class E>
__global__ void transpose_kernel(const E* __restrict__ in, E* __restrict__ out, int rows, int cols) {
  __shared__ E tile[kTile][kTile + 1];
  const std::int64_t b = blockIdx.z;
  const E* in_b = in + b * rows * cols;
  E* out_b = out + b * rows * cols;

  int x = blockIdx.x * kTile + threadIdx.x;  // input column
  for (int j = 0; j < kTile; j += kRowsPerBlock) {
    const int y = blockIdx.y * kTile + threadIdx.y + j;  // input row
    if (x < cols && y < rows) tile[threadIdx.y + j][threadIdx.x] = in_b[static_cast<std::int64_t>(y) * cols + x];
  }
  __syncthreads();
  x = blockIdx.y * kTile + threadIdx.x;  // output column = input row
  for (int j = 0; j < kTile; j += kRowsPerBlock) {
    const int y = blockIdx.x * kTile + threadIdx.y + j;  // output row = input column
    if (x < rows && y < cols) out_b[static_cast<std::int64_t>(y) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
  }
}

// 128-bit copies; threads past the vector range copy the (< 16) trailing bytes.
__global__ void copy_kernel(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, std::int64_t n16,
                            std::int64_t tail) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n16) {
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
  } else if (i - n16 < tail) {
    const std::int64_t e = n16 * 16 + (i - n16);
    dst[e] = src[e];
  }
}

template <class E>
void launch_transpose(const void* in, void* out, int batch, int rows, int cols, StreamHandle s) {
  const dim3 grid(static_cast<unsigned>((cols + kTile - 1) / kTile), static_cast<unsigned>((rows + kTile - 1) / kTile),
                  static_cast<unsigned>(batch));
  const dim3 block(kTile, kRowsPerBlock);
  CUTC_LAUNCH(transpose_kernel<E>, grid, block, s, static_cast<const E*>(in), static_cast<E*>(out), rows, cols);
}

}  // namespace

void transpose_batched(int elem_size, const void* in, void* out, int batch, int rows, int cols, StreamHandle s) {
  if (batch <= 0 || rows <= 0 || cols <= 0) throw std::invalid_argument("transpose: empty problem");
  switch (elem_size) {
    case 1: launch_transpose<std::uint8_t>(in, out, batch, rows, cols, s); break;
    case 2: launch_transpose<std::uint16_t>(in, out, batch, rows, cols, s); break;
    case 4: launch_transpose<std::uint32_t>(in, out, batch, rows, cols, s); break;
    default: throw std::invalid_argument("transpose: element size must be 1, 2 or 4");
  }
  CUTC_CHECK_LAUNCH();
}

void copy_bytes(const void* src, void* dst, std::size_t bytes, StreamHandle s) {
  if (bytes == 0) return;
  const bool vec = detail::aligned(src, 16) && detail::aligned(dst, 16);
  const std::int64_t n16 = vec ? static_cast<std::int64_t>(bytes / 16) : 0;
  const std::int64_t tail = static_cast<std::int64_t>(bytes) - n16 * 16;
  constexpr int kBlock = 256;
  CUTC_LAUNCH(copy_kernel, detail::blocks_for(n16 + tail, kBlock), kBlock, s, static_cast<const unsigned char*>(src),
              static_cast<unsigned char*>(dst), n16, tail);
  CUTC_CHECK_LAUNCH();
}

}  // namespace cutc::kernels
