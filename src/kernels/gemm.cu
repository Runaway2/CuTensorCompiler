#include "kernel_common.cuh"

namespace cutc::kernels {
namespace {

using detail::from_f;
using detail::to_f;

// ---------------------------------------------------------------------------------------
// FP32: C = op(A) op(B) (+bias)(ReLU)
//
// Each 256-thread block computes a 64x64 tile of C, marching over K in steps of 16. The A and
// B tiles are staged in shared memory (A transposed to k-major so the inner loop reads it
// conflict-free) and every thread accumulates a 4x4 register block, so each shared-memory
// load feeds 4 FMAs. When VEC is set (no transposes, K and N multiples of 4, 16-byte aligned
// pointers) the global->shared copies are 128-bit float4 loads.
// ---------------------------------------------------------------------------------------
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;

template <bool VEC>
__global__ void __launch_bounds__(256)
    sgemm_kernel(const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ bias,
                 float* __restrict__ C, GemmDesc d) {
  __shared__ __align__(16) float As[BK][BM];
  __shared__ __align__(16) float Bs[BK][BN];

  const int M = d.M, N = d.N, K = d.K;
  const std::int64_t batch = blockIdx.z;
  A += batch * d.a_batch_stride;
  B += batch * d.b_batch_stride;
  C += batch * static_cast<std::int64_t>(M) * N;

  const int tid = threadIdx.x;
  const int tx = tid % 16, ty = tid / 16;
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

  float acc[TM][TN];
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += BK) {
    if (VEC) {
      // A tile 64x16: thread t loads 4 consecutive k of row t/4 and scatters them k-major.
      {
        const int m = tid / 4, kk = (tid % 4) * 4;
        const int gm = row0 + m, gk = k0 + kk;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm < M && gk < K) v = *reinterpret_cast<const float4*>(A + static_cast<std::int64_t>(gm) * K + gk);
        As[kk + 0][m] = v.x;
        As[kk + 1][m] = v.y;
        As[kk + 2][m] = v.z;
        As[kk + 3][m] = v.w;
      }
      // B tile 16x64: thread t loads 4 consecutive n of row t/16.
      {
        const int bk = tid / 16, bn = (tid % 16) * 4;
        const int gk = k0 + bk, gn = col0 + bn;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gk < K && gn < N) v = *reinterpret_cast<const float4*>(B + static_cast<std::int64_t>(gk) * N + gn);
        *reinterpret_cast<float4*>(&Bs[bk][bn]) = v;
      }
    } else {
      for (int e = tid; e < BM * BK; e += 256) {
        const int m = e / BK, kk = e % BK;
        const int gm = row0 + m, gk = k0 + kk;
        float v = 0.0f;
        if (gm < M && gk < K) v = d.trans_a ? A[static_cast<std::int64_t>(gk) * M + gm] : A[static_cast<std::int64_t>(gm) * K + gk];
        As[kk][m] = v;
      }
      for (int e = tid; e < BK * BN; e += 256) {
        const int bk = e / BN, bn = e % BN;
        const int gk = k0 + bk, gn = col0 + bn;
        float v = 0.0f;
        if (gk < K && gn < N) v = d.trans_b ? B[static_cast<std::int64_t>(gn) * K + gk] : B[static_cast<std::int64_t>(gk) * N + gn];
        Bs[bk][bn] = v;
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
      for (int i = 0; i < TM; ++i) a[i] = As[kk][ty * TM + i];
      for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx * TN + j];
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }

  // Epilogue: bias and ReLU are fused into the store, so the activation never round-trips.
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const int gm = row0 + ty * TM + i, gn = col0 + tx * TN + j;
      if (gm < M && gn < N) {
        float v = acc[i][j];
        if (bias != nullptr) v += bias[gn];
        if (d.relu) v = fmaxf(v, 0.0f);
        C[static_cast<std::int64_t>(gm) * N + gn] = v;
      }
    }
}

// ---------------------------------------------------------------------------------------
// FP16 on Tensor Cores (WMMA 16x16x16, fp32 accumulate). A block has 4 warps; each warp owns
// one 16x16 tile of C and, per k-step, stages its A and B tiles through shared memory
// (zero-padding at the edges and honouring transposes) so any M, N, K works, then issues one
// mma. The accumulator tile is written to shared memory and the bias/ReLU epilogue rounds
// to half once.
// ---------------------------------------------------------------------------------------
constexpr int kWarpsPerBlock = 4;

__global__ void __launch_bounds__(32 * kWarpsPerBlock)
    hgemm_wmma_kernel(const __half* __restrict__ A, const __half* __restrict__ B, const __half* __restrict__ bias,
                      __half* __restrict__ C, GemmDesc d) {
  using namespace nvcuda;
  __shared__ __align__(32) __half As[kWarpsPerBlock][16 * 16];
  __shared__ __align__(32) __half Bs[kWarpsPerBlock][16 * 16];
  __shared__ __align__(32) float Cs[kWarpsPerBlock][16 * 16];

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int tile_n = blockIdx.x * kWarpsPerBlock + warp, tile_m = blockIdx.y;
  const int M = d.M, N = d.N, K = d.K;
  if (tile_n * 16 >= N) return;  // uniform across the warp

  const std::int64_t batch = blockIdx.z;
  A += batch * d.a_batch_stride;
  B += batch * d.b_batch_stride;
  C += batch * static_cast<std::int64_t>(M) * N;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  const __half zero = __float2half_rn(0.0f);

  for (int k0 = 0; k0 < K; k0 += 16) {
    for (int e = lane; e < 256; e += 32) {
      const int r = e / 16, c = e % 16;
      const int gm = tile_m * 16 + r, gk = k0 + c;   // A tile element (row m, k)
      __half av = zero;
      if (gm < M && gk < K) av = d.trans_a ? A[static_cast<std::int64_t>(gk) * M + gm] : A[static_cast<std::int64_t>(gm) * K + gk];
      As[warp][e] = av;
      const int bk = k0 + r, gn = tile_n * 16 + c;   // B tile element (k, column n)
      __half bv = zero;
      if (bk < K && gn < N) bv = d.trans_b ? B[static_cast<std::int64_t>(gn) * K + bk] : B[static_cast<std::int64_t>(bk) * N + gn];
      Bs[warp][e] = bv;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
    wmma::load_matrix_sync(fa, As[warp], 16);
    wmma::load_matrix_sync(fb, Bs[warp], 16);
    wmma::mma_sync(acc, fa, fb, acc);
    __syncwarp();
  }

  wmma::store_matrix_sync(Cs[warp], acc, 16, wmma::mem_row_major);
  __syncwarp();
  for (int e = lane; e < 256; e += 32) {
    const int gm = tile_m * 16 + e / 16, gn = tile_n * 16 + e % 16;
    if (gm < M && gn < N) {
      float v = Cs[warp][e];
      if (bias != nullptr) v += __half2float(bias[gn]);
      if (d.relu) v = fmaxf(v, 0.0f);
      C[static_cast<std::int64_t>(gm) * N + gn] = __float2half_rn(v);
    }
  }
}

}  // namespace

void gemm(DType dtype, const void* a, const void* b, const void* bias, void* c, const GemmDesc& d, StreamHandle s) {
  if (d.M <= 0 || d.N <= 0 || d.K <= 0 || d.batch <= 0) throw std::invalid_argument("gemm: empty problem");
  if (dtype == DType::FP32) {
    const bool vec = !d.trans_a && !d.trans_b && d.K % 4 == 0 && d.N % 4 == 0 && d.a_batch_stride % 4 == 0 &&
                     d.b_batch_stride % 4 == 0 && detail::aligned(a, 16) && detail::aligned(b, 16);
    const dim3 grid(static_cast<unsigned>((d.N + BN - 1) / BN), static_cast<unsigned>((d.M + BM - 1) / BM),
                    static_cast<unsigned>(d.batch));
    const dim3 block(256);
    if (vec) {
      CUTC_LAUNCH(sgemm_kernel<true>, grid, block, s, static_cast<const float*>(a), static_cast<const float*>(b),
                  static_cast<const float*>(bias), static_cast<float*>(c), d);
    } else {
      CUTC_LAUNCH(sgemm_kernel<false>, grid, block, s, static_cast<const float*>(a), static_cast<const float*>(b),
                  static_cast<const float*>(bias), static_cast<float*>(c), d);
    }
    CUTC_CHECK_LAUNCH();
  } else if (dtype == DType::FP16) {
    const dim3 grid(static_cast<unsigned>((d.N + 16 * kWarpsPerBlock - 1) / (16 * kWarpsPerBlock)),
                    static_cast<unsigned>((d.M + 15) / 16), static_cast<unsigned>(d.batch));
    const dim3 block(32 * kWarpsPerBlock);
    CUTC_LAUNCH(hgemm_wmma_kernel, grid, block, s, static_cast<const __half*>(a), static_cast<const __half*>(b),
                static_cast<const __half*>(bias), static_cast<__half*>(c), d);
    CUTC_CHECK_LAUNCH();
  } else {
    throw std::invalid_argument("gemm supports fp32 and fp16 only");
  }
}

}  // namespace cutc::kernels
