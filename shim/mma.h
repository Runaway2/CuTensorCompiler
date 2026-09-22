// CPU emulation of nvcuda::wmma (see cuda_runtime.h). Every lane of the warp holds the
// *whole* fragment, so no cross-lane communication is needed: load/mma/store are executed
// redundantly by all 32 lanes and produce identical results. This checks the kernel's tile
// indexing, leading dimensions and epilogue, not the hardware's per-lane data layout.
#pragma once

#include <cuda_fp16.h>

namespace nvcuda::wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
  float v[16 * 16];  // decoded values: A is MxK, B is KxN, accumulator is MxN (row-major)
};

namespace detail {
inline float decode(__half h) { return __half2float(h); }
inline float decode(float f) { return f; }
template <int Rows, int Cols, class T, class Frag>
void load(Frag& f, const T* p, unsigned ldm, bool col_major_mem) {
  for (int r = 0; r < Rows; ++r)
    for (int c = 0; c < Cols; ++c) f.v[r * Cols + c] = decode(col_major_mem ? p[c * ldm + r] : p[r * ldm + c]);
}
}  // namespace detail

template <int M, int N, int K, class T, class L>
void load_matrix_sync(fragment<matrix_a, M, N, K, T, L>& f, const T* p, unsigned ldm) {
  detail::load<M, K>(f, p, ldm, std::is_same_v<L, col_major>);
}
template <int M, int N, int K, class T, class L>
void load_matrix_sync(fragment<matrix_b, M, N, K, T, L>& f, const T* p, unsigned ldm) {
  detail::load<K, N>(f, p, ldm, std::is_same_v<L, col_major>);
}
template <int M, int N, int K, class T>
void load_matrix_sync(fragment<accumulator, M, N, K, T>& f, const T* p, unsigned ldm, layout_t l) {
  detail::load<M, N>(f, p, ldm, l == mem_col_major);
}
template <int M, int N, int K, class T, class U>
void fill_fragment(fragment<accumulator, M, N, K, T>& f, U value) {
  for (int i = 0; i < M * N; ++i) f.v[i] = static_cast<float>(value);
}
template <int M, int N, int K, class T, class LA, class LB>
void mma_sync(fragment<accumulator, M, N, K, T>& d, const fragment<matrix_a, M, N, K, __half, LA>& a,
              const fragment<matrix_b, M, N, K, __half, LB>& b, const fragment<accumulator, M, N, K, T>& c) {
  float out[16 * 16];
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float acc = c.v[i * N + j];
      for (int k = 0; k < K; ++k) acc += a.v[i * K + k] * b.v[k * N + j];
      out[i * N + j] = acc;
    }
  for (int i = 0; i < M * N; ++i) d.v[i] = out[i];
}
template <int M, int N, int K, class T>
void store_matrix_sync(T* p, const fragment<accumulator, M, N, K, T>& f, unsigned ldm, layout_t l) {
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c) (l == mem_col_major ? p[c * ldm + r] : p[r * ldm + c]) = f.v[r * N + c];
}

}  // namespace nvcuda::wmma
