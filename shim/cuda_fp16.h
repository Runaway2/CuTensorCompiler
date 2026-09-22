// CPU emulation of the __half / __half2 subset of cuda_fp16.h (see cuda_runtime.h).
#pragma once

#include <cuda_runtime.h>

#include "../include/cutc/ir/half.hpp"

struct __half {
  unsigned short bits;
};
struct __half2 {
  __half x, y;
};

inline __half __float2half(float f) { return __half{cutc::float_to_half(f)}; }
inline __half __float2half_rn(float f) { return __float2half(f); }
inline float __half2float(__half h) { return cutc::half_to_float(h.bits); }
inline float2 __half22float2(__half2 v) { return {__half2float(v.x), __half2float(v.y)}; }
inline __half2 __floats2half2_rn(float a, float b) { return {__float2half(a), __float2half(b)}; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
