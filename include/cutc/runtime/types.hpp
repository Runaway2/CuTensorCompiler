#pragma once

// Opaque CUDA handle types, forward-declared so that public headers (and everything
// under ir/, frontend/) build without the CUDA toolkit installed. These are the exact
// types behind cudaStream_t / cudaEvent_t.
struct CUstream_st;
struct CUevent_st;

namespace cutc {
using StreamHandle = CUstream_st*;  // == cudaStream_t; nullptr is the default stream
using EventHandle = CUevent_st*;    // == cudaEvent_t
}  // namespace cutc
