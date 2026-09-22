# CuTensorCompiler

A lightweight graph compiler and CUDA runtime for deep-learning inference (C++20, CUDA 12+).

```
Graph (frontend/GraphBuilder)
  │  MatMul, Conv2D, ReLU, BatchNorm, Add, Softmax, Reshape, LayoutTransform
  ▼
Compiler::optimize            passes/: DCE, constant folding, operator fusion, layout opt
  ▼
plan_memory                   runtime/memory_planner.hpp: liveness analysis, arena offsets
  ▼
Compiler::build                runtime/engine.*: binds a kernel per node, allocates device memory
  ▼
Engine::forward_async / synchronize    kernels/*.cu: tiled GEMM, WMMA, fused elementwise, ...
```

## Status: all 6 phases done

| Phase | Scope | Where |
|---|---|---|
| 1 | Graph IR (`Tensor`/`Node`/`Graph`), shape inference, `GraphBuilder`, public interfaces | `include/cutc/ir`, `include/cutc/frontend` |
| 2 | `PassManager`; DCE, constant folding, `MatMul+Bias+ReLU`/`Add+ReLU` fusion, NCHW↔NHWC layout optimization | `include/cutc/passes`, `src/passes` |
| 3 | Liveness analysis + static memory arena / offset assignment; shape specialization | `include/cutc/runtime/memory_planner.hpp`, `include/cutc/ir/specialize.hpp` |
| 4 | CUDA kernels: tiled fp32 GEMM (float4, register blocking), fp16 GEMM on Tensor Cores (`nvcuda::wmma`), fused elementwise (float4/half2), warp-shuffle softmax, direct conv2d, batch norm, transpose/copy | `src/kernels` |
| 5 | Runtime executor (`Engine`), static kernel provider, `Stream`/`Event` RAII wrappers, benchmark harness | `src/runtime` |
| 6 | End-to-end demo: build → optimize → build → run → profile → fork | `examples/main.cpp` |

## Build

Requires **CMake ≥ 3.24** and a **C++20 compiler** (GCC ≥ 11, Clang ≥ 14, MSVC ≥ 19.29 / VS2019 16.10 — `std::barrier`, used by the CPU shim, is the binding constraint). CUDA is optional and auto-detected.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- **With an NVIDIA GPU + CUDA 12+ toolkit**: the above builds real `.cu` kernels via `nvcc` and links `cudart`. Override the target architecture with `-DCMAKE_CUDA_ARCHITECTURES=80` (or a list, `"80;90"`); the default is `native` (the GPUs in the current machine).
- **Without CUDA** (any Linux/macOS/Windows machine — this is how the whole project was developed and tested, on a Mac with no NVIDIA GPU): add `-DCUTC_CUDA_SHIM=ON`. The exact same kernel and runtime `.cu`/`.cpp` sources are then compiled as plain C++ against `shim/`, a CPU emulation of the CUDA runtime, `<cuda_fp16.h>` and `<mma.h>` good enough to run every kernel (including WMMA/Tensor Core code and warp shuffles) with real per-thread semantics. It is a **correctness tool, not a performance one** — each CUDA thread becomes a real OS thread, so it validates every kernel exactly but is far too slow for GPU-sized problems (see `examples/main.cpp`'s comment on why its demo model is tiny).
- **Neither**: only `cutc::core` (the graph IR, passes, memory planner — everything except the kernels and runtime) builds and its tests run; pass `-DCUTC_ENABLE_CUDA=OFF` to skip probing for a CUDA compiler entirely.

```sh
cmake -S . -B build -DCUTC_CUDA_SHIM=ON      # any machine, no GPU needed
cmake --build build -j
ctest --test-dir build --output-on-failure   # ir_tests, pass_tests, memory_tests, kernel_tests, engine_tests
./build/cutc_demo                            # Phase 6 walkthrough
./build/cutc_demo fp16                       # same, in fp16 (exercises the WMMA path + layout optimization)
```

`-DCUTC_WARNINGS_AS_ERRORS=ON` turns on `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror` (`/W4 /WX` on MSVC); left off by default since warning sets differ across GCC/Clang/MSVC and this should build cleanly everywhere without per-compiler tuning.

### Continuous integration

`.github/workflows/ci.yml` builds and tests on **Ubuntu, macOS and Windows** with `CUTC_CUDA_SHIM=ON` (no GPU needed on any of them), plus a separate Ubuntu job that installs the real CUDA 12.4 toolkit and compiles (does not run — GitHub-hosted runners have no GPU) the actual `.cu` kernels with `nvcc`, so a real-CUDA compile regression would be caught even though it can only be *run* on a machine with an NVIDIA GPU. This workflow has not yet executed on GitHub (the project has no remote); push it to a repository to activate it.

## Layout

```
include/cutc/ir/         dtype, shape, layout, tensor_desc, tensor, node, graph, shape_inference, half, specialize
include/cutc/frontend/   graph_builder
include/cutc/passes/     pass, passes (DCE, constant folding, fusion, layout optimization)
include/cutc/kernels/    kernels.hpp (launcher API), descriptors.hpp (IR -> kernel descriptor)
include/cutc/runtime/    types, cuda_check, kernel (IKernel), engine, memory_planner, static_kernels, stream, benchmark
include/cutc/compiler.hpp   public API: parse_onnx / optimize / build
src/ir, src/frontend,       plain C++20 implementations (no CUDA needed)
src/passes, src/reference
src/kernels/*.cu             the actual CUDA kernels (also compile as C++ under the shim)
src/runtime/*.cpp            engine, static kernel provider, stream/event, benchmark
shim/                        CPU emulation of cuda_runtime.h / cuda_fp16.h / mma.h
tests/                       ir_tests, pass_tests, memory_tests (no CUDA); kernel_tests, engine_tests (need cutc::cuda)
examples/main.cpp            Phase 6 demo
```

## Key design decisions

* **Logical vs physical layout.** Rank-4 shapes are always logical `[N, C, H, W]`; `Layout` (NCHW / NHWC) only changes strides. Every kernel (`elementwise`, `conv2d`, `batch_norm`) takes explicit per-logical-dimension strides and is layout-agnostic — the same kernel runs NCHW or NHWC data, or NHWC-relayouted (OHWI) convolution weights.
* **Dynamic dims** are `kDynamic` (-1) and propagate through shape inference; `specialize_shapes()` fixes them to concrete values (re-running inference) before `Compiler::build`, which requires a fully static, valid graph.
* **Memory planning.** `plan_memory()` does liveness analysis over the topological schedule and a greedy largest-first offset assignment (`assign_offsets()`) so non-overlapping-lifetime activations share arena bytes; a `Reshape` that isn't a model output aliases its input's storage rather than getting its own buffer (verified by `verify_plan()`, an independent checker).
* **Kernel/runtime separation.** `cutc::kernels` (`.cu`) never touches the graph IR; `cutc::kernels::descriptors` translates `TensorDesc`/`Attributes` into plain kernel descriptors; `StaticKernelProvider` (`IKernelProvider`) wraps that as one `IKernel` per node. `Engine` only ever calls `IKernel::launch`, so a future NVRTC-JIT provider would plug in without changing the runtime.
* **Correctness harness for CUDA without a GPU.** `shim/` lets the literal `.cu` sources run as CPU threads with real `__syncthreads`/`__syncwarp`/`__shfl_*_sync`/WMMA semantics (WMMA fragments hold decoded values redundantly per lane, which checks tiling/indexing/epilogues, not the hardware's per-lane data layout). Every kernel and the whole `Engine` are tested this way against `src/reference` (an independent, naive fp32 CPU implementation of every op) across fixed cases and hundreds of randomly generated graphs.
* **Stable ids, strong exception safety.** Removed nodes/tensors leave holes; ids are never reused. `Graph` mutators validate before mutating, so a thrown `CompileError` leaves the graph unchanged.
* **API headers need no CUDA.** Stream/event handles are forward-declared (`CUstream_st*`); `cutc::core` builds and its tests run with zero CUDA dependency.
* **Error handling.** Model/IR/build problems throw `CompileError`; CUDA failures throw `CudaError` via `CUDA_CHECK` (`CUDA_CHECK_NOEXCEPT` logs instead, for destructors).

## Known limitations

* Only `MatMul`/`FusedMatMulBiasReLU`, `Conv2D`, `ReLU`, `BatchNorm`, `Add`/`FusedAddReLU`, `Softmax` (last axis only), `Reshape` and `LayoutTransform` (NCHW↔NHWC) have kernels; INT8 is IR-only (no arithmetic anywhere, by design — see `reference_supports`/`StaticKernelProvider::supports`).
* `Engine::set_input_shape` throws: this runtime plans memory for a graph's fixed shapes at `Compiler::build` time; call `specialize_shapes()` + `Compiler::build()` again for a different shape instead of rebinding one engine.
* `Compiler::parse_onnx` is declared, not implemented (needs a protobuf reader) — build models with `GraphBuilder`.
* The fp32 GEMM is a textbook shared-memory-tiled kernel (no autotuning/CUTLASS-style multi-stage pipelining); fp16 GEMM does one `mma.sync`-equivalent per 16×16×16 tile per warp (no double buffering).
* Real-GPU performance is unverified end to end: every kernel and the runtime were validated for **correctness** through the CPU shim (this development machine has no NVIDIA GPU); `examples/main.cpp`'s benchmark numbers on the shim are emulation overhead, not representative of real hardware.
