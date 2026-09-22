#pragma once

// Wraps the ahead-of-time-compiled kernel library (cutc/kernels) as IKernelProvider /
// IKernel, so the runtime executor talks to every op through one interface regardless of
// how the kernel is implemented (this provider today; an NVRTC-JIT provider could sit
// alongside it later without the executor changing).
#include <cutc/runtime/kernel.hpp>

namespace cutc {

[[nodiscard]] std::unique_ptr<IKernelProvider> make_static_kernel_provider();

}  // namespace cutc
