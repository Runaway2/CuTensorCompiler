#include <cutc/runtime/static_kernels.hpp>

#include <functional>

#include <cutc/kernels/descriptors.hpp>
#include <cutc/kernels/kernels.hpp>

namespace cutc {
namespace {

using Body = std::function<void(const KernelIO&, StreamHandle)>;

class LambdaKernel final : public IKernel {
 public:
  LambdaKernel(std::string name, Body body) : name_(std::move(name)), body_(std::move(body)) {}
  [[nodiscard]] std::string_view name() const noexcept override { return name_; }
  void launch(const KernelIO& io, StreamHandle stream) override { body_(io, stream); }

 private:
  std::string name_;
  Body body_;
};

const TensorDesc& d(const Graph& g, TensorId t) { return g.tensor(t).desc(); }

// Only rank-4 NCHW<->NHWC is supported (see cutc::kernels::transpose_batched); anything else
// (a no-op transform, or a Generic tensor) is handled as a plain copy.
Body make_layout_transform(const Graph& g, const Node& n) {
  const TensorDesc& x = d(g, n.inputs()[0]);
  const TensorDesc& y = d(g, n.outputs()[0]);
  const std::size_t es = size_of(x.dtype);
  const auto bytes = *y.size_bytes();
  if (x.layout == y.layout) {
    return [bytes](const KernelIO& io, StreamHandle s) { kernels::copy_bytes(io.inputs[0], io.outputs[0], bytes, s); };
  }
  const int batch = static_cast<int>(x.shape[0]);
  const int c = static_cast<int>(x.shape[1]);
  const int hw = static_cast<int>(x.shape[2] * x.shape[3]);
  const bool to_nhwc = x.layout == Layout::NCHW;  // else NHWC -> NCHW
  const int rows = to_nhwc ? c : hw, cols = to_nhwc ? hw : c;
  return [es, batch, rows, cols](const KernelIO& io, StreamHandle s) {
    kernels::transpose_batched(static_cast<int>(es), io.inputs[0], io.outputs[0], batch, rows, cols, s);
  };
}

Body make_reshape(const Graph& g, const Node& n) {
  const auto bytes = *d(g, n.outputs()[0]).size_bytes();
  // The memory planner aliases most Reshapes onto their input's storage (see plan_memory);
  // when it does, input and output resolve to the same address and there is nothing to do.
  return [bytes](const KernelIO& io, StreamHandle s) {
    if (io.inputs[0] != io.outputs[0]) kernels::copy_bytes(io.inputs[0], io.outputs[0], bytes, s);
  };
}

Body make_elementwise(const Graph& g, const Node& n, kernels::EwOp op) {
  const TensorDesc& out = d(g, n.outputs()[0]);
  const TensorDesc& a = d(g, n.inputs()[0]);
  const TensorDesc& b = op == kernels::EwOp::ReLU ? a : d(g, n.inputs()[1]);
  const auto desc = kernels::make_elem_desc(out, a, b);
  const DType dt = out.dtype;
  const bool unary = op == kernels::EwOp::ReLU;
  return [op, dt, desc, unary](const KernelIO& io, StreamHandle s) {
    kernels::elementwise(op, dt, io.inputs[0], unary ? nullptr : io.inputs[1], io.outputs[0], desc, s);
  };
}

Body make_gemm(const Graph& g, const Node& n, bool relu) {
  const TensorDesc& a = d(g, n.inputs()[0]);
  const TensorDesc& b = d(g, n.inputs()[1]);
  const TensorDesc& out = d(g, n.outputs()[0]);
  const auto desc = kernels::make_gemm_desc(a, b, out, n.attrs(), relu);
  const DType dt = out.dtype;
  const bool has_bias = n.inputs().size() == 3;
  return [dt, desc, has_bias](const KernelIO& io, StreamHandle s) {
    kernels::gemm(dt, io.inputs[0], io.inputs[1], has_bias ? io.inputs[2] : nullptr, io.outputs[0], desc, s);
  };
}

Body make_conv2d(const Graph& g, const Node& n) {
  const TensorDesc& x = d(g, n.inputs()[0]);
  const TensorDesc& w = d(g, n.inputs()[1]);
  const TensorDesc& y = d(g, n.outputs()[0]);
  const auto desc = kernels::make_conv_desc(x, w, y, n.attrs());
  const DType dt = y.dtype;
  const bool has_bias = n.inputs().size() == 3;
  return [dt, desc, has_bias](const KernelIO& io, StreamHandle s) {
    kernels::conv2d(dt, io.inputs[0], io.inputs[1], has_bias ? io.inputs[2] : nullptr, io.outputs[0], desc, s);
  };
}

Body make_batch_norm(const Graph& g, const Node& n) {
  const TensorDesc& x = d(g, n.inputs()[0]);
  const DType dt = x.dtype;
  const auto numel = *x.shape.num_elements();
  const auto channel_stride = x.strides[1];
  const int channels = static_cast<int>(x.shape[1]);
  const float eps = static_cast<float>(n.attrs().get_or<double>("epsilon", 1e-5));
  return [dt, numel, channel_stride, channels, eps](const KernelIO& io, StreamHandle s) {
    kernels::batch_norm(dt, io.inputs[0], io.inputs[1], io.inputs[2], io.inputs[3], io.inputs[4], io.outputs[0], numel,
                        channel_stride, channels, eps, s);
  };
}

Body make_softmax(const Graph& g, const Node& n) {
  const TensorDesc& x = d(g, n.inputs()[0]);
  std::int64_t axis = n.attrs().get_or<std::int64_t>("axis", -1);
  if (axis < 0) axis += static_cast<std::int64_t>(x.rank());
  require(axis == static_cast<std::int64_t>(x.rank()) - 1,
          "static kernels: softmax is only implemented over the last dimension (got axis " + std::to_string(axis) + ")");
  require(x.is_contiguous(), "static kernels: softmax needs a dense input");
  const int cols = static_cast<int>(x.shape[x.rank() - 1]);
  const auto rows = *x.shape.num_elements() / cols;
  const DType dt = x.dtype;
  return [dt, rows, cols](const KernelIO& io, StreamHandle s) { kernels::softmax_lastdim(dt, io.inputs[0], io.outputs[0], rows, cols, s); };
}

class StaticKernelProvider final : public IKernelProvider {
 public:
  [[nodiscard]] std::string_view name() const noexcept override { return "static"; }

  [[nodiscard]] bool supports(const Node& n, const Graph& g) const override {
    try {
      (void)body_for(n, g);
      return true;
    } catch (const CompileError&) {
      return false;
    }
  }

  [[nodiscard]] std::unique_ptr<IKernel> create(const Node& n, const Graph& g) const override {
    return std::make_unique<LambdaKernel>(n.name(), body_for(n, g));
  }

 private:
  static Body body_for(const Node& n, const Graph& g) {
    for (TensorId t : n.inputs())
      require(d(g, t).dtype != DType::INT8, "static kernels: INT8 is not implemented");
    switch (n.op()) {
      case OpKind::MatMul: return make_gemm(g, n, false);
      case OpKind::FusedMatMulBiasReLU: return make_gemm(g, n, true);
      case OpKind::Conv2D: return make_conv2d(g, n);
      case OpKind::ReLU: return make_elementwise(g, n, kernels::EwOp::ReLU);
      case OpKind::Add: return make_elementwise(g, n, kernels::EwOp::Add);
      case OpKind::FusedAddReLU: return make_elementwise(g, n, kernels::EwOp::AddReLU);
      case OpKind::BatchNorm: return make_batch_norm(g, n);
      case OpKind::Softmax: return make_softmax(g, n);
      case OpKind::Reshape: return make_reshape(g, n);
      case OpKind::LayoutTransform: return make_layout_transform(g, n);
    }
    throw CompileError("static kernels: unknown op");
  }
};

}  // namespace

std::unique_ptr<IKernelProvider> make_static_kernel_provider() { return std::make_unique<StaticKernelProvider>(); }

}  // namespace cutc
