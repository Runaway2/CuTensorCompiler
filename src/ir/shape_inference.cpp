#include <cutc/ir/shape_inference.hpp>

#include <algorithm>
#include <string>

#include <cutc/ir/error.hpp>

namespace cutc {

namespace {

[[noreturn]] void fail(OpKind op, const std::string& msg) {
  throw CompileError(std::string(to_string(op)) + ": " + msg);
}

void check(bool cond, OpKind op, const std::string& msg) {
  if (!cond) fail(op, msg);
}

void expect_arity(OpKind op, std::span<const TensorDesc> in, std::size_t lo, std::size_t hi) {
  if (in.size() < lo || in.size() > hi) {
    fail(op, "expected " + (lo == hi ? std::to_string(lo) : std::to_string(lo) + ".." + std::to_string(hi)) +
                 " input(s), got " + std::to_string(in.size()));
  }
}

void expect_same_dtype(OpKind op, const TensorDesc& a, const TensorDesc& b) {
  check(a.dtype == b.dtype, op,
        "dtype mismatch: " + std::string(to_string(a.dtype)) + " vs " + std::string(to_string(b.dtype)));
}

// Two extents must agree unless one is dynamic; returns the known one (or dynamic).
Dim unify(OpKind op, Dim a, Dim b, const char* what) {
  if (a == kDynamic) return b;
  if (b == kDynamic) return a;
  check(a == b, op, std::string(what) + " mismatch: " + std::to_string(a) + " vs " + std::to_string(b));
  return a;
}

Shape prefix(const Shape& s, std::size_t n) {
  return Shape(std::vector<Dim>(s.dims().begin(), s.dims().begin() + static_cast<std::ptrdiff_t>(n)));
}

// ---------------------------------------------------------------- MatMul

TensorDesc infer_matmul(OpKind op, const TensorDesc& a, const TensorDesc& b, const Attributes& attrs) {
  expect_same_dtype(op, a, b);
  check(a.rank() >= 2 && b.rank() >= 2, op, "operands must have rank >= 2");
  const bool ta = attrs.get_or<std::int64_t>("transpose_a", 0) != 0;
  const bool tb = attrs.get_or<std::int64_t>("transpose_b", 0) != 0;
  const std::size_t ra = a.rank(), rb = b.rank();
  const Dim m = ta ? a.shape[ra - 1] : a.shape[ra - 2];
  const Dim ka = ta ? a.shape[ra - 2] : a.shape[ra - 1];
  const Dim kb = tb ? b.shape[rb - 1] : b.shape[rb - 2];
  const Dim n = tb ? b.shape[rb - 2] : b.shape[rb - 1];
  unify(op, ka, kb, "contraction dimension (K)");

  const auto batch = broadcast(prefix(a.shape, ra - 2), prefix(b.shape, rb - 2));
  check(batch.has_value(), op, "batch dimensions do not broadcast");
  std::vector<Dim> out(batch->dims().begin(), batch->dims().end());
  out.push_back(m);
  out.push_back(n);
  return TensorDesc::make(Shape(std::move(out)), a.dtype);
}

// ---------------------------------------------------------------- Conv2D

Dim conv_out_extent(OpKind op, Dim in, Dim kernel, Dim stride, Dim pad_lo, Dim pad_hi, Dim dilation) {
  if (in == kDynamic) return kDynamic;
  const Dim effective_kernel = dilation * (kernel - 1) + 1;
  const Dim padded = in + pad_lo + pad_hi;
  check(padded >= effective_kernel, op, "kernel larger than padded input");
  return (padded - effective_kernel) / stride + 1;
}

TensorDesc infer_conv2d(OpKind op, std::span<const TensorDesc> in, const Attributes& attrs) {
  expect_arity(op, in, 2, 3);
  const TensorDesc& x = in[0];
  const TensorDesc& w = in[1];
  check(x.rank() == 4 && w.rank() == 4, op, "input and weight must have rank 4");
  check(x.layout != Layout::Generic, op, "input must be NCHW or NHWC");
  expect_same_dtype(op, x, w);

  const auto strides = attrs.get_or<std::vector<std::int64_t>>("strides", {1, 1});
  const auto pads = attrs.get_or<std::vector<std::int64_t>>("pads", {0, 0, 0, 0});  // top,left,bottom,right
  const auto dil = attrs.get_or<std::vector<std::int64_t>>("dilations", {1, 1});
  const std::int64_t group = attrs.get_or<std::int64_t>("group", 1);
  check(strides.size() == 2 && dil.size() == 2 && pads.size() == 4, op,
        "strides/dilations need 2 entries and pads needs 4 (top,left,bottom,right)");
  check(strides[0] >= 1 && strides[1] >= 1 && dil[0] >= 1 && dil[1] >= 1, op,
        "strides and dilations must be >= 1");
  check(std::all_of(pads.begin(), pads.end(), [](auto p) { return p >= 0; }), op, "pads must be >= 0");
  check(group >= 1, op, "group must be >= 1");

  const Dim c_in = x.shape[1];
  const Dim o = w.shape[0], c_per_group = w.shape[1], kh = w.shape[2], kw = w.shape[3];
  check(kh != kDynamic && kw != kDynamic, op, "kernel height/width must be static");
  if (c_in != kDynamic && c_per_group != kDynamic) {
    check(c_in == c_per_group * group, op,
          "input channels (" + std::to_string(c_in) + ") != weight channels (" +
              std::to_string(c_per_group) + ") * group (" + std::to_string(group) + ")");
  }
  if (o != kDynamic) check(o % group == 0, op, "output channels must be divisible by group");

  if (in.size() == 3) {
    const TensorDesc& b = in[2];
    check(b.rank() == 1, op, "bias must have rank 1");
    expect_same_dtype(op, x, b);
    unify(op, b.shape[0], o, "bias length vs output channels");
  }

  const Dim ho = conv_out_extent(op, x.shape[2], kh, strides[0], pads[0], pads[2], dil[0]);
  const Dim wo = conv_out_extent(op, x.shape[3], kw, strides[1], pads[1], pads[3], dil[1]);
  return TensorDesc::make(Shape{x.shape[0], o, ho, wo}, x.dtype, x.layout);
}

// ------------------------------------------------------------- BatchNorm

TensorDesc infer_batchnorm(OpKind op, std::span<const TensorDesc> in) {
  expect_arity(op, in, 5, 5);
  const TensorDesc& x = in[0];
  check(x.rank() >= 2, op, "input must have rank >= 2 (channel is dimension 1)");
  Dim channels = x.shape[1];
  for (std::size_t i = 1; i < 5; ++i) {
    check(in[i].rank() == 1, op, "scale/bias/mean/var must have rank 1");
    check(in[i].dtype == x.dtype, op, "scale/bias/mean/var must have the same dtype as the input");
    channels = unify(op, channels, in[i].shape[0], "channel count");
  }
  return x;
}

// ------------------------------------------------------------------- Add

TensorDesc infer_add(OpKind op, const TensorDesc& a, const TensorDesc& b) {
  expect_same_dtype(op, a, b);
  const auto out = broadcast(a.shape, b.shape);
  check(out.has_value(), op, "shapes " + a.shape.to_string() + " and " + b.shape.to_string() + " do not broadcast");
  if (out->rank() != 4) return TensorDesc::make(*out, a.dtype);
  // Rank-4 result: rank-4 operands must agree on the physical layout.
  std::optional<Layout> layout;
  for (const TensorDesc* t : {&a, &b}) {
    if (t->rank() != 4) continue;
    check(!layout || *layout == t->layout, op,
          "operand layouts differ (" + std::string(to_string(*layout)) + " vs " +
              std::string(to_string(t->layout)) + "); insert a LayoutTransform");
    layout = t->layout;
  }
  return TensorDesc::make(*out, a.dtype, layout);
}

// --------------------------------------------------------------- Softmax

TensorDesc infer_softmax(OpKind op, const TensorDesc& x, const Attributes& attrs) {
  const std::int64_t rank = static_cast<std::int64_t>(x.rank());
  check(rank >= 1, op, "input must have rank >= 1");
  std::int64_t axis = attrs.get_or<std::int64_t>("axis", -1);
  if (axis < 0) axis += rank;
  check(axis >= 0 && axis < rank, op, "axis out of range");
  return x;
}

// --------------------------------------------------------------- Reshape

TensorDesc infer_reshape(OpKind op, const TensorDesc& x, const Attributes& attrs) {
  check(x.layout == default_layout(x.rank()), op,
        "input must be in canonical layout (NCHW/Generic); insert a LayoutTransform first");
  const auto& target = attrs.get<std::vector<std::int64_t>>("shape");
  check(!target.empty(), op, "target shape must not be empty");

  std::vector<Dim> out(target.size());
  int infer_at = -1;
  for (std::size_t i = 0; i < target.size(); ++i) {
    if (target[i] == 0) {
      check(i < x.rank(), op, "0 (copy dim) at position " + std::to_string(i) + " exceeds input rank");
      out[i] = x.shape[i];
    } else if (target[i] == -1) {
      check(infer_at < 0, op, "at most one dimension can be -1");
      infer_at = static_cast<int>(i);
      out[i] = kDynamic;
    } else {
      check(target[i] > 0, op, "invalid target dimension " + std::to_string(target[i]));
      out[i] = target[i];
    }
  }

  const auto in_elems = x.shape.num_elements();
  // A fully static input means every copied (0) dim is static too, so the target can be resolved.
  if (in_elems) {
    std::int64_t known = 1;
    for (std::size_t i = 0; i < out.size(); ++i)
      if (static_cast<int>(i) != infer_at) known *= out[i];
    if (infer_at >= 0) {
      check(known > 0 && *in_elems % known == 0, op,
            "cannot infer -1: " + std::to_string(*in_elems) + " elements not divisible by " + std::to_string(known));
      out[static_cast<std::size_t>(infer_at)] = *in_elems / known;
    } else {
      check(known == *in_elems, op,
            "element count changes: " + std::to_string(*in_elems) + " -> " + std::to_string(known));
    }
  }
  return TensorDesc::make(Shape(std::move(out)), x.dtype);
}

// -------------------------------------------------------- LayoutTransform

TensorDesc infer_layout_transform(OpKind op, const TensorDesc& x, const Attributes& attrs) {
  check(x.rank() == 4, op, "input must have rank 4");
  const auto raw = attrs.get<std::int64_t>("target_layout");
  check(raw == static_cast<std::int64_t>(Layout::NCHW) || raw == static_cast<std::int64_t>(Layout::NHWC), op,
        "target_layout must be NCHW or NHWC");
  return x.with_layout(static_cast<Layout>(raw));
}

}  // namespace

std::vector<TensorDesc> infer_output_descs(OpKind op, std::span<const TensorDesc> in, const Attributes& attrs) {
  switch (op) {
    case OpKind::MatMul:
      expect_arity(op, in, 2, 2);
      return {infer_matmul(op, in[0], in[1], attrs)};

    case OpKind::FusedMatMulBiasReLU: {
      expect_arity(op, in, 3, 3);
      TensorDesc out = infer_matmul(op, in[0], in[1], attrs);
      expect_same_dtype(op, out, in[2]);
      const auto b = broadcast(out.shape, in[2].shape);
      check(b.has_value() && *b == out.shape, op,
            "bias " + in[2].shape.to_string() + " must broadcast to the matmul result " + out.shape.to_string());
      return {std::move(out)};
    }

    case OpKind::Conv2D:
      return {infer_conv2d(op, in, attrs)};

    case OpKind::ReLU:
      expect_arity(op, in, 1, 1);
      return {in[0]};

    case OpKind::BatchNorm:
      return {infer_batchnorm(op, in)};

    case OpKind::Add:
    case OpKind::FusedAddReLU:
      expect_arity(op, in, 2, 2);
      return {infer_add(op, in[0], in[1])};

    case OpKind::Softmax:
      expect_arity(op, in, 1, 1);
      return {infer_softmax(op, in[0], attrs)};

    case OpKind::Reshape:
      expect_arity(op, in, 1, 1);
      return {infer_reshape(op, in[0], attrs)};

    case OpKind::LayoutTransform:
      expect_arity(op, in, 1, 1);
      return {infer_layout_transform(op, in[0], attrs)};
  }
  fail(op, "unknown op");
}

}  // namespace cutc
