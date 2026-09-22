#include <cutc/reference/cpu_ops.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

#include <cutc/ir/half.hpp>

namespace cutc {

namespace {

// Physical offset of every logical (row-major) index.
std::vector<std::size_t> physical_offsets(const TensorDesc& d) {
  const auto n = static_cast<std::size_t>(*d.shape.num_elements());
  std::vector<std::size_t> off(n);
  const std::size_t rank = d.rank();
  std::vector<Dim> coord(rank, 0);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t o = 0;
    for (std::size_t k = 0; k < rank; ++k) o += static_cast<std::size_t>(coord[k] * d.strides[k]);
    off[i] = o;
    for (std::size_t k = rank; k-- > 0;) {  // odometer increment
      if (++coord[k] < d.shape[k]) break;
      coord[k] = 0;
    }
  }
  return off;
}

// For each element of `out`, the logical index of the broadcast source element in `in`.
std::vector<std::size_t> broadcast_map(const Shape& in, const Shape& out) {
  const auto n = static_cast<std::size_t>(*out.num_elements());
  const std::size_t r = out.rank(), off = r - in.rank();
  std::vector<std::size_t> in_stride(r, 0);
  std::size_t stride = 1;
  for (std::size_t k = in.rank(); k-- > 0;) {
    in_stride[off + k] = in[k] == 1 ? 0 : stride;
    stride *= static_cast<std::size_t>(in[k]);
  }
  std::vector<std::size_t> map(n);
  std::vector<Dim> coord(r, 0);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t o = 0;
    for (std::size_t k = 0; k < r; ++k) o += static_cast<std::size_t>(coord[k]) * in_stride[k];
    map[i] = o;
    for (std::size_t k = r; k-- > 0;) {
      if (++coord[k] < out[k]) break;
      coord[k] = 0;
    }
  }
  return map;
}

std::size_t count(const Shape& s) { return static_cast<std::size_t>(*s.num_elements()); }

using Vec = std::vector<float>;

Vec matmul(const Shape& sa, const Vec& a, const Shape& sb, const Vec& b, const Shape& so, bool ta, bool tb) {
  const std::size_t ra = sa.rank(), ro = so.rank();
  const auto M = static_cast<std::size_t>(so[ro - 2]), N = static_cast<std::size_t>(so[ro - 1]);
  const auto K = static_cast<std::size_t>(ta ? sa[ra - 2] : sa[ra - 1]);
  const Shape batch_out(std::vector<Dim>(so.dims().begin(), so.dims().end() - 2));
  const Shape batch_a(std::vector<Dim>(sa.dims().begin(), sa.dims().end() - 2));
  const Shape batch_b(std::vector<Dim>(sb.dims().begin(), sb.dims().end() - 2));
  const auto map_a = broadcast_map(batch_a, batch_out);
  const auto map_b = broadcast_map(batch_b, batch_out);
  const std::size_t mk = M * K, kn = K * N;
  Vec out(count(so), 0.f);
  for (std::size_t bi = 0; bi < count(batch_out); ++bi) {
    const float* A = a.data() + map_a[bi] * mk;
    const float* B = b.data() + map_b[bi] * kn;
    float* C = out.data() + bi * M * N;
    for (std::size_t m = 0; m < M; ++m)
      for (std::size_t n = 0; n < N; ++n) {
        float acc = 0.f;
        for (std::size_t k = 0; k < K; ++k)
          acc += (ta ? A[k * M + m] : A[m * K + k]) * (tb ? B[n * K + k] : B[k * N + n]);
        C[m * N + n] = acc;
      }
  }
  return out;
}

Vec conv2d(const Shape& sx, const Vec& x, const Shape& sw, const Vec& w, const Vec* bias, const Shape& so,
           const Attributes& at) {
  const auto strides = at.get_or<std::vector<std::int64_t>>("strides", {1, 1});
  const auto pads = at.get_or<std::vector<std::int64_t>>("pads", {0, 0, 0, 0});
  const auto dil = at.get_or<std::vector<std::int64_t>>("dilations", {1, 1});
  const std::int64_t group = at.get_or<std::int64_t>("group", 1);
  const std::int64_t N = so[0], O = so[1], HO = so[2], WO = so[3];
  const std::int64_t C = sx[1], H = sx[2], W = sx[3];
  const std::int64_t CG = sw[1], KH = sw[2], KW = sw[3];
  const std::int64_t og = O / group;
  Vec out(count(so));
  for (std::int64_t n = 0; n < N; ++n)
    for (std::int64_t o = 0; o < O; ++o) {
      const std::int64_t g = o / og;
      for (std::int64_t oh = 0; oh < HO; ++oh)
        for (std::int64_t ow = 0; ow < WO; ++ow) {
          float acc = bias ? (*bias)[static_cast<std::size_t>(o)] : 0.f;
          for (std::int64_t c = 0; c < CG; ++c)
            for (std::int64_t kh = 0; kh < KH; ++kh) {
              const std::int64_t ih = oh * strides[0] - pads[0] + kh * dil[0];
              if (ih < 0 || ih >= H) continue;
              for (std::int64_t kw = 0; kw < KW; ++kw) {
                const std::int64_t iw = ow * strides[1] - pads[1] + kw * dil[1];
                if (iw < 0 || iw >= W) continue;
                const std::int64_t ci = g * CG + c;
                acc += x[static_cast<std::size_t>(((n * C + ci) * H + ih) * W + iw)] *
                       w[static_cast<std::size_t>(((o * CG + c) * KH + kh) * KW + kw)];
              }
            }
          out[static_cast<std::size_t>(((n * O + o) * HO + oh) * WO + ow)] = acc;
        }
    }
  return out;
}

Vec elementwise_add(const Shape& sa, const Vec& a, const Shape& sb, const Vec& b, const Shape& so, bool relu) {
  const auto ma = broadcast_map(sa, so), mb = broadcast_map(sb, so);
  Vec out(count(so));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float v = a[ma[i]] + b[mb[i]];
    out[i] = relu ? std::fmax(v, 0.f) : v;
  }
  return out;
}

}  // namespace

// ------------------------------------------------------------- conversion

std::vector<float> logical_values(const HostTensor& t) {
  const auto off = physical_offsets(t.desc);
  Vec out(off.size());
  for (std::size_t i = 0; i < off.size(); ++i) out[i] = t.data[off[i]];
  return out;
}

HostTensor make_host_tensor(TensorDesc desc, std::span<const float> values) {
  require(desc.is_contiguous() && desc.shape.is_static(), "make_host_tensor: needs a dense static tensor");
  require(desc.dtype != DType::INT8, "make_host_tensor: INT8 tensors are not supported by the reference");
  require(values.size() == count(desc.shape), "make_host_tensor: wrong number of values");
  const auto off = physical_offsets(desc);
  HostTensor t{desc, Vec(values.size())};
  for (std::size_t i = 0; i < off.size(); ++i)
    t.data[off[i]] = desc.dtype == DType::FP16 ? round_to_half(values[i]) : values[i];
  return t;
}

HostTensor decode_constant(const TensorDesc& desc, const ConstantData& data) {
  require(desc.dtype != DType::INT8, "decode_constant: INT8 not supported");
  require(desc.size_bytes() == data.size_bytes(), "decode_constant: size mismatch");
  HostTensor t{desc, Vec(data.size_bytes() / size_of(desc.dtype))};
  if (desc.dtype == DType::FP32) {
    std::memcpy(t.data.data(), data.bytes().data(), data.size_bytes());
  } else {
    const auto h = data.as<std::uint16_t>();
    for (std::size_t i = 0; i < h.size(); ++i) t.data[i] = half_to_float(h[i]);
  }
  return t;
}

std::shared_ptr<const ConstantData> encode_constant(const HostTensor& t) {
  require(t.desc.dtype != DType::INT8, "encode_constant: INT8 not supported");
  if (t.desc.dtype == DType::FP32) return ConstantData::from_values(std::span<const float>(t.data));
  std::vector<std::uint16_t> h(t.data.size());
  for (std::size_t i = 0; i < h.size(); ++i) h[i] = float_to_half(t.data[i]);
  return ConstantData::from_values(std::span<const std::uint16_t>(h));
}

std::vector<std::byte> relayout_bytes(const TensorDesc& from, const TensorDesc& to, std::span<const std::byte> bytes) {
  require(from.shape == to.shape && from.dtype == to.dtype, "relayout_bytes: shape/dtype differ");
  require(from.is_contiguous() && to.is_contiguous() && from.shape.is_static(), "relayout_bytes: dense static tensors only");
  const std::size_t es = size_of(from.dtype);
  require(bytes.size() == count(from.shape) * es, "relayout_bytes: wrong size");
  const auto src = physical_offsets(from), dst = physical_offsets(to);
  std::vector<std::byte> out(bytes.size());
  for (std::size_t i = 0; i < src.size(); ++i) std::memcpy(out.data() + dst[i] * es, bytes.data() + src[i] * es, es);
  return out;
}

// ---------------------------------------------------------------- run_op

bool reference_supports(OpKind, DType dtype) noexcept { return dtype != DType::INT8; }

std::vector<HostTensor> run_op(OpKind op, const Attributes& at, std::span<const HostTensor> in,
                               std::span<const TensorDesc> out_descs) {
  require(!out_descs.empty() && out_descs[0].shape.is_static(), "run_op: needs static output shapes");
  const TensorDesc& od = out_descs[0];
  std::vector<Vec> x;  // logical inputs
  for (const HostTensor& t : in) {
    require(t.desc.dtype != DType::INT8, "run_op: INT8 not supported by the reference");
    x.push_back(logical_values(t));
  }
  const auto shape = [&](std::size_t i) -> const Shape& { return in[i].desc.shape; };
  const bool ta = at.get_or<std::int64_t>("transpose_a", 0) != 0;
  const bool tb = at.get_or<std::int64_t>("transpose_b", 0) != 0;

  Vec out;
  switch (op) {
    case OpKind::MatMul:
      out = matmul(shape(0), x[0], shape(1), x[1], od.shape, ta, tb);
      break;
    case OpKind::FusedMatMulBiasReLU: {
      out = matmul(shape(0), x[0], shape(1), x[1], od.shape, ta, tb);
      const auto bm = broadcast_map(shape(2), od.shape);
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::fmax(out[i] + x[2][bm[i]], 0.f);
      break;
    }
    case OpKind::Conv2D:
      out = conv2d(shape(0), x[0], shape(1), x[1], in.size() == 3 ? &x[2] : nullptr, od.shape, at);
      break;
    case OpKind::ReLU:
      out = x[0];
      for (float& v : out) v = std::fmax(v, 0.f);
      break;
    case OpKind::BatchNorm: {
      const double eps = at.get_or<double>("epsilon", 1e-5);
      const Shape& s = shape(0);
      std::size_t inner = 1;
      for (std::size_t k = 2; k < s.rank(); ++k) inner *= static_cast<std::size_t>(s[k]);
      const auto C = static_cast<std::size_t>(s[1]);
      out = x[0];
      for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t c = (i / inner) % C;
        const float inv = 1.f / std::sqrt(x[4][c] + static_cast<float>(eps));
        out[i] = (out[i] - x[3][c]) * inv * x[1][c] + x[2][c];
      }
      break;
    }
    case OpKind::Add:
      out = elementwise_add(shape(0), x[0], shape(1), x[1], od.shape, false);
      break;
    case OpKind::FusedAddReLU:
      out = elementwise_add(shape(0), x[0], shape(1), x[1], od.shape, true);
      break;
    case OpKind::Softmax: {
      const Shape& s = shape(0);
      std::int64_t axis = at.get_or<std::int64_t>("axis", -1);
      if (axis < 0) axis += static_cast<std::int64_t>(s.rank());
      std::size_t outer = 1, inner = 1;
      for (std::int64_t k = 0; k < axis; ++k) outer *= static_cast<std::size_t>(s[static_cast<std::size_t>(k)]);
      for (std::size_t k = static_cast<std::size_t>(axis) + 1; k < s.rank(); ++k) inner *= static_cast<std::size_t>(s[k]);
      const auto len = static_cast<std::size_t>(s[static_cast<std::size_t>(axis)]);
      out = x[0];
      for (std::size_t o = 0; o < outer; ++o)
        for (std::size_t i = 0; i < inner; ++i) {
          float mx = -INFINITY, sum = 0.f;
          for (std::size_t k = 0; k < len; ++k) mx = std::max(mx, x[0][(o * len + k) * inner + i]);
          for (std::size_t k = 0; k < len; ++k) sum += std::exp(x[0][(o * len + k) * inner + i] - mx);
          for (std::size_t k = 0; k < len; ++k)
            out[(o * len + k) * inner + i] = std::exp(x[0][(o * len + k) * inner + i] - mx) / sum;
        }
      break;
    }
    case OpKind::Reshape:
    case OpKind::LayoutTransform:
      out = x[0];  // identical logical values; only the physical layout (od) differs
      break;
  }
  return {make_host_tensor(od, out)};
}

std::vector<HostTensor> evaluate(const Graph& g, const std::unordered_map<std::string, HostTensor>& inputs) {
  std::unordered_map<std::uint32_t, HostTensor> values;
  for (TensorId id : g.tensor_ids()) {
    const Tensor& t = g.tensor(id);
    if (t.kind() == TensorKind::Input) {
      const auto it = inputs.find(t.name());
      require(it != inputs.end(), "evaluate: missing input '" + t.name() + "'");
      require(it->second.desc == t.desc(), "evaluate: input '" + t.name() + "' has the wrong descriptor");
      values.emplace(id.value, it->second);
    } else if (t.kind() == TensorKind::Constant) {
      values.emplace(id.value, decode_constant(t.desc(), *t.data()));
    }
  }
  for (NodeId nid : g.topological_order()) {
    const Node& n = g.node(nid);
    std::vector<HostTensor> in;
    for (TensorId t : n.inputs()) in.push_back(values.at(t.value));
    std::vector<TensorDesc> od;
    for (TensorId t : n.outputs()) od.push_back(g.tensor(t).desc());
    auto res = run_op(n.op(), n.attrs(), in, od);
    for (std::size_t i = 0; i < res.size(); ++i) values.emplace(n.outputs()[i].value, std::move(res[i]));
  }
  std::vector<HostTensor> out;
  for (TensorId t : g.outputs()) out.push_back(values.at(t.value));
  return out;
}

}  // namespace cutc
