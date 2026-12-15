// Runs every CUDA kernel and compares it against the CPU reference (src/reference). Built
// against real CUDA when available, otherwise against the CPU shim (-DCUTC_CUDA_SHIM=ON), in
// which case the very same .cu sources execute on the host with emulated threads.
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include <cutc/ir/half.hpp>
#include <cutc/ir/shape_inference.hpp>
#include <cutc/kernels/descriptors.hpp>
#include <cutc/kernels/kernels.hpp>
#include <cutc/reference/cpu_ops.hpp>
#include <cutc/runtime/cuda_check.hpp>

#include "test_util.hpp"

using namespace cutc;
using namespace cutc::kernels;

// ------------------------------------------------------------------ helpers

class Dev {
 public:
  explicit Dev(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&p_, bytes ? bytes : 1)); }
  ~Dev() { cudaFree(p_); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  [[nodiscard]] void* get() const { return p_; }

 private:
  void* p_ = nullptr;
};

static std::vector<std::byte> encode(const HostTensor& t) {
  const std::size_t es = size_of(t.desc.dtype);
  std::vector<std::byte> bytes(t.data.size() * es);
  for (std::size_t i = 0; i < t.data.size(); ++i) {
    if (t.desc.dtype == DType::FP32) {
      std::memcpy(bytes.data() + i * 4, &t.data[i], 4);
    } else {
      const std::uint16_t h = float_to_half(t.data[i]);
      std::memcpy(bytes.data() + i * 2, &h, 2);
    }
  }
  return bytes;
}

static void upload(void* dev, const HostTensor& t) {
  const auto bytes = encode(t);
  CUDA_CHECK(cudaMemcpy(dev, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
}

static HostTensor download(const TensorDesc& desc, const void* dev) {
  HostTensor t{desc, std::vector<float>(static_cast<std::size_t>(*desc.shape.num_elements()))};
  std::vector<std::byte> bytes(t.data.size() * size_of(desc.dtype));
  CUDA_CHECK(cudaMemcpy(bytes.data(), dev, bytes.size(), cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < t.data.size(); ++i) {
    if (desc.dtype == DType::FP32) {
      std::memcpy(&t.data[i], bytes.data() + i * 4, 4);
    } else {
      std::uint16_t h;
      std::memcpy(&h, bytes.data() + i * 2, 2);
      t.data[i] = half_to_float(h);
    }
  }
  return t;
}

static HostTensor rand_tensor(const TensorDesc& d, std::mt19937& rng, float lo = -1.f, float hi = 1.f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(static_cast<std::size_t>(*d.shape.num_elements()));
  for (float& x : v) x = dist(rng);
  return make_host_tensor(d, v);
}

static bool close(const HostTensor& got, const HostTensor& want, float tol, const char* what) {
  if (got.data.size() != want.data.size()) return false;
  for (std::size_t i = 0; i < got.data.size(); ++i)
    if (!(std::fabs(got.data[i] - want.data[i]) <= tol + tol * std::fabs(want.data[i]))) {
      std::printf("    %s: mismatch at %zu: got %g want %g\n", what, i, got.data[i], want.data[i]);
      return false;
    }
  return true;
}

static TensorDesc D(Shape s, DType t = DType::FP32, std::optional<Layout> l = std::nullopt) {
  return TensorDesc::make(std::move(s), t, l);
}
static float tol_for(DType t) { return t == DType::FP16 ? 1.5e-2f : 1e-4f; }
static const char* name_of(DType t) { return t == DType::FP16 ? "fp16" : "fp32"; }

// -------------------------------------------------------------- elementwise

static void check_elementwise(EwOp op, TensorDesc a, TensorDesc b, std::uint32_t seed, std::size_t misalign_bytes = 0) {
  const OpKind ref_op = op == EwOp::Add ? OpKind::Add : op == EwOp::ReLU ? OpKind::ReLU : OpKind::FusedAddReLU;
  std::mt19937 rng(seed);
  const std::vector<TensorDesc> ins = op == EwOp::ReLU ? std::vector{a} : std::vector{a, b};
  const TensorDesc out = infer_output_descs(ref_op, ins, {})[0];
  const HostTensor ha = rand_tensor(a, rng), hb = rand_tensor(b, rng);
  const std::vector<HostTensor> hin = op == EwOp::ReLU ? std::vector{ha} : std::vector{ha, hb};
  const HostTensor want = run_op(ref_op, {}, hin, std::vector{out})[0];

  const std::size_t sz = size_of(a.dtype);
  Dev da(*a.size_bytes() + misalign_bytes), db(*b.size_bytes() + misalign_bytes), dout(*out.size_bytes() + misalign_bytes);
  auto* pa = static_cast<char*>(da.get()) + misalign_bytes;
  auto* pb = static_cast<char*>(db.get()) + misalign_bytes;
  auto* po = static_cast<char*>(dout.get()) + misalign_bytes;
  (void)sz;
  upload(pa, ha);
  upload(pb, hb);
  elementwise(op, a.dtype, pa, op == EwOp::ReLU ? nullptr : pb, po, make_elem_desc(out, a, op == EwOp::ReLU ? a : b), nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::string label = std::string("elementwise ") + std::string(to_string(ref_op)) + " " + a.to_string() + " + " + b.to_string();
  CHECK(close(download(out, po), want, tol_for(a.dtype), label.c_str()));
}

static void test_elementwise() {
  std::uint32_t seed = 1;
  for (DType dt : {DType::FP32, DType::FP16}) {
    for (EwOp op : {EwOp::Add, EwOp::AddReLU, EwOp::ReLU}) {
      for (std::int64_t n : {1, 7, 64, 1000, 1003}) {  // vector body + scalar tail, odd sizes
        check_elementwise(op, D({n}, dt), D({n}, dt), seed++);
      }
      check_elementwise(op, D({4, 6}, dt), D({6}, dt), seed++);              // row-vector broadcast
      check_elementwise(op, D({4, 1}, dt), D({1, 6}, dt), seed++);           // both operands broadcast
      check_elementwise(op, D({3, 5, 4, 4}, dt), D({1, 5, 1, 1}, dt), seed++);  // per-channel, NCHW
      check_elementwise(op, D({3, 5, 4, 4}, dt, Layout::NHWC), D({1, 5, 1, 1}, dt, Layout::NHWC), seed++);  // NHWC
      check_elementwise(op, D({2, 8, 3, 3}, dt, Layout::NHWC), D({2, 8, 3, 3}, dt, Layout::NHWC), seed++);   // flat NHWC
      check_elementwise(op, D({2, 3}, dt), D({}, dt), seed++);               // scalar operand
      check_elementwise(op, D({1024}, dt), D({1024}, dt), seed++, /*misalign_bytes=*/4);  // forces the scalar path
    }
  }
}

// --------------------------------------------------------------------- gemm

struct GemmCase {
  int M, N, K;
  bool ta = false, tb = false, bias = false, relu = false;
  int batch = 1;
  bool b_shared = false;  // B is one matrix broadcast over the batch
  DType dt = DType::FP32;
};

static void check_gemm(const GemmCase& c, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<Dim> ash, bsh;
  if (c.batch > 1) ash.push_back(c.batch);
  ash.push_back(c.ta ? c.K : c.M);
  ash.push_back(c.ta ? c.M : c.K);
  if (c.batch > 1 && !c.b_shared) bsh.push_back(c.batch);
  bsh.push_back(c.tb ? c.N : c.K);
  bsh.push_back(c.tb ? c.K : c.N);
  const TensorDesc a = D(Shape(ash), c.dt), b = D(Shape(bsh), c.dt);
  Attributes at;
  at.set("transpose_a", c.ta).set("transpose_b", c.tb);
  const TensorDesc out = infer_output_descs(OpKind::MatMul, std::vector{a, b}, at)[0];
  const HostTensor ha = rand_tensor(a, rng), hb = rand_tensor(b, rng);
  HostTensor want = run_op(OpKind::MatMul, at, std::vector{ha, hb}, std::vector{out})[0];

  const TensorDesc bias_desc = D({c.N}, c.dt);
  const HostTensor hbias = rand_tensor(bias_desc, rng);
  for (std::size_t i = 0; i < want.data.size(); ++i) {  // epilogue applied on top of the reference matmul
    float v = want.data[i];
    if (c.bias) v += hbias.data[i % static_cast<std::size_t>(c.N)];
    if (c.relu) v = std::fmax(v, 0.f);
    want.data[i] = c.dt == DType::FP16 ? round_to_half(v) : v;
  }

  Dev da(*a.size_bytes()), db(*b.size_bytes()), dbias(*bias_desc.size_bytes()), dc(*out.size_bytes());
  upload(da.get(), ha);
  upload(db.get(), hb);
  upload(dbias.get(), hbias);
  gemm(c.dt, da.get(), db.get(), c.bias ? dbias.get() : nullptr, dc.get(), make_gemm_desc(a, b, out, at, c.relu), nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  char label[160];
  std::snprintf(label, sizeof label, "gemm %s M=%d N=%d K=%d ta=%d tb=%d bias=%d relu=%d batch=%d shared=%d", name_of(c.dt), c.M, c.N,
                c.K, c.ta, c.tb, c.bias, c.relu, c.batch, c.b_shared);
  const float tol = c.dt == DType::FP16 ? 2e-2f : 1e-4f;
  CHECK(close(download(out, dc.get()), want, tol, label));
}

static void test_gemm_fp32() {
  std::uint32_t seed = 100;
  // Edges around the 64x64x16 tile, tiny problems, and the float4 path (K, N multiples of 4).
  for (auto [m, n, k] : std::vector<std::array<int, 3>>{{1, 1, 1}, {5, 7, 3}, {17, 33, 5}, {64, 64, 16}, {65, 63, 17}, {40, 48, 32}, {70, 68, 36}, {3, 130, 20}})
    for (bool relu : {false, true}) check_gemm({m, n, k, false, false, true, relu}, seed++);
  // Transposed operands (scalar path), with and without epilogue.
  for (bool ta : {false, true})
    for (bool tb : {false, true}) check_gemm({33, 20, 41, ta, tb, true, true}, seed++);
  check_gemm({8, 8, 8, true, true}, seed++);
  // Batched, with B shared across the batch.
  check_gemm({12, 16, 8, false, false, false, false, 3, false}, seed++);
  check_gemm({12, 16, 8, false, false, true, true, 3, true}, seed++);
  check_gemm({10, 9, 7, true, false, false, false, 2, true}, seed++);
}

static void test_gemm_fp16() {
  std::uint32_t seed = 200;
  for (auto [m, n, k] : std::vector<std::array<int, 3>>{{16, 16, 16}, {1, 1, 1}, {5, 7, 3}, {33, 17, 20}, {40, 70, 33}, {16, 64, 48}})
    for (bool relu : {false, true}) check_gemm({m, n, k, false, false, true, relu, 1, false, DType::FP16}, seed++);
  for (bool ta : {false, true})
    for (bool tb : {false, true}) check_gemm({20, 24, 18, ta, tb, true, false, 1, false, DType::FP16}, seed++);
  check_gemm({12, 16, 8, false, false, true, true, 3, true, DType::FP16}, seed++);
  check_gemm({12, 16, 8, false, false, false, false, 2, false, DType::FP16}, seed++);
}

// ------------------------------------------------------------------ softmax

static void check_softmax(std::int64_t rows, int cols, DType dt, std::uint32_t seed, float lo = -4.f, float hi = 4.f) {
  std::mt19937 rng(seed);
  const TensorDesc d = D({rows, cols}, dt);
  const HostTensor h = rand_tensor(d, rng, lo, hi);
  const HostTensor want = run_op(OpKind::Softmax, {}, std::vector{h}, std::vector{d})[0];
  Dev din(*d.size_bytes()), dout(*d.size_bytes());
  upload(din.get(), h);
  softmax_lastdim(dt, din.get(), dout.get(), rows, cols, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto label = "softmax " + d.to_string();
  const HostTensor got = download(d, dout.get());
  CHECK(close(got, want, dt == DType::FP16 ? 5e-3f : 1e-5f, label.c_str()));
  // Rows sum to one.
  for (std::int64_t r = 0; r < rows; ++r) {
    float sum = 0.f;
    for (int c = 0; c < cols; ++c) sum += got.data[static_cast<std::size_t>(r * cols + c)];
    CHECK(std::fabs(sum - 1.f) < (dt == DType::FP16 ? 2e-2f : 1e-4f));
  }
}

static void test_softmax() {
  std::uint32_t seed = 300;
  for (DType dt : {DType::FP32, DType::FP16})
    for (auto [rows, cols] : std::vector<std::pair<std::int64_t, int>>{{1, 1}, {3, 5}, {7, 33}, {4, 130}, {5, 64}, {9, 128}, {2, 1000}, {6, 4}})
      check_softmax(rows, cols, dt, seed++);
  check_softmax(4, 40, DType::FP32, seed++, 50.f, 90.f);  // large logits: the online max keeps exp() finite
}

// --------------------------------------------------------- conv + batch norm

struct ConvCase {
  Shape x, w;
  Layout x_layout = Layout::NCHW, w_layout = Layout::NCHW;
  std::vector<std::int64_t> strides{1, 1}, pads{0, 0, 0, 0}, dil{1, 1};
  std::int64_t group = 1;
  bool bias = false;
  DType dt = DType::FP32;
};

static void check_conv(const ConvCase& c, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const TensorDesc x = D(c.x, c.dt, c.x_layout), w = D(c.w, c.dt, c.w_layout);
  Attributes at;
  at.set("strides", c.strides).set("pads", c.pads).set("dilations", c.dil).set("group", c.group);
  const TensorDesc bias = D({c.w[0]}, c.dt);
  std::vector<TensorDesc> ins{x, w};
  if (c.bias) ins.push_back(bias);
  const TensorDesc y = infer_output_descs(OpKind::Conv2D, ins, at)[0];
  const HostTensor hx = rand_tensor(x, rng), hw = rand_tensor(w, rng, -0.5f, 0.5f), hb = rand_tensor(bias, rng);
  std::vector<HostTensor> hin{hx, hw};
  if (c.bias) hin.push_back(hb);
  const HostTensor want = run_op(OpKind::Conv2D, at, hin, std::vector{y})[0];

  Dev dx(*x.size_bytes()), dw(*w.size_bytes()), db(*bias.size_bytes()), dy(*y.size_bytes());
  upload(dx.get(), hx);
  upload(dw.get(), hw);
  upload(db.get(), hb);
  conv2d(c.dt, dx.get(), dw.get(), c.bias ? db.get() : nullptr, dy.get(), make_conv_desc(x, w, y, at), nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::string label = "conv2d x" + x.to_string() + " w" + w.to_string() + " " + name_of(c.dt);
  CHECK(close(download(y, dy.get()), want, c.dt == DType::FP16 ? 5e-3f : 1e-5f, label.c_str()));
}

static void test_conv() {
  std::uint32_t seed = 400;
  for (DType dt : {DType::FP32, DType::FP16}) {
    check_conv({{1, 3, 8, 8}, {4, 3, 3, 3}, Layout::NCHW, Layout::NCHW, {1, 1}, {0, 0, 0, 0}, {1, 1}, 1, false, dt}, seed++);
    check_conv({{2, 3, 9, 7}, {5, 3, 3, 3}, Layout::NCHW, Layout::NCHW, {1, 1}, {1, 1, 1, 1}, {1, 1}, 1, true, dt}, seed++);   // same padding
    check_conv({{1, 4, 10, 10}, {6, 4, 3, 3}, Layout::NCHW, Layout::NCHW, {2, 2}, {1, 1, 1, 1}, {1, 1}, 1, true, dt}, seed++);  // strided
    check_conv({{1, 2, 12, 12}, {3, 2, 3, 3}, Layout::NCHW, Layout::NCHW, {1, 1}, {2, 2, 2, 2}, {2, 2}, 1, false, dt}, seed++);  // dilated
    check_conv({{1, 4, 6, 6}, {4, 1, 3, 3}, Layout::NCHW, Layout::NCHW, {1, 1}, {1, 1, 1, 1}, {1, 1}, 4, true, dt}, seed++);     // depthwise
    check_conv({{1, 4, 6, 6}, {6, 2, 1, 1}, Layout::NCHW, Layout::NCHW, {1, 1}, {0, 0, 0, 0}, {1, 1}, 2, false, dt}, seed++);    // grouped 1x1
    // NHWC activations with OHWI-stored weights, and mixed layouts: the kernel just follows strides.
    check_conv({{2, 8, 6, 6}, {8, 8, 3, 3}, Layout::NHWC, Layout::NHWC, {1, 1}, {1, 1, 1, 1}, {1, 1}, 1, true, dt}, seed++);
    check_conv({{1, 3, 7, 7}, {4, 3, 3, 3}, Layout::NHWC, Layout::NCHW, {1, 1}, {0, 0, 0, 0}, {1, 1}, 1, false, dt}, seed++);
  }
}

static void check_bn(const Shape& s, Layout l, DType dt, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const TensorDesc x = D(s, dt, l);
  const auto C = s[1];
  const TensorDesc p = D({C}, dt);
  const HostTensor hx = rand_tensor(x, rng), scale = rand_tensor(p, rng), bias = rand_tensor(p, rng), mean = rand_tensor(p, rng);
  const HostTensor var = rand_tensor(p, rng, 0.5f, 2.f);
  Attributes at;
  at.set("epsilon", 1e-3);
  const HostTensor want = run_op(OpKind::BatchNorm, at, std::vector{hx, scale, bias, mean, var}, std::vector{x})[0];
  Dev dx(*x.size_bytes()), ds(*p.size_bytes()), db(*p.size_bytes()), dm(*p.size_bytes()), dv(*p.size_bytes()), dy(*x.size_bytes());
  upload(dx.get(), hx);
  upload(ds.get(), scale);
  upload(db.get(), bias);
  upload(dm.get(), mean);
  upload(dv.get(), var);
  batch_norm(dt, dx.get(), ds.get(), db.get(), dm.get(), dv.get(), dy.get(), *x.shape.num_elements(), x.strides[1],
             static_cast<int>(C), 1e-3f, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto label = "batch_norm " + x.to_string();
  CHECK(close(download(x, dy.get()), want, dt == DType::FP16 ? 1e-2f : 1e-5f, label.c_str()));
}

static void test_batch_norm() {
  std::uint32_t seed = 500;
  for (DType dt : {DType::FP32, DType::FP16}) {
    check_bn({2, 5, 4, 3}, Layout::NCHW, dt, seed++);
    check_bn({2, 5, 4, 3}, Layout::NHWC, dt, seed++);
    check_bn({6, 7}, Layout::Generic, dt, seed++);      // [N, C]
    check_bn({2, 3, 11}, Layout::Generic, dt, seed++);  // [N, C, L]
  }
}

// ------------------------------------------------------------ data movement

static void test_transpose_and_copy() {
  std::mt19937 rng(600);
  for (int es_i : {1, 2, 4})
    for (auto [batch_i, rows_i, cols_i] : std::vector<std::array<int, 3>>{{1, 1, 1}, {1, 32, 32}, {2, 33, 65}, {3, 7, 100}, {1, 96, 5}}) {
      const auto es = static_cast<std::size_t>(es_i), batch = static_cast<std::size_t>(batch_i), rows = static_cast<std::size_t>(rows_i),
                 cols = static_cast<std::size_t>(cols_i);
      std::vector<std::uint8_t> in(batch * rows * cols * es), want(in.size()), got(in.size());
      for (auto& byte : in) byte = static_cast<std::uint8_t>(rng());
      for (std::size_t b = 0; b < batch; ++b)
        for (std::size_t r = 0; r < rows; ++r)
          for (std::size_t c = 0; c < cols; ++c)
            std::memcpy(&want[((b * cols + c) * rows + r) * es], &in[((b * rows + r) * cols + c) * es], es);
      Dev din(in.size()), dout(in.size());
      CUDA_CHECK(cudaMemcpy(din.get(), in.data(), in.size(), cudaMemcpyHostToDevice));
      transpose_batched(es_i, din.get(), dout.get(), batch_i, rows_i, cols_i, nullptr);
      CUDA_CHECK(cudaMemcpy(got.data(), dout.get(), got.size(), cudaMemcpyDeviceToHost));
      CHECK(got == want);
    }

  // The transposes implement NCHW <-> NHWC: compare with the reference's physical layouts.
  const TensorDesc nchw = D({2, 6, 3, 5}), nhwc = nchw.with_layout(Layout::NHWC);
  const HostTensor h = rand_tensor(nchw, rng);
  const HostTensor want = make_host_tensor(nhwc, logical_values(h));
  Dev din(*nchw.size_bytes()), dout(*nchw.size_bytes());
  upload(din.get(), h);
  transpose_batched(4, din.get(), dout.get(), 2, 6, 15, nullptr);  // per image: [C, HW] -> [HW, C]
  CHECK(close(download(nhwc, dout.get()), want, 0.f, "NCHW->NHWC"));
  transpose_batched(4, dout.get(), din.get(), 2, 15, 6, nullptr);  // and back
  CHECK(close(download(nchw, din.get()), h, 0.f, "NHWC->NCHW"));

  for (std::size_t bytes : {0u, 1u, 15u, 16u, 17u, 255u, 4096u, 5001u})
    for (std::size_t skew : {0u, 1u}) {  // skew makes the pointers unaligned -> scalar path
      std::vector<std::uint8_t> in(bytes), got(bytes);
      for (auto& b : in) b = static_cast<std::uint8_t>(rng());
      Dev a(bytes + 16), b(bytes + 16);
      auto* pa = static_cast<std::uint8_t*>(a.get()) + skew;
      auto* pb = static_cast<std::uint8_t*>(b.get()) + skew;
      if (bytes) CUDA_CHECK(cudaMemcpy(pa, in.data(), bytes, cudaMemcpyHostToDevice));
      copy_bytes(pa, pb, bytes, nullptr);
      if (bytes) CUDA_CHECK(cudaMemcpy(got.data(), pb, bytes, cudaMemcpyDeviceToHost));
      CHECK(got == in);
    }
}

static void test_descriptors() {
  // Broadcast strides: [4,1] vs [1,6] into [4,6].
  const auto d = make_elem_desc(D({4, 6}), D({4, 1}), D({1, 6}));
  CHECK(d.rank == 2 && d.shape[0] == 4 && d.shape[1] == 6);
  CHECK(d.a_strides[0] == 1 && d.a_strides[1] == 0 && d.b_strides[0] == 0 && d.b_strides[1] == 1);
  // Rank-1 operand lines up with the trailing dimension.
  const auto e = make_elem_desc(D({4, 6}), D({4, 6}), D({6}));
  CHECK(e.b_strides[0] == 0 && e.b_strides[1] == 1 && e.a_strides[0] == 6);
  CHECK_THROWS(make_elem_desc(D({2, 3, 4, 5, 6}), D({2, 3, 4, 5, 6}), D({2, 3, 4, 5, 6})), "rank <= 4");
  CHECK_THROWS(make_elem_desc(D({kDynamic, 4}), D({kDynamic, 4}), D({4})), "static shape");
  // NHWC output strides come straight from the descriptor.
  const auto n = make_elem_desc(D({2, 3, 4, 5}, DType::FP32, Layout::NHWC), D({2, 3, 4, 5}, DType::FP32, Layout::NHWC), D({1, 3, 1, 1}, DType::FP32, Layout::NHWC));
  CHECK(n.out_strides[1] == 1 && n.b_strides[1] == 1 && n.b_strides[0] == 0 && n.b_strides[2] == 0);

  Attributes ta;
  ta.set("transpose_a", true);
  const auto g = make_gemm_desc(D({7, 4}), D({7, 5}), D({4, 5}), ta, true);
  CHECK(g.M == 4 && g.N == 5 && g.K == 7 && g.trans_a && g.relu && g.batch == 1);
  const auto gb = make_gemm_desc(D({3, 4, 7}), D({7, 5}), D({3, 4, 5}), {}, false);
  CHECK(gb.batch == 3 && gb.a_batch_stride == 28 && gb.b_batch_stride == 0);
  CHECK_THROWS(make_gemm_desc(D({2, 1, 4, 7}), D({5, 7, 5}), D({2, 5, 4, 5}), {}, false), "batch dimensions");
}

int main() {
  std::printf("kernel backend: %s\n",
#ifdef CUTC_CUDA_SHIM
              "CPU shim (emulated CUDA)"
#else
              "real CUDA"
#endif
  );
  return run_tests({
      {"descriptors", test_descriptors},
      {"elementwise (vectorized + broadcast)", test_elementwise},
      {"gemm fp32 (tiled, float4)", test_gemm_fp32},
      {"gemm fp16 (WMMA)", test_gemm_fp16},
      {"softmax (warp shuffle)", test_softmax},
      {"conv2d (NCHW/NHWC, groups, dilation)", test_conv},
      {"batch norm", test_batch_norm},
      {"transpose + vectorized copy", test_transpose_and_copy},
  });
}
