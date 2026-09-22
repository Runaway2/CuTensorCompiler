#include <cutc/ir/layout.hpp>

#include <numeric>

#include <cutc/ir/error.hpp>

namespace cutc {

std::string_view to_string(Layout l) noexcept {
  switch (l) {
    case Layout::Generic: return "Generic";
    case Layout::NCHW: return "NCHW";
    case Layout::NHWC: return "NHWC";
  }
  return "?";
}

std::vector<std::size_t> physical_order(Layout l, std::size_t rank) {
  require(layout_valid_for_rank(l, rank), "physical_order: layout does not match rank");
  if (l == Layout::NHWC) return {0, 2, 3, 1};  // N, H, W, C
  std::vector<std::size_t> order(rank);
  std::iota(order.begin(), order.end(), std::size_t{0});
  return order;
}

std::vector<Dim> compute_strides(const Shape& shape, Layout layout) {
  const auto order = physical_order(layout, shape.rank());
  std::vector<Dim> strides(shape.rank(), 1);
  Dim running = 1;  // product of inner physical dims, or kDynamic once one is dynamic
  for (std::size_t k = order.size(); k-- > 0;) {
    const std::size_t logical = order[k];
    strides[logical] = running;
    if (running == kDynamic || shape[logical] == kDynamic) {
      running = kDynamic;
    } else {
      running *= shape[logical];
    }
  }
  return strides;
}

}  // namespace cutc
