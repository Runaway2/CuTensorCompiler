#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <cutc/ir/shape.hpp>

namespace cutc {

// Physical memory order. A tensor's *logical* shape of rank 4 is always
// [N, C, H, W]; the layout says how that is laid out in memory:
//   NCHW    - row-major over [N, C, H, W]
//   NHWC    - channels innermost (preferred by Tensor Cores)
//   Generic - plain row-major, used for every rank other than 4
enum class Layout : std::uint8_t { Generic, NCHW, NHWC };

[[nodiscard]] std::string_view to_string(Layout l) noexcept;

[[nodiscard]] constexpr Layout default_layout(std::size_t rank) noexcept {
  return rank == 4 ? Layout::NCHW : Layout::Generic;
}

// NCHW/NHWC need rank 4; Generic is for every other rank.
[[nodiscard]] constexpr bool layout_valid_for_rank(Layout l, std::size_t rank) noexcept {
  return (l == Layout::Generic) == (rank != 4);
}

// For each physical position (outermost first), the logical dimension stored there.
[[nodiscard]] std::vector<std::size_t> physical_order(Layout l, std::size_t rank);

// Element strides (in elements, not bytes) indexed by *logical* dimension. A stride
// that depends on a dynamic dimension is itself kDynamic.
[[nodiscard]] std::vector<Dim> compute_strides(const Shape& shape, Layout layout);

}  // namespace cutc
