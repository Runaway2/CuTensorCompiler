#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace cutc {

// Strongly-typed index so a TensorId can never be passed where a NodeId is expected.
template <class Tag>
struct Id {
  static constexpr std::uint32_t kInvalid = 0xFFFFFFFFu;

  std::uint32_t value = kInvalid;

  constexpr Id() = default;
  constexpr explicit Id(std::uint32_t v) : value(v) {}
  [[nodiscard]] constexpr bool valid() const noexcept { return value != kInvalid; }
  friend constexpr auto operator<=>(const Id&, const Id&) = default;
};

struct TensorTag;
struct NodeTag;
using TensorId = Id<TensorTag>;
using NodeId = Id<NodeTag>;

}  // namespace cutc

template <class Tag>
struct std::hash<cutc::Id<Tag>> {
  std::size_t operator()(const cutc::Id<Tag>& id) const noexcept {
    return std::hash<std::uint32_t>{}(id.value);
  }
};
