#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cutc {

enum class DType : std::uint8_t { FP32, FP16, INT8 };

[[nodiscard]] constexpr std::size_t size_of(DType t) noexcept {
  switch (t) {
    case DType::FP32: return 4;
    case DType::FP16: return 2;
    case DType::INT8: return 1;
  }
  return 0;
}

[[nodiscard]] constexpr std::string_view to_string(DType t) noexcept {
  switch (t) {
    case DType::FP32: return "fp32";
    case DType::FP16: return "fp16";
    case DType::INT8: return "int8";
  }
  return "?";
}

}  // namespace cutc
