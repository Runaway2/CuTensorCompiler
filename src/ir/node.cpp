#include <cutc/ir/node.hpp>

#include <array>
#include <sstream>

namespace cutc {

namespace {
constexpr std::array<std::pair<OpKind, std::string_view>, 10> kOpNames{{
    {OpKind::MatMul, "MatMul"},
    {OpKind::Conv2D, "Conv2D"},
    {OpKind::ReLU, "ReLU"},
    {OpKind::BatchNorm, "BatchNorm"},
    {OpKind::Add, "Add"},
    {OpKind::Softmax, "Softmax"},
    {OpKind::Reshape, "Reshape"},
    {OpKind::LayoutTransform, "LayoutTransform"},
    {OpKind::FusedMatMulBiasReLU, "FusedMatMulBiasReLU"},
    {OpKind::FusedAddReLU, "FusedAddReLU"},
}};
}  // namespace

std::string_view to_string(OpKind op) noexcept {
  for (const auto& [k, n] : kOpNames)
    if (k == op) return n;
  return "?";
}

std::optional<OpKind> op_kind_from_string(std::string_view name) noexcept {
  for (const auto& [k, n] : kOpNames)
    if (n == name) return k;
  return std::nullopt;
}

std::string Attributes::to_string() const {
  std::ostringstream os;
  os << "{";
  bool first = true;
  for (const auto& [key, value] : map_) {
    if (!first) os << ", ";
    first = false;
    os << key << "=";
    if (const auto* i = std::get_if<std::int64_t>(&value)) {
      os << *i;
    } else if (const auto* d = std::get_if<double>(&value)) {
      os << *d;
    } else if (const auto* s = std::get_if<std::string>(&value)) {
      os << '"' << *s << '"';
    } else {
      const auto& v = std::get<std::vector<std::int64_t>>(value);
      os << "[";
      for (std::size_t k = 0; k < v.size(); ++k) os << (k ? "," : "") << v[k];
      os << "]";
    }
  }
  os << "}";
  return os.str();
}

}  // namespace cutc
