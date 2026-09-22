#pragma once

#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cutc {

// Thrown for malformed models / IR: bad shapes, dangling tensors, invalid rewrites.
// These are compile-time (graph construction) failures, never thrown on the
// inference hot path.
class CompileError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Throws CompileError (with the caller's file:line) if `cond` is false.
inline void require(bool cond, std::string_view message,
                    std::source_location loc = std::source_location::current()) {
  if (!cond) [[unlikely]] {
    throw CompileError(std::string(message) + " [" + loc.file_name() + ":" +
                       std::to_string(loc.line()) + "]");
  }
}

}  // namespace cutc
