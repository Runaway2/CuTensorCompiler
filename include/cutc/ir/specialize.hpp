#pragma once

#include <map>
#include <string>

#include <cutc/ir/graph.hpp>

namespace cutc {

// Returns a copy of `graph` in which every input named in `input_shapes` has that concrete
// shape (static dimensions must agree, dynamic ones are filled in) and all downstream
// shapes are re-inferred. Memory planning and kernel generation need fully static shapes,
// so this is applied before Compiler::build().
[[nodiscard]] Graph specialize_shapes(const Graph& graph, const std::map<std::string, Shape>& input_shapes);

}  // namespace cutc
