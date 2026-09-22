// Compile-time verification of the public interfaces (Phase 1). Nothing here needs the
// unimplemented Compiler::optimize/build/Engine members: they only appear in
// unevaluated contexts, so this links against cutc::core alone.
#include <type_traits>
#include <utility>

#include <cutc/compiler.hpp>
#include <cutc/frontend/graph_builder.hpp>
#include <cutc/runtime/kernel.hpp>

using namespace cutc;

static_assert(std::is_same_v<decltype(Compiler::parse_onnx("model.onnx")), Graph>);
static_assert(std::is_same_v<decltype(Compiler::optimize(std::declval<Graph>())), Graph>);
static_assert(std::is_same_v<decltype(Compiler::build(std::declval<const Graph&>())), Engine>);

// The usage from the design brief must type-check.
static_assert(std::is_same_v<decltype(std::declval<Engine&>().set_input("input", static_cast<void*>(nullptr))), void>);
static_assert(std::is_same_v<decltype(std::declval<Engine&>().forward_async(StreamHandle{})), void>);
static_assert(std::is_same_v<decltype(std::declval<Engine&>().synchronize()), void>);
static_assert(std::is_void_v<decltype(std::declval<Engine&>().forward_async())>);  // stream defaults to nullptr

static_assert(!std::is_copy_constructible_v<Engine> && std::is_nothrow_move_constructible_v<Engine>);
static_assert(!std::is_copy_constructible_v<Graph> && std::is_nothrow_move_constructible_v<Graph>);
static_assert(std::is_abstract_v<IKernel> && std::is_abstract_v<IKernelProvider>);
static_assert(!std::is_convertible_v<TensorId, NodeId>, "ids must be strongly typed");

int main() { return 0; }
