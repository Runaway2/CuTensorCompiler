#include <cutc/compiler.hpp>
#include <cutc/passes/passes.hpp>

namespace cutc {

PassManager make_default_pipeline(const OptimizeOptions& o) {
  PassManager pm(PassManager::Options{.verify_after_each_pass = true, .max_iterations = 2});
  if (o.eliminate_dead_code) pm.add(make_dead_code_elimination());
  if (o.fold_constants) pm.add(make_constant_folding());
  if (o.eliminate_dead_code) pm.add(make_dead_code_elimination());
  if (o.fuse_operators) pm.add(make_operator_fusion());
  if (o.optimize_layout) pm.add(make_layout_optimization());
  if (o.eliminate_dead_code) pm.add(make_dead_code_elimination());
  return pm;
}

Graph Compiler::optimize(Graph graph, const OptimizeOptions& options) {
  auto pm = make_default_pipeline(options);
  (void)pm.run(graph);
  return graph;
}

}  // namespace cutc
