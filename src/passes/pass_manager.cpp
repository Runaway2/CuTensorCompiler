#include <cutc/passes/pass.hpp>

namespace cutc {

std::vector<PassReport> PassManager::run(Graph& graph) {
  std::vector<PassReport> reports;
  for (int iter = 0; iter < std::max(1, options_.max_iterations); ++iter) {
    std::size_t total = 0;
    for (auto& pass : passes_) {
      PassReport r;
      r.pass = std::string(pass->name());
      r.nodes_before = graph.num_nodes();
      const auto t0 = std::chrono::steady_clock::now();
      const PassResult res = pass->run(graph);
      r.millis = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      r.rewrites = res.rewrites;
      r.nodes_after = graph.num_nodes();
      total += res.rewrites;
      reports.push_back(r);

      if (options_.verify_after_each_pass) {
        const auto issues = graph.validate();
        if (!issues.empty()) {
          std::string msg = "pass '" + r.pass + "' left the graph invalid:";
          for (const auto& i : issues) msg += "\n  - " + i;
          throw CompileError(msg);
        }
      }
    }
    if (total == 0) break;
  }
  return reports;
}

}  // namespace cutc
