#include <cutc/runtime/engine.hpp>

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include <cutc/compiler.hpp>
#include <cutc/runtime/cuda_check.hpp>
#include <cutc/runtime/memory_planner.hpp>
#include <cutc/runtime/stream.hpp>
#include <cutc/runtime/static_kernels.hpp>

namespace cutc {

namespace {

// One executable step of the schedule: a kernel plus the tensor ids that resolve to its
// KernelIO pointers each call.
struct Step {
  std::unique_ptr<IKernel> kernel;
  std::vector<TensorId> inputs, outputs;
  mutable std::vector<void*> in_ptrs, out_ptrs;  // scratch, reused every launch (see Engine::Impl)
};

}  // namespace

struct Engine::Impl {
  // Immutable once built; shared between an engine and every fork() of it.
  struct Shared {
    Graph graph;
    MemoryPlan plan;
    void* weights = nullptr;
    std::vector<Step> steps;
    std::vector<IOBinding> inputs, outputs;
    bool profiling = false;

    ~Shared() {
      if (weights) CUDA_CHECK_NOEXCEPT(cudaFree(weights));
    }
  };

  explicit Impl(std::shared_ptr<Shared> sh) : shared(std::move(sh)) {
    CUDA_CHECK(cudaMalloc(&arena, std::max<std::size_t>(shared->plan.arena_bytes, 1)));
    addr.assign(shared->plan.placement.size(), nullptr);
    for (TensorId t : shared->graph.tensor_ids()) {
      const auto& p = *shared->plan.placement[t.value];
      if (p.kind == StorageKind::Weights) addr[t.value] = static_cast<char*>(shared->weights) + p.offset;
      else if (p.kind == StorageKind::Arena) addr[t.value] = static_cast<char*>(arena) + p.offset;
      // UserInput / UserOutput stay null until set_input / set_output binds them (below).
    }
    // A Reshape output can alias a graph input/output directly (see PlanOptions::alias_reshape):
    // it has no name of its own to bind, so record who binds on its behalf, and mirror every
    // future set_input/set_output onto it too.
    for (TensorId t : shared->graph.tensor_ids())
      if (shared->plan.alias_root[t.value] != t) alias_dependents[shared->plan.alias_root[t.value].value].push_back(t);
    if (shared->profiling) {
      start = std::make_unique<Event>();
      end = std::make_unique<Event>();
    }
  }

  void bind(TensorId root, void* device_ptr) {
    addr[root.value] = device_ptr;
    if (const auto it = alias_dependents.find(root.value); it != alias_dependents.end())
      for (TensorId dep : it->second) addr[dep.value] = device_ptr;
  }

  ~Impl() {
    if (arena) CUDA_CHECK_NOEXCEPT(cudaFree(arena));
  }
  Impl(const Impl&) = delete;

  [[nodiscard]] TensorId find(std::string_view kind_plural, const std::vector<TensorId>& list, std::string_view name) const {
    for (TensorId t : list)
      if (shared->graph.tensor(t).name() == name) return t;
    throw CompileError("Engine: '" + std::string(name) + "' is not a model " + std::string(kind_plural));
  }

  std::shared_ptr<Shared> shared;
  void* arena = nullptr;
  std::vector<void*> addr;  // per TensorId value
  std::unordered_map<std::uint32_t, std::vector<TensorId>> alias_dependents;  // root's value -> aliasing tensors
  std::mutex mu;
  StreamHandle last_stream = nullptr;
  std::unique_ptr<Event> start, end;
  float last_ms = 0.f;
  bool ran_once = false;
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

const std::vector<IOBinding>& Engine::inputs() const { return impl_->shared->inputs; }
const std::vector<IOBinding>& Engine::outputs() const { return impl_->shared->outputs; }

void Engine::set_input(std::string_view name, void* device_ptr) {
  std::lock_guard lock(impl_->mu);
  impl_->bind(impl_->find("input", impl_->shared->graph.inputs(), name), device_ptr);
}
void Engine::set_output(std::string_view name, void* device_ptr) {
  std::lock_guard lock(impl_->mu);
  impl_->bind(impl_->find("output", impl_->shared->graph.outputs(), name), device_ptr);
}
void Engine::set_input_shape(std::string_view, std::span<const Dim>) {
  // This runtime plans memory for the graph's fixed (already-specialized) shapes; rebinding a
  // dynamic dimension would require re-planning, which build() does not do lazily. Build a
  // separate Engine per shape with Compiler::build(specialize_shapes(g, {...})) instead.
  throw CompileError("Engine::set_input_shape: this engine was built for static shapes; "
                     "specialize the graph and call Compiler::build again for a new shape");
}

void Engine::forward_async(StreamHandle stream) {
  std::lock_guard lock(impl_->mu);
  for (TensorId t : impl_->shared->graph.inputs())
    require(impl_->addr[t.value] != nullptr, "Engine::forward_async: input '" + impl_->shared->graph.tensor(t).name() + "' is not bound");
  for (TensorId t : impl_->shared->graph.outputs())
    require(impl_->addr[t.value] != nullptr, "Engine::forward_async: output '" + impl_->shared->graph.tensor(t).name() + "' is not bound");

  impl_->last_stream = stream;
  if (impl_->shared->profiling) impl_->start->record(stream);
  for (const Step& step : impl_->shared->steps) {
    step.in_ptrs.resize(step.inputs.size());
    step.out_ptrs.resize(step.outputs.size());
    for (std::size_t i = 0; i < step.inputs.size(); ++i) step.in_ptrs[i] = impl_->addr[step.inputs[i].value];
    for (std::size_t i = 0; i < step.outputs.size(); ++i) step.out_ptrs[i] = impl_->addr[step.outputs[i].value];
    step.kernel->launch(KernelIO{step.in_ptrs, step.out_ptrs}, stream);
  }
  if (impl_->shared->profiling) impl_->end->record(stream);
  impl_->ran_once = true;
}

void Engine::synchronize() {
  std::lock_guard lock(impl_->mu);
  CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(impl_->last_stream)));
  if (impl_->shared->profiling && impl_->ran_once) impl_->last_ms = elapsed_ms(*impl_->start, *impl_->end);
}

std::size_t Engine::arena_bytes() const { return impl_->shared->plan.arena_bytes; }
std::size_t Engine::weight_bytes() const { return impl_->shared->plan.weights_bytes; }

float Engine::last_forward_ms() const {
  require(impl_->shared->profiling, "Engine::last_forward_ms: built without BuildOptions::enable_profiling");
  require(impl_->ran_once, "Engine::last_forward_ms: forward_async has not completed yet");
  return impl_->last_ms;
}

Engine Engine::fork() const {
  return Engine(std::make_unique<Impl>(impl_->shared));  // fresh arena + bindings, weights/kernels shared
}

// ------------------------------------------------------------------- build

Engine Compiler::build(const Graph& graph, const BuildOptions& options) {
  require(options.backend == KernelBackend::Static, "Compiler::build: only KernelBackend::Static is implemented");
  for (TensorId t : graph.tensor_ids())
    require(graph.tensor(t).desc().shape.is_static(),
            "Compiler::build: '" + graph.tensor(t).name() + "' has a dynamic shape; call specialize_shapes() first");
  const auto issues = graph.validate();
  if (!issues.empty()) {
    std::string msg = "Compiler::build: graph is invalid:";
    for (const auto& i : issues) msg += "\n  - " + i;
    throw CompileError(msg);
  }

  auto shared = std::make_shared<Engine::Impl::Shared>();
  shared->graph = graph.clone();
  shared->plan = plan_memory(shared->graph);
  if (const auto plan_issues = verify_plan(shared->graph, shared->plan); !plan_issues.empty())
    throw CompileError("Compiler::build: internal error: memory plan is invalid: " + plan_issues.front());
  shared->profiling = options.enable_profiling;

  const auto provider = make_static_kernel_provider();
  shared->steps.reserve(shared->plan.schedule.size());
  for (NodeId nid : shared->plan.schedule) {
    const Node& n = shared->graph.node(nid);
    if (!provider->supports(n, shared->graph))
      throw CompileError("Compiler::build: no kernel for node '" + n.name() + "' (" + std::string(to_string(n.op())) + ")");
    Step step;
    step.kernel = provider->create(n, shared->graph);
    step.inputs = n.inputs();
    step.outputs = n.outputs();
    shared->steps.push_back(std::move(step));
  }

  CUDA_CHECK(cudaMalloc(&shared->weights, std::max<std::size_t>(shared->plan.weights_bytes, 1)));
  for (TensorId t : shared->graph.tensor_ids()) {
    const Tensor& tensor = shared->graph.tensor(t);
    if (tensor.kind() != TensorKind::Constant) continue;
    const auto& p = *shared->plan.placement[t.value];
    CUDA_CHECK(cudaMemcpy(static_cast<char*>(shared->weights) + p.offset, tensor.data()->bytes().data(), tensor.data()->size_bytes(),
                          cudaMemcpyHostToDevice));
  }

  for (TensorId t : shared->graph.inputs()) shared->inputs.push_back({shared->graph.tensor(t).name(), shared->graph.tensor(t).desc()});
  for (TensorId t : shared->graph.outputs()) shared->outputs.push_back({shared->graph.tensor(t).name(), shared->graph.tensor(t).desc()});

  return Engine(std::make_unique<Engine::Impl>(shared));
}

}  // namespace cutc
