#include <cutc/ir/graph.hpp>

#include <algorithm>
#include <queue>
#include <sstream>
#include <unordered_set>

#include <cutc/ir/shape_inference.hpp>

namespace cutc {

// ------------------------------------------------------------- lookup

bool Graph::contains(TensorId id) const noexcept {
  return id.valid() && id.value < tensors_.size() && tensors_[id.value] != nullptr;
}
bool Graph::contains(NodeId id) const noexcept {
  return id.valid() && id.value < nodes_.size() && nodes_[id.value] != nullptr;
}

const Tensor& Graph::tensor(TensorId id) const {
  require(contains(id), "Graph::tensor: invalid TensorId");
  return *tensors_[id.value];
}
const Node& Graph::node(NodeId id) const {
  require(contains(id), "Graph::node: invalid NodeId");
  return *nodes_[id.value];
}
Tensor& Graph::mutable_tensor(TensorId id) {
  require(contains(id), "Graph::mutable_tensor: invalid TensorId");
  return *tensors_[id.value];
}
Node& Graph::mutable_node(NodeId id) {
  require(contains(id), "Graph::mutable_node: invalid NodeId");
  return *nodes_[id.value];
}

std::optional<TensorId> Graph::find_tensor(std::string_view name) const {
  const auto it = tensor_by_name_.find(std::string(name));
  if (it == tensor_by_name_.end()) return std::nullopt;
  return it->second;
}

std::vector<TensorId> Graph::tensor_ids() const {
  std::vector<TensorId> ids;
  ids.reserve(live_tensors_);
  for (std::uint32_t i = 0; i < tensors_.size(); ++i)
    if (tensors_[i]) ids.emplace_back(i);
  return ids;
}
std::vector<NodeId> Graph::node_ids() const {
  std::vector<NodeId> ids;
  ids.reserve(live_nodes_);
  for (std::uint32_t i = 0; i < nodes_.size(); ++i)
    if (nodes_[i]) ids.emplace_back(i);
  return ids;
}

// ------------------------------------------------------- construction

TensorId Graph::add_tensor(std::string name, TensorKind kind, TensorDesc desc,
                           std::shared_ptr<const ConstantData> data) {
  require(!name.empty(), "Graph: tensor name must not be empty");
  require(!tensor_by_name_.contains(name), "Graph: duplicate tensor name '" + name + "'");
  desc.validate();
  const TensorId id(static_cast<std::uint32_t>(tensors_.size()));
  tensor_by_name_.emplace(name, id);
  tensors_.push_back(std::unique_ptr<Tensor>(new Tensor(id, std::move(name), kind, std::move(desc), std::move(data))));
  ++live_tensors_;
  return id;
}

TensorId Graph::add_input(std::string name, TensorDesc desc) {
  const TensorId id = add_tensor(std::move(name), TensorKind::Input, std::move(desc), nullptr);
  inputs_.push_back(id);
  return id;
}

TensorId Graph::add_constant(std::string name, TensorDesc desc, std::shared_ptr<const ConstantData> data) {
  require(data != nullptr, "Graph: constant '" + name + "' has no data");
  require(desc.shape.is_static(), "Graph: constant '" + name + "' must have a static shape");
  desc.validate();
  require(desc.size_bytes() == data->size_bytes(),
          "Graph: constant '" + name + "' data is " + std::to_string(data->size_bytes()) +
              " bytes but " + desc.to_string() + " needs " + std::to_string(*desc.size_bytes()));
  return add_tensor(std::move(name), TensorKind::Constant, std::move(desc), std::move(data));
}

std::vector<TensorDesc> Graph::input_descs(const std::vector<TensorId>& inputs) const {
  std::vector<TensorDesc> descs;
  descs.reserve(inputs.size());
  for (TensorId t : inputs) descs.push_back(tensor(t).desc());
  return descs;
}

void Graph::add_consumer(Tensor& t, NodeId n) {
  if (std::find(t.consumers_.begin(), t.consumers_.end(), n) == t.consumers_.end()) t.consumers_.push_back(n);
}
void Graph::erase_consumer(Tensor& t, NodeId n) {
  t.consumers_.erase(std::remove(t.consumers_.begin(), t.consumers_.end(), n), t.consumers_.end());
}

NodeId Graph::emplace_node(OpKind op, std::string name, std::vector<TensorId> inputs, Attributes attrs,
                           std::vector<TensorId> outputs) {
  const NodeId id(static_cast<std::uint32_t>(nodes_.size()));
  for (TensorId t : inputs) add_consumer(*tensors_[t.value], id);
  for (TensorId t : outputs) tensors_[t.value]->producer_ = id;
  nodes_.push_back(std::unique_ptr<Node>(
      new Node(id, std::move(name), op, std::move(inputs), std::move(outputs), std::move(attrs))));
  ++live_nodes_;
  return id;
}

NodeId Graph::add_node(OpKind op, std::string name, std::vector<TensorId> inputs, Attributes attrs) {
  const auto out_descs = infer_output_descs(op, input_descs(inputs), attrs);  // validates the inputs too
  std::vector<std::string> out_names;
  for (std::size_t i = 0; i < out_descs.size(); ++i) {
    out_names.push_back(name + ":" + std::to_string(i));
    require(!tensor_by_name_.contains(out_names.back()),
            "Graph: tensor name '" + out_names.back() + "' already exists (duplicate node name?)");
  }
  std::vector<TensorId> outputs;
  for (std::size_t i = 0; i < out_descs.size(); ++i)
    outputs.push_back(add_tensor(std::move(out_names[i]), TensorKind::Intermediate, out_descs[i], nullptr));
  return emplace_node(op, std::move(name), std::move(inputs), std::move(attrs), std::move(outputs));
}

NodeId Graph::add_node_with_outputs(OpKind op, std::string name, std::vector<TensorId> inputs,
                                    Attributes attrs, std::vector<TensorId> outputs) {
  const auto out_descs = infer_output_descs(op, input_descs(inputs), attrs);
  require(out_descs.size() == outputs.size(), "Graph: wrong number of outputs for " + std::string(to_string(op)));
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const Tensor& t = tensor(outputs[i]);
    require(std::count(outputs.begin(), outputs.end(), outputs[i]) == 1, "Graph: duplicate output tensor");
    require(t.kind() == TensorKind::Intermediate && !t.producer().valid(),
            "Graph: output '" + t.name() + "' must be an intermediate tensor without a producer");
    require(t.desc().shape == out_descs[i].shape && t.desc().dtype == out_descs[i].dtype,
            "Graph: output '" + t.name() + "' is " + t.desc().to_string() + " but " +
                std::string(to_string(op)) + " produces " + out_descs[i].to_string());
  }
  return emplace_node(op, std::move(name), std::move(inputs), std::move(attrs), std::move(outputs));
}

void Graph::mark_output(TensorId id) {
  require(contains(id), "Graph::mark_output: invalid TensorId");
  if (std::find(outputs_.begin(), outputs_.end(), id) == outputs_.end()) outputs_.push_back(id);
}

Graph Graph::clone() const {
  Graph g;
  g.tensors_.reserve(tensors_.size());
  for (const auto& t : tensors_) g.tensors_.push_back(t ? std::make_unique<Tensor>(*t) : nullptr);
  g.nodes_.reserve(nodes_.size());
  for (const auto& n : nodes_) g.nodes_.push_back(n ? std::make_unique<Node>(*n) : nullptr);
  g.tensor_by_name_ = tensor_by_name_;
  g.inputs_ = inputs_;
  g.outputs_ = outputs_;
  g.live_tensors_ = live_tensors_;
  g.live_nodes_ = live_nodes_;
  return g;
}

// ------------------------------------------------------------ rewriting

void Graph::replace_all_uses(TensorId from, TensorId to) {
  require(contains(from) && contains(to), "Graph::replace_all_uses: invalid TensorId");
  require(from != to, "Graph::replace_all_uses: from == to");
  Tensor& f = *tensors_[from.value];
  Tensor& t = *tensors_[to.value];
  require(f.desc().shape == t.desc().shape && f.desc().dtype == t.desc().dtype,
          "Graph::replace_all_uses: '" + f.name() + "' and '" + t.name() + "' differ in shape or dtype");

  for (NodeId c : f.consumers_) {
    for (TensorId& in : nodes_[c.value]->inputs_)
      if (in == from) in = to;
    add_consumer(t, c);
  }
  f.consumers_.clear();

  const bool to_already_output = std::find(outputs_.begin(), outputs_.end(), to) != outputs_.end();
  for (auto it = outputs_.begin(); it != outputs_.end();) {
    if (*it == from) {
      if (to_already_output) { it = outputs_.erase(it); continue; }
      *it = to;
    }
    ++it;
  }
}

void Graph::replace_output(TensorId from, TensorId to) {
  require(contains(from) && contains(to), "Graph::replace_output: invalid TensorId");
  const auto it = std::find(outputs_.begin(), outputs_.end(), from);
  require(it != outputs_.end(), "Graph::replace_output: '" + tensor(from).name() + "' is not a graph output");
  const TensorDesc& f = tensor(from).desc();
  const TensorDesc& t = tensor(to).desc();
  require(f.shape == t.shape && f.dtype == t.dtype, "Graph::replace_output: shape or dtype differ");
  if (std::find(outputs_.begin(), outputs_.end(), to) != outputs_.end()) outputs_.erase(it);
  else *it = to;
}

void Graph::set_node_input(NodeId node_id, std::size_t index, TensorId new_tensor) {
  require(contains(node_id) && contains(new_tensor), "Graph::set_node_input: invalid id");
  Node& n = *nodes_[node_id.value];
  require(index < n.inputs_.size(), "Graph::set_node_input: input index out of range");
  const TensorId old = n.inputs_[index];
  n.inputs_[index] = new_tensor;
  if (std::find(n.inputs_.begin(), n.inputs_.end(), old) == n.inputs_.end()) erase_consumer(*tensors_[old.value], node_id);
  add_consumer(*tensors_[new_tensor.value], node_id);
}

void Graph::remove_node(NodeId id, bool keep_outputs) {
  require(contains(id), "Graph::remove_node: invalid NodeId");
  const Node& n = *nodes_[id.value];
  if (!keep_outputs) {
    for (TensorId out : n.outputs_) {
      const Tensor& t = *tensors_[out.value];
      require(t.consumers_.empty(), "Graph::remove_node: output '" + t.name() + "' is still consumed");
      require(std::find(outputs_.begin(), outputs_.end(), out) == outputs_.end(),
              "Graph::remove_node: output '" + t.name() + "' is a graph output");
    }
  }
  for (TensorId in : n.inputs_) erase_consumer(*tensors_[in.value], id);
  for (TensorId out : n.outputs_) {
    if (keep_outputs) {
      tensors_[out.value]->producer_ = NodeId{};
    } else {
      tensor_by_name_.erase(tensors_[out.value]->name_);
      tensors_[out.value].reset();
      --live_tensors_;
    }
  }
  nodes_[id.value].reset();
  --live_nodes_;
}

void Graph::remove_tensor(TensorId id) {
  require(contains(id), "Graph::remove_tensor: invalid TensorId");
  const Tensor& t = *tensors_[id.value];
  require(!t.producer().valid() && t.consumers().empty(), "Graph::remove_tensor: '" + t.name() + "' is still connected");
  require(std::find(outputs_.begin(), outputs_.end(), id) == outputs_.end(),
          "Graph::remove_tensor: '" + t.name() + "' is a graph output");
  inputs_.erase(std::remove(inputs_.begin(), inputs_.end(), id), inputs_.end());
  tensor_by_name_.erase(t.name_);
  tensors_[id.value].reset();
  --live_tensors_;
}

// ------------------------------------------------------------- analysis

std::optional<std::vector<NodeId>> Graph::try_topological_order() const {
  std::vector<std::uint32_t> indegree(nodes_.size(), 0);
  std::vector<std::vector<NodeId>> succ(nodes_.size());
  for (const auto& t : tensors_) {
    if (!t || !t->producer_.valid() || !contains(t->producer_)) continue;
    for (NodeId c : t->consumers_) {
      if (!contains(c)) continue;
      ++indegree[c.value];
      succ[t->producer_.value].push_back(c);
    }
  }
  std::queue<NodeId> ready;
  for (std::uint32_t i = 0; i < nodes_.size(); ++i)
    if (nodes_[i] && indegree[i] == 0) ready.emplace(i);

  std::vector<NodeId> order;
  order.reserve(live_nodes_);
  while (!ready.empty()) {
    const NodeId n = ready.front();
    ready.pop();
    order.push_back(n);
    for (NodeId s : succ[n.value])
      if (--indegree[s.value] == 0) ready.push(s);
  }
  if (order.size() != live_nodes_) return std::nullopt;
  return order;
}

std::vector<NodeId> Graph::topological_order() const {
  auto order = try_topological_order();
  require(order.has_value(), "Graph contains a cycle");
  return std::move(*order);
}

std::vector<std::string> Graph::validate() const {
  std::vector<std::string> issues;
  auto add = [&](std::string s) { issues.push_back(std::move(s)); };
  auto has = [](const std::vector<NodeId>& v, NodeId n) { return std::find(v.begin(), v.end(), n) != v.end(); };

  for (const auto& np : nodes_) {
    if (!np) continue;
    const Node& n = *np;
    const std::string where = "node '" + n.name() + "': ";
    bool inputs_ok = true;
    for (TensorId in : n.inputs()) {
      if (!contains(in)) { add(where + "input refers to a missing tensor"); inputs_ok = false; continue; }
      if (!has(tensors_[in.value]->consumers_, n.id())) add(where + "not listed as a consumer of '" + tensors_[in.value]->name() + "'");
    }
    for (TensorId out : n.outputs()) {
      if (!contains(out)) { add(where + "output refers to a missing tensor"); continue; }
      if (tensors_[out.value]->producer_ != n.id()) add(where + "output '" + tensors_[out.value]->name() + "' does not name it as producer");
    }
    if (!inputs_ok) continue;
    try {
      const auto expect = infer_output_descs(n.op(), input_descs(n.inputs()), n.attrs());
      if (expect.size() != n.outputs().size()) {
        add(where + "has " + std::to_string(n.outputs().size()) + " outputs, op produces " + std::to_string(expect.size()));
      } else {
        for (std::size_t i = 0; i < expect.size(); ++i) {
          if (!contains(n.outputs()[i])) continue;
          const TensorDesc& have = tensors_[n.outputs()[i].value]->desc();
          if (have.shape != expect[i].shape || have.dtype != expect[i].dtype)
            add(where + "output " + std::to_string(i) + " is " + have.to_string() + " but inference gives " + expect[i].to_string());
        }
      }
    } catch (const CompileError& e) {
      add(where + e.what());
    }
  }

  for (const auto& tp : tensors_) {
    if (!tp) continue;
    const Tensor& t = *tp;
    const std::string where = "tensor '" + t.name() + "': ";
    if (t.producer().valid()) {
      if (!contains(t.producer())) add(where + "producer is missing");
      else if (std::find(nodes_[t.producer().value]->outputs_.begin(), nodes_[t.producer().value]->outputs_.end(), t.id()) ==
               nodes_[t.producer().value]->outputs_.end())
        add(where + "producer does not list it as an output");
    }
    switch (t.kind()) {
      case TensorKind::Input:
        if (t.producer().valid()) add(where + "input has a producer");
        break;
      case TensorKind::Constant:
        if (t.producer().valid()) add(where + "constant has a producer");
        if (!t.data()) add(where + "constant has no data");
        else if (t.desc().size_bytes() != t.data()->size_bytes()) add(where + "constant data size does not match its descriptor");
        break;
      case TensorKind::Intermediate:
        if (!t.producer().valid()) add(where + "intermediate tensor has no producer (dangling)");
        break;
    }
    for (NodeId c : t.consumers()) {
      if (!contains(c)) { add(where + "consumer is missing"); continue; }
      const auto& ins = nodes_[c.value]->inputs_;
      if (std::find(ins.begin(), ins.end(), t.id()) == ins.end()) add(where + "consumer '" + nodes_[c.value]->name() + "' does not read it");
    }
    try { t.desc().validate(); } catch (const CompileError& e) { add(where + e.what()); }
  }

  for (TensorId o : outputs_)
    if (!contains(o)) add("graph output refers to a missing tensor");
  if (!try_topological_order()) add("graph contains a cycle");
  return issues;
}

std::string Graph::dump() const {
  std::ostringstream os;
  os << "graph: " << live_nodes_ << " node(s), " << live_tensors_ << " tensor(s)\n";
  auto name_of = [&](TensorId t) { return contains(t) ? tensors_[t.value]->name() : std::string("<missing>"); };
  for (TensorId id : inputs_) os << "  input " << name_of(id) << " : " << tensor(id).desc().to_string() << "\n";
  for (const auto& t : tensors_)
    if (t && t->is_constant()) os << "  const " << t->name() << " : " << t->desc().to_string() << "\n";
  const auto order = try_topological_order();
  const std::vector<NodeId> nodes = order ? *order : node_ids();
  for (NodeId nid : nodes) {
    const Node& n = *nodes_[nid.value];
    os << "  " << to_string(n.op()) << " '" << n.name() << "'(";
    for (std::size_t i = 0; i < n.inputs().size(); ++i) os << (i ? ", " : "") << name_of(n.inputs()[i]);
    os << ")";
    if (!n.attrs().empty()) os << " " << n.attrs().to_string();
    os << " -> ";
    for (std::size_t i = 0; i < n.outputs().size(); ++i)
      os << (i ? ", " : "") << name_of(n.outputs()[i]) << " : " << tensor(n.outputs()[i]).desc().to_string();
    os << "\n";
  }
  os << "  outputs:";
  for (TensorId o : outputs_) os << " " << name_of(o);
  os << "\n";
  return os.str();
}

}  // namespace cutc
