#include <cutc/runtime/memory_planner.hpp>

#include <algorithm>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace cutc {

namespace {
std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }
bool overlaps_in_time(const BufferRequest& a, const BufferRequest& b) { return a.first <= b.last && b.first <= a.last; }
}  // namespace

// ----------------------------------------------------------- offset solver

OffsetAssignment assign_offsets(std::span<const BufferRequest> reqs, std::size_t alignment) {
  require(alignment > 0 && (alignment & (alignment - 1)) == 0, "assign_offsets: alignment must be a power of two");
  OffsetAssignment out;
  out.offsets.assign(reqs.size(), 0);

  std::vector<std::size_t> order(reqs.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (reqs[a].size != reqs[b].size) return reqs[a].size > reqs[b].size;
    return reqs[a].first < reqs[b].first;
  });

  std::vector<std::size_t> placed;
  for (std::size_t i : order) {
    const std::size_t size = align_up(reqs[i].size, alignment);
    std::vector<std::pair<std::size_t, std::size_t>> busy;  // address ranges of buffers alive at the same time
    for (std::size_t j : placed)
      if (overlaps_in_time(reqs[i], reqs[j])) busy.emplace_back(out.offsets[j], out.offsets[j] + align_up(reqs[j].size, alignment));
    std::sort(busy.begin(), busy.end());
    std::size_t candidate = 0;
    for (const auto& [lo, hi] : busy) {
      if (candidate + size <= lo) break;  // fits in the gap before this buffer
      candidate = std::max(candidate, hi);
    }
    out.offsets[i] = candidate;
    out.total = std::max(out.total, candidate + size);
    placed.push_back(i);
  }
  return out;
}

// ------------------------------------------------------------------- plan

std::string MemoryPlan::summary() const {
  std::ostringstream os;
  os << "arena " << arena_bytes << " B (naive " << naive_bytes << " B, lower bound " << lower_bound_bytes
     << " B), weights " << weights_bytes << " B, " << aliased_tensors << " aliased tensor(s), " << schedule.size()
     << " step(s)";
  return os.str();
}

MemoryPlan plan_memory(const Graph& g, const PlanOptions& opt) {
  MemoryPlan plan;
  plan.alignment = opt.alignment;
  plan.schedule = g.topological_order();

  std::uint32_t max_id = 0;
  for (TensorId t : g.tensor_ids()) max_id = std::max(max_id, t.value);
  plan.placement.assign(static_cast<std::size_t>(max_id) + 1, std::nullopt);
  plan.alias_root.resize(static_cast<std::size_t>(max_id) + 1);
  for (TensorId t : g.tensor_ids()) plan.alias_root[t.value] = t;

  std::unordered_map<std::uint32_t, std::size_t> step;  // node id -> schedule position
  for (std::size_t i = 0; i < plan.schedule.size(); ++i) step[plan.schedule[i].value] = i;

  const auto is_output = [&](TensorId t) { return std::find(g.outputs().begin(), g.outputs().end(), t) != g.outputs().end(); };
  const auto bytes_of = [&](TensorId t) {
    const auto b = g.tensor(t).desc().size_bytes();
    require(b.has_value(), "plan_memory: tensor '" + g.tensor(t).name() + "' has a dynamic shape; call specialize_shapes() first");
    return *b;
  };

  // Reshape outputs that are not model outputs alias their input's storage.
  std::unordered_map<std::uint32_t, TensorId> alias_of;
  if (opt.alias_reshape)
    for (NodeId nid : plan.schedule) {
      const Node& n = g.node(nid);
      if (n.op() == OpKind::Reshape && !is_output(n.outputs()[0])) alias_of[n.outputs()[0].value] = n.inputs()[0];
    }
  const auto root = [&](TensorId t) {
    while (alias_of.contains(t.value)) t = alias_of.at(t.value);
    return t;
  };

  // Fixed locations: weights, user inputs, user outputs.
  std::size_t weight_cursor = 0;
  for (TensorId t : g.tensor_ids()) {
    const Tensor& tensor = g.tensor(t);
    const std::size_t b = bytes_of(t);
    if (tensor.kind() == TensorKind::Constant) {
      plan.placement[t.value] = TensorPlacement{StorageKind::Weights, weight_cursor, b};
      weight_cursor += align_up(b, opt.alignment);
    } else if (tensor.kind() == TensorKind::Input) {
      plan.placement[t.value] = TensorPlacement{StorageKind::UserInput, 0, b};
    } else if (is_output(t)) {
      plan.placement[t.value] = TensorPlacement{StorageKind::UserOutput, 0, b};
    }
  }
  plan.weights_bytes = weight_cursor;

  // Arena buffers: one per non-aliased intermediate; lifetime = producer step .. last read
  // of the tensor or of any alias of it.
  std::vector<TensorId> arena_tensors;
  std::unordered_map<std::uint32_t, std::size_t> buf_index;
  std::vector<BufferRequest> reqs;
  for (TensorId t : g.tensor_ids()) {
    if (plan.placement[t.value] || alias_of.contains(t.value)) continue;
    const std::size_t s = step.at(g.tensor(t).producer().value);
    buf_index[t.value] = reqs.size();
    reqs.push_back({bytes_of(t), s, s});
    arena_tensors.push_back(t);
  }
  for (TensorId t : g.tensor_ids()) {
    const auto it = buf_index.find(root(t).value);
    if (it == buf_index.end()) continue;
    for (NodeId c : g.tensor(t).consumers()) reqs[it->second].last = std::max(reqs[it->second].last, step.at(c.value));
  }

  const OffsetAssignment asg = assign_offsets(reqs, opt.alignment);
  for (std::size_t i = 0; i < arena_tensors.size(); ++i)
    plan.placement[arena_tensors[i].value] = TensorPlacement{StorageKind::Arena, asg.offsets[i], reqs[i].size};
  plan.arena_bytes = asg.total;

  for (const auto& [t, r] : alias_of) {
    (void)r;
    const TensorId rt = root(TensorId(t));
    plan.placement[t] = plan.placement[rt.value];
    plan.placement[t]->bytes = bytes_of(TensorId(t));
    plan.alias_root[t] = rt;
    ++plan.aliased_tensors;
  }

  // Bounds for reporting: no sharing at all vs. the unavoidable peak.
  for (const auto& r : reqs) plan.naive_bytes += align_up(r.size, opt.alignment);
  for (std::size_t s = 0; s < plan.schedule.size(); ++s) {
    std::size_t live = 0;
    for (const auto& r : reqs)
      if (r.first <= s && s <= r.last) live += align_up(r.size, opt.alignment);
    plan.lower_bound_bytes = std::max(plan.lower_bound_bytes, live);
  }
  return plan;
}

std::vector<std::string> verify_plan(const Graph& g, const MemoryPlan& plan) {
  std::vector<std::string> issues;
  std::unordered_map<std::uint32_t, std::size_t> step;
  for (std::size_t i = 0; i < plan.schedule.size(); ++i) step[plan.schedule[i].value] = i;
  if (plan.schedule.size() != g.num_nodes()) issues.push_back("schedule does not cover every node");

  for (TensorId t : g.tensor_ids()) {
    const std::string where = "tensor '" + g.tensor(t).name() + "': ";
    if (t.value >= plan.placement.size() || !plan.placement[t.value]) {
      issues.push_back(where + "has no placement");
      continue;
    }
    const TensorPlacement& p = *plan.placement[t.value];
    if (p.bytes < g.tensor(t).desc().size_bytes().value_or(0)) issues.push_back(where + "placement is smaller than the tensor");
    if (p.offset % plan.alignment != 0) issues.push_back(where + "offset is not aligned");
    const std::size_t limit = p.kind == StorageKind::Arena ? plan.arena_bytes : p.kind == StorageKind::Weights ? plan.weights_bytes : 0;
    if ((p.kind == StorageKind::Arena || p.kind == StorageKind::Weights) && p.offset + p.bytes > limit)
      issues.push_back(where + "placement exceeds its region");
    const TensorKind k = g.tensor(t).kind();
    if (k == TensorKind::Constant && p.kind != StorageKind::Weights) issues.push_back(where + "constant is not in the weight blob");
    if (k == TensorKind::Input && p.kind != StorageKind::UserInput) issues.push_back(where + "input is not a user input");
    const bool is_out = std::find(g.outputs().begin(), g.outputs().end(), t) != g.outputs().end();
    if (is_out && k == TensorKind::Intermediate && p.kind != StorageKind::UserOutput) issues.push_back(where + "model output is not a user output");
    const NodeId prod = g.tensor(t).producer();
    const bool is_view = prod.valid() && g.node(prod).op() == OpKind::Reshape;  // may live in its input's buffer
    if (!is_out && !is_view && p.kind == StorageKind::UserOutput) issues.push_back(where + "non-output placed in a user output buffer");
  }

  // Group arena tensors by storage root: a Reshape output that sits at its input's address is
  // the same storage. A group is alive from its root's producer to the last read of any member.
  const auto same_place = [&](TensorId a, TensorId b) {
    return plan.placement[a.value] && plan.placement[b.value] && plan.placement[a.value]->kind == StorageKind::Arena &&
           plan.placement[b.value]->kind == StorageKind::Arena && plan.placement[a.value]->offset == plan.placement[b.value]->offset;
  };
  const auto root_of = [&](TensorId t) {
    for (;;) {
      const NodeId p = g.tensor(t).producer();
      if (!p.valid() || g.node(p).op() != OpKind::Reshape || !same_place(t, g.node(p).inputs()[0])) return t;
      t = g.node(p).inputs()[0];
    }
  };
  struct Group { TensorId root; std::size_t lo = 0, hi = 0, first = SIZE_MAX, last = 0; };
  std::unordered_map<std::uint32_t, Group> groups;
  for (TensorId t : g.tensor_ids()) {
    if (t.value >= plan.placement.size() || !plan.placement[t.value] || plan.placement[t.value]->kind != StorageKind::Arena) continue;
    const TensorId r = root_of(t);
    Group& grp = groups[r.value];
    grp.root = r;
    grp.lo = plan.placement[r.value]->offset;
    grp.hi = std::max(grp.hi, plan.placement[t.value]->offset + plan.placement[t.value]->bytes);
    if (t == r) grp.first = std::min(grp.first, step.at(g.tensor(t).producer().value));
    for (NodeId c : g.tensor(t).consumers()) grp.last = std::max(grp.last, step.at(c.value));
    grp.last = std::max(grp.last, step.at(g.tensor(t).producer().value));
  }
  std::vector<Group> gv;
  for (auto& [k, v] : groups) gv.push_back(v);
  std::sort(gv.begin(), gv.end(), [](const Group& a, const Group& b) { return a.root < b.root; });
  for (std::size_t i = 0; i < gv.size(); ++i)
    for (std::size_t j = i + 1; j < gv.size(); ++j) {
      const Group &a = gv[i], &b = gv[j];
      if (a.first <= b.last && b.first <= a.last && a.lo < b.hi && b.lo < a.hi)
        issues.push_back("'" + g.tensor(a.root).name() + "' and '" + g.tensor(b.root).name() + "' are live together but overlap in memory");
    }
  if (plan.arena_bytes < plan.lower_bound_bytes) issues.push_back("arena is smaller than the live-set lower bound");
  return issues;
}

}  // namespace cutc
