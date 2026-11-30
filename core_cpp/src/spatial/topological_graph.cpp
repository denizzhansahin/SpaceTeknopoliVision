#include "stv/spatial/topological_graph.hpp"

#include <queue>
#include <algorithm>
#include <cmath>

namespace stv::spatial {

uint32_t TopologicalGraphCpp::add_node(
    const std::string& label,
    PlaceTypeCpp type,
    double x,
    double y,
    double var_x,
    double var_y
) {
    uint32_t id = next_node_id_++;
    PlaceNodeCpp node;
    node.node_id = id;
    node.label = label.empty() ? ("Place_" + std::to_string(id)) : label;
    node.place_type = type;
    node.x = x;
    node.y = y;
    node.var_x = var_x;
    node.var_y = var_y;
    node.visits = 1;
    node.confidence = 1.0;

    size_t idx = nodes_.size();
    nodes_.push_back(std::move(node));
    node_id_to_index_[id] = idx;
    adjacency_.emplace_back();
    return id;
}

uint32_t TopologicalGraphCpp::add_edge(
    uint32_t src,
    uint32_t dst,
    double length_m,
    double traversability,
    double risk,
    double uncertainty,
    EdgeDirectionCpp dir
) {
    auto it_src = node_id_to_index_.find(src);
    auto it_dst = node_id_to_index_.find(dst);
    if (it_src == node_id_to_index_.end() || it_dst == node_id_to_index_.end()) {
        return 0;
    }

    uint32_t id = next_edge_id_++;
    PassageEdgeCpp edge;
    edge.edge_id = id;
    edge.source_node = src;
    edge.target_node = dst;
    edge.length_m = std::max(0.01, length_m);
    edge.traversability = std::max(0.0, std::min(1.0, traversability));
    edge.risk = std::max(0.0, std::min(1.0, risk));
    edge.uncertainty = std::max(0.0, std::min(1.0, uncertainty));
    edge.direction = dir;
    edge.is_blocked = false;
    edge.confidence = 1.0;

    size_t edge_idx = edges_.size();
    edges_.push_back(edge);
    edge_id_to_index_[id] = edge_idx;

    size_t src_idx = it_src->second;
    size_t dst_idx = it_dst->second;

    if (dir == EdgeDirectionCpp::FORWARD || dir == EdgeDirectionCpp::BIDIRECTIONAL) {
        adjacency_[src_idx].push_back({id, dst});
    }
    if (dir == EdgeDirectionCpp::BACKWARD || dir == EdgeDirectionCpp::BIDIRECTIONAL) {
        adjacency_[dst_idx].push_back({id, src});
    }

    return id;
}

void TopologicalGraphCpp::mark_edge_blocked(uint32_t edge_id, bool blocked) {
    auto it = edge_id_to_index_.find(edge_id);
    if (it != edge_id_to_index_.end()) {
        edges_[it->second].is_blocked = blocked;
    }
}

const PlaceNodeCpp* TopologicalGraphCpp::get_node(uint32_t id) const {
    auto it = node_id_to_index_.find(id);
    if (it == node_id_to_index_.end()) {
        return nullptr;
    }
    return &nodes_[it->second];
}

const PassageEdgeCpp* TopologicalGraphCpp::get_edge(uint32_t id) const {
    auto it = edge_id_to_index_.find(id);
    if (it == edge_id_to_index_.end()) {
        return nullptr;
    }
    return &edges_[it->second];
}

std::vector<uint32_t> TopologicalGraphCpp::find_dead_ends() const {
    std::vector<uint32_t> dead_ends;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].place_type == PlaceTypeCpp::DEAD_END || adjacency_[i].size() <= 1) {
            dead_ends.push_back(nodes_[i].node_id);
        }
    }
    return dead_ends;
}

double TopologicalGraphCpp::compute_edge_cost(const PassageEdgeCpp& edge, RoutingPolicyCpp policy) const noexcept {
    double alpha = 1.0;  // length weight
    double beta = 1.5;   // risk weight
    double gamma = 0.5;  // uncertainty weight
    double delta = 1.0;  // roughness/step cost weight

    switch (policy) {
        case RoutingPolicyCpp::SHORTEST:
            alpha = 1.0;
            beta = 0.05;
            gamma = 0.0;
            delta = 0.0;
            break;
        case RoutingPolicyCpp::SAFEST:
            alpha = 0.3;
            beta = 5.0;
            gamma = 1.0;
            delta = 3.0;
            break;
        case RoutingPolicyCpp::BALANCED:
            alpha = 1.0;
            beta = 1.5;
            gamma = 0.5;
            delta = 1.0;
            break;
        case RoutingPolicyCpp::EXPLORATORY:
            alpha = 0.5;
            beta = 0.5;
            gamma = 0.2;
            delta = 0.5;
            break;
    }

    double roughness = std::max(0.0, 1.0 - edge.traversability);
    return alpha * edge.length_m + beta * edge.risk + gamma * edge.uncertainty + delta * roughness;
}

double TopologicalGraphCpp::euclidean_distance(uint32_t n1, uint32_t n2) const noexcept {
    auto it1 = node_id_to_index_.find(n1);
    auto it2 = node_id_to_index_.find(n2);
    if (it1 == node_id_to_index_.end() || it2 == node_id_to_index_.end()) {
        return 0.0;
    }
    const auto& p1 = nodes_[it1->second];
    const auto& p2 = nodes_[it2->second];
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

RoutePlanCpp TopologicalGraphCpp::plan_route(
    uint32_t start_node,
    uint32_t goal_node,
    RoutingPolicyCpp policy,
    bool avoid_blocked,
    double max_risk
) const {
    RoutePlanCpp plan;

    auto it_start = node_id_to_index_.find(start_node);
    auto it_goal = node_id_to_index_.find(goal_node);
    if (it_start == node_id_to_index_.end() || it_goal == node_id_to_index_.end()) {
        plan.status = RouteStatusCpp::INVALID_NODES;
        return plan;
    }

    if (start_node == goal_node) {
        plan.status = RouteStatusCpp::SUCCESS;
        plan.path_node_ids.push_back(start_node);
        plan.total_length_m = 0.0;
        plan.total_cost = 0.0;
        return plan;
    }

    const size_t N = nodes_.size();
    const double INF = std::numeric_limits<double>::infinity();

    std::vector<double> g_score(N, INF);
    std::vector<double> f_score(N, INF);
    std::vector<int32_t> came_from_node(N, -1);
    std::vector<int32_t> came_from_edge(N, -1);
    std::vector<bool> closed(N, false);

    size_t start_idx = it_start->second;
    size_t goal_idx = it_goal->second;

    g_score[start_idx] = 0.0;
    f_score[start_idx] = euclidean_distance(start_node, goal_node);

    // Min-heap: element (f_score, node_index)
    using QueueElem = std::pair<double, size_t>;
    std::priority_queue<QueueElem, std::vector<QueueElem>, std::greater<QueueElem>> open_set;
    open_set.emplace(f_score[start_idx], start_idx);

    uint32_t blocked_avoided = 0;
    bool found = false;

    while (!open_set.empty()) {
        auto [current_f, curr_idx] = open_set.top();
        open_set.pop();

        if (curr_idx == goal_idx) {
            found = true;
            break;
        }

        if (closed[curr_idx]) {
            continue;
        }
        closed[curr_idx] = true;

        uint32_t curr_id = nodes_[curr_idx].node_id;

        for (const auto& adj : adjacency_[curr_idx]) {
            const auto* edge_ptr = get_edge(adj.edge_id);
            if (!edge_ptr) continue;

            if (avoid_blocked && edge_ptr->is_blocked) {
                blocked_avoided++;
                continue;
            }

            if (edge_ptr->risk > max_risk) {
                continue;
            }

            auto it_neighbor = node_id_to_index_.find(adj.neighbor_node);
            if (it_neighbor == node_id_to_index_.end()) continue;
            size_t neighbor_idx = it_neighbor->second;

            if (closed[neighbor_idx]) {
                continue;
            }

            double edge_cost = compute_edge_cost(*edge_ptr, policy);
            double tentative_g = g_score[curr_idx] + edge_cost;

            if (tentative_g < g_score[neighbor_idx]) {
                came_from_node[neighbor_idx] = static_cast<int32_t>(curr_id);
                came_from_edge[neighbor_idx] = static_cast<int32_t>(adj.edge_id);
                g_score[neighbor_idx] = tentative_g;
                double h = euclidean_distance(adj.neighbor_node, goal_node);
                f_score[neighbor_idx] = tentative_g + h;
                open_set.emplace(f_score[neighbor_idx], neighbor_idx);
            }
        }
    }

    plan.blocked_edges_avoided = blocked_avoided;

    if (!found) {
        plan.status = (blocked_avoided > 0) ? RouteStatusCpp::BLOCKED : RouteStatusCpp::NO_PATH;
        return plan;
    }

    // Reconstruct path
    std::vector<uint32_t> path;
    uint32_t curr = goal_node;
    double total_length = 0.0;
    double total_cost = g_score[goal_idx];

    while (curr != start_node) {
        path.push_back(curr);
        size_t idx = node_id_to_index_.at(curr);
        int32_t e_id = came_from_edge[idx];
        if (e_id >= 0) {
            const auto* e = get_edge(static_cast<uint32_t>(e_id));
            if (e) {
                total_length += e->length_m;
            }
        }
        int32_t prev = came_from_node[idx];
        if (prev < 0) break;
        curr = static_cast<uint32_t>(prev);
    }
    path.push_back(start_node);
    std::reverse(path.begin(), path.end());

    plan.status = RouteStatusCpp::SUCCESS;
    plan.path_node_ids = std::move(path);
    plan.total_length_m = total_length;
    plan.total_cost = total_cost;
    return plan;
}

} // namespace stv::spatial
