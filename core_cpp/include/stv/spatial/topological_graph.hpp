#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <limits>
#include <cmath>

namespace stv::spatial {

enum class PlaceTypeCpp : uint8_t {
    START = 0,
    JUNCTION = 1,
    CORRIDOR = 2,
    ROOM = 3,
    DOORWAY = 4,
    DEAD_END = 5
};

enum class EdgeDirectionCpp : uint8_t {
    BIDIRECTIONAL = 0,
    FORWARD = 1,
    BACKWARD = 2
};

enum class RoutingPolicyCpp : uint8_t {
    SHORTEST = 0,
    SAFEST = 1,
    BALANCED = 2,
    EXPLORATORY = 3
};

enum class RouteStatusCpp : uint8_t {
    SUCCESS = 0,
    BLOCKED = 1,
    NO_PATH = 2,
    INVALID_NODES = 3
};

struct PlaceNodeCpp {
    uint32_t node_id{0};
    std::string label{};
    PlaceTypeCpp place_type{PlaceTypeCpp::JUNCTION};
    double x{0.0};
    double y{0.0};
    double var_x{0.01};
    double var_y{0.01};
    uint32_t visits{1};
    double confidence{1.0};
};

struct PassageEdgeCpp {
    uint32_t edge_id{0};
    uint32_t source_node{0};
    uint32_t target_node{0};
    double length_m{1.0};
    double traversability{1.0};
    double risk{0.0};
    double uncertainty{0.0};
    EdgeDirectionCpp direction{EdgeDirectionCpp::BIDIRECTIONAL};
    bool is_blocked{false};
    double confidence{1.0};
};

struct RoutePlanCpp {
    RouteStatusCpp status{RouteStatusCpp::NO_PATH};
    std::vector<uint32_t> path_node_ids{};
    double total_length_m{0.0};
    double total_cost{0.0};
    uint32_t blocked_edges_avoided{0};
};

class TopologicalGraphCpp {
public:
    TopologicalGraphCpp() = default;
    ~TopologicalGraphCpp() = default;

    uint32_t add_node(const std::string& label, PlaceTypeCpp type, double x, double y, double var_x = 0.01, double var_y = 0.01);
    uint32_t add_edge(uint32_t src, uint32_t dst, double length_m, double traversability = 1.0, double risk = 0.0, double uncertainty = 0.0, EdgeDirectionCpp dir = EdgeDirectionCpp::BIDIRECTIONAL);

    void mark_edge_blocked(uint32_t edge_id, bool blocked = true);
    const PlaceNodeCpp* get_node(uint32_t id) const;
    const PassageEdgeCpp* get_edge(uint32_t id) const;

    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }

    std::vector<uint32_t> find_dead_ends() const;

    RoutePlanCpp plan_route(
        uint32_t start_node,
        uint32_t goal_node,
        RoutingPolicyCpp policy = RoutingPolicyCpp::BALANCED,
        bool avoid_blocked = true,
        double max_risk = 0.8
    ) const;

    double compute_edge_cost(const PassageEdgeCpp& edge, RoutingPolicyCpp policy) const noexcept;
    double euclidean_distance(uint32_t n1, uint32_t n2) const noexcept;

private:
    struct AdjacencyEntry {
        uint32_t edge_id;
        uint32_t neighbor_node;
    };

    std::vector<PlaceNodeCpp> nodes_;
    std::vector<PassageEdgeCpp> edges_;
    std::unordered_map<uint32_t, size_t> node_id_to_index_;
    std::unordered_map<uint32_t, size_t> edge_id_to_index_;
    std::vector<std::vector<AdjacencyEntry>> adjacency_;
    uint32_t next_node_id_{1};
    uint32_t next_edge_id_{1};
};

} // namespace stv::spatial
