#pragma once

#include <vector>
#include <string>
#include <memory>
#include <unordered_set>
#include <unordered_map>
#include <queue>
#include <chrono>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/graph/node.hpp"

namespace stv::vision::graph {

/**
 * ExecutionTrace holds the end-to-end timing, per-node latency breakdown,
 * and memory metrics for a graph execution cycle.
 */
struct ExecutionTrace {
    uint64_t frame_id{0};
    uint64_t stream_id{0};
    double total_duration_ms{0.0};
    std::vector<NodeExecutionStats> node_stats;

    [[nodiscard]] size_t node_count() const noexcept {
        return node_stats.size();
    }
};

/**
 * VisionGraph represents a typed, validated computational Directed Acyclic Graph (DAG)
 * of vision nodes with topological execution, cycle detection, and fallback support.
 */
class VisionGraph {
public:
    VisionGraph() = default;

    void add_node(std::shared_ptr<VisionNode> node) {
        if (node) {
            nodes_.push_back(std::move(node));
        }
    }

    Status add_edge(const std::string& from_node, const std::string& to_node) {
        auto* target = find_node(to_node);
        if (!target) {
            return Status::InvalidArgument("Destination node not found in VisionGraph");
        }
        if (!find_node(from_node)) {
            return Status::InvalidArgument("Source node not found in VisionGraph");
        }
        target->add_input(from_node);
        return Status::Ok();
    }

    [[nodiscard]] VisionNode* find_node(const std::string& node_id) const noexcept {
        for (const auto& node : nodes_) {
            if (node && node->node_id() == node_id) {
                return node.get();
            }
        }
        return nullptr;
    }

    [[nodiscard]] size_t node_count() const noexcept {
        return nodes_.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return nodes_.empty();
    }

    [[nodiscard]] Status validate() const {
        std::unordered_set<std::string> seen_ids;
        for (const auto& node : nodes_) {
            if (!node) {
                return Status::InvalidArgument("VisionGraph contains a null node pointer");
            }
            if (node->node_id().empty()) {
                return Status::InvalidArgument("VisionGraph node has empty node_id");
            }
            if (seen_ids.find(node->node_id()) != seen_ids.end()) {
                return Status::InvalidArgument("Duplicate node_id detected in VisionGraph");
            }
            seen_ids.insert(node->node_id());

            if (!node->descriptor().is_valid()) {
                return Status::InvalidArgument("VisionGraph node has an invalid OperatorDescriptor");
            }
        }

        // Validate dependencies and detect cycles
        for (const auto& node : nodes_) {
            for (const auto& in_id : node->inputs()) {
                if (seen_ids.find(in_id) == seen_ids.end()) {
                    return Status::InvalidArgument("VisionGraph node references unknown input dependency");
                }
            }
        }

        // Kahn's algorithm for DAG cycle detection
        auto [sort_st, _] = topological_sort();
        if (!sort_st.ok()) {
            return sort_st;
        }

        return Status::Ok();
    }

    [[nodiscard]] std::pair<Status, std::vector<std::shared_ptr<VisionNode>>> topological_sort() const {
        std::unordered_map<std::string, size_t> in_degree;
        std::unordered_map<std::string, std::vector<std::string>> adj;
        std::unordered_map<std::string, std::shared_ptr<VisionNode>> node_map;

        for (const auto& node : nodes_) {
            if (!node) continue;
            node_map[node->node_id()] = node;
            in_degree[node->node_id()] = node->inputs().size();
            for (const auto& in_id : node->inputs()) {
                adj[in_id].push_back(node->node_id());
            }
        }

        std::queue<std::string> zero_in;
        for (const auto& node : nodes_) {
            if (node && in_degree[node->node_id()] == 0) {
                zero_in.push(node->node_id());
            }
        }

        std::vector<std::shared_ptr<VisionNode>> sorted;
        sorted.reserve(nodes_.size());

        while (!zero_in.empty()) {
            std::string curr = zero_in.front();
            zero_in.pop();
            sorted.push_back(node_map[curr]);

            for (const auto& next : adj[curr]) {
                if (--in_degree[next] == 0) {
                    zero_in.push(next);
                }
            }
        }

        if (sorted.size() != nodes_.size()) {
            return {Status::InvalidArgument("Cycle detected in VisionGraph"), {}};
        }

        return {Status::Ok(), std::move(sorted)};
    }

    Status execute(const OpContext& ctx) {
        Status val_st = validate();
        if (!val_st.ok()) {
            return val_st;
        }

        auto [sort_st, sorted_nodes] = topological_sort();
        if (!sort_st.ok()) {
            return sort_st;
        }

        last_trace_ = ExecutionTrace{};
        last_trace_.frame_id = ctx.frame_id;
        last_trace_.stream_id = ctx.stream_id;

        auto t_total_start = std::chrono::steady_clock::now();

        for (const auto& node : sorted_nodes) {
            NodeExecutionStats stats;
            stats.node_id = node->node_id();
            stats.stable_id = node->descriptor().stable_id ? node->descriptor().stable_id : "";
            stats.scratch_bytes_used = node->descriptor().estimated_fixed_scratch_bytes;
            stats.device = "cpu";

            auto t_node_start = std::chrono::steady_clock::now();
            auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_node_start.time_since_epoch()
            ).count();
            stats.start_time_ns = start_ns;

            Status st = node->run(ctx);

            if (!st.ok() && node->has_fallback()) {
                stats.used_fallback = true;
                stats.fallback_reason = std::string("Primary execution failed: ") + st.message_str();
                st = node->run_fallback(ctx);
            }

            auto t_node_end = std::chrono::steady_clock::now();
            auto end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                t_node_end.time_since_epoch()
            ).count();
            stats.end_time_ns = end_ns;

            std::chrono::duration<double, std::milli> node_ms = t_node_end - t_node_start;
            stats.duration_ms = node_ms.count();

            if (!st.ok()) {
                stats.success = false;
                stats.error_message = st.message_str();
                last_trace_.node_stats.push_back(std::move(stats));

                auto t_total_end = std::chrono::steady_clock::now();
                std::chrono::duration<double, std::milli> total_ms = t_total_end - t_total_start;
                last_trace_.total_duration_ms = total_ms.count();
                return st;
            }

            stats.success = true;
            last_trace_.node_stats.push_back(std::move(stats));
        }

        auto t_total_end = std::chrono::steady_clock::now();
        std::chrono::duration<double, std::milli> total_ms = t_total_end - t_total_start;
        last_trace_.total_duration_ms = total_ms.count();

        return Status::Ok();
    }

    [[nodiscard]] const ExecutionTrace& last_trace() const noexcept {
        return last_trace_;
    }

    void clear() {
        nodes_.clear();
        last_trace_ = ExecutionTrace{};
    }

private:
    std::vector<std::shared_ptr<VisionNode>> nodes_;
    ExecutionTrace last_trace_;
};

} // namespace stv::vision::graph
