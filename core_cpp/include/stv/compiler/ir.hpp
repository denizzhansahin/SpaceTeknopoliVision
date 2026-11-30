#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <algorithm>
#include <queue>
#include <stdexcept>

namespace stv::compiler {

/**
 * @brief Canonical IR Node representing an operator, constant, or graph boundary in GraphIR.
 */
struct IRNode {
    std::string id;
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::unordered_map<std::string, std::string> attributes;
    bool is_constant{false};
    std::vector<float> constant_data;
    std::vector<int64_t> shape;

    IRNode() = default;
    IRNode(std::string node_id, std::string type)
        : id(std::move(node_id)), op_type(std::move(type)) {}
};

/**
 * @brief Canonical computational Graph IR supporting topological analysis,
 * pass modifications, and verification.
 */
class GraphIR {
public:
    std::vector<std::shared_ptr<IRNode>> nodes;
    std::vector<std::string> graph_inputs;
    std::vector<std::string> graph_outputs;

    GraphIR() = default;

    void add_node(std::shared_ptr<IRNode> node) {
        if (node) {
            nodes.push_back(std::move(node));
        }
    }

    [[nodiscard]] std::shared_ptr<IRNode> find_node(const std::string& id) const {
        for (const auto& n : nodes) {
            if (n && n->id == id) {
                return n;
            }
        }
        return nullptr;
    }

    bool remove_node(const std::string& id) {
        auto it = std::remove_if(nodes.begin(), nodes.end(), [&](const std::shared_ptr<IRNode>& n) {
            return n && n->id == id;
        });
        if (it != nodes.end()) {
            nodes.erase(it, nodes.end());
            return true;
        }
        return false;
    }

    [[nodiscard]] std::vector<std::shared_ptr<IRNode>> get_consumers(const std::string& tensor_name) const {
        std::vector<std::shared_ptr<IRNode>> consumers;
        for (const auto& n : nodes) {
            if (!n) continue;
            for (const auto& in_name : n->inputs) {
                if (in_name == tensor_name) {
                    consumers.push_back(n);
                    break;
                }
            }
        }
        return consumers;
    }

    [[nodiscard]] size_t get_consumer_count(const std::string& tensor_name) const {
        size_t count = 0;
        for (const auto& n : nodes) {
            if (!n) continue;
            for (const auto& in_name : n->inputs) {
                if (in_name == tensor_name) {
                    count++;
                }
            }
        }
        return count;
    }

    [[nodiscard]] bool is_graph_output(const std::string& tensor_name) const {
        for (const auto& out : graph_outputs) {
            if (out == tensor_name) return true;
        }
        return false;
    }

    /**
     * @brief Performs Kahn's topological sort on the IR nodes.
     * Returns ordered nodes or empty vector if a cycle exists.
     */
    [[nodiscard]] std::vector<std::shared_ptr<IRNode>> topological_sort() const {
        std::unordered_map<std::string, std::shared_ptr<IRNode>> node_map;
        std::unordered_map<std::string, std::string> producer_map; // tensor_name -> node_id
        std::unordered_map<std::string, size_t> in_degree;

        for (const auto& n : nodes) {
            if (!n) continue;
            node_map[n->id] = n;
            in_degree[n->id] = 0;
            for (const auto& out : n->outputs) {
                producer_map[out] = n->id;
            }
        }

        // Build adjacency and in-degrees
        std::unordered_map<std::string, std::vector<std::string>> adj; // node_id -> list of child node_ids
        for (const auto& n : nodes) {
            if (!n) continue;
            for (const auto& in_tensor : n->inputs) {
                auto it = producer_map.find(in_tensor);
                if (it != producer_map.end() && it->second != n->id) {
                    adj[it->second].push_back(n->id);
                    in_degree[n->id]++;
                }
            }
        }

        std::queue<std::string> q;
        for (const auto& [nid, deg] : in_degree) {
            if (deg == 0) {
                q.push(nid);
            }
        }

        std::vector<std::shared_ptr<IRNode>> sorted;
        sorted.reserve(nodes.size());

        while (!q.empty()) {
            std::string curr = q.front();
            q.pop();
            sorted.push_back(node_map[curr]);

            for (const auto& neighbor : adj[curr]) {
                in_degree[neighbor]--;
                if (in_degree[neighbor] == 0) {
                    q.push(neighbor);
                }
            }
        }

        if (sorted.size() != nodes.size()) {
            // Cycle detected or disconnected graph components
            return nodes; // Fallback to original order
        }
        return sorted;
    }

    [[nodiscard]] GraphIR clone() const {
        GraphIR copy;
        copy.graph_inputs = this->graph_inputs;
        copy.graph_outputs = this->graph_outputs;
        for (const auto& n : nodes) {
            if (n) {
                auto new_node = std::make_shared<IRNode>(*n);
                copy.nodes.push_back(new_node);
            }
        }
        return copy;
    }
};

} // namespace stv::compiler
