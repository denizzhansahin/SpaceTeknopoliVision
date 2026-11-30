#pragma once

#include "stv/compiler/rewrite_pass.hpp"
#include <unordered_set>

namespace stv::compiler {

/**
 * @brief Prunes unreachable or unconsumed dead nodes iteratively from GraphIR.
 * A node is dead if none of its outputs are consumed and none are in graph_outputs.
 */
class DeadCodeEliminationPass : public IRewritePass {
public:
    [[nodiscard]] std::string name() const override {
        return "DeadCodeEliminationPass";
    }

    PassResult run(GraphIR& graph) override {
        size_t total_removed = 0;
        bool changed = true;

        while (changed) {
            changed = false;
            std::vector<std::string> to_remove;

            for (const auto& node : graph.nodes) {
                if (!node) continue;

                // Check if any output is a graph output
                bool produces_graph_output = false;
                for (const auto& out : node->outputs) {
                    if (graph.is_graph_output(out)) {
                        produces_graph_output = true;
                        break;
                    }
                }

                if (produces_graph_output) {
                    continue; // Must retain
                }

                // Check if any output is consumed by any other node
                bool has_consumers = false;
                for (const auto& out : node->outputs) {
                    if (graph.get_consumer_count(out) > 0) {
                        has_consumers = true;
                        break;
                    }
                }

                if (!has_consumers) {
                    to_remove.push_back(node->id);
                }
            }

            for (const auto& nid : to_remove) {
                if (graph.remove_node(nid)) {
                    total_removed++;
                    changed = true;
                }
            }
        }

        return PassResult(name(), total_removed > 0, total_removed, 0,
                          "Pruned " + std::to_string(total_removed) + " dead nodes.");
    }
};

} // namespace stv::compiler
