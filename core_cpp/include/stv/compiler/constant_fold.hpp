#pragma once

#include "stv/compiler/rewrite_pass.hpp"
#include <unordered_map>
#include <vector>

namespace stv::compiler {

/**
 * @brief Evaluates compile-time operations whose inputs are all constant tensors,
 * replacing the operation node with a precomputed Constant node.
 */
class ConstantFoldingPass : public IRewritePass {
public:
    [[nodiscard]] std::string name() const override {
        return "ConstantFoldingPass";
    }

    PassResult run(GraphIR& graph) override {
        size_t folded_count = 0;

        for (auto& node : graph.nodes) {
            if (!node || node->is_constant || node->inputs.empty()) {
                continue;
            }

            // Check if all input producers are constant
            bool all_inputs_constant = true;
            std::vector<std::shared_ptr<IRNode>> input_nodes;

            for (const auto& in_name : node->inputs) {
                // Find node that outputs in_name
                std::shared_ptr<IRNode> producer = nullptr;
                for (const auto& n : graph.nodes) {
                    if (!n) continue;
                    for (const auto& out : n->outputs) {
                        if (out == in_name) {
                            producer = n;
                            break;
                        }
                    }
                    if (producer) break;
                }

                if (!producer || !producer->is_constant) {
                    all_inputs_constant = false;
                    break;
                }
                input_nodes.push_back(producer);
            }

            if (!all_inputs_constant || input_nodes.size() != node->inputs.size()) {
                continue;
            }

            // Can fold simple binary ops like Add, Sub, Mul
            if (node->op_type == "Add" && input_nodes.size() == 2) {
                const auto& d1 = input_nodes[0]->constant_data;
                const auto& d2 = input_nodes[1]->constant_data;
                if (d1.size() == d2.size() && !d1.empty()) {
                    std::vector<float> res(d1.size());
                    for (size_t i = 0; i < d1.size(); ++i) {
                        res[i] = d1[i] + d2[i];
                    }
                    node->is_constant = true;
                    node->constant_data = std::move(res);
                    node->inputs.clear(); // No longer depends on producer nodes
                    node->op_type = "Constant";
                    folded_count++;
                }
            } else if (node->op_type == "Mul" && input_nodes.size() == 2) {
                const auto& d1 = input_nodes[0]->constant_data;
                const auto& d2 = input_nodes[1]->constant_data;
                if (d1.size() == d2.size() && !d1.empty()) {
                    std::vector<float> res(d1.size());
                    for (size_t i = 0; i < d1.size(); ++i) {
                        res[i] = d1[i] * d2[i];
                    }
                    node->is_constant = true;
                    node->constant_data = std::move(res);
                    node->inputs.clear();
                    node->op_type = "Constant";
                    folded_count++;
                }
            } else if (node->op_type == "Neg" && input_nodes.size() == 1) {
                const auto& d = input_nodes[0]->constant_data;
                std::vector<float> res(d.size());
                for (size_t i = 0; i < d.size(); ++i) {
                    res[i] = -d[i];
                }
                node->is_constant = true;
                node->constant_data = std::move(res);
                node->inputs.clear();
                node->op_type = "Constant";
                folded_count++;
            }
        }

        return PassResult(name(), folded_count > 0, 0, 0,
                          "Folded " + std::to_string(folded_count) + " constant operations.");
    }
};

} // namespace stv::compiler
