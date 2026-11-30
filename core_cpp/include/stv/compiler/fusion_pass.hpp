#pragma once

#include "stv/compiler/rewrite_pass.hpp"
#include <string>
#include <vector>

namespace stv::compiler {

/**
 * @brief Fuses Conv2D -> BatchNorm -> ReLU sequences into FusedConvBNRelu nodes.
 * Safety constraints:
 * - Conv output must have exactly 1 consumer (the BatchNorm node) and not be a graph output.
 * - BatchNorm output must have exactly 1 consumer (the ReLU node) and not be a graph output.
 */
class ConvBNReluFusionPass : public IRewritePass {
public:
    [[nodiscard]] std::string name() const override {
        return "ConvBNReluFusionPass";
    }

    PassResult run(GraphIR& graph) override {
        size_t fusions_count = 0;
        bool changed = true;

        while (changed) {
            changed = false;
            std::shared_ptr<IRNode> matched_conv = nullptr;
            std::shared_ptr<IRNode> matched_bn = nullptr;
            std::shared_ptr<IRNode> matched_relu = nullptr;

            for (const auto& conv_node : graph.nodes) {
                if (!conv_node || conv_node->op_type != "Conv2D" || conv_node->outputs.empty()) {
                    continue;
                }

                const std::string& conv_out = conv_node->outputs[0];
                if (graph.is_graph_output(conv_out) || graph.get_consumer_count(conv_out) != 1) {
                    continue;
                }

                auto bn_consumers = graph.get_consumers(conv_out);
                if (bn_consumers.empty() || bn_consumers[0]->op_type != "BatchNorm" || bn_consumers[0]->outputs.empty()) {
                    continue;
                }
                auto bn_node = bn_consumers[0];
                const std::string& bn_out = bn_node->outputs[0];

                if (graph.is_graph_output(bn_out) || graph.get_consumer_count(bn_out) != 1) {
                    continue;
                }

                auto relu_consumers = graph.get_consumers(bn_out);
                if (relu_consumers.empty() || (relu_consumers[0]->op_type != "ReLU" && relu_consumers[0]->op_type != "Relu")) {
                    continue;
                }
                auto relu_node = relu_consumers[0];

                matched_conv = conv_node;
                matched_bn = bn_node;
                matched_relu = relu_node;
                break;
            }

            if (matched_conv && matched_bn && matched_relu) {
                // Perform fusion:
                // Create fused node with conv's ID, inputs from conv, outputs from relu
                auto fused_node = std::make_shared<IRNode>(matched_conv->id + "_fused_bn_relu", "FusedConvBNRelu");
                fused_node->inputs = matched_conv->inputs;
                fused_node->outputs = matched_relu->outputs;
                fused_node->attributes = matched_conv->attributes;
                fused_node->attributes["has_bn"] = "true";
                fused_node->attributes["has_relu"] = "true";

                // Remove original 3 nodes
                graph.remove_node(matched_conv->id);
                graph.remove_node(matched_bn->id);
                graph.remove_node(matched_relu->id);

                // Add fused node
                graph.add_node(fused_node);

                fusions_count++;
                changed = true;
            }
        }

        return PassResult(name(), fusions_count > 0, fusions_count * 2, fusions_count,
                          "Executed " + std::to_string(fusions_count) + " Conv+BN+ReLU fusions.");
    }
};

} // namespace stv::compiler
