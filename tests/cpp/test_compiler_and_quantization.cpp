#include "test_framework.hpp"
#include "stv/compiler/ir.hpp"
#include "stv/compiler/graph_hash.hpp"
#include "stv/compiler/dead_code_elimination.hpp"
#include "stv/compiler/constant_fold.hpp"
#include "stv/compiler/fusion_pass.hpp"
#include "stv/compiler/shape_profiles.hpp"
#include "stv/nn/quantization/affine_quantizer.hpp"
#include "stv/nn/quantization/fake_quantize.hpp"

#include <vector>
#include <string>
#include <cmath>

using namespace stv::compiler;
using namespace stv::nn::quantization;

STV_TEST(CompilerAndQuantizationTest, GraphIRValidationAndTopologicalSort) {
    GraphIR graph;
    graph.graph_inputs = {"input_img"};
    graph.graph_outputs = {"out_c"};

    auto node_c = std::make_shared<IRNode>("node_c", "Activation");
    node_c->inputs = {"out_b"};
    node_c->outputs = {"out_c"};

    auto node_a = std::make_shared<IRNode>("node_a", "Conv2D");
    node_a->inputs = {"input_img"};
    node_a->outputs = {"out_a"};

    auto node_b = std::make_shared<IRNode>("node_b", "BatchNorm");
    node_b->inputs = {"out_a"};
    node_b->outputs = {"out_b"};

    // Add nodes in scrambled order: C, A, B
    graph.add_node(node_c);
    graph.add_node(node_a);
    graph.add_node(node_b);

    auto sorted = graph.topological_sort();
    ASSERT_EQ(sorted.size(), 3u);
    ASSERT_EQ(sorted[0]->id, std::string("node_a"));
    ASSERT_EQ(sorted[1]->id, std::string("node_b"));
    ASSERT_EQ(sorted[2]->id, std::string("node_c"));

    ASSERT_EQ(graph.get_consumer_count("out_a"), 1u);
    ASSERT_EQ(graph.get_consumers("out_a")[0]->id, std::string("node_b"));
}

STV_TEST(CompilerAndQuantizationTest, GraphHashDeterminismAndDiff) {
    GraphIR g1;
    g1.graph_inputs = {"x"};
    g1.graph_outputs = {"y"};
    auto n1 = std::make_shared<IRNode>("op1", "Relu");
    n1->inputs = {"x"};
    n1->outputs = {"y"};
    g1.add_node(n1);

    std::string hash1 = compute_graph_hash(g1);
    ASSERT_EQ(hash1.size(), 64u); // Valid 64-character SHA-256 hex string

    // Repeated call must produce identical hash
    std::string hash1_repeat = compute_graph_hash(g1);
    ASSERT_EQ(hash1, hash1_repeat);

    // Modified graph must produce distinct hash
    GraphIR g2 = g1.clone();
    g2.nodes[0]->op_type = "GELU";
    std::string hash2 = compute_graph_hash(g2);
    ASSERT_TRUE(hash1 != hash2);
}

STV_TEST(CompilerAndQuantizationTest, DeadCodeEliminationPassRemovesUnusedNodes) {
    GraphIR graph;
    graph.graph_inputs = {"in"};
    graph.graph_outputs = {"out_used"};

    auto used = std::make_shared<IRNode>("used_node", "Conv2D");
    used->inputs = {"in"};
    used->outputs = {"out_used"};

    auto dead = std::make_shared<IRNode>("dead_node", "Identity");
    dead->inputs = {"in"};
    dead->outputs = {"out_dead"}; // Not consumed and not in graph_outputs

    graph.add_node(used);
    graph.add_node(dead);
    ASSERT_EQ(graph.nodes.size(), 2u);

    DeadCodeEliminationPass dce;
    auto res = dce.run(graph);
    ASSERT_TRUE(res.modified);
    ASSERT_EQ(res.nodes_removed, 1u);
    ASSERT_EQ(graph.nodes.size(), 1u);
    ASSERT_EQ(graph.nodes[0]->id, std::string("used_node"));
}

STV_TEST(CompilerAndQuantizationTest, ConstantFoldingPassPrecomputesConstants) {
    GraphIR graph;
    graph.graph_inputs = {};
    graph.graph_outputs = {"folded_out"};

    auto c1 = std::make_shared<IRNode>("c1", "Constant");
    c1->is_constant = true;
    c1->constant_data = {10.0f, 20.0f};
    c1->outputs = {"t_c1"};

    auto c2 = std::make_shared<IRNode>("c2", "Constant");
    c2->is_constant = true;
    c2->constant_data = {1.5f, 2.5f};
    c2->outputs = {"t_c2"};

    auto add_node = std::make_shared<IRNode>("add_op", "Add");
    add_node->inputs = {"t_c1", "t_c2"};
    add_node->outputs = {"folded_out"};

    graph.add_node(c1);
    graph.add_node(c2);
    graph.add_node(add_node);

    ConstantFoldingPass cf;
    auto res = cf.run(graph);
    ASSERT_TRUE(res.modified);

    auto target = graph.find_node("add_op");
    ASSERT_TRUE(target != nullptr);
    ASSERT_TRUE(target->is_constant);
    ASSERT_EQ(target->op_type, std::string("Constant"));
    ASSERT_EQ(target->constant_data.size(), 2u);
    ASSERT_NEAR(target->constant_data[0], 11.5f, 1e-5f);
    ASSERT_NEAR(target->constant_data[1], 22.5f, 1e-5f);
}

STV_TEST(CompilerAndQuantizationTest, ConvBNReluFusionPassMatchesPattern) {
    GraphIR graph;
    graph.graph_inputs = {"img"};
    graph.graph_outputs = {"relu_out"};

    auto conv = std::make_shared<IRNode>("conv_0", "Conv2D");
    conv->inputs = {"img"};
    conv->outputs = {"conv_out"};

    auto bn = std::make_shared<IRNode>("bn_0", "BatchNorm");
    bn->inputs = {"conv_out"};
    bn->outputs = {"bn_out"};

    auto relu = std::make_shared<IRNode>("relu_0", "ReLU");
    relu->inputs = {"bn_out"};
    relu->outputs = {"relu_out"};

    graph.add_node(conv);
    graph.add_node(bn);
    graph.add_node(relu);

    ASSERT_EQ(graph.nodes.size(), 3u);

    ConvBNReluFusionPass fusion;
    auto res = fusion.run(graph);
    ASSERT_TRUE(res.modified);
    ASSERT_EQ(graph.nodes.size(), 1u);
    ASSERT_EQ(graph.nodes[0]->op_type, std::string("FusedConvBNRelu"));
    ASSERT_EQ(graph.nodes[0]->inputs[0], std::string("img"));
    ASSERT_EQ(graph.nodes[0]->outputs[0], std::string("relu_out"));
}

STV_TEST(CompilerAndQuantizationTest, ShapeProfileValidationAndFallbackPolicy) {
    ShapeProfile prof;
    prof.min_shape = {1, 3, 224, 224};
    prof.opt_shape = {1, 3, 640, 640};
    prof.max_shape = {4, 3, 1024, 1024};
    prof.fallback_policy = ProfileFallbackPolicy::RESIZE_PAD;

    ASSERT_EQ(fallback_policy_name(prof.fallback_policy), std::string("RESIZE_PAD"));

    // Valid shape
    std::vector<int64_t> valid_s = {2, 3, 512, 512};
    ASSERT_TRUE(prof.is_valid_input(valid_s));

    // Exceeds max batch
    std::vector<int64_t> big_batch = {8, 3, 512, 512};
    ASSERT_TRUE(!prof.is_valid_input(big_batch));

    // Smaller than min height
    std::vector<int64_t> small_h = {1, 3, 128, 512};
    ASSERT_TRUE(!prof.is_valid_input(small_h));
}

STV_TEST(CompilerAndQuantizationTest, AffineQuantizationAndDequantization) {
    float data[4] = {-12.7f, 0.0f, 6.35f, 12.7f};
    auto params = calibrate_symmetric_int8(data, 4);

    ASSERT_TRUE(params.is_valid());
    ASSERT_NEAR(params.scale, 0.1f, 1e-5f);
    ASSERT_EQ(params.zero_point, 0);

    int8_t quantized[4] = {0};
    quantize_affine(data, quantized, 4, params);

    ASSERT_EQ(quantized[0], -127);
    ASSERT_EQ(quantized[1], 0);
    ASSERT_EQ(quantized[2], 64);
    ASSERT_EQ(quantized[3], 127);

    float dequantized[4] = {0.0f};
    dequantize_affine(quantized, dequantized, 4, params);

    ASSERT_NEAR(dequantized[0], -12.7f, 1e-4f);
    ASSERT_NEAR(dequantized[1], 0.0f, 1e-4f);
    ASSERT_NEAR(dequantized[2], 6.4f, 0.1f);
    ASSERT_NEAR(dequantized[3], 12.7f, 1e-4f);
}

STV_TEST(CompilerAndQuantizationTest, FakeQuantizeKernelBitAccurate) {
    float src[3] = {-1.0f, 0.5f, 2.0f};
    float dst[3] = {0.0f};
    float scale = 0.5f;

    fake_quantize_forward(src, dst, 3, scale, 0, -128, 127);

    // -1.0 / 0.5 = -2 -> dequantized = -2 * 0.5 = -1.0
    ASSERT_NEAR(dst[0], -1.0f, 1e-6f);
    // 0.5 / 0.5 = 1 -> dequantized = 1 * 0.5 = 0.5
    ASSERT_NEAR(dst[1], 0.5f, 1e-6f);
    // 2.0 / 0.5 = 4 -> dequantized = 4 * 0.5 = 2.0
    ASSERT_NEAR(dst[2], 2.0f, 1e-6f);
}
