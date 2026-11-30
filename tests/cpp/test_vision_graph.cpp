#include "test_framework.hpp"
#include "stv/vision/graph/operator_descriptor.hpp"
#include "stv/vision/graph/operator_registry.hpp"
#include "stv/vision/graph/node.hpp"
#include "stv/vision/graph/graph.hpp"

using namespace stv::vision;
using namespace stv::vision::graph;

STV_TEST(VisionGraph, OperatorRegistryContains42Modules) {
    auto& reg = OperatorRegistry::instance();
    ASSERT_EQ(reg.count(), 42ULL);

    // Verify key algorithms exist
    ASSERT_TRUE(reg.find("stv.cv.adaptive_threshold.v1") != nullptr);
    ASSERT_TRUE(reg.find("stv.cv.watershed_segmenter.v1") != nullptr);
    ASSERT_TRUE(reg.find("stv.cv.grabcut_segmenter.v1") != nullptr);
    ASSERT_TRUE(reg.find("stv.cv.farneback_optical_flow.v1") != nullptr);
    ASSERT_TRUE(reg.find("stv.cv.camshift_tracker.v1") != nullptr);
    ASSERT_TRUE(reg.find("stv.cv.inpaint_and_snakes.v1") != nullptr);
}

STV_TEST(VisionGraph, DescriptorMetadataValidation) {
    auto& reg = OperatorRegistry::instance();
    const auto* desc = reg.find("stv.cv.watershed_segmenter.v1");
    ASSERT_TRUE(desc != nullptr);
    ASSERT_TRUE(desc->is_valid());
    ASSERT_EQ(desc->api_version, 1U);
    ASSERT_EQ(static_cast<uint8_t>(desc->state_kind), static_cast<uint8_t>(StateKind::Stateless));
    ASSERT_EQ(static_cast<uint8_t>(desc->gradient_policy), static_cast<uint8_t>(GradientPolicy::None));
    ASSERT_EQ(desc->estimated_fixed_scratch_bytes, 65536ULL);
}

STV_TEST(VisionGraph, SingleNodeExecutionAndTiming) {
    OperatorDescriptor desc;
    desc.stable_id = "test.op.single";
    desc.api_version = 1;

    int exec_count = 0;
    auto node = std::make_shared<VisionNode>(
        "node_1", desc,
        [&exec_count](const OpContext&) {
            exec_count++;
            return Status::Ok();
        }
    );

    VisionGraph graph;
    graph.add_node(node);
    ASSERT_TRUE(graph.validate().ok());

    OpContext ctx{10, 1000, 1, nullptr, 0};
    auto st = graph.execute(ctx);
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(exec_count, 1);

    const auto& trace = graph.last_trace();
    ASSERT_EQ(trace.frame_id, 10ULL);
    ASSERT_EQ(trace.stream_id, 1ULL);
    ASSERT_EQ(trace.node_count(), 1ULL);
    ASSERT_TRUE(trace.node_stats[0].success);
    ASSERT_EQ(trace.node_stats[0].node_id, "node_1");
}

STV_TEST(VisionGraph, LinearPipelineExecution) {
    OperatorDescriptor desc{"test.op", 1};

    std::vector<int> execution_order;

    auto n1 = std::make_shared<VisionNode>("step1", desc, [&execution_order](const OpContext&) {
        execution_order.push_back(1);
        return Status::Ok();
    });
    auto n2 = std::make_shared<VisionNode>("step2", desc, [&execution_order](const OpContext&) {
        execution_order.push_back(2);
        return Status::Ok();
    });
    auto n3 = std::make_shared<VisionNode>("step3", desc, [&execution_order](const OpContext&) {
        execution_order.push_back(3);
        return Status::Ok();
    });

    VisionGraph graph;
    graph.add_node(n1);
    graph.add_node(n2);
    graph.add_node(n3);

    OpContext ctx;
    auto st = graph.execute(ctx);
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(execution_order.size(), 3ULL);
    ASSERT_EQ(execution_order[0], 1);
    ASSERT_EQ(execution_order[1], 2);
    ASSERT_EQ(execution_order[2], 3);
}

STV_TEST(VisionGraph, ExecutionTraceNodeBreakdown) {
    OperatorDescriptor desc{"test.op", 1};
    VisionGraph graph;
    graph.add_node(std::make_shared<VisionNode>("node_a", desc, [](const OpContext&) { return Status::Ok(); }));
    graph.add_node(std::make_shared<VisionNode>("node_b", desc, [](const OpContext&) { return Status::Ok(); }));

    OpContext ctx{55, 2000, 2, nullptr, 0};
    ASSERT_TRUE(graph.execute(ctx).ok());

    const auto& trace = graph.last_trace();
    ASSERT_EQ(trace.node_count(), 2ULL);
    ASSERT_EQ(trace.node_stats[0].node_id, "node_a");
    ASSERT_EQ(trace.node_stats[1].node_id, "node_b");
    ASSERT_TRUE(trace.total_duration_ms >= 0.0);
}

STV_TEST(VisionGraph, DuplicateNodeIdRejection) {
    OperatorDescriptor desc{"test.op", 1};
    VisionGraph graph;
    graph.add_node(std::make_shared<VisionNode>("same_id", desc, [](const OpContext&) { return Status::Ok(); }));
    graph.add_node(std::make_shared<VisionNode>("same_id", desc, [](const OpContext&) { return Status::Ok(); }));

    auto st = graph.validate();
    ASSERT_FALSE(st.ok());
    ASSERT_EQ(static_cast<uint8_t>(st.code), static_cast<uint8_t>(StatusCode::InvalidArgument));
}

STV_TEST(VisionGraph, NodeFailureGracefulHandling) {
    OperatorDescriptor desc{"test.op", 1};
    VisionGraph graph;
    graph.add_node(std::make_shared<VisionNode>("ok_node", desc, [](const OpContext&) { return Status::Ok(); }));
    graph.add_node(std::make_shared<VisionNode>("failing_node", desc, [](const OpContext&) {
        return Status::NumericFailure("Math singularity");
    }));
    graph.add_node(std::make_shared<VisionNode>("unreachable_node", desc, [](const OpContext&) { return Status::Ok(); }));

    OpContext ctx;
    auto st = graph.execute(ctx);
    ASSERT_FALSE(st.ok());
    ASSERT_EQ(static_cast<uint8_t>(st.code), static_cast<uint8_t>(StatusCode::NumericFailure));

    const auto& trace = graph.last_trace();
    ASSERT_EQ(trace.node_count(), 2ULL); // Second node failed, third was not reached
    ASSERT_FALSE(trace.node_stats[1].success);
    ASSERT_EQ(trace.node_stats[1].error_message, "Math singularity");
}

STV_TEST(VisionGraph, StatefulStreamContextIsolation) {
    OperatorDescriptor desc{"test.op.stateful", 1, StateKind::PerStream};
    uint64_t seen_stream = 0;

    auto node = std::make_shared<VisionNode>("stateful_op", desc, [&seen_stream](const OpContext& ctx) {
        seen_stream = ctx.stream_id;
        return Status::Ok();
    });

    VisionGraph graph;
    graph.add_node(node);

    OpContext ctx1{1, 100, 42, nullptr, 0};
    ASSERT_TRUE(graph.execute(ctx1).ok());
    ASSERT_EQ(seen_stream, 42ULL);

    OpContext ctx2{2, 200, 99, nullptr, 0};
    ASSERT_TRUE(graph.execute(ctx2).ok());
    ASSERT_EQ(seen_stream, 99ULL);
}

STV_TEST(VisionGraph, ScratchMemoryEstimation) {
    OperatorDescriptor desc{"test.op.scratch", 1};
    desc.needs_scratch = true;
    desc.estimated_fixed_scratch_bytes = 1048576; // 1 MB

    auto node = std::make_shared<VisionNode>("mem_node", desc, [](const OpContext&) { return Status::Ok(); });

    VisionGraph graph;
    graph.add_node(node);
    OpContext ctx;
    ASSERT_TRUE(graph.execute(ctx).ok());

    ASSERT_EQ(graph.last_trace().node_stats[0].scratch_bytes_used, 1048576ULL);
}

STV_TEST(VisionGraph, EmptyGraphSafety) {
    VisionGraph empty_graph;
    ASSERT_TRUE(empty_graph.empty());
    ASSERT_TRUE(empty_graph.validate().ok());

    OpContext ctx;
    auto st = empty_graph.execute(ctx);
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(empty_graph.last_trace().node_count(), 0ULL);
}

STV_TEST(VisionGraph, DAGTopologicalOrderAndEdgeExecution) {
    OperatorDescriptor desc{"test.dag.op", 1};
    std::vector<std::string> executed_order;

    auto n_a = std::make_shared<VisionNode>("node_a", desc, [&executed_order](const OpContext&) {
        executed_order.push_back("node_a");
        return Status::Ok();
    });
    auto n_b = std::make_shared<VisionNode>("node_b", desc, [&executed_order](const OpContext&) {
        executed_order.push_back("node_b");
        return Status::Ok();
    }, std::vector<std::string>{"node_a"});

    auto n_c = std::make_shared<VisionNode>("node_c", desc, [&executed_order](const OpContext&) {
        executed_order.push_back("node_c");
        return Status::Ok();
    }, std::vector<std::string>{"node_a"});

    auto n_d = std::make_shared<VisionNode>("node_d", desc, [&executed_order](const OpContext&) {
        executed_order.push_back("node_d");
        return Status::Ok();
    }, std::vector<std::string>{"node_b", "node_c"});

    VisionGraph graph;
    // Add in reverse/out-of-order sequence
    graph.add_node(n_d);
    graph.add_node(n_c);
    graph.add_node(n_b);
    graph.add_node(n_a);

    ASSERT_TRUE(graph.validate().ok());

    OpContext ctx;
    auto st = graph.execute(ctx);
    ASSERT_TRUE(st.ok());
    ASSERT_EQ(executed_order.size(), 4ULL);
    // node_a must execute first
    ASSERT_EQ(executed_order[0], "node_a");
    // node_d must execute last (after b and c)
    ASSERT_EQ(executed_order[3], "node_d");
}

STV_TEST(VisionGraph, CycleDetectionRejectsCyclicGraph) {
    OperatorDescriptor desc{"test.cyclic.op", 1};

    auto n1 = std::make_shared<VisionNode>("node_1", desc, [](const OpContext&) { return Status::Ok(); }, std::vector<std::string>{"node_3"});
    auto n2 = std::make_shared<VisionNode>("node_2", desc, [](const OpContext&) { return Status::Ok(); }, std::vector<std::string>{"node_1"});
    auto n3 = std::make_shared<VisionNode>("node_3", desc, [](const OpContext&) { return Status::Ok(); }, std::vector<std::string>{"node_2"});

    VisionGraph cyclic_graph;
    cyclic_graph.add_node(n1);
    cyclic_graph.add_node(n2);
    cyclic_graph.add_node(n3);

    auto val_st = cyclic_graph.validate();
    ASSERT_FALSE(val_st.ok());
    ASSERT_TRUE(std::string_view(val_st.message_str()).find("Cycle detected") != std::string_view::npos);

    OpContext ctx;
    auto exec_st = cyclic_graph.execute(ctx);
    ASSERT_FALSE(exec_st.ok());
}

STV_TEST(VisionGraph, MissingDependencyRejectsGraph) {
    OperatorDescriptor desc{"test.missing.dep", 1};
    auto n = std::make_shared<VisionNode>(
        "orphan_node", desc,
        [](const OpContext&) { return Status::Ok(); },
        std::vector<std::string>{"non_existent_node"}
    );

    VisionGraph graph;
    graph.add_node(n);

    auto st = graph.validate();
    ASSERT_FALSE(st.ok());
    ASSERT_TRUE(std::string_view(st.message_str()).find("unknown input dependency") != std::string_view::npos);
}

STV_TEST(VisionGraph, FallbackExecutionOnFailure) {
    OperatorDescriptor desc{"test.fallback.op", 1};
    desc.fallback_operator_id = "test.fallback.cpu.v1";

    bool fallback_executed = false;
    auto n = std::make_shared<VisionNode>(
        "accelerated_op", desc,
        [](const OpContext&) {
            return Status::InternalError("Hardware accelerator timeout");
        },
        std::vector<std::string>{},
        [&fallback_executed](const OpContext&) {
            fallback_executed = true;
            return Status::Ok();
        }
    );

    VisionGraph graph;
    graph.add_node(n);
    ASSERT_TRUE(graph.validate().ok());

    OpContext ctx;
    auto st = graph.execute(ctx);
    ASSERT_TRUE(st.ok());
    ASSERT_TRUE(fallback_executed);

    const auto& trace = graph.last_trace();
    ASSERT_EQ(trace.node_count(), 1ULL);
    ASSERT_TRUE(trace.node_stats[0].success);
    ASSERT_TRUE(trace.node_stats[0].used_fallback);
    ASSERT_TRUE(trace.node_stats[0].fallback_reason.find("Hardware accelerator timeout") != std::string::npos);
}

STV_TEST(VisionGraph, StreamContextStatePersistenceAcrossFrames) {
    StreamContext stream_ctx(101);
    ASSERT_EQ(stream_ctx.stream_id(), 101ULL);
    ASSERT_FALSE(stream_ctx.has_state("counter"));

    stream_ctx.set_state("counter", int(0));
    ASSERT_TRUE(stream_ctx.has_state("counter"));

    OperatorDescriptor desc{"test.tracker.state", 1, StateKind::PerStream};
    auto tracker_node = std::make_shared<VisionNode>(
        "tracker", desc,
        [](const OpContext& ctx) {
            if (!ctx.stream_ctx) {
                return Status::InvalidArgument("Missing StreamContext in tracker op");
            }
            int* count = ctx.stream_ctx->get_state<int>("counter");
            if (!count) {
                return Status::InternalError("State 'counter' not found");
            }
            (*count)++;
            return Status::Ok();
        }
    );

    VisionGraph graph;
    graph.add_node(tracker_node);

    // Frame 1
    OpContext ctx1{1, 1000, 101, nullptr, 0, &stream_ctx};
    ASSERT_TRUE(graph.execute(ctx1).ok());
    ASSERT_EQ(*stream_ctx.get_state<int>("counter"), 1);

    // Frame 2
    OpContext ctx2{2, 2000, 101, nullptr, 0, &stream_ctx};
    ASSERT_TRUE(graph.execute(ctx2).ok());
    ASSERT_EQ(*stream_ctx.get_state<int>("counter"), 2);

    // Frame 3
    OpContext ctx3{3, 3000, 101, nullptr, 0, &stream_ctx};
    ASSERT_TRUE(graph.execute(ctx3).ok());
    ASSERT_EQ(*stream_ctx.get_state<int>("counter"), 3);

    // Clear state
    stream_ctx.clear_state("counter");
    ASSERT_FALSE(stream_ctx.has_state("counter"));
}

