#include "test_framework.hpp"
#include "stv/stream/triple_buffer.hpp"
#include "stv/vision/graph/graph.hpp"
#include "stv/vision/graph/node.hpp"
#include "stv/vision/graph/operator_descriptor.hpp"
#include "stv/scheduler/cancellation_token.hpp"
#include <vector>
#include <memory>

using namespace stv::vision;
using namespace stv::vision::graph;

STV_TEST(SoakTest, TripleBufferLongevity) {
    stv::stream::LockFreeTripleBuffer<int> buffer(0);
    constexpr int kIterations = 500;

    for (int i = 1; i <= kIterations; ++i) {
        buffer.push(i);
        bool updated = buffer.update();
        ASSERT_TRUE(updated);
        ASSERT_EQ(buffer.get_read_buffer(), i);
    }
    ASSERT_EQ(buffer.total_produced(), static_cast<uint64_t>(kIterations));
    ASSERT_EQ(buffer.total_consumed(), static_cast<uint64_t>(kIterations));
    ASSERT_EQ(buffer.total_dropped(), 0ULL);
}

STV_TEST(SoakTest, VisionGraphMemoryStability) {
    OperatorDescriptor desc;
    desc.stable_id = "soak.test.op";
    desc.estimated_fixed_scratch_bytes = 4096;

    int exec_count = 0;
    auto node = std::make_shared<VisionNode>(
        std::string("soak_node"),
        desc,
        [&exec_count](const OpContext&) -> Status {
            exec_count++;
            return Status::Ok();
        }
    );

    VisionGraph graph;
    graph.add_node(node);
    ASSERT_TRUE(graph.validate().ok());

    constexpr int kIterations = 500;
    for (int i = 0; i < kIterations; ++i) {
        OpContext ctx{static_cast<uint64_t>(i), static_cast<int64_t>(1000 + i), 1ULL, nullptr, 0ULL};
        auto st = graph.execute(ctx);
        ASSERT_TRUE(st.ok());
        ASSERT_EQ(graph.last_trace().node_count(), 1ULL);
    }
    ASSERT_EQ(exec_count, kIterations);
}

STV_TEST(SoakTest, CancellationTokenUnderStress) {
    constexpr int kIterations = 500;

    for (int i = 0; i < kIterations; ++i) {
        stv::scheduler::CancellationTokenSource source;
        auto token = source.token();

        ASSERT_FALSE(token.is_cancelled());
        ASSERT_OK(token.check_cancelled());

        source.cancel("Stress cancellation");
        ASSERT_TRUE(token.is_cancelled());
        auto st = token.check_cancelled();
        ASSERT_FALSE(st.ok());
        ASSERT_EQ(st.code(), stv::core::StatusCode::kCancelled);

        source.reset();
        ASSERT_FALSE(token.is_cancelled());
        ASSERT_OK(token.check_cancelled());
    }
}
