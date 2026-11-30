#include "test_framework.hpp"
#include "stv/scheduler/cancellation_token.hpp"
#include "stv/scheduler/memory_lifetime.hpp"

STV_TEST(SchedulerTest, CancellationTokenBasic) {
    stv::scheduler::CancellationTokenSource source;
    auto token = source.token();

    ASSERT_FALSE(token.is_cancelled());
    ASSERT_OK(token.check_cancelled());

    source.cancel("User requested stop");
    ASSERT_TRUE(token.is_cancelled());
    ASSERT_EQ(token.cancellation_reason(), "User requested stop");

    auto st = token.check_cancelled();
    ASSERT_FALSE(st.ok());
    ASSERT_EQ(st.code(), stv::core::StatusCode::kCancelled);
}

STV_TEST(SchedulerTest, CancellationTokenReset) {
    stv::scheduler::CancellationTokenSource source;
    auto token = source.token();

    source.cancel("Temporary cancel");
    ASSERT_TRUE(source.is_cancelled());
    ASSERT_TRUE(token.is_cancelled());

    source.reset();
    ASSERT_FALSE(source.is_cancelled());
    ASSERT_FALSE(token.is_cancelled());
    ASSERT_OK(token.check_cancelled());
}

STV_TEST(SchedulerTest, MemoryLifetimePeak) {
    stv::scheduler::MemoryLifetimePlanner planner;
    planner.set_persistent_memory(1024); // 1 KB model weights

    // Buffer A: alive during steps 0 to 2, size 2048
    planner.add_buffer({"bA", "conv1_out", 2048, 0, 2, 64, 0});
    // Buffer B: alive during steps 1 to 3, size 4096
    planner.add_buffer({"bB", "conv2_out", 4096, 1, 3, 64, 0});
    // Buffer C: alive during steps 4 to 5, size 1024
    planner.add_buffer({"bC", "conv3_out", 1024, 4, 5, 64, 0});

    // Step 0: 1024 + 2048 = 3072
    // Step 1: 1024 + 2048 + 4096 = 7168 (Peak!)
    // Step 2: 1024 + 2048 + 4096 = 7168 (Peak!)
    // Step 3: 1024 + 4096 = 5120
    // Step 4: 1024 + 1024 = 2048
    // Step 5: 1024 + 1024 = 2048
    size_t peak = planner.compute_peak_memory();
    ASSERT_EQ(peak, 7168);

    auto timeline = planner.compute_timeline();
    ASSERT_EQ(timeline.size(), 6);
    ASSERT_EQ(timeline[0].first, 0);
    ASSERT_EQ(timeline[0].second, 3072);
    ASSERT_EQ(timeline[1].first, 1);
    ASSERT_EQ(timeline[1].second, 7168);
    ASSERT_EQ(timeline[2].first, 2);
    ASSERT_EQ(timeline[2].second, 7168);
    ASSERT_EQ(timeline[3].first, 3);
    ASSERT_EQ(timeline[3].second, 5120);
    ASSERT_EQ(timeline[4].first, 4);
    ASSERT_EQ(timeline[4].second, 2048);
}

STV_TEST(SchedulerTest, MemoryLifetimeReuse) {
    stv::scheduler::MemoryLifetimePlanner planner;

    // Buffer 1: steps 0 to 1, 1024 bytes
    planner.add_buffer({"b1", "stage1", 1024, 0, 1, 64, 0});
    // Buffer 2: steps 2 to 3, 1024 bytes (strictly disjoint from Buffer 1)
    planner.add_buffer({"b2", "stage2", 1024, 2, 3, 64, 0});
    // Buffer 3: steps 4 to 5, 512 bytes (strictly disjoint from Buffer 1 & 2)
    planner.add_buffer({"b3", "stage3", 512, 4, 5, 64, 0});

    auto plan = planner.plan_arena_offsets();
    ASSERT_TRUE(plan.valid);
    // Because b1, b2, and b3 never overlap in time, they should all be able to reuse offset 0!
    // Total arena size should be 1024 bytes instead of 1024 + 1024 + 512 = 2560 bytes!
    ASSERT_EQ(plan.total_arena_size, 1024);
    for (const auto& b : plan.buffers) {
        ASSERT_EQ(b.assigned_offset, 0);
    }
}

STV_TEST(SchedulerTest, MemoryLifetimeOverlappingValidation) {
    stv::scheduler::MemoryLifetimePlanner planner;

    // A: [0, 3], size 1000, align 64 -> ends at 1000
    // B: [2, 4], size 2000, align 64 -> overlaps with A during [2, 3]!
    // C: [4, 6], size 800,  align 64 -> overlaps with B during [4, 4]!
    planner.add_buffer({"A", "nodeA", 1000, 0, 3, 64, 0});
    planner.add_buffer({"B", "nodeB", 2000, 2, 4, 64, 0});
    planner.add_buffer({"C", "nodeC", 800,  4, 6, 64, 0});

    auto plan = planner.plan_arena_offsets();
    ASSERT_TRUE(plan.valid);

    // Verify all alignments
    for (const auto& b : plan.buffers) {
        ASSERT_EQ(b.assigned_offset % 64, 0);
    }

    // Verify A and B do not overlap spatially
    size_t a_start = 0, a_end = 0;
    size_t b_start = 0, b_end = 0;
    size_t c_start = 0, c_end = 0;
    for (const auto& b : plan.buffers) {
        if (b.id == "A") { a_start = b.assigned_offset; a_end = a_start + b.size_bytes; }
        if (b.id == "B") { b_start = b.assigned_offset; b_end = b_start + b.size_bytes; }
        if (b.id == "C") { c_start = b.assigned_offset; c_end = c_start + b.size_bytes; }
    }

    // A and B overlap in time -> must not overlap in space
    ASSERT_TRUE(a_end <= b_start || b_end <= a_start);

    // B and C overlap in time -> must not overlap in space
    ASSERT_TRUE(b_end <= c_start || c_end <= b_start);

    // Planner's validation check must pass
    ASSERT_TRUE(stv::scheduler::MemoryLifetimePlanner::validate_plan(plan));
}
