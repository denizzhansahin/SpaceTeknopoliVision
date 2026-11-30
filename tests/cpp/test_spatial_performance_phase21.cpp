// tests/cpp/test_spatial_performance_phase21.cpp
#include "test_framework.hpp"
#include "stv/spatial/heterogeneous_scheduler.hpp"

using namespace stv::spatial;

STV_TEST(SpatialPerformancePhase21, SchedulerInitializationAndOverloadStates) {
    HeterogeneousSchedulerCpp scheduler;
    ASSERT_TRUE(scheduler.current_overload_state() == PipelineOverloadStateCpp::NOMINAL);

    // 1. Nominal latency (25 ms) -> NOMINAL
    auto state = scheduler.evaluate_overload_state(25'000'000);
    ASSERT_TRUE(state == PipelineOverloadStateCpp::NOMINAL);

    // 2. Latency 40 ms -> THROTTLED
    state = scheduler.evaluate_overload_state(40'000'000);
    ASSERT_TRUE(state == PipelineOverloadStateCpp::THROTTLED);

    // 3. Latency 65 ms -> DEGRADED
    state = scheduler.evaluate_overload_state(65'000'000);
    ASSERT_TRUE(state == PipelineOverloadStateCpp::DEGRADED);

    // 4. Latency 100 ms -> CRITICAL
    state = scheduler.evaluate_overload_state(100'000'000);
    ASSERT_TRUE(state == PipelineOverloadStateCpp::CRITICAL);
}

STV_TEST(SpatialPerformancePhase21, PriorityInvariantsAndDropPolicy) {
    HeterogeneousSchedulerCpp scheduler;

    // Invariant: P0 (Critical Pose & Tracking) is NEVER dropped, even under CRITICAL overload and max queue
    scheduler.force_overload_state(PipelineOverloadStateCpp::CRITICAL);
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::CRITICAL_P0, 0));
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::CRITICAL_P0, 16));

    // Under CRITICAL overload: P2 (Preview) and P3 (Async Indexing) are dropped
    ASSERT_TRUE(scheduler.should_drop_or_throttle(StagePriorityCpp::MEDIUM_P2, 0));
    ASSERT_TRUE(scheduler.should_drop_or_throttle(StagePriorityCpp::LOW_ASYNC_P3, 0));

    // Under DEGRADED overload: P3 is dropped, P2 is throttled if queue > 4
    scheduler.force_overload_state(PipelineOverloadStateCpp::DEGRADED);
    ASSERT_TRUE(scheduler.should_drop_or_throttle(StagePriorityCpp::LOW_ASYNC_P3, 0));
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::MEDIUM_P2, 2));
    ASSERT_TRUE(scheduler.should_drop_or_throttle(StagePriorityCpp::MEDIUM_P2, 6));

    // Under NOMINAL: low queue accepts all
    scheduler.force_overload_state(PipelineOverloadStateCpp::NOMINAL);
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::LOW_ASYNC_P3, 2));
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::MEDIUM_P2, 2));

    // Bounded queue: when queue >= MAX_QUEUE_DEPTH (16), non-P0 tasks are dropped
    ASSERT_TRUE(scheduler.should_drop_or_throttle(StagePriorityCpp::HIGH_P1, 16));
    ASSERT_FALSE(scheduler.should_drop_or_throttle(StagePriorityCpp::CRITICAL_P0, 16));
}

STV_TEST(SpatialPerformancePhase21, CostFunctionBackendMapping) {
    HeterogeneousSchedulerCpp scheduler;

    // Small data (100 KB): CPU vs Accelerator
    float cost_cpu = scheduler.compute_backend_cost(1, ExecutionBackendCpp::CPU_SIMD, 100'000, 4.0f, 2.0f);
    float cost_accel = scheduler.compute_backend_cost(1, ExecutionBackendCpp::APPLE_METAL, 100'000, 4.0f, 2.0f);

    ASSERT_TRUE(cost_cpu > 0.0f);
    ASSERT_TRUE(cost_accel > 0.0f);
    // With small data, accelerator should be faster
    ASSERT_TRUE(cost_accel < cost_cpu);

    // Very large data transfer overhead penalty test
    float cost_huge_accel = scheduler.compute_backend_cost(1, ExecutionBackendCpp::APPLE_METAL, 500'000'000, 4.0f, 2.0f);
    ASSERT_TRUE(cost_huge_accel > cost_cpu);
}

STV_TEST(SpatialPerformancePhase21, TieredMemoryAndUtilityRankedEviction) {
    MemoryBudgetProfileCpp budget;
    budget.max_ram_bytes = 1000; // Small custom budget for testing
    HeterogeneousSchedulerCpp scheduler(budget);

    // Allocate 3 blocks
    bool ok1 = scheduler.allocate_block(101, 300, 0.9f, true);  // Pinned, high utility
    bool ok2 = scheduler.allocate_block(102, 300, 0.4f, false); // Unpinned, low utility
    bool ok3 = scheduler.allocate_block(103, 300, 0.7f, false); // Unpinned, medium utility

    ASSERT_TRUE(ok1 && ok2 && ok3);
    ASSERT_EQ(scheduler.memory_budget().current_ram_usage_bytes, 900);
    ASSERT_EQ(scheduler.memory_budget().pinned_keyframe_count, 1);

    // Allocate 4th block of size 200: total would be 1100 > 1000.
    // Eviction must trigger: victim must be block 102 (utility 0.4, lowest unpinned)
    bool ok4 = scheduler.allocate_block(104, 200, 0.8f, false);
    ASSERT_TRUE(ok4);
    // 900 - 300 (block 102 evicted) + 200 = 800 bytes
    ASSERT_EQ(scheduler.memory_budget().current_ram_usage_bytes, 800);

    // Pin block 103
    ASSERT_TRUE(scheduler.pin_block(103));
    ASSERT_EQ(scheduler.memory_budget().pinned_keyframe_count, 2);

    // Unpin block 103
    ASSERT_TRUE(scheduler.unpin_block(103));
    ASSERT_EQ(scheduler.memory_budget().pinned_keyframe_count, 1);
}

STV_TEST(SpatialPerformancePhase21, TelemetryRecordingAndCircularBuffer) {
    HeterogeneousSchedulerCpp scheduler;

    StageExecutionTelemetryCpp telem1{
        .stage_id = 1,
        .priority = StagePriorityCpp::CRITICAL_P0,
        .backend = ExecutionBackendCpp::CPU_SIMD,
        .latency_ns = 5'000'000,
        .queue_wait_ns = 200'000,
        .transfer_ns = 0,
        .memory_bytes = 1024 * 1024,
        .dropped = false,
        .fallback_active = false
    };

    scheduler.record_stage_telemetry(telem1);
    ASSERT_EQ(scheduler.telemetry_count(), 1);

    const auto& rec = scheduler.get_telemetry(0);
    ASSERT_EQ(rec.stage_id, 1);
    ASSERT_EQ(rec.latency_ns, 5'000'000);
    ASSERT_TRUE(rec.priority == StagePriorityCpp::CRITICAL_P0);
}
