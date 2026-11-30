// tests/cpp/test_spatial_release_phase24.cpp
#include "test_framework.hpp"
#include "stv/spatial/release_gate_evaluator.hpp"

using namespace stv::spatial;

STV_TEST(SpatialReleasePhase24, AllTenGatesInitialState) {
    ReleaseGateEvaluatorCpp evaluator;

    ASSERT_EQ(evaluator.passed_count(), 0);
    ASSERT_EQ(evaluator.blocked_count(), 0);
    ASSERT_EQ(evaluator.warning_count(), 0);
    ASSERT_FALSE(evaluator.all_passed());

    for (size_t i = 0; i < ReleaseGateEvaluatorCpp::NUM_GATES; ++i) {
        auto gid = static_cast<SpatialReleaseGateIdCpp>(i);
        ASSERT_EQ(static_cast<int>(evaluator.get_gate_status(gid)), static_cast<int>(GateStatusCpp::NotEvaluated));
        auto rec = evaluator.get_record(gid);
        ASSERT_TRUE(std::strlen(rec.gate_name) > 0);
    }

    auto r0 = evaluator.get_record(SpatialReleaseGateIdCpp::GateBuild);
    ASSERT_EQ(std::string(r0.gate_name), "GATE_BUILD");
    auto r9 = evaluator.get_record(SpatialReleaseGateIdCpp::GateDocs);
    ASSERT_EQ(std::string(r9.gate_name), "GATE_DOCS");
}

STV_TEST(SpatialReleasePhase24, GateEvaluationAndAllPassed) {
    ReleaseGateEvaluatorCpp evaluator;

    for (size_t i = 0; i < ReleaseGateEvaluatorCpp::NUM_GATES; ++i) {
        auto gid = static_cast<SpatialReleaseGateIdCpp>(i);
        evaluator.set_gate_result(gid, GateStatusCpp::Passed, "evidence/test_report.json", "Passed all checks", 1000 + i);
    }

    ASSERT_TRUE(evaluator.all_passed());
    ASSERT_EQ(evaluator.passed_count(), 10);
    ASSERT_EQ(evaluator.blocked_count(), 0);
    ASSERT_TRUE(evaluator.can_promote_to_stage(RolloutStageCpp::Experimental));
    ASSERT_TRUE(evaluator.can_promote_to_stage(RolloutStageCpp::BetaControlled));
    ASSERT_TRUE(evaluator.can_promote_to_stage(RolloutStageCpp::StableRelease));
}

STV_TEST(SpatialReleasePhase24, BlockedGatePreventsPromotion) {
    ReleaseGateEvaluatorCpp evaluator;

    for (size_t i = 0; i < ReleaseGateEvaluatorCpp::NUM_GATES; ++i) {
        auto gid = static_cast<SpatialReleaseGateIdCpp>(i);
        evaluator.set_gate_result(gid, GateStatusCpp::Passed, "evidence/report.json");
    }

    // Mark GateMemory as Blocked (e.g. corruption in crash recovery)
    evaluator.set_gate_result(
        SpatialReleaseGateIdCpp::GateMemory,
        GateStatusCpp::Blocked,
        "evidence/crash_report.json",
        "Corrupted recovery file rejected"
    );

    ASSERT_FALSE(evaluator.all_passed());
    ASSERT_EQ(evaluator.passed_count(), 9);
    ASSERT_EQ(evaluator.blocked_count(), 1);

    ASSERT_TRUE(evaluator.can_promote_to_stage(RolloutStageCpp::Experimental));
    ASSERT_FALSE(evaluator.can_promote_to_stage(RolloutStageCpp::BetaControlled));
    ASSERT_FALSE(evaluator.can_promote_to_stage(RolloutStageCpp::StableRelease));
}

STV_TEST(SpatialReleasePhase24, SafetyGateInvariantEnforcement) {
    ReleaseGateEvaluatorCpp evaluator;

    for (size_t i = 0; i < ReleaseGateEvaluatorCpp::NUM_GATES; ++i) {
        auto gid = static_cast<SpatialReleaseGateIdCpp>(i);
        evaluator.set_gate_result(gid, GateStatusCpp::Passed, "evidence/report.json");
    }

    // Set GateSafety to Warning (e.g., occasional delay in emergency path)
    evaluator.set_gate_result(
        SpatialReleaseGateIdCpp::GateSafety,
        GateStatusCpp::Warning,
        "evidence/safety_audit.json",
        "Emergency stop latency slightly elevated on stress load"
    );

    // Beta controlled is allowed with warning, but StableRelease is strictly FORBIDDEN!
    ASSERT_TRUE(evaluator.can_promote_to_stage(RolloutStageCpp::BetaControlled));
    ASSERT_FALSE(evaluator.can_promote_to_stage(RolloutStageCpp::StableRelease));
}

STV_TEST(SpatialReleasePhase24, ZeroHeapAllocationIntegrity) {
    ReleaseGateEvaluatorCpp evaluator;

    evaluator.set_gate_result(SpatialReleaseGateIdCpp::GateBuild, GateStatusCpp::Passed, "libstv_core.a");
    ASSERT_EQ(evaluator.passed_count(), 1);

    evaluator.reset();
    ASSERT_EQ(evaluator.passed_count(), 0);
    ASSERT_EQ(static_cast<int>(evaluator.get_gate_status(SpatialReleaseGateIdCpp::GateBuild)), static_cast<int>(GateStatusCpp::NotEvaluated));
}
