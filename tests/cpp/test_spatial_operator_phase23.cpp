// tests/cpp/test_spatial_operator_phase23.cpp
#include "test_framework.hpp"
#include "stv/spatial/operator_bridge.hpp"

using namespace stv::spatial;

STV_TEST(SpatialOperatorPhase23, CalibrationValidatorNominalAndFOV) {
    IntrinsicsInputCpp in{};
    in.width = 640;
    in.height = 480;
    in.fx = 525.0;
    in.fy = 525.0;
    in.cx = 320.0;
    in.cy = 240.0;
    in.k1 = 0.01;
    in.k2 = -0.005;
    in.p1 = 0.0001;
    in.p2 = -0.0001;
    in.min_depth_m = 0.2;
    in.max_depth_m = 10.0;

    auto report = CalibrationValidatorCpp::validate(in);
    ASSERT_TRUE(report.is_valid());
    ASSERT_EQ(static_cast<int>(report.status), static_cast<int>(CalibrationSanityCpp::Valid));

    // For 640x480 with fx=525: 2 * atan(320 / 525) * 180 / pi ~= 62.7 degrees
    ASSERT_TRUE(report.hfov_deg > 60.0f && report.hfov_deg < 65.0f);
    // For fy=525: 2 * atan(240 / 525) * 180 / pi ~= 49.1 degrees
    ASSERT_TRUE(report.vfov_deg > 45.0f && report.vfov_deg < 52.0f);
    ASSERT_TRUE(std::strlen(report.remediation_action) > 0);
}

STV_TEST(SpatialOperatorPhase23, CalibrationValidatorBoundsAndSanity) {
    // 1. Zero resolution
    IntrinsicsInputCpp in1{};
    in1.width = 0;
    auto rep1 = CalibrationValidatorCpp::validate(in1);
    ASSERT_FALSE(rep1.is_valid());
    ASSERT_EQ(static_cast<int>(rep1.status), static_cast<int>(CalibrationSanityCpp::InvalidIntrinsics));

    // 2. Negative focal length
    IntrinsicsInputCpp in2{};
    in2.fx = -100.0;
    auto rep2 = CalibrationValidatorCpp::validate(in2);
    ASSERT_FALSE(rep2.is_valid());
    ASSERT_EQ(static_cast<int>(rep2.status), static_cast<int>(CalibrationSanityCpp::InvalidIntrinsics));

    // 3. Principal point out of bounds
    IntrinsicsInputCpp in3{};
    in3.cx = 700.0; // width is 640
    auto rep3 = CalibrationValidatorCpp::validate(in3);
    ASSERT_FALSE(rep3.is_valid());
    ASSERT_EQ(static_cast<int>(rep3.status), static_cast<int>(CalibrationSanityCpp::InvalidIntrinsics));

    // 4. Inverted depth bounds
    IntrinsicsInputCpp in4{};
    in4.min_depth_m = 10.0;
    in4.max_depth_m = 2.0;
    auto rep4 = CalibrationValidatorCpp::validate(in4);
    ASSERT_FALSE(rep4.is_valid());
    ASSERT_EQ(static_cast<int>(rep4.status), static_cast<int>(CalibrationSanityCpp::InvalidIntrinsics));
}

STV_TEST(SpatialOperatorPhase23, CalibrationValidatorWarnings) {
    // Low resolution warning
    IntrinsicsInputCpp in_low{};
    in_low.width = 160;
    in_low.height = 120;
    in_low.fx = 150.0;
    in_low.fy = 150.0;
    in_low.cx = 80.0;
    in_low.cy = 60.0;
    auto rep_low = CalibrationValidatorCpp::validate(in_low);
    ASSERT_TRUE(rep_low.is_valid()); // Warnings still valid for basic run
    ASSERT_EQ(static_cast<int>(rep_low.status), static_cast<int>(CalibrationSanityCpp::WarningLowRes));

    // Zero distortion warning
    IntrinsicsInputCpp in_zero_dist{};
    in_zero_dist.width = 640;
    in_zero_dist.height = 480;
    in_zero_dist.fx = 525.0;
    in_zero_dist.fy = 525.0;
    in_zero_dist.cx = 320.0;
    in_zero_dist.cy = 240.0;
    in_zero_dist.k1 = 0.0;
    in_zero_dist.k2 = 0.0;
    in_zero_dist.p1 = 0.0;
    in_zero_dist.p2 = 0.0;
    auto rep_dist = CalibrationValidatorCpp::validate(in_zero_dist);
    ASSERT_TRUE(rep_dist.is_valid());
    ASSERT_EQ(static_cast<int>(rep_dist.status), static_cast<int>(CalibrationSanityCpp::WarningDistortionUnchecked));
}

STV_TEST(SpatialOperatorPhase23, EntityAuditTrackerReplayAndInvariants) {
    EntityAuditTrackerCpp tracker;
    ASSERT_EQ(tracker.size(), 0);

    tracker.record(1000, 42, EntityAuditActionCpp::Rename, 0, "operator_1", "Renamed to Coffee Mug");
    tracker.record(2000, 42, EntityAuditActionCpp::Merge, 108, "operator_1", "Merged into Kitchen Mug");
    tracker.record(3000, 108, EntityAuditActionCpp::Split, 201, "operator_2", "Split mistaken view");

    ASSERT_EQ(tracker.size(), 3);

    auto rec0 = tracker.at(0);
    ASSERT_EQ(rec0.entity_id, 42);
    ASSERT_EQ(static_cast<int>(rec0.action), static_cast<int>(EntityAuditActionCpp::Rename));
    ASSERT_EQ(std::string(rec0.operator_name), "operator_1");
    ASSERT_EQ(std::string(rec0.notes), "Renamed to Coffee Mug");

    auto rec1 = tracker.at(1);
    ASSERT_EQ(rec1.entity_id, 42);
    ASSERT_EQ(rec1.target_or_new_entity_id, 108);
    ASSERT_EQ(static_cast<int>(rec1.action), static_cast<int>(EntityAuditActionCpp::Merge));

    auto rec2 = tracker.at(2);
    ASSERT_EQ(rec2.entity_id, 108);
    ASSERT_EQ(rec2.target_or_new_entity_id, 201);
    ASSERT_EQ(static_cast<int>(rec2.action), static_cast<int>(EntityAuditActionCpp::Split));
}

STV_TEST(SpatialOperatorPhase23, DiagnosticSamplerCircularBuffer) {
    DiagnosticSamplerCpp sampler;
    ASSERT_EQ(sampler.size(), 0);

    for (uint32_t i = 0; i < 70; ++i) {
        sampler.add_sample(
            1000 + i * 100,
            15.0f + static_cast<float>(i % 10),
            128.0f + static_cast<float>(i),
            i % 4,
            i / 20
        );
    }

    // Capacity is 64
    ASSERT_EQ(sampler.size(), DiagnosticSamplerCpp::SAMPLE_CAPACITY);

    auto latest = sampler.latest();
    ASSERT_EQ(latest.timestamp_ns, 1000 + 69 * 100);
    ASSERT_EQ(latest.queue_depth, 69 % 4);
}
