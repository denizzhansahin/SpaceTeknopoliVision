// examples/spatial/cpp/spatial_operator_quickstart.cpp
// Phase 23 C++20 Operator Quickstart Example

#include <iostream>
#include "stv/spatial/operator_bridge.hpp"

using namespace stv::spatial;

int main() {
    std::cout << "=== SpaceTeknopoliVision C++20 Operator Quickstart ===" << std::endl;

    // 1. Validate camera intrinsics
    IntrinsicsInputCpp cam{};
    cam.width = 640;
    cam.height = 480;
    cam.fx = 525.0;
    cam.fy = 525.0;
    cam.cx = 320.0;
    cam.cy = 240.0;
    cam.k1 = 0.01;
    cam.k2 = -0.005;
    cam.min_depth_m = 0.2;
    cam.max_depth_m = 8.0;

    auto report = CalibrationValidatorCpp::validate(cam);
    std::cout << "Calibration Status : " << (report.is_valid() ? "VALID" : "INVALID") << std::endl;
    std::cout << "HFOV / VFOV        : " << report.hfov_deg << " / " << report.vfov_deg << " deg" << std::endl;
    std::cout << "Remediation        : " << report.remediation_action << std::endl;

    // 2. Track operator audit event in zero-allocation buffer
    EntityAuditTrackerCpp tracker;
    tracker.record(1700000000000ULL, 101, EntityAuditActionCpp::Rename, 0, "lead_op", "Coffee Mug");
    tracker.record(1700000005000ULL, 102, EntityAuditActionCpp::Merge, 101, "lead_op", "Duplicate match");

    std::cout << "Audit records logged: " << tracker.size() << std::endl;
    auto last_rec = tracker.at(1);
    std::cout << "Last Action: Entity " << last_rec.entity_id << " -> Target "
              << last_rec.target_or_new_entity_id << " (" << last_rec.notes << ")" << std::endl;

    // 3. Sample diagnostics in circular buffer
    DiagnosticSamplerCpp sampler;
    sampler.add_sample(1700000010000ULL, 12.5f, 180.0f, 2, 0);
    auto s = sampler.latest();
    std::cout << "Diagnostic Sample: CPU=" << s.cpu_load_pct << "% RSS=" << s.ram_rss_mb
              << "MB Queue=" << s.queue_depth << std::endl;

    std::cout << "=== C++20 Operator Quickstart Completed Successfully ===" << std::endl;
    return 0;
}
