// core_cpp/src/spatial/operator_bridge.cpp
#include "stv/spatial/operator_bridge.hpp"

namespace stv::spatial {

namespace {
constexpr double PI_VAL = 3.14159265358979323846;

void safe_string_copy(char* dest, std::string_view src, size_t dest_size) noexcept {
    if (dest_size == 0) return;
    size_t copy_len = (src.size() < dest_size - 1) ? src.size() : dest_size - 1;
    std::memcpy(dest, src.data(), copy_len);
    dest[copy_len] = '\0';
}
} // namespace

CalibrationReportCpp CalibrationValidatorCpp::validate(const IntrinsicsInputCpp& in) noexcept {
    CalibrationReportCpp report{};

    // Check 1: Image dimensions
    if (in.width == 0 || in.height == 0) {
        report.status = CalibrationSanityCpp::InvalidIntrinsics;
        safe_string_copy(report.remediation_action, "Set valid positive image resolution: W>0, H>0", sizeof(report.remediation_action));
        return report;
    }

    // Check 2: Intrinsics validity
    if (in.fx <= 0.0 || in.fy <= 0.0 || in.cx <= 0.0 || in.cy <= 0.0 ||
        in.cx >= static_cast<double>(in.width) || in.cy >= static_cast<double>(in.height) ||
        std::isnan(in.fx) || std::isnan(in.fy) || std::isnan(in.cx) || std::isnan(in.cy)) {
        report.status = CalibrationSanityCpp::InvalidIntrinsics;
        safe_string_copy(report.remediation_action, "Recalibrate camera intrinsics (fx, fy, cx, cy out of range): stv calibrate pinhole", sizeof(report.remediation_action));
        return report;
    }

    // Check 3: Depth bounds
    if (in.min_depth_m <= 0.0 || in.max_depth_m <= in.min_depth_m || in.max_depth_m > 100.0 ||
        std::isnan(in.min_depth_m) || std::isnan(in.max_depth_m)) {
        report.status = CalibrationSanityCpp::InvalidIntrinsics;
        safe_string_copy(report.remediation_action, "Adjust metric depth range bounds: 0.05m <= z_min < z_max <= 100m", sizeof(report.remediation_action));
        return report;
    }

    // Compute HFOV and VFOV in degrees
    double hfov = 2.0 * std::atan(static_cast<double>(in.width) / (2.0 * in.fx)) * (180.0 / PI_VAL);
    double vfov = 2.0 * std::atan(static_cast<double>(in.height) / (2.0 * in.fy)) * (180.0 / PI_VAL);
    report.hfov_deg = static_cast<float>(hfov);
    report.vfov_deg = static_cast<float>(vfov);

    // Check 4: Warnings vs Valid
    if (in.width < 320 || in.height < 240) {
        report.status = CalibrationSanityCpp::WarningLowRes;
        safe_string_copy(report.remediation_action, "Low resolution (<320x240) may degrade tracking features.", sizeof(report.remediation_action));
    } else if (in.k1 == 0.0 && in.k2 == 0.0 && in.p1 == 0.0 && in.p2 == 0.0) {
        report.status = CalibrationSanityCpp::WarningDistortionUnchecked;
        safe_string_copy(report.remediation_action, "Distortion coefficients are zero. Verify with checkerboard target.", sizeof(report.remediation_action));
    } else {
        report.status = CalibrationSanityCpp::Valid;
        safe_string_copy(report.remediation_action, "Calibration nominal. Ready for spatial odometry.", sizeof(report.remediation_action));
    }

    return report;
}

bool EntityAuditTrackerCpp::record(
    uint64_t timestamp_ns,
    uint64_t entity_id,
    EntityAuditActionCpp action,
    uint64_t target_id,
    std::string_view op_name,
    std::string_view notes
) noexcept {
    size_t idx = 0;
    if (count_ < MAX_AUDIT_RECORDS) {
        idx = count_++;
    } else {
        idx = head_;
        head_ = (head_ + 1) % MAX_AUDIT_RECORDS;
    }

    auto& rec = records_[idx];
    rec.timestamp_ns = timestamp_ns;
    rec.entity_id = entity_id;
    rec.target_or_new_entity_id = target_id;
    rec.action = action;
    safe_string_copy(rec.operator_name, op_name, sizeof(rec.operator_name));
    safe_string_copy(rec.notes, notes, sizeof(rec.notes));
    return true;
}

const EntityAuditRecordCpp& EntityAuditTrackerCpp::at(size_t index) const noexcept {
    if (count_ < MAX_AUDIT_RECORDS) {
        return records_[index < count_ ? index : 0];
    }
    size_t actual_idx = (head_ + index) % MAX_AUDIT_RECORDS;
    return records_[actual_idx];
}

void DiagnosticSamplerCpp::add_sample(
    uint64_t timestamp_ns,
    float cpu_load_pct,
    float ram_rss_mb,
    uint32_t queue_depth,
    uint32_t dropped_frames
) noexcept {
    size_t idx = 0;
    if (count_ < SAMPLE_CAPACITY) {
        idx = count_++;
    } else {
        idx = head_;
        head_ = (head_ + 1) % SAMPLE_CAPACITY;
    }

    auto& s = samples_[idx];
    s.timestamp_ns = timestamp_ns;
    s.cpu_load_pct = cpu_load_pct;
    s.ram_rss_mb = ram_rss_mb;
    s.queue_depth = queue_depth;
    s.dropped_frames = dropped_frames;
}

const DiagnosticSampleCpp& DiagnosticSamplerCpp::at(size_t index) const noexcept {
    if (count_ < SAMPLE_CAPACITY) {
        return samples_[index < count_ ? index : 0];
    }
    size_t actual_idx = (head_ + index) % SAMPLE_CAPACITY;
    return samples_[actual_idx];
}

DiagnosticSampleCpp DiagnosticSamplerCpp::latest() const noexcept {
    if (count_ == 0) return DiagnosticSampleCpp{};
    if (count_ < SAMPLE_CAPACITY) {
        return samples_[count_ - 1];
    }
    size_t last_idx = (head_ + SAMPLE_CAPACITY - 1) % SAMPLE_CAPACITY;
    return samples_[last_idx];
}

} // namespace stv::spatial
