// core_cpp/include/stv/spatial/operator_bridge.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <array>
#include <string_view>

namespace stv::spatial {

enum class CalibrationSanityCpp : uint8_t {
    Valid                       = 0,
    WarningLowRes               = 1,
    WarningDistortionUnchecked  = 2,
    InvalidIntrinsics           = 3,
    MissingCalibration          = 4
};

struct IntrinsicsInputCpp {
    uint32_t width{640};
    uint32_t height{480};
    double fx{525.0};
    double fy{525.0};
    double cx{320.0};
    double cy{240.0};
    double k1{0.0};
    double k2{0.0};
    double p1{0.0};
    double p2{0.0};
    double min_depth_m{0.2};
    double max_depth_m{10.0};
};

struct CalibrationReportCpp {
    CalibrationSanityCpp status{CalibrationSanityCpp::Valid};
    float hfov_deg{0.0f};
    float vfov_deg{0.0f};
    char remediation_action[256]{'\0'};

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return status == CalibrationSanityCpp::Valid ||
               status == CalibrationSanityCpp::WarningLowRes ||
               status == CalibrationSanityCpp::WarningDistortionUnchecked;
    }
};

class CalibrationValidatorCpp {
public:
    [[nodiscard]] static CalibrationReportCpp validate(const IntrinsicsInputCpp& in) noexcept;
};

enum class EntityAuditActionCpp : uint8_t {
    Rename  = 0,
    Merge   = 1,
    Split   = 2,
    Confirm = 3
};

struct EntityAuditRecordCpp {
    uint64_t timestamp_ns{0};
    uint64_t entity_id{0};
    uint64_t target_or_new_entity_id{0};
    EntityAuditActionCpp action{EntityAuditActionCpp::Rename};
    char operator_name[32]{'\0'};
    char notes[64]{'\0'};
};

class EntityAuditTrackerCpp {
public:
    static constexpr size_t MAX_AUDIT_RECORDS = 128;

    EntityAuditTrackerCpp() noexcept : count_(0), head_(0) {}

    bool record(
        uint64_t timestamp_ns,
        uint64_t entity_id,
        EntityAuditActionCpp action,
        uint64_t target_id,
        std::string_view op_name,
        std::string_view notes
    ) noexcept;

    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] const EntityAuditRecordCpp& at(size_t index) const noexcept;
    void clear() noexcept { count_ = 0; head_ = 0; }

private:
    std::array<EntityAuditRecordCpp, MAX_AUDIT_RECORDS> records_{};
    size_t count_{0};
    size_t head_{0};
};

struct DiagnosticSampleCpp {
    uint64_t timestamp_ns{0};
    float cpu_load_pct{0.0f};
    float ram_rss_mb{0.0f};
    uint32_t queue_depth{0};
    uint32_t dropped_frames{0};
};

class DiagnosticSamplerCpp {
public:
    static constexpr size_t SAMPLE_CAPACITY = 64;

    DiagnosticSamplerCpp() noexcept : count_(0), head_(0) {}

    void add_sample(
        uint64_t timestamp_ns,
        float cpu_load_pct,
        float ram_rss_mb,
        uint32_t queue_depth,
        uint32_t dropped_frames
    ) noexcept;

    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] const DiagnosticSampleCpp& at(size_t index) const noexcept;
    [[nodiscard]] DiagnosticSampleCpp latest() const noexcept;
    void clear() noexcept { count_ = 0; head_ = 0; }

private:
    std::array<DiagnosticSampleCpp, SAMPLE_CAPACITY> samples_{};
    size_t count_{0};
    size_t head_{0};
};

} // namespace stv::spatial
