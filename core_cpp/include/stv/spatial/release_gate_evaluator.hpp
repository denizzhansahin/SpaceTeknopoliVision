// core_cpp/include/stv/spatial/release_gate_evaluator.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <array>
#include <string_view>

namespace stv::spatial {

enum class SpatialReleaseGateIdCpp : uint8_t {
    GateBuild    = 0,
    GateApi      = 1,
    GateNumerics = 2,
    GateSlam     = 3,
    GateIdentity = 4,
    GateMemory   = 5,
    GateRealtime = 6,
    GateSafety   = 7,
    GateSecurity = 8,
    GateDocs     = 9,
    Count        = 10
};

enum class GateStatusCpp : uint8_t {
    Passed       = 0,
    Warning      = 1,
    Blocked      = 2,
    NotEvaluated = 3
};

enum class RolloutStageCpp : uint8_t {
    Experimental   = 0,
    BetaControlled = 1,
    StableRelease  = 2
};

struct GateEvaluationRecordCpp {
    SpatialReleaseGateIdCpp gate_id{SpatialReleaseGateIdCpp::GateBuild};
    GateStatusCpp status{GateStatusCpp::NotEvaluated};
    char gate_name[32]{'\0'};
    char evidence_ref[64]{'\0'};
    char failure_reason[128]{'\0'};
    uint64_t timestamp_ns{0};
};

class ReleaseGateEvaluatorCpp {
public:
    static constexpr size_t NUM_GATES = static_cast<size_t>(SpatialReleaseGateIdCpp::Count);

    ReleaseGateEvaluatorCpp() noexcept;

    void set_gate_result(
        SpatialReleaseGateIdCpp gate_id,
        GateStatusCpp status,
        std::string_view evidence_ref,
        std::string_view reason = "",
        uint64_t timestamp_ns = 0
    ) noexcept;

    [[nodiscard]] GateStatusCpp get_gate_status(SpatialReleaseGateIdCpp gate_id) const noexcept;
    [[nodiscard]] const GateEvaluationRecordCpp& get_record(SpatialReleaseGateIdCpp gate_id) const noexcept;

    [[nodiscard]] bool all_passed() const noexcept;
    [[nodiscard]] size_t passed_count() const noexcept;
    [[nodiscard]] size_t blocked_count() const noexcept;
    [[nodiscard]] size_t warning_count() const noexcept;

    [[nodiscard]] bool can_promote_to_stage(RolloutStageCpp target_stage) const noexcept;

    void reset() noexcept;

private:
    std::array<GateEvaluationRecordCpp, NUM_GATES> gates_{};
};

} // namespace stv::spatial
