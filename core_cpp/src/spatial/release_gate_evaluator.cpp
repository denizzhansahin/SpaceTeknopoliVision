// core_cpp/src/spatial/release_gate_evaluator.cpp
#include "stv/spatial/release_gate_evaluator.hpp"

namespace stv::spatial {

namespace {
void safe_string_copy(char* dest, std::string_view src, size_t dest_size) noexcept {
    if (dest_size == 0) return;
    size_t copy_len = (src.size() < dest_size - 1) ? src.size() : dest_size - 1;
    std::memcpy(dest, src.data(), copy_len);
    dest[copy_len] = '\0';
}

constexpr std::string_view GATE_NAMES[] = {
    "GATE_BUILD",
    "GATE_API",
    "GATE_NUMERICS",
    "GATE_SLAM",
    "GATE_IDENTITY",
    "GATE_MEMORY",
    "GATE_REALTIME",
    "GATE_SAFETY",
    "GATE_SECURITY",
    "GATE_DOCS",
};
} // namespace

ReleaseGateEvaluatorCpp::ReleaseGateEvaluatorCpp() noexcept {
    reset();
}

void ReleaseGateEvaluatorCpp::reset() noexcept {
    for (size_t i = 0; i < NUM_GATES; ++i) {
        gates_[i].gate_id = static_cast<SpatialReleaseGateIdCpp>(i);
        gates_[i].status = GateStatusCpp::NotEvaluated;
        safe_string_copy(gates_[i].gate_name, GATE_NAMES[i], sizeof(gates_[i].gate_name));
        gates_[i].evidence_ref[0] = '\0';
        gates_[i].failure_reason[0] = '\0';
        gates_[i].timestamp_ns = 0;
    }
}

void ReleaseGateEvaluatorCpp::set_gate_result(
    SpatialReleaseGateIdCpp gate_id,
    GateStatusCpp status,
    std::string_view evidence_ref,
    std::string_view reason,
    uint64_t timestamp_ns
) noexcept {
    size_t idx = static_cast<size_t>(gate_id);
    if (idx >= NUM_GATES) return;

    gates_[idx].status = status;
    safe_string_copy(gates_[idx].evidence_ref, evidence_ref, sizeof(gates_[idx].evidence_ref));
    safe_string_copy(gates_[idx].failure_reason, reason, sizeof(gates_[idx].failure_reason));
    gates_[idx].timestamp_ns = timestamp_ns;
}

GateStatusCpp ReleaseGateEvaluatorCpp::get_gate_status(SpatialReleaseGateIdCpp gate_id) const noexcept {
    size_t idx = static_cast<size_t>(gate_id);
    if (idx >= NUM_GATES) return GateStatusCpp::NotEvaluated;
    return gates_[idx].status;
}

const GateEvaluationRecordCpp& ReleaseGateEvaluatorCpp::get_record(SpatialReleaseGateIdCpp gate_id) const noexcept {
    size_t idx = static_cast<size_t>(gate_id);
    if (idx >= NUM_GATES) return gates_[0];
    return gates_[idx];
}

bool ReleaseGateEvaluatorCpp::all_passed() const noexcept {
    for (const auto& g : gates_) {
        if (g.status != GateStatusCpp::Passed && g.status != GateStatusCpp::Warning) {
            return false;
        }
    }
    return true;
}

size_t ReleaseGateEvaluatorCpp::passed_count() const noexcept {
    size_t c = 0;
    for (const auto& g : gates_) {
        if (g.status == GateStatusCpp::Passed) ++c;
    }
    return c;
}

size_t ReleaseGateEvaluatorCpp::blocked_count() const noexcept {
    size_t c = 0;
    for (const auto& g : gates_) {
        if (g.status == GateStatusCpp::Blocked) ++c;
    }
    return c;
}

size_t ReleaseGateEvaluatorCpp::warning_count() const noexcept {
    size_t c = 0;
    for (const auto& g : gates_) {
        if (g.status == GateStatusCpp::Warning) ++c;
    }
    return c;
}

bool ReleaseGateEvaluatorCpp::can_promote_to_stage(RolloutStageCpp target_stage) const noexcept {
    if (target_stage == RolloutStageCpp::Experimental) {
        return gates_[static_cast<size_t>(SpatialReleaseGateIdCpp::GateBuild)].status != GateStatusCpp::Blocked;
    }

    // For BetaControlled: GateBuild, GateApi, GateNumerics, GateMemory, GateSecurity must be Passed/Warning
    if (target_stage == RolloutStageCpp::BetaControlled) {
        if (blocked_count() > 0) return false;
        SpatialReleaseGateIdCpp beta_reqs[] = {
            SpatialReleaseGateIdCpp::GateBuild,
            SpatialReleaseGateIdCpp::GateApi,
            SpatialReleaseGateIdCpp::GateNumerics,
            SpatialReleaseGateIdCpp::GateMemory,
            SpatialReleaseGateIdCpp::GateSecurity,
        };
        for (auto req : beta_reqs) {
            auto st = get_gate_status(req);
            if (st != GateStatusCpp::Passed && st != GateStatusCpp::Warning) {
                return false;
            }
        }
        return true;
    }

    // For StableRelease: All 10 gates evaluated; zero blocked, safety and realtime strictly Passed
    if (target_stage == RolloutStageCpp::StableRelease) {
        for (const auto& g : gates_) {
            if (g.status == GateStatusCpp::Blocked || g.status == GateStatusCpp::NotEvaluated) {
                return false;
            }
        }
        if (get_gate_status(SpatialReleaseGateIdCpp::GateSafety) != GateStatusCpp::Passed) {
            return false;
        }
        if (get_gate_status(SpatialReleaseGateIdCpp::GateRealtime) != GateStatusCpp::Passed) {
            return false;
        }
        if (get_gate_status(SpatialReleaseGateIdCpp::GateBuild) != GateStatusCpp::Passed) {
            return false;
        }
        return true;
    }

    return false;
}

} // namespace stv::spatial
