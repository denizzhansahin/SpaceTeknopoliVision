#pragma once

#include <cstdint>
#include <string_view>

namespace stv::vision::graph {

enum class StateKind : uint8_t {
    Stateless = 0,
    PerStream,
    PerSequence,
    PerModel
};

enum class GradientPolicy : uint8_t {
    None = 0,
    NativeAutograd,
    CustomBackward,
    Surrogate,
    StraightThrough
};

enum class Determinism : uint8_t {
    Deterministic = 0,
    Seeded,
    BackendDependent
};

[[nodiscard]] constexpr std::string_view state_kind_name(StateKind sk) noexcept {
    switch (sk) {
        case StateKind::Stateless:   return "Stateless";
        case StateKind::PerStream:   return "PerStream";
        case StateKind::PerSequence: return "PerSequence";
        case StateKind::PerModel:    return "PerModel";
        default:                     return "Unknown";
    }
}

[[nodiscard]] constexpr std::string_view gradient_policy_name(GradientPolicy gp) noexcept {
    switch (gp) {
        case GradientPolicy::None:            return "None";
        case GradientPolicy::NativeAutograd:  return "NativeAutograd";
        case GradientPolicy::CustomBackward:  return "CustomBackward";
        case GradientPolicy::Surrogate:       return "Surrogate";
        case GradientPolicy::StraightThrough: return "StraightThrough";
        default:                              return "Unknown";
    }
}


[[nodiscard]] constexpr std::string_view determinism_name(Determinism det) noexcept {
    switch (det) {
        case Determinism::Deterministic:    return "Deterministic";
        case Determinism::Seeded:           return "Seeded";
        case Determinism::BackendDependent: return "BackendDependent";
        default:                            return "Unknown";
    }
}

/**
 * OperatorDescriptor describes the stable API, statefulness, differentiability,
 * and memory requirements of a vision kernel.
 */
struct OperatorDescriptor {
    const char* stable_id{nullptr};
    uint32_t api_version{1};
    StateKind state_kind{StateKind::Stateless};
    GradientPolicy gradient_policy{GradientPolicy::None};
    Determinism determinism{Determinism::Deterministic};
    bool supports_strides{true};
    bool mutates_input{false};
    bool supports_empty_input{false};
    bool supports_batch{false};
    bool needs_scratch{false};
    uint64_t estimated_fixed_scratch_bytes{0};
    const char* fallback_operator_id{nullptr};
    const char* license{"Apache-2.0"};
    const char* provenance{"SpaceTeknopoliVision Native Core"};
    const char* description{nullptr};
    const char* category{"General"};

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return stable_id != nullptr && stable_id[0] != '\0' && api_version > 0;
    }
};

} // namespace stv::vision::graph
