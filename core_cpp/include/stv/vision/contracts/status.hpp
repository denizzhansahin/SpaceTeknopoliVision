#pragma once

#include <cstdint>
#include <string_view>
#include "stv/core/status.hpp"

namespace stv::vision {

/**
 * Standardized status codes for vision contracts, operations, and pipelines.
 */
enum class StatusCode : uint8_t {
    Ok = 0,
    InvalidArgument,
    UnsupportedFormat,
    UnsupportedDevice,
    InsufficientScratch,
    NumericFailure,
    OutOfMemory,
    Cancelled,
    InternalError,
    FrameMismatch,
    ScaleAmbiguous,
    PoseLost,
    PoseDegraded,
    CalibrationInvalid,
    DepthInvalid,
    AmbiguousIdentity,
    StaleData,
    // Phase 1 Commercial Release Status Codes (Master Plan 2026 §1.3)
    ModelNotFound,
    DeviceUnavailable,
    ResourceBudgetExceeded,
    CalibrationRequired,
    LowConfidence,
    Timeout,
    IoError
};

inline std::ostream& operator<<(std::ostream& os, const StatusCode& code) {
    switch (code) {
        case StatusCode::Ok: return os << "Ok";
        case StatusCode::InvalidArgument: return os << "InvalidArgument";
        case StatusCode::UnsupportedFormat: return os << "UnsupportedFormat";
        case StatusCode::UnsupportedDevice: return os << "UnsupportedDevice";
        case StatusCode::InsufficientScratch: return os << "InsufficientScratch";
        case StatusCode::NumericFailure: return os << "NumericFailure";
        case StatusCode::OutOfMemory: return os << "OutOfMemory";
        case StatusCode::Cancelled: return os << "Cancelled";
        case StatusCode::InternalError: return os << "InternalError";
        case StatusCode::FrameMismatch: return os << "FrameMismatch";
        case StatusCode::ScaleAmbiguous: return os << "ScaleAmbiguous";
        case StatusCode::PoseLost: return os << "PoseLost";
        case StatusCode::PoseDegraded: return os << "PoseDegraded";
        case StatusCode::CalibrationInvalid: return os << "CalibrationInvalid";
        case StatusCode::DepthInvalid: return os << "DepthInvalid";
        case StatusCode::AmbiguousIdentity: return os << "AmbiguousIdentity";
        case StatusCode::StaleData: return os << "StaleData";
        case StatusCode::ModelNotFound: return os << "ModelNotFound";
        case StatusCode::DeviceUnavailable: return os << "DeviceUnavailable";
        case StatusCode::ResourceBudgetExceeded: return os << "ResourceBudgetExceeded";
        case StatusCode::CalibrationRequired: return os << "CalibrationRequired";
        case StatusCode::LowConfidence: return os << "LowConfidence";
        case StatusCode::Timeout: return os << "Timeout";
        case StatusCode::IoError: return os << "IoError";
        default: return os << "Unknown";
    }
}

/**
 * Lightweight, zero-allocation status representation.
 */
struct Status {
    StatusCode code{StatusCode::Ok};
    const char* message{nullptr};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return code == StatusCode::Ok;
    }

    [[nodiscard]] constexpr const char* message_str() const noexcept {
        return message != nullptr ? message : (code == StatusCode::Ok ? "OK" : "Error");
    }

    static constexpr Status Ok() noexcept {
        return Status{StatusCode::Ok, nullptr};
    }

    static constexpr Status InvalidArgument(const char* msg = "Invalid argument") noexcept {
        return Status{StatusCode::InvalidArgument, msg};
    }

    static constexpr Status UnsupportedFormat(const char* msg = "Unsupported format") noexcept {
        return Status{StatusCode::UnsupportedFormat, msg};
    }

    static constexpr Status UnsupportedDevice(const char* msg = "Unsupported device") noexcept {
        return Status{StatusCode::UnsupportedDevice, msg};
    }

    static constexpr Status InsufficientScratch(const char* msg = "Insufficient scratch memory") noexcept {
        return Status{StatusCode::InsufficientScratch, msg};
    }

    static constexpr Status NumericFailure(const char* msg = "Numeric failure or singularity") noexcept {
        return Status{StatusCode::NumericFailure, msg};
    }

    static constexpr Status OutOfMemory(const char* msg = "Out of memory") noexcept {
        return Status{StatusCode::OutOfMemory, msg};
    }

    static constexpr Status Cancelled(const char* msg = "Operation cancelled") noexcept {
        return Status{StatusCode::Cancelled, msg};
    }

    static constexpr Status InternalError(const char* msg = "Internal error") noexcept {
        return Status{StatusCode::InternalError, msg};
    }

    static constexpr Status FrameMismatch(const char* msg = "Coordinate frame mismatch") noexcept {
        return Status{StatusCode::FrameMismatch, msg};
    }

    static constexpr Status ScaleAmbiguous(const char* msg = "Metric scale is ambiguous") noexcept {
        return Status{StatusCode::ScaleAmbiguous, msg};
    }

    static constexpr Status PoseLost(const char* msg = "Camera pose tracking lost") noexcept {
        return Status{StatusCode::PoseLost, msg};
    }

    static constexpr Status PoseDegraded(const char* msg = "Camera pose tracking degraded") noexcept {
        return Status{StatusCode::PoseDegraded, msg};
    }

    static constexpr Status CalibrationInvalid(const char* msg = "Camera calibration invalid or mismatched") noexcept {
        return Status{StatusCode::CalibrationInvalid, msg};
    }

    static constexpr Status DepthInvalid(const char* msg = "Depth sample invalid or out of range") noexcept {
        return Status{StatusCode::DepthInvalid, msg};
    }

    static constexpr Status AmbiguousIdentity(const char* msg = "Entity identity is ambiguous") noexcept {
        return Status{StatusCode::AmbiguousIdentity, msg};
    }

    static constexpr Status StaleData(const char* msg = "Spatial observation or pose is stale") noexcept {
        return Status{StatusCode::StaleData, msg};
    }

    // Interoperability with stv::core::STVStatus
    [[nodiscard]] stv::core::STVStatus to_core_status() const {
        if (ok()) {
            return stv::core::STVStatus::Ok();
        }
        std::string_view msg = message_str();
        switch (code) {
            case StatusCode::InvalidArgument:
            case StatusCode::FrameMismatch:
            case StatusCode::CalibrationInvalid:
            case StatusCode::DepthInvalid:
                return stv::core::STVStatus::InvalidArgument(msg);
            case StatusCode::UnsupportedFormat:
                return stv::core::STVStatus::UnsupportedFormat(msg);
            case StatusCode::OutOfMemory:
            case StatusCode::InsufficientScratch:
                return stv::core::STVStatus::OutOfMemory(msg);
            case StatusCode::UnsupportedDevice:
                return stv::core::STVStatus::Unsupported(msg);
            case StatusCode::NumericFailure:
            case StatusCode::ScaleAmbiguous:
            case StatusCode::PoseLost:
            case StatusCode::PoseDegraded:
            case StatusCode::AmbiguousIdentity:
            case StatusCode::StaleData:
                return stv::core::STVStatus::NumericFailure(msg);
            case StatusCode::Cancelled:
                return stv::core::STVStatus::Cancelled(msg);
            default:
                return stv::core::STVStatus::RuntimeError(msg);
        }
    }

    static Status from_core_status(const stv::core::STVStatus& s) {
        if (s.is_ok()) {
            return Status::Ok();
        }
        switch (s.code()) {
            case stv::core::StatusCode::kInvalidArgument:
                return Status::InvalidArgument("Core invalid argument");
            case stv::core::StatusCode::kUnsupportedFormat:
                return Status::UnsupportedFormat("Core unsupported format");
            case stv::core::StatusCode::kOutOfMemory:
                return Status::OutOfMemory("Core out of memory");
            case stv::core::StatusCode::kUnsupportedOperation:
                return Status::UnsupportedDevice("Core unsupported operation");
            case stv::core::StatusCode::kNumericFailure:
                return Status::NumericFailure("Core numeric failure");
            case stv::core::StatusCode::kCancelled:
                return Status::Cancelled("Core cancelled");
            default:
                return Status::InternalError("Core internal error");
        }
    }
};

} // namespace stv::vision
