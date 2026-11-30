// core_cpp/include/stv/core/status.hpp
#pragma once

#include <ostream>
#include <string>
#include <string_view>
#include <utility>

namespace stv::core {

enum class StatusCode {
    kSuccess = 0,
    kInvalidArgument,
    kOutOfMemory,
    kShapeMismatch,
    kIndexOutOfBounds,
    kUnsupportedOperation,
    kIoError,
    kInternalError,
    kCancelled,
    kNumericFailure,
    kUnsupportedFormat
};

inline std::ostream& operator<<(std::ostream& os, const StatusCode& code) {
    switch (code) {
        case StatusCode::kSuccess: return os << "kSuccess";
        case StatusCode::kInvalidArgument: return os << "kInvalidArgument";
        case StatusCode::kOutOfMemory: return os << "kOutOfMemory";
        case StatusCode::kShapeMismatch: return os << "kShapeMismatch";
        case StatusCode::kIndexOutOfBounds: return os << "kIndexOutOfBounds";
        case StatusCode::kUnsupportedOperation: return os << "kUnsupportedOperation";
        case StatusCode::kIoError: return os << "kIoError";
        case StatusCode::kInternalError: return os << "kInternalError";
        case StatusCode::kCancelled: return os << "kCancelled";
        case StatusCode::kNumericFailure: return os << "kNumericFailure";
        case StatusCode::kUnsupportedFormat: return os << "kUnsupportedFormat";
        default: return os << "kUnknown";
    }
}

class STVStatus {
public:
    STVStatus() noexcept : code_(StatusCode::kSuccess) {}
    
    STVStatus(StatusCode code, std::string_view message) 
        : code_(code), message_(message) {}

    static STVStatus Ok() noexcept {
        return STVStatus();
    }

    static STVStatus OK() noexcept {
        return STVStatus();
    }

    static STVStatus RuntimeError(std::string_view msg) {
        return STVStatus(StatusCode::kInternalError, msg);
    }

    static STVStatus InvalidArgument(std::string_view msg) {
        return STVStatus(StatusCode::kInvalidArgument, msg);
    }

    static STVStatus OutOfMemory(std::string_view msg) {
        return STVStatus(StatusCode::kOutOfMemory, msg);
    }

    static STVStatus ShapeMismatch(std::string_view msg) {
        return STVStatus(StatusCode::kShapeMismatch, msg);
    }

    static STVStatus IndexOutOfBounds(std::string_view msg) {
        return STVStatus(StatusCode::kIndexOutOfBounds, msg);
    }

    static STVStatus Unsupported(std::string_view msg) {
        return STVStatus(StatusCode::kUnsupportedOperation, msg);
    }

    static STVStatus IoError(std::string_view msg) {
        return STVStatus(StatusCode::kIoError, msg);
    }

    static STVStatus Internal(std::string_view msg) {
        return STVStatus(StatusCode::kInternalError, msg);
    }

    static STVStatus Cancelled(std::string_view msg) {
        return STVStatus(StatusCode::kCancelled, msg);
    }

    static STVStatus NumericFailure(std::string_view msg) {
        return STVStatus(StatusCode::kNumericFailure, msg);
    }

    static STVStatus UnsupportedFormat(std::string_view msg) {
        return STVStatus(StatusCode::kUnsupportedFormat, msg);
    }

    bool ok() const noexcept {
        return code_ == StatusCode::kSuccess;
    }

    bool is_ok() const noexcept {
        return ok();
    }

    explicit operator bool() const noexcept {
        return ok();
    }

    StatusCode code() const noexcept {
        return code_;
    }

    const std::string& message() const noexcept {
        return message_;
    }

    std::string to_string() const {
        if (ok()) return "OK";
        std::string s;
        switch (code_) {
            case StatusCode::kInvalidArgument: s = "INVALID_ARGUMENT: "; break;
            case StatusCode::kOutOfMemory: s = "OUT_OF_MEMORY: "; break;
            case StatusCode::kShapeMismatch: s = "SHAPE_MISMATCH: "; break;
            case StatusCode::kIndexOutOfBounds: s = "INDEX_OUT_OF_BOUNDS: "; break;
            case StatusCode::kUnsupportedOperation: s = "UNSUPPORTED: "; break;
            case StatusCode::kIoError: s = "IO_ERROR: "; break;
            case StatusCode::kInternalError: s = "INTERNAL_ERROR: "; break;
            case StatusCode::kCancelled: s = "CANCELLED: "; break;
            case StatusCode::kNumericFailure: s = "NUMERIC_FAILURE: "; break;
            case StatusCode::kUnsupportedFormat: s = "UNSUPPORTED_FORMAT: "; break;
            default: s = "UNKNOWN: "; break;
        }
        return s + message_;
    }

private:
    StatusCode code_;
    std::string message_;
};

template <typename T>
class STVResult {
public:
    STVResult(const T& val) : value_(val), status_(STVStatus::Ok()) {}
    STVResult(T&& val) : value_(std::move(val)), status_(STVStatus::Ok()) {}
    STVResult(const STVStatus& status) : status_(status) {}
    STVResult(STVStatus&& status) : status_(std::move(status)) {}

    bool ok() const noexcept { return status_.ok(); }
    bool has_value() const noexcept { return status_.ok(); }
    explicit operator bool() const noexcept { return status_.ok(); }

    const STVStatus& status() const noexcept { return status_; }
    const STVStatus& error() const noexcept { return status_; }

    T& value() & { return value_; }
    const T& value() const & { return value_; }
    T&& value() && { return std::move(value_); }

    T* operator->() noexcept { return &value_; }
    const T* operator->() const noexcept { return &value_; }
    T& operator*() & noexcept { return value_; }
    const T& operator*() const & noexcept { return value_; }
    T&& operator*() && noexcept { return std::move(value_); }

    T value_or(T default_val) const {
        if (ok()) return value_;
        return default_val;
    }

private:
    T value_{};
    STVStatus status_;
};

using Status = STVStatus;

} // namespace stv::core
