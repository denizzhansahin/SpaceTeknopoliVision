#pragma once

#include <cstdint>
#include <string_view>

namespace stv::vision {

/**
 * Standardized status code for high-level vision task execution.
 */
enum class TaskStatusCode : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    UnsupportedTask = 2,
    UnsupportedBackend = 3,
    InsufficientMemory = 4,
    NumericFailure = 5,
    Cancelled = 6,
    InternalError = 7
};

/**
 * Lightweight, zero-allocation status type for task invocations.
 */
struct TaskStatus {
    TaskStatusCode code{TaskStatusCode::Ok};
    const char* stable_error_id{"OK"};
    const char* message{""};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return code == TaskStatusCode::Ok;
    }

    static constexpr TaskStatus Ok() noexcept {
        return TaskStatus{TaskStatusCode::Ok, "OK", ""};
    }

    static constexpr TaskStatus InvalidArgument(const char* msg = "Invalid argument") noexcept {
        return TaskStatus{TaskStatusCode::InvalidArgument, "INVALID_ARGUMENT", msg};
    }

    static constexpr TaskStatus UnsupportedTask(const char* msg = "Unsupported task") noexcept {
        return TaskStatus{TaskStatusCode::UnsupportedTask, "UNSUPPORTED_TASK", msg};
    }

    static constexpr TaskStatus UnsupportedBackend(const char* msg = "Unsupported backend") noexcept {
        return TaskStatus{TaskStatusCode::UnsupportedBackend, "UNSUPPORTED_BACKEND", msg};
    }

    static constexpr TaskStatus OutOfMemory(const char* msg = "Insufficient scratch memory") noexcept {
        return TaskStatus{TaskStatusCode::InsufficientMemory, "OUT_OF_MEMORY", msg};
    }

    static constexpr TaskStatus InternalError(const char* msg = "Internal error") noexcept {
        return TaskStatus{TaskStatusCode::InternalError, "INTERNAL_ERROR", msg};
    }
};

} // namespace stv::vision
