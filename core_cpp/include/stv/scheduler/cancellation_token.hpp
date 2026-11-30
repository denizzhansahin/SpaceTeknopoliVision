#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <string_view>
#include "stv/core/status.hpp"

namespace stv::scheduler {

class CancellationTokenSource;

class CancellationToken {
public:
    CancellationToken() : state_(nullptr) {}

    [[nodiscard]] bool is_cancelled() const noexcept {
        if (!state_) return false;
        return state_->cancelled.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::string cancellation_reason() const {
        if (!state_) return "";
        return state_->reason;
    }

    stv::core::Status check_cancelled() const {
        if (is_cancelled()) {
            std::string reason = cancellation_reason();
            if (reason.empty()) {
                reason = "Operation cancelled by token";
            }
            return stv::core::STVStatus::Cancelled(reason);
        }
        return stv::core::STVStatus::Ok();
    }

private:
    friend class CancellationTokenSource;

    struct State {
        std::atomic<bool> cancelled{false};
        std::string reason;
    };

    explicit CancellationToken(std::shared_ptr<State> state)
        : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
};

class CancellationTokenSource {
public:
    CancellationTokenSource()
        : state_(std::make_shared<CancellationToken::State>()) {}

    [[nodiscard]] CancellationToken token() const {
        return CancellationToken(state_);
    }

    void cancel(std::string_view reason = "") {
        if (!state_) return;
        state_->reason = std::string(reason);
        state_->cancelled.store(true, std::memory_order_release);
    }

    void reset() {
        if (!state_) {
            state_ = std::make_shared<CancellationToken::State>();
        } else {
            state_->reason.clear();
            state_->cancelled.store(false, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] bool is_cancelled() const noexcept {
        if (!state_) return false;
        return state_->cancelled.load(std::memory_order_acquire);
    }

private:
    std::shared_ptr<CancellationToken::State> state_;
};

} // namespace stv::scheduler
