// core_cpp/include/stv/training/ema_tracker.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>

#if defined(STV_USE_LIBTORCH) || (defined(__has_include) && __has_include(<torch/torch.h>))
#include <torch/torch.h>
#define STV_HAS_TORCH 1
#endif

namespace stv::training {

/**
 * @brief Computes hyperbolic warmup decay schedule:
 * beta_t = min(base_decay, (1 + t) / (10 + t))
 */
inline double compute_ema_warmup_decay(double base_decay, int64_t step) noexcept {
    const double t = static_cast<double>(step);
    return std::min(base_decay, (1.0 + t) / (10.0 + t));
}

/**
 * @brief Pure C++20 CPU single-buffer Exponential Moving Average update.
 */
inline void update_ema_buffer_cpu(
    float* __restrict shadow,
    const float* __restrict current,
    int64_t count,
    double decay
) noexcept {
    const float beta = static_cast<float>(decay);
    const float one_minus_beta = 1.0f - beta;

    for (int64_t i = 0; i < count; ++i) {
        shadow[i] = beta * shadow[i] + one_minus_beta * current[i];
    }
}

// ============================================================================
// LibTorch Implementation (EMATracker)
// ============================================================================
#if defined(STV_HAS_TORCH)

class EMATracker {
private:
    double base_decay_;
    int64_t num_updates_ = 0;
    std::unordered_map<std::string, torch::Tensor> shadow_params_;
    std::unordered_map<std::string, torch::Tensor> shadow_buffers_;

public:
    explicit EMATracker(const torch::nn::Module& model, double decay = 0.9998)
        : base_decay_(decay) {
        torch::NoGradGuard no_grad;
        for (const auto& p : model.named_parameters(/*recurse=*/true)) {
            shadow_params_[p.key()] = p.value().detach().clone().to(torch::kFloat32);
        }
        for (const auto& b : model.named_buffers(/*recurse=*/true)) {
            shadow_buffers_[b.key()] = b.value().detach().clone();
        }
    }

    void update(const torch::nn::Module& model) {
        torch::NoGradGuard no_grad;
        num_updates_++;

        const double decay_t = compute_ema_warmup_decay(base_decay_, num_updates_);
        const double one_minus_decay = 1.0 - decay_t;

        for (const auto& p : model.named_parameters(/*recurse=*/true)) {
            if (!p.value().requires_grad()) continue;
            auto it = shadow_params_.find(p.key());
            if (it != shadow_params_.end()) {
                it->second.mul_(decay_t).add_(p.value().detach().to(torch::kFloat32), one_minus_decay);
            }
        }

        for (const auto& b : model.named_buffers(/*recurse=*/true)) {
            auto it = shadow_buffers_.find(b.key());
            if (it != shadow_buffers_.end()) {
                it->second.copy_(b.value().detach());
            }
        }
    }

    void copy_to_model(torch::nn::Module& target_model) const {
        torch::NoGradGuard no_grad;
        for (auto& p : target_model.named_parameters(/*recurse=*/true)) {
            auto it = shadow_params_.find(p.key());
            if (it != shadow_params_.end()) {
                p.value().copy_(it->second.to(p.value().dtype()));
            }
        }
        for (auto& b : target_model.named_buffers(/*recurse=*/true)) {
            auto it = shadow_buffers_.find(b.key());
            if (it != shadow_buffers_.end()) {
                b.value().copy_(it->second);
            }
        }
    }

    const std::unordered_map<std::string, torch::Tensor>& shadow_state_dict() const noexcept {
        return shadow_params_;
    }

    int64_t num_updates() const noexcept { return num_updates_; }
    double base_decay() const noexcept { return base_decay_; }
};

#endif // STV_HAS_TORCH

} // namespace stv::training
