// core_cpp/include/stv/training/trainer_loop.hpp
#pragma once

#include <cmath>
#include <vector>
#include <string>
#include <memory>
#include <iostream>
#include <algorithm>

#include "stv/training/hungarian_matcher.hpp"
#include "stv/training/losses.hpp"
#include "stv/training/weight_surgery.hpp"
#include "stv/training/lora_injector.hpp"
#include "stv/training/ema_tracker.hpp"

namespace stv::training {

struct TrainerConfig {
    int64_t epochs              = 100;
    int64_t warmup_epochs       = 3;
    double base_lr              = 2e-4;
    double min_lr               = 1e-6;
    double weight_decay         = 1e-4;
    double layer_decay_xi       = 0.75;
    double max_grad_norm        = 1.0;
    double ema_decay            = 0.9998;
    bool use_amp_fp16           = true;
    bool enable_segmentation    = true;
    int64_t num_obj_classes     = 2;
    int64_t num_segm_classes    = 2;
};

/**
 * @brief Computes linear warmup + cosine annealing learning rate schedule:
 * 
 * eta(t) = min_lr + (base_lr - min_lr) * (t / warmup_steps)                       if t < warmup_steps
 *        = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * (t - w) / (T - w)))  if t >= warmup_steps
 */
inline double compute_cosine_warmup_lr(
    int64_t current_step,
    int64_t warmup_steps,
    int64_t total_steps,
    double base_lr,
    double min_lr
) noexcept {
    if (current_step < warmup_steps && warmup_steps > 0) {
        const double alpha = static_cast<double>(current_step) / static_cast<double>(warmup_steps);
        return min_lr + (base_lr - min_lr) * alpha;
    }
    const int64_t decay_steps = std::max<int64_t>(1, total_steps - warmup_steps);
    const double progress = std::clamp(
        static_cast<double>(current_step - warmup_steps) / static_cast<double>(decay_steps),
        0.0, 1.0
    );
    constexpr double PI = 3.14159265358979323846;
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + std::cos(PI * progress));
}

#if defined(STV_HAS_TORCH)

class DynamicGradScaler {
private:
    double scale_          = 65536.0; // 2^16
    double growth_factor_  = 2.0;
    double backoff_factor_ = 0.5;
    int64_t growth_interval_ = 2000;
    int64_t growth_tracker_  = 0;
    bool enabled_          = true;

public:
    explicit DynamicGradScaler(bool enabled = true) : enabled_(enabled) {}

    torch::Tensor scale(const torch::Tensor& loss) const {
        return enabled_ ? (loss * scale_) : loss;
    }

    bool unscale_and_clip_gradients(torch::nn::Module& model, double max_norm) {
        torch::NoGradGuard no_grad;
        const double inv_scale = enabled_ ? (1.0 / scale_) : 1.0;
        double total_norm_sq = 0.0;

        for (auto& p : model.parameters(/*recurse=*/true)) {
            if (!p.grad().defined()) continue;
            if (enabled_) {
                p.mutable_grad().mul_(inv_scale);
            }
            if (!torch::isfinite(p.grad()).all().item<bool>()) {
                scale_ = std::max(1.0, scale_ * backoff_factor_);
                growth_tracker_ = 0;
                return false;
            }
            double param_norm = p.grad().norm(2).item<double>();
            total_norm_sq += param_norm * param_norm;
        }

        const double total_norm = std::sqrt(total_norm_sq);
        const double clip_coef = max_norm / (total_norm + 1e-6);
        if (clip_coef < 1.0) {
            for (auto& p : model.parameters(/*recurse=*/true)) {
                if (p.grad().defined()) {
                    p.mutable_grad().mul_(clip_coef);
                }
            }
        }

        if (enabled_) {
            growth_tracker_++;
            if (growth_tracker_ >= growth_interval_) {
                scale_ = std::min(std::pow(2.0, 24), scale_ * growth_factor_);
                growth_tracker_ = 0;
            }
        }
        return true;
    }

    double current_scale() const noexcept { return scale_; }
};

#endif // STV_HAS_TORCH

} // namespace stv::training
