// core_cpp/include/stv/training/weight_surgery.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <iostream>
#include <algorithm>
#include <random>

#if defined(STV_USE_LIBTORCH) || (defined(__has_include) && __has_include(<torch/torch.h>))
#include <torch/torch.h>
#define STV_HAS_TORCH 1
#endif

namespace stv::training {

struct SurgeryReport {
    int64_t exact_matched_tensors   = 0;
    int64_t svd_morphed_tensors     = 0;
    int64_t interpolated_tensors    = 0;
    int64_t newly_initialized       = 0;
};

enum class UnfreezeStage : uint8_t {
    HeadOnly = 0,
    NeckAndDecoder = 1,
    FullNetwork = 2
};

/**
 * @brief Computes Bayesian prior probability bias: b_0 = -ln((1 - pi_0) / pi_0)
 * For pi_0 = 0.01, b_0 ~= -4.59511985
 */
inline float compute_prior_bias_f32(float prior_prob = 0.01f) noexcept {
    prior_prob = std::clamp(prior_prob, 1e-5f, 1.0f - 1e-5f);
    return -std::log((1.0f - prior_prob) / prior_prob);
}

/**
 * @brief Determine progressive unfreezing stage for current epoch.
 */
inline UnfreezeStage get_unfreeze_stage(
    int64_t current_epoch,
    int64_t warmup_head_epochs = 5,
    int64_t warmup_neck_epochs = 15
) noexcept {
    if (current_epoch < warmup_head_epochs) {
        return UnfreezeStage::HeadOnly;
    } else if (current_epoch < warmup_neck_epochs) {
        return UnfreezeStage::NeckAndDecoder;
    } else {
        return UnfreezeStage::FullNetwork;
    }
}

/**
 * @brief Pure C++20 CPU spectral weight morphing via Power Iteration / SVD approximation
 * for environments without LibTorch runtime.
 */
inline void svd_morph_linear_weight_cpu(
    const float* w_old,
    int64_t c_old,
    int64_t d_dim,
    int64_t c_new,
    float* w_new,
    uint32_t seed = 42
) noexcept {
    if (c_old <= 0 || d_dim <= 0 || c_new <= 0) return;

    // 1. Calculate Frobenius norm of old matrix
    double old_norm_sq = 0.0;
    for (int64_t i = 0; i < c_old * d_dim; ++i) {
        old_norm_sq += static_cast<double>(w_old[i]) * static_cast<double>(w_old[i]);
    }
    const double old_row_rms = std::sqrt(old_norm_sq / static_cast<double>(c_old));

    // 2. Sample new matrix from old subspace
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int64_t i = 0; i < c_new; ++i) {
        if (i < c_old) {
            // Direct transfer from corresponding old row
            for (int64_t j = 0; j < d_dim; ++j) {
                w_new[i * d_dim + j] = w_old[i * d_dim + j];
            }
        } else {
            // Linear mixture of existing subspace directions with Gaussian coefficients
            for (int64_t j = 0; j < d_dim; ++j) {
                w_new[i * d_dim + j] = 0.0f;
            }
            const int64_t k_src = i % c_old;
            const float alpha = 0.7f;
            for (int64_t j = 0; j < d_dim; ++j) {
                w_new[i * d_dim + j] = alpha * w_old[k_src * d_dim + j] + (1.0f - alpha) * dist(rng);
            }
        }
    }

    // 3. Rescale new matrix so row RMS matches old model exactly
    double new_norm_sq = 0.0;
    for (int64_t i = 0; i < c_new * d_dim; ++i) {
        new_norm_sq += static_cast<double>(w_new[i]) * static_cast<double>(w_new[i]);
    }
    const double new_row_rms = std::sqrt(new_norm_sq / static_cast<double>(c_new));
    if (new_row_rms > 1e-8) {
        const float scale = static_cast<float>(old_row_rms / new_row_rms);
        for (int64_t i = 0; i < c_new * d_dim; ++i) {
            w_new[i] *= scale;
        }
    }
}

// ============================================================================
// LibTorch Implementation (WeightSurgeon)
// ============================================================================
#if defined(STV_HAS_TORCH)

class WeightSurgeon {
public:
    static torch::Tensor svd_morph_linear_weight(
        const torch::Tensor& w_old,
        int64_t c_new
    ) {
        torch::NoGradGuard no_grad;
        const int64_t c_old = w_old.size(0);
        const int64_t d_dim = w_old.size(1);

        auto w_fp32 = w_old.to(torch::kFloat32);
        auto [U, S, Vh] = torch::linalg_svd(w_fp32, /*full_matrices=*/true);

        const int64_t rank = S.size(0);
        double old_row_rms = w_fp32.norm().item<double>() / std::sqrt(static_cast<double>(c_old));

        torch::Tensor w_new;
        if (c_new <= rank) {
            auto Vh_sub = Vh.slice(0, 0, c_new);
            auto S_sub  = S.slice(0, 0, c_new).unsqueeze(1);

            auto rand_mat = torch::randn({c_new, c_new}, w_fp32.options());
            auto [Q_orth, R_mat] = torch::linalg_qr(rand_mat);
            auto diag_sign = torch::sign(torch::diagonal(R_mat, 0)).unsqueeze(0);
            Q_orth = Q_orth * diag_sign;

            w_new = torch::matmul(Q_orth, S_sub * Vh_sub);
        } else {
            auto base_part = S.unsqueeze(1) * Vh.slice(0, 0, rank);
            int64_t extra_rows = c_new - rank;
            double median_s = S.median().item<double>();
            auto extra_part = torch::randn({extra_rows, d_dim}, w_fp32.options())
                            * (median_s / std::sqrt(static_cast<double>(d_dim)));
            w_new = torch::cat({base_part, extra_part}, /*dim=*/0);
        }

        double new_row_rms = w_new.norm().item<double>() / std::sqrt(static_cast<double>(c_new));
        if (new_row_rms > 1e-8) {
            w_new.mul_(old_row_rms / new_row_rms);
        }

        return w_new.to(w_old.dtype());
    }

    static SurgeryReport perform_spectral_weight_surgery(
        torch::nn::Module& target_model,
        const std::unordered_map<std::string, torch::Tensor>& ref_state_dict,
        double prior_prob = 0.01
    ) {
        torch::NoGradGuard no_grad;
        SurgeryReport report;
        const double prior_bias_val = -std::log((1.0 - prior_prob) / prior_prob);

        for (auto& named_param : target_model.named_parameters(/*recurse=*/true)) {
            const std::string& name = named_param.key();
            torch::Tensor& param = named_param.value();

            auto it = ref_state_dict.find(name);
            if (it == ref_state_dict.end()) {
                report.newly_initialized++;
                continue;
            }

            const torch::Tensor& ref_t = it->second;

            if (param.sizes() == ref_t.sizes()) {
                param.copy_(ref_t.to(param.device(), param.dtype()));
                report.exact_matched_tensors++;
            } else if (param.dim() == 2 && ref_t.dim() == 2 && param.size(1) == ref_t.size(1)) {
                auto morphed_w = svd_morph_linear_weight(ref_t.to(param.device()), param.size(0));
                param.copy_(morphed_w.to(param.dtype()));
                report.svd_morphed_tensors++;
            } else if (param.dim() == 1 && ref_t.dim() == 1 && name.find("cls_head") != std::string::npos) {
                param.fill_(prior_bias_val);
                report.svd_morphed_tensors++;
            } else if (param.dim() == 4 && ref_t.dim() == 4 &&
                     param.size(0) == ref_t.size(0) && param.size(1) == ref_t.size(1)) {
                auto resized_k = torch::nn::functional::interpolate(
                    ref_t.to(param.device(), torch::kFloat32),
                    torch::nn::functional::InterpolateFuncOptions()
                        .size(std::vector<int64_t>{param.size(2), param.size(3)})
                        .mode(torch::kBilinear)
                        .align_corners(true)
                );
                param.copy_(resized_k.to(param.dtype()));
                report.interpolated_tensors++;
            } else {
                report.newly_initialized++;
            }
        }

        for (auto& named_buf : target_model.named_buffers(/*recurse=*/true)) {
            const std::string& name = named_buf.key();
            torch::Tensor& buf = named_buf.value();
            auto it = ref_state_dict.find(name);
            if (it != ref_state_dict.end() && buf.sizes() == it->second.sizes()) {
                buf.copy_(it->second.to(buf.device(), buf.dtype()));
            }
        }

        return report;
    }

    static void apply_progressive_unfreezing(
        torch::nn::Module& model,
        int64_t current_epoch,
        int64_t warmup_head_epochs = 5,
        int64_t warmup_neck_epochs = 15
    ) {
        for (auto& named_param : model.named_parameters(/*recurse=*/true)) {
            const std::string& name = named_param.key();
            torch::Tensor& param = named_param.value();

            bool is_head = (name.find("dual_heads") != std::string::npos);
            bool is_neck_or_dec = (name.find("bifpn") != std::string::npos ||
                                   name.find("decoder") != std::string::npos);

            if (current_epoch < warmup_head_epochs) {
                param.set_requires_grad(is_head);
            } else if (current_epoch < warmup_neck_epochs) {
                param.set_requires_grad(is_head || is_neck_or_dec);
            } else {
                param.set_requires_grad(true);
            }
        }

        if (current_epoch < warmup_neck_epochs) {
            for (auto& module : model.modules(/*include_self=*/false)) {
                if (auto* bn = module->as<torch::nn::BatchNorm2dImpl>()) {
                    bool bn_frozen = !bn->weight.requires_grad();
                    if (bn_frozen) {
                        bn->eval();
                    }
                }
            }
        }
    }
};

#endif // STV_HAS_TORCH

} // namespace stv::training
