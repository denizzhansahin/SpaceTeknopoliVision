// core_cpp/include/stv/training/losses.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>
#include <tuple>
#include <random>

#if defined(STV_USE_LIBTORCH) || (defined(__has_include) && __has_include(<torch/torch.h>))
#include <torch/torch.h>
#define STV_HAS_TORCH 1
#endif

namespace stv::training {

struct LossHyperParams {
    double lambda_vfl  = 1.0;
    double lambda_l1   = 5.0;
    double lambda_siou = 2.0;
    double lambda_bce  = 5.0;
    double lambda_dice = 5.0;
    double lambda_lap  = 2.0;
    double vfl_alpha   = 0.75;
    double vfl_gamma   = 2.0;
    int64_t pointrend_num_points = 4096;
    double pointrend_oversample  = 3.0;
    double pointrend_importance  = 0.75;
};

// ============================================================================
// Pure C++20 Analytical & High-Performance Kernels
// ============================================================================

/**
 * @brief Sigmoid activation.
 */
inline float sigmoid_f32(float z) noexcept {
    return 1.0f / (1.0f + std::exp(-z));
}

/**
 * @brief Quality-Aware Varifocal Loss (VFL) scalar computation for single logit.
 * 
 * L_VFL(z, q) = -q (q ln(p) + (1-q) ln(1-p))   if q > 0 (Positives)
 *             = -alpha * p^gamma * ln(1-p)      if q == 0 (Negatives / Background)
 */
inline float compute_vfl_scalar(float logit, float target_q, float alpha = 0.75f, float gamma = 2.0f) noexcept {
    const float p = std::clamp(sigmoid_f32(logit), 1e-7f, 1.0f - 1e-7f);
    if (target_q > 0.0f) {
        // Positive matching: weighted by target IoU score
        return -target_q * (target_q * std::log(p) + (1.0f - target_q) * std::log(1.0f - p));
    } else {
        // Negative background: suppressed by p^gamma
        const float focal_w = alpha * std::pow(p, gamma);
        return -focal_w * std::log(1.0f - p);
    }
}

/**
 * @brief Analytical Backward Gradient d(L_VFL)/dz:
 * 
 * d(L_VFL)/dz = q * (p - q)                                        if q > 0
 *             = alpha * p^gamma * [p + gamma * (1 - p) * ln(1 + e^z)] if q == 0
 */
inline float compute_vfl_grad_scalar(float logit, float target_q, float alpha = 0.75f, float gamma = 2.0f) noexcept {
    const float p = sigmoid_f32(logit);
    if (target_q > 0.0f) {
        return target_q * (p - target_q);
    } else {
        const float ln_1_plus_ez = (logit > 30.0f) ? logit : std::log1p(std::exp(logit));
        return alpha * std::pow(p, gamma) * (p + gamma * (1.0f - p) * ln_1_plus_ez);
    }
}

/**
 * @brief Scylla-IoU (SIoU) with Trigonometry-Free Algebraic Angle Cost Reduction.
 * 
 * Angle Cost Lambda: 2 * cw * ch / (cw^2 + ch^2 + eps)
 * Distance Cost Delta: 2 - exp(-(2 - Lambda) * rho_x) - exp(-(2 - Lambda) * rho_y)
 * Shape Cost Omega: (1 - exp(-omega_w))^4 + (1 - exp(-omega_h))^4
 * SIoU Loss = 1 - IoU + 0.5 * (Delta + Omega)
 * 
 * @param p_box Predicted box [xc, yc, w, h]
 * @param g_box Ground-truth box [xc, yc, w, h]
 * @param out_iou Output standard IoU
 * @return SIoU loss value in [0, 3]
 */
inline float compute_siou_f32(
    float p_xc, float p_yc, float p_w, float p_h,
    float g_xc, float g_yc, float g_w, float g_h,
    float& out_iou
) noexcept {
    constexpr float eps = 1e-7f;
    p_w = std::max(p_w, eps);
    p_h = std::max(p_h, eps);
    g_w = std::max(g_w, eps);
    g_h = std::max(g_h, eps);

    const float px1 = p_xc - 0.5f * p_w, py1 = p_yc - 0.5f * p_h;
    const float px2 = p_xc + 0.5f * p_w, py2 = p_yc + 0.5f * p_h;
    const float gx1 = g_xc - 0.5f * g_w, gy1 = g_yc - 0.5f * g_h;
    const float gx2 = g_xc + 0.5f * g_w, gy2 = g_yc + 0.5f * g_h;

    // 1. Intersection & Union
    const float inter_w = std::max(0.0f, std::min(px2, gx2) - std::max(px1, gx1));
    const float inter_h = std::max(0.0f, std::min(py2, gy2) - std::max(py1, gy1));
    const float inter_area = inter_w * inter_h;
    const float union_area = p_w * p_h + g_w * g_h - inter_area + eps;
    out_iou = inter_area / union_area;

    // 2. Angle Cost (Lambda) - Trigonometric-free rational reduction
    const float cw = std::abs(g_xc - p_xc);
    const float ch = std::abs(g_yc - p_yc);
    const float sigma_sq = cw * cw + ch * ch + eps;
    const float angle_cost = (2.0f * cw * ch) / sigma_sq; // in [0, 1]

    // 3. Distance Cost (Delta)
    const float enc_w = std::max(px2, gx2) - std::min(px1, gx1) + eps;
    const float enc_h = std::max(py2, gy2) - std::min(py1, gy1) + eps;
    const float rho_x = (cw / enc_w) * (cw / enc_w);
    const float rho_y = (ch / enc_h) * (ch / enc_h);
    const float gamma_ang = 2.0f - angle_cost;
    const float dist_cost = (1.0f - std::exp(-gamma_ang * rho_x)) + (1.0f - std::exp(-gamma_ang * rho_y));

    // 4. Shape Cost (Omega)
    const float omega_w = std::abs(p_w - g_w) / (std::max(p_w, g_w) + eps);
    const float omega_h = std::abs(p_h - g_h) / (std::max(p_h, g_h) + eps);
    const float shape_cost = std::pow(1.0f - std::exp(-omega_w), 4.0f)
                           + std::pow(1.0f - std::exp(-omega_h), 4.0f);

    return 1.0f - out_iou + 0.5f * (dist_cost + shape_cost);
}

/**
 * @brief Discrete 2D Laplace-Beltrami 8-connected isotropic edge filter.
 * Kernel:
 * [-1, -1, -1]
 * [-1,  8, -1]
 * [-1, -1, -1]
 * 
 * @param in_map Input 2D map [H x W] in [0, 1]
 * @param out_edge Output 2D edge energy [H x W]
 * @param H Height
 * @param W Width
 */
inline void compute_laplace_beltrami_2d_f32(
    const float* __restrict in_map,
    float* __restrict out_edge,
    int64_t H,
    int64_t W
) noexcept {
    for (int64_t y = 0; y < H; ++y) {
        const int64_t ym1 = std::max<int64_t>(0, y - 1);
        const int64_t yp1 = std::min<int64_t>(H - 1, y + 1);

        for (int64_t x = 0; x < W; ++x) {
            const int64_t xm1 = std::max<int64_t>(0, x - 1);
            const int64_t xp1 = std::min<int64_t>(W - 1, x + 1);

            const float center = in_map[y * W + x];
            const float lap = 8.0f * center
                - in_map[ym1 * W + xm1] - in_map[ym1 * W + x] - in_map[ym1 * W + xp1]
                - in_map[y   * W + xm1]                        - in_map[y   * W + xp1]
                - in_map[yp1 * W + xm1] - in_map[yp1 * W + x] - in_map[yp1 * W + xp1];

            out_edge[y * W + x] = lap;
        }
    }
}

/**
 * @brief Continuous Sørensen-Dice Loss between two 1D vectors with quadratic denominator.
 */
inline float compute_dice_loss_f32(
    const float* pred_probs,
    const float* targets,
    int64_t count,
    float eps = 1.0f
) noexcept {
    float intersection = 0.0f;
    float sum_pred_sq = 0.0f;
    float sum_tgt_sq = 0.0f;

    for (int64_t i = 0; i < count; ++i) {
        const float p = pred_probs[i];
        const float y = targets[i];
        intersection += p * y;
        sum_pred_sq += p * p;
        sum_tgt_sq += y * y;
    }

    return 1.0f - (2.0f * intersection + eps) / (sum_pred_sq + sum_tgt_sq + eps);
}

// ============================================================================
// LibTorch Implementation (STVUnifiedLoss)
// ============================================================================
#if defined(STV_HAS_TORCH)

struct LossComponents {
    torch::Tensor total_loss;
    float vfl_loss_val       = 0.0f;
    float bbox_l1_loss_val   = 0.0f;
    float bbox_siou_loss_val = 0.0f;
    float mask_bce_loss_val  = 0.0f;
    float mask_dice_loss_val = 0.0f;
    float mask_lap_loss_val  = 0.0f;
};

class STVUnifiedLossImpl : public torch::nn::Module {
private:
    LossHyperParams params_;
    torch::Tensor laplacian_kernel_;

public:
    explicit STVUnifiedLossImpl(const LossHyperParams& params = LossHyperParams{})
        : params_(params) {
        std::vector<float> k_vals = {
            -1.0f, -1.0f, -1.0f,
            -1.0f,  8.0f, -1.0f,
            -1.0f, -1.0f, -1.0f
        };
        auto k_tensor = torch::from_blob(k_vals.data(), {1, 1, 3, 3}, torch::kFloat32).clone();
        laplacian_kernel_ = register_buffer("laplacian_kernel", k_tensor);
    }

    torch::Tensor compute_varifocal_loss(
        const torch::Tensor& pred_logits,
        const torch::Tensor& target_scores,
        const torch::Tensor& pos_mask,
        double num_pos
    ) {
        auto pred_probs = torch::sigmoid(pred_logits);
        auto bce = torch::binary_cross_entropy_with_logits(
            pred_logits, target_scores, {}, {}, torch::Reduction::None
        );
        auto neg_weight = params_.vfl_alpha * torch::pow(pred_probs.detach(), params_.vfl_gamma) * (1.0 - pos_mask);
        auto focal_weight = target_scores * pos_mask + neg_weight;
        return (bce * focal_weight).sum() / std::max(1.0, num_pos);
    }

    static std::pair<torch::Tensor, torch::Tensor> compute_siou_and_iou(
        const torch::Tensor& pred_boxes,
        const torch::Tensor& gt_boxes
    ) {
        constexpr double eps = 1e-7;
        auto p_xc = pred_boxes.select(1, 0), p_yc = pred_boxes.select(1, 1);
        auto p_w  = pred_boxes.select(1, 2).clamp_min(eps), p_h = pred_boxes.select(1, 3).clamp_min(eps);

        auto g_xc = gt_boxes.select(1, 0), g_yc = gt_boxes.select(1, 1);
        auto g_w  = gt_boxes.select(1, 2).clamp_min(eps), g_h = gt_boxes.select(1, 3).clamp_min(eps);

        auto px1 = p_xc - 0.5 * p_w, py1 = p_yc - 0.5 * p_h;
        auto px2 = p_xc + 0.5 * p_w, py2 = p_yc + 0.5 * p_h;
        auto gx1 = g_xc - 0.5 * g_w, gy1 = g_yc - 0.5 * g_h;
        auto gx2 = g_xc + 0.5 * g_w, gy2 = g_yc + 0.5 * g_h;

        auto inter_w = (torch::min(px2, gx2) - torch::max(px1, gx1)).clamp_min(0.0);
        auto inter_h = (torch::min(py2, gy2) - torch::max(py1, gy1)).clamp_min(0.0);
        auto inter_area = inter_w * inter_h;
        auto union_area = p_w * p_h + g_w * g_h - inter_area + eps;
        auto iou = inter_area / union_area;

        auto cw = torch::abs(g_xc - p_xc);
        auto ch = torch::abs(g_yc - p_yc);
        auto sigma_sq = cw * cw + ch * ch + eps;
        auto angle_cost = (2.0 * cw * ch) / sigma_sq;

        auto enc_w = (torch::max(px2, gx2) - torch::min(px1, gx1)).clamp_min(eps);
        auto enc_h = (torch::max(py2, gy2) - torch::min(py1, gy1)).clamp_min(eps);
        auto rho_x = torch::pow((g_xc - p_xc) / enc_w, 2);
        auto rho_y = torch::pow((g_yc - p_yc) / enc_h, 2);
        auto gamma_ang = 2.0 - angle_cost;
        auto dist_cost = (1.0 - torch::exp(-gamma_ang * rho_x)) + (1.0 - torch::exp(-gamma_ang * rho_y));

        auto omega_w = torch::abs(p_w - g_w) / (torch::max(p_w, g_w) + eps);
        auto omega_h = torch::abs(p_h - g_h) / (torch::max(p_h, g_h) + eps);
        auto shape_cost = torch::pow(1.0 - torch::exp(-omega_w), 4)
                        + torch::pow(1.0 - torch::exp(-omega_h), 4);

        auto siou_loss = 1.0 - iou + 0.5 * (dist_cost + shape_cost);
        return {siou_loss, iou.detach()};
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_segmentation_losses(
        const torch::Tensor& pred_masks,
        const torch::Tensor& gt_masks
    ) {
        const int64_t N_pos = pred_masks.size(0);
        const int64_t K_pts = params_.pointrend_num_points;
        const int64_t K_over = static_cast<int64_t>(K_pts * params_.pointrend_oversample);
        const int64_t K_imp  = static_cast<int64_t>(K_pts * params_.pointrend_importance);
        const int64_t K_uni  = K_pts - K_imp;
        auto dev = pred_masks.device();

        torch::Tensor point_coords;
        {
            torch::NoGradGuard no_grad;
            auto rand_coords = torch::rand({N_pos, K_over, 1, 2}, pred_masks.options()) * 2.0 - 1.0;
            auto sampled_logits = torch::nn::functional::grid_sample(
                pred_masks, rand_coords,
                torch::nn::functional::GridSampleFuncOptions().align_corners(false)
            ).squeeze(1).squeeze(-1);

            auto uncertainty = -torch::abs(sampled_logits);
            auto topk_idx = std::get<1>(torch::topk(uncertainty, K_imp, /*dim=*/1));

            auto imp_coords = torch::gather(
                rand_coords.squeeze(2), 1, topk_idx.unsqueeze(-1).expand({N_pos, K_imp, 2})
            );
            auto uni_coords = torch::rand({N_pos, K_uni, 2}, pred_masks.options()) * 2.0 - 1.0;
            point_coords = torch::cat({imp_coords, uni_coords}, /*dim=*/1).unsqueeze(2);
        }

        auto pred_pts_logits = torch::nn::functional::grid_sample(
            pred_masks, point_coords,
            torch::nn::functional::GridSampleFuncOptions().align_corners(false)
        ).view({N_pos, K_pts});

        auto gt_pts_targets = torch::nn::functional::grid_sample(
            gt_masks, point_coords,
            torch::nn::functional::GridSampleFuncOptions().align_corners(false)
        ).view({N_pos, K_pts}).detach();

        auto loss_point_bce = torch::binary_cross_entropy_with_logits(pred_pts_logits, gt_pts_targets);

        auto pred_pts_probs = torch::sigmoid(pred_pts_logits);
        auto intersection = (pred_pts_probs * gt_pts_targets).sum(1);
        auto denom = (pred_pts_probs * pred_pts_probs).sum(1) + (gt_pts_targets * gt_pts_targets).sum(1);
        auto loss_dice = (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean();

        auto pred_full_probs = torch::sigmoid(pred_masks);
        auto k_lap = laplacian_kernel_.to(dev, pred_masks.dtype());
        auto pred_edges = torch::nn::functional::conv2d(
            pred_full_probs, k_lap, torch::nn::functional::Conv2dFuncOptions().padding(1)
        );
        auto gt_edges = torch::nn::functional::conv2d(
            gt_masks, k_lap, torch::nn::functional::Conv2dFuncOptions().padding(1)
        );
        auto loss_laplacian = torch::sqrt(torch::pow(pred_edges - gt_edges, 2) + 1e-6).mean();

        return {loss_point_bce, loss_dice, loss_laplacian};
    }
};
TORCH_MODULE(STVUnifiedLoss);

#endif // STV_HAS_TORCH

} // namespace stv::training
