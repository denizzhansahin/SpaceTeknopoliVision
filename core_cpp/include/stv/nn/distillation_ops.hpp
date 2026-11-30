#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <vector>

namespace stv::nn {

/**
 * @brief Computes temperature-scaled softmax probabilities: p_i = exp(z_i / T) / sum(exp(z_j / T)).
 */
inline void softmax_with_temperature(const float* logits, size_t num_classes,
                                     float temperature, float* out_probs) noexcept {
    if (!logits || !out_probs || num_classes == 0) return;
    float T = std::max(temperature, 1e-6f);

    float max_val = logits[0] / T;
    for (size_t i = 1; i < num_classes; ++i) {
        float scaled = logits[i] / T;
        if (scaled > max_val) max_val = scaled;
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < num_classes; ++i) {
        double exp_val = std::exp(static_cast<double>(logits[i] / T - max_val));
        out_probs[i] = static_cast<float>(exp_val);
        sum_exp += exp_val;
    }

    float inv_sum = static_cast<float>(1.0 / (sum_exp > 0.0 ? sum_exp : 1.0));
    for (size_t i = 0; i < num_classes; ++i) {
        out_probs[i] *= inv_sum;
    }
}

/**
 * @brief Computes Kullback-Leibler divergence knowledge distillation loss:
 * L_KD = T^2 * sum(p_t(k) * log(p_t(k) / (p_s(k) + eps)))
 * Conforms to Plan 18 Section 4.3.
 */
inline float kl_divergence_distillation_loss(const float* student_logits,
                                             const float* teacher_logits,
                                             size_t num_classes,
                                             float temperature = 4.0f,
                                             float eps = 1e-8f) {
    if (!student_logits || !teacher_logits || num_classes == 0) return 0.0f;
    float T = std::max(temperature, 1e-4f);

    std::vector<float> p_s(num_classes);
    std::vector<float> p_t(num_classes);

    softmax_with_temperature(student_logits, num_classes, T, p_s.data());
    softmax_with_temperature(teacher_logits, num_classes, T, p_t.data());

    double kl = 0.0;
    for (size_t i = 0; i < num_classes; ++i) {
        if (p_t[i] > eps) {
            double log_ratio = std::log(static_cast<double>(p_t[i]) / std::max(static_cast<double>(p_s[i]), static_cast<double>(eps)));
            kl += static_cast<double>(p_t[i]) * log_ratio;
        }
    }

    return static_cast<float>(kl * static_cast<double>(T * T));
}

/**
 * @brief Mean squared error alignment loss between intermediate features.
 */
inline float feature_mse_loss(const float* student_feat,
                              const float* teacher_feat,
                              size_t dim) noexcept {
    if (!student_feat || !teacher_feat || dim == 0) return 0.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double diff = static_cast<double>(student_feat[i]) - static_cast<double>(teacher_feat[i]);
        sum_sq += diff * diff;
    }
    return static_cast<float>(sum_sq / static_cast<double>(dim));
}

/**
 * @brief Cosine alignment loss between features: L = 1.0 - cos_sim(student, teacher).
 */
inline float feature_cosine_alignment_loss(const float* student_feat,
                                           const float* teacher_feat,
                                           size_t dim,
                                           float eps = 1e-8f) noexcept {
    if (!student_feat || !teacher_feat || dim == 0) return 0.0f;
    double dot = 0.0;
    double norm_s_sq = 0.0;
    double norm_t_sq = 0.0;

    for (size_t i = 0; i < dim; ++i) {
        double s = static_cast<double>(student_feat[i]);
        double t = static_cast<double>(teacher_feat[i]);
        dot += s * t;
        norm_s_sq += s * s;
        norm_t_sq += t * t;
    }

    double denom = std::max(std::sqrt(norm_s_sq * norm_t_sq), static_cast<double>(eps));
    float cos_sim = static_cast<float>(std::clamp(dot / denom, -1.0, 1.0));
    return 1.0f - cos_sim;
}

/**
 * @brief Updates dynamic center state via exponential moving average:
 * c <- momentum * c + (1.0 - momentum) * batch_mean
 */
inline void centering_ema_update(const float* batch_mean,
                                float* center_state,
                                size_t dim,
                                float momentum = 0.9f) noexcept {
    if (!batch_mean || !center_state || dim == 0) return;
    float m = std::clamp(momentum, 0.0f, 1.0f);
    for (size_t i = 0; i < dim; ++i) {
        center_state[i] = m * center_state[i] + (1.0f - m) * batch_mean[i];
    }
}

} // namespace stv::nn
