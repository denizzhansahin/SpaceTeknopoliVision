// core_cpp/include/stv/nn/probabilistic_box_ops.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <algorithm>

namespace stv::nn::probabilistic {

/**
 * @brief Representation of a 2x2 Symmetric Positive Definite matrix (Sym_2^+):
 *        [ a  b ]
 *        [ b  c ]
 *        where a > 0, c > 0, and ac - b^2 > 0.
 */
struct Sym2Matrix {
    float a; // Sigma_xx (Variance along X)
    float b; // Sigma_xy (Covariance between X and Y)
    float c; // Sigma_yy (Variance along Y)
};

/**
 * @brief 2D Oriented Gaussian Distribution N(mu, Sigma) with orientation angle and eccentricity.
 */
struct OrientedGaussian2D {
    float mux;
    float muy;
    Sym2Matrix cov;
    float angle_rad;
    float eccentricity;
};

/**
 * @brief Subjective Logic Dirichlet Evidential prediction for a single query.
 */
struct DirichletPrediction {
    int32_t best_class_id;
    float expected_prob;
    float belief_mass;
    float epistemic_uncertainty; // u = K / S in (0, 1]
    bool is_ood_rejected;
};

/**
 * @brief SpaceTeknopoliVision Probabilistic Geometry & Optimal Transport Engine.
 *        Implements Normalized Wasserstein-2 Distance (NWD), Sym_2^+ Log-Euclidean
 *        geodesic metric, Green's theorem polygon inertia tensor extraction,
 *        and Dirichlet uncertainty evaluation in modern C++20 with zero heap allocation.
 */
class ProbabilisticGeometryKernel {
public:
    /**
     * @brief Computes Normalized Wasserstein Distance (NWD) similarity between two horizontal boxes.
     *        NWD in (0, 1]. Non-zero gradient even when IoU == 0.
     * @param px, py, pw, ph Predicted box in (cx, cy, w, h)
     * @param gx, gy, gw, gh Ground-truth box in (cx, cy, w, h)
     * @param tau_scale Scale normalizer (default: 0.05)
     */
    static inline float compute_nwd_similarity(
        float px, float py, float pw, float ph,
        float gx, float gy, float gw, float gh,
        float tau_scale = 0.05f
    ) noexcept {
        const float dx = px - gx;
        const float dy = py - gy;
        const float dw = pw - gw;
        const float dh = ph - gh;

        // W_2^2 = ||mu_p - mu_g||_2^2 + ||Sigma_p^(1/2) - Sigma_g^(1/2)||_F^2
        // For diagonal covariance: ||Sigma_p^(1/2) - Sigma_g^(1/2)||_F^2 = 0.25 * (dw^2 + dh^2)
        const float w2_sq = (dx * dx + dy * dy) + 0.25f * (dw * dw + dh * dh);
        const float w2_dist = std::sqrt(std::max(0.0f, w2_sq));
        return std::exp(-w2_dist / (tau_scale > 1e-6f ? tau_scale : 0.05f));
    }

    /**
     * @brief Closed-form analytical matrix logarithm for Sym_2^+ matrices without SVD:
     *        log(Sigma) = U * diag(ln lambda_1, ln lambda_2) * U^T in Sym_2
     */
    static inline Sym2Matrix sym2_log_map(const Sym2Matrix& s, float eps = 1e-6f) noexcept {
        const float trace = s.a + s.c;
        const float diff = s.a - s.c;
        const float delta_sq = std::max(0.0f, diff * diff + 4.0f * s.b * s.b);
        const float delta = std::sqrt(delta_sq);

        const float lam1 = std::max(eps, (trace + delta) * 0.5f);
        const float lam2 = std::max(eps, (trace - delta) * 0.5f);

        const float log_l1 = std::log(lam1);
        const float log_l2 = std::log(lam2);

        // Eigenvector angle: theta = 0.5 * atan2(2b, a - c)
        const float theta = (std::abs(s.b) < 1e-7f && std::abs(diff) < 1e-7f)
            ? 0.0f
            : 0.5f * std::atan2(2.0f * s.b, diff);
        const float c_t = std::cos(theta);
        const float s_t = std::sin(theta);
        const float c2 = c_t * c_t;
        const float s2 = s_t * s_t;
        const float cs = c_t * s_t;

        return Sym2Matrix{
            log_l1 * c2 + log_l2 * s2,
            (log_l1 - log_l2) * cs,
            log_l1 * s2 + log_l2 * c2
        };
    }

    /**
     * @brief Computes Log-Euclidean geodesic Riemannian distance on Sym_2^+:
     *        d_LE^2(Sigma_1, Sigma_2) = ||log(Sigma_1) - log(Sigma_2)||_F^2
     */
    static inline float compute_log_euclidean_distance(
        const Sym2Matrix& s1,
        const Sym2Matrix& s2
    ) noexcept {
        const Sym2Matrix l1 = sym2_log_map(s1);
        const Sym2Matrix l2 = sym2_log_map(s2);

        const float da = l1.a - l2.a;
        const float db = l1.b - l2.b;
        const float dc = l1.c - l2.c;

        // Symmetric Frobenius norm accounts for off-diagonal twice: da^2 + 2*db^2 + dc^2
        return std::sqrt(da * da + 2.0f * db * db + dc * dc);
    }

    /**
     * @brief Extracts 2D Oriented Gaussian (covariance, angle, center, eccentricity)
     *        directly from polygon vertices via Green's theorem central moments.
     *        Zero label modifications required for standard segmentation datasets!
     * @param poly_xy Array of alternating [x0, y0, x1, y1, ..., x_{V-1}, y_{V-1}]
     * @param num_vertices Number of 2D vertices (V >= 3)
     */
    static inline OrientedGaussian2D extract_gaussian_from_polygon(
        const float* __restrict poly_xy,
        size_t num_vertices
    ) noexcept {
        OrientedGaussian2D out{0.0f, 0.0f, {1e-4f, 0.0f, 1e-4f}, 0.0f, 0.0f};
        if (num_vertices < 3 || poly_xy == nullptr) return out;

        double area_2 = 0.0;
        double cx_acc = 0.0, cy_acc = 0.0;
        double m20 = 0.0, m02 = 0.0, m11 = 0.0;

        size_t j = num_vertices - 1;
        for (size_t i = 0; i < num_vertices; j = i++) {
            const double x0 = poly_xy[j * 2 + 0], y0 = poly_xy[j * 2 + 1];
            const double x1 = poly_xy[i * 2 + 0], y1 = poly_xy[i * 2 + 1];
            const double cross = x0 * y1 - x1 * y0;

            area_2 += cross;
            cx_acc += (x0 + x1) * cross;
            cy_acc += (y0 + y1) * cross;

            m20 += (x0 * x0 + x0 * x1 + x1 * x1) * cross;
            m02 += (y0 * y0 + y0 * y1 + y1 * y1) * cross;
            m11 += (2.0 * x0 * y0 + x0 * y1 + x1 * y0 + 2.0 * x1 * y1) * cross;
        }

        if (std::abs(area_2) < 1e-9) return out;

        const double area = 0.5 * area_2;
        const double inv_6a = 1.0 / (6.0 * area);
        const double cx = cx_acc * inv_6a;
        const double cy = cy_acc * inv_6a;

        const double abs_area = std::abs(area);
        const double sign = (area >= 0.0) ? 1.0 : -1.0;

        // Second central moments (mu_20, mu_02, mu_11)
        const double mu20 = (sign * m20 / 12.0) - abs_area * cx * cx;
        const double mu02 = (sign * m02 / 12.0) - abs_area * cy * cy;
        const double mu11 = (sign * m11 / 24.0) - abs_area * cx * cy;

        const float cov_a = std::max(1e-6f, static_cast<float>(4.0 * mu20 / abs_area));
        const float cov_b = static_cast<float>(4.0 * mu11 / abs_area);
        const float cov_c = std::max(1e-6f, static_cast<float>(4.0 * mu02 / abs_area));

        const float theta = 0.5f * std::atan2(2.0f * cov_b, cov_a - cov_c + 1e-7f);
        const float delta = std::sqrt((cov_a - cov_c) * (cov_a - cov_c) + 4.0f * cov_b * cov_b);
        const float lam1 = std::max(1e-6f, (cov_a + cov_c + delta) * 0.5f);
        const float lam2 = std::max(1e-6f, (cov_a + cov_c - delta) * 0.5f);
        const float ecc = std::sqrt(std::max(0.0f, 1.0f - lam2 / lam1));

        out.mux = static_cast<float>(cx);
        out.muy = static_cast<float>(cy);
        out.cov = Sym2Matrix{cov_a, cov_b, cov_c};
        out.angle_rad = theta;
        out.eccentricity = ecc;
        return out;
    }

    /**
     * @brief Evaluates Dirichlet evidence, belief mass, and epistemic uncertainty u = K / S.
     *        Flags predictions as OOD when uncertainty exceeds max_uncertainty_thresh.
     */
    static inline DirichletPrediction evaluate_dirichlet_query(
        const float* __restrict query_logits,
        int32_t num_classes,
        float max_uncertainty_thresh = 0.80f
    ) noexcept {
        float sum_alpha = 0.0f;
        float max_alpha = -1.0f;
        int32_t best_cls = 0;

        for (int32_t c = 0; c < num_classes; ++c) {
            const float z = std::clamp(query_logits[c], -20.0f, 20.0f);
            // Numerically stable softplus: ln(1 + e^z)
            const float evidence = (z > 15.0f) ? z : std::log1pf(std::exp(z));
            const float alpha = evidence + 1.0f;
            sum_alpha += alpha;
            if (alpha > max_alpha) {
                max_alpha = alpha;
                best_cls = c;
            }
        }

        const float K = static_cast<float>(num_classes);
        const float uncertainty = K / (sum_alpha + 1e-7f);
        const float expected_p = max_alpha / (sum_alpha + 1e-7f);
        const float belief = (max_alpha - 1.0f) / (sum_alpha + 1e-7f);

        return DirichletPrediction{
            best_cls,
            expected_p,
            belief,
            uncertainty,
            (uncertainty > max_uncertainty_thresh)
        };
    }

    /**
     * @brief High-throughput batch computation of NWD similarity for N box pairs.
     * @param pred_boxes Array of [N * 4] float (cx, cy, w, h)
     * @param gt_boxes Array of [N * 4] float (cx, cy, w, h)
     * @param out_nwd Output array of [N] float similarity scores in (0, 1]
     * @param num_boxes Number of boxes (N)
     * @param tau_scale Scale normalizer
     */
    static void batch_nwd_similarity(
        const float* __restrict pred_boxes,
        const float* __restrict gt_boxes,
        float* __restrict out_nwd,
        size_t num_boxes,
        float tau_scale = 0.05f
    ) noexcept;

    /**
     * @brief High-throughput batch evaluation of Dirichlet evidential predictions.
     * @param logits Array of [Q * K] logits
     * @param num_queries Number of query predictions (Q)
     * @param num_classes Number of classes (K)
     * @param out_preds Output array of [Q] DirichletPrediction
     * @param max_uncertainty_thresh Epistemic uncertainty cutoff threshold
     */
    static void batch_evaluate_dirichlet(
        const float* __restrict logits,
        int32_t num_queries,
        int32_t num_classes,
        DirichletPrediction* __restrict out_preds,
        float max_uncertainty_thresh = 0.80f
    ) noexcept;

    /**
     * @brief Batch Log-Euclidean geodesic Riemannian distance on Sym_2^+.
     * @param cov1 Array of [N] Sym2Matrix
     * @param cov2 Array of [N] Sym2Matrix
     * @param out_dist Output array of [N] geodesic distances
     * @param count Number of matrices (N)
     */
    static void batch_log_euclidean_distance(
        const Sym2Matrix* __restrict cov1,
        const Sym2Matrix* __restrict cov2,
        float* __restrict out_dist,
        size_t count
    ) noexcept;
};

} // namespace stv::nn::probabilistic
