#pragma once

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <vector>
#include "embedding_contract.hpp"

namespace stv::nn::vision_language {

/**
 * @brief Computes similarity matrix between N image embeddings and M text embeddings.
 * @param img_embeddings Flattened (N x dim) float array.
 * @param num_imgs Number of image embeddings (N).
 * @param text_embeddings Flattened (M x dim) float array.
 * @param num_texts Number of text embeddings (M).
 * @param dim Embedding dimension.
 * @param out_sim_matrix Output buffer of size (N x M).
 * @param normalized If true, embeddings are assumed L2-normalized.
 */
inline void compute_similarity_matrix(const float* img_embeddings, size_t num_imgs,
                                      const float* text_embeddings, size_t num_texts,
                                      size_t dim, float* out_sim_matrix,
                                      bool normalized = true) noexcept {
    if (!img_embeddings || !text_embeddings || !out_sim_matrix || dim == 0) return;

    for (size_t i = 0; i < num_imgs; ++i) {
        const float* img_vec = img_embeddings + (i * dim);
        for (size_t j = 0; j < num_texts; ++j) {
            const float* txt_vec = text_embeddings + (j * dim);
            out_sim_matrix[i * num_texts + j] = cosine_similarity(img_vec, txt_vec, dim, normalized, normalized);
        }
    }
}

/**
 * @brief Applies softmax with temperature scaling over a row of similarity scores.
 * @param sim_row Input similarity scores of size num_classes.
 * @param num_classes Length of the row.
 * @param temperature Temperature scaling factor tau (> 0).
 * @param out_probs Output buffer of size num_classes.
 */
inline void softmax_scores(const float* sim_row, size_t num_classes,
                           float temperature, float* out_probs) noexcept {
    if (!sim_row || !out_probs || num_classes == 0) return;
    float tau = std::max(temperature, 1e-6f);

    float max_val = sim_row[0] / tau;
    for (size_t c = 1; c < num_classes; ++c) {
        float scaled = sim_row[c] / tau;
        if (scaled > max_val) max_val = scaled;
    }

    double sum_exp = 0.0;
    for (size_t c = 0; c < num_classes; ++c) {
        double exp_val = std::exp(static_cast<double>(sim_row[c] / tau - max_val));
        out_probs[c] = static_cast<float>(exp_val);
        sum_exp += exp_val;
    }

    float inv_sum = static_cast<float>(1.0 / (sum_exp > 0.0 ? sum_exp : 1.0));
    for (size_t c = 0; c < num_classes; ++c) {
        out_probs[c] *= inv_sum;
    }
}

/**
 * @brief Finds top-K indices and scores from an array of size n.
 */
inline void top_k_indices(const float* scores, size_t n, size_t k,
                          size_t* out_indices, float* out_scores) {
    if (!scores || !out_indices || !out_scores || n == 0 || k == 0) return;
    size_t actual_k = std::min(k, n);

    std::vector<size_t> indices(n);
    for (size_t i = 0; i < n; ++i) indices[i] = i;

    std::partial_sort(indices.begin(), indices.begin() + actual_k, indices.end(),
                      [&](size_t a, size_t b) { return scores[a] > scores[b]; });

    for (size_t i = 0; i < actual_k; ++i) {
        out_indices[i] = indices[i];
        out_scores[i] = scores[indices[i]];
    }
}

} // namespace stv::nn::vision_language
