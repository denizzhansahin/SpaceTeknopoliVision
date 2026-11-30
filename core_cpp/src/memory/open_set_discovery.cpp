#include "stv/memory/open_set_discovery.hpp"
#include <cmath>
#include <algorithm>

namespace stv::memory {

ObjectnessQualityCpp evaluate_objectness_quality(
    float area,
    float contrast_var,
    float edge_score,
    float min_area,
    float min_contrast,
    float min_edge
) {
    ObjectnessQualityCpp q;
    q.area_pixels = area;
    q.contrast_variance = contrast_var;
    q.edge_sharpness = edge_score;

    float norm_area = std::clamp(area / 500.0f, 0.0f, 1.0f);
    float norm_contrast = std::clamp(contrast_var / 0.25f, 0.0f, 1.0f);
    float norm_edge = std::clamp(edge_score / 0.25f, 0.0f, 1.0f);

    q.composite_score = 0.4f * norm_contrast + 0.4f * norm_edge + 0.2f * norm_area;
    q.is_valid = (area >= min_area) && (contrast_var >= min_contrast) && (edge_score >= min_edge);
    return q;
}

NoveltyResultCpp compute_prototype_novelty(
    const float* embedding,
    size_t dim,
    const float* prototypes,
    size_t num_prototypes,
    float novelty_threshold
) {
    NoveltyResultCpp res;
    if (embedding == nullptr || prototypes == nullptr || dim == 0 || num_prototypes == 0) {
        res.novelty_score = 1.0f;
        res.max_similarity = 0.0f;
        res.is_unknown_candidate = true;
        return res;
    }

    float emb_norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        emb_norm_sq += embedding[i] * embedding[i];
    }
    float emb_norm = std::sqrt(emb_norm_sq);

    float max_sim = -1.0f;
    int32_t best_idx = -1;

    for (size_t k = 0; k < num_prototypes; ++k) {
        const float* proto = prototypes + (k * dim);
        float dot = 0.0f;
        float proto_norm_sq = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            dot += embedding[i] * proto[i];
            proto_norm_sq += proto[i] * proto[i];
        }
        float proto_norm = std::sqrt(proto_norm_sq);
        float denom = (emb_norm * proto_norm) + 1e-8f;
        float sim = dot / denom;

        if (sim > max_sim) {
            max_sim = sim;
            best_idx = static_cast<int32_t>(k);
        }
    }

    res.max_similarity = std::clamp(max_sim, 0.0f, 1.0f);
    res.nearest_prototype_idx = best_idx;
    res.novelty_score = 1.0f - res.max_similarity;
    res.is_unknown_candidate = (res.novelty_score >= novelty_threshold);
    return res;
}

ClusterAffinityResultCpp compute_cluster_affinity(
    const float* pos_a,
    const float* pos_b,
    const float* emb_a,
    const float* emb_b,
    size_t dim,
    float max_spatial_dist,
    float max_cosine_dist,
    float ambiguity_margin
) {
    ClusterAffinityResultCpp res;
    if (!pos_a || !pos_b || !emb_a || !emb_b || dim == 0) {
        res.should_merge = false;
        return res;
    }

    // 3D Euclidean distance
    float dx = pos_a[0] - pos_b[0];
    float dy = pos_a[1] - pos_b[1];
    float dz = pos_a[2] - pos_b[2];
    res.spatial_distance = std::sqrt(dx * dx + dy * dy + dz * dz);

    // Cosine distance
    float dot = 0.0f;
    float norm_a_sq = 0.0f;
    float norm_b_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot += emb_a[i] * emb_b[i];
        norm_a_sq += emb_a[i] * emb_a[i];
        norm_b_sq += emb_b[i] * emb_b[i];
    }
    float norm_a = std::sqrt(norm_a_sq);
    float norm_b = std::sqrt(norm_b_sq);
    float sim = dot / ((norm_a * norm_b) + 1e-8f);
    sim = std::clamp(sim, -1.0f, 1.0f);
    res.cosine_distance = 1.0f - sim;

    float norm_spatial = res.spatial_distance / (max_spatial_dist > 1e-6f ? max_spatial_dist : 0.30f);
    float norm_cosine = res.cosine_distance / (max_cosine_dist > 1e-6f ? max_cosine_dist : 0.25f);
    res.composite_distance = 0.5f * norm_spatial + 0.5f * norm_cosine;

    bool spatial_ok = (res.spatial_distance <= max_spatial_dist);
    bool cosine_ok = (res.cosine_distance <= max_cosine_dist);

    if (spatial_ok && cosine_ok) {
        // Check if on boundary of ambiguity
        if (norm_spatial > (1.0f - ambiguity_margin) || norm_cosine > (1.0f - ambiguity_margin)) {
            res.ambiguous = true;
            res.should_merge = false;
        } else {
            res.ambiguous = false;
            res.should_merge = true;
        }
    } else {
        res.ambiguous = false;
        res.should_merge = false;
    }

    return res;
}

} // namespace stv::memory
