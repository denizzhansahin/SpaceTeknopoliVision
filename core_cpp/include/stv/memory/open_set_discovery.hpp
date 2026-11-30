#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

namespace stv::memory {

struct ObjectnessQualityCpp {
    bool is_valid{false};
    float area_pixels{0.0f};
    float contrast_variance{0.0f};
    float edge_sharpness{0.0f};
    float composite_score{0.0f};
};

struct NoveltyResultCpp {
    float novelty_score{1.0f}; // 1.0 - max_similarity
    int32_t nearest_prototype_idx{-1};
    float max_similarity{0.0f};
    bool is_unknown_candidate{false};
};

struct ClusterAffinityResultCpp {
    float spatial_distance{0.0f};
    float cosine_distance{0.0f};
    float composite_distance{0.0f};
    bool should_merge{false};
    bool ambiguous{false};
};

// Zero-heap, deterministic validation & similarity kernels
ObjectnessQualityCpp evaluate_objectness_quality(
    float area,
    float contrast_var,
    float edge_score,
    float min_area = 100.0f,
    float min_contrast = 0.05f,
    float min_edge = 0.08f
);

NoveltyResultCpp compute_prototype_novelty(
    const float* embedding,
    size_t dim,
    const float* prototypes, // Row-major: num_prototypes x dim
    size_t num_prototypes,
    float novelty_threshold = 0.40f
);

ClusterAffinityResultCpp compute_cluster_affinity(
    const float* pos_a, // 3D (x, y, z)
    const float* pos_b, // 3D (x, y, z)
    const float* emb_a,
    const float* emb_b,
    size_t dim,
    float max_spatial_dist = 0.30f,
    float max_cosine_dist = 0.25f,
    float ambiguity_margin = 0.05f
);

} // namespace stv::memory
