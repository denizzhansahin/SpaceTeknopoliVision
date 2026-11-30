// core_cpp/include/stv/training/hungarian_matcher.hpp
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <algorithm>
#include <utility>

namespace stv::training {

struct MatchResult {
    std::vector<int64_t> query_indices; // Matched query indices [M] in [0 .. Q-1]
    std::vector<int64_t> gt_indices;    // Corresponding ground-truth indices [M] in [0 .. M-1]
};

struct MatcherWeights {
    float cost_class = 2.0f;
    float cost_bbox  = 5.0f;
    float cost_giou  = 2.0f;
    float cost_dice  = 2.0f;
    float focal_alpha = 0.25f;
    float focal_gamma = 2.0f;
};

/**
 * @brief Rectangular Jonker-Volgenant (LAPJV) O(M^2 * Q) Shortest Augmenting Path Solver.
 * 
 * Directly operates on rectangular cost matrix of dimensions [Q x M] where Q >= M.
 * Uses dual linear programming variables (u, v) and Dijkstra search.
 * 
 * @param cost_matrix Flattened row-major matrix of size [num_queries x num_gts]
 * @param num_queries Number of prediction queries Q (rows)
 * @param num_gts Number of ground-truth targets M (columns)
 * @return MatchResult with optimal one-to-one pairs
 */
inline MatchResult solve_rectangular_jonker_volgenant(
    const float* __restrict cost_matrix,
    int64_t num_queries,
    int64_t num_gts
) noexcept {
    MatchResult result;
    if (num_gts <= 0 || num_queries <= 0) return result;

    const int64_t Q = num_queries;
    const int64_t M = num_gts;
    constexpr float INF = std::numeric_limits<float>::infinity();

    // Buffer Reuse: thread-local scratchpad ile her görselde 8 heap vektörü tahsisatını önle
    struct JonkerVolgenantScratch {
        std::vector<float> u;
        std::vector<float> v;
        std::vector<int64_t> col_to_row;
        std::vector<int64_t> row_to_col;
        std::vector<float> min_dist;
        std::vector<int64_t> prev_col;
        std::vector<uint8_t> visited_row;
        std::vector<int64_t> visited_list;
    };
    static thread_local JonkerVolgenantScratch scratch;

    // Dual variables and assignment tables (assign ile kapasite korunarak sıfır tahsisat)
    scratch.u.assign(M, 0.0f);
    scratch.v.assign(Q, 0.0f);
    scratch.col_to_row.assign(M, -1);
    scratch.row_to_col.assign(Q, -1);

    // Working buffers for Dijkstra augmenting path search
    scratch.min_dist.assign(Q, INF);
    scratch.prev_col.assign(Q, -1);
    scratch.visited_row.assign(Q, 0);
    scratch.visited_list.clear();
    scratch.visited_list.reserve(Q);

    auto& u = scratch.u;
    auto& v = scratch.v;
    auto& col_to_row = scratch.col_to_row;
    auto& row_to_col = scratch.row_to_col;
    auto& min_dist = scratch.min_dist;
    auto& prev_col = scratch.prev_col;
    auto& visited_row = scratch.visited_row;
    auto& visited_list = scratch.visited_list;

    // For each ground-truth object j = 0 .. M-1, find shortest augmenting path
    for (int64_t j_free = 0; j_free < M; ++j_free) {
        std::fill(min_dist.begin(), min_dist.end(), INF);
        std::fill(visited_row.begin(), visited_row.end(), 0);
        visited_list.clear();

        // Initialize: compute reduced costs from j_free to all Q rows
        float min_val = INF;
        int64_t best_i = -1;
        for (int64_t i = 0; i < Q; ++i) {
            const float reduced_c = cost_matrix[i * M + j_free] - u[j_free] - v[i];
            min_dist[i] = reduced_c;
            prev_col[i] = j_free;
            if (reduced_c < min_val) {
                min_val = reduced_c;
                best_i = i;
            }
        }

        int64_t sink_row = -1;
        // Dijkstra search until an unassigned query row is reached
        while (sink_row == -1) {
            if (best_i == -1) break; // Numerical safety guard

            visited_row[best_i] = 1;
            visited_list.push_back(best_i);

            const int64_t j_curr = row_to_col[best_i];
            if (j_curr == -1) {
                sink_row = best_i; // Augmenting path found!
                break;
            }

            // Relax unvisited rows via j_curr
            const float base_dist = min_val;
            min_val = INF;
            int64_t next_best_i = -1;

            for (int64_t i = 0; i < Q; ++i) {
                if (visited_row[i]) continue;
                const float reduced_edge = cost_matrix[i * M + j_curr] - u[j_curr] - v[i];
                const float new_dist = base_dist + reduced_edge;
                if (new_dist < min_dist[i]) {
                    min_dist[i] = new_dist;
                    prev_col[i] = j_curr;
                }
                if (min_dist[i] < min_val) {
                    min_val = min_dist[i];
                    next_best_i = i;
                }
            }
            best_i = next_best_i;
        }

        if (sink_row == -1) continue;

        // Complementary slackness dual variable updates
        const float terminal_dist = min_dist[sink_row];
        u[j_free] += terminal_dist;
        for (int64_t i_vis : visited_list) {
            if (i_vis == sink_row) continue;
            const float delta = min_dist[i_vis] - terminal_dist;
            v[i_vis] += delta;
            const int64_t j_assigned = row_to_col[i_vis];
            if (j_assigned != -1) {
                u[j_assigned] -= delta;
            }
        }

        // Augmenting path backtracking
        int64_t curr_r = sink_row;
        while (curr_r != -1) {
            const int64_t curr_c = prev_col[curr_r];
            const int64_t prev_r = col_to_row[curr_c];
            row_to_col[curr_r] = curr_c;
            col_to_row[curr_c] = curr_r;
            curr_r = (curr_c == j_free) ? -1 : prev_r;
        }
    }

    result.query_indices.reserve(M);
    result.gt_indices.reserve(M);
    for (int64_t j = 0; j < M; ++j) {
        if (col_to_row[j] >= 0) {
            result.query_indices.push_back(col_to_row[j]);
            result.gt_indices.push_back(j);
        }
    }
    return result;
}

/**
 * @brief Batch Parallel Hungarian Matching for Detection.
 */
inline std::vector<MatchResult> compute_batch_hungarian_matching_f32(
    const float* __restrict pred_probs,
    const float* __restrict pred_boxes,
    const std::vector<std::vector<int64_t>>& gt_classes_batch,
    const std::vector<std::vector<float>>& gt_boxes_batch,
    int64_t B,
    int64_t Q,
    int64_t num_classes,
    const MatcherWeights& weights = MatcherWeights{}
) noexcept {
    std::vector<MatchResult> batch_results(B);

    for (int64_t b = 0; b < B; ++b) {
        const auto& gt_classes = gt_classes_batch[b];
        const auto& gt_boxes = gt_boxes_batch[b];
        const int64_t M = static_cast<int64_t>(gt_classes.size());
        if (M == 0) continue;

        std::vector<float> cost_mat(Q * M, 0.0f);
        const float* p_prob_b = pred_probs + b * Q * num_classes;
        const float* p_box_b  = pred_boxes + b * Q * 4;

        for (int64_t i = 0; i < Q; ++i) {
            const float* prob_i = p_prob_b + i * num_classes;
            const float p_xc = p_box_b[i * 4 + 0];
            const float p_yc = p_box_b[i * 4 + 1];
            const float p_w  = p_box_b[i * 4 + 2];
            const float p_h  = p_box_b[i * 4 + 3];

            const float px1 = p_xc - 0.5f * p_w, py1 = p_yc - 0.5f * p_h;
            const float px2 = p_xc + 0.5f * p_w, py2 = p_yc + 0.5f * p_h;
            const float p_area = std::max(0.0f, p_w) * std::max(0.0f, p_h);

            for (int64_t j = 0; j < M; ++j) {
                const int64_t target_c = gt_classes[j];
                const float p = std::clamp(prob_i[target_c], 1e-6f, 1.0f - 1e-6f);

                // A) Focal Classification Cost
                const float pos_cost = -weights.focal_alpha * std::pow(1.0f - p, weights.focal_gamma) * std::log(p);
                const float neg_cost = -(1.0f - weights.focal_alpha) * std::pow(p, weights.focal_gamma) * std::log(1.0f - p);
                const float c_cls = pos_cost - neg_cost;

                // B) L1 Box Cost
                const float g_xc = gt_boxes[j * 4 + 0];
                const float g_yc = gt_boxes[j * 4 + 1];
                const float g_w  = gt_boxes[j * 4 + 2];
                const float g_h  = gt_boxes[j * 4 + 3];
                const float c_l1 = std::abs(p_xc - g_xc) + std::abs(p_yc - g_yc)
                                 + std::abs(p_w - g_w)   + std::abs(p_h - g_h);

                // C) GIoU Box Cost
                const float gx1 = g_xc - 0.5f * g_w, gy1 = g_yc - 0.5f * g_h;
                const float gx2 = g_xc + 0.5f * g_w, gy2 = g_yc + 0.5f * g_h;
                const float g_area = std::max(0.0f, g_w) * std::max(0.0f, g_h);

                const float inter_w = std::max(0.0f, std::min(px2, gx2) - std::max(px1, gx1));
                const float inter_h = std::max(0.0f, std::min(py2, gy2) - std::max(py1, gy1));
                const float inter_area = inter_w * inter_h;
                const float union_area = p_area + g_area - inter_area + 1e-6f;
                const float iou = inter_area / union_area;

                const float enc_w = std::max(0.0f, std::max(px2, gx2) - std::min(px1, gx1));
                const float enc_h = std::max(0.0f, std::max(py2, gy2) - std::min(py1, gy1));
                const float enc_area = enc_w * enc_h + 1e-6f;
                const float giou = iou - (enc_area - union_area) / enc_area;
                const float c_giou = 1.0f - giou;

                cost_mat[i * M + j] = weights.cost_class * c_cls
                                    + weights.cost_bbox  * c_l1
                                    + weights.cost_giou  * c_giou;
            }
        }
        batch_results[b] = solve_rectangular_jonker_volgenant(cost_mat.data(), Q, M);
    }
    return batch_results;
}

} // namespace stv::training
