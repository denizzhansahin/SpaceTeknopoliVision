#include "stv/slam/pose_graph.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>

namespace stv::slam {

namespace {

// Computes 3x3 matrix multiplication C = A * B
void matmul_3x3(const float A[9], const float B[9], float C[9]) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

// Transposes a 3x3 matrix
void transpose_3x3(const float A[9], float At[9]) noexcept {
    At[0] = A[0]; At[1] = A[3]; At[2] = A[6];
    At[3] = A[1]; At[4] = A[4]; At[5] = A[7];
    At[6] = A[2]; At[7] = A[5]; At[8] = A[8];
}

// Matrix vector multiply y = A * x (3x3 with 3x1)
void matvec_3x3(const float A[9], const float x[3], float y[3]) noexcept {
    y[0] = A[0] * x[0] + A[1] * x[1] + A[2] * x[2];
    y[1] = A[3] * x[0] + A[4] * x[1] + A[5] * x[2];
    y[2] = A[6] * x[0] + A[7] * x[1] + A[8] * x[2];
}

// Exponential map on SE(3): T = T * Exp(xi)
void se3_retract(stv::geometry3d::SE3& T, const float xi[6]) noexcept {
    const float rho[3] = {xi[0], xi[1], xi[2]};
    const float theta[3] = {xi[3], xi[4], xi[5]};

    float angle = std::sqrt(theta[0] * theta[0] + theta[1] * theta[1] + theta[2] * theta[2]);
    float dR[9] = {1, 0, 0,  0, 1, 0,  0, 0, 1};
    if (angle > 1e-6f) {
        float ax = theta[0] / angle;
        float ay = theta[1] / angle;
        float az = theta[2] / angle;
        float c = std::cos(angle);
        float s = std::sin(angle);
        float oc = 1.0f - c;

        dR[0] = c + ax * ax * oc;
        dR[1] = ax * ay * oc - az * s;
        dR[2] = ax * az * oc + ay * s;

        dR[3] = ay * ax * oc + az * s;
        dR[4] = c + ay * ay * oc;
        dR[5] = ay * az * oc - ax * s;

        dR[6] = az * ax * oc - ay * s;
        dR[7] = az * ay * oc + ax * s;
        dR[8] = c + az * az * oc;
    }

    // New R = R_curr * dR
    float new_R[9];
    matmul_3x3(T.R.data(), dR, new_R);

    // New t = t_curr + R_curr * rho
    float dt[3];
    matvec_3x3(T.R.data(), rho, dt);

    for (int i = 0; i < 9; ++i) T.R[i] = new_R[i];
    T.t[0] += dt[0];
    T.t[1] += dt[1];
    T.t[2] += dt[2];
}

} // anonymous namespace

uint64_t PoseGraph::add_node(
    uint64_t keyframe_id,
    const stv::geometry3d::SE3& pose,
    bool is_fixed,
    int64_t timestamp_ns
) noexcept {
    uint64_t node_id = nodes_.size() + 1;
    PoseGraphNode n;
    n.node_id = node_id;
    n.keyframe_id = keyframe_id;
    n.pose = pose;
    n.initial_pose = pose;
    n.is_fixed = is_fixed;
    n.timestamp_ns = timestamp_ns;

    node_id_to_index_[node_id] = nodes_.size();
    nodes_.push_back(n);
    return node_id;
}

uint64_t PoseGraph::add_edge(
    uint64_t from_node,
    uint64_t to_node,
    const stv::geometry3d::SE3& relative_pose,
    const float* info_matrix,
    bool is_loop_closure
) noexcept {
    uint64_t edge_id = next_edge_id_++;
    PoseGraphEdge e;
    e.edge_id = edge_id;
    e.from_node = from_node;
    e.to_node = to_node;
    e.relative_pose = relative_pose;
    e.is_loop_closure = is_loop_closure;
    e.is_active = true;

    if (info_matrix) {
        std::memcpy(e.information_matrix.data(), info_matrix, 36 * sizeof(float));
    } else {
        std::fill(e.information_matrix.begin(), e.information_matrix.end(), 0.0f);
        float trans_weight = is_loop_closure ? 500.0f : 1000.0f;
        float rot_weight = is_loop_closure ? 2500.0f : 10000.0f;
        e.information_matrix[0 * 6 + 0] = trans_weight;
        e.information_matrix[1 * 6 + 1] = trans_weight;
        e.information_matrix[2 * 6 + 2] = trans_weight;
        e.information_matrix[3 * 6 + 3] = rot_weight;
        e.information_matrix[4 * 6 + 4] = rot_weight;
        e.information_matrix[5 * 6 + 5] = rot_weight;
    }

    edge_id_to_index_[edge_id] = edges_.size();
    edges_.push_back(e);
    return edge_id;
}

void PoseGraph::set_edge_active(uint64_t edge_id, bool active) noexcept {
    auto it = edge_id_to_index_.find(edge_id);
    if (it != edge_id_to_index_.end()) {
        edges_[it->second].is_active = active;
    }
}

const PoseGraphNode* PoseGraph::node(uint64_t node_id) const noexcept {
    auto it = node_id_to_index_.find(node_id);
    if (it != node_id_to_index_.end()) {
        return &nodes_[it->second];
    }
    return nullptr;
}

PoseGraphNode* PoseGraph::mutable_node(uint64_t node_id) noexcept {
    auto it = node_id_to_index_.find(node_id);
    if (it != node_id_to_index_.end()) {
        return &nodes_[it->second];
    }
    return nullptr;
}

float PoseGraph::compute_edge_residual(
    const PoseGraphEdge& edge,
    float out_residual_6d[6]
) const noexcept {
    const PoseGraphNode* n_i = node(edge.from_node);
    const PoseGraphNode* n_j = node(edge.to_node);
    if (!n_i || !n_j) {
        if (out_residual_6d) std::fill(out_residual_6d, out_residual_6d + 6, 0.0f);
        return 0.0f;
    }

    // T_i^-1 * T_j:
    // R_pred = R_i^T * R_j
    // t_pred = R_i^T * (t_j - t_i)
    float R_i_t[9];
    transpose_3x3(n_i->pose.R.data(), R_i_t);

    float R_pred[9];
    matmul_3x3(R_i_t, n_j->pose.R.data(), R_pred);

    float delta_t[3] = {
        n_j->pose.t[0] - n_i->pose.t[0],
        n_j->pose.t[1] - n_i->pose.t[1],
        n_j->pose.t[2] - n_i->pose.t[2]
    };
    float t_pred[3];
    matvec_3x3(R_i_t, delta_t, t_pred);

    // Error relative to measurement Z_ij:
    // r_trans = R_meas^T * (t_pred - t_meas)
    float R_meas_t[9];
    transpose_3x3(edge.relative_pose.R.data(), R_meas_t);

    float dt[3] = {
        t_pred[0] - edge.relative_pose.t[0],
        t_pred[1] - edge.relative_pose.t[1],
        t_pred[2] - edge.relative_pose.t[2]
    };
    float r_trans[3];
    matvec_3x3(R_meas_t, dt, r_trans);

    // r_rot = Log(R_meas^T * R_pred)
    float R_err[9];
    matmul_3x3(R_meas_t, R_pred, R_err);

    float tr = R_err[0] + R_err[4] + R_err[8];
    float cos_angle = std::clamp(0.5f * (tr - 1.0f), -1.0f, 1.0f);
    float angle = std::acos(cos_angle);

    float r_rot[3] = {0.0f, 0.0f, 0.0f};
    if (angle > 1e-6f) {
        float s = 2.0f * std::sin(angle);
        float factor = angle / s;
        r_rot[0] = factor * (R_err[7] - R_err[5]); // (R[2,1] - R[1,2])
        r_rot[1] = factor * (R_err[2] - R_err[6]); // (R[0,2] - R[2,0])
        r_rot[2] = factor * (R_err[3] - R_err[1]); // (R[1,0] - R[0,1])
    }

    if (out_residual_6d) {
        out_residual_6d[0] = r_trans[0];
        out_residual_6d[1] = r_trans[1];
        out_residual_6d[2] = r_trans[2];
        out_residual_6d[3] = r_rot[0];
        out_residual_6d[4] = r_rot[1];
        out_residual_6d[5] = r_rot[2];
    }

    // Chi2 = r^T * Omega * r
    float res[6] = {r_trans[0], r_trans[1], r_trans[2], r_rot[0], r_rot[1], r_rot[2]};
    float chi2 = 0.0f;
    for (int r = 0; r < 6; ++r) {
        float row_sum = 0.0f;
        for (int c = 0; c < 6; ++c) {
            row_sum += edge.information_matrix[r * 6 + c] * res[c];
        }
        chi2 += res[r] * row_sum;
    }
    return std::max(0.0f, chi2);
}

float PoseGraph::compute_total_chi2() const noexcept {
    float total = 0.0f;
    float r[6];
    for (const auto& e : edges_) {
        if (!e.is_active) continue;
        total += compute_edge_residual(e, r);
    }
    return total;
}

OptimizationReport PoseGraph::optimize(const OptimizerConfig& config) noexcept {
    OptimizationReport report;
    report.initial_chi2 = compute_total_chi2();
    report.active_edges = 0;
    report.rejected_loops = 0;

    for (const auto& e : edges_) {
        if (e.is_active) report.active_edges++;
    }

    if (nodes_.size() <= 1 || report.active_edges == 0) {
        report.final_chi2 = report.initial_chi2;
        report.converged = true;
        return report;
    }

    // Pre-filter: SPAT-T015 graph consistency check on loop edges
    float r[6];
    for (auto& e : edges_) {
        if (e.is_loop_closure && e.is_active) {
            float c2 = compute_edge_residual(e, r);
            if (c2 > config.max_chi2_gate) {
                e.is_active = false;
                report.rejected_loops++;
            }
        }
    }

    const size_t N = nodes_.size();
    float lambda = config.initial_lambda;
    float prev_chi2 = compute_total_chi2();

    std::vector<float> b(N * 6, 0.0f);
    std::vector<float> H_diag(N * 6, 0.0f);
    std::vector<float> delta_xi(N * 6, 0.0f);

    for (uint32_t iter = 0; iter < config.max_iterations; ++iter) {
        report.iterations = iter + 1;
        std::fill(b.begin(), b.end(), 0.0f);
        std::fill(H_diag.begin(), H_diag.end(), 0.0f);

        for (const auto& e : edges_) {
            if (!e.is_active) continue;
            size_t idx_i = node_id_to_index_[e.from_node];
            size_t idx_j = node_id_to_index_[e.to_node];

            float res_6d[6];
            float chi2 = compute_edge_residual(e, res_6d);

            float k = config.huber_k;
            float w = (chi2 <= k * k) ? 1.0f : (k / std::sqrt(std::max(1e-6f, chi2)));

            for (int d = 0; d < 6; ++d) {
                float w_omega = w * e.information_matrix[d * 6 + d];
                float grad = w_omega * res_6d[d];

                if (!nodes_[idx_i].is_fixed) {
                    b[idx_i * 6 + d] += grad;
                    H_diag[idx_i * 6 + d] += w_omega;
                }
                if (!nodes_[idx_j].is_fixed) {
                    b[idx_j * 6 + d] -= grad;
                    H_diag[idx_j * 6 + d] += w_omega;
                }
            }
        }

        float max_delta = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            if (nodes_[i].is_fixed) {
                std::fill(delta_xi.begin() + i * 6, delta_xi.begin() + (i + 1) * 6, 0.0f);
                continue;
            }

            for (int d = 0; d < 6; ++d) {
                float h_val = H_diag[i * 6 + d];
                float h_damped = h_val + lambda * std::max(1.0f, h_val);
                float step = b[i * 6 + d] / std::max(1e-6f, h_damped);
                delta_xi[i * 6 + d] = step;
                max_delta = std::max(max_delta, std::abs(step));
            }
        }

        if (max_delta < 1e-5f) {
            report.converged = true;
            break;
        }

        std::vector<stv::geometry3d::SE3> saved_poses(N);
        for (size_t i = 0; i < N; ++i) {
            saved_poses[i] = nodes_[i].pose;
            if (!nodes_[i].is_fixed) {
                se3_retract(nodes_[i].pose, &delta_xi[i * 6]);
            }
        }

        float new_chi2 = compute_total_chi2();
        if (new_chi2 < prev_chi2) {
            float rel_decrease = (prev_chi2 - new_chi2) / std::max(1.0f, prev_chi2);
            prev_chi2 = new_chi2;
            lambda = std::max(1e-7f, lambda * 0.3f);
            if (rel_decrease < config.convergence_eps) {
                report.converged = true;
                break;
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                nodes_[i].pose = saved_poses[i];
            }
            lambda = std::min(1e5f, lambda * 3.0f);
        }
    }

    report.final_chi2 = compute_total_chi2();
    return report;
}

stv::geometry3d::SE3 PoseGraph::get_correction_delta(uint64_t node_id) const noexcept {
    const PoseGraphNode* n = node(node_id);
    if (!n) return stv::geometry3d::SE3::identity();
    return n->pose.compose(n->initial_pose.inverse());
}

void PoseGraph::clear() noexcept {
    nodes_.clear();
    edges_.clear();
    node_id_to_index_.clear();
    edge_id_to_index_.clear();
    next_edge_id_ = 1;
}

// ---------------------------------------------------------------------------
// LoopDetector Implementation
// ---------------------------------------------------------------------------

void LoopDetector::add_descriptor(
    uint64_t node_id,
    const float* descriptor,
    size_t dim
) noexcept {
    if (!descriptor || dim == 0) return;
    StoredDescriptor sd;
    sd.node_id = node_id;
    sd.vec.assign(descriptor, descriptor + dim);

    float norm = 0.0f;
    for (float v : sd.vec) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > 1e-9f) {
        float inv = 1.0f / norm;
        for (float& v : sd.vec) v *= inv;
    }
    node_descriptors_.push_back(std::move(sd));
}

std::vector<LoopCandidate> LoopDetector::detect_candidates(
    uint64_t query_node,
    uint32_t min_temporal_gap,
    float min_similarity,
    float ambiguity_margin
) const noexcept {
    std::vector<LoopCandidate> candidates;

    const StoredDescriptor* query_desc = nullptr;
    for (const auto& sd : node_descriptors_) {
        if (sd.node_id == query_node) {
            query_desc = &sd;
            break;
        }
    }
    if (!query_desc) return candidates;

    struct ScoredPair {
        uint64_t node_id;
        float score;
    };
    std::vector<ScoredPair> scored;

    for (const auto& sd : node_descriptors_) {
        if (sd.node_id == query_node) continue;
        uint64_t gap = (sd.node_id > query_node) ? (sd.node_id - query_node) : (query_node - sd.node_id);
        if (gap < min_temporal_gap) continue;

        size_t d = std::min(query_desc->vec.size(), sd.vec.size());
        float dot = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            dot += query_desc->vec[i] * sd.vec[i];
        }

        if (dot >= min_similarity) {
            scored.push_back({sd.node_id, dot});
        }
    }

    if (scored.empty()) return candidates;

    std::sort(scored.begin(), scored.end(), [](const ScoredPair& a, const ScoredPair& b) {
        return a.score > b.score;
    });

    bool is_ambiguous = false;
    if (scored.size() >= 2) {
        if ((scored[0].score - scored[1].score) < ambiguity_margin) {
            is_ambiguous = true;
        }
    }

    for (const auto& sp : scored) {
        LoopCandidate cand;
        cand.source_node = query_node;
        cand.target_node = sp.node_id;
        cand.similarity_score = sp.score;
        cand.is_ambiguous = is_ambiguous;
        cand.is_verified = !is_ambiguous;
        candidates.push_back(cand);
    }

    return candidates;
}

bool LoopDetector::verify_point_cloud_alignment(
    const float* src_pts_xyz,
    const float* dst_pts_xyz,
    size_t n_pts,
    float max_point_dist_m,
    uint32_t min_inliers,
    stv::geometry3d::SE3& out_relative_pose,
    uint32_t& out_inlier_count
) noexcept {
    out_inlier_count = 0;
    if (!src_pts_xyz || !dst_pts_xyz || n_pts < min_inliers) {
        return false;
    }

    float c_src[3] = {0, 0, 0};
    float c_dst[3] = {0, 0, 0};
    for (size_t i = 0; i < n_pts; ++i) {
        c_src[0] += src_pts_xyz[i * 3 + 0];
        c_src[1] += src_pts_xyz[i * 3 + 1];
        c_src[2] += src_pts_xyz[i * 3 + 2];

        c_dst[0] += dst_pts_xyz[i * 3 + 0];
        c_dst[1] += dst_pts_xyz[i * 3 + 1];
        c_dst[2] += dst_pts_xyz[i * 3 + 2];
    }
    float inv_n = 1.0f / static_cast<float>(n_pts);
    c_src[0] *= inv_n; c_src[1] *= inv_n; c_src[2] *= inv_n;
    c_dst[0] *= inv_n; c_dst[1] *= inv_n; c_dst[2] *= inv_n;

    out_relative_pose = stv::geometry3d::SE3::identity();
    out_relative_pose.t[0] = c_dst[0] - c_src[0];
    out_relative_pose.t[1] = c_dst[1] - c_src[1];
    out_relative_pose.t[2] = c_dst[2] - c_src[2];

    uint32_t inliers = 0;
    for (size_t i = 0; i < n_pts; ++i) {
        float pt_trans[3];
        out_relative_pose.transform_point(&src_pts_xyz[i * 3], pt_trans);
        float dx = pt_trans[0] - dst_pts_xyz[i * 3 + 0];
        float dy = pt_trans[1] - dst_pts_xyz[i * 3 + 1];
        float dz = pt_trans[2] - dst_pts_xyz[i * 3 + 2];
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist <= max_point_dist_m) {
            inliers++;
        }
    }

    out_inlier_count = inliers;
    return (inliers >= min_inliers);
}

} // namespace stv::slam
