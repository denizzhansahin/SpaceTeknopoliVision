#pragma once

#include "stv/geometry3d/se3.hpp"
#include "stv/vision/contracts/spatial_contracts.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <string>
#include <algorithm>

namespace stv::slam {

/**
 * @brief Node in SE(3) pose graph representing a keyframe camera pose in world frame.
 */
struct PoseGraphNode {
    uint64_t node_id{0};
    uint64_t keyframe_id{0};
    stv::geometry3d::SE3 pose{stv::geometry3d::SE3::identity()};
    stv::geometry3d::SE3 initial_pose{stv::geometry3d::SE3::identity()};
    bool is_fixed{false}; // Anchor node (e.g. Node 0 fixed to lock gauge freedom)
    int64_t timestamp_ns{0};
};

/**
 * @brief Relative 6-DoF constraint edge between two pose graph nodes with information matrix.
 */
struct PoseGraphEdge {
    uint64_t edge_id{0};
    uint64_t from_node{0};
    uint64_t to_node{0};
    stv::geometry3d::SE3 relative_pose{stv::geometry3d::SE3::identity()}; // Z_ij
    std::array<float, 36> information_matrix{}; // 6x6 row-major inverse covariance
    bool is_loop_closure{false};
    bool is_active{true};
    float chi2_error{0.0f};
    float robust_weight{1.0f};
};

/**
 * @brief Candidate loop closure pair detected by appearance descriptor similarity.
 */
struct LoopCandidate {
    uint64_t source_node{0};
    uint64_t target_node{0};
    float similarity_score{0.0f};
    stv::geometry3d::SE3 relative_pose{stv::geometry3d::SE3::identity()};
    uint32_t inlier_count{0};
    bool is_verified{false};
    bool is_ambiguous{false}; // SPAT-T015 lookalike margin trigger
};

/**
 * @brief Configuration parameters for non-linear SE(3) pose graph optimizer.
 */
struct OptimizerConfig {
    uint32_t max_iterations{20};
    float convergence_eps{1e-5f};
    float huber_k{1.0f};
    float max_chi2_gate{25.0f}; // SPAT-T015 graph consistency gate
    float initial_lambda{1e-3f};
};

/**
 * @brief Diagnostic telemetry report emitted by the pose graph optimizer.
 */
struct OptimizationReport {
    float initial_chi2{0.0f};
    float final_chi2{0.0f};
    uint32_t iterations{0};
    bool converged{false};
    uint32_t active_edges{0};
    uint32_t rejected_loops{0};
};

/**
 * @brief Graph of SE(3) camera poses and spatial relative constraints.
 */
class PoseGraph {
public:
    PoseGraph() = default;

    /**
     * @brief Adds a new pose node to the graph.
     */
    uint64_t add_node(
        uint64_t keyframe_id,
        const stv::geometry3d::SE3& pose,
        bool is_fixed = false,
        int64_t timestamp_ns = 0
    ) noexcept;

    /**
     * @brief Adds an odometry or loop closure edge between two existing nodes.
     * If info_matrix is null, an isotropic diagonal information matrix is assigned.
     */
    uint64_t add_edge(
        uint64_t from_node,
        uint64_t to_node,
        const stv::geometry3d::SE3& relative_pose,
        const float* info_matrix = nullptr,
        bool is_loop_closure = false
    ) noexcept;

    /**
     * @brief Activates or deactivates an edge (for rollback / suspicious loop isolation).
     */
    void set_edge_active(uint64_t edge_id, bool active) noexcept;

    [[nodiscard]] const PoseGraphNode* node(uint64_t node_id) const noexcept;
    [[nodiscard]] PoseGraphNode* mutable_node(uint64_t node_id) noexcept;

    [[nodiscard]] const std::vector<PoseGraphNode>& nodes() const noexcept { return nodes_; }
    [[nodiscard]] const std::vector<PoseGraphEdge>& edges() const noexcept { return edges_; }

    /**
     * @brief Computes 6D residual vector r = Log(Z_ij^-1 * (T_i^-1 * T_j)) and chi2 error.
     */
    float compute_edge_residual(
        const PoseGraphEdge& edge,
        float out_residual_6d[6]
    ) const noexcept;

    /**
     * @brief Evaluates total chi2 objective across all active edges.
     */
    [[nodiscard]] float compute_total_chi2() const noexcept;

    /**
     * @brief Executes robust Levenberg-Marquardt optimization over SE(3).
     */
    OptimizationReport optimize(const OptimizerConfig& config = {}) noexcept;

    /**
     * @brief Returns correction delta Delta T = T_new * T_initial^-1 for a given node.
     */
    [[nodiscard]] stv::geometry3d::SE3 get_correction_delta(uint64_t node_id) const noexcept;

    /**
     * @brief Clears all nodes and edges.
     */
    void clear() noexcept;

private:
    std::vector<PoseGraphNode> nodes_{};
    std::vector<PoseGraphEdge> edges_{};
    std::unordered_map<uint64_t, size_t> node_id_to_index_{};
    std::unordered_map<uint64_t, size_t> edge_id_to_index_{};
    uint64_t next_edge_id_{1};
};

/**
 * @brief Appearance-based loop detector with SPAT-T015 lookalike and graph consistency gates.
 */
class LoopDetector {
public:
    explicit LoopDetector(size_t /*descriptor_dim*/ = 128) noexcept {}

    /**
     * @brief Registers an L2-normalized keyframe appearance descriptor.
     */
    void add_descriptor(
        uint64_t node_id,
        const float* descriptor,
        size_t dim
    ) noexcept;

    /**
     * @brief Searches for loop closure candidates satisfying temporal gap and ambiguity margin.
     * If two top candidates are within ambiguity_margin, marks candidate as ambiguous (SPAT-T015).
     */
    [[nodiscard]] std::vector<LoopCandidate> detect_candidates(
        uint64_t query_node,
        uint32_t min_temporal_gap = 5,
        float min_similarity = 0.70f,
        float ambiguity_margin = 0.08f
    ) const noexcept;

    /**
     * @brief Verifies candidate pair with 3D point correspondence alignment (Kabsch/RANSAC).
     */
    [[nodiscard]] static bool verify_point_cloud_alignment(
        const float* src_pts_xyz,
        const float* dst_pts_xyz,
        size_t n_pts,
        float max_point_dist_m,
        uint32_t min_inliers,
        stv::geometry3d::SE3& out_relative_pose,
        uint32_t& out_inlier_count
    ) noexcept;

    void clear() noexcept {
        node_descriptors_.clear();
    }

private:
    struct StoredDescriptor {
        uint64_t node_id{0};
        std::vector<float> vec{};
    };
    std::vector<StoredDescriptor> node_descriptors_{};
};

} // namespace stv::slam
