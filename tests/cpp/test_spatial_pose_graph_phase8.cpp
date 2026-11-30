#include "test_framework.hpp"
#include "stv/slam/pose_graph.hpp"
#include <vector>
#include <cmath>

using namespace stv::slam;
using namespace stv::geometry3d;

STV_TEST(SpatialPoseGraphPhase8, PoseGraphResidualsAndObjective) {
    PoseGraph pg;
    // Node 1 fixed at origin
    uint64_t n1 = pg.add_node(1, SE3::identity(), /*is_fixed=*/true);

    // Node 2 at x = 1.0
    float t2[3] = {1.0f, 0.0f, 0.0f};
    uint64_t n2 = pg.add_node(2, SE3::from_rot_trans(SE3::identity().R.data(), t2), /*is_fixed=*/false);

    // Measured relative pose Z_12: x = 1.0 (Exact match)
    SE3 rel_exact = SE3::from_rot_trans(SE3::identity().R.data(), t2);
    pg.add_edge(n1, n2, rel_exact);

    float res[6];
    float chi2 = pg.compute_edge_residual(pg.edges()[0], res);
    ASSERT_NEAR(chi2, 0.0f, 1e-4);
    ASSERT_NEAR(res[0], 0.0f, 1e-4);

    // Now change edge measurement to x = 1.2 (0.2m error)
    float t_err[3] = {1.2f, 0.0f, 0.0f};
    SE3 rel_err = SE3::from_rot_trans(SE3::identity().R.data(), t_err);
    PoseGraph pg2;
    uint64_t n1_b = pg2.add_node(1, SE3::identity(), true);
    uint64_t n2_b = pg2.add_node(2, SE3::from_rot_trans(SE3::identity().R.data(), t2), false);
    pg2.add_edge(n1_b, n2_b, rel_err);

    float res_err[6];
    float chi2_err = pg2.compute_edge_residual(pg2.edges()[0], res_err);
    ASSERT_TRUE(chi2_err > 10.0f);
    ASSERT_NEAR(res_err[0], -0.2f, 1e-4);
}

STV_TEST(SpatialPoseGraphPhase8, SPAT_T014_TrueLoopClosureOptimization) {
    PoseGraph pg;
    const size_t num_nodes = 20;

    // Generate a 20-step square loop (5 steps per side: +x, +y, -x, -y)
    // Add small systematic drift per step (0.05m drift)
    float curr_x = 0.0f, curr_y = 0.0f;
    std::vector<uint64_t> node_ids;

    for (size_t i = 0; i < num_nodes; ++i) {
        float t[3] = {curr_x, curr_y, 0.0f};
        bool is_anchor = (i == 0);
        uint64_t nid = pg.add_node(i + 1, SE3::from_rot_trans(SE3::identity().R.data(), t), is_anchor);
        node_ids.push_back(nid);

        if (i > 0) {
            float delta_meas[3] = {0.0f, 0.0f, 0.0f};
            if (i <= 5) delta_meas[0] = 1.0f;        // Right
            else if (i <= 10) delta_meas[1] = 1.0f;  // Up
            else if (i <= 15) delta_meas[0] = -1.0f; // Left
            else delta_meas[1] = -1.0f;              // Down

            SE3 odom_rel = SE3::from_rot_trans(SE3::identity().R.data(), delta_meas);
            pg.add_edge(node_ids[i - 1], nid, odom_rel, nullptr, /*is_loop=*/false);
        }

        // Advance with slight drift
        if (i < 5) curr_x += 1.05f;
        else if (i < 10) curr_y += 1.05f;
        else if (i < 15) curr_x -= 1.05f;
        else curr_y -= 1.05f;
    }

    // Node 20 ends up with accumulated drift (e.g. ~1.0m from start)
    const PoseGraphNode* last_node = pg.node(node_ids.back());
    float dist_from_start = std::sqrt(last_node->pose.t[0] * last_node->pose.t[0] +
                                      last_node->pose.t[1] * last_node->pose.t[1]);
    ASSERT_TRUE(dist_from_start > 0.2f);

    // True loop closure between last node (num_nodes) and first node (1)
    float loop_step[3] = {0.0f, -1.0f, 0.0f};
    SE3 loop_rel = SE3::from_rot_trans(SE3::identity().R.data(), loop_step);
    pg.add_edge(node_ids.back(), node_ids.front(), loop_rel, nullptr, /*is_loop=*/true);

    float initial_chi2 = pg.compute_total_chi2();
    ASSERT_TRUE(initial_chi2 > 0.5f);

    // Optimize
    OptimizerConfig cfg;
    cfg.max_iterations = 25;
    cfg.huber_k = 1.5f;
    OptimizationReport rep = pg.optimize(cfg);

    ASSERT_TRUE(rep.iterations > 0);
    ASSERT_TRUE(rep.final_chi2 < rep.initial_chi2);
    ASSERT_EQ(rep.rejected_loops, 0u);

    // Final distance should be significantly reduced
    const PoseGraphNode* opt_last_node = pg.node(node_ids.back());
    float opt_dist_from_start = std::sqrt(opt_last_node->pose.t[0] * opt_last_node->pose.t[0] +
                                          (opt_last_node->pose.t[1] - 1.0f) * (opt_last_node->pose.t[1] - 1.0f));
    ASSERT_TRUE(opt_dist_from_start < 0.20f);

    // Verify correction delta
    SE3 delta_last = pg.get_correction_delta(node_ids.back());
    float delta_norm = std::sqrt(delta_last.t[0] * delta_last.t[0] + delta_last.t[1] * delta_last.t[1]);
    ASSERT_TRUE(delta_norm > 0.01f);
}

STV_TEST(SpatialPoseGraphPhase8, SPAT_T015_LookalikeCorridorRejection) {
    LoopDetector ld(128);

    // Register 10 keyframe descriptors
    // Keyframe 2 and Keyframe 8 look almost identical (lookalike corridor, e.g. similarity 0.96 vs 0.95)
    std::vector<float> d_normal(128, 0.0f);
    d_normal[0] = 1.0f;
    ld.add_descriptor(1, d_normal.data(), 128);

    std::vector<float> d_corridor_a(128, 0.0f);
    for (size_t i = 0; i < 64; ++i) d_corridor_a[i] = 1.0f; // Door pattern A
    ld.add_descriptor(2, d_corridor_a.data(), 128);

    for (size_t k = 3; k <= 7; ++k) {
        std::vector<float> d_k(128, 0.0f);
        d_k[k] = 1.0f;
        ld.add_descriptor(k, d_k.data(), 128);
    }

    std::vector<float> d_corridor_b(128, 0.0f);
    for (size_t i = 0; i < 64; ++i) d_corridor_b[i] = 0.98f; // Near-identical door pattern B
    ld.add_descriptor(8, d_corridor_b.data(), 128);

    std::vector<float> d_corridor_c(128, 0.0f);
    for (size_t i = 0; i < 64; ++i) d_corridor_c[i] = 0.97f; // Pattern C in another hall
    ld.add_descriptor(9, d_corridor_c.data(), 128);

    // Query with corridor A (node 2): should find nodes 8 and 9, but margin < 0.08 triggers ambiguity
    auto candidates = ld.detect_candidates(2, /*min_temporal_gap=*/3, /*min_similarity=*/0.80f, /*ambiguity_margin=*/0.08f);
    ASSERT_FALSE(candidates.empty());
    // SPAT-T015 invariant: Ambiguity margin must trigger!
    ASSERT_TRUE(candidates[0].is_ambiguous);
    ASSERT_FALSE(candidates[0].is_verified);

    // In pose graph: an inconsistent candidate edge with huge chi2 is rejected by max_chi2_gate
    PoseGraph pg;
    uint64_t n1 = pg.add_node(1, SE3::identity(), true);
    float t2[3] = {1.0f, 0.0f, 0.0f};
    uint64_t n2 = pg.add_node(2, SE3::from_rot_trans(SE3::identity().R.data(), t2), false);
    pg.add_edge(n1, n2, SE3::from_rot_trans(SE3::identity().R.data(), t2));

    // Wildly inconsistent false loop edge (relative pose claiming 100 meters away)
    float t_false[3] = {100.0f, 0.0f, 0.0f};
    uint64_t false_edge = pg.add_edge(n1, n2, SE3::from_rot_trans(SE3::identity().R.data(), t_false), nullptr, /*is_loop=*/true);

    OptimizerConfig cfg;
    cfg.max_chi2_gate = 25.0f;
    OptimizationReport rep = pg.optimize(cfg);

    // SPAT-T015: False loop was rejected!
    ASSERT_EQ(rep.rejected_loops, 1u);
    ASSERT_FALSE(pg.edges()[false_edge - 1].is_active);
}

STV_TEST(SpatialPoseGraphPhase8, PoseGraphEdgeDeactivationRollback) {
    PoseGraph pg;
    uint64_t n1 = pg.add_node(1, SE3::identity(), true);
    float t2[3] = {1.0f, 0.0f, 0.0f};
    uint64_t n2 = pg.add_node(2, SE3::from_rot_trans(SE3::identity().R.data(), t2), false);
    pg.add_edge(n1, n2, SE3::from_rot_trans(SE3::identity().R.data(), t2));

    // Add loop edge that is initially active
    float t_loop[3] = {1.1f, 0.0f, 0.0f};
    uint64_t loop_edge = pg.add_edge(n1, n2, SE3::from_rot_trans(SE3::identity().R.data(), t_loop), nullptr, true);

    // Deactivate loop edge manually (rollback)
    pg.set_edge_active(loop_edge, false);
    ASSERT_FALSE(pg.edges()[loop_edge - 1].is_active);

    OptimizerConfig cfg;
    OptimizationReport rep = pg.optimize(cfg);
    ASSERT_EQ(rep.active_edges, 1u); // Only the odometry edge

    // Node 2 remains at 1.0
    const PoseGraphNode* n2_ptr = pg.node(n2);
    ASSERT_NEAR(n2_ptr->pose.t[0], 1.0f, 1e-4);
}
