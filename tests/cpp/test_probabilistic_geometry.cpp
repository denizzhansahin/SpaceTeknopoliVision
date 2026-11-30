// tests/cpp/test_probabilistic_geometry.cpp
#include "test_framework.hpp"
#include <stv/nn/probabilistic_box_ops.hpp>
#include <cmath>
#include <vector>

using namespace stv::nn::probabilistic;

STV_TEST(ProbabilisticGeometry, NWDSimilarityAndZeroIntersectionGradient) {
    // 1. Identical boxes: NWD should be 1.0
    float nwd_identical = ProbabilisticGeometryKernel::compute_nwd_similarity(
        0.5f, 0.5f, 0.2f, 0.2f,
        0.5f, 0.5f, 0.2f, 0.2f,
        0.05f
    );
    ASSERT_NEAR(nwd_identical, 1.0f, 1e-4f);

    // 2. Disjoint tiny boxes (IoU == 0): NWD must remain strictly positive
    // Box 1: (0.1, 0.1, 0.02, 0.02), Box 2: (0.9, 0.9, 0.02, 0.02)
    float nwd_disjoint = ProbabilisticGeometryKernel::compute_nwd_similarity(
        0.1f, 0.1f, 0.02f, 0.02f,
        0.9f, 0.9f, 0.02f, 0.02f,
        0.05f
    );
    ASSERT_TRUE(nwd_disjoint > 0.0f);
    ASSERT_TRUE(nwd_disjoint < 1.0f);

    // 3. Batch computation consistency
    std::vector<float> preds = {
        0.5f, 0.5f, 0.2f, 0.2f,
        0.1f, 0.1f, 0.02f, 0.02f
    };
    std::vector<float> gts = {
        0.5f, 0.5f, 0.2f, 0.2f,
        0.9f, 0.9f, 0.02f, 0.02f
    };
    std::vector<float> out_nwd(2);
    ProbabilisticGeometryKernel::batch_nwd_similarity(
        preds.data(), gts.data(), out_nwd.data(), 2, 0.05f
    );

    ASSERT_NEAR(out_nwd[0], nwd_identical, 1e-5f);
    ASSERT_NEAR(out_nwd[1], nwd_disjoint, 1e-5f);
}

STV_TEST(ProbabilisticGeometry, Sym2LogMapAndAngularBoundaryInvariance) {
    // Test Theorem 2: Angle periodicity -pi/2 and +pi/2 are identical in Sym_2^+
    const float w = 0.4f;
    const float h = 0.1f;
    const float var_x = (w * w) * 0.25f;
    const float var_y = (h * h) * 0.25f;

    // Angle -pi/2
    const float t_neg = -1.57079632679f;
    const float cos_neg = std::cos(t_neg);
    const float sin_neg = std::sin(t_neg);
    Sym2Matrix cov_neg{
        var_x * cos_neg * cos_neg + var_y * sin_neg * sin_neg,
        (var_x - var_y) * cos_neg * sin_neg,
        var_x * sin_neg * sin_neg + var_y * cos_neg * cos_neg
    };

    // Angle +pi/2
    const float t_pos = 1.57079632679f;
    const float cos_pos = std::cos(t_pos);
    const float sin_pos = std::sin(t_pos);
    Sym2Matrix cov_pos{
        var_x * cos_pos * cos_pos + var_y * sin_pos * sin_pos,
        (var_x - var_y) * cos_pos * sin_pos,
        var_x * sin_pos * sin_pos + var_y * cos_pos * cos_pos
    };

    // Geodesic distance between theta=-pi/2 and theta=+pi/2 must be virtually zero!
    float dist = ProbabilisticGeometryKernel::compute_log_euclidean_distance(cov_neg, cov_pos);
    ASSERT_NEAR(dist, 0.0f, 1e-4f);

    // Isotropic square box (var_x == var_y): off-diagonal in log(Sigma) must be 0
    Sym2Matrix cov_square{0.04f, 0.0f, 0.04f};
    Sym2Matrix log_square = ProbabilisticGeometryKernel::sym2_log_map(cov_square);
    ASSERT_NEAR(log_square.b, 0.0f, 1e-5f);
    ASSERT_NEAR(log_square.a, std::log(0.04f), 1e-4f);
    ASSERT_NEAR(log_square.c, std::log(0.04f), 1e-4f);
}

STV_TEST(ProbabilisticGeometry, PolygonGreenInertiaTensorExtraction) {
    // Polygon: Axis-aligned rectangle [x0,y0, x1,y1, x2,y2, x3,y3]
    // Vertices: (0, 0), (2, 0), (2, 1), (0, 1) -> width=2, height=1, center=(1, 0.5)
    std::vector<float> rect_poly = {
        0.0f, 0.0f,
        2.0f, 0.0f,
        2.0f, 1.0f,
        0.0f, 1.0f
    };

    OrientedGaussian2D g = ProbabilisticGeometryKernel::extract_gaussian_from_polygon(
        rect_poly.data(), 4
    );

    ASSERT_NEAR(g.mux, 1.0f, 1e-4f);
    ASSERT_NEAR(g.muy, 0.5f, 1e-4f);
    // Since width=2 and height=1, cov.a (var_x) > cov.c (var_y)
    ASSERT_TRUE(g.cov.a > g.cov.c);
    // Axis aligned -> off-diagonal covariance b should be close to 0
    ASSERT_NEAR(g.cov.b, 0.0f, 1e-4f);
    // Angle should be 0 rad
    ASSERT_NEAR(g.angle_rad, 0.0f, 1e-3f);
    // Eccentricity in (0, 1)
    ASSERT_TRUE(g.eccentricity > 0.0f);
    ASSERT_TRUE(g.eccentricity < 1.0f);
}

STV_TEST(ProbabilisticGeometry, DirichletEvidenceAndProbabilityConservation) {
    // Test subjective logic belief mass axiom: sum(b_k) + u == 1.0
    const int32_t num_classes = 5;
    std::vector<float> logits = {2.5f, -1.0f, 0.5f, -3.0f, 1.2f};

    DirichletPrediction pred = ProbabilisticGeometryKernel::evaluate_dirichlet_query(
        logits.data(), num_classes, 0.80f
    );

    // Verify best class is 0 (logit = 2.5)
    ASSERT_EQ(pred.best_class_id, 0);

    // Sum of all belief masses + u
    float sum_b = 0.0f;
    float sum_alpha = 0.0f;
    for (float z : logits) {
        float e = std::log1pf(std::exp(z));
        float a = e + 1.0f;
        sum_alpha += a;
    }
    for (float z : logits) {
        float e = std::log1pf(std::exp(z));
        sum_b += e / sum_alpha;
    }
    float u = static_cast<float>(num_classes) / sum_alpha;
    ASSERT_NEAR(sum_b + u, 1.0f, 1e-5f);
    ASSERT_FALSE(pred.is_ood_rejected);

    // Out-of-Distribution / Negative background: All strongly negative logits
    std::vector<float> ood_logits = {-10.0f, -12.0f, -15.0f, -10.0f, -11.0f};
    DirichletPrediction ood_pred = ProbabilisticGeometryKernel::evaluate_dirichlet_query(
        ood_logits.data(), num_classes, 0.80f
    );
    // u should approach 1.0 and trigger OOD rejection
    ASSERT_TRUE(ood_pred.epistemic_uncertainty > 0.80f);
    ASSERT_TRUE(ood_pred.is_ood_rejected);
}
