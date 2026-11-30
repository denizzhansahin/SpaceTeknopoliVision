// tests/cpp/test_moments_and_efd.cpp
#include "test_framework.hpp"
#include "stv/imaging/moments_and_efd.hpp"
#include <cmath>
#include <vector>

using namespace stv::imaging::geometry;

STV_TEST(MomentsAndEFD, GreenMomentsAndCentroidEquivalence) {
    // Axis-aligned rectangle: width = 40, height = 20, center = (50, 60)
    // Vertices in CCW order: (30, 50), (70, 50), (70, 70), (30, 70)
    std::vector<float> rect = {
        30.0f, 50.0f,
        70.0f, 50.0f,
        70.0f, 70.0f,
        30.0f, 70.0f
    };

    STVShapeDescriptor desc = DifferentialShapeAnalyzer::analyze_polygon_green_moments(rect.data(), 4);

    ASSERT_NEAR(desc.area, 800.0f, 0.01f);
    ASSERT_NEAR(desc.centroid_x, 50.0f, 0.01f);
    ASSERT_NEAR(desc.centroid_y, 60.0f, 0.01f);
    ASSERT_NEAR(desc.perimeter, 120.0f, 0.01f);
    ASSERT_NEAR(desc.orientation_rad, 0.0f, 0.01f);

    // Theoretical eccentricity for 2:1 rectangle:
    // mu20 / m00 = 40^2 / 12 = 133.333
    // mu02 / m00 = 20^2 / 12 = 33.333
    // eccentricity = sqrt(1 - 33.333 / 133.333) = sqrt(0.75) ≈ 0.8660
    ASSERT_NEAR(desc.eccentricity, 0.8660f, 0.02f);
}

STV_TEST(MomentsAndEFD, SevenHuMomentsRotationAndScaleInvariance) {
    // Asymmetric L-shaped polygon to ensure non-degenerate 3rd-order moments
    std::vector<float> p1 = {
        0.0f, 0.0f,
        30.0f, 0.0f,
        30.0f, 10.0f,
        10.0f, 10.0f,
        10.0f, 40.0f,
        0.0f, 40.0f
    };

    // Transform P1: scale by 2.2x, rotate by theta = 0.785398 rad (45 deg), translate by (+120, +85)
    const float scale = 2.2f;
    const float theta = 0.785398f;
    const float cos_t = std::cos(theta);
    const float sin_t = std::sin(theta);
    const float tx = 120.0f;
    const float ty = 85.0f;

    std::vector<float> p2(p1.size());
    for (size_t i = 0; i < p1.size() / 2; ++i) {
        float x = p1[i * 2 + 0] * scale;
        float y = p1[i * 2 + 1] * scale;
        p2[i * 2 + 0] = x * cos_t - y * sin_t + tx;
        p2[i * 2 + 1] = x * sin_t + y * cos_t + ty;
    }

    STVShapeDescriptor d1 = DifferentialShapeAnalyzer::analyze_polygon_green_moments(p1.data(), p1.size() / 2);
    STVShapeDescriptor d2 = DifferentialShapeAnalyzer::analyze_polygon_green_moments(p2.data(), p2.size() / 2);

    // Area scales by s^2 = 2.2^2 = 4.84
    ASSERT_NEAR(d2.area, d1.area * 4.84f, 1.0f);

    // Hu invariants phi_1 through phi_6 MUST be invariant under SIM(2)
    for (int k = 0; k < 6; ++k) {
        double val1 = d1.hu_moments[k];
        double val2 = d2.hu_moments[k];
        double rel_diff = std::abs(val1 - val2) / (std::abs(val1) + 1e-12);
        ASSERT_TRUE(rel_diff < 0.02); // Under 2% relative numerical tolerance across rotation and discretization
    }
}

STV_TEST(MomentsAndEFD, Hu7ChiralityReflectionSign) {
    // Asymmetric polygon with distinct non-zero phi_7
    std::vector<float> p1 = {
        0.0f, 0.0f,
        25.0f, 0.0f,
        25.0f, 15.0f,
        10.0f, 10.0f,
        5.0f, 35.0f,
        0.0f, 30.0f
    };

    // Reflect across X-axis: (x, y) -> (-x, y)
    std::vector<float> p_reflect = p1;
    for (size_t i = 0; i < p1.size() / 2; ++i) {
        p_reflect[i * 2 + 0] = -p1[i * 2 + 0];
    }

    STVShapeDescriptor d1 = DifferentialShapeAnalyzer::analyze_polygon_green_moments(p1.data(), p1.size() / 2);
    STVShapeDescriptor d_ref = DifferentialShapeAnalyzer::analyze_polygon_green_moments(p_reflect.data(), p_reflect.size() / 2);

    // phi_1 through phi_6 remain identical
    for (int k = 0; k < 6; ++k) {
        double rel_diff = std::abs(d1.hu_moments[k] - d_ref.hu_moments[k]) / (std::abs(d1.hu_moments[k]) + 1e-12);
        ASSERT_TRUE(rel_diff < 0.01);
    }

    // phi_7 must be non-zero and change sign: phi_7(reflected) = -phi_7(original)
    ASSERT_TRUE(std::abs(d1.hu_moments[6]) > 1e-12);
    double sum_phi7 = d1.hu_moments[6] + d_ref.hu_moments[6];
    double rel_phi7_cancel = std::abs(sum_phi7) / (std::abs(d1.hu_moments[6]) + 1e-12);
    ASSERT_TRUE(rel_phi7_cancel < 0.02);
}

STV_TEST(MomentsAndEFD, EllipticFourierDescriptorsReconstruction) {
    // Ellipse approximation with 16 vertices
    const size_t V = 16;
    std::vector<float> poly(V * 2);
    const float a_rad = 30.0f;
    const float b_rad = 15.0f;
    for (size_t i = 0; i < V; ++i) {
        float angle = (2.0f * static_cast<float>(DifferentialShapeAnalyzer::kPi) * i) / V;
        poly[i * 2 + 0] = 50.0f + a_rad * std::cos(angle);
        poly[i * 2 + 1] = 50.0f + b_rad * std::sin(angle);
    }

    auto coeffs = DifferentialShapeAnalyzer::compute_elliptic_fourier_descriptors(
        poly.data(), V, 8, false
    );
    ASSERT_EQ(coeffs.size(), 8);

    // First harmonic should dominate the ellipse representation
    ASSERT_TRUE(std::abs(coeffs[0].a) > 20.0f || std::abs(coeffs[0].b) > 20.0f);

    // Reconstruct 32-point contour
    auto recon = DifferentialShapeAnalyzer::reconstruct_contour_from_efd(
        50.0f, 50.0f, coeffs, 32
    );
    ASSERT_EQ(recon.size(), 64);

    // Reconstructed contour should have valid area close to pi * a * b ≈ pi * 30 * 15 ≈ 1413.7
    STVShapeDescriptor recon_desc = DifferentialShapeAnalyzer::analyze_polygon_green_moments(
        recon.data(), 32
    );
    ASSERT_NEAR(recon_desc.area, 1413.7f, 100.0f);
    ASSERT_NEAR(recon_desc.centroid_x, 50.0f, 2.0f);
    ASSERT_NEAR(recon_desc.centroid_y, 50.0f, 2.0f);
}
