#include "test_framework.hpp"
#include "stv/cv/geometric_transforms.hpp"
#include "stv/cv/morphology.hpp"
#include "stv/cv/filters_and_features.hpp"
#include "stv/cv/color_and_connected_components.hpp"
#include "stv/cv/integral_tensor.hpp"
#include "stv/cv/guided_bilateral_filter.hpp"
#include "stv/cv/adaptive_threshold.hpp"
#include "stv/cv/morphology_vanherk.hpp"
#include "stv/cv/clahe_radiometry.hpp"
#include "stv/cv/perceptual_color_lab.hpp"
#include "stv/cv/canny_scharr_edge.hpp"
#include "stv/cv/connected_components_bbdt.hpp"
#include "stv/cv/distance_transform_edt.hpp"
#include "stv/cv/hough_radon_primitives.hpp"
#include "stv/cv/structure_tensor_corners.hpp"
#include "stv/cv/pyramidal_lk_optical_flow.hpp"
#include "stv/cv/projective_homography_dlt.hpp"
#include "stv/cv/lens_undistort_lut.hpp"
#include "stv/cv/template_matcher_zncc.hpp"
#include "stv/cv/poisson_seamless_blender.hpp"

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

using namespace stv::cv;

STV_TEST(STVCV, AffineWarpInverseMapping) {
    const int W = 16, H = 16, C = 1;
    std::vector<float> src(W * H * C, 0.0f);
    std::vector<float> dst(W * H * C, 0.0f);

    // Create a 4x4 center block
    for (int y = 6; y < 10; ++y) {
        for (int x = 6; x < 10; ++x) {
            src[y * W + x] = 1.0f;
        }
    }

    // Identity affine transform: [1, 0, 0, 0, 1, 0]
    float M_identity[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    warp_affine(src.data(), dst.data(), W, H, C, M_identity, InterpolationMode::Bilinear);

    float diff = 0.0f;
    for (int i = 0; i < W * H * C; ++i) {
        diff += std::abs(src[i] - dst[i]);
    }
    ASSERT_NEAR(diff, 0.0f, 1e-4f);

    // Translation affine: tx = 2, ty = 2
    float M_trans[6] = {1.0f, 0.0f, 2.0f, 0.0f, 1.0f, 2.0f};
    warp_affine(src.data(), dst.data(), W, H, C, M_trans, InterpolationMode::Nearest);
    ASSERT_TRUE(dst[8 * W + 8] > 0.5f);
}

STV_TEST(STVCV, PerspectiveHomographyWarp) {
    const int W = 20, H = 20, C = 1;
    std::vector<float> src(W * H, 0.5f);
    std::vector<float> dst(W * H, 0.0f);

    // Near identity homography with slight perspective tilt
    float H_mat[9] = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.001f, 0.001f, 1.0f
    };

    warp_perspective(src.data(), dst.data(), W, H, C, H_mat, InterpolationMode::Bilinear);

    // Center pixel should be well-interpolated near 0.5f
    ASSERT_NEAR(dst[10 * W + 10], 0.5f, 0.1f);
}

STV_TEST(STVCV, IntegralImageO1Evaluation) {
    const int W = 16, H = 16;
    std::vector<float> src(W * H);
    for (int i = 0; i < W * H; ++i) {
        src[i] = static_cast<float>((i * 7 + 13) % 23) * 0.1f;
    }

    std::vector<float> integral((W + 1) * (H + 1), 0.0f);
    compute_integral_image(src.data(), integral.data(), W, H);

    // Query 5 different rectangles and compare with brute-force sum
    int rects[5][4] = {
        {0, 0, 3, 3},
        {4, 4, 10, 10},
        {2, 5, 8, 12},
        {0, 0, W - 1, H - 1},
        {7, 3, 7, 3} // Single pixel
    };

    for (int r = 0; r < 5; ++r) {
        int x1 = rects[r][0], y1 = rects[r][1];
        int x2 = rects[r][2], y2 = rects[r][3];

        float o1_sum = query_integral_rect(integral.data(), W, H, x1, y1, x2, y2);

        float brute_sum = 0.0f;
        for (int y = y1; y <= y2; ++y) {
            for (int x = x1; x <= x2; ++x) {
                brute_sum += src[y * W + x];
            }
        }
        ASSERT_NEAR(o1_sum, brute_sum, 1e-4f);
    }
}

STV_TEST(STVCV, MorphologyDilationErosionDuality) {
    const int W = 15, H = 15;
    std::vector<float> src(W * H, 0.0f);
    // Draw centered 5x5 block
    for (int y = 5; y < 10; ++y) {
        for (int x = 5; x < 10; ++x) {
            src[y * W + x] = 1.0f;
        }
    }

    StructuringElement se = create_structuring_element(MorphShape::Rect, 3);
    std::vector<float> eroded(W * H), dilated(W * H), opened(W * H), closed(W * H);

    morphology_ex(src.data(), eroded.data(), W, H, MorphOp::Erode, se);
    morphology_ex(src.data(), dilated.data(), W, H, MorphOp::Dilate, se);
    morphology_ex(src.data(), opened.data(), W, H, MorphOp::Open, se);
    morphology_ex(src.data(), closed.data(), W, H, MorphOp::Close, se);

    // Sum checks: Erode <= Open <= Src <= Close <= Dilate
    float sum_src = std::accumulate(src.begin(), src.end(), 0.0f);
    float sum_eroded = std::accumulate(eroded.begin(), eroded.end(), 0.0f);
    float sum_dilated = std::accumulate(dilated.begin(), dilated.end(), 0.0f);

    ASSERT_TRUE(sum_eroded < sum_src);
    ASSERT_TRUE(sum_dilated > sum_src);

    // Sub-set property: Opened(x) <= Src(x) <= Closed(x) for all pixels
    for (int i = 0; i < W * H; ++i) {
        ASSERT_TRUE(opened[i] <= src[i] + 1e-5f);
        ASSERT_TRUE(closed[i] >= src[i] - 1e-5f);
    }
}

STV_TEST(STVCV, CannyEdgeDetectorSyntheticSquare) {
    const int W = 32, H = 32;
    std::vector<float> src(W * H, 0.0f);
    std::vector<uint8_t> dst(W * H, 0);

    // Centered bright square with high contrast
    for (int y = 8; y < 24; ++y) {
        for (int x = 8; x < 24; ++x) {
            src[y * W + x] = 100.0f;
        }
    }

    canny(src.data(), dst.data(), W, H, 20.0f, 60.0f, false);

    // Center of square should have NO edges (flat region)
    ASSERT_EQ(static_cast<int>(dst[16 * W + 16]), 0);
    // Outer border should have NO edges
    ASSERT_EQ(static_cast<int>(dst[2 * W + 2]), 0);

    // Boundary of square MUST contain edges
    int boundary_edge_count = 0;
    for (int x = 8; x < 24; ++x) {
        if (dst[8 * W + x] == 255) boundary_edge_count++;
        if (dst[23 * W + x] == 255) boundary_edge_count++;
    }
    ASSERT_TRUE(boundary_edge_count > 10);
}

STV_TEST(STVCV, HarrisCornerResponse) {
    const int W = 24, H = 24;
    std::vector<float> src(W * H, 0.0f);
    std::vector<float> response(W * H, 0.0f);

    // White square on black background
    for (int y = 6; y < 18; ++y) {
        for (int x = 6; x < 18; ++x) {
            src[y * W + x] = 10.0f;
        }
    }

    corner_response(src.data(), response.data(), W, H, 3, 0.04f, false);

    // Harris response at corners should have distinct local maxima
    auto corners = detect_corners(response.data(), W, H, 10.0f, 3);
    ASSERT_TRUE(static_cast<int>(corners.size()) >= 4);
}

STV_TEST(STVCV, OtsuBinarizationOptimalThreshold) {
    const int W = 20, H = 20;
    std::vector<float> src(W * H);
    std::vector<uint8_t> dst(W * H);

    // Bimodal distribution: 50% dark (~0.1), 50% bright (~0.9)
    for (int i = 0; i < W * H / 2; ++i) {
        src[i] = 0.1f + static_cast<float>(i % 5) * 0.01f;
    }
    for (int i = W * H / 2; i < W * H; ++i) {
        src[i] = 0.85f + static_cast<float>(i % 5) * 0.01f;
    }

    float thresh = otsu_threshold(src.data(), dst.data(), W, H);

    // Optimal threshold must strictly lie between the two modes [0.2, 0.8]
    ASSERT_TRUE(thresh > 0.2f);
    ASSERT_TRUE(thresh < 0.8f);

    // First half should be 0, second half 255
    ASSERT_EQ(static_cast<int>(dst[10]), 0);
    ASSERT_EQ(static_cast<int>(dst[W * H - 10]), 255);
}

STV_TEST(STVCV, ColorSpaceCIELabAndDeltaE) {
    const int W = 2, H = 1;
    // Pixel 0: Pure Red (1, 0, 0), Pixel 1: Pure Green (0, 1, 0)
    float rgb[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    float lab[6] = {0.0f};

    rgb_to_cielab(rgb, lab, W, H);

    // Red L* is typically ~53.2, a* ~80.1, b* ~67.2
    ASSERT_TRUE(lab[0] > 40.0f);
    ASSERT_TRUE(lab[1] > 50.0f); // High positive a* for red

    // Distance between identical pixels is 0
    float de_same = compute_delta_e_cielab(lab[0], lab[1], lab[2], lab[0], lab[1], lab[2]);
    ASSERT_NEAR(de_same, 0.0f, 1e-5f);

    // Distance between Red and Green is large (Delta E > 60)
    float de_diff = compute_delta_e_cielab(lab[0], lab[1], lab[2], lab[3], lab[4], lab[5]);
    ASSERT_TRUE(de_diff > 60.0f);

    // HSV check
    float hsv[6] = {0.0f};
    rgb_to_hsv(rgb, hsv, W, H);
    // Red Hue is 0, Green Hue is ~120
    ASSERT_NEAR(hsv[0], 0.0f, 1e-3f);
    ASSERT_NEAR(hsv[3], 120.0f, 1.0f);
}

STV_TEST(STVCV, ConnectedComponentsDisjointSet) {
    const int W = 16, H = 16;
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<int> labels(W * H, 0);

    // Blob 1: (2,2) to (4,4) -> Area 9
    for (int y = 2; y <= 4; ++y) {
        for (int x = 2; x <= 4; ++x) {
            mask[y * W + x] = 255;
        }
    }

    // Blob 2: (10,2) to (12,4) -> Area 9
    for (int y = 2; y <= 4; ++y) {
        for (int x = 10; x <= 12; ++x) {
            mask[y * W + x] = 255;
        }
    }

    // Blob 3: (7,10) to (9,13) -> Area 12
    for (int y = 10; y <= 13; ++y) {
        for (int x = 7; x <= 9; ++x) {
            mask[y * W + x] = 255;
        }
    }

    int num_comps = connected_components(mask.data(), labels.data(), W, H, true);
    ASSERT_EQ(num_comps, 3);

    auto props = extract_region_properties(labels.data(), W, H, num_comps);
    ASSERT_EQ(static_cast<int>(props.size()), 3);

    int total_area = 0;
    for (const auto& p : props) {
        total_area += p.area;
        ASSERT_TRUE(p.area > 0);
        ASSERT_TRUE(p.centroid_x >= 0.0f);
        ASSERT_TRUE(p.centroid_y >= 0.0f);
    }
    // Total area: 9 + 9 + 12 = 30
    ASSERT_EQ(total_area, 30);
}

STV_TEST(STVCV, IntegralTensor_S1_S2_Moments) {
    const int32_t W = 8, H = 8;
    std::vector<uint8_t> src(W * H);
    for (int i = 0; i < W * H; ++i) {
        src[i] = static_cast<uint8_t>((i * 3 + 7) % 50);
    }

    std::vector<int64_t> s1((W + 1) * (H + 1), 0);
    std::vector<int64_t> s2((W + 1) * (H + 1), 0);
    compute_integral_s1_s2(src.data(), W, H, W, s1.data(), s2.data());

    // Query window [2, 2] to [5, 5] (4x4 = 16 pixels)
    float mean = 0.0f, var = 0.0f;
    query_box_moments(s1.data(), s2.data(), W + 1, 2, 2, 5, 5, mean, var);

    // Compute ground truth brute force
    double sum1 = 0.0, sum2 = 0.0;
    for (int y = 2; y <= 5; ++y) {
        for (int x = 2; x <= 5; ++x) {
            double v = static_cast<double>(src[y * W + x]);
            sum1 += v;
            sum2 += v * v;
        }
    }
    double gt_mean = sum1 / 16.0;
    double gt_var = (sum2 / 16.0) - (gt_mean * gt_mean);

    ASSERT_NEAR(mean, static_cast<float>(gt_mean), 1e-4f);
    ASSERT_NEAR(var, static_cast<float>(gt_var), 1e-4f);
}

STV_TEST(STVCV, GuidedBilateral_EdgeFilter) {
    const int32_t W = 16, H = 16;
    std::vector<float> guide(W * H, 0.1f);
    std::vector<float> noisy(W * H, 0.1f);
    // Sharp step edge at x = 8
    for (int y = 0; y < H; ++y) {
        for (int x = 8; x < W; ++x) {
            guide[y * W + x] = 0.9f;
            noisy[y * W + x] = 0.9f + (x % 2 == 0 ? 0.02f : -0.02f);
        }
    }

    std::vector<float> filtered(W * H, 0.0f);
    guided_filter_o1_f32(guide.data(), noisy.data(), filtered.data(), W, H, 2, 1e-3f);

    // Filtered output should be close to guide edge structure
    ASSERT_NEAR(filtered[8 * W + 4], 0.1f, 0.05f);
    ASSERT_NEAR(filtered[8 * W + 12], 0.9f, 0.05f);
}

STV_TEST(STVCV, AdaptiveThreshold_Otsu_Kapur_Sauvola) {
    const int32_t W = 16, H = 16;
    std::vector<uint8_t> src(W * H, 30);
    // Bright foreground square
    for (int y = 4; y < 12; ++y) {
        for (int x = 4; x < 12; ++x) {
            src[y * W + x] = 220;
        }
    }

    uint8_t otsu_t = compute_otsu_threshold(src.data(), W * H);
    ASSERT_TRUE(otsu_t >= 30 && otsu_t <= 220);

    uint8_t kapur_t = compute_kapur_entropy_threshold(src.data(), W * H);
    ASSERT_TRUE(kapur_t >= 30 && kapur_t <= 220);

    std::vector<uint8_t> bin(W * H, 0);
    adaptive_threshold_sauvola_o1(src.data(), bin.data(), W, H, 3, 0.2f);
    // Center pixel should be foreground 255
    ASSERT_EQ(bin[8 * W + 8], 255);
    // Outer border should be background 0
    ASSERT_EQ(bin[0], 0);
}

STV_TEST(STVCV, Morphology_VanHerk_Lattice) {
    const int32_t W = 16, H = 16;
    std::vector<uint8_t> src(W * H, 0);
    // 6x6 centered block
    for (int y = 5; y < 11; ++y) {
        for (int x = 5; x < 11; ++x) {
            src[y * W + x] = 200;
        }
    }

    std::vector<uint8_t> eroded(W * H, 0);
    std::vector<uint8_t> dilated(W * H, 0);
    morphology_ex_vanherk_o1(src.data(), eroded.data(), W, H, 3, 3, VanHerkMorphOp::Erosion);
    morphology_ex_vanherk_o1(src.data(), dilated.data(), W, H, 3, 3, VanHerkMorphOp::Dilation);

    int count_src = 0, count_eroded = 0, count_dilated = 0;
    for (int i = 0; i < W * H; ++i) {
        if (src[i] > 0) count_src++;
        if (eroded[i] > 0) count_eroded++;
        if (dilated[i] > 0) count_dilated++;
    }
    ASSERT_TRUE(count_eroded < count_src);
    ASSERT_TRUE(count_dilated > count_src);
}

STV_TEST(STVCV, CLAHE_Radiometry_Contrast) {
    const int32_t W = 16, H = 16;
    std::vector<uint8_t> low_contrast(W * H);
    for (int i = 0; i < W * H; ++i) {
        low_contrast[i] = static_cast<uint8_t>(100 + (i % 20));
    }

    std::vector<uint8_t> enhanced(W * H, 0);
    apply_clahe_u8(low_contrast.data(), enhanced.data(), W, H, 2, 2, 2.0f);

    uint8_t min_low = 255, max_low = 0;
    uint8_t min_enh = 255, max_enh = 0;
    for (int i = 0; i < W * H; ++i) {
        min_low = std::min(min_low, low_contrast[i]);
        max_low = std::max(max_low, low_contrast[i]);
        min_enh = std::min(min_enh, enhanced[i]);
        max_enh = std::max(max_enh, enhanced[i]);
    }
    // Dynamic range should be wider after CLAHE
    ASSERT_TRUE((max_enh - min_enh) >= (max_low - min_low));
}

STV_TEST(STVCV, PerceptualColor_CIELab_CIEDE2000) {
    const int32_t W = 2, H = 1;
    // Pure Red (255, 0, 0) and Pure Green (0, 255, 0)
    uint8_t rgb[6] = {255, 0, 0, 0, 255, 0};
    float lab[6] = {0.0f};

    rgb_to_cielab_simd(rgb, lab, W, H);

    // Red: L* ~ 53.2, a* ~ 80.1, b* ~ 67.2
    ASSERT_TRUE(lab[0] > 40.0f && lab[0] < 70.0f);
    ASSERT_TRUE(lab[1] > 60.0f);

    // Identical color distance is 0
    float de_same = compute_ciede2000_distance(lab[0], lab[1], lab[2], lab[0], lab[1], lab[2]);
    ASSERT_NEAR(de_same, 0.0f, 1e-4f);

    // Distinct colors should have large perceptual distance (> 50 Delta E)
    float de_diff = compute_ciede2000_distance(lab[0], lab[1], lab[2], lab[3], lab[4], lab[5]);
    ASSERT_TRUE(de_diff > 50.0f);
}

STV_TEST(STVCV, Canny_Scharr_NMS_Hysteresis) {
    const int32_t W = 32, H = 32;
    std::vector<uint8_t> src(W * H, 10);

    // Draw a bright square (10, 10) to (22, 22)
    for (int y = 10; y <= 22; ++y) {
        for (int x = 10; x <= 22; ++x) {
            src[y * W + x] = 220;
        }
    }

    std::vector<int16_t> gx(W * H, 0);
    std::vector<int16_t> gy(W * H, 0);
    std::vector<float> mag(W * H, 0.0f);
    compute_scharr_gradients_simd(src.data(), gx.data(), gy.data(), mag.data(), W, H);

    // Border of square should have high gradient magnitude
    ASSERT_TRUE(mag[10 * W + 15] > 500.0f); // Top horizontal edge
    ASSERT_TRUE(mag[15 * W + 10] > 500.0f); // Left vertical edge

    std::vector<uint8_t> edges(W * H, 0);
    canny_edge_detector(src.data(), edges.data(), W, H, 200.0f, 600.0f, true);

    // Center of square should have 0 edges (flat)
    ASSERT_EQ(edges[16 * W + 16], static_cast<uint8_t>(0));
    // Perimeter should have edge pixels
    int edge_count = 0;
    for (int i = 0; i < W * H; ++i) {
        if (edges[i] == 255) edge_count++;
    }
    ASSERT_TRUE(edge_count > 30);
}

STV_TEST(STVCV, ConnectedComponents_BBDT_HuMoments) {
    const int32_t W = 32, H = 32;
    std::vector<uint8_t> mask(W * H, 0);

    // Component 1: 4x4 square at (4, 4) -> area 16
    for (int y = 4; y < 8; ++y) {
        for (int x = 4; x < 8; ++x) {
            mask[y * W + x] = 255;
        }
    }

    // Component 2: 8x2 horizontal bar at (16, 20) -> area 16
    for (int y = 20; y < 22; ++y) {
        for (int x = 16; x < 24; ++x) {
            mask[y * W + x] = 255;
        }
    }

    std::vector<int32_t> labels(W * H, 0);
    std::vector<ComponentStats> stats;
    int32_t count = connected_components_with_moments(mask.data(), labels.data(), W, H, stats, 5);

    ASSERT_EQ(count, 2);
    ASSERT_EQ(stats.size(), static_cast<size_t>(2));

    // Area check
    ASSERT_EQ(stats[0].area, 16);
    ASSERT_EQ(stats[1].area, 16);

    // Square eccentricity should be close to 0
    ASSERT_TRUE(stats[0].eccentricity < 0.2f);
    // Elongated bar eccentricity should be distinctly higher (> 0.8)
    ASSERT_TRUE(stats[1].eccentricity > 0.8f);

    // First Hu moment phi1 must be strictly positive
    ASSERT_TRUE(stats[0].hu_moments[0] > 0.0f);
    ASSERT_TRUE(stats[1].hu_moments[0] > 0.0f);
}

STV_TEST(STVCV, DistanceTransform_EDT_Exact_O1) {
    const int32_t W = 16, H = 16;
    std::vector<uint8_t> mask(W * H, 0);

    // 8x8 block in the center: (4,4) to (11,11)
    for (int y = 4; y < 12; ++y) {
        for (int x = 4; x < 12; ++x) {
            mask[y * W + x] = 255;
        }
    }

    std::vector<float> dist(W * H, 0.0f);
    compute_exact_edt_2d(mask.data(), dist.data(), W, H);

    // Background should have 0 distance
    ASSERT_NEAR(dist[0], 0.0f, 1e-4f);
    ASSERT_NEAR(dist[2 * W + 2], 0.0f, 1e-4f);

    // Immediate edge of block (e.g. 4, 4) has distance 1.0 to background (3, 4)
    ASSERT_NEAR(dist[4 * W + 4], 1.0f, 1e-4f);

    // Center of block (7, 7) or (8, 8) is 4 pixels from background -> distance ~ 4.0
    ASSERT_TRUE(dist[7 * W + 7] >= 3.5f);

    // Watershed seeds should detect the center
    auto seeds = extract_watershed_seeds(dist.data(), W, H, 2.0f, 3.0f);
    ASSERT_TRUE(!seeds.empty());
    ASSERT_TRUE(seeds[0].first >= 6 && seeds[0].first <= 9);
    ASSERT_TRUE(seeds[0].second >= 6 && seeds[0].second <= 9);
}

STV_TEST(STVCV, Hough_Radon_Lines_And_Circles) {
    const int32_t W = 40, H = 40;
    std::vector<uint8_t> edges(W * H, 0);
    std::vector<int16_t> gx(W * H, 0);
    std::vector<int16_t> gy(W * H, 0);

    // Draw horizontal line at y = 15 from x = 5 to 35
    for (int x = 5; x < 35; ++x) {
        edges[15 * W + x] = 255;
        gy[15 * W + x] = 1000; // Strong vertical gradient (perpendicular to horizontal line)
    }

    auto lines = detect_hough_lines(edges.data(), gx.data(), gy.data(), W, H, 1.0f, 1.0f, 15, 10.0f, 5.0f);
    ASSERT_TRUE(!lines.empty());
    // Horizontal line has theta near 90 deg (pi/2 ~ 1.57 rad) in Hesse normal form
    ASSERT_NEAR(lines[0].y1, 15.0f, 2.0f);
    ASSERT_NEAR(lines[0].y2, 15.0f, 2.0f);

    // Test Circle Detection: Circle centered at (20, 20) with radius 10
    std::vector<uint8_t> c_edges(W * H, 0);
    std::vector<int16_t> c_gx(W * H, 0);
    std::vector<int16_t> c_gy(W * H, 0);

    for (int deg = 0; deg < 360; deg += 5) {
        float rad = static_cast<float>(deg) * 3.14159f / 180.0f;
        int x = static_cast<int>(std::round(20.0f + 10.0f * std::cos(rad)));
        int y = static_cast<int>(std::round(20.0f + 10.0f * std::sin(rad)));
        if (x >= 0 && x < W && y >= 0 && y < H) {
            c_edges[y * W + x] = 255;
            c_gx[y * W + x] = static_cast<int16_t>(100.0f * std::cos(rad));
            c_gy[y * W + x] = static_cast<int16_t>(100.0f * std::sin(rad));
        }
    }

    auto circles = detect_hough_circles(c_edges.data(), c_gx.data(), c_gy.data(), W, H, 5.0f, 15.0f, 10);
    ASSERT_TRUE(!circles.empty());
    ASSERT_NEAR(circles[0].cx, 20.0f, 2.0f);
    ASSERT_NEAR(circles[0].cy, 20.0f, 2.0f);
    ASSERT_NEAR(circles[0].radius, 10.0f, 2.0f);
}

STV_TEST(STVCV, StructureTensorSubpixelCorners) {
    const int32_t W = 50, H = 50;
    std::vector<uint8_t> img(W * H, 0);

    // Create a high-contrast white rectangle from (15, 15) to (35, 35)
    for (int y = 15; y <= 35; ++y) {
        for (int x = 15; x <= 35; ++x) {
            img[y * W + x] = 255;
        }
    }

    auto corners = detect_subpixel_corners_shitomasi(img.data(), W, H, 50, 0.05f, 5.0f);
    ASSERT_TRUE(!corners.empty());
    ASSERT_TRUE(corners.size() >= 4);

    // Verify corners detected near (15, 15), (35, 15), (15, 35), (35, 35)
    bool found_tl = false, found_tr = false, found_bl = false, found_br = false;
    for (const auto& pt : corners) {
        if (std::abs(pt.x - 15.0f) <= 2.5f && std::abs(pt.y - 15.0f) <= 2.5f) found_tl = true;
        if (std::abs(pt.x - 35.0f) <= 2.5f && std::abs(pt.y - 15.0f) <= 2.5f) found_tr = true;
        if (std::abs(pt.x - 15.0f) <= 2.5f && std::abs(pt.y - 35.0f) <= 2.5f) found_bl = true;
        if (std::abs(pt.x - 35.0f) <= 2.5f && std::abs(pt.y - 35.0f) <= 2.5f) found_br = true;
    }
    ASSERT_TRUE(found_tl && found_tr && found_bl && found_br);
}

STV_TEST(STVCV, PyramidalLKOpticalFlowTracking) {
    const int32_t W = 64, H = 64;
    std::vector<uint8_t> prev_img(W * H, 50);
    std::vector<uint8_t> next_img(W * H, 50);

    // Create a 24x24 textured patch at (18, 18) in prev_img
    for (int y = 18; y < 42; ++y) {
        for (int x = 18; x < 42; ++x) {
            prev_img[y * W + x] = static_cast<uint8_t>(100 + ((x * 13 + y * 7) % 150));
        }
    }

    // Shift patch by dx = +2, dy = +1 in next_img
    const int dx = 2, dy = 1;
    for (int y = 18; y < 42; ++y) {
        for (int x = 18; x < 42; ++x) {
            next_img[(y + dy) * W + (x + dx)] = prev_img[y * W + x];
        }
    }

    std::vector<Point2f> prev_pts = {{30.0f, 30.0f}};
    std::vector<Point2f> next_pts;
    std::vector<uint8_t> status;

    calc_optical_flow_pyr_lk(prev_img.data(), next_img.data(), W, H, prev_pts, next_pts, status, 15, 2);

    ASSERT_EQ(status.size(), 1u);
    ASSERT_EQ(status[0], 1u);
    ASSERT_NEAR(next_pts[0].x, 32.0f, 0.75f);
    ASSERT_NEAR(next_pts[0].y, 31.0f, 0.75f);
}

STV_TEST(STVCV, ProjectiveHomographyDLTAndWarp) {
    // 4 source points
    std::vector<Point2f> src_pts = {
        {10.0f, 10.0f},
        {50.0f, 10.0f},
        {50.0f, 50.0f},
        {10.0f, 50.0f}
    };

    // Scaled and shifted destination points
    std::vector<Point2f> dst_pts = {
        {20.0f, 30.0f},
        {100.0f, 30.0f},
        {100.0f, 110.0f},
        {20.0f, 110.0f}
    };

    float H[9];
    std::vector<uint8_t> inliers;
    bool ok = estimate_homography_prosac(src_pts, dst_pts, H, inliers, 2.0f);
    ASSERT_TRUE(ok);
    ASSERT_EQ(inliers.size(), 4u);
    for (uint8_t val : inliers) {
        ASSERT_EQ(val, 1u);
    }

    // Check forward mapping of (10, 10) -> (20, 30)
    float u = H[0] * 10.0f + H[1] * 10.0f + H[2];
    float v = H[3] * 10.0f + H[4] * 10.0f + H[5];
    float w = H[6] * 10.0f + H[7] * 10.0f + H[8];
    ASSERT_NEAR(u / w, 20.0f, 0.5f);
    ASSERT_NEAR(v / w, 30.0f, 0.5f);

    // Test warp perspective
    const int32_t sw = 60, sh = 60;
    std::vector<uint8_t> src_img(sw * sh, 200);
    const int32_t dw = 120, dh = 120;
    std::vector<uint8_t> dst_img(dw * dh, 0);

    warp_perspective_bilinear_simd(src_img.data(), sw, sh, dst_img.data(), dw, dh, H, 0);
    // Center of destination rectangle (60, 70) should be filled with ~200
    ASSERT_NEAR(static_cast<float>(dst_img[70 * dw + 60]), 200.0f, 5.0f);
}

STV_TEST(STVCV, BrownConradyLensUndistortLUT) {
    const int32_t W = 32, H = 32;
    CameraIntrinsics intr;
    intr.fx = 20.0f;
    intr.fy = 20.0f;
    intr.cx = 16.0f;
    intr.cy = 16.0f;
    intr.k1 = 0.05f; // Slight barrel distortion
    intr.k2 = 0.01f;

    auto lut = build_undistort_lut_q16(W, H, intr);
    ASSERT_EQ(lut.width, W);
    ASSERT_EQ(lut.height, H);
    ASSERT_EQ(lut.map_x_q16.size(), static_cast<size_t>(W * H));

    std::vector<uint8_t> src(W * H, 128);
    std::vector<uint8_t> dst(W * H, 0);
    remap_bilinear_q16_simd(src.data(), W, H, dst.data(), W, H, lut, 1, 0);

    // Center pixel should be preserved at ~128
    ASSERT_NEAR(static_cast<float>(dst[16 * W + 16]), 128.0f, 5.0f);
}

STV_TEST(STVCV, TemplateMatchingZNCCIntegral) {
    const int32_t W = 40, H = 40;
    std::vector<uint8_t> img(W * H, 50);

    // Create a 6x6 distinct pattern
    const int32_t TW = 6, TH = 6;
    std::vector<uint8_t> templ(TW * TH, 0);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            templ[y * TW + x] = static_cast<uint8_t>((x == y) ? 240 : 20);
        }
    }

    // Plant template at (x=14, y=18) in img
    const int32_t plant_x = 14, plant_y = 18;
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            img[(plant_y + y) * W + (plant_x + x)] = templ[y * TW + x];
        }
    }

    const int32_t out_w = W - TW + 1;
    const int32_t out_h = H - TH + 1;
    std::vector<float> result(out_w * out_h, 0.0f);
    MatchResult info;

    match_template_zncc(img.data(), W, H, templ.data(), TW, TH, result.data(), &info);

    ASSERT_NEAR(info.max_val, 1.0f, 0.01f);
    ASSERT_EQ(info.max_loc_x, plant_x);
    ASSERT_EQ(info.max_loc_y, plant_y);
}

STV_TEST(STVCV, PoissonSeamlessBlenderRedBlackSOR) {
    const int32_t W = 30, H = 30;
    const int32_t C = 1;
    std::vector<uint8_t> dst(W * H, 50);
    std::vector<uint8_t> out(W * H, 0);

    // Source patch (10x10) with intensity 200
    const int32_t SW = 10, SH = 10;
    std::vector<uint8_t> src(SW * SH, 200);
    std::vector<uint8_t> mask(SW * SH, 0);

    // Mask inside region (circle/inner square)
    for (int y = 2; y < 8; ++y) {
        for (int x = 2; x < 8; ++x) {
            mask[y * SW + x] = 255;
        }
    }

    blend_poisson_seamless(
        src.data(), SW, SH,
        mask.data(),
        dst.data(), W, H,
        out.data(),
        10, 10, C, BlendMode::NORMAL, 40, 1.85f
    );

    // Sınır pikselleri hedef görüntüye (50) yumuşak geçiş yapmalı
    ASSERT_NEAR(static_cast<float>(out[9 * W + 15]), 50.0f, 1.0f);
    ASSERT_NEAR(static_cast<float>(out[10 * W + 10]), 50.0f, 1.0f);

    // İç bölge (15, 15) dikişsiz harmanlanmış olmalı
    ASSERT_TRUE(out[15 * W + 15] > 40 && out[15 * W + 15] < 220);
}


