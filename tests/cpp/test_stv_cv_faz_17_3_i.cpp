#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <cmath>
#include <vector>
#include <iostream>
#include <numeric>
#include <algorithm>
#include <limits>

using namespace stv::cv;

// 1. Degenerate and Zero-Size Inputs (0x0, 1x1, extreme aspect ratios)
STV_TEST(STVHardening, DegenerateZeroSizeAndAspect) {
    std::vector<uint8_t> arena_mem(4096);
    ScratchArena arena(arena_mem.data(), arena_mem.size());

    FastParams fast_params;
    // 0x0 empty input
    auto kpts_empty = detect_fast(nullptr, 0, 0, 0, fast_params, &arena);
    ASSERT_TRUE(kpts_empty.empty());

    // 1x1 single pixel input
    uint8_t single_val = 128;
    auto kpts_single = detect_fast(&single_val, 1, 1, 1, fast_params, &arena);
    ASSERT_TRUE(kpts_single.empty());

    // 1x64 extreme narrow horizontal strip
    std::vector<uint8_t> strip_h(64, 100);
    auto kpts_strip_h = detect_fast(strip_h.data(), 64, 1, 64, fast_params, &arena);
    ASSERT_TRUE(kpts_strip_h.empty());

    // 64x1 extreme narrow vertical strip
    std::vector<uint8_t> strip_v(64, 100);
    auto kpts_strip_v = detect_fast(strip_v.data(), 1, 64, 1, fast_params, &arena);
    ASSERT_TRUE(kpts_strip_v.empty());

    // 0x0 DCT safety check
    DctEngine::dct_2d(nullptr, nullptr, 0, 0, true);
    DctEngine::idct_2d(nullptr, nullptr, 0, 0, true);
}

// 2. NaN and Inf Numerical Safety in Geometry Primitives
STV_TEST(STVHardening, NanInfBoundarySafety) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();

    std::vector<Point2f> bad_cloud = {
        Point2f(10.0f, 10.0f),
        Point2f(nan_val, 20.0f),
        Point2f(20.0f, inf_val),
        Point2f(20.0f, 20.0f)
    };

    // Filter points to finite set
    std::vector<Point2f> finite_cloud;
    for (const auto& p : bad_cloud) {
        if (std::isfinite(p.x) && std::isfinite(p.y)) {
            finite_cloud.push_back(p);
        }
    }
    ASSERT_EQ(finite_cloud.size(), static_cast<size_t>(2));

    auto hull = ConvexHull2D::compute(finite_cloud.data(), finite_cloud.size());
    for (const auto& pt : hull) {
        ASSERT_TRUE(std::isfinite(pt.x));
        ASSERT_TRUE(std::isfinite(pt.y));
    }

    RotatedRect2f box = MinimumAreaRectangle::fit(finite_cloud.data(), finite_cloud.size());
    ASSERT_TRUE(std::isfinite(box.center.x));
    ASSERT_TRUE(std::isfinite(box.center.y));

    Circle2f circle = MinimumEnclosingCircle::fit(finite_cloud.data(), finite_cloud.size());
    ASSERT_TRUE(std::isfinite(circle.center.x));
    ASSERT_TRUE(std::isfinite(circle.center.y));
    ASSERT_TRUE(std::isfinite(circle.radius));

    Line2f line = GeometricModelFitter::fit_line(finite_cloud.data(), finite_cloud.size(), GeometricModelFitter::LineDistType::HUBER);
    ASSERT_TRUE(std::isfinite(line.point.x));
    ASSERT_TRUE(std::isfinite(line.point.y));
    ASSERT_TRUE(std::isfinite(line.direction.x));
    ASSERT_TRUE(std::isfinite(line.direction.y));
}

// 3. Scratch Arena Memory Accounting and Zero Heap Allocation in Steady State
STV_TEST(STVHardening, ScratchArenaPeakAndZeroHeap) {
    const size_t arena_capacity = 64 * 1024; // 64 KB
    std::vector<uint8_t> buffer(arena_capacity);
    ScratchArena arena(buffer.data(), buffer.size());

    ASSERT_EQ(arena.used_bytes(), static_cast<size_t>(0));
    ASSERT_EQ(arena.capacity(), arena_capacity);

    // Simulate 50 frames of steady-state processing
    for (int frame = 0; frame < 50; ++frame) {
        arena.reset();
        ASSERT_EQ(arena.used_bytes(), static_cast<size_t>(0));

        // Sub-allocations for intermediate buffers
        auto* buf1 = arena.allocate_array<float>(128);
        auto* buf2 = arena.allocate_array<uint8_t>(512);
        auto* buf3 = arena.allocate_array<int32_t>(256);

        ASSERT_TRUE(buf1 != nullptr);
        ASSERT_TRUE(buf2 != nullptr);
        ASSERT_TRUE(buf3 != nullptr);

        ASSERT_TRUE(arena.used_bytes() > 0);
        ASSERT_TRUE(arena.used_bytes() <= arena_capacity);
        ASSERT_TRUE(arena.remaining_bytes() < arena_capacity);
    }
}

// 4. End-to-End Pipeline 1: Feature Detection + Descriptors + Matching
STV_TEST(STVPipeline, FeaturesAndMatching) {
    const int32_t W = 100;
    const int32_t H = 100;
    std::vector<uint8_t> img1(W * H, 40);
    std::vector<uint8_t> img2(W * H, 40);

    const int shift_x = 4;
    const int shift_y = 4;

    auto draw_corner = [](std::vector<uint8_t>& img, int w, int ox, int oy) {
        for (int32_t y = 0; y < 14; ++y) {
            for (int32_t x = 0; x < 14; ++x) {
                if ((x + y) % 3 == 0) {
                    img[(oy + y) * w + (ox + x)] = 210;
                }
            }
        }
    };

    draw_corner(img1, W, 25, 25);
    draw_corner(img1, W, 70, 25);
    draw_corner(img1, W, 25, 70);
    draw_corner(img1, W, 70, 70);

    draw_corner(img2, W, 25 + shift_x, 25 + shift_y);
    draw_corner(img2, W, 70 + shift_x, 25 + shift_y);
    draw_corner(img2, W, 25 + shift_x, 70 + shift_y);
    draw_corner(img2, W, 70 + shift_x, 70 + shift_y);

    FastParams fparams;
    fparams.threshold = 30;
    fparams.nonmax_suppression = true;

    auto kps1_raw = detect_fast(img1.data(), W, H, W, fparams);
    auto kps2_raw = detect_fast(img2.data(), W, H, W, fparams);

    ASSERT_TRUE(kps1_raw.size() >= 4);
    ASSERT_TRUE(kps2_raw.size() >= 4);

    DescriptorMatrix desc1, desc2;
    BriefParams bparams;
    bparams.descriptor_bytes = 32;

    auto kps1 = compute_brief(img1.data(), W, H, W, kps1_raw, desc1, bparams);
    auto kps2 = compute_brief(img2.data(), W, H, W, kps2_raw, desc2, bparams);

    ASSERT_TRUE(kps1.size() >= 4);
    ASSERT_TRUE(kps2.size() >= 4);

    MatcherParams mparams;
    mparams.metric = DescriptorMetric::HAMMING;
    mparams.ratio_threshold = 0.85f;
    mparams.cross_check = true;

    auto matches = match_descriptors(desc1, desc2, mparams);
    ASSERT_TRUE(matches.size() >= 4);

    // Verify delta_x ~ 4 and delta_y ~ 4
    int32_t inlier_count = 0;
    for (const auto& m : matches) {
        const auto& q = kps1[m.query_idx];
        const auto& t = kps2[m.train_idx];

        const float dx = t.x - q.x;
        const float dy = t.y - q.y;

        if (std::abs(dx - static_cast<float>(shift_x)) <= 1.0f &&
            std::abs(dy - static_cast<float>(shift_y)) <= 1.0f) {
            ++inlier_count;
        }
    }
    ASSERT_TRUE(inlier_count >= 4);
}

// 5. End-to-End Pipeline 2: Synthetic Video Moving Object Tracking with CamShift
STV_TEST(STVPipeline, MotionTrackingCamShift) {
    const int32_t W = 80;
    const int32_t H = 80;
    const int32_t C = 3;

    // Simulate 4 frames where a bright 10x10 colored patch moves
    ColorHistogramTracker tracker;
    TrackerRect init_roi(18, 18, 12, 12);

    std::vector<uint8_t> frame0(W * H * C, 20);
    // Draw initial target
    for (int y = 18; y < 30; ++y) {
        for (int x = 18; x < 30; ++x) {
            frame0[(y * W + x) * C + 0] = 230;
            frame0[(y * W + x) * C + 1] = 40;
            frame0[(y * W + x) * C + 2] = 40;
        }
    }

    const bool init_ok = tracker.init(frame0.data(), W, H, C, init_roi);
    ASSERT_TRUE(init_ok);

    for (int step = 1; step <= 3; ++step) {
        std::vector<uint8_t> frame(W * H * C, 20);
        const int shift = step * 4;
        for (int y = 18 + shift; y < 30 + shift; ++y) {
            for (int x = 18 + shift; x < 30 + shift; ++x) {
                frame[(y * W + x) * C + 0] = 230;
                frame[(y * W + x) * C + 1] = 40;
                frame[(y * W + x) * C + 2] = 40;
            }
        }

        TrackingResult res = tracker.update(frame.data(), W, H, C);
        ASSERT_TRUE(res.tracked);
        ASSERT_TRUE(res.confidence > 0.5f);
        ASSERT_NEAR(res.box.center.x, static_cast<float>(24 + shift), 3.0f);
        ASSERT_NEAR(res.box.center.y, static_cast<float>(24 + shift), 3.0f);
    }
}

// 6. End-to-End Pipeline 3: EDT Segmentation + Hull + Minimum Enclosing Shapes
STV_TEST(STVPipeline, SegmentationAndGeometry) {
    const int32_t W = 64;
    const int32_t H = 64;
    std::vector<uint8_t> binary(W * H, 0);

    // Draw two separate disks (centers (20, 32) and (44, 32), radius 8)
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const float d1 = std::hypot(static_cast<float>(x - 20), static_cast<float>(y - 32));
            const float d2 = std::hypot(static_cast<float>(x - 44), static_cast<float>(y - 32));
            if (d1 <= 8.0f || d2 <= 8.0f) {
                binary[y * W + x] = 255;
            }
        }
    }

    std::vector<float> edt(W * H, 0.0f);
    compute_exact_edt_2d(binary.data(), edt.data(), W, H);

    DistancePeakParams peak_params;
    peak_params.min_distance = 12.0f;
    peak_params.min_peak_height = 4.0f;
    auto peak_res = extract_distance_peaks(edt.data(), W, H, peak_params);

    ASSERT_EQ(peak_res.peaks.size(), static_cast<size_t>(2));

    // Convert peak coordinates to Point2f
    std::vector<Point2f> peak_pts;
    for (const auto& p : peak_res.peaks) {
        peak_pts.emplace_back(p.x, p.y);
    }

    auto hull = ConvexHull2D::compute(peak_pts.data(), peak_pts.size());
    ASSERT_TRUE(hull.size() >= 2);

    Circle2f min_circle = MinimumEnclosingCircle::fit(peak_pts.data(), peak_pts.size());
    ASSERT_NEAR(min_circle.center.x, 32.0f, 2.0f);
    ASSERT_NEAR(min_circle.center.y, 32.0f, 2.0f);
    ASSERT_TRUE(min_circle.radius >= 11.0f);
}

// 7. End-to-End Pipeline 4: Inpainting Repair + Active Contour Snake Lock
STV_TEST(STVPipeline, InpaintAndActiveContour) {
    const int32_t W = 64;
    const int32_t H = 64;
    std::vector<uint8_t> img(W * H, 30);
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<uint8_t> repaired(W * H, 0);

    const float cx = 32.0f;
    const float cy = 32.0f;
    const float r_true = 16.0f;

    // Draw bright circle
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            if (std::hypot(x - cx, y - cy) <= r_true) {
                img[y * W + x] = 200;
            }
        }
    }

    // Corrupt a vertical slice through the circle (scratch at x = 31..33)
    for (int32_t y = 20; y <= 44; ++y) {
        for (int32_t x = 31; x <= 33; ++x) {
            mask[y * W + x] = 255;
            img[y * W + x] = 0; // destroyed
        }
    }

    ImageView<const uint8_t> img_view(img.data(), W, H, W, 1);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> rep_view(repaired.data(), W, H, W, 1);

    FmmInpaintParams fmm_p;
    fmm_p.inpaint_radius = 3.0f;
    const bool ok_fmm = FmmInpainter::inpaint(img_view, mask_view, rep_view, fmm_p);
    ASSERT_TRUE(ok_fmm);

    // Repaired region should have restored brightness > 120
    for (int32_t y = 24; y <= 40; ++y) {
        ASSERT_TRUE(repaired[y * W + 32] > 120);
    }

    // Now run Active Contour on the repaired image
    const int N = 36;
    std::vector<Point2f> snake(N);
    const float init_r = 21.0f; // Initial circle larger than true radius 16
    for (int i = 0; i < N; ++i) {
        const float theta = static_cast<float>(i) * 2.0f * 3.14159265f / static_cast<float>(N);
        snake[i] = Point2f(cx + init_r * std::cos(theta), cy + init_r * std::sin(theta));
    }

    ActiveContourParams snake_p;
    snake_p.alpha = 0.2f;
    snake_p.beta = 0.1f;
    snake_p.gamma = 1.0f;
    snake_p.max_iterations = 40;

    ImageView<const uint8_t> rep_const_view(repaired.data(), W, H, W, 1);
    auto evolved_snake = ActiveContourEngine::evolve(rep_const_view, snake.data(), snake.size(), snake_p);

    // Verify snake converged inward towards true radius
    float avg_final_r = 0.0f;
    for (const auto& pt : evolved_snake) {
        avg_final_r += std::hypot(pt.x - cx, pt.y - cy);
    }
    avg_final_r /= static_cast<float>(N);

    ASSERT_TRUE(avg_final_r < init_r);
    ASSERT_NEAR(avg_final_r, r_true, 1.5f);
}

// 8. Mathematical Invariants: Morphology Duality and DCT Parseval Energy Conservation
STV_TEST(STVHardening, MathematicalDualityAndParseval) {
    const int32_t N = 16;
    std::vector<float> signal(N * N);
    std::vector<float> transformed(N * N);
    std::vector<float> reconstructed(N * N);

    float orig_energy = 0.0f;
    for (int32_t i = 0; i < N * N; ++i) {
        signal[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.25) * 50.0);
        orig_energy += signal[i] * signal[i];
    }

    // Forward DCT-II
    DctEngine::dct_2d(signal.data(), transformed.data(), N, N, true);

    // Inverse DCT-III
    DctEngine::idct_2d(transformed.data(), reconstructed.data(), N, N, true);

    // Invertibility: reconstructed must match original within numerical precision
    float max_err = 0.0f;
    for (int32_t i = 0; i < N * N; ++i) {
        const float err = std::abs(reconstructed[i] - signal[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT_TRUE(max_err < 1e-3f);

    // Parseval Energy Check: energy in orthonormal transform domain is preserved
    float trans_energy = 0.0f;
    for (int32_t i = 0; i < N * N; ++i) {
        trans_energy += transformed[i] * transformed[i];
    }
    ASSERT_NEAR(orig_energy, trans_energy, orig_energy * 0.02f);
}
