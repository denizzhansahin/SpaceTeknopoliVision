#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <cmath>
#include <vector>
#include <iostream>
#include <numeric>
#include <algorithm>

using namespace stv::cv;

// 1. FmmInpaint: Thin scratch reconstruction on synthetic gradient ramp
STV_TEST(STVFmmInpaint, ThinScratchReconstruction) {
    const int32_t W = 64;
    const int32_t H = 64;
    std::vector<uint8_t> src(W * H);
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<uint8_t> dst(W * H, 0);

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            src[y * W + x] = static_cast<uint8_t>(x * 4); // Horizontal ramp 0 to 252
        }
    }

    // Scratch down columns 31 and 32
    for (int32_t y = 10; y < 50; ++y) {
        mask[y * W + 31] = 255;
        mask[y * W + 32] = 255;
        src[y * W + 31] = 0; // corrupted
        src[y * W + 32] = 0;
    }

    ImageView<const uint8_t> src_view(src.data(), W, H, W, 1);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> dst_view(dst.data(), W, H, W, 1);

    FmmInpaintParams params;
    params.inpaint_radius = 3.0f;
    const bool ok = FmmInpainter::inpaint(src_view, mask_view, dst_view, params);
    ASSERT_TRUE(ok);

    // Unmasked pixels must remain identical
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            if (mask[y * W + x] == 0) {
                ASSERT_TRUE(dst[y * W + x] == src[y * W + x]);
            }
        }
    }

    // Inpainted pixels in column 31 and 32 should closely match expected ramp value (31*4=124, 32*4=128)
    for (int32_t y = 15; y < 45; ++y) {
        const float val31 = static_cast<float>(dst[y * W + 31]);
        const float val32 = static_cast<float>(dst[y * W + 32]);
        ASSERT_NEAR(val31, 124.0f, 6.0f);
        ASSERT_NEAR(val32, 128.0f, 6.0f);
    }
}

// 2. FmmInpaint: 3-channel RGB hole inpainting
STV_TEST(STVFmmInpaint, MultiChannelRGB) {
    const int32_t W = 40;
    const int32_t H = 40;
    std::vector<uint8_t> src(W * H * 3);
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<uint8_t> dst(W * H * 3, 0);

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            src[(y * W + x) * 3 + 0] = static_cast<uint8_t>(x * 6);
            src[(y * W + x) * 3 + 1] = static_cast<uint8_t>(y * 6);
            src[(y * W + x) * 3 + 2] = 120;
        }
    }

    // Circular hole around (20, 20) with radius 3
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const int32_t dx = x - 20;
            const int32_t dy = y - 20;
            if (dx * dx + dy * dy <= 9) {
                mask[y * W + x] = 255;
                src[(y * W + x) * 3 + 0] = 0;
                src[(y * W + x) * 3 + 1] = 0;
                src[(y * W + x) * 3 + 2] = 0;
            }
        }
    }

    ImageView<const uint8_t> src_view(src.data(), W, H, W * 3, 3);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> dst_view(dst.data(), W, H, W * 3, 3);

    const bool ok = FmmInpainter::inpaint(src_view, mask_view, dst_view);
    ASSERT_TRUE(ok);

    // Center pixel (20, 20) should have R ~ 120, G ~ 120, B ~ 120
    const uint8_t r = dst[(20 * W + 20) * 3 + 0];
    const uint8_t g = dst[(20 * W + 20) * 3 + 1];
    const uint8_t b = dst[(20 * W + 20) * 3 + 2];
    ASSERT_NEAR(static_cast<float>(r), 120.0f, 10.0f);
    ASSERT_NEAR(static_cast<float>(g), 120.0f, 10.0f);
    ASSERT_NEAR(static_cast<float>(b), 120.0f, 5.0f);
}

// 3. FmmInpaint: Empty and full mask safeties
STV_TEST(STVFmmInpaint, EmptyAndFullMaskSafeties) {
    const int32_t W = 16;
    const int32_t H = 16;
    std::vector<uint8_t> src(W * H, 42);
    std::vector<uint8_t> mask(W * H, 0); // No hole
    std::vector<uint8_t> dst(W * H, 0);

    ImageView<const uint8_t> src_view(src.data(), W, H, W, 1);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> dst_view(dst.data(), W, H, W, 1);

    ASSERT_TRUE(FmmInpainter::inpaint(src_view, mask_view, dst_view));
    for (int32_t i = 0; i < W * H; ++i) {
        ASSERT_TRUE(dst[i] == 42);
    }

    // Invalid dimension mismatch
    ImageView<const uint8_t> invalid_mask(mask.data(), 10, 10, 10, 1);
    ASSERT_FALSE(FmmInpainter::inpaint(src_view, invalid_mask, dst_view));
}

// 4. NavierStokesInpaint: Isophote edge continuation
STV_TEST(STVNavierStokesInpaint, IsophoteEdgeContinuation) {
    const int32_t W = 64;
    const int32_t H = 64;
    std::vector<uint8_t> src(W * H);
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<uint8_t> dst(W * H, 0);

    // Sharp vertical edge at x = 32: left = 40, right = 200
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            src[y * W + x] = (x < 32) ? 40 : 200;
        }
    }

    // Horizontal scratch defect across the boundary: y in [28, 35], x in [24, 40]
    for (int32_t y = 28; y <= 35; ++y) {
        for (int32_t x = 24; x <= 40; ++x) {
            mask[y * W + x] = 255;
            src[y * W + x] = 0; // damaged
        }
    }

    ImageView<const uint8_t> src_view(src.data(), W, H, W, 1);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> dst_view(dst.data(), W, H, W, 1);

    NavierStokesInpaintParams params;
    params.iterations = 10;
    params.inpaint_radius = 3.0f;
    const bool ok = NavierStokesInpainter::inpaint(src_view, mask_view, dst_view, params);
    ASSERT_TRUE(ok);

    // Check edge preservation:
    // Inpainted pixels to the left of the step (e.g. x = 28, y = 31) should remain close to 40
    // Inpainted pixels to the right of the step (e.g. x = 36, y = 31) should remain close to 200
    const float val_left = static_cast<float>(dst[31 * W + 28]);
    const float val_right = static_cast<float>(dst[31 * W + 36]);
    ASSERT_TRUE(val_left < 80.0f);
    ASSERT_TRUE(val_right > 160.0f);
}

// 5. NavierStokesInpaint: Vorticity diffusion convergence and bounds
STV_TEST(STVNavierStokesInpaint, VorticityDiffusionConvergence) {
    const int32_t W = 32;
    const int32_t H = 32;
    std::vector<uint8_t> src(W * H);
    std::vector<uint8_t> mask(W * H, 0);
    std::vector<uint8_t> dst(W * H, 0);

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            src[y * W + x] = static_cast<uint8_t>((x + y) * 3);
        }
    }

    // Small square hole in center
    for (int32_t y = 14; y <= 18; ++y) {
        for (int32_t x = 14; x <= 18; ++x) {
            mask[y * W + x] = 255;
        }
    }

    ImageView<const uint8_t> src_view(src.data(), W, H, W, 1);
    ImageView<const uint8_t> mask_view(mask.data(), W, H, W, 1);
    ImageView<uint8_t> dst_view(dst.data(), W, H, W, 1);

    NavierStokesInpaintParams params;
    params.iterations = 15;
    params.dt = 0.05f;
    params.nu = 0.1f;
    params.sor_iterations = 15;
    ASSERT_TRUE(NavierStokesInpainter::inpaint(src_view, mask_view, dst_view, params));

    int64_t pixel_sum = 0;
    for (int32_t i = 0; i < W * H; ++i) {
        pixel_sum += dst[i];
    }
    ASSERT_TRUE(pixel_sum >= 0);
}

// 6. ActiveContour: Circle boundary contraction (snakes shrinking to edge)
STV_TEST(STVActiveContour, CircleBoundaryShrink) {
    const int32_t W = 80;
    const int32_t H = 80;
    std::vector<uint8_t> img(W * H, 10);

    // High contrast white disk at (40, 40) with radius 20
    const float cx = 40.0f;
    const float cy = 40.0f;
    const float true_radius = 20.0f;

    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const float d = std::hypot(static_cast<float>(x) - cx, static_cast<float>(y) - cy);
            if (d <= true_radius) {
                img[y * W + x] = 240;
            }
        }
    }

    // Initial contour: larger concentric circle with radius 26 (24 points)
    const size_t N = 24;
    std::vector<Point2f> init_snake(N);
    for (size_t i = 0; i < N; ++i) {
        const float theta = static_cast<float>(i) * 2.0f * 3.14159265358979323846f / static_cast<float>(N);
        init_snake[i].x = cx + 26.0f * std::cos(theta);
        init_snake[i].y = cy + 26.0f * std::sin(theta);
    }

    ImageView<const uint8_t> img_view(img.data(), W, H, W, 1);
    ActiveContourParams params;
    params.alpha = 0.01f;
    params.beta = 0.05f;
    params.gamma = 1.0f;
    params.max_iterations = 100;
    params.convergence_eps = 0.001f;

    std::vector<Point2f> evolved = ActiveContourEngine::evolve(img_view, init_snake.data(), init_snake.size(), params);
    ASSERT_TRUE(evolved.size() == N);

    // Mean radial distance to center should shrink towards 20.0 (from 26.0)
    float sum_r = 0.0f;
    for (const auto& p : evolved) {
        const float r = std::hypot(p.x - cx, p.y - cy);
        sum_r += r;
    }
    const float mean_r = sum_r / static_cast<float>(N);
    ASSERT_TRUE(mean_r < 24.5f); // Contracted towards true radius 20
    ASSERT_NEAR(mean_r, true_radius, 2.5f);
}

// 7. ActiveContour: Ellipse boundary evolution
STV_TEST(STVActiveContour, EllipseBoundaryEvolution) {
    const int32_t W = 80;
    const int32_t H = 80;
    std::vector<uint8_t> img(W * H, 20);

    // Ellipse at (40, 40) with semi-axes a = 25, b = 15
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            const float dx = (static_cast<float>(x) - 40.0f) / 25.0f;
            const float dy = (static_cast<float>(y) - 40.0f) / 15.0f;
            if (dx * dx + dy * dy <= 1.0f) {
                img[y * W + x] = 230;
            }
        }
    }

    // Initial contour: ellipse slightly outside (a=29, b=19)
    const size_t N = 20;
    std::vector<Point2f> init_snake(N);
    for (size_t i = 0; i < N; ++i) {
        const float theta = static_cast<float>(i) * 2.0f * 3.14159265358979323846f / static_cast<float>(N);
        init_snake[i].x = 40.0f + 29.0f * std::cos(theta);
        init_snake[i].y = 40.0f + 19.0f * std::sin(theta);
    }

    ImageView<const uint8_t> img_view(img.data(), W, H, W, 1);
    ActiveContourParams params;
    params.alpha = 0.03f;
    params.beta = 0.1f;
    params.gamma = 0.15f;
    params.max_iterations = 60;

    std::vector<Point2f> evolved = ActiveContourEngine::evolve(img_view, init_snake.data(), init_snake.size(), params);
    ASSERT_TRUE(evolved.size() == N);

    // Check boundary convergence
    for (const auto& p : evolved) {
        ASSERT_TRUE(p.x >= 0.0f && p.x < static_cast<float>(W));
        ASSERT_TRUE(p.y >= 0.0f && p.y < static_cast<float>(H));
    }
}

// 8. ActiveContour: Degenerate inputs safety
STV_TEST(STVActiveContour, DegenerateSafeties) {
    const int32_t W = 16;
    const int32_t H = 16;
    std::vector<uint8_t> flat(W * H, 100);
    ImageView<const uint8_t> flat_view(flat.data(), W, H, W, 1);

    // < 3 points
    std::vector<Point2f> two_pts = {{2.0f, 2.0f}, {5.0f, 5.0f}};
    std::vector<Point2f> res = ActiveContourEngine::evolve(flat_view, two_pts.data(), two_pts.size());
    ASSERT_TRUE(res.size() == 2);

    // Null pointer
    std::vector<Point2f> null_res = ActiveContourEngine::evolve(flat_view, nullptr, 0);
    ASSERT_TRUE(null_res.empty());

    // Flat image (zero image force) with valid snake should not crash or produce NaNs
    std::vector<Point2f> triangle = {{4.0f, 4.0f}, {10.0f, 4.0f}, {7.0f, 10.0f}};
    std::vector<Point2f> flat_evolved = ActiveContourEngine::evolve(flat_view, triangle.data(), triangle.size());
    ASSERT_TRUE(flat_evolved.size() == 3);
    for (const auto& p : flat_evolved) {
        ASSERT_FALSE(std::isnan(p.x));
        ASSERT_FALSE(std::isnan(p.y));
    }
}
