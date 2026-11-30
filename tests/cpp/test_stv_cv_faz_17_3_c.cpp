#include "test_framework.hpp"
#include "stv/cv/stv_cv.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <unordered_set>

using namespace stv::cv;

// 1. EDT Peaks: Separation of two overlapping synthetic disks
STV_TEST(STVEDTPeaks, TwoOverlappingDisks) {
    const int32_t width = 100;
    const int32_t height = 100;
    std::vector<uint8_t> mask(width * height, 0);

    // Two overlapping disks centered at (35, 50) and (65, 50) with radius 16
    const float c1x = 35.0f, c1y = 50.0f;
    const float c2x = 65.0f, c2y = 50.0f;
    const float r = 16.0f;

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            float d1_sq = (x - c1x) * (x - c1x) + (y - c1y) * (y - c1y);
            float d2_sq = (x - c2x) * (x - c2x) + (y - c2y) * (y - c2y);
            if (d1_sq <= r * r || d2_sq <= r * r) {
                mask[y * width + x] = 255;
            }
        }
    }

    std::vector<float> edt(width * height, 0.0f);
    compute_exact_edt_2d(mask.data(), edt.data(), width, height);

    DistancePeakParams params;
    params.min_distance = 15.0f;
    params.min_peak_height = 5.0f;
    params.relative_threshold = 0.5f;

    auto res = extract_distance_peaks(edt.data(), width, height, params);

    ASSERT_EQ(static_cast<int32_t>(res.peaks.size()), 2);
    ASSERT_NEAR(res.max_distance, r, 2.0f);

    // Verify peak locations close to c1 and c2
    bool found_c1 = false;
    bool found_c2 = false;

    for (const auto& p : res.peaks) {
        if (std::abs(p.x - c1x) <= 2.0f && std::abs(p.y - c1y) <= 2.0f) {
            found_c1 = true;
        }
        if (std::abs(p.x - c2x) <= 2.0f && std::abs(p.y - c2y) <= 2.0f) {
            found_c2 = true;
        }
    }

    ASSERT_TRUE(found_c1);
    ASSERT_TRUE(found_c2);

    // Check marker map values
    int32_t marker_count = 0;
    for (int32_t v : res.marker_map) {
        if (v > 0) marker_count++;
    }
    ASSERT_EQ(marker_count, 2);
}

// 2. EDT Peaks: Flat plateau square resolution to single centroid
STV_TEST(STVEDTPeaks, FlatPlateauSquare) {
    const int32_t width = 60;
    const int32_t height = 60;
    std::vector<float> edt(width * height, 1.0f);

    // Create a flat plateau of value 12.0f in [25..35] x [25..35]
    for (int32_t y = 25; y <= 35; ++y) {
        for (int32_t x = 25; x <= 35; ++x) {
            edt[y * width + x] = 12.0f;
        }
    }

    DistancePeakParams params;
    params.min_distance = 5.0f;
    params.min_peak_height = 8.0f;

    auto res = extract_distance_peaks(edt.data(), width, height, params);

    // Plateau must be resolved to exactly 1 peak
    ASSERT_EQ(static_cast<int32_t>(res.peaks.size()), 1);
    ASSERT_NEAR(res.peaks[0].x, 30.0f, 1.0f); // Center of [25..35]
    ASSERT_NEAR(res.peaks[0].y, 30.0f, 1.0f);
    ASSERT_NEAR(res.peaks[0].value, 12.0f, 0.01f);
}

// 3. Watershed: Separation of two touching circular basins
STV_TEST(STVWatershed, TwoTouchingCirclesSeparation) {
    const int32_t width = 80;
    const int32_t height = 80;

    // Inverted distance elevation: centers (25, 40) and (55, 40)
    std::vector<uint8_t> elevation(width * height, 200);
    const float c1x = 25.0f, c1y = 40.0f;
    const float c2x = 55.0f, c2y = 40.0f;
    const float max_rad = 18.0f;

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            float d1 = std::sqrt((x - c1x) * (x - c1x) + (y - c1y) * (y - c1y));
            float d2 = std::sqrt((x - c2x) * (x - c2x) + (y - c2y) * (y - c2y));
            float d_min = std::min(d1, d2);
            if (d_min <= max_rad) {
                // Minimum elevation at centers, rising outward
                elevation[y * width + x] = static_cast<uint8_t>(std::clamp(d_min * 10.0f, 0.0f, 255.0f));
            }
        }
    }

    // Seed markers: marker 1 at (25, 40), marker 2 at (55, 40)
    std::vector<int32_t> markers(width * height, 0);
    markers[static_cast<int32_t>(c1y) * width + static_cast<int32_t>(c1x)] = 1;
    markers[static_cast<int32_t>(c2y) * width + static_cast<int32_t>(c2x)] = 2;

    WatershedParams params;
    params.connectivity = WatershedConnectivity::FOUR;
    params.produce_boundaries = true;

    auto res = segment_watershed(elevation.data(), markers.data(), width, height, params);

    ASSERT_EQ(res.num_labels, 2);
    // Verified that centers retain their respective marker labels
    ASSERT_EQ(res.labels[static_cast<int32_t>(c1y) * width + static_cast<int32_t>(c1x)], 1);
    ASSERT_EQ(res.labels[static_cast<int32_t>(c2y) * width + static_cast<int32_t>(c2x)], 2);
}

// 4. Watershed: Boundary sentinel consistency along ridgeline
STV_TEST(STVWatershed, SentinelBoundaryConsistency) {
    const int32_t width = 60;
    const int32_t height = 60;

    std::vector<uint8_t> elevation(width * height, 50);
    // Gradient ridge along center x=30
    for (int32_t y = 0; y < height; ++y) {
        elevation[y * width + 30] = 220;
    }

    std::vector<int32_t> markers(width * height, 0);
    // Left marker = 1, Right marker = 2
    markers[30 * width + 10] = 1;
    markers[30 * width + 50] = 2;

    WatershedParams params;
    params.connectivity = WatershedConnectivity::FOUR;
    params.produce_boundaries = true;
    params.boundary_label = -1;

    auto res = segment_watershed(elevation.data(), markers.data(), width, height, params);

    // Along x=30, there should be watershed boundary labels (-1)
    bool found_boundary = false;
    for (int32_t y = 10; y <= 50; ++y) {
        if (res.labels[y * width + 30] == -1) {
            found_boundary = true;
            break;
        }
    }
    ASSERT_TRUE(found_boundary);
}

// 5. SLIC: Color boundary adherence on vertical split image
STV_TEST(STVSLIC, UniformGridAndColorAdherence) {
    const int32_t width = 80;
    const int32_t height = 80;
    std::vector<uint8_t> rgb(width * height * 3, 0);

    // Left half is vibrant Red (240, 20, 20), Right half is vibrant Blue (20, 20, 240)
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const int32_t idx = (y * width + x) * 3;
            if (x < 40) {
                rgb[idx + 0] = 240;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 20;
            } else {
                rgb[idx + 0] = 20;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 240;
            }
        }
    }

    SlicParams params;
    params.num_superpixels = 16;
    params.compactness = 10.0f;
    params.max_iterations = 5;

    auto res = segment_slic(rgb.data(), width, height, params);

    ASSERT_TRUE(res.num_superpixels >= 8);
    ASSERT_EQ(static_cast<int32_t>(res.labels.size()), width * height);

    // Check boundary adherence: No single superpixel label should span both x=15 and x=65
    std::unordered_set<int32_t> left_labels;
    std::unordered_set<int32_t> right_labels;

    for (int32_t y = 10; y < height - 10; ++y) {
        left_labels.insert(res.labels[y * width + 15]);
        right_labels.insert(res.labels[y * width + 65]);
    }

    for (int32_t lab : left_labels) {
        ASSERT_TRUE(right_labels.find(lab) == right_labels.end());
    }
}

// 6. SLIC: Contiguous label validation
STV_TEST(STVSLIC, ContiguousLabelValidation) {
    const int32_t width = 64;
    const int32_t height = 64;
    std::vector<uint8_t> rgb(width * height * 3, 120);

    SlicParams params;
    params.num_superpixels = 25;
    params.compactness = 12.0f;
    params.max_iterations = 4;

    auto res = segment_slic(rgb.data(), width, height, params);

    ASSERT_TRUE(res.num_superpixels > 0);

    // Check that every label in [0, num_superpixels - 1] is present
    std::vector<int32_t> present(res.num_superpixels, 0);
    for (int32_t lab : res.labels) {
        ASSERT_TRUE(lab >= 0);
        ASSERT_TRUE(lab < res.num_superpixels);
        present[lab] = 1;
    }

    for (int32_t k = 0; k < res.num_superpixels; ++k) {
        ASSERT_EQ(present[k], 1);
    }
}

// 7. GrabCut: Foreground-background bipartite segmentation
STV_TEST(STVGrabCut, SyntheticForegroundBackgroundBipartition) {
    const int32_t width = 60;
    const int32_t height = 60;
    std::vector<uint8_t> rgb(width * height * 3, 0);

    // Background: Green grass (30, 180, 30)
    // Foreground: Red ball/box [20..40] x [20..40] (220, 25, 25)
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const int32_t idx = (y * width + x) * 3;
            if (x >= 20 && x <= 40 && y >= 20 && y <= 40) {
                rgb[idx + 0] = 220;
                rgb[idx + 1] = 25;
                rgb[idx + 2] = 25;
            } else {
                rgb[idx + 0] = 30;
                rgb[idx + 1] = 180;
                rgb[idx + 2] = 30;
            }
        }
    }

    RectROI roi{15, 15, 30, 30}; // Bounding box enclosing the red box
    GrabCutParams params;
    params.iterations = 3;
    params.lambda = 50.0f;

    auto res = segment_grabcut(rgb.data(), width, height, roi, params);

    ASSERT_EQ(static_cast<int32_t>(res.mask.size()), width * height);

    // Outside ROI must strictly remain DEFINITE_BG (0)
    for (int32_t y = 0; y < 15; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            ASSERT_EQ(res.mask[y * width + x], static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_BG));
        }
    }

    // Inside center of red box [24..36] x [24..36], must be segmented as foreground
    int32_t fg_count = 0;
    int32_t test_pixels = 0;
    for (int32_t y = 24; y <= 36; ++y) {
        for (int32_t x = 24; x <= 36; ++x) {
            const auto m = static_cast<GrabCutMaskClass>(res.mask[y * width + x]);
            if (m == GrabCutMaskClass::PROBABLE_FG || m == GrabCutMaskClass::DEFINITE_FG) {
                fg_count++;
            }
            test_pixels++;
        }
    }

    const float fg_ratio = static_cast<float>(fg_count) / static_cast<float>(test_pixels);
    ASSERT_TRUE(fg_ratio >= 0.90f);
}

// 8. GrabCut: Hard labels preservation guarantee
STV_TEST(STVGrabCut, HardLabelsPreservation) {
    const int32_t width = 40;
    const int32_t height = 40;
    std::vector<uint8_t> rgb(width * height * 3, 100);

    std::vector<uint8_t> initial_mask(width * height, static_cast<uint8_t>(GrabCutMaskClass::PROBABLE_BG));

    // Mark explicit hard brush pixels
    initial_mask[5 * width + 5] = static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_BG);
    initial_mask[20 * width + 20] = static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_FG);

    RectROI dummy_roi{0, 0, width, height};
    GrabCutParams params;
    params.iterations = 2;

    auto res = segment_grabcut(rgb.data(), width, height, dummy_roi, params, initial_mask.data());

    ASSERT_EQ(res.mask[5 * width + 5], static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_BG));
    ASSERT_EQ(res.mask[20 * width + 20], static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_FG));
}
