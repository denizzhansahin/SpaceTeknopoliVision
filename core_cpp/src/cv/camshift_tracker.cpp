#include "stv/cv/camshift_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace stv::cv {

namespace {

// Maps a pixel (1 or 3 channels) to a discrete histogram bin in [0, num_bins - 1]
inline int32_t pixel_to_bin(const uint8_t* ptr, int32_t channels, int32_t num_bins) noexcept {
    if (channels == 1) {
        const int32_t val = static_cast<int32_t>(ptr[0]);
        return std::min(num_bins - 1, (val * num_bins) / 256);
    }

    // 3 channels (RGB / BGR): compute Hue if saturated, else separate achromatic bins
    const float r = static_cast<float>(ptr[0]);
    const float g = static_cast<float>(ptr[1]);
    const float b = static_cast<float>(ptr[2]);

    const float max_c = std::max({r, g, b});
    const float min_c = std::min({r, g, b});
    const float delta = max_c - min_c;

    // Reserve top 2 bins for achromatic (dark and light)
    const int32_t hue_bins = std::max(2, num_bins - 2);

    if (delta < 15.0f || max_c < 20.0f) {
        // Achromatic: split into dark (black/dark gray) and light (white/light gray)
        const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
        return (lum < 128.0f) ? (num_bins - 2) : (num_bins - 1);
    }

    float hue = 0.0f;
    if (max_c == r) {
        hue = 60.0f * std::fmod((g - b) / delta, 6.0f);
    } else if (max_c == g) {
        hue = 60.0f * (((b - r) / delta) + 2.0f);
    } else {
        hue = 60.0f * (((r - g) / delta) + 4.0f);
    }

    if (hue < 0.0f) {
        hue += 360.0f;
    }

    const int32_t bin = static_cast<int32_t>((hue / 360.0f) * hue_bins);
    return std::min(hue_bins - 1, std::max(0, bin));

}

} // namespace

int32_t run_mean_shift(
    const float* prob_map,
    int32_t width,
    int32_t height,
    TrackerRect& window,
    int32_t max_iter,
    float eps
) {
    if (!prob_map || width <= 0 || height <= 0 || window.empty()) {
        return 0;
    }

    // Ensure initial window is inside image boundaries
    window.width = std::min(window.width, width);
    window.height = std::min(window.height, height);
    window.x = std::max(0, std::min(window.x, width - window.width));
    window.y = std::max(0, std::min(window.y, height - window.height));

    const float eps_sq = eps * eps;
    int32_t iters_taken = 0;

    for (int32_t iter = 0; iter < max_iter; ++iter) {
        iters_taken = iter + 1;

        double m00 = 0.0;
        double m10 = 0.0;
        double m01 = 0.0;

        const int32_t y_end = window.y + window.height;
        const int32_t x_end = window.x + window.width;

        for (int32_t y = window.y; y < y_end; ++y) {
            const size_t row_offset = static_cast<size_t>(y) * width;
            for (int32_t x = window.x; x < x_end; ++x) {
                const double p = static_cast<double>(prob_map[row_offset + x]);
                m00 += p;
                m10 += p * static_cast<double>(x);
                m01 += p * static_cast<double>(y);
            }
        }

        if (m00 < 1e-6) {
            // Target lost or zero mass
            break;
        }

        const float xc = static_cast<float>(m10 / m00);
        const float yc = static_cast<float>(m01 / m00);

        const int32_t new_x = std::max(0, std::min(static_cast<int32_t>(std::round(xc - window.width * 0.5f)), width - window.width));
        const int32_t new_y = std::max(0, std::min(static_cast<int32_t>(std::round(yc - window.height * 0.5f)), height - window.height));

        const float dx = static_cast<float>(new_x - window.x);
        const float dy = static_cast<float>(new_y - window.y);

        window.x = new_x;
        window.y = new_y;

        if (dx * dx + dy * dy < eps_sq) {
            break;
        }
    }

    return iters_taken;
}

RotatedRect run_cam_shift(
    const float* prob_map,
    int32_t width,
    int32_t height,
    TrackerRect& window,
    int32_t max_iter,
    float eps
) {
    if (!prob_map || width <= 0 || height <= 0 || window.empty()) {
        return RotatedRect{};
    }

    // 1. Run MeanShift to find center of mass
    run_mean_shift(prob_map, width, height, window, max_iter, eps);

    // 2. Compute 0th, 1st, and 2nd central moments in final window
    double m00 = 0.0;
    double m10 = 0.0;
    double m01 = 0.0;

    const int32_t y_end = window.y + window.height;
    const int32_t x_end = window.x + window.width;

    for (int32_t y = window.y; y < y_end; ++y) {
        const size_t row_offset = static_cast<size_t>(y) * width;
        for (int32_t x = window.x; x < x_end; ++x) {
            const double p = static_cast<double>(prob_map[row_offset + x]);
            m00 += p;
            m10 += p * static_cast<double>(x);
            m01 += p * static_cast<double>(y);
        }
    }

    RotatedRect box;
    if (m00 < 1e-6) {
        box.center = {window.x + window.width * 0.5f, window.y + window.height * 0.5f};
        box.width = static_cast<float>(window.width);
        box.height = static_cast<float>(window.height);
        box.angle_deg = 0.0f;
        return box;
    }

    const double xc = m10 / m00;
    const double yc = m01 / m00;

    double mu20 = 0.0;
    double mu02 = 0.0;
    double mu11 = 0.0;

    for (int32_t y = window.y; y < y_end; ++y) {
        const size_t row_offset = static_cast<size_t>(y) * width;
        const double dy = static_cast<double>(y) - yc;
        for (int32_t x = window.x; x < x_end; ++x) {
            const double p = static_cast<double>(prob_map[row_offset + x]);
            const double dx = static_cast<double>(x) - xc;
            mu20 += dx * dx * p;
            mu02 += dy * dy * p;
            mu11 += dx * dy * p;
        }
    }

    const double a = mu20 / m00;
    const double b = 2.0 * mu11 / m00;
    const double c = mu02 / m00;

    const double diff = a - c;
    const double delta = std::sqrt(b * b + diff * diff);

    const double lambda1 = std::max(0.0, (a + c + delta) * 0.5);
    const double lambda2 = std::max(0.0, (a + c - delta) * 0.5);

    // Bradski's CamShift axis dimensions
    const float major_axis = static_cast<float>(2.0 * std::sqrt(std::max(0.0, 2.0 * lambda1)));
    const float minor_axis = static_cast<float>(2.0 * std::sqrt(std::max(0.0, 2.0 * lambda2)));

    // Orientation angle in degrees
    const double angle_rad = 0.5 * std::atan2(b, diff);
    const float angle_deg = static_cast<float>(angle_rad * 180.0 / std::numbers::pi);

    box.center = {static_cast<float>(xc), static_cast<float>(yc)};
    box.width = std::max(4.0f, minor_axis);
    box.height = std::max(4.0f, major_axis);
    box.angle_deg = angle_deg;

    // Adapt window dimensions for next frame
    const int32_t adapt_w = std::max(4, std::min(width, static_cast<int32_t>(std::round(major_axis * 1.1f))));
    const int32_t adapt_h = std::max(4, std::min(height, static_cast<int32_t>(std::round(minor_axis * 1.1f))));

    window.width = adapt_w;
    window.height = adapt_h;
    window.x = std::max(0, std::min(static_cast<int32_t>(std::round(xc - adapt_w * 0.5f)), width - adapt_w));
    window.y = std::max(0, std::min(static_cast<int32_t>(std::round(yc - adapt_h * 0.5f)), height - adapt_h));

    return box;
}

bool ColorHistogramTracker::init(
    const uint8_t* image,
    int32_t width,
    int32_t height,
    int32_t channels,
    TrackerRect roi,
    const TrackerParams& params
) {
    if (!image || width <= 0 || height <= 0 || channels <= 0 || roi.empty()) {
        initialized_ = false;
        return false;
    }

    params_ = params;
    channels_ = channels;

    // Constrain ROI to image
    roi.width = std::min(roi.width, width);
    roi.height = std::min(roi.height, height);
    roi.x = std::max(0, std::min(roi.x, width - roi.width));
    roi.y = std::max(0, std::min(roi.y, height - roi.height));

    current_window_ = roi;
    model_hist_.assign(params_.num_bins, 0.0f);

    const int32_t y_end = roi.y + roi.height;
    const int32_t x_end = roi.x + roi.width;
    double sum = 0.0;

    for (int32_t y = roi.y; y < y_end; ++y) {
        const size_t row_offset = (static_cast<size_t>(y) * width) * channels;
        for (int32_t x = roi.x; x < x_end; ++x) {
            const uint8_t* px = image + row_offset + (static_cast<size_t>(x) * channels);
            const int32_t bin = pixel_to_bin(px, channels, params_.num_bins);
            model_hist_[bin] += 1.0f;
            sum += 1.0;
        }
    }

    if (sum < 1e-6) {
        initialized_ = false;
        return false;
    }

    // Normalize histogram so sum(model_hist_) == 1.0
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (float& val : model_hist_) {
        val *= inv_sum;
    }

    initialized_ = true;
    return true;
}

void ColorHistogramTracker::compute_backprojection(
    const uint8_t* image,
    int32_t width,
    int32_t height,
    int32_t channels,
    std::vector<float>& backproj_out
) const {
    const size_t sz = static_cast<size_t>(width) * height;
    backproj_out.assign(sz, 0.0f);
    if (!image || !initialized_ || model_hist_.empty()) return;

    for (int32_t y = 0; y < height; ++y) {
        const size_t row_offset = (static_cast<size_t>(y) * width) * channels;
        const size_t out_row = static_cast<size_t>(y) * width;
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t* px = image + row_offset + (static_cast<size_t>(x) * channels);
            const int32_t bin = pixel_to_bin(px, channels, params_.num_bins);
            backproj_out[out_row + x] = model_hist_[bin];
        }
    }
}

TrackingResult ColorHistogramTracker::update(
    const uint8_t* image,
    int32_t width,
    int32_t height,
    int32_t channels
) {
    TrackingResult result;
    if (!image || !initialized_ || width <= 0 || height <= 0) {
        result.tracked = false;
        return result;
    }

    // 1. Calculate Backprojection probability map
    std::vector<float> prob_map;
    compute_backprojection(image, width, height, channels, prob_map);

    // 2. Run CamShift
    TrackerRect track_win = current_window_;
    const RotatedRect adapted_box = run_cam_shift(
        prob_map.data(),
        width,
        height,
        track_win,
        params_.max_iterations,
        params_.epsilon
    );

    // 3. Extract candidate histogram in new window and compute Bhattacharyya similarity
    std::vector<float> cand_hist(params_.num_bins, 0.0f);
    const int32_t y_end = track_win.y + track_win.height;
    const int32_t x_end = track_win.x + track_win.width;
    double cand_sum = 0.0;

    for (int32_t y = track_win.y; y < y_end; ++y) {
        const size_t row_offset = (static_cast<size_t>(y) * width) * channels;
        for (int32_t x = track_win.x; x < x_end; ++x) {
            const uint8_t* px = image + row_offset + (static_cast<size_t>(x) * channels);
            const int32_t bin = pixel_to_bin(px, channels, params_.num_bins);
            cand_hist[bin] += 1.0f;
            cand_sum += 1.0;
        }
    }

    float bhattacharyya = 0.0f;
    if (cand_sum > 1e-6) {
        const float inv_cand = static_cast<float>(1.0 / cand_sum);
        for (size_t b = 0; b < model_hist_.size(); ++b) {
            cand_hist[b] *= inv_cand;
            bhattacharyya += std::sqrt(model_hist_[b] * cand_hist[b]);
        }
    }

    current_window_ = track_win;

    result.window = track_win;
    result.box = adapted_box;
    result.confidence = bhattacharyya;
    result.tracked = (bhattacharyya >= params_.min_confidence);

    return result;
}

} // namespace stv::cv
