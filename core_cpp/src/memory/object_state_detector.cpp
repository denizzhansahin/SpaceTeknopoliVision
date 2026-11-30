// core_cpp/src/memory/object_state_detector.cpp
#include "stv/memory/object_state_detector.hpp"

namespace stv::memory {

CropChangeMetrics ObjectStateDetector::compute_crop_change(
    const uint8_t* prev_crop,
    const uint8_t* curr_crop,
    size_t width,
    size_t height,
    size_t channels
) noexcept {
    CropChangeMetrics metrics;
    if (!prev_crop || !curr_crop || width == 0 || height == 0 || channels == 0) {
        return metrics;
    }

    size_t total_pixels = width * height;
    double sum_abs_diff = 0.0;
    double sum_brightness = 0.0;
    size_t glare_pixels = 0;
    double sum_edge_diff = 0.0;

    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            size_t idx = (y * width + x) * channels;
            
            // Luminance estimation: 0.299 R + 0.587 G + 0.114 B (or gray if 1 channel)
            double lum_prev = 0.0;
            double lum_curr = 0.0;
            if (channels >= 3) {
                lum_prev = 0.299 * prev_crop[idx] + 0.587 * prev_crop[idx + 1] + 0.114 * prev_crop[idx + 2];
                lum_curr = 0.299 * curr_crop[idx] + 0.587 * curr_crop[idx + 1] + 0.114 * curr_crop[idx + 2];
            } else {
                lum_prev = prev_crop[idx];
                lum_curr = curr_crop[idx];
            }

            sum_abs_diff += std::abs(lum_curr - lum_prev);
            sum_brightness += lum_curr;

            if (lum_curr > 240.0) {
                glare_pixels++;
            }

            // Simple horizontal edge difference
            if (x + 1 < width) {
                size_t idx_next = (y * width + (x + 1)) * channels;
                double lum_prev_next = (channels >= 3) ?
                    (0.299 * prev_crop[idx_next] + 0.587 * prev_crop[idx_next + 1] + 0.114 * prev_crop[idx_next + 2]) :
                    prev_crop[idx_next];
                double lum_curr_next = (channels >= 3) ?
                    (0.299 * curr_crop[idx_next] + 0.587 * curr_crop[idx_next + 1] + 0.114 * curr_crop[idx_next + 2]) :
                    curr_crop[idx_next];

                double edge_prev = std::abs(lum_prev_next - lum_prev);
                double edge_curr = std::abs(lum_curr_next - lum_curr);
                sum_edge_diff += std::abs(edge_curr - edge_prev);
            }
        }
    }

    double inv_px = 1.0 / static_cast<double>(total_pixels);
    metrics.pixel_diff = static_cast<float>((sum_abs_diff * inv_px) / 255.0);
    metrics.mean_brightness = static_cast<float>((sum_brightness * inv_px) / 255.0);
    metrics.glare_ratio = static_cast<float>(static_cast<double>(glare_pixels) * inv_px);
    metrics.structure_diff = static_cast<float>((sum_edge_diff * inv_px) / 255.0);

    metrics.is_glare_corrupted = (metrics.glare_ratio > 0.40f);

    // Composite D_t: 0.5 * pixel_diff + 0.3 * structure_diff + 0.2 * abs(brightness change)
    metrics.composite_score = 0.55f * metrics.pixel_diff + 0.45f * metrics.structure_diff;

    return metrics;
}

StateLikelihoodVector ObjectStateDetector::infer_crop_state(
    const uint8_t* crop,
    size_t width,
    size_t height,
    size_t channels,
    bool has_call_ui_hints,
    bool has_notification_hints
) noexcept {
    StateLikelihoodVector vec;
    if (!crop || width == 0 || height == 0 || channels == 0) {
        return vec;
    }

    size_t total_pixels = width * height;
    double sum_lum = 0.0;
    size_t glare_count = 0;

    for (size_t i = 0; i < total_pixels; ++i) {
        size_t idx = i * channels;
        double lum = (channels >= 3) ?
            (0.299 * crop[idx] + 0.587 * crop[idx + 1] + 0.114 * crop[idx + 2]) :
            crop[idx];
        sum_lum += lum;
        if (lum > 240.0) glare_count++;
    }

    float mean_lum = static_cast<float>((sum_lum / static_cast<double>(total_pixels)) / 255.0);
    float glare_ratio = static_cast<float>(static_cast<double>(glare_count) / static_cast<double>(total_pixels));

    // Reset distribution
    vec.probabilities.fill(0.02f);

    if (glare_ratio > 0.40f) {
        // Severe glare corruption
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::UNREADABLE_GLARE_BLUR)] = 0.90f;
    } else if (mean_lum < 0.12f) {
        // Black / dark display -> SCREEN_OFF
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::SCREEN_OFF)] = 0.88f;
    } else if (has_call_ui_hints) {
        // High confidence incoming call screen candidate
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::INCOMING_CALL_CANDIDATE)] = 0.85f;
    } else if (has_notification_hints) {
        // Notification banner
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::NOTIFICATION_ACTIVE)] = 0.80f;
    } else {
        // Screen is illuminated with active UI
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::SCREEN_ON_UNKNOWN)] = 0.65f;
        vec.probabilities[static_cast<size_t>(DisplayStateEnum::OTHER_UI)] = 0.25f;
    }

    vec.normalize();
    return vec;
}

StateLikelihoodVector ObjectStateDetector::update_hmm(
    const StateLikelihoodVector& prior,
    const StateLikelihoodVector& observation,
    float transition_stickiness,
    float temporal_damping
) noexcept {
    StateLikelihoodVector updated;
    constexpr size_t K = StateLikelihoodVector::kNumStates;
    float off_diag = (1.0f - transition_stickiness) / static_cast<float>(K - 1);

    // Predict: P(s_t = j) = sum_i P(s_t = j | s_{t-1} = i) * prior(i)
    std::array<float, K> predicted{};
    for (size_t j = 0; j < K; ++j) {
        float sum = 0.0f;
        for (size_t i = 0; i < K; ++i) {
            float T_ij = (i == j) ? transition_stickiness : off_diag;
            sum += T_ij * prior.probabilities[i];
        }
        predicted[j] = sum;
    }

    // Update with observation likelihood and temporal damping
    for (size_t j = 0; j < K; ++j) {
        float obs_w = std::pow(observation.probabilities[j], temporal_damping);
        updated.probabilities[j] = predicted[j] * obs_w;
    }

    updated.normalize();
    return updated;
}

} // namespace stv::memory
