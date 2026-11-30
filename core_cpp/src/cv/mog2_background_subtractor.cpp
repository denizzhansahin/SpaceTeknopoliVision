#include "stv/cv/mog2_background_subtractor.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <array>

namespace stv::cv {

Mog2BackgroundSubtractor::Mog2BackgroundSubtractor(const Mog2Params& params)
    : params_(params) {
    if (params_.max_modes < 1) params_.max_modes = 1;
    if (params_.max_modes > 5) params_.max_modes = 5;
    if (params_.var_min < 1e-3f) params_.var_min = 1e-3f;
    if (params_.var_max < params_.var_min) params_.var_max = params_.var_min * 10.0f;
}

void Mog2BackgroundSubtractor::initialize(int32_t w, int32_t h, int32_t c) {
    width_ = w;
    height_ = h;
    channels_ = c;
    const size_t total_pixels = static_cast<size_t>(w) * h;
    const size_t total_modes = total_pixels * static_cast<size_t>(params_.max_modes);

    modes_.assign(total_modes, GaussianMode{});
    mode_counts_.assign(total_pixels, 0);
    initialized_ = true;
}

void Mog2BackgroundSubtractor::reset() noexcept {
    width_ = 0;
    height_ = 0;
    channels_ = 0;
    initialized_ = false;
    modes_.clear();
    modes_.shrink_to_fit();
    mode_counts_.clear();
    mode_counts_.shrink_to_fit();
}

size_t Mog2BackgroundSubtractor::memory_bytes() const noexcept {
    return sizeof(*this) +
           (modes_.capacity() * sizeof(GaussianMode)) +
           (mode_counts_.capacity() * sizeof(uint8_t));
}

void Mog2BackgroundSubtractor::apply(
    const ImageView<const uint8_t>& frame,
    ImageView<uint8_t>& fg_mask,
    float learning_rate
) {
    if (frame.empty() || fg_mask.empty() ||
        frame.width != fg_mask.width || frame.height != fg_mask.height) {
        return;
    }

    const int32_t w = frame.width;
    const int32_t h = frame.height;
    const int32_t c = frame.channels;

    if (!initialized_ || width_ != w || height_ != h || channels_ != c) {
        initialize(w, h, c);
    }

    const float alpha = (learning_rate < 0.0f)
        ? (1.0f / static_cast<float>(std::max(1, params_.history)))
        : learning_rate;

    const float match_threshold = params_.var_threshold * static_cast<float>(c);
    const int32_t max_k = params_.max_modes;

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* in_row = frame.row_ptr(y);
        uint8_t* mask_row = fg_mask.row_ptr(y);

        for (int32_t x = 0; x < w; ++x) {
            const size_t pixel_idx = static_cast<size_t>(y) * w + x;
            GaussianMode* pixel_modes = &modes_[pixel_idx * max_k];
            uint8_t& k_active = mode_counts_[pixel_idx];

            float obs[3] = {0.0f, 0.0f, 0.0f};
            for (int32_t ch = 0; ch < c; ++ch) {
                obs[ch] = static_cast<float>(in_row[x * c + ch]);
            }

            // Cold start for this pixel on very first frame
            if (k_active == 0) {
                k_active = 1;
                pixel_modes[0].weight = 1.0f;
                pixel_modes[0].variance = params_.var_init;
                for (int32_t ch = 0; ch < c; ++ch) {
                    pixel_modes[0].mean[ch] = obs[ch];
                }
                mask_row[x] = 0; // Initial background
                continue;
            }

            // Step 1: Find matching Gaussian mode
            int32_t matched_idx = -1;
            for (int32_t k = 0; k < k_active; ++k) {
                float dist_sq = 0.0f;
                for (int32_t ch = 0; ch < c; ++ch) {
                    const float diff = obs[ch] - pixel_modes[k].mean[ch];
                    dist_sq += diff * diff;
                }
                const float mahalanobis = dist_sq / pixel_modes[k].variance;
                if (mahalanobis < match_threshold) {
                    matched_idx = k;
                    break;
                }
            }

            // Step 2: Rank modes by fitness score: weight / sqrt(variance)
            std::array<int32_t, 5> rank_order;
            for (int32_t k = 0; k < k_active; ++k) rank_order[k] = k;

            for (int32_t i = 1; i < k_active; ++i) {
                const int32_t key = rank_order[i];
                const float key_score = pixel_modes[key].weight / std::sqrt(pixel_modes[key].variance);
                int32_t j = i - 1;
                while (j >= 0) {
                    const int32_t cur = rank_order[j];
                    const float cur_score = pixel_modes[cur].weight / std::sqrt(pixel_modes[cur].variance);
                    if (cur_score < key_score) {
                        rank_order[j + 1] = rank_order[j];
                        --j;
                    } else {
                        break;
                    }
                }
                rank_order[j + 1] = key;
            }

            // Step 3: Determine background components threshold
            float cum_weight = 0.0f;
            int32_t bg_components = 0;
            for (int32_t k = 0; k < k_active; ++k) {
                cum_weight += pixel_modes[rank_order[k]].weight;
                ++bg_components;
                if (cum_weight > params_.background_ratio) {
                    break;
                }
            }

            // Step 4: Classify Foreground vs Background
            bool is_background = false;
            if (matched_idx >= 0) {
                for (int32_t k = 0; k < bg_components; ++k) {
                    if (rank_order[k] == matched_idx) {
                        is_background = true;
                        break;
                    }
                }
            }

            uint8_t pixel_label = is_background ? 0 : 255;

            // Step 5: Shadow Detection (if classified as foreground and enabled)
            if (!is_background && params_.detect_shadows && k_active > 0) {
                const GaussianMode& bg_mode = pixel_modes[rank_order[0]];
                if (c == 1) {
                    const float bg_val = bg_mode.mean[0];
                    if (bg_val > 1.0f) {
                        const float ratio = obs[0] / bg_val;
                        if (ratio >= params_.shadow_ratio_min && ratio <= params_.shadow_ratio_max) {
                            const float diff = obs[0] - (ratio * bg_val);
                            if ((diff * diff) <= params_.shadow_var_factor * bg_mode.variance) {
                                pixel_label = params_.shadow_value;
                            }
                        }
                    }
                } else {
                    float dot = 0.0f;
                    float bg_sq = 0.0f;
                    for (int32_t ch = 0; ch < c; ++ch) {
                        dot += obs[ch] * bg_mode.mean[ch];
                        bg_sq += bg_mode.mean[ch] * bg_mode.mean[ch];
                    }
                    if (bg_sq > 1.0f) {
                        const float ratio = dot / bg_sq;
                        if (ratio >= params_.shadow_ratio_min && ratio <= params_.shadow_ratio_max) {
                            float chromaticity_err = 0.0f;
                            for (int32_t ch = 0; ch < c; ++ch) {
                                const float diff = obs[ch] - (ratio * bg_mode.mean[ch]);
                                chromaticity_err += diff * diff;
                            }
                            if (chromaticity_err <= params_.shadow_var_factor * static_cast<float>(c) * bg_mode.variance) {
                                pixel_label = params_.shadow_value;
                            }
                        }
                    }
                }
            }

            mask_row[x] = pixel_label;

            // Step 6: Parameter Updates (if alpha > 0)
            if (alpha > 0.0f) {
                if (matched_idx >= 0) {
                    // Update matched component parameters
                    const float rho = std::min(1.0f, alpha / std::max(pixel_modes[matched_idx].weight, 1e-4f));

                    float dist_sq = 0.0f;
                    for (int32_t ch = 0; ch < c; ++ch) {
                        const float diff = obs[ch] - pixel_modes[matched_idx].mean[ch];
                        pixel_modes[matched_idx].mean[ch] += rho * diff;
                        dist_sq += diff * diff;
                    }

                    const float dist_var = dist_sq / static_cast<float>(c);
                    pixel_modes[matched_idx].variance += rho * (dist_var - pixel_modes[matched_idx].variance);
                    pixel_modes[matched_idx].variance = std::clamp(
                        pixel_modes[matched_idx].variance,
                        params_.var_min,
                        params_.var_max
                    );

                    // Update weights with Dirichlet complexity penalty
                    for (int32_t k = 0; k < k_active; ++k) {
                        const float match_indicator = (k == matched_idx) ? 1.0f : 0.0f;
                        pixel_modes[k].weight += alpha * (match_indicator - pixel_modes[k].weight) - (alpha * params_.complexity_prior);
                    }
                } else {
                    // No match: spawn new component
                    int32_t replace_idx = -1;
                    if (k_active < max_k) {
                        replace_idx = k_active;
                        ++k_active;
                    } else {
                        // Replace the component with smallest weight
                        float min_w = pixel_modes[0].weight;
                        replace_idx = 0;
                        for (int32_t k = 1; k < k_active; ++k) {
                            if (pixel_modes[k].weight < min_w) {
                                min_w = pixel_modes[k].weight;
                                replace_idx = k;
                            }
                        }
                    }

                    // Depreciate existing components
                    for (int32_t k = 0; k < k_active; ++k) {
                        if (k != replace_idx) {
                            pixel_modes[k].weight = pixel_modes[k].weight * (1.0f - alpha) - (alpha * params_.complexity_prior);
                        }
                    }

                    // Initialize newly spawned component
                    pixel_modes[replace_idx].weight = alpha;
                    pixel_modes[replace_idx].variance = params_.var_init;
                    for (int32_t ch = 0; ch < c; ++ch) {
                        pixel_modes[replace_idx].mean[ch] = obs[ch];
                    }
                }

                // Prune components with negative or zero weights
                int32_t write_k = 0;
                float sum_weights = 0.0f;
                for (int32_t k = 0; k < k_active; ++k) {
                    if (pixel_modes[k].weight > 0.0f) {
                        if (write_k != k) {
                            pixel_modes[write_k] = pixel_modes[k];
                        }
                        sum_weights += pixel_modes[write_k].weight;
                        ++write_k;
                    }
                }

                if (write_k == 0) {
                    // Fallback reset if all modes pruned
                    write_k = 1;
                    pixel_modes[0].weight = 1.0f;
                    pixel_modes[0].variance = params_.var_init;
                    for (int32_t ch = 0; ch < c; ++ch) {
                        pixel_modes[0].mean[ch] = obs[ch];
                    }
                } else {
                    k_active = static_cast<uint8_t>(write_k);
                    const float inv_sum = 1.0f / sum_weights;
                    for (int32_t k = 0; k < k_active; ++k) {
                        pixel_modes[k].weight *= inv_sum;
                    }
                }
            }
        }
    }
}

std::vector<uint8_t> Mog2BackgroundSubtractor::apply(
    const uint8_t* frame_data,
    int32_t width,
    int32_t height,
    int32_t channels,
    float learning_rate
) {
    if (!frame_data || width <= 0 || height <= 0 || channels <= 0) {
        return {};
    }

    std::vector<uint8_t> mask(static_cast<size_t>(width) * height, 0);
    ImageView<const uint8_t> frame_view(frame_data, width, height, channels);
    ImageView<uint8_t> mask_view(mask.data(), width, height, 1);

    apply(frame_view, mask_view, learning_rate);
    return mask;
}

void Mog2BackgroundSubtractor::get_background_image(ImageView<uint8_t>& bg_image) const {
    if (!initialized_ || bg_image.empty() ||
        bg_image.width != width_ || bg_image.height != height_ || bg_image.channels != channels_) {
        return;
    }

    const int32_t max_k = params_.max_modes;
    for (int32_t y = 0; y < height_; ++y) {
        uint8_t* row_out = bg_image.row_ptr(y);
        for (int32_t x = 0; x < width_; ++x) {
            const size_t pixel_idx = static_cast<size_t>(y) * width_ + x;
            const GaussianMode* pixel_modes = &modes_[pixel_idx * max_k];
            const uint8_t k_active = mode_counts_[pixel_idx];

            if (k_active == 0) {
                for (int32_t ch = 0; ch < channels_; ++ch) {
                    row_out[x * channels_ + ch] = 0;
                }
                continue;
            }

            // Find mode with highest rank (weight / sqrt(variance))
            int32_t best_idx = 0;
            float best_score = pixel_modes[0].weight / std::sqrt(pixel_modes[0].variance);
            for (int32_t k = 1; k < k_active; ++k) {
                const float score = pixel_modes[k].weight / std::sqrt(pixel_modes[k].variance);
                if (score > best_score) {
                    best_score = score;
                    best_idx = k;
                }
            }

            for (int32_t ch = 0; ch < channels_; ++ch) {
                const float val = pixel_modes[best_idx].mean[ch];
                row_out[x * channels_ + ch] = static_cast<uint8_t>(std::clamp(val, 0.0f, 255.0f));
            }
        }
    }
}

} // namespace stv::cv
