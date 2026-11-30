#include "stv/cv/knn_background_subtractor.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

namespace stv::cv {

KnnBackgroundSubtractor::KnnBackgroundSubtractor(const KnnBgParams& params)
    : params_(params), rng_state_(params.seed != 0 ? params.seed : 42) {
    if (params_.num_samples < 2) params_.num_samples = 2;
    if (params_.num_samples > 64) params_.num_samples = 64;
    if (params_.k_matches < 1) params_.k_matches = 1;
    if (params_.k_matches > params_.num_samples) params_.k_matches = params_.num_samples;
    if (params_.dist_threshold < 1.0f) params_.dist_threshold = 1.0f;
}

uint32_t KnnBackgroundSubtractor::next_random() noexcept {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    return rng_state_;
}

void KnnBackgroundSubtractor::initialize(int32_t w, int32_t h, int32_t c) {
    width_ = w;
    height_ = h;
    channels_ = c;
    const size_t total_pixels = static_cast<size_t>(w) * h;
    const size_t total_sample_bytes = total_pixels * static_cast<size_t>(params_.num_samples) * static_cast<size_t>(c);

    samples_.assign(total_sample_bytes, 0);
    slot_indices_.assign(total_pixels, 0);
    initialized_ = true;
}

void KnnBackgroundSubtractor::reset() noexcept {
    width_ = 0;
    height_ = 0;
    channels_ = 0;
    initialized_ = false;
    samples_.clear();
    samples_.shrink_to_fit();
    slot_indices_.clear();
    slot_indices_.shrink_to_fit();
}

size_t KnnBackgroundSubtractor::memory_bytes() const noexcept {
    return sizeof(*this) +
           (samples_.capacity() * sizeof(uint8_t)) +
           (slot_indices_.capacity() * sizeof(uint8_t));
}

void KnnBackgroundSubtractor::apply(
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

    const bool need_init = (!initialized_ || width_ != w || height_ != h || channels_ != c);
    if (need_init) {
        initialize(w, h, c);
    }

    const float alpha = (learning_rate < 0.0f)
        ? (1.0f / static_cast<float>(std::max(1, params_.history)))
        : learning_rate;

    const float dist_sq_thresh = params_.dist_threshold * params_.dist_threshold * static_cast<float>(c);
    const int32_t num_s = params_.num_samples;
    const int32_t k_req = params_.k_matches;
    const uint32_t update_cutoff = static_cast<uint32_t>(std::clamp(alpha, 0.0f, 1.0f) * 65535.0f);

    // Initial frame: populate all sample slots with first observation
    if (need_init) {
        for (int32_t y = 0; y < h; ++y) {
            const uint8_t* in_row = frame.row_ptr(y);
            uint8_t* mask_row = fg_mask.row_ptr(y);
            for (int32_t x = 0; x < w; ++x) {
                const size_t pixel_idx = static_cast<size_t>(y) * w + x;
                uint8_t* pixel_samples = &samples_[pixel_idx * num_s * c];
                for (int32_t s = 0; s < num_s; ++s) {
                    for (int32_t ch = 0; ch < c; ++ch) {
                        pixel_samples[s * c + ch] = in_row[x * c + ch];
                    }
                }
                mask_row[x] = 0;
            }
        }
        return;
    }

    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* in_row = frame.row_ptr(y);
        uint8_t* mask_row = fg_mask.row_ptr(y);

        for (int32_t x = 0; x < w; ++x) {
            const size_t pixel_idx = static_cast<size_t>(y) * w + x;
            uint8_t* pixel_samples = &samples_[pixel_idx * num_s * c];

            const uint8_t* cur_pixel = &in_row[x * c];

            // Step 1: Distance evaluation with early-exit consensus
            int32_t match_count = 0;
            for (int32_t s = 0; s < num_s; ++s) {
                const uint8_t* sample = &pixel_samples[s * c];
                float dist_sq = 0.0f;
                for (int32_t ch = 0; ch < c; ++ch) {
                    const float diff = static_cast<float>(cur_pixel[ch]) - static_cast<float>(sample[ch]);
                    dist_sq += diff * diff;
                }
                if (dist_sq <= dist_sq_thresh) {
                    ++match_count;
                    if (match_count >= k_req) {
                        break; // Early exit
                    }
                }
            }

            const bool is_background = (match_count >= k_req);
            uint8_t pixel_label = is_background ? 0 : 255;

            // Step 2: Shadow detection for foreground pixels
            if (!is_background && params_.detect_shadows) {
                const uint8_t* ref_sample = &pixel_samples[0];
                if (c == 1) {
                    const float ref_val = static_cast<float>(ref_sample[0]);
                    const float cur_val = static_cast<float>(cur_pixel[0]);
                    if (ref_val > 1.0f) {
                        const float ratio = cur_val / ref_val;
                        if (ratio >= params_.shadow_ratio_min && ratio <= params_.shadow_ratio_max) {
                            const float diff = cur_val - (ratio * ref_val);
                            if ((diff * diff) <= dist_sq_thresh) {
                                pixel_label = params_.shadow_value;
                            }
                        }
                    }
                } else {
                    float dot = 0.0f;
                    float ref_sq = 0.0f;
                    for (int32_t ch = 0; ch < c; ++ch) {
                        const float cv = static_cast<float>(cur_pixel[ch]);
                        const float rv = static_cast<float>(ref_sample[ch]);
                        dot += cv * rv;
                        ref_sq += rv * rv;
                    }
                    if (ref_sq > 1.0f) {
                        const float ratio = dot / ref_sq;
                        if (ratio >= params_.shadow_ratio_min && ratio <= params_.shadow_ratio_max) {
                            float chromaticity_err = 0.0f;
                            for (int32_t ch = 0; ch < c; ++ch) {
                                const float diff = static_cast<float>(cur_pixel[ch]) - (ratio * static_cast<float>(ref_sample[ch]));
                                chromaticity_err += diff * diff;
                            }
                            if (chromaticity_err <= dist_sq_thresh) {
                                pixel_label = params_.shadow_value;
                            }
                        }
                    }
                }
            }

            mask_row[x] = pixel_label;

            // Step 3: Subsampled / stochastic history update
            if (alpha > 0.0f) {
                const uint32_t rnd = (next_random() & 0xFFFF);
                if (rnd < update_cutoff) {
                    const uint8_t slot = slot_indices_[pixel_idx];
                    for (int32_t ch = 0; ch < c; ++ch) {
                        pixel_samples[slot * c + ch] = cur_pixel[ch];
                    }
                    slot_indices_[pixel_idx] = static_cast<uint8_t>((slot + 1) % num_s);
                }
            }
        }
    }
}

std::vector<uint8_t> KnnBackgroundSubtractor::apply(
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

void KnnBackgroundSubtractor::get_background_image(ImageView<uint8_t>& bg_image) const {
    if (!initialized_ || bg_image.empty() ||
        bg_image.width != width_ || bg_image.height != height_ || bg_image.channels != channels_) {
        return;
    }

    const int32_t num_s = params_.num_samples;
    const int32_t half_s = num_s / 2;

    for (int32_t y = 0; y < height_; ++y) {
        uint8_t* row_out = bg_image.row_ptr(y);
        for (int32_t x = 0; x < width_; ++x) {
            const size_t pixel_idx = static_cast<size_t>(y) * width_ + x;
            const uint8_t* pixel_samples = &samples_[pixel_idx * num_s * channels_];

            for (int32_t ch = 0; ch < channels_; ++ch) {
                int32_t sum = 0;
                for (int32_t s = 0; s < num_s; ++s) {
                    sum += pixel_samples[s * channels_ + ch];
                }
                row_out[x * channels_ + ch] = static_cast<uint8_t>((sum + half_s) / num_s);
            }
        }
    }
}

} // namespace stv::cv
