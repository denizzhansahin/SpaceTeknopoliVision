#include "stv/cv/inpaint_fmm.hpp"
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>

namespace stv::cv {

namespace {

enum PixelState : uint8_t {
    STATE_KNOWN = 0,
    STATE_BAND = 1,
    STATE_INSIDE = 2
};

struct HeapNode {
    float t;
    int32_t x;
    int32_t y;

    bool operator>(const HeapNode& other) const {
        return t > other.t;
    }
};

} // namespace

bool FmmInpainter::inpaint(
    ImageView<const uint8_t> src,
    ImageView<const uint8_t> mask,
    ImageView<uint8_t> dst,
    const FmmInpaintParams& params
) {
    if (!src.data || !mask.data || !dst.data) return false;
    if (src.width <= 0 || src.height <= 0) return false;
    if (mask.width != src.width || mask.height != src.height) return false;
    if (dst.width != src.width || dst.height != src.height) return false;
    if (dst.channels != src.channels) return false;
    if (src.channels != 1 && src.channels != 3) return false;

    const int32_t width = src.width;
    const int32_t height = src.height;
    const int32_t channels = src.channels;

    std::vector<uint8_t> state(width * height, STATE_KNOWN);
    std::vector<float> time_map(width * height, 1e9f);

    size_t inside_count = 0;
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* m_row = mask.row_ptr(y);
        for (int32_t x = 0; x < width; ++x) {
            if (m_row[x] > 0) {
                state[y * width + x] = STATE_INSIDE;
                inside_count++;
            } else {
                state[y * width + x] = STATE_KNOWN;
                time_map[y * width + x] = 0.0f;
            }
        }
    }

    // Initialize dst with src
    for (int32_t y = 0; y < height; ++y) {
        const uint8_t* s_row = src.row_ptr(y);
        uint8_t* d_row = dst.row_ptr(y);
        for (int32_t x = 0; x < width; ++x) {
            for (int32_t c = 0; c < channels; ++c) {
                d_row[x * channels + c] = s_row[x * channels + c];
            }
        }
    }

    if (inside_count == 0) {
        return true; // Nothing to inpaint
    }

    auto solve_eikonal = [&](int32_t x, int32_t y) -> float {
        float Tx = 1e9f;
        if (x > 0 && state[y * width + (x - 1)] == STATE_KNOWN) {
            Tx = std::min(Tx, time_map[y * width + (x - 1)]);
        }
        if (x + 1 < width && state[y * width + (x + 1)] == STATE_KNOWN) {
            Tx = std::min(Tx, time_map[y * width + (x + 1)]);
        }

        float Ty = 1e9f;
        if (y > 0 && state[(y - 1) * width + x] == STATE_KNOWN) {
            Ty = std::min(Ty, time_map[(y - 1) * width + x]);
        }
        if (y + 1 < height && state[(y + 1) * width + x] == STATE_KNOWN) {
            Ty = std::min(Ty, time_map[(y + 1) * width + x]);
        }

        if (Tx >= 1e8f && Ty >= 1e8f) return 1e9f;
        if (Tx >= 1e8f) return Ty + 1.0f;
        if (Ty >= 1e8f) return Tx + 1.0f;

        const float diff = std::abs(Tx - Ty);
        if (diff < 1.0f) {
            return 0.5f * (Tx + Ty + std::sqrt(2.0f - diff * diff));
        } else {
            return std::min(Tx, Ty) + 1.0f;
        }
    };

    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;

    // Seed BAND from boundary of INSIDE touching KNOWN
    const int32_t dx4[4] = {-1, 1, 0, 0};
    const int32_t dy4[4] = {0, 0, -1, 1};

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            if (state[y * width + x] == STATE_INSIDE) {
                bool touches_known = false;
                for (int32_t k = 0; k < 4; ++k) {
                    const int32_t nx = x + dx4[k];
                    const int32_t ny = y + dy4[k];
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        if (state[ny * width + nx] == STATE_KNOWN) {
                            touches_known = true;
                            break;
                        }
                    }
                }
                if (touches_known) {
                    state[y * width + x] = STATE_BAND;
                    const float t = solve_eikonal(x, y);
                    time_map[y * width + x] = t;
                    pq.push(HeapNode{t, x, y});
                }
            }
        }
    }

    const float radius = std::max(1.0f, params.inpaint_radius);
    const int32_t r_int = static_cast<int32_t>(std::ceil(radius));
    const float radius_sq = radius * radius;

    while (!pq.empty()) {
        const HeapNode current = pq.top();
        pq.pop();

        const int32_t x = current.x;
        const int32_t y = current.y;

        if (state[y * width + x] != STATE_BAND) {
            continue;
        }

        // Compute gradient of arrival time map at (x, y)
        float grad_x = 0.0f;
        float grad_y = 0.0f;

        if (x + 1 < width && state[y * width + (x + 1)] == STATE_KNOWN &&
            x > 0 && state[y * width + (x - 1)] == STATE_KNOWN) {
            grad_x = 0.5f * (time_map[y * width + (x + 1)] - time_map[y * width + (x - 1)]);
        } else if (x + 1 < width && state[y * width + (x + 1)] == STATE_KNOWN) {
            grad_x = time_map[y * width + (x + 1)] - time_map[y * width + x];
        } else if (x > 0 && state[y * width + (x - 1)] == STATE_KNOWN) {
            grad_x = time_map[y * width + x] - time_map[y * width + (x - 1)];
        }

        if (y + 1 < height && state[(y + 1) * width + x] == STATE_KNOWN &&
            y > 0 && state[(y - 1) * width + x] == STATE_KNOWN) {
            grad_y = 0.5f * (time_map[(y + 1) * width + x] - time_map[(y - 1) * width + x]);
        } else if (y + 1 < height && state[(y + 1) * width + x] == STATE_KNOWN) {
            grad_y = time_map[(y + 1) * width + x] - time_map[y * width + x];
        } else if (y > 0 && state[(y - 1) * width + x] == STATE_KNOWN) {
            grad_y = time_map[y * width + x] - time_map[(y - 1) * width + x];
        }

        const float grad_norm = std::sqrt(grad_x * grad_x + grad_y * grad_y);
        if (grad_norm > 1e-6f) {
            grad_x /= grad_norm;
            grad_y /= grad_norm;
        } else {
            grad_x = 1.0f;
            grad_y = 0.0f;
        }

        // Telea color reconstruction
        float sum_weight = 0.0f;
        float color_accum[3] = {0.0f, 0.0f, 0.0f};

        const int32_t y_min = std::max(0, y - r_int);
        const int32_t y_max = std::min(height - 1, y + r_int);
        const int32_t x_min = std::max(0, x - r_int);
        const int32_t x_max = std::min(width - 1, x + r_int);

        for (int32_t qy = y_min; qy <= y_max; ++qy) {
            for (int32_t qx = x_min; qx <= x_max; ++qx) {
                if (qx == x && qy == y) continue; // Skip self
                if (state[qy * width + qx] != STATE_KNOWN) continue;

                const float rx = static_cast<float>(x - qx);
                const float ry = static_cast<float>(y - qy);
                const float d2 = rx * rx + ry * ry;
                if (d2 > radius_sq) continue;

                float w = 1.0f;
                if (d2 > 1e-4f) {
                    const float d = std::sqrt(d2);
                    float dir = std::abs((rx * grad_x + ry * grad_y) / d);
                    if (dir < 0.05f) dir = 0.05f;
                    const float dst_weight = 1.0f / (d2);
                    const float lev = params.use_level_set_weight
                        ? (1.0f / (1.0f + std::abs(time_map[y * width + x] - time_map[qy * width + qx])))
                        : 1.0f;
                    w = dir * dst_weight * lev + 1e-6f;
                }

                const uint8_t* q_pixel = dst.row_ptr(qy) + qx * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    color_accum[c] += w * static_cast<float>(q_pixel[c]);
                }
                sum_weight += w;
            }
        }

        uint8_t* cur_pixel = dst.row_ptr(y) + x * channels;
        if (sum_weight > 1e-7f) {
            for (int32_t c = 0; c < channels; ++c) {
                cur_pixel[c] = static_cast<uint8_t>(std::clamp(std::round(color_accum[c] / sum_weight), 0.0f, 255.0f));
            }
        }
        state[y * width + x] = STATE_KNOWN;

        // Update neighbors
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t nx = x + dx4[k];
            const int32_t ny = y + dy4[k];
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                if (state[ny * width + nx] == STATE_INSIDE) {
                    state[ny * width + nx] = STATE_BAND;
                    const float t = solve_eikonal(nx, ny);
                    time_map[ny * width + nx] = t;
                    pq.push(HeapNode{t, nx, ny});
                } else if (state[ny * width + nx] == STATE_BAND) {
                    const float t = solve_eikonal(nx, ny);
                    if (t < time_map[ny * width + nx]) {
                        time_map[ny * width + nx] = t;
                        pq.push(HeapNode{t, nx, ny});
                    }
                }
            }
        }
    }

    return true;
}

} // namespace stv::cv
