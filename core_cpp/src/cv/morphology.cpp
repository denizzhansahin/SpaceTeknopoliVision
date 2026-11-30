#include "stv/cv/morphology.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace stv::cv {

StructuringElement create_structuring_element(MorphShape shape, int ksize) {
    if (ksize % 2 == 0) ksize += 1;
    StructuringElement se;
    se.width = ksize;
    se.height = ksize;
    se.anchor_x = ksize / 2;
    se.anchor_y = ksize / 2;
    se.data.resize(ksize * ksize, 0);

    float rx = static_cast<float>(se.anchor_x);
    float ry = static_cast<float>(se.anchor_y);

    for (int y = 0; y < ksize; ++y) {
        for (int x = 0; x < ksize; ++x) {
            bool active = false;
            switch (shape) {
                case MorphShape::Rect:
                    active = true;
                    break;
                case MorphShape::Cross:
                    active = (x == se.anchor_x || y == se.anchor_y);
                    break;
                case MorphShape::Ellipse: {
                    float dx = static_cast<float>(x) - rx;
                    float dy = static_cast<float>(y) - ry;
                    float norm = (rx > 0.0f ? (dx * dx) / (rx * rx) : 0.0f) +
                                 (ry > 0.0f ? (dy * dy) / (ry * ry) : 0.0f);
                    active = (norm <= 1.0f);
                    break;
                }
            }
            se.data[y * ksize + x] = active ? 1 : 0;
        }
    }
    return se;
}

void erode(const float* src, float* dst, int width, int height,
           const StructuringElement& se) {
    if (!src || !dst || width <= 0 || height <= 0 || se.data.empty()) return;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float min_val = 1e30f;
            for (int ky = 0; ky < se.height; ++ky) {
                for (int kx = 0; kx < se.width; ++kx) {
                    if (se.data[ky * se.width + kx] == 0) continue;

                    int sx = std::clamp(x + kx - se.anchor_x, 0, width - 1);
                    int sy = std::clamp(y + ky - se.anchor_y, 0, height - 1);

                    min_val = std::min(min_val, src[sy * width + sx]);
                }
            }
            dst[y * width + x] = min_val;
        }
    }
}

void dilate(const float* src, float* dst, int width, int height,
            const StructuringElement& se) {
    if (!src || !dst || width <= 0 || height <= 0 || se.data.empty()) return;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float max_val = -1e30f;
            for (int ky = 0; ky < se.height; ++ky) {
                for (int kx = 0; kx < se.width; ++kx) {
                    if (se.data[ky * se.width + kx] == 0) continue;

                    int sx = std::clamp(x + kx - se.anchor_x, 0, width - 1);
                    int sy = std::clamp(y + ky - se.anchor_y, 0, height - 1);

                    max_val = std::max(max_val, src[sy * width + sx]);
                }
            }
            dst[y * width + x] = max_val;
        }
    }
}

void morphology_ex(const float* src, float* dst, int width, int height,
                   MorphOp op, const StructuringElement& se) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    size_t num_pixels = static_cast<size_t>(width * height);
    std::vector<float> tmp(num_pixels);

    switch (op) {
        case MorphOp::Erode:
            erode(src, dst, width, height, se);
            break;
        case MorphOp::Dilate:
            dilate(src, dst, width, height, se);
            break;
        case MorphOp::Open:
            erode(src, tmp.data(), width, height, se);
            dilate(tmp.data(), dst, width, height, se);
            break;
        case MorphOp::Close:
            dilate(src, tmp.data(), width, height, se);
            erode(tmp.data(), dst, width, height, se);
            break;
        case MorphOp::Gradient: {
            std::vector<float> tmp2(num_pixels);
            dilate(src, tmp.data(), width, height, se);
            erode(src, tmp2.data(), width, height, se);
            for (size_t i = 0; i < num_pixels; ++i) {
                dst[i] = tmp[i] - tmp2[i];
            }
            break;
        }
        case MorphOp::TopHat:
            // src - Open(src)
            erode(src, tmp.data(), width, height, se);
            dilate(tmp.data(), dst, width, height, se);
            for (size_t i = 0; i < num_pixels; ++i) {
                dst[i] = src[i] - dst[i];
            }
            break;
        case MorphOp::BlackHat:
            // Close(src) - src
            dilate(src, tmp.data(), width, height, se);
            erode(tmp.data(), dst, width, height, se);
            for (size_t i = 0; i < num_pixels; ++i) {
                dst[i] = dst[i] - src[i];
            }
            break;
    }
}

void zhang_suen_thinning(const uint8_t* src, uint8_t* dst, int width, int height) {
    if (!src || !dst || width <= 0 || height <= 0) return;

    int total = width * height;
    std::vector<uint8_t> img(total);
    for (int i = 0; i < total; ++i) {
        img[i] = (src[i] > 0) ? 1 : 0;
    }

    std::vector<int> to_erase;
    to_erase.reserve(total / 4);

    bool changed = true;
    int max_iters = 1000;
    int iter = 0;

    while (changed && iter++ < max_iters) {
        changed = false;

        // Sub-iteration 1
        to_erase.clear();
        for (int y = 1; y < height - 1; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                int p1 = img[y * width + x];
                if (!p1) continue;

                int p2 = img[(y - 1) * width + x];
                int p3 = img[(y - 1) * width + (x + 1)];
                int p4 = img[y * width + (x + 1)];
                int p5 = img[(y + 1) * width + (x + 1)];
                int p6 = img[(y + 1) * width + x];
                int p7 = img[(y + 1) * width + (x - 1)];
                int p8 = img[y * width + (x - 1)];
                int p9 = img[(y - 1) * width + (x - 1)];

                int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                if (B < 2 || B > 6) continue;

                int A = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) +
                        (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1) +
                        (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) +
                        (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
                if (A != 1) continue;

                if (p2 * p4 * p6 != 0) continue;
                if (p4 * p6 * p8 != 0) continue;

                to_erase.push_back(y * width + x);
            }
        }
        if (!to_erase.empty()) {
            changed = true;
            for (int idx : to_erase) {
                img[idx] = 0;
            }
        }

        // Sub-iteration 2
        to_erase.clear();
        for (int y = 1; y < height - 1; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                int p1 = img[y * width + x];
                if (!p1) continue;

                int p2 = img[(y - 1) * width + x];
                int p3 = img[(y - 1) * width + (x + 1)];
                int p4 = img[y * width + (x + 1)];
                int p5 = img[(y + 1) * width + (x + 1)];
                int p6 = img[(y + 1) * width + x];
                int p7 = img[(y + 1) * width + (x - 1)];
                int p8 = img[y * width + (x - 1)];
                int p9 = img[(y - 1) * width + (x - 1)];

                int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                if (B < 2 || B > 6) continue;

                int A = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) +
                        (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1) +
                        (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) +
                        (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
                if (A != 1) continue;

                if (p2 * p4 * p8 != 0) continue;
                if (p2 * p6 * p8 != 0) continue;

                to_erase.push_back(y * width + x);
            }
        }
        if (!to_erase.empty()) {
            changed = true;
            for (int idx : to_erase) {
                img[idx] = 0;
            }
        }
    }

    for (int i = 0; i < total; ++i) {
        dst[i] = img[i] ? 255 : 0;
    }
}

} // namespace stv::cv
