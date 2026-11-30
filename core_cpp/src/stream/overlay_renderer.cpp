#include <stv/stream/overlay_renderer.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace stv::stream {

// Compact 8x8 ASCII font bitmap for basic ASCII characters (32..126)
// 8 rows per character, each byte represents an 8-bit row.
static const uint8_t FONT_8X8[96][8] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // ' ' (32)
    {0x18,0x3C,0x3C,0x18,0x18,0x00,0x18,0x00}, // '!'
    {0x66,0x66,0x24,0x00,0x00,0x00,0x00,0x00}, // '"'
    {0x6C,0x6C,0xFE,0x6C,0xFE,0x6C,0x6C,0x00}, // '#'
    {0x18,0x3E,0x60,0x3C,0x06,0x7C,0x18,0x00}, // '$'
    {0x00,0x66,0x6C,0x18,0x30,0x66,0x46,0x00}, // '%'
    {0x38,0x6C,0x38,0x76,0xDC,0xCC,0x76,0x00}, // '&'
    {0x30,0x30,0x10,0x20,0x00,0x00,0x00,0x00}, // '\''
    {0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00}, // '('
    {0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00}, // ')'
    {0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00}, // '*'
    {0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00}, // '+'
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x30}, // ','
    {0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00}, // '-'
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00}, // '.'
    {0x06,0x0C,0x18,0x30,0x60,0xC0,0x80,0x00}, // '/'
    {0x7C,0xC6,0xCE,0xD6,0xE6,0xC6,0x7C,0x00}, // '0'
    {0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00}, // '1'
    {0x7C,0xC6,0x06,0x1C,0x30,0x66,0xFE,0x00}, // '2'
    {0x7C,0xC6,0x06,0x3C,0x06,0xC6,0x7C,0x00}, // '3'
    {0x1C,0x3C,0x6C,0xCC,0xFE,0x0C,0x1E,0x00}, // '4'
    {0xFE,0xC0,0xFC,0x06,0x06,0xC6,0x7C,0x00}, // '5'
    {0x78,0x0C,0x06,0x7C,0xC6,0xC6,0x7C,0x00}, // '6'
    {0xFE,0xC6,0x0C,0x18,0x30,0x30,0x30,0x00}, // '7'
    {0x7C,0xC6,0xC6,0x7C,0xC6,0xC6,0x7C,0x00}, // '8'
    {0x7C,0xC6,0xC6,0x7E,0x06,0x0C,0x78,0x00}, // '9'
    {0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00}, // ':'
    {0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00}, // ';'
    {0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00}, // '<'
    {0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00}, // '='
    {0x30,0x18,0x0C,0x06,0x0C,0x18,0x30,0x00}, // '>'
    {0x7C,0xC6,0x0C,0x18,0x18,0x00,0x18,0x00}, // '?'
    {0x7C,0xC6,0xDE,0xDE,0xDC,0xC0,0x7C,0x00}, // '@'
    {0x38,0x6C,0xC6,0xC6,0xFE,0xC6,0xC6,0x00}, // 'A'
    {0xFC,0x66,0x66,0x7C,0x66,0x66,0xFC,0x00}, // 'B'
    {0x3C,0x66,0xC0,0xC0,0xC0,0x66,0x3C,0x00}, // 'C'
    {0xF8,0x6C,0x66,0x66,0x66,0x6C,0xF8,0x00}, // 'D'
    {0xFE,0x62,0x68,0x78,0x68,0x62,0xFE,0x00}, // 'E'
    {0xFE,0x62,0x68,0x78,0x68,0x60,0xF0,0x00}, // 'F'
    {0x3C,0x66,0xC0,0xC0,0xCE,0x66,0x3E,0x00}, // 'G'
    {0xC6,0xC6,0xC6,0xFE,0xC6,0xC6,0xC6,0x00}, // 'H'
    {0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // 'I'
    {0x1E,0x0C,0x0C,0x0C,0x0C,0xCC,0x78,0x00}, // 'J'
    {0xE6,0x66,0x6C,0x78,0x6C,0x66,0xE6,0x00}, // 'K'
    {0xF0,0x60,0x60,0x60,0x62,0x66,0xFE,0x00}, // 'L'
    {0xC6,0xEE,0xFE,0xFE,0xD6,0xC6,0xC6,0x00}, // 'M'
    {0xC6,0xE6,0xF6,0xDE,0xCE,0xC6,0xC6,0x00}, // 'N'
    {0x7C,0xC6,0xC6,0xC6,0xC6,0xC6,0x7C,0x00}, // 'O'
    {0xFC,0x66,0x66,0x7C,0x60,0x60,0xF0,0x00}, // 'P'
    {0x7C,0xC6,0xC6,0xC6,0xD6,0xCC,0x76,0x00}, // 'Q'
    {0xFC,0x66,0x66,0x7C,0x6C,0x66,0xE6,0x00}, // 'R'
    {0x7C,0xC6,0x60,0x38,0x0C,0xC6,0x7C,0x00}, // 'S'
    {0x7E,0x5A,0x18,0x18,0x18,0x18,0x3C,0x00}, // 'T'
    {0xC6,0xC6,0xC6,0xC6,0xC6,0xC6,0x7C,0x00}, // 'U'
    {0xC6,0xC6,0xC6,0xC6,0x6C,0x38,0x10,0x00}, // 'V'
    {0xC6,0xC6,0xD6,0xFE,0xFE,0xEE,0xC6,0x00}, // 'W'
    {0xC6,0x6C,0x38,0x38,0x38,0x6C,0xC6,0x00}, // 'X'
    {0x66,0x66,0x66,0x3C,0x18,0x18,0x3C,0x00}, // 'Y'
    {0xFE,0xC6,0x8C,0x18,0x32,0x66,0xFE,0x00}, // 'Z'
    {0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00}, // '['
    {0xC0,0x60,0x30,0x18,0x0C,0x06,0x02,0x00}, // '\'
    {0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00}, // ']'
    {0x10,0x38,0x6C,0xC6,0x00,0x00,0x00,0x00}, // '^'
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xFF}, // '_'
    {0x30,0x18,0x0C,0x00,0x00,0x00,0x00,0x00}, // '`'
    {0x00,0x00,0x78,0x0C,0x7C,0xCC,0x76,0x00}, // 'a'
    {0xE0,0x60,0x7C,0x66,0x66,0x66,0xDC,0x00}, // 'b'
    {0x00,0x00,0x78,0xCC,0xC0,0xCC,0x78,0x00}, // 'c'
    {0x1C,0x0C,0x7C,0xCC,0xCC,0xCC,0x76,0x00}, // 'd'
    {0x00,0x00,0x78,0xCC,0xFC,0xC0,0x78,0x00}, // 'e'
    {0x38,0x6C,0x60,0xF0,0x60,0x60,0xF0,0x00}, // 'f'
    {0x00,0x00,0x76,0xCC,0xCC,0x7C,0x0C,0xF8}, // 'g'
    {0xE0,0x60,0x6C,0x76,0x66,0x66,0xE6,0x00}, // 'h'
    {0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00}, // 'i'
    {0x06,0x00,0x0E,0x06,0x06,0x66,0x3C,0x00}, // 'j'
    {0xE0,0x60,0x66,0x6C,0x78,0x6C,0xE6,0x00}, // 'k'
    {0x38,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // 'l'
    {0x00,0x00,0xEC,0xFE,0xD6,0xD6,0xD6,0x00}, // 'm'
    {0x00,0x00,0xDC,0x66,0x66,0x66,0x66,0x00}, // 'n'
    {0x00,0x00,0x78,0xCC,0xCC,0xCC,0x78,0x00}, // 'o'
    {0x00,0x00,0xDC,0x66,0x66,0x7C,0x60,0xF0}, // 'p'
    {0x00,0x00,0x76,0xCC,0xCC,0x7C,0x0C,0x1E}, // 'q'
    {0x00,0x00,0xDC,0x76,0x60,0x60,0xF0,0x00}, // 'r'
    {0x00,0x00,0x7C,0xC0,0x78,0x0C,0xF8,0x00}, // 's'
    {0x10,0x30,0x7C,0x30,0x30,0x34,0x18,0x00}, // 't'
    {0x00,0x00,0xCC,0xCC,0xCC,0xCC,0x76,0x00}, // 'u'
    {0x00,0x00,0xC6,0xC6,0x6C,0x38,0x10,0x00}, // 'v'
    {0x00,0x00,0xC6,0xD6,0xD6,0xFE,0x6C,0x00}, // 'w'
    {0x00,0x00,0xC6,0x6C,0x38,0x6C,0xC6,0x00}, // 'x'
    {0x00,0x00,0xC6,0xC6,0xCE,0x76,0x0C,0xF8}, // 'y'
    {0x00,0x00,0xFC,0x98,0x30,0x64,0xFC,0x00}, // 'z'
    {0x0E,0x18,0x18,0x70,0x18,0x18,0x0E,0x00}, // '{'
    {0x18,0x18,0x18,0x00,0x18,0x18,0x18,0x00}, // '|'
    {0x70,0x18,0x18,0x0E,0x18,0x18,0x70,0x00}, // '}'
    {0x76,0xDC,0x00,0x00,0x00,0x00,0x00,0x00}  // '~'
};

std::array<uint8_t, 3> OverlayRenderer::get_class_color(int class_id) {
    static const std::array<uint8_t, 3> PALETTE[] = {
        {255, 56, 56},    // 0: Vibrant Red
        {56, 160, 255},   // 1: Sky Blue
        {56, 255, 126},   // 2: Emerald Green
        {255, 158, 56},   // 3: Neon Orange
        {178, 56, 255},   // 4: Royal Purple
        {56, 255, 238},   // 5: Cyan
        {255, 56, 190},   // 6: Hot Pink
        {255, 224, 56},   // 7: Sunflower Yellow
        {124, 252, 0},    // 8: Lawn Green
        {255, 99, 71},    // 9: Tomato
        {0, 191, 255},    // 10: Deep Sky Blue
        {147, 112, 219},  // 11: Medium Purple
        {255, 20, 147},   // 12: Deep Pink
        {0, 250, 154},    // 13: Medium Spring Green
        {255, 140, 0},    // 14: Dark Orange
        {72, 209, 204},   // 15: Medium Turquoise
        {218, 112, 214},  // 16: Orchid
        {240, 230, 140},  // 17: Khaki
        {127, 255, 0},    // 18: Chartreuse
        {220, 20, 60},    // 19: Crimson
        {65, 105, 225},   // 20: Royal Blue
        {255, 105, 180},  // 21: Hot Pink 2
        {50, 205, 50},    // 22: Lime Green
        {255, 215, 0},    // 23: Gold
        {138, 43, 226},   // 24: Blue Violet
        {0, 206, 209},    // 25: Dark Turquoise
        {255, 69, 0},     // 26: Red Orange
        {30, 144, 255},   // 27: Dodger Blue
        {173, 255, 47},   // 28: Green Yellow
        {186, 85, 211},   // 29: Medium Orchid
        {0, 255, 127},    // 30: Spring Green
        {255, 160, 122}   // 31: Light Salmon
    };
    constexpr size_t NUM_COLORS = sizeof(PALETTE) / sizeof(PALETTE[0]);
    size_t idx = static_cast<size_t>(std::abs(class_id)) % NUM_COLORS;
    return PALETTE[idx];
}

void OverlayRenderer::draw_box(StreamFrame& frame,
                               const DetectionBox& box,
                               std::array<uint8_t, 3> color,
                               int thickness) const {
    if (frame.empty() || frame.channels != 3) {
        return;
    }

    const int w = frame.width;
    const int h = frame.height;

    // Auto-scale thickness if default or non-positive (bold, high-visibility)
    if (thickness <= 0) {
        thickness = std::max(3, static_cast<int>(std::max(w, h) / 200));
    }

    int x1 = std::clamp(static_cast<int>(box.x1), 0, w - 1);
    int y1 = std::clamp(static_cast<int>(box.y1), 0, h - 1);
    int x2 = std::clamp(static_cast<int>(box.x2), 0, w - 1);
    int y2 = std::clamp(static_cast<int>(box.y2), 0, h - 1);

    if (x2 <= x1 || y2 <= y1) {
        return;
    }

    // Draw borders with given thickness
    for (int t = 0; t < thickness; ++t) {
        // Horizontal top & bottom
        for (int x = x1; x <= x2; ++x) {
            int yt = std::clamp(y1 + t, 0, h - 1);
            int yb = std::clamp(y2 - t, 0, h - 1);
            size_t idx_top = static_cast<size_t>((yt * w + x) * 3);
            size_t idx_bot = static_cast<size_t>((yb * w + x) * 3);
            frame.data[idx_top + 0] = color[0];
            frame.data[idx_top + 1] = color[1];
            frame.data[idx_top + 2] = color[2];
            frame.data[idx_bot + 0] = color[0];
            frame.data[idx_bot + 1] = color[1];
            frame.data[idx_bot + 2] = color[2];
        }

        // Vertical left & right
        for (int y = y1; y <= y2; ++y) {
            int xl = std::clamp(x1 + t, 0, w - 1);
            int xr = std::clamp(x2 - t, 0, w - 1);
            size_t idx_l = static_cast<size_t>((y * w + xl) * 3);
            size_t idx_r = static_cast<size_t>((y * w + xr) * 3);
            frame.data[idx_l + 0] = color[0];
            frame.data[idx_l + 1] = color[1];
            frame.data[idx_l + 2] = color[2];
            frame.data[idx_r + 0] = color[0];
            frame.data[idx_r + 1] = color[1];
            frame.data[idx_r + 2] = color[2];
        }
    }

    // Build label string: "name 89%" or "class_0 92%"
    std::string label = box.class_name;
    if (label.empty()) {
        label = "class_" + std::to_string(box.class_id);
    }
    if (box.confidence > 0.0f) {
        char conf_buf[16];
        std::snprintf(conf_buf, sizeof(conf_buf), " %.0f%%", box.confidence * 100.0f);
        label += conf_buf;
    }

    // Dynamic resolution-aware font scale (large and readable)
    int scale = std::max(2, static_cast<int>(std::max(w, h) / 280));

    // Draw solid label banner background
    int label_len = static_cast<int>(label.length());
    int banner_w = label_len * 8 * scale + 6 * scale;
    int banner_h = 8 * scale + 6 * scale;
    int banner_y1 = std::max(0, y1 - banner_h);
    int banner_y2 = y1;

    for (int y = banner_y1; y < banner_y2; ++y) {
        for (int x = x1; x < std::min(w, x1 + banner_w); ++x) {
            size_t idx = static_cast<size_t>((y * w + x) * 3);
            frame.data[idx + 0] = color[0];
            frame.data[idx + 1] = color[1];
            frame.data[idx + 2] = color[2];
        }
    }

    // Contrast text color: white on dark banner, black on bright banner
    int brightness = static_cast<int>(0.299f * color[0] + 0.587f * color[1] + 0.114f * color[2]);
    std::array<uint8_t, 3> text_color = (brightness > 150) ? std::array<uint8_t, 3>{0, 0, 0} : std::array<uint8_t, 3>{255, 255, 255};

    // Render text inside banner with auto scale
    draw_text(frame, x1 + 3 * scale, banner_y1 + 3 * scale, label, text_color, scale);
}

void OverlayRenderer::draw_text(StreamFrame& frame,
                                int x,
                                int y,
                                const std::string& text,
                                std::array<uint8_t, 3> color,
                                int scale) const {
    if (frame.empty() || frame.channels != 3 || scale <= 0) {
        return;
    }

    const int w = frame.width;
    const int h = frame.height;
    int cur_x = x;

    for (char c : text) {
        if (c < 32 || c > 126) {
            c = '?';
        }
        int font_idx = c - 32;

        for (int row = 0; row < 8; ++row) {
            uint8_t bits = FONT_8X8[font_idx][row];
            for (int col = 0; col < 8; ++col) {
                if ((bits >> (7 - col)) & 0x01) {
                    for (int dy = 0; dy < scale; ++dy) {
                        for (int dx = 0; dx < scale; ++dx) {
                            int px = cur_x + col * scale + dx;
                            int py = y + row * scale + dy;
                            if (px >= 0 && px < w && py >= 0 && py < h) {
                                size_t idx = static_cast<size_t>((py * w + px) * 3);
                                frame.data[idx + 0] = color[0];
                                frame.data[idx + 1] = color[1];
                                frame.data[idx + 2] = color[2];
                            }
                        }
                    }
                }
            }
        }
        cur_x += 8 * scale;
    }
}

void OverlayRenderer::blend_mask(StreamFrame& frame, const SegmentationMask& mask) const {
    if (mask.probabilities.empty() || mask.width <= 0 || mask.height <= 0) {
        return;
    }
    blend_mask(frame, mask.probabilities.data(), mask.width, mask.height, mask.color, mask.alpha);
}

void OverlayRenderer::blend_mask(StreamFrame& frame,
                                 const float* mask_prob,
                                 int mask_w,
                                 int mask_h,
                                 std::array<uint8_t, 3> color,
                                 float alpha) const {
    if (frame.empty() || frame.channels != 3 || !mask_prob || mask_w <= 0 || mask_h <= 0) {
        return;
    }

    const int img_w = frame.width;
    const int img_h = frame.height;
    const float inv_alpha = 1.0f - alpha;

    for (int y = 0; y < img_h; ++y) {
        int my = (y * mask_h) / img_h;
        for (int x = 0; x < img_w; ++x) {
            int mx = (x * mask_w) / img_w;
            size_t m_idx = static_cast<size_t>(my * mask_w + mx);
            float prob = mask_prob[m_idx];

            // Blend only confident segmentation foreground
            if (prob > 0.5f) {
                size_t p_idx = static_cast<size_t>((y * img_w + x) * 3);
                frame.data[p_idx + 0] = static_cast<uint8_t>(inv_alpha * frame.data[p_idx + 0] + alpha * color[0]);
                frame.data[p_idx + 1] = static_cast<uint8_t>(inv_alpha * frame.data[p_idx + 1] + alpha * color[1]);
                frame.data[p_idx + 2] = static_cast<uint8_t>(inv_alpha * frame.data[p_idx + 2] + alpha * color[2]);
            }
        }
    }
}

void OverlayRenderer::render_results(StreamFrame& frame,
                                     const std::vector<DetectionBox>& boxes,
                                     const std::vector<SegmentationMask>& masks) const {
    // 1. Blend segmentation masks first as semi-transparent background
    for (const auto& mask : masks) {
        blend_mask(frame, mask);
    }

    // 2. Draw crisp bounding boxes and labels on top
    for (const auto& box : boxes) {
        auto col = get_class_color(box.class_id);
        draw_box(frame, box, col, 2);
    }
}

void OverlayRenderer::draw_line(StreamFrame& frame,
                               int x0, int y0, int x1, int y1,
                               std::array<uint8_t, 3> color,
                               int thickness) const {
    if (frame.empty() || frame.channels != 3) {
        return;
    }
    const int w = frame.width;
    const int h = frame.height;
    int half_t = std::max(1, thickness) / 2;

    int dx = std::abs(x1 - x0);
    int dy = std::abs(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx - dy;

    auto plot_point = [&](int cx, int cy) {
        for (int dy_off = -half_t; dy_off <= half_t; ++dy_off) {
            int py = cy + dy_off;
            if (py < 0 || py >= h) continue;
            for (int dx_off = -half_t; dx_off <= half_t; ++dx_off) {
                int px = cx + dx_off;
                if (px < 0 || px >= w) continue;
                size_t idx = static_cast<size_t>((py * w + px) * 3);
                frame.data[idx + 0] = color[0];
                frame.data[idx + 1] = color[1];
                frame.data[idx + 2] = color[2];
            }
        }
    };

    while (true) {
        plot_point(x0, y0);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 > -dy) {
            err -= dy;
            x0 += sx;
        }
        if (e2 < dx) {
            err += dx;
            y0 += sy;
        }
    }
}

void OverlayRenderer::draw_rotated_box(StreamFrame& frame,
                                       float cx, float cy, float w, float h, float angle_deg,
                                       std::array<uint8_t, 3> color,
                                       int thickness) const {
    if (frame.empty() || w <= 0.0f || h <= 0.0f) {
        return;
    }
    constexpr float DEG2RAD = 3.14159265358979323846f / 180.0f;
    float rad = angle_deg * DEG2RAD;
    float cos_a = std::cos(rad);
    float sin_a = std::sin(rad);

    float hw = w * 0.5f;
    float hh = h * 0.5f;

    // 4 corners relative to center
    float corners_x[4] = {-hw,  hw,  hw, -hw};
    float corners_y[4] = {-hh, -hh,  hh,  hh};

    int px[4], py[4];
    for (int i = 0; i < 4; ++i) {
        px[i] = static_cast<int>(std::round(cx + corners_x[i] * cos_a - corners_y[i] * sin_a));
        py[i] = static_cast<int>(std::round(cy + corners_x[i] * sin_a + corners_y[i] * cos_a));
    }

    for (int i = 0; i < 4; ++i) {
        int next = (i + 1) % 4;
        draw_line(frame, px[i], py[i], px[next], py[next], color, thickness);
    }
}

void OverlayRenderer::draw_polygon_hull(StreamFrame& frame,
                                        const std::vector<cv::Point2f>& pts,
                                        std::array<uint8_t, 3> color,
                                        int thickness) const {
    if (frame.empty() || pts.size() < 2) {
        return;
    }
    for (size_t i = 0; i < pts.size(); ++i) {
        size_t next = (i + 1) % pts.size();
        draw_line(frame,
                  static_cast<int>(std::round(pts[i].x)),
                  static_cast<int>(std::round(pts[i].y)),
                  static_cast<int>(std::round(pts[next].x)),
                  static_cast<int>(std::round(pts[next].y)),
                  color, thickness);
    }
}

void OverlayRenderer::draw_ellipse(StreamFrame& frame,
                                   float cx, float cy, float ax, float ay, float angle_deg,
                                   std::array<uint8_t, 3> color,
                                   int thickness,
                                   int num_segments) const {
    if (frame.empty() || ax <= 0.0f || ay <= 0.0f || num_segments < 3) {
        return;
    }
    constexpr float DEG2RAD = 3.14159265358979323846f / 180.0f;
    float rad = angle_deg * DEG2RAD;
    float cos_a = std::cos(rad);
    float sin_a = std::sin(rad);

    float step = (2.0f * 3.14159265358979323846f) / static_cast<float>(num_segments);
    int prev_x = 0, prev_y = 0;
    int first_x = 0, first_y = 0;

    for (int i = 0; i < num_segments; ++i) {
        float theta = static_cast<float>(i) * step;
        float lx = ax * std::cos(theta);
        float ly = ay * std::sin(theta);

        int gx = static_cast<int>(std::round(cx + lx * cos_a - ly * sin_a));
        int gy = static_cast<int>(std::round(cy + lx * sin_a + ly * cos_a));

        if (i == 0) {
            first_x = gx;
            first_y = gy;
        } else {
            draw_line(frame, prev_x, prev_y, gx, gy, color, thickness);
        }
        prev_x = gx;
        prev_y = gy;
    }
    draw_line(frame, prev_x, prev_y, first_x, first_y, color, thickness);
}

} // namespace stv::stream
