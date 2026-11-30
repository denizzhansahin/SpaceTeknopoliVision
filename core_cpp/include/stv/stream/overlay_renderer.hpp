#pragma once

#include <stv/stream/stream_capturer.hpp>
#include <stv/cv/types.hpp>

#include <cstdint>
#include <string>
#include <vector>
#include <array>

namespace stv::stream {

struct DetectionBox {
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};
    float confidence{0.0f};
    int class_id{0};
    std::string class_name;
};

struct SegmentationMask {
    int width{0};
    int height{0};
    std::vector<float> probabilities; // Normalized [0.0, 1.0] probability map
    std::array<uint8_t, 3> color{0, 255, 128}; // RGB color
    float alpha{0.4f}; // Default alpha transparency blending (0.4)
};

/**
 * @brief High-Performance Zero-Dependency Visual Overlay Renderer.
 *
 * Provides fast in-place drawing of bounding boxes, text labels, and
 * semi-transparent segmentation masks directly into RGB StreamFrame buffers.
 */
class OverlayRenderer {
public:
    OverlayRenderer() = default;
    ~OverlayRenderer() = default;

    /**
     * @brief Draw a bounding box with configurable thickness and color.
     */
    void draw_box(StreamFrame& frame,
                  const DetectionBox& box,
                  std::array<uint8_t, 3> color = {0, 255, 0},
                  int thickness = 2) const;

    /**
     * @brief Draw text string at pixel coordinate (x, y) with simple built-in 8x8 font.
     */
    void draw_text(StreamFrame& frame,
                   int x,
                   int y,
                   const std::string& text,
                   std::array<uint8_t, 3> color = {255, 255, 255},
                   int scale = 1) const;

    /**
     * @brief Blend a semi-transparent segmentation mask over the frame (alpha blending).
     * Pixel_out = (1 - alpha) * Pixel_in + alpha * Color_mask
     */
    void blend_mask(StreamFrame& frame,
                    const SegmentationMask& mask) const;

    /**
     * @brief Raw pointer overload for segmentation mask blending.
     */
    void blend_mask(StreamFrame& frame,
                    const float* mask_prob,
                    int mask_w,
                    int mask_h,
                    std::array<uint8_t, 3> color = {0, 200, 255},
                    float alpha = 0.4f) const;

    /**
     * @brief Render an entire detection and segmentation result set onto the frame.
     */
    void render_results(StreamFrame& frame,
                        const std::vector<DetectionBox>& boxes,
                        const std::vector<SegmentationMask>& masks = {}) const;

    /**
     * @brief Helper to get standard distinct palette colors by class index.
     */
    static std::array<uint8_t, 3> get_class_color(int class_id);

    /**
     * @brief Draw a 2D line segment between (x0, y0) and (x1, y1) with thickness.
     */
    void draw_line(StreamFrame& frame,
                   int x0, int y0, int x1, int y1,
                   std::array<uint8_t, 3> color = {0, 255, 0},
                   int thickness = 2) const;

    /**
     * @brief Draw an oriented bounding box (OBB) defined by center, width, height, and angle (degrees).
     */
    void draw_rotated_box(StreamFrame& frame,
                          float cx, float cy, float w, float h, float angle_deg,
                          std::array<uint8_t, 3> color = {0, 255, 0},
                          int thickness = 2) const;

    /**
     * @brief Draw a closed polygon or convex hull from an ordered set of 2D points.
     */
    void draw_polygon_hull(StreamFrame& frame,
                           const std::vector<cv::Point2f>& pts,
                           std::array<uint8_t, 3> color = {0, 255, 255},
                           int thickness = 2) const;

    /**
     * @brief Draw an ellipse outline given center, semi-axes, and rotation angle.
     */
    void draw_ellipse(StreamFrame& frame,
                      float cx, float cy, float ax, float ay, float angle_deg,
                      std::array<uint8_t, 3> color = {255, 100, 0},
                      int thickness = 2,
                      int num_segments = 36) const;
};

} // namespace stv::stream
