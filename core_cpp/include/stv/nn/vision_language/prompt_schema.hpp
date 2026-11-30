#pragma once

#include <cstdint>
#include <string_view>

namespace stv::nn::vision_language {

/**
 * @brief Discriminant prompt type enumeration.
 */
enum class PromptType : uint8_t {
    Point = 0,
    Box = 1,
    Mask = 2,
    Text = 3,
    Exemplar = 4
};

/**
 * @brief Coordinate point prompt with positive/negative sign.
 */
struct PointPrompt {
    float x{0.0f};
    float y{0.0f};
    int32_t sign{1};          // +1: Foreground / Positive, -1: Background / Negative
    uint32_t frame_idx{0};     // Video temporal frame index

    constexpr PointPrompt() = default;
    constexpr PointPrompt(float px, float py, int32_t s = 1, uint32_t f = 0)
        : x(px), y(py), sign(s), frame_idx(f) {}

    [[nodiscard]] constexpr bool is_positive() const noexcept { return sign > 0; }
    [[nodiscard]] constexpr bool is_negative() const noexcept { return sign < 0; }
};

/**
 * @brief Bounding box prompt [x1, y1, x2, y2].
 */
struct BoxPrompt {
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};
    int32_t sign{1};          // +1: Inclusion box, -1: Exclusion box
    uint32_t frame_idx{0};

    constexpr BoxPrompt() = default;
    constexpr BoxPrompt(float px1, float py1, float px2, float py2, int32_t s = 1, uint32_t f = 0)
        : x1(px1), y1(py1), x2(px2), y2(py2), sign(s), frame_idx(f) {}

    [[nodiscard]] constexpr float width() const noexcept { return x2 - x1; }
    [[nodiscard]] constexpr float height() const noexcept { return y2 - y1; }
    [[nodiscard]] constexpr float area() const noexcept { return width() * height(); }
};

/**
 * @brief Textual prompt string view.
 */
struct TextPrompt {
    const char* text{nullptr};
    size_t length{0};

    constexpr TextPrompt() = default;
    constexpr TextPrompt(const char* str, size_t len) : text(str), length(len) {}

    [[nodiscard]] std::string_view as_string_view() const noexcept {
        return (text && length > 0) ? std::string_view(text, length) : std::string_view{};
    }
};

} // namespace stv::nn::vision_language
