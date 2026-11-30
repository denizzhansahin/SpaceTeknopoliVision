#pragma once

#include <cstdint>
#include <string_view>
#include "stv/nn/vision_language/prompt_schema.hpp"

namespace stv::vision::tasks {

using PromptType = stv::nn::vision_language::PromptType;
using PointPrompt = stv::nn::vision_language::PointPrompt;
using BoxPrompt = stv::nn::vision_language::BoxPrompt;
using TextPrompt = stv::nn::vision_language::TextPrompt;

/**
 * @brief Universal C++20 Prompt container uniting spatial and linguistic cues.
 */
struct Prompt {
    PromptType type{PromptType::Point};
    PointPrompt point{};
    BoxPrompt box{};
    TextPrompt text{};

    static constexpr Prompt FromPoint(float x, float y, int32_t sign = 1, uint32_t frame_idx = 0) noexcept {
        Prompt p{};
        p.type = PromptType::Point;
        p.point = PointPrompt{x, y, sign, frame_idx};
        return p;
    }

    static constexpr Prompt FromBox(float x1, float y1, float x2, float y2, int32_t sign = 1, uint32_t frame_idx = 0) noexcept {
        Prompt p{};
        p.type = PromptType::Box;
        p.box = BoxPrompt{x1, y1, x2, y2, sign, frame_idx};
        return p;
    }

    static constexpr Prompt FromText(const char* str, size_t len) noexcept {
        Prompt p{};
        p.type = PromptType::Text;
        p.text = TextPrompt{str, len};
        return p;
    }
};

} // namespace stv::vision::tasks
