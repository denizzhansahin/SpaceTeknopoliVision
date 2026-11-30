#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <unordered_map>
#include <sstream>

namespace stv::compiler {

/**
 * @brief Policy determining how the runtime reacts when an input falls outside ShapeProfile bounds.
 */
enum class ProfileFallbackPolicy : uint8_t {
    REJECT = 0,            // Immediately reject input and raise error
    FALLBACK_GENERAL = 1,  // Route to slower general unspecialized engine
    RESIZE_PAD = 2,        // Aspect-preserving resize with letterbox padding
    TILE = 3               // Tile large image into sub-window patches
};

inline std::string fallback_policy_name(ProfileFallbackPolicy policy) noexcept {
    switch (policy) {
        case ProfileFallbackPolicy::REJECT: return "REJECT";
        case ProfileFallbackPolicy::FALLBACK_GENERAL: return "FALLBACK_GENERAL";
        case ProfileFallbackPolicy::RESIZE_PAD: return "RESIZE_PAD";
        case ProfileFallbackPolicy::TILE: return "TILE";
        default: return "UNKNOWN";
    }
}

/**
 * @brief Formal input dimension and memory bounds contract.
 * Specifies min, optimal, and max tensor dimensions (e.g. [B, C, H, W]).
 */
struct ShapeProfile {
    std::string profile_name{"default_profile"};
    std::vector<int64_t> min_shape{1, 3, 224, 224};
    std::vector<int64_t> opt_shape{1, 3, 640, 640};
    std::vector<int64_t> max_shape{8, 3, 1280, 1280};
    size_t memory_bound_bytes{256 * 1024 * 1024}; // 256 MB default ceiling
    ProfileFallbackPolicy fallback_policy{ProfileFallbackPolicy::REJECT};

    [[nodiscard]] bool is_valid_input(const std::vector<int64_t>& shape) const noexcept {
        if (shape.size() != opt_shape.size()) {
            return false;
        }
        for (size_t d = 0; d < shape.size(); ++d) {
            if (shape[d] < min_shape[d] || shape[d] > max_shape[d]) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] size_t compute_peak_scratch_bytes(size_t element_size_bytes = 4) const noexcept {
        size_t max_elements = 1;
        for (auto dim : max_shape) {
            max_elements *= static_cast<size_t>(std::max<int64_t>(1, dim));
        }
        // Multiply by typical 4x buffer working multiplier for conv/attention scratch
        return max_elements * element_size_bytes * 4;
    }
};

/**
 * @brief Memory cache tracking optimized plans per shape key.
 */
class ShapeSpecializationCache {
public:
    static std::string make_key(const std::vector<int64_t>& shape) {
        std::ostringstream ss;
        for (size_t i = 0; i < shape.size(); ++i) {
            ss << shape[i] << (i + 1 < shape.size() ? "x" : "");
        }
        return ss.str();
    }

    void insert_plan(const std::string& key, uint64_t plan_id) {
        cache_[key] = plan_id;
    }

    [[nodiscard]] bool has_plan(const std::string& key) const noexcept {
        return cache_.find(key) != cache_.end();
    }

    [[nodiscard]] uint64_t get_plan(const std::string& key) const {
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            return it->second;
        }
        return 0;
    }

    void clear() noexcept {
        cache_.clear();
    }

private:
    std::unordered_map<std::string, uint64_t> cache_;
};

} // namespace stv::compiler
