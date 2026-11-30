#pragma once

#include <string>
#include <unordered_map>
#include <any>
#include <cstdint>

namespace stv::vision::graph {

/**
 * StreamContext carries state across frames for a specific stream/video session,
 * preventing reliance on global static state for trackers or background models.
 */
class StreamContext {
public:
    explicit StreamContext(uint64_t stream_id = 0) : stream_id_(stream_id) {}

    [[nodiscard]] uint64_t stream_id() const noexcept { return stream_id_; }

    void set_state(const std::string& key, std::any value) {
        state_map_[key] = std::move(value);
    }

    template <typename T>
    [[nodiscard]] T* get_state(const std::string& key) {
        auto it = state_map_.find(key);
        if (it != state_map_.end()) {
            return std::any_cast<T>(&it->second);
        }
        return nullptr;
    }

    template <typename T>
    [[nodiscard]] const T* get_state(const std::string& key) const {
        auto it = state_map_.find(key);
        if (it != state_map_.end()) {
            return std::any_cast<T>(&it->second);
        }
        return nullptr;
    }

    [[nodiscard]] bool has_state(const std::string& key) const noexcept {
        return state_map_.find(key) != state_map_.end();
    }

    void clear_state(const std::string& key) {
        state_map_.erase(key);
    }

    void reset() {
        state_map_.clear();
    }

    [[nodiscard]] size_t state_count() const noexcept {
        return state_map_.size();
    }

private:
    uint64_t stream_id_{0};
    std::unordered_map<std::string, std::any> state_map_;
};

} // namespace stv::vision::graph
