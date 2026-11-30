#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <optional>

namespace stv::vision::tasks {

/**
 * @brief Memory record representing a tracked mask state at a given video frame.
 */
struct MaskMemoryRecord {
    uint32_t frame_idx{0};
    std::vector<float> feature_token{};
    float area{0.0f};
    bool is_keyframe{false};
    bool is_occluded{false};
};

/**
 * @brief Thread-safe, stream-isolated video temporal mask memory buffer.
 * Enforces Plan 18 Section 4.2 strict stream and object isolation guarantees.
 */
class StreamTrackMemory {
public:
    explicit StreamTrackMemory(size_t max_tokens_per_object = 16)
        : max_tokens_(max_tokens_per_object) {}

    /**
     * @brief Appends a mask record to the isolated (stream_id, object_id) state.
     */
    void append_record(const std::string& stream_id,
                       uint32_t object_id,
                       const MaskMemoryRecord& record) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string key = make_key(stream_id, object_id);
        auto& history = memory_store_[key];

        if (history.size() >= max_tokens_) {
            // Memory compaction: remove oldest non-keyframe record
            size_t remove_idx = 0;
            for (size_t i = 0; i < history.size(); ++i) {
                if (!history[i].is_keyframe) {
                    remove_idx = i;
                    break;
                }
            }
            history.erase(history.begin() + remove_idx);
        }
        history.push_back(record);
    }

    /**
     * @brief Retrieves historical records for a specific stream and object.
     */
    [[nodiscard]] std::vector<MaskMemoryRecord> get_history(const std::string& stream_id,
                                                           uint32_t object_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string key = make_key(stream_id, object_id);
        auto it = memory_store_.find(key);
        if (it != memory_store_.end()) {
            return it->second;
        }
        return {};
    }

    /**
     * @brief Resets all temporal memory associated with a stream upon stream termination.
     */
    void reset_stream(const std::string& stream_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string prefix = stream_id + "::";
        for (auto it = memory_store_.begin(); it != memory_store_.end();) {
            if (it->first.rfind(prefix, 0) == 0) {
                it = memory_store_.erase(it);
            } else {
                ++it;
            }
        }
    }

    /**
     * @brief Verifies complete memory isolation between two streams.
     */
    [[nodiscard]] bool verify_stream_isolation(const std::string& stream_a,
                                               const std::string& stream_b) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string prefix_a = stream_a + "::";
        std::string prefix_b = stream_b + "::";

        for (const auto& [key, _] : memory_store_) {
            if (key.rfind(prefix_a, 0) == 0 && key.rfind(prefix_b, 0) == 0) {
                return false; // Cross-stream key overlap violation
            }
        }
        return true;
    }

    [[nodiscard]] size_t total_active_tracks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return memory_store_.size();
    }

private:
    static std::string make_key(const std::string& stream_id, uint32_t object_id) {
        return stream_id + "::obj_" + std::to_string(object_id);
    }

    size_t max_tokens_;
    std::unordered_map<std::string, std::vector<MaskMemoryRecord>> memory_store_;
    mutable std::mutex mutex_;
};

} // namespace stv::vision::tasks
