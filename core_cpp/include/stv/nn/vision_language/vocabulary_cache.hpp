#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <optional>
#include <cstdint>
#include <sstream>
#include <iomanip>

namespace stv::nn::vision_language {

/**
 * @brief Computes deterministic hash-based cache key from prompt metadata.
 * Conforms to Plan 18 Section 4.1 engineering requirements.
 */
inline std::string compute_cache_key(const std::string& prompt,
                                     const std::string& tokenizer_rev,
                                     const std::string& weights_hash,
                                     const std::string& preprocess_hash) {
    std::string composite = prompt + "::" + tokenizer_rev + "::" + weights_hash + "::" + preprocess_hash;
    // Fast 64-bit FNV-1a hash
    uint64_t hash = 14695981039346656037ULL;
    for (char c : composite) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    std::stringstream ss;
    ss << "vocab_key_" << std::hex << std::setfill('0') << std::setw(16) << hash;
    return ss.str();
}

/**
 * @brief Bounded, thread-safe cache storing precomputed vocabulary embeddings.
 */
class VocabularyCache {
public:
    explicit VocabularyCache(size_t max_entries = 1000)
        : max_entries_(max_entries) {}

    void insert(const std::string& key, const std::vector<float>& embedding) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cache_.size() >= max_entries_ && cache_.find(key) == cache_.end()) {
            // Simple eviction: remove first entry
            cache_.erase(cache_.begin());
        }
        cache_[key] = embedding;
    }

    [[nodiscard]] std::optional<std::vector<float>> lookup(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            hits_++;
            return it->second;
        }
        misses_++;
        return std::nullopt;
    }

    void invalidate(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        cache_.erase(key);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        cache_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    [[nodiscard]] size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cache_.size();
    }

    [[nodiscard]] size_t hits() const noexcept { return hits_; }
    [[nodiscard]] size_t misses() const noexcept { return misses_; }

private:
    size_t max_entries_;
    std::unordered_map<std::string, std::vector<float>> cache_;
    size_t hits_{0};
    size_t misses_{0};
    mutable std::mutex mutex_;
};

} // namespace stv::nn::vision_language
