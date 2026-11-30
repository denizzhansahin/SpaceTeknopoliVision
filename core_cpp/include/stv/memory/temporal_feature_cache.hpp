// core_cpp/include/stv/memory/temporal_feature_cache.hpp
#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <list>
#include <mutex>
#include <memory>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <sstream>

#include "stv/memory/temporal_memory_contracts.hpp"

namespace stv::memory {

/**
 * @brief Concrete in-memory buffer payload holding feature tensor bytes.
 */
class SimpleFeaturePayload : public FeaturePayload {
public:
    explicit SimpleFeaturePayload(std::vector<uint8_t> data)
        : data_(std::move(data)) {}

    explicit SimpleFeaturePayload(size_t byte_count, uint8_t fill_val = 0)
        : data_(byte_count, fill_val) {}

    [[nodiscard]] std::uint64_t estimated_bytes() const noexcept override {
        return static_cast<std::uint64_t>(data_.size());
    }

    [[nodiscard]] const std::vector<uint8_t>& data() const noexcept {
        return data_;
    }

    [[nodiscard]] const uint8_t* raw_ptr() const noexcept {
        return data_.data();
    }

private:
    std::vector<uint8_t> data_;
};

/**
 * @brief Thread-safe LRU & TTL bounded in-memory Temporal Feature Cache.
 * Conforms to Planlama-21 Section 3.2, 5.1 & 7.2.
 */
class TemporalFeatureCache : public ITemporalFeatureCache {
public:
    struct Config {
        std::uint64_t max_bytes{256ULL * 1024ULL * 1024ULL}; // 256 MiB default
        std::size_t max_entries{32};
        std::int64_t ttl_ms{500}; // 500 ms TTL
    };

    TemporalFeatureCache()
        : config_() {}

    explicit TemporalFeatureCache(Config config)
        : config_(config) {}

    ~TemporalFeatureCache() override = default;

    [[nodiscard]] static std::string make_composite_key(const FeatureCacheKey& key) {
        std::ostringstream ss;
        ss << key.stream_id << "::"
           << key.session_id << "::"
           << key.model_fingerprint << "::"
           << key.preprocess_fingerprint << "::"
           << key.feature_route << "::"
           << key.width << "x" << key.height << "::"
           << key.sequence;
        return ss.str();
    }

    FeatureCacheResult lookup(const FeatureCacheKey& key) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::string comp_key = make_composite_key(key);
        auto it = entries_.find(comp_key);

        if (it == entries_.end()) {
            telemetry_.miss++;
            return {CacheStatus::Miss, nullptr, "Key not present in cache"};
        }

        // Check TTL expiration
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const auto age_ms = (now_ns - it->second.timestamp_ns) / 1'000'000LL;

        if (config_.ttl_ms > 0 && age_ms > config_.ttl_ms) {
            // Evict expired entry
            evict_entry_locked(it);
            telemetry_.invalidation++;
            telemetry_.miss++;
            return {CacheStatus::Invalidated, nullptr, "Entry expired by TTL"};
        }

        // Promote to most recently used
        lru_list_.erase(it->second.lru_iter);
        lru_list_.push_front(comp_key);
        it->second.lru_iter = lru_list_.begin();

        telemetry_.hit++;
        return {CacheStatus::Hit, it->second.payload, "Cache hit"};
    }

    bool insert(const FeatureCacheKey& key,
                std::shared_ptr<const FeaturePayload> payload) override {
        if (!payload) return false;

        std::lock_guard<std::mutex> lock(mutex_);
        const std::string comp_key = make_composite_key(key);
        const std::uint64_t payload_bytes = payload->estimated_bytes();

        // If payload alone exceeds total capacity, reject
        if (payload_bytes > config_.max_bytes) {
            return false;
        }

        // If key already exists, remove it first
        auto it = entries_.find(comp_key);
        if (it != entries_.end()) {
            evict_entry_locked(it);
        }

        // Enforce capacity: evict oldest until fits
        while ((current_bytes_ + payload_bytes > config_.max_bytes ||
                entries_.size() >= config_.max_entries) && !lru_list_.empty()) {
            const std::string& oldest_key = lru_list_.back();
            auto old_it = entries_.find(oldest_key);
            if (old_it != entries_.end()) {
                evict_entry_locked(old_it);
                telemetry_.evictions++;
            } else {
                lru_list_.pop_back();
            }
        }

        // Insert new entry
        lru_list_.push_front(comp_key);
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();

        Entry entry;
        entry.payload = std::move(payload);
        entry.timestamp_ns = now_ns;
        entry.stream_id = key.stream_id;
        entry.bytes = payload_bytes;
        entry.lru_iter = lru_list_.begin();

        entries_[comp_key] = std::move(entry);
        current_bytes_ += payload_bytes;
        telemetry_.estimated_bytes = current_bytes_;

        return true;
    }

    void invalidate_stream(const std::string& stream_id,
                           const std::string& reason) override {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.begin();
        while (it != entries_.end()) {
            if (it->second.stream_id == stream_id) {
                lru_list_.erase(it->second.lru_iter);
                current_bytes_ -= it->second.bytes;
                it = entries_.erase(it);
                telemetry_.invalidation++;
            } else {
                ++it;
            }
        }
        telemetry_.estimated_bytes = current_bytes_;
    }

    void clear(const std::string& reason) override {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        lru_list_.clear();
        current_bytes_ = 0;
        telemetry_.estimated_bytes = 0;
    }

    [[nodiscard]] CacheTelemetry telemetry() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return telemetry_;
    }

    [[nodiscard]] std::size_t entry_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return entries_.size();
    }

    [[nodiscard]] std::uint64_t current_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_bytes_;
    }

private:
    struct Entry {
        std::shared_ptr<const FeaturePayload> payload;
        std::int64_t timestamp_ns{0};
        std::string stream_id;
        std::uint64_t bytes{0};
        std::list<std::string>::iterator lru_iter;
    };

    void evict_entry_locked(typename std::unordered_map<std::string, Entry>::iterator it) {
        lru_list_.erase(it->second.lru_iter);
        current_bytes_ -= it->second.bytes;
        entries_.erase(it);
    }

    Config config_;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Entry> entries_;
    std::list<std::string> lru_list_;
    std::uint64_t current_bytes_{0};
    CacheTelemetry telemetry_{};
};

/**
 * @brief Test and mock model temporal reuse adapter conforming to Section 7.2.
 */
class MockTemporalReuseAdapter : public ITemporalReuseAdapter {
public:
    MockTemporalReuseAdapter(std::string fingerprint = "stv-test-model-v1",
                             bool supports_reuse = true,
                             std::int64_t max_dt_ns = 200'000'000LL) // 200 ms
        : fingerprint_(std::move(fingerprint)),
          supports_reuse_(supports_reuse),
          max_dt_ns_(max_dt_ns) {}

    [[nodiscard]] std::string fingerprint() const override {
        return fingerprint_;
    }

    [[nodiscard]] bool supports_temporal_reuse() const noexcept override {
        return supports_reuse_;
    }

    [[nodiscard]] bool can_reuse(const FrameContext& previous,
                                 const FrameContext& current) const override {
        if (!supports_reuse_) return false;
        if (previous.stream_id != current.stream_id) return false;
        if (previous.model_fingerprint != current.model_fingerprint) return false;
        if (previous.width != current.width || previous.height != current.height) return false;
        const auto dt = current.timestamp_ns - previous.timestamp_ns;
        if (dt < 0 || dt > max_dt_ns_) return false;
        return true;
    }

    void set_supports_reuse(bool flag) noexcept {
        supports_reuse_ = flag;
    }

private:
    std::string fingerprint_;
    bool supports_reuse_{true};
    std::int64_t max_dt_ns_{200'000'000LL};
};

} // namespace stv::memory
