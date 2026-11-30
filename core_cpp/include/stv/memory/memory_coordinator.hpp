// core_cpp/include/stv/memory/memory_coordinator.hpp
#pragma once

#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <cstdint>
#include <sstream>

#include "stv/memory/temporal_memory_contracts.hpp"
#include "stv/memory/temporal_feature_cache.hpp"
#include "stv/memory/temporal_state_cache.hpp"
#include "stv/memory/spatial_entity_memory.hpp"

namespace stv::memory {

/**
 * @brief Unified telemetry structure conforming to Section 9.4.
 */
struct UnifiedMemoryTelemetry {
    std::uint64_t stv_tfc_hit_total{0};
    std::uint64_t stv_tfc_miss_total{0};
    std::uint64_t stv_tfc_invalidation_total{0};
    std::uint64_t stv_tfc_bytes{0};
    std::size_t stv_tsc_active_tracks{0};
    std::size_t stv_tsc_lost_tracks{0};
    std::uint64_t stv_tsc_ambiguous_matches_total{0};
    std::size_t stv_spatial_entities{0};
    std::uint64_t stv_spatial_association_reject_total{0};
    std::uint64_t stv_budget_evictions_total{0};
    std::uint64_t stv_total_memory_bytes{0};
};

/**
 * @brief Master C++ Memory Coordinator orchestrating TFC, TSC, and Spatial Entity Memory.
 * Conforms to Planlama-21 Section 3.1, 7.1 & 9.1.
 */
class MemoryCoordinator {
public:
    explicit MemoryCoordinator(MemoryBudgetConfig budget = {},
                              std::shared_ptr<IPersistenceAdapter> persistence = nullptr,
                              std::shared_ptr<ITransformProvider> tf_provider = nullptr)
        : budget_(budget) {
        // Initialize sub-engines
        TemporalFeatureCache::Config tfc_cfg;
        tfc_cfg.max_bytes = budget_.tfc_budget_mb * 1024ULL * 1024ULL;
        tfc_cfg.ttl_ms = budget_.ttl_ms;
        tfc_ = std::make_shared<TemporalFeatureCache>(tfc_cfg);

        StateCacheConfig tsc_cfg;
        tsc_cfg.max_tracks = budget_.tsc_max_tracks;
        tsc_cfg.association_ambiguity_margin = budget_.ambiguity_margin;
        tsc_ = std::make_shared<TemporalStateCache>(tsc_cfg);

        SpatialMemoryConfig spatial_cfg;
        spatial_cfg.max_entities = budget_.spatial_max_entities;
        spatial_cfg.ambiguity_margin = budget_.ambiguity_margin;
        spatial_ = std::make_shared<SpatialEntityMemory>(spatial_cfg, persistence, tf_provider);
    }

    ~MemoryCoordinator() = default;

    /**
     * @brief Per-frame coordination entrypoint for video inference stream.
     */
    void process_frame(const FrameContext& frame,
                      const std::vector<Box2D>& detections,
                      const std::vector<EntityObservation>& observations = {}) {
        std::lock_guard<std::mutex> lock(mutex_);

        // 1. Advance and update TSC tracks
        tsc_->begin_frame(frame);
        tsc_->predict(frame.timestamp_ns);
        tsc_->update(frame, detections);

        // 2. Feed spatial observations into SpatialEntityMemory
        for (const auto& obs : observations) {
            spatial_->observe(obs);
        }

        // 3. Enforce overall budget limit (512 MB ceiling)
        const std::uint64_t max_allowed_bytes = budget_.max_total_memory_mb * 1024ULL * 1024ULL;
        const std::uint64_t current_tfc_bytes = tfc_->current_bytes();

        if (current_tfc_bytes > max_allowed_bytes) {
            // Evict oldest TFC entries to relieve memory pressure
            tfc_->clear("Budget limit exceeded");
            budget_evictions_++;
        }
    }

    void reset_stream(const std::string& stream_id, const std::string& reason = "Stream reset") {
        std::lock_guard<std::mutex> lock(mutex_);
        tfc_->invalidate_stream(stream_id, reason);
        tsc_->reset_stream(stream_id, reason);
    }

    void clear(const std::string& reason = "Manual coordinator clear") {
        std::lock_guard<std::mutex> lock(mutex_);
        tfc_->clear(reason);
        tsc_->reset_stream("", reason);
        spatial_->flush();
    }

    [[nodiscard]] UnifiedMemoryTelemetry telemetry() const {
        std::lock_guard<std::mutex> lock(mutex_);
        UnifiedMemoryTelemetry tel;
        const auto tfc_tel = tfc_->telemetry();
        tel.stv_tfc_hit_total = tfc_tel.hit;
        tel.stv_tfc_miss_total = tfc_tel.miss;
        tel.stv_tfc_invalidation_total = tfc_tel.invalidation;
        tel.stv_tfc_bytes = tfc_tel.estimated_bytes;

        tel.stv_tsc_active_tracks = tsc_->active_track_count();
        tel.stv_tsc_lost_tracks = tsc_->lost_track_count();
        tel.stv_tsc_ambiguous_matches_total = tsc_->ambiguous_match_count();

        tel.stv_spatial_entities = spatial_->entity_count();
        tel.stv_spatial_association_reject_total = spatial_->ambiguous_association_count();
        tel.stv_budget_evictions_total = budget_evictions_ + tfc_tel.evictions;
        tel.stv_total_memory_bytes = tel.stv_tfc_bytes;
        return tel;
    }

    [[nodiscard]] std::shared_ptr<TemporalFeatureCache> tfc() const noexcept {
        return tfc_;
    }

    [[nodiscard]] std::shared_ptr<TemporalStateCache> tsc() const noexcept {
        return tsc_;
    }

    [[nodiscard]] std::shared_ptr<SpatialEntityMemory> spatial() const noexcept {
        return spatial_;
    }

    [[nodiscard]] const MemoryBudgetConfig& budget() const noexcept {
        return budget_;
    }

private:
    MemoryBudgetConfig budget_;
    mutable std::mutex mutex_;
    std::shared_ptr<TemporalFeatureCache> tfc_;
    std::shared_ptr<TemporalStateCache> tsc_;
    std::shared_ptr<SpatialEntityMemory> spatial_;
    std::uint64_t budget_evictions_{0};
};

} // namespace stv::memory
