// core_cpp/include/stv/memory/temporal_memory_contracts.hpp
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <array>
#include <ostream>

namespace stv::memory {

/**
 * @brief Common FrameContext contract conforming to Planlama-21 Section 4.1 & 7.1.
 */
struct FrameContext {
    std::string stream_id;          // Kamera veya video akışının sabit kimliği
    std::string session_id;         // Oturum kimliği
    std::uint64_t sequence{0};      // Akış içinde monotonik artan sıra numarası
    std::int64_t timestamp_ns{0};   // Monotonik saat tabanlı zaman damgası (ns)
    std::uint32_t width{0};         // Çerçeve genişliği
    std::uint32_t height{0};        // Çerçeve yüksekliği
    std::string model_fingerprint;  // Model ağırlık/mimari özeti
    std::string preprocess_fingerprint; // Normalizasyon/letterbox özeti

    [[nodiscard]] bool is_valid() const noexcept {
        return !stream_id.empty() && width > 0 && height > 0 && timestamp_ns >= 0;
    }
};

/**
 * @brief 3D point in a specific reference coordinate frame with uncertainty.
 */
struct Point3D {
    double x{0.0};
    double y{0.0};
    double z{0.0};
    std::string frame_id{"camera_optical_frame"}; // REP-103 convention
    std::int64_t timestamp_ns{0};
    std::array<double, 9> covariance{
        0.01, 0.0, 0.0,
        0.0, 0.01, 0.0,
        0.0, 0.0, 0.04
    }; // 3x3 error covariance matrix
};

/**
 * @brief Single visual or sensor observation of an entity candidate.
 */
struct EntityObservation {
    std::string observation_id;
    std::string stream_id;
    std::string track_id;
    std::optional<std::string> entity_id{std::nullopt};
    std::string class_label;
    double detector_score{0.0}; // Raw model score (not calibrated probability)
    std::optional<Point3D> position{std::nullopt};
    bool association_ambiguous{false};
};

/**
 * @brief Telemetry counters for cache monitoring and auditing.
 */
struct CacheTelemetry {
    std::uint64_t hit{0};
    std::uint64_t miss{0};
    std::uint64_t invalidation{0};
    std::uint64_t unsupported{0};
    std::uint64_t evictions{0};
    std::uint64_t estimated_bytes{0};

    [[nodiscard]] double hit_ratio() const noexcept {
        std::uint64_t total = hit + miss;
        return total > 0 ? static_cast<double>(hit) / static_cast<double>(total) : 0.0;
    }
};

// ---------------------------------------------------------------------------
// 1. TFC: Temporal Feature Cache Contracts
// ---------------------------------------------------------------------------

enum class CacheStatus : std::uint8_t {
    Hit = 0,
    Miss = 1,
    Unsupported = 2,
    Invalidated = 3
};

inline std::ostream& operator<<(std::ostream& os, CacheStatus s) {
    switch (s) {
        case CacheStatus::Hit:         return os << "Hit";
        case CacheStatus::Miss:        return os << "Miss";
        case CacheStatus::Unsupported: return os << "Unsupported";
        case CacheStatus::Invalidated: return os << "Invalidated";
        default:                       return os << "Unknown";
    }
}

struct FeatureCacheKey {
    std::string stream_id;
    std::string session_id;
    std::string model_fingerprint;
    std::string preprocess_fingerprint;
    std::string feature_route;
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::uint64_t sequence{0};

    bool operator==(const FeatureCacheKey& other) const noexcept {
        return stream_id == other.stream_id &&
               session_id == other.session_id &&
               model_fingerprint == other.model_fingerprint &&
               preprocess_fingerprint == other.preprocess_fingerprint &&
               feature_route == other.feature_route &&
               width == other.width &&
               height == other.height &&
               sequence == other.sequence;
    }
};

class FeaturePayload {
public:
    virtual ~FeaturePayload() = default;
    [[nodiscard]] virtual std::uint64_t estimated_bytes() const noexcept = 0;
};

struct FeatureCacheResult {
    CacheStatus status{CacheStatus::Miss};
    std::shared_ptr<const FeaturePayload> payload{nullptr};
    std::string reason;
};

class ITemporalFeatureCache {
public:
    virtual ~ITemporalFeatureCache() = default;
    virtual FeatureCacheResult lookup(const FeatureCacheKey& key) = 0;
    virtual bool insert(const FeatureCacheKey& key,
                        std::shared_ptr<const FeaturePayload> payload) = 0;
    virtual void invalidate_stream(const std::string& stream_id,
                                   const std::string& reason) = 0;
    virtual void clear(const std::string& reason) = 0;
    virtual CacheTelemetry telemetry() const = 0;
};

class ITemporalReuseAdapter {
public:
    virtual ~ITemporalReuseAdapter() = default;
    [[nodiscard]] virtual std::string fingerprint() const = 0;
    [[nodiscard]] virtual bool supports_temporal_reuse() const noexcept = 0;
    [[nodiscard]] virtual bool can_reuse(const FrameContext& previous,
                                         const FrameContext& current) const = 0;
};

// ---------------------------------------------------------------------------
// 2. TSC: Temporal State Cache Contracts
// ---------------------------------------------------------------------------

enum class TrackStatus : std::uint8_t {
    Tentative = 0,
    Confirmed = 1,
    Lost = 2,
    Removed = 3
};

inline std::ostream& operator<<(std::ostream& os, TrackStatus s) {
    switch (s) {
        case TrackStatus::Tentative: return os << "Tentative";
        case TrackStatus::Confirmed: return os << "Confirmed";
        case TrackStatus::Lost:      return os << "Lost";
        case TrackStatus::Removed:   return os << "Removed";
        default:                     return os << "Unknown";
    }
}

struct Box2D {
    double x{0.0};      // Sol-üst köşe X
    double y{0.0};      // Sol-üst köşe Y
    double width{0.0};  // Genişlik
    double height{0.0}; // Yükseklik

    [[nodiscard]] double area() const noexcept {
        return (width > 0.0 && height > 0.0) ? (width * height) : 0.0;
    }

    [[nodiscard]] double iou(const Box2D& other) const noexcept {
        double x1 = std::max(x, other.x);
        double y1 = std::max(y, other.y);
        double x2 = std::min(x + width, other.x + other.width);
        double y2 = std::min(y + height, other.y + other.height);
        double inter_w = std::max(0.0, x2 - x1);
        double inter_h = std::max(0.0, y2 - y1);
        double intersection = inter_w * inter_h;
        double union_area = area() + other.area() - intersection;
        return union_area > 0.0 ? (intersection / union_area) : 0.0;
    }
};

struct TrackState {
    std::string track_id;
    TrackStatus status{TrackStatus::Tentative};
    Box2D box;
    double vx{0.0}; // piksel / saniye (frame hızı değil)
    double vy{0.0};
    std::int64_t last_timestamp_ns{0};
    std::uint32_t missed_frames{0};
    double state_confidence{0.0};
};

class ITemporalStateCache {
public:
    virtual ~ITemporalStateCache() = default;
    virtual void begin_frame(const FrameContext& frame) = 0;
    virtual std::vector<TrackState> predict(std::int64_t timestamp_ns) = 0;
    virtual void update(const FrameContext& frame,
                        const std::vector<Box2D>& detections) = 0;
    virtual void reset_stream(const std::string& stream_id,
                              const std::string& reason) = 0;
};

// ---------------------------------------------------------------------------
// 3. Spatial / Entity Memory Contracts
// ---------------------------------------------------------------------------

struct Transform3D {
    std::string target_frame; // örn. "map"
    std::string source_frame; // örn. "camera_optical"
    std::int64_t timestamp_ns{0};
    // 4x4 Homojen dönüşüm matrisi (row-major). Semantik: target_from_source
    std::array<double, 16> matrix{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };

    [[nodiscard]] Point3D transform(const Point3D& p) const noexcept {
        Point3D out;
        out.frame_id = target_frame;
        out.timestamp_ns = timestamp_ns;
        out.x = matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z + matrix[3];
        out.y = matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z + matrix[7];
        out.z = matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z + matrix[11];
        return out;
    }
};

class ITransformProvider {
public:
    virtual ~ITransformProvider() = default;
    virtual std::optional<Transform3D> lookup(
        const std::string& target_frame,
        const std::string& source_frame,
        std::int64_t timestamp_ns) const = 0;
};

class ISpatialEntityMemory {
public:
    virtual ~ISpatialEntityMemory() = default;
    virtual void observe(const EntityObservation& observation) = 0;
    virtual std::optional<EntityObservation> get_latest(
        const std::string& entity_id) const = 0;
    virtual bool flush() = 0;
};

// ---------------------------------------------------------------------------
// 4. Memory Budget & Configuration
// ---------------------------------------------------------------------------

struct MemoryBudgetConfig {
    std::uint64_t max_total_memory_mb{512};
    std::uint64_t tfc_budget_mb{256};
    std::uint32_t tsc_max_tracks{512};
    std::uint32_t spatial_max_entities{10000};
    std::uint32_t ttl_ms{500};
    double ambiguity_margin{0.08};
    bool fail_safe_on_invalid{true};
    bool tfc_enabled_default{false};
};

} // namespace stv::memory
