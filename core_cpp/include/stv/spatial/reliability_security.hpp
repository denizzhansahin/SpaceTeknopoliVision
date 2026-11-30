#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <array>
#include <vector>
#include <span>
#include "stv/security/model_signature.hpp"

namespace stv::spatial {

#pragma pack(push, 1)
/**
 * @brief 64-byte strict binary header for spatial map and session artifacts (Master Plan Section 20.2).
 */
struct SpatialArtifactHeaderCpp {
    uint32_t magic{0x5356534D};   // 'SVSM' (SpaceTeknopoliVision Spatial Map)
    uint16_t version_major{1};
    uint16_t version_minor{0};
    uint32_t flags{0};             // Bit 0: is_encrypted, Bit 1: is_compressed
    uint64_t payload_size{0};
    uint64_t timestamp_ns{0};
    uint32_t checksum_crc32{0};
    uint8_t  sha256_digest[32]{0};
};
#pragma pack(pop)

static_assert(sizeof(SpatialArtifactHeaderCpp) == 64, "SpatialArtifactHeaderCpp must be exactly 64 bytes");

/**
 * @brief Verifies SHA-256 and CRC32 cryptographic integrity of spatial artifacts.
 */
class SpatialChecksumVerifierCpp {
public:
    static constexpr uint32_t EXPECTED_MAGIC = 0x5356534D;

    /**
     * @brief Computes SHA-256 digest of arbitrary buffer.
     */
    static std::array<uint8_t, 32> compute_sha256(const uint8_t* data, size_t length) noexcept;

    /**
     * @brief Formats 32-byte digest into a 64-character lowercase hexadecimal string.
     */
    static std::string to_hex_string(const uint8_t* digest, size_t length = 32) noexcept;

    /**
     * @brief Validates spatial artifact header magic and payload integrity.
     */
    static bool validate_header_and_payload(const uint8_t* buffer, size_t total_length) noexcept;
};

/**
 * @brief Atomic file writer guaranteeing crash resilience:
 * 1. Writes to temporary file: "<target_path>.tmp"
 * 2. Flushes OS buffer (fsync)
 * 3. Atomically renames to "<target_path>"
 */
class AtomicFileWriterCpp {
public:
    static bool write_atomic(const std::string& target_path, const uint8_t* data, size_t length) noexcept;
    static bool cleanup_orphaned_tmp(const std::string& target_path) noexcept;
};

/**
 * @brief Zero-heap log redactor that masks sensitive PII (phone numbers, IPv4 addresses, secrets)
 * from logging output strings (Master Plan Section 34.2 & ADR-0023).
 */
class SpatialLogRedactorCpp {
public:
    /**
     * @brief Redacts sensitive patterns in-place or copies into output buffer.
     * Replaces phone numbers with "[REDACTED_PHONE]" and IPv4 addresses with "[REDACTED_IP]".
     */
    static std::string redact_string(std::string_view input) noexcept;
};

/**
 * @brief Monitors memory growth during soak runs (8-72 hours) to detect memory leaks.
 * Evaluates slope dM/dt <= epsilon (Master Plan Section 24 Faz 22).
 */
class SoakStabilityMonitorCpp {
public:
    static constexpr size_t MAX_SAMPLES = 128;

    struct MemorySample {
        uint64_t elapsed_seconds{0};
        uint64_t rss_bytes{0};
    };

    SoakStabilityMonitorCpp(uint64_t max_allowed_growth_bytes_per_hour = 1024ULL * 1024ULL) noexcept
        : max_growth_rate_per_hour_(max_allowed_growth_bytes_per_hour) {}

    void record_sample(uint64_t elapsed_seconds, uint64_t rss_bytes) noexcept;

    [[nodiscard]] size_t sample_count() const noexcept { return count_; }
    [[nodiscard]] uint64_t peak_rss_bytes() const noexcept { return peak_rss_; }

    /**
     * @brief Computes linear regression slope of memory growth in bytes per hour.
     */
    [[nodiscard]] double compute_growth_rate_bytes_per_hour() const noexcept;

    /**
     * @brief Checks if memory growth slope is within acceptable bounds (no leak).
     */
    [[nodiscard]] bool is_stable_no_leak() const noexcept;

    void reset() noexcept;

private:
    uint64_t max_growth_rate_per_hour_{1024 * 1024};
    std::array<MemorySample, MAX_SAMPLES> samples_{};
    size_t count_{0};
    uint64_t peak_rss_{0};
};

} // namespace stv::spatial
