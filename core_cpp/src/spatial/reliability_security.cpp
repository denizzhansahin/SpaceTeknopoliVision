#include "stv/spatial/reliability_security.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <regex>

namespace stv::spatial {

std::array<uint8_t, 32> SpatialChecksumVerifierCpp::compute_sha256(const uint8_t* data, size_t length) noexcept {
    stv::security::detail::SHA256 sha;
    if (data != nullptr && length > 0) {
        sha.update(data, length);
    }
    return sha.finalize_bytes();
}

std::string SpatialChecksumVerifierCpp::to_hex_string(const uint8_t* digest, size_t length) noexcept {
    if (digest == nullptr || length == 0) {
        return "";
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < length; ++i) {
        oss << std::setw(2) << static_cast<int>(digest[i]);
    }
    return oss.str();
}

bool SpatialChecksumVerifierCpp::validate_header_and_payload(const uint8_t* buffer, size_t total_length) noexcept {
    if (buffer == nullptr || total_length < sizeof(SpatialArtifactHeaderCpp)) {
        return false;
    }

    SpatialArtifactHeaderCpp hdr;
    std::memcpy(&hdr, buffer, sizeof(SpatialArtifactHeaderCpp));

    if (hdr.magic != EXPECTED_MAGIC) {
        return false;
    }

    if (sizeof(SpatialArtifactHeaderCpp) + hdr.payload_size != total_length) {
        return false;
    }

    // Verify SHA-256 payload checksum
    const uint8_t* payload_ptr = buffer + sizeof(SpatialArtifactHeaderCpp);
    auto computed_sha = compute_sha256(payload_ptr, hdr.payload_size);

    return std::memcmp(computed_sha.data(), hdr.sha256_digest, 32) == 0;
}

bool AtomicFileWriterCpp::write_atomic(const std::string& target_path, const uint8_t* data, size_t length) noexcept {
    if (target_path.empty() || (length > 0 && data == nullptr)) {
        return false;
    }

    const std::string tmp_path = target_path + ".tmp";

    // 1. Write to temporary file
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return false;
        }
        if (length > 0) {
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(length));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::remove(tmp_path.c_str());
            return false;
        }
    }

    // 2. Atomically rename temporary file to target path
    if (std::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        // Fallback for Windows or cross-device edge cases: remove and rename
        std::remove(target_path.c_str());
        if (std::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }

    return true;
}

bool AtomicFileWriterCpp::cleanup_orphaned_tmp(const std::string& target_path) noexcept {
    const std::string tmp_path = target_path + ".tmp";
    return std::remove(tmp_path.c_str()) == 0;
}

std::string SpatialLogRedactorCpp::redact_string(std::string_view input) noexcept {
    std::string text(input);

    // 1. Redact standard IPv4 addresses (e.g. 192.168.1.10)
    static const std::regex ip_regex(R"(\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b)");
    text = std::regex_replace(text, ip_regex, "[REDACTED_IP]");

    // 2. Redact phone numbers (international or standard national e.g. +90 555 123 4567 or 555-123-4567)
    static const std::regex phone_regex(R"((\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})");
    text = std::regex_replace(text, phone_regex, "[REDACTED_PHONE]");

    // 3. Redact API / Bearer tokens (e.g. token=abc123xyz or Bearer eyJhbGciOi...)
    static const std::regex token_regex(R"((Bearer\s+|api_key=|token=)[a-zA-Z0-9_\-\.]{8,})", std::regex_constants::icase);
    text = std::regex_replace(text, token_regex, "$1[REDACTED_TOKEN]");

    return text;
}

void SoakStabilityMonitorCpp::record_sample(uint64_t elapsed_seconds, uint64_t rss_bytes) noexcept {
    if (count_ < MAX_SAMPLES) {
        samples_[count_++] = MemorySample{elapsed_seconds, rss_bytes};
    } else {
        // Shift left
        for (size_t i = 1; i < MAX_SAMPLES; ++i) {
            samples_[i - 1] = samples_[i];
        }
        samples_[MAX_SAMPLES - 1] = MemorySample{elapsed_seconds, rss_bytes};
    }

    if (rss_bytes > peak_rss_) {
        peak_rss_ = rss_bytes;
    }
}

double SoakStabilityMonitorCpp::compute_growth_rate_bytes_per_hour() const noexcept {
    if (count_ < 2) {
        return 0.0;
    }

    // Linear regression: y = m*x + c, compute slope m (bytes per second)
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xy = 0.0;
    double sum_xx = 0.0;
    const double n = static_cast<double>(count_);

    for (size_t i = 0; i < count_; ++i) {
        const double x = static_cast<double>(samples_[i].elapsed_seconds);
        const double y = static_cast<double>(samples_[i].rss_bytes);
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_xx += x * x;
    }

    const double denom = (n * sum_xx - sum_x * sum_x);
    if (std::abs(denom) < 1e-9) {
        return 0.0;
    }

    const double slope_bytes_per_sec = (n * sum_xy - sum_x * sum_y) / denom;
    return slope_bytes_per_sec * 3600.0; // Convert to bytes per hour
}

bool SoakStabilityMonitorCpp::is_stable_no_leak() const noexcept {
    const double rate = compute_growth_rate_bytes_per_hour();
    return rate <= static_cast<double>(max_growth_rate_per_hour_);
}

void SoakStabilityMonitorCpp::reset() noexcept {
    count_ = 0;
    peak_rss_ = 0;
    samples_.fill(MemorySample{});
}

} // namespace stv::spatial
