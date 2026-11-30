// tests/cpp/test_spatial_reliability_phase22.cpp
#include "test_framework.hpp"
#include "stv/spatial/reliability_security.hpp"
#include <fstream>
#include <filesystem>
#include <cstring>

using namespace stv::spatial;

STV_TEST(SpatialReliabilityPhase22, ArtifactHeaderAndChecksumValidation) {
    const std::string payload = "STV_SPATIAL_MAP_TEST_PAYLOAD_DATA_2026";
    const size_t payload_len = payload.size();

    auto sha = SpatialChecksumVerifierCpp::compute_sha256(
        reinterpret_cast<const uint8_t*>(payload.data()), payload_len
    );
    std::string hex_str = SpatialChecksumVerifierCpp::to_hex_string(sha.data(), 32);
    ASSERT_EQ(hex_str.size(), 64);

    // Build artifact buffer
    std::vector<uint8_t> buffer(sizeof(SpatialArtifactHeaderCpp) + payload_len);
    SpatialArtifactHeaderCpp* hdr = reinterpret_cast<SpatialArtifactHeaderCpp*>(buffer.data());
    hdr->magic = SpatialChecksumVerifierCpp::EXPECTED_MAGIC;
    hdr->version_major = 1;
    hdr->version_minor = 0;
    hdr->payload_size = payload_len;
    std::memcpy(hdr->sha256_digest, sha.data(), 32);

    std::memcpy(buffer.data() + sizeof(SpatialArtifactHeaderCpp), payload.data(), payload_len);

    ASSERT_TRUE(SpatialChecksumVerifierCpp::validate_header_and_payload(buffer.data(), buffer.size()));
}

STV_TEST(SpatialReliabilityPhase22, CorruptedChecksumRejection) {
    const std::string payload = "STV_SPATIAL_MAP_UNTOUCHED";
    const size_t payload_len = payload.size();

    auto sha = SpatialChecksumVerifierCpp::compute_sha256(
        reinterpret_cast<const uint8_t*>(payload.data()), payload_len
    );

    std::vector<uint8_t> buffer(sizeof(SpatialArtifactHeaderCpp) + payload_len);
    SpatialArtifactHeaderCpp* hdr = reinterpret_cast<SpatialArtifactHeaderCpp*>(buffer.data());
    hdr->magic = SpatialChecksumVerifierCpp::EXPECTED_MAGIC;
    hdr->payload_size = payload_len;
    std::memcpy(hdr->sha256_digest, sha.data(), 32);
    std::memcpy(buffer.data() + sizeof(SpatialArtifactHeaderCpp), payload.data(), payload_len);

    // Corrupt one bit in payload
    buffer[sizeof(SpatialArtifactHeaderCpp) + 2] ^= 0x01;

    // Must be strictly rejected!
    ASSERT_FALSE(SpatialChecksumVerifierCpp::validate_header_and_payload(buffer.data(), buffer.size()));
}

STV_TEST(SpatialReliabilityPhase22, AtomicFileWriterAndOrphanCleanup) {
    const std::string test_file = (std::filesystem::temp_directory_path() / "stv_test_atomic_file.bin").string();
    const std::string data = "ATOMIC_PERSISTENCE_VERIFICATION_CONTENT";

    // 1. Write atomic
    bool ok = AtomicFileWriterCpp::write_atomic(
        test_file,
        reinterpret_cast<const uint8_t*>(data.data()),
        data.size()
    );
    ASSERT_TRUE(ok);
    ASSERT_TRUE(std::filesystem::exists(test_file));
    ASSERT_FALSE(std::filesystem::exists(test_file + ".tmp"));

    // Verify content
    std::ifstream ifs(test_file, std::ios::binary);
    std::string read_back((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ASSERT_EQ(read_back, data);
    ifs.close();

    // 2. Orphan cleanup
    std::ofstream tmp_orphan(test_file + ".tmp");
    tmp_orphan << "orphan";
    tmp_orphan.close();
    ASSERT_TRUE(std::filesystem::exists(test_file + ".tmp"));

    ASSERT_TRUE(AtomicFileWriterCpp::cleanup_orphaned_tmp(test_file));
    ASSERT_FALSE(std::filesystem::exists(test_file + ".tmp"));

    std::remove(test_file.c_str());
}

STV_TEST(SpatialReliabilityPhase22, LogRedactorPiiMasking) {
    std::string raw_log = "User connected from 192.168.1.55 with phone +90 555 123 4567 using token=secret123456789";
    std::string redacted = SpatialLogRedactorCpp::redact_string(raw_log);

    ASSERT_TRUE(redacted.find("192.168.1.55") == std::string::npos);
    ASSERT_TRUE(redacted.find("[REDACTED_IP]") != std::string::npos);

    ASSERT_TRUE(redacted.find("555 123 4567") == std::string::npos);
    ASSERT_TRUE(redacted.find("[REDACTED_PHONE]") != std::string::npos);

    ASSERT_TRUE(redacted.find("secret123456789") == std::string::npos);
    ASSERT_TRUE(redacted.find("[REDACTED_TOKEN]") != std::string::npos);
}

STV_TEST(SpatialReliabilityPhase22, SoakStabilityFlatVsLeakingSlope) {
    // 1. Flat memory usage over 10 hours -> Stable
    SoakStabilityMonitorCpp monitor_stable(1024 * 1024); // 1 MB/hr allowed

    for (uint64_t hour = 1; hour <= 10; ++hour) {
        monitor_stable.record_sample(hour * 3600, 250 * 1024 * 1024); // Constant 250 MB
    }
    ASSERT_EQ(monitor_stable.sample_count(), 10);
    ASSERT_TRUE(monitor_stable.is_stable_no_leak());
    ASSERT_NEAR(monitor_stable.compute_growth_rate_bytes_per_hour(), 0.0, 1.0);

    // 2. Leaking memory usage: grows 10 MB per hour -> Leak detected
    SoakStabilityMonitorCpp monitor_leaking(1024 * 1024); // 1 MB/hr allowed
    for (uint64_t hour = 1; hour <= 10; ++hour) {
        monitor_leaking.record_sample(hour * 3600, (200 + hour * 10) * 1024 * 1024);
    }
    ASSERT_FALSE(monitor_leaking.is_stable_no_leak());
    ASSERT_TRUE(monitor_leaking.compute_growth_rate_bytes_per_hour() > 9.0 * 1024 * 1024);
}
