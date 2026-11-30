#include "test_framework.hpp"
#include "stv/security/model_signature.hpp"
#include "stv/telemetry/telemetry_sink.hpp"
#include "stv/security/parser_fuzzer.hpp"

#include <vector>
#include <string>

using namespace stv;
using namespace stv::security;
using namespace stv::telemetry;

STV_TEST(ObservabilityAndSecurity, test_model_signature_hmac_sha256) {
    std::string key = "super_secret_signing_key_42";
    std::string message = "stv_net_detection_v2:1.0.0:hash123:lineage456";

    std::string hmac1 = compute_hmac_sha256(key, message);
    std::string hmac2 = compute_hmac_sha256(key, message);

    ASSERT_EQ(hmac1.size(), 64);
    ASSERT_TRUE(constant_time_compare(hmac1, hmac2));
    ASSERT_FALSE(constant_time_compare(hmac1, "corrupted_signature_value_1234567890"));
}

STV_TEST(ObservabilityAndSecurity, test_model_signature_clean_verification) {
    std::string key = "mission_control_key_2026";
    std::vector<uint8_t> model_bytes = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};

    SignedModelRecord rec;
    rec.model_id = "stv_net_drone_v1";
    rec.version = "1.0.0";
    rec.model_hash_sha256 = compute_sha256(model_bytes.data(), model_bytes.size());
    rec.dataset_lineage_hash = "lineage_sha256_mock_abc123";
    rec.config_hash = "config_sha256_mock_def456";

    std::string payload = rec.model_id + ":" + rec.version + ":" +
                          rec.model_hash_sha256 + ":" + rec.dataset_lineage_hash + ":" +
                          rec.config_hash;
    rec.signature = compute_hmac_sha256(key, payload);

    auto status = ModelSignatureVerifier::verify_artifact(model_bytes.data(), model_bytes.size(), rec, key);
    ASSERT_TRUE(status.ok());
}

STV_TEST(ObservabilityAndSecurity, test_model_signature_weights_tamper_rejection) {
    std::string key = "mission_control_key_2026";
    std::vector<uint8_t> model_bytes = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};

    SignedModelRecord rec;
    rec.model_id = "stv_net_drone_v1";
    rec.version = "1.0.0";
    rec.model_hash_sha256 = compute_sha256(model_bytes.data(), model_bytes.size());
    rec.dataset_lineage_hash = "lineage_sha256_mock_abc123";
    rec.config_hash = "config_sha256_mock_def456";

    std::string payload = rec.model_id + ":" + rec.version + ":" +
                          rec.model_hash_sha256 + ":" + rec.dataset_lineage_hash + ":" +
                          rec.config_hash;
    rec.signature = compute_hmac_sha256(key, payload);

    // Tamper with single byte of model weights
    model_bytes[3] ^= 0xFF;

    auto status = ModelSignatureVerifier::verify_artifact(model_bytes.data(), model_bytes.size(), rec, key);
    ASSERT_FALSE(status.ok());
    ASSERT_TRUE(status.code() == core::StatusCode::kInvalidArgument);
}

STV_TEST(ObservabilityAndSecurity, test_model_signature_signature_tamper_rejection) {
    std::string key = "mission_control_key_2026";
    std::vector<uint8_t> model_bytes = {0x01, 0x02, 0x03, 0x04};

    SignedModelRecord rec;
    rec.model_id = "stv_net_drone_v1";
    rec.version = "1.0.0";
    rec.model_hash_sha256 = compute_sha256(model_bytes.data(), model_bytes.size());
    rec.dataset_lineage_hash = "lineage_sha256";
    rec.config_hash = "config_sha256";

    std::string payload = rec.model_id + ":" + rec.version + ":" +
                          rec.model_hash_sha256 + ":" + rec.dataset_lineage_hash + ":" +
                          rec.config_hash;
    rec.signature = compute_hmac_sha256(key, payload);

    // Tamper with signature
    rec.signature[0] = (rec.signature[0] == 'a') ? 'b' : 'a';

    auto status = ModelSignatureVerifier::verify_artifact(model_bytes.data(), model_bytes.size(), rec, key);
    ASSERT_FALSE(status.ok());
    ASSERT_TRUE(status.code() == core::StatusCode::kInvalidArgument);
}

STV_TEST(ObservabilityAndSecurity, test_bounded_telemetry_sink_record_and_wrap) {
    BoundedTelemetrySink<8> sink;
    ASSERT_EQ(sink.size(), 0);

    for (uint32_t i = 1; i <= 20; ++i) {
        NodeTelemetry event;
        event.node_id = i;
        event.execute_ns = i * 1000;
        event.status = (i % 5 == 0) ? 1 : 0;
        sink.record(event);
    }

    ASSERT_EQ(sink.size(), 8);
    ASSERT_EQ(sink.total_recorded(), 20);
}

STV_TEST(ObservabilityAndSecurity, test_bounded_telemetry_sink_percentiles) {
    BoundedTelemetrySink<100> sink;

    for (uint64_t i = 1; i <= 100; ++i) {
        NodeTelemetry event;
        event.execute_ns = i * 1000; // 1us to 100us
        event.status = (i > 95) ? 1 : 0; // 5 errors
        sink.record(event);
    }

    uint64_t p50 = 0, p95 = 0, p99 = 0;
    sink.compute_latency_percentiles(p50, p95, p99);

    ASSERT_TRUE(p50 >= 49000 && p50 <= 52000);
    ASSERT_TRUE(p95 >= 94000 && p95 <= 96000);
    ASSERT_TRUE(p99 >= 98000 && p99 <= 100000);
    ASSERT_EQ(sink.error_count(), 5);
}

STV_TEST(ObservabilityAndSecurity, test_parser_fuzzer_valid_header) {
    std::vector<uint8_t> buf(sizeof(STVBinaryPacketHeader) + 64, 0);
    STVBinaryPacketHeader* hdr = reinterpret_cast<STVBinaryPacketHeader*>(buf.data());
    hdr->magic = ParserFuzzer::EXPECTED_MAGIC;
    hdr->version_major = 1;
    hdr->version_minor = 0;
    hdr->payload_size = 64;

    auto st = ParserFuzzer::validate_packet_header(buf.data(), buf.size());
    ASSERT_TRUE(st.ok());
}

STV_TEST(ObservabilityAndSecurity, test_parser_fuzzer_fuzz_mutations) {
    std::vector<uint8_t> base(sizeof(STVBinaryPacketHeader) + 64, 0);
    STVBinaryPacketHeader* hdr = reinterpret_cast<STVBinaryPacketHeader*>(base.data());
    hdr->magic = ParserFuzzer::EXPECTED_MAGIC;
    hdr->version_major = 1;
    hdr->version_minor = 0;
    hdr->payload_size = 64;

    // 1. Truncated
    auto trunc = ParserFuzzer::mutate(base, MutationType::TRUNCATION);
    auto st1 = ParserFuzzer::validate_packet_header(trunc.data(), trunc.size());
    ASSERT_FALSE(st1.ok());

    // 2. Corrupted magic
    auto bad_magic = ParserFuzzer::mutate(base, MutationType::CORRUPTED_MAGIC);
    auto st2 = ParserFuzzer::validate_packet_header(bad_magic.data(), bad_magic.size());
    ASSERT_FALSE(st2.ok());

    // 3. Unsupported version
    auto bad_ver = ParserFuzzer::mutate(base, MutationType::UNSUPPORTED_VERSION);
    auto st3 = ParserFuzzer::validate_packet_header(bad_ver.data(), bad_ver.size());
    ASSERT_FALSE(st3.ok());

    // 4. Oversized length
    auto huge_len = ParserFuzzer::mutate(base, MutationType::OVERSIZED_LENGTH);
    auto st4 = ParserFuzzer::validate_packet_header(huge_len.data(), huge_len.size());
    ASSERT_FALSE(st4.ok());
}
