#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "stv/core/status.hpp"

namespace stv::security {

namespace detail {

// Standard SHA-256 implementation
class SHA256 {
public:
    SHA256() { reset(); }

    void reset() {
        state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        count_ = 0;
        buffer_.fill(0);
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buffer_[count_ % 64] = data[i];
            count_++;
            if (count_ % 64 == 0) {
                transform(buffer_.data());
            }
        }
    }

    void update(std::string_view str) {
        update(reinterpret_cast<const uint8_t*>(str.data()), str.size());
    }

    std::array<uint8_t, 32> finalize_bytes() {
        uint64_t total_bits = count_ * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        while (count_ % 64 != 56) {
            uint8_t zero = 0;
            update(&zero, 1);
        }
        for (int i = 7; i >= 0; --i) {
            uint8_t b = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFF);
            update(&b, 1);
        }

        std::array<uint8_t, 32> out;
        for (size_t i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFF);
            out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFF);
            out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFF);
            out[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFF);
        }
        return out;
    }

    std::string finalize_hex() {
        auto bytes = finalize_bytes();
        std::ostringstream ss;
        for (uint8_t b : bytes) {
            ss << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(b);
        }
        return ss.str();
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    static uint32_t ch(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (~x & z); }
    static uint32_t maj(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }
    static uint32_t sig0(uint32_t x) { return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22); }
    static uint32_t sig1(uint32_t x) { return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25); }
    static uint32_t gam0(uint32_t x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); }
    static uint32_t gam1(uint32_t x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }

    void transform(const uint8_t* block) {
        std::array<uint32_t, 64> w;
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (size_t i = 16; i < 64; ++i) {
            w[i] = gam1(w[i - 2]) + w[i - 7] + gam0(w[i - 15]) + w[i - 16];
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        static constexpr uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
            0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
            0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
            0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
            0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
        };


        for (size_t i = 0; i < 64; ++i) {
            uint32_t t1 = h + sig1(e) + ch(e, f, g) + K[i] + w[i];
            uint32_t t2 = sig0(a) + maj(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_;
    uint64_t count_;
    std::array<uint8_t, 64> buffer_;
};

} // namespace detail

/**
 * @brief Computes SHA-256 hex digest of a byte sequence.
 */
inline std::string compute_sha256(const uint8_t* data, size_t len) {
    detail::SHA256 sha;
    sha.update(data, len);
    return sha.finalize_hex();
}

inline std::string compute_sha256(std::string_view str) {
    detail::SHA256 sha;
    sha.update(str);
    return sha.finalize_hex();
}

/**
 * @brief Computes HMAC-SHA256 authentication code over a message using a secret key (RFC 2104).
 */
inline std::string compute_hmac_sha256(std::string_view key, std::string_view message) {
    std::array<uint8_t, 64> k_pad{};

    if (key.size() > 64) {
        detail::SHA256 k_sha;
        k_sha.update(key);
        auto k_bytes = k_sha.finalize_bytes();
        std::copy(k_bytes.begin(), k_bytes.end(), k_pad.begin());
    } else {
        std::copy(key.begin(), key.end(), k_pad.begin());
    }

    std::array<uint8_t, 64> ipad;
    std::array<uint8_t, 64> opad;
    for (size_t i = 0; i < 64; ++i) {
        ipad[i] = k_pad[i] ^ 0x36;
        opad[i] = k_pad[i] ^ 0x5c;
    }

    // Inner hash: H(ipad || message)
    detail::SHA256 inner_sha;
    inner_sha.update(ipad.data(), 64);
    inner_sha.update(message);
    auto inner_bytes = inner_sha.finalize_bytes();

    // Outer hash: H(opad || inner_hash)
    detail::SHA256 outer_sha;
    outer_sha.update(opad.data(), 64);
    outer_sha.update(inner_bytes.data(), 32);
    return outer_sha.finalize_hex();
}

/**
 * @brief Constant-time string comparison to defend against timing side-channel attacks.
 */
inline bool constant_time_compare(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

/**
 * @brief Zero-heap signed model manifest record.
 */
struct SignedModelRecord {
    std::string model_id;
    std::string version;
    std::string model_hash_sha256;
    std::string dataset_lineage_hash;
    std::string config_hash;
    std::string signature;
};

/**
 * @brief Validates model integrity and cryptographic signature.
 */
class ModelSignatureVerifier {
public:
    static core::STVStatus verify_artifact(
        const uint8_t* model_bytes,
        size_t model_len,
        const SignedModelRecord& record,
        std::string_view secret_key
    ) {
        if (model_bytes == nullptr && model_len > 0) {
            return core::STVStatus::InvalidArgument("Model buffer is null");
        }

        // 1. Verify model weights SHA-256
        std::string actual_hash = compute_sha256(model_bytes, model_len);
        if (!constant_time_compare(actual_hash, record.model_hash_sha256)) {
            return core::STVStatus(core::StatusCode::kInvalidArgument,
                "Model integrity verification failed: weights hash mismatch");
        }

        // 2. Canonical payload string for signature verification
        std::string payload = record.model_id + ":" +
                              record.version + ":" +
                              record.model_hash_sha256 + ":" +
                              record.dataset_lineage_hash + ":" +
                              record.config_hash;

        // 3. Verify HMAC-SHA256 signature
        std::string expected_sig = compute_hmac_sha256(secret_key, payload);
        if (!constant_time_compare(record.signature, expected_sig)) {
            return core::STVStatus(core::StatusCode::kInvalidArgument,
                "Cryptographic signature verification failed: invalid HMAC");
        }

        return core::STVStatus::Ok();
    }
};

} // namespace stv::security
