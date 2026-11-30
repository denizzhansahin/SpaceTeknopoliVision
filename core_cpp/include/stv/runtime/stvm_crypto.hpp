// core_cpp/include/stv/runtime/stvm_crypto.hpp
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include "stv/core/status.hpp"

namespace stv::runtime {

/**
 * @brief Standalone C++20 AES-256-GCM Cryptographic Engine.
 * Implements NIST SP 800-38D (Galois/Counter Mode) with zero external library dependencies.
 * Protects proprietary neural model weights in .stvm binary files with authenticated encryption.
 * 
 * Key size: 256 bits (32 bytes)
 * IV size: 96 bits (12 bytes)
 * Tag size: 128 bits (16 bytes)
 */
class STVMCrypto {
public:
    static constexpr size_t KEY_SIZE = 32;
    static constexpr size_t IV_SIZE = 12;
    static constexpr size_t TAG_SIZE = 16;

    // Encrypts plaintext buffer using AES-256-GCM
    static core::Status encrypt_gcm(
        const uint8_t* plaintext,
        size_t plaintext_len,
        const std::array<uint8_t, KEY_SIZE>& key,
        const std::array<uint8_t, IV_SIZE>& iv,
        std::vector<uint8_t>& ciphertext,
        std::array<uint8_t, TAG_SIZE>& tag,
        const uint8_t* aad = nullptr,
        size_t aad_len = 0
    );

    // Decrypts ciphertext buffer and verifies 128-bit authentication tag
    static core::Status decrypt_gcm(
        const uint8_t* ciphertext,
        size_t ciphertext_len,
        const std::array<uint8_t, KEY_SIZE>& key,
        const std::array<uint8_t, IV_SIZE>& iv,
        const std::array<uint8_t, TAG_SIZE>& tag,
        std::vector<uint8_t>& plaintext,
        const uint8_t* aad = nullptr,
        size_t aad_len = 0
    );

    // Constant-time tag comparison to prevent timing side-channel attacks
    static bool constant_time_compare(
        const uint8_t* a,
        const uint8_t* b,
        size_t len
    ) noexcept;
};

} // namespace stv::runtime
