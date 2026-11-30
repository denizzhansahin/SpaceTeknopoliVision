// core_cpp/src/runtime/stvm_crypto.cpp
#include "stv/runtime/stvm_crypto.hpp"
#include <cstring>
#include <algorithm>

namespace stv::runtime {

namespace {

// Standard AES S-Box
static const uint8_t SBOX[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5e, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
};

static const uint8_t RCON[15] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d
};

static inline uint8_t xtime(uint8_t x) noexcept {
    return static_cast<uint8_t>((x << 1) ^ (((x >> 7) & 1) * 0x1b));
}

// AES-256 Key Expansion (32 bytes -> 240 bytes: 15 round keys of 16 bytes)
static void aes256_key_expansion(const uint8_t* key, uint8_t* round_keys) {
    std::memcpy(round_keys, key, 32);

    int bytes_generated = 32;
    int rcon_iter = 1;
    uint8_t temp[4];

    while (bytes_generated < 240) {
        for (int i = 0; i < 4; ++i) {
            temp[i] = round_keys[bytes_generated - 4 + i];
        }

        if (bytes_generated % 32 == 0) {
            // RotWord + SubWord + Rcon
            uint8_t t = temp[0];
            temp[0] = SBOX[temp[1]] ^ RCON[rcon_iter++];
            temp[1] = SBOX[temp[2]];
            temp[2] = SBOX[temp[3]];
            temp[3] = SBOX[t];
        } else if (bytes_generated % 32 == 16) {
            // SubWord
            temp[0] = SBOX[temp[0]];
            temp[1] = SBOX[temp[1]];
            temp[2] = SBOX[temp[2]];
            temp[3] = SBOX[temp[3]];
        }

        for (int i = 0; i < 4; ++i) {
            round_keys[bytes_generated] = round_keys[bytes_generated - 32] ^ temp[i];
            bytes_generated++;
        }
    }
}

// Single block (16 bytes) AES-256 encryption
static void aes256_encrypt_block(const uint8_t* in, uint8_t* out, const uint8_t* round_keys) {
    uint8_t state[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            state[r][c] = in[r + 4 * c] ^ round_keys[r + 4 * c];
        }
    }

    for (int round = 1; round <= 14; ++round) {
        // SubBytes
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                state[r][c] = SBOX[state[r][c]];
            }
        }

        // ShiftRows
        uint8_t t;
        // row 1: shift left 1
        t = state[1][0];
        state[1][0] = state[1][1]; state[1][1] = state[1][2]; state[1][2] = state[1][3]; state[1][3] = t;
        // row 2: shift left 2
        t = state[2][0]; state[2][0] = state[2][2]; state[2][2] = t;
        t = state[2][1]; state[2][1] = state[2][3]; state[2][3] = t;
        // row 3: shift left 3
        t = state[3][3];
        state[3][3] = state[3][2]; state[3][2] = state[3][1]; state[3][1] = state[3][0]; state[3][0] = t;

        // MixColumns (rounds 1..13)
        if (round < 14) {
            for (int c = 0; c < 4; ++c) {
                uint8_t a = state[0][c], b = state[1][c], c_val = state[2][c], d = state[3][c];
                state[0][c] = xtime(a ^ b) ^ b ^ c_val ^ d;
                state[1][c] = xtime(b ^ c_val) ^ c_val ^ d ^ a;
                state[2][c] = xtime(c_val ^ d) ^ d ^ a ^ b;
                state[3][c] = xtime(d ^ a) ^ a ^ b ^ c_val;
            }
        }

        // AddRoundKey
        const uint8_t* rk = round_keys + round * 16;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                state[r][c] ^= rk[r + 4 * c];
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[r + 4 * c] = state[r][c];
        }
    }
}

// GF(2^128) multiplication for GHASH (Galois Field polynomial: x^128 + x^7 + x^2 + x + 1)
static void gf128_multiply(const uint8_t* X, const uint8_t* Y, uint8_t* Z) {
    uint8_t V[16];
    std::memcpy(V, Y, 16);
    std::memset(Z, 0, 16);

    for (int i = 0; i < 128; ++i) {
        if ((X[i / 8] >> (7 - (i % 8))) & 1) {
            for (int j = 0; j < 16; ++j) {
                Z[j] ^= V[j];
            }
        }

        bool carry = (V[15] & 1) != 0;
        for (int j = 15; j > 0; --j) {
            V[j] = static_cast<uint8_t>((V[j] >> 1) | ((V[j - 1] & 1) << 7));
        }
        V[0] = static_cast<uint8_t>(V[0] >> 1);
        if (carry) {
            V[0] ^= 0xe1; // Reduction polynomial
        }
    }
}

static void ghash_process(
    const uint8_t* H,
    const uint8_t* data,
    size_t len,
    uint8_t* tag
) {
    size_t offset = 0;
    while (offset < len) {
        uint8_t block[16] = {0};
        size_t chunk = std::min<size_t>(16, len - offset);
        std::memcpy(block, data + offset, chunk);

        for (int i = 0; i < 16; ++i) {
            tag[i] ^= block[i];
        }

        uint8_t res[16];
        gf128_multiply(tag, H, res);
        std::memcpy(tag, res, 16);

        offset += 16;
    }
}

// Increments 32-bit counter part of 16-byte GCM block (Big-Endian)
static void increment_counter(uint8_t* counter_block) {
    for (int i = 15; i >= 12; --i) {
        if (++counter_block[i] != 0) break;
    }
}

} // anonymous namespace

bool STVMCrypto::constant_time_compare(
    const uint8_t* a,
    const uint8_t* b,
    size_t len
) noexcept {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; ++i) {
        diff |= (a[i] ^ b[i]);
    }
    return diff == 0;
}

core::Status STVMCrypto::encrypt_gcm(
    const uint8_t* plaintext,
    size_t plaintext_len,
    const std::array<uint8_t, KEY_SIZE>& key,
    const std::array<uint8_t, IV_SIZE>& iv,
    std::vector<uint8_t>& ciphertext,
    std::array<uint8_t, TAG_SIZE>& tag,
    const uint8_t* aad,
    size_t aad_len
) {
    uint8_t round_keys[240];
    aes256_key_expansion(key.data(), round_keys);

    // 1. Calculate Hash Subkey H = AES_K(0^128)
    uint8_t zero_block[16] = {0};
    uint8_t H[16];
    aes256_encrypt_block(zero_block, H, round_keys);

    // 2. Prepare J0 = IV || 0^31 || 1
    uint8_t J0[16] = {0};
    std::memcpy(J0, iv.data(), IV_SIZE);
    J0[15] = 1;

    // 3. Encrypt Plaintext via CTR Mode starting with J1 = inc(J0)
    ciphertext.resize(plaintext_len);
    uint8_t counter[16];
    std::memcpy(counter, J0, 16);
    increment_counter(counter);

    size_t offset = 0;
    while (offset < plaintext_len) {
        uint8_t keystream[16];
        aes256_encrypt_block(counter, keystream, round_keys);
        increment_counter(counter);

        size_t chunk = std::min<size_t>(16, plaintext_len - offset);
        for (size_t i = 0; i < chunk; ++i) {
            ciphertext[offset + i] = plaintext[offset + i] ^ keystream[i];
        }
        offset += chunk;
    }

    // 4. Compute GHASH over AAD || Ciphertext || Lengths
    uint8_t S[16] = {0};
    if (aad && aad_len > 0) {
        ghash_process(H, aad, aad_len, S);
    }
    ghash_process(H, ciphertext.data(), plaintext_len, S);

    // Length block: 64-bit len(AAD) in bits || 64-bit len(C) in bits
    uint8_t len_block[16] = {0};
    uint64_t aad_bits = static_cast<uint64_t>(aad_len) * 8;
    uint64_t c_bits   = static_cast<uint64_t>(plaintext_len) * 8;

    for (int i = 0; i < 8; ++i) {
        len_block[7 - i]  = static_cast<uint8_t>((aad_bits >> (i * 8)) & 0xFF);
        len_block[15 - i] = static_cast<uint8_t>((c_bits   >> (i * 8)) & 0xFF);
    }

    for (int i = 0; i < 16; ++i) {
        S[i] ^= len_block[i];
    }
    uint8_t final_ghash[16];
    gf128_multiply(S, H, final_ghash);

    // 5. Compute Tag = GHASH ^ AES_K(J0)
    uint8_t enc_J0[16];
    aes256_encrypt_block(J0, enc_J0, round_keys);
    for (size_t i = 0; i < TAG_SIZE; ++i) {
        tag[i] = final_ghash[i] ^ enc_J0[i];
    }

    return core::Status::OK();
}

core::Status STVMCrypto::decrypt_gcm(
    const uint8_t* ciphertext,
    size_t ciphertext_len,
    const std::array<uint8_t, KEY_SIZE>& key,
    const std::array<uint8_t, IV_SIZE>& iv,
    const std::array<uint8_t, TAG_SIZE>& tag,
    std::vector<uint8_t>& plaintext,
    const uint8_t* aad,
    size_t aad_len
) {
    uint8_t round_keys[240];
    aes256_key_expansion(key.data(), round_keys);

    // 1. Calculate Hash Subkey H = AES_K(0^128)
    uint8_t zero_block[16] = {0};
    uint8_t H[16];
    aes256_encrypt_block(zero_block, H, round_keys);

    // 2. Prepare J0 = IV || 0^31 || 1
    uint8_t J0[16] = {0};
    std::memcpy(J0, iv.data(), IV_SIZE);
    J0[15] = 1;

    // 3. Compute expected GHASH over AAD || Ciphertext || Lengths
    uint8_t S[16] = {0};
    if (aad && aad_len > 0) {
        ghash_process(H, aad, aad_len, S);
    }
    ghash_process(H, ciphertext, ciphertext_len, S);

    uint8_t len_block[16] = {0};
    uint64_t aad_bits = static_cast<uint64_t>(aad_len) * 8;
    uint64_t c_bits   = static_cast<uint64_t>(ciphertext_len) * 8;

    for (int i = 0; i < 8; ++i) {
        len_block[7 - i]  = static_cast<uint8_t>((aad_bits >> (i * 8)) & 0xFF);
        len_block[15 - i] = static_cast<uint8_t>((c_bits   >> (i * 8)) & 0xFF);
    }

    for (int i = 0; i < 16; ++i) {
        S[i] ^= len_block[i];
    }
    uint8_t final_ghash[16];
    gf128_multiply(S, H, final_ghash);

    // 4. Expected Tag = GHASH ^ AES_K(J0)
    uint8_t enc_J0[16];
    aes256_encrypt_block(J0, enc_J0, round_keys);
    uint8_t expected_tag[16];
    for (size_t i = 0; i < TAG_SIZE; ++i) {
        expected_tag[i] = final_ghash[i] ^ enc_J0[i];
    }

    // 5. Constant-time authentication verification
    if (!constant_time_compare(tag.data(), expected_tag, TAG_SIZE)) {
        plaintext.clear();
        return core::Status::RuntimeError("AES-256-GCM Authentication Failure: Tag mismatch or corrupted weights!");
    }

    // 6. Decrypt ciphertext via CTR Mode starting with J1 = inc(J0)
    plaintext.resize(ciphertext_len);
    uint8_t counter[16];
    std::memcpy(counter, J0, 16);
    increment_counter(counter);

    size_t offset = 0;
    while (offset < ciphertext_len) {
        uint8_t keystream[16];
        aes256_encrypt_block(counter, keystream, round_keys);
        increment_counter(counter);

        size_t chunk = std::min<size_t>(16, ciphertext_len - offset);
        for (size_t i = 0; i < chunk; ++i) {
            plaintext[offset + i] = ciphertext[offset + i] ^ keystream[i];
        }
        offset += chunk;
    }

    return core::Status::OK();
}

} // namespace stv::runtime
