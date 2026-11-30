#pragma once

#include "stv/compiler/ir.hpp"
#include <string>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <array>
#include <vector>

namespace stv::compiler {

namespace detail {

// Standard SHA-256 implementation for deterministic graph hashing with zero external dependencies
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

    void update(const std::string& str) {
        update(reinterpret_cast<const uint8_t*>(str.data()), str.size());
    }

    std::string finalize() {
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

        std::ostringstream ss;
        for (uint32_t val : state_) {
            ss << std::hex << std::setfill('0') << std::setw(8) << val;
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

    void transform(const uint8_t* chunk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(chunk[i * 4]) << 24) |
                   (static_cast<uint32_t>(chunk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(chunk[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(chunk[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            w[i] = gam1(w[i - 2]) + w[i - 7] + gam0(w[i - 15]) + w[i - 16];
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

        static constexpr uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
        };

        for (int i = 0; i < 64; ++i) {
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

        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_;
    uint64_t count_{0};
    std::array<uint8_t, 64> buffer_;
};

} // namespace detail

/**
 * @brief Computes a deterministic SHA-256 topological fingerprint over GraphIR.
 * Serializes nodes in topological order along with input/output connections and op attributes.
 */
inline std::string compute_graph_hash(const GraphIR& graph) {
    auto sorted_nodes = graph.topological_sort();
    std::ostringstream ss;

    // Graph inputs and outputs
    ss << "INPUTS:";
    for (const auto& in : graph.graph_inputs) {
        ss << in << ",";
    }
    ss << "|OUTPUTS:";
    for (const auto& out : graph.graph_outputs) {
        ss << out << ",";
    }
    ss << "|NODES:";

    for (const auto& n : sorted_nodes) {
        if (!n) continue;
        ss << "[id:" << n->id << ";op:" << n->op_type << ";in:";
        for (const auto& in_name : n->inputs) {
            ss << in_name << ",";
        }
        ss << ";out:";
        for (const auto& out_name : n->outputs) {
            ss << out_name << ",";
        }
        ss << ";const:" << (n->is_constant ? "1" : "0");
        if (n->is_constant) {
            ss << ";c_len:" << n->constant_data.size();
        }
        ss << "]";
    }

    detail::SHA256 sha;
    sha.update(ss.str());
    return sha.finalize();
}

} // namespace stv::compiler
