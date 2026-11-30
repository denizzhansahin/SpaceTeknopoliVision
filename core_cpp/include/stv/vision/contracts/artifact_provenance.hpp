#pragma once

#include <cstdint>
#include <cstring>

namespace stv::contracts {

/**
 * @brief Cryptographic Artifact Provenance Contract (Plan 18 Section 3.3).
 *
 * Implements immutable content-addressable SHA-256 fingerprinting for:
 * 1. Dataset Manifest (exact samples, labels, splits)
 * 2. Source Code Revision (engine build / commit hash)
 * 3. Configuration & Hyperparameters
 * 4. Model Weights
 *
 * Zero-heap, POD-compliant, directly compatible with STVM binary headers.
 */
struct ArtifactProvenance {
    char dataset_manifest_sha256[65];
    char source_revision[65];
    char config_sha256[65];
    char weights_sha256[65];

    static inline bool is_hex64(const char* str) noexcept {
        if (!str) return false;
        size_t len = 0;
        while (str[len] != '\0') {
            char c = str[len];
            bool is_hex = (c >= '0' && c <= '9') ||
                          (c >= 'a' && c <= 'f') ||
                          (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
            ++len;
            if (len > 64) return false;
        }
        return len == 64;
    }

    inline bool is_valid() const noexcept {
        return is_hex64(dataset_manifest_sha256) &&
               source_revision[0] != '\0' &&
               is_hex64(config_sha256) &&
               is_hex64(weights_sha256);
    }

    inline bool matches(const char* expected_manifest, const char* expected_weights) const noexcept {
        if (!expected_manifest || !expected_weights) return false;
        return (std::strncmp(dataset_manifest_sha256, expected_manifest, 64) == 0) &&
               (std::strncmp(weights_sha256, expected_weights, 64) == 0);
    }

    inline void set_dataset_manifest(const char* sha) noexcept {
        if (sha) {
            std::strncpy(dataset_manifest_sha256, sha, 64);
            dataset_manifest_sha256[64] = '\0';
        } else {
            dataset_manifest_sha256[0] = '\0';
        }
    }

    inline void set_source_revision(const char* rev) noexcept {
        if (rev) {
            std::strncpy(source_revision, rev, 64);
            source_revision[64] = '\0';
        } else {
            source_revision[0] = '\0';
        }
    }

    inline void set_config(const char* sha) noexcept {
        if (sha) {
            std::strncpy(config_sha256, sha, 64);
            config_sha256[64] = '\0';
        } else {
            config_sha256[0] = '\0';
        }
    }

    inline void set_weights(const char* sha) noexcept {
        if (sha) {
            std::strncpy(weights_sha256, sha, 64);
            weights_sha256[64] = '\0';
        } else {
            weights_sha256[0] = '\0';
        }
    }
};

} // namespace stv::contracts

namespace stv::vision::contracts {
using ArtifactProvenance = ::stv::contracts::ArtifactProvenance;
} // namespace stv::vision::contracts
