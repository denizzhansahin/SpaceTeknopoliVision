#ifndef STV_CORE_VERSION_HPP
#define STV_CORE_VERSION_HPP

#include <cstdint>
#include <cstddef>
#include <string_view>
#include <array>

namespace stv::core {

// Semantic versioning constants for SpaceTeknopoliVision Plan 18 Production Release
inline constexpr uint32_t STV_VERSION_MAJOR = 1;
inline constexpr uint32_t STV_VERSION_MINOR = 0;
inline constexpr uint32_t STV_VERSION_PATCH = 0;

inline constexpr const char* STV_VERSION_STRING = "1.0.0";
inline constexpr const char* STV_PLAN18_CODENAME = "Plan18-Master-Production-Release";

inline constexpr size_t STV_MODULES_COUNT = 42;
inline constexpr size_t STV_CAPABILITIES_COUNT = 36;
inline constexpr size_t STV_SUBSYSTEMS_COUNT = 16;

inline constexpr std::array<std::string_view, STV_SUBSYSTEMS_COUNT> STV_SUBSYSTEMS = {
    "stv::core",
    "stv::imaging",
    "stv::hal",
    "stv::runtime",
    "stv::cv",
    "stv::nn",
    "stv::tracker",
    "stv::stream",
    "stv::vision::tasks",
    "stv::vision::contracts",
    "stv::vision::domain",
    "stv::vision::ocr",
    "stv::vision::anomaly",
    "stv::geometry3d",
    "stv::compiler",
    "stv::security"
};

struct BuildInfo {
    const char* version;
    const char* codename;
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
    size_t modules_count;
    size_t capabilities_count;
    size_t subsystems_count;
};

// Check if a client requiring (req_major, req_minor) is ABI compatible with this build
[[nodiscard]] inline constexpr bool is_abi_compatible(uint32_t req_major, uint32_t req_minor) noexcept {
    if (req_major != STV_VERSION_MAJOR) {
        return false;
    }
    return req_minor <= STV_VERSION_MINOR;
}

[[nodiscard]] inline constexpr std::string_view get_version_string() noexcept {
    return STV_VERSION_STRING;
}

[[nodiscard]] inline constexpr std::string_view get_codename() noexcept {
    return STV_PLAN18_CODENAME;
}

[[nodiscard]] inline constexpr BuildInfo get_build_info() noexcept {
    return BuildInfo{
        .version = STV_VERSION_STRING,
        .codename = STV_PLAN18_CODENAME,
        .major = STV_VERSION_MAJOR,
        .minor = STV_VERSION_MINOR,
        .patch = STV_VERSION_PATCH,
        .modules_count = STV_MODULES_COUNT,
        .capabilities_count = STV_CAPABILITIES_COUNT,
        .subsystems_count = STV_SUBSYSTEMS_COUNT
    };
}

} // namespace stv::core

#endif // STV_CORE_VERSION_HPP
