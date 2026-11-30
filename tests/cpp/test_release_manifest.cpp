#include "test_framework.hpp"
#include "stv/core/version.hpp"

#include <string_view>
#include <algorithm>

using namespace stv::core;

STV_TEST(ReleaseManifestTest, VersionConstantsMatch) {
    ASSERT_EQ(STV_VERSION_MAJOR, 1u);
    ASSERT_EQ(STV_VERSION_MINOR, 0u);
    ASSERT_EQ(STV_VERSION_PATCH, 0u);
    static_assert(STV_VERSION_MAJOR == 1, "Major version must be 1");
    static_assert(STV_VERSION_MINOR == 0, "Minor version must be 0");
    static_assert(STV_VERSION_PATCH == 0, "Patch version must be 0");
}

STV_TEST(ReleaseManifestTest, VersionStringAndCodename) {
    std::string_view ver = get_version_string();
    ASSERT_EQ(ver, "1.0.0");

    std::string_view codename = get_codename();
    ASSERT_EQ(codename, "Plan18-Master-Production-Release");
}

STV_TEST(ReleaseManifestTest, ABIVersionCompatibility) {
    // Exact match is compatible
    ASSERT_TRUE(is_abi_compatible(1, 0));

    // Breaking major versions are not compatible
    ASSERT_FALSE(is_abi_compatible(0, 9));
    ASSERT_FALSE(is_abi_compatible(2, 0));

    // Newer minor version requested than supported is not compatible
    ASSERT_FALSE(is_abi_compatible(1, 1));
}

STV_TEST(ReleaseManifestTest, BuildMetadataZeroHeap) {
    constexpr BuildInfo info = get_build_info();
    ASSERT_EQ(info.major, 1u);
    ASSERT_EQ(info.minor, 0u);
    ASSERT_EQ(info.patch, 0u);
    ASSERT_EQ(info.modules_count, 42u);
    ASSERT_EQ(info.capabilities_count, 36u);
    ASSERT_EQ(info.subsystems_count, 16u);
    ASSERT_TRUE(std::string_view(info.version) == "1.0.0");
    ASSERT_TRUE(std::string_view(info.codename) == "Plan18-Master-Production-Release");
}

STV_TEST(ReleaseManifestTest, SubsystemInventoryRegistered) {
    ASSERT_EQ(STV_SUBSYSTEMS.size(), 16u);

    auto has_subsystem = [](std::string_view name) {
        return std::find(STV_SUBSYSTEMS.begin(), STV_SUBSYSTEMS.end(), name) != STV_SUBSYSTEMS.end();
    };

    ASSERT_TRUE(has_subsystem("stv::core"));
    ASSERT_TRUE(has_subsystem("stv::imaging"));
    ASSERT_TRUE(has_subsystem("stv::hal"));
    ASSERT_TRUE(has_subsystem("stv::runtime"));
    ASSERT_TRUE(has_subsystem("stv::cv"));
    ASSERT_TRUE(has_subsystem("stv::nn"));
    ASSERT_TRUE(has_subsystem("stv::tracker"));
    ASSERT_TRUE(has_subsystem("stv::stream"));
    ASSERT_TRUE(has_subsystem("stv::vision::tasks"));
    ASSERT_TRUE(has_subsystem("stv::vision::contracts"));
    ASSERT_TRUE(has_subsystem("stv::vision::domain"));
    ASSERT_TRUE(has_subsystem("stv::vision::ocr"));
    ASSERT_TRUE(has_subsystem("stv::vision::anomaly"));
    ASSERT_TRUE(has_subsystem("stv::geometry3d"));
    ASSERT_TRUE(has_subsystem("stv::compiler"));
    ASSERT_TRUE(has_subsystem("stv::security"));
}

STV_TEST(ReleaseManifestTest, CapabilityAndModuleCounts) {
    ASSERT_EQ(STV_MODULES_COUNT, 42u);
    ASSERT_EQ(STV_CAPABILITIES_COUNT, 36u);
}

#include "stv/stv.hpp"

STV_TEST(ReleaseManifestTest, MasterUmbrellaHeaderIncluded) {
    ASSERT_EQ(std::string_view(stv::version()), "1.0.0");
    ASSERT_EQ(std::string_view(stv::codename()), "Plan18-Master-Production-Release");
    constexpr auto info = stv::build_info();
    ASSERT_EQ(info.modules_count, 42u);
    ASSERT_EQ(info.capabilities_count, 36u);
    ASSERT_EQ(info.subsystems_count, 16u);
}
