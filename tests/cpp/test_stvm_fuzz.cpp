// tests/cpp/test_stvm_fuzz.cpp
#include "test_framework.hpp"
#include "stv/runtime/stvm_format.hpp"
#include "stv/runtime/stvm_loader.hpp"
#include "stv/runtime/coordinate_restore.hpp"

#include <vector>
#include <fstream>
#include <cmath>

using namespace stv::runtime;

STV_TEST(STVMFuzz, TruncatedHeaderFailsSafely) {
    const std::string filename = "test_fuzz_truncated.stvm";
    // Write only 32 bytes (less than 128 bytes header)
    {
        std::ofstream ofs(filename, std::ios::binary);
        std::vector<uint8_t> dummy(32, 0x42);
        ofs.write(reinterpret_cast<const char*>(dummy.data()), dummy.size());
    }

    STVMModelLoader loader;
    bool ok = loader.load_from_file_mmap(filename);
    ASSERT_FALSE(ok);
    ASSERT_FALSE(loader.is_loaded());

    std::remove(filename.c_str());
}

STV_TEST(STVMFuzz, InvalidMagicNumberRejected) {
    const std::string filename = "test_fuzz_magic.stvm";
    {
        STVMHeader hdr;
        hdr.magic_number = 0xDEADBEEF; // Invalid
        std::ofstream ofs(filename, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }

    STVMModelLoader loader;
    bool ok = loader.load_from_file_mmap(filename);
    ASSERT_FALSE(ok);
    ASSERT_FALSE(loader.is_loaded());

    std::remove(filename.c_str());
}

STV_TEST(STVMFuzz, UnsupportedVersionRejected) {
    const std::string filename = "test_fuzz_version.stvm";
    {
        STVMHeader hdr;
        hdr.version_major = 99; // Unsupported future version
        std::ofstream ofs(filename, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }

    STVMModelLoader loader;
    bool ok = loader.load_from_file_mmap(filename);
    ASSERT_FALSE(ok);
    ASSERT_FALSE(loader.is_loaded());

    std::remove(filename.c_str());
}

STV_TEST(STVMFuzz, IntegerOverflowWeightsOffsetRejected) {
    const std::string filename = "test_fuzz_overflow.stvm";
    {
        STVMHeader hdr;
        hdr.weights_offset = 128;
        hdr.weights_size = 1024 * 1024; // 1 MB declared, but file is only 128 bytes!
        std::ofstream ofs(filename, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }

    STVMModelLoader loader;
    bool ok = loader.load_from_file_mmap(filename);
    ASSERT_FALSE(ok);
    ASSERT_FALSE(loader.is_loaded());

    std::remove(filename.c_str());
}

STV_TEST(STVMFuzz, CoordinateRestoreAccuracy) {
    // Original image: 1920x1080. Model input: 640x640 letterboxed.
    // scale = 640 / 1920 = 1/3 = 0.3333333. Scaled height = 1080 / 3 = 360.
    // pad_y = (640 - 360) / 2 = 140. pad_x = 0.
    RestoreTransform transform;
    transform.scale_x = 1.0f / 3.0f;
    transform.scale_y = 1.0f / 3.0f;
    transform.pad_x = 0.0f;
    transform.pad_y = 140.0f;
    transform.orig_width = 1920;
    transform.orig_height = 1080;

    // Model box: [100, 140, 200, 260]
    // Expected in orig: x1 = 100 * 3 = 300, y1 = (140 - 140) * 3 = 0
    // x2 = 200 * 3 = 600, y2 = (260 - 140) * 3 = 360
    std::array<float, 4> model_box = {100.0f, 140.0f, 200.0f, 260.0f};
    auto restored = restore_box_to_original(model_box, transform);

    ASSERT_NEAR(restored[0], 300.0f, 1e-4f);
    ASSERT_NEAR(restored[1], 0.0f, 1e-4f);
    ASSERT_NEAR(restored[2], 600.0f, 1e-4f);
    ASSERT_NEAR(restored[3], 360.0f, 1e-4f);

    // Test polygon restore
    std::vector<std::pair<float, float>> poly = {{100.0f, 140.0f}, {200.0f, 260.0f}};
    auto restored_poly = restore_polygon_to_original(poly, transform);
    ASSERT_EQ(restored_poly.size(), 2U);
    ASSERT_NEAR(restored_poly[0].first, 300.0f, 1e-4f);
    ASSERT_NEAR(restored_poly[0].second, 0.0f, 1e-4f);
    ASSERT_NEAR(restored_poly[1].first, 600.0f, 1e-4f);
    ASSERT_NEAR(restored_poly[1].second, 360.0f, 1e-4f);
}
