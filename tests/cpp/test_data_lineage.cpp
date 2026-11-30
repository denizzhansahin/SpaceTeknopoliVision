#include "test_framework.hpp"
#include "stv/vision/contracts/artifact_provenance.hpp"

#include <cstring>

using namespace stv::contracts;

STV_TEST(DataLineageTest, ArtifactProvenanceValidation) {
    ArtifactProvenance prov{};
    ASSERT_FALSE(prov.is_valid());

    const char* valid_manifest = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
    const char* valid_config   = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff";
    const char* valid_weights  = "9999888877776666555544443333222211110000ffffeeeeddddccccbbbbaaaa";
    const char* valid_rev      = "release-v1.0.0-sha.c0f1cd4b";

    prov.set_dataset_manifest(valid_manifest);
    prov.set_source_revision(valid_rev);
    prov.set_config(valid_config);
    prov.set_weights(valid_weights);

    ASSERT_TRUE(prov.is_valid());
    ASSERT_TRUE(prov.matches(valid_manifest, valid_weights));

    // Reject mismatched manifest
    const char* wrong_manifest = "0000000000000000000000000000000000000000000000000000000000000000";
    ASSERT_FALSE(prov.matches(wrong_manifest, valid_weights));

    // Reject mismatched weights
    ASSERT_FALSE(prov.matches(valid_manifest, wrong_manifest));
}

STV_TEST(DataLineageTest, TamperAndInvalidHexRejection) {
    ArtifactProvenance prov{};
    const char* valid_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
    prov.set_dataset_manifest(valid_hex);
    prov.set_source_revision("v1.0.0");
    prov.set_config(valid_hex);
    prov.set_weights(valid_hex);
    ASSERT_TRUE(prov.is_valid());

    // Tamper with one character to make it non-hex ('z')
    prov.dataset_manifest_sha256[10] = 'z';
    ASSERT_FALSE(prov.is_valid());

    // Tamper with length (short string)
    prov.dataset_manifest_sha256[10] = 'a';
    prov.dataset_manifest_sha256[30] = '\0';
    ASSERT_FALSE(prov.is_valid());
}

STV_TEST(DataLineageTest, ZeroHeapMemoryLayout) {
    // Assert POD layout without heap allocations
    ASSERT_TRUE(sizeof(ArtifactProvenance) == (65 * 4));
    ArtifactProvenance arr[10];
    std::memset(arr, 0, sizeof(arr));
    ASSERT_FALSE(arr[0].is_valid());
}
