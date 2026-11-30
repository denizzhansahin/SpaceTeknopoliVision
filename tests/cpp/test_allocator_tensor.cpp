#include "test_framework.hpp"
#include <stv/core/allocator.hpp>
#include <stv/core/tensor.hpp>
#include <stv/core/dlpack_bridge.hpp>
#include <stv/core/memory_gatekeeper.hpp>
#include <cstring>

using namespace stv::core;

STV_TEST(Allocator, AlignedAllocation64Byte) {
    constexpr size_t size = 1024 * 1024; // 1 MB
    void* ptr = STVAllocator::allocate_aligned(size, 64);
    ASSERT_TRUE(ptr != nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr) % 64, 0);

    // Verify writeability
    std::memset(ptr, 0xAA, size);
    auto* byte_ptr = reinterpret_cast<uint8_t*>(ptr);
    ASSERT_EQ(byte_ptr[0], 0xAA);
    ASSERT_EQ(byte_ptr[size - 1], 0xAA);

    STVAllocator::free_aligned(ptr);
}

STV_TEST(Allocator, Avoid4KCacheAliasing) {
    // 1024 width * 4 bytes/element = 4096 bytes (exact 4K boundary)
    // To prevent 4K aliasing in direct-mapped / set-associative L1/L2 caches,
    // compute_pitch should add 64 bytes padding -> 4160 bytes.
    size_t pitch_4k = STVAllocator::compute_pitch(1024, 4);
    ASSERT_EQ(pitch_4k, 4160);
    ASSERT_EQ(pitch_4k % 64, 0);
    ASSERT_NE(pitch_4k % 4096, 0);

    // 640 width * 3 bytes = 1920 bytes.
    // 1920 is already multiple of 64 (1920 = 30 * 64). Not multiple of 4096.
    size_t pitch_640x3 = STVAllocator::compute_pitch(640, 3);
    ASSERT_EQ(pitch_640x3, 1920);
    ASSERT_EQ(pitch_640x3 % 64, 0);

    // 641 width * 3 bytes = 1923 bytes.
    // Aligned up to 64 bytes: 1984 bytes.
    size_t pitch_641x3 = STVAllocator::compute_pitch(641, 3);
    ASSERT_EQ(pitch_641x3, 1984);
    ASSERT_EQ(pitch_641x3 % 64, 0);
}

STV_TEST(Allocator, ArenaPoolO1AllocationAndReset) {
    constexpr size_t arena_size = 4 * 1024 * 1024; // 4 MB
    STVArenaPool arena(arena_size);
    ASSERT_EQ(arena.capacity(), arena_size);
    ASSERT_EQ(arena.used_bytes(), 0);

    void* p1 = arena.allocate(1000);
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(p1) % 64, 0);
    ASSERT_TRUE(arena.used_bytes() >= 1000);

    void* p2 = arena.allocate(2000);
    ASSERT_TRUE(p2 != nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(p2) % 64, 0);
    ASSERT_TRUE(p2 > p1);

    // Reset arena
    arena.reset();
    ASSERT_EQ(arena.used_bytes(), 0);

    // Next allocation should restart from beginning
    void* p1_after_reset = arena.allocate(1000);
    ASSERT_EQ(p1, p1_after_reset);
}

STV_TEST(Tensor, CreateShapeStridesAndAccess) {
    std::vector<int64_t> shape = {1, 3, 480, 640};
    STVTensor tensor(shape, DataType::kFloat32, MemoryLayout::kNCHW);
    
    ASSERT_EQ(tensor.numel(), 1 * 3 * 480 * 640);
    ASSERT_EQ(tensor.total_bytes(), 1 * 3 * 480 * 640 * sizeof(float));
    ASSERT_EQ(tensor.size(0), 1);
    ASSERT_EQ(tensor.size(1), 3);
    ASSERT_EQ(tensor.size(2), 480);
    ASSERT_EQ(tensor.size(3), 640);
    
    // Check 64-byte alignment of underlying tensor data
    ASSERT_EQ(reinterpret_cast<uintptr_t>(tensor.data<float>()) % 64, 0);

    // Fill with value
    tensor.fill_(1.234f);
    ASSERT_NEAR(tensor.data<float>()[0], 1.234f, 1e-5);
    ASSERT_NEAR(tensor.data<float>()[tensor.numel() - 1], 1.234f, 1e-5);
}

STV_TEST(Tensor, ReshapeAndView) {
    STVTensor tensor({1, 4, 16}, DataType::kFloat32);
    float* data = tensor.data<float>();
    for (int i = 0; i < 64; ++i) {
        data[i] = static_cast<float>(i);
    }

    // View with new compatible shape
    auto view_tensor = tensor.view({8, 8});
    ASSERT_TRUE(view_tensor.is_contiguous());
    ASSERT_EQ(view_tensor.numel(), 64);
    ASSERT_EQ(view_tensor.data<float>(), tensor.data<float>());
    ASSERT_EQ(view_tensor.data<float>()[10], 10.0f);
}

STV_TEST(DLPack, ZeroCopyRoundTrip) {
    STVTensor original({2, 3, 32, 32}, DataType::kFloat32);
    float* orig_ptr = original.data<float>();
    for (int64_t i = 0; i < original.numel(); ++i) {
        orig_ptr[i] = static_cast<float>(i * 0.5f);
    }

    // Export to DLPack
    DLManagedTensor* dl_managed = DLPackBridge::to_dlpack(original);
    ASSERT_TRUE(dl_managed != nullptr);
    ASSERT_EQ(dl_managed->dl_tensor.data, orig_ptr);
    ASSERT_EQ(dl_managed->dl_tensor.ndim, 4);
    ASSERT_EQ(dl_managed->dl_tensor.shape[0], 2);
    ASSERT_EQ(dl_managed->dl_tensor.shape[1], 3);
    ASSERT_EQ(dl_managed->dl_tensor.shape[2], 32);
    ASSERT_EQ(dl_managed->dl_tensor.shape[3], 32);
    ASSERT_EQ(dl_managed->dl_tensor.dtype.code, kDLFloat);
    ASSERT_EQ(dl_managed->dl_tensor.dtype.bits, 32);

    // Import from DLPack into a new STVTensor (zero copy)
    auto imported = DLPackBridge::from_dlpack(dl_managed);

    ASSERT_EQ(imported.data<float>(), orig_ptr);
    ASSERT_EQ(imported.numel(), original.numel());
    ASSERT_EQ(imported.data<float>()[100], original.data<float>()[100]);
}

STV_TEST(DLPack, CustomDeleterInvokedOnDestruction) {
    bool deleter_called = false;
    float dummy_data[16] = {0};
    int64_t shape[1] = {16};

    auto* dl = new DLManagedTensor();
    dl->dl_tensor.data = dummy_data;
    dl->dl_tensor.device = DLDevice{kDLCPU, 0};
    dl->dl_tensor.ndim = 1;
    dl->dl_tensor.dtype = DLDataType{kDLFloat, 32, 1};
    dl->dl_tensor.shape = shape;
    dl->dl_tensor.strides = nullptr;
    dl->dl_tensor.byte_offset = 0;
    dl->manager_ctx = &deleter_called;
    dl->deleter = [](DLManagedTensor* self) {
        if (self && self->manager_ctx) {
            *static_cast<bool*>(self->manager_ctx) = true;
        }
        delete self;
    };

    {
        STVTensor t = DLPackBridge::from_dlpack(dl);
        ASSERT_FALSE(deleter_called);
    }
    // STVTensor kapsam dışına çıktığında dl_managed_tensor->deleter tetiklenmiş olmalı
    ASSERT_TRUE(deleter_called);
}

STV_TEST(MemoryGatekeeper, LiveRSSAndBudget) {
    auto& mg = MemoryGatekeeper::instance();
    size_t live_rss = mg.get_live_rss_bytes();
    size_t peak_rss = mg.get_peak_rss_bytes();

    ASSERT_TRUE(live_rss > 0);
    ASSERT_TRUE(peak_rss >= live_rss);

    // Set budget to a safe ceiling (16 GB)
    mg.set_budget_bytes(16ULL * 1024ULL * 1024ULL * 1024ULL);
    ASSERT_TRUE(mg.enforce_budget());

    // Verify purge executes without crash
    mg.purge_system();

    // Verify C-ABI
    double live_mb = stv_memory_get_live_rss_mb();
    double peak_mb = stv_memory_get_peak_rss_mb();
    ASSERT_TRUE(live_mb > 0.0);
    ASSERT_TRUE(peak_mb >= live_mb);
    stv_memory_purge();
}

