#pragma once

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stv::cv {

/**
 * Pixel data representation and memory layout format.
 */
enum class PixelFormat : uint8_t {
    UNKNOWN = 0,
    GRAY8,       // 8-bit single channel grayscale
    GRAY16,      // 16-bit single channel grayscale
    RGB888,      // 8-bit 3-channel interleaved RGB
    BGR888,      // 8-bit 3-channel interleaved BGR
    RGBA8888,    // 8-bit 4-channel interleaved RGBA
    BGRA8888,    // 8-bit 4-channel interleaved BGRA
    FLOAT32      // 32-bit single or multi-channel floating point
};

/**
 * Photometric color space specification.
 */
enum class ColorSpace : uint8_t {
    LINEAR = 0,  // Linear photometric intensity
    SRGB,        // Standard IEC 61966-2-1 sRGB
    CIELAB,      // CIE L*a*b* perceptual color space
    HSV          // Hue, Saturation, Value cylindrical space
};

/**
 * Spatial boundary clamping / extrapolation policy.
 */
enum class BorderMode : uint8_t {
    CONSTANT = 0,  // Pad with fixed border value
    REPLICATE,     // aaaaaa|abcdefgh|hhhhhhh
    REFLECT,       // fedcba|abcdefgh|hgfedcb
    CLAMP,         // Clamp coordinate to [0, dim - 1]
    VALID_ONLY     // Only evaluate if neighborhood is strictly inside image boundary
};

/**
 * Non-owning, lightweight 2D image buffer view with explicit stride support.
 * Does not allocate or own underlying memory (borrowed lifetime).
 */
template <typename T>
struct ImageView {
    T* data{nullptr};
    int32_t width{0};
    int32_t height{0};
    int32_t stride_bytes{0}; // Distance in bytes between consecutive row starts
    int32_t channels{1};
    PixelFormat format{PixelFormat::GRAY8};
    ColorSpace color_space{ColorSpace::LINEAR};

    constexpr ImageView() noexcept = default;

    constexpr ImageView(
        T* ptr, int32_t w, int32_t h, int32_t stride,
        int32_t c, PixelFormat fmt = PixelFormat::GRAY8,
        ColorSpace cs = ColorSpace::LINEAR
    ) noexcept
        : data(ptr), width(w), height(h), stride_bytes(stride),
          channels(c), format(fmt), color_space(cs) {}

    // Convenience constructor for contiguous row buffer (stride_bytes = width * channels * sizeof(T))
    constexpr ImageView(
        T* ptr, int32_t w, int32_t h, int32_t c = 1,
        PixelFormat fmt = PixelFormat::GRAY8, ColorSpace cs = ColorSpace::LINEAR
    ) noexcept
        : data(ptr), width(w), height(h),
          stride_bytes(w * c * static_cast<int32_t>(sizeof(T))),
          channels(c), format(fmt), color_space(cs) {}

    [[nodiscard]] constexpr bool empty() const noexcept {
        return data == nullptr || width <= 0 || height <= 0;
    }

    [[nodiscard]] inline bool is_valid() const noexcept {
        if (width < 0 || height < 0 || channels <= 0) return false;
        if (width == 0 || height == 0) return true; // Valid empty view
        if (data == nullptr) return false;
        if (reinterpret_cast<uintptr_t>(data) % alignof(T) != 0) return false;
        int64_t min_row_bytes = static_cast<int64_t>(width) * channels * static_cast<int64_t>(sizeof(T));
        if (static_cast<int64_t>(stride_bytes) < min_row_bytes) return false;
        if (static_cast<int64_t>(height - 1) * stride_bytes < 0) return false;
        return true;
    }

    [[nodiscard]] constexpr size_t total_pixels() const noexcept {
        return (width > 0 && height > 0) ? static_cast<size_t>(width) * height : 0;
    }

    [[nodiscard]] constexpr size_t total_elements() const noexcept {
        return total_pixels() * static_cast<size_t>(channels);
    }

    [[nodiscard]] constexpr bool is_contiguous() const noexcept {
        return stride_bytes == width * channels * static_cast<int32_t>(sizeof(T));
    }

    // Direct pointer to start of row y
    [[nodiscard]] inline T* row_ptr(int32_t y) noexcept {
        using ByteT = std::conditional_t<std::is_const_v<T>, const uint8_t, uint8_t>;
        auto* byte_ptr = reinterpret_cast<ByteT*>(data);
        return reinterpret_cast<T*>(byte_ptr + static_cast<ptrdiff_t>(y) * stride_bytes);
    }

    [[nodiscard]] inline const T* row_ptr(int32_t y) const noexcept {
        const auto* byte_ptr = reinterpret_cast<const uint8_t*>(data);
        return reinterpret_cast<const T*>(byte_ptr + static_cast<ptrdiff_t>(y) * stride_bytes);
    }

    // Bounds-checked pointer to start of row y
    [[nodiscard]] inline T* row_ptr_checked(int32_t y) noexcept {
        if (empty() || y < 0 || y >= height) return nullptr;
        return row_ptr(y);
    }

    [[nodiscard]] inline const T* row_ptr_checked(int32_t y) const noexcept {
        if (empty() || y < 0 || y >= height) return nullptr;
        return row_ptr(y);
    }

    // Multi-channel pixel element access
    [[nodiscard]] inline T& at(int32_t x, int32_t y, int32_t c = 0) noexcept {
        return row_ptr(y)[x * channels + c];
    }

    [[nodiscard]] inline const T& at(int32_t x, int32_t y, int32_t c = 0) const noexcept {
        return row_ptr(y)[x * channels + c];
    }

    // Bounds-checked multi-channel pixel element pointer
    [[nodiscard]] inline T* at_checked(int32_t x, int32_t y, int32_t c = 0) noexcept {
        if (empty() || x < 0 || x >= width || y < 0 || y >= height || c < 0 || c >= channels) {
            return nullptr;
        }
        return &row_ptr(y)[x * channels + c];
    }

    [[nodiscard]] inline const T* at_checked(int32_t x, int32_t y, int32_t c = 0) const noexcept {
        if (empty() || x < 0 || x >= width || y < 0 || y >= height || c < 0 || c >= channels) {
            return nullptr;
        }
        return &row_ptr(y)[x * channels + c];
    }

    // Creates non-owning cropped sub-view (Region of Interest)
    [[nodiscard]] ImageView<T> sub_view(int32_t x, int32_t y, int32_t w, int32_t h) const {
        if (empty() || x < 0 || y < 0 || w <= 0 || h <= 0 ||
            static_cast<int64_t>(x) + w > static_cast<int64_t>(width) ||
            static_cast<int64_t>(y) + h > static_cast<int64_t>(height)) {
            return ImageView<T>();
        }
        T* origin = const_cast<T*>(row_ptr(y)) + (x * channels);
        return ImageView<T>(origin, w, h, stride_bytes, channels, format, color_space);
    }
};

/**
 * Lightweight 2D floating-point point.
 */
struct Point2f {
    float x{0.0f};
    float y{0.0f};

    constexpr Point2f() noexcept = default;
    constexpr Point2f(float px, float py) noexcept : x(px), y(py) {}
};

/**
 * 2D Circle representation (center, radius).
 */
struct Circle2f {
    Point2f center{0.0f, 0.0f};
    float radius{0.0f};

    constexpr Circle2f() noexcept = default;
    constexpr Circle2f(Point2f c, float r) noexcept : center(c), radius(r) {}
    constexpr Circle2f(float cx, float cy, float r) noexcept : center(cx, cy), radius(r) {}
};

/**
 * 2D Infinite line representation (point on line, normalized direction vector).
 */
struct Line2f {
    Point2f point{0.0f, 0.0f};
    Point2f direction{1.0f, 0.0f};

    constexpr Line2f() noexcept = default;
    constexpr Line2f(Point2f pt, Point2f dir) noexcept : point(pt), direction(dir) {}
};

/**
 * Oriented 2D bounding box representing an ellipse or rotated rectangle.
 */
struct RotatedRect {
    Point2f center{0.0f, 0.0f};
    float width{0.0f};
    float height{0.0f};
    float angle_deg{0.0f};

    constexpr RotatedRect() noexcept = default;
    constexpr RotatedRect(Point2f c, float w, float h, float ang = 0.0f) noexcept
        : center(c), width(w), height(h), angle_deg(ang) {}
};

using RotatedRect2f = RotatedRect;

/**
 * Standard 2D keypoint representation across feature detectors (FAST, ORB, SIFT, SURF).
 */
struct KeyPoint {
    float x{0.0f};          // Sub-pixel x-coordinate
    float y{0.0f};          // Sub-pixel y-coordinate
    float size{1.0f};       // Diameter of meaningful keypoint neighborhood
    float angle{-1.0f};     // Orientation angle in degrees [-180, 180] or -1 if unoriented
    float response{0.0f};   // Detector response score
    int32_t octave{0};      // Pyramid octave / scale level
    int32_t class_id{-1};   // Object or cluster class index

    constexpr KeyPoint() noexcept = default;
    constexpr KeyPoint(float px, float py, float sz = 1.0f, float ang = -1.0f,
                       float resp = 0.0f, int32_t oct = 0, int32_t cls = -1) noexcept
        : x(px), y(py), size(sz), angle(ang), response(resp), octave(oct), class_id(cls) {}
};

/**
 * Distance metric metadata for descriptor comparison.
 */
enum class DescriptorMetric : uint8_t {
    HAMMING = 0,    // Bitwise Hamming distance (e.g. BRIEF, ORB)
    HAMMING2,       // 2-bit Hamming distance (Lut-based bit pairs)
    L1,             // Manhattan distance
    L2,             // Euclidean distance (e.g. SIFT, SURF)
    COSINE          // Normalized cosine distance
};

/**
 * Feature descriptor matching pair.
 */
struct DMatch {
    int32_t query_idx{-1}; // Index of feature in query descriptor set
    int32_t train_idx{-1}; // Index of feature in train descriptor set
    int32_t img_idx{0};     // Training image index
    float distance{0.0f};  // Evaluated descriptor distance

    constexpr DMatch() noexcept = default;
    constexpr DMatch(int32_t q_idx, int32_t t_idx, float dist, int32_t i_idx = 0) noexcept
        : query_idx(q_idx), train_idx(t_idx), img_idx(i_idx), distance(dist) {}

    constexpr bool operator<(const DMatch& other) const noexcept {
        return distance < other.distance;
    }
};

/**
 * Descriptor storage data type representation.
 */
enum class DescriptorType : uint8_t {
    BINARY_U8 = 0, // Bit-packed binary descriptors (BRIEF, ORB)
    FLOAT_32 = 1   // Dense floating-point feature descriptors (SIFT, SURF)
};

/**
 * Standard 2D matrix container for feature descriptors.
 * Supports row-strided binary bit-vectors and floating-point descriptors.
 */
struct DescriptorMatrix {
    std::vector<uint8_t> data_u8;
    std::vector<float> data_f32;
    int32_t rows{0};          // Number of descriptors
    int32_t cols{0};          // Dimension (bytes for binary, element count for float)
    DescriptorType type{DescriptorType::BINARY_U8};
    DescriptorMetric metric{DescriptorMetric::HAMMING};

    constexpr DescriptorMatrix() noexcept = default;

    [[nodiscard]] inline bool empty() const noexcept {
        return rows <= 0 || cols <= 0;
    }

    [[nodiscard]] inline size_t total_elements() const noexcept {
        return static_cast<size_t>(rows) * static_cast<size_t>(cols);
    }

    [[nodiscard]] inline const uint8_t* row_u8(int32_t i) const noexcept {
        return data_u8.data() + (static_cast<size_t>(i) * static_cast<size_t>(cols));
    }

    [[nodiscard]] inline uint8_t* row_u8(int32_t i) noexcept {
        return data_u8.data() + (static_cast<size_t>(i) * static_cast<size_t>(cols));
    }

    [[nodiscard]] inline const float* row_f32(int32_t i) const noexcept {
        return data_f32.data() + (static_cast<size_t>(i) * static_cast<size_t>(cols));
    }

    [[nodiscard]] inline float* row_f32(int32_t i) noexcept {
        return data_f32.data() + (static_cast<size_t>(i) * static_cast<size_t>(cols));
    }

    void allocate_binary(int32_t num_rows, int32_t num_bytes, DescriptorMetric m = DescriptorMetric::HAMMING) {
        rows = num_rows;
        cols = num_bytes;
        type = DescriptorType::BINARY_U8;
        metric = m;
        data_u8.assign(static_cast<size_t>(num_rows) * static_cast<size_t>(num_bytes), 0);
        data_f32.clear();
    }

    void allocate_float(int32_t num_rows, int32_t num_dims, DescriptorMetric m = DescriptorMetric::L2) {
        rows = num_rows;
        cols = num_dims;
        type = DescriptorType::FLOAT_32;
        metric = m;
        data_f32.assign(static_cast<size_t>(num_rows) * static_cast<size_t>(num_dims), 0.0f);
        data_u8.clear();
    }

    void clear() noexcept {
        rows = 0;
        cols = 0;
        data_u8.clear();
        data_f32.clear();
    }
};

/**
 * Lightweight linear scratch arena for algorithmic working memory.
 * Guaranteed zero uncontrolled heap allocations during hot computational passes.
 */
class ScratchArena {
private:
    uint8_t* buffer_{nullptr};
    size_t capacity_{0};
    size_t offset_{0};

public:
    constexpr ScratchArena() noexcept = default;

    constexpr ScratchArena(uint8_t* buf, size_t cap) noexcept
        : buffer_(buf), capacity_(cap), offset_(0) {}

    [[nodiscard]] void* allocate(size_t bytes, size_t alignment = 64) {
        if (!buffer_ || bytes == 0) return nullptr;

        const size_t current_addr = reinterpret_cast<size_t>(buffer_ + offset_);
        const size_t aligned_addr = (current_addr + alignment - 1) & ~(alignment - 1);
        const size_t new_offset = (aligned_addr - reinterpret_cast<size_t>(buffer_)) + bytes;

        if (new_offset > capacity_) {
            return nullptr; // Out of memory in scratch budget
        }

        offset_ = new_offset;
        return reinterpret_cast<void*>(aligned_addr);
    }

    template <typename T>
    [[nodiscard]] T* allocate_array(size_t count, size_t alignment = alignof(T)) {
        if (count == 0) return nullptr;
        const size_t bytes = count * sizeof(T);
        return reinterpret_cast<T*>(allocate(bytes, alignment));
    }

    void reset() noexcept {
        offset_ = 0;
    }

    [[nodiscard]] size_t used_bytes() const noexcept { return offset_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_t remaining_bytes() const noexcept {
        return (capacity_ > offset_) ? (capacity_ - offset_) : 0;
    }
};

} // namespace stv::cv
