#pragma once

#include <cstdint>
#include <cstddef>
#include <string_view>
#include <limits>
#include "stv/cv/types.hpp"
#include "stv/vision/contracts/status.hpp"

namespace stv::vision {

enum class PixelFormat : uint8_t {
    Unknown = 0,
    Gray8,
    Gray16,
    RGB8,
    BGR8,
    RGBA8,
    BGRA8,
    Float16,
    Float32,
    BayerRG8,
    NV12,
    YUY2
};

enum class ColorSpace : uint8_t {
    Unknown = 0,
    Gray,
    SRGB,
    LinearRGB,
    HSV,
    HLS,
    XYZ_D65,
    CIELab_D65
};

enum class ValueRange : uint8_t {
    U8_0_255 = 0,
    U16_0_65535,
    Unit_0_1,
    Signed_M1_1,
    Arbitrary
};

enum class TransferFunction : uint8_t {
    Unknown = 0,
    sRGB,
    Linear,
    Gamma22,
    HLG,
    PQ
};

enum class InterpolationMode : uint8_t {
    Nearest = 0,
    Bilinear,
    Bicubic,
    Area,
    Lanczos
};

enum class BoundaryMode : uint8_t {
    Constant = 0,
    Replicate,
    Reflect,
    Wrap
};

enum class CoordinateOrigin : uint8_t {
    TopLeft = 0
};

[[nodiscard]] constexpr uint32_t bytes_per_pixel(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::Gray8:
        case PixelFormat::BayerRG8:
            return 1;
        case PixelFormat::Gray16:
        case PixelFormat::Float16:
        case PixelFormat::YUY2:
            return 2;
        case PixelFormat::RGB8:
        case PixelFormat::BGR8:
            return 3;
        case PixelFormat::RGBA8:
        case PixelFormat::BGRA8:
        case PixelFormat::Float32:
            return 4;
        case PixelFormat::NV12:
            return 1; // 12 bits per pixel planar
        default:
            return 0;
    }
}

[[nodiscard]] constexpr uint32_t channels_for_format(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::Gray8:
        case PixelFormat::Gray16:
        case PixelFormat::BayerRG8:
            return 1;
        case PixelFormat::RGB8:
        case PixelFormat::BGR8:
            return 3;
        case PixelFormat::RGBA8:
        case PixelFormat::BGRA8:
            return 4;
        case PixelFormat::Float16:
        case PixelFormat::Float32:
            return 1;
        case PixelFormat::NV12:
        case PixelFormat::YUY2:
            return 3;
        default:
            return 0;
    }
}

[[nodiscard]] constexpr std::string_view format_name(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::Gray8:    return "Gray8";
        case PixelFormat::Gray16:   return "Gray16";
        case PixelFormat::RGB8:     return "RGB8";
        case PixelFormat::BGR8:     return "BGR8";
        case PixelFormat::RGBA8:    return "RGBA8";
        case PixelFormat::BGRA8:    return "BGRA8";
        case PixelFormat::Float16:  return "Float16";
        case PixelFormat::Float32:  return "Float32";
        case PixelFormat::BayerRG8: return "BayerRG8";
        case PixelFormat::NV12:     return "NV12";
        case PixelFormat::YUY2:     return "YUY2";
        default:                    return "Unknown";
    }
}

[[nodiscard]] constexpr std::string_view colorspace_name(ColorSpace cs) noexcept {
    switch (cs) {
        case ColorSpace::Gray:       return "Gray";
        case ColorSpace::SRGB:       return "sRGB";
        case ColorSpace::LinearRGB:  return "LinearRGB";
        case ColorSpace::HSV:        return "HSV";
        case ColorSpace::HLS:        return "HLS";
        case ColorSpace::XYZ_D65:    return "XYZ_D65";
        case ColorSpace::CIELab_D65: return "CIELab_D65";
        default:                     return "Unknown";
    }
}

// Convert from stv::cv::PixelFormat
[[nodiscard]] constexpr PixelFormat from_cv_pixel_format(stv::cv::PixelFormat cv_fmt) noexcept {
    switch (cv_fmt) {
        case stv::cv::PixelFormat::GRAY8:    return PixelFormat::Gray8;
        case stv::cv::PixelFormat::GRAY16:   return PixelFormat::Gray16;
        case stv::cv::PixelFormat::RGB888:   return PixelFormat::RGB8;
        case stv::cv::PixelFormat::BGR888:   return PixelFormat::BGR8;
        case stv::cv::PixelFormat::RGBA8888: return PixelFormat::RGBA8;
        case stv::cv::PixelFormat::BGRA8888: return PixelFormat::BGRA8;
        case stv::cv::PixelFormat::FLOAT32:  return PixelFormat::Float32;
        default:                             return PixelFormat::Unknown;
    }
}

// Convert to stv::cv::PixelFormat
[[nodiscard]] constexpr stv::cv::PixelFormat to_cv_pixel_format(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::Gray8:    return stv::cv::PixelFormat::GRAY8;
        case PixelFormat::Gray16:   return stv::cv::PixelFormat::GRAY16;
        case PixelFormat::RGB8:     return stv::cv::PixelFormat::RGB888;
        case PixelFormat::BGR8:     return stv::cv::PixelFormat::BGR888;
        case PixelFormat::RGBA8:    return stv::cv::PixelFormat::RGBA8888;
        case PixelFormat::BGRA8:    return stv::cv::PixelFormat::BGRA8888;
        case PixelFormat::Float32:  return stv::cv::PixelFormat::FLOAT32;
        default:                    return stv::cv::PixelFormat::UNKNOWN;
    }
}

// Convert from stv::cv::ColorSpace
[[nodiscard]] constexpr ColorSpace from_cv_colorspace(stv::cv::ColorSpace cv_cs) noexcept {
    switch (cv_cs) {
        case stv::cv::ColorSpace::LINEAR: return ColorSpace::LinearRGB;
        case stv::cv::ColorSpace::SRGB:   return ColorSpace::SRGB;
        case stv::cv::ColorSpace::CIELAB: return ColorSpace::CIELab_D65;
        case stv::cv::ColorSpace::HSV:    return ColorSpace::HSV;
        default:                          return ColorSpace::Unknown;
    }
}

// Convert to stv::cv::ColorSpace
[[nodiscard]] constexpr stv::cv::ColorSpace to_cv_colorspace(ColorSpace cs) noexcept {
    switch (cs) {
        case ColorSpace::LinearRGB:  return stv::cv::ColorSpace::LINEAR;
        case ColorSpace::SRGB:       return stv::cv::ColorSpace::SRGB;
        case ColorSpace::CIELab_D65: return stv::cv::ColorSpace::CIELAB;
        case ColorSpace::HSV:        return stv::cv::ColorSpace::HSV;
        default:                     return stv::cv::ColorSpace::LINEAR;
    }
}

/**
 * ImageSpec defines full photometric, geometric, and metadata contracts for an image.
 */
struct ImageSpec {
    uint32_t width{0};
    uint32_t height{0};
    uint32_t channels{0};
    PixelFormat format{PixelFormat::Unknown};
    ColorSpace color_space{ColorSpace::Unknown};
    TransferFunction transfer_function{TransferFunction::sRGB};
    ValueRange value_range{ValueRange::Arbitrary};
    CoordinateOrigin origin{CoordinateOrigin::TopLeft};
    bool premultiplied_alpha{false};
    uint64_t frame_id{0};
    uint64_t sequence_id{0};
    int64_t timestamp_ns{0};
    uint32_t camera_id{0};

    [[nodiscard]] constexpr bool empty() const noexcept {
        return width == 0 || height == 0;
    }

    [[nodiscard]] Status validate() const noexcept {
        if (width == 0 || height == 0) {
            return Status::InvalidArgument("ImageSpec dimensions must be strictly positive");
        }
        if (format == PixelFormat::Unknown) {
            return Status::InvalidArgument("ImageSpec PixelFormat cannot be Unknown");
        }
        uint64_t total_pix = static_cast<uint64_t>(width) * height;
        if (total_pix > (std::numeric_limits<size_t>::max() / 16)) {
            return Status::InvalidArgument("ImageSpec total pixels causes integer overflow");
        }
        uint32_t expected_ch = channels_for_format(format);
        if (channels != 0 && expected_ch != 0 && channels != expected_ch) {
            return Status::InvalidArgument("ImageSpec channels does not match PixelFormat specification");
        }
        return Status::Ok();
    }

    [[nodiscard]] constexpr size_t total_pixels() const noexcept {
        return static_cast<size_t>(width) * height;
    }

    [[nodiscard]] constexpr size_t total_elements() const noexcept {
        uint32_t ch = channels > 0 ? channels : channels_for_format(format);
        return total_pixels() * (ch > 0 ? ch : 1);
    }

    [[nodiscard]] size_t row_bytes(size_t alignment = 1) const noexcept {
        size_t bpp = bytes_per_pixel(format);
        if (bpp == 0) bpp = 1;
        size_t raw_row = static_cast<size_t>(width) * bpp;
        if (alignment > 1) {
            return ((raw_row + alignment - 1) / alignment) * alignment;
        }
        return raw_row;
    }

    [[nodiscard]] size_t total_bytes(size_t alignment = 1) const noexcept {
        if (format == PixelFormat::NV12) {
            // Y plane (W x H) + UV plane (W x H/2)
            return static_cast<size_t>(width) * height * 3 / 2;
        }
        return row_bytes(alignment) * height;
    }

    // Interop with stv::cv::ImageView<T>
    template <typename T>
    static ImageSpec from_image_view(
        const stv::cv::ImageView<T>& view,
        uint64_t frame_id = 0,
        int64_t timestamp_ns = 0
    ) noexcept {
        ImageSpec spec;
        spec.width = view.width > 0 ? static_cast<uint32_t>(view.width) : 0;
        spec.height = view.height > 0 ? static_cast<uint32_t>(view.height) : 0;
        spec.channels = view.channels > 0 ? static_cast<uint32_t>(view.channels) : 1;
        spec.format = from_cv_pixel_format(view.format);
        spec.color_space = from_cv_colorspace(view.color_space);
        spec.origin = CoordinateOrigin::TopLeft;
        spec.frame_id = frame_id;
        spec.timestamp_ns = timestamp_ns;
        if constexpr (std::is_same_v<std::remove_cv_t<T>, uint8_t>) {
            spec.value_range = ValueRange::U8_0_255;
        } else if constexpr (std::is_same_v<std::remove_cv_t<T>, uint16_t>) {
            spec.value_range = ValueRange::U16_0_65535;
        } else if constexpr (std::is_floating_point_v<T>) {
            spec.value_range = ValueRange::Unit_0_1;
        }
        return spec;
    }

    template <typename T>
    [[nodiscard]] stv::cv::ImageView<T> to_image_view(T* data_ptr, size_t alignment = 1) const noexcept {
        int32_t stride = static_cast<int32_t>(row_bytes(alignment));
        return stv::cv::ImageView<T>(
            data_ptr,
            static_cast<int32_t>(width),
            static_cast<int32_t>(height),
            stride,
            static_cast<int32_t>(channels > 0 ? channels : channels_for_format(format)),
            to_cv_pixel_format(format),
            to_cv_colorspace(color_space)
        );
    }
};

} // namespace stv::vision
