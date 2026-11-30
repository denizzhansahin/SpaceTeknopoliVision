// core_cpp/include/stv/imaging/polygon_rasterizer.hpp
#pragma once

#include <cstdint>
#include <vector>

namespace stv::imaging::geom {

struct Point2f {
    float x = 0.0f;
    float y = 0.0f;
};

/**
 * @brief Eğitim İçin Hızlı Scanline Poligon -> İkili Maske (Bitmask) Rasterleştirici
 * Harici kütüphanelere bağımlı olmadan O(H + V log V) sürede maske üretir.
 * 
 * @param poly Poligon köşe noktaları dizisi (Piksel koordinatlarında)
 * @param num_vertices Köşe noktası sayısı (V >= 3)
 * @param mask_out Çıkış ikili maske tamponu [mask_h * mask_w]
 * @param mask_w Maske genişliği
 * @param mask_h Maske yüksekliği
 * @param fill_value Maske içi dolgu değeri (varsayılan: 1)
 */
void rasterize_polygon_scanline(
    const Point2f* __restrict poly,
    int32_t num_vertices,
    uint8_t* __restrict mask_out,
    int32_t mask_w,
    int32_t mask_h,
    uint8_t fill_value = 1
) noexcept;

/**
 * @brief Çoklu poligon kümesini tek bir ikili maskeye rasterleştirir
 */
void rasterize_multiple_polygons(
    const std::vector<std::vector<Point2f>>& polygons,
    uint8_t* __restrict mask_out,
    int32_t mask_w,
    int32_t mask_h,
    uint8_t fill_value = 1
) noexcept;

} // namespace stv::imaging::geom
