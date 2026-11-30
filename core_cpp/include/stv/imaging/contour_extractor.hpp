// core_cpp/include/stv/imaging/contour_extractor.hpp
#pragma once

#include <vector>
#include "stv/imaging/polygon_rasterizer.hpp"

namespace stv::imaging::geom {

/**
 * @brief Alt-Piksel Doğrusal Enterpolasyonlu Yürüyen Kareler (Sub-Pixel Marching Squares)
 * Olasılık haritasından veya ikili maskeden kapalı kontur poligonlarını çıkarır.
 * 
 * @param prob_map Olasılık haritası [map_h * map_w], değerler [0.0, 1.0]
 * @param map_w Harita genişliği
 * @param map_h Harita yüksekliği
 * @param threshold İzo-kontur eşik değeri (varsayılan: 0.5)
 * @return Çıkarılan kapalı poligonların listesi
 */
std::vector<std::vector<Point2f>> extract_subpixel_contours_marching_squares(
    const float* prob_map,
    int32_t map_w,
    int32_t map_h,
    float threshold = 0.5f
);

/**
 * @brief Çıkarım İçin Yığın (Stack) Tabanlı Hızlı Ramer-Douglas-Peucker (RDP) Poligon Sadeleştirici
 * Bölme ve karekök içermeyen karesel mesafe cebiriyle çalışır.
 * 
 * @param points Orijinal köşe noktaları
 * @param epsilon Sadeleştirme toleransı (piksel cinsinden, varsayılan: 1.5)
 * @return Sadeleştirilmiş poligon köşeleri
 */
std::vector<Point2f> simplify_polygon_rdp(
    const std::vector<Point2f>& points,
    float epsilon = 1.5f
);

/**
 * @brief Gauss Alan Formülü (Shoelace Theorem) ile poligon alanını hesaplar
 * 
 * @param poly Poligon köşe noktaları
 * @return Poligonun piksel^2 cinsinden alanı
 */
float compute_polygon_area(const std::vector<Point2f>& poly) noexcept;

} // namespace stv::imaging::geom
