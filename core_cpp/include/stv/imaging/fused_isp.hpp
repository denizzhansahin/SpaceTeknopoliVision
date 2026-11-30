// core_cpp/include/stv/imaging/fused_isp.hpp
#pragma once

#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include "stv/core/tensor.hpp"

namespace stv::imaging {

struct LetterboxMeta {
    int32_t src_w = 0;
    int32_t src_h = 0;
    int32_t net_w = 0;
    int32_t net_h = 0;
    int32_t new_w = 0;
    int32_t new_h = 0;
    int32_t pad_x = 0;
    int32_t pad_y = 0;
    float scale = 1.0f;
    float inv_scale = 1.0f;

    // Çıkarım sonrası normalize ağ koordinatını [0, 1] orijinal piksel koordinatına çevirir (T^-1)
    inline void map_norm_to_orig_pixel(float norm_x, float norm_y, float& orig_px, float& orig_py) const noexcept {
        float net_px = norm_x * static_cast<float>(net_w);
        float net_py = norm_y * static_cast<float>(net_h);
        orig_px = std::clamp((net_px - static_cast<float>(pad_x)) * inv_scale, 0.0f, static_cast<float>(src_w));
        orig_py = std::clamp((net_py - static_cast<float>(pad_y)) * inv_scale, 0.0f, static_cast<float>(src_h));
    }

    // Orijinal piksel koordinatını ağ giriş normalize uzayına [0, 1] çevirir (T)
    inline void map_orig_pixel_to_norm_net(float orig_px, float orig_py, float& norm_x, float& norm_y) const noexcept {
        float net_px = orig_px * scale + static_cast<float>(pad_x);
        float net_py = orig_py * scale + static_cast<float>(pad_y);
        norm_x = std::clamp(net_px / static_cast<float>(net_w), 0.0f, 1.0f);
        norm_y = std::clamp(net_py / static_cast<float>(net_h), 0.0f, 1.0f);
    }

    // Normalize kutu dönüşümü [xc, yc, w, h] -> Orijinal piksel kutusu
    inline void map_box_to_orig(const float net_box[4], float orig_box[4]) const noexcept {
        float xc = net_box[0] * static_cast<float>(net_w);
        float yc = net_box[1] * static_cast<float>(net_h);
        float w  = net_box[2] * static_cast<float>(net_w);
        float h  = net_box[3] * static_cast<float>(net_h);

        orig_box[0] = std::clamp((xc - static_cast<float>(pad_x)) * inv_scale, 0.0f, static_cast<float>(src_w));
        orig_box[1] = std::clamp((yc - static_cast<float>(pad_y)) * inv_scale, 0.0f, static_cast<float>(src_h));
        orig_box[2] = std::clamp(w * inv_scale, 0.0f, static_cast<float>(src_w));
        orig_box[3] = std::clamp(h * inv_scale, 0.0f, static_cast<float>(src_h));
    }

    // Orijinal normalize kutu [xc, yc, w, h] in [0, 1] -> Ağ normalize kutusu
    inline void map_box_to_net(const float orig_norm_box[4], float net_norm_box[4]) const noexcept {
        float orig_px = orig_norm_box[0] * static_cast<float>(src_w);
        float orig_py = orig_norm_box[1] * static_cast<float>(src_h);
        float orig_w  = orig_norm_box[2] * static_cast<float>(src_w);
        float orig_h  = orig_norm_box[3] * static_cast<float>(src_h);

        float net_px = orig_px * scale + static_cast<float>(pad_x);
        float net_py = orig_py * scale + static_cast<float>(pad_y);
        float net_w_px = orig_w * scale;
        float net_h_px = orig_h * scale;

        net_norm_box[0] = net_px / static_cast<float>(net_w);
        net_norm_box[1] = net_py / static_cast<float>(net_h);
        net_norm_box[2] = net_w_px / static_cast<float>(net_w);
        net_norm_box[3] = net_h_px / static_cast<float>(net_h);
    }
};

inline LetterboxMeta compute_letterbox_meta(int32_t src_w, int32_t src_h, int32_t net_w, int32_t net_h) noexcept {
    LetterboxMeta m{};
    m.src_w = src_w; m.src_h = src_h;
    m.net_w = net_w; m.net_h = net_h;
    m.scale = std::min(static_cast<float>(net_w) / src_w, static_cast<float>(net_h) / src_h);
    m.inv_scale = 1.0f / m.scale;
    m.new_w = static_cast<int32_t>(std::round(src_w * m.scale));
    m.new_h = static_cast<int32_t>(std::round(src_h * m.scale));
    m.pad_x = (net_w - m.new_w) / 2;
    m.pad_y = (net_h - m.new_h) / 2;
    return m;
}

/**
 * @brief FusedISP 2.0 İleri Düzey Konfigürasyon Yapısı.
 * Retinex aydınlatma dengelemesi ve diferansiyel ön-işleme parametreleri.
 */
struct ISPEnhanceOptions {
    bool enable_retinex = true;       // FusedISP 2.0 yerleşik varsayılanı: true
    float retinex_weight = 0.25f;     // Fotometrik aydınlatma denge ağırlığı (lambda)
    int32_t blur_radius = 4;          // Gauss aydınlatma kestirim yarıçapı
    bool enable_pde = false;          // İsteğe bağlı Perona-Malik difüzyon adımı
    float pde_kappa = 0.08f;
    float pde_dt = 0.15f;
};

/**
 * @brief FusedISP 2.0 CPU Q16.16 + Homomorfik Retinex Tek Geçişli/Entegre İşlemci.
 */
LetterboxMeta fused_isp_cpu_q16_nchw(
    const uint8_t* __restrict src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t src_stride_bytes,
    float* __restrict dst_nchw,
    int32_t net_w,
    int32_t net_h,
    const float mean_rgb[3],
    const float std_rgb[3],
    uint8_t pad_value = 114,
    bool swap_rb = true
) noexcept;

/**
 * @brief FusedISP 2.0 Gelişmiş Seçenekli Fonksiyon.
 */
LetterboxMeta fused_isp_2_0_nchw(
    const uint8_t* __restrict src_bgr,
    int32_t src_w,
    int32_t src_h,
    int32_t src_stride_bytes,
    float* __restrict dst_nchw,
    int32_t net_w,
    int32_t net_h,
    const float mean_rgb[3],
    const float std_rgb[3],
    const ISPEnhanceOptions& options,
    uint8_t pad_value = 114,
    bool swap_rb = true
) noexcept;

/**
 * @brief STVTensor sarmalayıcı fonksiyonu (FusedISP 2.0).
 */
LetterboxMeta process_fused_isp(
    const uint8_t* src_bgr,
    int32_t src_w,
    int32_t src_h,
    stv::core::STVTensor& dst_tensor,
    const float mean_rgb[3],
    const float std_rgb[3],
    uint8_t pad_value = 114,
    bool swap_rb = true,
    const ISPEnhanceOptions& options = {}
);

} // namespace stv::imaging
