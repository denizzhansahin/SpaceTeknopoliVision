// core_cpp/src/imaging/moments_and_efd.cpp
#include "stv/imaging/moments_and_efd.hpp"
#include <cmath>
#include <vector>
#include <algorithm>

namespace stv::imaging::geometry {

STVShapeDescriptor DifferentialShapeAnalyzer::analyze_polygon_green_moments(
    const float* __restrict poly_xy,
    size_t num_vertices
) noexcept {
    STVShapeDescriptor desc{};
    if (num_vertices < 3 || poly_xy == nullptr) return desc;

    double m00_2 = 0.0;
    double m10_6 = 0.0, m01_6 = 0.0;
    double m20_12 = 0.0, m02_12 = 0.0, m11_24 = 0.0;
    double m30_20 = 0.0, m03_20 = 0.0, m21_60 = 0.0, m12_60 = 0.0;
    double perim = 0.0;

    size_t j = num_vertices - 1;
    for (size_t i = 0; i < num_vertices; j = i++) {
        const double x0 = static_cast<double>(poly_xy[j * 2 + 0]);
        const double y0 = static_cast<double>(poly_xy[j * 2 + 1]);
        const double x1 = static_cast<double>(poly_xy[i * 2 + 0]);
        const double y1 = static_cast<double>(poly_xy[i * 2 + 1]);

        const double dx = x1 - x0;
        const double dy = y1 - y0;
        perim += std::hypot(dx, dy);

        // Green's Theorem elementary cross product: c_i = x0 * y1 - x1 * y0
        const double ci = x0 * y1 - x1 * y0;
        const double x0_2 = x0 * x0, x1_2 = x1 * x1, x0x1 = x0 * x1;
        const double y0_2 = y0 * y0, y1_2 = y1 * y1, y0y1 = y0 * y1;

        m00_2  += ci;
        m10_6  += (x0 + x1) * ci;
        m01_6  += (y0 + y1) * ci;
        m20_12 += (x0_2 + x0x1 + x1_2) * ci;
        m02_12 += (y0_2 + y0y1 + y1_2) * ci;
        m11_24 += (x0 * (2.0 * y0 + y1) + x1 * (y0 + 2.0 * y1)) * ci;

        m30_20 += (x0 + x1) * (x0_2 + x1_2) * ci;
        m03_20 += (y0 + y1) * (y0_2 + y1_2) * ci;
        m21_60 += (x0_2 * (3.0 * y0 + y1) + 2.0 * x0x1 * (y0 + y1) + x1_2 * (y0 + 3.0 * y1)) * ci;
        m12_60 += (y0_2 * (3.0 * x0 + x1) + 2.0 * y0y1 * (x0 + x1) + y1_2 * (x0 + 3.0 * x1)) * ci;
    }

    const double signed_area = 0.5 * m00_2;
    const double abs_area = std::abs(signed_area);
    desc.perimeter = static_cast<float>(perim);
    if (abs_area < 1e-9) return desc;

    // Normalize orientation sign for clockwise (CW) or counter-clockwise (CCW) polygons
    const double sgn = (signed_area >= 0.0) ? 1.0 : -1.0;
    const double m00 = abs_area;
    const double m10 = sgn * (m10_6 / 6.0);
    const double m01 = sgn * (m01_6 / 6.0);
    const double m20 = sgn * (m20_12 / 12.0);
    const double m02 = sgn * (m02_12 / 12.0);
    const double m11 = sgn * (m11_24 / 24.0);
    const double m30 = sgn * (m30_20 / 20.0);
    const double m03 = sgn * (m03_20 / 20.0);
    const double m21 = sgn * (m21_60 / 60.0);
    const double m12 = sgn * (m12_60 / 60.0);

    const double cx = m10 / m00;
    const double cy = m01 / m00;

    desc.area = static_cast<float>(m00);
    desc.centroid_x = static_cast<float>(cx);
    desc.centroid_y = static_cast<float>(cy);
    desc.circularity = (perim > 1e-5) ? static_cast<float>((4.0 * kPi * m00) / (perim * perim)) : 0.0f;

    // 2. Steiner Central Moments (mu_pq)
    const double mu20 = m20 - cx * m10;
    const double mu02 = m02 - cy * m01;
    const double mu11 = m11 - cx * m01;

    const double mu30 = m30 - 3.0 * cx * m20 + 2.0 * cx * cx * m10;
    const double mu03 = m03 - 3.0 * cy * m02 + 2.0 * cy * cy * m01;
    const double mu21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * cx * cx * m01;
    const double mu12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * cy * cy * m10;

    // 3. 2D Inertia Tensor Eigenvalues, Principal Orientation Angle, and Eccentricity
    const double diff_20_02 = mu20 - mu02;
    const double sum_20_02  = mu20 + mu02;
    const double delta = std::sqrt(diff_20_02 * diff_20_02 + 4.0 * mu11 * mu11);

    const double lam_max = std::max(1e-12, (sum_20_02 + delta) / (2.0 * m00));
    const double lam_min = std::max(1e-12, (sum_20_02 - delta) / (2.0 * m00));

    desc.orientation_rad   = static_cast<float>(0.5 * std::atan2(2.0 * mu11, diff_20_02 + 1e-12));
    desc.major_axis_length = static_cast<float>(4.0 * std::sqrt(lam_max));
    desc.minor_axis_length = static_cast<float>(4.0 * std::sqrt(lam_min));
    desc.eccentricity      = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - lam_min / lam_max)));

    // 4. Scale-Invariant Normalized Central Moments (eta_pq)
    const double inv_m00_2   = 1.0 / (m00 * m00);        // gamma = 2.0 for 2nd order
    const double inv_m00_2p5 = 1.0 / std::pow(m00, 2.5); // gamma = 2.5 for 3rd order

    const double n20 = mu20 * inv_m00_2;
    const double n02 = mu02 * inv_m00_2;
    const double n11 = mu11 * inv_m00_2;

    const double n30 = mu30 * inv_m00_2p5;
    const double n03 = mu03 * inv_m00_2p5;
    const double n21 = mu21 * inv_m00_2p5;
    const double n12 = mu12 * inv_m00_2p5;

    // 5. 7 Orthogonal Ming-Kuei Hu Invariants (phi_1 .. phi_7)
    const double t1 = n30 - 3.0 * n12;
    const double t2 = 3.0 * n21 - n03;
    const double u1 = n30 + n12;
    const double u2 = n21 + n03;
    const double u1_sq = u1 * u1;
    const double u2_sq = u2 * u2;

    desc.hu_moments[0] = n20 + n02;
    desc.hu_moments[1] = (n20 - n02) * (n20 - n02) + 4.0 * n11 * n11;
    desc.hu_moments[2] = t1 * t1 + t2 * t2;
    desc.hu_moments[3] = u1_sq + u2_sq;
    desc.hu_moments[4] = t1 * u1 * (u1_sq - 3.0 * u2_sq) + t2 * u2 * (3.0 * u1_sq - u2_sq);
    desc.hu_moments[5] = (n20 - n02) * (u1_sq - u2_sq) + 4.0 * n11 * u1 * u2;
    desc.hu_moments[6] = t2 * u1 * (u1_sq - 3.0 * u2_sq) - t1 * u2 * (3.0 * u1_sq - u2_sq);

    for (int k = 0; k < 7; ++k) {
        const double val = desc.hu_moments[k];
        const double s = (val > 0.0) ? 1.0 : ((val < 0.0) ? -1.0 : 0.0);
        desc.log_hu[k] = static_cast<float>(-s * std::log10(std::abs(val) + 1e-30));
    }

    return desc;
}

std::vector<HarmonicCoeff2D> DifferentialShapeAnalyzer::compute_elliptic_fourier_descriptors(
    const float* __restrict poly_xy,
    size_t num_vertices,
    int32_t num_harmonics,
    bool normalize_invariant
) {
    std::vector<HarmonicCoeff2D> coeffs(num_harmonics);
    if (num_vertices < 3 || num_harmonics <= 0 || poly_xy == nullptr) return coeffs;

    std::vector<double> dx(num_vertices), dy(num_vertices), dt(num_vertices), t_cum(num_vertices + 1, 0.0);
    for (size_t i = 0; i < num_vertices; ++i) {
        size_t next_i = (i + 1) % num_vertices;
        dx[i] = static_cast<double>(poly_xy[next_i * 2 + 0] - poly_xy[i * 2 + 0]);
        dy[i] = static_cast<double>(poly_xy[next_i * 2 + 1] - poly_xy[i * 2 + 1]);
        dt[i] = std::hypot(dx[i], dy[i]);
        t_cum[i + 1] = t_cum[i] + dt[i];
    }

    const double T = t_cum[num_vertices];
    if (T < 1e-7) return coeffs;

    for (int32_t n = 1; n <= num_harmonics; ++n) {
        const double scale = T / (2.0 * n * n * kPi * kPi);
        const double omega = (2.0 * n * kPi) / T;
        double an = 0.0, bn = 0.0, cn = 0.0, dn = 0.0;

        for (size_t i = 0; i < num_vertices; ++i) {
            if (dt[i] < 1e-9) continue;
            const double d_cos = std::cos(omega * t_cum[i + 1]) - std::cos(omega * t_cum[i]);
            const double d_sin = std::sin(omega * t_cum[i + 1]) - std::sin(omega * t_cum[i]);
            const double slope_x = dx[i] / dt[i];
            const double slope_y = dy[i] / dt[i];

            an += slope_x * d_cos;
            bn += slope_x * d_sin;
            cn += slope_y * d_cos;
            dn += slope_y * d_sin;
        }

        coeffs[n - 1] = HarmonicCoeff2D{
            static_cast<float>(scale * an),
            static_cast<float>(scale * bn),
            static_cast<float>(scale * cn),
            static_cast<float>(scale * dn)
        };
    }

    if (normalize_invariant && num_harmonics >= 1) {
        // First harmonic (fundamental ellipse) normalization for starting phase, rotation, and scale
        const double a1 = coeffs[0].a, b1 = coeffs[0].b, c1 = coeffs[0].c, d1 = coeffs[0].d;
        const double theta1 = 0.5 * std::atan2(2.0 * (a1 * b1 + c1 * d1), (a1 * a1 + c1 * c1 - b1 * b1 - d1 * d1) + 1e-12);
        const double a1_star = a1 * std::cos(theta1) + b1 * std::sin(theta1);
        const double c1_star = c1 * std::cos(theta1) + d1 * std::sin(theta1);
        const double psi1 = std::atan2(c1_star, a1_star + 1e-12);
        const double E1_norm = std::hypot(a1_star, c1_star);

        if (E1_norm > 1e-7) {
            const double cos_psi = std::cos(psi1), sin_psi = std::sin(psi1);
            for (int32_t n = 1; n <= num_harmonics; ++n) {
                const double n_theta = n * theta1;
                const double cos_nt = std::cos(n_theta), sin_nt = std::sin(n_theta);
                const auto raw = coeffs[n - 1];

                // Left rotation by R(-psi1)
                const double r_a =  cos_psi * raw.a + sin_psi * raw.c;
                const double r_b =  cos_psi * raw.b + sin_psi * raw.d;
                const double r_c = -sin_psi * raw.a + cos_psi * raw.c;
                const double r_d = -sin_psi * raw.b + cos_psi * raw.d;

                // Right rotation by R(n * theta1) and scale division
                coeffs[n - 1].a = static_cast<float>((r_a * cos_nt + r_b * sin_nt) / E1_norm);
                coeffs[n - 1].b = static_cast<float>((-r_a * sin_nt + r_b * cos_nt) / E1_norm);
                coeffs[n - 1].c = static_cast<float>((r_c * cos_nt + r_d * sin_nt) / E1_norm);
                coeffs[n - 1].d = static_cast<float>((-r_c * sin_nt + r_d * cos_nt) / E1_norm);
            }
        }
    }

    return coeffs;
}

std::vector<float> DifferentialShapeAnalyzer::reconstruct_contour_from_efd(
    float a0, float c0,
    const std::vector<HarmonicCoeff2D>& coeffs,
    size_t num_output_points
) {
    std::vector<float> out_xy(num_output_points * 2, 0.0f);
    const int32_t N_harm = static_cast<int32_t>(coeffs.size());
    if (N_harm <= 0 || num_output_points == 0) return out_xy;

    for (size_t k = 0; k < num_output_points; ++k) {
        const double phase_base = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(num_output_points);
        double x = a0;
        double y = c0;
        for (int32_t n = 1; n <= N_harm; ++n) {
            const double angle = n * phase_base;
            const double c_ang = std::cos(angle);
            const double s_ang = std::sin(angle);
            const auto& h = coeffs[n - 1];
            x += h.a * c_ang + h.b * s_ang;
            y += h.c * c_ang + h.d * s_ang;
        }
        out_xy[k * 2 + 0] = static_cast<float>(x);
        out_xy[k * 2 + 1] = static_cast<float>(y);
    }
    return out_xy;
}

} // namespace stv::imaging::geometry
