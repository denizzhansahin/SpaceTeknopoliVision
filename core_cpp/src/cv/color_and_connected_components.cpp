#include "stv/cv/color_and_connected_components.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>

namespace stv::cv {

namespace {

float srgb_to_linear(float c) {
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float lab_f(float t) {
    const float delta = 6.0f / 29.0f;
    const float delta_cubed = delta * delta * delta;
    if (t > delta_cubed) {
        return std::cbrt(t);
    }
    return (t / (3.0f * delta * delta)) + (4.0f / 29.0f);
}

struct DisjointSet {
    std::vector<int> parent;

    DisjointSet() {
        parent.push_back(0); // 0 index unused
    }

    int add_element() {
        int idx = static_cast<int>(parent.size());
        parent.push_back(idx);
        return idx;
    }

    int find_root(int i) {
        int root = i;
        while (parent[root] != root) {
            root = parent[root];
        }
        // Path compression
        int curr = i;
        while (curr != root) {
            int next = parent[curr];
            parent[curr] = root;
            curr = next;
        }
        return root;
    }

    void union_set(int i, int j) {
        int root_i = find_root(i);
        int root_j = find_root(j);
        if (root_i != root_j) {
            if (root_i < root_j) {
                parent[root_j] = root_i;
            } else {
                parent[root_i] = root_j;
            }
        }
    }
};

} // anonymous namespace

void rgb_to_cielab(const float* rgb, float* lab, int width, int height) {
    if (!rgb || !lab || width <= 0 || height <= 0) return;

    // D65 reference white point
    const float Xn = 0.95047f;
    const float Yn = 1.00000f;
    const float Zn = 1.08883f;

    size_t total_pixels = static_cast<size_t>(width * height);

    for (size_t i = 0; i < total_pixels; ++i) {
        float r = std::clamp(rgb[i * 3 + 0], 0.0f, 1.0f);
        float g = std::clamp(rgb[i * 3 + 1], 0.0f, 1.0f);
        float b = std::clamp(rgb[i * 3 + 2], 0.0f, 1.0f);

        float r_lin = srgb_to_linear(r);
        float g_lin = srgb_to_linear(g);
        float b_lin = srgb_to_linear(b);

        // Convert to XYZ
        float X = 0.4124564f * r_lin + 0.3575761f * g_lin + 0.1804375f * b_lin;
        float Y = 0.2126729f * r_lin + 0.7151522f * g_lin + 0.0721750f * b_lin;
        float Z = 0.0193339f * r_lin + 0.1191920f * g_lin + 0.9503041f * b_lin;

        float fx = lab_f(X / Xn);
        float fy = lab_f(Y / Yn);
        float fz = lab_f(Z / Zn);

        float L = 116.0f * fy - 16.0f;
        float a = 500.0f * (fx - fy);
        float b_val = 200.0f * (fy - fz);

        lab[i * 3 + 0] = L;
        lab[i * 3 + 1] = a;
        lab[i * 3 + 2] = b_val;
    }
}

float compute_delta_e_cielab(float L1, float a1, float b1,
                             float L2, float a2, float b2) {
    float dL = L1 - L2;
    float da = a1 - a2;
    float db = b1 - b2;
    return std::sqrt(dL * dL + da * da + db * db);
}

void rgb_to_hsv(const float* rgb, float* hsv, int width, int height) {
    if (!rgb || !hsv || width <= 0 || height <= 0) return;

    size_t total_pixels = static_cast<size_t>(width * height);

    for (size_t i = 0; i < total_pixels; ++i) {
        float r = std::clamp(rgb[i * 3 + 0], 0.0f, 1.0f);
        float g = std::clamp(rgb[i * 3 + 1], 0.0f, 1.0f);
        float b = std::clamp(rgb[i * 3 + 2], 0.0f, 1.0f);

        float c_max = std::max({r, g, b});
        float c_min = std::min({r, g, b});
        float delta = c_max - c_min;

        float H = 0.0f;
        float S = (c_max > 1e-7f) ? (delta / c_max) : 0.0f;
        float V = c_max;

        if (delta > 1e-7f) {
            if (c_max == r) {
                H = 60.0f * std::fmod((g - b) / delta + 6.0f, 6.0f);
            } else if (c_max == g) {
                H = 60.0f * ((b - r) / delta + 2.0f);
            } else {
                H = 60.0f * ((r - g) / delta + 4.0f);
            }
        }

        hsv[i * 3 + 0] = H;
        hsv[i * 3 + 1] = S;
        hsv[i * 3 + 2] = V;
    }
}

void rgb_to_ycbcr(const float* rgb, float* ycbcr, int width, int height) {
    if (!rgb || !ycbcr || width <= 0 || height <= 0) return;

    size_t total_pixels = static_cast<size_t>(width * height);

    for (size_t i = 0; i < total_pixels; ++i) {
        float r = rgb[i * 3 + 0];
        float g = rgb[i * 3 + 1];
        float b = rgb[i * 3 + 2];

        float Y  =  0.299000f * r + 0.587000f * g + 0.114000f * b;
        float Cb = -0.168736f * r - 0.331264f * g + 0.500000f * b;
        float Cr =  0.500000f * r - 0.418688f * g - 0.081312f * b;

        ycbcr[i * 3 + 0] = Y;
        ycbcr[i * 3 + 1] = Cb;
        ycbcr[i * 3 + 2] = Cr;
    }
}

int connected_components(const uint8_t* binary_mask, int* labels,
                         int width, int height, bool connectivity_8) {
    if (!binary_mask || !labels || width <= 0 || height <= 0) return 0;

    std::fill(labels, labels + (width * height), 0);
    DisjointSet ds;

    // First Pass: Raster scan
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            if (binary_mask[idx] == 0) continue;

            int neighbors[4];
            int n_count = 0;

            // Prior neighbors in raster scan:
            // Top neighbor (y-1, x)
            if (y > 0 && labels[(y - 1) * width + x] > 0) {
                neighbors[n_count++] = labels[(y - 1) * width + x];
            }
            // Left neighbor (y, x-1)
            if (x > 0 && labels[y * width + (x - 1)] > 0) {
                neighbors[n_count++] = labels[y * width + (x - 1)];
            }

            if (connectivity_8) {
                // Top-Left (y-1, x-1)
                if (y > 0 && x > 0 && labels[(y - 1) * width + (x - 1)] > 0) {
                    neighbors[n_count++] = labels[(y - 1) * width + (x - 1)];
                }
                // Top-Right (y-1, x+1)
                if (y > 0 && x + 1 < width && labels[(y - 1) * width + (x + 1)] > 0) {
                    neighbors[n_count++] = labels[(y - 1) * width + (x + 1)];
                }
            }

            if (n_count == 0) {
                int new_lbl = ds.add_element();
                labels[idx] = new_lbl;
            } else {
                int min_lbl = neighbors[0];
                for (int k = 1; k < n_count; ++k) {
                    min_lbl = std::min(min_lbl, neighbors[k]);
                }
                labels[idx] = min_lbl;

                for (int k = 0; k < n_count; ++k) {
                    ds.union_set(min_lbl, neighbors[k]);
                }
            }
        }
    }

    // Second Pass: Canonical root assignment & compaction
    int total_raw_labels = static_cast<int>(ds.parent.size()) - 1;
    std::vector<int> label_remap(total_raw_labels + 1, 0);
    int active_components = 0;

    for (int i = 1; i <= total_raw_labels; ++i) {
        int root = ds.find_root(i);
        if (label_remap[root] == 0) {
            label_remap[root] = ++active_components;
        }
        label_remap[i] = label_remap[root];
    }

    size_t total_pixels = static_cast<size_t>(width * height);
    for (size_t i = 0; i < total_pixels; ++i) {
        if (labels[i] > 0) {
            labels[i] = label_remap[labels[i]];
        }
    }

    return active_components;
}

std::vector<RegionProperties> extract_region_properties(const int* labels,
                                                       int width, int height,
                                                       int num_labels) {
    std::vector<RegionProperties> props(num_labels);
    if (!labels || width <= 0 || height <= 0 || num_labels <= 0) return props;

    std::vector<double> sum_x(num_labels + 1, 0.0);
    std::vector<double> sum_y(num_labels + 1, 0.0);
    std::vector<double> sum_xx(num_labels + 1, 0.0);
    std::vector<double> sum_yy(num_labels + 1, 0.0);
    std::vector<double> sum_xy(num_labels + 1, 0.0);

    for (int i = 0; i < num_labels; ++i) {
        props[i].label = i + 1;
        props[i].min_x = width;
        props[i].min_y = height;
        props[i].max_x = -1;
        props[i].max_y = -1;
        props[i].area = 0;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int lbl = labels[y * width + x];
            if (lbl <= 0 || lbl > num_labels) continue;

            int idx = lbl - 1;
            props[idx].area += 1;
            props[idx].min_x = std::min(props[idx].min_x, x);
            props[idx].min_y = std::min(props[idx].min_y, y);
            props[idx].max_x = std::max(props[idx].max_x, x);
            props[idx].max_y = std::max(props[idx].max_y, y);

            double fx = static_cast<double>(x);
            double fy = static_cast<double>(y);
            sum_x[lbl] += fx;
            sum_y[lbl] += fy;
            sum_xx[lbl] += fx * fx;
            sum_yy[lbl] += fy * fy;
            sum_xy[lbl] += fx * fy;
        }
    }

    for (int i = 0; i < num_labels; ++i) {
        int lbl = i + 1;
        if (props[i].area > 0) {
            double a = static_cast<double>(props[i].area);
            double cx = sum_x[lbl] / a;
            double cy = sum_y[lbl] / a;

            props[i].centroid_x = static_cast<float>(cx);
            props[i].centroid_y = static_cast<float>(cy);

            double mu20 = sum_xx[lbl] / a - cx * cx;
            double mu02 = sum_yy[lbl] / a - cy * cy;
            double mu11 = sum_xy[lbl] / a - cx * cy;

            props[i].orientation = static_cast<float>(0.5 * std::atan2(2.0 * mu11, mu20 - mu02));
        }
    }

    return props;
}

} // namespace stv::cv
