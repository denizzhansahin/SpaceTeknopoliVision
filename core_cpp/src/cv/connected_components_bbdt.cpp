#include "stv/cv/connected_components_bbdt.hpp"

#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_map>

namespace stv::cv {

namespace {

class DisjointSet {
public:
    explicit DisjointSet(int32_t max_elements) : parent(max_elements) {
        for (int32_t i = 0; i < max_elements; ++i) {
            parent[i] = i;
        }
    }

    int32_t find(int32_t i) {
        int32_t root = i;
        while (root != parent[root]) {
            root = parent[root];
        }
        // Path compression
        int32_t curr = i;
        while (curr != root) {
            int32_t next = parent[curr];
            parent[curr] = root;
            curr = next;
        }
        return root;
    }

    void union_sets(int32_t i, int32_t j) {
        int32_t root_i = find(i);
        int32_t root_j = find(j);
        if (root_i != root_j) {
            if (root_i < root_j) {
                parent[root_j] = root_i;
            } else {
                parent[root_i] = root_j;
            }
        }
    }

private:
    std::vector<int32_t> parent;
};

struct RawAccumulator {
    int64_t count{0};
    int64_t sum_x{0};
    int64_t sum_y{0};
    int32_t min_x{9999999};
    int32_t min_y{9999999};
    int32_t max_x{-1};
    int32_t max_y{-1};
};

} // namespace

int32_t connected_components_with_moments(
    const uint8_t* binary_mask, int32_t* labels_out, int32_t w, int32_t h,
    std::vector<ComponentStats>& stats_out, int64_t min_area_filter
) {
    stats_out.clear();
    if (!binary_mask || !labels_out || w <= 0 || h <= 0) return 0;

    const int32_t total = w * h;
    std::fill(labels_out, labels_out + total, 0);

    // Pass 1: Initial provisional labeling with 8-connectivity
    DisjointSet ds(total / 2 + 100);
    int32_t next_label = 1;

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t idx = y * w + x;
            if (binary_mask[idx] == 0) continue;

            // Check 8-connected causal neighbors:
            // (y-1, x-1), (y-1, x), (y-1, x+1), (y, x-1)
            int32_t neighbors[4] = {0, 0, 0, 0};
            int32_t count = 0;

            if (y > 0) {
                if (x > 0 && labels_out[(y - 1) * w + (x - 1)] > 0) {
                    neighbors[count++] = labels_out[(y - 1) * w + (x - 1)];
                }
                if (labels_out[(y - 1) * w + x] > 0) {
                    neighbors[count++] = labels_out[(y - 1) * w + x];
                }
                if (x + 1 < w && labels_out[(y - 1) * w + (x + 1)] > 0) {
                    neighbors[count++] = labels_out[(y - 1) * w + (x + 1)];
                }
            }
            if (x > 0 && labels_out[y * w + (x - 1)] > 0) {
                neighbors[count++] = labels_out[y * w + (x - 1)];
            }

            if (count == 0) {
                labels_out[idx] = next_label++;
            } else {
                int32_t min_lbl = neighbors[0];
                for (int32_t i = 1; i < count; ++i) {
                    min_lbl = std::min(min_lbl, neighbors[i]);
                }
                labels_out[idx] = min_lbl;
                for (int32_t i = 0; i < count; ++i) {
                    ds.union_sets(min_lbl, neighbors[i]);
                }
            }
        }
    }

    // Pass 2: Canonical root mapping and raw moment accumulation
    std::unordered_map<int32_t, RawAccumulator> accumulators;
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t idx = y * w + x;
            int32_t lbl = labels_out[idx];
            if (lbl > 0) {
                int32_t root = ds.find(lbl);
                labels_out[idx] = root;

                auto& acc = accumulators[root];
                acc.count++;
                acc.sum_x += x;
                acc.sum_y += y;
                acc.min_x = std::min(acc.min_x, x);
                acc.min_y = std::min(acc.min_y, y);
                acc.max_x = std::max(acc.max_x, x);
                acc.max_y = std::max(acc.max_y, y);
            }
        }
    }

    // Filter by min_area and sort deterministically by (min_y, min_x)
    std::vector<int32_t> valid_roots;
    valid_roots.reserve(accumulators.size());
    for (const auto& [root, acc] : accumulators) {
        if (acc.count >= min_area_filter) {
            valid_roots.push_back(root);
        }
    }
    std::sort(valid_roots.begin(), valid_roots.end(), [&](int32_t a, int32_t b) {
        const auto& acc_a = accumulators[a];
        const auto& acc_b = accumulators[b];
        if (acc_a.min_y != acc_b.min_y) return acc_a.min_y < acc_b.min_y;
        return acc_a.min_x < acc_b.min_x;
    });

    std::unordered_map<int32_t, int32_t> root_to_final_id;
    int32_t final_id = 1;
    for (int32_t r : valid_roots) {
        root_to_final_id[r] = final_id++;
    }

    // Remap label array
    for (int32_t i = 0; i < total; ++i) {
        int32_t lbl = labels_out[i];
        if (lbl > 0) {
            auto it = root_to_final_id.find(lbl);
            if (it != root_to_final_id.end()) {
                labels_out[i] = it->second;
            } else {
                labels_out[i] = 0; // Filtered out
            }
        }
    }

    int32_t num_components = static_cast<int32_t>(root_to_final_id.size());
    if (num_components == 0) return 0;

    stats_out.resize(num_components);

    // Initialize stats
    for (const auto& [root, fid] : root_to_final_id) {
        const auto& acc = accumulators[root];
        int32_t idx = fid - 1;
        stats_out[idx].label_id = fid;
        stats_out[idx].area = acc.count;
        stats_out[idx].bbox_x = acc.min_x;
        stats_out[idx].bbox_y = acc.min_y;
        stats_out[idx].bbox_w = acc.max_x - acc.min_x + 1;
        stats_out[idx].bbox_h = acc.max_y - acc.min_y + 1;
        stats_out[idx].centroid_x = static_cast<float>(acc.sum_x) / static_cast<float>(acc.count);
        stats_out[idx].centroid_y = static_cast<float>(acc.sum_y) / static_cast<float>(acc.count);
    }

    // Pass 3: Central moments (mu20, mu02, mu11, mu30, mu03, mu21, mu12)
    std::vector<double> mu20(num_components, 0.0);
    std::vector<double> mu02(num_components, 0.0);
    std::vector<double> mu11(num_components, 0.0);
    std::vector<double> mu30(num_components, 0.0);
    std::vector<double> mu03(num_components, 0.0);
    std::vector<double> mu21(num_components, 0.0);
    std::vector<double> mu12(num_components, 0.0);

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int32_t fid = labels_out[y * w + x];
            if (fid > 0) {
                int32_t idx = fid - 1;
                double dx = static_cast<double>(x) - stats_out[idx].centroid_x;
                double dy = static_cast<double>(y) - stats_out[idx].centroid_y;
                double dx2 = dx * dx;
                double dy2 = dy * dy;

                mu20[idx] += dx2;
                mu02[idx] += dy2;
                mu11[idx] += dx * dy;
                mu30[idx] += dx2 * dx;
                mu03[idx] += dy2 * dy;
                mu21[idx] += dx2 * dy;
                mu12[idx] += dx * dy2;
            }
        }
    }

    // Compute Inertia Tensor, Orientation, Eccentricity, and 7 Hu Invariant Moments
    for (int32_t i = 0; i < num_components; ++i) {
        double m00 = static_cast<double>(stats_out[i].area);
        double c_mu20 = mu20[i];
        double c_mu02 = mu02[i];
        double c_mu11 = mu11[i];

        // Orientation angle theta = 0.5 * atan2(2*mu11, mu20 - mu02)
        stats_out[i].orientation_rad = static_cast<float>(0.5 * std::atan2(2.0 * c_mu11, c_mu20 - c_mu02));

        // Inertia tensor eigenvalues
        double trace = (c_mu20 + c_mu02) / m00;
        double discr = std::sqrt(std::max(0.0, (c_mu20 - c_mu02) * (c_mu20 - c_mu02) + 4.0 * c_mu11 * c_mu11)) / m00;
        double lambda1 = (trace + discr) * 0.5;
        double lambda2 = (trace - discr) * 0.5;

        if (lambda1 > 1e-12) {
            stats_out[i].eccentricity = static_cast<float>(std::sqrt(std::clamp(1.0 - lambda2 / lambda1, 0.0, 1.0)));
        } else {
            stats_out[i].eccentricity = 0.0f;
        }

        // Normalized central moments: eta_{pq} = mu_{pq} / (mu_{00}^{1 + (p+q)/2})
        double norm2 = m00 * m00; // (2+0)/2 + 1 = 2
        double norm3 = std::pow(m00, 2.5); // (3+0)/2 + 1 = 2.5

        double eta20 = c_mu20 / norm2;
        double eta02 = c_mu02 / norm2;
        double eta11 = c_mu11 / norm2;
        double eta30 = mu30[i] / norm3;
        double eta03 = mu03[i] / norm3;
        double eta21 = mu21[i] / norm3;
        double eta12 = mu12[i] / norm3;

        // 7 Hu Moments
        double phi1 = eta20 + eta02;
        double phi2 = (eta20 - eta02) * (eta20 - eta02) + 4.0 * eta11 * eta11;
        double phi3 = (eta30 - 3.0 * eta12) * (eta30 - 3.0 * eta12) +
                      (3.0 * eta21 - eta03) * (3.0 * eta21 - eta03);
        double phi4 = (eta30 + eta12) * (eta30 + eta12) +
                      (eta21 + eta03) * (eta21 + eta03);
        double phi5 = (eta30 - 3.0 * eta12) * (eta30 + eta12) *
                      ((eta30 + eta12) * (eta30 + eta12) - 3.0 * (eta21 + eta03) * (eta21 + eta03)) +
                      (3.0 * eta21 - eta03) * (eta21 + eta03) *
                      (3.0 * (eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03));
        double phi6 = (eta20 - eta02) * ((eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03)) +
                      4.0 * eta11 * (eta30 + eta12) * (eta21 + eta03);
        double phi7 = (3.0 * eta21 - eta03) * (eta30 + eta12) *
                      ((eta30 + eta12) * (eta30 + eta12) - 3.0 * (eta21 + eta03) * (eta21 + eta03)) -
                      (eta30 - 3.0 * eta12) * (eta21 + eta03) *
                      (3.0 * (eta30 + eta12) * (eta30 + eta12) - (eta21 + eta03) * (eta21 + eta03));

        stats_out[i].hu_moments[0] = static_cast<float>(phi1);
        stats_out[i].hu_moments[1] = static_cast<float>(phi2);
        stats_out[i].hu_moments[2] = static_cast<float>(phi3);
        stats_out[i].hu_moments[3] = static_cast<float>(phi4);
        stats_out[i].hu_moments[4] = static_cast<float>(phi5);
        stats_out[i].hu_moments[5] = static_cast<float>(phi6);
        stats_out[i].hu_moments[6] = static_cast<float>(phi7);
    }

    return num_components;
}

} // namespace stv::cv
