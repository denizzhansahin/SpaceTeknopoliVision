#include "stv/cv/grabcut_segmenter.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <queue>

namespace stv::cv {

namespace {

struct GaussianComponent {
    float pi{0.0f};           // Mixing weight
    float mean[3]{0.0f, 0.0f, 0.0f};
    float cov[3][3]{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    float inv_cov[3][3]{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    float log_det{0.0f};
};

struct GMMModel {
    std::vector<GaussianComponent> components;
};

// Invert 3x3 matrix and compute log determinant
bool invert_and_det_3x3(const float m[3][3], float inv[3][3], float& log_det) noexcept {
    const float c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const float c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    const float c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    const float det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if (det <= 1e-8f) {
        return false;
    }

    const float inv_det = 1.0f / det;
    inv[0][0] = c00 * inv_det;
    inv[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
    inv[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;

    inv[1][0] = c01 * inv_det;
    inv[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
    inv[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;

    inv[2][0] = c02 * inv_det;
    inv[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
    inv[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;

    log_det = std::log(det);
    return true;
}

// Fit 5-component GMM using initial quantile partitioning
void fit_gmm(
    const std::vector<int32_t>& pixel_indices,
    const uint8_t* rgb,
    int32_t num_components,
    float eps,
    GMMModel& gmm
) {
    gmm.components.resize(num_components);
    const int32_t n = static_cast<int32_t>(pixel_indices.size());
    if (n == 0) {
        for (int32_t k = 0; k < num_components; ++k) {
            gmm.components[k].pi = 1.0f / num_components;
        }
        return;
    }

    // Assign pixels to initial components by sorting along intensity (R+G+B)
    std::vector<int32_t> sorted_indices = pixel_indices;
    std::sort(sorted_indices.begin(), sorted_indices.end(), [rgb](int32_t a, int32_t b) {
        const uint8_t* pa = &rgb[a * 3];
        const uint8_t* pb = &rgb[b * 3];
        return (pa[0] + pa[1] + pa[2]) < (pb[0] + pb[1] + pb[2]);
    });

    const int32_t chunk = std::max(1, n / num_components);

    for (int32_t k = 0; k < num_components; ++k) {
        auto& comp = gmm.components[k];
        const int32_t start = k * chunk;
        const int32_t end = (k == num_components - 1) ? n : std::min(n, (k + 1) * chunk);
        const int32_t count = end - start;

        if (count <= 0) {
            comp.pi = 1e-4f;
            continue;
        }

        comp.pi = static_cast<float>(count) / static_cast<float>(n);

        double sum[3] = {0.0, 0.0, 0.0};
        for (int32_t i = start; i < end; ++i) {
            const uint8_t* p = &rgb[sorted_indices[i] * 3];
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        comp.mean[0] = static_cast<float>(sum[0] / count);
        comp.mean[1] = static_cast<float>(sum[1] / count);
        comp.mean[2] = static_cast<float>(sum[2] / count);

        double cov_sum[3][3] = {{0.0}};
        for (int32_t i = start; i < end; ++i) {
            const uint8_t* p = &rgb[sorted_indices[i] * 3];
            const double diff[3] = {
                p[0] - comp.mean[0],
                p[1] - comp.mean[1],
                p[2] - comp.mean[2]
            };
            for (int32_t r = 0; r < 3; ++r) {
                for (int32_t c = 0; c < 3; ++c) {
                    cov_sum[r][c] += diff[r] * diff[c];
                }
            }
        }

        for (int32_t r = 0; r < 3; ++r) {
            for (int32_t c = 0; c < 3; ++c) {
                comp.cov[r][c] = static_cast<float>(cov_sum[r][c] / count);
            }
            comp.cov[r][r] += eps; // Covariance regularization
        }

        if (!invert_and_det_3x3(comp.cov, comp.inv_cov, comp.log_det)) {
            comp.cov[0][0] += 1.0f;
            comp.cov[1][1] += 1.0f;
            comp.cov[2][2] += 1.0f;
            invert_and_det_3x3(comp.cov, comp.inv_cov, comp.log_det);
        }
    }
}

// Evaluate negative log-likelihood of a pixel under GMM
float evaluate_neg_log_likelihood(const GMMModel& gmm, const uint8_t* color) noexcept {
    float min_energy = 1e30f;
    for (const auto& comp : gmm.components) {
        if (comp.pi <= 1e-6f) continue;

        const float diff[3] = {
            color[0] - comp.mean[0],
            color[1] - comp.mean[1],
            color[2] - comp.mean[2]
        };

        const float mahal = diff[0] * (comp.inv_cov[0][0] * diff[0] + comp.inv_cov[0][1] * diff[1] + comp.inv_cov[0][2] * diff[2]) +
                            diff[1] * (comp.inv_cov[1][0] * diff[0] + comp.inv_cov[1][1] * diff[1] + comp.inv_cov[1][2] * diff[2]) +
                            diff[2] * (comp.inv_cov[2][0] * diff[0] + comp.inv_cov[2][1] * diff[1] + comp.inv_cov[2][2] * diff[2]);

        const float energy = -std::log(comp.pi) + 0.5f * comp.log_det + 0.5f * mahal;
        if (energy < min_energy) {
            min_energy = energy;
        }
    }
    return min_energy;
}

// Dinic's Algorithm for Grid Min-Cut / Max-Flow
struct FlowEdge {
    int32_t to;
    float cap;
    float flow;
    int32_t rev;
};

class DinicGraph {
public:
    explicit DinicGraph(int32_t n) : adj(n), level(n), ptr(n) {}

    void add_edge(int32_t from, int32_t to, float cap) {
        adj[from].push_back({to, cap, 0.0f, static_cast<int32_t>(adj[to].size())});
        adj[to].push_back({from, 0.0f, 0.0f, static_cast<int32_t>(adj[from].size()) - 1});
    }

    void add_bidirectional_edge(int32_t u, int32_t v, float cap) {
        adj[u].push_back({v, cap, 0.0f, static_cast<int32_t>(adj[v].size())});
        adj[v].push_back({u, cap, 0.0f, static_cast<int32_t>(adj[u].size()) - 1});
    }

    bool bfs(int32_t s, int32_t t) {
        std::fill(level.begin(), level.end(), -1);
        level[s] = 0;
        std::queue<int32_t> q;
        q.push(s);

        while (!q.empty()) {
            const int32_t v = q.front();
            q.pop();

            for (const auto& edge : adj[v]) {
                if (edge.cap - edge.flow > 1e-5f && level[edge.to] == -1) {
                    level[edge.to] = level[v] + 1;
                    q.push(edge.to);
                }
            }
        }
        return level[t] != -1;
    }

    float dfs(int32_t v, int32_t t, float pushed) {
        if (pushed <= 1e-5f || v == t) {
            return pushed;
        }

        for (int32_t& cid = ptr[v]; cid < static_cast<int32_t>(adj[v].size()); ++cid) {
            auto& edge = adj[v][cid];
            const int32_t trg = edge.to;

            if (level[v] + 1 != level[trg] || edge.cap - edge.flow <= 1e-5f) {
                continue;
            }

            const float tr = dfs(trg, t, std::min(pushed, edge.cap - edge.flow));
            if (tr <= 1e-5f) {
                continue;
            }

            edge.flow += tr;
            adj[trg][edge.rev].flow -= tr;
            return tr;
        }
        return 0.0f;
    }

    void max_flow(int32_t s, int32_t t) {
        while (bfs(s, t)) {
            std::fill(ptr.begin(), ptr.end(), 0);
            while (dfs(s, t, 1e9f) > 1e-5f) {}
        }
    }

    // Nodes reachable from s in residual graph belong to S-side (Foreground)
    std::vector<bool> get_reachable_from(int32_t s) {
        std::vector<bool> visited(adj.size(), false);
        std::queue<int32_t> q;
        visited[s] = true;
        q.push(s);

        while (!q.empty()) {
            const int32_t v = q.front();
            q.pop();

            for (const auto& edge : adj[v]) {
                if (edge.cap - edge.flow > 1e-5f && !visited[edge.to]) {
                    visited[edge.to] = true;
                    q.push(edge.to);
                }
            }
        }
        return visited;
    }

private:
    std::vector<std::vector<FlowEdge>> adj;
    std::vector<int32_t> level;
    std::vector<int32_t> ptr;
};

} // anonymous namespace

GrabCutResult segment_grabcut(
    const uint8_t* rgb,
    int32_t width,
    int32_t height,
    const RectROI& roi,
    const GrabCutParams& params,
    const uint8_t* initial_mask,
    ScratchArena* scratch
) {
    (void)scratch;

    if (!rgb || width <= 0 || height <= 0) {
        return {};
    }

    const int32_t total_pixels = width * height;
    std::vector<uint8_t> mask(total_pixels);

    // 1. Initialize mask
    if (initial_mask) {
        std::copy_n(initial_mask, total_pixels, mask.data());
    } else {
        const int32_t rx1 = std::clamp(roi.x, 0, width - 1);
        const int32_t ry1 = std::clamp(roi.y, 0, height - 1);
        const int32_t rx2 = std::clamp(roi.x + roi.width, 0, width);
        const int32_t ry2 = std::clamp(roi.y + roi.height, 0, height);

        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const int32_t idx = y * width + x;
                if (x >= rx1 && x < rx2 && y >= ry1 && y < ry2) {
                    mask[idx] = static_cast<uint8_t>(GrabCutMaskClass::PROBABLE_FG);
                } else {
                    mask[idx] = static_cast<uint8_t>(GrabCutMaskClass::DEFINITE_BG);
                }
            }
        }
    }

    // 2. Precompute beta for pairwise N-link smoothness
    double sum_diff = 0.0;
    int32_t num_pairs = 0;

    const int32_t dx4[4] = {1, 0, 1, -1};
    const int32_t dy4[4] = {0, 1, 1,  1};
    const float dist4[4] = {1.0f, 1.0f, 1.41421356f, 1.41421356f};

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t* p1 = &rgb[(y * width + x) * 3];
            for (int32_t d = 0; d < 4; ++d) {
                const int32_t nx = x + dx4[d];
                const int32_t ny = y + dy4[d];
                if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

                const uint8_t* p2 = &rgb[(ny * width + nx) * 3];
                const double diff2 = (p1[0] - p2[0]) * (p1[0] - p2[0]) +
                                     (p1[1] - p2[1]) * (p1[1] - p2[1]) +
                                     (p1[2] - p2[2]) * (p1[2] - p2[2]);
                sum_diff += diff2;
                num_pairs++;
            }
        }
    }

    const float beta = (num_pairs > 0 && sum_diff > 1e-5)
                       ? static_cast<float>(1.0 / (2.0 * (sum_diff / num_pairs)))
                       : 0.0f;

    // 3. Iterative Alternating Optimization
    const int32_t num_comp = std::max(1, params.num_gmm_components);
    const int32_t iters = std::max(1, params.iterations);
    const float lambda = params.lambda;
    const float infinity_cap = 1e7f;

    GMMModel bg_gmm;
    GMMModel fg_gmm;

    for (int32_t iter = 0; iter < iters; ++iter) {
        // Collect FG and BG pixels
        std::vector<int32_t> bg_pixels;
        std::vector<int32_t> fg_pixels;
        bg_pixels.reserve(total_pixels / 2);
        fg_pixels.reserve(total_pixels / 2);

        for (int32_t i = 0; i < total_pixels; ++i) {
            const auto m_class = static_cast<GrabCutMaskClass>(mask[i]);
            if (m_class == GrabCutMaskClass::DEFINITE_BG || m_class == GrabCutMaskClass::PROBABLE_BG) {
                bg_pixels.push_back(i);
            } else {
                fg_pixels.push_back(i);
            }
        }

        if (bg_pixels.empty() || fg_pixels.empty()) {
            break;
        }

        // Fit GMMs
        fit_gmm(bg_pixels, rgb, num_comp, params.margin_eps, bg_gmm);
        fit_gmm(fg_pixels, rgb, num_comp, params.margin_eps, fg_gmm);

        // Build Graph: source = total_pixels, sink = total_pixels + 1
        const int32_t source = total_pixels;
        const int32_t sink = total_pixels + 1;
        DinicGraph graph(total_pixels + 2);

        // Terminal T-links
        for (int32_t i = 0; i < total_pixels; ++i) {
            const auto m_class = static_cast<GrabCutMaskClass>(mask[i]);
            const uint8_t* p = &rgb[i * 3];

            if (m_class == GrabCutMaskClass::DEFINITE_BG) {
                graph.add_edge(source, i, 0.0f);
                graph.add_edge(i, sink, infinity_cap);
            } else if (m_class == GrabCutMaskClass::DEFINITE_FG) {
                graph.add_edge(source, i, infinity_cap);
                graph.add_edge(i, sink, 0.0f);
            } else {
                // Probable FG/BG
                const float bg_energy = evaluate_neg_log_likelihood(bg_gmm, p);
                const float fg_energy = evaluate_neg_log_likelihood(fg_gmm, p);
                graph.add_edge(source, i, bg_energy);
                graph.add_edge(i, sink, fg_energy);
            }
        }

        // Neighbor N-links
        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const int32_t u = y * width + x;
                const uint8_t* p1 = &rgb[u * 3];

                for (int32_t d = 0; d < 4; ++d) {
                    const int32_t nx = x + dx4[d];
                    const int32_t ny = y + dy4[d];
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

                    const int32_t v = ny * width + nx;
                    const uint8_t* p2 = &rgb[v * 3];

                    const float diff2 = static_cast<float>(
                        (p1[0] - p2[0]) * (p1[0] - p2[0]) +
                        (p1[1] - p2[1]) * (p1[1] - p2[1]) +
                        (p1[2] - p2[2]) * (p1[2] - p2[2])
                    );

                    const float n_weight = (lambda / dist4[d]) * std::exp(-beta * diff2);
                    graph.add_bidirectional_edge(u, v, n_weight);
                }
            }
        }

        // Solve Min-Cut
        graph.max_flow(source, sink);
        auto reachable = graph.get_reachable_from(source);

        // Update probable pixels
        for (int32_t i = 0; i < total_pixels; ++i) {
            const auto m_class = static_cast<GrabCutMaskClass>(mask[i]);
            if (m_class == GrabCutMaskClass::PROBABLE_FG || m_class == GrabCutMaskClass::PROBABLE_BG) {
                if (reachable[i]) {
                    mask[i] = static_cast<uint8_t>(GrabCutMaskClass::PROBABLE_FG);
                } else {
                    mask[i] = static_cast<uint8_t>(GrabCutMaskClass::PROBABLE_BG);
                }
            }
        }
    }

    return GrabCutResult{
        std::move(mask),
        width,
        height
    };
}

} // namespace stv::cv
