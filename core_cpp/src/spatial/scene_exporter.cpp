// core_cpp/src/spatial/scene_exporter.cpp
#include "stv/spatial/scene_exporter.hpp"
#include <unordered_map>
#include <tuple>
#include <cstring>

namespace stv::spatial {

namespace {

struct VoxelKey {
    int32_t x;
    int32_t y;
    int32_t z;

    bool operator==(const VoxelKey& other) const noexcept {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        // Boost-style hash combine
        size_t h = std::hash<int32_t>{}(k.x);
        h ^= std::hash<int32_t>{}(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int32_t>{}(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

} // namespace

void SceneExporter::downsample(float voxel_size_m) {
    if (voxel_size_m <= 1e-4f || points_.empty()) {
        return;
    }

    struct VoxelAccumulator {
        double sum_x{0.0};
        double sum_y{0.0};
        double sum_z{0.0};
        double sum_nx{0.0};
        double sum_ny{0.0};
        double sum_nz{0.0};
        uint32_t sum_r{0};
        uint32_t sum_g{0};
        uint32_t sum_b{0};
        double sum_weight{0.0};
        uint32_t entity_id{0};
        uint32_t count{0};
    };

    std::unordered_map<VoxelKey, VoxelAccumulator, VoxelHash> grid;
    grid.reserve(points_.size());

    float inv_v = 1.0f / voxel_size_m;
    for (const auto& pt : points_) {
        VoxelKey k{
            static_cast<int32_t>(std::floor(pt.x * inv_v)),
            static_cast<int32_t>(std::floor(pt.y * inv_v)),
            static_cast<int32_t>(std::floor(pt.z * inv_v))
        };

        auto& acc = grid[k];
        double w = std::max(0.01f, pt.weight);
        acc.sum_x += pt.x * w;
        acc.sum_y += pt.y * w;
        acc.sum_z += pt.z * w;
        acc.sum_nx += pt.nx * w;
        acc.sum_ny += pt.ny * w;
        acc.sum_nz += pt.nz * w;
        acc.sum_r += pt.r;
        acc.sum_g += pt.g;
        acc.sum_b += pt.b;
        acc.sum_weight += w;
        if (pt.entity_id != 0) acc.entity_id = pt.entity_id;
        acc.count++;
    }

    std::vector<ScenePoint> downsampled;
    downsampled.reserve(grid.size());

    for (const auto& [key, acc] : grid) {
        if (acc.count == 0) continue;
        double inv_w = 1.0 / acc.sum_weight;
        float nx = static_cast<float>(acc.sum_nx * inv_w);
        float ny = static_cast<float>(acc.sum_ny * inv_w);
        float nz = static_cast<float>(acc.sum_nz * inv_w);
        float n_norm = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (n_norm > 1e-6f) {
            nx /= n_norm;
            ny /= n_norm;
            nz /= n_norm;
        } else {
            nx = 0.0f; ny = 0.0f; nz = 1.0f;
        }

        downsampled.push_back(ScenePoint{
            .x = static_cast<float>(acc.sum_x * inv_w),
            .y = static_cast<float>(acc.sum_y * inv_w),
            .z = static_cast<float>(acc.sum_z * inv_w),
            .nx = nx,
            .ny = ny,
            .nz = nz,
            .r = static_cast<uint8_t>(acc.sum_r / acc.count),
            .g = static_cast<uint8_t>(acc.sum_g / acc.count),
            .b = static_cast<uint8_t>(acc.sum_b / acc.count),
            .entity_id = acc.entity_id,
            .weight = static_cast<float>(acc.sum_weight / acc.count)
        });
    }

    points_ = std::move(downsampled);
}

void SceneExporter::cap_points(size_t max_points) {
    if (points_.size() > max_points && max_points > 0) {
        points_.resize(max_points);
    }
}

bool SceneExporter::export_ply(std::ostream& os, const SceneExportOptions& options) const {
    if (!os.good()) return false;

    // Apply options copy
    std::vector<ScenePoint> pts = points_;
    if (options.downsample_voxel_m > 1e-4f) {
        SceneExporter tmp;
        tmp.points_ = std::move(pts);
        tmp.downsample(options.downsample_voxel_m);
        pts = std::move(tmp.points_);
    }
    if (options.max_points > 0 && pts.size() > options.max_points) {
        pts.resize(options.max_points);
    }

    size_t count = pts.size();

    // Write PLY Header
    os << "ply\n";
    if (options.binary) {
        os << "format binary_little_endian 1.0\n";
    } else {
        os << "format ascii 1.0\n";
    }
    os << "comment " << options.comment << "\n";
    os << "element vertex " << count << "\n";
    os << "property float x\n";
    os << "property float y\n";
    os << "property float z\n";

    if (options.include_normals) {
        os << "property float nx\n";
        os << "property float ny\n";
        os << "property float nz\n";
    }
    if (options.include_colors) {
        os << "property uchar red\n";
        os << "property uchar green\n";
        os << "property uchar blue\n";
    }
    os << "property uint entity_id\n";
    os << "property float weight\n";
    os << "end_header\n";

    if (!options.binary) {
        for (const auto& p : pts) {
            os << p.x << " " << p.y << " " << p.z;
            if (options.include_normals) {
                os << " " << p.nx << " " << p.ny << " " << p.nz;
            }
            if (options.include_colors) {
                os << " " << static_cast<int>(p.r)
                   << " " << static_cast<int>(p.g)
                   << " " << static_cast<int>(p.b);
            }
            os << " " << p.entity_id << " " << p.weight << "\n";
        }
    } else {
        for (const auto& p : pts) {
            os.write(reinterpret_cast<const char*>(&p.x), sizeof(float));
            os.write(reinterpret_cast<const char*>(&p.y), sizeof(float));
            os.write(reinterpret_cast<const char*>(&p.z), sizeof(float));

            if (options.include_normals) {
                os.write(reinterpret_cast<const char*>(&p.nx), sizeof(float));
                os.write(reinterpret_cast<const char*>(&p.ny), sizeof(float));
                os.write(reinterpret_cast<const char*>(&p.nz), sizeof(float));
            }
            if (options.include_colors) {
                os.write(reinterpret_cast<const char*>(&p.r), sizeof(uint8_t));
                os.write(reinterpret_cast<const char*>(&p.g), sizeof(uint8_t));
                os.write(reinterpret_cast<const char*>(&p.b), sizeof(uint8_t));
            }
            os.write(reinterpret_cast<const char*>(&p.entity_id), sizeof(uint32_t));
            os.write(reinterpret_cast<const char*>(&p.weight), sizeof(float));
        }
    }

    return os.good();
}

bool SceneExporter::export_ply_file(const std::string& filepath, const SceneExportOptions& options) const {
    std::ios_base::openmode mode = std::ios::out;
    if (options.binary) {
        mode |= std::ios::binary;
    }
    std::ofstream ofs(filepath, mode);
    if (!ofs.is_open()) return false;
    return export_ply(ofs, options);
}

} // namespace stv::spatial
