#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <utility>

namespace stv::spatial {

enum class NodeTypeCpp : uint8_t {
    PLACE = 0,
    ROOM = 1,
    PASSAGE = 2,
    SURFACE = 3,
    ENTITY = 4,
    STATE = 5,
    EVENT = 6,
    LANDMARK = 7,
    MAP_REVISION = 8
};

enum class EdgeTypeCpp : uint8_t {
    CONTAINS = 0,
    INSIDE = 1,
    ADJACENT_TO = 2,
    OBSERVED_AT = 3,
    PART_OF = 4,
    SUPPORTS = 5,
    ON_TOP_OF = 6,
    NEAR = 7,
    TOUCHING = 8,
    LEFT_OF = 9,
    RIGHT_OF = 10,
    IN_FRONT_OF = 11,
    BEHIND = 12,
    ABOVE = 13,
    BELOW = 14,
    MOVED_FROM = 15,
    MOVED_TO = 16,
    SAME_ENTITY_HYPOTHESIS = 17,
    STATE_TRANSITION = 18
};

enum class ReferenceFrameCpp : uint8_t {
    CAMERA = 0,
    WORLD = 1,
    OBJECT_CENTRIC = 2,
    USER_CENTRIC = 3
};

enum class DirectionalRelationTypeCpp : uint8_t {
    NONE = 0,
    LEFT_OF = 1,
    RIGHT_OF = 2,
    IN_FRONT_OF = 3,
    BEHIND = 4,
    ALIGNED = 5
};

struct Vector3Cpp {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    constexpr Vector3Cpp() = default;
    constexpr Vector3Cpp(double px, double py, double pz) : x(px), y(py), z(pz) {}

    Vector3Cpp operator+(const Vector3Cpp& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vector3Cpp operator-(const Vector3Cpp& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vector3Cpp operator*(double s) const { return {x * s, y * s, z * s}; }

    double dot(const Vector3Cpp& o) const { return x * o.x + y * o.y + z * o.z; }
    double norm_sq() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm_sq()); }

    Vector3Cpp normalized() const {
        double n = norm();
        if (n < 1e-12) return {0.0, 0.0, 0.0};
        return {x / n, y / n, z / n};
    }
};

struct BoundingBox3DCpp {
    Vector3Cpp center{0.0, 0.0, 0.0};
    Vector3Cpp extents{1.0, 1.0, 1.0}; // dx, dy, dz (full size)

    double min_x() const { return center.x - extents.x * 0.5; }
    double max_x() const { return center.x + extents.x * 0.5; }
    double min_y() const { return center.y - extents.y * 0.5; }
    double max_y() const { return center.y + extents.y * 0.5; }
    double min_z() const { return center.z - extents.z * 0.5; }
    double max_z() const { return center.z + extents.z * 0.5; }
};

struct SupportSurfaceCpp {
    Vector3Cpp center{0.0, 0.0, 0.0};
    Vector3Cpp normal{0.0, 0.0, 1.0}; // default points upward (+Z)
    double extent_x{1.0};
    double extent_y{1.0};

    bool is_gravity_aligned(const Vector3Cpp& up_vector = {0.0, 0.0, 1.0}, double max_tilt_rad = 0.2618) const {
        Vector3Cpp n_norm = normal.normalized();
        Vector3Cpp u_norm = up_vector.normalized();
        double cos_angle = n_norm.dot(u_norm);
        return cos_angle >= std::cos(max_tilt_rad);
    }
};

struct DirectionalFrameCpp {
    ReferenceFrameCpp frame_type{ReferenceFrameCpp::CAMERA};
    Vector3Cpp origin{0.0, 0.0, 0.0};
    Vector3Cpp right{1.0, 0.0, 0.0};
    Vector3Cpp forward{0.0, 1.0, 0.0};
    Vector3Cpp up{0.0, 0.0, 1.0};

    static DirectionalFrameCpp create_camera_frame(double yaw_rad, const Vector3Cpp& cam_pos = {0.0, 0.0, 0.0}) {
        DirectionalFrameCpp df;
        df.frame_type = ReferenceFrameCpp::CAMERA;
        df.origin = cam_pos;
        // In standard camera coordinate convention rotated by yaw around Z:
        // forward: (cos(yaw), sin(yaw), 0)
        // right: (sin(yaw), -cos(yaw), 0)
        // up: (0, 0, 1)
        df.forward = {std::cos(yaw_rad), std::sin(yaw_rad), 0.0};
        df.right = {std::sin(yaw_rad), -std::cos(yaw_rad), 0.0};
        df.up = {0.0, 0.0, 1.0};
        return df;
    }

    static DirectionalFrameCpp create_world_frame() {
        DirectionalFrameCpp df;
        df.frame_type = ReferenceFrameCpp::WORLD;
        df.origin = {0.0, 0.0, 0.0};
        df.right = {1.0, 0.0, 0.0};
        df.forward = {0.0, 1.0, 0.0};
        df.up = {0.0, 0.0, 1.0};
        return df;
    }
};

struct DirectionalResultCpp {
    DirectionalRelationTypeCpp lateral{DirectionalRelationTypeCpp::NONE};
    DirectionalRelationTypeCpp longitudinal{DirectionalRelationTypeCpp::NONE};
    double lateral_proj{0.0};      // s_x = (p_A - p_B) . r_frame
    double longitudinal_proj{0.0}; // s_y = (p_A - p_B) . f_frame
    double confidence{1.0};
};

struct SupportResultCpp {
    bool supported{false};
    double vertical_gap{0.0};
    double horizontal_overlap_iou{0.0};
    double tilt_angle_rad{0.0};
    double confidence{0.0};
};

struct ContainmentResultCpp {
    bool contained{false};
    double confidence{1.0};
};

struct ProximityResultCpp {
    bool near{false};
    double distance{0.0};
    double confidence{1.0};
};

// Geometric relation operators (Zero-heap, deterministic)
DirectionalResultCpp compute_directional_relation(
    const BoundingBox3DCpp& a,
    const BoundingBox3DCpp& b,
    const DirectionalFrameCpp& frame,
    double deadband = 0.05
);

SupportResultCpp evaluate_support_relation(
    const BoundingBox3DCpp& object,
    const SupportSurfaceCpp& surface,
    double max_gap = 0.05,
    double min_iou = 0.05
);

ContainmentResultCpp evaluate_containment_2d(
    double x, double y,
    const std::vector<std::pair<double, double>>& polygon
);

ProximityResultCpp evaluate_proximity(
    const BoundingBox3DCpp& a,
    const BoundingBox3DCpp& b,
    double threshold = 1.0
);

// High performance C++ Scene Graph node & edge
struct SceneNodeCpp {
    uint32_t node_id{0};
    NodeTypeCpp node_type{NodeTypeCpp::ENTITY};
    std::string label{};
    std::string entity_id{};
    std::string room_id{};
    BoundingBox3DCpp bbox{};
    double confidence{1.0};
    bool active{true};
};

struct SceneEdgeCpp {
    uint32_t edge_id{0};
    uint32_t source_id{0};
    uint32_t target_id{0};
    EdgeTypeCpp edge_type{EdgeTypeCpp::SUPPORTS};
    ReferenceFrameCpp ref_frame{ReferenceFrameCpp::WORLD};
    double confidence{1.0};
    bool active{true};
};

class SceneGraphCpp {
public:
    uint32_t add_node(const SceneNodeCpp& node);
    uint32_t add_edge(const SceneEdgeCpp& edge);
    bool deactivate_edge(uint32_t edge_id);

    const SceneNodeCpp* get_node(uint32_t node_id) const;
    const SceneEdgeCpp* get_edge(uint32_t edge_id) const;

    std::vector<const SceneEdgeCpp*> find_edges_by_source(uint32_t source_id, bool active_only = true) const;
    std::vector<const SceneEdgeCpp*> find_edges_by_type(EdgeTypeCpp edge_type, bool active_only = true) const;

    size_t node_count() const { return nodes_.size(); }
    size_t edge_count() const { return edges_.size(); }

private:
    std::vector<SceneNodeCpp> nodes_;
    std::vector<SceneEdgeCpp> edges_;
    std::unordered_map<uint32_t, size_t> node_index_map_;
    std::unordered_map<uint32_t, size_t> edge_index_map_;
};

} // namespace stv::spatial
