#include "stv/spatial/scene_graph.hpp"
#include <algorithm>

namespace stv::spatial {

DirectionalResultCpp compute_directional_relation(
    const BoundingBox3DCpp& a,
    const BoundingBox3DCpp& b,
    const DirectionalFrameCpp& frame,
    double deadband
) {
    DirectionalResultCpp res;
    Vector3Cpp dp = a.center - b.center;

    Vector3Cpp r_norm = frame.right.normalized();
    Vector3Cpp f_norm = frame.forward.normalized();

    double sx = dp.dot(r_norm);
    double sy = dp.dot(f_norm);

    res.lateral_proj = sx;
    res.longitudinal_proj = sy;

    if (std::abs(sx) <= deadband) {
        res.lateral = DirectionalRelationTypeCpp::ALIGNED;
    } else if (sx < -deadband) {
        res.lateral = DirectionalRelationTypeCpp::LEFT_OF;
    } else {
        res.lateral = DirectionalRelationTypeCpp::RIGHT_OF;
    }

    if (std::abs(sy) <= deadband) {
        res.longitudinal = DirectionalRelationTypeCpp::ALIGNED;
    } else if (sy > deadband) {
        res.longitudinal = DirectionalRelationTypeCpp::IN_FRONT_OF;
    } else {
        res.longitudinal = DirectionalRelationTypeCpp::BEHIND;
    }

    res.confidence = 1.0;
    return res;
}

SupportResultCpp evaluate_support_relation(
    const BoundingBox3DCpp& object,
    const SupportSurfaceCpp& surface,
    double max_gap,
    double min_iou
) {
    SupportResultCpp res;
    Vector3Cpp up_vec{0.0, 0.0, 1.0};
    Vector3Cpp n_norm = surface.normal.normalized();
    double cos_tilt = n_norm.dot(up_vec);
    res.tilt_angle_rad = std::acos(std::clamp(cos_tilt, -1.0, 1.0));

    // Reject if surface is too tilted from gravity/up (e.g. > 15 degrees = 0.2618 rad)
    if (res.tilt_angle_rad > 0.2618) {
        res.supported = false;
        res.confidence = 0.0;
        return res;
    }

    double obj_bottom_z = object.min_z();
    double surf_z = surface.center.z;
    double gap = obj_bottom_z - surf_z;
    res.vertical_gap = gap;

    // Contact gap must be between -0.05m (slight penetration tolerance) and max_gap (e.g. 5cm)
    if (gap < -0.05 || gap > max_gap) {
        res.supported = false;
        res.confidence = 0.0;
        return res;
    }

    // 2D footprint horizontal bounds
    double surf_min_x = surface.center.x - surface.extent_x * 0.5;
    double surf_max_x = surface.center.x + surface.extent_x * 0.5;
    double surf_min_y = surface.center.y - surface.extent_y * 0.5;
    double surf_max_y = surface.center.y + surface.extent_y * 0.5;

    double inter_min_x = std::max(object.min_x(), surf_min_x);
    double inter_max_x = std::min(object.max_x(), surf_max_x);
    double inter_min_y = std::max(object.min_y(), surf_min_y);
    double inter_max_y = std::min(object.max_y(), surf_max_y);

    double inter_w = std::max(0.0, inter_max_x - inter_min_x);
    double inter_h = std::max(0.0, inter_max_y - inter_min_y);
    double inter_area = inter_w * inter_h;

    double obj_area = object.extents.x * object.extents.y;
    double surf_area = surface.extent_x * surface.extent_y;

    if (obj_area <= 1e-9 || surf_area <= 1e-9) {
        res.supported = false;
        return res;
    }

    double union_area = obj_area + surf_area - inter_area;
    double iou = (union_area > 1e-9) ? (inter_area / union_area) : 0.0;
    double containment_ratio = inter_area / obj_area;
    res.horizontal_overlap_iou = iou;

    // Valid if IoU is above threshold OR object footprint is substantially contained on the surface
    if (iou >= min_iou || containment_ratio >= 0.35) {
        res.supported = true;
        double gap_penalty = std::max(0.0, gap) / (max_gap > 1e-6 ? max_gap : 0.05);
        res.confidence = std::clamp(1.0 - 0.3 * gap_penalty - 0.2 * (res.tilt_angle_rad / 0.2618), 0.1, 1.0);
    } else {
        res.supported = false;
        res.confidence = 0.0;
    }

    return res;
}

ContainmentResultCpp evaluate_containment_2d(
    double x, double y,
    const std::vector<std::pair<double, double>>& polygon
) {
    ContainmentResultCpp res;
    if (polygon.size() < 3) {
        res.contained = false;
        res.confidence = 0.0;
        return res;
    }

    bool inside = false;
    size_t n = polygon.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = polygon[i].first;
        double yi = polygon[i].second;
        double xj = polygon[j].first;
        double yj = polygon[j].second;

        bool intersect = ((yi > y) != (yj > y)) &&
                         (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi);
        if (intersect) {
            inside = !inside;
        }
    }

    res.contained = inside;
    res.confidence = 1.0;
    return res;
}

ProximityResultCpp evaluate_proximity(
    const BoundingBox3DCpp& a,
    const BoundingBox3DCpp& b,
    double threshold
) {
    ProximityResultCpp res;
    Vector3Cpp dp = a.center - b.center;
    double dist = dp.norm();
    res.distance = dist;

    if (dist <= threshold) {
        res.near = true;
        res.confidence = std::clamp(1.0 - (dist / threshold) * 0.5, 0.5, 1.0);
    } else {
        res.near = false;
        res.confidence = 0.0;
    }
    return res;
}

// SceneGraphCpp implementation
uint32_t SceneGraphCpp::add_node(const SceneNodeCpp& node) {
    uint32_t nid = node.node_id;
    if (nid == 0) {
        nid = static_cast<uint32_t>(nodes_.size() + 1);
    }
    SceneNodeCpp n = node;
    n.node_id = nid;
    nodes_.push_back(n);
    node_index_map_[nid] = nodes_.size() - 1;
    return nid;
}

uint32_t SceneGraphCpp::add_edge(const SceneEdgeCpp& edge) {
    uint32_t eid = edge.edge_id;
    if (eid == 0) {
        eid = static_cast<uint32_t>(edges_.size() + 1);
    }
    SceneEdgeCpp e = edge;
    e.edge_id = eid;
    edges_.push_back(e);
    edge_index_map_[eid] = edges_.size() - 1;
    return eid;
}

bool SceneGraphCpp::deactivate_edge(uint32_t edge_id) {
    auto it = edge_index_map_.find(edge_id);
    if (it != edge_index_map_.end()) {
        edges_[it->second].active = false;
        return true;
    }
    return false;
}

const SceneNodeCpp* SceneGraphCpp::get_node(uint32_t node_id) const {
    auto it = node_index_map_.find(node_id);
    if (it != node_index_map_.end()) {
        return &nodes_[it->second];
    }
    return nullptr;
}

const SceneEdgeCpp* SceneGraphCpp::get_edge(uint32_t edge_id) const {
    auto it = edge_index_map_.find(edge_id);
    if (it != edge_index_map_.end()) {
        return &edges_[it->second];
    }
    return nullptr;
}

std::vector<const SceneEdgeCpp*> SceneGraphCpp::find_edges_by_source(uint32_t source_id, bool active_only) const {
    std::vector<const SceneEdgeCpp*> res;
    for (const auto& e : edges_) {
        if (e.source_id == source_id && (!active_only || e.active)) {
            res.push_back(&e);
        }
    }
    return res;
}

std::vector<const SceneEdgeCpp*> SceneGraphCpp::find_edges_by_type(EdgeTypeCpp edge_type, bool active_only) const {
    std::vector<const SceneEdgeCpp*> res;
    for (const auto& e : edges_) {
        if (e.edge_type == edge_type && (!active_only || e.active)) {
            res.push_back(&e);
        }
    }
    return res;
}

} // namespace stv::spatial
