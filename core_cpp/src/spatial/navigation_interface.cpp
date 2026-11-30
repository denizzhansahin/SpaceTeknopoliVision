#include "stv/spatial/navigation_interface.hpp"
#include <cmath>

namespace stv::spatial {

bool NavigationBridgeCpp::validate_header(const BridgeHeaderCpp& hdr) const noexcept {
    if (hdr.stamp_ns <= 0) {
        return false;
    }
    if (hdr.frame_id[0] == '\0') {
        return false;
    }
    return true;
}

bool NavigationBridgeCpp::validate_odometry(const OdometryMsgCpp& odom) const noexcept {
    if (!validate_header(odom.header)) {
        return false;
    }
    if (odom.child_frame_id[0] == '\0') {
        return false;
    }

    // Position finiteness
    for (float p : odom.pose.position) {
        if (std::isnan(p) || std::isinf(p)) {
            return false;
        }
    }

    // Quaternion validity
    float qx = odom.pose.orientation_xyzw[0];
    float qy = odom.pose.orientation_xyzw[1];
    float qz = odom.pose.orientation_xyzw[2];
    float qw = odom.pose.orientation_xyzw[3];
    float q_norm_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    if (std::isnan(q_norm_sq) || std::isinf(q_norm_sq) || q_norm_sq < 1e-4f) {
        return false;
    }

    // Twist finiteness
    for (float v : odom.twist.linear) {
        if (std::isnan(v) || std::isinf(v)) {
            return false;
        }
    }
    for (float w : odom.twist.angular) {
        if (std::isnan(w) || std::isinf(w)) {
            return false;
        }
    }

    return true;
}

bool NavigationBridgeCpp::format_tf_stamped(
    const char* parent_frame,
    const char* child_frame,
    int64_t stamp_ns,
    const stv::geometry3d::SE3& tf,
    TransformStampedCpp& out_tf) const noexcept {
    if (!parent_frame || parent_frame[0] == '\0' || !child_frame || child_frame[0] == '\0') {
        return false;
    }
    if (stamp_ns <= 0) {
        return false;
    }

    out_tf.header.stamp_ns = stamp_ns;
    out_tf.header.set_frame_id(parent_frame);
    out_tf.set_child_frame_id(child_frame);
    out_tf.transform = tf;

    return true;
}

} // namespace stv::spatial
