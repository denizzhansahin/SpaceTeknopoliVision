#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include "stv/geometry3d/se3.hpp"

namespace stv::spatial {

enum class NavTrackingStateCpp : uint8_t {
    TRACKING = 0,
    DEGRADED = 1,
    LOST = 2,
    RELOCALIZING = 3
};

enum class BridgeLifecycleCpp : uint8_t {
    UNCONFIGURED = 0,
    INACTIVE = 1,
    ACTIVE = 2,
    FINALIZED = 3
};

struct BridgeHeaderCpp {
    uint32_t seq{0};
    int64_t stamp_ns{0};
    std::array<char, 32> frame_id{};

    void set_frame_id(const char* name) noexcept {
        if (!name) {
            frame_id[0] = '\0';
            return;
        }
        size_t len = std::strlen(name);
        size_t copy_len = (len < 31) ? len : 31;
        std::memcpy(frame_id.data(), name, copy_len);
        frame_id[copy_len] = '\0';
    }

    const char* get_frame_id() const noexcept {
        return frame_id.data();
    }
};

struct PoseStampedCpp {
    BridgeHeaderCpp header;
    std::array<float, 3> position{0.0f, 0.0f, 0.0f};
    std::array<float, 4> orientation_xyzw{0.0f, 0.0f, 0.0f, 1.0f}; // x, y, z, w
    std::array<float, 36> covariance{}; // 6x6 row-major
};

struct TwistCpp {
    std::array<float, 3> linear{0.0f, 0.0f, 0.0f};
    std::array<float, 3> angular{0.0f, 0.0f, 0.0f};
};

struct OdometryMsgCpp {
    BridgeHeaderCpp header;
    std::array<char, 32> child_frame_id{};
    PoseStampedCpp pose;
    TwistCpp twist;

    void set_child_frame_id(const char* name) noexcept {
        if (!name) {
            child_frame_id[0] = '\0';
            return;
        }
        size_t len = std::strlen(name);
        size_t copy_len = (len < 31) ? len : 31;
        std::memcpy(child_frame_id.data(), name, copy_len);
        child_frame_id[copy_len] = '\0';
    }

    const char* get_child_frame_id() const noexcept {
        return child_frame_id.data();
    }
};

struct TransformStampedCpp {
    BridgeHeaderCpp header;
    std::array<char, 32> child_frame_id{};
    stv::geometry3d::SE3 transform{stv::geometry3d::SE3::identity()};

    void set_child_frame_id(const char* name) noexcept {
        if (!name) {
            child_frame_id[0] = '\0';
            return;
        }
        size_t len = std::strlen(name);
        size_t copy_len = (len < 31) ? len : 31;
        std::memcpy(child_frame_id.data(), name, copy_len);
        child_frame_id[copy_len] = '\0';
    }

    const char* get_child_frame_id() const noexcept {
        return child_frame_id.data();
    }
};

class NavigationBridgeCpp {
public:
    NavigationBridgeCpp() = default;

    void set_lifecycle(BridgeLifecycleCpp state) noexcept {
        lifecycle_ = state;
    }

    BridgeLifecycleCpp get_lifecycle() const noexcept {
        return lifecycle_;
    }

    void set_tracking_state(NavTrackingStateCpp state) noexcept {
        tracking_state_ = state;
    }

    NavTrackingStateCpp get_tracking_state() const noexcept {
        return tracking_state_;
    }

    void set_connected(bool connected) noexcept {
        is_connected_ = connected;
    }

    bool is_connected() const noexcept {
        return is_connected_;
    }

    /**
     * @brief CRITICAL SAFETY INVARIANT: "No command on invalid state".
     * Actuation or velocity command generation is STRICTLY INHIBITED unless:
     * - Bridge lifecycle is ACTIVE
     * - Tracking state is TRACKING (not LOST, not DEGRADED, not RELOCALIZING)
     * - Middleware connection is ALIVE
     */
    bool can_publish_command() const noexcept {
        if (!is_connected_) return false;
        if (lifecycle_ != BridgeLifecycleCpp::ACTIVE) return false;
        return tracking_state_ == NavTrackingStateCpp::TRACKING;
    }

    bool validate_header(const BridgeHeaderCpp& hdr) const noexcept;
    bool validate_odometry(const OdometryMsgCpp& odom) const noexcept;

    bool format_tf_stamped(
        const char* parent_frame,
        const char* child_frame,
        int64_t stamp_ns,
        const stv::geometry3d::SE3& tf,
        TransformStampedCpp& out_tf) const noexcept;

private:
    BridgeLifecycleCpp lifecycle_{BridgeLifecycleCpp::UNCONFIGURED};
    NavTrackingStateCpp tracking_state_{NavTrackingStateCpp::TRACKING};
    bool is_connected_{true};
};

} // namespace stv::spatial
