// tests/cpp/test_spatial_navigation_phase19.cpp
#include "test_framework.hpp"
#include "stv/spatial/navigation_interface.hpp"

using namespace stv::spatial;

STV_TEST(SpatialNavigationPhase19, LifecycleStateTransitions) {
    NavigationBridgeCpp bridge;

    ASSERT_EQ(static_cast<uint8_t>(bridge.get_lifecycle()), static_cast<uint8_t>(BridgeLifecycleCpp::UNCONFIGURED));

    bridge.set_lifecycle(BridgeLifecycleCpp::INACTIVE);
    ASSERT_EQ(static_cast<uint8_t>(bridge.get_lifecycle()), static_cast<uint8_t>(BridgeLifecycleCpp::INACTIVE));

    bridge.set_lifecycle(BridgeLifecycleCpp::ACTIVE);
    ASSERT_EQ(static_cast<uint8_t>(bridge.get_lifecycle()), static_cast<uint8_t>(BridgeLifecycleCpp::ACTIVE));

    bridge.set_lifecycle(BridgeLifecycleCpp::FINALIZED);
    ASSERT_EQ(static_cast<uint8_t>(bridge.get_lifecycle()), static_cast<uint8_t>(BridgeLifecycleCpp::FINALIZED));
}

STV_TEST(SpatialNavigationPhase19, NoCommandOnInvalidStateInvariant) {
    NavigationBridgeCpp bridge;

    // 1. Initial UNCONFIGURED: actuation strictly blocked
    bridge.set_tracking_state(NavTrackingStateCpp::TRACKING);
    ASSERT_FALSE(bridge.can_publish_command());

    // 2. ACTIVE and TRACKING: actuation permitted
    bridge.set_lifecycle(BridgeLifecycleCpp::ACTIVE);
    ASSERT_TRUE(bridge.can_publish_command());

    // 3. INVARIANT: LOST state immediately blocks actuation
    bridge.set_tracking_state(NavTrackingStateCpp::LOST);
    ASSERT_FALSE(bridge.can_publish_command());

    // 4. INVARIANT: DEGRADED state immediately blocks actuation
    bridge.set_tracking_state(NavTrackingStateCpp::DEGRADED);
    ASSERT_FALSE(bridge.can_publish_command());

    // 5. INVARIANT: RELOCALIZING state immediately blocks actuation
    bridge.set_tracking_state(NavTrackingStateCpp::RELOCALIZING);
    ASSERT_FALSE(bridge.can_publish_command());

    // 6. INVARIANT: Disconnected state blocks actuation even if TRACKING
    bridge.set_tracking_state(NavTrackingStateCpp::TRACKING);
    bridge.set_connected(false);
    ASSERT_FALSE(bridge.can_publish_command());

    // Reconnected
    bridge.set_connected(true);
    ASSERT_TRUE(bridge.can_publish_command());
}

STV_TEST(SpatialNavigationPhase19, HeaderAndOdometryValidation) {
    NavigationBridgeCpp bridge;

    // 1. Valid header
    BridgeHeaderCpp hdr;
    hdr.seq = 42;
    hdr.stamp_ns = 1700000000123456789LL;
    hdr.set_frame_id("odom");
    ASSERT_TRUE(bridge.validate_header(hdr));

    // 2. Invalid stamp <= 0
    BridgeHeaderCpp invalid_stamp_hdr = hdr;
    invalid_stamp_hdr.stamp_ns = 0;
    ASSERT_FALSE(bridge.validate_header(invalid_stamp_hdr));

    // 3. Invalid empty frame
    BridgeHeaderCpp empty_frame_hdr = hdr;
    empty_frame_hdr.set_frame_id("");
    ASSERT_FALSE(bridge.validate_header(empty_frame_hdr));

    // 4. Valid odometry
    OdometryMsgCpp odom;
    odom.header = hdr;
    odom.set_child_frame_id("base_link");
    odom.pose.position = {1.5f, -0.5f, 0.0f};
    odom.pose.orientation_xyzw = {0.0f, 0.0f, 0.7071f, 0.7071f};
    odom.twist.linear = {0.5f, 0.0f, 0.0f};
    odom.twist.angular = {0.0f, 0.0f, 0.1f};
    ASSERT_TRUE(bridge.validate_odometry(odom));

    // 5. Invalid NaN position in odometry
    OdometryMsgCpp nan_odom = odom;
    nan_odom.pose.position[0] = std::nanf("");
    ASSERT_FALSE(bridge.validate_odometry(nan_odom));

    // 6. Invalid zero quaternion in odometry
    OdometryMsgCpp zero_quat_odom = odom;
    zero_quat_odom.pose.orientation_xyzw = {0.0f, 0.0f, 0.0f, 0.0f};
    ASSERT_FALSE(bridge.validate_odometry(zero_quat_odom));
}

STV_TEST(SpatialNavigationPhase19, FormatTransformStamped) {
    NavigationBridgeCpp bridge;

    stv::geometry3d::SE3 tf = stv::geometry3d::SE3::identity();
    tf.t = {2.5f, 3.0f, 0.0f};

    TransformStampedCpp tf_stamped;
    bool ok = bridge.format_tf_stamped("map", "odom", 1700000000999LL, tf, tf_stamped);

    ASSERT_TRUE(ok);
    ASSERT_EQ(tf_stamped.header.stamp_ns, 1700000000999LL);
    ASSERT_EQ(std::string(tf_stamped.header.get_frame_id()), std::string("map"));
    ASSERT_EQ(std::string(tf_stamped.get_child_frame_id()), std::string("odom"));
    ASSERT_NEAR(tf_stamped.transform.t[0], 2.5f, 1e-5f);
    ASSERT_NEAR(tf_stamped.transform.t[1], 3.0f, 1e-5f);
}
