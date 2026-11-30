#include "test_framework.hpp"
#include "stv/vision/tasks/perception_observation.hpp"
#include <cmath>
#include <limits>

using namespace stv::vision;

STV_TEST(SpatialPerceptionPhase4, SPAT_T006_CropAndPreprocessInverseMapping) {
    // 1920x1080 -> 640x640 letterbox
    TransformRecord tr = TransformRecord::create_letterbox(1920, 1080, 640, 640);
    ASSERT_TRUE(tr.validate().ok());

    // Original source box: [300, 180, 960, 720]
    BoundingBox<float> src_gt{300.0f, 180.0f, 960.0f, 720.0f};
    Point2D<float> p1_net = tr.source_to_net_point(src_gt.x1, src_gt.y1);
    Point2D<float> p2_net = tr.source_to_net_point(src_gt.x2, src_gt.y2);
    BoundingBox<float> box_net{p1_net.x, p1_net.y, p2_net.x, p2_net.y};

    BoundingBox<float> mapped_src{};
    SourceCropRef crop_ref{};
    FrameKey fk{};
    fk.session_id = SessionId{1};
    fk.sequence_id = 0;

    Status st = map_box_net_to_source(box_net, tr, ObservationId{101}, fk, mapped_src, crop_ref);
    ASSERT_TRUE(st.ok());
    ASSERT_TRUE(crop_ref.is_valid());
    ASSERT_FALSE(crop_ref.touches_image_border);

    // Exact round-trip < 1e-3 px
    ASSERT_NEAR(mapped_src.x1, src_gt.x1, 1e-3f);
    ASSERT_NEAR(mapped_src.y1, src_gt.y1, 1e-3f);
    ASSERT_NEAR(mapped_src.x2, src_gt.x2, 1e-3f);
    ASSERT_NEAR(mapped_src.y2, src_gt.y2, 1e-3f);

    // Border-touch detection when box reaches image boundary
    BoundingBox<float> border_net{0.0f, static_cast<float>(tr.pad_top), 120.0f, static_cast<float>(tr.pad_top) + 100.0f};
    BoundingBox<float> border_src{};
    SourceCropRef border_crop{};
    ASSERT_TRUE(map_box_net_to_source(border_net, tr, ObservationId{102}, fk, border_src, border_crop).ok());
    ASSERT_TRUE(border_crop.touches_image_border);
}

STV_TEST(SpatialPerceptionPhase4, SPAT_T007_ObservationValidationAndScaleGate) {
    RegionObservation2DView obs{};
    obs.observation_id = ObservationId{1};
    obs.model_manifest_id = ModelManifestId{1001, 1};
    obs.bbox_net = BoundingBox<float>{20.0f, 30.0f, 120.0f, 150.0f};
    obs.bbox_source = BoundingBox<float>{40.0f, 60.0f, 240.0f, 300.0f};
    obs.crop_ref.observation_id = obs.observation_id;
    obs.crop_ref.bbox_source = obs.bbox_source;
    obs.crop_ref.crop_width = 200;
    obs.crop_ref.crop_height = 240;
    obs.class_id = 3;
    obs.is_known_class = true;
    obs.confidence = 0.88f;
    obs.mask_area_px = 32000;
    obs.embedding_l2_norm = 1.0f;
    obs.scale_status = ScaleStatus::RelativeUnscaled;
    obs.has_metric_3d_centroid = false;

    ASSERT_TRUE(obs.validate().ok());

    // Claiming metric 3D centroid while scale_status == RelativeUnscaled must fail with ScaleAmbiguous
    obs.has_metric_3d_centroid = true;
    obs.centroid_camera_m = Point3D<double>{0.2, -0.1, 2.4};
    obs.centroid_covariance_m2 = Covariance3D::isotropic(0.01);
    Status scale_err = obs.validate();
    ASSERT_FALSE(scale_err.ok());
    ASSERT_EQ(scale_err.code, StatusCode::ScaleAmbiguous);

    // Enabling metric scale makes it valid
    obs.scale_status = ScaleStatus::MetricConfirmed;
    ASSERT_TRUE(obs.validate().ok());

    // Negative Z depth must fail with DepthInvalid
    obs.centroid_camera_m.z = -1.0;
    Status depth_err = obs.validate();
    ASSERT_FALSE(depth_err.ok());
    ASSERT_EQ(depth_err.code, StatusCode::DepthInvalid);
}

STV_TEST(SpatialPerceptionPhase4, UnknownClassProposalContract) {
    RegionObservation2DView unknown_obs{};
    unknown_obs.observation_id = ObservationId{77};
    unknown_obs.model_manifest_id = ModelManifestId{1001, 1};
    unknown_obs.is_known_class = false;
    unknown_obs.class_id = -1;
    unknown_obs.confidence = 0.22f;
    ASSERT_TRUE(unknown_obs.validate().ok());

    // Unknown class proposal with non-negative class_id is invalid
    unknown_obs.class_id = 2;
    ASSERT_FALSE(unknown_obs.validate().ok());

    // Capability bitmask check
    uint32_t caps = static_cast<uint32_t>(PerceptionCapabilityFlags::Detection2D) |
                    static_cast<uint32_t>(PerceptionCapabilityFlags::AppearanceEmbedding);
    ASSERT_TRUE(has_perception_capability(caps, PerceptionCapabilityFlags::Detection2D));
    ASSERT_TRUE(has_perception_capability(caps, PerceptionCapabilityFlags::AppearanceEmbedding));
    ASSERT_FALSE(has_perception_capability(caps, PerceptionCapabilityFlags::MetricDepth));
}
