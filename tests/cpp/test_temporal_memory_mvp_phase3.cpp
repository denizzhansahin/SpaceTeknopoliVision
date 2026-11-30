// tests/cpp/test_temporal_memory_mvp_phase3.cpp
#include "test_framework.hpp"
#include "stv/memory/temporal_memory_contracts.hpp"
#include "stv/memory/temporal_feature_cache.hpp"
#include "stv/memory/temporal_state_cache.hpp"
#include "stv/memory/spatial_entity_memory.hpp"
#include "stv/memory/memory_coordinator.hpp"
#include "stv/result.hpp"

#include <cmath>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>

using namespace stv::memory;

STV_TEST(TemporalMemoryMVPPhase3, MemoryCoordinatorFullPipelineLoop) {
    MemoryBudgetConfig budget;
    budget.max_total_memory_mb = 512;
    budget.tfc_budget_mb = 256;
    budget.tsc_max_tracks = 512;
    budget.spatial_max_entities = 10000;

    auto persist = std::make_shared<InMemoryPersistenceAdapter>();
    MemoryCoordinator coordinator(budget, persist);

    // Simulate 100 consecutive frames
    for (uint64_t seq = 1; seq <= 100; ++seq) {
        FrameContext frame;
        frame.stream_id = "cam_alpha";
        frame.session_id = "flight_sess";
        frame.sequence = seq;
        frame.timestamp_ns = static_cast<int64_t>(seq) * 33'333'333LL; // ~30 FPS
        frame.width = 640;
        frame.height = 480;
        frame.model_fingerprint = "stv_nano_v1";

        // Moving box: x increases by 1 px per frame
        double cur_x = 100.0 + static_cast<double>(seq);
        std::vector<Box2D> dets = { Box2D{cur_x, 150.0, 40.0, 40.0} };

        EntityObservation obs;
        obs.observation_id = "obs_" + std::to_string(seq);
        obs.stream_id = frame.stream_id;
        obs.track_id = "trk_1";
        obs.class_label = "rover";
        obs.detector_score = 0.95;
        obs.position = Point3D{cur_x * 0.01, 1.5, 3.0, "map", frame.timestamp_ns};

        coordinator.process_frame(frame, dets, {obs});
    }

    auto tel = coordinator.telemetry();
    ASSERT_EQ(tel.stv_tsc_active_tracks, 1);
    ASSERT_EQ(tel.stv_spatial_entities, 1);
    ASSERT_EQ(persist->size(), 100);
}

STV_TEST(TemporalMemoryMVPPhase3, MemoryCoordinatorResultExportBundle) {
    std::string test_dir = "build/test_mvp_export_bundle";
    if (std::filesystem::exists(test_dir)) {
        std::filesystem::remove_all(test_dir);
    }

    stv::Result res;
    res.width = 640;
    res.height = 480;
    res.latency_ms = 4.2;

    stv::DetectionItem det;
    det.class_name = "satellite";
    det.class_id = 1;
    det.score = 0.94f;
    det.bbox_xyxy = {50.0f, 60.0f, 150.0f, 160.0f};
    det.track_id = 42;
    det.entity_id = "ent_sat_42";
    res.detections.push_back(det);

    FrameContext fc;
    fc.stream_id = "orbit_cam_0";
    fc.session_id = "orbit_sess";
    fc.sequence = 12;
    fc.timestamp_ns = 1700000000000000LL;
    res.frame_context = fc;

    std::string json_str = res.to_json();
    ASSERT_TRUE(json_str.find("\"frame_context\"") != std::string::npos);
    ASSERT_TRUE(json_str.find("\"stream_id\":\"orbit_cam_0\"") != std::string::npos);

    ASSERT_TRUE(res.export_bundle(test_dir, "orbit_session_01"));

    // Verify manifest.json and results.jsonl exist
    ASSERT_TRUE(std::filesystem::exists(test_dir + "/manifest.json"));
    ASSERT_TRUE(std::filesystem::exists(test_dir + "/results.jsonl"));

    std::ifstream ifs(test_dir + "/results.jsonl");
    ASSERT_TRUE(ifs.is_open());
    std::string line;
    std::getline(ifs, line);
    ASSERT_TRUE(!line.empty());
    ASSERT_TRUE(line.find("\"frame_context\"") != std::string::npos);
    ASSERT_TRUE(line.find("\"stream_id\":\"orbit_cam_0\"") != std::string::npos);
    ifs.close();

    std::filesystem::remove_all(test_dir);
}

STV_TEST(TemporalMemoryMVPPhase3, MemoryCoordinatorSoakStabilityLoop) {
    MemoryBudgetConfig budget;
    budget.max_total_memory_mb = 512;
    MemoryCoordinator coordinator(budget);

    // 1000 simulated iterations
    for (uint64_t seq = 1; seq <= 1000; ++seq) {
        FrameContext frame;
        frame.stream_id = "soak_stream";
        frame.session_id = "soak_sess";
        frame.sequence = seq;
        frame.timestamp_ns = static_cast<int64_t>(seq) * 33'333'333LL;
        frame.width = 640;
        frame.height = 480;

        std::vector<Box2D> dets = {
            Box2D{100.0, 100.0, 50.0, 50.0},
            Box2D{300.0, 200.0, 60.0, 60.0}
        };

        coordinator.process_frame(frame, dets);
    }

    auto tel = coordinator.telemetry();
    ASSERT_TRUE(tel.stv_tsc_active_tracks <= 2);
    ASSERT_TRUE(tel.stv_total_memory_bytes <= 512ULL * 1024ULL * 1024ULL);
}

STV_TEST(TemporalMemoryMVPPhase3, MemoryCoordinatorStreamResetAndRecovery) {
    MemoryBudgetConfig budget;
    MemoryCoordinator coordinator(budget);

    FrameContext frameA{"stream_A", "s1", 1, 1000, 640, 480, "m1", "p1"};
    std::vector<Box2D> detsA = { Box2D{10.0, 10.0, 20.0, 20.0} };
    coordinator.process_frame(frameA, detsA);

    ASSERT_EQ(coordinator.telemetry().stv_tsc_active_tracks, 1);

    // Reset stream_A
    coordinator.reset_stream("stream_A", "Camera unplugged");
    ASSERT_EQ(coordinator.telemetry().stv_tsc_active_tracks, 0);

    // Reconnect and verify recovery
    FrameContext frameA_new{"stream_A", "s2", 1, 2000, 640, 480, "m1", "p1"};
    coordinator.process_frame(frameA_new, detsA);
    ASSERT_EQ(coordinator.telemetry().stv_tsc_active_tracks, 1);
}
