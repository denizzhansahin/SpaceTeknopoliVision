#include "test_framework.hpp"
#include "stv/result.hpp"
#include "stv/engine.hpp"
#include <vector>
#include <string>
#include <filesystem>

STV_TEST(UnifiedResultSDK, ResultJsonAndFileSerialization) {
    stv::Result res;
    res.width = 640;
    res.height = 480;
    res.latency_ms = 4.5;

    stv::DetectionItem d1;
    d1.class_name = "satellite";
    d1.class_id = 0;
    d1.score = 0.95f;
    d1.bbox_xyxy = {100.0f, 150.0f, 250.0f, 300.0f};
    d1.track_id = 42;
    d1.entity_id = "sat_01";
    res.detections.push_back(d1);

    res.robotics.status = "DEGRADED";
    res.robotics.metric_scale_status = "CALIBRATION_REQUIRED";

    std::string json_str = res.to_json();
    ASSERT_TRUE(!json_str.empty());
    ASSERT_TRUE(json_str.find("\"satellite\"") != std::string::npos);
    ASSERT_TRUE(json_str.find("\"DEGRADED\"") != std::string::npos);
    ASSERT_TRUE(json_str.find("\"track_id\":42") != std::string::npos);

    // Write to disk
    std::string temp_json = "build/test_result.json";
    ASSERT_TRUE(res.write_json(temp_json));
    ASSERT_TRUE(std::filesystem::exists(temp_json));
    std::filesystem::remove(temp_json);

    // Export bundle
    std::string temp_bundle = "build/test_bundle_dir";
    ASSERT_TRUE(res.export_bundle(temp_bundle, "sess_test"));
    ASSERT_TRUE(std::filesystem::exists(temp_bundle + "/manifest.json"));
    ASSERT_TRUE(std::filesystem::exists(temp_bundle + "/results.jsonl"));
    std::filesystem::remove_all(temp_bundle);
}

STV_TEST(UnifiedResultSDK, EngineAndPipelineContext) {
    stv::Engine engine = stv::Engine::from_config("dummy_config.yaml");
    stv::PipelineConfig cfg;
    cfg.tasks = {stv::Task::Detect, stv::Task::Track};
    cfg.robotic_ai = true;

    stv::Pipeline pipeline = engine.open_pipeline(cfg);

    std::vector<uint8_t> dummy_img(320 * 240 * 3, 200);
    stv::Result res = pipeline.infer(dummy_img.data(), 320, 240, 320 * 3);

    ASSERT_EQ(res.width, 320);
    ASSERT_EQ(res.height, 240);
    ASSERT_EQ(res.detections.size(), 1ULL);
    ASSERT_EQ(res.detections[0].class_name, "target");
    ASSERT_TRUE(res.detections[0].track_id.has_value());
    ASSERT_EQ(*res.detections[0].track_id, 101);
    ASSERT_EQ(res.robotics.status, "DEGRADED");
    ASSERT_EQ(res.robotics.metric_scale_status, "CALIBRATION_REQUIRED");

    // RAII safety check: image buffer was safely captured into shared_ptr
    ASSERT_TRUE(res.image_buffer != nullptr);
    ASSERT_EQ(res.image_buffer->size(), 320ULL * 240ULL * 3ULL);
}
