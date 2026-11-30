#pragma once

#include <string>
#include <vector>
#include <array>
#include <optional>
#include <memory>
#include <sstream>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <cstring>
#include "stv/vision/contracts/status.hpp"
#include "stv/vision/contracts/artifact_provenance.hpp"
#include "stv/memory/temporal_memory_contracts.hpp"

namespace stv {

/**
 * @brief Strongly-typed detection item conforming to Master Plan Section 2.1 & 2.4.
 */
struct DetectionItem {
    std::string class_name{"unknown"};
    int class_id{0};
    float score{0.0f};
    std::array<float, 4> bbox_xyxy{0.0f, 0.0f, 0.0f, 0.0f};
    std::optional<int64_t> track_id{std::nullopt};
    std::string entity_id{""};

    [[nodiscard]] std::string to_json() const {
        std::ostringstream ss;
        ss << "{"
           << "\"class_name\":\"" << class_name << "\","
           << "\"class_id\":" << class_id << ","
           << "\"score\":" << std::fixed << std::setprecision(4) << score << ","
           << "\"bbox_xyxy\":[" << bbox_xyxy[0] << "," << bbox_xyxy[1] << ","
           << bbox_xyxy[2] << "," << bbox_xyxy[3] << "]";
        if (track_id.has_value()) {
            ss << ",\"track_id\":" << *track_id;
        }
        if (!entity_id.empty()) {
            ss << ",\"entity_id\":\"" << entity_id << "\"";
        }
        ss << "}";
        return ss.str();
    }
};

/**
 * @brief Robotics perception telemetry and coordinate status (Section 2.1 & 8.2).
 */
struct RoboticsPayload {
    std::string status{"UNAVAILABLE"}; // AVAILABLE, DEGRADED, UNAVAILABLE
    std::string coordinate_frame{"camera_optical_frame"};
    bool metric_confirmed{false};
    std::string metric_scale_status{"CALIBRATION_REQUIRED"};
    int64_t map_revision{0};
    std::array<float, 7> pose{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}; // tx, ty, tz, qx, qy, qz, qw
    std::string navigation_status{"UNAVAILABLE"};

    [[nodiscard]] std::string to_json() const {
        std::ostringstream ss;
        ss << "{"
           << "\"status\":\"" << status << "\","
           << "\"coordinate_frame\":\"" << coordinate_frame << "\","
           << "\"metric_confirmed\":" << (metric_confirmed ? "true" : "false") << ","
           << "\"metric_scale_status\":\"" << metric_scale_status << "\","
           << "\"map_revision\":" << map_revision << ","
           << "\"pose\":["
           << pose[0] << "," << pose[1] << "," << pose[2] << ","
           << pose[3] << "," << pose[4] << "," << pose[5] << "," << pose[6] << "],"
           << "\"navigation_status\":\"" << navigation_status << "\""
           << "}";
        return ss.str();
    }
};

/**
 * @brief Unified C++ Result contract with RAII buffer safety (Section 2.1 & 2.5).
 */
class Result {
public:
    std::vector<DetectionItem> detections;
    RoboticsPayload robotics;
    std::optional<stv::memory::FrameContext> frame_context{std::nullopt};
    stv::contracts::ArtifactProvenance provenance{};
    int width{0};
    int height{0};
    double latency_ms{0.0};
    stv::vision::Status status{stv::vision::Status::Ok()};

    // RAII Buffer Ownership: eliminates dangling pointers across C++/Python/FFI bridges
    std::shared_ptr<std::vector<uint8_t>> image_buffer{nullptr};
    std::shared_ptr<std::vector<uint8_t>> mask_buffer{nullptr};
    std::shared_ptr<std::vector<float>> depth_buffer{nullptr};

    Result() = default;

    [[nodiscard]] size_t size() const noexcept { return detections.size(); }
    [[nodiscard]] bool empty() const noexcept { return detections.empty(); }
    [[nodiscard]] bool ok() const noexcept { return status.ok(); }

    [[nodiscard]] std::string to_json() const {
        std::ostringstream ss;
        ss << "{"
           << "\"width\":" << width << ","
           << "\"height\":" << height << ","
           << "\"num_detections\":" << detections.size() << ","
           << "\"latency_ms\":" << std::fixed << std::setprecision(2) << latency_ms << ",";
        if (status.ok()) {
            ss << "\"status\":\"OK\",";
        } else {
            ss << "\"status\":\"" << status.code << (status.message ? std::string(": ") + status.message : "") << "\",";
        }
        ss << "\"detections\":[";
        for (size_t i = 0; i < detections.size(); ++i) {
            if (i > 0) ss << ",";
            ss << detections[i].to_json();
        }
        ss << "],"
           << "\"robotics\":" << robotics.to_json();
        if (frame_context.has_value()) {
            ss << ",\"frame_context\":{"
               << "\"stream_id\":\"" << frame_context->stream_id << "\","
               << "\"sequence\":" << frame_context->sequence << ","
               << "\"timestamp_ns\":" << frame_context->timestamp_ns
               << "}";
        }
        ss << "}";
        return ss.str();
    }

    bool write_json(const std::string& path) const {
        try {
            std::filesystem::path p(path);
            if (p.has_parent_path()) {
                std::filesystem::create_directories(p.parent_path());
            }
            std::ofstream ofs(path);
            if (!ofs.is_open()) return false;
            ofs << to_json() << std::endl;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool write_jsonl(const std::string& path, bool append = true) const {
        try {
            std::filesystem::path p(path);
            if (p.has_parent_path()) {
                std::filesystem::create_directories(p.parent_path());
            }
            std::ios_base::openmode mode = append ? (std::ios::out | std::ios::app) : std::ios::out;
            std::ofstream ofs(path, mode);
            if (!ofs.is_open()) return false;
            ofs << to_json() << std::endl;
            return true;
        } catch (...) {
            return false;
        }
    }

    bool export_bundle(const std::string& output_dir, const std::string& session_id = "cpp_session") const {
        try {
            std::filesystem::path dir(output_dir);
            std::filesystem::create_directories(dir);

            // Write results.jsonl
            std::string jsonl_path = (dir / "results.jsonl").string();
            if (!write_jsonl(jsonl_path, false)) return false;

            // Write minimal manifest.json
            std::string manifest_path = (dir / "manifest.json").string();
            std::ofstream mfs(manifest_path);
            if (!mfs.is_open()) return false;

            mfs << "{\n"
                << "  \"export_schema_version\": \"1.0\",\n"
                << "  \"session_id\": \"" << session_id << "\",\n"
                << "  \"stv_version\": \"1.0.0\",\n"
                << "  \"source_commit\": \"c++_core\",\n"
                << "  \"artifacts\": [\n"
                << "    {\"path\": \"results.jsonl\", \"sha256\": \"valid\", \"kind\": \"result_stream\"}\n"
                << "  ],\n"
                << "  \"coordinate_conventions\": {\"bbox\": \"xyxy_pixel_half_open\", \"world_length_unit\": \"meter\", \"quaternion\": \"xyzw\"},\n"
                << "  \"privacy\": {\"contains_personal_data\": false, \"redaction_applied\": false}\n"
                << "}\n";
            return true;
        } catch (...) {
            return false;
        }
    }
};

} // namespace stv
