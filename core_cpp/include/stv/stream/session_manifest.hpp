#pragma once

#include <cstdint>
#include <cmath>
#include <algorithm>
#include "stv/vision/contracts/spatial_contracts.hpp"
#include "stv/stream/stream_capturer.hpp"

namespace stv::stream {

/**
 * Lifecycle state for a spatial capture/replay session (Planlama-19 Section 18.1 & 24 Phase 2).
 */
enum class SessionLifecycleState : uint8_t {
    Created = 0,
    Running,
    Paused,
    StoppedClean,
    IncompleteRecoverable,
    FailedIo,
    Disconnected
};

/**
 * Capability bitflags declared by a frame source.
 */
enum SourceCapabilityFlags : uint32_t {
    kSourceCapNone                = 0,
    kSourceCapSingleImage         = 1u << 0,
    kSourceCapOfflineVideo        = 1u << 1,
    kSourceCapLiveCamera          = 1u << 2,
    kSourceCapRgbdDepth           = 1u << 3,
    kSourceCapImuStream           = 1u << 4,
    kSourceCapDeterministicReplay = 1u << 5,
    kSourceCapSeekable            = 1u << 6
};

struct StreamSessionTelemetry {
    uint64_t frames_captured{0};
    uint64_t frames_dropped{0};
    uint64_t timestamp_gaps_detected{0};
    uint64_t last_sequence_id{0};
    int64_t last_capture_timestamp_ns{0};
    double last_dt_seconds{0.0};
    uint32_t disk_write_errors{0};
    SessionLifecycleState state{SessionLifecycleState::Created};
};

/**
 * Stateful adapter converting `stv::stream::StreamFrame` into `stv::vision::FramePacketHeader`
 * with explicit timestamp gap / dropped-frame accounting (SPAT-T006) and disconnect handling (SPAT-T022).
 */
class StreamPacketAdapter {
public:
    StreamPacketAdapter(
        stv::vision::SessionId session_id = stv::vision::SessionId{1},
        stv::vision::StreamId stream_id = stv::vision::StreamId{1},
        stv::vision::CalibrationId calibration_id = stv::vision::CalibrationId{1, 1},
        double nominal_fps = 30.0
    ) noexcept
        : session_id_(session_id),
          stream_id_(stream_id),
          calibration_id_(calibration_id),
          nominal_fps_(std::max(nominal_fps, 0.1)) {
        telemetry_.state = SessionLifecycleState::Running;
    }

    [[nodiscard]] stv::vision::Status ingest_frame(
        const StreamFrame& frame,
        stv::vision::FramePacketHeader& out_header
    ) noexcept {
        if (telemetry_.state == SessionLifecycleState::Disconnected) {
            return stv::vision::Status::Cancelled("Stream source is disconnected");
        }
        if (telemetry_.state == SessionLifecycleState::FailedIo) {
            return stv::vision::Status::InternalError("Session recorder failed due to I/O error");
        }
        if (frame.empty()) {
            return stv::vision::Status::InvalidArgument("StreamFrame buffer is empty");
        }

        const int64_t ts_ns = static_cast<int64_t>(std::llround(frame.timestamp_ms * 1e6));
        if (ts_ns < 0) {
            return stv::vision::Status::InvalidArgument("StreamFrame timestamp_ms cannot be negative");
        }

        uint32_t step_drops = 0;
        double dt_s = 1.0 / nominal_fps_;

        if (telemetry_.frames_captured > 0) {
            // Check sequence gap
            if (frame.frame_id > telemetry_.last_sequence_id + 1) {
                step_drops = static_cast<uint32_t>(frame.frame_id - telemetry_.last_sequence_id - 1);
            }
            // Check timestamp monotonicity & gap
            const int64_t delta_ns = ts_ns - telemetry_.last_capture_timestamp_ns;
            if (delta_ns <= 0) {
                return stv::vision::Status::InvalidArgument("Non-monotonic timestamp detected in stream");
            }
            dt_s = static_cast<double>(delta_ns) * 1e-9;
            const double nominal_dt = 1.0 / nominal_fps_;
            if (dt_s > 1.5 * nominal_dt) {
                telemetry_.timestamp_gaps_detected += 1;
                if (step_drops == 0) {
                    step_drops = static_cast<uint32_t>(std::max(1.0, std::round(dt_s / nominal_dt) - 1.0));
                }
            }
        }

        telemetry_.frames_captured += 1;
        telemetry_.frames_dropped += step_drops;
        telemetry_.last_sequence_id = frame.frame_id;
        telemetry_.last_capture_timestamp_ns = ts_ns;
        telemetry_.last_dt_seconds = dt_s;

        out_header.frame_key = stv::vision::FrameKey{
            session_id_,
            stream_id_,
            frame.frame_id,
            ts_ns
        };
        out_header.timestamp = stv::vision::Timestamp{
            ts_ns,
            ts_ns,
            ts_ns,
            0,
            stv::vision::ClockDomain::Monotonic
        };
        out_header.image_spec.width = static_cast<uint32_t>(frame.width);
        out_header.image_spec.height = static_cast<uint32_t>(frame.height);
        out_header.image_spec.channels = static_cast<uint32_t>(frame.channels);
        out_header.image_spec.format = (frame.channels == 1)
                                           ? stv::vision::PixelFormat::Gray8
                                           : stv::vision::PixelFormat::RGB8;
        out_header.image_spec.color_space = (frame.channels == 1)
                                                ? stv::vision::ColorSpace::Gray
                                                : stv::vision::ColorSpace::SRGB;
        out_header.image_spec.value_range = stv::vision::ValueRange::U8_0_255;
        out_header.image_spec.frame_id = frame.frame_id;
        out_header.image_spec.sequence_id = frame.frame_id;
        out_header.image_spec.timestamp_ns = ts_ns;

        out_header.calibration_id = calibration_id_;
        out_header.drop_count = step_drops;
        out_header.frame_quality_score = 1.0f;
        out_header.has_depth = false;
        out_header.has_imu = false;

        return out_header.validate();
    }

    void mark_disconnected() noexcept {
        telemetry_.state = SessionLifecycleState::Disconnected;
    }

    void mark_io_failure() noexcept {
        telemetry_.disk_write_errors += 1;
        telemetry_.state = SessionLifecycleState::FailedIo;
    }

    void mark_stopped_clean() noexcept {
        if (telemetry_.state == SessionLifecycleState::Running ||
            telemetry_.state == SessionLifecycleState::Paused) {
            telemetry_.state = SessionLifecycleState::StoppedClean;
        }
    }

    [[nodiscard]] const StreamSessionTelemetry& telemetry() const noexcept {
        return telemetry_;
    }

private:
    stv::vision::SessionId session_id_;
    stv::vision::StreamId stream_id_;
    stv::vision::CalibrationId calibration_id_;
    double nominal_fps_;
    StreamSessionTelemetry telemetry_{};
};

} // namespace stv::stream
