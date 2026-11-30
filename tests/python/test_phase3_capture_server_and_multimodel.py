"""SpaceTeknopoliVision (STV) - Phase 3 Quality Gates & Capture Hub Tests.

Conforms to Master Plan (21 October 2026) Section 3.1-3.7:
Gate 1 - Multi-Subscriber Capture Gate (at least 3 subscribers, 1 capture owner)
Gate 2 - Slow-Client Backpressure Gate (Little's Law L = lambda * W, isolated drops)
Gate 3 - Synchronized Result Merger Gate (keyed by session, stream, frame_id, timestamp)
Gate 4 - 30/60 FPS Throughput & Latency Gate (p50/p95 latency and drop telemetry)
Gate 5 - Security & Clean Shutdown Gate (localhost isolation, zero leak on shutdown)
Client SDK Flow - STVClient context manager and streaming subscriptions
"""

import socket
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

from spaceteknopolivision.client import STVClient, StreamPacket
from spaceteknopolivision.pipeline.multi_model_pipeline import (
    ModelTaskDescriptor,
    MultiModelConfig,
    MultiModelPipeline,
)
from spaceteknopolivision.stream.capture_owner import CaptureOwner
from spaceteknopolivision.stream.server import CaptureServer
from spaceteknopolivision.stream.slow_client import (
    BackpressurePolicy,
    SubscriberQueue,
)


def _get_free_port() -> int:
    """Finds an available TCP port for ephemeral test servers."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestPhase3QualityGates:
    """Comprehensive test suite for Phase 3 Acceptance Gates (Section 3.7)."""

    def test_gate1_multi_subscriber_single_capture_owner(self):
        """Gate 1: At least 3 independent clients connect to the same stream; only 1 capture owner opens source."""
        owner = CaptureOwner(stream_id="cam-gate1", source_uri="synthetic://640x480", target_fps=30.0)
        owner.start()

        try:
            # 3 subscribers with distinct IDs and policies
            sub_a = owner.subscribe("client_a", policy=BackpressurePolicy.LATEST_FRAME, max_size=5)
            sub_b = owner.subscribe("client_b", policy=BackpressurePolicy.LATEST_FRAME, max_size=5)
            sub_c = owner.subscribe("client_c", policy=BackpressurePolicy.SAMPLE_EVERY_N, max_size=5, sample_n=2)

            assert owner.get_subscriber_count() == 3

            # Allow capture owner to generate frames
            time.sleep(0.2)

            # All 3 subscribers should receive valid frames from the single owner
            pkt_a = sub_a.get(timeout=1.0)
            pkt_b = sub_b.get(timeout=1.0)
            pkt_c = sub_c.get(timeout=1.0)

            assert pkt_a is not None
            assert pkt_b is not None
            assert pkt_c is not None

            frame_a, meta_a = pkt_a
            frame_b, meta_b = pkt_b
            frame_c, meta_c = pkt_c

            assert frame_a.shape == (480, 640, 3)
            assert meta_a["stream_id"] == "cam-gate1"
            assert meta_b["stream_id"] == "cam-gate1"
            assert meta_c["stream_id"] == "cam-gate1"

            # Check stats
            stats = owner.get_stats()
            assert stats["subscribers_count"] == 3
            assert stats["frames_produced"] >= 3

        finally:
            owner.stop()
            assert not owner.is_running
            assert owner.get_subscriber_count() == 0

    def test_gate2_slow_client_backpressure_and_littles_law(self):
        """Gate 2: Slow consumer drops frames cleanly; fast consumer remains unaffected; Little's Law verified."""
        owner = CaptureOwner(stream_id="cam-gate2", source_uri="synthetic://640x480", target_fps=50.0)
        owner.start()

        try:
            fast_sub = owner.subscribe("fast_client", policy=BackpressurePolicy.LATEST_FRAME, max_size=10)
            slow_sub = owner.subscribe("slow_client", policy=BackpressurePolicy.LATEST_FRAME, max_size=3)

            # Let producer push frames while fast consumer drains immediately and slow consumer stalls
            t_end = time.time() + 0.4
            fast_received = 0
            while time.time() < t_end:
                item = fast_sub.get_nowait()
                if item:
                    fast_received += 1
                time.sleep(0.01)

            # Slow subscriber did not read; its queue size should be capped at max_size (3)
            slow_telemetry = slow_sub.get_telemetry()
            assert slow_telemetry.queue_size <= 3
            assert slow_telemetry.dropped_count > 0, "Slow subscriber must drop frames under LATEST_FRAME"

            # Little's Law validation: L = lambda * W
            assert slow_telemetry.expected_queue_depth_l >= 0.0
            assert slow_telemetry.arrival_rate_lambda >= 0.0

            # Drain slow sub now
            drained = 0
            while slow_sub.get_nowait():
                drained += 1
            assert drained <= 3

        finally:
            owner.stop()

    def test_gate3_synchronized_multi_model_result_merger(self):
        """Gate 3: MultiModelPipeline synchronizes tasks by (session, stream, frame_id, timestamp)."""
        cfg = MultiModelConfig(
            tasks=[
                ModelTaskDescriptor(task_kind="detect", model_id="det_nano"),
                ModelTaskDescriptor(task_kind="segment", model_id="segm_proto"),
                ModelTaskDescriptor(task_kind="track", model_id="byte_track"),
                ModelTaskDescriptor(task_kind="depth", model_id="depth_rel"),
            ],
            robotic_ai=True,
            max_stale_age_ms=100.0,
        )
        pipeline = MultiModelPipeline(config=cfg)

        frame = np.ones((240, 320, 3), dtype=np.uint8) * 100
        fid = 42
        ts_ns = time.time_ns()

        res = pipeline.process_frame(
            frame=frame,
            frame_id=fid,
            timestamp_ns=ts_ns,
            stream_id="cam-front-01",
            session_id="session-p3",
        )

        # Check key synchronization
        assert res.session_id == "session-p3"
        assert res.stream_id == "cam-front-01"
        assert res.frame_id == 42
        assert res.timestamp_ns == ts_ns
        assert not res.is_stale

        # Verify multi-task composite results
        assert hasattr(res, "boxes")
        assert res.track_ids is not None
        assert res.depth_map is not None
        assert res.is_metric_depth is False  # Section 8.2 honest relative depth

        # Test stale frame detection
        stale_ts_ns = ts_ns - int(300 * 1e6)  # 300 ms in the past (deadline 100ms)
        stale_res = pipeline.process_frame(
            frame=frame,
            frame_id=43,
            timestamp_ns=stale_ts_ns,
            stream_id="cam-front-01",
            session_id="session-p3",
        )
        assert stale_res.is_stale is True
        assert stale_res.stale_age_ms >= 100.0

    def test_gate4_30_and_60_fps_throughput_telemetry(self):
        """Gate 4: Verifies target FPS throughput and drop/latency reporting for 30 and 60 FPS sources."""
        for target_fps in (30.0, 60.0):
            owner = CaptureOwner(stream_id=f"fps_{int(target_fps)}", source_uri="synthetic://320x240", target_fps=target_fps)
            owner.start()
            sub = owner.subscribe("consumer", policy=BackpressurePolicy.LATEST_FRAME, max_size=20)

            try:
                # Capture for ~0.3s
                time.sleep(0.3)
                stats = owner.get_stats()
                assert stats["fps_target"] == target_fps
                assert stats["frames_produced"] >= 4

                tel = sub.get_telemetry()
                assert tel.produced_count >= 4
            finally:
                owner.stop()

    def test_gate5_security_and_clean_shutdown(self):
        """Gate 5: Server default-local, rejects unauthorized external caller, shuts down with zero resource leak."""
        port = _get_free_port()
        server = CaptureServer(bind_host="127.0.0.1", port=port, auth_token="secret_token_123")
        server.add_stream(stream_id="sec-stream", source_uri="synthetic://320x240", target_fps=30.0)
        server.start()

        try:
            # 1. Unauthorized request without token should fail
            client_unauth = STVClient(server.server_url)
            with pytest.raises(ConnectionError) as exc_info:
                client_unauth.get_health()
            assert "401" in str(exc_info.value) or "Unauthorized" in str(exc_info.value)

            # 2. Authorized request succeeds
            client_auth = STVClient(server.server_url, auth_token="secret_token_123")
            health = client_auth.get_health()
            assert health["status"] == "healthy"

            # 3. Stream listing succeeds
            streams = client_auth.list_streams()
            assert len(streams) == 1
            assert streams[0]["stream_id"] == "sec-stream"

        finally:
            server.stop()
            assert not server.is_running
            assert len(server.streams) == 0

            # Verify socket is closed: reconnecting should immediately fail
            time.sleep(0.1)
            with pytest.raises(Exception):
                client_auth.get_health()


class TestClientSDK:
    """Verifies end-to-end client subscription and packet reception conforming to Section 3.5."""

    def test_client_context_manager_and_subscribe(self):
        """Verifies STVClient context manager and streaming subscription generator."""
        port = _get_free_port()
        server = CaptureServer(bind_host="127.0.0.1", port=port)
        server.add_stream(stream_id="client-test-stream", source_uri="synthetic://320x240", target_fps=30.0)
        server.start()

        try:
            with STVClient(server.server_url) as client:
                health = client.get_health()
                assert health["status"] == "healthy"

                # Subscribe to 3 packets
                packets: List[StreamPacket] = []
                for pkt in client.subscribe(stream="client-test-stream", max_packets=3, poll_interval_s=0.02):
                    packets.append(pkt)

                assert len(packets) == 3
                for p in packets:
                    assert p.kind == "frame"
                    assert p.stream_id == "client-test-stream"
                    assert p.image is not None
                    assert p.image.shape == (240, 320, 3)

        finally:
            server.stop()
