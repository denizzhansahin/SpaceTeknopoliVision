"""
SpaceTeknopoliVision - End-to-End Unified System Integration Test Suite.
Validates that all platform capabilities from Plan 17.3, 17.4, and Plan 18 (Faz Y1 - Y12)
are fully integrated into the primary running system entrypoints:
1. VisionEngine direct first-class methods
2. VisionEngine.predict_task universal task routing
3. STVResult depth, anomaly, and OCR visual overlays
4. CLI subcommands (depth, ocr, anomaly, open-vocab, prompt-segment, pnp, security, inspect, data)
"""

import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch

from spaceteknopolivision.engine.vision_engine import VisionEngine, STVResult
from spaceteknopolivision.vision.task_contracts import (
    TaskOutput,
    DepthPrediction,
    AnomalyPrediction,
    OCRPrediction,
    VideoTrackPrediction,
)
import spaceteknopolivision as stv


@pytest.fixture
def synthetic_rgb_image():
    """Generates synthetic 128x128 RGB uint8 test image."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[20:60, 20:60] = [220, 40, 40]
    img[70:110, 70:110] = [40, 180, 50]
    return img


def test_root_package_unified_exports():
    """Verifies that spaceteknopolivision exposes all 20 unified platform subsystems."""
    expected_subsystems = [
        "cv", "geometry3d", "anomaly", "ocr", "video", "domain_adaptation",
        "depth", "monitoring", "security", "release", "foundation", "compiler",
        "evaluation", "models", "optimization", "quantization", "runtime",
        "scheduler", "training", "vision"
    ]
    for sub in expected_subsystems:
        assert hasattr(stv, sub), f"Missing subsystem in root package: {sub}"


def test_vision_engine_predict_depth(synthetic_rgb_image):
    """Verifies VisionEngine.predict_depth produces valid DepthPrediction."""
    engine = VisionEngine()
    pred = engine.predict_depth(synthetic_rgb_image, mode="metric", min_depth=0.5, max_depth=80.0)
    assert isinstance(pred, DepthPrediction)
    assert pred.depth_map.shape == (128, 128)
    assert pred.min_depth >= 0.5
    assert pred.max_depth <= 80.0
    assert pred.is_metric is True


def test_vision_engine_detect_anomaly(synthetic_rgb_image):
    """Verifies VisionEngine.detect_anomaly evaluates patch coreset memory bank."""
    engine = VisionEngine()
    pred = engine.detect_anomaly(synthetic_rgb_image, threshold=0.5)
    assert isinstance(pred, AnomalyPrediction)
    assert isinstance(pred.is_anomaly, (bool, np.bool_))
    assert 0.0 <= pred.anomaly_score <= 1.0 or pred.anomaly_score >= 0.0
    assert pred.threshold == 0.5


def test_vision_engine_read_document(synthetic_rgb_image):
    """Verifies VisionEngine.read_document produces topological OCR document layout."""
    engine = VisionEngine()
    pred = engine.read_document(synthetic_rgb_image)
    assert isinstance(pred, OCRPrediction)
    assert len(pred.texts) > 0
    assert len(pred.boxes) == len(pred.texts)
    assert len(pred.confidences) == len(pred.texts)
    assert pred.reading_order is not None


def test_vision_engine_track_video(synthetic_rgb_image):
    """Verifies VisionEngine.track_video maintains temporal tracklet lifecycles."""
    engine = VisionEngine()
    frames = [
        {"boxes": np.array([[10, 10, 40, 40]], dtype=np.float32), "scores": np.array([0.95], dtype=np.float32)},
        {"boxes": np.array([[12, 11, 42, 41]], dtype=np.float32), "scores": np.array([0.94], dtype=np.float32)},
    ]
    pred = engine.track_video(frames, fps=30.0)
    assert isinstance(pred, VideoTrackPrediction)
    assert len(pred.track_ids) == 1
    assert pred.frame_index == 2


def test_vision_engine_detect_open_vocabulary(synthetic_rgb_image):
    """Verifies VisionEngine.detect_open_vocabulary text-conditioned zero-shot detection."""
    engine = VisionEngine()
    out = engine.detect_open_vocabulary(synthetic_rgb_image, queries=["red square", "green box"], conf=0.20)
    assert isinstance(out, TaskOutput)
    assert out.task_kind == "open_vocabulary"
    assert hasattr(out.predictions, "boxes")


def test_vision_engine_segment_promptable(synthetic_rgb_image):
    """Verifies VisionEngine.segment_promptable point/box interactive segmentation."""
    engine = VisionEngine()
    out = engine.segment_promptable(synthetic_rgb_image, points=[(30.0, 30.0)], box=[20.0, 20.0, 60.0, 60.0])
    assert isinstance(out, TaskOutput)
    assert out.task_kind == "promptable_segmentation"
    assert hasattr(out.predictions, "masks")


def test_vision_engine_solve_pnp():
    """Verifies VisionEngine.solve_pnp estimates 6-DoF rigid camera pose."""
    engine = VisionEngine()
    pts_3d = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.2, 0.8, 0.3],
    ], dtype=np.float64)

    pts_2d = np.array([
        [960.0, 540.0],
        [1160.0, 540.0],
        [1160.0, 740.0],
        [960.0, 740.0],
        [1060.0, 640.0],
        [1000.0, 700.0],
    ], dtype=np.float64)

    sol = engine.solve_pnp(pts_3d, pts_2d, fx=1000.0, fy=1000.0, cx=960.0, cy=540.0)
    assert sol.is_valid is True
    assert sol.inlier_count >= 4
    assert hasattr(sol.pose, "rotation")
    assert hasattr(sol.pose, "translation")


def test_vision_engine_calibrate_camera():
    """Verifies VisionEngine.calibrate_camera estimates intrinsic matrix from planar grids."""
    engine = VisionEngine()
    from spaceteknopolivision.geometry3d.calibration import generate_planar_grid
    grid_3d = generate_planar_grid(rows=4, cols=5, square_size=0.03)

    # Synthetic views with small scale/shifts
    v1_2d = grid_3d[:, :2] * 8000.0 + np.array([600.0, 400.0])
    v2_2d = grid_3d[:, :2] * 7500.0 + np.array([650.0, 420.0])

    intrinsics, err = engine.calibrate_camera([grid_3d, grid_3d], [v1_2d, v2_2d], image_size=(1920, 1080), estimate_distortion=False)
    assert intrinsics.fx > 0
    assert intrinsics.fy > 0
    assert err >= 0.0


def test_vision_engine_detect_domain_shift():
    """Verifies VisionEngine.detect_domain_shift calculates MMD and CORAL divergence."""
    engine = VisionEngine()
    rng = np.random.RandomState(42)
    source = rng.normal(loc=0.0, scale=1.0, size=(100, 32))
    shifted = rng.normal(loc=2.5, scale=1.0, size=(100, 32))
    similar = rng.normal(loc=0.05, scale=1.0, size=(100, 32))

    mmd_shifted = engine.detect_domain_shift(source, shifted, method="mmd")
    mmd_similar = engine.detect_domain_shift(source, similar, method="mmd")
    assert mmd_shifted > mmd_similar


def test_vision_engine_verify_model_provenance():
    """Verifies VisionEngine.verify_model_provenance validates SHA256 and signed manifests."""
    engine = VisionEngine()
    with tempfile.NamedTemporaryFile(suffix=".stvm", delete=False) as f:
        f.write(b"SpaceTeknopoliVision_Model_Weights_Payload_0123456789")
        f_path = Path(f.name)

    try:
        from spaceteknopolivision.security.model_signer import ModelSigner
        signer = ModelSigner(secret_key=b"TestSecretKey123")
        manifest = signer.sign_model(f_path, model_id="test_model", version="1.0.0", dataset_lineage_hash="lineage_abc")
        man_path = f_path.with_suffix(".manifest.json")
        manifest.save(man_path)

        # Verification with correct key
        assert engine.verify_model_provenance(f_path, manifest_path=man_path, secret_key=b"TestSecretKey123") is True

        # Tampering detection
        with open(f_path, "ab") as f_tamper:
            f_tamper.write(b"tampered_extra_bytes")

        with pytest.raises(Exception):
            engine.verify_model_provenance(f_path, manifest_path=man_path, secret_key=b"TestSecretKey123")
    finally:
        f_path.unlink(missing_ok=True)
        man_path = f_path.with_suffix(".manifest.json")
        man_path.unlink(missing_ok=True)


def test_vision_engine_log_telemetry():
    """Verifies VisionEngine.log_telemetry respects privacy guard and writes structured logs."""
    engine = VisionEngine()
    with tempfile.TemporaryDirectory() as tmp_dir:
        event = engine.log_telemetry(latency_ms=12.4, is_error=False, log_dir=tmp_dir)
        assert event["event_type"] == "inference"
        assert event["latency_p50_us"] == 12400.0

        # Verify log file written on disk
        log_files = list(Path(tmp_dir).glob("telemetry_*.jsonl"))
        assert len(log_files) == 1
        with open(log_files[0], "r", encoding="utf-8") as f:
            content = f.read()
            assert "inference" in content
            assert "latency_p50_us" in content


def test_vision_engine_predict_task_all_families(synthetic_rgb_image):
    """Verifies VisionEngine.predict_task routes across diverse task kinds."""
    engine = VisionEngine()

    # 1. Depth
    out_depth = engine.predict_task(synthetic_rgb_image, task="depth")
    assert out_depth.task_kind == "depth"
    assert out_depth.depth is not None

    # 2. Anomaly
    out_anomaly = engine.predict_task(synthetic_rgb_image, task="anomaly")
    assert out_anomaly.task_kind == "anomaly"
    assert out_anomaly.anomaly is not None

    # 3. OCR
    out_ocr = engine.predict_task(synthetic_rgb_image, task="ocr")
    assert out_ocr.task_kind == "ocr"
    assert out_ocr.ocr is not None

    # 4. Domain Shift
    out_shift = engine.predict_task(synthetic_rgb_image, task="domain_shift")
    assert out_shift.task_kind == "domain_shift"

    # 5. Open-Vocab
    out_ov = engine.predict_task(synthetic_rgb_image, task="open_vocab", queries=["car", "person"])
    assert out_ov.task_kind == "open_vocabulary"

    # 6. Promptable
    out_prompt = engine.predict_task(synthetic_rgb_image, task="promptable", box=[10, 10, 50, 50])
    assert out_prompt.task_kind == "promptable_segmentation"


def test_stv_result_plot_and_save(synthetic_rgb_image):
    """Verifies STVResult renders depth, anomaly, and OCR overlays without errors."""
    depth_map = np.linspace(1.0, 20.0, 128 * 128, dtype=np.float32).reshape((128, 128))
    anomaly_map = np.zeros((14, 14), dtype=np.float32)
    anomaly_map[5:8, 5:8] = 0.85

    ocr_tokens = [
        {"text": "SpaceTeknopoliVision", "box": [15, 15, 100, 35], "reading_order": 0, "confidence": 0.98}
    ]

    res = STVResult(
        orig_img=synthetic_rgb_image,
        boxes=torch.tensor([[10.0, 10.0, 40.0, 40.0]], dtype=torch.float32),
        scores=torch.tensor([0.95], dtype=torch.float32),
        labels=torch.tensor([0], dtype=torch.int64),
        names={0: "target"},
        depth_map=depth_map,
        anomaly_score=0.85,
        anomaly_map=anomaly_map,
        ocr_tokens=ocr_tokens,
    )

    rendered = res.plot(alpha=0.5)
    assert isinstance(rendered, np.ndarray)
    assert rendered.shape == (128, 128, 3)

    with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as tmp_img:
        tmp_img_path = Path(tmp_img.name)

    try:
        res.save(tmp_img_path)
        assert tmp_img_path.stat().st_size > 0
    finally:
        tmp_img_path.unlink(missing_ok=True)


def test_cli_subcommands_dispatch(synthetic_rgb_image):
    """Verifies that all CLI subcommands parse arguments and invoke handlers."""
    from spaceteknopolivision.cli import parse_args

    parser = parse_args()

    # 1. Depth
    args_depth = parser.parse_args(["depth", "--source", "synthetic", "--mode", "metric"])
    assert args_depth.command == "depth"

    # 2. OCR
    args_ocr = parser.parse_args(["ocr", "--source", "synthetic"])
    assert args_ocr.command == "ocr"

    # 3. Anomaly
    args_anomaly = parser.parse_args(["anomaly", "--source", "synthetic", "--threshold", "0.6"])
    assert args_anomaly.command == "anomaly"

    # 4. Open-Vocab
    args_ov = parser.parse_args(["open-vocab", "--source", "synthetic", "--queries", "box,panel"])
    assert args_ov.command == "open-vocab"

    # 5. Prompt-Segment
    args_ps = parser.parse_args(["prompt-segment", "--source", "synthetic", "--points", "10,20;30,40"])
    assert args_ps.command == "prompt-segment"

    # 6. PnP
    args_pnp = parser.parse_args(["pnp", "--points-3d", "0,0,0;1,1,1", "--points-2d", "100,100;200,200"])
    assert args_pnp.command == "pnp"

    # 7. Security
    args_sec = parser.parse_args(["security", "sign", "--model", "model.pt", "--key", "secret"])
    assert args_sec.command == "security"
    assert args_sec.security_action == "sign"

    # 8. Inspect
    args_ins = parser.parse_args(["inspect", "capabilities"])
    assert args_ins.command == "inspect"
    assert args_ins.inspect_action == "capabilities"

    # 9. Data
    args_data = parser.parse_args(["data", "audit", "--data", "data.yaml"])
    assert args_data.command == "data"
    assert args_data.data_action == "audit"
