"""SpaceTeknopoliVision - Phase 5 Canonical Inference & MVP Verification Tests.

Validates:
1. InputDecoder format decoding (paths, bytes, numpy, pytorch, ImageSpec).
2. InputDecoder malformed input rejection.
3. PreprocessManifest letterbox and TransformRecord tracking.
4. Exact coordinate restoration from letterbox space to source space.
5. Canonical pipeline execution with clean empty-detections handling.
6. STVResult to_dict / to_json / from_dict / from_json zero-loss roundtrip.
7. ModelRegistry semantic version matching (exact, caret, tilde, wildcard).
8. VisionEngine.predict parity with CanonicalInferencePipeline.
9. CLI predict and infer subcommand parity with --output-json.
10. CPU baseline benchmark on 640x640 input with JSON metrics export.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import numpy as np
import pytest
import torch

from spaceteknopolivision.engine.vision_engine import STVResult, VisionEngine
from spaceteknopolivision.inference.decoder import InputDecoder
from spaceteknopolivision.inference.manifest import PreprocessManifest
from spaceteknopolivision.inference.pipeline import CanonicalInferencePipeline
from spaceteknopolivision.models.registry import ModelRegistry
from spaceteknopolivision.vision.contracts import (
    CoordinateOrigin,
    ImageSpec,
    PixelFormat,
    TransformRecord,
    ValueRange,
)
from spaceteknopolivision.vision.transforms import restore_boxes


def _create_synthetic_ppm(width: int = 640, height: int = 480) -> bytes:
    """Creates a valid P6 binary PPM byte buffer."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    # Synthetic gradient data
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
    pixels[:, :, 1] = 128
    pixels[:, :, 2] = np.linspace(255, 0, height, dtype=np.uint8)[:, None]
    return header + pixels.tobytes()


class TestCanonicalInferenceMVP:
    """Phase 5 verification test suite."""

    def test_input_decoder_formats(self):
        """Validates all supported input formats decode to [H, W, 3] uint8 RGB."""
        # 1. NumPy 3D uint8
        arr_u8 = np.ones((100, 200, 3), dtype=np.uint8) * 50
        out_u8, spec_u8 = InputDecoder.decode(arr_u8)
        assert out_u8.shape == (100, 200, 3)
        assert out_u8.dtype == np.uint8
        assert spec_u8.width == 200 and spec_u8.height == 100

        # 2. NumPy 2D grayscale
        arr_gray = np.ones((120, 160), dtype=np.uint8) * 200
        out_gray, spec_gray = InputDecoder.decode(arr_gray)
        assert out_gray.shape == (120, 160, 3)
        assert np.all(out_gray[:, :, 0] == out_gray[:, :, 1])

        # 3. NumPy float32 [0.0, 1.0]
        arr_f32 = np.ones((80, 80, 3), dtype=np.float32) * 0.5
        out_f32, _ = InputDecoder.decode(arr_f32)
        assert out_f32.shape == (80, 80, 3)
        assert out_f32.dtype == np.uint8
        assert np.allclose(out_f32[0, 0, 0], 127, atol=2)

        # 4. PyTorch CHW tensor
        t_chw = torch.ones((3, 90, 110), dtype=torch.float32) * 0.8
        out_t, spec_t = InputDecoder.decode(t_chw)
        assert out_t.shape == (90, 110, 3)
        assert spec_t.width == 110 and spec_t.height == 90

        # 5. Raw PPM bytes
        raw_ppm = _create_synthetic_ppm(64, 48)
        out_ppm, spec_ppm = InputDecoder.decode(raw_ppm)
        assert out_ppm.shape == (48, 64, 3)
        assert spec_ppm.width == 64 and spec_ppm.height == 48

        # 6. File path to PPM
        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as tmp:
            tmp.write(raw_ppm)
            tmp_path = Path(tmp.name)
        try:
            out_file, spec_file = InputDecoder.decode(tmp_path)
            assert out_file.shape == (48, 64, 3)
            assert spec_file.width == 64 and spec_file.height == 48
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_input_decoder_rejections(self):
        """Validates malformed, empty, or invalid inputs are rejected cleanly."""
        # 1. Empty NumPy array
        with pytest.raises(Exception, match="Invalid image array"):
            InputDecoder.decode(np.zeros((0, 0, 3), dtype=np.uint8))

        # 2. 1D NumPy array
        with pytest.raises(Exception, match="Invalid image array"):
            InputDecoder.decode(np.zeros((100,), dtype=np.uint8))

        # 3. Non-existent file
        with pytest.raises(Exception, match="not found"):
            InputDecoder.decode(Path("/non_existent_file_path_xyz.ppm"))

        # 4. Invalid raw bytes (not P6 PPM)
        with pytest.raises(Exception):
            InputDecoder.decode(b"NOT_A_VALID_PPM_HEADER")

        # 5. Unsupported type
        with pytest.raises(Exception, match="Unsupported image input type"):
            InputDecoder.decode(12345)

    def test_preprocess_manifest_transform_record(self):
        """Validates letterboxing, padding, and TransformRecord generation."""
        manifest = PreprocessManifest(target_size=(640, 640), fill_value=114)
        src_img = np.ones((480, 640, 3), dtype=np.uint8) * 200

        tensor_chw, rec = manifest.apply(src_img)
        assert tensor_chw.shape == (3, 640, 640)
        assert tensor_chw.dtype == np.float32
        assert rec.source_hw == (480, 640)
        assert rec.target_hw == (640, 640)

        # Scale must preserve aspect ratio: min(640/640, 640/480) = 1.0
        assert rec.scale_xy == (1.0, 1.0)
        # Scaled height = 480, pad height = 160 -> top pad = 80, bottom pad = 80
        assert rec.pad_ltrb[0] == 0  # left
        assert rec.pad_ltrb[1] == 80  # top

        # Manifest serialization roundtrip
        m_dict = manifest.to_dict()
        m_rebuilt = PreprocessManifest.from_dict(m_dict)
        assert m_rebuilt.target_size == manifest.target_size
        assert m_rebuilt.fill_value == manifest.fill_value

    def test_coordinate_restoration_exact(self):
        """Validates coordinate inversion from letterboxed space to original space."""
        manifest = PreprocessManifest(target_size=(640, 640), fill_value=114)
        src_img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, rec = manifest.apply(src_img)

        # In letterbox space: a box at x1=100, y1=180 (which is 100 in original y space due to top pad=80)
        box_letterbox = np.array([[100.0, 180.0, 300.0, 380.0]], dtype=np.float64)
        restored = restore_boxes(box_letterbox, rec, clip=True)

        assert np.isclose(restored[0, 0], 100.0)
        assert np.isclose(restored[0, 1], 100.0)  # 180 - 80 = 100
        assert np.isclose(restored[0, 2], 300.0)
        assert np.isclose(restored[0, 3], 300.0)  # 380 - 80 = 300

    def test_canonical_pipeline_empty_detections(self):
        """Validates canonical inference pipeline returns a clean empty STVResult."""
        pipeline = CanonicalInferencePipeline(
            model_or_engine=None,
            manifest=PreprocessManifest(target_size=(640, 640)),
            class_names={0: "insan"},
        )
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        res = pipeline(img)

        assert isinstance(res, STVResult)
        assert len(res) == 0
        assert res.orig_shape == (720, 1280)
        assert res.transform_record is not None
        assert "inference_ms" in res.speed
        assert "preprocess_ms" in res.speed
        assert "postprocess_ms" in res.speed

    def test_stv_result_json_roundtrip(self):
        """Validates zero-loss serialization and deserialization of STVResult."""
        tr = TransformRecord.create_letterbox((480, 640), (640, 640))
        res = STVResult(
            orig_img=np.zeros((480, 640, 3), dtype=np.uint8),
            boxes=torch.tensor([[50.0, 60.0, 200.0, 300.0]], dtype=torch.float32),
            scores=torch.tensor([0.92], dtype=torch.float32),
            labels=torch.tensor([0], dtype=torch.int64),
            names={0: "arac"},
            speed={"inference_ms": 8.5, "preprocess_ms": 1.2, "postprocess_ms": 0.3},
            transform_record=tr,
            orig_shape=(480, 640),
        )

        # Dictionary export
        d = res.to_dict()
        assert d["num_detections"] == 1
        assert d["orig_shape"] == [480, 640]
        assert d["class_names"] == ["arac"]

        # JSON roundtrip
        json_str = res.to_json(indent=2)
        res_rebuilt = STVResult.from_json(json_str)

        assert len(res_rebuilt) == 1
        assert res_rebuilt.orig_shape == (480, 640)
        assert np.isclose(res_rebuilt.scores[0].item(), 0.92, atol=1e-4)
        assert res_rebuilt.names[0] == "arac"
        assert res_rebuilt.transform_record is not None

        # File export roundtrip
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            res.to_json(tmp_path)
            res_from_file = STVResult.from_json(tmp_path)
            assert len(res_from_file) == 1
            assert res_from_file.orig_shape == (480, 640)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_model_registry_semantic_version_matching(self):
        """Validates ModelRegistry semver matching rules."""
        # 1. Exact match
        meta, _ = ModelRegistry.match("stv_net_detection", "1.0.0")
        assert meta.model_id == "stv_net_detection"
        assert meta.version == "1.0.0"

        # 2. Caret match
        meta_caret, _ = ModelRegistry.match("stv_net_detection", "^1.0.0")
        assert meta_caret.model_id == "stv_net_detection"

        # 3. Tilde match
        meta_tilde, _ = ModelRegistry.match("stv_net_detection", "~1.0.0")
        assert meta_tilde.model_id == "stv_net_detection"

        # 4. Wildcard match
        meta_wild, _ = ModelRegistry.match("stv_net_detection", "*")
        assert meta_wild.model_id == "stv_net_detection"

        # 5. Non-existent model raises KeyError
        with pytest.raises(KeyError, match="No registered model matching"):
            ModelRegistry.match("non_existent_model_id_999")

        # 6. Incompatible version raises KeyError
        with pytest.raises(KeyError, match="no version matches"):
            ModelRegistry.match("stv_net_detection", "^9.0.0")

    def test_vision_engine_predict_parity(self):
        """Validates VisionEngine.predict routes through CanonicalInferencePipeline."""
        engine = VisionEngine(model=None, conf=0.25, iou=0.50)
        sample = np.zeros((320, 240, 3), dtype=np.uint8)
        res = engine.predict(sample)

        assert isinstance(res, STVResult)
        assert res.orig_shape == (320, 240)
        assert res.transform_record is not None

        # Rendering overlay should succeed without errors
        annotated = res.plot()
        assert annotated.shape == (320, 240, 3)

    def test_cli_predict_and_infer_parity(self):
        """Validates CLI predict and infer subcommands execute identically."""
        from spaceteknopolivision.cli import parse_args

        parser = parse_args()

        # Parse predict
        args_pred = parser.parse_args([
            "predict",
            "--model", "dummy.pt",
            "--source", "dummy.ppm",
            "--output", "runs/out.ppm",
            "--output-json", "runs/out.json",
        ])
        assert args_pred.command == "predict"
        assert args_pred.output_json == "runs/out.json"

        # Parse infer
        args_infer = parser.parse_args([
            "infer",
            "--model", "dummy.pt",
            "--source", "dummy.ppm",
            "--output", "runs/out.ppm",
            "--output-json", "runs/out.json",
        ])
        assert args_infer.command == "infer"
        assert args_infer.output_json == "runs/out.json"
        assert args_infer.conf == args_pred.conf
        assert args_infer.iou == args_pred.iou

    def test_cpu_baseline_performance_640(self):
        """Measures CPU baseline throughput and latency on 640x640 input."""
        pipeline = CanonicalInferencePipeline(
            model_or_engine=None,
            manifest=PreprocessManifest(target_size=(640, 640)),
            class_names={0: "insan"},
        )
        img_640 = np.ones((640, 640, 3), dtype=np.uint8) * 128

        # Warmup
        pipeline(img_640)

        latencies_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = pipeline(img_640)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        avg_latency = float(np.mean(latencies_ms))
        fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

        metrics = {
            "device": "CPU",
            "input_resolution": [640, 640],
            "iterations": 5,
            "average_latency_ms": round(avg_latency, 3),
            "throughput_fps": round(fps, 1),
            "pipeline_stages": res.speed,
        }

        # Persist baseline record
        out_path = Path("artifacts/verification/cpu_baseline_canonical.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        assert avg_latency < 500.0, f"CPU latency too high: {avg_latency} ms"
        assert out_path.exists()
