"""SpaceTeknopoliVision - Universal Task & Model Contracts Unit Tests (Phase Y1).

Validates:
1. TaskKind enum and TaskCapabilities bitmask/flags.
2. ModelCapabilities SLA, backend, and precision contracts.
3. Borrowed TaskInputView and TaskInput validation.
4. Typed TaskOutput and prediction containers (Detection, Segmentation, Pose, Depth, Classification, OOD).
5. STVResult backwards compatibility and .to_task_output() conversion.
6. ModelRegistry discovery, filtering, and Markdown catalog generation.
7. VisionEngine.predict_task() contract entrypoint.
"""

import numpy as np
import pytest
import torch

from spaceteknopolivision.models.capabilities import (
    ModelCapabilities,
    TaskCapabilities,
    TaskKind,
)
from spaceteknopolivision.models.registry import (
    ModelMetadata,
    ModelRegistry,
)
from spaceteknopolivision.vision.task_contracts import (
    ClassificationPrediction,
    DepthPrediction,
    DetectionPrediction,
    OODPrediction,
    PosePrediction,
    SegmentationPrediction,
    TaskInput,
    TaskOutput,
    VisionTask,
    task_output_from_stv_result,
)
from spaceteknopolivision.engine.vision_engine import STVResult, VisionEngine


# -----------------------------------------------------------------------------
# 1. Capabilities & TaskKind Tests
# -----------------------------------------------------------------------------

def test_task_kind_resolution():
    assert TaskKind.from_str("detection") == TaskKind.DETECTION
    assert TaskKind.from_str("SEGMENTATION") == TaskKind.SEGMENTATION
    assert TaskKind.from_str(TaskKind.POSE) == TaskKind.POSE
    with pytest.raises(ValueError):
        TaskKind.from_str("non_existent_task")


def test_task_capabilities():
    caps = TaskCapabilities(supported_tasks=[TaskKind.DETECTION])
    assert caps.supports(TaskKind.DETECTION)
    assert caps.supports("detection")
    assert not caps.supports(TaskKind.DEPTH)
    assert not caps.supports_multitask

    caps.add_task(TaskKind.SEGMENTATION)
    assert caps.supports("segmentation")
    assert caps.supports_multitask
    assert caps.schema_version == 1

    d = caps.to_dict()
    assert "detection" in d["supported_tasks"]
    assert "segmentation" in d["supported_tasks"]


def test_model_capabilities_and_slas():
    task_caps = TaskCapabilities(supported_tasks=[TaskKind.DETECTION, TaskKind.OOD], supports_multitask=True)
    model_caps = ModelCapabilities(
        model_id="custom_detector_v1",
        task_capabilities=task_caps,
        supported_backends=["cpu", "metal", "neon"],
        supported_precisions=["fp32", "fp16"],
        peak_scratch_bytes_sla=32 * 1024 * 1024,
        latency_ms_sla=25.0,
        zero_heap_capable=True,
    )

    assert model_caps.supports_backend("metal")
    assert model_caps.supports_backend("CPU")
    assert not model_caps.supports_backend("cuda")
    assert model_caps.supports_precision("FP16")
    assert not model_caps.supports_precision("int8")
    assert model_caps.peak_scratch_bytes_sla == 32 * 1024 * 1024
    assert model_caps.latency_ms_sla == 25.0
    assert model_caps.zero_heap_capable

    d = model_caps.to_dict()
    assert d["model_id"] == "custom_detector_v1"
    assert d["latency_ms_sla"] == 25.0


# -----------------------------------------------------------------------------
# 2. TaskInput Validation Tests
# -----------------------------------------------------------------------------

def test_task_input_valid():
    arr = np.ones((64, 64, 3), dtype=np.uint8)
    inp = TaskInput(data=arr, task_kind="detection", sample_id="sample_01", coordinate_frame_id=0)
    assert inp.validate()
    assert inp.task_kind == TaskKind.DETECTION
    assert inp.sample_id == "sample_01"

    d = inp.to_dict()
    assert d["task_kind"] == "detection"
    assert d["data_shape"] == [64, 64, 3]


def test_task_input_invalid_rejection():
    # None data
    with pytest.raises(ValueError, match="cannot be None"):
        TaskInput(data=None).validate()

    # Empty array
    with pytest.raises(ValueError, match="is empty"):
        TaskInput(data=np.array([], dtype=np.uint8)).validate()

    # 1D array
    with pytest.raises(ValueError, match="must have at least 2 dimensions"):
        TaskInput(data=np.ones((10,), dtype=np.uint8)).validate()


# -----------------------------------------------------------------------------
# 3. Prediction Containers Tests
# -----------------------------------------------------------------------------

def test_prediction_containers():
    # DetectionPrediction
    boxes = np.array([[10, 20, 100, 200]], dtype=np.float32)
    scores = np.array([0.95], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    det = DetectionPrediction(boxes=boxes, scores=scores, labels=labels, class_names={1: "vehicle"})
    assert len(det) == 1
    assert det.boxes.shape == (1, 4)
    d_det = det.to_dict()
    assert d_det["count"] == 1
    assert d_det["class_names"][1] == "vehicle"

    # SegmentationPrediction
    masks = np.ones((1, 64, 64), dtype=np.uint8)
    seg = SegmentationPrediction(masks=masks, scores=scores, labels=labels)
    assert len(seg) == 1
    d_seg = seg.to_dict()
    assert d_seg["masks_shape"] == [1, 64, 64]

    # PosePrediction
    kpts = np.zeros((1, 17, 3), dtype=np.float32)
    pose = PosePrediction(keypoints=kpts)
    assert len(pose) == 1
    assert pose.to_dict()["count"] == 1

    # DepthPrediction
    depth = DepthPrediction(depth_map=np.full((32, 32), 5.0, dtype=np.float32), is_metric=True)
    d_depth = depth.to_dict()
    assert d_depth["mean_depth"] == 5.0
    assert d_depth["is_metric"] is True

    # ClassificationPrediction
    cls_pred = ClassificationPrediction(topk_classes=[0, 1], topk_scores=[0.8, 0.2], topk_names=["cat", "dog"])
    assert cls_pred.to_dict()["topk_classes"] == [0, 1]

    # OODPrediction
    ood = OODPrediction(is_out_of_distribution=False, ood_score=0.12, epistemic_uncertainty=0.08)
    assert ood.to_dict()["is_out_of_distribution"] is False


# -----------------------------------------------------------------------------
# 4. TaskOutput & Accessors Tests
# -----------------------------------------------------------------------------

def test_task_output_accessors():
    boxes = np.array([[0, 0, 50, 50]], dtype=np.float32)
    scores = np.array([0.88], dtype=np.float32)
    labels = np.array([0], dtype=np.int32)
    det = DetectionPrediction(boxes=boxes, scores=scores, labels=labels)
    masks = np.ones((1, 50, 50), dtype=np.uint8)
    seg = SegmentationPrediction(masks=masks)

    # Multi-task output
    out = TaskOutput(
        task_kind=TaskKind.SEGMENTATION,
        predictions={"detection": det, "segmentation": seg},
        diagnostics={"latency_ms": 12.5, "peak_scratch_bytes": 1024 * 1024},
    )

    assert out.is_ok
    assert out.detections is not None
    assert len(out.detections) == 1
    assert out.segmentations is not None
    assert out.poses is None
    assert out.depth is None

    d = out.to_dict()
    assert d["task_kind"] == "segmentation"
    assert d["status"] == "OK"
    assert d["diagnostics"]["latency_ms"] == 12.5


# -----------------------------------------------------------------------------
# 5. STVResult to TaskOutput Conversion Tests
# -----------------------------------------------------------------------------

def test_stv_result_to_task_output():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]], dtype=torch.float32)
    scores = torch.tensor([0.92], dtype=torch.float32)
    labels = torch.tensor([2], dtype=torch.int64)
    speed = {"inference_ms": 14.2}

    res = STVResult(
        orig_img=img,
        boxes=boxes,
        scores=scores,
        labels=labels,
        names={2: "satellite"},
        speed=speed,
    )

    task_out = res.to_task_output()
    assert isinstance(task_out, TaskOutput)
    assert task_out.is_ok
    assert task_out.task_kind == "detection"
    assert task_out.detections is not None
    assert len(task_out.detections) == 1
    assert task_out.detections.class_names[2] == "satellite"
    assert task_out.diagnostics["speed"]["inference_ms"] == 14.2

    # Verify idempotency
    task_out2 = task_output_from_stv_result(task_out)
    assert task_out2 is task_out


# -----------------------------------------------------------------------------
# 6. ModelRegistry Discovery & Catalog Tests
# -----------------------------------------------------------------------------

def test_model_registry_builtins():
    # Verify builtins registered
    assert ModelRegistry.contains("stv_net_detection")
    assert ModelRegistry.contains("stv_net_segmentation")
    assert ModelRegistry.contains("stv_net_hybrid_lite")
    assert ModelRegistry.contains("stv_reference_detection")

    # Metadata retrieval
    meta = ModelRegistry.get_metadata("stv_net_detection")
    assert meta.name == "STV-Net Object Detection"
    assert meta.capabilities.task_capabilities.supports("detection")

    # Filter by task
    det_models = ModelRegistry.list_models(task="detection")
    assert len(det_models) >= 4
    seg_models = ModelRegistry.list_models(task="segmentation")
    assert len(seg_models) >= 2

    # Filter by backend
    dsp_models = ModelRegistry.list_models(backend="dsp")
    assert any(m.model_id == "stv_net_hybrid_lite" for m in dsp_models)

    # Markdown catalog generation
    catalog = ModelRegistry.to_markdown_catalog()
    assert "# SpaceTeknopoliVision Model Catalog" in catalog
    assert "| `stv_net_detection` |" in catalog
    assert "| `stv_net_segmentation` |" in catalog


def test_model_registry_custom_registration():
    custom_caps = ModelCapabilities(
        model_id="satellite_pose_estimator",
        task_capabilities=TaskCapabilities(supported_tasks=[TaskKind.POSE]),
        supported_backends=["metal", "cpu"],
    )
    custom_meta = ModelMetadata(
        model_id="satellite_pose_estimator",
        name="Satellite 6DoF Pose Estimator",
        capabilities=custom_caps,
    )

    ModelRegistry.register("satellite_pose_estimator", custom_meta)
    assert ModelRegistry.contains("satellite_pose_estimator")

    retrieved = ModelRegistry.get_metadata("satellite_pose_estimator")
    assert retrieved.name == "Satellite 6DoF Pose Estimator"
    assert retrieved.capabilities.task_capabilities.supports(TaskKind.POSE)

    # Clean up
    assert ModelRegistry.unregister("satellite_pose_estimator")
    assert not ModelRegistry.contains("satellite_pose_estimator")


# -----------------------------------------------------------------------------
# 7. VisionEngine.predict_task Entrypoint Test
# -----------------------------------------------------------------------------

def test_vision_engine_predict_task():
    # Initialize engine without weights (dummy/mock mode)
    engine = VisionEngine(model=None)
    
    # Mock engine.predict to return synthetic STVResult
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    def mock_predict(source, **kwargs):
        return STVResult(
            orig_img=img,
            boxes=torch.tensor([[5.0, 5.0, 30.0, 30.0]], dtype=torch.float32),
            scores=torch.tensor([0.94], dtype=torch.float32),
            labels=torch.tensor([0], dtype=torch.int64),
            names={0: "target"},
            speed={"inference_ms": 8.5},
        )
    engine.predict = mock_predict

    # Call predict_task with TaskInput
    inp = TaskInput(data=img, task_kind="detection", sample_id="frame_042", coordinate_frame_id=1)
    out = engine.predict_task(inp)

    assert isinstance(out, TaskOutput)
    assert out.is_ok
    assert out.detections is not None
    assert len(out.detections) == 1
    assert out.diagnostics["sample_id"] == "frame_042"
    assert out.diagnostics["coordinate_frame_id"] == 1
    assert out.diagnostics["speed"]["inference_ms"] == 8.5
