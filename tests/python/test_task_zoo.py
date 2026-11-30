"""Tests for Task Zoo Expansion & Model Factory (Phase Y3)."""

import numpy as np
import pytest

from spaceteknopolivision.models import (
    ModelCapabilities,
    ModelFactory,
    ModelRegistry,
    STVPanopticModel,
    STVPoseModel,
    STVRetrievalModel,
    STVSemanticModel,
    TaskCapabilities,
    TaskKind,
)
from spaceteknopolivision.vision.task_contracts import (
    DetectionPrediction,
    EmbeddingPrediction,
    PanopticPrediction,
    PosePrediction,
    SemanticPrediction,
    TaskInput,
    TaskOutput,
)


class TestTaskZooContracts:
    """Tests for extended prediction contracts."""

    def test_semantic_prediction(self):
        mask = np.zeros((64, 64), dtype=np.int32)
        mask[10:30, 10:30] = 1
        mask[30:50, 30:50] = 2

        pred = SemanticPrediction(mask=mask, num_classes=5)
        assert pred.mask.shape == (64, 64)
        assert pred.num_classes == 5
        assert pred.ignore_index == 255
        d = pred.to_dict()
        assert d["num_classes"] == 5
        assert set(d["unique_classes"]) == {0, 1, 2}

    def test_panoptic_prediction(self):
        pan_map = np.zeros((64, 64), dtype=np.int32)
        pan_map[0:32, :] = 100
        pan_map[32:, :] = 1

        segments = [
            {"id": 100, "category_id": 1, "is_thing": False, "area": 32 * 64, "score": 1.0},
            {"id": 1, "category_id": 2, "is_thing": True, "area": 32 * 64, "score": 0.9},
        ]
        pred = PanopticPrediction(panoptic_map=pan_map, segments_info=segments)
        assert pred.panoptic_map.shape == (64, 64)
        assert len(pred.segments_info) == 2
        d = pred.to_dict()
        assert d["num_segments"] == 2

    def test_embedding_prediction(self):
        vec = np.array([3.0, 4.0], dtype=np.float32)
        pred = EmbeddingPrediction(embedding=vec, dimension=2, normalized=True)
        assert pred.dimension == 2
        assert pred.normalized is True
        # L2 norm of [3, 4] is 5, so normalized vector is [0.6, 0.8]
        assert np.isclose(np.linalg.norm(pred.embedding), 1.0, atol=1e-4)
        assert np.isclose(pred.embedding[0], 0.6, atol=1e-4)

    def test_task_output_properties(self):
        # Semantic TaskOutput
        sem_pred = SemanticPrediction(mask=np.zeros((10, 10), dtype=np.int32), num_classes=2)
        out_sem = TaskOutput(task_kind=TaskKind.SEMANTIC, predictions=sem_pred)
        assert out_sem.semantic is not None
        assert out_sem.panoptic is None
        assert out_sem.embeddings is None

        # Panoptic TaskOutput
        pan_pred = PanopticPrediction(panoptic_map=np.zeros((10, 10), dtype=np.int32), segments_info=[])
        out_pan = TaskOutput(task_kind=TaskKind.PANOPTIC, predictions=pan_pred)
        assert out_pan.panoptic is not None
        assert out_pan.semantic is None

        # Embeddings TaskOutput
        emb_pred = EmbeddingPrediction(embedding=np.ones(128, dtype=np.float32), dimension=128)
        out_emb = TaskOutput(task_kind=TaskKind.RETRIEVAL, predictions=emb_pred)
        assert out_emb.embeddings is not None


class TestModelZooAndFactory:
    """Tests for ModelRegistry and ModelFactory."""

    def test_registry_contains_task_zoo_models(self):
        expected_models = [
            "stv_net_detection",
            "stv_net_segmentation",
            "stv_net_semantic",
            "stv_net_panoptic",
            "stv_net_pose",
            "stv_net_retrieval",
            "stv_net_hybrid_lite",
            "stv_reference_detection",
        ]
        registered = [m.model_id for m in ModelRegistry.list_models()]
        for em in expected_models:
            assert em in registered, f"Model {em} missing from registry"

    def test_semantic_model_execution(self):
        model = ModelFactory.create_model("stv_net_semantic", num_classes=19)
        assert isinstance(model, STVSemanticModel)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        out = model.predict_task(img)
        assert out.is_ok
        assert out.task_kind == TaskKind.SEMANTIC.value
        assert out.semantic is not None
        assert out.semantic.mask.shape == (128, 128)
        assert out.semantic.num_classes == 19

    def test_panoptic_model_execution(self):
        model = ModelFactory.create_model("stv_net_panoptic")
        assert isinstance(model, STVPanopticModel)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        out = model.predict_task(img)
        assert out.is_ok
        assert out.task_kind == TaskKind.PANOPTIC.value
        assert out.panoptic is not None
        assert len(out.panoptic.segments_info) >= 2

    def test_pose_model_execution(self):
        model = ModelFactory.create_model("stv_net_pose", num_keypoints=17)
        assert isinstance(model, STVPoseModel)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        out = model.predict_task(img)
        assert out.is_ok
        assert out.task_kind == TaskKind.POSE.value
        assert out.poses is not None
        assert out.poses.keypoints.shape[1] == 17
        assert out.detections is not None

    def test_retrieval_model_execution(self):
        model = ModelFactory.create_model("stv_net_retrieval", embedding_dim=256)
        assert isinstance(model, STVRetrievalModel)
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        out = model.predict_task(img)
        assert out.is_ok
        assert out.task_kind == TaskKind.RETRIEVAL.value
        assert out.embeddings is not None
        assert out.embeddings.dimension == 256
        assert np.isclose(np.linalg.norm(out.embeddings.embedding), 1.0, atol=1e-4)


class TestVisionEngineTaskRouting:
    """Tests for VisionEngine task-specific prediction routing."""

    def test_vision_engine_routes_semantic_and_retrieval(self):
        from spaceteknopolivision.engine.vision_engine import VisionEngine
        engine = VisionEngine()
        img = np.zeros((64, 64, 3), dtype=np.uint8)

        # Route semantic
        out_sem = engine.predict_task(img, task="semantic")
        assert out_sem.is_ok
        assert out_sem.task_kind == "semantic"
        assert out_sem.semantic is not None

        # Route panoptic
        out_pan = engine.predict_task(img, task="panoptic")
        assert out_pan.is_ok
        assert out_pan.task_kind == "panoptic"
        assert out_pan.panoptic is not None

        # Route pose
        out_pose = engine.predict_task(img, task="pose")
        assert out_pose.is_ok
        assert out_pose.task_kind == "pose"
        assert out_pose.poses is not None

        # Route retrieval
        out_ret = engine.predict_task(img, task="retrieval")
        assert out_ret.is_ok
        assert out_ret.task_kind == "retrieval"
        assert out_ret.embeddings is not None
        assert out_ret.embeddings.dimension == 512
