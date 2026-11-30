"""SpaceTeknopoliVision - Promptable Segmentation & Temporal Memory Unit Tests (Phase Y5).

Tests PointPrompt, BoxPrompt, PromptEncoder, MaskDecoder, TemporalMaskMemory,
InteractiveCorrectionLoop, and PromptableSegmenter.
"""

from __future__ import annotations

import numpy as np
import pytest

from spaceteknopolivision.foundation.segmentation.correction_loop import InteractiveCorrectionLoop
from spaceteknopolivision.foundation.segmentation.mask_decoder import MaskCandidate, MaskDecoder
from spaceteknopolivision.foundation.segmentation.prompt_encoder import PromptEncoder
from spaceteknopolivision.foundation.segmentation.promptable_segmenter import PromptableSegmenter
from spaceteknopolivision.foundation.segmentation.prompts import (
    BoxPrompt,
    MaskPrompt,
    PointPrompt,
    PromptSet,
    TextPrompt,
)
from spaceteknopolivision.foundation.segmentation.temporal_memory import (
    MaskFrameRecord,
    TemporalMaskMemory,
)


class TestPromptDataModels:
    """Tests prompt dataclasses and collections."""

    def test_point_prompt_properties(self):
        pt_pos = PointPrompt(x=10.5, y=20.0, sign=1)
        assert pt_pos.is_positive is True
        assert pt_pos.is_negative is False

        pt_neg = PointPrompt(x=5.0, y=8.0, sign=-1)
        assert pt_neg.is_positive is False
        assert pt_neg.is_negative is True

    def test_box_prompt_geometry(self):
        box = BoxPrompt(x1=10.0, y1=20.0, x2=50.0, y2=80.0)
        assert box.width == 40.0
        assert box.height == 60.0
        d = box.to_dict()
        assert d["x1"] == 10.0

    def test_prompt_set_composition(self):
        ps = PromptSet()
        assert ps.is_empty is True

        ps.add_point(15.0, 25.0, sign=1)
        ps.add_box(0.0, 0.0, 100.0, 100.0)
        ps.add_text("military aircraft")

        assert ps.is_empty is False
        assert len(ps.points) == 1
        assert len(ps.boxes) == 1
        assert len(ps.texts) == 1


class TestPromptEncoder:
    """Tests sparse and dense prompt embedding projections."""

    def test_sparse_encoding_shapes(self):
        encoder = PromptEncoder(embed_dim=64, input_image_size=(100, 100))
        ps = PromptSet()
        ps.add_point(20.0, 30.0, sign=1)
        ps.add_point(80.0, 70.0, sign=-1)
        ps.add_box(10.0, 10.0, 50.0, 50.0)  # adds 2 corner tokens

        tokens = encoder.encode_sparse(ps)
        # 2 points + 2 box corners = 4 tokens
        assert tokens.shape == (4, 64)

    def test_dense_mask_encoding(self):
        encoder = PromptEncoder(embed_dim=32, image_embedding_size=(16, 16))
        coarse_mask = np.ones((64, 64), dtype=np.float32)

        dense = encoder.encode_dense_mask(coarse_mask)
        assert dense.shape == (32, 16, 16)


class TestMaskDecoder:
    """Tests multi-candidate mask generation and composite quality ranking."""

    def test_multi_candidate_generation_and_scoring(self):
        decoder = MaskDecoder(num_candidates=3, embed_dim=64)
        ps = PromptSet()
        ps.add_point(32.0, 32.0, sign=1)

        dummy_tokens = np.zeros((1, 64), dtype=np.float32)
        best_mask, candidates, best_idx = decoder.decode(
            image_shape=(64, 64),
            prompt_tokens=dummy_tokens,
            prompt_set=ps,
        )

        assert len(candidates) == 3
        assert best_mask.shape == (64, 64)
        assert 0 <= best_idx < 3

        for c in candidates:
            assert isinstance(c, MaskCandidate)
            assert 0.0 <= c.model_score <= 1.0
            assert 0.0 <= c.boundary_score <= 1.0
            assert c.conflict_penalty >= 0.0

    def test_negative_click_suppression(self):
        decoder = MaskDecoder(num_candidates=3)
        # Prompt with positive center and negative near center
        ps = PromptSet()
        ps.add_point(32.0, 32.0, sign=1)
        ps.add_point(35.0, 35.0, sign=-1)

        dummy_tokens = np.zeros((2, 128), dtype=np.float32)
        best_mask, _, _ = decoder.decode(
            image_shape=(64, 64),
            prompt_tokens=dummy_tokens,
            prompt_set=ps,
        )

        # Region around negative click must be suppressed (0.0)
        assert best_mask[35, 35] == 0.0


class TestTemporalMaskMemory:
    """Tests stream-isolated temporal tracking memory and resets."""

    def test_stream_memory_isolation(self):
        mem = TemporalMaskMemory(max_tokens_per_object=4)

        mask1 = np.ones((16, 16), dtype=np.float32)
        mask2 = np.zeros((16, 16), dtype=np.float32)

        # Append to two different streams
        mem.append_record(stream_id="cam_uav_1", object_id=1, frame_idx=0, mask=mask1)
        mem.append_record(stream_id="cam_uav_2", object_id=1, frame_idx=0, mask=mask2)

        assert mem.verify_isolation("cam_uav_1", "cam_uav_2") is True
        assert mem.total_tracks() == 2

        hist1 = mem.get_history("cam_uav_1", 1)
        hist2 = mem.get_history("cam_uav_2", 1)
        assert len(hist1) == 1
        assert len(hist2) == 1
        assert hist1[0].area == 256.0
        assert hist2[0].area == 0.0

        # Reset stream 1: clears cam_uav_1, leaves cam_uav_2 intact
        removed = mem.reset_stream("cam_uav_1")
        assert removed == 1
        assert len(mem.get_history("cam_uav_1", 1)) == 0
        assert len(mem.get_history("cam_uav_2", 1)) == 1

    def test_memory_compaction(self):
        mem = TemporalMaskMemory(max_tokens_per_object=3)
        dummy_mask = np.ones((8, 8), dtype=np.float32)

        # Add 5 records -> max tokens is 3, older records should be compacted
        for f in range(5):
            mem.append_record("stream_1", 1, frame_idx=f, mask=dummy_mask)

        history = mem.get_history("stream_1", 1)
        assert len(history) == 3
        # Should keep the most recent frame
        assert history[-1].frame_idx == 4


class TestInteractiveCorrectionLoop:
    """Tests iterative user-in-the-loop mask refinement."""

    def test_interactive_session_refinement(self):
        loop = InteractiveCorrectionLoop(image_shape=(64, 64))

        ps = PromptSet()
        ps.add_point(32.0, 32.0, sign=1)

        mask0 = loop.initialize(ps)
        assert mask0.shape == (64, 64)
        init_area = mask0.sum()

        # Add negative click: should reduce mask area
        mask1 = loop.add_corrective_click(34.0, 34.0, sign=-1)
        new_area = mask1.sum()
        assert new_area <= init_area

        provenance = loop.get_provenance()
        assert len(provenance) == 2
        assert provenance[0]["action"] == "initial_prediction"
        assert provenance[1]["action"] == "negative_click"


class TestPromptableSegmenterHighLevel:
    """Tests high-level PromptableSegmenter API and VisionEngine integration."""

    def test_segmenter_pipeline(self):
        segmenter = PromptableSegmenter(embed_dim=64, num_candidates=3)
        img = np.zeros((64, 64, 3), dtype=np.uint8)

        ps = PromptSet()
        ps.add_point(30.0, 30.0, sign=1)
        mask, candidates, best_idx = segmenter.segment(img, ps)

        assert mask.shape == (64, 64)
        assert len(candidates) == 3

        # Track video frame step
        tracked = segmenter.track_step(img, ps, stream_id="vid_stream", object_id=1, frame_idx=0)
        assert tracked.shape == (64, 64)
        assert segmenter.reset_stream("vid_stream") == 1
