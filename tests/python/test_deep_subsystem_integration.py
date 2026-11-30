import os
import shutil
import tempfile
import numpy as np
import torch
import pytest

from spaceteknopolivision.dataset.dataset_builder import DatasetBuilder
from spaceteknopolivision.engine.batch_predictor import BatchPredictor
from stv_net.data.negative_miner import HardNegativeVideoMiner
from stv_net.dataset.dual_dataset import STVDualDataset
from stv_net.tracker.temporal_tracker import STVTemporalTracker, STVTrack
import spaceteknopolivision.cv as scv


def test_temporal_tracker_phase_correlation_and_camshift():
    """Verify Phase Correlation CMC and CamShift appearance tracking in STVTemporalTracker."""
    tracker = STVTemporalTracker(
        high_thresh=0.3,
        low_thresh=0.1,
        skip_interval=2,
        cmc_method="phase_correlation",
        use_appearance=True
    )

    # Frame 1: Initial detection of an object
    h, w = 120, 160
    frame1 = np.ones((h, w, 3), dtype=np.uint8) * 80
    frame1[30:70, 40:80] = [200, 30, 30] # Distinct red square

    boxes = np.array([[40.0, 30.0, 80.0, 70.0]], dtype=np.float32)
    scores = np.array([0.9], dtype=np.float32)
    classes = np.array([0], dtype=np.int64)

    active_tracks = tracker.update(boxes, scores, classes, frame_rgb=frame1)
    assert len(tracker.tracks) == 1
    trk = tracker.tracks[0]
    assert trk.appearance_tracker is not None
    assert trk.appearance_tracker.initialized

    # Frame 2: Shift camera by 2 pixels right and 1 pixel down, object also shifts
    frame2 = np.ones((h, w, 3), dtype=np.uint8) * 80
    frame2[31:71, 42:82] = [200, 30, 30]

    # Test subpixel camera ego-motion via Phase Correlation
    gray1 = frame1.mean(axis=-1).astype(np.float32)
    gray2 = frame2.mean(axis=-1).astype(np.float32)
    dx, dy = tracker.estimate_camera_motion(gray1, gray2)
    assert isinstance(dx, float) and isinstance(dy, float)

    # Step without detector: should use CamShift and phase correlation propagation
    skipped_active = tracker.step_without_detector(frame_rgb=frame2)
    assert len(tracker.tracks) == 1
    assert trk.time_since_update == 0
    if trk.rotated_box is not None:
        (cx, cy), (bw, bh), angle = trk.rotated_box
        assert 35.0 < cx < 70.0
        assert 25.0 < cy < 65.0


def test_negative_miner_dct_phash_and_mog2_subtractor():
    """Verify 2D DCT pHash and MOG2 motion filtering in HardNegativeVideoMiner."""
    miner = HardNegativeVideoMiner(use_dct_phash=True, hash_threshold=5)

    # 1. Test 2D DCT pHash
    img_a = (np.random.RandomState(42).rand(64, 64) * 255).astype(np.uint8)
    img_b = img_a.copy()
    img_b[10:15, 10:15] = (img_b[10:15, 10:15] + 5).clip(0, 255) # Tiny perturbation

    hash_a = miner.compute_phash(img_a)
    hash_b = miner.compute_phash(img_b)
    dist = int(np.count_nonzero(hash_a != hash_b))
    assert dist <= 3 # Very close perceptual distance

    # Blank screen should fail entropy gate
    blank = np.zeros((64, 64), dtype=np.uint8)
    valid, reason = miner.is_frame_valid_and_unique(blank)
    assert not valid
    assert "Entropy" in reason

    # 2. Test video extraction with synthetic video
    tmpdir = tempfile.mkdtemp()
    try:
        vid_path = os.path.join(tmpdir, "test_neg.mp4")
        writer = scv.VideoWriter(vid_path, 10, (64, 64))
        for i in range(15):
            f = np.ones((64, 64, 3), dtype=np.uint8) * 100
            # Add synthetic high-frequency texture
            f[::4, ::4] = 200
            writer.write(f)
        writer.release()

        out_img_dir = os.path.join(tmpdir, "imgs")
        out_lbl_dir = os.path.join(tmpdir, "lbls")
        stats = miner.extract_from_video(
            video_path=vid_path,
            output_img_dir=out_img_dir,
            output_lbl_dir=out_lbl_dir,
            fps=5.0,
            filter_dynamic_objects=True,
            subtractor_type="mog2"
        )
        assert stats["total_read"] > 0
        assert stats["saved"] >= 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_dual_dataset_pseudo_mask_and_inpaint_aug():
    """Verify GrabCut pseudo-mask generation and Inpaint FMM augmentation in STVDualDataset."""
    # Create synthetic sample with bounding box only (no polygons)
    h, w = 64, 64
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[20:45, 20:45] = [220, 220, 220] # Foreground bright block

    samples = [{
        "uint8_rgb": img,
        "labels": [0],
        "boxes": [[0.5, 0.5, 0.4, 0.4]], # Normalized xc, yc, w, h
        "polygons": []
    }]

    # When auto_pseudo_mask is True, dataset synthesizes a GrabCut mask for the bbox
    ds = STVDualDataset(
        samples=samples,
        img_size=(64, 64),
        mask_size=(32, 32),
        enable_segm=True,
        auto_pseudo_mask=True,
        augment=True,
        augment_inpaint=True
    )

    item = ds[0]
    assert item["masks"] is not None
    assert item["masks"].shape == (1, 32, 32)
    # GrabCut should segment foreground inside the box
    assert item["masks"].sum() > 0

    # Test static method directly
    pm = STVDualDataset.generate_pseudo_mask_from_box(img, (0.5, 0.5, 0.4, 0.4), 32, 32)
    assert pm.shape == (32, 32)
    assert pm.max() == 1.0


def test_dataset_builder_fast_scharr_quality():
    """Verify DatasetBuilder image quality validation using FAST corners and Scharr edges."""
    # 1. Sharp textured image with corners and high contrast
    sharp_img = np.zeros((100, 100, 3), dtype=np.uint8)
    sharp_img[20:45, 20:45] = 255
    sharp_img[55:80, 55:80] = 255
    res_sharp = DatasetBuilder.validate_image_quality(sharp_img, min_corners=5, min_edge_density=0.002)
    assert res_sharp["valid"] is True
    assert res_sharp["corners"] >= 5
    assert res_sharp["edge_density"] > 0.002

    # 2. Blank uniform image (degenerate)
    blank_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    res_blank = DatasetBuilder.validate_image_quality(blank_img, min_corners=5, min_edge_density=0.002)
    assert res_blank["valid"] is False
    assert res_blank["corners"] == 0


def test_batch_predictor_cv_options_and_video_execution():
    """Verify BatchPredictor post-processing options and video writer loop fix."""
    tmpdir = tempfile.mkdtemp()
    try:
        # Create a synthetic image
        img_path = os.path.join(tmpdir, "test.png")
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        img[20:60, 20:60] = [255, 200, 100]
        scv.imwrite(img_path, img)

        predictor = BatchPredictor(model=None)

        # Test predict_image with refine_masks, export_obb, and inpaint_background
        out_img_path = os.path.join(tmpdir, "annotated.png")
        res = predictor.predict_image(
            image_path=img_path,
            output_path=out_img_path,
            refine_masks=True,
            export_obb=True,
            inpaint_background=True
        )
        assert os.path.exists(out_img_path)

        # Test predict_video on synthetic video
        vid_path = os.path.join(tmpdir, "test_vid.mp4")
        writer = scv.VideoWriter(vid_path, 15, (80, 80))
        for _ in range(5):
            writer.write(img)
        writer.release()

        out_vid_path = os.path.join(tmpdir, "annotated_vid.mp4")
        vid_summary = predictor.predict_video(
            video_path=vid_path,
            output_path=out_vid_path,
            max_frames=3
        )
        assert vid_summary["frames_processed"] == 3
        assert os.path.exists(out_vid_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
