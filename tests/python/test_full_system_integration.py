"""
Full System Integration Test Suite for SpaceTeknopoliVision.
Verifies VisionEngine, STVResult, CLI, and top-level package integration with native STV-CV.
"""

import os
import sys
import numpy as np
import torch
import pytest

import spaceteknopolivision as stv
from spaceteknopolivision.engine.vision_engine import VisionEngine, STVResult
import spaceteknopolivision.cv as stv_cv


def test_top_level_package_exports():
    """Verify that all promised top-level convenience functions are accessible."""
    assert hasattr(stv, "imread")
    assert hasattr(stv, "imwrite")
    assert hasattr(stv, "resize")
    assert hasattr(stv, "cvtColor")
    assert hasattr(stv, "fast_corner_detector")
    assert hasattr(stv, "orb_feature_engine")
    assert hasattr(stv, "sift_feature_engine")
    assert hasattr(stv, "surf_feature_engine")
    assert hasattr(stv, "grabcut_segmentation")
    assert hasattr(stv, "slic_superpixels")
    assert hasattr(stv, "active_contour_snake")
    assert hasattr(stv, "inpaint_fmm")
    assert hasattr(stv, "inpaint_navier_stokes")
    assert hasattr(stv, "calc_optical_flow_farneback")
    assert hasattr(stv, "min_area_rect")
    assert hasattr(stv, "convex_hull")
    assert hasattr(stv, "fit_ellipse")


def test_vision_engine_feature_extraction_and_matching():
    """Verify feature extraction and matching through VisionEngine."""
    engine = VisionEngine()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:60, 20:60] = 255
    img[30:50, 30:50] = 128

    # ORB
    res_orb = engine.extract_features(img, method="orb")
    assert "keypoints" in res_orb
    assert "descriptors" in res_orb
    assert res_orb["descriptors"] is not None

    # SIFT
    res_sift = engine.extract_features(img, method="sift")
    assert "keypoints" in res_sift
    assert "descriptors" in res_sift

    # SURF
    res_surf = engine.extract_features(img, method="surf")
    assert "keypoints" in res_surf
    assert "descriptors" in res_surf

    # FAST
    res_fast = engine.extract_features(img, method="fast")
    assert "keypoints" in res_fast
    assert len(res_fast["keypoints"]) > 0

    # Matching with BF
    if len(res_orb["descriptors"]) > 0:
        matches = engine.match_features(res_orb["descriptors"], res_orb["descriptors"], matcher="bf")
        assert len(matches) > 0


def test_vision_engine_segmentation_methods():
    """Verify segmentation dispatch through VisionEngine."""
    engine = VisionEngine()
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[20:60, 20:60] = [200, 50, 50]
    img[30:50, 30:50] = [50, 200, 50]

    # SLIC
    labels = engine.segment(img, method="slic", n_segments=8)
    assert labels.shape == (80, 80)
    assert len(np.unique(labels)) >= 2

    # Watershed
    ws_labels = engine.segment(img, method="watershed")
    assert ws_labels.shape == (80, 80)

    # Active Contour Snake
    snake_pts = engine.segment(img, method="snake", max_iterations=5)
    assert snake_pts.shape[1] == 2


def test_vision_engine_background_and_motion():
    """Verify background subtraction and motion estimation via VisionEngine."""
    engine = VisionEngine()
    f1 = np.zeros((64, 64, 3), dtype=np.uint8)
    f2 = np.zeros((64, 64, 3), dtype=np.uint8)
    f1[20:40, 20:40] = 255
    f2[24:44, 24:44] = 255

    # Optical flow Farneback
    flow = engine.calc_optical_flow(f1, f2, method="farneback")
    assert flow.shape == (64, 64, 2)
    assert np.any(np.abs(flow) > 0)

    # MOG2 Subtractor
    mog2 = engine.create_background_subtractor(method="mog2")
    fg = mog2.apply(f1)
    assert fg.shape == (64, 64)

    # KNN Subtractor
    knn = engine.create_background_subtractor(method="knn")
    fg_k = knn.apply(f1)
    assert fg_k.shape == (64, 64)


def test_vision_engine_geometry_and_restoration():
    """Verify geometry analysis and image restoration in VisionEngine."""
    engine = VisionEngine()

    # Convex Hull & MinAreaRect
    pts = np.array([[10, 10], [20, 10], [20, 20], [10, 20], [15, 15]], dtype=np.float32)
    hull = engine.analyze_geometry(pts, operation="hull")
    assert len(hull) >= 3

    rect = engine.analyze_geometry(pts, operation="rect")
    assert len(rect) == 3 # ((cx, cy), (w, h), angle)
    (cx, cy), (w, h), angle = rect
    assert w > 0 and h > 0

    # Ellipse fit
    theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ell_pts = np.column_stack([50 + 20 * np.cos(theta), 50 + 10 * np.sin(theta)]).astype(np.float32)
    ell = engine.analyze_geometry(ell_pts, operation="fit_ellipse")
    assert ell is not None

    # Inpaint FMM and Navier-Stokes
    img = np.ones((40, 40, 3), dtype=np.uint8) * 128
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[15:25, 15:25] = 255

    fmm_out = engine.inpaint(img, mask, method="fmm", radius=2)
    assert fmm_out.shape == (40, 40, 3)

    ns_out = engine.inpaint(img, mask, method="navier_stokes", radius=2)
    assert ns_out.shape == (40, 40, 3)


def test_stv_result_cv_post_processing():
    """Verify post-processing methods on STVResult."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:60, 30:70] = [220, 180, 100]

    boxes = torch.tensor([[30.0, 20.0, 70.0, 60.0]], dtype=torch.float32)
    scores = torch.tensor([0.95], dtype=torch.float32)
    labels = torch.tensor([0], dtype=torch.int64)

    res = STVResult(
        orig_img=img,
        boxes=boxes,
        scores=scores,
        labels=labels,
        names={0: "target"}
    )

    # 1. GrabCut refinement
    res_gc = res.refine_with_grabcut(iters=2)
    assert res_gc.masks is not None
    assert res_gc.masks.shape[0] == 1
    assert res_gc.masks.shape[1:] == (100, 100)

    # 2. Oriented Bounding Boxes (OBB)
    obbs = res_gc.get_oriented_boxes()
    assert len(obbs) == 1
    cx, cy, w, h, angle = obbs[0]
    assert w > 0 and h > 0

    # 3. Convex Hulls
    hulls = res_gc.compute_convex_hulls()
    assert len(hulls) == 1
    assert len(hulls[0]) >= 3

    # 4. Inpaint objects
    cleaned = res_gc.inpaint_objects(mode="fmm", radius=2)
    assert cleaned.shape == (100, 100, 3)


def test_cli_cv_execution(tmp_path):
    """Verify CLI cv subcommands dispatch properly."""
    import subprocess
    img_path = str(tmp_path / "test.ppm")
    mask_path = str(tmp_path / "mask.ppm")
    out_path = str(tmp_path / "out.ppm")

    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[10:30, 10:30] = 200
    with open(img_path, "wb") as f:
        f.write(f"P6\n40 40\n255\n".encode("ascii"))
        f.write(img.tobytes())

    mask = np.zeros((40, 40, 3), dtype=np.uint8)
    mask[15:25, 15:25] = 255
    with open(mask_path, "wb") as f:
        f.write(f"P6\n40 40\n255\n".encode("ascii"))
        f.write(mask.tobytes())

    # 1. features
    cmd = [sys.executable, "-m", "spaceteknopolivision.cli", "cv", "features", "--source", img_path, "--method", "fast", "--output", out_path]
    ret = subprocess.run(cmd, capture_output=True, text=True)
    assert ret.returncode == 0
    assert "STV-CV Native Pipeline [FEATURES]" in ret.stdout

    # 2. inpaint
    cmd_inp = [sys.executable, "-m", "spaceteknopolivision.cli", "cv", "inpaint", "--source", img_path, "--mask", mask_path, "--method", "fmm", "--output", out_path]
    ret_inp = subprocess.run(cmd_inp, capture_output=True, text=True)
    assert ret_inp.returncode == 0
    assert "STV-CV Native Pipeline [INPAINT]" in ret_inp.stdout
