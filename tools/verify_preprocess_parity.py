#!/usr/bin/env python3
"""SpaceTeknopoliVision - Preprocess & Coordinate Parity Verification Tool (Phase X1).

Verifies that TransformRecord calculations and coordinate restorations
are mathematically exact, invertible, and agree on golden test cases.
"""

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from spaceteknopolivision.vision.contracts import TransformRecord
from spaceteknopolivision.vision.coordinate_frames import BoundingBox, Point2D, RotatedBox
from spaceteknopolivision.vision.transforms import (
    letterbox_image,
    restore_boxes,
    restore_mask,
    restore_polygons,
    restore_rotated_boxes,
)


def verify_golden_cases(golden_file: Path) -> dict:
    if not golden_file.is_file():
        raise FileNotFoundError(f"Golden cases file not found: {golden_file}")

    cases = []
    with open(golden_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))

    results = []
    max_coord_error = 0.0

    for c in cases:
        case_id = c["case_id"]
        src_hw = tuple(c["src_hw"])
        target_hw = tuple(c["target_hw"])
        expected_pad = tuple(c["expected_pad_ltrb"])
        expected_scale = tuple(c["expected_scale_xy"])

        rec = TransformRecord.create_letterbox(src_hw, target_hw)

        # 1. Check padding parity
        pad_match = (rec.pad_ltrb == expected_pad)
        scale_err_x = abs(rec.scale_xy[0] - expected_scale[0])
        scale_err_y = abs(rec.scale_xy[1] - expected_scale[1])
        scale_match = (scale_err_x < 1e-5 and scale_err_y < 1e-5)

        # 2. Test invertible point round-trip
        src_h, src_w = src_hw
        test_points = [
            (0.0, 0.0),
            (float(src_w), float(src_h)),
            (src_w * 0.5, src_h * 0.5),
            (src_w * 0.25, src_h * 0.75),
        ]
        point_roundtrip_ok = True
        for px, py in test_points:
            nx, ny = rec.source_to_net_xy(px, py)
            rx, ry = rec.net_to_source_xy(nx, ny)
            err = math.hypot(rx - px, ry - py)
            if err > max_coord_error:
                max_coord_error = err
            if err > 1e-4:
                point_roundtrip_ok = False

        # 3. Test invertible bounding box restoration
        box = BoundingBox(src_w * 0.1, src_h * 0.1, src_w * 0.9, src_h * 0.9)
        nx1, ny1 = rec.source_to_net_xy(box.x1, box.y1)
        nx2, ny2 = rec.source_to_net_xy(box.x2, box.y2)
        net_box = BoundingBox(nx1, ny1, nx2, ny2)
        restored_box = restore_boxes([net_box], rec, clip=True)[0]
        box_err = (
            abs(restored_box.x1 - box.x1) +
            abs(restored_box.y1 - box.y1) +
            abs(restored_box.x2 - box.x2) +
            abs(restored_box.y2 - box.y2)
        )
        box_roundtrip_ok = (box_err < 1e-4)

        # 4. Test invertible RotatedBox restoration
        rbox = RotatedBox(src_w * 0.5, src_h * 0.5, src_w * 0.4, src_h * 0.3, 35.0)
        net_center = rec.source_to_net_xy(rbox.cx, rbox.cy)
        net_rbox = RotatedBox(
            net_center[0], net_center[1],
            rbox.width * rec.scale_xy[0], rbox.height * rec.scale_xy[1],
            rbox.angle_deg
        )
        restored_rbox = restore_rotated_boxes([net_rbox], rec)[0]
        rbox_err = (
            abs(restored_rbox.cx - rbox.cx) +
            abs(restored_rbox.cy - rbox.cy) +
            abs(restored_rbox.width - rbox.width) +
            abs(restored_rbox.height - rbox.height)
        )
        rbox_roundtrip_ok = (rbox_err < 1e-4)

        case_ok = pad_match and scale_match and point_roundtrip_ok and box_roundtrip_ok and rbox_roundtrip_ok
        results.append({
            "case_id": case_id,
            "status": "PASS" if case_ok else "FAIL",
            "pad_match": pad_match,
            "scale_match": scale_match,
            "point_roundtrip_ok": point_roundtrip_ok,
            "box_roundtrip_ok": box_roundtrip_ok,
            "rbox_roundtrip_ok": rbox_roundtrip_ok,
        })

    passed_count = sum(1 for r in results if r["status"] == "PASS")
    return {
        "total_cases": len(cases),
        "passed_cases": passed_count,
        "failed_cases": len(cases) - passed_count,
        "max_coord_error": max_coord_error,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify Preprocess & Coordinate Parity")
    parser.add_argument(
        "--golden",
        type=Path,
        default=WORKSPACE_ROOT / "tests" / "golden" / "preprocess_cases.jsonl",
        help="Path to golden cases jsonl file",
    )
    args = parser.parse_args()

    print("=" * 65)
    print(" SpaceTeknopoliVision - Preprocess & Coordinate Parity Verifier")
    print("=" * 65)
    print(f"Loading golden cases: {args.golden}")

    res = verify_golden_cases(args.golden)
    for r in res["results"]:
        status_symbol = "[OK]" if r["status"] == "PASS" else "[FAIL]"
        print(f"  {status_symbol} {r['case_id']:<20} -> status: {r['status']}")

    print("\nSummary:")
    print(f"  Passed: {res['passed_cases']}/{res['total_cases']}")
    print(f"  Max Coord Error: {res['max_coord_error']:.6e} px")

    if res["failed_cases"] == 0:
        print("\n[PARITY VERIFICATION PASSED] 100% Invertible Parity Verified.")
        sys.exit(0)
    else:
        print(f"\n[PARITY VERIFICATION FAILED] {res['failed_cases']} cases failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
