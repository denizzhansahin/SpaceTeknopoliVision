#!/usr/bin/env python3
"""Example 01: Onboarding, Profile Selection, and Camera Calibration Sanity Check.

Phase 23 Public API Example.
"""

from __future__ import annotations

import json
from spaceteknopolivision.spatial.operator import (
    CalibrationChecker,
    CalibrationSanityStatus,
    ProfileType,
)


def main() -> None:
    print("[STV Example 01] Running Spatial Onboarding & Calibration Checker...")

    # 1. Evaluate nominal RGB-D camera intrinsics (640x480, fx=525, fy=525)
    report = CalibrationChecker.check_intrinsics(
        width=640,
        height=480,
        fx=525.0,
        fy=525.0,
        cx=320.0,
        cy=240.0,
        distortion={"k1": 0.01, "k2": -0.005, "p1": 0.0, "p2": 0.0},
        depth_bounds=(0.2, 8.0),
        profile=ProfileType.ROBOTICS_RGBD,
    )

    print(f"Status       : {report.status.value}")
    print(f"Valid        : {report.is_valid}")
    print(f"HFOV / VFOV  : {report.hfov_deg:.1f}° / {report.vfov_deg:.1f}°")
    print(f"Remediation  : {report.remediation_action}")
    assert report.is_valid is True
    assert report.status == CalibrationSanityStatus.VALID

    # 2. Evaluate invalid intrinsics (principal point out of bounds)
    invalid_report = CalibrationChecker.check_intrinsics(
        width=640,
        height=480,
        fx=525.0,
        fy=525.0,
        cx=900.0,  # outside width
        cy=240.0,
    )
    print(f"\nInvalid Case Status: {invalid_report.status.value}")
    print(f"Actionable Fix     : {invalid_report.remediation_action}")
    assert invalid_report.is_valid is False
    assert invalid_report.status == CalibrationSanityStatus.INVALID_INTRINSICS

    print("[STV Example 01] Successfully completed!")


if __name__ == "__main__":
    main()
