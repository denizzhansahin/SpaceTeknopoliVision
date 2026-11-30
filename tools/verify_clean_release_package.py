#!/usr/bin/env python3
"""
tools/verify_clean_release_package.py
Plan 18 Faz Y12 — External Clean Release Package Auditor.

Verifies:
1. Package definition cleanliness (pyproject.toml).
2. Clean distribution state without unwanted build artifacts (.o, .so, .dylib, __pycache__).
3. Clean environment import and public symbol verification.
4. Zero forbidden computer vision trademarks in package metadata.
"""

import os
import sys
try:
    import tomllib
except ImportError:
    tomllib = None
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from spaceteknopolivision.release.package_audit import PackageAuditor
from spaceteknopolivision.release.sbom import PROHIBITED_VISION_TRADEMARKS


def audit_pyproject() -> dict:
    pyproject_path = WORKSPACE_ROOT / "pyproject.toml"
    if not pyproject_path.exists():
        raise FileNotFoundError(f"Missing pyproject.toml: {pyproject_path}")

    text = pyproject_path.read_text(encoding="utf-8")
    for mark in PROHIBITED_VISION_TRADEMARKS:
        if mark.lower() in text.lower():
            raise ValueError(f"Prohibited trademark '{mark}' found in pyproject.toml")

    return {"status": "PASS", "path": str(pyproject_path)}


def verify_clean_import():
    """Simulates a clean environment import of spaceteknopolivision."""
    import spaceteknopolivision as stv

    assert hasattr(stv, "__version__"), "Missing __version__"
    assert stv.__version__ == "1.0.0", f"Unexpected version: {stv.__version__}"

    required_symbols = [
        "VisionEngine",
        "STVResult",
        "BatchPredictor",
        "Trainer",
        "DatasetBuilder",
        "STVNetConfig",
        "STVNet",
        "cv",
        "geometry3d",
        "anomaly",
        "ocr",
        "video",
        "domain_adaptation",
        "depth",
        "monitoring",
        "security",
        "release",
    ]

    missing = [sym for sym in required_symbols if not hasattr(stv, sym)]
    if missing:
        raise AttributeError(f"Missing required public symbols in clean import: {missing}")

    # Check release subpackage functionality
    from spaceteknopolivision.release import CapabilityClaimsAuditor
    auditor = CapabilityClaimsAuditor(WORKSPACE_ROOT)
    assert auditor is not None, "Failed to instantiate CapabilityClaimsAuditor"

    return {"status": "PASS", "symbols_verified": len(required_symbols)}


def main():
    print("=" * 70)
    print(" SpaceTeknopoliVision — External Clean Release Package Auditor")
    print("=" * 70)

    # 1. Audit package cleanliness
    print("\n[Step 1/3] Auditing package file cleanliness...")
    auditor = PackageAuditor(WORKSPACE_ROOT)
    pkg_report = auditor.audit_package_cleanliness()
    if not pkg_report.passed:
        print(f"  FAIL: Unwanted build artifacts detected: {pkg_report.errors}")
        sys.exit(1)
    print(f"  [PASS] Clean package ({pkg_report.total_source_files} files, {pkg_report.total_size_bytes / 1024:.1f} KB, 0 unwanted build artifacts)")

    # 2. Audit pyproject.toml
    print("\n[Step 2/3] Auditing pyproject.toml metadata and trademark hygiene...")
    res_pyproject = audit_pyproject()
    print(f"  [PASS] pyproject.toml clean and trademark compliant.")

    # 3. Verify clean environment import
    print("\n[Step 3/3] Simulating clean environment import and symbol verification...")
    res_import = verify_clean_import()
    print(f"  [PASS] Clean environment import succeeded ({res_import['symbols_verified']} symbols verified).")

    print("\n" + "=" * 70)
    print(" [ALL PACKAGE AUDITS PASSED] External Release Package Ready!")
    print("=" * 70)


if __name__ == "__main__":
    main()
