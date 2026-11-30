"""
tests/python/test_release_hardening.py
Unit tests for Phase X9 release hardening: soak memory stability, SPDX 2.3 SBOM,
zero forbidden trademark compliance, API backward compatibility, and package audit.
"""

import gc
import json
from pathlib import Path
import pytest
import numpy as np

from spaceteknopolivision.release.sbom import (
    SBOMGenerator,
    PROHIBITED_VISION_TRADEMARKS,
)
from spaceteknopolivision.release.provenance import (
    DatasetProvenance,
    ModelProvenanceCard,
    SafeCheckpointVerifier,
)
from spaceteknopolivision.release.api_compat import (
    APICompatibilityChecker,
)
from spaceteknopolivision.release.package_audit import (
    PackageAuditor,
)


def test_soak_memory_stability_python():
    """Verifies that 250 iterative execution cycles do not cause runaway memory growth."""
    from spaceteknopolivision.vision.graph import VisionPipeline
    from spaceteknopolivision.scheduler import MemoryLifetimePlanner

    gc.collect()
    initial_objs = len(gc.get_objects())

    for i in range(250):
        planner = MemoryLifetimePlanner()
        planner.add_buffer(f"b{i}_1", "conv", 1024, 0, 1)
        planner.add_buffer(f"b{i}_2", "relu", 1024, 2, 3)
        plan = planner.plan_arena_offsets()
        assert plan.valid

    gc.collect()
    final_objs = len(gc.get_objects())
    # Bounded object delta (allowing for minor internal caching)
    delta = abs(final_objs - initial_objs)
    assert delta < 500


def test_spdx_sbom_generation():
    generator = SBOMGenerator()
    sbom = generator.generate_spdx_sbom()

    assert sbom["spdxVersion"] == "SPDX-2.3"
    assert sbom["SPDXID"] == "SPDXRef-DOCUMENT"
    assert len(sbom["packages"]) >= 5  # STV + 4 declared dependencies
    assert len(sbom["relationships"]) >= 5

    # Verify primary package
    pkg0 = sbom["packages"][0]
    assert pkg0["name"] == "spaceteknopolivision"
    assert pkg0["packageLicenseConcluded"] == "STV-PRAL"


def test_zero_forbidden_trademarks():
    generator = SBOMGenerator()
    violations = generator.scan_for_forbidden_trademarks()

    if violations:
        msg = f"Forbidden vision library trademark violations found ({len(violations)}):\n"
        for v in violations:
            msg += f"  - {v['file']}:{v['line']} -> {v['trademark']}: {v['snippet']}\n"
        pytest.fail(msg)

    assert len(violations) == 0


def test_public_api_compatibility():
    checker = APICompatibilityChecker()
    res = checker.check_compatibility()

    assert res.is_compatible, (
        f"API breaking change detected!\n"
        f"Missing C++ headers: {res.missing_cpp_headers}\n"
        f"Missing Python symbols: {res.missing_python_symbols}"
    )
    assert len(res.missing_cpp_headers) == 0
    assert len(res.missing_python_symbols) == 0
    assert res.current_cpp_count >= res.baseline_cpp_count
    assert res.current_py_count >= res.baseline_py_count


def test_package_cleanliness_audit():
    auditor = PackageAuditor()
    report = auditor.audit_package_cleanliness()

    assert report.passed, f"Package audit failed: {report.errors}, unwanted: {report.unwanted_files}"
    assert report.pyproject_valid
    assert len(report.unwanted_files) == 0
    assert report.total_source_files > 0
    assert report.total_size_bytes > 0


def test_nist_ai_rmf_model_provenance():
    ds_prov = DatasetProvenance(
        dataset_name="AgroAlert-Leaf-v1",
        dataset_version="1.0.0",
        data_source_origin="SpaceTek Field Cameras",
        license_or_consent="Proprietary Commercial Consent",
        sha256_checksum="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        num_samples=15000,
        domains=["clear_sky", "dusty_wind", "overcast", "golden_hour"],
    )

    card = ModelProvenanceCard(
        model_id="stv.agroalert.detector.v1",
        architecture_name="STV-Net-Small",
        revision="r17.4",
        creation_date_utc="2026-10-18T00:00:00Z",
        author="Denizhan Sahin",
        intended_use="Real-time agricultural crop disease detection and mask boundary estimation",
        out_of_scope_use="Medical diagnosis or high-altitude aerial reconnaissance without recalibration",
        training_dataset=ds_prov,
        validation_metrics={"mAP50": 0.885, "mAP50_95": 0.692},
        calibration_metrics={"ECE": 0.021, "Brier": 0.043, "NLL": 0.115},
        known_failure_modes=["High false negatives under intense water-droplet camera occlusion"],
    )

    d = card.to_dict()
    assert d["model_id"] == "stv.agroalert.detector.v1"
    assert d["training_dataset"]["name"] == "AgroAlert-Leaf-v1"
    assert d["compliance"] == "NIST AI Risk Management Framework (NIST AI RMF 1.0)"
    assert d["calibration_metrics"]["ECE"] == 0.021


def test_safe_checkpoint_verification(tmp_path: Path):
    # 1. Test STVM safe header
    safe_stvm = tmp_path / "model.stvm"
    safe_stvm.write_bytes(b"STVM" + b"\x00" * 124)
    res_safe = SafeCheckpointVerifier.inspect_checkpoint_safety(safe_stvm)
    assert res_safe["safe"]
    assert res_safe["format"] == "STVM"

    # 2. Test dangerous pickle detection
    unsafe_pkl = tmp_path / "model.pkl"
    unsafe_pkl.write_bytes(b"\x80\x04\x95" + b"\x00" * 20)  # Protocol 4 pickle header
    res_unsafe = SafeCheckpointVerifier.inspect_checkpoint_safety(unsafe_pkl)
    assert not res_unsafe["safe"]
    assert res_unsafe["format"] == "pickle"
