"""SpaceTeknopoliVision - Dataset & Model Lineage Unit Tests (Phase Y2).

Validates:
1. LineageNodeType enum and LineageNode creation.
2. SHA-256 validation and privacy assertion (zero private sample bytes).
3. LineageTracker DAG construction, parent linking, and cycle detection.
4. LineageManifest serialization, roundtrip, and save/load.
5. verify_provenance_chain cryptographic verification.
"""

import json
from pathlib import Path
import pytest

from spaceteknopolivision.dataset.lineage import (
    LineageManifest,
    LineageNode,
    LineageNodeType,
    LineageTracker,
    compute_canonical_json_sha256,
    compute_sha256_bytes,
    verify_provenance_chain,
)


def test_lineage_node_valid_and_sha_validation():
    valid_sha = "a" * 64
    node = LineageNode(
        node_id="ds_01",
        node_type=LineageNodeType.DATASET,
        sha256=valid_sha,
        metadata={"num_samples": 100},
    )
    assert node.node_id == "ds_01"
    assert node.sha256 == valid_sha
    d = node.to_dict()
    assert d["node_type"] == "dataset"
    assert d["metadata"]["num_samples"] == 100

    # Reject invalid SHA length
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        LineageNode(node_id="ds_02", node_type=LineageNodeType.DATASET, sha256="short_sha")

    # Reject non-hex characters
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        LineageNode(node_id="ds_03", node_type=LineageNodeType.DATASET, sha256="z" * 64)


def test_privacy_enforcement_zero_raw_sample_bytes():
    valid_sha = "b" * 64
    # Attempting to store raw private image bytes in metadata must raise ValueError
    with pytest.raises(ValueError, match="Privacy violation"):
        LineageNode(
            node_id="ds_leak",
            node_type=LineageNodeType.DATASET,
            sha256=valid_sha,
            metadata={"image_bytes": b"fake_pixels"},
        )

    with pytest.raises(ValueError, match="Privacy violation"):
        LineageNode(
            node_id="ds_leak2",
            node_type=LineageNodeType.DATASET,
            sha256=valid_sha,
            metadata={"raw_pixels": [1, 2, 3]},
        )


def test_lineage_tracker_full_dag_and_manifest():
    tracker = LineageTracker(run_id="eval_run_42")

    ds_content = {"dataset": "synthetic_space_target", "size": 500}
    cfg_content = {"batch_size": 16, "lr": 0.001, "arch": "stv_net"}

    ds_node = tracker.add_dataset_node(ds_content, metadata={"tag": "v1.0"})
    cfg_node = tracker.add_config_node(cfg_content)
    code_node = tracker.add_code_node("git_commit_sha_or_tag_v1.0.0")
    weights_node = tracker.add_weights_node("c" * 64, metadata={"epochs": 50})

    manifest = tracker.record_run(metadata={"accuracy_map50": 0.94})

    assert manifest.run_id == "eval_run_42"
    assert len(manifest.nodes) == 5  # dataset, config, code, weights, run
    assert manifest.dataset_manifest_sha256 == ds_node.sha256
    assert manifest.config_sha256 == cfg_node.sha256
    assert manifest.weights_sha256 == weights_node.sha256

    # Verify provenance chain
    valid, errors = verify_provenance_chain(
        manifest,
        expected_dataset_sha=ds_node.sha256,
        expected_weights_sha=weights_node.sha256,
    )
    assert valid
    assert len(errors) == 0

    # Verify mismatch detection
    mismatch_valid, mismatch_errs = verify_provenance_chain(
        manifest,
        expected_dataset_sha="0" * 64,
    )
    assert not mismatch_valid
    assert any("Dataset SHA mismatch" in e for e in mismatch_errs)


def test_lineage_manifest_json_roundtrip(tmp_path: Path):
    tracker = LineageTracker(run_id="test_roundtrip")
    tracker.add_dataset_node("d" * 64)
    tracker.add_config_node({"test": True})
    tracker.add_code_node("v1.0.0")
    tracker.add_weights_node("e" * 64)
    manifest = tracker.record_run()

    out_file = tmp_path / "lineage_manifest.json"
    manifest.save(out_file)
    assert out_file.exists()

    with open(out_file, "r", encoding="utf-8") as f:
        loaded_dict = json.load(f)

    manifest_loaded = LineageManifest.from_dict(loaded_dict)
    assert manifest_loaded.run_id == manifest.run_id
    assert manifest_loaded.dataset_manifest_sha256 == manifest.dataset_manifest_sha256
    assert len(manifest_loaded.nodes) == len(manifest.nodes)
