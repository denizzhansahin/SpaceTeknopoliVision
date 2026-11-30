"""Unit and Integration Tests for Phase 17: Controlled Self-Learning and Feedback Pipeline.

Conforms to Planlama-19 Section 16, Section 24 Faz 17, SPAT-CAP-12 & ADR-0018:
- Active learning acquisition scoring A(x) and ranking;
- Perceptual hash near-duplicate rejection and sequence quota limits;
- Human-in-the-loop review workflow, consent and rejection reasons taxonomy;
- Sequence-level train/val/test split isolation and SplitLeakageError detection;
- Rule: Prohibits un-reviewed raw pseudo-labels from entering production datasets;
- Model benchmark evaluation gate with automated rollback trigger;
- CLI command parity.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pytest

from spaceteknopolivision.spatial.learning import (
    CandidateSample,
    ControlledFeedbackPipeline,
    DatasetManifest,
    ModelEvaluationReport,
    RawPseudoLabelRejectionError,
    RejectReason,
    ReviewRecord,
    ReviewStatus,
    SpatialActiveLearningQueue,
    SpatialSplitLeakageGuard,
    SplitLeakageError,
)


def test_active_learning_acquisition_ranking(tmp_path: Path):
    """Verifies multi-criteria acquisition score formula and descending priority ranking."""
    db_file = tmp_path / "acq_test.db"
    queue = SpatialActiveLearningQueue(str(db_file))

    # Expected formula: (0.4*u + 0.3*d + 0.15*a + 0.15*g) / (c + 0.01)
    s1 = CandidateSample(
        sample_id="s1",
        session_id="sess_01",
        sequence_id="seq_01",
        frame_idx=10,
        uncertainty=0.9,
        diversity=0.8,
        disagreement=0.2,
        coverage_deficit=0.5,
        labeling_cost=1.0,
        perceptual_hash=0x1111,
    )
    s2 = CandidateSample(
        sample_id="s2",
        session_id="sess_01",
        sequence_id="seq_02",
        frame_idx=20,
        uncertainty=0.2,
        diversity=0.2,
        disagreement=0.0,
        coverage_deficit=0.1,
        labeling_cost=1.0,
        perceptual_hash=0x2222,
    )

    assert queue.push_sample(s1) is True
    assert queue.push_sample(s2) is True

    # S1 score: (0.4*0.9 + 0.3*0.8 + 0.15*0.2 + 0.15*0.5) / 1.01 = (0.36 + 0.24 + 0.03 + 0.075) / 1.01 = 0.705 / 1.01 = 0.6980
    assert abs(s1.acquisition_score - 0.6980) < 1e-3

    # Ranking
    candidates = queue.list_candidates()
    assert len(candidates) == 2
    assert candidates[0].sample_id == "s1"
    assert candidates[1].sample_id == "s2"
    assert candidates[0].acquisition_score > candidates[1].acquisition_score


def test_near_duplicate_and_quota_rejection(tmp_path: Path):
    """Near-duplicate perceptual hashes (< 4 bits) and sequence quotas are rejected."""
    db_file = tmp_path / "dedup_test.db"
    queue = SpatialActiveLearningQueue(str(db_file), max_per_sequence=2, min_hamming_distance=4)

    # 1. First sample accepted
    s1 = CandidateSample("s1", "sess", "seq_A", 1, perceptual_hash=0x0001)
    assert queue.push_sample(s1) is True
    assert queue.count() == 1

    # 2. Near-duplicate rejected (diff=1 bit < 4)
    s2_dup = CandidateSample("s2", "sess", "seq_A", 2, perceptual_hash=0x0003)
    assert queue.push_sample(s2_dup) is False
    assert queue.count() == 1

    # 3. Distinct sample accepted (diff >= 4 bits)
    s3_ok = CandidateSample("s3", "sess", "seq_A", 3, perceptual_hash=0x00FF)
    assert queue.push_sample(s3_ok) is True
    assert queue.count() == 2

    # 4. Sequence quota limit (max 2 per sequence) reached for seq_A
    s4_quota = CandidateSample("s4", "sess", "seq_A", 4, perceptual_hash=0x0FFF)
    assert queue.push_sample(s4_quota) is False
    assert queue.count() == 2

    # 5. Distinct sample from seq_B accepted
    s5_seq_b = CandidateSample("s5", "sess", "seq_B", 1, perceptual_hash=0x0FFF)
    assert queue.push_sample(s5_seq_b) is True
    assert queue.count() == 3


def test_human_review_workflow_and_rejection_reasons(tmp_path: Path):
    """Human review workflow: valid acceptance requires label, rejection requires reason."""
    db_file = tmp_path / "review_test.db"
    queue = SpatialActiveLearningQueue(str(db_file))
    pipeline = ControlledFeedbackPipeline(queue=queue)

    s1 = CandidateSample("cand_01", "sess", "seq_1", 10, suggested_label="phone")
    s2 = CandidateSample("cand_02", "sess", "seq_2", 20, suggested_label="laptop")
    queue.push_sample(s1)
    queue.push_sample(s2)

    # Acceptance requires assigned_label
    with pytest.raises(ValueError, match="assigned_label"):
        pipeline.review_sample("cand_01", decision="ACCEPT", assigned_label=None)

    # Successful acceptance
    ok1 = pipeline.review_sample("cand_01", decision="ACCEPT", assigned_label="iPhone 15 Pro", notes="Confirmed by curator")
    assert ok1 is True
    rec1 = queue.get_sample("cand_01")
    assert rec1.status == ReviewStatus.ACCEPTED
    assert rec1.confirmed_label == "iPhone 15 Pro"

    # Rejection requires reason
    with pytest.raises(ValueError, match="rejection_reason"):
        pipeline.review_sample("cand_02", decision="REJECT", rejection_reason=None)

    # Successful rejection with reason
    ok2 = pipeline.review_sample(
        "cand_02",
        decision="REJECT",
        rejection_reason=RejectReason.BLUR_OR_LOW_QUALITY,
        notes="Severe motion blur",
    )
    assert ok2 is True
    rec2 = queue.get_sample("cand_02")
    assert rec2.status == ReviewStatus.REJECTED


def test_sequence_level_split_isolation_and_leakage_guard():
    """Enforces that entire sequences are placed in either train, val, or test without leakage."""
    guard = SpatialSplitLeakageGuard(min_hamming_distance=4)

    # Create 8 samples across 4 distinct sequences
    samples = [
        CandidateSample("s1_1", "sess_A", "seq_01", 1, perceptual_hash=0x000F),
        CandidateSample("s1_2", "sess_A", "seq_01", 2, perceptual_hash=0x000E),
        CandidateSample("s2_1", "sess_A", "seq_02", 1, perceptual_hash=0x00F0),
        CandidateSample("s2_2", "sess_A", "seq_02", 2, perceptual_hash=0x00E0),
        CandidateSample("s3_1", "sess_B", "seq_03", 1, perceptual_hash=0x0F00),
        CandidateSample("s3_2", "sess_B", "seq_03", 2, perceptual_hash=0x0E00),
        CandidateSample("s4_1", "sess_B", "seq_04", 1, perceptual_hash=0xF000),
        CandidateSample("s4_2", "sess_B", "seq_04", 2, perceptual_hash=0xE000),
    ]

    manifest = guard.build_splits(samples, partition_key="sequence_id")

    # Verify all splits are non-empty
    assert len(manifest.train_samples) > 0
    assert len(manifest.val_samples) > 0
    assert len(manifest.test_samples) > 0

    # Invariant: Each sequence must appear in EXACTLY ONE split!
    samples_lookup = {s.sample_id: s for s in samples}
    train_seqs = {samples_lookup[sid].sequence_id for sid in manifest.train_samples}
    val_seqs = {samples_lookup[sid].sequence_id for sid in manifest.val_samples}
    test_seqs = {samples_lookup[sid].sequence_id for sid in manifest.test_samples}

    assert len(train_seqs & val_seqs) == 0
    assert len(train_seqs & test_seqs) == 0
    assert len(val_seqs & test_seqs) == 0

    # Negative test: Inject artificial split leakage
    leaky_manifest = DatasetManifest(
        manifest_id="leaky",
        dataset_name="leaky_dataset",
        created_at_utc="2026-10-20T00:00:00Z",
        train_samples=["s1_1"],
        val_samples=["s1_2"],  # s1_1 and s1_2 share seq_01!
        test_samples=["s2_1"],
        partition_key="sequence_id",
    )
    with pytest.raises(SplitLeakageError, match="Sequence partition leakage"):
        guard.verify_split_leakage(leaky_manifest, samples_lookup)


def test_no_raw_pseudo_labels_in_production_dataset(tmp_path: Path):
    """Rule: No raw pseudo-label goes into production training set without human review."""
    db_file = tmp_path / "raw_leak.db"
    queue = SpatialActiveLearningQueue(str(db_file))
    pipeline = ControlledFeedbackPipeline(queue=queue)

    # 3 samples proposed by model (PENDING_REVIEW)
    for i in range(1, 4):
        queue.push_sample(CandidateSample(f"raw_{i}", "sess", f"seq_{i}", i, suggested_label="book"))

    assert queue.count(ReviewStatus.PENDING_REVIEW) == 3

    # Exporting dataset before review yields empty manifest (no unverified pseudo-labels allowed!)
    empty_manifest = pipeline.export_curated_dataset(dataset_name="empty_test")
    assert len(empty_manifest.train_samples) == 0
    assert len(empty_manifest.val_samples) == 0
    assert len(empty_manifest.test_samples) == 0

    # Human reviews 2 samples: 1 accepted, 1 rejected
    pipeline.review_sample("raw_1", decision="ACCEPT", assigned_label="Hardcover Book")
    pipeline.review_sample("raw_2", decision="REJECT", rejection_reason=RejectReason.FALSE_POSITIVE)

    # Exporting now contains strictly the accepted sample
    out_file = tmp_path / "curated_manifest.json"
    manifest = pipeline.export_curated_dataset(dataset_name="production_v1", output_manifest_path=str(out_file))

    assert out_file.exists()
    all_exported = set(manifest.train_samples + manifest.val_samples + manifest.test_samples)
    assert "raw_1" in all_exported
    assert "raw_2" not in all_exported
    assert "raw_3" not in all_exported


def test_model_regression_gate_and_rollback():
    """Model evaluation quality gate blocks release and flags rollback on benchmark regression."""
    pipeline = ControlledFeedbackPipeline()

    base_metrics = {"mAP": 0.850, "recall": 0.900, "accuracy": 0.920}

    # Case 1: Healthy candidate with zero regression
    cand_good = {"mAP": 0.865, "recall": 0.905, "accuracy": 0.925}
    rep_good = pipeline.evaluate_candidate_model(
        baseline_version="v1.0",
        candidate_version="v1.1-good",
        baseline_metrics=base_metrics,
        candidate_metrics=cand_good,
        max_allowed_regression=0.01,
    )
    assert rep_good.release_approved is True
    assert rep_good.regression_detected is False
    assert rep_good.rollback_available is False

    # Case 2: Regressed candidate (mAP dropped from 0.850 to 0.820, drop = 0.03 > 0.01 tolerance)
    cand_bad = {"mAP": 0.820, "recall": 0.910, "accuracy": 0.925}
    rep_bad = pipeline.evaluate_candidate_model(
        baseline_version="v1.0",
        candidate_version="v1.1-bad",
        baseline_metrics=base_metrics,
        candidate_metrics=cand_bad,
        max_allowed_regression=0.01,
    )
    assert rep_bad.release_approved is False
    assert rep_bad.regression_detected is True
    assert rep_bad.rollback_available is True
    assert "mAP" in rep_bad.reason
    assert "Rollback" in rep_bad.reason


def test_cli_learning_commands(tmp_path: Path, monkeypatch, capsys):
    """CLI parity: session learning queue-add, list-candidates, review, export-dataset, evaluate-candidate."""
    import sys
    from spaceteknopolivision.cli import main

    db_file = tmp_path / "cli_learning.db"

    # 1. queue-add
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv", "session", "learning", "queue-add",
            "--sample-id", "cli_s1",
            "--session", "sess_01",
            "--sequence", "seq_01",
            "--uncertainty", "0.85",
            "--diversity", "0.70",
            "--hash", "0xABCD",
            "--suggested-label", "mug",
            "--db", str(db_file),
        ],
    )
    main()
    out1 = capsys.readouterr().out
    assert "ACCEPTED_TO_QUEUE" in out1
    assert "cli_s1" in out1

    # 2. list-candidates --json
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv", "session", "learning", "list-candidates",
            "--db", str(db_file),
            "--json",
        ],
    )
    main()
    out2 = capsys.readouterr().out
    items = json.loads(out2)
    assert len(items) == 1
    assert items[0]["sample_id"] == "cli_s1"

    # 3. review (accept)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv", "session", "learning", "review",
            "--sample-id", "cli_s1",
            "--decision", "accept",
            "--label", "Coffee Mug",
            "--db", str(db_file),
        ],
    )
    main()
    out3 = capsys.readouterr().out
    assert "SUCCESS" in out3
    assert "Coffee Mug" in out3

    # 4. export-dataset
    out_manifest = tmp_path / "cli_manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv", "session", "learning", "export-dataset",
            "--dataset-name", "cli_curated",
            "--output", str(out_manifest),
            "--db", str(db_file),
        ],
    )
    main()
    out4 = capsys.readouterr().out
    assert "Curated Dataset Export" in out4
    assert out_manifest.exists()

    # 5. evaluate-candidate
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stv", "session", "learning", "evaluate-candidate",
            "--baseline-score", "0.85",
            "--candidate-score", "0.80",
            "--metric-name", "mAP",
            "--tolerance", "0.01",
            "--json",
        ],
    )
    main()
    out5 = capsys.readouterr().out
    eval_rep = json.loads(out5)
    assert eval_rep["release_approved"] is False
    assert eval_rep["regression_detected"] is True
    assert eval_rep["rollback_available"] is True
