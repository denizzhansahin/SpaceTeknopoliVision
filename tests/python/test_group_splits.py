"""SpaceTeknopoliVision - Group Split & Split Leakage Audit Unit Tests (Phase Y2).

Validates:
1. GroupSplitter ensures group contiguity (zero cross-split group leakage).
2. SplitAuditor detects zero leakage on clean splits.
3. SplitAuditor catches injected group leakage and exact duplicate content across splits.
4. Near-duplicate perceptual hash cross-split detection.
5. Jensen-Shannon divergence measurement and SplitAuditReport serialization.
"""

from pathlib import Path
import pytest

from spaceteknopolivision.dataset.manifest import (
    AnnotationRecord,
    AnnotationType,
    DatasetManifest,
    SampleRecord,
    SplitKind,
)
from spaceteknopolivision.dataset.splits import (
    GroupSplitter,
    SplitAuditor,
    SplitAuditReport,
    compute_jensen_shannon_divergence,
)


def create_mock_manifest(num_sequences: int = 10, samples_per_seq: int = 4) -> DatasetManifest:
    samples = {}
    for s_idx in range(num_sequences):
        seq_id = f"seq_{s_idx:02d}"
        for i in range(samples_per_seq):
            sid = f"sample_{s_idx:02d}_{i:02d}"
            # Unique SHA per sample by default
            sha = f"sha_{s_idx:02d}_{i:02d}".ljust(64, "0")
            ann = AnnotationRecord(class_id=s_idx % 3)
            samples[sid] = SampleRecord(
                sample_id=sid,
                file_path=f"path/{sid}.ppm",
                image_hash=sha,
                split=SplitKind.TRAIN,
                source_group=seq_id,
                metadata={"sequence_id": seq_id, "phash": 1000 + s_idx * 10 + i},
                annotations=[ann],
            )
    return DatasetManifest(dataset_name="test_manifest", samples=samples)


def test_group_splitter_preserves_group_contiguity():
    manifest = create_mock_manifest(num_sequences=10, samples_per_seq=4)
    split_manifest = GroupSplitter.split(
        manifest,
        group_key="sequence_id",
        ratios={"train": 0.60, "val": 0.20, "test": 0.20},
        seed=123,
    )

    # Verify that every sample in any sequence has the EXACT same split
    seq_to_splits = {}
    for s in split_manifest.samples.values():
        seq = s.source_group
        if seq not in seq_to_splits:
            seq_to_splits[seq] = set()
        seq_to_splits[seq].add(s.split.value)

    for seq, splits in seq_to_splits.items():
        assert len(splits) == 1, f"Sequence {seq} was leaked across multiple splits: {splits}"

    # Verify audit reports PASS
    audit = SplitAuditor.audit(split_manifest)
    assert audit.status == "PASS"
    assert not audit.group_leakage_detected
    assert len(audit.group_violations) == 0


def test_split_auditor_catches_group_leakage():
    manifest = create_mock_manifest(num_sequences=4, samples_per_seq=2)
    # Deliberately pollute splits: sample_00_00 in train, sample_00_01 in val
    manifest.samples["sample_00_00"].split = SplitKind.TRAIN
    manifest.samples["sample_00_01"].split = SplitKind.VAL

    audit = SplitAuditor.audit(manifest)
    assert audit.status == "FAIL"
    assert audit.group_leakage_detected
    assert len(audit.group_violations) >= 1
    assert any(v["group_id"] == "seq_00" for v in audit.group_violations)


def test_split_auditor_catches_exact_duplicates():
    manifest = create_mock_manifest(num_sequences=4, samples_per_seq=2)
    # Make sample in train and sample in val share identical image SHA
    shared_sha = "f" * 64
    manifest.samples["sample_01_00"].split = SplitKind.TRAIN
    manifest.samples["sample_01_00"].image_hash = shared_sha

    manifest.samples["sample_02_00"].split = SplitKind.VAL
    manifest.samples["sample_02_00"].image_hash = shared_sha

    audit = SplitAuditor.audit(manifest)
    assert audit.status == "FAIL"
    assert audit.exact_duplicates_across_splits >= 1


def test_split_auditor_near_duplicates_phash():
    manifest = create_mock_manifest(num_sequences=2, samples_per_seq=1)
    s1 = manifest.samples["sample_00_00"]
    s2 = manifest.samples["sample_01_00"]
    s1.split = SplitKind.TRAIN
    s2.split = SplitKind.VAL

    # Assign nearly identical perceptual hashes (Hamming distance = 1)
    # 0b1000 vs 0b1001
    phashes = {s1.sample_id: 0b1000, s2.sample_id: 0b1001}

    audit = SplitAuditor.audit(manifest, sample_phashes=phashes, phash_threshold=2)
    assert audit.near_duplicates_across_splits == 1


def test_jensen_shannon_divergence():
    p = {0: 10.0, 1: 10.0}
    q = {0: 10.0, 1: 10.0}
    # Identical distributions have JSD = 0
    assert pytest.approx(compute_jensen_shannon_divergence(p, q), 1e-4) == 0.0

    # Completely disjoint distributions
    p_disjoint = {0: 10.0}
    q_disjoint = {1: 10.0}
    jsd = compute_jensen_shannon_divergence(p_disjoint, q_disjoint)
    assert jsd > 0.5


def test_split_audit_report_serialization(tmp_path: Path):
    manifest = create_mock_manifest(num_sequences=4, samples_per_seq=2)
    split_manifest = GroupSplitter.split(manifest, seed=42)
    audit = SplitAuditor.audit(split_manifest)

    out_file = tmp_path / "split_audit.json"
    audit.save(out_file)
    assert out_file.exists()

    d = audit.to_dict()
    assert d["status"] == "PASS"
    assert "class_distribution_js_divergence" in d
    assert "group_violations_count" in d
