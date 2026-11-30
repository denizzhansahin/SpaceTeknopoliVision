"""SpaceTeknopoliVision - Representation, Embeddings & Retrieval Verification Suite (Phase 11).

Tests:
1. Schema integrity & strict L2 unit-sphere normalization.
2. Baseline visual image and ROI crop feature encoder.
3. Exact cosine search reference index and serialization.
4. Native Inverted File (IVF-Flat) ANN index adapter.
5. Retrieval benchmark, Recall@K, latency, and memory profiling.
6. Model version namespace partitioning and migration pipeline.
7. Multi-tenant access control and cascading hard deletion.
8. Non-destructive near-duplicate evaluation and audit reporting.
9. Two-stage retrieval re-ranking with original score preservation.
10. High-level VisionEngine API and CLI indexing / retrieval integration.
"""

from pathlib import Path
import json
import numpy as np
import pytest

from spaceteknopolivision.embeddings import (
    BaselineVisualEncoder,
    EmbeddingRecord,
    ExactCosineIndex,
    IncompatibleEmbeddingError,
    InvertedFileIndex,
    NearDuplicateEvaluator,
    PartitionedVectorStore,
    RetrievalHit,
    RetrievalReranker,
    VectorAccessController,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_retrieval_metrics,
    cosine_distance,
    cosine_similarity,
    l2_normalize,
    run_retrieval_benchmark,
    validate_compatibility,
)
from spaceteknopolivision.engine.vision_engine import VisionEngine


def test_schema_and_l2_normalization():
    """1. Validates vector schema, strict L2 normalization, and compatibility checks."""
    raw = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    norm = l2_normalize(raw)
    assert np.linalg.norm(norm) == pytest.approx(1.0, abs=1e-6)
    assert norm[0] == pytest.approx(0.6, abs=1e-6)
    assert norm[1] == pytest.approx(0.8, abs=1e-6)

    rec = EmbeddingRecord(
        vector=raw,
        model_id="stv_test_model",
        model_version="1.0.0",
        dimension=3,
        source_asset_id="test_001",
    )
    assert np.linalg.norm(rec.vector) == pytest.approx(1.0, abs=1e-6)
    assert rec.dimension == 3

    # Check dictionary serialization
    d = rec.to_dict()
    assert d["source_asset_id"] == "test_001"
    assert d["model_id"] == "stv_test_model"

    # Incompatibility test: mismatched version
    rec_diff_ver = EmbeddingRecord(
        vector=raw,
        model_id="stv_test_model",
        model_version="2.0.0",
        dimension=3,
    )
    with pytest.raises(IncompatibleEmbeddingError):
        validate_compatibility(rec, rec_diff_ver)

    # Incompatibility test: mismatched dimension
    rec_diff_dim = EmbeddingRecord(
        vector=np.ones(4, dtype=np.float32),
        model_id="stv_test_model",
        model_version="1.0.0",
        dimension=4,
    )
    with pytest.raises(IncompatibleEmbeddingError):
        validate_compatibility(rec, rec_diff_dim)


def test_baseline_visual_encoder():
    """2. Validates image and ROI crop visual feature extraction."""
    encoder = BaselineVisualEncoder(dimension=128)

    # Encode synthetic image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80, 0] = 255  # Red box
    rec = encoder.encode_image(img, asset_id="img_red")

    assert rec.dimension == 128
    assert rec.vector.shape == (128,)
    assert np.linalg.norm(rec.vector) == pytest.approx(1.0, abs=1e-6)
    assert rec.source_asset_id == "img_red"

    # Encode batch of images
    img2 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2[10:90, 10:90, 1] = 255  # Green box
    records = encoder.encode_batch([img, img2], asset_ids=["img1", "img2"])
    assert len(records) == 2
    assert records[0].source_asset_id == "img1"
    assert records[1].source_asset_id == "img2"

    # Encode localized ROI crops
    boxes = [[10, 10, 50, 50], [40, 40, 90, 90]]
    roi_recs = encoder.encode_rois(img, boxes=boxes, asset_id="parent_frame")
    assert len(roi_recs) == 2
    assert "parent_frame#roi_000" in roi_recs[0].source_asset_id
    assert roi_recs[0].metadata["box"] == [10, 10, 50, 50]


def test_exact_cosine_search_reference(tmp_path):
    """3. Validates brute-force exact cosine search ground truth and serialization."""
    index = ExactCosineIndex(dimension=4, model_id="exact_model", model_version="1.0.0")

    # Orthogonal vectors
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.7071, 0.7071, 0.0, 0.0], dtype=np.float32)

    r1 = EmbeddingRecord(vector=v1, model_id="exact_model", model_version="1.0.0", dimension=4, source_asset_id="a1")
    r2 = EmbeddingRecord(vector=v2, model_id="exact_model", model_version="1.0.0", dimension=4, source_asset_id="a2")
    r3 = EmbeddingRecord(vector=v3, model_id="exact_model", model_version="1.0.0", dimension=4, source_asset_id="a3")

    index.add_batch([r1, r2, r3])
    assert index.size == 3

    # Query identical to v1
    hits = index.search(query=v1, top_k=2)
    assert len(hits) == 2
    assert hits[0][0].source_asset_id == "a1"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)
    assert hits[1][0].source_asset_id == "a3"
    assert hits[1][1] == pytest.approx(0.7071, abs=1e-4)

    # Serialization test
    save_file = tmp_path / "exact_index.stvidx"
    index.save(save_file)
    assert save_file.exists()

    loaded = ExactCosineIndex.load(save_file)
    assert loaded.size == 3
    loaded_hits = loaded.search(query=v1, top_k=1)
    assert loaded_hits[0][0].source_asset_id == "a1"


def test_inverted_file_ann_index(tmp_path):
    """4. Validates native IVF-Flat ANN index clustering, multi-probe, and fallback."""
    ann_idx = InvertedFileIndex(
        dimension=8,
        nlist=4,
        nprobe=2,
        model_id="ann_model",
        model_version="1.0.0",
    )

    rng = np.random.RandomState(42)
    records = []
    for i in range(40):
        vec = l2_normalize(rng.randn(8).astype(np.float32))
        records.append(
            EmbeddingRecord(
                vector=vec,
                model_id="ann_model",
                model_version="1.0.0",
                dimension=8,
                source_asset_id=f"item_{i:03d}",
            )
        )

    ann_idx.add_batch(records)
    assert ann_idx.size == 40
    assert ann_idx.is_trained
    assert ann_idx._centroids is not None

    # Search with nprobe=2
    q = records[0].vector
    hits = ann_idx.search(q, top_k=5, nprobe=2)
    assert len(hits) <= 5
    assert hits[0][0].source_asset_id == "item_000"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)

    # Serialization test
    save_file = tmp_path / "ann_index.stvidx"
    ann_idx.save(save_file)
    loaded_ann = InvertedFileIndex.load(save_file)
    assert loaded_ann.size == 40
    assert loaded_ann.is_trained
    loaded_hits = loaded_ann.search(q, top_k=1)
    assert loaded_hits[0][0].source_asset_id == "item_000"


def test_retrieval_benchmark_and_recall_at_k(tmp_path):
    """5. Validates retrieval benchmark suite and Recall@K quality metrics."""
    out_json = tmp_path / "test_retrieval_benchmark.json"
    bench = run_retrieval_benchmark(
        dataset_size=150,
        dimension=32,
        num_queries=15,
        nlist=8,
        nprobe=4,
        output_path=str(out_json),
        seed=101,
    )

    assert bench["status"] in ("PASS", "WARN")
    assert bench["dataset_size"] == 150
    assert "exact_index" in bench
    assert "ann_index" in bench
    assert bench["ann_index"]["recall@10"] >= 0.70
    assert out_json.exists()


def test_model_version_partition_and_migration():
    """6. Validates model namespace partitioning and batch embedding migration."""
    store = PartitionedVectorStore(default_dimension=4)

    v1_rec = EmbeddingRecord(
        vector=np.array([1, 0, 0, 0], dtype=np.float32),
        model_id="stv_core",
        model_version="1.0.0",
        dimension=4,
        source_asset_id="asset_01",
    )
    v2_rec = EmbeddingRecord(
        vector=np.array([0, 1, 0, 0], dtype=np.float32),
        model_id="stv_core",
        model_version="2.0.0",
        dimension=4,
        source_asset_id="asset_02",
    )

    store.add(v1_rec)
    store.add(v2_rec)

    # Query matching version 1.0.0
    hits_v1 = store.search(query=v1_rec.vector, model_id="stv_core", model_version="1.0.0")
    assert len(hits_v1) == 1
    assert hits_v1[0][0].source_asset_id == "asset_01"

    # Query with record from v1 into v2 partition must raise error
    with pytest.raises(IncompatibleEmbeddingError):
        store.search(query=v1_rec, model_id="stv_core", model_version="2.0.0")

    # Migrate v1 to v2 using re-encoder
    def mock_reencoder(asset_id, meta):
        # New model rotates vector to [0, 1, 0, 0]
        return EmbeddingRecord(
            vector=np.array([0, 1, 0, 0], dtype=np.float32),
            model_id="stv_core",
            model_version="2.0.0",
            dimension=4,
            source_asset_id=f"{asset_id}_v2",
        )

    res = store.migrate_embeddings(
        source_model_id="stv_core",
        source_version="1.0.0",
        target_model_id="stv_core",
        target_version="2.0.0",
        reencoder_fn=mock_reencoder,
    )
    assert res["status"] == "COMPLETED"
    assert res["migrated_count"] == 1

    # Verify target partition now has the migrated record
    hits_v2 = store.search(query=np.array([0, 1, 0, 0], dtype=np.float32), model_id="stv_core", model_version="2.0.0")
    assert len(hits_v2) == 2


def test_vector_access_control_and_hard_deletion():
    """7. Validates multi-tenant boundaries, clearance levels, and cascading deletion."""
    ctrl = VectorAccessController(root_tenant="*")
    index = ExactCosineIndex(dimension=4)

    r_tenant_a = EmbeddingRecord(
        vector=np.array([1, 0, 0, 0], dtype=np.float32),
        model_id="m",
        model_version="1.0",
        dimension=4,
        source_asset_id="asset_a",
        tenant_id="tenant_a",
        access_level=1,
    )
    r_tenant_b = EmbeddingRecord(
        vector=np.array([1, 0, 0, 0], dtype=np.float32),
        model_id="m",
        model_version="1.0",
        dimension=4,
        source_asset_id="asset_b",
        tenant_id="tenant_b",
        access_level=3,
    )

    index.add_batch([r_tenant_a, r_tenant_b])
    ctrl.register_index(index)

    # Tenant A searches: only sees asset_a
    hits_a = index.search(np.array([1, 0, 0, 0], dtype=np.float32), tenant_id="tenant_a")
    assert len(hits_a) == 1
    assert hits_a[0][0].source_asset_id == "asset_a"

    # Access level check: level 1 cannot see record requiring level 3
    hits_low = index.search(np.array([1, 0, 0, 0], dtype=np.float32), max_access_level=1)
    assert len(hits_low) == 1
    assert hits_low[0][0].source_asset_id == "asset_a"

    # Cascade deletion of asset_a
    del_res = ctrl.delete_asset(asset_id="asset_a", requester_tenant="tenant_a", requester_access_level=5)
    assert del_res["index_deletions"] == 1
    assert index.size == 1
    assert index.get("asset_a") is None


def test_near_duplicate_evaluation(tmp_path):
    """8. Validates non-destructive near-duplicate detection and audit reporting."""
    evaluator = NearDuplicateEvaluator(threshold=0.95)

    base_vec = l2_normalize(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    # Very slight perturbation -> cosine similarity > 0.99
    near_dup = l2_normalize(base_vec + np.array([0.01, -0.01, 0.01, 0.0], dtype=np.float32))
    distinct = l2_normalize(np.array([-4.0, 3.0, -2.0, 1.0], dtype=np.float32))

    r1 = EmbeddingRecord(vector=base_vec, model_id="m", model_version="1.0", dimension=4, source_asset_id="img_orig")
    r2 = EmbeddingRecord(vector=near_dup, model_id="m", model_version="1.0", dimension=4, source_asset_id="img_crop_dup")
    r3 = EmbeddingRecord(vector=distinct, model_id="m", model_version="1.0", dimension=4, source_asset_id="img_distinct")

    audit_file = tmp_path / "duplicate_audit.json"
    report = evaluator.evaluate_records([r1, r2, r3], output_audit_path=audit_file)

    assert report["status"] == "FLAGGED"
    assert report["num_candidate_pairs"] == 1
    assert report["policy"] == "NON_DESTRUCTIVE_AUDIT_ONLY"
    cand = report["candidates"][0]
    assert cand["asset_a"] == "img_orig"
    assert cand["asset_b"] == "img_crop_dup"
    assert cand["similarity"] >= 0.95
    assert audit_file.exists()


def test_retrieval_reranking_score_provenance():
    """9. Validates two-stage re-ranking while strictly preserving original retrieval score."""
    reranker = RetrievalReranker(default_alpha=0.60)

    q = EmbeddingRecord(vector=np.array([1, 0, 0, 0], dtype=np.float32), model_id="m", model_version="1.0", dimension=4)
    r1 = EmbeddingRecord(vector=np.array([0.9, 0.1, 0, 0], dtype=np.float32), model_id="m", model_version="1.0", dimension=4, source_asset_id="a1")
    r2 = EmbeddingRecord(vector=np.array([0.8, 0.2, 0, 0], dtype=np.float32), model_id="m", model_version="1.0", dimension=4, source_asset_id="a2")

    initial_hits = [(r1, 0.90), (r2, 0.80)]

    # Custom secondary scorer that strongly prefers a2
    def custom_secondary(query_rec, hit_rec):
        return 1.0 if hit_rec.source_asset_id == "a2" else 0.2

    re_ranked = reranker.rerank(query=q, initial_hits=initial_hits, alpha=0.50, secondary_scorer=custom_secondary)

    assert len(re_ranked) == 2
    # Verify original scores are fully preserved
    for h in re_ranked:
        if h.asset_id == "a1":
            assert h.original_score == pytest.approx(0.90, abs=1e-4)
            assert h.rerank_score == pytest.approx(0.20, abs=1e-4)
        elif h.asset_id == "a2":
            assert h.original_score == pytest.approx(0.80, abs=1e-4)
            assert h.rerank_score == pytest.approx(1.00, abs=1e-4)

    # a2 final score: 0.5 * 0.80 + 0.5 * 1.0 = 0.90
    # a1 final score: 0.5 * 0.90 + 0.5 * 0.2 = 0.55
    # Therefore, a2 is promoted to rank 1!
    assert re_ranked[0].asset_id == "a2"
    assert re_ranked[0].final_rank == 1
    assert re_ranked[0].original_rank == 2
    assert re_ranked[0].rank_change == 1  # Promoted


def test_engine_and_cli_retrieval_integration(tmp_path):
    """10. Validates high-level VisionEngine API and CLI index/search integration."""
    engine = VisionEngine(task="detect")

    # Generate synthetic images
    img_a = np.zeros((64, 64, 3), dtype=np.uint8)
    img_a[10:50, 10:50, 0] = 255
    img_b = np.zeros((64, 64, 3), dtype=np.uint8)
    img_b[10:50, 10:50, 1] = 255

    # 1. extract_embeddings
    recs = engine.extract_embeddings(source=img_a, asset_id="synth_a")
    assert len(recs) == 1
    assert recs[0].source_asset_id == "synth_a"

    # 2. index_embeddings (Exact)
    idx_path = tmp_path / "test_engine_index.stvidx"
    idx = engine.index_embeddings(
        sources=[img_a, img_b],
        asset_ids=["synth_a", "synth_b"],
        save_path=idx_path,
        use_ann=False,
    )
    assert idx.size == 2
    assert idx_path.exists()

    # 3. search_embeddings
    hits = engine.search_embeddings(query=img_a, index=idx_path, top_k=2, rerank=True)
    assert len(hits) == 2
    assert hits[0].asset_id == "synth_a"
    assert hits[0].original_score == pytest.approx(1.0, abs=1e-3)
