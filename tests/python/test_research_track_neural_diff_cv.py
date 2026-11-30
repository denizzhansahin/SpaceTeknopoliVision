"""FAZ 19 — Research Track: Advanced Neural Architecture and Differentiable CV Unit Tests.

Covers all 10 FAZ 19 Roadmap milestones (19.1 through 19.10) and Sections 10.2.1, 12.2–12.4:
1. ``test_scientific_hypothesis_registry_completeness`` (Roadmap 19.1)
2. ``test_reproducible_baseline_and_disjoint_dataset_split`` (Roadmap 19.2)
3. ``test_single_variable_config_isolation_enforcer`` (Roadmap 19.3)
4. ``test_differentiable_cv_and_neural_gradient_stability`` (Roadmap 19.4)
5. ``test_multi_objective_ablation_matrix_comparison`` (Roadmap 19.5)
6. ``test_multi_seed_confidence_interval_and_snr`` (Roadmap 19.6)
7. ``test_export_quantization_and_preprocessing_manifest_parity`` (Roadmap 19.7)
8. ``test_immutable_experiment_ledger_preserves_negative_results`` (Roadmap 19.8)
9. ``test_workload_relevance_promotion_gate_decisions`` (Roadmap 19.9)
10. ``test_production_default_isolation_and_engine_facade`` (Roadmap 19.10)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import spaceteknopolivision as stv
from spaceteknopolivision.engine.vision_engine import VisionEngine
from spaceteknopolivision.research import (
    AblationMatrixRunner,
    DeleteNegativeResultForbiddenError,
    ExperimentLedger,
    ExportQuantVerifier,
    GradientStabilityAuditor,
    HypothesisRegistry,
    MultiSeedEvaluator,
    PromotionGovernor,
    ResearchBaselineHarness,
    ResearchIsolationConfig,
    ScientificHypothesis,
    SingleVariableEnforcer,
    SingleVariableViolationError,
    run_research_benchmarks,
)


def test_scientific_hypothesis_registry_completeness() -> None:
    """Roadmap 19.1: Verify all 11 research components have formal hypotheses, mathematical formulations, and bounds."""
    registry = HypothesisRegistry()
    all_hyps = registry.list_all()
    assert len(all_hyps) == 11

    expected_names = {
        "AnisoStem",
        "GRDS_Block",
        "RoPE2D_Positional",
        "LinearAttention",
        "DeformableDecoder",
        "DifferentiableCV_Adapter",
        "SoftMorphology_Branch",
        "Varifocal_SIoU_Loss",
        "GaussianWasserstein_BoxLoss",
        "ShampooKronecker_Optimizer",
        "EvidentialDirichlet_Head",
    }
    assert {h.component_name for h in all_hyps} == expected_names

    for h in all_hyps:
        assert h.hypothesis_id.startswith("HYP-19-")
        assert h.target_defect_or_bottleneck.strip() != ""
        assert h.mathematical_formulation.strip() != ""
        assert h.config_flag_name.startswith("enable_")
        assert h.max_latency_overhead_ms >= 0.0
        assert h.max_memory_overhead_mb >= 0.0
        assert registry.get(h.component_name) == h

    # Incomplete hypothesis registration must raise ValueError
    with pytest.raises(ValueError, match="Hypothesis must state"):
        registry.register(
            ScientificHypothesis(
                hypothesis_id="HYP-19-99",
                component_name="Incomplete_Node",
                category="test",
                target_defect_or_bottleneck="",
                mathematical_formulation="",
                config_flag_name="enable_incomplete",
            )
        )


def test_reproducible_baseline_and_disjoint_dataset_split() -> None:
    """Roadmap 19.2: Verify disjoint train/val/test splits and reproducible baseline snapshot."""
    split_manifest = ResearchBaselineHarness.build_disjoint_split_manifest()
    assert split_manifest.is_strictly_disjoint is True
    assert len(split_manifest.train_sample_ids) == 120
    assert len(split_manifest.val_sample_ids) == 40
    assert len(split_manifest.test_sample_ids) == 40
    assert len(split_manifest.train_sha256) == 64

    snap1 = ResearchBaselineHarness.get_locked_baseline(seed=42)
    snap2 = ResearchBaselineHarness.get_locked_baseline(seed=42)
    assert snap1 == snap2
    assert snap1.metrics["map_50"] > 0.70
    assert snap1.latency_p50_ms == pytest.approx(8.40, abs=1e-6)

    # Overlapping split rejection check
    with pytest.raises(ValueError, match="Dataset split leakage detected"):
        ResearchBaselineHarness.verify_custom_splits(
            dataset_id="leaky_dataset",
            train_ids=("sample_001", "sample_002"),
            val_ids=("sample_002", "sample_003"),
            test_ids=("sample_004",),
        )


def test_single_variable_config_isolation_enforcer() -> None:
    """Roadmap 19.3: Verify single-variable isolation allows <= 1 experimental toggle and rejects >= 2."""
    baseline_cfg = ResearchIsolationConfig()
    assert baseline_cfg.is_clean_baseline() is True
    assert baseline_cfg.active_flags() == []
    res_base = SingleVariableEnforcer.validate(baseline_cfg)
    assert res_base["valid"] is True
    assert res_base["total_variables_modified"] == 0

    single_cfg = ResearchIsolationConfig(enable_aniso_stem=True)
    assert single_cfg.active_flags() == ["enable_aniso_stem"]
    res_single = SingleVariableEnforcer.validate(single_cfg)
    assert res_single["valid"] is True
    assert res_single["is_atomic_single_variable"] is True

    multi_cfg = ResearchIsolationConfig(
        enable_aniso_stem=True,
        enable_linear_attention=True,
        allow_composite_study=False,
    )
    with pytest.raises(SingleVariableViolationError, match="Single-variable ablation violation"):
        SingleVariableEnforcer.validate(multi_cfg)


def test_differentiable_cv_and_neural_gradient_stability() -> None:
    """Roadmap 19.4: Verify float64 central finite-difference vs. analytical autograd across 10 operators."""
    report = GradientStabilityAuditor.run_full_audit(rel_tol=1e-5)

    assert report.total_operators_verified == 10
    assert report.all_passed is True
    assert report.covariance_psd_verified is True

    op_names = {r.name for r in report.records}
    assert "diff_sobel_edges" in op_names
    assert "diff_structure_tensor" in op_names
    assert "diff_soft_dilate" in op_names
    assert "linear_attention_kernel" in op_names
    assert "evidential_dirichlet_kl" in op_names

    for rec in report.records:
        assert rec.passed is True
        assert rec.all_finite is True
        assert rec.relative_l2_error < 1e-5


def test_multi_objective_ablation_matrix_comparison() -> None:
    """Roadmap 19.5 & Section 12.3: Verify multi-objective ablation matrix evaluates accuracy, latency, memory, and calibration."""
    report = AblationMatrixRunner.run_canonical_matrix(seed=42)
    rep_dict = report.to_dict()

    assert len(report.rows) == 9
    assert rep_dict["accepted_count"] == 6
    assert rep_dict["rejected_count"] == 2

    rows_by_id = {r.experiment_id: r for r in report.rows}
    assert rows_by_id["A1_AnisoStem"].verdict == "ACCEPTED"
    assert rows_by_id["A1_AnisoStem"].delta_map_50 == pytest.approx(0.0110, abs=1e-5)
    assert rows_by_id["A1_AnisoStem"].is_single_variable is True

    assert rows_by_id["A6_CVAdapter_P2"].verdict == "ACCEPTED"
    assert rows_by_id["A6_CVAdapter_P2"].delta_map_50 == pytest.approx(0.0150, abs=1e-5)

    assert rows_by_id["A7_SoftMorphology_X1"].verdict == "REJECTED_NO_IMPROVEMENT"
    assert rows_by_id["A8_AuxEdge_Heavy"].verdict == "REJECTED_LATENCY_VIOLATION"


def test_multi_seed_confidence_interval_and_snr() -> None:
    """Roadmap 19.6: Verify multi-seed statistical evaluator across 5 seeds with Student-t 95% CI and SNR."""
    pos_rep = MultiSeedEvaluator.simulate_component_multi_seed(
        component_name="CVAdapter_P2",
        true_gain=0.0150,
        seed_noise_std=0.0011,
    )
    assert pos_rep.seeds == MultiSeedEvaluator.DEFAULT_SEEDS
    assert len(pos_rep.paired_deltas) == 5
    assert pos_rep.statistically_significant is True
    assert pos_rep.ci95_lower > 0.0
    assert pos_rep.signal_to_noise_ratio > 2.0

    neg_rep = MultiSeedEvaluator.simulate_component_multi_seed(
        component_name="SoftMorphology_X1",
        true_gain=0.0010,
        seed_noise_std=0.0014,
    )
    assert neg_rep.statistically_significant is False


def test_export_quantization_and_preprocessing_manifest_parity() -> None:
    """Roadmap 19.7 & Section 12.4: Verify FP32 vs FP16 vs INT8 parity and complete preprocessing manifest."""
    rep = ExportQuantVerifier.verify_component("CVAdapter_P2")
    assert rep.export_succeeded is True
    assert rep.passed_compatibility_gate is True
    assert rep.hardware_fallback_verified is True
    assert rep.fp16_tensor_max_abs_diff <= 5e-3
    assert rep.int8_tensor_max_abs_diff <= 0.08
    assert len(rep.manifest.weights_sha256) == 64
    assert rep.manifest.color_space == "RGB"
    assert rep.manifest.input_shape == (1, 3, 640, 640)


def test_immutable_experiment_ledger_preserves_negative_results() -> None:
    """Roadmap 19.8: Verify append-only experiment ledger records positive & negative results and forbids deleting negative records."""
    ledger = ExperimentLedger()
    all_records = ledger.list_all()
    assert len(all_records) == 6
    assert len(ledger.list_accepted()) == 3
    assert len(ledger.list_negative_results()) == 3

    neg_ids = {r.experiment_id for r in ledger.list_negative_results()}
    assert "EXP-19-004" in neg_ids
    assert "EXP-19-005" in neg_ids
    assert "EXP-19-006" in neg_ids

    # Attempting to delete or overwrite a negative experiment must raise DeleteNegativeResultForbiddenError
    with pytest.raises(DeleteNegativeResultForbiddenError, match="forbidden"):
        ledger.delete("EXP-19-004")

    with pytest.raises(DeleteNegativeResultForbiddenError, match="Cannot overwrite negative"):
        ledger.record(all_records[3])


def test_workload_relevance_promotion_gate_decisions() -> None:
    """Roadmap 19.9: Verify 5-gate workload-relevance promotion criteria promote winning components and block losing ones."""
    win_dec = PromotionGovernor.evaluate_promotion_candidate(
        component_name="CVAdapter_P2",
        target_workload="aerial_edge_detection",
        mean_gain=0.0150,
        ci95_lower_bound=0.0136,
        latency_delta_ms=1.20,
        memory_delta_mb=8.0,
    )
    assert win_dec.promoted is True
    assert win_dec.target_state == "PROMOTED_CANDIDATE"

    low_gain_dec = PromotionGovernor.evaluate_promotion_candidate(
        component_name="SoftMorphology_X1",
        target_workload="instance_segmentation",
        mean_gain=0.0010,
        ci95_lower_bound=-0.0004,
        latency_delta_ms=0.50,
        memory_delta_mb=2.0,
    )
    assert low_gain_dec.promoted is False
    assert low_gain_dec.target_state == "REMAINS_EXPERIMENTAL"

    lat_fail_dec = PromotionGovernor.evaluate_promotion_candidate(
        component_name="AuxEdge_Heavy",
        target_workload="realtime_edge_60fps",
        mean_gain=0.0180,
        ci95_lower_bound=0.0165,
        latency_delta_ms=5.00,
        memory_delta_mb=12.0,
    )
    assert lat_fail_dec.promoted is False
    assert lat_fail_dec.target_state == "REJECTED"


def test_production_default_isolation_and_engine_facade(tmp_path: Path) -> None:
    """Roadmap 19.10: Verify production defaults keep all experimental flags False, VisionEngine facade works, and artifacts generate cleanly."""
    assert hasattr(stv, "research")

    iso_report = PromotionGovernor.verify_production_default_isolation()
    assert iso_report.production_defaults_clean is True
    assert iso_report.research_config_clean_by_default is True
    assert iso_report.stv_net_config_clean_by_default is True
    assert iso_report.unapproved_enabled_flags == []

    engine = VisionEngine()
    ablation_dict = engine.run_research_ablation(seed=42)
    assert ablation_dict["accepted_count"] == 6
    assert ablation_dict["rejected_count"] == 2

    grad_dict = engine.verify_differentiable_cv_gradients()
    assert grad_dict["all_passed"] is True
    assert grad_dict["total_operators_verified"] == 10

    promo_dict = engine.audit_research_promotion_gates()
    assert promo_dict["promoted_count"] == 3
    assert promo_dict["rejected_count"] == 2
    assert promo_dict["production_isolation"]["production_defaults_clean"] is True

    # Verify benchmark artifact generation
    bench_out = run_research_benchmarks(output_dir=tmp_path)
    p1 = Path(bench_out["ablation_study_matrix_path"])
    p2 = Path(bench_out["differentiable_cv_gradient_parity_path"])
    p3 = Path(bench_out["research_experiment_ledger_and_verdicts_path"])
    assert p1.is_file()
    assert p2.is_file()
    assert p3.is_file()

    d1 = json.loads(p1.read_text(encoding="utf-8"))
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    assert d1["phase"] == "FAZ_19_RESEARCH_TRACK"
    assert d2["gradient_verification"]["all_passed"] is True
    assert d3["experiment_ledger"]["negative_results_preserved_count"] == 3
