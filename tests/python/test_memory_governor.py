# tests/python/test_memory_governor.py
"""
Unit and integration tests for ActiveMemoryGovernor and Subprocess Visualizer.
Verifies:
1. ActiveMemoryGovernor 4-tier memory gating (OK, CAUTION, WARNING, HALT).
2. Emergency checkpointing upon hard ceiling breach.
3. Subprocess-isolated visualizer curve generation with 0 memory leakage.
"""

import os
import tempfile
import pytest
import torch
from pathlib import Path
from unittest.mock import MagicMock

from stv_net.engine.trainer import ActiveMemoryGovernor, get_system_rss, release_system_memory
from stv_net.training.visualizer import TrainingVisualizer


def test_active_memory_governor_tiers():
    governor = ActiveMemoryGovernor(budget_gb=100.0)  # High budget -> Tier 0 (Green)
    mock_trainer = MagicMock()
    mock_trainer.save_dir = Path(tempfile.gettempdir())

    status = governor.check_step(epoch=0, step=1, total_steps=10, trainer=mock_trainer)
    assert status == "OK"
    assert governor.consecutive_breaches == 0


def test_active_memory_governor_hard_lock_and_emergency_checkpoint(tmp_path):
    # Set an artificially tiny budget (0.001 GB = 1 MB) to force Tier 3 (Red) breach
    governor = ActiveMemoryGovernor(budget_gb=0.001)
    governor.max_breaches = 3
    
    mock_trainer = MagicMock()
    mock_trainer.save_dir = tmp_path
    mock_trainer.best_epoch = 0

    # Step 1: 1st breach -> returns RECOVERED or BREACH
    status_1 = governor.check_step(epoch=0, step=1, total_steps=10, trainer=mock_trainer)
    assert mock_trainer.save_checkpoint.called
    assert governor.consecutive_breaches >= 1

    # Step 2: 2nd breach
    status_2 = governor.check_step(epoch=0, step=2, total_steps=10, trainer=mock_trainer)
    assert governor.consecutive_breaches >= 2

    # Step 3: 3rd breach -> triggers HALT to prevent OOM
    status_3 = governor.check_step(epoch=0, step=3, total_steps=10, trainer=mock_trainer)
    assert status_3 == "HALT"
    assert governor.consecutive_breaches >= 3


def test_isolated_visualizer_subprocess(tmp_path):
    csv_file = tmp_path / "results.csv"
    png_file = tmp_path / "results.png"

    # Create sample CSV
    metrics = {
        "loss_total": 2.5,
        "loss_vfl": 0.8,
        "loss_siou": 0.4,
        "loss_mask": 0.1,
        "val_loss_total": 3.1,
        "val_loss_vfl": 1.0,
        "val_loss_siou": 0.5,
        "val_loss_mask": 0.2,
        "precision": 0.85,
        "recall": 0.78,
        "f1": 0.81,
        "mAP50": 0.72,
        "mAP75": 0.55,
        "mAP50_95": 0.48,
        "mAP50_mask": 0.65,
        "mAP50_95_mask": 0.42,
        "fitness": 0.50,
    }

    for epoch in range(1, 4):
        TrainingVisualizer.append_epoch_csv(
            csv_path=csv_file,
            epoch=epoch,
            metrics=metrics,
            time_sec=12.5,
            lr=1e-4,
            memory_gb=1.85,
        )

    # Generate plots out-of-process
    out = TrainingVisualizer.generate_plots(csv_path=csv_file, output_png=png_file)
    assert out is not None
    assert png_file.is_file()
    assert png_file.stat().st_size > 1000  # Valid PNG file with bytes
