"""CI test runner for Phase 23 Public API Examples.

Validates that all developer tutorial scripts run to completion without error.
"""

from __future__ import annotations

import sys
from pathlib import Path
import pytest


def test_example_01_onboarding_and_calibration() -> None:
    import importlib.util
    ex_path = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial" / "01_onboarding_and_calibration.py"
    spec = importlib.util.spec_from_file_location("ex01", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def test_example_02_spatial_session_and_slam() -> None:
    import importlib.util
    ex_path = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial" / "02_spatial_session_and_slam.py"
    spec = importlib.util.spec_from_file_location("ex02", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def test_example_03_entity_memory_and_operator_corrections() -> None:
    import importlib.util
    ex_path = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial" / "03_entity_memory_and_operator_corrections.py"
    spec = importlib.util.spec_from_file_location("ex03", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def test_example_04_spatial_rag_and_event_playback() -> None:
    import importlib.util
    ex_path = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial" / "04_spatial_rag_and_event_playback.py"
    spec = importlib.util.spec_from_file_location("ex04", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


def test_example_05_export_and_diagnostic_bundle() -> None:
    import importlib.util
    ex_path = Path(__file__).resolve().parent.parent.parent / "examples" / "spatial" / "05_export_and_diagnostic_bundle.py"
    spec = importlib.util.spec_from_file_location("ex05", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
