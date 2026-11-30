# tests/python/test_cudnn_accelerator.py
"""
SpaceTeknopoliVision (STV) - Verification Suite for Nvidia CUDA & CuDNN Accelerator Manager.
"""

import pytest
import torch
from stv_net.modules.cudnn_accelerator import enable_cudnn_benchmarking, STVCuDNNAccelerator


def test_enable_cudnn_benchmarking_call():
    stats = enable_cudnn_benchmarking(deterministic=False, allow_tf32=True)
    assert isinstance(stats, dict)
    assert "cuda_available" in stats
    assert "cudnn_benchmark" in stats
    assert "allow_tf32" in stats


def test_cudnn_accelerator_context_manager():
    with STVCuDNNAccelerator(deterministic=True, allow_tf32=False, enable_cudnn_benchmark=False) as accel:
        assert accel is not None
        profile = STVCuDNNAccelerator.get_acceleration_profile()
        assert "backend" in profile
        assert profile["backend"] in ["CUDA", "MPS", "CPU"]


def test_acceleration_profile_query():
    profile = STVCuDNNAccelerator.get_acceleration_profile()
    assert isinstance(profile, dict)
    assert "backend" in profile
