"""
SpaceTeknopoliVision - FAZ 3 Python Binding, PyTorch Bridge and Lifecycle Verification.
Tests zero-copy DLPack bridge, contiguous/non-contiguous matrices, GIL handling,
exception hierarchy, and memory soak stability.
"""

import gc
import sys
import threading
import numpy as np
import pytest
import torch

import spaceteknopolivision as stv
from spaceteknopolivision import bridge
from spaceteknopolivision.bridge import (
    TensorBridge,
    MemoryLifecycleGovernor,
    ScopedMemoryPool,
    without_gil,
    safe_gpu_sync,
    STVError,
    STVInvalidArgumentError,
    STVOutOfMemoryError,
    STVShapeMismatchError,
    STVIndexOutOfBoundsError,
    STVUnsupportedOperationError,
    STVIoError,
    STVInternalError,
    STVCancelledError,
    STVNumericFailureError,
    STVUnsupportedFormatError,
    STVNonContiguousError,
    status_code_to_exception,
    exception_to_status_code,
)


def test_bridge_public_api_surface():
    """Verifies that bridge public API is exported at package root and submodule."""
    assert hasattr(stv, "TensorBridge")
    assert hasattr(stv, "MemoryLifecycleGovernor")
    assert hasattr(stv, "ScopedMemoryPool")
    assert hasattr(stv, "without_gil")
    assert hasattr(stv, "safe_gpu_sync")
    assert hasattr(stv, "STVError")

    assert stv.TensorBridge is TensorBridge
    assert stv.MemoryLifecycleGovernor is MemoryLifecycleGovernor
    assert stv.ScopedMemoryPool is ScopedMemoryPool
    assert stv.STVError is STVError


def test_contiguous_non_contiguous_matrix():
    """
    Tests full matrix of C-contiguous, F-contiguous, sliced and transposed tensors.
    """
    # 1. C-contiguous (default)
    c_arr = np.ones((64, 64), dtype=np.float32)
    assert TensorBridge.is_c_contiguous(c_arr)
    assert not TensorBridge.is_f_contiguous(c_arr)
    assert TensorBridge.is_contiguous(c_arr)

    c_tensor = TensorBridge.from_numpy(c_arr, require_contiguous=True)
    assert c_tensor.is_contiguous()
    # Zero-copy address check
    assert TensorBridge.get_memory_address(c_arr) == TensorBridge.get_memory_address(c_tensor)

    # 2. Fortran-contiguous (column-major)
    f_arr = np.asfortranarray(np.ones((64, 64), dtype=np.float32))
    assert TensorBridge.is_f_contiguous(f_arr)
    assert not TensorBridge.is_c_contiguous(f_arr)
    assert TensorBridge.is_contiguous(f_arr)

    # Reject if strict C-contiguity required and copy disabled
    with pytest.raises(STVNonContiguousError):
        TensorBridge.from_numpy(f_arr, require_contiguous=True, copy_if_non_contiguous=False)

    # Allow if copy is enabled
    f_tensor_copied = TensorBridge.from_numpy(f_arr, require_contiguous=True, copy_if_non_contiguous=True)
    assert f_tensor_copied.is_contiguous()

    # 3. Sliced non-contiguous array
    base_arr = np.arange(100, dtype=np.float32)
    sliced_arr = base_arr[::2]
    assert not TensorBridge.is_c_contiguous(sliced_arr)
    assert not TensorBridge.is_f_contiguous(sliced_arr)
    assert not TensorBridge.is_contiguous(sliced_arr)

    with pytest.raises(STVNonContiguousError):
        TensorBridge.from_numpy(sliced_arr, require_contiguous=True, copy_if_non_contiguous=False)

    cont_arr, was_copied = TensorBridge.ensure_contiguous(sliced_arr)
    assert was_copied
    assert TensorBridge.is_c_contiguous(cont_arr)

    # 4. Transposed non-contiguous PyTorch tensor
    t = torch.randn(32, 64)
    t_transposed = t.t()
    assert not t_transposed.is_contiguous()

    with pytest.raises(STVNonContiguousError):
        TensorBridge.to_numpy(t_transposed, copy_if_non_contiguous=False)

    np_from_t = TensorBridge.to_numpy(t_transposed, copy_if_non_contiguous=True)
    assert np_from_t.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(np_from_t, t_transposed.numpy())


def test_dlpack_zero_copy_roundtrip_and_mutation():
    """
    Verifies that DLPack roundtrip preserves physical memory pointer and supports in-place mutation.
    """
    arr = np.linspace(1.0, 100.0, 500, dtype=np.float32)
    addr_orig = TensorBridge.get_memory_address(arr)

    # Export to DLPack capsule
    capsule = TensorBridge.to_dlpack(arr)

    # Import into PyTorch
    t = TensorBridge.from_dlpack(capsule)
    addr_torch = TensorBridge.get_memory_address(t)

    # Strict Zero-Copy: addresses MUST be identical
    assert addr_orig == addr_torch

    # In-place mutation test
    t[0] = 777.75
    assert arr[0] == 777.75

    arr[499] = 999.25
    assert t[499].item() == 999.25

    # PyTorch -> DLPack -> PyTorch
    capsule2 = TensorBridge.to_dlpack(t)
    t2 = TensorBridge.from_dlpack(capsule2)
    assert TensorBridge.get_memory_address(t2) == addr_orig


def test_memory_overlap_and_aliasing():
    """Verifies memory overlap detection between views and clones."""
    a = torch.randn(100)
    b = a[:50]
    c = a[20:80]
    d = a.clone()

    assert TensorBridge.check_memory_overlap(a, b)
    assert TensorBridge.check_memory_overlap(b, c)
    assert not TensorBridge.check_memory_overlap(a, d)
    assert not TensorBridge.check_memory_overlap(b, d)


def test_dlpack_capsule_lifetime_and_gc():
    """
    Ensures that a tensor created from a DLPack capsule remains valid
    even when the originating scope is destroyed and collected.
    """
    def produce_capsule():
        local_arr = np.full((128, 128), 3.14159, dtype=np.float32)
        return TensorBridge.to_dlpack(local_arr)

    capsule = produce_capsule()
    gc.collect()

    t = TensorBridge.from_dlpack(capsule)
    gc.collect()

    # Data must be intact
    assert t.shape == (128, 128)
    assert pytest.approx(t[0, 0].item(), 1e-4) == 3.14159
    assert pytest.approx(t[127, 127].item(), 1e-4) == 3.14159


def test_error_to_exception_mapping():
    """
    Verifies 1:1 bi-directional mapping between C++ status codes and Python exceptions.
    """
    test_cases = [
        (1, "kInvalidArgument", STVInvalidArgumentError),
        (2, "kOutOfMemory", STVOutOfMemoryError),
        (3, "kShapeMismatch", STVShapeMismatchError),
        (4, "kIndexOutOfBounds", STVIndexOutOfBoundsError),
        (5, "kUnsupportedOperation", STVUnsupportedOperationError),
        (6, "kIoError", STVIoError),
        (7, "kInternalError", STVInternalError),
        (8, "kCancelled", STVCancelledError),
        (9, "kNumericFailure", STVNumericFailureError),
        (10, "kUnsupportedFormat", STVUnsupportedFormatError),
    ]

    for num_code, name_code, expected_cls in test_cases:
        # Numeric mapping
        exc_num = status_code_to_exception(num_code, f"Error {num_code}")
        assert isinstance(exc_num, expected_cls)
        assert exc_num.code == num_code
        assert exception_to_status_code(exc_num) == num_code

        # Name mapping
        exc_name = status_code_to_exception(name_code, f"Error {name_code}")
        assert isinstance(exc_name, expected_cls)
        assert exc_name.code == num_code

    # Standard python exceptions mapping to status codes
    assert exception_to_status_code(ValueError("Bad value")) == 1
    assert exception_to_status_code(MemoryError("OOM")) == 2
    assert exception_to_status_code(IndexError("Out of bounds")) == 4
    assert exception_to_status_code(FloatingPointError("NaN")) == 9
    assert exception_to_status_code(TypeError("Bad type")) == 10
    assert exception_to_status_code(TimeoutError("Deadline")) == 8


def test_gil_release_and_threading():
    """
    Tests concurrent worker threads performing tensor bridging under without_gil.
    """
    errors = []

    def worker(thread_idx):
        try:
            with without_gil():
                for i in range(200):
                    arr = np.full((16, 16), float(thread_idx * 1000 + i), dtype=np.float32)
                    t = TensorBridge.from_numpy(arr)
                    capsule = TensorBridge.to_dlpack(t)
                    t_back = TensorBridge.from_dlpack(capsule)
                    assert t_back[0, 0].item() == float(thread_idx * 1000 + i)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"Thread errors encountered: {errors}"


def test_lifecycle_and_scoped_memory_pool():
    """Verifies ScopedMemoryPool and MemoryLifecycleGovernor diagnostics."""
    stats = MemoryLifecycleGovernor.get_memory_stats()
    assert "peak_rss_mb" in stats
    assert stats["peak_rss_mb"] > 0
    assert "gc_counts" in stats

    # Safe GPU sync without exception
    safe_gpu_sync()
    safe_gpu_sync("cpu")

    # Scoped memory pool block
    with ScopedMemoryPool(auto_purge=True) as pool:
        dummy_tensors = [torch.randn(100, 100) for _ in range(50)]
        del dummy_tensors

    # Purge caches executes without error
    MemoryLifecycleGovernor.purge_caches()


def test_stress_repeated_calls_and_flat_rss():
    """
    Stress test with 10,000 repeated bridge conversions verifying zero memory leaks.
    """
    MemoryLifecycleGovernor.purge_caches()
    stats_before = MemoryLifecycleGovernor.get_memory_stats()

    for i in range(10000):
        arr = np.zeros((4, 4), dtype=np.float32)
        t = TensorBridge.from_numpy(arr)
        cap = TensorBridge.to_dlpack(t)
        t_rev = TensorBridge.from_dlpack(cap)
        _ = TensorBridge.to_numpy(t_rev)

    MemoryLifecycleGovernor.purge_caches()
    stats_after = MemoryLifecycleGovernor.get_memory_stats()

    # Peak RSS growth under repeated conversions should be virtually negligible (< 50 MB)
    rss_growth = stats_after["peak_rss_mb"] - stats_before["peak_rss_mb"]
    assert rss_growth < 50.0, f"Excessive RSS growth detected: {rss_growth} MB"
