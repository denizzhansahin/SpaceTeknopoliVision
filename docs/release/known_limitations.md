# SpaceTeknopoliVision (STV) — Known Limitations & Supported Platform Matrix

**Conforms to:** Master Plan (21 October 2026) Section 7.6, Section 7.7, Section 8.2 & Section 10  
**Release Target:** SpaceTeknopoliVision 1.0.0-rc1  
**Status:** OFFICIAL RELEASE CANDIDATE AUDIT DOCUMENT

---

## 1. Supported Platform & Backend Matrix

| Operating System | Hardware Architecture | Backend | Status | Max Concurrency | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **macOS 14+** | Apple Silicon (M1/M2/M3/M4) | `cpu` (NEON) | **SUPPORTED** | Clamped to logical cores | High performance ARM SIMD |
| **macOS 14+** | Apple Silicon (M1/M2/M3/M4) | `mps` (Metal) | **SUPPORTED** | 1 device per host | Multi-GPU DDP unsupported on MPS |
| **Linux (Ubuntu 22.04+)** | x86_64 (AVX2/AVX-512) | `cpu` | **SUPPORTED** | Clamped to CPU quota | Standard Linux baseline |
| **Linux (Ubuntu 22.04+)** | NVIDIA GPU (Ampere/Ada/Hopper) | `cuda` | **SUPPORTED** | Multi-GPU (same backend) | NCCL backend required for DDP |
| **Windows 11** | x86_64 | `cpu` | **EXPERIMENTAL** | Process-level soft limits | CI smoke tested |
| **Heterogeneous (CUDA+MPS)** | Mixed cross-vendor | `hybrid` | **UNSUPPORTED** | N/A | Strictly rejected by HAL (§5.5) |

---

## 2. Invariant Limitations & Honest System Boundaries (§8.2)

### 2.1 No Fake Metric 3D Depth
- **Policy:** Monocular RGB cameras without physical calibration cannot produce absolute metric measurements (metres/millimetres).
- **Enforcement:** In the absence of confirmed calibration (`K`, distortion coefficients), monocular depth estimators return `metric_scale_status = "UNSCALED_RELATIVE"` and `is_metric = False`. Synthesizing ungrounded metric depth is strictly prohibited.

### 2.2 No Universal 30 FPS Guarantee Without Measurement
- **Policy:** Hardware capabilities vary wildly between mobile, workstation, and cloud environments.
- **Enforcement:** Measured p50 latency is published per architecture (e.g. 26.97 ms on Apple Silicon single-core). Claims of universal guaranteed framerates without local benchmarking are forbidden.

### 2.3 Strict Read-Only LLM / MCP Bridge (No Actuator Control)
- **Policy:** Large Language Models (LLMs) reason over visual evidence but cannot issue motor or physical actuation commands.
- **Enforcement:** The MCP bridge tool `stv.propose_task` outputs advisory proposals only (`actuator_direct_command = False`). A separate safety interlock, spatial bounds validator, and operator confirmation are required before physical actuation.

### 2.4 Distributed Training Topology Homogeneity
- **Policy:** Synchronous DistributedDataParallel (DDP) requires uniform hardware backends.
- **Enforcement:** Mixing NVIDIA CUDA with Apple Silicon MPS or CPUs raises `UnsupportedDistributedTopologyError`. MPS does not support multi-GPU gradient reduction.

### 2.5 Soft vs Hard Resource Limits
- **Policy:** Process-level resource limits in Python cannot simulate OS container cgroups.
- **Enforcement:** CPU thread clamps and memory target allocations are explicitly designated as `soft` limits; worker process counts and queue depths are designated as `hard` limits.

---

## 3. Release Candidate Feature Freeze Invariant (§7.6)

Following Release Candidate sign-off (`1.0.0-rc1`):
1. **Zero New Features:** No new model families, public API endpoints, or CLI subcommands will be merged.
2. **Defect-Only Modifications:** Code changes are strictly restricted to blocker bugs, security vulnerabilities, memory leak remedies, or packaging fixes.
3. **Audit Evidence:** All modifications require passing the 34 verified quality gates and maintaining baseline parity.
