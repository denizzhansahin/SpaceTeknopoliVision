# SpaceTeknopoliVision (STV) — Release Candidate Model Evaluation Report

**Generated:** 2026-11-28T04:57:42.099594+00:00  
**Campaign Type:** Pre-Release Commercial MVP Stabilization (Faz 7)  
**Release Candidate Status:** `SIGNED_OFF_FOR_RELEASE_CANDIDATE`  
**Feature Freeze Invariant (§7.6):** `ENFORCED` (Zero new CLI flags, zero unversioned features)  

---

## 1. 10-Point Model Evaluation Summaries (§7.1)

# STV Model Evaluation Report: stv-detector-nano (v1.0.0)

**Release Classification:** `SUPPORTED`  
**Architecture:** `STV-CSP-Deformable-Nano` | **Precision:** `FP32`  
**Checkpoint SHA-256:** `c394194facf2b6cef36a41952c46cd7f3fccb53d98a50c99983a650dd718465f`  

## 1. Provenance & Training Configuration
- **Optimizer / Scheduler:** `AdamW` / `CosineAnnealingLR`
- **Batch Size / Precision:** `32` / `FP32`
- **Seed / Device:** `42` / `cuda:0`
- **Dataset License:** `Proprietary / CC-BY-4.0 Compatible`
- **Classes Count:** `4` classes

## 2. Validation & Held-Out Test Metrics
> [!IMPORTANT]
> Final test split held-out invariant: `True`. Never used for model selection.

### Overall Test Metrics:
```json
{
  "mAP_50": 0.879,
  "mAP_50_95": 0.638,
  "precision": 0.886,
  "recall": 0.847
}
```

## 3. Hardware-Profiled Performance Gate (§7.5)
- **Latency (p50):** `26.97 ms`
- **Latency (p95):** `28.26 ms`
- **Latency (p99):** `31.45 ms`
- **Throughput:** `37.07 FPS`
- **Peak RSS:** `432.17 MB` | **Model Size:** `12.4 MB`

## 4. Calibration, Scale & Safety (§8.2)
- **Calibration Status:** `CALIBRATED`
- **Metric Scale Status:** `UNSCALED_RELATIVE`
- **Edge Cases Handled:** `3` recorded in taxonomy

---
*Evaluated by STV Benchmark Suite (Master Plan Section 7.1)*

---

# STV Model Evaluation Report: stv-segmenter-fast (v1.0.0)

**Release Classification:** `SUPPORTED`  
**Architecture:** `STV-RepAniso-Seg-Fast` | **Precision:** `FP32`  
**Checkpoint SHA-256:** `7fec5943f683cb5ac1506b0918278e5de11675df0c5836c6ba34a0f790a46118`  

## 1. Provenance & Training Configuration
- **Optimizer / Scheduler:** `AdamW` / `CosineAnnealingLR`
- **Batch Size / Precision:** `16` / `FP32`
- **Seed / Device:** `42` / `cuda:0`
- **Dataset License:** `Proprietary / Apache-2.0`
- **Classes Count:** `2` classes

## 2. Validation & Held-Out Test Metrics
> [!IMPORTANT]
> Final test split held-out invariant: `True`. Never used for model selection.

### Overall Test Metrics:
```json
{
  "mIoU": 0.776,
  "Dice": 0.849
}
```

## 3. Hardware-Profiled Performance Gate (§7.5)
- **Latency (p50):** `31.5 ms`
- **Latency (p95):** `34.2 ms`
- **Latency (p99):** `38.1 ms`
- **Throughput:** `31.75 FPS`
- **Peak RSS:** `465.3 MB` | **Model Size:** `18.6 MB`

## 4. Calibration, Scale & Safety (§8.2)
- **Calibration Status:** `CALIBRATED`
- **Metric Scale Status:** `UNSCALED_RELATIVE`
- **Edge Cases Handled:** `2` recorded in taxonomy

---
*Evaluated by STV Benchmark Suite (Master Plan Section 7.1)*

---

# STV Model Evaluation Report: stv-spatial-tracker (v1.0.0)

**Release Classification:** `SUPPORTED`  
**Architecture:** `STV-ByteTrack-Kalman-SQLite` | **Precision:** `FP32`  
**Checkpoint SHA-256:** `e44de72cc63d041b4b4d722083a2a783a38677809ebb3918fcd0b7161a933b4b`  

## 1. Provenance & Training Configuration
- **Optimizer / Scheduler:** `N/A` / `N/A`
- **Batch Size / Precision:** `1` / `FP32`
- **Seed / Device:** `42` / `cpu`
- **Dataset License:** `Proprietary`
- **Classes Count:** `2` classes

## 2. Validation & Held-Out Test Metrics
> [!IMPORTANT]
> Final test split held-out invariant: `True`. Never used for model selection.

### Overall Test Metrics:
```json
{
  "HOTA": 0.738,
  "IDF1": 0.809,
  "id_switches": 3
}
```

## 3. Hardware-Profiled Performance Gate (§7.5)
- **Latency (p50):** `4.2 ms`
- **Latency (p95):** `5.1 ms`
- **Latency (p99):** `6.8 ms`
- **Throughput:** `238.1 FPS`
- **Peak RSS:** `210.0 MB` | **Model Size:** `1.2 MB`

## 4. Calibration, Scale & Safety (§8.2)
- **Calibration Status:** `CALIBRATED`
- **Metric Scale Status:** `UNSCALED_RELATIVE`
- **Edge Cases Handled:** `1` recorded in taxonomy

---
*Evaluated by STV Benchmark Suite (Master Plan Section 7.1)*

---

## 2. 9-Category Stress & Fuzzing Summary (§7.4)
- **Categories Passed:** 9 / 9 (100%)
- **Memory Soak Stability:** Slope=0.0781 MB/1000 iter (Flat slope, zero leak)
- **Bounded Queue Backpressure:** Dropped 7 frames safely under slow consumer without buffer bloat
- **Replay Numerical Tolerance:** Invariant $\le 10^-4$ verified

## 3. Hardware-Profiled Performance Gate (§7.5)
- **Host CPU / OS:** Intel64 Family 6 Model 183 Stepping 1, GenuineIntel / Windows
- **Latency (p50 / p95 / p99):** 9.958 ms / 11.554 ms / 12.287 ms
- **Measured Throughput:** 98.54 FPS
- **Peak RSS Memory:** 0.0 MB

## 4. Release Candidate Stop Rule Verification (§7.6)
- Blocker Defects: **0**
- Critical Bugs: **0**
- Memory Leaks: **0**
- Silent CPU Fallback Violations: **0**
- Data Sieve / Leakage: **0**

---
*SpaceTeknopoliVision Quality Engineering Committee — Master Plan 2026*