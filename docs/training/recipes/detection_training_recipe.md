# SpaceTeknopoliVision — Canonical Object Detection Training & Evaluation Recipe

**Standard:** Master Plan (21 October 2026), Section 4.4, 4.5, 4.6 & Section 8.2  
**Scope:** Canonical end-to-end specification for dataset curation, negative sample discipline, group splitting, baseline training, evaluation gates, and production `.stvm` export.

---

## 1. Overview and Core Philosophy

In SpaceTeknopoliVision (STV), training is governed by strict scientific reproducibility and honest reporting (§8.2):
1. **Never claim universal accuracy without audited splits:** Sequential frames from the same video or camera session must never be randomly scattered across train, val, and test splits (group split invariant).
2. **Hard-negative background discipline:** Robust false-positive rejection requires explicit negative background imagery (%10-%25) with validated empty annotation semantics. Empty annotations must **never** be interpreted as class 0 objects.
3. **Traceability and Weight Provenance:** Starting weights, optimizer configurations, hyperparameter baselines, and test-set evaluations are hashed (SHA-256) and locked in the model provenance manifest.

---

## 2. Dataset Schema and Manifest Contract

Each dataset sample in `manifest.json` or STV normalized format conforms to the canonical contract:

### 2.1 Per-Image Metadata
- `image_id`: Unique string identifier (`sess01_cam0_f00124`).
- `sha256`: SHA-256 digest of raw image bytes.
- `session_id` & `camera_id`: Ingestion group provenance for split isolation.
- `resolution`: `[width, height, channels]`.
- `boxes`: Tensor or array of shape `(N, 4)` in normalized or pixel `xyxy` coordinates: `[x_min, y_min, x_max, y_max]` adhering to half-open pixel convention `[0, W) x [0, H)`.
- `labels`: 0-indexed integer class IDs mapped strictly to `names.yaml`.

### 2.2 Negative Sample Discipline (%10–%25)
- **Background Images:** Total dataset must contain 10% to 25% representative background images that contain zero target objects.
- **Empty Annotation Contract:** Negative samples must have an empty annotation file or empty instance list `[]`. The dataset loader and trainer explicitly verify that empty annotations do **not** generate zero-area bounding boxes or default to class ID 0.
- **Hard Negative Categories:**
  - Screen glare and reflective glass surfaces.
  - Rectangular non-target objects (books, empty tablets, picture frames).
  - Distant partial clutter and empty desks.

---

## 3. Data Splitting: GroupSplitter

Random splitting on continuous video frames causes severe benchmark leakage (overestimating mAP by 15-30%). STV enforces **GroupSplitter**:

```python
from spaceteknopolivision.dataset.splits import GroupSplitter

# Partitions by capture session or camera site
split_manifest = GroupSplitter.split(
    manifest=dataset_manifest,
    group_key="session_id",
    ratios={"train": 0.70, "val": 0.15, "test": 0.15},
    seed=42,
)
```

- **Invariant:** All frames from the same `session_id` belong exclusively to a single split (train, val, or test).
- **Leakage Audit:** `GroupSplitter` computes perceptual hash (pHash) and Jensen-Shannon class distribution divergence ($JSD \le 0.10$).

---

## 4. Baseline Training Execution

### 4.1 Hyperparameter Baseline
| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| **Model Size** | `s` (Small) or `n` (Nano) | Compound scaling depth/width |
| **Epochs** | `10` (MVP baseline), `100` (Production) | Training iterations with patience |
| **Image Size** | `640 x 640` | Letterboxed square resolution |
| **Batch Size** | `2` (local) to `16` (cluster) | Mini-batch size with gradient accumulation |
| **Optimizer** | `AdamW` or `SGD+Momentum` | Weight decay $10^{-4}$ |
| **Learning Rate** | `2e-4` | Cosine annealing with 3 warmup epochs |
| **Loss** | `VarifocalLoss` + `ScyllaIoU` | Class imbalance & box regression |
| **Negative Ratio** | `0.10` to `0.25` | Proportion of negative background samples |

### 4.2 CLI Training Command
```bash
# High-level training invocation
stv train \
  --data data.yaml \
  --model s \
  --epochs 10 \
  --batch 2 \
  --imgsz 640 \
  --neg-ratio 0.15 \
  --output-dir runs/train/baseline_exp01
```

---

## 5. Evaluation and Quality Gates

### 5.1 Canonical Task Evaluation Metrics
1. **Object Detection:**
   - Per-class Precision, Recall, $AP_{50}$, and $mAP_{50-95}$.
   - Minimum Commercial MVP Gate: $mAP_{50} \ge 0.75$, $mAP_{50-95} \ge 0.50$ on independent test split.
2. **Instance Segmentation:**
   - Mask $AP_{50}$ and Mask IoU.
3. **Temporal Tracking:**
   - HOTA $\ge 0.60$, IDF1 $\ge 0.70$, ID switches $\le 5$ per 1000 frames.

### 5.2 Model Export and Manifest Locking
Upon passing evaluation gates, the final checkpoint is exported to edge-ready `.stvm`:
```bash
# Export trained model to binary .stvm with SHA-256 manifest
stv export \
  --model runs/train/baseline_exp01/weights/best.pt \
  --format stvm \
  --quantize int8
```
The resulting `.stvm` includes:
- Embedded architecture configuration (`STVNetConfig`).
- SHA-256 weight checksums.
- License and provenance provenance card.
