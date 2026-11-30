# Tutorial 01: SpaceTeknopoliVision Canonical Inference & MVP Architecture

This tutorial covers the end-to-end execution of the single canonical inference path in SpaceTeknopoliVision (STV).
In Phase 5, all inference paths across the Python API (`VisionEngine.predict`), direct pipeline execution (`CanonicalInferencePipeline`), and the command line interface (`stv predict` / `stv infer`) are unified under a single deterministic architecture.

---

## 1. Architecture Overview

The canonical inference lifecycle consists of 5 deterministic stages:

```
[Raw Input] (File Path, Raw Bytes, NumPy HWC, PyTorch CHW, or ImageSpec)
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 1: InputDecoder.decode()               │
│ - Validate non-empty, non-zero dimensions   │
│ - Decode PPM or image buffer to RGB uint8    │
│ - Synthesize validated ImageSpec contract   │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 2: PreprocessManifest.apply()          │
│ - Aspect-ratio preserving letterbox resize   │
│ - Track exact TransformRecord (scale & pad)  │
│ - Transpose to CHW [3, H, W] float32 [0, 1]  │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 3: Forward Execution                   │
│ - Dispatch to native STVNet model            │
│ - Class-wise Non-Maximum Suppression (NMS)   │
│ - Optional Dirichlet epistemic uncertainty   │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 4: Coordinate Restoration              │
│ - restore_boxes() via TransformRecord        │
│ - Exact inversion to original image frame    │
│ - Boundary clipping [0, W_orig], [0, H_orig] │
└──────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 5: Canonical STVResult Assembly        │
│ - Standardized detections, labels, scores    │
│ - Speed metrics breakdown (prep, infer, post)│
│ - Invertible transform record metadata       │
│ - to_dict() / to_json() / plot() / save()    │
└──────────────────────────────────────────────┘
```

---

## 2. Python API Usage

### High-Level `VisionEngine.predict()`

```python
from pathlib import Path
from spaceteknopolivision.engine.vision_engine import VisionEngine

# 1. Initialize engine
engine = VisionEngine("weights/best.stvm", conf=0.25, iou=0.50)

# 2. Predict on image (path, bytes, numpy array, or tensor)
result = engine.predict("test_image.ppm")

# 3. Access detections
print(f"Detections: {len(result)}")
print(f"Inference Latency: {result.speed.get('inference_ms', 0):.2f} ms")
print(f"Bounding Boxes: {result.boxes}")
print(f"Confidence Scores: {result.scores}")
print(f"Class Labels: {result.labels}")

# 4. Save visual overlay and JSON results
result.save("output_annotated.ppm")
result.to_json("output_result.json")
```

### Direct `CanonicalInferencePipeline`

For lower-level pipeline execution or integration into custom servers:

```python
import numpy as np
from spaceteknopolivision.inference.pipeline import CanonicalInferencePipeline
from spaceteknopolivision.inference.manifest import PreprocessManifest

# Configure preprocess manifest (e.g. 640x640 letterbox)
manifest = PreprocessManifest(target_size=(640, 640), fill_value=114)

pipeline = CanonicalInferencePipeline(
    model_or_engine=None,  # Or pass an engine/model instance
    manifest=manifest,
    conf_thresh=0.30,
    class_names={0: "target_object"}
)

# Run inference on arbitrary input
sample_img = np.zeros((720, 1280, 3), dtype=np.uint8)
result = pipeline(sample_img)

# Exact coordinate transform record is preserved
print(result.transform_record)
```

---

## 3. Serialization and Deserialization

`STVResult` provides zero-loss JSON serialization conforming to the Phase 5 result schema:

```python
from spaceteknopolivision.engine.vision_engine import STVResult

# Serialize to string
json_str = result.to_json(indent=2)

# Or write directly to file
result.to_json("predictions.json")

# Reconstruct STVResult from JSON
restored_result = STVResult.from_json("predictions.json")
assert len(restored_result) == len(result)
```

---

## 4. Command Line Interface (CLI)

The CLI provides two identical subcommands: `predict` and `infer`.

### Basic Inference

```bash
python -m spaceteknopolivision.cli infer \
    --model weights/best.stvm \
    --source data/samples/sample.ppm \
    --output runs/predict/output.ppm
```

### JSON Structured Output

Export detections and benchmark latency directly into a standardized JSON file:

```bash
python -m spaceteknopolivision.cli infer \
    --model weights/best.stvm \
    --source data/samples/sample.ppm \
    --output runs/predict/output.ppm \
    --output-json runs/predict/result.json
```

---

## 5. Model Registry Semantic Version Matching

Use `ModelRegistry.match` to look up models with semver constraints:

```python
from spaceteknopolivision.models.registry import ModelRegistry

# Match exact or major version
meta, factory = ModelRegistry.match("stv_net_detection", "^1.0.0")
print(f"Matched {meta.model_id} v{meta.version}")
```
