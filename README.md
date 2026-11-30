# SpaceTeknopoliVision (STV v3)

**Sovereign C++20 & PyTorch Computer Vision Ecosystem for Edge Hardware and Dense Field Scenes**

[![Official Portal](https://img.shields.io/badge/Portal-vision.linksphere.tr-2563eb)](https://vision.linksphere.tr)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Collection-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/collections/denizzhansahin/spaceteknopolivision)
[![Gradio Space](https://img.shields.io/badge/Live%20Demo-Gradio%20Space-10b981)](https://huggingface.co/spaces/denizzhansahin/SpaceTeknopoliVision)
[![License](https://img.shields.io/badge/License-STV--PRAL%20v2-7c3aed)](LICENSE)
[![X Follow](https://img.shields.io/badge/X-@spaceteknopoli-000000?logo=x)](https://x.com/spaceteknopoli)

---

## Overview

**SpaceTeknopoliVision (STV)** is an end-to-end computer vision platform engineered in **C++20** and **PyTorch** with zero external classic vision library dependencies. Designed for constrained edge devices (including physical Raspberry Pi 5), agricultural greenhouses, and real-time embedded deployments, STV unifies hardware-level SIMD preprocessing, custom neural detection, 42 deterministic native CV operators, and encrypted binary model delivery.

### Official Links
- **Web Portal & 23 Trilingual Guides (TR · EN · SR):** [https://vision.linksphere.tr](https://vision.linksphere.tr)
- **Hugging Face Collection:** [https://huggingface.co/collections/denizzhansahin/spaceteknopolivision](https://huggingface.co/collections/denizzhansahin/spaceteknopolivision)
- **Hugging Face Model Card:** [https://huggingface.co/denizzhansahin/SpaceTeknopoliVision](https://huggingface.co/denizzhansahin/SpaceTeknopoliVision)
- **Hugging Face Dataset:** [https://huggingface.co/datasets/denizzhansahin/SpaceTeknopoliVision-FirstDataset](https://huggingface.co/datasets/denizzhansahin/SpaceTeknopoliVision-FirstDataset)
- **Hugging Face Interactive Gradio Space:** [https://huggingface.co/spaces/denizzhansahin/SpaceTeknopoliVision](https://huggingface.co/spaces/denizzhansahin/SpaceTeknopoliVision)

---

## Architectural Pillars

| Pillar | Layer | Highlights |
| :--- | :--- | :--- |
| **STV** | Unified Ecosystem | End-to-end C++20 + PyTorch training, export, security, and edge runtime (`813` tests) |
| **STV-Net** | Neural Architecture (`v2 → v3`) | `RepConv` / `DWRepBlock` algebraic `fuse()`, `SPDConvP2ToP3` small-object slicing, `STVBiFPNLite`, NMS-Free `DualAssignHead` (`o2o`), `CWD + Logit/DFL` knowledge distillation |
| **STV-CV** | Native Vision Engine | `42` deterministic C++20 operators (`stv.cv.*.v1`) across 6 canonical domains (Geometry, Filtering, Segmentation, Color, Motion, PDE/Spectral) |
| **FusedISP** | SIMD Preprocessing | Single-pass ARM NEON / x86 AVX2 resize + letterbox + normalize (`~0.46 ms` for `1080p → 640p`), `64-byte` `ArenaPool`, zero-copy `DLPack`, `MemoryGatekeeper` |
| **`.stvm`** | Encrypted Edge Format | `128-byte` header zero-copy `mmap` container (`FP16: 2.18 MB`, `INT8: 1.38 MB`) + optional `AES-256-GCM AEAD` encryption |

---

## Verification Scope (Scientific Transparency)

- **Officially Verified (through v3):** **Object Detection** — evaluated on `100` unseen field images (`seed=42`, `4,010` ground-truth objects), ONNX 4T/16T CPU inference, `2×2` tiling ablation, and physical Raspberry Pi 5 on-device CPU training & live inference.
- **Community Preview (Openly Shared for Testing):** Instance segmentation, spatial robotic intelligence (`SpatialSession`, SLAM, Vision-RAG), temporal state cache (`TFC/TSC`), monocular depth, OCR, anomaly detection, open-vocabulary detection, pose, and optional read-only `mcp/` bridge.

---

## Verified STV-Net v3 Performance Highlights

| Model | Deploy Size | Test `mAP@50` | `F1` (`conf=0.25`) | Dense Canopy Recall (`≥15 GT`) | Zero-Det Failures | Isolated CPU FPS | GPU Power |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STVNet-Nano v3 (KD)** | **2.18 MB** | 0.6374 | **0.5282** | **61.4%** | **0 / 100** | **31.99 FPS** | **17.62 W** |
| **STVNet-Small v3** | 7.50 MB | 0.6373 | 0.4687 | 39.8% | 1 / 100 | 6.43 FPS | 22.84 W |
| **STVNet-Nano v3 (Pi 5 Train)** | **2.18 MB** | 0.5621 | 0.4227 | 46.9% | **0 / 100** | **31.99 FPS** | 17.62 W |

- **Physical Raspberry Pi 5 On-Device Training:** `20` epochs completed directly on ARM Cortex-A76 CPU in **`2.35 hours`** under **`~0.86 GB`** peak RAM (`ActiveMemoryGovernor` + step-level resume).
- **Edge ONNX Throughput:** `42.69 FPS` (`23.4 ms`, 4-thread FP32 @ 640 server-edge) · `23.89 FPS` ONNX on Pi 5 · `11.81 FPS` live `.stvm` video on Pi 5.

---

## Installation & Quick Start

### Python SDK (`stv_net`)
```bash
git clone https://github.com/denizzhansahin/SpaceTeknopoliVision.git
cd SpaceTeknopoliVision
pip install -e .
```

### C++20 Native Core (`core_cpp`)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Python Inference Example
```python
from stv_net import STVMPredictor, STVONNXPredictor

# Native .stvm runtime
predictor = STVMPredictor("weights/stvnet_nano_v3_kd.stvm", conf_threshold=0.25)
detections = predictor.predict("greenhouse_frame.jpg")
print(f"Detections: {len(detections)}")

# Or ONNX Runtime
onnx_pred = STVONNXPredictor("weights/stvnet_nano_v3_kd.onnx", conf_threshold=0.25)
onnx_dets = onnx_pred.predict("greenhouse_frame.jpg")
```

### Repository Structure
```text
SpaceTeknopoliVision/
├── core_cpp/           # Sovereign C++20 core, FusedISP (NEON/AVX2), 42 STV-CV operators, compiler & memory
├── stv_net/            # PyTorch STVNet v2/v3 architectures, trainer, KD, .stvm & ONNX predictors
├── cmake/              # CMake build toolchain modules
├── docs/               # Technical specs, 28 ADRs, capability matrix & release reports
├── examples/           # C++20 & Python integration examples
├── mcp/                # Optional read-only local MCP bridge (Community Preview)
├── tests/              # Unit & integration test suites
├── tools/              # Dataset auditor, augmenter & synthetic generators
├── CMakeLists.txt      # Native C++20 build entry
├── pyproject.toml      # Python packaging metadata
└── LICENSE             # STV-PRAL v2 (Denizhan Şahin)
```

---

## License (`STV-PRAL v2`)

Copyright © 2026 **Denizhan Şahin**. All Rights Reserved.

| Usage Type | Status | Condition |
| :--- | :---: | :--- |
| **Personal Learning & Hobby Projects** | Permitted (Free) | Non-commercial only; attribution required |
| **Student Projects, Coursework & Portfolios** | Permitted (Free) | Non-commercial only; attribution required |
| **Academic Papers, Theses, Preprints (arXiv / IEEE / etc.)** | **Prior Written Permission Required** | Written approval from Denizhan Şahin |
| **Commercial Use, SaaS, OEM & Enterprise** | **Prior Written Permission Required** | Separate written commercial license |
| **Governing Law & Jurisdiction** | **Republic of Türkiye** | Primary priority before Courts & Execution Offices of the Republic of Türkiye |

See [`LICENSE`](LICENSE) for full official English and Turkish terms.

---

## Contact & Social Channels

- **Author:** Denizhan Şahin ([denizhansahin.com](https://www.denizhansahin.com))
- **Official Portal:** [https://vision.linksphere.tr](https://vision.linksphere.tr)
- **Email:** `denizhan@linksphere.tr` · `mobilhaber@gmail.com`
- **X (Fastest Contact):** [@spaceteknopoli](https://x.com/spaceteknopoli)
- **YouTube:** [@SpaceTeknopoli](https://www.youtube.com/@SpaceTeknopoli)
- **Instagram:** [@spaceteknopoli](https://www.instagram.com/spaceteknopoli/)
