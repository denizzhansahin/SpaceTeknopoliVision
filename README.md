<div align="center">

<img src="assets/hero_banner_github.svg" alt="SpaceTeknopoliVision v3 Reka Nišava — Sovereign C++20 & PyTorch Edge Vision Ecosystem" width="100%" />

<h1>SpaceTeknopoliVision v3 — "Reka Nišava"</h1>

<p align="center">
  <a href="https://vision.linksphere.tr"><img src="https://img.shields.io/badge/PORTAL-vision.linksphere.tr-2563EB?style=for-the-badge&logo=cloudflare&logoColor=white" alt="Portal" /></a>
  <a href="https://huggingface.co/collections/denizzhansahin/spaceteknopolivision-6b0d317569a986c8d1e3f600"><img src="https://img.shields.io/badge/HUGGING_FACE-Collection-F59E0B?style=for-the-badge&logo=huggingface&logoColor=111827" alt="Collection" /></a>
  <a href="https://huggingface.co/denizzhansahin/SpaceTeknopoliVision"><img src="https://img.shields.io/badge/MODELS-STVNet_v3_Zoo-8B5CF6?style=for-the-badge&logo=huggingface&logoColor=white" alt="Models" /></a>
  <a href="https://huggingface.co/datasets/denizzhansahin/SpaceTeknopoliVision-FirstDataset"><img src="https://img.shields.io/badge/DATASET-FirstDataset_v3-10B981?style=for-the-badge&logo=huggingface&logoColor=white" alt="Dataset" /></a>
  <a href="https://huggingface.co/spaces/denizzhansahin/SpaceTeknopoliVision"><img src="https://img.shields.io/badge/LIVE_DEMO-Gradio_Space-EC4899?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio Space" /></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-STV--PRAL_v2-E11D48?style=flat-square" alt="License" /></a>
  <a href="https://doi.org/10.5281/zenodo.24698675"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24698675.svg" alt="DOI" /></a>
  <a href="#-5-pillar-sovereign-architecture"><img src="https://img.shields.io/badge/CORE-C++20_NEON_%2F_AVX2-0EA5E9?style=flat-square" alt="C++20" /></a>
  <a href="#-verified-stv-net-v3-performance-highlights"><img src="https://img.shields.io/badge/TESTS-813_Passing-10B981?style=flat-square" alt="Tests" /></a>
  <a href="#-visual-field-showcase--diagnostics"><img src="https://img.shields.io/badge/HARDWARE-Raspberry_Pi_5_Verified-C51A4A?style=flat-square&logo=raspberrypi&logoColor=white" alt="Pi 5" /></a>
  <a href="https://x.com/spaceteknopoli"><img src="https://img.shields.io/badge/X-@spaceteknopoli-000000?style=flat-square&logo=x&logoColor=white" alt="X" /></a>
  <a href="https://www.youtube.com/@SpaceTeknopoli"><img src="https://img.shields.io/badge/YouTube-@SpaceTeknopoli-FF0000?style=flat-square&logo=youtube&logoColor=white" alt="YouTube" /></a>
  <a href="https://www.instagram.com/spaceteknopoli/"><img src="https://img.shields.io/badge/Instagram-@spaceteknopoli-E4405F?style=flat-square&logo=instagram&logoColor=white" alt="Instagram" /></a>
</p>

<p align="center">
  <a href="https://www.producthunt.com/products/spaceteknopolivision-reka-nisava?embed=true&amp;utm_source=badge-featured&amp;utm_medium=badge&amp;utm_campaign=badge-spaceteknopolivision-reka-nisava" target="_blank" rel="noopener noreferrer"><img alt="SpaceTeknopoliVision (Reka Nišava) - Zero-dependency C++20 SIMD + PyTorch Edge AI vision engine | Product Hunt" width="250" height="54" src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1338390&amp;theme=light&amp;t=1796119352955" /></a>
</p>

<p>
  <strong>SpaceTeknopoliVision v3 ("Reka Nišava")</strong> is a sovereign, multi-platform computer vision ecosystem engineered from scratch in <strong>C++20</strong> and <strong>PyTorch</strong> with <strong>zero external classic vision library dependencies</strong> — scaling from NVIDIA RTX workstations and multi-core Linux/Windows/macOS x86 servers to physical <strong>Raspberry Pi 5</strong> and embedded ARM64 hardware. Named <em>Reka Nišava</em> after the Nišava River in Niš, Serbia, where the core engine was written.
</p>

<p>
  <a href="https://vision.linksphere.tr">🌐 24 Trilingual Guides (TR · EN · SR)</a> •
  <a href="https://huggingface.co/spaces/denizzhansahin/SpaceTeknopoliVision">🍓 Try Live Browser Demo</a> •
  <a href="https://huggingface.co/denizzhansahin/SpaceTeknopoliVision">📦 Download Weights</a> •
  <a href="https://zenodo.org/records/24698675">📄 Zenodo Paper (DOI: 10.5281/zenodo.24698675)</a> •
  <a href="https://vision.linksphere.tr/benchmarks">📊 Interactive Benchmarks</a>
</p>

</div>

---

## 🏗️ 5-Pillar Sovereign Architecture

<div align="center">
  <img src="assets/pillars_arch.svg" alt="SpaceTeknopoliVision 5-Pillar Architecture" width="100%" />
</div>

| Pillar | Layer | Core Capabilities |
| :--- | :--- | :--- |
| **🟦 STV** | Unified Ecosystem | End-to-end C++20 + PyTorch training, export, security, and edge runtime (`31+` CLI commands · `813` passing tests) |
| **🟪 STV-Net** | Dual-Gen Neural Zoo (`v2` & `v3 "Reka Nišava"`) | **`v3` ("Reka Nišava"):** `RepConv` / `DWRepBlock` algebraic `fuse()`, lossless `SPDConvP2ToP3`, `STVBiFPNLite`, NMS-Free `DualAssignHead` (`o2o`), `CWD + Logit/DFL` KD · **`v2` (Hybrid Neuro-Transformer):** `2D-RoPE` + `O(N) FocusedLinearAttention`, `GlobalTransformer (Pre-RMSNorm + SwiGLU)`, `MS-Deformable Cross-Attention + CDN`, `CoordinateAttention2d`, Transformer QKV/FFN `LoRA` |
| **🟩 STV-CV** | Native Vision Engine | `42` deterministic C++20 operators (`stv.cv.*.v1`) across 6 canonical domains (Geometry, Filtering, Segmentation, Color, Motion, PDE/Spectral) |
| **🩵 FusedISP** | Cross-Platform SIMD & Memory | Single-pass ARM NEON / x86 AVX2 resize + letterbox + normalize (`~0.46 ms` for `1080p → 640p`), `64-byte` `ArenaPool`, zero-copy `DLPack`, cross-platform `MemoryGatekeeper` (macOS `mach_task_self`, Linux `/proc/self/statm` & `malloc_trim`, Windows `GetProcessMemoryInfo`) |
| **🟧 `.stvm`** | Encrypted Edge Format | `128-byte` header zero-copy `mmap` container (`FP16: 2.18 MB`, `INT8: 1.38 MB`) + optional `AES-256-GCM AEAD` weight encryption |

---

## 📸 Visual Field Showcase & Diagnostics

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/agroalert_pi5_edge.jpg" alt="Physical Raspberry Pi 5 Edge Field Deployment" width="100%" />
      <br/><sub><strong>Physical Raspberry Pi 5 Edge Field Stack</strong> — 23.89 FPS ONNX · 2.35h on-device CPU training</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/stv_optical_stack.jpg" alt="STV Optical Stack & Native Vision Pipeline" width="100%" />
      <br/><sub><strong>Sovereign Optical &amp; Native Vision Pipeline</strong> — FusedISP NEON/AVX2 → STV-Net v3 → STV-CV</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/scene01_nano_v3.jpg" alt="STVNet-Nano v3 Dense Canopy Detection" width="100%" />
      <br/><sub><strong>Dense Canopy Detection (STVNet-Nano v3 KD)</strong> — 61.4% recall under heavy leaf occlusion · 0 zero-det</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/pi5_test1.jpg" alt="Raspberry Pi 5 Unseen Field Detection" width="100%" />
      <br/><sub><strong>Raspberry Pi 5 Unseen Test Evaluation</strong> — 4 growth stages (Buds · Flowers · Unripe · raspberry)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/nano_v3_results.png" alt="STVNet-Nano v3 KD 100-Epoch Convergence" width="100%" />
      <br/><sub><strong>STVNet-Nano v3 (KD) 100-Epoch Training Curves</strong></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/nano_v3_confusion_matrix.png" alt="STVNet-Nano v3 Normalized Confusion Matrix" width="100%" />
      <br/><sub><strong>Normalized 4-Class Confusion Matrix</strong></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/medium_v3_results.png" alt="STVNet-Medium v3 300-Epoch Convergence" width="100%" />
      <br/><sub><strong>STVNet-Medium v3 ("Reka Nišava") 300-Epoch Curves</strong> — 0.6640 Test / 0.6791 ONNX mAP@50</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/medium_v3_confusion_matrix.png" alt="STVNet-Medium v3 Confusion Matrix" width="100%" />
      <br/><sub><strong>STVNet-Medium v3 Confusion Matrix</strong> — #1 F1 0.5326 · 0/100 Zero-Det</sub>
    </td>
  </tr>
</table>

---

## 📊 Verified STV-Net v3 Performance Highlights

> **Scientific Transparency:** Through **v3**, **Object Detection** is officially verified across `100` unseen field images (`seed=42`, `4,010` GT objects), ONNX 4T/16T CPU inference, `2×2` tiling ablation, and physical Raspberry Pi 5 on-device training & inference. Instance segmentation, spatial robotic intelligence (`SpatialSession`, SLAM, Vision-RAG), `TFC/TSC`, monocular depth, OCR, anomaly detection, open-vocabulary, pose, and optional read-only `mcp/` bridge are openly shared as **Community Preview**.

| Model | Params | Deploy `.stvm` | Test `mAP@50` | `mAP@50-95` | `F1` (`conf=0.25`) | Dense Recall (`≥15 GT`) | Zero-Det Failures | Isolated CPU FPS | GPU Power |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STVNet-Nano v3 (KD)** | `1.13M` | **`2.18 MB`** | **`0.6374`** | `0.3308` | **`0.5282`** | **`61.4%`** | **`0 / 100`** | **`31.99 FPS`** | `17.62 W` |
| **STVNet-Small v3** | `3.92M` | `7.50 MB` | `0.6373` *(ONNX INT8: `0.6545`)* | **`0.3568`** | `0.4687` | `39.8%` | **`0 / 100`** | `6.43 FPS` | `44.89 W` |
| **STVNet-Nano v3 (Pi 5 20-Ep)** | `1.13M` | **`2.18 MB`** | `0.2851` *(ONNX 416: `0.3160`)* | `0.1238` | `0.4157` | `49.7%` | **`0 / 100`** | `28.68 FPS` | **`16.12 W`** |
| **STVNet-Small v2** | `6.24M` | `12.09 MB` | `0.3837` | `0.1844` | `0.4866` | `53.8%` | **`0 / 100`** | `4.65 FPS` | `56.57 W` |
| **STVNet-Nano v2** | `1.04M` | **`2.10 MB`** | `0.2221` | `0.1028` | `0.3866` | `34.3%` | **`0 / 100`** | `15.85 FPS` | `35.20 W` |
| **STVNet-Medium v3** | `6.75M` | `12.91 MB` | **`0.6640`** *(ONNX: **`0.6791`**)* | **`0.3681`** *(ONNX: **`0.3900`**)* | **`0.5326` (#1)** | `52.0%` | **`0 / 100`** | `3.72 FPS` *(ONNX 16T: `21.04`)* | `84.38 W` *(`58.91` GPU FPS)* |

- 🖥️ **Multi-Platform Hardware Scaling:** **`54.54 FPS`** on NVIDIA RTX A5000 (`17.62 W`, `54.5 MB` peak VRAM) · **`52.64 FPS`** on 16-thread x86 ONNX · **`42.69 FPS`** on 4-thread edge CPU · **`23.89 FPS`** ONNX & **`11.81 FPS`** `.stvm` video on physical Raspberry Pi 5 (`20`-epoch on-device CPU training in **`2.35 hours`** under **`~0.86 GB`** RAM).
- 🧠 **11-Variant Model Family (`Reka Nišava` v3 + Hybrid Neuro-Transformer v2):**
  - **v3 ("Reka Nišava" — 5 Tiers, 16-byte SIMD, P5-Pruned, NMS-Free):** `Nano v3` (`1.13M` deploy / `1.53M` train — *Verified*), `Small v3` (`3.92M` / `4.90M` — *Verified*), **`Medium v3`** (`6.75M` / `8.13M`, `12.91 MB` `.stvm`, `6.78 MB` INT8 — ***Verified***: `#1 F1 0.5326`, `0.6791` ONNX mAP@50, `58.91 FPS` GPU), **`Large v3`** (`14.38M` / `17.30M`, `[64..576]` — *Architecture Ready*), **`XLarge v3`** (`23.70M` / `28.57M`, `[80..704]`, `500` queries — *Architecture Ready*).
  - **v2 (7-Stage Hybrid Neuro-Transformer — 6 Tiers):** `Nano v2` (`1.045M`), `Micro v2` (`2.96M`), `Small v2` (`6.243M`), `Medium v2` (`18.96M`), `Large v2` (`33.55M`), and `XLarge v2` (`62.90M`, `500` dynamic queries, `6`-layer MS-Deformable Decoder + Transformer LoRA).

---

## ⚡ Quick Start & Practical Usage (Linux · Windows · macOS)

<details open>
<summary><strong>🐍 Python SDK (`stv_net`) + Pretrained Weights from Hugging Face</strong></summary>

```bash
git clone https://github.com/denizzhansahin/SpaceTeknopoliVision.git
cd SpaceTeknopoliVision
pip install -e .
```

```python
from huggingface_hub import hf_hub_download
from stv_net import STVMPredictor, STVONNXPredictor

# Native zero-copy .stvm runtime (2.18 MB FP16)
stvm_file = hf_hub_download("denizzhansahin/SpaceTeknopoliVision", "weights/stvnet_nano_v3_kd.stvm")
predictor = STVMPredictor(stvm_file, conf_thresh=0.25)
res = predictor.predict("greenhouse_frame.jpg")
print(f"STVMPredictor detections: {res['num_detections']}")

# Or ONNX Runtime (42.69 FPS @ 4T CPU / 23.89 FPS on Pi 5)
onnx_file = hf_hub_download("denizzhansahin/SpaceTeknopoliVision", "weights/stvnet_nano_v3_kd.onnx")
onnx_pred = STVONNXPredictor(onnx_file, conf_thresh=0.25)
onnx_res = onnx_pred.predict("greenhouse_frame.jpg")
print(f"ONNX detections: {onnx_res['num_detections']}")
```

</details>

<details>
<summary><strong>⚙️ Native C++20 Core (`core_cpp` — NEON / AVX2)</strong></summary>

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

</details>

<details>
<summary><strong>📂 Repository Structure</strong></summary>

```text
SpaceTeknopoliVision/
├── assets/             # Crisp SVG architecture banners & verified field visuals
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

</details>

---

## ⚖️ License (`STV-PRAL v2`)

Copyright © 2026 **Denizhan Şahin**. All Rights Reserved.

| Usage Type | Status | Condition |
| :--- | :---: | :--- |
| **Personal Learning & Hobby Projects** | ✅ Permitted (Free) | Non-commercial only · Attribution required |
| **Student Projects, Coursework & Portfolios** | ✅ Permitted (Free) | Non-commercial only · Attribution required |
| **Academic Papers, Theses, Preprints (arXiv / IEEE / etc.)** | 🔒 **Prior Written Permission Required** | Written approval from Denizhan Şahin |
| **Commercial Use, SaaS, OEM & Enterprise** | 🔒 **Prior Written Permission Required** | Separate written commercial license |
| **Governing Law & Primary Jurisdiction** | 🇹🇷 **Republic of Türkiye** | Courts & Execution Offices of the Republic of Türkiye |

See [`LICENSE`](LICENSE) for full official English and Turkish terms.

---

## 📬 Contact & Official Channels

<div align="center">

[![Portal](https://img.shields.io/badge/Web_Portal-vision.linksphere.tr-2563EB?style=for-the-badge)](https://vision.linksphere.tr)
[![X](https://img.shields.io/badge/Fastest_Contact-@spaceteknopoli-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/spaceteknopoli)
[![YouTube](https://img.shields.io/badge/YouTube-@SpaceTeknopoli-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@SpaceTeknopoli)
[![Instagram](https://img.shields.io/badge/Instagram-@spaceteknopoli-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/spaceteknopoli/)

**Author:** Denizhan Şahin ([denizhansahin.com](https://www.denizhansahin.com)) · **Email:** `denizhan@linksphere.tr` · `mobilhaber2025@gmail.com`

</div>

---

## 📚 Citation (Zenodo DOI)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24698675.svg)](https://doi.org/10.5281/zenodo.24698675)

```bibtex
@misc{sahin2026spaceteknopolivision,
  author    = {Denizhan {\c{S}}ahin},
  title     = {SpaceTeknopoliVision v3 ("Reka Ni{\v{s}}ava"): A Sovereign C++20 and PyTorch Computer Vision Ecosystem},
  year      = {2026},
  month     = dec,
  version   = {v3.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24698675},
  url       = {https://doi.org/10.5281/zenodo.24698675}
}
```
