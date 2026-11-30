# SpaceTeknopoliVision — Plan 18 Canonical Capability Matrix

**Release Version:** `1.0.0` | **Codename:** `Plan18-Master-Production-Release`
**Audit Timestamp:** `2026-10-18T14:25:57.054286+00:00`
**Total Capabilities:** `36` | **RELEASED:** `36 (100.0%)` | **SPECIFIED:** `0` | **PROPOSED:** `0`

> [!NOTE]
> Bu doküman `artifacts/verification/capability_matrix.json` manifesto dosyasından otomatik olarak üretilmiştir.
> Plan 18 Kural 1 uyarınca, dokümantasyon beyanları değil doğrudan kod ve test kanıtları esas alınır.

---

## Dimension 1 Core And Differentiable Cv

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.cv.modules_42` | **42 STV-CV Native Classical Modules** | **`RELEASED`** | `core_cpp/include/stv/cv/stv_cv.hpp`<br>`spaceteknopolivision/cv/__init__.py` | None. 42 modules are fully verified and integrated. |
| `cap.cv.differentiable_cv_surface` | **Differentiable CV & Autograd Operators** | **`RELEASED`** | `core_cpp/include/stv/vision/graph/operator_descriptor.hpp`<br>`spaceteknopolivision/vision/gradient_policy.py` | Fully released in Faz Y4. C++20 StraightThrough gradient policy, Plan 18 Rule 8 autograd guards, and float64 torch.autograd.gradcheck verified across resize, warp, color, blur, morphology, and soft-argmax. |
| `cap.cv.transform_replay` | **Transform Trace & Inverse Geometry Replay** | **`RELEASED`** | `spaceteknopolivision/training/target_adapter.py`<br>`core_cpp/include/stv/vision/contracts/coordinate_frame.hpp` | Fully released in Faz Y4. Synchronous transformation and exact inverse replay across HBB, OBB, Keypoints with visibility preservation, Polylines, and Masks. |

---

## Dimension 2 Model Tasks And Zoo

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.task.object_detection_hbb_obb` | **Object Detection (Horizontal & Rotated BBoxes)** | **`RELEASED`** | `spaceteknopolivision/engine/vision_engine.py`<br>`core_cpp/include/stv/cv/geometry_primitives.hpp` | Full closed-set detection pipeline operational. |
| `cap.task.instance_segmentation` | **Instance Segmentation (Polygons & Bitmasks)** | **`RELEASED`** | `spaceteknopolivision/engine/vision_engine.py`<br>`spaceteknopolivision/engine/batch_predictor.py` | Integrated with PointRend and GrabCut post-refinement. |
| `cap.task.universal_contracts` | **Universal Task & Model Contracts (C++20 & Python)** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks.hpp`<br>`core_cpp/include/stv/vision/tasks/task_contracts.hpp` | Zero-heap C++20 borrowed views and Python typed contracts with ModelRegistry operational. |
| `cap.task.semantic_and_panoptic` | **Semantic & Panoptic Segmentation** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks/task_contracts.hpp`<br>`spaceteknopolivision/vision/task_contracts.py` | Released in Faz Y3. C++20 zero-heap views, ModelFactory stv_net_semantic / stv_net_panoptic, and PQ/SQ/RQ metrics operational. |
| `cap.task.keypoint_pose` | **Keypoint & Human/Animal Pose Estimation** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks/task_contracts.hpp`<br>`spaceteknopolivision/vision/task_contracts.py` | Released in Faz Y3. KeypointResultView, stv_net_pose model, OKS/PCK metrics, and COCO keypoints converter operational. |
| `cap.task.monocular_depth` | **Monocular Depth Estimation** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks/task_contracts.hpp`<br>`spaceteknopolivision/depth/depth_estimator.py` | Released in Faz Y10. Monocular depth estimator, SILog loss, DepthPrediction contract, stv_net_depth factory, and depth evaluation metrics operational. |
| `cap.task.ocr_document_vision` | **OCR & Layout Document Vision** | **`RELEASED`** | `core_cpp/include/stv/vision/ocr/ctc_beam_search.hpp`<br>`core_cpp/include/stv/vision/tasks/task_contracts.hpp` | Released in Faz Y10. Zero-heap C++20 CTC beam search, DocumentGraph layout with reading order, OCRPrediction contract, stv_net_ocr factory, and CER/WER/ExactMatch metrics operational. |
| `cap.task.industrial_anomaly_localization` | **Industrial Inspection & Patch Anomaly** | **`RELEASED`** | `core_cpp/include/stv/vision/anomaly/memory_bank_matcher.hpp`<br>`core_cpp/include/stv/vision/tasks/task_contracts.hpp` | Released in Faz Y10. Patch nearest-neighbor memory bank matcher, coreset greedy subsampling, AnomalyPrediction contract, stv_net_anomaly factory, and AUROC/AP metrics operational. |
| `cap.task.image_retrieval_embedding` | **Visual Embedding & Image Retrieval** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks/task_contracts.hpp`<br>`spaceteknopolivision/vision/task_contracts.py` | Released in Faz Y3. EmbeddingResultView, stv_net_retrieval model, Recall@K / MRR / mAP evaluation, and retrieval pairs converter operational. |
| `cap.task.open_vocabulary_detection` | **Open-Vocabulary Text-Conditioned Detection** | **`RELEASED`** | `core_cpp/include/stv/nn/vision_language/similarity_ops.hpp`<br>`spaceteknopolivision/foundation/open_vocabulary.py` | Released in Faz Y5. Zero-shot classification, text-conditioned detection, calibrated score thresholding, and unknown-class false positive rejection operational. |
| `cap.task.promptable_segmentation_video_memory` | **Promptable Segmentation & Temporal Video Memory** | **`RELEASED`** | `core_cpp/include/stv/vision/tasks/promptable_mask.hpp`<br>`core_cpp/include/stv/vision/tasks/track_memory.hpp` | Released in Faz Y5. Multi-candidate mask generation with q_k composite ranking, interactive correction click loop, and stream-isolated temporal video memory. |

---

## Dimension 3 Representation And Pretraining

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.repr.stv_net_hybrid_backbone` | **STV-Net Hybrid Backbone (Aniso-CSP, GRDS, BiFPN)** | **`RELEASED`** | `stv_net/layers/csp_stage.py`<br>`stv_net/layers/bifpn.py` | All backbone primitives operational with structural reparameterization. |
| `cap.repr.cv_deep_feature_fusion` | **Classical CV and Deep Feature Fusion Adapter** | **`RELEASED`** | `stv_net/layers/cv_feature_adapter.py`<br>`core_cpp/include/stv/nn/cv_feature_adapter.hpp` | Implemented in Phase X7 with Gated Residual & Cross-Attention. |
| `cap.repr.self_supervised_pretraining` | **Self-Supervised Pretraining (Masked Image / Teacher-Student)** | **`RELEASED`** | `stv_net/pretraining/patch_target_builder.py`<br>`stv_net/pretraining/masked_image_model.py` | Released in Faz Y6. Masked patch modeling with L1 reconstruction loss, multi-crop visual sampling, and frozen linear probe validation. |

---

## Dimension 4 Training Engine And Scalability

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.train.loss_suite` | **Multi-Task Loss Suite (VFL, SIoU, PointRend, NWD)** | **`RELEASED`** | `core_cpp/include/stv/nn/probabilistic_box_ops.hpp`<br>`core_cpp/src/nn/probabilistic_box_ops.cpp` | Complete loss suite with analytic gradient derivatives. |
| `cap.train.run_state_and_recovery` | **Training Run State Machine & Deterministic Resume** | **`RELEASED`** | `spaceteknopolivision/training/run_state.py`<br>`spaceteknopolivision/training/checkpoint_manager.py` | Released in Faz Y7. TrainingRunState formal state machine, AtomicCheckpointManager with atomic write and top-K retention, and deterministic resume verification. |
| `cap.train.distributed_training` | **Distributed Scalability & Precision Engine** | **`RELEASED`** | `core_cpp/include/stv/nn/precision_policy.hpp`<br>`core_cpp/include/stv/nn/tensor_statistics.hpp` | Released in Faz Y7. SingleProcessStrategy edge fallback, DistributedDataParallelStrategy, 1/N scaled GradientAccumulator, DynamicGradScaler, and ActivationCheckpointPolicy. |
| `cap.train.teacher_student_distillation` | **Knowledge Distillation Engine** | **`RELEASED`** | `core_cpp/include/stv/nn/distillation_ops.hpp`<br>`stv_net/pretraining/teacher_student.py` | Released in Faz Y6. Temperature-scaled KL divergence, intermediate feature MSE/cosine alignment, centering/sharpening collapse prevention, and momentum schedule parameter tracking. |

---

## Dimension 5 Optimization Compiler And Runtime

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.opt.ptq_quantization_drift_gate` | **INT8 PTQ & Quantization Drift Gate** | **`RELEASED`** | `spaceteknopolivision/runtime/quantization.py`<br>`docs/configuration_reference.md` | Operational via STV_QUANT_DRIFT_GATE fallback to FP32. |
| `cap.opt.vision_graph_and_memory_planner` | **VisionGraph DAG Execution & Static Memory Lifetime Planner** | **`RELEASED`** | `core_cpp/include/stv/vision/graph/vision_graph.hpp`<br>`spaceteknopolivision/vision/graph.py` | Kahn topological sort and ScratchArena static peak prediction operational. |
| `cap.opt.heterogeneous_scheduler_cost_model` | **Heterogeneous Cost Model J(o,b) & Backpressure Controller** | **`RELEASED`** | `spaceteknopolivision/scheduler/cost_model.py`<br>`spaceteknopolivision/scheduler/backpressure.py` | Device placement and Little's Law queue regulation operational. |
| `cap.opt.tiled_roi_coverage_audit` | **Tiled ROI Coverage Auditor** | **`RELEASED`** | `spaceteknopolivision/scheduler/tile_roi_planner.py` | Verified epsilon-pixel reconstruction precision. |
| `cap.opt.stvm_crypto_serialization` | **STVM Binary Serializer & AES-256-GCM Encryption** | **`RELEASED`** | `spaceteknopolivision/runtime/stvm_runtime.py`<br>`core_cpp/include/stv/runtime/stvm_crypto.hpp` | Cryptographic tamper protection and zero-copy mmap loading operational. |
| `cap.opt.graph_compiler_rewrite_passes` | **Graph Compiler IR & Fusion Passes** | **`RELEASED`** | `core_cpp/include/stv/compiler/ir.hpp`<br>`core_cpp/include/stv/compiler/rewrite_pass.hpp` | Released in Faz Y8. GraphIR, topological SHA-256 graph hashing, DeadCodeElimination, ConstantFolding, ConvBNReluFusion passes, and GraphDiff. |
| `cap.opt.dynamic_shape_profiles` | **Dynamic Shape Profiles (min/opt/max)** | **`RELEASED`** | `core_cpp/include/stv/compiler/shape_profiles.hpp`<br>`spaceteknopolivision/compiler/shape_profiles.py` | Released in Faz Y8. ShapeProfile min/opt/max bounds, memory ceiling, ProfileFallbackPolicy (REJECT, RESIZE_PAD, FALLBACK_GENERAL, TILE), and CompileCache. |

---

## Dimension 6 Data Eval And Production Ops

| ID | Yetenek Adı | Durum | Kanıt Dosyaları | Açıklama |
| :--- | :--- | :---: | :--- | :--- |
| `cap.ops.universal_contracts` | **Universal ImageSpec, TensorSpec & CoordinateFrame Contracts** | **`RELEASED`** | `core_cpp/include/stv/vision/contracts/image_spec.hpp`<br>`core_cpp/include/stv/vision/contracts/tensor_spec.hpp` | Full C++20 and Python bidirectional zero-copy contract operational. |
| `cap.ops.train_data_bridge_synthetic_corruptions` | **Train-Data Bridge & Synthetic Corruptions Simulator** | **`RELEASED`** | `spaceteknopolivision/dataset/dataset_builder.py`<br>`spaceteknopolivision/dataset/dataset_intelligence.py` | Sensor noise, motion blur, lens flare, illumination and anomaly mining operational. |
| `cap.ops.calibration_ece_ood` | **ECE Calibration (Equal-Mass) & Dirichlet OOD Detector** | **`RELEASED`** | `spaceteknopolivision/calibration/calibration_metrics.py`<br>`spaceteknopolivision/evaluation/ood_detector.py` | Reliability diagrams, Brier score and epistemic uncertainty operational. |
| `cap.ops.spdx_sbom_and_zero_trademarks` | **SPDX 2.3 SBOM & Zero Prohibited Trademarks Enforcer** | **`RELEASED`** | `spaceteknopolivision/release/sbom.py`<br>`artifacts/verification/spdx_sbom.json` | Automated static scanner and SPDX 2.3 package provenance operational. |
| `cap.ops.master_release_gates_7` | **7 Master Release Gates Enforcer** | **`RELEASED`** | `tools/release_gate_audit.py`<br>`artifacts/verification/release_manifest.json` | Verified passing on Darwin arm64 C++20. |
| `cap.ops.dataset_manifest_and_leakage_audit` | **Sample Manifest & Group Split Leakage Audit** | **`RELEASED`** | `core_cpp/include/stv/vision/contracts/artifact_provenance.hpp`<br>`spaceteknopolivision/dataset/lineage.py` | Operational in Faz Y2 with GroupSplitter, SplitAuditor, LineageTracker, BenchmarkRunner and Bootstrap 95% CI. |
| `cap.ops.camera_3d_geometry_pnp` | **Camera 3D Calibration, PnP & Epipolar Geometry** | **`RELEASED`** | `core_cpp/include/stv/geometry3d/camera_intrinsics.hpp`<br>`core_cpp/include/stv/geometry3d/se3.hpp` | Released in Faz Y9. Pinhole camera model with Brown-Conrady distortion, SE(3) pose algebra, DLT PnP with Huber robust refinement and RANSAC, two-view linear DLT triangulation with cheirality verification, rectified stereo disparity-to-depth, Essential/Fundamental matrices, and planar homography calibration. |
| `cap.ops.runtime_telemetry_canary_rollback` | **Production Observability, Provenance Security & Offline Rollback** | **`RELEASED`** | `core_cpp/include/stv/telemetry/node_telemetry.hpp`<br>`core_cpp/include/stv/telemetry/telemetry_sink.hpp` | Released in Faz Y10 and hardened in Faz Y11. Cryptographic HMAC-SHA256 model signing, zero-network air-gapped offline rollback bundle switching, privacy-preserving structured telemetry guard, bounded disk circular rotation, zero-heap BoundedTelemetrySink, and parser robustness fuzzing operational. |

---
