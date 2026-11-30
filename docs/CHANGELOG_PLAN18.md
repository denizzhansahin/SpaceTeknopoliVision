# SpaceTeknopoliVision — Plan 18 Sürüm Günlüğü (Changelog)

## Sürüm 1.0.0 — Plan 18 Master Production Release (2026-10-18)

### Genel Bakış
SpaceTeknopoliVision Plan 18 görsel yapay zeka platformu, Faz Y0'dan Faz Y12'ye kadar 13 ardışık fazda eksiksiz tamamlanmıştır.
Tüm yetenekler (36/36) `RELEASED` durumunda doğrulanmış, test tabanı 813 birim/entegrasyon testine (298 C++20, 515 Python) ulaşmış ve 8/8 Master Yayın Kapısı onaylanmıştır.

---

### Faz Bazında Teslim Edilen Başlıca Mimari Bileşenler

#### 1. Faz Y0 — Capability Truth Audit ve Baseline Lock
- 42 yerel C++20/Python modülü envanteri ve disk üzerindeki varlığı doğrulandı.
- Plan 18'in 6 boyutundaki 36 kabiliyetin 9 seviyeli kanıt haritalaması (`capability_matrix.json`) kilitlendi.
- Doküman tazeliği ve kopya dosya denetimi (`duplicate_file_report.json`, `docs_freshness.json`) bağlandı.

#### 2. Faz Y1 — Universal Task & Model Contracts
- C++20 sıfır-yığın borrowed view'ları (`TaskInputView`, `TaskOutputView`, `DetectionResultView`).
- Python typed sözleşmeleri ve çoklu görev modeli fabrikası (`ModelRegistry`, `STVTaskRegistry`).

#### 3. Faz Y2 — Benchmark and Dataset Lineage Foundation
- Kriptografik SHA-256 tabanlı veri kümesi kökeni (Lineage DAG) ve `lineage_manifest.json`.
- Grup tabanlı sızıntı denetimi (`GroupSplitter`, `SplitAuditor`) ile veri sızıntı önleme.
- Non-parametrik bootstrap (%95 güven aralıkları) ve donanım parmak izli benchmark koşucusu (`BenchmarkRunner`).

#### 4. Faz Y3 — Task Zoo Expansion
- Semantic, Panoptic, Keypoints/Pose ve Retrieval görev modelleri.
- Standartlaştırılmış şema dönüştürücüleri ve görev çıkarım yönlendiricisi (`TaskDispatcher`).
- Görev metrikleri: mIoU, PQ, SQ, RQ, OKS, PCK, MRR, nDCG.

#### 5. Faz Y4 — Differentiable CV and Annotation-Aware Augmentation
- C++20 `GradientPolicy` (`StraightThrough`, `CustomBackward`, `NativeAutograd`, `NoGradient`).
- Plan 18 Kural 8 autograd koruması ile türevlenemeyen operatörlerin sessizce gradyan yoluna girmesini engelleme.
- Tersinir veri çoğaltma ve koordinat dönüşüm izleyici (`TransformTrace`, `TargetAdapterSuite`).

#### 6. Faz Y5 — Vision-Language & Promptable Perception
- C++20 sıfır-yığın borrowed embedding ve prompt şemaları (`PromptInputView`, `PromptMaskResultView`).
- Deterministik sözlük önbelleği (`VocabularyEmbeddingCache`).
- Açık-vokabüler sınıflandırma ve tespit (`OpenVocabularyClassifier`, `OpenVocabularyDetector`).
- İstemli segmentasyon, K-aday maske üretimi, tıklama düzeltme döngüsü ve stream-izole video maske belleği.

#### 7. Faz Y6 — Self-Supervised Pretraining & Distillation
- C++20 sıfır-yığın KL ıraksaması ve özellik uyumlama çekirdekleri (`DistillationOps`).
- Maskeli görüntü modelleme (`MaskedPatchReconstructor`) ve öğretmen-öğrenci EMA damıtma (`DistillationEngine`).
- Çöküş önleyici merkezleme ve keskinleştirme (`CenterAndSharpen`), omurga özellik protokolü.

#### 8. Faz Y7 — Training Scalability and Precision
- C++20 sıfır-yığın tensör istatistikleri ve sonlu gradyan denetçisi (`FiniteGradientChecker`).
- Deterministik eğitim durum makinesi (`TrainingRunStateMachine`).
- Dinamik gradyan ölçekleyici (`DynamicGradScaler`), 1/N kayıp ölçekli biriktirici (`GradientAccumulator`).
- Çok görevli kayıp dengeleyiciler (`GradNormLossBalancer`, `HomoscedasticLossBalancer`).

#### 9. Faz Y8 — Quantization, Pruning, Compiler and Shape Profiles
- C++20 GraphIR, topolojik deterministik SHA-256 hash'leme, DCE, ConstantFolding ve ConvBNReluFusion pass'leri.
- Dinamik ShapeProfile (min/opt/max) ve fallback politikaları.
- Afin INT8 nicemleme ve STE sahte nicemleme çekirdekleri, MinMax/Histogram KL gözlemcileri.
- PTQ / QAT yaşam döngüsü, nicemleme kalite kapısı (`QuantizationQualityGate`).

#### 10. Faz Y9 — Geometry 3D and Camera Calibration
- Pinhole kamera intrinsics matrisi K, Brown-Conrady radyal/teğetsel distorsiyon.
- SE(3) katı cisim dönüşümleri, kuaterniyon ve Rodrigues cebiri.
- DLT PnP çözücüsü, Huber gürbüz kayıp optimizasyonu, RANSAC aykırı değer filtreleme.
- İki-bakış DLT üçgenleme, cheirality pozitif derinlik doğrulaması, stereo eşitsizlik-derinlik dönüşümü Z = (f*b)/d.
- Epipolar geometri (Esas E ve Temel F matrisleri), düzlemsel homografi kalibratörü.

#### 11. Faz Y10 — Video, Anomaly, OCR and Domain Adaptation
- C++20 sıfır-yığın CTC hüzme arama kod çözücüsü, bellek bankası yama eşleştiricisi.
- MMD/CORAL alan mesafesi çekirdekleri, fotometrik çarpıtma ve zamansal maske IoU tutarlılığı.
- Hiyerarşik döküman yerleşim grafiği (`DocumentGraph`), `VideoTrackSession` durum makinesi.
- `MemoryBankAnomalyDetector` greedy coreset altörnekleme, `DomainShiftDetector` alarm sistemi.
- `MonocularDepthEstimator` ve SILog kaybı, `CanaryEvaluator` SLO izleme ve `RollbackController`.

#### 12. Faz Y11 — Production Observability, Provenance Security, Offline Air-Gapped Rollback, and Parser Robustness
- C++20 sabit zamanlı karşılaştırma (`constant_time_compare`) ve bağımsız HMAC-SHA256 motoru.
- Thread-safe sıfır-yığın dairesel arabellek (`BoundedTelemetrySink<N>`), p50/p95/p99 gecikme metrikleri.
- Ham piksel/tensör ve PII veri gizliliği filtresi (`TelemetryPrivacyGuard`).
- %100 çevrimdışı, hava-boşluklu atomik geri alma yöneticisi (`OfflineRollbackManager`).
- İkili paket mutasyon fuzzer'ı (`ParserFuzzer`) ile sınır taşması ve bozulma koruması.

#### 13. Faz Y12 — Master Production Release and Capability Claims
- 8/8 Master Yayın Kapısı (`release_gate_audit.py`) ile 36 kabiliyetin kanıt doğrulaması.
- Otomatik kanonik dokümantasyon üretimi (`generate_canonical_docs.py`).
- Dış yayın paketi temiz ortam doğrulaması (`verify_clean_release_package.py`).
- C++20 derleme anı sürüm ve ABI başlığı (`core_cpp/include/stv/core/version.hpp`).
- 813 test (%100 Yeşil: 298 C++, 515 Python) ve sıfır marka ihlali garantisi.

---
**Telif & Lisans:** STV-PRAL (c) Denizhan Sahin