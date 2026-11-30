# ADR-0001: Mevcut Modüllerin Yeniden Kullanımı, Otorite Sınırları ve Uzamsal Entegrasyon Kararı

- **Durum:** Kabul Edildi (Accepted)
- **Tarih:** 19 Ekim 2026
- **İlgili Plan:** `STV-RI-MASTER-2026-01` (Bölüm 24 — Faz 0 & Bölüm 40)

## 1. Bağlam (Context)

SpaceTeknopoliVision (STV) kod tabanında C++20 (`core_cpp`), Python çalışma zamanı (`spaceteknopolivision`) ve derin öğrenme katmanı (`stv_net`) altında zengin bir görüntü işleme, 3D geometri, izleme ve robotik altyapısı bulunmaktadır. `Planlama-19` (Uzamsal ve Robotik Zekâ Master Planı) kapsamında SLAM, 3D dünya modeli, kalıcı nesne kimliği belleği (`EntityStore`), topolojik labirent hafızası, semantik sahne grafiği ve uzamsal Vision-RAG yetenekleri eklenecektir.

Faz 0 depo denetiminde tespit edildiği üzere, bazı kavramların hem C++ hem Python'da veya birden fazla alt pakette karşılıkları vardır (ör. 3 farklı yerde temporal tracker, C++ `SE3` vs Python `Pose3D`, C++ `STVStatus` vs `vision::Status`). Mevcut modülleri envanterlemeden yeni sınıflar yazılması; iki farklı koordinat konvansiyonu, çakışan veri tipleri ve bakımı imkânsız paralel alt sistemler doğuracaktır.

## 2. Değerlendirilen Seçenekler (Options Considered)

1. **Seçenek A — Sıfırdan İzole `spatial` Paketi Yazmak (Reddedildi):**
   - `spaceteknopolivision/spatial/` altında yeni görüntü, matris, kamera, 3D poz ve izleyici sınıfları tanımlamak.
   - *Red Gerekçesi:* Mevcut `ImageSpec`, `TensorSpec`, `Pose3D`, `SE3`, `CameraIntrinsics`, `RobotFrames` ve `STVResult` ile uyumsuzluk yaratır; `VisionEngine` ve `stv` CLI ile entegrasyonu koparır.
2. **Seçenek B — Mevcut Modülleri Tek Otorite Kabul Edip Uzamsal Katmanı Bunların Üzerine İnşa Etmek (Kabul Edildi):**
   - Var olan C++20 ve Python kontratlarını/geometri sınıflarını kanonik temel olarak korumak; eksik uzamsal yetenekleri (kalıcı `entity_id`, `MapRevision`, `PoseGraph`, `Occupancy/TSDF`, `TopologicalGraph`, `SceneGraph`, `SpatialRAG`) bu otorite sınıfları kullanan modüller olarak eklemek.

## 3. Karar ve Modül Otorite Tablosu (Decision & Authoritative Modules)

| Alan / Sorumluluk | C++20 Otorite Modülü (`core_cpp`) | Python Otorite Modülü (`spaceteknopolivision`) | Yeniden Kullanım ve Genişletme Kuralı |
|---|---|---|---|
| **Görüntü & Tensor Kontratları** | `stv/vision/contracts/image_spec.hpp`, `tensor_spec.hpp`, `transform_record.hpp` | `spaceteknopolivision/vision/contracts.py` (`ImageSpec`, `TensorSpec`, `TransformRecord`) | Yeni `ImageSpec` veya `TensorSpec` yazılmaz. `FramePacket` doğrudan mevcut `ImageSpec`'i içerir. |
| **Durum & Hata Modeli** | `stv/vision/contracts/status.hpp` (`Status`, `StatusCode`) <-> `stv/core/status.hpp` | `spaceteknopolivision/vision/contracts.py` (`Status`, `StatusCode`) | Uzamsal durum kodları (`POSE_LOST`, `AMBIGUOUS_IDENTITY`, `CALIBRATION_MISSING`, vb.) mevcut `StatusCode` enum'una eklenir. |
| **Koordinat Çerçeveleri (2D & 3D)** | `stv/vision/contracts/coordinate_frame.hpp` (`CoordinateFrameType`, `Transform2D`, `TransformTrace`) | `spaceteknopolivision/vision/coordinate_frames.py` + `spaceteknopolivision/robotics/frames.py` (`RobotFrames`, `StampedPoint3D`) | Kanonik 3D çerçeveler (`W`, `M`, `B`, `C`, `O_i`, `IMU`, `NAV`) ve `CoordinateFrameId` mevcut `CoordinateFrameType` üzerine eklenir; 3D çerçeve ağacı `RobotFrames` ile uyumlu çalışır. |
| **3D Rijit Dönüşüm ($\text{SE}(3)$)** | `stv/geometry3d/se3.hpp` (`SE3`) | `spaceteknopolivision/geometry3d/pose3d.py` (`Pose3D`) | `Transform3D`, içsel matris/rotasyon hesabı için C++'ta `SE3`, Python'da `Pose3D` sınıfını kullanır; üzerine `from_frame`, `to_frame`, `timestamp` ve `revision` ekler. |
| **Kamera Modeli & İzdüşüm** | `stv/geometry3d/camera_intrinsics.hpp` (`PinholeIntrinsics`), `pnp_solver.hpp`, `triangulation.hpp` | `spaceteknopolivision/geometry3d/camera_model.py` (`CameraIntrinsics`), `pnp.py`, `triangulation.py`, `stereo.py` | `CameraModel` sözleşmesi mevcut `CameraIntrinsics` / `PinholeIntrinsics` sınıflarını sarmalar; kalibrasyon ID, distorsiyon modeli ve çözünürlük doğrulaması ekler. |
| **Kısa Dönemli 2D İzleme (`track_id`)** | `stv/tracker/kalman_lapjv_tracker.hpp` (`KalmanLAPJVTracker`, 8D Kalman) | `spaceteknopolivision/video/temporal_tracker.py` (`TemporalTracker`) & `stv_net/tracker/temporal_tracker.py` (`STVTemporalTracker`) | `track_id` üretimi için mevcut 8D Kalman + LAPJV izleyicileri korunur. 8D durum vektörü $(c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h})$ yalnızca 2D görüntü uzayı kinematiğidir; 3D dünya pozu yerine kullanılmaz. |
| **Optik Akış & Özellik Çıkarımı** | `stv/cv/pyramidal_lk_optical_flow.hpp`, `farneback_optical_flow.hpp`, `orb_feature_engine.hpp`, `sift_feature_engine.hpp` | `spaceteknopolivision/cv/motion.py`, `features.py` | Görsel odometri ve dinamik nesne maskelemede mevcut STV-CV özellik ve optik akış operatörleri yeniden kullanılır; `spatial/cv` adında kopya oluşturulmaz. |
| **Sensör Senkronizasyonu & VIO** | - | `spaceteknopolivision/robotics/sync.py` (`SensorSynchronizer`), `odometry.py` (`VisualInertialOdometryInterface`), `safety.py` (`SafetyMonitor`) | Mevcut robotik senkronizasyon, IMU/tekerlek odometri entegrasyonu ve güvenlik monitörü Faz 2, Faz 7 ve Faz 19'da doğrudan temel alınır. |
| **Görsel Geri Getirme (RAG)** | `stv/cv/approx_nn_index.hpp` | `spaceteknopolivision/rag/` (`retriever.py`, `knowledge_base.py`, `grounding.py`, `abstention.py`) | Faz 16 Uzamsal Vision-RAG, mevcut `spaceteknopolivision/rag/` altyapısını `EntityStore` ve `MapStore` yapısal sorgularıyla birleştirir. |
| **Ana Çıktı ve Motor Yüzeyi** | `stv/vision/graph/graph.hpp` (`VisionGraph`) | `spaceteknopolivision/engine/vision_engine.py` (`VisionEngine`, `STVResult`), `spaceteknopolivision/cli.py` (`stv`) | `STVResult` geriye dönük uyumlu opsiyonel uzamsal alanlarla genişletilir; CLI komutları mevcut `spaceteknopolivision/cli.py` ayrıştırıcısına bağlanır. |

## 4. Çift (Duplicate) İmplementasyonların Yönetimi

1. **Tracker Konsolidasyonu:**
   - `stv_net/tracker/temporal_tracker.py` (`VisionEngine.stream` tarafından kullanılan hızlı 2D tracker) ve `spaceteknopolivision/video/temporal_tracker.py` (`TrackingSession` tarafından kullanılan kapsamlı tracker) mevcut test uyumluluğu için korunur.
   - Faz 5 ve Faz 6'da eklenecek uzamsal izleme/kimlik bağdaştırıcısı (`EntityAssociator`), her iki izleyicinin ürettiği `track_id` çıktılarını ortak `ObservationRef` sözleşmesine dönüştürerek tüketir; üçüncü bir 2D Kalman tracker yazılması **yasaktır**.
2. **C++ `float` (`SE3`) vs Python `float64` (`Pose3D`) Sayısal Paritesi:**
   - Geometrik çözücülerde ve uzun yörüngelerde birikimli yuvarlama hatasını önlemek için referans hesaplamalar `float64` (`double`) hassasiyetinde yapılır; C++ `SE3` (`float`) ile Python `Pose3D` (`float64`) arasındaki dönüşüm paritesi `SPAT-T023` birim testleriyle ($10^{-6}$ tolerans altında) sürekli denetlenir.

## 5. Sonuçlar ve Kabul Kapısı (Consequences)

- Her yeni Faz (Faz 1'den Faz 24'e kadar) PR kontrol listesinde hangi mevcut modülü yeniden kullandığını açıkça beyan etmek zorundadır.
- `tools/audit_spatial_phase0.py` betiği bu ADR'de tanımlanan tüm kaynak dosyaların, derleme hedeflerinin ve test zincirlerinin sağlamlığını otomatik olarak doğrular.
