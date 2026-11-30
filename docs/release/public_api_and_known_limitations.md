# SpaceTeknopoliVision (STV) — Public API ve Bilinen Kısıtlamalar
**Sürüm:** 1.0.0-rc1  
**Tarih:** 2026-10-21 19:11:39 UTC  
**Master Plan Referansı:** Bölüm 1.2, Bölüm 1.3, Bölüm 4 Faz 1, Bölüm 8.2 (Bilinçli Olarak İlk Sürüme Sokulmayan Garantiler)

---

## 1. Resmi Public API Yüzeyi

SpaceTeknopoliVision ilk ticari sürümünde (MVP) aşağıdaki API sözleşmeleri kararlı ve geriye dönük uyumluluk garantilidir:

### 1.1 Kanonik Sözleşmeler (`spaceteknopolivision.contracts`)
- `ImageSpec`: Görüntü boyutları (genişlik, yükseklik, kanal), piksel formatı (`RGB`, `BGR`, `GRAY`, `NV12`, `RGBA`), bellek düzeni (`HWC`, `CHW`) ve adım (stride) tanımlayıcısı.
- `TensorSpec`: Tensör veri tipi (`FLOAT32`, `UINT8`, `INT64`), şekil (shape) ve cihaz yerleşimi (`cpu`, `cuda`, `mps`).
- `CoordinateFrame`: 2D/3D koordinat çerçeveleri, pikselden dünya koordinatına afin dönüşüm matrisi ve tersinir (round-trip) projeksiyon.
- `ExecutionContext`: Çalışma zamanı yürütme bağlamı (`execution_id`, `device_id`, `num_threads`, `clock_type`, `deadline_ms`, `cancel_token`).
- `DeviceContext`: Donanım yetenek tanımlayıcısı (`device_id`, `backend`, `device_name`, `vram_total_bytes`, `vram_free_bytes`, `compute_capability`).
- `MemoryBudget`: Bellek bütçesi (`host_ram_budget_mb`, `gpu_ram_budget_mb`, `scratch_arena_size_mb`, `oom_policy`).
- `TaskRequest` & `TaskResult`: Çoklu görev çıkarım talebi ve standart çıktı yapısı.
- `STVResult`: Kutular (`boxes`), güven skorları (`scores`), sınıf etiketleri (`labels`), sınıf isimleri (`names`), maskeler (`masks`), anahtar noktalar (`keypoints`) ve gecikme (`latency_ms`) standart çıktı kapsayıcısı.
- `StatusCode` & `Status`: Hata kodları (`OK`, `INVALID_ARGUMENT`, `MODEL_NOT_FOUND`, `DEVICE_UNAVAILABLE`, `RESOURCE_BUDGET_EXCEEDED`, `CALIBRATION_REQUIRED`, `LOW_CONFIDENCE`, `TIMEOUT`, `IO_ERROR`, vb.) ve otomatik çözüm ipucu (`remediation_action` / `recovery_hint`).

### 1.2 Çıkarım Motoru (`spaceteknopolivision.engine`)
- `VisionEngine`: Tek-cihaz varsayılan inference cephesi (`VisionEngine.predict(image)`).
- `VisionGraph`: Çıkarım düğümlerinin yönlü çevrimsiz grafik (DAG) biçiminde zincirlenmesi.
- `Trainer`: Tek-cihaz yerel model eğitimi, doğrulaması ve checkpoint kaydı.

### 1.3 Klasik Görüntü İşleme (`core_cpp` & `spaceteknopolivision.cv`)
- 42 STV-CV yerel C++20 modülü (filtreleme, morfoloji, renk dönüşümleri, kenar sezme, kontur çıkarma, histogram vb.) ve sıfır-kopyalı Python adaptörleri.

### 1.4 Komut Satırı Arayüzü (`stv`)
- Temel komutlar: `stv infer`, `stv predict`, `stv train`, `stv export`, `stv info`, `stv cv`, `stv security`, `stv inspect`.

---

## 2. Bilinçli Olarak İlk Sürüme Sokulmayan Garantiler (Honest Limitations)

Master Plan Bölüm 8.2 uyarınca, aşağıdaki yetenekler için ticari SLA kapsamında **kesinlikle garanti verilmez**:

### 2.1 Sahte Metrik 3D Garantisi Yoktur
- **Kural:** Kalibre edilmiş donanım sensörü (derinlik kamerası, LiDAR veya bilinen iç/dış parametreli stereo çift) olmadan, monoküler tek RGB kameradan mutlak metrik 3D koordinat garantisi verilmez.
- **Davranış:** Kalibrasyon matrisi (`K`, `dist_coeffs`) verilmediğinde sistem sahte milimetre/metre koordinatı uydurmaz; durumu açıkça `StatusCode.CALIBRATION_REQUIRED` veya `degraded` olarak bildirir.

### 2.2 Evrensel 30 FPS Garantisi Yoktur
- **Kural:** Hedef donanım üzerinde somut kıyaslama ölçümü yapılmadan "her cihazda evrensel 30 FPS çalışır" şeklinde genel bir taahhüt verilmez.
- **Referans Ölçüm:** Geliştirme cihazında (Apple Silicon M-serisi CPU) tek çekirdek baseline çıkarım süresi: **26.971 ms (p50)** (~37.28 FPS). Farklı CPU/GPU hedeflerinde gerçek ölçüm yapılması zorunludur.

### 2.3 LLM / VLM Doğrudan Eyleyici Kontrolü Yasaktır
- **Kural:** Görsel dil modellerinin (VLM / Grounding / Zero-Shot) ürettiği serbest metin veya tahminler, araya kural tabanlı bir güvenlik denetleyicisi (Safety Interlock) ve insan onayı girmeden **asla doğrudan fiziksel robotik eyleyicilere (motor, gripper, gaz pedalı) bağlanamaz**.
- **Davranış:** VLM modülleri yalnızca bilgi çıkarımı (`non-actuating`) ve operatör karar desteği amaçlıdır.

### 2.4 Dağıtık Çoklu GPU ve Heterojen Zamanlayıcı SLA Dışıdır
- **Kural:** Faz 1 MVP kapsamında yalnızca yerel tek-cihaz (`device="cpu"`, `device="cuda:0"`, `device="mps"`) inference ve eğitimi tam desteklenir (`supported: True`).
- **Davranış:** Dağıtık çoklu düğüm (FSDP/DDP) ve karmaşık heterojen cihaz zamanlayıcıları (`CAP-27`, `CAP-32`, `schedule`) deneysel (`EXPERIMENTAL` / `INTERNAL`) etiketlidir.

### 2.5 Deterministik Bellek ve OOM İdaresi
- **Kural:** Süreç bellek sınırını aştığında asla sessizce `Segmentation Fault` vermez.
- **Davranış:** `MemoryBudget.oom_policy` ayarına göre açıkça `StatusCode.RESOURCE_BUDGET_EXCEEDED` döndürür veya kareyi güvenli biçimde atar (`DROP_FRAME`).

---

## 3. Modül Olgunluk ve Destek Seviyeleri (Tiers)

| Seviye (Tier) | Tanım | SLA Kapsamı | Modüller |
| :--- | :--- | :--- | :--- |
| **Tier 1: COMMERCIAL_MVP** | Üretimde tam test edilmiş, sözleşmeleri kilitli, geriye dönük uyumlu | ✅ Tam Destek | `VisionEngine`, 42 STV-CV Modülü, `contracts`, `STVResult`, Tek-Cihaz `predict/infer`, `export`, `security`, `inspect`, `data` |
| **Tier 2: EXPERIMENTAL** | Kaynak kodu ve testleri mevcut ancak hedef platformda kalibre edilmemiş veya dış sensör gerektiren | ⚠️ Deneysel (SLA Dışı) | Monoküler Metrik Derinlik (`CAP-13`), PnP 6-DoF (`CAP-34`), VLM Grounding (`CAP-19`), Promptable Seg (`CAP-20`), Heterojen Zamanlayıcı (`CAP-32`) |
| **Tier 3: INTERNAL** | Çekirdek model araştırması ve şirket içi eğitim hattı amaçlı | ❌ Dahili Kullanım | Öz-denetimli maskelenmiş ön-eğitim (`CAP-25`), Alan adaptasyonu (`CAP-24`) |

---

## 4. İyileştirme ve Hata Giderme Rehberi (Remediation Actions)

Tüm hata durumlarında STV `Status` nesneleri `recovery_hint` alanı içerir:

| Durum Kodu | Neden | İyileştirme İpucu (`remediation_action`) |
| :--- | :--- | :--- |
| `MODEL_NOT_FOUND` | Belirtilen dosya yolunda model ağırlığı yok | Check model path and ensure weights are downloaded or exported. |
| `DEVICE_UNAVAILABLE` | İstenen GPU/Hızlandırıcı bulunamadı | Verify hardware drivers or fallback to device='cpu'. |
| `RESOURCE_BUDGET_EXCEEDED` | RAM/VRAM bellek bütçesi aşıldı | Reduce batch size, input resolution, or tune MemoryBudget limits. |
| `CALIBRATION_REQUIRED` | Metrik 3D koordinat için intrinsics eksik | Provide camera intrinsic matrix K and distortion coefficients before running 3D operations. |
| `LOW_CONFIDENCE` | Model tespit skoru eşiğin altında kaldı | Adjust confidence threshold or verify scene illumination. |
| `TIMEOUT` | Çıkarım işlemi bütçelenen deadline'ı aştı | Increase deadline_ms in ExecutionContext or use smaller model scale. |
| `IO_ERROR` | Görüntü dosyası okunamadı veya bozuk | Verify file path, format, and read permissions. |
