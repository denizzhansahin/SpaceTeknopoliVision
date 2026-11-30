# STVNet v3 — Mimari, Kalibre Kayıp, Veri Hijyeni & Benchmark-3 Kılavuzu

**STVNet v3** (`nano_v3`, `small_v3`, `medium_v3`), Benchmark-2'de tespit edilen 4 temel darboğazı (**`conf=0.25–0.55` güven sıkışması**, **arka plan sahte tespitleri**, **sürekli video akışında `27.4 ms` altı P50 gecikme hedefi** ve **ONNX/Edge bellek bant genişliği maliyeti**) mimari ve eğitim düzeyinde çözmek için geliştirilmiştir.

> **Geriye Dönük Uyumluluk:** Mevcut `nano` / `small` (v1/v2 Deformable Transformer) modelleri ve eski `.stvm` dosyaları %100 desteklenmeye devam eder.

---

## 1. Mimari Çekirdek (`RepConv` + P5 Budamalı Neck + NMS-Free `DualAssignHead`)

| Bileşen | Dosya | Görev & Kazanç |
| :--- | :--- | :--- |
| **`RepConv` & `CSPRepStage`** | [`stv_net/modules/repconv.py`](stv_net/modules/repconv.py) | Eğitimde `3×3 + 1×1 + Identity BN` çoklu dal; `fuse()` sonrası çıkarım/ONNX'te tek düz `3×3 Conv(bias=True)`. Apple M4 MPS ve Raspberry Pi 5 ARM64 üzerinde bellek erişim maliyetini (MAC) dramatik biçimde düşürür. |
| **P5-Budamalı `STVBiFPNLite`** | [`stv_net/modules/repconv.py`](stv_net/modules/repconv.py) | Tarımsal küçük nesneler (`Buds`, `Flowers`, yoğun çalı meyveleri) için büyük nesne ağırlıklı P5 kanallarını %35–40 budar; `P2 → P3` yüksek çözünürlüklü kenar aktarımı ile küçük nesne yakalamayı korur. |
| **NMS-Free `DualAssignHead`** | [`stv_net/modules/dual_assign_head.py`](stv_net/modules/dual_assign_head.py) | Eğitimde `o2m` (One-to-Many) + `o2o` (One-to-One) paralel başlıklar çalışır. Çıkarım ve ONNX export anında `o2m` tamamen budanır; yalnızca `o2o` çalışarak **sıfır NMS** ve **sıfır çift kutu** üretir. |
| **`STVNetV3` & `build_stvnet`** | [`stv_net/model_v3.py`](stv_net/model_v3.py) | `nano_v3` (`1.52M` train / **`1.13M` deploy**, `2.18 MB` `.stvm`), `small_v3` (`4.90M` train / **`3.92M` deploy**, `7.50 MB` `.stvm`), `medium_v3` (`8.13M` train / **`6.75M` deploy**, `12.91 MB` `.stvm`) varyantlarını tek fabrikada birleştirir. |

---

## 2. `conf=0.25` Bağımlılığını Bitiren Kalibre Kayıp (`VFL + TAL + CIoU + DFL`)

[`stv_net/training/v3_loss.py`](stv_net/training/v3_loss.py) içinde tanımlı `STVNetV3Loss`:

1. **Task-Aligned Assigner (`t = s^0.5 · IoU^6.0`):**
   * `o2m` dalı: Her Ground-Truth nesne için en iyi **top-10** adayı pozitif seçer (güçlü backbone gradyanı).
   * `o2o` dalı: Her Ground-Truth nesne için kesinlikle **top-1 tekil** adayı pozitif seçer; aynı meyve üzerindeki tüm 2. ve 3. adaylar doğrudan `target_score = 0` negatif ceza alır.
2. **Kalibre Varifocal Loss (`VFL`, `α=0.75, γ=2.0`):**
   * Pozitif sınıflandırma hedefi sabit `1.0` değil, kutunun gerçek `IoU` kalitesidir ($q = \text{IoU}$). İyi oturan meyveler `0.75–0.90`, arka plan yaprak/toprak `< 0.10` skor üretir; `conf=0.50` güvenle çalışır.
3. **Kutu Regresyonu (`CIoU + DFL reg_max=16`):**
   * Başlık ağırlıkları: `λ_box = 7.5`, `λ_cls = 1.0`, `λ_dfl = 1.5`; toplam kayıp $\mathcal{L} = \mathcal{L}_{\text{o2m}} + \mathcal{L}_{\text{o2o}}$.

---

## 3. Sunucu Üzerinde Veri Seti Hijyeni (`Raspberry-2-v3-clean` Oluşturma)

> **Önemli (MacBook'tan Veri Seti Aktarmaya Gerek Yok!):** Eğitim güçlü GPU sunucusunda (Windows/Linux RTX A5000) yapılacağı için büyük görsel klasörünü MacBook'tan kopyalamanız **gerekmez**. Sunucuya yalnızca güncel `SpaceTeknopoliVision` kodunu ve küçük meyvesiz negatif videoyu (`17221236_1080_2336_30fps.mp4`) atıp, sunucudaki mevcut `Raspberry-2-1` veri seti üzerinde aşağıdaki komutu çalıştırmanız yeterlidir.

* Orijinal veri seti **salt-okunur** kalır (`hard-link` kopyalama sayesinde saniyeler içinde ve sıfır ek disk tüketimiyle oluşur).
* open-dataset hub `data.yaml` içindeki `../train/images` yolları otomatik olarak `train/images` biçimine normalize edilir (Windows & Linux uyumlu).
* `--audit-model` verildiğinde `audit_report/audit_missing_labels.csv` ve `audit_gallery/` altında olası unutulmuş etiketler de çıkarılır (`--audit-samples 0` ile denetim atlanıp sadece hard-negative veri seti 3 saniyede üretilebilir).

### Windows PowerShell (RTX A5000 Sunucu)
```powershell
python spaceteknopolivision\scripts\prepare_v3_dataset.py `
  --src Raspberry-2-1 `
  --dst Raspberry-2-v3-clean `
  --neg-video 17221236_1080_2336_30fps.mp4 `
  --neg-count 300 `
  --audit-model benchmark\evidence\stvnet_small\best_model.stvm `
  --audit-samples 200
```

### Linux / Ubuntu GPU Sunucu
```bash
python3 SpaceTeknopoliVision/scripts/prepare_v3_dataset.py \
  --src ./Raspberry-2-1 \
  --dst ./Raspberry-2-v3-clean \
  --neg-video ./17221236_1080_2336_30fps.mp4 \
  --neg-count 300 \
  --audit-samples 0
```

---

## 4. 300-Epoch Sıfırdan Eğitim Reçetesi (Windows RTX A5000 / CUDA)

* **Otomatik v3 Özellikleri:** `arch_version == "v3"` algılandığında `STVNetV3Loss`, yüksek kararlılık için `EMA (decay=0.9999)`, CUDA `AMP + TF32 + cuDNN benchmark`, otomatik `Buds`/`Flowers` sınıf ağırlıkları ve **son %20 epoch `close_mosaic`** (hem Mosaic hem Copy-Paste kapanır) otomatik etkinleşir.

### STVNet-Nano v3 (1024×1024, 300 Epoch)
```powershell
stv train --model nano_v3 --data Raspberry-2-v3-clean/data.yaml --imgsz 1024 --epochs 300 --batch 8 --lr 0.001 --output runs/stv_nano_v3
```

### STVNet-Small v3 (1024×1024, 300 Epoch)
```powershell
stv train --model small_v3 --data Raspberry-2-v3-clean/data.yaml --imgsz 1024 --epochs 300 --batch 4 --lr 0.0008 --output runs/stv_small_v3
```

---

## 5. Statik ONNX (Opset 17) & INT8 Edge Dışa Aktarımı (M4 / Raspberry Pi 5)

```bash
# Statik 1024x1024 FP32 ONNX + otomatik INT8 kuantize ONNX üretimi:
stv export --model runs/stv_nano_v3/best_model.pt --format onnx --imgsz 1024 --static --int8 --output runs/stv_nano_v3/stvnet_nano_v3_1024.onnx

# Native .stvm binary paketi:
stv export --model runs/stv_nano_v3/best_model.pt --format stvm --quantize fp16 --output runs/stv_nano_v3/best_model.stvm
```

---

## 6. Çıkarım Modları (Varsayılan Gerçek Zamanlı Mod, `1280px` Hi-Res ve `2×2` Tiled Sayım Modu)

### Hangi Modlar Varsayılan Olarak Aktif?
| Mod | Varsayılan Durum | Hız (RTX A5000) | Ne Zaman Kullanılır? |
| :--- | :---: | :---: | :--- |
| **Mod 1 — Kalibre DIoU-NMS & Salkım Koruma** (`conf=0.22, iou=0.55, cross_iou=0.70` + CUDA `FP16`/`BF16` otomatik seçimi) | **AÇIK (Varsayılan)** | **~50–72 FPS** (`14–20 ms`) | Standart kamera, video akışı, robot kolu ve genel çıkarım. Hiçbir ek bayrak gerekmez. |
| **Mod 1C — Yüksek Çözünürlüklü Tek Geçiş (`imgsz=1280`)** | Opsiyonel (`--imgsz 1280`) | **~48–61 FPS** (`16–20 ms`) | Tiling olmadan tek geçişte hem orta/küçük meyve yakalamayı (`+22%` TP) hem en yüksek tek-geçiş F1 skorunu (`0.490`) almak için. |
| **Mod 2 — Batched `Global + 2×2` Karolu Uzaktan Sayım (`tile_2x2=True` / `--tile-2x2`)** | **KAPALI (Opsiyonel)** | **~37.7 FPS** (`26.5 ms`) | Geniş açılı tarla/drone fotoğraflarında `<32×32 px` uzak nesneleri saymak için (`[5, 3, 1024, 1024]` tek GPU batch'i ile çalışır, **`F1 = 0.505–0.511`**). Normal yakın çekimde gereksiz GPU yükü bindirmemesi için varsayılan kapalıdır. |
| **Ham NMS-Free Mod (`iou_thresh=0.0`)** | Opsiyonel (`iou=0.0`) | **~73+ FPS** | Yalnızca ham `o2o` başlık çıktısını incelemek istendiğinde. |

### A. Terminal CLI ile Çalıştırma (`stv predict`)
```bash
# 1) Standart Gerçek Zamanlı Mod (Varsayılan — ek bayrak gerekmez):
stv predict --model runs/stv_small_v3/best_model.stvm --source test.jpg --output runs/predict/standart.png

# 2) 1280px Yüksek Çözünürlüklü Tek Geçiş Modu (~60 FPS, yüksek F1):
stv predict --model runs/stv_small_v3/best_model.stvm --source test.jpg --imgsz 1280 --output runs/predict/hires_1280.png

# 3) Uzaktan Rekolte / Küçük Nesne Sayım Modu (Batched Global + 2x2 Tile, ~37.7 FPS, F1 > 0.50):
stv predict --model runs/stv_small_v3/best_model.stvm --source tarla_genis_aci.jpg --tile-2x2 --conf 0.30 --output runs/predict/tiled.png
```

### B. Python SDK ile Çalıştırma (`VisionEngine` ve `STVMPredictor`)
```python
from spaceteknopolivision import VisionEngine
from stv_net.engine.predictor import STVMPredictor

# --- Yöntem 1: Yüksek Seviyeli VisionEngine ---
engine = VisionEngine("runs/stv_small_v3/best_model.stvm", conf=0.22, iou=0.55)

# Standart mod (Varsayılan aktif)
res_std = engine.predict("test.jpg", imgsz=1024)

# 1280px tek geçiş modu
res_1280 = engine.predict("test.jpg", imgsz=1280)

# 2x2 Karolu uzaktan sayım modu (Opsiyonel)
res_tiled = engine.predict("tarla_genis_aci.jpg", tile_2x2=True, conf=0.30)
res_tiled.save("tarla_sonuc.png")

# --- Yöntem 2: Doğrudan Düşük Seviyeli STVMPredictor ---
pred = STVMPredictor("runs/stv_small_v3/best_model.stvm")  # conf=0.22, iou=0.55, cross_iou=0.70 varsayılan aktif!
out_fast = pred.predict(img_rgb_1024, orig_size=(H, W))
out_tile = pred.predict_tiled(img_rgb_orig, imgsz=1024, conf_thresh=0.30)  # [5, 3, 1024, 1024] tek GPU batch!
```

---

## 7. Benchmark-3 Doğrulama Standardı (6 Zorunlu Metrik)

Yeni eğitim tamamlandığında [`scripts/verify_stvnet_v3_and_gt.py`](scripts/verify_stvnet_v3_and_gt.py) ve [`stv_net/training/metrics.py`](stv_net/training/metrics.py) üzerinden şu 6 metrik raporlanır:
1. **`mAP@50` & `mAP@50:95`** (etiketli GT test seti — `STVNet-Small v3`: `mAP@50 = 0.6508`, `F1 = 0.4881–0.5106`)
2. **`F1-Score @ conf=0.50`** (`conf=0.25` maskelemesine gerek kalmadığının kanıtı)
3. **`ECE` (Expected Calibration Error, 10-bin)** — hedef `< 0.05`
4. **Sürekli Video P50 / P95 (ms)** — Apple M4 MPS (`Nano v3 < 22 ms`, `Small v3 < 45 ms`) & RTX A5000 CUDA (`15.6 ms` P50)
5. **Ham (Raw) Flicker vs. Stabilized Flicker** (`0.078` yakın çekim video flicker)
6. **ONNX FP32 / INT8 Boyut (MB) ve CPU FPS** (Raspberry Pi 5 / Edge uygunluğu)

---

## 8. Birleştirilmiş `STVNet v3` (v3.1 MVP) Mimarisi ve Kurulum Profilleri

### A. Kurulum Paketleri (`pyproject.toml` & `requirements*.txt`)
```bash
# Tam Sunucu / GPU Eğitim + ONNX Dışa Aktarım Kurulumu:
pip install -e ".[onnx,edge,dev]"
# veya:
pip install -r requirements.txt

# Hafif Edge / Raspberry Pi 5 Çalışma Zamanı Kurulumu:
pip install -r requirements-edge.txt
```

### B. Tüm `v3` Ailesi (`nano_v3`, `small_v3`, `medium_v3`) Birleşik Özellikleri
- **Kayıpsız `SPDConvP2ToP3` Küçük Nesne Aktarımı:** `H/4` P2 kenar bilgisini `2×2` Space-to-Depth ile kayıpsız olarak P3'e taşır (`<32×32 px` küçük meyve duyarlılığı).
- **CPU/Edge Dostu `DWRepBlock` Neck & Cls Head:** BiFPN ve sınıflandırma kulelerinde derinlik-ayrılabilir RepConv ile ~%40 daha düşük CPU gecikmesi ve daha küçük `.stvm`/`.onnx` boyutu.
- **Hibrit `IoU + NWD` (`Normalized Wasserstein Distance`) Küçük Nesne Eşleştirme + Yumuşak `o2o` Gradyan Akışı (`o2o_grad_scale=0.25`):** Küçük nesnelerde başlangıç `IoU=0` olduğunda bile pozitif hizalama gradyanı sağlar ve `o2o` çıkarım başlığının Neck özelliklerini doğrudan keskinleştirmesine izin verir.
- **%100 Geriye Dönük Uyumluluk:** `STVMPredictor`, yüklenen `.stvm` veya `.pt` dosyasındaki katman parmak izini otomatik okuyarak önceki `Small v3` ağırlıklarını (`runs/stv_small_v3/best_model.stvm`) sıfır kırılmayla çalıştırmaya devam eder.

---

## 9. `distill_teacher` — Sıfır Çıkarım Maliyetli Bilgi Damıtma (Knowledge Distillation) Rehberi

`STVNet v3` eğitim motoru (`STVNetV3DistillLoss`), büyük ve yüksek kapasiteli bir **Öğretmen (Teacher)** modelin öğrendiği uzamsal dikkat haritalarını ve kutu olasılık dağılımlarını daha kompakt bir **Öğrenci (Student)** modele aktarmak için yerleşik `distill_teacher` (`--distill-teacher`) desteğine sahiptir.

### A. Mimari Olarak Nasıl Çalışır? (`STVNetV3DistillLoss`)
1. **Kanal Bazlı Özellik Damıtma (`Channel-Wise Feature Distillation — CWD`, $\tau = 4.0$):**
   - Öğretmen ve öğrencinin `P3`, `P4`, `P5` Neck özellik haritaları kanal başına uzamsal olasılık dağılımına ($\text{Softmax}(F / \tau)$) dönüştürülür ve KL-Divergence ile hizalanır ($\lambda_{\text{cwd}} = 1.5$).
   - Kanal boyutlarını eşitleyen `1×1` projeksiyon katmanları **yalnızca kayıp fonksiyonu (`STVNetV3DistillLoss`) içinde yaşar**; öğrenci modelin kendisine eklenmez. Bu sayede eğitim bittiğinde `.stvm` ve `.onnx` dosyalarına **sıfır ekstra parametre ve sıfır çıkarım gecikmesi** yansır!
2. **Ön-Plan Kalite-Ağırlıklı Logit ve `DFL` Kutu Dağılımı Damıtma ($T = 2.0$):**
   - Öğretmenin yüksek güven ürettiği aktif çapalar üzerinde hem sınıflandırma logitleri ($\lambda_{\text{kd\_cls}} = 1.0$) hem de `reg_max=16` kenar olasılık dağılımları ($\lambda_{\text{kd\_dfl}} = 0.5$) hem `o2m` hem `o2o` dallarına aktarılır.
3. **Bellek Dostu Dondurulmuş Öğretmen:**
   - Öğretmen model otomatik olarak `eval()` moduna kilitlenir, gradyanları kapatılır ve GPU'da `FP16` (`torch.no_grad()`) ile çalıştırılır (~`0.8–1.2 GB` ek VRAM). **Not:** Öğretmen olarak `.stvm` yerine **`.pt`** (`best_model.pt`) verilmesi önerilir; çünkü `.pt` dosyasında eğitim-içi `o2m` dalı da korunduğu için çift-dallı (`o2m + o2o`) tam damıtma devreye girer.

### B. Önerilen MVP Eğitim Zinciri
1. **Adım 1 (Öğretmen Eğitimi — Sıfırdan):** Önce `small_v3` (veya `medium_v3`) modelini sıfırdan eğitin (`runs/stv_small_v3_mvp/best_model.pt`).
2. **Adım 2 (Öğrenci Eğitimi — Damıtmalı):** Eğitilen `best_model.pt` yolunu `distill_teacher` olarak verip `nano_v3` (veya `medium_v3 -> small_v3`) modelini eğitin.

### C. Python SDK ve Terminal CLI Kullanımı
```python
from spaceteknopolivision import Trainer

# Örnek: Sıfırdan eğitilmiş Small v3 MVP öğretmenden -> Nano v3 Edge MVP öğrenciye bilgi damıtma
trainer = Trainer(
    data="Raspberry-2-v3-clean/data.yaml",
    model="nano_v3",
    distill_teacher="runs/stv_small_v3_mvp/best_model.pt",
    epochs=300,
    imgsz=1024,
    batch=16,
    micro_batch=16,
    lr0=1e-3,
    output_dir="runs/stv_nano_v3_mvp",
)
trainer.train()
```
```bash
# Terminal CLI üzerinden Knowledge Distillation eğitimi:
stv train \
    --data Raspberry-2-v3-clean/data.yaml \
    --model nano_v3 \
    --distill-teacher runs/stv_small_v3_mvp/best_model.pt \
    --epochs 300 --imgsz 1024 --batch 16 \
    --output runs/stv_nano_v3_mvp
```


