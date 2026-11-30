# SpaceTeknopoliVision (STV) - Kapsamlı Kullanım ve Entegrasyon Kılavuzu

SpaceTeknopoliVision (STV), uzay sistemleri (CubeSat, mikro uydular), İHA/SİHA aviyonikleri, mobil ve uç cihazlar için sıfırdan C++20 ve PyTorch ile geliştirilmiş, harici hantal kütüphanelere bağımlılığı olmayan, ultra yüksek performanslı gerçek zamanlı nesne tespiti ve örnek segmentasyonu (instance segmentation) çerçevesidir.

---

## İçindekiler
1. [Sistem Mimarisi ve Temel Yetenekler](#1-sistem-mimarisi-ve-temel-yetenekler)
2. [Sistem Gereksinimleri ve Kütüphane Derleme](#2-sistem-gereksinimleri-ve-kütüphane-derleme)
3. [Veri Seti Hazırlama ve data.yaml Yapılandırması](#3-veri-seti-hazırlama-ve-datayaml-yapılandırması)
4. [Model Eğitimi ve İnce Ayar (Training & Fine-Tuning)](#4-model-eğitimi-ve-i̇nce-ayar-training--fine-tuning)
5. [Model Dışa Aktarma ve Güvenlik (STVM Export & AES-256-GCM)](#5-model-dışa-aktarma-ve-güvenlik-stvm-export--aes-256-gcm)
6. [Çıkarım Kılavuzu: Fotoğraf, Video ve Canlı Kamera](#6-çıkarım-kılavuzu-fotoğraf-video-ve-canlı-kamera)
7. [Terminal CLI ve Python API Başvuru Rehberi](#7-terminal-cli-ve-python-api-başvuru-rehberi)
8. [Bellek (RAM) Yönetimi, Sanal Cihaz Sınırı ve Otomatik Süreç Yenileme](#8-bellek-ram-yönetimi-sanal-cihaz-sınırı-ve-otomatik-süreç-yenileme)
9. [C++20 Gerçek Zamanlı Akış Motoru Kullanımı](#9-c20-gerçek-zamanlı-akış-motoru-kullanımı)
10. [Plan 18: Araştırma Rayı ve Gelişmiş CV Kullanımı](#10-plan-18-araştırma-rayı-ve-gelişmiş-cv-kullanımı)
11. [Plan 19: Uzamsal Oturum Kaydı, Deterministik Replay ve Denetim](#11-plan-19-uzamsal-oturum-kaydı-deterministik-replay-ve-denetim)
12. [Mekânsal Algı, Çok Kameralı Takip ve Kalıcı Varlık İşlemleri](#12-mekânsal-algı-çok-kameralı-takip-ve-kalıcı-varlık-i̇şlemleri)
13. [Görsel Odometri (VO), Poz Çizgesi SLAM ve 3D Dünya Görselleştiricisi](#13-görsel-odometri-vo-poz-çizgesi-slam-ve-3d-dünya-görselleştiricisi)
14. [Mekânsal Vektör Belleği, Vision-RAG ve Aktif Öğrenme](#14-mekânsal-vektör-belleği-vision-rag-ve-aktif-öğrenme)
15. [Fizik-Farkındalıklı Sahne Muhakemesi ve Robotik Emniyet Köprüsü](#15-fizik-farkındalıklı-sahne-muhakemesi-ve-robotik-emniyet-köprüsü)
16. [Heterojen Çizelgeleme, Güvenilirlik/Gizlilik ve Operatör Konsolu](#16-heterojen-çizelgeleme-güvenilirlikgizlilik-ve-operatör-konsolu)
17. [Mekânsal Yayın Kapıları ve Kademeli Yayılım Denetimi](#17-mekânsal-yayın-kapıları-ve-kademeli-yayılım-denetimi)

> [!IMPORTANT]
> **Other Veri Seti Geçişi ve Parametre Detayları:**
> Mevcut other formatlı veri setinizi sıfır dönüştürme ile nasıl doğrudan kullanabileceğinizi ve CLI/Python parametrelerinin her birinin ayrıntılı karşılıklarını görmek için ayrıca **[OTHER_VE_PARAMETRE_REHBERI.MD](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/OTHER_VE_PARAMETRE_REHBERI.MD)** belgesini inceleyiniz.

---

## 1. Sistem Mimarisi ve Temel Yetenekler

SpaceTeknopoliVision mimarisi 7 temel katmandan oluşur:

* **Çekirdek Bellek & ISP (C++20 Core & STV-Imaging):**
  * `64-Byte` önbellek satırı hizalaması ve `4K Aliasing` önleyici bellek tahsisatı.
  * $O(1)$ Arena bellek havuzu ve PyTorch ile sıfır kopyalı bellek paylaşımı sağlayan **DLPack Köprüsü**.
  * Donanım hızlandırmalı Fused ISP (Bilinear ölçekleme, Letterbox dolgusu, $\mu/\sigma$ normalizasyonu tek çevrimde).
  * Marching Squares ve Ramer-Douglas-Peucker (RDP) poligon vektörizasyonu ve Scanline rasterizasyonu.
* **Tescilli Bilgisayarlı Görü Motoru (STV-CV — Zero-Dependency Vision Engine):**
  * `core_cpp/include/stv/cv/` (C++20) ve `spaceteknopolivision.cv` (Python) modülleriyle sıfır harici görüntü işleme kütüphanesi bağımlılığı.
  * $\mathcal{O}(1)$ İntegral Tensörleri (`IntegralTensor`), Kenar Koruyucu Kılavuzlu ve Bilateral Filtreler (`GuidedBilateralFilter`).
  * Otsu, Kapur ve $\mathcal{O}(1)$ Sauvola dinamik eşikleme (`AdaptiveThreshold`), Van Herk / Gil-Werman $\mathcal{O}(1)$ Kafes Morfolojisi (`MorphologyVanHerk`).
  * Kırpılmış bilineer enterpolasyonlu CLAHE radyometri motoru (`CLAHERadiometry`), CIELab ve CIEDE2000 renk uzayları (`PerceptualColorLab`).
  * Scharr ayrılabilir gradyanları, trigonometrisiz sektör kuantizasyonu ve yığın tabanlı Canny histerezis kenar çıkarıcı (`CannyScharrEdge`).
  * $2 \times 2$ blok tabanlı Union-Find bağlantılı bileşen etiketleme (BBDT), tam atalet kovaryansı ve 7 Hu değişmez momenti (`ConnectedComponentsBBDT`).
  * Felzenszwalb-Huttenlocher $\mathcal{O}(N)$ kesin 2D Öklid Mesafe Dönüşümü (EDT) ve tohum noktası çıkarıcı (`DistanceTransformEDT`).
  * Kutupsal Hesse $\mathcal{O}(1)$ gradyan-yönlü Radon-Hough doğru tespiti, PCA segment uyumu ve gradyan normali çember dedektörü (`HoughRadonPrimitives`).
  * Bağımsız PNG, PPM, PGM ve Windows uncompressed BMP I/O (`stv_cv.imread`, `stv_cv.imwrite`), vektörize kutu/kontur/maske çizimi, BBDT & EDT destekli maske arıtma (`STVResult.refine_masks`) ve dahili 5x7 bitmap fontlu metin yazma motoru (`stv_cv.put_text`).
* **Hibrit Omurga (STV-Net Backbone):**
  * **Anisotropic Multi-Branch Stem:** Çok dallı asimetrik evrişimler ile eğitim, çıkarımda tek bir $3 \times 3$ evrişime indirgenir (Structural Reparameterization).
  * **GRDS (Ghost Residual Depthwise Separable Blocks):** Düşük FLOP ile zengin uzaysal özellik çıkarma.
  * **BiFPN Neck:** Farklı ölçeklerdeki öznitelik haritalarını ağırlıklı artık bağlantılarla kaynaştırma.
* **Dinamik Dikkat & Çift Modlu Başlık (Attention & Dual Head):**
  * **2D RoPE (Rotary Position Embedding):** İzometriyi ve rotasyonel invaryansı koruyan açısal uzaysal kodlama.
  * **Linear Attention:** $\mathcal{O}(N)$ lineer karmaşıklıklı global dikkat mekanizması.
  * **Deformable Attention Decoder:** Nesne sınırlarına göre şekil alan deforme edilebilir dikkat çekirdeği.
  * **Hungarian Matcher:** $O(Q \cdot K)$ maliyet matrisi ile tekil eşleşme garantisi.
* **Gelişmiş Kayıp Fonksiyonları:**
  * **Varifocal Loss (VFL):** Yumuşak IoU hedefli kalite duyarlı sınıflandırma kaybı.
  * **Scylla-IoU (SIoU):** Açısal yönelim maliyetini içeren kutu regresyon kaybı.
  * **PointRend & Laplace-Beltrami:** Sınır pürüzlülüğünü önleyen alt-piksel segmentasyon kaybı.
* **Donanım Soyutlama Katmanı (HAL):**
  * **CPU SIMD:** ARM NEON ve x86 AVX-512 vektörleşmesi.
  * **Vulkan Mobile Backends:** Qualcomm Adreno GPU'lar için L1 Doku Önbelleği (`RGBA16F`), ARM Mali GPU'lar için 16-kanallı Alt Grup (Subgroup) optimizasyonu.
  * **OpenGL ES 3.2:** Gömülü Linux ve Android için Headless EGL Compute Shader desteği.
* **STVM Formatı ve AES-256-GCM Şifreleme:**
  * Model ağırlıklarının uç cihazda çalınmasını veya tersine mühendislikle deşifre edilmesini engelleyen gömülü AES-256-GCM şifrelemesi ve kurcalama kontrolü (Tamper detection).
* **STV-StreamEngine:**
  * Beklemesiz, kilitsiz (lock-free) 3 tamponlu halka kuyruğu (`LockFreeTripleBuffer`).
  * `std::jthread` tabanlı çok kaynaklı video yakalama (RTSP, USB/CSI Webcam, Video Dosyası).
  * $\alpha=0.4$ yarı saydam poligon maske harmanlama ve yüksek hızlı kutu çizim motoru (`OverlayRenderer`).
* **STV-CV Ekosistem Entegrasyonu ve İleri Mimari (Bölüm 17.4 - Faz X0..X9):**
  * **Universal Contracts:** `ImageSpec`, `TensorSpec`, `CoordinateFrame` ile sıfır kopyalı tip güvenliği.
  * **VisionGraph:** DAG topolojik sıralama, statik bellek ömrü planlaması ve operatör tanımlayıcıları (`OpRegistry`).
  * **Train-Data Bridge:** Sentetik gürültü/flare simülasyonu, veri seti zekası ve anomali filtreleme.
  * **Deterministik Eşlik:** C++ ve Python arasında $L_\infty \le 1.0 \times 10^{-5}$ sayısal eşlik kapısı.
  * **Güvenilirlik ve Kalibrasyon:** ECE (Expected Calibration Error) equal-mass binning, Dirichlet kanıtsal belirsizlik ve OOD dedektörü.
  * **Heterojen Çizelgeleyici:** $J(o, b)$ donanım maliyet modeli, statik ScratchArena ve geri basınç (Backpressure) kontrolü.
  * **Üretim Sertleştirmesi:** SPDX 2.3 SBOM, sıfır marka ihlali ve 7/7 Master Release Gate onayı.

---

## 2. Sistem Gereksinimleri ve Kütüphane Derleme

### Gereksinimler
* **İşletim Sistemi:** macOS (Apple Silicon / Intel), Linux (Ubuntu, Debian, Fedora, Arch) veya Android NDK.
* **C++ Derleyici:** Modern C++20 standardını tam destekleyen `clang++` (>= 14) veya `g++` (>= 12).
* **Derleme Aracı:** `make` veya `cmake` (>= 3.20).
* **Python Ortamı:** Python 3.10+ (Anaconda veya sanal ortam önerilir).
* **Python Paketleri:** `torch>=2.0.0`, `numpy>=1.20.0`, `pyyaml>=6.0`, `cryptography>=41.0.0`. *(Herhangi bir harici görüntü işleme kütüphanesine gereksinim yoktur; projemiz sıfır bağımlılıklıdır).*

### C++20 Çekirdek Kütüphanesini Derleme
Proje kök dizininde bulunan optimize edilmiş Makefile ile çekirdek kütüphaneyi ve birim testlerini derleyin:

```bash
# 1. Temizle ve tüm kütüphaneyi derle
make clean
make all

# 2. 228 adet C++20 doğrulama testini çalıştır
make test
```

Derleme sonucunda şu çıktılar üretilir:
* `build/libstv_core.a`: Statik C++20 çekirdek kütüphanesi (C/C++ projelerinize doğrudan bağlayabilirsiniz).
* `build/stv_unit_tests`: 228 testi çalıştıran bağımsız test ikili dosyası (~450 ms).

### Python Paketini Kurma
Python arayüzü ve `stv` CLI komut satırı aracını kullanmak için ortamınızı etkinleştirip paketi geliştirme modunda kurun:

```bash
# Anaconda ortamını etkinleştirin
conda activate

# Paket kök dizininde geliştirici modunda kurulum
pip install -e .
```

Kurulumun başarılı olduğunu doğrulamak için:
```bash
stv --help
```

### Kod Değişikliklerinde Kütüphaneleri Yeniden Kurma / Güncelleme (Rebuild Guide)
Projede geliştirme veya modifikasyon yapıldığında bileşenlerin güncellenmesi:
* **Python Kod Değişiklikleri (`spaceteknopolivision/`, `stv_net/`):** Paket `pip install -e .` (editable) kurulduğu için Python kodlarında yapılan değişiklikler anında aktifleşir, tekrar kurmaya gerek yoktur. Ancak CLI komut yapılandırması (`pyproject.toml`) değiştirildiğinde:
  ```bash
  pip install -e . --no-deps --force-reinstall
  ```
* **C++20 Çekirdek Değişiklikleri (`core_cpp/`):** C++ kaynak veya başlık dosyalarında değişiklik yapıldığında statik kütüphanenin ve testlerin yeniden derlenmesi gerekir:
  ```bash
  make clean && make all && make test
  ```
* **Tüm Testleri Koşturma (555 Test %100 Başarı):**
  ```bash
  # 1. C++20 Test Paketi (228 Test)
  make test

  # 2. Python Test Paketi (327 Test)
  PYTHONPATH=. pytest tests/python -q

  # 3. Master Sürüm Kapısı Denetimi (7/7 Release Gate)
  python tools/release_gate_audit.py
  ```

---

## 3. Veri Seti Hazırlama ve data.yaml Yapılandırması

STV, hem nesne tespiti (kutu) hem de örnek segmentasyonu (poligon) için **çift modlu (dual-mode)** etiket desteğine sahiptir.

### Standart Dizin Yapısı
Veri setinizi şu standart klasör hiyerarşisinde düzenleyin:

```text
my_dataset/
├── data.yaml
├── images/
│   ├── train/
│   │   ├── frame_001.jpg
│   │   ├── frame_002.png
│   │   └── ...
│   └── val/
│       ├── frame_101.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── frame_001.txt
    │   ├── frame_002.txt
    │   └── ...
    └── val/
        ├── frame_101.txt
        └── ...
```

### `data.yaml` Dosyası Formatı
Projenizin kök veya veri seti dizininde bir `data.yaml` dosyası oluşturun:

```yaml
# Veri seti kök dizini (mutlak veya bu yaml dosyasına göre göreceli)
path: ./my_dataset

# Görüntü alt dizinleri
train: images/train
val: images/val
test: images/val      # Opsiyonel

# Sınıf sayısı ve isimleri
nc: 3
names:
  0: drone
  1: satellite
  2: debris
```

> [!NOTE]
> `names` alanı hem liste (`['drone', 'satellite', 'debris']`) hem de sözlük (`{0: 'drone', 1: 'satellite'}`) formatında yazılabilir.

### Etiket Dosyası (.txt) Formatı
Her görüntü için `labels/` altında aynı isimde bir `.txt` dosyası bulunur (örn. `frame_001.jpg` -> `frame_001.txt`).

1. **Bounding Box (Nesne Tespiti) Satırı:**
   4 koordinat içerir. Koordinatlar `[0.0, 1.0]` aralığında normalize edilmiştir:
   ```text
   <class_id> <x_center> <y_center> <width> <height>
   ```
   *Örnek:*
   ```text
   0 0.512000 0.485000 0.124000 0.210000
   ```

2. **Polygon Segmentation (Örnek Segmentasyonu) Satırı:**
   En az 3 nokta (6 koordinat) içerir:
   ```text
   <class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xN> <yN>
   ```
   *Örnek (MakeSense, open-dataset hub veya CVAT çıktısı):*
   ```text
   1 0.2500 0.3000 0.2800 0.2900 0.3100 0.3500 0.2400 0.3600
   ```

3. **Çift Modlu Karma Dosya (Dual-Mode):**
   Aynı `.txt` dosyası içerisinde bazı nesneler sadece kutu, bazı nesneler ise poligon olarak tanımlanabilir. STV veri yükleyicisi satırdaki koordinat sayısını otomatik algılayarak kutu ve poligonları hatasız ayrıştırır.

### Python ile Hızlı Sentetik Veri Seti Oluşturma
Sistemi test etmek için tek satırla örnek bir sentetik veri seti oluşturabilirsiniz:

```python
from spaceteknopolivision import DatasetBuilder

yaml_path = DatasetBuilder.create_synthetic_dataset(
    output_dir="./test_dataset",
    num_train=20,
    num_val=5
)
print(f"Sentetik veri seti oluşturuldu: {yaml_path}")
```

---

## 4. Model Eğitimi ve İnce Ayar (Training & Fine-Tuning)

> [!IMPORTANT]
> **.STVM Birincil ve Üstün Model Formatımızdır:**
> SpaceTeknopoliVision ekosisteminde `.stvm` (SpaceTeknopoliVision Model), sıfır kopyalı bellek haritalama (Zero-Copy mmap), yapısal yeniden parametrelendirme (Structural Reparameterization) ve AES-256-GCM donanım güvenliğini tek bir dosyada birleştiren **ana ve birincil üretim formatımızdır**. Eğitim sırasında diske yazılan `.pt` dosyaları yalnızca geçici kontrol noktaları (checkpoint) olup, eğitim biter bitmez sistem otomatik olarak üretim için optimize edilmiş `best_model.stvm` dosyasını oluşturur. Çıkarım, canlı kamera akışı ve saha dağıtımlarında **daima `.stvm` kullanılmalıdır**.

### 4.1 Model Boyutları ve Kompakt Mimari Ailesi (Hızlı & Ezberleme Önleyici)
SpaceTeknopoliVision mimarisinde hem küçük veri setlerinde aşırı öğrenmeyi (overfitting) önlemek hem de uç cihazlarda (CubeSat, Raspberry Pi, Jetson) ultra yüksek kare hızlarına (FPS) ulaşmak için katman derinlikleri ve kanal genişlikleri optimize edilmiş **hafif ve kompakt Base mimarisi** varsayılan olarak sunulmaktadır:

| Model Varyantı | CLI Kodu | Parametre Sayısı | Giriş/Orta/Çıkış Katman Yapısı | Hedef Donanım ve Saha Görevleri |
| :--- | :---: | :---: | :---: | :--- |
| **STV-Nano (Varsayılan)** | `nano` / `n` | **1.07M** | Depths: `[1, 1, 2, 1]`, Kanallar: `[16, 32, 64, 128, 128]` | CubeSat, mikro uydular, Raspberry Pi Zero, küçük veri setleri (Ezberleme Önleyici) |
| **STV-Micro** | `micro` | **2.96M** | Depths: `[1, 2, 3, 2]`, Kanallar: `[32, 48, 96, 192, 192]` | Raspberry Pi 4/5, saha el terminalleri, taşınabilir tarla robotları |
| **STV-Small** | `small` / `s` | **6.33M** | Depths: `[2, 2, 4, 2]`, Kanallar: `[32, 64, 128, 256, 256]` | İHA/SİHA aviyonikleri, dengeli hız ve yüksek mAP |
| **STV-Medium** | `medium` / `m` | **18.96M** | Depths: `[2, 3, 6, 3]`, Kanallar: `[48, 96, 192, 384, 384]` | Jetson Orin Nano, akıllı traktörler, pülverizatörler |
| **STV-Large** | `large` / `l` | **33.55M** | Depths: `[2, 4, 6, 4]`, Kanallar: `[64, 128, 256, 512, 512]` | Jetson AGX Orin, endüstriyel GPU'lar, yüksek çözünürlüklü gözetleme |
| **STV-XLarge** | `xlarge` / `x` | **62.90M** | Depths: `[3, 5, 8, 5]`, Kanallar: `[80, 160, 320, 640, 640]` | Yüksek çözünürlüklü uydu spektral analizi, sunucu istasyonları |

*(İsteğe bağlı olarak daha geniş ve derin kapasite gerektiren büyük veri setleri için `nano+`, `small+`, `medium+` gibi Plus varyantları da tam olarak desteklenmektedir).*

#### STVNet v3 Birleştirilmiş MVP Ailesi (`RepConv` + `SPD-Conv` + `DWRepBlock` + NMS-Free `DualAssignHead`)

| Model Varyantı | CLI Kodu | Eğitim / Dağıtım (Fused) Param | `.stvm` (FP16) / `ONNX INT8` (640) | Kanal & Derinlik | Hedef Donanım |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **STVNet-Nano v3** | `nano_v3` / `n3` | **1.52M / 1.13M** | **2.18 MB / 1.38 MB** | `[16, 32, 64, 128, 192]`, `[1, 2, 2, 1]` | Raspberry Pi 5 / ARM64 Edge (`distill_teacher` öğrencisi) |
| **STVNet-Small v3** | `small_v3` / `s3` | **4.90M / 3.92M** | **7.50 MB / 4.06 MB** | `[32, 64, 128, 256, 320]`, `[2, 3, 3, 2]` | Ana MVP modeli (GPU + Edge ONNX CPU, `Nano v3` öğretmeni) |
| **STVNet-Medium v3** | `medium_v3` / `m3` | **8.13M / 6.75M** | **12.91 MB / 6.78 MB** | `[48, 96, 192, 320, 416]`, `[2, 4, 4, 2]` | Bulut / Sunucu GPU maksimum doğruluk |

### 4.2 Görev Ayrımı: Saf Nesne Tespiti (Varsayılan) ve Örnek Segmentasyonu (`--segm`)

Mimari, çok görevli (multi-task) yapısıyla hem sadece kutu tespiti (detection) hem de piksel düzeyinde poligon maskeleme (segmentation) yeteneğine sahiptir:

1. **Varsayılan Mod (Saf Nesne Tespiti):**
   * Standart 5 sütunlu normalize edilmiş kutu etiketleriyle (`class_id cx cy w h`) çalıştırıldığında (`stv train ...`), model **sadece Detection** modunda çalışır.
   * Segmentasyon başlığı (Mask Head) ve `Mask Loss` devre dışı bırakılır. Bu sayede bellek tüketimi düşer, çıkarımda hayalet kırmızı maskeler oluşmaz ve gereksiz hesaplama yükü engellenir.
2. **Segmentasyon Modu (`--segm` Bayrağı ile):**
   * Komut satırına `--segm` eklendiğinde segmentasyon başlığı devreye girer. Hem çokgen koordinatlı (`x1 y1 x2 y2 ...`) maske etiketleri hem de kutu etiketleri birlikte eğitilir.

---

### 4.3 Yöntem A: Terminal CLI ile Temel Eğitim

```bash
# 1. Standart Kompakt Nano model eğitimi (Saf Nesne Tespiti, Akıllı Erken Durdurma Aktif)
stv train \
  --data ./my_dataset/data.yaml \
  --model nano \
  --epochs 30 \
  --batch 4 \
  --imgsz 640 \
  --device auto \
  --lr 0.0002 \
  --smart-learning-stop \
  --patience 7 \
  --output runs/train_nano

# 2. Örnek Segmentasyonu Eğitimi (Mask Head ve PointRend Aktif)
stv train \
  --data ./my_dataset/data.yaml \
  --model nano \
  --segm \
  --epochs 30 \
  --output runs/train_nano_segm
```

---

### 4.4 Referans Model Kullanarak Yeni Model Eğitme (Transfer Learning & SVD Surgery)

Sıfırdan rastgele ağırlıklarla eğitim başlatmak yerine, **daha önce eğitilmiş başarılı bir referans modelin** (`best_model.pt`) bilgi birikimini ve özellik çıkarım (feature extraction) katmanlarını yeni modelinize aktarabilirsiniz.

#### Neden Referans Model ile Eğitmeliyiz?
1. **Küçük Veri Setlerinde Ezberlemeyi Önler:** 50-100 görsellik küçük veri setlerinde modelin sıfırdan geometrik formları ve kenarları öğrenmesi zordur; referans model sayesinde model ilk epoch'tan itibaren güçlü görsel temellerle başlar.
2. **Çok Daha Hızlı Yakınsama (Convergence):** 30 epoch sürecek bir eğitim, referans modelle 5-10 epoch içinde optimum loss ve yüksek mAP değerlerine ulaşır.
3. **SVD Spektral Ağırlık Cerrahisi:** Yeni veri setinizdeki sınıf sayısı referans modelden farklı olsa bile (örn: referans modelde 80 COCO sınıfı varken yeni modelinizde 1 veya 2 sınıf olması durumu), STV Spektral Ağırlık Cerrahisi (SVD Morphing) ve Bayesian Prior Bias uyarlaması yaparak sınıf başlıklarını otomatik dönüştürür.

#### A. CLI ile Referans Model Kullanımı:
```bash
# 1. Önceden eğitilmiş referans modelin ağırlıklarıyla yeni eğitim başlatma:
stv train \
  --data ./yeni_dataset/data.yaml \
  --model nano \
  --svd-pretrained runs/eski_model/best_model.pt \
  --epochs 20 \
  --batch 4 \
  --lr 0.0001 \
  --output runs/yeni_transfer_model

# 2. LoRA (Low-Rank Adaptation) ile Referans Modeli Dondurarak Hızlı İnce Ayar:
# (Omurga ağırlıkları dondurulur, yalnızca dikkat adaptörleri eğitilir - minimum bellek ve CPU/GPU yükü)
stv train \
  --data ./yeni_dataset/data.yaml \
  --model nano \
  --svd-pretrained runs/eski_model/best_model.pt \
  --lora \
  --epochs 15 \
  --output runs/yeni_lora_model

# 3. Yarıda Kalan Eğitime Kesintisiz Devam Etme (--resume):
# (Elektrik kesintisi veya yarıda durdurulan eğitimleri epoch, optimizer ve scaler durumunu koruyarak devam ettirir;
#  yeni bir --lr ile devam ederken --warmup-epochs ile yumuşak doğrusal ısınma uygulanabilir)
stv train \
  --data ./yeni_dataset/data.yaml \
  --lr 1e-3 \
  --warmup-epochs 5 \
  --resume runs/yeni_transfer_model/last.pt
```

#### B. Python SDK ile Referans Model Kullanımı:
```python
from spaceteknopolivision import Trainer

# Referans model ağırlıklarını yükleyerek yeni eğitim başlatma
trainer = Trainer(
    data="yeni_dataset/data.yaml",
    model="nano",
    svd_pretrained="runs/eski_model/best_model.pt",  # Referans model yolu
    epochs=20,
    batch=4,
    imgsz=640,
    device="auto",
    lr0=1e-4,             # İnce ayar için daha düşük öğrenme oranı
    use_lora=False,        # İsteğe bağlı LoRA adaptasyonu
    output_dir="./runs/python_transfer_model"
)

results = trainer.train()
print(f"Transfer eğitim tamamlandı!")
print(f"Yeni Optimize STVM Modeli: {results['model_stvm']}")
```

---

### 4.5 C++ & Python Sert Bellek Tavanı ve Bellek Sızıntısı Önleme Mimarisi

Uzay görevlerinde ve uzun süreli eğitim/çıkarım süreçlerinde (örn: 1.000 epoch veya 20.000+ görsel içeren büyük veri setleri) belleğin giderek şişmesini (memory creep) önlemek amacıyla iki seviyeli sıkı bir bellek muhafızı (**Dual-Layer Memory Gatekeeper**) entegre edilmiştir:

1. **C++20 Çekirdek Bellek Muhafızı (`stv::core::MemoryGatekeeper`):**
   * **Gerçek Anlık RSS Okuma:** POSIX `getrusage` fonksiyonunun Darwin/macOS üzerinde monoton artan tarihsel zirveyi döndürmesi sorunu bertaraf edilmiş, doğrudan çekirdek API'si (`mach_task_basic_info.resident_size` ve Linux `/proc/self/statm`) üzerinden gerçek zamanlı fiziksel RAM okunur.
   * **Bütçe Denetimi ve Baskı Tahliyesi:** Ayrılan RAM miktarı yapılandırılan tavanı aştığında otomatik olarak OS bellek tahliyesi (`malloc_zone_pressure_relief`, `malloc_trim`) ve tampon geri dönüşümü tetiklenir.
   * **Sıfır Dinamik Tahsisli Poligon & Kontur İşleme:** 64 noktaya kadar poligon rasterizasyonu doğrudan stack üzerinde (`std::array<float, 64>`) yürütülür; heap vektör tahsisatı ve bellek parçalanması (fragmentation) %100 engellenir.

2. **Python Sıfır-Kopya ModelEMA ve Metrik Toplayıcı:**
   * **Sıfır Tahsisli `ModelEMA.swap()`:** Her epoch validasyonunda tüm model parametrelerini klonlamak yerine, PyTorch tensör veri işaretçileri in-place takas edilir ($O(1)$ karmaşıklık, 0 bayt ek tahsisat).
   * **Hafif NumPy Metrik Akümülatörü:** Değerlendirme döngüsünde PyTorch CPU/GPU tensör listeleri biriktirilmez; hafif NumPy dizilerine dönüştürülüp epoch bitiminde anında serbest bırakılır.
   * **Serileştirme Optimizasyonu:** `last.pt` kaydedildikten sonra en iyi model `best_model.pt` için dosya sistemi seviyesinde `shutil.copyfile` kullanılır; aynı epoch'ta çift serileştirme ve tensör kopyası yapılmaz.

3. **Küçük Veri Setleri (< 500 Görsel) İçin Otomatik Düzenlileştirme:**
   * Veri setinde 500'den az görsel tespit edildiğinde trainer otomatik olarak:
     * Öğrenme oranını `2.5e-5` seviyesine optimize eder.
     * Weight decay değerini `5e-4` seviyesine artırarak aşırı ezberlemeyi (overfitting) baskılar.
     * `patience = 5` ile akıllı erken durdurmayı (Smart Early Stopping) zorunlu kılar.

4. **Dinamik Bellek Bütçesi Formülü (`--max-memory auto`) ve Streaming DataLoader:**
   * **Neden 20.000 Görsel 20 GB Bellek Harcamaz?** Derin öğrenme eğitiminde `DataLoader` veriyi diskten akış (stream) mantığıyla okur. Her eğitim adımında bellekte 20.000 görsel değil, yalnızca `batch_size` (örn: 4) kadar görsel tutulur. Forward ve backward adımı tamamlandığında o 4 görsel bellekten silinir.
   * Görülen ~1.8 - 2.0 GB'lık bellek; görsellerin değil, Python ortamı, PyTorch C++ çekirdeği, MPS/GPU sürücü tamponları ve modelin milyonlarca ağırlığı ile AdamW optimizer durumlarının sabit çalışma tabanıdır (Base Floor).
   * **Dinamik Formül:** `--max-memory auto` parametresi ile tavan şu formülle dinamik ölçeklenir:
     $$\text{Budget}_{\text{GB}} = \max\left(2.50, \, 1.8 + \text{batch\_size} \times 0.05 \times \left(\frac{\text{imgsz}}{640}\right)^2\right)$$
     Böylece 20.000 görsel `batch=4` ile eğitilirken RAM **2.50 GB** tavanında sabit kalır; `batch=16` seçilirse tavan otomatik olarak **3.50 GB**'a, `batch=32`'de ise **5.00 GB**'a esner. Kullanıcı dilerse komut satırından `--max-memory 8.0` şeklinde özel sayısal sınır da verebilir.

---

## 5. Model Dışa Aktarma ve Güvenlik (STVM Export & AES-256-GCM)

Eğitilen modeller, doğrudan `.stvm` (SpaceTeknopoliVision Model) ikili konteynerine aktarılabilir.

### Yapısal Yeniden Parametrelendirme (Structural Reparameterization)
Dışa aktarma sırasında Stem ve GRDS evrişim dalları $3 \times 3$ eşdeğer evrişim ağırlık matrisine cebirsel olarak katlanır. Bu işlem parametre sayısını ve çıkarım gecikmesini %30-40 azaltır, doğruluk kaybı sıfırdır.

### AES-256-GCM Donanım Seviyesi Şifreleme
Uzay görevlerinde veya ticari uç cihazlarda model ağırlıklarının ele geçirilmesini engellemek için STVM dosyası 32 baytlık AES anahtarı ile şifrelenebilir.

#### CLI ile Şifreli Dışa Aktarma:
```bash
# FP16 hassasiyetinde ve AES-256-GCM ile şifrelenmiş dışa aktarma
stv export \
  --model runs/train_nano/best_model.pt \
  --output runs/train_nano/encrypted_model.stvm \
  --quantize fp16 \
  --encrypt \
  --key "MySuperSecretSpaceKey32BytesLong"

# INT8 Kuantalama ile dışa aktarma (KL-Divergence kalibrasyonu ile)
stv export \
  --model runs/train_nano/best_model.pt \
  --output runs/train_nano/model_int8.stvm \
  --quantize int8
```

#### Model Bilgisi Görüntüleme:
```bash
stv info --model runs/train_nano/encrypted_model.stvm
```

---

## 6. Çıkarım Kılavuzu: Fotoğraf, Video ve Canlı Kamera

### Fotoğraf Üzerinde Çıkarım

#### Terminal CLI ile:
```bash
stv predict \
  --model runs/train_small/best_model.stvm \
  --source test_image.png \
  --conf 0.35 \
  --iou 0.50 \
  --output runs/predict/result.png
```

#### Python API ile:
```python
from spaceteknopolivision import VisionEngine

# 1. Modeli yükle (Şifreli ise aes_key belirtin)
engine = VisionEngine(
    model="runs/train_nano/best_model.stvm",
    conf=0.30,
    device="auto"
)

# 2. Tahmin yap (Varsayılan olarak kalibre DIoU-NMS iou=0.55 & cross_iou=0.70 aktiftir)
result = engine.predict("test_image.jpg", imgsz=1024)

# Opsiyonel A: 1280px tek geçiş yüksek çözünürlük modu (~60 FPS, salkım/orta ölçekte daha yüksek yakalama)
result_1280 = engine.predict("test_image.jpg", imgsz=1280)

# Opsiyonel B: Geniş açı / uzaktan küçük nesne (<32x32 px) sayım modu (Batched Global + 2x2 Tile, varsayılan kapalı)
result_tiled = engine.predict("wide_field.jpg", tile_2x2=True, conf=0.30)

print(f"Tespit edilen nesne sayısı: {len(result)}")
print(f"Çıkarım süresi: {result.speed['inference_ms']:.2f} ms")

# Bounding box koordinatları [N, 4] (x1, y1, x2, y2)
print("Kutular:", result.boxes)
# Sınıf ID'leri ve skorlar
print("Sınıflar:", result.labels)
print("Skorlar :", result.scores)

# 3. Yarı saydam maske (alpha=0.4) ve etiketleri çizip kaydet
result.save("output_prediction.ppm", alpha=0.4)

# 4. NumPy RGB görüntüsü olarak al
visual_array = result.plot(alpha=0.4)
```

---

### Canlı Kamera ve Video Akışı (Real-Time Streaming)

STV, video akışlarında kare düşmesini önleyen ve CPU/GPU kilitlenmelerini sıfırlayan Lock-Free Triple Buffer mimarisine ve sıfır harici kütüphane bağımlılığına (Zero-external CV library) sahiptir. Video okuma ve yazma işlemleri standart sistem FFmpeg ikili boru hattı (`image2pipe` raw RGB) üzerinden en yüksek hızda ve sıfır ek bellek kopyasıyla gerçekleştirilir.

#### 1. Yerel Video Dosyalarını İşleme ve Kaydetme (`stv stream` ve `stv predict`):

Video dosyaları (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) verildiğinde sistem dosya boyutunu, kare hızını ve çözünürlüğünü otomatik algılar. **`--max-frames` belirtilmediğinde veya `0` olduğunda videonun tamamı otomatik olarak sonuna kadar işlenir**:

```bash
# A) Yüksek Hızlı Stream Motoru ile Video İşleme (Varsayılan olarak videonun tamamını işler ve kaydeder)
stv stream \
  --model runs/train/best_model.stvm \
  --source video.mp4 \
  --output runs/video_ciktisi

# B) Doğrudan stv predict ile Video Çıkarımı ve MP4 Olarak Kaydetme
stv predict \
  --model runs/train/best_model.stvm \
  --source video.mp4 \
  --output runs/islenmis_video.mp4

# C) Yalnızca ilk N kareyi test etmek için (--max-frames N)
stv stream \
  --model runs/train/best_model.stvm \
  --source video.mp4 \
  --output runs/video_test \
  --max-frames 100 \
  --no-window
```

#### 2. Canlı Web Kamerası ve RTSP IP Kamera Akışı:

```bash
# 0 numaralı yerel web kamerası + canlı pencere (pencere varsayılan AÇIK, 'q' ile çık)
stv stream --model best_model.stvm --source 0 --fps 30.0

# Pencere olmadan canlı kamerayı MP4 olarak kaydetme (Headless / Sunucu)
stv stream --model best_model.stvm --source 0 --output runs/kamera_kaydi --max-frames 300 --no-window

# Standart etiket kaydı: video + kare kare PNG + otomatik .txt etiket (frame_000000.txt)
stv stream --model best_model.stvm --source 0 --fps 30.0 \
          --save-video --save-frames --auto-label --output runs/kamera_kayit --max-frames 300

# RTSP IP Kamera yayını
stv stream --model best_model.stvm --source "rtsp://192.168.1.100:554/live" --fps 30.0

# Donanımsız test için sentetik simülasyon akışı (30 kare)
stv stream --model best_model.stvm --source synthetic --max-frames 30 --no-window
```

* **Otomatik Tam Video İşleme:** Video dosyası verildiğinde `--max-frames` varsayılanı `0` (sınırsız)'dır; yani kullanıcı herhangi bir ek parametre yazmasa bile videonun tamamı başından sonuna kadar işlenir.
* **Otomatik Video Kaydı (`--output`):** `--output` belirtildiğinde veya dosya uzantısı `.mp4` olduğunda, açıklamalı ve kutulu video otomatik olarak H.264 standardında kodlanıp kaydedilir.
* **Canlı Pencere (`--window`):** açıklamalı görüntüyü pencerede gösterir; `q` tuşu ile erken çıkılır. Sunucularda `--no-window` kullanın.
* **Kare Kaydı (`--save-frames`):** her kareyi `frame_000000.png`, ... olarak kaydeder.
* **Otomatik Etiketleme (`--auto-label`):** her kare için standart normalize formatta (`class xc yc w h conf`) `frame_000000.txt` üretir — yeni veri seti toplamak için idealdir.
* **Sıfır external CV library Bağımlılığı (Zero-external CV library):** Video okuma (`VideoCapture`) ve H.264 MP4 yazma (`VideoWriter`) motorları external CV library'ye (`stv_cv`) hiçbir ihtiyaç duymadan saf sistem pipe'ları ve C++/Python standart kütüphaneleriyle çalışır.

#### Python ile Canlı Akış İşleme:
```python
from spaceteknopolivision import VisionEngine

engine = VisionEngine("best_model.stvm", conf=0.25)

# stream() bir Python generator'ıdır:
for frame_id, result in engine.stream(source="video.mp4", fps=30.0):
    print(f"Kare #{frame_id:04d} -> {len(result)} nesne | {result.speed['inference_ms']:.1f} ms")

    # Çizilmiş görseli al
    overlay_frame = result.plot(alpha=0.4)

    # İsteğe bağlı: Ekranda göster veya RTSP ile geri yayınla
```

### 6.3 Toplu Klasör ve Video Çıkarımı (BatchPredictor)

Tek tek resim vermek yerine bir klasördeki tüm fotoğrafları ve videoları topluca işlemek için `BatchPredictor` veya `batch_inference.py` kullanılır:

```bash
# 1. Klasördeki tüm resim ve videoları çıkarımdan geçirip kaydetme (Birincil .stvm formatı):
python batch_inference.py --model runs/train/best_model.stvm --source my_folder/ --output runs/batch_predict --conf 0.30

# 2. stv predict ile doğrudan klasör verme (Özel çizgi kalınlığı ve font ölçeği ile):
stv predict --model runs/train/best_model.stvm --source my_folder/ --output runs/batch_predict --line-width 4 --font-scale 0.9
```

> [!TIP]
> **Yüksek Kontrastlı ve Kalın Görselleştirme Motoru:**
> Çıkarım motorumuz nesne tespit kutularını ve segmentasyon maskelerini yüksek çözünürlüklü ekranlarda dahi net fark edilecek şekilde render eder:
> * **Kalın Kenar Çizgileri & Konturlar:** Bounding box kenarları ve segmentasyon maskeleri dış hatları kalın katı konturlarla çizilir. İsteğe bağlı olarak `--line-width <px>` ile kontrol edilebilir.
> * **Büyük ve Okunabilir Etiketler:** Sınıf adı ve güven yüzdeleri koyu renkli kontrast şeritler üzerine büyük ve net fontlarla basılır. `--font-scale <çarpan>` ile boyutlandırılabilir; istenirse `--no-labels` veya `--no-conf` ile gizlenebilir.
> * **32 Renkli Canlı Palet:** Her sınıf için birbirinden farklı ve yüksek kontrastlı renk atanır.

```python
from spaceteknopolivision import BatchPredictor

predictor = BatchPredictor(model="best_model.stvm", conf=0.30)
summary = predictor.predict_directory("my_images_folder/", output_dir="runs/batch_predict")
print(f"Toplam {summary['total_images']} görsel işlendi, {summary['total_detections']} nesne bulundu.")
```

---

## 7. Terminal CLI ve Python API Başvuru Rehberi

### CLI Komut Tablosu

| Komut | Parametreler | Açıklama |
| :--- | :--- | :--- |
| `stv train` | `--data`, `--model` (varsayılan: nano), `--segm`, `--epochs`, `--batch`, `--imgsz`, `--lr`, `--warmup-epochs`, `--smart-learning-stop`, `--patience`, `--lora`, `--svd-pretrained`, `--quantize`, `--key`, `--device`, `--resume` | Model eğitimi, ince ayar, referans model transferi, saf tespit/segmentasyon seçimi, ezber önleyici akıllı erken durdurma ve kaldığı yerden devam |
| `stv predict`| `--model`, `--source` (dosya veya klasör), `--conf`, `--iou`, `--line-width`, `--font-scale`, `--no-labels`, `--no-conf`, `--device`, `--output`, `--key` | Tekil görüntü veya toplu klasör (batch) çıkarımı, 32 renkli palet ve NMS kutu birleştirme |
| `stv stream` | `--model`, `--source`, `--conf`, `--max-frames`, `--fps`, `--window`/`--no-window`, `--save-video`, `--save-frames`, `--auto-label`, `--output`, `--key`, `--device` | Kamera / RTSP / Video akışı: canlı pencere, MP4 kayıt, kare kare PNG ve standart normalize edilmiş otomatik .txt etiketleme |
| `stv export` | `--model`, `--output`, `--quantize` (fp16/int8), `--encrypt`, `--key` | `.stvm` biçimine dönüştürme |
| `stv info`   | `--model` | Model mimari ve şifreleme bilgisi |

### Donanım ve Otomatik GPU Tespiti (HAL Device Selection)
SpaceTeknopoliVision, `--device auto` varsayılan argümanı ile platformu otomatik tarar:
* **NVIDIA CUDA GPU:** `torch.cuda.is_available()` doğrulandığında doğrudan CUDA çekirdekleri seçilir (RTX, GTX, Tesla, Jetson Orin/Xavier).
* **Apple Silicon Metal (MPS):** Apple M1-M4 donanımlarında Metal Performance Shaders (MPS) doğrudan devreye girer. `PYTORCH_ENABLE_MPS_FALLBACK=1` ile tam kararlılık sağlanır.
* **CPU SIMD:** Harici hızlandırıcı yoksa ARM NEON veya x86 AVX-512 SIMD vektör motoru ile CPU üzerinde çalışır.
* İstenirse `--device cuda`, `--device mps` veya `--device cpu` olarak elle zorlanabilir.

### Canlı Step/Batch İlerlemesi, 21 Sütunlu CSV/PNG Raporlama & Resume Desteği
* **Canlı Terminal İzleme:** Her batch/step aşamasında `Epoch [e/E]`, `Step [s/S] (%)`, `Batch ve İşlenen Görsel Sayısı`, `Loss (VFL, SIoU, Mask)`, `GPU/MPS/RAM Bellek Kullanımı`, `lr` ve hız (`ms/step`, `img/s`) canlı basılır. Her devir sonunda `Box(P, R, mAP50, mAP50-95)` ve `Fitness` skoru ile `[BEST ★]` durumu bildirilir.
* **`results.csv` (21 Sütun):** Her epoch sonunda doğrulama seti üzerinde hesaplanan tüm metrikler kaydedilir:
  * Temel: `epoch`, `time_sec`, `lr`, `memory_gb`
  * Eğitim Kayıpları: `train/loss_total`, `train/loss_vfl`, `train/loss_siou`, `train/loss_mask`
  * Doğrulama Kayıpları: `val/loss_total`, `val/loss_vfl`, `val/loss_siou`, `val/loss_mask`
  * Değerlendirme Başarımı: `metrics/precision`, `metrics/recall`, `metrics/f1`
  * Kutu mAP: `metrics/mAP50`, `metrics/mAP75`, `metrics/mAP50-95` (COCO standardı)
  * Maske mAP: `metrics/mask_mAP50`, `metrics/mask_mAP75`, `metrics/mask_mAP50-95`
  * Model Seçim İndeksi: `fitness` ($0.1 \cdot mAP_{50} + 0.9 \cdot mAP_{50-95}$)
* **`results.png` (6 Panel):** Eğitim boyunca dinamik olarak güncellenen 6 panelli yüksek çözünürlüklü performans çizelgesi üretilir (Panel 1: Total Loss, Panel 2: Detection Losses, Panel 3: Mask Loss, Panel 4: mAP Curves, Panel 5: Precision/Recall/F1, Panel 6: LR & Fitness). Matplotlib yoksa dahi yerel saf Python rasterizer motoru ile daima oluşturulur.
* **Kesintisiz Devam (`--resume`):** Yarıda kalan eğitimler `stv train --data data.yaml --resume` veya `stv train --resume runs/train/last.pt` ile kaldığı devirden, optimizer, EMA, scaler ve geçmiş veriler korunarak devam ettirilir.

---

## 8. Bellek (RAM) Yönetimi, Sanal Cihaz Sınırı ve Otomatik Süreç Yenileme

STV, eğitim sırasında RAM kullanımını **fiziksel tavanı asla aşmayacak** şekilde dört katmanlı bir sistemle yönetir. Bu sistem özellikle 3 GB gibi sınırlı belleğe sahip uç cihaz profillerini simüle ederken kritik önem taşır.

### 8.1 Sanal Donanım Sınırı (VirtualDeviceSandbox)
* `--max-memory 3.0` ile süreç kendisini **3.00 GB fiziksel RAM'e sahip bir cihazda** çalışıyor gibi görür (OS PID sanallaştırması; gerçek donanım gizlenir).
* Metal/MPS payı kilitlenir: allocator tavanı = `min(kapasite × 0.5, 1.50 GB)`.
* Governor'ın tüm ölçümleri bu sanal sınıra göre yapılır; süreç tavanı "bildiği" için ona göre davranır.

### 8.2 Aktif Bellek Governor'ı (ActiveMemoryGovernor)
Her adımda canlı RAM (`phys_footprint`) ölçülür ve bütçeye oranına göre kademeli tepki verilir:

| Oran (RAM / Bütçe) | Tepki |
|---|---|
| `< 0.85` | `OK` — basınç kalktıysa micro-batch orijinal değerine geri döner (Elastik Sınır) |
| `0.85 – 0.95` | `CAUTION` — gradient checkpointing devreye girer; **epoch ortası purge yapılmaz** (MPS cache parçalanmasını önler) |
| `≥ 0.95` | micro-batch yarıya düşürülür |
| `≥ 1.00` | `TIER3` — micro-batch = 1, 30 sn oran sınırlı acil purge, tek seferlik `last_emergency_safe.pt` acil checkpoint |
| `> bütçe + 0.10 GB` | `CRITICAL` — alarm basılır (her 10 aşımda 1), eğitim sınır modunda devam eder |
| `bütçe < 0.05 GB` | `HALT` — yalnızca bu uç durumda güvenli duruş |

**Elastik Sınır Sürekliliği:** Sınıra yaklaşınca eğitim durmaz; dinamik olarak micro-batch'i küçülterek sınıra "binip" devam eder, basınç kalkınca otomatik geri yükseltir.

### 8.3 Bellek Tetiklemeli Zarif Yeniden Başlatma ve Adım Düzeyinde Kesintisiz Devam (Step-Level Seamless Resume)
PyTorch MPS'in epoch başına framework ve Metal sürücü seviyesindeki sızıntısı C-heap seviyesinde kalabilmektedir. STV bunu **Adım Düzeyinde Kesintisiz Devam (Step-Level Seamless Resume)** ile çözer:
1. `--max-memory ≥ 3.0` ise **Restart Guard silahlanır**: RAM, tavanın 200 MB altına (örn: 8.00 GB için 7.80 GB) ulaştığında o anki tamamlanmış adım indeksinde (`step_idx`) süreç durdurulur.
2. `last.pt` içerisine `epoch_completed: False`, `interrupted_step: num_batches` ve o ana kadarki kayıp toplayıcıları (`loss_accumulators`) yazılır.
3. Süreç **PID KILL yapılmadan** temiz şekilde kapanır (`exit 0`).
4. CLI veya süpervizör anında `os.execv` / alt süreç ile `--resume last.pt` komutunu çalıştırır.
5. **Sıfır-Atlama Garantisi (Zero Epoch-Skipping):** Taze süreç (0.49 GB başlangıç RAM'i ile) checkpoint'i okuduğunda `epoch_completed == False` olduğunu görerek epoch numarasını artırmaz; aynı epoch'un içinde kalır. `RotatingPartitionSampler` tamamlanan adımları hızlıca atlar (`set_step_offset`), kayıp toplamlarını geri yükler ve örneğin 120. adımda kesildiyse doğrudan **121. adımdan** devam eder. Tek bir görsel bile mükerrer işlenmez.

### 8.4 Epoch-Batch ve MPS Birincil Yalıtımı (Clean-Slate Supervisor)
* Apple Silicon Metal/MPS hızlandırmasında veya sanal bölüntülü (`epoch_partitions > 1`) eğitimlerde varsayılan olarak **her epoch sonunda (`batch_epochs = 1`)** süreç temizce yenilenir.
* macOS çekirdeği sürecin kapanmasıyla birlikte tüm C++ heap'ini, Metal komut arabelleklerini ve IPC kanallarını %100 oranında işletim sistemine iade eder.
* Her epoch başında RAM 0 MB'dan başlar, model yüklenir (~0.49 GB - 1.5 GB), eğitim koşar ve kapanır. 10.000+ görsel içeren büyük veri kümelerinde bile bellek şişmesi matematiksel olarak imkansız hale gelir.

### 8.5 Validation Öncesi Derin Arındırma ve Hızlı Doğrulama (Fast Subsample)
Eğitimin hızlanmasını ve bellek kilitlenmelerini önleyen 3 temel mekanizma devreye alınmıştır:
1. **Validation Öncesi Bellek Boşaltma:** Eğitim adımları bittiğinde **doğrulama başlamadan hemen önce** `last.pt` diske `completed=True` ile kaydedilir, `optimizer.zero_grad(set_to_none=True)` ve `release_system_memory(force=True)` çağrılarak eğitim tensör grafları bellekten tamamen silinir.
2. **Adım Başına Objective-C Autorelease Pool Tahliyesi:** `evaluate()` fonksiyonundaki her doğrulama batch'i `_push_autorelease_pool()` ve `_pop_autorelease_pool()` ile sarılmıştır. 300+ batch boyunca Metal sürücüsünün (`Drv`) arabellekleri esir tutması (%100) engellenir.
3. **Ara Epoch Hızlı Doğrulama (Fast Subsample):** Sanal bölüntülü (`epoch_partitions > 1`) eğitimlerde ara epoch'larda temsili 64 batch (~512 görsel) ile çok hızlı metrik toplanır; 15 dakikalık doğrulama kuyruğu oluşmaz. Tam döngü bitiminde (her K epoch'ta bir) tüm doğrulama seti test edilir.
4. **Sıfır Sayfalama (Zero Disk Swap):** RAM 1-3 GB bandında ferah tutulduğu için macOS'un diske bellek sıkıştırması/sayfalama (paging/swap) yapması engellenir; adım süreleri 4500ms'den donanım sınırındaki optimal sürelere (200-500ms) iner.

### 8.6 Sanal Epoch Bölüntüleme (Rotating Partition Sampler)
Büyük veri kümelerinde (10.000+ görsel) tüm veriyi tek bir epochta işleyip belleği yormak yerine `--epoch-partitions K` parametresi ile veri kümesi $K$ parçaya bölünür:
* Örneğin 12.250 görsel ve $K=5$ için her epoch veri setinin $\approx 2.450$ görselini (154 adım) işler.
* Her $K$ epochta bir veri kümesinin %100'ü eksiksiz ve sıfır tekrar ile taranır. Her döngü başında veri kümesi yeni bir tohumla karıştırılır.

### 8.7 OOM Geri Alma Döngüsü
MPS "out of memory" hatası yakalanabilir bir istisnadır; yakalandığında micro-batch yarıya indirilip adım yeniden denenir (2 deneme; başarısız deneme sonrası akümülatörler sıfırlanır).

### 8.8 `train.log` Dosyası
Her eğitim çalıştırıldığında konsol çıktısının tamamı (stdout + stderr) aynı anda `runs/<çıktı-klasörü>/train.log` dosyasına yazılır:
* **Append modu** sayesinde epoch-batch/bellek restart'ları tek ve kesintisiz bir log oluşturur.
* `results.csv` (21 sütun metrik) ve `results.png` (6 panel grafik) ile birlikte her koşunun tam denetim kaydıdır.

### 8.9 Doğrulanmış Sonuçlar (16-22 Ekim 2026)
* **20 Sınıflı 12.250 Görsel Testi:** $K=5$ sanal bölüntü, `--model s`, 480p, MPS üzerinde adım düzeyinde kesintisiz devam (Epoch 6 kesintisiz kurtarma) ve sıfır sayfalama ile tam doğrulandı.
* **100 epoch × batch 5, micro model, 3.00 GB tavan (restart'lı):** maksimum adım RAM'i **2.71 GB**; `CRITICAL` = 0, `HALT` = 0; 3.00 GB hiç aşılmadı.
* Kök-neden analizi ve tüm ölçümler: `Planlama/16-EKIM-BELLEK-SORUNU-COZUM-RAPORU.MD`.

> [!NOTE]
> Python kodunda değişiklik yapıldığında testlerden önce mutlaka `pip install -e .` çalıştırın.

---

## 9. C++20 Gerçek Zamanlı Akış Motoru Kullanımı

Saf C++ projelerinizde harici hiçbir Python bağımlılığı olmadan doğrudan C++ API'sini kullanabilirsiniz:

```cpp
#include <stv/stream/triple_buffer.hpp>
#include <stv/stream/stream_capturer.hpp>
#include <stv/stream/overlay_renderer.hpp>
#include <iostream>

using namespace stv::stream;

int main() {
    // 1. Akış Yapılandırması
    StreamConfig cfg;
    cfg.source_type = StreamSourceType::Synthetic; // veya CameraDevice
    cfg.target_width = 640;
    cfg.target_height = 480;
    cfg.target_fps = 60.0;

    StreamCapturer capturer(cfg);
    capturer.start();

    OverlayRenderer renderer;
    StreamFrame frame;

    // 2. Kilitsiz Tüketici Döngüsü (Consumer Loop)
    for (int i = 0; i < 100; ++i) {
        if (capturer.get_latest_frame(frame)) {
            // Çıkarım tensörüne dönüştür: [1, 3, 480, 640]
            auto tensor = frame.to_tensor(1.0f / 255.0f);

            // Bounding box çiz
            DetectionBox box{100.0f, 100.0f, 300.0f, 250.0f, 0.94f, 0, "drone"};
            renderer.draw_box(frame, box, {0, 255, 0}, 2);

            std::cout << "Kare #" << frame.frame_id << " işlendi." << std::endl;
        }
    }

    capturer.stop();
    return 0;
}
```

Derleme komutu:
```bash
clang++ -std=c++20 -O3 -Icore_cpp/include main.cpp build/libstv_core.a -o stv_app
./stv_app
```

---
 
## 15. STV-CV: Yerel Bilgisayarlı Görü Motoru Kullanımı

SpaceTeknopoliVision, harici üçüncü parti kütüphanelere olan bağımlılığı tamamen kaldırarak kendi yerel C++20 ve Python bilgisayarlı görü motoru **STV-CV**'yi (`spaceteknopolivision.cv`) devreye almıştır.

### Örnek Kullanım:
```python
import spaceteknopolivision.cv as stv_cv

# 1. Görüntü Okuma ve Renk Dönüşümü
img = stv_cv.imread("girdi.png")
gray = stv_cv.bgr2gray(img)

# 2. İleri Seviye Köşe Tespiti (2D Taylor-Hessian)
corners = stv_cv.detect_subpixel_corners(gray, max_corners=100)

# 3. Piramitsel Optik Akış Takibi (Lucas-Kanade)
next_img = stv_cv.imread("sonraki.png")
next_pts, status = stv_cv.calc_optical_flow_pyr_lk(img, next_img, corners)

# 4. Kamera Distorsiyonu Düzeltme (Brown-Conrady)
undistorted = stv_cv.undistort_image(img, camera_matrix, dist_coeffs)

# 5. Poisson Dikişsiz Klonlama
blended = stv_cv.blend_poisson_seamless(patch, background, mask, offset=(50, 50))
stv_cv.imwrite("cikti.png", blended)
```

Tüm 16 özelliğin matematiksel modelleri, formülleri ve C++ API detayları için master rehberimize bakın:
👉 **[STV_CV_REHBERI.MD](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/STV_CV_REHBERI.MD)**

---

## 16. Plan 18: Araştırma Rayı, Differentiable CV ve Sürüm Hardening Kullanımı

SpaceTeknopoliVision, üretim modelinin yanı sıra ileri nöral mimarileri ve diferansiyel CV operatörlerini ablasyon kapıları arkasında test etmeye yarayan araştırma komutlarını içerir:

### Araştırma Rayı ve Ablasyon Deneyleri:
```bash
# 1. Sinir ağı mimari ablasyon çalışması (2D RoPE, Linear Attention, Deformable Decoder)
python spaceteknopolivision/cli.py research ablate --architecture linear_rope --dataset sample_data --output artifacts/research_ablation.json

# 2. Türevlenebilir bilgisayarlı görü gradyan doğrulaması (Finite Difference Parity)
python spaceteknopolivision/cli.py research gradcheck --epsilon 1e-6 --output artifacts/gradient_verification.json

# 3. Deney kayıt defteri ve §1938 terfi kapısı değerlendirmesi
python spaceteknopolivision/cli.py research ledger --list
python spaceteknopolivision/cli.py research promote --experiment-id CVAdapter_P2 --target-branch stable
```

### Donanım Profili ve Termal Throttling Simülasyonu:
```bash
# Donanım yetenek tespiti (SIMD, CPU önbellek ve arka uçlar)
python spaceteknopolivision/cli.py hardware detect --output artifacts/hw_capabilities.json

# Termal stres ve adaptif QoS frekans sönümleme testi
python spaceteknopolivision/cli.py hardware thermal --iterations 50 --simulate-throttle
```

---

## 17. Plan 19: Uzamsal Oturum Kaydı, Deterministik Replay ve Denetim

Mekânsal ardışık düzen, gerçek kamera akışlarını veya sentetik sahneleri deterministik olarak kaydeder, doğrular ve sıfır veri kaybı ile yeniden oynatır:

```bash
# 1. Sentetik veya canlı kameradan uzamsal oturum kaydetme
python spaceteknopolivision/cli.py session record \
    --source synthetic \
    --session-id flight_session_001 \
    --output-dir sessions/flight_001 \
    --frames 50 \
    --fps 30.0 \
    --profile balanced \
    --save-raw-frames

# 2. Kaydedilen oturumu deterministik olarak yeniden oynatma
python spaceteknopolivision/cli.py session replay \
    --session-dir sessions/flight_001 \
    --output artifacts/replay_world_state.json

# 3. Oturum bütünlüğünü ve SHA-256 sağlama özetlerini denetleme
python spaceteknopolivision/cli.py session inspect --session-dir sessions/flight_001

# 4. Beklenmedik çökme sonrası yarım kalan oturumu kurtarma
python spaceteknopolivision/cli.py session recover --session-dir sessions/flight_001
```

---

## 18. Mekânsal Algı, Çok Kameralı Takip ve Kalıcı Varlık Belleği

2D tespitleri 3D dünya koordinatlarına yükseltir, çoklu kamera akışlarını izole ederek takip eder ve nesneleri SQLite/in-memory varlık bankasında kalıcı olarak saklar:

```bash
# 1. Tek görselden 3D algı (tespit + maske + derinlik + yüzey normalleri)
python spaceteknopolivision/cli.py session inspect-image \
    --source synthetic \
    --output-json artifacts/perception_result.json \
    --output-overlay artifacts/perception_overlay.png

# 2. Zamansal 2D ByteTrack + Kalman takibi (Stream Isolation)
python spaceteknopolivision/cli.py session track \
    --source synthetic \
    --frames 30 \
    --stream-id 1 \
    --output-json artifacts/tracking_metrics.json

# 3. Kalıcı varlık belleği listeleme ve inceleme
python spaceteknopolivision/cli.py session entity list --db entities.db
python spaceteknopolivision/cli.py session entity inspect --db entities.db --entity-id ENT-0001

# 4. Operatör varlık düzeltmeleri (Rename, Merge, Split)
python spaceteknopolivision/cli.py session entity rename --db entities.db --entity-id ENT-0001 --new-name "satellite_solar_panel"
python spaceteknopolivision/cli.py session entity merge --db entities.db --source ENT-0002 --target ENT-0001 --reason "sensor_reid_match"
python spaceteknopolivision/cli.py session entity split --db entities.db --entity-id ENT-0001 --detach-views desc_004 desc_005 --new-label "debris_fragment"

# 5. Açık küme (Open-Set) bilinmeyen nesne keşfi ve çok açılı kümeleme
python spaceteknopolivision/cli.py session entity discover --db entities.db --image query_crop.png --novelty-threshold 0.40
python spaceteknopolivision/cli.py session entity cluster --db entities.db --max-spatial-dist 0.30
```

---

## 19. Görsel Odometri (VO), Poz Çizgesi SLAM ve 3D Dünya Görselleştiricisi

Kamera hareketinden $SE(3)$ yörüngesi türetir, döngü kapatma (loop closure) ile haritayı optimize eder ve çok panelli 3D görselleştirici ile sahneleri sunar:

```bash
# 1. Görsel odometri ile yörünge çıkarma ve SLAM doğrulama
python spaceteknopolivision/cli.py session slam \
    --session-dir sessions/flight_001 \
    --output-dir artifacts/slam_out

# 2. 3D Çok Panelli Dünya Görselleştiricisini çalıştırma
python spaceteknopolivision/cli.py session viewer \
    --session-dir sessions/flight_001 \
    --output artifacts/spatial_viewer.png
```

---

## 20. Mekânsal Vektör Belleği, Vision-RAG ve Aktif Öğrenme

Mekânsal sahne elemanlarını HNSW vektör indeksinde saklar ve kanıt tabanlı multimodal görsel soru-cevap yürütür:

```bash
# 1. Mekânsal V-RAG bilgi bankasına sahne indeksleme
python spaceteknopolivision/cli.py session rag \
    --query "solar_panel" \
    --top-k 5

# 2. Aktif öğrenme adayı kuyruğu denetimi
python spaceteknopolivision/cli.py session learning \
    --action queue-status
```

---

## 21. Fizik-Farkındalıklı Sahne Muhakemesi, Emniyet ve Robotik SIL Köprüsü

3D nesnelerin fiziksel destek ilişkilerini, devrilme risklerini ve robotik seyir emniyetini denetler:

```bash
# 1. Fizik-farkındalıklı sahne destek ve kararlılık analizi
python spaceteknopolivision/cli.py session physics \
    --check-support \
    --output artifacts/physics_report.json

# 2. Robotik Ara Yazılım Köprüsü (Non-Actuating) ve SIL Simülasyonu
python spaceteknopolivision/cli.py session nav \
    --action status

# 3. Prosedürel Labirent Simülasyonu ve Derinlik Gürültü Modeli
python spaceteknopolivision/cli.py session sim \
    --action generate \
    --output artifacts/sim_scene.json
```

---

## 22. Heterojen Çizelgeleme, Güvenilirlik/Gizlilik ve Operatör Web Konsolu

Termal bütçeye göre işlemci dağıtımı yapar, loglardaki kişisel verileri (PII) maskeler ve hava boşluklu teşhis paketleri üretir:

```bash
# 1. Heterojen çizelgeleyici gecikme ve bellek optimizasyonu
python spaceteknopolivision/cli.py session perf \
    --profile edge_low_power

# 2. Güvenilirlik, PII log redaksiyonu ve SPDX SBOM denetimi
python spaceteknopolivision/cli.py session reliability \
    --action sbom-scan

# 3. Operatör Hızlı Başlangıç Sihirbazı (Onboarding)
python spaceteknopolivision/cli.py session operator onboard --profile robotics_rgbd

# 4. Kamera kalibrasyon sıhhati denetimi
python spaceteknopolivision/cli.py session operator check-calib --width 640 --height 480 --fx 525.0 --fy 525.0

# 5. PII-Arındırılmış Teşhis Paketi (Diagnostic Bundle .zip) Üretimi
python spaceteknopolivision/cli.py session operator diag-bundle --output artifacts/diagnostic_bundle.zip

# 6. Yerel HTML5 Operatör Web Konsolunu Başlatma
python spaceteknopolivision/cli.py session operator ui --port 8080
```

---

## 23. Mekânsal Yayın Kapıları ve Kademeli Yayılım Denetimi

10 Mekânsal Yayın Kapısını denetler, sürümleri aşamalandırır (`EXPERIMENTAL` $\to$ `BETA_CONTROLLED` $\to$ `STABLE_RELEASE`) ve kriptografik yayın manifestosu üretir:

```bash
# 1. Tüm 10 Mekânsal Yayın Kapısını (G1-G10) Denetleme
python spaceteknopolivision/cli.py session release gates

# 2. Belirli bir kapıyı bağımsız sorgulama (örn. GATE_SAFETY)
python spaceteknopolivision/cli.py session release eval-gate --gate GATE_SAFETY

# 3. Kademeli yayılım terfi kontrolü (STABLE_RELEASE için uygunluk)
python spaceteknopolivision/cli.py session release rollout-check --target-stage STABLE_RELEASE

# 4. Kriptografik Mekânsal Yayın Manifestosu üretme ve imza doğrulama
python spaceteknopolivision/cli.py session release manifest \
    --version v1.0.0-spatial-rc1 \
    --stage STABLE_RELEASE \
    --output artifacts/spatial_release_manifest.json

# İmzayı doğrulama:
python spaceteknopolivision/cli.py session release manifest --verify artifacts/spatial_release_manifest.json
```

---

## 24. Python Mekânsal SDK Kullanım Örneği

Tüm mekânsal zekâ ardışık düzeni doğrudan Python SDK üzerinden çağrılabilir:

```python
import numpy as np
from spaceteknopolivision.spatial import (
    SpatialSession,
    SpatialSessionConfig,
    CalibrationChecker,
    SpatialReleaseGateEvaluator,
    SpatialRolloutGovernor,
    SpatialReleaseManifestGenerator,
    RolloutStage,
)

# 1. Kamera Kalibrasyonunu Doğrulama
calib_report = CalibrationChecker.check_intrinsics(
    width=640, height=480, fx=525.0, fy=525.0, cx=320.0, cy=240.0
)
assert calib_report.is_valid, f"Kalibrasyon hatası: {calib_report.remediation_action}"

# 2. Mekânsal Oturum Başlatma ve Kare İşleme
config = SpatialSessionConfig(profile="balanced", max_buffer_frames=100)
session = SpatialSession(config=config)
session.start()

# Sentetik RGB-D kare gönderimi
rgb_frame = np.zeros((480, 640, 3), dtype=np.uint8)
depth_frame = np.ones((480, 640), dtype=np.float32) * 2.5
session.push_frame(rgb_frame, depth_frame=depth_frame)

# 3. Dünya Durumu (WorldState) ve Varlık Belleği
world = session.get_world_state()
print(f"Takip Edilen Varlık Sayısı: {len(world.entities)}")
session.stop()

# 4. 10 Mekânsal Yayın Kapısının Doğrulanması ve Sürüm Manifestosu
evaluator = SpatialReleaseGateEvaluator()
results = evaluator.evaluate_all()
assert evaluator.all_passed(), "Tüm kapılar geçilemedi!"

governor = SpatialRolloutGovernor()
eligibility = governor.check_eligibility(evaluator, RolloutStage.STABLE_RELEASE)
print(f"Yayılım Durumu: {eligibility.target_stage.value} -> Uygun: {eligibility.eligible}")

manifest_gen = SpatialReleaseManifestGenerator()
manifest = manifest_gen.generate_manifest(
    release_version="v1.0.0-spatial-rc1",
    rollout_stage=RolloutStage.STABLE_RELEASE,
    evaluator=evaluator,
)
manifest_gen.save_manifest(manifest, "spatial_release_manifest.json")
print(f"Kriptografik İmza: {manifest.manifest_signature}")
```

---

## 11. MASTER PLAN 2026: TİCARİ SÜRÜM GELİŞTİRİCİ KOD ŞABLONLARI (§5)

### 11.1 Şablon 1: Nesne Tespiti ve Görsel Çıkarım (§5.1)
```python
from spaceteknopolivision.sdk import STVModel
import numpy as np

# Modeli otomatik cihaz tespiti ile yükleme
model = STVModel.load("stv-nano")

# Sentetik veya gerçek kare çıkarımı
frame = np.zeros((640, 640, 3), dtype=np.uint8)
result = model.predict(frame, conf_threshold=0.50)

# Birleşik sonuç API'si (STVResult)
print(f"Tespit Edilen Nesne Sayısı: {len(result.detections)}")
for det in result.detections:
    print(f"Sınıf: {det.class_name}, Güven: {det.confidence:.2f}, Kutu: {det.box_xyxy}")

# Dışa aktarım (JSON / COCO / STV-Txt)
json_payload = result.to_json()
```

### 11.2 Şablon 2: Örnek Segmentasyonu ve Maske Görselleştirme (§5.2)
```python
from spaceteknopolivision.sdk import STVModel
from spaceteknopolivision.visualization import OverlayRenderer

model = STVModel.load("stv-seg-micro")
frame = np.zeros((480, 640, 3), dtype=np.uint8)
result = model.predict_segmentation(frame, conf_threshold=0.45)

# Maske kaplamasını yerel C++ motoruyla çizdirme
renderer = OverlayRenderer()
annotated = renderer.render_masks(frame, result.segmentations)
```

### 11.3 Şablon 3: Çoklu Nesne Takibi ve Varlık Belleği (§5.3)
```python
from spaceteknopolivision.spatial import SpatialSession, SpatialSessionConfig
import numpy as np

config = SpatialSessionConfig(profile="balanced", max_buffer_frames=50)
session = SpatialSession(config=config)
session.start()

# Sıralı video kareleri gönderme
for frame_idx in range(10):
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.ones((480, 640), dtype=np.float32) * 2.0
    session.push_frame(rgb, depth_frame=depth, frame_id=frame_idx)

# Kalıcı varlık belleğini (EntityStore) sorgulama
world = session.get_world_state()
for entity_id, entity in world.entities.items():
    print(f"Varlık ID: {entity_id}, Poz: {entity.position_3d}, Varlık Skoru: {entity.persistence_score:.2f}")

session.stop()
```

### 11.4 Şablon 4: Çoklu Model Hattı (Multi-Model Pipeline YAML) (§5.4)
```yaml
pipeline:
  name: "surveillance_drone_pipeline"
  device: "mps"  # or "cuda", "cpu"
  models:
    - name: "detector"
      model_id: "stv-nano"
      task: "detection"
      conf: 0.50
    - name: "segmenter"
      model_id: "stv-seg-micro"
      task: "segmentation"
      conf: 0.45
    - name: "tracker"
      model_id: "stv-track-spatial"
      task: "spatial_tracking"
  routing:
    - from: "detector.boxes"
      to: "tracker.detections"
```

### 11.5 Şablon 5: STVClient ile Canlı Akışa Abone Olma (§5.5)
```python
from spaceteknopolivision.client import STVClient

# Capture Server'a bağlanma
client = STVClient(host="127.0.0.1", port=8554)
client.connect()

def on_frame_received(frame_data):
    frame_id = frame_data["frame_id"]
    detections = frame_data["detections"]
    print(f"Kare #{frame_id} alındı, Nesne Sayısı: {len(detections)}")

# Akışa abone olma
client.subscribe(stream_name="drone_camera_0", callback=on_frame_received)
```

### 11.6 Şablon 6: Kaynak Limitli Worker Başlatma (§5.6)
```python
from spaceteknopolivision.runtime.governor import ResourceGovernor
from spaceteknopolivision.runtime.worker import InferenceWorkerPool

# CPU çekirdek kısıtı ve %80 GPU tavanı ile governor yapılandırma
governor = ResourceGovernor(max_cpu_threads=4, max_gpu_memory_pct=0.80)
pool = InferenceWorkerPool(num_workers=4, governor=governor)
pool.start()

# Batch çıkarım görevi gönderme
future = pool.submit_task("stv-nano", frame)
result = future.result(timeout=1.0)
pool.shutdown()
```

### 11.7 Şablon 7: Çoklu GPU ve Kesinti Sonrası Devam Etme (Resume Training) (§5.7)
```bash
# 1. Çoklu GPU ile DDP eğitimi başlatma
python -m torch.distributed.run --nproc_per_node=2 tools/train_multi_device.py \
    --data data/dataset.yaml \
    --model nano \
    --epochs 50 \
    --batch 32

# 2. Beklenmedik kesinti sonrası son kontrol noktasından devam etme
stv train --data data/dataset.yaml --model nano --resume runs/train/last.pt
```

### 11.8 Şablon 8: Python ile MCP Sunucusunu Test Etme (JSON-RPC) (§5.8)
```python
import json
import subprocess

# MCP sunucusunu stdio modunda başlatma
proc = subprocess.Popen(
    ["python", "-m", "spaceteknopolivision.mcp.server"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

# JSON-RPC tools/list sorgusu
request = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {}
}

stdout, _ = proc.communicate(input=json.dumps(request) + "\n")
response = json.loads(stdout)
print("Kullanılabilir MCP Araçları:", [t["name"] for t in response["result"]["tools"]])
```

### 11.9 Şablon 9: Model Geriye Alma (Rollback) ve Güvenli Sürüm Düşürme
```python
from spaceteknopolivision.release import RollbackManager

rb_mgr = RollbackManager()
# Regresyon durumunda anında onaylı v1.0.0 sürümüne geri dönme
receipt = rb_mgr.execute_rollback(target_version="1.0.0")
print(f"Rollback Durumu: {receipt.status}, Mesaj: {receipt.message}")
```

---

## 12. PLANLAMA-21: TEMPORAL & SPATIAL MEMORY GELİŞTİRİCİ KOD ŞABLONLARI

### 12.1 Şablon 10: FrameContext ve Monotonik Zaman Doğrulaması
```python
from spaceteknopolivision.contracts import FrameContext, validate_monotonic_time
import time

# Akış çerçeve bağlamı (FrameContext)
frame_ctx = FrameContext(
    stream_id="cam_drone_01",
    session_id="session_mission_2026",
    sequence=1,
    timestamp_ns=time.time_ns(),
    width=640,
    height=640,
    model_fingerprint="stv-nano-fp16-sha256",
    preprocess_fingerprint="letterbox-rgb8",
)
assert frame_ctx.is_valid(), "Geçersiz kare bağlamı!"

# Monotonik zaman denetimi (negatif zaman sıçraması engelleme)
t_prev = frame_ctx.timestamp_ns
t_next = time.time_ns()
validate_monotonic_time(t_prev, t_next)
```

### 12.2 Şablon 11: TFC Tensör Bellek Boyutu ve Boyut Kestirimi
```python
from spaceteknopolivision.contracts import estimate_feature_bytes

# 2 özellik haritası, batch 1, 256 kanal, 80x80 boyut, FP16 (2 bayt)
feature_bytes = estimate_feature_bytes(
    count=2, batch=1, channels=256, height=80, width=80, bytes_per_elem=2
)
print(f"Önbellek Tensör Boyutu: {feature_bytes:,} bayt ({feature_bytes / (1024**2):.2f} MiB)")
# Beklenen: 6,553,600 bayt (~6.25 MiB)
```

### 12.3 Şablon 12: 3B Homojen Dönüşüm ($SE(3)$) ve Dürüst Derinlik
```python
from spaceteknopolivision.contracts import TemporalTransform3D, Point3D, validate_spatial_depth

# Kamera optik çerçevesinden harita çerçevesine dönüşüm
tf = TemporalTransform3D(
    target_frame="map_frame",
    source_frame="camera_optical_frame",
    timestamp_ns=time.time_ns(),
    matrix=(
        1.0, 0.0, 0.0, 2.0,   # tx = 2.0 m
        0.0, 1.0, 0.0, -1.0,  # ty = -1.0 m
        0.0, 0.0, 1.0, 5.0,   # tz = 5.0 m
        0.0, 0.0, 0.0, 1.0
    )
)

point_cam = Point3D(x=0.5, y=0.2, z=3.0, frame_id="camera_optical_frame")
point_map = tf.transform_point(point_cam)
print(f"Harita Pozu: X={point_map.x:.2f}, Y={point_map.y:.2f}, Z={point_map.z:.2f}")

# Kalibrasyonsuz derinlik denetimi (Honest Boundary)
validate_spatial_depth(has_calibration=False, tags=["raw_pixels", "UNSCALED_RELATIVE"])
```

### 12.4 Şablon 13: Referans Baseline Benchmark Çalıştırma
```bash
# Önbellek kapalı (cache-off) referans gecikme ve doğruluk ölçümü
python tools/benchmark_temporal_memory_baseline.py
# Çıktı: artifacts/verification/temporal_memory_baseline.json
```

---

## 13. PLANLAMA-21: FAZ 2 ÇEKİRDEK BELLEK MOTORU KULLANIMI

### 13.1 Şablon 14: Modern C++20 Seviyesinde MemoryCoordinator Kullanımı
```cpp
#include "stv/stv.hpp"
#include <iostream>

using namespace stv::memory;

int main() {
    MemoryBudgetConfig budget;
    budget.max_total_memory_mb = 512;
    budget.tfc_budget_mb = 256;
    budget.tsc_max_tracks = 512;
    budget.ambiguity_margin = 0.08;

    auto persist = std::make_shared<JsonlPersistenceAdapter>("out/spatial_entities.jsonl");
    MemoryCoordinator coordinator(budget, persist);

    FrameContext frame;
    frame.stream_id = "cam_front";
    frame.sequence = 1;
    frame.timestamp_ns = 1700000000000000LL;
    frame.width = 640;
    frame.height = 480;

    std::vector<Box2D> detections = { Box2D{100.0, 150.0, 50.0, 80.0} };
    coordinator.process_frame(frame, detections);

    auto tel = coordinator.telemetry();
    std::cout << "Aktif İz Sayısı: " << tel.stv_tsc_active_tracks << std::endl;
    std::cout << "Tüketilen Bellek: " << tel.stv_tfc_bytes / (1024 * 1024) << " MiB" << std::endl;
    return 0;
}
```

### 13.2 Şablon 15: Python STVPipeline ile Faz 2 Bellek Entegrasyonu
```python
import numpy as np
from spaceteknopolivision import STVEngine, PipelineConfig, STVPipeline, MemoryConfig

engine = STVEngine()
config = PipelineConfig(
    tasks=["detect"],
    robotic_ai=True,
    memory_config=MemoryConfig(
        temporal_feature_cache=False,  # Varsayılan güvenli kapalı
        temporal_state_cache=True,     # 2B iz ve Kalman açık
        spatial_entity_memory=True,    # 3B varlık ve dönüşüm açık
        max_memory_mb=512,
        ambiguity_margin=0.08,
        persistence_path="out/spatial_entities.jsonl",
    ),
)

with STVPipeline(engine, config) as pipeline:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    result = pipeline.infer(frame)
    
    # Zamansal kare bağlamı ve telemetri
    print(f"Kare Sıra No: {result.frame_context.sequence}")
    print(f"Zaman Damgası: {result.frame_context.timestamp_ns}")
    
    tel = pipeline.memory_coordinator.telemetry_report()
    print(f"Aktif İzler: {tel['stv_tsc_active_tracks']}")
    print(f"Mekânsal Varlıklar: {tel['stv_spatial_entities']}")
```

### 13.3 Şablon 16: Kalıcı Varlık Belleğini JSONL Üzerinden İnceleme
```python
from spaceteknopolivision.memory import JsonlPersistenceAdapter

adapter = JsonlPersistenceAdapter("out/spatial_entities.jsonl")
records = adapter.load_all()

for r in records:
    print(f"Varlık: {r.entity_id} | Sınıf: {r.class_label} | Skor: {r.detector_score:.2f}")
    if r.position:
        print(f"  -> 3B Pozisyon (Çerçeve: {r.position.frame_id}): ({r.position.x:.2f}, {r.position.y:.2f}, {r.position.z:.2f})")
    if r.association_ambiguous:
        print("  [!] Dikkat: Eşleşme belirsizliği bayrağı aktif!")
```

### 13.4 Şablon 17: Faz 2 Mikro-Benchmark Çalıştırma
```bash
# Referans vs Faz 2 (TSC + Spatial) karşılaştırma mikro-başarım testi
python tools/benchmark_phase2_microbenchmark.py
# Çıktı Raporu: artifacts/verification/phase2_microbenchmark_report.json
```

---

## 14. PLANLAMA-21: FAZ 3 İLK MVP KULLANIM VE DOĞRULAMA KILAVUZU (§6 FAZ 3 & §9)

### 14.1 Şablon 18: CLI Çıkarımında Zamansal ve Mekânsal Bellek Kullanımı
CLI üzerinden tekil görüntü veya dizin çıkarımı yaparken zamansal/mekânsal bellek motorunu çalıştırma:

```bash
# Bellek katmanını devre dışı bırakarak çalıştırma (Referans Baseline modu)
python spaceteknopolivision/cli.py infer \
    --model checkpoints/best_model.pt \
    --source data/samples/test_img.ppm \
    --memory-mode off \
    --output runs/predict/out_baseline.ppm

# TSC (İz Takibi) ve Spatial (3B Mekânsal Varlık) aktif, TFC kapalı (Önerilen MVP Modu)
python spaceteknopolivision/cli.py infer \
    --model checkpoints/best_model.pt \
    --source data/samples/test_img.ppm \
    --temporal-state-cache \
    --spatial-memory \
    --cache-budget-mb 512 \
    --output runs/predict/out_memory.ppm

# TFC (Özellik Önbelleği) ile çalıştırma denemesi (Uyumsuz modelde güvenli fallback yapar)
python spaceteknopolivision/cli.py infer \
    --model checkpoints/best_model.pt \
    --source data/samples/test_img.ppm \
    --temporal-feature-cache \
    --output runs/predict/out_tfc.ppm
```

### 14.2 Şablon 19: Akış (Stream) Çıkarımında Bellek ve Telemetri Yönetimi
Kamera veya video akışında bellek telemetrisi ve JSONL yapısal sonuç kaydı:

```bash
# Video akışında bellek telemetrisi ve sonuç demeti dışa aktarımı
python spaceteknopolivision/cli.py stream \
    --model checkpoints/best_model.pt \
    --source data/samples/test_video.mp4 \
    --temporal-state-cache \
    --spatial-memory \
    --cache-budget-mb 256 \
    --memory-telemetry runs/stream/telemetry.json \
    --result-output runs/stream/stream_results.jsonl
```

### 14.3 Şablon 20: 10 Kabul Kapısı Doğrulama Aracını Çalıştırma
Faz 3 MVP yayın öncesi tüm kabul kapılarını (Gate 3.1 – 3.10) denetleyen resmi test aracının çalıştırılması:

```bash
# Faz 3 MVP resmi doğrulama aracını çalıştır
python tools/verify_phase3_mvp_gates.py

# Üretilen Doğrulama Raporları:
# 1. artifacts/verification/phase3_mvp_verification_report.json
# 2. artifacts/verification/phase3_mvp_release_manifest.json
```

### 14.4 Şablon 21: Çıktı ve Telemetri Analizi
Dışa aktarılan `telemetry.json` ve `results.jsonl` dosyalarını Python ile okuma:

```python
import json

# 1. Telemetri Sayaçlarını İncele
with open("runs/predict/telemetry.json", "r", encoding="utf-8") as f:
    tel = json.load(f)
print(f"TFC İsabet: {tel['stv_tfc_hit_total']} | TFC Iska: {tel['stv_tfc_miss_total']}")
print(f"Aktif İzler: {tel['stv_tsc_active_tracks']} | Varlıklar: {tel['stv_spatial_entities']}")
print(f"Tüketilen Bellek: {tel['stv_memory_bytes_total'] / (1024 * 1024):.2f} MB")

# 2. Sonuç Demetlerini Satır Satır İncele (JSONL)
with open("runs/predict/results.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        ctx = rec["frame_context"]
        print(f"Kare #{ctx['sequence']} ({ctx['width']}x{ctx['height']}) -> Tespit Sayısı: {len(rec['detections'])}")
```

---

## 15. 20 SINIFLI GÜNLÜK HAYAT MODEL EĞİTİMİ VE ÇOK ALANLI SAHA DAĞITIMI

### 15.1 20 Sınıflı Günlük Hayat Ontolojisi
Sistemde tanımlanan ve eğitime hazır 20 günlük hayat sınıfı:
```text
0: insan       1: araba      2: kedi         3: kopek       4: elma
5: armut       6: agac       7: ev           8: telefon     9: bilgisayar
10: bisiklet   11: motosiklet 12: otobus     13: masa       14: sandalye
15: bardak     16: sise      17: kitap       18: canta      19: kapi
```

### 15.2 Şablon 22: 20 Sınıflı Veri Seti Oluşturma ve Doğrulama
Hazır sentetik veya gerçek 20 sınıflı veri setini tek komutla oluşturma:
```bash
# 20 sınıflı sentetik eğitim, doğrulama ve test veri kümesi oluştur
python tools/generate_20class_dataset.py \
    --output datasets/custom_20class \
    --num-train 100 \
    --num-val 20 \
    --num-test 10 \
    --imgsz 640

# Oluşan data.yaml yapısını incele
cat datasets/custom_20class/data.yaml
```

### 15.3 Negatif Öğrenme (Background / Hard-Negative) Rehberi

#### A. Negatif Öğrenme Neden Hayatidir?
Sadece pozitif nesnelerin (araba, insan, kedi vb.) bulunduğu görsellerle eğitim yapıldığında model, boş bir duvarı, asfalt lekesini, ağaç gölgesini veya alakasız bir dokuyu "araba" veya "köpek" sanabilir (**Yanlış Pozitif / False Positive / Hayalet Nesne**).
Negatif öğrenme; modele **"Bak bu görüntüde 20 sınıftan hiçbiri yok, burası tamamen arka plandır, hiçbir şey tespit etme!"** demektir.

#### B. Negatif Örnek Veri Setine Nasıl Eklenir? (0-Bayt Kuralı)
STV ve normalized-box standardında bir negatif örnek şu şekilde eklenir:
1. `images/train/` klasörüne nesne içermeyen bir görüntü koyun:
   `images/train/arka_plan_orman_01.jpg`
2. `labels/train/` klasörüne aynı isimle **TAMAMEN BOŞ (0 baytlık)** bir metin dosyası açın:
   `labels/train/arka_plan_orman_01.txt` *(İçinde hiçbir şey yazmamalıdır)*
3. STV'nin `DualDataset` veri yükleyicisi, etiketi 0 bayt olan veya etiketi bulunmayan görselleri otomatik olarak `is_negative = True` bayrağıyla işaretler ve `NegativeAwareSTVLoss` motoruna yönlendirir.

```text
datasets/custom_20class/
├── images/
│   ├── train/
│   │   ├── train_0001.jpg      <- Pozitif (İçinde insan/araba var)
│   │   └── bg_orman_001.jpg    <- NEGATİF (Sadece doğa/arka plan)
└── labels/
    ├── train/
        ├── train_0001.txt      <- 0 0.5 0.5 0.2 0.3 (Pozitif etiket)
        └── bg_orman_001.txt    <- 0 BAYT BOŞ DOSYA (Negatif etiket)
```

#### C. İdeal Negatif Örnek Oranı
- **Önerilen Oran:** Toplam veri setinin **%10 ile %20'si** arasında negatif arka plan olmalıdır (Örn: 1000 pozitif fotoğrafa karşılık 100–150 boş arka plan fotoğrafı).
- Aşırı negatif eklemek (%50+) modelin tembelleşmesine (recall düşüşüne) neden olabilir; %10 ideal dengedir.

#### D. CLI'da Negatif Öğrenme Parametresi (`--neg-ratio`)
Eğitim komutuna `--neg-ratio` bayrağı eklenerek veri setindeki negatif örnek hedef oranı kilitlenir:
```bash
python spaceteknopolivision/cli.py train \
    --data datasets/custom_20class/data.yaml \
    --model s \
    --epochs 50 \
    --batch 8 \
    --imgsz 640 \
    --neg-ratio 0.10 \
    --device auto \
    --output runs/train/my_20class_run
```

#### E. Videolardan Otomatik Negatif Madenciliği (`HardNegativeVideoMiner`)
Elinizde boş sahne videoları varsa, STV video madencisi ile yüksek entropili (bulanık olmayan) negatifleri otomatik ayıklayabilirsiniz:
```bash
python -m stv_net.cli extract-frames \
    --video-dir data/raw_background_videos \
    --output-dir datasets/custom_20class/negatives \
    --mine-negatives \
    --min-laplacian 100.0
# Bu komut arka plan karelerini çıkarır ve otomatik 0-baytlık .txt etiketlerini oluşturur.
```

### 15.4 Şablon 23: 20 Sınıflı Tam Model Eğitimi (`stv train`)
Yeni 20 sınıfı SVD transfer öğrenme veya sıfırdan eğitme:
```bash
# 1. Standart Eğitim (Nano veya Small omurga)
python spaceteknopolivision/cli.py train \
    --data datasets/custom_20class/data.yaml \
    --model s \
    --epochs 50 \
    --batch 8 \
    --imgsz 640 \
    --device auto \
    --lr 0.0002 \
    --max-memory 4.0 \
    --output runs/train/my_20class_run

# 2. Önceden Eğitilmiş Ağırlıklardan SVD Morfolojik Transfer Eğitimi
python spaceteknopolivision/cli.py train \
    --data datasets/custom_20class/data.yaml \
    --model s \
    --svd checkpoints/best_model.pt \
    --epochs 30 \
    --batch 8 \
    --lr 0.0001 \
    --output runs/train/svd_transfer_run
```

### 15.4 Şablon 24: Robotik Çıkarım ve 6-DoF Poz Kestirimi
Eğitilen model ile robotik algılama ve poz çıkarma:
```bash
# Robotik AI modu: REP-103 kamera optik koordinat çerçevesi ve 3B mesafe kapısı
python spaceteknopolivision/cli.py infer \
    --model runs/train/my_20class_run/best_model.pt \
    --source data/samples/test_img.ppm \
    --robotic-ai \
    --output runs/predict/robotics_out.ppm

# PnP 6-DoF Kamera/Nesne Poz Kestirimi
python spaceteknopolivision/cli.py pnp \
    --image data/samples/test_img.ppm \
    --points3d data/samples/pts3d.json \
    --points2d data/samples/pts2d.json \
    --fx 800.0 --fy 800.0 --cx 320.0 --cy 240.0
```

### 15.5 Şablon 25: Akış Bellek Takibi ve Dağıtık Hub Yayını
Canlı kamera veya video akışında zamansal iz takibi (TSC) ve ağ yayını:
```bash
# 1. Gerçek Zamanlı Akış Çıkarımı ve JSONL / Telemetri Kaydı
python spaceteknopolivision/cli.py stream \
    --model runs/train/my_20class_run/best_model.pt \
    --source 0 \
    --temporal-state-cache \
    --spatial-memory \
    --memory-telemetry runs/stream/telemetry.json \
    --result-output runs/stream/results.jsonl

# 2. Capture Server Hub (Tek kamera donanımı, çoklu istemci)
python spaceteknopolivision/cli.py server \
    --source camera:0 \
    --port 8765 \
    --fps 30.0

# 3. İstemci Abonesi (Farklı makineden veya süreçten bağlanma)
python spaceteknopolivision/cli.py client \
    --server http://127.0.0.1:8765 \
    --subscribe frames,results
```

### 15.6 Şablon 26: STVNet v3 MVP Kurulumu, `distill_teacher` Bilgi Damıtmalı Eğitim ve ONNX Edge Dağıtımı

#### `distill_teacher` (`--distill-teacher`) Özelliği Nedir ve Neden Kritik?
- **Sıfır Çıkarım Maliyetli Doğruluk Sıçraması:** Büyük bir öğretmen modelin (`medium_v3` veya `small_v3`) Neck özellik haritalarını (`CWD`, $\tau=4.0$) ve `o2m/o2o` kutu/sınıf dağılımlarını (`DFL` + kalite-ağırlıklı logit) küçük öğrenci modele (`small_v3` veya `nano_v3`) aktarır.
- **Sıfır Model Şişmesi:** Kanal eşleştirme adaptörleri yalnızca kayıp fonksiyonunda (`STVNetV3DistillLoss`) tutulduğu için dışa aktarılan `.stvm` ve `.onnx` dosyalarına tek bir ekstra parametre bile eklenmez (`Nano v3` `1.36 MB` INT8 boyutunu korur).
- **Önerilen Zincir:** Önce öğretmen modeli (`small_v3`) sıfırdan eğitin, ardından oluşan `runs/stv_small_v3_mvp/best_model.pt` dosyasını `--distill-teacher` parametresine vererek `nano_v3` Edge modelini eğitin (`.pt` uzantılı öğretmen hem `o2m` hem `o2o` dallarını damıttığı için `.stvm`'ye göre daha zengin sinyal üretir).

```bash
# 1. MVP Tam Kurulum (ONNX + Edge + Test araçlarıyla):
pip install -e ".[onnx,edge,dev]"

# 2. Adım 1 — Birleştirilmiş STVNet-Small v3 MVP Öğretmen Eğitimi (%100 Sıfırdan):
stv train --data ../Raspberry-2-v3-clean/data.yaml --model small_v3 --epochs 300 --imgsz 1024 --batch 16 --output ../runs/stv_small_v3_mvp

# 3. Adım 2 — STVNet-Nano v3 + Öğretmen Bilgi Damıtma (distill_teacher ile):
stv train --data ../Raspberry-2-v3-clean/data.yaml --model nano_v3 --distill-teacher ../runs/stv_small_v3_mvp/best_model.pt --epochs 300 --imgsz 1024 --batch 16 --output ../runs/stv_nano_v3_mvp

# 4. ONNX FP32 + INT8 Edge Dışa Aktarım ve 2x2 Karolu Uzaktan Sayım Çıkarımı:
stv export --weights ../runs/stv_small_v3_mvp/best_model.stvm --output ../runs/stv_small_v3_mvp/model_640.onnx --format onnx --imgsz 640 --int8
stv predict --model ../runs/stv_small_v3_mvp/model_640_int8.onnx --source test.jpg --output runs/predict/edge_out.png
stv predict --model ../runs/stv_small_v3_mvp/best_model.stvm --source tarla.jpg --tile-2x2 --conf 0.30 --output runs/predict/tiled_out.png
```

---

## Sonuç
SpaceTeknopoliVision projesi tasarlanan tüm mimari hedeflerini, 16 çekirdekli STV-CV yerel görü motorunu, doğrulama testlerini, Planlama-21 Faz 1 sözleşmelerini, Faz 2 C++ ve Python çekirdek bellek motorlarını, Faz 3 MVP entegrasyonunu, 20 sınıflı günlük hayat model eğitimi hattını ve çok alanlı (robotik, uzay, uç cihaz, dağıtık ağ) saha dağıtım arayüzünü %100 oranında tamamlamıştır. Proje hem saf C++20 gömülü sistemlerde hem de modern Python/PyTorch aviyonik ve sunucu altyapılarında tam performansla çalışmaya hazırdır.

