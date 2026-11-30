# SpaceTeknopoliVision (STV) — 20 Sınıflı Veri Seti ve Model Eğitimi Rehberi

Bu belge, SpaceTeknopoliVision mimarisi için hazırlanan 20 sınıflı nesne tespiti veri setinin yapısını, negatif arka plan öğrenme prensiplerini, veri zenginleştirme adımlarını ve model eğitimi araçlarının kullanımını detaylandırmaktadır.

---

## 1. 20 Sınıflı STV Ontolojisi

Modelimiz günlük hayatta, robotik sistemlerde, otonom seyir ve akıllı görüş alanlarında en sık karşılaşılan 20 temel sınıf üzerinde eğitilmek üzere yapılandırılmıştır:

| Sınıf ID | Sınıf Adı | Kategori | Açıklama |
| :---: | :--- | :--- | :--- |
| **0** | `insan` | Canlı & Aktör | Yayalar, çalışanlar, operatörler |
| **1** | `araba` | Mobilite & Araç | Binek araçlar, otomobiller |
| **2** | `kedi` | Canlı & Evcil | Ev ve sokak kedileri |
| **3** | `kopek` | Canlı & Evcil | Ev ve sokak köpekleri |
| **4** | `elma` | Tarım & Gıda | Elma meyvesi |
| **5** | `armut` | Tarım & Gıda | Armut meyvesi |
| **6** | `agac` | Çevre & Doğa | Ağaçlar, bitki örtüsü gövdeleri |
| **7** | `ev` | Yapı & Çevre | Binalar, evler, mimari yapılar |
| **8** | `telefon` | Teknoloji & Ofis | Akıllı telefonlar, el cihazları |
| **9** | `bilgisayar` | Teknoloji & Ofis | Dizüstü ve masaüstü bilgisayarlar, monitörler |
| **10** | `bisiklet` | Mobilite & Araç | Bisikletler |
| **11** | `motosiklet` | Mobilite & Araç | Motosikletler, scooterlar |
| **12** | `otobus` | Mobilite & Araç | Toplu taşıma otobüsleri |
| **13** | `masa` | İç Mekan & Mobilya | Çalışma masaları, yemek masaları |
| **14** | `sandalye` | İç Mekan & Mobilya | Sandalyeler, koltuklar |
| **15** | `bardak` | İç Mekan & Nesne | Su ve kahve bardakları, kupalar |
| **16** | `sise` | İç Mekan & Nesne | Cam ve plastik şişeler |
| **17** | `kitap` | Eğitim & Ofis | Kitaplar, defterler |
| **18** | `canta` | Kişisel & Eşya | Sırt çantaları, el çantaları |
| **19** | `kapi` | Yapı & İç Mekan | İç ve dış kapılar, geçitler |

---

## 2. Negatif Öğrenme (Negative Learning / Background Suppression)

Nesne tespiti modellerinde yalnızca hedef nesnelerin bulunduğu görsellerle eğitim yapıldığında, model hedef nesneye hafifçe benzeyen karmaşık arka planları (boş duvarlar, desenli zeminler, gökyüzü, yol dokuları) yanlış pozitif (False Positive) olarak tespit etme eğilimi gösterir.

### STV Negatif Öğrenme Standardı:
1. **0-Byte Boş Etiket Dosyası:**
   - Negatif görseller için (içinde hiçbir hedef sınıf bulunmayan saf arka plan, manzara, gürültülü doku görselleri) oluşturulan `.txt` etiket dosyaları **tamamen boş (0 bayt)** tutulur.
2. **Kayıp Fonksiyonu Davranışı (`NegativeAwareSTVLoss`):**
   - Model boş etiketli bir görselde herhangi bir sınıfa ait kutu tahmini yaptığında, pozitif kutu eşleştirmesi bulunamadığı için arka plan baskılama cezası (background loss penalty) uygulanır.
   - Bu sayede model gerçek dünya ortamlarında "nesne olmayan yerde nesne uydurmama" kabiliyeti kazanır.
3. **Önerilen Negatif Oranı:**
   - Veri setindeki toplam örneklerin **%10 ile %15'i** arasında negatif arka plan örnekleri bulunmalıdır (`--neg-ratio 0.15`).

---

## 3. Veri Seti Dizin Mimarisi

STV standartlarına ve 70 / 15 / 15 bölümleme kuralına uygun veri seti dizilimi:

```
test_veriler/dataset_20class/
├── data.yaml
├── images/
│   ├── train/     # Eğitim görselleri (%70)
│   ├── val/       # Doğrulama görselleri (%15)
│   └── test/      # Test görselleri (%15)
└── labels/
    ├── train/     # Eğitim etiketleri (normalized-box formatı + 0-byte negatifler)
    ├── val/       # Doğrulama etiketleri (normalized-box formatı + 0-byte negatifler)
    └── test/      # Test etiketleri (normalized-box formatı + 0-byte negatifler)
```

### `data.yaml` Yapısı:
```yaml
path: test_veriler/dataset_20class
train: images/train
val: images/val
test: images/test

nc: 20
names:
  0: insan
  1: araba
  2: kedi
  3: kopek
  4: elma
  5: armut
  6: agac
  7: ev
  8: telefon
  9: bilgisayar
  10: bisiklet
  11: motosiklet
  12: otobus
  13: masa
  14: sandalye
  15: bardak
  16: sise
  17: kitap
  18: canta
  19: kapi
```

---

## 4. `tools/train_code/` Araçlarının Kullanımı

Projemizde veri setini denetlemek, çevrimdışı zenginleştirmek ve STV çekirdeğiyle model eğitimi başlatmak için temiz araçlar sunulmaktadır:

### 4.1. Veri Seti Sağlık Denetimi (`dataset_auditor.py`)
Veri setindeki tüm görsellerin, etiket dosyalarının, sınıf kutu dağılımlarının ve 0-byte negatif örneklerin bütünlüğünü doğrular:

```bash
python tools/train_code/dataset_auditor.py --data-dir test_veriler/dataset_20class
```

**Kontrol Edilen Unsurlar:**
- Eşleşmeyen görsel veya sahipsiz etiket dosyaları.
- $[0.0, 1.0]$ sınırları dışına çıkan koordinat hataları.
- Sınıf bazlı örnek ve kutu sayıları (Train ve Val ayrımıyla).
- Negatif örnek yüzdesi ve toplam görsel doğrulaması.

---

### 4.2. Çevrimdışı Veri Zenginleştirme (`dataset_augmenter.py`)
Görsellerin ve etiket koordinatlarının matematiksel tutarlılığını koruyarak veri setini genişletir:

```bash
# Sadece yatay çevirme ve parlaklık artırma
python tools/train_code/dataset_augmenter.py \
    --img-dir test_veriler/dataset_20class/images/train \
    --lbl-dir test_veriler/dataset_20class/labels/train \
    --hflip --brightness

# Veya tüm zenginleştirmeleri tek seferde uygulama
python tools/train_code/dataset_augmenter.py \
    --img-dir test_veriler/dataset_20class/images/train \
    --lbl-dir test_veriler/dataset_20class/labels/train \
    --all
```

**Desteklenen Dönüşümler:**
- `--hflip`: Yatay çevirme ($x_{yeni} = 1.0 - x$).
- `--vflip`: Dikey çevirme ($y_{yeni} = 1.0 - y$).
- `--brightness`: %25 parlaklık artırma (Fotometrik).
- `--contrast`: %20 kontrast artırma (Fotometrik).
- `--color`: %30 renk doygunluğu zenginleştirme.
- *Negatif Dosya Koruması:* 0-byte boş etiket dosyaları zenginleştirme sırasında da 0-byte olarak korunur.

---

### 4.3. 20 Sınıflı Model Eğitimi (`train_stv_20class.py`)
SpaceTeknopoliVision modeli; Temiz Sayfa Süreç Yalıtımı (Clean-Slate Process Supervisor), Sanal Epoch Bölütleme (Virtual Epoch Partitioning), negatif öğrenme, anlık `.stvm` dışa aktarımı ve donanım bellek kilidi ile donatılmıştır:

```bash
/opt/anaconda3/bin/python test_veriler/train_stv_20class.py \
    --data test_veriler/dataset_20class/data.yaml \
    --model s \
    --epochs 100 \
    --batch 16 \
    --micro-batch 8 \
    --data-workers 4 \
    --epoch-partitions 5 \
    --epoch-batch 1 \
    --imgsz 480 \
    --device mps \
    --lr 0.0002 \
    --neg-ratio 0.15 \
    --max-memory 8.0 \
    --output runs/train/my_20class_run
```

**Eğitim Parametreleri ve Açıklamaları:**
- `--data`: `data.yaml` dosyasının yolu.
- `--model`: Model omurga ölçeği (`n`: Nano, `s`: Small, `m`: Medium, `l`: Large). 20 sınıf için `s` (Small) önerilir.
- `--epochs`: Toplam sanal epoch sayısı (Örn: 100).
- `--epoch-batch`: **Temiz Sayfa Süreç Yalıtımı (Clean-Slate Supervisor)**. Varsayılan 1'dir. Her epoch sonunda süreç diske `last.pt` ve `last.stvm` yazıp tamamen kapanır (exit 0). macOS çekirdeği tüm C++ heap'ini, Metal arabelleklerini ve IPC kuyruklarını %100 sıfırlar; süpervizör bir sonraki epoch'u `--resume last.pt` ile **0 MB RAM** ile başlatır. Bellek birikimi imkansızdır.
- `--batch`: Nominal toplu batch boyutu (Varsayılan: 16).
- `--micro-batch`: Apple Silicon (Metal/MPS) ve GPU aktivasyon yükünü dengeleyen mikro parça boyutu (Varsayılan: 8). Nominal 16'lık partiyi 8'erlik parçalarla işleyip gradyanları biriktirir; matematiksel olarak batch 16 ile birebir aynıdır ancak VRAM tepe noktasını yarıya indirir.
- `--data-workers`: DataLoader arka plan iş parçacığı sayısı (4 önerilir, `persistent_workers=True` sayesinde RAM şişmesi yapmaz).
- `--epoch-partitions`: **Sanal Epoch Bölütleme (Virtual Epoch Partitioning)** katsayısı ($K=5$). 12.250 eğitim görselini 5 eşit dilime böler ($12.250 / 5 = 2.450$ görsel/epoch). Her epoch sadece ~153 adımda (~3.5 dakikada) biter, ara bellekler tamamen sıfırlanır ve her 5 epochta veri setinin %100'ü eksiksiz taranır. 100 epoch boyunca veri setinin üzerinden 20 tam tur geçilir ve RAM asla birikmez.
- `--imgsz`: Çözünürlük boyutu (Varsayılan: 480 veya 640). 480p hem eğitimi hızlandırır hem de Apple Silicon üzerinde FPS'i iki katına çıkarır.
- `--device`: `mps` (Apple Silicon Metal Performance Shaders) veya NVIDIA için `cuda`.
- `--lr`: Öğrenme katsayısı (Learning Rate, 0.0002).
- `--neg-ratio 0.15`: Veri setindeki negatif arka plan örneklerini her parti içerisinde %15 oranında aktif harmanlar.
- `--max-memory 8.0`: Sürecin toplam bellek tavanı (GB). Sistem MPS tahsisatını bu değere göre dinamik ölçekler (8.0 GB sınırında MPS'e 6.0 GB tahsis edilir). Adım içi acil durumda anında `last.pt` ve `last.stvm` kaydedilip süreç taze bellek için sıfırlanır.
- `--patience 10`: Model doğrulama başarımı 10 epoch boyunca gelişmezse aşırı öğrenmeyi önlemek için eğitimi güvenle sonlandırır.
- `--output`: Model ağırlıklarının (`last.pt`, `best_model.pt`), bağımsız ikili modellerin (`last.stvm`, `best_model.stvm`), eğitim eğrilerinin (`results.png`) ve metriklerin (`results.csv`) kaydedileceği dizin. Her epoch sonunda hem `.pt` hem `.stvm` otomatik üretilir.
