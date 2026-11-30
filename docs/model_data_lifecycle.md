# SpaceTeknopoliVision - Model ve Veri Yaşam Döngüsü (Model & Data Lifecycle)

Bu belge, SpaceTeknopoliVision ekosistemi içinde ham verinin toplanmasından modelin sahada çalıştırılmasına ve izlenmesine kadar geçen 5 adımlı yaşam döngüsünü ve **NIST AI Risk Management Framework (NIST AI RMF 1.0)** uyumluluk ilkelerini tanımlar.

---

## 1. Yaşam Döngüsü Akışı

```mermaid
flowchart LR
    A["1. Veri ve Köken\n(Dataset Intelligence)"] --> B["2. Eğitim ve Eşlik\n(Training & Parity)"]
    B --> C["3. Değerlendirme & Kalibrasyon\n(ECE / NIST RMF)"]
    C --> D["4. STVM Paketleme\n(HMAC / Quantization)"]
    D --> E["5. Çalışma Zamanı & İzleme\n(OOD / Geri Alma)"]
```

---

## 2. Aşamalar ve Kabul Kapıları

### Aşama 1: Veri Zekası ve Köken (Data Intelligence & Provenance)
- **Köken Takibi**: Her veri kümesi için kaynak, lisans/onay, SHA-256 sağlama toplamı ve domain etiketleri (`DatasetProvenance`) kaydedilir.
- **Geometri ve Etiket Doğrulama**: Sınırların dışına taşan kutular, sıfır alanlı poligonlar ve bozuk etiketler eğitim öncesinde temizlenir.
- **Sözde Etiket (Pseudo-Label) İzolasyonu**: Segmentasyon maskeleri olmayan kutulardan GrabCut ile türetilen sözde maskeler gerçek yer gerçeği (ground truth) ile karıştırılmaz; `q_mask` güven ağırlığıyla denetlenir.

### Aşama 2: Eğitim ve Eşlik (Training & Parity Gates)
- **Deterministik Kayıp Fonksiyonları**: Jonker-Volgenant LAPJV eşleştirme, Varifocal Loss ve ScyllaIoU cebirsel formülleriyle asimetrik denetim.
- **Eğitim–Çıkarım Eşliği (Train–Infer Parity)**: C++ ve Python ön işleme hatlarının aynı girdi üzerinde ürettiği tensörler arasında $\Delta_{parity} \le 10^{-5}$ toleransı aranır.

### Aşama 3: Değerlendirme ve Kalibrasyon (Trustworthy Evaluation)
- **Tek Sayılı Metrik Yanılgısının Önlenmesi**: Yalnızca genel mAP değil; dilim bazlı (küçük/orta/büyük nesneler, parlaklık/kontrast domainleri) ve en kötü grup (`WorstGroupReporter`) başarımları ölçülür.
- **Güven Kalibrasyonu**: Beklenen Kalibrasyon Hatası (ECE - eşit kütleli quantile binning), Brier Skoru ve NLL (Negatif Log-Olabilirlik) hesaplanarak model aşırı güvenine karşı güvenilirlik diyagramları çıkarılır.
- **NIST AI RMF Kartı**: Amaçlanan kullanım, kapsam dışı senaryolar ve bilinen hata modları belgelenir.

### Aşama 4: STVM Paketleme ve Kuantizasyon (Runtime Packaging)
- **STVM İkili Formatı**: 128-byte sabit başlık, 64-byte bellek hizalaması ve SHA-256 / HMAC kriptografik kurcalama tespiti.
- **Güvenli Ağırlık Yükleme**: Güvensiz Python pickle nesneleri kesinlikle reddedilir; doğrudan saf ikili tensör veya safetensors kullanılır.
- **Kuantizasyon Doğrulama Kapısı**: INT8 simetrik kuantizasyon sonrası görev başarım sapması $\Delta_m \le 0.02$ sınırını aştığında FP32 modeline güvenli geri dönüş (safe fallback) yapılır.

### Aşama 5: Dağıtım, OOD Tespiti ve Güvenli Geri Çekilme (Deployment & Fail-Safe)
- **Kanıtsal Belirsizlik (Evidential Uncertainty)**: Dirichlet katsayıları $u = K / S$ ile epistemik ve aleatorik belirsizlik ayrıştırılır.
- **OOD Tespiti**: Mahalanobis mesafesi ve enerji temelli dağılım dışı (OOD) dedektörü, yabancı veya bozuk görüntüleri tespit eder.
- **Çekilme Politikası (Abstention Policy)**: Belirsizlik eşiği aşıldığında sistem hatalı tahmin üretmek yerine operatöre uyarı vererek güvenli modda bekler.
