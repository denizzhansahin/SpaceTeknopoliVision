# ADR-0021: Simulation and Synthetic Data Generation

## Durum
Kabul Edildi (Accepted) — Faz 20

## Bağlam ve Problem Tanımı
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 20 ("Simülasyon ve sentetik veri"), Bölüm 23.1 ("Sentetik labirent/ev sahneleri"), Bölüm 24 Faz 20 ("Simulation and synthetic data") ve Bölüm 39.4 [R14] gereksinimleri uyarınca; uzamsal robotik görme sisteminin gerçek dünyada toplanması son derece maliyetli, tehlikeli veya nadir olan senaryolarda (karmaşık labirentler, simetrik koridorlar, döngü kapamalar, tekrarlanan nesneler/telefonlar, aşırı oklüzyon ve sensör arızaları) test edilmesi ve eğitilmesi şarttır.

Ancak sentetik veri üretiminde sıkça karşılaşılan tuzaklar bulunmaktadır:
1. **Rastlantısal Tekrarlanamazlık (Nondeterminism):** Rastgele tohumların sabitlenmemesi ve sahne manifestosu tutulmaması, testlerin tekrarlanamamasına ve hata ayıklamanın imkansızlaşmasına yol açar.
2. **Eksik veya Hatalı Zemin Gerçeği (Ground Truth Incompleteness):** Kamera pozu bilinirken 3D nesne kutularının veya doluluk haritasının kesin koordinatlarının eksik olması füzyon ve SLAM değerlendirmelerini geçersiz kılar.
3. **Sim-to-Real Aşırı İyimserliği (Reality Gap Fallacy):** Simülasyonda mükemmel çalışan algoritmaların gerçek dünya gürültüsü, rolling shutter distorsiyonu, zaman damgası kayması ve aydınlatma değişimlerinde çökmesi.
4. **Veri Seti Sızıntısı (Dataset Leakage):** Sentetik verilerin gerçek dünya değerlendirme ve doğrulama setlerine sızması.

## Kararlar

### 1. Determinizm ve Tohum İlkesi (Seed Invariant)
- Her sentetik sahne üretimi zorunlu bir `seed` (tamsayı) parametresi alır.
- Aynı tohum ve parametrelerle çalıştırılan prosedürel labirent/apartman üreticisi, bit düzeyinde özdeş grid, duvar geometrisi, robot yörüngesi ve 3D nesne yerleşimi üretir.
- Her üretilen veri paketi `SyntheticSceneManifest` dosyası ile arşivlenir ve manifestodan yeniden üretilebilir (`reproducible`).

### 2. Eksiksiz Zemin Gerçeği Sözleşmesi (Exact Ground Truth Attribution)
- Üretilen her kare için şunlar kesin olarak sağlanır:
  - Dünya çerçevesinde kesin 6-DoF robot ve kamera pozları $\mathbf{T}_{W \leftarrow C}(t)$.
  - 2D metrik doluluk ızgarası (`OccupancyGrid`) ve 3D oda sınırları.
  - Sahnedeki her nesne için benzersiz `instance_id`, semantik `class_label`, 3D yönelimli sınırlayıcı kutu (`SyntheticObjectGT`) ve anlık görünürlük/oklüzyon oranı.

### 3. Gerçekçi Sensör ve Hata Modelleri
- **Kamera ve Derinlik Gürültüsü:** Kuadratik derinlik belirsizliği modeli uygulanır:
  \[
  \sigma_z(z) = \sigma_0 + \alpha z^2
  \]
- **Rolling Shutter:** Satır bazlı okuma gecikmesi ($t_{\text{row}}$) modellenerek dinamik hareketteki görüntü distorsiyonu simüle edilir.
- **Zaman Damgası ve İletim Hataları:** Rastgele kare düşürme (`frame drop rate`), zaman damgasında Gauss gürültüsü/jitter ve sıra dışı kare teslimatı enjeksiyonu yapılabilir.

### 4. Tekrarlı Nesne ve Oklüzyon Senaryoları
- Aynı oda veya labirent içine birden fazla özdeş nesne (örneğin aynı model birden çok telefon, aynı kupalar) yerleştirilir.
- Telefonların ekran durumları (`OFF`, `HOME_SCREEN`, `INCOMING_CALL`, `GLARE`) farklılaştırılarak re-ID ve durum takip algoritmaları zorlanır.
- Uzun süreli oklüzyon ve görüş alanından çıkıp tekrar girme senaryoları deterministik olarak koşturulur.

### 5. Sim-to-Real Alan Açıklığı Değerlendirmesi (Domain Gap Report)
- Sentetik sensör çıktılarının gerçek sensör dağılımlarıyla (derinlik varyansı, öznitelik takip süreleri, fotometrik kontrast) kıyaslandığı `SimToRealGapReport` üretilir.
- **İnvariant:** Yalnızca simülasyonda elde edilen metrik kazanımları, gerçek dünya kanıtı olarak sunulamaz.
- Gerçek dünya test setleri (`held-out real-world test suite`) kesin olarak ayrı tutulur (`is_synthetic = True`).

### 6. Harici Simülatör Bağlayıcısı ve Lisans Denetim Kapısı
- Harici fizik motorları (NVIDIA Isaac Sim, Gazebo, Carla) için soyut `SimulatorConnector` arayüzü sunulur.
- Harici simülatör kullanımından önce bağımlılık ve lisans denetimi (`DependencyLicenseGuard`) zorunlu tutulur.

### 7. C++20 Zero-Heap Prosedürel Çekirdek
- Labirent üretimi, yörünge enterpolasyonu ve kuadratik derinlik gürültüsü filtresi C++20 zero-heap mimarisinde `stv::spatial::SyntheticSceneGeneratorCpp` sınıfında sunulur.

## Sonuçlar ve Uyumluluk
- `SPAT-CAP-15` kabiliyet gereksinimleri eksiksiz karşılanır.
- Gerçek dünyada yakalanması zor tüm uç durumlar için sıfır maliyetli ve %100 tekrarlanabilir test ortamı sağlanır.
