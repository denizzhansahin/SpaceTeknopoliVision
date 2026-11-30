# ADR-0006: Temporal 2D Tracking, Stream Isolation, and Dynamic-dt Kalman State

## Durum
Kabul Edildi (Faz 5 - Planlama-19)

## Bağlam
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 24 (Faz 5), Bölüm 38 (`SPAT-T007`), Bölüm 40.1 ve Bölüm 45 (`B5`), video kareleri boyunca 2B algılamaların (`RegionObservation2D`) zamansal izlere (`TrackId`) bağlanmasını zorunlu kılar.

Bu aşamada çözülmesi gereken kritik mimari ve matematiksel gereksinimler şunlardır:
1. **`TrackId` ve `EntityId` Ayrımı:** Bir video akışında üretilen `TrackId`, yalnızca o video akışının ömrüyle sınırlı (ephemeral) olmalıdır. `TrackId`, `StreamId` ile izole edilmelidir (`TrackId = StreamId + local_track_id`). Fiziksel dünyadaki nesnelerin kalıcı kimliği (`EntityId`), çoklu kamera bankası ve birleştirme/ayırma kuralları kesinlikle Faz 6 (`EntityStore`) kapsamına bırakılmalıdır; Faz 5'te tracklet'ler `entity_id` ile kalıcı olarak taahhüt edilmez.
2. **Ölçülen $\Delta t$ ve Dinamik Süreç Gürültüsü ($Q(\Delta t)$):** Robotik platformlarda veya canlı kamera akışlarında kare hızı sabit 30 FPS kalmayabilir; işletim sistemi zamanlayıcı dalgalanmaları veya frame-drop durumları meydana gelir. Sabit adım ($\Delta t = 1$) varsayan standart Kalman filtreleri, kare atlamalarında veya gecikmelerde izleri kaybetmekte ya da aşırı güvenli (overconfident) tahminler üreterek kimlik sıçramalarına (ID switch) yol açmaktadır.
3. **İki Aşamalı Doğrusal Atama (ByteTrack + Mahalanobis Gating):** Örtülme (occlusion), hareket bulanıklığı veya kısmi görüş kaybında algılama skoru düşen nesneler eşleştirilemediğinde silinmemeli; yüksek güvenli aşamada eşleşmeyen aktif izler, düşük güvenli algılamalarla ikinci aşamada kurtarılmalıdır.
4. **Düşük Kaliteli Karelerde Bütünsel Bozulmanın Önlenmesi:** Bir karede aşırı bulanıklık, ışık patlaması veya donanımsal kopma olduğunda (`frame_quality_score < 0.15`), sistem tüm aktif izleri tek seferde imha etmemeli; durumlarını `LOST` olarak işaretleyip güven skorlarını düşürmelidir (`confidence degradation`).
5. **Akış Durdurma/Başlatma (Stream Stop/Start) Durum İzolasyonu:** Bir akış kapandığında veya resetlendiğinde, eski akışın nesne izleri ve hız vektörleri yeni başlayan akışa asla sızmamalıdır (zero state leakage).

## Kararlar

### 1. Ephemeral `TrackId` Sözleşmesi
- `TrackId` yapısı `(stream_id: StreamId/str, local_track_id: uint64/int)` bileşenlerinden oluşur.
- İki farklı kamera akışından gelen `TrackId`'ler, `local_track_id` değerleri aynı olsa bile eşit kabul edilmez (`stream_id` eşitliği zorunludur).
- Akış sona erdiğinde (`stream stop/reset`), izleyici durumu tamamen sıfırlanır; yeni akışta sayaç `local_track_id = 1` değerinden başlar.

### 2. Ölçülen $\Delta t$ ile Sürekli-Zaman Durum-Uzay Formülasyonu
- Durum vektörü: $\mathbf{x} = [x_c, y_c, a, h, v_x, v_y, v_a, v_h]^T \in \mathbb{R}^8$, burada $a = w / h$ en-boy oranı, $h$ ise yüksekliktir.
- Geçiş matrisi $F(\Delta t)$:
  $$\mathbf{x}_{k|k-1} = F(\Delta t) \mathbf{x}_{k-1} + \mathbf{u}_{cam}$$
  $$x_c \leftarrow x_c + v_x \cdot \Delta t + \Delta x_{cam}, \quad y_c \leftarrow y_c + v_y \cdot \Delta t + \Delta y_{cam}$$
  $$a \leftarrow a + v_a \cdot \Delta t, \quad h \leftarrow h + v_h \cdot \Delta t$$
- Süreç gürültüsü kovaryansı $Q(\Delta t)$:
  $$Q_{pos} = (\sigma_{pos} \cdot h \cdot \Delta t)^2, \quad Q_{vel} = (\sigma_{vel} \cdot h \cdot \sqrt{\Delta t})^2$$
  Frame drop yaşandığında ($\text{gap\_dt} > \Delta t_{nom}$), kovaryans büyümesi otomatik olarak zaman boşluğuyla orantılı genişletilir.

### 3. İki Aşamalı Eşleştirme ve Kapılama (Two-Stage Bipartite Matching)
- **Aşama 1 (Yüksek Güven):** $s \ge \text{high\_thresh}$ olan algılamalar ile aktif/lost izler eşleştirilir. Maliyet matrisi:
  $$C_{i,j} = 1 - \text{IoU}(B_i, B_j) + \lambda_{maha} \cdot \mathbf{1}_{D_{M}^2 > \chi^2_{0.95}} + \lambda_{emb} \cdot (1 - \cos(\mathbf{e}_i, \mathbf{e}_j))$$
- **Aşama 2 (Düşük Güven Kurtarma):** $\text{low\_thresh} \le s < \text{high\_thresh}$ olan algılamalar ile Aşama 1'de eşleşmemiş kalan izler IoU tabanlı olarak eşleştirilir.
- **Yeni İz Başlatma:** Aşama 1'de eşleşmeyen yüksek güvenli algılamalar `TENTATIVE` durumunda yeni bir izlet başlatır.

### 4. Durum Makinesi Yaşam Döngüsü
- `TENTATIVE`: İlk tespit edilen aday iz. Ardışık `min_hits` doğrulaması alana kadar harita veya robotik planlamaya kesin olarak sunulmaz.
- `CONFIRMED`: Kararlı, aktif olarak takip edilen nesne izi.
- `LOST`: Örtülmüş veya tespit edilememiş iz. `max_lost` süre boyunca Kalman tahminleriyle kovaryansı genişletilerek korunur.
- `RETIRED/DELETED`: `time_since_update > max_lost` veya sınır dışına çıkan iz, bellekten güvenle çıkarılır.

### 5. Düşük Kalite Kare Koruması (Degradation Resilience)
- Kare kalite skoru eşik değerin altına düştüğünde (`frame_quality_score < 0.15`), algılama sonuçlarına körü körüne güvenilmez.
- Mevcut izler imha edilmez; durumları korunarak güven skorları $\alpha_{deg}$ katsayısıyla azaltılır (`confidence degradation`), böylece geçici kamerasel gürültüler tüm sahne sürekliliğini çökertmez.

### 6. Görselleştirici ve MOT Metrikleri
- Video overlay üzerinde her iz için: `track_id` etiketi, durum rozeti, hız vektörü oku, hareket geçmişi izi (trajectory tail) ve kare düşme sayacı gösterilir.
- Standart MOT metrikleri (IDSW, Frag, MOTA, IDF1, HOTA) doğrulama testlerinde ve analiz araçlarında tam olarak hesaplanır ve raporlanır.

## Sonuçlar
- **Faydalar:**
  - `SPAT-T007` testinde kesişen iki nesne için IDSW ve kovaryans patlaması engellenir.
  - Değişken FPS ve kare atlamalarında izleyici sapıtmaz.
  - Stream izolasyonu sayesinde kamera durup başladığında kimlik sızıntısı ve bellek artığı yaşanmaz.
  - Python SDK ve CLI arasında birebir aynı `SpatialTrackingResult` şeması üretilir.
- **Sınırlar:**
  - Uzun vadeli (dakikalar/günler sonra) tekrar görülen nesnelerin aynı fiziksel kimliğe atanması bu fazda yapılmaz; Faz 6 `EntityStore`'a devredilir.
