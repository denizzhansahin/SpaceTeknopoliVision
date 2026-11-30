# ADR-0022: Performance, Resource Budgets, and Heterogeneous Scheduler

## Status
Accepted

## Context
Planlama-19 Spatial & Robotic Intelligence Master Plan 2026 (Section 20, Section 21, Section 24 Faz 21, Section 30, Section 32, Section 39.4 ve `SPAT-CAP-16`) gereksinimleri uyarınca; çok aşamalı uzamsal algı ve SLAM ardışık düzeni (**Capture $\to$ Preprocess $\to$ Perception $\to$ Pose $\to$ Association $\to$ Map $\to$ Write $\to$ Render $\to$ Vector Index**) heterojen donanım profillerinde (**dev_cpu, desktop_gpu, edge_cpu, robotics_rgbd, offline_reconstruction**) katı kaynak sınırları içinde çalışmak zorundadır.

Sistem şu temel zorluklarla karşılaşmaktadır:
1. **Gecikme ve İşlem Darboğazı:** Ağır algılama (açık küme segmentasyon, 3B TSDF rekonstrüksiyon veya vektör indeksleme) aşamaları SLAM poz kestirimini duraklatmamalıdır (stall etmemelidir).
2. **Bellek Büyümesi ve Sızıntı Riski:** Uzun süreli çalışma (soak run) esnasında doluluk haritaları, nokta bulutları ve kare tamponları belleği tüketebilir.
3. **Aşırı Yük Durumu (Overload):** İşlem kapasitesi aşıldığında sistem çökmemeli; sınırsız kuyruk (unbounded queue) oluşturmadan kademeli ve görünür şekilde hafifletilmelidir (graceful degradation).
4. **Donanım Çeşitliliği ve Cihaz Kaybı:** Hedef hızlandırıcı (CUDA, Metal, SYCL) bulunamazsa veya çalışma anında arızalanırsa, sistem çökmek yerine doğrulanmış CPU çekirdeklerine çekilmeli ve kalite farkı raporlanmalıdır.

## Decision

### 1. Çok Aşamalı Gecikme Denklemi ve Önceliklendirme
Uçtan uca gecikme şu denklemle modellenir:
\[
L_{e2e} = L_{\text{capture}} + L_{\text{preprocess}} + L_{\text{perception}} + L_{\text{pose}} + L_{\text{association}} + L_{\text{map}} + L_{\text{write}} + L_{\text{render}}
\]
Aşamalar katı öncelik hiyerarşisine ($P0 \dots P3$) ayrılır:
- **P0 (Kritik - SLA Garantili):** Pose Estimation / Visual Odometry & SLAM Tracking. Asla duraklatılamaz.
- **P1 (Yüksek):** Engel Tespiti ve Doluluk Haritası (Occupancy Grid / Voxel Map) entegrasyonu.
- **P2 (Orta):** Canlı önizleme, telemetri gösterimi ve rendering. Aşırı yükte kare atlanabilir.
- **P3 (Düşük - Asenkron):** Vektör indeksleme (Vision-RAG), 3B yoğun TSDF meshleme ve aktif öğrenme geribildirimi. Keyframe tabanlı çalışır; SLAM'i asla engellemez.

### 2. Katmanlı Bellek Bütçesi (Tiered Retention) ve Fayda Sıralı Tahliye
Toplam bellek bütçesi şu bileşenlerle sınırlandırılır:
\[
M_{total} = M_{runtime} + M_{models} + M_{\text{frame buffers}} + M_{\text{tracks}} + M_{\text{map}} + M_{\text{entity memory}} + M_{\text{vector index}} + M_{\text{UI}} + M_{\text{IO queues}}
\]
Bellek katmanları:
- **Tier 0 (Kilitli / Pinned):** SLAM poz grafı ve döngü kapama (loop closure) için kritik referans keyframe'ler. Bütçe baskısında ASLA tahliye edilemez.
- **Tier 1 (Aktif Harita):** RAM bütçesi içindeki yerel doluluk ızgaraları ve aktif izler.
- **Tier 2 (Seyrek Graf / Disk):** Yakın geçmişteki seyrek tanımlayıcılar ve poz grafı düğümleri (DB/disk).
- **Tier 3 (Ham Piksel):** Kullanıcı onaylı saklama politikası uyarınca ilk tahliye edilen ham RGB/derinlik tamponları.

Bellek bütçesi aşıldığında tahliye (eviction), sadece zamana (FIFO) göre değil, uzamsal bilgi kazancı ve kilit durumunu içeren **fayda sıralaması (utility ranking)** ile yapılır.

### 3. Heterojen Maliyet Fonksiyonu ve CPU Fallback
Herhangi bir graf düğümü $o$ ve donanım arka ucu $b \in \{\text{CPU}, \text{GPU}, \text{NPU}\}$ için optimizasyon hedefi:
\[
J(o,b) = \lambda_L \hat{L}(o,b) + \lambda_M \hat{M}(o,b) + \lambda_E \hat{E}(o,b) + \lambda_T \hat{T}(o,b) + \lambda_Q \hat{Q}(o,b)
\]
şeklinde minimize edilir. Burada $\hat{T}(o,b)$ veri transfer maliyetidir (host-device transfer). Veri transferi hesaplama kazancından büyükse işlem CPU SIMD üzerinde tutulur. Hızlandırıcı bulunamadığında veya bellek hatası alındığında sistem CPU fallback'e geçer; kalite kaybı ($\Delta Q$) ve gecikme farkı ($\Delta L$) telemetriye yansıtılır.

### 4. Sınırlı Kuyruklar ve Kademeli Zarafetle Yavaşlama (Graceful Degradation)
Tüm giriş ve ara aşama kuyrukları sınırlıdır (`max_queue_size`). Aşırı yüklenme durumunda sistem durum makinesi:
- **NOMINAL:** Tam çözünürlük, 30 FPS, tüm aşamalar aktif.
- **THROTTLED:** Önizleme/render FPS düşürülür, arka plan P3 indeksleme yavaşlatılır.
- **DEGRADED:** Algılama çözünürlüğü alt-örneklenir, keyframe aralığı açılır.
- **CRITICAL:** Yalnızca P0 (Pose/Tracking) ve P1 (Güvenlik haritası) çalışır; tüm arka plan P3 görevleri durdurulur; telemetride `OVERLOAD` bayrağı aktifleşir.

## Consequences

### Positive
- SLAM ve robotik navigasyon güvenliği aşırı yük durumlarında bile garantilenir.
- Bounded queue sayesinde OOM (Out-of-Memory) çökmeleri kesin olarak engellenir.
- Cihaz kaybı durumunda CPU fallback sistemi ayakta tutar.

### Negative
- Aşırı yükte önizleme ve vektör arama gecikmesi artabilir; ancak bu robotik güvenlik için zorunlu bir ödündür.
