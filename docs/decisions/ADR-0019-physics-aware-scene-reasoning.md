# ADR-0019: Physics-Aware Scene Reasoning and Plausibility Priors

## Durum
Kabul Edildi (Accepted) — Faz 18

## Bağlam ve Problem Tanımı
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 15.6 ("Physical dynamics ve kuvvetler"), Bölüm 22.5 ("Physics-based object plausibility"), Bölüm 24 Faz 18 ("Physics-aware scene reasoning") ve Bölüm 39.4 gereksinimleri uyarınca; uzamsal algı sistemleri dünyayı yalnızca bağımsız 2D/3D tespitlerden ibaret göremez. Fiziksel gerçeklik; yerçekimi, katı cisimlerin birbirinin içine geçememesi (non-interpenetration), yüzey desteği ve kinematik hareket sürekliliği gibi temel kısıtlar içerir.

Ancak klasik robotik ve yapay zeka yaklaşımlarında sıkça yapılan iki kritik hata bulunmaktadır:
1. **Ölçülemeyen Büyüklükleri Ölçülmüş Gibi Sunmak:** Tek bir RGB kamerasından cismin kütlesi ($m$), yüzey sürtünme katsayısı ($\mu$), iç gerilimi veya uygulanan kuvvet ($\mathbf{F}$) doğrudan ölçülemez. Bu büyüklükler latent değişkendir veya öncül varsayımdır (`prior_model`). Sistemin ölçülen ile varsayılanı birbirine karıştırmaması şarttır.
2. **Yanlış Yerçekimi Aşırı Düzeltmesi (Held Object Distortion):** Naif bir fiziksel destek öncülü, insanın elinde tuttuğu telefonu veya havada taşınan bardağı zorla en yakın masanın üstüne çekip yapıştırabilir (`false positive support`). Bu durum hem sahne semantiğini hem de robotik manipülasyonu yanıltır.

## Kararlar

### 1. Açık Kaynak Atfı İlkesi (Source Attribution)
Her fiziksel değer ve tahmin (`PhysicalEstimate`), kaynağını (`PhysicalSource`) açıkça beyan etmek zorundadır:
- `MEASURED`: Doğrudan sensör ölçümü (örneğin IMU ivmeölçer yerçekimi yönü, LiDAR/RGB-D yüzey temas derinliği).
- `DERIVED`: Ölçümlerden geometrik veya zamansal türevle hesaplanan değer (RANSAC düzlem modeli $ax+by+cz+d=0$, hız $\mathbf{v}=\Delta\mathbf{p}/\Delta t$, kesişim hacmi $V_{\text{inter}}$).
- `PRIOR_MODEL`: Fizik motoru veya sahne varsayımı öncülü (yerçekimi ivmesi $\mathbf{g} = [0, 0, -9.81]\,\text{m/s}^2$, varsayılan katı cisim yoğunluğu, CAD model boyutu).

### 2. Yerçekimi ve Destek Düzlemi Kestirimi (Support Plane Estimation)
- Yerçekimi vektörü $\mathbf{g}$ varsayılan olarak dünya koordinatında $-Z$ yönündedir ($\hat{\mathbf{u}} = [0, 0, 1]$ yukarı).
- Yüzey noktalarından zero-heap RANSAC algoritması ile destek düzlemi $ax + by + cz + d = 0$ fit edilir.
- Bir düzlemin "destek yüzeyi" (`SupportSurface`) sayılabilmesi için normal vektörü $\mathbf{n}$'in yukarı vektör $\hat{\mathbf{u}}$ ile açısı tolerans sınırında olmalıdır:
  \[
  \frac{\mathbf{n} \cdot \hat{\mathbf{u}}}{\|\mathbf{n}\|} \ge \cos(\theta_{\text{max}}), \quad (\theta_{\text{max}} \approx 15^\circ \approx 0.2618\,\text{rad})
  \]

### 3. "Eldeki Nesne Asla Masaya Zorlanmaz" İnvariantı (Held vs. Supported)
- Bir nesnenin destek yüzeyi üzerinde durduğu (`SUPPORTED_BY` / `RESTING_ON`) kabul edilebilmesi için:
  1. Nesne alt tabanı $z_{\text{bottom}}$ ile yüzey arasındaki dikey mesafe temas toleransında olmalıdır ($|z_{\text{bottom}} - z_{\text{surf}}| \le \epsilon_{\text{contact}}$).
  2. Nesnenin $(x, y)$ izdüşümü yüzey sınırları içinde olmalıdır.
  3. **Kritik İstisna:** Nesne sıfırdan belirgin bir hızla hareket ediyorsa ($\|\mathbf{v}\| > v_{\text{still}}$), elde tutulduğu tespit edilmişse veya insan eli/operatör etkileşimi varsa, nesne **kesinlikle masaya çekilmez**; durumu `HELD` veya `AIRBORNE` olarak işaretlenir.
- Dikey mesafe temas toleransını aşıp altta başka destek yoksa ve nesne elde değilse durum `FLOATING_ANOMALY` olarak raporlanır.

### 4. Katı Gövde Girişimsizlik İlkesi (Rigid Body Non-Interpenetration)
- İki katı nesneye ait 3D sınırlayıcı kutular (AABB / OBB) birbirinin hacmini ihlal edemez.
- Girişim hacmi $V_{\text{inter}} > \epsilon_{\text{vol}}$ veya girişim derinliği $d_{\text{pen}} > \epsilon_{\text{pen}}$ olduğunda durum `INTERPENETRATION_ANOMALY` olarak etiketlenir ve füzyon katmanına çift tespit/çakışma uyarısı iletilir.

### 5. Kinematik Süreklilik ve Hız/İvme Sınırları
- Zamansal takipte ardışık iki durum arasında:
  \[
  \mathbf{v}_t = \frac{\mathbf{p}_{t} - \mathbf{p}_{t-\Delta t}}{\Delta t}, \quad \mathbf{a}_t = \frac{\mathbf{v}_t - \mathbf{v}_{t-\Delta t}}{\Delta t}
  \]
- Ev/ofis ortamında sabit bir nesne için $\|\mathbf{v}_t\| > v_{\text{max}}$ veya $\|\mathbf{a}_t\| > a_{\text{max}}$ gözlenirse bu durum algılama sıçraması (tracking jump) veya sensör gürültüsü (`KINEMATIC_VIOLATION`) olarak bayraklanır.

### 6. Bağımsız Çarpışma Güvenliği Denetçisi (Collision Supervisor Separation)
- Fiziksel sahne akıl yürütmesi bir algı öncülüdür; can/mal güvenliğinden sorumlu çarpışma denetiminin yerine geçemez.
- `CollisionSafetySupervisor`, robot ayak izi, efektif güvenlik yarıçapı $r_{\text{effective}} = r_{\text{robot}} + k\sqrt{\lambda_{\text{max}}(\Sigma_{xy})} + m_{\text{latency}}$ ve engel mesafesini bağımsız ESDF/occupancy verisinden denetler.
- Durum kaybı (`Lost`), belirsizlik taşması veya engel mesafesi ihlalinde kontrol komutları durdurulur (`Degraded` / `EmergencyStop`).

### 7. C++20 Zero-Heap ve Sentetik Simülatör Adaptörü
- Yüksek frekanslı filtreleme adımları C++20 zero-heap (bellek tahsisatsız) olarak `stv::spatial::PhysicsReasonerCpp` sınıfında sunulur.
- Algoritmaların doğruluğu, sentetik rijit gövde senaryoları üreten `PhysicsSimulatorAdapter` test adaptörü ile simüle edilir.

## Sonuçlar ve Uyumluluk
- `SPAT-CAP-13` kabiliyet gereksinimleri eksiksiz karşılanır.
- Kamera derinlik hatalarından kaynaklanan havada asılı kutular ve iç içe geçmiş yanıltıcı tespitler elenir.
- Elde taşınan nesnelerin haritadaki masalara sahte sabitlenmesi engellenir.
