# ADR-0020: Navigation and Robotics Interface (Non-Actuating First)

## Durum
Kabul Edildi (Accepted) — Faz 19

## Bağlam ve Problem Tanımı
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 3.3 ("Robot connected modu"), Bölüm 4 ("Zaman, birimler ve koordinat sistemleri"), Bölüm 24 Faz 19 ("Navigation/robotics interface (non-actuating first)") ve Bölüm 39.4 [R14], [R15] gereksinimleri uyarınca; uzamsal robotik görme sisteminin ürettiği pozisyon, odometri, doluluk haritası ve engellerin gerçek bir robot gövdesine ve robotik ara katmanına (ROS 2 / DDS / tf2 uyumlu middleware) güvenli bir şekilde aktarılması gerekmektedir.

Robotik sistemlerde en kritik güvenlik risklerinden biri, algı sisteminin doğrudan aktüatörleri sürmeye çalışması veya takip durumu bozulduğunda (`Tracking lost`, `Degraded`, aşırı kovaryans patlaması) hatalı hareket komutları üretmeye devam etmesidir. Bu riskleri bertaraf etmek için sistemin **"non-actuating first"** ilkesiyle tasarlanması zorunludur.

## Kararlar

### 1. "Non-Actuating First" İlkesi
- Uzamsal algı, SLAM ve sahne akıl yürütme katmanları doğrudan motorları veya aktüatörleri sürmez.
- Arayüz, robotik ara katmanına yalnızca doğrulanmış telemetri (`PoseStamped`, `Odometry`, `OccupancyGrid`, `ObstacleArray`, `RoutePath`) yayınlayan bir üretici (publisher / non-actuating bridge) olarak çalışır.
- Gerçek aktüatör kontrolü, bağımsız bir sistem güvenliği incelemesinden geçmiş harici eyleyici denetçisinin (hardware safety controller) sorumluluğundadır.

### 2. "Geçersiz Durumda Sıfır Komut" Kuralı (No Command on Invalid State)
- Sistem takip durumu (`NavTrackingState`) dört temel durumu işletir:
  - `TRACKING`: Normal, yüksek güvenli SLAM/odometri takibi.
  - `DEGRADED`: Görüş kaybı, yüksek hız veya aşırı kovaryans nedeniyle düşük güven.
  - `LOST`: Takip tamamen kaybedildi; pozisyon geçerliliği yok.
  - `RELOCALIZING`: Geçmiş haritaya göre yeniden konumlanma aranıyor.
- **Kesin Güvenlik Kuralı:** Eğer takip durumu `TRACKING` değilse (`LOST`, `DEGRADED` veya `RELOCALIZING` ise) ya da ara katman bağlantısı koptuğunda (`DISCONNECTED`), köprü komut üretimini (`can_issue_command == False`) anında kilitler ve hiçbir hareket komutu üretilmesine izin vermez.

### 3. Zaman Damgası ve Koordinat Çerçevesi Sözleşmesi (TF Tree Bridge)
- Tüm mesajlar `frame_id`, saniye/nanosaniye zaman damgası (`stamp`) ve sıra numarası (`seq`) içeren standart bir başlık (`Header`) taşır.
- Standart robotik koordinat çerçeveleri desteklenir:
  \[
  \text{map} \longrightarrow \text{odom} \longrightarrow \text{base\_link} \longrightarrow \text{camera\_link} / \text{laser\_link} / \text{imu\_link}
  \]
- `TransformTreeBridge`, Faz 1 `SpatialTransformTree` ile entegre çalışarak çerçeveler arasındaki dönüşümleri döngüsüz (acyclic) ve monotonic zaman uyumuyla çözümler.

### 4. Yönetilen Yaşam Döngüsü (Managed Lifecycle States)
- ROS 2 benzeri durum makinesi uygulanır:
  - `UNCONFIGURED` $\to$ `INACTIVE` $\to$ `ACTIVE` $\to$ `FINALIZED`
- Sistem `ACTIVE` durumuna geçmeden hiçbir mesaj yayınlanamaz.
- Düğüm kapatıldığında (`shutdown`) veya bağlantı koptuğunda (`disconnect`), tüm yayıncılar güvenli biçimde durdurulur.

### 5. Yazılım Döngüsü (SIL) ve Hata Enjeksiyonu Testleri
- Simülasyon ve test ortamı (`sil_harness.py`), yayınlanan mesajları tüketen sahte robot düğümleri (`FakeRobotTrajectoryConsumer`) barındırır.
- `SILFaultInjector` ile şu arızalar test edilir:
  - `FAULT_POSE_LOSS`: Takip kaybında komutların anında durması.
  - `FAULT_COVARIANCE_SPIKE`: Kovaryans patlamasında `DEGRADED` moda geçiş.
  - `FAULT_TIMESTAMP_JUMP`: Geçmişe/geleceğe sıçrayan zaman damgasının reddedilmesi.
  - `FAULT_DISCONNECT`: Beklenmedik bağlantı kopmasında temiz kapanma.

### 6. C++20 Zero-Heap ve Standart Mesaj Uyumluluğu
- Mesaj doğrulama, durum kapısı (`can_publish_command`) ve SE(3) TF formatlama işlemleri C++20 zero-heap mimarisinde `stv::spatial::NavigationBridgeCpp` sınıfında sunulur.

## Sonuçlar ve Uyumluluk
- `SPAT-CAP-14` kabiliyet gereksinimleri eksiksiz karşılanır.
- ROS 2 / Nav2 ve diğer robotik middleware sistemleriyle standartlaştırılmış veri alışverişi sağlanır.
- Poz kaybı ve sensör kesintilerinde robotun kontrolden çıkması matematiksel ve mantıksal olarak engellenir.
