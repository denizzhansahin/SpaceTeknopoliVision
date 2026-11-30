# ADR-0015: 3D World Viewer, Multi-Panel Coordination, and Bounded Scene Export

## Status
Accepted

## Context
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) (Bölüm 14.3, 14.4, 18.7, 20.1 ve Bölüm 24 Faz 14) gereğince, robotik mekânsal sistemin ürettiği metrik harita (occupancy grid), kamera yörüngesi, 3D nesneler (surfel/nokta bulutları), semantik sahne çizgesi ve döngü kapanması (loop closure) revizyonlarının son kullanıcı tarafından incelenebilmesi ve dışa aktarılabilmesi gerekmektedir.

Robotik ve sunucu ortamlarında (headless server, Docker konteynerleri, uç cihazlar) harici ağır masaüstü GUI bağımlılıkları (Qt, yerel OpenGL sürücüleri) hem derleme karmaşıklığı yaratmakta hem de CI/CD süreçlerini zorlaştırmaktadır. Ayrıca büyük sahnelerde (milyonlarca nokta, yüzlerce anahtar kare) kontrolsüz bellek büyümesi ve tarayıcı kilitlenmeleri yaşanabilmektedir.

## Decision
1. **Durum Sahipliği ve Salt-Okunur Anlık Görüntüler (State Ownership & Immutable Snapshots):**
   - Görselleştirici (viewer), SLAM motorunun veya SQLite EntityStore'un dahili durumunu doğrudan değiştirmez.
   - Tüm paneller `WorldStateSnapshot` veya `SpatialMapPackage` üzerinden salt-okunur (immutable) anlık görüntüler tüketir.
2. **Çok Panelli Eşgüdüm (Multi-Panel Coordination):**
   - **2D Harita Paneli:** Doluluk ızgarası (occupancy grid), topolojik yerleşim düğümleri, geçitler ve robot yörünge izi.
   - **3D Dünya Paneli:** Metrik koordinat eksenleri gizmosu ($X$: Kırmızı, $Y$: Yeşil, $Z$: Mavi), metrik ölçek çubuğu, kamera anahtar kare piramitleri, 3D nesne sınırlayıcı kutuları ve surfelleri.
   - **Varlık Paneli:** Varlık listesi, kanonik ad, takma adlar, kimlik durumu (`PROVISIONAL`/`CONFIRMED`), kalite puanları ve kaynak kare bağlantıları.
   - **Sahne Çizgesi Paneli:** Varlıklar ve ortam ilişkileri (`ON_TOP_OF`, `IN_ROOM`, `NEAR`, `MOVED_TO`).
   - **Zaman Çizelgesi & Olay Scrubberi:** Kare zamanları, bırakılan kare uyarıları ve revizyon/döngü kapanması düzeltme farkları ($\Delta T$).
3. **Çapraz Varlık Vurgulama (Cross-Highlighting):**
   - Varlık seçimi 2D, 3D, varlık detay kartı ve sahne çizgesinde eşzamanlı olarak tetiklenir.
4. **Sınırlandırılmış Bellek ve İşleyici Bütçesi (Bounded Memory):**
   - `max_scene_points` ve `max_entity_points` ile nokta bulutu tavanı belirlenir; tavan aşıldığında voxel bazlı alt-örnekleme (downsampling) devreye girer.
5. **Sentetik Doğrulama (Synthetic Axis & Scale Validation):**
   - 1.0 m boyutlarında sentetik kalibrasyon küpü ve birim eksenler ile metrik ölçek ve sağ-el eksen yönlülüğü ($+X$: sağ, $+Y$: ileri, $+Z$: yukarı) test edilir.
6. **Dışa Aktarım Biçimleri (Export Pipeline):**
   - **Stanford PLY:** ASCII ve Binary Little-Endian birleşik sahne dışa aktarımı.
   - **İnteraktif HTML:** Harici ağ bağımlılığı olmayan, tarayıcıda doğrudan açılabilen tek dosyalık zengin web arayüzü.
   - **JSON / .stvsmap:** Şema meta-verilerini koruyan tam tur persistence.

## Consequences
- Robot ve sunucu ortamlarında harici grafik sürücüsü gerekmeden tek komutla interaktif HTML veya PLY raporları üretilebilir.
- Bellek sınırları sayesinde uzun çalışma sürelerinde tarayıcı veya süreç kilitlenmeleri engellenir.
- Döngü kapanması geçmiş yörüngeyi değiştirdiğinde kullanıcıya görsel ve metinsel revizyon farkı sunulur.
