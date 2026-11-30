# ADR-0027: STV Faz 2 TFC, TSC ve Spatial Entity Memory Çekirdek Uygulaması

- **Durum:** Kabul Edildi (Accepted)
- **Tarih:** 2026-10-21
- **Karar Vericiler:** SpaceTeknopoliVision Çekirdek Mühendislik Ekibi
- **İlgili Belgeler:** `Planlama/Planlama-21-STV_TFC_TSC_SPATIAL_ENTITY_MEMORY_3_PHASE_MVP_PLAN_2026.md`, `ADR-0026`

---

## 1. Bağlam ve Problem Tanımı

Faz 1'de soyut arayüz sözleşmeleri (`ITemporalFeatureCache`, `ITemporalStateCache`, `ISpatialEntityMemory`, `ITemporalReuseAdapter`) ve Pydantic veri modelleri oluşturuldu. Faz 2'nin hedefi, bu sözleşmeler üzerine hem modern C++20'de hem de Python SDK'sında somut, yüksek başarımlı ve deterministik motorları inşa etmektir.

Temel teknik zorluklar:
1. Model ara özelliklerinin (TFC) GPU/CPU bellek taşmasını önlemek üzere LRU ve TTL ile sınırlandırılması.
2. Track izlerinin (TSC) dedektör ölçümleriyle birleştirilmesinde belirsizliklerin (`association_ambiguity_margin`) yakalanması ve durum yaşam döngüsünün deterministik ilerletilmesi.
3. 3B mekânsal varlıkların (Spatial Memory) koordinat dönüşümü ($T_{wc}$), kovaryans yayılımı ($R \Sigma R^T$) ve mesafeye dayalı kapılama ($d \le d_{max}$) ile yanlış varlık birleştirmelerinden (false auto-merge) korunması.
4. Sıfır harici bağımlılık prensibini koruyarak kalıcı kayıtların atomik JSONL formatında saklanması.

---

## 2. Alınan Kararlar

### Karar 1: TFC Kapasite ve Tahliye Mimarisi
- `TemporalFeatureCache`, `max_bytes` (varsayılan 256 MiB), `max_entries` (varsayılan 32) ve `ttl_ms` (varsayılan 500 ms) sınırları ile sınırlandırılmıştır.
- Çift yönlü bağlı liste (`std::list`) ve hash haritası (`std::unordered_map`) ile $O(1)$ LRU erişim ve tahliye garantisi verilmiştir.
- Model adaptörü `supports_temporal_reuse() == false` verdiğinde sistem `CacheStatus::Unsupported` döner ve güvenli tam çıkarıma düşer.

### Karar 2: TSC Yaşam Döngüsü ve Ambiguity Kapısı
- İz durumları: `Tentative` $\rightarrow$ `Confirmed` $\rightarrow$ `Lost` $\rightarrow$ `Removed`.
- Eşleştirme $C_{ij} = 1 - \text{IoU}_{ij}$ üzerinden gerçekleştirilir.
- İki iz arasındaki maliyet farkı $\Delta C < \text{ambiguity\_margin}$ (0.08) ise eşleşme `association_ambiguous = true` olarak etiketlenir ve telemetri artırılır.

### Karar 3: Spatial Entity Memory ve Kovaryans Yayılımı
- Kamera optik çerçevesinden dünya ("map") çerçevesine 3B nokta dönüşümü $p_w = T_{wc} p_c$ homojen matrisiyle yapılır.
- 3B ölçüm kovaryansı $\Sigma_{world} = R \Sigma_{cam} R^T$ formülüyle dönüştürülür.
- Mekânsal mesafe kapısı: $d > \text{spatial\_dist\_threshold\_m}$ olan varlıklar otomatik olarak elenir; skorlama yalnızca kapıdan geçen adaylar arasında yapılır.
- $\Delta S = S_{best} - S_{second} < \text{ambiguity\_margin}$ durumunda varlık otomatik birleştirilmez (do not merge), yeni aday açılır veya belirsiz işaretlenir.

### Karar 4: Atomik JSONL Kalıcılık Katmanı
- Harici SQLite kütüphanesi yerine, sıfır harici bağımlılık prensibine uygun `JsonlPersistenceAdapter` oluşturulmuştur.
- Her satır `schema_version: "1.0"`, gözlem kimliği, akış kimliği, track kimliği, 3B koordinat, dedektör skoru ve belirsizlik bayrağını içerir.

---

## 3. Sonuçlar ve Doğrulama

1. **C++ Çekirdek:** 432 / 432 test tam yeşil (348 ms).
2. **Python SDK:** 24/24 Faz 1 & Faz 2 testi tam yeşil.
3. **Mikro-Benchmark:**
   - Referans Çıkarım: 199.2 FPS, p50: 5.03 ms, p95: 5.42 ms, RSS: 367.61 MB
   - Faz 2 Bellek Aktif: 193.5 FPS, p50: 5.13 ms, p95: 5.72 ms, RSS: 377.02 MB
   - Ortalama Ek Yük: **Yalnızca 0.149 ms** (< 0.2 ms).
   - 512 MB Bütçe Uyumluluğu: **%100 Doğrulandı** (377 MB $\le$ 512 MB).
