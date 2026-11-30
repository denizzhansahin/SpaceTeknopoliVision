# ADR-0026: Temporal Feature Cache (TFC), Temporal State Cache (TSC) ve Spatial/Entity Memory Sözleşme Ayrımı

**Durum:** KABUL EDİLDİ  
**Tarih:** 21 Ekim 2026  
**Karar Vericiler:** SpaceTeknopoliVision Mimari Kurulu  
**Referans Belge:** Planlama-21 (STV Temporal & Spatial Memory — Üç Fazlı MVP Planı)

---

## 1. Bağlam ve Sorun Tanımı

STV video çıkarım hattında kareler arası görsel hesaplamaların tekrarlanması (TFC), kısa vadeli nesne takibi (TSC) ve uzun ömürlü dünya varlıklarının 3B mekânsal zekâsı (Spatial/Entity Memory) geçmişte kısmen farklı modüllerde dağınık olarak ele alınmaktaydı. Ancak:
1. LLM "KV-cache" kavramı ile bilgisayarlı görü ara özelliklerinin önbelleğe alınması karıştırılma riski taşımaktaydı.
2. Geçici takip kimliği (`track_id`) ile kalıcı fiziksel nesne kimliği (`entity_id`) arasındaki fark netleştirilmezse, yanlış takip birleşmelerinde (identity switch) harita ve varlık bankası bozulmaktaydı.
3. Monoküler RGB akışlarında derinlik kalibrasyonu olmaksızın sahte metrik kesinlik üretilmesi robotik kararlarda emniyet riski doğurmaktaydı.

---

## 2. Alınan Mimari Kararlar

### 2.1 Üç Ayrık Sorumluluk Modeli
Bellek mimarisi tek bir monolitik sınıf yerine üç bağımsız bileşen olarak dondurulmuştur:
- **Temporal Feature Cache (TFC):** Model adaptörünün açıkça yeniden kullanıma uygun bulduğu (`supports_temporal_reuse() == true`) ara görsel tensörleri saklar. Varsayılan olarak kapalıdır (`default-safe`).
- **Temporal State Cache (TSC):** Kısa vadeli 2B dinamik durumları ($c_x, c_y, w, h, v_x, v_y$, Kalman hata kovaryansı $P$) saklar. Dedektörün yerini almaz, iz devamlılığı sağlar.
- **Spatial / Entity Memory:** Uzun ömürlü nesne kimliklerini (`entity_id`), $SE(3)$ dünya koordinatlarını, koordinat çerçevelerini (REP-103) ve gözlem geçmişini saklar.

### 2.2 Kimlik Ayrımı: `track_id` $\neq$ `entity_id`
- `track_id`: Belirli bir kamera akışı ve oturumu boyunca geçerli geçici takip kimliğidir.
- `entity_id`: Farklı kameralar, farklı oturumlar ve zaman boyunca yaşayan kalıcı fiziksel varlık kaydıdır.
- İki kimlik asla otomatik olarak eşitlenemez. Eşleşme puanı marjı $\Delta S = S_{\text{best}} - S_{\text{second}} \le 0.08$ ise sistem `AmbiguousHold` durumuna geçer; zoraki otomatik birleştirme (auto-merge) yasaktır.

### 2.3 C++20 Tek Durum Otoritesi
Tüm durum makinesi, tensör sahipliği, bellek bütçesi ve geçersizleştirme C++20 çekirdeğinde (`core_cpp/include/stv/memory/temporal_memory_contracts.hpp`) yürütülür. Python tarafı yalnızca ince API, araştırma ve benchmark sağlar; Python'da paralel ikinci bir state modeli kurulamaz.

### 2.4 Dürüst Sınırlar (Honest Boundaries)
- Kalibre edilmiş derinlik sensörü ($K$ matrisi / stereo baseline) bulunmayan monoküler görüntülerde mutlak metrik 3B koordinat üretilemez; koordinat alanı `unknown` / `UNSCALED_RELATIVE` olarak işaretlenir.
- TFC desteklenmediğinde sistem sessizce çökmek yerine tam çıkarıma (`CacheStatus::Unsupported`) döner ve durumu telemetriye yazar.

---

## 3. Sonuçlar ve Etkiler

- **Olumlu:** Çelişkisiz veri tipleri, güvenli ve geri alınabilir önbellek mekanizması, sıfır sahte metrik iddia.
- **Kısıtlamalar:** TFC her modelde doğrudan hızlanma sağlamaz; model adaptörü onay vermedikçe devreye girmez.
