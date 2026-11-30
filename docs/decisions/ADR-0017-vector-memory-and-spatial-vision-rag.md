# ADR-0017: Vector Memory and Spatial Vision-RAG Architecture

## Durum
Kabul Edildi (Accepted) — Faz 16

## Bağlam ve Problem Tanımı
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 17, Bölüm 24 Faz 16, Bölüm 29.4 ve `SPAT-T020` gereksinimleri uyarınca; sistemin görsel hafızasındaki varlıkları (`EntityStore`), yerleri (`TopologicalMap`), olayları (`entity_events`) ve semantik ilişkileri (`SpatialSceneGraph`) doğal dil ("iPhone nerede?") veya örnek görsel kırpıntıları ile aranabilir kılması gerekmektedir.

Saf LLM veya saf dense-vektör arama sistemleri robotik uzamsal zekâ için şu ölümcül riskleri taşır:
1. **Koordinat Halüsinasyonu:** Bir varlık hafızada hiç görülmediğinde veya şu an bilinmediğinde dil modelleri "masanın üzerinde", $(0,0,0)$ veya rastgele koordinat uydurabilir (hallucination).
2. **Kosinüs Benzerliği Fiziksel Kimlik Kanıtı Değildir:** Benzer iki telefon aynı sınıf/model olduğu için yüksek kosinüs benzerliğine sahip olabilir; ancak farklı fiziksel nesnelerdir.
3. **Model/Boyut Çorbası:** Farklı gömme modellerinden (örn. 256-d vs 512-d) gelen vektörler aynı indeks uzayında sessizce karıştırılırsa arama anlamsızlaşır.
4. **Bozuk/Bayat İndeks Yanılsaması (`SPAT-T020`):** Vektör indeksi veya gömme veritabanı bozulduğunda sessizce yanlış sonuç döndürülmemeli, durum açıkça raporlanmalı ve yeniden oluşturma talep edilmelidir.

## Kararlar

### 1. Vektör Gömme Standardı (`EmbeddingRecord` ve `EmbeddingManifest`)
Her vektör gömme kaydı zorunlu olarak model metaverisi taşır:
- `embedding_id`, `entity_id` (opsiyonel), `observation_id`, `map_revision`
- `model_id`, `model_version`, `dimension`, `metric` (`COSINE`, `L2`, `DOT`)
- Normalize durum bayrağı ve zaman damgası (`created_at_ns`).
Farklı `model_id` veya `dimension` değerine sahip vektörlerin aynı arama indeksine eklenmesi yasaktır; tip ve boyut doğrulaması yapılır.

### 2. C++20 Sıfır-Yığın Vektör İndeks Adaptörü (`VectorIndex`)
- Performans kritik kısımlar için C++20 standardında SIMD ve döngü açma dostu kosinüs/L2 mesafe hesaplayıcısı.
- Min-heap tabanlı $O(N \log K)$ sıralı top-$k$ getirme.
- Zaman damgası (`min_ts`, `max_ts`) ve varlık filtresi (`entity_id_hash`) ile tek geçişli sorgulama.

### 3. Hibrit Getirme (Spatial Hybrid Retrieval)
Sorgulama iki aşamalı hibrit mimari ile çalışır:
1. **Semantik & Vektörel Benzerlik:** Doğal dil sorgusu veya görsel kırpıntı üzerinden kosinüs benzerliği ile aday gömmeler listelenir.
2. **Sembolik & Uzamsal Filtreler (SQL/Graph):** Varlık takma adları (`user_aliases`), son görülme zaman aralığı (`time_scope`), oda hiyerarşisi (`room_id`) ve varlık durumu (`object_state`) kısıtları uygulanır.

### 4. Çok-Kriterli Kanıt Füzyonu (Multi-Criteria Evidence Ranking)
Aday kanıtlar yalnız benzerliğe göre değil, şu kompozit formülle sıralanır:
\[
S_i = \alpha s_i + \beta q_i + \gamma r_i - \delta d_i
\]
Burada:
- $s_i \in [0, 1]$: Alaka / kosinüs benzerliği skoru
- $q_i \in [0, 1]$: Güven / kanıt kalitesi
- $r_i \in [0, 1]$: Kaynak güvenilirliği (`OBSERVED` = 1.0, `DERIVED` = 0.8, `PREDICTED` = 0.5)
- $d_i \in [0, 1]$: Bayatlık sönümlemesi (zaman damgası uzaklığı)

### 5. Kesin Zeminleme ve Sıfır-Halüsinasyon İlkesi (Strict Grounding)
- Yapılandırılmış hafızada (`EntityStore`) gözlem kanıtı bulunmayan hiçbir nesne için metre koordinatı uydurulamaz.
- Kanıt yoksa `status = NO_EVIDENCE` döndürülür ve durum açıkça belirtilir.
- Çıktılar mutlaka son görülme zamanı, 3D dünya pozu ($x,y,z$), belirsizlik kovaryansı, oda adı ve kanıt kare referansı içerir.

### 6. `SPAT-T020` Depo Bozulma ve Tazelik Politikası
- İndeks kontrol toplamı (checksum) veya model uyumu bozulduğunda sistem sessizce hata yutmaz.
- `INDEX_STALE_OR_CORRUPT` durumu üretilir ve güvenli `rebuild_index` uyarısı verilir; sahte cevap üretilmez.

## Sonuçlar ve Uyumluluk
- `SPAT-CAP-11` (Vector Memory and Spatial Vision-RAG) gereksinimleri tam karşılanır.
- `SPAT-T020` doğrulanır.
- Önceki Faz 1-15 yetenekleri ile tam geriye dönük uyumludur.
