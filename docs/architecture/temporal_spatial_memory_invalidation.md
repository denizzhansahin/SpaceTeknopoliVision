# STV Temporal & Spatial Memory — Yaşam Döngüsü ve Geçersizleştirme (Invalidation) Kuralları

**Referans:** Planlama-21 (Bölüm 1D, 4, 7 ve 9)  
**Tarih:** 21 Ekim 2026  
**Durum:** Resmi Mimari Spesifikasyon (Faz 1)

---

## 1. TFC (Temporal Feature Cache) Yaşam Döngüsü ve Geçersizleştirme

TFC, modelin ara tensörlerini tutan geçici (ephemeral) bir önbellektir. Aşağıdaki olaylar gerçekleştiğinde veriler otomatik olarak geçersizleştirilir:

| Tetikleyici Olay | Geçersizleştirme Kapsamı | Aksiyon ve Fonksiyon | Telemetri Sayacı |
|:---|:---|:---|:---|
| **Model / Checkpoint Değişimi** | Tüm Önbellek | `clear("model_fingerprint_mismatch")` | `invalidation += N` |
| **Ön İşleme / Çözünürlük Değişimi** | İlgili Akış (`stream_id`) | `invalidate_stream(stream_id, "resolution_changed")` | `invalidation += n` |
| **Akış Kesintisi / Session Yenilenmesi** | İlgili Akış (`stream_id`) | `invalidate_stream(stream_id, "session_reset")` | `invalidation += n` |
| **Zaman Aşımı (TTL > 500 ms)** | Tekil Girdi | Girdi süresi dolmuş kabul edilir (`Miss`), üzerine yazılır | `invalidation += 1` |
| **Bellek Tavanı Aşımı ($M_{\text{TFC}} > M_{\text{cap}}$)** | En Eski Girdi | LRU (Least Recently Used) tahliyesi | `evictions += 1` |

### 1.1 Model Adaptörü Güvenlik Kilidi
Model adaptörü `supports_temporal_reuse() == false` döndürdüğünde veya sahne değişimi eşiği aşıldığında:
- TFC önbelleği baypas edilir (`CacheStatus::Unsupported`).
- Model tam çıkarım (full recompute) yapar.
- Telemetride `unsupported` sayacı artırılır; sistem asla sessizce bozuk tensör kullanmaz.

---

## 2. TSC (Temporal State Cache) Durum Makinesi ve İz Yaşam Döngüsü

TSC, her nesne izini katı bir durum makinesiyle yönetir:

```mermaid
stateDiagram-v2
    [*] --> Tentative: İlk tespit (hits = 1)
    Tentative --> Confirmed: hits >= 3 (kararlı takip)
    Tentative --> Removed: missed_frames > 2 (sahte tespit)
    Confirmed --> Lost: missed_frames >= 1 (örtülme / kayıp)
    Lost --> Confirmed: Eşleşme bulundu (Mahalanobis gate)
    Lost --> Removed: missed_frames > 30 veya dt > 1500 ms
    Removed --> [*]
```

### 2.1 Zaman Monotonikliği ve Hata Yönetimi
- **Negatif $\Delta t$ Yasağı:** $t_{\text{current}} < t_{\text{previous}}$ olduğunda sistem negatif zaman adımı atamaz (`ValueError` / `STV_ERR_TIME_REGRESSION`).
- **Sıfır $\Delta t$ Durumu:** $\Delta t = 0$ ise durum tahmini yapılmaz, mevcut durum korunur.
- **Büyük Zaman Boşluğu ($\Delta t > 1500\text{ ms}$):** Hareket modeli belirsizliği ($P$) geometrik olarak patlayacağından iz `Removed` durumuna çekilir ve dedektörden yeni iz açılması beklenir.

### 2.2 Eşleştirme Belirsizliği Kapısı ($\Delta S \le 0.08$)
İki aday nesne arasındaki eşleşme skoru farkı:
$$\Delta S = S_{\text{best}} - S_{\text{second}} \le 0.08$$
olduğunda sistem **otomatik birleştirme yapmaz**. Durum `AmbiguousHold` olarak işaretlenir ve iz ayrışana kadar takip adayları ayrı tutulur.

---

## 3. Spatial / Entity Memory Kuralları ve Kalıcılık Politikası

### 3.1 Koordinat Çerçevesi Disiplini (REP-103)
- Tüm $SE(3)$ dönüşüm matrisleri `target_from_source` sözleşmesiyle $4 \times 4$ homojen row-major formatında saklanır.
- Kamera optik çerçevesi (`camera_optical_frame`): $X$ sağa, $Y$ aşağı, $Z$ ileri.
- Robot gövde / harita çerçevesi (`robot_base_frame` / `map_frame`): $X$ ileri, $Y$ sola, $Z$ yukarı.

### 3.2 Dürüst Derinlik Kuralı
- Kalibrasyon matrisi $K$ veya stereo baz hattı ($B$) bulunmayan tekil monoküler görüntülerde mutlak metrik 3B konum saklanamaz.
- Bu tür gözlemler zorunlu olarak `UNSCALED_RELATIVE` etiketiyle saklanır veya 3B koordinat alanı `nullopt` bırakılır.

### 3.3 Kalıcılık ve Çökme Güvenliği (Crash-Safe Persistence)
- Varlık kayıtları atomik yazım (`tmp` dosyasına yazıp `rename` etme) ve `fsync` güvencesiyle diske aktarılır.
- Her kayıtta `schema_version = "1.0"`, `created_at_utc`, `source_observation_ids` ve `provenance_hash` bulunur.
