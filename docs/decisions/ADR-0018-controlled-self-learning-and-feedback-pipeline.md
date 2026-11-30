# ADR-0018: Controlled Self-Learning and Model/Data Feedback Pipeline

## Durum
Kabul Edildi (Accepted) — Faz 17

## Bağlam ve Problem Tanımı
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 16 ("Artımlı bellek, aktif öğrenme ve insan geri bildirimi"), Bölüm 24 Faz 17 ve Bölüm 29.4 gereksinimleri uyarınca; uzamsal robotik görme sisteminin zamanla yeni ortamları, nesneleri ve durumları öğrenebilmesi, ancak bunu kontrolsüz bir şekilde canlı çıkarım esnasında ağırlık değiştirerek yapmaması şarttır.

Canlı robotik sistemlerde kontrolsüz "continual learning":
1. **Unutma Felaketi (Catastrophic Forgetting):** Yeni görülen nesnelerin ağırlıkları eğitilirken eski temel yeteneklerin bozulmasına yol açar.
2. **Sözde-Etiket Kendi Kendini Pekiştirmesi (Confirmation Bias):** Modelin yanlış tahmini doğru kabul edilip eğitime sokulduğunda hata büyüyerek devam eder.
3. **Bölüt Sızıntısı (Split Leakage):** Video kareleri rastgele train/test setine bölünürse, aynı video sekansından gelen ardışık kareler test setine düşer ve model ezber yaparak yapay yüksek metrik üretir.
4. **Annotasyon Bütçesi İsrafı:** Neredeyse aynı olan ardışık video kareleri aktif öğrenme kuyruğunu doldurur.

## Kararlar

### 1. Çevrimiçi Bellek ile Çevrimdışı Model Ağırlığı Ayrımı
- **Online Memory Learning:** Canlı çıkarım sırasında model ağırlıkları sabittir (`frozen`). Yeni gözlemler, açık-küme keşifleri, 3D surfeller ve olaylar yerel bellek katmanlarında (`EntityStore`, `MultiViewBank`, `VectorMemoryStore`) birikir.
- **Offline Controlled Model Learning:** Yalnızca insan tarafından onaylanmış (`human-in-the-loop`) örnekler kontrollü eğitim hattına alınır.

### 2. Çok Kriterli Aktif Öğrenme Edinim Fonksiyonu ($A(x)$)
Örnek seçimi yalnız belirsizliğe değil, şu normalize formüle dayanır:
\[
A(x) = \frac{w_u u(x) + w_d d(x; S) + w_a a(x) + w_g g(x)}{c(x) + \epsilon}
\]
- $u(x)$: Belirsizlik skoru (uncertainty)
- $d(x; S)$: Mevcut bellek kümesine göre algısal çeşitlilik (diversity)
- $a(x)$: Model uyuşmazlığı (disagreement)
- $g(x)$: Harita ve mekânsal kapsama açığı (coverage deficit)
- $c(x)$: İnceleme ve etiketleme maliyeti (labeling cost)

### 3. Yakın-Kopya ve Sekans Kotası Koruması
- Bit popcount Hamming mesafesi ($\le 4$) veya kosinüs benzerliği ($> 0.95$) olan kareler yakın-kopya (`near-duplicate`) olarak kuyruğa alınmaz.
- Tek bir video sekansından seçilecek maksimum kare sayısı (`max_per_sequence`, varsayılan: 5) ile sınırlandırılır.

### 4. Sekans ve Konum Düzeyinde Bölüt İzolasyonu (Split Leakage Guard)
- Eğitim/Doğrulama/Test (Train/Val/Test) bölütleri kesinlikle `sequence_id`, `session_id` veya `site_id` bazında ayrılır.
- Aynı sekansa ait hiçbir kare hem eğitim hem doğrulama/test setinde yer alamaz.
- `SpatialSplitLeakageGuard` her veri seti dışa aktarımında sızıntı denetimi yapar; sızıntı tespitinde işlemi durdurur (`SplitLeakageError`).

### 5. İnsan İnceleme ve Ret Nedenleri Taksonomisi
- Her aday örnek insan incelemesine tabi tutulur:
  - `ACCEPTED`: Doğrulanmış etiket atanır ve açık onay (`consent`) ile veri setine girer.
  - `REJECTED`: `BLUR_OR_LOW_QUALITY`, `FALSE_POSITIVE`, `DUPLICATE`, `PRIVACY_CONCERN`, `OUT_OF_DOMAIN`, `LABEL_AMBIGUOUS` nedenlerinden biriyle işaretlenir ve eğitimden çıkarılır.

### 6. Kalite Kapısı ve Model Geri Alma (Rollback Gate)
- Aday model eğitildiğinde mevcut regresyon görev paketinde (`baseline benchmark`) test edilir.
- Eski görevlerde doğruluk veya mAP kaybı eşik toleransını ($> 0.01$) aşarsa model yayını durdurulur (`release_approved = False`).
- Sistem otomatik olarak önceki kararlı kontrol noktasına (`checkpoint rollback`) döner.

## Sonuçlar ve Uyumluluk
- `SPAT-CAP-12` (Controlled Self-Learning & Model/Data Feedback) mimari gereksinimleri tam karşılanır.
- Faz 1-16 arası tüm modüllerle tam uyumludur.
