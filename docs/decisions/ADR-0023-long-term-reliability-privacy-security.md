# ADR-0023: Long-Term Reliability, Privacy, and Security

## Status
Accepted

## Context
Planlama-19 Spatial & Robotic Intelligence Master Plan 2026 (Section 20, Section 22, Section 24 Faz 22, Section 34, Section 35, Section 40 ve `SPAT-CAP-17`) gereksinimleri uyarınca; uzamsal algı, harita ve nesne belleğinin uzun vadeli çalışmalarda (**8-72 saatlik soak testleri**) kararlı ve bellek sızıntısız kalması zorunludur.

Sistem şu temel risklerle karşılaşmaktadır:
1. **Veri Bozulması ve Çökme Riski:** Harita ve oturum disk yazımları esnasında oluşabilecek elektrik kesintisi veya işletim sistemi çökmeleri dosyaları yarım bırakabilir.
2. **Gizlilik İhlalleri (Privacy Violations):** Kullanıcı ev veya çalışma ortamlarının görüntülerinin sonsuza dek saklanması veya kişisel bilgilerin (ekran metinleri, telefon numaraları, IP adresleri) genel loglara sızması gizlilik ihlallerine yol açar.
3. **Bellek Sızıntısı ve Şişmesi:** Uzun süreli çalışmada (soak run) temizlenmeyen döngüsel nesneler bellek taşmasına (OOM) neden olabilir ($dM/dt > 0$).
4. **Bozuk/Kötü Niyetli Girdiler:** Dışarıdan yüklenen sahte veya bozulmuş harita/paket dosyaları sistemin çökmesine (crash/segfault) yol açmamalıdır.
5. **Lisans Bulaşması (License Contagion):** Ürüne dahil edilen bağımlılıkların lisans kısıtlamaları (GPL/AGPL) STV'nin ticari dağıtımını tehlikeye atmamalıdır.

## Decision

### 1. Atomik Yazım ve Çökme Kurtarma (Atomic Write & Crash Recovery)
- Hiçbir kalıcı harita veya oturum dosyası doğrudan hedef dosya üzerine parça parça yazılamaz.
- Tüm yazımlar önce geçici bir dosya uzantısına (`.tmp`) yapılır, işletim sistemi disk arabelleği `fsync()` ile diske sabitlenir ve POSIX atomik `rename()` işlemiyle hedef dosyaya dönüştürülür.
- Başlangıçta tamamlanmamış `.tmp` dosyaları tespit edilirse bunlar temizlenir ve oturum otomatik olarak son tutarlı sürüme (`last consistent revision`) döndürülür.

### 2. Kriptografik Bütünlük ve Sağlama Toplamı
- Her kalıcı uzamsal paket (`.stvsmap`, `.stventities`, `.stvsession`) standart bir ikili/JSON başlığında magic bytes (`0x5356534D` 'SVSM'), şema sürümü ve verinin SHA-256 sağlama toplamını taşır.
- Sağlama toplamı eşleşmeyen veya şema sürümü uyumsuz olan dosyalar sessizce işlenmez, açıkça reddedilir.

### 3. Kullanıcı Egemenliğinde Veri Saklama ve Silme Semantiği
- Kullanıcı `RetentionPolicy` seviyesini seçebilir:
  - `FULL_RAW_VIDEO`: Tam analiz, ham video ve tüm kırpıntılar saklanır.
  - `KEYFRAMES_ONLY`: Ham video silinir, sadece SLAM keyframe'leri ve gömmeler tutulur.
  - `EMBEDDINGS_ONLY`: Pikseller tamamen silinir, sadece anonim metrik vektörler ve poz grafı kalır (Privacy-first).
  - `EPHEMERAL`: Oturum bittiğinde tüm görsel kalıntılar silinir.
- Kullanıcı onaylı silme (`purge_entity`, `purge_video`, `purge_map`) işleminde ilişkili tüm görsel ve vektörel kayıtlar temizlenir ve Vision-RAG vektör indeksi sıfırdan yeniden inşa edilir.

### 4. Gizlilik Odaklı Log Sansürleme (Log Redaction)
- `LogRedactor` bileşeni, genel sistem loglarına yazılan metinlerdeki telefon numaralarını, e-postaları, IP adreslerini, API anahtarlarını ve ham piksel dökümlerini otomatik olarak tespit edip maskeler (`[REDACTED_PHONE]`, `[REDACTED_IP]`).

### 5. Uzun Süreli Çalışma Kararlılığı (Soak Stability)
- Uzun süreli çalışma altında bellek büyüme eğimi doğrusal regresyonla denetlenir ($dM/dt \le \epsilon$).
- Dairesel tamponlar ve bellek havuzları sayesinde bellek kullanımı sabit tavanın altında tutulur.

### 6. SPDX Lisans ve SBOM Taraması
- Tüm bağımlılıklar ve harici modeller SPDX uyumlu taranır. Ticari dağıtıma engel teşkil eden lisanslar (GPL bulaşması vb.) derleme ve denetim aşamasında engellenir.

## Consequences

### Positive
- Çökme anında veri bozulması riski tamamen ortadan kalkar.
- Kullanıcı gizliliği ve PII sızıntı koruması garanti altına alınır.
- Uzun süreli soak testlerinde bellek sızıntısız kararlılık tescillenir.

### Negative
- Atomik yazım ve `fsync()` işlemi disk yazma gecikmesine küçük bir ek yük getirebilir; ancak arka plan I/O iş parçacığında yürütülerek ana SLAM döngüsünden izole edilir.
