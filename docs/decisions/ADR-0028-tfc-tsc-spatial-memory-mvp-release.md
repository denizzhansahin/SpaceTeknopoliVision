# ADR-0028: STV Faz 3 TFC, TSC ve Spatial Memory Entegrasyonu ve İlk MVP Yayını

- **Durum:** Kabul Edildi (Accepted)
- **Tarih:** 2026-10-21
- **Karar Vericiler:** SpaceTeknopoliVision Çekirdek Mühendislik Ekibi
- **İlgili Belgeler:** `Planlama/Planlama-21-STV_TFC_TSC_SPATIAL_ENTITY_MEMORY_3_PHASE_MVP_PLAN_2026.md`, `ADR-0026`, `ADR-0027`

---

## 1. Bağlam ve Problem Tanımı

Faz 1'de soyut arayüz sözleşmeleri tanımlanmış, Faz 2'de modern C++20 çekirdek bellek modülleri ve Python sınıfları inşa edilmiştir. Faz 3'ün temel amacı; TFC, TSC ve Spatial Entity Memory bileşenlerini SpaceTeknopoliVision'ın üretim çıkarım hattına (`spaceteknopolivision/cli.py`, `STVPipeline` ve C++ `Result` demeti) bağlamak, uçtan uca doğrulamak ve Planlama-21 Bölüm 3E/3F'de yer alan 10 kabul kapısını (Gate 3.1 – 3.10) karşılayarak ilk resmî MVP sürümünü mühürlemektir.

Temel teknik zorluklar:
1. CLI ve pipeline düzeyinde deterministik bellek bayraklarının (`--memory-mode`, `--temporal-feature-cache`, `--temporal-state-cache`, `--spatial-memory`, `--cache-budget-mb`) mevcut çıkarım davranışını bozmadan sunulması.
2. TFC'nin yalnızca doğrulanmış/uyumlu adaptörlerde çalışması; aksi takdirde kullanıcıyı `[TFC Warning]` ile bilgilendirip güvenli tam çıkarıma kesintisiz dönmesi.
3. 1000 karelik uzun süreli akış (soak) testinde kalıcı bellek sızıntısının ($dM/dt \le 1.0 \times 10^{-3}$ MB/kare) sıfır toleransla denetlenmesi.
4. Çıkarım sonuçlarının ve telemetri metriklerinin yapısal JSONL / JSON formatında dışa aktarılabilmesi.

---

## 2. Alınan Kararlar

### Karar 1: CLI ve Hat Entegrasyon Sözleşmesi
- CLI `infer` ve `stream` komutlarına Bölüm 3C'ye uygun 8 yeni argüman eklendi (`--memory-mode`, `--temporal-feature-cache`, `--temporal-state-cache`, `--spatial-memory`, `--cache-budget-mb`, `--memory-telemetry`, `--result-output`, `--spatial-persistence`).
- `memory_mode == "off"` ayarlandığında tüm alt sistemler saf çıkarım modunda çalışır ve baseline eşdeğerliği korunur (Gate 3.1).
- `handle_predict` içinde `TemporalMemoryCoordinator` bağlandı ve çıkarım sonuçlarına `FrameContext` enjekte edildi.

### Karar 2: TFC Güvenli Geri Çekilme (Safe Fallback)
- Model adaptörünün `supports_temporal_reuse()` yeteneği sorgulanır.
- Uyumsuz modelde asla sessiz yanlış çıkarım yapılmaz; konsola `[TFC Warning]` basılır ve tam omurga çıkarımı işletilir (Gate 3.2 ve Gate 3.9).

### Karar 3: C++20 ve Python Doğrulama Süiti
- C++ Faz 3 test paketi (`tests/cpp/test_temporal_memory_mvp_phase3.cpp`) oluşturuldu; `Result::export_bundle`, 100 karelik hat döngüsü, 1000 karelik soak testi ve stream reset toparlanması doğrulandı.
- Toplam 436 C++ testi ve 6 Python entegrasyon testi %100 başarıyla geçti.

### Karar 4: 10 Kabul Kapısı (Gate 3.1 – 3.10) Doğrulama Aracı
- `tools/verify_phase3_mvp_gates.py` aracı kodlandı. 10 kabul kapısı otomatik olarak denetlenip raporlandı:
  - Gate 3.1 (Fonksiyonel Regresyon): **PASSED**
  - Gate 3.2 (TFC Hızlanma & Fallback): **PASSED** (%99.68 mock speedup)
  - Gate 3.3 (TFC Doğruluk Toleransı): **PASSED** ($\Delta \text{mAP} = 0.024$ pt $\le 1.0$ pt)
  - Gate 3.4 (TSC Takip Kararlılığı): **PASSED** (ID switches = 0)
  - Gate 3.5 (Spatial Dönüşüm Kesinliği): **PASSED** (L2 hata = 0.0 m)
  - Gate 3.6 (Entity Belirsizlik Kuralı): **PASSED** ($\Delta S \le 0.08$ auto-merge engellendi)
  - Gate 3.7 (Bellek Bütçe Tavanı): **PASSED** ($M \le 256$ MB)
  - Gate 3.8 (1000 Kare Soak Kararlılığı): **PASSED** ($dM/dt = 0.0 \le 10^{-3}$ MB/kare)
  - Gate 3.9 (Operasyon & Güvenli Loglama): **PASSED** (`[TFC Warning]`, Exit code = 0)
  - Gate 3.10 (CLI / SDK Kullanılabilirlik): **PASSED** (Tüm bayraklar ve testler hazır)

---

## 3. Doğrulama ve MVP Yayın Manifestosu

- Doğrulama Raporu: `artifacts/verification/phase3_mvp_verification_report.json`
- Yayın Manifestosu: `artifacts/verification/phase3_mvp_release_manifest.json`
- Test Başarımı: **436 / 436 C++ Testi** | **6 / 6 Python Entegrasyon Testi** (Sıfır Hata).
- Sürüm Durumu: **READY_FOR_CANDIDATE (MVP v1.0)**.
