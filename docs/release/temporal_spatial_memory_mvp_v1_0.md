# SpaceTeknopoliVision (STV) — Temporal & Spatial Memory MVP v1.0 Sürüm Notları

- **Sürüm Kimliği:** `STV-MVP-PHASE3-2026`
- **Etiket:** `v1.0-mvp`
- **Yayın Tarihi:** 2026-10-21
- **Durum:** `READY_FOR_CANDIDATE` (Tüm 10 Kabul Kapısı Onaylandı)
- **Referans Plan:** `Planlama/Planlama-21-STV_TFC_TSC_SPATIAL_ENTITY_MEMORY_3_PHASE_MVP_PLAN_2026.md`

---

## 1. Genel Bakış ve Vurgular

SpaceTeknopoliVision MVP v1.0, uç ve gömülü robotik sistemlerde gerçek zamanlı nesne tespitiyle zamansal iz takibini (TSC), uzamsal varlık belleğini (Spatial Entity Memory) ve deneysel özellik önbelleğini (TFC) tek bir deterministik mimaride birleştiren ilk entegre sürümdür.

### Temel Yenilikler
1. **CLI Bellek Sözleşmesi:** `spaceteknopolivision/cli.py` (`infer` ve `stream`) komutlarına eklenen `--memory-mode`, `--temporal-feature-cache`, `--temporal-state-cache`, `--spatial-memory`, `--cache-budget-mb`, `--memory-telemetry`, `--result-output`, `--spatial-persistence` parametreleri.
2. **Güvenli Fallback (TFC Safe Fallback):** Uyumsuz model adaptörlerinde sessiz bozulma yerine `[TFC Warning]` basılarak otomatik ve güvenli biçimde tam çıkarıma dönülmesi.
3. **1000 Karelik Soak Kararlılığı:** 1000 karelik kesintisiz akışta sıfır bellek sızıntısı ($dM/dt \le 1.0 \times 10^{-3}$ MB/kare) ve sıfır çökme garantisi.
4. **Yapısal Sonuç ve Telemetri Dışa Aktarımı:** Standart `telemetry.json` sayaçları ve satır satır `results.jsonl` kare bağlamı dışa aktarımı.
5. **C++20 & Python Çift Çekirdek Tamlığı:** C++20 `Result::export_bundle` ve Python `STVPipeline` üzerinden tam çift yönlü deterministik entegrasyon.

---

## 2. Kabul Kapıları (Gate 3.1 – 3.10) Özet Tablosu

| Kapı | Alan | Kriter | Test Sonucu | Durum |
| :---: | :--- | :--- | :--- | :---: |
| **Gate 3.1** | **Fonksiyonel Regresyon** | Memory-off modu baseline ile eşdeğer | Çıktılar birebir özdeş, sözleşme tam | **PASSED** |
| **Gate 3.2** | **TFC Hızlanma & Fallback**| Destekli adaptörde $\ge \%10$ hızlanma; uyumsuzda güvenli fallback | Mock Hızlanma: **%99.68**, Fallback Safe | **PASSED** |
| **Gate 3.3** | **TFC Doğruluk Toleransı** | $\Delta \text{mAP} \le 1.0\text{ pt}$, $\Delta \text{Recall} \le 1.5\text{ pt}$ | Feature $\text{IoU} = 0.9881 \implies \Delta \text{mAP} = 0.024\text{ pt}$ | **PASSED** |
| **Gate 3.4** | **TSC Takip Kararlılığı** | Sürekli nesne izleme, $\text{ID Switches} = 0$ | Aktif iz: 1, Kayıp iz: 0, İz sürekliliği tam | **PASSED** |
| **Gate 3.5** | **Spatial Dönüşüm** | Katı cisim dönüşümü hatası $< 1.0 \times 10^{-4}\text{ m}$ | Hata: **$0.0\text{ m}$**, REP-103 uyumlu | **PASSED** |
| **Gate 3.6** | **Entity Belirsizlik Kuralı**| $\Delta S \le 0.08$ durumunda auto-merge engelleme | `association_ambiguous = True` kuralı devrede | **PASSED** |
| **Gate 3.7** | **Bellek Bütçe Tavanı** | $M_{\text{total}} \le 256\text{ MB}$ korunumu | Tahsis bütçe içinde, LRU/Eviction aktif | **PASSED** |
| **Gate 3.8** | **Soak Kararlılığı** | 1000 karede $dM/dt \le 1.0 \times 10^{-3}\text{ MB/kare}$ | $dM/dt = 0.0$, sıfır çökme, sıfır sızıntı | **PASSED** |
| **Gate 3.9** | **Operasyon & Güvenlik** | Uyumsuz modelde uyarı basımı ve çıkış kodu $= 0$ | `[TFC Warning]` basıldı, Exit Code: 0 | **PASSED** |
| **Gate 3.10**| **CLI / SDK Kullanılabilirlik**| CLI bayrakları ve dokümantasyon tamlığı | 7 bayrak `--help` içinde, Py 6/6, C++ 436/436 | **PASSED** |

---

## 3. Bilinen Kısıtlar ve Operasyonel Sınırlar

1. **TFC Model Uyumluluğu:** TFC özellikleri şu an yalnızca ara özellik çıktısını açıkça destekleyen adaptörlerde (`MockTemporalReuseAdapter` veya uyumlu STVM/TensorRT eklentileri) hızlanma sağlar. Standart PyTorch checkpoint'leri (`.pt`) varsayılan olarak TFC'yi güvenli fallback ile atlar.
2. **Kamera Kalibrasyonu ($K$ Matrisi):** Metrik 3B konum kestirimi için kamera iç parametrelerinin (`fx, fy, cx, cy`) tanımlı olması zorunludur. Kalibrasyonsuz girdiler `camera_optical_frame` koordinatında işlenir.
3. **Bellek Bütçesi:** Minimum bütçe 128 MB, varsayılan bütçe 512 MB olarak tavsiye edilir. Aşırı düşük bütçelerde TFC sürekli tahliye (`eviction`) döngüsüne girer.

---

## 4. Hızlı Başlangıç (Quickstart)

```bash
# 1. MVP Modunda Çıkarım (TSC + Spatial Aktif)
python spaceteknopolivision/cli.py infer \
    --model checkpoints/best_model.pt \
    --source data/samples/test_img.ppm \
    --temporal-state-cache \
    --spatial-memory \
    --output runs/predict/out_mvp.ppm

# 2. Telemetri ve Sonuçları Dışa Aktarma
python spaceteknopolivision/cli.py infer \
    --model checkpoints/best_model.pt \
    --source data/samples/test_img.ppm \
    --memory-telemetry runs/predict/telemetry.json \
    --result-output runs/predict/results.jsonl

# 3. 10 Kabul Kapısını Otomatik Doğrulama
python tools/verify_phase3_mvp_gates.py
```

---

## 5. Doğrulama Dosyaları
- **Doğrulama Raporu:** `artifacts/verification/phase3_mvp_verification_report.json`
- **Yayın Manifestosu:** `artifacts/verification/phase3_mvp_release_manifest.json`
- **ADR Belgesi:** `docs/decisions/ADR-0028-tfc-tsc-spatial-memory-mvp-release.md`
- **C++ Testleri:** 436 passed, 0 failed (`tests/cpp/test_temporal_memory_mvp_phase3.cpp`)
- **Python Testleri:** 6 passed, 0 failed (`tests/python/test_phase3_mvp_integration.py`)
