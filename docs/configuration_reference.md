# SpaceTeknopoliVision - Kullanıcı Yapılandırma Referansı (Configuration Reference)

Bu belge, SpaceTeknopoliVision (STV) çalışma zamanı, donanım arka uçları, bellek bütçeleri ve çıkarım davranışlarını kontrol eden tüm ortam değişkenlerini ve yapılandırma seçeneklerini açıklar.

---

## 1. Ortam Değişkenleri (Environment Variables)

| Değişken Adı | Varsayılan Değer | Geçerli Değerler | Açıklama |
| :--- | :---: | :---: | :--- |
| `STV_BACKEND` | `auto` | `auto`, `cpu`, `cuda`, `mps`, `vulkan` | Operatör yürütme arka ucunu zorlar. `auto` durumunda `DeviceCostModel` en düşük gecikmeli cihazı seçer. |
| `STV_NUM_THREADS` | Otomatik (Çekirdek sayısı) | Pozitif tamsayı | CPU operatörleri ve OpenMP iş parçacığı havuzu için azami eşzamanlı iş parçacığı sayısı. |
| `STV_SCRATCH_BUDGET_MB` | `64` | `4` - `1024` | Her video akışı veya grafiği için statik scratch arena bellek tavanı (MB). Heap tahsisatını önler. |
| `STV_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARN`, `ERROR` | Çalışma zamanı telemetri ve günlükleme ayrıntı düzeyi. |
| `STV_QUANT_DRIFT_GATE` | `0.02` | `0.001` - `0.10` | INT8 kuantizasyon sonrası kabul edilebilir azami görev başarım sapması $\Delta_m$. Aşılırsa FP32'ye geri döner. |
| `STV_BACKPRESSURE_POLICY` | `drop_oldest` | `drop_oldest`, `drop_newest`, `reject` | Çıkarım kuyruğu doygunluğa ulaştığında uygulanacak geri basınç çerçeve düşürme politikası. |
| `STV_UNIFIED_MEMORY` | `auto` | `auto`, `0`, `1` | Apple Silicon gibi birleşik bellek mimarilerinde sıfır-kopyalama (zero-copy) tensör paylaşımını zorlar. |

---

## 2. Programatik Yapılandırma

### Python Örneği:
```python
from spaceteknopolivision.scheduler import DeviceCostModel, BackpressureController
from spaceteknopolivision.runtime import STVMRuntime

# 1. Maliyet modeli üzerinden cihaz yerleşimi yapılandırma
cost_model = DeviceCostModel()
best_dev, cost = cost_model.select_optimal_placement(
    operator_name="heavy_conv",
    flops=1e10,
    tensor_bytes=4 * 1024 * 1024,
    current_device="cpu",
    candidate_devices=["cpu", "cuda", "mps"],
    unified_memory=True
)

# 2. Akış doygunluğu için geri basınç yöneticisi
controller = BackpressureController(
    max_queue_size=16,
    drop_policy="drop_oldest",
    high_watermark=0.85
)
```

### C++20 Örneği:
```cpp
#include "stv/vision/graph/graph.hpp"
#include "stv/scheduler/cancellation_token.hpp"

stv::vision::graph::VisionGraph graph;
stv::scheduler::CancellationTokenSource cancel_source;

// İptal denetimli yürütme
stv::vision::graph::OpContext ctx{
    .frame_id = 100,
    .timestamp_ns = 1700000000000,
    .stream_id = 1,
    .scratch_data = arena_ptr,
    .scratch_bytes = 64 * 1024 * 1024
};

auto status = graph.execute(ctx);
if (!status.ok()) {
    // Hata yönetimi
}
```

---

## 3. Donanım Seviyesi Öneriler

1. **Apple Silicon (M1/M2/M3/M4)**:
   - `STV_UNIFIED_MEMORY=1` kullanarak CPU ve Metal (MPS) arasındaki gereksiz PCIe/bellek kopyalama gecikmelerini sıfıra indirin.
2. **CUDA Sunucuları**:
   - Küçük tensörlü önişlemlerde (ör. < 1MB) CPU üzerinde kalın; transfer maliyetinin hesaplamayı aştığı durumlarda `DeviceCostModel` otomatik yerleşim yapar.
3. **Gömülü / Kenar Cihazlar (Edge Linux ARM64)**:
   - `STV_SCRATCH_BUDGET_MB=16` olarak sınırlandırarak OOM killer riskini bertaraf edin.
