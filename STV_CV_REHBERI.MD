# 👁️ STV-CV: Yerel Bilgisayarlı Görü ve Görüntü İşleme Motoru Master Rehberi
## SpaceTeknopoliVision Sıfır-Bağımlılık C++20 & Python CV Alt-Mimarisi

---

### 1. Giriş ve Mimari Vizyon

**STV-CV**, SpaceTeknopoliVision projesinin görüntü işleme, diferansiyel hareket analizi, projektif geometri, radyometri ve morfoloji ihtiyaçlarını karşılamak üzere sıfırdan geliştirilmiş **tamamen bağımsız ve telifsiz** bir bilgisayarlı görü motorudur.

Modern yapay zeka ve kenar cihaz (Edge AI / Mobil SoC) vizyonunda, harici hantal kütüphanelere duyulan bağımlılık hem ikili dosya (binary) boyutunu şişirmekte hem de bellek kopyalama (host-to-device copy overhead) maliyetleri yaratmaktadır. STV-CV bu sorunları kökten çözmek için tasarlanmıştır:

- **Sıfır Harici Görü Kütüphanesi Bağımlılığı:** Harici görüntü işleme kütüphanelerine hiçbir bağımlılık yoktur. Tüm çekirdek algoritmalar saf C++20 SIMD optimizasyonlarıyla ve saf NumPy/Vektörize matematik rutinleriyle yazılmıştır.
- **DLPack & Sıfır-Kopya (Zero-Copy) Entegrasyonu:** STV Tensor mimarisi, PyTorch ve Metal/MPS donanımları arasında veriyi bellekte yeniden kopyalamadan paylaşır.
- **Dahili Format Desteği:** Ham RGB/BGR bayt tamponları, PPM (P6) ve dahili sıkıştırmasız formatlar doğrudan C++ işaretçileri üzerinden işlenir.
- **Mobil ve Kenar Donanım Hazırlığı:** Apple Silicon NEON, Vulkan Compute ve ARM Mali/Adreno hedeflerine yönelik mikro-mimari seviyesinde önbellek dostu (cache-friendly) tasarlanmıştır.

---

### 2. STV-CV 16 Temel Çekirdek Özelliği ve Matematiksel Temelleri

STV-CV, `Planlama-Bölüm-17-2.MD` spesifikasyonunda tanımlanan 16 üst düzey görüntü işleme motorunu eksiksiz içerir:

```mermaid
flowchart TD
    subgraph STV_CV_MIMARISI["STV-CV Çekirdek Mimarisi"]
        direction TB
        subgraph FAZ1["Faz 1: Temel Radyometri ve Kafes Morfolojisi"]
            O1["Özellik 1: S1/S2 İntegral Tensörleri O(1)"]
            O2["Özellik 2: Kılavuzlu Kenar Koruyucu & Bilateral Filtre"]
            O4["Özellik 4: Dinamik Eşikleme (Otsu / Kapur / Sauvola)"]
            O5["Özellik 5: Van Herk / Gil-Werman O(1) Morfoloji"]
            O6["Özellik 6: Kırpılmış Histogram CLAHE Radyometrisi"]
            O13["Özellik 13: CIELab & Analitik CIEDE2000 Metriği"]
        end

        subgraph FAZ2["Faz 2: Ayrık Diferansiyel Geometri ve Primitifler"]
            O3["Özellik 3: Scharr Gradyanları & Trigonometrisiz NMS"]
            O7["Özellik 7: BBDT Bağlantılı Bileşenler & 7 Hu Momenti"]
            O8["Özellik 8: Kesin Parabol Alt-Zarfı 2D EDT & Havza Tohumları"]
            O15["Özellik 15: Gradyan-Yönlü Radon-Hough Doğru ve Çember"]
        end

        subgraph FAZ3["Faz 3: İleri Projektif Geometri ve Diferansiyel Akış"]
            O9["Özellik 9: Yapı Tensörü & 2D Taylor-Hessian Alt-Piksel Köşeler"]
            O10["Özellik 10: Piramitsel Ters-Kompozisyonel LK Optik Akış"]
            O11["Özellik 11: Hartley SVD DLT Homografi & Bilineer Warp"]
            O12["Özellik 12: Brown-Conrady Lens Distorsiyonu & Q16.16 LUT"]
            O14["Özellik 14: O(1) İntegral Hızlı ZNCC Şablon Eşleme"]
            O16["Özellik 16: Dirichlet Poisson PDE & Red-Black SOR Klonlama"]
        end
    end
```

---

#### 2.1 Özellik 1: Tek Geçişli $S_1, S_2$ İntegral Tensörleri ($\mathcal{O}(1)$ Yerel Momentler)
- **Matematik:**
  Herhangi bir $[x_1, x_2] \times [y_1, y_2]$ kutusundaki toplam ve kare toplam:
  $$S_1(x, y) = I(x, y) + S_1(x-1, y) + S_1(x, y-1) - S_1(x-1, y-1)$$
  $$S_2(x, y) = I^2(x, y) + S_2(x-1, y) + S_2(x, y-1) - S_2(x-1, y-1)$$
  Kutu içi yerel ortalama ve varyans kutu boyutundan bağımsız olarak $\mathcal{O}(1)$ zamanda çıkarılır:
  $$\mu = \frac{\Delta S_1}{N}, \quad \sigma^2 = \frac{\Delta S_2}{N} - \mu^2$$
- **C++ Başlığı:** `stv/cv/integral_tensor.hpp`
- **İşlev:** `compute_integral_s1_s2()`, `query_box_moments()`

---

#### 2.2 Özellik 2: $\mathcal{O}(1)$ Kılavuzlu Kenar Koruyucu ve SIMD Bilateral Filtre
- **Matematik:**
  Kılavuz $I$ ve hedef $p$ arasında yerel lineer model: $q_i = a_k I_i + b_k$.
  Katsayılar $a_k = \frac{\text{cov}(I, p)}{\sigma_I^2 + \epsilon}$, $b_k = \bar{p} - a_k \bar{I}$ formülleri integral tensörleri ile $\mathcal{O}(1)$ sürede çözülür.
  SIMD Bilateral filtre: Uzamsal Gauss ağırlığı ile yoğunluk fotometrik ağırlığı $e^{-\frac{|I_p - I_q|^2}{2\sigma_r^2}}$ birlikte uygulanarak kenarlar bulanıklaştırılmadan gürültü yok edilir.
- **C++ Başlığı:** `stv/cv/guided_bilateral_filter.hpp`

---

#### 2.3 Özellik 3: Scharr Gradyanları ve Trigonometrisiz NMS
- **Matematik:**
  Klasik Sobel operatörünün açısal hatasını ($>8^\circ$) minimuma indiren Scharr çekirdekleri:
  $$K_x = \begin{bmatrix} -3 & 0 & 3 \\ -10 & 0 & 10 \\ -3 & 0 & 3 \end{bmatrix}, \quad K_y = \begin{bmatrix} -3 & -10 & -3 \\ 0 & 0 & 0 \\ 3 & 10 & 3 \end{bmatrix}$$
  Ters tanjant ($\arctan$) işlemcisini çalıştırmadan, tam sayı çarpmalarıyla $22.5^\circ$ ve $67.5^\circ$ sektör karşılaştırması yapılır:
  $|g_y| \le (\sqrt{2}-1) |g_x| \approx 106 |g_x| / 256 \implies 0^\circ$ yönü.
- **C++ Başlığı:** `stv/cv/canny_scharr_edge.hpp`

---

#### 2.4 Özellik 4: Otsu, Kapur Entropi ve Sauvola Dinamik Eşikleme
- **Matematik:**
  - **Otsu:** Sınıflar arası varyansı $\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t) - \mu_1(t))^2$ maksimize eder.
  - **Kapur:** Siyah ve beyaz bölgelerin Shannon entropileri toplamını $H(t) = H_A(t) + H_B(t)$ maksimize eder.
  - **Sauvola:** Düşük kontrastlı metin ve tarla yapraklarındaki leke segmentasyonunda yerel eşik $T(x, y) = \mu(x, y) \left[ 1 + k \left( \frac{\sigma(x, y)}{R} - 1 \right) \right]$. İntegral tensör sayesinde $\mathcal{O}(1)$ çalışır.
- **C++ Başlığı:** `stv/cv/adaptive_threshold.hpp`

---

#### 2.5 Özellik 5: Van Herk / Gil-Werman $\mathcal{O}(1)$ Önek/Sonek Kafes Morfolojisi
- **Matematik:**
  Çekirdek boyutu $K$ ne kadar büyük olursa olsun (örneğin $K=121$), görüntüyü $K$ boyutlu bloklara bölerek önek (prefix) maksimumu $P[i]$ ve sonek (suffix) maksimumu $S[i]$ kafesi çıkarır.
  Aşınma (erosion) ve genişleme (dilation) piksel başına yalnızca $3$ karşılaştırma ile $\mathcal{O}(1)$ zamanda tamamlanır!
- **C++ Başlığı:** `stv/cv/morphology_vanherk.hpp`

---

#### 2.6 Özellik 6: Kırpılmış Histogram ve Bilineer Enterpolasyonlu CLAHE
- **Matematik:**
  Görüntüyü $8 \times 8$ yerel bloklara böler, her blokta yerel histogram hesaplanır.
  `clip_limit` değerini aşan frekanslar eşit olarak tabana dağıtılır. Kümülatif dağılım fonksiyonu (CDF) çıkarıldıktan sonra blok sınırları 2D bilineer enterpolasyon ile yumuşatılarak blok dikiş izleri tamamen yok edilir.
- **C++ Başlığı:** `stv/cv/clahe_radiometry.hpp`

---

#### 2.7 Özellik 7: BBDT Bağlantılı Bileşenler ve 7 Hu Momenti
- **Matematik:**
  $2 \times 2$ blok tabanlı BBDT (Block-Based Decision Tree) ve Disjoint-Set Union (DSU) ile tek geçişte etiketleme yapılır.
  Yeşil teoremine dayalı kontur atalet tensörü ve ölçek/rotasyon/yansıma değişmezi 7 Hu Momenti hesaplanır. $\text{Hu}_7$ işareti kiraliteyi (sağ/sol yönlülük) belirler.
- **C++ Başlığı:** `stv/cv/connected_components_bbdt.hpp`

---

#### 2.8 Özellik 8: Felzenszwalb-Huttenlocher $\mathcal{O}(N)$ Kesin Parabolik 2D EDT
- **Matematik:**
  Öklid Mesafe Dönüşümü (EDT):
  $$D(x) = \min_{x'} \left( (x - x')^2 + f(x') \right)$$
  Parabollerin kesişim noktaları tek boyutlu iki geçişte (önce satırlar, sonra sütunlar) monoton kuyruk ile çözülerek kesin Öklid mesafesi $\mathcal{O}(W \times H)$ zamanda elde edilir.
  Yerel mesafe tepe noktalarından havza tohumları (watershed seeds) çıkarılır.
- **C++ Başlığı:** `stv/cv/distance_transform_edt.hpp`

---

#### 2.9 Özellik 9: Yapı Tensörü ve 2D Taylor-Hessian Alt-Piksel Köşeler
- **Matematik:**
  Piksel köşelerindeki yapı tensörü $\mathbf{M} = \sum_{\mathcal{W}} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix} = \begin{bmatrix} A & C \\ C & B \end{bmatrix}$.
  Shi-Tomasi skoru $\lambda_{\min} = 0.5 \left( (A+B) - \sqrt{(A-B)^2 + 4C^2} \right)$.
  Yerel tepe noktalarında $3 \times 3$ komşulukta 2D Taylor kuadratik yüzeyi çözülür:
  $$\boldsymbol{\delta}^* = -\mathbf{H}_R^{-1} \nabla R = -\begin{bmatrix} R_{xx} & R_{xy} \\ R_{xy} & R_{yy} \end{bmatrix}^{-1} \begin{bmatrix} R_x \\ R_y \end{bmatrix}$$
  Köşe koordinatı $\mathbf{x}^* = \mathbf{x} + \boldsymbol{\delta}^*$ formülüyle $0.02\text{ piksel}$ alt-piksel hassasiyetine ulaştırılır.
- **C++ Başlığı:** `stv/cv/structure_tensor_corners.hpp`

---

#### 2.10 Özellik 10: Piramitsel Ters-Kompozisyonel Lucas-Kanade Optik Akış
- **Matematik:**
  Gauss görüntü piramidi inşa edilir. Şablon karesindeki gradyanlar ve Hessian matrisi $\mathbf{M} = \sum \nabla I_t \nabla I_t^T$ sadece 1 kez ters çevrilir ($\mathbf{M}^{-1}$).
  Her iterasyonda hedef kare $I_{t+1}$ üzerindeki hata vektörü ile Gauss-Newton adımı güncellenir:
  $$\Delta \mathbf{v} = -\mathbf{M}^{-1} \sum \nabla I_t \cdot \left( I_{t+1}(\mathbf{x} + \mathbf{v}) - I_t(\mathbf{x}) \right)$$
  **İleri-Geri (Forward-Backward) Tutarlılık Kontrolü:** Nokta $t \to t+1$ yönünde takip edildikten sonra tersine $t+1 \to t$ yönünde geriye takip edilir. Eğer $\|\mathbf{x}_t - \hat{\mathbf{x}}_t\|_2 > 1.5\text{ px}$ ise nokta elenerek yanlış takiplere izin verilmez.
- **C++ Başlığı:** `stv/cv/pyramidal_lk_optical_flow.hpp`

---

#### 2.11 Özellik 11: $SL(3)$ Projektif Homografi, Hartley SVD DLT ve Bilineer Warp
- **Matematik:**
  Koordinatlar Hartley izotropik dönüşümüyle ağırlık merkezi orijine ve ortalama uzaklık $\sqrt{2}$'ye çekilecek şekilde ön-koşullandırılır.
  $2N \times 9$ boyutlu $\mathbf{A} \mathbf{h} = \mathbf{0}$ sistemi Jacobi SVD ile çözülerek $3 \times 3$ homografi matrisi $\mathbf{H}$ elde edilir. RANSAC ile aykırı değerler ayıklanır.
  Ters haritalama $\mathbf{x}_{\text{src}} \sim \mathbf{H}^{-1} \mathbf{x}_{\text{dst}}$ ile bilineer enterpolasyon uygulanır.
- **C++ Başlığı:** `stv/cv/projective_homography_dlt.hpp`

---

#### 2.12 Özellik 12: Brown-Conrady Lens Distorsiyonu ve Q16.16 LUT
- **Matematik:**
  Kamera iç parametreleri $f_x, f_y, c_x, c_y$ ve distorsiyon katsayıları $k_1, k_2, k_3, p_1, p_2$:
  $$x' = x (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2 p_1 x y + p_2 (r^2 + 2 x^2)$$
  $$y' = y (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1 (r^2 + 2 y^2) + 2 p_2 x y$$
  Her çıkış pikseli için kaynak koordinatları tamsayı ve 16-bit kesirli bileşenlere dönüştürülerek önceden oluşturulmuş `UndistortMapQ16` tablosunda saklanır. Çalışma zamanında sıfır kayan nokta maliyeti ile doğrudan SIMD tamsayı ağırlıklandırması yapılır.
- **C++ Başlığı:** `stv/cv/lens_undistort_lut.hpp`

---

#### 2.13 Özellik 13: CIELab Renk Uzayı ve Analitik CIEDE2000 $\Delta E_{00}$
- **Matematik:**
  sRGB $\to$ Doğrusal RGB $\to$ CIE XYZ $\to$ CIELab dönüşümü.
  İnsan gözünün algısal renk farkını modelleyen analitik CIEDE2000 metriği: Kroma farkı $\Delta C'$, ton farkı $\Delta H'$, parlaklık farkı $\Delta L'$ ve ton rotasyon terimi $R_T$ ile $\Delta E_{00} \le 1.0$ olan renkler insan gözü için farksız kabul edilir.
- **C++ Başlığı:** `stv/cv/perceptual_color_lab.hpp`

---

#### 2.14 Özellik 14: $\mathcal{O}(1)$ İntegral Destekli Hızlı ZNCC Şablon Eşleme
- **Matematik:**
  Sıfır Ortalamalı Normalize Çapraz Korelasyon (ZNCC):
  $$Z(x, y) = \frac{\sum_{u,v} (I(x+u, y+v) - \mu_I) \cdot (T(u,v) - \mu_T)}{\sqrt{\sigma_I^2 \cdot \sigma_T^2}}$$
  Şablon $T$ önceden normalize edilir ($\sum \tilde{T} = 0, \sum \tilde{T}^2 = 1$). Görüntünün yerel enerjisi $\sigma_I^2$ ise Özellik 1'deki $S_1, S_2$ integral tensörlerinden $\mathcal{O}(1)$ zamanda okunur. Böylece ZNCC, şablon boyutundan bağımsız devasa bir hızlanma kazanır.
- **C++ Başlığı:** `stv/cv/template_matcher_zncc.hpp`

---

#### 2.15 Özellik 15: Kutupsal Hesse $\mathcal{O}(1)$ Gradyan-Yönlü Radon-Hough Doğru ve Çember
- **Matematik:**
  Doğrular için Hesse normal formu $\rho = x \cos\theta + y \sin\theta$.
  Kenar gradyan açısı $\theta_g = \arctan(g_y / g_x)$ kullanılarak $180^\circ$ taramak yerine doğrudan $\theta = \theta_g \pm 90^\circ$ açısındaki tek bir $\rho$ akümülatör hücresi $\mathcal{O}(1)$ zamanda oylanır. Çemberler için gradyan yönündeki yarıçap ışınları oylanarak merkez $(c_x, c_y)$ ve yarıçap $r$ tespit edilir.
- **C++ Başlığı:** `stv/cv/hough_radon_primitives.hpp`

---

#### 2.16 Özellik 16: Dirichlet Poisson PDE ve Red-Black SOR Dikişsiz Klonlama
- **Matematik:**
  Klonlanacak bölge $\Omega$ üzerinde kılavuz vektör alanı $\mathbf{v}$ (kaynak görüntünün gradyanları) korunarak Dirichlet sınır koşullu Poisson diferansiyel denklemi çözülür:
  $$\Delta f = \text{div}(\mathbf{v}) \quad \text{iç bölgede } \Omega, \quad f = I_{\text{target}} \quad \text{sınırda } \partial\Omega$$
  **Red-Black Successive Over-Relaxation (SOR):**
  Pikseller kırmızı ($(x+y)\%2=0$) ve siyah ($(x+y)\%2=1$) dama tahtası şeklinde ayrıştırılır.
  $\omega = 1.85$ katsayısı ile 30-40 adımda sınır dikiş izi tamamen sıfırlanmış pürüzsüz kaynak-hedef harmanlaması elde edilir.
- **C++ Başlığı:** `stv/cv/poisson_seamless_blender.hpp`

---

### 3. Python SDK Kullanım Rehberi (`spaceteknopolivision.cv`)

Tüm C++20 çekirdek rutinleri Python tarafında `spaceteknopolivision.cv` altında doğrudan çağrılabilir:

```python
import numpy as np
import spaceteknopolivision.cv as stv_cv

# 1. Görüntü Okuma ve Yazma (Sıfır Bağımlılık)
img = stv_cv.imread("tarla.png")

# 2. Renk Uzayı Dönüşümü
rgb = stv_cv.bgr2rgb(img)
gray = stv_cv.bgr2gray(img)

# 3. İleri Köşe Tespiti (2D Taylor-Hessian Alt-Piksel)
corners = stv_cv.detect_subpixel_corners(gray, max_corners=100, quality_level=0.01)
print(f"Tespit edilen alt-piksel köşe sayısı: {len(corners)}")

# 4. Piramitsel Optik Akış Takibi (Lucas-Kanade)
next_img = stv_cv.imread("tarla_sonraki_kare.png")
tracked_pts, status = stv_cv.calc_optical_flow_pyr_lk(img, next_img, corners, win_size=15, max_level=3)
valid_pts = tracked_pts[status == 1]

# 5. Projektif Homografi ve Perspektif Bükme
H, inliers = stv_cv.estimate_homography(corners[:10], valid_pts[:10], ransac_thresh=2.0)
if H is not None:
    warped = stv_cv.warp_perspective(img, H, (640, 640))

# 6. Kamera Lens Distorsiyonunu Düzeltme (Brown-Conrady)
K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
dist_coeffs = [-0.15, 0.05, 0.001, -0.001, 0.0]
undistorted = stv_cv.undistort_image(img, K, dist_coeffs)

# 7. Hızlı ZNCC Şablon Eşleme
yaprak_sablonu = img[100:150, 120:170]
score_map, info = stv_cv.match_template_zncc(img, yaprak_sablonu)
print(f"En yüksek eşleşme skoru: {info['max_val']:.3f} Konum: {info['max_loc']}")

# 8. Poisson Dikişsiz Klonlama (Sentetik Veri Çoğaltma)
hastalik_yamasi = img[100:140, 100:140]
maske = np.full((40, 40), 255, dtype=np.uint8)
hedef_canvas = stv_cv.imread("temiz_yaprak.png")
blended = stv_cv.blend_poisson_seamless(hastalik_yamasi, hedef_canvas, maske, offset=(80, 80))

# 9. Sonucu Kaydetme
stv_cv.imwrite("blended_cikti.png", blended)
```

---

### 4. VisionEngine Sistem Entegrasyonu

`VisionEngine`, STV-CV motorlarını doğrudan üst seviye bir API ile sunar:

```python
from spaceteknopolivision.engine.vision_engine import VisionEngine

# Model yüklemeden sadece görüntü işleme ve optik analiz için çalıştırma:
engine = VisionEngine()

# Kamera distorsiyon giderme
clean_frame = engine.undistort_camera("kamera_kare.png", K, dist_coeffs)

# Alt-piksel köşe tespiti
corners = engine.detect_corners(clean_frame, max_corners=200)

# Zamansal hareket ve optik akış takibi
next_pts, status = engine.track_optical_flow(clean_frame, "kamera_kare_2.png", corners)

# Dikişsiz leke klonlama
sentetik_veri = engine.poisson_blend("hastalik_lekesi.png", "saglikli_yaprak.png", "maske.png", offset=(50, 50))
```

---

### 5. Test, Doğrulama ve Ekosistem Olgunluk Durumu

STV-CV bağımsız görsel ekosistemi, Plan 17.2, Plan 17.3 (42 modül) ve Bölüm 17.4 (Faz X0 - Faz X9) mimari genişletmeleriyle endüstri standardı seviyede doğrulanmıştır:

- **C++20 Birim Testleri:** `228 / 228 test %100 BAŞARILI` (Ortalama çalışma süresi: `~450 ms`).
- **Python Birim Testleri:** `327 / 327 test %100 BAŞARILI` (Birim, entegrasyon, regresyon, dayanıklılık testleri).
- **Toplam Test Paketi:** **555 / 555 test kusursuz geçmektedir (%100 Başarı).**
- **Master Sürüm Kapısı (Release Gate):** `7 / 7 Master Kapı ONAYLANDI` (`tools/release_gate_audit.py`).
- **Sözleşme ve Veri Eşliği:** `ImageSpec`, `TensorSpec`, `CoordinateFrame` ile C++/Python arasında $L_\infty \le 1.0 \times 10^{-5}$ sayısal eşlik.
- **Yürütme Grafiği ve Planlama:** `VisionGraph` topolojik DAG planlayıcısı, `DeviceCostModel` heterojen donanım yerleşimi ve `ScratchArena` deterministik bellek yönetimi.
- **Telif ve Marka Temizliği:** Kod tabanında ve dokümantasyonda sıfır üçüncü parti görsel kütüphane marka ihlali taranmış ve doğrulanmıştır.
- **Yazılım Malzeme Listesi (SBOM):** SPDX 2.3 formatında tam şeffaf sürüm manifestosu oluşturulmuştur.

---

### 6. STV-CV 42 Tam Vizyon Modülü Kataloğu (Plan 17.3.0 - Faz 17.3.I)

STV-CV, modern bilgisayarlı görü ve robotik operasyonlarının ihtiyaç duyduğu 42 tam vizyon modülünü sıfır harici bağımlılıkla monorepoya kazandırmıştır:

| Kategori | Modül / Algoritma | C++ Başlığı | Python Eşdeğeri | Matematiksel / Algoritmik Temel |
|---|---|---|---|---|
| **Radyometri & Filtre** | $S_1/S_2$ İntegral Tensörleri | `stv/cv/integral_tensor.hpp` | `stv_cv.integral_image` | $\mathcal{O}(1)$ kutu momentleri ve varyans. |
| **Radyometri & Filtre** | Kılavuzlu & Bilateral Filtre | `stv/cv/guided_bilateral_filter.hpp` | `stv_cv.bilateral_filter` | Kenar koruyucu yerel doğrusal fotometrik model. |
| **Radyometri & Filtre** | Dinamik Eşikleme | `stv/cv/adaptive_threshold.hpp` | `stv_cv.otsu_threshold` | Otsu, Kapur maksimum entropi, Sauvola $\mathcal{O}(1)$. |
| **Radyometri & Filtre** | Van Herk Kafes Morfolojisi | `stv/cv/morphology_vanherk.hpp` | `stv_cv.morphology_ex` | 1D ayrıştırılabilir $\mathcal{O}(1)$ min/max kafesi. |
| **Radyometri & Filtre** | CLAHE Radyometrisi | `stv/cv/clahe_radiometry.hpp` | `stv_cv.clahe` | Kırpılmış histogram ve bilineer enterpolasyon. |
| **Radyometri & Filtre** | CIELab & CIEDE2000 | `stv/cv/perceptual_color_lab.hpp` | `stv_cv.rgb_to_lab`, `delta_e` | Doğrusal olmayan küpkök kübik renk metriği. |
| **Diferansiyel Geometri** | Scharr Gradyanları & NMS | `stv/cv/canny_scharr_edge.hpp` | `stv_cv.canny` | Minimum açısal hatalı türev ve sektör kuantizasyonu. |
| **Diferansiyel Geometri** | BBDT Bağlantılı Bileşenler | `stv/cv/connected_components_bbdt.hpp` | `stv_cv.connected_components` | $2\times 2$ blok tabanlı Union-Find etiketleme. |
| **Diferansiyel Geometri** | Parabolik 2D EDT | `stv/cv/distance_transform_edt.hpp` | `stv_cv.distance_transform` | Parabol alt zarfı $\mathcal{O}(N)$ Öklid mesafe dönüşümü. |
| **Diferansiyel Geometri** | Radon-Hough Doğru & Çember | `stv/cv/hough_radon_primitives.hpp` | `stv_cv.hough_lines`, `hough_circles` | Kutupsal Hesse $\mathcal{O}(1)$ gradyan yönlü akümülatör. |
| **Projektif & Akış** | Taylor-Hessian Köşeler | `stv/cv/structure_tensor_corners.hpp` | `stv_cv.detect_subpixel_corners` | Yapı tensörü otokorelasyon ve Hessian kökleri. |
| **Projektif & Akış** | Piramitsel Lucas-Kanade | `stv/cv/pyramidal_lk_optical_flow.hpp` | `stv_cv.calc_optical_flow_pyr_lk` | Gauss piramidi uzamsal gradyan matris tersi. |
| **Projektif & Akış** | DLT Homografi & Warp | `stv/cv/projective_homography_dlt.hpp` | `stv_cv.estimate_homography` | Hartley normalizasyonu ve SVD en küçük özdeğer. |
| **Projektif & Akış** | Brown-Conrady LUT | `stv/cv/lens_undistort_lut.hpp` | `stv_cv.undistort_image` | $k_1, k_2, p_1, p_2$ Q16.16 sabit nokta haritalama. |
| **Projektif & Akış** | İntegral ZNCC Eşleme | `stv/cv/template_matcher_zncc.hpp` | `stv_cv.match_template_zncc` | $\mathcal{O}(1)$ payda normalizasyonlu korelasyon. |
| **Projektif & Akış** | Poisson Dikişsiz Klonlama | `stv/cv/poisson_seamless_blender.hpp` | `stv_cv.blend_poisson_seamless` | Dirichlet Poisson PDE Red-Black Gauss-Seidel. |
| **Öznitelik & Eşleme** | FAST-9/12 Köşe Dedektörü | `stv/cv/fast_corner_detector.hpp` | `stv_cv.detect_fast_corners` | Bresenham 16-halka piksel yoğunluk kapısı. |
| **Öznitelik & Eşleme** | BRIEF İkili Tanımlayıcı | `stv/cv/brief_descriptor.hpp` | `stv_cv.compute_brief_descriptors` | Gauss çiftleri karşılaştırma 256-bit bit dizgisi. |
| **Öznitelik & Eşleme** | BFMatcher (Brute-Force) | `stv/cv/bf_matcher.hpp` | `stv_cv.match_descriptors` | Hamming ve $L_2$ mesafe matrisi çapraz kontrol. |
| **Öznitelik & Eşleme** | SIFT (Scale-Invariant) | `stv/cv/sift_feature_engine.hpp` | `stv_cv.detect_sift` | DoG ölçek uzayı ekstremumları ve yön histogramı. |
| **Öznitelik & Eşleme** | SURF (Speeded-Up Robust) | `stv/cv/surf_feature_engine.hpp` | `stv_cv.detect_surf` | Haar dalgacık kutu filtreleri ve integral Hessian. |
| **Öznitelik & Eşleme** | FLANN / Rastgele KD-Ağacı | `stv/cv/approx_nn_index.hpp` | `stv_cv.flann_knn_search` | Yüksek boyutlu vektör yaklaşık en yakın komşu. |
| **Bölütleme & Süper-Piksel**| Watershed (Havza) | `stv/cv/watershed_segmenter.hpp` | `stv_cv.watershed` | Mesafe dönüşümü tohumlu topoğrafik su baskını. |
| **Bölütleme & Süper-Piksel**| SLIC Süper-Piksel | `stv/cv/slic_superpixel_engine.hpp` | `stv_cv.slic_segment` | $5D$ LabXY uzayında yerel $k$-ortalamalar kümeleme. |
| **Bölütleme & Süper-Piksel**| GrabCut GMM Graf Kesme | `stv/cv/grabcut_segmenter.hpp` | `stv_cv.grabcut` | GMM arka plan/ön plan Boykov-Kolmogorov min-cut. |
| **Bölütleme & Süper-Piksel**| Aktif Kontur (Snake) | `stv/cv/active_contour_engine.hpp` | `stv_cv.active_contour_snake` | Elastisite, rijitlik ve gradyan enerji integrali. |
| **Arka Plan & Yoğun Akış** | MOG2 Gaussian Mixture | `stv/cv/mog2_background_subtractor.hpp`| `stv_cv.mog2_background_sub` | $K$ bileşenli adaptif Gauss karışımı Bayesian kuralı. |
| **Arka Plan & Yoğun Akış** | KNN Arka Plan Çıkarıcı | `stv/cv/knn_background_subtractor.hpp` | `stv_cv.knn_background_sub` | Örnek tabanlı çekirdek yoğunluk kestirimi. |
| **Arka Plan & Yoğun Akış** | Farneback Yoğun Akış | `stv/cv/farneback_optical_flow.hpp` | `stv_cv.calc_optical_flow_farneback` | 2. derece polinom açılımı tensörel yer değiştirme. |
| **Arka Plan & Yoğun Akış** | CamShift Nesne Takibi | `stv/cv/camshift_tracker.hpp` | `stv_cv.camshift_track` | Renk olasılık dağılımı sürekli MeanShift penceresi. |
| **Spektral & Geometri** | 2D DCT-II / IDCT | `stv/cv/dct_engine.hpp` | `stv_cv.dct2d`, `idct2d` | Ayrılabilir kosinüs ortogonal frekans dönüşümü. |
| **Spektral & Geometri** | Faz Korelasyonu | `stv/cv/phase_correlator.hpp` | `stv_cv.phase_correlate` | Çapraz güç spektrumu Dirac delta tepe tespiti. |
| **Spektral & Geometri** | İntegral Histogramı | `stv/cv/integral_histogram.hpp` | `stv_cv.integral_histogram` | $B$ kanallı kümülatif tensor ile $\mathcal{O}(B)$ kutu histogramı. |
| **Spektral & Geometri** | Monotone Chain Convex Hull | `stv/cv/geometry_primitives.hpp` | `stv_cv.convex_hull` | Andrew's sıralı 2D dışbükey kabuk geometrisi. |
| **Spektral & Geometri** | MinAreaRect (OBB) | `stv/cv/geometry_primitives.hpp` | `stv_cv.min_area_rect` | Dönen pergeller (Rotating Calipers) minimum alan. |
| **Spektral & Geometri** | MinEnclosingCircle | `stv/cv/geometry_primitives.hpp` | `stv_cv.min_enclosing_circle` | Welzl özyinelemeli en küçük çevreleyen çember. |
| **Spektral & Geometri** | Hu Şekil Momentleri Uydurucu | `stv/cv/geometry_primitives.hpp` | `stv_cv.shape_moments_match` | Ölçek, öteleme ve dönme invaryant 7 Hu metriği. |
| **Spektral & Geometri** | Huber Sağlam Doğru | `stv/cv/geometry_primitives.hpp` | `stv_cv.fit_robust_line` | Aykırı değerleri sönümleyen Huber kayıp optimizasyonu. |
| **Spektral & Geometri** | Fitzgibbon Elips | `stv/cv/geometry_primitives.hpp` | `stv_cv.fit_algebraic_ellipse` | Genelleştirilmiş özdeğer doğrudan elips uydurma. |
| **Sayısal Onarım** | FMM (Fast Marching) | `stv/cv/inpaint_fmm.hpp` | `stv_cv.inpaint_fmm` | Eikonal dalga cephesi ilerlemesi sınır onarımı. |
| **Sayısal Onarım** | Navier-Stokes İzofot | `stv/cv/inpaint_navier_stokes.hpp` | `stv_cv.inpaint_navier_stokes` | İzofot çizgilerinin girdap taşınımı kısmi diferansiyeli. |

---

### 7. Plan 18: Differentiable Computer Vision ve Hibrit Füzyon

Plan 18 Araştırma Rayı kapsamında geliştirilen diferansiyel görü katmanları:
1. **Türevlenebilir Morfoloji:** $\tau \to 0$ pürüzsüzleştirilmiş Log-Sum-Exp morfolojisi ile gradyan yayılımı.
2. **Türevlenebilir Kenar Tensörleri:** Sobel/Scharr tensörleri, segmentasyon ve derinlik ağlarına kenar kaybı olarak eklenmiştir.
3. **Sayısal Eşlik Garantisi:** C++20 çekirdekleri ile PyTorch implementasyonları arasında supremum normu $\|\mathbf{Y}_{\text{cpp}} - \mathbf{Y}_{\text{py}}\|_\infty \le 1.0 \times 10^{-5}$ ile kilitlenmiştir.

---

### 8. Plan 19: Uzamsal ve Robotik Görme (Spatial & Robotic Vision)

STV-CV motoru, Plan 19 ile birlikte 2D piksel analizinden 3D robotik zekâya doğrudan köprü kurmuştur:
- **Kamera Distorsiyon LUT:** Brown-Conrady ve Kannala-Brandt modelleri Q16.16 sabit nokta LUT ile gerçek zamanlı düzeltilir.
- **Diferansiyel Deprojeksiyon:** Pikselden 3D koordinata geçişte analitik Jacobian ile kovaryans taşınır.
- **SLAM ve Odometri Özellikleri:** FAST ve BRIEF çekirdekleri, 30 FPS hızında görsel odometri ve poz çizgesi döngü kapatma için doğrudan besleme sağlar.
- **Fizik Güvenliği:** Convex Hull taban analizi ve RANSAC düzlem uydurma, robotun devrilme ve çarpışma risklerini sıfır harici kütüphane ile denetler.

---

### 9. Güncel Doğrulama ve Test Tabanı

Projenin Faz 24 ve Master Plan 2026 Faz 8 itibarıyla ulaştığı nihai doğrulama göstergeleri:
- **C++20 Birim Testleri:** `417 / 417 test %100 BAŞARILI` (Ortalama çalışma süresi: `~275 ms`).
- **ASan + UBSan Sanitizers:** `417 / 417 test %100 BAŞARILI` (Sıfır bellek kaçağı, sıfır tanımsız davranış).
- **Python Testleri:** `997+ / 997+ test %100 BAŞARILI` (Faz 1'den Faz 8'e tüm testler).
- **Toplam Test Tabanı:** `1.414+ test %100 YEŞİL`.
- **Kabul Kapıları:** `40 / 40 Kabul Kapısı ONAYLANDI` (`v1.0.0 Stable Commercial Release`).

---

### 10. Master Plan 2026: Ticari Sürüm 1.0.0 Entegrasyonu (Faz 1 - Faz 8)

STV-CV yerel C++20 motoru, Master Plan 2026 kapsamında en üst düzey üretim sertifikasyonuna erişmiştir:
1. **Çoklu Model ve Capture Server Zero-Copy Entegrasyonu:**
   - 42 C++ operatörü, kamera akışlarından gelen `LockFreeTripleBuffer` tamponlarını kopyalamadan doğrudan DLPack ile PyTorch ve `.stvm` çalışma zamanlarına aktarır.
   - ISP (Bayer $\to$ RGB, CLAHE, Bilateral Denoising) işlemleri tek bir füzyonlu çekirdekte birleştirilmiştir.
2. **10-Nokta Model Kampanyası ve 9-Kategori Dayanıklılık:**
   - C++ operatörleri; boş tensörler, NaN/Inf girdiler, aşırı çözünürlükler ve termal kısılma stresleri altında `0.0` sızıntı ile test edilmiş ve kilitlenmiştir.
3. **Kriptografik İmzalı Üretim Sürümü:**
   - Saf C++ kütüphanesi ve Python SDK, `release_manifest_v1_0.json` ile SHA-256 HMAC mühürlü olarak ticari kullanıma sunulmuştur.

