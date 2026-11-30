# ADR-0014: Multi-View 3D Object Memory, Object-Centric Alignment, and Uncertainty-Weighted Fusion

## Durum
Kabul Edildi (Faz 13 — Planlama-19 Master Plan Bölüm 2.4, 8.4, 8.5, 8.7 ve Bölüm 24)

## Bağlam
Fiziksel dünyada bir robot veya artırılmış gerçeklik sistemi bir nesneyle karşılaştığında, nesne farklı zamanlarda, farklı mesafelerden ve farklı kamera açılarından gözlemlenir.
Geleneksel yaklaşımlar iki temel hataya düşer:
1. **Dünya Koordinatlarında Birleştirme Hatası:** Nesnelerin noktaları doğrudan dünya koordinatlarına yığıldığında, nesne masada kaydırıldığında veya elde taşındığında (`MOVED_FROM`/`MOVED_TO`), eski dünya pozundaki noktalarla yeni pozdaki noktalar birbirine karışır; dünya haritasında hayalet izler (ghosting artifacts) ve bozulmuş geometriler oluşur.
2. **Kimlik ve Geometriyi Birbirine Karıştırma:** Nesnenin semantik kimliği (kim veya ne olduğu) ile 3D fiziksel geometrisi (şeklinin ne kadar iyi bilindiği) aynı metriğe indirgenemez. Yeni keşfedilen geçici bir nesne (`IdentityStatus.PROVISIONAL`) kusursuz bir 3D rekonstrüksiyona sahip olabilirken; çok iyi bilinen bir nesne uzaktan çekilmiş tek bir bulanık karede düşük geometrik kaliteye sahip olabilir.

Planlama-19 Bölüm 8.7 gereğince iki seviyeli hiyerarşi zorunludur:
- **Global Harita:** Zemin, duvarlar, odalar ve sabit yüzeyler dünya koordinatlarında kalır.
- **Nesne Haritası:** Her `entity_id` için yerel, nesne merkezli (object-centric) kanonik bir koordinat çerçevesi ($O$) tanımlanır.

## Kararlar

### 1. Nesne Merkezli (Object-Centric) Geometrik Ayrım
Bir nesne gözlemi için kamera koordinatındaki noktalar $\mathbf{p}_C$, nesnenin kameraya göre pozu $T_{C\_O}$ kullanılarak nesne koordinatına taşınır:
\[
\mathbf{p}_O = T_{O\_C} \cdot \mathbf{p}_C = (T_{C\_O})^{-1} \cdot \mathbf{p}_C = \mathbf{R}_{C\_O}^T (\mathbf{p}_C - \mathbf{t}_{C\_O})
\]
Nesne dünyada yer değiştirdiğinde ($T_{W\_O}$ güncellendiğinde), yerel nesne geometrisi ($S_O$) sabit kalarak korunur. Bu sayede hareket eden nesnelerin bayat dünya pozları üzerinden birleştirilmesi kesin olarak engellenir.

### 2. Belirsizlik Duyarlı Surfel / Voxel Birleştirme (Uncertainty-Weighted Fusion)
Her yeni derinlik gözlemi için kalite ağırlığı hesaplanır:
\[
w = w_{\text{depth}} \cdot w_{\text{angle}} \cdot w_{\text{pose}}
\]
- $w_{\text{depth}}$: Derinlik sensörü varyansına ve ölçüm sınırlarına bağlı ağırlık.
- $w_{\text{angle}}$: Yüzey normali ile bakış açısı arasındaki kosinüs değeri ($\cos \theta = \mathbf{n}^T \mathbf{v}$). Eğik ve teğet açılar elenir.
- $w_{\text{pose}}$: SLAM / VO takip kovaryansı. Poz kaybı veya yüksek belirsizlik durumunda ağırlık sıfıra yaklaşır.

Voxel ızgarasında ($r_{\text{voxel}} = 5\text{ mm}$):
\[
\mathbf{p}_{\text{merged}} = \frac{W_{\text{old}} \mathbf{p}_{\text{old}} + w \mathbf{p}_{\text{new}}}{W_{\text{old}} + w},\quad W_{\text{new}} = \min(W_{\text{old}} + w, W_{\text{max}})
\]

### 3. Çevresel 360° Görüş Açısı Kapsaması (Viewpoint Coverage)
Nesne etrafındaki bakış yönleri birim küre üzerinde azimut ($\theta \in [-\pi, \pi]$) ve yükseklik ($\phi \in [-\pi/2, \pi/2]$) dilimlerine ayrılarak (16 sektörlü kubbe) nesnenin hangi açılardan görüldüğü takip edilir. Kapsama skoru $c_{\text{coverage}} = N_{\text{observed\_bins}} / N_{\text{total\_bins}}$ olarak hesaplanır.

### 4. Kimlik Güveni ve Geometri Kalitesinin Ayrıştırılması
- $c_{\text{id}} \in [0, 1]$: Re-ID ve sınıflandırma modelinin güveni.
- $c_{\text{geom}} \in [0, 1]$: Nokta bulutu yoğunluğu, yüzey varyansı ve açısal kapsamadan türetilen fiziksel kalite.

### 5. Kalıcılık ve Format
- SQLite `entity_3d_geometry` tablosunda sıkıştırılmış ikili (binary) nokta, normal, renk ve ağırlık dizileri.
- 3D görselleştirme ve dışa aktarım için endüstri standardı Stanford `.ply` dosya formatı.

## Sonuçlar
- Nesneler hareket etse dahi geometrileri bozulmaz.
- Görünüm bankası (view bank) 2D öznitelikleri saklarken, 3D nesne belleği hacimsel yüzey geometrisini temsil eder.
- C++20 sıfır-yığın çekirdeği ile robotik gerçek zamanlı döngüde yüksek performans sağlanır.
