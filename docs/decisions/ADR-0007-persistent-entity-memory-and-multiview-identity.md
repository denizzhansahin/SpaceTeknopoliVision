# ADR-0007: Persistent Entity Memory, Multi-View Bank, and Identity Hypotheses

## Durum
Kabul Edildi (Faz 6 - Planlama-19)

## Bağlam
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) Bölüm 24 (Faz 6), Bölüm 38 (`SPAT-T008`..`SPAT-T012`), Bölüm 45 (`B3`..`B8`) ve Bölüm 36 (`ADR-0007`, `ADR-0008`), kısa ömürlü video izlerinin (`TrackId`) kalıcı fiziksel nesne kimliklerine (`EntityId`) dönüştürülmesini ve süreçler arası (`process restart`) korunmasını zorunlu kılar.

Bu aşamada çözülen temel mimari ve matematiksel gereksinimler şunlardır:
1. **`TrackId` ile Kalıcı `EntityId` Ayrımı:** Bir kamera akışı sonlandığında veya nesne görüş alanından çıkıp dakikalar/günler sonra yeniden girdiğinde (`re-entry`), nesnenin kalıcı kimliğinin (`EntityId`) SQLite destekli bir depoda (`EntityStore`) korunması gerekir.
2. **Tek EMA Vektörü Yerine Çok Açılı Görünüm Bankası (`ViewBank`):** Nesneler (ör. akıllı telefonlar, koliler, robot şasileri) ön, arka, yan açılardan ve farklı ışık/ölçeklerde dramatik olarak farklı görünür. Tek bir hareketli ortalama (EMA) vektörü bu çok kipli dağılımı temsil edemez. Bu nedenle her nesne için çeşitlilik kuralıyla budanan bir betimleyici koleksiyonu (`ViewDescriptor`) ve kaynak kırpma referansı (`SourceCropReference`) tutulmalıdır.
3. **Çoklu Kanıt Puanlama ve Eşzamanlılık Dışlaması (No-Cloning):**
   - Görünüm benzerliği $\max_{v \in \text{ViewBank}} \cos(z, z_v)$, sınıf uyumu ve uzamsal/kinematik süreklilik birleştirilerek nihai kanıt puanı hesaplanır.
   - **Fiziksel İmkansızlık Kuralı (Eşzamanlılık Dışlaması):** Aynı video karesinde aynı anda gözlemlenen $N$ adet tespit, kesinlikle aynı fiziksel `EntityId`'ye atanamaz.
4. **Belirsizlik Marjini ve Ertelenmiş Karar (`SPAT-T009`):** İki veya daha fazla nesne görsel olarak ayırt edilemediğinde (ör. aynı model iki telefon, $\text{score}_1 - \text{score}_2 < \delta_{\text{ambiguity}}$), sistem asla zoraki bir eşleme uydurmamalı; durumu `IdentityDecisionState.AMBIGUOUS_HOLD` ve nesneyi `IdentityStatus.AMBIGUOUS` olarak işaretlemelidir. Ayırt edici bir işaret (ör. çizik, kılıf rengi) görüldüğünde kimlik doğrulanır (`SPAT-T008`).
5. **Kullanıcı Düzeltme & Denetim İzi (`SPAT-T010`..`SPAT-T012`):**
   - `rename_entity`: Kullanıcı takma adları (`user_aliases`) atanır, süreç yeniden başlatıldığında veritabanından aynen geri yüklenir (`SPAT-T010`).
   - `merge_entities`: İki varlık birleştirildiğinde eski varlık `ARCHIVED` olarak işaretlenir, `merged_into_entity_id` ile kanonik varlığa yönlendirilir ve denetim loguna kaydedilir (`SPAT-T011`).
   - `split_entity`: Hatalı birleştirilmiş gözlemler yeni bir varlığa ayrılır, endeksler yeniden oluşturulur ve denetim loguna kaydedilir (`SPAT-T012`).

---

## Kararlar

### 1. SQLite Destekli `EntityStore` ve Şema Tasarımı
- Veritabanı dosya tabanlı (veya bellek içi) SQLite ile `STV_ENTITY_STORE_SCHEMA_V1` sürümünde tutulur:
  - `entities`: `(entity_id PRIMARY KEY, canonical_label, user_aliases_json, identity_status, created_at_ns, first_seen_ns, last_seen_ns, last_known_pose_json, pose_covariance_json, map_revision_json, active_track_id_json, object_state_json, merged_into_entity_id)`.
  - `view_bank`: `(view_id PRIMARY KEY, entity_id, capture_timestamp_ns, embedding_blob, embedding_dim, model_manifest_json, crop_ref_json, quality_score, viewing_angle_rad)`.
  - `entity_audit_log`: `(log_id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp_ns, action, entity_id, target_entity_id, details_json, user_id)`.
- Veritabanı kapatılıp tekrar açıldığında (`process restart / reopen`), tüm kimlikler, takma adlar ve son görülme bilgileri kayıpsız korunur (`SPAT-T010`).

### 2. Çok Açılı Görünüm Bankası (`ViewBank`)
- Her varlık için maksimum $K$ adet (varsayılan $K = 16$) görünüm saklanır.
- Yeni bir gözlem geldiğinde, bankadaki tüm görünümlerle kosinüs benzerliği hesaplanır. En yüksek benzerlik $\max_v \cos(z, z_v)$ eşleme skoru olarak kullanılır.
- Kapasite aşıldığında rastgele silme yapılmaz; çeşitlilik koruma algoritması (`diversity pruning`) uygulanarak açısal olarak en yakın/fazlalık olan düşük kaliteli görünüm elenir, böylece farklı açılar korunur.

### 3. Çoklu Kanıt Puanlama ve Belirsizlik Kapısı
- Aday $e$ için gözlem $z$ arasındaki puan:
  $$S(z, e) = w_{app} \cdot S_{app}(z, e) + w_{spatial} \cdot S_{spatial}(z, e)$$
  burada sınıf uyuşmazlığında $S(z, e) = -\infty$ atanır.
- **En Yakın İkinci Marjini (Runner-Up Margin):**
  En yüksek puanlı aday $e_1$ ve ikinci aday $e_2$ için:
  $$\Delta = S(z, e_1) - S(z, e_2)$$
  Eğer $\Delta < \delta_{ambiguity}$ (varsayılan 0.10) ise veya puanlar ayırt edilemeyecek kadar yakınsa:
  - Karar: `IdentityDecisionState.AMBIGUOUS_HOLD`.
  - Varlık Durumu: `IdentityStatus.AMBIGUOUS`.
  - Sistem asla yapay bir kararla kimliği zorlamaz; yarışan adaylar listesi saklanır (`competing_candidates`).
  - Ayırt edici özellik (ör. etiket veya belirgin görsel fark) görüldüğünde marjin büyür ($\Delta \ge 0.10$) ve kimlik `CONFIRMED` olur.

### 4. Eşzamanlılık Dışlaması (No-Cloning Rule)
- Bipartite eşleme algoritması, aynı video karesinde aynı anda var olan iki farklı izletin aynı fiziksel `EntityId` ile eşleşmesini kesin olarak engeller.
- Eğer bir aday o karede başka bir izlet tarafından zaten talep edilmişse, diğer izletler için o adayın maliyeti $+\infty$ olur.

### 5. Kullanıcı Düzeltme & Denetim İzi (Merge, Split, Rename)
- **Rename:** `rename_entity(entity_id, new_alias, make_canonical=False)` ile takma ad listesine ekleme yapılır. `entity_id` asla değişmez (değişmezlik kuralı).
- **Merge:** `merge_entities(source_id, target_id, reason)` ile kaynak varlığın tüm görünümleri hedef varlığa taşınır. Kaynak varlık `IdentityStatus.ARCHIVED` yapılır ve `merged_into_entity_id = target_id` atanır. `get_entity(source_id)` çağrıları otomatik olarak hedef varlığa yönlendirilir (`redirect`).
- **Split:** `split_entity(entity_id, observation_ids, new_label, reason)` ile hatalı birleşmiş gözlemler yeni bir `EntityId`'ye aktarılır, her iki varlığın görünüm bankaları yeniden dengelenir.
- Yapılan tüm işlemler zaman damgası, kullanıcı ve gerekçeyle birlikte append-only `entity_audit_log` tablosuna yazılır.

---

## Sonuçlar

### Faydalar
1. `TrackId` sonlansa bile nesneler `EntityId` ile süreçler boyunca hatırlanır.
2. `SPAT-T008` testinde aynı model 3 telefon belirgin işaretleriyle ayrı tutulur.
3. `SPAT-T009` testinde görsel olarak ayırt edilemeyen nesnelerde sahte kesinlik üretilmez, belirsizlik şeffafça korunur.
4. `SPAT-T010` testinde süreç kapandığında takma adlar ve varlıklar kalıcı olarak korunur.
5. `SPAT-T011` ve `SPAT-T012` testlerinde kullanıcı düzeltmeleri (merge/split) tam denetim iziyle işletilir.
6. C++20 hızlı eşleme çekirdeği ile gerçek zamanlı kısıtlar korunur.

### Sınırlar
- 3B harita optimizasyonundan sonra geçmiş koordinatların otomatik güncellenmesi (submap revision dönüşümleri) Faz 8 (Pose graph & map persistence) kapsamında tamamlanacaktır.
