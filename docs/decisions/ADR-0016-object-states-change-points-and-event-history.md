# ADR-0016: Object States, Change Points, and Event History

## Status
Accepted

## Context
[Planlama-19 Master Plan](file:///Users/denizhan/Desktop/SpaceTeknopoliVision/Planlama/Planlama-19-STV_SPATIAL_ROBOTIC_INTELLIGENCE_MASTER_PLAN_2026.md) (Bölüm 2.5 Senaryo E, Bölüm 15, Bölüm 20.4, Bölüm 24 Faz 15 ve `SPAT-T019`) gereğince; bir nesnenin ortamda sabit dururken ekranının açılması, çağrı ekranı belirmesi, titreşmesi veya yer değiştirmesi gibi zamansal davranışlarının, fiziksel nesne kimliğinden (`entity_id`) bağımsız katmanlarda modellenmesi gerekmektedir.

Mevcut algı ve nesne takip sistemlerinde karşılaşılan en büyük hata, nesnenin görünümü veya ekran durumu değiştiğinde dedektörün yeni bir etiket üretmesi ve sistemin bunu yeni bir fiziksel varlık (`new detection == new object`) olarak kaydedip kimliği çatallamasıdır (entity fork / duplication). Ayrıca tek karelik aydınlatma değişimleri, parlama (glare) ve kamera gürültüsü sahte olaylara (false alarms) yol açabilmektedir.

## Decision
1. **Kimlik ve Durum Ayrıştırması (`SPAT-T019`):**
   - Fiziksel `entity_id` sabittir ve nesnenin ekran veya yüzey görünümü değiştiğinde asla değişmez/çatallanmaz.
   - Durum değişiklikleri varlığın `object_state` özniteliğine işlenir ve `entity_events` tablosuna kanıt zinciriyle olay olarak kaydedilir.
2. **Ayrık Durum Uzayı (Discrete State Set):**
   - Telefon ve ekranlı cihazlar için kontrollü durumlar:
     - `SCREEN_OFF`: Ekran tamamen kapalı veya siyah.
     - `SCREEN_ON_UNKNOWN`: Ekran aydınlık fakat spesifik bir UI deseni henüz sınıflandırılamadı.
     - `NOTIFICATION_ACTIVE`: Bildirim kutusu / başlık belirdi.
     - `INCOMING_CALL_CANDIDATE`: Gelen çağrı ekran deseni (yeşil/kırmızı buton veya kişi adı alanı).
     - `OTHER_UI`: Diğer uygulama veya kilit ekranı arayüzleri.
     - `UNREADABLE_GLARE_BLUR`: Aşırı parlama, yansıma veya hareket bulanıklığı nedeniyle okunamayan ekran.
3. **C++20 Sıfır-Yığın Fotometrik & Yapısal Değişim Ölçümü ($D_t$):**
   - Hizalanmış nesne kırpıntıları üzerinde:
     \[
     D_t = \alpha D_{\text{pixel}} + \beta D_{\text{feature}} + \gamma D_{\text{structure}} + \delta D_{\text{text}}
     \]
   - Değişim eşiği ($\tau_{\text{change}}$) aşıldığında durum geçiş adayı üretilir.
4. **Kalibre Edilmiş HMM Durum Geçiş Modeli:**
   - Önceki durum inancı ile anlık gözlem olurluğunu birleştiren filtreleme:
     \[
     P(s_t = j \mid s_{t-1} = i, z_{1:t}) \propto P(z_t \mid s_t = j) \sum_i P(s_t = j \mid s_{t-1} = i) P(s_{t-1} = i \mid z_{1:t-1})
     \]
   - Arka arkaya gelen çok benzer karelerde güvenin yapay biçimde aşırı büyümesini önleyen zamansal sönümleme.
5. **Parlama ve Titreme Koruması (Glare & Flicker Rejection):**
   - Tek karelik parlama patlaması kalıcı durum geçişi tetiklemez; en az 2 ardışık kare kararlılık penceresi (sustained window) zorunludur.
6. **Kalibre Edilmiş Olay İfadesi (Calibrated Event Wording):**
   - Olay açıklaması gözlenemeyen fiziksel bir iddia ("kullanıcı çağrı aldı") yerine modelin gördüğü UI kanıtını ("Model observed UI evidence consistent with incoming call screen pattern, not an unobserved physical fact") yansıtır.
7. **SQLite Kalıcılığı:**
   - `entity_states` tablosu (`valid_from_ns`, `valid_to_ns`, olasılıklar).
   - `entity_events` tablosu (`evidence_json`, `calibrated_wording`, `change_score`).

## Consequences
- Ekran durumu veya görsel deseni değişen nesneler sistemde çoğalmaz; `entity_id` bütünlüğü korunur.
- Robotik ve VLM sistemleri için nesnenin ne zaman, hangi kanıtla ve hangi güvenle durum değiştirdiği tam olarak sorgulanabilir.
- Parlama ve yansımalar filtrelenerek sahte olay oranı minimize edilir.
