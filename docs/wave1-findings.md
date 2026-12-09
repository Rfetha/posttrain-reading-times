# Wave 1'den Çıkarılanlar — Bilimsel Analiz ve Wave 2'ye Geçiş Rehberi

> **Bu doküman nedir?** Wave 1 (Faz 1–2) çıkarımlarının tamamlanmasının ardından, elde ettiğimiz 8 checkpoint × 4 korpus verisini formüllere boğulmadan anlamak, bulguların psikodilbilimsel yorumunu yapmak ve Wave 2 tasarım kararlarını stres testinden geçirmek için hazırlanmış kalıcı çalışma notudur.

---

## Büyük Resim: Wave 1'de Ne Yaptık, Ne Gördük?

Wave 1'de **2 model ailesinin** (`olmo2_7b` ve `olmo3_7b`) **4 eğitim aşamasını** (`base` → `sft` → `dpo` → `rlvr`) **4 okuma korpusu** (`provo`, `geco`, `meco_en`, `natural_stories`) üzerinde çalıştırdık. Tüm modellerde tek tip ham metin başlangıcı (`--prompt-mode raw`, `BOS_TOKEN_ID = 100257`), tam `bf16` ağırlıklar ve `float32 log_softmax` kullandık; 32/32 çıkarım dosyası ve 8/8 validasyon logit özeti (`max_abs_err_bits = 0.0`) temiz biçimde üretildi.

Genel tabloyu görmek için iki ana metriğe birlikte bakıyoruz (`outputs/diagnostics/ppl_by_stage.png` ve `outputs/diagnostics/entropy_by_stage.png`):

| Aile | Aşama | Provo (PPL / $H$) | GECO (PPL / $H$) | MECO-EN (PPL / $H$) | Natural Stories (PPL / $H$) |
|---|---|---:|---:|---:|---:|
| `olmo2_7b` | Base | 20.54 / 4.05 | 7.39 / 2.65 | 7.00 / 2.82 | 10.41 / 3.18 |
| `olmo2_7b` | SFT | 27.57 / 3.50 | 9.24 / 2.55 | 8.79 / 2.47 | 11.89 / 3.02 |
| `olmo2_7b` | DPO | 34.51 / 3.12 | 10.46 / 2.36 | 10.60 / 2.13 | 14.91 / 2.62 |
| `olmo2_7b` | RLVR | 35.77 / 3.04 | 10.81 / 2.28 | 11.05 / 2.05 | 15.50 / 2.53 |
| `olmo3_7b` | Base | 28.50 / 4.40 | 11.23 / 3.28 | 9.95 / 3.27 | 13.51 / 3.56 |
| `olmo3_7b` | SFT | 56.14 / 3.87 | 18.53 / 3.23 | 18.03 / 3.00 | 20.63 / 3.19 |
| `olmo3_7b` | DPO | 66.46 / 3.70 | 22.18 / 2.95 | 22.45 / 2.81 | 24.83 / 3.00 |
| `olmo3_7b` | RLVR | 72.48 / 3.38 | 24.80 / 2.63 | 24.63 / 2.49 | 27.80 / 2.68 |

*Not: Tablodaki PPL **kelime düzeyindedir** ($2^{\text{ortalama kelime surprisal}}$), $H$ ise kelimenin **ilk alt-token'ındaki sonraki-token entropisidir** (bit cinsinden).*

**Tek cümlelik özet:** Her iki ailede ve her dört korpusta istisnasız biçimde **Base → SFT → DPO → RLVR** ilerledikçe **PPL monoton yükseliyor** (doğal metinde model daha çok yanılıyor), aynı anda **entropi $H(P)$ monoton düşüyor** (model tahminlerinden daha eminmiş gibi davranıyor).

---

## 1. Başlık: PPL Artarken Entropi $H(P)$ Neden Düşüyor?

İlk bakışta bir çelişki gibi görünür: *"Modelin kafasındaki belirsizlik azalıyorsa, yani sıradaki kelimeden daha eminse, nasıl oluyor da gerçek metinde daha çok şaşırıyor?"*

### Günlük dille sezgi: "Tahmin oyunu"
Bir cümlenin sıradaki kelimesini tahmin eden iki okuyucu hayal edelim:
- **Entropi $H(P)$ = Okuyucunun kafasındaki tereddüt.**
  - Yüksek entropi: *"Buraya 15 farklı kelime gelebilir, olasılıkları dağıtayım."*
  - Düşük entropi: *"Buraya %95 ihtimalle tek bir kelime gelir!"*
- **Perplexity (PPL) = Gerçek kelime gelince okuyucunun ne kadar ters köşe olduğu.**
  - Düşük PPL: *"Tahminlerim isabetliydi, fazla şaşırmadım."*
  - Yüksek PPL: *"Hiç beklemediğim bir kelime geldi, fena hâlde yanıldım."*

İşte post-training aşamalarında olan tam olarak **yanlış yere aşırı güven** (*miscalibrated overconfidence*) ve **dağılım kaymasıdır**:
- **Base model**, pretraining boyunca milyarlarca doğal metin parçasının olasılık dağılımını olduğu gibi öğrenmek için eğitilmiştir (*mode-covering* / betimleyici). Bu yüzden temkinlidir; olası alternatiflere hakkını verir.
- **SFT → DPO → RLVR** ise modeli *"doğal metni temsil etmeye"* değil, *"kullanıcı sorusuna tek bir iyi/ödüllendirilen cevabı vermeye"* iter (*mode-seeking* / kuralcı). SFT kalıplaşmış bir yardımcı üsluba daraltır; DPO tercih edilen yanıtı yukarı itip diğerlerini bastırır; RLVR tek doğru cevaba ödül vererek olasılık kütlesini birkaç token'a sıkıştırır. Model bir roman veya gazete cümlesiyle karşılaştığında da sanki kesin biliyormuş gibi sivri bahisler oynar ($H(P)$ düşer), ama yazar başka bir kelime seçtiği anda cezayı yer (PPL fırlar).

### Bunu verimizde doğrudan nasıl görüyoruz? ("Aşırı Güven Açığı")
Model iyi kalibre edilmişse, kendi kafasındaki ortalama belirsizlik ($\bar{H}_{\text{mean}}$) ile gerçek metinde ödediği ortalama sürpriz faturası ($\log_2 \text{PPL}_{\text{tok}}$) birbirine çok yakın olur. Bu iki sayının farkına (**aşırı güven açığı**, bit/token) bakalım:

| Aile | Aşama | Provo | GECO | MECO-EN | Natural Stories |
|---|---|---:|---:|---:|---:|
| `olmo2_7b` | **Base** | **+0.12** | **-0.01** | **-0.10** | **+0.05** |
| `olmo2_7b` | SFT | +1.03 | +0.36 | +0.55 | +0.40 |
| `olmo2_7b` | DPO | +1.71 | +0.70 | +1.14 | +1.09 |
| `olmo2_7b` | RLVR | **+1.83** | **+0.82** | **+1.28** | **+1.23** |
| `olmo3_7b` | **Base** | **+0.21** | **-0.09** | **-0.06** | **+0.04** |
| `olmo3_7b` | SFT | +1.61 | +0.59 | +1.01 | +0.97 |
| `olmo3_7b` | DPO | +2.00 | +1.09 | +1.49 | +1.41 |
| `olmo3_7b` | RLVR | **+2.42** | **+1.54** | **+1.93** | **+1.86** |

Bu tablo çok çarpıcı iki gerçek gösteriyor:
1. **Her iki Base modelde de açık neredeyse tam sıfır** (`-0.10` ile `+0.21` bit arası). Gerçekten de 21 sıcaklıklı $T$-ızgarasına baktığımızda Base modellerin token PPL'sini en düşük yapan sıcaklık **tam $T = 1.00$**. Yani Base modeller doğal metnin belirsizliğini neredeyse kusursuz ölçekliyor.
2. **SFT → DPO → RLVR boyunca açık düzenli büyüyor.** Aşırı güven yüzünden post-trained modellerin PPL'sini düşürmek için dağılımı biraz yumuşatmak ($T = 1.10\text{–}1.30$) gerekiyor.

### Kritik keşif: Peki sadece sıcaklığı yumuşatınca Base'e dönüyor mu?
21-$T$ ızgarasından (`T = 0.50 .. 2.50`) token PPL'sinin aldığı en iyi değerlere baktığımızda yanıt net **HAYIR**:
- `olmo2_7b` (Provo): Base `16.49` (@ $T=1.00$) | RLVR `27.58` (@ $T=1.00$) → en iyi $T=1.30$'da bile **`23.79`**.
- `olmo2_7b` (GECO): Base `5.77` (@ $T=1.00$) | RLVR `8.04` (@ $T=1.00$) → en iyi $T=1.20$'de bile **`7.58`**.
- `olmo3_7b` (Provo): Base `22.34` (@ $T=1.00$) | RLVR `53.08` (@ $T=1.00$) → en iyi $T=1.20$'de bile **`44.31`**.
- `olmo3_7b` (GECO): Base `8.32` (@ $T=1.00$) | RLVR `16.65` (@ $T=1.00$) → en iyi $T=1.20$'de bile **`14.96`**.

Demek ki post-training'in PPL artışında **iki ayrı mekanizma** üst üste biniyor:
1. **Saf keskinleşme (kalibrasyon kayması):** Model olasılıkları aşırı sivrileştiriyor ($T \approx 1.1\text{–}1.3$ bu kısmı temizliyor).
2. **Gerçek sıralama / alan kayması (*rank/domain shift*):** Sıcaklık ne kadar yumuşatılırsa yumuşatılsın, post-trained modelin kelimeler arasındaki göreceli olasılık sıralaması doğal düzyazıdan kalıcı biçimde uzaklaşmış durumda.

> **H1 ve H3 için ilk sinyal ne?**
> - **H1 (Post-training PPP'yi düşürür):** Güçlü ön sinyal var; fakat dikkat — PPL'nin yükselmesi tek başına insan okuma süresini daha kötü tahmin edeceğinin otomatik garantisi değil. Literatürde bazen daha düşük PPL'li ("aşırı süper-insan") modeller de insan uyumunu bozabiliyor (Oh & Schuler, TACL 2023; Aoyama & Wilcox, ACL 2025). Burada ise model hem daha yüksek PPL üretiyor hem de bunu aşırı güvenle yapıyor; gerçek yönü Wave 2'deki LME/CV gösterecek.
> - **H3 ($T$-ölçeklemesi kaybı geri alır mı?):** Wave 1 çok güzel bir bilimsel gerilim kuruyor. Eğer Wave 2'de $T^*$ kaybın büyük kısmını geri alırsa, bozulmanın ana motoru aşırı keskinleşme olacak. Eğer $T^*$ kaybı yalnızca *kısmen* geri alabiliyorsa (PPL'nin Base'e dönmemesi bunun güçlü ipucu), o zaman "yapısal kelime sıralaması değişti" yorumu ve frekans/sözdizimi analizlerimiz öne çıkacak.

---

## 2. Başlık: OLMo-2 ile OLMo-3 Neden Bu Kadar Farklı?

İki model de aynı araştırma grubundan (AllenAI) ve aynı 4 aşama zincirinden (`Base → SFT → DPO → RLVR`) geliyor; buna rağmen grafiklerde kesikli (`olmo3_7b`) ve düz (`olmo2_7b`) çizgiler arasında ciddi bir fark var. Bu fark üç parçadan oluşuyor:

### 1) Daha en baştan (Base aşamasında) ayrışıyorlar
`olmo3_7b` Base, her 4 korpusta `olmo2_7b` Base'den belirgin biçimde daha yüksek PPL ve daha yüksek $H(P)$ ile başlıyor:
- Provo: `28.50` vs `20.54` (entropi `4.40` vs `4.05` bit)
- GECO: `11.23` vs `7.39` (entropi `3.28` vs `2.65` bit)
- MECO-EN: `9.95` vs `7.00` (entropi `3.27` vs `2.82` bit)
- Natural Stories: `13.51` vs `10.41` (entropi `3.56` vs `3.18` bit)

*Bu fark ilk kelimelerdeki bir BOS hatasından mı geliyor?* **Hayır.** Pasajların gövdesine (`word_id >= 5`) baktığımızda bile GECO'da OLMo-3 Base ortalama `3.49` bit/kelime surprisal üretirken OLMo-2 Base `2.88` bit/kelime üretiyor. Bunun arkasında iki pretraining nesli arasındaki veri karışımı farkı (ör. kod, matematik, STEM ve sentetik veri oranları vs. edebi/doğal düzyazı yoğunluğu) ve OLMo-3'ün farklı eğitim/bağlam (`max_pos = 65536`) reçetesi yatıyor.

### 2) OLMo-3'te Base → SFT geçişinde çok sert bir sıçrama var
Pasaj gövdesinde (`word_id >= 5`) Base'den SFT'ye ortalama kelime surprisal artışına bakalım:

| Korpus | OLMo-2 (Base → SFT) | OLMo-3 (Base → SFT) |
|---|---|---|
| Provo | `3.91 → 4.22` (**+0.31** bit) | `4.38 → 5.35` (**+0.97** bit) |
| GECO | `2.88 → 3.21` (**+0.33** bit) | `3.49 → 4.21` (**+0.72** bit) |
| MECO-EN | `2.71 → 3.00` (**+0.29** bit) | `3.21 → 4.07` (**+0.86** bit) |
| Natural Stories | `3.37 → 3.55` (**+0.18** bit) | `3.74 → 4.35` (**+0.61** bit) |

OLMo-3'ün SFT adımı, doğal metin üzerindeki sürpriz artışında OLMo-2'nin SFT adımının **2 ila 3 katı** kadar sert! Bu bulgu WP1.4 chat-template pilotuyla (`outputs/pilot/chat_template_pilot.md`) da bire bir örtüşüyor: OLMo-3 RLVR modeline sohbet şablonu giydirildiğinde pasajın ilk 5 kelimesinde ortalama `+2.84` bitlik dev bir kayma olmuştu (OLMo-2 RLVR'de ise sadece `-0.25` bit). Yani OLMo-3'ün SFT aşaması modeli ChatML/asistan rolüne çok daha agresif biçimde uzmanlaştırmış.

### 3) RLVR aşamasının ağırlığı iki ailede farklı
`DPO → RLVR` adımında iki aile birbirinden ayrılıyor:
- **OLMo-2'de DPO → RLVR neredeyse düzleşiyor:** Gövde surprisal artışı tüm korpuslarda sadece `+0.04` ile `+0.06` bit arası; entropi ise yalnızca `~0.08` bit düşüyor. Yani OLMo-2'de neredeyse tüm dönüşümü **SFT + DPO** yapıyor.
- **OLMo-3'te RLVR hâlâ belirgin itiş yapıyor:** Gövde surprisal'ı `+0.13` ile `+0.16` bit arası artarken, entropi **`0.31`–`0.33` bit** birden düşüyor (OLMo-2'deki düşüşün ~4 katı). Bu da OLMo-3 reçetesindeki RLVR (GRPO) ağırlığının dağılımı daha fazla keskinleştirdiğini gösteriyor.

> **H2 için ilk sinyal ne?**
> Aynı laboratuvardan iki ayrı nesil modelin farklı aşamalarda ağırlık taşıması makale için risk değil, **büyük bir avantajdır**: Eğer Wave 2'de OLMo-2'de PPP bozulması SFT+DPO'da yoğunlaşırken OLMo-3'te SFT + RLVR aşamalarında devam ederse, "hangi yöntem adımı dağılımı daha sert kaydırıyorsa okuma tahminini de o kadar bozuyor" mekanizmasını çapraz nesilde kanıtlamış oluruz.

---

## 3. Başlık: 4 Korpus Arasındaki Farklar PPL ve $H(P)$'ye Nasıl Yansıyor?

Önce dört korpusun yapısal profilini yan yana koyalım (`outputs/diagnostics/corpora_summary.csv` ve metin istatistikleri):

| Korpus | Modalite | Pasaj | Medyan / Maks Kelime | Katılımcı | Atlama (Skip) | Temiz Ort. RT | OOV | Pencere Sınırı |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `provo` | Göz takibi | 55 | 49 / 60 | 84 | %44.1 | 248.0 ms | %0.11 | 0 |
| `geco` | Göz takibi | 4 | 14,195 / 15,134 | 14 | %51.6 | 239.5 ms | %0.94 | 111 |
| `meco_en` | Göz takibi | 12 | 181 / 200 | 46 | %30.6 | 252.3 ms | %0.10 | 0 |
| `natural_stories` | SPR | 10 | 1,025 / 1,099 | 180 | %0.0 | 337.6 ms | %0.06 | 0 |

PPL ve $H(P)$ seviyelerinin korpuslar arasında neden bu kadar değiştiğini dört etken açıklıyor:

1. **Provo neden açık ara en yüksek PPL ve entropiye sahip?**
   - **Çok kısa pasajlar (medyan 49 kelime) ve çok fazla "soğuk başlangıç":** Her pasaj başında bağlam sıfırlandığı için ilk birkaç kelimede model neredeyse kör tahmin yapar (`word_id < 5` ortalaması ~`8.4–10.5` bit; gövde ise ~`3.9–5.7` bit). 49 kelimelik bir metinde bu ilk 5 kelimenin toplam PPL'ye ağırlığı %10'u bulur (GECO'da ise binde birin altındadır).
   - Ayrıca Provo haber, popüler bilim ve kurgu parçalarından oluşan heterojen, yoğun bilgi içeren kısa paragraflar kullanır; doğal olarak tahmini daha zordur.
2. **GECO ve MECO-EN neden en düşük PPL'ye sahip?**
   - **GECO** (Agatha Christie'nin *The Mysterious Affair at Styles* romanının 4 uzun bölümü, bölüm başına ~14 bin kelime): Hikâye içi bağlam, karakter isimleri ve olay akışı oturduğu için model birkaç yüz kelimeden sonra metnin üslubuna ve konusuna kolayca uyum sağlar. Ancak OOV oranı (%0.94) diğerlerinin ~10 katıdır; bunun nedenini 4. başlıkta göreceğiz.
   - **MECO-EN** (12 adet ~180 kelimelik ansiklopedik/açıklayıcı metin): Düzyazısı son derece temiz, standart ve tahmin edilebilir yapıdadır.
3. **Natural Stories nasıl farklılaşıyor?**
   - Her biri ~1,025 kelimelik 10 öyküdür; ancak psikodilbilimsel deney gereği içine bilinçli olarak **nadir sözdizimsel yapılar** (*garden-path*, karmaşık yan tümceler) yerleştirilmiştir. Bu yüzden Base PPL'si (`10.41` / `13.51`) GECO ve MECO-EN'in biraz üzerindedir.
   - En önemli metodolojik ayrım: **SPR (*self-paced reading*)** modalitesidir. Katılımcı her tuşa basarak okuduğu için kelime atlama **%0**, ortalama okuma süresi ise göz takibinden ~90 ms daha yavaştır (`337.6 ms` vs `240–252 ms`). Bu yüzden sonuç tablolarında ve grafiklerde daima göz takibi korpuslarından ayrı raporlanır.
4. **Kayan pencere (`max_len=2048, stride=512`) nerede devreye girdi?**
   - Yalnızca **GECO**'da (`111` pencere sınırı). Provo, MECO-EN ve Natural Stories pasajlarının tamamı tek bir `2048` token'lık pencereye sığdı (`0` sınır geçişi).

---

## 4. Başlık: Denetim Bulguları (`spike_audit.csv` ve `cleaning_audit_*.csv`) — Verideki Pürüzler

Wave 1 sonunda ürettiğimiz denetim raporları (`outputs/diagnostics/spike_audit.csv` toplam **646 satır** ve 4 adet `cleaning_audit_{corpus}.csv`) Wave 2 temizlik ve LME kararları için çok değerli dört somut bulgu verdi:

### 1) GECO'daki yüksek surprisal sıçramalarının kaynağı: üç-nokta ve birleşik tokenlar
`spike_audit.csv` içindeki 646 satırın dağılımı şöyle:
- `592` satır `surprisal_gt_p99_9` (bunların **456'sı GECO'da** — 8 model × ~57 satır)
- `30` satır `window_boundary_gt_3sd` (tamamı GECO'da)
- `24` satır `zero_subtokens` (3 benzersiz satır × 8 model)

`olmo2_7b/base` üzerinde GECO'nun 57 `p99.9` satırını tek tek kontrol ettiğimizde neredeyse tamamının doğal İngilizce kelimeler değil, ham GECO materyalindeki **birleşik/bozuk karakter dizileri** olduğu ortaya çıktı:
- **45 / 57** tanesi üç nokta ile yapışmış ifadeler (`again...after`, `Dorcas...yes...no...not`, `ah...er...Mr....er...Inglethorp."`)
- **13 / 57** tanesi içinde boşluk barındıran çift-kelime/etiket satırları (`"Yes"" ...his`, `Unknown 19`, `Unknown 36`)
- Ayrıca birkaç OCR/kodlama artığı (`erything`, `why?ö`, `û`, `Dr.Bauerstein`).

**İyi haber:** Var olan `has_non_alpha` bayrağımız bu 57 sıçramanın **51'ini** (üç-noktalıların **45/45**'ini ve boşlukluların **13/13**'ünü) şimdiden yakalıyor! Geriye yalnızca `has_non_alpha == False` olan 6 satır kalıyor (`"Ca-y-est!`, `mother-in-law's` ×2, `erything`, `û`, `mantel-piece.`). Yine de bu birleşik satırların özellikle komşu kelimelerin **spillover** hesabını ve `spaCy` cümle ayrıştırmasını kirletmemesi için Wave 2'de dikkatli olunmalı.

### 2) Pencere sınırları (`window_boundary_gt_3sd`) sorun çıkarıyor mu?
Hayır. GECO boyunca 4 pasaj × 111 pencere sınırı × 8 model = **888** sınır geçişinden yalnızca **30'unda (%3.4)** komşu ortalamasından $>3\sigma$ sıçrama görüldü; üstelik örnekler (`green,`, `Hired`, `unmistakable`) zaten bağlamsal olarak anlamlı içerik kelimeleri. Yani `max_len=2048, stride=512` kayan penceremiz yapay sıçrama üretmiyor. (Wave 2'de pencere sınırı kelimelerini düşüren küçük bir duyarlılık kontrolü eklemek yeterli.)

### 3) Sıfır alt-token (`zero_subtokens`) ve `punctuation_merged`
- Tüm 4 korpus boyunca yalnız noktalama olan ve bu yüzden `n_subtokens == 0` (`surprisal = NaN`) çıkan sadece **3 benzersiz satır** var (`provo` pasaj 36 kelime 23 `?`; `meco_en` pasaj 7 kelime 166 `–` ve pasaj 9 kelime 94 `–`). Bu durum, spillover hesaplarken `n_subtokens == 0` satırlarının **atlandığı stimulus-sıralı** kuralın neden gerekli olduğunu doğruluyor.
- `punctuation_merged == True` (bir harf + noktalama işaretinin tek BPE token'ında birleşmesi) ise 4 korpusun tamamında **0 kez** görüldü. Token-kelime hizalamamız son derece temiz.

### 4) Temizlik bayrakları ve **MECO-EN'de yakalanan kritik `go_past` bulgusu**
Katılımcı × kelime tablolarını (`*_rt.parquet`) taradığımızda önemli yapısal farklılıklar gördük:
- **Çok kısa fiksasyonlar (`RT < 50 ms`):** Provo ve Natural Stories'de **0**, GECO'da **2,103**, MECO-EN'de **248** satır. Mevcut `min_rt_ms = 50.0` filtremiz bunları temizliyor.
- **Satır başı/sonu bayrakları (`is_line_initial`, `is_line_final`):** Provo (%7.0) ve GECO'da (%7.5) mevcut; MECO-EN ve Natural Stories'de ham veride satır bilgisi yok (%0).
- **Yeni kritik bulgu (`meco_en` `rt_go_past == 0.0`):** Birincil ölçütümüz olan `rt_first_pass` tüm göz takibi korpuslarında tamamen sorunsuz. Ancak ikincil ölçütlere baktığımızda, `meco_en` içinde **atlanmamış (`skipped == False`) 58,746 satırın 22,686'sında (%38.6)** `rt_first_pass > 0` iken **`rt_go_past == 0.0`** olduğunu gördük! (Provo ve GECO'da bu sayı `0`.) MECO-EN ham `.rda` dosyasında `firstrun.gopast` / `gopast` sütununun bazı durumlarda `0` kodlanmış olmasından kaynaklanıyor olabilir. Wave 2'de ikincil `go_past` analizini yazmadan önce ham `.rda` kodlamasını kontrol edip bilinçli bir kural koymalıyız (aksi hâlde ya %38.6 veri sessizce düşer ya da regresyon LME'ye `0.0 ms` girer).

---

## 5. Başlık: H1–H3 Hipotezleri ve Wave 2'deki 7 Taslak Kararın Kontrolü

Wave 1 sonuçları ışığında araştırma hipotezlerimiz ve Wave 2'deki 7 taslak tasarım kararı şu şekilde netleşiyor:

### Hipotezlerde son durum
- **H1 (Post-training PPP'yi düşürür):** PPL yükselişi ve aşırı güven açığı her aşamada son derece net; ancak "daha kötü PPL kesin daha düşük PPP mi getirir?" sorusunun cevabı Wave 2'deki LME/CV sonucuna bağlı.
- **H2 (Hangi aşama sürüklüyor?):** OLMo-2'de SFT + DPO ağır basarken OLMo-3'te SFT çok sert ve RLVR de belirgin devam ediyor. Bu fark, mekanizmayı tek bir etikete değil "dağılım kaymasının şiddetine" bağlamak için harika bir fırsat.
- **H3 ($T$-ölçeklemesi kaybı geri alır mı?):** En heyecanlı nokta burası. PPL'nin $T^*$'da bile Base'e dönmemesi, sadece entropi daralması değil **yapısal kelime sıralaması değişimi** de olduğunu şimdiden gösterdi. Wave 2, insan okuma sürelerinin hangisinden ne kadar etkilendiğini ayıracak.

### Wave 2 için 7 taslak kararın Wave 1'e göre stres testi

| # | Taslak Karar | Wave 1 Kontrolü ve Durum |
|---|---|---|
| **1** | Julia `MixedModels.jl` birincil + inner 21-$T$ CV ve testler için saf Python panel backend | **Onaylı.** Hız ve yakınsama açısından GECO (312K temiz satır) ve Natural Stories (847K satır) ölçeği için gerekli. |
| **2** | Ham `ms` (`RT`) birincil; `log(RT)`, `go_past`, `total`, `skipped` ikincil | **Güncelleme Notu:** Birincil `first_pass` temiz; ancak **MECO-EN `rt_go_past == 0.0` (%38.6)** durumu ikincil `go_past` modellerinden önce `.rda` ham sütunlarına bakılarak çözülmeli. |
| **3** | GECO için 500 kelimelik ardışık örtüşmeyen bloklar (~113 blok → 10-fold `GroupKFold`, blok ilk 2 kelime düşülür, `(1\|subject_id) + (1\|block_id)`) | **Wave 1 ile güçlü doğrulama:** GECO yalnız 4 pasajdan oluştuğu için `text_id` bazlı CV zaten imkânsız; 500 kelimelik blok tasarımı hem sızıntıyı önlüyor hem de `window_boundary` etkisini temizlemede kolaylık sağlıyor. |
| **4** | Stimulus sıralı $w_{i-1}, w_{i-2}$ spillover (`n_subtokens == 0` atlanır) + göz takibi için `prev1_skipped` | **Wave 1 ile doğrulandı:** 3 `zero_subtokens` satırı ve yüksek atlama oranları (%31–52) bu tasarımı şart koşuyor. GECO'daki üç-noktalı/boşluklu satırların `has_non_alpha` ile ne kadar temizlendiğini spillover filtresinde de gözetmeliyiz. |
| **5** | Çift-yönlü $T_{\text{eq}}$ (Base üzerinde $T_{\text{eq}}^{\text{low}} < 1$ ve $T_{\text{eq}}^{\text{high}} > 1$ + ortak ulaşılabilir taban) + gerekirse Modal kuyruk taraması | **Wave 1'le kesinleşen zorunluluk!** `val_logits.npz` üzerinde post-trained modeller kendi $T$ değerleriyle **asla** Base PPL'sine (`10.84` / `13.90`) inemiyor; buna karşılık Base model `[0.50, 2.50]` aralığında iki yönde de (`T<1` ve `T>1`) tüm SFT/DPO/RLVR PPL'lerine ulaşabiliyor (aşağıdaki tabloya bak). |
| **6** | `spaCy` + `en_core_web_trf` + `naturalstories` gold UD/garden-path | **Dikkat notu:** GECO'daki `...` ve boşluklu satırlar ayrıştırıcıyı zorlayabilir; ham vs temiz kelime hizalamasına dikkat edilmeli. |
| **7** | `text_id`/`block_id`-CV altında subject-conditional Gaussian logLik + cluster bootstrap/permütasyon + Provo `raw` vs `minimal_chat` kontrolü | **Wave 1 ile güçlendi:** OLMo-3 RLVR'de şablon kaynaklı `+2.84` bitlik ilk-5-kelime farkı görüldüğü için Provo `raw` vs `minimal_chat` PPP duyarlılık kontrolü hakemlere karşı mükemmel bir kalkan olacak. |

*Karar 5'in sayısal kanıtı (`val_logits.npz` üzerinden PPL aralığı):*

| Aile | Aşama | $T=0.50$ | $T=1.00$ | En İyi PPL @ $T$ | $T=2.50$ |
|---|---|---:|---:|---:|---:|
| `olmo2_7b` | Base | 27.99 | **10.84** | **10.84** @ 1.00 | 114.36 |
| `olmo2_7b` | SFT | 47.29 | 13.26 | 12.84 @ 1.10 | 111.79 |
| `olmo2_7b` | DPO | 88.67 | 16.75 | 14.91 @ 1.20 | 97.00 |
| `olmo2_7b` | RLVR | 100.59 | 17.54 | 15.22 @ 1.30 | 92.25 |
| `olmo3_7b` | Base | 37.31 | **13.90** | **13.90** @ 1.00 | 183.29 |
| `olmo3_7b` | SFT | 176.01 | 26.51 | 24.84 @ 1.10 | 371.43 |
| `olmo3_7b` | DPO | 267.52 | 31.23 | 27.95 @ 1.20 | 385.58 |
| `olmo3_7b` | RLVR | 364.80 | 34.38 | 28.86 @ 1.20 | 330.32 |

Görüldüğü gibi `olmo2_7b` Base, $T \in [0.50, 2.50]$ içinde `10.84`'ten `27.99`'a ve `114.36`'ya çıkabildiği için tüm post-trained aşamaların (`13.26`, `16.75`, `17.54`) PPL'sine **iki taraftan da** erişebiliyor (`olmo3_7b` Base de `13.90` tabanından `37.31` ve `183.29`'a çıkarak SFT `26.51`, DPO `31.23`, RLVR `34.38` değerlerine iki taraftan erişebiliyor). Tersi ise (RLVR'yi Base PPL'sine indirmek) mümkün değil; bu yüzden çift-yönlü $T_{\text{eq}}$ ve ortak ulaşılabilir taban tasarımı tam isabet.

---

## Adım 3 Tartışma Kontrol Listesi

Bu dokümanı bölüm bölüm sindirip konuşabiliriz:
- [ ] **Bölüm 1:** PPL artarken $H(P)$ düşüşü, aşırı güven açığı ve iki bileşenli mekanizma (keskinleşme + sıralama kayması)
- [ ] **Bölüm 2:** OLMo-2 vs OLMo-3 ayrışması (Base farkı, OLMo-3 SFT sıçraması, RLVR farkı)
- [ ] **Bölüm 3:** 4 korpusun yapısal farklılıkları (Provo kısa pasaj etkisi, GECO uzun roman, Natural Stories SPR)
- [ ] **Bölüm 4:** `spike_audit.csv` & temizlik bulguları (GECO birleşimleri, pencere sınırı, MECO-EN `rt_go_past == 0.0`)
- [ ] **Bölüm 5:** H1–H3 değerlendirmesi ve Wave 2 için 7 taslak kararın son kontrolü
