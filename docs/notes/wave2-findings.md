# Wave 2'den Çıkarılanlar — Bilimsel Bulgular ve Çıkarım Notları

> **Bu doküman nedir?** Wave 2 (Faz 3–4: WP3.1–WP4.4) için kalıcı bilimsel analiz notu. İçerdikleri:
> - LME/CV ile ölçülen psikometrik tahmin gücü (*psychometric predictive power*, PPP; $\Delta\text{LogLik}$);
> - 248 hücrelik duyarlılık matrisi;
> - sıcaklık ölçekleme ($T^*$ / $T_{\text{eq}}$) mekanizma testleri;
> - dilbilimsel anotasyon denetimi.
>
> Bulgular, makale yazımına doğrudan aktarılabilecek akademik bir düzende sunuluyor. Tüm sayılar `outputs/lme_cv/`, `outputs/temperature/` ve `outputs/diagnostics/` altındaki çıktı dosyalarından alınmıştır. Belirsiz yorumlar **açık soru** olarak işaretlidir. *(Wave 1 bulguları → [wave1-findings.md](wave1-findings.md); projenin sıfırdan bugüne durumu → [project-status.md](project-status.md); tasarım sözleşmesi → [2026-12-10-f1-wave2-design.md](../superpowers/specs/2026-12-10-f1-wave2-design.md).)*

---

## Büyük Resim: Wave 2'de Ne Yaptık, Ne Gördük?

**Soru.** Wave 1, iki model ailesinde (`olmo2_7b`, `olmo3_7b`) ve dört eğitim aşamasında (`base` → `sft` → `dpo` → `rlvr`) şunu gösterdi: kelime perplexity'si (PPL) monoton artıyor, sonraki-token entropisi monoton düşüyor. Wave 2 iki soruyu yanıtlıyor:
- Bu dağılım kayması, modelin insan okuma davranışını tahmin etme gücüne yansıyor mu?
- Yansıyorsa, hangi aşamada?

**Ölçüm.** Her checkpoint × korpus hücresinde iki doğrusal karma modelin (LME) metin-gruplu çapraz doğrulamadaki test log-olabilirliği karşılaştırıldı. PPP, M1 ile M0 arasındaki **gözlem başına** log-olabilirlik farkıdır (nats).

**Ana sonuç** (`outputs/lme_cv/summary_primary.csv`):
- Birimler: PPP ve Base'e fark ×10⁻³ nats/gözlem.
- Köşeli parantez: %95 küme-bootstrap güven aralığı (GA).
- $p$: Base'e karşı permütasyon testi.
- Kalın hücre: GA'sı sıfırı dışlıyor.

| Korpus (modalite) | Aile | Base PPP | SFT − Base | DPO − Base | RLVR − Base |
|---|---|---:|---:|---:|---:|
| GECO (göz) | `olmo2_7b` | 2.15 | +0.07 [−0.06, 0.19] | **−0.16** [−0.30, −0.01], $p$=.027 | **−0.20** [−0.33, −0.05], $p$=.011 |
| GECO (göz) | `olmo3_7b` | 3.09 | −0.08 [−0.27, 0.13] | **−0.45** [−0.65, −0.23], $p$<.001 | **−0.55** [−0.76, −0.33], $p$<.001 |
| Provo (göz) | `olmo2_7b` | 2.64 | −0.27 [−0.79, 0.18] | −0.52 [−1.13, 0.04], $p$=.104 | −0.55 [−1.17, 0.02], $p$=.088 |
| Provo (göz) | `olmo3_7b` | 2.65 | +0.46 [−0.55, 1.50] | +0.47 [−0.71, 1.81] | +0.35 [−0.75, 1.52] |
| MECO-EN (göz) | `olmo2_7b` | −0.17 | −0.01 [−0.13, 0.15] | 0.00 [−0.28, 0.33] | +0.01 [−0.27, 0.34] |
| MECO-EN (göz) | `olmo3_7b` | 0.09 | +0.24 [−0.01, 0.49] | +0.19 [−0.11, 0.54] | +0.12 [−0.20, 0.52] |
| Natural Stories (SPR) | `olmo2_7b` | 0.56 | +0.15 [0.01, 0.33]* | +0.12 [−0.06, 0.32] | +0.11 [−0.07, 0.31] |
| Natural Stories (SPR) | `olmo3_7b` | 1.10 | +0.06 [−0.02, 0.14] | −0.01 [−0.12, 0.09] | −0.09 [−0.22, 0.04] |

\* GA sıfırı kıl payı dışlıyor, ama permütasyon testi anlamlı değil ($p$=.088).

**Özet bulgu.** Post-training'in okuma davranışı tahminine etkisi **aşamaya özgü, küçük ve modaliteye bağlı**:
- Taklit öğrenmesi (SFT), hiçbir hücrede PPP'yi anlamlı biçimde değiştirmiyor.
- Kayıp, tercih ve ödül optimizasyonu aşamalarında (DPO, RLVR) ortaya çıkıyor.
- Birincil testte kayıp, uzun doğal metinli göz takibi korpusu GECO'da, iki model ailesinde de anlamlı.
- Kısa pasajlı korpuslarda (Provo, MECO-EN) ve kendi hızında okumada (SPR, Natural Stories) birincil test Base'den ayrışma göstermiyor.

Bu desen, araştırma planında önceden kilitlenen yorum matrisinin **"Aşamalar ayrışıyor"** satırına karşılık geliyor.

---

## 1. Başlık: Yöntem Özeti

### 1.1 Veri ve modeller
- **Checkpoint'ler:** OLMo-2 7B ve Olmo-3 7B zincirlerinin Base, SFT, DPO ve RLVR checkpoint'leri; toplam 8.
- **Çıkarım sözleşmesi (Wave 1'de kilitlendi):**
  - ham metin devamı (`raw`), tek tip BOS;
  - tam `bf16` ağırlıklar, `float32 log_softmax`;
  - kayan pencere 2048/512;
  - alt-kelime → kelime birleştirme Kiegeland vd. (ACL 2026) kuralıyla.
- **Korpuslar:**

| Korpus | Modalite | Gözlem | CV grubu |
|---|---|---:|---|
| Provo | göz takibi | 107,463 | 55 pasaj |
| GECO | göz takibi | 305,495 | 114 blok (500 kelimelik) |
| MECO-EN | göz takibi | 57,440 | 12 metin |
| Natural Stories | SPR | 847,156 | 10 hikâye |

- Dundee'ye erişim zamanında gelmedi; Wave 2 Dundee'siz yürütüldü.

### 1.2 İstatistiksel model
- **M0 (taban):**
  - sabit etkiler: kelime uzunluğu, `log_freq` (`wordfreq` Zipf), spillover ($w_{i-1}$, $w_{i-2}$ uzunluk ve frekans), metin içi ve satır içi konum, önceki kelimenin atlanması;
  - rastgele etkiler: `(1 | subject) + (1 | metin/blok)`.
- **M1:** M0'a surprisal($w_i$), surprisal($w_{i-1}$) ve surprisal($w_{i-2}$) eklenir.
- **Bağımlı değişken (birincil):** `first_pass` okuma süresi (ham ms).
- **Çapraz doğrulama:**
  - metin-gruplu K-katlı CV: MECO-EN'de K = 12 (metin başına bir kat), diğerlerinde K = 10;
  - standardizasyon yalnız eğitim katından hesaplanır (sızıntısız);
  - spillover uyaran sırasını izler.
- **Belirsizlik:**
  - %95 GA: metin/blok düzeyinde küme bootstrap'ı (B = 2000);
  - eşleştirilmiş permütasyon testi (B = 5000).
- **Uygulama:** Julia `MixedModels.jl`, durumsuz batch işçisi.

### 1.3 PPP'nin yorumu: afin değişmezlik
M1'de surprisal standardize edilip serbest bir eğimle modele girer. Bu yüzden surprisal'a uygulanan her afin dönüşüm ($s' = a\,s + b$) PPP'yi **değiştirmez**. PPP yalnızca kelimeler arası **göreli** surprisal profili değiştiğinde değişir.

Sonuç: post-training'in surprisal'ı tüm kelimelerde benzer ölçüde büyüten bileşeni, okuma süresi tahmini açısından görünmezdir. Wave 1'deki büyük PPL artışının PPP'ye yalnız küçük bir kayıp olarak yansıması bu özellikle tutarlıdır (bkz. §7).

---

## 2. Başlık: H1 — Post-Training PPP'yi Düşürüyor mu?

### 2.1 Göz takibi
- **GECO.**
  - Base PPP iki ailede de güçlü ($p$ < .001).
  - DPO ve RLVR'deki kayıp iki ailede de anlamlı.
  - Göreli büyüklük:
    - `olmo2_7b`: Base PPP'nin %7.4'ü (DPO) ve %9.3'ü (RLVR);
    - `olmo3_7b`: Base PPP'nin %14.6'sı (DPO) ve %17.8'i (RLVR).
- **Provo.**
  - `olmo2_7b`'de DPO/RLVR kaybının nokta tahmini GECO'dakinden büyük: −0.52 / −0.55, yani Base PPP'nin ≈ %20'si.
  - Ancak 55 pasajlık metin-gruplu CV'de GA'lar sıfırı kıl payı içeriyor ($p$ = .104 / .088).
  - `olmo3_7b`'de nokta tahminleri pozitif (+0.35 … +0.47) ve GA'lar çok geniş.
- **MECO-EN.**
  - Taban etkisi: Base modellerde bile surprisal katkısı sıfırdan ayırt edilemiyor (`olmo2_7b` −0.17, $p$ = .70; `olmo3_7b` +0.09, $p$ = .87).
  - Base sinyalinin bulunmadığı bir korpusta aşamaya bağlı kayıp gözlenemez; bu korpus H1 için bilgi taşımıyor.

### 2.2 Kendi hızında okuma (SPR)
- **Natural Stories.**
  - Base PPP `olmo3_7b`'de anlamlı (1.10, $p$ = .003), `olmo2_7b`'de anlamlı değil (0.56, $p$ = .106).
  - Hiçbir aşama, permütasyon testinde Base'den anlamlı biçimde ayrışmıyor.
  - SPR'deki surprisal sinyali (Base PPP 0.56–1.10) göz takibindekinden (GECO 2.15–3.09) zayıf. Bu da aşama farklarını ayırt etme gücünü sınırlıyor.

> **Yorum (H1).** H1 **kısmen doğrulandı**. Post-training PPP'yi düşürüyor, ama iki koşulla:
> - yalnız tercih/ödül optimizasyonu aşamalarında;
> - birincil testte yalnız uzun doğal metinli göz takibi verisinde.
>
> Etki küçük: Base PPP'nin %7–18'i. Literatürdeki "instruction-tuned modeller okuma davranışını base modellerden daha kötü tahmin eder" genellemesi (Kuribayashi vd., NAACL Findings 2024), bu veride **aşama ve modalite koşuluna bağlı** bir iddiaya dönüşüyor.

---

## 3. Başlık: H2 — Kayıp Hangi Geçişte Yoğunlaşıyor?

### 3.1 Ardışık aşama farkları
Aşağıdakiler birincil tablodan türetilmiş nokta tahminleri; Base'e farkların aritmetik farkı olarak hesaplandı. Bu kontrastlar için GA ve test henüz hesaplanmadı (bkz. §8).

| Korpus | Aile | Base → SFT | SFT → DPO | DPO → RLVR |
|---|---|---:|---:|---:|
| GECO | `olmo2_7b` | +0.07 | −0.23 | −0.04 |
| GECO | `olmo3_7b` | −0.08 | −0.37 | −0.10 |
| Provo | `olmo2_7b` | −0.27 | −0.25 | −0.03 |
| Provo | `olmo3_7b` | +0.46 | +0.01 | −0.12 |

- **GECO:** İki ailede de en büyük adım **SFT → DPO**. DPO → RLVR küçük bir ek kayıp getiriyor.
- **Provo/`olmo2_7b`:** Kayıp Base → SFT ve SFT → DPO adımlarına yaklaşık eşit bölünüyor; iki adım da tek başına anlamlı değil.
- **SFT:** Base'e farkı hiçbir hücrede anlamlı değil.

### 3.2 Aileler arası karşılaştırma
- **Kaymanın büyüklüğü PPP kaybını belirlemiyor.**
  - Wave 1'de OLMo-3'ün SFT adımı, doğal metin surprisal'ını OLMo-2'nin SFT adımının 2–3 katı artırmıştı. Buna rağmen OLMo-3 SFT, PPP açısından nötr.
  - Yani en büyük surprisal kayması PPP kaybı üretmiyor; PPP kaybı DPO ile başlıyor.
  - Wave 1'de önerilen "dağılım kaymasının şiddeti PPP kaybını belirler" açıklaması bu veride desteklenmiyor.
  - Belirleyici olanın kaymanın **büyüklüğü değil türü**, yani göreli surprisal profilini bozup bozmadığı olduğu düşünülüyor (bkz. §1.3).
- **GECO'da büyüklük uyumu.**
  - DPO/RLVR kaybı OLMo-3'te OLMo-2'dekinin yaklaşık 2.8 katı (−0.45/−0.55'e karşı −0.16/−0.20).
  - Wave 1'deki GECO aşırı güven açığı da OLMo-3 RLVR'de (+1.54 bit) OLMo-2 RLVR'dekinin (+0.82 bit) yaklaşık iki katıydı.
- **Provo'da aile × korpus ayrışması.**
  - OLMo-2 kaybediyor; OLMo-3'te ise PPP anlamsız biçimde artıyor.
  - Bunun gerçek bir etkileşim mi, yoksa 55 kısa pasajdan kaynaklanan örnekleme gürültüsü mü olduğu **açık soru**.

> **Yorum (H2).** H2 **doğrulandı**. PPP kaybını belirli aşamalar sürüklüyor: taklit öğrenmesi (SFT) değil, tercih/ödül optimizasyonu (DPO, RLVR).
> - Desen iki model neslinde aynı.
> - Etkinin yöntem türüne kadar izlenebilmesi, çalışmanın ana katkısı olan aşama düzeyinde ayrıştırmanın doğrudan sonucu.

---

## 4. Başlık: H3 — Sıcaklık Ölçekleme Kaybı Geri Alıyor mu?

<!-- H3: outputs/temperature/ sonuçları geldiğinde doldurulacak: nested T* (Base_T* dahil), eşit-PPL (T_eq) karşılaştırmaları, toplamsal ayrıştırma (toplam kayıp = kalibrasyon + artık yapısal), h3_matrix_report.md ↔ yorum matrisi eşlemesi. Karar (11 Ara 2026, F): birincil H3 ölçütü Δ_matched = PPP(Aşama, T*_Aşama) − PPP(Base, T*_Base) ve Recovery_matched (tanım F onayı bekliyor); eski Recovery (payda Base T=1, `temperature.py:607–621`) yalnız teknik ek / kod yorumunda eski ölçüt. Δ_matched için eşleştirilmiş permütasyon/bootstrap testi `obs_loglik.arrow`'dan (sıfır GPU) eklenecek. Sınırdaki 25 hücre sabit üst sınırlı kuyruk taramasından sonra raporlanır. OLMo-3 için token düzeyi sıra tanısı sonucu da buraya eklenecek. -->

**Ön sonuç (12 Ara, kuyruk taraması öncesi; H3 birleştirmesi sürüyor).** $\Delta_{\text{matched}}$ eşleştirilmiş testi (küme bootstrap %95 GA, B=2000; işaret çevirme permütasyon $p$, B=5000, tohum 42; satırlar `row_uid` ile eşleşir; hücre başına 305.495 gözlem, 0 düşen) kuyruk öncesi tabloyla koşuldu. Birimler ×10⁻³ nat/gözlem.
- **OLMo-3 GECO (nihai):** SFT −0,247 (GA −0,451…−0,025; $p$ = 0,024); DPO −0,601 (−0,837…−0,358; $p$ = 0,0002); RLVR −0,596 (−0,829…−0,352; $p$ = 0,0002). $T^*$ bu hücrelerde ızgara içinde olduğundan (1,9–2,1) kuyruk taraması sonucu değiştirmez: global sıcaklık ölçeklemesi OLMo-3 GECO kaybını kapatmıyor; sıcaklıkla giderilemeyen artık istatistiksel olarak destekleniyor. Betimleyici sıra tanısı (`c791494`; project-status §10 madde 1) bununla tutarlı ama nedensel değil.
- **OLMo-2 GECO (geçici):** DPO −0,005 ($p$ = 0,96) ve RLVR −0,003 ($p$ = 0,98) ≈ 0; ancak $T^*$ üst sınırda (alt sınır), kuyruk sonrası değişebilir. SFT +0,185 ($p$ = 0,025): eşleştirilmiş $T^*$'de Aşama, Base'in üstünde.
- Diğer hücreler kuyruk öncesi çoğunlukla anlamlı değil ve çoğu alt sınır; hüküm kuyruk sonrası nested $T^*$ (şu an 6/25 hücre, park) bitince verilir. $\text{Recovery}_{\text{matched}}$ tanımı F onayı bekliyor.

### 4.1 Validasyon logitleri üzerinde sürekli kalibrasyon (kesin)
Kaynak: `outputs/temperature/val_logits_calibration.csv` (~2.000 token'lık validasyon alt kümesi).

| Aile | Aşama | NLL-optimal $T$ | PPL @ $T$ | Base'in bu aşamanın $T{=}1$ PPL'sine eşitlendiği $T$ (alt / üst) |
|---|---|---:|---:|---|
| `olmo2_7b` | Base | 1.040 | 10.81 | — |
| `olmo2_7b` | SFT | 1.129 | 12.81 | 0.75 / 1.38 |
| `olmo2_7b` | DPO | 1.243 | 14.86 | 0.64 / 1.56 |
| `olmo2_7b` | RLVR | 1.268 | 15.19 | 0.62 / 1.59 |
| `olmo3_7b` | Base | 1.021 | 13.89 | — |
| `olmo3_7b` | SFT | 1.149 | 24.65 | 0.58 / 1.62 |
| `olmo3_7b` | DPO | 1.180 | 27.91 | 0.54 / 1.71 |
| `olmo3_7b` | RLVR | 1.232 | 28.77 | 0.52 / 1.75 |

- Base modeller $T \approx 1$'de kalibre.
- NLL-optimal $T$ aşama ilerledikçe monoton büyüyor. Bu, post-training'in aşırı keskinleşme yarattığını gösteriyor.
- Optimal $T$'de bile post-trained PPL Base'e dönmüyor (ör. `olmo3_7b` RLVR 28.77, Base 13.89). Yani keskinleşmenin yanında bir sıralama kayması da var.
- Tüm $T_{\text{eq}}$ kökleri arama aralığının içinde; `out_of_bounds` bayrağı hiçbir satırda yok.
- Sürekli ve ızgara NLL farkı 0.0014–0.011 bit.

---

## 5. Başlık: Sağlamlık — Duyarlılık Matrisi

`outputs/lme_cv/summary_sensitivity.csv` 248 hücre içeriyor; hiçbirinde başarısız fold ya da tekil fit yok. Aşağıda DPO/RLVR'nin Base'e farkı (×10⁻³ nats/gözlem) ve permütasyon $p$ değeri veriliyor.

### 5.1 GECO

| Varyant | `olmo2_7b` DPO / RLVR | `olmo3_7b` DPO / RLVR |
|---|---|---|
| Birincil (`first_pass`) | −0.16 / −0.20 ($p$ .027 / .011) | −0.45 / −0.55 ($p$ < .001) |
| `log_rt` | −0.14 / −0.17 ($p$ .029 / .011) | −0.33 / −0.42 ($p$ < .001) |
| `total` | −0.20 / −0.27 ($p$ .18 / .067) | −0.77 / −0.99 ($p$ < .001) |
| `quadratic` (M1_quad − M0) | −0.13 / −0.17 ($p$ .073 / .026) | −0.43 / −0.53 ($p$ < .001) |
| `random_slopes` | −0.23 / −0.28 ($p$ .017 / .004) | −0.49 / −0.59 ($p$ < .001) |
| `subject_cv` | −0.17 / −0.21 ($p$ .003 / .001) | −0.41 / −0.46 ($p$ ≤ .001) |
| `no_window_boundary` | −0.17 / −0.21 ($p$ .018 / .007) | −0.45 / −0.55 ($p$ < .001) |
| `skipped_glmm` (atlama) | −0.04 / −0.05 ($p$ .053 / .031) | −0.11 / −0.12 ($p$ < .001) |
| `go_past` | +0.02 / +0.01 ($p$ .67 / .86) | +0.08 / +0.06 ($p$ .16 / .29) |

- Kayıp, `go_past` dışındaki tüm varyantlarda aynı yönde korunuyor: log dönüşümü, toplam okuma süresi, rastgele eğimler, katılımcı bazlı CV, pencere sınırı dışlama ve atlama modeli.
- `go_past`'te kayıp yok. SFT'de küçük ama anlamlı bir kazanç bile var (`olmo2_7b` +0.08, $p$ = .012; `olmo3_7b` +0.18, $p$ = .002).

### 5.2 Provo/`olmo2_7b`: birincil testin gücü
Birincil testte $p$ ≈ .09–.10 olan DPO/RLVR kaybı, ikincil ölçütlerin çoğunda anlamlı:

| Varyant | DPO / RLVR | $p$ |
|---|---|---|
| `total` | −1.63 / −1.70 | .005 / .004 |
| `go_past` | −0.19 / −0.19 | .034 / .037 |
| `random_slopes` | −1.06 / −1.12 | .037 / .029 |
| `skipped_glmm` | −0.15 / −0.16 | .039 / .032 |
| `subject_cv` | −0.38 / −0.40 | < .001 |
| `log_rt` (yön aynı, anlamsız) | −0.37 / −0.39 | .12 / .097 |

Bu desen, Provo'daki birincil sonucun etkinin yokluğundan çok **istatistiksel gücün yetersizliğinden** kaynaklandığını düşündürüyor.

### 5.3 Provo/`olmo3_7b`: süre ile atlama ayrışması
- Okuma süresi varyantlarının hiçbirinde kayıp yok. `subject_cv`'de SFT ve DPO küçük bir kazanç gösteriyor (+0.31 / +0.33, $p$ = .023 / .032).
- Buna karşılık atlama olasılığında kayıp **SFT'den itibaren** anlamlı: SFT, DPO ve RLVR için sırasıyla −0.23 / −0.32 / −0.34 ($p$ = .013 / .003 / .003).

### 5.4 Atlama: bağımsız ikinci kanıt hattı
`skipped_glmm`, atlanma olasılığı için kurulan lojistik GLMM. İki büyük göz takibi korpusunda tutarlı sonuç veriyor: post-trained modellerin surprisal'ı, bir kelimenin atlanıp atlanmayacağını Base'inkinden daha kötü tahmin ediyor.
- Kayıp `olmo3_7b`'de SFT'den, `olmo2_7b`'de DPO'dan itibaren başlıyor.
- MECO-EN'de anlamlı değil.

Atlama, okuma süresinden bağımsız bir erken göz hareketi kararı. Bu yüzden bu bulgu, süre ölçütlerinden ayrı bir kanıt hattı oluşturuyor.

### 5.5 Diğer varyantlar
- **Doğrusal olmama:**
  - `M1_quad − M1` farkı GECO, MECO-EN ve Natural Stories'in hiçbir hücresinde anlamlı değil.
  - Provo/`olmo3_7b` Base'de kuadratik terim küçük bir kayıp getiriyor (−0.17, $p$ = .038).
  - Sonuç: doğrusal surprisal–RT ilişkisi bu veride yeterli.
- **Prompt kipi (`minimal_chat`, Provo):**
  - RLVR'de `raw` ile `minimal_chat` arasındaki PPP farkı anlamsız (`olmo2_7b` +0.10, $p$ = .91; `olmo3_7b` −0.30, $p$ = .45).
  - Base hücrelerinde fark tam sıfır. Base modellerde iki prompt kipinin aynı girdiye indirgendiği düşünülüyor (**açık soru**, doğrulanmadı).
- **Katılımcı bazlı CV:**
  - GA'lar, birincil metin-gruplu CV'ye göre ortalama 1.8 kat geniş (`gate1_diagnostics.md` §3).
  - Natural Stories/`olmo3_7b` RLVR'de küçük bir kayıp var (−0.10, $p$ < .001); birincil testte görünmüyor.
- **MECO-EN `go_past`:**
  - Base PPP negatif (`olmo3_7b` −0.35, $p$ = .005).
  - Post-trained aşamaların Base'e göre "kazancı" (+0.14 … +0.41) bu negatif tabana göre ölçülüyor ve yorumlanamaz.

> **Yorum (sağlamlık).** GECO'daki DPO/RLVR kaybı tek bir modelleme seçimine bağlı değil:
> - erken süre ölçütlerinde, toplam süre ölçütünde ve atlama kararında korunuyor;
> - regresyonları da içeren `go_past` ölçütünde görünmüyor.
>
> Bu erken/geç ayrışması, tercih/ödül optimizasyonunun özellikle erken sözcüksel öngörüye karşılık gelen sinyali bozduğu yorumuyla tutarlı (**açık soru**, bkz. §8).

---

## 6. Başlık: Kapı 1 ve Veri Kalitesi

### 6.1 Yakınsama ve tekillik
`outputs/lme_cv/gate1_diagnostics.md` kontrol listesinin tamamı işaretli:
- **Birincil paket:** 32 hücre; `n_failed_folds` = 0, `n_singular_folds` = 0.
- **Duyarlılık paketi:** 248 hücre; `n_failed_folds` = 0, `n_singular_folds` = 0. Buna `random_slopes` (32 hücre) ve `skipped_glmm` (24 hücre) dahil.
- **GA genişliği:** Birincil metin-gruplu CV'de ortalama %95 GA genişliği 0.00148 nats/gözlem (min 0.00056, max 0.00341).

### 6.2 Kararsız tahmin uyarısı: Natural Stories `random_slopes`
Gate 1 tekillik bildirmiyor, ama Natural Stories `random_slopes` hücrelerinde PPP kararsız:
- `olmo3_7b` Base: −14.28 ×10⁻³ ($p$ = 1.0);
- SFT ve DPO'nun Base'e "farkı": +16.03 / +15.87.

Bu değerler, birincil analizin ve diğer varyantların ölçeğinin (≈ 0–3 ×10⁻³) çok dışında. Rastgele eğimli modelin SPR test katlarında kararsız tahmin ürettiği düşünülüyor. Bu hücreler yorumdan dışlanıyor; kök neden incelenmedi (**açık soru**).

### 6.3 Dilbilimsel anotasyon
Kaynak: `outputs/diagnostics/linguistics_summary.csv`.

| Korpus | Kelime | Geçerli (alfabetik) | `align_ok_rate` | p75 bağımlılık uzunluğu | Garden-path kelime |
|---|---:|---:|---:|---:|---:|
| `provo` | 2,743 | 2,732 | 1.0 | 3 | 0 |
| `geco` | 56,410 | 55,880 | 1.0 | 2 | 0 |
| `meco_en` | 2,108 | 2,102 | 1.0 | 2 | 0 |
| `natural_stories` | 10,256 | 10,256 | 1.0 | 3 | 1,108 |

**Gold UD kapısı (karar: 10 Aralık 2026).** Natural Stories'te spaCy `en_core_web_trf` bağımlılık uzunluğu ile gold UD arasındaki uyum **Spearman ρ = 0.709** ve $\ge 0.70$ eşiğini geçiyor.
- Bağımlılık uzunluğu çarpık, ayrık bir sayım olduğu için eşik sıra korelasyonuyla uygulandı.
- Pearson $r$ = 0.683 yalnız raporlanıyor. Düşüklüğü şema farkından geliyor: UD içerik başlı, Clear işlev başlı.

---

## 7. Başlık: Tartışma

**PPL–PPP ayrışması.**
- Post-training PPL'yi `olmo2_7b`'de 1.5–1.7 kat, `olmo3_7b`'de 2.1–2.5 kat artırıyor (Wave 1). PPP kaybı ise Base PPP'nin en fazla ≈ %18'i (GECO).
- Yani korpus düzeyindeki ortalama tahmin başarısı, psikometrik uyumun zayıf bir vekili.
- Bu bulgu, Oh & Schuler'in (TACL 2023) ön eğitimde gözlediği ilişkinin tamamlayıcısı: orada daha düşük PPL daha iyi PPP getirmiyordu; burada daha yüksek PPL, PPP'yi orantılı biçimde düşürmüyor.
- Afin değişmezlik (§1.3) bu ayrışmanın istatistiksel mekanizmasını açıklıyor: PPP yalnız göreli surprisal profilindeki değişime duyarlı.

**Aşama ve yöntem türü.**
- Kaybın SFT'de değil DPO/RLVR'de ortaya çıkması, etkinin tercih/ödül optimizasyonuna özgü olduğunu düşündürüyor.
- Bu, iki literatür bulgusuyla uyumlu:
  - hizalamanın olasılık kütlesini daralttığı (*LLM Probability Concentration*, arXiv 2506.17871);
  - RLHF'nin çıktıların bilgi akışını tekdüzeleştirdiği (Chai, Zhang & Warstadt, CoNLL 2026).
- Binz vd. (2026) post-training'i yalnız amaca göre gruplayıp uç noktaları karşılaştırmıştı. Buradaki sonuç, aynı eğitim zinciri içinde aşamaları ayırmanın neden gerekli olduğunu gösteriyor: "post-training" etkisi, aşamalarından birine (SFT) hiç yansımıyor.

**Erken ve geç ölçütler.** Kayıp `first_pass`, `total` ve atlamada var, `go_past`'te yok. Bu ayrışma, beklenti temelli okuma kuramında surprisal'ın erken sözcüksel işleme etkisine bağlanabilir. Bu yorum henüz sınanmadı (**açık soru**).

**Mekanizma.** Sıcaklık ölçeklemenin kaybı ne ölçüde geri aldığı (H3), kaybın kalibrasyon kaynaklı mı yoksa yapısal mı olduğunu ayıracak (§4).

---

## 8. Başlık: Sınırlılıklar, Açık Sorular ve Wave 3

### 8.1 Sınırlılıklar
1. Birincil testte anlamlılık tek korpusta (GECO). Provo'da güç yetersiz, MECO-EN'de taban etkisi var.
2. Etki küçük: Base PPP'nin %7–18'i.
3. Yalnız iki model ailesi var, ikisi de 7B OLMo. Veri yalnız İngilizce.
4. Çoklu karşılaştırma düzeltmesi (BH-FDR / Holm) henüz uygulanmadı. `olmo2_7b` GECO kaybının ($p$ = .011–.027) düzeltme sonrası durumu belirsiz.

### 8.2 Bu sınırlılıklar için alınan kararlar (10 Aralık 2026)
Ayrıntı: [research-plan.md](../research-plan.md) §4.3. Uygulama: [uygulama planı](../superpowers/plans/2026-12-10-f1-wave2-implementation.md) Görev 11–19 (Wave 2 kapsamı genişletildi).
- **Önceden belirlenmiş replikasyon.** Hipotez iki aşamada kilitlenir, ikisi de replikasyon PPP'si hesaplanmadan önce:
  - **Kilit 1** (birincil hipotez): 10 Aralık 2026'da commit'lendi (`a7fce07`). Kilitlenmeden önce yöntem literatürüne karşı denetlendi (*small telescopes*, TOST/SESOI, az çalışmalı meta-analiz).
  - **Kilit 2** (H3'ten türeyen mekanizma maddesi): H3 sonucundan sonra.
  - Yeni aile: Tülu 3 8B (Llama-3.1 tabanı; BOS 128000). Kontrollü tasarım: post-training tarifi yaklaşık sabit; ön eğitim, mimari ve tokenizer değişiyor. Tarif bağımsızlığı iddia edilmez.
  - Yeni korpus: OneStop Eye Movements (CC BY 4.0). Ordinary Reading alt korpusu kullanılır: 180 L1 okur, 30 makale, 324 paragraf metni. `first_pass` temizliğinden sonra 396.343 gözlem kalır. CV ve küme birimi makaledir.
    - Makale anahtarı `b<batch>a<article_id>` olarak kurulur, çünkü `article_id` yalnız kendi grubu (batch) içinde tekildir; tek başına kullanılırsa 30 yerine 10 küme çıkar.
    - Okur-paragraf okumalarının %1,3'ü (123) metnin baskın kelime dizisinden farklı bölündüğü için dışlanır; sayı ve gerekçe `replication_manifest.json`'da kayıtlıdır.
  - Replikasyon çıkarımı (Görev 15, Modal, 10 Aralık 2026): 28 Parquet + 4 validasyon logiti, `outputs/replication/`. Tülu kelime PPL'si (yalnız tanı) aşama boyunca artar, OLMo'daki örüntüyle aynı yönde: GECO 7.5 → 9.4 → 14.7 → 15.6 (Base → SFT → DPO → RLVR).
  - Tülu'da Base'te olmayan 8 çıktı kimliğinin (`<pad>` 128256 + 7 dolgu satırı 128257–128263, `pad_to_multiple_of=8`) softmax kütlesi token başına ortalama 4.1–4.5 ×10⁻⁶ (eşik 10⁻⁵). Tekil konumlarda 3.6 ×10⁻⁴'e çıkar (surprisal etkisi ≤ 3.6 ×10⁻⁴ nat). Ölçüt ortalama üzerinden uygulanır; yeniden normalizasyon yapılmaz (karar 10 Aralık 2026; F, 11 Aralık 2026'da tam softmax'ta kalmayı onayladı, maskeli yeniden koşu yalnız hakem isterse duyarlılık analizi olur; bkz. special-token-mass-research.md).
  - Makale raporlama önerisi (tek cümle; [araştırma notu](special-token-mass-research.md) §7): "Tülu 3 SFT/DPO/RLVR checkpoint'leri çıktı katmanında Base'e göre sekiz ek id taşır (biri `<pad>`, yedisi 8'in katına dolgu); bu id'lerin softmax kütlesi token başına ortalama ≈4×10⁻⁶ (en fazla 3.6×10⁻⁴) olduğundan, yeniden normalizasyonun surprisal'ı en çok 3.6×10⁻⁴ nat değiştireceği ve bunun TOST sınırının ≈%1'inden az olduğu hesaplanmış, bu nedenle tam softmax kullanılmıştır."
- **Birincil doğrulayıcı test (Kilit 1).**
  - Kontrast: $C$ = ort(DPO, RLVR) − SFT. Yalnız görülmemiş hücrelerde sınanır.
  - Üç kol: (a) OLMo-2 × OneStop; (b) OLMo-3 × OneStop; (c) Tülu 3 × {Provo, GECO, MECO-EN, OneStop}. Kol (c) Paule–Mandel τ² ve Hartung–Knapp ($q^* = \max(1,q)$) meta-analiziyle birleştirilir; $k < 3$ olursa yalnız betimsel raporlanır.
  - Test iki yönlü, α = .05; kollar arası Holm uygulanır.
  - Her kol üç sonuçtan birini alır:
    - "replike etti": $C<0$ ve Holm-$p<.05$;
    - "replike etmedi": kaybın üst GA sınırı < $\theta_{33}$ (*small telescopes*) ya da anlamlı ters yön;
    - "belirsiz": ikisi de değil.
  - Eş koşullar:
    - ort(DPO, RLVR) − Base < 0;
    - SFT − Base nötr: TOST, mutlak sınır $\Delta = 0.13 \times 10^{-3}$ nats/gözlem.
  - Kısmi sonuçlar önceden tanımlı 2×2 karar matrisiyle yorumlanır.
  - Tasarım bir genelleme replikasyonudur. Veri sabittir, durdurma kuralı yoktur, tüm kollar raporlanır.
  - Bu nottaki keşif verisi doğrulayıcı teste katılmaz; aynı kontrast "keşif tahmini" olarak raporlanır ve $\theta_{33}$ bu tahminden hesaplanır. 24 hücre testi keşifsel olarak BH-FDR ile raporlanacak.
- **Sohbet şablonu itirazı.** Post-trained modeller düz metinle (`raw`) sorgulanıyor; "biçim kayması" itirazına verinin kendisi cevap veriyor: SFT de sohbet şablonuyla eğitildi ama PPP'si nötr; kayıp SFT → DPO/RLVR'de başlıyor.
- **Uygulama notu.** Birincil test Wave 2'nin kayıtlı gözlem log-olabilirliklerinden (`outputs/lme_cv/runs/*/obs_loglik.arrow`) hesaplanır; yeni LME fit'i gerekmez (Görev 12). Replikasyon çıktıları ayrı kökte (`outputs/replication/`) tutulur; bu nottaki sayılar değişmez.
- **Wave 2 genişletmesinde mevcut veriyle yapılan analizler** (Görev 18, `outputs/extras/`; makalede "sonradan eklenmiş, keşifsel" etiketiyle):
  - birleşik göz takibi meta-tahmini;
  - Base sinyali–kayıp figürü;
  - nesil kalibrasyonu (GECO'da OLMo-3 ile OLMo-2 Base PPP farkı 0.94; DPO/RLVR kaybı 0.45–0.55);
  - GA'lı ardışık aşama kontrastları;
  - Base–aşama kelime surprisal korelasyonu (Pearson $r$, Spearman $\rho$).
  - **İlk sonuçlar (10 Aralık 2026):**
    - Nesil kalibrasyonu: GECO'da Base farkı 0.935, OLMo-3 DPO/RLVR kaybı 0.446/0.549 ×10⁻³. Kayıp, iki model nesli arasındaki ilerlemenin yaklaşık yarısı (oran 0.48/0.59). Oran yalnız Base farkının ≥ 0.5 ×10⁻³ olduğu korpuslarda yorumlanır; göz takibinde yalnız GECO bu koşulu sağlar.
    - Birleşik göz takibi meta-tahmini (Provo, GECO, MECO-EN; $k=3$; Hartung–Knapp): hiçbir aşama kontrastı anlamlı değil. Örnek: OLMo-2 DPO −0.151 ×10⁻³ ($p$ = .28), OLMo-3 RLVR −0.152 ×10⁻³ ($p$ = .62). $k=3$ ile HK aralığı çok geniş; korpuslar havuzlanınca kayıp tek başına anlamlı değil. Bu, doğrulayıcı replikasyonun gerekçesini güçlendirir.
    - Base–aşama kelime surprisal korelasyonu GECO'da Pearson $r$ = 0.89–0.95.
- **Makale çerçevesi.** Ana iddia göz takibine sınırlı tutulacak.
  - Başlık adayı: *Preference and Reward Optimization, Not Instruction Tuning, Weakens Surprisal's Fit to Eye Movements*. H3 sonucuna göre kesinleşecek; eski "Less Humanlike Readers" iddiası fazla genel.

### 8.3 Açık sorular
1. Provo/`olmo3_7b`'deki ters yön gerçek bir aile × korpus etkileşimi mi? Sınamak için fold kaldıraç analizi ve farkların farkı ($\Delta^{\text{olmo3}} - \Delta^{\text{olmo2}}$) için bootstrap GA gerekiyor.
2. `go_past` ayrışmasının psikodilbilimsel anlamı ne?
3. SPR null'ı modaliteye mi, metin türüne mi bağlı?
4. Kaybın büyüklüğü ile Wave 1 aşırı güven açığı arasında bir ilişki var mı? Ön ipucu: Provo'da `olmo3_7b` SFT (+1.61 bit) ile `olmo2_7b` DPO (+1.71 bit) benzer açıkta zıt PPP farkı veriyor (+0.46'ya karşı −0.52).
5. Natural Stories `random_slopes` kararsızlığının kök nedeni ne?
6. Sonraki makale adayı: bu kaybı düzelten bir müdahale. Yönünü H3 belirleyecek. Kayıp kalibrasyondan geliyorsa sıcaklık ya da dağılım yumuşatma; yapısalsa KL veya distilasyon tabanlı düzeltme (bkz. [research-plan.md](../research-plan.md) §8.3).

---

*Projenin sıfırdan bugüne durumu için [project-status.md](project-status.md), Wave 3 (WP5.1–WP5.3) ve replikasyon takvimi için [research-plan.md](../research-plan.md) §4, görev ayrıntısı için [uygulama planı](../superpowers/plans/2026-12-10-f1-wave2-implementation.md) dokümanına bakın.*
