# Wave 2'den Çıkarılanlar — Bilimsel Bulgular ve Çıkarım Notları

> **Bu doküman nedir?** Wave 2 (Faz 3–4: WP3.1–WP4.4) için kalıcı bilimsel analiz notu. İçerdikleri:
> - LME/CV ile ölçülen psikometrik tahmin gücü (*psychometric predictive power*, PPP; $\Delta\text{LogLik}$);
> - 248 hücrelik duyarlılık matrisi;
> - sıcaklık ölçekleme ($T^*$ / $T_{\text{eq}}$) mekanizma testleri;
> - dilbilimsel anotasyon denetimi.
>
> Bulgular, makale yazımına doğrudan aktarılabilecek akademik bir düzende sunuluyor. Tüm sayılar `outputs/lme_cv/`, `outputs/temperature/` ve `outputs/diagnostics/` altındaki çıktı dosyalarından alınmıştır. Belirsiz yorumlar **açık soru** olarak işaretlidir. *(Wave 1 bulguları → [wave1-findings.md](wave1-findings.md); projenin sıfırdan bugüne durumu → [project-status.md](project-status.md); tasarım sözleşmesi → [2026-12-10-f1-wave2-design.md](../archive/2026-12-10-f1-wave2-design.md).)*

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
Aşağıdakiler birincil tablodan türetilmiş nokta tahminleri; Base'e farkların aritmetik farkı olarak hesaplandı. Bu kontrastların kümeli bootstrap GA'ları ve işaret-çevirme $p$ değerleri `outputs/contrasts/sequential_contrasts.csv`'de hesaplanmıştır (32 satır: 4 kontrast × 2 aile × 4 korpus; keşifsel).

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
  - Wave 1'de OLMo-3'ün SFT adımı, doğal metin surprisal'ını OLMo-2'nin SFT adımının 2–3 katı artırmıştı. Buna rağmen OLMo-3 SFT'de PPP açısından saptanabilir kayıp yok.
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

**Sonuç (12 Ara 2026, kesin).** Kuyruk taraması ($T$ = 2.6–4.0; 25 sınır hücresi; 25/25 bitti) birleşik ızgarada (0.50–4.0) nested $T^*$'ye işlendi; birleştirme 12 Ara'da yapıldı. Birincil H3 ölçütü (11 Ara kararı, F) $\Delta_{\text{matched}} = \text{PPP}(\text{Aşama},T^*_{\text{Aşama}}) - \text{PPP}(\text{Base},T^*_{\text{Base}})$ ve $\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$. Test: eşleştirilmiş küme bootstrap %95 GA (B=2000), işaret çevirme permütasyon $p$ (B=5000, tohum 42; satırlar `row_uid` ile eşleşir). Kaynak: `outputs/temperature/matched_delta_results.csv` (24 satır), $T^*$ ve sınır bayrakları `nested_tstar_results.csv` (32 satır). Birimler ×10⁻³ nat/gözlem; $\Delta_{\text{matched}} < 0$ aşamanın eşleştirilmiş $T^*$'de de Base'in altında kaldığı anlamına gelir. Kalın: GA sıfırı dışlıyor ve $T^*$ ızgara içinde. Natural Stories (SPR) göz takibinden ayrı raporlanır.

| Aile | Korpus | Aşama | $T^*_{\text{Aşama}}$ | $T^*_{\text{Base}}$ | $\Delta_{\text{matched}}$ | %95 GA | $p$ | $\text{Recovery}_{\text{matched}}$ | Not |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| `olmo2_7b` | Provo | SFT | 3.2 | 2.9 | −0,211 | −0,523…0,088 | 0,203 | 0,230 |  |
| `olmo2_7b` | Provo | DPO | 3.45 | 2.9 | −0,140 | −0,513…0,250 | 0,468 | 0,728 |  |
| `olmo2_7b` | Provo | RLVR | 3.45 | 2.9 | −0,134 | −0,496…0,250 | 0,482 | 0,754 |  |
| `olmo2_7b` | GECO | SFT | 2.4 | 2.3 | **0,185** | 0,031…0,345 | 0,025 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo2_7b` | GECO | DPO | 2.5 | 2.3 | −0,005 | −0,184…0,165 | 0,958 | 0,970 |  |
| `olmo2_7b` | GECO | RLVR | 2.5 | 2.3 | −0,016 | −0,200…0,160 | 0,865 | 0,921 |  |
| `olmo2_7b` | MECO-EN | SFT | 4.0 | 4.0 | 0,125 | −0,147…0,462 | 0,507 | (11,46) | $L_1 \approx 0$; Recovery tanımsız/kararsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo2_7b` | MECO-EN | DPO | 4.0 | 4.0 | 0,179 | −0,199…0,583 | 0,405 | — | $L_1 \leq 0$; Recovery tanımsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo2_7b` | MECO-EN | RLVR | 4.0 | 4.0 | 0,173 | −0,224…0,590 | 0,443 | — | $L_1 \leq 0$; Recovery tanımsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo2_7b` | Natural Stories (SPR) | SFT | 3.95 | 4.0 | 0,212 | −0,004…0,461 | 0,134 | — | $L_1 \leq 0$; Recovery tanımsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo2_7b` | Natural Stories (SPR) | DPO | 4.0 | 4.0 | 0,348 | 0,012…0,744 | 0,113 | — | $L_1 \leq 0$; Recovery tanımsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo2_7b` | Natural Stories (SPR) | RLVR | 4.0 | 4.0 | 0,372 | 0,018…0,802 | 0,114 | — | $L_1 \leq 0$; Recovery tanımsız; alt sınır (ızgara üst ucu 4.0) |
| `olmo3_7b` | Provo | SFT | 2.4 | 2.6 | 0,739 | −0,294…2,036 | 0,259 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | Provo | DPO | 2.5 | 2.6 | 0,495 | −0,669…2,009 | 0,650 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | Provo | RLVR | 2.6 | 2.6 | 0,435 | −0,670…1,857 | 0,666 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | GECO | SFT | 1.9 | 2.0 | **−0,247** | −0,451…−0,025 | 0,024 | (−2,09) | $L_1 \approx 0$; Recovery tanımsız/kararsız |
| `olmo3_7b` | GECO | DPO | 2.0 | 2.0 | **−0,601** | −0,837…−0,358 | 0,0002 | −0,347 | Bonferroni eşiğini geçiyor |
| `olmo3_7b` | GECO | RLVR | 2.1 | 2.0 | **−0,596** | −0,829…−0,352 | 0,0002 | −0,085 | Bonferroni eşiğini geçiyor |
| `olmo3_7b` | MECO-EN | SFT | 3.5 | 3.65 | 0,237 | −0,184…0,658 | 0,328 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | MECO-EN | DPO | 3.7 | 3.65 | 0,174 | −0,312…0,749 | 0,570 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | MECO-EN | RLVR | 3.85 | 3.65 | 0,269 | −0,281…0,897 | 0,422 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | Natural Stories (SPR) | SFT | 2.85 | 2.9 | 0,206 | −0,167…0,530 | 0,317 | — | $L_1 \leq 0$; Recovery tanımsız |
| `olmo3_7b` | Natural Stories (SPR) | DPO | 3.0 | 2.9 | 0,091 | −0,301…0,434 | 0,658 | (9,04) | $L_1 \approx 0$; Recovery tanımsız/kararsız |
| `olmo3_7b` | Natural Stories (SPR) | RLVR | 3.2 | 2.9 | 0,051 | −0,321…0,378 | 0,802 | (1,59) | $L_1 \approx 0$; Recovery tanımsız/kararsız |

**Yorum.**
- **OLMo-3 GECO: sıcaklıkla giderilemeyen artık.** DPO −0,601 ve RLVR −0,596 ($p$ = 0,0002; GA sıfırı dışlıyor); SFT −0,247 [−0,451; −0,025] ($p$ = 0,024; Bonferroni geçmez; kaynak `outputs/temperature/matched_delta_results.csv`). **SFT nüansı (F, 12 Ara):** "SFT'de saptanabilir kayıp yok" ifadesi yalnız birincil $T=1$ testi için geçerli; eşleştirilmiş $T$'de OLMo-3 GECO'da küçük bir SFT kaybı görülüyor, keşifsel nüans olarak notlanır (SFT nötrlüğü iddia edilmez). $T^*$ bu hücrelerde ızgara içinde (1,9–2,1), kuyruk taraması sonucu etkilemez. Her aşama kendi $T^*$'sinde, Base de kendi $T^*$'sinde değerlendirilince fark kapanmıyor: global sıcaklık ölçeklemesi OLMo-3 GECO kaybını geri almıyor. Birincil hipotez yapısal yeniden sıralama; bağlama bağlı (heterojen) kalibrasyon açık alternatif olarak duruyor. Betimleyici sıra tanısı (`c791494`; project-status §5.8) tutarlı, ama nedensel değil. DPO/RLVR'de $L_1$ yeterince büyük (0,45–0,55), $\text{Recovery}_{\text{matched}}$ −0,347 ve −0,085: eşleştirilmiş $T^*$'de fark kapanmıyor, Base'in kendi $T^*$ kazancı nedeniyle ham kayıptan büyük (Recovery < 0). SFT'nin Recovery değeri ($-2{,}09$) $L_1 \approx 0$ (0,08) olduğundan tanımsız/kararsız; yorumlanmaz.
- **OLMo-2 GECO: kayıp eşleştirilmiş $T^*$'de kapanıyor.** DPO −0,005 ($p$ = 0,958) ve RLVR −0,016 ($p$ = 0,865) ≈ 0; $\text{Recovery}_{\text{matched}}$ 0,970 ve 0,921. $T^*$ ızgara içinde (2,5; Base 2,3). Bu hücrelerde kayıp, global sıcaklık ölçeklemesiyle geri alınıyor (kalibrasyon kaynaklı okuma). SFT +0,185 ($p$ = 0,025): eşleştirilmiş $T^*$'de SFT, Base'in üstünde; $L_1 < 0$ olduğundan Recovery tanımsız. Aynı korpusta iki aile zıt sonuç veriyor: H3 aileye bağlı.
- **OLMo-2 Provo.** $\Delta_{\text{matched}}$ −0,134…−0,211, GA sıfırı içeriyor ($p$ = 0,20–0,48): hüküm yok. Recovery 0,230 / 0,728 / 0,754 (SFT / DPO / RLVR) betimleyici; Provo'da ham kayıp da anlamlı değildi (§2.1), güç düşük. Matris tanısı üç hücreyi "yapısal kayma" sınıflıyor; bu mekanik bir etiket, hüküm değil.
- **MECO-EN ve Natural Stories (OLMo-2): $T^*$ ızgara üst ucunda (4.0), hüküm yok.** Altı aşama hücresinin hepsi `alt sınır` (Base hücreleri de 4.0'da; nested tablodaki 32 hücrenin 8'i hâlâ `boundary_hit=high`, hepsi bu iki korpus × OLMo-2). Kazanç gerçek değerin alt sınırı; bu hücrelerde $\Delta_{\text{matched}}$ ve Recovery kesin değil, "alt sınır (ızgara üst ucu 4.0)" olarak raporlanır. MECO-EN SFT Recovery değeri (11,46) $L_1 \approx 0$ (0,012): tanımsız/kararsız.
- **OLMo-3 Provo, MECO-EN, Natural Stories.** Hiçbirinde $\Delta_{\text{matched}}$ anlamlı değil ($p$ ≥ 0,26) ve $T^*$ ızgara içinde; ham PPP kaybı da yok ($L_1 \leq 0$ ya da ≈ 0), dolayısıyla sıcaklığın geri alacağı kayıp yok. Natural Stories DPO/RLVR Recovery değerleri (9,04; 1,59) $L_1 \approx 0$ olduğundan tanımsız/kararsız.
- **Matris tanıları** (`h3_matrix_report.md` §3; mekanik sınıflama): 5 hücre "H1+H3 tam geri kazanım", 0 "kısmi", 6 "yapısal kayma", 21 "bozulma yok" (8'i Base satırı). "Tam geri kazanım" etiketlerinden yalnız ikisi (OLMo-2 GECO DPO/RLVR) anlamlı bir okumaya karşılık geliyor; diğer üçü (OLMo-2 MECO-EN SFT; OLMo-3 Natural Stories DPO/RLVR) küçük $L_1$'in patlattığı Recovery değerleri. "Yapısal kayma" altı hücre: OLMo-3 GECO ×3 (anlamlı) ve OLMo-2 Provo ×3 (anlamlı değil). Birincil hüküm Recovery değil, $\Delta_{\text{matched}}$ testidir.
- **Çoklu karşılaştırma (betimleyici not).** 24 test için Bonferroni eşiği 0,05/24 ≈ 0,0021; yalnız OLMo-3 GECO DPO ve RLVR ($p$ = 0,0002) geçiyor. OLMo-3 GECO SFT ve OLMo-2 GECO SFT ($p$ ≈ 0,025) geçmiyor. Bu bir düzeltme kararı değil; BH-FDR / Holm raporlaması Wave pre-3 P1'de (§8.1 madde 4).
- **Karar (F, 12 Ara 2026).** Kuyruk 5.0'a uzatılmayacak: 4.0'da kalan sekiz hücre "alt sınır (ızgara üst ucu 4.0)" olarak raporlanır. Bu hücrelerde H1 kaybı yok, H3/Kilit 2 hükmü değişmez; katkı yalnız betimleyici olurdu. Hakem isterse sonra yapılabilir. Taban etkili MECO-EN'de sınır sonsuza uzatılmaz.
- **Kilit 2 (mekanizma öngörüsü):** F onayladı ve kilitlendi (12 Ara 2026, `b4e3dab`; metin [research-plan.md](../research-plan.md) §4); bu nota yazılmadı.

> **Yorum (H3).** H3 **aileye bağlı, kısmen doğrulandı**. OLMo-2 GECO'da kayıp eşleştirilmiş sıcaklık ölçeklemesiyle kapanıyor (kalibrasyon okuması); OLMo-3 GECO'da DPO/RLVR kaybı sıcaklıkla giderilemiyor (yapısal artık; birincil hipotez yeniden sıralama, alternatif bağlama bağlı kalibrasyon). Diğer korpuslarda ham kayıp zaten anlamlı değil ya da $T^*$ ızgara sınırında; hüküm yok.

### 4.1 Validasyon logitleri üzerinde sürekli kalibrasyon (kesin)
Kaynak: `outputs/temperature/val_logits_calibration.csv` (1636 konumluk validasyon alt kümesi).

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

**Mekanizma.** Sıcaklık ölçekleme kaybı aileye göre farklı geri alıyor (H3, §4): `olmo2_7b` GECO'da eşleştirilmiş $T^*$'de kayıp kapanıyor (kalibrasyon okuması); `olmo3_7b` GECO'da DPO/RLVR kaybı sıcaklıkla giderilemiyor ($\Delta_{\text{matched}}$ −0,601 / −0,596 ×10⁻³, $p$ = 0,0002; yapısal artık). Diğer korpuslarda hüküm yok. Replikasyonda Kilit 2 ön koşulu sağlanmadığından (Tülu meta kaybının GA alt sınırı ≤ 0) H3-R tanımsız; mekanizma bulgusu tek korpusa (GECO) dayanıyor ve keşifsel kalıyor (§8.4, §9.3). Tülu sıcaklık sonuçları betimleyici: GECO'da fark kalmıyor, OneStop'ta kalıyor (§9.4).

**Replikasyon.** Ön kayıtlı genelleme replikasyonunda iki OneStop kolu (OLMo-2, Olmo-3) kaybı replike etti; Tülu 3 kolu aynı yönde ama belirsiz (§9). Etki yeni bir göz takibi korpusuna genelleniyor; farklı ön eğitime genellenmesi açık. SFT'de saptanabilir kayıp yok, ancak SFT nötrlüğü TOST'ta gösterilemedi.

---

## 8. Başlık: Sınırlılıklar, Açık Sorular ve Faz Yapısı

### 8.1 Sınırlılıklar
1. Birincil testte anlamlılık tek korpusta (GECO). Provo'da güç yetersiz, MECO-EN'de taban etkisi var. Replikasyonda (§9) etki OneStop'ta iki OLMo kolunda da görüldü.
2. Etki küçük: Base PPP'nin %7–18'i.
3. Yalnız iki model ailesi var, ikisi de 7B OLMo. Veri yalnız İngilizce. Dundee'ye erişim olmadığı için açık korpuslar kullanıldı; OneStop'taki önceden kilitli replikasyon bunu telafi eder (makalede tek cümle sınırlılık notu; F kararı: Dundee için beklenmez, adaptör hazır, erişim gelirse v1.x/TACL'de ek sağlamlık). Replikasyonda Tülu 3 (Llama-3.1) kolu belirsiz kaldı (§9); ön eğitim genellemesi açık.
4. Çoklu karşılaştırma düzeltmesi (BH-FDR / Holm) henüz uygulanmadı; Wave pre-3 P1'de (24 hücre Base kontrastı, keşifsel BH-FDR + Holm) yapılacak. `olmo2_7b` GECO kaybının ($p$ = .011–.027) düzeltme sonrası durumu belirsiz. Aile tanımı (F, 12 Ara): keşif 24 hücre ve Tülu 12 hücre **ayrı aile** olarak düzeltilir (36'lık tek havuz yok).

### 8.2 Bu sınırlılıklar için alınan kararlar (10 Aralık 2026)
Ayrıntı: [research-plan.md](../research-plan.md) §4. Uygulama: [uygulama planı](../archive/2026-12-10-f1-wave2-implementation.md) Görev 11–19 (Wave 2 kapsamı genişletildi).
- **Önceden belirlenmiş replikasyon.** Hipotez iki aşamada kilitlenir, ikisi de replikasyon PPP'si hesaplanmadan önce:
  - **Kilit 1** (birincil hipotez): 10 Aralık 2026'da commit'lendi (`a7fce07`). Kilitlenmeden önce yöntem literatürüne karşı denetlendi (*small telescopes*, TOST/SESOI, az çalışmalı meta-analiz).
  - **Kilit 2** (H3'ten türeyen mekanizma maddesi): H3 kesinleşti (§4); Kilit 2 F onayıyla kilitlendi (12 Ara 2026, `b4e3dab`).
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
  - Bu nottaki keşif verisi doğrulayıcı teste katılmaz; aynı kontrast "keşif tahmini" olarak raporlanır ve $\theta_{33}$ bu tahminden hesaplanır. 24 hücre testi keşifsel olarak BH-FDR ile raporlanacak (Wave pre-3 P1).
- **Sohbet şablonu itirazı.** Post-trained modeller düz metinle (`raw`) sorgulanıyor; "biçim kayması" itirazına verinin kendisi cevap veriyor: SFT de sohbet şablonuyla eğitildi ama PPP'sinde (birincil $T=1$ testinde) saptanabilir kayıp yok; kayıp SFT → DPO/RLVR'de başlıyor.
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
  - **Başlık — KARAR (F, 12 Ara 2026):** *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*. Eski adaylar bırakıldı: "…Not Instruction Tuning…" (SFT nötrlüğü TOST'ta gösterilemedi; OLMo-3 GECO SFT $\Delta_{\text{matched}}$ −0,247, $p$ = 0,024) ve "Less Humanlike Readers" (fazla genel). SFT karşılaştırması metinde "saptanabilir kayıp yok" (yalnız birincil $T=1$ testi; §8.4).
  - **Tülu kolu sunumu (karar, F, 12 Ara):** ana metinde kilitli HK hükmü ("belirsiz") + 4 korpus forest plot + aynı cümlede FE ("Kilit 1'de önceden belirtilmiş duyarlılık, hükmü değiştirmez").
  - **Tülu H3 ve Wave pre-3 kararları (F, 12 Ara):** Tülu MECO-EN sınır hücreleri kuyruksuz "alt sınır (ızgara üst ucu 4.0)" kalır (OLMo kararıyla tutarlı); Tülu 12 hücre ayrı çoklu-karşılaştırma ailesi; SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek (P1/P3); OLMo-2/3 × OneStop sıcaklık koşusu Wave pre-3'te yapılır (P10); Tülu sunumu ana metinde 1–2 cümle + ekte 12 hücreli tablo.
  - **Faz yapısı (F, 12 Ara):** Wave 2 kapanışı → Wave pre-3 (yazım öncesi her şey %100; ek analizler, tanılar, figürler, LaTeX iskeleti) → Wave 3 (yazım, v1.0 complete) → v1.x ([research-plan.md](../research-plan.md) §2).

### 8.3 Açık sorular
1. Provo/`olmo3_7b`'deki ters yön gerçek bir aile × korpus etkileşimi mi? Sınamak için fold kaldıraç analizi ve farkların farkı ($\Delta^{\text{olmo3}} - \Delta^{\text{olmo2}}$) için bootstrap GA gerekiyor.
2. `go_past` ayrışmasının psikodilbilimsel anlamı ne?
3. SPR null'ı modaliteye mi, metin türüne mi bağlı?
4. Kaybın büyüklüğü ile Wave 1 aşırı güven açığı arasında bir ilişki var mı? Ön ipucu: Provo'da `olmo3_7b` SFT (+1.61 bit) ile `olmo2_7b` DPO (+1.71 bit) benzer açıkta zıt PPP farkı veriyor (+0.46'ya karşı −0.52).
5. Natural Stories `random_slopes` kararsızlığının kök nedeni ne?
6. Sonraki makale adayı: bu kaybı düzelten bir müdahale. H3 yönü aileye bağlı gösterdi (§4): OLMo-2 GECO kalibrasyon, OLMo-3 GECO yapısal artık. Kayıp kalibrasyondan geliyorsa sıcaklık ya da dağılım yumuşatma; yapısalsa KL veya distilasyon tabanlı düzeltme (bkz. [research-plan.md](../research-plan.md) §2.4; ayrıntı: [arşivlenmiş sürüm](../archive/2026-12-12-research-plan-pre-restructure.md) §8.3).

### 8.4 Makale yazımında ele alınacak hakem riskleri (F kararı, 12 Ara 2026)
Bu altı risk makalede açıkça ele alınacak (karar F'nin; beşi 12 Ara'da, altıncısı Tülu H3 sonrası eklendi). Sayılar §9'dan.
1. **"Not Instruction Tuning" iddiası fazla güçlü.** SFT nötrlüğü TOST'ta hiçbir yerde gösterilemedi (hep belirsiz, güç yetersiz); söylenebilecek: "SFT'de saptanabilir kayıp yok". Öneri: başlık *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*; SFT karşılaştırması metinde. **Başlık kararı alındı (F, 12 Ara).**
2. **Etki küçük.** Replikasyonda $C$ = −0,137 … −0,331 ×10⁻³ nat/gözlem (OneStop: göreli kayıp %5,4 ve %8,8); keşifte GECO'da Base'e göre −0,16 … −0,55. Göreli yüzde (% Base PPP) ve ön kayıtla birlikte savunulur.
3. **Ön eğitim genellemesi açık.** Tülu 3 (Llama-3.1) kolu belirsiz olduğundan iddia "OLMo ailelerinde ve yeni bir korpusta" diye sınırlanır.
4. **Göz takibiyle sınırlı.** SPR'de (Natural Stories) etki yok; sınırlılık olarak değil, modalite bulgusu olarak sunulur.
5. **Mekanizma (H3) tek korpusa (GECO) dayanıyor.** Kısa paragraf, "keşifsel" etiketiyle; Tülu 3'te H3-R tanımsız (§9.3); Tülu sıcaklık sonuçları betimleyici ve GECO'da kapanma, OneStop'ta kapanmama (§9.4).
6. **Referans seçimi.** H3 "kalibrasyon" hükmü Base referansından verilir, H1 birincil kontrastı SFT referanslıdır; SFT referansıyla fark $T^*$'de de sürer (Tülu GECO DPO − SFT ≈ −0,479, türetilmiş; §9.4). Yanıt: SFT-referanslı eşleştirilmiş $\Delta$ (aşama − SFT, aynı küme-bootstrap / işaret çevirme) keşifsel ek olarak Wave pre-3'te P1/P3'e eklenir, makalede ekte, "keşifsel" etiketli ([research-plan.md](../research-plan.md) §2.2).

---

## 9. Başlık: Önceden Belirlenmiş Replikasyon (Görev 17)

Kilit metinleri [research-plan.md](../research-plan.md) §4'te (Kilit 1 `a7fce07`, $\theta_{33}$ ek satırı `eeedf9e`, Kilit 2 `b4e3dab`); bu bölüm yalnız sonuçları raporlar, kilitleri değiştirmez. Kaynak: `outputs/replication/lme_cv/summary_primary.csv` (Tülu 3 8B × Provo, GECO, MECO-EN, Natural Stories, OneStop; 20 hücre), `outputs/replication/lme_cv/olmo_onestop/summary_primary.csv` (OLMo-2/3 × OneStop; 8 hücre), `outputs/replication/contrasts/confirmatory_test.csv`, `outputs/contrasts/discovery_theta33.json` ($\theta_{33} = 1{,}03\times10^{-4}$).

**Yöntem notu.** 28 hücrenin tümünde `n_failed_folds = 0` ve `n_singular_folds = 0`; doğrulayıcı testin üç kolunda `n_dropped_rows = 0`. `run_lme_cv.py` özet CSV'yi koşu başına baştan yazdığı için iki koşu ayrı `--out-dir`'e yazıldı (`lme_cv/` ve `lme_cv/olmo_onestop/`); Julia `runs` dizini ortaktır (`lme_cv/runs`). Birimler: ×10⁻³ nat/gözlem; $C = \overline{\text{PPP}}(\text{DPO},\text{RLVR}) - \text{PPP}(\text{SFT})$, $C<0$ kayıp.

### 9.1 Birincil doğrulayıcı test

| Kol | $C$ | %95 GA | $p_{\text{Holm}}$ | Göreli kayıp (% Base PPP) | Sonuç |
|---|---:|---|---:|---:|---|
| (a) OLMo-2 × OneStop | −0,228 | [−0,331; −0,123] | 0,0008 | %8,8 | **replike etti** |
| (b) Olmo-3 × OneStop | −0,137 | [−0,199; −0,075] | 0,0006 | %5,4 | **replike etti** |
| (c) Tülu 3 × {Provo, GECO, MECO-EN, OneStop} meta | −0,331 | [−0,717; +0,055] | 0,072 | yorumlanmaz | **belirsiz** |

- **Kol (c).** Rastgele etkili meta ($k = 4$; Paule–Mandel $\hat\tau^2 = 4{,}9\times10^{-8}$ nat²; Hartung–Knapp, $df = 3$). Sabit etki duyarlılık: −0,319 [−0,391; −0,247]. *Small telescopes* "replike etmedi" ölçütü de sağlanmadı: kayıp GA'sının üst sınırı $\theta_{33} = 0{,}103$'ün altında değil. $\text{MDE}_{80} = 0{,}34$ (kol a: 0,149; kol b: 0,088). Belirsizlik, düşük güçten (az korpus, geniş HK aralığı) geliyor; "etki yok" okunamaz.
- **Tülu 3 korpus başına (betimleyici; özet CSV'deki PPP'lerden hesaplanan $C$).** Provo −0,272, GECO −0,668, MECO-EN −0,099, OneStop −0,241; dört korpusta da yön negatif. MECO-EN'de Tülu Base PPP ≈ 0 (−0,007) olduğundan göreli kayıp (CSV'de −280 %) yorumlanmaz.
- **Natural Stories (SPR), Tülu 3, keşifsel** (doğrulayıcı teste girmez): PPP Base 0,985 / SFT 0,889 / DPO 0,898 / RLVR 0,889; $C \approx +0{,}004$ (kayıp yok). Keşifteki SPR null'ıyla tutarlı.

### 9.2 Eş koşullar ve 2×2 karar

- **H-R2 (ort(DPO, RLVR) − Base).** Tülu 3: −0,303 [−0,498; −0,108] (Base'e göre de kayıp). OLMo-2 × OneStop −0,162 [−0,405; +0,108]; Olmo-3 × OneStop +0,068 [−0,243; +0,469]. Bu iki kolda SFT'ye göre kayıp var, Base'e göre belirsiz (Kilit 1 H-R2 kuralı).
- **H-R3 (SFT − Base, TOST).** Her kolda ve Tülu 3'ün dört korpusunda "belirsiz" (güç yetersiz). SFT − Base: Tülu 3 −0,025; OLMo-2 +0,067; Olmo-3 +0,205. "SFT nötr" denemez; "SFT'de saptanabilir kayıp yok" denir.
- **2×2 karar.** OneStop kolları Var, Tülu 3 kolu Belirsiz (belirsiz "Yok" sayılmaz, ayrıca raporlanır). Önceden tanımlı yorum: etki yeni bir göz takibi korpusuna genelleniyor; farklı ön eğitime (Llama-3.1) genellenmesi belirsiz ($k = 4$, HKSJ, düşük güç).

### 9.3 Kilit 2 (H3-R): tanımsız

Ön koşul sağlanmadı: Tülu meta kaybı $\bar L = -C$ için %95 GA alt sınırı $-0{,}055 \le 0$. Kilit kuralı gereği H3-R test edilmez ve yorumlanmaz. Tülu 3 sıcaklık koşusu (Görev 17 Adım 3) tamamlandı; sonuçları yalnız betimleyici raporlanır (§9.4).

### 9.4 Tülu 3 sıcaklık koşusu (Görev 17 Adım 3; betimleyici, H3-R tanımsız)

Kilit 2 ön koşulu sağlanmadığından (§9.3) aşağıdaki sonuçlar **betimleyicidir**: önceden belirtilmiş bir test değildir ve H3-R hakkında hüküm vermez. Kaynak: `outputs/replication/temperature/matched_delta_results.csv` (12 hücre), `nested_tstar_results.csv` (16 hücre, Base dahil), `teq_equal_ppl_results.csv`, `h3_matrix_report.md`. Ölçüt ve test OLMo ile aynı (§4: $\Delta_{\text{matched}} = \text{PPP}(S,T^*_S) - \text{PPP}(\text{Base},T^*_{\text{Base}})$; iç-CV $T^*$; eşleştirilmiş küme bootstrap $B=2000$, işaret çevirmeli $p$ $B=5000$, tohum 42). Birim ×10⁻³ nat/gözlem. Korpuslar: Provo, GECO, MECO-EN, OneStop (Natural Stories Tülu sıcaklık koşusuna girmedi). Kuyruk taraması Modal'da (OLMo ile aynı protokol, $T$ = 2.6–4.0, ızgara tavanı 4.0): 14 hücre, ~0,5 $.

| Korpus | Aşama | $T^*_{\text{Aşama}}$ / $T^*_{\text{Base}}$ | $\Delta_{\text{matched}}$ | %95 GA | $p$ | $\text{Recovery}_{\text{matched}}$ | Not |
|---|---|---|---:|---|---:|---:|---|
| Provo | SFT | 3,1 / 2,9 | −0,256 | −0,676…0,064 | 0,206 | (−30,9) | $L_1 \approx 0$; kararsız |
| Provo | DPO | 3,5 / 2,9 | −0,190 | −0,452…0,088 | 0,170 | 0,238 | |
| Provo | RLVR | 3,55 / 2,9 | −0,252 | −0,506…0,021 | 0,055 | 0,185 | |
| GECO | SFT | 2,4 / 2,3 | **+0,525** | 0,120…1,065 | 0,0154 | — | $L_1 \leq 0$; Recovery tanımsız |
| GECO | DPO | 2,7 / 2,3 | +0,046 | −0,354…0,549 | 0,845 | 1,104 | |
| GECO | RLVR | 2,7 / 2,3 | +0,049 | −0,364…0,564 | 0,842 | 1,098 | |
| MECO-EN | SFT | 4,0 / 4,0 | +0,146 | −0,051…0,351 | 0,193 | (7,97) | alt sınır (ızgara üst ucu 4.0); $L_1 \approx 0$; kararsız |
| MECO-EN | DPO | 4,0 / 4,0 | −0,077 | −0,575…0,400 | 0,770 | 0,348 | alt sınır (ızgara üst ucu 4.0) |
| MECO-EN | RLVR | 4,0 / 4,0 | −0,103 | −0,636…0,405 | 0,708 | 0,143 | alt sınır (ızgara üst ucu 4.0) |
| OneStop | SFT | 3,2 / 3,0 | **−0,265** | −0,362…−0,166 | 0,0002 | −2,420 | $L_1$ küçük (0,078); Recovery yorumlanmaz |
| OneStop | DPO | 3,6 / 3,0 | **−0,263** | −0,433…−0,072 | 0,0054 | 0,171 | |
| OneStop | RLVR | 3,7 / 3,0 | **−0,276** | −0,432…−0,115 | 0,0020 | 0,195 | |

- **$T^*$ aralıkları** (Base dahil, nested tablo): Provo 2,9–3,55; GECO 2,3–2,7; OneStop 3,0–3,7; MECO-EN dört hücrenin hepsi 4,0 (alt sınır).
- **GECO.** Aşama başına sıcaklık eşlenince DPO ve RLVR Base'e göre fark göstermiyor ($\Delta_{\text{matched}}$ +0,046 / +0,049, $p$ ≈ 0,84; $\text{Recovery}_{\text{matched}}$ 1,10). SFT, eşleştirilmiş $T^*$'de Base'in üstünde (+0,525, $p$ = 0,0154; Bonferroni geçmez).
- **OneStop.** Fark kalıyor: üç aşamanın üçü de Base'in altında ($-0{,}27$ civarı; $p$ 0,0002 / 0,0054 / 0,0020). Üç aşamanın $T^*$'deki PPP'si birleşiyor (SFT 3,979, DPO 3,980, RLVR 3,967; Base 4,243 ×10⁻³): **eşleştirilmiş $T^*$'de fark DPO/RLVR'ye özgü değil, post-training'in tamamı ile Base arasındaki fark.** SFT'nin Recovery değeri −2,42: SFT'nin kaybı, Base'in sıcaklıktan SFT'den daha çok kazanmasından geliyor ($T{=}1$'de SFT − Base ≈ −0,08; $T^*$'de ≈ −0,26). Üç OneStop hücresi aynı Base'i ve aynı 30 kümeyi paylaşır: bağımsız üç kanıt sayılmaz.
- **Provo ve MECO-EN.** Hiçbir hücrede anlamlı fark yok (en küçük $p$ = 0,055, Provo RLVR). MECO-EN'de $T^*$ dört hücrede ızgara üst ucunda; hüküm yok, kuyruk 5.0'a uzatılmaz.
- **Recovery$_{\text{matched}}$ kararsızlığı.** Provo SFT (−30,9) ve MECO-EN SFT (7,97) $L_1 \approx 0$ olduğundan anlamsız (T=1'de kayıp yok); yorumlanmaz.
- **$T_{\text{eq}}$ kolları.** OneStop SFT'de zıt işaretli (düşük kol −0,114, yüksek kol +0,350 ×10⁻³; `teq_equal_ppl_results.csv`, M1): hüküm için kullanılmaz.

**Çoklu karşılaştırma.** Tülu'nun 12 hücresi OLMo'nun 24 hücresinden **ayrı bir aile** olarak raporlanır (F, 12 Ara; P1'de ayrı düzeltme). OLMo'daki Bonferroni eşiği (0,0021) Tülu'ya uygulansa yalnız OneStop SFT ($p$ = 0,0002) ve RLVR ($p$ = 0,0020) geçerdi; DPO (0,0054) ve GECO SFT (0,0154) geçmez.

**Yorum (betimleyici; önceden belirtilmiş test değil).**
- Güvenli ifade: *Tülu'da aşama başına sıcaklık eşlenince GECO'da Base'e göre fark kalmadı; OneStop'ta kaldı.* "Tülu, OLMo-2 gibi kalibrasyon gösteriyor" ya da "reçete hipotezi destekleniyor" **denmez**: Kilit 2 tanımsız, ve tek korpusta (GECO) görülen kapanma ikinci bir korpusta (OneStop) görülmedi.
- Hakem saldırı yüzeyi (açıkça yazılır): Kilit 2 tanımlı olsaydı OneStop $C_{\text{matched}} = \tfrac12(\Delta^{\text{DPO}} + \Delta^{\text{RLVR}})$ ≈ −0,27 (türetilmiş: (−0,263 − 0,276)/2) olurdu; bu, eşik $\delta = 0{,}30$'a yakındır ve hipotezin aleyhine okunurdu (GA ile test edilmedi).
- **Referans seçimi.** "Kalibrasyon" hükmü Base referansından gelir; SFT referansıyla fark $T^*$'de de sürer. Türetilmiş fark (aynı Base, $\Delta_{\text{matched}}$ farkı): GECO DPO − SFT ≈ −0,479 (Tülu); OLMo-2 GECO'da aynı yönde, daha küçük (−0,005 − 0,185 = −0,190). H1 birincil kontrastı SFT referanslı, H3 hükmü Base referanslı (§8.4 risk 6).
- "Kalibrasyon" sözcüğü burada dar anlamdadır: $T^*$ değerleri 2,3–4,0 olduğundan bu, PPP'yi en çok iyileştiren düzleştirme düzeyidir, dil modeli kalibrasyonu değildir (OLMo'da NLL-optimal $T$ ≈ 1,0–1,3, §4.1).
- **Ayrılamayan soru:** farkın Llama-3.1/Tülu'ya mı, OneStop korpusuna mı özgü olduğu mevcut veriyle ayrılamıyor. Wave pre-3'te OLMo-2/3 × OneStop sıcaklık koşusu bunu ayırır ([research-plan.md](../research-plan.md) §2.2 P10).
- **Makale sunumu (karar, F, 12 Ara):** ana metinde Tülu için 1–2 cümle; 12 hücreli tablo ekte.

---

*Projenin sıfırdan bugüne durumu için [project-status.md](project-status.md), Wave pre-3 (WP5.1–WP5.3), Wave 3 (yazım) ve replikasyon takvimi için [research-plan.md](../research-plan.md) §2 (kalan işler) ve §4 (replikasyon kilitleri), görev ayrıntısı için [uygulama planı](../archive/2026-12-10-f1-wave2-implementation.md) dokümanına bakın.*
