# F1 Kümülatif Not — Proje ve Makalenin Bütünleşik Durumu

> **Bu doküman nedir?** F1'in başından bu yana biriken her şeyin tek yerde toplandığı birikimli özet:
> - araştırma sorusu ve konumlandırma;
> - tasarım;
> - kesinleşen bulgular;
> - hipotezlerin durumu;
> - makale planı;
> - kilitlenen kararlar;
> - açık riskler.
>
> Her wave kapanınca güncellenir. Ayrıntılı analiz wave notlarında ([wave1-findings.md](wave1-findings.md), [wave2-findings.md](wave2-findings.md)), iş paketleri ve takvim [research-plan.md](../research-plan.md) içinde.
>
> **Son güncelleme:** 10 Aralık 2026. Durum: Wave 1 kapandı; Wave 2 LME/CV sonuçları final; H3 sıcaklık koşusu 42 hücrede park edildi (devam: plan başındaki park notu). Wave 2 genişletmesi ([uygulama planı](../superpowers/plans/2026-12-10-f1-wave2-implementation.md) Görev 11–19): Kilit 1 commit'lendi (`a7fce07`); doğrulayıcı test kodu (Görev 12), Tülu 3 kaydı (13), OneStop adaptörü (14) ve keşifsel ekler (18) tamam; replikasyon çıkarımı tamamlandı (15: 28 Parquet + 4 validasyon logiti).

---

## 1. Araştırma Sorusu ve Konumlandırma

**Soru.** SFT → DPO → RLVR post-training aşamaları, LLM surprisal'ının insan okuma davranışını tahmin gücünü (psikometrik tahmin gücü, PPP; $\Delta\text{LogLik}$) aşama aşama nasıl değiştiriyor? Bir bozulma varsa iki olasılık sınanıyor:
- **aşırı keskinleşme:** sıcaklık ölçeklemeyle geri alınabilir;
- **yapısal kayma:** kelimelerin göreli olasılık sıralaması değişmiştir, sıcaklıkla geri alınamaz.

**Literatürdeki boşluk.**
- Kuribayashi vd. (NAACL Findings 2024): instruction-tuned modellerin okuma davranışını base modellerden daha kötü tahmin ettiğini gösterdi.
- Aoyama & Wilcox (ACL 2025): bozulmayı ön eğitim içinde gösterdi.
- Binz vd. (2026): post-training'i yalnız amaca göre (Instruct/Reasoning) gruplayıp davranışsal görevlerde inceledi.
- Hiçbiri aynı eğitim zinciri içinde ara aşamaları ayırmıyor, hiçbiri de okuma süresi PPP'sine aşama düzeyinde bakmıyor (8 Aralık 2026 taraması).

**Katkı.**
- Aşama düzeyinde ayrıştırma ("hangi aşama?").
- Mekanizma testi (sıcaklık / eşit perplexity / göreli profil).
- Keşif + önceden belirlenmiş replikasyon tasarımı.

**Hedef.** CogSci 2027 (1 Şubat 2027; 6 sayfa; çift kör; arşivsel değil) → TACL uzun sürüm.

### Hipotezler ve durumları

| Hipotez | İçerik | Durum (10 Ara 2026) | Kanıt |
|---|---|---|---|
| **H1** | Post-training PPP'yi düşürür | **Kısmen doğrulandı** | Kayıp yalnız DPO/RLVR'de; birincil testte yalnız göz takibi (GECO) |
| **H2** | Düşüşü belirli bir aşama sürükler | **Doğrulandı** | SFT nötr; ana adım SFT → DPO; iki nesilde aynı desen |
| **H3** | Düşüş kalibrasyon kaymasından gelir, sızıntısız sıcaklık ölçeklemesiyle geri alınır | **Bekleniyor** | Nested $T^*$ ve eşit-PPL koşusu sürüyor |

Önceden kilitli yorum matrisinde keşif verisi **"Aşamalar ayrışıyor"** satırına düşüyor: etki, taklit öğrenmesine değil tercih/ödül optimizasyonuna izleniyor. H3, ilk iki satırdan (kalibrasyon mu, yapısal mı) hangisinin buna eşlik ettiğini belirleyecek.

---

## 2. Tasarım

### 2.1 Modeller

| Rol | Zincir | Checkpoint | Durum |
|---|---|---|---|
| Keşif | OLMo 2 7B (Tülu 3 reçetesi) | Base → SFT → DPO → RLVR | ✅ Wave 1–2 |
| Keşif (çapraz nesil) | Olmo 3 7B | Base → SFT → DPO → RLVR | ✅ Wave 1–2 |
| Önceden belirlenmiş replikasyon | Tülu 3 8B (Llama-3.1 tabanı; farklı ön eğitim; BOS `128000`, sözlük 128264 / Base 128256) | Base → SFT → DPO → RLVR | ✅ kayıt + tek-BOS testi (Görev 13); ⏳ çıkarım (Görev 15), LME (Görev 17) |
| TACL rezervi | `Olmo-3-7B-Think`, OLMo-2 13B/32B | — | 2027 |

### 2.2 Korpuslar

| Korpus | Modalite | Gözlem (LME) | Rol |
|---|---|---:|---|
| Provo | göz takibi | 107,463 | Keşif |
| GECO | göz takibi | 305,495 | Keşif |
| MECO-EN | göz takibi | 57,440 | Keşif |
| Natural Stories | SPR | 847,156 | Keşif (ayrı raporlanır) |
| OneStop (*Ordinary Reading*) | göz takibi | — | Replikasyon (CC BY 4.0; korpusta 360, Ordinary Reading'de 180 L1 okur; CV/küme birimi makale, anahtar `b<batch>a<article_id>` (30 makale); zorluk düzeyi M0 ve M1'de sabit etki; 324 paragraf metni, `first_pass` sonrası 396.343 gözlem; %1,3 okuma tokenizasyon uyumsuzluğuyla dışlandı) |
| Dundee | göz takibi | — | Erişim gelmedi; adaptör hazır, TACL için |

### 2.3 Çıkarım sözleşmesi
- Ham metin devamı (`raw`); OLMo ailelerinde tek tip `BOS_TOKEN_ID = 100257`. Tülu/Llama zincirinde `BOS = 128000`; düz metin `add_special_tokens=False` ile kodlanır, dizide tek BOS bulunur (testle sabit).
- Tam `bf16` ağırlıklar, `float32 log_softmax`; kayan pencere `2048/512`.
- Alt-kelime → kelime birleştirme Kiegeland vd. (ACL 2026) kuralıyla; noktalama surprisal'a katılmaz.
- $H(P)$: kelimenin ilk alt-token'ında hesaplanır.
- Tek geçişli 21 noktalı $T$-ızgarası; ~2.000 token'lık validasyon logitleri saklanır.

### 2.4 İstatistik protokolü
- **Modeller.**
  - M0: uzunluk, frekans, spillover, konum, önceki kelimenin atlanması; `(1|subject) + (1|metin)`.
  - M1: M0 + surprisal ($w_i$, $w_{i-1}$, $w_{i-2}$).
  - Birincil ölçüt: `first_pass`.
- **PPP.** Gözlem başına test log-olabilirlik farkı.
  - Metin-gruplu K-katlı CV; GECO'da 500 kelimelik bloklar.
  - Sızıntısız standardizasyon.
  - Küme bootstrap (B = 2000) ve permütasyon (B = 5000).
- **Birincil doğrulayıcı test (Kilit 1, `a7fce07`, 10 Aralık 2026).**
  - Yalnız **görülmemiş hücrelerde**: (a) OLMo-2 × OneStop; (b) OLMo-3 × OneStop; (c) Tülu 3 × {Provo, GECO, MECO-EN, OneStop}, korpus başına tahmin + rastgele etkili meta-tahmin (Paule–Mandel τ², Hartung–Knapp $q^*=\max(1,q)$; $k<3$ → betimsel).
  - Kontrast ort(DPO, RLVR) − SFT; iki yönlü α = .05; kollar arası Holm.
  - Üç sonuç: "replike etti" ($C<0$, Holm-$p<.05$) / "replike etmedi" (kayıp üst GA sınırı < $\theta_{33} = 1.52 \times SE_{\text{keşif}}$, *small telescopes*; ya da anlamlı ters yön) / "belirsiz".
  - Eş koşullar: ort(DPO, RLVR) − Base < 0; SFT − Base nötr (TOST, mutlak sınır $\Delta = 0.13 \times 10^{-3}$).
  - Keşif verisindeki aynı kontrast "keşif tahmini" olarak ayrıca raporlanır. Hücre bazlı 24 Base kontrastı keşifsel, BH-FDR.
- **Duyarlılık (9 varyant, 248 hücre).** `log_rt`, `go_past`, `total`, `skipped_glmm`, `quadratic`, `random_slopes`, `subject_cv`, `no_window_boundary`, `minimal_chat`.
- **Mekanizma.**
  - Nested $T^*$ ($\text{Base}_{T^*}$ dahil).
  - Çift yönlü $T_{\text{eq}}$ ve eşit-PPL takımı.
  - Toplamsal ayrıştırma: toplam kayıp = kalibrasyon + artık yapısal.
  - Base–aşama surprisal korelasyonu (Wave 3).

---

## 3. Wave 1 (Faz 1–2): Kesinleşen Bulgular

32 çıkarım dosyası ve 8 validasyon logit özeti temiz üretildi (`max_abs_err_bits = 0.0`). Ayrıntı: [wave1-findings.md](wave1-findings.md).

1. **PPL artıyor, entropi düşüyor.** İki ailede ve dört korpusun hepsinde, istisnasız: Base → RLVR boyunca kelime PPL'si monoton yükseliyor, $H(P)$ monoton düşüyor.
   - `olmo2_7b`'de PPL 1.5–1.7 kat artıyor.
   - `olmo3_7b`'de 2.1–2.5 kat artıyor.
2. **Aşırı güven açığı post-training'le büyüyor.** Açık $\log_2\text{PPL} - \bar H$ olarak tanımlı.
   - Base: −0.10 … +0.21 bit.
   - RLVR: +0.82 … +2.42 bit.
3. **Sıcaklık PPL'yi Base'e döndürmüyor.** Post-trained modeller hiçbir $T$'de Base PPL tabanına inemiyor. Bu, keskinleşmenin yanında bir sıralama/alan kayması olduğuna işaret ediyor.
4. **İki aile farklı aşamalarda kayıyor.**
   - OLMo-2'de dönüşümü SFT + DPO yapıyor.
   - OLMo-3'te SFT sıçraması 2–3 kat daha sert ve RLVR entropiyi düşürmeye devam ediyor.
5. **Veri pürüzleri belgelendi.**
   - GECO'daki sıçramaların çoğu, üç noktayla birleşmiş token'lardan geliyor.
   - Pencere sınırları yapay sıçrama üretmiyor.
   - MECO-EN'de `rt_go_past == 0.0` oranı %38.6; Wave 2'de bu değerler `NaN` yapıldı.

---

## 4. Wave 2 (Faz 3–4): Kesinleşen Bulgular

Ayrıntı: [wave2-findings.md](wave2-findings.md). Altyapı:
- Görev 1–9 tamamlandı ve review'dan geçti.
- Kapılar yeşil: 116 + 3 test, `ruff`, `mypy`.

### 4.1 PPP ve aşama etkisi (birincil test, `first_pass`)

Değerler Base'e farktır (×10⁻³ nats/gözlem); köşeli parantezde %95 küme-bootstrap GA, sonunda permütasyon $p$.

| Korpus | Aile | Base PPP | SFT − Base | DPO − Base | RLVR − Base |
|---|---|---:|---:|---:|---:|
| GECO | `olmo2_7b` | 2.15 | +0.07 | **−0.16** [−0.30, −0.01], $p$=.027 | **−0.20** [−0.33, −0.05], $p$=.011 |
| GECO | `olmo3_7b` | 3.09 | −0.08 | **−0.45** [−0.65, −0.23], $p$<.001 | **−0.55** [−0.76, −0.33], $p$<.001 |
| Provo | `olmo2_7b` | 2.64 | −0.27 | −0.52 [−1.13, 0.04], $p$=.104 | −0.55 [−1.17, 0.02], $p$=.088 |
| Provo | `olmo3_7b` | 2.65 | +0.46 | +0.47 | +0.35 |
| MECO-EN | `olmo2_7b` / `olmo3_7b` | −0.17 / 0.09 | ≈ 0 | ≈ 0 | ≈ 0 |
| Natural Stories (SPR) | `olmo2_7b` / `olmo3_7b` | 0.56 / 1.10 | +0.15 / +0.06 | +0.12 / −0.01 | +0.11 / −0.09 |

- **SFT nötr.** Hiçbir hücrede Base'den ayrışmıyor.
- **DPO/RLVR kaybı.** GECO'da iki ailede de anlamlı; büyüklüğü Base PPP'nin %7–18'i.
- **Provo/OLMo-2.** Aynı yönde ve benzer büyüklükte, ama 55 pasajla güç yetersiz.
- **MECO-EN.** Taban etkisi: Base'de bile PPP ≈ 0.
- **Natural Stories (SPR).** Aşama farkı yok.
- **Ardışık adımlar (nokta tahmini).** GECO'da en büyük adım SFT → DPO (−0.23 / −0.37); DPO → RLVR küçük (−0.04 / −0.10).

### 4.2 Sağlamlık
- **GECO.** DPO/RLVR kaybı `go_past` dışındaki tüm varyantlarda aynı yönde: `log_rt`, `total`, `quadratic`, `random_slopes`, `subject_cv`, `no_window_boundary`, `skipped_glmm`. OLMo-3'te hepsinde $p$ < .001.
- **Provo/OLMo-2.** İkincil ölçütlerin çoğunda kayıp anlamlı: `total` $p$ = .004, `subject_cv` $p$ < .001, `go_past`, `random_slopes`, atlama.
- **Atlama (`skipped_glmm`).** Provo ve GECO'da post-trained surprisal, atlamayı daha kötü tahmin ediyor. Okuma süresinden bağımsız ikinci bir kanıt hattı.
- **`go_past` istisnası.** Regresyonları içeren bu ölçütte kayıp yok; GECO'da SFT'de küçük bir kazanç var. Erken ve geç ölçütler ayrışıyor (**açık soru**).
- **Doğrusal olmama.** Kuadratik terim katkı vermiyor.
- **`minimal_chat`.** Prompt kipi farkı anlamsız.
- **Kapı 1.** 32 + 248 hücrede başarısız ve tekil fold 0. Natural Stories `random_slopes` hücreleri kararsız olduğu için yorumdan dışlandı.

### 4.3 Kalibrasyon (validasyon logitleri; `val_logits_calibration.csv`)

| Aile | Aşama | NLL-optimal $T$ | PPL @ $T$ | Base $T_{\text{eq}}$ (alt / üst) |
|---|---|---:|---:|---|
| `olmo2_7b` | Base / SFT / DPO / RLVR | 1.040 / 1.129 / 1.243 / 1.268 | 10.81 / 12.81 / 14.86 / 15.19 | — / 0.75–1.38 / 0.64–1.56 / 0.62–1.59 |
| `olmo3_7b` | Base / SFT / DPO / RLVR | 1.021 / 1.149 / 1.180 / 1.232 | 13.89 / 24.65 / 27.91 / 28.77 | — / 0.58–1.62 / 0.54–1.71 / 0.52–1.75 |

- Base modeller $T \approx 1$'de kalibre; optimal $T$ aşamayla monoton büyüyor.
- Optimal $T$'de bile post-trained PPL Base'e dönmüyor.
- Tüm $T_{\text{eq}}$ kökleri arama aralığının içinde. Sürekli/ızgara NLL farkı en fazla 0.011 bit (`olmo3_7b/sft`; ızgara kabalığından).

### 4.4 Dilbilimsel anotasyon

| Korpus | Kelime | Geçerli | `align_ok_rate` | p75 bağımlılık uzunluğu | Garden-path |
|---|---:|---:|---:|---:|---:|
| `provo` | 2,743 | 2,732 | 1.0 | 3 | 0 |
| `geco` | 56,410 | 55,880 | 1.0 | 2 | 0 |
| `meco_en` | 2,108 | 2,102 | 1.0 | 2 | 0 |
| `natural_stories` | 10,256 | 10,256 | 1.0 | 3 | 1,108 |

Gold UD uyumu: Spearman ρ = 0.709 (eşik geçildi); Pearson r = 0.683 yalnız raporlanıyor.

### 4.5 Bekleyen (Wave 2 kapanışı ve genişletmesi; [uygulama planı](../superpowers/plans/2026-12-10-f1-wave2-implementation.md))
- **H3 (Görev 10).** Nested $T^*$ kaybı geri alıyor mu? Eşit PPL'de fark sürüyor mu? Toplamsal ayrıştırma ve `h3_matrix_report.md` ↔ yorum matrisi eşlemesi.
- ✅ **Replikasyon Kilit 1 (Görev 11).** `a7fce07`; yöntem literatürüne karşı denetlendikten sonra kilitlendi.
- ✅ **Doğrulayıcı test kodu ve ardışık kontrastlar (Görev 12).** `contrasts.py`; kayıtlı `obs_loglik.arrow`'dan, yeni fit yok. Keşif tahmini ve $\theta_{33}$ koşusu (Adım 6) sıcaklık koşusundan sonra.
- ✅ **Tülu 3 kaydı (Görev 13)** ve ✅ **OneStop adaptörü (Görev 14).**
- 🔄 **Replikasyon (Görev 15–17).** ✅ Modal çıkarımı (Görev 15) → Kilit 2 (H3 sonrası) → replikasyon LME/CV + doğrulayıcı test. Çıktılar `outputs/replication/`.
- ✅ **Keşifsel ekler (Görev 18).** `outputs/extras/`; ilk sonuçlar §5'te değil [wave2-findings.md](wave2-findings.md) §8.2'de (keşifsel).
- **Kapanış (Görev 19).** Notlar, kapılar, temizlik, PR kararı.

---

## 5. Bilimsel Sentez: Şu An Ne Söyleyebiliyoruz?

1. **Etki aşamaya özgü.**
   - Post-training'in okuma davranışı tahminine zararı tek tip değil: taklit öğrenmesi (SFT) zararsız, tercih/ödül optimizasyonu (DPO, RLVR) zararlı.
   - "Instruct modeller daha kötü okur modelidir" genellemesi bu çalışmada aşama koşuluna bağlanıyor.
2. **Kaymanın büyüklüğü değil türü belirleyici.**
   - En büyük surprisal kayması (OLMo-3 SFT) PPP kaybı üretmiyor.
   - PPP afin dönüşümlere değişmez olduğu için önemli olan, kaymanın kelimeler arası göreli surprisal profilini bozup bozmadığı.
3. **PPL ile PPP ayrışıyor.**
   - PPL 1.5–2.5 kat artarken PPP en fazla ≈ %18 düşüyor.
   - Korpus düzeyindeki tahmin başarısı psikometrik uyumun zayıf bir vekili. Oh & Schuler'in (TACL 2023) ön eğitim bulgusunu tamamlıyor.
4. **Etki erken göz hareketi ölçütlerinde.**
   - Kayıp `first_pass`, `total` ve atlamada var, `go_past`'te yok.
   - Tercih/ödül optimizasyonunun özellikle erken sözcüksel öngörü sinyalini bozduğu yorumuyla tutarlı. Henüz sınanmadı.
5. **Sınırlar.**
   - Birincil testte anlamlılık tek korpusta.
   - Etki küçük.
   - SPR'de görülmüyor.
   - İki aile var, ikisi de OLMo.
   - Bu sınırlar §6'daki replikasyon ve Wave 3 planıyla ele alınıyor.

---

## 6. Makale Planı (CogSci 2027)

- **Başlık adayı:** *Preference and Reward Optimization, Not Instruction Tuning, Weakens Surprisal's Fit to Eye Movements*. H3'e göre kesinleşecek.
- **Çerçeve:**
  - Ana iddia göz takibine sınırlı.
  - Bilişsel mekanizma önde: surprisal kuramı, beklenti temelli erken öngörü. "LLM benchmark" dili yok.
  - 6 sayfa sınırı; ayrıntı tablolar anonim ek materyalde.
- **Sayfa iskeleti:**

| Sayfa | İçerik |
|---|---|
| 1 | Motivasyon, boşluk, H1–H3, katkı |
| 2 | Keşif + replikasyon tasarımı, korpuslar, PPP protokolü, birincil test |
| 3 | Keşif sonuçları, PPL–PPP ayrışması, nesil kalibrasyonu, meta-tahmin, Base sinyali–kayıp figürü |
| 4 | Sağlamlık, `go_past` kısa paragraf, atlama, replikasyon sonucu |
| 5 | Mekanizma: H3 (toplamsal ayrıştırma), Base–aşama korelasyonu, yer kalırsa yapı analizi |
| 6 | Bilişsel çıkarım, sınırlılıklar |

- **Takvim:**

| Tarih | Adım |
|---|---|
| 10 Ara | Görev 11–14 ve 18 tamamlandı; Modal çıkarımı başladı (sıcaklık koşusuyla paralel) |
| 11 Ara – 5 Oca | Replikasyon (Görev 15–17) |
| 6–12 Oca | Wave 3 |
| 12 Oca | Kapı 2 |
| 13–19 Oca | Taslak |
| 20–26 Oca | İç hakemlik |
| 25 Oca | Kapı 3 (gerekirse TACL moduna geçiş) |
| 30–31 Oca | Yükleme |

- **Sonraki makale adayı:** Bu kaybı düzelten bir müdahale. Yönünü H3 belirleyecek; bkz. [research-plan.md](../research-plan.md) §8.3.

---

## 7. Kilitlenen Kararlar (birikimli)

| Tarih | Karar | Gerekçe |
|---|---|---|
| 2026-12-09 | WP1.4: `--prompt-mode raw`, tek BOS; `minimal_chat` yalnız Provo duyarlılığı | Sohbet şablonu OLMo-3'te ilk kelimelerde +2.84 bit kayma yaratıyor |
| 2026-12-10 | MECO-EN `rt_go_past <= 0` → `NaN` (`go_past` ikincil ölçüt) | Ham veride %38.6 `0.0` kodlaması var |
| 2026-12-10 | LME, durumsuz Julia `MixedModels.jl` batch worker'ında (`subprocess` + Arrow IPC); `juliacall` elendi | Süreç içi köprü `torch`/`spacy`/OpenBLAS ile thread ve GC çakışması riski taşıyor, test izolasyonunu bozuyor |
| 2026-12-10 | Ağır CPU işleri sırayla, 8 çekirdekle (`taskset`) koşuyor | Paralel iki Julia süreci 15 GB'lık WSL'yi çökertti |
| 2026-12-10 | Gold UD kapısı ($r \ge 0.70$) **Spearman ρ** ile uygulanır; ρ = 0.709 geçti, Pearson r = 0.683 yalnız raporlanır | Bağımlılık uzunluğu çarpık, ayrık bir sayım; Pearson'ı UD (içerik başlı) ile Clear (işlev başlı) şema farkı düşürüyor |
| 2026-12-10 | Dundee'siz devam: CogSci 2027 dört korpusla yürütülür | Dundee erişimi zamanında gelmedi; adaptör hazır, veri gelirse sonradan (öncelikle TACL için) eklenir |
| 2026-12-10 | Makale çerçevesi: ana iddia **göz takibine** sınırlı; Natural Stories (SPR) null'ı "modaliteye bağlı olabilir" diye ayrı raporlanır | Kayıp yalnız göz takibinde anlamlı; başlık adayıyla uyumlu |
| 2026-12-10 | `go_past` ayrışması CogSci'de kısa paragraf + tablo satırı; derin yorum TACL'ye | 6 sayfa bütçesi; tek korpusa dayanan ikincil bulgu |
| 2026-12-10 | Atlama (`skipped_glmm`) sonucu ana metinde destekleyici ikinci kanıt hattı | Okuma süresinden bağımsız; "tek korpus" itirazını hafifletir; etki küçük olduğu için ana bulgu yapılmaz |
| 2026-12-10 | Tüm çerçeve kararları **CogSci 2027 uyumlu**: bilişsel mekanizma önde, benchmark dili yok, 6 sayfa, ayrıntı tablolar anonim ek materyalde | CogSci triage riski (WP7.1); CogSci kuralları ayrıca resmî siteden teyit edilecek |
| 2026-12-10 | Başlık adayı: *Preference and Reward Optimization, Not Instruction Tuning, Weakens Surprisal's Fit to Eye Movements* | Eski "Less Humanlike Readers" iddiası bulgulara göre fazla genel |
| 2026-12-10 | Keşif + önceden belirlenmiş replikasyon: Tülu 3 8B (Llama-3.1) + OneStop; hipotez H3'ten sonra, replikasyon verisine bakmadan kilitlenir | Tek korpus ve "yalnız OLMo" zayıflıklarını kapatmak; CELER (LDC lisansı) ve UCL (bağlamsız cümle, düşük güç) elendi |
| 2026-12-10 | Birincil doğrulayıcı test: aile başına ort(DPO, RLVR) − SFT, göz takibi birleşik, aileler arası Holm; 24 hücre keşifsel BH-FDR | H2'yi doğrudan test eder, başlıkla birebir uyumlu; çoklu karşılaştırma yükünü azaltır |
| 2026-12-10 | Wave 3'e mevcut veriyle ek analizler: meta-tahmin, Base sinyali–kayıp figürü, nesil kalibrasyonu, ardışık kontrast + Base–aşama $r/\rho$ (keşifsel etiketli) | "Etki küçük", "istisnalar" ve mekanizma itirazlarına yeni model fit'i gerektirmeden cevap |
| 2026-12-10 | Wave 2 kapsamı genişletildi: birincil test, replikasyon ve keşifsel ekler Wave 2'de (plan Görev 11–19); replikasyon çıktıları ayrı kökte (`outputs/replication/`), OneStop yalnız `onestop_*` + `replication_manifest.json` yazar; CLI `--family all` yalnız keşif aileleri | Wave 2 erken bitti, takvim boşluğu replikasyona verildi; `prepare_all_corpora` manifest ve `validation_subset`'i yeniden yazdığı için mevcut dosyaları korumak gerekiyor |
| 2026-12-10 | Replikasyon kilidi **iki aşamalı**: Kilit 1 şimdi (birincil hipotez, test, eş koşullar, başarı ölçütü, 2×2 karar matrisi), Kilit 2 H3 sonrası (mekanizma ikincil hipotezi); ikisi de replikasyon PPP'sinden önce | Birincil hipotez H3'e bağlı değil; erken kilit "H3'e bakıp çerçeve ayarlandı" şüphesini kaldırır (önceki "H3'ten sonra tek kilit" kararının yerine) |
| 2026-12-10 | Doğrulayıcı test yalnız görülmemiş hücrelerde (OLMo-2/3 × OneStop; Tülu 3 × 4 göz takibi korpusu, korpus başına + meta); iki yönlü α = .05; kollar arası Holm; SFT − Base nötrlüğü TOST (Kilit 1'de mutlak sınır 0.13 ×10⁻³'e çevrildi) | Keşif verisini havuza katmak çifte kullanım olur; ham birleştirmede büyük korpuslar küçükleri bastırır; tek yönlü p'ye hakem şüphesi |
| 2026-12-10 | OneStop: Ordinary Reading (180 okur), ilk okuma; CV/küme birimi `article_id`; zorluk düzeyi M0'da sabit etki; alt örnekleme yok | Adv/Ele paralel sürümleri paragraf düzeyinde gruplanırsa CV sızıntısı oluşur |
| 2026-12-10 | Kilit 1 son hali (`a7fce07`): üç sonuçlu karar (*small telescopes* $\theta_{33}$), Paule–Mandel + HK ($q^*$), mutlak TOST sınırı, genelleme replikasyonu beyanı, kod hash'iyle dondurma | Yöntem denetimi: DL az çalışmada anti-konservatif; tahmini paydalı göreli sınır sabit SESOI değil; anlamsız sonuç "başarısız replikasyon" sayılmamalı |
| 2026-12-10 | OneStop makale anahtarı `b<batch>a<article_id>` (30 makale); baskın kelime dizisinden farklı bölünmüş 123 okuma (%1,3) dışlanır | `article_id` yalnız batch içinde tekil (tek başına 10 küme verir); `word_id` yalnız tek kelime dizisinde anlamlı |
| 2026-12-10 | Tülu 3 "kontrollü tasarım" olarak çerçevelenir (reçete ≈ sabit; ön eğitim, mimari, tokenizer değişir); reçete bağımsızlığı iddia edilmez | OLMo-2/3 SFT karışımları Tülu 3 verisinden yararlanıyor |

---

## 8. Açık Riskler ve Notlar

- **Cache anahtarı.** Julia işçi kodu (`fit_lme.jl`) ya da `julia_env` değişirse, `--force` verilmeden önbellekteki eski LME sonuçları dönebilir. Cache anahtarı yalnız veriyi ve iş tanımını hash'liyor. Bu wave'de işçi kodu değişmedi.
- **$T_{\text{eq}}$ kökü arama aralığı.** Base'in $T=1$ PPL'si hedef aşamanınkinden kötüyse kök arama aralığı boş kalıp NaN dönebilir. Mevcut veride bu durum oluşmuyor: tüm kökler sonlu.
- **Natural Stories `random_slopes` kararsızlığı.** PPP değerleri ölçek dışı (−14 … +16 ×10⁻³). Bu hücreler yorumdan dışlandı; kök neden incelenmedi.
- **OneStop bellek yükü.** `first_pass` sonrası 396.343 gözlem (GECO'nun birkaç katı); adaptör derlemesi 5,4 GB tepe RSS ile geçti, Julia LME belleği henüz denenmedi (Görev 17). Önce thread düşürülür; alt örnekleme gerekirse karar F'ye sorulur.
- **Tokenizasyon eşitliği.** Tülu 3 sözlüğü Base'ten 8 özel token büyük. Düz metnin dört checkpoint'te aynı token'lara bölündüğü ve tek BOS bulunduğu testle doğrulandı (Görev 13). Özel token olasılık kütlesi (< 10⁻⁵) Görev 15'te ölçülecek.
- **Tek korpus bağımlılığı.** Birincil testteki anlamlılık GECO'ya dayanıyor. Replikasyon (OneStop) gecikirse ana iddia keşifsel düzeyde kalır.
- **Llama 3.1 lisansı ve BOS.** Replikasyon zinciri iki ön koşula bağlı: gated lisans onayı ve aile başına BOS ayarı. OLMo'daki `100257` kilidi değişmez; Lisans onaylandı; `CLAUDE.md` değişmezi güncellendi (Görev 13).
- **CogSci kuralları.** Resmî Submissions/FAQ sayfalarından doğrulandı (bkz. [research-plan.md](../research-plan.md) §7.2): ekler 6 sayfaya dahil, AI beyanı ayrı bölümde ve sayfa dışı, PCS hesabı son tarihten 2 hafta önce.
- **CMCL 2027.** Çağrı henüz ilan edilmedi; resmî site 10 Aralık 2026 itibarıyla yalnız 2026 bilgisini gösteriyor. Ocak 2027'de yeniden kontrol edilecek.

---

## 9. Açık Sorular

1. H3: Kayıp kalibrasyon kaynaklı mı, yapısal mı?
2. Provo/OLMo-3'teki ters yön gerçek bir aile × korpus etkileşimi mi?
3. `go_past` ayrışmasının (erken ve geç ölçüt) psikodilbilimsel anlamı ne?
4. SPR null'ı modaliteye mi, metin türüne mi bağlı?
5. Kayıp büyüklüğü Wave 1 aşırı güven açığıyla ilişkili mi? Ön ipucu: benzer açıkta zıt PPP farkları görülüyor.
6. Önceden kilitlenen hipotez Tülu 3 8B ve OneStop'ta tutacak mı?
