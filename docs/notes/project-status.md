# F1 Proje Durumu

> **Bu doküman nedir?** F1'in tek giriş noktası: proje nedir, nereye geldi, ne bulduk, makale nasıl yazılacak, hangi kararlar alındı ve ne açık. Tarihli durum yalnız §1'de ve §8 kararlar günlüğünde tutulur; diğer bölümler güncel hali anlatır.
>
> Ayrıntı başka yerde: bilimsel bulgular [wave1-findings.md](wave1-findings.md) ve [wave2-findings.md](wave2-findings.md); kalan işler, yöntem kalkanı ve önceden kilitli replikasyon metinleri [research-plan.md](../research-plan.md); diğer notlar §10'da. Sayılar bu dokümanlardan ve `outputs/` CSV'lerinden alınır; çelişkide CSV kazanır. Birim, aksi yazılmadıkça ×10⁻³ nat/gözlem.
>
> **Son güncelleme:** 12 Aralık 2026.

---

## 1. Durum Özeti (12 Aralık 2026)

**Wave 2 kapandı.** Kod ve dokümanlar PR #1 ile `main`'e birleşti (`038d14d`). Wave 1 (veri ve çıkarım) ve Wave 2 (LME/CV, H1–H3, önceden kilitli replikasyon, Tülu 3 sıcaklık koşusu, keşifsel ekler) bitti. Biten plan ve tasarım dokümanları `docs/archive/` altına taşındı (`25b1348`). Kapanıştaki geçici dizinler (`outputs/temperature_parts/`, `.superpowers/sdd/`) artık yok.

**Tez (tek cümle).** Aynı eğitim zinciri içinde aşamalar ayrıldığında, LLM surprisal'ının göz hareketlerini tahmin gücünü taklit öğrenmesi (SFT) değil, tercih ve ödül optimizasyonu (DPO, RLVR) zayıflatıyor; etki küçük, göz takibine sınırlı ve önceden kilitli replikasyonda yeni bir korpusta tekrarlandı.

**Neredeyiz.** Bütün Wave 2 sayıları kesin. Sıradaki faz **Wave pre-3**: yazım öncesi her şeyi %100'e getirmek (P1–P11; çıkış kriteri "yalnız yazmak kaldı"). Sonra **Wave 3** (yazım; sonunda gönderime hazır v1.0) ve **v1.x** (hakem ekleri, TACL, Makale 2). Kesin tarihler F'de; CogSci teslimi 1 Şubat 2027 değişmez.

**Bekleyen F kararları.**
- Resmi CogSci stil dosyası (F koyar; P7).
- Wave pre-3 ve Wave 3 kesin tarihleri.
- P10 yorum kuralı (OLMo × OneStop sıcaklık koşusu; koşudan önce kesinleşir).
- P2 yapı analizinin makaleye girip girmeyeceği (koşu sonrası).
- Makale 2: 3A'dan 3B'ye dönüş koşulları (1B pilotunda netleşir); geliştirme/test korpus ayrımı ve olmes görev alt kümesi ([paper2-mitigation-plan.md](paper2-mitigation-plan.md) §10).
- Makale 2 yöntem adayları (dış danışmadan gelen öneri; kaynaklar birincil kaynakla doğrulanacak).
- TACL gönderimi: arXiv zamanı, hangi ayın 1'i, editörlere yazılı onay ([tacl-venue-rules.md](tacl-venue-rules.md)).
- Hakem itirazı listesinin pre-3'e alınacak maddeleri (iç kıyas noktası, PPL karışıklığını dışlama, SESOI/MDE; [effect-size-literature.md](effect-size-literature.md) §4).

**Sonrası (12 Ara kararları).** GPU tavanı ~$100–200. TACL uzun versiyonu = Makale 1 + F1-T1/T2/T3 (~$12–75, tahmin); F1-M2a (Makale 2 tam hâli) yalnız burs bulunursa; F5 ve F1-M2b elendi; F3 GRPO'suz (H2 + H3-lite); F4 ileride. Yayın sırası: CogSci → (arXiv) → TACL → (ARR/EMNLP).

---

## 2. Araştırma Sorusu, Hipotezler ve Durumları

**Soru.** SFT → DPO → RLVR aşamaları, LLM surprisal'ının insan okuma davranışını tahmin gücünü (psikometrik tahmin gücü, PPP; $\Delta\text{LogLik}$) aşama aşama nasıl değiştiriyor? Bir bozulma varsa iki açıklama sınanıyor:
- **aşırı keskinleşme:** sıcaklık ölçeklemesiyle geri alınabilir;
- **yapısal kayma:** kelimelerin göreli olasılık sıralaması değişmiştir, sıcaklıkla geri alınamaz.

**Literatürdeki boşluk** (8 Aralık 2026 taraması).
- Kuribayashi vd. (NAACL Findings 2024): instruction-tuned modeller okuma davranışını base modellerden daha kötü tahmin ediyor.
- Aoyama & Wilcox (ACL 2025): bozulma ön eğitim içinde.
- Binz vd. (2026): post-training'i yalnız amaca göre (Instruct/Reasoning) gruplayıp davranışsal görevlerde inceliyor.
- Hiçbiri aynı zincirde ara aşamaları ayırmıyor, hiçbiri okuma süresi PPP'sine aşama düzeyinde bakmıyor.

**Katkı.** Aşama düzeyinde ayrıştırma ("hangi aşama?"); mekanizma testi (sıcaklık, eşit perplexity, göreli profil); keşif + önceden belirlenmiş replikasyon tasarımı.

**Hedef.** CogSci 2027 (1 Şubat 2027; 6 sayfa; çift kör; arşivsel değil) → TACL uzun sürüm.

### Hipotezler

İki katman ayrı tutulur. **Keşif** (OLMo-2/3 × Provo, GECO, MECO-EN, Natural Stories) hipotez üretir ve keşifsel raporlanır. **Önceden kilitli replikasyon** (Kilit 1 ve Kilit 2; metinler [research-plan.md](../research-plan.md) §4) yalnız görülmemiş hücrelerde doğrulayıcı testtir.

| Hipotez | Katman | Sonuç | Kanıt gücü |
|---|---|---|---|
| **H1** Post-training PPP'yi düşürür | Keşif | **Kısmen doğrulandı.** Kayıp yalnız DPO/RLVR'de; birincil testte anlamlı yer yalnız GECO (iki aile) | Orta: tek korpus anlamlı; çoklu karşılaştırma düzeltmesi P1'de |
| **H2** Düşüşü belirli bir aşama sürükler | Keşif | **Doğrulandı.** SFT'de saptanabilir kayıp yok; ana adım SFT → DPO; iki nesilde aynı desen | Güçlü: replikasyonda iki OneStop kolu tuttu. SFT nötrlüğü gösterilemedi (TOST belirsiz) |
| **H3** Düşüş kalibrasyondan gelir, sızıntısız sıcaklıkla geri alınır | Keşif | **Aileye bağlı, kısmen doğrulandı.** OLMo-2 GECO'da kayıp eşleştirilmiş $T^*$'de kapanıyor; OLMo-3 GECO'da kapanmıyor (sıcaklıkla giderilemeyen artık) | Zayıf–orta: tek korpus (GECO), keşifsel |
| **H-R1** (Kilit 1) Her kolda $C$ = ort(DPO, RLVR) − SFT < 0 | Önceden kilitli | OLMo-2 × OneStop ve Olmo-3 × OneStop **replike etti**; Tülu 3 meta **belirsiz** | Güçlü (OneStop); düşük güç (Tülu, $k=4$) |
| **H3-R** (Kilit 2) Tülu kaybı kalibrasyon kaynaklıdır | Önceden kilitli | **Tanımsız**: ön koşul (Tülu'da H1 kaybı) sağlanmadı; Tülu sıcaklık sonuçları yalnız betimleyici | — |

Önceden kilitli yorum matrisinde ([research-plan.md](../research-plan.md) §3) keşif verisi **"Aşamalar ayrışıyor"** satırına düşüyor: etki taklit öğrenmesine değil tercih/ödül optimizasyonuna izleniyor. H3 eşlik eden satırı aileye göre ayırdı: OLMo-2'de kalibrasyon, OLMo-3'te yapısal artık.

---

## 3. Yol Haritası ve Fazlar

| Faz | İçerik | Durum | Kanıt |
|---|---|---|---|
| **Wave 1 / Faz 1–2** | Korpus adaptörleri; kontrollü Modal/Colab çıkarımı (OLMo-2 ve Olmo-3, 4 aşama × 4 korpus); PPL/$H(P)$ tanıları; temizlik denetimi | ✅ | `dd63f1b`, `654dc76`; 32 çıkarım dosyası, 8 validasyon logit özeti; [wave1-findings.md](wave1-findings.md); [Faz 1–2 tasarımı](../archive/2026-12-09-f1-faz1-2-design.md) |
| **Wave 2 / Faz 3–4, Görev 1–9** | Julia `MixedModels.jl` LME/CV; GECO bloklama; birincil + duyarlılık hücreleri; Kapı 1; sıcaklık ölçekleme kodu; `spaCy` + gold UD | ✅ | `112b484` … `373c3d7`; `outputs/lme_cv/`, `outputs/diagnostics/` |
| Görev 10 (H3) | Sıcaklık koşusu, kuyruk taraması, $\Delta_{\text{matched}}$, `h3_matrix_report.md` | ✅ | `c1ae9d8`, `2b1464c`, `53a2d22`, `324457e`; `outputs/temperature/` (`runs/` altında 70 dizin) |
| Görev 11 | Kilit 1 | ✅ | `a7fce07`; ek not `53059e0`; $\theta_{33}$ ek satırı `eeedf9e` |
| Görev 12 | Doğrulayıcı test kodu, ardışık kontrastlar (`contrasts.py`), keşif $\theta_{33}$ | ✅ | `fa2ba1c`, `f13fee2`; `outputs/contrasts/discovery_theta33.json` |
| Görev 13 | Tülu 3 8B kaydı, BOS `128000`, tek-BOS testi | ✅ | `70b861a`, `10ba9c5` |
| Görev 14 | OneStop adaptörü | ✅ | `67baf4f`, `5e91fbc`, `8d8d5ca` |
| Görev 15 | Replikasyon çıkarımı (Modal): 28 Parquet + 4 `val_logits.npz`; manifest SHA ve satır sayıları eşleşiyor; Wave 1'in 40 dosyası değişmedi | ✅ | `8208ea9`; `outputs/replication/` |
| Görev 16 | Kilit 2 | ✅ | `b4e3dab` |
| Görev 17 | Replikasyon LME/CV (28 hücre) + doğrulayıcı test (Adım 1–2); Tülu sıcaklık koşusu (Adım 3; 16 hücre, 12 $\Delta_{\text{matched}}$) | ✅ | `outputs/replication/lme_cv/`, `.../contrasts/`, `.../temperature/` |
| Görev 18 | Keşifsel ekler (meta-tahmin, Base sinyali–kayıp, nesil kalibrasyonu, profil korelasyonu) | ✅ | `6b2c474`, `8ee7b2f`; `outputs/extras/` (4 CSV) |
| Görev 19 | Kapanış: kapılar (`ruff`, `mypy`, `mypy scripts`, `pytest` 164 geçti, `pytest -m julia` 3/3); final review düzeltmeleri; çift kör taraması; PR | ✅ | `353c663`, `9a80efe`, `b1703d6`; çift kör `d9af495`; merge `038d14d` |
| **Wave pre-3 / Faz 5** | Yazım öncesi her şey %100: P1 çoklu karşılaştırma + SFT-referanslı ek · P2 yapı analizi · P3 Tanı A · P4 Tanı B · P5 figür/tablo · P6 sayı kaynağı · P7 LaTeX · P8 açık kararlar · P10 OLMo × OneStop sıcaklık · P9 kapanış ("Kapı 2") | ⏳ sırada | [research-plan.md](../research-plan.md) §2.2 |
| **Wave 3** | WP6–WP8: CogSci 6 sayfa v1.0 (LaTeX), iç hakemlik, çift kör, derlenen PDF; Kapı 3 | ⏳ | [research-plan.md](../research-plan.md) §2.3 |
| **v1.x** | Hakem dayanıklılığı ekleri, TACL uzun sürüm, Makale 2 | ⏳ | [research-plan.md](../research-plan.md) §2.4 |

Eski adlarla eşleşme: "Wave pre-3" eski adıyla "Wave 3", "Wave 3" eski adıyla "Yazım" (faz yapısı kararı, §8). Hafta numaraları geçerli değil.

---

## 4. Tasarım

### 4.1 Modeller

| Rol | Zincir | Checkpoint |
|---|---|---|
| Keşif | OLMo-2 7B (Tülu 3 reçetesi) | Base → SFT → DPO → RLVR |
| Keşif (çapraz nesil) | Olmo-3 7B | Base → SFT → DPO → RLVR |
| Önceden belirlenmiş replikasyon | Tülu 3 8B (Llama-3.1 tabanı; farklı ön eğitim; BOS `128000`; sözlük 128264, Base 128256) | Base → SFT → DPO → RLVR |
| TACL rezervi | `Olmo-3-7B-Think`, OLMo-2 13B/32B | — |

Tülu 3 "kontrollü tasarım" olarak çerçevelenir: reçete yaklaşık sabit; ön eğitim, mimari ve tokenizer değişir. Reçete bağımsızlığı iddia edilmez (OLMo-2/3 SFT karışımları Tülu 3 verisinden yararlanıyor).

### 4.2 Korpuslar

| Korpus | Modalite | Gözlem (LME) | CV grubu | Rol |
|---|---|---:|---|---|
| Provo | göz takibi | 107,463 | 55 pasaj | Keşif |
| GECO | göz takibi | 305,495 | 114 blok (500 kelime) | Keşif |
| MECO-EN | göz takibi | 57,440 | 12 metin | Keşif |
| Natural Stories | SPR | 847,156 | 10 hikâye | Keşif (ayrı raporlanır) |
| OneStop (*Ordinary Reading*) | göz takibi | 396.343 | 30 makale | Replikasyon |
| Dundee | göz takibi | — | — | Erişim yok; adaptör hazır (`data/raw/dundee/`) |

**OneStop ayrıntısı.** CC BY 4.0; korpusta 360, Ordinary Reading'de 180 L1 okur; yalnız ilk okuma; CV/küme birimi makale, anahtar `b<batch>a<article_id>` (`article_id` yalnız batch içinde tekil, tek başına 10 küme verir); zorluk düzeyi M0 ve M1'de sabit etki; alt örnekleme yok; 324 paragraf metni; `first_pass` sonrası 396.343 gözlem; baskın kelime dizisinden farklı bölünmüş 123 okuma (%1,3) dışlandı (`replication_manifest.json`). Adaptör derlemesi 5,4 GB tepe RSS ile geçti; Julia LME belleği sorun çıkarmadı.

### 4.3 Çıkarım sözleşmesi

- Ham metin devamı (`--prompt-mode raw`), tek BOS: OLMo `100257`, Tülu/Llama `128000`. Tülu'da düz metin `add_special_tokens=False` ile kodlanır; dört checkpoint'te aynı token'lara bölündüğü ve tek BOS bulunduğu testle sabit (Görev 13). `minimal_chat` yalnız Provo duyarlılığı.
- Tam `bf16` ağırlıklar, `float32 log_softmax`; kayan pencere `2048/512`, yalnız örtüşmeyen token olasılıkları.
- Alt-kelime → kelime birleştirme Kiegeland vd. (ACL 2026) kuralıyla; noktalama surprisal'a katılmaz.
- $H(P)$ kelimenin ilk alt-token'ında; duyarlılık alt-token ortalaması.
- Tek geçişli 21 noktalı $T$-ızgarası; 1636 konumluk validasyon logitleri saklanır.
- **Tülu ek çıktı kimlikleri.** Post-trained Tülu checkpoint'leri Base'e göre 8 ek id taşır: `<pad>` 128256 + 7 dolgu satırı 128257–128263 (`pad_to_multiple_of=8`; sohbet işaretleri düz metindir). Softmax kütlesi token başına ortalama SFT 4,1e-6, DPO 4,5e-6, RLVR 4,4e-6 (eşik 1e-5, ortalamaya uygulanır); maksimum 2,9e-4 / 3,4e-4 / 3,6e-4; surprisal etkisi ≤ 3,6e-4 nat. Tam softmax korunur, yeniden normalizasyon yok (§8; [special-token-mass-research.md](special-token-mass-research.md)).

### 4.4 İstatistik protokolü

- **LME.** M0: uzunluk, frekans (`wordfreq` Zipf), spillover, konum, önceki kelimenin atlanması; `(1|subject) + (1|metin)`. M1: M0 + surprisal ($w_i$, $w_{i-1}$, $w_{i-2}$). Birincil ölçüt `first_pass`; 0 ms (atlanan) dışlanır; MECO-EN `rt_go_past <= 0` → `NaN`. Julia `MixedModels.jl`, durumsuz batch işçisi (`subprocess` + Arrow IPC).
- **PPP.** Gözlem başına test log-olabilirlik farkı (M1 − M0). Metin-gruplu K-katlı CV (MECO-EN K = 12, diğerleri 10; GECO'da 500 kelimelik bloklar); sızıntısız standardizasyon; küme bootstrap (B = 2000) ve işaret çevirmeli permütasyon (B = 5000), tohum 42. PPP surprisal'ın afin dönüşümlerine değişmezdir: yalnız göreli surprisal profilindeki değişime duyarlı.
- **Birincil doğrulayıcı test (Kilit 1).** Yalnız görülmemiş hücreler: (a) OLMo-2 × OneStop, (b) Olmo-3 × OneStop, (c) Tülu 3 × {Provo, GECO, MECO-EN, OneStop} (korpus başına + Paule–Mandel τ² / Hartung–Knapp $q^*=\max(1,q)$ meta; $k<3$ → betimsel). Kontrast ort(DPO, RLVR) − SFT; iki yönlü α = .05; kollar arası Holm. Üç sonuç: replike etti / replike etmedi (*small telescopes*, $\theta_{33} = 1{,}52 \times SE_{\text{keşif}}$; ya da anlamlı ters yön) / belirsiz. Eş koşullar: ort(DPO, RLVR) − Base < 0; SFT − Base nötr (TOST, $\Delta = 0{,}13$). Tam metin: [research-plan.md](../research-plan.md) §4. Keşifteki aynı kontrast "keşif tahmini"; 24 hücre Base kontrastı keşifsel (BH-FDR + Holm, P1).
- **Duyarlılık (9 varyant, 248 hücre).** `log_rt`, `go_past`, `total`, `skipped_glmm`, `quadratic`, `random_slopes`, `subject_cv`, `no_window_boundary`, `minimal_chat`.
- **Mekanizma.** Nested $T^*$ (yalnız iç doğrulamada seçilir; Base'e de uygulanır); birincil ölçüt $\Delta_{\text{matched}} = \text{PPP}(\text{Aşama},T^*_{\text{Aşama}}) - \text{PPP}(\text{Base},T^*_{\text{Base}})$, eşleştirilmiş küme bootstrap + işaret çevirmeli $p$ (`row_uid` eşleşmesi). $\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$ ($L_1 = \text{PPP}(\text{Base},1)-\text{PPP}(\text{Aşama},1)$, $L_m = \text{PPP}(\text{Base},T^*_{\text{Base}})-\text{PPP}(\text{Aşama},T^*_{\text{Aşama}})$; $L_1 \le 0$ ise `NaN`; küçük $L_1$'de patlar, betimleyicidir). Çift yönlü $T_{\text{eq}}$ ve eşit-PPL takımı; toplamsal ayrıştırma (toplam kayıp = kalibrasyon + artık); Base–aşama surprisal korelasyonu. Eski Recovery (payda Base $T{=}1$; `temperature.py:607–621`) yalnız teknik ek / kod yorumunda kalır.
- **Kuyruk kuralı.** $T^*$ ızgara üst ucundaki hücreler sabit üst sınırda (4.0) tam taranır; 4.0'da kalan hücreler "alt sınır (ızgara üst ucu 4.0)" raporlanır, hüküm verilmez. `temperature.py` "alt sınır" etiketini ızgaranın yüksek ucunda da yazar: bilerek (kazanç PPP için alt sınırdır).

---

## 5. Bulgular

Tam tablolar ve yorumlar [wave2-findings.md](wave2-findings.md)'de; burada özet ve kaynak.

### 5.1 Wave 1: dağılım kayması

Ayrıntı: [wave1-findings.md](wave1-findings.md). 32 çıkarım dosyası ve 8 validasyon logit özeti temiz (`max_abs_err_bits = 0.0`).
1. **PPL artıyor, entropi düşüyor**, iki ailede ve dört korpusta istisnasız: kelime PPL'si Base → RLVR `olmo2_7b`'de 1,5–1,7 kat, `olmo3_7b`'de 2,1–2,5 kat artıyor; $H(P)$ monoton düşüyor.
2. **Aşırı güven açığı büyüyor** ($\log_2\text{PPL} - \bar H$): Base −0,10 … +0,21 bit; RLVR +0,82 … +2,42 bit.
3. **Sıcaklık PPL'yi Base'e döndürmüyor**: keskinleşmenin yanında sıralama/alan kayması işareti.
4. **Aileler farklı aşamada kayıyor**: OLMo-2'de dönüşümü SFT + DPO yapıyor; OLMo-3'te SFT sıçraması 2–3 kat sert ve RLVR entropiyi düşürmeye devam ediyor.
5. **Veri pürüzleri**: GECO sıçramalarının çoğu üç noktayla birleşmiş token'lardan; pencere sınırları yapay sıçrama üretmiyor; MECO-EN'de `rt_go_past == 0.0` oranı %38,6 (Wave 2'de `NaN`).

### 5.2 H1 ve H2: PPP ve aşama etkisi (birincil test, `first_pass`)

Kaynak `outputs/lme_cv/summary_primary.csv`; ayrıntı [wave2-findings.md](wave2-findings.md) §2–§3. Base'e fark; köşeli parantezde %95 küme-bootstrap GA, sonunda permütasyon $p$.

| Korpus | Aile | Base PPP | SFT − Base | DPO − Base | RLVR − Base |
|---|---|---:|---:|---:|---:|
| GECO | `olmo2_7b` | 2.15 | +0.07 | **−0.16** [−0.30, −0.01], $p$=.027 | **−0.20** [−0.33, −0.05], $p$=.011 |
| GECO | `olmo3_7b` | 3.09 | −0.08 | **−0.45** [−0.65, −0.23], $p$<.001 | **−0.55** [−0.76, −0.33], $p$<.001 |
| Provo | `olmo2_7b` | 2.64 | −0.27 | −0.52 [−1.13, 0.04], $p$=.104 | −0.55 [−1.17, 0.02], $p$=.088 |
| Provo | `olmo3_7b` | 2.65 | +0.46 | +0.47 | +0.35 |
| MECO-EN | `olmo2_7b` / `olmo3_7b` | −0.17 / 0.09 | ≈ 0 | ≈ 0 | ≈ 0 |
| Natural Stories (SPR) | `olmo2_7b` / `olmo3_7b` | 0.56 / 1.10 | +0.15 / +0.06 | +0.12 / −0.01 | +0.11 / −0.09 |

- **SFT'de saptanabilir kayıp yok** (hiçbir hücrede Base'den anlamlı ayrışmıyor). Bu ifade yalnız birincil $T=1$ testi için geçerli (bkz. §5.5 SFT nüansı).
- **DPO/RLVR kaybı** GECO'da iki ailede anlamlı; Base PPP'nin %7–18'i.
- **Provo/OLMo-2** aynı yönde ve benzer büyüklükte, ama 55 pasajla güç yetersiz. **MECO-EN** taban etkisi (Base'de bile PPP ≈ 0). **Natural Stories (SPR)** aşama farkı yok.
- **Ardışık adımlar** (nokta tahmini): GECO'da en büyük adım SFT → DPO (−0.23 / −0.37); DPO → RLVR küçük (−0.04 / −0.10). GA'lı ardışık kontrastlar `outputs/contrasts/sequential_contrasts.csv`'de.

### 5.3 Sağlamlık ve ikinci kanıt hattı

Ayrıntı [wave2-findings.md](wave2-findings.md) §5–§6.
- **GECO**: DPO/RLVR kaybı `go_past` dışındaki tüm varyantlarda aynı yönde (`log_rt`, `total`, `quadratic`, `random_slopes`, `subject_cv`, `no_window_boundary`, `skipped_glmm`); OLMo-3'te hepsinde $p$ < .001.
- **Provo/OLMo-2**: ikincil ölçütlerin çoğunda kayıp anlamlı (`total` $p$ = .004, `subject_cv` $p$ < .001, `go_past`, `random_slopes`, atlama): birincil sonuç güç yetersizliği.
- **Atlama (`skipped_glmm`)**: Provo ve GECO'da post-trained surprisal atlamayı daha kötü tahmin ediyor; okuma süresinden bağımsız ikinci kanıt hattı.
- **`go_past` istisnası**: kayıp yok; GECO'da SFT'de küçük kazanç. Erken ve geç ölçütler ayrışıyor (açık soru, §9).
- **Doğrusal olmama** katkı vermiyor; **`minimal_chat`** prompt kipi farkı anlamsız.
- **Kapı 1**: 32 + 248 hücrede başarısız ve tekil fold 0. Natural Stories `random_slopes` hücreleri kararsız (−14 … +16, ölçek dışı); yorumdan dışlandı, kök neden incelenmedi.

### 5.4 Kalibrasyon (validasyon logitleri)

Kaynak `outputs/temperature/val_logits_calibration.csv`; ayrıntı [wave2-findings.md](wave2-findings.md) §4.1.

| Aile | Aşama | NLL-optimal $T$ | PPL @ $T$ | Base $T_{\text{eq}}$ (alt / üst) |
|---|---|---:|---:|---|
| `olmo2_7b` | Base / SFT / DPO / RLVR | 1.040 / 1.129 / 1.243 / 1.268 | 10.81 / 12.81 / 14.86 / 15.19 | — / 0.75–1.38 / 0.64–1.56 / 0.62–1.59 |
| `olmo3_7b` | Base / SFT / DPO / RLVR | 1.021 / 1.149 / 1.180 / 1.232 | 13.89 / 24.65 / 27.91 / 28.77 | — / 0.58–1.62 / 0.54–1.71 / 0.52–1.75 |

Base $T \approx 1$'de kalibre; optimal $T$ aşamayla monoton büyüyor; optimal $T$'de bile post-trained PPL Base'e dönmüyor. Tüm $T_{\text{eq}}$ kökleri arama aralığında ([0.5, 2.5]); sürekli/ızgara NLL farkı en fazla 0.011 bit.

### 5.5 H3: sıcaklık ölçekleme ve $\Delta_{\text{matched}}$ (OLMo, kesin)

Kaynak `outputs/temperature/matched_delta_results.csv` (24 hücre), $T^*$ ve sınır bayrakları `nested_tstar_results.csv` (32 satır), mekanik matris `h3_matrix_report.md`. Tam tablo: [wave2-findings.md](wave2-findings.md) §4.

**Kuyruk taraması.** Kuyruk öncesi 32 hücrenin 25'i `boundary_hit=high` idi. 25 hücre Modal'da $T$ = 2.6–4.0 ile tarandı (11 Ara 23:51 bitti; A100-80GB; saf çıkarım 0,027 GPU-saat; duvar saati ~10 dk, 8 model yüklemesi dahil; ~0,5 $, A100 2,69 $/sa üzerinden). Nested $T^*$ birleşik ızgarada (0.50–4.0) yeniden hesaplandı; sınır hücresi 25'ten 8'e indi (hepsi OLMo-2 × MECO-EN ve Natural Stories, $T^*$ 3.95–4.0).

- **OLMo-3 GECO: sıcaklıkla giderilemeyen artık.** DPO −0,601 [−0,837; −0,358], RLVR −0,596 [−0,829; −0,352], ikisi de $p$ = 0,0002; $T^*$ ızgara içinde (1,9–2,1). Recovery −0,347 / −0,085. Birincil hipotez yapısal yeniden sıralama; açık alternatif bağlama bağlı (heterojen) kalibrasyon (Tanı A ayırır, P3).
- **SFT nüansı.** OLMo-3 GECO SFT $\Delta_{\text{matched}}$ = −0,247 [−0,451; −0,025], $p$ = 0,024 (Bonferroni geçmez): eşleştirilmiş $T$'de küçük bir SFT kaybı; keşifsel nüans. Recovery −2,09 ($L_1 \approx 0$) yorumlanmaz.
- **OLMo-2 GECO: kayıp kapanıyor.** DPO −0,005 ($p$ = 0,958), RLVR −0,016 ($p$ = 0,865); Recovery 0,970 / 0,921; $T^*$ 2,5 (Base 2,3). SFT +0,185 [0,031; 0,345], $p$ = 0,025: Base'in üstünde, Recovery tanımsız.
- **OLMo-2 Provo:** −0,211 / −0,140 / −0,134 (SFT / DPO / RLVR; $p$ = 0,20–0,48); hüküm yok.
- **OLMo-2 MECO-EN ve Natural Stories:** altı aşama hücresinde $T^*$ ızgara üst ucunda; "alt sınır (ızgara üst ucu 4.0)", hüküm yok.
- **OLMo-3 Provo, MECO-EN, Natural Stories:** hiçbiri anlamlı değil ($p$ ≥ 0,26); ham kayıp yok ya da ≈ 0; Recovery değerleri (ör. 9,04; 1,59; OLMo-2 MECO-EN SFT 11,46) yorumlanmaz.
- **Matris tanıları** (mekanik): 5 "tam geri kazanım" (anlamlı okuması yalnız OLMo-2 GECO DPO/RLVR), 0 "kısmi", 6 "yapısal kayma" (OLMo-3 GECO ×3 anlamlı; OLMo-2 Provo ×3 anlamlı değil), 21 "bozulma yok". Birincil hüküm $\Delta_{\text{matched}}$ testidir.
- **Çoklu karşılaştırma** (betimleyici): Bonferroni 0,05/24 ≈ 0,0021; yalnız OLMo-3 GECO DPO ve RLVR geçiyor. BH-FDR/Holm P1'de.

### 5.6 Önceden kilitli replikasyon (Kilit 1)

Kaynak `outputs/replication/lme_cv/summary_primary.csv` (Tülu × 5 korpus, 20 hücre), `.../olmo_onestop/summary_primary.csv` (8 hücre), `outputs/replication/contrasts/confirmatory_test.csv`. Ayrıntı [wave2-findings.md](wave2-findings.md) §9. 28 hücrenin tümünde `n_failed_folds = 0`; üç kolda `n_dropped_rows = 0`. (`run_lme_cv.py` özet CSV'yi koşu başına baştan yazdığı için iki koşu ayrı `--out-dir`'e yazıldı; Julia `runs` ortak.)

| Kol | $C$ | %95 GA | $p_{\text{Holm}}$ | Göreli kayıp | Sonuç |
|---|---:|---|---:|---:|---|
| (a) OLMo-2 × OneStop | −0,228 | [−0,331; −0,123] | 0,0008 | %8,8 | **replike etti** |
| (b) Olmo-3 × OneStop | −0,137 | [−0,199; −0,075] | 0,0006 | %5,4 | **replike etti** |
| (c) Tülu 3 meta ($k=4$) | −0,331 | [−0,717; +0,055] | 0,072 | yorumlanmaz | **belirsiz** |

- **Kol (c).** Paule–Mandel $\hat\tau^2 = 4{,}9\times10^{-8}$ (sıfır değil); belirsizliğin ana kaynağı Hartung–Knapp $df = 3$. Sabit etki duyarlılık −0,319 [−0,391; −0,247]. "Replike etmedi" ölçütü de sağlanmadı ($\theta_{33} = 0{,}103$); $\text{MDE}_{80} = 0{,}34$. Korpus başına $C$: Provo −0,272, GECO −0,668, MECO-EN −0,099, OneStop −0,241; dördünde yön negatif. MECO-EN'de Tülu Base PPP ≈ 0.
- **H-R2** (ort(DPO, RLVR) − Base): Tülu −0,303 [−0,498; −0,108]; OLMo-2 × OneStop −0,162 [−0,405; +0,108]; Olmo-3 × OneStop +0,068 [−0,243; +0,469]: OneStop'ta SFT'ye göre kayıp var, Base'e göre belirsiz.
- **H-R3** (SFT − Base, TOST): her yerde belirsiz. "SFT nötr" denmez; "SFT'de saptanabilir kayıp yok" denir.
- **2×2 karar:** OneStop Var, Tülu Belirsiz → etki yeni göz takibi korpusuna genelleniyor; farklı ön eğitime genellenmesi belirsiz.
- **Kilit 2 (H3-R): tanımsız.** Tülu meta $\bar L = -C$ GA alt sınırı −0,055 ≤ 0.
- **Natural Stories (SPR), Tülu, keşifsel:** PPP Base 0,985 / SFT 0,889 / DPO 0,898 / RLVR 0,889 ($C \approx +0{,}004$); doğrulayıcı teste girmez.
- Tülu kelime PPL'si (yalnız tanı) aşama boyunca artıyor: GECO 7.5 → 9.4 → 14.7 → 15.6.

### 5.7 Tülu 3 sıcaklık koşusu (betimleyici; H3-R tanımsız)

Kaynak `outputs/replication/temperature/matched_delta_results.csv` (12 hücre), `nested_tstar_results.csv` (16), `teq_equal_ppl_results.csv`, `h3_matrix_report.md`. Tam tablo: [wave2-findings.md](wave2-findings.md) §9.4. Önceden belirtilmiş test değildir. Kuyruk taraması OLMo ile aynı protokol (14 hücre, ~0,5 $); Natural Stories bu koşuya girmedi. $\Delta_{\text{matched}}$ SFT / DPO / RLVR:

- **GECO:** +0,525 ($p$ = 0,0154) / +0,046 ($p$ = 0,845) / +0,049 ($p$ = 0,842); DPO/RLVR Recovery ≈ 1,10. DPO ve RLVR'de Base'e göre fark kalmadı.
- **OneStop:** −0,265 ($p$ = 0,0002) / −0,263 ($p$ = 0,0054) / −0,276 ($p$ = 0,0020). Fark kaldı; $T^*$'de üç aşama birleşiyor (SFT 3,979, DPO 3,980, RLVR 3,967; Base 4,243 ×10⁻³ PPP): fark DPO/RLVR'ye özgü değil, post-training'in tamamı ile Base arasında. Üç hücre aynı Base'i ve 30 kümeyi paylaşır, bağımsız kanıt değil.
- **Provo** (−0,256 / −0,190 / −0,252; en küçük $p$ = 0,055) ve **MECO-EN** (+0,146 / −0,077 / −0,103) anlamsız; MECO-EN dört hücre $T^*$ = 4,0 (alt sınır). $T^*$ aralıkları: Provo 2,9–3,55; GECO 2,3–2,7; OneStop 3,0–3,7.
- Tülu 12 hücre ayrı çoklu-karşılaştırma ailesi; OLMo Bonferroni eşiği (0,0021) uygulansa yalnız OneStop SFT ve RLVR geçer. Recovery SFT'de ve MECO-EN'de kararsız (Provo SFT −30,9; MECO-EN SFT +7,97). $T_{\text{eq}}$ kolları OneStop SFT'de zıt işaretli (−0,114 / +0,350): hükümde kullanılmaz.
- **Referans seçimi.** "Kalibrasyon" hükmü Base referanslı; SFT referansıyla fark $T^*$'de de sürer (Tülu GECO DPO − SFT ≈ −0,479, türetilmiş; OLMo-2 GECO aynı yönde −0,190). $T^*$ 2,3–4,0 olduğundan "kalibrasyon" burada PPP'yi en çok iyileştiren düzleştirme düzeyi, dil modeli kalibrasyonu değil.
- **Hakem saldırı yüzeyi.** Kilit 2 tanımlı olsaydı OneStop $C_{\text{matched}}$ ≈ −0,27 (türetilmiş) eşik $\delta = 0{,}30$'a yakın olur, hipotez aleyhine okunurdu.

### 5.8 Keşifsel ekler ve mekanizma tanıları

**Görev 18 ekleri** (`outputs/extras/`; makalede "sonradan eklenmiş, keşifsel"):
- Nesil kalibrasyonu: GECO'da OLMo-3 − OLMo-2 Base PPP farkı 0,935; OLMo-3 DPO/RLVR kaybı 0,446 / 0,549, yani nesiller arası ilerlemenin yaklaşık yarısı (oran 0,48 / 0,59; yalnız Base farkı ≥ 0,5 olan korpusta yorumlanır, göz takibinde yalnız GECO).
- Birleşik göz takibi meta-tahmini (Provo, GECO, MECO-EN; $k=3$, HK): hiçbir kontrast anlamlı değil (ör. OLMo-2 DPO −0,151, $p$ = .28; OLMo-3 RLVR −0,152, $p$ = .62).
- Base–aşama kelime surprisal korelasyonu GECO'da Pearson $r$ = 0,89–0,95 (`base_stage_correlation.csv`).
- Keşif $\theta_{33}$ = 1,03e-4 nat/gözlem (= 1,52 × SE, SE = 6,77e-5; meta tahmin −1,96e-4; $k=6$).

**Token düzeyi sıra tanısı** (sıfır GPU, betimleyici; `c791494`, `outputs/diagnostics/rank_diagnostics_summary.csv`; 1636 doğrulama konumu, Base'e karşı; sıra istatistikleri global sıcaklığa değişmez, nedensellik sınanmadı):
- Tam sözlük Spearman (ort.): OLMo-2 SFT 0,939 · DPO 0,919 · RLVR 0,917; OLMo-3 0,687 · 0,640 · 0,656.
- Kendall (Base top-1000): OLMo-2 0,588 / 0,536 / 0,530; OLMo-3 0,431 / 0,403 / 0,402.
- Top-10 örtüşme: OLMo-2 0,756 / 0,701 / 0,695; OLMo-3 0,642 / 0,605 / 0,603. Top-1 değişen konum: OLMo-2 %25,4 / %31,9 / %31,9; OLMo-3 %36,0 / %39,6 / %40,3. Hedef token sırasındaki mutlak değişim: ortalama 157–188, medyan 0–1.
- Entropi tersilleri (Base $H(P)$): top-1 değişimi düşük-$H$'de %6–15, yüksek-$H$'de %42–64; top-10 örtüşme en düşük yüksek tersilde. OLMo-3 tam sözlük Spearman tersiller arasında düşmüyor (~0,64–0,68).
- Okuma: OLMo-3'te yeniden sıralama belirgin büyük (yapısal artık çerçevesiyle tutarlı); aile içinde SFT < DPO ≈ RLVR; yeniden sıralama yüksek belirsizlikli bağlamlarda yoğunlaşıyor (bağlama bağlı kalibrasyonu dışlamıyor). Sınırlar: yalnız 1636 konum; float16 logit eşitlikleri düşük-$H$ top-1 oranını şişirebilir; OLMo-3'te sıralamanın büyük kısmı SFT'de, ama PPP kaybı SFT'de yok, yani sıra değişimi tek başına kaybı açıklamıyor. "Top-k SFT'de korunuyor, DPO'da kırılıyor" deseni görünmüyor.

**Wave pre-3'te kalan tanılar:** Tanı A (entropi dilimli $T^*$; tasarım ve veriden önce yazılmış yorum kuralı tek kaynak olarak [research-plan.md](../research-plan.md) §2.2 P3) ve Tanı B (Base top-50/top-100 içinde Spearman/Kendall, P4).

### 5.9 Dilbilimsel anotasyon ve yapı analizi

| Korpus | Kelime | Geçerli | `align_ok_rate` | p75 bağımlılık uzunluğu | Garden-path |
|---|---:|---:|---:|---:|---:|
| `provo` | 2,743 | 2,732 | 1.0 | 3 | 0 |
| `geco` | 56,410 | 55,880 | 1.0 | 2 | 0 |
| `meco_en` | 2,108 | 2,102 | 1.0 | 2 | 0 |
| `natural_stories` | 10,256 | 10,256 | 1.0 | 3 | 1,108 |

Gold UD uyumu Spearman ρ = 0,709 (eşik geçildi); Pearson r = 0,683 yalnız raporlanır. Anotasyon hazır; yapı analizinin kendisi (sıklık çeyrekleri, bağlam entropisi, sözdizimsel zorluk alt kümeleri) henüz koşulmadı (P2).

---

## 6. Bilimsel Sentez

**Söyleyebildiklerimiz.**
1. **Etki aşamaya özgü.** Taklit öğrenmesi (SFT) birincil testte saptanabilir kayıp üretmiyor, tercih/ödül optimizasyonu (DPO, RLVR) üretiyor. "Instruct modeller daha kötü okur modelidir" genellemesi aşama koşuluna bağlanıyor.
2. **Kaymanın büyüklüğü değil türü belirleyici.** En büyük surprisal kayması (OLMo-3 SFT) PPP kaybı üretmiyor; PPP afin değişmez olduğundan önemli olan göreli profil.
3. **PPL ile PPP ayrışıyor.** PPL 1,5–2,5 kat artarken PPP en fazla ≈ %18 düşüyor; Oh & Schuler'in (TACL 2023) ön eğitim bulgusunu tamamlıyor.
4. **Etki erken göz hareketi ölçütlerinde**: `first_pass`, `total` ve atlamada var, `go_past`'te yok (sınanmamış yorum: erken sözcüksel öngörü sinyali bozuluyor).
5. **Genelleme**: önceden kilitli testte iki OneStop kolu replike etti; etki yeni bir göz takibi korpusuna taşınıyor.
6. **Mekanizma aileye bağlı**: OLMo-2 GECO'da kayıp eşleştirilmiş sıcaklıkla kapanıyor, OLMo-3 GECO'da kapanmıyor.

**Söyleyemediklerimiz (güvenli dil).**
- **SFT nötr değil, "saptanabilir kayıp yok"**: TOST her yerde belirsiz; OLMo-3 GECO'da eşleştirilmiş-$T$ SFT kaybı (−0,247, $p$ = 0,024) keşifsel nüans.
- **Ön eğitim genellemesi açık**: Tülu 3 kolu belirsiz (aynı yönde, düşük güç); iddia "OLMo ailelerinde ve yeni bir korpusta".
- **H3-R tanımsız**: Tülu sıcaklık sonuçları betimleyici. Güvenli ifade: *Tülu'da aşama başına sıcaklık eşlenince GECO'da Base'e göre fark kalmadı; OneStop'ta kaldı.* "Tülu OLMo-2 gibi kalibrasyon" ve "reçete hipotezi destekleniyor" denmez.
- **OneStop artığı ayrılamıyor**: Tülu'da OneStop'ta kalan farkın Llama'ya mı korpusa mı özgü olduğu bilinmiyor (P10 ayırır).
- **Referans sorunu**: H1 birincil kontrastı SFT referanslı, H3 "kalibrasyon" hükmü Base referanslı; SFT referansıyla fark $T^*$'de de sürer (P1 SFT-referanslı keşifsel ek).
- **Mekanizma tek korpus (GECO)** ve keşifsel; SPR'de etki yok (modalite bulgusu); etki küçük.

---

## 7. Makale Planı (CogSci 2027)

- **Başlık (karar):** *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*. SFT karşılaştırması metinde, yalnız birincil $T=1$ testi için "saptanabilir kayıp yok".
- **Kapsam.** Keşif (OLMo-2/3 × 4 korpus) + önceden kilitli replikasyon (üç kolun ikisi replike etti, üçüncüsü aynı yönde belirsiz). İddia göz takibine sınırlı; mekanizma (H3) kısa, "keşifsel" paragraf. CogSci için yeni GPU işi gerekmiyor. TACL için: daha fazla aile/ölçek, Tülu için daha çok korpus, mekanizma testinin genişletilmesi.
- **Çerçeve.** Bilişsel mekanizma önde (surprisal kuramı, beklenti temelli erken öngörü); "LLM benchmark" dili yok; ayrıntı tablolar anonim ek materyalde. Tarz: bilişsel bilim ampirik çalışması, ML ayrıntısı ekte, ön kayıtlı replikasyon güvenilirlik kalkanı.
- **Tülu kolu sunumu.** Ana metinde kilitli HK hükmü ("belirsiz") + 4 korpus forest plot + aynı cümlede FE ("Kilit 1'de önceden belirtilmiş duyarlılık, hükmü değiştirmez"). Tülu sıcaklık sonuçları ana metinde 1–2 cümle, 12 hücreli tablo ekte.
- **Biçim.** LaTeX, CogSci şablonu (resmi stil dosyasını F koyar); derleme yerel texlive + latexmk (kuruldu, deneme derlemesiyle doğrulandı). CogSci kuralları (resmi Submissions/FAQ'tan doğrulandı; [arşivlenmiş plan](../archive/2026-12-12-research-plan-pre-restructure.md) §7.2): ekler 6 sayfaya dahil (yalnız kaynakça muaf), AI beyanı ayrı bölümde ve sayfa dışı, PCS hesabı son tarihten 2 hafta önce.
- **Sayfa iskeleti.**

| Sayfa | İçerik |
|---|---|
| 1 | Motivasyon, boşluk, H1–H3, katkı |
| 2 | Keşif + replikasyon tasarımı, korpuslar, PPP protokolü, birincil test |
| 3 | Keşif sonuçları, PPL–PPP ayrışması, nesil kalibrasyonu, meta-tahmin, Base sinyali–kayıp figürü |
| 4 | Sağlamlık, `go_past` kısa paragraf, atlama, replikasyon sonucu |
| 5 | Mekanizma: H3 (toplamsal ayrıştırma), Base–aşama korelasyonu, yer kalırsa yapı analizi |
| 6 | Bilişsel çıkarım, sınırlılıklar |

- **Ek çıktı kimliği cümlesi** (yöntem/sınırlılık; [special-token-mass-research.md](special-token-mass-research.md) §7): "Tülu 3 SFT/DPO/RLVR checkpoint'leri çıktı katmanında Base'e göre sekiz ek id taşır (biri `<pad>`, yedisi 8'in katına dolgu); bu id'lerin softmax kütlesi token başına ortalama ≈4×10⁻⁶ (en fazla 3.6×10⁻⁴) olduğundan, yeniden normalizasyonun surprisal'ı en çok 3.6×10⁻⁴ nat değiştireceği ve bunun TOST sınırının ≈%1'inden az olduğu hesaplanmış, bu nedenle tam softmax kullanılmıştır."
- **Dundee sınırlılık cümlesi.** Dundee'ye erişim olmadığı için açık korpuslar kullanıldı; OneStop'taki önceden kilitli replikasyon bunu telafi eder.

**Hakem riskleri (altı risk; [wave2-findings.md](wave2-findings.md) §8.4).**
1. **"Not Instruction Tuning" iddiası fazla güçlü** → başlık kararıyla çözüldü; SFT için yalnız "saptanabilir kayıp yok".
2. **Etki küçük** ($C$ = −0,137 … −0,331; OneStop %5,4 ve %8,8; keşifte GECO −0,16 … −0,55) → göreli yüzde ve ön kayıtla savunulur.
3. **Ön eğitim genellemesi açık** → iddia "OLMo ailelerinde ve yeni bir korpusta".
4. **Göz takibiyle sınırlı** → SPR null'ı modalite bulgusu olarak sunulur.
5. **Mekanizma tek korpus (GECO)** → kısa, "keşifsel" paragraf; H3-R tanımsız; Tülu sıcaklık betimleyici.
6. **Referans seçimi** (H3 Base, H1 SFT referanslı) → SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek (P1; makalede ekte).

**Takvim.** Wave pre-3 ve Wave 3 tarihleri erkene çekildi, kesin tarihler F'de. Kapı 3 (eski tarih 25 Oca; gerekirse 1 Mart 2027 TACL moduna geçiş). Yükleme 30–31 Oca; teslim 1 Şubat 2027 (UTC-11) değişmez. Geçmiş: 10 Ara Görev 11–14 ve 18; 11 Ara replikasyon çıkarımı; 12 Ara replikasyon LME/CV, doğrulayıcı test, Tülu sıcaklık ve Wave 2 kapanışı.

**Kayıt için (karar değil).** Alternatif başlık adayları: *Preference Optimization, Not Imitation, Makes Language Model Surprisal Less Predictive of Human Reading*; *Where Does Post-Training Break the Link Between LLM Surprisal and Reading Times? A Stage-Wise Analysis*. Sonraki makale (kaybı düzelten müdahale): [paper2-mitigation-plan.md](paper2-mitigation-plan.md).

---

## 8. Kararlar Günlüğü (birikimli)

Karar sahibi aksi yazılmadıkça F. Sonradan değişen kararlar **geçersiz kılındı** diye işaretli; yerine geçen satır aynı tabloda.

| Tarih | Karar | Gerekçe |
|---|---|---|
| 2026-12-09 | WP1.4: `--prompt-mode raw`, tek BOS; `minimal_chat` yalnız Provo duyarlılığı | Sohbet şablonu OLMo-3'te ilk kelimelerde +2.84 bit kayma yaratıyor |
| 2026-12-10 | MECO-EN `rt_go_past <= 0` → `NaN` (`go_past` ikincil ölçüt) | Ham veride %38.6 `0.0` kodlaması var |
| 2026-12-10 | LME, durumsuz Julia `MixedModels.jl` batch worker'ında (`subprocess` + Arrow IPC); `juliacall` elendi | Süreç içi köprü `torch`/`spacy`/OpenBLAS ile thread ve GC çakışması riski taşıyor, test izolasyonunu bozuyor |
| 2026-12-10 | Ağır CPU işleri sırayla, 8 çekirdekle (`taskset`) koşuyor | Paralel iki Julia süreci 15 GB'lık WSL'yi çökertti |
| 2026-12-10 | Gold UD kapısı ($r \ge 0.70$) **Spearman ρ** ile; ρ = 0.709 geçti, Pearson r = 0.683 yalnız raporlanır | Bağımlılık uzunluğu çarpık, ayrık bir sayım; Pearson'ı UD (içerik başlı) ile Clear (işlev başlı) şema farkı düşürüyor |
| 2026-12-10 | Dundee'siz devam: CogSci 2027 dört korpusla | Dundee erişimi zamanında gelmedi; adaptör hazır |
| 2026-12-10 | Ana iddia **göz takibine** sınırlı; Natural Stories (SPR) null'ı ayrı raporlanır | Kayıp yalnız göz takibinde anlamlı |
| 2026-12-10 | `go_past` ayrışması CogSci'de kısa paragraf + tablo satırı; derin yorum TACL'ye | 6 sayfa bütçesi; tek korpusa dayanan ikincil bulgu |
| 2026-12-10 | Atlama (`skipped_glmm`) ana metinde destekleyici ikinci kanıt hattı | Okuma süresinden bağımsız; etki küçük olduğu için ana bulgu yapılmaz |
| 2026-12-10 | Tüm çerçeve kararları CogSci 2027 uyumlu: bilişsel mekanizma önde, benchmark dili yok, 6 sayfa, ayrıntı tablolar anonim ekte | CogSci triage riski (WP7.1) |
| 2026-12-10 | ~~Başlık adayı: *Preference and Reward Optimization, Not Instruction Tuning, Weakens Surprisal's Fit to Eye Movements*~~ **geçersiz kılındı** (2026-12-12 başlık kararı) | Eski "Less Humanlike Readers" fazla genel |
| 2026-12-10 | Keşif + önceden belirlenmiş replikasyon: Tülu 3 8B + OneStop | Tek korpus ve "yalnız OLMo" zayıflıkları; CELER (LDC lisansı) ve UCL (bağlamsız cümle, düşük güç) elendi |
| 2026-12-10 | Tülu 3 "kontrollü tasarım"; reçete bağımsızlığı iddia edilmez | OLMo-2/3 SFT karışımları Tülu 3 verisinden yararlanıyor |
| 2026-12-10 | Birincil doğrulayıcı test: aile başına ort(DPO, RLVR) − SFT, göz takibi birleşik, Holm; 24 hücre keşifsel BH-FDR | H2'yi doğrudan test eder; çoklu karşılaştırma yükünü azaltır |
| 2026-12-10 | Mevcut veriyle ek analizler (meta-tahmin, Base sinyali–kayıp, nesil kalibrasyonu, ardışık kontrast + Base–aşama $r/\rho$; keşifsel) | "Etki küçük", "istisnalar" ve mekanizma itirazlarına yeni fit'siz cevap |
| 2026-12-10 | Wave 2 kapsamı genişletildi (Görev 11–19); replikasyon çıktıları `outputs/replication/`; OneStop yalnız `onestop_*` + `replication_manifest.json`; `--family all` yalnız keşif aileleri | Wave 2 erken bitti; `prepare_all_corpora` manifest ve `validation_subset`'i yeniden yazıyor |
| 2026-12-10 | Replikasyon kilidi **iki aşamalı** (Kilit 1 şimdi, Kilit 2 H3 sonrası; ikisi de replikasyon PPP'sinden önce). "H3'ten sonra tek kilit" **geçersiz kılındı** | Erken kilit "H3'e bakıp çerçeve ayarlandı" şüphesini kaldırır |
| 2026-12-10 | Doğrulayıcı test yalnız görülmemiş hücrelerde; iki yönlü α = .05; Holm; SFT − Base TOST (mutlak sınır 0.13) | Keşif verisini havuza katmak çifte kullanım olur; tek yönlü p'ye hakem şüphesi |
| 2026-12-10 | OneStop: Ordinary Reading, ilk okuma; küme birimi makale; zorluk sabit etki; alt örnekleme yok | Paralel sürümler paragraf düzeyinde gruplanırsa CV sızıntısı |
| 2026-12-10 | Kilit 1 son hali (`a7fce07`): üç sonuçlu karar, Paule–Mandel + HK ($q^*$), mutlak TOST sınırı, kod hash'iyle dondurma | DL az çalışmada anti-konservatif; anlamsız sonuç "başarısız replikasyon" sayılmamalı |
| 2026-12-10 | OneStop anahtarı `b<batch>a<article_id>` (30 makale); 123 okuma (%1,3) dışlanır | `article_id` yalnız batch içinde tekil |
| 2026-12-10 | Tülu ek çıktı kimlikleri: ölçüt ortalama kütle; yeniden normalizasyon yok | Ortalama kütle eşiğin altında |
| 2026-12-11 | Keşif $\theta_{33}$ = 1.03e-4 (Kilit 1'e işlendi, `eeedf9e`) | Eşik replikasyon verisine bakmadan |
| 2026-12-11 | Ek çıktı kimlikleri: tam softmax korunur; kütle ve üst sınır makalede tek cümle; maskeli yeniden koşu (~1 GPU-saat) yalnız hakem isterse | Etki ≤ 3.6e-4 nat; [special-token-mass-research.md](special-token-mass-research.md) |
| 2026-12-11 | H3 birincil ölçüt $\Delta_{\text{matched}}$ + $\text{Recovery}_{\text{matched}}$; eski Recovery (payda Base $T{=}1$) **geçersiz kılındı**, yalnız teknik ekte; eşleştirilmiş test eklenir (sıfır GPU) | Base kendi $T^*$'ında da kazanıyor; eski payda Recovery'yi abartır |
| 2026-12-11 | Kuyruk taraması: sınır hücreleri sabit üst sınırda (4.0) tam taranır; taban etkili MECO-EN'de sınır sonsuza uzatılmaz; onaysız GPU/Modal işi başlamaz | Sonsuz uzatma taban etkisinde anlamsız |
| 2026-12-11 | OLMo-3 artığı: çerçeve "sıcaklıkla giderilemeyen artık"; birincil hipotez yapısal yeniden sıralama, alternatif bağlama bağlı kalibrasyon; sıfır-GPU sıra tanısı (bitti, `c791494`, §5.8). Tartışma notu (açık hipotez): OLMo-3 DPO tamamen off-policy / delta öğrenme (Qwen3-32B vs Qwen3-0.6B, 16K), OLMo-2 DPO on-policy + karma (2048) ([dpo-rerun-research.md](dpo-rerun-research.md)) | Hipotez ayrımı, hüküm değil |
| 2026-12-11 | ~~Kilit 2 kuyruk taraması ve H3 birleştirmesi bitmeden commit edilmez~~ tamamlandı: Kilit 2 12 Ara'da kilitlendi | — |
| 2026-12-11 | Görev 19 ve final review'dan sonra `main`'e PR; merge F'nin (PR #1, `038d14d` ile birleşti) | — |
| 2026-12-11 | Yan işler bu dalda düzeltildi: Julia cache anahtarı worker betiği ve ortam hash'ine bağlandı (`6fcf4fa`); $T_{\text{eq}}$ kök kenar durumu: aynı taraftaki iki kökte 1.00'a en yakın kök (`bbe1e71`) | Eski önbellek sonucu ve NaN kök riski |
| 2026-12-11 | Bu doküman `cumulative-findings.md` yerine `project-status.md` oldu | Kapsam "proje ne durumda" |
| 2026-12-11 | Makale 2 (yöntem): 8×H100 tam-parametre 7B–8B DPO ($340–$690/koşu) bütçe dışı, iptal; tek GPU; üç aile birlikte; kombinasyon B > C > A; mekan ön testlerden sonra | Düşük bütçe; [paper2-mitigation-plan.md](paper2-mitigation-plan.md) |
| 2026-12-12 | Kilit 2 (H3-R) kilitlendi (`b4e3dab`) | Replikasyon analizinden önce |
| 2026-12-12 | $\text{Recovery}_{\text{matched}}$ tanımı onaylandı (betimleyici) | Hüküm testten gelir |
| 2026-12-12 | Kuyruk 5.0'a uzatılmaz; OLMo-2 sekiz sınır hücresi "alt sınır (ızgara üst ucu 4.0)"; hakem isterse v1.x | H1 kaybı yok, H3/Kilit 2 hükmü değişmez |
| 2026-12-12 | Başlık: *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements* | SFT nötrlüğü TOST'ta gösterilemedi; OLMo-3 GECO SFT $\Delta_{\text{matched}}$ −0,247 |
| 2026-12-12 | "SFT'de saptanabilir kayıp yok" yalnız birincil $T=1$ testi için; eşleştirilmiş-$T$ OLMo-3 GECO SFT kaybı keşifsel nüans | Dış danışma önerisi, kabul |
| 2026-12-12 | Tülu sunumu: kilitli HK hükmü + 4 korpus forest plot + aynı cümlede FE | FE Kilit 1'de önceden belirtilmiş; "FE planlanmamış" itirazı kabul edilmedi. Tülu belirsizliğinin kaynağı HK $df=3$ ($\hat\tau^2$ sıfır değil) |
| 2026-12-12 | Hakem riskleri makalede açıkça ele alınır: önce beş, Tülu H3 sonrası altıncı (referans seçimi) eklendi | [wave2-findings.md](wave2-findings.md) §8.4 |
| 2026-12-12 | Faz yapısı: Wave 2 kapanışı → Wave pre-3 → Wave 3 → v1.x; tarihler erkene çekildi, kesin tarihler F'de | Yazım sırasında yeni analiz gerekmesin |
| 2026-12-12 | Tanı A (entropi dilimli $T^*$; dilim sınırları fold içi; Base'e de aynı dilimli $T^*$) ve Tanı B (top-k sıra tutarlılığı) kabul; Wave pre-3'e (P3, P4) | Dış danışma önerisi; tasarım tek kaynak [research-plan.md](../research-plan.md) §2.2 P3 |
| 2026-12-12 | LaTeX derlemesi yerel texlive + latexmk | Kuruldu, doğrulandı |
| 2026-12-12 | Özel token maskeleme + yeniden koşu yapılmaz; sınırlılık notu; hakem isterse v1.x | Etki ihmal edilebilir |
| 2026-12-12 | Makale 2 kapsamı **3A** (tek kayıp + bileşen ablasyonu, 1B pilotla doğrulanır); **3B** (teşhis → iki reçete) saklı alternatif | [paper2-mitigation-plan.md](paper2-mitigation-plan.md) §12 |
| 2026-12-12 | Tülu H3 sonuçları betimleyici; yorum dili "GECO'da fark kalmadı, OneStop'ta kaldı"; sunum ana metinde 1–2 cümle, tablo ekte | OneStop'ta fark kalıyor; üç OneStop hücresi bağımsız değil |
| 2026-12-12 | Tülu MECO-EN sınır hücreleri kuyruksuz "alt sınır (ızgara üst ucu 4.0)" (P8 kalemi kapandı) | OLMo kararıyla tutarlı |
| 2026-12-12 | Çoklu karşılaştırma: keşif 24 ve Tülu 12 hücre ayrı aile (P1) | Havuzlama aileye bağlı sonucu bulandırır |
| 2026-12-12 | SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek (P1/P3) | Altıncı hakem riski |
| 2026-12-12 | OLMo-2/3 × OneStop sıcaklık koşusu Wave pre-3'te (P10; yerel ~2–3 saat, GPU yok) | "Llama'ya mı korpusa mı özgü" ayrılamıyor |
| 2026-12-12 | Dundee için beklenmez; Makale 1'de tek cümle; erişim gelirse v1.x/TACL'de ek sağlamlık | 10 Ara kararının teyidi |
| 2026-12-12 | OneStop `go_past` erken/geç ayrışması v1.x/TACL'ye (`run_lme_cv.py`'ye varyant filtresi gerektirir) | CogSci kapsamı dışı |
| 2026-12-12 | Abstract'ta "SFT'de kayıp yok" iki OLMo ailesiyle sınırlanır; Tülu OneStop SFT artığı sınırlılıkta yazılır (geçici; P10/P1 sonrası yeniden bakılır) | Artık betimleyici ve önceden belirtilmemiş; abstract'a taşımak zayıf kanıtı öne çıkarır | F, 12 Ara |
| 2026-12-12 | Metin örnekleri + göreli etki büyüklüğü (kayıp/Base PPP) P11 olarak pre-3'te; kanıt gücünü artırma (korpus, aile/ölçek, güç hesaplı yeni replikasyon) v1.x/TACL'de | "Küçük etki" hakem itirazını erken karşılamak; Tülu gücü k=4 | F, 12 Ara |
| 2026-12-12 | GPU bütçe tavanı ~$100–200 (köprü/Makale 2 dahil) | F'nin kişisel bütçe sınırı | F, 12 Ara |
| 2026-12-12 | **TACL uzun versiyonu = Makale 1 + F1-T1 + F1-T2 + F1-T3** (F1-T3 yalnız ön bulgu); **Makale 2 tam hâli (F1-M2a/F1-M2b) gelecek makale**, yalnız burs/kredi bulunursa | F1-T1–F1-T3 tek başına yeni makale olmaz (yenilik zayıf, müdahale yalnız 1B); Makale 1'i güçlendirir ve ~$12–75'e sığar | F, 12 Ara |
| 2026-12-12 | 9 aylık kural kaynaktan doğrulandı; önerilen sıra CogSci → (isteğe bağlı) arXiv → TACL (ayın 1'i) → gerekirse ARR/EMNLP; TACL'e kadar ARR'ye gönderilmez. Kararlar F'nin: arXiv zamanı, TACL ayı, editörlere yazılı onay | Birincil kaynak taraması ([tacl-venue-rules.md](tacl-venue-rules.md)); CogSci→TACL için yazılı onay önerilir, yüzde/yenilik eşiği bulunamadı | F, 12 Ara |
| 2026-12-12 | Düşük güven + yüksek maliyetli köprüler elendi: **F5** (GRPO), **F1-M2b** (tam-parametre DPO), **F3**'ün GRPO aşaması. Kalan: F1-T1/T2/T3 (TACL), F3 profilleme, F4 (E'ye bağlı), F1-M2a (yalnız burs). Yayın sırası onaylandı: CogSci → (arXiv) → TACL → (ARR/EMNLP) | GPU tavanı ~$100–200; elenenlerin maliyeti tavanı aşıyor, güven düşük | F, 12 Ara |
| 2026-12-12 | Gündem: F5 dosyadan silindi; **F3 kapsamı H1+H2'ye daraltıldı** (GRPO'lu H3 ertelendi); **F4** tarihsiz "ileride", ulaşılırsa E dahil olur (CMCL 2027 bağı kaldırıldı) | GPU tavanı; F4'ün F1 teslimiyle çakışması | F, 12 Ara |
| 2026-12-12 | F3 GRPO'suz yeniden kuruldu (önceki "H1+H2'ye daralt" kararının yerine): **H2 Goodhart ana katkı** (best-of-N baskısı, N–ödül eğrisi), **H3-lite** (gelişimsel profil ödülü; BoN + ≤3B küçük DPO, yerelde), H1 zemin. Fikir gündemi yeniden yazıldı (~250 satır; F-kodları, durum/GPU/süre, mekan uyumu fikirlerin içinde, renk lejantı) | Rudenko vd. 2026 çakışması ve GRPO bütçe dışı; özgün katkı korunur | F, 12 Ara |

---

## 9. Açık Sorular, Riskler ve Ertelenen İşler

### 9.1 Açık bilimsel sorular

1. **OLMo-3 artığı yapısal mı, bağlama bağlı kalibrasyon mu?** Sıra tanısı tutarlı ama nedensel değil (§5.8). Tanı A (P3) ve Tanı B (P4) ayırır.
2. **Tülu OneStop farkı Llama'ya mı korpusa mı özgü?** P10 ayırır; betimleyici, Kilit 2'yi değiştirmez.
3. **Referans seçimi** (H3 Base, H1 SFT referanslı): P1 SFT-referanslı ek.
4. **Provo/OLMo-3 ters yönü** gerçek bir aile × korpus etkileşimi mi? (fold kaldıraç analizi + farkların farkı bootstrap GA; v1.x)
5. **`go_past` ayrışmasının** (erken/geç ölçüt) psikodilbilimsel anlamı.
6. **SPR null'ı** modaliteye mi metin türüne mi bağlı?
7. **Kayıp büyüklüğü ile Wave 1 aşırı güven açığı** ilişkili mi? (benzer açıkta zıt PPP farkları görülüyor)
8. **Natural Stories `random_slopes` kararsızlığının** kök nedeni.
9. **Gelecek iş:** DPO adımını SFT checkpoint'inden kayıp-koruyucu terimle yeniden koşma (Makale 2; CogSci kapsamı dışı; GPU/Modal işi F onayıyla). Kaynaklar: [dpo-rerun-research.md](dpo-rerun-research.md), [paper2-mitigation-plan.md](paper2-mitigation-plan.md).

### 9.2 Riskler

- **Tek korpus bağımlılığı.** Keşif birincil testinde anlamlılık GECO'ya dayanıyor; OneStop replikasyonu iki OLMo kolunda tekrarladı, Tülu kolu belirsiz.
- **Çoklu karşılaştırma.** `olmo2_7b` GECO kaybının ($p$ = .011–.027) BH-FDR/Holm sonrası durumu belirsiz (P1).
- **$T^*$ sınır hücreleri alt sınır.** OLMo-2 sekiz ve Tülu MECO-EN dört hücre; hakem kuyruk isteyebilir (v1.x).
- **CMCL 2027.** Çağrı ilan edilmedi (10 Ara itibarıyla); Ocak 2027'de yeniden kontrol.
- **Lisans ve BOS (kapandı, kayıt için).** Llama 3.1 gated lisansı onaylandı; aile başına BOS ayarı `CLAUDE.md` değişmezine işlendi; OLMo'daki `100257` kilidi değişmedi.

### 9.3 Ertelenen küçük işler (kod, öncelik düşük)

Wave 2 görev incelemelerinde çıkan, bloklamayan ve ertelenen bulgular (SDD defteri kapanışta silineceği için buraya taşındı). Hepsi açıktır; sonuçları etkilemez, Wave pre-3 sırasında dokunulan modüllerde fırsatla ele alınır. Yeni sıralı kod işi gerektirmez.

| Görev | dosya:satır | Bulgu | Durum |
|---|---|---|---|
| 1 | `julia_env/Manifest.toml:3,506,867` | `julia_version = "1.13.4"` ve 1.13.0 stdlib'leri sabitli, oysa `Project.toml` `julia = "1.11"` diyor; son incelemede izlenmeye devam mı, `.gitignore` mı karar verilecek. | ertelendi |
| 2 | `lme_cv.py:257-272` | `_resolve_word_lexical_features` birleştirme/sıralamadan önce `rt_lex`'i tekilleştirebilir. | ertelendi |
| 2 | `lme_cv.py:608-611` | Birleştirme anahtarı simetrik nullable `"Int32"`'ye çevrilmeli. | ertelendi |
| 2 | `test_lme_cv.py:1182-1188` | `target_type="skipped"` altında yüksek-RT satırının korunduğu doğrulanmalı. | ertelendi |
| 3 | `lme_cv.py:1` | Modül docstring'i Bölüm 2/3 fonksiyonlarını da kapsamalı. | ertelendi |
| 3 | `lme_cv.py:793` | `_WIN_USER_PATH_RE`'ye `re.IGNORECASE` eklenmeli. | ertelendi |
| 4 | `lme_cv.py:1297-1298` | `_frame_to_arrow_bytes` nullable pandas tamsayısındaki `pd.NA`'yı işlemeli. | ertelendi |
| 4 | `test_julia_integration.py:119-123` | `M1_rs` için `subject_id_z_surp_sd` / `aggregate_comparison` de doğrulanmalı. | ertelendi |
| 5 | `scripts/run_lme_cv.py:738-742` | `--corpora` değerleri tekilleştirilmeli. | ertelendi |
| 5 | `scripts/run_lme_cv.py:434-571` | Kat geçerliliği süzgeci ortak yardımcıya çıkarılmalı. | ertelendi |
| 5 | `scripts/run_lme_cv.py:808` | `primary_cells` yalnız `provo` `{base, rlvr}` için önbelleğe alınmalı (GECO'da bellek tasarrufu). | ertelendi |
| 6 | `modal_runner.py:501-507` | `run_modal_tail_scan`'de `normalized_grid` sonlu/pozitif ve yinelenen hedefler doğrulanmalı. | ertelendi |
| 6 | `test_colab_runner.py:1568-1771` | Kenar durumlar eklenmeli: `targets=[]`, `force=True`, geçersiz `side`, eksik `t_grid`. | ertelendi |
| 7 | `temperature.py:804-824` | `mean_nll_bits`, `mean_nll_bits_batch`'e devredilmeli. | ertelendi |
| 7 | `temperature.py:1074-1075` | `build_val_logits_calibration_rows`'ta `.npz` iki kez yükleniyor. | ertelendi |
| 7 | `temperature.py:1198-1203,670-675` | Yinelenen `row_uid` ve boş `tstar_by_fold` için koruma eklenmeli. | ertelendi |
| 8 | `scripts/run_temperature.py:402` | Özel `temp_mod._extract_available_temps` çağrılıyor. | ertelendi |
| 8 | `scripts/run_temperature.py:73-82` | `_write_text_atomic` kopyası. | ertelendi |
| 8 | `scripts/run_temperature.py:487-508` | `base` yalnız `teq_*_base` için hedeflense bile iç içe CV yeniden koşuyor. | ertelendi |
| 9 | `linguistics.py:803-824` | Tam önek sayfa eşleşmesinde `best_prefix_score = 1.0` atanmalı. | ertelendi |
| 9 | `linguistics.py:674-699` | `.conllu` yedek yolu tek yazım uyuşmazlığında takılıyor. | ertelendi |
| 9 | `prepare_linguistics.py:263-348` | Alt küme `--corpora` koşusu tam özet/manifest'in üzerine yazıyor (Görev 10 dört korpusu tek çağrıda koşmalı). | ertelendi |
| 9 | `prepare_linguistics.py` (satır belirtilmemiş) | Yinelenen `_write_text_atomic`. | ertelendi |
| 12 | `contrasts.py` (satır belirtilmemiş) | `sft_tost` korpus başına birleştirilmiş dize. | ertelendi |
| 12 | `contrasts.py` (satır belirtilmemiş) | `_pm_tau2` ikiye katlama döngüsünde `max_iter` yok. | ertelendi |
| 12 | `contrasts.py` (satır belirtilmemiş) | `arm_outcome` içinde `est == 0` kenar durumu. | ertelendi |
| 12 | `contrasts.py` (satır belirtilmemiş) | `base_ppp` None iken `contrast_stats` `rel_to_base` NaN dönüyor. | ertelendi |
| 12 | `contrasts.py` (satır belirtilmemiş) | `discovery_estimate` CSV'sinde NaN boşlukları. | ertelendi |
| 13 | `diagnostics` | `family_styles` içinde `tulu3_8b` yok (yedek stil kullanılıyor). | ertelendi |
| 13 | `families_from_cli` | `type: ignore`. | ertelendi |
| 13 | test dosyası | Fazladan boş satırlar. | ertelendi |
| 14 | `run_temperature` | Yardım metni. | ertelendi |
| 14 | `prepare_corpora` / `prepare_linguistics` | Korpus demetlerinde `onestop` yok (gerekmiyor: OneStop `prepare_replication_corpus` ile kuruluyor). | ertelendi |
| 14 | LME fixture | Yalnız-fixture kırmızı faz atlandı. | ertelendi |
| 18 | fixture `provo` | Eşik kenarında boşluk (0,468e-3). | ertelendi |
| 18 | `MIN_GAP` yorumu | Gerekçe yorumunun ifadesi gevşek (0,5 ile 0,55e-3). | ertelendi |
| B | test | Gerçek `_worker_sha256` bağlantısı için test yok (bayt düzenleme / `<missing>` işareti). | ertelendi |
| B | uyarı sırası | Eski-biçim uyarısı obs/results SHA denetimlerinden önce tetikleniyor. | ertelendi |
| B | `julia_env/fit_lme.jl` | Yol türetimi kopyalanmış. | ertelendi |

Listede **olmayanlar** (bilerek):
- Final review düzeltmeleri **yapıldı**: `run_lme_cv.py` özet CSV'sinin önceki koşularla birleştirilmesi (`353c663`), kuyruk taraması satırında kuyruk çalışma dizini yoksa hata (`9a80efe`), `run_temperature.py`'nin `matched_delta_results.csv` yazması ve H3 raporuna geçirmesi (`b1703d6`).
- `temperature.py`'de "alt sınır" etiketi ızgaranın yüksek ucunda da yazılır: **bilerek** (kazanç PPP için alt sınırdır, $T^*$ hangi uçta olursa olsun); değiştirilmez.
- Scratchpad brifingi (`f1-proje-durumu.md`) güncellenmedi: scratchpad oturumlar arası silinebilir, git-dışı iş günlüğü onun yerini aldı.

---

## 10. Diğer Notların Haritası

| Not | Ne içerir | Ne zaman gerekir | Durum ve bağlı kararlar |
|---|---|---|---|
| [wave1-findings.md](wave1-findings.md) | Wave 1 bilimsel özeti: PPL/$H(P)$ tabloları, aşırı güven açığı, OLMo-2/3 farkı, korpus profilleri, veri denetimi (spike/temizlik), H1–H3 ön sinyalleri | Yöntem bölümünde veri pürüzleri, PPL–PPP ayrışması ve Wave 1 sayıları yazılırken | Kalıcı ve kesin. MECO-EN `go_past` → `NaN` kararı buna dayanır |
| [wave2-findings.md](wave2-findings.md) | Wave 2'nin tam bilimsel kaydı: H1/H2 tabloları, 248 hücre duyarlılık, H3 24 hücre tablosu (§4), kalibrasyon, replikasyon (§9), Tülu sıcaklık (§9.4), hakem riskleri (§8.4) | Makaledeki her Wave 2 sayısının ve yorumunun ayrıntısı için; bu doküman yalnız özet verir | Kalıcı ve kesin. Başlık, Tülu sunumu, altı hakem riski, ayrı çoklu-karşılaştırma ailesi kararları burada gerekçelenir |
| [paper2-mitigation-plan.md](paper2-mitigation-plan.md) | Makale 2 (kalibrasyon-korumalı post-training yöntemi) planı: amaç, tek GPU kısıtı, üç aile, kombinasyonlar B > C > A, kayıp adayları, veri katmanları, 3A/3B kapsam kararı, 1B pilot | Wave 3 sonrası Makale 2'ye başlarken; H3 sonucunun müdahale seçimine bağlanması (§12) | Plan; hiçbir GPU işi başlamadı. 3A kararı ve 8×H100 iptali buna dayanır. Reçete/veri/maliyet bilgisini dpo-rerun-research'ten alır |
| [dpo-rerun-research.md](dpo-rerun-research.md) | DPO adımını SFT checkpoint'inden yeniden koşma: üç modelin resmi tarifi (`open-instruct`), tercih verileri, maliyet hesabı (Modal), küçük pilot adayları, kayba terim ekleme noktası | Makale 2 bütçe/tarif kararı ve OLMo-3 off-policy DPO tartışma notu yazılırken | Kaynak araştırması tamam (11 Ara); açık sorular (batch, GPU-saat, veri sürümü) doğrulanmadı. 8×H100 iptali ve OLMo-3 off-policy açık hipotezi buna dayanır |
| [special-token-mass-research.md](special-token-mass-research.md) | Tülu 3'ün 8 ek çıktı id'si (1 `<pad>` + 7 dolgu): literatür, kuramsal estimand, nicel sınır (TOST sınırının ≈%1'i), alternatifler, makale cümlesi | Yöntem/sınırlılık cümlesi yazılırken; hakem "destek farkı" sorarsa | Kapandı. Karar: tam softmax, yeniden koşu yok, sınırlılık notu; maskeli koşu yalnız hakem isterse (v1.x) |
| [effect-size-literature.md](effect-size-literature.md) | Etki büyüklüğü literatür karşılaştırması: surprisal katkısının tipik büyüklüğü, model/talimat-ayarı farkları, "küçük ama güvenilir etki" için hakem itirazı listesi (8 madde). Hüküm: etkimiz benzer aralıkta. Mutlak kıyas yalnız mertebe düzeyinde | Abstract, tartışma ve hakem yanıtı yazarken |
| [tacl-venue-rules.md](tacl-venue-rules.md) | TACL/ARR/CogSci mekan kuralları (birincil kaynaktan): 9 ay kuralı (yön ARR/ACL → TACL), CogSci bildirisi arşivsel değil, TACL gönderim son günü her ayın 1'i, uzunluk 7–10 sayfa, anonimlik ve arXiv politikası, önerilen sıra | TACL'e gönderim kararından önce |

**Notlar arasındaki ilişki.** wave1 → wave2 bilimsel zinciri oluşturur; Makale 1 sayıları wave2'den, kilitli metinler [research-plan.md](../research-plan.md) §4'ten gelir. H3 sonucu (wave2 §4) Makale 2'nin müdahale yönünü belirler (paper2 §12); paper2 maliyet ve tarif için dpo-rerun-research'e dayanır. special-token-mass-research yalnız Makale 1 yöntem cümlesini besler.

---

## 11. Sonraki Adımlar

Wave pre-3 (P1–P10) [research-plan.md](../research-plan.md) §2.2'de; buradan çoğaltılmaz. Önce açık F kararları (§1), sonra P1–P8 ve P10, en son P9 kapanış ("Kapı 2": tüm deneyler, figürler, sayı kaynağı ve LaTeX iskeleti dondu). Ardından Wave 3 yazımı ([research-plan.md](../research-plan.md) §2.3) ve v1.x (§2.4). Onaysız GPU/Modal işi başlamaz.
