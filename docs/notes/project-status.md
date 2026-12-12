# F1 Proje Durumu: Sıfırdan Bugüne

> **Bu doküman nedir?** F1'in tek giriş noktası: bu adımda projenin hangi durumda olduğunu, kapsamıyla birlikte sıfırdan bugüne anlatır. Bulgular da burada ama kapsam artık "ne bulduk" değil, "neredeyiz":
> - proje nedir (soru, hipotezler, tasarım);
> - başından bugüne ne yapıldı (faz faz, kanıtıyla);
> - şu an ne bitti, ne bekliyor;
> - bulgular ve bilimsel sentez;
> - makale planı, kilitli kararlar, açık riskler ve sorular.
>
> Ayrıntı: wave notları ([wave1-findings.md](wave1-findings.md), [wave2-findings.md](wave2-findings.md)); iş paketleri ve takvim [research-plan.md](../research-plan.md); görev düzeyindeki durum [uygulama planı](../superpowers/plans/2026-12-10-f1-wave2-implementation.md) başındaki "Park / devam promptu". Her iş durumu değişince bu doküman güncellenir.
>
> **Son güncelleme:** 12 Aralık 2026 (Wave 2 kodu ve dokümanları tamam; Tülu H3 sonuçları işlendi; PR bekliyor, merge F'nin).

## Şu an neredeyiz (12 Aralık 2026 — Wave 2 kapandı; PR bekliyor, merge F'nin)

**H3 kesinleşti (12 Ara).** Kuyruk taraması (Modal, 25 hücre, $T$ = 2.6–4.0) 11 Ara 23:51'de bitti; 25/25 hücrede nested $T^*$ birleşik ızgarada (0.50–4.0) yeniden hesaplandı ve birleştirme 12 Ara'da yapıldı. Birincil H3 ölçütü $\Delta_{\text{matched}}$ (24 hücre) kuyruk sonrası tabloyla yeniden koşuldu; sonuç §5.2.5'te. Özet: **H3 aileye bağlı.** OLMo-2 GECO'da kayıp eşleştirilmiş $T^*$'de kapanıyor (DPO/RLVR $\Delta_{\text{matched}}$ ≈ 0, $p$ 0,87–0,96); OLMo-3 GECO'da DPO/RLVR kaybı sıcaklıkla giderilemiyor ($p$ = 0,0002; sıcaklıkla giderilemeyen artık). Kalan hücrelerde ya ham kayıp yok ya da $T^*$ ızgara üst ucunda (4.0; sekiz hücre, yalnız OLMo-2 MECO-EN ve Natural Stories): bu hücrelere hüküm verilmez, "alt sınır (ızgara üst ucu 4.0)" olarak raporlanır. **Karar (F, 12 Ara):** kuyruk 5.0'a uzatılmayacak; sekiz hücre alt sınır olarak kalır (H1 kaybı yok, H3/Kilit 2 hükmü değişmez; hakem isterse sonra).

Wave 1 (Faz 1–2: veri ve çıkarım) kapandı. Wave 2 (Faz 3–4: LME/CV, $T^*$/$T_{\text{eq}}$, `spaCy` ve gold UD) kodu, LME/CV sonuçları ve H3 sıcaklık koşusu final. 10 Aralık kararlarıyla eklenen genişletmede (Görev 11–19) Kilit 1, doğrulayıcı test kodu, Tülu 3 kaydı, OneStop adaptörü, replikasyon çıkarımı ve keşifsel ekler tamam. Keşif $\theta_{33}$ hesaplandı (Kilit 1'e işlendi) ve iki yan iş düzeltildi. $T_{\text{eq}}$ / eşit-PPL takımı 8 (aile, korpus) çiftinde tamam; `h3_matrix_report.md` üretildi. **Biten:** Kilit 2 (Görev 16; F onayladı, `b4e3dab`, 12 Ara) → replikasyon LME/CV ve doğrulayıcı test (Görev 17 Adım 1–2 ✅) → Tülu sıcaklık koşusu (Adım 3 ✅, betimleyici; §5.2.7) → Wave 2 kapanışı (Görev 19 ✅; PR bekliyor, merge F'nin). **Sırada:** **Wave pre-3** (yazım öncesi her şey %100; çıkış: "yalnız yazmak kaldı") → **Wave 3** (yazım, v1.0 complete) → v1.x. **Faz yapısı (F kararı, 12 Ara):** ayrıntı §3 ve [research-plan.md](../research-plan.md) §2. **Replikasyon (12 Ara):** OLMo-2 ve Olmo-3 × OneStop replike etti ($C$ = −0,228 / −0,137 ×10⁻³, $p_{\text{Holm}}$ = 0,0008 / 0,0006); Tülu 3 meta belirsiz ($C$ = −0,331, GA [−0,717; +0,055], $p$ = 0,072); Kilit 2 ön koşulu sağlanmadı, H3-R tanımsız (§5.2.6); Tülu sıcaklık sonuçları betimleyici: GECO'da aşama başına sıcaklık eşlenince Base'e göre fark kalmadı, OneStop'ta kaldı (§5.2.7). Bilinen sonuç: SFT'de saptanabilir kayıp yok (yalnız birincil $T=1$ testi için; nötrlük TOST'ta gösterilemedi; OLMo-3 GECO'da eşleştirilmiş-$T$ SFT kaybı küçük, keşifsel nüans, bkz. §5.2.5), kayıp DPO/RLVR'de ve en net GECO'da; H1 kısmen, H2 doğrulandı, H3 aileye bağlı. Ayrıntı §3 ve §5.

**11 Aralık kararları (F).** Birincil H3 ölçütü $\Delta_{\text{matched}}$ (eşleştirilmiş Base $T^*$ karşılaştırması); sınırdaki 25 hücre için sabit üst sınırlı kuyruk taraması (Modal, $T$ = 2.6–4.0, 11 Ara 23:51'de bitti); OLMo-3 yapısal artığı için sıra tanısı; Kilit 2 bunların bitmesini bekliyordu, ikisi de bitti. İkinci makale (yöntem) planı: [paper2-mitigation-plan.md](paper2-mitigation-plan.md). Ayrıntı §3, §8, §10, §11.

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

| Hipotez | İçerik | Durum (11 Ara 2026) | Kanıt |
|---|---|---|---|
| **H1** | Post-training PPP'yi düşürür | **Kısmen doğrulandı** | Kayıp yalnız DPO/RLVR'de; birincil testte yalnız göz takibi (GECO) |
| **H2** | Düşüşü belirli bir aşama sürükler | **Doğrulandı** | SFT'de saptanabilir kayıp yok (keşifte Base'den ayrışmıyor; replikasyonda SFT nötrlüğü TOST'ta gösterilemedi); ana adım SFT → DPO; iki nesilde aynı desen; OneStop replikasyonu iki OLMo kolunda tuttu |
| **H3** | Düşüş kalibrasyon kaymasından gelir, sızıntısız sıcaklık ölçeklemesiyle geri alınır | **Aileye bağlı, kısmen doğrulandı (kesin, 12 Ara)** | OLMo-2 GECO: DPO/RLVR $\Delta_{\text{matched}}$ −0,005 / −0,016 ($p$ 0,96 / 0,87), kayıp kapanıyor. OLMo-3 GECO: −0,601 / −0,596 ($p$ = 0,0002), sıcaklıkla giderilemeyen artık. MECO-EN ve OLMo-2 Natural Stories: $T^*$ ızgara üst ucunda (4.0), hüküm yok (§5.2.5; Görev 10 Adım 3, bkz. §3) |

Önceden kilitli yorum matrisinde keşif verisi **"Aşamalar ayrışıyor"** satırına düşüyor: etki, taklit öğrenmesine değil tercih/ödül optimizasyonuna izleniyor. H3 sonucu ilk iki satırdan hangisinin buna eşlik ettiğini aileye göre ayırdı: OLMo-2'de kalibrasyon, OLMo-3'te yapısal artık (§5.2.5).
---

## 2. Başından Bugüne: Fazlar

| Faz | İçerik | Durum | Kanıt |
|---|---|---|---|
| **Wave 1 / Faz 1–2** | Korpus adaptörleri, kontrollü Modal/Colab çıkarımı (OLMo 2 ve Olmo 3, 4 aşama × 4 korpus), PPL/$H(P)$ tanıları, temizlik denetimi | ✅ kapandı | `dd63f1b`, `654dc76`; 32 çıkarım dosyası, 8 validasyon logit özeti; [wave1-findings.md](wave1-findings.md); arşiv: [Faz 1–2 tasarımı](../archive/2026-12-09-f1-faz1-2-design.md) |
| **Wave 2 / Faz 3–4, Görev 1–9** | Julia `MixedModels.jl` LME/CV boru hattı, GECO bloklama ve Wave 1 kalkanları, birincil + duyarlılık hücreleri, Kapı 1 tanıları, sıcaklık ölçekleme kodu, `spaCy` + gold UD | ✅ tamam, review'dan geçti | `112b484` … `373c3d7`; `outputs/lme_cv/`, `outputs/diagnostics/`; [wave2-findings.md](wave2-findings.md) |
| **Görev 10 (H3)** | Adım 1, 2, 4: kod ve testler; Adım 3: sıcaklık koşusu ve H3 raporu | ✅ Adım 3 tamam (12 Ara: kuyruk taraması 25/25 işlendi, birleştirme yapıldı, $\Delta_{\text{matched}}$ kuyruk sonrası tabloyla koşuldu, `h3_matrix_report.md` üretildi) | `c1ae9d8`, `2b1464c`; `outputs/temperature/`, `outputs/temperature/runs/` (70 dizin) |
| **Genişletme, Görev 11** | Kilit 1: birincil replikasyon hipotezi, test, eş koşullar, başarı ölçütü | ✅ | `a7fce07`; ek not `53059e0` |
| **Görev 12** | Doğrulayıcı test kodu ve ardışık kontrastlar (`contrasts.py`) | ✅ (Adım 6: keşif $\theta_{33}$ 11 Ara'da hesaplandı, `outputs/contrasts/discovery_theta33.json`) | `fa2ba1c`, `f13fee2` |
| **Görev 13** | Tülu 3 8B kaydı, BOS `128000`, tek-BOS testi | ✅ | `70b861a`, `10ba9c5` |
| **Görev 14** | OneStop adaptörü (180 okur, 30 makale, 324 metin, 396.343 `first_pass` gözlemi) | ✅ | `67baf4f`, `5e91fbc`, `8d8d5ca` |
| **Görev 15** | Replikasyon çıkarımı (Modal) | ✅ | 28 Parquet + 4 `val_logits.npz` (`outputs/replication/`); manifest SHA ve satır sayıları eşleşiyor; Wave 1'in 40 dosyası değişmedi; `8208ea9` |
| **Görev 16** | Kilit 2 (mekanizma ikincil hipotezi) | ✅ F onayladı, commit'lendi (`b4e3dab`, 12 Ara) | `docs/research-plan.md` §4 |
| **Görev 17** | Replikasyon LME/CV (28 hücre) ve doğrulayıcı test | ✅ Adım 1–2 (12 Ara): 28 hücre `n_failed_folds = 0`; OneStop kolları replike etti, Tülu 3 kolu belirsiz, H3-R tanımsız. ✅ Adım 3 (Tülu sıcaklık koşusu; betimleyici, H3-R tanımsız; 12 Ara): 16 hücre, 12 $\Delta_{\text{matched}}$; §5.2.7 | `outputs/replication/lme_cv/`, `outputs/replication/contrasts/`; §5.2.6 |
| **Görev 18** | Keşifsel ekler (meta-tahmin, Base sinyali–kayıp, nesil kalibrasyonu, profil korelasyonu) | ✅ | `6b2c474`, `8ee7b2f`; `outputs/extras/` (4 CSV) |
| **Görev 19** | Wave 2 kapanışı: kapılar, notlar, çift kör grep, temizlik, final review, `main`'e PR | ✅ kapılar yeşil (`ruff`, `mypy`, `mypy scripts`, `pytest` 164 geçti, `pytest -m julia` 3/3); final review düzeltmeleri `353c663`, `9a80efe`, `b1703d6`; çift kör (`d9af495`; arşiv ev yolu yer tutucularla değiştirildi). Geçici dizinler (`outputs/temperature_parts/`, `.superpowers/sdd/`) kapanışta F onayıyla silinir. **Wave 2 kodu ve dokümanları tamam; PR → F merge** (PR bekliyor) | |
| **Wave pre-3 / Faz 5** (eski adı "Wave 3") | Yazım öncesi her şey %100. P1 BH-FDR + Holm · P2 yapı analizi (WP5.1) · P3 Tanı A · P4 Tanı B · P5 nihai figür/tablo (WP5.3) · P6 sayı kaynağı · P7 LaTeX altyapısı · P8 açık kararlar · P9 kapanış. **Çıkış kriteri: "yalnız yazmak kaldı"** | ⏳ sırada (Wave 2 kapandı); tarih erkene çekildi, kesin tarih F'de. Yeni: P10 OLMo × OneStop sıcaklık koşusu; P1'e SFT-referanslı keşifsel ek | [research-plan.md](../research-plan.md) §2.2 |
| **Wave 3** (yazım; eski adı "Yazım") | WP6–WP8: CogSci 6 sayfa v1.0 (LaTeX, CogSci şablonu), iç inceleme, çift kör, derlenen PDF. **Sonunda makale complete (gönderime hazır v1.0)** | ⏳ Wave pre-3'ten sonra; tarih erkene çekildi, kesin tarih F'de; teslim 1 Şubat 2027 değişmez | |
| **Wave 3 sonrası (v1.x)** | Hakem dayanıklılığı ekleri, TACL uzun versiyonu, Makale 2 | ⏳ | [paper2-mitigation-plan.md](paper2-mitigation-plan.md) |

---

## 3. Şu Anki Durum

**Biten.**
- Wave 1 ve Wave 2 Görev 1–9; kapılar yeşil (116 + 3 test, `ruff`, `mypy`).
- Görev 11 (Kilit 1), 13, 14, 15, 18.
- Görev 12 (Adım 6 dahil: keşif $\theta_{33}$ = 1.03e-4 nat/gözlem, 11 Ara).
- Yan işler: $T_{\text{eq}}$ kök kenar durumu (`bbe1e71`) ve Julia cache anahtarı (`6fcf4fa`) düzeltildi.

**Tülu sıcaklık koşusu (Görev 17 Adım 3) bitti (12 Ara; betimleyici, §5.2.7).** Modal kuyruk taraması (OLMo ile aynı protokol, $T$ = 2.6–4.0, 14 hücre, ~0,5 $) ve yerel nested-CV; MECO-EN dört hücre alt sınır.

**H3 sıcaklık koşusu (Görev 10 Adım 3) bitti (12 Ara).**
- Kuyruk taraması: 25 sınır hücresi için Modal'da $T$ = 2.6–4.0 taraması F'nin açık onayıyla koşuldu ve bitti (11 Ara 23:51; 25/25 dosya; A100-80GB; saf çıkarım 0,027 GPU-saat, duvar saati ~10 dk, 8 model yüklemesi dahil; tahmini maliyet ~0,5 $, A100 2,69 $/sa üzerinden, fiyat sayfası tarihsiz).
- Nested $T^*$ birleşik ızgarada (0.50–4.0) 25/25 hücrede yeniden hesaplandı, birleştirme 12 Ara'da yapıldı. Sınır hücresi sayısı 25'ten 8'e indi: nested tabloda 32 hücrenin 8'i hâlâ `boundary_hit=high` (hepsi OLMo-2 × MECO-EN ve Natural Stories; $T^*$ 3.95–4.0).
- $\Delta_{\text{matched}}$ eşleştirilmiş testi (`53a2d22`, `324457e`) kuyruk sonrası tabloyla koşuldu (24 hücre; §5.2.5). $T_{\text{eq}}$ / eşit-PPL takımı 8 çiftte tamam; `h3_matrix_report.md` üretildi (mekanik matris tanıları; birincil hüküm $\Delta_{\text{matched}}$ testidir). OLMo-3 token düzeyi sıra tanısı bitti (§10 madde 1, `c791494`).
- **Karar (F, 12 Ara):** kalan sekiz sınır hücresi için kuyruk 5.0'a uzatılmayacak (H1 kaybı yok, H3/Kilit 2 hükmü değişmez; katkı yalnız betimleyici olurdu; hakem isterse sonra yapılabilir); onaysız GPU/Modal işi başlamaz. Taban etkili MECO-EN'de sınır sonsuza uzatılmaz.

**Bekleyen (sırayla).**
1. ~~Görev 16: Kilit 2~~ **Tamam (12 Ara):** F onayladı, `b4e3dab` ile commit'lendi.
2. ~~Görev 17 Adım 1–2: replikasyon LME/CV ve doğrulayıcı test~~ **Tamam (12 Ara):** 28 hücre `n_failed_folds = 0`; OneStop kolları replike etti, Tülu 3 kolu belirsiz, H3-R tanımsız (§5.2.6).
3. ~~Görev 17 Adım 3: Tülu sıcaklık koşusu~~ **Tamam (12 Ara):** sonuçlar betimleyici raporlandı (§5.2.7).
4. ~~Görev 19 (Wave 2 kapanışı)~~ **Tamam (12 Ara):** kapılar yeşil, çift kör temiz, final review düzeltmeleri commit'li. Kalan yalnız `main`'e PR ve merge: **PR bekliyor, merge F'nin.** Geçici dizinler kapanışta F onayıyla silinir.
5. **Wave pre-3** (Faz 5; çıkış "yalnız yazmak kaldı"): P1 24 hücre Base kontrastı keşifsel BH-FDR (+ Holm); P2 yapı analizi (WP5.1); P3 Tanı A (entropi dilimli $T^*$); P4 Tanı B (Base top-50/top-100 sıra tutarlılığı); P5 nihai figür ve tablolar (`figures.py`); P6 makale sayı kaynağı (tek dosya); P7 LaTeX altyapısı; P8 açık kararlar; P10 OLMo-2/3 × OneStop sıcaklık koşusu (yerel, GPU yok); P9 kapanış (kapılar, çift kör, PR). P1'e SFT-referanslı keşifsel ek ve aile tanımı (keşif 24 / Tülu 12 ayrı). Ayrıntı: [research-plan.md](../research-plan.md) §2.2.
6. **Wave 3** (yazım, WP6–WP8): CogSci 6 sayfa v1.0; sonunda makale complete. Sonra v1.x (hakem ekleri, TACL, Makale 2).

**Alınan kararlar (11 Aralık 2026, F).**
- Görev 19 ve final review'dan sonra `main`'e PR; merge kararını F verir (PR bekliyor).
- Yan işler bu dalda düzeltildi: (a) Julia cache anahtarı artık worker betiği ve ortam hash'ine bağlı (`6fcf4fa`); (b) $T_{\text{eq}}$ kök kenar durumu: aynı taraftaki iki kökte 1.00'a en yakın kök raporlanır (`bbe1e71`).
- Ek çıktı kimlikleri (`<pad>` + 7 dolgu satırı) için karar verildi (F, 11 Ara 2026): tam softmax korunur, yeniden normalizasyon yok; maskeli yeniden koşu yalnız hakem isterse duyarlılık analizi ([araştırma notu](special-token-mass-research.md)).
- Bu doküman `cumulative-findings.md` yerine `project-status.md` oldu; kapsamı "proje sıfırdan bugüne ne durumda" olarak çerçevelendi.

---

## 4. Tasarım

### 4.1 Modeller

| Rol | Zincir | Checkpoint | Durum |
|---|---|---|---|
| Keşif | OLMo 2 7B (Tülu 3 reçetesi) | Base → SFT → DPO → RLVR | ✅ Wave 1–2 |
| Keşif (çapraz nesil) | Olmo 3 7B | Base → SFT → DPO → RLVR | ✅ Wave 1–2 |
| Önceden belirlenmiş replikasyon | Tülu 3 8B (Llama-3.1 tabanı; farklı ön eğitim; BOS `128000`, sözlük 128264 / Base 128256) | Base → SFT → DPO → RLVR | ✅ kayıt + tek-BOS testi (Görev 13); ✅ çıkarım (Görev 15: 28 Parquet + 4 validasyon logiti); ✅ LME/CV (Görev 17 Adım 1–2, 28 hücre); ✅ Tülu sıcaklık koşusu (Adım 3; betimleyici) |
| TACL rezervi | `Olmo-3-7B-Think`, OLMo-2 13B/32B | — | 2027 |

### 4.2 Korpuslar

| Korpus | Modalite | Gözlem (LME) | Rol |
|---|---|---:|---|
| Provo | göz takibi | 107,463 | Keşif |
| GECO | göz takibi | 305,495 | Keşif |
| MECO-EN | göz takibi | 57,440 | Keşif |
| Natural Stories | SPR | 847,156 | Keşif (ayrı raporlanır) |
| OneStop (*Ordinary Reading*) | göz takibi | — | Replikasyon (CC BY 4.0; korpusta 360, Ordinary Reading'de 180 L1 okur; CV/küme birimi makale, anahtar `b<batch>a<article_id>` (30 makale); zorluk düzeyi M0 ve M1'de sabit etki; 324 paragraf metni, `first_pass` sonrası 396.343 gözlem; %1,3 okuma tokenizasyon uyumsuzluğuyla dışlandı) |
| Dundee | göz takibi | — | Erişim gelmedi; adaptör hazır, TACL için |

### 4.3 Çıkarım sözleşmesi
- Ham metin devamı (`raw`); OLMo ailelerinde tek tip `BOS_TOKEN_ID = 100257`. Tülu/Llama zincirinde `BOS = 128000`; düz metin `add_special_tokens=False` ile kodlanır, dizide tek BOS bulunur (testle sabit).
- Tam `bf16` ağırlıklar, `float32 log_softmax`; kayan pencere `2048/512`.
- Alt-kelime → kelime birleştirme Kiegeland vd. (ACL 2026) kuralıyla; noktalama surprisal'a katılmaz.
- $H(P)$: kelimenin ilk alt-token'ında hesaplanır.
- Tek geçişli 21 noktalı $T$-ızgarası; ~2.000 token'lık validasyon logitleri saklanır.

### 4.4 İstatistik protokolü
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
  - Base–aşama surprisal korelasyonu (gözlenen kelime surprisal'ı: Görev 18, `outputs/extras/base_stage_correlation.csv`; Base top-k sıra tutarlılığı: Wave pre-3 P4).
---

## 5. Bulgular

### 5.1 Wave 1 (Faz 1–2): Kesinleşen Bulgular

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

### 5.2 Wave 2 (Faz 3–4): Kesinleşen Bulgular

Ayrıntı: [wave2-findings.md](wave2-findings.md). Altyapı:
- Görev 1–9 tamamlandı ve review'dan geçti.
- Kapılar yeşil: 116 + 3 test, `ruff`, `mypy`.
- H3 (sıcaklık ölçekleme ve eşit-PPL) sonucu kesin (12 Ara); §5.2.5.

#### 5.2.1 PPP ve aşama etkisi (birincil test, `first_pass`)

Değerler Base'e farktır (×10⁻³ nats/gözlem); köşeli parantezde %95 küme-bootstrap GA, sonunda permütasyon $p$.

| Korpus | Aile | Base PPP | SFT − Base | DPO − Base | RLVR − Base |
|---|---|---:|---:|---:|---:|
| GECO | `olmo2_7b` | 2.15 | +0.07 | **−0.16** [−0.30, −0.01], $p$=.027 | **−0.20** [−0.33, −0.05], $p$=.011 |
| GECO | `olmo3_7b` | 3.09 | −0.08 | **−0.45** [−0.65, −0.23], $p$<.001 | **−0.55** [−0.76, −0.33], $p$<.001 |
| Provo | `olmo2_7b` | 2.64 | −0.27 | −0.52 [−1.13, 0.04], $p$=.104 | −0.55 [−1.17, 0.02], $p$=.088 |
| Provo | `olmo3_7b` | 2.65 | +0.46 | +0.47 | +0.35 |
| MECO-EN | `olmo2_7b` / `olmo3_7b` | −0.17 / 0.09 | ≈ 0 | ≈ 0 | ≈ 0 |
| Natural Stories (SPR) | `olmo2_7b` / `olmo3_7b` | 0.56 / 1.10 | +0.15 / +0.06 | +0.12 / −0.01 | +0.11 / −0.09 |

- **SFT'de saptanabilir kayıp yok.** Hiçbir hücrede Base'den anlamlı ayrışmıyor.
- **DPO/RLVR kaybı.** GECO'da iki ailede de anlamlı; büyüklüğü Base PPP'nin %7–18'i.
- **Provo/OLMo-2.** Aynı yönde ve benzer büyüklükte, ama 55 pasajla güç yetersiz.
- **MECO-EN.** Taban etkisi: Base'de bile PPP ≈ 0.
- **Natural Stories (SPR).** Aşama farkı yok.
- **Ardışık adımlar (nokta tahmini).** GECO'da en büyük adım SFT → DPO (−0.23 / −0.37); DPO → RLVR küçük (−0.04 / −0.10).

#### 5.2.2 Sağlamlık
- **GECO.** DPO/RLVR kaybı `go_past` dışındaki tüm varyantlarda aynı yönde: `log_rt`, `total`, `quadratic`, `random_slopes`, `subject_cv`, `no_window_boundary`, `skipped_glmm`. OLMo-3'te hepsinde $p$ < .001.
- **Provo/OLMo-2.** İkincil ölçütlerin çoğunda kayıp anlamlı: `total` $p$ = .004, `subject_cv` $p$ < .001, `go_past`, `random_slopes`, atlama.
- **Atlama (`skipped_glmm`).** Provo ve GECO'da post-trained surprisal, atlamayı daha kötü tahmin ediyor. Okuma süresinden bağımsız ikinci bir kanıt hattı.
- **`go_past` istisnası.** Regresyonları içeren bu ölçütte kayıp yok; GECO'da SFT'de küçük bir kazanç var. Erken ve geç ölçütler ayrışıyor (**açık soru**).
- **Doğrusal olmama.** Kuadratik terim katkı vermiyor.
- **`minimal_chat`.** Prompt kipi farkı anlamsız.
- **Kapı 1.** 32 + 248 hücrede başarısız ve tekil fold 0. Natural Stories `random_slopes` hücreleri kararsız olduğu için yorumdan dışlandı.

#### 5.2.3 Kalibrasyon (validasyon logitleri; `val_logits_calibration.csv`)

| Aile | Aşama | NLL-optimal $T$ | PPL @ $T$ | Base $T_{\text{eq}}$ (alt / üst) |
|---|---|---:|---:|---|
| `olmo2_7b` | Base / SFT / DPO / RLVR | 1.040 / 1.129 / 1.243 / 1.268 | 10.81 / 12.81 / 14.86 / 15.19 | — / 0.75–1.38 / 0.64–1.56 / 0.62–1.59 |
| `olmo3_7b` | Base / SFT / DPO / RLVR | 1.021 / 1.149 / 1.180 / 1.232 | 13.89 / 24.65 / 27.91 / 28.77 | — / 0.58–1.62 / 0.54–1.71 / 0.52–1.75 |

- Base modeller $T \approx 1$'de kalibre; optimal $T$ aşamayla monoton büyüyor.
- Optimal $T$'de bile post-trained PPL Base'e dönmüyor.
- Tüm $T_{\text{eq}}$ kökleri arama aralığının içinde. Sürekli/ızgara NLL farkı en fazla 0.011 bit (`olmo3_7b/sft`; ızgara kabalığından).

#### 5.2.4 Dilbilimsel anotasyon

| Korpus | Kelime | Geçerli | `align_ok_rate` | p75 bağımlılık uzunluğu | Garden-path |
|---|---:|---:|---:|---:|---:|
| `provo` | 2,743 | 2,732 | 1.0 | 3 | 0 |
| `geco` | 56,410 | 55,880 | 1.0 | 2 | 0 |
| `meco_en` | 2,108 | 2,102 | 1.0 | 2 | 0 |
| `natural_stories` | 10,256 | 10,256 | 1.0 | 3 | 1,108 |

Gold UD uyumu: Spearman ρ = 0.709 (eşik geçildi); Pearson r = 0.683 yalnız raporlanıyor.

#### 5.2.5 $\Delta_{\text{matched}}$ sonucu (12 Ara, kuyruk sonrası; kesin)

$\Delta_{\text{matched}} = \text{PPP}(\text{Aşama},T^*_{\text{Aşama}}) - \text{PPP}(\text{Base},T^*_{\text{Base}})$; küme bootstrap %95 GA (B=2000), işaret çevirme permütasyon $p$ (B=5000, tohum 42); satırlar `row_uid` ile eşleşir. Kaynak: `outputs/temperature/matched_delta_results.csv` (24 hücre; kod `53a2d22`, `324457e`); $T^*$ ve sınır bayrakları `nested_tstar_results.csv`. Birimler ×10⁻³ nat/gözlem. Tam tablo (aile, korpus, aşama, $T^*$ çifti, GA, $p$, Recovery, not): [wave2-findings.md](wave2-findings.md) §4. Natural Stories (SPR) göz takibinden ayrı raporlanır. $\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$ (11 Ara kararı, F; tanım onayı için bkz. §10 madde 9).
- **OLMo-3 GECO (anlamlı, $T^*$ ızgara içinde 1,9–2,1):** SFT −0,247 (GA −0,451…−0,025; $p$ = 0,024); DPO −0,601 (−0,837…−0,358; $p$ = 0,0002); RLVR −0,596 (−0,829…−0,352; $p$ = 0,0002). **Global sıcaklık ölçeklemesi OLMo-3 GECO kaybını kapatmıyor; sıcaklıkla giderilemeyen artık istatistiksel olarak destekleniyor.** Birincil hipotez yapısal yeniden sıralama, alternatif bağlama bağlı kalibrasyon. DPO/RLVR Recovery −0,347 / −0,085; SFT'nin −2,09 değeri $L_1 \approx 0$ olduğundan tanımsız/kararsız. **SFT nüansı (12 Ara, F):** "SFT'de saptanabilir kayıp yok" yalnız birincil $T=1$ testi için geçerli; eşleştirilmiş $T$'de OLMo-3 GECO SFT $\Delta_{\text{matched}}$ = −0,247 [−0,451; −0,025], $p$ = 0,024 (Bonferroni geçmez; kaynak `outputs/temperature/matched_delta_results.csv`) küçük bir kayıp gösteriyor: keşifsel nüans olarak notlanır.
- **OLMo-2 GECO ($T^*$ ızgara içinde, DPO/RLVR 2,5; Base 2,3):** DPO −0,005 ($p$ = 0,958), RLVR −0,016 ($p$ = 0,865) ≈ 0; Recovery 0,970 / 0,921: kayıp eşleştirilmiş $T^*$'de kapanıyor. SFT +0,185 (0,031…0,345; $p$ = 0,025): Aşama, Base'in üstünde; $L_1 < 0$, Recovery tanımsız.
- **OLMo-2 Provo:** −0,211 / −0,140 / −0,134 (SFT / DPO / RLVR; $p$ = 0,20–0,48), GA sıfırı içeriyor; hüküm yok. Recovery 0,230 / 0,728 / 0,754 betimleyici.
- **OLMo-2 MECO-EN ve Natural Stories:** altı aşama hücresinde $T^*$ ızgara üst ucunda (4.0; SFT Natural Stories 3,95), `alt sınır`: **hüküm verilmez**, "alt sınır (ızgara üst ucu 4.0)" diye raporlanır. Kuyruk 5.0'a uzatılmayacak (F, 12 Ara).
- **OLMo-3 Provo, MECO-EN, Natural Stories:** $\Delta_{\text{matched}}$ hiçbirinde anlamlı değil ($p$ ≥ 0,26); ham kayıp da yok ya da ≈ 0 olduğundan Recovery tanımsız/kararsız (ör. Natural Stories DPO 9,04, RLVR 1,59; MECO-EN OLMo-2 SFT 11,46). Bu tür değerler yorumlanmaz.
- **Matris tanıları** (`h3_matrix_report.md` §3; mekanik sınıflama): 5 "tam geri kazanım" (anlamlı okuması yalnız OLMo-2 GECO DPO/RLVR; kalan üçü küçük $L_1$ artefaktı), 0 "kısmi", 6 "yapısal kayma" (OLMo-3 GECO ×3 anlamlı; OLMo-2 Provo ×3 anlamlı değil), 21 "bozulma yok". Birincil hüküm $\Delta_{\text{matched}}$ testidir.
- **Çoklu karşılaştırma (betimleyici):** 24 test için Bonferroni eşiği 0,05/24 ≈ 0,0021; yalnız OLMo-3 GECO DPO ve RLVR ($p$ = 0,0002) geçiyor.
- **Kilit 2 kilitlendi** (F onayı, 12 Ara; `b4e3dab`; metin `docs/research-plan.md` §4).

#### 5.2.6 Önceden belirlenmiş replikasyon (Görev 17 Adım 1–2, 12 Ara; kesin)

Birim ×10⁻³ nat/gözlem; $C = \overline{\text{PPP}}(\text{DPO},\text{RLVR}) - \text{PPP}(\text{SFT})$. Kaynak: `outputs/replication/lme_cv/summary_primary.csv`, `.../olmo_onestop/summary_primary.csv`, `outputs/replication/contrasts/confirmatory_test.csv`. Ayrıntı [wave2-findings.md](wave2-findings.md) §9.
- **Yöntem notu.** 28 hücrenin tümünde `n_failed_folds = 0`; üç kolda `n_dropped_rows = 0`. `run_lme_cv.py` özet CSV'yi koşu başına baştan yazdığı için iki koşu ayrı `--out-dir`'e yazıldı (`lme_cv/`, `lme_cv/olmo_onestop/`); Julia `runs` ortaktır.
- **(a) OLMo-2 × OneStop:** $C$ = −0,228 [−0,331; −0,123], $p_{\text{Holm}}$ = 0,0008, göreli kayıp %8,8: **replike etti.**
- **(b) Olmo-3 × OneStop:** $C$ = −0,137 [−0,199; −0,075], $p_{\text{Holm}}$ = 0,0006, %5,4: **replike etti.**
- **(c) Tülu 3 meta (Provo, GECO, MECO-EN, OneStop; $k = 4$):** $C$ = −0,331 [−0,717; +0,055], $p$ = 0,072: **belirsiz** (Paule–Mandel $\hat\tau^2 = 4{,}9\times10^{-8}$, Hartung–Knapp $df = 3$; sabit etki duyarlılık −0,319 [−0,391; −0,247]; *small telescopes* "replike etmedi" ölçütü de sağlanmadı, $\theta_{33} = 0{,}103$; $\text{MDE}_{80} = 0{,}34$). Korpus başına betimleyici $C$: Provo −0,272, GECO −0,668, MECO-EN −0,099, OneStop −0,241; dördünde de yön negatif. MECO-EN'de Tülu Base PPP ≈ 0, göreli kayıp yorumlanmaz.
- **H-R2 (ort(DPO, RLVR) − Base):** Tülu 3 −0,303 [−0,498; −0,108] (Base'e göre de kayıp); OLMo-2 × OneStop −0,162 [−0,405; +0,108] ve Olmo-3 × OneStop +0,068 [−0,243; +0,469]: SFT'ye göre kayıp var, Base'e göre belirsiz.
- **H-R3 (SFT − Base, TOST):** her yerde belirsiz (güç yetersiz); "SFT nötr" denemez, "SFT'de saptanabilir kayıp yok" denir.
- **2×2 karar:** OneStop kolları Var, Tülu 3 kolu Belirsiz → etki yeni göz takibi korpusuna genelleniyor; farklı ön eğitime (Llama-3.1) genellenmesi belirsiz ($k = 4$ HKSJ, düşük güç).
- **Kilit 2 (H3-R): tanımsız.** Ön koşul sağlanmadı: Tülu meta $\bar L = -C$ GA alt sınırı $-0{,}055 \le 0$. Tülu sıcaklık sonuçları yalnız betimleyici raporlanır (§5.2.7).
- **Natural Stories (SPR), Tülu 3, keşifsel:** PPP Base 0,985 / SFT 0,889 / DPO 0,898 / RLVR 0,889 ($C \approx +0{,}004$); doğrulayıcı teste girmez.
- **Makale değerlendirmesi (12 Ara; F'ye sunuldu, kararlar F'nin).** CogSci 2027 (6 sayfa) için kanıt yeterli: keşif (OLMo-2/3 × 4 korpus) + ön kayıtlı replikasyon (üç kolun ikisi replike etti, üçüncüsü aynı yönde belirsiz). İddia kapsamı: OLMo aileleri + yeni korpusa genelleme; ön eğitim genellemesi açık; göz takibine sınırlı (SPR null = modalite bulgusu); mekanizma (H3) tek korpus (GECO), keşifsel kısa paragraf. TACL için ek gerek: daha fazla aile/ölçek, Tülu için daha çok korpus, mekanizma testinin genişletilmesi. CogSci için yeni GPU işi gerekmiyor.

#### 5.2.7 Tülu 3 sıcaklık koşusu (Görev 17 Adım 3, 12 Ara; betimleyici, H3-R tanımsız)

Kaynak: `outputs/replication/temperature/matched_delta_results.csv` (12 hücre), `nested_tstar_results.csv`, `teq_equal_ppl_results.csv`, `h3_matrix_report.md`. Tam tablo ve yorum: [wave2-findings.md](wave2-findings.md) §9.4. Birim ×10⁻³ nat/gözlem; $\Delta_{\text{matched}}$ SFT / DPO / RLVR. Önceden belirtilmiş test değildir (Kilit 2 tanımsız).
- **GECO:** +0,525 ($p$ = 0,0154) / +0,046 ($p$ = 0,845) / +0,049 ($p$ = 0,842); $\text{Recovery}_{\text{matched}}$ 1,10 (DPO, RLVR). DPO ve RLVR'de Base'e göre fark kalmadı.
- **OneStop:** −0,265 ($p$ = 0,0002) / −0,263 ($p$ = 0,0054) / −0,276 ($p$ = 0,0020). Fark kaldı; $T^*$'de üç aşama birleşiyor (SFT 3,979, DPO 3,980, RLVR 3,967; Base 4,243 ×10⁻³ PPP), yani fark DPO/RLVR'ye özgü değil, post-training'in tamamı ile Base arasında; SFT'nin kaybı Base'in sıcaklıktan daha çok kazanmasından geliyor. Üç hücre aynı Base'i ve aynı 30 kümeyi paylaşır: bağımsız üç kanıt sayılmaz.
- **Provo:** −0,256 (0,206) / −0,190 (0,170) / −0,252 (0,055). **MECO-EN:** +0,146 / −0,077 / −0,103, hepsi anlamsız; dört hücre $T^*$ = 4,0 (alt sınır, ızgara üst ucu). $T^*$ aralıkları: Provo 2,9–3,55; GECO 2,3–2,7; OneStop 3,0–3,7.
- **Çoklu karşılaştırma:** Tülu 12 hücre ayrı aile (OLMo 24'ten ayrı). OLMo'daki Bonferroni eşiği (0,0021) uygulansa yalnız OneStop SFT ve RLVR geçer.
- **Recovery$_{\text{matched}}$** SFT'de ve MECO-EN'de kararsız ($L_1 \approx 0$: Provo SFT −30,9; MECO-EN SFT +7,97); yorumlanmaz. $T_{\text{eq}}$ kolları OneStop SFT'de zıt işaretli (−0,114 / +0,350): hükümde kullanılmaz.
- **Güvenli ifade:** *Tülu'da aşama başına sıcaklık eşlenince GECO'da Base'e göre fark kalmadı; OneStop'ta kaldı (betimleyici).* "Tülu OLMo-2 gibi kalibrasyon" ve "reçete hipotezi destekleniyor" denmez. Hakem saldırı yüzeyi: Kilit 2 tanımlı olsaydı OneStop $C_{\text{matched}}$ ≈ −0,27 (türetilmiş) $\delta = 0{,}30$'a yakın olur ve hipotezin aleyhine okunurdu.
- **Referans seçimi:** "kalibrasyon" hükmü Base referansından gelir; SFT referansıyla fark $T^*$'de de sürer (Tülu GECO DPO − SFT ≈ −0,479, türetilmiş). H1 birincil kontrastı SFT referanslı, H3 Base referanslı: bu tutarsızlık altıncı hakem riski (§7) ve P1'deki SFT-referanslı keşifsel ek ile ele alınır. $T^*$ değerleri 2,3–4,0 olduğundan "kalibrasyon" burada PPP'yi en çok iyileyen düzleştirme düzeyidir, dil modeli kalibrasyonu değil.
- **Açık:** farkın Llama'ya mı OneStop'a mı özgü olduğu ayrılamıyor $\rightarrow$ Wave pre-3 P10 (OLMo × OneStop sıcaklık koşusu).
- **Makale sunumu (karar):** ana metinde Tülu için 1–2 cümle, 12 hücreli tablo ekte.

---

## 6. Bilimsel Sentez: Şu An Ne Söyleyebiliyoruz?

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
   - Birincil testte anlamlılık tek korpusta (keşif); OneStop replikasyonunda iki OLMo kolunda da görüldü (§5.2.6).
   - Etki küçük.
   - SPR'de görülmüyor.
   - İki aile var, ikisi de OLMo; Tülu 3 (Llama-3.1) replikasyonu belirsiz, ön eğitim genellemesi açık.
   - Bu sınırlar §7'deki replikasyon ve Wave pre-3 / Wave 3 planıyla ele alınıyor.
---

## 7. Makale Planı (CogSci 2027)

- **Başlık — KARAR (F, 12 Ara 2026):** *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*. Eski aday (*"…Not Instruction Tuning…"*) bırakıldı. Gerekçe: SFT nötrlüğü TOST'ta gösterilemedi ve OLMo-3 GECO'da SFT $\Delta_{\text{matched}}$ = −0,247 ($p$ = 0,024; Bonferroni geçmez). SFT karşılaştırması metinde yalnız birincil $T=1$ testi için "saptanabilir kayıp yok" olarak; hakem riskleri aşağıda.
- **Tülu kolu sunumu (karar, F, 12 Ara):** ana metinde kilitli HK hükmü ("belirsiz") + 4 korpus forest plot + aynı cümlede FE ("Kilit 1'de önceden belirtilmiş duyarlılık, hükmü değiştirmez").
- **Biçim:** LaTeX, CogSci şablonu (resmi stil dosyasını F koyar); derleme yerel texlive (F kararı, 12 Ara 2026; kuruldu, doğrulandı).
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
| 4 | Sağlamlık, `go_past` kısa paragraf, atlama, replikasyon sonucu (OneStop kolları replike etti, Tülu 3 belirsiz) |
| 5 | Mekanizma: H3 (toplamsal ayrıştırma), Base–aşama korelasyonu, yer kalırsa yapı analizi |
| 6 | Bilişsel çıkarım, sınırlılıklar |

- **Ek çıktı kimliği cümlesi (yöntem/sınırlılık, tek cümle; [araştırma notu](special-token-mass-research.md) §7):** "Tülu 3 SFT/DPO/RLVR checkpoint'leri çıktı katmanında Base'e göre sekiz ek id taşır (biri `<pad>`, yedisi 8'in katına dolgu); bu id'lerin softmax kütlesi token başına ortalama ≈4×10⁻⁶ (en fazla 3.6×10⁻⁴) olduğundan, yeniden normalizasyonun surprisal'ı en çok 3.6×10⁻⁴ nat değiştireceği ve bunun TOST sınırının ≈%1'inden az olduğu hesaplanmış, bu nedenle tam softmax kullanılmıştır."

- **Takvim:**

| Tarih | Adım |
|---|---|
| 10 Ara | Görev 11–14 ve 18 tamamlandı; Modal çıkarımı başladı (sıcaklık koşusuyla paralel) |
| 11 Ara | Replikasyon çıkarımı tamam (Görev 15); sıcaklık koşusu yeniden başlatıldı |
| 11 Ara – 5 Oca | Replikasyon (Görev 16–17); LME/CV, doğrulayıcı test ve Tülu sıcaklık koşusu 12 Ara'da bitti |
| Wave 2 kapandıktan sonra | Wave pre-3 (eski 6–12 Oca; Kapı 2, eski 12 Oca): erkene çekildi, kesin tarih F'de |
| Wave pre-3'ten sonra | Wave 3, yazım (eski 13 Oca – 1 Şub: taslak, iç hakemlik, çift kör): erkene çekildi, kesin tarih F'de; Wave 3 sonunda v1.0 complete |
| 25 Oca | Kapı 3 (eski tarih; gerekirse TACL moduna geçiş) |
| 30–31 Oca | Yükleme (CogSci teslimi 1 Şubat 2027 değişmez) |

- **Alternatif başlık adayları (11 Ara sohbeti, karar değil):** *Preference Optimization, Not Imitation, Makes Language Model Surprisal Less Predictive of Human Reading*; *Where Does Post-Training Break the Link Between LLM Surprisal and Reading Times? A Stage-Wise Analysis*.
- **Makale 1'in kaba hedefi ve tarzı (11 Ara sohbeti):** post-training'in hangi aşamasının insan okumasını tahmin gücünü bozduğunu göstermek ve bunun kalibrasyon kayması mı yapısal değişim mi olduğunu ayırmak. Şu anki veriyle iddia: kayıp SFT'de değil DPO/RLVR'de; sıcaklık ölçeklemesi bir ailede kapatıyor (OLMo-2), diğerinde kapatmıyor (OLMo-3, sıcaklıkla giderilemeyen artık); hüküm $\Delta_{\text{matched}}$ testinden sonra. Tarz: bilişsel bilim ampirik çalışması; surprisal kuramı önde, ML ayrıntısı ekte; ön-kayıtlı replikasyon (Tülu 3 + OneStop) güvenilirlik kalkanı.
- **Sonraki makale adayı:** Bu kaybı düzelten bir müdahale. Yönünü H3 belirleyecek; bkz. [research-plan.md](../research-plan.md) §2.4 ([arşivlenmiş sürüm](../archive/2026-12-12-research-plan-pre-restructure.md) §8.3) ve [paper2-mitigation-plan.md](paper2-mitigation-plan.md) (§10 veri, §11 makale tanımı, §12 Makale 1 ↔ 2 bağı).

### Makale yazımında ele alınacak hakem riskleri (F kararı, 12 Ara 2026)

Bu altı risk makalede yazılacak (karar F'nin; altıncısı Tülu H3 sonrası eklendi). Başlık değişikliği karara bağlandı (F, 12 Ara). Sayılar §5.2.6'dan.
1. **"Not Instruction Tuning" iddiası fazla güçlü:** SFT nötrlüğü TOST'ta hiçbir yerde gösterilemedi (hep belirsiz, güç yetersiz); söylenebilecek "SFT'de saptanabilir kayıp yok" (yalnız birincil $T=1$ testi için). **Karar alındı (F, 12 Ara):** başlık *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*; SFT karşılaştırması metinde.
2. **Etki küçük:** replikasyonda $C$ = −0,137 … −0,331 ×10⁻³ nat/gözlem (OneStop göreli kayıp %5,4 ve %8,8), keşifte GECO'da Base'e göre −0,16 … −0,55. Göreli yüzde ve ön kayıtla birlikte savunulur.
3. **Ön eğitim genellemesi açık:** Tülu 3 kolu belirsiz; iddia "OLMo ailelerinde ve yeni bir korpusta" diye sınırlanır.
4. **Göz takibiyle sınırlı:** SPR'de etki yok; sınırlılık değil modalite bulgusu olarak sunulur.
5. **Mekanizma (H3) tek korpusa (GECO) dayanıyor:** kısa paragraf, "keşifsel" etiketiyle; Tülu 3'te H3-R tanımsız; Tülu sıcaklık sonuçları betimleyici (GECO'da kapanma, OneStop'ta kapanmama; §5.2.7).
6. **Referans seçimi:** H3 "kalibrasyon" hükmü Base referanslı, H1 SFT referanslı; SFT referansıyla fark $T^*$'de de sürer. Yanıt: SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek (Wave pre-3 P1; makalede ekte, "keşifsel" etiketli).

**Sınırlılık notu (Dundee).** Dundee'ye erişim olmadığı için açık korpuslar kullanıldı; OneStop'taki önceden kilitli replikasyon bunu telafi eder (Makale 1'de tek cümle). F kararı (12 Ara): Dundee için beklenmez, uğraşılmaz; erişim gelirse v1.x/TACL'de ek sağlamlık analizi (adaptör hazır, `data/raw/dundee/`).
---

## 8. Kilitlenen Kararlar (birikimli)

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
| 2026-12-10 | Mevcut veriyle ek analizler (o tarihte "Wave 3"; 12 Ara'dan beri Wave 2 genişletmesi + Wave pre-3): meta-tahmin, Base sinyali–kayıp figürü, nesil kalibrasyonu, ardışık kontrast + Base–aşama $r/\rho$ (keşifsel etiketli) | "Etki küçük", "istisnalar" ve mekanizma itirazlarına yeni model fit'i gerektirmeden cevap |
| 2026-12-10 | Wave 2 kapsamı genişletildi: birincil test, replikasyon ve keşifsel ekler Wave 2'de (plan Görev 11–19); replikasyon çıktıları ayrı kökte (`outputs/replication/`), OneStop yalnız `onestop_*` + `replication_manifest.json` yazar; CLI `--family all` yalnız keşif aileleri | Wave 2 erken bitti, takvim boşluğu replikasyona verildi; `prepare_all_corpora` manifest ve `validation_subset`'i yeniden yazdığı için mevcut dosyaları korumak gerekiyor |
| 2026-12-10 | Replikasyon kilidi **iki aşamalı**: Kilit 1 şimdi (birincil hipotez, test, eş koşullar, başarı ölçütü, 2×2 karar matrisi), Kilit 2 H3 sonrası (mekanizma ikincil hipotezi); ikisi de replikasyon PPP'sinden önce | Birincil hipotez H3'e bağlı değil; erken kilit "H3'e bakıp çerçeve ayarlandı" şüphesini kaldırır (önceki "H3'ten sonra tek kilit" kararının yerine) |
| 2026-12-10 | Doğrulayıcı test yalnız görülmemiş hücrelerde (OLMo-2/3 × OneStop; Tülu 3 × 4 göz takibi korpusu, korpus başına + meta); iki yönlü α = .05; kollar arası Holm; SFT − Base nötrlüğü TOST (Kilit 1'de mutlak sınır 0.13 ×10⁻³'e çevrildi) | Keşif verisini havuza katmak çifte kullanım olur; ham birleştirmede büyük korpuslar küçükleri bastırır; tek yönlü p'ye hakem şüphesi |
| 2026-12-10 | OneStop: Ordinary Reading (180 okur), ilk okuma; CV/küme birimi `article_id`; zorluk düzeyi M0'da sabit etki; alt örnekleme yok | Adv/Ele paralel sürümleri paragraf düzeyinde gruplanırsa CV sızıntısı oluşur |
| 2026-12-10 | Kilit 1 son hali (`a7fce07`): üç sonuçlu karar (*small telescopes* $\theta_{33}$), Paule–Mandel + HK ($q^*$), mutlak TOST sınırı, genelleme replikasyonu beyanı, kod hash'iyle dondurma | Yöntem denetimi: DL az çalışmada anti-konservatif; tahmini paydalı göreli sınır sabit SESOI değil; anlamsız sonuç "başarısız replikasyon" sayılmamalı |
| 2026-12-10 | OneStop makale anahtarı `b<batch>a<article_id>` (30 makale); baskın kelime dizisinden farklı bölünmüş 123 okuma (%1,3) dışlanır | `article_id` yalnız batch içinde tekil (tek başına 10 küme verir); `word_id` yalnız tek kelime dizisinde anlamlı |
| 2026-12-11 | Keşif $\theta_{33}$ = 1.03e-4 nat/gözlem (= 1.52 × SE, SE = 6.77e-5; rastgele etkili meta tahmin −1.96e-4; $k=6$); kaynak `outputs/contrasts/discovery_theta33.json`, Kilit 1'e işlendi (`eeedf9e`) | *Small telescopes* eşiği keşif verisinden, replikasyon verisine bakmadan |
| 2026-12-11 | Özel (ek çıktı) kimlik kararı (F): tam softmax korunur; kütle ve üst sınır makalede tek cümle; maskeli yeniden koşu yalnız hakem isterse | Token başına ortalama kütle ≈4e-6, etki ≤ 3.6e-4 nat; ayrıntı [araştırma notu](special-token-mass-research.md) |
| 2026-12-11 | H3 birincil ölçüt: $\Delta_{\text{matched}} = \text{PPP}(\text{Aşama},T^*_{\text{Aşama}}) - \text{PPP}(\text{Base},T^*_{\text{Base}})$ ve $\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$ ($L_1 = \text{PPP}(\text{Base},1)-\text{PPP}(\text{Aşama},1)$, $L_m = \text{PPP}(\text{Base},T^*_{\text{Base}})-\text{PPP}(\text{Aşama},T^*_{\text{Aşama}})$; $L_1>0$ değilse `NaN`; **tanım F onayladı, 12 Ara**). Eski Recovery (payda Base $T{=}1$) ana metinden ve birincil karardan çıkar; yalnız teknik ek / kod yorumunda eski ölçüt. $\Delta_{\text{matched}}$ için eşleştirilmiş permütasyon/bootstrap testi eklenir (kayıtlı gözlem log-olabilirlikleri, sıfır GPU; kod başka ajanda) | Base kendi $T^*$'ında da kazanıyor; Base($T{=}1$) paydası Recovery'yi abartır |
| 2026-12-11 | Kuyruk taraması: sınırdaki tüm hücreler (birleştirilmiş tabloda 25/32) **sabit** üst sınırda tam taranır (4.0; 5.0'a uzatma 12 Ara'da reddedildi); taban-etkili hücrelerde (MECO-EN) sınır sonsuza uzatılmaz. 25 hücre için $T$ = 2.6–4.0 Modal taraması F onayıyla başlatıldı (11 Ara 23:51'de bitti; nested $T^*$ 12 Ara'da birleştirildi: 25 hücreden 8'i hâlâ 4.0'da); 5.0'a uzatılmadı (12 Ara); başka GPU/Modal işi F onayı olmadan başlamaz | $T^*$ sınır hücreleri alt sınır; sonsuz uzatma taban etkisinde anlamsız |
| 2026-12-11 | OLMo-3 yapısal artığı: çerçeve "global sıcaklık ölçeklemesiyle giderilemeyen artık (*temperature-irreducible residual*)"; birincil hipotez yapısal yeniden sıralama, açık alternatif bağlama bağlı (heterojen) kalibrasyon; `val_logits.npz` üzerinde sıfır-GPU token düzeyi sıra tanısı (Spearman/Kendall, top-k örtüşmesi) koşuyor, sonuç sonra eklenecek. Tartışma notu (açık hipotez): OLMo-3 7B DPO tamamen off-policy / delta öğrenme (Qwen3-32B vs Qwen3-0.6B çiftleri, 16K token), OLMo-2 DPO on-policy + karma (2048); daha büyük yapısal artığı açıklayabilir ([dpo-rerun-research.md](dpo-rerun-research.md); doğrulanamayan maddeler orada işaretli) | Hipotez ayrımı, hüküm değil |
| 2026-12-11 | Kilit 2 taslağı $\Delta_{\text{matched}}$ eşleştirilmiş testine dayanır; 25 hücrelik kuyruk taraması ve H3 birleştirmesi bitmeden commit edilmez (F onayından sonra) | Kilit, kuyruk sonuçlarına ve nihai ölçüte bakıldıktan sonra yazılacak |
| 2026-12-12 | Kilit 2 (H3-R, mekanizma ikincil hipotezi) F onayıyla kilitlendi ve commit'lendi (`b4e3dab`; `docs/research-plan.md` §4) | Replikasyon analizinden önce kilit; sıradaki Görev 17 |
| 2026-12-12 | $\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$ tanımı onaylandı (betimleyici; birincil hüküm $\Delta_{\text{matched}}$ testi) | Hüküm testten, Recovery yalnız büyüklüğü özetler |
| 2026-12-12 | Kuyruk 5.0'a uzatılmayacak; OLMo-2 × MECO-EN ve Natural Stories'teki sekiz sınır hücresi "alt sınır (ızgara üst ucu 4.0)" raporlanır | Bu hücrelerde H1 kaybı yok, H3/Kilit 2 hükmü değişmez; katkı yalnız betimleyici; hakem isterse sonra yapılabilir |
| 2026-12-12 | Tülu H3 sonuçları betimleyici (Kilit 2 tanımsız); yorum dili: "GECO'da fark kalmadı, OneStop'ta kaldı"; "kalibrasyon / reçete hipotezi destekleniyor" denmez. Sunum: ana metinde 1–2 cümle, 12 hücreli tablo ekte | OneStop'ta fark kalıyor ve Kilit 2 tanımlı olsaydı hipotez aleyhine okunurdu; üç OneStop hücresi bağımsız kanıt değil |
| 2026-12-12 | Tülu MECO-EN sınır hücreleri kuyruksuz "alt sınır (ızgara üst ucu 4.0)"; P8'deki Tülu sınır hücresi açık kararı kapandı | OLMo kararıyla tutarlı; H1 kaybı yok |
| 2026-12-12 | Çoklu karşılaştırma: Tülu 12 hücre ve keşif 24 hücre ayrı aile (P1) | Farklı aile ve korpus kümeleri; havuzlama aileye bağlı sonucu bulandırır |
| 2026-12-12 | SFT-referanslı eşleştirilmiş $\Delta$ (aşama − SFT) keşifsel ek (P1/P3); altıncı hakem riski: referans seçimi | H3 "kalibrasyon" hükmü Base referanslı, H1 SFT referanslı |
| 2026-12-12 | OLMo-2/3 × OneStop sıcaklık koşusu Wave pre-3'te yapılır (P10; yerel ~2–3 saat, GPU/Modal yok) | "Llama'ya mı korpusa mı özgü" mevcut veriyle ayrılamıyor |
| 2026-12-12 | Dundee için beklenmez; Makale 1'de tek cümle sınırlılık notu, v1.x/TACL'de erişim gelirse ek sağlamlık | 10 Ara "Dundee'siz devam" kararının teyidi |
| 2026-12-11 | İkinci makale (yöntem): 8×H100 tam-parametre 7B–8B DPO ($340–$690/koşu) bütçe dışı, iptal; tüm tasarım tek GPU (1×A100/1×H100); üç aile birlikte (OLMo-2 7B, OLMo-3 7B, Tülü 3 8B); kombinasyon tercihi B > C > A; mekan ön test sonuçlarına göre sonra. Ayrıntı: [paper2-mitigation-plan.md](paper2-mitigation-plan.md) | Düşük bütçe bandı; GPU/Modal işi F onayıyla |
| 2026-12-10 | Tülu 3 "kontrollü tasarım" olarak çerçevelenir (reçete ≈ sabit; ön eğitim, mimari, tokenizer değişir); reçete bağımsızlığı iddia edilmez | OLMo-2/3 SFT karışımları Tülu 3 verisinden yararlanıyor |

---

## 9. Açık Riskler ve Notlar

- **Cache anahtarı.** Julia işçi kodu (`fit_lme.jl`) ya da `julia_env` değişirse, `--force` verilmeden önbellekteki eski LME sonuçları dönebilir. Cache anahtarı yalnız veriyi ve iş tanımını hash'liyor. Bu wave'de işçi kodu değişmedi. **Karar (11 Ara 2026, F):** bu dalda düzeltilecek (anahtara `fit_lme.jl` ve `julia_env` hash'i eklenir).
- **$T_{\text{eq}}$ kökü arama aralığı.** Base'in $T=1$ PPL'si hedef aşamanınkinden kötüyse kök arama aralığı boş kalıp NaN dönebilir. Mevcut veride bu durum oluşmuyor: tüm kökler sonlu. **Karar (11 Ara 2026, F):** kenar durumu (`temperature.py:900-916`) bu dalda düzeltilecek.
- **Natural Stories `random_slopes` kararsızlığı.** PPP değerleri ölçek dışı (−14 … +16 ×10⁻³). Bu hücreler yorumdan dışlandı; kök neden incelenmedi.
- **OneStop bellek yükü.** `first_pass` sonrası 396.343 gözlem (GECO'nun birkaç katı); adaptör derlemesi 5,4 GB tepe RSS ile geçti, Julia LME belleği sorun çıkarmadı: OneStop dahil 28 hücrenin tümü `n_failed_folds = 0` ile bitti (Görev 17).
- **Tokenizasyon eşitliği.** Tülu 3 sözlüğü Base'ten 8 çıktı kimliği büyük (`<pad>` 128256 + 7 dolgu satırı 128257–128263, `pad_to_multiple_of=8`; sohbet işaretleri düz metindir). Düz metnin dört checkpoint'te aynı token'lara bölündüğü ve tek BOS bulunduğu testle doğrulandı (Görev 13). Bu ek kimliklerin (128256–128263) olasılık kütlesi Görev 15'te ölçüldü: token başına ortalama SFT 4,1e-6, DPO 4,5e-6, RLVR 4,4e-6 (eşik 1e-5, F kararıyla ortalamaya uygulanır); maksimum 2,9e-4 / 3,4e-4 / 3,6e-4, surprisal etkisi ≤ 3,6e-4 nat ([wave2-findings.md](wave2-findings.md) §8.2). Karar (F, 11 Ara 2026): tam softmax korunur (10 Ara kararı geçerli, yeniden normalizasyon yok); maskeli yeniden koşu (~1 GPU-saati) yalnız hakem isterse duyarlılık analizi olur ([special-token-mass-research.md](special-token-mass-research.md)).
- **Tek korpus bağımlılığı.** Birincil testteki anlamlılık GECO'ya dayanıyor. OneStop replikasyonu iki OLMo kolunda kaybı tekrarladı (§5.2.6); Tülu 3 kolu belirsiz.
- **Llama 3.1 lisansı ve BOS.** Replikasyon zinciri iki ön koşula bağlı: gated lisans onayı ve aile başına BOS ayarı. OLMo'daki `100257` kilidi değişmez; Lisans onaylandı; `CLAUDE.md` değişmezi güncellendi (Görev 13).
- **CogSci kuralları.** Resmî Submissions/FAQ sayfalarından doğrulandı (bkz. [research-plan.md][arşivlenmiş sürüm](../archive/2026-12-12-research-plan-pre-restructure.md) §7.2): ekler 6 sayfaya dahil, AI beyanı ayrı bölümde ve sayfa dışı, PCS hesabı son tarihten 2 hafta önce.
- **CMCL 2027.** Çağrı henüz ilan edilmedi; resmî site 10 Aralık 2026 itibarıyla yalnız 2026 bilgisini gösteriyor. Ocak 2027'de yeniden kontrol edilecek.
- **$T^*$ sınır hücreleri alt sınırdır.** Kuyruk öncesi birleştirilmiş 32 hücrelik tabloda 25 hücre `boundary_hit=high` idi (OLMo-3 × Natural Stories dahil); 25 hücre için $T$ = 2.6–4.0 kuyruk taraması bitti (11 Ara 23:51) ve nested $T^*$ 12 Ara'da birleşik ızgarada (0.50–4.0) yeniden hesaplandı. Kuyruk sonrası 8 hücre hâlâ `boundary_hit=high` (OLMo-2 × MECO-EN ve Natural Stories; $T^*$ 3.95–4.0): bu hücrelerdeki kazanç ve Recovery gerçek değerin alt sınırıdır, hüküm verilmez; 5.0'a uzatılmadı (F, 12 Ara). Kalibrasyon kökleri ($T_{\text{eq}}$, $T_{\text{common}}$) [0.5, 2.5] içinde. Kuyruk taraması maliyeti ~0,5 $ (§3).

### Ertelenen küçük işler (kod, öncelik düşük)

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

## 10. Açık Sorular

1. H3: Kayıp kalibrasyon kaynaklı mı, yapısal mı? **Sıfır-GPU sıra tanısı (11 Ara, betimleyici; `c791494`, `outputs/diagnostics/rank_diagnostics_summary.csv`; 1636 doğrulama konumu, Base'e karşı; sıra istatistikleri global sıcaklık ölçeklemesine değişmezdir, yani farklar yapı gereği sıcaklık-dışıdır; nedensellik sınanmadı):**
   - Tam sözlük Spearman (ort.): OLMo-2 SFT 0,939 · DPO 0,919 · RLVR 0,917; OLMo-3 SFT 0,687 · DPO 0,640 · RLVR 0,656.
   - Kendall (Base top-1000): OLMo-2 0,588 / 0,536 / 0,530; OLMo-3 0,431 / 0,403 / 0,402.
   - Top-10 örtüşme: OLMo-2 0,756 / 0,701 / 0,695; OLMo-3 0,642 / 0,605 / 0,603. Top-1 değişen konum: OLMo-2 %25,4 / %31,9 / %31,9; OLMo-3 %36,0 / %39,6 / %40,3. Hedef token sırasındaki mutlak değişim: ortalama 157–188, medyan 0–1 (iki ailede benzer).
   - Entropi tersilleri (Base $H(P)$): top-1 değişimi düşük-$H$'de %6–15, yüksek-$H$'de %42–64; top-10 örtüşme en düşük yüksek tersilde, en yüksek orta tersilde. OLMo-3'te tam sözlük Spearman tersiller arasında düşmüyor (~0,64–0,68).
   - Okuma: OLMo-3'te yeniden sıralama OLMo-2'den belirgin büyük (sıcaklıkla giderilemeyen artık çerçevesiyle tutarlı); aile içinde SFT < DPO ≈ RLVR. Top-k yeniden sıralaması yüksek belirsizlikli bağlamlarda yoğunlaşıyor (bağlama-bağlı kalibrasyon alternatifini dışlamıyor). Sınırlar: yalnız 1636 konum; float16 logit eşitlikleri düşük-$H$ top-1 oranını şişirebilir; OLMo-3'te sıralamanın büyük kısmı zaten SFT'de, ama PPP kaybı SFT'de yok, bu yüzden sıra değişimi tek başına PPP kaybını açıklamıyor.
   - **Tanılar Wave pre-3'e alındı (12 Ara, F):** P3 Tanı A (entropi dilimli $T^*$; keşifsel) ve P4 Tanı B (Base top-50/top-100 içinde Spearman/Kendall, `val_logits.npz`). Tanı A'nın tasarımı ve veriden önce yazılmış yorum kuralı tek yerde, [research-plan.md](../research-plan.md) §2.2 P3'te tutulur. Gözlenen kelime surprisal'ı Base↔aşama $r/\rho$ zaten var (`outputs/extras/base_stage_correlation.csv`, Görev 18). Mevcut veride "top-k SFT'de korunuyor, DPO'da kırılıyor" deseni görünmüyor (OLMo-3 top-10 örtüşme SFT 0,64 → DPO 0,61 → RLVR 0,60).
2. Provo/OLMo-3'teki ters yön gerçek bir aile × korpus etkileşimi mi?
3. `go_past` ayrışmasının (erken ve geç ölçüt) psikodilbilimsel anlamı ne?
   - OneStop `go_past` erken/geç ölçüt ayrışması: `run_lme_cv.py`'ye varyant filtresi gerektirir; Wave 3 sonrası (v1.x) / TACL.
4. SPR null'ı modaliteye mi, metin türüne mi bağlı?
5. Kayıp büyüklüğü Wave 1 aşırı güven açığıyla ilişkili mi? Ön ipucu: benzer açıkta zıt PPP farkları görülüyor.
6. ~~Önceden kilitlenen hipotez Tülu 3 8B ve OneStop'ta tutacak mı?~~ **Yanıtlandı (12 Ara):** OneStop'ta iki OLMo kolu replike etti; Tülu 3 kolu belirsiz (§5.2.6). Başlık kararı verildi (F, 12 Ara; §7).
7. Kuyruk taraması: 25 sınır hücresi için $T$ = 2.6–4.0 taraması F onayıyla koşuldu, bitti ve nested $T^*$ birleştirildi (~0,5 $; §3). Karar (F, 12 Ara): kalan sekiz hücre (OLMo-2 × MECO-EN ve Natural Stories) 5.0'a uzatılmayacak, "alt sınır (ızgara üst ucu 4.0)" olarak raporlanır; hakem isterse sonra yapılabilir.
8. Kilit 2 metni: $\Delta_{\text{matched}}$ testine dayanır; H3 kesinleşti; F onayladı, `b4e3dab` ile commit'lendi (12 Ara).
9. ~~Recovery paydası Base($T{=}1$) kalsın mı?~~ **Karara bağlandı (11 Ara, F):** birincil ölçüt $\Delta_{\text{matched}}$ ve $\text{Recovery}_{\text{matched}}$ (§8). $\text{Recovery}_{\text{matched}}$ tanımı F tarafından onaylandı (12 Ara). Eşleştirilmiş testin kuyruk sonrası kesin sonucu §5.2.5'te. Eski Recovery formülü (`temperature.py:607–621`, payda Base $T{=}1$) yalnız teknik ekte / kod yorumunda eski ölçüt olarak kalır.
10. Gelecek iş: DPO adımını SFT checkpoint'inden kayıp-koruyucu terimle yeniden koşma. Birincil kaynak taraması: [dpo-rerun-research.md](dpo-rerun-research.md); ikinci makale planı: [paper2-mitigation-plan.md](paper2-mitigation-plan.md) (tek GPU'lu düşük bütçe, 8×H100 iptal). CogSci 2027 kapsamı dışı (gönderimden sonra / TACL hattı); pilot H3 sonucunu bekler; GPU/Modal işi F onayı olmadan başlamaz.
11. ~~LaTeX derleme yolu~~ **Karar (F, 12 Ara 2026):** yerel texlive (latexmk); derleme ve sayfa sınırı yerelde doğrulanır. texlive kuruldu ve deneme derlemesiyle doğrulandı (12 Ara 2026); eksik: resmi CogSci stil dosyası (F koyar; Wave pre-3 P7).
12. ~~Özel token maskeleme + yeniden koşu~~ **Karar (F, 12 Ara 2026):** yapılmaz; etki ihmal edilebilir (ortalama kütle eşiğin altında, surprisal etkisi ≤ 3,6e-4 nat) → makalede sınırlılık notu; hakem isterse v1.x'te ([special-token-mass-research.md](special-token-mass-research.md)). P8'deki Tülu H3 sınır hücreleri kararı da kapandı (12 Ara): kuyruksuz "alt sınır".
13. ~~Makale 2 kapsamı 3A/3B~~ **Karar (F, 12 Ara 2026):** 3A (tek kayıp + bileşen ablasyonu), 1B pilotuyla doğrulanır; 3B alternatif olarak korunur (karar değişebilir) ([paper2-mitigation-plan.md](paper2-mitigation-plan.md)).
14. **Tülu OneStop farkı Llama'ya mı korpusa mı özgü?** OLMo-2/3 × OneStop sıcaklık koşusu ayırır: Wave pre-3 P10 (karar F, 12 Ara). Betimleyici; Kilit 2'yi değiştirmez.
15. **Referans seçimi (H3 Base, H1 SFT referanslı).** SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek olarak P1/P3'e eklendi (karar F, 12 Ara).

---

## 11. Sonraki Adımlar

Sıra ve ayrıntı §3'te. Özet: H3 kesin (12 Ara) → Kilit 2 (kilitlendi, `b4e3dab`) → replikasyon LME/CV ve doğrulayıcı test ✅ → Tülu sıcaklık koşusu ✅ (betimleyici) → Wave 2 kapandı (Görev 19 ✅; **PR bekliyor, merge F'nin**) → Wave pre-3 (P1–P10) → Wave 3 (yazım) → v1.x. Kuyruk 5.0'a uzatılmayacak (F, 12 Ara). Faz yapısı ve erkene çekilen takvim için bkz. §3, §7 ve [research-plan.md](../research-plan.md) §2.

H3 sonrası: $\Delta_{\text{matched}}$ testi kuyruk sonrası tabloyla koşuldu (`run_matched_delta`, `324457e`; §5.2.5).

## 12. Önerilen Tasarımlar ve Kararlar (danışma notlarından)

H3 kesinleştikten sonra mekanizma okuması, Tanı A/B tasarımı, Tülu sunumu ve Makale 2 yönü için gelen öneriler değerlendirildi. Aşağıdaki tablo yalnız kayda geçen kararları verir; doğrulanamayan öneriler "öneri, F kararı bekliyor" diye işaretlidir.

| Öneri | Karar | Gerekçe / yer |
|---|---|---|
| Tanı A: Base $H(P)$ tersilleriyle entropi dilimli $T^*$ (simetrik 3 dilim, aynı arama algoritması ve iç katlar, spillover kelimeleri kendi dilimlerinde) | Kabul (F, 12 Ara; Wave pre-3 P3) | Tasarım ve yorum kuralı [research-plan.md](../research-plan.md) §2.2 P3'te (tek kaynak) |
| Dilim sınırları: iç-CV eğitim katından mı, tüm veriden önceden mi | Eğitim katından (fold içi) | Sızıntısız; P3 |
| Dilimli $T^*$ esneklik kazandırdığı için Base'e de aynı dilimli $T^*$ | Kabul | Adil karşılaştırma; P3 |
| Tanı B: top-k sıra tutarlılığı; gözlenen kelime $w_t$ korelasyonu | Kabul (P4); $w_t$ korelasyonu zaten var | `outputs/extras/base_stage_correlation.csv`; top-k mevcut ölçümü §10 m.1 |
| Tanıların zamanlaması | Wave 2 kapanışından sonra → faz yapısıyla Wave pre-3 | F, 12 Ara |
| Tülu sunumu: HK hükmü mü FE mi | Ana metinde kilitli HK hükmü ("belirsiz") + 4 korpus forest plot + aynı cümlede FE | FE Kilit 1'de önceden belirtilmiş duyarlılık (hükmü değiştirmez); "FE planlanmamış" itirazı bu yüzden kabul edilmedi |
| Tülu belirsizliğinin kaynağı | $\hat\tau^2 = 4{,}9\times10^{-8}$ (sıfır değil); ana kaynak HK $df = 3$ | §5.2.6 |
| "SFT'de saptanabilir kayıp yok" ifadesi yalnız birincil $T=1$ testi için | Kabul; eşleştirilmiş $T$'deki OLMo-3 GECO SFT kaybı keşifsel nüans | §5.2.5; başlık kararı |
| Başlığı yumuşat | Kabul (F, 12 Ara) | §7 |
| Mekanizma okuması: OLMo-3 artığı "yapısal", alternatif bağlama bağlı kalibrasyon | Birincil hipotez yapısal; alternatif açık; Tanı A ayırır | §5.2.5, P3 |
| Makale 2: 3A (tek kayıp + ablasyon) / 3B (teşhis → iki reçete) | 3A (F, 12 Ara); 3B saklı alternatif | [paper2-mitigation-plan.md](paper2-mitigation-plan.md) |
| Makale 2 yöntem adayları (kalibrasyon tabanlı, ileri-KL/JS, DPO+NLL, merging) | Öneri, F kararı bekliyor; kaynaklar birincil kaynakla doğrulanacak | [paper2-mitigation-plan.md](paper2-mitigation-plan.md) |
